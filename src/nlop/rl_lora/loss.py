"""Grouped advantages and a completion-only clipped policy objective.

Torch is an optional runtime dependency. Importing this module and computing
group advantages require only the standard library.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from torch import Tensor


def normalized_advantages(rewards: Sequence[float]) -> tuple[list[float], bool]:
    """Return population-standardized group rewards and whether signal exists.

    A group has at least two finite rewards from the same prompt. Population
    standard deviation at or below 1e-12 is treated as numerically constant:
    return all zeros and ``False`` so the trainer skips the optimizer update.
    Scaling before centering avoids overflow on large but finite rewards.
    """
    if isinstance(rewards, (str, bytes)):
        raise TypeError("rewards must be a sequence of finite numbers")
    values = [float(value) for value in rewards]
    if len(values) < 2:
        raise ValueError("group advantages require at least two rewards")
    if not all(math.isfinite(value) for value in values):
        raise ValueError("group rewards must all be finite")
    scale = max(abs(value) for value in values)
    if scale == 0:
        return [0.0] * len(values), False
    scaled = [value / scale for value in values]
    center = math.fsum(scaled) / len(scaled)
    centered = [value - center for value in scaled]
    std = math.sqrt(math.fsum(value * value for value in centered) / len(centered))
    if std == 0 or scale * std <= 1e-12:
        return [0.0] * len(values), False
    return [value / std for value in centered], True


def clipped_policy_loss(
    new_logprobs: Tensor,
    old_logprobs: Tensor,
    advantages: Tensor | Sequence[float],
    masks: Tensor,
    clip_epsilon: float = 0.2,
) -> tuple[Tensor, dict[str, float]]:
    """Negative mean of sequence-normalized clipped policy surrogates.

    Log probabilities and masks have shape [sequences, completion positions];
    advantages have shape [sequences]. Masks contain only zero/one and include
    every generated completion token, including a sampled EOS. Prompt and padding
    positions are excluded by the caller. Each sequence needs one active token.

    Old log probabilities must describe the actual frozen behavior distribution;
    the caller owns temperature, sampling transforms, policy synchronization and
    rollout attribution. The helper detaches old probabilities, advantages and
    masks, preserving gradients only through new log probabilities. The loss has
    no reference-model KL penalty. Returned metrics are detached Python floats.
    """
    import torch

    if not math.isfinite(clip_epsilon) or not 0 < clip_epsilon < 1:
        raise ValueError("clip_epsilon must be finite and between zero and one")
    for name, tensor in (("new_logprobs", new_logprobs), ("old_logprobs", old_logprobs)):
        if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point():
            raise TypeError(f"{name} must be a floating-point tensor")
        if tensor.ndim != 2 or any(size == 0 for size in tensor.shape):
            raise ValueError(f"{name} must have a nonempty [sequences, tokens] shape")
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"{name} must be finite, including masked positions")
    if old_logprobs.shape != new_logprobs.shape:
        raise ValueError("old and new log probability shapes must match")
    if not isinstance(masks, torch.Tensor) or masks.is_complex():
        raise TypeError("masks must be a real-valued or boolean tensor")
    if masks.shape != new_logprobs.shape:
        raise ValueError("mask shape must match log probabilities")
    if not bool(torch.isfinite(masks).all()) or not bool(((masks == 0) | (masks == 1)).all()):
        raise ValueError("masks must contain only finite zero/one values")

    dtype = (
        torch.float64
        if torch.float64 in (new_logprobs.dtype, old_logprobs.dtype)
        else torch.float32
    )
    current = new_logprobs.to(dtype=dtype)
    previous = old_logprobs.detach().to(device=current.device, dtype=dtype)
    weights = torch.as_tensor(advantages, device=current.device, dtype=dtype).detach()
    if weights.shape != (current.shape[0],):
        raise ValueError("advantages must have shape [sequences]")
    if not bool(torch.isfinite(weights).all()):
        raise ValueError("advantages must all be finite")
    mask = masks.detach().to(device=current.device, dtype=dtype)
    lengths = mask.sum(dim=1)
    if not bool((lengths > 0).all()):
        raise ValueError("each sequence requires at least one completion token")

    # Zero excluded positions before exp: padding cannot overflow the objective.
    log_ratio = torch.where(mask.bool(), current - previous, torch.zeros_like(current))
    ratio = log_ratio.exp()
    if not bool(torch.isfinite(ratio).all()):
        raise ValueError("importance ratios overflowed; log probabilities are incompatible")
    unclipped = ratio * weights[:, None]
    clipped = ratio.clamp(1 - clip_epsilon, 1 + clip_epsilon) * weights[:, None]

    def sequence_mean(values: Tensor) -> Tensor:
        return ((values * mask).sum(dim=1) / lengths).mean()

    loss = -sequence_mean(torch.minimum(unclipped, clipped))
    if not bool(torch.isfinite(loss)):
        raise ValueError("policy loss is not finite")
    with torch.no_grad():
        metric_tensors = {
            "loss": loss,
            "unclipped_loss": -sequence_mean(unclipped),
            "ratio_mean": sequence_mean(ratio),
            "clip_fraction": sequence_mean(
                ((ratio < 1 - clip_epsilon) | (ratio > 1 + clip_epsilon)).to(dtype)
            ),
            "approx_kl": sequence_mean((ratio - 1) - log_ratio),
            "completion_tokens": lengths.sum(),
            "mean_sequence_tokens": lengths.mean(),
            "advantage_mean": weights.mean(),
        }
        metrics = {key: float(value.detach().cpu()) for key, value in metric_tensors.items()}
        metrics["sequences"] = float(current.shape[0])
    return loss, metrics


def _validate_zero_one_sequence(
    values: Sequence[int | float | bool] | None, n_tok: int, *, label: str
) -> list[float]:
    if values is None:
        return [1.0] * n_tok
    if isinstance(values, (str, bytes)) or len(values) != n_tok:
        raise ValueError(f"{label} must be a 1D sequence matching logprob length")
    out: list[float] = []
    for raw in values:
        val = 1.0 if raw is True else (0.0 if raw is False else float(raw))
        if not math.isfinite(val) or val not in (0.0, 1.0):
            raise ValueError(f"{label} must contain only finite zero/one values")
        out.append(val)
    return out


def _validate_cispo_eps(eps_low: float, eps_high: float) -> tuple[float, float]:
    if isinstance(eps_low, bool) or isinstance(eps_high, bool):
        raise ValueError("eps_low and eps_high must be finite floats")
    low = float(eps_low)
    high = float(eps_high)
    if not math.isfinite(low) or not (0.0 <= low < 1.0):
        raise ValueError(f"eps_low must be finite and in [0, 1), got {eps_low!r}")
    if not math.isfinite(high) or high < 0.0:
        raise ValueError(f"eps_high must be finite and >= 0, got {eps_high!r}")
    return low, high


def apply_truncated_failure_masking(
    raw_rewards: Sequence[float],
    is_truncated: Sequence[bool],
    *,
    penalize_truncated_failures: bool = False,
    overlong_penalty_coef: float = 0.0,
    overlong_buffer_tokens: int = 0,
    response_lengths: Sequence[int] | None = None,
    max_response_tokens: int | None = None,
) -> tuple[list[float], list[float]]:
    """Apply truncated-failure masking and optional DAPO soft overlong penalty.

    By default (``penalize_truncated_failures=False, overlong_penalty_coef=0.0``),
    if rollout ``i`` hit context/token truncation (``is_truncated[i]`` is truthy) AND
    failed (``raw_rewards[i] <= 0.0``), sets ``r_i = 0.0`` and ``mu_i = 0.0``.

    When ``penalize_truncated_failures=True``, truncated failed rollouts keep
    ``mu_i = 1.0`` so negative gradients actively discourage overlong failures.

    When ``overlong_penalty_coef > 0.0``:
      - Truncated failures (``is_truncated[i]`` and ``raw_rewards[i] <= 0.0``)
        receive shaped reward ``-overlong_penalty_coef``.
      - Non-truncated rollouts (or ``raw_rewards[i] > 0.0``) exceeding
        ``max_response_tokens - overlong_buffer_tokens`` (when ``response_lengths``,
        ``max_response_tokens``, and ``overlong_buffer_tokens > 0`` are provided)
        receive a smooth linear penalty
        ``-overlong_penalty_coef * min(1.0, (len_i - (max_response_tokens - overlong_buffer_tokens)) / overlong_buffer_tokens)``.
    """
    if isinstance(raw_rewards, (str, bytes)) or isinstance(is_truncated, (str, bytes)):
        raise TypeError("raw_rewards and is_truncated must be sequences")
    rewards_list = [float(r) for r in raw_rewards]
    trunc_list = [bool(t) for t in is_truncated]
    if len(rewards_list) != len(trunc_list):
        raise ValueError("raw_rewards and is_truncated must have matching lengths")
    if any(not math.isfinite(r) for r in rewards_list):
        raise ValueError("raw_rewards must all be finite")

    if isinstance(overlong_penalty_coef, bool):
        raise ValueError("overlong_penalty_coef must be a finite float >= 0")
    overlong_coef = float(overlong_penalty_coef)
    if not math.isfinite(overlong_coef) or overlong_coef < 0.0:
        raise ValueError(
            f"overlong_penalty_coef must be finite and >= 0, got {overlong_penalty_coef!r}"
        )
    if isinstance(overlong_buffer_tokens, bool) or not isinstance(overlong_buffer_tokens, int):
        raise ValueError("overlong_buffer_tokens must be a non-negative integer")
    if overlong_buffer_tokens < 0:
        raise ValueError(f"overlong_buffer_tokens must be >= 0, got {overlong_buffer_tokens!r}")
    if max_response_tokens is not None:
        if (
            isinstance(max_response_tokens, bool)
            or not isinstance(max_response_tokens, int)
            or max_response_tokens < 1
        ):
            raise ValueError("max_response_tokens must be a positive integer when provided")

    lengths_list: list[int] | None = None
    if response_lengths is not None:
        if isinstance(response_lengths, (str, bytes)):
            raise TypeError("response_lengths must be a sequence")
        lengths_list = []
        for val in response_lengths:
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError("response_lengths must contain non-negative integers")
            lengths_list.append(int(val))
        if len(lengths_list) != len(rewards_list):
            raise ValueError("response_lengths must match raw_rewards length")

    masked_rewards: list[float] = []
    rollout_masks: list[float] = []
    for idx, (r_val, trunc) in enumerate(zip(rewards_list, trunc_list, strict=True)):
        if trunc and r_val <= 0.0:
            shaped_r = -overlong_coef if overlong_coef > 0.0 else 0.0
            masked_rewards.append(shaped_r)
            rollout_masks.append(1.0 if penalize_truncated_failures else 0.0)
        else:
            shaped_r = r_val
            if (
                overlong_coef > 0.0
                and overlong_buffer_tokens > 0
                and lengths_list is not None
                and max_response_tokens is not None
            ):
                buffer_start = max_response_tokens - overlong_buffer_tokens
                len_i = lengths_list[idx]
                if len_i > buffer_start:
                    frac = min(1.0, float(len_i - buffer_start) / float(overlong_buffer_tokens))
                    shaped_r = shaped_r - overlong_coef * frac
            masked_rewards.append(shaped_r)
            rollout_masks.append(1.0)
    return masked_rewards, rollout_masks


def compute_dapo_group_advantages(
    raw_rewards: Sequence[float],
    is_truncated: Sequence[bool],
    *,
    advantage_norm: str = "dr_grpo",
    skip_std_tol: float = 1e-12,
    std_floor: float = 0.01,
    adv_clip: float | None = 3.0,
    penalize_truncated_failures: bool = False,
    overlong_penalty_coef: float = 0.0,
    overlong_buffer_tokens: int = 0,
    response_lengths: Sequence[int] | None = None,
    max_response_tokens: int | None = None,
    passed_flags: Sequence[bool] | None = None,
) -> tuple[list[float], list[float], list[float], bool, float]:
    """Compute DAPO masked group advantages with truncated-failure & soft overlong shaping.

    ``has_signal`` is gated strictly on raw binary pass variance (``0 < pass_count < n``
    when ``passed_flags`` is provided, or nonzero unshaped ``raw_rewards`` std otherwise)
    so uniform all-pass and all-fail groups never train on pure length/shaping differences.

    Returns ``(advantages, rollout_masks, masked_rewards, has_signal, population_std)``.
    """
    if advantage_norm not in ("dr_grpo", "group_std"):
        raise ValueError(f"Unsupported advantage_norm: {advantage_norm!r}")
    masked_rewards, rollout_masks = apply_truncated_failure_masking(
        raw_rewards,
        is_truncated,
        penalize_truncated_failures=penalize_truncated_failures,
        overlong_penalty_coef=overlong_penalty_coef,
        overlong_buffer_tokens=overlong_buffer_tokens,
        response_lengths=response_lengths,
        max_response_tokens=max_response_tokens,
    )
    n = len(masked_rewards)
    if n < 2:
        raise ValueError("DAPO group advantages require at least two rewards")

    if passed_flags is not None:
        if isinstance(passed_flags, (str, bytes)):
            raise TypeError("passed_flags must be a sequence")
        pass_list = [bool(p) for p in passed_flags]
        if len(pass_list) != n:
            raise ValueError("passed_flags must match raw_rewards length")
        pass_count = sum(1 for p in pass_list if p)
        has_raw_signal = 0 < pass_count < n
    else:
        raw_list = [float(r) for r in raw_rewards]
        raw_mean = math.fsum(raw_list) / n
        raw_var = math.fsum((r - raw_mean) ** 2 for r in raw_list) / n
        raw_std = math.sqrt(max(0.0, raw_var))
        has_raw_signal = raw_std > skip_std_tol

    mean = math.fsum(masked_rewards) / n
    centered = [r - mean for r in masked_rewards]
    var = math.fsum(c * c for c in centered) / n
    std = math.sqrt(max(0.0, var))
    if (not has_raw_signal) or std <= skip_std_tol:
        return [0.0] * n, rollout_masks, masked_rewards, False, std

    if advantage_norm == "dr_grpo":
        return centered, rollout_masks, masked_rewards, True, std

    denom = max(std, float(std_floor))
    if adv_clip is not None:
        clip = float(adv_clip)
        advs = [max(-clip, min(clip, c / denom)) for c in centered]
    else:
        advs = [c / denom for c in centered]
    return advs, rollout_masks, masked_rewards, True, std


def compute_sign_balanced_denominators(
    advantages: Sequence[float],
    rollout_masks: Sequence[int | float | bool],
    assistant_masks: Sequence[Sequence[int | float | bool]],
) -> tuple[float, float, float]:
    """Compute global sign-balanced denominators ``(Z_pos, Z_neg, active_tokens)``.

    Exact formulation:
      Z_+ = sum_{(i, t): mu_i=1, A_i > 0} m_{i,t} * A_i
      Z_- = sum_{(i, t): mu_i=1, A_i < 0} m_{i,t} * |A_i|
    """
    n_seq = len(advantages)
    if len(rollout_masks) != n_seq or len(assistant_masks) != n_seq:
        raise ValueError("advantages, rollout_masks, and assistant_masks must share batch length")

    z_pos_terms: list[float] = []
    z_neg_terms: list[float] = []
    active_tokens = 0.0
    for adv_raw, mu_raw, tok_mask in zip(advantages, rollout_masks, assistant_masks, strict=True):
        adv = float(adv_raw)
        if not math.isfinite(adv):
            raise ValueError("advantages must all be finite")
        mu = 1.0 if mu_raw is True else (0.0 if mu_raw is False else float(mu_raw))
        if not math.isfinite(mu) or mu not in (0.0, 1.0):
            raise ValueError("rollout_masks must contain only finite zero/one values")
        if mu == 0.0:
            continue
        if hasattr(tok_mask, "sum"):
            m_sum = float(tok_mask.detach().sum().cpu().item())
        else:
            m_vals = _validate_zero_one_sequence(tok_mask, len(tok_mask), label="assistant_mask")
            m_sum = math.fsum(m_vals)
        active_tokens += m_sum
        if adv > 0.0 and m_sum > 0.0:
            z_pos_terms.append(m_sum * adv)
        elif adv < 0.0 and m_sum > 0.0:
            z_neg_terms.append(m_sum * abs(adv))
    return math.fsum(z_pos_terms), math.fsum(z_neg_terms), active_tokens


def cispo_sequence_loss_reference(
    *,
    new_logprobs: Sequence[float],
    behavior_logprobs: Sequence[float],
    advantage: float,
    rollout_mask: float = 1.0,
    assistant_mask: Sequence[int | float | bool] | None = None,
    z_pos: float,
    z_neg: float,
    eps_low: float = 0.20,
    eps_high: float = 0.30,
    kl_coef: float = 0.0,
    new_logprobs_t1: Sequence[float] | None = None,
    ref_logprobs_t1: Sequence[float] | None = None,
    global_active_tokens: float | None = None,
) -> dict[str, float]:
    """Pure-Python float64 reference for one sequence/segment under Masked Sign-Balanced CISPO."""
    low, high = _validate_cispo_eps(eps_low, eps_high)
    if isinstance(kl_coef, bool) or not math.isfinite(float(kl_coef)) or float(kl_coef) < 0.0:
        raise ValueError(f"kl_coef must be finite and >= 0, got {kl_coef!r}")
    if isinstance(advantage, bool) or not math.isfinite(float(advantage)):
        raise ValueError(f"advantage must be finite, got {advantage!r}")
    mu = 1.0 if rollout_mask is True else (0.0 if rollout_mask is False else float(rollout_mask))
    if not math.isfinite(mu) or mu not in (0.0, 1.0):
        raise ValueError("rollout_mask must be finite 0.0 or 1.0")
    zp = float(z_pos)
    zn = float(z_neg)
    if not math.isfinite(zp) or zp < 0.0 or not math.isfinite(zn) or zn < 0.0:
        raise ValueError("z_pos and z_neg must be finite and >= 0")

    n_tok = len(new_logprobs)
    if n_tok < 1 or len(behavior_logprobs) != n_tok:
        raise ValueError("new_logprobs and behavior_logprobs must be nonempty and equal length")
    mask_vals = _validate_zero_one_sequence(assistant_mask, n_tok, label="assistant_mask")
    n_active = sum(1 for m in mask_vals if m == 1.0)
    if mu == 1.0 and n_active < 1:
        raise ValueError("assistant_mask requires at least one active token when rollout_mask == 1")

    adv = float(advantage)
    both_active = zp > 0.0 and zn > 0.0
    sign_scale = 0.5 if both_active else 1.0

    rho_sum = 0.0
    rho_hat_sum = 0.0
    clip_count = 0.0
    pg_term_sum = 0.0
    kl_sum = 0.0

    kl_f = float(kl_coef)
    if kl_f > 0.0:
        if new_logprobs_t1 is None or ref_logprobs_t1 is None:
            raise ValueError("new_logprobs_t1 and ref_logprobs_t1 required when kl_coef > 0")
        if len(new_logprobs_t1) != n_tok or len(ref_logprobs_t1) != n_tok:
            raise ValueError("T=1.0 logprob lengths must match new_logprobs")

    for idx, (n_raw, b_raw, m_val) in enumerate(
        zip(new_logprobs, behavior_logprobs, mask_vals, strict=True)
    ):
        n_f = float(n_raw)
        b_f = float(b_raw)
        if not (math.isfinite(n_f) and math.isfinite(b_f)):
            raise ValueError("Non-finite logprob encountered")
        if m_val == 0.0:
            continue
        delta = max(-20.0, min(20.0, n_f - b_f))
        rho = math.exp(delta)
        rho_hat = min(max(rho, 1.0 - low), 1.0 + high)
        rho_sum += rho
        rho_hat_sum += rho_hat
        if rho < (1.0 - low) or rho > (1.0 + high):
            clip_count += 1.0
        if mu == 1.0:
            if adv > 0.0 and zp > 0.0:
                pg_term_sum += -(sign_scale / zp) * rho_hat * adv * n_f
            elif adv < 0.0 and zn > 0.0:
                pg_term_sum += (sign_scale / zn) * rho_hat * abs(adv) * n_f
        if kl_f > 0.0 and new_logprobs_t1 is not None and ref_logprobs_t1 is not None:
            n1f = float(new_logprobs_t1[idx])
            r1f = float(ref_logprobs_t1[idx])
            if not (math.isfinite(n1f) and math.isfinite(r1f)):
                raise ValueError("Non-finite T=1.0 logprob encountered")
            if mu == 1.0:
                d_ref = max(-20.0, min(20.0, r1f - n1f))
                kl_sum += math.exp(d_ref) - d_ref - 1.0

    active_denom = float(max(n_active, 1))
    kl_denom = (
        float(global_active_tokens)
        if (global_active_tokens is not None and float(global_active_tokens) > 0.0)
        else active_denom
    )
    kl_loss = kl_sum / kl_denom if kl_f > 0.0 else 0.0
    total_loss = pg_term_sum + kl_f * kl_loss
    return {
        "pg_loss": pg_term_sum,
        "kl_loss": kl_loss,
        "kl_ref_k3": (kl_sum / active_denom) if kl_f > 0.0 else 0.0,
        "total_loss": total_loss,
        "scaled_loss": total_loss,
        "rho_mean": rho_sum / active_denom if n_active > 0 else 0.0,
        "rho_hat_mean": rho_hat_sum / active_denom if n_active > 0 else 0.0,
        "clip_fraction": clip_count / active_denom if n_active > 0 else 0.0,
        "token_count": float(n_active) if mu == 1.0 else 0.0,
        "z_pos": zp,
        "z_neg": zn,
    }


def cispo_sequence_loss(
    *,
    new_logprobs: Any,
    behavior_logprobs: Any,
    advantage: float,
    rollout_mask: float = 1.0,
    assistant_mask: Any | None = None,
    z_pos: float,
    z_neg: float,
    eps_low: float = 0.20,
    eps_high: float = 0.30,
    kl_coef: float = 0.0,
    new_logprobs_t1: Any | None = None,
    ref_logprobs_t1: Any | None = None,
    global_active_tokens: float | None = None,
) -> tuple[Tensor, dict[str, float]]:
    """Differentiable PyTorch single-sequence Masked Sign-Balanced CISPO-DAPO objective.

    Computes ``rho = exp(clamp(new_lp - beh_lp, -20, 20))`` and detached clipped weight
    ``rho_hat = sg(clip(rho, 1 - eps_low, 1 + eps_high))``, normalized by global
    sign-balanced denominators ``z_pos`` / ``z_neg`` with ``0.5 * (L_+ + L_-)`` weighting
    when both positive and negative terms are active.
    """
    import torch

    low, high = _validate_cispo_eps(eps_low, eps_high)
    if isinstance(kl_coef, bool) or not math.isfinite(float(kl_coef)) or float(kl_coef) < 0.0:
        raise ValueError(f"kl_coef must be finite and >= 0, got {kl_coef!r}")
    if isinstance(advantage, bool) or not math.isfinite(float(advantage)):
        raise ValueError(f"advantage must be finite, got {advantage!r}")
    mu = 1.0 if rollout_mask is True else (0.0 if rollout_mask is False else float(rollout_mask))
    if not math.isfinite(mu) or mu not in (0.0, 1.0):
        raise ValueError("rollout_mask must be finite 0.0 or 1.0")
    zp = float(z_pos)
    zn = float(z_neg)
    if not math.isfinite(zp) or zp < 0.0 or not math.isfinite(zn) or zn < 0.0:
        raise ValueError("z_pos and z_neg must be finite and >= 0")

    if not isinstance(new_logprobs, torch.Tensor) or not new_logprobs.is_floating_point():
        raise TypeError("new_logprobs must be a floating-point tensor")
    dtype = (
        torch.float64
        if (
            new_logprobs.dtype == torch.float64
            or (
                isinstance(behavior_logprobs, torch.Tensor)
                and behavior_logprobs.dtype == torch.float64
            )
        )
        else torch.float32
    )
    cur = new_logprobs.to(dtype=dtype)
    beh = (
        behavior_logprobs.detach().to(device=cur.device, dtype=dtype)
        if isinstance(behavior_logprobs, torch.Tensor)
        else torch.tensor(list(behavior_logprobs), dtype=dtype, device=cur.device)
    )
    n_tok = int(cur.shape[0])
    if cur.ndim != 1 or n_tok < 1 or beh.shape != cur.shape:
        raise ValueError(
            "new_logprobs and behavior_logprobs must be non-empty 1D tensors of matching shape"
        )
    if not bool(torch.isfinite(cur).all()) or not bool(torch.isfinite(beh).all()):
        raise ValueError("new_logprobs and behavior_logprobs must be finite")

    if assistant_mask is None:
        mask = torch.ones_like(cur)
    elif isinstance(assistant_mask, torch.Tensor):
        if assistant_mask.is_complex():
            raise TypeError("assistant_mask must be a real-valued or boolean tensor")
        mask = assistant_mask.detach().to(device=cur.device, dtype=dtype)
    else:
        mask_vals = _validate_zero_one_sequence(assistant_mask, n_tok, label="assistant_mask")
        mask = torch.tensor(mask_vals, dtype=dtype, device=cur.device)
    if mask.shape != cur.shape:
        raise ValueError("assistant_mask shape must match logprob shape [T]")
    if not bool(torch.isfinite(mask).all()) or not bool(((mask == 0) | (mask == 1)).all()):
        raise ValueError("assistant_mask must contain only finite zero/one values")

    active = mask.bool()
    n_active = float(mask.sum().item())
    if mu == 1.0 and n_active < 1.0:
        raise ValueError("assistant_mask requires at least one active token when rollout_mask == 1")

    zeros = torch.zeros_like(cur)
    log_rho = torch.where(active, (cur - beh).clamp(-20.0, 20.0), zeros)
    rho = log_rho.exp()
    rho_hat = rho.clamp(1.0 - low, 1.0 + high).detach()

    adv = float(advantage)
    both_active = zp > 0.0 and zn > 0.0
    sign_scale = 0.5 if both_active else 1.0

    if mu == 0.0 or adv == 0.0 or (adv > 0.0 and zp <= 0.0) or (adv < 0.0 and zn <= 0.0):
        pg_loss = (cur * 0.0).sum()
    elif adv > 0.0:
        pg_loss = -(sign_scale / zp) * torch.where(active, rho_hat * adv * cur, zeros).sum()
    else:
        pg_loss = (sign_scale / zn) * torch.where(active, rho_hat * abs(adv) * cur, zeros).sum()

    kl_f = float(kl_coef)
    if kl_f > 0.0:
        if new_logprobs_t1 is None or ref_logprobs_t1 is None:
            raise ValueError("new_logprobs_t1 and ref_logprobs_t1 required when kl_coef > 0")
        cur_t1 = new_logprobs_t1.to(dtype=dtype)
        ref_t1 = ref_logprobs_t1.detach().to(device=cur_t1.device, dtype=dtype)
        if cur_t1.shape != cur.shape or ref_t1.shape != cur.shape:
            raise ValueError("T=1.0 logprob shapes must match new_logprobs")
        if not bool(torch.isfinite(cur_t1).all()) or not bool(torch.isfinite(ref_t1).all()):
            raise ValueError("T=1.0 logprobs contain non-finite values")
        if mu == 1.0:
            log_ref = torch.where(active, (ref_t1 - cur_t1).clamp(-20.0, 20.0), zeros)
            kl_tokens = torch.where(active, log_ref.exp() - log_ref - 1.0, zeros)
            kl_denom = (
                float(global_active_tokens)
                if (global_active_tokens is not None and float(global_active_tokens) > 0.0)
                else max(n_active, 1.0)
            )
            kl_loss = kl_tokens.sum() / kl_denom
            kl_per_token = float((kl_tokens.sum() / max(n_active, 1.0)).detach().cpu().item())
        else:
            kl_loss = (cur_t1 * 0.0).sum()
            kl_per_token = 0.0
    else:
        kl_loss = cur.new_zeros(())
        kl_per_token = 0.0

    total_loss = pg_loss + kl_f * kl_loss
    if not bool(torch.isfinite(total_loss)):
        raise ValueError("CISPO loss is not finite")

    with torch.no_grad():
        denom_tok = max(n_active, 1.0)
        clipped = ((rho < (1.0 - low)) | (rho > (1.0 + high))) & active
        metrics = {
            "pg_loss": float(pg_loss.detach().cpu().item()),
            "kl_loss": float(kl_loss.detach().cpu().item()),
            "kl_ref_k3": kl_per_token,
            "total_loss": float(total_loss.detach().cpu().item()),
            "scaled_loss": float(total_loss.detach().cpu().item()),
            "rho_mean": float((torch.where(active, rho, zeros).sum() / denom_tok).cpu().item())
            if n_active > 0.0
            else 0.0,
            "rho_hat_mean": float(
                (torch.where(active, rho_hat, zeros).sum() / denom_tok).cpu().item()
            )
            if n_active > 0.0
            else 0.0,
            "clip_fraction": float((clipped.to(dtype).sum() / denom_tok).cpu().item())
            if n_active > 0.0
            else 0.0,
            "token_count": n_active if mu == 1.0 else 0.0,
            "z_pos": zp,
            "z_neg": zn,
        }
    return total_loss, metrics


def cispo_batch_loss_reference(
    new_logprobs: Sequence[Sequence[float]],
    behavior_logprobs: Sequence[Sequence[float]],
    advantages: Sequence[float],
    rollout_masks: Sequence[int | float | bool],
    assistant_masks: Sequence[Sequence[int | float | bool]],
    *,
    eps_low: float = 0.20,
    eps_high: float = 0.30,
    z_pos: float | None = None,
    z_neg: float | None = None,
) -> tuple[float, dict[str, float]]:
    """Pure-Python float64 reference for batched Masked Sign-Balanced CISPO loss."""
    n_seq = len(new_logprobs)
    if (
        n_seq == 0
        or len(behavior_logprobs) != n_seq
        or len(advantages) != n_seq
        or len(rollout_masks) != n_seq
        or len(assistant_masks) != n_seq
    ):
        raise ValueError("All batched CISPO inputs must be nonempty and share sequence count")
    if (z_pos is None) != (z_neg is None):
        raise ValueError("Provide both z_pos and z_neg or neither")
    if z_pos is None or z_neg is None:
        zp, zn, active_tok = compute_sign_balanced_denominators(
            advantages, rollout_masks, assistant_masks
        )
    else:
        zp, zn = float(z_pos), float(z_neg)
        _, _, active_tok = compute_sign_balanced_denominators(
            advantages, rollout_masks, assistant_masks
        )

    total_pg = 0.0
    total_active = 0.0
    weighted_rho = 0.0
    weighted_clip = 0.0
    for i in range(n_seq):
        res = cispo_sequence_loss_reference(
            new_logprobs=new_logprobs[i],
            behavior_logprobs=behavior_logprobs[i],
            advantage=float(advantages[i]),
            rollout_mask=float(rollout_masks[i]),
            assistant_mask=assistant_masks[i],
            z_pos=zp,
            z_neg=zn,
            eps_low=eps_low,
            eps_high=eps_high,
        )
        total_pg += res["pg_loss"]
        tc = res["token_count"]
        total_active += tc
        weighted_rho += res["rho_mean"] * tc
        weighted_clip += res["clip_fraction"] * tc

    denom_tok = max(total_active, 1.0)
    return total_pg, {
        "loss": total_pg,
        "z_pos": zp,
        "z_neg": zn,
        "active_tokens": active_tok,
        "rho_mean": weighted_rho / denom_tok if total_active > 0 else 0.0,
        "clip_fraction": weighted_clip / denom_tok if total_active > 0 else 0.0,
        "sequences": float(n_seq),
    }


def cispo_batch_loss(
    new_logprobs: Tensor,
    behavior_logprobs: Tensor,
    advantages: Tensor | Sequence[float],
    rollout_masks: Tensor | Sequence[int | float | bool],
    assistant_masks: Tensor,
    *,
    eps_low: float = 0.20,
    eps_high: float = 0.30,
    z_pos: float | None = None,
    z_neg: float | None = None,
) -> tuple[Tensor, dict[str, float]]:
    """Differentiable PyTorch batched Masked Sign-Balanced CISPO-DAPO loss."""
    import torch

    low, high = _validate_cispo_eps(eps_low, eps_high)
    for name, tensor in (
        ("new_logprobs", new_logprobs),
        ("behavior_logprobs", behavior_logprobs),
    ):
        if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point():
            raise TypeError(f"{name} must be a floating-point tensor")
        if tensor.ndim != 2 or any(size == 0 for size in tensor.shape):
            raise ValueError(f"{name} must have a nonempty [sequences, tokens] shape")
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"{name} must be finite, including masked positions")
    if behavior_logprobs.shape != new_logprobs.shape:
        raise ValueError("behavior_logprobs and new_logprobs shapes must match")
    if not isinstance(assistant_masks, torch.Tensor) or assistant_masks.is_complex():
        raise TypeError("assistant_masks must be a real-valued or boolean tensor")
    if assistant_masks.shape != new_logprobs.shape:
        raise ValueError("assistant_masks shape must match log probabilities")
    if not bool(torch.isfinite(assistant_masks).all()) or not bool(
        ((assistant_masks == 0) | (assistant_masks == 1)).all()
    ):
        raise ValueError("assistant_masks must contain only finite zero/one values")
    if (z_pos is None) != (z_neg is None):
        raise ValueError("Provide both z_pos and z_neg or neither")

    dtype = (
        torch.float64
        if torch.float64 in (new_logprobs.dtype, behavior_logprobs.dtype)
        else torch.float32
    )
    current = new_logprobs.to(dtype=dtype)
    behavior = behavior_logprobs.detach().to(device=current.device, dtype=dtype)
    advs = torch.as_tensor(advantages, device=current.device, dtype=dtype).detach()
    mu = torch.as_tensor(rollout_masks, device=current.device, dtype=dtype).detach()
    if advs.shape != (current.shape[0],) or mu.shape != (current.shape[0],):
        raise ValueError("advantages and rollout_masks must have shape [sequences]")
    if not bool(torch.isfinite(advs).all()):
        raise ValueError("advantages must all be finite")
    if not bool(torch.isfinite(mu).all()) or not bool(((mu == 0) | (mu == 1)).all()):
        raise ValueError("rollout_masks must contain only finite zero/one values")

    tok_mask = assistant_masks.detach().to(device=current.device, dtype=dtype)
    if bool(((mu == 1) & (tok_mask.sum(dim=1) <= 0)).any()):
        raise ValueError("each active rollout requires at least one active token")

    eff_mask = tok_mask * mu[:, None]
    if z_pos is None or z_neg is None:
        zp = float((eff_mask * advs.clamp(min=0.0)[:, None]).sum().detach().cpu().item())
        zn = float((eff_mask * (-advs).clamp(min=0.0)[:, None]).sum().detach().cpu().item())
    else:
        zp = float(z_pos)
        zn = float(z_neg)
        if not math.isfinite(zp) or zp < 0.0 or not math.isfinite(zn) or zn < 0.0:
            raise ValueError("z_pos and z_neg must be finite and >= 0")

    active_all = tok_mask.bool()
    active_eff = eff_mask.bool()
    zeros = torch.zeros_like(current)
    log_rho = torch.where(active_all, (current - behavior).clamp(-20.0, 20.0), zeros)
    rho = log_rho.exp()
    rho_hat = rho.clamp(1.0 - low, 1.0 + high).detach()

    both_active = zp > 0.0 and zn > 0.0
    sign_scale = 0.5 if both_active else 1.0

    pos_mask = active_eff & (advs > 0.0)[:, None]
    neg_mask = active_eff & (advs < 0.0)[:, None]
    if zp > 0.0:
        loss_pos = (
            -(1.0 / zp) * torch.where(pos_mask, rho_hat * advs[:, None] * current, zeros).sum()
        )
    else:
        loss_pos = (current * 0.0).sum()
    if zn > 0.0:
        loss_neg = (1.0 / zn) * torch.where(
            neg_mask, rho_hat * advs.abs()[:, None] * current, zeros
        ).sum()
    else:
        loss_neg = (current * 0.0).sum()
    loss = sign_scale * (loss_pos + loss_neg) if (zp > 0.0 or zn > 0.0) else (current * 0.0).sum()
    if not bool(torch.isfinite(loss)):
        raise ValueError("CISPO batch loss is not finite")

    with torch.no_grad():
        active_tokens = eff_mask.sum()
        denom_tok = active_tokens.clamp(min=1.0)
        clipped = ((rho < (1.0 - low)) | (rho > (1.0 + high))) & active_eff
        metrics = {
            "loss": float(loss.detach().cpu().item()),
            "z_pos": zp,
            "z_neg": zn,
            "active_tokens": float(active_tokens.detach().cpu().item()),
            "rho_mean": float(
                (torch.where(active_eff, rho, zeros).sum() / denom_tok).detach().cpu().item()
            )
            if float(active_tokens.item()) > 0.0
            else 0.0,
            "clip_fraction": float((clipped.to(dtype).sum() / denom_tok).detach().cpu().item())
            if float(active_tokens.item()) > 0.0
            else 0.0,
            "sequences": float(current.shape[0]),
        }
    return loss, metrics
