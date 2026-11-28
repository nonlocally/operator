"""Grouped advantages and a completion-only clipped policy objective.

Torch is an optional runtime dependency. Importing this module and computing
group advantages require only the standard library.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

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
