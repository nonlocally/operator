"""Group-relative online RL loop (Dr. GRPO / PPO / CISPO / IS) over ``nlop.service``."""

from __future__ import annotations

import concurrent.futures
import inspect
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nlop.cookbook._protocols import (
    SamplingClientProtocol,
    TrainingClientProtocol,
    extract_checkpoint_uri,
    extract_metrics_and_loss,
    extract_model_input_tokens,
    make_adam_params,
    make_datum,
    make_model_input,
    make_sampling_params,
    make_tensor_data,
    resolve_future,
)
from nlop.cookbook.completers import ServiceTokenCompleter, TokenCompleter
from nlop.cookbook.env import (
    Env,
    EnvGroupBuilder,
    RLDataset,
    Trajectory,
    TrajectoryGroup,
    Transition,
)
from nlop.cookbook.supervised import cosine_lr_schedule
from nlop.rewards.protocol import RewardMeasurementFault
from nlop.rl_lora.loss import normalized_advantages
from nlop.telemetry import OptionalWandbLogger, append_jsonl, atomic_write_json

SUPPORTED_RL_LOSS_FNS: tuple[str, ...] = ("importance_sampling", "ppo", "dr_grpo", "cispo")
SUPPORTED_ADVANTAGE_MODES: tuple[str, ...] = ("dr_grpo", "group_std")
SUPPORTED_R3_MODES: tuple[str, ...] = ("off", "replay")


def _validate_finite_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number, got {type(value).__name__}")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return numeric


def _validate_int(value: Any, label: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{label} must be an int >= {minimum}, got {value!r}")
    return value


@dataclass(frozen=True)
class RLConfig:
    """Configuration for :func:`run_rl_loop`."""

    loss_fn: str = "dr_grpo"
    advantage_mode: str = "dr_grpo"
    group_size: int = 4
    num_steps: int = 10
    learning_rate: float = 1e-5
    min_learning_rate: float = 0.0
    warmup_steps: int = 0
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.0
    grad_clip_norm: float = 1.0
    max_tokens: int = 512
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    kl_coef: float = 0.0
    clip_epsilon: float = 0.2
    tis_cap: float | None = 2.0
    r3_mode: str = "off"
    penalize_truncated_failures: bool = False
    truncated_failure_penalty: float = -0.1
    max_consecutive_faults: int = 1
    save_every: int = 0
    publish_every: int = 0
    max_rollout_workers: int = 4
    max_turns_per_episode: int = 32
    skip_std_tol: float = 1e-6
    std_floor: float = 0.01
    adv_clip: float | None = 3.0
    log_dir: Path | str | None = None
    wandb_project: str | None = None
    wandb_entity: str | None = None
    run_name: str = "cookbook-rl"
    seed: int = 42
    pipeline_requests: bool = True
    timeout_seconds: float | None = None
    loss_fn_config: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.loss_fn not in SUPPORTED_RL_LOSS_FNS:
            raise ValueError(
                f"Unsupported loss_fn {self.loss_fn!r}; expected one of {SUPPORTED_RL_LOSS_FNS}"
            )
        if self.advantage_mode not in SUPPORTED_ADVANTAGE_MODES:
            raise ValueError(
                f"Unsupported advantage_mode {self.advantage_mode!r}; "
                f"expected one of {SUPPORTED_ADVANTAGE_MODES}"
            )
        if self.r3_mode not in SUPPORTED_R3_MODES:
            raise ValueError(
                f"Unsupported r3_mode {self.r3_mode!r}; expected one of {SUPPORTED_R3_MODES}"
            )
        _validate_int(self.group_size, "group_size", minimum=2)
        _validate_int(self.num_steps, "num_steps", minimum=1)
        _validate_int(self.warmup_steps, "warmup_steps", minimum=0)
        _validate_int(self.max_tokens, "max_tokens", minimum=1)
        _validate_int(self.max_consecutive_faults, "max_consecutive_faults", minimum=1)
        _validate_int(self.save_every, "save_every", minimum=0)
        _validate_int(self.publish_every, "publish_every", minimum=0)
        _validate_int(self.max_rollout_workers, "max_rollout_workers", minimum=1)
        _validate_int(self.max_turns_per_episode, "max_turns_per_episode", minimum=1)
        _validate_int(self.seed, "seed", minimum=0)

        lr = _validate_finite_float(self.learning_rate, "learning_rate")
        min_lr = _validate_finite_float(self.min_learning_rate, "min_learning_rate")
        if lr <= 0.0 or min_lr < 0.0 or min_lr > lr:
            raise ValueError("Invalid learning_rate / min_learning_rate")
        object.__setattr__(self, "learning_rate", lr)
        object.__setattr__(self, "min_learning_rate", min_lr)

        temp = _validate_finite_float(self.temperature, "temperature")
        top_p = _validate_finite_float(self.top_p, "top_p")
        kl = _validate_finite_float(self.kl_coef, "kl_coef")
        clip_eps = _validate_finite_float(self.clip_epsilon, "clip_epsilon")
        if temp < 0.0 or not 0.0 < top_p <= 1.0:
            raise ValueError("Invalid sampling temperature or top_p")
        if kl < 0.0:
            raise ValueError("kl_coef must be non-negative")
        if not 0.0 < clip_eps < 1.0:
            raise ValueError("clip_epsilon must be in (0, 1)")
        object.__setattr__(self, "temperature", temp)
        object.__setattr__(self, "top_p", top_p)
        object.__setattr__(self, "kl_coef", kl)
        object.__setattr__(self, "clip_epsilon", clip_eps)

        if self.tis_cap is not None:
            tis = _validate_finite_float(self.tis_cap, "tis_cap")
            if tis <= 0.0:
                raise ValueError("tis_cap must be positive when provided")
            object.__setattr__(self, "tis_cap", tis)

        pen = _validate_finite_float(
            self.truncated_failure_penalty, "truncated_failure_penalty"
        )
        object.__setattr__(self, "truncated_failure_penalty", pen)

        tol = _validate_finite_float(self.skip_std_tol, "skip_std_tol")
        floor = _validate_finite_float(self.std_floor, "std_floor")
        if tol < 0.0 or floor < 0.0:
            raise ValueError("skip_std_tol and std_floor must be non-negative")
        object.__setattr__(self, "skip_std_tol", tol)
        object.__setattr__(self, "std_floor", floor)

        if self.adv_clip is not None:
            aclip = _validate_finite_float(self.adv_clip, "adv_clip")
            if aclip <= 0.0:
                raise ValueError("adv_clip must be positive when provided")
            object.__setattr__(self, "adv_clip", aclip)

        if self.timeout_seconds is not None:
            timeout = _validate_finite_float(self.timeout_seconds, "timeout_seconds")
            if timeout <= 0.0:
                raise ValueError("timeout_seconds must be positive")
            object.__setattr__(self, "timeout_seconds", timeout)

        object.__setattr__(self, "loss_fn_config", dict(self.loss_fn_config))


@dataclass(frozen=True)
class RLStepMetrics:
    """Telemetry snapshot emitted for every RL step."""

    step: int
    loss: float | None
    learning_rate: float
    mean_reward: float
    min_reward: float
    max_reward: float
    num_groups: int
    active_groups: int
    skipped_zero_variance_groups: int
    num_datums: int
    total_completion_tokens: int
    truncated_rollouts: int
    optimizer_stepped: bool
    step_time_seconds: float
    checkpoint_uri: str | None = None
    sampler_weights_uri: str | None = None
    reward_faults: int = 0
    extra_metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "step": self.step,
            "learning_rate": self.learning_rate,
            "mean_reward": self.mean_reward,
            "min_reward": self.min_reward,
            "max_reward": self.max_reward,
            "num_groups": self.num_groups,
            "active_groups": self.active_groups,
            "skipped_zero_variance_groups": self.skipped_zero_variance_groups,
            "num_datums": self.num_datums,
            "total_completion_tokens": self.total_completion_tokens,
            "truncated_rollouts": self.truncated_rollouts,
            "optimizer_stepped": self.optimizer_stepped,
            "step_time_seconds": self.step_time_seconds,
            "reward_faults": self.reward_faults,
        }
        if self.loss is not None:
            doc["loss"] = self.loss
        if self.checkpoint_uri is not None:
            doc["checkpoint_uri"] = self.checkpoint_uri
        if self.sampler_weights_uri is not None:
            doc["sampler_weights_uri"] = self.sampler_weights_uri
        for key, val in self.extra_metrics.items():
            doc.setdefault(key, val)
        return doc


def compute_group_advantages(
    rewards: Sequence[float],
    *,
    mode: str = "dr_grpo",
    skip_std_tol: float = 1e-6,
    std_floor: float = 0.01,
    adv_clip: float | None = 3.0,
) -> tuple[list[float], bool]:
    """Compute group-relative advantages with zero-variance degeneracy detection.

    - ``dr_grpo`` (default): unscaled centered advantages ``r_i - mean(r)``,
      eliminating difficulty bias where tiny reward variance gets amplified.
    - ``group_std``: standardized ``(r_i - mean(r)) / max(std, std_floor)``
      (reusing ``nlop.rl_lora.loss.normalized_advantages`` when unclipped and
      unfloored, and clipping to ``[-adv_clip, adv_clip]`` when configured).

    Returns ``(advantages, has_signal)``. When the group population standard
    deviation is at or below ``skip_std_tol``, returns ``([0.0, ...], False)``
    so callers skip degenerate zero-variance groups cleanly.
    """
    if mode not in SUPPORTED_ADVANTAGE_MODES:
        raise ValueError(
            f"Unsupported advantage mode {mode!r}; expected one of {SUPPORTED_ADVANTAGE_MODES}"
        )
    if isinstance(rewards, (str, bytes, bytearray)):
        raise TypeError("rewards must be a sequence of finite floats")
    vals = [_validate_finite_float(r, "reward") for r in rewards]
    if len(vals) < 2:
        raise ValueError("Group advantages require at least 2 rewards")

    # Validate overflow-safe variance signal via ``nlop.rl_lora.loss.normalized_advantages``.
    std_advs, non_degenerate = normalized_advantages(vals)
    if not non_degenerate:
        return [0.0] * len(vals), False

    mean = math.fsum(vals) / len(vals)
    centered = [r - mean for r in vals]
    var = math.fsum(c * c for c in centered) / len(centered)
    std = math.sqrt(max(0.0, var))
    if std <= skip_std_tol:
        return [0.0] * len(vals), False

    if mode == "dr_grpo":
        return centered, True

    if std_floor <= 0.0 and adv_clip is None:
        return std_advs, True

    denom = max(std, float(std_floor))
    if adv_clip is not None:
        clip = float(adv_clip)
        return [max(-clip, min(clip, c / denom)) for c in centered], True
    return [c / denom for c in centered], True


def _coerce_routed_experts_tensor(
    raw: Any,
    *,
    seq_len: int | None = None,
    action_len: int | None = None,
    prompt_pad: int = 0,
) -> Any:
    """Normalize captured ``routed_experts`` into a ``TensorData`` aligned to ``seq_len``.

    When ``raw`` contains one routing row per generated action token (length ``action_len``)
    and ``prompt_pad > 0`` (``seq_len == prompt_pad + action_len``), left-pads the
    zero-weight prompt prefix with ``prompt_pad`` zero-filled rows so the resulting
    tensor has exact shape ``(seq_len, *per_token_dims)`` matching ``model_input``.
    """
    if hasattr(raw, "data") and hasattr(raw, "dtype"):
        flat_vals = [int(v) for v in raw.data]
        dtype = str(raw.dtype)
        shape = tuple(int(d) for d in raw.shape) if getattr(raw, "shape", None) else (len(flat_vals),)
    elif isinstance(raw, Mapping) and "data" in raw and "dtype" in raw:
        flat_vals = [int(v) for v in raw["data"]]
        dtype = str(raw["dtype"])
        shape = (
            tuple(int(d) for d in raw["shape"])
            if raw.get("shape") is not None
            else (len(flat_vals),)
        )
    else:
        shape_dims: list[int] = []
        cur: Any = raw
        while isinstance(cur, Sequence) and not isinstance(cur, (str, bytes, bytearray)):
            shape_dims.append(len(cur))
            if not cur:
                break
            cur = cur[0]

        flat_vals = []

        def _walk(node: Any) -> None:
            if isinstance(node, Sequence) and not isinstance(node, (str, bytes, bytearray)):
                for child in node:
                    _walk(child)
            else:
                if isinstance(node, bool) or not isinstance(node, int):
                    raise ValueError(f"routed_experts entries must be ints, got {node!r}")
                flat_vals.append(node)

        _walk(raw)
        if not flat_vals:
            return make_tensor_data((), dtype="uint8", shape=tuple(shape_dims) or (0,))
        max_val = max(flat_vals)
        min_val = min(flat_vals)
        if min_val < 0:
            raise ValueError(f"routed_experts expert index cannot be negative: {min_val}")
        dtype = "uint8" if max_val <= 255 else "uint16"
        expected = math.prod(shape_dims) if shape_dims else 0
        shape = tuple(shape_dims) if expected == len(flat_vals) else (len(flat_vals),)

    if seq_len is not None and shape and shape[0] != seq_len:
        row_width = math.prod(shape[1:]) if len(shape) > 1 else 1
        if (
            action_len is not None
            and shape[0] == action_len
            and prompt_pad > 0
            and prompt_pad + action_len == seq_len
        ):
            pad_elems = [0] * (prompt_pad * row_width)
            flat_vals = pad_elems + flat_vals
            shape = (seq_len, *shape[1:])
        elif prompt_pad == 0 and action_len is not None and shape[0] == action_len and seq_len == action_len - 1:
            flat_vals = flat_vals[: seq_len * row_width]
            shape = (seq_len, *shape[1:])

    return make_tensor_data(flat_vals, dtype=dtype, shape=shape)  # type: ignore[arg-type]


def trajectories_to_datums(
    groups: Sequence[TrajectoryGroup],
    advantages: Sequence[Sequence[float | Sequence[float]]],
    *,
    include_routed_experts: bool = False,
    drop_zero_advantage: bool = True,
    token_weight: float = 1.0,
) -> list[Any]:
    """Convert rollout ``TrajectoryGroup``s and advantages into shifted RL ``Datum``s.

    Each transition with prompt length ``P`` and action length ``A`` produces a
    causal-LM shifted ``Datum`` of length ``L = P + A - 1``:

    - ``model_input`` = ``ModelInput.from_ints((prompt + action)[:-1])``
    - ``target_tokens`` = ``(prompt + action)[1:]`` (``int64``)
    - ``logprobs`` = ``0.0`` on prompt prefix positions, behavior ``action_logprobs`` on action
    - ``advantages`` = ``0.0`` on prompt prefix positions, scalar or per-token advantage on action
    - ``weights`` = ``0.0`` on prompt prefix positions, ``token_weight`` on action positions
    - ``routed_experts`` (optional): attached when ``include_routed_experts=True`` and present
    """
    if len(groups) != len(advantages):
        raise ValueError(
            f"groups length ({len(groups)}) != advantages length ({len(advantages)})"
        )
    tw = _validate_finite_float(token_weight, "token_weight")
    if tw <= 0.0:
        raise ValueError("token_weight must be positive")

    datums: list[Any] = []
    for group_idx, (group, group_advs) in enumerate(zip(groups, advantages)):
        if len(group.trajectories) != len(group_advs):
            raise ValueError(
                f"group[{group_idx}] trajectories ({len(group.trajectories)}) != "
                f"advantages ({len(group_advs)})"
            )
        for traj, traj_adv in zip(group.trajectories, group_advs):
            is_per_token_adv = isinstance(traj_adv, Sequence) and not isinstance(
                traj_adv, (str, bytes, bytearray)
            )
            if is_per_token_adv:
                per_tok_advs = [
                    _validate_finite_float(a, "token_advantage") for a in traj_adv
                ]
                if drop_zero_advantage and all(a == 0.0 for a in per_tok_advs):
                    continue
                scalar_adv = 0.0
            else:
                scalar_adv = _validate_finite_float(traj_adv, "trajectory_advantage")
                if drop_zero_advantage and scalar_adv == 0.0:
                    continue
                per_tok_advs = []

            for transition in traj.transitions:
                action_tokens = transition.action_tokens
                if not action_tokens:
                    continue
                prompt_tokens = extract_model_input_tokens(transition.observation)
                full_tokens = prompt_tokens + action_tokens
                if len(full_tokens) < 2:
                    continue

                if transition.action_logprobs is not None:
                    action_lps = list(transition.action_logprobs)
                else:
                    action_lps = [0.0] * len(action_tokens)

                if is_per_token_adv:
                    if len(per_tok_advs) != len(action_tokens):
                        raise ValueError(
                            f"Per-token advantage length ({len(per_tok_advs)}) != "
                            f"action_tokens length ({len(action_tokens)})"
                        )
                    action_advs = per_tok_advs
                else:
                    action_advs = [scalar_adv] * len(action_tokens)

                if prompt_tokens:
                    prompt_pad = len(prompt_tokens) - 1
                    lps_shifted = [0.0] * prompt_pad + action_lps
                    advs_shifted = [0.0] * prompt_pad + action_advs
                    weights_shifted = [0.0] * prompt_pad + [tw] * len(action_tokens)
                else:
                    # Empty prompt: token 0 has no predecessor, supervise positions 1..A-1.
                    lps_shifted = action_lps[1:]
                    advs_shifted = action_advs[1:]
                    weights_shifted = [tw] * (len(action_tokens) - 1)

                input_tokens = full_tokens[:-1]
                target_tokens = full_tokens[1:]
                assert (
                    len(input_tokens)
                    == len(target_tokens)
                    == len(lps_shifted)
                    == len(advs_shifted)
                    == len(weights_shifted)
                )

                loss_inputs: dict[str, Any] = {
                    "target_tokens": make_tensor_data(target_tokens, dtype="int64"),
                    "logprobs": make_tensor_data(lps_shifted, dtype="float32"),
                    "advantages": make_tensor_data(advs_shifted, dtype="float32"),
                    "weights": make_tensor_data(weights_shifted, dtype="float32"),
                }
                if transition.action_ref_logprobs is not None:
                    ref_action_lps = list(transition.action_ref_logprobs)
                    if prompt_tokens:
                        ref_lps_shifted = [0.0] * (len(prompt_tokens) - 1) + ref_action_lps
                    else:
                        ref_lps_shifted = ref_action_lps[1:]
                    loss_inputs["ref_logprobs"] = make_tensor_data(
                        ref_lps_shifted, dtype="float32"
                    )
                if include_routed_experts and transition.routed_experts is not None:
                    loss_inputs["routed_experts"] = _coerce_routed_experts_tensor(
                        transition.routed_experts,
                        seq_len=len(input_tokens),
                        action_len=len(action_tokens),
                        prompt_pad=len(prompt_tokens) - 1 if prompt_tokens else 0,
                    )
                datums.append(make_datum(make_model_input(input_tokens), loss_inputs))

    return datums


def _complete_with_optional_seed(
    completer: TokenCompleter,
    obs: Any,
    stop_cond: Sequence[int | str],
    seed: int | None,
) -> Any:
    if seed is None:
        return completer.complete(obs, stop=stop_cond)
    fn = completer.complete
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(obs, stop=stop_cond)
    accepts_seed = "seed" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if accepts_seed:
        return fn(obs, stop=stop_cond, seed=seed)
    return fn(obs, stop=stop_cond)


def rollout_env(
    env: Env,
    completer: TokenCompleter,
    *,
    max_turns: int = 32,
    rollout_seed: int | None = None,
) -> Trajectory:
    """Execute one episode of ``env`` using ``completer``."""
    _validate_int(max_turns, "max_turns", minimum=1)
    obs, stop_cond = env.initial_observation()
    transitions: list[Transition] = []

    for turn_idx in range(max_turns):
        turn_seed = (rollout_seed + turn_idx * 997) if rollout_seed is not None else None
        completion = _complete_with_optional_seed(completer, obs, stop_cond, turn_seed)
        step_res = env.step(completion.tokens)
        transitions.append(
            Transition(
                observation=obs,
                action_tokens=completion.tokens,
                action_logprobs=completion.logprobs,
                reward=step_res.reward,
                episode_done=step_res.episode_done,
                metrics=step_res.metrics,
                routed_experts=completion.routed_experts,
                stop_reason=completion.stop_reason,
                routed_experts_blob_ref=completion.routed_experts_blob_ref,
            )
        )
        obs = step_res.next_observation
        stop_cond = step_res.next_stop_condition
        if step_res.episode_done or obs is None:
            break

    return Trajectory(transitions=tuple(transitions), final_observation=obs)


def _call_compute_group_rewards(
    builder: EnvGroupBuilder,
    trajectories: Sequence[Trajectory],
    *,
    step: int | None,
    policy_version: int | None,
) -> Sequence[tuple[float, dict[str, float]]]:
    fn = builder.compute_group_rewards
    extra: dict[str, Any] = {}
    if step is not None:
        extra["step"] = step
    if policy_version is not None:
        extra["policy_version"] = policy_version
    if not extra:
        return fn(trajectories)
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(trajectories)
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if accepts_var_kw:
        return fn(trajectories, **extra)
    filtered = {k: v for k, v in extra.items() if k in sig.parameters}
    return fn(trajectories, **filtered)


def rollout_group(
    builder: EnvGroupBuilder,
    completer: TokenCompleter,
    *,
    max_workers: int = 4,
    max_turns: int = 32,
    step: int | None = None,
    policy_version: int | None = None,
    group_seed: int | None = None,
) -> TrajectoryGroup:
    """Roll out every ``Env`` in ``builder`` (concurrently) and score the resulting group."""
    envs = list(builder.make_envs())
    if not envs:
        raise ValueError("EnvGroupBuilder.make_envs() returned zero environments")

    rollout_seeds = [
        (group_seed + idx * 1_000_003) if group_seed is not None else None
        for idx in range(len(envs))
    ]
    workers = min(max(1, int(max_workers)), len(envs))
    if workers <= 1 or len(envs) == 1:
        trajectories = [
            rollout_env(env, completer, max_turns=max_turns, rollout_seed=r_seed)
            for env, r_seed in zip(envs, rollout_seeds)
        ]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(rollout_env, env, completer, max_turns=max_turns, rollout_seed=r_seed)
                for env, r_seed in zip(envs, rollout_seeds)
            ]
            trajectories = [fut.result() for fut in futures]

    # Fail-closed: let RewardMeasurementFault / RewardSourceError propagate directly!
    scored = list(
        _call_compute_group_rewards(
            builder,
            trajectories,
            step=step,
            policy_version=policy_version,
        )
    )
    if len(scored) != len(trajectories):
        raise ValueError(
            f"compute_group_rewards returned {len(scored)} items for "
            f"{len(trajectories)} trajectories"
        )

    final_rewards = tuple(float(r) for r, _ in scored)
    per_metrics = tuple(dict(m) for _, m in scored)
    mean_final = math.fsum(final_rewards) / len(final_rewards)
    return TrajectoryGroup(
        trajectories=tuple(trajectories),
        final_rewards=final_rewards,
        metrics={"mean_final_reward": mean_final},
        per_trajectory_metrics=per_metrics,
        group_id=getattr(builder, "group_id", None),
    )


def _build_rl_loss_fn_config(config: RLConfig) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "kl_coef": config.kl_coef,
        "clip_epsilon": config.clip_epsilon,
        "r3_mode": config.r3_mode,
        "max_tokens": config.max_tokens,
    }
    if config.loss_fn == "dr_grpo":
        cfg["max_completion_tokens"] = config.max_tokens
    if config.tis_cap is not None:
        cfg["tis_cap"] = config.tis_cap
    cfg.update(config.loss_fn_config)
    return cfg


def _is_zero_advantage(adv: float | Sequence[float]) -> bool:
    """Return True when a scalar or per-token advantage is identically zero."""
    if isinstance(adv, Sequence) and not isinstance(adv, (str, bytes, bytearray)):
        return all(_validate_finite_float(a, "token_advantage") == 0.0 for a in adv)
    return _validate_finite_float(adv, "trajectory_advantage") == 0.0


def _attach_reference_logprobs(
    groups: Sequence[TrajectoryGroup],
    ref_sampling_client: SamplingClientProtocol,
    *,
    advantages: Sequence[Sequence[float | Sequence[float]]] | None = None,
    timeout: float | None = None,
) -> list[TrajectoryGroup]:
    """Score non-zero-advantage trajectories under ``ref_sampling_client`` for ``ref_logprobs``."""
    pending: list[tuple[int, int, int, int, int, Any]] = []
    for g_idx, group in enumerate(groups):
        group_advs = advantages[g_idx] if advantages is not None else None
        for t_idx, traj in enumerate(group.trajectories):
            if group_advs is not None and _is_zero_advantage(group_advs[t_idx]):
                continue
            for tr_idx, tr in enumerate(traj.transitions):
                if not tr.action_tokens:
                    continue
                prompt_tokens = extract_model_input_tokens(tr.observation)
                full_tokens = prompt_tokens + tr.action_tokens
                if len(full_tokens) < 2:
                    continue
                fut = ref_sampling_client.compute_logprobs(make_model_input(full_tokens))
                pending.append(
                    (g_idx, t_idx, tr_idx, len(prompt_tokens), len(tr.action_tokens), fut)
                )

    ref_by_key: dict[tuple[int, int, int], tuple[float, ...]] = {}
    for g_idx, t_idx, tr_idx, p_len, a_len, fut in pending:
        raw_lps = resolve_future(fut, timeout=timeout)
        full_len = p_len + a_len
        if len(raw_lps) == full_len:
            action_slice = raw_lps[p_len:full_len]
        elif len(raw_lps) == full_len - 1 and p_len >= 1:
            action_slice = raw_lps[p_len - 1 : full_len - 1]
        else:
            raise ValueError(
                f"ref_sampling_client.compute_logprobs returned {len(raw_lps)} entries "
                f"for sequence length {full_len}"
            )
        cleaned: list[float] = []
        for idx, lp in enumerate(action_slice):
            if lp is None:
                if p_len == 0 and idx == 0:
                    cleaned.append(0.0)
                    continue
                raise ValueError(
                    f"ref_sampling_client.compute_logprobs returned None at action token {idx}"
                )
            cleaned.append(_validate_finite_float(lp, f"ref_logprob[{idx}]"))
        ref_by_key[(g_idx, t_idx, tr_idx)] = tuple(cleaned)

    updated_groups: list[TrajectoryGroup] = []
    for g_idx, group in enumerate(groups):
        updated_trajs: list[Trajectory] = []
        for t_idx, traj in enumerate(group.trajectories):
            updated_trs: list[Transition] = []
            for tr_idx, tr in enumerate(traj.transitions):
                ref_lps = ref_by_key.get((g_idx, t_idx, tr_idx))
                if ref_lps is None:
                    updated_trs.append(tr)
                else:
                    updated_trs.append(
                        Transition(
                            observation=tr.observation,
                            action_tokens=tr.action_tokens,
                            action_logprobs=tr.action_logprobs,
                            reward=tr.reward,
                            episode_done=tr.episode_done,
                            metrics=tr.metrics,
                            routed_experts=tr.routed_experts,
                            stop_reason=tr.stop_reason,
                            routed_experts_blob_ref=tr.routed_experts_blob_ref,
                            action_ref_logprobs=ref_lps,
                        )
                    )
            updated_trajs.append(
                Trajectory(
                    transitions=tuple(updated_trs),
                    final_observation=traj.final_observation,
                )
            )
        updated_groups.append(
            TrajectoryGroup(
                trajectories=tuple(updated_trajs),
                final_rewards=group.final_rewards,
                metrics=group.metrics,
                per_trajectory_metrics=group.per_trajectory_metrics,
                group_id=group.group_id,
            )
        )
    return updated_groups


def run_rl_loop(
    training_client: TrainingClientProtocol,
    dataset: RLDataset,
    config: RLConfig,
    *,
    ref_sampling_client: SamplingClientProtocol | None = None,
) -> list[RLStepMetrics]:
    """Run online group-relative RL loop over ``dataset`` via ``training_client``.

    Loop per step:
      1. When ``kl_coef > 0``, snapshot the frozen initial step-0 reference policy
         (unless ``ref_sampling_client`` is provided) for true K3 KL regularization.
      2. Publish latest policy weights and obtain a ``SamplingClient``.
      3. Execute concurrent group rollouts and batch-score rewards (fail-closed on
         ``RewardMeasurementFault`` / ``RewardSourceError``; NEVER convert faults to ``0.0``).
      4. Compute group advantages (skipping zero-variance groups cleanly) and score
         frozen ``ref_logprobs`` when ``kl_coef > 0``.
      5. Build shifted RL ``Datum``s and run ``forward_backward`` + ``optim_step``.
      6. Save periodic state/sampler checkpoints and append atomic JSONL metrics.
    """
    dataset_len = len(dataset)
    if dataset_len <= 0:
        raise ValueError("RLDataset must be non-empty")

    log_dir = Path(config.log_dir) if config.log_dir is not None else None
    metrics_jsonl = log_dir / "metrics.jsonl" if log_dir is not None else None
    loss_fn_cfg = _build_rl_loss_fn_config(config)

    wb = OptionalWandbLogger.create(
        project=config.wandb_project,
        entity=config.wandb_entity,
        name=config.run_name,
        config={
            "mode": "rl",
            "loss_fn": config.loss_fn,
            "advantage_mode": config.advantage_mode,
            "group_size": config.group_size,
            "num_steps": config.num_steps,
            "learning_rate": config.learning_rate,
            "kl_coef": config.kl_coef,
            "tis_cap": config.tis_cap,
            "r3_mode": config.r3_mode,
            "seed": config.seed,
        },
        dir=log_dir,
    )

    history: list[RLStepMetrics] = []
    consecutive_faults = 0
    policy_version = 0
    owns_ref_sampler = False
    frozen_ref_client = ref_sampling_client

    try:
        if config.kl_coef > 0.0 and frozen_ref_client is None:
            frozen_ref_client = resolve_future(
                training_client.save_weights_and_get_sampling_client(name="ref-step-0"),
                timeout=config.timeout_seconds,
            )
            owns_ref_sampler = True
        for step_idx in range(config.num_steps):
            t0 = time.monotonic()
            step_num = step_idx + 1
            lr = cosine_lr_schedule(
                step_idx,
                total_steps=config.num_steps,
                base_lr=config.learning_rate,
                min_lr=config.min_learning_rate,
                warmup_steps=config.warmup_steps,
            )

            sampling_client = resolve_future(
                training_client.save_weights_and_get_sampling_client(
                    name=f"rl-step-{step_num:06d}"
                ),
                timeout=config.timeout_seconds,
            )
            groups: list[TrajectoryGroup] = []
            try:
                sampling_params = make_sampling_params(
                    max_tokens=config.max_tokens,
                    temperature=config.temperature,
                    top_p=config.top_p,
                    top_k=config.top_k,
                    seed=config.seed + step_idx,
                    logprobs=True,
                    return_routed_experts=(config.r3_mode == "replay"),
                )
                completer = ServiceTokenCompleter(
                    sampling_client,
                    sampling_params,
                    timeout=config.timeout_seconds,
                )

                builders = list(dataset.get_batch(step_idx))
                if not builders:
                    raise ValueError(f"RLDataset.get_batch({step_idx}) returned zero builders")

                for group_idx, builder in enumerate(builders):
                    group_seed = config.seed + step_idx * 100_000_007 + group_idx * 100_003
                    groups.append(
                        rollout_group(
                            builder,
                            completer,
                            max_workers=config.max_rollout_workers,
                            max_turns=config.max_turns_per_episode,
                            step=step_num,
                            policy_version=policy_version,
                            group_seed=group_seed,
                        )
                    )
            except RewardMeasurementFault:
                consecutive_faults += 1
                if consecutive_faults >= config.max_consecutive_faults:
                    raise
                fault_metrics = RLStepMetrics(
                    step=step_num,
                    loss=None,
                    learning_rate=lr,
                    mean_reward=0.0,
                    min_reward=0.0,
                    max_reward=0.0,
                    num_groups=len(builders),
                    active_groups=0,
                    skipped_zero_variance_groups=0,
                    num_datums=0,
                    total_completion_tokens=0,
                    truncated_rollouts=0,
                    optimizer_stepped=False,
                    step_time_seconds=time.monotonic() - t0,
                    reward_faults=1,
                )
                history.append(fault_metrics)
                record = fault_metrics.to_dict()
                wb.log(record, step=step_num)
                if metrics_jsonl is not None:
                    append_jsonl(metrics_jsonl, record)
                continue
            finally:
                if hasattr(sampling_client, "close") and callable(sampling_client.close):
                    sampling_client.close()

            consecutive_faults = 0

            all_rewards: list[float] = []
            active_groups: list[TrajectoryGroup] = []
            active_advs: list[list[float]] = []
            skipped_zero_var = 0
            total_comp_tokens = 0
            truncated_count = 0

            for group in groups:
                raw_rewards = group.get_total_rewards()
                adjusted_rewards: list[float] = []
                for traj, r in zip(group.trajectories, raw_rewards):
                    total_comp_tokens += traj.total_action_tokens
                    if traj.truncated:
                        truncated_count += 1
                    if config.penalize_truncated_failures and traj.truncated and r <= 0.0:
                        adjusted_rewards.append(r + config.truncated_failure_penalty)
                    else:
                        adjusted_rewards.append(r)

                all_rewards.extend(adjusted_rewards)
                if len(adjusted_rewards) < 2:
                    skipped_zero_var += 1
                    continue

                advs, has_signal = compute_group_advantages(
                    adjusted_rewards,
                    mode=config.advantage_mode,
                    skip_std_tol=config.skip_std_tol,
                    std_floor=config.std_floor,
                    adv_clip=config.adv_clip,
                )
                if not has_signal:
                    skipped_zero_var += 1
                    continue
                active_groups.append(group)
                active_advs.append(advs)

            if config.kl_coef > 0.0 and frozen_ref_client is not None and active_groups:
                active_groups = _attach_reference_logprobs(
                    active_groups,
                    frozen_ref_client,
                    advantages=active_advs,
                    timeout=config.timeout_seconds,
                )

            datums = trajectories_to_datums(
                active_groups,
                active_advs,
                include_routed_experts=(config.r3_mode == "replay"),
            )

            loss: float | None = None
            extra: dict[str, float] = {}
            optimizer_stepped = False

            if datums:
                adam = make_adam_params(
                    learning_rate=lr,
                    beta1=config.beta1,
                    beta2=config.beta2,
                    eps=config.eps,
                    weight_decay=config.weight_decay,
                    grad_clip_norm=config.grad_clip_norm,
                )
                if config.pipeline_requests:
                    fb_future = training_client.forward_backward(
                        datums, config.loss_fn, loss_fn_config=loss_fn_cfg
                    )
                    opt_future = training_client.optim_step(adam)
                    fb_res = resolve_future(fb_future, timeout=config.timeout_seconds)
                    resolve_future(opt_future, timeout=config.timeout_seconds)
                else:
                    fb_res = resolve_future(
                        training_client.forward_backward(
                            datums, config.loss_fn, loss_fn_config=loss_fn_cfg
                        ),
                        timeout=config.timeout_seconds,
                    )
                    resolve_future(
                        training_client.optim_step(adam),
                        timeout=config.timeout_seconds,
                    )
                loss, fb_metrics = extract_metrics_and_loss(fb_res)
                extra = {k: v for k, v in fb_metrics.items() if k != "loss"}
                optimizer_stepped = True
                policy_version += 1

            ckpt_uri: str | None = None
            if config.save_every > 0 and step_num % config.save_every == 0:
                ckpt_res = resolve_future(
                    training_client.save_state(f"step-{step_num:06d}"),
                    timeout=config.timeout_seconds,
                )
                ckpt_uri = extract_checkpoint_uri(ckpt_res)

            sampler_uri: str | None = None
            if config.publish_every > 0 and step_num % config.publish_every == 0:
                pub_res = resolve_future(
                    training_client.save_weights_for_sampler(f"step-{step_num:06d}"),
                    timeout=config.timeout_seconds,
                )
                sampler_uri = extract_checkpoint_uri(pub_res)

            mean_r = math.fsum(all_rewards) / len(all_rewards) if all_rewards else 0.0
            min_r = min(all_rewards) if all_rewards else 0.0
            max_r = max(all_rewards) if all_rewards else 0.0

            step_metrics = RLStepMetrics(
                step=step_num,
                loss=loss,
                learning_rate=lr,
                mean_reward=mean_r,
                min_reward=min_r,
                max_reward=max_r,
                num_groups=len(groups),
                active_groups=len(active_groups),
                skipped_zero_variance_groups=skipped_zero_var,
                num_datums=len(datums),
                total_completion_tokens=total_comp_tokens,
                truncated_rollouts=truncated_count,
                optimizer_stepped=optimizer_stepped,
                step_time_seconds=time.monotonic() - t0,
                checkpoint_uri=ckpt_uri,
                sampler_weights_uri=sampler_uri,
                reward_faults=0,
                extra_metrics=extra,
            )
            history.append(step_metrics)

            record = step_metrics.to_dict()
            wb.log(record, step=step_num)
            if metrics_jsonl is not None:
                append_jsonl(metrics_jsonl, record)

        if log_dir is not None:
            atomic_write_json(
                log_dir / "summary.json",
                {
                    "mode": "rl",
                    "run_name": config.run_name,
                    "loss_fn": config.loss_fn,
                    "steps_completed": len(history),
                    "optimizer_steps": sum(1 for m in history if m.optimizer_stepped),
                    "final_mean_reward": history[-1].mean_reward if history else None,
                },
            )
    finally:
        if owns_ref_sampler and frozen_ref_client is not None:
            close_fn = getattr(frozen_ref_client, "close", None)
            if callable(close_fn):
                close_fn()
        wb.finish()

    return history
