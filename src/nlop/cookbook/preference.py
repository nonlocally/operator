"""Preference optimization (DPO) and on-policy reverse-KL distillation loops."""

from __future__ import annotations

import math
import random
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
    make_adam_params,
    make_datum,
    make_model_input,
    make_sampling_params,
    make_tensor_data,
    resolve_future,
)
from nlop.cookbook.completers import ServiceTokenCompleter
from nlop.cookbook.env import Trajectory, TrajectoryGroup, Transition
from nlop.cookbook.renderers import Message, Renderer, TrainOnWhat, coerce_message, coerce_messages
from nlop.cookbook.rl_loop import trajectories_to_datums
from nlop.cookbook.supervised import cosine_lr_schedule
from nlop.telemetry import OptionalWandbLogger, append_jsonl, atomic_write_json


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


def _extract_shifted_logprobs(
    raw_logprobs: Sequence[float | None],
    *,
    num_tokens: int,
    weights_shifted: Sequence[float],
    label: str,
) -> list[float]:
    """Align ``SamplingClient.compute_logprobs`` output to ``target_tokens = tokens[1:]``."""
    expected_shifted = num_tokens - 1
    if len(raw_logprobs) == num_tokens:
        sliced = raw_logprobs[1:]
    elif len(raw_logprobs) == expected_shifted:
        sliced = raw_logprobs
    else:
        raise ValueError(
            f"{label}: expected {num_tokens} (or {expected_shifted}) logprobs, "
            f"got {len(raw_logprobs)}"
        )

    aligned: list[float] = []
    for idx, (lp, w) in enumerate(zip(sliced, weights_shifted)):
        if lp is None:
            if w > 0.0:
                raise ValueError(f"{label}[{idx}] is None at supervised position (weight={w})")
            aligned.append(0.0)
        else:
            aligned.append(_validate_finite_float(lp, f"{label}[{idx}]"))
    return aligned


# ---------------------------------------------------------------------------
# Direct Preference Optimization (DPO)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PreferencePair:
    """One paired preference example ``(prompt, chosen, rejected)`` for DPO."""

    prompt: tuple[Message, ...]
    chosen: Message
    rejected: Message
    pair_id: str | None = None

    @classmethod
    def from_raw(cls, item: PreferencePair | Mapping[str, Any]) -> PreferencePair:
        if isinstance(item, PreferencePair):
            return item
        if not isinstance(item, Mapping):
            raise TypeError(f"Expected PreferencePair or mapping, got {type(item).__name__}")

        raw_prompt = item.get("prompt")
        if isinstance(raw_prompt, str):
            prompt_msgs: list[Message] = []
            if item.get("system"):
                prompt_msgs.append(Message(role="system", content=str(item["system"])))
            prompt_msgs.append(Message(role="user", content=raw_prompt))
        elif isinstance(raw_prompt, Sequence) and not isinstance(raw_prompt, (bytes, bytearray)):
            prompt_msgs = coerce_messages(raw_prompt)
        else:
            raise ValueError("PreferencePair requires string or message-sequence 'prompt'")

        def _as_assistant(val: Any, key: str) -> Message:
            if isinstance(val, Message):
                return val
            if isinstance(val, Mapping):
                return coerce_message(val)
            if isinstance(val, str):
                return Message(role="assistant", content=val)
            raise ValueError(f"PreferencePair.{key} must be str, Message, or dict")

        return cls(
            prompt=tuple(prompt_msgs),
            chosen=_as_assistant(item["chosen"], "chosen"),
            rejected=_as_assistant(item["rejected"], "rejected"),
            pair_id=str(item["id"]) if item.get("id") is not None else item.get("pair_id"),
        )


@dataclass(frozen=True)
class DPOConfig:
    """Configuration for :func:`run_dpo_loop`."""

    beta: float = 0.1
    learning_rate: float = 5e-5
    min_learning_rate: float = 0.0
    warmup_steps: int = 0
    epochs: int = 1
    max_steps: int | None = None
    batch_size: int = 4
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.0
    grad_clip_norm: float = 1.0
    ref_logprobs_key: str = "ref_logprobs"
    save_every: int = 0
    publish_every: int = 0
    log_dir: Path | str | None = None
    wandb_project: str | None = None
    wandb_entity: str | None = None
    run_name: str = "cookbook-dpo"
    seed: int = 42
    shuffle: bool = True
    pipeline_requests: bool = True
    timeout_seconds: float | None = None

    def __post_init__(self) -> None:
        beta = _validate_finite_float(self.beta, "beta")
        if beta <= 0.0:
            raise ValueError("DPO beta must be positive")
        object.__setattr__(self, "beta", beta)

        lr = _validate_finite_float(self.learning_rate, "learning_rate")
        min_lr = _validate_finite_float(self.min_learning_rate, "min_learning_rate")
        if lr <= 0.0 or min_lr < 0.0 or min_lr > lr:
            raise ValueError("Invalid learning_rate / min_learning_rate")
        object.__setattr__(self, "learning_rate", lr)
        object.__setattr__(self, "min_learning_rate", min_lr)

        _validate_int(self.warmup_steps, "warmup_steps", minimum=0)
        _validate_int(self.epochs, "epochs", minimum=1)
        if self.max_steps is not None:
            _validate_int(self.max_steps, "max_steps", minimum=1)
        _validate_int(self.batch_size, "batch_size", minimum=1)
        _validate_int(self.save_every, "save_every", minimum=0)
        _validate_int(self.publish_every, "publish_every", minimum=0)
        _validate_int(self.seed, "seed", minimum=0)
        if not isinstance(self.ref_logprobs_key, str) or not self.ref_logprobs_key.strip():
            raise ValueError("ref_logprobs_key must be a non-empty string")
        if self.timeout_seconds is not None:
            timeout = _validate_finite_float(self.timeout_seconds, "timeout_seconds")
            if timeout <= 0.0:
                raise ValueError("timeout_seconds must be positive")
            object.__setattr__(self, "timeout_seconds", timeout)


@dataclass(frozen=True)
class DPOStepMetrics:
    """Telemetry snapshot emitted for every completed DPO step."""

    step: int
    epoch: int
    loss: float
    learning_rate: float
    num_pairs: int
    mean_ref_chosen_logprob: float
    mean_ref_rejected_logprob: float
    step_time_seconds: float
    checkpoint_uri: str | None = None
    sampler_weights_uri: str | None = None
    extra_metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "step": self.step,
            "epoch": self.epoch,
            "loss": self.loss,
            "learning_rate": self.learning_rate,
            "num_pairs": self.num_pairs,
            "mean_ref_chosen_logprob": self.mean_ref_chosen_logprob,
            "mean_ref_rejected_logprob": self.mean_ref_rejected_logprob,
            "step_time_seconds": self.step_time_seconds,
        }
        if self.checkpoint_uri is not None:
            doc["checkpoint_uri"] = self.checkpoint_uri
        if self.sampler_weights_uri is not None:
            doc["sampler_weights_uri"] = self.sampler_weights_uri
        for key, val in self.extra_metrics.items():
            doc.setdefault(key, val)
        return doc


def build_dpo_pair_datums(
    pair: PreferencePair,
    renderer: Renderer,
    reference_client: SamplingClientProtocol,
    *,
    ref_logprobs_key: str = "ref_logprobs",
    timeout: float | None = None,
) -> tuple[Any, Any, float, float]:
    """Render ``(chosen, rejected)`` DPO datums with frozen reference logprobs.

    Returns ``(chosen_datum, rejected_datum, chosen_ref_lp_sum, rejected_ref_lp_sum)``.
    """
    chosen_tokens, chosen_weights = renderer.build_supervised_example(
        [*pair.prompt, pair.chosen],
        train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE,
    )
    rejected_tokens, rejected_weights = renderer.build_supervised_example(
        [*pair.prompt, pair.rejected],
        train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE,
    )
    if len(chosen_tokens) < 2 or len(rejected_tokens) < 2:
        raise ValueError("DPO chosen and rejected sequences must have at least 2 tokens")

    # Pipeline both reference compute_logprobs futures concurrently.
    chosen_ref_fut = reference_client.compute_logprobs(make_model_input(chosen_tokens))
    rejected_ref_fut = reference_client.compute_logprobs(make_model_input(rejected_tokens))
    chosen_ref_raw = resolve_future(chosen_ref_fut, timeout=timeout)
    rejected_ref_raw = resolve_future(rejected_ref_fut, timeout=timeout)

    chosen_w_shifted = [float(w) for w in chosen_weights[1:]]
    rejected_w_shifted = [float(w) for w in rejected_weights[1:]]

    chosen_ref_lps = _extract_shifted_logprobs(
        chosen_ref_raw,
        num_tokens=len(chosen_tokens),
        weights_shifted=chosen_w_shifted,
        label="chosen_ref_logprobs",
    )
    rejected_ref_lps = _extract_shifted_logprobs(
        rejected_ref_raw,
        num_tokens=len(rejected_tokens),
        weights_shifted=rejected_w_shifted,
        label="rejected_ref_logprobs",
    )

    chosen_datum = make_datum(
        make_model_input(chosen_tokens[:-1]),
        {
            "target_tokens": make_tensor_data(chosen_tokens[1:], dtype="int64"),
            "weights": make_tensor_data(chosen_w_shifted, dtype="float32"),
            ref_logprobs_key: make_tensor_data(chosen_ref_lps, dtype="float32"),
        },
    )
    rejected_datum = make_datum(
        make_model_input(rejected_tokens[:-1]),
        {
            "target_tokens": make_tensor_data(rejected_tokens[1:], dtype="int64"),
            "weights": make_tensor_data(rejected_w_shifted, dtype="float32"),
            ref_logprobs_key: make_tensor_data(rejected_ref_lps, dtype="float32"),
        },
    )

    chosen_sum = math.fsum(lp * w for lp, w in zip(chosen_ref_lps, chosen_w_shifted))
    rejected_sum = math.fsum(lp * w for lp, w in zip(rejected_ref_lps, rejected_w_shifted))
    return chosen_datum, rejected_datum, chosen_sum, rejected_sum


def run_dpo_loop(
    training_client: TrainingClientProtocol,
    dataset: Sequence[PreferencePair | Mapping[str, Any]],
    renderer: Renderer,
    config: DPOConfig,
    *,
    reference_client: SamplingClientProtocol | None = None,
) -> list[DPOStepMetrics]:
    """Run paired Direct Preference Optimization over ``dataset``.

    Snapshots the initial frozen policy as ``reference_client`` when none is
    supplied, computes frozen reference logprobs via ``compute_logprobs``, and
    optimizes interleaved ``[chosen_i, rejected_i, ...]`` pairs with
    ``forward_backward(..., "dpo", loss_fn_config={"beta": config.beta})``.
    """
    if not dataset:
        raise ValueError("DPO dataset must be non-empty")

    pairs = [PreferencePair.from_raw(item) for item in dataset]
    owns_reference = reference_client is None
    if reference_client is None:
        reference_client = resolve_future(
            training_client.save_weights_and_get_sampling_client(name="dpo-reference"),
            timeout=config.timeout_seconds,
        )

    batches_per_epoch = math.ceil(len(pairs) / config.batch_size)
    total_planned = batches_per_epoch * config.epochs
    total_steps = (
        min(total_planned, config.max_steps) if config.max_steps is not None else total_planned
    )

    log_dir = Path(config.log_dir) if config.log_dir is not None else None
    metrics_jsonl = log_dir / "metrics.jsonl" if log_dir is not None else None

    wb = OptionalWandbLogger.create(
        project=config.wandb_project,
        entity=config.wandb_entity,
        name=config.run_name,
        config={
            "mode": "dpo",
            "beta": config.beta,
            "learning_rate": config.learning_rate,
            "epochs": config.epochs,
            "total_steps": total_steps,
            "batch_size": config.batch_size,
            "renderer": renderer.name,
            "seed": config.seed,
        },
        dir=log_dir,
    )

    history: list[DPOStepMetrics] = []
    step_idx = 0
    try:
        for epoch in range(config.epochs):
            order = list(range(len(pairs)))
            if config.shuffle:
                random.Random(config.seed + epoch).shuffle(order)

            for start in range(0, len(order), config.batch_size):
                if step_idx >= total_steps:
                    break
                t0 = time.monotonic()
                batch_pairs = [pairs[i] for i in order[start : start + config.batch_size]]

                datums: list[Any] = []
                chosen_ref_sums: list[float] = []
                rejected_ref_sums: list[float] = []
                for pair in batch_pairs:
                    c_datum, r_datum, c_sum, r_sum = build_dpo_pair_datums(
                        pair,
                        renderer,
                        reference_client,
                        ref_logprobs_key=config.ref_logprobs_key,
                        timeout=config.timeout_seconds,
                    )
                    datums.append(c_datum)
                    datums.append(r_datum)
                    chosen_ref_sums.append(c_sum)
                    rejected_ref_sums.append(r_sum)

                lr = cosine_lr_schedule(
                    step_idx,
                    total_steps=total_steps,
                    base_lr=config.learning_rate,
                    min_lr=config.min_learning_rate,
                    warmup_steps=config.warmup_steps,
                )
                adam = make_adam_params(
                    learning_rate=lr,
                    beta1=config.beta1,
                    beta2=config.beta2,
                    eps=config.eps,
                    weight_decay=config.weight_decay,
                    grad_clip_norm=config.grad_clip_norm,
                )
                loss_cfg = {"beta": config.beta}
                if config.pipeline_requests:
                    fb_fut = training_client.forward_backward(
                        datums, "dpo", loss_fn_config=loss_cfg
                    )
                    opt_fut = training_client.optim_step(adam)
                    fb_res = resolve_future(fb_fut, timeout=config.timeout_seconds)
                    resolve_future(opt_fut, timeout=config.timeout_seconds)
                else:
                    fb_res = resolve_future(
                        training_client.forward_backward(
                            datums, "dpo", loss_fn_config=loss_cfg
                        ),
                        timeout=config.timeout_seconds,
                    )
                    resolve_future(
                        training_client.optim_step(adam),
                        timeout=config.timeout_seconds,
                    )

                loss, fb_metrics = extract_metrics_and_loss(fb_res)
                extra = {k: v for k, v in fb_metrics.items() if k != "loss"}
                step_num = step_idx + 1

                ckpt_uri: str | None = None
                if config.save_every > 0 and step_num % config.save_every == 0:
                    ckpt_uri = extract_checkpoint_uri(
                        resolve_future(
                            training_client.save_state(f"step-{step_num:06d}"),
                            timeout=config.timeout_seconds,
                        )
                    )

                sampler_uri: str | None = None
                if config.publish_every > 0 and step_num % config.publish_every == 0:
                    sampler_uri = extract_checkpoint_uri(
                        resolve_future(
                            training_client.save_weights_for_sampler(f"step-{step_num:06d}"),
                            timeout=config.timeout_seconds,
                        )
                    )

                step_metrics = DPOStepMetrics(
                    step=step_num,
                    epoch=epoch,
                    loss=loss,
                    learning_rate=lr,
                    num_pairs=len(batch_pairs),
                    mean_ref_chosen_logprob=math.fsum(chosen_ref_sums) / len(chosen_ref_sums),
                    mean_ref_rejected_logprob=math.fsum(rejected_ref_sums)
                    / len(rejected_ref_sums),
                    step_time_seconds=time.monotonic() - t0,
                    checkpoint_uri=ckpt_uri,
                    sampler_weights_uri=sampler_uri,
                    extra_metrics=extra,
                )
                history.append(step_metrics)

                record = step_metrics.to_dict()
                wb.log(record, step=step_num)
                if metrics_jsonl is not None:
                    append_jsonl(metrics_jsonl, record)

                step_idx += 1
            if step_idx >= total_steps:
                break

        if log_dir is not None:
            atomic_write_json(
                log_dir / "summary.json",
                {
                    "mode": "dpo",
                    "run_name": config.run_name,
                    "steps_completed": len(history),
                    "final_loss": history[-1].loss if history else None,
                },
            )
    finally:
        if owns_reference and hasattr(reference_client, "close") and callable(reference_client.close):
            reference_client.close()
        wb.finish()

    return history


# ---------------------------------------------------------------------------
# On-Policy Reverse-KL Distillation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DistillationConfig:
    """Configuration for :func:`run_on_policy_distillation_loop`."""

    learning_rate: float = 2e-5
    min_learning_rate: float = 0.0
    warmup_steps: int = 0
    num_steps: int = 10
    batch_size: int = 4
    group_size: int = 2
    max_tokens: int = 256
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    kl_penalty_coef: float = 1.0
    advantage_clip: float | None = 5.0
    loss_fn: str = "importance_sampling"
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.0
    grad_clip_norm: float = 1.0
    save_every: int = 0
    publish_every: int = 0
    log_dir: Path | str | None = None
    wandb_project: str | None = None
    wandb_entity: str | None = None
    run_name: str = "cookbook-distill"
    seed: int = 42
    pipeline_requests: bool = True
    timeout_seconds: float | None = None

    def __post_init__(self) -> None:
        lr = _validate_finite_float(self.learning_rate, "learning_rate")
        min_lr = _validate_finite_float(self.min_learning_rate, "min_learning_rate")
        if lr <= 0.0 or min_lr < 0.0 or min_lr > lr:
            raise ValueError("Invalid learning_rate / min_learning_rate")
        object.__setattr__(self, "learning_rate", lr)
        object.__setattr__(self, "min_learning_rate", min_lr)

        _validate_int(self.warmup_steps, "warmup_steps", minimum=0)
        _validate_int(self.num_steps, "num_steps", minimum=1)
        _validate_int(self.batch_size, "batch_size", minimum=1)
        _validate_int(self.group_size, "group_size", minimum=1)
        _validate_int(self.max_tokens, "max_tokens", minimum=1)
        _validate_int(self.save_every, "save_every", minimum=0)
        _validate_int(self.publish_every, "publish_every", minimum=0)
        _validate_int(self.seed, "seed", minimum=0)

        kl_coef = _validate_finite_float(self.kl_penalty_coef, "kl_penalty_coef")
        if kl_coef <= 0.0:
            raise ValueError("kl_penalty_coef must be positive")
        object.__setattr__(self, "kl_penalty_coef", kl_coef)

        if self.advantage_clip is not None:
            aclip = _validate_finite_float(self.advantage_clip, "advantage_clip")
            if aclip <= 0.0:
                raise ValueError("advantage_clip must be positive when provided")
            object.__setattr__(self, "advantage_clip", aclip)

        if self.timeout_seconds is not None:
            timeout = _validate_finite_float(self.timeout_seconds, "timeout_seconds")
            if timeout <= 0.0:
                raise ValueError("timeout_seconds must be positive")
            object.__setattr__(self, "timeout_seconds", timeout)


@dataclass(frozen=True)
class DistillationStepMetrics:
    """Telemetry snapshot emitted for every completed on-policy distillation step."""

    step: int
    loss: float | None
    learning_rate: float
    num_prompts: int
    num_datums: int
    total_tokens: int
    mean_reverse_kl: float
    mean_student_logprob: float
    mean_teacher_logprob: float
    step_time_seconds: float
    checkpoint_uri: str | None = None
    sampler_weights_uri: str | None = None
    extra_metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "step": self.step,
            "learning_rate": self.learning_rate,
            "num_prompts": self.num_prompts,
            "num_datums": self.num_datums,
            "total_tokens": self.total_tokens,
            "mean_reverse_kl": self.mean_reverse_kl,
            "mean_student_logprob": self.mean_student_logprob,
            "mean_teacher_logprob": self.mean_teacher_logprob,
            "step_time_seconds": self.step_time_seconds,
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


def _normalize_prompt_messages(item: Any) -> list[Message]:
    if isinstance(item, str):
        return [Message(role="user", content=item)]
    if isinstance(item, Mapping):
        if "messages" in item:
            return coerce_messages(item["messages"])
        if "prompt" in item:
            msgs: list[Message] = []
            if item.get("system"):
                msgs.append(Message(role="system", content=str(item["system"])))
            msgs.append(Message(role="user", content=str(item["prompt"])))
            return msgs
        raise ValueError("Prompt mapping must contain 'messages' or 'prompt'")
    if isinstance(item, Sequence) and not isinstance(item, (bytes, bytearray)):
        return coerce_messages(item)
    raise TypeError(f"Unsupported prompt entry type: {type(item).__name__}")


def run_on_policy_distillation_loop(
    student_training_client: TrainingClientProtocol,
    teacher_sampling_client: SamplingClientProtocol,
    prompts: Sequence[Any],
    renderer: Renderer,
    config: DistillationConfig,
) -> list[DistillationStepMetrics]:
    """Run on-policy reverse-KL distillation from ``teacher_sampling_client`` into student.

    At each step:
      1. Snapshot the current student policy as a ``SamplingClient``.
      2. Sample ``group_size`` student rollouts per prompt with exact student logprobs.
      3. Score the exact ``prompt + completion`` sequences under ``teacher_sampling_client``.
      4. Form per-token reverse-KL advantages ``kl_penalty_coef * (teacher_lp - student_lp)``.
      5. Optimize via ``forward_backward(..., "importance_sampling")`` + ``optim_step``.
    """
    if not prompts:
        raise ValueError("prompts must be non-empty")

    normalized_prompts = [_normalize_prompt_messages(p) for p in prompts]
    rendered_prompts = [
        renderer.build_generation_prompt(msgs) for msgs in normalized_prompts
    ]
    stop_strings = renderer.get_stop_sequences()
    stop_ids = renderer.get_stop_token_ids()

    log_dir = Path(config.log_dir) if config.log_dir is not None else None
    metrics_jsonl = log_dir / "metrics.jsonl" if log_dir is not None else None

    wb = OptionalWandbLogger.create(
        project=config.wandb_project,
        entity=config.wandb_entity,
        name=config.run_name,
        config={
            "mode": "on_policy_distillation",
            "learning_rate": config.learning_rate,
            "num_steps": config.num_steps,
            "batch_size": config.batch_size,
            "group_size": config.group_size,
            "kl_penalty_coef": config.kl_penalty_coef,
            "renderer": renderer.name,
            "seed": config.seed,
        },
        dir=log_dir,
    )

    history: list[DistillationStepMetrics] = []
    rng = random.Random(config.seed)
    cursor = 0
    order = list(range(len(rendered_prompts)))
    rng.shuffle(order)

    try:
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

            batch_prompt_tokens: list[list[int]] = []
            for _ in range(config.batch_size):
                if cursor >= len(order):
                    order = list(range(len(rendered_prompts)))
                    rng.shuffle(order)
                    cursor = 0
                batch_prompt_tokens.append(rendered_prompts[order[cursor]])
                cursor += 1

            student_sampler = resolve_future(
                student_training_client.save_weights_and_get_sampling_client(
                    name=f"distill-step-{step_num:06d}"
                ),
                timeout=config.timeout_seconds,
            )
            pending_teacher: list[tuple[list[int], Any, Any]] = []
            try:
                sampling_params = make_sampling_params(
                    max_tokens=config.max_tokens,
                    temperature=config.temperature,
                    top_p=config.top_p,
                    top_k=config.top_k,
                    stop=stop_strings,
                    stop_token_ids=stop_ids,
                    seed=config.seed + step_idx,
                    logprobs=True,
                    return_routed_experts=False,
                )
                student_completer = ServiceTokenCompleter(
                    student_sampler,
                    sampling_params,
                    timeout=config.timeout_seconds,
                )

                # Collect student rollouts and dispatch teacher logprob scoring.
                for p_idx, p_toks in enumerate(batch_prompt_tokens):
                    prompt_mi = make_model_input(p_toks)
                    completions = student_completer.sample_many(
                        prompt_mi,
                        num_samples=config.group_size,
                        seed=config.seed + step_idx * 1000 + p_idx,
                    )
                    for comp in completions:
                        if not comp.tokens:
                            continue
                        if comp.logprobs is None or len(comp.logprobs) != len(comp.tokens):
                            raise ValueError(
                                "On-policy distillation requires per-token student logprobs"
                            )
                        full_tokens = [*p_toks, *comp.tokens]
                        teacher_fut = teacher_sampling_client.compute_logprobs(
                            make_model_input(full_tokens)
                        )
                        pending_teacher.append((p_toks, comp, teacher_fut))
            finally:
                if hasattr(student_sampler, "close") and callable(student_sampler.close):
                    student_sampler.close()

            groups: list[TrajectoryGroup] = []
            per_group_advs: list[list[list[float]]] = []
            kl_values: list[float] = []
            student_lp_values: list[float] = []
            teacher_lp_values: list[float] = []

            for p_toks, comp, teacher_fut in pending_teacher:
                teacher_raw = resolve_future(teacher_fut, timeout=config.timeout_seconds)
                full_len = len(p_toks) + len(comp.tokens)
                if len(teacher_raw) == full_len:
                    teacher_action_raw = teacher_raw[len(p_toks) : full_len]
                elif len(teacher_raw) == full_len - 1 and len(p_toks) >= 1:
                    teacher_action_raw = teacher_raw[len(p_toks) - 1 : full_len - 1]
                else:
                    raise ValueError(
                        f"teacher compute_logprobs returned {len(teacher_raw)} entries for "
                        f"sequence length {full_len}"
                    )

                assert comp.logprobs is not None
                token_advs: list[float] = []
                for idx, (s_lp, t_lp_raw) in enumerate(zip(comp.logprobs, teacher_action_raw)):
                    if t_lp_raw is None:
                        if len(p_toks) == 0 and idx == 0:
                            token_advs.append(0.0)
                            continue
                        raise ValueError(
                            f"teacher compute_logprobs returned None at action index {idx}"
                        )
                    t_lp = _validate_finite_float(t_lp_raw, f"teacher_logprob[{idx}]")
                    s_lp_f = _validate_finite_float(s_lp, f"student_logprob[{idx}]")
                    rev_kl = s_lp_f - t_lp
                    adv = config.kl_penalty_coef * (t_lp - s_lp_f)
                    if config.advantage_clip is not None:
                        adv = max(-config.advantage_clip, min(config.advantage_clip, adv))
                    token_advs.append(adv)
                    kl_values.append(rev_kl)
                    student_lp_values.append(s_lp_f)
                    teacher_lp_values.append(t_lp)

                traj = Trajectory(
                    transitions=(
                        Transition(
                            observation=make_model_input(p_toks),
                            action_tokens=comp.tokens,
                            action_logprobs=comp.logprobs,
                            reward=0.0,
                            episode_done=True,
                            stop_reason=comp.stop_reason,
                        ),
                    )
                )
                groups.append(TrajectoryGroup(trajectories=(traj,)))
                per_group_advs.append([token_advs])

            datums = trajectories_to_datums(
                groups,
                per_group_advs,
                include_routed_experts=False,
                drop_zero_advantage=False,
            )

            loss: float | None = None
            extra: dict[str, float] = {}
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
                    fb_fut = student_training_client.forward_backward(datums, config.loss_fn)
                    opt_fut = student_training_client.optim_step(adam)
                    fb_res = resolve_future(fb_fut, timeout=config.timeout_seconds)
                    resolve_future(opt_fut, timeout=config.timeout_seconds)
                else:
                    fb_res = resolve_future(
                        student_training_client.forward_backward(datums, config.loss_fn),
                        timeout=config.timeout_seconds,
                    )
                    resolve_future(
                        student_training_client.optim_step(adam),
                        timeout=config.timeout_seconds,
                    )
                loss, fb_metrics = extract_metrics_and_loss(fb_res)
                extra = {k: v for k, v in fb_metrics.items() if k != "loss"}

            ckpt_uri: str | None = None
            if config.save_every > 0 and step_num % config.save_every == 0:
                ckpt_uri = extract_checkpoint_uri(
                    resolve_future(
                        student_training_client.save_state(f"step-{step_num:06d}"),
                        timeout=config.timeout_seconds,
                    )
                )

            sampler_uri: str | None = None
            if config.publish_every > 0 and step_num % config.publish_every == 0:
                sampler_uri = extract_checkpoint_uri(
                    resolve_future(
                        student_training_client.save_weights_for_sampler(
                            f"step-{step_num:06d}"
                        ),
                        timeout=config.timeout_seconds,
                    )
                )

            n_toks = len(kl_values)
            step_metrics = DistillationStepMetrics(
                step=step_num,
                loss=loss,
                learning_rate=lr,
                num_prompts=len(batch_prompt_tokens),
                num_datums=len(datums),
                total_tokens=n_toks,
                mean_reverse_kl=math.fsum(kl_values) / n_toks if n_toks else 0.0,
                mean_student_logprob=math.fsum(student_lp_values) / n_toks if n_toks else 0.0,
                mean_teacher_logprob=math.fsum(teacher_lp_values) / n_toks if n_toks else 0.0,
                step_time_seconds=time.monotonic() - t0,
                checkpoint_uri=ckpt_uri,
                sampler_weights_uri=sampler_uri,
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
                    "mode": "on_policy_distillation",
                    "run_name": config.run_name,
                    "steps_completed": len(history),
                    "final_mean_reverse_kl": (
                        history[-1].mean_reverse_kl if history else None
                    ),
                },
            )
    finally:
        wb.finish()

    return history
