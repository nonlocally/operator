"""Supervised fine-tuning (SFT) loop built on ``nlop.service.TrainingClient``."""

from __future__ import annotations

import math
import random
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nlop.cookbook._protocols import (
    TrainingClientProtocol,
    extract_checkpoint_uri,
    extract_metrics_and_loss,
    make_adam_params,
    resolve_future,
)
from nlop.cookbook.renderers import (
    Message,
    Renderer,
    TrainOnWhat,
    coerce_messages,
    datum_from_tokens_weights,
)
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


def cosine_lr_schedule(
    step: int,
    *,
    total_steps: int,
    base_lr: float,
    min_lr: float = 0.0,
    warmup_steps: int = 0,
) -> float:
    """Compute linear-warmup + cosine-decay learning rate for 0-indexed ``step``.

    Places the cosine decay endpoint one step past the final training step so the
    last step (``step == total_steps - 1``) always receives a positive LR even
    when ``min_lr == 0.0``.
    """
    _validate_int(step, "step", minimum=0)
    _validate_int(total_steps, "total_steps", minimum=1)
    _validate_int(warmup_steps, "warmup_steps", minimum=0)
    lr = _validate_finite_float(base_lr, "base_lr")
    floor_lr = _validate_finite_float(min_lr, "min_lr")
    if lr <= 0.0:
        raise ValueError("base_lr must be positive")
    if floor_lr < 0.0 or floor_lr > lr:
        raise ValueError("min_lr must satisfy 0.0 <= min_lr <= base_lr")

    if total_steps <= 1:
        return lr
    step_1 = step + 1
    if warmup_steps > 0 and step_1 <= warmup_steps:
        return lr * (step_1 / float(warmup_steps))
    if warmup_steps == 0:
        progress = min(1.0, max(0.0, step / float(total_steps)))
    else:
        decay_steps = max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, (step - warmup_steps + 1) / float(decay_steps + 1)))
    return floor_lr + 0.5 * (lr - floor_lr) * (1.0 + math.cos(math.pi * progress))


@dataclass(frozen=True)
class SupervisedConfig:
    """Hyperparameters and logging/checkpoint schedule for :func:`run_supervised_loop`."""

    learning_rate: float = 1e-4
    min_learning_rate: float = 0.0
    warmup_steps: int = 0
    epochs: int = 1
    max_steps: int | None = None
    batch_size: int = 8
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.0
    grad_clip_norm: float = 1.0
    train_on_what: TrainOnWhat = TrainOnWhat.LAST_ASSISTANT_MESSAGE
    save_every: int = 0
    publish_every: int = 0
    eval_every: int = 0
    log_dir: Path | str | None = None
    wandb_project: str | None = None
    wandb_entity: str | None = None
    run_name: str = "cookbook-sft"
    seed: int = 42
    shuffle: bool = True
    pipeline_requests: bool = True
    timeout_seconds: float | None = None

    def __post_init__(self) -> None:
        lr = _validate_finite_float(self.learning_rate, "learning_rate")
        min_lr = _validate_finite_float(self.min_learning_rate, "min_learning_rate")
        if lr <= 0.0:
            raise ValueError("learning_rate must be positive")
        if min_lr < 0.0 or min_lr > lr:
            raise ValueError("min_learning_rate must satisfy 0.0 <= min_learning_rate <= lr")
        object.__setattr__(self, "learning_rate", lr)
        object.__setattr__(self, "min_learning_rate", min_lr)
        _validate_int(self.warmup_steps, "warmup_steps", minimum=0)
        _validate_int(self.epochs, "epochs", minimum=1)
        if self.max_steps is not None:
            _validate_int(self.max_steps, "max_steps", minimum=1)
        _validate_int(self.batch_size, "batch_size", minimum=1)
        _validate_int(self.save_every, "save_every", minimum=0)
        _validate_int(self.publish_every, "publish_every", minimum=0)
        _validate_int(self.eval_every, "eval_every", minimum=0)
        _validate_int(self.seed, "seed", minimum=0)

        beta1 = _validate_finite_float(self.beta1, "beta1")
        beta2 = _validate_finite_float(self.beta2, "beta2")
        eps = _validate_finite_float(self.eps, "eps")
        wd = _validate_finite_float(self.weight_decay, "weight_decay")
        clip = _validate_finite_float(self.grad_clip_norm, "grad_clip_norm")
        if not 0.0 <= beta1 < 1.0 or not 0.0 <= beta2 < 1.0:
            raise ValueError("beta1 and beta2 must be in [0, 1)")
        if eps <= 0.0 or wd < 0.0 or clip < 0.0:
            raise ValueError("Invalid optimizer hyperparameters")
        object.__setattr__(self, "beta1", beta1)
        object.__setattr__(self, "beta2", beta2)
        object.__setattr__(self, "eps", eps)
        object.__setattr__(self, "weight_decay", wd)
        object.__setattr__(self, "grad_clip_norm", clip)

        policy = (
            self.train_on_what
            if isinstance(self.train_on_what, TrainOnWhat)
            else TrainOnWhat(str(self.train_on_what))
        )
        object.__setattr__(self, "train_on_what", policy)
        if self.timeout_seconds is not None:
            timeout = _validate_finite_float(self.timeout_seconds, "timeout_seconds")
            if timeout <= 0.0:
                raise ValueError("timeout_seconds must be positive")
            object.__setattr__(self, "timeout_seconds", timeout)


@dataclass(frozen=True)
class SupervisedStepMetrics:
    """Telemetry snapshot emitted for every completed SFT step."""

    step: int
    epoch: int
    loss: float
    learning_rate: float
    num_datums: int
    supervised_tokens: int
    total_tokens: int
    step_time_seconds: float
    eval_loss: float | None = None
    checkpoint_uri: str | None = None
    sampler_weights_uri: str | None = None
    extra_metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "step": self.step,
            "epoch": self.epoch,
            "loss": self.loss,
            "learning_rate": self.learning_rate,
            "num_datums": self.num_datums,
            "supervised_tokens": self.supervised_tokens,
            "total_tokens": self.total_tokens,
            "step_time_seconds": self.step_time_seconds,
        }
        if self.eval_loss is not None:
            doc["eval_loss"] = self.eval_loss
        if self.checkpoint_uri is not None:
            doc["checkpoint_uri"] = self.checkpoint_uri
        if self.sampler_weights_uri is not None:
            doc["sampler_weights_uri"] = self.sampler_weights_uri
        for key, value in self.extra_metrics.items():
            doc.setdefault(key, value)
        return doc


def example_to_datum(
    example: Any,
    renderer: Renderer,
    *,
    train_on_what: TrainOnWhat = TrainOnWhat.LAST_ASSISTANT_MESSAGE,
) -> Any:
    """Convert a ``Datum``, message list, or ``{prompt, target}`` dict into a supervised ``Datum``."""
    if hasattr(example, "model_input") and hasattr(example, "loss_fn_inputs"):
        return example
    if isinstance(example, Mapping):
        if "messages" in example:
            msgs = coerce_messages(example["messages"])
        elif "prompt" in example:
            target = (
                example.get("target")
                if example.get("target") is not None
                else example.get("completion", example.get("response"))
            )
            if not isinstance(target, str):
                raise ValueError(
                    "Supervised mapping with 'prompt' requires string 'target'/'completion'"
                )
            msgs = []
            if example.get("system"):
                msgs.append(Message(role="system", content=str(example["system"])))
            msgs.append(Message(role="user", content=str(example["prompt"])))
            msgs.append(
                Message(
                    role="assistant",
                    content=target,
                    thinking=str(example["thinking"]) if example.get("thinking") else None,
                )
            )
        else:
            raise ValueError(
                "Supervised example mapping must contain either 'messages' or 'prompt'+'target'"
            )
        tokens, weights = renderer.build_supervised_example(msgs, train_on_what=train_on_what)
        return datum_from_tokens_weights(tokens, weights)
    if isinstance(example, Sequence) and not isinstance(example, (str, bytes, bytearray)):
        tokens, weights = renderer.build_supervised_example(example, train_on_what=train_on_what)
        return datum_from_tokens_weights(tokens, weights)
    raise TypeError(f"Unsupported supervised example type: {type(example).__name__}")


def _datum_token_counts(datums: Sequence[Any]) -> tuple[int, int]:
    supervised = 0
    total = 0
    for datum in datums:
        loss_inputs = datum.loss_fn_inputs
        weights_td = loss_inputs.get("weights")
        target_td = loss_inputs.get("target_tokens")
        if weights_td is not None:
            w_data = weights_td.data if hasattr(weights_td, "data") else weights_td
            supervised += sum(1 for w in w_data if float(w) > 0.0)
            total += len(w_data)
        elif target_td is not None:
            t_data = target_td.data if hasattr(target_td, "data") else target_td
            supervised += len(t_data)
            total += len(t_data)
    return supervised, total


def _evaluate_supervised(
    training_client: TrainingClientProtocol,
    eval_datums: Sequence[Any],
    *,
    batch_size: int,
    timeout: float | None,
) -> float:
    weighted_loss_sum = 0.0
    total_weight = 0.0
    for start in range(0, len(eval_datums), batch_size):
        chunk = list(eval_datums[start : start + batch_size])
        res = resolve_future(
            training_client.forward(chunk, "cross_entropy"),
            timeout=timeout,
        )
        chunk_loss, _ = extract_metrics_and_loss(res)
        sup_toks, _ = _datum_token_counts(chunk)
        weight = float(sup_toks if sup_toks > 0 else len(chunk))
        weighted_loss_sum += chunk_loss * weight
        total_weight += weight
    if total_weight <= 0.0:
        return 0.0
    return weighted_loss_sum / total_weight


def run_supervised_loop(
    training_client: TrainingClientProtocol,
    dataset: Sequence[Any],
    renderer: Renderer,
    config: SupervisedConfig,
    eval_dataset: Sequence[Any] | None = None,
) -> list[SupervisedStepMetrics]:
    """Run pipelined SFT over ``dataset`` via ``training_client.forward_backward`` + ``optim_step``."""
    if not dataset:
        raise ValueError("dataset must be non-empty")

    examples = list(dataset)
    batches_per_epoch = math.ceil(len(examples) / config.batch_size)
    total_planned_steps = batches_per_epoch * config.epochs
    total_steps = (
        min(total_planned_steps, config.max_steps)
        if config.max_steps is not None
        else total_planned_steps
    )

    eval_datums: list[Any] | None = None
    if eval_dataset:
        eval_datums = [
            example_to_datum(item, renderer, train_on_what=config.train_on_what)
            for item in eval_dataset
        ]

    log_dir = Path(config.log_dir) if config.log_dir is not None else None
    metrics_jsonl = log_dir / "metrics.jsonl" if log_dir is not None else None

    wb = OptionalWandbLogger.create(
        project=config.wandb_project,
        entity=config.wandb_entity,
        name=config.run_name,
        config={
            "mode": "supervised",
            "learning_rate": config.learning_rate,
            "min_learning_rate": config.min_learning_rate,
            "warmup_steps": config.warmup_steps,
            "epochs": config.epochs,
            "total_steps": total_steps,
            "batch_size": config.batch_size,
            "train_on_what": config.train_on_what.value,
            "renderer": renderer.name,
            "seed": config.seed,
        },
        dir=log_dir,
    )

    history: list[SupervisedStepMetrics] = []
    step_idx = 0
    try:
        for epoch in range(config.epochs):
            order = list(range(len(examples)))
            if config.shuffle:
                random.Random(config.seed + epoch).shuffle(order)

            for start in range(0, len(order), config.batch_size):
                if step_idx >= total_steps:
                    break
                t0 = time.monotonic()
                batch_indices = order[start : start + config.batch_size]
                batch_datums = [
                    example_to_datum(
                        examples[i], renderer, train_on_what=config.train_on_what
                    )
                    for i in batch_indices
                ]
                sup_tokens, tot_tokens = _datum_token_counts(batch_datums)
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

                if config.pipeline_requests:
                    fb_future = training_client.forward_backward(batch_datums, "cross_entropy")
                    opt_future = training_client.optim_step(adam)
                    fb_result = resolve_future(fb_future, timeout=config.timeout_seconds)
                    opt_result = resolve_future(opt_future, timeout=config.timeout_seconds)
                else:
                    fb_result = resolve_future(
                        training_client.forward_backward(batch_datums, "cross_entropy"),
                        timeout=config.timeout_seconds,
                    )
                    opt_result = resolve_future(
                        training_client.optim_step(adam),
                        timeout=config.timeout_seconds,
                    )

                loss, fb_metrics = extract_metrics_and_loss(fb_result)
                extra: dict[str, float] = {k: v for k, v in fb_metrics.items() if k != "loss"}
                opt_metrics = (
                    opt_result.get("metrics")
                    if isinstance(opt_result, Mapping)
                    else getattr(opt_result, "metrics", None)
                )
                if isinstance(opt_metrics, Mapping):
                    for k, v in opt_metrics.items():
                        if not isinstance(v, bool) and isinstance(v, (int, float)):
                            fv = float(v)
                            if math.isfinite(fv):
                                extra[f"optim/{k}"] = fv

                step_num = step_idx + 1
                eval_loss: float | None = None
                if eval_datums and config.eval_every > 0 and step_num % config.eval_every == 0:
                    eval_loss = _evaluate_supervised(
                        training_client,
                        eval_datums,
                        batch_size=config.batch_size,
                        timeout=config.timeout_seconds,
                    )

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

                step_metrics = SupervisedStepMetrics(
                    step=step_num,
                    epoch=epoch,
                    loss=loss,
                    learning_rate=lr,
                    num_datums=len(batch_datums),
                    supervised_tokens=sup_tokens,
                    total_tokens=tot_tokens,
                    step_time_seconds=time.monotonic() - t0,
                    eval_loss=eval_loss,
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
                    "mode": "supervised",
                    "run_name": config.run_name,
                    "steps_completed": len(history),
                    "final_loss": history[-1].loss if history else None,
                    "final_eval_loss": next(
                        (m.eval_loss for m in reversed(history) if m.eval_loss is not None),
                        None,
                    ),
                },
            )
    finally:
        wb.finish()

    return history
