"""Checkpoint-safe Rollout Routing Replay (R3) for looped MoE RL actors.

Records exact top-k routed expert indices per ``(router_idx, visit_idx)`` across
prefill and autoregressive decode during ``generate()``, then replays those
exact expert assignments during ``completion_logprobs()`` with differentiable
routing-weight recomputation.

Under non-reentrant gradient checkpointing (``use_reentrant=False``), forward
visits execute in order (e.g. ``0 -> 1 -> 2`` on 3x-looped layers) while
backward recomputation executes in reverse order (``2 -> 1 -> 0``). An explicit
forward/backward phase plus per-router LIFO visit stacks keep every recomputed
visit aligned with its recorded rollout routing, and ``verify_bwd_empty()``
fails closed if checkpoint recomputation did not drain every recorded visit.

Torch is imported lazily so CPU control-plane code never loads GPU dependencies.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Literal

DEFAULT_ROUTER_CLASS_NAMES = (
    "Inkling2LoopTopKRouter",
    "Inkling2TopKRouter",
    "Qwen3_5MoeTopKRouter",
    "Qwen4MoeTextTopKRouter",
    "Glm5NextTextTopkRouter",
    "Glm5NextTopkRouter",
)
VALID_SCORING_FUNCS = ("sigmoid", "softmax")
_VALID_PHASES = ("forward", "backward")


class R3Error(RuntimeError):
    """Rollout Routing Replay invariant violation."""


def assert_zero_lora_dropout(model: Any) -> None:
    """Require lora_dropout == 0.0 before enabling model.train() for RL checkpointing.

    HuggingFace ``GradientCheckpointingLayer`` only checkpoints activations when
    ``module.training`` is True. Enabling ``model.train()`` during RL backward is
    only safe when LoRA dropout is strictly zero so forward and backward remain
    deterministic with respect to the sampled policy.
    """
    peft_configs = getattr(model, "peft_config", None)
    if isinstance(peft_configs, Mapping):
        for adapter_name, cfg in peft_configs.items():
            dropout = getattr(cfg, "lora_dropout", 0.0)
            if dropout is not None and float(dropout) != 0.0:
                raise RuntimeError(
                    f"RL gradient checkpointing requires lora_dropout == 0.0 "
                    f"(adapter {adapter_name!r} has lora_dropout={dropout})"
                )
    named_modules = getattr(model, "named_modules", None)
    if callable(named_modules):
        for name, module in named_modules():
            if "lora_dropout" in name:
                prob = getattr(module, "p", 0.0)
                if prob is not None and float(prob) != 0.0:
                    raise RuntimeError(
                        f"RL gradient checkpointing requires zero LoRA dropout "
                        f"(module {name!r} has p={prob})"
                    )


def _resolve_reset_module(model: Any) -> Any:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    inner = getattr(base, "model", None)
    language_model = getattr(inner, "language_model", None)
    if language_model is not None:
        return language_model
    if inner is not None:
        return inner
    return base


class CheckpointSafeR3:
    """Hook MoE top-k routers to record and replay expert routing safely under checkpointing."""

    def __init__(
        self,
        model: Any,
        *,
        router_class_names: tuple[str, ...] = DEFAULT_ROUTER_CLASS_NAMES,
        router_predicate: Callable[[str, Any], bool] | None = None,
        reset_module: Any | None = None,
        require_routers: bool = False,
        strict_length: bool = True,
        scoring_func: Literal["sigmoid", "softmax"] = "sigmoid",
        cast_weights_to_logits_dtype: bool = False,
        norm_topk_prob: bool = True,
    ) -> None:
        if scoring_func not in VALID_SCORING_FUNCS:
            raise ValueError(
                f"Unsupported R3 scoring_func {scoring_func!r}; expected one of {VALID_SCORING_FUNCS}"
            )
        self.mode = "off"  # "off" | "record" | "replay"
        self.phase = "forward"  # "forward" | "backward"
        self.record_bwd = False
        self.strict_length = strict_length
        self.scoring_func: Literal["sigmoid", "softmax"] = scoring_func
        self.cast_weights_to_logits_dtype = bool(cast_weights_to_logits_dtype)
        self.norm_topk_prob = bool(norm_topk_prob)
        self.router_class_names = tuple(router_class_names)
        self.handles: list[Any] = []
        self.router_names: list[str] = []
        self.router_indices: list[int] = []
        self.records: dict[tuple[int, int], Any] = {}
        self.fwd_visit: dict[int, int] = {}
        self.bwd_stack: dict[int, list[int]] = {}
        self.router_flips_observed = 0
        self.router_total_slots = 0

        predicate = (
            router_predicate
            if router_predicate is not None
            else (lambda _name, mod: type(mod).__name__ in self.router_class_names)
        )
        for idx, (name, mod) in enumerate(model.named_modules()):
            if predicate(name, mod):
                self.router_names.append(name)
                self.router_indices.append(idx)
                self.handles.append(mod.register_forward_hook(self._make_hook(idx)))

        if require_routers and not self.router_names:
            self.remove()
            raise ValueError(
                f"No MoE top-k router modules matched for R3 (expected {router_class_names})"
            )

        if self.router_names:
            target_reset = (
                reset_module if reset_module is not None else _resolve_reset_module(model)
            )
            self.handles.append(
                target_reset.register_forward_pre_hook(self._reset_fwd, with_kwargs=True)
            )

    @property
    def router_count(self) -> int:
        return len(self.router_names)

    def _reset_fwd(self, _mod: Any, _args: Any, _kwargs: Any) -> None:
        if self.phase == "forward":
            self.fwd_visit.clear()
            self.bwd_stack.clear()

    def _make_hook(self, router_idx: int) -> Callable[[Any, Any, Any], Any]:
        def hook(module: Any, _args: Any, output: Any) -> Any:
            if self.mode == "off":
                return output
            import torch

            if not isinstance(output, tuple) or len(output) != 3:
                raise R3Error(
                    f"Expected 3-tuple (logits, weights, indices) from router {router_idx}, "
                    f"got {type(output).__name__}"
                )
            logits, _weights, indices = output
            if self.mode == "record":
                visit = self.fwd_visit.get(router_idx, 0)
                self.fwd_visit[router_idx] = visit + 1
                self.records.setdefault((router_idx, visit), []).append(indices.detach().cpu())
                return output
            if self.mode == "replay":
                if self.phase == "backward":
                    stack = self.bwd_stack.get(router_idx)
                    if not stack:
                        raise R3Error(
                            f"R3 backward recomputation stack underflow for router {router_idx}"
                        )
                    visit = stack.pop()
                else:
                    visit = self.fwd_visit.get(router_idx, 0)
                    self.fwd_visit[router_idx] = visit + 1
                    if self.record_bwd:
                        self.bwd_stack.setdefault(router_idx, []).append(visit)

                key = (router_idx, visit)
                if key not in self.records:
                    raise R3Error(
                        f"Missing R3 routing record for router={router_idx}, visit={visit}"
                    )
                recorded = self.records[key]
                seq_len = int(logits.shape[0])
                rec_len = int(recorded.shape[0])
                if self.strict_length and not (seq_len - 1 <= rec_len <= seq_len):
                    raise R3Error(
                        f"R3 recorded sequence length {rec_len} is incompatible with replay "
                        f"length {seq_len} for router={router_idx}, visit={visit}"
                    )
                if recorded.shape[-1] != indices.shape[-1]:
                    raise R3Error(
                        f"R3 top-k width mismatch ({recorded.shape[-1]} vs {indices.shape[-1]}) "
                        f"for router={router_idx}, visit={visit}"
                    )

                n_rec = min(rec_len, seq_len)
                rec_idx = indices.clone()
                rec_idx[:n_rec] = recorded[:n_rec].to(device=indices.device, dtype=indices.dtype)

                if self.phase == "forward":
                    with torch.no_grad():
                        flips = (
                            (
                                rec_idx[:n_rec].sort(dim=-1).values
                                != indices[:n_rec].sort(dim=-1).values
                            )
                            .any(dim=-1)
                            .sum()
                            .item()
                        )
                        self.router_flips_observed += int(flips)
                        self.router_total_slots += int(n_rec)

                if self.scoring_func == "softmax":
                    scores = torch.softmax(logits.float(), dim=-1)
                else:
                    scores = torch.sigmoid(logits.float())
                new_weights = scores.gather(1, rec_idx)
                if self.norm_topk_prob:
                    new_weights = new_weights / (new_weights.sum(dim=-1, keepdim=True) + 1e-20)
                scaling = getattr(module, "routed_scaling_factor", 1.0)
                if scaling is not None and scaling != 1.0:
                    new_weights = new_weights * scaling
                if self.cast_weights_to_logits_dtype:
                    new_weights = new_weights.to(dtype=logits.dtype)
                return logits, new_weights, rec_idx
            return output

        return hook

    def start_record(self) -> None:
        self.records = {}
        self.fwd_visit = {}
        self.bwd_stack = {}
        self.phase = "forward"
        self.record_bwd = False
        self.mode = "record"

    def finalize_record(self) -> dict[tuple[int, int], Any]:
        import torch

        self.mode = "off"
        if self.router_count > 0 and not self.records:
            raise R3Error("R3 recorded zero router invocations during generation")
        snapshot = {key: torch.cat(chunks, dim=0) for key, chunks in self.records.items()}
        self.records = {}
        return snapshot

    def start_replay(self, snapshot: dict[tuple[int, int], Any], record_bwd: bool = False) -> None:
        if self.router_count > 0 and not snapshot:
            raise R3Error("Cannot start R3 replay with an empty routing snapshot")
        self.records = snapshot
        self.phase = "forward"
        self.record_bwd = bool(record_bwd)
        self.fwd_visit.clear()
        self.bwd_stack.clear()
        self.router_flips_observed = 0
        self.router_total_slots = 0
        self.mode = "replay"

    def set_phase(self, phase: str) -> None:
        if phase not in _VALID_PHASES:
            raise ValueError(f"Invalid R3 phase {phase!r}; expected one of {_VALID_PHASES}")
        self.phase = phase

    def verify_bwd_empty(self) -> None:
        leftover = {router_idx: len(stack) for router_idx, stack in self.bwd_stack.items() if stack}
        if leftover:
            raise R3Error(f"R3 backward recomputation stack not drained: {leftover}")

    def stop(self) -> None:
        self.mode = "off"
        self.phase = "forward"
        self.record_bwd = False

    def remove(self) -> None:
        self.stop()
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def __enter__(self) -> CheckpointSafeR3:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.remove()

    @staticmethod
    def snapshot_stats(snapshot: Mapping[tuple[int, int], Any]) -> dict[str, int]:
        if not snapshot:
            return {"router_visits": 0, "min_seq_len": 0, "max_seq_len": 0}
        lengths = [int(tensor.shape[0]) for tensor in snapshot.values()]
        return {
            "router_visits": len(snapshot),
            "min_seq_len": min(lengths),
            "max_seq_len": max(lengths),
        }
