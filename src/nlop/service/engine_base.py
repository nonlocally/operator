"""Backend engine protocol and deterministic pure-Python analytic ``ReferenceCPUEngine``."""

from __future__ import annotations

import hashlib
import math
import random
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from nlop.service.checkpoints import verify_checkpoint_dir, write_verified_checkpoint
from nlop.service.protocol import (
    SERVICE_PROTOCOL_VERSION,
    VALID_LOSS_FNS,
    dump_strict_json,
    parse_strict_json,
)
from nlop.service.types import (
    AdamParams,
    CheckpointIntegrityError,
    Datum,
    ForwardBackwardOutput,
    LoraConfig,
    ModelInput,
    ModelMetadata,
    OptimStepResponse,
    SampledSequence,
    SampleResponse,
    SamplerMetadata,
    SamplingParams,
    ServerCapabilities,
    ServiceValidationError,
    TensorData,
)


@runtime_checkable
class TrainingBackendEngine(Protocol):
    """Protocol implemented by both ``ReferenceCPUEngine`` and GPU/PyTorch backends."""

    def capabilities(self) -> ServerCapabilities: ...

    def create_model(
        self,
        model_id: str,
        base_model: str,
        lora_config: LoraConfig,
        *,
        model_family: str = "auto",
        r3_mode: str = "off",
        init_checkpoint_dir: Path | None = None,
        seed: int | None = None,
    ) -> ModelMetadata: ...

    def close_model(self, model_id: str) -> None: ...

    def forward(
        self,
        model_id: str,
        datums: Sequence[Datum],
        loss_fn: str,
        loss_fn_config: Mapping[str, Any] | None = None,
    ) -> ForwardBackwardOutput: ...

    def forward_backward(
        self,
        model_id: str,
        datums: Sequence[Datum],
        loss_fn: str,
        loss_fn_config: Mapping[str, Any] | None = None,
    ) -> ForwardBackwardOutput: ...

    def optim_step(
        self,
        model_id: str,
        adam_params: AdamParams,
    ) -> OptimStepResponse: ...

    def save_state(
        self,
        model_id: str,
        name: str,
        checkpoint_dir: Path,
    ) -> dict[str, Any]: ...

    def load_state(
        self,
        model_id: str,
        checkpoint_dir: Path,
        manifest: Mapping[str, Any] | None = None,
        load_optimizer: bool = True,
    ) -> ModelMetadata: ...

    def export_sampler_weights(
        self,
        model_id: str,
        name: str,
        export_dir: Path,
    ) -> dict[str, Any]: ...

    def create_sampler(
        self,
        sampler_id: str,
        base_model: str,
        adapter_dir: Path | None = None,
        manifest: Mapping[str, Any] | None = None,
    ) -> SamplerMetadata: ...

    def sample(
        self,
        sampler_id: str,
        prompt: ModelInput,
        num_samples: int = 1,
        sampling_params: SamplingParams | None = None,
        include_prompt_logprobs: bool = False,
    ) -> SampleResponse: ...

    def compute_logprobs(
        self,
        sampler_id: str,
        prompt: ModelInput,
    ) -> list[float | None]: ...

    def shutdown(self) -> None: ...


@dataclass(frozen=True)
class _BaseModelWeights:
    base_model: str
    vocab_size: int
    hidden_dim: int
    num_experts: int
    top_k_experts: int
    embeddings: tuple[tuple[float, ...], ...]  # (V, d)
    router_gate: tuple[tuple[float, ...], ...]  # (E, d)
    expert_scales: tuple[tuple[float, ...], ...]  # (E, d)


@dataclass
class _ReferenceModelState:
    model_id: str
    base: _BaseModelWeights
    lora_config: LoraConfig
    model_family: str
    r3_mode: str
    lora_a: list[list[float]]  # (r, d)
    lora_b: list[list[float]]  # (V, r)
    grad_a: list[list[float]]  # (r, d)
    grad_b: list[list[float]]  # (V, r)
    m_a: list[list[float]]
    v_a: list[list[float]]
    m_b: list[list[float]]
    v_b: list[list[float]]
    adam_step: int = 0
    step: int = 0
    weight_version: int = 0
    accumulated_batches: int = 0

    @property
    def lora_scale(self) -> float:
        assert self.lora_config.alpha is not None
        return float(self.lora_config.alpha) / float(self.lora_config.rank)

    def metadata(self) -> ModelMetadata:
        return ModelMetadata(
            model_id=self.model_id,
            base_model=self.base.base_model,
            lora_config=self.lora_config,
            model_family=self.model_family,
            r3_mode=self.r3_mode,
            step=self.step,
            weight_version=self.weight_version,
            vocab_size=self.base.vocab_size,
            extra={
                "hidden_dim": self.base.hidden_dim,
                "num_experts": self.base.num_experts,
                "top_k_experts": self.base.top_k_experts,
            },
        )


@dataclass
class _ReferenceSamplerState:
    sampler_id: str
    base: _BaseModelWeights
    lora_a: tuple[tuple[float, ...], ...] | None
    lora_b: tuple[tuple[float, ...], ...] | None
    lora_scale: float
    weight_version: int = 0
    model_id: str | None = None
    checkpoint_uri: str | None = None
    manifest_sha256: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def metadata(self) -> SamplerMetadata:
        return SamplerMetadata(
            sampler_id=self.sampler_id,
            base_model=self.base.base_model,
            model_id=self.model_id,
            checkpoint_uri=self.checkpoint_uri,
            weight_version=self.weight_version,
            manifest_sha256=self.manifest_sha256,
            extra=dict(self.extra),
        )


def _seed_from_label(label: str) -> int:
    digest = hashlib.sha256(label.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _zeros_2d(rows: int, cols: int) -> list[list[float]]:
    return [[0.0] * cols for _ in range(rows)]


def _copy_2d(mat: Sequence[Sequence[float]]) -> list[list[float]]:
    return [list(row) for row in mat]


def _validate_2d_matrix(
    raw: Any,
    rows: int,
    cols: int,
    label: str,
) -> list[list[float]]:
    if not isinstance(raw, list) or len(raw) != rows:
        raise CheckpointIntegrityError(f"Checkpoint matrix {label} expected {rows} rows")
    out: list[list[float]] = []
    for r_idx, row in enumerate(raw):
        if not isinstance(row, list) or len(row) != cols:
            raise CheckpointIntegrityError(
                f"Checkpoint matrix {label}[{r_idx}] expected {cols} cols"
            )
        clean_row: list[float] = []
        for c_idx, val in enumerate(row):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise CheckpointIntegrityError(
                    f"Checkpoint matrix {label}[{r_idx}][{c_idx}] must be numeric"
                )
            num = float(val)
            if not math.isfinite(num):
                raise CheckpointIntegrityError(
                    f"Checkpoint matrix {label}[{r_idx}][{c_idx}] is non-finite"
                )
            clean_row.append(num)
        out.append(clean_row)
    return out


def _log_softmax(logits: Sequence[float]) -> tuple[list[float], list[float]]:
    max_val = max(logits)
    exps = [math.exp(z - max_val) for z in logits]
    total = math.fsum(exps)
    lse = max_val + math.log(total)
    log_probs = [z - lse for z in logits]
    probs = [e / total for e in exps]
    return log_probs, probs


def _safe_exp(x: float, label: str = "ratio") -> float:
    if not math.isfinite(x):
        raise ServiceValidationError(f"Non-finite exponent in {label}: {x!r}")
    if x > 80.0:
        raise ServiceValidationError(f"Overflow in {label}: exp({x:.3f}) exceeds finite bound")
    if x < -80.0:
        return 0.0
    val = math.exp(x)
    if not math.isfinite(val):
        raise ServiceValidationError(f"Non-finite value in {label}")
    return val


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _softplus(x: float) -> float:
    if x > 30.0:
        return x
    if x < -30.0:
        return math.exp(x)
    return math.log1p(math.exp(x))


class ReferenceCPUEngine:
    """Pure-Python deterministic LoRA causal LM engine with exact analytic gradients and AdamW.

    Zero external ML dependencies (no ``torch``, ``numpy``, ``peft``, ``transformers``).
    Suitable for fast CPU verification of SFT, RL (``importance_sampling``, ``ppo``,
    ``dr_grpo``, ``cispo``), DPO, R3 routed-expert replay, sampling, and bit-exact
    checkpoint resume.
    """

    def __init__(
        self,
        *,
        vocab_size: int = 256,
        hidden_dim: int = 16,
        num_experts: int = 4,
        top_k_experts: int = 2,
        strict_vocab: bool = False,
        max_batch_size: int = 64,
        max_sequence_length: int = 4096,
    ) -> None:
        if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size < 4:
            raise ServiceValidationError("vocab_size must be an integer >= 4")
        if isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim < 2:
            raise ServiceValidationError("hidden_dim must be an integer >= 2")
        if isinstance(num_experts, bool) or not isinstance(num_experts, int) or num_experts < 1:
            raise ServiceValidationError("num_experts must be an integer >= 1")
        if (
            isinstance(top_k_experts, bool)
            or not isinstance(top_k_experts, int)
            or not (1 <= top_k_experts <= num_experts)
        ):
            raise ServiceValidationError("top_k_experts must satisfy 1 <= top_k_experts <= num_experts")

        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k_experts = top_k_experts
        self.strict_vocab = bool(strict_vocab)
        self.max_batch_size = max_batch_size
        self.max_sequence_length = max_sequence_length

        self._lock = threading.RLock()
        self._base_cache: dict[str, _BaseModelWeights] = {}
        self._models: dict[str, _ReferenceModelState] = {}
        self._samplers: dict[str, _ReferenceSamplerState] = {}

    def capabilities(self) -> ServerCapabilities:
        return ServerCapabilities(
            protocol_version=SERVICE_PROTOCOL_VERSION,
            engine_name="reference",
            supported_models=("reference-small", "reference-moe", "*"),
            supported_loss_fns=VALID_LOSS_FNS,
            supports_r3_replay=True,
            supports_multimodal=False,
            supports_uds=True,
            supports_blob_refs=True,
            max_batch_size=self.max_batch_size,
            max_sequence_length=self.max_sequence_length,
            extra={
                "vocab_size": self.vocab_size,
                "hidden_dim": self.hidden_dim,
                "num_experts": self.num_experts,
                "top_k_experts": self.top_k_experts,
            },
        )

    def _get_or_build_base(self, base_model: str) -> _BaseModelWeights:
        with self._lock:
            cached = self._base_cache.get(base_model)
            if cached is not None:
                return cached
            rng = random.Random(
                _seed_from_label(
                    f"nlop-ref-base:{base_model}:{self.vocab_size}:{self.hidden_dim}:"
                    f"{self.num_experts}:{self.top_k_experts}"
                )
            )
            emb_scale = 1.0 / math.sqrt(self.hidden_dim)
            embeddings = tuple(
                tuple(rng.gauss(0.0, emb_scale) for _ in range(self.hidden_dim))
                for _ in range(self.vocab_size)
            )
            router_gate = tuple(
                tuple(rng.gauss(0.0, emb_scale) for _ in range(self.hidden_dim))
                for _ in range(self.num_experts)
            )
            expert_scales = tuple(
                tuple(rng.uniform(-0.2, 0.2) for _ in range(self.hidden_dim))
                for _ in range(self.num_experts)
            )
            base = _BaseModelWeights(
                base_model=base_model,
                vocab_size=self.vocab_size,
                hidden_dim=self.hidden_dim,
                num_experts=self.num_experts,
                top_k_experts=self.top_k_experts,
                embeddings=embeddings,
                router_gate=router_gate,
                expert_scales=expert_scales,
            )
            self._base_cache[base_model] = base
            return base

    def _map_token(self, tok: int, vocab_size: int) -> int:
        if tok < 0:
            raise ServiceValidationError(f"Token ID must be non-negative, got {tok}")
        if tok >= vocab_size:
            if self.strict_vocab:
                raise ServiceValidationError(
                    f"Token ID {tok} out of range for vocab_size={vocab_size}"
                )
            return tok % vocab_size
        return tok

    def _step_hidden_and_logits(
        self,
        base: _BaseModelWeights,
        lora_a: Sequence[Sequence[float]] | None,
        lora_b: Sequence[Sequence[float]] | None,
        lora_scale: float,
        token_id: int,
        h_prev: list[float],
        *,
        replay_experts: Sequence[int] | None = None,
    ) -> tuple[list[float], list[float], list[float], list[float], tuple[int, ...], bool]:
        idx = self._map_token(token_id, base.vocab_size)
        emb = base.embeddings[idx]
        d = base.hidden_dim
        h_cur = [0.65 * emb[i] + 0.35 * h_prev[i] for i in range(d)]

        # Deterministic MoE gating with optional R3 expert replay.
        gate_scores = [
            math.fsum(base.router_gate[e][i] * h_cur[i] for i in range(d))
            for e in range(base.num_experts)
        ]
        natural_order = sorted(range(base.num_experts), key=lambda e: (-gate_scores[e], e))
        natural_selected = tuple(natural_order[: base.top_k_experts])

        if replay_experts is not None:
            if len(replay_experts) != base.top_k_experts:
                raise ServiceValidationError(
                    f"routed_experts top_k mismatch: expected {base.top_k_experts}, "
                    f"got {len(replay_experts)}"
                )
            selected_list: list[int] = []
            for e_id in replay_experts:
                if e_id < 0 or e_id >= base.num_experts:
                    raise ServiceValidationError(
                        f"routed_experts ID {e_id} out of bounds [0, {base.num_experts})"
                    )
                selected_list.append(int(e_id))
            selected = tuple(selected_list)
            matched_natural = selected == natural_selected
        else:
            selected = natural_selected
            matched_natural = True

        sel_scores = [gate_scores[e] for e in selected]
        _, sel_weights = _log_softmax(sel_scores)
        h_routed = list(h_cur)
        for w_e, e_id in zip(sel_weights, selected, strict=True):
            ex_scale = base.expert_scales[e_id]
            for i in range(d):
                h_routed[i] += w_e * ex_scale[i] * h_cur[i]

        u_vec: list[float] = []
        if lora_a is not None and lora_b is not None:
            rank = len(lora_a)
            u_vec = [
                math.fsum(lora_a[j][i] * h_routed[i] for i in range(d)) for j in range(rank)
            ]
            logits = [
                math.fsum(base.embeddings[v][i] * h_routed[i] for i in range(d))
                + lora_scale * math.fsum(lora_b[v][j] * u_vec[j] for j in range(rank))
                for v in range(base.vocab_size)
            ]
        else:
            logits = [
                math.fsum(base.embeddings[v][i] * h_routed[i] for i in range(d))
                for v in range(base.vocab_size)
            ]
        return h_cur, h_routed, u_vec, logits, selected, matched_natural

    def _forward_tokens(
        self,
        base: _BaseModelWeights,
        lora_a: Sequence[Sequence[float]] | None,
        lora_b: Sequence[Sequence[float]] | None,
        lora_scale: float,
        tokens: Sequence[int],
        *,
        replay_experts_seq: Sequence[Sequence[int]] | None = None,
    ) -> tuple[
        list[list[float]],
        list[list[float]],
        list[list[float]],
        list[list[float]],
        list[tuple[int, ...]],
        int,
        int,
    ]:
        if not tokens:
            raise ServiceValidationError("Input token sequence must be non-empty")
        if len(tokens) > self.max_sequence_length:
            raise ServiceValidationError(
                f"Input length {len(tokens)} exceeds max_sequence_length={self.max_sequence_length}"
            )
        if replay_experts_seq is not None and len(replay_experts_seq) != len(tokens):
            raise ServiceValidationError(
                f"routed_experts sequence length ({len(replay_experts_seq)}) != "
                f"input length ({len(tokens)})"
            )

        h_prev = [0.0] * base.hidden_dim
        all_log_probs: list[list[float]] = []
        all_probs: list[list[float]] = []
        all_h_routed: list[list[float]] = []
        all_u: list[list[float]] = []
        all_selected: list[tuple[int, ...]] = []
        r3_matches = 0
        r3_total = 0

        for pos, tok in enumerate(tokens):
            replay = replay_experts_seq[pos] if replay_experts_seq is not None else None
            h_cur, h_routed, u_vec, logits, selected, matched = self._step_hidden_and_logits(
                base,
                lora_a,
                lora_b,
                lora_scale,
                tok,
                h_prev,
                replay_experts=replay,
            )
            h_prev = h_cur
            lp, probs = _log_softmax(logits)
            all_log_probs.append(lp)
            all_probs.append(probs)
            all_h_routed.append(h_routed)
            all_u.append(u_vec)
            all_selected.append(selected)
            if replay is not None:
                r3_total += 1
                if matched:
                    r3_matches += 1

        return (
            all_log_probs,
            all_probs,
            all_h_routed,
            all_u,
            all_selected,
            r3_matches,
            r3_total,
        )

    def create_model(
        self,
        model_id: str,
        base_model: str,
        lora_config: LoraConfig,
        *,
        model_family: str = "auto",
        r3_mode: str = "off",
        init_checkpoint_dir: Path | None = None,
        seed: int | None = None,
    ) -> ModelMetadata:
        effective_r3 = "replay" if (r3_mode == "replay" or lora_config.r3_mode == "replay") else "off"
        if effective_r3 == "replay" and lora_config.dropout != 0.0:
            raise ServiceValidationError("LoraConfig.dropout must be 0.0 when r3_mode == 'replay'")
        base = self._get_or_build_base(base_model)
        eff_seed = (
            seed
            if seed is not None
            else (
                lora_config.seed
                if lora_config.seed is not None
                else _seed_from_label(f"lora:{base_model}:{model_id}:{lora_config.rank}")
            )
        )
        rng = random.Random(eff_seed)
        init_scale = 0.08 / math.sqrt(base.hidden_dim)
        rank = lora_config.rank
        lora_a = [
            [rng.gauss(0.0, init_scale) for _ in range(base.hidden_dim)] for _ in range(rank)
        ]
        # Standard LoRA zero-init on B so step 0 equals the frozen base model.
        lora_b = _zeros_2d(base.vocab_size, rank)

        state = _ReferenceModelState(
            model_id=model_id,
            base=base,
            lora_config=lora_config,
            model_family=model_family,
            r3_mode=effective_r3,
            lora_a=lora_a,
            lora_b=lora_b,
            grad_a=_zeros_2d(rank, base.hidden_dim),
            grad_b=_zeros_2d(base.vocab_size, rank),
            m_a=_zeros_2d(rank, base.hidden_dim),
            v_a=_zeros_2d(rank, base.hidden_dim),
            m_b=_zeros_2d(base.vocab_size, rank),
            v_b=_zeros_2d(base.vocab_size, rank),
        )
        with self._lock:
            if model_id in self._models:
                raise ServiceValidationError(f"Model {model_id!r} already exists")
            self._models[model_id] = state
        if init_checkpoint_dir is not None:
            try:
                return self.load_state(model_id, init_checkpoint_dir, load_optimizer=True)
            except Exception:
                with self._lock:
                    self._models.pop(model_id, None)
                raise
        return state.metadata()

    def close_model(self, model_id: str) -> None:
        with self._lock:
            if model_id not in self._models:
                raise KeyError(f"Unknown model_id: {model_id!r}")
            del self._models[model_id]

    def _require_model(self, model_id: str) -> _ReferenceModelState:
        with self._lock:
            model = self._models.get(model_id)
            if model is None:
                raise KeyError(f"Unknown model_id: {model_id!r}")
            return model

    def _require_sampler(self, sampler_id: str) -> _ReferenceSamplerState:
        with self._lock:
            sampler = self._samplers.get(sampler_id)
            if sampler is None:
                raise KeyError(f"Unknown sampler_id: {sampler_id!r}")
            return sampler

    def _extract_1d_ints(self, datum: Datum, key: str, expected_len: int) -> list[int]:
        tensor = datum.loss_fn_inputs.get(key)
        if tensor is None:
            raise ServiceValidationError(f"Datum missing required loss_fn_inputs[{key!r}]")
        if tensor.dtype not in ("int64", "uint8", "uint16"):
            raise ServiceValidationError(
                f"loss_fn_inputs[{key!r}] must have integer dtype, got {tensor.dtype!r}"
            )
        if len(tensor.data) != expected_len:
            raise ServiceValidationError(
                f"loss_fn_inputs[{key!r}] length ({len(tensor.data)}) != "
                f"model_input length ({expected_len})"
            )
        return [int(v) for v in tensor.data]

    def _extract_1d_floats(
        self,
        datum: Datum,
        key: str,
        expected_len: int,
        *,
        required: bool = True,
        default_val: float = 1.0,
    ) -> list[float]:
        tensor = datum.loss_fn_inputs.get(key)
        if tensor is None:
            if required:
                raise ServiceValidationError(f"Datum missing required loss_fn_inputs[{key!r}]")
            return [default_val] * expected_len
        if len(tensor.data) != expected_len:
            raise ServiceValidationError(
                f"loss_fn_inputs[{key!r}] length ({len(tensor.data)}) != "
                f"model_input length ({expected_len})"
            )
        out = [float(v) for v in tensor.data]
        if not all(math.isfinite(x) for x in out):
            raise ServiceValidationError(f"loss_fn_inputs[{key!r}] contains non-finite values")
        return out

    def _extract_routed_experts(
        self,
        datum: Datum,
        expected_len: int,
        top_k: int,
    ) -> list[tuple[int, ...]] | None:
        tensor = datum.loss_fn_inputs.get("routed_experts")
        if tensor is None:
            return None
        if tensor.dtype not in ("uint16", "uint8", "int64"):
            raise ServiceValidationError(
                f"routed_experts must have integer dtype, got {tensor.dtype!r}"
            )
        expected_total = expected_len * top_k
        if len(tensor.data) != expected_total:
            raise ServiceValidationError(
                f"routed_experts numel ({len(tensor.data)}) != seq_len * top_k ({expected_total})"
            )
        return [
            tuple(int(tensor.data[pos * top_k + k]) for k in range(top_k))
            for pos in range(expected_len)
        ]

    def _run_loss(
        self,
        model: _ReferenceModelState,
        datums: Sequence[Datum],
        loss_fn: str,
        loss_fn_config: Mapping[str, Any] | None,
        *,
        accumulate_grads: bool,
    ) -> ForwardBackwardOutput:
        if not datums:
            raise ServiceValidationError("datums must be a non-empty sequence")
        if len(datums) > self.max_batch_size:
            raise ServiceValidationError(
                f"Batch size {len(datums)} exceeds max_batch_size={self.max_batch_size}"
            )
        if loss_fn not in VALID_LOSS_FNS:
            raise ServiceValidationError(f"Unsupported loss_fn {loss_fn!r}; valid: {VALID_LOSS_FNS}")

        cfg = dict(loss_fn_config or {})
        base = model.base
        rank = model.lora_config.rank
        scale = model.lora_scale

        # Forward pass across all datums.
        fwd_cache: list[dict[str, Any]] = []
        r3_matches_total = 0
        r3_positions_total = 0
        for datum in datums:
            in_tokens = datum.model_input.to_ints()
            seq_len = len(in_tokens)
            targets = [
                self._map_token(t, base.vocab_size)
                for t in self._extract_1d_ints(datum, "target_tokens", seq_len)
            ]
            weights = self._extract_1d_floats(
                datum, "weights", seq_len, required=False, default_val=1.0
            )
            if any(w < 0.0 for w in weights):
                raise ServiceValidationError("Datum weights must be non-negative")
            replay = None
            if "routed_experts" in datum.loss_fn_inputs:
                if model.r3_mode == "replay":
                    replay = self._extract_routed_experts(datum, seq_len, base.top_k_experts)
                else:
                    # Still validate shape even when r3_mode == 'off'.
                    self._extract_routed_experts(datum, seq_len, base.top_k_experts)
            (
                all_lp,
                all_probs,
                all_h_routed,
                all_u,
                all_selected,
                r3_m,
                r3_t,
            ) = self._forward_tokens(
                base,
                model.lora_a,
                model.lora_b,
                scale,
                in_tokens,
                replay_experts_seq=replay,
            )
            r3_matches_total += r3_m
            r3_positions_total += r3_t
            target_lps = [all_lp[t][targets[t]] for t in range(seq_len)]
            fwd_cache.append(
                {
                    "datum": datum,
                    "seq_len": seq_len,
                    "targets": targets,
                    "weights": weights,
                    "all_probs": all_probs,
                    "all_h_routed": all_h_routed,
                    "all_u": all_u,
                    "target_lps": target_lps,
                    "selected": all_selected,
                }
            )

        # Compute scalar loss, per-token dL/d(log p(y_t)), outputs, and metrics.
        per_datum_c: list[list[float]] = []
        loss_fn_outputs: list[dict[str, TensorData]] = []
        metrics: dict[str, float] = {}

        if loss_fn == "cross_entropy":
            weight_sum = math.fsum(
                w for row in fwd_cache for w in row["weights"]
            )
            active_tokens = sum(1 for row in fwd_cache for w in row["weights"] if w > 0.0)
            total_nll = 0.0
            for row in fwd_cache:
                nlls = [-lp for lp in row["target_lps"]]
                if weight_sum > 0.0:
                    c_vec = [-w / weight_sum for w in row["weights"]]
                    total_nll += math.fsum(w * nll for w, nll in zip(row["weights"], nlls, strict=True))
                else:
                    c_vec = [0.0] * row["seq_len"]
                per_datum_c.append(c_vec)
                loss_fn_outputs.append(
                    {
                        "logprobs": TensorData.from_floats(row["target_lps"]),
                        "elementwise_loss": TensorData.from_floats(nlls),
                    }
                )
            mean_loss = total_nll / weight_sum if weight_sum > 0.0 else 0.0
            metrics.update(
                {
                    "loss": mean_loss,
                    "mean_nll": mean_loss,
                    "weight_sum": weight_sum,
                    "num_tokens": float(active_tokens),
                }
            )

        elif loss_fn in ("importance_sampling", "ppo", "dr_grpo", "cispo"):
            clip_eps = float(cfg.get("clip_epsilon", 0.2))
            if not math.isfinite(clip_eps) or not (0.0 <= clip_eps < 1.0):
                raise ServiceValidationError("clip_epsilon must be finite and in [0, 1)")
            clip_lo = float(cfg.get("clip_low_threshold", 1.0 - clip_eps))
            clip_hi = float(cfg.get("clip_high_threshold", 1.0 + clip_eps))
            if not (math.isfinite(clip_lo) and math.isfinite(clip_hi) and 0.0 < clip_lo <= clip_hi):
                raise ServiceValidationError("clip thresholds must be finite with 0 < low <= high")

            tis_cap_raw = cfg.get("tis_cap")
            tis_cap: float | None = None
            if tis_cap_raw is not None:
                tis_cap = float(tis_cap_raw)
                if not math.isfinite(tis_cap) or tis_cap <= 0.0:
                    raise ServiceValidationError("tis_cap must be finite and > 0")
            elif loss_fn == "dr_grpo":
                tis_cap = 2.0

            kl_coef = float(cfg.get("kl_coef", 0.0))
            if not math.isfinite(kl_coef) or kl_coef < 0.0:
                raise ServiceValidationError("kl_coef must be finite and >= 0")

            weight_sum = math.fsum(w for row in fwd_cache for w in row["weights"])
            if loss_fn == "dr_grpo" and cfg.get("max_completion_tokens") is not None:
                max_comp = float(cfg["max_completion_tokens"])
                if not math.isfinite(max_comp) or max_comp <= 0.0:
                    raise ServiceValidationError("max_completion_tokens must be finite and > 0")
                denom = float(len(fwd_cache)) * max_comp
            else:
                denom = weight_sum

            active_tokens = 0
            total_loss = 0.0
            ratio_sum = 0.0
            clip_sum = 0.0
            approx_kl_sum = 0.0
            kl_loss_sum = 0.0

            for row in fwd_cache:
                datum = row["datum"]
                seq_len = row["seq_len"]
                old_lps = self._extract_1d_floats(datum, "logprobs", seq_len, required=True)
                advs = self._extract_1d_floats(datum, "advantages", seq_len, required=True)
                beh_lps = (
                    self._extract_1d_floats(datum, "behavior_logprobs", seq_len, required=False)
                    if "behavior_logprobs" in datum.loss_fn_inputs
                    else old_lps
                )
                if kl_coef > 0.0:
                    if "ref_logprobs" not in datum.loss_fn_inputs:
                        raise ServiceValidationError(
                            f"{loss_fn} with kl_coef={kl_coef} > 0 requires 'ref_logprobs' "
                            "in loss_fn_inputs"
                        )
                    ref_lps = self._extract_1d_floats(datum, "ref_logprobs", seq_len, required=True)
                else:
                    ref_lps = old_lps

                c_vec: list[float] = []
                elem_losses: list[float] = []
                for t in range(seq_len):
                    w = row["weights"][t]
                    new_lp = row["target_lps"][t]
                    old_lp = old_lps[t]
                    adv = advs[t]
                    if w == 0.0 or denom <= 0.0:
                        c_vec.append(0.0)
                        elem_losses.append(0.0)
                        continue

                    active_tokens += 1
                    log_r = new_lp - old_lp
                    ratio = _safe_exp(log_r, f"{loss_fn}.ratio")
                    ratio_sum += w * ratio
                    approx_kl_sum += w * ((ratio - 1.0) - log_r)

                    if loss_fn == "importance_sampling":
                        if tis_cap is not None and ratio > tis_cap:
                            surr = tis_cap * adv
                            d_surr = 0.0
                            clip_sum += w
                        else:
                            surr = ratio * adv
                            d_surr = ratio * adv
                        tok_loss = -surr
                        tok_grad = -d_surr
                    elif loss_fn == "ppo":
                        unclipped = ratio * adv
                        clipped_r = min(max(ratio, clip_lo), clip_hi)
                        clipped = clipped_r * adv
                        if ratio < clip_lo or ratio > clip_hi:
                            clip_sum += w
                        if unclipped <= clipped:
                            tok_loss = -unclipped
                            tok_grad = -ratio * adv
                        else:
                            tok_loss = -clipped
                            tok_grad = 0.0
                    elif loss_fn == "dr_grpo":
                        # Detached cross-engine TIS weight when behavior_logprobs differs from old_lps.
                        rho = _safe_exp(old_lp - beh_lps[t], "dr_grpo.tis_rho")
                        tis_w = min(rho, tis_cap) if tis_cap is not None else rho
                        unclipped = ratio * adv
                        clipped_r = min(max(ratio, clip_lo), clip_hi)
                        clipped = clipped_r * adv
                        if ratio < clip_lo or ratio > clip_hi:
                            clip_sum += w
                        if unclipped <= clipped:
                            tok_loss = -tis_w * unclipped
                            tok_grad = -tis_w * ratio * adv
                        else:
                            tok_loss = -tis_w * clipped
                            tok_grad = 0.0
                    else:  # cispo
                        clipped_r = min(max(ratio, clip_lo), clip_hi)
                        if ratio < clip_lo or ratio > clip_hi:
                            clip_sum += w
                        # Stop-gradient clipped importance weight * adv * log p(y_t).
                        tok_loss = -clipped_r * adv * new_lp
                        tok_grad = -clipped_r * adv

                    # Optional K3-KL penalty toward ref_logprobs.
                    if kl_coef > 0.0:
                        kl_delta = ref_lps[t] - new_lp
                        exp_delta = _safe_exp(kl_delta, "kl_k3")
                        k3 = exp_delta - kl_delta - 1.0
                        dk3_dnew = 1.0 - exp_delta
                        tok_loss += kl_coef * k3
                        tok_grad += kl_coef * dk3_dnew
                        kl_loss_sum += w * k3

                    total_loss += (w / denom) * tok_loss
                    c_vec.append((w / denom) * tok_grad)
                    elem_losses.append(tok_loss)

                per_datum_c.append(c_vec)
                loss_fn_outputs.append(
                    {
                        "logprobs": TensorData.from_floats(row["target_lps"]),
                        "elementwise_loss": TensorData.from_floats(elem_losses),
                    }
                )

            norm_w = weight_sum if weight_sum > 0.0 else 1.0
            metrics.update(
                {
                    "loss": total_loss,
                    "ratio_mean": ratio_sum / norm_w if weight_sum > 0.0 else 1.0,
                    "clip_fraction": clip_sum / norm_w if weight_sum > 0.0 else 0.0,
                    "approx_kl": approx_kl_sum / norm_w if weight_sum > 0.0 else 0.0,
                    "kl_penalty": kl_loss_sum / norm_w if weight_sum > 0.0 else 0.0,
                    "weight_sum": weight_sum,
                    "num_tokens": float(active_tokens),
                }
            )

        elif loss_fn == "dpo":
            if len(fwd_cache) % 2 != 0:
                raise ServiceValidationError(
                    f"dpo requires an even number of paired (chosen, rejected) datums, "
                    f"got {len(fwd_cache)}"
                )
            beta = float(cfg.get("beta", 0.1))
            if not math.isfinite(beta) or beta <= 0.0:
                raise ServiceValidationError("dpo beta must be finite and > 0")

            num_pairs = len(fwd_cache) // 2
            pair_losses: list[float] = []
            margins: list[float] = []
            chosen_rewards: list[float] = []
            rejected_rewards: list[float] = []
            correct_pairs = 0

            for pair_idx in range(num_pairs):
                chosen_row = fwd_cache[2 * pair_idx]
                rejected_row = fwd_cache[2 * pair_idx + 1]

                def _get_ref(r: dict[str, Any]) -> list[float]:
                    d_obj: Datum = r["datum"]
                    slen: int = r["seq_len"]
                    if "ref_logprobs" in d_obj.loss_fn_inputs:
                        return self._extract_1d_floats(d_obj, "ref_logprobs", slen, required=True)
                    if "logprobs" in d_obj.loss_fn_inputs:
                        return self._extract_1d_floats(d_obj, "logprobs", slen, required=True)
                    raise ServiceValidationError(
                        "dpo datums require 'ref_logprobs' (or 'logprobs') in loss_fn_inputs"
                    )

                c_ref = _get_ref(chosen_row)
                r_ref = _get_ref(rejected_row)

                delta_c = math.fsum(
                    w * (lp - rlp)
                    for w, lp, rlp in zip(
                        chosen_row["weights"], chosen_row["target_lps"], c_ref, strict=True
                    )
                )
                delta_r = math.fsum(
                    w * (lp - rlp)
                    for w, lp, rlp in zip(
                        rejected_row["weights"], rejected_row["target_lps"], r_ref, strict=True
                    )
                )
                margin = beta * (delta_c - delta_r)
                pair_loss = _softplus(-margin)
                sig_neg = _sigmoid(-margin)
                grad_scale = (beta / float(num_pairs)) * sig_neg

                pair_losses.append(pair_loss)
                margins.append(margin)
                chosen_rewards.append(beta * delta_c)
                rejected_rewards.append(beta * delta_r)
                if margin > 0.0:
                    correct_pairs += 1

                per_datum_c.append([-grad_scale * w for w in chosen_row["weights"]])
                per_datum_c.append([+grad_scale * w for w in rejected_row["weights"]])

                loss_fn_outputs.append(
                    {
                        "logprobs": TensorData.from_floats(chosen_row["target_lps"]),
                        "elementwise_loss": TensorData.from_floats([pair_loss] * chosen_row["seq_len"]),
                    }
                )
                loss_fn_outputs.append(
                    {
                        "logprobs": TensorData.from_floats(rejected_row["target_lps"]),
                        "elementwise_loss": TensorData.from_floats(
                            [pair_loss] * rejected_row["seq_len"]
                        ),
                    }
                )

            mean_loss = math.fsum(pair_losses) / float(num_pairs)
            metrics.update(
                {
                    "loss": mean_loss,
                    "dpo_accuracy": float(correct_pairs) / float(num_pairs),
                    "reward_margin": math.fsum(margins) / float(num_pairs),
                    "chosen_reward": math.fsum(chosen_rewards) / float(num_pairs),
                    "rejected_reward": math.fsum(rejected_rewards) / float(num_pairs),
                    "num_pairs": float(num_pairs),
                }
            )

        if r3_positions_total > 0:
            metrics["r3_replay_applied"] = 1.0
            metrics["r3_expert_match_rate"] = float(r3_matches_total) / float(r3_positions_total)

        if not all(math.isfinite(v) for v in metrics.values()):
            raise ServiceValidationError("Non-finite loss or metrics computed; aborting fail-closed")

        if accumulate_grads:
            batch_grad_a = _zeros_2d(rank, base.hidden_dim)
            batch_grad_b = _zeros_2d(base.vocab_size, rank)
            d = base.hidden_dim
            vocab = base.vocab_size

            for row, c_vec in zip(fwd_cache, per_datum_c, strict=True):
                targets = row["targets"]
                all_probs = row["all_probs"]
                all_h_routed = row["all_h_routed"]
                all_u = row["all_u"]
                for t, c_t in enumerate(c_vec):
                    if c_t == 0.0:
                        continue
                    probs_t = all_probs[t]
                    y_t = targets[t]
                    u_t = all_u[t]
                    h_t = all_h_routed[t]
                    # dL/dz_t[v] = c_t * (1[v == y_t] - p_t[v])
                    q_t = [0.0] * rank
                    for v in range(vocab):
                        delta_v = c_t * ((1.0 if v == y_t else 0.0) - probs_t[v])
                        scaled_dv = scale * delta_v
                        gb_v = batch_grad_b[v]
                        lb_v = model.lora_b[v]
                        for j in range(rank):
                            gb_v[j] += scaled_dv * u_t[j]
                            q_t[j] += scaled_dv * lb_v[j]
                    for j in range(rank):
                        q_j = q_t[j]
                        if q_j == 0.0:
                            continue
                        ga_j = batch_grad_a[j]
                        for i in range(d):
                            ga_j[i] += q_j * h_t[i]

            # Fail closed BEFORE mutating accumulated model gradients if any grad is non-finite.
            grad_sq_sum = 0.0
            for j in range(rank):
                for i in range(d):
                    g = batch_grad_a[j][i]
                    if not math.isfinite(g):
                        raise ServiceValidationError("Non-finite gradient in lora_A")
                    grad_sq_sum += g * g
            for v in range(vocab):
                for j in range(rank):
                    g = batch_grad_b[v][j]
                    if not math.isfinite(g):
                        raise ServiceValidationError("Non-finite gradient in lora_B")
                    grad_sq_sum += g * g

            # Commit accumulated gradients atomically.
            for j in range(rank):
                for i in range(d):
                    model.grad_a[j][i] += batch_grad_a[j][i]
            for v in range(vocab):
                for j in range(rank):
                    model.grad_b[v][j] += batch_grad_b[v][j]
            model.accumulated_batches += 1
            metrics["batch_grad_norm"] = math.sqrt(grad_sq_sum)

        return ForwardBackwardOutput(
            loss_fn_outputs=tuple(loss_fn_outputs),
            metrics=metrics,
            step=model.step,
            weight_version=model.weight_version,
        )

    def forward(
        self,
        model_id: str,
        datums: Sequence[Datum],
        loss_fn: str,
        loss_fn_config: Mapping[str, Any] | None = None,
    ) -> ForwardBackwardOutput:
        with self._lock:
            model = self._require_model(model_id)
            return self._run_loss(model, datums, loss_fn, loss_fn_config, accumulate_grads=False)

    def forward_backward(
        self,
        model_id: str,
        datums: Sequence[Datum],
        loss_fn: str,
        loss_fn_config: Mapping[str, Any] | None = None,
    ) -> ForwardBackwardOutput:
        with self._lock:
            model = self._require_model(model_id)
            return self._run_loss(model, datums, loss_fn, loss_fn_config, accumulate_grads=True)

    def optim_step(
        self,
        model_id: str,
        adam_params: AdamParams,
    ) -> OptimStepResponse:
        with self._lock:
            model = self._require_model(model_id)
            rank = model.lora_config.rank
            d = model.base.hidden_dim
            vocab = model.base.vocab_size

            # Verify finite grads & compute global L2 norm BEFORE mutating weights.
            sq_sum = 0.0
            for j in range(rank):
                for i in range(d):
                    g = model.grad_a[j][i]
                    if not math.isfinite(g):
                        raise ServiceValidationError("Non-finite accumulated gradient in lora_A")
                    sq_sum += g * g
            for v in range(vocab):
                for j in range(rank):
                    g = model.grad_b[v][j]
                    if not math.isfinite(g):
                        raise ServiceValidationError("Non-finite accumulated gradient in lora_B")
                    sq_sum += g * g

            grad_norm = math.sqrt(sq_sum)
            clip_scale = 1.0
            if (
                adam_params.grad_clip_norm is not None
                and adam_params.grad_clip_norm > 0.0
                and grad_norm > adam_params.grad_clip_norm
            ):
                clip_scale = adam_params.grad_clip_norm / grad_norm
            clipped_norm = grad_norm * clip_scale

            next_adam_step = model.adam_step + 1
            b1 = adam_params.beta1
            b2 = adam_params.beta2
            lr = adam_params.learning_rate
            eps = adam_params.eps
            wd = adam_params.weight_decay
            bc1 = 1.0 - (b1 ** next_adam_step)
            bc2 = 1.0 - (b2 ** next_adam_step)

            update_sq_sum = 0.0
            for j in range(rank):
                for i in range(d):
                    g = model.grad_a[j][i] * clip_scale
                    m_val = b1 * model.m_a[j][i] + (1.0 - b1) * g
                    v_val = b2 * model.v_a[j][i] + (1.0 - b2) * (g * g)
                    model.m_a[j][i] = m_val
                    model.v_a[j][i] = v_val
                    old_p = model.lora_a[j][i]
                    step_delta = lr * (m_val / bc1) / (math.sqrt(v_val / bc2) + eps)
                    new_p = old_p * (1.0 - lr * wd) - step_delta
                    model.lora_a[j][i] = new_p
                    diff = new_p - old_p
                    update_sq_sum += diff * diff
                    model.grad_a[j][i] = 0.0

            for v in range(vocab):
                for j in range(rank):
                    g = model.grad_b[v][j] * clip_scale
                    m_val = b1 * model.m_b[v][j] + (1.0 - b1) * g
                    v_val = b2 * model.v_b[v][j] + (1.0 - b2) * (g * g)
                    model.m_b[v][j] = m_val
                    model.v_b[v][j] = v_val
                    old_p = model.lora_b[v][j]
                    step_delta = lr * (m_val / bc1) / (math.sqrt(v_val / bc2) + eps)
                    new_p = old_p * (1.0 - lr * wd) - step_delta
                    model.lora_b[v][j] = new_p
                    diff = new_p - old_p
                    update_sq_sum += diff * diff
                    model.grad_b[v][j] = 0.0

            model.adam_step = next_adam_step
            model.step += 1
            model.weight_version += 1
            model.accumulated_batches = 0

            return OptimStepResponse(
                metrics={
                    "grad_norm": grad_norm,
                    "clipped_grad_norm": clipped_norm,
                    "update_norm": math.sqrt(update_sq_sum),
                    "learning_rate": lr,
                },
                step=model.step,
                weight_version=model.weight_version,
            )

    def save_state(
        self,
        model_id: str,
        name: str,
        checkpoint_dir: Path,
        *,
        checkpoint_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            model = self._require_model(model_id)
            dest = Path(checkpoint_dir)
            ckpt_id = checkpoint_id or dest.name
            weights_doc = {
                "base_model": model.base.base_model,
                "vocab_size": model.base.vocab_size,
                "hidden_dim": model.base.hidden_dim,
                "num_experts": model.base.num_experts,
                "top_k_experts": model.base.top_k_experts,
                "lora_config": model.lora_config.to_dict(),
                "lora_a": model.lora_a,
                "lora_b": model.lora_b,
            }
            optimizer_doc = {
                "adam_step": model.adam_step,
                "m_a": model.m_a,
                "v_a": model.v_a,
                "m_b": model.m_b,
                "v_b": model.v_b,
            }
            state_doc = {
                "model_id": model.model_id,
                "base_model": model.base.base_model,
                "model_family": model.model_family,
                "r3_mode": model.r3_mode,
                "step": model.step,
                "weight_version": model.weight_version,
            }
            files = {
                "weights.json": dump_strict_json(weights_doc),
                "optimizer.json": dump_strict_json(optimizer_doc),
                "state.json": dump_strict_json(state_doc),
            }
            merged_meta: dict[str, Any] = {
                **(dict(metadata) if metadata else {}),
                "lora_config": model.lora_config.to_dict(),
                "model_family": model.model_family,
                "r3_mode": model.r3_mode,
            }
            return write_verified_checkpoint(
                dest,
                files,
                kind="state",
                checkpoint_id=ckpt_id,
                model_id=model.model_id,
                base_model=model.base.base_model,
                name=name,
                step=model.step,
                weight_version=model.weight_version,
                metadata=merged_meta,
            )

    def load_state(
        self,
        model_id: str,
        checkpoint_dir: Path,
        manifest: Mapping[str, Any] | None = None,
        load_optimizer: bool = True,
    ) -> ModelMetadata:
        expected_sha = (
            str(manifest["manifest_sha256"])
            if isinstance(manifest, Mapping) and "manifest_sha256" in manifest
            else None
        )
        # ALWAYS verify every file's SHA-256 against manifest.json BEFORE deserializing!
        _verified_manifest, contents = verify_checkpoint_dir(
            checkpoint_dir,
            expected_manifest_sha256=expected_sha,
            expected_kind="state",
        )
        for req_file in ("weights.json", "optimizer.json", "state.json"):
            if req_file not in contents:
                raise CheckpointIntegrityError(f"State checkpoint missing {req_file!r}")

        try:
            weights_doc = parse_strict_json(contents["weights.json"])
            optimizer_doc = parse_strict_json(contents["optimizer.json"])
            state_doc = parse_strict_json(contents["state.json"])
        except ServiceValidationError as exc:
            raise CheckpointIntegrityError(f"Invalid checkpoint JSON payload: {exc}") from exc

        with self._lock:
            model = self._require_model(model_id)
            if weights_doc.get("base_model") != model.base.base_model:
                raise CheckpointIntegrityError(
                    f"Checkpoint base_model {weights_doc.get('base_model')!r} != "
                    f"model base_model {model.base.base_model!r}"
                )
            if (
                weights_doc.get("vocab_size") != model.base.vocab_size
                or weights_doc.get("hidden_dim") != model.base.hidden_dim
            ):
                raise CheckpointIntegrityError("Checkpoint architecture dims mismatch model")
            if "lora_config" in weights_doc:
                ckpt_lora = LoraConfig.from_dict(weights_doc["lora_config"])
                if ckpt_lora.rank != model.lora_config.rank:
                    raise CheckpointIntegrityError(
                        f"Checkpoint LoRA rank {ckpt_lora.rank} != model rank {model.lora_config.rank}"
                    )
                assert ckpt_lora.alpha is not None and model.lora_config.alpha is not None
                if not math.isclose(
                    ckpt_lora.alpha, model.lora_config.alpha, rel_tol=1e-9, abs_tol=1e-12
                ):
                    raise CheckpointIntegrityError(
                        f"Checkpoint LoRA alpha {ckpt_lora.alpha} != "
                        f"model alpha {model.lora_config.alpha}"
                    )
                if ckpt_lora.target_modules != model.lora_config.target_modules:
                    raise CheckpointIntegrityError(
                        "Checkpoint LoRA target_modules differ from live model"
                    )
            rank = model.lora_config.rank
            d = model.base.hidden_dim
            vocab = model.base.vocab_size
            new_a = _validate_2d_matrix(weights_doc.get("lora_a"), rank, d, "lora_a")
            new_b = _validate_2d_matrix(weights_doc.get("lora_b"), vocab, rank, "lora_b")

            if load_optimizer:
                adam_step = optimizer_doc.get("adam_step")
                if isinstance(adam_step, bool) or not isinstance(adam_step, int) or adam_step < 0:
                    raise CheckpointIntegrityError("Checkpoint optimizer.adam_step must be int >= 0")
                new_m_a = _validate_2d_matrix(optimizer_doc.get("m_a"), rank, d, "m_a")
                new_v_a = _validate_2d_matrix(optimizer_doc.get("v_a"), rank, d, "v_a")
                new_m_b = _validate_2d_matrix(optimizer_doc.get("m_b"), vocab, rank, "m_b")
                new_v_b = _validate_2d_matrix(optimizer_doc.get("v_b"), vocab, rank, "v_b")
            else:
                adam_step = 0
                new_m_a = _zeros_2d(rank, d)
                new_v_a = _zeros_2d(rank, d)
                new_m_b = _zeros_2d(vocab, rank)
                new_v_b = _zeros_2d(vocab, rank)

            new_step = state_doc.get("step")
            new_wv = state_doc.get("weight_version")
            if isinstance(new_step, bool) or not isinstance(new_step, int) or new_step < 0:
                raise CheckpointIntegrityError("Checkpoint state.step must be int >= 0")
            if isinstance(new_wv, bool) or not isinstance(new_wv, int) or new_wv < 0:
                raise CheckpointIntegrityError("Checkpoint state.weight_version must be int >= 0")

            # Commit atomically after all validations succeeded.
            model.lora_a = new_a
            model.lora_b = new_b
            model.m_a = new_m_a
            model.v_a = new_v_a
            model.m_b = new_m_b
            model.v_b = new_v_b
            model.adam_step = adam_step
            model.step = new_step
            model.weight_version = new_wv
            model.grad_a = _zeros_2d(rank, d)
            model.grad_b = _zeros_2d(vocab, rank)
            model.accumulated_batches = 0
            return model.metadata()

    def export_sampler_weights(
        self,
        model_id: str,
        name: str,
        export_dir: Path,
        *,
        checkpoint_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            model = self._require_model(model_id)
            dest = Path(export_dir)
            ckpt_id = checkpoint_id or dest.name
            adapter_doc = {
                "base_model": model.base.base_model,
                "vocab_size": model.base.vocab_size,
                "hidden_dim": model.base.hidden_dim,
                "num_experts": model.base.num_experts,
                "top_k_experts": model.base.top_k_experts,
                "lora_config": model.lora_config.to_dict(),
                "lora_scale": model.lora_scale,
                "step": model.step,
                "weight_version": model.weight_version,
                "lora_a": _copy_2d(model.lora_a),
                "lora_b": _copy_2d(model.lora_b),
            }
            files = {
                "adapter_weights.json": dump_strict_json(adapter_doc),
            }
            return write_verified_checkpoint(
                dest,
                files,
                kind="sampler_weights",
                checkpoint_id=ckpt_id,
                model_id=model.model_id,
                base_model=model.base.base_model,
                name=name,
                step=model.step,
                weight_version=model.weight_version,
                metadata=metadata,
            )

    def create_sampler(
        self,
        sampler_id: str,
        base_model: str,
        adapter_dir: Path | None = None,
        manifest: Mapping[str, Any] | None = None,
    ) -> SamplerMetadata:
        lora_a_frozen: tuple[tuple[float, ...], ...] | None = None
        lora_b_frozen: tuple[tuple[float, ...], ...] | None = None
        lora_scale = 1.0
        weight_version = 0
        source_model_id: str | None = None
        checkpoint_uri: str | None = None
        manifest_sha: str | None = None
        resolved_base = base_model

        if adapter_dir is not None:
            expected_sha = (
                str(manifest["manifest_sha256"])
                if isinstance(manifest, Mapping) and "manifest_sha256" in manifest
                else None
            )
            # ALWAYS verify SHA-256 of EVERY file BEFORE deserializing adapter weights!
            verified_manifest, contents = verify_checkpoint_dir(
                adapter_dir,
                expected_manifest_sha256=expected_sha,
            )
            manifest_sha = str(verified_manifest["manifest_sha256"])
            checkpoint_uri = str(verified_manifest.get("uri") or "") or None
            source_model_id = str(verified_manifest.get("model_id") or "") or None
            weight_version = int(verified_manifest.get("weight_version", 0))

            payload_key = (
                "adapter_weights.json"
                if "adapter_weights.json" in contents
                else ("weights.json" if "weights.json" in contents else None)
            )
            if payload_key is None:
                raise CheckpointIntegrityError(
                    "Sampler checkpoint missing 'adapter_weights.json' or 'weights.json'"
                )
            try:
                adapter_doc = parse_strict_json(contents[payload_key])
            except ServiceValidationError as exc:
                raise CheckpointIntegrityError(f"Invalid adapter weights JSON: {exc}") from exc

            ckpt_base = str(adapter_doc.get("base_model", ""))
            if resolved_base and ckpt_base and resolved_base != ckpt_base:
                raise CheckpointIntegrityError(
                    f"Adapter base_model {ckpt_base!r} != requested base_model {resolved_base!r}"
                )
            resolved_base = ckpt_base or resolved_base
            lora_cfg = LoraConfig.from_dict(adapter_doc["lora_config"])
            assert lora_cfg.alpha is not None
            lora_scale = float(adapter_doc.get("lora_scale", lora_cfg.alpha / lora_cfg.rank))
            base = self._get_or_build_base(resolved_base)
            mat_a = _validate_2d_matrix(
                adapter_doc.get("lora_a"), lora_cfg.rank, base.hidden_dim, "lora_a"
            )
            mat_b = _validate_2d_matrix(
                adapter_doc.get("lora_b"), base.vocab_size, lora_cfg.rank, "lora_b"
            )
            lora_a_frozen = tuple(tuple(row) for row in mat_a)
            lora_b_frozen = tuple(tuple(row) for row in mat_b)
        else:
            base = self._get_or_build_base(resolved_base)

        sampler = _ReferenceSamplerState(
            sampler_id=sampler_id,
            base=base,
            lora_a=lora_a_frozen,
            lora_b=lora_b_frozen,
            lora_scale=lora_scale,
            weight_version=weight_version,
            model_id=source_model_id,
            checkpoint_uri=checkpoint_uri,
            manifest_sha256=manifest_sha,
        )
        with self._lock:
            if sampler_id in self._samplers:
                raise ServiceValidationError(f"Sampler {sampler_id!r} already exists")
            self._samplers[sampler_id] = sampler
        return sampler.metadata()

    def close_sampler(self, sampler_id: str) -> None:
        with self._lock:
            if sampler_id not in self._samplers:
                raise KeyError(f"Unknown sampler_id: {sampler_id!r}")
            del self._samplers[sampler_id]

    def _sample_next_token(
        self,
        logits: Sequence[float],
        params: SamplingParams,
        rng: random.Random,
    ) -> tuple[int, float]:
        raw_lps, _ = _log_softmax(logits)
        if params.temperature == 0.0:
            best_tok = max(range(len(logits)), key=lambda v: (logits[v], -v))
            return best_tok, raw_lps[best_tok]

        scaled = [z / params.temperature for z in logits]
        _, probs = _log_softmax(scaled)

        # Deterministic descending order (tie-break by token id).
        ranked = sorted(range(len(probs)), key=lambda v: (-probs[v], v))
        if params.top_k != -1:
            ranked = ranked[: params.top_k]

        if params.top_p < 1.0:
            kept: list[int] = []
            cum = 0.0
            for v in ranked:
                kept.append(v)
                cum += probs[v]
                if cum >= params.top_p:
                    break
            ranked = kept

        kept_probs = [probs[v] for v in ranked]
        norm = math.fsum(kept_probs)
        if norm <= 0.0:
            chosen = ranked[0]
            return chosen, raw_lps[chosen] if params.logprobs_mode == "raw" else 0.0
        norm_probs = [p / norm for p in kept_probs]

        draw = rng.random()
        acc = 0.0
        chosen_idx = len(ranked) - 1
        for idx, p in enumerate(norm_probs):
            acc += p
            if draw <= acc:
                chosen_idx = idx
                break
        chosen_tok = ranked[chosen_idx]
        if params.logprobs_mode == "raw":
            return chosen_tok, raw_lps[chosen_tok]
        chosen_p = max(norm_probs[chosen_idx], 1e-38)
        return chosen_tok, math.log(chosen_p)

    def sample(
        self,
        sampler_id: str,
        prompt: ModelInput,
        num_samples: int = 1,
        sampling_params: SamplingParams | None = None,
        include_prompt_logprobs: bool = False,
    ) -> SampleResponse:
        if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples < 1:
            raise ServiceValidationError("num_samples must be a positive integer")
        params = sampling_params or SamplingParams()
        prompt_tokens = prompt.to_ints()
        if not prompt_tokens:
            raise ServiceValidationError("sample prompt must be non-empty")

        sampler = self._require_sampler(sampler_id)
        base = sampler.base
        stop_id_set = set(params.stop_token_ids)

        # Evaluate prompt once to obtain final hidden state & optional prompt logprobs.
        h_prompt = [0.0] * base.hidden_dim
        prompt_lps: list[float | None] = [None]
        last_logits: list[float] = []
        last_selected: tuple[int, ...] = ()
        for pos, tok in enumerate(prompt_tokens):
            if pos > 0 and include_prompt_logprobs:
                lp_prev, _ = _log_softmax(last_logits)
                prompt_lps.append(lp_prev[self._map_token(tok, base.vocab_size)])
            h_prompt, _, _, last_logits, last_selected, _ = self._step_hidden_and_logits(
                base,
                sampler.lora_a,
                sampler.lora_b,
                sampler.lora_scale,
                tok,
                h_prompt,
            )

        base_seed = (
            params.seed
            if params.seed is not None
            else _seed_from_label(f"sample:{sampler_id}:{sampler.weight_version}:{prompt_tokens}")
        )
        sequences: list[SampledSequence] = []
        for s_idx in range(num_samples):
            rng = random.Random(base_seed + s_idx * 1_000_003)
            h_cur = list(h_prompt)
            logits_cur = list(last_logits)
            selected_cur = last_selected

            gen_tokens: list[int] = []
            gen_logprobs: list[float] = []
            gen_experts: list[int] = []
            stop_reason = "length"

            for step_i in range(params.max_tokens):
                tok, tok_lp = self._sample_next_token(logits_cur, params, rng)
                gen_tokens.append(tok)
                gen_logprobs.append(tok_lp)
                if params.return_routed_experts:
                    gen_experts.extend(selected_cur)
                if tok in stop_id_set:
                    stop_reason = "stop"
                    break
                if params.stop:
                    decoded = bytes(t & 0xFF for t in gen_tokens).decode("utf-8", errors="replace")
                    if any(s in decoded for s in params.stop):
                        stop_reason = "stop"
                        break
                if step_i + 1 < params.max_tokens:
                    h_cur, _, _, logits_cur, selected_cur, _ = self._step_hidden_and_logits(
                        base,
                        sampler.lora_a,
                        sampler.lora_b,
                        sampler.lora_scale,
                        tok,
                        h_cur,
                    )

            routed_tensor = (
                TensorData.from_ints(
                    gen_experts,
                    dtype="uint16",
                    shape=(len(gen_tokens), base.top_k_experts),
                )
                if params.return_routed_experts
                else None
            )
            sequences.append(
                SampledSequence(
                    tokens=tuple(gen_tokens),
                    logprobs=tuple(gen_logprobs) if params.logprobs else None,
                    stop_reason=stop_reason,
                    routed_experts=routed_tensor,
                )
            )

        return SampleResponse(
            sequences=tuple(sequences),
            prompt_logprobs=tuple(prompt_lps) if include_prompt_logprobs else None,
            sampler_id=sampler_id,
            weight_version=sampler.weight_version,
            metrics={
                "num_samples": float(num_samples),
                "mean_generated_tokens": (
                    sum(len(s.tokens) for s in sequences) / float(len(sequences))
                ),
            },
        )

    def compute_logprobs(
        self,
        sampler_id: str,
        prompt: ModelInput,
    ) -> list[float | None]:
        tokens = prompt.to_ints()
        if not tokens:
            raise ServiceValidationError("compute_logprobs prompt must be non-empty")
        sampler = self._require_sampler(sampler_id)
        base = sampler.base
        all_lp, _, _, _, _, _, _ = self._forward_tokens(
            base,
            sampler.lora_a,
            sampler.lora_b,
            sampler.lora_scale,
            tokens,
        )
        out: list[float | None] = [None]
        for pos in range(1, len(tokens)):
            target_idx = self._map_token(tokens[pos], base.vocab_size)
            out.append(all_lp[pos - 1][target_idx])
        return out

    def shutdown(self) -> None:
        with self._lock:
            self._models.clear()
            self._samplers.clear()
