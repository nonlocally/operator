"""Structural protocols and lazy type adapters for ``nlop.service`` compatibility.

This module uses only the Python standard library. When ``nlop.service.types`` is
importable, the factory helpers construct the canonical ``nlop.service`` dataclasses;
otherwise they fall back to structurally identical pure-stdlib dataclasses so
``nlop.cookbook`` works standalone and seamlessly upgrades once ``nlop.service`` is
present.
"""

from __future__ import annotations

import importlib
import inspect
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Generic, Literal, Protocol, TypeVar, runtime_checkable

T = TypeVar("T")

TensorDType = Literal["int64", "float32", "uint8", "uint16"]
_VALID_DTYPES = frozenset({"int64", "float32", "uint8", "uint16"})
_INT_DTYPES = frozenset({"int64", "uint8", "uint16"})


# ---------------------------------------------------------------------------
# Structural protocols matching ``nlop.service`` (nlop-service-v1)
# ---------------------------------------------------------------------------


@runtime_checkable
class ModelInputProtocol(Protocol):
    """Protocol matching ``nlop.service.types.ModelInput``."""

    @property
    def length(self) -> int: ...

    def to_ints(self) -> tuple[int, ...]: ...


@runtime_checkable
class TensorDataProtocol(Protocol):
    """Protocol matching ``nlop.service.types.TensorData``."""

    data: tuple[float | int, ...]
    dtype: str
    shape: tuple[int, ...] | None


@runtime_checkable
class DatumProtocol(Protocol):
    """Protocol matching ``nlop.service.types.Datum``."""

    model_input: Any
    loss_fn_inputs: Mapping[str, Any]


@runtime_checkable
class APIFutureProtocol(Protocol[T]):
    """Protocol matching ``nlop.service.client.APIFuture``."""

    def result(self, timeout: float | None = None) -> T: ...

    def __await__(self) -> Any: ...


@runtime_checkable
class SampledSequenceProtocol(Protocol):
    """Protocol matching ``nlop.service.types.SampledSequence``."""

    tokens: Sequence[int]
    logprobs: Sequence[float] | None
    stop_reason: str
    text: str | None
    routed_experts: Any
    routed_experts_blob_ref: str | None


@runtime_checkable
class SampleResponseProtocol(Protocol):
    """Protocol matching ``nlop.service.types.SampleResponse``."""

    sequences: Sequence[SampledSequenceProtocol]


@runtime_checkable
class SamplingClientProtocol(Protocol):
    """Protocol matching ``nlop.service.client.SamplingClient``."""

    def sample(
        self,
        prompt: Any,
        num_samples: int = 1,
        sampling_params: Any = None,
        include_prompt_logprobs: bool = False,
    ) -> APIFutureProtocol[Any]: ...

    def compute_logprobs(self, prompt: Any) -> APIFutureProtocol[list[float | None]]: ...


@runtime_checkable
class TrainingClientProtocol(Protocol):
    """Protocol matching ``nlop.service.client.TrainingClient``."""

    def forward(
        self,
        data: Sequence[Any],
        loss_fn: str,
        loss_fn_config: Mapping[str, Any] | None = None,
    ) -> APIFutureProtocol[Any]: ...

    def forward_backward(
        self,
        data: Sequence[Any],
        loss_fn: str,
        loss_fn_config: Mapping[str, Any] | None = None,
    ) -> APIFutureProtocol[Any]: ...

    def optim_step(self, adam_params: Any) -> APIFutureProtocol[Any]: ...

    def save_state(self, name: str) -> APIFutureProtocol[Any]: ...

    def load_state(self, uri: str, load_optimizer: bool = True) -> APIFutureProtocol[Any]: ...

    def save_weights_for_sampler(self, name: str) -> APIFutureProtocol[Any]: ...

    def save_weights_and_get_sampling_client(
        self, name: str | None = None
    ) -> SamplingClientProtocol: ...


# ---------------------------------------------------------------------------
# Pure-stdlib fallback dataclasses (identical signatures to ``nlop.service.types``)
# ---------------------------------------------------------------------------


def _validate_int_token(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an int, got {type(value).__name__}")
    return int(value)


def _validate_finite_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number, got {type(value).__name__}")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return numeric


@dataclass(frozen=True)
class FallbackEncodedTextChunk:
    """Fallback ``EncodedTextChunk`` used when ``nlop.service.types`` is absent."""

    tokens: tuple[int, ...]
    type: str = "encoded_text"

    def __post_init__(self) -> None:
        normalized = tuple(_validate_int_token(t, "token") for t in self.tokens)
        object.__setattr__(self, "tokens", normalized)

    @property
    def length(self) -> int:
        return len(self.tokens)


@dataclass(frozen=True)
class FallbackModelInput:
    """Fallback ``ModelInput`` matching ``nlop.service.types.ModelInput``."""

    chunks: tuple[FallbackEncodedTextChunk, ...]

    @classmethod
    def from_ints(cls, tokens: Sequence[int]) -> FallbackModelInput:
        if isinstance(tokens, (str, bytes, bytearray)):
            raise TypeError("tokens must be a sequence of integers")
        return cls(chunks=(FallbackEncodedTextChunk(tuple(tokens)),))

    def to_ints(self) -> tuple[int, ...]:
        out: list[int] = []
        for chunk in self.chunks:
            out.extend(chunk.tokens)
        return tuple(out)

    @property
    def length(self) -> int:
        return sum(chunk.length for chunk in self.chunks)


@dataclass(frozen=True)
class FallbackTensorData:
    """Fallback ``TensorData`` matching ``nlop.service.types.TensorData``."""

    data: tuple[float | int, ...]
    dtype: TensorDType
    shape: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.dtype not in _VALID_DTYPES:
            raise ValueError(
                f"Unsupported dtype {self.dtype!r}; expected one of {sorted(_VALID_DTYPES)}"
            )
        if self.dtype in _INT_DTYPES:
            coerced: tuple[float | int, ...] = tuple(
                _validate_int_token(v, f"TensorData({self.dtype})") for v in self.data
            )
            if self.dtype == "uint8":
                for v in coerced:
                    if not 0 <= int(v) <= 255:
                        raise ValueError(f"uint8 value out of range: {v}")
            elif self.dtype == "uint16":
                for v in coerced:
                    if not 0 <= int(v) <= 65535:
                        raise ValueError(f"uint16 value out of range: {v}")
        else:
            coerced = tuple(_validate_finite_float(v, "TensorData(float32)") for v in self.data)
        object.__setattr__(self, "data", coerced)

        if self.shape is not None:
            norm_shape = tuple(_validate_int_token(dim, "shape dim") for dim in self.shape)
            if any(dim < 0 for dim in norm_shape):
                raise ValueError(f"shape dimensions must be non-negative: {norm_shape}")
            expected = 1
            for dim in norm_shape:
                expected *= dim
            if expected != len(coerced):
                raise ValueError(
                    f"TensorData shape {norm_shape} expects {expected} elements, got {len(coerced)}"
                )
            object.__setattr__(self, "shape", norm_shape)


@dataclass(frozen=True)
class FallbackDatum:
    """Fallback ``Datum`` matching ``nlop.service.types.Datum``."""

    model_input: Any
    loss_fn_inputs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.loss_fn_inputs, Mapping):
            raise ValueError("loss_fn_inputs must be a mapping")
        object.__setattr__(self, "loss_fn_inputs", dict(self.loss_fn_inputs))


@dataclass(frozen=True)
class FallbackAdamParams:
    """Fallback ``AdamParams`` matching ``nlop.service.types.AdamParams``."""

    learning_rate: float = 1e-4
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.0
    grad_clip_norm: float = 1.0

    def __post_init__(self) -> None:
        lr = _validate_finite_float(self.learning_rate, "learning_rate")
        beta1 = _validate_finite_float(self.beta1, "beta1")
        beta2 = _validate_finite_float(self.beta2, "beta2")
        eps = _validate_finite_float(self.eps, "eps")
        wd = _validate_finite_float(self.weight_decay, "weight_decay")
        clip = _validate_finite_float(self.grad_clip_norm, "grad_clip_norm")
        if lr < 0.0:
            raise ValueError("learning_rate must be non-negative")
        if not 0.0 <= beta1 < 1.0:
            raise ValueError("beta1 must be in [0, 1)")
        if not 0.0 <= beta2 < 1.0:
            raise ValueError("beta2 must be in [0, 1)")
        if eps <= 0.0:
            raise ValueError("eps must be positive")
        if wd < 0.0:
            raise ValueError("weight_decay must be non-negative")
        if clip < 0.0:
            raise ValueError("grad_clip_norm must be non-negative")
        object.__setattr__(self, "learning_rate", lr)
        object.__setattr__(self, "beta1", beta1)
        object.__setattr__(self, "beta2", beta2)
        object.__setattr__(self, "eps", eps)
        object.__setattr__(self, "weight_decay", wd)
        object.__setattr__(self, "grad_clip_norm", clip)


@dataclass(frozen=True)
class FallbackSamplingParams:
    """Fallback ``SamplingParams`` matching ``nlop.service.types.SamplingParams``."""

    max_tokens: int = 512
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    stop: tuple[str, ...] = ()
    stop_token_ids: tuple[int, ...] = ()
    seed: int | None = None
    logprobs: bool = True
    logprobs_mode: Literal["raw", "processed"] = "raw"
    return_routed_experts: bool = False

    def __post_init__(self) -> None:
        max_tok = _validate_int_token(self.max_tokens, "max_tokens")
        if max_tok < 1:
            raise ValueError("max_tokens must be >= 1")
        temp = _validate_finite_float(self.temperature, "temperature")
        if temp < 0.0:
            raise ValueError("temperature must be >= 0.0")
        top_p = _validate_finite_float(self.top_p, "top_p")
        if not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        top_k = _validate_int_token(self.top_k, "top_k")
        if top_k < -1 or top_k == 0:
            raise ValueError("top_k must be -1 or a positive integer")
        stop = tuple(str(s) for s in self.stop)
        stop_ids = tuple(_validate_int_token(tid, "stop_token_id") for tid in self.stop_token_ids)
        seed = _validate_int_token(self.seed, "seed") if self.seed is not None else None
        object.__setattr__(self, "max_tokens", max_tok)
        object.__setattr__(self, "temperature", temp)
        object.__setattr__(self, "top_p", top_p)
        object.__setattr__(self, "top_k", top_k)
        object.__setattr__(self, "stop", stop)
        object.__setattr__(self, "stop_token_ids", stop_ids)
        object.__setattr__(self, "seed", seed)
        object.__setattr__(self, "logprobs", bool(self.logprobs))
        object.__setattr__(self, "return_routed_experts", bool(self.return_routed_experts))


@dataclass(frozen=True)
class FallbackSampledSequence:
    """Fallback ``SampledSequence`` matching ``nlop.service.types.SampledSequence``."""

    tokens: tuple[int, ...]
    logprobs: tuple[float, ...] | None = None
    stop_reason: str = "stop"
    text: str | None = None
    routed_experts: Any = None
    routed_experts_blob_ref: str | None = None


@dataclass(frozen=True)
class FallbackSampleResponse:
    """Fallback ``SampleResponse`` matching ``nlop.service.types.SampleResponse``."""

    sequences: tuple[FallbackSampledSequence, ...]
    prompt_logprobs: tuple[float | None, ...] | None = None


class ImmediateFuture(Generic[T]):
    """Minimal ``APIFuture``-compatible wrapper for immediate values (sync + await)."""

    def __init__(self, value: T) -> None:
        self._value = value

    def result(self, timeout: float | None = None) -> T:
        del timeout
        return self._value

    def __await__(self) -> Any:
        async def _coro() -> T:
            return self._value

        return _coro().__await__()


# ---------------------------------------------------------------------------
# Lazy ``nlop.service.types`` constructors & future / response helpers
# ---------------------------------------------------------------------------


def _load_service_types_module() -> Any | None:
    try:
        return importlib.import_module("nlop.service.types")
    except ModuleNotFoundError as exc:
        if exc.name in ("nlop.service", "nlop.service.types"):
            return None
        raise


def get_service_type(name: str, fallback: type[Any]) -> type[Any]:
    """Return ``nlop.service.types.<name>`` when available, else ``fallback``."""
    mod = _load_service_types_module()
    if mod is not None and hasattr(mod, name):
        return getattr(mod, name)
    return fallback


def make_model_input(tokens: Sequence[int]) -> Any:
    """Construct a ``ModelInput`` from integer tokens using ``nlop.service.types`` when present."""
    cls = get_service_type("ModelInput", FallbackModelInput)
    return cls.from_ints(tuple(int(t) for t in tokens))


def make_tensor_data(
    data: Sequence[float | int],
    dtype: TensorDType,
    shape: tuple[int, ...] | None = None,
) -> Any:
    """Construct a ``TensorData`` using ``nlop.service.types`` when present."""
    cls = get_service_type("TensorData", FallbackTensorData)
    if dtype in _INT_DTYPES:
        coerced: tuple[float | int, ...] = tuple(
            _validate_int_token(v, f"TensorData({dtype})") for v in data
        )
    else:
        coerced = tuple(_validate_finite_float(v, "TensorData(float32)") for v in data)
    return cls(data=coerced, dtype=dtype, shape=shape)


def make_datum(model_input: Any, loss_fn_inputs: Mapping[str, Any]) -> Any:
    """Construct a ``Datum`` using ``nlop.service.types`` when present."""
    cls = get_service_type("Datum", FallbackDatum)
    return cls(model_input=model_input, loss_fn_inputs=dict(loss_fn_inputs))


def make_adam_params(
    *,
    learning_rate: float = 1e-4,
    beta1: float = 0.9,
    beta2: float = 0.95,
    eps: float = 1e-8,
    weight_decay: float = 0.0,
    grad_clip_norm: float = 1.0,
) -> Any:
    """Construct ``AdamParams`` using ``nlop.service.types`` when present."""
    cls = get_service_type("AdamParams", FallbackAdamParams)
    return cls(
        learning_rate=learning_rate,
        beta1=beta1,
        beta2=beta2,
        eps=eps,
        weight_decay=weight_decay,
        grad_clip_norm=grad_clip_norm,
    )


def make_sampling_params(
    *,
    max_tokens: int = 512,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = -1,
    stop: Sequence[str] = (),
    stop_token_ids: Sequence[int] = (),
    seed: int | None = None,
    logprobs: bool = True,
    logprobs_mode: Literal["raw", "processed"] = "raw",
    return_routed_experts: bool = False,
) -> Any:
    """Construct ``SamplingParams`` using ``nlop.service.types`` when present."""
    cls = get_service_type("SamplingParams", FallbackSamplingParams)
    kwargs: dict[str, Any] = {
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "stop": tuple(stop),
        "stop_token_ids": tuple(int(tid) for tid in stop_token_ids),
        "seed": seed,
        "logprobs": logprobs,
        "return_routed_experts": return_routed_experts,
    }
    try:
        sig = inspect.signature(cls)
        if "logprobs_mode" in sig.parameters:
            kwargs["logprobs_mode"] = logprobs_mode
    except (TypeError, ValueError):
        pass
    return cls(**kwargs)


def resolve_future(value_or_future: Any, *, timeout: float | None = None) -> Any:
    """Resolve an ``APIFuture``-like object synchronously, or return immediate values as-is."""
    result_fn = getattr(value_or_future, "result", None)
    if callable(result_fn):
        if timeout is None:
            return result_fn()
        try:
            sig = inspect.signature(result_fn)
            if "timeout" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                return result_fn(timeout=timeout)
        except (TypeError, ValueError):
            pass
        return result_fn()
    return value_or_future


def extract_model_input_tokens(model_input: Any) -> tuple[int, ...]:
    """Extract token IDs from a ``ModelInput`` or integer sequence."""
    if hasattr(model_input, "to_ints") and callable(model_input.to_ints):
        return tuple(int(t) for t in model_input.to_ints())
    if isinstance(model_input, Sequence) and not isinstance(model_input, (str, bytes, bytearray)):
        return tuple(_validate_int_token(t, "token") for t in model_input)
    raise TypeError(f"Expected ModelInput or token sequence, got {type(model_input).__name__}")


_LOSS_KEYS: tuple[str, ...] = ("loss", "loss:mean", "loss:sum")


def extract_metrics_and_loss(output: Any) -> tuple[float, dict[str, float]]:
    """Extract finite scalar ``loss`` and numeric ``metrics`` from a forward/backward response.

    Searches both top-level keys/attributes and nested ``metrics`` for ``loss``,
    ``loss:mean``, or ``loss:sum`` (then per-datum scalar ``loss`` in
    ``loss_fn_outputs``). Fails closed with ``ValueError`` if no finite loss is
    present rather than silently returning ``0.0``.
    """
    metrics: dict[str, float] = {}
    is_map = isinstance(output, Mapping)
    nested_metrics = output.get("metrics") if is_map else getattr(output, "metrics", None)
    raw_metrics = nested_metrics if isinstance(nested_metrics, Mapping) else (output if is_map else None)

    if isinstance(raw_metrics, Mapping):
        for key, val in raw_metrics.items():
            if not isinstance(val, bool) and isinstance(val, (int, float)):
                fval = float(val)
                if not math.isfinite(fval):
                    raise ValueError(f"Non-finite metric {key!r}: {val!r}")
                metrics[str(key)] = fval

    loss_val: Any = None
    # 1. Explicit top-level keys/attributes ("loss", "loss:mean", "loss:sum")
    for key in _LOSS_KEYS:
        candidate = output.get(key) if is_map else getattr(output, key, None)
        if candidate is not None:
            loss_val = candidate
            break

    # 2. Nested metrics map ("loss", "loss:mean", "loss:sum")
    if loss_val is None:
        for key in _LOSS_KEYS:
            if key in metrics:
                loss_val = metrics[key]
                break

    # 3. Per-datum scalar loss in loss_fn_outputs
    if loss_val is None:
        outputs = (
            output.get("loss_fn_outputs")
            if is_map
            else getattr(output, "loss_fn_outputs", None)
        )
        if isinstance(outputs, Sequence) and not isinstance(outputs, (str, bytes, bytearray)):
            losses: list[float] = []
            for item in outputs:
                if isinstance(item, Mapping):
                    for key in _LOSS_KEYS:
                        if key in item and item[key] is not None:
                            losses.append(_validate_finite_float(item[key], key))
                            break
            if losses:
                loss_val = math.fsum(losses) / len(losses)

    if loss_val is None:
        raise ValueError(
            "Forward/backward response missing a finite scalar loss "
            f"(expected one of {_LOSS_KEYS} in response or metrics)"
        )

    loss = _validate_finite_float(loss_val, "loss")
    metrics.setdefault("loss", loss)
    return loss, metrics


def extract_checkpoint_uri(response: Any) -> str | None:
    """Extract a checkpoint/path URI from ``save_state`` or ``save_weights_for_sampler`` output."""
    if response is None:
        return None
    if isinstance(response, str):
        return response
    if isinstance(response, Mapping):
        for key in ("uri", "path", "checkpoint_uri", "sampler_uri", "checkpoint_id"):
            val = response.get(key)
            if isinstance(val, str) and val:
                return val
        return None
    for attr in ("uri", "path", "checkpoint_uri", "sampler_uri", "checkpoint_id"):
        val = getattr(response, attr, None)
        if isinstance(val, str) and val:
            return val
    return None
