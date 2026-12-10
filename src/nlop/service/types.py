"""Pure-stdlib types, schemas, and exception hierarchy for ``nlop.service``."""

from __future__ import annotations

import base64
import binascii
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from nlop.telemetry import normalize_json_value

TensorDType = Literal["int64", "float32", "uint8", "uint16"]
LogprobsMode = Literal["raw", "processed"]
VALID_TENSOR_DTYPES: tuple[str, ...] = ("int64", "float32", "uint8", "uint16")
VALID_R3_MODES: tuple[str, ...] = ("off", "replay")
VALID_CHECKPOINT_KINDS: tuple[str, ...] = ("state", "sampler_weights")
VALID_STOP_REASONS: tuple[str, ...] = ("length", "stop", "eos")
VALID_LOGPROBS_MODES: tuple[str, ...] = ("raw", "processed")

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_BLOB_REF_RE = re.compile(r"^blob://sha256:[0-9a-f]{64}$")


class ServiceError(RuntimeError):
    """Base exception for all ``nlop.service`` protocol, client, and server failures."""

    default_status_code: int = 500
    default_error_code: str = "service_error"

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_code: str | None = None,
        details: Mapping[str, Any] | None = None,
        retryable: bool = False,
    ) -> None:
        self.status_code: int = (
            self.default_status_code if status_code is None else int(status_code)
        )
        self.error_code: str = (
            self.default_error_code if error_code is None else str(error_code)
        )
        self.details: dict[str, Any] = dict(details or {})
        self.retryable: bool = bool(retryable)
        super().__init__(str(message))


class ServiceAuthError(ServiceError):
    """Missing or invalid Bearer authentication credentials (HTTP 401/403)."""

    default_status_code = 401
    default_error_code = "auth_error"


class ServiceValidationError(ServiceError, ValueError):
    """Malformed or schema-invalid service request or type payload (HTTP 400/411/413/422)."""

    default_status_code = 400
    default_error_code = "validation_error"


class LeaseFencedError(ServiceError):
    """Stale, mismatched, or revoked lease/fencing token rejected fail-closed (HTTP 409)."""

    default_status_code = 409
    default_error_code = "lease_fenced"


class IdempotencyConflictError(ServiceError):
    """Idempotency key reused with a different canonical request payload (HTTP 409)."""

    default_status_code = 409
    default_error_code = "idempotency_conflict"


class SequenceOrderError(ServiceError):
    """Per-model mutating call received out of strict monotonic ``seq`` order (HTTP 409)."""

    default_status_code = 409
    default_error_code = "sequence_out_of_order"


class SessionEpochChangedError(ServiceError):
    """Mutating call carried an obsolete ``session_epoch`` after checkpoint restore (HTTP 409)."""

    default_status_code = 409
    default_error_code = "session_epoch_changed"

    def __init__(
        self,
        message: str,
        *,
        restored_step: int | None = None,
        current_epoch: int | None = None,
        status_code: int | None = 409,
        error_code: str | None = "session_epoch_changed",
        details: Mapping[str, Any] | None = None,
    ) -> None:
        merged = dict(details or {})
        if restored_step is not None:
            merged["restored_step"] = int(restored_step)
        if current_epoch is not None:
            merged["current_epoch"] = int(current_epoch)
        self.restored_step: int | None = (
            int(restored_step) if restored_step is not None else None
        )
        self.current_epoch: int | None = (
            int(current_epoch) if current_epoch is not None else None
        )
        super().__init__(
            message,
            status_code=status_code,
            error_code=error_code,
            details=merged,
            retryable=False,
        )


class AmbiguousCommitError(ServiceError):
    """A mutation committed on the server at ``seq``, but its result could not be delivered.

    Attributes:
        committed: ``True`` when the server is known to have committed a mutation at ``seq``.
        current_op_sent: ``True`` when the *current* operation itself was sent and committed
            (e.g., exact-retry after cache eviction or permanent/corrupt spilled-blob loss).
            ``False`` when an *earlier* timed-out operation committed ``seq`` and the current
            operation was NOT applied (aborted pre-send during move-on resync, rejected with
            HTTP 409 because an earlier op won ``seq``, or unresolved under ``shared_seq``);
            callers may safely re-issue the current operation at ``expected_seq``.
        current_op_applied: Read-only alias for :attr:`current_op_sent`.
        seq: Sequence number where the ambiguous commit occurred (when known).
        expected_seq: Server's next expected sequence number after reconciliation (when known).
    """

    default_status_code = 409
    default_error_code = "ambiguous_commit"

    def __init__(
        self,
        message: str,
        *,
        committed: bool = True,
        current_op_sent: bool = True,
        seq: int | None = None,
        expected_seq: int | None = None,
        status_code: int | None = 409,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        merged = dict(details or {})
        merged["committed"] = bool(committed)
        merged["current_op_sent"] = bool(current_op_sent)
        if seq is not None:
            merged["seq"] = int(seq)
        if expected_seq is not None:
            merged["expected_seq"] = int(expected_seq)
        self.committed: bool = bool(committed)
        self.current_op_sent: bool = bool(current_op_sent)
        self.seq: int | None = int(seq) if seq is not None else None
        self.expected_seq: int | None = (
            int(expected_seq) if expected_seq is not None else None
        )
        super().__init__(
            message,
            status_code=status_code,
            error_code=self.default_error_code,
            details=merged,
            retryable=False,
        )

    @property
    def current_op_applied(self) -> bool:
        """Read-only alias for :attr:`current_op_sent`."""
        return self.current_op_sent


CommittedResultLostError = AmbiguousCommitError


class CheckpointIntegrityError(ServiceError):
    """Checkpoint directory failed path-safety, layout, or SHA-256 verification."""

    default_status_code = 422
    default_error_code = "checkpoint_integrity_error"


class ServiceUnavailableError(ServiceError):
    """Server is draining, unreachable, or transiently unavailable (HTTP 503)."""

    default_status_code = 503
    default_error_code = "service_unavailable"

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = 503,
        error_code: str | None = "service_unavailable",
        details: Mapping[str, Any] | None = None,
        retryable: bool = True,
    ) -> None:
        super().__init__(
            message,
            status_code=status_code,
            error_code=error_code,
            details=details,
            retryable=retryable,
        )


def _require_int(
    value: Any,
    label: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ServiceValidationError(f"{label} must be an integer, got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ServiceValidationError(f"{label} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ServiceValidationError(f"{label} must be <= {max_value}, got {value}")
    return value


def _require_finite_float(
    value: Any,
    label: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strict_min: bool = False,
    strict_max: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ServiceValidationError(f"{label} must be a finite number, got {type(value).__name__}")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ServiceValidationError(f"{label} must be finite, got {value!r}")
    if min_value is not None:
        if strict_min and not (numeric > min_value):
            raise ServiceValidationError(f"{label} must be > {min_value}, got {numeric}")
        if not strict_min and numeric < min_value:
            raise ServiceValidationError(f"{label} must be >= {min_value}, got {numeric}")
    if max_value is not None:
        if strict_max and not (numeric < max_value):
            raise ServiceValidationError(f"{label} must be < {max_value}, got {numeric}")
        if not strict_max and numeric > max_value:
            raise ServiceValidationError(f"{label} must be <= {max_value}, got {numeric}")
    return numeric


def _require_nonempty_str(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ServiceValidationError(f"{label} must be a non-empty string")
    return value


def _require_sequence_field(
    raw: Mapping[str, Any],
    key: str,
    label: str,
    *,
    default: tuple[Any, ...] = (),
) -> tuple[Any, ...]:
    if key not in raw:
        return default
    val = raw[key]
    if val is None or isinstance(val, (str, bytes, bytearray)) or not isinstance(val, Sequence):
        raise ServiceValidationError(
            f"{label}.{key} must be a list/sequence, got {type(val).__name__}"
        )
    return tuple(val)


def _validate_metrics_map(raw: Mapping[str, Any], label: str = "metrics") -> dict[str, float]:
    if not isinstance(raw, Mapping):
        raise ServiceValidationError(f"{label} must be a mapping")
    cleaned: dict[str, float] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key:
            raise ServiceValidationError(f"{label} keys must be non-empty strings")
        cleaned[key] = _require_finite_float(value, f"{label}[{key!r}]")
    return cleaned


@dataclass(frozen=True)
class EncodedTextChunk:
    """Contiguous sequence of non-negative token IDs inside a :class:`ModelInput`."""

    tokens: tuple[int, ...]

    def __post_init__(self) -> None:
        if isinstance(self.tokens, (str, bytes, bytearray)) or not isinstance(
            self.tokens, Sequence
        ):
            raise ServiceValidationError("EncodedTextChunk.tokens must be a sequence of integers")
        cleaned = tuple(
            _require_int(tok, f"EncodedTextChunk.tokens[{idx}]", min_value=0)
            for idx, tok in enumerate(self.tokens)
        )
        object.__setattr__(self, "tokens", cleaned)

    @property
    def length(self) -> int:
        return len(self.tokens)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "encoded_text", "tokens": list(self.tokens)}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> EncodedTextChunk:
        if not isinstance(raw, Mapping):
            raise ServiceValidationError("EncodedTextChunk payload must be an object")
        chunk_type = raw.get("type", "encoded_text")
        if chunk_type != "encoded_text":
            raise ServiceValidationError(
                f"Expected EncodedTextChunk type 'encoded_text', got {chunk_type!r}"
            )
        if "tokens" not in raw:
            raise ServiceValidationError("EncodedTextChunk requires 'tokens'")
        return cls(tokens=raw["tokens"])


@dataclass(frozen=True)
class ImageChunk:
    """Binary image chunk (inline bytes or ``blob://sha256:...`` reference) in a model input."""

    data: bytes = b""
    media_type: str = "image/png"
    expected_tokens: int = 1
    blob_ref: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.data, (bytearray, memoryview)):
            object.__setattr__(self, "data", bytes(self.data))
        elif not isinstance(self.data, bytes):
            raise ServiceValidationError("ImageChunk.data must be bytes")
        _require_nonempty_str(self.media_type, "ImageChunk.media_type")
        _require_int(self.expected_tokens, "ImageChunk.expected_tokens", min_value=0)
        if self.blob_ref is not None:
            if not isinstance(self.blob_ref, str) or not _BLOB_REF_RE.fullmatch(self.blob_ref):
                raise ServiceValidationError(
                    f"ImageChunk.blob_ref must match 'blob://sha256:<64-hex>', got {self.blob_ref!r}"
                )
        if not self.data and self.blob_ref is None:
            raise ServiceValidationError("ImageChunk requires non-empty data or blob_ref")

    @property
    def length(self) -> int:
        return self.expected_tokens

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "type": "image",
            "media_type": self.media_type,
            "expected_tokens": self.expected_tokens,
        }
        if self.data:
            payload["data_b64"] = base64.b64encode(self.data).decode("ascii")
        if self.blob_ref is not None:
            payload["blob_ref"] = self.blob_ref
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ImageChunk:
        if not isinstance(raw, Mapping):
            raise ServiceValidationError("ImageChunk payload must be an object")
        if raw.get("type") != "image":
            raise ServiceValidationError(f"Expected ImageChunk type 'image', got {raw.get('type')!r}")
        raw_b64 = raw.get("data_b64")
        decoded = b""
        if raw_b64 is not None:
            if not isinstance(raw_b64, str):
                raise ServiceValidationError("ImageChunk.data_b64 must be a base64 string")
            try:
                decoded = base64.b64decode(raw_b64, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise ServiceValidationError(f"Invalid ImageChunk.data_b64: {exc}") from exc
        return cls(
            data=decoded,
            media_type=raw.get("media_type", "image/png"),
            expected_tokens=raw.get("expected_tokens", 1),
            blob_ref=raw.get("blob_ref"),
        )


@dataclass(frozen=True)
class ModelInput:
    """Ordered sequence of text token chunks and/or image chunks fed to a model."""

    chunks: tuple[EncodedTextChunk | ImageChunk, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.chunks, (str, bytes, bytearray)) or not isinstance(
            self.chunks, Sequence
        ):
            raise ServiceValidationError("ModelInput.chunks must be a sequence of chunks")
        validated: list[EncodedTextChunk | ImageChunk] = []
        for idx, chunk in enumerate(self.chunks):
            if not isinstance(chunk, (EncodedTextChunk, ImageChunk)):
                raise ServiceValidationError(
                    f"ModelInput.chunks[{idx}] must be EncodedTextChunk or ImageChunk, "
                    f"got {type(chunk).__name__}"
                )
            validated.append(chunk)
        object.__setattr__(self, "chunks", tuple(validated))

    @classmethod
    def from_ints(cls, tokens: Sequence[int]) -> ModelInput:
        if isinstance(tokens, (str, bytes, bytearray)) or not isinstance(tokens, Sequence):
            raise ServiceValidationError("ModelInput.from_ints requires a sequence of integers")
        if len(tokens) == 0:
            return cls(chunks=())
        return cls(chunks=(EncodedTextChunk(tuple(tokens)),))

    def to_ints(self) -> tuple[int, ...]:
        tokens: list[int] = []
        for chunk in self.chunks:
            if not isinstance(chunk, EncodedTextChunk):
                raise ServiceValidationError(
                    "Cannot convert multimodal ModelInput containing ImageChunk to pure ints"
                )
            tokens.extend(chunk.tokens)
        return tuple(tokens)

    @property
    def length(self) -> int:
        return sum(chunk.length for chunk in self.chunks)

    def append(self, chunk: EncodedTextChunk | ImageChunk) -> ModelInput:
        return ModelInput(chunks=(*self.chunks, chunk))

    def append_int(self, token: int) -> ModelInput:
        tok = _require_int(token, "token", min_value=0)
        if self.chunks and isinstance(self.chunks[-1], EncodedTextChunk):
            merged = EncodedTextChunk((*self.chunks[-1].tokens, tok))
            return ModelInput(chunks=(*self.chunks[:-1], merged))
        return ModelInput(chunks=(*self.chunks, EncodedTextChunk((tok,))))

    def to_dict(self) -> dict[str, Any]:
        return {"chunks": [chunk.to_dict() for chunk in self.chunks]}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | ModelInput) -> ModelInput:
        if isinstance(raw, ModelInput):
            return raw
        if not isinstance(raw, Mapping):
            raise ServiceValidationError("ModelInput payload must be an object")
        raw_chunks = raw.get("chunks")
        if isinstance(raw_chunks, (str, bytes, bytearray)) or not isinstance(raw_chunks, Sequence):
            raise ServiceValidationError("ModelInput.chunks must be a list")
        parsed: list[EncodedTextChunk | ImageChunk] = []
        for idx, item in enumerate(raw_chunks):
            if not isinstance(item, Mapping):
                raise ServiceValidationError(f"ModelInput.chunks[{idx}] must be an object")
            ctype = item.get("type", "encoded_text")
            if ctype == "encoded_text":
                parsed.append(EncodedTextChunk.from_dict(item))
            elif ctype == "image":
                parsed.append(ImageChunk.from_dict(item))
            else:
                raise ServiceValidationError(f"Unsupported ModelInput chunk type: {ctype!r}")
        return cls(chunks=tuple(parsed))


@dataclass(frozen=True)
class TensorData:
    """Typed flat numeric tensor payload (strictly finite for float32, range-checked for uint)."""

    data: tuple[float | int, ...]
    dtype: TensorDType = "float32"
    shape: tuple[int, ...] | None = None
    blob_ref: str | None = None

    def __post_init__(self) -> None:
        if self.dtype not in VALID_TENSOR_DTYPES:
            raise ServiceValidationError(
                f"Unsupported TensorData.dtype {self.dtype!r}; valid: {VALID_TENSOR_DTYPES}"
            )
        if self.blob_ref is not None:
            if not isinstance(self.blob_ref, str) or not _BLOB_REF_RE.fullmatch(self.blob_ref):
                raise ServiceValidationError(
                    f"TensorData.blob_ref must match 'blob://sha256:<64-hex>', got {self.blob_ref!r}"
                )
        if isinstance(self.data, (str, bytes, bytearray)) or not isinstance(self.data, Sequence):
            raise ServiceValidationError("TensorData.data must be a sequence")

        cleaned: list[int | float] = []
        if self.dtype == "int64":
            for idx, v in enumerate(self.data):
                cleaned.append(_require_int(v, f"TensorData.data[{idx}]"))
        elif self.dtype == "uint8":
            for idx, v in enumerate(self.data):
                cleaned.append(_require_int(v, f"TensorData.data[{idx}]", min_value=0, max_value=255))
        elif self.dtype == "uint16":
            for idx, v in enumerate(self.data):
                cleaned.append(
                    _require_int(v, f"TensorData.data[{idx}]", min_value=0, max_value=65535)
                )
        else:  # float32
            for idx, v in enumerate(self.data):
                cleaned.append(_require_finite_float(v, f"TensorData.data[{idx}]"))
        data_tuple = tuple(cleaned)
        object.__setattr__(self, "data", data_tuple)

        if self.shape is None:
            resolved_shape: tuple[int, ...] = (len(data_tuple),)
        else:
            if isinstance(self.shape, (str, bytes, bytearray)) or not isinstance(
                self.shape, Sequence
            ):
                raise ServiceValidationError("TensorData.shape must be a sequence of non-negative ints")
            resolved_shape = tuple(
                _require_int(dim, f"TensorData.shape[{idx}]", min_value=0)
                for idx, dim in enumerate(self.shape)
            )
            if self.blob_ref is None:
                expected_numel = math.prod(resolved_shape) if resolved_shape else 1
                if len(data_tuple) != expected_numel:
                    raise ServiceValidationError(
                        f"TensorData.data length ({len(data_tuple)}) does not match "
                        f"shape {resolved_shape} (expected {expected_numel})"
                    )
        object.__setattr__(self, "shape", resolved_shape)

    @classmethod
    def from_ints(
        cls,
        values: Sequence[int],
        *,
        dtype: Literal["int64", "uint8", "uint16"] = "int64",
        shape: Sequence[int] | None = None,
    ) -> TensorData:
        return cls(data=tuple(values), dtype=dtype, shape=tuple(shape) if shape is not None else None)

    @classmethod
    def from_floats(
        cls,
        values: Sequence[float | int],
        *,
        shape: Sequence[int] | None = None,
    ) -> TensorData:
        return cls(
            data=tuple(values),
            dtype="float32",
            shape=tuple(shape) if shape is not None else None,
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "data": list(self.data),
            "dtype": self.dtype,
            "shape": list(self.shape or ()),
        }
        if self.blob_ref is not None:
            payload["blob_ref"] = self.blob_ref
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | TensorData) -> TensorData:
        if isinstance(raw, TensorData):
            return raw
        if not isinstance(raw, Mapping):
            raise ServiceValidationError("TensorData payload must be an object")
        if "dtype" not in raw:
            raise ServiceValidationError("TensorData requires 'dtype'")
        return cls(
            data=raw.get("data", ()),
            dtype=raw["dtype"],
            shape=raw.get("shape"),
            blob_ref=raw.get("blob_ref"),
        )


@dataclass(frozen=True)
class Datum:
    """Single training/evaluation example pairing ``model_input`` with typed loss inputs."""

    model_input: ModelInput
    loss_fn_inputs: dict[str, TensorData]

    def __post_init__(self) -> None:
        if not isinstance(self.model_input, ModelInput):
            raise ServiceValidationError(
                f"Datum.model_input must be ModelInput, got {type(self.model_input).__name__}"
            )
        if not isinstance(self.loss_fn_inputs, Mapping):
            raise ServiceValidationError("Datum.loss_fn_inputs must be a mapping")
        cleaned: dict[str, TensorData] = {}
        for key, value in self.loss_fn_inputs.items():
            if not isinstance(key, str) or not key.strip():
                raise ServiceValidationError("Datum.loss_fn_inputs keys must be non-empty strings")
            if not isinstance(value, TensorData):
                raise ServiceValidationError(
                    f"Datum.loss_fn_inputs[{key!r}] must be TensorData, got {type(value).__name__}"
                )
            cleaned[key] = value
        object.__setattr__(self, "loss_fn_inputs", cleaned)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_input": self.model_input.to_dict(),
            "loss_fn_inputs": {k: v.to_dict() for k, v in self.loss_fn_inputs.items()},
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | Datum) -> Datum:
        if isinstance(raw, Datum):
            return raw
        if not isinstance(raw, Mapping):
            raise ServiceValidationError("Datum payload must be an object")
        if "model_input" not in raw or "loss_fn_inputs" not in raw:
            raise ServiceValidationError("Datum requires 'model_input' and 'loss_fn_inputs'")
        raw_inputs = raw["loss_fn_inputs"]
        if not isinstance(raw_inputs, Mapping):
            raise ServiceValidationError("Datum.loss_fn_inputs must be an object")
        return cls(
            model_input=ModelInput.from_dict(raw["model_input"]),
            loss_fn_inputs={str(k): TensorData.from_dict(v) for k, v in raw_inputs.items()},
        )


@dataclass(frozen=True)
class LoraConfig:
    """LoRA adapter configuration with fail-closed R3 zero-dropout invariant."""

    rank: int = 16
    alpha: float | None = None
    dropout: float = 0.0
    target_modules: tuple[str, ...] = ()
    seed: int | None = None
    train_mlp: bool = True
    train_attn: bool = True
    train_unembed: bool = False
    r3_mode: Literal["off", "replay"] = "off"

    def __post_init__(self) -> None:
        rank = _require_int(self.rank, "LoraConfig.rank", min_value=1)
        alpha = (
            float(2 * rank)
            if self.alpha is None
            else _require_finite_float(self.alpha, "LoraConfig.alpha", min_value=0.0, strict_min=True)
        )
        dropout = _require_finite_float(
            self.dropout, "LoraConfig.dropout", min_value=0.0, max_value=1.0, strict_max=True
        )
        if self.r3_mode not in VALID_R3_MODES:
            raise ServiceValidationError(
                f"LoraConfig.r3_mode must be one of {VALID_R3_MODES}, got {self.r3_mode!r}"
            )
        if self.r3_mode == "replay" and dropout != 0.0:
            raise ServiceValidationError(
                "LoraConfig.dropout must be 0.0 when r3_mode == 'replay'"
            )
        if isinstance(self.target_modules, (str, bytes, bytearray)) or not isinstance(
            self.target_modules, Sequence
        ):
            raise ServiceValidationError("LoraConfig.target_modules must be a sequence of strings")
        cleaned_targets = tuple(
            _require_nonempty_str(t, f"LoraConfig.target_modules[{i}]")
            for i, t in enumerate(self.target_modules)
        )
        if self.seed is not None:
            _require_int(self.seed, "LoraConfig.seed")
        for flag_name in ("train_mlp", "train_attn", "train_unembed"):
            if not isinstance(getattr(self, flag_name), bool):
                raise ServiceValidationError(f"LoraConfig.{flag_name} must be a boolean")
        object.__setattr__(self, "alpha", alpha)
        object.__setattr__(self, "dropout", dropout)
        object.__setattr__(self, "target_modules", cleaned_targets)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "rank": self.rank,
            "alpha": self.alpha,
            "dropout": self.dropout,
            "target_modules": list(self.target_modules),
            "train_mlp": self.train_mlp,
            "train_attn": self.train_attn,
            "train_unembed": self.train_unembed,
            "r3_mode": self.r3_mode,
        }
        if self.seed is not None:
            payload["seed"] = self.seed
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | LoraConfig) -> LoraConfig:
        if isinstance(raw, LoraConfig):
            return raw
        if not isinstance(raw, Mapping):
            raise ServiceValidationError("LoraConfig payload must be an object")
        return cls(
            rank=raw.get("rank", 16),
            alpha=raw.get("alpha"),
            dropout=raw.get("dropout", 0.0),
            target_modules=_require_sequence_field(raw, "target_modules", "LoraConfig"),
            seed=raw.get("seed"),
            train_mlp=raw.get("train_mlp", True),
            train_attn=raw.get("train_attn", True),
            train_unembed=raw.get("train_unembed", False),
            r3_mode=raw.get("r3_mode", "off"),
        )


@dataclass(frozen=True)
class AdamParams:
    """Client-controlled AdamW step hyperparameters."""

    learning_rate: float = 1e-4
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.0
    grad_clip_norm: float | None = 1.0

    def __post_init__(self) -> None:
        lr = _require_finite_float(self.learning_rate, "AdamParams.learning_rate", min_value=0.0)
        b1 = _require_finite_float(
            self.beta1, "AdamParams.beta1", min_value=0.0, max_value=1.0, strict_max=True
        )
        b2 = _require_finite_float(
            self.beta2, "AdamParams.beta2", min_value=0.0, max_value=1.0, strict_max=True
        )
        eps = _require_finite_float(self.eps, "AdamParams.eps", min_value=0.0, strict_min=True)
        wd = _require_finite_float(self.weight_decay, "AdamParams.weight_decay", min_value=0.0)
        clip = (
            None
            if self.grad_clip_norm is None
            else _require_finite_float(
                self.grad_clip_norm, "AdamParams.grad_clip_norm", min_value=0.0
            )
        )
        object.__setattr__(self, "learning_rate", lr)
        object.__setattr__(self, "beta1", b1)
        object.__setattr__(self, "beta2", b2)
        object.__setattr__(self, "eps", eps)
        object.__setattr__(self, "weight_decay", wd)
        object.__setattr__(self, "grad_clip_norm", clip)

    def to_dict(self) -> dict[str, Any]:
        return {
            "learning_rate": self.learning_rate,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "eps": self.eps,
            "weight_decay": self.weight_decay,
            "grad_clip_norm": self.grad_clip_norm,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | AdamParams) -> AdamParams:
        if isinstance(raw, AdamParams):
            return raw
        if not isinstance(raw, Mapping):
            raise ServiceValidationError("AdamParams payload must be an object")
        return cls(
            learning_rate=raw.get("learning_rate", 1e-4),
            beta1=raw.get("beta1", 0.9),
            beta2=raw.get("beta2", 0.95),
            eps=raw.get("eps", 1e-8),
            weight_decay=raw.get("weight_decay", 0.0),
            grad_clip_norm=raw.get("grad_clip_norm", 1.0),
        )


@dataclass(frozen=True)
class SamplingParams:
    """Sampling decoding configuration for :class:`SamplingClient`."""

    max_tokens: int = 512
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    stop: tuple[str, ...] = ()
    stop_token_ids: tuple[int, ...] = ()
    seed: int | None = None
    logprobs: bool = True
    logprobs_mode: LogprobsMode = "raw"
    return_routed_experts: bool = False

    def __post_init__(self) -> None:
        _require_int(self.max_tokens, "SamplingParams.max_tokens", min_value=1)
        temp = _require_finite_float(self.temperature, "SamplingParams.temperature", min_value=0.0)
        top_p = _require_finite_float(
            self.top_p, "SamplingParams.top_p", min_value=0.0, max_value=1.0, strict_min=True
        )
        top_k = _require_int(self.top_k, "SamplingParams.top_k")
        if top_k != -1 and top_k < 1:
            raise ServiceValidationError(f"SamplingParams.top_k must be -1 or >= 1, got {top_k}")
        if isinstance(self.stop, (str, bytes, bytearray)) or not isinstance(self.stop, Sequence):
            raise ServiceValidationError("SamplingParams.stop must be a sequence of strings")
        cleaned_stop = tuple(
            _require_nonempty_str(s, f"SamplingParams.stop[{i}]")
            for i, s in enumerate(self.stop)
        )
        if isinstance(self.stop_token_ids, (str, bytes, bytearray)) or not isinstance(
            self.stop_token_ids, Sequence
        ):
            raise ServiceValidationError("SamplingParams.stop_token_ids must be a sequence of ints")
        cleaned_stop_ids = tuple(
            _require_int(tid, f"SamplingParams.stop_token_ids[{i}]", min_value=0)
            for i, tid in enumerate(self.stop_token_ids)
        )
        if self.seed is not None:
            _require_int(self.seed, "SamplingParams.seed")
        if not isinstance(self.logprobs, bool):
            raise ServiceValidationError("SamplingParams.logprobs must be a boolean")
        if self.logprobs_mode not in VALID_LOGPROBS_MODES:
            raise ServiceValidationError(
                f"SamplingParams.logprobs_mode must be one of {VALID_LOGPROBS_MODES}, "
                f"got {self.logprobs_mode!r}"
            )
        if not isinstance(self.return_routed_experts, bool):
            raise ServiceValidationError("SamplingParams.return_routed_experts must be a boolean")
        object.__setattr__(self, "temperature", temp)
        object.__setattr__(self, "top_p", top_p)
        object.__setattr__(self, "stop", cleaned_stop)
        object.__setattr__(self, "stop_token_ids", cleaned_stop_ids)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "stop": list(self.stop),
            "stop_token_ids": list(self.stop_token_ids),
            "logprobs": self.logprobs,
            "logprobs_mode": self.logprobs_mode,
            "return_routed_experts": self.return_routed_experts,
        }
        if self.seed is not None:
            payload["seed"] = self.seed
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | SamplingParams) -> SamplingParams:
        if isinstance(raw, SamplingParams):
            return raw
        if not isinstance(raw, Mapping):
            raise ServiceValidationError("SamplingParams payload must be an object")
        return cls(
            max_tokens=raw.get("max_tokens", 512),
            temperature=raw.get("temperature", 1.0),
            top_p=raw.get("top_p", 1.0),
            top_k=raw.get("top_k", -1),
            stop=_require_sequence_field(raw, "stop", "SamplingParams"),
            stop_token_ids=_require_sequence_field(raw, "stop_token_ids", "SamplingParams"),
            seed=raw.get("seed"),
            logprobs=raw.get("logprobs", True),
            logprobs_mode=raw.get("logprobs_mode", "raw"),
            return_routed_experts=raw.get("return_routed_experts", False),
        )


@dataclass(frozen=True)
class ForwardBackwardOutput:
    """Outputs and finite scalar metrics returned by ``forward`` / ``forward_backward``."""

    loss_fn_outputs: tuple[dict[str, TensorData], ...]
    metrics: dict[str, float]
    step: int = 0
    weight_version: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.loss_fn_outputs, (str, bytes, bytearray)) or not isinstance(
            self.loss_fn_outputs, Sequence
        ):
            raise ServiceValidationError("ForwardBackwardOutput.loss_fn_outputs must be a sequence")
        cleaned_outputs: list[dict[str, TensorData]] = []
        for idx, entry in enumerate(self.loss_fn_outputs):
            if not isinstance(entry, Mapping):
                raise ServiceValidationError(f"loss_fn_outputs[{idx}] must be a mapping")
            cleaned_entry: dict[str, TensorData] = {}
            for k, v in entry.items():
                if not isinstance(k, str) or not k:
                    raise ServiceValidationError(f"loss_fn_outputs[{idx}] key must be non-empty str")
                if not isinstance(v, TensorData):
                    raise ServiceValidationError(
                        f"loss_fn_outputs[{idx}][{k!r}] must be TensorData"
                    )
                cleaned_entry[k] = v
            cleaned_outputs.append(cleaned_entry)
        object.__setattr__(self, "loss_fn_outputs", tuple(cleaned_outputs))
        object.__setattr__(self, "metrics", _validate_metrics_map(self.metrics))
        _require_int(self.step, "ForwardBackwardOutput.step", min_value=0)
        _require_int(self.weight_version, "ForwardBackwardOutput.weight_version", min_value=0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "loss_fn_outputs": [
                {k: v.to_dict() for k, v in row.items()} for row in self.loss_fn_outputs
            ],
            "metrics": dict(self.metrics),
            "step": self.step,
            "weight_version": self.weight_version,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ForwardBackwardOutput:
        if not isinstance(raw, Mapping):
            raise ServiceValidationError("ForwardBackwardOutput payload must be an object")
        raw_outs = raw.get("loss_fn_outputs", ())
        if isinstance(raw_outs, (str, bytes, bytearray)) or not isinstance(raw_outs, Sequence):
            raise ServiceValidationError("ForwardBackwardOutput.loss_fn_outputs must be a list")
        parsed_outs = tuple(
            {str(k): TensorData.from_dict(v) for k, v in dict(row).items()}
            for row in raw_outs
        )
        return cls(
            loss_fn_outputs=parsed_outs,
            metrics=raw.get("metrics", {}),
            step=raw.get("step", 0),
            weight_version=raw.get("weight_version", 0),
        )


@dataclass(frozen=True)
class OptimStepResponse:
    """Result of an ``optim_step`` call."""

    metrics: dict[str, float]
    step: int
    weight_version: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "metrics", _validate_metrics_map(self.metrics))
        _require_int(self.step, "OptimStepResponse.step", min_value=0)
        _require_int(self.weight_version, "OptimStepResponse.weight_version", min_value=0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metrics": dict(self.metrics),
            "step": self.step,
            "weight_version": self.weight_version,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> OptimStepResponse:
        if not isinstance(raw, Mapping):
            raise ServiceValidationError("OptimStepResponse payload must be an object")
        return cls(
            metrics=raw.get("metrics", {}),
            step=raw["step"],
            weight_version=raw["weight_version"],
        )


@dataclass(frozen=True)
class SampledSequence:
    """Single generated completion sequence with exact token logprobs and optional MoE routing."""

    tokens: tuple[int, ...]
    logprobs: tuple[float, ...] | None = None
    stop_reason: str = "length"
    text: str | None = None
    routed_experts: TensorData | None = None
    routed_experts_blob_ref: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.tokens, (str, bytes, bytearray)) or not isinstance(
            self.tokens, Sequence
        ):
            raise ServiceValidationError("SampledSequence.tokens must be a sequence of ints")
        cleaned_tokens = tuple(
            _require_int(tok, f"SampledSequence.tokens[{i}]", min_value=0)
            for i, tok in enumerate(self.tokens)
        )
        object.__setattr__(self, "tokens", cleaned_tokens)
        if self.logprobs is not None:
            if isinstance(self.logprobs, (str, bytes, bytearray)) or not isinstance(
                self.logprobs, Sequence
            ):
                raise ServiceValidationError("SampledSequence.logprobs must be a sequence of floats")
            cleaned_lp = tuple(
                _require_finite_float(lp, f"SampledSequence.logprobs[{i}]")
                for i, lp in enumerate(self.logprobs)
            )
            if len(cleaned_lp) != len(cleaned_tokens):
                raise ServiceValidationError(
                    f"SampledSequence.logprobs length ({len(cleaned_lp)}) != "
                    f"tokens length ({len(cleaned_tokens)})"
                )
            object.__setattr__(self, "logprobs", cleaned_lp)
        _require_nonempty_str(self.stop_reason, "SampledSequence.stop_reason")
        if self.text is not None and not isinstance(self.text, str):
            raise ServiceValidationError("SampledSequence.text must be a string when provided")
        if self.routed_experts is not None and not isinstance(self.routed_experts, TensorData):
            raise ServiceValidationError("SampledSequence.routed_experts must be TensorData")
        if self.routed_experts_blob_ref is not None:
            if not isinstance(self.routed_experts_blob_ref, str) or not _BLOB_REF_RE.fullmatch(
                self.routed_experts_blob_ref
            ):
                raise ServiceValidationError(
                    "SampledSequence.routed_experts_blob_ref must match 'blob://sha256:<64-hex>'"
                )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "tokens": list(self.tokens),
            "stop_reason": self.stop_reason,
        }
        if self.logprobs is not None:
            payload["logprobs"] = list(self.logprobs)
        if self.text is not None:
            payload["text"] = self.text
        if self.routed_experts is not None:
            payload["routed_experts"] = self.routed_experts.to_dict()
        if self.routed_experts_blob_ref is not None:
            payload["routed_experts_blob_ref"] = self.routed_experts_blob_ref
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> SampledSequence:
        if not isinstance(raw, Mapping):
            raise ServiceValidationError("SampledSequence payload must be an object")
        raw_re = raw.get("routed_experts")
        return cls(
            tokens=raw["tokens"],
            logprobs=raw.get("logprobs"),
            stop_reason=raw.get("stop_reason", "length"),
            text=raw.get("text"),
            routed_experts=TensorData.from_dict(raw_re) if raw_re is not None else None,
            routed_experts_blob_ref=raw.get("routed_experts_blob_ref"),
        )


@dataclass(frozen=True)
class SampleResponse:
    """Batch of sampled completions returned by ``SamplingClient.sample``."""

    sequences: tuple[SampledSequence, ...]
    prompt_logprobs: tuple[float | None, ...] | None = None
    sampler_id: str | None = None
    weight_version: int | None = None
    metrics: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.sequences, (str, bytes, bytearray)) or not isinstance(
            self.sequences, Sequence
        ):
            raise ServiceValidationError("SampleResponse.sequences must be a sequence")
        cleaned = []
        for idx, seq in enumerate(self.sequences):
            if not isinstance(seq, SampledSequence):
                raise ServiceValidationError(
                    f"SampleResponse.sequences[{idx}] must be SampledSequence"
                )
            cleaned.append(seq)
        object.__setattr__(self, "sequences", tuple(cleaned))
        if self.prompt_logprobs is not None:
            if isinstance(self.prompt_logprobs, (str, bytes, bytearray)) or not isinstance(
                self.prompt_logprobs, Sequence
            ):
                raise ServiceValidationError("SampleResponse.prompt_logprobs must be a sequence")
            cleaned_plp = tuple(
                None
                if v is None
                else _require_finite_float(v, f"SampleResponse.prompt_logprobs[{i}]")
                for i, v in enumerate(self.prompt_logprobs)
            )
            object.__setattr__(self, "prompt_logprobs", cleaned_plp)
        if self.weight_version is not None:
            _require_int(self.weight_version, "SampleResponse.weight_version", min_value=0)
        object.__setattr__(self, "metrics", _validate_metrics_map(self.metrics))

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "sequences": [seq.to_dict() for seq in self.sequences],
            "metrics": dict(self.metrics),
        }
        if self.prompt_logprobs is not None:
            payload["prompt_logprobs"] = list(self.prompt_logprobs)
        if self.sampler_id is not None:
            payload["sampler_id"] = self.sampler_id
        if self.weight_version is not None:
            payload["weight_version"] = self.weight_version
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> SampleResponse:
        if not isinstance(raw, Mapping):
            raise ServiceValidationError("SampleResponse payload must be an object")
        raw_seqs = raw.get("sequences")
        if isinstance(raw_seqs, (str, bytes, bytearray)) or not isinstance(raw_seqs, Sequence):
            raise ServiceValidationError("SampleResponse.sequences must be a list")
        return cls(
            sequences=tuple(SampledSequence.from_dict(s) for s in raw_seqs),
            prompt_logprobs=raw.get("prompt_logprobs"),
            sampler_id=raw.get("sampler_id"),
            weight_version=raw.get("weight_version"),
            metrics=raw.get("metrics", {}),
        )


@dataclass(frozen=True)
class CheckpointInfo:
    """Verified metadata for a persisted ``state`` or ``sampler_weights`` checkpoint."""

    checkpoint_id: str
    uri: str
    kind: Literal["state", "sampler_weights"]
    model_id: str
    base_model: str
    name: str
    step: int
    weight_version: int
    manifest_sha256: str
    created_at: float
    path: str | None = None
    files: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_nonempty_str(self.checkpoint_id, "CheckpointInfo.checkpoint_id")
        _require_nonempty_str(self.uri, "CheckpointInfo.uri")
        if self.kind not in VALID_CHECKPOINT_KINDS:
            raise ServiceValidationError(
                f"CheckpointInfo.kind must be one of {VALID_CHECKPOINT_KINDS}, got {self.kind!r}"
            )
        _require_nonempty_str(self.model_id, "CheckpointInfo.model_id")
        _require_nonempty_str(self.base_model, "CheckpointInfo.base_model")
        _require_nonempty_str(self.name, "CheckpointInfo.name")
        _require_int(self.step, "CheckpointInfo.step", min_value=0)
        _require_int(self.weight_version, "CheckpointInfo.weight_version", min_value=0)
        if not isinstance(self.manifest_sha256, str) or not _SHA256_HEX_RE.fullmatch(
            self.manifest_sha256
        ):
            raise ServiceValidationError("CheckpointInfo.manifest_sha256 must be 64-hex SHA-256")
        created = _require_finite_float(self.created_at, "CheckpointInfo.created_at", min_value=0.0)
        object.__setattr__(self, "created_at", created)
        if not isinstance(self.files, Mapping):
            raise ServiceValidationError("CheckpointInfo.files must be a mapping")
        cleaned_files: dict[str, str] = {}
        for rel, digest in self.files.items():
            if not isinstance(rel, str) or not rel:
                raise ServiceValidationError("CheckpointInfo.files keys must be non-empty strings")
            if not isinstance(digest, str) or not _SHA256_HEX_RE.fullmatch(digest):
                raise ServiceValidationError(
                    f"CheckpointInfo.files[{rel!r}] must be a 64-hex SHA-256 digest"
                )
            cleaned_files[rel] = digest
        object.__setattr__(self, "files", cleaned_files)
        object.__setattr__(
            self,
            "metadata",
            normalize_json_value(dict(self.metadata)) if self.metadata else {},
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "checkpoint_id": self.checkpoint_id,
            "uri": self.uri,
            "kind": self.kind,
            "model_id": self.model_id,
            "base_model": self.base_model,
            "name": self.name,
            "step": self.step,
            "weight_version": self.weight_version,
            "manifest_sha256": self.manifest_sha256,
            "created_at": self.created_at,
            "files": dict(self.files),
            "metadata": dict(self.metadata),
        }
        if self.path is not None:
            payload["path"] = self.path
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> CheckpointInfo:
        if not isinstance(raw, Mapping):
            raise ServiceValidationError("CheckpointInfo payload must be an object")
        return cls(
            checkpoint_id=raw["checkpoint_id"],
            uri=raw["uri"],
            kind=raw["kind"],
            model_id=raw["model_id"],
            base_model=raw["base_model"],
            name=raw["name"],
            step=raw["step"],
            weight_version=raw["weight_version"],
            manifest_sha256=raw["manifest_sha256"],
            created_at=raw["created_at"],
            path=raw.get("path"),
            files=raw.get("files", {}),
            metadata=raw.get("metadata", {}),
        )


@dataclass(frozen=True)
class ServerCapabilities:
    """Capabilities advertised by ``GET /v1/capabilities``."""

    protocol_version: str = "nlop-service-v1"
    engine_name: str = "reference"
    supported_models: tuple[str, ...] = ()
    supported_loss_fns: tuple[str, ...] = (
        "cross_entropy",
        "importance_sampling",
        "ppo",
        "dr_grpo",
        "cispo",
        "dpo",
    )
    supported_logprobs_modes: tuple[str, ...] = ("raw", "processed")
    supports_r3_replay: bool = True
    supports_multimodal: bool = False
    supports_uds: bool = True
    supports_blob_refs: bool = True
    max_batch_size: int = 64
    max_sequence_length: int = 4096
    max_request_bytes: int = 16 * 1024 * 1024
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_nonempty_str(self.protocol_version, "ServerCapabilities.protocol_version")
        _require_nonempty_str(self.engine_name, "ServerCapabilities.engine_name")
        object.__setattr__(self, "supported_models", tuple(str(m) for m in self.supported_models))
        object.__setattr__(
            self, "supported_loss_fns", tuple(str(fn) for fn in self.supported_loss_fns)
        )
        object.__setattr__(
            self,
            "supported_logprobs_modes",
            tuple(str(m) for m in self.supported_logprobs_modes),
        )
        _require_int(self.max_batch_size, "ServerCapabilities.max_batch_size", min_value=1)
        _require_int(self.max_sequence_length, "ServerCapabilities.max_sequence_length", min_value=1)
        _require_int(self.max_request_bytes, "ServerCapabilities.max_request_bytes", min_value=1)
        object.__setattr__(
            self, "extra", normalize_json_value(dict(self.extra)) if self.extra else {}
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol_version": self.protocol_version,
            "engine_name": self.engine_name,
            "supported_models": list(self.supported_models),
            "supported_loss_fns": list(self.supported_loss_fns),
            "supported_logprobs_modes": list(self.supported_logprobs_modes),
            "supports_r3_replay": self.supports_r3_replay,
            "supports_multimodal": self.supports_multimodal,
            "supports_uds": self.supports_uds,
            "supports_blob_refs": self.supports_blob_refs,
            "max_batch_size": self.max_batch_size,
            "max_sequence_length": self.max_sequence_length,
            "max_request_bytes": self.max_request_bytes,
            "extra": dict(self.extra),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ServerCapabilities:
        if not isinstance(raw, Mapping):
            raise ServiceValidationError("ServerCapabilities payload must be an object")
        return cls(
            protocol_version=raw.get("protocol_version", "nlop-service-v1"),
            engine_name=raw.get("engine_name", "reference"),
            supported_models=_require_sequence_field(
                raw, "supported_models", "ServerCapabilities"
            ),
            supported_loss_fns=_require_sequence_field(
                raw,
                "supported_loss_fns",
                "ServerCapabilities",
                default=(
                    "cross_entropy",
                    "importance_sampling",
                    "ppo",
                    "dr_grpo",
                    "cispo",
                    "dpo",
                ),
            ),
            supported_logprobs_modes=_require_sequence_field(
                raw,
                "supported_logprobs_modes",
                "ServerCapabilities",
                default=("raw", "processed"),
            ),
            supports_r3_replay=bool(raw.get("supports_r3_replay", True)),
            supports_multimodal=bool(raw.get("supports_multimodal", False)),
            supports_uds=bool(raw.get("supports_uds", True)),
            supports_blob_refs=bool(raw.get("supports_blob_refs", True)),
            max_batch_size=raw.get("max_batch_size", 64),
            max_sequence_length=raw.get("max_sequence_length", 4096),
            max_request_bytes=raw.get("max_request_bytes", 16 * 1024 * 1024),
            extra=raw.get("extra", {}),
        )


@dataclass(frozen=True)
class LeaseContext:
    """Lease identity and monotonic fencing token sent on every mutating call."""

    lease_id: str
    fencing_token: int

    def __post_init__(self) -> None:
        _require_nonempty_str(self.lease_id, "LeaseContext.lease_id")
        _require_int(self.fencing_token, "LeaseContext.fencing_token", min_value=0)

    def to_headers(self) -> dict[str, str]:
        return {
            "X-Nlop-Lease-Id": self.lease_id,
            "X-Nlop-Fencing-Token": str(self.fencing_token),
        }

    def to_dict(self) -> dict[str, Any]:
        return {"lease_id": self.lease_id, "fencing_token": self.fencing_token}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | LeaseContext) -> LeaseContext:
        if isinstance(raw, LeaseContext):
            return raw
        if not isinstance(raw, Mapping):
            raise ServiceValidationError("LeaseContext payload must be an object")
        return cls(lease_id=raw["lease_id"], fencing_token=raw["fencing_token"])


@dataclass(frozen=True)
class ModelMetadata:
    """Metadata describing an active training model instance on the service."""

    model_id: str
    base_model: str
    lora_config: LoraConfig
    model_family: str = "auto"
    r3_mode: str = "off"
    step: int = 0
    weight_version: int = 0
    session_epoch: int = 1
    next_seq: int = 1
    restored_step: int | None = None
    vocab_size: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_nonempty_str(self.model_id, "ModelMetadata.model_id")
        _require_nonempty_str(self.base_model, "ModelMetadata.base_model")
        if not isinstance(self.lora_config, LoraConfig):
            raise ServiceValidationError("ModelMetadata.lora_config must be LoraConfig")
        _require_nonempty_str(self.model_family, "ModelMetadata.model_family")
        if self.r3_mode not in VALID_R3_MODES:
            raise ServiceValidationError(f"ModelMetadata.r3_mode must be in {VALID_R3_MODES}")
        _require_int(self.step, "ModelMetadata.step", min_value=0)
        _require_int(self.weight_version, "ModelMetadata.weight_version", min_value=0)
        _require_int(self.session_epoch, "ModelMetadata.session_epoch", min_value=1)
        _require_int(self.next_seq, "ModelMetadata.next_seq", min_value=1)
        if self.restored_step is not None:
            _require_int(self.restored_step, "ModelMetadata.restored_step", min_value=0)
        if self.vocab_size is not None:
            _require_int(self.vocab_size, "ModelMetadata.vocab_size", min_value=1)
        object.__setattr__(
            self, "extra", normalize_json_value(dict(self.extra)) if self.extra else {}
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model_id": self.model_id,
            "base_model": self.base_model,
            "lora_config": self.lora_config.to_dict(),
            "model_family": self.model_family,
            "r3_mode": self.r3_mode,
            "step": self.step,
            "weight_version": self.weight_version,
            "session_epoch": self.session_epoch,
            "next_seq": self.next_seq,
            "extra": dict(self.extra),
        }
        if self.restored_step is not None:
            payload["restored_step"] = self.restored_step
        if self.vocab_size is not None:
            payload["vocab_size"] = self.vocab_size
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ModelMetadata:
        if not isinstance(raw, Mapping):
            raise ServiceValidationError("ModelMetadata payload must be an object")
        return cls(
            model_id=raw["model_id"],
            base_model=raw["base_model"],
            lora_config=LoraConfig.from_dict(raw["lora_config"]),
            model_family=raw.get("model_family", "auto"),
            r3_mode=raw.get("r3_mode", "off"),
            step=raw.get("step", 0),
            weight_version=raw.get("weight_version", 0),
            session_epoch=raw.get("session_epoch", 1),
            next_seq=raw.get("next_seq", 1),
            restored_step=raw.get("restored_step"),
            vocab_size=raw.get("vocab_size"),
            extra=raw.get("extra", {}),
        )


@dataclass(frozen=True)
class SamplerMetadata:
    """Metadata describing an active sampling instance on the service."""

    sampler_id: str
    base_model: str
    model_id: str | None = None
    checkpoint_uri: str | None = None
    weight_version: int = 0
    manifest_sha256: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_nonempty_str(self.sampler_id, "SamplerMetadata.sampler_id")
        _require_nonempty_str(self.base_model, "SamplerMetadata.base_model")
        _require_int(self.weight_version, "SamplerMetadata.weight_version", min_value=0)
        if self.manifest_sha256 is not None and (
            not isinstance(self.manifest_sha256, str)
            or not _SHA256_HEX_RE.fullmatch(self.manifest_sha256)
        ):
            raise ServiceValidationError("SamplerMetadata.manifest_sha256 must be 64-hex SHA-256")
        object.__setattr__(
            self, "extra", normalize_json_value(dict(self.extra)) if self.extra else {}
        )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "sampler_id": self.sampler_id,
            "base_model": self.base_model,
            "weight_version": self.weight_version,
            "extra": dict(self.extra),
        }
        if self.model_id is not None:
            payload["model_id"] = self.model_id
        if self.checkpoint_uri is not None:
            payload["checkpoint_uri"] = self.checkpoint_uri
        if self.manifest_sha256 is not None:
            payload["manifest_sha256"] = self.manifest_sha256
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> SamplerMetadata:
        if not isinstance(raw, Mapping):
            raise ServiceValidationError("SamplerMetadata payload must be an object")
        return cls(
            sampler_id=raw["sampler_id"],
            base_model=raw["base_model"],
            model_id=raw.get("model_id"),
            checkpoint_uri=raw.get("checkpoint_uri"),
            weight_version=raw.get("weight_version", 0),
            manifest_sha256=raw.get("manifest_sha256"),
            extra=raw.get("extra", {}),
        )
