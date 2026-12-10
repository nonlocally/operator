"""Strict wire protocol (``nlop-service-v1``), canonical JSON, redaction, and blob refs."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import ipaddress
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NoReturn

from nlop.service.types import (
    VALID_R3_MODES,
    AdamParams,
    CheckpointIntegrityError,
    Datum,
    IdempotencyConflictError,
    LeaseFencedError,
    LoraConfig,
    ModelInput,
    SamplingParams,
    SequenceOrderError,
    ServiceAuthError,
    ServiceError,
    ServiceUnavailableError,
    ServiceValidationError,
    SessionEpochChangedError,
)
from nlop.telemetry import normalize_json_value

SERVICE_PROTOCOL_VERSION = "nlop-service-v1"

HEADER_LEASE_ID = "X-Nlop-Lease-Id"
HEADER_FENCING_TOKEN = "X-Nlop-Fencing-Token"
HEADER_IDEMPOTENCY_KEY = "X-Nlop-Idempotency-Key"
HEADER_SEQ = "X-Nlop-Seq"
HEADER_SESSION_EPOCH = "X-Nlop-Session-Epoch"
HEADER_PROTOCOL_VERSION = "X-Nlop-Protocol-Version"
HEADER_EMERGENCY_CHECKPOINT = "X-Nlop-Emergency-Checkpoint"
HEADER_ADMIN_TOKEN = "X-Nlop-Admin-Token"

# Propagator session-bridge wire header aliases (accepted case-insensitively).
HEADER_NLPROP_SESSION_ID = "X-NLProp-Session-Id"
HEADER_NLPROP_LEASE_ID = "X-NLProp-Lease-Id"
HEADER_NLPROP_FENCING_TOKEN = "X-NLProp-Fencing-Token"
HEADER_NLPROP_REQUEST_ID = "X-NLProp-Request-Id"

DEFAULT_MAX_REQUEST_BYTES = 16 * 1024 * 1024
DEFAULT_MAX_INLINE_RESPONSE_BYTES = 1_048_576
MIN_NON_LOOPBACK_TOKEN_LEN = 16
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
VALID_LOSS_FNS: tuple[str, ...] = (
    "cross_entropy",
    "importance_sampling",
    "ppo",
    "dr_grpo",
    "cispo",
    "dpo",
)
BLOB_URI_PREFIX = "blob://sha256:"

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_BLOB_URI_RE = re.compile(r"^blob://sha256:([0-9a-f]{64})$")

# Secret-redaction patterns (never leak auth tokens or API keys into errors or logs).
_REDACT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"(?i)(Authorization\s*:\s*Bearer\s+)([^\s,;\"'<>]+)"),
        r"\1[REDACTED]",
    ),
    (
        re.compile(r"(?i)(X-Serverless-Authorization\s*:\s*(?:Bearer\s+)?)([^\s,;\"'<>]+)"),
        r"\1[REDACTED]",
    ),
    (
        re.compile(r"(?i)\b(Bearer\s+)([A-Za-z0-9._~+/=-]{4,})"),
        r"\1[REDACTED]",
    ),
    (
        re.compile(r"\bnlprop_[A-Za-z0-9._-]+"),
        "nlprop_[REDACTED]",
    ),
    (
        re.compile(r"(?i)(X-Nlop-Admin-Token\s*:\s*)([^\s,;\"'<>]+)"),
        r"\1[REDACTED]",
    ),
    (
        re.compile(
            r'(?i)(["\']?(?:auth_token|admin_token|api_key|authorization|access_token)["\']?\s*[:=]\s*)'
            r'(["\'])([^"\']*)\2'
        ),
        r"\1\2[REDACTED]\2",
    ),
    (
        re.compile(
            r"(?i)(\b(?:auth_token|admin_token|api_key|access_token)\s*=\s*)([^\s,;\"'}\]]+)"
        ),
        r"\1[REDACTED]",
    ),
)


def is_sha256_hex(value: Any) -> bool:
    """Return ``True`` when ``value`` is a lowercase 64-character SHA-256 hex digest."""
    return isinstance(value, str) and bool(_SHA256_HEX_RE.fullmatch(value))


def is_safe_id(value: Any) -> bool:
    """Return ``True`` when ``value`` is a safe single-segment identifier."""
    if not isinstance(value, str) or not value or value.startswith(".") or ".." in value:
        return False
    return bool(_SAFE_ID_RE.fullmatch(value))


def is_loopback_host(host: str | None) -> bool:
    """Return ``True`` when ``host`` is ``localhost`` or a canonical loopback IP."""
    if not isinstance(host, str) or not host.strip():
        return False
    cleaned = host.strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    if cleaned.lower() == "localhost" or cleaned in LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def redact_secrets(text: str, *, extra_secrets: Sequence[str] = ()) -> str:
    """Scrub Bearer tokens, ``nlprop_*`` tokens, ``auth_token``/``api_key``, and explicit secrets."""
    result = str(text)
    for secret in extra_secrets:
        if isinstance(secret, str) and secret:
            result = result.replace(secret, "[REDACTED]")
    for pattern, repl in _REDACT_PATTERNS:
        result = pattern.sub(repl, result)
    return result


def _reject_nonfinite(constant: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {constant}")


def parse_strict_json(raw: bytes | bytearray | str) -> Any:
    """Decode strict UTF-8 JSON while rejecting ``NaN``, ``Infinity``, and ``-Infinity``."""
    try:
        text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw
        if not isinstance(text, str):
            raise TypeError(f"Expected bytes or str, got {type(raw).__name__}")
        return json.loads(text, parse_constant=_reject_nonfinite)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError, RecursionError) as exc:
        raise ServiceValidationError(f"Invalid strict JSON payload: {exc}") from exc


def canonical_json(value: Any) -> str:
    """Render deterministic finite UTF-8 JSON with ``allow_nan=False``."""
    try:
        return json.dumps(
            normalize_json_value(value),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (ValueError, TypeError, RecursionError) as exc:
        raise ServiceValidationError(f"Payload is not finite JSON: {exc}") from exc


def dump_strict_json(value: Any, *, indent: int | None = None) -> bytes:
    """Serialize ``value`` as strict finite UTF-8 JSON bytes ending with a newline."""
    try:
        rendered = json.dumps(
            normalize_json_value(value),
            sort_keys=True,
            indent=indent,
            allow_nan=False,
        )
        return (rendered + "\n").encode("utf-8")
    except (ValueError, TypeError, RecursionError) as exc:
        raise ServiceValidationError(f"Payload is not finite JSON: {exc}") from exc


def bytes_sha256(data: bytes | bytearray | memoryview) -> str:
    """Return lowercase 64-hex SHA-256 digest for ``data``."""
    return hashlib.sha256(bytes(data)).hexdigest()


def canonical_digest(value: Any) -> str:
    """Return lowercase 64-hex SHA-256 digest of ``canonical_json(value)``."""
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def is_blob_ref_uri(value: Any) -> bool:
    """Return ``True`` when ``value`` matches ``blob://sha256:<64-hex>``."""
    return isinstance(value, str) and bool(_BLOB_URI_RE.fullmatch(value))


@dataclass(frozen=True)
class BlobRef:
    """Content-addressed payload-spill reference (``blob://sha256:<64-hex>``)."""

    sha256: str
    size_bytes: int | None = None
    content_type: str = "application/octet-stream"

    def __post_init__(self) -> None:
        if not is_sha256_hex(self.sha256):
            raise ServiceValidationError(
                f"BlobRef.sha256 must be 64 lowercase hex chars, got {self.sha256!r}"
            )
        if self.size_bytes is not None:
            if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int) or (
                self.size_bytes < 0
            ):
                raise ServiceValidationError("BlobRef.size_bytes must be a non-negative integer")
        if not isinstance(self.content_type, str) or not self.content_type.strip():
            raise ServiceValidationError("BlobRef.content_type must be a non-empty string")

    @property
    def uri(self) -> str:
        return f"{BLOB_URI_PREFIX}{self.sha256}"

    @classmethod
    def from_bytes(
        cls,
        data: bytes | bytearray | memoryview,
        *,
        content_type: str = "application/octet-stream",
    ) -> BlobRef:
        raw = bytes(data)
        return cls(sha256=bytes_sha256(raw), size_bytes=len(raw), content_type=content_type)

    @classmethod
    def parse(
        cls,
        uri: str,
        *,
        size_bytes: int | None = None,
        content_type: str = "application/octet-stream",
    ) -> BlobRef:
        if not isinstance(uri, str):
            raise ServiceValidationError(f"BlobRef URI must be a string, got {type(uri).__name__}")
        match = _BLOB_URI_RE.fullmatch(uri)
        if not match:
            raise ServiceValidationError(
                f"Invalid blob URI {uri!r}; expected 'blob://sha256:<64-hex>'"
            )
        return cls(sha256=match.group(1), size_bytes=size_bytes, content_type=content_type)

    def to_envelope(self) -> dict[str, Any]:
        env: dict[str, Any] = {
            "$blob_ref": self.uri,
            "sha256": self.sha256,
            "content_type": self.content_type,
        }
        if self.size_bytes is not None:
            env["size_bytes"] = self.size_bytes
        return env


def encode_blob_envelope(ref: BlobRef) -> dict[str, Any]:
    """Encode ``ref`` into the canonical ``$blob_ref`` payload-spill envelope."""
    return ref.to_envelope()


def decode_blob_envelope(obj: Mapping[str, Any]) -> BlobRef | None:
    """Decode a ``$blob_ref`` envelope mapping into :class:`BlobRef`, or return ``None``."""
    if not isinstance(obj, Mapping) or "$blob_ref" not in obj:
        return None
    ref = BlobRef.parse(
        obj["$blob_ref"],
        size_bytes=obj.get("size_bytes"),
        content_type=obj.get("content_type", "application/octet-stream"),
    )
    declared_sha = obj.get("sha256")
    if declared_sha is not None and not hmac.compare_digest(str(declared_sha), ref.sha256):
        raise ServiceValidationError(
            f"Blob envelope sha256 mismatch: {declared_sha!r} != {ref.sha256!r}"
        )
    return ref


def verify_blob_bytes(ref: BlobRef, data: bytes) -> None:
    """Verify ``data`` matches ``ref.sha256`` (and ``ref.size_bytes`` when set)."""
    if ref.size_bytes is not None and len(data) != ref.size_bytes:
        raise CheckpointIntegrityError(f"Blob size mismatch for {ref.uri}")
    actual = bytes_sha256(data)
    if not hmac.compare_digest(actual, ref.sha256):
        raise CheckpointIntegrityError(f"Blob SHA-256 mismatch for {ref.uri}")


def spill_payload_if_needed(
    payload: Mapping[str, Any],
    *,
    threshold_bytes: int,
    store_fn: Callable[[bytes], BlobRef],
) -> dict[str, Any]:
    """Spill ``payload`` into a content-addressed JSON blob envelope when exceeding threshold."""
    if isinstance(threshold_bytes, bool) or not isinstance(threshold_bytes, int) or (
        threshold_bytes <= 0
    ):
        raise ServiceValidationError("threshold_bytes must be a positive integer")
    raw = dump_strict_json(payload)
    if len(raw) <= threshold_bytes:
        return dict(payload)
    ref = store_fn(raw)
    verify_blob_bytes(ref, raw)
    return encode_blob_envelope(
        BlobRef(sha256=ref.sha256, size_bytes=len(raw), content_type="application/json")
    )


def resolve_blob_envelopes(
    value: Any,
    *,
    fetch_fn: Callable[[BlobRef], bytes],
    max_depth: int = 32,
) -> Any:
    """Recursively resolve any ``$blob_ref`` envelopes with mandatory SHA-256 verification."""
    if max_depth < 0:
        raise ServiceValidationError("Blob envelope resolution exceeded max nesting depth")
    if isinstance(value, Mapping):
        ref = decode_blob_envelope(value)
        if ref is not None:
            raw = fetch_fn(ref)
            verify_blob_bytes(ref, raw)
            if ref.content_type == "application/json":
                decoded = parse_strict_json(raw)
                return resolve_blob_envelopes(decoded, fetch_fn=fetch_fn, max_depth=max_depth - 1)
            return base64.b64encode(raw).decode("ascii")
        return {
            k: resolve_blob_envelopes(v, fetch_fn=fetch_fn, max_depth=max_depth - 1)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [
            resolve_blob_envelopes(item, fetch_fn=fetch_fn, max_depth=max_depth - 1)
            for item in value
        ]
    return value


def _require_object(payload: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(payload, Mapping):
        raise ServiceValidationError(f"{label} must be a JSON object")
    return payload


def _validate_finite_mapping(raw: Any, label: str) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ServiceValidationError(f"{label} must be a JSON object")
    normalized = normalize_json_value(dict(raw))
    canonical_json(normalized)
    return normalized


def validate_create_model_request(payload: Any) -> dict[str, Any]:
    obj = _require_object(payload, "create_model request")
    base_model = obj.get("base_model")
    if not isinstance(base_model, str) or not base_model.strip():
        raise ServiceValidationError("create_model requires non-empty 'base_model'")
    model_id = obj.get("model_id")
    if model_id is not None and not is_safe_id(model_id):
        raise ServiceValidationError(f"Unsafe model_id: {model_id!r}")
    r3_mode = obj.get("r3_mode", "off")
    if r3_mode not in VALID_R3_MODES:
        raise ServiceValidationError(f"r3_mode must be in {VALID_R3_MODES}, got {r3_mode!r}")
    raw_lora = obj.get("lora_config", {})
    if isinstance(raw_lora, LoraConfig):
        lora_dict = raw_lora.to_dict()
    elif isinstance(raw_lora, Mapping):
        lora_dict = dict(raw_lora)
    else:
        raise ServiceValidationError("lora_config must be an object")
    # Ensure model-level r3_mode propagates into LoraConfig's zero-dropout check.
    if r3_mode == "replay":
        if "r3_mode" in lora_dict and lora_dict["r3_mode"] != "replay":
            raise ServiceValidationError("Conflicting r3_mode between request and lora_config")
        lora_dict["r3_mode"] = "replay"
    lora_cfg = LoraConfig.from_dict(lora_dict)
    effective_r3 = "replay" if (r3_mode == "replay" or lora_cfg.r3_mode == "replay") else "off"
    if effective_r3 == "replay" and lora_cfg.dropout != 0.0:
        raise ServiceValidationError("dropout must be 0.0 when r3_mode == 'replay'")
    model_family = obj.get("model_family", "auto")
    if not isinstance(model_family, str) or not model_family.strip():
        raise ServiceValidationError("model_family must be a non-empty string")
    seed = obj.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ServiceValidationError("seed must be an integer when provided")
    init_checkpoint_uri = obj.get("init_checkpoint_uri")
    if init_checkpoint_uri is not None and (
        not isinstance(init_checkpoint_uri, str) or not init_checkpoint_uri.strip()
    ):
        raise ServiceValidationError("init_checkpoint_uri must be a non-empty string when provided")
    load_optimizer = obj.get("load_optimizer", True)
    if not isinstance(load_optimizer, bool):
        raise ServiceValidationError("load_optimizer must be a boolean")
    return {
        "model_id": model_id,
        "base_model": base_model.strip(),
        "lora_config": lora_cfg,
        "model_family": model_family.strip(),
        "r3_mode": effective_r3,
        "seed": seed,
        "init_checkpoint_uri": init_checkpoint_uri,
        "load_optimizer": load_optimizer,
    }


def validate_forward_request(payload: Any) -> dict[str, Any]:
    obj = _require_object(payload, "forward request")
    raw_datums = obj.get("datums", obj.get("data"))
    if (
        isinstance(raw_datums, (str, bytes, bytearray))
        or not isinstance(raw_datums, Sequence)
        or len(raw_datums) == 0
    ):
        raise ServiceValidationError("forward/forward_backward requires non-empty 'datums' list")
    datums = [Datum.from_dict(item) for item in raw_datums]
    loss_fn = obj.get("loss_fn", "cross_entropy")
    if not isinstance(loss_fn, str) or loss_fn not in VALID_LOSS_FNS:
        raise ServiceValidationError(
            f"Unsupported loss_fn {loss_fn!r}; valid: {VALID_LOSS_FNS}"
        )
    loss_fn_config = _validate_finite_mapping(obj.get("loss_fn_config"), "loss_fn_config")
    return {
        "datums": datums,
        "loss_fn": loss_fn,
        "loss_fn_config": loss_fn_config,
    }


def validate_optim_step_request(payload: Any) -> dict[str, Any]:
    obj = _require_object(payload, "optim_step request")
    raw_params = obj.get("adam_params", obj)
    adam_params = AdamParams.from_dict(raw_params)
    return {"adam_params": adam_params}


def validate_save_state_request(payload: Any) -> dict[str, Any]:
    obj = _require_object(payload, "save_state request")
    name = obj.get("name")
    if not is_safe_id(name):
        raise ServiceValidationError(f"save_state requires safe 'name', got {name!r}")
    metadata = _validate_finite_mapping(obj.get("metadata"), "metadata")
    emergency = obj.get("emergency", False)
    if not isinstance(emergency, bool):
        raise ServiceValidationError("emergency must be a boolean")
    return {"name": name, "metadata": metadata, "emergency": emergency}


def validate_load_state_request(payload: Any) -> dict[str, Any]:
    obj = _require_object(payload, "load_state request")
    uri = obj.get("checkpoint_uri") or obj.get("uri") or obj.get("checkpoint_id") or obj.get("path")
    if not isinstance(uri, str) or not uri.strip():
        raise ServiceValidationError("load_state requires 'checkpoint_uri' or 'checkpoint_id'")
    load_optimizer = obj.get("load_optimizer", True)
    if not isinstance(load_optimizer, bool):
        raise ServiceValidationError("load_optimizer must be a boolean")
    expected_manifest_sha256 = obj.get("expected_manifest_sha256")
    if expected_manifest_sha256 is not None and not is_sha256_hex(expected_manifest_sha256):
        raise ServiceValidationError("expected_manifest_sha256 must be 64-hex SHA-256")
    return {
        "checkpoint_ref": uri.strip(),
        "load_optimizer": load_optimizer,
        "expected_manifest_sha256": expected_manifest_sha256,
    }


def validate_save_weights_request(payload: Any) -> dict[str, Any]:
    obj = _require_object(payload, "save_weights_for_sampler request")
    name = obj.get("name")
    if not is_safe_id(name):
        raise ServiceValidationError(f"save_weights_for_sampler requires safe 'name', got {name!r}")
    metadata = _validate_finite_mapping(obj.get("metadata"), "metadata")
    return {"name": name, "metadata": metadata}


def validate_create_sampler_request(payload: Any) -> dict[str, Any]:
    obj = _require_object(payload, "create_sampler request")
    sampler_id = obj.get("sampler_id")
    if sampler_id is not None and not is_safe_id(sampler_id):
        raise ServiceValidationError(f"Unsafe sampler_id: {sampler_id!r}")
    base_model = obj.get("base_model")
    checkpoint_ref = (
        obj.get("checkpoint_uri") or obj.get("model_path") or obj.get("checkpoint_id")
    )
    model_id = obj.get("model_id")
    if model_id is not None and not is_safe_id(model_id):
        raise ServiceValidationError(f"Unsafe model_id: {model_id!r}")
    if base_model is not None and (not isinstance(base_model, str) or not base_model.strip()):
        raise ServiceValidationError("base_model must be a non-empty string when provided")
    if checkpoint_ref is not None and (
        not isinstance(checkpoint_ref, str) or not checkpoint_ref.strip()
    ):
        raise ServiceValidationError("checkpoint_uri must be a non-empty string when provided")
    if base_model is None and checkpoint_ref is None and model_id is None:
        raise ServiceValidationError(
            "create_sampler requires at least one of 'base_model', 'checkpoint_uri', or 'model_id'"
        )
    expected_manifest_sha256 = obj.get("expected_manifest_sha256")
    if expected_manifest_sha256 is not None and not is_sha256_hex(expected_manifest_sha256):
        raise ServiceValidationError("expected_manifest_sha256 must be 64-hex SHA-256")
    return {
        "sampler_id": sampler_id,
        "base_model": base_model.strip() if isinstance(base_model, str) else None,
        "checkpoint_ref": checkpoint_ref.strip() if isinstance(checkpoint_ref, str) else None,
        "model_id": model_id,
        "expected_manifest_sha256": expected_manifest_sha256,
    }


def validate_sample_request(payload: Any) -> dict[str, Any]:
    obj = _require_object(payload, "sample request")
    if "prompt" not in obj:
        raise ServiceValidationError("sample requires 'prompt'")
    prompt = ModelInput.from_dict(obj["prompt"])
    num_samples = obj.get("num_samples", 1)
    if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples < 1:
        raise ServiceValidationError("num_samples must be a positive integer")
    raw_sp = obj.get("sampling_params")
    sampling_params = SamplingParams.from_dict(raw_sp) if raw_sp is not None else SamplingParams()
    include_prompt_logprobs = obj.get("include_prompt_logprobs", False)
    if not isinstance(include_prompt_logprobs, bool):
        raise ServiceValidationError("include_prompt_logprobs must be a boolean")
    return {
        "prompt": prompt,
        "num_samples": num_samples,
        "sampling_params": sampling_params,
        "include_prompt_logprobs": include_prompt_logprobs,
    }


def validate_compute_logprobs_request(payload: Any) -> dict[str, Any]:
    obj = _require_object(payload, "compute_logprobs request")
    if "prompt" not in obj:
        raise ServiceValidationError("compute_logprobs requires 'prompt'")
    prompt = ModelInput.from_dict(obj["prompt"])
    return {"prompt": prompt}


def validate_lease_fence_request(payload: Any) -> dict[str, Any]:
    obj = _require_object(payload, "lease fence request")
    revoke = obj.get("revoke", False)
    if not isinstance(revoke, bool):
        raise ServiceValidationError("revoke must be a boolean")
    lease_id = obj.get("lease_id")
    if lease_id is not None and (not isinstance(lease_id, str) or not lease_id.strip()):
        raise ServiceValidationError("lease_id must be a non-empty string when provided")
    fencing_token = obj.get("fencing_token")
    if fencing_token is not None and (
        isinstance(fencing_token, bool) or not isinstance(fencing_token, int) or fencing_token < 0
    ):
        raise ServiceValidationError("fencing_token must be a non-negative integer when provided")
    reason = obj.get("reason")
    if reason is not None and not isinstance(reason, str):
        raise ServiceValidationError("reason must be a string when provided")
    if not revoke and lease_id is None and fencing_token is None:
        raise ServiceValidationError(
            "lease fence request must specify 'revoke=True', 'lease_id', or 'fencing_token'"
        )
    return {
        "revoke": revoke,
        "lease_id": lease_id.strip() if isinstance(lease_id, str) else None,
        "fencing_token": fencing_token,
        "reason": reason,
    }


def decode_base64_bytes(raw_b64: str, label: str = "data_b64") -> bytes:
    """Strictly decode base64 string into bytes."""
    if not isinstance(raw_b64, str):
        raise ServiceValidationError(f"{label} must be a base64 string")
    try:
        return base64.b64decode(raw_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ServiceValidationError(f"Invalid base64 in {label}: {exc}") from exc


def parse_optional_nonneg_int(value: Any, label: str) -> int | None:
    """Parse an optional non-negative int from either header string or JSON integer."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ServiceValidationError(f"{label} must be a non-negative integer, got bool")
    if isinstance(value, int):
        if value < 0:
            raise ServiceValidationError(f"{label} must be >= 0, got {value}")
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or not stripped.isdigit():
            raise ServiceValidationError(f"{label} must be a non-negative integer, got {value!r}")
        return int(stripped)
    raise ServiceValidationError(f"{label} must be a non-negative integer, got {type(value).__name__}")


def error_to_http_payload(
    exc: BaseException,
    *,
    extra_secrets: Sequence[str] = (),
) -> tuple[int, dict[str, Any]]:
    """Convert any exception to a strict JSON HTTP error status and redacted body."""
    message = redact_secrets(str(exc), extra_secrets=extra_secrets)
    if isinstance(exc, SessionEpochChangedError):
        body: dict[str, Any] = {
            "ok": False,
            "error": exc.error_code,
            "message": message,
            "retryable": False,
        }
        if exc.restored_step is not None:
            body["restored_step"] = exc.restored_step
        if exc.current_epoch is not None:
            body["current_epoch"] = exc.current_epoch
        if exc.details:
            body["details"] = normalize_json_value(exc.details)
        return exc.status_code, body
    if isinstance(exc, ServiceError):
        body = {
            "ok": False,
            "error": exc.error_code,
            "message": message,
            "retryable": exc.retryable,
        }
        if exc.details:
            body["details"] = normalize_json_value(exc.details)
        return exc.status_code, body
    if isinstance(exc, KeyError):
        return 404, {
            "ok": False,
            "error": "not_found",
            "message": message,
            "retryable": False,
        }
    return 500, {
        "ok": False,
        "error": "internal_error",
        "message": f"{type(exc).__name__}: {message}",
        "retryable": False,
    }


def raise_for_error_response(
    status: int,
    payload: Mapping[str, Any] | None,
    raw: bytes = b"",
    *,
    extra_secrets: Sequence[str] = (),
) -> NoReturn:
    """Reconstruct the exact typed :class:`ServiceError` from an HTTP error response."""
    err_code = str(payload.get("error", "")) if isinstance(payload, Mapping) else ""
    raw_msg = (
        str(payload.get("message"))
        if isinstance(payload, Mapping) and payload.get("message") is not None
        else raw.decode("utf-8", errors="replace")[:300]
    )
    msg = redact_secrets(raw_msg or f"HTTP {status}", extra_secrets=extra_secrets)
    details = (
        dict(payload.get("details"))
        if isinstance(payload, Mapping) and isinstance(payload.get("details"), Mapping)
        else {}
    )

    if status in (401, 403) or err_code == "auth_error":
        raise ServiceAuthError(msg, status_code=status, details=details)
    if err_code == "lease_fenced":
        raise LeaseFencedError(msg, status_code=status, details=details)
    if err_code == "idempotency_conflict":
        raise IdempotencyConflictError(msg, status_code=status, details=details)
    if err_code in ("sequence_out_of_order", "relay_sequence_gap"):
        raise SequenceOrderError(msg, status_code=status, error_code=err_code, details=details)
    if err_code == "session_epoch_changed":
        restored_step = (
            payload.get("restored_step")
            if isinstance(payload, Mapping)
            else details.get("restored_step")
        )
        current_epoch = (
            payload.get("current_epoch")
            if isinstance(payload, Mapping)
            else details.get("current_epoch")
        )
        raise SessionEpochChangedError(
            msg,
            restored_step=restored_step if isinstance(restored_step, int) else None,
            current_epoch=current_epoch if isinstance(current_epoch, int) else None,
            status_code=status,
            details=details,
        )
    if err_code == "checkpoint_integrity_error":
        raise CheckpointIntegrityError(msg, status_code=status, details=details)
    if status == 503 or err_code == "service_unavailable":
        raise ServiceUnavailableError(msg, status_code=status, details=details)
    if status in (400, 411, 413, 422) or err_code == "validation_error":
        raise ServiceValidationError(msg, status_code=status, details=details)
    if status == 409:
        raise LeaseFencedError(msg, status_code=status, details=details)
    raise ServiceError(
        msg,
        status_code=status,
        error_code=err_code or "service_error",
        details=details,
    )


def validate_finite_number(value: Any, label: str) -> float:
    """Validate that ``value`` is a non-boolean finite float/int."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ServiceValidationError(f"{label} must be numeric, got {type(value).__name__}")
    num = float(value)
    if not math.isfinite(num):
        raise ServiceValidationError(f"{label} must be finite, got {value!r}")
    return num
