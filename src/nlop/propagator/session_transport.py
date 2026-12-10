"""Propagator session-lease transport compatible with ``nlop.service.client.ServiceTransport``."""

from __future__ import annotations

import base64
import http.client
import logging
import math
import os
import re
import socket
import stat
import threading
import time
import urllib.parse
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nlop.propagator.client import (
    MAX_BLOB_BYTES,
    TERMINAL_JOB_STATES,
    PropagatorApiError,
    PropagatorAuthError,
    PropagatorClient,
    PropagatorError,
    PropagatorPolicyError,
    _dumps_strict_json,
    _loads_strict_json,
    _parse_int32_positive,
    is_same_origin,
    ro_cache_mount_path,
    scrub_secrets,
    validate_data_classification,
    validate_env_mapping,
    validate_relative_posix_path,
)
from nlop.rewards.protocol import is_loopback_host

DEFAULT_MAX_RPC_BODY_BYTES = 1_048_576  # 1 MiB
MIN_RELAY_TIMEOUT_S = 1.0
MAX_RELAY_TIMEOUT_S = 600.0
DEFAULT_HTTP_TIMEOUT_MARGIN_S = 15.0
_MAX_SEQ_CACHE_ENTRIES = 2048
_BLOB_REF_RE = re.compile(r"^blob://(sha256:[0-9a-f]{64})$")
_LOGGER = logging.getLogger(__name__)

# RESTful nlop-service-v1 routes -> Propagator P1 session RPC method names.
_EXACT_REST_ROUTES: dict[tuple[str, str], str] = {
    ("GET", "/v1/health"): "health",
    ("GET", "/v1/capabilities"): "capabilities",
    ("POST", "/v1/lease/fence"): "fence_lease",
    ("POST", "/v1/models"): "create_model",
    ("POST", "/v1/samplers"): "create_sampler",
    ("GET", "/v1/checkpoints"): "list_checkpoints",
}

MUTATING_RPC_METHODS: frozenset[str] = frozenset(
    {
        "create_model",
        "close_model",
        "forward_backward",
        "optim_step",
        "save_state",
        "load_state",
        "save_weights_for_sampler",
        "create_sampler",
        "close_sampler",
    }
)
# Only per-model ordered state mutations advance server-side next_seq (F3).
SEQUENCED_RPC_METHODS: frozenset[str] = frozenset(
    {
        "forward_backward",
        "optim_step",
        "save_state",
        "load_state",
        "save_weights_for_sampler",
    }
)
# Monotonic fencing is exempt from caller idempotency-key enforcement (fresh key auto-minted).
EXEMPT_IDEMPOTENCY_RPC_METHODS: frozenset[str] = frozenset({"fence_lease"})
READ_ONLY_RPC_METHODS: frozenset[str] = frozenset(
    {
        "capabilities",
        "health",
        "get_model",
        "get_sampler",
        "forward",
        "sample",
        "compute_logprobs",
        "list_checkpoints",
        "get_checkpoint",
    }
)
_RELAY_ENVELOPE_KEYS: frozenset[str] = frozenset(
    {
        "status",
        "ok",
        "call_id",
        "request_id",
        "result",
        "result_ref",
        "body_json",
        "body_b64",
        "error",
        "code",
        "message",
        "headers",
        "latency_ms",
        "details",
    }
)

_MODEL_ACTION_RE = re.compile(
    r"^/v1/models/([^/]+)/(forward|forward_backward|optim_step|save_state|load_state|save_weights_for_sampler)$"
)
_MODEL_ITEM_RE = re.compile(r"^/v1/models/([^/]+)$")
_SAMPLER_ACTION_RE = re.compile(r"^/v1/samplers/([^/]+)/(sample|compute_logprobs)$")
_SAMPLER_ITEM_RE = re.compile(r"^/v1/samplers/([^/]+)$")
_CHECKPOINT_GET_RE = re.compile(r"^/v1/checkpoints/([^/]+)$")


class SessionTransportError(PropagatorError):
    """Base error for Propagator session-lease lifecycle and RPC transport failures."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "session_transport_error",
        http_status: int | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, http_status=http_status, details=details)


class MissingIdempotencyKeyError(SessionTransportError, ValueError):
    """Raised when a mutating session RPC omits caller-supplied idempotency/request key."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="missing_idempotency_key", http_status=400)


class SessionConflictError(SessionTransportError):
    """HTTP 409 conflict on a session RPC (never blindly retried)."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "conflict",
        response_body: bytes = b"",
        details: Mapping[str, Any] | None = None,
    ) -> None:
        self.response_body = response_body
        super().__init__(message, code=code, http_status=409, details=details)


class SessionLeaseFencedError(SessionConflictError):
    """Raised on HTTP 409 lease fencing / revocation (mutating calls fail closed)."""

    def __init__(
        self,
        message: str,
        *,
        response_body: bytes = b"",
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message,
            code="lease_fenced",
            response_body=response_body,
            details=details,
        )


class SessionEpochChangedError(SessionConflictError):
    """Raised on HTTP 409 ``session_epoch_changed`` (never retried blindly)."""

    def __init__(
        self,
        message: str,
        *,
        expected_epoch: int | None = None,
        observed_epoch: int | None = None,
        current_epoch: int | None = None,
        restored_step: int | None = None,
        current_fencing_token: str | None = None,
        prior_fencing_token: str | None = None,
        restored_artifact: str | None = None,
        response_body: bytes = b"",
        details: Mapping[str, Any] | None = None,
    ) -> None:
        self.expected_epoch = expected_epoch
        self.observed_epoch = observed_epoch
        self.current_epoch = current_epoch if current_epoch is not None else expected_epoch
        self.restored_step = restored_step
        self.current_fencing_token = current_fencing_token
        self.prior_fencing_token = prior_fencing_token
        self.restored_artifact = restored_artifact
        super().__init__(
            message,
            code="session_epoch_changed",
            response_body=response_body,
            details=details,
        )


class SessionSequenceError(SessionConflictError):
    """Raised on HTTP 409 ``sequence_out_of_order`` / ``relay_sequence_gap`` (never retried blindly)."""

    def __init__(
        self,
        message: str,
        *,
        expected_seq: int | None = None,
        observed_seq: int | None = None,
        is_relay_gap: bool = False,
        code: str | None = None,
        response_body: bytes = b"",
        details: Mapping[str, Any] | None = None,
    ) -> None:
        self.expected_seq = expected_seq
        self.observed_seq = observed_seq
        self.is_relay_gap = is_relay_gap
        resolved_code = code or (
            "relay_sequence_out_of_order" if is_relay_gap else "sequence_out_of_order"
        )
        super().__init__(
            message,
            code=resolved_code,
            response_body=response_body,
            details=details,
        )


def map_rest_to_rpc(
    http_method: str,
    path: str,
    payload_dict: Mapping[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Map an ``nlop-service-v1`` REST ``(method, path)`` call to a session RPC method & payload."""
    method = http_method.upper().strip()
    parsed = urllib.parse.urlsplit(path)
    route = parsed.path
    if not route.startswith("/") or ".." in route.split("/"):
        raise SessionTransportError(f"Unsafe RPC route path: {path!r}", http_status=400)

    body: dict[str, Any] = dict(payload_dict or {})
    if parsed.query:
        for k, vals in urllib.parse.parse_qs(parsed.query, keep_blank_values=False).items():
            if vals and k not in body:
                body[k] = vals[0] if len(vals) == 1 else vals

    exact = _EXACT_REST_ROUTES.get((method, route))
    if exact is not None:
        return exact, body

    if method == "POST":
        m_model = _MODEL_ACTION_RE.fullmatch(route)
        if m_model:
            body.setdefault("model_id", urllib.parse.unquote(m_model.group(1)))
            return m_model.group(2), body
        m_sampler = _SAMPLER_ACTION_RE.fullmatch(route)
        if m_sampler:
            body.setdefault("sampler_id", urllib.parse.unquote(m_sampler.group(1)))
            return m_sampler.group(2), body
    elif method == "DELETE":
        m_model_del = _MODEL_ITEM_RE.fullmatch(route)
        if m_model_del:
            body.setdefault("model_id", urllib.parse.unquote(m_model_del.group(1)))
            return "close_model", body
        m_sampler_del = _SAMPLER_ITEM_RE.fullmatch(route)
        if m_sampler_del:
            body.setdefault("sampler_id", urllib.parse.unquote(m_sampler_del.group(1)))
            return "close_sampler", body
    elif method == "GET":
        m_model_get = _MODEL_ITEM_RE.fullmatch(route)
        if m_model_get:
            body.setdefault("model_id", urllib.parse.unquote(m_model_get.group(1)))
            return "get_model", body
        m_sampler_get = _SAMPLER_ITEM_RE.fullmatch(route)
        if m_sampler_get:
            body.setdefault("sampler_id", urllib.parse.unquote(m_sampler_get.group(1)))
            return "get_sampler", body
        m_ckpt = _CHECKPOINT_GET_RE.fullmatch(route)
        if m_ckpt:
            body.setdefault("checkpoint_id", urllib.parse.unquote(m_ckpt.group(1)))
            return "get_checkpoint", body

    raise SessionTransportError(
        f"Unsupported session RPC route: {method} {route}",
        code="unsupported_route",
        http_status=404,
    )


def _header_get_ci(headers: Mapping[str, str], name: str) -> str | None:
    target = name.lower()
    for k, v in headers.items():
        if k.lower() == target:
            return v
    return None


def _header_has_ci(headers: Mapping[str, str], name: str) -> bool:
    return _header_get_ci(headers, name) is not None


def _parse_optional_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip():
        try:
            return int(value.strip())
        except ValueError:
            return None
    return None


_BLOB_REF_ENVELOPE_OVERHEAD_BYTES = 220


def _spill_payload_fields(
    payload: dict[str, Any],
    *,
    threshold_bytes: int,
    upload_fn: Any,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Spill oversized JSON fields (> threshold_bytes) to canonical ``$blob_ref`` envelopes."""
    encoded = _dumps_strict_json(payload)
    if len(encoded) <= threshold_bytes:
        return payload, {}

    blob_refs: dict[str, str] = {}

    def _upload_value(raw_bytes: bytes, path_key: str) -> dict[str, Any]:
        res = upload_fn(raw_bytes)
        digest = str(res["digest"])
        digest_hex = digest.removeprefix("sha256:")
        ref = f"blob://sha256:{digest_hex}"
        blob_refs[path_key] = ref
        return {
            "$blob_ref": ref,
            "sha256": digest_hex,
            "size_bytes": len(raw_bytes),
            "content_type": "application/json",
        }

    def _should_collapse(container_bytes: bytes) -> bool:
        return (
            len(container_bytes) > threshold_bytes
            and len(container_bytes) > _BLOB_REF_ENVELOPE_OVERHEAD_BYTES
        )

    def _walk(node: Any, path_key: str) -> Any:
        if isinstance(node, str):
            raw = _dumps_strict_json(node)
            if len(raw) > threshold_bytes:
                return _upload_value(raw, path_key)
            return node
        if isinstance(node, dict):
            if "$blob_ref" in node:
                return node
            node_bytes = _dumps_strict_json(node)
            if len(node_bytes) <= threshold_bytes:
                return node
            out_dict: dict[str, Any] = {}
            for k, v in node.items():
                child_path = f"{path_key}.{k}" if path_key else str(k)
                out_dict[k] = _walk(v, child_path)
            if path_key:
                out_bytes = _dumps_strict_json(out_dict)
                if _should_collapse(out_bytes):
                    return _upload_value(out_bytes, path_key)
            return out_dict
        if isinstance(node, list):
            node_bytes = _dumps_strict_json(node)
            if len(node_bytes) <= threshold_bytes:
                return node
            # Spill scalar lists directly (e.g. huge token/logprob arrays); recurse composite items.
            if all(not isinstance(item, (dict, list)) for item in node):
                return _upload_value(node_bytes, path_key or "$")
            out_list = [_walk(item, f"{path_key}[{i}]") for i, item in enumerate(node)]
            if path_key:
                out_bytes = _dumps_strict_json(out_list)
                if _should_collapse(out_bytes):
                    return _upload_value(out_bytes, path_key)
            return out_list
        return node

    spilled = _walk(payload, "")
    if not isinstance(spilled, dict):
        spilled = _upload_value(_dumps_strict_json(spilled), "$")
    # Final size check: if combined remaining envelope still exceeds threshold, spill root payload.
    spilled_bytes = _dumps_strict_json(spilled)
    if "$blob_ref" not in spilled and _should_collapse(spilled_bytes):
        spilled = _upload_value(spilled_bytes, "$")
    return spilled, blob_refs


@dataclass(frozen=True)
class PropagatorSessionConfig:
    """Configuration for a Propagator ``mode='session'`` training/sampling lease."""

    base_model: str
    image: str = "nlop-train"
    backend_kind: str = "podman-local"
    trust_zone: str = "lab-vetted"
    data_classification: str = "mit_low_risk_research"
    gpu_count: int = 1
    gpu_model: str | None = None
    cpu_cores: int = 8
    memory_gib: int = 32
    shm_size_gib: int = 8
    disk_gib: int = 40
    required_ro_caches: tuple[str, ...] = ()
    walltime_s: int = 3600
    idle_timeout_s: int = 900
    drain_s: int = 120
    ready_timeout_s: float = 300.0
    poll_interval_s: float = 0.5
    blob_spill_threshold_bytes: int = DEFAULT_MAX_RPC_BODY_BYTES
    reservation_id: str | None = None
    queue_class: str = "interactive"
    max_attempts: int = 1
    engine: str = "torch"
    service_socket: str = "/run/nlprop/service.sock"
    require_safetensors_adapters: bool = True
    env: Mapping[str, str] = field(default_factory=dict)
    allowed_env_keys: frozenset[str] = field(default_factory=frozenset)
    allow_restricted: bool = False
    use_jobs_endpoint: bool = False
    lab_relay_url: str | None = None
    session_id: str | None = None
    lease_id: str | None = None
    fencing_token: int | str | None = None
    session_epoch: int | None = None
    direct_uds_path: str | None = None
    direct_url: str | None = None
    raise_on_409: bool = False
    auto_sequence: bool = False
    http_timeout_margin_s: float = DEFAULT_HTTP_TIMEOUT_MARGIN_S

    def __post_init__(self) -> None:
        if not isinstance(self.base_model, str) or not self.base_model.strip():
            raise PropagatorPolicyError("base_model must be a non-empty string")
        if not isinstance(self.image, str) or not self.image.strip():
            raise PropagatorPolicyError("image must be a non-empty string")
        if isinstance(self.allowed_env_keys, (str, bytes)):
            raise PropagatorPolicyError("allowed_env_keys must be an iterable of env key names")
        normalized_allow = frozenset(str(k) for k in self.allowed_env_keys)
        object.__setattr__(self, "allowed_env_keys", normalized_allow)
        validate_data_classification(
            self.data_classification,
            self.trust_zone,
            self.backend_kind,
            allow_restricted=self.allow_restricted,
        )
        validate_env_mapping(
            self.env, reject_secrets=True, allowed_env_keys=normalized_allow
        )
        for cache_name in self.required_ro_caches:
            validate_relative_posix_path(cache_name, allow_glob=False)
        if self.shm_size_gib > self.memory_gib:
            raise PropagatorPolicyError(
                f"shm_size_gib ({self.shm_size_gib}) cannot exceed memory_gib ({self.memory_gib})"
            )
        if self.max_attempts < 1:
            raise PropagatorPolicyError("max_attempts must be >= 1")
        if self.blob_spill_threshold_bytes <= 0 or self.blob_spill_threshold_bytes > MAX_BLOB_BYTES:
            raise PropagatorPolicyError(
                f"blob_spill_threshold_bytes must be within 1..{MAX_BLOB_BYTES}"
            )
        if (
            isinstance(self.http_timeout_margin_s, bool)
            or not isinstance(self.http_timeout_margin_s, (int, float))
            or not math.isfinite(float(self.http_timeout_margin_s))
            or float(self.http_timeout_margin_s) < 0
        ):
            raise PropagatorPolicyError("http_timeout_margin_s must be finite and >= 0")
        for name in ("walltime_s", "idle_timeout_s", "drain_s"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise PropagatorPolicyError(f"{name} must be a positive integer")
        for name in ("ready_timeout_s", "poll_interval_s"):
            val = getattr(self, name)
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
                or float(val) <= 0
            ):
                raise PropagatorPolicyError(f"{name} must be finite and positive")
        if self.direct_url is not None:
            parsed = urllib.parse.urlsplit(self.direct_url)
            if parsed.scheme not in ("http", "https") or not is_loopback_host(parsed.hostname):
                raise PropagatorPolicyError(
                    f"direct_url must be a loopback http(s) URL, got {self.direct_url!r}"
                )
        if self.lab_relay_url is not None:
            parsed = urllib.parse.urlsplit(self.lab_relay_url)
            if parsed.scheme not in ("http", "https") or not parsed.hostname:
                raise PropagatorPolicyError(
                    f"lab_relay_url must be a valid http(s) URL, got {self.lab_relay_url!r}"
                )
        # In relay mode, fencing_token MUST be a positive int32 matching propagator#29.
        if (
            self.fencing_token is not None
            and self.direct_uds_path is None
            and self.direct_url is None
        ):
            tok_int = _parse_int32_positive(self.fencing_token, "fencing_token")
            object.__setattr__(self, "fencing_token", str(tok_int))
        elif self.fencing_token is not None and not isinstance(self.fencing_token, str):
            object.__setattr__(self, "fencing_token", str(self.fencing_token))
        # Fail closed when NDA/restricted session would be forced through cloud relay.
        if (
            self.data_classification in ("lab_private_nda", "restricted")
            and self.direct_uds_path is None
            and self.direct_url is None
            and self.lab_relay_url is None
        ):
            raise PropagatorPolicyError(
                f"{self.data_classification!r} sessions cannot use cloud RPC relay; "
                "configure lab_relay_url, direct_uds_path, or direct_url",
                code="policy_violation",
                http_status=403,
            )

    @property
    def max_rpc_body_bytes(self) -> int:
        return self.blob_spill_threshold_bytes

    def ro_cache_paths(self) -> dict[str, str]:
        """Return container mount paths for every cache in ``required_ro_caches``."""
        return {
            cache: ro_cache_mount_path(self.backend_kind, cache)
            for cache in self.required_ro_caches
        }


@dataclass(frozen=True)
class PropagatorSessionLease:
    """Active Propagator session lease credentials."""

    session_id: str
    job_id: str | None
    lease_id: str | None = None
    fencing_token: str | None = None
    session_epoch: int | None = None
    relay_url: str | None = None
    state: str = "running"

    @property
    def lease_epoch(self) -> int | None:
        return self.session_epoch


class _UnixHTTPConnection(http.client.HTTPConnection):
    """Minimal stdlib HTTP/1.1 connection over a local ``AF_UNIX`` socket."""

    def __init__(self, uds_path: str, timeout: float = 30.0) -> None:
        super().__init__("localhost", timeout=timeout)
        self._uds_path = uds_path

    def connect(self) -> None:
        path = Path(self._uds_path)
        if path.is_symlink():
            raise SessionTransportError(f"Refusing symlink UDS path: {path}")
        try:
            st = os.lstat(path)
        except OSError as exc:
            raise SessionTransportError(f"UDS socket not found at {path}: {exc}") from exc
        if not stat.S_ISSOCK(st.st_mode):
            raise SessionTransportError(f"Path is not a Unix socket: {path}")
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._uds_path)
        self.sock = sock


class PropagatorSessionTransport:
    """Duck-typed ``ServiceTransport`` backed by a Propagator ``mode='session'`` lease.

    Implements ``request(method, path, payload, headers, timeout) -> (status, bytes)``
    matching ``nlop.service.client.ServiceTransport``.
    """

    def __init__(
        self,
        config: PropagatorSessionConfig,
        *,
        client: PropagatorClient | None = None,
        auto_open: bool = True,
        cancel_on_close: bool = True,
    ) -> None:
        self.config = config
        self._client = client
        self._auto_open = auto_open
        self._cancel_on_close = cancel_on_close

        self._lock = threading.Lock()
        self._model_locks: dict[str, threading.Lock] = {}
        self._seq_by_model: dict[str, int] = {}
        self._seq_cache: dict[tuple[str, str], int] = {}
        self._lease: PropagatorSessionLease | None = None
        self._created_session_id: str | None = None
        self._owns_session = False
        self._closed = False
        self._fenced_lease_pair: tuple[str | None, str | None] | None = None
        self._last_conflict_code: str | None = None
        self.close_error: BaseException | None = None

        if config.session_id and config.lease_id and config.fencing_token is not None:
            is_direct = bool(config.direct_uds_path or config.direct_url)
            norm_tok = (
                str(config.fencing_token)
                if is_direct
                else str(_parse_int32_positive(config.fencing_token, "fencing_token"))
            )
            self._lease = PropagatorSessionLease(
                session_id=config.session_id,
                job_id=config.session_id,
                lease_id=config.lease_id,
                fencing_token=norm_tok,
                session_epoch=config.session_epoch,
                relay_url=config.lab_relay_url,
            )
        elif (config.direct_uds_path or config.direct_url) and client is None:
            # F1: Never invent synthetic lease/fencing tokens in direct mode!
            self._lease = PropagatorSessionLease(
                session_id=config.session_id or "direct-local",
                job_id=None,
                lease_id=config.lease_id,
                fencing_token=(
                    str(config.fencing_token) if config.fencing_token is not None else None
                ),
                session_epoch=config.session_epoch,
                relay_url=None,
            )

    @property
    def lease(self) -> PropagatorSessionLease | None:
        return self._lease

    @property
    def session_id(self) -> str | None:
        return self._lease.session_id if self._lease else None

    @property
    def lease_id(self) -> str | None:
        return self._lease.lease_id if self._lease else None

    @property
    def fencing_token(self) -> str | None:
        return self._lease.fencing_token if self._lease else None

    @property
    def session_epoch(self) -> int | None:
        return self._lease.session_epoch if self._lease else self.config.session_epoch

    @property
    def lease_epoch(self) -> int | None:
        return self.session_epoch

    @property
    def is_fenced(self) -> bool:
        if self._lease is None or self._fenced_lease_pair is None:
            return False
        return self._fenced_lease_pair == (self._lease.lease_id, self._lease.fencing_token)

    @property
    def last_conflict_code(self) -> str | None:
        return self._last_conflict_code

    def update_lease(
        self,
        lease_id: str,
        fencing_token: int | str,
        *,
        lease_epoch: int | None = None,
        session_epoch: int | None = None,
        relay_url: str | None = None,
    ) -> PropagatorSessionLease:
        """Advance to a new ``(lease_id, fencing_token)`` and clear fencing on the prior pair."""
        if not isinstance(lease_id, str) or not lease_id.strip():
            raise PropagatorPolicyError("lease_id must be a non-empty string")
        tok_str = str(_parse_int32_positive(fencing_token, "fencing_token"))
        with self._lock:
            prev = self._lease
            eff_epoch = (
                lease_epoch
                if lease_epoch is not None
                else (
                    session_epoch
                    if session_epoch is not None
                    else (prev.session_epoch if prev is not None else self.config.session_epoch)
                )
            )
            eff_relay = (
                self._resolve_relay_base_url(relay_url)
                if relay_url is not None
                else (prev.relay_url if prev is not None else self.config.lab_relay_url)
            )
            new_lease = PropagatorSessionLease(
                session_id=(
                    prev.session_id
                    if prev is not None
                    else (self.config.session_id or self._created_session_id or "attached")
                ),
                job_id=prev.job_id if prev is not None else self._created_session_id,
                lease_id=lease_id,
                fencing_token=tok_str,
                session_epoch=eff_epoch,
                relay_url=eff_relay,
                state="running",
            )
            if self._fenced_lease_pair != (lease_id, tok_str):
                self._fenced_lease_pair = None
            self._lease = new_lease
            return new_lease

    def build_session_spec(self) -> dict[str, Any]:
        """Build the Propagator ``mode='session'`` creation spec."""
        cfg = self.config
        env = validate_env_mapping(
            {
                **dict(cfg.env),
                "NLOP_BASE_MODEL": cfg.base_model,
            },
            reject_secrets=True,
            allowed_env_keys=cfg.allowed_env_keys,
        )
        resources: dict[str, Any] = {
            "cpu_cores": cfg.cpu_cores,
            "memory_gib": cfg.memory_gib,
            "disk_gib": cfg.disk_gib,
            "shm_size_gib": cfg.shm_size_gib,
            "gpu_count": cfg.gpu_count,
            "walltime_s": cfg.walltime_s,
        }
        if cfg.gpu_model is not None:
            resources["gpu_model"] = cfg.gpu_model

        spec: dict[str, Any] = {
            "mode": "session",
            "image": cfg.image,
            "command": [
                "nlop-service",
                "--uds-path",
                cfg.service_socket,
                "--engine",
                cfg.engine,
                "--drain-seconds",
                str(cfg.drain_s),
            ],
            "env": env,
            "resources": resources,
            "data_classification": cfg.data_classification,
            "trust_zone": cfg.trust_zone,
            "backend_kind": cfg.backend_kind,
            "queue_class": cfg.queue_class,
            "required_ro_caches": list(cfg.required_ro_caches),
            "max_attempts": cfg.max_attempts,
            "session": {
                "service_socket": cfg.service_socket,
                "drain_s": cfg.drain_s,
                "idle_timeout_s": cfg.idle_timeout_s,
                "ready_timeout_s": int(math.ceil(cfg.ready_timeout_s)),
                "max_rpc_body_bytes": cfg.blob_spill_threshold_bytes,
                "require_safetensors_adapters": cfg.require_safetensors_adapters,
            },
        }
        if cfg.reservation_id is not None:
            spec["reservation_id"] = cfg.reservation_id
        return spec

    def _resolve_relay_base_url(self, session_relay_url: str | None) -> str | None:
        cfg = self.config
        if cfg.data_classification in ("lab_private_nda", "restricted"):
            if cfg.lab_relay_url is None:
                raise PropagatorPolicyError(
                    f"{cfg.data_classification!r} sessions cannot use cloud RPC relay",
                    code="policy_violation",
                    http_status=403,
                )
            if session_relay_url and not is_same_origin(cfg.lab_relay_url, session_relay_url):
                raise PropagatorPolicyError(
                    f"Session relay_url {session_relay_url!r} does not match configured "
                    f"lab_relay_url {cfg.lab_relay_url!r} for {cfg.data_classification!r} data",
                    code="policy_violation",
                    http_status=403,
                )
            return cfg.lab_relay_url.rstrip("/")

        if cfg.lab_relay_url is not None:
            return cfg.lab_relay_url.rstrip("/")
        if session_relay_url and self._client is not None:
            if not is_same_origin(self._client.base_url, session_relay_url):
                raise PropagatorPolicyError(
                    f"Refusing untrusted cross-origin session relay_url: {session_relay_url!r}",
                    code="policy_violation",
                    http_status=403,
                )
            return session_relay_url.rstrip("/")
        return None

    def open(self) -> PropagatorSessionLease:
        """Create or attach to a Propagator session lease and wait until ready."""
        with self._lock:
            if self._closed:
                raise SessionTransportError("Cannot open a closed PropagatorSessionTransport")
            if self._lease is not None:
                return self._lease

            if self.config.direct_uds_path or self.config.direct_url:
                # F1: Never invent synthetic lease/fencing tokens in direct mode!
                self._lease = PropagatorSessionLease(
                    session_id=self.config.session_id or "direct-local",
                    job_id=None,
                    lease_id=self.config.lease_id,
                    fencing_token=self.config.fencing_token,
                    session_epoch=self.config.session_epoch,
                )
                return self._lease

            if self._client is None:
                raise SessionTransportError(
                    "PropagatorClient is required when not using direct_uds_path or direct_url"
                )

            if self.config.session_id is not None:
                sid = self.config.session_id
                self._owns_session = False
            else:
                spec = self.build_session_spec()
                created = self._client.create_session(
                    spec,
                    allow_restricted=self.config.allow_restricted,
                    use_jobs_endpoint=self.config.use_jobs_endpoint,
                    allowed_env_keys=self.config.allowed_env_keys,
                )
                sid = str(created.get("session_id") or created.get("job_id") or "")
                if not sid:
                    raise SessionTransportError(
                        "Propagator session creation response missing session_id/job_id",
                        http_status=502,
                    )
                self._created_session_id = sid
                self._owns_session = True

            try:
                lease = self._wait_for_session_ready(sid)
            except BaseException:
                if self._owns_session:
                    try:
                        self._cancel_session_best_effort(sid)
                    except Exception as cancel_exc:  # noqa: BLE001
                        self.close_error = cancel_exc
                        _LOGGER.warning(
                            "Failed to cancel session %s after open failure: %s",
                            sid,
                            scrub_secrets(str(cancel_exc)),
                        )
                    else:
                        self._owns_session = False
                raise
            self._lease = lease
            return lease

    def _wait_for_session_ready(self, session_id: str) -> PropagatorSessionLease:
        assert self._client is not None
        deadline = time.monotonic() + self.config.ready_timeout_s
        while True:
            status = self._client.get_session(session_id)
            state = str(status.get("state", ""))
            if state in TERMINAL_JOB_STATES:
                reason = status.get("reason")
                err = status.get("error_message")
                raise SessionTransportError(
                    f"Propagator session {session_id!r} terminated before ready "
                    f"(state={state!r}, reason={reason!r}, error={err!r})",
                    code="session_terminated",
                    http_status=503,
                    details={"session_id": session_id, "state": state, "reason": reason},
                )

            sess_meta = (
                status.get("session") if isinstance(status.get("session"), Mapping) else {}
            )
            active_lease_id = (
                status.get("active_lease_id")
                or status.get("lease_id")
                or sess_meta.get("active_lease_id")
                or sess_meta.get("lease_id")
            )
            fencing_token = status.get("fencing_token") or sess_meta.get("fencing_token")
            relay_url = status.get("relay_url") or sess_meta.get("relay_url")
            # F1: Prefer propagator#29's lease_epoch with fallback to session_epoch / epoch.
            raw_epoch = status.get("lease_epoch")
            if raw_epoch is None:
                raw_epoch = sess_meta.get("lease_epoch")
            if raw_epoch is None:
                raw_epoch = status.get("session_epoch")
            if raw_epoch is None:
                raw_epoch = status.get("epoch", sess_meta.get("session_epoch"))
            epoch = _parse_optional_int(raw_epoch)

            if state in ("running", "ready") and active_lease_id and fencing_token is not None:
                tok_int = _parse_int32_positive(fencing_token, "fencing_token")
                resolved_relay = self._resolve_relay_base_url(
                    str(relay_url) if isinstance(relay_url, str) and relay_url.strip() else None
                )
                return PropagatorSessionLease(
                    session_id=session_id,
                    job_id=str(status.get("job_id") or session_id),
                    lease_id=str(active_lease_id),
                    fencing_token=str(tok_int),
                    session_epoch=epoch if epoch is not None else self.config.session_epoch,
                    relay_url=resolved_relay,
                    state=state,
                )

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise SessionTransportError(
                    f"Timed out waiting for Propagator session {session_id!r} to become ready "
                    f"after {self.config.ready_timeout_s}s (last state={state!r})",
                    code="timeout",
                    http_status=504,
                    details={"session_id": session_id, "state": state},
                )
            time.sleep(min(self.config.poll_interval_s, remaining))

    def _cancel_session_best_effort(self, session_id: str) -> None:
        if self._client is None:
            return
        if self.config.use_jobs_endpoint:
            self._client.cancel_job(session_id)
            return
        try:
            self._client.cancel_session(session_id)
        except PropagatorApiError as exc:
            if exc.http_status == 404:
                self._client.cancel_job(session_id)
            else:
                raise

    def drain(self, *, drain_s: int | None = None) -> dict[str, Any]:
        """Request graceful drain on the active Propagator session lease."""
        if self._closed:
            raise SessionTransportError("Cannot drain a closed PropagatorSessionTransport")
        if self._lease is None:
            raise SessionTransportError("Cannot drain before session is opened")
        if self._client is None:
            return {"draining": True, "session_id": self._lease.session_id}
        effective_drain = self.config.drain_s if drain_s is None else int(drain_s)
        return self._client.drain_session(self._lease.session_id, drain_s=effective_drain)

    def __enter__(self) -> PropagatorSessionTransport:
        self.open()
        return self

    def __exit__(self, *args: object) -> None:
        self.close(raise_on_error=False)

    def close(self, *, raise_on_error: bool = False) -> None:
        """Idempotently cancel and release the owned Propagator session lease."""
        with self._lock:
            if self._closed:
                return
            sid = self._lease.session_id if self._lease is not None else self._created_session_id
            owns = self._owns_session

        if owns and self._cancel_on_close and sid is not None and self._client is not None:
            try:
                self._cancel_session_best_effort(sid)
            except Exception as exc:  # noqa: BLE001
                self.close_error = exc
                _LOGGER.warning(
                    "Failed to cancel Propagator session %s on close: %s",
                    sid,
                    scrub_secrets(str(exc)),
                )
                if raise_on_error:
                    raise
                return

        with self._lock:
            self._closed = True
            self._owns_session = False
            self.close_error = None

    def _classify_409(
        self,
        body: bytes,
        resp_headers: Mapping[str, str],
        *,
        is_direct: bool = False,
        active_lease: PropagatorSessionLease | None = None,
    ) -> SessionConflictError:
        parsed: dict[str, Any] = {}
        if body:
            try:
                raw = _loads_strict_json(body)
                if isinstance(raw, dict):
                    parsed = raw
            except (ValueError, UnicodeDecodeError):
                pass

        nested_details = parsed.get("details") if isinstance(parsed.get("details"), Mapping) else {}
        code_val = str(parsed.get("code") or "").strip().lower()
        error_val = str(parsed.get("error") or "").strip().lower()
        structured_codes = {c for c in (code_val, error_val) if c}
        raw_code = code_val or error_val

        msg = str(
            parsed.get("message")
            or parsed.get("detail")
            or parsed.get("error")
            or f"HTTP 409 conflict ({raw_code or 'conflict'})"
        )
        msg = scrub_secrets(msg)

        def _get_field(name: str) -> Any:
            if name in parsed and parsed[name] is not None:
                return parsed[name]
            if name in nested_details and nested_details[name] is not None:
                return nested_details[name]
            return None

        # 1. Exact non-fencing structured conflicts (never mark transport fenced!).
        if structured_codes & {"idempotency_conflict", "idempotency_mismatch"}:
            conflict_code = (
                "idempotency_conflict"
                if "idempotency_conflict" in structured_codes
                else "idempotency_mismatch"
            )
            self._last_conflict_code = conflict_code
            return SessionConflictError(
                msg,
                code=conflict_code,
                response_body=body,
                details=parsed,
            )

        if structured_codes & {
            "sequence_out_of_order",
            "relay_sequence_gap",
            "relay_sequence_out_of_order",
        }:
            expected_seq = _parse_optional_int(_get_field("expected_seq"))
            observed_seq = _parse_optional_int(_get_field("observed_seq"))
            is_relay_gap = expected_seq is None or bool(
                structured_codes & {"relay_sequence_gap", "relay_sequence_out_of_order"}
            )
            if "relay_sequence_gap" in structured_codes:
                seq_code = "relay_sequence_gap"
            elif is_relay_gap:
                seq_code = "relay_sequence_out_of_order"
            else:
                seq_code = "sequence_out_of_order"
            self._last_conflict_code = seq_code
            return SessionSequenceError(
                msg,
                expected_seq=expected_seq,
                observed_seq=observed_seq,
                is_relay_gap=is_relay_gap,
                code=seq_code,
                response_body=body,
                details=parsed,
            )

        # 2. Per-model session_epoch_changed conflict (never marks the whole session lease fenced!).
        if "session_epoch_changed" in structured_codes:
            self._last_conflict_code = "session_epoch_changed"
            current_epoch = _parse_optional_int(_get_field("current_epoch"))
            expected_epoch = _parse_optional_int(_get_field("expected_epoch"))
            observed_epoch = _parse_optional_int(_get_field("observed_epoch"))
            restored_step = _parse_optional_int(_get_field("restored_step"))
            cur_ft = _get_field("current_fencing_token")
            prior_ft = _get_field("prior_fencing_token")
            restored_art = _get_field("restored_artifact")
            return SessionEpochChangedError(
                msg,
                expected_epoch=expected_epoch if expected_epoch is not None else current_epoch,
                observed_epoch=observed_epoch,
                current_epoch=current_epoch if current_epoch is not None else expected_epoch,
                restored_step=restored_step,
                current_fencing_token=str(cur_ft) if cur_ft is not None else None,
                prior_fencing_token=str(prior_ft) if prior_ft is not None else None,
                restored_artifact=str(restored_art) if restored_art is not None else None,
                response_body=body,
                details=parsed,
            )

        # 3. Exact structured lease-fencing conflicts (F2: never self-fence in direct mode; in
        # relay mode only fence THIS (lease_id, fencing_token) on relay-attributed signals!).
        fence_codes = {
            "lease_fenced",
            "fencing_conflict",
            "stale_lease",
            "lease_revoked",
            "lease_expired",
        }
        has_fence_header = (
            str(_header_get_ci(resp_headers, "x-nlop-lease-fenced") or "").lower() == "true"
            or str(_header_get_ci(resp_headers, "x-nlprop-lease-fenced") or "").lower() == "true"
        )
        if (structured_codes & fence_codes) or has_fence_header:
            self._last_conflict_code = "lease_fenced"
            reported_lease_ids = {
                str(v)
                for k in ("lease_id", "active_lease_id", "rejected_lease_id", "prior_lease_id")
                if (v := _get_field(k)) is not None and str(v).strip()
            }
            reported_tokens = {
                str(v)
                for k in (
                    "fencing_token",
                    "expected_fencing_token",
                    "rejected_fencing_token",
                    "prior_fencing_token",
                )
                if (v := _get_field(k)) is not None and str(v).strip()
            }
            matches_active_lease = active_lease is not None and (
                (active_lease.lease_id is not None and active_lease.lease_id in reported_lease_ids)
                or (
                    active_lease.fencing_token is not None
                    and active_lease.fencing_token in reported_tokens
                )
            )
            if not is_direct and active_lease is not None and (has_fence_header or matches_active_lease):
                self._fenced_lease_pair = (active_lease.lease_id, active_lease.fencing_token)
            return SessionLeaseFencedError(msg, response_body=body, details=parsed)

        self._last_conflict_code = raw_code or "conflict"
        return SessionConflictError(
            msg,
            code=self._last_conflict_code,
            response_body=body,
            details=parsed,
        )

    @staticmethod
    def _is_relay_envelope(parsed: Mapping[str, Any]) -> bool:
        if isinstance(parsed.get("ok"), bool) and any(
            k in parsed for k in ("result", "result_ref", "error")
        ):
            return True
        if "call_id" in parsed and any(
            k in parsed for k in ("result", "result_ref", "body_json", "body_b64", "error")
        ):
            return True
        if (
            isinstance(parsed.get("status"), int)
            and not isinstance(parsed.get("status"), bool)
            and any(k in parsed for k in ("result", "result_ref", "body_json", "body_b64"))
            and set(parsed).issubset(_RELAY_ENVELOPE_KEYS)
        ):
            return True
        return False

    def _resolve_result_ref_if_present(
        self,
        status: int,
        raw_body: bytes,
        session_id: str,
    ) -> tuple[int, bytes]:
        if status < 200 or status >= 300 or not raw_body:
            return status, raw_body
        try:
            parsed = _loads_strict_json(raw_body)
        except (ValueError, UnicodeDecodeError):
            return status, raw_body
        if not isinstance(parsed, dict):
            return status, raw_body

        inner_status = status
        inner_obj: Any = parsed
        if self._is_relay_envelope(parsed):
            if isinstance(parsed.get("status"), int) and not isinstance(parsed.get("status"), bool):
                inner_status = int(parsed["status"])
            if parsed.get("result_ref") is not None:
                inner_obj = parsed
            elif "result" in parsed:
                inner_obj = parsed["result"]
            elif "body_json" in parsed:
                inner_obj = parsed["body_json"]
            elif "body_b64" in parsed and isinstance(parsed["body_b64"], str):
                decoded = base64.b64decode(parsed["body_b64"].encode("ascii"))
                return inner_status, decoded

        result_ref: Any = None
        if isinstance(inner_obj, dict) and inner_obj.get("result_ref") is not None:
            result_ref = inner_obj["result_ref"]

        if result_ref is not None:
            if not isinstance(result_ref, str):
                raise SessionTransportError(
                    f"Malformed non-string result_ref in session RPC response: {result_ref!r}",
                    code="invalid_response",
                    http_status=502,
                )
            match = _BLOB_REF_RE.fullmatch(result_ref)
            if not match:
                raise SessionTransportError(
                    f"Malformed result_ref URI (expected blob://sha256:<64hex>): {result_ref!r}",
                    code="invalid_response",
                    http_status=502,
                )
            if self._client is None:
                raise SessionTransportError(
                    "Cannot fetch result_ref blob without PropagatorClient",
                    code="invalid_state",
                    http_status=500,
                )
            digest = match.group(1)
            blob_bytes = self._client.download_blob(
                digest,
                job_id=session_id,
                classification=self.config.data_classification,
            )
            # Validate strict finite JSON on the fetched result payload.
            try:
                _loads_strict_json(blob_bytes)
            except (ValueError, UnicodeDecodeError) as exc:
                raise SessionTransportError(
                    f"Fetched result_ref blob {digest} is not valid strict JSON: {exc}",
                    code="invalid_response",
                    http_status=502,
                ) from exc
            return inner_status, blob_bytes

        if inner_obj is not parsed:
            return inner_status, _dumps_strict_json(inner_obj)
        return inner_status, raw_body

    def _send_direct_uds(
        self,
        method: str,
        path: str,
        body: bytes | None,
        headers: dict[str, str],
        timeout: float,
    ) -> tuple[int, dict[str, str], bytes]:
        assert self.config.direct_uds_path is not None
        conn = _UnixHTTPConnection(self.config.direct_uds_path, timeout=timeout)
        try:
            conn.request(method, path, body=body, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            resp_headers = {k: v for k, v in resp.getheaders()}
            return int(resp.status), resp_headers, raw
        except (OSError, http.client.HTTPException) as exc:
            raise SessionTransportError(
                f"Direct UDS request failed: {exc}",
                code="transport_error",
                http_status=503,
            ) from exc
        finally:
            conn.close()

    def _send_direct_loopback(
        self,
        method: str,
        path: str,
        body: bytes | None,
        headers: dict[str, str],
        timeout: float,
    ) -> tuple[int, dict[str, str], bytes]:
        assert self.config.direct_url is not None
        parsed = urllib.parse.urlsplit(self.config.direct_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        conn_cls = (
            http.client.HTTPSConnection
            if parsed.scheme == "https"
            else http.client.HTTPConnection
        )
        conn = conn_cls(host, port, timeout=timeout)
        try:
            conn.request(method, path, body=body, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            resp_headers = {k: v for k, v in resp.getheaders()}
            return int(resp.status), resp_headers, raw
        except (OSError, http.client.HTTPException) as exc:
            raise SessionTransportError(
                f"Direct loopback request failed: {exc}",
                code="transport_error",
                http_status=503,
            ) from exc
        finally:
            conn.close()

    def _get_model_lock(self, model_id: str) -> threading.Lock:
        with self._lock:
            lock = self._model_locks.get(model_id)
            if lock is None:
                lock = threading.Lock()
                self._model_locks[model_id] = lock
            return lock

    def _assign_model_seq(self, model_id: str, idempotency_key: str) -> tuple[int, bool]:
        """Assign or reuse a per-model monotonic sequence number (caller holds model lock)."""
        cache_key = (model_id, idempotency_key)
        cached = self._seq_cache.get(cache_key)
        if cached is not None:
            return cached, False
        seq_val = self._seq_by_model.get(model_id, 0) + 1
        self._seq_by_model[model_id] = seq_val
        if len(self._seq_cache) >= _MAX_SEQ_CACHE_ENTRIES:
            self._seq_cache.pop(next(iter(self._seq_cache)))
        self._seq_cache[cache_key] = seq_val
        return seq_val, True

    def _rollback_model_seq(
        self, model_id: str, idempotency_key: str, issued_seq: int
    ) -> None:
        """Roll back an un-committed per-model seq if it is still the latest issued."""
        if self._seq_cache.get((model_id, idempotency_key)) == issued_seq:
            self._seq_cache.pop((model_id, idempotency_key), None)
        if self._seq_by_model.get(model_id) == issued_seq:
            self._seq_by_model[model_id] = max(0, issued_seq - 1)

    def _resync_model_seq(self, model_id: str, expected_seq: int) -> None:
        """Resync local auto_sequence cursor to server's ``expected_seq``."""
        if expected_seq < 1:
            return
        self._seq_by_model[model_id] = expected_seq - 1
        for key in [k for k, v in self._seq_cache.items() if k[0] == model_id and v >= expected_seq]:
            del self._seq_cache[key]

    def _reset_model_seq(self, model_id: str, next_seq: int | None = None) -> None:
        """Reset per-model auto_sequence state after ``load_state`` or ``close_model``."""
        if next_seq is not None and next_seq >= 1:
            self._seq_by_model[model_id] = next_seq - 1
        else:
            self._seq_by_model[model_id] = 0
        for key in [k for k in self._seq_cache if k[0] == model_id]:
            del self._seq_cache[key]

    @staticmethod
    def _extract_next_seq_from_body(raw_body: bytes) -> int | None:
        if not raw_body:
            return None
        try:
            parsed = _loads_strict_json(raw_body)
        except (ValueError, UnicodeDecodeError):
            return None
        if isinstance(parsed, Mapping):
            val = _parse_optional_int(parsed.get("next_seq"))
            if val is not None and val >= 1:
                return val
        return None

    @staticmethod
    def _extract_model_id_from_path(path: str) -> str | None:
        """Extract ``model_id`` strictly from REST path (F3: never from JSON payload)."""
        route = urllib.parse.urlsplit(path).path
        m_act = _MODEL_ACTION_RE.fullmatch(route)
        if m_act:
            return urllib.parse.unquote(m_act.group(1))
        m_item = _MODEL_ITEM_RE.fullmatch(route)
        if m_item:
            return urllib.parse.unquote(m_item.group(1))
        return None

    def _compute_relay_timeouts(self, wire_budget_s: float) -> tuple[float, float]:
        relay_timeout_s = max(MIN_RELAY_TIMEOUT_S, min(MAX_RELAY_TIMEOUT_S, wire_budget_s))
        effective_margin_s = min(self.config.http_timeout_margin_s, max(1.0, relay_timeout_s))
        return relay_timeout_s, relay_timeout_s + effective_margin_s

    @staticmethod
    def _remaining_wire_budget(deadline: float, caller_timeout_s: float) -> float:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise SessionTransportError(
                f"Request timed out after {caller_timeout_s}s waiting before send",
                code="timeout",
                http_status=504,
            )
        return max(0.05, remaining)

    def _reconcile_auto_seq_response(
        self,
        *,
        model_id: str,
        rpc_method: str | None,
        idempotency_key: str,
        seq_val: int,
        assigned_new: bool,
        final_status: int,
        final_body: bytes,
        conflict: SessionConflictError | None,
    ) -> None:
        """Update per-model auto_sequence state from a definite HTTP response (caller holds lock)."""
        if 200 <= final_status < 300:
            if rpc_method == "load_state":
                self._reset_model_seq(model_id, self._extract_next_seq_from_body(final_body))
            return
        if (
            final_status == 409
            and isinstance(conflict, SessionSequenceError)
            and conflict.expected_seq is not None
            and conflict.expected_seq >= 1
        ):
            self._resync_model_seq(model_id, conflict.expected_seq)
            return
        # F4: Definite 4xx never advanced server next_seq -> roll back if latest; keep on 5xx!
        if 400 <= final_status < 500 and assigned_new:
            self._rollback_model_seq(model_id, idempotency_key, seq_val)

    def request(
        self,
        method: str,
        path: str,
        payload: bytes | Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float = 60.0,
    ) -> tuple[int, bytes]:
        """Send one service request matching ``nlop.service.client.ServiceTransport``."""
        if self._closed:
            raise SessionTransportError("PropagatorSessionTransport is closed")
        http_method = method.upper().strip()

        if self._lease is None:
            if not self._auto_open:
                raise SessionTransportError("Session not opened; call open() first")
            self.open()
        assert self._lease is not None
        lease = self._lease

        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(float(timeout))
            or float(timeout) <= 0
        ):
            raise SessionTransportError("timeout must be finite and positive", http_status=400)
        caller_timeout_s = float(timeout)
        # F7b: Single monotonic deadline covering lock wait + wire send.
        deadline = time.monotonic() + caller_timeout_s

        # Determine RPC method early for strict mutating-key & fencing validation (B3/N2).
        is_direct = bool(self.config.direct_uds_path or self.config.direct_url)
        rpc_method: str | None = None
        mapped_payload: dict[str, Any] = {}
        raw_direct_body: bytes | None = None

        if is_direct:
            try:
                rpc_method, mapped_payload = map_rest_to_rpc(http_method, path, None)
            except SessionTransportError:
                rpc_method = None
                mapped_payload = {}
            is_mutating = (
                rpc_method in MUTATING_RPC_METHODS
                if rpc_method is not None
                else http_method in ("POST", "PUT", "PATCH", "DELETE")
            )
            if payload is None:
                raw_direct_body = None
            elif isinstance(payload, (bytes, bytearray)):
                raw_direct_body = bytes(payload)
            else:
                raw_direct_body = _dumps_strict_json(dict(payload))
        else:
            if self._client is None:
                raise SessionTransportError("PropagatorClient is required for session RPC relay")
            payload_dict: dict[str, Any] = {}
            if payload is not None:
                if isinstance(payload, Mapping):
                    payload_dict = dict(payload)
                elif isinstance(payload, (bytes, bytearray)):
                    if payload:
                        try:
                            decoded_obj = _loads_strict_json(bytes(payload))
                        except (ValueError, UnicodeDecodeError) as exc:
                            raise SessionTransportError(
                                f"Session RPC payload must be strict JSON: {exc}",
                                code="invalid_request",
                                http_status=400,
                            ) from exc
                        if not isinstance(decoded_obj, dict):
                            raise SessionTransportError(
                                "Session RPC JSON payload must be an object",
                                code="invalid_request",
                                http_status=400,
                            )
                        payload_dict = decoded_obj
                else:
                    raise SessionTransportError(
                        f"Unsupported payload type: {type(payload).__name__}",
                        code="invalid_request",
                        http_status=400,
                    )
            rpc_method, mapped_payload = map_rest_to_rpc(http_method, path, payload_dict)
            is_mutating = rpc_method in MUTATING_RPC_METHODS

        # F2: Never self-fence in direct mode; in relay mode only block while fenced on THIS pair!
        if not is_direct and self.is_fenced and is_mutating:
            if self.config.raise_on_409:
                raise SessionLeaseFencedError(
                    "Refusing mutating RPC on a fenced/stale Propagator session lease"
                )
            return 409, _dumps_strict_json(
                {
                    "error": "lease_fenced",
                    "code": "lease_fenced",
                    "message": "Refusing mutating RPC on a fenced/stale Propagator session lease",
                }
            )

        req_headers = dict(headers or {})
        if is_direct:
            # F1: Direct mode ONLY forwards X-Nlop-Lease-Id / X-Nlop-Fencing-Token when explicitly
            # configured by caller or present in request headers (never invents "local-fence"!).
            if lease.lease_id is not None and not _header_has_ci(req_headers, "X-Nlop-Lease-Id"):
                req_headers["X-Nlop-Lease-Id"] = lease.lease_id
            if lease.fencing_token is not None and not _header_has_ci(
                req_headers, "X-Nlop-Fencing-Token"
            ):
                req_headers["X-Nlop-Fencing-Token"] = lease.fencing_token
        else:
            # B1: In relay mode, strip any caller-supplied lease/fencing headers (case-insensitive)
            # so conflicting local headers never cause 400/409 on the relay. PropagatorClient
            # attaches X-Nlop-Lease-Id + X-NLProp-Fencing-Token + body expected_fencing_token.
            for k in list(req_headers):
                if k.lower() in (
                    "x-nlop-lease-id",
                    "x-nlop-fencing-token",
                    "x-nlprop-lease-id",
                    "x-nlprop-fencing-token",
                ):
                    del req_headers[k]

        # B3/N2/F5: Mutating RPCs REQUIRE a caller-supplied key; fence_lease auto-mints a fresh
        # uuid4 key when caller omits one so repeated revokes after un-revoke are never deduped.
        caller_idem = (
            _header_get_ci(req_headers, "X-Nlop-Idempotency-Key")
            or _header_get_ci(req_headers, "Idempotency-Key")
        )
        caller_req_id = _header_get_ci(req_headers, "X-Request-Id")
        if is_mutating:
            if not caller_idem and not caller_req_id:
                raise MissingIdempotencyKeyError(
                    f"Mutating RPC {rpc_method or path!r} requires a caller-supplied "
                    "X-Nlop-Idempotency-Key, Idempotency-Key, or X-Request-Id header"
                )
            idempotency_key = caller_idem or caller_req_id
            request_id = caller_req_id or caller_idem
            assert idempotency_key is not None and request_id is not None
        elif rpc_method in EXEMPT_IDEMPOTENCY_RPC_METHODS:
            auto_fence_key = f"fence-{uuid.uuid4().hex}"
            idempotency_key = caller_idem or caller_req_id or auto_fence_key
            request_id = caller_req_id or caller_idem or auto_fence_key
        else:
            auto_key = uuid.uuid4().hex
            idempotency_key = caller_idem or caller_req_id or auto_key
            request_id = caller_req_id or caller_idem or auto_key

        if not _header_has_ci(req_headers, "X-Nlop-Idempotency-Key"):
            req_headers["X-Nlop-Idempotency-Key"] = idempotency_key
        if not _header_has_ci(req_headers, "Idempotency-Key"):
            req_headers["Idempotency-Key"] = idempotency_key
        if not _header_has_ci(req_headers, "X-Request-Id"):
            req_headers["X-Request-Id"] = request_id

        # F3: Extract model_id strictly from REST path; sequence ONLY SEQUENCED_RPC_METHODS!
        model_id = self._extract_model_id_from_path(path)
        use_auto_seq = (
            self.config.auto_sequence
            and rpc_method in SEQUENCED_RPC_METHODS
            and model_id is not None
            and not _header_has_ci(req_headers, "X-Nlop-Seq")
        )

        # Direct UDS or direct loopback fallback path.
        if is_direct:
            if raw_direct_body is not None and isinstance(payload, Mapping):
                req_headers.setdefault("Content-Type", "application/json; charset=utf-8")

            def _do_direct_send(wire_timeout_s: float) -> tuple[int, dict[str, str], bytes]:
                if self.config.direct_uds_path:
                    return self._send_direct_uds(
                        http_method, path, raw_direct_body, req_headers, wire_timeout_s
                    )
                return self._send_direct_loopback(
                    http_method, path, raw_direct_body, req_headers, wire_timeout_s
                )

            if use_auto_seq:
                assert model_id is not None
                model_lock = self._get_model_lock(model_id)
                wait_s = deadline - time.monotonic()
                if wait_s <= 0 or not model_lock.acquire(timeout=wait_s):
                    raise SessionTransportError(
                        f"Timed out after {caller_timeout_s}s waiting for per-model lock on {model_id!r}",
                        code="timeout",
                        http_status=504,
                    )
                try:
                    wire_budget_s = self._remaining_wire_budget(deadline, caller_timeout_s)
                    seq_val, assigned_new = self._assign_model_seq(model_id, idempotency_key)
                    req_headers["X-Nlop-Seq"] = str(seq_val)
                    try:
                        status, resp_hdrs, resp_body = _do_direct_send(wire_budget_s)
                    except (PropagatorPolicyError, ValueError, TypeError):
                        if assigned_new:
                            self._rollback_model_seq(model_id, idempotency_key, seq_val)
                        raise
                    conflict = (
                        self._classify_409(
                            resp_body, resp_hdrs, is_direct=True, active_lease=lease
                        )
                        if status == 409
                        else None
                    )
                    self._reconcile_auto_seq_response(
                        model_id=model_id,
                        rpc_method=rpc_method,
                        idempotency_key=idempotency_key,
                        seq_val=seq_val,
                        assigned_new=assigned_new,
                        final_status=status,
                        final_body=resp_body,
                        conflict=conflict,
                    )
                finally:
                    model_lock.release()
                if conflict is not None:
                    if self.config.raise_on_409:
                        raise conflict
                    return 409, resp_body
                return status, resp_body

            wire_budget_s = self._remaining_wire_budget(deadline, caller_timeout_s)
            status, resp_hdrs, resp_body = _do_direct_send(wire_budget_s)
            if (
                self.config.auto_sequence
                and model_id is not None
                and 200 <= status < 300
                and rpc_method in ("load_state", "close_model")
            ):
                with self._get_model_lock(model_id):
                    if rpc_method == "load_state":
                        self._reset_model_seq(
                            model_id, self._extract_next_seq_from_body(resp_body)
                        )
                    else:
                        self._reset_model_seq(model_id)
            if status == 409:
                conflict = self._classify_409(
                    resp_body, resp_hdrs, is_direct=True, active_lease=lease
                )
                if self.config.raise_on_409:
                    raise conflict
                return 409, resp_body
            return status, resp_body

        # Control-plane / lab-relay RPC path: POST /v1/sessions/{session_id}/rpc
        assert self._client is not None
        assert rpc_method is not None

        # Pre-send checks & blob spilling run BEFORE acquiring any lock or assigning seq (B4)!
        relay_base = self._resolve_relay_base_url(lease.relay_url)
        spilled_payload, blob_refs = _spill_payload_fields(
            mapped_payload,
            threshold_bytes=self.config.blob_spill_threshold_bytes,
            upload_fn=lambda data: self._client.upload_blob(  # type: ignore[union-attr]
                data,
                classification=self.config.data_classification,
                allow_restricted=self.config.allow_restricted,
            ),
        )
        if blob_refs:
            req_headers["X-Nlop-Blob-Refs"] = ",".join(sorted(blob_refs.values()))

        def _do_relay_send(wire_budget_s: float) -> Any:
            relay_timeout_s, http_timeout_s = self._compute_relay_timeouts(wire_budget_s)
            return self._client.session_rpc(  # type: ignore[union-attr]
                lease.session_id,
                rpc_method=rpc_method,
                payload=spilled_payload,
                request_id=request_id,
                idempotency_key=idempotency_key,
                lease_id=lease.lease_id,
                fencing_token=lease.fencing_token,
                blob_refs=blob_refs or None,
                headers=req_headers,
                timeout_s=relay_timeout_s,
                http_timeout_s=http_timeout_s,
                relay_base_url=relay_base,
            )

        # N3/N5/F3/F4/F7b: Per-model lock ONLY for SEQUENCED_RPC_METHODS with auto_sequence=True!
        if use_auto_seq:
            assert model_id is not None
            model_lock = self._get_model_lock(model_id)
            wait_s = deadline - time.monotonic()
            if wait_s <= 0 or not model_lock.acquire(timeout=wait_s):
                raise SessionTransportError(
                    f"Timed out after {caller_timeout_s}s waiting for per-model lock on {model_id!r}",
                    code="timeout",
                    http_status=504,
                )
            try:
                wire_budget_s = self._remaining_wire_budget(deadline, caller_timeout_s)
                seq_val, assigned_new = self._assign_model_seq(model_id, idempotency_key)
                req_headers["X-Nlop-Seq"] = str(seq_val)
                try:
                    resp = _do_relay_send(wire_budget_s)
                except (PropagatorPolicyError, PropagatorAuthError, ValueError, TypeError):
                    if assigned_new:
                        self._rollback_model_seq(model_id, idempotency_key, seq_val)
                    raise
                if resp.status == 409:
                    final_status, final_body = 409, resp.body
                else:
                    final_status, final_body = self._resolve_result_ref_if_present(
                        resp.status, resp.body, lease.session_id
                    )
                conflict = (
                    self._classify_409(
                        final_body, resp.headers, is_direct=False, active_lease=lease
                    )
                    if final_status == 409
                    else None
                )
                self._reconcile_auto_seq_response(
                    model_id=model_id,
                    rpc_method=rpc_method,
                    idempotency_key=idempotency_key,
                    seq_val=seq_val,
                    assigned_new=assigned_new,
                    final_status=final_status,
                    final_body=final_body,
                    conflict=conflict,
                )
            finally:
                model_lock.release()
            if conflict is not None:
                if self.config.raise_on_409:
                    raise conflict
                return 409, final_body
            return final_status, final_body

        wire_budget_s = self._remaining_wire_budget(deadline, caller_timeout_s)
        resp = _do_relay_send(wire_budget_s)

        # Detect HTTP 409 from either the relay/gateway OR unwrapped inner status.
        if resp.status == 409:
            conflict = self._classify_409(
                resp.body, resp.headers, is_direct=False, active_lease=lease
            )
            if self.config.raise_on_409:
                raise conflict
            return 409, resp.body

        final_status, final_body = self._resolve_result_ref_if_present(
            resp.status, resp.body, lease.session_id
        )
        if final_status == 409:
            conflict = self._classify_409(
                final_body, resp.headers, is_direct=False, active_lease=lease
            )
            if self.config.raise_on_409:
                raise conflict
            return 409, final_body
        if (
            self.config.auto_sequence
            and model_id is not None
            and 200 <= final_status < 300
            and rpc_method in ("load_state", "close_model")
        ):
            with self._get_model_lock(model_id):
                if rpc_method == "load_state":
                    self._reset_model_seq(
                        model_id, self._extract_next_seq_from_body(final_body)
                    )
                else:
                    self._reset_model_seq(model_id)
        return final_status, final_body
