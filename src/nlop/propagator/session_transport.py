"""Propagator session-lease transport compatible with ``nlop.service.client.ServiceTransport``."""

from __future__ import annotations

import base64
import http.client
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
    PropagatorClient,
    PropagatorError,
    PropagatorPolicyError,
    _dumps_strict_json,
    _loads_strict_json,
    is_same_origin,
    ro_cache_mount_path,
    scrub_secrets,
    validate_data_classification,
    validate_env_mapping,
    validate_relative_posix_path,
)
from nlop.rewards.protocol import is_loopback_host

DEFAULT_MAX_RPC_BODY_BYTES = 1_048_576  # 1 MiB
_BLOB_REF_RE = re.compile(r"^blob://(sha256:[0-9a-f]{64})$")

# RESTful nlop-service-v1 routes -> Propagator P1 session RPC method names.
_EXACT_REST_ROUTES: dict[tuple[str, str], str] = {
    ("GET", "/v1/health"): "health",
    ("GET", "/v1/capabilities"): "capabilities",
    ("POST", "/v1/lease/fence"): "fence_lease",
    ("POST", "/v1/models"): "create_model",
    ("POST", "/v1/samplers"): "create_sampler",
    ("GET", "/v1/checkpoints"): "list_checkpoints",
}

_MODEL_ACTION_RE = re.compile(
    r"^/v1/models/([^/]+)/(forward|forward_backward|optim_step|save_state|load_state|save_weights_for_sampler)$"
)
_MODEL_DELETE_RE = re.compile(r"^/v1/models/([^/]+)$")
_SAMPLER_ACTION_RE = re.compile(r"^/v1/samplers/([^/]+)/(sample|compute_logprobs)$")
_SAMPLER_DELETE_RE = re.compile(r"^/v1/samplers/([^/]+)$")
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
        response_body: bytes = b"",
        details: Mapping[str, Any] | None = None,
    ) -> None:
        self.expected_epoch = expected_epoch
        self.observed_epoch = observed_epoch
        super().__init__(
            message,
            code="session_epoch_changed",
            response_body=response_body,
            details=details,
        )


class SessionSequenceError(SessionConflictError):
    """Raised on HTTP 409 ``sequence_out_of_order`` (never retried blindly)."""

    def __init__(
        self,
        message: str,
        *,
        expected_seq: int | None = None,
        observed_seq: int | None = None,
        response_body: bytes = b"",
        details: Mapping[str, Any] | None = None,
    ) -> None:
        self.expected_seq = expected_seq
        self.observed_seq = observed_seq
        super().__init__(
            message,
            code="sequence_out_of_order",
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
        m_model_del = _MODEL_DELETE_RE.fullmatch(route)
        if m_model_del:
            body.setdefault("model_id", urllib.parse.unquote(m_model_del.group(1)))
            return "close_model", body
        m_sampler_del = _SAMPLER_DELETE_RE.fullmatch(route)
        if m_sampler_del:
            body.setdefault("sampler_id", urllib.parse.unquote(m_sampler_del.group(1)))
            return "close_sampler", body
    elif method == "GET":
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
    allow_restricted: bool = False
    use_jobs_endpoint: bool = False
    lab_relay_url: str | None = None
    session_id: str | None = None
    lease_id: str | None = None
    fencing_token: str | None = None
    session_epoch: int | None = None
    direct_uds_path: str | None = None
    direct_url: str | None = None
    raise_on_409: bool = True
    auto_sequence: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.base_model, str) or not self.base_model.strip():
            raise PropagatorPolicyError("base_model must be a non-empty string")
        if not isinstance(self.image, str) or not self.image.strip():
            raise PropagatorPolicyError("image must be a non-empty string")
        validate_data_classification(
            self.data_classification,
            self.trust_zone,
            self.backend_kind,
            allow_restricted=self.allow_restricted,
        )
        validate_env_mapping(self.env, reject_secrets=True)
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
    lease_id: str
    fencing_token: str
    session_epoch: int | None = None
    relay_url: str | None = None
    state: str = "running"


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
        self._lease: PropagatorSessionLease | None = None
        self._owns_session = False
        self._closed = False
        self._fenced = False
        self._last_conflict_code: str | None = None
        self._seq_counter = 0

        if config.session_id and config.lease_id and config.fencing_token:
            self._lease = PropagatorSessionLease(
                session_id=config.session_id,
                job_id=config.session_id,
                lease_id=config.lease_id,
                fencing_token=config.fencing_token,
                session_epoch=config.session_epoch,
                relay_url=config.lab_relay_url,
            )
        elif (config.direct_uds_path or config.direct_url) and client is None:
            self._lease = PropagatorSessionLease(
                session_id=config.session_id or "direct-local",
                job_id=None,
                lease_id=config.lease_id or "local-lease",
                fencing_token=config.fencing_token or "local-fence",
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
    def is_fenced(self) -> bool:
        return self._fenced

    @property
    def last_conflict_code(self) -> str | None:
        return self._last_conflict_code

    def build_session_spec(self) -> dict[str, Any]:
        """Build the Propagator ``mode='session'`` creation spec."""
        cfg = self.config
        env = validate_env_mapping(
            {
                **dict(cfg.env),
                "NLOP_BASE_MODEL": cfg.base_model,
            },
            reject_secrets=True,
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
                self._lease = PropagatorSessionLease(
                    session_id=self.config.session_id or "direct-local",
                    job_id=None,
                    lease_id=self.config.lease_id or "local-lease",
                    fencing_token=self.config.fencing_token or "local-fence",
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
                )
                sid = str(created.get("session_id") or created.get("job_id") or "")
                if not sid:
                    raise SessionTransportError(
                        "Propagator session creation response missing session_id/job_id",
                        http_status=502,
                    )
                self._owns_session = True

            lease = self._wait_for_session_ready(sid)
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
            epoch = _parse_optional_int(
                status.get("session_epoch")
                if status.get("session_epoch") is not None
                else status.get("epoch", sess_meta.get("session_epoch"))
            )

            if state in ("running", "ready") and active_lease_id and fencing_token:
                resolved_relay = self._resolve_relay_base_url(
                    str(relay_url) if isinstance(relay_url, str) and relay_url.strip() else None
                )
                return PropagatorSessionLease(
                    session_id=session_id,
                    job_id=str(status.get("job_id") or session_id),
                    lease_id=str(active_lease_id),
                    fencing_token=str(fencing_token),
                    session_epoch=epoch if epoch is not None else self.config.session_epoch,
                    relay_url=resolved_relay,
                    state=state,
                )

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if self._owns_session:
                    try:
                        self._cancel_session_best_effort(session_id)
                    except Exception:  # noqa: BLE001
                        pass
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
        self.close()

    def close(self) -> None:
        """Idempotently cancel and release the owned Propagator session lease."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            lease = self._lease
            owns = self._owns_session
        if owns and self._cancel_on_close and lease is not None and self._client is not None:
            self._cancel_session_best_effort(lease.session_id)

    def _classify_409(
        self,
        body: bytes,
        resp_headers: Mapping[str, str],
    ) -> SessionConflictError:
        parsed: dict[str, Any] = {}
        if body:
            try:
                raw = _loads_strict_json(body)
                if isinstance(raw, dict):
                    parsed = raw
            except (ValueError, UnicodeDecodeError):
                pass

        raw_code = str(parsed.get("code") or parsed.get("error") or "").strip().lower()
        msg = str(
            parsed.get("message")
            or parsed.get("detail")
            or parsed.get("error")
            or f"HTTP 409 conflict ({raw_code or 'conflict'})"
        )
        msg = scrub_secrets(msg)

        if raw_code == "session_epoch_changed" or "epoch" in raw_code:
            self._fenced = True
            self._last_conflict_code = "session_epoch_changed"
            return SessionEpochChangedError(
                msg,
                expected_epoch=_parse_optional_int(parsed.get("expected_epoch")),
                observed_epoch=_parse_optional_int(parsed.get("observed_epoch")),
                response_body=body,
                details=parsed,
            )

        if raw_code == "sequence_out_of_order" or "sequence" in raw_code or "seq" == raw_code:
            self._last_conflict_code = "sequence_out_of_order"
            return SessionSequenceError(
                msg,
                expected_seq=_parse_optional_int(parsed.get("expected_seq")),
                observed_seq=_parse_optional_int(parsed.get("observed_seq")),
                response_body=body,
                details=parsed,
            )

        is_fence = (
            raw_code in ("lease_fenced", "fencing_conflict", "stale_lease", "lease_revoked")
            or str(_header_get_ci(resp_headers, "x-nlop-lease-fenced") or "").lower() == "true"
            or "fence" in raw_code
            or "lease" in raw_code
            or "fence" in msg.lower()
            or "lease" in msg.lower()
        )
        if is_fence:
            self._fenced = True
            self._last_conflict_code = "lease_fenced"
            return SessionLeaseFencedError(msg, response_body=body, details=parsed)

        self._last_conflict_code = raw_code or "conflict"
        return SessionConflictError(
            msg,
            code=self._last_conflict_code,
            response_body=body,
            details=parsed,
        )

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

        # Handle both direct {"result_ref": "blob://sha256:..."} and RPC envelope
        # {"status": 200, "result_ref": "..."} or {"status": 200, "result": {"result_ref": "..."}}
        inner_status = status
        inner_obj: Any = parsed
        if "status" in parsed and isinstance(parsed["status"], int) and not isinstance(
            parsed["status"], bool
        ):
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
        if self._fenced and http_method in ("POST", "PUT", "PATCH", "DELETE"):
            raise SessionLeaseFencedError(
                "Refusing mutating RPC on a fenced/stale Propagator session lease"
            )

        if self._lease is None:
            if not self._auto_open:
                raise SessionTransportError("Session not opened; call open() first")
            self.open()
        assert self._lease is not None
        lease = self._lease

        req_headers = dict(headers or {})
        if not _header_has_ci(req_headers, "X-Nlop-Lease-Id"):
            req_headers["X-Nlop-Lease-Id"] = lease.lease_id
        if not _header_has_ci(req_headers, "X-Nlop-Fencing-Token"):
            req_headers["X-Nlop-Fencing-Token"] = lease.fencing_token

        idempotency_key = (
            _header_get_ci(req_headers, "X-Nlop-Idempotency-Key")
            or _header_get_ci(req_headers, "Idempotency-Key")
        )
        if not idempotency_key:
            idempotency_key = uuid.uuid4().hex
        if not _header_has_ci(req_headers, "X-Nlop-Idempotency-Key"):
            req_headers["X-Nlop-Idempotency-Key"] = idempotency_key
        if not _header_has_ci(req_headers, "Idempotency-Key"):
            req_headers["Idempotency-Key"] = idempotency_key

        request_id = _header_get_ci(req_headers, "X-Request-Id") or uuid.uuid4().hex
        if not _header_has_ci(req_headers, "X-Request-Id"):
            req_headers["X-Request-Id"] = request_id

        if not _header_has_ci(req_headers, "X-Nlop-Session-Epoch") and lease.session_epoch is not None:
            req_headers["X-Nlop-Session-Epoch"] = str(lease.session_epoch)

        if not _header_has_ci(req_headers, "X-Nlop-Seq") and self.config.auto_sequence:
            with self._lock:
                self._seq_counter += 1
                req_headers["X-Nlop-Seq"] = str(self._seq_counter)

        # Direct UDS or direct loopback fallback path.
        if self.config.direct_uds_path or self.config.direct_url:
            raw_body: bytes | None
            if payload is None:
                raw_body = None
            elif isinstance(payload, (bytes, bytearray)):
                raw_body = bytes(payload)
            else:
                raw_body = _dumps_strict_json(dict(payload))
                req_headers.setdefault("Content-Type", "application/json; charset=utf-8")

            if self.config.direct_uds_path:
                status, resp_hdrs, resp_body = self._send_direct_uds(
                    http_method, path, raw_body, req_headers, timeout
                )
            else:
                status, resp_hdrs, resp_body = self._send_direct_loopback(
                    http_method, path, raw_body, req_headers, timeout
                )
            if status == 409:
                conflict = self._classify_409(resp_body, resp_hdrs)
                if self.config.raise_on_409:
                    raise conflict
                return 409, resp_body
            return status, resp_body

        # Control-plane / lab-relay RPC path: POST /v1/sessions/{session_id}/rpc
        if self._client is None:
            raise SessionTransportError("PropagatorClient is required for session RPC relay")

        # Enforce data-classification relay guard at request time too.
        relay_base = self._resolve_relay_base_url(lease.relay_url)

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

        # Forward X-Nlop-Seq and X-Nlop-Session-Epoch cleanly in headers (and validate).
        blob_refs: dict[str, str] = {}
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

        resp = self._client.session_rpc(
            lease.session_id,
            rpc_method=rpc_method,
            payload=spilled_payload,
            request_id=request_id,
            idempotency_key=idempotency_key,
            blob_refs=blob_refs or None,
            headers=req_headers,
            timeout_s=timeout,
            relay_base_url=relay_base,
        )

        # Detect HTTP 409 from either the relay/gateway OR unwrapped inner status.
        if resp.status == 409:
            conflict = self._classify_409(resp.body, resp.headers)
            if self.config.raise_on_409:
                raise conflict
            return 409, resp.body

        final_status, final_body = self._resolve_result_ref_if_present(
            resp.status, resp.body, lease.session_id
        )
        if final_status == 409:
            conflict = self._classify_409(final_body, resp.headers)
            if self.config.raise_on_409:
                raise conflict
            return 409, final_body
        return final_status, final_body
