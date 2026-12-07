"""Fail-closed reward backend clients: HTTP, atomic spool, and in-process."""

from __future__ import annotations

import argparse
import errno
import http.client
import math
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nlop.rewards.protocol import (
    DEFAULT_MAX_REQUEST_BYTES,
    FAULT_POLICY_ABORT_NEVER_ZERO,
    ControlProbe,
    RewardBackend,
    RewardBatchResult,
    RewardCandidate,
    RewardConfigError,
    RewardMeasurementFault,
    RewardRequestError,
    RewardSessionError,
    RewardSourceError,
    dump_strict_json,
    is_loopback_host,
    is_safe_id,
    is_sha256_hex,
    normalize_close_session_request,
    normalize_open_session_request,
    normalize_score_request,
    normalize_tool_request,
    normalize_tool_response,
    parse_strict_json,
    validate_response,
)
from nlop.rewards.server import RewardServer
from nlop.telemetry import atomic_write_json, rename_exclusive

RewardHttpTransport = Callable[[str, str, dict[str, str], bytes | None, float], tuple[int, bytes]]


@dataclass(frozen=True)
class RewardClientConfig:
    """Configuration for :class:`RewardHTTPClient`."""

    base_url: str = "http://127.0.0.1:8787"
    auth_token: str | None = None
    timeout_seconds: float = 60.0
    allow_non_loopback: bool = False
    expected_evaluator_identity: str | None = None
    score_path: str = "/score"

    def __post_init__(self) -> None:
        parsed = urllib.parse.urlparse(self.base_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise RewardConfigError(f"Invalid reward server URL: {self.base_url!r}")
        if not self.allow_non_loopback and not is_loopback_host(parsed.hostname):
            raise RewardConfigError(
                f"Refusing non-loopback reward server URL {self.base_url!r} without "
                "allow_non_loopback=True"
            )
        if (
            isinstance(self.timeout_seconds, bool)
            or not isinstance(self.timeout_seconds, (int, float))
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise RewardConfigError("timeout_seconds must be finite and positive")
        if self.auth_token is not None and (
            not isinstance(self.auth_token, str) or not self.auth_token
        ):
            raise RewardConfigError("auth_token must be a non-empty string when provided")
        if self.expected_evaluator_identity is not None and not is_sha256_hex(
            self.expected_evaluator_identity
        ):
            raise RewardConfigError(
                "expected_evaluator_identity must be a 64-character lowercase SHA-256 hex digest"
            )
        if not isinstance(self.score_path, str) or not self.score_path.startswith("/"):
            raise RewardConfigError("score_path must start with '/'")

    @property
    def normalized_base_url(self) -> str:
        return self.base_url.rstrip("/")


def _default_http_transport(
    method: str,
    url: str,
    headers: dict[str, str],
    body: bytes | None,
    timeout: float,
) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), resp.read()
    except urllib.error.HTTPError as exc:
        raw = exc.read() if exc.fp is not None else b""
        return int(exc.code), raw
    except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as exc:
        raise RewardMeasurementFault(
            "transport",
            f"RewardServer unreachable at {url}: {exc}",
            details={"url": url},
        ) from exc


class _IdentityPinMixin:
    def _init_pin(self, expected_evaluator_identity: str | None) -> None:
        if expected_evaluator_identity is not None and not is_sha256_hex(
            expected_evaluator_identity
        ):
            raise RewardConfigError(
                "expected_evaluator_identity must be a 64-character lowercase SHA-256 hex digest"
            )
        self._pin_lock = threading.Lock()
        self._pinned_evaluator_identity: str | None = expected_evaluator_identity

    @property
    def pinned_evaluator_identity(self) -> str | None:
        with self._pin_lock:
            return self._pinned_evaluator_identity

    def _pin_identity(self, identity: Any) -> str:
        if not is_sha256_hex(identity):
            raise RewardSourceError(
                f"evaluator_identity must be a 64-hex SHA-256 digest, got {identity!r}"
            )
        with self._pin_lock:
            if (
                self._pinned_evaluator_identity is not None
                and self._pinned_evaluator_identity != identity
            ):
                raise RewardSourceError(
                    f"Evaluator identity drifted mid-run: expected "
                    f"{self._pinned_evaluator_identity}, got {identity}"
                )
            self._pinned_evaluator_identity = identity
            return identity


class RewardHTTPClient(_IdentityPinMixin):
    """Fail-closed HTTP client implementing :class:`RewardBackend`."""

    def __init__(
        self,
        config: RewardClientConfig | str | None = None,
        *,
        auth_token: str | None = None,
        timeout_seconds: float = 60.0,
        allow_non_loopback: bool = False,
        expected_evaluator_identity: str | None = None,
        score_path: str = "/score",
        transport: RewardHttpTransport | None = None,
    ) -> None:
        if isinstance(config, RewardClientConfig):
            self.config = config
        else:
            self.config = RewardClientConfig(
                base_url=config if isinstance(config, str) else "http://127.0.0.1:8787",
                auth_token=auth_token,
                timeout_seconds=timeout_seconds,
                allow_non_loopback=allow_non_loopback,
                expected_evaluator_identity=expected_evaluator_identity,
                score_path=score_path,
            )
        self._transport = transport or _default_http_transport
        self._init_pin(self.config.expected_evaluator_identity)

    def _headers(self, has_body: bool) -> dict[str, str]:
        headers: dict[str, str] = {}
        if has_body:
            headers["Content-Type"] = "application/json; charset=utf-8"
        if self.config.auth_token:
            headers["Authorization"] = f"Bearer {self.config.auth_token}"
        return headers

    def _call(
        self,
        method: str,
        path: str,
        payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = f"{self.config.normalized_base_url}{path}"
        body = dump_strict_json(payload) if payload is not None else None
        status, raw = self._transport(
            method,
            url,
            self._headers(body is not None),
            body,
            self.config.timeout_seconds,
        )

        try:
            data = parse_strict_json(raw)
        except RewardRequestError as exc:
            raise RewardMeasurementFault(
                "protocol",
                f"RewardServer returned invalid strict JSON (HTTP {status}): {exc}",
                http_status=status,
            ) from exc

        if status == 200:
            if not isinstance(data, dict):
                raise RewardMeasurementFault(
                    "protocol",
                    "RewardServer returned non-object JSON",
                    http_status=status,
                )
            return data

        err_kind = data.get("error") if isinstance(data, Mapping) else "unknown"
        msg = (
            str(data.get("message"))
            if isinstance(data, Mapping) and "message" in data
            else raw.decode("utf-8", errors="replace")[:300]
        )
        if status in (400, 411, 413):
            raise RewardRequestError(f"Reward request rejected (HTTP {status}): {msg}")
        if status == 410 or (status == 404 and str(err_kind).startswith("session_")):
            sid = data.get("session_id") if isinstance(data, Mapping) else None
            raise RewardSessionError(
                f"RewardServer session error (HTTP {status}): {msg}",
                http_status=status,
                kind=str(err_kind),
                session_id=sid if isinstance(sid, str) else None,
            )
        if status in (401, 403):
            raise RewardSourceError(f"RewardServer authentication failed (HTTP {status}): {msg}")
        if status == 503 or err_kind == "measurement":
            details = data.get("details") if isinstance(data, Mapping) else None
            kind = data.get("kind", "measurement") if isinstance(data, Mapping) else "measurement"
            raise RewardMeasurementFault(
                str(kind),
                f"RewardServer measurement/control fault (HTTP {status}): {msg}",
                details=details if isinstance(details, Mapping) else None,
                http_status=status,
            )
        if status == 500 or err_kind == "source":
            raise RewardSourceError(f"RewardServer source/identity fault (HTTP {status}): {msg}")
        raise RewardMeasurementFault(
            str(err_kind),
            f"RewardServer failed (HTTP {status}): {msg}",
            http_status=status,
        )

    def health(self, *, pin_identity: bool = True) -> dict[str, Any]:
        data = self._call("GET", "/health")
        identity = data.get("evaluator_identity")
        if pin_identity:
            self._pin_identity(identity)
        elif not is_sha256_hex(identity):
            raise RewardSourceError(
                f"Health response evaluator_identity must be 64-hex SHA-256, got {identity!r}"
            )
        return data

    def score_request(self, request: Mapping[str, Any]) -> RewardBatchResult:
        req = normalize_score_request(request, require_digest=False)
        raw = self._call("POST", self.config.score_path, req)
        batch = validate_response(req, raw)
        self._pin_identity(batch.evaluator_identity)
        return batch

    def score_batch(
        self,
        items: Sequence[RewardCandidate | Mapping[str, Any]],
        *,
        request_id: str | None = None,
        batch_id: str | None = None,
        task_id: str | None = None,
        step: int | None = None,
        policy_version: int | None = None,
        session_id: str | None = None,
    ) -> RewardBatchResult:
        payload: dict[str, Any] = {"candidates": list(items)}
        if request_id is not None:
            payload["request_id"] = request_id
        if batch_id is not None:
            payload["batch_id"] = batch_id
        if task_id is not None:
            payload["task_id"] = task_id
        if step is not None:
            payload["step"] = step
        if policy_version is not None:
            payload["policy_version"] = policy_version
        if session_id is not None:
            payload["session_id"] = session_id
        return self.score_request(payload)

    def open_session(
        self,
        *,
        session_id: str | None = None,
        task_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        ttl_seconds: float | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if session_id is not None:
            payload["session_id"] = session_id
        if task_id is not None:
            payload["task_id"] = task_id
        if metadata is not None:
            payload["metadata"] = dict(metadata)
        if ttl_seconds is not None:
            payload["ttl_seconds"] = ttl_seconds
        req = normalize_open_session_request(payload)
        return self._call("POST", "/open_session", req)

    def close_session(self, session_id: str) -> dict[str, Any]:
        req = normalize_close_session_request({"session_id": session_id})
        return self._call("POST", "/close_session", req)

    def execute_tool(
        self,
        *,
        tool_name: str,
        args: Mapping[str, Any] | None = None,
        task_id: str,
        turn: int = 0,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "tool_name": tool_name,
            "args": dict(args or {}),
            "task_id": task_id,
            "turn": turn,
        }
        if session_id is not None:
            payload["session_id"] = session_id
        req = normalize_tool_request(payload)
        raw = self._call("POST", "/execute_tool", req)
        return normalize_tool_response(raw)

    def close(self) -> None:
        return

    def __enter__(self) -> RewardHTTPClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


RewardClient = RewardHTTPClient


class SpoolRewardBackend(_IdentityPinMixin):
    """Fail-closed directory-spool reward backend implementing :class:`RewardBackend`."""

    def __init__(
        self,
        spool_dir: Path | str,
        *,
        requests_subdir: str = "reward_requests",
        responses_subdir: str = "reward_responses",
        timeout_seconds: float = 600.0,
        poll_interval: float = 0.25,
        max_response_bytes: int = DEFAULT_MAX_REQUEST_BYTES,
        expected_evaluator_identity: str | None = None,
    ) -> None:
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise RewardConfigError("timeout_seconds must be finite and positive")
        if (
            isinstance(poll_interval, bool)
            or not isinstance(poll_interval, (int, float))
            or not math.isfinite(poll_interval)
            or poll_interval <= 0
        ):
            raise RewardConfigError("poll_interval must be finite and positive")
        if (
            isinstance(max_response_bytes, bool)
            or not isinstance(max_response_bytes, int)
            or max_response_bytes <= 0
        ):
            raise RewardConfigError("max_response_bytes must be a positive integer")

        self.spool_dir = Path(spool_dir)
        self.requests_dir = self.spool_dir / requests_subdir
        self.responses_dir = self.spool_dir / responses_subdir
        self.timeout_seconds = float(timeout_seconds)
        self.poll_interval = float(poll_interval)
        self.max_response_bytes = max_response_bytes
        self.requests_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.responses_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._init_pin(expected_evaluator_identity)

    def _write_request_exclusive(self, target: Path, payload: bytes) -> None:
        if target.exists() or target.is_symlink():
            raise RewardRequestError(f"Spool request already exists: {target.name}")
        tmp_path = target.parent / f".{target.name}.{uuid.uuid4().hex[:8]}.tmp"
        try:
            fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                os.write(fd, payload)
                os.fsync(fd)
            finally:
                os.close(fd)
            unsupported = {errno.ENOTSUP, errno.EINVAL}
            if hasattr(errno, "ENOSYS"):
                unsupported.add(errno.ENOSYS)
            try:
                rename_exclusive(tmp_path, target)
            except OSError as exc:
                if exc.errno in unsupported:
                    try:
                        os.link(tmp_path, target, follow_symlinks=False)
                    except FileExistsError as link_exc:
                        raise RewardRequestError(
                            f"Spool request already exists: {target.name}"
                        ) from link_exc
                    except OSError as link_exc:
                        if link_exc.errno not in {errno.ENOTSUP, errno.EPERM, errno.EACCES}:
                            raise
                        if target.exists() or target.is_symlink():
                            raise RewardRequestError(
                                f"Spool request already exists: {target.name}"
                            ) from exc
                        tmp_path.replace(target)
                elif exc.errno == errno.EEXIST:
                    raise RewardRequestError(
                        f"Spool request already exists: {target.name}"
                    ) from exc
                else:
                    raise
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    def score_request(self, request: Mapping[str, Any]) -> RewardBatchResult:
        req = normalize_score_request(request, require_digest=False)
        req_id = req["request_id"]
        if not is_safe_id(req_id):
            raise RewardRequestError(f"Unsafe spool request_id: {req_id!r}")

        req_path = self.requests_dir / f"{req_id}.json"
        resp_path = self.responses_dir / f"{req_id}.json"
        if resp_path.exists() or resp_path.is_symlink():
            raise RewardRequestError(f"Spool response already exists for {req_id!r}")

        self._write_request_exclusive(req_path, dump_strict_json(req, indent=2))

        deadline = time.monotonic() + self.timeout_seconds
        while time.monotonic() < deadline:
            if resp_path.is_symlink():
                raise RewardMeasurementFault(
                    "protocol",
                    f"Symlink spool response rejected: {resp_path}",
                )
            if resp_path.exists():
                if resp_path.stat().st_size > self.max_response_bytes:
                    raise RewardMeasurementFault(
                        "protocol",
                        f"Oversized spool response {resp_path.name}",
                    )
                try:
                    data = parse_strict_json(resp_path.read_bytes())
                except RewardRequestError as exc:
                    raise RewardMeasurementFault(
                        "protocol",
                        f"Invalid strict JSON in spool response {resp_path.name}: {exc}",
                    ) from exc

                if isinstance(data, Mapping) and ("error" in data or "fault" in data):
                    fault = data.get("fault") if isinstance(data.get("fault"), Mapping) else {}
                    err_type = fault.get("error") or data.get("error")
                    msg = str(fault.get("message") or data.get("message") or err_type)
                    if err_type == "request":
                        raise RewardRequestError(msg)
                    if err_type == "source":
                        raise RewardSourceError(msg)
                    details = (
                        fault.get("details") if isinstance(fault.get("details"), Mapping) else None
                    )
                    raise RewardMeasurementFault(
                        str(fault.get("kind", "measurement")),
                        msg,
                        details=details,
                    )

                batch = validate_response(req, data)
                self._pin_identity(batch.evaluator_identity)
                return batch

            time.sleep(min(self.poll_interval, max(0.0, deadline - time.monotonic())))

        raise RewardMeasurementFault(
            "timeout",
            f"Timed out waiting for spool reward response {req_id!r} after {self.timeout_seconds}s",
            details={"request_id": req_id},
        )

    def score_batch(
        self,
        items: Sequence[RewardCandidate | Mapping[str, Any]],
        *,
        request_id: str | None = None,
        batch_id: str | None = None,
        task_id: str | None = None,
        step: int | None = None,
        policy_version: int | None = None,
    ) -> RewardBatchResult:
        payload: dict[str, Any] = {"candidates": list(items)}
        if request_id is not None:
            payload["request_id"] = request_id
        if batch_id is not None:
            payload["batch_id"] = batch_id
        if task_id is not None:
            payload["task_id"] = task_id
        if step is not None:
            payload["step"] = step
        if policy_version is not None:
            payload["policy_version"] = policy_version
        return self.score_request(payload)

    def signal_exit(self) -> Path:
        return atomic_write_json(self.spool_dir / "exit.json", {"exit": True}, fsync=True)

    def close(self) -> None:
        return

    def __enter__(self) -> SpoolRewardBackend:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class InProcessRewardBackend(_IdentityPinMixin):
    """Fail-closed in-process reward backend wrapping :class:`RewardServer` or a scorer."""

    def __init__(
        self,
        server_or_scorer: Any,
        *,
        controls: Sequence[ControlProbe] | None = None,
        evaluator_name: str = "nlop-reward",
        evaluator_version: str = "0.1.0",
        fault_policy: str = FAULT_POLICY_ABORT_NEVER_ZERO,
        batch: bool | None = None,
        expected_evaluator_identity: str | None = None,
    ) -> None:
        if isinstance(server_or_scorer, RewardServer):
            self._server = server_or_scorer
            self._owns_server = False
        else:
            self._server = RewardServer(
                server_or_scorer,
                controls=controls,
                evaluator_name=evaluator_name,
                evaluator_version=evaluator_version,
                fault_policy=fault_policy,
                batch=batch,
            )
            self._owns_server = True
        self._init_pin(expected_evaluator_identity)

    def health(self, *, pin_identity: bool = True) -> dict[str, Any]:
        info = self._server.health()
        if pin_identity:
            self._pin_identity(info.get("evaluator_identity"))
        return info

    def score_request(self, request: Mapping[str, Any]) -> RewardBatchResult:
        req = normalize_score_request(request, require_digest=False)
        raw = self._server.score(req)
        batch = validate_response(req, raw)
        self._pin_identity(batch.evaluator_identity)
        return batch

    def score_batch(
        self,
        items: Sequence[RewardCandidate | Mapping[str, Any]],
        *,
        request_id: str | None = None,
        batch_id: str | None = None,
        task_id: str | None = None,
        step: int | None = None,
        policy_version: int | None = None,
        session_id: str | None = None,
    ) -> RewardBatchResult:
        payload: dict[str, Any] = {"candidates": list(items)}
        if request_id is not None:
            payload["request_id"] = request_id
        if batch_id is not None:
            payload["batch_id"] = batch_id
        if task_id is not None:
            payload["task_id"] = task_id
        if step is not None:
            payload["step"] = step
        if policy_version is not None:
            payload["policy_version"] = policy_version
        if session_id is not None:
            payload["session_id"] = session_id
        return self.score_request(payload)

    def open_session(
        self,
        *,
        session_id: str | None = None,
        task_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        ttl_seconds: float | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        if session_id is not None:
            payload["session_id"] = session_id
        if task_id is not None:
            payload["task_id"] = task_id
        if metadata is not None:
            payload["metadata"] = dict(metadata)
        if ttl_seconds is not None:
            payload["ttl_seconds"] = ttl_seconds
        return self._server.open_session(payload)

    def close_session(self, session_id: str) -> dict[str, Any]:
        return self._server.close_session({"session_id": session_id})

    def execute_tool(
        self,
        *,
        tool_name: str,
        args: Mapping[str, Any] | None = None,
        task_id: str,
        turn: int = 0,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "tool_name": tool_name,
            "args": dict(args or {}),
            "task_id": task_id,
            "turn": turn,
        }
        if session_id is not None:
            payload["session_id"] = session_id
        return self._server.execute_tool(payload)

    def close(self) -> None:
        if self._owns_server:
            self._server.close()

    def __enter__(self) -> InProcessRewardBackend:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def build_reward_backend(
    backend_or_namespace: str | argparse.Namespace,
    *,
    base_url: str | None = None,
    auth_token: str | None = None,
    auth_token_env: str | None = None,
    allow_non_loopback: bool = False,
    timeout_seconds: float = 60.0,
    expected_evaluator_identity: str | None = None,
    score_path: str = "/score",
    spool_dir: Path | str | None = None,
    scorer: Any = None,
    controls: Sequence[ControlProbe] | None = None,
) -> RewardBackend:
    """Construct a fail-closed :class:`RewardBackend` from explicit args or CLI namespace."""
    if isinstance(backend_or_namespace, argparse.Namespace):
        ns = backend_or_namespace
        kind = getattr(ns, "reward_backend", None) or "http"
        base_url = base_url or getattr(ns, "reward_url", None)
        auth_token = auth_token or getattr(ns, "reward_auth_token", None)
        auth_token_env = auth_token_env or getattr(ns, "reward_auth_token_env", None)
        allow_non_loopback = allow_non_loopback or bool(
            getattr(ns, "reward_allow_non_loopback", False)
        )
        ns_timeout = getattr(ns, "reward_timeout", None)
        if ns_timeout is not None:
            timeout_seconds = float(ns_timeout)
        expected_evaluator_identity = expected_evaluator_identity or getattr(
            ns, "expected_evaluator_identity", None
        )
        spool_dir = spool_dir or getattr(ns, "spool_dir", None)
        scorer = scorer or getattr(ns, "reward_scorer", None)
        controls = controls if controls is not None else getattr(ns, "reward_controls", None)
    else:
        kind = str(backend_or_namespace)

    norm_kind = kind.strip().lower()
    if norm_kind == "http":
        resolved_token = auth_token
        if resolved_token is None and auth_token_env is not None:
            resolved_token = os.environ.get(auth_token_env)
            if not resolved_token:
                raise RewardConfigError(
                    f"Reward auth token env var {auth_token_env!r} is unset or empty"
                )
        return RewardHTTPClient(
            RewardClientConfig(
                base_url=base_url or "http://127.0.0.1:8787",
                auth_token=resolved_token,
                timeout_seconds=timeout_seconds,
                allow_non_loopback=allow_non_loopback,
                expected_evaluator_identity=expected_evaluator_identity,
                score_path=score_path,
            )
        )

    if norm_kind == "spool":
        if not spool_dir:
            raise RewardConfigError("spool reward backend requires spool_dir")
        return SpoolRewardBackend(
            spool_dir,
            timeout_seconds=timeout_seconds,
            expected_evaluator_identity=expected_evaluator_identity,
        )

    if norm_kind in ("in_process", "local"):
        if scorer is None:
            raise RewardConfigError(f"{norm_kind!r} reward backend requires scorer")
        return InProcessRewardBackend(
            scorer,
            controls=controls,
            expected_evaluator_identity=expected_evaluator_identity,
        )

    raise RewardConfigError(
        f"Unsupported reward backend {kind!r}; expected 'http', 'spool', or 'in_process'"
    )
