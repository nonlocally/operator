"""Pure-stdlib domain-agnostic RewardServer SDK, HTTP/spool transports, and CLI."""

from __future__ import annotations

import argparse
import fcntl
import hmac
import importlib
import inspect
import ipaddress
import math
import os
import re
import socket
import sys
import threading
import time
import urllib.parse
from collections.abc import Callable, Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from nlop.rewards.protocol import (
    DEFAULT_MAX_REQUEST_BYTES,
    FAULT_POLICY_ABORT_NEVER_ZERO,
    MIN_NON_LOOPBACK_TOKEN_LEN,
    OPTIONAL_IDENTITY_FIELDS,
    PROTOCOL_SCHEMA_VERSION,
    VALID_FAULT_POLICIES,
    ControlProbe,
    RewardCandidate,
    RewardCandidateResult,
    RewardConfigError,
    RewardMeasurementFault,
    RewardRequestError,
    RewardSourceError,
    canonical_digest,
    dump_strict_json,
    is_loopback_host,
    is_safe_id,
    normalize_cleanup_rollout_request,
    normalize_score_request,
    normalize_tool_request,
    normalize_tool_response,
    parse_strict_json,
)
from nlop.telemetry import atomic_write_bytes

_HEX_REQUEST_RE = re.compile(r"^[a-f0-9]{32}\.json$")
_SAFE_REQUEST_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}\.json$")


def _safe_audit_slug(value: Any) -> str:
    raw = str(value or "unknown")
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw)[:64]
    return cleaned or "unknown"


def _parse_bind_host(host: str) -> tuple[str, bool]:
    if not isinstance(host, str) or not host.strip():
        raise RewardConfigError("host must be a non-empty string")
    stripped = host.strip()
    bracketed = stripped.startswith("[") and stripped.endswith("]")
    unbracketed = stripped[1:-1] if bracketed else stripped
    if not unbracketed:
        raise RewardConfigError("host must be a non-empty string")
    try:
        addr = ipaddress.ip_address(unbracketed)
    except ValueError:
        if bracketed:
            raise RewardConfigError(f"Invalid bracketed IPv6 host {host!r}") from None
        return unbracketed, False
    if bracketed and addr.version != 6:
        raise RewardConfigError(f"Bracketed host {host!r} is not an IPv6 address")
    return unbracketed, addr.version == 6


def _validate_bind_security(
    host: str,
    auth_token: str | None,
    allow_non_loopback: bool,
) -> tuple[str, bool]:
    unbracketed, is_ipv6 = _parse_bind_host(host)
    if auth_token is not None and (not isinstance(auth_token, str) or not auth_token):
        raise RewardConfigError("auth_token must be a non-empty string when provided")
    if not is_loopback_host(unbracketed):
        if not allow_non_loopback:
            raise RewardConfigError(
                f"Refusing to bind RewardServer to non-loopback host {host!r} without "
                "allow_non_loopback=True"
            )
        if not auth_token or len(auth_token) < MIN_NON_LOOPBACK_TOKEN_LEN:
            raise RewardConfigError(
                f"Non-loopback RewardServer requires auth_token of at least "
                f"{MIN_NON_LOOPBACK_TOKEN_LEN} characters"
            )
    return unbracketed, is_ipv6


def _validate_max_request_bytes(max_request_bytes: Any) -> int:
    if (
        isinstance(max_request_bytes, bool)
        or not isinstance(max_request_bytes, int)
        or max_request_bytes <= 0
    ):
        raise RewardConfigError("max_request_bytes must be a positive integer")
    return max_request_bytes


def _extract_scorer_identity(scorer: Any) -> Any:
    ident = getattr(scorer, "evaluator_identity", None)
    if callable(ident):
        return ident()
    if ident is not None:
        return ident
    ident = getattr(scorer, "identity", None)
    if callable(ident):
        return ident()
    return ident


def _coerce_scorer_output(candidate_id: str, raw: Any) -> RewardCandidateResult:
    if isinstance(raw, RewardCandidateResult):
        if raw.candidate_id != candidate_id:
            raise RewardMeasurementFault(
                "evaluator",
                f"Scorer returned mismatched candidate_id {raw.candidate_id!r} != {candidate_id!r}",
                details={"expected": candidate_id, "observed": raw.candidate_id},
            )
        return raw
    if isinstance(raw, Mapping):
        payload = dict(raw)
        payload.setdefault("candidate_id", candidate_id)
        if "passed" not in payload and "reward" in payload:
            raw_reward = payload["reward"]
            if (
                not isinstance(raw_reward, bool)
                and isinstance(raw_reward, (int, float))
                and math.isfinite(float(raw_reward))
            ):
                payload["passed"] = float(raw_reward) > 0.0
        return RewardCandidateResult.from_mapping(payload, expected_candidate_id=candidate_id)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        numeric = float(raw)
        if not math.isfinite(numeric):
            raise RewardMeasurementFault(
                "evaluator",
                f"Scorer emitted non-finite reward {raw!r} for {candidate_id!r}",
                details={"candidate_id": candidate_id},
            )
        return RewardCandidateResult(
            candidate_id=candidate_id,
            reward=numeric,
            passed=numeric > 0.0,
        )
    raise RewardMeasurementFault(
        "evaluator",
        f"Unsupported scorer output type {type(raw).__name__} for {candidate_id!r}",
        details={"candidate_id": candidate_id},
    )


def _fault_response(
    exc: BaseException,
    request: Mapping[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Map exceptions to strict HTTP status + fault JSON with ZERO synthesized rewards."""
    base: dict[str, Any] = {
        "fault_policy": FAULT_POLICY_ABORT_NEVER_ZERO,
        "message": str(exc),
    }
    if isinstance(request, Mapping):
        for field_name in ("request_id", "request_sha256", *OPTIONAL_IDENTITY_FIELDS):
            if field_name in request:
                base[field_name] = request[field_name]
    if isinstance(exc, (RewardRequestError, RewardConfigError)):
        return 400, {**base, "error": "request", "retryable": False}
    if isinstance(exc, RewardMeasurementFault):
        return 503, {
            **base,
            "error": "measurement",
            "kind": exc.kind,
            "details": exc.details,
            "retryable": False,
        }
    if isinstance(exc, RewardSourceError):
        return 500, {**base, "error": "source", "fatal": True, "retryable": False}
    return 500, {
        **base,
        "error": "internal",
        "exception_type": type(exc).__name__,
        "fatal": True,
        "retryable": False,
    }


class _RewardService:
    """Thread-safe scoring, per-batch control-probe verification, and identity pinning."""

    def __init__(
        self,
        scorer: Any,
        *,
        controls: Sequence[ControlProbe] | None = None,
        tool_executor: Any | None = None,
        evaluator_name: str = "nlop-reward",
        evaluator_version: str = "0.1.0",
        fault_policy: str = FAULT_POLICY_ABORT_NEVER_ZERO,
        batch: bool | None = None,
        audit_dir: Path | str | None = None,
    ) -> None:
        if fault_policy not in VALID_FAULT_POLICIES:
            raise RewardConfigError(
                f"Unsupported fault_policy {fault_policy!r}; valid: {VALID_FAULT_POLICIES}"
            )
        if not isinstance(evaluator_name, str) or not evaluator_name.strip():
            raise RewardConfigError("evaluator_name must be a non-empty string")
        if not isinstance(evaluator_version, str) or not evaluator_version.strip():
            raise RewardConfigError("evaluator_version must be a non-empty string")

        has_batch_method = callable(getattr(scorer, "score_batch", None))
        has_score_method = callable(getattr(scorer, "score", None))
        if batch is True and not has_batch_method:
            raise RewardConfigError("batch=True requires scorer.score_batch(candidates)")
        if batch is None:
            self._batch_mode = has_batch_method
        else:
            self._batch_mode = bool(batch)
        if not self._batch_mode and not callable(scorer) and not has_score_method:
            raise RewardConfigError("scorer must be callable or provide score_batch()/score()")

        if tool_executor is not None:
            has_exec_method = callable(getattr(tool_executor, "execute_tool", None))
            if not callable(tool_executor) and not has_exec_method:
                raise RewardConfigError(
                    "tool_executor must be callable or provide execute_tool(...)"
                )

        raw_controls = getattr(scorer, "controls", ()) if controls is None else controls
        resolved_controls = tuple(raw_controls)
        seen_names: set[str] = set()
        for probe in resolved_controls:
            if not isinstance(probe, ControlProbe):
                raise RewardConfigError(
                    f"controls entries must be ControlProbe instances, got {type(probe).__name__}"
                )
            if probe.name in seen_names:
                raise RewardConfigError(f"Duplicate ControlProbe name {probe.name!r}")
            seen_names.add(probe.name)

        self.scorer = scorer
        self.tool_executor = tool_executor
        self.controls: tuple[ControlProbe, ...] = resolved_controls
        self.evaluator_name = evaluator_name
        self.evaluator_version = evaluator_version
        self.fault_policy = fault_policy
        self.audit_dir = Path(audit_dir) if audit_dir is not None else None
        if self.audit_dir is not None:
            self.audit_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._requests_scored = 0
        self._measurement_faults = 0
        self._request_errors = 0
        self._source_errors = 0
        self._pinned_identity, self._pinned_descriptor = self._compute_identity()

    def _compute_identity(self) -> tuple[str, dict[str, Any]]:
        descriptor = {
            "schema": PROTOCOL_SCHEMA_VERSION,
            "evaluator_name": self.evaluator_name,
            "evaluator_version": self.evaluator_version,
            "fault_policy": self.fault_policy,
            "controls": [probe.descriptor() for probe in self.controls],
            "scorer_identity": _extract_scorer_identity(self.scorer),
        }
        return canonical_digest(descriptor), descriptor

    def _current_identity(self) -> tuple[str, dict[str, Any]]:
        identity_sha, descriptor = self._compute_identity()
        if identity_sha != self._pinned_identity:
            raise RewardSourceError(
                f"Evaluator identity drifted: expected {self._pinned_identity}, got {identity_sha}"
            )
        return identity_sha, descriptor

    @property
    def evaluator_identity(self) -> str:
        return self._pinned_identity

    @property
    def has_tool_executor(self) -> bool:
        return self.tool_executor is not None

    def _invoke_tool_executor(self, normalized: dict[str, Any]) -> Any:
        exec_fn = getattr(self.tool_executor, "execute_tool", None)
        if not callable(exec_fn):
            exec_fn = self.tool_executor
        try:
            sig = inspect.signature(exec_fn)
            params = list(sig.parameters.values())
        except (TypeError, ValueError):
            return exec_fn(normalized)
        param_names = {p.name for p in params}
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
        if {"tool_name", "args"}.issubset(param_names):
            call_kwargs: dict[str, Any] = {
                "tool_name": normalized["tool_name"],
                "args": normalized["args"],
            }
            if "task_id" in param_names or has_var_kw:
                call_kwargs["task_id"] = normalized["task_id"]
            if "turn" in param_names or has_var_kw:
                call_kwargs["turn"] = normalized["turn"]
            if "rollout_id" in normalized and ("rollout_id" in param_names or has_var_kw):
                call_kwargs["rollout_id"] = normalized["rollout_id"]
            return exec_fn(**call_kwargs)
        return exec_fn(normalized)

    def cleanup_rollout(self, request: Mapping[str, Any]) -> dict[str, Any]:
        try:
            rollout_ids = normalize_cleanup_rollout_request(request)
        except (RewardRequestError, RewardConfigError):
            with self._lock:
                self._request_errors += 1
            raise
        if self.tool_executor is None:
            return {"ok": True, "cleaned": 0}
        cleanup_fn = getattr(self.tool_executor, "cleanup_rollout", None)
        if not callable(cleanup_fn):
            return {"ok": True, "cleaned": 0}
        if not rollout_ids:
            return {"ok": True, "cleaned": 0}
        with self._lock:
            try:
                try:
                    sig = inspect.signature(cleanup_fn)
                    params = list(sig.parameters.values())
                except (TypeError, ValueError):
                    params = []
                param_names = {p.name for p in params}
                if "rollout_ids" in param_names:
                    raw_res = cleanup_fn(rollout_ids=rollout_ids)
                elif "rollout_id" in param_names:
                    cleaned_total = 0
                    for rid in rollout_ids:
                        one = cleanup_fn(rollout_id=rid)
                        if (
                            isinstance(one, Mapping)
                            and isinstance(one.get("cleaned"), int)
                            and not isinstance(one.get("cleaned"), bool)
                        ):
                            cleaned_total += int(one["cleaned"])
                        elif isinstance(one, int) and not isinstance(one, bool):
                            cleaned_total += one
                        elif one is True:
                            cleaned_total += 1
                    return {"ok": True, "cleaned": cleaned_total}
                else:
                    raw_res = cleanup_fn(rollout_ids)
            except (RewardRequestError, RewardConfigError):
                self._request_errors += 1
                raise
            except RewardMeasurementFault:
                self._measurement_faults += 1
                raise
            except Exception as exc:
                self._measurement_faults += 1
                raise RewardMeasurementFault(
                    "tool",
                    f"Unhandled tool cleanup error ({type(exc).__name__}): {exc}",
                    details={"exception_type": type(exc).__name__},
                ) from exc
        if isinstance(raw_res, Mapping):
            out = dict(raw_res)
            out.setdefault("ok", True)
            out.setdefault("cleaned", 0)
            return out
        if isinstance(raw_res, int) and not isinstance(raw_res, bool):
            return {"ok": True, "cleaned": int(raw_res)}
        if isinstance(raw_res, bool):
            return {"ok": raw_res, "cleaned": len(rollout_ids) if raw_res else 0}
        return {"ok": True, "cleaned": len(rollout_ids)}

    def execute_tool(self, request: Mapping[str, Any]) -> dict[str, Any]:
        if self.tool_executor is None:
            raise RewardConfigError("Tool execution is disabled on this RewardServer")
        try:
            normalized = normalize_tool_request(request)
        except (RewardRequestError, RewardConfigError):
            with self._lock:
                self._request_errors += 1
            raise
        with self._lock:
            try:
                raw_out = self._invoke_tool_executor(normalized)
                return normalize_tool_response(raw_out)
            except (RewardRequestError, RewardConfigError):
                self._request_errors += 1
                raise
            except RewardMeasurementFault:
                self._measurement_faults += 1
                raise
            except Exception as exc:
                self._measurement_faults += 1
                raise RewardMeasurementFault(
                    "tool",
                    f"Unhandled tool executor error ({type(exc).__name__}): {exc}",
                    details={"exception_type": type(exc).__name__},
                ) from exc

    def _audit(self, prefix: str, request_id: Any, payload: Mapping[str, Any]) -> None:
        if self.audit_dir is None:
            return
        slug = _safe_audit_slug(request_id)
        atomic_write_bytes(
            self.audit_dir / f"{prefix}-{slug}.json",
            dump_strict_json(payload, indent=2),
            mode=0o600,
        )

    def health(self) -> dict[str, Any]:
        with self._lock:
            identity_sha, _ = self._current_identity()
            return {
                "status": "ok",
                "evaluator_identity": identity_sha,
                "evaluator_name": self.evaluator_name,
                "evaluator_version": self.evaluator_version,
                "fault_policy": self.fault_policy,
                "controls_count": len(self.controls),
                "requests_scored": self._requests_scored,
                "measurement_faults": self._measurement_faults,
                "request_errors": self._request_errors,
                "source_errors": self._source_errors,
            }

    def _invoke_scorer(self, items: list[RewardCandidate]) -> list[Any]:
        if self._batch_mode:
            raw_outputs = self.scorer.score_batch(items)
            if not isinstance(raw_outputs, Sequence) or isinstance(
                raw_outputs, (str, bytes, bytearray, Mapping)
            ):
                raise RewardMeasurementFault(
                    "evaluator",
                    "score_batch() must return a sequence matching input count",
                )
            return list(raw_outputs)
        call_one = self.scorer if callable(self.scorer) else self.scorer.score
        return [call_one(item) for item in items]

    def score(self, request: Mapping[str, Any]) -> dict[str, Any]:
        try:
            normalized = normalize_score_request(request, require_digest=False)
        except (RewardRequestError, RewardConfigError) as exc:
            with self._lock:
                self._request_errors += 1
                req_id = request.get("request_id") if isinstance(request, Mapping) else None
                _, report = _fault_response(exc, request if isinstance(request, Mapping) else None)
                self._audit("error", req_id, report)
            raise

        req_id = normalized["request_id"]
        with self._lock:
            self._audit("request", req_id, normalized)
            try:
                identity_sha, descriptor = self._current_identity()

                top_task_id = normalized.get("task_id")
                cand_items = [
                    RewardCandidate(
                        candidate_id=entry["candidate_id"],
                        completion=entry["completion"],
                        task_id=entry.get("task_id") or top_task_id,
                        prompt=entry.get("prompt"),
                        metadata=entry.get("metadata"),
                    )
                    for entry in normalized["candidates"]
                ]
                ctrl_items = [probe.to_candidate() for probe in self.controls]
                all_items = cand_items + ctrl_items

                raw_outputs = self._invoke_scorer(all_items)
                if len(raw_outputs) != len(all_items):
                    raise RewardMeasurementFault(
                        "evaluator",
                        "Scorer batch length mismatch",
                        details={"expected": len(all_items), "observed": len(raw_outputs)},
                    )

                cand_raw = raw_outputs[: len(cand_items)]
                ctrl_raw = raw_outputs[len(cand_items) :]

                control_results: dict[str, dict[str, Any]] = {}
                control_failures: dict[str, list[str]] = {}
                for probe, raw_out in zip(self.controls, ctrl_raw):
                    ctrl_cid = f"__control__:{probe.name}"
                    try:
                        coerced = _coerce_scorer_output(ctrl_cid, raw_out)
                    except RewardMeasurementFault as exc:
                        control_failures[probe.name] = [str(exc)]
                        continue
                    reasons = probe.evaluate_result(coerced)
                    if reasons:
                        control_failures[probe.name] = reasons
                    else:
                        control_results[probe.name] = coerced.to_dict()

                if control_failures:
                    raise RewardMeasurementFault(
                        "control",
                        f"ControlProbe verification failed: {sorted(control_failures)}",
                        details={"failures": control_failures},
                    )

                parsed_candidates = [
                    _coerce_scorer_output(cand.candidate_id, raw_out).to_dict()
                    for cand, raw_out in zip(cand_items, cand_raw)
                ]

                identity_sha, descriptor = self._current_identity()

                response: dict[str, Any] = {
                    "schema_version": PROTOCOL_SCHEMA_VERSION,
                    "request_id": normalized["request_id"],
                    "request_sha256": normalized["request_sha256"],
                    "fault_policy": self.fault_policy,
                    "controls_passed": True,
                    "controls": {
                        "passed": True,
                        "count": len(self.controls),
                        "results": control_results,
                    },
                    "results": parsed_candidates,
                    "provenance": {
                        "evaluator_identity": identity_sha,
                        "evaluator_name": self.evaluator_name,
                        "evaluator_version": self.evaluator_version,
                        "descriptor": descriptor,
                    },
                }
                for field_name in OPTIONAL_IDENTITY_FIELDS:
                    if field_name in normalized:
                        response[field_name] = normalized[field_name]
                response["response_sha256"] = canonical_digest(response)

                self._requests_scored += 1
                self._audit("response", req_id, response)
                return response
            except (RewardRequestError, RewardConfigError) as exc:
                self._request_errors += 1
                _, report = _fault_response(exc, normalized)
                self._audit("error", req_id, report)
                raise
            except RewardSourceError as exc:
                self._source_errors += 1
                _, report = _fault_response(exc, normalized)
                self._audit("fault", req_id, report)
                raise
            except RewardMeasurementFault as exc:
                self._measurement_faults += 1
                _, report = _fault_response(exc, normalized)
                self._audit("fault", req_id, report)
                raise
            except Exception as exc:
                wrapped = RewardMeasurementFault(
                    "evaluator",
                    f"Unhandled scorer error ({type(exc).__name__}): {exc}",
                    details={"exception_type": type(exc).__name__},
                )
                self._measurement_faults += 1
                _, report = _fault_response(wrapped, normalized)
                self._audit("fault", req_id, report)
                raise wrapped from exc

    def close(self) -> None:
        with self._lock:
            close_fn = getattr(self.scorer, "close", None)
            if callable(close_fn):
                close_fn()


def dispatch_http_request(
    service: Any,
    *,
    method: str,
    path: str,
    headers: Mapping[str, str] | None = None,
    body: bytes | None = None,
    auth_token: str | None = None,
    max_request_bytes: int = DEFAULT_MAX_REQUEST_BYTES,
) -> tuple[int, dict[str, str], bytes]:
    """Pure HTTP protocol dispatcher shared by live HTTP handlers and tests."""
    svc = getattr(service, "_service", service)
    norm_headers = {k.lower(): v for k, v in (headers or {}).items()}
    route = urllib.parse.urlsplit(path).path

    def reply(status: int, payload: Mapping[str, Any]) -> tuple[int, dict[str, str], bytes]:
        raw = dump_strict_json(payload)
        return (
            status,
            {
                "Content-Type": "application/json; charset=utf-8",
                "Content-Length": str(len(raw)),
                "Cache-Control": "no-store",
            },
            raw,
        )

    if method == "GET":
        if route == "/health":
            try:
                return reply(200, svc.health())
            except Exception as exc:  # noqa: BLE001
                return reply(*_fault_response(exc, None))
        return reply(
            404,
            {
                "error": "not_found",
                "fault_policy": FAULT_POLICY_ABORT_NEVER_ZERO,
                "message": f"Unknown endpoint {route!r}",
            },
        )

    if method != "POST":
        return reply(
            405,
            {
                "error": "method_not_allowed",
                "fault_policy": FAULT_POLICY_ABORT_NEVER_ZERO,
                "message": f"Unsupported HTTP method {method!r}",
            },
        )

    is_score_route = route in ("/score", "/v1/score")
    is_tool_route = route in ("/execute_tool", "/v1/execute_tool") and bool(
        getattr(svc, "has_tool_executor", False)
    )
    is_cleanup_route = route in ("/cleanup_rollout", "/v1/cleanup_rollout")
    if not is_score_route and not is_tool_route and not is_cleanup_route:
        return reply(
            404,
            {
                "error": "not_found",
                "fault_policy": FAULT_POLICY_ABORT_NEVER_ZERO,
                "message": f"Unknown endpoint {route!r}",
            },
        )

    if auth_token:
        header = norm_headers.get("authorization", "")
        if not hmac.compare_digest(header, f"Bearer {auth_token}"):
            return reply(
                401,
                {
                    "error": "unauthorized",
                    "fault_policy": FAULT_POLICY_ABORT_NEVER_ZERO,
                    "message": "Missing or invalid Bearer token",
                },
            )

    raw_body = body or b""
    if len(raw_body) > max_request_bytes:
        return reply(
            413,
            {
                "error": "request",
                "fault_policy": FAULT_POLICY_ABORT_NEVER_ZERO,
                "message": f"Request exceeds {max_request_bytes} bytes",
            },
        )

    try:
        payload = parse_strict_json(raw_body)
    except RewardRequestError as exc:
        return reply(*_fault_response(exc, None))

    try:
        if is_tool_route:
            return reply(200, svc.execute_tool(payload))
        if is_cleanup_route:
            return reply(200, svc.cleanup_rollout(payload))
        return reply(200, svc.score(payload))
    except Exception as exc:  # noqa: BLE001
        return reply(*_fault_response(exc, payload if isinstance(payload, Mapping) else None))


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class _ReusableThreadingHTTPServerV6(_ReusableThreadingHTTPServer):
    address_family = socket.AF_INET6


def _make_handler(
    service: _RewardService,
    *,
    auth_token: str | None,
    max_request_bytes: int,
) -> type[BaseHTTPRequestHandler]:
    class _RewardHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _write_reply(
            self,
            status: int,
            headers: Mapping[str, str],
            raw: bytes,
            *,
            close_connection: bool = False,
        ) -> None:
            if close_connection:
                self.close_connection = True
            self.send_response(status)
            for key, value in headers.items():
                self.send_header(key, value)
            if close_connection and not any(k.lower() == "connection" for k in headers):
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _dispatch(self, method: str, body: bytes | None = None) -> None:
            status, headers, raw = dispatch_http_request(
                service,
                method=method,
                path=self.path,
                headers=dict(self.headers.items()),
                body=body,
                auth_token=auth_token,
                max_request_bytes=max_request_bytes,
            )
            self._write_reply(status, headers, raw)

        def do_GET(self) -> None:  # noqa: N802
            self._dispatch("GET")

        def do_POST(self) -> None:  # noqa: N802
            cl_values = self.headers.get_all("Content-Length") or []
            if len(cl_values) > 1:
                raw = dump_strict_json(
                    {
                        "error": "request",
                        "fault_policy": FAULT_POLICY_ABORT_NEVER_ZERO,
                        "message": "Duplicate Content-Length header",
                    }
                )
                self._write_reply(
                    400,
                    {
                        "Content-Type": "application/json; charset=utf-8",
                        "Content-Length": str(len(raw)),
                        "Cache-Control": "no-store",
                    },
                    raw,
                    close_connection=True,
                )
                return
            raw_len = cl_values[0] if cl_values else None
            if raw_len is None:
                raw = dump_strict_json(
                    {
                        "error": "request",
                        "fault_policy": FAULT_POLICY_ABORT_NEVER_ZERO,
                        "message": "Content-Length header is required",
                    }
                )
                self._write_reply(
                    411,
                    {
                        "Content-Type": "application/json; charset=utf-8",
                        "Content-Length": str(len(raw)),
                        "Cache-Control": "no-store",
                    },
                    raw,
                    close_connection=True,
                )
                return
            try:
                length = int(raw_len)
            except ValueError:
                raw = dump_strict_json(
                    {
                        "error": "request",
                        "fault_policy": FAULT_POLICY_ABORT_NEVER_ZERO,
                        "message": "Invalid Content-Length",
                    }
                )
                self._write_reply(
                    400,
                    {
                        "Content-Type": "application/json; charset=utf-8",
                        "Content-Length": str(len(raw)),
                        "Cache-Control": "no-store",
                    },
                    raw,
                    close_connection=True,
                )
                return
            if length < 0:
                raw = dump_strict_json(
                    {
                        "error": "request",
                        "fault_policy": FAULT_POLICY_ABORT_NEVER_ZERO,
                        "message": "Invalid Content-Length header",
                    }
                )
                self._write_reply(
                    400,
                    {
                        "Content-Type": "application/json; charset=utf-8",
                        "Content-Length": str(len(raw)),
                        "Cache-Control": "no-store",
                    },
                    raw,
                    close_connection=True,
                )
                return
            if length > max_request_bytes:
                raw = dump_strict_json(
                    {
                        "error": "request",
                        "fault_policy": FAULT_POLICY_ABORT_NEVER_ZERO,
                        "message": f"Request exceeds {max_request_bytes} bytes",
                    }
                )
                self._write_reply(
                    413,
                    {
                        "Content-Type": "application/json; charset=utf-8",
                        "Content-Length": str(len(raw)),
                        "Cache-Control": "no-store",
                    },
                    raw,
                    close_connection=True,
                )
                return
            self._dispatch("POST", self.rfile.read(length))

        def do_PUT(self) -> None:  # noqa: N802
            self._dispatch("PUT")

        def do_DELETE(self) -> None:  # noqa: N802
            self._dispatch("DELETE")

        def do_PATCH(self) -> None:  # noqa: N802
            self._dispatch("PATCH")

        def do_OPTIONS(self) -> None:  # noqa: N802
            self._dispatch("OPTIONS")

    return _RewardHandler


def create_http_server(
    service: Any,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    auth_token: str | None = None,
    allow_non_loopback: bool = False,
    max_request_bytes: int = DEFAULT_MAX_REQUEST_BYTES,
) -> ThreadingHTTPServer:
    """Create a loopback-first HTTP server wrapping ``_RewardService`` or ``RewardServer``."""
    bind_host, is_ipv6 = _validate_bind_security(host, auth_token, allow_non_loopback)
    _validate_max_request_bytes(max_request_bytes)
    svc = getattr(service, "_service", service)
    handler = _make_handler(
        svc,
        auth_token=auth_token,
        max_request_bytes=max_request_bytes,
    )
    server_cls = _ReusableThreadingHTTPServerV6 if is_ipv6 else _ReusableThreadingHTTPServer
    return server_cls((bind_host, port), handler)


def serve_spool_directory(
    service_or_server: Any,
    spool_dir: Path | str,
    *,
    requests_subdir: str = "reward_requests",
    responses_subdir: str = "reward_responses",
    poll_interval: float = 0.25,
    timeout: float = 1800.0,
    strict_hex_ids: bool = False,
    fail_fast: bool = True,
    max_request_bytes: int = DEFAULT_MAX_REQUEST_BYTES,
    stop_when: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Process correlated spool JSON requests atomically with ``fcntl.flock`` exclusivity."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Spool timeout must be finite and positive")
    if not math.isfinite(poll_interval) or poll_interval <= 0:
        raise ValueError("poll_interval must be finite and positive")

    svc = getattr(service_or_server, "_service", service_or_server)
    root = Path(spool_dir)
    req_dir = root / requests_subdir
    resp_dir = root / responses_subdir
    req_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    resp_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    name_re = _HEX_REQUEST_RE if strict_hex_ids else _SAFE_REQUEST_RE

    scored = 0
    faults = 0
    with (root / "spool.lock").open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another reward server already owns spool {root}") from exc

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            for req_path in sorted(req_dir.iterdir()):
                if req_path.name.startswith(".") or req_path.name.endswith(".tmp"):
                    continue
                if (
                    req_path.is_symlink()
                    or not name_re.fullmatch(req_path.name)
                    or not is_safe_id(req_path.stem, strict_hex=strict_hex_ids)
                ):
                    raise RewardRequestError(f"Invalid spool request filename: {req_path.name}")
                resp_path = resp_dir / req_path.name
                if resp_path.is_symlink():
                    raise RewardRequestError(f"Symlink spool response path rejected: {resp_path}")
                if resp_path.exists():
                    continue

                request: Any = None
                try:
                    if req_path.stat().st_size > max_request_bytes:
                        raise RewardRequestError(f"Oversized spool request: {req_path.name}")
                    request = parse_strict_json(req_path.read_bytes())
                    response = svc.score(request)
                except Exception as exc:
                    faults += 1
                    _, report = _fault_response(
                        exc, request if isinstance(request, Mapping) else None
                    )
                    error_doc: dict[str, Any] = {
                        key: request[key]
                        for key in ("request_id", "request_sha256", *OPTIONAL_IDENTITY_FIELDS)
                        if isinstance(request, Mapping) and key in request
                    }
                    error_doc["error"] = report.get("error", type(exc).__name__)
                    error_doc["message"] = f"{type(exc).__name__}: {exc}"
                    error_doc["fault"] = report
                    atomic_write_bytes(
                        resp_path, dump_strict_json(error_doc, indent=2), mode=0o600, fsync=True
                    )
                    if fail_fast:
                        raise
                    continue
                atomic_write_bytes(
                    resp_path, dump_strict_json(response, indent=2), mode=0o600, fsync=True
                )
                scored += 1

            if (root / "exit.json").exists() or (stop_when is not None and stop_when()):
                return {"scored_requests": scored, "faults": faults, "exited": True}
            time.sleep(min(poll_interval, max(0.0, deadline - time.monotonic())))

    raise TimeoutError(f"Spool server lifetime elapsed after {timeout}s (scored={scored})")


class RewardServer:
    """Domain-agnostic HTTP/spool RewardServer SDK with per-batch ControlProbes."""

    def __init__(
        self,
        scorer: Any,
        *,
        controls: Sequence[ControlProbe] | None = None,
        tool_executor: Any | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
        auth_token: str | None = None,
        allow_non_loopback: bool = False,
        evaluator_name: str = "nlop-reward",
        evaluator_version: str = "0.1.0",
        fault_policy: str = FAULT_POLICY_ABORT_NEVER_ZERO,
        max_request_bytes: int = DEFAULT_MAX_REQUEST_BYTES,
        batch: bool | None = None,
        audit_dir: Path | str | None = None,
    ) -> None:
        bind_host, _ = _validate_bind_security(host, auth_token, allow_non_loopback)
        self.max_request_bytes = _validate_max_request_bytes(max_request_bytes)
        self.host, self.port = bind_host, port
        self.auth_token, self.allow_non_loopback = auth_token, allow_non_loopback
        self._service = _RewardService(
            scorer,
            controls=controls,
            tool_executor=tool_executor,
            evaluator_name=evaluator_name,
            evaluator_version=evaluator_version,
            fault_policy=fault_policy,
            batch=batch,
            audit_dir=audit_dir,
        )
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def evaluator_identity(self) -> str:
        return self._service.evaluator_identity

    @property
    def has_tool_executor(self) -> bool:
        return self._service.has_tool_executor

    @property
    def url(self) -> str:
        host, port = self._httpd.server_address[:2] if self._httpd else (self.host, self.port)
        formatted = f"[{host}]" if ":" in str(host) and not str(host).startswith("[") else host
        return f"http://{formatted}:{port}"

    def health(self) -> dict[str, Any]:
        return self._service.health()

    def score(self, request: Mapping[str, Any]) -> dict[str, Any]:
        return self._service.score(request)

    def execute_tool(self, request: Mapping[str, Any]) -> dict[str, Any]:
        return self._service.execute_tool(request)

    def cleanup_rollout(self, request: Mapping[str, Any]) -> dict[str, Any]:
        return self._service.cleanup_rollout(request)

    def start(self) -> tuple[str, int]:
        if self._httpd is None:
            self._httpd = create_http_server(
                self._service,
                host=self.host,
                port=self.port,
                auth_token=self.auth_token,
                allow_non_loopback=self.allow_non_loopback,
                max_request_bytes=self.max_request_bytes,
            )
            self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
            self._thread.start()
        return str(self._httpd.server_address[0]), int(self._httpd.server_address[1])

    def serve(self, *, background: bool = False) -> tuple[str, int] | None:
        if background:
            return self.start()
        if self._httpd is None:
            self._httpd = create_http_server(
                self._service,
                host=self.host,
                port=self.port,
                auth_token=self.auth_token,
                allow_non_loopback=self.allow_non_loopback,
                max_request_bytes=self.max_request_bytes,
            )
        try:
            self._httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        return None

    def serve_spool(self, spool_dir: Path | str, **kwargs: Any) -> dict[str, Any]:
        kwargs.setdefault("max_request_bytes", self.max_request_bytes)
        return serve_spool_directory(self._service, spool_dir, **kwargs)

    def shutdown(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def close(self) -> None:
        try:
            self.shutdown()
        finally:
            self._service.close()

    def __enter__(self) -> RewardServer:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def _load_symbol(spec: str) -> Any:
    if ":" not in spec:
        raise RewardConfigError(f"Expected 'module:attribute' specification, got {spec!r}")
    mod_name, attr_name = spec.split(":", 1)
    module = importlib.import_module(mod_name)
    value = module
    for part in attr_name.split("."):
        value = getattr(value, part)
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nlop-reward-server",
        description="Serve a domain-agnostic nlop.RewardServer over HTTP or atomic directory spool.",
    )
    parser.add_argument("--scorer", required=True, help="Import spec 'module:attr' for scorer.")
    parser.add_argument(
        "--controls",
        default=None,
        help="Optional import spec 'module:attr' returning a sequence of ControlProbe objects.",
    )
    parser.add_argument(
        "--tool-executor",
        default=None,
        help="Optional import spec 'module:attr' enabling POST /execute_tool (disabled when unset).",
    )
    parser.add_argument("--mode", choices=("http", "spool"), default="http")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--allow-non-loopback", action="store_true")
    parser.add_argument("--auth-token-env", default=None)
    parser.add_argument("--spool-dir", default=None)
    parser.add_argument("--spool-timeout", type=float, default=3600.0)
    parser.add_argument("--evaluator-name", default="nlop-reward")
    parser.add_argument("--evaluator-version", default="0.1.0")
    parser.add_argument("--max-request-bytes", type=int, default=DEFAULT_MAX_REQUEST_BYTES)
    parser.add_argument("--audit-dir", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    auth_token: str | None = None
    if args.auth_token_env is not None:
        auth_token = os.environ.get(args.auth_token_env)
        if not auth_token:
            raise RewardConfigError(f"--auth-token-env {args.auth_token_env!r} is unset or empty")

    if args.mode == "spool" and not args.spool_dir:
        raise RewardConfigError("--mode spool requires --spool-dir")

    scorer = _load_symbol(args.scorer)
    controls = _load_symbol(args.controls) if args.controls else None
    tool_executor = _load_symbol(args.tool_executor) if args.tool_executor else None

    with RewardServer(
        scorer,
        controls=controls,
        tool_executor=tool_executor,
        host=args.host,
        port=args.port,
        auth_token=auth_token,
        allow_non_loopback=args.allow_non_loopback,
        evaluator_name=args.evaluator_name,
        evaluator_version=args.evaluator_version,
        max_request_bytes=args.max_request_bytes,
        audit_dir=args.audit_dir,
    ) as server:
        if args.mode == "spool":
            summary = server.serve_spool(args.spool_dir, timeout=args.spool_timeout)
            print(dump_strict_json(summary).decode("utf-8"), end="", flush=True)
            return
        print(
            dump_strict_json(
                {
                    "status": "listening",
                    "url": server.url,
                    "evaluator_identity": server.evaluator_identity,
                    "fault_policy": FAULT_POLICY_ABORT_NEVER_ZERO,
                }
            ).decode("utf-8"),
            end="",
            file=sys.stderr,
            flush=True,
        )
        server.serve(background=False)


if __name__ == "__main__":
    main()
