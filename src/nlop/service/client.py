"""Tinker-ergonomic pure-stdlib ``ServiceClient``, ``TrainingClient``, ``SamplingClient``, and ``RestClient``."""

from __future__ import annotations

import asyncio
import concurrent.futures
import errno
import http.client
import math
import socket
import ssl
import threading
import time
import urllib.parse
import uuid
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generic, Protocol, TypeVar, runtime_checkable

from nlop.service.checkpoints import parse_checkpoint_uri
from nlop.service.protocol import (
    BLOB_URI_PREFIX,
    HEADER_ADMIN_TOKEN,
    HEADER_EMERGENCY_CHECKPOINT,
    HEADER_IDEMPOTENCY_KEY,
    HEADER_PROTOCOL_VERSION,
    HEADER_SEQ,
    HEADER_SESSION_EPOCH,
    SERVICE_PROTOCOL_VERSION,
    BlobRef,
    canonical_digest,
    dump_strict_json,
    is_loopback_host,
    parse_strict_json,
    raise_for_error_response,
    redact_secrets,
    verify_blob_bytes,
)
from nlop.service.types import (
    AdamParams,
    AmbiguousCommitError,
    CheckpointInfo,
    Datum,
    ForwardBackwardOutput,
    LeaseContext,
    LoraConfig,
    ModelInput,
    ModelMetadata,
    OptimStepResponse,
    SampleResponse,
    SamplerMetadata,
    SamplingParams,
    SequenceOrderError,
    ServerCapabilities,
    ServiceError,
    ServiceUnavailableError,
    ServiceValidationError,
    SessionEpochChangedError,
)

T = TypeVar("T")

_RETRYABLE_TRANSPORT_ERRORS = (
    TimeoutError,
    ConnectionError,
    EOFError,
    http.client.RemoteDisconnected,
    http.client.BadStatusLine,
)

_RETRYABLE_OS_ERRNOS = frozenset(
    {
        errno.EPIPE,
        errno.ECONNRESET,
        errno.ECONNABORTED,
        errno.ETIMEDOUT,
        errno.ENETRESET,
        errno.EAGAIN,
        errno.EWOULDBLOCK,
    }
)


@runtime_checkable
class ServiceTransport(Protocol):
    """Transport abstraction shared by HTTP/UDS and Propagator session relays.

    Implementations MUST return ``(status_code, raw_bytes)`` for all HTTP responses
    (including 4xx/409/5xx) so :class:`ServiceClient` and :class:`TrainingClient`
    can classify structured errors (``LeaseFencedError``, ``SessionEpochChangedError``,
    ``SequenceOrderError``, ``IdempotencyConflictError``) and perform idempotent
    recovery. Any exception raised directly by ``request()`` during a keyed mutation
    is treated by :class:`TrainingClient` as an ambiguous transport outcome so the
    next retry preserves the identical ``(X-Nlop-Idempotency-Key, X-Nlop-Seq)``.
    """

    def request(
        self,
        method: str,
        path: str,
        payload: Mapping[str, Any] | bytes | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> tuple[int, bytes]: ...

    def close(self) -> None: ...


class _UnixHTTPConnection(http.client.HTTPConnection):
    """Stdlib ``http.client.HTTPConnection`` speaking HTTP/1.1 over ``AF_UNIX``."""

    def __init__(self, uds_path: str, timeout: float | None = None) -> None:
        super().__init__("localhost", timeout=timeout)
        self._uds_path = uds_path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        if self.timeout is not None and self.timeout is not socket._GLOBAL_DEFAULT_TIMEOUT:
            sock.settimeout(self.timeout)
        sock.connect(self._uds_path)
        self.sock = sock


class HTTPServiceTransport:
    """Pure-stdlib HTTP/1.1 transport supporting both TCP (``http://``/``https://``) and UDS."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        uds_path: Path | str | None = None,
        auth_token: str | None = None,
        admin_token: str | None = None,
        allow_non_loopback: bool = False,
        timeout_seconds: float = 60.0,
        max_retries: int = 3,
        retry_backoff_seconds: float = 0.05,
        ssl_context: ssl.SSLContext | None = None,
    ) -> None:
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0.0
        ):
            raise ServiceValidationError("timeout_seconds must be finite and positive")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ServiceValidationError("max_retries must be a non-negative integer")
        if (
            isinstance(retry_backoff_seconds, bool)
            or not isinstance(retry_backoff_seconds, (int, float))
            or not math.isfinite(retry_backoff_seconds)
            or retry_backoff_seconds < 0.0
        ):
            raise ServiceValidationError("retry_backoff_seconds must be finite and non-negative")
        if auth_token is not None and (not isinstance(auth_token, str) or not auth_token):
            raise ServiceValidationError("auth_token must be a non-empty string when provided")

        self._uds_path: str | None = None
        self._scheme: str = "http"
        self._host: str = "127.0.0.1"
        self._port: int = 8790
        self._base_path: str = ""
        self._ssl_context = ssl_context

        if uds_path is not None:
            if base_url is not None:
                raise ServiceValidationError("Specify either base_url or uds_path, not both")
            self._uds_path = str(Path(uds_path))
            self._scheme = "unix"
        else:
            url = base_url or "http://127.0.0.1:8790"
            parsed = urllib.parse.urlparse(url)
            if parsed.scheme not in ("http", "https") or not parsed.hostname:
                raise ServiceValidationError(f"Invalid service base_url: {url!r}")
            if not allow_non_loopback and not is_loopback_host(parsed.hostname):
                raise ServiceValidationError(
                    f"Refusing non-loopback service URL {url!r} without allow_non_loopback=True"
                )
            self._scheme = parsed.scheme
            self._host = parsed.hostname
            self._port = parsed.port or (443 if parsed.scheme == "https" else 80)
            self._base_path = parsed.path.rstrip("/")

        self._auth_token = auth_token
        self._admin_token = admin_token
        self.timeout_seconds = float(timeout_seconds)
        self.max_retries = max_retries
        self.retry_backoff_seconds = float(retry_backoff_seconds)

    def _secrets(self) -> tuple[str, ...]:
        items: list[str] = []
        if self._auth_token:
            items.append(self._auth_token)
        if self._admin_token:
            items.append(self._admin_token)
        return tuple(items)

    def _open_connection(self, timeout: float) -> http.client.HTTPConnection:
        if self._uds_path is not None:
            return _UnixHTTPConnection(self._uds_path, timeout=timeout)
        if self._scheme == "https":
            return http.client.HTTPSConnection(
                self._host,
                self._port,
                timeout=timeout,
                context=self._ssl_context,
            )
        return http.client.HTTPConnection(self._host, self._port, timeout=timeout)

    def request(
        self,
        method: str,
        path: str,
        payload: Mapping[str, Any] | bytes | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> tuple[int, bytes]:
        eff_timeout = self.timeout_seconds if timeout is None else float(timeout)
        req_path = f"{self._base_path}{path}" if self._base_path else path
        req_headers: dict[str, str] = {
            HEADER_PROTOCOL_VERSION: SERVICE_PROTOCOL_VERSION,
        }
        if headers:
            req_headers.update({str(k): str(v) for k, v in headers.items()})
        if self._auth_token and not any(k.lower() == "authorization" for k in req_headers):
            req_headers["Authorization"] = f"Bearer {self._auth_token}"

        body: bytes | None = None
        if isinstance(payload, Mapping):
            body = dump_strict_json(payload)
            req_headers.setdefault("Content-Type", "application/json; charset=utf-8")
        elif isinstance(payload, (bytes, bytearray, memoryview)):
            body = bytes(payload)
        elif payload is not None:
            raise ServiceValidationError(f"Unsupported payload type: {type(payload).__name__}")

        if body is not None:
            req_headers["Content-Length"] = str(len(body))
        elif method in ("POST", "PUT", "PATCH"):
            body = b"{}"
            req_headers.setdefault("Content-Type", "application/json; charset=utf-8")
            req_headers["Content-Length"] = str(len(body))

        has_idem_key = any(
            k.lower() == HEADER_IDEMPOTENCY_KEY.lower() for k in req_headers
        )
        can_retry = method == "GET" or has_idem_key
        attempts = (self.max_retries + 1) if can_retry else 1

        last_exc: Exception | None = None
        for attempt in range(attempts):
            conn = self._open_connection(eff_timeout)
            try:
                conn.request(method, req_path, body=body, headers=req_headers)
                resp = conn.getresponse()
                raw = resp.read()
                return int(resp.status), raw
            except _RETRYABLE_TRANSPORT_ERRORS as exc:
                last_exc = exc
                if attempt + 1 < attempts:
                    if self.retry_backoff_seconds > 0.0:
                        time.sleep(self.retry_backoff_seconds * (2**attempt))
                    continue
                break
            except OSError as exc:
                if exc.errno in _RETRYABLE_OS_ERRNOS:
                    last_exc = exc
                    if attempt + 1 < attempts:
                        if self.retry_backoff_seconds > 0.0:
                            time.sleep(self.retry_backoff_seconds * (2**attempt))
                        continue
                    break
                msg = redact_secrets(
                    f"Service transport failure for {method} {path}: {exc}",
                    extra_secrets=self._secrets(),
                )
                raise ServiceUnavailableError(msg) from exc
            except http.client.HTTPException as exc:
                msg = redact_secrets(
                    f"Service transport failure for {method} {path}: {exc}",
                    extra_secrets=self._secrets(),
                )
                raise ServiceUnavailableError(msg) from exc
            finally:
                try:
                    conn.close()
                except Exception:
                    pass

        msg = redact_secrets(
            f"Service transport failed after {attempts} attempt(s) for {method} {path}: {last_exc}",
            extra_secrets=self._secrets(),
        )
        raise ServiceUnavailableError(msg) from last_exc

    def close(self) -> None:
        return


class APIFuture(Generic[T]):
    """Dual sync/async future supporting both ``.result(timeout=...)`` and ``await future``."""

    def __init__(self, future: concurrent.futures.Future[T]) -> None:
        self._future = future

    @classmethod
    def from_value(cls, value: T) -> APIFuture[T]:
        fut: concurrent.futures.Future[T] = concurrent.futures.Future()
        fut.set_result(value)
        return cls(fut)

    def result(self, timeout: float | None = None) -> T:
        return self._future.result(timeout=timeout)

    def exception(self, timeout: float | None = None) -> BaseException | None:
        return self._future.exception(timeout=timeout)

    def done(self) -> bool:
        return self._future.done()

    def cancelled(self) -> bool:
        return self._future.cancelled()

    def cancel(self) -> bool:
        return self._future.cancel()

    def __await__(self) -> Generator[Any, None, T]:
        return asyncio.wrap_future(self._future).__await__()


def _coerce_model_input(prompt: ModelInput | Sequence[int]) -> ModelInput:
    if isinstance(prompt, ModelInput):
        return prompt
    return ModelInput.from_ints(prompt)


_RETRYABLE_BLOB_GET_STATUS_CODES = frozenset({401, 403, 408, 429, 500, 502, 503, 504})


@dataclass
class _PendingAmbiguousOp:
    path: str
    payload_digest: str
    idem_key: str
    seq: int
    epoch: int
    is_load_state: bool = False
    result_ref_envelope: dict[str, Any] | None = None
    shared_seq: bool = False


class TrainingClient:
    """Tinker-ergonomic training client with strict single-queue FIFO ordering and epoch tracking."""

    def __init__(
        self,
        service_client: ServiceClient,
        metadata: ModelMetadata,
    ) -> None:
        self._client = service_client
        self.model_id: str = metadata.model_id
        self.metadata: ModelMetadata = metadata
        self._session_epoch: int = metadata.session_epoch
        self._next_seq: int = metadata.next_seq
        self._pending_ambiguous: _PendingAmbiguousOp | None = None
        self._pending_moved_on: bool = False
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix=f"nlop-train-{self.model_id[:8]}",
        )
        self._closed = False

    @property
    def session_epoch(self) -> int:
        return self._session_epoch

    @property
    def next_seq(self) -> int:
        return self._next_seq

    def _sync_session_from_server(self) -> dict[str, Any]:
        info = self._client._request_json(
            "GET",
            f"/v1/models/{self.model_id}",
            mutating=False,
        )
        if isinstance(info.get("session_epoch"), int):
            self._session_epoch = int(info["session_epoch"])
        if isinstance(info.get("next_seq"), int):
            self._next_seq = int(info["next_seq"])
        self._pending_ambiguous = None
        self._pending_moved_on = False
        return info

    def sync_session(self) -> APIFuture[dict[str, Any]]:
        """Reconcile authoritative ``(session_epoch, next_seq, step)`` from the server."""
        return self._submit_ordered(self._sync_session_from_server)

    def _submit_ordered(self, fn: Callable[[], T]) -> APIFuture[T]:
        if self._closed:
            raise ServiceError(f"TrainingClient for model {self.model_id!r} is closed")
        return APIFuture(self._executor.submit(fn))

    def _resolve_committed_blob(self, pending: _PendingAmbiguousOp) -> dict[str, Any]:
        assert pending.result_ref_envelope is not None
        try:
            resolved = self._client._resolve_result_ref(pending.result_ref_envelope)
        except ServiceError as exc:
            if (
                isinstance(exc, ServiceUnavailableError)
                or exc.status_code in _RETRYABLE_BLOB_GET_STATUS_CODES
                or exc.status_code >= 500
            ):
                # I1: Retryable blob GET error (auth refresh 401/403, timeout 408,
                # rate-limit 429, or 5xx): keep _pending_ambiguous (with result_ref_envelope)
                # intact and do NOT advance _next_seq so exact retry re-fetches the blob
                # directly without re-executing the already-committed mutation!
                self._pending_ambiguous = pending
                self._pending_moved_on = False
                raise
            # I1: Permanent or corrupt blob GET failure (404, 410, SHA-256/size integrity
            # mismatch, JSON parse error, or other non-retryable 4xx): the mutation already
            # committed (HTTP 200), so advance _next_seq, clear pending, and raise
            # AmbiguousCommitError(committed=True) so the caller never double-applies!
            self._pending_ambiguous = None
            self._pending_moved_on = False
            if pending.is_load_state:
                self._next_seq = 1
            else:
                self._next_seq = pending.seq + 1
            raise AmbiguousCommitError(
                f"Mutation at seq {pending.seq} committed (HTTP 200), but fetching/verifying "
                f"its spilled result_ref blob failed permanently: {exc}",
                committed=True,
                current_op_sent=True,
                seq=pending.seq,
                expected_seq=self._next_seq,
                details={
                    "blob_error_code": exc.error_code,
                    "blob_status_code": exc.status_code,
                },
            ) from exc
        except Exception:
            # Transient transport error on blob GET (TimeoutError, OSError, custom transport):
            # keep pending intact so exact retry re-fetches the blob directly!
            self._pending_ambiguous = pending
            self._pending_moved_on = False
            raise

        self._pending_ambiguous = None
        self._pending_moved_on = False
        if pending.is_load_state:
            self._session_epoch = int(resolved.get("session_epoch", self._session_epoch + 1))
            self._next_seq = int(resolved.get("next_seq", 1))
        else:
            self._next_seq = pending.seq + 1
        return resolved

    def _ordered_mutation(
        self,
        path: str,
        payload: Mapping[str, Any],
        *,
        is_load_state: bool = False,
        extra_headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        payload_digest = canonical_digest(payload)
        is_exact_retry = False
        is_shared_seq = False
        pending = self._pending_ambiguous
        if pending is not None:
            if pending.path == path and pending.payload_digest == payload_digest:
                # Exact retry of a timed-out/5xx/blob-error op!
                self._pending_moved_on = False
                if pending.result_ref_envelope is not None:
                    # R3-1 / I1: POST already returned 200 with result_ref; re-fetch blob ONLY!
                    return self._resolve_committed_blob(pending)
                is_exact_retry = True
                is_shared_seq = pending.shared_seq
                idem_key = pending.idem_key
                self._next_seq = pending.seq
                self._session_epoch = pending.epoch
            else:
                # Moving on to a DIFFERENT op after an ambiguous outcome (R3-2 / B2 / N1).
                if pending.result_ref_envelope is not None:
                    self._pending_ambiguous = None
                    self._pending_moved_on = False
                    if not pending.is_load_state:
                        self._next_seq = pending.seq + 1
                    raise AmbiguousCommitError(
                        f"Previously spilled mutation at seq {pending.seq} already committed "
                        "(HTTP 200), but its result was not delivered",
                        committed=True,
                        current_op_sent=False,
                        seq=pending.seq,
                        expected_seq=pending.seq + 1,
                    )

                self._pending_moved_on = True
                try:
                    info = self._client._request_json(
                        "GET",
                        f"/v1/models/{self.model_id}",
                        mutating=False,
                    )
                except Exception:
                    info = None

                if isinstance(info, Mapping):
                    srv_epoch = info.get("session_epoch")
                    srv_next_seq = info.get("next_seq")
                    srv_step = info.get("step")
                    srv_restored = info.get("restored_step")
                    if (
                        isinstance(srv_epoch, int)
                        and not isinstance(srv_epoch, bool)
                        and srv_epoch != self._session_epoch
                    ):
                        # R3-2: NEVER silently adopt a restored epoch!
                        self._pending_ambiguous = None
                        self._pending_moved_on = False
                        restored_val = (
                            srv_restored
                            if isinstance(srv_restored, int)
                            else (srv_step if isinstance(srv_step, int) else None)
                        )
                        raise SessionEpochChangedError(
                            f"Server session_epoch changed from {self._session_epoch} to "
                            f"{srv_epoch}; explicit sync_session() or load_state() required",
                            restored_step=restored_val,
                            current_epoch=srv_epoch,
                        )
                    if (
                        isinstance(srv_next_seq, int)
                        and not isinstance(srv_next_seq, bool)
                        and (
                            srv_next_seq == pending.seq + 1
                            or (pending.shared_seq and srv_next_seq > pending.seq)
                        )
                    ):
                        # R3-2 / N1: An unresolved op at pending.seq committed on server ->
                        # advance _next_seq, clear pending, and inform caller once!
                        self._next_seq = srv_next_seq
                        self._pending_ambiguous = None
                        self._pending_moved_on = False
                        detail_msg = (
                            f"An unresolved earlier mutation at seq {pending.seq} committed on "
                            f"server (next_seq={srv_next_seq}); current operation was not sent"
                            if pending.shared_seq
                            else f"Previously timed-out mutation at seq {pending.seq} committed on "
                            f"server (next_seq={srv_next_seq})"
                        )
                        raise AmbiguousCommitError(
                            detail_msg,
                            committed=True,
                            current_op_sent=False,
                            seq=pending.seq,
                            expected_seq=srv_next_seq,
                        )
                    # B2 / N1: When srv_next_seq == pending.seq (or GET resync failed), the
                    # timed-out op may STILL be executing behind the server's per-model lock!
                    # Keep _pending_ambiguous and _pending_moved_on intact and mark shared_seq
                    # on any subsequent timeout at this seq so retrying the moved-on op can
                    # NEVER falsely attribute the earlier op's commit to the moved-on op!

                is_shared_seq = True
                idem_key = uuid.uuid4().hex
        else:
            self._pending_moved_on = False
            idem_key = uuid.uuid4().hex

        def _send_once(cur_key: str) -> tuple[dict[str, Any], int, int]:
            sent_seq = self._next_seq
            sent_epoch = self._session_epoch
            headers: dict[str, str] = {
                HEADER_IDEMPOTENCY_KEY: cur_key,
                HEADER_SESSION_EPOCH: str(sent_epoch),
                HEADER_SEQ: str(sent_seq),
            }
            if extra_headers:
                headers.update(extra_headers)
            raw_data = self._client._request_raw_json(
                "POST",
                path,
                payload=payload,
                headers=headers,
                mutating=True,
                idempotency_key=cur_key,
            )
            return raw_data, sent_seq, sent_epoch

        cur_seq = self._next_seq
        cur_epoch = self._session_epoch
        try:
            raw_data, cur_seq, cur_epoch = _send_once(idem_key)
        except SequenceOrderError as exc:
            # Relay-gap sequence_out_of_order / relay_sequence_gap lacks details.expected_seq
            # -> NEVER silently resync or replay!
            expected_seq = exc.details.get("expected_seq")
            has_valid_expected = (
                exc.error_code != "relay_sequence_gap"
                and isinstance(expected_seq, int)
                and not isinstance(expected_seq, bool)
                and expected_seq >= 1
            )
            exp_epoch = exc.details.get("session_epoch")
            if (
                has_valid_expected
                and isinstance(exp_epoch, int)
                and not isinstance(exp_epoch, bool)
                and exp_epoch != self._session_epoch
            ):
                self._pending_ambiguous = None
                self._pending_moved_on = False
                raise SessionEpochChangedError(
                    f"Server session_epoch changed from {self._session_epoch} to {exp_epoch}",
                    current_epoch=exp_epoch,
                ) from exc
            committed_key_raw = exc.details.get("committed_idempotency_key")
            committed_key = (
                committed_key_raw
                if isinstance(committed_key_raw, str) and committed_key_raw
                else None
            )
            if has_valid_expected and expected_seq > cur_seq:
                different_key_committed = committed_key is not None and committed_key != idem_key
                pending_shared = pending is not None and pending.shared_seq
                if (
                    different_key_committed
                    or pending_shared
                    or (self._pending_moved_on and pending is not None)
                ):
                    self._next_seq = expected_seq
                    self._pending_ambiguous = None
                    self._pending_moved_on = False
                    raise AmbiguousCommitError(
                        f"An earlier mutation at seq {cur_seq} committed on server "
                        f"(expected_seq={expected_seq}); current operation was not applied",
                        committed=True,
                        current_op_sent=False,
                        seq=cur_seq,
                        expected_seq=expected_seq,
                        details=(
                            {"committed_idempotency_key": committed_key}
                            if committed_key is not None
                            else None
                        ),
                    ) from exc
                if (
                    is_exact_retry
                    and expected_seq == cur_seq + 1
                    and not pending_shared
                    and (committed_key is None or committed_key == idem_key)
                ):
                    self._next_seq = expected_seq
                    self._pending_ambiguous = None
                    self._pending_moved_on = False
                    raise AmbiguousCommitError(
                        f"Mutation at seq {cur_seq} committed on server "
                        f"(expected_seq={expected_seq}), "
                        "but its cached response was evicted before retry",
                        committed=True,
                        current_op_sent=True,
                        seq=cur_seq,
                        expected_seq=expected_seq,
                        details=(
                            {"committed_idempotency_key": committed_key}
                            if committed_key is not None
                            else None
                        ),
                    ) from exc
            if self._pending_ambiguous is not None and self._pending_ambiguous.idem_key == idem_key:
                self._pending_ambiguous = None
            self._pending_moved_on = False
            raise
        except ServiceError as exc:
            if isinstance(exc, SessionEpochChangedError):
                self._pending_ambiguous = None
                self._pending_moved_on = False
            elif isinstance(exc, ServiceUnavailableError) or exc.status_code >= 500:
                self._pending_moved_on = False
                self._pending_ambiguous = _PendingAmbiguousOp(
                    path=path,
                    payload_digest=payload_digest,
                    idem_key=idem_key,
                    seq=cur_seq,
                    epoch=cur_epoch,
                    is_load_state=is_load_state,
                    shared_seq=is_shared_seq,
                )
            elif (
                self._pending_ambiguous is not None
                and self._pending_ambiguous.idem_key == idem_key
            ):
                if not self._pending_ambiguous.shared_seq:
                    self._pending_ambiguous = None
                self._pending_moved_on = False
            else:
                self._pending_moved_on = False
            raise
        except Exception:
            # Treat ANY non-ServiceError transport exception (TimeoutError, OSError, custom
            # relay error) as ambiguous so the next retry reuses identical (key, seq).
            self._pending_moved_on = False
            self._pending_ambiguous = _PendingAmbiguousOp(
                path=path,
                payload_digest=payload_digest,
                idem_key=idem_key,
                seq=cur_seq,
                epoch=cur_epoch,
                is_load_state=is_load_state,
                shared_seq=is_shared_seq,
            )
            raise

        # R3-1 / I1: For spilled responses, preserve _pending_ambiguous with result_ref_envelope
        # until _resolve_committed_blob finishes (so retryable blob GET failures NEVER double-apply!).
        if raw_data.get("result_ref") is not None:
            self._pending_moved_on = False
            pending_with_ref = _PendingAmbiguousOp(
                path=path,
                payload_digest=payload_digest,
                idem_key=idem_key,
                seq=cur_seq,
                epoch=cur_epoch,
                is_load_state=is_load_state,
                result_ref_envelope=dict(raw_data),
            )
            return self._resolve_committed_blob(pending_with_ref)

        self._pending_ambiguous = None
        self._pending_moved_on = False
        if is_load_state:
            self._session_epoch = int(raw_data.get("session_epoch", self._session_epoch + 1))
            self._next_seq = int(raw_data.get("next_seq", 1))
        else:
            self._next_seq = cur_seq + 1
        return raw_data

    def forward(
        self,
        data: Sequence[Datum],
        loss_fn: str = "cross_entropy",
        loss_fn_config: Mapping[str, Any] | None = None,
    ) -> APIFuture[ForwardBackwardOutput]:
        payload: dict[str, Any] = {
            "datums": [d.to_dict() for d in data],
            "loss_fn": loss_fn,
        }
        if loss_fn_config is not None:
            payload["loss_fn_config"] = dict(loss_fn_config)

        def _run() -> ForwardBackwardOutput:
            resp = self._client._request_json(
                "POST",
                f"/v1/models/{self.model_id}/forward",
                payload=payload,
                mutating=False,
            )
            return ForwardBackwardOutput.from_dict(resp)

        return self._submit_ordered(_run)

    forward_async = forward

    def forward_backward(
        self,
        data: Sequence[Datum],
        loss_fn: str = "cross_entropy",
        loss_fn_config: Mapping[str, Any] | None = None,
    ) -> APIFuture[ForwardBackwardOutput]:
        payload: dict[str, Any] = {
            "datums": [d.to_dict() for d in data],
            "loss_fn": loss_fn,
        }
        if loss_fn_config is not None:
            payload["loss_fn_config"] = dict(loss_fn_config)

        def _run() -> ForwardBackwardOutput:
            resp = self._ordered_mutation(
                f"/v1/models/{self.model_id}/forward_backward",
                payload,
            )
            return ForwardBackwardOutput.from_dict(resp)

        return self._submit_ordered(_run)

    forward_backward_async = forward_backward

    def optim_step(
        self,
        adam_params: AdamParams | None = None,
    ) -> APIFuture[OptimStepResponse]:
        params = adam_params or AdamParams()
        payload = {"adam_params": params.to_dict()}

        def _run() -> OptimStepResponse:
            resp = self._ordered_mutation(
                f"/v1/models/{self.model_id}/optim_step",
                payload,
            )
            return OptimStepResponse.from_dict(resp)

        return self._submit_ordered(_run)

    optim_step_async = optim_step

    def save_state(
        self,
        name: str,
        *,
        metadata: Mapping[str, Any] | None = None,
        emergency: bool = False,
    ) -> APIFuture[CheckpointInfo]:
        payload: dict[str, Any] = {"name": name, "emergency": bool(emergency)}
        if metadata is not None:
            payload["metadata"] = dict(metadata)
        extra_headers = {HEADER_EMERGENCY_CHECKPOINT: "1"} if emergency else None

        def _run() -> CheckpointInfo:
            resp = self._ordered_mutation(
                f"/v1/models/{self.model_id}/save_state",
                payload,
                extra_headers=extra_headers,
            )
            return CheckpointInfo.from_dict(resp)

        return self._submit_ordered(_run)

    save_state_async = save_state

    def load_state(
        self,
        uri: str,
        *,
        load_optimizer: bool = True,
        expected_manifest_sha256: str | None = None,
    ) -> APIFuture[ModelMetadata]:
        payload: dict[str, Any] = {
            "checkpoint_uri": uri,
            "load_optimizer": bool(load_optimizer),
        }
        if expected_manifest_sha256 is not None:
            payload["expected_manifest_sha256"] = expected_manifest_sha256

        def _run() -> ModelMetadata:
            resp = self._ordered_mutation(
                f"/v1/models/{self.model_id}/load_state",
                payload,
                is_load_state=True,
            )
            self.metadata = ModelMetadata.from_dict(resp)
            return self.metadata

        return self._submit_ordered(_run)

    load_state_async = load_state

    def save_weights_for_sampler(
        self,
        name: str,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> APIFuture[CheckpointInfo]:
        payload: dict[str, Any] = {"name": name}
        if metadata is not None:
            payload["metadata"] = dict(metadata)

        def _run() -> CheckpointInfo:
            resp = self._ordered_mutation(
                f"/v1/models/{self.model_id}/save_weights_for_sampler",
                payload,
            )
            return CheckpointInfo.from_dict(resp)

        return self._submit_ordered(_run)

    save_weights_for_sampler_async = save_weights_for_sampler

    def save_weights_and_get_sampling_client(
        self,
        name: str | None = None,
    ) -> SamplingClient:
        snap_name = name or f"sampler-{uuid.uuid4().hex[:8]}"
        ckpt = self.save_weights_for_sampler(snap_name).result()
        return self._client.create_sampling_client(
            base_model=ckpt.base_model,
            checkpoint_uri=ckpt.uri,
            expected_manifest_sha256=ckpt.manifest_sha256,
        )

    def save_weights_and_get_sampling_client_async(
        self,
        name: str | None = None,
    ) -> APIFuture[SamplingClient]:
        return APIFuture(
            self._client._pool.submit(self.save_weights_and_get_sampling_client, name)
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._executor.shutdown(wait=True)
        try:
            self._client._request_json(
                "DELETE",
                f"/v1/models/{self.model_id}",
                mutating=True,
            )
        except ServiceError:
            pass

    def __enter__(self) -> TrainingClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class SamplingClient:
    """Tinker-ergonomic sampling client supporting concurrent async rollouts and logprobs."""

    def __init__(
        self,
        service_client: ServiceClient,
        metadata: SamplerMetadata,
    ) -> None:
        self._client = service_client
        self.sampler_id: str = metadata.sampler_id
        self.metadata: SamplerMetadata = metadata
        self._closed = False

    def sample(
        self,
        prompt: ModelInput | Sequence[int],
        num_samples: int = 1,
        sampling_params: SamplingParams | None = None,
        include_prompt_logprobs: bool = False,
    ) -> APIFuture[SampleResponse]:
        if self._closed:
            raise ServiceError(f"SamplingClient for sampler {self.sampler_id!r} is closed")
        model_input = _coerce_model_input(prompt)
        params = sampling_params or SamplingParams()
        payload = {
            "prompt": model_input.to_dict(),
            "num_samples": num_samples,
            "sampling_params": params.to_dict(),
            "include_prompt_logprobs": bool(include_prompt_logprobs),
        }

        def _run() -> SampleResponse:
            resp = self._client._request_json(
                "POST",
                f"/v1/samplers/{self.sampler_id}/sample",
                payload=payload,
                mutating=False,
            )
            return SampleResponse.from_dict(resp)

        return APIFuture(self._client._pool.submit(_run))

    sample_async = sample

    def compute_logprobs(
        self,
        prompt: ModelInput | Sequence[int],
    ) -> APIFuture[list[float | None]]:
        if self._closed:
            raise ServiceError(f"SamplingClient for sampler {self.sampler_id!r} is closed")
        model_input = _coerce_model_input(prompt)
        payload = {"prompt": model_input.to_dict()}

        def _run() -> list[float | None]:
            resp = self._client._request_json(
                "POST",
                f"/v1/samplers/{self.sampler_id}/compute_logprobs",
                payload=payload,
                mutating=False,
            )
            raw_lps = resp.get("logprobs")
            if not isinstance(raw_lps, list):
                raise ServiceValidationError("compute_logprobs response missing 'logprobs' list")
            out: list[float | None] = []
            for idx, v in enumerate(raw_lps):
                if v is None:
                    out.append(None)
                elif isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                    out.append(float(v))
                else:
                    raise ServiceValidationError(f"Invalid logprob at index {idx}: {v!r}")
            return out

        return APIFuture(self._client._pool.submit(_run))

    compute_logprobs_async = compute_logprobs

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._client._request_json(
                "DELETE",
                f"/v1/samplers/{self.sampler_id}",
                mutating=True,
            )
        except ServiceError:
            pass

    def __enter__(self) -> SamplingClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class RestClient:
    """REST metadata client for checkpoints, server capabilities, and health."""

    def __init__(self, service_client: ServiceClient) -> None:
        self._client = service_client

    def list_checkpoints(
        self,
        *,
        kind: str | None = None,
        model_id: str | None = None,
    ) -> APIFuture[list[CheckpointInfo]]:
        params: dict[str, str] = {}
        if kind is not None:
            params["kind"] = kind
        if model_id is not None:
            params["model_id"] = model_id
        qs = f"?{urllib.parse.urlencode(params)}" if params else ""

        def _run() -> list[CheckpointInfo]:
            resp = self._client._request_json("GET", f"/v1/checkpoints{qs}", mutating=False)
            raw_items = resp.get("checkpoints", [])
            if not isinstance(raw_items, list):
                raise ServiceValidationError("list_checkpoints response missing 'checkpoints' list")
            return [CheckpointInfo.from_dict(item) for item in raw_items]

        return APIFuture(self._client._pool.submit(_run))

    list_checkpoints_async = list_checkpoints

    def get_checkpoint(self, checkpoint_id: str) -> APIFuture[CheckpointInfo]:
        return APIFuture(self._client._pool.submit(self._client._get_checkpoint_sync, checkpoint_id))

    get_checkpoint_async = get_checkpoint

    def get_server_capabilities(self) -> APIFuture[ServerCapabilities]:
        return self._client.get_server_capabilities_async()

    def health(self) -> APIFuture[dict[str, Any]]:
        return APIFuture(self._client._pool.submit(self._client.health))


class ServiceClient:
    """Top-level entry point for ``nlop.service`` LoRA training, sampling, and checkpoint APIs."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        uds_path: Path | str | None = None,
        auth_token: str | None = None,
        admin_token: str | None = None,
        allow_non_loopback: bool = False,
        lease: LeaseContext | None = None,
        lease_id: str | None = None,
        fencing_token: int | None = None,
        timeout_seconds: float = 60.0,
        max_retries: int = 3,
        retry_backoff_seconds: float = 0.05,
        transport: ServiceTransport | None = None,
        max_workers: int = 4,
    ) -> None:
        if lease is not None and (lease_id is not None or fencing_token is not None):
            raise ServiceValidationError(
                "Specify either lease=LeaseContext(...) or lease_id/fencing_token, not both"
            )
        if lease is not None:
            resolved_lease: LeaseContext | None = lease
        elif lease_id is not None and fencing_token is not None:
            resolved_lease = LeaseContext(lease_id=lease_id, fencing_token=fencing_token)
        elif lease_id is not None or fencing_token is not None:
            raise ServiceValidationError("Both lease_id and fencing_token are required together")
        else:
            resolved_lease = None

        self._lease_lock = threading.RLock()
        self._lease: LeaseContext | None = resolved_lease
        self._auth_token = auth_token
        self._admin_token = admin_token
        self.timeout_seconds = float(timeout_seconds)

        if transport is not None:
            self._transport: ServiceTransport = transport
            self._owns_transport = False
        else:
            self._transport = HTTPServiceTransport(
                base_url=base_url,
                uds_path=uds_path,
                auth_token=auth_token,
                admin_token=admin_token,
                allow_non_loopback=allow_non_loopback,
                timeout_seconds=timeout_seconds,
                max_retries=max_retries,
                retry_backoff_seconds=retry_backoff_seconds,
            )
            self._owns_transport = True

        self._pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, int(max_workers)),
            thread_name_prefix="nlop-service-client",
        )
        self._closed = False

    def _secrets(self) -> tuple[str, ...]:
        items: list[str] = []
        if self._auth_token:
            items.append(self._auth_token)
        if self._admin_token:
            items.append(self._admin_token)
        return tuple(items)

    @property
    def lease(self) -> LeaseContext | None:
        with self._lease_lock:
            return self._lease

    def update_lease(self, lease_id: str, fencing_token: int) -> LeaseContext:
        ctx = LeaseContext(lease_id=lease_id, fencing_token=fencing_token)
        with self._lease_lock:
            self._lease = ctx
        return ctx

    def _build_headers(
        self,
        *,
        mutating: bool,
        headers: Mapping[str, str] | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, str]:
        out: dict[str, str] = {}
        with self._lease_lock:
            if self._lease is not None:
                out.update(self._lease.to_headers())
        if mutating:
            out[HEADER_IDEMPOTENCY_KEY] = idempotency_key or uuid.uuid4().hex
        if headers:
            out.update({str(k): str(v) for k, v in headers.items()})
        return out

    def _resolve_result_ref(self, data: Mapping[str, Any]) -> dict[str, Any]:
        raw_ref = data.get("result_ref")
        if not isinstance(raw_ref, str) or not raw_ref.startswith(BLOB_URI_PREFIX):
            return dict(data)
        size_bytes = data.get("result_size_bytes")
        ref = BlobRef.parse(
            raw_ref,
            size_bytes=size_bytes if isinstance(size_bytes, int) and not isinstance(size_bytes, bool) else None,
        )
        status, raw_blob = self._transport.request(
            "GET",
            f"/v1/blobs/sha256:{ref.sha256}",
            None,
            self._build_headers(mutating=False),
            self.timeout_seconds,
        )
        if status != 200:
            err_payload = None
            try:
                parsed_err = parse_strict_json(raw_blob)
                if isinstance(parsed_err, Mapping):
                    err_payload = parsed_err
            except ServiceError:
                pass
            raise_for_error_response(status, err_payload, raw_blob, extra_secrets=self._secrets())

        # Mandatory client-side SHA-256 verification before decoding spilled JSON!
        verify_blob_bytes(ref, raw_blob)
        decoded = parse_strict_json(raw_blob)
        if not isinstance(decoded, dict):
            raise ServiceValidationError("Spilled result_ref blob must decode to a JSON object")
        return decoded

    def _request_raw_json(
        self,
        method: str,
        path: str,
        *,
        payload: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        mutating: bool = False,
        idempotency_key: str | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        req_headers = self._build_headers(
            mutating=mutating,
            headers=headers,
            idempotency_key=idempotency_key,
        )
        status, raw = self._transport.request(
            method,
            path,
            payload,
            req_headers,
            self.timeout_seconds if timeout is None else timeout,
        )
        parsed: Any = None
        if raw:
            try:
                parsed = parse_strict_json(raw)
            except ServiceValidationError:
                if status == 200:
                    raise
        if status != 200:
            raise_for_error_response(
                status,
                parsed if isinstance(parsed, Mapping) else None,
                raw,
                extra_secrets=self._secrets(),
            )
        if not isinstance(parsed, dict):
            raise ServiceValidationError(f"Expected JSON object from {method} {path}")
        return parsed

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        payload: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        mutating: bool = False,
        idempotency_key: str | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        parsed = self._request_raw_json(
            method,
            path,
            payload=payload,
            headers=headers,
            mutating=mutating,
            idempotency_key=idempotency_key,
            timeout=timeout,
        )
        if parsed.get("result_ref") is not None:
            return self._resolve_result_ref(parsed)
        return parsed

    def health(self) -> dict[str, Any]:
        return self._request_json("GET", "/v1/health", mutating=False)

    def get_server_capabilities(self) -> ServerCapabilities:
        resp = self._request_json("GET", "/v1/capabilities", mutating=False)
        return ServerCapabilities.from_dict(resp)

    def get_server_capabilities_async(self) -> APIFuture[ServerCapabilities]:
        return APIFuture(self._pool.submit(self.get_server_capabilities))

    def fence_lease(
        self,
        *,
        revoke: bool = False,
        lease_id: str | None = None,
        fencing_token: int | None = None,
        reason: str | None = None,
        admin_token: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"revoke": bool(revoke)}
        if lease_id is not None:
            payload["lease_id"] = lease_id
        if fencing_token is not None:
            payload["fencing_token"] = fencing_token
        if reason is not None:
            payload["reason"] = reason
        eff_admin = admin_token if admin_token is not None else self._admin_token
        extra_hdrs = {HEADER_ADMIN_TOKEN: eff_admin} if eff_admin else None
        return self._request_json(
            "POST",
            "/v1/lease/fence",
            payload=payload,
            headers=extra_hdrs,
            mutating=False,
        )

    def _get_checkpoint_sync(self, checkpoint_id: str) -> CheckpointInfo:
        cid = checkpoint_id
        if cid.startswith("nlop://checkpoints/"):
            _, cid = parse_checkpoint_uri(cid)
        resp = self._request_json(
            "GET",
            f"/v1/checkpoints/{urllib.parse.quote(cid, safe='')}",
            mutating=False,
        )
        return CheckpointInfo.from_dict(resp)

    def create_lora_training_client(
        self,
        base_model: str,
        *,
        rank: int = 16,
        alpha: float | None = None,
        dropout: float = 0.0,
        target_modules: Sequence[str] = (),
        seed: int | None = None,
        lora_config: LoraConfig | None = None,
        model_family: str = "auto",
        r3_mode: str = "off",
        model_id: str | None = None,
    ) -> TrainingClient:
        cfg = lora_config or LoraConfig(
            rank=rank,
            alpha=alpha,
            dropout=dropout,
            target_modules=tuple(target_modules),
            seed=seed,
            r3_mode=r3_mode,  # type: ignore[arg-type]
        )
        payload: dict[str, Any] = {
            "base_model": base_model,
            "lora_config": cfg.to_dict(),
            "model_family": model_family,
            "r3_mode": r3_mode,
        }
        if seed is not None:
            payload["seed"] = seed
        if model_id is not None:
            payload["model_id"] = model_id
        resp = self._request_json("POST", "/v1/models", payload=payload, mutating=True)
        return TrainingClient(self, ModelMetadata.from_dict(resp))

    def create_lora_training_client_async(
        self,
        base_model: str,
        **kwargs: Any,
    ) -> APIFuture[TrainingClient]:
        return APIFuture(
            self._pool.submit(lambda: self.create_lora_training_client(base_model, **kwargs))
        )

    def create_training_client_from_state(
        self,
        checkpoint_uri: str,
        *,
        base_model: str | None = None,
        lora_config: LoraConfig | None = None,
        rank: int | None = None,
        model_family: str | None = None,
        r3_mode: str | None = None,
        load_optimizer: bool = True,
        model_id: str | None = None,
    ) -> TrainingClient:
        # Query checkpoint directly on the current thread (no nested pool submit -> avoids
        # deadlock when ServiceClient(max_workers=1) calls create_training_client_from_state_async).
        ckpt_info = self._get_checkpoint_sync(checkpoint_uri)
        resolved_base = base_model if base_model is not None else ckpt_info.base_model
        ckpt_meta = ckpt_info.metadata or {}

        saved_lora_raw = ckpt_meta.get("lora_config")
        saved_lora = (
            LoraConfig.from_dict(saved_lora_raw)
            if isinstance(saved_lora_raw, Mapping)
            else None
        )
        resolved_r3 = (
            r3_mode
            if r3_mode is not None
            else (
                str(ckpt_meta["r3_mode"])
                if isinstance(ckpt_meta.get("r3_mode"), str)
                else (saved_lora.r3_mode if saved_lora is not None else "off")
            )
        )
        resolved_family = (
            model_family
            if model_family is not None
            else (
                str(ckpt_meta["model_family"])
                if isinstance(ckpt_meta.get("model_family"), str)
                else "auto"
            )
        )

        if lora_config is not None:
            cfg = lora_config
        elif saved_lora is not None and (rank is None or rank == saved_lora.rank):
            cfg = LoraConfig(
                rank=saved_lora.rank,
                alpha=saved_lora.alpha,
                dropout=saved_lora.dropout,
                target_modules=saved_lora.target_modules,
                seed=saved_lora.seed,
                train_mlp=saved_lora.train_mlp,
                train_attn=saved_lora.train_attn,
                train_unembed=saved_lora.train_unembed,
                r3_mode=resolved_r3,  # type: ignore[arg-type]
            )
        else:
            cfg = LoraConfig(
                rank=16 if rank is None else rank,
                r3_mode=resolved_r3,  # type: ignore[arg-type]
            )

        payload: dict[str, Any] = {
            "base_model": resolved_base,
            "lora_config": cfg.to_dict(),
            "model_family": resolved_family,
            "r3_mode": resolved_r3,
            "init_checkpoint_uri": checkpoint_uri,
            "load_optimizer": bool(load_optimizer),
        }
        if model_id is not None:
            payload["model_id"] = model_id
        resp = self._request_json("POST", "/v1/models", payload=payload, mutating=True)
        return TrainingClient(self, ModelMetadata.from_dict(resp))

    def create_training_client_from_state_async(
        self,
        checkpoint_uri: str,
        **kwargs: Any,
    ) -> APIFuture[TrainingClient]:
        return APIFuture(
            self._pool.submit(
                lambda: self.create_training_client_from_state(checkpoint_uri, **kwargs)
            )
        )

    def create_sampling_client(
        self,
        *,
        base_model: str | None = None,
        model_path: str | None = None,
        checkpoint_uri: str | None = None,
        model_id: str | None = None,
        sampler_id: str | None = None,
        expected_manifest_sha256: str | None = None,
    ) -> SamplingClient:
        payload: dict[str, Any] = {}
        if base_model is not None:
            payload["base_model"] = base_model
        ckpt_ref = checkpoint_uri or model_path
        if ckpt_ref is not None:
            payload["checkpoint_uri"] = ckpt_ref
        if model_id is not None:
            payload["model_id"] = model_id
        if sampler_id is not None:
            payload["sampler_id"] = sampler_id
        if expected_manifest_sha256 is not None:
            payload["expected_manifest_sha256"] = expected_manifest_sha256
        resp = self._request_json("POST", "/v1/samplers", payload=payload, mutating=True)
        return SamplingClient(self, SamplerMetadata.from_dict(resp))

    def create_sampling_client_async(self, **kwargs: Any) -> APIFuture[SamplingClient]:
        return APIFuture(self._pool.submit(lambda: self.create_sampling_client(**kwargs)))

    def create_rest_client(self) -> RestClient:
        return RestClient(self)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._pool.shutdown(wait=True)
        if self._owns_transport:
            self._transport.close()

    def __enter__(self) -> ServiceClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
