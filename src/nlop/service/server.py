"""Lease-fenced, idempotent, strictly ordered HTTP/UDS ``OperatorServiceServer``."""

from __future__ import annotations

import collections
import datetime
import errno
import hmac
import inspect
import ipaddress
import logging
import os
import secrets
import signal
import socket
import socketserver
import stat
import sys
import threading
import time
import urllib.parse
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Literal

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

from nlop.service.checkpoints import (
    CheckpointStore,
    _read_regular_file_nofollow,
    verify_checkpoint_dir,
)
from nlop.service.engine_base import ReferenceCPUEngine, TrainingBackendEngine
from nlop.service.protocol import (
    BLOB_URI_PREFIX,
    DEFAULT_MAX_INLINE_RESPONSE_BYTES,
    DEFAULT_MAX_REQUEST_BYTES,
    HEADER_ADMIN_TOKEN,
    HEADER_EMERGENCY_CHECKPOINT,
    HEADER_FENCING_TOKEN,
    HEADER_IDEMPOTENCY_KEY,
    HEADER_LEASE_ID,
    HEADER_NLPROP_FENCING_TOKEN,
    HEADER_NLPROP_LEASE_ID,
    HEADER_NLPROP_REQUEST_ID,
    HEADER_PROTOCOL_VERSION,
    HEADER_SEQ,
    HEADER_SESSION_EPOCH,
    MIN_NON_LOOPBACK_TOKEN_LEN,
    SERVICE_PROTOCOL_VERSION,
    BlobRef,
    bytes_sha256,
    canonical_digest,
    decode_base64_bytes,
    dump_strict_json,
    error_to_http_payload,
    is_loopback_host,
    is_safe_id,
    is_sha256_hex,
    parse_optional_nonneg_int,
    parse_strict_json,
    redact_secrets,
    resolve_blob_envelopes,
    validate_compute_logprobs_request,
    validate_create_model_request,
    validate_create_sampler_request,
    validate_forward_request,
    validate_lease_fence_request,
    validate_load_state_request,
    validate_optim_step_request,
    validate_sample_request,
    validate_save_state_request,
    validate_save_weights_request,
    verify_blob_bytes,
)
from nlop.service.types import (
    CheckpointInfo,
    CheckpointIntegrityError,
    IdempotencyConflictError,
    LeaseFencedError,
    LoraConfig,
    SequenceOrderError,
    ServerCapabilities,
    ServiceAuthError,
    ServiceError,
    ServiceUnavailableError,
    ServiceValidationError,
    SessionEpochChangedError,
)
from nlop.telemetry import atomic_write_bytes

_UMASK_LOCK = threading.Lock()
logger = logging.getLogger(__name__)
DEFAULT_STAGED_BLOBS_DIR = "/workspace/.nlprop_blobs"
DEFAULT_MAX_STAGED_BLOB_BYTES = 64 * 1024 * 1024
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_PG_INT32_MAX = (1 << 31) - 1
_EPOCH_RANDOM_STRIDE = 1 << 24


def _next_session_epoch(base_epoch: int, *, avoid: tuple[int, ...] = ()) -> int:
    """Return a collision-free session_epoch > base_epoch (clamped within signed INT32)."""
    base = max(1, int(base_epoch))
    if base + _EPOCH_RANDOM_STRIDE <= _PG_INT32_MAX:
        return base + 1 + secrets.randbelow(_EPOCH_RANDOM_STRIDE)
    if base < _PG_INT32_MAX:
        headroom = _PG_INT32_MAX - base
        if headroom >= (1 << 16):
            return base + 1 + secrets.randbelow(headroom)
    forbidden = {base, *avoid}
    while True:
        candidate = secrets.randbelow(_PG_INT32_MAX - 1) + 1
        if candidate not in forbidden:
            return candidate


def _safe_compare_digest(left: str, right: str) -> bool:
    """Constant-time UTF-8 byte comparison immune to non-ASCII ``str`` TypeError."""
    return hmac.compare_digest(left.encode("utf-8"), right.encode("utf-8"))


def _method_accepts_params(fn: Any, required: tuple[str, ...]) -> bool:
    """Inspect ``fn`` signature once to detect optional keyword parameters cleanly."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return True
    return all(name in params for name in required)


def _read_regular_file_capped_nofollow(path: Path, max_bytes: int) -> bytes:
    """Open ``path`` with ``O_NOFOLLOW``, enforce ``max_bytes`` BEFORE full read, return bytes."""
    try:
        fd = os.open(path, os.O_RDONLY | _O_NOFOLLOW)
    except OSError as exc:
        raise CheckpointIntegrityError("Staged blob path rejected") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise CheckpointIntegrityError("Staged blob path rejected")
        if st.st_size > max_bytes:
            raise ServiceValidationError(
                f"Staged blob exceeds max_staged_blob_bytes ({max_bytes})",
                status_code=413,
            )
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ServiceValidationError(
                    f"Staged blob exceeds max_staged_blob_bytes ({max_bytes})",
                    status_code=413,
                )
            chunks.append(chunk)
        return b"".join(chunks)
    except (CheckpointIntegrityError, ServiceValidationError):
        raise
    except OSError as exc:
        raise CheckpointIntegrityError("Staged blob path rejected") from exc
    finally:
        os.close(fd)


class LeaseFence:
    """Thread-safe lease/fencing-token verifier with revocation and optional file/env watcher.

    When neither ``lease_id``, ``fencing_token``, ``lease_file``, nor ``lease_env_prefix`` is
    configured (and the fence has not been revoked), standalone local operation is permitted
    without mandatory lease headers. Once configured or revoked, every mutating call is verified
    fail-closed (HTTP 409 :class:`LeaseFencedError`).
    """

    def __init__(
        self,
        *,
        lease_id: str | None = None,
        fencing_token: int | None = None,
        lease_file: Path | str | None = None,
        lease_env_prefix: str | None = None,
    ) -> None:
        if lease_id is not None and (not isinstance(lease_id, str) or not lease_id.strip()):
            raise ServiceValidationError("lease_id must be a non-empty string when provided")
        if fencing_token is not None and (
            isinstance(fencing_token, bool)
            or not isinstance(fencing_token, int)
            or fencing_token < 0
        ):
            raise ServiceValidationError("fencing_token must be a non-negative integer")

        self._lock = threading.RLock()
        self._lease_id: str | None = lease_id.strip() if isinstance(lease_id, str) else None
        self._fencing_token: int | None = fencing_token
        self._revoked: bool = False
        self._revoked_at_token: int | None = None
        self._revoked_reason: str | None = None
        self._file_unreadable: bool = False
        self._file_unreadable_reason: str | None = None
        self._lease_file: Path | None = Path(lease_file) if lease_file is not None else None
        self._lease_env_prefix: str | None = (
            lease_env_prefix.strip()
            if isinstance(lease_env_prefix, str) and lease_env_prefix.strip()
            else None
        )

    def _read_lease_file_doc(self, path: Path) -> Mapping[str, Any] | None:
        """Read ``lease_file`` safely, tolerating transient mid-write empty/partial reads."""
        for attempt in range(3):
            if path.is_symlink() or not path.is_file():
                self._file_unreadable = True
                self._file_unreadable_reason = "lease_file_missing_or_symlink"
                return None
            try:
                raw = _read_regular_file_nofollow(path)
                if not raw.strip():
                    if attempt < 2:
                        time.sleep(0.01)
                        continue
                    self._file_unreadable = True
                    self._file_unreadable_reason = "lease_file_empty"
                    return None
                doc = parse_strict_json(raw)
            except ServiceError:
                if attempt < 2:
                    time.sleep(0.01)
                    continue
                self._file_unreadable = True
                self._file_unreadable_reason = "lease_file_unreadable"
                return None
            if not isinstance(doc, Mapping):
                self._file_unreadable = True
                self._file_unreadable_reason = "lease_file_invalid"
                return None
            self._file_unreadable = False
            self._file_unreadable_reason = None
            return doc
        return None

    def _refresh_locked(self) -> None:
        if self._lease_file is not None:
            doc = self._read_lease_file_doc(self._lease_file)
            if doc is not None:
                file_lid = doc.get("lease_id")
                file_tok_raw = doc.get("fencing_token")
                file_tok = (
                    file_tok_raw
                    if isinstance(file_tok_raw, int)
                    and not isinstance(file_tok_raw, bool)
                    and file_tok_raw >= 0
                    else None
                )
                file_revoked = doc.get("revoked") is True
                if file_revoked:
                    if file_tok is not None and (
                        self._fencing_token is None or file_tok >= self._fencing_token
                    ):
                        self._fencing_token = file_tok
                    self._revoked = True
                    self._revoked_at_token = self._fencing_token
                    self._revoked_reason = str(doc.get("reason") or "lease_file_revoked")
                else:
                    if self._revoked:
                        # Valid rotated lease file can un-revoke ONLY with strictly higher token!
                        if (
                            file_tok is not None
                            and self._revoked_at_token is not None
                            and file_tok > self._revoked_at_token
                        ):
                            self._fencing_token = file_tok
                            if isinstance(file_lid, str) and file_lid.strip():
                                self._lease_id = file_lid.strip()
                            self._revoked = False
                            self._revoked_at_token = None
                            self._revoked_reason = None
                    else:
                        if file_tok is not None and (
                            self._fencing_token is None or file_tok >= self._fencing_token
                        ):
                            self._fencing_token = file_tok
                            if isinstance(file_lid, str) and file_lid.strip():
                                self._lease_id = file_lid.strip()
                        elif (
                            file_tok is None
                            and isinstance(file_lid, str)
                            and file_lid.strip()
                            and self._lease_id is None
                        ):
                            self._lease_id = file_lid.strip()

        if self._lease_env_prefix is not None:
            prefix = self._lease_env_prefix
            rev = os.environ.get(f"{prefix}_REVOKED", "").strip().lower()
            if rev in ("1", "true", "yes"):
                self._revoked = True
                self._revoked_at_token = self._fencing_token
                self._revoked_reason = "lease_env_revoked"
                return
            env_lid = os.environ.get(f"{prefix}_LEASE_ID", "").strip()
            env_tok = os.environ.get(f"{prefix}_FENCING_TOKEN", "").strip()
            tok_val = int(env_tok) if (env_tok and env_tok.isdigit()) else None
            if not self._revoked:
                if env_lid:
                    self._lease_id = env_lid
                if tok_val is not None and (
                    self._fencing_token is None or tok_val >= self._fencing_token
                ):
                    self._fencing_token = tok_val

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            self._refresh_locked()
            return {
                "active": bool(
                    self._revoked
                    or self._file_unreadable
                    or self._lease_id is not None
                    or self._fencing_token is not None
                ),
                "lease_id": self._lease_id,
                "fencing_token": self._fencing_token,
                "revoked": bool(self._revoked or self._file_unreadable),
                "revoked_reason": self._revoked_reason or self._file_unreadable_reason,
            }

    def public_status(self) -> dict[str, bool]:
        """Return safe unauthenticated status booleans with ZERO token/ID disclosure."""
        snap = self.snapshot()
        return {
            "active": bool(snap["active"]),
            "revoked": bool(snap["revoked"]),
        }

    def verify(self, req_lease_id: str | None, req_fencing_token: int | None) -> None:
        """Fail closed with :class:`LeaseFencedError` if lease/token is stale, wrong, or revoked."""
        with self._lock:
            self._refresh_locked()
            if self._file_unreadable:
                raise LeaseFencedError(
                    "Lease file is missing, symlinked, or unreadable",
                    details={"revoked": True},
                )
            if self._revoked:
                raise LeaseFencedError(
                    "Lease is revoked",
                    details={"revoked": True},
                )
            if self._lease_id is None and self._fencing_token is None:
                return
            if self._lease_id is not None:
                if not req_lease_id or not _safe_compare_digest(req_lease_id, self._lease_id):
                    raise LeaseFencedError(
                        "Missing or mismatched lease_id for leased server",
                        details={"lease_mismatch": True},
                    )
            if self._fencing_token is not None:
                if req_fencing_token is None:
                    raise LeaseFencedError(
                        "Missing fencing_token for leased server",
                        details={"fencing_token_missing": True},
                    )
                if req_fencing_token != self._fencing_token:
                    raise LeaseFencedError(
                        "Stale or mismatched fencing_token for leased server",
                        details={"fencing_token_mismatch": True},
                    )

    def update(
        self,
        *,
        revoke: bool = False,
        lease_id: str | None = None,
        fencing_token: int | None = None,
        reason: str | None = None,
        is_admin: bool = False,
    ) -> dict[str, Any]:
        """Strictly monotonic lease fence: revoke permanently or advance with higher token."""
        with self._lock:
            self._refresh_locked()
            if revoke:
                self._revoked = True
                if self._fencing_token is not None:
                    self._revoked_at_token = (
                        self._fencing_token
                        if self._revoked_at_token is None
                        else max(self._revoked_at_token, self._fencing_token)
                    )
                self._revoked_reason = self._revoked_reason or reason or "revoked"
                return self.public_status()

            if self._revoked:
                # Once revoked, clearing revocation requires BOTH admin auth AND strictly higher token!
                min_prev = (
                    self._revoked_at_token
                    if self._revoked_at_token is not None
                    else self._fencing_token
                )
                if not is_admin or fencing_token is None or (
                    min_prev is not None and fencing_token <= min_prev
                ):
                    raise LeaseFencedError(
                        "Cannot un-revoke a revoked lease without admin auth and strictly "
                        "higher fencing_token",
                        details={"revoked": True},
                    )
                self._fencing_token = fencing_token
                if lease_id is not None:
                    self._lease_id = lease_id
                self._revoked = False
                self._revoked_at_token = None
                self._revoked_reason = None
                return self.public_status()

            if fencing_token is not None:
                if self._fencing_token is not None and fencing_token < self._fencing_token:
                    raise LeaseFencedError(
                        "Cannot regress fencing_token on an active lease",
                        details={"fencing_token_regression": True},
                    )
                self._fencing_token = fencing_token
            if lease_id is not None:
                if (
                    self._lease_id is not None
                    and not _safe_compare_digest(lease_id, self._lease_id)
                ):
                    if fencing_token is None:
                        raise LeaseFencedError(
                            "Changing lease_id requires advancing fencing_token"
                        )
                self._lease_id = lease_id
            return self.public_status()


@dataclass
class _IdempotencyEntry:
    request_sha256: str
    done_event: threading.Event = field(default_factory=threading.Event)
    completed: bool = False
    succeeded: bool = False
    in_flight: bool = True
    committed_result: dict[str, Any] | None = None
    committed_extra: dict[str, Any] | None = None
    committed_at: float | None = None
    spilled_blob_digest: str | None = None
    status_code: int = 500
    response_bytes: bytes = b""


class IdempotencyStore:
    """Bounded LRU idempotency cache with in-flight join, committed redelivery, and conflict detection."""

    def __init__(
        self,
        *,
        max_entries: int = 1024,
        committed_ttl_seconds: float = 300.0,
    ) -> None:
        if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries < 1:
            raise ServiceValidationError("max_entries must be a positive integer")
        self._max_entries = max_entries
        self._committed_ttl_seconds = float(committed_ttl_seconds)
        self._lock = threading.Lock()
        self._entries: collections.OrderedDict[tuple[str, str, int, str], _IdempotencyEntry] = (
            collections.OrderedDict()
        )

    def pinned_blob_digests(self) -> frozenset[str]:
        """Return blob SHA-256 digests referenced by live cached idempotency entries (N10)."""
        with self._lock:
            return frozenset(
                entry.spilled_blob_digest
                for entry in self._entries.values()
                if entry.spilled_blob_digest is not None
            )

    def _evict_if_full_locked(self) -> None:
        if len(self._entries) < self._max_entries:
            return
        now = time.monotonic()
        # Pass 1: Evict oldest completed entries (true LRU).
        to_drop: list[tuple[str, str, int, str]] = []
        for k, entry in self._entries.items():
            if entry.completed and not entry.in_flight:
                to_drop.append(k)
                if len(self._entries) - len(to_drop) < self._max_entries:
                    break
        for k in to_drop:
            self._entries.pop(k, None)

        # Pass 2: If still full, evict stale committed-but-undelivered entries (N8).
        if len(self._entries) >= self._max_entries:
            stale: list[tuple[str, str, int, str]] = []
            for k, entry in self._entries.items():
                if (
                    not entry.in_flight
                    and entry.committed_result is not None
                    and entry.committed_at is not None
                    and (now - entry.committed_at) >= self._committed_ttl_seconds
                ):
                    stale.append(k)
                    if len(self._entries) - len(stale) < self._max_entries:
                        break
            for k in stale:
                self._entries.pop(k, None)

        # Pass 3: Hard cap fallback — evict oldest non-in-flight entry to prevent unbounded growth.
        if len(self._entries) >= self._max_entries:
            for k, entry in list(self._entries.items()):
                if not entry.in_flight:
                    self._entries.pop(k, None)
                    if len(self._entries) < self._max_entries:
                        break

    def lookup_existing(
        self,
        key: tuple[str, str, int, str],
        request_sha256: str,
    ) -> tuple[Literal["cached", "wait", "redeliver"], _IdempotencyEntry] | None:
        """Check for an existing entry without inserting a new one (used for load_state replay)."""
        with self._lock:
            existing = self._entries.get(key)
            if existing is None:
                return None
            self._entries.move_to_end(key)
            if not _safe_compare_digest(existing.request_sha256, request_sha256):
                raise IdempotencyConflictError(
                    "Idempotency key reused with a different request payload",
                    details={"idempotency_key": key[3]},
                )
            if existing.completed and existing.succeeded:
                return "cached", existing
            if existing.in_flight:
                return "wait", existing
            if existing.committed_result is not None:
                existing.in_flight = True
                existing.done_event = threading.Event()
                return "redeliver", existing
            return None

    def begin(
        self,
        key: tuple[str, str, int, str],
        request_sha256: str,
    ) -> tuple[Literal["execute", "cached", "wait", "redeliver"], _IdempotencyEntry]:
        with self._lock:
            existing = self._entries.get(key)
            if existing is not None:
                self._entries.move_to_end(key)
                if not _safe_compare_digest(existing.request_sha256, request_sha256):
                    raise IdempotencyConflictError(
                        "Idempotency key reused with a different request payload",
                        details={"idempotency_key": key[3]},
                    )
                if existing.completed and existing.succeeded:
                    return "cached", existing
                if existing.in_flight:
                    return "wait", existing
                if existing.committed_result is not None:
                    # Previous mutation committed on engine, but response delivery/spill failed!
                    # Retry delivery ONLY (never re-execute engine mutation or fail seq check).
                    existing.in_flight = True
                    existing.done_event = threading.Event()
                    return "redeliver", existing
                return "wait", existing

            self._evict_if_full_locked()
            created = _IdempotencyEntry(request_sha256=request_sha256, in_flight=True)
            self._entries[key] = created
            return "execute", created

    def mark_committed(
        self,
        entry: _IdempotencyEntry,
        result_dict: dict[str, Any],
        extra_env: dict[str, Any] | None = None,
    ) -> None:
        """Persist committed engine result in memory BEFORE fallible spill/serialization."""
        with self._lock:
            entry.committed_result = result_dict
            entry.committed_extra = extra_env
            entry.committed_at = time.monotonic()

    def complete_success(
        self,
        key: tuple[str, str, int, str],
        entry: _IdempotencyEntry,
        status_code: int,
        response_bytes: bytes,
        *,
        spilled_blob_digest: str | None = None,
    ) -> None:
        with self._lock:
            entry.status_code = status_code
            entry.response_bytes = response_bytes
            entry.spilled_blob_digest = spilled_blob_digest
            entry.succeeded = True
            entry.completed = True
            entry.in_flight = False
            entry.committed_result = None
            entry.committed_extra = None
            entry.committed_at = None
            if key in self._entries:
                self._entries.move_to_end(key)
            entry.done_event.set()

    def complete_failure(
        self,
        key: tuple[str, str, int, str],
        entry: _IdempotencyEntry,
        status_code: int,
        response_bytes: bytes,
    ) -> None:
        with self._lock:
            entry.status_code = status_code
            entry.response_bytes = response_bytes
            entry.succeeded = False
            entry.in_flight = False
            if entry.committed_result is not None:
                # KEEP entry in store so same-key retry redelivers without re-mutating!
                entry.completed = False
                if key in self._entries:
                    self._entries.move_to_end(key)
            else:
                entry.completed = True
                if self._entries.get(key) is entry:
                    self._entries.pop(key, None)
            entry.done_event.set()


@dataclass
class _ModelSession:
    model_id: str
    base_model: str
    lora_config: LoraConfig
    model_family: str = "auto"
    r3_mode: str = "off"
    lock: threading.Lock = field(default_factory=threading.Lock)
    session_epoch: int = 1
    next_seq: int = 1
    step: int = 0
    weight_version: int = 0
    restored_step: int = 0
    committed_seq_keys: collections.OrderedDict[int, str] = field(
        default_factory=collections.OrderedDict
    )


def _parse_bind_host(host: str) -> tuple[str, bool]:
    if not isinstance(host, str) or not host.strip():
        raise ServiceValidationError("host must be a non-empty string")
    stripped = host.strip()
    bracketed = stripped.startswith("[") and stripped.endswith("]")
    unbracketed = stripped[1:-1] if bracketed else stripped
    if not unbracketed:
        raise ServiceValidationError("host must be a non-empty string")
    try:
        addr = ipaddress.ip_address(unbracketed)
    except ValueError:
        if bracketed:
            raise ServiceValidationError(f"Invalid bracketed IPv6 host {host!r}") from None
        return unbracketed, False
    if bracketed and addr.version != 6:
        raise ServiceValidationError(f"Bracketed host {host!r} is not an IPv6 address")
    return unbracketed, addr.version == 6


def _validate_tcp_bind_security(
    host: str,
    auth_token: str | None,
    allow_non_loopback: bool,
) -> tuple[str, bool]:
    unbracketed, is_ipv6 = _parse_bind_host(host)
    if auth_token is not None and (not isinstance(auth_token, str) or not auth_token):
        raise ServiceValidationError("auth_token must be a non-empty string when provided")
    if not is_loopback_host(unbracketed):
        if not allow_non_loopback:
            raise ServiceValidationError(
                f"Refusing to bind OperatorServiceServer to non-loopback host {host!r} "
                "without allow_non_loopback=True"
            )
        if not auth_token or len(auth_token) < MIN_NON_LOOPBACK_TOKEN_LEN:
            raise ServiceValidationError(
                f"Non-loopback OperatorServiceServer requires auth_token of at least "
                f"{MIN_NON_LOOPBACK_TOKEN_LEN} characters"
            )
    return unbracketed, is_ipv6


def _prepare_uds_path(uds_path: Path) -> None:
    """Create restrictive parent dir (0700), refuse symlinks/non-sockets, safely clean stale UDS."""
    if not str(uds_path) or "\x00" in str(uds_path):
        raise ServiceValidationError("Invalid uds_path")
    max_uds_bytes = 103 if sys.platform == "darwin" else 107
    if len(os.fsencode(str(uds_path))) > max_uds_bytes:
        raise ServiceValidationError(
            f"uds_path exceeds OS AF_UNIX limit ({max_uds_bytes} bytes): {uds_path}"
        )

    # Refuse symlink target itself.
    try:
        target_st = os.lstat(uds_path)
    except FileNotFoundError:
        target_st = None
    except OSError as exc:
        raise ServiceError(f"Cannot inspect uds_path {uds_path}: {exc}") from exc

    parent = uds_path.parent
    # Verify no existing parent component at the immediate parent is a symlink.
    if parent.is_symlink():
        raise ServiceError(f"Refusing to bind UDS inside symlink directory: {parent}")

    # Create missing parent directories with strict 0o700 mode.
    missing: list[Path] = []
    cur = parent
    while not cur.exists():
        if cur.is_symlink():
            raise ServiceError(f"Refusing to bind UDS under symlink ancestor: {cur}")
        missing.append(cur)
        if cur.parent == cur:
            break
        cur = cur.parent
    if cur.is_symlink() or not cur.is_dir():
        raise ServiceError(f"UDS parent path is not a real directory: {cur}")
    for directory in reversed(missing):
        directory.mkdir(mode=0o700)
        os.chmod(directory, 0o700)

    if target_st is not None:
        if stat.S_ISLNK(target_st.st_mode):
            raise ServiceError(f"Refusing to bind UDS over symlink: {uds_path}")
        if not stat.S_ISSOCK(target_st.st_mode):
            raise ServiceError(f"Refusing to bind UDS over non-socket path: {uds_path}")
        # Probe existing socket with non-blocking connect: ONLY unlink on ECONNREFUSED!
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            probe.setblocking(False)
            try:
                probe.connect(str(uds_path))
            except FileNotFoundError:
                return
            except OSError as exc:
                if exc.errno == errno.ECONNREFUSED:
                    try:
                        os.unlink(uds_path)
                    except FileNotFoundError:
                        return
                elif exc.errno in (
                    errno.EISCONN,
                    errno.EAGAIN,
                    errno.EWOULDBLOCK,
                    errno.EINPROGRESS,
                ):
                    raise ServiceError(
                        f"Refusing to unlink active UDS socket with live listener: {uds_path}"
                    ) from exc
                else:
                    raise ServiceError(
                        f"Cannot safely probe existing UDS socket {uds_path}: {exc}"
                    ) from exc
            else:
                raise ServiceError(
                    f"Refusing to unlink active UDS socket with live listener: {uds_path}"
                )
        finally:
            probe.close()


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class _ReusableThreadingHTTPServerV6(_ReusableThreadingHTTPServer):
    address_family = socket.AF_INET6


class _ThreadingUnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    server_name = "localhost"
    server_port = 0


def _parse_deadline_epoch(raw: Any) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ServiceValidationError("deadline_at must be a Unix timestamp or ISO-8601 string")
    if isinstance(raw, (int, float)):
        val = float(raw)
        if not (val == val and abs(val) != float("inf")):
            raise ServiceValidationError("deadline_at must be finite")
        return val
    if isinstance(raw, str) and raw.strip():
        text = raw.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.datetime.fromisoformat(text)
        except ValueError as exc:
            raise ServiceValidationError(f"Invalid ISO-8601 deadline_at: {raw!r}") from exc
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return dt.timestamp()
    raise ServiceValidationError("deadline_at must be a Unix timestamp or ISO-8601 string")


def _extract_header_pair(
    norm_headers: Mapping[str, str],
    primary: str,
    alias: str | None = None,
    *,
    conflict_error_cls: type[ServiceError] = ServiceValidationError,
    label: str = "header",
) -> str | None:
    v1 = norm_headers.get(primary.lower())
    v2 = norm_headers.get(alias.lower()) if alias is not None else None
    v1 = v1.strip() if isinstance(v1, str) and v1.strip() else None
    v2 = v2.strip() if isinstance(v2, str) and v2.strip() else None
    if v1 is not None and v2 is not None and v1 != v2:
        raise conflict_error_cls(f"Conflicting {label} headers ({primary} vs {alias})")
    return v1 if v1 is not None else v2


class OperatorServiceServer:
    """Production lease-fenced, idempotent HTTP/UDS server for LoRA training & sampling."""

    def __init__(
        self,
        *,
        engine: TrainingBackendEngine | None = None,
        checkpoint_dir: Path | str,
        host: str = "127.0.0.1",
        port: int = 0,
        uds_path: Path | str | None = None,
        auth_token: str | None = None,
        admin_token: str | None = None,
        allow_non_loopback: bool = False,
        lease_id: str | None = None,
        fencing_token: int | None = None,
        lease_file: Path | str | None = None,
        lease_env_prefix: str | None = None,
        max_request_bytes: int = DEFAULT_MAX_REQUEST_BYTES,
        max_inline_response_bytes: int = DEFAULT_MAX_INLINE_RESPONSE_BYTES,
        max_staged_blob_bytes: int = DEFAULT_MAX_STAGED_BLOB_BYTES,
        max_spilled_blobs: int = 256,
        spilled_blob_ttl_seconds: float = 3600.0,
        idempotency_max_entries: int = 1024,
        drain_timeout_seconds: float = 30.0,
        staged_blobs_dir: Path | str | None = None,
        allowed_staged_blob_dir: Path | str | None = None,
    ) -> None:
        if (
            isinstance(max_request_bytes, bool)
            or not isinstance(max_request_bytes, int)
            or max_request_bytes <= 0
        ):
            raise ServiceValidationError("max_request_bytes must be a positive integer")
        if (
            isinstance(max_inline_response_bytes, bool)
            or not isinstance(max_inline_response_bytes, int)
            or max_inline_response_bytes <= 0
        ):
            raise ServiceValidationError("max_inline_response_bytes must be a positive integer")
        if (
            isinstance(max_staged_blob_bytes, bool)
            or not isinstance(max_staged_blob_bytes, int)
            or max_staged_blob_bytes <= 0
        ):
            raise ServiceValidationError("max_staged_blob_bytes must be a positive integer")
        if (
            isinstance(max_spilled_blobs, bool)
            or not isinstance(max_spilled_blobs, int)
            or max_spilled_blobs < 1
        ):
            raise ServiceValidationError("max_spilled_blobs must be a positive integer")
        if (
            isinstance(spilled_blob_ttl_seconds, bool)
            or not isinstance(spilled_blob_ttl_seconds, (int, float))
            or spilled_blob_ttl_seconds <= 0.0
        ):
            raise ServiceValidationError("spilled_blob_ttl_seconds must be positive")
        if (
            isinstance(drain_timeout_seconds, bool)
            or not isinstance(drain_timeout_seconds, (int, float))
            or drain_timeout_seconds < 0.0
        ):
            raise ServiceValidationError("drain_timeout_seconds must be a non-negative number")
        if admin_token is not None and (not isinstance(admin_token, str) or not admin_token):
            raise ServiceValidationError("admin_token must be a non-empty string when provided")
        if (
            auth_token is not None
            and admin_token is not None
            and _safe_compare_digest(auth_token, admin_token)
        ):
            raise ServiceValidationError("admin_token must be distinct from auth_token")

        self.uds_path: Path | None = Path(uds_path).absolute() if uds_path is not None else None
        if self.uds_path is None:
            bind_host, is_ipv6 = _validate_tcp_bind_security(host, auth_token, allow_non_loopback)
            self._bind_host = bind_host
            self._is_ipv6 = is_ipv6
            if isinstance(port, bool) or not isinstance(port, int) or not (0 <= port <= 65535):
                raise ServiceValidationError("port must be an integer in [0, 65535]")
            self._bind_port = port
        else:
            if auth_token is not None and (not isinstance(auth_token, str) or not auth_token):
                raise ServiceValidationError("auth_token must be a non-empty string when provided")
            self._bind_host = ""
            self._is_ipv6 = False
            self._bind_port = 0

        self.engine: TrainingBackendEngine = (
            engine if engine is not None else ReferenceCPUEngine()
        )
        self._save_state_accepts_extra = _method_accepts_params(
            self.engine.save_state, ("checkpoint_id", "metadata")
        )
        self._export_sampler_accepts_extra = _method_accepts_params(
            self.engine.export_sampler_weights, ("checkpoint_id", "metadata")
        )
        self.checkpoint_store = CheckpointStore(checkpoint_dir)
        self._blob_dir = self.checkpoint_store.root_dir / "_blobs"
        if self._blob_dir.is_symlink():
            raise CheckpointIntegrityError("Server blob directory cannot be a symlink")
        self._blob_dir.mkdir(mode=0o700, exist_ok=True)
        os.chmod(self._blob_dir, 0o700)
        self._blob_lock = threading.Lock()
        self._blob_lru: collections.OrderedDict[str, float] = collections.OrderedDict()
        self._max_spilled_blobs = max_spilled_blobs
        self._spilled_blob_ttl_seconds = float(spilled_blob_ttl_seconds)
        self._blob_sweep_lock_fh: Any = None
        # R3-4: Guard startup _blobs sweep with fcntl.flock so co-resident instances never
        # wipe each other's pinned blobs.
        self._sweep_startup_blobs()

        raw_staged_dir = (
            staged_blobs_dir
            if staged_blobs_dir is not None
            else allowed_staged_blob_dir
        )
        # Refuse path-based staged_blobs unless explicitly configured (B1).
        self._staged_blobs_dir: Path | None = (
            Path(raw_staged_dir).absolute() if raw_staged_dir is not None else None
        )
        self._max_staged_blob_bytes = max_staged_blob_bytes
        self._auth_token = auth_token
        self._admin_token = admin_token
        self._has_authoritative_lease_source = bool(
            lease_file is not None or (isinstance(lease_env_prefix, str) and lease_env_prefix.strip())
        )
        self.max_request_bytes = max_request_bytes
        self.max_inline_response_bytes = max_inline_response_bytes
        self.drain_timeout_seconds = float(drain_timeout_seconds)

        self.lease_fence = LeaseFence(
            lease_id=lease_id,
            fencing_token=fencing_token,
            lease_file=lease_file,
            lease_env_prefix=lease_env_prefix,
        )
        self.idempotency_store = IdempotencyStore(max_entries=idempotency_max_entries)

        self._state_lock = threading.RLock()
        self._create_lock = threading.Lock()
        self._models: dict[str, _ModelSession] = {}
        self._samplers: dict[str, dict[str, Any]] = {}
        self._checkpoint_meta_cache: dict[str, dict[str, Any]] = {}

        self._drain_cond = threading.Condition()
        self._draining = False
        self._drain_reason: str | None = None
        self._allow_emergency_save_state = True
        self._in_flight = 0

        self._httpd: ThreadingHTTPServer | _ThreadingUnixHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._uds_inode: tuple[int, int] | None = None
        self._closed = False

    @property
    def url(self) -> str | None:
        if self.uds_path is not None:
            return None
        if self._httpd is None:
            host = f"[{self._bind_host}]" if self._is_ipv6 else self._bind_host
            return f"http://{host}:{self._bind_port}"
        addr = self._httpd.server_address
        host = f"[{addr[0]}]" if self._is_ipv6 else str(addr[0])
        return f"http://{host}:{addr[1]}"

    @property
    def server_port(self) -> int:
        if self._httpd is None or self.uds_path is not None:
            return self._bind_port
        return int(self._httpd.server_address[1])

    @property
    def draining(self) -> bool:
        with self._drain_cond:
            return self._draining

    def begin_drain(
        self,
        reason: str = "shutdown",
        *,
        allow_emergency_save_state: bool = True,
    ) -> None:
        """Enter graceful drain mode: reject new mutating calls with 503 while in-flight finish."""
        with self._drain_cond:
            self._draining = True
            self._drain_reason = str(reason)
            self._allow_emergency_save_state = bool(allow_emergency_save_state)
            self._drain_cond.notify_all()

    def drain_and_wait(self, timeout: float | None = None) -> bool:
        """Enter drain mode and wait up to ``timeout`` seconds for in-flight calls to finish."""
        self.begin_drain("drain_and_wait")
        wait_s = self.drain_timeout_seconds if timeout is None else float(timeout)
        deadline = time.monotonic() + max(0.0, wait_s)
        with self._drain_cond:
            while self._in_flight > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return False
                self._drain_cond.wait(timeout=min(remaining, 0.25))
            return True

    def _secrets(self) -> tuple[str, ...]:
        items: list[str] = []
        if self._auth_token:
            items.append(self._auth_token)
        if self._admin_token:
            items.append(self._admin_token)
        return tuple(items)

    def _check_auth(self, norm_headers: Mapping[str, str]) -> None:
        if not self._auth_token:
            return
        header = norm_headers.get("authorization", "")
        expected = f"Bearer {self._auth_token}"
        if not _safe_compare_digest(header, expected):
            raise ServiceAuthError("Missing or invalid Bearer token")

    def _check_admin_auth(self, norm_headers: Mapping[str, str]) -> bool:
        """Check ``admin_token`` via ``X-Nlop-Admin-Token`` or ``Authorization: Bearer``."""
        if not self._admin_token:
            return False
        hdr_admin = norm_headers.get(HEADER_ADMIN_TOKEN.lower(), "")
        if hdr_admin and _safe_compare_digest(hdr_admin, self._admin_token):
            return True
        hdr_auth = norm_headers.get("authorization", "")
        if hdr_auth and _safe_compare_digest(hdr_auth, f"Bearer {self._admin_token}"):
            return True
        return False

    def _enter_in_flight(self, *, mutating: bool, allow_emergency: bool = False) -> None:
        with self._drain_cond:
            if mutating and self._draining:
                if not (allow_emergency and self._allow_emergency_save_state):
                    raise ServiceUnavailableError(
                        f"Server is draining ({self._drain_reason or 'shutdown'}); "
                        "new mutating requests rejected",
                        details={"draining": True},
                    )
            self._in_flight += 1

    def _leave_in_flight(self) -> None:
        with self._drain_cond:
            self._in_flight = max(0, self._in_flight - 1)
            if self._in_flight == 0:
                self._drain_cond.notify_all()

    def _sweep_startup_blobs(self) -> None:
        """Sweep stale pre-existing spilled blobs only when holding exclusive flock (R3-4)."""
        if not self._blob_dir.is_dir() or self._blob_dir.is_symlink():
            return
        if fcntl is None:
            return
        lock_path = self._blob_dir / ".sweep.lock"
        if lock_path.is_symlink():
            raise CheckpointIntegrityError("Blob sweep lockfile cannot be a symlink")
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | _O_NOFOLLOW, 0o600)
        fh = os.fdopen(fd, "r+b")
        self._blob_sweep_lock_fh = fh
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            # Another live server instance owns this checkpoint_dir: acquire LOCK_SH for our
            # lifetime, logging briefly if another instance is mid-sweep (LOCK_EX held).
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                logger.info(
                    "Waiting for co-resident startup blob sweep lock on %s before acquiring LOCK_SH",
                    lock_path,
                )
                fcntl.flock(fh.fileno(), fcntl.LOCK_SH)
            return

        # Exclusive lock acquired: we are the sole live instance -> sweep crash leftovers.
        for child in self._blob_dir.iterdir():
            if child.is_symlink() or not child.is_file():
                continue
            if child.name.endswith(".bin"):
                child.unlink(missing_ok=True)
        # Downgrade to shared lock and hold open for the server's lifetime so newer instances
        # see us as live and skip sweeping our active blobs!
        fcntl.flock(fh.fileno(), fcntl.LOCK_SH)

    def _evict_spilled_blobs_locked(
        self,
        now: float,
        *,
        keep_digest: str | None = None,
    ) -> None:
        protected = set(self.idempotency_store.pinned_blob_digests())
        if keep_digest is not None:
            protected.add(keep_digest)
        expired = [
            d
            for d, ts in self._blob_lru.items()
            if d not in protected and (now - ts) > self._spilled_blob_ttl_seconds
        ]
        for digest in expired:
            self._blob_lru.pop(digest, None)
            (self._blob_dir / f"{digest}.bin").unlink(missing_ok=True)
        if len(self._blob_lru) > self._max_spilled_blobs:
            candidates = [d for d in self._blob_lru if d not in protected]
            for old_digest in candidates:
                if len(self._blob_lru) <= self._max_spilled_blobs:
                    break
                self._blob_lru.pop(old_digest, None)
                (self._blob_dir / f"{old_digest}.bin").unlink(missing_ok=True)

    def _store_blob_bytes(self, raw: bytes) -> tuple[str, int]:
        digest = bytes_sha256(raw)
        target = self._blob_dir / f"{digest}.bin"
        if target.is_symlink():
            raise CheckpointIntegrityError("Refusing to write blob over symlink")
        with self._blob_lock:
            now = time.monotonic()
            if not target.exists():
                atomic_write_bytes(target, raw, mode=0o600)
            self._blob_lru[digest] = now
            self._blob_lru.move_to_end(digest)
            self._evict_spilled_blobs_locked(now, keep_digest=digest)
        return digest, len(raw)

    def _read_blob_bytes(self, digest: str) -> bytes:
        if not is_sha256_hex(digest):
            raise ServiceValidationError(f"Invalid blob SHA-256 digest: {digest!r}")
        target = self._blob_dir / f"{digest}.bin"
        if target.is_symlink():
            raise CheckpointIntegrityError("Symlink blob entry rejected")
        with self._blob_lock:
            if not target.exists():
                raise KeyError(f"Blob not found: sha256:{digest}")
            data = _read_regular_file_nofollow(target)
            if digest in self._blob_lru:
                self._blob_lru[digest] = time.monotonic()
                self._blob_lru.move_to_end(digest)
        actual = bytes_sha256(data)
        if not hmac.compare_digest(actual, digest):
            raise CheckpointIntegrityError(
                f"Blob SHA-256 integrity mismatch for sha256:{digest}"
            )
        return data

    def _maybe_spill_result(
        self,
        result_dict: dict[str, Any],
        *,
        rpc_envelope: bool = False,
        extra_envelope: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        raw = dump_strict_json(result_dict)
        if len(raw) <= self.max_inline_response_bytes:
            if rpc_envelope:
                env: dict[str, Any] = {"ok": True, "result": result_dict}
                if extra_envelope:
                    env.update(extra_envelope)
                return env
            return result_dict
        digest, size = self._store_blob_bytes(raw)
        spilled: dict[str, Any] = {
            "ok": True,
            "result_ref": f"{BLOB_URI_PREFIX}{digest}",
            "result_size_bytes": size,
            "result_sha256": digest,
        }
        if extra_envelope:
            spilled.update(extra_envelope)
        return spilled

    def _extract_lease_and_meta(
        self,
        norm_headers: Mapping[str, str],
        body_obj: Mapping[str, Any] | None = None,
    ) -> tuple[str | None, int | None, str | None, int | None, int | None]:
        h_lease = _extract_header_pair(
            norm_headers,
            HEADER_LEASE_ID,
            HEADER_NLPROP_LEASE_ID,
            conflict_error_cls=LeaseFencedError,
            label="lease_id",
        )
        h_tok_raw = _extract_header_pair(
            norm_headers,
            HEADER_FENCING_TOKEN,
            HEADER_NLPROP_FENCING_TOKEN,
            conflict_error_cls=LeaseFencedError,
            label="fencing_token",
        )
        h_tok = parse_optional_nonneg_int(h_tok_raw, "fencing_token")

        h_idem = _extract_header_pair(
            norm_headers,
            HEADER_IDEMPOTENCY_KEY,
            HEADER_NLPROP_REQUEST_ID,
            conflict_error_cls=ServiceValidationError,
            label="idempotency_key",
        )
        h_seq = parse_optional_nonneg_int(norm_headers.get(HEADER_SEQ.lower()), HEADER_SEQ)
        h_epoch = parse_optional_nonneg_int(
            norm_headers.get(HEADER_SESSION_EPOCH.lower()), HEADER_SESSION_EPOCH
        )

        b_lease: str | None = None
        b_tok: int | None = None
        b_idem: str | None = None
        b_seq: int | None = None
        b_epoch: int | None = None
        if isinstance(body_obj, Mapping):
            raw_bl = body_obj.get("lease_id")
            if raw_bl is not None:
                if not isinstance(raw_bl, str) or not raw_bl.strip():
                    raise ServiceValidationError("lease_id must be a non-empty string")
                b_lease = raw_bl.strip()
            b_tok = parse_optional_nonneg_int(body_obj.get("fencing_token"), "fencing_token")
            raw_rid = body_obj.get("request_id")
            if raw_rid is not None:
                if not isinstance(raw_rid, str) or not raw_rid.strip():
                    raise ServiceValidationError("request_id must be a non-empty string")
                b_idem = raw_rid.strip()
            b_seq = parse_optional_nonneg_int(body_obj.get("seq"), "seq")
            b_epoch = parse_optional_nonneg_int(body_obj.get("session_epoch"), "session_epoch")

        if h_lease is not None and b_lease is not None and h_lease != b_lease:
            raise LeaseFencedError("Conflicting lease_id between header and payload")
        if h_tok is not None and b_tok is not None and h_tok != b_tok:
            raise LeaseFencedError("Conflicting fencing_token between header and payload")
        if h_idem is not None and b_idem is not None and h_idem != b_idem:
            raise ServiceValidationError("Conflicting request_id between header and payload")
        if h_seq is not None and b_seq is not None and h_seq != b_seq:
            raise ServiceValidationError("Conflicting seq between header and payload")
        if h_epoch is not None and b_epoch is not None and h_epoch != b_epoch:
            raise ServiceValidationError("Conflicting session_epoch between header and payload")

        lease_id = h_lease if h_lease is not None else b_lease
        fencing_token = h_tok if h_tok is not None else b_tok
        idem_key = h_idem if h_idem is not None else b_idem
        seq = h_seq if h_seq is not None else b_seq
        epoch = h_epoch if h_epoch is not None else b_epoch

        if seq is not None and seq < 1:
            raise ServiceValidationError(f"seq must be >= 1, got {seq}")
        if epoch is not None and epoch < 1:
            raise ServiceValidationError(f"session_epoch must be >= 1, got {epoch}")
        return lease_id, fencing_token, idem_key, seq, epoch

    def _run_idempotent_global_mutation(
        self,
        *,
        scope: str,
        req_sha256: str,
        lease_id: str | None,
        fencing_token: int | None,
        idem_key: str | None,
        fn: Callable[[], dict[str, Any]],
    ) -> tuple[int, bytes]:
        # Pre-lock fence check (fail closed before touching state or idempotency).
        self.lease_fence.verify(lease_id, fencing_token)

        store_key: tuple[str, str, int, str] | None = None
        entry: _IdempotencyEntry | None = None
        if idem_key is not None:
            store_key = (scope, "", 0, idem_key)
            mode, entry = self.idempotency_store.begin(store_key, req_sha256)
            if mode == "cached":
                return entry.status_code, entry.response_bytes
            if mode == "wait":
                entry.done_event.wait()
                return entry.status_code, entry.response_bytes

        try:
            with self._create_lock:
                # Double-check fence AFTER acquiring creation lock!
                self.lease_fence.verify(lease_id, fencing_token)
                result = fn()
            raw = dump_strict_json(result)
            if store_key is not None and entry is not None:
                self.idempotency_store.complete_success(store_key, entry, 200, raw)
            return 200, raw
        except BaseException as exc:
            status, payload = error_to_http_payload(exc, extra_secrets=self._secrets())
            raw = dump_strict_json(payload)
            if store_key is not None and entry is not None:
                self.idempotency_store.complete_failure(store_key, entry, status, raw)
            return status, raw

    def _run_model_mutation(
        self,
        *,
        scope: str,
        model_id: str,
        req_sha256: str,
        lease_id: str | None,
        fencing_token: int | None,
        idem_key: str | None,
        seq: int | None,
        req_epoch: int | None,
        is_load_state: bool = False,
        allow_spill: bool = False,
        rpc_envelope: bool = False,
        extra_rpc_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        fn: Callable[[_ModelSession], dict[str, Any]],
    ) -> tuple[int, bytes]:
        # Step 1: Pre-lock lease fence check.
        self.lease_fence.verify(lease_id, fencing_token)

        with self._state_lock:
            session = self._models.get(model_id)
            if session is None:
                raise KeyError(f"Unknown model_id: {model_id!r}")
            cur_epoch = session.session_epoch
            cur_restored_step = session.restored_step

        # Step 2: For load_state retries with a lost HTTP response (R3-3), check the pre-restore
        # (scope, model_id, req_epoch, key) idempotency entry BEFORE rejecting on epoch mismatch!
        store_key: tuple[str, str, int, str] | None = None
        entry: _IdempotencyEntry | None = None
        redeliver = False
        if req_epoch is not None and req_epoch != cur_epoch:
            if is_load_state and idem_key is not None:
                prior_key = (scope, model_id, req_epoch, idem_key)
                hit = self.idempotency_store.lookup_existing(prior_key, req_sha256)
                if hit is not None:
                    hit_mode, hit_entry = hit
                    if hit_mode == "cached":
                        return hit_entry.status_code, hit_entry.response_bytes
                    if hit_mode == "wait":
                        hit_entry.done_event.wait()
                        return hit_entry.status_code, hit_entry.response_bytes
                    store_key = prior_key
                    entry = hit_entry
                    redeliver = True
            if not redeliver:
                raise SessionEpochChangedError(
                    f"Session epoch changed for model {model_id!r}: "
                    f"request carried epoch {req_epoch}, current epoch is {cur_epoch}",
                    restored_step=cur_restored_step,
                    current_epoch=cur_epoch,
                )

        # Step 3: Idempotency check / in-flight join / committed redelivery keyed by
        # (scope, model_id, epoch, key).
        if not redeliver and idem_key is not None:
            store_key = (scope, model_id, cur_epoch, idem_key)
            mode, entry = self.idempotency_store.begin(store_key, req_sha256)
            if mode == "cached":
                return entry.status_code, entry.response_bytes
            if mode == "wait":
                entry.done_event.wait()
                return entry.status_code, entry.response_bytes
            if mode == "redeliver":
                redeliver = True

        committed_already = False
        try:
            if redeliver and entry is not None and entry.committed_result is not None:
                result_dict = entry.committed_result
                extra_env = entry.committed_extra
                committed_already = True
            else:
                with session.lock:
                    # Re-verify exact session identity after lock acquisition (Important 1)!
                    with self._state_lock:
                        if self._models.get(model_id) is not session:
                            raise KeyError(f"Unknown model_id: {model_id!r}")
                        locked_epoch = session.session_epoch
                        locked_restored = session.restored_step

                    # Step 4: Post-lock lease fence check!
                    self.lease_fence.verify(lease_id, fencing_token)

                    # Step 5: Post-lock epoch check (in case load_state ran while waiting on lock).
                    if req_epoch is not None and req_epoch != locked_epoch:
                        raise SessionEpochChangedError(
                            f"Session epoch changed for model {model_id!r}: "
                            f"request carried epoch {req_epoch}, current epoch is {locked_epoch}",
                            restored_step=locked_restored,
                            current_epoch=locked_epoch,
                        )

                    # Step 6: Strict per-model seq check under lock!
                    if seq is not None and seq != session.next_seq:
                        seq_details: dict[str, Any] = {
                            "expected_seq": session.next_seq,
                            "observed_seq": seq,
                            "session_epoch": session.session_epoch,
                        }
                        if seq < session.next_seq:
                            committed_key = session.committed_seq_keys.get(seq)
                            if committed_key is not None:
                                seq_details["committed_idempotency_key"] = committed_key
                        raise SequenceOrderError(
                            f"Out-of-order seq for model {model_id!r}: "
                            f"expected {session.next_seq}, got {seq}",
                            details=seq_details,
                        )

                    result_dict = fn(session)

                    # Step 7: Advance session state atomically after mutation succeeds.
                    if is_load_state:
                        with self._state_lock:
                            saved_epoch_raw = result_dict.pop("_saved_session_epoch", 0)
                            saved_epoch = (
                                saved_epoch_raw
                                if isinstance(saved_epoch_raw, int)
                                and not isinstance(saved_epoch_raw, bool)
                                and saved_epoch_raw >= 0
                                else 0
                            )
                            session.session_epoch = _next_session_epoch(
                                max(session.session_epoch, saved_epoch),
                                avoid=(session.session_epoch, saved_epoch),
                            )
                            session.next_seq = 1
                            session.committed_seq_keys.clear()
                            session.restored_step = int(result_dict.get("step", 0))
                            result_dict["session_epoch"] = session.session_epoch
                            result_dict["next_seq"] = session.next_seq
                            result_dict["restored_step"] = session.restored_step
                    elif seq is not None:
                        if idem_key is not None:
                            session.committed_seq_keys[seq] = idem_key
                            session.committed_seq_keys.move_to_end(seq)
                            max_keys = self.idempotency_store._max_entries
                            while len(session.committed_seq_keys) > max_keys:
                                session.committed_seq_keys.popitem(last=False)
                        session.next_seq += 1

                extra_env = extra_rpc_fn(result_dict) if extra_rpc_fn is not None else None
                committed_already = True
                # B5: Record committed outcome in IdempotencyStore BEFORE fallible spill/disk write!
                if store_key is not None and entry is not None:
                    self.idempotency_store.mark_committed(entry, result_dict, extra_env)

            if allow_spill:
                final_obj = self._maybe_spill_result(
                    result_dict,
                    rpc_envelope=rpc_envelope,
                    extra_envelope=extra_env,
                )
            elif rpc_envelope:
                final_obj = {"ok": True, "result": result_dict}
                if extra_env:
                    final_obj.update(extra_env)
            else:
                final_obj = result_dict

            raw = dump_strict_json(final_obj)
            spilled_digest = (
                str(final_obj["result_sha256"])
                if isinstance(final_obj.get("result_sha256"), str)
                and is_sha256_hex(final_obj["result_sha256"])
                else None
            )
            if store_key is not None and entry is not None:
                self.idempotency_store.complete_success(
                    store_key,
                    entry,
                    200,
                    raw,
                    spilled_blob_digest=spilled_digest,
                )
            return 200, raw
        except BaseException as exc:
            if committed_already:
                # N2: Post-commit delivery/spill failure MUST return retryable 503!
                delivery_exc = ServiceUnavailableError(
                    f"Committed result delivery failed (retry with same idempotency key): {exc}",
                    details={"committed": True},
                    retryable=True,
                )
                status, payload = error_to_http_payload(delivery_exc, extra_secrets=self._secrets())
            else:
                status, payload = error_to_http_payload(exc, extra_secrets=self._secrets())
            raw = dump_strict_json(payload)
            if store_key is not None and entry is not None:
                self.idempotency_store.complete_failure(store_key, entry, status, raw)
            return status, raw

    # ------------------------------------------------------------------
    # Internal operation implementations (shared by REST /v1/* and /rpc)
    # ------------------------------------------------------------------

    def _op_health(self) -> dict[str, Any]:
        with self._drain_cond:
            draining = self._draining
            drain_reason = self._drain_reason
            in_flight = self._in_flight
        with self._state_lock:
            num_models = len(self._models)
            num_samplers = len(self._samplers)
        lease_status = self.lease_fence.public_status()
        return {
            "ok": True,
            "status": "draining" if draining else "ok",
            "protocol_version": SERVICE_PROTOCOL_VERSION,
            "draining": draining,
            "drain_reason": drain_reason,
            "in_flight": in_flight,
            "models": num_models,
            "samplers": num_samplers,
            "lease": lease_status,
            "lease_active": lease_status["active"],
            "lease_revoked": lease_status["revoked"],
        }

    def _op_get_model(self, model_id: str) -> dict[str, Any]:
        with self._state_lock:
            session = self._models.get(model_id)
            if session is None:
                raise KeyError(f"Unknown model_id: {model_id!r}")
            return {
                "model_id": session.model_id,
                "base_model": session.base_model,
                "step": session.step,
                "weight_version": session.weight_version,
                "session_epoch": session.session_epoch,
                "next_seq": session.next_seq,
                "restored_step": session.restored_step,
            }

    def _op_get_sampler(self, sampler_id: str) -> dict[str, Any]:
        with self._state_lock:
            sampler = self._samplers.get(sampler_id)
            if sampler is None:
                raise KeyError(f"Unknown sampler_id: {sampler_id!r}")
            return dict(sampler)

    def _op_capabilities(self) -> dict[str, Any]:
        caps = self.engine.capabilities()
        if isinstance(caps, ServerCapabilities):
            doc = caps.to_dict()
        elif isinstance(caps, Mapping):
            doc = ServerCapabilities.from_dict(caps).to_dict()
        else:
            raise ServiceError("Engine capabilities() returned unsupported type")
        doc["max_request_bytes"] = self.max_request_bytes
        doc["extra"] = {
            **dict(doc.get("extra") or {}),
            "max_inline_response_bytes": self.max_inline_response_bytes,
            "uds_active": self.uds_path is not None,
        }
        return doc

    def _op_create_model(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        req = validate_create_model_request(payload)
        model_id = req["model_id"] or f"mdl-{uuid.uuid4().hex[:12]}"
        init_dir: Path | None = None
        init_manifest: dict[str, Any] | None = None
        if req["init_checkpoint_uri"] is not None:
            info, _contents, ckpt_dir = self.checkpoint_store.verify_and_load(
                req["init_checkpoint_uri"],
                expected_kind="state",
            )
            init_dir = ckpt_dir
            init_manifest = {
                "manifest_sha256": info.manifest_sha256,
                "metadata": info.metadata,
            }

        # Create model (with init_checkpoint_dir if load_optimizer=True, else load separately).
        meta = self.engine.create_model(
            model_id,
            req["base_model"],
            req["lora_config"],
            model_family=req["model_family"],
            r3_mode=req["r3_mode"],
            init_checkpoint_dir=init_dir if (init_dir and req["load_optimizer"]) else None,
            seed=req["seed"],
        )
        if init_dir is not None and not req["load_optimizer"]:
            try:
                meta = self.engine.load_state(
                    model_id,
                    init_dir,
                    manifest=init_manifest,
                    load_optimizer=False,
                )
            except Exception:
                self.engine.close_model(model_id)
                raise

        # N11 / I2: Seed initial per-model session_epoch with a random positive nonce so a
        # post-crash retry with a reused caller-chosen model_id never collides, and use the
        # collision-free random stride formula when initializing from a checkpoint.
        initial_epoch = secrets.randbelow(10**9) + 1
        restored_step = 0
        if init_manifest is not None:
            saved_epoch = init_manifest.get("metadata", {}).get("session_epoch")
            if isinstance(saved_epoch, int) and not isinstance(saved_epoch, bool) and saved_epoch >= 1:
                initial_epoch = _next_session_epoch(saved_epoch)
            restored_step = meta.step

        session = _ModelSession(
            model_id=model_id,
            base_model=meta.base_model,
            lora_config=meta.lora_config,
            model_family=meta.model_family,
            r3_mode=meta.r3_mode,
            session_epoch=initial_epoch,
            next_seq=1,
            step=meta.step,
            weight_version=meta.weight_version,
            restored_step=restored_step,
        )
        with self._state_lock:
            self._models[model_id] = session

        out = meta.to_dict()
        out["session_epoch"] = session.session_epoch
        out["next_seq"] = session.next_seq
        if init_dir is not None:
            out["restored_step"] = restored_step
        return out

    def _op_close_model(self, model_id: str) -> dict[str, Any]:
        with self._state_lock:
            session = self._models.get(model_id)
            if session is None:
                raise KeyError(f"Unknown model_id: {model_id!r}")
        with session.lock:
            with self._state_lock:
                if self._models.get(model_id) is not session:
                    raise KeyError(f"Unknown model_id: {model_id!r}")
            self.engine.close_model(model_id)
            with self._state_lock:
                if self._models.get(model_id) is session:
                    self._models.pop(model_id, None)
        return {"closed": True, "model_id": model_id}

    def _op_forward(self, model_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        req = validate_forward_request(payload)
        with self._state_lock:
            session = self._models.get(model_id)
            if session is None:
                raise KeyError(f"Unknown model_id: {model_id!r}")
        with session.lock:
            with self._state_lock:
                if self._models.get(model_id) is not session:
                    raise KeyError(f"Unknown model_id: {model_id!r}")
            out = self.engine.forward(
                model_id,
                req["datums"],
                req["loss_fn"],
                req["loss_fn_config"],
            )
        return out.to_dict()

    def _op_forward_backward(
        self,
        session: _ModelSession,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        req = validate_forward_request(payload)
        out = self.engine.forward_backward(
            session.model_id,
            req["datums"],
            req["loss_fn"],
            req["loss_fn_config"],
        )
        return out.to_dict()

    def _op_optim_step(
        self,
        session: _ModelSession,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        req = validate_optim_step_request(payload)
        out = self.engine.optim_step(session.model_id, req["adam_params"])
        session.step = out.step
        session.weight_version = out.weight_version
        return out.to_dict()

    def _op_save_state(
        self,
        session: _ModelSession,
        payload: Mapping[str, Any],
        *,
        next_seq_after: int,
    ) -> tuple[dict[str, Any], Path]:
        req = validate_save_state_request(payload)
        ckpt_id = self.checkpoint_store.allocate_checkpoint_id(req["name"], step=session.step)
        ckpt_dir = self.checkpoint_store.checkpoint_dir("state", ckpt_id)
        lean_meta = {
            **req["metadata"],
            "session_epoch": session.session_epoch,
            "next_seq": next_seq_after,
            "lora_config": session.lora_config.to_dict(),
            "model_family": session.model_family,
            "r3_mode": session.r3_mode,
        }
        if self._save_state_accepts_extra:
            self.engine.save_state(
                session.model_id,
                req["name"],
                ckpt_dir,
                checkpoint_id=ckpt_id,  # type: ignore[call-arg]
                metadata=lean_meta,  # type: ignore[call-arg]
            )
        else:
            self.engine.save_state(session.model_id, req["name"], ckpt_dir)

        info = self.checkpoint_store.register_verified_dir("state", ckpt_id, ckpt_dir)
        with self._state_lock:
            self._checkpoint_meta_cache[ckpt_id] = {
                "lora_config": session.lora_config.to_dict(),
                "model_family": session.model_family,
                "r3_mode": session.r3_mode,
            }
        out = self._enrich_checkpoint_dict(info)
        out["session_epoch"] = session.session_epoch
        out["next_seq"] = next_seq_after
        return out, ckpt_dir

    def _enrich_checkpoint_dict(self, info: CheckpointInfo) -> dict[str, Any]:
        out = info.to_dict()
        with self._state_lock:
            fallback = self._checkpoint_meta_cache.get(info.checkpoint_id)
        if fallback:
            meta = dict(out.get("metadata") or {})
            for key, val in fallback.items():
                meta.setdefault(key, val)
            out["metadata"] = meta
        return out

    def _op_load_state(
        self,
        session: _ModelSession,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        req = validate_load_state_request(payload)
        info, _contents, ckpt_dir = self.checkpoint_store.verify_and_load(
            req["checkpoint_ref"],
            expected_kind="state",
            expected_manifest_sha256=req["expected_manifest_sha256"],
        )
        manifest, _ = verify_checkpoint_dir(
            ckpt_dir,
            expected_manifest_sha256=info.manifest_sha256,
            root_dir=self.checkpoint_store.root_dir,
            expected_kind="state",
        )
        meta = self.engine.load_state(
            session.model_id,
            ckpt_dir,
            manifest=manifest,
            load_optimizer=req["load_optimizer"],
        )
        session.step = meta.step
        session.weight_version = meta.weight_version
        out = meta.to_dict()
        out["checkpoint_uri"] = info.uri
        out["manifest_sha256"] = info.manifest_sha256
        saved_ep = (info.metadata or {}).get("session_epoch")
        if isinstance(saved_ep, int) and not isinstance(saved_ep, bool) and saved_ep >= 1:
            out["_saved_session_epoch"] = saved_ep
        return out

    def _op_save_weights_for_sampler(
        self,
        session: _ModelSession,
        payload: Mapping[str, Any],
    ) -> tuple[dict[str, Any], Path]:
        req = validate_save_weights_request(payload)
        ckpt_id = self.checkpoint_store.allocate_checkpoint_id(req["name"], step=session.step)
        export_dir = self.checkpoint_store.checkpoint_dir("sampler_weights", ckpt_id)
        if self._export_sampler_accepts_extra:
            self.engine.export_sampler_weights(
                session.model_id,
                req["name"],
                export_dir,
                checkpoint_id=ckpt_id,  # type: ignore[call-arg]
                metadata=req["metadata"],  # type: ignore[call-arg]
            )
        else:
            self.engine.export_sampler_weights(session.model_id, req["name"], export_dir)

        info = self.checkpoint_store.register_verified_dir("sampler_weights", ckpt_id, export_dir)
        return info.to_dict(), export_dir

    def _op_create_sampler(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        req = validate_create_sampler_request(payload)
        sampler_id = req["sampler_id"] or f"smp-{uuid.uuid4().hex[:12]}"
        adapter_dir: Path | None = None
        manifest: dict[str, Any] | None = None
        base_model = req["base_model"]
        info: CheckpointInfo | None = None

        if req["checkpoint_ref"] is not None:
            info, _contents, ckpt_dir = self.checkpoint_store.verify_and_load(
                req["checkpoint_ref"],
                expected_manifest_sha256=req["expected_manifest_sha256"],
            )
            manifest, _ = verify_checkpoint_dir(
                ckpt_dir,
                expected_manifest_sha256=info.manifest_sha256,
                root_dir=self.checkpoint_store.root_dir,
            )
            adapter_dir = ckpt_dir
            base_model = base_model or info.base_model
        elif req["model_id"] is not None:
            with self._state_lock:
                session = self._models.get(req["model_id"])
                if session is None:
                    raise KeyError(f"Unknown model_id: {req['model_id']!r}")
            with session.lock:
                with self._state_lock:
                    if self._models.get(req["model_id"]) is not session:
                        raise KeyError(f"Unknown model_id: {req['model_id']!r}")
                exported, export_dir = self._op_save_weights_for_sampler(
                    session, {"name": f"sampler-{sampler_id}"}
                )
            manifest, _ = verify_checkpoint_dir(
                export_dir,
                expected_manifest_sha256=exported["manifest_sha256"],
                root_dir=self.checkpoint_store.root_dir,
                expected_kind="sampler_weights",
            )
            adapter_dir = export_dir
            base_model = base_model or exported["base_model"]

        if not base_model:
            raise ServiceValidationError("Could not resolve base_model for sampler")

        meta = self.engine.create_sampler(
            sampler_id,
            base_model,
            adapter_dir=adapter_dir,
            manifest=manifest,
        )
        out = meta.to_dict()
        if info is not None and not out.get("checkpoint_uri"):
            out["checkpoint_uri"] = info.uri
        if info is not None and not out.get("manifest_sha256"):
            out["manifest_sha256"] = info.manifest_sha256
        with self._state_lock:
            self._samplers[sampler_id] = out
        return out

    def _op_close_sampler(self, sampler_id: str) -> dict[str, Any]:
        with self._state_lock:
            if sampler_id not in self._samplers:
                raise KeyError(f"Unknown sampler_id: {sampler_id!r}")
        close_fn = getattr(self.engine, "close_sampler", None)
        if callable(close_fn):
            close_fn(sampler_id)
        with self._state_lock:
            self._samplers.pop(sampler_id, None)
        return {"closed": True, "sampler_id": sampler_id}

    def _op_sample(self, sampler_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        req = validate_sample_request(payload)
        with self._state_lock:
            if sampler_id not in self._samplers:
                raise KeyError(f"Unknown sampler_id: {sampler_id!r}")
        resp = self.engine.sample(
            sampler_id,
            req["prompt"],
            num_samples=req["num_samples"],
            sampling_params=req["sampling_params"],
            include_prompt_logprobs=req["include_prompt_logprobs"],
        )
        return resp.to_dict()

    def _op_compute_logprobs(self, sampler_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        req = validate_compute_logprobs_request(payload)
        with self._state_lock:
            if sampler_id not in self._samplers:
                raise KeyError(f"Unknown sampler_id: {sampler_id!r}")
        lps = self.engine.compute_logprobs(sampler_id, req["prompt"])
        return {"logprobs": list(lps), "sampler_id": sampler_id}

    def _read_confined_staged_blob(self, raw_path: str, expected_sha: str) -> bytes:
        """Strictly confine staged blob reads inside ``allowed_staged_blob_dir`` with zero oracle leak."""
        if self._staged_blobs_dir is None:
            raise ServiceError(
                "Path-based staged_blobs are disabled unless allowed_staged_blob_dir is configured",
                status_code=403,
                error_code="staged_blobs_forbidden",
            )
        if not isinstance(raw_path, str) or not raw_path or "\x00" in raw_path:
            raise CheckpointIntegrityError("Staged blob path rejected")
        root = self._staged_blobs_dir
        if root.is_symlink() or not root.is_dir():
            raise CheckpointIntegrityError("Staged blobs directory is unavailable")
        resolved_root = root.resolve()

        candidate = Path(raw_path)
        if not candidate.is_absolute():
            candidate = root / candidate

        # Refuse symlink target, traversal, subdirectories, or symlink components inside root.
        try:
            rel_parts = candidate.absolute().relative_to(root.absolute()).parts
        except ValueError as exc:
            raise CheckpointIntegrityError("Staged blob path rejected") from exc
        if len(rel_parts) != 1 or rel_parts[0] in ("", ".", ".."):
            raise CheckpointIntegrityError("Staged blob path rejected")

        # Strict filename match: ONLY <allowed_dir>/<64hex> (no subdirs or suffixes!).
        if rel_parts[0] != expected_sha:
            raise CheckpointIntegrityError("Staged blob filename does not match declared sha256")

        cur = root.absolute() / rel_parts[0]
        if cur.is_symlink():
            raise CheckpointIntegrityError("Staged blob path rejected")

        resolved_candidate = cur.resolve()
        if resolved_candidate == resolved_root or resolved_candidate.parent != resolved_root:
            raise CheckpointIntegrityError("Staged blob path rejected")

        return _read_regular_file_capped_nofollow(cur, self._max_staged_blob_bytes)

    def _resolve_staged_blobs(self, raw_staged: Any) -> dict[str, bytes]:
        if raw_staged is None:
            return {}
        if not isinstance(raw_staged, Mapping):
            raise ServiceValidationError("staged_blobs must be a JSON object")
        verified: dict[str, bytes] = {}
        for raw_key, spec in raw_staged.items():
            if not isinstance(raw_key, str):
                raise ServiceValidationError("staged_blobs keys must be strings")
            if raw_key.startswith(BLOB_URI_PREFIX):
                ref = BlobRef.parse(raw_key)
                expected_sha = ref.sha256
            elif is_sha256_hex(raw_key):
                expected_sha = raw_key
                ref = BlobRef(sha256=expected_sha)
            else:
                raise ServiceValidationError(
                    f"staged_blobs key must be 'blob://sha256:<64-hex>' or 64-hex, got {raw_key!r}"
                )

            data: bytes
            if isinstance(spec, str):
                data = self._read_confined_staged_blob(spec, expected_sha)
            elif isinstance(spec, Mapping):
                declared_sha = spec.get("sha256")
                if declared_sha is not None and not hmac.compare_digest(
                    str(declared_sha), expected_sha
                ):
                    raise CheckpointIntegrityError("Staged blob integrity verification failed")
                if "data_b64" in spec:
                    data = decode_base64_bytes(spec["data_b64"], "staged_blobs.data_b64")
                    if len(data) > self._max_staged_blob_bytes:
                        raise ServiceValidationError(
                            f"Staged blob exceeds max_staged_blob_bytes ({self._max_staged_blob_bytes})",
                            status_code=413,
                        )
                elif "path" in spec and isinstance(spec["path"], str):
                    data = self._read_confined_staged_blob(spec["path"], expected_sha)
                else:
                    raise ServiceValidationError(
                        "staged_blobs entry mapping requires 'path' or 'data_b64'"
                    )
            else:
                raise ServiceValidationError("staged_blobs entry must be a file path or object")

            try:
                verify_blob_bytes(ref, data)
            except CheckpointIntegrityError as exc:
                raise CheckpointIntegrityError("Staged blob integrity verification failed") from exc
            verified[expected_sha] = data
        return verified

    def _handle_lease_fence(
        self,
        norm_headers: Mapping[str, str],
        payload: Mapping[str, Any],
        *,
        envelope_obj: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Shared B2/N1 lease fencing handler for ``POST /v1/lease/fence`` and ``/rpc``."""
        is_admin = self._check_admin_auth(norm_headers)
        if self._admin_token is not None:
            if not is_admin:
                raise ServiceAuthError(
                    "POST /v1/lease/fence requires valid admin_token",
                    status_code=403,
                )
        else:
            self._check_auth(norm_headers)
        req = validate_lease_fence_request(payload)
        if not is_admin:
            if (
                not req["revoke"]
                or req["fencing_token"] is not None
                or req["lease_id"] is not None
            ):
                raise ServiceAuthError(
                    "POST /v1/lease/fence without admin_token is revoke-only",
                    status_code=403,
                )
            lease_snap = self.lease_fence.snapshot()
            if lease_snap["active"]:
                h_lid, h_tok, _, _, _ = self._extract_lease_and_meta(norm_headers, envelope_obj)
                if not lease_snap["revoked"]:
                    self.lease_fence.verify(h_lid, h_tok)
        return self.lease_fence.update(
            revoke=req["revoke"],
            lease_id=req["lease_id"],
            fencing_token=req["fencing_token"],
            reason=req["reason"],
            is_admin=is_admin,
        )

    def _dispatch_rpc(
        self,
        norm_headers: Mapping[str, str],
        raw_body: bytes,
    ) -> tuple[int, dict[str, str], bytes]:
        # Authenticate BEFORE parsing untrusted JSON request bodies.
        if self._auth_token and not self._check_admin_auth(norm_headers):
            self._check_auth(norm_headers)

        envelope = parse_strict_json(raw_body)
        if not isinstance(envelope, Mapping):
            raise ServiceValidationError("/rpc body must be a JSON object")

        method_raw = envelope.get("method")
        if not isinstance(method_raw, str) or not method_raw.strip():
            raise ServiceValidationError("/rpc requires non-empty 'method'")
        method = method_raw.strip()

        # fence_lease validates admin_token (or user auth when admin_token is unset);
        # all other /rpc methods validate standard Bearer auth.
        if method != "fence_lease":
            self._check_auth(norm_headers)

        deadline = _parse_deadline_epoch(envelope.get("deadline_at"))
        if deadline is not None and time.time() > deadline:
            raise ServiceUnavailableError("RPC deadline_at exceeded before execution")

        call_id = envelope.get("call_id")
        call_meta: dict[str, Any] = {}
        if call_id is not None:
            if not isinstance(call_id, str) or not call_id.strip():
                raise ServiceValidationError("call_id must be a non-empty string")
            call_meta["call_id"] = call_id

        lease_id, fencing_token, idem_key, seq, req_epoch = self._extract_lease_and_meta(
            norm_headers, envelope
        )

        staged = self._resolve_staged_blobs(envelope.get("staged_blobs"))
        raw_payload = envelope.get("payload", {})
        if raw_payload is None:
            raw_payload = {}
        if not isinstance(raw_payload, Mapping):
            raise ServiceValidationError("/rpc 'payload' must be a JSON object")

        def _fetch_blob(ref: BlobRef) -> bytes:
            if ref.sha256 in staged:
                return staged[ref.sha256]
            return self._read_blob_bytes(ref.sha256)

        resolved_payload = resolve_blob_envelopes(dict(raw_payload), fetch_fn=_fetch_blob)
        if not isinstance(resolved_payload, Mapping):
            raise ServiceValidationError("Resolved /rpc payload must be a JSON object")

        # Also check seq/session_epoch inside payload if not set on envelope/headers.
        if seq is None and "seq" in resolved_payload:
            seq = parse_optional_nonneg_int(resolved_payload.get("seq"), "seq")
            if seq is not None and seq < 1:
                raise ServiceValidationError(f"seq must be >= 1, got {seq}")
        if req_epoch is None and "session_epoch" in resolved_payload:
            req_epoch = parse_optional_nonneg_int(
                resolved_payload.get("session_epoch"), "session_epoch"
            )
            if req_epoch is not None and req_epoch < 1:
                raise ServiceValidationError(f"session_epoch must be >= 1, got {req_epoch}")

        mutating_methods = frozenset(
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
        is_emergency = bool(
            method == "save_state"
            and (
                resolved_payload.get("emergency") is True
                or norm_headers.get(HEADER_EMERGENCY_CHECKPOINT.lower()) in ("1", "true", "yes")
            )
        )
        self._enter_in_flight(mutating=(method in mutating_methods), allow_emergency=is_emergency)
        try:
            req_sha = canonical_digest({"rpc_method": method, "payload": resolved_payload})

            if method == "capabilities":
                return self._json_reply(200, {"ok": True, "result": self._op_capabilities(), **call_meta})

            if method == "get_model":
                mid = resolved_payload.get("model_id")
                if not is_safe_id(mid):
                    raise ServiceValidationError("get_model requires valid 'model_id'")
                return self._json_reply(
                    200, {"ok": True, "result": self._op_get_model(str(mid)), **call_meta}
                )

            if method == "get_sampler":
                sid = resolved_payload.get("sampler_id")
                if not is_safe_id(sid):
                    raise ServiceValidationError("get_sampler requires valid 'sampler_id'")
                return self._json_reply(
                    200, {"ok": True, "result": self._op_get_sampler(str(sid)), **call_meta}
                )

            if method == "fence_lease":
                lease_status = self._handle_lease_fence(
                    norm_headers,
                    resolved_payload,
                    envelope_obj=envelope,
                )
                return self._json_reply(
                    200,
                    {"ok": True, "result": {"ok": True, "lease": lease_status}, **call_meta},
                )

            if method == "list_checkpoints":
                kind = resolved_payload.get("kind")
                mid = resolved_payload.get("model_id")
                items = [
                    self._enrich_checkpoint_dict(c)
                    for c in self.checkpoint_store.list_checkpoints(kind=kind, model_id=mid)
                ]
                return self._json_reply(
                    200, {"ok": True, "result": {"checkpoints": items}, **call_meta}
                )

            if method == "get_checkpoint":
                cid = resolved_payload.get("checkpoint_id") or resolved_payload.get("checkpoint_uri")
                if not isinstance(cid, str) or not cid.strip():
                    raise ServiceValidationError("get_checkpoint requires 'checkpoint_id'")
                info = self.checkpoint_store.get_checkpoint(cid.strip())
                return self._json_reply(
                    200, {"ok": True, "result": self._enrich_checkpoint_dict(info), **call_meta}
                )

            if method == "create_model":
                status, raw = self._run_idempotent_global_mutation(
                    scope="rpc:create_model",
                    req_sha256=req_sha,
                    lease_id=lease_id,
                    fencing_token=fencing_token,
                    idem_key=idem_key,
                    fn=lambda: {"ok": True, "result": self._op_create_model(resolved_payload), **call_meta},
                )
                return self._bytes_reply(status, raw)

            if method == "close_model":
                mid = resolved_payload.get("model_id")
                if not is_safe_id(mid):
                    raise ServiceValidationError("close_model requires valid 'model_id'")
                status, raw = self._run_idempotent_global_mutation(
                    scope=f"rpc:close_model:{mid}",
                    req_sha256=req_sha,
                    lease_id=lease_id,
                    fencing_token=fencing_token,
                    idem_key=idem_key,
                    fn=lambda: {"ok": True, "result": self._op_close_model(str(mid)), **call_meta},
                )
                return self._bytes_reply(status, raw)

            if method == "forward":
                mid = resolved_payload.get("model_id")
                if not is_safe_id(mid):
                    raise ServiceValidationError("forward requires valid 'model_id'")
                res = self._op_forward(str(mid), resolved_payload)
                return self._json_reply(200, {"ok": True, "result": res, **call_meta})

            if method in (
                "forward_backward",
                "optim_step",
                "save_state",
                "load_state",
                "save_weights_for_sampler",
            ):
                mid = resolved_payload.get("model_id")
                if not is_safe_id(mid):
                    raise ServiceValidationError(f"{method} requires valid 'model_id'")
                artifact_box: list[dict[str, Any]] = []

                def _exec_model(sess: _ModelSession) -> dict[str, Any]:
                    if method == "forward_backward":
                        return self._op_forward_backward(sess, resolved_payload)
                    if method == "optim_step":
                        return self._op_optim_step(sess, resolved_payload)
                    if method == "load_state":
                        return self._op_load_state(sess, resolved_payload)
                    if method == "save_state":
                        next_s = sess.next_seq + (1 if seq is not None else 0)
                        out, ckpt_dir = self._op_save_state(
                            sess, resolved_payload, next_seq_after=next_s
                        )
                        artifact_box.append(
                            {
                                "kind": out["kind"],
                                "name": out["name"],
                                "path": str(ckpt_dir),
                                "checkpoint_id": out["checkpoint_id"],
                                "uri": out["uri"],
                                "manifest_sha256": out["manifest_sha256"],
                                "safetensors_only": True,
                            }
                        )
                        return out
                    out, export_dir = self._op_save_weights_for_sampler(sess, resolved_payload)
                    artifact_box.append(
                        {
                            "kind": out["kind"],
                            "name": out["name"],
                            "path": str(export_dir),
                            "checkpoint_id": out["checkpoint_id"],
                            "uri": out["uri"],
                            "manifest_sha256": out["manifest_sha256"],
                            "safetensors_only": True,
                        }
                    )
                    return out

                def _extra(_res: dict[str, Any]) -> dict[str, Any]:
                    extra = dict(call_meta)
                    if artifact_box:
                        extra["publish_artifact"] = artifact_box[0]
                    return extra

                status, raw = self._run_model_mutation(
                    scope=f"rpc:{method}",
                    model_id=str(mid),
                    req_sha256=req_sha,
                    lease_id=lease_id,
                    fencing_token=fencing_token,
                    idem_key=idem_key,
                    seq=seq,
                    req_epoch=req_epoch,
                    is_load_state=(method == "load_state"),
                    allow_spill=(method == "forward_backward"),
                    rpc_envelope=True,
                    extra_rpc_fn=_extra,
                    fn=_exec_model,
                )
                return self._bytes_reply(status, raw)

            if method == "create_sampler":
                status, raw = self._run_idempotent_global_mutation(
                    scope="rpc:create_sampler",
                    req_sha256=req_sha,
                    lease_id=lease_id,
                    fencing_token=fencing_token,
                    idem_key=idem_key,
                    fn=lambda: {
                        "ok": True,
                        "result": self._op_create_sampler(resolved_payload),
                        **call_meta,
                    },
                )
                return self._bytes_reply(status, raw)

            if method == "close_sampler":
                sid = resolved_payload.get("sampler_id")
                if not is_safe_id(sid):
                    raise ServiceValidationError("close_sampler requires valid 'sampler_id'")
                status, raw = self._run_idempotent_global_mutation(
                    scope=f"rpc:close_sampler:{sid}",
                    req_sha256=req_sha,
                    lease_id=lease_id,
                    fencing_token=fencing_token,
                    idem_key=idem_key,
                    fn=lambda: {
                        "ok": True,
                        "result": self._op_close_sampler(str(sid)),
                        **call_meta,
                    },
                )
                return self._bytes_reply(status, raw)

            if method == "sample":
                sid = resolved_payload.get("sampler_id")
                if not is_safe_id(sid):
                    raise ServiceValidationError("sample requires valid 'sampler_id'")
                res = self._op_sample(str(sid), resolved_payload)
                final_obj = self._maybe_spill_result(
                    res, rpc_envelope=True, extra_envelope=call_meta
                )
                return self._json_reply(200, final_obj)

            if method == "compute_logprobs":
                sid = resolved_payload.get("sampler_id")
                if not is_safe_id(sid):
                    raise ServiceValidationError("compute_logprobs requires valid 'sampler_id'")
                res = self._op_compute_logprobs(str(sid), resolved_payload)
                return self._json_reply(200, {"ok": True, "result": res, **call_meta})

            raise ServiceValidationError(f"Unsupported /rpc method: {method!r}")
        finally:
            self._leave_in_flight()

    # ------------------------------------------------------------------
    # Pure HTTP dispatcher (shared by live HTTP/UDS handler and tests)
    # ------------------------------------------------------------------

    def _json_reply(
        self, status: int, payload: Mapping[str, Any]
    ) -> tuple[int, dict[str, str], bytes]:
        raw = dump_strict_json(payload)
        return self._bytes_reply(status, raw)

    def _bytes_reply(
        self,
        status: int,
        raw: bytes,
        *,
        content_type: str = "application/json; charset=utf-8",
        extra_headers: Mapping[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        headers = {
            "Content-Type": content_type,
            "Content-Length": str(len(raw)),
            "Cache-Control": "no-store",
            HEADER_PROTOCOL_VERSION: SERVICE_PROTOCOL_VERSION,
        }
        if extra_headers:
            headers.update(extra_headers)
        return status, headers, raw

    def dispatch(
        self,
        *,
        method: str,
        path: str,
        headers: Mapping[str, str] | None = None,
        body: bytes | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        """Pure protocol dispatcher for all ``/v1/*``, ``/healthz``, and ``/rpc`` routes."""
        norm_headers = {str(k).lower(): str(v) for k, v in (headers or {}).items()}
        split = urllib.parse.urlsplit(path)
        route = split.path
        query = urllib.parse.parse_qs(split.query, keep_blank_values=False)
        raw_body = body or b""

        try:
            if len(raw_body) > self.max_request_bytes:
                raise ServiceValidationError(
                    f"Request exceeds max_request_bytes ({self.max_request_bytes})",
                    status_code=413,
                )

            # Liveness / health routes (accessible even during drain).
            if method == "GET" and route == "/healthz":
                return self._json_reply(200, {"ok": True})
            if method == "GET" and route == "/v1/health":
                return self._json_reply(200, self._op_health())

            # Propagator UDS worker bridge.
            if method == "POST" and route == "/rpc":
                return self._dispatch_rpc(norm_headers, raw_body)

            # Admin/control lease revocation & fencing endpoint (B2, N1).
            if method == "POST" and route == "/v1/lease/fence":
                if self._admin_token is not None:
                    if not self._check_admin_auth(norm_headers):
                        raise ServiceAuthError(
                            "POST /v1/lease/fence requires valid admin_token",
                            status_code=403,
                        )
                else:
                    self._check_auth(norm_headers)
                payload = parse_strict_json(raw_body)
                if not isinstance(payload, Mapping):
                    raise ServiceValidationError("Request body must be a JSON object")
                lease_status = self._handle_lease_fence(norm_headers, payload)
                return self._json_reply(200, {"ok": True, "lease": lease_status})

            # All remaining /v1/* routes enforce Bearer auth when configured.
            self._check_auth(norm_headers)

            if method == "GET" and route == "/v1/capabilities":
                return self._json_reply(200, self._op_capabilities())

            # Content-addressed spilled blob retrieval.
            if method == "GET" and route.startswith("/v1/blobs/"):
                suffix = route[len("/v1/blobs/") :]
                digest = suffix[len("sha256:") :] if suffix.startswith("sha256:") else suffix
                blob_bytes = self._read_blob_bytes(digest)
                return self._bytes_reply(
                    200,
                    blob_bytes,
                    content_type="application/octet-stream",
                    extra_headers={"X-Nlop-Blob-Sha256": digest},
                )

            # Checkpoint listing & lookup.
            if method == "GET" and route == "/v1/checkpoints":
                kind_q = query.get("kind", [None])[0]
                mid_q = query.get("model_id", [None])[0]
                items = [
                    self._enrich_checkpoint_dict(c)
                    for c in self.checkpoint_store.list_checkpoints(kind=kind_q, model_id=mid_q)
                ]
                return self._json_reply(200, {"checkpoints": items})

            if method == "GET" and route.startswith("/v1/checkpoints/"):
                ckpt_id = urllib.parse.unquote(route[len("/v1/checkpoints/") :])
                if not is_safe_id(ckpt_id):
                    raise CheckpointIntegrityError(f"Unsafe checkpoint_id: {ckpt_id!r}")
                info = self.checkpoint_store.get_checkpoint(ckpt_id)
                return self._json_reply(200, self._enrich_checkpoint_dict(info))

            # Model creation.
            if method == "POST" and route == "/v1/models":
                payload = parse_strict_json(raw_body)
                if not isinstance(payload, Mapping):
                    raise ServiceValidationError("Request body must be a JSON object")
                lease_id, fencing_token, idem_key, _, _ = self._extract_lease_and_meta(
                    norm_headers, payload
                )
                self._enter_in_flight(mutating=True)
                try:
                    req_sha = canonical_digest({"route": route, "body": payload})
                    status, raw = self._run_idempotent_global_mutation(
                        scope="POST:/v1/models",
                        req_sha256=req_sha,
                        lease_id=lease_id,
                        fencing_token=fencing_token,
                        idem_key=idem_key,
                        fn=lambda: self._op_create_model(payload),
                    )
                    return self._bytes_reply(status, raw)
                finally:
                    self._leave_in_flight()

            # Model-scoped routes: /v1/models/{model_id}[/{action}]
            if route.startswith("/v1/models/"):
                parts = route[len("/v1/models/") :].split("/")
                model_id = urllib.parse.unquote(parts[0])
                if not is_safe_id(model_id):
                    raise ServiceValidationError(f"Unsafe model_id: {model_id!r}")

                if len(parts) == 1 and method == "GET":
                    return self._json_reply(200, self._op_get_model(model_id))

                if len(parts) == 1 and method == "DELETE":
                    lease_id, fencing_token, idem_key, _, _ = self._extract_lease_and_meta(
                        norm_headers
                    )
                    self._enter_in_flight(mutating=True)
                    try:
                        req_sha = canonical_digest({"route": route, "method": "DELETE"})
                        status, raw = self._run_idempotent_global_mutation(
                            scope=f"DELETE:/v1/models/{model_id}",
                            req_sha256=req_sha,
                            lease_id=lease_id,
                            fencing_token=fencing_token,
                            idem_key=idem_key,
                            fn=lambda: self._op_close_model(model_id),
                        )
                        return self._bytes_reply(status, raw)
                    finally:
                        self._leave_in_flight()

                if len(parts) == 2 and method == "POST":
                    action = parts[1]
                    payload = parse_strict_json(raw_body)
                    if not isinstance(payload, Mapping):
                        raise ServiceValidationError("Request body must be a JSON object")

                    if action == "forward":
                        self._enter_in_flight(mutating=False)
                        try:
                            res = self._op_forward(model_id, payload)
                            return self._json_reply(200, res)
                        finally:
                            self._leave_in_flight()

                    if action in (
                        "forward_backward",
                        "optim_step",
                        "save_state",
                        "load_state",
                        "save_weights_for_sampler",
                    ):
                        lease_id, fencing_token, idem_key, seq, req_epoch = (
                            self._extract_lease_and_meta(norm_headers, payload)
                        )
                        is_emergency = bool(
                            action == "save_state"
                            and (
                                payload.get("emergency") is True
                                or norm_headers.get(HEADER_EMERGENCY_CHECKPOINT.lower())
                                in ("1", "true", "yes")
                            )
                        )
                        self._enter_in_flight(mutating=True, allow_emergency=is_emergency)
                        try:
                            req_sha = canonical_digest({"route": route, "body": payload})

                            def _exec_rest(sess: _ModelSession) -> dict[str, Any]:
                                if action == "forward_backward":
                                    return self._op_forward_backward(sess, payload)
                                if action == "optim_step":
                                    return self._op_optim_step(sess, payload)
                                if action == "load_state":
                                    return self._op_load_state(sess, payload)
                                if action == "save_state":
                                    next_s = sess.next_seq + (1 if seq is not None else 0)
                                    out, _ = self._op_save_state(
                                        sess, payload, next_seq_after=next_s
                                    )
                                    return out
                                out, _ = self._op_save_weights_for_sampler(sess, payload)
                                return out

                            status, raw = self._run_model_mutation(
                                scope=f"POST:/v1/models/{action}",
                                model_id=model_id,
                                req_sha256=req_sha,
                                lease_id=lease_id,
                                fencing_token=fencing_token,
                                idem_key=idem_key,
                                seq=seq,
                                req_epoch=req_epoch,
                                is_load_state=(action == "load_state"),
                                allow_spill=(action == "forward_backward"),
                                rpc_envelope=False,
                                fn=_exec_rest,
                            )
                            return self._bytes_reply(status, raw)
                        finally:
                            self._leave_in_flight()

            # Sampler routes: /v1/samplers[/{sampler_id}[/{action}]]
            if method == "POST" and route == "/v1/samplers":
                payload = parse_strict_json(raw_body)
                if not isinstance(payload, Mapping):
                    raise ServiceValidationError("Request body must be a JSON object")
                lease_id, fencing_token, idem_key, _, _ = self._extract_lease_and_meta(
                    norm_headers, payload
                )
                self._enter_in_flight(mutating=True)
                try:
                    req_sha = canonical_digest({"route": route, "body": payload})
                    status, raw = self._run_idempotent_global_mutation(
                        scope="POST:/v1/samplers",
                        req_sha256=req_sha,
                        lease_id=lease_id,
                        fencing_token=fencing_token,
                        idem_key=idem_key,
                        fn=lambda: self._op_create_sampler(payload),
                    )
                    return self._bytes_reply(status, raw)
                finally:
                    self._leave_in_flight()

            if route.startswith("/v1/samplers/"):
                parts = route[len("/v1/samplers/") :].split("/")
                sampler_id = urllib.parse.unquote(parts[0])
                if not is_safe_id(sampler_id):
                    raise ServiceValidationError(f"Unsafe sampler_id: {sampler_id!r}")

                if len(parts) == 1 and method == "GET":
                    return self._json_reply(200, self._op_get_sampler(sampler_id))

                if len(parts) == 1 and method == "DELETE":
                    lease_id, fencing_token, idem_key, _, _ = self._extract_lease_and_meta(
                        norm_headers
                    )
                    self._enter_in_flight(mutating=True)
                    try:
                        req_sha = canonical_digest({"route": route, "method": "DELETE"})
                        status, raw = self._run_idempotent_global_mutation(
                            scope=f"DELETE:/v1/samplers/{sampler_id}",
                            req_sha256=req_sha,
                            lease_id=lease_id,
                            fencing_token=fencing_token,
                            idem_key=idem_key,
                            fn=lambda: self._op_close_sampler(sampler_id),
                        )
                        return self._bytes_reply(status, raw)
                    finally:
                        self._leave_in_flight()

                if len(parts) == 2 and method == "POST":
                    action = parts[1]
                    payload = parse_strict_json(raw_body)
                    if not isinstance(payload, Mapping):
                        raise ServiceValidationError("Request body must be a JSON object")
                    if action == "sample":
                        self._enter_in_flight(mutating=False)
                        try:
                            res = self._op_sample(sampler_id, payload)
                            return self._json_reply(
                                200, self._maybe_spill_result(res, rpc_envelope=False)
                            )
                        finally:
                            self._leave_in_flight()
                    if action == "compute_logprobs":
                        self._enter_in_flight(mutating=False)
                        try:
                            res = self._op_compute_logprobs(sampler_id, payload)
                            return self._json_reply(200, res)
                        finally:
                            self._leave_in_flight()

            return self._json_reply(
                404,
                {
                    "ok": False,
                    "error": "not_found",
                    "message": redact_secrets(
                        f"Unknown endpoint {method} {route}", extra_secrets=self._secrets()
                    ),
                },
            )
        except BaseException as exc:
            status, err_payload = error_to_http_payload(exc, extra_secrets=self._secrets())
            return self._json_reply(status, err_payload)

    # ------------------------------------------------------------------
    # HTTP / UDS server lifecycle
    # ------------------------------------------------------------------

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        service_server = self

        class _ServiceHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def address_string(self) -> str:
                if isinstance(self.client_address, tuple) and self.client_address:
                    return str(self.client_address[0])
                return "uds"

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

            def _read_body_strict(self) -> tuple[bytes | None, bool]:
                cl_values = self.headers.get_all("Content-Length") or []
                if len(cl_values) > 1:
                    status, headers, raw = service_server._json_reply(
                        400,
                        {"ok": False, "error": "validation_error", "message": "Duplicate Content-Length"},
                    )
                    self._write_reply(status, headers, raw, close_connection=True)
                    return None, False
                raw_len = cl_values[0] if cl_values else None
                if raw_len is None:
                    status, headers, raw = service_server._json_reply(
                        411,
                        {
                            "ok": False,
                            "error": "validation_error",
                            "message": "Content-Length header is required",
                        },
                    )
                    self._write_reply(status, headers, raw, close_connection=True)
                    return None, False
                try:
                    length = int(raw_len)
                except ValueError:
                    status, headers, raw = service_server._json_reply(
                        400,
                        {"ok": False, "error": "validation_error", "message": "Invalid Content-Length"},
                    )
                    self._write_reply(status, headers, raw, close_connection=True)
                    return None, False
                if length < 0:
                    status, headers, raw = service_server._json_reply(
                        400,
                        {"ok": False, "error": "validation_error", "message": "Negative Content-Length"},
                    )
                    self._write_reply(status, headers, raw, close_connection=True)
                    return None, False
                if length > service_server.max_request_bytes:
                    status, headers, raw = service_server._json_reply(
                        413,
                        {
                            "ok": False,
                            "error": "validation_error",
                            "message": f"Request exceeds {service_server.max_request_bytes} bytes",
                        },
                    )
                    self._write_reply(status, headers, raw, close_connection=True)
                    return None, False
                return self.rfile.read(length), True

            def _handle_method(self, method: str, *, has_body: bool = False) -> None:
                body: bytes | None = None
                if has_body:
                    body, ok = self._read_body_strict()
                    if not ok:
                        return
                status, headers, raw = service_server.dispatch(
                    method=method,
                    path=self.path,
                    headers=dict(self.headers.items()),
                    body=body,
                )
                self._write_reply(status, headers, raw)

            def do_GET(self) -> None:  # noqa: N802
                self._handle_method("GET")

            def do_POST(self) -> None:  # noqa: N802
                self._handle_method("POST", has_body=True)

            def do_DELETE(self) -> None:  # noqa: N802
                self._handle_method("DELETE")

            def do_PUT(self) -> None:  # noqa: N802
                self._handle_method("PUT")

            def do_PATCH(self) -> None:  # noqa: N802
                self._handle_method("PATCH")

        return _ServiceHandler

    def _bind_server(self) -> None:
        if self._httpd is not None:
            return
        handler = self._make_handler()
        if self.uds_path is not None:
            _prepare_uds_path(self.uds_path)
            with _UMASK_LOCK:
                old_umask = os.umask(0o177)
                try:
                    httpd = _ThreadingUnixHTTPServer(str(self.uds_path), handler)
                finally:
                    os.umask(old_umask)
            os.chmod(self.uds_path, 0o600)
            st = os.lstat(self.uds_path)
            self._uds_inode = (st.st_dev, st.st_ino)
            self._httpd = httpd
        else:
            server_cls = (
                _ReusableThreadingHTTPServerV6 if self._is_ipv6 else _ReusableThreadingHTTPServer
            )
            self._httpd = server_cls((self._bind_host, self._bind_port), handler)

    def start(self) -> OperatorServiceServer:
        """Bind socket and start serving in a background daemon thread."""
        self._bind_server()
        assert self._httpd is not None
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(
                target=self._httpd.serve_forever,
                kwargs={"poll_interval": 0.1},
                name="nlop-service-server",
                daemon=True,
            )
            self._thread.start()
        return self

    def serve_forever(self, *, install_signals: bool = True) -> None:
        """Bind socket and serve until interrupted or ``SIGTERM`` triggers graceful drain."""
        self._bind_server()
        assert self._httpd is not None

        prev_sigterm = None
        prev_sigint = None
        can_install = install_signals and threading.current_thread() is threading.main_thread()

        def _on_signal(signum: int, _frame: Any) -> None:
            self.begin_drain(f"signal_{signum}")

            def _stop() -> None:
                self.drain_and_wait(self.drain_timeout_seconds)
                if self._httpd is not None:
                    self._httpd.shutdown()

            threading.Thread(target=_stop, name="nlop-service-drain", daemon=True).start()

        if can_install:
            prev_sigterm = signal.signal(signal.SIGTERM, _on_signal)
            prev_sigint = signal.signal(signal.SIGINT, _on_signal)
        try:
            self._httpd.serve_forever(poll_interval=0.2)
        finally:
            if can_install:
                if prev_sigterm is not None:
                    signal.signal(signal.SIGTERM, prev_sigterm)
                if prev_sigint is not None:
                    signal.signal(signal.SIGINT, prev_sigint)
            self.close()

    def close(self) -> None:
        """Gracefully drain, close HTTP/UDS server, unlink owned UDS inode, and shutdown engine."""
        if self._closed:
            return
        self._closed = True
        self.drain_and_wait(timeout=min(self.drain_timeout_seconds, 5.0))
        httpd = self._httpd
        self._httpd = None
        if httpd is not None:
            try:
                httpd.shutdown()
            except Exception:
                pass
            try:
                httpd.server_close()
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None

        # Remove UDS file ONLY if its (st_dev, st_ino) matches the socket WE created!
        if self.uds_path is not None and self._uds_inode is not None:
            try:
                st = os.lstat(self.uds_path)
                if stat.S_ISSOCK(st.st_mode) and (st.st_dev, st.st_ino) == self._uds_inode:
                    os.unlink(self.uds_path)
            except FileNotFoundError:
                pass
            except OSError:
                pass
            finally:
                self._uds_inode = None

        if self._blob_sweep_lock_fh is not None:
            if fcntl is not None:
                try:
                    fcntl.flock(self._blob_sweep_lock_fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
            try:
                self._blob_sweep_lock_fh.close()
            except OSError:
                pass
            self._blob_sweep_lock_fh = None

        self.engine.shutdown()

    def __enter__(self) -> OperatorServiceServer:
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.close()
