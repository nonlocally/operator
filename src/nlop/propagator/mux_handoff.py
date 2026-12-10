"""Verified LoRA adapter hot-swap publisher and mode-aware GPU multiplexer yield guard.

Architecture boundary:
    The host ``nlprop-worker`` process (NOT an isolated ``--network=none`` container)
    owns invoking the local ``gpu-mux`` admin endpoints (``admin.sock`` UDS or
    loopback-guarded HTTP) for yield acquire/renew/release and verified LoRA hot-swap.
"""

from __future__ import annotations

import hashlib
import http.client
import math
import os
import socket
import stat
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from nlop.model_families import verify_vllm_adapter_export
from nlop.propagator.client import (
    HttpResponse,
    PropagatorClient,
    PropagatorError,
    _coerce_response,
    _dumps_strict_json,
    _loads_strict_json,
    _NoRedirectHandler,
    _RedirectBlockedError,
    pack_directory_tar_gz,
    scrub_secrets,
    validate_relative_posix_path,
)
from nlop.rewards.protocol import MIN_NON_LOOPBACK_TOKEN_LEN, is_loopback_host, is_sha256_hex

VALID_YIELD_MODES: tuple[str, ...] = ("sleep", "stop")
VALID_AUTH_HEADER_MODES: tuple[str, ...] = ("both", "x-gpu-mux-admin", "bearer")

MuxTransport = Callable[
    [str, str, dict[str, str], bytes | None, float],
    HttpResponse | tuple[int, dict[str, str], bytes] | tuple[int, bytes],
]


class MuxError(PropagatorError):
    """Base error for ``gpu-mux`` configuration, verification, handoff, and yield operations."""


class MuxConfigError(MuxError, ValueError):
    """Invalid or insecure ``gpu-mux`` admin configuration."""


class AdapterVerificationError(MuxError, ValueError):
    """Pre-publish LoRA adapter manifest / SHA-256 / path-safety verification failure."""


class GpuYieldError(MuxError):
    """GPU yield acquire, VRAM/PID verification, renew, or release failure."""


def _validate_token_chars(token: str) -> str:
    if any(ord(ch) < 0x20 or ord(ch) > 0x7E for ch in token):
        raise MuxConfigError("auth_token contains invalid HTTP header characters")
    cleaned = token.strip()
    if not cleaned:
        raise MuxConfigError("auth_token must not be empty")
    return cleaned


@dataclass(frozen=True)
class MuxAdminConfig:
    """Security-hardened configuration for ``gpu-mux`` admin endpoints."""

    admin_url: str = "http://127.0.0.1:8080"
    admin_uds_path: Path | str | None = None
    auth_token: str | None = None
    auth_header_mode: Literal["both", "x-gpu-mux-admin", "bearer"] = "both"
    allow_non_loopback: bool = False
    timeout_s: float = 30.0
    swap_path: str = "/admin/swap_lora"
    yield_acquire_path: str = "/admin/yield/acquire"
    yield_renew_path: str = "/admin/yield/renew"
    yield_release_path: str = "/admin/yield/release"
    status_path: str = "/admin/status"

    def __post_init__(self) -> None:
        if self.auth_header_mode not in VALID_AUTH_HEADER_MODES:
            raise MuxConfigError(
                f"Unsupported auth_header_mode {self.auth_header_mode!r}; "
                f"expected one of {VALID_AUTH_HEADER_MODES}"
            )

        cleaned_token: str | None = None
        if self.auth_token is not None:
            cleaned_token = _validate_token_chars(self.auth_token)
            object.__setattr__(self, "auth_token", cleaned_token)

        if self.admin_uds_path is not None:
            uds = Path(self.admin_uds_path)
            if not str(uds).strip():
                raise MuxConfigError("admin_uds_path must not be empty")
            object.__setattr__(self, "admin_uds_path", uds)
        else:
            parsed = urllib.parse.urlsplit(self.admin_url)
            if parsed.scheme not in ("http", "https") or not parsed.hostname:
                raise MuxConfigError(f"Invalid mux admin_url: {self.admin_url!r}")
            if not is_loopback_host(parsed.hostname):
                if not self.allow_non_loopback:
                    raise MuxConfigError(
                        f"Refusing non-loopback mux admin_url {self.admin_url!r} without "
                        "allow_non_loopback=True"
                    )
                if not cleaned_token or len(cleaned_token) < MIN_NON_LOOPBACK_TOKEN_LEN:
                    raise MuxConfigError(
                        f"Non-loopback mux admin_url requires auth_token of length >= "
                        f"{MIN_NON_LOOPBACK_TOKEN_LEN}"
                    )
            object.__setattr__(self, "admin_url", self.admin_url.strip().rstrip("/"))

        if (
            isinstance(self.timeout_s, bool)
            or not isinstance(self.timeout_s, (int, float))
            or not math.isfinite(float(self.timeout_s))
            or float(self.timeout_s) <= 0
        ):
            raise MuxConfigError("timeout_s must be finite and positive")
        object.__setattr__(self, "timeout_s", float(self.timeout_s))

        for path_attr in (
            "swap_path",
            "yield_acquire_path",
            "yield_renew_path",
            "yield_release_path",
            "status_path",
        ):
            val = getattr(self, path_attr)
            if not isinstance(val, str) or not val.startswith("/"):
                raise MuxConfigError(f"{path_attr} must start with '/'")

    def __repr__(self) -> str:
        masked = "***" if self.auth_token else None
        return (
            f"MuxAdminConfig(admin_url={self.admin_url!r}, "
            f"admin_uds_path={self.admin_uds_path!r}, auth_token={masked!r})"
        )


class _MuxUnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, uds_path: Path, timeout: float = 30.0) -> None:
        super().__init__("localhost", timeout=timeout)
        self._uds_path = uds_path

    def connect(self) -> None:
        if self._uds_path.is_symlink():
            raise MuxError(f"Refusing symlink gpu-mux admin socket: {self._uds_path}")
        try:
            st = os.lstat(self._uds_path)
        except OSError as exc:
            raise MuxError(f"gpu-mux admin socket missing at {self._uds_path}: {exc}") from exc
        if not stat.S_ISSOCK(st.st_mode):
            raise MuxError(f"Path is not a Unix domain socket: {self._uds_path}")
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(str(self._uds_path))
        self.sock = sock


def _build_mux_headers(config: MuxAdminConfig, has_body: bool) -> dict[str, str]:
    headers: dict[str, str] = {}
    if has_body:
        headers["Content-Type"] = "application/json; charset=utf-8"
    if config.auth_token:
        if config.auth_header_mode in ("both", "x-gpu-mux-admin"):
            headers["x-gpu-mux-admin"] = config.auth_token
        if config.auth_header_mode in ("both", "bearer"):
            headers["Authorization"] = f"Bearer {config.auth_token}"
    # Strip any accidental proxy headers defensively.
    return {k: v for k, v in headers.items() if not k.lower().startswith("proxy-")}


def _mux_send_json(
    config: MuxAdminConfig,
    method: str,
    path: str,
    payload: Mapping[str, Any] | None = None,
    *,
    transport: MuxTransport | None = None,
    error_cls: type[MuxError] = MuxError,
) -> dict[str, Any]:
    secrets = (config.auth_token,) if config.auth_token else ()
    body = _dumps_strict_json(dict(payload)) if payload is not None else None
    headers = _build_mux_headers(config, has_body=body is not None)
    url = (
        f"http+unix://{config.admin_uds_path}{path}"
        if config.admin_uds_path is not None
        else f"{config.admin_url}{path}"
    )

    if transport is not None:
        try:
            raw_resp = transport(method, url, headers, body, config.timeout_s)
        except MuxError:
            raise
        except Exception as exc:
            raise error_cls(
                scrub_secrets(f"gpu-mux transport error on {path}: {exc}", secrets),
                code="transport_error",
                http_status=503,
            ) from exc
        resp = _coerce_response(raw_resp)
    elif config.admin_uds_path is not None:
        conn = _MuxUnixHTTPConnection(Path(config.admin_uds_path), timeout=config.timeout_s)
        try:
            conn.request(method, path, body=body, headers=headers)
            raw = conn.getresponse()
            resp = HttpResponse(
                status=int(raw.status),
                headers={k: v for k, v in raw.getheaders()},
                body=raw.read(),
            )
        except (OSError, http.client.HTTPException) as exc:
            raise error_cls(
                scrub_secrets(f"gpu-mux UDS request failed on {path}: {exc}", secrets),
                code="transport_error",
                http_status=503,
            ) from exc
        finally:
            conn.close()
    else:
        # Disable ALL HTTP proxies (ProxyHandler({})) and block ALL redirects.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler())
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with opener.open(req, timeout=config.timeout_s) as raw:
                resp = HttpResponse(
                    status=int(raw.status),
                    headers={k: v for k, v in raw.headers.items()},
                    body=raw.read(),
                )
        except _RedirectBlockedError as exc:
            raise error_cls(
                scrub_secrets(f"Blocked HTTP {exc.status} redirect on gpu-mux {path}", secrets),
                code="redirect_blocked",
                http_status=exc.status,
            ) from None
        except urllib.error.HTTPError as exc:
            raw_body = exc.read() if exc.fp is not None else b""
            resp = HttpResponse(
                status=int(exc.code),
                headers={k: v for k, v in exc.headers.items()} if exc.headers else {},
                body=raw_body,
            )
            exc.close()
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as exc:
            raise error_cls(
                scrub_secrets(f"gpu-mux HTTP request failed on {path}: {exc}", secrets),
                code="transport_error",
                http_status=503,
            ) from exc

    if 300 <= resp.status < 400:
        raise error_cls(
            scrub_secrets(f"Blocked HTTP {resp.status} redirect on gpu-mux {path}", secrets),
            code="redirect_blocked",
            http_status=resp.status,
        )

    parsed: Any = {}
    if resp.body:
        try:
            parsed = _loads_strict_json(resp.body)
        except (ValueError, UnicodeDecodeError) as exc:
            if 200 <= resp.status < 300:
                raise error_cls(
                    scrub_secrets(
                        f"gpu-mux returned invalid strict JSON on {path}: {exc}", secrets
                    ),
                    code="invalid_response",
                    http_status=502,
                ) from exc
            text = scrub_secrets(resp.body.decode("utf-8", errors="replace").strip(), secrets)[:300]
            raise error_cls(
                f"gpu-mux {path} failed with HTTP {resp.status}: {text}",
                code="mux_error",
                http_status=resp.status,
            ) from None

    if resp.status < 200 or resp.status >= 300:
        detail = ""
        if isinstance(parsed, Mapping):
            detail = str(
                parsed.get("message") or parsed.get("detail") or parsed.get("error") or ""
            )
        raise error_cls(
            scrub_secrets(
                f"gpu-mux {path} returned HTTP {resp.status}"
                + (f": {detail}" if detail else ""),
                secrets,
            ),
            code="mux_error",
            http_status=resp.status,
            details=parsed if isinstance(parsed, Mapping) else None,
        )

    if not isinstance(parsed, dict):
        raise error_cls(
            f"gpu-mux {path} returned non-object JSON",
            code="invalid_response",
            http_status=502,
        )
    return parsed


# ---------------------------------------------------------------------------
# Pre-publish SHA-256 adapter directory verification & MuxAdapterPublisher
# ---------------------------------------------------------------------------


def _sha256_file_nofollow(path: Path) -> tuple[str, int]:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise AdapterVerificationError(f"Cannot safely open adapter file {path}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise AdapterVerificationError(f"Adapter member is not a regular file: {path}")
        if st.st_nlink > 1:
            raise AdapterVerificationError(f"Hardlinked file rejected in adapter dir: {path}")
        hasher = hashlib.sha256()
        total = 0
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            while True:
                chunk = fh.read(65_536)
                if not chunk:
                    break
                total += len(chunk)
                hasher.update(chunk)
        return hasher.hexdigest(), total
    finally:
        if fd >= 0:
            os.close(fd)


def _extract_manifest_file_expectations(
    manifest: Mapping[str, Any],
) -> dict[str, tuple[str, int | None]]:
    """Parse ``output_files`` or ``files`` from ``remap_manifest.json`` into ``{rel: (sha, bytes?)}``."""
    raw_map = manifest.get("output_files")
    if raw_map is None:
        raw_map = manifest.get("files")
    if not isinstance(raw_map, Mapping) or not raw_map:
        raise AdapterVerificationError(
            "remap_manifest.json must contain a non-empty 'output_files' or 'files' mapping"
        )
    expectations: dict[str, tuple[str, int | None]] = {}
    for raw_rel, entry in raw_map.items():
        try:
            rel = validate_relative_posix_path(str(raw_rel), allow_glob=False)
        except PropagatorError as exc:
            raise AdapterVerificationError(f"Unsafe manifest path {raw_rel!r}: {exc}") from exc
        if rel == "remap_manifest.json":
            raise AdapterVerificationError("remap_manifest.json cannot self-reference itself")
        if isinstance(entry, str):
            sha = entry
            expected_bytes: int | None = None
        elif isinstance(entry, Mapping):
            sha = entry.get("sha256")
            raw_bytes = entry.get("bytes", entry.get("size_bytes"))
            if raw_bytes is None:
                expected_bytes = None
            elif isinstance(raw_bytes, bool) or not isinstance(raw_bytes, int) or raw_bytes < 0:
                raise AdapterVerificationError(
                    f"Manifest entry for {rel!r} has invalid byte size: {raw_bytes!r}"
                )
            else:
                expected_bytes = raw_bytes
        else:
            raise AdapterVerificationError(f"Malformed manifest entry for {rel!r}")
        if not is_sha256_hex(sha):
            raise AdapterVerificationError(
                f"Manifest entry for {rel!r} has invalid sha256 digest: {sha!r}"
            )
        expectations[rel] = (str(sha), expected_bytes)
    return expectations


def verify_adapter_directory(
    adapter_dir: Path | str,
    *,
    expected_hf_dir: Path | str | None = None,
    model_family: str | None = None,
) -> dict[str, Any]:
    """Fail-closed verification of ``remap_manifest.json`` and EVERY file's SHA-256."""
    root = Path(adapter_dir)
    if root.is_symlink() or not root.is_dir():
        raise AdapterVerificationError(f"Adapter path must be a real non-symlink directory: {root}")
    resolved_root = root.resolve()

    # 1. Scan directory tree rejecting symlinks, hardlinks, special files, and traversal.
    discovered_files: dict[str, Path] = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        cur_dir = Path(dirpath)
        for dname in list(dirnames):
            child_dir = cur_dir / dname
            if child_dir.is_symlink():
                raise AdapterVerificationError(
                    f"Symlink directory rejected in adapter directory: {child_dir}"
                )
        for fname in filenames:
            child_file = cur_dir / fname
            if child_file.is_symlink():
                raise AdapterVerificationError(
                    f"Symlink file rejected in adapter directory: {child_file}"
                )
            rel_posix = child_file.relative_to(root).as_posix()
            try:
                validate_relative_posix_path(rel_posix, allow_glob=False)
            except PropagatorError as exc:
                raise AdapterVerificationError(f"Unsafe adapter file path {rel_posix!r}") from exc
            resolved_child = child_file.resolve()
            if not resolved_child.is_relative_to(resolved_root):
                raise AdapterVerificationError(f"Adapter file escapes root directory: {rel_posix}")
            st = os.lstat(child_file)
            if not stat.S_ISREG(st.st_mode):
                raise AdapterVerificationError(f"Non-regular file rejected in adapter: {rel_posix}")
            if st.st_nlink > 1:
                raise AdapterVerificationError(f"Hardlink rejected in adapter: {rel_posix}")
            discovered_files[rel_posix] = child_file

    manifest_path = discovered_files.get("remap_manifest.json")
    if manifest_path is None:
        raise AdapterVerificationError(f"Missing remap_manifest.json in {root}")

    try:
        manifest_bytes = manifest_path.read_bytes()
        manifest = _loads_strict_json(manifest_bytes)
    except (OSError, ValueError, UnicodeDecodeError) as exc:
        raise AdapterVerificationError(f"Malformed remap_manifest.json in {root}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise AdapterVerificationError("remap_manifest.json must contain a JSON object")

    # 2. Verify EVERY file in adapter_dir against remap_manifest.json (zero extra/missing/tampered).
    expected_files = _extract_manifest_file_expectations(manifest)
    actual_non_manifest = {rel for rel in discovered_files if rel != "remap_manifest.json"}
    missing = sorted(set(expected_files) - actual_non_manifest)
    if missing:
        raise AdapterVerificationError(f"Missing manifest-declared adapter file(s): {missing}")
    unexpected = sorted(actual_non_manifest - set(expected_files))
    if unexpected:
        raise AdapterVerificationError(
            f"Unexpected unverified file(s) present in adapter directory: {unexpected}"
        )

    file_digests: dict[str, str] = {}
    total_bytes = 0
    for rel in sorted(expected_files):
        exp_sha, exp_bytes = expected_files[rel]
        actual_sha, actual_size = _sha256_file_nofollow(discovered_files[rel])
        if exp_bytes is not None and actual_size != exp_bytes:
            raise AdapterVerificationError(
                f"Adapter file {rel!r} byte size mismatch: expected {exp_bytes}, got {actual_size}"
            )
        if actual_sha != exp_sha:
            raise AdapterVerificationError(
                f"Adapter file {rel!r} SHA-256 mismatch: expected {exp_sha}, got {actual_sha}"
            )
        file_digests[rel] = actual_sha
        total_bytes += actual_size

    # 3. Also run family/safetensors verification via nlop.model_families when format is recognized.
    vllm_verification: dict[str, Any] | None = None
    fmt = manifest.get("format")
    if isinstance(fmt, str) and fmt in (
        "vllm-inkling2-loop-lora-v1",
        "vllm-native-hf-peft-v1",
        "vllm-glm5-next-lora-v1",
        "vllm-inkling2-lora-v1",
    ):
        try:
            # Lazily import pure-stdlib node patch modules so GLM-5 / Inkling2 verifiers register.
            if fmt == "vllm-glm5-next-lora-v1":
                import importlib

                importlib.import_module("nlop.node_lora.glm5_patches")
            elif fmt == "vllm-inkling2-lora-v1":
                import importlib

                importlib.import_module("nlop.node_lora.inkling2_patches")
            vllm_verification = verify_vllm_adapter_export(
                root,
                family=model_family,
                expected_hf_dir=expected_hf_dir,
            )
        except Exception as exc:
            raise AdapterVerificationError(
                f"vLLM adapter export verification failed: {exc}"
            ) from exc

    return {
        "verified": True,
        "adapter_dir": str(resolved_root),
        "format": fmt,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "file_digests": file_digests,
        "file_count": len(file_digests),
        "total_bytes": total_bytes,
        "vllm_verification": vllm_verification,
    }


class MuxAdapterPublisher:
    """Closed-loop verified LoRA hot-swap publisher calling ``POST /admin/swap_lora``."""

    def __init__(
        self,
        config: MuxAdminConfig,
        *,
        transport: MuxTransport | None = None,
        propagator_client: PropagatorClient | None = None,
    ) -> None:
        self.config = config
        self._transport = transport
        self._propagator_client = propagator_client

    def verify_adapter(
        self,
        adapter_dir: Path | str,
        *,
        expected_hf_dir: Path | str | None = None,
        model_family: str | None = None,
    ) -> dict[str, Any]:
        return verify_adapter_directory(
            adapter_dir,
            expected_hf_dir=expected_hf_dir,
            model_family=model_family,
        )

    def verify_and_publish(
        self,
        adapter_dir: Path | str,
        *,
        adapter_name: str,
        adapter_version: str | None = None,
        expected_hf_dir: Path | str | None = None,
        model_family: str | None = None,
        remote_path: str | None = None,
        upload_classification: str | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Verify ``remap_manifest.json`` + every file SHA-256 BEFORE upload or ``swap_lora``."""
        if not isinstance(adapter_name, str) or not adapter_name.strip():
            raise MuxConfigError("adapter_name must be a non-empty string")

        # 1. Fail-closed verification BEFORE any network I/O!
        verified = self.verify_adapter(
            adapter_dir,
            expected_hf_dir=expected_hf_dir,
            model_family=model_family,
        )

        # 2. Optional blob upload to Propagator content-addressed store.
        blob_digest: str | None = None
        if upload_classification is not None:
            if self._propagator_client is None:
                raise MuxConfigError(
                    "upload_classification requires propagator_client on MuxAdapterPublisher"
                )
            archive_bytes, manifest = pack_directory_tar_gz(adapter_dir)
            upload_res = self._propagator_client.upload_blob(
                archive_bytes,
                classification=upload_classification,
                digest=manifest["digest"],
            )
            blob_digest = str(upload_res["digest"])

        # 3. Call POST /admin/swap_lora with verified hashes.
        payload: dict[str, Any] = {
            "adapter_name": adapter_name.strip(),
            "adapter_path": str(remote_path if remote_path is not None else verified["adapter_dir"]),
            "manifest_sha256": verified["manifest_sha256"],
            "file_digests": verified["file_digests"],
        }
        if adapter_version is not None:
            payload["adapter_version"] = adapter_version
        if blob_digest is not None:
            payload["blob_digest"] = blob_digest
        if extra_metadata:
            payload["metadata"] = dict(extra_metadata)

        swap_resp = _mux_send_json(
            self.config,
            "POST",
            self.config.swap_path,
            payload,
            transport=self._transport,
            error_cls=MuxError,
        )
        return {
            "published": True,
            "adapter_name": adapter_name.strip(),
            "adapter_version": adapter_version,
            "blob_digest": blob_digest,
            "verification": verified,
            "mux_response": swap_resp,
        }


# ---------------------------------------------------------------------------
# Mode-aware GpuYieldGuard (locked gpu-mux yield contract)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GpuYieldState:
    """Verified GPU yield reservation state returned by :class:`GpuYieldGuard`."""

    reservation_id: str
    lease_id: str | None
    epoch: int
    mode: Literal["sleep", "stop"]
    min_free_vram_mib: int
    ttl_s: float
    managed_pids_by_gpu: dict[str, list[dict[str, int]]] = field(default_factory=dict)
    used_vram_mib_by_gpu: dict[str, float] = field(default_factory=dict)
    free_vram_mib_by_gpu: dict[str, float] = field(default_factory=dict)
    idle_floor_mib_by_gpu: dict[str, float] = field(default_factory=dict)


def _normalize_pid_entries(raw_entries: Any, label: str) -> list[dict[str, int]]:
    if raw_entries is None:
        return []
    if not isinstance(raw_entries, Sequence) or isinstance(raw_entries, (str, bytes)):
        raise GpuYieldError(f"{label} must be a list of {{pid, start_ticks}} objects")
    out: list[dict[str, int]] = []
    for entry in raw_entries:
        if not isinstance(entry, Mapping):
            raise GpuYieldError(f"{label} entry must be an object with pid and start_ticks")
        pid = entry.get("pid")
        ticks = entry.get("start_ticks")
        if (
            isinstance(pid, bool)
            or not isinstance(pid, int)
            or pid <= 0
            or isinstance(ticks, bool)
            or not isinstance(ticks, int)
            or ticks < 0
        ):
            raise GpuYieldError(f"Invalid PID descriptor in {label}: {entry!r}")
        out.append({"pid": pid, "start_ticks": ticks})
    return out


def _normalize_vram_map(raw_map: Any, label: str) -> dict[str, float]:
    if raw_map is None:
        return {}
    if not isinstance(raw_map, Mapping):
        raise GpuYieldError(f"{label} must be a mapping of gpu_id -> MiB")
    out: dict[str, float] = {}
    for k, v in raw_map.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise GpuYieldError(f"Invalid VRAM value for {label}[{k!r}]: {v!r}")
        out[str(k)] = float(v)
    return out


class GpuYieldGuard:
    """Context manager acquiring, verifying, renewing, and releasing a ``gpu-mux`` yield.

    Designed for the host ``nlprop-worker`` process (not a ``--network=none`` container):
      - ``mode="sleep"`` (default): allowlists sleeping ``gpu-mux`` processes in
        ``managed_pids_by_gpu`` (which intentionally retain ~1.3-2.8 GiB residual VRAM for
        sub-second wake) and verifies ``free_vram_mib >= min_free_vram_mib``.
      - ``mode="stop"``: requires zero compute PIDs AND ``free_vram_mib >= min_free_vram_mib``.
      - Guarantees ``POST /admin/yield/release`` in ``try/finally`` with bounded retries so
        GPUs are never stranded on normal exit, exception, or entry-verification failure.
    """

    def __init__(
        self,
        config: MuxAdminConfig,
        *,
        min_free_vram_mib: int | None = None,
        min_free_vram_gib: float | None = None,
        required_free_vram_gib: float | None = None,
        mode: Literal["sleep", "stop"] = "sleep",
        ttl_s: float = 300.0,
        lease_id: str | None = None,
        gpu_ids: Sequence[str] | None = None,
        gpu_probe: Callable[[str], Mapping[str, Any]] | None = None,
        wait_vram_timeout_s: float = 15.0,
        poll_interval_s: float = 0.25,
        release_retries: int = 3,
        release_retry_delay_s: float = 0.25,
        transport: MuxTransport | None = None,
    ) -> None:
        if mode not in VALID_YIELD_MODES:
            raise MuxConfigError(
                f"Unsupported yield mode {mode!r}; expected one of {VALID_YIELD_MODES}"
            )
        gib_arg = min_free_vram_gib if min_free_vram_gib is not None else required_free_vram_gib
        if min_free_vram_mib is None and gib_arg is None:
            raise MuxConfigError(
                "Provide min_free_vram_mib (or min_free_vram_gib / required_free_vram_gib)"
            )
        if min_free_vram_mib is not None:
            if (
                isinstance(min_free_vram_mib, bool)
                or not isinstance(min_free_vram_mib, int)
                or min_free_vram_mib <= 0
            ):
                raise MuxConfigError("min_free_vram_mib must be a positive integer")
            resolved_mib = min_free_vram_mib
        else:
            assert gib_arg is not None
            if (
                isinstance(gib_arg, bool)
                or not isinstance(gib_arg, (int, float))
                or not math.isfinite(float(gib_arg))
                or float(gib_arg) <= 0
            ):
                raise MuxConfigError("min_free_vram_gib must be finite and positive")
            resolved_mib = int(math.ceil(float(gib_arg) * 1024.0))

        for name, val in (
            ("ttl_s", ttl_s),
            ("wait_vram_timeout_s", wait_vram_timeout_s),
            ("poll_interval_s", poll_interval_s),
            ("release_retry_delay_s", release_retry_delay_s),
        ):
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
                or float(val) < 0
                or (name in ("ttl_s", "poll_interval_s") and float(val) <= 0)
            ):
                raise MuxConfigError(f"{name} has invalid numeric value: {val!r}")

        if isinstance(release_retries, bool) or not isinstance(release_retries, int) or release_retries < 1:
            raise MuxConfigError("release_retries must be an integer >= 1")

        self.config = config
        self.mode: Literal["sleep", "stop"] = mode
        self.min_free_vram_mib = resolved_mib
        self.ttl_s = float(ttl_s)
        self.lease_id = lease_id
        self.gpu_ids = tuple(str(g) for g in gpu_ids) if gpu_ids is not None else None
        self._gpu_probe = gpu_probe
        self.wait_vram_timeout_s = float(wait_vram_timeout_s)
        self.poll_interval_s = float(poll_interval_s)
        self.release_retries = release_retries
        self.release_retry_delay_s = float(release_retry_delay_s)
        self._transport = transport

        self._state: GpuYieldState | None = None
        self._acquired = False
        self._released = False
        self.release_error: BaseException | None = None

    @property
    def state(self) -> GpuYieldState | None:
        return self._state

    @property
    def released(self) -> bool:
        return self._released

    def _parse_yield_state(self, payload: Mapping[str, Any]) -> GpuYieldState:
        reservation_id = payload.get("reservation_id") or payload.get("lease_id")
        if not isinstance(reservation_id, str) or not reservation_id.strip():
            raise GpuYieldError("gpu-mux yield response missing reservation_id / lease_id")
        epoch = payload.get("epoch")
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise GpuYieldError(f"gpu-mux yield response missing valid integer epoch: {epoch!r}")

        raw_managed = payload.get("managed_pids_by_gpu") or {}
        if not isinstance(raw_managed, Mapping):
            raise GpuYieldError("managed_pids_by_gpu must be a mapping")
        managed_pids: dict[str, list[dict[str, int]]] = {
            str(gid): _normalize_pid_entries(entries, f"managed_pids_by_gpu[{gid!r}]")
            for gid, entries in raw_managed.items()
        }

        used_vram = _normalize_vram_map(
            payload.get("used_vram_mib_by_gpu"), "used_vram_mib_by_gpu"
        )
        free_vram = _normalize_vram_map(
            payload.get("free_vram_mib_by_gpu"), "free_vram_mib_by_gpu"
        )
        idle_floor = _normalize_vram_map(
            payload.get("idle_floor_mib_by_gpu"), "idle_floor_mib_by_gpu"
        )

        resp_lease_id = payload.get("lease_id")
        return GpuYieldState(
            reservation_id=reservation_id.strip(),
            lease_id=str(resp_lease_id) if isinstance(resp_lease_id, str) else self.lease_id,
            epoch=epoch,
            mode=self.mode,
            min_free_vram_mib=self.min_free_vram_mib,
            ttl_s=self.ttl_s,
            managed_pids_by_gpu=managed_pids,
            used_vram_mib_by_gpu=used_vram,
            free_vram_mib_by_gpu=free_vram,
            idle_floor_mib_by_gpu=idle_floor,
        )

    def _verify_vram_and_pids_once(self, state: GpuYieldState) -> list[str]:
        reasons: list[str] = []
        target_gpus = (
            list(self.gpu_ids)
            if self.gpu_ids is not None
            else sorted(set(state.free_vram_mib_by_gpu) | set(state.managed_pids_by_gpu))
        )
        if not target_gpus:
            return ["gpu-mux response reported no GPUs in free_vram_mib_by_gpu"]

        for gid in target_gpus:
            mux_free = state.free_vram_mib_by_gpu.get(gid)
            if mux_free is None:
                reasons.append(f"GPU {gid}: missing free_vram_mib in gpu-mux response")
            elif mux_free < self.min_free_vram_mib:
                reasons.append(
                    f"GPU {gid}: mux-reported free_vram_mib={mux_free:.1f} < "
                    f"required {self.min_free_vram_mib}"
                )

            managed = state.managed_pids_by_gpu.get(gid, [])
            managed_keys = {(e["pid"], e["start_ticks"]) for e in managed}
            if self.mode == "stop" and managed:
                reasons.append(
                    f"GPU {gid}: mode='stop' requires zero compute PIDs, "
                    f"found managed_pids={managed}"
                )

            if self._gpu_probe is not None:
                probe = self._gpu_probe(gid)
                if not isinstance(probe, Mapping):
                    reasons.append(f"GPU {gid}: gpu_probe returned non-mapping")
                    continue
                probe_free = probe.get("free_vram_mib")
                if (
                    isinstance(probe_free, bool)
                    or not isinstance(probe_free, (int, float))
                    or not math.isfinite(float(probe_free))
                ):
                    reasons.append(f"GPU {gid}: gpu_probe missing finite free_vram_mib")
                elif float(probe_free) < self.min_free_vram_mib:
                    reasons.append(
                        f"GPU {gid}: probed free_vram_mib={float(probe_free):.1f} < "
                        f"required {self.min_free_vram_mib}"
                    )
                if "compute_pids" in probe and probe["compute_pids"] is not None:
                    probed_pids = _normalize_pid_entries(
                        probe["compute_pids"], f"gpu_probe({gid!r}).compute_pids"
                    )
                    if self.mode == "stop":
                        if probed_pids:
                            reasons.append(
                                f"GPU {gid}: mode='stop' requires zero compute PIDs, "
                                f"probed={probed_pids}"
                            )
                    else:
                        # mode == "sleep": allowlist managed_pids_by_gpu (exact pid + start_ticks)
                        foreign = [
                            p
                            for p in probed_pids
                            if (p["pid"], p["start_ticks"]) not in managed_keys
                        ]
                        if foreign:
                            reasons.append(
                                f"GPU {gid}: unexpected unmanaged compute PIDs in mode='sleep': "
                                f"{foreign}"
                            )
        return reasons

    def _verify_vram_with_wait(self, initial_state: GpuYieldState) -> GpuYieldState:
        current = initial_state
        deadline = time.monotonic() + self.wait_vram_timeout_s
        while True:
            reasons = self._verify_vram_and_pids_once(current)
            if not reasons:
                return current
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise GpuYieldError(
                    f"GPU yield verification failed for mode={self.mode!r}: " + "; ".join(reasons),
                    code="yield_verification_failed",
                    details={"mode": self.mode, "reasons": reasons},
                )
            time.sleep(min(self.poll_interval_s, remaining))
            status = _mux_send_json(
                self.config,
                "GET",
                self.config.status_path,
                None,
                transport=self._transport,
                error_cls=GpuYieldError,
            )
            # Refresh ONLY VRAM/PID maps from /admin/status; ALWAYS preserve acquire's
            # reservation_id, lease_id, and epoch (even if /admin/status omits or nulls epoch).
            merged = {
                "reservation_id": current.reservation_id,
                "lease_id": current.lease_id,
                "epoch": current.epoch,
                "managed_pids_by_gpu": (
                    status["managed_pids_by_gpu"]
                    if status.get("managed_pids_by_gpu") is not None
                    else current.managed_pids_by_gpu
                ),
                "used_vram_mib_by_gpu": (
                    status["used_vram_mib_by_gpu"]
                    if status.get("used_vram_mib_by_gpu") is not None
                    else current.used_vram_mib_by_gpu
                ),
                "free_vram_mib_by_gpu": (
                    status["free_vram_mib_by_gpu"]
                    if status.get("free_vram_mib_by_gpu") is not None
                    else current.free_vram_mib_by_gpu
                ),
                "idle_floor_mib_by_gpu": (
                    status["idle_floor_mib_by_gpu"]
                    if status.get("idle_floor_mib_by_gpu") is not None
                    else current.idle_floor_mib_by_gpu
                ),
            }
            current = self._parse_yield_state(merged)

    def acquire(self) -> GpuYieldState:
        """Acquire a GPU yield lease and verify VRAM/PID invariants before returning."""
        req: dict[str, Any] = {
            "mode": self.mode,
            "min_free_vram_mib": self.min_free_vram_mib,
            "ttl_s": self.ttl_s,
        }
        if self.lease_id is not None:
            req["lease_id"] = self.lease_id

        resp = _mux_send_json(
            self.config,
            "POST",
            self.config.yield_acquire_path,
            req,
            transport=self._transport,
            error_cls=GpuYieldError,
        )
        state = self._parse_yield_state(resp)
        self._state = state
        self._acquired = True
        self._released = False

        try:
            verified_state = self._verify_vram_with_wait(state)
        except BaseException:
            # Never strand GPU if VRAM/PID verification fails after acquire!
            try:
                self.release()
            except BaseException as rel_exc:  # noqa: BLE001
                self.release_error = rel_exc
            raise

        self._state = verified_state
        return verified_state

    def renew(self, *, ttl_s: float | None = None) -> dict[str, Any]:
        """Extend the active yield dead-man TTL via ``POST /admin/yield/renew``."""
        if not self._acquired or self._state is None or self._released:
            raise GpuYieldError("Cannot renew GPU yield that is not currently active")
        new_ttl = self.ttl_s if ttl_s is None else float(ttl_s)
        if not math.isfinite(new_ttl) or new_ttl <= 0:
            raise MuxConfigError("renew ttl_s must be finite and positive")
        req: dict[str, Any] = {
            "reservation_id": self._state.reservation_id,
            "epoch": self._state.epoch,
            "ttl_s": new_ttl,
        }
        if self._state.lease_id is not None:
            req["lease_id"] = self._state.lease_id
        return _mux_send_json(
            self.config,
            "POST",
            self.config.yield_renew_path,
            req,
            transport=self._transport,
            error_cls=GpuYieldError,
        )

    def release(self) -> dict[str, Any] | None:
        """Release the active GPU yield via ``POST /admin/yield/release`` with bounded retries."""
        if not self._acquired or self._state is None or self._released:
            return None
        req: dict[str, Any] = {
            "reservation_id": self._state.reservation_id,
            "epoch": self._state.epoch,
        }
        if self._state.lease_id is not None:
            req["lease_id"] = self._state.lease_id

        last_exc: BaseException | None = None
        for attempt in range(1, self.release_retries + 1):
            try:
                resp = _mux_send_json(
                    self.config,
                    "POST",
                    self.config.yield_release_path,
                    req,
                    transport=self._transport,
                    error_cls=GpuYieldError,
                )
                self._released = True
                return resp
            except BaseException as exc:  # noqa: BLE001
                last_exc = exc
                if attempt < self.release_retries and self.release_retry_delay_s > 0:
                    time.sleep(self.release_retry_delay_s * attempt)

        assert last_exc is not None
        self.release_error = last_exc
        raise GpuYieldError(
            f"Failed to release gpu-mux yield after {self.release_retries} attempt(s): {last_exc}",
            code="yield_release_failed",
        ) from last_exc

    def __enter__(self) -> GpuYieldState:
        return self.acquire()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if not self._acquired or self._released:
            return
        try:
            self.release()
        except BaseException as rel_exc:  # noqa: BLE001
            self.release_error = rel_exc
            if exc_type is None:
                raise
            # Preserve the caller's original exception while recording release_error.
            return
