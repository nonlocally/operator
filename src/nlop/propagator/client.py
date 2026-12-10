"""Pure-stdlib Propagator /v1/* HTTP client, deterministic tar.gz blobs, and SSE follower."""

from __future__ import annotations

import gzip
import hashlib
import http.client
import io
import json
import math
import os
import re
import stat
import tarfile
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MAX_INPUT_BLOB_BYTES = 268_435_456  # 256 MiB
MAX_BLOB_BYTES = MAX_INPUT_BLOB_BYTES
DEFAULT_MAX_ARTIFACT_BYTES = 8 * 1024 * 1024 * 1024  # 8 GiB
MAX_BLOB_FILES = 4096
MAX_ENV_ENTRIES = 64
MAX_ENV_TOTAL_BYTES = 32_768
MAX_JOB_SPEC_JSON_BYTES = 98_304  # 96 KiB
MAX_JOB_BODY_BYTES = 131_072  # 128 KiB
_CHUNK_SIZE = 65_536

ENV_URL = "NLPROP_URL"
ENV_API_KEY = "NLPROP_API_KEY"
ENV_API_KEY_FILE = "NLPROP_API_KEY_FILE"
ENV_SERVERLESS_ID_TOKEN = "PROP_SERVERLESS_ID_TOKEN"
ENV_SERVERLESS_ID_TOKEN_ALT = "NLPROP_SERVERLESS_ID_TOKEN"

DATA_CLASSIFICATIONS: tuple[str, ...] = (
    "public",
    "mit_low_risk_research",
    "lab_private_nda",
    "restricted",
)
CLASSIFICATION_RANK: dict[str, int] = {
    "public": 0,
    "mit_low_risk_research": 1,
    "lab_private_nda": 2,
    "restricted": 3,
}
LAB_LOCAL_BACKENDS: frozenset[str] = frozenset({"podman-local", "apple-container"})
TERMINAL_JOB_STATES: frozenset[str] = frozenset({"succeeded", "failed", "cancelled", "expired"})

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
_NLPROP_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_-])nlprop_[A-Za-z0-9_-]{8,}")
_BEARER_TOKEN_RE = re.compile(r"(?i)(?<![A-Za-z0-9_-])(Bearer\s+)\S{8,}")
_PROVIDER_TOKEN_RE = re.compile(
    r"(?:"
    r"(?<![A-Za-z0-9_-])hf_[A-Za-z0-9]{30,}"
    r"|(?<![A-Za-z0-9_-])gh[pousr]_[A-Za-z0-9]{36,}"
    r"|(?<![A-Za-z0-9_-])github_pat_[A-Za-z0-9_]{22,}"
    r"|(?<![A-Za-z0-9_-])glpat-[A-Za-z0-9_-]{20,}"
    r"|(?<![A-Za-z0-9_-])sk-(?:proj-|svcacct-|admin-|None-|live-|test-|ant-[A-Za-z0-9_-]*-)[A-Za-z0-9_-]{20,}"
    r"|(?<![A-Za-z0-9_-])sk-[A-Za-z0-9]{32,}"
    r"|(?<![A-Za-z0-9_-])(?:sk|pk)_live_[A-Za-z0-9]{16,}"
    r"|(?<![A-Za-z0-9_-])xox[baprs]-[A-Za-z0-9-]{10,}"
    r"|(?<![A-Za-z0-9_-])xapp-[A-Za-z0-9-]{10,}"
    r"|(?<![A-Za-z0-9_-])(?:AKIA|ASIA)[0-9A-Z]{16}(?![A-Za-z0-9_-])"
    r"|(?<![A-Za-z0-9_-])AIza[0-9A-Za-z_-]{35}"
    r"|(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"
    r"|-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
    r"|-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"
    r")"
)
_SAFE_NON_SECRET_ENV_KEYS: frozenset[str] = frozenset(
    {
        "BOS_TOKEN",
        "EOS_TOKEN",
        "PAD_TOKEN",
        "UNK_TOKEN",
        "SEP_TOKEN",
        "CLS_TOKEN",
        "MASK_TOKEN",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN",
        "GOOGLE_APPLICATION_CREDENTIALS",
    }
)
_SECRET_ENV_KEY_RE = re.compile(
    r"(?i)(?:^|_)(?:TOKEN|SECRET|PASSWORD|PASSWD|PWD|PASS|API_?KEY|"
    r"PRIVATE_KEY|CREDENTIALS?|SIGNING_KEY|ENCRYPTION_KEY|"
    r"SECRET(?:_ACCESS)?_KEY|OPENAI_KEY|MASTER_KEY)$"
)

_RESERVED_ENV_EXACT: frozenset[str] = frozenset(
    {
        "LD_PRELOAD",
        "LD_LIBRARY_PATH",
        "LD_AUDIT",
        "NVIDIA_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "ALL_PROXY",
        "HOME",
        "TMPDIR",
    }
)
_RESERVED_ENV_PREFIXES: tuple[str, ...] = ("PODMAN_", "PROP_", "NLPROP_", "NVIDIA_")

_STATUS_TO_CODE: dict[int, str] = {
    400: "invalid_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    409: "conflict",
    413: "payload_too_large",
    422: "validation_error",
    429: "rate_limited",
    500: "internal_error",
    502: "bad_gateway",
    503: "service_unavailable",
    504: "gateway_timeout",
}


class PropagatorError(RuntimeError):
    """Base error for all Propagator client, policy, auth, and archive failures."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "propagator_error",
        http_status: int | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        self.code = code
        self.http_status = http_status
        self.details = dict(details or {})
        super().__init__(scrub_secrets(message))


class PropagatorAuthError(PropagatorError):
    """Raised on missing/unsafe credentials, key-file permission failure, or auth refusal."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "unauthorized",
        http_status: int | None = 401,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, http_status=http_status, details=details)


class PropagatorPolicyError(PropagatorError):
    """Raised when data classification, trust-zone, redirect, or transfer policy fails closed."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "policy_violation",
        http_status: int | None = 403,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, http_status=http_status, details=details)


class PropagatorApiError(PropagatorError):
    """Raised when the Propagator control plane or blob endpoint returns an error."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "api_error",
        http_status: int | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, http_status=http_status, details=details)


class BlobArchiveError(PropagatorError):
    """Raised when blob preflight, deterministic tar.gz packing, or safe unpacking fails."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "blob_archive_error",
        http_status: int | None = 422,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, http_status=http_status, details=details)


_PG_INT32_MAX = 2_147_483_647
_MIN_SESSION_RPC_TIMEOUT_S = 1.0
_MAX_SESSION_RPC_TIMEOUT_S = 600.0


def _parse_int32_positive(value: Any, field_name: str) -> int:
    """Validate an integer (or decimal string) strictly in ``[1, 2_147_483_647]``."""
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be an integer in [1, {_PG_INT32_MAX}], got bool")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped or not stripped.isascii() or not stripped.isdigit():
            raise ValueError(
                f"{field_name} must be an integer in [1, {_PG_INT32_MAX}], got {value!r}"
            )
        parsed = int(stripped)
    else:
        raise ValueError(
            f"{field_name} must be an integer in [1, {_PG_INT32_MAX}], got {type(value).__name__}"
        )
    if parsed < 1 or parsed > _PG_INT32_MAX:
        raise ValueError(f"{field_name} must be in [1, {_PG_INT32_MAX}], got {parsed}")
    return parsed


def scrub_secrets(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Redact ``nlprop_*``, ``Bearer``, provider API keys, and configured secrets from text."""
    cleaned = str(text)
    for secret in sorted(
        {s for s in extra_secrets if isinstance(s, str) and len(s) >= 6},
        key=len,
        reverse=True,
    ):
        if secret in cleaned:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    cleaned = _NLPROP_TOKEN_RE.sub("[REDACTED]", cleaned)
    cleaned = _PROVIDER_TOKEN_RE.sub("[REDACTED]", cleaned)
    cleaned = _BEARER_TOKEN_RE.sub(r"\1[REDACTED]", cleaned)
    return cleaned


def _reject_nonfinite(constant: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {constant}")


def _loads_strict_json(raw: bytes | str) -> Any:
    text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw
    return json.loads(text, parse_constant=_reject_nonfinite)


def _dumps_strict_json(payload: Any) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _validate_header_value(value: str, label: str) -> str:
    if any(ord(ch) < 0x20 or ord(ch) > 0x7E for ch in value):
        raise PropagatorAuthError(
            f"{label} contains invalid HTTP header characters",
            code="invalid_request",
            http_status=400,
        )
    cleaned = value.strip()
    if not cleaned:
        raise PropagatorAuthError(
            f"{label} must not be empty",
            code="invalid_request",
            http_status=400,
        )
    return cleaned


def _has_disallowed_env_char(text: str) -> bool:
    for ch in text:
        code = ord(ch)
        if code < 0x20 or 0x7F <= code <= 0x9F:
            return True
        if unicodedata.category(ch) in ("Zl", "Zp"):
            return True
    return False


def assert_no_secrets_in_env(
    env: Mapping[str, str],
    *,
    allowed_env_keys: Iterable[str] = (),
) -> None:
    """Reject secret-looking keys or token values in plaintext ``JobSpec.env``."""
    allowlist = {str(k).upper() for k in allowed_env_keys} | _SAFE_NON_SECRET_ENV_KEYS
    for key, val in env.items():
        upper_key = key.upper()
        if upper_key not in allowlist and _SECRET_ENV_KEY_RE.search(key):
            raise PropagatorPolicyError(
                f"Refusing to place secret-looking env key {key!r} in plaintext JobSpec.env"
            )
        if (
            _NLPROP_TOKEN_RE.search(val)
            or _BEARER_TOKEN_RE.search(val)
            or _PROVIDER_TOKEN_RE.search(val)
        ):
            raise PropagatorPolicyError(
                f"Refusing to place secret/token value for env key {key!r} in plaintext JobSpec.env"
            )


def validate_env_mapping(
    env: Mapping[str, str],
    *,
    reject_secrets: bool = True,
    allowed_env_keys: Iterable[str] = (),
) -> dict[str, str]:
    """Validate job environment variables against Propagator's reserved-key and secret rules."""
    if not isinstance(env, Mapping):
        raise PropagatorPolicyError("env must be a mapping of string keys to string values")
    if len(env) > MAX_ENV_ENTRIES:
        raise PropagatorPolicyError(f"env cannot exceed {MAX_ENV_ENTRIES} entries")
    cleaned: dict[str, str] = {}
    total_bytes = 0
    for key, val in env.items():
        if not isinstance(key, str) or not isinstance(val, str):
            raise PropagatorPolicyError("env keys and values must be strings")
        if _has_disallowed_env_char(key) or not _ENV_KEY_RE.fullmatch(key):
            raise PropagatorPolicyError(f"Invalid env key: {key!r}")
        upper = key.upper()
        if upper in _RESERVED_ENV_EXACT or upper.startswith(_RESERVED_ENV_PREFIXES):
            raise PropagatorPolicyError(f"Reserved env key rejected: {key!r}")
        if "\x00" in val or _has_disallowed_env_char(val):
            raise PropagatorPolicyError(f"Disallowed control character in env value for {key!r}")
        total_bytes += len(key.encode("utf-8")) + len(val.encode("utf-8"))
        cleaned[key] = val
    if total_bytes > MAX_ENV_TOTAL_BYTES:
        raise PropagatorPolicyError(f"Total env size exceeds {MAX_ENV_TOTAL_BYTES} bytes")
    if reject_secrets:
        assert_no_secrets_in_env(cleaned, allowed_env_keys=allowed_env_keys)
    return cleaned


def fit_input_blob_manifest_for_job_spec(
    spec: Mapping[str, Any],
    input_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Attach ``input_manifest`` to ``spec``, stripping ``files`` if needed to fit 96 KiB."""
    candidate = dict(spec)
    candidate["input_blob"] = dict(input_manifest)
    if len(_dumps_strict_json(candidate)) <= MAX_JOB_SPEC_JSON_BYTES:
        return candidate
    lean_manifest = {
        "digest": input_manifest["digest"],
        "total_bytes": int(input_manifest.get("total_bytes", 0)),
        "file_count": int(input_manifest.get("file_count", 0)),
        "archive_format": str(input_manifest.get("archive_format", "tar.gz")),
    }
    candidate["input_blob"] = lean_manifest
    encoded_size = len(_dumps_strict_json(candidate))
    if encoded_size > MAX_JOB_SPEC_JSON_BYTES:
        raise PropagatorPolicyError(
            f"Serialized JobSpec ({encoded_size} bytes) exceeds {MAX_JOB_SPEC_JSON_BYTES} bytes "
            "even with lean input_blob manifest"
        )
    return candidate


def ro_cache_mount_path(backend_kind: str, cache_name: str) -> str:
    """Return the container mount path for a Propagator read-only cache on ``backend_kind``.

    - ``podman-local`` mounts ``required_ro_caches`` at ``/models/<cache>``.
    - ``apple-container`` and Slurm backends mount at ``/caches/<cache>``.
    """
    if not isinstance(backend_kind, str) or not backend_kind.strip():
        raise PropagatorPolicyError("backend_kind must be a non-empty string")
    cleaned_cache = validate_relative_posix_path(cache_name, allow_glob=False)
    kind = backend_kind.strip().lower()
    if kind == "podman-local":
        return f"/models/{cleaned_cache}"
    if kind == "apple-container" or kind == "slurm" or kind.startswith("slurm-"):
        return f"/caches/{cleaned_cache}"
    return f"/caches/{cleaned_cache}"


def validate_zone_backend_pairing(trust_zone: str, backend_kind: str) -> None:
    """Validate explicit ``(trust_zone, backend_kind)`` pairing."""
    if not isinstance(trust_zone, str) or not trust_zone.strip():
        raise PropagatorPolicyError("trust_zone must be an explicit non-empty string")
    if not isinstance(backend_kind, str) or not backend_kind.strip():
        raise PropagatorPolicyError("backend_kind must be an explicit non-empty string")
    tz = trust_zone.strip()
    bk = backend_kind.strip()
    if tz == "lab-vetted" and bk not in LAB_LOCAL_BACKENDS:
        raise PropagatorPolicyError(
            f"trust_zone='lab-vetted' requires backend_kind in {sorted(LAB_LOCAL_BACKENDS)}, "
            f"got {bk!r}"
        )
    if tz == "cloud-isolated" and bk != "cloud-run-job":
        raise PropagatorPolicyError(
            f"trust_zone='cloud-isolated' requires backend_kind='cloud-run-job', got {bk!r}"
        )
    if tz == "federated-slurm" and not (bk == "slurm-batch" or bk.startswith("slurm-")):
        raise PropagatorPolicyError(
            f"trust_zone='federated-slurm' requires a Slurm backend_kind (e.g. 'slurm-batch'), "
            f"got {bk!r}"
        )


def validate_relative_posix_path(path: str, *, allow_glob: bool = False) -> str:
    """Validate a safe relative POSIX path with no traversal, absolute prefix, or NUL bytes."""
    if not isinstance(path, str) or not path or "\x00" in path:
        raise PropagatorPolicyError("Path must be a non-empty string without NUL bytes")
    if "\\" in path:
        raise PropagatorPolicyError(f"Path must use POSIX '/' separators: {path!r}")
    if path.startswith("/"):
        raise PropagatorPolicyError(f"Absolute path rejected: {path!r}")
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise PropagatorPolicyError(f"Path traversal or empty segment rejected: {path!r}")
    if not allow_glob and any(ch in path for ch in ("*", "?")):
        raise PropagatorPolicyError(f"Wildcards are not allowed in path: {path!r}")
    return path


def validate_data_classification(
    data_classification: str,
    trust_zone: str,
    backend_kind: str,
    *,
    allow_restricted: bool = False,
) -> None:
    """Fail-closed enforcement of Propagator data-classification and placement boundaries."""
    if data_classification not in DATA_CLASSIFICATIONS:
        raise PropagatorPolicyError(
            f"Unsupported data_classification {data_classification!r}; "
            f"expected one of {DATA_CLASSIFICATIONS}"
        )
    validate_zone_backend_pairing(trust_zone, backend_kind)
    if data_classification == "restricted":
        if not allow_restricted:
            raise PropagatorPolicyError(
                "data_classification='restricted' is refused by default (fail-closed)"
            )
        if trust_zone != "lab-vetted" or backend_kind not in LAB_LOCAL_BACKENDS:
            raise PropagatorPolicyError(
                "data_classification='restricted' requires trust_zone='lab-vetted' "
                f"and backend_kind in {sorted(LAB_LOCAL_BACKENDS)}"
            )
    elif data_classification == "lab_private_nda":
        if trust_zone != "lab-vetted" or backend_kind not in LAB_LOCAL_BACKENDS:
            raise PropagatorPolicyError(
                "data_classification='lab_private_nda' requires trust_zone='lab-vetted' "
                f"and backend_kind in {sorted(LAB_LOCAL_BACKENDS)}; "
                f"got trust_zone={trust_zone!r}, backend_kind={backend_kind!r}"
            )


def _canonical_origin(url: str) -> tuple[str, str]:
    parsed = urllib.parse.urlsplit(url)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https") or not parsed.hostname:
        raise PropagatorPolicyError(f"Invalid HTTP(S) URL: {url!r}")
    host = parsed.hostname.lower()
    if ":" in host:
        host = f"[{host}]"
    port = parsed.port
    default_port = 443 if scheme == "https" else 80
    if port is None or port == default_port:
        netloc = host
    else:
        netloc = f"{host}:{port}"
    return scheme, netloc


def is_same_origin(base_url: str, target_url: str) -> bool:
    """Return True iff ``target_url`` is root-relative or shares scheme/host/port with ``base_url``."""
    tgt = urllib.parse.urlsplit(target_url)
    if not tgt.scheme and not tgt.netloc:
        return target_url.startswith("/") and not target_url.startswith("//")
    try:
        return _canonical_origin(base_url) == _canonical_origin(target_url)
    except PropagatorPolicyError:
        return False


def _assert_same_origin_for_api_auth(base_url: str, target_url: str) -> None:
    if not is_same_origin(base_url, target_url):
        raise PropagatorAuthError(
            f"Refusing to send API credentials to cross-origin URL: {target_url!r}",
            code="forbidden",
            http_status=403,
        )


def _is_allowed_transfer_header(name: str) -> bool:
    lower = name.lower()
    return lower in ("content-length", "content-type") or lower.startswith("x-goog-")


def _filter_transfer_headers(raw_headers: Mapping[str, str] | None) -> dict[str, str]:
    if not raw_headers:
        return {}
    return {
        str(k): str(v)
        for k, v in raw_headers.items()
        if isinstance(k, str) and isinstance(v, str) and _is_allowed_transfer_header(k)
    }


def validate_blob_transfer_target(
    target: Mapping[str, Any],
    *,
    classification: str | None,
    base_url: str,
) -> dict[str, Any]:
    """Validate a Propagator ``BlobTransferTarget`` before performing upload/download."""
    if not isinstance(target, Mapping):
        raise PropagatorApiError("Invalid BlobTransferTarget payload", http_status=502)
    url = target.get("url")
    method = target.get("method")
    mode = target.get("mode")
    digest = target.get("digest")
    requires_api_auth = bool(target.get("requires_api_auth", False))
    if not isinstance(url, str) or not url.strip():
        raise PropagatorApiError("BlobTransferTarget missing valid url", http_status=502)
    if method not in ("PUT", "GET"):
        raise PropagatorApiError(f"Invalid BlobTransferTarget method: {method!r}", http_status=502)
    if mode not in ("gcs-v4", "local-http", "lab-http"):
        raise PropagatorApiError(f"Invalid BlobTransferTarget mode: {mode!r}", http_status=502)
    if not isinstance(digest, str) or not _DIGEST_RE.fullmatch(digest):
        raise PropagatorApiError(f"Invalid BlobTransferTarget digest: {digest!r}", http_status=502)

    if classification in ("lab_private_nda", "restricted") and mode == "gcs-v4":
        raise PropagatorPolicyError(
            f"Refusing GCS blob transfer (mode='gcs-v4') for {classification!r} data"
        )
    if requires_api_auth:
        _assert_same_origin_for_api_auth(base_url, url)

    return {
        "digest": digest,
        "url": url,
        "method": method,
        "mode": mode,
        "requires_api_auth": requires_api_auth,
        "headers": _filter_transfer_headers(
            target.get("headers") if isinstance(target.get("headers"), Mapping) else None
        ),
        "expires_at": target.get("expires_at"),
    }


# ---------------------------------------------------------------------------
# Credential key-file reader & PropagatorConfig
# ---------------------------------------------------------------------------


def default_api_key_file(environ: Mapping[str, str] | None = None) -> Path:
    """Return the default Propagator key-file path under XDG config or ``~/.config``."""
    env = os.environ if environ is None else environ
    override = env.get(ENV_API_KEY_FILE)
    if override and override.strip():
        return Path(override.strip()).expanduser()
    xdg_config = env.get("XDG_CONFIG_HOME")
    base = (
        Path(xdg_config).expanduser()
        if xdg_config and xdg_config.strip()
        else Path.home() / ".config"
    )
    return base / "nonlocally" / "propagator-key"


def read_api_key_file(path: Path | str) -> str:
    """Read an API key from a regular ``0600`` file without following symlinks."""
    key_path = Path(path).expanduser()
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(key_path, flags)
    except OSError as exc:
        raise PropagatorAuthError(
            f"Unable to open Propagator API key file {key_path}: {exc}",
            code="unauthorized",
            http_status=401,
        ) from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise PropagatorAuthError(
                f"Propagator API key file must be a regular file: {key_path}",
                code="forbidden",
                http_status=403,
            )
        if (st.st_mode & 0o077) != 0:
            perm = stat.S_IMODE(st.st_mode)
            raise PropagatorAuthError(
                f"Refusing API key file {key_path} with overly permissive mode {perm:04o}; "
                "expected 0600 (no group/other access)",
                code="forbidden",
                http_status=403,
            )
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            raw = fh.read(4096)
    finally:
        if fd >= 0:
            os.close(fd)

    try:
        text = raw.decode("utf-8").strip()
    except UnicodeDecodeError as exc:
        raise PropagatorAuthError(
            f"Propagator API key file {key_path} is not valid UTF-8",
            code="unauthorized",
            http_status=401,
        ) from exc
    if not text:
        raise PropagatorAuthError(
            f"Propagator API key file {key_path} is empty",
            code="unauthorized",
            http_status=401,
        )
    if "\n" in text or "\r" in text:
        raise PropagatorAuthError(
            f"Propagator API key file {key_path} must contain a single-line key",
            code="unauthorized",
            http_status=401,
        )
    return _validate_header_value(text, "Propagator API key")


@dataclass(frozen=True)
class PropagatorConfig:
    """Validated connection and credential configuration for :class:`PropagatorClient`."""

    base_url: str
    api_key: str | None = None
    serverless_id_token: str | None = None
    timeout_s: float = 30.0
    sse_timeout_s: float = 300.0
    max_sse_reconnects: int = 100
    sse_reconnect_delay_s: float = 0.25
    max_artifact_bytes: int = DEFAULT_MAX_ARTIFACT_BYTES
    allowed_env_keys: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if not isinstance(self.base_url, str) or not self.base_url.strip():
            raise PropagatorPolicyError("Propagator base_url must not be empty")
        cleaned_url = self.base_url.strip().rstrip("/")
        if any(ch.isspace() or ord(ch) < 0x20 for ch in cleaned_url):
            raise PropagatorPolicyError("Propagator base_url contains invalid whitespace/control")
        _canonical_origin(cleaned_url)
        object.__setattr__(self, "base_url", cleaned_url)

        if self.api_key is not None:
            cleaned_key = _validate_header_value(self.api_key, "api_key")
            object.__setattr__(self, "api_key", cleaned_key)
        if self.serverless_id_token is not None:
            cleaned_tok = _validate_header_value(self.serverless_id_token, "serverless_id_token")
            object.__setattr__(self, "serverless_id_token", cleaned_tok)

        for name in ("timeout_s", "sse_timeout_s"):
            val = getattr(self, name)
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
                or float(val) <= 0
            ):
                raise PropagatorPolicyError(f"{name} must be finite and positive")
            object.__setattr__(self, name, float(val))

        if (
            isinstance(self.sse_reconnect_delay_s, bool)
            or not isinstance(self.sse_reconnect_delay_s, (int, float))
            or not math.isfinite(float(self.sse_reconnect_delay_s))
            or float(self.sse_reconnect_delay_s) < 0
        ):
            raise PropagatorPolicyError("sse_reconnect_delay_s must be finite and >= 0")
        object.__setattr__(self, "sse_reconnect_delay_s", float(self.sse_reconnect_delay_s))

        if (
            isinstance(self.max_sse_reconnects, bool)
            or not isinstance(self.max_sse_reconnects, int)
            or self.max_sse_reconnects < 0
        ):
            raise PropagatorPolicyError("max_sse_reconnects must be a non-negative integer")
        if (
            isinstance(self.max_artifact_bytes, bool)
            or not isinstance(self.max_artifact_bytes, int)
            or self.max_artifact_bytes <= 0
        ):
            raise PropagatorPolicyError("max_artifact_bytes must be a positive integer")
        if isinstance(self.allowed_env_keys, (str, bytes)):
            raise PropagatorPolicyError("allowed_env_keys must be an iterable of env key names")
        object.__setattr__(
            self, "allowed_env_keys", frozenset(str(k) for k in self.allowed_env_keys)
        )

    def __repr__(self) -> str:
        masked_key = "***" if self.api_key else None
        masked_tok = "***" if self.serverless_id_token else None
        return (
            f"PropagatorConfig(base_url={self.base_url!r}, "
            f"api_key={masked_key!r}, serverless_id_token={masked_tok!r})"
        )

    @classmethod
    def from_env_and_files(
        cls,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        api_key_file: Path | str | None = None,
        serverless_id_token: str | None = None,
        require_auth: bool = True,
        environ: Mapping[str, str] | None = None,
        timeout_s: float = 30.0,
        sse_timeout_s: float = 300.0,
        max_sse_reconnects: int = 100,
        sse_reconnect_delay_s: float = 0.25,
        max_artifact_bytes: int = DEFAULT_MAX_ARTIFACT_BYTES,
        allowed_env_keys: Iterable[str] = (),
    ) -> PropagatorConfig:
        """Resolve Propagator URL and credentials from env vars and ``0600`` key file."""
        env = os.environ if environ is None else environ
        resolved_url = (
            base_url.strip()
            if isinstance(base_url, str) and base_url.strip()
            else env.get(ENV_URL, "").strip()
        )
        if not resolved_url:
            raise PropagatorPolicyError(
                f"Missing Propagator URL: pass base_url or set {ENV_URL}."
            )

        resolved_key: str | None = None
        if api_key is not None and api_key.strip():
            resolved_key = api_key.strip()
        elif env.get(ENV_API_KEY, "").strip():
            resolved_key = env[ENV_API_KEY].strip()
        else:
            candidate_path = (
                Path(api_key_file).expanduser()
                if api_key_file is not None
                else default_api_key_file(env)
            )
            if api_key_file is not None or candidate_path.exists() or candidate_path.is_symlink():
                resolved_key = read_api_key_file(candidate_path)

        if require_auth and not resolved_key:
            raise PropagatorAuthError(
                f"Missing Propagator API key: set {ENV_API_KEY} or create a 0600 key file at "
                f"{default_api_key_file(env)}."
            )

        raw_id_tok = (
            serverless_id_token
            if serverless_id_token is not None
            else (env.get(ENV_SERVERLESS_ID_TOKEN) or env.get(ENV_SERVERLESS_ID_TOKEN_ALT))
        )
        resolved_id_tok = raw_id_tok.strip() if isinstance(raw_id_tok, str) and raw_id_tok.strip() else None

        return cls(
            base_url=resolved_url,
            api_key=resolved_key,
            serverless_id_token=resolved_id_tok,
            timeout_s=timeout_s,
            sse_timeout_s=sse_timeout_s,
            max_sse_reconnects=max_sse_reconnects,
            sse_reconnect_delay_s=sse_reconnect_delay_s,
            max_artifact_bytes=max_artifact_bytes,
            allowed_env_keys=frozenset(allowed_env_keys),
        )


# ---------------------------------------------------------------------------
# Safe deterministic tar.gz blob packing & unpacking
# ---------------------------------------------------------------------------


def _norm_path_key(rel_path: str) -> str:
    return unicodedata.normalize("NFC", rel_path).casefold()


def _validate_archive_relpath(raw_name: str, *, allow_root_dot: bool = False) -> str | None:
    if "\x00" in raw_name or "\\" in raw_name:
        raise BlobArchiveError(f"Unsafe archive member path: {raw_name!r}")
    if raw_name.startswith("/"):
        raise BlobArchiveError(f"Absolute archive member path rejected: {raw_name!r}")

    cleaned = raw_name
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    cleaned = cleaned.rstrip("/")

    if cleaned in ("", "."):
        if allow_root_dot:
            return None
        raise BlobArchiveError(f"Invalid archive member path: {raw_name!r}")

    parts = cleaned.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise BlobArchiveError(f"Path traversal rejected in archive member: {raw_name!r}")
    return cleaned


def _check_no_symlink_parents(dest_root: Path, rel_path: str) -> None:
    cur = dest_root
    for part in rel_path.split("/")[:-1]:
        cur = cur / part
        if cur.exists() and cur.is_symlink():
            raise BlobArchiveError(f"Cannot traverse through symlink parent: {cur}")


def _read_bounded_regular_file(
    name: str,
    max_remaining: int,
    *,
    dir_fd: int | None = None,
    max_total_bytes: int = MAX_BLOB_BYTES,
) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(name, flags, dir_fd=dir_fd)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise BlobArchiveError(f"Non-regular file rejected: {name}")
        if st.st_nlink > 1:
            raise BlobArchiveError(f"Hardlinks are not allowed in input directory: {name}")
        if st.st_size > max_remaining:
            raise BlobArchiveError(
                f"Input exceeds max uncompressed size ({max_total_bytes} bytes)"
            )
        chunks: list[bytes] = []
        total = 0
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            while True:
                chunk = fh.read(_CHUNK_SIZE)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_remaining:
                    raise BlobArchiveError(
                        f"Input exceeds max uncompressed size ({max_total_bytes} bytes)"
                    )
                chunks.append(chunk)
        return b"".join(chunks)
    finally:
        if fd >= 0:
            os.close(fd)


class _BoundedStream:
    """Stream wrapper enforcing an upper bound on decompressed bytes read."""

    def __init__(self, inner: io.BufferedIOBase | gzip.GzipFile, max_bytes: int) -> None:
        self._inner = inner
        self._max_bytes = max_bytes
        self._read_bytes = 0

    def read(self, size: int = -1) -> bytes:
        data = self._inner.read(size)
        self._read_bytes += len(data)
        if self._read_bytes > self._max_bytes:
            raise BlobArchiveError(
                f"Archive decompressed stream exceeds safe limit ({self._max_bytes} bytes)"
            )
        return data


def pack_directory_tar_gz(
    source_dir: Path | str,
    *,
    max_bytes: int = MAX_BLOB_BYTES,
    max_files: int = MAX_BLOB_FILES,
) -> tuple[bytes, dict[str, Any]]:
    """Deterministically pack ``source_dir`` into a tar.gz blob with strict security guards."""
    src = Path(source_dir)
    if src.is_symlink():
        raise BlobArchiveError(f"Input directory itself must not be a symlink: {src}")
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        root_fd = os.open(src, dir_flags)
    except OSError as exc:
        raise BlobArchiveError(f"Input path is not a readable directory: {src}") from exc

    file_entries: list[dict[str, Any]] = []
    entry_count = 0
    total_uncompressed = 0
    seen_norm: dict[str, tuple[str, bool]] = {}
    seen_inodes: set[tuple[int, int]] = set()
    buf = io.BytesIO()

    try:
        with (
            gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz,
            tarfile.open(fileobj=gz, mode="w", dereference=False) as tf,
        ):

            def _walk(cur_dir_fd: int, rel_prefix: str) -> None:
                nonlocal entry_count, total_uncompressed
                with os.scandir(cur_dir_fd) as it:
                    children = sorted(it, key=lambda d: d.name)
                for entry in children:
                    if "\x00" in entry.name or "/" in entry.name or "\\" in entry.name:
                        raise BlobArchiveError(f"Unsafe filename in input: {entry.name!r}")
                    rel_posix = f"{rel_prefix}/{entry.name}" if rel_prefix else entry.name
                    st = os.stat(entry.name, dir_fd=cur_dir_fd, follow_symlinks=False)
                    mode = st.st_mode
                    if stat.S_ISLNK(mode):
                        raise BlobArchiveError(
                            f"Symlinks are not allowed in input directory: {rel_posix}"
                        )
                    norm = _norm_path_key(rel_posix)
                    if norm in seen_norm:
                        raise BlobArchiveError(
                            f"Casefold/NFC-duplicate path in input directory: {rel_posix!r}"
                        )

                    if stat.S_ISDIR(mode):
                        entry_count += 1
                        if entry_count > max_files:
                            raise BlobArchiveError(f"Input exceeds max entry count ({max_files})")
                        seen_norm[norm] = (rel_posix, True)
                        sub_fd = os.open(entry.name, dir_flags, dir_fd=cur_dir_fd)
                        try:
                            _walk(sub_fd, rel_posix)
                        finally:
                            os.close(sub_fd)
                    elif stat.S_ISREG(mode):
                        inode_key = (st.st_dev, st.st_ino)
                        if st.st_nlink > 1 or inode_key in seen_inodes:
                            raise BlobArchiveError(
                                f"Hardlinks are not allowed in input directory: {rel_posix}"
                            )
                        seen_inodes.add(inode_key)
                        entry_count += 1
                        if entry_count > max_files:
                            raise BlobArchiveError(f"Input exceeds max file count ({max_files})")
                        if st.st_size > max_bytes - total_uncompressed:
                            raise BlobArchiveError(
                                f"Input exceeds max uncompressed size ({max_bytes} bytes)"
                            )
                        seen_norm[norm] = (rel_posix, False)
                        data = _read_bounded_regular_file(
                            entry.name,
                            max_bytes - total_uncompressed,
                            dir_fd=cur_dir_fd,
                            max_total_bytes=max_bytes,
                        )
                        total_uncompressed += len(data)
                        file_sha = hashlib.sha256(data).hexdigest()
                        info = tarfile.TarInfo(name=rel_posix)
                        info.mtime = 0
                        info.uid = 0
                        info.gid = 0
                        info.uname = ""
                        info.gname = ""
                        info.type = tarfile.REGTYPE
                        info.size = len(data)
                        info.mode = 0o755 if (mode & 0o111) else 0o644
                        tf.addfile(info, io.BytesIO(data))
                        file_entries.append(
                            {
                                "path": rel_posix,
                                "size_bytes": len(data),
                                "sha256": file_sha,
                            }
                        )
                    else:
                        raise BlobArchiveError(f"Unsupported special file in input: {rel_posix}")

            _walk(root_fd, "")
    finally:
        os.close(root_fd)

    archive_bytes = buf.getvalue()
    if len(archive_bytes) > max_bytes:
        raise BlobArchiveError(
            f"Compressed input archive ({len(archive_bytes)} bytes) exceeds {max_bytes} bytes"
        )
    digest = f"sha256:{hashlib.sha256(archive_bytes).hexdigest()}"
    manifest: dict[str, Any] = {
        "digest": digest,
        "total_bytes": total_uncompressed,
        "file_count": len(file_entries),
        "archive_format": "tar.gz",
        "files": file_entries,
    }
    return archive_bytes, manifest


def pack_bytes_mapping_tar_gz(
    files: Mapping[str, bytes],
    *,
    executable_paths: Iterable[str] = (),
    max_bytes: int = MAX_BLOB_BYTES,
    max_files: int = MAX_BLOB_FILES,
) -> tuple[bytes, dict[str, Any]]:
    """Deterministically pack an in-memory ``{rel_posix_path: bytes}`` mapping into tar.gz."""
    if len(files) > max_files:
        raise BlobArchiveError(f"Input exceeds max file count ({max_files})")
    exec_set = set(executable_paths)
    seen_norm: set[str] = set()
    dir_prefixes: set[str] = set()
    normalized_items: list[tuple[str, bytes]] = []
    total_uncompressed = 0

    for raw_path in sorted(files):
        rel = _validate_archive_relpath(raw_path, allow_root_dot=False)
        assert rel is not None
        norm = _norm_path_key(rel)
        if norm in seen_norm:
            raise BlobArchiveError(f"Casefold/NFC-duplicate path in archive mapping: {rel!r}")
        seen_norm.add(norm)
        parts = norm.split("/")
        for idx in range(1, len(parts)):
            dir_prefixes.add("/".join(parts[:idx]))
        raw_val = files[raw_path]
        if not isinstance(raw_val, (bytes, bytearray)):
            raise BlobArchiveError(f"Archive member {rel!r} content must be bytes")
        data = bytes(raw_val)
        total_uncompressed += len(data)
        if total_uncompressed > max_bytes:
            raise BlobArchiveError(f"Input exceeds max uncompressed size ({max_bytes} bytes)")
        normalized_items.append((rel, data))

    for rel, _ in normalized_items:
        if _norm_path_key(rel) in dir_prefixes:
            raise BlobArchiveError(f"File path collides with directory prefix: {rel!r}")

    file_entries: list[dict[str, Any]] = []
    buf = io.BytesIO()
    with (
        gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w", dereference=False) as tf,
    ):
        for rel, data in normalized_items:
            info = tarfile.TarInfo(name=rel)
            info.mtime = 0
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            info.type = tarfile.REGTYPE
            info.size = len(data)
            info.mode = 0o755 if rel in exec_set else 0o644
            tf.addfile(info, io.BytesIO(data))
            file_entries.append(
                {
                    "path": rel,
                    "size_bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            )

    archive_bytes = buf.getvalue()
    if len(archive_bytes) > max_bytes:
        raise BlobArchiveError(
            f"Compressed archive ({len(archive_bytes)} bytes) exceeds {max_bytes} bytes"
        )
    digest = f"sha256:{hashlib.sha256(archive_bytes).hexdigest()}"
    manifest: dict[str, Any] = {
        "digest": digest,
        "total_bytes": total_uncompressed,
        "file_count": len(file_entries),
        "archive_format": "tar.gz",
        "files": file_entries,
    }
    return archive_bytes, manifest


def unpack_tar_gz_safe(
    archive_bytes: bytes,
    dest_dir: Path | str,
    *,
    expected_digest: str | None = None,
    allow_overwrite: bool = False,
    max_bytes: int = MAX_BLOB_BYTES,
    max_files: int = MAX_BLOB_FILES,
) -> list[str]:
    """Verify digest and unpack a tar.gz archive safely with traversal/symlink/bomb guards."""
    if len(archive_bytes) > max_bytes:
        raise BlobArchiveError(f"Archive exceeds maximum allowed size ({max_bytes} bytes)")

    if expected_digest is not None:
        actual_digest = f"sha256:{hashlib.sha256(archive_bytes).hexdigest()}"
        if actual_digest != expected_digest:
            raise BlobArchiveError(
                f"Blob digest mismatch: expected {expected_digest}, got {actual_digest}"
            )

    dst = Path(dest_dir)
    if dst.is_symlink():
        raise BlobArchiveError(f"Destination path must not be a symlink: {dst}")
    if dst.exists():
        if not dst.is_dir():
            raise BlobArchiveError(f"Destination path is not a directory: {dst}")
        if not allow_overwrite and any(dst.iterdir()):
            raise BlobArchiveError(
                f"Destination directory {dst} is not empty; pass allow_overwrite=True to overwrite"
            )

    dst.mkdir(parents=True, exist_ok=True)
    dest_root = dst.resolve()
    extracted_paths: list[str] = []
    seen_dirs: set[str] = set()
    seen_norm_entries: dict[str, tuple[str, bool]] = {}
    root_dot_count = 0
    entry_count = 0
    total_uncompressed = 0
    max_stream_bytes = max_bytes + (max_files + 64) * 1024

    try:
        with gzip.GzipFile(fileobj=io.BytesIO(archive_bytes), mode="rb") as gz:
            bounded = _BoundedStream(gz, max_stream_bytes)
            with tarfile.open(fileobj=bounded, mode="r|") as tf:  # type: ignore[call-overload]
                for member in tf:
                    if member.issym() or member.islnk():
                        raise BlobArchiveError(
                            f"Symlinks and hardlinks are not allowed in archive: {member.name!r}"
                        )
                    if member.ischr() or member.isblk() or member.isfifo() or member.isdev():
                        raise BlobArchiveError(f"Special file rejected in archive: {member.name!r}")

                    rel_path = _validate_archive_relpath(member.name, allow_root_dot=member.isdir())
                    if rel_path is None:
                        root_dot_count += 1
                        entry_count += 1
                        if root_dot_count > 16 or entry_count > max_files:
                            raise BlobArchiveError(
                                "Archive contains too many root directory entries"
                            )
                        continue

                    parts = rel_path.split("/")
                    for i in range(1, len(parts)):
                        parent_rel = "/".join(parts[:i])
                        parent_norm = _norm_path_key(parent_rel)
                        prev_parent = seen_norm_entries.get(parent_norm)
                        if prev_parent is not None:
                            prev_exact, prev_is_dir = prev_parent
                            if not prev_is_dir or prev_exact != parent_rel:
                                raise BlobArchiveError(
                                    f"Casefold/NFC-duplicate or prefix collision on directory: "
                                    f"{parent_rel!r}"
                                )
                        else:
                            seen_norm_entries[parent_norm] = (parent_rel, True)

                    norm = _norm_path_key(rel_path)
                    prev = seen_norm_entries.get(norm)
                    if prev is not None:
                        prev_exact, prev_is_dir = prev
                        if not (member.isdir() and prev_is_dir and prev_exact == rel_path):
                            raise BlobArchiveError(
                                f"Casefold/NFC-duplicate or prefix collision in archive: "
                                f"{rel_path!r}"
                            )
                    else:
                        seen_norm_entries[norm] = (rel_path, member.isdir())

                    _check_no_symlink_parents(dest_root, rel_path)
                    target = dest_root / rel_path
                    resolved_target = target.resolve(strict=False)
                    if (
                        not resolved_target.is_relative_to(dest_root)
                        or resolved_target == dest_root
                    ):
                        raise BlobArchiveError(
                            f"Archive member escapes output directory: {rel_path}"
                        )

                    if member.isdir():
                        if rel_path not in seen_dirs:
                            entry_count += 1
                            if entry_count > max_files:
                                raise BlobArchiveError(
                                    f"Archive exceeds max entry count ({max_files})"
                                )
                            target.mkdir(parents=True, exist_ok=True)
                            seen_dirs.add(rel_path)
                        continue

                    if not member.isreg():
                        raise BlobArchiveError(f"Unsupported archive entry type: {rel_path}")

                    entry_count += 1
                    if entry_count > max_files:
                        raise BlobArchiveError(f"Archive exceeds max file count ({max_files})")
                    if member.size < 0 or total_uncompressed + member.size > max_bytes:
                        raise BlobArchiveError(
                            f"Archive uncompressed size exceeds {max_bytes} bytes"
                        )

                    src_f = tf.extractfile(member)
                    if src_f is None:
                        raise BlobArchiveError(f"Could not read regular file member: {rel_path}")

                    target.parent.mkdir(parents=True, exist_ok=True)
                    if allow_overwrite:
                        if target.exists() or target.is_symlink():
                            target.unlink()
                        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
                    else:
                        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)

                    fd = os.open(target, flags, 0o600)
                    try:
                        out_f = os.fdopen(fd, "wb")
                    except BaseException:
                        os.close(fd)
                        raise

                    written = 0
                    with src_f, out_f:
                        while True:
                            chunk = src_f.read(_CHUNK_SIZE)
                            if not chunk:
                                break
                            written += len(chunk)
                            total_uncompressed += len(chunk)
                            if total_uncompressed > max_bytes:
                                raise BlobArchiveError(
                                    f"Archive uncompressed stream exceeds {max_bytes} bytes"
                                )
                            out_f.write(chunk)
                        out_f.flush()
                        os.fchmod(out_f.fileno(), 0o755 if (member.mode & 0o111) else 0o644)

                    if written != member.size:
                        raise BlobArchiveError(f"Truncated archive member: {rel_path}")
                    extracted_paths.append(rel_path)
    except (tarfile.TarError, gzip.BadGzipFile, EOFError, OSError) as exc:
        if isinstance(exc, BlobArchiveError):
            raise
        raise BlobArchiveError(f"Invalid tar.gz archive: {exc}") from exc

    return extracted_paths


def extract_tar_gz_to_dict(
    archive_bytes: bytes,
    *,
    expected_digest: str | None = None,
    max_bytes: int = MAX_BLOB_BYTES,
    max_files: int = MAX_BLOB_FILES,
) -> dict[str, bytes]:
    """Safely verify and extract a tar.gz archive into memory without writing to disk."""
    if len(archive_bytes) > max_bytes:
        raise BlobArchiveError(f"Archive exceeds maximum allowed size ({max_bytes} bytes)")
    if expected_digest is not None:
        actual_digest = f"sha256:{hashlib.sha256(archive_bytes).hexdigest()}"
        if actual_digest != expected_digest:
            raise BlobArchiveError(
                f"Blob digest mismatch: expected {expected_digest}, got {actual_digest}"
            )

    out: dict[str, bytes] = {}
    seen_norm: dict[str, tuple[str, bool]] = {}
    entry_count = 0
    total_uncompressed = 0
    max_stream_bytes = max_bytes + (max_files + 64) * 1024

    try:
        with gzip.GzipFile(fileobj=io.BytesIO(archive_bytes), mode="rb") as gz:
            bounded = _BoundedStream(gz, max_stream_bytes)
            with tarfile.open(fileobj=bounded, mode="r|") as tf:  # type: ignore[call-overload]
                for member in tf:
                    if member.issym() or member.islnk():
                        raise BlobArchiveError(
                            f"Symlinks and hardlinks are not allowed in archive: {member.name!r}"
                        )
                    if member.ischr() or member.isblk() or member.isfifo() or member.isdev():
                        raise BlobArchiveError(f"Special file rejected in archive: {member.name!r}")

                    rel_path = _validate_archive_relpath(member.name, allow_root_dot=member.isdir())
                    if rel_path is None:
                        continue

                    norm = _norm_path_key(rel_path)
                    prev = seen_norm.get(norm)
                    if prev is not None:
                        prev_exact, prev_is_dir = prev
                        if not (member.isdir() and prev_is_dir and prev_exact == rel_path):
                            raise BlobArchiveError(
                                f"Duplicate or colliding archive entry: {rel_path!r}"
                            )
                    else:
                        seen_norm[norm] = (rel_path, member.isdir())

                    if member.isdir():
                        continue
                    if not member.isreg():
                        raise BlobArchiveError(f"Unsupported archive entry type: {rel_path}")

                    entry_count += 1
                    if entry_count > max_files:
                        raise BlobArchiveError(f"Archive exceeds max file count ({max_files})")
                    if member.size < 0 or total_uncompressed + member.size > max_bytes:
                        raise BlobArchiveError(
                            f"Archive uncompressed size exceeds {max_bytes} bytes"
                        )
                    src_f = tf.extractfile(member)
                    if src_f is None:
                        raise BlobArchiveError(f"Could not read regular file member: {rel_path}")
                    chunks: list[bytes] = []
                    written = 0
                    with src_f:
                        while True:
                            chunk = src_f.read(_CHUNK_SIZE)
                            if not chunk:
                                break
                            written += len(chunk)
                            total_uncompressed += len(chunk)
                            if total_uncompressed > max_bytes:
                                raise BlobArchiveError(
                                    f"Archive uncompressed stream exceeds {max_bytes} bytes"
                                )
                            chunks.append(chunk)
                    if written != member.size:
                        raise BlobArchiveError(f"Truncated archive member: {rel_path}")
                    out[rel_path] = b"".join(chunks)
    except (tarfile.TarError, gzip.BadGzipFile, EOFError, OSError) as exc:
        if isinstance(exc, BlobArchiveError):
            raise
        raise BlobArchiveError(f"Invalid tar.gz archive: {exc}") from exc

    return out


# ---------------------------------------------------------------------------
# Pure-stdlib HTTP transport (no redirects, injectable for tests)
# ---------------------------------------------------------------------------


@dataclass
class HttpResponse:
    """Minimal HTTP response returned by stdlib or mocked transports."""

    status: int
    headers: dict[str, str] = field(default_factory=dict)
    body: bytes = b""
    lines: Iterable[str] | None = None
    _close_cb: Callable[[], None] | None = None

    def header(self, name: str, default: str | None = None) -> str | None:
        target = name.lower()
        for k, v in self.headers.items():
            if k.lower() == target:
                return v
        return default

    def iter_lines(self) -> Iterator[str]:
        if self.lines is not None:
            try:
                for line in self.lines:
                    yield line
            finally:
                self.close()
            return
        for raw_line in self.body.decode("utf-8", errors="replace").splitlines():
            yield raw_line

    def close(self) -> None:
        cb = self._close_cb
        self._close_cb = None
        if cb is not None:
            cb()


HttpTransport = Callable[
    [str, str, dict[str, str], bytes | None, float, bool],
    HttpResponse | tuple[int, dict[str, str], bytes] | tuple[int, bytes],
]


class _RedirectBlockedError(Exception):
    def __init__(self, status: int, location: str) -> None:
        self.status = status
        self.location = location
        super().__init__(f"HTTP redirect {status} blocked")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: Any, headers: Any, newurl: str) -> Any:
        raise _RedirectBlockedError(int(code), str(newurl))


def _stdlib_http_transport(
    method: str,
    url: str,
    headers: dict[str, str],
    body: bytes | None,
    timeout_s: float,
    stream: bool,
) -> HttpResponse:
    opener = urllib.request.build_opener(_NoRedirectHandler())
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        resp = opener.open(req, timeout=timeout_s)
    except _RedirectBlockedError as exc:
        raise PropagatorPolicyError(
            f"HTTP {exc.status} redirect blocked for security (target={exc.location!r})",
            code="redirect_blocked",
            http_status=exc.status,
        ) from None
    except urllib.error.HTTPError as exc:
        status = int(exc.code)
        resp_headers = {k: v for k, v in exc.headers.items()} if exc.headers else {}
        raw = exc.read() if exc.fp is not None else b""
        exc.close()
        return HttpResponse(status=status, headers=resp_headers, body=raw)
    except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as exc:
        raise PropagatorApiError(
            f"Propagator transport error: {exc}",
            code="transport_error",
            http_status=503,
        ) from exc

    status = int(resp.status)
    resp_headers = {k: v for k, v in resp.headers.items()}
    if stream:

        def _line_iter() -> Iterator[str]:
            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                yield raw_line.decode("utf-8", errors="replace").rstrip("\n")

        return HttpResponse(
            status=status,
            headers=resp_headers,
            body=b"",
            lines=_line_iter(),
            _close_cb=resp.close,
        )

    try:
        raw = resp.read()
    finally:
        resp.close()
    return HttpResponse(status=status, headers=resp_headers, body=raw)


def _stdlib_stream_file_upload(
    method: str,
    url: str,
    headers: Mapping[str, str],
    fd: int,
    file_size: int,
    timeout_s: float,
    chunk_size: int = _CHUNK_SIZE,
) -> HttpResponse:
    """Stream an open file descriptor over HTTP(S) without buffering the file in RAM."""
    parsed = urllib.parse.urlsplit(url)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https") or not parsed.hostname:
        raise PropagatorPolicyError(f"Invalid upload URL: {url!r}")
    host = parsed.hostname
    port = parsed.port or (443 if scheme == "https" else 80)
    target_path = parsed.path or "/"
    if parsed.query:
        target_path = f"{target_path}?{parsed.query}"

    conn_cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=timeout_s)
    try:
        conn.putrequest(method, target_path)
        has_cl = any(k.lower() == "content-length" for k in headers)
        for k, v in headers.items():
            conn.putheader(k, v)
        if not has_cl:
            conn.putheader("Content-Length", str(file_size))
        conn.endheaders()

        sent = 0
        while True:
            chunk = os.read(fd, chunk_size)
            if not chunk:
                break
            sent += len(chunk)
            if sent > file_size:
                raise BlobArchiveError(
                    f"File grew during streaming upload (expected {file_size} bytes)"
                )
            conn.send(chunk)
        if sent != file_size:
            raise BlobArchiveError(
                f"File truncated during streaming upload (expected {file_size}, sent {sent})"
            )

        resp = conn.getresponse()
        status = int(resp.status)
        resp_headers = {k: v for k, v in resp.getheaders()}
        raw = resp.read()
        return HttpResponse(status=status, headers=resp_headers, body=raw)
    except PropagatorError:
        raise
    except (TimeoutError, http.client.HTTPException, OSError) as exc:
        raise PropagatorApiError(
            f"Propagator streaming upload transport error: {exc}",
            code="transport_error",
            http_status=503,
        ) from exc
    finally:
        conn.close()


def _coerce_response(raw: Any) -> HttpResponse:
    if isinstance(raw, HttpResponse):
        return raw
    if isinstance(raw, tuple):
        if len(raw) == 3:
            st, hdrs, body = raw
            return HttpResponse(status=int(st), headers=dict(hdrs), body=bytes(body))
        if len(raw) == 2:
            st, body = raw
            return HttpResponse(status=int(st), headers={}, body=bytes(body))
    raise PropagatorApiError(
        f"Transport returned unsupported response type: {type(raw).__name__}",
        http_status=502,
    )


# ---------------------------------------------------------------------------
# PropagatorClient
# ---------------------------------------------------------------------------


class PropagatorClient:
    """Pure-stdlib HTTP client for the Propagator ``/v1/*`` API and content-addressed blobs."""

    def __init__(
        self,
        config: PropagatorConfig | str,
        api_key: str | None = None,
        *,
        serverless_id_token: str | None = None,
        transport: HttpTransport | None = None,
        timeout_s: float = 30.0,
        sse_timeout_s: float = 300.0,
        max_sse_reconnects: int = 100,
        sse_reconnect_delay_s: float = 0.25,
        max_artifact_bytes: int | None = None,
        allowed_env_keys: Iterable[str] = (),
    ) -> None:
        if isinstance(config, PropagatorConfig):
            self.config = config
            self._allowed_env_keys = config.allowed_env_keys | frozenset(
                str(k) for k in allowed_env_keys
            )
            if max_artifact_bytes is not None:
                if (
                    isinstance(max_artifact_bytes, bool)
                    or not isinstance(max_artifact_bytes, int)
                    or max_artifact_bytes <= 0
                ):
                    raise PropagatorPolicyError("max_artifact_bytes must be a positive integer")
                self._max_artifact_bytes = max_artifact_bytes
            else:
                self._max_artifact_bytes = config.max_artifact_bytes
        else:
            resolved_max_art = (
                DEFAULT_MAX_ARTIFACT_BYTES if max_artifact_bytes is None else max_artifact_bytes
            )
            self.config = PropagatorConfig(
                base_url=config,
                api_key=api_key,
                serverless_id_token=serverless_id_token,
                timeout_s=timeout_s,
                sse_timeout_s=sse_timeout_s,
                max_sse_reconnects=max_sse_reconnects,
                sse_reconnect_delay_s=sse_reconnect_delay_s,
                max_artifact_bytes=resolved_max_art,
                allowed_env_keys=frozenset(allowed_env_keys),
            )
            self._max_artifact_bytes = self.config.max_artifact_bytes
            self._allowed_env_keys = self.config.allowed_env_keys
        self._transport: HttpTransport = transport or _stdlib_http_transport

    @classmethod
    def from_env_and_files(
        cls,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        api_key_file: Path | str | None = None,
        serverless_id_token: str | None = None,
        require_auth: bool = True,
        environ: Mapping[str, str] | None = None,
        transport: HttpTransport | None = None,
        timeout_s: float = 30.0,
        max_artifact_bytes: int = DEFAULT_MAX_ARTIFACT_BYTES,
        allowed_env_keys: Iterable[str] = (),
    ) -> PropagatorClient:
        cfg = PropagatorConfig.from_env_and_files(
            base_url=base_url,
            api_key=api_key,
            api_key_file=api_key_file,
            serverless_id_token=serverless_id_token,
            require_auth=require_auth,
            environ=environ,
            timeout_s=timeout_s,
            max_artifact_bytes=max_artifact_bytes,
            allowed_env_keys=allowed_env_keys,
        )
        return cls(cfg, transport=transport)

    @property
    def base_url(self) -> str:
        return self.config.base_url

    @property
    def max_artifact_bytes(self) -> int:
        return self._max_artifact_bytes

    def __repr__(self) -> str:
        return f"PropagatorClient(config={self.config!r})"

    def __enter__(self) -> PropagatorClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        return

    def _configured_secrets(self) -> tuple[str, ...]:
        secrets: list[str] = []
        if self.config.api_key:
            secrets.append(self.config.api_key)
        if self.config.serverless_id_token:
            secrets.append(self.config.serverless_id_token)
        return tuple(secrets)

    def _api_headers(self, extra: Mapping[str, str] | None = None) -> dict[str, str]:
        headers: dict[str, str] = {}
        if extra:
            headers.update(extra)
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        if self.config.serverless_id_token:
            headers["X-Serverless-Authorization"] = f"Bearer {self.config.serverless_id_token}"
        return headers

    def _resolve_url(self, path_or_url: str, *, params: Mapping[str, Any] | None = None) -> str:
        if path_or_url.startswith("/"):
            url = f"{self.base_url}{path_or_url}"
        else:
            url = path_or_url
        if params:
            query = urllib.parse.urlencode(
                [(k, str(v)) for k, v in params.items() if v is not None]
            )
            if query:
                sep = "&" if "?" in url else "?"
                url = f"{url}{sep}{query}"
        return url

    def _send(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str],
        body: bytes | None = None,
        timeout_s: float | None = None,
        stream: bool = False,
        require_same_origin_auth: bool = False,
    ) -> HttpResponse:
        if require_same_origin_auth:
            _assert_same_origin_for_api_auth(self.base_url, url)
        # Never attach control-plane auth headers to cross-origin URLs.
        if not is_same_origin(self.base_url, url):
            for k in list(headers):
                if k.lower() in ("authorization", "x-serverless-authorization"):
                    raise PropagatorAuthError(
                        f"Refusing to send {k!r} to cross-origin URL: {url!r}",
                        code="forbidden",
                        http_status=403,
                    )

        timeout = self.config.timeout_s if timeout_s is None else float(timeout_s)
        try:
            raw_resp = self._transport(method, url, headers, body, timeout, stream)
        except PropagatorError:
            raise
        except Exception as exc:
            raise PropagatorApiError(
                scrub_secrets(f"Propagator transport failed: {exc}", self._configured_secrets()),
                code="transport_error",
                http_status=503,
            ) from exc

        resp = _coerce_response(raw_resp)
        if 300 <= resp.status < 400:
            location = resp.header("location") or ""
            resp.close()
            raise PropagatorPolicyError(
                scrub_secrets(
                    f"HTTP {resp.status} redirect blocked (location={location!r})",
                    self._configured_secrets(),
                ),
                code="redirect_blocked",
                http_status=resp.status,
            )
        return resp

    def _raise_for_error(self, resp: HttpResponse) -> None:
        if 200 <= resp.status < 300:
            return
        secrets = self._configured_secrets()
        code = _STATUS_TO_CODE.get(resp.status, "internal_error")
        message = f"HTTP {resp.status}"
        if resp.body:
            try:
                payload = _loads_strict_json(resp.body)
                if isinstance(payload, dict):
                    raw_code = payload.get("code")
                    if isinstance(raw_code, str) and raw_code.strip():
                        code = scrub_secrets(raw_code.strip(), secrets)
                    for key in ("error", "detail", "message"):
                        val = payload.get(key)
                        if isinstance(val, str) and val.strip():
                            message = scrub_secrets(val.strip(), secrets)
                            break
                elif isinstance(payload, str) and payload.strip():
                    message = f"HTTP {resp.status}: {scrub_secrets(payload.strip(), secrets)[:300]}"
            except (ValueError, UnicodeDecodeError):
                text = resp.body.decode("utf-8", errors="replace").strip()
                if text:
                    message = f"HTTP {resp.status}: {scrub_secrets(text, secrets)[:300]}"
        if resp.status in (401, 403):
            if code in ("policy_violation",):
                raise PropagatorPolicyError(message, code=code, http_status=resp.status)
            raise PropagatorAuthError(message, code=code, http_status=resp.status)
        raise PropagatorApiError(message, code=code, http_status=resp.status)

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        json_body: Any = None,
        params: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> Any:
        url = self._resolve_url(path, params=params)
        headers = self._api_headers(extra_headers)
        body: bytes | None = None
        if json_body is not None:
            body = _dumps_strict_json(json_body)
            headers["Content-Type"] = "application/json; charset=utf-8"
        resp = self._send(
            method,
            url,
            headers=headers,
            body=body,
            timeout_s=timeout_s,
            stream=False,
            require_same_origin_auth=bool(self.config.api_key or self.config.serverless_id_token),
        )
        self._raise_for_error(resp)
        try:
            return _loads_strict_json(resp.body)
        except (ValueError, UnicodeDecodeError) as exc:
            raise PropagatorApiError(
                scrub_secrets(f"Invalid strict JSON from {path}: {exc}", self._configured_secrets()),
                code="invalid_response",
                http_status=502,
            ) from exc

    # --- Control-plane endpoints ---

    def whoami(self) -> dict[str, Any]:
        data = self._request_json("GET", "/v1/whoami")
        if not isinstance(data, dict):
            raise PropagatorApiError("Invalid /v1/whoami response", http_status=502)
        return data

    def fleet_summary(self) -> dict[str, Any]:
        data = self._request_json("GET", "/v1/fleet/summary")
        if not isinstance(data, dict):
            raise PropagatorApiError("Invalid /v1/fleet/summary response", http_status=502)
        return data

    def discover_capabilities(
        self,
        summary: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Parse fleet summary (including optional ``ro_caches`` & ``supported_images``)."""
        raw = dict(summary) if summary is not None else self.fleet_summary()
        raw_workers = raw.get("workers") or []
        if not isinstance(raw_workers, list):
            raise PropagatorApiError("Invalid fleet summary workers field", http_status=502)

        workers: list[dict[str, Any]] = []
        trust_zones: set[str] = set()
        backend_kinds: set[str] = set()
        ro_caches: set[str] = set()
        ro_caches_by_worker: dict[str, list[str]] = {}
        supported_images: set[str] = set()
        gpu_models: set[str] = set()

        for item in raw_workers:
            if not isinstance(item, Mapping):
                continue
            caps = item.get("capabilities") if isinstance(item.get("capabilities"), Mapping) else {}
            worker_id = str(item.get("worker_id", ""))
            worker_name = str(item.get("worker_name", worker_id))
            status = str(item.get("status", "unknown"))
            tz = item.get("trust_zone") or caps.get("trust_zone")
            bk = item.get("backend_kind") or caps.get("backend_kind")
            raw_caches = item.get("ro_caches")
            if raw_caches is None:
                raw_caches = caps.get("ro_caches")
            worker_caches = sorted({str(c) for c in (raw_caches or []) if isinstance(c, str) and c})

            raw_imgs = item.get("supported_images")
            if raw_imgs is None:
                raw_imgs = caps.get("supported_images")
            worker_images = sorted({str(im) for im in (raw_imgs or []) if isinstance(im, str) and im})

            worker_gpus = item.get("gpus") if isinstance(item.get("gpus"), list) else []
            for gpu in worker_gpus:
                if isinstance(gpu, Mapping) and isinstance(gpu.get("gpu_model"), str):
                    gpu_models.add(gpu["gpu_model"])

            raw_max_gpus = item.get("max_gpus_per_job")
            if raw_max_gpus is None:
                raw_max_gpus = caps.get("max_gpus_per_job")
            max_gpus_per_job: int | None = None
            if isinstance(raw_max_gpus, int) and not isinstance(raw_max_gpus, bool) and raw_max_gpus >= 0:
                max_gpus_per_job = raw_max_gpus

            if isinstance(tz, str) and tz:
                trust_zones.add(tz)
            if isinstance(bk, str) and bk:
                backend_kinds.add(bk)
            if status == "online":
                ro_caches.update(worker_caches)
                supported_images.update(worker_images)
            ro_caches_by_worker[worker_name] = worker_caches

            workers.append(
                {
                    "worker_id": worker_id,
                    "worker_name": worker_name,
                    "status": status,
                    "trust_zone": tz,
                    "backend_kind": bk,
                    "slots_idle": int(item.get("slots_idle", 0)),
                    "slots_busy": int(item.get("slots_busy", 0)),
                    "slots_held": int(item.get("slots_held", 0)),
                    "ro_caches": worker_caches,
                    "supported_images": worker_images,
                    "max_gpus_per_job": max_gpus_per_job,
                    "gpus": list(worker_gpus),
                }
            )

        online_max_gpus = [
            w["max_gpus_per_job"]
            for w in workers
            if w["status"] == "online" and w["max_gpus_per_job"] is not None
        ]
        return {
            "generated_at": raw.get("generated_at"),
            "queue_counts": dict(raw.get("queue_counts") or {}),
            "workers_total": int(raw.get("workers_total", len(workers))),
            "workers_online": int(
                raw.get("workers_online", sum(1 for w in workers if w["status"] == "online"))
            ),
            "workers_quarantined": int(raw.get("workers_quarantined", 0)),
            "gpus_total": int(raw.get("gpus_total", 0)),
            "gpus_idle": int(raw.get("gpus_idle", 0)),
            "gpus_busy": int(raw.get("gpus_busy", 0)),
            "gpus_held": int(raw.get("gpus_held", 0)),
            "max_gpus_per_job": max(online_max_gpus) if online_max_gpus else None,
            "trust_zones": sorted(trust_zones),
            "backend_kinds": sorted(backend_kinds),
            "ro_caches": sorted(ro_caches),
            "ro_caches_by_worker": ro_caches_by_worker,
            "supported_images": sorted(supported_images),
            "gpu_models": sorted(gpu_models),
            "workers": workers,
        }

    # --- Content-addressed blob APIs ---

    def request_upload_url(
        self,
        digest: str,
        size_bytes: int,
        data_classification: str,
        *,
        max_bytes: int | None = None,
    ) -> dict[str, Any]:
        effective_max = MAX_INPUT_BLOB_BYTES if max_bytes is None else max_bytes
        if not _DIGEST_RE.fullmatch(digest):
            raise BlobArchiveError(f"Invalid sha256 digest: {digest!r}")
        if size_bytes < 0 or size_bytes > effective_max:
            raise BlobArchiveError(f"Blob size {size_bytes} out of bounds (0..{effective_max})")
        if data_classification not in DATA_CLASSIFICATIONS:
            raise PropagatorPolicyError(f"Unsupported data_classification: {data_classification!r}")
        data = self._request_json(
            "POST",
            "/v1/blobs/upload-urls",
            json_body={
                "digest": digest,
                "size_bytes": size_bytes,
                "data_classification": data_classification,
            },
        )
        return validate_blob_transfer_target(
            data, classification=data_classification, base_url=self.base_url
        )

    def confirm_blob_upload(
        self,
        digest: str,
        data_classification: str,
        *,
        receipt: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, str] = {
            "digest": digest,
            "data_classification": data_classification,
        }
        if receipt is not None:
            body["receipt"] = receipt
        data = self._request_json("POST", "/v1/blobs/confirm", json_body=body)
        if not isinstance(data, dict):
            raise PropagatorApiError("Invalid /v1/blobs/confirm response", http_status=502)
        return data

    def request_download_url(
        self,
        digest: str,
        *,
        job_id: str | None = None,
        classification: str | None = None,
    ) -> dict[str, Any]:
        if not _DIGEST_RE.fullmatch(digest):
            raise BlobArchiveError(f"Invalid sha256 digest: {digest!r}")
        body: dict[str, str] = {"digest": digest}
        if classification is not None:
            if classification not in DATA_CLASSIFICATIONS:
                raise PropagatorPolicyError(f"Unsupported data_classification: {classification!r}")
            body["data_classification"] = classification
        if job_id is not None:
            body["job_id"] = job_id
        data = self._request_json("POST", "/v1/blobs/download-urls", json_body=body)
        return validate_blob_transfer_target(
            data, classification=classification, base_url=self.base_url
        )

    def _build_transfer_headers(self, target: Mapping[str, Any]) -> dict[str, str]:
        headers = _filter_transfer_headers(
            target.get("headers") if isinstance(target.get("headers"), Mapping) else None
        )
        if target.get("requires_api_auth"):
            _assert_same_origin_for_api_auth(self.base_url, str(target["url"]))
            if not self.config.api_key:
                raise PropagatorAuthError(
                    "Blob transfer requires API auth, but no API key is configured",
                    code="unauthorized",
                    http_status=401,
                )
            headers["Authorization"] = f"Bearer {self.config.api_key}"
            if self.config.serverless_id_token:
                headers["X-Serverless-Authorization"] = (
                    f"Bearer {self.config.serverless_id_token}"
                )
        return headers

    @staticmethod
    def _extract_upload_receipt(resp: HttpResponse) -> str | None:
        hdr_receipt = resp.header("x-lab-blob-receipt")
        if isinstance(hdr_receipt, str) and hdr_receipt.strip():
            return hdr_receipt.strip()
        if resp.body:
            try:
                parsed = _loads_strict_json(resp.body)
                if isinstance(parsed, dict) and isinstance(parsed.get("receipt"), str):
                    candidate = parsed["receipt"].strip()
                    if candidate:
                        return candidate
            except (ValueError, UnicodeDecodeError):
                pass
        return None

    def _send_stream_file(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str],
        fd: int,
        file_size: int,
        timeout_s: float | None = None,
        chunk_size: int = _CHUNK_SIZE,
        require_same_origin_auth: bool = False,
    ) -> HttpResponse:
        if require_same_origin_auth:
            _assert_same_origin_for_api_auth(self.base_url, url)
        if not is_same_origin(self.base_url, url):
            for k in list(headers):
                if k.lower() in ("authorization", "x-serverless-authorization"):
                    raise PropagatorAuthError(
                        f"Refusing to send {k!r} to cross-origin URL: {url!r}",
                        code="forbidden",
                        http_status=403,
                    )

        timeout = self.config.timeout_s if timeout_s is None else float(timeout_s)
        if self._transport is _stdlib_http_transport:
            resp = _stdlib_stream_file_upload(
                method,
                url,
                headers,
                fd,
                file_size,
                timeout,
                chunk_size=chunk_size,
            )
            if 300 <= resp.status < 400:
                location = resp.header("location") or ""
                raise PropagatorPolicyError(
                    scrub_secrets(
                        f"HTTP {resp.status} redirect blocked (location={location!r})",
                        self._configured_secrets(),
                    ),
                    code="redirect_blocked",
                    http_status=resp.status,
                )
            return resp

        # Injectable test transport path: read chunks from already-opened fd.
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, chunk_size)
            if not chunk:
                break
            total += len(chunk)
            if total > file_size:
                raise BlobArchiveError(f"File grew during upload (expected {file_size} bytes)")
            chunks.append(chunk)
        if total != file_size:
            raise BlobArchiveError(
                f"File truncated during upload (expected {file_size}, read {total})"
            )
        return self._send(
            method,
            url,
            headers=headers,
            body=b"".join(chunks),
            timeout_s=timeout,
            require_same_origin_auth=require_same_origin_auth,
        )

    def upload_blob(
        self,
        data: bytes,
        classification: str = "mit_low_risk_research",
        *,
        digest: str | None = None,
        confirm: bool = True,
        allow_restricted: bool = False,
        max_bytes: int | None = None,
    ) -> dict[str, Any]:
        """Upload content-addressed bytes with classification and same-origin auth enforcement.

        Note: Propagator's ``local-http`` PUT auto-confirms and rejects ``/v1/blobs/confirm``
        with HTTP 403, so confirmation is skipped when ``target["mode"] == "local-http"`` and
        called for ``"gcs-v4"`` and ``"lab-http"``.
        """
        effective_max = MAX_INPUT_BLOB_BYTES if max_bytes is None else max_bytes
        if classification not in DATA_CLASSIFICATIONS:
            raise PropagatorPolicyError(f"Unsupported data_classification: {classification!r}")
        if classification == "restricted" and not allow_restricted:
            raise PropagatorPolicyError(
                "data_classification='restricted' blob upload refused by default"
            )
        if len(data) > effective_max:
            raise BlobArchiveError(f"Blob exceeds max size ({effective_max} bytes)")
        actual_digest = f"sha256:{hashlib.sha256(data).hexdigest()}"
        if digest is not None and digest != actual_digest:
            raise BlobArchiveError(
                f"Blob digest mismatch before upload: expected {digest}, computed {actual_digest}"
            )

        target = self.request_upload_url(
            actual_digest, len(data), classification, max_bytes=effective_max
        )
        headers = self._build_transfer_headers(target)
        transfer_url = self._resolve_url(target["url"])
        resp = self._send(
            target["method"],
            transfer_url,
            headers=headers,
            body=data,
            require_same_origin_auth=bool(target["requires_api_auth"]),
        )
        self._raise_for_error(resp)

        receipt = self._extract_upload_receipt(resp)
        confirm_resp: dict[str, Any] | None = None
        should_confirm = confirm and target["mode"] != "local-http"
        if should_confirm:
            confirm_resp = self.confirm_blob_upload(
                actual_digest, classification, receipt=receipt
            )
        return {
            "digest": actual_digest,
            "size_bytes": len(data),
            "mode": target["mode"],
            "receipt": receipt,
            "confirmed": bool(confirm),
            "confirm_response": confirm_resp,
        }

    def upload_blob_file(
        self,
        path: Path | str,
        classification: str = "mit_low_risk_research",
        *,
        digest: str | None = None,
        confirm: bool = True,
        allow_restricted: bool = False,
        max_bytes: int | None = None,
        chunk_size: int = _CHUNK_SIZE,
    ) -> dict[str, Any]:
        """Stream a regular file from disk without buffering into RAM (defaults to 8 GiB cap)."""
        effective_max = self._max_artifact_bytes if max_bytes is None else max_bytes
        if classification not in DATA_CLASSIFICATIONS:
            raise PropagatorPolicyError(f"Unsupported data_classification: {classification!r}")
        if classification == "restricted" and not allow_restricted:
            raise PropagatorPolicyError(
                "data_classification='restricted' blob upload refused by default"
            )
        if chunk_size <= 0:
            raise BlobArchiveError("chunk_size must be positive")

        file_path = Path(path)
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(file_path, flags)
        except OSError as exc:
            raise BlobArchiveError(f"Cannot safely open blob file {file_path}: {exc}") from exc

        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise BlobArchiveError(f"Blob file must be a regular file: {file_path}")
            file_size = st.st_size
            if file_size > effective_max:
                raise BlobArchiveError(
                    f"Blob file ({file_size} bytes) exceeds max size ({effective_max} bytes)"
                )

            hasher = hashlib.sha256()
            hashed_bytes = 0
            while True:
                chunk = os.read(fd, chunk_size)
                if not chunk:
                    break
                hashed_bytes += len(chunk)
                if hashed_bytes > effective_max:
                    raise BlobArchiveError(
                        f"Blob file grew past max size ({effective_max} bytes)"
                    )
                hasher.update(chunk)
            if hashed_bytes != file_size:
                raise BlobArchiveError(
                    f"Blob file size changed while hashing (stat={file_size}, read={hashed_bytes})"
                )

            actual_digest = f"sha256:{hasher.hexdigest()}"
            if digest is not None and digest != actual_digest:
                raise BlobArchiveError(
                    f"Blob digest mismatch before upload: expected {digest}, computed {actual_digest}"
                )

            target = self.request_upload_url(
                actual_digest, file_size, classification, max_bytes=effective_max
            )
            headers = self._build_transfer_headers(target)
            transfer_url = self._resolve_url(target["url"])

            os.lseek(fd, 0, os.SEEK_SET)
            resp = self._send_stream_file(
                target["method"],
                transfer_url,
                headers=headers,
                fd=fd,
                file_size=file_size,
                chunk_size=chunk_size,
                require_same_origin_auth=bool(target["requires_api_auth"]),
            )
            self._raise_for_error(resp)
        finally:
            os.close(fd)

        receipt = self._extract_upload_receipt(resp)
        confirm_resp: dict[str, Any] | None = None
        should_confirm = confirm and target["mode"] != "local-http"
        if should_confirm:
            confirm_resp = self.confirm_blob_upload(
                actual_digest, classification, receipt=receipt
            )
        return {
            "digest": actual_digest,
            "size_bytes": file_size,
            "mode": target["mode"],
            "receipt": receipt,
            "confirmed": bool(confirm),
            "confirm_response": confirm_resp,
        }

    def download_blob(
        self,
        digest: str,
        *,
        job_id: str | None = None,
        classification: str | None = None,
        max_bytes: int | None = None,
    ) -> bytes:
        """Download content-addressed bytes and verify SHA-256 integrity."""
        effective_max = self._max_artifact_bytes if max_bytes is None else max_bytes
        target = self.request_download_url(digest, job_id=job_id, classification=classification)
        headers = self._build_transfer_headers(target)
        transfer_url = self._resolve_url(target["url"])
        resp = self._send(
            target["method"],
            transfer_url,
            headers=headers,
            body=None,
            require_same_origin_auth=bool(target["requires_api_auth"]),
        )
        self._raise_for_error(resp)
        data = resp.body
        if len(data) > effective_max:
            raise BlobArchiveError(f"Downloaded blob exceeds {effective_max} bytes")
        actual_digest = f"sha256:{hashlib.sha256(data).hexdigest()}"
        if actual_digest != digest:
            raise BlobArchiveError(
                f"Downloaded blob digest mismatch: expected {digest}, got {actual_digest}"
            )
        return data

    def request_lease_artifact_upload_url(
        self,
        lease_id: str,
        manifest: Mapping[str, Any],
        *,
        archive_bytes: int | None = None,
        worker_instance_id: str | None = None,
        classification: str | None = None,
        artifact_name: str | None = None,
    ) -> dict[str, Any]:
        """Request a mid-lease artifact upload URL via ``POST /v1/leases/{lease_id}/artifacts/upload-url``."""
        if not isinstance(lease_id, str) or not _SAFE_ID_RE.fullmatch(lease_id):
            raise PropagatorPolicyError(f"Invalid lease_id: {lease_id!r}")
        digest = str(manifest.get("digest", ""))
        if not _DIGEST_RE.fullmatch(digest):
            raise BlobArchiveError(f"Invalid manifest digest: {digest!r}")
        payload: dict[str, Any] = {
            "digest": digest,
            "total_bytes": int(manifest.get("total_bytes", 0)),
            "file_count": int(manifest.get("file_count", len(manifest.get("files", [])))),
            "archive_format": str(manifest.get("archive_format", "tar.gz")),
            "files": list(manifest.get("files", [])),
        }
        if archive_bytes is not None:
            payload["archive_bytes"] = int(archive_bytes)
            payload["wire_size_bytes"] = int(archive_bytes)
        if worker_instance_id is not None:
            payload["worker_instance_id"] = worker_instance_id
        if artifact_name is not None:
            payload["artifact_name"] = artifact_name
        data = self._request_json(
            "POST",
            f"/v1/leases/{lease_id}/artifacts/upload-url",
            json_body=payload,
        )
        return validate_blob_transfer_target(
            data, classification=classification, base_url=self.base_url
        )

    def register_lease_artifact(
        self,
        lease_id: str,
        manifest: Mapping[str, Any],
        *,
        archive_bytes: int | None = None,
        worker_instance_id: str | None = None,
        artifact_name: str | None = None,
        receipt: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Commit/register an uploaded mid-lease artifact via ``POST /v1/leases/{lease_id}/artifacts``."""
        if not isinstance(lease_id, str) or not _SAFE_ID_RE.fullmatch(lease_id):
            raise PropagatorPolicyError(f"Invalid lease_id: {lease_id!r}")
        digest = str(manifest.get("digest", ""))
        if not _DIGEST_RE.fullmatch(digest):
            raise BlobArchiveError(f"Invalid manifest digest: {digest!r}")
        payload: dict[str, Any] = {
            "digest": digest,
            "total_bytes": int(manifest.get("total_bytes", 0)),
            "file_count": int(manifest.get("file_count", len(manifest.get("files", [])))),
            "archive_format": str(manifest.get("archive_format", "tar.gz")),
            "files": list(manifest.get("files", [])),
        }
        if archive_bytes is not None:
            payload["archive_bytes"] = int(archive_bytes)
            payload["wire_size_bytes"] = int(archive_bytes)
        if worker_instance_id is not None:
            payload["worker_instance_id"] = worker_instance_id
        if artifact_name is not None:
            payload["artifact_name"] = artifact_name
        if receipt is not None:
            payload["receipt"] = receipt
        if metadata is not None:
            payload["metadata"] = dict(metadata)
        data = self._request_json(
            "POST",
            f"/v1/leases/{lease_id}/artifacts",
            json_body=payload,
        )
        if not isinstance(data, dict):
            raise PropagatorApiError("Invalid lease artifact commit response", http_status=502)
        return data

    def upload_lease_artifact(
        self,
        lease_id: str,
        data: bytes,
        manifest: Mapping[str, Any],
        *,
        worker_instance_id: str | None = None,
        classification: str | None = None,
        artifact_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        max_bytes: int | None = None,
    ) -> dict[str, Any]:
        """Upload & commit a mid-lease artifact (defaults to ``max_artifact_bytes`` = 8 GiB)."""
        effective_max = self._max_artifact_bytes if max_bytes is None else max_bytes
        if not isinstance(lease_id, str) or not _SAFE_ID_RE.fullmatch(lease_id):
            raise PropagatorPolicyError(f"Invalid lease_id: {lease_id!r}")
        if len(data) > effective_max:
            raise BlobArchiveError(f"Artifact exceeds max artifact size ({effective_max} bytes)")
        actual_digest = f"sha256:{hashlib.sha256(data).hexdigest()}"
        manifest_digest = manifest.get("digest")
        if manifest_digest is not None and manifest_digest != actual_digest:
            raise BlobArchiveError(
                f"Lease artifact digest mismatch: manifest={manifest_digest}, actual={actual_digest}"
            )
        normalized_manifest = {
            "digest": actual_digest,
            "total_bytes": int(manifest.get("total_bytes", len(data))),
            "file_count": int(manifest.get("file_count", len(manifest.get("files", [])))),
            "archive_format": str(manifest.get("archive_format", "tar.gz")),
            "files": list(manifest.get("files", [])),
        }

        target = self.request_lease_artifact_upload_url(
            lease_id,
            normalized_manifest,
            archive_bytes=len(data),
            worker_instance_id=worker_instance_id,
            classification=classification,
            artifact_name=artifact_name,
        )
        headers = self._build_transfer_headers(target)
        transfer_url = self._resolve_url(target["url"])
        put_resp = self._send(
            target["method"],
            transfer_url,
            headers=headers,
            body=data,
            require_same_origin_auth=bool(target["requires_api_auth"]),
        )
        self._raise_for_error(put_resp)
        receipt = self._extract_upload_receipt(put_resp)

        committed = self.register_lease_artifact(
            lease_id,
            normalized_manifest,
            archive_bytes=len(data),
            worker_instance_id=worker_instance_id,
            artifact_name=artifact_name,
            receipt=receipt,
            metadata=metadata,
        )
        return {
            "ok": True,
            "lease_id": lease_id,
            "digest": actual_digest,
            "size_bytes": len(data),
            "mode": target["mode"],
            "receipt": receipt,
            "artifact": committed,
        }

    def upload_lease_artifact_file(
        self,
        lease_id: str,
        path: Path | str,
        manifest: Mapping[str, Any],
        *,
        worker_instance_id: str | None = None,
        classification: str | None = None,
        artifact_name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        max_bytes: int | None = None,
        chunk_size: int = _CHUNK_SIZE,
    ) -> dict[str, Any]:
        """Stream a large mid-lease artifact file from disk without buffering into RAM."""
        effective_max = self._max_artifact_bytes if max_bytes is None else max_bytes
        if not isinstance(lease_id, str) or not _SAFE_ID_RE.fullmatch(lease_id):
            raise PropagatorPolicyError(f"Invalid lease_id: {lease_id!r}")
        if chunk_size <= 0:
            raise BlobArchiveError("chunk_size must be positive")

        file_path = Path(path)
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(file_path, flags)
        except OSError as exc:
            raise BlobArchiveError(f"Cannot safely open artifact file {file_path}: {exc}") from exc

        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise BlobArchiveError(f"Artifact file must be a regular file: {file_path}")
            file_size = st.st_size
            if file_size > effective_max:
                raise BlobArchiveError(
                    f"Artifact file ({file_size} bytes) exceeds max artifact size ({effective_max} bytes)"
                )

            hasher = hashlib.sha256()
            hashed_bytes = 0
            while True:
                chunk = os.read(fd, chunk_size)
                if not chunk:
                    break
                hashed_bytes += len(chunk)
                if hashed_bytes > effective_max:
                    raise BlobArchiveError(
                        f"Artifact file grew past max size ({effective_max} bytes)"
                    )
                hasher.update(chunk)
            if hashed_bytes != file_size:
                raise BlobArchiveError("Artifact file size changed while hashing")

            actual_digest = f"sha256:{hasher.hexdigest()}"
            manifest_digest = manifest.get("digest")
            if manifest_digest is not None and manifest_digest != actual_digest:
                raise BlobArchiveError(
                    f"Lease artifact digest mismatch: manifest={manifest_digest}, actual={actual_digest}"
                )
            normalized_manifest = {
                "digest": actual_digest,
                "total_bytes": int(manifest.get("total_bytes", file_size)),
                "file_count": int(manifest.get("file_count", len(manifest.get("files", [])))),
                "archive_format": str(manifest.get("archive_format", "tar.gz")),
                "files": list(manifest.get("files", [])),
            }

            target = self.request_lease_artifact_upload_url(
                lease_id,
                normalized_manifest,
                archive_bytes=file_size,
                worker_instance_id=worker_instance_id,
                classification=classification,
                artifact_name=artifact_name,
            )
            headers = self._build_transfer_headers(target)
            transfer_url = self._resolve_url(target["url"])

            os.lseek(fd, 0, os.SEEK_SET)
            put_resp = self._send_stream_file(
                target["method"],
                transfer_url,
                headers=headers,
                fd=fd,
                file_size=file_size,
                chunk_size=chunk_size,
                require_same_origin_auth=bool(target["requires_api_auth"]),
            )
            self._raise_for_error(put_resp)
        finally:
            os.close(fd)

        receipt = self._extract_upload_receipt(put_resp)
        committed = self.register_lease_artifact(
            lease_id,
            normalized_manifest,
            archive_bytes=file_size,
            worker_instance_id=worker_instance_id,
            artifact_name=artifact_name,
            receipt=receipt,
            metadata=metadata,
        )
        return {
            "ok": True,
            "lease_id": lease_id,
            "digest": actual_digest,
            "size_bytes": file_size,
            "mode": target["mode"],
            "receipt": receipt,
            "artifact": committed,
        }

    def list_session_artifacts(self, session_id: str) -> list[dict[str, Any]]:
        """List published mid-lease artifacts via ``GET /v1/sessions/{session_id}/artifacts``."""
        if not isinstance(session_id, str) or not _SAFE_ID_RE.fullmatch(session_id):
            raise PropagatorPolicyError(f"Invalid session_id: {session_id!r}")
        data = self._request_json("GET", f"/v1/sessions/{session_id}/artifacts")
        raw = data["artifacts"] if isinstance(data, dict) and "artifacts" in data else data
        if not isinstance(raw, list):
            raise PropagatorApiError("Invalid session artifacts list response", http_status=502)
        return [dict(item) for item in raw if isinstance(item, Mapping)]

    def request_session_artifact_download_url(
        self,
        session_id: str,
        artifact_id: str,
        *,
        classification: str | None = None,
    ) -> dict[str, Any]:
        """Request download URL via ``POST /v1/sessions/{session_id}/artifacts/{artifact_id}/download-url``."""
        if not isinstance(session_id, str) or not _SAFE_ID_RE.fullmatch(session_id):
            raise PropagatorPolicyError(f"Invalid session_id: {session_id!r}")
        if not isinstance(artifact_id, str) or not _SAFE_ID_RE.fullmatch(artifact_id):
            raise PropagatorPolicyError(f"Invalid artifact_id: {artifact_id!r}")
        body: dict[str, Any] = {}
        if classification is not None:
            if classification not in DATA_CLASSIFICATIONS:
                raise PropagatorPolicyError(f"Unsupported data_classification: {classification!r}")
            body["data_classification"] = classification
        data = self._request_json(
            "POST",
            f"/v1/sessions/{session_id}/artifacts/{artifact_id}/download-url",
            json_body=body,
        )
        return validate_blob_transfer_target(
            data, classification=classification, base_url=self.base_url
        )

    def download_session_artifact(
        self,
        session_id: str,
        artifact_id: str,
        *,
        classification: str | None = None,
        max_bytes: int | None = None,
    ) -> bytes:
        """Download a session mid-lease artifact and verify SHA-256 digest."""
        effective_max = self._max_artifact_bytes if max_bytes is None else max_bytes
        target = self.request_session_artifact_download_url(
            session_id, artifact_id, classification=classification
        )
        headers = self._build_transfer_headers(target)
        transfer_url = self._resolve_url(target["url"])
        resp = self._send(
            target["method"],
            transfer_url,
            headers=headers,
            body=None,
            require_same_origin_auth=bool(target["requires_api_auth"]),
        )
        self._raise_for_error(resp)
        data = resp.body
        if len(data) > effective_max:
            raise BlobArchiveError(f"Downloaded session artifact exceeds {effective_max} bytes")
        actual_digest = f"sha256:{hashlib.sha256(data).hexdigest()}"
        if actual_digest != target["digest"]:
            raise BlobArchiveError(
                f"Downloaded session artifact digest mismatch: expected {target['digest']}, "
                f"got {actual_digest}"
            )
        return data

    # --- Job lifecycle & logs ---

    def create_job(
        self,
        spec_dict: Mapping[str, Any],
        *,
        allow_restricted: bool = False,
        allowed_env_keys: Iterable[str] = (),
    ) -> dict[str, Any]:
        """Validate placement/classification locally and submit ``POST /v1/jobs``."""
        if not isinstance(spec_dict, Mapping):
            raise PropagatorPolicyError("JobSpec must be a mapping")
        spec = dict(spec_dict)
        if not spec.get("trust_zone") or not spec.get("backend_kind"):
            raise PropagatorPolicyError(
                "JobSpec must specify explicit trust_zone and backend_kind "
                "(never rely on implicit cloud defaults)"
            )
        classification = str(spec.get("data_classification", "mit_low_risk_research"))
        trust_zone = str(spec["trust_zone"])
        backend_kind = str(spec["backend_kind"])
        validate_data_classification(
            classification,
            trust_zone,
            backend_kind,
            allow_restricted=allow_restricted,
        )
        effective_allow = self._allowed_env_keys | frozenset(str(k) for k in allowed_env_keys)
        if "env" in spec and spec["env"] is not None:
            spec["env"] = validate_env_mapping(spec["env"], allowed_env_keys=effective_allow)
        if "required_ro_caches" in spec and spec["required_ro_caches"] is not None:
            spec["required_ro_caches"] = [
                validate_relative_posix_path(c, allow_glob=False)
                for c in spec["required_ro_caches"]
            ]

        encoded = _dumps_strict_json(spec)
        if len(encoded) > MAX_JOB_SPEC_JSON_BYTES:
            raise PropagatorPolicyError(
                f"Serialized JobSpec ({len(encoded)} bytes) exceeds {MAX_JOB_SPEC_JSON_BYTES} bytes"
            )
        data = self._request_json("POST", "/v1/jobs", json_body=spec)
        if not isinstance(data, dict):
            raise PropagatorApiError("Invalid /v1/jobs response", http_status=502)
        return data

    def get_job(self, job_id: str) -> dict[str, Any]:
        if not isinstance(job_id, str) or not _SAFE_ID_RE.fullmatch(job_id):
            raise PropagatorPolicyError(f"Invalid job_id: {job_id!r}")
        data = self._request_json("GET", f"/v1/jobs/{job_id}")
        if not isinstance(data, dict):
            raise PropagatorApiError("Invalid /v1/jobs/{job_id} response", http_status=502)
        return data

    def list_jobs(
        self,
        *,
        state: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if state is not None:
            params["state"] = state
        data = self._request_json("GET", "/v1/jobs", params=params)
        raw_items = data["jobs"] if isinstance(data, dict) and "jobs" in data else data
        if not isinstance(raw_items, list):
            raise PropagatorApiError("Invalid /v1/jobs list response", http_status=502)
        return [dict(item) for item in raw_items if isinstance(item, Mapping)]

    def cancel_job(self, job_id: str, *, timeout_s: float | None = None) -> dict[str, Any]:
        if not isinstance(job_id, str) or not _SAFE_ID_RE.fullmatch(job_id):
            raise PropagatorPolicyError(f"Invalid job_id: {job_id!r}")
        data = self._request_json("POST", f"/v1/jobs/{job_id}/cancel", timeout_s=timeout_s)
        if not isinstance(data, dict):
            raise PropagatorApiError("Invalid cancel_job response", http_status=502)
        return data

    def get_logs(
        self,
        job_id: str,
        *,
        after_seq: int = 0,
        limit: int = 500,
    ) -> tuple[list[dict[str, Any]], int | None]:
        if not isinstance(job_id, str) or not _SAFE_ID_RE.fullmatch(job_id):
            raise PropagatorPolicyError(f"Invalid job_id: {job_id!r}")
        payload = self._request_json(
            "GET",
            f"/v1/jobs/{job_id}/logs",
            params={"after_seq": after_seq, "limit": limit},
        )
        if isinstance(payload, list):
            chunks = [dict(c) for c in payload if isinstance(c, Mapping)]
            next_seq = (int(chunks[-1]["seq"]) + 1) if chunks and "seq" in chunks[-1] else after_seq
            return chunks, next_seq
        if isinstance(payload, dict):
            raw_chunks = payload.get("chunks", [])
            chunks = [dict(c) for c in raw_chunks if isinstance(c, Mapping)]
            raw_next = payload.get("next_seq")
            next_seq = int(raw_next) if isinstance(raw_next, int) else None
            return chunks, next_seq
        raise PropagatorApiError("Invalid /v1/jobs/{job_id}/logs response", http_status=502)

    @staticmethod
    def _parse_sse_event(
        event_name: str,
        data_lines: list[str],
        last_seen_seq: int | None,
    ) -> tuple[dict[str, Any] | None, int | None, bool]:
        if event_name in ("done", "end", "complete"):
            return None, last_seen_seq, True
        if event_name == "reconnect":
            return None, last_seen_seq, False
        if not data_lines:
            return None, last_seen_seq, False
        raw_data = "\n".join(data_lines)
        if not raw_data.strip():
            return None, last_seen_seq, False
        parsed = _loads_strict_json(raw_data)
        if isinstance(parsed, dict) and "seq" in parsed:
            seq = int(parsed["seq"])
            if last_seen_seq is None or seq > last_seen_seq:
                return parsed, seq, False
            return None, last_seen_seq, False
        if isinstance(parsed, dict) and isinstance(parsed.get("state"), str):
            if parsed["state"] in TERMINAL_JOB_STATES:
                return None, last_seen_seq, True
        return None, last_seen_seq, False

    def stream_logs(
        self,
        job_id: str,
        *,
        after_seq: int = 0,
    ) -> Iterator[dict[str, Any]]:
        """Stream job logs over SSE with ``Last-Event-ID`` reconnect until job terminates."""
        if not isinstance(job_id, str) or not _SAFE_ID_RE.fullmatch(job_id):
            raise PropagatorPolicyError(f"Invalid job_id: {job_id!r}")
        last_event_id: str | None = None
        last_seen_seq: int | None = (after_seq - 1) if after_seq > 0 else None
        reconnects = 0
        retry_delay_s = self.config.sse_reconnect_delay_s

        while True:
            headers = self._api_headers({"Accept": "text/event-stream"})
            if last_event_id is not None:
                headers["Last-Event-ID"] = last_event_id

            params: dict[str, Any] = {"follow": "true"}
            if last_event_id is None:
                params["after_seq"] = (last_seen_seq + 1) if last_seen_seq is not None else after_seq

            stream_terminal = False
            chunks_in_attempt = 0
            url = self._resolve_url(f"/v1/jobs/{job_id}/logs", params=params)
            try:
                resp = self._send(
                    "GET",
                    url,
                    headers=headers,
                    body=None,
                    timeout_s=self.config.sse_timeout_s,
                    stream=True,
                    require_same_origin_auth=bool(
                        self.config.api_key or self.config.serverless_id_token
                    ),
                )
                try:
                    self._raise_for_error(resp)
                    event_name = "message"
                    data_lines: list[str] = []
                    for raw_line in resp.iter_lines():
                        line = raw_line.rstrip("\r")
                        if line == "":
                            chunk, last_seen_seq, done = self._parse_sse_event(
                                event_name, data_lines, last_seen_seq
                            )
                            event_name = "message"
                            data_lines = []
                            if chunk is not None:
                                chunks_in_attempt += 1
                                yield chunk
                            if done:
                                stream_terminal = True
                                break
                            continue
                        if line.startswith(":"):
                            continue
                        field_name, sep, value = line.partition(":")
                        if sep and value.startswith(" "):
                            value = value[1:]
                        if field_name == "event":
                            event_name = value
                        elif field_name == "data":
                            data_lines.append(value)
                        elif field_name == "id":
                            if "\x00" not in value:
                                last_event_id = value
                        elif field_name == "retry":
                            try:
                                retry_ms = int(value)
                                if retry_ms >= 0:
                                    retry_delay_s = min(
                                        self.config.sse_reconnect_delay_s,
                                        retry_ms / 1000.0,
                                    )
                            except ValueError:
                                pass

                    if not stream_terminal and (
                        data_lines or event_name in ("done", "end", "complete")
                    ):
                        chunk, last_seen_seq, done = self._parse_sse_event(
                            event_name, data_lines, last_seen_seq
                        )
                        if chunk is not None:
                            chunks_in_attempt += 1
                            yield chunk
                        if done:
                            stream_terminal = True
                finally:
                    resp.close()
            except (OSError, TimeoutError, http.client.HTTPException):
                pass
            except PropagatorApiError as exc:
                if exc.code != "transport_error" and exc.http_status not in (502, 503, 504):
                    raise

            if chunks_in_attempt > 0:
                reconnects = 0

            if stream_terminal:
                return

            job = self.get_job(job_id)
            if job.get("state") in TERMINAL_JOB_STATES:
                cursor = (last_seen_seq + 1) if last_seen_seq is not None else after_seq
                max_pages = 1000
                hit_page_cap = True
                for _page in range(max_pages):
                    remaining, next_seq = self.get_logs(job_id, after_seq=cursor)
                    if not remaining:
                        hit_page_cap = False
                        break
                    progressed = False
                    for chunk in remaining:
                        seq = int(chunk.get("seq", -1))
                        if last_seen_seq is None or seq > last_seen_seq:
                            last_seen_seq = seq
                            progressed = True
                            yield chunk
                    if next_seq is None or next_seq <= cursor:
                        if not progressed:
                            hit_page_cap = False
                            break
                        cursor = (
                            (last_seen_seq + 1)
                            if last_seen_seq is not None
                            else cursor + len(remaining)
                        )
                    else:
                        cursor = next_seq
                if hit_page_cap:
                    raise PropagatorApiError(
                        f"Terminal log pagination for job {job_id!r} hit safety cap "
                        f"({max_pages} pages) before draining",
                        code="log_pagination_truncated",
                        http_status=502,
                    )
                return

            reconnects += 1
            if reconnects > self.config.max_sse_reconnects:
                raise PropagatorApiError(
                    f"Exceeded max SSE reconnect attempts ({self.config.max_sse_reconnects})",
                    code="service_unavailable",
                    http_status=503,
                )
            if retry_delay_s > 0:
                time.sleep(retry_delay_s)

    def wait_for_job(
        self,
        job_id: str,
        *,
        poll_interval_s: float = 1.0,
        timeout_s: float = 3600.0,
        on_poll: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Poll ``GET /v1/jobs/{job_id}`` until the job reaches a terminal state."""
        deadline = time.monotonic() + float(timeout_s)
        while True:
            record = self.get_job(job_id)
            if on_poll is not None:
                on_poll(record)
            if record.get("state") in TERMINAL_JOB_STATES:
                return record
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise PropagatorApiError(
                    f"Timed out waiting for Propagator job {job_id!r} after {timeout_s}s",
                    code="timeout",
                    http_status=504,
                    details={"job_id": job_id, "last_state": record.get("state")},
                )
            time.sleep(min(float(poll_interval_s), remaining))

    def run_job(
        self,
        spec_dict: Mapping[str, Any],
        *,
        input_dir: Path | str | None = None,
        output_dir: Path | str | None = None,
        follow_logs: bool = False,
        log_callback: Callable[[dict[str, Any]], None] | None = None,
        poll_interval_s: float = 1.0,
        timeout_s: float = 3600.0,
        allow_restricted: bool = False,
        allow_overwrite: bool = False,
        allowed_env_keys: Iterable[str] = (),
    ) -> dict[str, Any]:
        """Pack/upload optional input, submit job, follow/wait, and optionally unpack outputs."""
        spec = dict(spec_dict)
        if not spec.get("trust_zone") or not spec.get("backend_kind"):
            raise PropagatorPolicyError(
                "JobSpec must specify explicit trust_zone and backend_kind "
                "(never rely on implicit cloud defaults)"
            )
        classification = str(spec.get("data_classification", "mit_low_risk_research"))
        trust_zone = str(spec["trust_zone"])
        backend_kind = str(spec["backend_kind"])
        validate_data_classification(
            classification,
            trust_zone,
            backend_kind,
            allow_restricted=allow_restricted,
        )

        if input_dir is not None:
            archive_bytes, manifest = pack_directory_tar_gz(input_dir)
            spec = fit_input_blob_manifest_for_job_spec(spec, manifest)
            self.upload_blob(
                archive_bytes,
                classification=classification,
                digest=manifest["digest"],
                allow_restricted=allow_restricted,
            )

        created = self.create_job(
            spec,
            allow_restricted=allow_restricted,
            allowed_env_keys=allowed_env_keys,
        )
        job_id = str(created["job_id"])

        if follow_logs or log_callback is not None:
            for chunk in self.stream_logs(job_id):
                if log_callback is not None:
                    log_callback(chunk)

        final_record = self.wait_for_job(
            job_id,
            poll_interval_s=poll_interval_s,
            timeout_s=timeout_s,
        )

        if (
            output_dir is not None
            and final_record.get("state") == "succeeded"
            and isinstance(final_record.get("output_blob"), Mapping)
        ):
            digest = str(final_record["output_blob"]["digest"])
            out_bytes = self.download_blob(
                digest,
                job_id=job_id,
                classification=classification,
            )
            unpack_tar_gz_safe(
                out_bytes,
                output_dir,
                expected_digest=digest,
                allow_overwrite=allow_overwrite,
            )
        return final_record

    def create_session(
        self,
        spec_dict: Mapping[str, Any],
        *,
        allow_restricted: bool = False,
        use_jobs_endpoint: bool = False,
        allowed_env_keys: Iterable[str] = (),
    ) -> dict[str, Any]:
        """Validate placement/classification/env and create a Propagator session lease."""
        if not isinstance(spec_dict, Mapping):
            raise PropagatorPolicyError("Session spec must be a mapping")
        spec = dict(spec_dict)
        if "trust_zone" not in spec or "backend_kind" not in spec:
            raise PropagatorPolicyError(
                "Session spec must specify explicit trust_zone and backend_kind"
            )
        classification = str(spec.get("data_classification", "mit_low_risk_research"))
        trust_zone = str(spec["trust_zone"])
        backend_kind = str(spec["backend_kind"])
        validate_data_classification(
            classification,
            trust_zone,
            backend_kind,
            allow_restricted=allow_restricted,
        )
        effective_allow = self._allowed_env_keys | frozenset(str(k) for k in allowed_env_keys)
        if "env" in spec and spec["env"] is not None:
            spec["env"] = validate_env_mapping(
                spec["env"], reject_secrets=True, allowed_env_keys=effective_allow
            )
        if "required_ro_caches" in spec and spec["required_ro_caches"] is not None:
            spec["required_ro_caches"] = [
                validate_relative_posix_path(c, allow_glob=False)
                for c in spec["required_ro_caches"]
            ]
        encoded = _dumps_strict_json(spec)
        if len(encoded) > MAX_JOB_SPEC_JSON_BYTES:
            raise PropagatorPolicyError(
                f"Serialized session spec ({len(encoded)} bytes) exceeds {MAX_JOB_SPEC_JSON_BYTES} bytes"
            )
        endpoint = "/v1/jobs" if use_jobs_endpoint else "/v1/sessions"
        data = self._request_json("POST", endpoint, json_body=spec)
        if not isinstance(data, dict):
            raise PropagatorApiError(f"Invalid {endpoint} response", http_status=502)
        return data

    def get_session(self, session_id: str) -> dict[str, Any]:
        """Fetch session lease status via ``GET /v1/sessions/{session_id}``."""
        if not isinstance(session_id, str) or not _SAFE_ID_RE.fullmatch(session_id):
            raise PropagatorPolicyError(f"Invalid session_id: {session_id!r}")
        data = self._request_json("GET", f"/v1/sessions/{session_id}")
        if not isinstance(data, dict):
            raise PropagatorApiError("Invalid /v1/sessions/{session_id} response", http_status=502)
        return data

    def cancel_session(self, session_id: str) -> dict[str, Any]:
        """Cancel a session lease via ``POST /v1/sessions/{session_id}/cancel``."""
        if not isinstance(session_id, str) or not _SAFE_ID_RE.fullmatch(session_id):
            raise PropagatorPolicyError(f"Invalid session_id: {session_id!r}")
        data = self._request_json("POST", f"/v1/sessions/{session_id}/cancel")
        if not isinstance(data, dict):
            raise PropagatorApiError("Invalid cancel_session response", http_status=502)
        return data

    def drain_session(self, session_id: str, *, drain_s: int | None = None) -> dict[str, Any]:
        """Request graceful drain via ``POST /v1/sessions/{session_id}/drain``."""
        if not isinstance(session_id, str) or not _SAFE_ID_RE.fullmatch(session_id):
            raise PropagatorPolicyError(f"Invalid session_id: {session_id!r}")
        body: dict[str, Any] = {}
        if drain_s is not None:
            body["drain_s"] = int(drain_s)
        data = self._request_json("POST", f"/v1/sessions/{session_id}/drain", json_body=body)
        if not isinstance(data, dict):
            raise PropagatorApiError("Invalid drain_session response", http_status=502)
        return data

    def session_rpc(
        self,
        session_id: str,
        *,
        rpc_method: str,
        payload: Mapping[str, Any] | None = None,
        request_id: str,
        idempotency_key: str,
        lease_id: str | None = None,
        fencing_token: int | str | None = None,
        expected_fencing_token: int | str | None = None,
        blob_refs: Mapping[str, str] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
        http_timeout_s: float | None = None,
        relay_base_url: str | None = None,
    ) -> HttpResponse:
        """Relay one structured RPC through ``POST /v1/sessions/{session_id}/rpc``.

        Strictly conforms to Propagator's ``SessionRpcRequest`` (``extra="forbid"``):
        only the 9 schema fields (``method``, ``payload``, ``request_id``,
        ``idempotency_key``, ``expected_fencing_token``, ``session_epoch``, ``seq``,
        ``blob_refs``, ``timeout_s``) are ever emitted in the JSON body.
        """
        if not isinstance(session_id, str) or not _SAFE_ID_RE.fullmatch(session_id):
            raise PropagatorPolicyError(f"Invalid session_id: {session_id!r}")
        if not isinstance(rpc_method, str) or not rpc_method.strip():
            raise PropagatorPolicyError("rpc_method must be a non-empty string")

        eff_token = expected_fencing_token if expected_fencing_token is not None else fencing_token
        token_int = (
            _parse_int32_positive(eff_token, "expected_fencing_token")
            if eff_token is not None
            else None
        )

        envelope: dict[str, Any] = {
            "method": rpc_method,
            "payload": dict(payload or {}),
            "request_id": request_id,
            "idempotency_key": idempotency_key,
        }
        if token_int is not None:
            envelope["expected_fencing_token"] = token_int
        if blob_refs:
            envelope["blob_refs"] = dict(blob_refs)
        if timeout_s is not None:
            if (
                isinstance(timeout_s, bool)
                or not isinstance(timeout_s, (int, float))
                or not math.isfinite(float(timeout_s))
                or float(timeout_s) <= 0
            ):
                raise ValueError(f"timeout_s must be finite and positive, got {timeout_s!r}")
            clamped_timeout = max(
                _MIN_SESSION_RPC_TIMEOUT_S, min(_MAX_SESSION_RPC_TIMEOUT_S, float(timeout_s))
            )
            envelope["timeout_s"] = clamped_timeout

        outer_headers: dict[str, str] = {
            "Content-Type": "application/json; charset=utf-8",
            "Idempotency-Key": idempotency_key,
            "X-Nlop-Idempotency-Key": idempotency_key,
            "X-Request-Id": request_id,
        }
        # Strip any caller-supplied lease/fencing headers; only forward seq/epoch/blob_refs,
        # then attach Propagator's active lease headers matching v1_router.py:729-775.
        for k, v in (headers or {}).items():
            lower = k.lower()
            if lower in (
                "x-nlop-lease-id",
                "x-nlop-fencing-token",
                "x-nlprop-lease-id",
                "x-nlprop-fencing-token",
            ):
                continue
            if lower == "x-nlop-seq":
                seq_int = _parse_int32_positive(v, "seq")
                envelope["seq"] = seq_int
                outer_headers["X-Nlop-Seq"] = str(seq_int)
            elif lower == "x-nlop-session-epoch":
                epoch_int = _parse_int32_positive(v, "session_epoch")
                envelope["session_epoch"] = epoch_int
                outer_headers["X-Nlop-Session-Epoch"] = str(epoch_int)
            elif lower == "x-nlop-blob-refs":
                outer_headers["X-Nlop-Blob-Refs"] = str(v)

        if lease_id is not None:
            outer_headers["X-Nlop-Lease-Id"] = str(lease_id)
        if token_int is not None:
            outer_headers["X-NLProp-Fencing-Token"] = str(token_int)

        # Use explicit trusted lab_relay_url when configured; else control-plane base_url.
        effective_base = relay_base_url.rstrip("/") if relay_base_url else self.base_url
        url = f"{effective_base}/v1/sessions/{session_id}/rpc"

        if relay_base_url is not None:
            _assert_same_origin_for_api_auth(effective_base, url)
            req_headers = dict(outer_headers)
            if self.config.api_key:
                req_headers["Authorization"] = f"Bearer {self.config.api_key}"
            # Only forward Cloud Run serverless ID token when relay shares control-plane origin.
            if self.config.serverless_id_token and is_same_origin(self.base_url, effective_base):
                req_headers["X-Serverless-Authorization"] = (
                    f"Bearer {self.config.serverless_id_token}"
                )
            # Bypass PropagatorClient's control-plane base_url same-origin check ONLY for the
            # caller-pinned lab_relay_url origin, while still blocking all redirects and scrubbing.
            socket_timeout = (
                float(http_timeout_s)
                if http_timeout_s is not None
                else (self.config.timeout_s if timeout_s is None else float(timeout_s))
            )
            try:
                raw_resp = self._transport(
                    "POST", url, req_headers, _dumps_strict_json(envelope), socket_timeout, False
                )
            except PropagatorError:
                raise
            except Exception as exc:
                raise PropagatorApiError(
                    scrub_secrets(
                        f"Lab relay transport failed: {exc}", self._configured_secrets()
                    ),
                    code="transport_error",
                    http_status=503,
                ) from exc
            resp = _coerce_response(raw_resp)
            if 300 <= resp.status < 400:
                location = resp.header("location") or ""
                resp.close()
                raise PropagatorPolicyError(
                    scrub_secrets(
                        f"HTTP {resp.status} redirect blocked on lab relay (location={location!r})",
                        self._configured_secrets(),
                    ),
                    code="redirect_blocked",
                    http_status=resp.status,
                )
            return resp

        socket_timeout = (
            float(http_timeout_s)
            if http_timeout_s is not None
            else (self.config.timeout_s if timeout_s is None else float(timeout_s))
        )
        return self._send(
            "POST",
            url,
            headers=self._api_headers(outer_headers),
            body=_dumps_strict_json(envelope),
            timeout_s=socket_timeout,
            stream=False,
            require_same_origin_auth=bool(self.config.api_key or self.config.serverless_id_token),
        )
