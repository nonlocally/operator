"""Atomic, SHA-256-verified checkpoint storage and ``nlop://`` URI handling."""

from __future__ import annotations

import errno
import hmac
import os
import re
import shutil
import stat
import tempfile
import threading
import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from nlop.service.protocol import (
    bytes_sha256,
    canonical_digest,
    dump_strict_json,
    is_safe_id,
    is_sha256_hex,
    parse_strict_json,
)
from nlop.service.types import (
    VALID_CHECKPOINT_KINDS,
    CheckpointInfo,
    CheckpointIntegrityError,
    ServiceValidationError,
)
from nlop.telemetry import fsync_path, normalize_json_value, rename_exclusive

CHECKPOINT_SCHEMA_VERSION = "nlop-checkpoint-v1"
CHECKPOINT_URI_PREFIX = "nlop://checkpoints/"

_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)


def _validate_kind(kind: Any) -> str:
    if not isinstance(kind, str) or kind not in VALID_CHECKPOINT_KINDS:
        raise CheckpointIntegrityError(
            f"Unsupported checkpoint kind {kind!r}; expected one of {VALID_CHECKPOINT_KINDS}"
        )
    return kind


def _validate_rel_path(rel: Any) -> str:
    if (
        not isinstance(rel, str)
        or not rel
        or "\x00" in rel
        or rel.startswith("/")
        or "\\" in rel
    ):
        raise CheckpointIntegrityError(f"Invalid checkpoint relative path: {rel!r}")
    parts = rel.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise CheckpointIntegrityError(f"Unsafe checkpoint relative path: {rel!r}")
    normalized = "/".join(parts)
    if normalized == "manifest.json":
        raise CheckpointIntegrityError("manifest.json is reserved and cannot appear in files")
    return normalized


def build_checkpoint_uri(kind: str, checkpoint_id: str) -> str:
    """Build a canonical ``nlop://checkpoints/{kind}/{checkpoint_id}`` URI."""
    valid_kind = _validate_kind(kind)
    if not is_safe_id(checkpoint_id):
        raise CheckpointIntegrityError(f"Unsafe checkpoint_id: {checkpoint_id!r}")
    return f"{CHECKPOINT_URI_PREFIX}{valid_kind}/{checkpoint_id}"


def parse_checkpoint_uri(uri: str) -> tuple[str, str]:
    """Parse and strictly validate ``nlop://checkpoints/{kind}/{checkpoint_id}``."""
    if not isinstance(uri, str) or not uri.startswith(CHECKPOINT_URI_PREFIX):
        raise CheckpointIntegrityError(
            f"Invalid checkpoint URI {uri!r}; expected '{CHECKPOINT_URI_PREFIX}<kind>/<id>'"
        )
    rest = uri[len(CHECKPOINT_URI_PREFIX) :]
    if "\x00" in rest or "\\" in rest or "?" in rest or "#" in rest:
        raise CheckpointIntegrityError(f"Unsafe characters in checkpoint URI: {uri!r}")
    parts = rest.split("/")
    if len(parts) != 2:
        raise CheckpointIntegrityError(f"Malformed checkpoint URI: {uri!r}")
    kind, checkpoint_id = parts
    valid_kind = _validate_kind(kind)
    if not is_safe_id(checkpoint_id):
        raise CheckpointIntegrityError(f"Unsafe checkpoint_id in URI: {uri!r}")
    return valid_kind, checkpoint_id


def _read_regular_file_nofollow(path: Path) -> bytes:
    """Open ``path`` without following symlinks, verify regular file, and return its bytes."""
    try:
        fd = os.open(path, os.O_RDONLY | _O_NOFOLLOW)
    except OSError as exc:
        raise CheckpointIntegrityError(f"Cannot safely open checkpoint file {path.name}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise CheckpointIntegrityError(f"Checkpoint entry is not a regular file: {path.name}")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)
    except OSError as exc:
        raise CheckpointIntegrityError(f"Failed reading checkpoint file {path.name}: {exc}") from exc
    finally:
        os.close(fd)


def _check_no_symlink_components(root: Path, target: Path) -> None:
    """Verify ``target`` stays inside ``root`` and traverses zero symlinks."""
    if root.is_symlink() or not root.is_dir():
        raise CheckpointIntegrityError("Checkpoint store root must be a real directory")
    resolved_root = root.resolve()
    try:
        rel_parts = target.absolute().relative_to(root.absolute()).parts
    except ValueError as exc:
        raise CheckpointIntegrityError("Checkpoint path escapes checkpoint store root") from exc
    cur = root.absolute()
    for part in rel_parts:
        if part in ("", ".", ".."):
            raise CheckpointIntegrityError("Path traversal segment rejected in checkpoint path")
        cur = cur / part
        if cur.is_symlink():
            raise CheckpointIntegrityError(f"Symlink component rejected in checkpoint path: {part}")
    if not target.resolve().is_relative_to(resolved_root):
        raise CheckpointIntegrityError("Resolved checkpoint path escapes checkpoint store root")


def _publish_dir_exclusive(source: Path, destination: Path, rel_files: list[str]) -> None:
    """Publish staged checkpoint directory atomically without replacing any existing directory."""
    try:
        rename_exclusive(source, destination)
        return
    except OSError as exc:
        unsupported = {errno.ENOTSUP, errno.EINVAL}
        if hasattr(errno, "ENOSYS"):
            unsupported.add(errno.ENOSYS)
        if exc.errno == errno.EEXIST:
            raise CheckpointIntegrityError(
                f"Checkpoint destination already exists: {destination.name}"
            ) from exc
        if exc.errno not in unsupported:
            raise CheckpointIntegrityError(
                f"Atomic checkpoint publication failed: {exc}"
            ) from exc

    # Fallback on filesystems without RENAME_EXCL/RENAME_NOREPLACE:
    # mkdir without exist_ok atomically claims destination; hard-linking manifest.json commits last.
    try:
        destination.mkdir(mode=0o700)
    except FileExistsError as exc:
        raise CheckpointIntegrityError(
            f"Checkpoint destination already exists: {destination.name}"
        ) from exc

    committed = False
    try:
        created_dirs: list[Path] = []
        for rel in sorted(rel_files):
            dst_file = destination / rel
            parent = dst_file.parent
            if not parent.exists():
                parent.mkdir(parents=True, mode=0o700, exist_ok=True)
                created_dirs.append(parent)
            os.rename(source / rel, dst_file)
        for directory in sorted(set(created_dirs), key=lambda p: len(p.parts), reverse=True):
            fsync_path(directory)
        fsync_path(destination)
        os.link(source / "manifest.json", destination / "manifest.json", follow_symlinks=False)
        committed = True
        fsync_path(destination)
    except OSError as exc:
        raise CheckpointIntegrityError(f"Checkpoint publication failed: {exc}") from exc
    finally:
        if not committed:
            shutil.rmtree(destination, ignore_errors=True)


def write_verified_checkpoint(
    destination: Path | str,
    files: Mapping[str, bytes | bytearray | memoryview | Path],
    *,
    kind: str,
    checkpoint_id: str,
    model_id: str,
    base_model: str,
    name: str,
    step: int,
    weight_version: int,
    metadata: Mapping[str, Any] | None = None,
    created_at: float | None = None,
    fsync: bool = True,
) -> dict[str, Any]:
    """Atomically write a checkpoint directory with SHA-256 ``manifest.json`` and ``manifest_sha256``.

    Stages all files in a private sibling directory (mode ``0700`` / ``0600``), computes
    lowercase 64-hex SHA-256 digests for every relative file path, writes ``manifest.json``
    with strict ``allow_nan=False`` JSON, and publishes atomically via ``rename_exclusive``.
    """
    valid_kind = _validate_kind(kind)
    if not is_safe_id(checkpoint_id):
        raise CheckpointIntegrityError(f"Unsafe checkpoint_id: {checkpoint_id!r}")
    if not isinstance(files, Mapping) or not files:
        raise CheckpointIntegrityError("Checkpoint must contain at least one payload file")

    dest = Path(destination).absolute()
    if dest.exists() or dest.is_symlink():
        raise CheckpointIntegrityError(f"Checkpoint destination already exists: {dest.name}")
    if dest.parent.is_symlink():
        raise CheckpointIntegrityError("Refusing to write checkpoint under a symlink parent")

    normalized_files: dict[str, bytes] = {}
    for raw_rel, payload in files.items():
        rel = _validate_rel_path(raw_rel)
        if rel in normalized_files:
            raise CheckpointIntegrityError(f"Duplicate checkpoint relative path: {rel!r}")
        if isinstance(payload, Path):
            normalized_files[rel] = _read_regular_file_nofollow(payload)
        elif isinstance(payload, (bytes, bytearray, memoryview)):
            normalized_files[rel] = bytes(payload)
        else:
            raise CheckpointIntegrityError(
                f"Checkpoint payload for {rel!r} must be bytes or Path, got {type(payload).__name__}"
            )

    # Disallow a relative path being both a file and a directory prefix.
    dir_prefixes: set[str] = set()
    for rel in normalized_files:
        parts = rel.split("/")
        for idx in range(1, len(parts)):
            dir_prefixes.add("/".join(parts[:idx]))
    conflict = dir_prefixes & set(normalized_files)
    if conflict:
        raise CheckpointIntegrityError(
            f"Checkpoint paths conflict as both file and directory: {sorted(conflict)}"
        )

    dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{dest.name}.tmp-", dir=dest.parent))
    os.chmod(staging, 0o700)
    try:
        file_digests: dict[str, str] = {}
        file_sizes: dict[str, int] = {}
        staged_dirs: set[Path] = {staging}
        for rel in sorted(normalized_files):
            member = staging / rel
            member.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            cur = member.parent
            while cur != staging:
                os.chmod(cur, 0o700)
                staged_dirs.add(cur)
                cur = cur.parent
            data = normalized_files[rel]
            fd = os.open(member, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                view = memoryview(data)
                written = 0
                while written < len(view):
                    written += os.write(fd, view[written:])
                if fsync:
                    os.fsync(fd)
            finally:
                os.close(fd)
            file_digests[rel] = bytes_sha256(data)
            file_sizes[rel] = len(data)

        manifest_body: dict[str, Any] = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "kind": valid_kind,
            "checkpoint_id": checkpoint_id,
            "uri": build_checkpoint_uri(valid_kind, checkpoint_id),
            "model_id": str(model_id),
            "base_model": str(base_model),
            "name": str(name),
            "step": int(step),
            "weight_version": int(weight_version),
            "created_at": float(time.time() if created_at is None else created_at),
            "files": file_digests,
            "file_sizes": file_sizes,
            "metadata": normalize_json_value(dict(metadata)) if metadata else {},
        }
        try:
            manifest_sha = canonical_digest(manifest_body)
            manifest = {**manifest_body, "manifest_sha256": manifest_sha}
            manifest_bytes = dump_strict_json(manifest, indent=2)
        except ServiceValidationError as exc:
            raise CheckpointIntegrityError(f"Checkpoint metadata is not finite JSON: {exc}") from exc

        manifest_path = staging / "manifest.json"
        fd = os.open(manifest_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.write(fd, manifest_bytes)
            if fsync:
                os.fsync(fd)
        finally:
            os.close(fd)

        if fsync:
            for directory in sorted(staged_dirs, key=lambda p: len(p.parts), reverse=True):
                fsync_path(directory)

        _publish_dir_exclusive(staging, dest, list(normalized_files))
        if fsync:
            fsync_path(dest.parent)
        return manifest
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


def verify_checkpoint_dir(
    checkpoint_dir: Path | str,
    *,
    expected_manifest_sha256: str | None = None,
    root_dir: Path | str | None = None,
    expected_kind: str | None = None,
) -> tuple[dict[str, Any], dict[str, bytes]]:
    """Fail-closed verification of a checkpoint directory BEFORE loading any weights.

    Checks:
    - Real directory (no symlink root or internal symlinks) and optional containment under ``root_dir``
    - Valid strict ``allow_nan=False`` ``manifest.json`` and verified ``manifest_sha256``
    - Exact file set equality (no missing files, no extra files, no extra directories)
    - Lowercase 64-hex SHA-256 (and byte length) of EVERY payload file opened with ``O_NOFOLLOW``

    Returns ``(manifest, verified_file_bytes)`` so callers deserialize strictly from verified bytes.
    """
    ckpt = Path(checkpoint_dir)
    if root_dir is not None:
        _check_no_symlink_components(Path(root_dir), ckpt)
    if ckpt.is_symlink() or not ckpt.is_dir():
        raise CheckpointIntegrityError(
            f"Checkpoint path must be a real directory (not a symlink): {ckpt.name}"
        )

    manifest_path = ckpt / "manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise CheckpointIntegrityError("Checkpoint is missing regular manifest.json")
    raw_manifest = _read_regular_file_nofollow(manifest_path)
    try:
        manifest = parse_strict_json(raw_manifest)
    except ServiceValidationError as exc:
        raise CheckpointIntegrityError(f"Malformed checkpoint manifest.json: {exc}") from exc
    if not isinstance(manifest, dict):
        raise CheckpointIntegrityError("Checkpoint manifest.json must be a JSON object")

    if manifest.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise CheckpointIntegrityError(
            f"Unsupported checkpoint schema_version: {manifest.get('schema_version')!r}"
        )
    kind = _validate_kind(manifest.get("kind"))
    if expected_kind is not None and kind != _validate_kind(expected_kind):
        raise CheckpointIntegrityError(
            f"Checkpoint kind mismatch: expected {expected_kind!r}, got {kind!r}"
        )

    # Validate required manifest identity fields and match against directory name & URI.
    ckpt_id = manifest.get("checkpoint_id")
    if not is_safe_id(ckpt_id):
        raise CheckpointIntegrityError("Checkpoint manifest missing valid checkpoint_id")
    if ckpt_id != ckpt.name:
        raise CheckpointIntegrityError(
            f"Checkpoint directory name {ckpt.name!r} != manifest checkpoint_id {ckpt_id!r}"
        )
    expected_uri = build_checkpoint_uri(kind, ckpt_id)
    declared_uri = manifest.get("uri")
    if declared_uri != expected_uri:
        raise CheckpointIntegrityError(
            f"Checkpoint manifest uri {declared_uri!r} != expected {expected_uri!r}"
        )
    for req_str in ("model_id", "base_model", "name"):
        val = manifest.get(req_str)
        if not isinstance(val, str) or not val.strip():
            raise CheckpointIntegrityError(f"Checkpoint manifest missing valid {req_str!r}")
    for req_int in ("step", "weight_version"):
        val = manifest.get(req_int)
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            raise CheckpointIntegrityError(f"Checkpoint manifest missing valid {req_int!r}")
    created_at = manifest.get("created_at")
    if isinstance(created_at, bool) or not isinstance(created_at, (int, float)):
        raise CheckpointIntegrityError("Checkpoint manifest missing valid 'created_at'")

    declared_manifest_sha = manifest.get("manifest_sha256")
    if not is_sha256_hex(declared_manifest_sha):
        raise CheckpointIntegrityError("Checkpoint manifest_sha256 must be 64-hex SHA-256")
    body_without_sha = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    try:
        computed_manifest_sha = canonical_digest(body_without_sha)
    except ServiceValidationError as exc:
        raise CheckpointIntegrityError(f"Invalid checkpoint manifest contents: {exc}") from exc
    if not hmac.compare_digest(declared_manifest_sha, computed_manifest_sha):
        raise CheckpointIntegrityError(
            "Checkpoint manifest_sha256 verification failed: "
            f"expected {computed_manifest_sha}, got {declared_manifest_sha}"
        )
    if expected_manifest_sha256 is not None:
        if not is_sha256_hex(expected_manifest_sha256):
            raise CheckpointIntegrityError("expected_manifest_sha256 must be 64-hex SHA-256")
        if not hmac.compare_digest(declared_manifest_sha, expected_manifest_sha256):
            raise CheckpointIntegrityError(
                "Checkpoint manifest_sha256 does not match caller expectation"
            )

    raw_files = manifest.get("files")
    if not isinstance(raw_files, dict) or not raw_files:
        raise CheckpointIntegrityError("Checkpoint manifest.files must be a non-empty mapping")

    expected_files: dict[str, str] = {}
    expected_dirs: set[str] = set()
    for raw_rel, expected_sha in raw_files.items():
        rel = _validate_rel_path(raw_rel)
        if not is_sha256_hex(expected_sha):
            raise CheckpointIntegrityError(
                f"Checkpoint manifest digest for {rel!r} is not a 64-hex SHA-256"
            )
        expected_files[rel] = expected_sha
        parts = rel.split("/")
        for idx in range(1, len(parts)):
            expected_dirs.add("/".join(parts[:idx]))

    raw_sizes = manifest.get("file_sizes")
    expected_sizes: dict[str, int] | None = None
    if raw_sizes is not None:
        if not isinstance(raw_sizes, dict) or set(raw_sizes) != set(expected_files):
            raise CheckpointIntegrityError(
                "Checkpoint manifest.file_sizes keys do not match manifest.files"
            )
        expected_sizes = {}
        for rel, size_val in raw_sizes.items():
            if isinstance(size_val, bool) or not isinstance(size_val, int) or size_val < 0:
                raise CheckpointIntegrityError(f"Invalid manifest file size for {rel!r}")
            expected_sizes[rel] = size_val

    # Traverse the entire checkpoint tree without following symlinks and enforce exact file set.
    actual_files: set[str] = set()
    actual_dirs: set[str] = set()
    stack: list[tuple[Path, str]] = [(ckpt, "")]
    while stack:
        current_dir, prefix = stack.pop()
        try:
            with os.scandir(current_dir) as it:
                entries = list(it)
        except OSError as exc:
            raise CheckpointIntegrityError(f"Cannot scan checkpoint directory: {exc}") from exc
        for entry in entries:
            rel = f"{prefix}/{entry.name}" if prefix else entry.name
            try:
                st = entry.stat(follow_symlinks=False)
            except OSError as exc:
                raise CheckpointIntegrityError(f"Cannot stat checkpoint entry {rel!r}: {exc}") from exc
            if stat.S_ISLNK(st.st_mode):
                raise CheckpointIntegrityError(f"Symlink entry rejected in checkpoint: {rel!r}")
            if stat.S_ISDIR(st.st_mode):
                actual_dirs.add(rel)
                stack.append((Path(entry.path), rel))
            elif stat.S_ISREG(st.st_mode):
                actual_files.add(rel)
            else:
                raise CheckpointIntegrityError(f"Non-regular file rejected in checkpoint: {rel!r}")

    expected_all_files = set(expected_files) | {"manifest.json"}
    missing = expected_all_files - actual_files
    if missing:
        raise CheckpointIntegrityError(f"Checkpoint missing expected files: {sorted(missing)}")
    extra = actual_files - expected_all_files
    if extra:
        raise CheckpointIntegrityError(f"Checkpoint contains unexpected extra files: {sorted(extra)}")
    extra_dirs = actual_dirs - expected_dirs
    if extra_dirs:
        raise CheckpointIntegrityError(
            f"Checkpoint contains unexpected directories: {sorted(extra_dirs)}"
        )

    contents: dict[str, bytes] = {}
    for rel in sorted(expected_files):
        data = _read_regular_file_nofollow(ckpt / rel)
        if expected_sizes is not None and len(data) != expected_sizes[rel]:
            raise CheckpointIntegrityError(
                f"Checkpoint file size mismatch for {rel!r}: "
                f"expected {expected_sizes[rel]}, got {len(data)}"
            )
        actual_sha = bytes_sha256(data)
        if not hmac.compare_digest(actual_sha, expected_files[rel]):
            raise CheckpointIntegrityError(
                f"Checkpoint SHA-256 integrity mismatch for {rel!r}: "
                f"expected {expected_files[rel]}, got {actual_sha}"
            )
        contents[rel] = data

    return manifest, contents


class CheckpointStore:
    """Thread-safe verified ``state`` and ``sampler_weights`` checkpoint store."""

    def __init__(self, root_dir: Path | str) -> None:
        root = Path(root_dir).absolute()
        if root.is_symlink():
            raise CheckpointIntegrityError("CheckpointStore root_dir cannot be a symlink")
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        for kind in VALID_CHECKPOINT_KINDS:
            sub = root / kind
            if sub.is_symlink():
                raise CheckpointIntegrityError(
                    f"CheckpointStore subdirectory cannot be a symlink: {kind}"
                )
            sub.mkdir(mode=0o700, exist_ok=True)
        self.root_dir: Path = root
        self._lock = threading.RLock()

    def allocate_checkpoint_id(self, name: str, step: int | None = None) -> str:
        """Create a collision-free safe checkpoint identifier from ``name`` and optional ``step``."""
        slug = _SLUG_RE.sub("_", str(name).strip()).strip(".")[:48] or "ckpt"
        suffix = uuid.uuid4().hex[:8]
        candidate = f"{slug}-s{int(step)}-{suffix}" if step is not None else f"{slug}-{suffix}"
        if not is_safe_id(candidate):
            candidate = (
                f"ckpt-s{int(step)}-{uuid.uuid4().hex[:12]}"
                if step is not None
                else f"ckpt-{uuid.uuid4().hex[:12]}"
            )
        return candidate

    def checkpoint_dir(self, kind: str, checkpoint_id: str) -> Path:
        """Resolve and validate ``root_dir / kind / checkpoint_id`` without path traversal."""
        valid_kind = _validate_kind(kind)
        if not is_safe_id(checkpoint_id):
            raise CheckpointIntegrityError(f"Unsafe checkpoint_id: {checkpoint_id!r}")
        target = self.root_dir / valid_kind / checkpoint_id
        _check_no_symlink_components(self.root_dir, target)
        return target

    def manifest_to_info(
        self,
        manifest: Mapping[str, Any],
        *,
        checkpoint_path: Path | None = None,
    ) -> CheckpointInfo:
        kind = _validate_kind(manifest["kind"])
        ckpt_id = str(manifest["checkpoint_id"])
        uri = str(manifest.get("uri") or build_checkpoint_uri(kind, ckpt_id))
        rel_path: str | None = None
        if checkpoint_path is not None:
            try:
                rel_path = checkpoint_path.resolve().relative_to(self.root_dir.resolve()).as_posix()
            except ValueError:
                rel_path = checkpoint_path.name
        return CheckpointInfo(
            checkpoint_id=ckpt_id,
            uri=uri,
            kind=kind,  # type: ignore[arg-type]
            model_id=str(manifest["model_id"]),
            base_model=str(manifest["base_model"]),
            name=str(manifest["name"]),
            step=int(manifest["step"]),
            weight_version=int(manifest["weight_version"]),
            manifest_sha256=str(manifest["manifest_sha256"]),
            created_at=float(manifest["created_at"]),
            path=rel_path,
            files=dict(manifest["files"]),
            metadata=dict(manifest.get("metadata") or {}),
        )

    def save_checkpoint(
        self,
        *,
        kind: str,
        files: Mapping[str, bytes | bytearray | memoryview | Path],
        model_id: str,
        base_model: str,
        name: str,
        step: int,
        weight_version: int,
        checkpoint_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> CheckpointInfo:
        with self._lock:
            ckpt_id = checkpoint_id or self.allocate_checkpoint_id(name, step)
            dest = self.checkpoint_dir(kind, ckpt_id)
            manifest = write_verified_checkpoint(
                dest,
                files,
                kind=kind,
                checkpoint_id=ckpt_id,
                model_id=model_id,
                base_model=base_model,
                name=name,
                step=step,
                weight_version=weight_version,
                metadata=metadata,
            )
            return self.manifest_to_info(manifest, checkpoint_path=dest)

    def register_verified_dir(
        self,
        kind: str,
        checkpoint_id: str,
        checkpoint_dir: Path | str,
    ) -> CheckpointInfo:
        """Verify an engine-written checkpoint directory and return its :class:`CheckpointInfo`."""
        with self._lock:
            expected_dir = self.checkpoint_dir(kind, checkpoint_id)
            actual_dir = Path(checkpoint_dir).absolute()
            if actual_dir != expected_dir:
                raise CheckpointIntegrityError(
                    "Engine checkpoint directory does not match allocated store path"
                )
            manifest, _ = verify_checkpoint_dir(
                actual_dir,
                root_dir=self.root_dir,
                expected_kind=kind,
            )
            return self.manifest_to_info(manifest, checkpoint_path=actual_dir)

    def resolve_uri(
        self,
        uri_or_id: str,
        *,
        expected_kind: str | None = None,
    ) -> tuple[str, str, Path]:
        """Resolve an ``nlop://`` checkpoint URI or safe ``checkpoint_id`` strictly inside root."""
        if not isinstance(uri_or_id, str) or not uri_or_id.strip():
            raise CheckpointIntegrityError("Checkpoint URI/ID must be a non-empty string")
        cleaned = uri_or_id.strip()
        if cleaned.startswith(CHECKPOINT_URI_PREFIX):
            kind, ckpt_id = parse_checkpoint_uri(cleaned)
            if expected_kind is not None and kind != _validate_kind(expected_kind):
                raise CheckpointIntegrityError(
                    f"Expected checkpoint kind {expected_kind!r}, got {kind!r}"
                )
            target = self.checkpoint_dir(kind, ckpt_id)
            return kind, ckpt_id, target

        if not is_safe_id(cleaned):
            raise CheckpointIntegrityError(
                f"Rejected unsafe checkpoint reference (path traversal or invalid URI): {cleaned!r}"
            )
        if expected_kind is not None:
            kind = _validate_kind(expected_kind)
            return kind, cleaned, self.checkpoint_dir(kind, cleaned)

        matches: list[tuple[str, Path]] = []
        for kind in VALID_CHECKPOINT_KINDS:
            candidate = self.checkpoint_dir(kind, cleaned)
            if candidate.exists() or candidate.is_symlink():
                matches.append((kind, candidate))
        if len(matches) == 1:
            return matches[0][0], cleaned, matches[0][1]
        if len(matches) > 1:
            raise CheckpointIntegrityError(
                f"Ambiguous checkpoint_id {cleaned!r}; pass full nlop:// URI"
            )
        raise CheckpointIntegrityError(f"Checkpoint not found: {cleaned!r}")

    def verify_and_load(
        self,
        uri_or_id: str,
        *,
        expected_kind: str | None = None,
        expected_manifest_sha256: str | None = None,
    ) -> tuple[CheckpointInfo, dict[str, bytes], Path]:
        """Resolve, strictly verify SHA-256 of EVERY file, and return ``(info, contents, dir)``."""
        with self._lock:
            kind, _ckpt_id, ckpt_dir = self.resolve_uri(uri_or_id, expected_kind=expected_kind)
            manifest, contents = verify_checkpoint_dir(
                ckpt_dir,
                expected_manifest_sha256=expected_manifest_sha256,
                root_dir=self.root_dir,
                expected_kind=kind,
            )
            return self.manifest_to_info(manifest, checkpoint_path=ckpt_dir), contents, ckpt_dir

    def get_checkpoint(
        self,
        uri_or_id: str,
        *,
        kind: str | None = None,
        verify: bool = True,
    ) -> CheckpointInfo:
        with self._lock:
            resolved_kind, _ckpt_id, ckpt_dir = self.resolve_uri(uri_or_id, expected_kind=kind)
            if not ckpt_dir.exists() and not ckpt_dir.is_symlink():
                raise KeyError(f"Checkpoint not found: {uri_or_id!r}")
            if verify:
                manifest, _ = verify_checkpoint_dir(
                    ckpt_dir, root_dir=self.root_dir, expected_kind=resolved_kind
                )
            else:
                _check_no_symlink_components(self.root_dir, ckpt_dir)
                manifest = parse_strict_json(_read_regular_file_nofollow(ckpt_dir / "manifest.json"))
            return self.manifest_to_info(manifest, checkpoint_path=ckpt_dir)

    def list_checkpoints(
        self,
        *,
        kind: str | None = None,
        model_id: str | None = None,
    ) -> list[CheckpointInfo]:
        kinds = (_validate_kind(kind),) if kind is not None else VALID_CHECKPOINT_KINDS
        items: list[CheckpointInfo] = []
        with self._lock:
            for k in kinds:
                sub = self.root_dir / k
                if not sub.is_dir() or sub.is_symlink():
                    continue
                for child in sorted(sub.iterdir()):
                    if child.name.startswith(".") or child.is_symlink() or not child.is_dir():
                        continue
                    manifest_file = child / "manifest.json"
                    if not manifest_file.is_file() or manifest_file.is_symlink():
                        continue
                    try:
                        manifest, _ = verify_checkpoint_dir(
                            child, root_dir=self.root_dir, expected_kind=k
                        )
                        info = self.manifest_to_info(manifest, checkpoint_path=child)
                    except (
                        CheckpointIntegrityError,
                        ServiceValidationError,
                        KeyError,
                        TypeError,
                        ValueError,
                        OSError,
                    ):
                        continue
                    if model_id is not None and info.model_id != model_id:
                        continue
                    items.append(info)
        items.sort(key=lambda info: (info.created_at, info.checkpoint_id))
        return items
