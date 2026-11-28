"""Pure-stdlib telemetry, canonical JSON, atomic I/O, and optional W&B logging."""

from __future__ import annotations

import ctypes
import enum
import errno
import inspect
import json
import math
import os
import sys
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def fsync_path(path: Path) -> None:
    """Flush file or directory descriptor metadata to disk."""
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def rename_exclusive(source: Path, destination: Path) -> None:
    """Publish a file or directory atomically without replacing an existing destination."""
    library = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        if not hasattr(library, "renamex_np"):
            raise OSError(errno.ENOTSUP, "Exclusive atomic directory rename is unavailable")
        function = library.renamex_np
        function.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        arguments: tuple[Any, ...] = (
            os.fsencode(source),
            os.fsencode(destination),
            0x4,  # RENAME_EXCL
        )
    elif sys.platform.startswith("linux") and hasattr(library, "renameat2"):
        function = library.renameat2
        function.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        arguments = (
            -100,
            os.fsencode(source),
            -100,
            os.fsencode(destination),
            1,
        )  # RENAME_NOREPLACE
    else:
        raise OSError(errno.ENOTSUP, "Exclusive atomic directory rename is unavailable")
    function.restype = ctypes.c_int
    if function(*arguments) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(destination))


def normalize_json_value(value: Any, *, max_depth: int = 256) -> Any:
    """Iteratively normalize Python values into deterministic JSON-compatible structures."""
    if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 1:
        raise ValueError("max_depth must be a positive integer")

    root_box: list[Any] = [None]

    def _assign(target: Any, key_or_idx: Any, val: Any) -> None:
        if target is root_box:
            root_box[0] = val
        else:
            target[key_or_idx] = val

    stack: list[tuple[Any, Any, Any, int]] = [(root_box, 0, value, 0)]
    post: list[tuple[Any, Any, list[Any]]] = []

    while stack:
        target, key_or_idx, cur, depth = stack.pop()
        while isinstance(cur, enum.Enum):
            cur = cur.value
        if isinstance(cur, Path):
            _assign(target, key_or_idx, str(cur))
        elif isinstance(cur, Mapping):
            if depth >= max_depth:
                raise ValueError(f"JSON value nesting exceeds maximum depth ({max_depth})")
            out_dict: dict[str, Any] = {}
            _assign(target, key_or_idx, out_dict)
            for k, v in reversed(list(cur.items())):
                stack.append((out_dict, str(k), v, depth + 1))
        elif isinstance(cur, set):
            if depth >= max_depth:
                raise ValueError(f"JSON value nesting exceeds maximum depth ({max_depth})")
            items = list(cur)
            tmp_list: list[Any] = [None] * len(items)
            post.append((target, key_or_idx, tmp_list))
            for idx in range(len(items) - 1, -1, -1):
                stack.append((tmp_list, idx, items[idx], depth + 1))
        elif isinstance(cur, (tuple, list)):
            if depth >= max_depth:
                raise ValueError(f"JSON value nesting exceeds maximum depth ({max_depth})")
            out_list: list[Any] = [None] * len(cur)
            _assign(target, key_or_idx, out_list)
            for idx in range(len(cur) - 1, -1, -1):
                stack.append((out_list, idx, cur[idx], depth + 1))
        else:
            _assign(target, key_or_idx, cur)

    for target, key_or_idx, tmp_list in reversed(post):
        _assign(target, key_or_idx, sorted(tmp_list))

    return root_box[0]


def tuple_tree(value: Any) -> Any:
    """Recursively convert lists into tuples for immutable RNG/structure comparison."""
    return tuple(tuple_tree(item) for item in value) if isinstance(value, list) else value


def json_bytes(
    value: Any,
    *,
    sort_keys: bool = True,
    indent: int | None = 2,
    error_cls: type[Exception] = ValueError,
) -> bytes:
    """Serialize ``value`` as finite canonical UTF-8 JSON bytes ending with a newline."""
    try:
        rendered = json.dumps(
            normalize_json_value(value),
            sort_keys=sort_keys,
            indent=indent,
            allow_nan=False,
        )
        return (rendered + "\n").encode("utf-8")
    except (ValueError, TypeError, RecursionError) as exc:
        raise error_cls(f"Metadata must be finite JSON data: {exc}") from exc


def json_object(
    content: bytes | str,
    label: str = "json",
    *,
    error_cls: type[Exception] = ValueError,
) -> dict[str, Any]:
    """Parse ``content`` as a finite JSON object."""
    try:
        raw_text = content.decode("utf-8") if isinstance(content, (bytes, bytearray)) else content
        value = json.loads(raw_text)
    except (ValueError, UnicodeError) as exc:
        raise error_cls(f"Invalid JSON ({label}): {exc}") from exc
    if not isinstance(value, dict):
        raise error_cls(f"Expected JSON object in {label}")
    json_bytes(value, error_cls=error_cls)
    return value


def atomic_write_bytes(
    path: str | Path,
    data: bytes,
    *,
    mode: int | None = None,
    fsync: bool = False,
) -> Path:
    """Atomically write ``data`` to ``path`` via a private sibling temporary file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".{target.name}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        with tmp_path.open("wb") as handle:
            handle.write(data)
            handle.flush()
            if fsync:
                os.fsync(handle.fileno())
        if mode is not None:
            os.chmod(tmp_path, mode)
        tmp_path.replace(target)
        if fsync:
            fsync_path(target.parent)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return target


def atomic_write_json(
    path: str | Path,
    doc: Any,
    *,
    indent: int | None = 2,
    sort_keys: bool = True,
    fsync: bool = False,
) -> Path:
    """Atomically write finite canonical JSON to ``path``."""
    data = json_bytes(doc, sort_keys=sort_keys, indent=indent)
    return atomic_write_bytes(path, data, fsync=fsync)


def append_jsonl(
    path: str | Path,
    record: Mapping[str, Any],
    *,
    fsync: bool = False,
) -> Path:
    """Append one finite JSON record line to ``path``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(normalize_json_value(dict(record)), sort_keys=True, allow_nan=False) + "\n"
    with target.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        if fsync:
            os.fsync(handle.fileno())
    return target


def sanitize_metrics(metrics: Mapping[str, Any]) -> dict[str, int | float]:
    """Keep only finite non-boolean numeric scalars from ``metrics``."""
    cleaned: dict[str, int | float] = {}
    for key, value in metrics.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if math.isfinite(float(value)):
            cleaned[str(key)] = value
    return cleaned


@dataclass
class OptionalWandbLogger:
    """Opt-in W&B logger that never imports ``wandb`` unless ``project`` is set."""

    run: Any = None
    disabled_reason: str | None = None

    @classmethod
    def create(
        cls,
        *,
        project: str | None,
        entity: str | None = None,
        name: str,
        config: Mapping[str, Any],
        mode: str | None = None,
        dir: str | Path | None = None,
        save_code: bool = False,
    ) -> OptionalWandbLogger:
        if not project or not str(project).strip():
            return cls(run=None)
        try:
            os.environ.setdefault("WANDB_DISABLE_CODE", "true")
            os.environ.setdefault("WANDB_DISABLE_GIT", "true")
            import wandb

            init_kwargs: dict[str, Any] = {
                "project": str(project).strip(),
                "name": name,
                "config": dict(config),
            }
            if entity and str(entity).strip():
                init_kwargs["entity"] = str(entity).strip()
            if mode is not None and str(mode).strip():
                init_kwargs["mode"] = str(mode).strip()
            if dir is not None:
                init_kwargs["dir"] = str(dir)

            init_fn = wandb.init
            try:
                sig = inspect.signature(init_fn)
                accepts_kwargs = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                )
                if accepts_kwargs or "save_code" in sig.parameters:
                    init_kwargs["save_code"] = bool(save_code)
            except (TypeError, ValueError):
                pass

            return cls(run=init_fn(**init_kwargs))
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            print(
                json.dumps({"event": "wandb_disabled", "reason": reason}),
                file=sys.stderr,
                flush=True,
            )
            return cls(run=None, disabled_reason=reason)

    @property
    def enabled(self) -> bool:
        return self.run is not None

    @property
    def run_info(self) -> dict[str, Any] | None:
        if self.run is None:
            return None
        return {
            "id": str(getattr(self.run, "id", "")),
            "url": str(getattr(self.run, "url", "")),
        }

    def log(self, metrics: Mapping[str, Any], *, step: int) -> None:
        if self.run is None:
            return
        numeric = sanitize_metrics(metrics)
        try:
            self.run.log(numeric, step=step)
        except Exception as exc:
            print(
                json.dumps(
                    {
                        "event": "wandb_log_warning",
                        "step": step,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                ),
                file=sys.stderr,
                flush=True,
            )

    def finish(self) -> None:
        if self.run is not None:
            try:
                self.run.finish()
            except Exception as exc:
                print(
                    json.dumps(
                        {
                            "event": "wandb_finish_warning",
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    ),
                    file=sys.stderr,
                    flush=True,
                )
            finally:
                self.run = None
