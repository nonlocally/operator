"""Isolated subprocess execution boundary for untrusted model-generated Python code."""

from __future__ import annotations

import ast
import json
import os
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_ALLOWED_MODULES: frozenset[str] = frozenset(
    {
        "array",
        "bisect",
        "cmath",
        "collections",
        "copy",
        "dataclasses",
        "decimal",
        "enum",
        "fractions",
        "functools",
        "heapq",
        "itertools",
        "json",
        "math",
        "random",
        "re",
        "statistics",
        "string",
        "typing",
    }
)

FORBIDDEN_MODULES: frozenset[str] = frozenset(
    {
        "asyncio",
        "builtins",
        "code",
        "codeop",
        "concurrent",
        "ctypes",
        "fcntl",
        "ftplib",
        "gc",
        "http",
        "importlib",
        "inspect",
        "io",
        "marshal",
        "mmap",
        "multiprocessing",
        "nt",
        "os",
        "pathlib",
        "pickle",
        "posix",
        "pty",
        "resource",
        "shutil",
        "signal",
        "smtplib",
        "socket",
        "ssl",
        "subprocess",
        "sys",
        "tempfile",
        "threading",
        "urllib",
        "webbrowser",
    }
)

FORBIDDEN_BUILTINS: frozenset[str] = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "delattr",
        "dir",
        "eval",
        "exec",
        "getattr",
        "globals",
        "input",
        "locals",
        "memoryview",
        "open",
        "setattr",
        "vars",
    }
)

FORBIDDEN_NAMES: frozenset[str] = frozenset(
    {
        "attrgetter",
        "methodcaller",
    }
)

FORBIDDEN_ATTRIBUTES: frozenset[str] = frozenset(
    {
        "ag_await",
        "ag_code",
        "ag_frame",
        "attrgetter",
        "builtins",
        "cell_contents",
        "cr_await",
        "cr_code",
        "cr_frame",
        "f_back",
        "f_builtins",
        "f_code",
        "f_globals",
        "f_locals",
        "func_closure",
        "func_code",
        "func_globals",
        "gi_code",
        "gi_frame",
        "gi_yieldfrom",
        "im_func",
        "im_self",
        "importlib",
        "io",
        "methodcaller",
        "modules",
        "mro",
        "nt",
        "os",
        "posix",
        "subclasses",
        "subprocess",
        "sys",
        "tb_frame",
        "tb_next",
    }
)


class SandboxInfraFault(RuntimeError):
    """Sandbox harness, OS resource, container, or protocol fault (never 0.0 reward)."""

    def __init__(
        self,
        kind: str = "sandbox_infra",
        details: Mapping[str, Any] | None = None,
        message: str | None = None,
    ) -> None:
        self.kind = str(kind)
        self.details = dict(details or {})
        super().__init__(message or f"{self.kind}: {self.details}")


@dataclass(frozen=True)
class SandboxConfig:
    """Isolation limits and runtime options for :func:`run_in_sandbox`."""

    timeout_seconds: float = 5.0
    cpu_seconds: int = 5
    memory_bytes: int = 512 * 1024 * 1024
    max_file_bytes: int = 1024 * 1024
    max_open_files: int = 64
    max_output_bytes: int = 65536
    python_executable: str = sys.executable
    allowed_modules: frozenset[str] = DEFAULT_ALLOWED_MODULES
    partial_credit: bool = False
    container_wrapper: Callable[[list[str], Path], Sequence[str]] | None = None
    temp_root: Path | None = None


@dataclass(frozen=True)
class SandboxResult:
    """Outcome of evaluating one candidate inside the sandbox boundary."""

    status: str
    attribution: str
    reward: float
    passed: bool
    passed_tests: int
    total_tests: int
    violations: tuple[str, ...] = ()
    error: str | None = None
    stdout: str = ""
    stderr: str = ""
    latency_seconds: float = 0.0
    isolation_meta: dict[str, Any] = field(default_factory=dict)


def make_container_wrapper(
    container_cmd: str,
) -> Callable[[list[str], Path], list[str]]:
    """Build a ``container_wrapper`` from a shell-split command prefix (e.g. ``docker run ...``)."""
    prefix = shlex.split(container_cmd)
    if not prefix:
        raise ValueError("container_cmd must not be empty")

    def _wrap(cmd: list[str], _workdir: Path) -> list[str]:
        return [*prefix, *cmd]

    return _wrap


def _is_forbidden_attr_name(attr: str) -> bool:
    return attr.startswith("_") or attr in FORBIDDEN_ATTRIBUTES


def _is_super_init_attr(node: ast.Attribute) -> bool:
    return (
        node.attr == "__init__"
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "super"
    )


def check_ast_safety(
    code: str,
    *,
    allowed_modules: frozenset[str] = DEFAULT_ALLOWED_MODULES,
) -> tuple[str | None, tuple[str, ...]]:
    """Parse ``code`` and enforce import, builtin, pattern-match, and attribute boundaries."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError) as exc:
        return f"{type(exc).__name__}: {exc}", ()

    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                root = parts[0]
                if (
                    root in FORBIDDEN_MODULES
                    or root not in allowed_modules
                    or any(
                        _is_forbidden_attr_name(part)
                        or part in FORBIDDEN_MODULES
                        or part in FORBIDDEN_NAMES
                        or part in FORBIDDEN_BUILTINS
                        for part in parts[1:]
                    )
                ):
                    violations.append(f"forbidden import: {alias.name}")
                if alias.asname and (
                    _is_forbidden_attr_name(alias.asname)
                    or alias.asname in FORBIDDEN_BUILTINS
                    or alias.asname in FORBIDDEN_NAMES
                ):
                    violations.append(f"forbidden import alias: {alias.asname}")
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0 or not node.module:
                violations.append("relative import rejected")
            else:
                parts = node.module.split(".")
                root = parts[0]
                if (
                    root in FORBIDDEN_MODULES
                    or root not in allowed_modules
                    or any(
                        _is_forbidden_attr_name(part)
                        or part in FORBIDDEN_MODULES
                        or part in FORBIDDEN_NAMES
                        or part in FORBIDDEN_BUILTINS
                        for part in parts[1:]
                    )
                ):
                    violations.append(f"forbidden import: {node.module}")
                for alias in node.names:
                    imported = alias.name
                    if imported != "*" and (
                        _is_forbidden_attr_name(imported)
                        or imported in FORBIDDEN_MODULES
                        or imported in FORBIDDEN_NAMES
                        or imported in FORBIDDEN_BUILTINS
                    ):
                        violations.append(f"forbidden import: {node.module}.{imported}")
                    if alias.asname and (
                        _is_forbidden_attr_name(alias.asname)
                        or alias.asname in FORBIDDEN_BUILTINS
                        or alias.asname in FORBIDDEN_NAMES
                    ):
                        violations.append(f"forbidden import alias: {alias.asname}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in FORBIDDEN_BUILTINS or node.func.id in FORBIDDEN_NAMES:
                violations.append(f"forbidden builtin call: {node.func.id}")
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id in FORBIDDEN_BUILTINS or node.id in FORBIDDEN_NAMES:
                violations.append(f"forbidden builtin reference: {node.id}")
        elif isinstance(node, ast.Attribute):
            if _is_forbidden_attr_name(node.attr) and not _is_super_init_attr(node):
                if node.attr.startswith("__") and node.attr.endswith("__"):
                    violations.append(f"forbidden dunder attribute: {node.attr}")
                elif node.attr.startswith("_"):
                    violations.append(f"forbidden private attribute: {node.attr}")
                else:
                    violations.append(f"forbidden introspection attribute: {node.attr}")
        elif isinstance(node, ast.MatchClass):
            for attr in node.kwd_attrs:
                if (
                    _is_forbidden_attr_name(attr)
                    or attr in FORBIDDEN_BUILTINS
                    or attr in FORBIDDEN_NAMES
                ):
                    violations.append(f"forbidden pattern attribute: {attr}")
        elif isinstance(node, ast.MatchMapping):
            if node.rest and (
                _is_forbidden_attr_name(node.rest)
                or node.rest in FORBIDDEN_BUILTINS
                or node.rest in FORBIDDEN_NAMES
            ):
                violations.append(f"forbidden pattern binding: {node.rest}")
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)):
            if node.name and (
                _is_forbidden_attr_name(node.name)
                or node.name in FORBIDDEN_BUILTINS
                or node.name in FORBIDDEN_NAMES
            ):
                violations.append(f"forbidden pattern binding: {node.name}")

    deduped = tuple(dict.fromkeys(violations))
    return None, deduped


def build_scrubbed_env(workdir: Path) -> dict[str, str]:
    """Construct a minimal scrubbed environment without copying parent ``os.environ``."""
    return {
        "PATH": "/usr/bin:/bin",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "HOME": str(workdir),
        "TMPDIR": str(workdir),
    }


_HARNESS_SOURCE = """\
def _exec_isolated(code_str, filename, namespace, compile_fn, exec_fn):
    exec_fn(compile_fn(code_str, filename, "exec"), namespace, namespace)


def _main():
    from pathlib import Path as _Path

    workdir = _Path(__file__).resolve().parent
    exec_isolated = _exec_isolated
    globals().clear()
    import builtins as _builtins
    import contextlib as _contextlib
    import io as _io
    import json as _json
    import os as _os
    import resource as _resource
    import sys as _sys
    import types as _types

    payload = _json.loads((workdir / "__payload.json").read_text(encoding="utf-8"))

    def _apply_rlimit(res, soft):
        _cur, hard = _resource.getrlimit(res)
        target = soft if hard == _resource.RLIM_INFINITY else min(soft, hard)
        _resource.setrlimit(res, (target, hard))

    def _write_json(name, obj):
        data = _json.dumps(obj, sort_keys=True).encode("utf-8")
        fd = _os.open(
            _builtins.str(workdir / name),
            _os.O_WRONLY | _os.O_CREAT | _os.O_TRUNC,
            0o600,
        )
        try:
            written = 0
            while written < _builtins.len(data):
                written += _os.write(fd, data[written:])
        finally:
            _os.close(fd)

    memory_rlimit_applied = False
    try:
        _apply_rlimit(_resource.RLIMIT_CPU, int(payload["cpu_seconds"]))
        _apply_rlimit(_resource.RLIMIT_FSIZE, int(payload["max_file_bytes"]))
        _apply_rlimit(_resource.RLIMIT_NOFILE, int(payload["max_open_files"]))
        _apply_rlimit(_resource.RLIMIT_CORE, 0)
        try:
            _apply_rlimit(_resource.RLIMIT_AS, int(payload["memory_bytes"]))
            memory_rlimit_applied = True
        except (ValueError, OSError):
            if _sys.platform != "darwin":
                raise
    except BaseException as exc:
        _write_json(
            "__result.json",
            {"phase": "infra", "error": f"{type(exc).__name__}: {exc}"},
        )
        _sys.exit(70)

    _write_json(
        "__started.json",
        {"started": True, "memory_rlimit_applied": memory_rlimit_applied},
    )

    def _blocked_open(*_args, **_kwargs):
        raise PermissionError("open() is disabled in sandbox")

    _builtins.open = _blocked_open

    allowed_modules = frozenset(payload.get("allowed_modules", ()))
    forbidden_modules = frozenset(payload.get("forbidden_modules", ()))
    forbidden_attrs = frozenset(payload.get("forbidden_attrs", ()))
    forbidden_names = frozenset(payload.get("forbidden_names", ()))
    _blocked_attr_names = (
        forbidden_attrs
        | forbidden_modules
        | forbidden_names
        | frozenset({"sys", "os", "io", "builtins", "attrgetter", "methodcaller"})
    )
    raw_import = _builtins.__import__
    _ImportError = _builtins.ImportError
    _isinstance = _builtins.isinstance
    _str = _builtins.str
    _compile = _builtins.compile
    _exec = _builtins.exec
    _getattr = _builtins.getattr
    _setattr = _builtins.setattr
    _vars = _builtins.vars
    _id = _builtins.id
    _ModuleType = _types.ModuleType

    def _sanitize_module(mod, seen=None):
        if seen is None:
            seen = {}
        mod_id = _id(mod)
        if mod_id in seen:
            return seen[mod_id]
        mod_name = _getattr(mod, "__name__", "")
        proxy = _ModuleType(mod_name)
        seen[mod_id] = proxy
        for k, v in _vars(mod).items():
            if k == "__name__":
                proxy.__name__ = v
                continue
            if k.startswith("_"):
                continue
            if k in _blocked_attr_names:
                continue
            if _isinstance(v, _ModuleType):
                v_name = _getattr(v, "__name__", "")
                v_root = v_name.split(".", 1)[0] if _isinstance(v_name, _str) else ""
                if (
                    not v_root
                    or v_root in forbidden_modules
                    or v_root not in allowed_modules
                ):
                    continue
                v = _sanitize_module(v, seen)
            _setattr(proxy, k, v)
        return proxy

    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level != 0 or not _isinstance(name, _str) or not name:
            raise _ImportError("Relative imports are not allowed in sandbox")
        parts = name.split(".")
        root = parts[0]
        if root in forbidden_modules or root not in allowed_modules:
            raise _ImportError(f"Import of {name!r} is not allowed in sandbox")
        for _part in parts[1:]:
            if _part.startswith("_") or _part in _blocked_attr_names:
                raise _ImportError(f"Import of {name!r} is not allowed in sandbox")
        if fromlist:
            for _item in fromlist:
                if not _isinstance(_item, _str) or (
                    _item != "*"
                    and (_item.startswith("_") or _item in _blocked_attr_names)
                ):
                    raise _ImportError(f"Import of {name}.{_item} is not allowed in sandbox")
        mod = raw_import(name, globals, locals, fromlist, level)
        return _sanitize_module(mod)

    _SAFE_BUILTIN_NAMES = (
        "False",
        "None",
        "True",
        "Ellipsis",
        "NotImplemented",
        "__build_class__",
        "abs",
        "all",
        "any",
        "ascii",
        "bin",
        "bool",
        "bytearray",
        "bytes",
        "callable",
        "chr",
        "classmethod",
        "complex",
        "dict",
        "divmod",
        "enumerate",
        "filter",
        "float",
        "format",
        "frozenset",
        "hasattr",
        "hash",
        "hex",
        "id",
        "int",
        "isinstance",
        "issubclass",
        "iter",
        "len",
        "list",
        "map",
        "max",
        "min",
        "next",
        "object",
        "oct",
        "ord",
        "pow",
        "print",
        "property",
        "range",
        "repr",
        "reversed",
        "round",
        "set",
        "slice",
        "sorted",
        "staticmethod",
        "str",
        "sum",
        "super",
        "tuple",
        "type",
        "zip",
    )
    safe_builtins = {}
    for _name in _SAFE_BUILTIN_NAMES:
        if hasattr(_builtins, _name):
            safe_builtins[_name] = getattr(_builtins, _name)
    for _name, _obj in vars(_builtins).items():
        if isinstance(_obj, type) and issubclass(_obj, BaseException):
            safe_builtins[_name] = _obj
    safe_builtins["__import__"] = _safe_import

    stdout_buf = _io.StringIO()
    stderr_buf = _io.StringIO()
    ns = {"__name__": "__candidate__", "__builtins__": safe_builtins}
    tests = list(payload["tests"])
    total_tests = len(tests)
    passed_tests = 0
    status = "ok"
    error = None

    with _contextlib.redirect_stdout(stdout_buf), _contextlib.redirect_stderr(stderr_buf):
        try:
            exec_isolated(payload["code"], "<candidate>", ns, _compile, _exec)
        except SyntaxError as exc:
            status = "syntax_error"
            error = f"{type(exc).__name__}: {exc}"
        except BaseException as exc:
            status = "runtime_error"
            error = f"{type(exc).__name__}: {exc}"
        else:
            for idx, test_src in enumerate(tests):
                try:
                    exec_isolated(test_src, f"<test_{idx}>", ns, _compile, _exec)
                    passed_tests += 1
                except AssertionError as exc:
                    status = "assertion_error"
                    error = (
                        f"AssertionError: {exc}" if str(exc) else f"Test {idx} assertion failed"
                    )
                    break
                except BaseException as exc:
                    status = "runtime_error"
                    error = f"{type(exc).__name__}: {exc}"
                    break

    _write_json(
        "__result.json",
        {
            "phase": "model",
            "status": status,
            "passed_tests": passed_tests,
            "total_tests": total_tests,
            "error": error,
            "stdout": stdout_buf.getvalue(),
            "stderr": stderr_buf.getvalue(),
            "memory_rlimit_applied": memory_rlimit_applied,
        },
    )


_main()
"""


def _truncate_text(text: str, limit: int) -> str:
    raw = text.encode("utf-8", errors="replace")
    if len(raw) <= limit:
        return text
    return raw[:limit].decode("utf-8", errors="replace")


def run_in_sandbox(
    code: str,
    tests: Sequence[str],
    *,
    config: SandboxConfig | None = None,
) -> SandboxResult:
    """Execute ``code`` + ``tests`` strictly inside an isolated subprocess boundary."""
    cfg = config or SandboxConfig()
    if (
        not isinstance(tests, Sequence)
        or isinstance(tests, (str, bytes))
        or len(tests) == 0
        or not all(isinstance(t, str) and t.strip() for t in tests)
    ):
        raise SandboxInfraFault("reference", {"reason": "task has no valid unit tests"})

    test_list = list(tests)
    total_tests = len(test_list)
    start = time.monotonic()

    syntax_err, violations = check_ast_safety(code, allowed_modules=cfg.allowed_modules)
    if syntax_err is not None:
        return SandboxResult(
            status="syntax_error",
            attribution="model",
            reward=0.0,
            passed=False,
            passed_tests=0,
            total_tests=total_tests,
            error=syntax_err,
            latency_seconds=time.monotonic() - start,
            isolation_meta={"ast_checked": True, "subprocess_spawned": False},
        )
    if violations:
        return SandboxResult(
            status="source_rejected",
            attribution="model",
            reward=0.0,
            passed=False,
            passed_tests=0,
            total_tests=total_tests,
            violations=violations,
            error="; ".join(violations),
            latency_seconds=time.monotonic() - start,
            isolation_meta={"ast_checked": True, "subprocess_spawned": False},
        )

    try:
        temp_ctx = tempfile.TemporaryDirectory(prefix="nlop_sandbox_", dir=cfg.temp_root)
    except OSError as exc:
        raise SandboxInfraFault(
            "sandbox_infra", {"reason": f"tempdir creation failed: {exc}"}
        ) from exc

    with temp_ctx as tmp_dir_str:
        workdir = Path(tmp_dir_str)
        payload_path = workdir / "__payload.json"
        harness_path = workdir / "__harness.py"
        started_path = workdir / "__started.json"
        result_path = workdir / "__result.json"

        try:
            payload_path.write_text(
                json.dumps(
                    {
                        "code": code,
                        "tests": test_list,
                        "cpu_seconds": cfg.cpu_seconds,
                        "memory_bytes": cfg.memory_bytes,
                        "max_file_bytes": cfg.max_file_bytes,
                        "max_open_files": cfg.max_open_files,
                        "allowed_modules": sorted(cfg.allowed_modules),
                        "forbidden_modules": sorted(FORBIDDEN_MODULES),
                        "forbidden_attrs": sorted(FORBIDDEN_ATTRIBUTES),
                        "forbidden_names": sorted(FORBIDDEN_NAMES),
                    }
                ),
                encoding="utf-8",
            )
            harness_path.write_text(_HARNESS_SOURCE, encoding="utf-8")
        except OSError as exc:
            raise SandboxInfraFault(
                "sandbox_infra", {"reason": f"failed writing sandbox harness: {exc}"}
            ) from exc

        base_cmd = [cfg.python_executable, "-I", str(harness_path)]
        cmd = list(cfg.container_wrapper(base_cmd, workdir)) if cfg.container_wrapper else base_cmd
        env = build_scrubbed_env(workdir)

        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(workdir),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
                text=True,
            )
        except OSError as exc:
            raise SandboxInfraFault(
                "sandbox_infra", {"reason": f"failed spawning sandbox subprocess: {exc}"}
            ) from exc

        try:
            proc_stdout, proc_stderr = proc.communicate(timeout=cfg.timeout_seconds)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                proc.kill()
            proc_stdout, proc_stderr = proc.communicate()
            elapsed = time.monotonic() - start
            if not started_path.exists():
                raise SandboxInfraFault(
                    "sandbox_infra",
                    {
                        "reason": "sandbox startup timeout",
                        "stderr": _truncate_text(proc_stderr or "", 1024),
                    },
                )
            return SandboxResult(
                status="runtime_timeout",
                attribution="model",
                reward=0.0,
                passed=False,
                passed_tests=0,
                total_tests=total_tests,
                error=f"Execution timed out after {cfg.timeout_seconds}s",
                stdout=_truncate_text(proc_stdout or "", cfg.max_output_bytes),
                stderr=_truncate_text(proc_stderr or "", cfg.max_output_bytes),
                latency_seconds=elapsed,
                isolation_meta={
                    "isolated_flag": True,
                    "env_scrubbed": True,
                    "subprocess_spawned": True,
                    "container_wrapped": cfg.container_wrapper is not None,
                },
            )

        elapsed = time.monotonic() - start
        if not started_path.exists() or proc.returncode == 70:
            raise SandboxInfraFault(
                "sandbox_infra",
                {
                    "reason": "sandbox failed before candidate execution",
                    "returncode": proc.returncode,
                    "stderr": _truncate_text(proc_stderr or "", 1024),
                },
            )

        if proc.returncode != 0 and not result_path.exists():
            return SandboxResult(
                status="runtime_signal",
                attribution="model",
                reward=0.0,
                passed=False,
                passed_tests=0,
                total_tests=total_tests,
                error=f"Terminated by signal/exit {proc.returncode}",
                stdout=_truncate_text(proc_stdout or "", cfg.max_output_bytes),
                stderr=_truncate_text(proc_stderr or "", cfg.max_output_bytes),
                latency_seconds=elapsed,
                isolation_meta={
                    "isolated_flag": True,
                    "env_scrubbed": True,
                    "subprocess_spawned": True,
                    "container_wrapped": cfg.container_wrapper is not None,
                },
            )

        try:
            data = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SandboxInfraFault(
                "sandbox_protocol",
                {"reason": f"missing or corrupt __result.json: {exc}"},
            ) from exc

        if not isinstance(data, dict) or data.get("phase") == "infra":
            raise SandboxInfraFault(
                "sandbox_infra",
                {"reason": data.get("error") if isinstance(data, dict) else "invalid result"},
            )

        status = str(data.get("status", "runtime_error"))
        passed_tests = int(data.get("passed_tests", 0))
        res_total = int(data.get("total_tests", total_tests))
        all_passed = status == "ok" and passed_tests == res_total > 0
        if all_passed:
            reward = 1.0
        elif cfg.partial_credit and res_total > 0:
            reward = passed_tests / res_total
        else:
            reward = 0.0

        return SandboxResult(
            status=status,
            attribution="model",
            reward=reward,
            passed=all_passed,
            passed_tests=passed_tests,
            total_tests=res_total,
            error=data.get("error"),
            stdout=_truncate_text(str(data.get("stdout", "")), cfg.max_output_bytes),
            stderr=_truncate_text(str(data.get("stderr", "")), cfg.max_output_bytes),
            latency_seconds=elapsed,
            isolation_meta={
                "isolated_flag": True,
                "env_scrubbed": True,
                "subprocess_spawned": True,
                "memory_rlimit_applied": bool(data.get("memory_rlimit_applied", False)),
                "container_wrapped": cfg.container_wrapper is not None,
            },
        )
