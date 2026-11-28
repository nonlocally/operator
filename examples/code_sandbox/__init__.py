"""Isolated code-execution sandbox example powered by ``nlop.RewardServer``."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "CODE_CONTROL_PROBES": ("examples.code_sandbox.reward_server", "CODE_CONTROL_PROBES"),
    "DEFAULT_TASKS_PATH": ("examples.code_sandbox.reward_server", "DEFAULT_TASKS_PATH"),
    "CodeSandboxScorer": ("examples.code_sandbox.reward_server", "CodeSandboxScorer"),
    "build_code_server": ("examples.code_sandbox.reward_server", "build_code_server"),
    "load_tasks": ("examples.code_sandbox.reward_server", "load_tasks"),
    "DEFAULT_ALLOWED_MODULES": ("examples.code_sandbox.sandbox", "DEFAULT_ALLOWED_MODULES"),
    "FORBIDDEN_BUILTINS": ("examples.code_sandbox.sandbox", "FORBIDDEN_BUILTINS"),
    "FORBIDDEN_MODULES": ("examples.code_sandbox.sandbox", "FORBIDDEN_MODULES"),
    "SandboxConfig": ("examples.code_sandbox.sandbox", "SandboxConfig"),
    "SandboxInfraFault": ("examples.code_sandbox.sandbox", "SandboxInfraFault"),
    "SandboxResult": ("examples.code_sandbox.sandbox", "SandboxResult"),
    "build_scrubbed_env": ("examples.code_sandbox.sandbox", "build_scrubbed_env"),
    "check_ast_safety": ("examples.code_sandbox.sandbox", "check_ast_safety"),
    "run_in_sandbox": ("examples.code_sandbox.sandbox", "run_in_sandbox"),
}

__all__ = [*_LAZY_EXPORTS]


def __getattr__(name: str) -> Any:
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _LAZY_EXPORTS[name]
    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value
