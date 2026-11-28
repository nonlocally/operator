"""Pure-stdlib verifiable math reward example powered by ``nlop.RewardServer``."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "DEFAULT_TASKS_PATH": ("examples.math_verifiable.reward_server", "DEFAULT_TASKS_PATH"),
    "MATH_CONTROL_PROBES": ("examples.math_verifiable.reward_server", "MATH_CONTROL_PROBES"),
    "MathScorer": ("examples.math_verifiable.reward_server", "MathScorer"),
    "answers_equivalent": ("examples.math_verifiable.reward_server", "answers_equivalent"),
    "build_math_server": ("examples.math_verifiable.reward_server", "build_math_server"),
    "extract_math_answer": ("examples.math_verifiable.reward_server", "extract_math_answer"),
    "load_tasks": ("examples.math_verifiable.reward_server", "load_tasks"),
    "normalize_latex": ("examples.math_verifiable.reward_server", "normalize_latex"),
}

__all__ = [*_LAZY_EXPORTS]


def __getattr__(name: str) -> Any:
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _LAZY_EXPORTS[name]
    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value
