"""Runnable post-training cookbook recipes (SFT, Math RL, Code RL, Verifier RL, DPO, Distill)."""

from __future__ import annotations

import importlib
from typing import Any

RECIPE_MODULES: tuple[str, ...] = (
    "nlop.cookbook.recipes.sl_basic",
    "nlop.cookbook.recipes.rl_math",
    "nlop.cookbook.recipes.rl_code",
    "nlop.cookbook.recipes.rl_verifier",
    "nlop.cookbook.recipes.dpo_basic",
    "nlop.cookbook.recipes.distill_basic",
)

_LAZY_SUBMODULES: dict[str, str] = {
    "sl_basic": "nlop.cookbook.recipes.sl_basic",
    "rl_math": "nlop.cookbook.recipes.rl_math",
    "rl_code": "nlop.cookbook.recipes.rl_code",
    "rl_verifier": "nlop.cookbook.recipes.rl_verifier",
    "dpo_basic": "nlop.cookbook.recipes.dpo_basic",
    "distill_basic": "nlop.cookbook.recipes.distill_basic",
}

__all__ = ["RECIPE_MODULES", *_LAZY_SUBMODULES]


def __getattr__(name: str) -> Any:
    if name not in _LAZY_SUBMODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(_LAZY_SUBMODULES[name])
    globals()[name] = module
    return module


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
