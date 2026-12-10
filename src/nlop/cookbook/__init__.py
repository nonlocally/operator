"""Hackable post-training library & recipe suite on top of ``nlop.service`` and ``nlop.rewards``.

Uses PEP-562 lazy exports and only the Python standard library at import time.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Renderers & masking
    "TrainOnWhat": ("nlop.cookbook.renderers", "TrainOnWhat"),
    "Message": ("nlop.cookbook.renderers", "Message"),
    "TokenizerProtocol": ("nlop.cookbook.renderers", "TokenizerProtocol"),
    "ByteLevelReferenceTokenizer": ("nlop.cookbook.renderers", "ByteLevelReferenceTokenizer"),
    "Renderer": ("nlop.cookbook.renderers", "Renderer"),
    "ChatMLRenderer": ("nlop.cookbook.renderers", "ChatMLRenderer"),
    "Qwen35Renderer": ("nlop.cookbook.renderers", "Qwen35Renderer"),
    "GLM5Renderer": ("nlop.cookbook.renderers", "GLM5Renderer"),
    "InklingRenderer": ("nlop.cookbook.renderers", "InklingRenderer"),
    "RoleColonRenderer": ("nlop.cookbook.renderers", "RoleColonRenderer"),
    "RENDERER_NAMES": ("nlop.cookbook.renderers", "RENDERER_NAMES"),
    "get_renderer": ("nlop.cookbook.renderers", "get_renderer"),
    "datum_from_tokens_weights": ("nlop.cookbook.renderers", "datum_from_tokens_weights"),
    # Completers
    "TokenCompletion": ("nlop.cookbook.completers", "TokenCompletion"),
    "MessageCompletion": ("nlop.cookbook.completers", "MessageCompletion"),
    "TokenCompleter": ("nlop.cookbook.completers", "TokenCompleter"),
    "MessageCompleter": ("nlop.cookbook.completers", "MessageCompleter"),
    "ServiceTokenCompleter": ("nlop.cookbook.completers", "ServiceTokenCompleter"),
    "ServiceMessageCompleter": ("nlop.cookbook.completers", "ServiceMessageCompleter"),
    # RL environments & RewardBackend bridge
    "StepResult": ("nlop.cookbook.env", "StepResult"),
    "Transition": ("nlop.cookbook.env", "Transition"),
    "Trajectory": ("nlop.cookbook.env", "Trajectory"),
    "TrajectoryGroup": ("nlop.cookbook.env", "TrajectoryGroup"),
    "Env": ("nlop.cookbook.env", "Env"),
    "EnvGroupBuilder": ("nlop.cookbook.env", "EnvGroupBuilder"),
    "RLDataset": ("nlop.cookbook.env", "RLDataset"),
    "ListRLDataset": ("nlop.cookbook.env", "ListRLDataset"),
    "RewardBackendEnv": ("nlop.cookbook.env", "RewardBackendEnv"),
    "RewardBackendGroupBuilder": ("nlop.cookbook.env", "RewardBackendGroupBuilder"),
    # Supervised fine-tuning
    "SupervisedConfig": ("nlop.cookbook.supervised", "SupervisedConfig"),
    "SupervisedStepMetrics": ("nlop.cookbook.supervised", "SupervisedStepMetrics"),
    "cosine_lr_schedule": ("nlop.cookbook.supervised", "cosine_lr_schedule"),
    "example_to_datum": ("nlop.cookbook.supervised", "example_to_datum"),
    "run_supervised_loop": ("nlop.cookbook.supervised", "run_supervised_loop"),
    # Online RL loop
    "SUPPORTED_RL_LOSS_FNS": ("nlop.cookbook.rl_loop", "SUPPORTED_RL_LOSS_FNS"),
    "SUPPORTED_ADVANTAGE_MODES": ("nlop.cookbook.rl_loop", "SUPPORTED_ADVANTAGE_MODES"),
    "SUPPORTED_R3_MODES": ("nlop.cookbook.rl_loop", "SUPPORTED_R3_MODES"),
    "RLConfig": ("nlop.cookbook.rl_loop", "RLConfig"),
    "RLStepMetrics": ("nlop.cookbook.rl_loop", "RLStepMetrics"),
    "compute_group_advantages": ("nlop.cookbook.rl_loop", "compute_group_advantages"),
    "trajectories_to_datums": ("nlop.cookbook.rl_loop", "trajectories_to_datums"),
    "rollout_env": ("nlop.cookbook.rl_loop", "rollout_env"),
    "rollout_group": ("nlop.cookbook.rl_loop", "rollout_group"),
    "run_rl_loop": ("nlop.cookbook.rl_loop", "run_rl_loop"),
    # DPO & On-policy distillation
    "PreferencePair": ("nlop.cookbook.preference", "PreferencePair"),
    "DPOConfig": ("nlop.cookbook.preference", "DPOConfig"),
    "DPOStepMetrics": ("nlop.cookbook.preference", "DPOStepMetrics"),
    "build_dpo_pair_datums": ("nlop.cookbook.preference", "build_dpo_pair_datums"),
    "run_dpo_loop": ("nlop.cookbook.preference", "run_dpo_loop"),
    "DistillationConfig": ("nlop.cookbook.preference", "DistillationConfig"),
    "DistillationStepMetrics": ("nlop.cookbook.preference", "DistillationStepMetrics"),
    "run_on_policy_distillation_loop": (
        "nlop.cookbook.preference",
        "run_on_policy_distillation_loop",
    ),
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _LAZY_EXPORTS[name]
    module = importlib.import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
