"""nonlocally/operator (`nlop`): Single-node frontier MoE post-training & exact-parity Online RL."""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "0.1.0"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Workflows
    "Workflow": ("nlop.workflows", "Workflow"),
    "WORKFLOWS": ("nlop.workflows", "WORKFLOWS"),
    "workflow": ("nlop.workflows", "workflow"),
    "list_workflows": ("nlop.workflows", "list_workflows"),
    # Telemetry & atomic I/O
    "OptionalWandbLogger": ("nlop.telemetry", "OptionalWandbLogger"),
    "atomic_write_json": ("nlop.telemetry", "atomic_write_json"),
    "atomic_write_bytes": ("nlop.telemetry", "atomic_write_bytes"),
    "append_jsonl": ("nlop.telemetry", "append_jsonl"),
    "json_bytes": ("nlop.telemetry", "json_bytes"),
    "json_object": ("nlop.telemetry", "json_object"),
    # Data & curriculum
    "load_rows": ("nlop.data", "load_rows"),
    "load_train_curriculum": ("nlop.data", "load_train_curriculum"),
    "select_step_rows": ("nlop.data", "select_step_rows"),
    "synthetic_rows": ("nlop.data", "synthetic_rows"),
    "assistant_token_labels": ("nlop.data", "assistant_token_labels"),
    "supervision_weights": ("nlop.data", "supervision_weights"),
    "prepare_output_directory": ("nlop.data", "prepare_output_directory"),
    "cuda_batch": ("nlop.data", "cuda_batch"),
    # Model families
    "ModelFamilyAdapter": ("nlop.model_families", "ModelFamilyAdapter"),
    "get_model_family": ("nlop.model_families", "get_model_family"),
    "detect_model_family": ("nlop.model_families", "detect_model_family"),
    "resolve_model_family": ("nlop.model_families", "resolve_model_family"),
}

__all__ = ["__version__", *_LAZY_EXPORTS]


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
