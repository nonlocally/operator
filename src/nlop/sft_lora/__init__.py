"""Single-GPU supervised fine-tuning with language-attention LoRA adapters.

Heavy ML dependencies remain strictly lazy until training functions execute.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "arguments": ("nlop.sft_lora.train", "arguments"),
    "assistant_token_labels": ("nlop.sft_lora.train", "assistant_token_labels"),
    "completion_only_ce_loss": ("nlop.sft_lora.train", "completion_only_ce_loss"),
    "compute_sft_loss": ("nlop.sft_lora.train", "compute_sft_loss"),
    "cuda_batch": ("nlop.sft_lora.train", "cuda_batch"),
    "encode": ("nlop.sft_lora.train", "encode"),
    "evaluate": ("nlop.sft_lora.train", "evaluate"),
    "experiment": ("nlop.sft_lora.train", "experiment"),
    "generate": ("nlop.sft_lora.train", "generate"),
    "load_rows": ("nlop.sft_lora.train", "load_rows"),
    "main": ("nlop.sft_lora.train", "main"),
    "model_supports_logits_to_keep": ("nlop.sft_lora.train", "model_supports_logits_to_keep"),
    "prepare_output_directory": ("nlop.sft_lora.train", "prepare_output_directory"),
    "python_parses": ("nlop.sft_lora.train", "python_parses"),
    "require_single_cuda_gpu": ("nlop.sft_lora.train", "require_single_cuda_gpu"),
    "supervision_weights": ("nlop.sft_lora.train", "supervision_weights"),
    "synthetic_rows": ("nlop.sft_lora.train", "synthetic_rows"),
    "write_json": ("nlop.sft_lora.train", "write_json"),
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    spec = _LAZY_EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    module = importlib.import_module(mod_name)
    return getattr(module, attr_name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
