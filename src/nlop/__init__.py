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
    # Reward protocol & server SDK
    "RewardServer": ("nlop.rewards.server", "RewardServer"),
    "ControlProbe": ("nlop.rewards.protocol", "ControlProbe"),
    "ControlProbeSpec": ("nlop.rewards.protocol", "ControlProbeSpec"),
    "RewardCandidate": ("nlop.rewards.protocol", "RewardCandidate"),
    "RewardCandidateResult": ("nlop.rewards.protocol", "RewardCandidateResult"),
    "RewardBatchResult": ("nlop.rewards.protocol", "RewardBatchResult"),
    "RewardBackend": ("nlop.rewards.protocol", "RewardBackend"),
    "RewardClientConfig": ("nlop.rewards.client", "RewardClientConfig"),
    "RewardHTTPClient": ("nlop.rewards.client", "RewardHTTPClient"),
    "SpoolRewardBackend": ("nlop.rewards.client", "SpoolRewardBackend"),
    "InProcessRewardBackend": ("nlop.rewards.client", "InProcessRewardBackend"),
    "build_reward_backend": ("nlop.rewards.client", "build_reward_backend"),
    "RewardError": ("nlop.rewards.protocol", "RewardError"),
    "RewardRequestError": ("nlop.rewards.protocol", "RewardRequestError"),
    "RewardConfigError": ("nlop.rewards.protocol", "RewardConfigError"),
    "RewardMeasurementFault": ("nlop.rewards.protocol", "RewardMeasurementFault"),
    "RewardSourceError": ("nlop.rewards.protocol", "RewardSourceError"),
    # Exact-parity MoE RL primitives & trainers (M3)
    "CheckpointSafeR3": ("nlop.rl_lora.r3", "CheckpointSafeR3"),
    "R3Error": ("nlop.rl_lora.r3", "R3Error"),
    "assert_zero_lora_dropout": ("nlop.rl_lora.r3", "assert_zero_lora_dropout"),
    "DEFAULT_ROUTER_CLASS_NAMES": ("nlop.rl_lora.r3", "DEFAULT_ROUTER_CLASS_NAMES"),
    "VALID_SCORING_FUNCS": ("nlop.rl_lora.r3", "VALID_SCORING_FUNCS"),
    "normalized_advantages": ("nlop.rl_lora.loss", "normalized_advantages"),
    "clipped_policy_loss": ("nlop.rl_lora.loss", "clipped_policy_loss"),
    "MoERoutingLayout": ("nlop.model_families", "MoERoutingLayout"),
    "OffPolicyCorrectionConfig": ("nlop.rl_lora.vllm_backend", "OffPolicyCorrectionConfig"),
    "RolloutSamplingContract": ("nlop.rl_lora.vllm_backend", "RolloutSamplingContract"),
    "cross_engine_parity_diagnostics": (
        "nlop.rl_lora.vllm_backend",
        "cross_engine_parity_diagnostics",
    ),
    "tis_clipped_policy_loss": ("nlop.rl_lora.vllm_backend", "tis_clipped_policy_loss"),
    "tis_clipped_policy_loss_reference": (
        "nlop.rl_lora.vllm_backend",
        "tis_clipped_policy_loss_reference",
    ),
    "verify_prompt_token_alignment": (
        "nlop.rl_lora.vllm_backend",
        "verify_prompt_token_alignment",
    ),
    "VLLMServerConfig": ("nlop.rl_lora.vllm_backend", "VLLMServerConfig"),
    "VLLMRolloutCandidate": ("nlop.rl_lora.vllm_backend", "VLLMRolloutCandidate"),
    "VLLMHttpRolloutBackend": ("nlop.rl_lora.vllm_backend", "VLLMHttpRolloutBackend"),
    "VLLMOfflineRolloutBackend": ("nlop.rl_lora.vllm_backend", "VLLMOfflineRolloutBackend"),
    "VLLMLoRASyncManager": ("nlop.rl_lora.vllm_backend", "VLLMLoRASyncManager"),
    "VLLMGRPOEngine": ("nlop.rl_lora.vllm_worker", "VLLMGRPOEngine"),
    "CheckpointError": ("nlop.rl_lora.checkpoint", "CheckpointError"),
    "save_checkpoint": ("nlop.rl_lora.checkpoint", "save_checkpoint"),
    "load_checkpoint": ("nlop.rl_lora.checkpoint", "load_checkpoint"),
    "inspect_checkpoint": ("nlop.rl_lora.checkpoint", "inspect_checkpoint"),
    "compute_group_advantages": ("nlop.rl_lora.vllm_train", "compute_group_advantages"),
    "cosine_warmup_lr_multiplier": ("nlop.rl_lora.vllm_train", "cosine_warmup_lr_multiplier"),
    "dr_grpo_sequence_loss": ("nlop.rl_lora.vllm_train", "dr_grpo_sequence_loss"),
    "completion_only_ce_loss": ("nlop.sft_lora.train", "completion_only_ce_loss"),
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
