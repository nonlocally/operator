"""Exact-parity single-node MoE RL primitives, backends, checkpoints, and trainers.

All heavy ML dependencies remain strictly lazy until training or tensor functions execute.
"""

from __future__ import annotations

import importlib
from typing import Any

_SUBMODULES: frozenset[str] = frozenset(
    {
        "r3",
        "loss",
        "vllm_backend",
        "vllm_worker",
        "transport",
        "checkpoint",
        "train",
        "vllm_train",
    }
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # r3
    "DEFAULT_ROUTER_CLASS_NAMES": ("nlop.rl_lora.r3", "DEFAULT_ROUTER_CLASS_NAMES"),
    "VALID_SCORING_FUNCS": ("nlop.rl_lora.r3", "VALID_SCORING_FUNCS"),
    "R3Error": ("nlop.rl_lora.r3", "R3Error"),
    "CheckpointSafeR3": ("nlop.rl_lora.r3", "CheckpointSafeR3"),
    "assert_zero_lora_dropout": ("nlop.rl_lora.r3", "assert_zero_lora_dropout"),
    # loss
    "normalized_advantages": ("nlop.rl_lora.loss", "normalized_advantages"),
    "clipped_policy_loss": ("nlop.rl_lora.loss", "clipped_policy_loss"),
    # vllm_backend
    "VLLMRolloutError": ("nlop.rl_lora.vllm_backend", "VLLMRolloutError"),
    "MoERoutingLayout": ("nlop.rl_lora.vllm_backend", "MoERoutingLayout"),
    "InklingLoopLayout": ("nlop.rl_lora.vllm_backend", "InklingLoopLayout"),
    "INKLING2_MINI_LAYOUT": ("nlop.rl_lora.vllm_backend", "INKLING2_MINI_LAYOUT"),
    "INKLING2_SMALL_LAYOUT": ("nlop.rl_lora.vllm_backend", "INKLING2_SMALL_LAYOUT"),
    "QWEN35_MOE_35B_LAYOUT": ("nlop.rl_lora.vllm_backend", "QWEN35_MOE_35B_LAYOUT"),
    "GLM5_FLASH_LAYOUT": ("nlop.rl_lora.vllm_backend", "GLM5_FLASH_LAYOUT"),
    "RolloutSamplingContract": ("nlop.rl_lora.vllm_backend", "RolloutSamplingContract"),
    "OffPolicyCorrectionConfig": ("nlop.rl_lora.vllm_backend", "OffPolicyCorrectionConfig"),
    "VLLMServerConfig": ("nlop.rl_lora.vllm_backend", "VLLMServerConfig"),
    "VLLMRolloutCandidate": ("nlop.rl_lora.vllm_backend", "VLLMRolloutCandidate"),
    "VLLMHttpRolloutBackend": ("nlop.rl_lora.vllm_backend", "VLLMHttpRolloutBackend"),
    "VLLMOfflineRolloutBackend": ("nlop.rl_lora.vllm_backend", "VLLMOfflineRolloutBackend"),
    "VLLMLoRASyncManager": ("nlop.rl_lora.vllm_backend", "VLLMLoRASyncManager"),
    "HttpTransport": ("nlop.rl_lora.vllm_backend", "HttpTransport"),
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
    "decode_npy_bytes": ("nlop.rl_lora.vllm_backend", "decode_npy_bytes"),
    "encode_npy_bytes_u8": ("nlop.rl_lora.vllm_backend", "encode_npy_bytes_u8"),
    "encode_npy_bytes_u16": ("nlop.rl_lora.vllm_backend", "encode_npy_bytes_u16"),
    "decode_routed_experts_b64": ("nlop.rl_lora.vllm_backend", "decode_routed_experts_b64"),
    "validate_routed_experts_shape": (
        "nlop.rl_lora.vllm_backend",
        "validate_routed_experts_shape",
    ),
    "vllm_routed_experts_to_r3_snapshot": (
        "nlop.rl_lora.vllm_backend",
        "vllm_routed_experts_to_r3_snapshot",
    ),
    "r3_snapshot_to_vllm_routed_experts": (
        "nlop.rl_lora.vllm_backend",
        "r3_snapshot_to_vllm_routed_experts",
    ),
    "remap_lora_key_hf_to_vllm": ("nlop.rl_lora.vllm_backend", "remap_lora_key_hf_to_vllm"),
    "remap_lora_key_vllm_to_hf": ("nlop.rl_lora.vllm_backend", "remap_lora_key_vllm_to_hf"),
    "infer_vllm_target_modules": ("nlop.rl_lora.vllm_backend", "infer_vllm_target_modules"),
    "remap_adapter_dir_hf_to_vllm": ("nlop.rl_lora.vllm_backend", "remap_adapter_dir_hf_to_vllm"),
    "build_vllm_server_command": ("nlop.rl_lora.vllm_backend", "build_vllm_server_command"),
    "normalize_reasoning_effort": ("nlop.rl_lora.vllm_backend", "normalize_reasoning_effort"),
    # vllm_worker
    "VLLMGRPOEngine": ("nlop.rl_lora.vllm_worker", "VLLMGRPOEngine"),
    "coerce_routed_experts_dtype": ("nlop.rl_lora.vllm_worker", "coerce_routed_experts_dtype"),
    "dispatch_worker_request": ("nlop.rl_lora.vllm_worker", "dispatch_worker_request"),
    "is_candidate_truncated": ("nlop.rl_lora.vllm_worker", "is_candidate_truncated"),
    "make_handler": ("nlop.rl_lora.vllm_worker", "make_handler"),
    # transport
    "IDENTITY_FIELDS": ("nlop.rl_lora.transport", "IDENTITY_FIELDS"),
    "MAX_REQUEST_BYTES": ("nlop.rl_lora.transport", "MAX_REQUEST_BYTES"),
    "request_digest": ("nlop.rl_lora.transport", "request_digest"),
    "validate_request": ("nlop.rl_lora.transport", "validate_request"),
    "validate_response": ("nlop.rl_lora.transport", "validate_response"),
    "request_rewards": ("nlop.rl_lora.transport", "request_rewards"),
    "SpoolRewardBackend": ("nlop.rl_lora.transport", "SpoolRewardBackend"),
    # checkpoint
    "CheckpointError": ("nlop.rl_lora.checkpoint", "CheckpointError"),
    "save_checkpoint": ("nlop.rl_lora.checkpoint", "save_checkpoint"),
    "load_checkpoint": ("nlop.rl_lora.checkpoint", "load_checkpoint"),
    "inspect_checkpoint": ("nlop.rl_lora.checkpoint", "inspect_checkpoint"),
    # train (1-GPU sync GRPO)
    "bind_evaluator_identity": ("nlop.rl_lora.train", "bind_evaluator_identity"),
    "completion_accounting": ("nlop.rl_lora.train", "completion_accounting"),
    "completion_logprobs": ("nlop.rl_lora.train", "completion_logprobs"),
    "discard_group": ("nlop.rl_lora.train", "discard_group"),
    "encode_prompt": ("nlop.rl_lora.train", "encode_prompt"),
    "neutral_generation_config": ("nlop.rl_lora.train", "neutral_generation_config"),
    "next_task": ("nlop.rl_lora.train", "next_task"),
    "parity_diagnostics": ("nlop.rl_lora.train", "parity_diagnostics"),
    "precision_dtype": ("nlop.rl_lora.train", "precision_dtype"),
    "prepare_output": ("nlop.rl_lora.train", "prepare_output"),
    "prepared_input_hash": ("nlop.rl_lora.train", "prepared_input_hash"),
    "response_rewards": ("nlop.rl_lora.train", "response_rewards"),
    "sample": ("nlop.rl_lora.train", "sample"),
    "update_policy": ("nlop.rl_lora.train", "update_policy"),
    "validate_state": ("nlop.rl_lora.train", "validate_state"),
    "workflow_source_hash": ("nlop.rl_lora.train", "workflow_source_hash"),
    # vllm_train (2-GPU online Dr. GRPO)
    "ADVANTAGE_NORM_MODES": ("nlop.rl_lora.vllm_train", "ADVANTAGE_NORM_MODES"),
    "CHECKPOINT_KIND": ("nlop.rl_lora.vllm_train", "CHECKPOINT_KIND"),
    "CHECKPOINT_SCHEMA_VERSION": ("nlop.rl_lora.vllm_train", "CHECKPOINT_SCHEMA_VERSION"),
    "CONTROL_FAULT_MODES": ("nlop.rl_lora.vllm_train", "CONTROL_FAULT_MODES"),
    "DEFAULT_STAGING_KEEP_LAST": ("nlop.rl_lora.vllm_train", "DEFAULT_STAGING_KEEP_LAST"),
    "PARITY_GATE_MODES": ("nlop.rl_lora.vllm_train", "PARITY_GATE_MODES"),
    "R3_MODES": ("nlop.rl_lora.vllm_train", "R3_MODES"),
    "REWARD_BACKENDS": ("nlop.rl_lora.vllm_train", "REWARD_BACKENDS"),
    "TIS_MODES": ("nlop.rl_lora.vllm_train", "TIS_MODES"),
    "TOKEN_NORM_MODES": ("nlop.rl_lora.vllm_train", "TOKEN_NORM_MODES"),
    "backward_and_step_batch": ("nlop.rl_lora.vllm_train", "backward_and_step_batch"),
    "build_training_identity": ("nlop.rl_lora.vllm_train", "build_training_identity"),
    "build_vllm_rollout_request": ("nlop.rl_lora.vllm_train", "build_vllm_rollout_request"),
    "classify_rollout_candidate": ("nlop.rl_lora.vllm_train", "classify_rollout_candidate"),
    "completion_logprobs_fast": ("nlop.rl_lora.vllm_train", "completion_logprobs_fast"),
    "compute_group_advantages": ("nlop.rl_lora.vllm_train", "compute_group_advantages"),
    "compute_reference_logprobs": ("nlop.rl_lora.vllm_train", "compute_reference_logprobs"),
    "cosine_warmup_lr_multiplier": ("nlop.rl_lora.vllm_train", "cosine_warmup_lr_multiplier"),
    "dr_grpo_sequence_loss": ("nlop.rl_lora.vllm_train", "dr_grpo_sequence_loss"),
    "dr_grpo_sequence_loss_reference": (
        "nlop.rl_lora.vllm_train",
        "dr_grpo_sequence_loss_reference",
    ),
    "extract_attached_lora_targets": ("nlop.rl_lora.vllm_train", "extract_attached_lora_targets"),
    "extract_lora_targets_from_state_dict_keys": (
        "nlop.rl_lora.vllm_train",
        "extract_lora_targets_from_state_dict_keys",
    ),
    "http_json": ("nlop.rl_lora.vllm_train", "http_json"),
    "inspect_vllm_grpo_checkpoint": ("nlop.rl_lora.vllm_train", "inspect_vllm_grpo_checkpoint"),
    "load_vllm_grpo_checkpoint": ("nlop.rl_lora.vllm_train", "load_vllm_grpo_checkpoint"),
    "prune_staging_adapters": ("nlop.rl_lora.vllm_train", "prune_staging_adapters"),
    "resolve_token_norm": ("nlop.rl_lora.vllm_train", "resolve_token_norm"),
    "save_named_hf_adapter": ("nlop.rl_lora.vllm_train", "save_named_hf_adapter"),
    "save_vllm_grpo_checkpoint": ("nlop.rl_lora.vllm_train", "save_vllm_grpo_checkpoint"),
    "score_task_candidates": ("nlop.rl_lora.vllm_train", "score_task_candidates"),
    "validate_resume_precheck": ("nlop.rl_lora.vllm_train", "validate_resume_precheck"),
    "validate_vllm_worker_health": ("nlop.rl_lora.vllm_train", "validate_vllm_worker_health"),
    "wait_for_vllm": ("nlop.rl_lora.vllm_train", "wait_for_vllm"),
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    spec = _LAZY_EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = spec
    module = importlib.import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__, *_SUBMODULES})
