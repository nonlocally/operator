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
    # Node-level multi-GPU FSDP2/LoRA & packed-expert patches (M4)
    "GLM5_ASSISTANT_EOS_TOKEN": ("nlop.node_lora.glm5_patches", "GLM5_ASSISTANT_EOS_TOKEN"),
    "GLM5_ASSISTANT_EOS_TOKEN_ID": (
        "nlop.node_lora.glm5_patches",
        "GLM5_ASSISTANT_EOS_TOKEN_ID",
    ),
    "GLM5_HF_KDA_MLA_SUFFIXES": ("nlop.node_lora.glm5_patches", "GLM5_HF_KDA_MLA_SUFFIXES"),
    "GLM5_STOP_TOKEN_IDS": ("nlop.node_lora.glm5_patches", "GLM5_STOP_TOKEN_IDS"),
    "GLM5_VALID_REASONING_EFFORTS": (
        "nlop.node_lora.glm5_patches",
        "GLM5_VALID_REASONING_EFFORTS",
    ),
    "GLM5_VLLM_EXPORT_FORMAT": ("nlop.node_lora.glm5_patches", "GLM5_VLLM_EXPORT_FORMAT"),
    "GLM5_VLLM_LORA_TARGET_MODULES": (
        "nlop.node_lora.glm5_patches",
        "GLM5_VLLM_LORA_TARGET_MODULES",
    ),
    "chunk_kda_mem_efficient": ("nlop.node_lora.glm5_patches", "chunk_kda_mem_efficient"),
    "export_glm5_vllm_adapter": ("nlop.node_lora.glm5_patches", "export_glm5_vllm_adapter"),
    "f32_bytes_to_bf16_bytes": ("nlop.node_lora.glm5_patches", "f32_bytes_to_bf16_bytes"),
    "install_glm5_mem_efficient_kda": (
        "nlop.node_lora.glm5_patches",
        "install_glm5_mem_efficient_kda",
    ),
    "normalize_glm5_reasoning_effort": (
        "nlop.node_lora.glm5_patches",
        "normalize_glm5_reasoning_effort",
    ),
    "remap_glm5_lora_key": ("nlop.node_lora.glm5_patches", "remap_glm5_lora_key"),
    "render_glm5_chat_prompt": ("nlop.node_lora.glm5_patches", "render_glm5_chat_prompt"),
    "render_glm5_sft_pair": ("nlop.node_lora.glm5_patches", "render_glm5_sft_pair"),
    "verify_glm5_vllm_adapter": ("nlop.node_lora.glm5_patches", "verify_glm5_vllm_adapter"),
    "INKLING2_HF_ATTN5_SUFFIXES": (
        "nlop.node_lora.inkling2_patches",
        "INKLING2_HF_ATTN5_SUFFIXES",
    ),
    "INKLING2_HF_ATTN7_SUFFIXES": (
        "nlop.node_lora.inkling2_patches",
        "INKLING2_HF_ATTN7_SUFFIXES",
    ),
    "INKLING2_STOP_TOKEN_IDS": ("nlop.node_lora.inkling2_patches", "INKLING2_STOP_TOKEN_IDS"),
    "INKLING2_VLLM_ATTN5_TARGET_MODULES": (
        "nlop.node_lora.inkling2_patches",
        "INKLING2_VLLM_ATTN5_TARGET_MODULES",
    ),
    "INKLING2_VLLM_ATTN7_TARGET_MODULES": (
        "nlop.node_lora.inkling2_patches",
        "INKLING2_VLLM_ATTN7_TARGET_MODULES",
    ),
    "INKLING2_VLLM_EXPORT_FORMAT": (
        "nlop.node_lora.inkling2_patches",
        "INKLING2_VLLM_EXPORT_FORMAT",
    ),
    "NODE_LORA_TARGET_PRESETS": ("nlop.node_lora.inkling2_patches", "NODE_LORA_TARGET_PRESETS"),
    "chunked_completion_logprobs_fast": (
        "nlop.node_lora.inkling2_patches",
        "chunked_completion_logprobs_fast",
    ),
    "chunked_lm_head_ce_loss": ("nlop.node_lora.inkling2_patches", "chunked_lm_head_ce_loss"),
    "chunked_lm_head_ce_loss_for_model": (
        "nlop.node_lora.inkling2_patches",
        "chunked_lm_head_ce_loss_for_model",
    ),
    "chunked_lm_head_completion_logprobs": (
        "nlop.node_lora.inkling2_patches",
        "chunked_lm_head_completion_logprobs",
    ),
    "dequantize_mxfp8_experts": ("nlop.node_lora.inkling2_patches", "dequantize_mxfp8_experts"),
    "dequantize_nvfp4_experts": ("nlop.node_lora.inkling2_patches", "dequantize_nvfp4_experts"),
    "export_inkling2_vllm_adapter": (
        "nlop.node_lora.inkling2_patches",
        "export_inkling2_vllm_adapter",
    ),
    "get_inkling2_quantized_frozen_experts_class": (
        "nlop.node_lora.inkling2_patches",
        "get_inkling2_quantized_frozen_experts_class",
    ),
    "infer_inkling2_lora_preset_from_targets": (
        "nlop.node_lora.inkling2_patches",
        "infer_inkling2_lora_preset_from_targets",
    ),
    "install_inkling2_chunked_lm_head": (
        "nlop.node_lora.inkling2_patches",
        "install_inkling2_chunked_lm_head",
    ),
    "install_inkling2_mem_efficient_attention": (
        "nlop.node_lora.inkling2_patches",
        "install_inkling2_mem_efficient_attention",
    ),
    "install_inkling2_post_peft_patches": (
        "nlop.node_lora.inkling2_patches",
        "install_inkling2_post_peft_patches",
    ),
    "install_inkling2_quantized_experts": (
        "nlop.node_lora.inkling2_patches",
        "install_inkling2_quantized_experts",
    ),
    "load_inkling2_quantized_checkpoint_into_fsdp2": (
        "nlop.node_lora.inkling2_patches",
        "load_inkling2_quantized_checkpoint_into_fsdp2",
    ),
    "make_inkling2_quantized_frozen_experts": (
        "nlop.node_lora.inkling2_patches",
        "make_inkling2_quantized_frozen_experts",
    ),
    "map_inkling2_checkpoint_key_to_hf": (
        "nlop.node_lora.inkling2_patches",
        "map_inkling2_checkpoint_key_to_hf",
    ),
    "parse_inkling2_quant_layers": (
        "nlop.node_lora.inkling2_patches",
        "parse_inkling2_quant_layers",
    ),
    "recompute_inkling2_non_persistent_buffers": (
        "nlop.node_lora.inkling2_patches",
        "recompute_inkling2_non_persistent_buffers",
    ),
    "remap_inkling2_lora_key": ("nlop.node_lora.inkling2_patches", "remap_inkling2_lora_key"),
    "select_inkling2_lora_targets": (
        "nlop.node_lora.inkling2_patches",
        "select_inkling2_lora_targets",
    ),
    "should_use_chunked_lm_head": (
        "nlop.node_lora.inkling2_patches",
        "should_use_chunked_lm_head",
    ),
    "verify_inkling2_vllm_adapter": (
        "nlop.node_lora.inkling2_patches",
        "verify_inkling2_vllm_adapter",
    ),
    "install_qwen4_mem_efficient_attention": (
        "nlop.node_lora.qwen4_patches",
        "install_qwen4_mem_efficient_attention",
    ),
    "GLM5_NEXT_NODE_LOADER": ("nlop.node_lora.fsdp_loader", "GLM5_NEXT_NODE_LOADER"),
    "INKLING2_NODE_LOADER": ("nlop.node_lora.fsdp_loader", "INKLING2_NODE_LOADER"),
    "NODE_LOADER_SPECS": ("nlop.node_lora.fsdp_loader", "NODE_LOADER_SPECS"),
    "NodeModelLoaderSpec": ("nlop.node_lora.fsdp_loader", "NodeModelLoaderSpec"),
    "RefAdapterSwapper": ("nlop.node_lora.fsdp_loader", "RefAdapterSwapper"),
    "build_fsdp2_lora_model": ("nlop.node_lora.fsdp_loader", "build_fsdp2_lora_model"),
    "dequantize_fp8_blockwise": ("nlop.node_lora.fsdp_loader", "dequantize_fp8_blockwise"),
    "gather_and_save_peft_adapter": (
        "nlop.node_lora.fsdp_loader",
        "gather_and_save_peft_adapter",
    ),
    "get_node_loader_spec": ("nlop.node_lora.fsdp_loader", "get_node_loader_spec"),
    "inspect_fsdp_grpo_checkpoint": (
        "nlop.node_lora.fsdp_loader",
        "inspect_fsdp_grpo_checkpoint",
    ),
    "load_adapter_into_fsdp2": ("nlop.node_lora.fsdp_loader", "load_adapter_into_fsdp2"),
    "load_fp8_checkpoint_into_fsdp2": (
        "nlop.node_lora.fsdp_loader",
        "load_fp8_checkpoint_into_fsdp2",
    ),
    "load_fsdp_grpo_checkpoint": ("nlop.node_lora.fsdp_loader", "load_fsdp_grpo_checkpoint"),
    "recompute_glm5_non_persistent_buffers": (
        "nlop.node_lora.fsdp_loader",
        "recompute_glm5_non_persistent_buffers",
    ),
    "register_node_loader_spec": ("nlop.node_lora.fsdp_loader", "register_node_loader_spec"),
    "save_fsdp_grpo_checkpoint": ("nlop.node_lora.fsdp_loader", "save_fsdp_grpo_checkpoint"),
    "select_glm5_lora_targets": ("nlop.node_lora.fsdp_loader", "select_glm5_lora_targets"),
    "VLLMRustClient": ("nlop.node_lora.vllm_rust_client", "VLLMRustClient"),
    "VLLMRustClientConfig": ("nlop.node_lora.vllm_rust_client", "VLLMRustClientConfig"),
    "build_vllm_serve_command": ("nlop.node_lora.vllm_rust_client", "build_vllm_serve_command"),
    "decode_and_validate_routed_experts": (
        "nlop.node_lora.vllm_rust_client",
        "decode_and_validate_routed_experts",
    ),
    "encode_image_data_url": ("nlop.node_lora.vllm_rust_client", "encode_image_data_url"),
    "build_sft_step_indices": ("nlop.node_lora.fsdp_sft", "build_sft_step_indices"),
    "compute_dp_token_loss_weight": (
        "nlop.node_lora.fsdp_sft",
        "compute_dp_token_loss_weight",
    ),
    "plan_dp_waves": ("nlop.node_lora.fsdp_sft", "plan_dp_waves"),
    "build_node_grpo_identity": ("nlop.node_lora.fsdp_grpo", "build_node_grpo_identity"),
    "collective_fail_closed_barrier": (
        "nlop.node_lora.fsdp_grpo",
        "collective_fail_closed_barrier",
    ),
    "plan_grpo_waves": ("nlop.node_lora.fsdp_grpo", "plan_grpo_waves"),
    "validate_node_resume_precheck": (
        "nlop.node_lora.fsdp_grpo",
        "validate_node_resume_precheck",
    ),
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
