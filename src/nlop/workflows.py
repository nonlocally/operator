"""Explicit workflow registry and qualification contracts for nlop."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass

_VALID_KINDS = ("sft", "rl", "reward")


@dataclass(frozen=True)
class Workflow:
    """Qualification contract for one nlop training or reward-serving workflow."""

    module: str
    gpus: int
    description: str
    kind: str = "sft"
    entrypoint: str = ""
    artifact_contract: tuple[str, ...] = ()
    failure_behavior: str = ""
    gpu_requirements: str = ""
    parity_requirements: str = ""
    default_train_args: tuple[str, ...] = ()


WORKFLOWS: dict[str, Workflow] = {
    "sft_lora": Workflow(
        module="nlop.sft_lora.train",
        gpus=1,
        description=(
            "Single-GPU multi-family SFT / Thinking-RFT LoRA (auto-dispatched across "
            "inkling2_loop, inkling2, qwen3_5, qwen3_5_moe, glm5_next with -100 prompt masking, "
            "completion-only logits_to_keep CE, reload parity, and verified vLLM export)"
        ),
        kind="sft",
        entrypoint="python -m nlop.sft_lora.train",
        artifact_contract=(
            "config.json",
            "run.json",
            "metrics.json",
            "metrics-summary.json",
            "samples.json",
            "adapter/",
            "adapter-vllm/ (optional verified vLLM export with remap_manifest.json)",
            "eval-inputs.local.json (local-only)",
            "eval-targets.local.json (local-only)",
        ),
        failure_behavior=(
            "Fails closed on unsupported model family, prompt-prefix drift, over-budget examples "
            "(no truncation), unmasked prompt tokens in logits_to_keep CE, vision key leakage, "
            "nonfinite/zero gradients, unchanged weights, adapter-reload mismatch, or vLLM export "
            "mismatch; writes failure.json without overwriting prior outputs."
        ),
        gpu_requirements=(
            "1 CUDA GPU with BF16 support (non-reentrant gradient checkpointing enabled by "
            "default; auto attention backend; FineGrainedFP8Config(dequantize=True) on FP8 "
            "checkpoints under --fp8-mode auto; logits_to_keep completion-only CE)."
        ),
        parity_requirements=(
            "Strict prompt/image token masking (-100) for direct SFT, raw thinking-trace RFT, "
            "and multi-turn histories; completion-only logits_to_keep CE equivalent to full "
            "masked CE; same-process HF reload logit match (rtol=1e-5, atol=1e-5); verified "
            "HF->vLLM export (zero vision keys, exact tensor count and payload SHA-256)."
        ),
        default_train_args=(
            "--model-family",
            "auto",
            "--attn-implementation",
            "auto",
            "--lora-targets",
            "auto",
            "--fp8-mode",
            "auto",
            "--image-resolution",
            "native",
            "--completion-only-logits",
            "auto",
            "--export-vllm-adapter",
        ),
    ),
    "rl_lora": Workflow(
        module="nlop.rl_lora.train",
        gpus=1,
        description=(
            "Single-GPU synchronous grouped policy-gradient LoRA with CheckpointSafeR3, "
            "sampler/replay parity gate, and isolated external RewardServer evaluation"
        ),
        kind="rl",
        entrypoint="python -m nlop.rl_lora.train",
        artifact_contract=(
            "config.json",
            "run.json",
            "metrics.json",
            "rollouts/step-*.json",
            "checkpoints/step-*/ (atomic full-state recovery with manifest.json)",
            "checkpoint-latest.json",
            "validation-probe.json",
            "adapter/",
            "adapter-vllm/ (optional verified vLLM export with remap_manifest.json)",
        ),
        failure_behavior=(
            "Fails closed on R3 parity gate failure, R3 backward LIFO stack underrun or leftover "
            "entries, nonzero lora_dropout under --gradient-checkpointing, evaluator fault or "
            "identity drift (abort-never-zero), nonfinite/zero gradients, or flat-only sessions; "
            "writes failure.json, discards in-flight groups on SIGTERM, and preserves last boundary."
        ),
        gpu_requirements=(
            "1 CUDA GPU with BF16 support (non-reentrant --gradient-checkpointing supported; "
            "external CPU RewardServer recommended for strict isolation)."
        ),
        parity_requirements=(
            "CheckpointSafeR3 records top-k expert indices per (router_idx, visit_idx) during "
            "generate() and replays them differentiably in completion_logprobs() with "
            "verify_bwd_empty() after backward; strict on-policy sampler/replay log-probability "
            "parity gate (max_abs_error <= 0.1, mean_abs_error <= 0.01) before updates."
        ),
        default_train_args=(
            "--attn-implementation",
            "auto",
            "--lora-targets",
            "auto",
            "--gradient-checkpointing",
            "--r3",
            "on",
            "--export-vllm-adapter",
        ),
    ),
    "online_grpo": Workflow(
        module="nlop.rl_lora.vllm_train",
        gpus=2,
        description=(
            "2-GPU split Online Dr. GRPO across model families (rollout GPU running persistent "
            "vLLM worker + trainer GPU running HF BF16 PEFT with CheckpointSafeR3, TIS, "
            "T=1.0 reference KL, fixed B*G denominator, and atomic step-boundary resume)"
        ),
        kind="rl",
        entrypoint="python -m nlop.rl_lora.vllm_train",
        artifact_contract=(
            "config.json",
            "grpo_metrics.jsonl",
            "grpo_summary.json",
            "checkpoints/step-*/ (atomic HF + verified vLLM adapters, optional ref_adapter, "
            "optimizer.pt, scheduler.pt, rng.pt, rng.json, checkpoint_state.json, identity.json, "
            "manifest.json)",
            "checkpoint-latest.json",
            "adapter/",
            "adapter-vllm/ (verified HF->vLLM export with remap_manifest.json)",
        ),
        failure_behavior=(
            "Fails closed on prompt token alignment divergence, cross-engine parity exceedance "
            "(when --parity-gate fail), R3 LIFO stack underrun or leftover, nonzero lora_dropout "
            "under gradient checkpointing, RewardMeasurementFault or evaluator identity drift "
            "(abort-never-zero), nonfinite/missing gradients, or vLLM export mismatch; never "
            "routes truncated thinking prose as a final completion."
        ),
        gpu_requirements=(
            "2 CUDA GPUs: GPU 0 runs persistent vLLM rollout worker with dynamic LoRARequest and "
            "enable_return_routed_experts=True (for MoE); GPU 1 runs HF BF16 PEFT with "
            "use_reentrant=False gradient checkpointing and logits_to_keep completion logprobs."
        ),
        parity_requirements=(
            "Token-exact rollout/trainer prompt alignment, cross-engine parity diagnostics "
            "(k3_kl, mean_abs, tis_clipped), family-dispatched R3 (off for dense; sigmoid/softmax "
            "+ uint8/uint16 routed experts + MoERoutingLayout), T=1.0 Schulman K3 kl_ref, fixed "
            "B*G denominator, and verified HF->vLLM export before every rollout."
        ),
        default_train_args=(
            "--model-family",
            "auto",
            "--attn-implementation",
            "auto",
            "--lora-targets",
            "auto",
            "--fp8-mode",
            "auto",
            "--image-resolution",
            "native",
            "--advantage-norm",
            "dr_grpo",
            "--r3-mode",
            "replay",
            "--tis-mode",
            "clipped",
            "--export-vllm-adapter",
        ),
    ),
    "node_sft_rft": Workflow(
        module="nlop.node_lora.fsdp_sft",
        gpus=8,
        description=(
            "Single-node multi-GPU DP=world_size FSDP2 SFT / Thinking-RFT LoRA for frontier MoE "
            "(4x or 8x GPUs with granular layer.mlp+layer FSDP2 sharding, streaming FP8->BF16 or "
            "packed NVFP4+MXFP8 torch._grouped_mm, Q-tiled Attention+RelBias, chunked lm_head, "
            "and verified BF16 vLLM export)"
        ),
        kind="sft",
        entrypoint="torchrun --standalone --nproc_per_node=8 -m nlop.node_lora.fsdp_sft",
        artifact_contract=(
            "config.json",
            "metrics.json",
            "metrics-summary.json",
            "adapter/ (HF PEFT)",
            "adapter-vllm/ (verified BF16 vLLM adapter with remap_manifest.json)",
            "eval-inputs.local.json (local-only)",
            "eval-targets.local.json (local-only)",
        ),
        failure_behavior=(
            "Fails closed on invalid family reasoning_effort, prompt-prefix drift, over-budget "
            "examples (no truncation), vision keys in LoRA, nonfinite/zero gradients reduced "
            "collectively across all FSDP2 ranks, in-place FSDP2 adapter-reload logit mismatch, "
            "or vLLM remap SHA-256 mismatch; writes failure.json on rank 0 cleanly."
        ),
        gpu_requirements=(
            "4x or 8x CUDA GPUs on one node with intra-node NCCL and BF16 support; granular "
            "layer.mlp-before-layer FSDP2 sharding, shard-grouped streaming or packed NVFP4+MXFP8 "
            "expert dequantization, and use_reentrant=False gradient checkpointing."
        ),
        parity_requirements=(
            "Exact DP=world_size global token-mean CE weighting with zero-weight dummy padding, "
            "strict -100 prompt/image masking, deterministic (T, top_k, H) FP32 slot-scatter, "
            "chunked lm_head+softcap CE equivalence, in-place FSDP2 saved/reloaded adapter logit "
            "parity (rtol=1e-5, atol=1e-5), and verified BF16 vLLM export."
        ),
        default_train_args=(
            "--reasoning-effort",
            "low",
            "--export-vllm-adapter",
        ),
    ),
    "node_online_grpo": Workflow(
        module="nlop.node_lora.fsdp_grpo",
        gpus=8,
        description=(
            "Split-node 8-GPU TP_inf + FSDP_train Online Dr. GRPO (e.g. TP2+FSDP6 or TP4+FSDP4 "
            "with VLLMRustClient hot-reload, uint16 routed experts, CheckpointSafeR3, TIS, "
            "RefAdapterSwapper, collective fail-closed barriers, and atomic FSDP2 resume)"
        ),
        kind="rl",
        entrypoint="torchrun --standalone --nproc_per_node=6 -m nlop.node_lora.fsdp_grpo",
        artifact_contract=(
            "config.json",
            "grpo_metrics.jsonl",
            "grpo_summary.json",
            "checkpoints/step-*/ (atomic HF + verified vLLM adapters, optional ref_adapter, "
            "optimizer.pt, scheduler.pt, rng.pt, rng.json, checkpoint_state.json, identity.json, "
            "manifest.json)",
            "checkpoint-latest.json",
            "adapter/ (HF PEFT)",
            "adapter-vllm/ (verified BF16 vLLM adapter with remap_manifest.json)",
        ),
        failure_behavior=(
            "Fails closed via collective dist.all_reduce(MAX) barrier before optimizer.step() on "
            "cross-engine parity exceedance (when --parity-gate fail), nonfinite/missing "
            "gradients, R3 router count mismatch or LIFO stack underrun/leftover, prompt token "
            "alignment divergence, RewardMeasurementFault or evaluator identity drift "
            "(abort-never-zero), or vLLM export/reload failure, and writes failure.json on rank 0 cleanly."
        ),
        gpu_requirements=(
            "8 CUDA GPUs on one node with intra-node NCCL: TP2/TP4 vLLM/vllm-rs rollout engine "
            "with --enable-lora and --enable-return-routed-experts + FSDP6/FSDP4 BF16 or packed "
            "NVFP4+MXFP8 PEFT learner."
        ),
        parity_requirements=(
            "Token-exact vLLM/HF prompt alignment, CheckpointSafeR3 uint8/uint16 router replay "
            "with verify_bwd_empty(), collective cross-engine parity diagnostics (k3_kl, "
            "mean_abs, tis_clipped), T=1.0 Schulman K3 kl_ref via disable_adapter() or pinned "
            "CPU RefAdapterSwapper, fixed B*G denominator scaled by world_size, and verified "
            "BF16 vLLM hot-reload before every rollout."
        ),
        default_train_args=(
            "--reasoning-effort",
            "low",
            "--advantage-norm",
            "dr_grpo",
            "--r3-mode",
            "replay",
            "--tis-mode",
            "clipped",
            "--export-vllm-adapter",
        ),
    ),
    "reward_server": Workflow(
        module="nlop.rewards.server",
        gpus=0,
        description=(
            "Domain-agnostic HTTP / spool RewardServer SDK (GET /health, POST /score, "
            "POST /v1/score, strict allow_nan=False JSON, per-batch ControlProbe self-checks, "
            "abort-never-zero fault isolation, loopback-first + Bearer auth)"
        ),
        kind="reward",
        entrypoint="python -m nlop.rewards.server",
        artifact_contract=(
            "GET /health -> {status, evaluator_identity, fault_policy, controls_count}",
            "POST /score -> {provenance: {evaluator_identity}, results, controls_passed}",
        ),
        failure_behavior=(
            "Enforces abort_never_zero: returns HTTP 400 on malformed requests, HTTP 503 (never "
            "synthesizing 0.0 rewards) on any ControlProbe failure, RewardMeasurementFault, or "
            "non-finite score, and HTTP 500 on evaluator identity drift."
        ),
        gpu_requirements="0 GPUs (CPU HTTP/spool service; optional sandbox isolation boundary).",
        parity_requirements=(
            "Pins deterministic SHA-256 evaluator_identity across all /health and /score calls "
            "and runs all registered positive and negative ControlProbes on every scored batch."
        ),
    ),
}


def workflow(name: str) -> Workflow:
    """Return the registered :class:`Workflow` contract or raise ``ValueError``."""
    try:
        return WORKFLOWS[name]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported workflow {name!r}; available: {', '.join(WORKFLOWS)}"
        ) from exc


def list_workflows(*, kind: str | None = None) -> tuple[str, ...]:
    """List registered workflow names, optionally filtered by ``kind``."""
    if kind is None:
        return tuple(WORKFLOWS)
    if kind not in _VALID_KINDS:
        raise ValueError(f"Unsupported workflow kind {kind!r}; expected one of {_VALID_KINDS}")
    return tuple(name for name, spec in WORKFLOWS.items() if spec.kind == kind)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for inspecting registered ``nlop`` workflows."""
    parser = argparse.ArgumentParser(
        prog="nlop-workflows",
        description="Inspect registered nonlocally/operator (nlop) workflow contracts.",
    )
    parser.add_argument("--list", action="store_true", help="List workflow names.")
    parser.add_argument(
        "--kind",
        choices=_VALID_KINDS,
        default=None,
        help="Optional workflow kind filter.",
    )
    parser.add_argument(
        "--workflow",
        default=None,
        help="Inspect a single workflow contract by name.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit workflow contract(s) as JSON.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.workflow is not None:
        spec = workflow(args.workflow)
        if args.json:
            print(json.dumps({args.workflow: asdict(spec)}, indent=2, sort_keys=True))
        else:
            print(f"{args.workflow} ({spec.kind}, gpus={spec.gpus}): {spec.entrypoint}")
            print(f"  module: {spec.module}")
            print(f"  description: {spec.description}")
        return

    names = list_workflows(kind=args.kind)
    if args.json:
        payload = {name: asdict(WORKFLOWS[name]) for name in names}
        print(json.dumps(payload, indent=2, sort_keys=True))
        return

    for name in names:
        spec = WORKFLOWS[name]
        print(f"{name}\tkind={spec.kind}\tgpus={spec.gpus}\t{spec.entrypoint}")


if __name__ == "__main__":
    main()
