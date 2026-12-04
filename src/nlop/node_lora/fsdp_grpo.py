"""Split-node single-node Online Dr. GRPO workflow (``node_online_grpo``: TP_inf + FSDP_train).

Architecture (e.g. ``TP2+FSDP6`` or ``TP4+FSDP4``):
  - Rollout GPUs: persistent ``vLLM`` / ``vllm-rs`` rollout server (``VLLM_USE_RUST_FRONTEND=1``)
    accessed via loopback-guarded ``VLLMRustClient`` with concurrent ``ThreadPoolExecutor``
    pipelining, ``return_routed_experts=True`` (``uint8`` or ``uint16`` for ``>256`` experts),
    and runtime ``/v1/load_lora_adapter`` / ``/v1/unload_lora_adapter`` hot-reload.
  - Trainer GPUs: granular ``layer.mlp`` + ``layer`` FSDP2 PEFT trainer executing
    heterogeneous ``DP=world_size`` waves (e.g. ``B=3, G=4`` = 12 candidates -> 2 waves of 6),
    ``CheckpointSafeR3`` replay (``sigmoid`` or ``softmax``), ``dr_grpo_sequence_loss(...) * world_size``
    cancelling FSDP2's ``1 / world_size`` gradient average, in-place ``RefAdapterSwapper``
    or ``disable_adapter()`` for ``T=1.0`` reference KL, collective ``dist.all_reduce(MAX)``
    parity/loss/grad fail-closed barrier BEFORE ``optimizer.step()``, domain-agnostic
    ``nlop.rewards.RewardBackend`` evaluation, and atomic rank-0 step-boundary checkpointing +
    full-state resume.

Importing this module uses ONLY the Python standard library and stdlib-only
``nlop`` modules; ``torch``, ``transformers``, ``peft``, ``vllm``,
``numpy``, ``PIL``, ``safetensors``, and ``wandb`` are never imported at import time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import signal
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from nlop.data import load_train_curriculum, select_step_rows
from nlop.inkling import (
    ATTN_IMPLEMENTATIONS,
    INKLING_DIRECT_GENERATION_PREFIX,
    INKLING_TEXT_MARKER,
)
from nlop.inkling import (
    normalize_reasoning_effort as normalize_inkling_effort,
)
from nlop.model_families import (
    FP8_MODES,
    IMAGE_RESOLUTION_MODES,
    MODEL_FAMILIES,
    build_image_processor_kwargs,
    detect_model_family,
    load_config_json,
    render_family_chat_prompt,
    resolve_effective_r3_mode,
    resolve_inkling_effort,
    resolve_model_family,
)
from nlop.node_lora.fsdp_loader import (
    RefAdapterSwapper,
    _param_local_view,
    _run_rank0_and_broadcast_error,
    build_fsdp2_lora_model,
    gather_and_save_peft_adapter,
    inspect_fsdp_grpo_checkpoint,
    load_fsdp_grpo_checkpoint,
    save_fsdp_grpo_checkpoint,
)
from nlop.node_lora.glm5_patches import (
    GLM5_STOP_TOKEN_IDS,
    normalize_glm5_reasoning_effort,
    render_glm5_chat_prompt,
)
from nlop.node_lora.inkling2_patches import (
    INKLING2_DEFAULT_LM_HEAD_CHUNK_SIZE,
    NODE_LORA_TARGET_PRESETS,
    chunked_completion_logprobs_fast,
    infer_inkling2_lora_preset_from_targets,
    should_use_chunked_lm_head,
)
from nlop.node_lora.vllm_rust_client import (
    VLLMRustClient,
    VLLMRustClientConfig,
    decode_and_validate_routed_experts,
)
from nlop.rewards import RewardSourceError, build_reward_backend, is_sha256_hex
from nlop.rl_lora.checkpoint import CheckpointError
from nlop.rl_lora.r3 import CheckpointSafeR3, assert_zero_lora_dropout
from nlop.rl_lora.vllm_backend import (
    GLM5_FLASH_LAYOUT,
    MoERoutingLayout,
    OffPolicyCorrectionConfig,
    cross_engine_parity_diagnostics,
    vllm_routed_experts_to_r3_snapshot,
)
from nlop.rl_lora.vllm_train import (
    ADVANTAGE_NORM_MODES,
    CONTROL_FAULT_MODES,
    DEFAULT_STAGING_KEEP_LAST,
    PARITY_GATE_MODES,
    R3_MODES,
    REWARD_BACKENDS,
    TIS_MODES,
    TOKEN_NORM_MODES,
    _collect_valid_step_items,
    _json_bytes,
    completion_logprobs_fast,
    cosine_warmup_lr_multiplier,
    dr_grpo_sequence_loss,
    prune_staging_adapters,
    resolve_token_norm,
)
from nlop.telemetry import OptionalWandbLogger, append_jsonl, atomic_write_json

# ---------------------------------------------------------------------------
# CPU-only CLI parser (aligned with nlop.rl_lora.vllm_train)
# ---------------------------------------------------------------------------


def arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Split-node single-node Online Dr. GRPO (TP_inf vLLM-rs + FSDP_train PEFT with R3, "
            "TIS, RefAdapterSwapper, and collective fail-closed barriers)."
        )
    )
    parser.add_argument(
        "--model",
        "--weights",
        dest="model",
        required=True,
        help="Pinned model ID or local weights directory.",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Immutable 40-character hexadecimal Hub commit SHA (optional for local weight dirs).",
    )
    parser.add_argument("--run-name", default="node-online-grpo")
    parser.add_argument(
        "--output-dir",
        "--out-dir",
        dest="output_dir",
        type=Path,
        required=True,
        help="Output directory for config, grpo_metrics.jsonl, grpo_summary.json, and checkpoints.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Prompt dataset directory containing JSONL prompt splits and optional images.",
    )
    parser.add_argument(
        "--curriculum-jsonl",
        type=Path,
        default=None,
        help="Optional explicit train-only curriculum JSONL (defaults to root *.jsonl in --data-dir).",
    )
    parser.add_argument(
        "--ipc-dir",
        type=Path,
        default=None,
        help="Fast node-local IPC directory for routed_experts .npy files (default: <output-dir>/ipc).",
    )
    parser.add_argument("--vllm-url", default="http://127.0.0.1:8000")
    parser.add_argument("--vllm-timeout", type=float, default=600.0)
    parser.add_argument(
        "--vllm-base-model",
        default=None,
        help="Served model name on vllm-rs (auto-detected from /v1/models when omitted).",
    )
    parser.add_argument(
        "--init-adapter",
        type=Path,
        default=None,
        help="Optional HF LoRA warm-start directory (enables RefAdapterSwapper KL reference).",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Atomic step-boundary checkpoint directory for exact full-state resume.",
    )

    # Optimization & rollout defaults
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--stop-after", type=int, default=None)
    parser.add_argument("--batch-tasks", type=int, default=3, help="Tasks per step (B, default 3).")
    parser.add_argument(
        "--group-size", type=int, default=4, help="Rollouts per task (G, default 4)."
    )
    parser.add_argument(
        "--max-tokens",
        "--max-new-tokens",
        dest="max_tokens",
        type=int,
        default=6144,
        help="Maximum completion tokens per rollout (default 6144).",
    )
    parser.add_argument("--max-length", type=int, default=16384)
    parser.add_argument("--max-image-pixels", type=int, default=256 * 28 * 28)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument(
        "--reasoning-effort",
        default="low",
        help="Reasoning effort (strictly in {'low', 'high', 'max'} for glm5_next; default 'low').",
    )
    parser.add_argument("--rollout-concurrency", type=int, default=2)
    parser.add_argument("--lr", type=float, default=8e-6)
    parser.add_argument("--min-lr", type=float, default=None)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--kl-coef", type=float, default=0.02)
    parser.add_argument("--clip-epsilon", type=float, default=0.2)
    parser.add_argument("--tis-cap", type=float, default=2.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--advantage-norm", choices=ADVANTAGE_NORM_MODES, default="dr_grpo")
    parser.add_argument("--token-norm", choices=TOKEN_NORM_MODES, default="auto")

    # Systems ablation switches & parity thresholds
    parser.add_argument("--r3-mode", choices=R3_MODES, default="replay")
    parser.add_argument("--r3", choices=("auto", "on", "off"), default=None, help=argparse.SUPPRESS)
    parser.add_argument("--tis-mode", choices=TIS_MODES, default="clipped")
    parser.add_argument("--parity-gate", choices=PARITY_GATE_MODES, default="fail")
    parser.add_argument("--max-mean-abs-err", type=float, default=0.20)
    parser.add_argument("--max-seq-abs-err", type=float, default=20.0)
    parser.add_argument("--max-k3-kl", type=float, default=0.10)
    parser.add_argument("--max-tis-clipped-frac", type=float, default=0.15)

    # Model family, LoRA, & checkpoint cadence
    parser.add_argument("--model-family", choices=MODEL_FAMILIES, default="auto")
    parser.add_argument("--fp8-mode", choices=FP8_MODES, default="auto")
    parser.add_argument("--image-resolution", choices=IMAGE_RESOLUTION_MODES, default="native")
    parser.add_argument("--attn-implementation", choices=ATTN_IMPLEMENTATIONS, default="auto")
    parser.add_argument("--lora-targets", choices=NODE_LORA_TARGET_PRESETS, default="auto")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=None)
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument(
        "--lm-head-chunk-size",
        type=int,
        default=INKLING2_DEFAULT_LM_HEAD_CHUNK_SIZE,
        help="Token chunk size for chunked lm_head + logit_softcap logprobs on large-vocab models.",
    )
    think_group = parser.add_mutually_exclusive_group()
    think_group.add_argument(
        "--enable-thinking", dest="enable_thinking", action="store_true", default=None
    )
    think_group.add_argument("--no-thinking", dest="enable_thinking", action="store_false")
    parser.add_argument("--gradient-checkpointing", action="store_true", default=True)
    parser.add_argument(
        "--no-gradient-checkpointing", dest="gradient_checkpointing", action="store_false"
    )
    parser.add_argument("--export-vllm-adapter", action="store_true", default=True)
    parser.add_argument(
        "--staging-keep-last",
        type=int,
        default=DEFAULT_STAGING_KEEP_LAST,
        help=(
            "Keep only the newest N versioned hot-reload adapter directories under "
            "<output_dir>/staging/ (0 disables pruning; prevents ~130 GB/run disk "
            "bloat during multi-hundred-step RL)."
        ),
    )
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sanity-probe", action="store_true")
    parser.add_argument("--signal-exit-on-done", action="store_true")

    # Pluggable domain-agnostic reward evaluation (nlop.rewards)
    parser.add_argument("--reward-backend", choices=REWARD_BACKENDS, default="http")
    parser.add_argument("--reward-url", default="http://127.0.0.1:8787")
    parser.add_argument("--reward-auth-token-env", default=None)
    parser.add_argument(
        "--reward-allow-non-loopback",
        action="store_true",
        default=False,
        help="Explicitly permit non-loopback HTTP RewardServer URLs.",
    )
    parser.add_argument("--spool-dir", type=Path, default=None)
    parser.add_argument(
        "--expected-evaluator-identity",
        default=None,
        help="Optional 64-hex SHA-256 evaluator_identity pinned across all reward batches.",
    )
    parser.add_argument("--reward-timeout", type=float, default=600.0)
    parser.add_argument(
        "--on-control-fault",
        choices=CONTROL_FAULT_MODES,
        default="abort",
        help="Behavior on RewardServer control fault: 'abort' (default) or 'exclude' task (never zero).",
    )
    parser.add_argument("--max-consecutive-control-faults", type=int, default=2)

    # Optional non-fatal W&B logging on rank 0 (disabled when --wandb-project is unset)
    parser.add_argument("--wandb-project", "--project", dest="wandb_project", default=None)
    parser.add_argument("--wandb-entity", "--entity", dest="wandb_entity", default=None)
    parser.add_argument("--wandb-run-name", default=None)

    args = parser.parse_args(argv)

    if args.r3 is not None:
        args.r3_mode = "off" if args.r3 == "off" else "replay"

    if args.revision is not None:
        if not re.fullmatch(r"[0-9a-fA-F]{40}", args.revision):
            parser.error("--revision must be an immutable 40-character hexadecimal commit SHA")
        args.revision = args.revision.lower()

    if args.expected_evaluator_identity is not None and not is_sha256_hex(
        args.expected_evaluator_identity
    ):
        parser.error(
            "--expected-evaluator-identity must be a 64-character lowercase SHA-256 hex digest"
        )

    if args.resume is not None and args.init_adapter is not None:
        parser.error(
            "--resume (full-state resume) and --init-adapter (fresh warm-start) are mutually exclusive"
        )

    for name, low, high in (
        ("steps", 1, 100_000),
        ("batch_tasks", 1, 128),
        ("group_size", 2, 64),
        ("max_tokens", 1, 32768),
        ("max_length", 128, 65536),
        ("lora_rank", 1, 128),
        ("lm_head_chunk_size", 1, 16384),
        ("save_every", 1, 100_000),
        ("rollout_concurrency", 1, 32),
        ("seed", 0, 2**63 - 1),
    ):
        val = getattr(args, name)
        if not low <= val <= high:
            parser.error(f"--{name.replace('_', '-')} must be in {low}..{high}")

    if args.stop_after is not None and not 1 <= args.stop_after <= args.steps:
        parser.error("--stop-after must be in 1..steps")
    if args.warmup_steps < 0:
        parser.error("--warmup-steps must be >= 0")
    if args.staging_keep_last < 0:
        parser.error("--staging-keep-last must be >= 0")

    if args.lora_alpha is None:
        args.lora_alpha = args.lora_rank * 2
    if not 1 <= args.lora_alpha <= 512:
        parser.error("--lora-alpha must be in 1..512")

    if args.min_lr is None:
        args.min_lr = min(2e-6, args.lr) if math.isfinite(args.lr) and args.lr > 0 else 0.0

    for name, low, high, allow_zero in (
        ("lr", 0.0, 0.1, False),
        ("min_lr", 0.0, 0.1, True),
        ("kl_coef", 0.0, 10.0, True),
        ("temperature", 0.0, 2.0, False),
        ("top_p", 0.0, 1.0, False),
        ("clip_epsilon", 0.0, 0.99, False),
        ("max_grad_norm", 0.0, 100.0, False),
        ("reward_timeout", 0.0, 7200.0, False),
    ):
        val = getattr(args, name)
        valid_low = val >= low if allow_zero else val > low
        if not math.isfinite(val) or not (valid_low and val <= high):
            bracket = "[" if allow_zero else "("
            parser.error(f"--{name.replace('_', '-')} must be finite and in {bracket}{low},{high}]")
    if args.min_lr > args.lr:
        parser.error("--min-lr must be <= --lr")
    if not math.isfinite(args.tis_cap) or args.tis_cap <= 1.0:
        parser.error("--tis-cap must be finite and > 1.0")
    if args.top_k < -1:
        parser.error("--top-k must be >= -1")
    if args.max_tokens > args.max_length:
        parser.error("--max-tokens must be <= --max-length")

    if args.model_family == "glm5_next":
        try:
            args.reasoning_effort = normalize_glm5_reasoning_effort(args.reasoning_effort)
        except ValueError as exc:
            parser.error(str(exc))
    elif args.model_family == "auto":
        detected = detect_model_family(weights_dir=args.model)
        if detected is not None:
            try:
                if detected.name == "glm5_next":
                    args.reasoning_effort = normalize_glm5_reasoning_effort(args.reasoning_effort)
                else:
                    normalize_inkling_effort(args.reasoning_effort)
            except ValueError as exc:
                parser.error(str(exc))
        elif "inkling" in str(args.model).lower():
            try:
                normalize_inkling_effort(args.reasoning_effort)
            except ValueError as exc:
                parser.error(str(exc))
        else:
            try:
                args.reasoning_effort = normalize_glm5_reasoning_effort(args.reasoning_effort)
            except ValueError as exc:
                parser.error(str(exc))
    else:
        try:
            normalize_inkling_effort(args.reasoning_effort)
        except ValueError as exc:
            parser.error(str(exc))

    if args.model_family != "auto":
        explicit_family = resolve_model_family(args.model_family)
        args.r3_mode = resolve_effective_r3_mode(args.r3_mode, explicit_family)

    args.resolved_token_norm = resolve_token_norm(args.advantage_norm, args.token_norm)
    args.max_new_tokens = args.max_tokens
    return args


# ---------------------------------------------------------------------------
# Pure-Python DP wave splitting, dummy-wave padding, and collective barrier
# ---------------------------------------------------------------------------


def plan_grpo_waves(
    valid_items: Sequence[tuple[Mapping[str, Any], Mapping[str, Any], float]],
    world_size: int,
) -> list[list[dict[str, Any]]]:
    """Partition valid GRPO candidates into heterogeneous ``world_size``-wide FSDP2 waves.

    - Each wave has exactly ``world_size`` slots (one per FSDP rank).
    - Real slots carry ``is_real=True`` and ``loss_scale=float(world_size)`` so FSDP2's
      ``1 / world_size`` gradient averaging yields the exact ``1 / (B * G)`` batch sum.
    - Uneven tail waves (e.g. 8 candidates on ``world_size=6`` -> wave 1 has 2 real + 4 dummy)
      pad trailing slots with ``is_real=False``, ``loss_scale=0.0``, using the **shortest**
      real candidate as the dummy template so padded ranks execute identical FSDP2 & R3
      collectives without creating a straggler or altering gradients/metrics.
    """
    if type(world_size) is not int or world_size < 1:
        raise ValueError(f"world_size must be a positive int, got {world_size!r}")
    if not valid_items:
        return []

    def _make_slot(
        prompt: Mapping[str, Any],
        vc: Mapping[str, Any],
        adv: float,
        *,
        is_real: bool,
    ) -> dict[str, Any]:
        return {
            "is_real": is_real,
            "task_id": str(prompt["id"]),
            "candidate_id": str(vc["candidate_id"]),
            "token_ids": [int(t) for t in vc["token_ids"]],
            "old_logprobs": [float(x) for x in vc["old_logprobs"]],
            "advantage": float(adv) if is_real else 0.0,
            "loss_scale": float(world_size) if is_real else 0.0,
            "routed_experts_path": vc.get("routed_experts_path"),
            "routed_experts_b64": vc.get("routed_experts_b64"),
        }

    # Shortest valid candidate serves as dummy template so dummy ranks never become stragglers.
    shortest_prompt, shortest_vc, _ = min(valid_items, key=lambda item: len(item[1]["token_ids"]))

    waves: list[list[dict[str, Any]]] = []
    for start in range(0, len(valid_items), world_size):
        chunk = valid_items[start : start + world_size]
        wave = [_make_slot(p, vc, adv, is_real=True) for p, vc, adv in chunk]
        while len(wave) < world_size:
            wave.append(_make_slot(shortest_prompt, shortest_vc, 0.0, is_real=False))
        waves.append(wave)
    return waves


def collective_fail_closed_barrier(
    *,
    local_parity_failed: bool,
    local_nonfinite_grad: bool,
    local_missing_grad: bool = False,
    local_nonfinite_loss: bool = False,
    parity_gate: str = "fail",
    all_reduce_max_fn: Callable[[list[int]], list[int]] | None = None,
    device: Any | None = None,
) -> dict[str, Any]:
    """Collectively reduce parity, loss & gradient fault flags via MAX before ``optimizer.step()``.

    Guarantees that NO rank ever raises mid-wave (deadlocking NCCL) and that ALL
    ranks observe the exact same abort decision before mutating optimizer/weights.
    """
    if parity_gate not in PARITY_GATE_MODES:
        raise ValueError(f"Unsupported parity_gate: {parity_gate!r}")

    local_vec = [
        1 if (local_parity_failed and parity_gate == "fail") else 0,
        1 if local_nonfinite_grad else 0,
        1 if local_missing_grad else 0,
        1 if local_nonfinite_loss else 0,
    ]
    if all_reduce_max_fn is not None:
        reduced = [int(x) for x in all_reduce_max_fn(local_vec)]
    else:
        import torch
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            t = torch.tensor(local_vec, dtype=torch.int64, device=device)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            reduced = [int(x) for x in t.tolist()]
        else:
            reduced = list(local_vec)

    if len(reduced) == 3:
        reduced.append(0)
    if len(reduced) != 4:
        raise ValueError(f"Expected 3 or 4 reduced barrier flags, got {len(reduced)}")

    parity_abort = reduced[0] > 0
    nonfinite_grad = reduced[1] > 0
    missing_grad = reduced[2] > 0
    nonfinite_loss = reduced[3] > 0
    reasons: list[str] = []
    if parity_abort:
        reasons.append("cross-engine parity gate failed on >=1 FSDP rank")
    if nonfinite_loss:
        reasons.append("non-finite loss/logprobs or ratio overflow detected on >=1 FSDP rank")
    if nonfinite_grad:
        reasons.append("non-finite LoRA gradients detected on >=1 FSDP rank")
    if missing_grad:
        reasons.append("missing LoRA gradients detected on >=1 FSDP rank")

    return {
        "parity_abort": parity_abort,
        "nonfinite_loss": nonfinite_loss,
        "nonfinite_grad": nonfinite_grad,
        "missing_grad": missing_grad,
        "should_abort": bool(reasons),
        "reasons": reasons,
    }


def build_node_grpo_identity(
    args: argparse.Namespace,
    *,
    curriculum_sha256: str,
    ref_mode: str,
    init_adapter_sha256: str | None,
    lora_rank: int,
    lora_alpha: int,
    target_modules: Sequence[str],
    model_family: str,
    effective_r3_mode: str,
    world_size: int,
) -> dict[str, Any]:
    """Immutable run identity bound into every FSDP2 GRPO step-boundary checkpoint."""
    return {
        "workflow": "node_online_grpo",
        "model": str(args.model),
        "model_family": str(model_family),
        "revision": args.revision,
        "world_size": int(world_size),
        "curriculum_sha256": curriculum_sha256,
        "ref_mode": ref_mode,
        "init_adapter_sha256": init_adapter_sha256,
        "total_steps": int(args.steps),
        "batch_tasks": int(args.batch_tasks),
        "group_size": int(args.group_size),
        "max_tokens": int(args.max_tokens),
        "temperature": float(args.temperature),
        "top_p": float(args.top_p),
        "top_k": int(args.top_k),
        "reasoning_effort": str(args.reasoning_effort),
        "enable_thinking": getattr(args, "enable_thinking", None),
        "fp8_mode": str(args.fp8_mode),
        "image_resolution": str(args.image_resolution),
        "lr": float(args.lr),
        "min_lr": float(args.min_lr),
        "warmup_steps": int(args.warmup_steps),
        "kl_coef": float(args.kl_coef),
        "clip_epsilon": float(args.clip_epsilon),
        "tis_cap": float(args.tis_cap),
        "max_grad_norm": float(args.max_grad_norm),
        "advantage_norm": str(args.advantage_norm),
        "token_norm": str(args.resolved_token_norm),
        "r3_mode": str(effective_r3_mode),
        "tis_mode": str(args.tis_mode),
        "parity_gate": str(args.parity_gate),
        "lora_rank": int(lora_rank),
        "lora_alpha": int(lora_alpha),
        "lora_targets": sorted(str(t) for t in target_modules),
        "precision": str(args.precision),
        "seed": int(args.seed),
    }


def validate_node_resume_precheck(
    resumed_meta: Mapping[str, Any],
    args: argparse.Namespace,
    *,
    curriculum_sha256: str,
    world_size: int,
) -> None:
    """Fail fast on resume objective/config mismatches before loading large model weights."""
    saved_identity = resumed_meta["identity"]
    saved_state = resumed_meta["state"]
    if int(saved_state["global_step"]) > int(args.steps):
        raise CheckpointError(
            f"Resume checkpoint step {saved_state['global_step']} exceeds --steps {args.steps}"
        )
    expected_eval_id = getattr(args, "expected_evaluator_identity", None)
    saved_eval_id = saved_state.get("evaluator_identity")
    if (
        expected_eval_id is not None
        and saved_eval_id is not None
        and saved_eval_id != expected_eval_id
    ):
        raise RewardSourceError(
            f"Resumed checkpoint evaluator_identity {saved_eval_id} disagrees with "
            f"--expected-evaluator-identity {expected_eval_id}"
        )
    req_family = str(args.model_family)
    local_cfg = load_config_json(args.model) if Path(str(args.model)).is_dir() else None
    if req_family != "auto":
        precheck_family = req_family
    elif local_cfg is not None:
        precheck_family = resolve_model_family("auto", config=local_cfg).name
    else:
        precheck_family = str(saved_identity.get("model_family", "glm5_next"))

    effective_r3 = resolve_effective_r3_mode(str(args.r3_mode), precheck_family)
    expected = build_node_grpo_identity(
        args,
        curriculum_sha256=curriculum_sha256,
        ref_mode=str(saved_state["ref_mode"]),
        init_adapter_sha256=saved_state.get("init_adapter_sha256"),
        lora_rank=int(saved_identity["lora_rank"]),
        lora_alpha=int(saved_identity["lora_alpha"]),
        target_modules=saved_identity["lora_targets"],
        model_family=precheck_family,
        effective_r3_mode=effective_r3,
        world_size=world_size,
    )
    if _json_bytes(saved_identity) != _json_bytes(expected):
        raise CheckpointError(
            "Checkpoint identity does not match requested node_online_grpo objective/config"
        )


# ---------------------------------------------------------------------------
# Runtime helpers (device transfer, R3 loading, distributed init)
# ---------------------------------------------------------------------------


def _full_scalar(val: Any) -> float:
    if hasattr(val, "full_tensor"):
        return float(val.full_tensor().item())
    if hasattr(val, "item"):
        return float(val.item())
    return float(val)


def _load_slot_r3_snapshot(
    slot: Mapping[str, Any],
    *,
    r3: CheckpointSafeR3,
    moe_layout: MoERoutingLayout,
) -> dict[tuple[int, int], Any]:
    routed_path = slot.get("routed_experts_path")
    if routed_path:
        import numpy as np

        routed = np.load(str(routed_path))
        return vllm_routed_experts_to_r3_snapshot(
            routed,
            router_keys_by_layer=r3.router_indices,
            layout=moe_layout,
            as_torch=True,
        )
    routed_b64 = slot.get("routed_experts_b64")
    if isinstance(routed_b64, str) and routed_b64:
        _shape, _descr, nested = decode_and_validate_routed_experts(
            routed_b64,
            prompt_tokens=len(slot["prompt_ids"]),
            completion_tokens=len(slot["token_ids"]),
            prompt_start=0,
            layout=moe_layout,
        )
        return vllm_routed_experts_to_r3_snapshot(
            nested,
            router_keys_by_layer=r3.router_indices,
            layout=moe_layout,
            as_torch=True,
        )
    raise RuntimeError(
        f"R3 replay requested for candidate {slot.get('candidate_id')!r} but no routed_experts "
        "path or base64 payload was provided"
    )


def _init_distributed() -> tuple[int, int, int, Any, Any, bool]:
    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    if not torch.cuda.is_available():
        raise RuntimeError("node_online_grpo requires allocated CUDA GPUs")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("node_online_grpo requires BF16-capable CUDA GPUs")

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    created_pg = False
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", device_id=device)
        created_pg = True
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    mesh = init_device_mesh("cuda", (world_size,))
    return rank, local_rank, world_size, device, mesh, created_pg


def _broadcast_object_from_rank0(obj: Any, *, rank: int) -> Any:
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        return obj
    box = [obj if rank == 0 else None]
    dist.broadcast_object_list(box, src=0)
    return box[0]


def _render_node_grpo_prompt_and_flags(
    family: Any,
    processor: Any,
    content: Any,
    *,
    reasoning_effort: str | float | int | None,
    enable_thinking: bool | None,
) -> tuple[str, bool, bool]:
    """Render HF prompt matching ``vllm-rs`` ``/v1/chat/completions`` and return ``(prompt, prefilled_open, prefilled_text)``.

    For Inkling families, passes ``raw_completion=True`` so ``render_chat_prompt`` NEVER
    appends ``<|message_model|><|content_text|>`` when thinking is disabled (matching
    ``vllm-rs`` ``chat_template.jinja`` and ``classify_rollout_candidate(..., prefilled_text=False)``).
    """
    if family.name == "glm5_next":
        hf_prompt = render_glm5_chat_prompt(
            processor,
            [{"role": "user", "content": content}],
            reasoning_effort=reasoning_effort,
            clear_thinking=True,
        )
    else:
        hf_prompt = render_family_chat_prompt(
            family,
            processor,
            [{"role": "user", "content": content}],
            reasoning_effort=reasoning_effort,
            enable_thinking=enable_thinking,
            raw_completion=bool(family.is_inkling),
        )
    prefilled_open = False if family.is_inkling else hf_prompt.rstrip().endswith("<think>")
    prefilled_text = bool(
        family.is_inkling
        and (
            hf_prompt.endswith(INKLING_DIRECT_GENERATION_PREFIX)
            or hf_prompt.rstrip().endswith(INKLING_TEXT_MARKER)
        )
    )
    return hf_prompt, prefilled_open, prefilled_text


def _resolve_resume_lora_targets(
    requested_lora_targets: str,
    *,
    family_name: str,
    resumed_meta: Mapping[str, Any] | None,
) -> str:
    if resumed_meta is not None and requested_lora_targets == "auto" and family_name == "inkling2":
        inferred = infer_inkling2_lora_preset_from_targets(
            resumed_meta["identity"].get("lora_targets")
        )
        if inferred is not None:
            return inferred
    return str(requested_lora_targets)


# ---------------------------------------------------------------------------
# Main split-node TP_inf + FSDP_train Online Dr. GRPO experiment loop
# ---------------------------------------------------------------------------


def experiment(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import torch.distributed as dist
    from PIL import Image
    from transformers import AutoConfig, AutoProcessor, AutoTokenizer

    rank, _local_rank, world_size, device, mesh, created_pg = _init_distributed()
    wb = OptionalWandbLogger(run=None)
    reward_backend: Any = None
    r3: CheckpointSafeR3 | None = None
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    stop_requested = False

    def _on_sigterm(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, _on_sigterm)

    output_dir = args.output_dir.resolve()
    staging_dir = output_dir / "staging"
    checkpoints_dir = output_dir / "checkpoints"
    ipc_dir = (args.ipc_dir or (output_dir / "ipc")).resolve()

    def _make_dirs_on_rank0() -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        staging_dir.mkdir(parents=True, exist_ok=True)
        checkpoints_dir.mkdir(parents=True, exist_ok=True)
        ipc_dir.mkdir(parents=True, exist_ok=True)

    _run_rank0_and_broadcast_error(_make_dirs_on_rank0, rank=rank, context="output directory setup")

    def _to_device(batch: dict[str, Any]) -> dict[str, Any]:
        return {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}

    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

        curriculum_rows, curriculum_sha256 = load_train_curriculum(
            args.data_dir, args.curriculum_jsonl
        )
        rows_by_id = {str(r["id"]): r for r in curriculum_rows}

        resumed_meta: dict[str, Any] | None = None
        ref_adapter_src_dir: Path | None = None
        if args.resume is not None:
            resumed_meta = inspect_fsdp_grpo_checkpoint(args.resume)
            validate_node_resume_precheck(
                resumed_meta, args, curriculum_sha256=curriculum_sha256, world_size=world_size
            )
            ref_mode = str(resumed_meta["state"]["ref_mode"])
            init_adapter_sha256 = resumed_meta["state"].get("init_adapter_sha256")
            if ref_mode == "ref_adapter":
                ref_adapter_src_dir = args.resume / "ref_adapter"
        elif args.init_adapter is not None:
            ref_mode = "ref_adapter"
            init_weights = args.init_adapter / "adapter_model.safetensors"
            if not init_weights.is_file():
                raise FileNotFoundError(f"Missing --init-adapter weights: {init_weights}")
            init_adapter_sha256 = hashlib.sha256(init_weights.read_bytes()).hexdigest()
            ref_adapter_src_dir = args.init_adapter
        else:
            ref_mode = "disable_adapter"
            init_adapter_sha256 = None

        load_kwargs: dict[str, Any] = {"trust_remote_code": False}
        if Path(str(args.model)).is_dir():
            load_kwargs["local_files_only"] = True
        if args.revision is not None:
            load_kwargs["revision"] = args.revision

        t_load0 = time.perf_counter()
        config = AutoConfig.from_pretrained(str(args.model), **load_kwargs)
        family = resolve_model_family(args.model_family, config=config)
        if family.name == "glm5_next":
            args.reasoning_effort = normalize_glm5_reasoning_effort(args.reasoning_effort)
        elif family.is_inkling:
            normalize_inkling_effort(args.reasoning_effort)
        effective_r3_mode = resolve_effective_r3_mode(args.r3_mode, family)
        args.r3_mode = effective_r3_mode

        has_vision_config = hasattr(config, "vision_config")
        img_proc_kwargs = (
            build_image_processor_kwargs(
                family,
                image_resolution=args.image_resolution,
                max_image_pixels=args.max_image_pixels,
            )
            if has_vision_config
            else {}
        )
        if has_vision_config:
            processor = AutoProcessor.from_pretrained(
                str(args.model), **load_kwargs, **img_proc_kwargs
            )
        else:
            try:
                processor = AutoProcessor.from_pretrained(str(args.model), **load_kwargs)
            except Exception:  # noqa: BLE001
                processor = AutoTokenizer.from_pretrained(str(args.model), **load_kwargs)

        # Build granular FSDP2 model + stream checkpoint weights.
        # On --resume, preserve the checkpoint's recorded LoRA rank/alpha and Inkling2 target
        # preset (e.g. attn7 or inkling-qv) so resumed runs match checkpoint identity cleanly.
        build_lora_rank = (
            int(resumed_meta["identity"]["lora_rank"])
            if resumed_meta is not None
            else int(args.lora_rank)
        )
        build_lora_alpha = (
            int(resumed_meta["identity"]["lora_alpha"])
            if resumed_meta is not None
            else int(args.lora_alpha)
        )
        build_lora_targets = _resolve_resume_lora_targets(
            str(args.lora_targets), family_name=family.name, resumed_meta=resumed_meta
        )
        built = build_fsdp2_lora_model(
            args.model,
            mesh=mesh,
            device=device,
            lora_rank=build_lora_rank,
            lora_alpha=build_lora_alpha,
            lora_dropout=0.0,
            attn_implementation=args.attn_implementation,
            lora_targets=build_lora_targets,
            gradient_checkpointing=args.gradient_checkpointing,
            init_adapter=args.init_adapter if args.resume is None else None,
            model_family=family.name,
            revision=args.revision,
            seed=args.seed,
            rank=rank,
        )
        model = built["model"]
        trainable: dict[str, Any] = built["trainable"]
        target_modules: list[str] = built["target_modules"]
        loader_spec = built["loader_spec"]
        lora_rank = int(built["lora_rank"])
        lora_alpha = int(built["lora_alpha"])
        use_chunked_lm_head = bool(
            loader_spec.use_chunked_lm_head or should_use_chunked_lm_head(model, config)
        )

        def _compute_completion_logprobs(
            prompt_obj: Mapping[str, Any],
            tokens: Sequence[int],
            *,
            temperature: float,
        ) -> tuple[Any, Any]:
            if use_chunked_lm_head:
                return chunked_completion_logprobs_fast(
                    model,
                    prompt_obj,
                    tokens,
                    temperature=temperature,
                    device_transfer=_to_device,
                    chunk_size=args.lm_head_chunk_size,
                )
            return completion_logprobs_fast(
                model,
                prompt_obj,
                tokens,
                temperature=temperature,
                device_transfer=_to_device,
            )

        # Pre-slice frozen ref adapter shards for in-place RefAdapterSwapper.
        ref_swapper: RefAdapterSwapper | None = None
        if ref_mode == "ref_adapter":
            assert ref_adapter_src_dir is not None
            ref_swapper = RefAdapterSwapper(
                model, ref_adapter_dir=ref_adapter_src_dir, adapter_name="default", pin_memory=True
            )

        optimizer = torch.optim.AdamW(
            trainable.values(), lr=args.lr, weight_decay=0.0, betas=(0.9, 0.95)
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda s: cosine_warmup_lr_multiplier(
                s,
                total_steps=args.steps,
                warmup_steps=args.warmup_steps,
                lr=args.lr,
                min_lr=args.min_lr,
            ),
        )

        moe_layout = family.build_moe_layout(config) or GLM5_FLASH_LAYOUT
        if effective_r3_mode == "replay":
            r3 = CheckpointSafeR3(
                model,
                router_class_names=family.router_class_names,
                scoring_func=family.r3_scoring_func,
                cast_weights_to_logits_dtype=family.r3_cast_weights_to_logits_dtype,
                norm_topk_prob=family.r3_norm_topk_prob,
                require_routers=True,
            )
            if r3.router_count != moe_layout.num_moe_layers:
                raise RuntimeError(
                    f"R3 router count ({r3.router_count}) disagrees with {family.name!r} "
                    f"MoERoutingLayout.num_moe_layers ({moe_layout.num_moe_layers})"
                )

        run_identity = build_node_grpo_identity(
            args,
            curriculum_sha256=curriculum_sha256,
            ref_mode=ref_mode,
            init_adapter_sha256=init_adapter_sha256,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            target_modules=target_modules,
            model_family=family.name,
            effective_r3_mode=effective_r3_mode,
            world_size=world_size,
        )

        expected_eval_id = getattr(args, "expected_evaluator_identity", None)
        identity_box: dict[str, Any] = {"evaluator_identity": expected_eval_id}
        parent_run: dict[str, Any] | None = None
        active_vllm_dir: Path | None = None

        def _export_and_verify_vllm(hf_dir: Path, vllm_dir: Path) -> dict[str, Any]:
            info = loader_spec.export_vllm_adapter(hf_dir, vllm_dir, overwrite=True)
            loader_spec.verify_vllm_adapter(vllm_dir, expected_hf_dir=hf_dir)
            return info

        if args.resume is not None:
            restored = load_fsdp_grpo_checkpoint(
                args.resume,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                expected_identity=run_identity,
                device=device,
                vllm_verifier=loader_spec.verify_vllm_adapter,
            )
            cursor_state = dict(restored["state"])
            if int(cursor_state["global_step"]) > args.steps:
                raise CheckpointError(
                    f"Resume checkpoint step {cursor_state['global_step']} exceeds --steps {args.steps}"
                )
            saved_eval_id = cursor_state.get("evaluator_identity")
            if (
                expected_eval_id is not None
                and saved_eval_id is not None
                and saved_eval_id != expected_eval_id
            ):
                raise RewardSourceError(
                    f"Resumed checkpoint evaluator_identity {saved_eval_id} disagrees with "
                    f"--expected-evaluator-identity {expected_eval_id}"
                )
            identity_box["evaluator_identity"] = saved_eval_id or expected_eval_id
            parent_run = cursor_state.get("wandb_run")
            active_vllm_dir = Path(restored["vllm_adapter_dir"])
        else:
            order = list(range(len(curriculum_rows)))
            if args.curriculum_jsonl is None:
                random.Random(args.seed).shuffle(order)
            cursor_state = {
                "global_step": 0,
                "policy_version": 0,
                "optimizer_steps": 0,
                "curriculum_cursor": 0,
                "curriculum_order": order,
                "epoch": 0,
                "ref_mode": ref_mode,
                "init_adapter_sha256": init_adapter_sha256,
                "evaluator_identity": expected_eval_id,
                "wandb_run": None,
                "parent_run": None,
            }
            hf_v0 = gather_and_save_peft_adapter(
                model, staging_dir / "hf_v000000", adapter_name="default", rank=rank, overwrite=True
            )
            vllm_v0 = staging_dir / "vllm_v000000"
            _run_rank0_and_broadcast_error(
                lambda: _export_and_verify_vllm(hf_v0, vllm_v0),
                rank=rank,
                context="initial v0 vLLM adapter export",
            )
            active_vllm_dir = vllm_v0

        init_local_snap = {
            n: _param_local_view(p).detach().float().cpu().clone() for n, p in trainable.items()
        }
        load_s = time.perf_counter() - t_load0

        # Rank 0 connects to vLLM-rs server + domain-agnostic reward backend + optional W&B.
        vllm_client: VLLMRustClient | None = None
        vllm_health: dict[str, Any] = {}
        active_adapter_name: str | None = None
        vllm_v0_name: str = f"policy-v{int(cursor_state['policy_version']):06d}"

        startup_status: dict[str, Any] = {"status": "ok"}
        if rank == 0:
            try:
                probe_client = VLLMRustClient(
                    VLLMRustClientConfig(
                        base_url=args.vllm_url,
                        base_model=args.vllm_base_model or str(args.model),
                        timeout_seconds=args.vllm_timeout,
                        model_family=family.name,
                        layout=moe_layout,
                        max_concurrency=args.rollout_concurrency,
                    )
                )
                vllm_health = probe_client.wait_ready(timeout_s=args.vllm_timeout)
                served_models = vllm_health.get("models") or []
                resolved_base_model = args.vllm_base_model or (
                    served_models[0] if served_models else str(args.model)
                )
                vllm_client = VLLMRustClient(
                    VLLMRustClientConfig(
                        base_url=args.vllm_url,
                        base_model=resolved_base_model,
                        timeout_seconds=args.vllm_timeout,
                        model_family=family.name,
                        layout=moe_layout,
                        max_concurrency=args.rollout_concurrency,
                    )
                )
                assert active_vllm_dir is not None
                if vllm_v0_name in served_models:
                    vllm_client.unload_lora_adapter(vllm_v0_name)
                vllm_client.load_lora_adapter(vllm_v0_name, active_vllm_dir, load_inplace=False)
                active_adapter_name = vllm_v0_name
                prune_staging_adapters(
                    staging_dir,
                    keep_last=args.staging_keep_last,
                    protected={active_vllm_dir},
                )

                reward_backend = build_reward_backend(args)
                wb = OptionalWandbLogger.create(
                    project=args.wandb_project,
                    entity=args.wandb_entity,
                    name=args.wandb_run_name or args.run_name,
                    config={
                        **run_identity,
                        "run_name": args.run_name,
                        "staging_keep_last": args.staging_keep_last,
                        "vllm_health": vllm_health,
                    },
                )
                atomic_write_json(
                    output_dir / "config.json",
                    {
                        "identity": run_identity,
                        "run_name": args.run_name,
                        "model_family": family.name,
                        "world_size": world_size,
                        "attn_implementation": built["attn_implementation"],
                        "vision_attn_implementation": built.get("vision_attn_implementation"),
                        "lora_targets_preset": built.get("lora_targets_preset", args.lora_targets),
                        "chunked_lm_head": use_chunked_lm_head,
                        "lm_head_chunk_size": args.lm_head_chunk_size,
                        "kda_patched": built["kda_patched"],
                        "r3_router_count": r3.router_count if r3 is not None else 0,
                        "ref_swapper_mib_per_rank": (
                            round(ref_swapper.bytes_per_rank / 2**20, 2)
                            if ref_swapper is not None
                            else 0.0
                        ),
                        "image_processor_kwargs": img_proc_kwargs,
                        "staging_keep_last": args.staging_keep_last,
                        "load_seconds": round(load_s, 2),
                        "load_stats": built["load_stats"],
                        "resumed_from": str(args.resume) if args.resume else None,
                        "vllm_health": vllm_health,
                        "wandb_enabled": wb.enabled,
                    },
                )
            except BaseException as exc:
                startup_status = {
                    "status": "error",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
                _broadcast_object_from_rank0(startup_status, rank=rank)
                raise
        startup_status = _broadcast_object_from_rank0(startup_status, rank=rank)
        if startup_status["status"] != "ok":
            raise RuntimeError(
                f"Rank 0 vLLM/reward startup failed ({startup_status['error_type']}): "
                f"{startup_status['error']}"
            )

        off_policy_cfg = OffPolicyCorrectionConfig(
            mode="tis_clipped_pg",
            tis_cap=args.tis_cap,
            max_mean_abs_logprob_diff=args.max_mean_abs_err,
            max_seq_abs_logprob_diff=args.max_seq_abs_err,
            max_k3_kl=args.max_k3_kl,
            max_clipped_fraction=args.max_tis_clipped_frac,
            require_routed_experts=(effective_r3_mode == "replay"),
        )

        prompt_cache: dict[str, dict[str, Any]] = {}

        def get_encoded_prompt(task_id: str) -> dict[str, Any]:
            if task_id not in prompt_cache:
                row = rows_by_id[task_id]
                img_rel = row.get("image") or row.get("image_path")
                has_img = bool(img_rel)
                if has_img and not has_vision_config:
                    raise ValueError(
                        f"Row {task_id!r} includes an image, but model config has no vision_config"
                    )
                content: Any = (
                    [{"type": "image"}, {"type": "text", "text": str(row["prompt"])}]
                    if has_img
                    else str(row["prompt"])
                )
                hf_prompt, prefilled_open, prefilled_text = _render_node_grpo_prompt_and_flags(
                    family,
                    processor,
                    content,
                    reasoning_effort=args.reasoning_effort,
                    enable_thinking=args.enable_thinking,
                )
                proc_kwargs: dict[str, Any] = {
                    "text": [hf_prompt],
                    "return_tensors": "pt",
                    "padding": False,
                    "truncation": False,
                }
                img_path_str: str | None = None
                if has_img:
                    raw_p = Path(str(img_rel))
                    img_path = (raw_p if raw_p.is_absolute() else (args.data_dir / raw_p)).resolve(
                        strict=True
                    )
                    img_path_str = str(img_path)
                    with Image.open(img_path) as im:
                        proc_kwargs["images"] = [im.convert("RGB")]
                batch = dict(processor(**proc_kwargs))
                prompt_toks = int(batch["input_ids"].shape[1])
                if prompt_toks >= args.max_length:
                    raise ValueError(
                        f"Prompt {task_id!r} has {prompt_toks} tokens >= --max-length={args.max_length}"
                    )
                raw_meta = row.get("metadata")
                cand_meta: dict[str, Any] = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
                for extra_key in ("ground_truth", "tests", "entry_point", "dataset"):
                    if (
                        extra_key in row
                        and row[extra_key] is not None
                        and extra_key not in cand_meta
                    ):
                        cand_meta[extra_key] = row[extra_key]
                prompt_cache[task_id] = {
                    "id": task_id,
                    "level": row.get("level"),
                    "prompt_text": str(row["prompt"]),
                    "metadata": cand_meta or None,
                    "vllm_prompt": hf_prompt,
                    "prefilled_open": prefilled_open,
                    "prefilled_text": prefilled_text,
                    "image_path": img_path_str,
                    "batch": batch,
                    "prompt_ids": batch["input_ids"][0].tolist(),
                    "tokens": prompt_toks,
                }
            return prompt_cache[task_id]

        metrics_path = output_dir / "grpo_metrics.jsonl"
        history: list[dict[str, Any]] = []
        saved_ckpts: list[dict[str, Any]] = []
        consecutive_control_faults = 0
        probe_report: dict[str, Any] | None = None
        t_run0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(device)

        start_global_step = int(cursor_state["global_step"])
        target_end_step = (
            min(args.steps, start_global_step + args.stop_after)
            if args.stop_after is not None
            else args.steps
        )
        fixed_batch_denom = args.batch_tasks * args.group_size

        for global_step in range(start_global_step + 1, target_end_step + 1):
            stop_t = torch.tensor([1 if stop_requested else 0], dtype=torch.int64, device=device)
            dist.all_reduce(stop_t, op=dist.ReduceOp.MAX)
            if stop_t.item() > 0:
                stop_requested = True
                break

            t_step0 = time.perf_counter()
            step_ipc_dir = ipc_dir / f"step_{global_step:06d}"

            # 1. Rank 0 orchestrates vLLM-rs rollouts + domain-agnostic reward scoring.
            step_pack: dict[str, Any] | None = None
            scored_pack: dict[str, Any] | None = None
            step_prompts_r0: list[dict[str, Any]] = []
            t_roll = 0.0
            t_score = 0.0
            vllm_tok_per_s = 0.0

            if rank == 0:
                try:
                    assert vllm_client is not None
                    step_rows = select_step_rows(
                        curriculum_rows,
                        cursor_state=cursor_state,
                        batch_tasks=args.batch_tasks,
                        seed=args.seed,
                    )
                    step_prompts_r0 = [get_encoded_prompt(str(r["id"])) for r in step_rows]
                    vllm_tasks_req = [
                        {
                            "task_id": p["id"],
                            "prompt_text": p["prompt_text"],
                            "image_path": p["image_path"],
                            "expected_prompt_token_ids": p["prompt_ids"],
                            "prefilled_open": p["prefilled_open"],
                            "prefilled_text": p["prefilled_text"],
                        }
                        for p in step_prompts_r0
                    ]
                    stop_ids = (
                        GLM5_STOP_TOKEN_IDS if family.name == "glm5_next" else family.stop_token_ids
                    )
                    vllm_effort = (
                        resolve_inkling_effort(
                            args.reasoning_effort, enable_thinking=args.enable_thinking
                        )
                        if family.is_inkling
                        else args.reasoning_effort
                    )
                    vllm_resp = vllm_client.generate_batch(
                        vllm_tasks_req,
                        adapter_name=active_adapter_name,
                        group_size=args.group_size,
                        policy_version=cursor_state["policy_version"],
                        step=global_step,
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        top_k=args.top_k,
                        reasoning_effort=vllm_effort,
                        stop_token_ids=stop_ids,
                        return_routed_experts=(effective_r3_mode == "replay"),
                        routed_ipc_dir=step_ipc_dir if effective_r3_mode == "replay" else None,
                        max_concurrency=args.rollout_concurrency,
                        seed=args.seed + global_step * 97,
                    )
                    t_roll = float(vllm_resp["elapsed_seconds"])
                    vllm_tok_per_s = float(vllm_resp["throughput_tok_per_s"])

                    t_sc0 = time.perf_counter()
                    scored_pack = _collect_valid_step_items(
                        step_prompts=step_prompts_r0,
                        vllm_tasks=vllm_resp["tasks"],
                        reward_backend=reward_backend,
                        global_step=global_step,
                        policy_version=cursor_state["policy_version"],
                        advantage_norm=args.advantage_norm,
                        on_control_fault=args.on_control_fault,
                        max_consecutive_control_faults=args.max_consecutive_control_faults,
                        identity_box=identity_box,
                        consecutive_control_faults=consecutive_control_faults,
                        family=family,
                        enable_thinking=args.enable_thinking,
                    )
                    consecutive_control_faults = scored_pack["consecutive_control_faults"]
                    t_score = time.perf_counter() - t_sc0

                    valid_items = scored_pack["valid_items"]
                    nonzero_var = int(scored_pack["nonzero_var_groups"])
                    should_run_bwd = bool(valid_items) and not (
                        nonzero_var == 0 and args.kl_coef == 0.0
                    )
                    waves = plan_grpo_waves(valid_items, world_size) if should_run_bwd else []
                    step_pack = {
                        "status": "ok",
                        "waves": waves,
                        "nonzero_var_groups": nonzero_var,
                        "should_run_bwd": should_run_bwd,
                    }
                except BaseException as exc:
                    step_pack = {
                        "status": "error",
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                    _broadcast_object_from_rank0(step_pack, rank=rank)
                    raise

            step_pack = _broadcast_object_from_rank0(step_pack, rank=rank)
            if step_pack["status"] != "ok":
                raise RuntimeError(
                    f"Rank 0 rollout/scoring failed ({step_pack['error_type']}): "
                    f"{step_pack['error']}"
                )

            waves: list[list[dict[str, Any]]] = step_pack["waves"]
            nonzero_var_groups = int(step_pack["nonzero_var_groups"])
            should_run_bwd = bool(step_pack["should_run_bwd"])

            # 2. All FSDP ranks execute heterogeneous waves in lockstep!
            cur_lr = float(optimizer.param_groups[0]["lr"])
            t_bwd0 = time.perf_counter()

            updated = False
            grad_norm = 0.0
            step_delta_l2 = 0.0
            local_pg_loss = 0.0
            local_kl_ref_loss = 0.0
            local_kl_ref_k3_sum = 0.0
            local_k3_beh_sum = 0.0
            local_mean_abs_sum = 0.0
            local_tis_clip_sum = 0.0
            local_max_abs = 0.0
            local_flips = 0
            local_slots = 0
            local_items_processed = 0
            local_parity_failed = False
            local_nonfinite_loss = False

            if should_run_bwd:
                step_before_local = {
                    n: _param_local_view(p).detach().float().cpu().clone()
                    for n, p in trainable.items()
                }
                optimizer.zero_grad(set_to_none=True)

                try:
                    for wave in waves:
                        slot = wave[rank]
                        prompt = get_encoded_prompt(slot["task_id"])
                        tok_ids = slot["token_ids"]
                        beh_lps = slot["old_logprobs"]
                        is_real = bool(slot["is_real"])
                        adv = float(slot["advantage"])

                        snap = None
                        if effective_r3_mode == "replay" and r3 is not None:
                            slot_with_pids = {**slot, "prompt_ids": prompt["prompt_ids"]}
                            snap = _load_slot_r3_snapshot(
                                slot_with_pids, r3=r3, moe_layout=moe_layout
                            )

                        # 2a. Reference pass (ALWAYS T=1.0 under identical R3 snapshot;
                        # every rank runs it even on dummy slots to keep FSDP2 collectives aligned).
                        ref_lp_t1 = None
                        if args.kl_coef > 0.0:
                            if r3 is not None and snap is not None:
                                r3.start_replay(snap, record_bwd=False)
                            try:
                                model.eval()
                                # Use torch.no_grad() (never torch.inference_mode()) under FSDP2 so
                                # unsharded all_gather buffers are not tainted for subsequent backward.
                                if ref_mode == "disable_adapter":
                                    with model.disable_adapter(), torch.no_grad():
                                        _, ref_lp_t1 = _compute_completion_logprobs(
                                            prompt, tok_ids, temperature=1.0
                                        )
                                else:
                                    assert ref_swapper is not None
                                    with ref_swapper.use_ref(), torch.no_grad():
                                        _, ref_lp_t1 = _compute_completion_logprobs(
                                            prompt, tok_ids, temperature=1.0
                                        )
                                ref_lp_t1 = ref_lp_t1.detach()
                            finally:
                                if r3 is not None:
                                    r3.stop()

                        # 2b. Policy forward + backward with CheckpointSafeR3 LIFO replay.
                        if args.gradient_checkpointing:
                            assert_zero_lora_dropout(model)
                            model.train()
                        else:
                            model.eval()
                        if r3 is not None and snap is not None:
                            r3.start_replay(snap, record_bwd=args.gradient_checkpointing)

                        new_lp_temp, new_lp_t1 = _compute_completion_logprobs(
                            prompt, tok_ids, temperature=args.temperature
                        )

                        # NEVER raise mid-wave on one rank (would deadlock FSDP2 NCCL backward!).
                        # Record any nonfinite/overflow fault and still execute zero-loss backward
                        # so all ranks reach collective_fail_closed_barrier together.
                        if is_real:
                            if r3 is not None:
                                local_flips += int(r3.router_flips_observed)
                                local_slots += int(r3.router_total_slots)

                            lps_finite = (
                                bool(torch.isfinite(new_lp_temp).all())
                                and bool(torch.isfinite(new_lp_t1).all())
                                and (ref_lp_t1 is None or bool(torch.isfinite(ref_lp_t1).all()))
                            )
                            if not lps_finite:
                                local_nonfinite_loss = True
                                fsdp_loss = (
                                    new_lp_temp.nan_to_num(0.0).sum()
                                    + new_lp_t1.nan_to_num(0.0).sum()
                                ) * 0.0
                            else:
                                learner_old_lp_temp = new_lp_temp.detach()
                                asst_mask = slot.get("assistant_mask")
                                diag = cross_engine_parity_diagnostics(
                                    beh_lps,
                                    learner_old_lp_temp.float().cpu().tolist(),
                                    off_policy_cfg,
                                    mask=asst_mask,
                                )
                                if not diag["passed"]:
                                    local_parity_failed = True

                                eff_ref_lp = (
                                    ref_lp_t1 if ref_lp_t1 is not None else new_lp_t1.detach()
                                )
                                try:
                                    scaled_loss, loss_m = dr_grpo_sequence_loss(
                                        new_logprobs_temp=new_lp_temp,
                                        learner_old_logprobs_temp=learner_old_lp_temp,
                                        behavior_logprobs=beh_lps,
                                        new_logprobs_t1=new_lp_t1,
                                        ref_logprobs_t1=eff_ref_lp,
                                        advantage=adv,
                                        kl_coef=args.kl_coef,
                                        clip_epsilon=args.clip_epsilon,
                                        tis_cap=args.tis_cap,
                                        tis_mode=args.tis_mode,
                                        token_norm=args.resolved_token_norm,
                                        max_tokens=args.max_tokens,
                                        batch_denom=fixed_batch_denom,
                                        assistant_mask=asst_mask,
                                    )
                                except ValueError:
                                    local_nonfinite_loss = True
                                    fsdp_loss = (
                                        new_lp_temp.nan_to_num(0.0).sum()
                                        + new_lp_t1.nan_to_num(0.0).sum()
                                    ) * 0.0
                                else:
                                    # Multiply by world_size to cancel FSDP2's 1/world_size grad average!
                                    fsdp_loss = scaled_loss * float(world_size)
                                    local_items_processed += 1
                                    local_pg_loss += loss_m["pg_loss"] / float(fixed_batch_denom)
                                    local_kl_ref_loss += loss_m["kl_loss"] / float(
                                        fixed_batch_denom
                                    )
                                    local_kl_ref_k3_sum += loss_m["kl_ref_k3"]
                                    local_k3_beh_sum += float(diag["k3_kl"])
                                    local_mean_abs_sum += float(diag["mean_abs_error"])
                                    local_tis_clip_sum += float(diag["tis_clipped_fraction"])
                                    local_max_abs = max(local_max_abs, float(diag["max_abs_error"]))
                        else:
                            # Zero-weight dummy backward keeps FSDP2 reduce-scatters in lockstep.
                            fsdp_loss = (
                                new_lp_temp.nan_to_num(0.0).sum() + new_lp_t1.nan_to_num(0.0).sum()
                            ) * 0.0

                        if r3 is not None and args.gradient_checkpointing:
                            r3.set_phase("backward")
                        fsdp_loss.backward()
                        if r3 is not None:
                            if args.gradient_checkpointing:
                                r3.verify_bwd_empty()
                            r3.stop()
                finally:
                    if r3 is not None:
                        r3.stop()
                    model.eval()

                # 2c. Collective fail-closed parity & gradient barrier BEFORE optimizer.step()!
                local_nonfinite_grad = any(
                    p.grad is not None and not bool(torch.isfinite(_param_local_view(p.grad)).all())
                    for p in trainable.values()
                )
                local_missing_grad = nonzero_var_groups > 0 and any(
                    p.grad is None for p in trainable.values()
                )
                barrier_res = collective_fail_closed_barrier(
                    local_parity_failed=local_parity_failed,
                    local_nonfinite_grad=local_nonfinite_grad,
                    local_missing_grad=local_missing_grad,
                    local_nonfinite_loss=local_nonfinite_loss,
                    parity_gate=args.parity_gate,
                    device=device,
                )
                if barrier_res["should_abort"]:
                    optimizer.zero_grad(set_to_none=True)
                    raise RuntimeError(
                        f"Collective fail-closed barrier triggered at step {global_step}: "
                        f"{'; '.join(barrier_res['reasons'])}"
                    )

                raw_norm = torch.nn.utils.clip_grad_norm_(
                    list(trainable.values()), args.max_grad_norm
                )
                grad_norm = _full_scalar(raw_norm)
                norm_bad = torch.tensor(
                    [0 if math.isfinite(grad_norm) else 1], dtype=torch.int64, device=device
                )
                dist.all_reduce(norm_bad, op=dist.ReduceOp.MAX)
                if norm_bad.item() > 0:
                    optimizer.zero_grad(set_to_none=True)
                    raise RuntimeError(f"Non-finite global grad_norm at step {global_step}")

                if not (grad_norm == 0.0 and nonzero_var_groups == 0):
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    torch.cuda.synchronize(device)
                    updated = True

                    local_sq = sum(
                        float(
                            (_param_local_view(p).detach().float().cpu() - step_before_local[n])
                            .double()
                            .square()
                            .sum()
                            .item()
                        )
                        for n, p in trainable.items()
                    )
                    sq_t = torch.tensor([local_sq], dtype=torch.float64, device=device)
                    dist.all_reduce(sq_t, op=dist.ReduceOp.SUM)
                    step_delta_l2 = math.sqrt(float(sq_t.item()))
                else:
                    optimizer.zero_grad(set_to_none=True)

            t_bwd = time.perf_counter() - t_bwd0

            # Aggregate step diagnostics across all FSDP ranks.
            sum_vec = torch.tensor(
                [
                    local_pg_loss,
                    local_kl_ref_loss,
                    local_kl_ref_k3_sum,
                    local_k3_beh_sum,
                    local_mean_abs_sum,
                    local_tis_clip_sum,
                    float(local_flips),
                    float(local_slots),
                    float(local_items_processed),
                ],
                dtype=torch.float64,
                device=device,
            )
            dist.all_reduce(sum_vec, op=dist.ReduceOp.SUM)
            max_vec = torch.tensor(
                [
                    local_max_abs,
                    1.0 if local_parity_failed else 0.0,
                    torch.cuda.max_memory_allocated(device) / 2**30,
                ],
                dtype=torch.float64,
                device=device,
            )
            dist.all_reduce(max_vec, op=dist.ReduceOp.MAX)

            total_items_processed = int(round(sum_vec[8].item()))
            denom_items = max(total_items_processed, 1)

            # 3. Rank-0 gather -> BF16 vLLM export -> hot-reload into vLLM-rs!
            if updated:
                cursor_state["policy_version"] += 1
                cursor_state["optimizer_steps"] += 1
                pv = int(cursor_state["policy_version"])
                hf_cur = gather_and_save_peft_adapter(
                    model,
                    staging_dir / f"hf_v{pv:06d}",
                    adapter_name="default",
                    rank=rank,
                    overwrite=True,
                )
                vllm_cur = staging_dir / f"vllm_v{pv:06d}"
                sync_status: dict[str, Any] = {"status": "ok"}
                if rank == 0:
                    try:
                        assert vllm_client is not None
                        loader_spec.export_vllm_adapter(hf_cur, vllm_cur, overwrite=True)
                        loader_spec.verify_vllm_adapter(vllm_cur, expected_hf_dir=hf_cur)
                        new_adapter_name = f"policy-v{pv:06d}"
                        prev_adapter_name = active_adapter_name
                        if args.sanity_probe and pv == 1 and prev_adapter_name is not None:
                            # Load new adapter alongside previous so probe compares both cleanly.
                            vllm_client.load_lora_adapter(
                                new_adapter_name, vllm_cur, load_inplace=False
                            )
                            probe_effort = (
                                resolve_inkling_effort(
                                    args.reasoning_effort, enable_thinking=args.enable_thinking
                                )
                                if family.is_inkling
                                else args.reasoning_effort
                            )
                            probe_report = vllm_client.probe_lora_hot_reload(
                                step_prompts_r0[0]["prompt_text"],
                                adapter_a=prev_adapter_name,
                                adapter_b=new_adapter_name,
                                image_path=step_prompts_r0[0]["image_path"],
                                reasoning_effort=probe_effort,
                                prefilled_open=step_prompts_r0[0]["prefilled_open"],
                                prefilled_text=step_prompts_r0[0]["prefilled_text"],
                                max_tokens=16,
                                seed=args.seed,
                            )
                            vllm_client.unload_lora_adapter(prev_adapter_name)
                            if not probe_report.get("logprobs_changed"):
                                raise RuntimeError(
                                    f"vLLM-rs LoRA hot-reload did not change logprobs: {probe_report}"
                                )
                        else:
                            if prev_adapter_name is not None:
                                vllm_client.unload_lora_adapter(prev_adapter_name)
                            vllm_client.load_lora_adapter(
                                new_adapter_name, vllm_cur, load_inplace=False
                            )
                        active_adapter_name = new_adapter_name
                        active_vllm_dir = vllm_cur
                        prune_staging_adapters(
                            staging_dir,
                            keep_last=args.staging_keep_last,
                            protected={active_vllm_dir},
                        )
                    except BaseException as exc:
                        sync_status = {
                            "status": "error",
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        }
                        _broadcast_object_from_rank0(sync_status, rank=rank)
                        raise
                sync_status = _broadcast_object_from_rank0(sync_status, rank=rank)
                if sync_status["status"] != "ok":
                    raise RuntimeError(
                        f"Rank 0 vLLM adapter sync failed ({sync_status['error_type']}): "
                        f"{sync_status['error']}"
                    )

            cursor_state["global_step"] = global_step
            cursor_state["evaluator_identity"] = identity_box["evaluator_identity"]
            cursor_state["wandb_run"] = wb.run_info if rank == 0 else None
            cursor_state["parent_run"] = parent_run

            if rank == 0:
                shutil.rmtree(step_ipc_dir, ignore_errors=True)

            # Collective SIGTERM check so all ranks checkpoint at the exact same boundary.
            stop_t2 = torch.tensor([1 if stop_requested else 0], dtype=torch.int64, device=device)
            dist.all_reduce(stop_t2, op=dist.ReduceOp.MAX)
            stop_requested = stop_t2.item() > 0

            ckpt_saved = None
            is_boundary = (
                global_step % args.save_every == 0
                or global_step == target_end_step
                or stop_requested
            )
            if is_boundary:
                _ckpt_dir, ckpt_meta = save_fsdp_grpo_checkpoint(
                    checkpoints_dir / f"step-{global_step:06d}",
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    state=cursor_state,
                    identity=run_identity,
                    rank=rank,
                    ref_adapter_dir=ref_adapter_src_dir,
                    vllm_exporter=_export_and_verify_vllm,
                )
                if rank == 0:
                    atomic_write_json(output_dir / "checkpoint-latest.json", ckpt_meta)
                    ckpt_saved = ckpt_meta
                    saved_ckpts.append(ckpt_meta)

            if rank == 0:
                assert scored_pack is not None
                tot_c = max(scored_pack["total_cands"], 1)
                val_g = max(scored_pack["valid_groups"], 1)
                tot_flips = int(round(sum_vec[6].item()))
                tot_slots = int(round(sum_vec[7].item()))
                step_rec = {
                    "step": global_step,
                    "policy_version_after": int(cursor_state["policy_version"]),
                    "optimizer_steps": int(cursor_state["optimizer_steps"]),
                    "updated": updated,
                    "lr": round(cur_lr, 10),
                    "mean_reward": scored_pack["mean_reward"],
                    "pass_rate": scored_pack["pass_rate"],
                    "mean_metrics": scored_pack["mean_metrics"],
                    "valid_ok": scored_pack["valid_ok_count"],
                    "truncated": scored_pack["trunc_count"],
                    "total_cands": scored_pack["total_cands"],
                    "valid_rate": round(scored_pack["valid_ok_count"] / tot_c, 4),
                    "truncation_rate": round(scored_pack["trunc_count"] / tot_c, 4),
                    "nonzero_var_groups": scored_pack["nonzero_var_groups"],
                    "valid_groups": scored_pack["valid_groups"],
                    "nonzero_var_group_frac": round(scored_pack["nonzero_var_groups"] / val_g, 4),
                    "excluded_faults": scored_pack["excluded_fault_tasks"],
                    "batch_denom": fixed_batch_denom,
                    "world_size": world_size,
                    "pg_loss": round(float(sum_vec[0].item()), 6),
                    "kl_ref_loss": round(float(sum_vec[1].item()), 6),
                    "kl_ref_k3": round(float(sum_vec[2].item()) / denom_items, 6),
                    "beh_learner_k3_kl": round(float(sum_vec[3].item()) / denom_items, 6),
                    "beh_mean_abs_err": round(float(sum_vec[4].item()) / denom_items, 5),
                    "beh_max_abs_err": round(float(max_vec[0].item()), 5),
                    "tis_clipped_fraction": round(float(sum_vec[5].item()) / denom_items, 5),
                    "parity_passed": max_vec[1].item() == 0.0,
                    "router_flips_prevented": tot_flips,
                    "router_total_slots": tot_slots,
                    "router_flip_rate": round(tot_flips / max(tot_slots, 1), 4),
                    "grad_norm": round(grad_norm, 5),
                    "step_delta_l2": round(step_delta_l2, 6),
                    "rollout_s": round(t_roll, 1),
                    "score_s": round(t_score, 1),
                    "backward_s": round(t_bwd, 1),
                    "step_total_s": round(time.perf_counter() - t_step0, 1),
                    "peak_gib": round(float(max_vec[2].item()), 2),
                    "vllm_tok_per_s": vllm_tok_per_s,
                    "ckpt_saved": ckpt_saved["path"] if ckpt_saved else None,
                    "tasks": scored_pack["task_summaries"],
                }
                history.append(step_rec)
                append_jsonl(metrics_path, step_rec)
                wb.log(
                    {
                        **step_rec,
                        **{f"metric/{k}": v for k, v in scored_pack["mean_metrics"].items()},
                    },
                    step=global_step,
                )
                print(
                    json.dumps(
                        {
                            "event": "grpo_step",
                            "step": global_step,
                            "mean_reward": step_rec["mean_reward"],
                            "pass_rate": step_rec["pass_rate"],
                            "mean_metrics": step_rec["mean_metrics"],
                            "kl_ref_k3": step_rec["kl_ref_k3"],
                            "beh_learner_k3_kl": step_rec["beh_learner_k3_kl"],
                            "grad_norm": step_rec["grad_norm"],
                            "step_total_s": step_rec["step_total_s"],
                        }
                    ),
                    flush=True,
                )

            if stop_requested:
                break

        # Final adapter export + summary matching vllm_train.py artifact contract.
        final_sq_local = sum(
            float(
                (_param_local_view(p).detach().float().cpu() - init_local_snap[n])
                .double()
                .square()
                .sum()
                .item()
            )
            for n, p in trainable.items()
        )
        final_sq_t = torch.tensor([final_sq_local], dtype=torch.float64, device=device)
        dist.all_reduce(final_sq_t, op=dist.ReduceOp.SUM)
        total_delta_l2 = math.sqrt(float(final_sq_t.item()))

        final_hf_dir = gather_and_save_peft_adapter(
            model,
            output_dir / "adapter",
            processor=processor,
            adapter_name="default",
            rank=rank,
            overwrite=True,
        )
        final_vllm_dir = output_dir / "adapter-vllm"
        summary: dict[str, Any] = {}

        def _finalize_on_rank0() -> dict[str, Any]:
            _export_and_verify_vllm(final_hf_dir, final_vllm_dir)
            summary_metric_sums: dict[str, float] = {}
            summary_metric_counts: dict[str, int] = {}
            for step_item in history:
                for m_key, m_val in (step_item.get("mean_metrics") or {}).items():
                    summary_metric_sums[m_key] = summary_metric_sums.get(m_key, 0.0) + float(m_val)
                    summary_metric_counts[m_key] = summary_metric_counts.get(m_key, 0) + 1

            doc = {
                "status": (
                    "stopped_sigterm"
                    if stop_requested
                    else (
                        "checkpointed"
                        if int(cursor_state["global_step"]) < args.steps
                        else "passed"
                    )
                ),
                "workflow": "node_online_grpo",
                "run_name": args.run_name,
                "model": str(args.model),
                "model_family": family.name,
                "world_size": world_size,
                "staging_keep_last": args.staging_keep_last,
                "steps_completed": int(cursor_state["global_step"]),
                "optimizer_steps": int(cursor_state["optimizer_steps"]),
                "policy_version": int(cursor_state["policy_version"]),
                "total_delta_l2": round(total_delta_l2, 6),
                "elapsed_seconds": round(time.perf_counter() - t_run0, 2),
                "final_adapter_dir": str(final_hf_dir),
                "final_vllm_adapter_dir": str(final_vllm_dir),
                "checkpoints": saved_ckpts,
                "probe_report": probe_report,
                "wandb_run": wb.run_info,
                "mean_reward": (
                    round(sum(h["mean_reward"] for h in history) / len(history), 5)
                    if history
                    else None
                ),
                "mean_pass_rate": (
                    round(sum(h["pass_rate"] for h in history) / len(history), 4)
                    if history
                    else None
                ),
                "mean_metrics": {
                    k: round(summary_metric_sums[k] / summary_metric_counts[k], 5)
                    for k in sorted(summary_metric_sums)
                    if summary_metric_counts[k] > 0
                },
                "mean_reward_last": history[-1]["mean_reward"] if history else None,
                "pass_rate_last": history[-1]["pass_rate"] if history else None,
                "mean_metrics_last": history[-1]["mean_metrics"] if history else {},
                "evaluator_identity": identity_box["evaluator_identity"],
            }
            atomic_write_json(output_dir / "grpo_summary.json", doc)
            return doc

        final_doc = _run_rank0_and_broadcast_error(
            _finalize_on_rank0, rank=rank, context="final vLLM export and summary"
        )
        if rank == 0 and isinstance(final_doc, dict):
            summary = final_doc
        return summary
    except BaseException as exc:
        if rank == 0:
            try:
                atomic_write_json(
                    output_dir / "failure.json",
                    {
                        "status": "failed",
                        "workflow": "node_online_grpo",
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    },
                )
            except Exception:  # noqa: BLE001
                pass
        raise
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        if r3 is not None:
            r3.remove()
        if rank == 0:
            if reward_backend is not None:
                if args.signal_exit_on_done and hasattr(reward_backend, "signal_exit"):
                    reward_backend.signal_exit()
                reward_backend.close()
            wb.finish()
        if created_pg and dist.is_initialized():
            dist.destroy_process_group()


def main(argv: Sequence[str] | None = None) -> None:
    """Console/module entrypoint; heavy dependencies load only after CPU CLI validation."""
    experiment(arguments(argv))


if __name__ == "__main__":
    main()
