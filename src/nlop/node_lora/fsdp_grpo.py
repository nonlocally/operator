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
import contextlib
import datetime
import hashlib
import io
import json
import math
import os
import random
import re
import shutil
import signal
import sys
import threading
import time
import urllib.parse
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from nlop.data import (
    build_mm_token_type_ids,
    encode_visual_tool_observation,
    extract_row_image_paths,
    extract_row_system_prompt,
    extract_row_tool_declarations,
    load_train_curriculum,
    materialize_tool_response_images,
    select_step_rows,
)
from nlop.inkling import (
    ATTN_IMPLEMENTATIONS,
    INKLING_DIRECT_GENERATION_PREFIX,
    INKLING_TEXT_MARKER,
    VISION_LORA_SCOPES,
)
from nlop.inkling import (
    normalize_reasoning_effort as normalize_inkling_effort,
)
from nlop.model_families import (
    FP8_MODES,
    IMAGE_RESOLUTION_MODES,
    MODEL_FAMILIES,
    ModelFamilyAdapter,
    build_image_processor_kwargs,
    detect_model_family,
    encode_qwen4_chat_tokens,
    is_native_qwen4_processor,
    load_config_json,
    normalize_qwen4_reasoning_effort,
    render_family_chat_prompt,
    resolve_effective_r3_mode,
    resolve_inkling_effort,
    resolve_model_family,
    resolve_trust_remote_code,
    tokenize_qwen4_tool_observation,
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
    decode_and_validate_routed_experts_npy_bytes,
    encode_image_data_url,
)
from nlop.rewards import RewardSourceError, build_reward_backend, is_sha256_hex
from nlop.rewards.protocol import is_loopback_host
from nlop.rl_lora.checkpoint import CheckpointError
from nlop.rl_lora.loss import cispo_sequence_loss, compute_sign_balanced_denominators
from nlop.rl_lora.r3 import CheckpointSafeR3, assert_zero_lora_dropout
from nlop.rl_lora.vllm_backend import (
    GLM5_FLASH_LAYOUT,
    MoERoutingLayout,
    OffPolicyCorrectionConfig,
    verify_prompt_token_alignment,
    vllm_routed_experts_to_r3_snapshot,
)
from nlop.rl_lora.vllm_train import (
    ADVANTAGE_NORM_MODES,
    CONTROL_FAULT_MODES,
    DEFAULT_STAGING_KEEP_LAST,
    LOSS_MODES,
    PARITY_GATE_MODES,
    R3_MODES,
    REWARD_BACKENDS,
    TIS_MODES,
    TOKEN_NORM_MODES,
    AsyncBatchPrefetcher,
    ToolHTTPClient,
    VLLMEndpointPool,
    _close_session_safe,
    _collect_valid_step_items,
    _invoke_tool_callback,
    _json_bytes,
    _resolve_dynamic_segment_prompt,
    accumulate_cispo_resample_step,
    assert_safe_lora_hot_reload,
    build_tool_session_metadata,
    commit_prefetch_cursor,
    completion_logprobs_fast,
    cosine_warmup_lr_multiplier,
    cross_engine_parity_diagnostics,
    dr_grpo_sequence_loss,
    merge_multiturn_routed_experts,
    normalize_vllm_urls,
    prune_staging_adapters,
    resolve_eff_max_response_tokens,
    resolve_step_ipc_dir,
    resolve_token_norm,
    run_async_per_rollout_step,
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
    parser.add_argument(
        "--vllm-urls",
        nargs="+",
        default=None,
        help="Optional list of vLLM-rs rollout server URLs for least-inflight routing & broadcast.",
    )
    parser.add_argument(
        "--vllm-allow-non-loopback",
        action="store_true",
        default=False,
        help="Explicitly permit non-loopback vLLM-rs server URLs.",
    )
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
    parser.add_argument("--compaction-window-tokens", type=int, default=32768)
    parser.add_argument("--compact-at-tokens", type=int, default=None)
    parser.add_argument("--max-segments", type=int, default=1)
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
    parser.add_argument("--async-prefetch", action="store_true", default=False)
    parser.add_argument("--straggler-cutoff", type=float, default=1.0)
    parser.add_argument("--straggler-grace-seconds", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=8e-6)
    parser.add_argument("--min-lr", type=float, default=None)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--kl-coef", type=float, default=0.02)
    parser.add_argument("--clip-epsilon", type=float, default=0.2)
    parser.add_argument("--loss-mode", choices=LOSS_MODES, default="dr_grpo")
    parser.add_argument("--clip-eps-low", type=float, default=0.20)
    parser.add_argument("--clip-eps-high", type=float, default=0.30)
    parser.add_argument("--max-resample-rounds", type=int, default=0)
    parser.add_argument(
        "--min-mixed-groups",
        type=int,
        default=1,
        help="Minimum mixed-signal (std > 0) groups to accumulate across resample rounds.",
    )
    parser.add_argument(
        "--penalize-truncated-failures",
        action="store_true",
        default=False,
        help="Keep rollout_mask=1.0 on truncated failed rollouts instead of masking them out.",
    )
    parser.add_argument(
        "--overlong-penalty-coef",
        type=float,
        default=0.0,
        help="DAPO soft overlong penalty coefficient applied to truncated/overlong rollouts.",
    )
    parser.add_argument(
        "--overlong-buffer-tokens",
        type=int,
        default=0,
        help="DAPO soft overlong buffer width in tokens before max response length.",
    )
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
    parser.add_argument(
        "--trust-remote-code",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Allow Hugging Face trust_remote_code (default: auto, True for qwen4_moe and False otherwise).",
    )
    parser.add_argument(
        "--allow-vision-lora",
        action="store_true",
        default=False,
        help="Opt-in LoRA adapters on vision projector/merger (or top blocks via --vision-lora-scope).",
    )
    parser.add_argument(
        "--vision-lora-scope",
        choices=VISION_LORA_SCOPES,
        default="merger",
        help="Vision LoRA scope when --allow-vision-lora is set ('merger' or 'merger+top_blocks').",
    )
    parser.add_argument(
        "--ple-cpu-offload",
        action="store_true",
        default=False,
        help=(
            "Keep Qwen4 frozen Per-Layer Embedding (PLE) N-gram table pinned in host CPU RAM "
            "instead of GPU VRAM (cuts Qwen4-35B-A3B BF16 weights from ~112 GB to ~71 GB)."
        ),
    )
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

    # Bounded multi-turn tool execution (default --max-turns 1 = unchanged single-turn RL)
    parser.add_argument(
        "--max-turns",
        type=int,
        default=1,
        help="Maximum assistant turns per rollout (1 = single-turn RL; >1 enables tool rollouts).",
    )
    parser.add_argument(
        "--tool-server-url",
        default=None,
        help=(
            "Optional HTTP base URL serving POST /execute_tool for multi-turn tool RL "
            "(defaults to --reward-url when --max-turns > 1 and --reward-backend http)."
        ),
    )
    parser.add_argument(
        "--tool-timeout",
        "--tool-timeout-s",
        dest="tool_timeout",
        type=float,
        default=60.0,
        help="HTTP timeout in seconds per /execute_tool call.",
    )
    parser.add_argument(
        "--tool-auth-token-env",
        default=None,
        help="Optional env var holding Bearer token for --tool-server-url.",
    )
    parser.add_argument(
        "--tool-allow-non-loopback",
        action="store_true",
        default=False,
        help="Explicitly permit non-loopback HTTP tool server URLs.",
    )

    # Optional non-fatal W&B logging on rank 0 (disabled when --wandb-project is unset)
    parser.add_argument("--wandb-project", "--project", dest="wandb_project", default=None)
    parser.add_argument("--wandb-entity", "--entity", dest="wandb_entity", default=None)
    parser.add_argument("--wandb-run-name", default=None)

    args = parser.parse_args(argv)
    raw_cli_args = list(sys.argv[1:] if argv is None else argv)
    args._reasoning_effort_explicit = any(
        a == "--reasoning-effort" or a.startswith("--reasoning-effort=") for a in raw_cli_args
    )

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
        ("max_tokens", 1, 262144),
        ("max_length", 128, 262144),
        ("lora_rank", 1, 512),
        ("lm_head_chunk_size", 1, 16384),
        ("save_every", 1, 100_000),
        ("rollout_concurrency", 1, 512),
        ("max_turns", 1, 64),
        ("compaction_window_tokens", 128, 262144),
        ("max_segments", 1, 32),
        ("max_resample_rounds", 0, 16),
        ("min_mixed_groups", 1, 128),
        ("overlong_buffer_tokens", 0, 262144),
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
    if not 1 <= args.lora_alpha <= 2048:
        parser.error("--lora-alpha must be in 1..2048")

    if args.min_lr is None:
        args.min_lr = min(2e-6, args.lr) if math.isfinite(args.lr) and args.lr > 0 else 0.0

    for name, low, high, allow_zero in (
        ("lr", 0.0, 0.1, False),
        ("min_lr", 0.0, 0.1, True),
        ("kl_coef", 0.0, 10.0, True),
        ("temperature", 0.0, 2.0, False),
        ("top_p", 0.0, 1.0, False),
        ("clip_epsilon", 0.0, 0.99, False),
        ("clip_eps_low", 0.0, 0.99, True),
        ("clip_eps_high", 0.0, 10.0, True),
        ("overlong_penalty_coef", 0.0, 100.0, True),
        ("max_grad_norm", 0.0, 100.0, False),
        ("reward_timeout", 0.0, 7200.0, False),
        ("tool_timeout", 0.0, 3600.0, False),
        ("straggler_cutoff", 0.0, 1.0, False),
        ("straggler_grace_seconds", 0.0, 3600.0, True),
    ):
        val = getattr(args, name)
        valid_low = val >= low if allow_zero else val > low
        if not math.isfinite(val) or not (valid_low and val <= high):
            bracket = "[" if allow_zero else "("
            parser.error(f"--{name.replace('_', '-')} must be finite and in {bracket}{low},{high}]")
    if args.compact_at_tokens is not None and not 128 <= args.compact_at_tokens <= 262144:
        parser.error("--compact-at-tokens must be in 128..262144")
    if args.min_lr > args.lr:
        parser.error("--min-lr must be <= --lr")
    if not math.isfinite(args.tis_cap) or args.tis_cap <= 1.0:
        parser.error("--tis-cap must be finite and > 1.0")
    if args.top_k < -1:
        parser.error("--top-k must be >= -1")
    if args.max_tokens > args.max_length:
        parser.error("--max-tokens must be <= --max-length")

    args.resolved_vllm_urls = normalize_vllm_urls(args.vllm_url, getattr(args, "vllm_urls", None))
    args.vllm_url = args.resolved_vllm_urls[0]

    if args.max_turns > 1:
        eff_tool_url = args.tool_server_url or (
            args.reward_url if args.reward_backend == "http" else None
        )
        if not eff_tool_url:
            parser.error(
                "--max-turns > 1 requires --tool-server-url "
                "(or --reward-backend http with a server exposing /execute_tool)"
            )
        parsed_tool = urllib.parse.urlparse(eff_tool_url)
        if parsed_tool.scheme not in ("http", "https") or not parsed_tool.hostname:
            parser.error(f"Invalid --tool-server-url: {eff_tool_url!r}")
        allow_non_loopback = bool(args.tool_allow_non_loopback) or (
            args.tool_server_url is None and bool(args.reward_allow_non_loopback)
        )
        if not allow_non_loopback and not is_loopback_host(parsed_tool.hostname):
            parser.error(
                f"Refusing non-loopback tool server URL {eff_tool_url!r} "
                "without --tool-allow-non-loopback"
            )

    if args.model_family == "glm5_next":
        try:
            args.reasoning_effort = normalize_glm5_reasoning_effort(args.reasoning_effort)
        except ValueError as exc:
            parser.error(str(exc))
    elif args.model_family == "qwen4_moe":
        try:
            if not args._reasoning_effort_explicit and args.enable_thinking is not False:
                args.reasoning_effort = "high"
            args.reasoning_effort = normalize_qwen4_reasoning_effort(
                args.reasoning_effort, enable_thinking=args.enable_thinking
            )
        except ValueError as exc:
            parser.error(str(exc))
    elif args.model_family == "auto":
        detected = detect_model_family(weights_dir=args.model)
        if detected is not None:
            try:
                if detected.name == "glm5_next":
                    args.reasoning_effort = normalize_glm5_reasoning_effort(args.reasoning_effort)
                elif detected.name == "qwen4_moe":
                    if not args._reasoning_effort_explicit and args.enable_thinking is not False:
                        args.reasoning_effort = "high"
                    args.reasoning_effort = normalize_qwen4_reasoning_effort(
                        args.reasoning_effort, enable_thinking=args.enable_thinking
                    )
                else:
                    normalize_inkling_effort(args.reasoning_effort)
            except ValueError as exc:
                parser.error(str(exc))
        elif (
            "qwen4" in str(args.model).lower()
            or str(args.reasoning_effort).strip().lower() == "off"
        ):
            try:
                if (
                    "qwen4" in str(args.model).lower()
                    and not args._reasoning_effort_explicit
                    and args.enable_thinking is not False
                ):
                    args.reasoning_effort = "high"
                args.reasoning_effort = normalize_qwen4_reasoning_effort(
                    args.reasoning_effort, enable_thinking=args.enable_thinking
                )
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


def compute_global_cispo_denominators(
    local_items: Sequence[tuple[Mapping[str, Any], Mapping[str, Any], float]],
    *,
    device: Any | None = None,
    all_reduce_sum_fn: Callable[[list[float]], list[float]] | None = None,
) -> tuple[float, float, float]:
    """Compute global ``(Z_+, Z_-, active_tokens)`` across FSDP ranks via ``SUM`` all-reduce.

    Intended to run BEFORE ``plan_grpo_waves(...)`` so every rank and wave shares identical
    globally normalized CISPO positive/negative gradient denominators.
    """
    if local_items:
        advs = [float(adv) for _p, _vc, adv in local_items]
        r_masks = [float(vc.get("rollout_mask", 1.0)) for _p, vc, _adv in local_items]
        a_masks: list[Sequence[int] | Sequence[float]] = []
        for _p, vc, _adv in local_items:
            raw_am = vc.get("assistant_mask")
            if raw_am is None and vc.get("completion_mask") is not None:
                raw_am = vc.get("completion_mask")
            if raw_am is None:
                raw_am = [1] * len(vc["token_ids"])
            a_masks.append(raw_am)
        local_z_pos, local_z_neg, local_active = compute_sign_balanced_denominators(
            advs, r_masks, a_masks
        )
    else:
        local_z_pos, local_z_neg, local_active = 0.0, 0.0, 0.0

    local_vec = [float(local_z_pos), float(local_z_neg), float(local_active)]
    if all_reduce_sum_fn is not None:
        reduced = [float(x) for x in all_reduce_sum_fn(local_vec)]
    else:
        import torch
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            t = torch.tensor(local_vec, dtype=torch.float64, device=device)
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            reduced = [float(x) for x in t.tolist()]
        else:
            reduced = local_vec

    if len(reduced) != 3:
        raise ValueError(f"Expected 3 reduced CISPO denominators, got {len(reduced)}")
    return float(reduced[0]), float(reduced[1]), float(reduced[2])


def plan_grpo_waves(
    valid_items: Sequence[tuple[Mapping[str, Any], Mapping[str, Any], float]],
    world_size: int,
    *,
    z_pos: float | None = None,
    z_neg: float | None = None,
    global_active_tokens: float | None = None,
) -> list[list[dict[str, Any]]]:
    """Partition valid GRPO candidates into heterogeneous ``world_size``-wide FSDP2 waves.

    - Each wave has exactly ``world_size`` slots (one per FSDP rank).
    - Real slots carry ``is_real=True`` and ``loss_scale=float(world_size)`` so FSDP2's
      ``1 / world_size`` gradient averaging yields the exact ``1 / (B * G)`` batch sum
      (or exact global CISPO ``1 / Z_+`` / ``1 / Z_-`` weighting).
    - Uneven tail waves (e.g. 8 candidates on ``world_size=6`` -> wave 1 has 2 real + 4 dummy)
      pad trailing slots with ``is_real=False``, ``loss_scale=0.0``, using the **shortest**
      real candidate as the dummy template so padded ranks execute identical FSDP2 & R3
      collectives without creating a straggler or altering gradients/metrics.
    """
    if type(world_size) is not int or world_size < 1:
        raise ValueError(f"world_size must be a positive int, got {world_size!r}")
    if not valid_items:
        return []

    def _item_has_image(prompt: Mapping[str, Any], vc: Mapping[str, Any]) -> bool:
        return bool(
            prompt.get("image_path") or prompt.get("image_paths") or vc.get("tool_image_paths")
        )

    def _make_slot(
        prompt: Mapping[str, Any],
        vc: Mapping[str, Any],
        adv: float,
        *,
        is_real: bool,
    ) -> dict[str, Any]:
        asst_mask = vc.get("assistant_mask")
        if asst_mask is None and vc.get("completion_mask") is not None:
            asst_mask = vc.get("completion_mask")
        tool_imgs = vc.get("tool_image_paths")
        slot: dict[str, Any] = {
            "is_real": is_real,
            "task_id": str(prompt["id"]),
            "candidate_id": str(vc["candidate_id"]),
            "token_ids": [int(t) for t in vc["token_ids"]],
            "old_logprobs": [float(x) for x in vc["old_logprobs"]],
            "advantage": float(adv) if is_real else 0.0,
            "rollout_mask": float(vc.get("rollout_mask", 1.0)) if is_real else 0.0,
            "loss_scale": float(world_size) if is_real else 0.0,
            "routed_experts_path": vc.get("routed_experts_path"),
            "routed_experts_b64": vc.get("routed_experts_b64"),
        }
        if z_pos is not None:
            slot["z_pos"] = float(z_pos)
        if z_neg is not None:
            slot["z_neg"] = float(z_neg)
        if global_active_tokens is not None:
            slot["global_active_tokens"] = float(global_active_tokens)
        if "prompt_ids" in vc and vc["prompt_ids"] is not None:
            slot["prompt_ids"] = [int(t) for t in vc["prompt_ids"]]
        if "rollout_policy_version" in vc and vc["rollout_policy_version"] is not None:
            slot["rollout_policy_version"] = int(vc["rollout_policy_version"])
        if "segment_idx" in vc and vc["segment_idx"] is not None:
            slot["segment_idx"] = int(vc["segment_idx"])
        if "trajectory_id" in vc and vc["trajectory_id"] is not None:
            slot["trajectory_id"] = str(vc["trajectory_id"])
        if asst_mask is not None:
            slot["assistant_mask"] = [int(m) for m in asst_mask]
        if (
            isinstance(tool_imgs, Sequence)
            and not isinstance(tool_imgs, (str, bytes))
            and tool_imgs
        ):
            slot["tool_image_paths"] = [str(p) for p in tool_imgs]
        return slot

    def _pack_homogeneous(
        group_items: Sequence[tuple[Mapping[str, Any], Mapping[str, Any], float]],
    ) -> list[list[dict[str, Any]]]:
        shortest_prompt, shortest_vc, _ = min(
            group_items, key=lambda item: len(item[1]["token_ids"])
        )
        out_waves: list[list[dict[str, Any]]] = []
        for start in range(0, len(group_items), world_size):
            chunk = group_items[start : start + world_size]
            wave = [_make_slot(p, vc, adv, is_real=True) for p, vc, adv in chunk]
            while len(wave) < world_size:
                wave.append(_make_slot(shortest_prompt, shortest_vc, 0.0, is_real=False))
            out_waves.append(wave)
        return out_waves

    text_items = [item for item in valid_items if not _item_has_image(item[0], item[1])]
    vision_items = [item for item in valid_items if _item_has_image(item[0], item[1])]
    if text_items and vision_items:
        # Modality-homogeneous waves prevent FSDP2 vision-tower collective hangs when a batch
        # mixes text-only candidates with image or visual-tool-observation candidates.
        return _pack_homogeneous(text_items) + _pack_homogeneous(vision_items)
    return _pack_homogeneous(valid_items)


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
    identity: dict[str, Any] = {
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
    max_turns_val = int(getattr(args, "max_turns", 1))
    if max_turns_val > 1:
        identity["max_turns"] = max_turns_val
    if bool(getattr(args, "allow_vision_lora", False)):
        identity["allow_vision_lora"] = True
        identity["vision_lora_scope"] = str(getattr(args, "vision_lora_scope", "merger"))
    loss_mode_val = str(getattr(args, "loss_mode", "dr_grpo"))
    if loss_mode_val != "dr_grpo":
        identity["loss_mode"] = loss_mode_val
        identity["clip_eps_low"] = float(getattr(args, "clip_eps_low", 0.20))
        identity["clip_eps_high"] = float(getattr(args, "clip_eps_high", 0.30))
    straggler_cutoff_val = float(getattr(args, "straggler_cutoff", 1.0))
    if straggler_cutoff_val < 1.0:
        identity["straggler_cutoff"] = straggler_cutoff_val
    if bool(getattr(args, "async_prefetch", False)):
        identity["async_prefetch"] = True
    max_segments_val = int(getattr(args, "max_segments", 1))
    if max_segments_val > 1:
        identity["max_segments"] = max_segments_val
        identity["compaction_window_tokens"] = int(getattr(args, "compaction_window_tokens", 32768))
        if getattr(args, "compact_at_tokens", None) is not None:
            identity["compact_at_tokens"] = int(getattr(args, "compact_at_tokens"))
    max_resample_val = int(getattr(args, "max_resample_rounds", 0))
    if max_resample_val > 0:
        identity["max_resample_rounds"] = max_resample_val
    min_mixed_val = int(getattr(args, "min_mixed_groups", 1))
    if min_mixed_val != 1:
        identity["min_mixed_groups"] = min_mixed_val
    if bool(getattr(args, "penalize_truncated_failures", False)):
        identity["penalize_truncated_failures"] = True
    overlong_coef_val = float(getattr(args, "overlong_penalty_coef", 0.0))
    if overlong_coef_val > 0.0:
        identity["overlong_penalty_coef"] = overlong_coef_val
    overlong_buf_val = int(getattr(args, "overlong_buffer_tokens", 0))
    if overlong_buf_val > 0:
        identity["overlong_buffer_tokens"] = overlong_buf_val
    return identity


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
        import numpy as np

        _shape, _descr, npy_bytes = decode_and_validate_routed_experts_npy_bytes(
            routed_b64,
            prompt_tokens=len(slot["prompt_ids"]),
            completion_tokens=len(slot["token_ids"]),
            prompt_start=0,
            layout=moe_layout,
        )
        routed_arr = np.load(io.BytesIO(npy_bytes))
        return vllm_routed_experts_to_r3_snapshot(
            routed_arr,
            router_keys_by_layer=r3.router_indices,
            layout=moe_layout,
            as_torch=True,
        )
    raise RuntimeError(
        f"R3 replay requested for candidate {slot.get('candidate_id')!r} but no routed_experts "
        "path or base64 payload was provided"
    )


def _resolve_nccl_timeout_seconds() -> int:
    raw = os.environ.get("NLOP_NCCL_TIMEOUT_SECONDS", "").strip()
    if not raw:
        return 3600
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"NLOP_NCCL_TIMEOUT_SECONDS must be a positive integer, got {raw!r}"
        ) from exc
    return max(60, val)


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
        dist.init_process_group(
            backend="nccl",
            device_id=device,
            timeout=datetime.timedelta(seconds=_resolve_nccl_timeout_seconds()),
        )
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
    system_prompt: str | None = None,
    tool_declarations: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[str, bool, bool]:
    """Render HF prompt matching ``vllm-rs`` ``/v1/chat/completions`` and return ``(prompt, prefilled_open, prefilled_text)``.

    For Inkling families, passes ``raw_completion=True`` so ``render_chat_prompt`` NEVER
    appends ``<|message_model|><|content_text|>`` when thinking is disabled (matching
    ``vllm-rs`` ``chat_template.jinja`` and ``classify_rollout_candidate(..., prefilled_text=False)``).
    """
    messages: list[dict[str, Any]] = []
    if system_prompt is not None:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": content})
    if family.name == "glm5_next":
        hf_prompt = render_glm5_chat_prompt(
            processor,
            messages,
            reasoning_effort=reasoning_effort,
            clear_thinking=True,
            tools=tool_declarations,
        )
    else:
        hf_prompt = render_family_chat_prompt(
            family,
            processor,
            messages,
            reasoning_effort=reasoning_effort,
            enable_thinking=enable_thinking,
            raw_completion=bool(family.is_inkling),
            tools=tool_declarations,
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


class VLLMRustClientPool:
    """Thread-safe least-inflight pool & LoRA adapter broadcaster over >=1 ``VLLMRustClient``."""

    def __init__(self, clients: Sequence[Any]) -> None:
        client_list = list(clients)
        if not client_list:
            raise ValueError("VLLMRustClientPool requires at least one VLLMRustClient")
        self.clients = client_list
        self._pool = VLLMEndpointPool(client_list)
        self.config = getattr(client_list[0], "config", None)

    @property
    def endpoint_pool(self) -> VLLMEndpointPool:
        return self._pool

    @property
    def total_inflight(self) -> int:
        return self._pool.total_inflight

    def load_lora_adapter(
        self,
        adapter_name: str,
        adapter_path: str | Path,
        *,
        load_inplace: bool = False,
        inflight_rollouts: int | None = None,
    ) -> list[Any]:
        inflight = self.total_inflight if inflight_rollouts is None else int(inflight_rollouts)
        assert_safe_lora_hot_reload(load_inplace=load_inplace, inflight_rollouts=inflight)
        return [
            client.load_lora_adapter(
                adapter_name,
                adapter_path,
                load_inplace=load_inplace,
            )
            for client in self.clients
        ]

    def unload_lora_adapter(self, adapter_name: str) -> list[Any]:
        return [client.unload_lora_adapter(adapter_name) for client in self.clients]

    def probe_lora_hot_reload(self, *args: Any, **kwargs: Any) -> Any:
        return self.clients[0].probe_lora_hot_reload(*args, **kwargs)

    def generate_task(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        with self._pool.lease() as (_idx, client):
            return client.generate_task(*args, **kwargs)

    def generate_batch(
        self,
        tasks: Sequence[Mapping[str, Any]],
        *,
        max_concurrency: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if len(self.clients) == 1:
            return self.clients[0].generate_batch(tasks, max_concurrency=max_concurrency, **kwargs)
        workers = max(1, min(int(max_concurrency or len(tasks)), len(tasks)))
        t0 = time.monotonic()

        def _run_one(item: tuple[int, Mapping[str, Any]]) -> dict[str, Any]:
            idx, task = item
            task_kwargs = dict(kwargs)
            base_seed = task_kwargs.get("seed")
            if base_seed is not None:
                task_kwargs["seed"] = int(base_seed) + idx * 1009
            return self.generate_task(task, **task_kwargs)

        if workers == 1 or len(tasks) <= 1:
            results = [_run_one((i, t)) for i, t in enumerate(tasks)]
        else:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(_run_one, enumerate(tasks)))
        elapsed = time.monotonic() - t0
        total_toks = sum(int(r.get("completion_tokens", 0)) for r in results)
        return {
            "tasks": results,
            "elapsed_seconds": round(elapsed, 3),
            "total_completion_tokens": total_toks,
            "throughput_tok_per_s": round(total_toks / max(elapsed, 1e-6), 2),
        }

    def close(self) -> None:
        for client in self.clients:
            close_fn = getattr(client, "close", None)
            if callable(close_fn):
                close_fn()


def run_node_multiturn_rollout_step(
    *,
    vllm_client: Any,
    tool_executor: Any | None,
    tokenize_fn: Callable[[str], Sequence[int]] | None,
    step_prompts: Sequence[Mapping[str, Any]],
    adapter_name: str | None,
    group_size: int,
    policy_version: int,
    global_step: int,
    max_tokens: int,
    max_length: int,
    temperature: float,
    top_p: float,
    top_k: int,
    reasoning_effort: str,
    stop_token_ids: Sequence[int] | None,
    return_routed_experts: bool,
    step_ipc_dir: Path,
    max_concurrency: int,
    seed: int,
    max_turns: int = 1,
    family: ModelFamilyAdapter | str | None = None,
    enable_thinking: bool | None = None,
    processor: Any | None = None,
    encode_tool_obs_fn: Callable[[str, Sequence[str | Path]], Sequence[int]] | None = None,
    load_routed_fn: Callable[[str], Any] | None = None,
    save_routed_fn: Callable[[str, Any], None] | None = None,
    rollout_concurrency: int = 4,
    straggler_cutoff: float = 1.0,
    straggler_grace_seconds: float = 0.0,
    compaction_window_tokens: int = 32768,
    compact_at_tokens: int | None = None,
    max_segments: int = 1,
    per_rollout_async: bool = False,
) -> dict[str, Any]:
    """Execute single-turn or bounded multi-turn tool (+ visual observation) rollouts via ``VLLMRustClient``."""
    if max_turns < 1:
        raise ValueError("max_turns must be >= 1")
    adapter = (
        resolve_model_family(family) if family is not None else resolve_model_family("qwen4_moe")
    )

    use_async_workers = bool(
        per_rollout_async
        or max_segments > 1
        or compact_at_tokens is not None
        or float(straggler_cutoff) < 1.0
    )
    if use_async_workers and (
        max_turns > 1
        or max_segments > 1
        or float(straggler_cutoff) < 1.0
        or compact_at_tokens is not None
    ):
        want_routed = bool(return_routed_experts and adapter.is_moe)
        pool_obj = (
            vllm_client.endpoint_pool
            if isinstance(vllm_client, VLLMRustClientPool)
            else VLLMEndpointPool([vllm_client])
        )

        def _rust_turn_fn(
            req_payload: dict[str, Any], _ep_idx: int, ep_client: Any
        ) -> dict[str, Any]:
            task_entry = dict(req_payload["tasks"][0])
            req_max_toks = int(req_payload["sampling"]["max_tokens"])
            req_ipc = req_payload.get("routed_ipc_dir")
            req_seed = req_payload.get("seed")
            if hasattr(ep_client, "generate_task"):
                v_task = ep_client.generate_task(
                    task_entry,
                    adapter_name=adapter_name,
                    group_size=1,
                    policy_version=policy_version,
                    step=global_step,
                    max_tokens=req_max_toks,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    reasoning_effort=reasoning_effort,
                    stop_token_ids=stop_token_ids,
                    return_routed_experts=want_routed,
                    routed_ipc_dir=req_ipc if want_routed else None,
                    seed=req_seed,
                )
                cand = v_task["candidates"][0]
                return {
                    "prompt_token_ids": v_task.get("prompt_token_ids"),
                    "candidate": cand,
                    "elapsed_seconds": float(v_task.get("elapsed_seconds", 0.0)),
                    "output_tokens": int(
                        v_task.get("completion_tokens", len(cand.get("token_ids", [])))
                    ),
                    "adapter_name": adapter_name,
                }
            resp = ep_client.generate_batch(
                [task_entry],
                adapter_name=adapter_name,
                group_size=1,
                policy_version=policy_version,
                step=global_step,
                max_tokens=req_max_toks,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                reasoning_effort=reasoning_effort,
                stop_token_ids=stop_token_ids,
                return_routed_experts=want_routed,
                routed_ipc_dir=req_ipc if want_routed else None,
                max_concurrency=1,
                seed=req_seed,
            )
            v_task = resp["tasks"][0]
            cand = v_task["candidates"][0]
            return {
                "prompt_token_ids": v_task.get("prompt_token_ids"),
                "candidate": cand,
                "elapsed_seconds": float(resp.get("elapsed_seconds", 0.0)),
                "output_tokens": int(
                    resp.get("total_completion_tokens", len(cand.get("token_ids", [])))
                ),
                "adapter_name": adapter_name,
            }

        async_resp = run_async_per_rollout_step(
            rollout_turn_fn=_rust_turn_fn,
            tool_executor=tool_executor,
            tokenize_fn=tokenize_fn,
            global_step=global_step,
            policy_version=policy_version,
            active_vllm_dir=None,
            step_prompts=step_prompts,
            reasoning_effort=reasoning_effort,
            group_size=group_size,
            seed=seed,
            r3_mode="replay" if want_routed else "off",
            step_ipc_dir=step_ipc_dir,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_tokens=max_tokens,
            max_length=max_length,
            max_turns=max_turns,
            rollout_concurrency=rollout_concurrency,
            straggler_cutoff=straggler_cutoff,
            straggler_grace_seconds=straggler_grace_seconds,
            compaction_window_tokens=compaction_window_tokens,
            compact_at_tokens=compact_at_tokens,
            max_segments=max_segments,
            family=adapter,
            enable_thinking=enable_thinking,
            processor=processor,
            encode_tool_obs_fn=encode_tool_obs_fn,
            load_routed_fn=load_routed_fn,
            save_routed_fn=save_routed_fn,
            endpoint_pool=pool_obj,
        )
        async_resp.setdefault(
            "total_completion_tokens", int(async_resp.get("total_output_tokens", 0))
        )
        return async_resp

    turn0_tasks: list[dict[str, Any]] = []
    for p in step_prompts:
        p_img_paths: list[str] = []
        raw_imgs = p.get("image_paths")
        if isinstance(raw_imgs, Sequence) and not isinstance(raw_imgs, (str, bytes)):
            p_img_paths = [str(x) for x in raw_imgs if x is not None and str(x)]
        elif p.get("image_path"):
            p_img_paths = [str(p["image_path"])]
        entry: dict[str, Any] = {
            "task_id": p["id"],
            "prompt_text": p["prompt_text"],
            "image_path": p_img_paths[0] if p_img_paths else None,
            "expected_prompt_token_ids": p.get("prompt_ids"),
            "prefilled_open": p.get("prefilled_open", False),
            "prefilled_text": p.get("prefilled_text", False),
        }
        if len(p_img_paths) > 1:
            entry["image_paths"] = p_img_paths
        if p.get("system_prompt") is not None:
            entry["system_prompt"] = p["system_prompt"]
        if p.get("tool_declarations"):
            entry["tool_declarations"] = p["tool_declarations"]
        p_ids_known = p.get("prompt_ids")
        if p_ids_known is not None and max_turns > 1:
            rem0 = max_length - len(p_ids_known)
            if rem0 < 1:
                raise ValueError(
                    f"Task {p['id']} prompt length ({len(p_ids_known)}) >= max_length ({max_length})"
                )
            if rem0 < max_tokens:
                entry["max_tokens"] = rem0
        turn0_tasks.append(entry)

    if max_turns == 1:
        return vllm_client.generate_batch(
            turn0_tasks,
            adapter_name=adapter_name,
            group_size=group_size,
            policy_version=policy_version,
            step=global_step,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            reasoning_effort=reasoning_effort,
            stop_token_ids=stop_token_ids,
            return_routed_experts=return_routed_experts,
            routed_ipc_dir=step_ipc_dir if return_routed_experts else None,
            max_concurrency=max_concurrency,
            seed=seed,
        )

    if tool_executor is None:
        raise ValueError(
            "run_node_multiturn_rollout_step with max_turns > 1 requires tool_executor"
        )
    if tokenize_fn is None:
        raise ValueError("run_node_multiturn_rollout_step with max_turns > 1 requires tokenize_fn")

    want_routed = bool(return_routed_experts and adapter.is_moe)
    if want_routed and (load_routed_fn is None or save_routed_fn is None):
        import numpy as np

        if load_routed_fn is None:
            load_routed_fn = lambda p: np.load(p)  # noqa: E731
        if save_routed_fn is None:
            save_routed_fn = lambda p, arr: np.save(p, arr)  # noqa: E731

    resp0 = vllm_client.generate_batch(
        turn0_tasks,
        adapter_name=adapter_name,
        group_size=group_size,
        policy_version=policy_version,
        step=global_step,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        reasoning_effort=reasoning_effort,
        stop_token_ids=stop_token_ids,
        return_routed_experts=want_routed,
        routed_ipc_dir=step_ipc_dir if want_routed else None,
        max_concurrency=max_concurrency,
        seed=seed,
    )
    total_elapsed = float(resp0.get("elapsed_seconds", 0.0))
    total_out_tokens = int(resp0.get("total_completion_tokens", 0))
    v_tasks0 = resp0["tasks"]
    if len(v_tasks0) != len(step_prompts):
        raise RuntimeError(
            f"Turn 0 task count mismatch: expected {len(step_prompts)}, got {len(v_tasks0)}"
        )

    trajs: list[list[dict[str, Any]]] = []
    can_open_session = tool_executor is not None and callable(
        getattr(tool_executor, "open_session", None)
    )

    def _close_traj_session(traj: dict[str, Any]) -> None:
        sid = traj.get("session_id")
        if sid is not None:
            traj["session_id"] = None
            close_res = _close_session_safe(tool_executor, sid)
            if isinstance(close_res, Mapping) and isinstance(close_res.get("final_source"), str):
                traj["final_source"] = close_res["final_source"]

    try:
        for t_idx, (prompt_info, v_task) in enumerate(zip(step_prompts, v_tasks0, strict=True)):
            init_prompt_ids = v_task.get("prompt_token_ids") or prompt_info.get("prompt_ids")
            if not init_prompt_ids:
                raise RuntimeError(
                    f"Task {prompt_info['id']} missing prompt_token_ids for node multi-turn RL"
                )
            init_prompt_ids = [int(tok) for tok in init_prompt_ids]
            if prompt_info.get("prompt_ids") is not None:
                verify_prompt_token_alignment(init_prompt_ids, prompt_info["prompt_ids"])

            init_img_paths: list[str] = []
            raw_p_imgs = prompt_info.get("image_paths")
            if isinstance(raw_p_imgs, Sequence) and not isinstance(raw_p_imgs, (str, bytes)):
                init_img_paths = [str(p) for p in raw_p_imgs if p is not None and str(p)]
            elif prompt_info.get("image_path"):
                init_img_paths = [str(prompt_info["image_path"])]

            base_messages: list[dict[str, Any]] = []
            if prompt_info.get("system_prompt") is not None:
                base_messages.append(
                    {"role": "system", "content": str(prompt_info["system_prompt"])}
                )
            if init_img_paths:
                user_content: Any = [
                    *[
                        {
                            "type": "image_url",
                            "image_url": {"url": encode_image_data_url(image_path=p)},
                        }
                        for p in init_img_paths
                    ],
                    {"type": "text", "text": str(prompt_info["prompt_text"])},
                ]
            else:
                user_content = str(prompt_info["prompt_text"])
            base_messages.append({"role": "user", "content": user_content})

            task_trajs: list[dict[str, Any]] = []
            for c_idx, cand0 in enumerate(v_task["candidates"]):
                toks0 = [int(tok) for tok in cand0["token_ids"]]
                lps0 = [float(lp) for lp in cand0["old_logprobs"]]
                raw0 = str(cand0.get("raw_text") or "")
                routed_segs: list[tuple[int, int, str]] = []
                if want_routed and cand0.get("routed_experts_path"):
                    routed_segs.append(
                        (len(init_prompt_ids), len(toks0), str(cand0["routed_experts_path"]))
                    )
                cand_id = str(cand0["candidate_id"])
                session_id: str | None = None
                if can_open_session:
                    raw_sid = tool_executor.open_session(
                        task_id=str(prompt_info["id"]),
                        metadata=build_tool_session_metadata(
                            prompt_info, cand_id=cand_id, step=global_step, cand_idx=c_idx
                        ),
                    )
                    if isinstance(raw_sid, Mapping):
                        raw_sid = raw_sid.get("session_id")
                    if raw_sid is not None and str(raw_sid):
                        session_id = str(raw_sid)
                task_trajs.append(
                    {
                        "task_idx": t_idx,
                        "cand_idx": c_idx,
                        "task_id": str(prompt_info["id"]),
                        "candidate_id": cand_id,
                        "session_id": session_id,
                        "image_paths": list(init_img_paths),
                        "tool_image_paths": [],
                        "tool_declarations": prompt_info.get("tool_declarations"),
                        "prefilled_open": bool(prompt_info.get("prefilled_open", False)),
                        "prefilled_text": bool(prompt_info.get("prefilled_text", False)),
                        "messages": [dict(m) for m in base_messages],
                        "initial_prompt_ids": list(init_prompt_ids),
                        "cur_prompt_ids": list(init_prompt_ids) + list(toks0),
                        "rollout_token_ids": list(toks0),
                        "last_routed_rollout_len": len(toks0),
                        "assistant_mask": [1] * len(toks0),
                        "old_logprobs": list(lps0),
                        "routed_segments": routed_segs,
                        "last_turn_cand": dict(cand0),
                        "full_raw_chunks": [raw0],
                        "turns": [
                            {
                                "turn": 0,
                                "token_count": len(toks0),
                                "finish_reason": cand0.get("finish_reason"),
                                "raw_text": raw0,
                                "tool_call": None,
                                "tool_response": None,
                            }
                        ],
                        "tool_calls_executed": 0,
                        "stop_reason": None,
                        "active": True,
                        "next_max_tokens": max_tokens,
                    }
                )
            trajs.append(task_trajs)

        think_enabled = adapter.resolve_enable_thinking(
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
        )

        for turn in range(max_turns):
            continuations: list[dict[str, Any]] = []
            for task_trajs in trajs:
                for traj in task_trajs:
                    if not traj["active"]:
                        continue
                    last_cand = traj["last_turn_cand"]
                    last_raw = str(last_cand.get("raw_text") or "")
                    finish_reason = last_cand.get("finish_reason")
                    if finish_reason == "length" or last_cand.get("truncated_in_thinking"):
                        traj["active"] = False
                        traj["stop_reason"] = "length"
                        _close_traj_session(traj)
                        continue

                    last_toks = last_cand.get("token_ids") or []
                    raw_for_parse = last_raw
                    if adapter.name == "qwen4_moe" and processor is not None and last_toks:
                        tok_dec = getattr(processor, "tokenizer", processor)
                        if callable(getattr(tok_dec, "decode", None)):
                            try:
                                decoded_raw = str(
                                    tok_dec.decode(
                                        [int(t) for t in last_toks], skip_special_tokens=False
                                    )
                                )
                                if decoded_raw:
                                    raw_for_parse = decoded_raw
                            except Exception:  # noqa: BLE001
                                pass

                    calls = adapter.parse_tool_calls(
                        raw_for_parse,
                        prefilled_open_think=bool(traj.get("prefilled_open", False)),
                    )
                    if not calls:
                        traj["active"] = False
                        traj["stop_reason"] = "final_answer"
                        _close_traj_session(traj)
                        continue
                    if any(not c.complete for c in calls):
                        traj["active"] = False
                        traj["stop_reason"] = "truncated_tool_call"
                        _close_traj_session(traj)
                        continue

                    call = calls[0]
                    traj["turns"][-1]["tool_call"] = {
                        "name": call.name,
                        "args": call.args if call.valid_json else {},
                        "raw_args": call.raw_args,
                        "valid_json": call.valid_json,
                    }
                    if turn + 1 >= max_turns:
                        traj["active"] = False
                        traj["stop_reason"] = "max_turns"
                        _close_traj_session(traj)
                        continue

                    all_obs_images: list[Path] = []
                    tool_msg_parts: list[str] = []
                    tool_turn_msgs: list[dict[str, Any]] = []
                    asst_tc_specs: list[dict[str, Any]] = []
                    any_done = False
                    last_tool_resp: dict[str, Any] = {}

                    for c_idx_in_turn, cur_call in enumerate(calls):
                        tc_id = f"call_{traj['candidate_id']}_t{turn}_{c_idx_in_turn}"
                        asst_tc_specs.append(
                            {
                                "id": tc_id,
                                "type": "function",
                                "function": {
                                    "name": cur_call.name,
                                    "arguments": json.dumps(
                                        cur_call.args if cur_call.valid_json else {},
                                        ensure_ascii=False,
                                    ),
                                },
                            }
                        )
                        if not cur_call.valid_json:
                            tool_resp = {
                                "ok": False,
                                "output": f"Invalid tool JSON arguments: {cur_call.parse_error}",
                                "done": False,
                            }
                        else:
                            try:
                                tool_resp = _invoke_tool_callback(
                                    tool_executor,
                                    tool_name=cur_call.name,
                                    args=cur_call.args,
                                    task_id=traj["task_id"],
                                    turn=turn,
                                    session_id=traj.get("session_id"),
                                )
                            except Exception as exc:
                                if isinstance(exc, TimeoutError) or "timed out" in str(exc).lower():
                                    tool_resp = {
                                        "ok": False,
                                        "output": f"Tool execution timed out: {exc}",
                                        "done": False,
                                    }
                                else:
                                    raise
                        obs_images = materialize_tool_response_images(
                            tool_resp,
                            scratch_dir=step_ipc_dir / "tool_images",
                            prefix=f"{traj['candidate_id']}_t{turn}_{c_idx_in_turn}",
                        )
                        all_obs_images.extend(obs_images)
                        traj["tool_calls_executed"] += 1
                        last_tool_resp = dict(tool_resp)
                        if tool_resp.get("done"):
                            any_done = True

                        is_last_call = c_idx_in_turn == len(calls) - 1
                        part_msg = adapter.format_tool_response(
                            cur_call.name,
                            tool_resp["output"],
                            is_error=False,
                            image_count=len(obs_images),
                            enable_thinking=think_enabled,
                            include_image_pad=False,
                        )
                        if not is_last_call:
                            if adapter.name in ("qwen4_moe", "qwen3_5", "qwen3_5_moe"):
                                asst_hdr = "<|im_start|>assistant\n"
                                if asst_hdr in part_msg:
                                    part_msg = part_msg.split(asst_hdr, 1)[0]
                            elif adapter.name.startswith("glm5"):
                                asst_hdr = "<|assistant|>\n"
                                if asst_hdr in part_msg:
                                    part_msg = part_msg.split(asst_hdr, 1)[0]
                        tool_msg_parts.append(part_msg)

                        obs_part_strs = [str(p) for p in obs_images]
                        if obs_part_strs:
                            tool_content: Any = [
                                *[
                                    {
                                        "type": "image_url",
                                        "image_url": {"url": encode_image_data_url(image_path=p)},
                                    }
                                    for p in obs_part_strs
                                ],
                                {"type": "text", "text": str(tool_resp["output"])},
                            ]
                        else:
                            tool_content = str(tool_resp["output"])
                        t_msg_dict: dict[str, Any] = {
                            "role": "tool",
                            "name": cur_call.name,
                            "content": tool_content,
                        }
                        if adapter.name in ("qwen4_moe", "glm5_next") or adapter.is_inkling:
                            t_msg_dict["tool_call_id"] = tc_id
                        tool_turn_msgs.append(t_msg_dict)

                    traj["turns"][-1]["tool_response"] = {
                        **last_tool_resp,
                        **(
                            {"materialized_images": [str(p) for p in all_obs_images]}
                            if all_obs_images
                            else {}
                        ),
                    }
                    tool_msg = "".join(tool_msg_parts)
                    ended_with_im_end = raw_for_parse.rstrip(" ").endswith("<|im_end|>") or (
                        bool(last_toks) and int(last_toks[-1]) in adapter.stop_token_ids
                    )
                    if (
                        adapter.name in ("qwen4_moe", "qwen3_5", "qwen3_5_moe")
                        and ended_with_im_end
                        and not raw_for_parse.endswith("\n")
                        and tool_msg.startswith("<|im_start|>")
                    ):
                        tool_msg = "\n" + tool_msg
                    traj["full_raw_chunks"].append(tool_msg)

                    if any_done:
                        traj["active"] = False
                        traj["stop_reason"] = "tool_done"
                        if not traj["last_turn_cand"].get("final_text"):
                            traj["last_turn_cand"]["final_text"] = last_tool_resp["output"]
                            traj["last_turn_cand"]["completion"] = last_tool_resp["output"]
                        _close_traj_session(traj)
                        continue

                    if all_obs_images:
                        if encode_tool_obs_fn is not None:
                            tool_token_ids = [
                                int(tok) for tok in encode_tool_obs_fn(tool_msg, all_obs_images)
                            ]
                        else:
                            tool_token_ids = encode_visual_tool_observation(
                                tool_msg,
                                all_obs_images,
                                processor=processor,
                                tokenize_fn=tokenize_fn,
                            )
                    else:
                        tool_token_ids = [int(tok) for tok in tokenize_fn(tool_msg)]
                    if not tool_token_ids:
                        raise RuntimeError(
                            f"Tokenizer produced zero tokens for tool output of {call.name!r}"
                        )
                    next_prompt_len = (
                        len(traj["initial_prompt_ids"])
                        + len(traj["rollout_token_ids"])
                        + len(tool_token_ids)
                    )
                    if next_prompt_len >= max_length:
                        traj["active"] = False
                        traj["stop_reason"] = "max_length"
                        _close_traj_session(traj)
                        continue

                    obs_strs = [str(p) for p in all_obs_images]
                    will_have_images = bool(traj["image_paths"] or obs_strs)
                    if adapter.name in ("qwen4_moe", "glm5_next") or adapter.is_inkling:
                        if adapter.is_inkling:
                            parsed_prev = adapter.parse_thinking_trace(
                                raw_for_parse,
                                prefilled_text=bool(traj.get("prefilled_text", False)),
                            )
                            vis_prefix = parsed_prev.final_text.strip()
                        else:
                            parsed_prev = adapter.parse_thinking_trace(
                                raw_for_parse,
                                prefilled_open=bool(traj.get("prefilled_open", False)),
                            )
                            vis_prefix = parsed_prev.final_text.split("<tool_call>")[0].strip()
                        asst_turn_msg: dict[str, Any] = {
                            "role": "assistant",
                            "content": vis_prefix,
                            "tool_calls": asst_tc_specs,
                        }
                        if parsed_prev.thinking_text:
                            asst_turn_msg["reasoning_content"] = parsed_prev.thinking_text
                        # Multimodal Qwen4 continuations go through `/v1/chat/completions`, which
                        # re-renders `tool_calls` using special `<tool_call>` tokens (248058/248059)
                        # and canonical JSON formatting (e.g. `0.80 -> 0.8`). Pre-verify exact token
                        # equality with the native Qwen4 chat template so a rare non-canonical float
                        # or boundary whitespace in one rollout cleanly ends only that trajectory
                        # instead of failing strict prompt-token alignment for the whole batch.
                        if (
                            adapter.name == "qwen4_moe"
                            and will_have_images
                            and processor is not None
                            and is_native_qwen4_processor(processor)
                        ):
                            _probe_prefix = encode_qwen4_chat_tokens(
                                processor,
                                [{"role": "user", "content": ""}],
                                reasoning_effort=reasoning_effort,
                                enable_thinking=think_enabled,
                                add_generation_prompt=True,
                            )
                            _probe_full = encode_qwen4_chat_tokens(
                                processor,
                                [{"role": "user", "content": ""}, asst_turn_msg],
                                reasoning_effort=reasoning_effort,
                                enable_thinking=think_enabled,
                                add_generation_prompt=False,
                            )
                            if _probe_full[: len(_probe_prefix)] == _probe_prefix:
                                _expected_asst_ids = list(_probe_full[len(_probe_prefix) :])
                                if (
                                    _expected_asst_ids
                                    and _expected_asst_ids[-1] == 198
                                    and (not last_toks or int(last_toks[-1]) != 198)
                                ):
                                    _expected_asst_ids = _expected_asst_ids[:-1]
                                if [int(t) for t in last_toks] != _expected_asst_ids:
                                    traj["full_raw_chunks"].pop()
                                    traj["active"] = False
                                    traj["stop_reason"] = "multimodal_toolcall_noncanonical"
                                    _close_traj_session(traj)
                                    continue
                        if obs_strs:
                            traj["image_paths"].extend(obs_strs)
                            traj["tool_image_paths"].extend(obs_strs)
                        traj["messages"].append(asst_turn_msg)
                    else:
                        if obs_strs:
                            traj["image_paths"].extend(obs_strs)
                            traj["tool_image_paths"].extend(obs_strs)
                        traj["messages"].append({"role": "assistant", "content": last_raw})
                    traj["messages"].extend(tool_turn_msgs)

                    traj["rollout_token_ids"].extend(tool_token_ids)
                    traj["assistant_mask"].extend([0] * len(tool_token_ids))
                    traj["old_logprobs"].extend([0.0] * len(tool_token_ids))
                    traj["cur_prompt_ids"] = traj["initial_prompt_ids"] + traj["rollout_token_ids"]
                    traj["next_max_tokens"] = min(max_tokens, max_length - next_prompt_len)
                    continuations.append(traj)

            if not continuations or turn + 1 >= max_turns:
                break

            next_turn = turn + 1
            turn_ipc_dir = step_ipc_dir / f"turn_{next_turn:02d}"
            cont_tasks: list[dict[str, Any]] = []
            for traj in continuations:
                traj_imgs = list(traj["image_paths"])
                cont_entry: dict[str, Any] = {
                    "task_id": f"{traj['candidate_id']}::turn{next_turn}",
                    "expected_prompt_token_ids": list(traj["cur_prompt_ids"]),
                    "max_tokens": int(traj["next_max_tokens"]),
                    "prefilled_open": bool(traj["prefilled_open"]),
                    "prefilled_text": bool(traj["prefilled_text"]),
                }
                if traj_imgs:
                    cont_entry["messages"] = list(traj["messages"])
                    cont_entry["image_paths"] = traj_imgs
                    if traj.get("tool_declarations"):
                        cont_entry["tool_declarations"] = traj["tool_declarations"]
                else:
                    cont_entry["prompt_token_ids"] = list(traj["cur_prompt_ids"])
                cont_tasks.append(cont_entry)

            turn_resp = vllm_client.generate_batch(
                cont_tasks,
                adapter_name=adapter_name,
                group_size=1,
                policy_version=policy_version,
                step=global_step,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                reasoning_effort=reasoning_effort,
                stop_token_ids=stop_token_ids,
                return_routed_experts=want_routed,
                routed_ipc_dir=turn_ipc_dir if want_routed else None,
                max_concurrency=max_concurrency,
                seed=seed + next_turn * 1009,
            )
            total_elapsed += float(turn_resp.get("elapsed_seconds", 0.0))
            total_out_tokens += int(turn_resp.get("total_completion_tokens", 0))
            v_cont_tasks = turn_resp["tasks"]
            if len(v_cont_tasks) != len(continuations):
                raise RuntimeError(
                    f"Turn {next_turn} continuation count mismatch: "
                    f"expected {len(continuations)}, got {len(v_cont_tasks)}"
                )
            for traj, v_cont in zip(continuations, v_cont_tasks, strict=True):
                if v_cont.get("prompt_token_ids") is not None:
                    verify_prompt_token_alignment(
                        v_cont["prompt_token_ids"], traj["cur_prompt_ids"]
                    )
                cand_t = v_cont["candidates"][0]
                toks_t = [int(tok) for tok in cand_t["token_ids"]]
                lps_t = [float(lp) for lp in cand_t["old_logprobs"]]
                raw_t = str(cand_t.get("raw_text") or "")
                prompt_len_t = len(traj["cur_prompt_ids"])

                traj["rollout_token_ids"].extend(toks_t)
                traj["assistant_mask"].extend([1] * len(toks_t))
                traj["old_logprobs"].extend(lps_t)
                traj["last_routed_rollout_len"] = len(traj["rollout_token_ids"])
                traj["cur_prompt_ids"] = traj["initial_prompt_ids"] + traj["rollout_token_ids"]
                traj["full_raw_chunks"].append(raw_t)
                traj["last_turn_cand"] = dict(cand_t)
                if want_routed and cand_t.get("routed_experts_path"):
                    traj["routed_segments"].append(
                        (prompt_len_t, len(toks_t), str(cand_t["routed_experts_path"]))
                    )
                traj["turns"].append(
                    {
                        "turn": next_turn,
                        "token_count": len(toks_t),
                        "finish_reason": cand_t.get("finish_reason"),
                        "raw_text": raw_t,
                        "tool_call": None,
                        "tool_response": None,
                    }
                )
    finally:
        for task_trajs in trajs:
            for traj in task_trajs:
                _close_traj_session(traj)

    final_tasks: list[dict[str, Any]] = []
    for t_idx, (prompt_info, task_trajs) in enumerate(zip(step_prompts, trajs, strict=True)):
        final_cands: list[dict[str, Any]] = []
        for c_idx, traj in enumerate(task_trajs):
            routed_len = int(traj.get("last_routed_rollout_len", len(traj["rollout_token_ids"])))
            if len(traj["rollout_token_ids"]) > routed_len:
                del traj["rollout_token_ids"][routed_len:]
                del traj["assistant_mask"][routed_len:]
                del traj["old_logprobs"][routed_len:]
            last_cand = traj["last_turn_cand"]
            routed_path_out: str | None = last_cand.get("routed_experts_path")
            routed_shape_out = last_cand.get("routed_experts_shape")
            if want_routed and len(traj["routed_segments"]) > 1:
                assert load_routed_fn is not None and save_routed_fn is not None
                loaded_segs = [
                    (p_len, g_len, load_routed_fn(r_path))
                    for p_len, g_len, r_path in traj["routed_segments"]
                ]
                merged_arr = merge_multiturn_routed_experts(loaded_segs)
                expected_merged_len = (
                    len(traj["initial_prompt_ids"]) + len(traj["rollout_token_ids"]) - 1
                )
                actual_merged_len = (
                    int(merged_arr.shape[0]) if hasattr(merged_arr, "shape") else len(merged_arr)
                )
                if actual_merged_len != expected_merged_len:
                    raise RuntimeError(
                        f"Merged routed_experts length mismatch for {traj['candidate_id']}: "
                        f"expected {expected_merged_len}, got {actual_merged_len}"
                    )
                step_ipc_dir.mkdir(parents=True, exist_ok=True)
                merged_path = step_ipc_dir / f"s{global_step:04d}_t{t_idx}_c{c_idx}_merged.npy"
                save_routed_fn(str(merged_path), merged_arr)
                for _p_len, _g_len, r_path in traj["routed_segments"]:
                    if r_path and str(r_path) != str(merged_path):
                        with contextlib.suppress(OSError):
                            Path(str(r_path)).unlink(missing_ok=True)
                routed_path_out = str(merged_path)
                routed_shape_out = (
                    [int(x) for x in merged_arr.shape]
                    if hasattr(merged_arr, "shape")
                    else [actual_merged_len]
                )
            elif want_routed and len(traj["routed_segments"]) == 1:
                expected_merged_len = (
                    len(traj["initial_prompt_ids"]) + len(traj["rollout_token_ids"]) - 1
                )
                if (
                    isinstance(routed_shape_out, Sequence)
                    and not isinstance(routed_shape_out, (str, bytes))
                    and len(routed_shape_out) >= 1
                ):
                    actual_len = int(routed_shape_out[0])
                else:
                    assert load_routed_fn is not None
                    arr0 = load_routed_fn(traj["routed_segments"][0][2])
                    actual_len = int(arr0.shape[0]) if hasattr(arr0, "shape") else len(arr0)
                    routed_shape_out = (
                        [int(x) for x in arr0.shape] if hasattr(arr0, "shape") else [actual_len]
                    )
                if actual_len != expected_merged_len:
                    raise RuntimeError(
                        f"Merged routed_experts length mismatch for {traj['candidate_id']}: "
                        f"expected {expected_merged_len}, got {actual_len}"
                    )

            asst_mask = list(traj["assistant_mask"])
            truncated_out = bool(last_cand.get("truncated", False)) or (
                traj["stop_reason"] in {"truncated_tool_call", "max_length"}
            )
            final_cands.append(
                {
                    **last_cand,
                    "candidate_id": traj["candidate_id"],
                    "policy_version": int(policy_version),
                    "truncated": truncated_out,
                    "token_ids": list(traj["rollout_token_ids"]),
                    "token_count": len(traj["rollout_token_ids"]),
                    "assistant_token_count": sum(asst_mask),
                    "assistant_mask": asst_mask,
                    "completion_mask": asst_mask,
                    "old_logprobs": list(traj["old_logprobs"]),
                    "num_turns": len(traj["turns"]),
                    "tool_calls_executed": int(traj["tool_calls_executed"]),
                    "turns": traj["turns"],
                    "stop_reason": traj["stop_reason"],
                    "full_raw_text": "".join(traj["full_raw_chunks"]),
                    "tool_image_paths": list(traj["tool_image_paths"]),
                    "routed_experts_path": routed_path_out,
                    "routed_experts_shape": routed_shape_out,
                    **(
                        {"final_source": traj["final_source"]}
                        if isinstance(traj.get("final_source"), str)
                        else {}
                    ),
                }
            )
        final_tasks.append(
            {
                "task_id": str(prompt_info["id"]),
                "prompt_token_ids": list(task_trajs[0]["initial_prompt_ids"]),
                "candidates": final_cands,
            }
        )

    return {
        "tasks": final_tasks,
        "elapsed_seconds": round(total_elapsed, 3),
        "total_completion_tokens": total_out_tokens,
        "throughput_tok_per_s": round(total_out_tokens / max(total_elapsed, 1e-6), 2),
    }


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


def _build_vllm_rust_client_config(
    args: argparse.Namespace,
    *,
    base_url: str,
    base_model: str,
    model_family: str,
    layout: Any,
) -> VLLMRustClientConfig:
    return VLLMRustClientConfig(
        base_url=base_url,
        base_model=base_model,
        timeout_seconds=args.vllm_timeout,
        allow_non_loopback=bool(getattr(args, "vllm_allow_non_loopback", False)),
        model_family=model_family,
        layout=layout,
        max_concurrency=args.rollout_concurrency,
    )


def _run_rank0_rollout_score_and_prefetch_step(
    *,
    prefetcher: AsyncBatchPrefetcher | None,
    curriculum_rows: Sequence[Mapping[str, Any]],
    cursor_state: dict[str, Any],
    global_step: int,
    target_end_step: int,
    stop_requested: bool,
    active_vllm_dir: Path | None,
    active_adapter_name: str | None,
    batch_tasks: int,
    seed: int,
    staging_dir: Path,
    staging_keep_last: int,
    loss_mode: str,
    min_mixed_groups: int,
    max_resample_rounds: int,
    consecutive_control_faults: int,
    run_rollout_fn: Callable[..., dict[str, Any]],
    collect_valid_step_items_fn: Callable[..., dict[str, Any]],
    collect_kwargs: Mapping[str, Any],
) -> dict[str, Any]:
    """Execute Rank-0 rollout pop, early next-step prefetch enqueue, scoring, and resamples."""
    if prefetcher is not None:
        ready = prefetcher.pop_ready()
        commit_prefetch_cursor(cursor_state, ready["after_cursor"])
        rollout_pv_r0 = int(ready["rollout_policy_version"])
        pack_out = ready["vllm_resp"]
        step_prompts_r0 = pack_out["step_prompts"]
        vllm_resp = pack_out["vllm_resp"]
        step_ipc_dir = pack_out["step_ipc_dir"]
        last_loaded_vllm_dir = ready["vllm_dir"]
        # Enqueue step+1 BEFORE scoring so vLLM-rs overlaps next rollout with /score & resamples.
        if global_step < target_end_step and not stop_requested:
            prefetcher.enqueue(
                global_step=global_step + 1,
                policy_version=int(cursor_state["policy_version"]),
                vllm_dir=active_vllm_dir,
                adapter_name=active_adapter_name,
            )
    else:
        step_rows = select_step_rows(
            curriculum_rows,
            cursor_state=cursor_state,
            batch_tasks=batch_tasks,
            seed=seed,
        )
        rollout_pv_r0 = int(cursor_state["policy_version"])
        pack_out = run_rollout_fn(
            global_step,
            rollout_pv_r0,
            active_vllm_dir,
            active_adapter_name,
            step_rows,
        )
        step_prompts_r0 = pack_out["step_prompts"]
        vllm_resp = pack_out["vllm_resp"]
        step_ipc_dir = pack_out["step_ipc_dir"]
        last_loaded_vllm_dir = active_vllm_dir

    t_roll = float(vllm_resp["elapsed_seconds"])
    vllm_tok_per_s = float(vllm_resp["throughput_tok_per_s"])
    protected_after_rollout: set[Path] = set()
    if active_vllm_dir is not None:
        protected_after_rollout.add(active_vllm_dir)
    if last_loaded_vllm_dir is not None:
        protected_after_rollout.add(last_loaded_vllm_dir)
    if prefetcher is not None and prefetcher.inflight_vllm_dir is not None:
        protected_after_rollout.add(prefetcher.inflight_vllm_dir)
    prune_staging_adapters(
        staging_dir,
        keep_last=staging_keep_last,
        protected=protected_after_rollout,
    )

    t_score = 0.0
    t_sc0 = time.perf_counter()
    scored_pack = collect_valid_step_items_fn(
        step_prompts=step_prompts_r0,
        vllm_tasks=vllm_resp["tasks"],
        global_step=global_step,
        policy_version=rollout_pv_r0,
        consecutive_control_faults=consecutive_control_faults,
        **collect_kwargs,
    )
    t_score += time.perf_counter() - t_sc0
    consecutive_control_faults = scored_pack["consecutive_control_faults"]

    def _resample_once_r0(round_idx: int) -> dict[str, Any]:
        nonlocal consecutive_control_faults, step_prompts_r0, vllm_resp
        nonlocal rollout_pv_r0, t_roll, t_score
        res_rows = (
            prefetcher.select_resample_rows()
            if prefetcher is not None
            else select_step_rows(
                curriculum_rows,
                cursor_state=cursor_state,
                batch_tasks=batch_tasks,
                seed=seed + round_idx * 10007,
            )
        )
        res_pv = int(cursor_state["policy_version"])
        res_pack = run_rollout_fn(
            global_step,
            res_pv,
            active_vllm_dir,
            active_adapter_name,
            res_rows,
            round_idx=round_idx,
        )
        t_roll += float(res_pack["vllm_resp"]["elapsed_seconds"])
        t_res_sc0 = time.perf_counter()
        res_scored = collect_valid_step_items_fn(
            step_prompts=res_pack["step_prompts"],
            vllm_tasks=res_pack["vllm_resp"]["tasks"],
            global_step=global_step,
            policy_version=res_pv,
            consecutive_control_faults=consecutive_control_faults,
            **collect_kwargs,
        )
        t_score += time.perf_counter() - t_res_sc0
        consecutive_control_faults = res_scored["consecutive_control_faults"]
        if res_scored["nonzero_var_groups"] > 0:
            step_prompts_r0 = res_pack["step_prompts"]
            vllm_resp = res_pack["vllm_resp"]
            rollout_pv_r0 = res_pv
        return res_scored

    scored_pack, resample_rounds_used = accumulate_cispo_resample_step(
        scored_pack,
        loss_mode=loss_mode,
        min_mixed_groups=min_mixed_groups,
        max_resample_rounds=max_resample_rounds,
        stop_requested=stop_requested,
        resample_once_fn=_resample_once_r0,
    )

    if prefetcher is not None and not prefetcher.has_inflight:
        if resample_rounds_used > 0:
            commit_prefetch_cursor(cursor_state, prefetcher.shadow_cursor)
        if global_step < target_end_step and not stop_requested:
            prefetcher.enqueue(
                global_step=global_step + 1,
                policy_version=int(cursor_state["policy_version"]),
                vllm_dir=active_vllm_dir,
                adapter_name=active_adapter_name,
            )

    return {
        "step_prompts_r0": step_prompts_r0,
        "vllm_resp": vllm_resp,
        "step_ipc_dir": step_ipc_dir,
        "last_loaded_vllm_dir": last_loaded_vllm_dir,
        "rollout_pv_r0": rollout_pv_r0,
        "t_roll": t_roll,
        "t_score": t_score,
        "vllm_tok_per_s": vllm_tok_per_s,
        "scored_pack": scored_pack,
        "resample_rounds_used": resample_rounds_used,
        "consecutive_control_faults": consecutive_control_faults,
    }


def experiment(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import torch.distributed as dist
    from PIL import Image
    from transformers import AutoConfig, AutoProcessor, AutoTokenizer

    rank, _local_rank, world_size, device, mesh, created_pg = _init_distributed()
    wb = OptionalWandbLogger(run=None)
    reward_backend: Any = None
    vllm_client: Any = None
    prefetcher: Any = None
    r3: CheckpointSafeR3 | None = None
    completed_cleanly = False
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

        trust_remote_code = resolve_trust_remote_code(
            getattr(args, "trust_remote_code", None),
            family=args.model_family if args.model_family != "auto" else None,
            weights_dir=args.model if Path(str(args.model)).is_dir() else None,
        )
        load_kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code}
        if Path(str(args.model)).is_dir():
            load_kwargs["local_files_only"] = True
        if args.revision is not None:
            load_kwargs["revision"] = args.revision

        t_load0 = time.perf_counter()
        config = AutoConfig.from_pretrained(str(args.model), **load_kwargs)
        family = resolve_model_family(args.model_family, config=config)
        if family.name == "glm5_next":
            args.reasoning_effort = normalize_glm5_reasoning_effort(args.reasoning_effort)
        elif family.name == "qwen4_moe":
            if (
                not getattr(args, "_reasoning_effort_explicit", True)
                and args.enable_thinking is not False
            ):
                args.reasoning_effort = "high"
            args.reasoning_effort = normalize_qwen4_reasoning_effort(
                args.reasoning_effort, enable_thinking=args.enable_thinking
            )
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
        allow_vision_lora = bool(getattr(args, "allow_vision_lora", False))
        vision_lora_scope = str(getattr(args, "vision_lora_scope", "merger"))
        ple_cpu_offload = bool(getattr(args, "ple_cpu_offload", False))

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
            trust_remote_code=trust_remote_code,
            allow_vision_lora=allow_vision_lora,
            vision_lora_scope=vision_lora_scope,
            ple_cpu_offload=ple_cpu_offload,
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
                model,
                ref_adapter_dir=ref_adapter_src_dir,
                adapter_name="default",
                pin_memory=True,
                allow_vision_lora=allow_vision_lora,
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
            if allow_vision_lora:
                info = loader_spec.export_vllm_adapter(
                    hf_dir, vllm_dir, overwrite=True, allow_vision_lora=True
                )
                loader_spec.verify_vllm_adapter(
                    vllm_dir, expected_hf_dir=hf_dir, allow_vision_lora=True
                )
            else:
                info = loader_spec.export_vllm_adapter(hf_dir, vllm_dir, overwrite=True)
                loader_spec.verify_vllm_adapter(vllm_dir, expected_hf_dir=hf_dir)
            return info

        def _verify_vllm_adapter(
            vllm_dir: Path, *, expected_hf_dir: Path | None = None
        ) -> dict[str, Any]:
            if allow_vision_lora:
                return loader_spec.verify_vllm_adapter(
                    vllm_dir, expected_hf_dir=expected_hf_dir, allow_vision_lora=True
                )
            return loader_spec.verify_vllm_adapter(vllm_dir, expected_hf_dir=expected_hf_dir)

        if args.resume is not None:
            restored = load_fsdp_grpo_checkpoint(
                args.resume,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                expected_identity=run_identity,
                device=device,
                vllm_verifier=_verify_vllm_adapter,
                allow_vision_lora=allow_vision_lora,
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
                model,
                staging_dir / "hf_v000000",
                adapter_name="default",
                rank=rank,
                overwrite=True,
                allow_vision_lora=allow_vision_lora,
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

        # Rank 0 connects to one or more vLLM-rs servers + domain-agnostic reward backend + optional tool server + W&B.
        vllm_client: VLLMRustClientPool | None = None
        prefetcher: AsyncBatchPrefetcher | None = None
        tool_client: ToolHTTPClient | None = None
        vllm_health: dict[str, Any] = {}
        active_adapter_name: str | None = None
        last_loaded_vllm_dir: Path | None = None
        vllm_v0_name: str = f"policy-v{int(cursor_state['policy_version']):06d}"
        resolved_vllm_urls = getattr(args, "resolved_vllm_urls", None) or [args.vllm_url]
        loss_mode = str(getattr(args, "loss_mode", "dr_grpo"))
        clip_eps_low = float(getattr(args, "clip_eps_low", 0.20))
        clip_eps_high = float(getattr(args, "clip_eps_high", 0.30))
        straggler_cutoff = float(getattr(args, "straggler_cutoff", 1.0))
        straggler_grace_seconds = float(getattr(args, "straggler_grace_seconds", 0.0))
        async_prefetch = bool(getattr(args, "async_prefetch", False))
        compaction_window_tokens = int(getattr(args, "compaction_window_tokens", 32768))
        compact_at_tokens = getattr(args, "compact_at_tokens", None)
        max_segments = int(getattr(args, "max_segments", 1))
        max_resample_rounds = int(getattr(args, "max_resample_rounds", 0))
        min_mixed_groups = int(getattr(args, "min_mixed_groups", 1))
        penalize_truncated_failures = bool(getattr(args, "penalize_truncated_failures", False))
        overlong_penalty_coef = float(getattr(args, "overlong_penalty_coef", 0.0))
        overlong_buffer_tokens = int(getattr(args, "overlong_buffer_tokens", 0))
        eff_max_response_tokens = resolve_eff_max_response_tokens(args)
        is_multiturn = int(getattr(args, "max_turns", 1)) > 1 or max_segments > 1
        pinned_unload_adapters: set[str] = set()

        startup_status: dict[str, Any] = {"status": "ok"}
        if rank == 0:
            try:
                clients_r0: list[Any] = []
                resolved_base_model = args.vllm_base_model or str(args.model)
                for url_idx, v_url in enumerate(resolved_vllm_urls):
                    probe_client = VLLMRustClient(
                        _build_vllm_rust_client_config(
                            args,
                            base_url=v_url,
                            base_model=resolved_base_model,
                            model_family=family.name,
                            layout=moe_layout,
                        )
                    )
                    health = probe_client.wait_ready(timeout_s=args.vllm_timeout)
                    if url_idx == 0:
                        vllm_health = health
                        served_models = vllm_health.get("models") or []
                        resolved_base_model = args.vllm_base_model or (
                            served_models[0] if served_models else str(args.model)
                        )
                    else:
                        served_models = health.get("models") or []
                    client_i = VLLMRustClient(
                        _build_vllm_rust_client_config(
                            args,
                            base_url=v_url,
                            base_model=resolved_base_model,
                            model_family=family.name,
                            layout=moe_layout,
                        )
                    )
                    if vllm_v0_name in served_models:
                        client_i.unload_lora_adapter(vllm_v0_name)
                    clients_r0.append(client_i)
                vllm_client = VLLMRustClientPool(clients_r0)
                assert active_vllm_dir is not None
                vllm_client.load_lora_adapter(vllm_v0_name, active_vllm_dir, load_inplace=False)
                active_adapter_name = vllm_v0_name
                last_loaded_vllm_dir = active_vllm_dir
                prune_staging_adapters(
                    staging_dir,
                    keep_last=args.staging_keep_last,
                    protected={active_vllm_dir},
                )

                reward_backend = build_reward_backend(args)
                if int(getattr(args, "max_turns", 1)) > 1:
                    eff_tool_url = args.tool_server_url or args.reward_url
                    token_env = args.tool_auth_token_env or (
                        args.reward_auth_token_env if args.tool_server_url is None else None
                    )
                    tool_auth_token: str | None = None
                    if token_env:
                        tool_auth_token = os.environ.get(token_env)
                        if not tool_auth_token:
                            raise RuntimeError(
                                f"Tool auth token env var {token_env!r} is unset or empty"
                            )
                    allow_non_loopback = bool(args.tool_allow_non_loopback) or (
                        args.tool_server_url is None and bool(args.reward_allow_non_loopback)
                    )
                    tool_client = ToolHTTPClient(
                        eff_tool_url,
                        timeout=args.tool_timeout,
                        auth_token=tool_auth_token,
                        allow_non_loopback=allow_non_loopback,
                    )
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
                        "trust_remote_code": trust_remote_code,
                        "allow_vision_lora": allow_vision_lora,
                        "vision_lora_scope": vision_lora_scope,
                        "ple_cpu_offload": ple_cpu_offload,
                        "max_turns": int(getattr(args, "max_turns", 1)),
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
        prompt_cache_lock = threading.Lock()

        def get_encoded_prompt(task_id: str) -> dict[str, Any]:
            with prompt_cache_lock:
                if task_id in prompt_cache:
                    return prompt_cache[task_id]
                row = rows_by_id[task_id]
                raw_img_paths = extract_row_image_paths(row, data_dir=args.data_dir)
                has_img = bool(raw_img_paths)
                if has_img and not has_vision_config:
                    raise ValueError(
                        f"Row {task_id!r} includes an image, but model config has no vision_config"
                    )
                resolved_img_paths: list[Path] = [
                    (p if p.is_absolute() else (args.data_dir / p)).resolve(strict=True)
                    for p in raw_img_paths
                ]
                row_sys_prompt = extract_row_system_prompt(row, row_id=task_id)
                row_tool_decls = extract_row_tool_declarations(row, row_id=task_id)
                content: Any = (
                    [
                        *({"type": "image"} for _ in resolved_img_paths),
                        {"type": "text", "text": str(row["prompt"])},
                    ]
                    if has_img
                    else str(row["prompt"])
                )
                hf_prompt, prefilled_open, prefilled_text = _render_node_grpo_prompt_and_flags(
                    family,
                    processor,
                    content,
                    reasoning_effort=args.reasoning_effort,
                    enable_thinking=args.enable_thinking,
                    system_prompt=row_sys_prompt,
                    tool_declarations=row_tool_decls,
                )
                pil_images: list[Any] = []
                if has_img:
                    for img_path in resolved_img_paths:
                        with Image.open(img_path) as im:
                            pil_images.append(im.convert("RGB"))

                if family.name == "qwen4_moe" and is_native_qwen4_processor(processor):
                    q4_messages: list[dict[str, Any]] = []
                    if row_sys_prompt is not None:
                        q4_messages.append({"role": "system", "content": row_sys_prompt})
                    q4_messages.append({"role": "user", "content": content})
                    unexpanded_ids = encode_qwen4_chat_tokens(
                        processor,
                        q4_messages,
                        reasoning_effort=args.reasoning_effort,
                        enable_thinking=args.enable_thinking,
                        add_generation_prompt=True,
                        tools=row_tool_decls,
                    )
                    if has_img:
                        batch = dict(
                            processor(
                                input_ids=[unexpanded_ids],
                                images=pil_images,
                                return_tensors="pt",
                            )
                        )
                    else:
                        batch = {
                            "input_ids": torch.tensor([unexpanded_ids], dtype=torch.long),
                            "attention_mask": torch.ones(
                                (1, len(unexpanded_ids)), dtype=torch.long
                            ),
                        }
                else:
                    proc_kwargs: dict[str, Any] = {
                        "text": [hf_prompt],
                        "return_tensors": "pt",
                        "padding": False,
                        "truncation": False,
                    }
                    if has_img:
                        proc_kwargs["images"] = pil_images
                    batch = dict(processor(**proc_kwargs))
                batch.pop("position_ids", None)
                batch.pop("rope_deltas", None)
                if has_img and batch.get("mm_token_type_ids") is None and "input_ids" in batch:
                    batch["mm_token_type_ids"] = build_mm_token_type_ids(
                        batch["input_ids"],
                        image_token_id=getattr(config, "image_token_id", family.image_pad_token_id),
                        video_token_id=getattr(config, "video_token_id", family.video_pad_token_id),
                    )
                prompt_toks = int(batch["input_ids"].shape[1])
                if prompt_toks >= args.max_length:
                    raise ValueError(
                        f"Prompt {task_id!r} has {prompt_toks} tokens >= --max-length={args.max_length}"
                    )
                img_path_strs = [str(p) for p in resolved_img_paths]
                raw_meta = row.get("metadata")
                cand_meta: dict[str, Any] = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
                for extra_key in (
                    "ground_truth",
                    "tests",
                    "entry_point",
                    "dataset",
                    "main_lean",
                    "challenge_source",
                    "lean_source",
                    "lean_toolchain",
                    "declaration",
                    "guard",
                    "alternatives",
                    "initial_files",
                ):
                    if (
                        extra_key in row
                        and row[extra_key] is not None
                        and extra_key not in cand_meta
                    ):
                        cand_meta[extra_key] = row[extra_key]
                resolved_main_lean = (
                    cand_meta.get("main_lean")
                    or cand_meta.get("challenge_source")
                    or cand_meta.get("lean_source")
                )
                if (
                    isinstance(resolved_main_lean, str)
                    and resolved_main_lean
                    and "main_lean" not in cand_meta
                ):
                    cand_meta["main_lean"] = resolved_main_lean
                prompt_cache[task_id] = {
                    "id": task_id,
                    "level": row.get("level"),
                    "prompt_text": str(row["prompt"]),
                    "system_prompt": row_sys_prompt,
                    "tool_declarations": row_tool_decls,
                    "metadata": cand_meta or None,
                    "vllm_prompt": hf_prompt,
                    "prefilled_open": prefilled_open,
                    "prefilled_text": prefilled_text,
                    "image_path": img_path_strs[0] if img_path_strs else None,
                    "image_paths": img_path_strs,
                    "image_token_id": getattr(config, "image_token_id", family.image_pad_token_id),
                    "video_token_id": getattr(config, "video_token_id", family.video_pad_token_id),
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

        def _tokenize_tool_text(text: str) -> list[int]:
            tok = getattr(processor, "tokenizer", processor)
            if family.name == "qwen4_moe":
                return tokenize_qwen4_tool_observation(tok, text)
            if hasattr(tok, "tokenize_segment") and callable(tok.tokenize_segment):
                return [int(x) for x in tok.tokenize_segment(text, allow_special=True)]
            encoded = tok(text, add_special_tokens=False)
            ids = encoded["input_ids"]
            if ids and isinstance(ids[0], list):
                ids = ids[0]
            return [int(x) for x in ids]

        def _run_rollout_for_step(
            step_num: int,
            pv_for_step: int,
            _vllm_dir_for_step: Any,
            adapter_name_for_step: str | None,
            rows_for_step: Sequence[Mapping[str, Any]],
            *,
            round_idx: int = 0,
        ) -> dict[str, Any]:
            assert vllm_client is not None
            prompts_for_step = [get_encoded_prompt(str(r["id"])) for r in rows_for_step]
            stop_ids = GLM5_STOP_TOKEN_IDS if family.name == "glm5_next" else family.stop_token_ids
            vllm_effort = (
                resolve_inkling_effort(args.reasoning_effort, enable_thinking=args.enable_thinking)
                if family.is_inkling
                else args.reasoning_effort
            )
            step_root_ipc_dir, local_ipc_dir = resolve_step_ipc_dir(
                ipc_dir, step_num, round_idx=round_idx
            )
            resp = run_node_multiturn_rollout_step(
                vllm_client=vllm_client,
                tool_executor=tool_client,
                tokenize_fn=_tokenize_tool_text,
                step_prompts=prompts_for_step,
                adapter_name=adapter_name_for_step,
                group_size=args.group_size,
                policy_version=pv_for_step,
                global_step=step_num,
                max_tokens=args.max_tokens,
                max_length=args.max_length,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                reasoning_effort=vllm_effort,
                stop_token_ids=stop_ids,
                return_routed_experts=(effective_r3_mode == "replay"),
                step_ipc_dir=local_ipc_dir,
                max_concurrency=args.rollout_concurrency,
                seed=args.seed + step_num * 97 + int(round_idx) * 10007,
                max_turns=int(getattr(args, "max_turns", 1)),
                family=family,
                enable_thinking=args.enable_thinking,
                processor=processor,
                rollout_concurrency=args.rollout_concurrency,
                straggler_cutoff=straggler_cutoff,
                straggler_grace_seconds=straggler_grace_seconds,
                compaction_window_tokens=compaction_window_tokens,
                compact_at_tokens=compact_at_tokens,
                max_segments=max_segments,
                per_rollout_async=is_multiturn,
            )
            resp.setdefault("rollout_policy_version", int(pv_for_step))
            return {
                "step_prompts": prompts_for_step,
                "vllm_resp": resp,
                "step_ipc_dir": step_root_ipc_dir,
                "round_ipc_dir": local_ipc_dir,
            }

        prefetcher: AsyncBatchPrefetcher | None = None
        if rank == 0 and async_prefetch and start_global_step < target_end_step:
            prefetcher = AsyncBatchPrefetcher(
                curriculum_rows=curriculum_rows,
                initial_cursor_state=cursor_state,
                batch_tasks=args.batch_tasks,
                seed=args.seed,
                rollout_fn=_run_rollout_for_step,
            )
            prefetcher.enqueue(
                global_step=start_global_step + 1,
                policy_version=int(cursor_state["policy_version"]),
                vllm_dir=active_vllm_dir,
                adapter_name=active_adapter_name,
            )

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
            valid_items_r0: list[tuple[dict[str, Any], dict[str, Any], float]] = []
            nonzero_var_r0 = 0
            resample_rounds_used = 0
            should_run_bwd_r0 = False
            rollout_pv_r0 = int(cursor_state["policy_version"])
            t_roll = 0.0
            t_score = 0.0
            vllm_tok_per_s = 0.0

            if rank == 0:
                try:
                    assert vllm_client is not None
                    r0_out = _run_rank0_rollout_score_and_prefetch_step(
                        prefetcher=prefetcher,
                        curriculum_rows=curriculum_rows,
                        cursor_state=cursor_state,
                        global_step=global_step,
                        target_end_step=target_end_step,
                        stop_requested=stop_requested,
                        active_vllm_dir=active_vllm_dir,
                        active_adapter_name=active_adapter_name,
                        batch_tasks=args.batch_tasks,
                        seed=args.seed,
                        staging_dir=staging_dir,
                        staging_keep_last=args.staging_keep_last,
                        loss_mode=loss_mode,
                        min_mixed_groups=min_mixed_groups,
                        max_resample_rounds=max_resample_rounds,
                        consecutive_control_faults=consecutive_control_faults,
                        run_rollout_fn=_run_rollout_for_step,
                        collect_valid_step_items_fn=_collect_valid_step_items,
                        collect_kwargs={
                            "reward_backend": reward_backend,
                            "advantage_norm": args.advantage_norm,
                            "on_control_fault": args.on_control_fault,
                            "max_consecutive_control_faults": args.max_consecutive_control_faults,
                            "identity_box": identity_box,
                            "family": family,
                            "enable_thinking": args.enable_thinking,
                            "loss_mode": loss_mode,
                            "straggler_cutoff": straggler_cutoff,
                            "penalize_truncated_failures": penalize_truncated_failures,
                            "overlong_penalty_coef": overlong_penalty_coef,
                            "overlong_buffer_tokens": overlong_buffer_tokens,
                            "max_response_tokens": eff_max_response_tokens,
                        },
                    )
                    step_prompts_r0 = r0_out["step_prompts_r0"]
                    step_ipc_dir = r0_out["step_ipc_dir"]
                    last_loaded_vllm_dir = r0_out["last_loaded_vllm_dir"]
                    rollout_pv_r0 = int(r0_out["rollout_pv_r0"])
                    t_roll = float(r0_out["t_roll"])
                    t_score = float(r0_out["t_score"])
                    vllm_tok_per_s = float(r0_out["vllm_tok_per_s"])
                    scored_pack = r0_out["scored_pack"]
                    resample_rounds_used = int(r0_out["resample_rounds_used"])
                    consecutive_control_faults = int(r0_out["consecutive_control_faults"])

                    valid_items_r0 = scored_pack["valid_items"]
                    nonzero_var_r0 = int(scored_pack["nonzero_var_groups"])
                    should_run_bwd_r0 = (
                        bool(valid_items_r0) and nonzero_var_r0 > 0
                        if loss_mode == "cispo"
                        else bool(valid_items_r0)
                        and not (nonzero_var_r0 == 0 and args.kl_coef == 0.0)
                    )
                    # Compute CISPO denominators on Rank 0 before wave planning so all other ranks
                    # wait at the single _broadcast_object_from_rank0 barrier (never deadlocking on
                    # an asymmetric all_reduce if Rank 0 raises during rollout/scoring).
                    z_pos, z_neg, global_active_tokens = compute_global_cispo_denominators(
                        valid_items_r0 if should_run_bwd_r0 else [],
                        all_reduce_sum_fn=lambda vec: vec,
                    )
                    if loss_mode == "cispo" and (z_pos + z_neg) <= 0.0 and args.kl_coef == 0.0:
                        should_run_bwd_r0 = False
                    waves_r0 = (
                        plan_grpo_waves(
                            valid_items_r0,
                            world_size,
                            z_pos=z_pos,
                            z_neg=z_neg,
                            global_active_tokens=global_active_tokens,
                        )
                        if should_run_bwd_r0
                        else []
                    )
                    step_pack = {
                        "status": "ok",
                        "waves": waves_r0,
                        "nonzero_var_groups": nonzero_var_r0,
                        "should_run_bwd": should_run_bwd_r0,
                        "rollout_pv": rollout_pv_r0,
                        "z_pos": z_pos,
                        "z_neg": z_neg,
                        "global_active_tokens": global_active_tokens,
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
            rollout_pv = int(step_pack["rollout_pv"])
            z_pos = float(step_pack.get("z_pos", 0.0))
            z_neg = float(step_pack.get("z_neg", 0.0))
            global_active_tokens = float(step_pack.get("global_active_tokens", 0.0))
            train_pv = int(cursor_state["policy_version"])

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
                        base_prompt = get_encoded_prompt(slot["task_id"])
                        prompt = _resolve_dynamic_segment_prompt(
                            base_prompt, slot, processor=processor
                        )
                        tok_ids = slot["token_ids"]
                        beh_lps = slot["old_logprobs"]
                        is_real = bool(slot["is_real"])
                        adv = float(slot["advantage"])
                        rollout_mask_val = float(slot.get("rollout_mask", 1.0))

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
                                slot_roll_pv = int(slot.get("rollout_policy_version", rollout_pv))
                                diag = cross_engine_parity_diagnostics(
                                    beh_lps,
                                    learner_old_lp_temp.float().cpu().tolist(),
                                    off_policy_cfg,
                                    mask=asst_mask,
                                    rollout_policy_version=slot_roll_pv,
                                    train_policy_version=train_pv,
                                    async_prefetch=async_prefetch,
                                )
                                if not diag["passed"]:
                                    local_parity_failed = True

                                eff_ref_lp = (
                                    ref_lp_t1 if ref_lp_t1 is not None else new_lp_t1.detach()
                                )
                                try:
                                    if loss_mode == "cispo":
                                        scaled_loss, loss_m = cispo_sequence_loss(
                                            new_logprobs=new_lp_temp,
                                            behavior_logprobs=beh_lps,
                                            advantage=adv,
                                            rollout_mask=rollout_mask_val,
                                            assistant_mask=asst_mask,
                                            z_pos=float(slot.get("z_pos", z_pos)),
                                            z_neg=float(slot.get("z_neg", z_neg)),
                                            eps_low=clip_eps_low,
                                            eps_high=clip_eps_high,
                                            kl_coef=args.kl_coef,
                                            new_logprobs_t1=new_lp_t1,
                                            ref_logprobs_t1=ref_lp_t1,
                                            global_active_tokens=float(
                                                slot.get(
                                                    "global_active_tokens", global_active_tokens
                                                )
                                            ),
                                        )
                                        fsdp_loss = scaled_loss * float(world_size)
                                        local_items_processed += 1
                                        local_pg_loss += loss_m["pg_loss"]
                                        local_kl_ref_loss += loss_m["kl_loss"]
                                        local_kl_ref_k3_sum += loss_m["kl_ref_k3"]
                                    else:
                                        eff_token_norm = (
                                            "global_active"
                                            if (
                                                is_multiturn
                                                and args.resolved_token_norm == "fixed_budget"
                                            )
                                            or args.resolved_token_norm == "global_active"
                                            else args.resolved_token_norm
                                        )
                                        eff_batch_denom = (
                                            1
                                            if eff_token_norm == "global_active"
                                            else fixed_batch_denom
                                        )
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
                                            token_norm=eff_token_norm,
                                            max_tokens=args.max_tokens,
                                            batch_denom=eff_batch_denom,
                                            assistant_mask=asst_mask,
                                            global_active_tokens=float(
                                                slot.get(
                                                    "global_active_tokens", global_active_tokens
                                                )
                                            ),
                                        )
                                        # Multiply by world_size to cancel FSDP2's 1/world_size grad average!
                                        fsdp_loss = scaled_loss * float(world_size)
                                        local_items_processed += 1
                                        local_pg_loss += loss_m["pg_loss"] / float(eff_batch_denom)
                                        local_kl_ref_loss += loss_m["kl_loss"] / float(
                                            eff_batch_denom
                                        )
                                        local_kl_ref_k3_sum += loss_m["kl_ref_k3"]
                                except ValueError:
                                    local_nonfinite_loss = True
                                    fsdp_loss = (
                                        new_lp_temp.nan_to_num(0.0).sum()
                                        + new_lp_t1.nan_to_num(0.0).sum()
                                    ) * 0.0
                                else:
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
                nonfinite_grad_names = [
                    name
                    for name, p in trainable.items()
                    if p.grad is not None
                    and not bool(torch.isfinite(_param_local_view(p.grad)).all())
                ]
                local_nonfinite_grad = bool(nonfinite_grad_names)
                if local_nonfinite_grad:
                    import sys

                    print(
                        f"[rank {rank}] Nonfinite LoRA gradients at step {global_step} "
                        f"({len(nonfinite_grad_names)} params, sample={nonfinite_grad_names[:5]})",
                        file=sys.stderr,
                        flush=True,
                    )
                step_has_vision = any(
                    bool(it.get("has_image")) for w in waves for it in w if it is not None
                )
                missing_grad_names = [
                    name
                    for name, p in trainable.items()
                    if p.grad is None
                    and ".indexer." not in name.lower()
                    and (
                        step_has_vision
                        or ("vision" not in name.lower() and "visual" not in name.lower())
                    )
                ]
                local_missing_grad = nonzero_var_groups > 0 and bool(missing_grad_names)
                if local_missing_grad:
                    import sys

                    print(
                        f"[rank {rank}] Missing LoRA gradients at step {global_step} "
                        f"({len(missing_grad_names)} params, sample={missing_grad_names[:5]})",
                        file=sys.stderr,
                        flush=True,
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
                    allow_vision_lora=allow_vision_lora,
                )
                vllm_cur = staging_dir / f"vllm_v{pv:06d}"
                sync_status: dict[str, Any] = {"status": "ok"}
                if rank == 0:
                    try:
                        assert vllm_client is not None
                        _export_and_verify_vllm(hf_cur, vllm_cur)
                        new_adapter_name = f"policy-v{pv:06d}"
                        prev_adapter_name = active_adapter_name
                        if prev_adapter_name is not None and prev_adapter_name != new_adapter_name:
                            pinned_unload_adapters.add(prev_adapter_name)
                        if args.sanity_probe and pv == 1 and prev_adapter_name is not None:
                            # Load new adapter alongside previous so probe compares both cleanly.
                            vllm_client.load_lora_adapter(
                                new_adapter_name,
                                vllm_cur,
                                load_inplace=False,
                                inflight_rollouts=(
                                    1
                                    if (prefetcher is not None and prefetcher.has_inflight)
                                    else vllm_client.total_inflight
                                ),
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
                            if not probe_report.get("logprobs_changed"):
                                raise RuntimeError(
                                    f"vLLM-rs LoRA hot-reload did not change logprobs: {probe_report}"
                                )
                        else:
                            vllm_client.load_lora_adapter(
                                new_adapter_name,
                                vllm_cur,
                                load_inplace=False,
                                inflight_rollouts=(
                                    1
                                    if (prefetcher is not None and prefetcher.has_inflight)
                                    else vllm_client.total_inflight
                                ),
                            )
                        active_adapter_name = new_adapter_name
                        active_vllm_dir = vllm_cur
                        inflight_adapter = (
                            prefetcher.inflight_adapter_name if prefetcher is not None else None
                        )
                        for old_ad in sorted(pinned_unload_adapters):
                            if old_ad != active_adapter_name and old_ad != inflight_adapter:
                                vllm_client.unload_lora_adapter(old_ad)
                                pinned_unload_adapters.discard(old_ad)
                        protected_dirs: set[Path] = {active_vllm_dir}
                        if last_loaded_vllm_dir is not None:
                            protected_dirs.add(last_loaded_vllm_dir)
                        if prefetcher is not None and prefetcher.inflight_vllm_dir is not None:
                            protected_dirs.add(prefetcher.inflight_vllm_dir)
                        prune_staging_adapters(
                            staging_dir,
                            keep_last=args.staging_keep_last,
                            protected=protected_dirs,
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
                    allow_vision_lora=allow_vision_lora,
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
                    "z_pos": round(float(z_pos), 4),
                    "z_neg": round(float(z_neg), 4),
                    "excluded_faults": scored_pack["excluded_fault_tasks"],
                    "infra_excluded_count": int(scored_pack.get("infra_excluded_count", 0)),
                    "resample_rounds_used": resample_rounds_used,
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
            allow_vision_lora=allow_vision_lora,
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
        completed_cleanly = True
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
            if prefetcher is not None:
                prefetcher.close(wait=False)
            if vllm_client is not None:
                vllm_client.close()
            if reward_backend is not None:
                if args.signal_exit_on_done and hasattr(reward_backend, "signal_exit"):
                    reward_backend.signal_exit()
                reward_backend.close()
            wb.finish()
        # Only destroy the process group on clean completion; on an unhandled exception,
        # sibling ranks may still be waiting on a collective and destroy_process_group()
        # would deadlock for the full NCCL watchdog timeout (e.g. 480s).
        if created_pg and dist.is_initialized() and completed_cleanly:
            dist.destroy_process_group()


def main(argv: Sequence[str] | None = None) -> None:
    """Console/module entrypoint; heavy dependencies load only after CPU CLI validation."""
    experiment(arguments(argv))


if __name__ == "__main__":
    main()
