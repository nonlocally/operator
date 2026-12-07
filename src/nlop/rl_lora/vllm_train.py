"""2-GPU Online Dr. GRPO trainer (rollout vLLM worker + HF BF16 PEFT).

Split-GPU architecture:
- Rollout GPU: persistent vLLM worker (``nlop.rl_lora.vllm_worker``) with
  ``enable_return_routed_experts=True``, ``logprobs_mode="processed_logprobs"``,
  exact prompt-token alignment via ``ModelFamilyAdapter`` +
  ``verify_prompt_token_alignment``, and dynamic ``LoRARequest`` hot-reload.
- Trainer GPU: persistent HF BF16 PEFT trainer with ``CheckpointSafeR3``
  MoE LIFO replay, non-reentrant gradient checkpointing (``use_reentrant=False``),
  memory-efficient ``logits_to_keep`` completion logprobs, and atomic full-state
  step-boundary checkpoint/resume.

Key mathematical & systems invariants:
1. Exact visual/text prompt token alignment via ``ModelFamilyAdapter`` and
   ``verify_prompt_token_alignment``.
2. Default ``max_tokens=8192``, ``temperature=1.0``, ``top_p=1.0``; Schulman K3
   ``kl_ref`` is ALWAYS computed at ``T=1.0`` separately from any temperature-scaled
   TIS importance ratio when ``temperature != 1.0``.
3. Fixed ``B * G`` batch denominator across all valid non-faulted groups (never
   dividing by ``n_active``); ``kl_ref`` is always applied across all valid groups,
   including zero-variance groups.
4. Dr. GRPO default (``--advantage-norm dr_grpo``): unscaled centered advantages
   ``r - group_mean`` with fixed token-budget denominator ``1 / max_tokens``
   (eliminating both difficulty bias and response-length bias), plus ``group_std``
   ablation mode with per-sequence token mean ``1 / |y_i|``.
5. Supports both ``r0_base`` init (via ``model.disable_adapter()`` for reference
   logprobs when ``--init-adapter`` is omitted) and ``--init-adapter`` warm-start
   (via frozen ``"ref"`` LoRA adapter).
6. Atomic full-state step-boundary checkpoints (HF LoRA + verified vLLM-remapped
   LoRA + optional frozen ref adapter + optimizer + LR scheduler + Python/NumPy/
   Torch/CUDA RNG + exact step/curriculum cursor + ``checkpoint_state.json`` +
   SHA-256 ``manifest.json``) plus optional W&B logging (disabled if unset).
7. Clean systems ablation flags ``--r3-mode {replay,off}`` and
   ``--tis-mode {clipped,off}``.
8. Pluggable domain-agnostic reward evaluation via ``nlop.rewards.RewardBackend``
   (HTTP ``RewardHTTPClient``, atomic ``SpoolRewardBackend``, or
   ``InProcessRewardBackend``), strictly preserving abort-never-zero fault semantics.
9. Thinking-trace parsing via ``ModelFamilyAdapter.parse_thinking_trace`` with
   explicit ``truncated`` classification (``finish_reason == "length"`` or
   ``truncated_in_thinking`` -> ``status="truncated"``, ``reward=0.0``,
   never routed to evaluation).

Importing this module pulls in only the Python standard library and stdlib-only
``nlop`` helpers; ``torch``, ``transformers``, ``peft``, ``numpy``, ``PIL``,
``safetensors``, and ``wandb`` are imported lazily at runtime.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import enum
import errno
import hashlib
import inspect
import io
import json
import logging
import math
import os
import random
import re
import shutil
import signal
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from nlop.data import (
    augment_prompt_batch_with_tool_images,
    build_mm_token_type_ids,
    cuda_batch,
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
    INKLING_ATTENTION_SUFFIXES,
    LORA_TARGET_PRESETS,
    VISION_LORA_SCOPES,
    format_inkling_tool_result,  # noqa: F401
    parse_inkling_tool_call,  # noqa: F401
    resolve_attn_implementation,
    select_lora_target_modules,
)
from nlop.inkling import (
    normalize_reasoning_effort as normalize_inkling_effort,
)
from nlop.model_families import (
    FP8_MODES,
    IMAGE_RESOLUTION_MODES,
    MODEL_FAMILIES,
    ModelFamilyAdapter,
    build_family_hf_prompt_for_rl,
    build_fp8_quantization_config,
    build_image_processor_kwargs,
    encode_qwen4_chat_tokens,
    export_vllm_adapter,
    is_native_qwen4_processor,
    load_config_json,
    normalize_qwen4_reasoning_effort,
    resolve_effective_r3_mode,
    resolve_model_family,
    resolve_trust_remote_code,
    verify_vllm_adapter_export,
)
from nlop.rewards import (
    RewardBackend,
    RewardBatchResult,
    RewardCandidate,
    RewardMeasurementFault,
    RewardSourceError,
    build_reward_backend,
    is_sha256_hex,
)
from nlop.rewards.protocol import (
    is_loopback_host,
    normalize_tool_request,
    normalize_tool_response,
    parse_strict_json,
)
from nlop.rl_lora.checkpoint import CheckpointError, _fsync, _normalize
from nlop.rl_lora.r3 import CheckpointSafeR3, assert_zero_lora_dropout
from nlop.rl_lora.vllm_backend import (
    INKLING2_MINI_LAYOUT,
    MoERoutingLayout,
    OffPolicyCorrectionConfig,
    cross_engine_parity_diagnostics,
    verify_prompt_token_alignment,
    vllm_routed_experts_to_r3_snapshot,
)
from nlop.rl_lora.vllm_backend import (
    normalize_reasoning_effort as normalize_vllm_effort,
)
from nlop.telemetry import OptionalWandbLogger, append_jsonl, atomic_write_json, rename_exclusive

CHECKPOINT_SCHEMA_VERSION = 1
CHECKPOINT_KIND = "nlop.online-grpo-step-boundary"
ADVANTAGE_NORM_MODES = ("dr_grpo", "group_std")
TOKEN_NORM_MODES = ("auto", "fixed_budget", "seq_mean")
R3_MODES = ("replay", "off")
TIS_MODES = ("clipped", "off")
REWARD_BACKENDS = ("http", "spool", "in_process")
PARITY_GATE_MODES = ("fail", "warn")
CONTROL_FAULT_MODES = ("abort", "exclude")
DEFAULT_STAGING_KEEP_LAST = 3

_LOGGER = logging.getLogger(__name__)
_STAGING_ADAPTER_DIR_RE = re.compile(r"^(hf|vllm)_v(\d+)$")

_CORE_CHECKPOINT_FILES = {
    "adapter/adapter_config.json",
    "adapter/adapter_model.safetensors",
    "adapter_vllm/adapter_config.json",
    "adapter_vllm/adapter_model.safetensors",
    "adapter_vllm/remap_manifest.json",
    "optimizer.pt",
    "scheduler.pt",
    "rng.pt",
    "rng.json",
    "checkpoint_state.json",
    "identity.json",
}
_REF_ADAPTER_FILES = {
    "ref_adapter/adapter_config.json",
    "ref_adapter/adapter_model.safetensors",
}

_atomic_write_json = atomic_write_json


# ---------------------------------------------------------------------------
# CLI & configuration
# ---------------------------------------------------------------------------


def resolve_token_norm(advantage_norm: str, token_norm: str) -> str:
    """Resolve ``auto`` token normalization: ``fixed_budget`` for Dr. GRPO, ``seq_mean`` for group_std."""
    if advantage_norm not in ADVANTAGE_NORM_MODES:
        raise ValueError(f"Unsupported advantage_norm: {advantage_norm!r}")
    if token_norm not in TOKEN_NORM_MODES:
        raise ValueError(f"Unsupported token_norm: {token_norm!r}")
    if token_norm == "auto":
        return "fixed_budget" if advantage_norm == "dr_grpo" else "seq_mean"
    return token_norm


def arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="2-GPU Online Dr. GRPO trainer (rollout vLLM worker + HF BF16 R3/TIS)."
    )
    parser.add_argument(
        "--model",
        "--weights",
        dest="model",
        required=True,
        help="Pinned model ID or local model weights directory.",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Immutable 40-character hexadecimal Hub commit SHA (optional for local weight dirs).",
    )
    parser.add_argument("--run-name", default="online-grpo")
    parser.add_argument(
        "--output-dir",
        "--out-dir",
        dest="output_dir",
        type=Path,
        required=True,
        help="Output directory for metrics, rollouts, and atomic step-boundary checkpoints.",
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
        help="Fast local IPC directory for routed_experts .npy files (default: <output-dir>/ipc).",
    )
    parser.add_argument(
        "--init-adapter",
        type=Path,
        default=None,
        help="Optional HF LoRA warm-start directory; omit for r0_base (disable_adapter ref).",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Atomic step-boundary checkpoint directory for exact full-state resume.",
    )
    parser.add_argument("--vllm-url", default="http://127.0.0.1:8017")
    parser.add_argument("--vllm-pid", type=int, default=0)
    parser.add_argument("--vllm-timeout", type=float, default=600.0)

    # Optimization & sampling defaults
    parser.add_argument("--steps", type=int, default=150, help="Total target steps across resumes.")
    parser.add_argument(
        "--stop-after",
        type=int,
        default=None,
        help="Optional bounded cap on additional steps in this allocation.",
    )
    parser.add_argument("--batch-tasks", type=int, default=4, help="Tasks per step (B).")
    parser.add_argument("--group-size", type=int, default=4, help="Rollouts per task (G).")
    parser.add_argument(
        "--max-tokens",
        "--max-new-tokens",
        dest="max_tokens",
        type=int,
        default=8192,
        help="Maximum completion tokens per rollout (default 8192).",
    )
    parser.add_argument("--max-length", type=int, default=16384)
    parser.add_argument("--max-image-pixels", type=int, default=256 * 28 * 28)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--reasoning-effort", default="0.2")
    parser.add_argument("--lr", type=float, default=8e-6)
    parser.add_argument(
        "--min-lr",
        type=float,
        default=None,
        help="Minimum cosine LR floor (defaults to min(2e-6, lr)).",
    )
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--kl-coef", type=float, default=0.02)
    parser.add_argument("--clip-epsilon", type=float, default=0.2)
    parser.add_argument("--tis-cap", type=float, default=2.0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument(
        "--advantage-norm",
        choices=ADVANTAGE_NORM_MODES,
        default="dr_grpo",
        help="dr_grpo (r - group_mean, default) or group_std ((r - mean) / max(std, floor)).",
    )
    parser.add_argument(
        "--token-norm",
        choices=TOKEN_NORM_MODES,
        default="auto",
        help="fixed_budget (1/max_tokens), seq_mean (1/|y_i|), or auto (dr_grpo->fixed_budget).",
    )

    # Systems ablation switches
    parser.add_argument(
        "--r3-mode",
        choices=R3_MODES,
        default="replay",
        help="CheckpointSafeR3 routing replay mode: 'replay' (default) or 'off' (No-R3 ablation).",
    )
    parser.add_argument(
        "--r3",
        choices=("auto", "on", "off"),
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--tis-mode",
        choices=TIS_MODES,
        default="clipped",
        help="Truncated importance sampling mode: 'clipped' (default) or 'off' (R3-only ablation).",
    )
    parser.add_argument(
        "--parity-gate",
        choices=PARITY_GATE_MODES,
        default="fail",
        help="Action on cross-engine parity threshold exceedance ('fail' default; 'warn' for No-R3 ablation).",
    )
    parser.add_argument("--max-mean-abs-err", type=float, default=0.20)
    parser.add_argument("--max-seq-abs-err", type=float, default=20.0)
    parser.add_argument("--max-k3-kl", type=float, default=0.10)
    parser.add_argument("--max-tis-clipped-frac", type=float, default=0.15)

    # LoRA & model configuration
    parser.add_argument(
        "--model-family",
        choices=MODEL_FAMILIES,
        default="auto",
        help="Model family adapter ('auto' dispatches from config.model_type).",
    )
    parser.add_argument(
        "--fp8-mode",
        choices=FP8_MODES,
        default="auto",
        help="FP8 loading mode ('auto' uses FineGrainedFP8Config(dequantize=True) on FP8 checkpoints).",
    )
    think_group = parser.add_mutually_exclusive_group()
    think_group.add_argument(
        "--enable-thinking",
        dest="enable_thinking",
        action="store_true",
        default=None,
        help="Explicitly enable thinking mode.",
    )
    think_group.add_argument(
        "--no-thinking",
        dest="enable_thinking",
        action="store_false",
        help="Explicitly disable thinking mode.",
    )
    parser.add_argument(
        "--image-resolution",
        choices=IMAGE_RESOLUTION_MODES,
        default="native",
        help="Image processor resolution policy ('native' or 'budget' capped at --max-image-pixels).",
    )
    parser.add_argument("--attn-implementation", choices=ATTN_IMPLEMENTATIONS, default="auto")
    parser.add_argument("--lora-targets", choices=LORA_TARGET_PRESETS, default="auto")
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
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=None)
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        default=True,
        help="Enable non-reentrant gradient checkpointing (default on).",
    )
    parser.add_argument(
        "--no-gradient-checkpointing",
        dest="gradient_checkpointing",
        action="store_false",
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

    # Optional W&B logging (gracefully disabled when --wandb-project is unset)
    parser.add_argument(
        "--wandb-project",
        "--project",
        dest="wandb_project",
        default=None,
        help="Optional W&B project name; leave unset to disable W&B logging.",
    )
    parser.add_argument(
        "--wandb-entity",
        "--entity",
        dest="wandb_entity",
        default=None,
    )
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
        ("max_length", 128, 131072),
        ("lora_rank", 1, 128),
        ("save_every", 1, 100_000),
        ("max_turns", 1, 64),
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
        ("tool_timeout", 0.0, 3600.0, False),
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

    raw_effort_str = str(args.reasoning_effort).strip().lower()
    if args.model_family == "qwen4_moe" or raw_effort_str == "off":
        try:
            normalized_effort = normalize_qwen4_reasoning_effort(
                args.reasoning_effort, enable_thinking=args.enable_thinking
            )
        except ValueError as exc:
            parser.error(str(exc))
    else:
        try:
            normalized_effort = normalize_inkling_effort(args.reasoning_effort)
        except ValueError as exc:
            parser.error(str(exc))

    if args.model_family != "auto":
        explicit_family = resolve_model_family(args.model_family)
        args.r3_mode = resolve_effective_r3_mode(args.r3_mode, explicit_family)
        if explicit_family.is_inkling:
            args.reasoning_effort = normalize_vllm_effort(args.reasoning_effort)
        elif explicit_family.name == "qwen4_moe":
            args.reasoning_effort = str(normalized_effort)
        else:
            args.reasoning_effort = str(normalized_effort)
    else:
        # Defer Inkling-only numeric mapping ("medium" -> "0.7") until resolve_model_family()
        # so named efforts stay intact for XML-think templates.
        args.reasoning_effort = str(normalized_effort)

    args.resolved_token_norm = resolve_token_norm(args.advantage_norm, args.token_norm)
    args.max_new_tokens = args.max_tokens
    return args


# ---------------------------------------------------------------------------
# Pure-Python math: Dr. GRPO advantages, LR schedule, loss reference & truncation
# ---------------------------------------------------------------------------


def compute_group_advantages(
    rewards: Sequence[float],
    *,
    mode: str = "dr_grpo",
    skip_std_tol: float = 1e-6,
    std_floor: float = 0.01,
    adv_clip: float | None = 3.0,
) -> tuple[list[float], bool, float]:
    """Compute group-relative advantages for Dr. GRPO or std-normalized GRPO.

    - ``dr_grpo`` (default): ``r_i - mean(r)`` with NO std division, eliminating
      difficulty bias where near-zero variance groups inflate tiny reward differences.
    - ``group_std``: ``clip((r_i - mean(r)) / max(std, std_floor), -adv_clip, adv_clip)``.

    Returns ``(advantages, has_signal, population_std)``.
    """
    if mode not in ADVANTAGE_NORM_MODES:
        raise ValueError(f"Unsupported advantage_norm mode: {mode!r}")
    if isinstance(rewards, (str, bytes)):
        raise TypeError("rewards must be a sequence of finite floats")
    vals = [float(r) for r in rewards]
    n = len(vals)
    if n < 2:
        raise ValueError("Group advantages require at least 2 rewards")
    if any(not math.isfinite(r) for r in vals):
        raise ValueError("All rewards must be finite")

    mean = math.fsum(vals) / n
    centered = [r - mean for r in vals]
    var = math.fsum(c * c for c in centered) / n
    std = math.sqrt(max(0.0, var))
    if std <= skip_std_tol:
        return [0.0] * n, False, std

    if mode == "dr_grpo":
        return centered, True, std

    denom = max(std, float(std_floor))
    if adv_clip is not None:
        clip = float(adv_clip)
        advs = [max(-clip, min(clip, c / denom)) for c in centered]
    else:
        advs = [c / denom for c in centered]
    return advs, True, std


def cosine_warmup_lr_multiplier(
    step_idx: int,
    *,
    total_steps: int,
    warmup_steps: int,
    lr: float,
    min_lr: float,
) -> float:
    """LR multiplier in ``[min_lr/lr, 1.0]`` for 0-indexed optimizer/scheduler step ``step_idx``.

    Designed for ``torch.optim.lr_scheduler.LambdaLR`` so checkpointing the scheduler's
    ``state_dict()`` preserves exact warmup + cosine progression across resumes.
    """
    if lr <= 0.0:
        raise ValueError("lr must be positive")
    if total_steps <= 1:
        return 1.0
    step_1 = step_idx + 1
    if warmup_steps > 0 and step_1 <= warmup_steps:
        return step_1 / float(warmup_steps)
    if warmup_steps == 0:
        prog = min(1.0, max(0.0, step_idx / float(max(1, total_steps - 1))))
    else:
        decay_steps = max(1, total_steps - warmup_steps)
        prog = min(1.0, max(0.0, (step_1 - warmup_steps) / float(decay_steps)))
    target_lr = min_lr + (lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * prog))
    return target_lr / lr


def classify_rollout_candidate(
    cand: Mapping[str, Any],
    *,
    family: ModelFamilyAdapter | str | None = None,
    enable_thinking: bool | None = None,
    prefilled_open: bool | None = None,
) -> dict[str, Any]:
    """Parse a rollout candidate strictly through its ``ModelFamilyAdapter`` thinking parser.

    Explicitly marks ``finish_reason == "length"`` or ``truncated_in_thinking`` as
    ``truncated=True`` with ``final_text=""``, ``completion=""``, and ``code=""`` so
    truncated thinking prose is NEVER routed to reward evaluation.
    """
    adapter = (
        resolve_model_family(family)
        if family is not None
        else resolve_model_family("inkling2_loop")
    )
    finish_reason = cand.get("finish_reason")
    raw_text = cand.get("raw_text")
    if isinstance(raw_text, str):
        parsed = adapter.parse_thinking_trace(
            raw_text,
            enable_thinking=enable_thinking,
            prefilled_open=prefilled_open,
            prefilled_text=False,
            finish_reason=finish_reason,
        )
        has_thinking = parsed.has_thinking
        has_content_text = parsed.has_content_text
        truncated_in_thinking = parsed.truncated_in_thinking
        ended_cleanly = parsed.ended_cleanly
        final_text = parsed.final_text
        code = parsed.code
    else:
        has_thinking = bool(cand.get("has_thinking", False))
        has_content_text = bool(cand.get("has_content_text", False))
        truncated_in_thinking = bool(
            cand.get("truncated_in_thinking", has_thinking and not has_content_text)
        )
        ended_cleanly = bool(cand.get("ended_cleanly", finish_reason == "stop"))
        final_text = str(cand.get("final_text") or cand.get("completion") or cand.get("code") or "")
        code = str(cand.get("code") or "")

    tool_done_stop = cand.get("stop_reason") == "tool_done"
    truncated = bool(
        cand.get("truncated", False)
        or finish_reason == "length"
        or truncated_in_thinking
        or (has_thinking and not has_content_text and not tool_done_stop)
    )
    clean_text = "" if truncated else final_text
    if tool_done_stop and not truncated and not clean_text:
        clean_text = str(cand.get("final_text") or cand.get("completion") or "")
    return {
        **dict(cand),
        "has_thinking": has_thinking,
        "has_content_text": has_content_text,
        "truncated_in_thinking": truncated_in_thinking,
        "ended_cleanly": (ended_cleanly or tool_done_stop) and not truncated,
        "truncated": truncated,
        "final_text": clean_text,
        "completion": clean_text,
        "code": "" if truncated else code,
    }


def _normalize_assistant_mask_list(
    assistant_mask: Sequence[int | float | bool] | None, n_tok: int
) -> tuple[list[float], int]:
    if assistant_mask is None:
        return [1.0] * n_tok, n_tok
    if isinstance(assistant_mask, (str, bytes)) or len(assistant_mask) != n_tok:
        raise ValueError("assistant_mask must be a 1D sequence matching logprob length")
    mask_vals: list[float] = []
    n_active = 0
    for m_raw in assistant_mask:
        m_val = 1.0 if m_raw is True else (0.0 if m_raw is False else float(m_raw))
        if not math.isfinite(m_val) or m_val not in (0.0, 1.0):
            raise ValueError("assistant_mask must contain only finite zero/one values")
        if m_val == 1.0:
            n_active += 1
        mask_vals.append(m_val)
    if n_active < 1:
        raise ValueError("assistant_mask requires at least one active assistant token")
    return mask_vals, n_active


def dr_grpo_sequence_loss_reference(
    *,
    new_logprobs_temp: Sequence[float],
    learner_old_logprobs_temp: Sequence[float],
    behavior_logprobs: Sequence[float],
    new_logprobs_t1: Sequence[float],
    ref_logprobs_t1: Sequence[float],
    advantage: float,
    kl_coef: float,
    clip_epsilon: float = 0.2,
    tis_cap: float = 2.0,
    tis_mode: str = "clipped",
    token_norm: str = "fixed_budget",
    max_tokens: int = 8192,
    batch_denom: int = 16,
    assistant_mask: Sequence[int | float | bool] | None = None,
) -> dict[str, float]:
    """Pure-Python float64 reference for one candidate's Dr. GRPO + TIS + T=1.0 K3-KL loss.

    Exact formulation:
      - Policy surrogate uses temperature-aligned logprobs ``new_logprobs_temp`` vs
        ``learner_old_logprobs_temp`` and detached behavior weights ``w_t``:
          * ``tis_mode == "clipped"``: ``w_t = min(exp(learner_old_temp - beh), tis_cap)``
          * ``tis_mode == "off"``:     ``w_t = 1.0``
      - Reference KL ALWAYS uses unscaled ``T=1.0`` logprobs (``ref_logprobs_t1`` vs
        ``new_logprobs_t1``):
          * ``k3_t = exp(clamp(ref_t1 - new_t1, -20, 20)) - clamp(ref_t1 - new_t1, -20, 20) - 1``
      - Optional ``assistant_mask`` (``1`` on assistant tokens, ``0`` on environment-injected
        tool output tokens) zeros masked positions BEFORE ``exp()`` so environment tokens
        contribute exact zero PG, TIS, and KL loss/gradients.
      - Token denominator:
          * ``fixed_budget`` (Dr. GRPO): ``token_denom = max_tokens``
          * ``seq_mean`` (standard GRPO): ``token_denom = active_assistant_tokens``
      - Batch denominator is ALWAYS fixed ``batch_denom = B * G`` (never ``n_active``).
    """
    if tis_mode not in TIS_MODES:
        raise ValueError(f"Unsupported tis_mode: {tis_mode!r}")
    if token_norm not in ("fixed_budget", "seq_mean"):
        raise ValueError(f"Unsupported token_norm: {token_norm!r}")
    if batch_denom < 1 or max_tokens < 1:
        raise ValueError("batch_denom and max_tokens must be >= 1")
    if isinstance(tis_cap, bool) or not math.isfinite(float(tis_cap)) or float(tis_cap) <= 0.0:
        raise ValueError(f"tis_cap must be finite and > 0, got {tis_cap!r}")
    if isinstance(kl_coef, bool) or not math.isfinite(float(kl_coef)) or float(kl_coef) < 0.0:
        raise ValueError(f"kl_coef must be finite and >= 0, got {kl_coef!r}")
    if (
        isinstance(clip_epsilon, bool)
        or not math.isfinite(float(clip_epsilon))
        or not (0.0 <= float(clip_epsilon) < 1.0)
    ):
        raise ValueError(f"clip_epsilon must be finite and in [0, 1), got {clip_epsilon!r}")
    if isinstance(advantage, bool) or not math.isfinite(float(advantage)):
        raise ValueError(f"advantage must be finite, got {advantage!r}")
    n_tok = len(new_logprobs_temp)
    if n_tok < 1 or not (
        len(learner_old_logprobs_temp)
        == len(behavior_logprobs)
        == len(new_logprobs_t1)
        == len(ref_logprobs_t1)
        == n_tok
    ):
        raise ValueError("All per-token logprob sequences must be nonempty and equal length")

    mask_vals, n_active = _normalize_assistant_mask_list(assistant_mask, n_tok)

    adv = float(advantage)
    token_denom = float(max_tokens) if token_norm == "fixed_budget" else float(n_active)

    pg_sum = 0.0
    kl_sum = 0.0
    tis_w_sum = 0.0
    tis_clip_sum = 0.0
    for n_t, o_t, b_t, n1, r1, m_val in zip(
        new_logprobs_temp,
        learner_old_logprobs_temp,
        behavior_logprobs,
        new_logprobs_t1,
        ref_logprobs_t1,
        mask_vals,
        strict=True,
    ):
        vals = (float(n_t), float(o_t), float(b_t), float(n1), float(r1))
        if any(not math.isfinite(v) for v in vals):
            raise ValueError("Non-finite logprob encountered")
        if m_val == 0.0:
            continue
        n_tf, o_tf, b_tf, n1f, r1f = vals
        try:
            ratio = math.exp(n_tf - o_tf)
            if tis_mode == "clipped":
                rho = math.exp(o_tf - b_tf)
                if not math.isfinite(rho):
                    raise OverflowError("non-finite rho")
                w = min(rho, tis_cap)
                if rho > tis_cap:
                    tis_clip_sum += 1.0
            else:
                w = 1.0
        except OverflowError as exc:
            raise ValueError(
                "importance ratios overflowed; log probabilities are incompatible"
            ) from exc
        if not math.isfinite(ratio):
            raise ValueError("importance ratios overflowed; log probabilities are incompatible")
        tis_w_sum += w
        unclipped = ratio * adv
        clipped = min(max(ratio, 1.0 - clip_epsilon), 1.0 + clip_epsilon) * adv
        pg_sum += w * min(unclipped, clipped)

        delta_ref = max(-20.0, min(20.0, r1f - n1f))
        kl_sum += math.exp(delta_ref) - delta_ref - 1.0

    pg_loss = -pg_sum / token_denom
    kl_loss = kl_sum / token_denom
    kl_per_token = kl_sum / float(n_active)
    unscaled_total = pg_loss + float(kl_coef) * kl_loss
    scaled_total = unscaled_total / float(batch_denom)
    return {
        "pg_loss": pg_loss,
        "kl_loss": kl_loss,
        "kl_ref_k3": kl_per_token,
        "total_loss": unscaled_total,
        "scaled_loss": scaled_total,
        "tis_weight_mean": tis_w_sum / float(n_active),
        "tis_clipped_fraction": tis_clip_sum / float(n_active),
        "token_count": float(n_active),
        "token_denom": token_denom,
        "batch_denom": float(batch_denom),
    }


def dr_grpo_sequence_loss(
    *,
    new_logprobs_temp: Any,
    learner_old_logprobs_temp: Any,
    behavior_logprobs: Any,
    new_logprobs_t1: Any,
    ref_logprobs_t1: Any,
    advantage: float,
    kl_coef: float,
    clip_epsilon: float = 0.2,
    tis_cap: float = 2.0,
    tis_mode: str = "clipped",
    token_norm: str = "fixed_budget",
    max_tokens: int = 8192,
    batch_denom: int = 16,
    assistant_mask: Any | None = None,
) -> tuple[Any, dict[str, float]]:
    """Differentiable PyTorch single-sequence Dr. GRPO + TIS + T=1.0 K3-KL objective.

    Gradients flow ONLY through ``new_logprobs_temp`` (for PG) and ``new_logprobs_t1``
    (for ``T=1.0`` reference KL) at positions where ``assistant_mask == 1``.
    Returns ``(scaled_loss_tensor, metrics_dict)`` where ``scaled_loss_tensor`` is
    already divided by the fixed ``batch_denom = B * G``.
    """
    import torch

    if tis_mode not in TIS_MODES:
        raise ValueError(f"Unsupported tis_mode: {tis_mode!r}")
    if token_norm not in ("fixed_budget", "seq_mean"):
        raise ValueError(f"Unsupported token_norm: {token_norm!r}")
    if batch_denom < 1 or max_tokens < 1:
        raise ValueError("batch_denom and max_tokens must be >= 1")
    if isinstance(tis_cap, bool) or not math.isfinite(float(tis_cap)) or float(tis_cap) <= 0.0:
        raise ValueError(f"tis_cap must be finite and > 0, got {tis_cap!r}")
    if isinstance(kl_coef, bool) or not math.isfinite(float(kl_coef)) or float(kl_coef) < 0.0:
        raise ValueError(f"kl_coef must be finite and >= 0, got {kl_coef!r}")
    if (
        isinstance(clip_epsilon, bool)
        or not math.isfinite(float(clip_epsilon))
        or not (0.0 <= float(clip_epsilon) < 1.0)
    ):
        raise ValueError(f"clip_epsilon must be finite and in [0, 1), got {clip_epsilon!r}")
    if isinstance(advantage, bool) or not math.isfinite(float(advantage)):
        raise ValueError(f"advantage must be finite, got {advantage!r}")

    cur_temp = new_logprobs_temp.float()
    old_temp = learner_old_logprobs_temp.detach().float().to(device=cur_temp.device)
    beh = (
        behavior_logprobs.detach().float().to(device=cur_temp.device)
        if isinstance(behavior_logprobs, torch.Tensor)
        else torch.tensor(behavior_logprobs, dtype=torch.float32, device=cur_temp.device)
    )
    cur_t1 = new_logprobs_t1.float()
    ref_t1 = ref_logprobs_t1.detach().float().to(device=cur_t1.device)

    n_tok = int(cur_temp.shape[0])
    if cur_temp.ndim != 1 or n_tok < 1:
        raise ValueError("Completion logprobs must be non-empty 1D tensors")
    if not (old_temp.shape == beh.shape == cur_t1.shape == ref_t1.shape == cur_temp.shape):
        raise ValueError("All per-token logprob tensors must share shape [T]")
    for name, tensor in (
        ("new_logprobs_temp", cur_temp),
        ("learner_old_logprobs_temp", old_temp),
        ("behavior_logprobs", beh),
        ("new_logprobs_t1", cur_t1),
        ("ref_logprobs_t1", ref_t1),
    ):
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"{name} contains non-finite values")

    if assistant_mask is None:
        mask = torch.ones_like(cur_temp)
        active = torch.ones(n_tok, dtype=torch.bool, device=cur_temp.device)
        n_active = float(n_tok)
    else:
        if isinstance(assistant_mask, torch.Tensor):
            if assistant_mask.is_complex():
                raise TypeError("assistant_mask must be a real-valued or boolean tensor")
            mask = assistant_mask.detach().to(device=cur_temp.device, dtype=torch.float32)
        else:
            mask_vals, _ = _normalize_assistant_mask_list(assistant_mask, n_tok)
            mask = torch.tensor(mask_vals, dtype=torch.float32, device=cur_temp.device)
        if mask.shape != cur_temp.shape:
            raise ValueError("assistant_mask shape must match logprob shape [T]")
        if not bool(torch.isfinite(mask).all()) or not bool(((mask == 0) | (mask == 1)).all()):
            raise ValueError("assistant_mask must contain only finite zero/one values")
        active = mask.bool()
        n_active = float(mask.sum().item())
        if n_active < 1.0:
            raise ValueError("assistant_mask requires at least one active assistant token")

    zeros = torch.zeros_like(cur_temp)
    token_denom = float(max_tokens) if token_norm == "fixed_budget" else n_active
    log_ratio = torch.where(active, cur_temp - old_temp, zeros)
    ratio = log_ratio.exp()
    if not bool(torch.isfinite(ratio).all()):
        raise ValueError("importance ratios overflowed; log probabilities are incompatible")
    if tis_mode == "clipped":
        log_rho = torch.where(active, old_temp - beh, zeros)
        rho = log_rho.exp()
        if not bool(torch.isfinite(rho).all()):
            raise ValueError("importance ratios overflowed; log probabilities are incompatible")
        tis_w = torch.where(active, rho.clamp(max=float(tis_cap)), zeros).detach()
        tis_w_mean = float((tis_w.sum() / n_active).detach().cpu().item())
        tis_clip_frac = float(
            (((rho > float(tis_cap)) & active).float().sum() / n_active).detach().cpu().item()
        )
    else:
        tis_w = mask.detach()
        tis_w_mean = 1.0
        tis_clip_frac = 0.0

    adv = float(advantage)
    unclipped = ratio * adv
    clipped = ratio.clamp(1.0 - float(clip_epsilon), 1.0 + float(clip_epsilon)) * adv
    pg_tokens = torch.where(active, tis_w * torch.minimum(unclipped, clipped), zeros)
    pg_loss = -pg_tokens.sum() / token_denom

    # Reference KL ALWAYS at T=1.0, strictly masked to assistant tokens
    log_ref_ratio = torch.where(active, (ref_t1 - cur_t1).clamp(-20.0, 20.0), zeros)
    kl_tokens = torch.where(active, log_ref_ratio.exp() - log_ref_ratio - 1.0, zeros)
    kl_loss = kl_tokens.sum() / token_denom
    kl_per_token = kl_tokens.sum() / n_active

    total_loss = pg_loss + float(kl_coef) * kl_loss
    scaled_loss = total_loss / float(batch_denom)
    if not bool(torch.isfinite(scaled_loss)):
        raise ValueError("Dr. GRPO loss is not finite")

    metrics = {
        "pg_loss": float(pg_loss.detach().cpu().item()),
        "kl_loss": float(kl_loss.detach().cpu().item()),
        "kl_ref_k3": float(kl_per_token.detach().cpu().item()),
        "total_loss": float(total_loss.detach().cpu().item()),
        "scaled_loss": float(scaled_loss.detach().cpu().item()),
        "tis_weight_mean": tis_w_mean,
        "tis_clipped_fraction": tis_clip_frac,
        "token_count": n_active,
        "token_denom": token_denom,
        "batch_denom": float(batch_denom),
    }
    return scaled_loss, metrics


# ---------------------------------------------------------------------------
# Fast logits_to_keep completion logprobs & dual reference-policy modes
# ---------------------------------------------------------------------------


def _gather_logprobs_t1_chunk(logits_chunk: Any, target_chunk: Any) -> Any:
    """Compute exact fp32 T=1.0 target logprobs on a sequence slice."""
    import torch

    lf = logits_chunk.float()
    tgt = lf.gather(-1, target_chunk[:, None]).squeeze(-1)
    return tgt - torch.logsumexp(lf, dim=-1)


def _gather_logprobs_temp_chunk(
    logits_chunk: Any, target_chunk: Any, temp: float
) -> tuple[Any, Any]:
    """Compute exact fp32 (T-scaled, T=1.0) target logprobs on a sequence slice."""
    import torch

    lf = logits_chunk.float()
    tgt = lf.gather(-1, target_chunk[:, None]).squeeze(-1)
    lp_t1 = tgt - torch.logsumexp(lf, dim=-1)
    lp_temp = (tgt / temp) - torch.logsumexp(lf / temp, dim=-1)
    return lp_temp, lp_t1


def completion_logprobs_fast(
    model: Any,
    prompt: Mapping[str, Any],
    tokens: Sequence[int],
    *,
    temperature: float = 1.0,
    device_transfer: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    chunk_size: int = 512,
) -> tuple[Any, Any]:
    """Compute exact completion logprobs with ``logits_to_keep`` on ``[P + C - 1]`` inputs.

    Returns ``(lp_temp, lp_t1)`` from ONE forward pass:
      - ``lp_t1`` is ALWAYS unscaled (``T = 1.0``), used for exact ``kl_ref``.
      - ``lp_temp`` equals ``lp_t1`` when ``temperature == 1.0`` and ``(logits / T).log_softmax``
        otherwise, matching vLLM ``processed_logprobs`` for TIS.

    Chunks fp32 log-softmax across the sequence dimension (with activation checkpointing
    when gradients are enabled) to avoid materializing multiple full-sequence ``[C, V]``
    fp32 tensors on long single- or multi-turn rollouts.
    """
    import torch

    if isinstance(temperature, bool):
        raise ValueError(f"temperature must be positive and finite, got {temperature!r}")
    temp = float(temperature)
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"temperature must be positive and finite, got {temperature!r}")

    if device_transfer is None:
        device_transfer = cuda_batch

    n_tok = len(tokens)
    if n_tok < 1:
        raise ValueError("Completion must contain at least 1 token")
    batch = dict(prompt["batch"])
    batch.pop("position_ids", None)
    batch.pop("rope_deltas", None)
    ids = batch["input_ids"]
    if n_tok > 1:
        prefix_comp = torch.tensor([list(tokens[:-1])], dtype=ids.dtype)
        batch["input_ids"] = torch.cat((ids, prefix_comp), dim=1)
        batch["attention_mask"] = torch.cat(
            (batch["attention_mask"], torch.ones_like(prefix_comp)), dim=1
        )
        if "token_type_ids" in batch:
            batch["token_type_ids"] = torch.cat(
                (batch["token_type_ids"], torch.zeros_like(prefix_comp)), dim=1
            )

    has_vision_grid = any(
        batch.get(k) is not None for k in ("pixel_values", "image_grid_thw", "video_grid_thw")
    )
    if "mm_token_type_ids" in batch or has_vision_grid:
        cfg = getattr(model, "config", None)
        img_tok_id = prompt.get("image_token_id")
        if img_tok_id is None and cfg is not None:
            img_tok_id = getattr(cfg, "image_token_id", None)
        vid_tok_id = prompt.get("video_token_id")
        if vid_tok_id is None and cfg is not None:
            vid_tok_id = getattr(cfg, "video_token_id", None)
        if img_tok_id is not None or vid_tok_id is not None:
            batch["mm_token_type_ids"] = build_mm_token_type_ids(
                batch["input_ids"],
                image_token_id=img_tok_id,
                video_token_id=vid_tok_id,
            )
        elif "mm_token_type_ids" in batch and n_tok > 1:
            batch["mm_token_type_ids"] = torch.cat(
                (batch["mm_token_type_ids"], torch.zeros_like(prefix_comp)), dim=1
            )

    outputs = model(**device_transfer(batch), use_cache=False, logits_to_keep=n_tok)
    logits = outputs.logits[0]
    if int(logits.shape[0]) != n_tok:
        raise RuntimeError(f"Expected {n_tok} completion logits, got {logits.shape[0]}")

    target_ids = torch.tensor(list(tokens), dtype=torch.long, device=logits.device)
    if n_tok <= chunk_size:
        if temp == 1.0:
            lp_t1 = _gather_logprobs_t1_chunk(logits, target_ids)
            return lp_t1, lp_t1
        return _gather_logprobs_temp_chunk(logits, target_ids, temp)

    use_ckpt = bool(torch.is_grad_enabled() and getattr(logits, "requires_grad", False))
    if temp == 1.0:
        lp_t1_chunks = []
        for start in range(0, n_tok, chunk_size):
            end = min(start + chunk_size, n_tok)
            c_logits = logits[start:end]
            c_targets = target_ids[start:end]
            if use_ckpt:
                c_lp = torch.utils.checkpoint.checkpoint(
                    _gather_logprobs_t1_chunk,
                    c_logits,
                    c_targets,
                    use_reentrant=False,
                )
            else:
                c_lp = _gather_logprobs_t1_chunk(c_logits, c_targets)
            lp_t1_chunks.append(c_lp)
        lp_t1 = torch.cat(lp_t1_chunks, dim=0)
        return lp_t1, lp_t1

    lp_temp_chunks = []
    lp_t1_chunks = []
    for start in range(0, n_tok, chunk_size):
        end = min(start + chunk_size, n_tok)
        c_logits = logits[start:end]
        c_targets = target_ids[start:end]
        if use_ckpt:
            c_lp_temp, c_lp_t1 = torch.utils.checkpoint.checkpoint(
                _gather_logprobs_temp_chunk,
                c_logits,
                c_targets,
                temp,
                use_reentrant=False,
            )
        else:
            c_lp_temp, c_lp_t1 = _gather_logprobs_temp_chunk(c_logits, c_targets, temp)
        lp_temp_chunks.append(c_lp_temp)
        lp_t1_chunks.append(c_lp_t1)
    return torch.cat(lp_temp_chunks, dim=0), torch.cat(lp_t1_chunks, dim=0)


def compute_reference_logprobs(
    model: Any,
    prompt: Mapping[str, Any],
    tokens: Sequence[int],
    *,
    ref_mode: str,
    r3: Any | None = None,
    r3_snapshot: Any | None = None,
    logprobs_fn: Callable[..., tuple[Any, Any]] | None = None,
) -> Any:
    """Compute reference completion logprobs ALWAYS at ``T = 1.0``.

    - ``ref_mode == "disable_adapter"`` (``r0_base`` init): evaluates frozen base weights
      under ``model.disable_adapter()`` with zero extra adapter VRAM.
    - ``ref_mode == "ref_adapter"`` (``--init-adapter`` warm-start): evaluates frozen
      ``"ref"`` LoRA adapter and restores ``"default"`` in a ``finally`` block.
    """
    if ref_mode not in ("disable_adapter", "ref_adapter"):
        raise ValueError(f"Unsupported ref_mode: {ref_mode!r}")

    fn = logprobs_fn or completion_logprobs_fast
    torch_mod = sys.modules.get("torch")
    if torch_mod is None and logprobs_fn is None:
        import torch as torch_mod
    no_grad_ctx = torch_mod.inference_mode() if torch_mod is not None else contextlib.nullcontext()

    if r3 is not None and r3_snapshot is not None:
        r3.start_replay(r3_snapshot, record_bwd=False)
    try:
        if hasattr(model, "eval"):
            model.eval()
        if hasattr(model, "config") and hasattr(model.config, "use_cache"):
            model.config.use_cache = False

        if ref_mode == "disable_adapter":
            with model.disable_adapter(), no_grad_ctx:
                _lp_temp, lp_t1 = fn(model, prompt, tokens, temperature=1.0)
        else:
            model.set_adapter("ref")
            try:
                with no_grad_ctx:
                    _lp_temp, lp_t1 = fn(model, prompt, tokens, temperature=1.0)
            finally:
                model.set_adapter("default")
        return lp_t1.detach() if hasattr(lp_t1, "detach") else lp_t1
    finally:
        if r3 is not None:
            r3.stop()


# ---------------------------------------------------------------------------
# Adapter save helper & atomic full-state step-boundary checkpoint / resume
# ---------------------------------------------------------------------------


def _normalize_config(value: Any) -> Any:
    if isinstance(value, enum.Enum):
        return _normalize_config(value.value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _normalize_config(item) for key, item in value.items()}
    if isinstance(value, set):
        return sorted(_normalize_config(item) for item in value)
    if isinstance(value, (tuple, list)):
        return [_normalize_config(item) for item in value]
    return _normalize(value)


def extract_lora_targets_from_state_dict_keys(keys: Iterable[str]) -> list[str]:
    """Derive sorted base module paths from PEFT LoRA adapter state-dict tensor keys."""
    if isinstance(keys, (str, bytes)):
        raise CheckpointError("PEFT state dict keys must be a collection of tensor names")
    targets: set[str] = set()
    for key in keys:
        if not isinstance(key, str) or ".lora_" not in key:
            raise CheckpointError(f"Unexpected non-LoRA tensor key in PEFT state dict: {key!r}")
        module_path = key.rsplit(".lora_", 1)[0]
        if module_path.startswith("base_model.model."):
            module_path = module_path.removeprefix("base_model.model.")
        if not module_path:
            raise CheckpointError(f"Empty module path derived from LoRA tensor key: {key!r}")
        targets.add(module_path)
    if not targets:
        raise CheckpointError("PEFT adapter state dict contains no LoRA target modules")
    return sorted(targets)


def extract_attached_lora_targets(model: Any, *, adapter_name: str = "default") -> list[str]:
    """Return sorted base module paths actually wrapped by a named PEFT adapter."""
    import peft

    state_dict = peft.get_peft_model_state_dict(model, adapter_name=adapter_name)
    if not state_dict:
        raise CheckpointError(f"PEFT adapter {adapter_name!r} has an empty state dict")
    return extract_lora_targets_from_state_dict_keys(list(state_dict.keys()))


def _disambiguate_saved_target_modules(cfg: dict[str, Any], state_dict_keys: Iterable[str]) -> None:
    """Replace bare 'gate_proj' with 'o_proj.gate_proj' when all attached gates are attention gates."""
    raw_targets = cfg.get("target_modules")
    if not isinstance(raw_targets, list) or "gate_proj" not in raw_targets:
        return
    gate_targets = [
        t
        for t in extract_lora_targets_from_state_dict_keys(state_dict_keys)
        if t == "gate_proj" or t.endswith(".gate_proj")
    ]
    if gate_targets and all(t.endswith(".self_attn.o_proj.gate_proj") for t in gate_targets):
        cfg["target_modules"] = sorted(
            {"o_proj.gate_proj" if t == "gate_proj" else str(t) for t in raw_targets}
        )


def save_named_hf_adapter(model: Any, dest_dir: Path, *, adapter_name: str = "default") -> Path:
    """Save one named PEFT adapter cleanly into ``dest_dir/adapter_model.safetensors``."""
    import peft
    from safetensors.torch import save_file

    dest = Path(dest_dir)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    if not hasattr(model, "peft_config") or adapter_name not in model.peft_config:
        raise CheckpointError(f"Model does not contain PEFT adapter {adapter_name!r}")
    state_dict = {
        name: tensor.detach().cpu().contiguous().clone()
        for name, tensor in peft.get_peft_model_state_dict(model, adapter_name=adapter_name).items()
    }
    if not state_dict:
        raise CheckpointError(f"PEFT adapter {adapter_name!r} has an empty state dict")
    cfg = _normalize_config(model.peft_config[adapter_name].to_dict())
    _disambiguate_saved_target_modules(cfg, list(state_dict.keys()))
    cfg["inference_mode"] = True
    save_file(state_dict, str(dest / "adapter_model.safetensors"))
    (dest / "adapter_config.json").write_bytes(_json_bytes(cfg))
    return dest


def prune_staging_adapters(
    staging_dir: Path,
    *,
    keep_last: int,
    protected: set[Path] | None = None,
) -> list[Path]:
    """Prune superseded versioned staging adapter directories under ``staging_dir``.

    Matches versioned hot-reload adapter subdirectories created by RL trainers
    (``hf_vNNNNNN`` and ``vllm_vNNNNNN``), keeping the newest ``keep_last``
    versions of each prefix plus any explicitly ``protected`` paths.

    When ``keep_last <= 0``, pruning is disabled and ``[]`` is returned.
    Removal errors (``OSError``) are logged as warnings and skipped so transient
    filesystem or NFS hiccups never crash a live RL training step.
    """
    if isinstance(keep_last, bool):
        raise TypeError(f"keep_last must be an integer, got bool ({keep_last!r})")
    if keep_last <= 0:
        return []

    staging_root = Path(staging_dir)
    if not staging_root.is_dir():
        return []

    protected_paths: set[Path] = set()
    if protected:
        for item in protected:
            p = Path(item)
            protected_paths.add(p)
            with contextlib.suppress(OSError):
                protected_paths.add(p.resolve())

    try:
        entries = list(staging_root.iterdir())
    except OSError as exc:
        _LOGGER.warning("Failed to list staging adapter directory %s: %s", staging_root, exc)
        return []

    grouped: dict[str, list[tuple[int, str, Path]]] = {}
    for entry in entries:
        match = _STAGING_ADAPTER_DIR_RE.fullmatch(entry.name)
        if match is None:
            continue
        try:
            if entry.is_symlink() or not entry.is_dir():
                continue
        except OSError as exc:
            _LOGGER.warning("Failed to inspect staging entry %s: %s", entry, exc)
            continue
        prefix = match.group(1)
        version = int(match.group(2))
        grouped.setdefault(prefix, []).append((version, entry.name, entry))

    prune_candidates: list[tuple[int, str, str, Path]] = []
    for prefix, items in grouped.items():
        items.sort(key=lambda rec: (rec[0], rec[1]))
        if len(items) <= keep_last:
            continue
        for version, name, path in items[:-keep_last]:
            prune_candidates.append((version, prefix, name, path))

    prune_candidates.sort(key=lambda rec: (rec[0], rec[1], rec[2]))

    removed: list[Path] = []
    for _version, _prefix, _name, candidate in prune_candidates:
        candidate_keys = {candidate}
        with contextlib.suppress(OSError):
            candidate_keys.add(candidate.resolve())
        if candidate_keys & protected_paths:
            continue
        try:
            shutil.rmtree(candidate, ignore_errors=False)
        except OSError as exc:
            _LOGGER.warning("Failed to prune staging adapter directory %s: %s", candidate, exc)
            continue
        removed.append(candidate)

    return removed


def _json_bytes(value: Any) -> bytes:
    try:
        return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    except (ValueError, TypeError) as exc:
        raise CheckpointError(f"Checkpoint metadata must be finite JSON: {exc}") from exc


def _json_object(content: bytes, label: str) -> dict[str, Any]:
    try:
        value = json.loads(content.decode("utf-8"))
    except (ValueError, UnicodeError) as exc:
        raise CheckpointError(f"Invalid checkpoint JSON ({label}): {exc}") from exc
    if not isinstance(value, dict):
        raise CheckpointError(f"Expected JSON object in {label}")
    _json_bytes(value)
    return value


def _tuple_tree(value: Any) -> Any:
    return tuple(_tuple_tree(item) for item in value) if isinstance(value, list) else value


def _capture_rng_default() -> tuple[dict[str, Any], dict[str, Any]]:
    numpy_mod = sys.modules.get("numpy")
    numpy_state = None
    if numpy_mod is not None:
        algo, keys, pos, has_gauss, cached_gauss = numpy_mod.random.get_state()
        numpy_state = {
            "version": numpy_mod.__version__,
            "algorithm": algo,
            "keys": keys.tolist(),
            "position": int(pos),
            "has_gauss": int(has_gauss),
            "cached_gauss": float(cached_gauss),
        }
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        import torch as torch_mod
    rng_tensors = {
        "cpu": torch_mod.get_rng_state(),
        "cuda": torch_mod.cuda.get_rng_state_all() if torch_mod.cuda.is_initialized() else [],
    }
    return {"python": _normalize(random.getstate()), "numpy": numpy_state}, rng_tensors


def _validate_rng_default(
    rng_meta: Mapping[str, Any], rng_tensors: Mapping[str, Any]
) -> tuple[Any, Any, Any]:
    import torch

    try:
        py_state = _tuple_tree(rng_meta["python"])
        random.Random().setstate(py_state)
        if (
            not isinstance(rng_tensors, Mapping)
            or set(rng_tensors) != {"cpu", "cuda"}
            or not isinstance(rng_tensors["cuda"], list)
        ):
            raise ValueError("Invalid Torch RNG keys")
        torch.Generator(device="cpu").set_state(rng_tensors["cpu"])
        cuda_count = torch.cuda.device_count() if torch.cuda.is_initialized() else 0
        if len(rng_tensors["cuda"]) != cuda_count:
            raise ValueError("CUDA RNG device count mismatch")
        for idx, state_tensor in enumerate(rng_tensors["cuda"]):
            torch.Generator(device=f"cuda:{idx}").set_state(state_tensor)
        saved_np = rng_meta.get("numpy")
        np_mod = None
        np_state = None
        if saved_np is not None:
            import numpy as np_mod

            if np_mod.__version__ != saved_np["version"]:
                raise ValueError("NumPy version differs from checkpoint")
            np_state = (
                saved_np["algorithm"],
                np_mod.asarray(saved_np["keys"], dtype="uint32"),
                int(saved_np["position"]),
                int(saved_np["has_gauss"]),
                float(saved_np["cached_gauss"]),
            )
            np_mod.random.RandomState().set_state(np_state)
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise CheckpointError(f"Invalid or incompatible checkpoint RNG state: {exc}") from exc
    return py_state, np_mod, np_state


def _apply_rng_default(validated: tuple[Any, Any, Any], rng_tensors: Mapping[str, Any]) -> None:
    import torch

    py_state, np_mod, np_state = validated
    random.setstate(py_state)
    torch.set_rng_state(rng_tensors["cpu"])
    if rng_tensors["cuda"]:
        torch.cuda.set_rng_state_all(rng_tensors["cuda"])
    if np_mod is not None and np_state is not None:
        np_mod.random.set_state(np_state)


def _restore_rng_default(rng_meta: Mapping[str, Any], rng_tensors: Mapping[str, Any]) -> None:
    validated = _validate_rng_default(rng_meta, rng_tensors)
    _apply_rng_default(validated, rng_tensors)


def _validate_grpo_checkpoint_state(state: Mapping[str, Any]) -> None:
    for key in ("global_step", "policy_version", "optimizer_steps", "curriculum_cursor", "epoch"):
        val = state.get(key)
        if type(val) is not int or val < 0:
            raise CheckpointError(f"checkpoint_state.json requires non-negative integer {key!r}")
    if state.get("ref_mode") not in ("disable_adapter", "ref_adapter"):
        raise CheckpointError(f"Unsupported checkpoint ref_mode: {state.get('ref_mode')!r}")
    order = state.get("curriculum_order")
    if order is not None:
        if not isinstance(order, list) or not order:
            raise CheckpointError("curriculum_order must be a non-empty list when present")
        if state["curriculum_cursor"] > len(order):
            raise CheckpointError("curriculum_cursor exceeds curriculum_order length")


def _read_grpo_checkpoint_snapshot(path: str | Path) -> tuple[dict[str, Any], dict[str, bytes]]:
    root = Path(path)
    if root.is_symlink() or not root.is_dir():
        raise CheckpointError("Checkpoint must be a real directory, not a symlink")
    try:
        manifest = _json_object((root / "manifest.json").read_bytes(), "manifest.json")
        if (
            manifest.get("schema_version") != CHECKPOINT_SCHEMA_VERSION
            or manifest.get("kind") != CHECKPOINT_KIND
        ):
            raise CheckpointError("Unsupported online-GRPO checkpoint schema")
        entries = manifest.get("files")
        if not isinstance(entries, dict):
            raise CheckpointError("Checkpoint manifest missing files mapping")
        has_ref = bool(manifest.get("has_ref_adapter", False))
        expected_files = set(_CORE_CHECKPOINT_FILES) | (
            set(_REF_ADAPTER_FILES) if has_ref else set()
        )
        if set(entries) != expected_files:
            raise CheckpointError("Checkpoint manifest file list does not match expected contract")

        expected_dirs = {"adapter", "adapter_vllm"} | ({"ref_adapter"} if has_ref else set())
        allowed_entries = expected_files | expected_dirs | {"manifest.json"}
        for entry in root.rglob("*"):
            rel = entry.relative_to(root).as_posix()
            if entry.is_symlink() or rel not in allowed_entries:
                raise CheckpointError(f"Checkpoint contains unexpected or symlink entry: {rel}")
            if rel in expected_dirs:
                if not entry.is_dir():
                    raise CheckpointError(f"Expected directory at checkpoint entry: {rel}")
            elif not entry.is_file():
                raise CheckpointError(f"Expected regular file at checkpoint entry: {rel}")

        contents: dict[str, bytes] = {}
        for rel in sorted(expected_files):
            rec = entries[rel]
            if not isinstance(rec, dict) or set(rec) != {"sha256", "bytes"}:
                raise CheckpointError(f"Malformed manifest record for {rel}")
            data = (root / rel).read_bytes()
            if len(data) != rec["bytes"] or hashlib.sha256(data).hexdigest() != rec["sha256"]:
                raise CheckpointError(f"Checkpoint integrity check failed for {rel}")
            contents[rel] = data
    except OSError as exc:
        raise CheckpointError(f"Cannot read complete checkpoint from {root}: {exc}") from exc
    return manifest, contents


def inspect_vllm_grpo_checkpoint(
    path: str | Path,
    *,
    expected_identity: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify every SHA-256 checksum & return metadata without deserializing any tensors."""
    manifest, contents = _read_grpo_checkpoint_snapshot(path)
    state = _json_object(contents["checkpoint_state.json"], "checkpoint_state.json")
    identity = _json_object(contents["identity.json"], "identity.json")
    _validate_grpo_checkpoint_state(state)
    if not identity:
        raise CheckpointError("Checkpoint identity.json cannot be empty")
    if expected_identity is not None and _json_bytes(identity) != _json_bytes(
        dict(expected_identity)
    ):
        raise CheckpointError(
            "Checkpoint identity does not match requested training objective/ablation config"
        )
    return {"manifest": manifest, "state": state, "identity": identity}


def _publish_tree_atomic(source: Path, destination: Path) -> None:
    """Atomically publish a staged checkpoint directory (never overwriting an existing one)."""
    try:
        rename_exclusive(source, destination)
        return
    except OSError as exc:
        if exc.errno not in {errno.ENOTSUP, errno.EINVAL}:
            raise
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Checkpoint destination already exists: {destination}")
    os.rename(source, destination)


def save_vllm_grpo_checkpoint(
    path: str | Path,
    *,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    state: Mapping[str, Any],
    identity: Mapping[str, Any],
    family: ModelFamilyAdapter | str | None = None,
    adapter_saver: Callable[[Any, Path, str], None] | None = None,
    vllm_remapper: Callable[[Path, Path], dict[str, Any]] | None = None,
    tensor_saver: Callable[[Any, Path], None] | None = None,
    rng_capture: Callable[[], tuple[dict[str, Any], Any]] | None = None,
    allow_vision_lora: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Atomically save a full step-boundary checkpoint (HF + vLLM adapters, opt, sched, RNG, cursor)."""
    destination = Path(path).absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Checkpoint destination already exists: {destination}")

    state_dict = dict(state)
    identity_dict = dict(identity)
    _validate_grpo_checkpoint_state(state_dict)
    if not identity_dict:
        raise CheckpointError("Checkpoint identity must be a non-empty mapping")

    # Enforce zero pending gradients at step boundary
    for group in getattr(optimizer, "param_groups", []):
        for param in group.get("params", []):
            if getattr(param, "grad", None) is not None:
                raise CheckpointError("Clear gradients before saving a step-boundary checkpoint")

    state_bytes = _json_bytes(state_dict)
    identity_bytes = _json_bytes(identity_dict)

    if rng_capture is not None:
        rng_json, rng_tensors = rng_capture()
    else:
        rng_json, rng_tensors = _capture_rng_default()
    rng_json_bytes = _json_bytes(rng_json)

    def _default_save_tensor(obj: Any, dst: Path) -> None:
        import torch

        torch.save(obj, dst)

    save_tensor = tensor_saver or _default_save_tensor

    def _default_save_adapter(mdl: Any, dst: Path, name: str) -> None:
        save_named_hf_adapter(mdl, dst, adapter_name=name)

    save_adapter = adapter_saver or _default_save_adapter

    def _default_remap(hf_dir: Path, vllm_dir: Path) -> dict[str, Any]:
        fam_spec = (
            family
            if family not in (None, "auto")
            else identity_dict.get("model_family", "inkling2_loop")
        )
        fam = resolve_model_family(fam_spec, default_fallback="inkling2_loop")
        eff_allow_vision = bool(allow_vision_lora or identity_dict.get("allow_vision_lora", False))
        info = export_vllm_adapter(
            hf_dir, vllm_dir, fam, overwrite=True, allow_vision_lora=eff_allow_vision
        )
        verify_vllm_adapter_export(
            vllm_dir, fam, expected_hf_dir=hf_dir, allow_vision_lora=eff_allow_vision
        )
        return info

    remap_fn = vllm_remapper or _default_remap

    has_ref = state_dict["ref_mode"] == "ref_adapter"
    expected_files = set(_CORE_CHECKPOINT_FILES) | (set(_REF_ADAPTER_FILES) if has_ref else set())

    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{destination.name}.tmp-", dir=destination.parent))
    try:
        save_adapter(model, tmp / "adapter", "default")
        remap_fn(tmp / "adapter", tmp / "adapter_vllm")
        if has_ref:
            save_adapter(model, tmp / "ref_adapter", "ref")

        save_tensor(optimizer.state_dict(), tmp / "optimizer.pt")
        save_tensor(scheduler.state_dict(), tmp / "scheduler.pt")
        save_tensor(rng_tensors, tmp / "rng.pt")
        (tmp / "rng.json").write_bytes(rng_json_bytes)
        (tmp / "checkpoint_state.json").write_bytes(state_bytes)
        (tmp / "identity.json").write_bytes(identity_bytes)

        records: dict[str, dict[str, Any]] = {}
        for rel in sorted(expected_files):
            member = tmp / rel
            if not member.is_file():
                raise CheckpointError(f"Staged checkpoint missing required file: {rel}")
            member.chmod(0o600)
            data = member.read_bytes()
            records[rel] = {
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
            _fsync(member)

        manifest = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "kind": CHECKPOINT_KIND,
            "has_ref_adapter": has_ref,
            "files": records,
        }
        manifest_bytes = _json_bytes(manifest)
        manifest_path = tmp / "manifest.json"
        manifest_path.write_bytes(manifest_bytes)
        manifest_path.chmod(0o600)
        _fsync(manifest_path)
        _fsync(tmp)
        _publish_tree_atomic(tmp, destination)
        _fsync(destination.parent)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)

    return destination, {
        "path": str(destination),
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "global_step": state_dict["global_step"],
        "policy_version": state_dict["policy_version"],
        "has_ref_adapter": has_ref,
    }


def load_vllm_grpo_checkpoint(
    path: str | Path,
    *,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    expected_identity: Mapping[str, Any],
    family: ModelFamilyAdapter | str | None = None,
    adapter_loader: Callable[[Any, bytes, str], None] | None = None,
    tensor_loader: Callable[[bytes], Any] | None = None,
    rng_restore: Callable[[Mapping[str, Any], Any], None] | None = None,
    verify_vllm_remap: bool = True,
    allow_vision_lora: bool = False,
) -> dict[str, Any]:
    """Verify and atomically restore adapter, optimizer, LR scheduler, RNG, and cursor."""
    root = Path(path)
    manifest, contents = _read_grpo_checkpoint_snapshot(root)
    state = _json_object(contents["checkpoint_state.json"], "checkpoint_state.json")
    identity = _json_object(contents["identity.json"], "identity.json")
    rng_meta = _json_object(contents["rng.json"], "rng.json")
    _validate_grpo_checkpoint_state(state)
    if _json_bytes(identity) != _json_bytes(dict(expected_identity)):
        raise CheckpointError(
            "Checkpoint identity does not match requested training objective/ablation config"
        )

    if verify_vllm_remap:
        fam = None if family in (None, "auto") else resolve_model_family(family)
        eff_allow_vision = bool(allow_vision_lora or identity.get("allow_vision_lora", False))
        verify_vllm_adapter_export(
            root / "adapter_vllm",
            fam,
            expected_hf_dir=root / "adapter",
            allow_vision_lora=eff_allow_vision,
        )

    def _default_load_tensor(raw: bytes) -> Any:
        import torch

        return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)

    load_tensor = tensor_loader or _default_load_tensor
    try:
        opt_state = load_tensor(contents["optimizer.pt"])
        sched_state = load_tensor(contents["scheduler.pt"])
        rng_tensors = load_tensor(contents["rng.pt"])
    except Exception as exc:  # noqa: BLE001
        raise CheckpointError(f"Cannot safely deserialize checkpoint state: {exc}") from exc

    def _prepare_peft_adapter(mdl: Any, raw_safetensors: bytes, name: str) -> dict[str, Any]:
        import peft
        from safetensors.torch import load as st_load

        loaded = st_load(raw_safetensors)
        current = peft.get_peft_model_state_dict(mdl, adapter_name=name)
        if set(loaded) != set(current) or any(
            v.shape != current[k].shape or v.dtype != current[k].dtype for k, v in loaded.items()
        ):
            raise CheckpointError(
                f"Adapter {name!r} tensor keys, shapes, or dtypes differ from model"
            )
        return loaded

    def _snapshot_live_model(mdl: Any, *, has_ref: bool) -> tuple[str, Any]:
        if adapter_loader is None:
            import peft

            snap: dict[str, dict[str, Any]] = {
                "default": {
                    k: v.detach().clone()
                    for k, v in peft.get_peft_model_state_dict(mdl, adapter_name="default").items()
                }
            }
            if has_ref:
                snap["ref"] = {
                    k: v.detach().clone()
                    for k, v in peft.get_peft_model_state_dict(mdl, adapter_name="ref").items()
                }
            return ("peft", snap)

        if hasattr(mdl, "peft_config") and isinstance(getattr(mdl, "peft_config", None), Mapping):
            import peft

            snap = {}
            for name in ("default", "ref") if has_ref else ("default",):
                if name in mdl.peft_config:
                    snap[name] = {
                        k: v.detach().clone()
                        for k, v in peft.get_peft_model_state_dict(mdl, adapter_name=name).items()
                    }
            return ("peft", snap)
        if hasattr(mdl, "state_dict") and hasattr(mdl, "load_state_dict"):
            return (
                "state_dict",
                {
                    k: v.detach().clone() if hasattr(v, "detach") else copy.deepcopy(v)
                    for k, v in mdl.state_dict().items()
                },
            )
        if hasattr(mdl, "data") and hasattr(mdl, "copy_"):
            return ("tensor", mdl.detach().clone())
        if isinstance(mdl, dict):
            return ("dict", copy.deepcopy(mdl))
        if hasattr(mdl, "adapters") and isinstance(getattr(mdl, "adapters", None), dict):
            return ("adapters", copy.deepcopy(mdl.adapters))
        return ("none", None)

    def _restore_live_model(mdl: Any, snapshot: tuple[str, Any]) -> None:
        kind, payload = snapshot
        if kind == "peft":
            import peft

            for name, state_dict in payload.items():
                peft.set_peft_model_state_dict(mdl, state_dict, adapter_name=name)
        elif kind == "state_dict":
            mdl.load_state_dict(payload)
        elif kind == "tensor":
            import torch

            with torch.no_grad():
                mdl.copy_(payload)
        elif kind == "dict":
            mdl.clear()
            mdl.update(payload)
        elif kind == "adapters":
            mdl.adapters.clear()
            mdl.adapters.update(payload)

    has_ref = bool(manifest.get("has_ref_adapter"))

    # Validate optimizer, scheduler, adapters, and RNG state before mutating live model/optimizer/scheduler
    if not isinstance(sched_state, Mapping) or not sched_state:
        raise CheckpointError("LR scheduler state must be a non-empty mapping")
    prev_sched_state = copy.deepcopy(scheduler.state_dict())
    if isinstance(prev_sched_state, Mapping) and "last_epoch" in prev_sched_state:
        if "last_epoch" not in sched_state or type(sched_state["last_epoch"]) is not int:
            raise CheckpointError("LR scheduler state missing integer 'last_epoch'")
        if "lr_lambdas" in prev_sched_state and "lr_lambdas" not in sched_state:
            raise CheckpointError("LambdaLR scheduler state missing 'lr_lambdas'")
    try:
        opt_probe = copy.deepcopy(optimizer)
        opt_probe.load_state_dict(copy.deepcopy(opt_state))
        del opt_probe
    except Exception as exc:  # noqa: BLE001
        raise CheckpointError(
            f"Optimizer state incompatible with current optimizer: {exc}"
        ) from exc

    prev_opt_state = copy.deepcopy(optimizer.state_dict())
    prev_lrs = [group.get("lr") for group in getattr(optimizer, "param_groups", [])]
    try:
        scheduler.load_state_dict(copy.deepcopy(sched_state))
    except Exception as exc:  # noqa: BLE001
        scheduler.load_state_dict(copy.deepcopy(prev_sched_state))
        for group, old_lr in zip(getattr(optimizer, "param_groups", []), prev_lrs, strict=True):
            if old_lr is not None:
                group["lr"] = old_lr
        raise CheckpointError(
            f"LR scheduler state incompatible with current scheduler: {exc}"
        ) from exc
    scheduler.load_state_dict(copy.deepcopy(prev_sched_state))
    for group, old_lr in zip(getattr(optimizer, "param_groups", []), prev_lrs, strict=True):
        if old_lr is not None:
            group["lr"] = old_lr

    prepared_default: dict[str, Any] | None = None
    prepared_ref: dict[str, Any] | None = None
    if adapter_loader is None:
        prepared_default = _prepare_peft_adapter(
            model, contents["adapter/adapter_model.safetensors"], "default"
        )
        if has_ref:
            prepared_ref = _prepare_peft_adapter(
                model, contents["ref_adapter/adapter_model.safetensors"], "ref"
            )

    validated_rng = _validate_rng_default(rng_meta, rng_tensors) if rng_restore is None else None
    prev_model_snapshot = _snapshot_live_model(model, has_ref=has_ref)

    try:
        if adapter_loader is None:
            import peft

            assert prepared_default is not None
            peft.set_peft_model_state_dict(model, prepared_default, adapter_name="default")
            if has_ref:
                assert prepared_ref is not None
                peft.set_peft_model_state_dict(model, prepared_ref, adapter_name="ref")
        else:
            adapter_loader(model, contents["adapter/adapter_model.safetensors"], "default")
            if has_ref:
                adapter_loader(model, contents["ref_adapter/adapter_model.safetensors"], "ref")

        optimizer.load_state_dict(copy.deepcopy(opt_state))
        scheduler.load_state_dict(copy.deepcopy(sched_state))

        if rng_restore is not None:
            rng_restore(rng_meta, rng_tensors)
        else:
            assert validated_rng is not None
            _apply_rng_default(validated_rng, rng_tensors)

        if hasattr(optimizer, "zero_grad"):
            optimizer.zero_grad(set_to_none=True)
    except Exception:
        _restore_live_model(model, prev_model_snapshot)
        optimizer.load_state_dict(copy.deepcopy(prev_opt_state))
        scheduler.load_state_dict(copy.deepcopy(prev_sched_state))
        for group, old_lr in zip(getattr(optimizer, "param_groups", []), prev_lrs, strict=True):
            if old_lr is not None:
                group["lr"] = old_lr
        raise

    return {
        "state": state,
        "identity": identity,
        "manifest": manifest,
        "vllm_adapter_dir": str(root / "adapter_vllm"),
    }


# ---------------------------------------------------------------------------
# Pluggable domain-agnostic reward evaluation (nlop.rewards)
# ---------------------------------------------------------------------------


def _bind_evaluator_identity(identity_box: dict[str, Any], actual_identity: Any) -> str:
    if not is_sha256_hex(actual_identity):
        raise RewardSourceError(
            f"Reward response evaluator_identity must be a 64-hex SHA-256 digest, got {actual_identity!r}"
        )
    pinned = identity_box.get("evaluator_identity")
    if pinned is not None:
        if pinned != actual_identity:
            raise RewardSourceError(
                f"Evaluator identity drifted across reward responses: expected {pinned}, got {actual_identity}"
            )
    else:
        identity_box["evaluator_identity"] = actual_identity
    return actual_identity


def score_task_candidates(
    reward_backend: RewardBackend,
    *,
    task_id: str,
    step: int,
    policy_version: int,
    candidates: Sequence[Mapping[str, Any]],
    identity_box: dict[str, Any],
    family: ModelFamilyAdapter | str | None = None,
    enable_thinking: bool | None = None,
    prefilled_open: bool | None = None,
    prompt_text: str | None = None,
    task_metadata: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Score one task's candidates canonically while NEVER routing truncated prose.

    - Any candidate with ``truncated=True`` (``finish_reason == "length"`` or
      ``truncated_in_thinking``) receives ``status="truncated"``, ``passed=False``,
      ``reward=0.0``, ``attribution="model"`` immediately without calling the evaluator.
    - All non-truncated candidates are scored in one canonical batch via
      ``reward_backend.score_batch(...)`` with full positive/negative controls.
    - Any ``RewardMeasurementFault`` / ``RewardSourceError`` propagates upward
      (NEVER turned into zero reward!).
    """
    classified = [
        classify_rollout_candidate(
            c, family=family, enable_thinking=enable_thinking, prefilled_open=prefilled_open
        )
        for c in candidates
    ]
    results: list[dict[str, Any] | None] = [None] * len(classified)
    to_score: list[tuple[int, dict[str, Any]]] = []

    for idx, cand in enumerate(classified):
        if cand["truncated"]:
            results[idx] = {
                "candidate_id": cand["candidate_id"],
                "status": "truncated",
                "passed": False,
                "attribution": "model",
                "reward": 0.0,
                "error": "Generation truncated before completing response",
                "metrics": {},
            }
        else:
            to_score.append((idx, cand))

    if to_score:
        reward_cands: list[RewardCandidate] = []
        for _, c in to_score:
            base_meta = (
                c.get("metadata") if isinstance(c.get("metadata"), Mapping) else task_metadata
            )
            meta_dict: dict[str, Any] = dict(base_meta) if isinstance(base_meta, Mapping) else {}
            if "turns" in c and c["turns"] is not None:
                meta_dict.setdefault("turns", c["turns"])
                meta_dict.setdefault("num_turns", c.get("num_turns"))
                meta_dict.setdefault("tool_calls_executed", c.get("tool_calls_executed"))
                if c.get("stop_reason") is not None:
                    meta_dict.setdefault("stop_reason", c["stop_reason"])
            reward_cands.append(
                RewardCandidate(
                    candidate_id=str(c["candidate_id"]),
                    completion=str(
                        c.get("final_text") or c.get("completion") or c.get("code") or ""
                    ),
                    task_id=str(task_id),
                    prompt=c.get("prompt") if isinstance(c.get("prompt"), str) else prompt_text,
                    metadata=meta_dict or None,
                )
            )
        batch_res: RewardBatchResult = reward_backend.score_batch(
            reward_cands,
            task_id=str(task_id),
            step=int(step),
            policy_version=int(policy_version),
        )
        _bind_evaluator_identity(identity_box, getattr(batch_res, "evaluator_identity", None))
        if getattr(batch_res, "controls_passed", False) is not True:
            raise RewardMeasurementFault("control", "Reward response controls_passed is not True")

        scored_rows = list(batch_res.results)
        if len(scored_rows) != len(to_score):
            raise RewardMeasurementFault(
                "evaluator",
                "Scored candidate count mismatch",
                details={"expected": len(to_score), "observed": len(scored_rows)},
            )
        for (orig_idx, orig_cand), item in zip(to_score, scored_rows, strict=True):
            if item.candidate_id != orig_cand["candidate_id"]:
                raise RewardMeasurementFault(
                    "evaluator",
                    "candidate_id order mismatch in reward response",
                    details={"expected": orig_cand["candidate_id"], "observed": item.candidate_id},
                )
            if item.attribution != "model":
                raise RewardMeasurementFault(
                    str(item.attribution),
                    f"Non-model attribution {item.attribution!r}",
                    details={"candidate_id": orig_cand["candidate_id"], "status": item.status},
                )
            if (
                isinstance(item.reward, bool)
                or not isinstance(item.reward, (int, float))
                or not math.isfinite(item.reward)
            ):
                raise RewardMeasurementFault(
                    "evaluator",
                    f"Non-finite reward for candidate {orig_cand['candidate_id']!r}",
                    details={"candidate_id": orig_cand["candidate_id"]},
                )
            results[orig_idx] = {
                "candidate_id": orig_cand["candidate_id"],
                "status": str(item.status),
                "passed": bool(item.passed),
                "attribution": "model",
                "reward": float(item.reward),
                "error": item.error,
                "metrics": dict(item.metrics),
            }

    return [r for r in results if r is not None]


# ---------------------------------------------------------------------------
# Rollout request builder & HTTP helper for rollout vLLM worker
# ---------------------------------------------------------------------------


def build_vllm_rollout_request(
    *,
    global_step: int,
    policy_version: int,
    active_vllm_dir: str | Path | None,
    step_prompts: Sequence[Mapping[str, Any]],
    reasoning_effort: str,
    group_size: int,
    seed: int,
    r3_mode: str,
    step_ipc_dir: Path,
    temperature: float,
    top_p: float,
    top_k: int,
    max_tokens: int,
    family: ModelFamilyAdapter | str | None = None,
    enable_thinking: bool | None = None,
) -> dict[str, Any]:
    """Construct a rollout vLLM request routed through ``ModelFamilyAdapter``."""
    adapter = (
        resolve_model_family(family)
        if family is not None
        else resolve_model_family("inkling2_loop")
    )
    return {
        "step": int(global_step),
        "policy_version": int(policy_version),
        "model_family": adapter.name,
        "vllm_adapter_dir": str(active_vllm_dir) if active_vllm_dir is not None else None,
        "adapter_name": f"policy-v{int(policy_version):06d}",
        "reasoning_effort": str(reasoning_effort),
        "enable_thinking": enable_thinking,
        "group_size": int(group_size),
        "seed": int(seed) + int(global_step) * 97,
        "return_routed_experts": (r3_mode == "replay" and adapter.is_moe),
        "return_prompt_token_ids": True,
        "routed_ipc_dir": str(step_ipc_dir) if (r3_mode == "replay" and adapter.is_moe) else None,
        "sampling": {
            "temperature": float(temperature),
            "top_p": float(top_p),
            "top_k": int(top_k),
            "max_tokens": int(max_tokens),
            "stop_token_ids": list(adapter.stop_token_ids),
        },
        "tasks": [
            {
                "task_id": p["id"],
                "prompt": (
                    str(p["vllm_prompt"])
                    if p.get("vllm_prompt") is not None
                    else adapter.build_vllm_prompt(
                        str(p["prompt_text"]),
                        reasoning_effort=reasoning_effort,
                        enable_thinking=enable_thinking,
                        include_image=bool(p.get("image_paths") or p.get("image_path")),
                        image_count=(
                            len(p["image_paths"])
                            if isinstance(p.get("image_paths"), Sequence)
                            and not isinstance(p.get("image_paths"), (str, bytes))
                            else (1 if p.get("image_path") else 0)
                        ),
                        prefill_direct_text=False,
                        system_prompt=p.get("system_prompt"),
                        tool_declarations=p.get("tool_declarations"),
                    )
                ),
                "prompt_text": p["prompt_text"],
                "image_path": p.get("image_path"),
                **(
                    {"image_paths": list(p["image_paths"])}
                    if isinstance(p.get("image_paths"), Sequence)
                    and not isinstance(p.get("image_paths"), (str, bytes))
                    and len(p["image_paths"]) > 1
                    else {}
                ),
                "expected_prompt_token_ids": p.get("prompt_ids"),
            }
            for p in step_prompts
        ],
    }


class ToolHTTPClient:
    """Loopback-guarded pure-stdlib HTTP JSON client for ``POST /execute_tool``."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 60.0,
        auth_token: str | None = None,
        allow_non_loopback: bool = False,
        transport: Callable[[str, str, dict[str, str], bytes, float], tuple[int, bytes]]
        | None = None,
    ) -> None:
        parsed = urllib.parse.urlparse(base_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Invalid tool server URL: {base_url!r}")
        if not allow_non_loopback and not is_loopback_host(parsed.hostname):
            raise ValueError(
                f"Refusing non-loopback tool server URL {base_url!r} without allow_non_loopback=True"
            )
        if isinstance(timeout, bool) or not math.isfinite(float(timeout)) or float(timeout) <= 0.0:
            raise ValueError("tool timeout must be finite and positive")
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self.auth_token = auth_token
        self._transport = transport

    def _post_raw(self, url: str, headers: dict[str, str], body: bytes) -> tuple[int, bytes]:
        if self._transport is not None:
            return self._transport("POST", url, headers, body, self.timeout)
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return int(resp.status), resp.read()
        except urllib.error.HTTPError as exc:
            payload = exc.read() if exc.fp is not None else b""
            return int(exc.code), payload
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RewardMeasurementFault(
                "tool", f"Tool server transport error for POST {url}: {exc}"
            ) from exc

    def execute_tool(
        self,
        *,
        tool_name: str,
        args: Mapping[str, Any],
        task_id: str,
        turn: int,
        rollout_id: str | None = None,
    ) -> dict[str, Any]:
        raw_req: dict[str, Any] = {
            "tool_name": tool_name,
            "args": dict(args),
            "task_id": task_id,
            "turn": int(turn),
        }
        if rollout_id is not None:
            raw_req["rollout_id"] = rollout_id
        payload = normalize_tool_request(raw_req)
        body = json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.auth_token:
            headers["Authorization"] = f"Bearer {self.auth_token}"
        url = f"{self.base_url}/execute_tool"
        status, raw = self._post_raw(url, headers, body)
        if status < 200 or status >= 300:
            snippet = raw.decode("utf-8", errors="replace")[:500]
            raise RewardMeasurementFault(
                "tool",
                f"Tool server POST {url} failed with HTTP {status}: {snippet}",
                http_status=status,
            )
        parsed = parse_strict_json(raw)
        return normalize_tool_response(parsed)

    def cleanup_rollout(self, rollout_ids: str | Sequence[str]) -> dict[str, Any]:
        """Best-effort ``POST /cleanup_rollout`` for stateful tool session teardown.

        Gracefully absorbs HTTP 404 or transport errors so legacy tool servers that do not
        implement ``/cleanup_rollout`` never fail a rollout step.
        """
        if isinstance(rollout_ids, str):
            ids = [rollout_ids.strip()] if rollout_ids.strip() else []
        else:
            ids = list(
                dict.fromkeys(
                    str(rid).strip() for rid in rollout_ids if isinstance(rid, str) and rid.strip()
                )
            )
        if not ids:
            return {"ok": True, "cleaned": 0}
        req_payload: dict[str, Any] = {"rollout_ids": ids}
        if len(ids) == 1:
            req_payload["rollout_id"] = ids[0]
        body = json.dumps(req_payload, sort_keys=True, allow_nan=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.auth_token:
            headers["Authorization"] = f"Bearer {self.auth_token}"
        url = f"{self.base_url}/cleanup_rollout"
        try:
            status, raw = self._post_raw(url, headers, body)
        except Exception:  # noqa: BLE001
            return {"ok": False, "cleaned": 0}
        if status < 200 or status >= 300:
            return {"ok": False, "cleaned": 0, "http_status": status}
        if not raw.strip():
            return {"ok": True, "cleaned": len(ids)}
        try:
            parsed = parse_strict_json(raw)
        except Exception:  # noqa: BLE001
            return {"ok": True, "cleaned": 0}
        return dict(parsed) if isinstance(parsed, Mapping) else {"ok": True, "cleaned": 0}


def merge_multiturn_routed_experts(
    segments: Sequence[tuple[int, int, Any]],
) -> Any:
    """Splice per-turn ``[P_t + G_t - 1, V, topk]`` routed-experts arrays into one trajectory array.

    Preserves each turn's exact decode routing for assistant tokens while using turn ``t + 1``'s
    prefill routing for the intervening tool-output tokens so ``CheckpointSafeR3`` matches vLLM's
    exact expert choices across all turns without length drift.
    """
    if not segments:
        raise ValueError("merge_multiturn_routed_experts requires at least one turn segment")
    if len(segments) == 1:
        p0, g0, arr0 = segments[0]
        expected0 = p0 + g0 - 1
        actual0 = int(arr0.shape[0]) if hasattr(arr0, "shape") else len(arr0)
        if actual0 != expected0:
            raise ValueError(
                f"Turn 0 routed_experts length mismatch: expected {expected0}, got {actual0}"
            )
        return arr0

    for idx, (p_t, g_t, arr_t) in enumerate(segments):
        expected_len = p_t + g_t - 1
        actual_len = int(arr_t.shape[0]) if hasattr(arr_t, "shape") else len(arr_t)
        if actual_len != expected_len:
            raise ValueError(
                f"Turn {idx} routed_experts length mismatch: expected {expected_len}, got {actual_len}"
            )
        if idx > 0:
            prev_p, prev_g, _ = segments[idx - 1]
            if p_t < prev_p + prev_g:
                raise ValueError(
                    f"Turn {idx} prompt length ({p_t}) precedes end of turn {idx - 1} ({prev_p + prev_g})"
                )

    last_arr = segments[-1][2]
    if hasattr(last_arr, "copy") and hasattr(last_arr, "shape"):
        merged = last_arr.copy()
        p0, g0, arr0 = segments[0]
        end0 = p0 + g0 - 1
        merged[:end0] = arr0
        for idx in range(1, len(segments) - 1):
            prev_p, prev_g, _ = segments[idx - 1]
            p_t, g_t, arr_t = segments[idx]
            prev_end = prev_p + prev_g - 1
            cur_end = p_t + g_t - 1
            merged[prev_end:cur_end] = arr_t[prev_end:cur_end]
        return merged

    # Pure-Python nested-list fallback for CPU tests without NumPy
    merged_list = copy.deepcopy(list(last_arr))
    p0, g0, arr0 = segments[0]
    end0 = p0 + g0 - 1
    merged_list[:end0] = copy.deepcopy(list(arr0))
    for idx in range(1, len(segments) - 1):
        prev_p, prev_g, _ = segments[idx - 1]
        p_t, g_t, arr_t = segments[idx]
        prev_end = prev_p + prev_g - 1
        cur_end = p_t + g_t - 1
        merged_list[prev_end:cur_end] = copy.deepcopy(list(arr_t[prev_end:cur_end]))
    return merged_list


def _invoke_tool_callback(
    tool_executor: Any,
    *,
    tool_name: str,
    args: Mapping[str, Any],
    task_id: str,
    turn: int,
    rollout_id: str | None = None,
) -> dict[str, Any]:
    if hasattr(tool_executor, "execute_tool") and callable(tool_executor.execute_tool):
        target = tool_executor.execute_tool
    elif callable(tool_executor):
        target = tool_executor
    else:
        raise TypeError("tool_executor must be callable or expose execute_tool(...)")
    call_kwargs: dict[str, Any] = {
        "tool_name": tool_name,
        "args": args,
        "task_id": task_id,
        "turn": turn,
    }
    if rollout_id is not None:
        accepts_rollout_id = False
        try:
            sig = inspect.signature(target)
            accepts_rollout_id = "rollout_id" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            accepts_rollout_id = False
        if accepts_rollout_id:
            call_kwargs["rollout_id"] = rollout_id
    raw = target(**call_kwargs)
    return normalize_tool_response(raw)


def _cleanup_tool_rollouts(tool_executor: Any, rollout_ids: Sequence[str]) -> None:
    """Best-effort cleanup of stateful tool sessions for completed rollouts."""
    if tool_executor is None:
        return
    ids = list(
        dict.fromkeys(
            str(rid).strip() for rid in rollout_ids if isinstance(rid, str) and rid.strip()
        )
    )
    if not ids:
        return
    cleanup_fn = getattr(tool_executor, "cleanup_rollout", None)
    if not callable(cleanup_fn):
        return
    try:
        try:
            sig = inspect.signature(cleanup_fn)
            params = list(sig.parameters.values())
        except (TypeError, ValueError):
            params = []
        param_names = {p.name for p in params}
        if "rollout_ids" in param_names:
            cleanup_fn(rollout_ids=ids)
        elif "rollout_id" in param_names:
            for rid in ids:
                try:
                    cleanup_fn(rollout_id=rid)
                except Exception:  # noqa: BLE001
                    pass
        else:
            cleanup_fn(ids)
    except Exception:  # noqa: BLE001
        pass


def run_multiturn_rollout_step(
    *,
    generate_fn: Callable[[dict[str, Any]], dict[str, Any]],
    tool_executor: Any | None,
    tokenize_fn: Callable[[str], Sequence[int]] | None,
    global_step: int,
    policy_version: int,
    active_vllm_dir: str | Path | None,
    step_prompts: Sequence[Mapping[str, Any]],
    reasoning_effort: str,
    group_size: int,
    seed: int,
    r3_mode: str,
    step_ipc_dir: Path,
    temperature: float,
    top_p: float,
    top_k: int,
    max_tokens: int,
    max_length: int,
    max_turns: int = 1,
    family: ModelFamilyAdapter | str | None = None,
    enable_thinking: bool | None = None,
    processor: Any | None = None,
    encode_tool_obs_fn: Callable[[str, Sequence[str | Path]], Sequence[int]] | None = None,
    load_routed_fn: Callable[[str], Any] | None = None,
    save_routed_fn: Callable[[str, Any], None] | None = None,
) -> dict[str, Any]:
    """Execute single-turn (``max_turns == 1``) or bounded multi-turn tool rollouts.

    When ``max_turns == 1``, executes the exact single-turn ``/generate`` path unchanged.
    When ``max_turns > 1``, dispatches tool-call parsing and observation formatting
    through ``ModelFamilyAdapter`` (supporting Inkling, Qwen4, Qwen3.5, and GLM5, plus
    visual tool observations with ``assistant_mask = 0`` on all tool text and visual pad
    tokens), concatenates assistant tokens across turns with ``assistant_mask = 1`` and
    exact behavior logprobs, and splices per-turn routed experts for ``CheckpointSafeR3``.
    """
    if max_turns < 1:
        raise ValueError("max_turns must be >= 1")
    if max_turns == 1:
        vllm_req = build_vllm_rollout_request(
            global_step=global_step,
            policy_version=policy_version,
            active_vllm_dir=active_vllm_dir,
            step_prompts=step_prompts,
            reasoning_effort=reasoning_effort,
            group_size=group_size,
            seed=seed,
            r3_mode=r3_mode,
            step_ipc_dir=step_ipc_dir,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_tokens=max_tokens,
            family=family,
            enable_thinking=enable_thinking,
        )
        return generate_fn(vllm_req)

    if tool_executor is None:
        raise ValueError("run_multiturn_rollout_step with max_turns > 1 requires tool_executor")
    if tokenize_fn is None:
        raise ValueError("run_multiturn_rollout_step with max_turns > 1 requires tokenize_fn")

    adapter = (
        resolve_model_family(family)
        if family is not None
        else resolve_model_family("inkling2_loop")
    )
    want_routed = r3_mode == "replay" and adapter.is_moe
    if want_routed and (load_routed_fn is None or save_routed_fn is None):
        import numpy as np

        if load_routed_fn is None:
            load_routed_fn = lambda p: np.load(p)  # noqa: E731
        if save_routed_fn is None:
            save_routed_fn = lambda p, arr: np.save(p, arr)  # noqa: E731

    # Turn 0: batched B x G generation identical in structure to single-turn, with include_raw_text=True
    turn0_req = build_vllm_rollout_request(
        global_step=global_step,
        policy_version=policy_version,
        active_vllm_dir=active_vllm_dir,
        step_prompts=step_prompts,
        reasoning_effort=reasoning_effort,
        group_size=group_size,
        seed=seed,
        r3_mode=r3_mode,
        step_ipc_dir=step_ipc_dir,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        max_tokens=max_tokens,
        family=adapter,
        enable_thinking=enable_thinking,
    )
    turn0_req["include_raw_text"] = True
    for task_entry, prompt_info in zip(turn0_req["tasks"], step_prompts, strict=True):
        p_ids_known = prompt_info.get("prompt_ids")
        if p_ids_known is not None:
            rem0 = max_length - len(p_ids_known)
            if rem0 < 1:
                raise ValueError(
                    f"Task {prompt_info['id']} prompt length ({len(p_ids_known)}) >= max_length ({max_length})"
                )
            if rem0 < max_tokens:
                task_entry["max_tokens"] = rem0

    resp0 = generate_fn(turn0_req)
    total_elapsed = float(resp0.get("elapsed_seconds", 0.0))
    total_out_tokens = int(resp0.get("total_output_tokens", 0))

    v_tasks0 = resp0["tasks"]
    if len(v_tasks0) != len(step_prompts):
        raise RuntimeError(
            f"Turn 0 task count mismatch: expected {len(step_prompts)}, got {len(v_tasks0)}"
        )

    # Per-(task_idx, cand_idx) rollout trajectories
    trajs: list[list[dict[str, Any]]] = []
    for t_idx, (prompt_info, req_task, v_task) in enumerate(
        zip(step_prompts, turn0_req["tasks"], v_tasks0, strict=True)
    ):
        init_prompt_ids = v_task.get("prompt_token_ids") or prompt_info.get("prompt_ids")
        if not init_prompt_ids:
            raise RuntimeError(
                f"Task {prompt_info['id']} missing prompt_token_ids for multi-turn RL"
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
        prefilled_open_flag = bool(prompt_info.get("prefilled_open", False))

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
            task_trajs.append(
                {
                    "task_idx": t_idx,
                    "cand_idx": c_idx,
                    "task_id": str(prompt_info["id"]),
                    "candidate_id": str(cand0["candidate_id"]),
                    "image_path": init_img_paths[0] if init_img_paths else None,
                    "image_paths": list(init_img_paths),
                    "tool_image_paths": [],
                    "prefilled_open": prefilled_open_flag,
                    "initial_prompt_ids": list(init_prompt_ids),
                    "cur_prompt_ids": list(init_prompt_ids) + list(toks0),
                    "cur_vllm_prompt": str(req_task["prompt"]) + raw0,
                    "rollout_token_ids": list(toks0),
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

    # Iterate tool execution + follow-up assistant turns up to max_turns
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
                    continue

                call = adapter.parse_tool_call(
                    last_raw,
                    prefilled_open_think=bool(traj.get("prefilled_open", False)),
                )
                if call is None:
                    traj["active"] = False
                    traj["stop_reason"] = "final_answer"
                    continue
                if not call.complete:
                    traj["active"] = False
                    traj["stop_reason"] = "truncated_tool_call"
                    continue

                traj["turns"][-1]["tool_call"] = {
                    "name": call.name,
                    "args": call.args if call.valid_json else {},
                    "raw_args": call.raw_args,
                    "valid_json": call.valid_json,
                }
                if turn + 1 >= max_turns:
                    traj["active"] = False
                    traj["stop_reason"] = "max_turns"
                    continue

                if not call.valid_json:
                    tool_resp = {
                        "ok": False,
                        "output": f"Invalid tool JSON arguments: {call.parse_error}",
                        "done": False,
                    }
                else:
                    tool_resp = _invoke_tool_callback(
                        tool_executor,
                        tool_name=call.name,
                        args=call.args,
                        task_id=traj["task_id"],
                        turn=turn,
                        rollout_id=traj["candidate_id"],
                    )
                obs_images = materialize_tool_response_images(
                    tool_resp,
                    scratch_dir=step_ipc_dir / "tool_images",
                    prefix=f"{traj['candidate_id']}_t{turn}",
                )
                traj["turns"][-1]["tool_response"] = {
                    **dict(tool_resp),
                    **({"materialized_images": [str(p) for p in obs_images]} if obs_images else {}),
                }
                traj["tool_calls_executed"] += 1

                think_enabled = adapter.resolve_enable_thinking(
                    enable_thinking=enable_thinking,
                    reasoning_effort=reasoning_effort,
                )
                tool_msg = adapter.format_tool_response(
                    call.name,
                    tool_resp["output"],
                    is_error=False,
                    image_count=len(obs_images),
                    enable_thinking=think_enabled,
                    include_image_pad=False,
                )
                if (
                    adapter.name in ("qwen4_moe", "qwen3_5", "qwen3_5_moe")
                    and last_raw.rstrip(" ").endswith("<|im_end|>")
                    and not last_raw.endswith("\n")
                    and tool_msg.startswith("<|im_start|>")
                ):
                    tool_msg = "\n" + tool_msg
                traj["full_raw_chunks"].append(tool_msg)

                if tool_resp["done"]:
                    traj["active"] = False
                    traj["stop_reason"] = "tool_done"
                    if not traj["last_turn_cand"].get("final_text"):
                        traj["last_turn_cand"]["final_text"] = tool_resp["output"]
                        traj["last_turn_cand"]["completion"] = tool_resp["output"]
                    continue

                if obs_images:
                    if encode_tool_obs_fn is not None:
                        tool_token_ids = [
                            int(tok) for tok in encode_tool_obs_fn(tool_msg, obs_images)
                        ]
                    else:
                        tool_token_ids = encode_visual_tool_observation(
                            tool_msg,
                            obs_images,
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
                    continue

                if obs_images:
                    obs_strs = [str(p) for p in obs_images]
                    traj["image_paths"].extend(obs_strs)
                    traj["tool_image_paths"].extend(obs_strs)
                    if traj["image_path"] is None:
                        traj["image_path"] = obs_strs[0]
                traj["rollout_token_ids"].extend(tool_token_ids)
                traj["assistant_mask"].extend([0] * len(tool_token_ids))
                traj["old_logprobs"].extend([0.0] * len(tool_token_ids))
                traj["cur_prompt_ids"] = traj["initial_prompt_ids"] + traj["rollout_token_ids"]
                traj["cur_vllm_prompt"] = traj["cur_vllm_prompt"] + tool_msg
                traj["next_max_tokens"] = min(max_tokens, max_length - next_prompt_len)
                continuations.append(traj)

        if not continuations or turn + 1 >= max_turns:
            break

        next_turn = turn + 1
        turn_ipc_dir = step_ipc_dir / f"turn_{next_turn:02d}"
        cont_tasks: list[dict[str, Any]] = []
        for traj in continuations:
            traj_imgs = list(traj.get("image_paths") or [])
            entry: dict[str, Any] = {
                "task_id": f"{traj['candidate_id']}::turn{next_turn}",
                "prompt": traj["cur_vllm_prompt"],
                "prompt_text": traj["cur_vllm_prompt"],
                "image_path": traj_imgs[0] if traj_imgs else None,
                "expected_prompt_token_ids": list(traj["cur_prompt_ids"]),
                "max_tokens": int(traj["next_max_tokens"]),
            }
            if len(traj_imgs) > 1:
                entry["image_paths"] = traj_imgs
            if not traj_imgs:
                entry["prompt_token_ids"] = list(traj["cur_prompt_ids"])
            cont_tasks.append(entry)

        turn_req: dict[str, Any] = {
            "step": int(global_step),
            "policy_version": int(policy_version),
            "model_family": adapter.name,
            "vllm_adapter_dir": str(active_vllm_dir) if active_vllm_dir is not None else None,
            "adapter_name": f"policy-v{int(policy_version):06d}",
            "reasoning_effort": str(reasoning_effort),
            "enable_thinking": enable_thinking,
            "group_size": 1,
            "seed": int(seed) + int(global_step) * 97 + next_turn * 1009,
            "return_routed_experts": want_routed,
            "return_prompt_token_ids": True,
            "include_raw_text": True,
            "routed_ipc_dir": str(turn_ipc_dir) if want_routed else None,
            "sampling": {
                "temperature": float(temperature),
                "top_p": float(top_p),
                "top_k": int(top_k),
                "max_tokens": int(max_tokens),
                "stop_token_ids": list(adapter.stop_token_ids),
            },
            "tasks": cont_tasks,
        }
        turn_resp = generate_fn(turn_req)
        total_elapsed += float(turn_resp.get("elapsed_seconds", 0.0))
        total_out_tokens += int(turn_resp.get("total_output_tokens", 0))

        v_cont_tasks = turn_resp["tasks"]
        if len(v_cont_tasks) != len(continuations):
            raise RuntimeError(
                f"Turn {next_turn} continuation count mismatch: "
                f"expected {len(continuations)}, got {len(v_cont_tasks)}"
            )
        for traj, v_cont in zip(continuations, v_cont_tasks, strict=True):
            if v_cont.get("prompt_token_ids") is not None:
                verify_prompt_token_alignment(v_cont["prompt_token_ids"], traj["cur_prompt_ids"])
            cand_t = v_cont["candidates"][0]
            toks_t = [int(tok) for tok in cand_t["token_ids"]]
            lps_t = [float(lp) for lp in cand_t["old_logprobs"]]
            raw_t = str(cand_t.get("raw_text") or "")
            prompt_len_t = len(traj["cur_prompt_ids"])

            traj["rollout_token_ids"].extend(toks_t)
            traj["assistant_mask"].extend([1] * len(toks_t))
            traj["old_logprobs"].extend(lps_t)
            traj["cur_prompt_ids"] = traj["initial_prompt_ids"] + traj["rollout_token_ids"]
            traj["cur_vllm_prompt"] = traj["cur_vllm_prompt"] + raw_t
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

    # Assemble final canonical task/candidate response matching single-turn schema
    final_tasks: list[dict[str, Any]] = []
    for t_idx, (prompt_info, task_trajs) in enumerate(zip(step_prompts, trajs, strict=True)):
        final_cands: list[dict[str, Any]] = []
        for c_idx, traj in enumerate(task_trajs):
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
                routed_path_out = str(merged_path)
                routed_shape_out = (
                    [int(x) for x in merged_arr.shape]
                    if hasattr(merged_arr, "shape")
                    else [actual_merged_len]
                )

            asst_mask = list(traj["assistant_mask"])
            truncated_out = bool(last_cand.get("truncated", False)) or (
                traj["stop_reason"] == "truncated_tool_call"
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
                    "tool_image_paths": list(traj.get("tool_image_paths") or []),
                    "routed_experts_path": routed_path_out,
                    "routed_experts_shape": routed_shape_out,
                }
            )
        final_tasks.append(
            {
                "task_id": str(prompt_info["id"]),
                "prompt_token_count": len(task_trajs[0]["initial_prompt_ids"]),
                "prompt_token_ids": list(task_trajs[0]["initial_prompt_ids"]),
                "candidates": final_cands,
            }
        )

    return {
        "status": "ok",
        "step": int(global_step),
        "policy_version": int(policy_version),
        "adapter_name": resp0.get("adapter_name"),
        "elapsed_seconds": round(total_elapsed, 3),
        "total_output_tokens": total_out_tokens,
        "throughput_tok_per_s": round(total_out_tokens / max(total_elapsed, 1e-6), 1),
        "tasks": final_tasks,
    }


def http_json(
    url: str, payload: Mapping[str, Any] | None = None, *, timeout: float = 600.0
) -> dict[str, Any]:
    data = json.dumps(payload, allow_nan=False).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(
        url, data=data, headers=headers, method="POST" if data is not None else "GET"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:1000]
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc


def wait_for_vllm(
    base_url: str, *, timeout_s: float = 600.0, vllm_pid: int | None = None
) -> dict[str, Any]:
    t0 = time.monotonic()
    last_err: Exception | None = None
    while time.monotonic() - t0 < timeout_s:
        if vllm_pid is not None and vllm_pid > 0:
            try:
                os.kill(vllm_pid, 0)
            except ProcessLookupError as exc:
                raise RuntimeError(f"vLLM worker PID {vllm_pid} exited prematurely") from exc
            except PermissionError:
                pass
        try:
            res = http_json(f"{base_url.rstrip('/')}/health", payload=None, timeout=10.0)
            if res.get("status") == "ok":
                return res
        except Exception as exc:  # noqa: BLE001
            last_err = exc
        time.sleep(2.0)
    raise TimeoutError(f"vLLM worker at {base_url} not ready within {timeout_s}s: {last_err}")


# ---------------------------------------------------------------------------
# Core online step helper (shared by live 2-GPU loop and CPU integration tests)
# ---------------------------------------------------------------------------


def build_training_identity(
    args: argparse.Namespace,
    *,
    curriculum_sha256: str,
    ref_mode: str,
    init_adapter_sha256: str | None,
    lora_rank: int,
    lora_alpha: int,
    target_modules: Sequence[str],
    model_family: str | None = None,
    effective_r3_mode: str | None = None,
) -> dict[str, Any]:
    """Immutable run identity bound into every checkpoint to prevent silent objective drift."""
    resolved_family = model_family or str(getattr(args, "model_family", "auto"))
    resolved_r3 = effective_r3_mode if effective_r3_mode is not None else str(args.r3_mode)
    resolved_effort = str(args.reasoning_effort)
    if resolved_family not in ("", "auto"):
        if resolve_model_family(resolved_family).is_inkling:
            resolved_effort = normalize_vllm_effort(args.reasoning_effort)
    identity: dict[str, Any] = {
        "workflow": "online_grpo",
        "model": str(args.model),
        "model_family": resolved_family,
        "revision": args.revision,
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
        "reasoning_effort": resolved_effort,
        "enable_thinking": getattr(args, "enable_thinking", None),
        "fp8_mode": str(getattr(args, "fp8_mode", "auto")),
        "image_resolution": str(getattr(args, "image_resolution", "native")),
        "lr": float(args.lr),
        "min_lr": float(args.min_lr),
        "warmup_steps": int(args.warmup_steps),
        "kl_coef": float(args.kl_coef),
        "clip_epsilon": float(args.clip_epsilon),
        "tis_cap": float(args.tis_cap),
        "max_grad_norm": float(args.max_grad_norm),
        "advantage_norm": str(args.advantage_norm),
        "token_norm": str(args.resolved_token_norm),
        "r3_mode": resolved_r3,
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
    return identity


def validate_resume_precheck(
    resumed_meta: Mapping[str, Any],
    args: argparse.Namespace,
    *,
    curriculum_sha256: str,
) -> None:
    """Fail fast on resume objective/config mismatches before loading the base model."""
    saved_identity = resumed_meta["identity"]
    saved_state = resumed_meta["state"]
    if int(saved_state["global_step"]) > int(args.steps):
        raise CheckpointError(
            f"Resume checkpoint step {saved_state['global_step']} exceeds --steps {args.steps}"
        )
    req_family = str(getattr(args, "model_family", "auto"))
    local_cfg = load_config_json(args.model) if Path(str(args.model)).is_dir() else None
    saved_family = saved_identity.get("model_family")
    if req_family != "auto":
        precheck_family: str | None = req_family
    elif local_cfg is not None:
        precheck_family = resolve_model_family(
            "auto", config=local_cfg, default_fallback="inkling2_loop"
        ).name
    elif isinstance(saved_family, str):
        precheck_family = saved_family
    else:
        precheck_family = None

    effective_r3 = str(args.r3_mode)
    if precheck_family is not None and precheck_family != "auto":
        effective_r3 = resolve_effective_r3_mode(effective_r3, precheck_family)

    expected_partial = build_training_identity(
        args,
        curriculum_sha256=curriculum_sha256,
        ref_mode=str(saved_state["ref_mode"]),
        init_adapter_sha256=saved_state.get("init_adapter_sha256"),
        lora_rank=int(saved_identity["lora_rank"]),
        lora_alpha=int(saved_identity["lora_alpha"]),
        target_modules=saved_identity["lora_targets"],
        model_family=precheck_family,
        effective_r3_mode=effective_r3,
    )
    if _json_bytes(saved_identity) != _json_bytes(expected_partial):
        raise CheckpointError(
            "Checkpoint identity does not match requested training objective/ablation config"
        )


def _collect_valid_step_items(
    *,
    step_prompts: Sequence[Mapping[str, Any]],
    vllm_tasks: Sequence[Mapping[str, Any]],
    reward_backend: RewardBackend,
    global_step: int,
    policy_version: int,
    advantage_norm: str,
    on_control_fault: str,
    max_consecutive_control_faults: int,
    identity_box: dict[str, Any],
    consecutive_control_faults: int,
    family: ModelFamilyAdapter | str | None = None,
    enable_thinking: bool | None = None,
) -> dict[str, Any]:
    """Score all tasks in a step, preserve abort-never-zero, and compute group advantages.

    CRITICAL: returns ``valid_items`` containing ALL candidates from ALL valid non-faulted
    groups (including zero-variance groups with ``adv=0.0``) so ``kl_ref`` is ALWAYS applied
    across all valid groups under the fixed ``B * G`` denominator!
    """
    valid_items: list[tuple[Mapping[str, Any], dict[str, Any], float]] = []
    scored_items: list[tuple[Mapping[str, Any], dict[str, Any], dict[str, Any], float]] = []
    excluded_fault_tasks: list[dict[str, Any]] = []
    task_summaries: list[dict[str, Any]] = []
    all_rewards: list[float] = []
    all_passed: list[bool] = []
    metric_sums: dict[str, float] = {}
    metric_counts: dict[str, int] = {}
    valid_ok_count = 0
    trunc_count = 0
    total_cands = 0
    total_raw_cands = 0
    noncanonical_drop_count = 0
    render_layout_call_count = 0
    valid_groups = 0
    nonzero_var_groups = 0
    consec_ctrl = consecutive_control_faults

    for prompt, v_task in zip(step_prompts, vllm_tasks, strict=True):
        if v_task["task_id"] != prompt["id"]:
            raise RuntimeError(
                f"vLLM task order mismatch: expected {prompt['id']!r}, got {v_task['task_id']!r}"
            )
        if v_task.get("prompt_token_ids") is not None and prompt.get("prompt_ids") is not None:
            verify_prompt_token_alignment(v_task["prompt_token_ids"], prompt["prompt_ids"])

        prefilled_open = prompt.get("prefilled_open")
        raw_v_cands = [
            classify_rollout_candidate(
                c,
                family=family,
                enable_thinking=enable_thinking,
                prefilled_open=prefilled_open,
            )
            for c in v_task["candidates"]
        ]
        total_raw_cands += len(raw_v_cands)
        dropped_here = sum(
            1 for vc in raw_v_cands if vc.get("stop_reason") == "multimodal_toolcall_noncanonical"
        )
        noncanonical_drop_count += dropped_here
        render_layout_call_count += sum(
            1
            for vc in raw_v_cands
            if bool(vc.get("tool_image_paths"))
            or any(
                isinstance(turn, Mapping)
                and isinstance(turn.get("tool_call"), Mapping)
                and turn["tool_call"].get("name") == "render_layout"
                for turn in (vc.get("turns") or ())
            )
        )
        kept_cands = [
            vc for vc in raw_v_cands if vc.get("stop_reason") != "multimodal_toolcall_noncanonical"
        ]
        if not kept_cands:
            task_summaries.append(
                {
                    "task_id": prompt["id"],
                    "level": prompt.get("level"),
                    "rewards": [],
                    "passed": [],
                    "statuses": [],
                    "dropped_noncanonical": dropped_here,
                    "mean_metrics": {},
                    "std": 0.0,
                    "has_signal": False,
                    "tokens": [int(vc.get("token_count", 0)) for vc in raw_v_cands],
                }
            )
            continue

        try:
            scored = score_task_candidates(
                reward_backend,
                task_id=prompt["id"],
                step=global_step,
                policy_version=policy_version,
                candidates=kept_cands,
                identity_box=identity_box,
                family=family,
                enable_thinking=enable_thinking,
                prefilled_open=prefilled_open,
                prompt_text=prompt.get("prompt_text"),
                task_metadata=prompt.get("metadata"),
            )
        except RewardMeasurementFault as exc:
            kind = getattr(exc, "kind", "measurement")
            if kind == "control" and on_control_fault == "exclude":
                consec_ctrl += 1
                excluded_fault_tasks.append(
                    {
                        "task_id": prompt["id"],
                        "level": prompt.get("level"),
                        "kind": kind,
                        "error": str(exc)[:500],
                    }
                )
                if consec_ctrl >= max_consecutive_control_faults:
                    raise RuntimeError(
                        f"Aborting after {consec_ctrl} consecutive control faults: {exc}"
                    ) from exc
                continue
            # Abort-never-zero for all non-control faults (and control faults when mode=='abort')
            raise
        except RewardSourceError:
            raise

        consec_ctrl = 0
        valid_groups += 1
        rewards = [float(sc["reward"]) for sc in scored]
        passed_flags = [bool(sc.get("passed", False)) for sc in scored]
        statuses = [str(sc["status"]) for sc in scored]

        task_metric_sums: dict[str, float] = {}
        task_metric_counts: dict[str, int] = {}
        for sc in scored:
            cand_metrics = sc.get("metrics") or {}
            if isinstance(cand_metrics, Mapping):
                for m_key, m_val in cand_metrics.items():
                    if (
                        not isinstance(m_val, bool)
                        and isinstance(m_val, (int, float))
                        and math.isfinite(float(m_val))
                    ):
                        f_val = float(m_val)
                        s_key = str(m_key)
                        metric_sums[s_key] = metric_sums.get(s_key, 0.0) + f_val
                        metric_counts[s_key] = metric_counts.get(s_key, 0) + 1
                        task_metric_sums[s_key] = task_metric_sums.get(s_key, 0.0) + f_val
                        task_metric_counts[s_key] = task_metric_counts.get(s_key, 0) + 1

        all_rewards.extend(rewards)
        all_passed.extend(passed_flags)
        total_cands += len(scored)
        valid_ok_count += sum(1 for st in statuses if st == "ok")
        trunc_count += sum(1 for st in statuses if st == "truncated")

        if len(rewards) == 1:
            advs, has_signal, r_std = [0.0], False, 0.0
        else:
            advs, has_signal, r_std = compute_group_advantages(rewards, mode=advantage_norm)
        if has_signal:
            nonzero_var_groups += 1
        for vc, sc, adv in zip(kept_cands, scored, advs, strict=True):
            valid_items.append((prompt, vc, adv))
            scored_items.append((prompt, vc, dict(sc), adv))

        task_summaries.append(
            {
                "task_id": prompt["id"],
                "level": prompt.get("level"),
                "rewards": [round(r, 4) for r in rewards],
                "passed": passed_flags,
                "statuses": statuses,
                "dropped_noncanonical": dropped_here,
                "mean_metrics": {
                    k: round(task_metric_sums[k] / task_metric_counts[k], 5)
                    for k in sorted(task_metric_sums)
                    if task_metric_counts[k] > 0
                },
                "std": round(r_std, 5),
                "has_signal": has_signal,
                "tokens": [int(vc.get("token_count", 0)) for vc in kept_cands],
            }
        )

    mean_reward = round(sum(all_rewards) / max(len(all_rewards), 1), 5)
    pass_rate = round(sum(1 for p in all_passed if p) / max(len(all_passed), 1), 4)
    mean_metrics = {
        k: round(metric_sums[k] / metric_counts[k], 5)
        for k in sorted(metric_sums)
        if metric_counts[k] > 0
    }

    return {
        "valid_items": valid_items,
        "scored_items": scored_items,
        "excluded_fault_tasks": excluded_fault_tasks,
        "task_summaries": task_summaries,
        "all_rewards": all_rewards,
        "all_passed": all_passed,
        "mean_reward": mean_reward,
        "pass_rate": pass_rate,
        "mean_metrics": mean_metrics,
        "valid_ok_count": valid_ok_count,
        "trunc_count": trunc_count,
        "total_cands": total_cands,
        "total_raw_cands": total_raw_cands,
        "noncanonical_drop_count": noncanonical_drop_count,
        "noncanonical_drop_rate": round(noncanonical_drop_count / max(total_raw_cands, 1), 4),
        "render_layout_call_count": render_layout_call_count,
        "render_layout_call_rate": round(render_layout_call_count / max(total_raw_cands, 1), 4),
        "valid_groups": valid_groups,
        "nonzero_var_groups": nonzero_var_groups,
        "consecutive_control_faults": consec_ctrl,
    }


def backward_and_step_batch(
    *,
    model: Any,
    trainable: Mapping[str, Any],
    optimizer: Any,
    scheduler: Any,
    valid_items: Sequence[tuple[Mapping[str, Any], Mapping[str, Any], float]],
    batch_denom: int,
    ref_mode: str,
    r3: Any | None,
    r3_mode: str,
    tis_mode: str,
    tis_cap: float,
    clip_epsilon: float,
    kl_coef: float,
    temperature: float,
    token_norm: str,
    max_tokens: int,
    max_grad_norm: float,
    off_policy_cfg: OffPolicyCorrectionConfig,
    parity_gate: str,
    gradient_checkpointing: bool,
    global_step: int,
    nonzero_var_groups: int,
    moe_layout: MoERoutingLayout | None = None,
    processor: Any | None = None,
    load_routed_fn: Callable[[str], Any] | None = None,
    logprobs_fn: Callable[..., tuple[Any, Any]] | None = None,
    sanity_check_train_eval: bool = False,
) -> dict[str, Any]:
    """Run sequential micro-batch backward with fixed ``B * G`` denominator, R3, TIS, and T=1.0 KL."""
    import torch

    if batch_denom < 1:
        raise ValueError("batch_denom must be >= 1")
    lp_fn = logprobs_fn or completion_logprobs_fast
    if load_routed_fn is None and r3_mode == "replay" and r3 is not None:
        import numpy as np

        load_routed_fn = lambda p: np.load(p)  # noqa: E731

    if not valid_items or (nonzero_var_groups == 0 and kl_coef == 0.0):
        return {
            "updated": False,
            "grad_norm": 0.0,
            "step_delta_l2": 0.0,
            "pg_loss": 0.0,
            "kl_ref_k3": 0.0,
            "kl_ref_loss": 0.0,
            "beh_learner_k3_kl": 0.0,
            "beh_mean_abs_err": 0.0,
            "beh_max_abs_err": 0.0,
            "tis_clipped_fraction": 0.0,
            "parity_passed": True,
            "router_flips_prevented": 0,
            "router_total_slots": 0,
            "train_vs_eval_max_diff": None,
            "items_processed": 0,
        }

    step_before = {n: p.detach().float().cpu().clone() for n, p in trainable.items()}
    optimizer.zero_grad(set_to_none=True)

    agg_pg_loss = 0.0
    agg_kl_ref_loss = 0.0
    agg_kl_ref_k3 = 0.0
    agg_k3_beh = 0.0
    agg_tis_clip = 0.0
    agg_mean_abs_err = 0.0
    max_abs_err = 0.0
    total_flips = 0
    total_slots = 0
    all_parity_passed = True
    train_vs_eval_max_diff: float | None = None
    items_processed = 0

    try:
        for item_idx, (prompt, vc, adv) in enumerate(valid_items):
            # Skip zero-contribution items ONLY when both adv==0 and kl_coef==0
            if adv == 0.0 and kl_coef == 0.0:
                continue
            tok_ids = vc["token_ids"]
            beh_lps = vc["old_logprobs"]
            assistant_mask = vc.get("assistant_mask")
            if assistant_mask is None and vc.get("completion_mask") is not None:
                assistant_mask = vc.get("completion_mask")
            tool_img_paths = vc.get("tool_image_paths")
            eff_prompt = (
                augment_prompt_batch_with_tool_images(prompt, tool_img_paths, processor=processor)
                if tool_img_paths
                else prompt
            )
            snap = None
            if r3_mode == "replay" and r3 is not None:
                routed = load_routed_fn(vc["routed_experts_path"])
                snap = vllm_routed_experts_to_r3_snapshot(
                    routed,
                    router_keys_by_layer=r3.router_indices,
                    layout=moe_layout if moe_layout is not None else INKLING2_MINI_LAYOUT,
                    as_torch=True,
                )

            # 1. Reference logprobs ALWAYS at T = 1.0 under identical R3 routing
            if kl_coef > 0.0:
                ref_lp_t1 = compute_reference_logprobs(
                    model,
                    eff_prompt,
                    tok_ids,
                    ref_mode=ref_mode,
                    r3=r3 if r3_mode == "replay" else None,
                    r3_snapshot=snap,
                    logprobs_fn=lp_fn,
                )
            else:
                ref_lp_t1 = None

            # Optional train-vs-eval determinism check on item 0
            eval_lp_check = None
            if sanity_check_train_eval and item_idx == 0:
                if hasattr(model, "set_adapter"):
                    model.set_adapter("default")
                model.eval()
                if r3_mode == "replay" and r3 is not None and snap is not None:
                    r3.start_replay(snap, record_bwd=False)
                with torch.inference_mode():
                    eval_lp_t, _ = lp_fn(model, eff_prompt, tok_ids, temperature=temperature)
                    eval_lp_check = eval_lp_t.cpu()
                if r3_mode == "replay" and r3 is not None:
                    r3.stop()

            # 2. Trainable 'default' adapter forward (single pass -> both T-scaled & T=1.0 logprobs)
            if hasattr(model, "set_adapter"):
                model.set_adapter("default")
            if gradient_checkpointing:
                assert_zero_lora_dropout(model)
                model.train()
            else:
                model.eval()
            if hasattr(model, "config") and hasattr(model.config, "use_cache"):
                model.config.use_cache = False

            if r3_mode == "replay" and r3 is not None and snap is not None:
                r3.start_replay(snap, record_bwd=gradient_checkpointing)

            new_lp_temp, new_lp_t1 = lp_fn(model, eff_prompt, tok_ids, temperature=temperature)
            if r3_mode == "replay" and r3 is not None:
                total_flips += int(r3.router_flips_observed)
                total_slots += int(r3.router_total_slots)

            learner_old_lp_temp = new_lp_temp.detach()
            if eval_lp_check is not None:
                train_vs_eval_max_diff = float(
                    (learner_old_lp_temp.cpu() - eval_lp_check).abs().max().item()
                )

            diag = cross_engine_parity_diagnostics(
                beh_lps,
                learner_old_lp_temp.float().cpu().tolist(),
                off_policy_cfg,
                mask=assistant_mask,
            )
            if not diag["passed"]:
                all_parity_passed = False
                if parity_gate == "fail":
                    if r3 is not None:
                        r3.stop()
                    raise RuntimeError(
                        f"Cross-engine parity gate FAILED at step {global_step} "
                        f"cand {vc['candidate_id']}: {diag}"
                    )

            if ref_lp_t1 is None:
                ref_lp_t1 = new_lp_t1.detach()

            scaled_loss, loss_m = dr_grpo_sequence_loss(
                new_logprobs_temp=new_lp_temp,
                learner_old_logprobs_temp=learner_old_lp_temp,
                behavior_logprobs=beh_lps,
                new_logprobs_t1=new_lp_t1,
                ref_logprobs_t1=ref_lp_t1,
                advantage=adv,
                kl_coef=kl_coef,
                clip_epsilon=clip_epsilon,
                tis_cap=tis_cap,
                tis_mode=tis_mode,
                token_norm=token_norm,
                max_tokens=max_tokens,
                batch_denom=batch_denom,
                assistant_mask=assistant_mask,
            )

            if r3_mode == "replay" and r3 is not None and gradient_checkpointing:
                r3.set_phase("backward")
            scaled_loss.backward()
            if r3_mode == "replay" and r3 is not None:
                if gradient_checkpointing:
                    r3.verify_bwd_empty()
                r3.stop()

            items_processed += 1
            # Scale loss terms by fixed 1 / batch_denom; average diagnostic metrics across processed items
            agg_pg_loss += loss_m["pg_loss"] / float(batch_denom)
            agg_kl_ref_loss += loss_m["kl_loss"] / float(batch_denom)
            agg_kl_ref_k3 += loss_m["kl_ref_k3"]
            agg_k3_beh += float(diag["k3_kl"])
            agg_tis_clip += float(diag["tis_clipped_fraction"])
            agg_mean_abs_err += float(diag["mean_abs_error"])
            max_abs_err = max(max_abs_err, float(diag["max_abs_error"]))
    finally:
        if r3 is not None:
            r3.stop()
        if hasattr(model, "eval"):
            model.eval()

    grads = [p.grad for p in trainable.values() if p.grad is not None]
    if any(not bool(torch.isfinite(g).all()) for g in grads):
        raise RuntimeError(f"Non-finite LoRA gradients at step {global_step}")
    if nonzero_var_groups > 0 and len(grads) != len(trainable):
        raise RuntimeError(f"Missing LoRA gradients at step {global_step}")

    grad_norm = (
        float(
            torch.nn.utils.clip_grad_norm_(
                list(trainable.values()), max_grad_norm, error_if_nonfinite=True
            )
        )
        if grads
        else 0.0
    )

    if grad_norm == 0.0 and nonzero_var_groups == 0:
        optimizer.zero_grad(set_to_none=True)
        return {
            "updated": False,
            "grad_norm": 0.0,
            "step_delta_l2": 0.0,
            "pg_loss": agg_pg_loss,
            "kl_ref_k3": agg_kl_ref_k3 / max(items_processed, 1),
            "kl_ref_loss": agg_kl_ref_loss,
            "beh_learner_k3_kl": agg_k3_beh / max(items_processed, 1),
            "beh_mean_abs_err": agg_mean_abs_err / max(items_processed, 1),
            "beh_max_abs_err": max_abs_err,
            "tis_clipped_fraction": agg_tis_clip / max(items_processed, 1),
            "parity_passed": all_parity_passed,
            "router_flips_prevented": total_flips,
            "router_total_slots": total_slots,
            "train_vs_eval_max_diff": train_vs_eval_max_diff,
            "items_processed": items_processed,
        }

    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    step_delta_l2 = math.sqrt(
        sum(
            float((p.detach().float().cpu() - step_before[n]).double().square().sum().item())
            for n, p in trainable.items()
        )
    )
    return {
        "updated": True,
        "grad_norm": grad_norm,
        "step_delta_l2": step_delta_l2,
        "pg_loss": agg_pg_loss,
        "kl_ref_k3": agg_kl_ref_k3 / max(items_processed, 1),
        "kl_ref_loss": agg_kl_ref_loss,
        "beh_learner_k3_kl": agg_k3_beh / max(items_processed, 1),
        "beh_mean_abs_err": agg_mean_abs_err / max(items_processed, 1),
        "beh_max_abs_err": max_abs_err,
        "tis_clipped_fraction": agg_tis_clip / max(items_processed, 1),
        "parity_passed": all_parity_passed,
        "router_flips_prevented": total_flips,
        "router_total_slots": total_slots,
        "train_vs_eval_max_diff": train_vs_eval_max_diff,
        "items_processed": items_processed,
    }


# ---------------------------------------------------------------------------
# Main 2-GPU Online Dr. GRPO experiment loop
# ---------------------------------------------------------------------------


def validate_vllm_worker_health(
    vllm_health: Mapping[str, Any],
    *,
    family: ModelFamilyAdapter | str,
    effective_r3_mode: str,
) -> None:
    """Fail closed if rollout vLLM worker disagrees with trainer family or R3 contract."""
    adapter = resolve_model_family(family)
    worker_family = vllm_health.get("model_family")
    if worker_family is not None and str(worker_family) != adapter.name:
        raise RuntimeError(
            f"Rollout vLLM worker model_family {worker_family!r} disagrees with "
            f"trainer family {adapter.name!r}"
        )
    if effective_r3_mode == "replay" and vllm_health.get("enable_return_routed_experts") is False:
        raise RuntimeError(
            f"Trainer requires R3 replay for {adapter.name!r}, but rollout vLLM worker "
            "reported enable_return_routed_experts=False"
        )


def experiment(args: argparse.Namespace) -> dict[str, Any]:
    import peft
    import torch
    import transformers
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoProcessor,
        AutoTokenizer,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("Online GRPO trainer requires an allocated CUDA GPU")
    torch.backends.cuda.matmul.allow_tf32 = False
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = output_dir / "staging"
    staging_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = output_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    ipc_dir = (args.ipc_dir or (output_dir / "ipc")).resolve()
    ipc_dir.mkdir(parents=True, exist_ok=True)

    curriculum_rows, curriculum_sha256 = load_train_curriculum(args.data_dir, args.curriculum_jsonl)

    # Determine initialization & reference mode
    resumed_meta: dict[str, Any] | None = None
    if args.resume is not None:
        resumed_meta = inspect_vllm_grpo_checkpoint(args.resume)
        validate_resume_precheck(resumed_meta, args, curriculum_sha256=curriculum_sha256)
        ref_mode = str(resumed_meta["state"]["ref_mode"])
        init_adapter_sha256 = resumed_meta["state"].get("init_adapter_sha256")
    elif args.init_adapter is not None:
        ref_mode = "ref_adapter"
        init_weights = args.init_adapter / "adapter_model.safetensors"
        if not init_weights.is_file():
            raise FileNotFoundError(f"Missing --init-adapter weights: {init_weights}")
        init_adapter_sha256 = hashlib.sha256(init_weights.read_bytes()).hexdigest()
    else:
        ref_mode = "disable_adapter"
        init_adapter_sha256 = None

    t_load0 = time.perf_counter()
    trust_remote_code = resolve_trust_remote_code(
        getattr(args, "trust_remote_code", None),
        family=args.model_family if args.model_family != "auto" else None,
        weights_dir=args.model if Path(str(args.model)).is_dir() else None,
    )
    load_kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code}
    if Path(args.model).is_dir():
        load_kwargs["local_files_only"] = True
    if args.revision is not None:
        load_kwargs["revision"] = args.revision

    config = AutoConfig.from_pretrained(args.model, **load_kwargs)
    family = resolve_model_family(
        args.model_family, config=config, default_fallback="inkling2_loop"
    )
    if family.is_inkling:
        args.reasoning_effort = normalize_vllm_effort(args.reasoning_effort)
    elif family.name == "qwen4_moe":
        args.reasoning_effort = normalize_qwen4_reasoning_effort(
            args.reasoning_effort, enable_thinking=args.enable_thinking
        )
    if args.attn_implementation == "auto" and family.is_inkling:
        attn_implementation = family.default_attn_implementation
    else:
        attn_implementation = resolve_attn_implementation(args.attn_implementation, config)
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
        processor = AutoProcessor.from_pretrained(args.model, **load_kwargs, **img_proc_kwargs)
    else:
        try:
            processor = AutoProcessor.from_pretrained(args.model, **load_kwargs)
        except Exception:  # noqa: BLE001
            processor = AutoTokenizer.from_pretrained(args.model, **load_kwargs)

    base_dtype = torch.bfloat16 if args.precision == "bf16" else torch.float32
    tf_major = int(str(getattr(transformers, "__version__", "4")).split(".", 1)[0])
    dtype_kwarg = {"dtype": base_dtype} if tf_major >= 5 else {"torch_dtype": base_dtype}
    quant_config, resolved_fp8_mode = build_fp8_quantization_config(args.fp8_mode, config)
    model_load_kwargs: dict[str, Any] = {
        "device_map": {"": "cuda:0"},
        "attn_implementation": attn_implementation,
        **dtype_kwarg,
        **load_kwargs,
    }
    if quant_config is not None:
        model_load_kwargs["quantization_config"] = quant_config
    model_loader = AutoModelForImageTextToText if has_vision_config else AutoModelForCausalLM
    base = model_loader.from_pretrained(args.model, **model_load_kwargs)
    base.config.use_cache = False

    if args.resume is not None:
        ckpt_root = args.resume
        model = PeftModel.from_pretrained(
            base, str(ckpt_root / "adapter"), adapter_name="default", is_trainable=True
        )
        if ref_mode == "ref_adapter":
            model.load_adapter(
                str(ckpt_root / "ref_adapter"), adapter_name="ref", is_trainable=False
            )
        model.set_adapter("default")
        peft_cfg = model.peft_config["default"]
        lora_rank = int(getattr(peft_cfg, "r", args.lora_rank))
        lora_alpha = int(getattr(peft_cfg, "lora_alpha", args.lora_alpha))
        target_modules = extract_attached_lora_targets(model, adapter_name="default")
        if ref_mode == "ref_adapter":
            ref_targets = extract_attached_lora_targets(model, adapter_name="ref")
            if ref_targets != target_modules:
                raise CheckpointError(
                    "Checkpoint 'ref' adapter targets do not match 'default' adapter targets"
                )
    elif args.init_adapter is not None:
        from safetensors import safe_open

        with safe_open(str(args.init_adapter / "adapter_model.safetensors"), framework="pt") as sf:
            expected_init_keys = set(sf.keys())
        model = PeftModel.from_pretrained(
            base, str(args.init_adapter), adapter_name="default", is_trainable=True
        )
        attached_init_keys = set(peft.get_peft_model_state_dict(model, adapter_name="default"))
        if attached_init_keys != expected_init_keys:
            raise RuntimeError(
                "--init-adapter attached LoRA modules disagree with adapter_model.safetensors keys "
                f"(extra={sorted(attached_init_keys - expected_init_keys)[:5]}, "
                f"missing={sorted(expected_init_keys - attached_init_keys)[:5]})"
            )
        model.load_adapter(str(args.init_adapter), adapter_name="ref", is_trainable=False)
        model.set_adapter("default")
        peft_cfg = model.peft_config["default"]
        lora_rank = int(getattr(peft_cfg, "r", args.lora_rank))
        lora_alpha = int(getattr(peft_cfg, "lora_alpha", args.lora_alpha))
        target_modules = extract_attached_lora_targets(model, adapter_name="default")
        if extract_attached_lora_targets(model, adapter_name="ref") != target_modules:
            raise RuntimeError("--init-adapter 'ref' targets do not match 'default' targets")
    else:
        lora_preset = (
            family.default_lora_preset if args.lora_targets == "auto" else args.lora_targets
        )
        selected_targets, _ = select_lora_target_modules(
            base,
            preset=lora_preset,
            config=config,
            allow_vision_lora=bool(getattr(args, "allow_vision_lora", False)),
            vision_lora_scope=str(getattr(args, "vision_lora_scope", "merger")),
        )
        expected_targets = sorted(str(t) for t in selected_targets)
        lora_rank = int(args.lora_rank)
        lora_alpha = int(args.lora_alpha)
        model = get_peft_model(
            base,
            LoraConfig(
                r=lora_rank,
                lora_alpha=lora_alpha,
                lora_dropout=0.0,
                target_modules=expected_targets,
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )
        target_modules = extract_attached_lora_targets(model, adapter_name="default")
        if target_modules != expected_targets:
            raise RuntimeError(
                "Attached PEFT LoRA modules disagree with select_lora_target_modules "
                f"(extra={sorted(set(target_modules) - set(expected_targets))[:5]}, "
                f"missing={sorted(set(expected_targets) - set(target_modules))[:5]})"
            )

    if args.gradient_checkpointing:
        assert_zero_lora_dropout(model)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if not trainable:
        raise RuntimeError("No trainable LoRA parameters found")
    allow_vision_lora = bool(getattr(args, "allow_vision_lora", False))
    if any(".ref." in n for n in trainable):
        raise RuntimeError("Ref adapter parameters leaked into trainable set")
    if not allow_vision_lora and any(
        "visual" in n.lower() or "vision" in n.lower() for n in trainable
    ):
        raise RuntimeError("Vision parameters leaked into trainable set")
    if family.name == "inkling2_loop" and not allow_vision_lora:
        bad_targets = [
            t
            for t in target_modules
            if not t.endswith(INKLING_ATTENTION_SUFFIXES)
            or "visual" in t.lower()
            or "vision" in t.lower()
        ]
        if bad_targets:
            raise RuntimeError(
                "Unexpected non-attention or vision LoRA targets on Inkling model: "
                f"{bad_targets[:5]}"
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

    moe_layout = family.build_moe_layout(config)
    r3: CheckpointSafeR3 | None = None
    if effective_r3_mode == "replay":
        r3 = CheckpointSafeR3(
            model,
            router_class_names=family.router_class_names,
            scoring_func=family.r3_scoring_func,
            cast_weights_to_logits_dtype=family.r3_cast_weights_to_logits_dtype,
            norm_topk_prob=family.r3_norm_topk_prob,
            require_routers=True,
        )
        if moe_layout is None or r3.router_count != moe_layout.num_moe_layers:
            r3.remove()
            raise RuntimeError(
                f"R3 router count ({r3.router_count}) disagrees with {family.name!r} "
                f"MoERoutingLayout.num_moe_layers "
                f"({moe_layout.num_moe_layers if moe_layout is not None else None})"
            )

    run_identity = build_training_identity(
        args,
        curriculum_sha256=curriculum_sha256,
        ref_mode=ref_mode,
        init_adapter_sha256=init_adapter_sha256,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        model_family=family.name,
        effective_r3_mode=effective_r3_mode,
    )

    expected_eval_id = getattr(args, "expected_evaluator_identity", None)
    identity_box: dict[str, Any] = {"evaluator_identity": expected_eval_id}
    parent_run: dict[str, Any] | None = None

    if args.resume is not None:
        restored = load_vllm_grpo_checkpoint(
            args.resume,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            expected_identity=run_identity,
            family=family,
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
        hf_v0 = save_named_hf_adapter(model, staging_dir / "hf_v000000", adapter_name="default")
        vllm_v0 = staging_dir / "vllm_v000000"
        export_vllm_adapter(
            hf_v0, vllm_v0, family, overwrite=True, allow_vision_lora=allow_vision_lora
        )
        verify_vllm_adapter_export(
            vllm_v0, family, expected_hf_dir=hf_v0, allow_vision_lora=allow_vision_lora
        )
        active_vllm_dir = vllm_v0

    init_snap = {n: p.detach().float().cpu().clone() for n, p in trainable.items()}
    load_s = time.perf_counter() - t_load0

    vllm_health = wait_for_vllm(
        args.vllm_url, timeout_s=args.vllm_timeout, vllm_pid=args.vllm_pid or None
    )
    validate_vllm_worker_health(vllm_health, family=family, effective_r3_mode=effective_r3_mode)
    reward_backend = build_reward_backend(args)
    tool_client: ToolHTTPClient | None = None
    if int(getattr(args, "max_turns", 1)) > 1:
        eff_tool_url = args.tool_server_url or args.reward_url
        token_env = args.tool_auth_token_env or (
            args.reward_auth_token_env if args.tool_server_url is None else None
        )
        tool_auth_token: str | None = None
        if token_env:
            tool_auth_token = os.environ.get(token_env)
            if not tool_auth_token:
                raise RuntimeError(f"Tool auth token env var {token_env!r} is unset or empty")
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
            "attn_implementation": attn_implementation,
            "resolved_fp8_mode": resolved_fp8_mode,
            "image_processor_kwargs": img_proc_kwargs,
            "staging_keep_last": args.staging_keep_last,
            "load_seconds": round(load_s, 2),
            "resumed_from": str(args.resume) if args.resume else None,
            "vllm_health": vllm_health,
            "wandb_enabled": wb.enabled,
        },
    )
    atomic_write_json(
        output_dir / "run.json",
        {
            "run_name": args.run_name,
            "workflow": run_identity["workflow"],
            "wandb_enabled": wb.enabled,
            "wandb_project": args.wandb_project,
            "wandb_entity": args.wandb_entity,
            "wandb_run": wb.run_info,
            "wandb_disabled_reason": wb.disabled_reason,
            "run_id": wb.run_info["id"] if wb.run_info else None,
            "url": wb.run_info["url"] if wb.run_info else None,
        },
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

    def get_encoded_prompt(row: Mapping[str, Any]) -> dict[str, Any]:
        tid = str(row.get("id") or row["task_id"])
        if tid not in prompt_cache:
            raw_img_paths = extract_row_image_paths(row, data_dir=args.data_dir)
            has_img = bool(raw_img_paths)
            if has_img and not has_vision_config:
                raise ValueError(
                    f"Row {tid!r} includes an image, but model config has no vision_config"
                )
            resolved_img_paths: list[Path] = [
                (p if p.is_absolute() else (args.data_dir / p)).resolve(strict=True)
                for p in raw_img_paths
            ]
            row_sys_prompt = extract_row_system_prompt(row, row_id=tid)
            row_tool_decls = extract_row_tool_declarations(row, row_id=tid)
            hf_prompt, vllm_prompt = build_family_hf_prompt_for_rl(
                family,
                processor=processor,
                user_prompt=str(row["prompt"]),
                include_image=has_img,
                image_count=len(resolved_img_paths),
                reasoning_effort=args.reasoning_effort,
                enable_thinking=args.enable_thinking,
                system_prompt=row_sys_prompt,
                tool_declarations=row_tool_decls,
            )
            pil_images: list[Any] = []
            if has_img:
                from PIL import Image

                for img_path in resolved_img_paths:
                    with Image.open(img_path) as im:
                        pil_images.append(im.convert("RGB"))

            if family.name == "qwen4_moe" and is_native_qwen4_processor(processor):
                q4_messages: list[dict[str, Any]] = []
                if row_sys_prompt is not None:
                    q4_messages.append({"role": "system", "content": row_sys_prompt})
                if has_img:
                    q4_content: Any = [
                        *({"type": "image"} for _ in resolved_img_paths),
                        {"type": "text", "text": str(row["prompt"])},
                    ]
                else:
                    q4_content = str(row["prompt"])
                q4_messages.append({"role": "user", "content": q4_content})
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
                        "attention_mask": torch.ones((1, len(unexpanded_ids)), dtype=torch.long),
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
            img_path_strs = [str(p) for p in resolved_img_paths]
            raw_meta = row.get("metadata")
            cand_meta: dict[str, Any] = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
            for extra_key in ("ground_truth", "tests", "entry_point", "dataset"):
                if extra_key in row and row[extra_key] is not None and extra_key not in cand_meta:
                    cand_meta[extra_key] = row[extra_key]
            prompt_cache[tid] = {
                "id": tid,
                "level": row.get("level"),
                "prompt_text": str(row["prompt"]),
                "system_prompt": row_sys_prompt,
                "tool_declarations": row_tool_decls,
                "metadata": cand_meta or None,
                "vllm_prompt": vllm_prompt,
                "prefilled_open": (
                    vllm_prompt.rstrip().endswith("<think>")
                    if family.thinking_style == "xml_think"
                    else None
                ),
                "image_path": img_path_strs[0] if img_path_strs else None,
                "image_paths": img_path_strs,
                "image_token_id": getattr(config, "image_token_id", family.image_pad_token_id),
                "video_token_id": getattr(config, "video_token_id", family.video_pad_token_id),
                "batch": batch,
                "prompt_ids": batch["input_ids"][0].tolist(),
                "tokens": int(batch["input_ids"].shape[1]),
            }
        return prompt_cache[tid]

    stop_requested = False
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_sigterm(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, _on_sigterm)

    metrics_path = output_dir / "grpo_metrics.jsonl"
    history: list[dict[str, Any]] = []
    saved_ckpts: list[dict[str, Any]] = []
    consecutive_control_faults = 0
    probe_report: dict[str, Any] | None = None
    vllm_v0_path = active_vllm_dir
    last_loaded_vllm_dir: Path | None = None
    t_run0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    start_global_step = int(cursor_state["global_step"])
    target_end_step = (
        min(args.steps, start_global_step + args.stop_after)
        if args.stop_after is not None
        else args.steps
    )
    fixed_batch_denom = args.batch_tasks * args.group_size

    try:
        for global_step in range(start_global_step + 1, target_end_step + 1):
            if stop_requested:
                break
            t_step0 = time.perf_counter()
            step_rows = select_step_rows(
                curriculum_rows,
                cursor_state=cursor_state,
                batch_tasks=args.batch_tasks,
                seed=args.seed,
            )
            step_prompts = [get_encoded_prompt(r) for r in step_rows]
            step_ipc_dir = ipc_dir / f"step_{global_step:06d}"

            # 1. Rollout vLLM worker call with exact prompt token-ID alignment verification
            if int(getattr(args, "max_turns", 1)) > 1:

                def _tokenize_tool_text(text: str) -> list[int]:
                    tok = getattr(processor, "tokenizer", processor)
                    if hasattr(tok, "tokenize_segment") and callable(tok.tokenize_segment):
                        return [int(x) for x in tok.tokenize_segment(text, allow_special=True)]
                    encoded = tok(text, add_special_tokens=False)
                    ids = encoded["input_ids"]
                    if ids and isinstance(ids[0], list):
                        ids = ids[0]
                    return [int(x) for x in ids]

                vllm_resp = run_multiturn_rollout_step(
                    generate_fn=lambda req_body: http_json(
                        f"{args.vllm_url.rstrip('/')}/generate",
                        req_body,
                        timeout=args.vllm_timeout,
                    ),
                    tool_executor=tool_client,
                    tokenize_fn=_tokenize_tool_text,
                    global_step=global_step,
                    policy_version=cursor_state["policy_version"],
                    active_vllm_dir=active_vllm_dir,
                    step_prompts=step_prompts,
                    reasoning_effort=args.reasoning_effort,
                    group_size=args.group_size,
                    seed=args.seed,
                    r3_mode=effective_r3_mode,
                    step_ipc_dir=step_ipc_dir,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    max_tokens=args.max_tokens,
                    max_length=args.max_length,
                    max_turns=int(args.max_turns),
                    family=family,
                    enable_thinking=args.enable_thinking,
                    processor=processor,
                )
            else:
                vllm_req = build_vllm_rollout_request(
                    global_step=global_step,
                    policy_version=cursor_state["policy_version"],
                    active_vllm_dir=active_vllm_dir,
                    step_prompts=step_prompts,
                    reasoning_effort=args.reasoning_effort,
                    group_size=args.group_size,
                    seed=args.seed,
                    r3_mode=effective_r3_mode,
                    step_ipc_dir=step_ipc_dir,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    max_tokens=args.max_tokens,
                    family=family,
                    enable_thinking=args.enable_thinking,
                )
                vllm_resp = http_json(
                    f"{args.vllm_url.rstrip('/')}/generate", vllm_req, timeout=args.vllm_timeout
                )
            t_roll = float(vllm_resp["elapsed_seconds"])
            last_loaded_vllm_dir = active_vllm_dir
            protected_after_rollout: set[Path] = {active_vllm_dir}
            if args.sanity_probe and int(cursor_state["policy_version"]) < 1:
                protected_after_rollout.add(vllm_v0_path)
            prune_staging_adapters(
                staging_dir,
                keep_last=args.staging_keep_last,
                protected=protected_after_rollout,
            )

            # 2. Canonical reward scoring (never routing truncated prose; abort-never-zero)
            t_sc0 = time.perf_counter()
            scored_pack = _collect_valid_step_items(
                step_prompts=step_prompts,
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

            # 3. Trainer HF BF16 backward + optimizer + scheduler step under fixed B * G denominator
            cur_lr = float(optimizer.param_groups[0]["lr"])
            t_bwd0 = time.perf_counter()
            bwd_res = backward_and_step_batch(
                model=model,
                trainable=trainable,
                optimizer=optimizer,
                scheduler=scheduler,
                valid_items=scored_pack["valid_items"],
                batch_denom=fixed_batch_denom,
                ref_mode=ref_mode,
                r3=r3,
                r3_mode=effective_r3_mode,
                tis_mode=args.tis_mode,
                tis_cap=args.tis_cap,
                clip_epsilon=args.clip_epsilon,
                kl_coef=args.kl_coef,
                temperature=args.temperature,
                token_norm=args.resolved_token_norm,
                max_tokens=args.max_tokens,
                max_grad_norm=args.max_grad_norm,
                off_policy_cfg=off_policy_cfg,
                parity_gate=args.parity_gate,
                gradient_checkpointing=args.gradient_checkpointing,
                global_step=global_step,
                nonzero_var_groups=scored_pack["nonzero_var_groups"],
                moe_layout=moe_layout,
                processor=processor,
                sanity_check_train_eval=(
                    args.sanity_probe and global_step == start_global_step + 1
                ),
            )
            t_bwd = time.perf_counter() - t_bwd0

            if bwd_res["updated"]:
                cursor_state["policy_version"] += 1
                cursor_state["optimizer_steps"] += 1
                pv = cursor_state["policy_version"]
                hf_cur = save_named_hf_adapter(
                    model, staging_dir / f"hf_v{pv:06d}", adapter_name="default"
                )
                vllm_cur = staging_dir / f"vllm_v{pv:06d}"
                export_vllm_adapter(
                    hf_cur, vllm_cur, family, overwrite=True, allow_vision_lora=allow_vision_lora
                )
                verify_vllm_adapter_export(
                    vllm_cur, family, expected_hf_dir=hf_cur, allow_vision_lora=allow_vision_lora
                )
                active_vllm_dir = vllm_cur

                if args.sanity_probe and pv == 1:
                    probe_report = http_json(
                        f"{args.vllm_url.rstrip('/')}/probe",
                        {
                            "prompt": step_prompts[0].get("vllm_prompt"),
                            "prompt_text": step_prompts[0]["prompt_text"],
                            "image_path": step_prompts[0]["image_path"],
                            "reasoning_effort": args.reasoning_effort,
                            "enable_thinking": args.enable_thinking,
                            "max_tokens": 32,
                            "adapter_a": {
                                "name": "policy-v000000",
                                "int_id": 1,
                                "dir": str(vllm_v0_path),
                            },
                            "adapter_b": {
                                "name": "policy-v000001",
                                "int_id": 2,
                                "dir": str(vllm_cur),
                            },
                        },
                        timeout=120.0,
                    )
                    if not probe_report.get("logprobs_changed"):
                        raise RuntimeError(
                            f"Hot LoRA reload did not change vLLM logprobs: {probe_report}"
                        )

                protected_after_export: set[Path] = {active_vllm_dir}
                if last_loaded_vllm_dir is not None:
                    protected_after_export.add(last_loaded_vllm_dir)
                prune_staging_adapters(
                    staging_dir,
                    keep_last=args.staging_keep_last,
                    protected=protected_after_export,
                )

            cursor_state["global_step"] = global_step
            cursor_state["evaluator_identity"] = identity_box["evaluator_identity"]
            cursor_state["wandb_run"] = wb.run_info
            cursor_state["parent_run"] = parent_run

            shutil.rmtree(step_ipc_dir, ignore_errors=True)

            # 4. Atomic full-state step-boundary checkpointing
            ckpt_saved = None
            is_boundary = (
                global_step % args.save_every == 0
                or global_step == target_end_step
                or stop_requested
            )
            if is_boundary:
                ckpt_dir, ckpt_meta = save_vllm_grpo_checkpoint(
                    checkpoints_dir / f"step-{global_step:06d}",
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    state=cursor_state,
                    identity=run_identity,
                    family=family,
                    allow_vision_lora=allow_vision_lora,
                )
                atomic_write_json(output_dir / "checkpoint-latest.json", ckpt_meta)
                ckpt_saved = ckpt_meta
                saved_ckpts.append(ckpt_meta)

            tot_c = max(scored_pack["total_cands"], 1)
            val_g = max(scored_pack["valid_groups"], 1)
            step_rec = {
                "step": global_step,
                "policy_version_after": cursor_state["policy_version"],
                "optimizer_steps": cursor_state["optimizer_steps"],
                "updated": bwd_res["updated"],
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
                "pg_loss": round(bwd_res["pg_loss"], 6),
                "kl_ref_k3": round(bwd_res["kl_ref_k3"], 6),
                "kl_ref_loss": round(bwd_res["kl_ref_loss"], 6),
                "beh_learner_k3_kl": round(bwd_res["beh_learner_k3_kl"], 6),
                "beh_mean_abs_err": round(bwd_res["beh_mean_abs_err"], 5),
                "beh_max_abs_err": round(bwd_res["beh_max_abs_err"], 5),
                "tis_clipped_fraction": round(bwd_res["tis_clipped_fraction"], 5),
                "parity_passed": bwd_res["parity_passed"],
                "router_flips_prevented": bwd_res["router_flips_prevented"],
                "router_total_slots": bwd_res["router_total_slots"],
                "router_flip_rate": round(
                    bwd_res["router_flips_prevented"] / max(bwd_res["router_total_slots"], 1), 4
                ),
                "grad_norm": round(bwd_res["grad_norm"], 5),
                "step_delta_l2": round(bwd_res["step_delta_l2"], 6),
                "train_vs_eval_max_diff": bwd_res["train_vs_eval_max_diff"],
                "rollout_s": round(t_roll, 1),
                "score_s": round(t_score, 1),
                "backward_s": round(t_bwd, 1),
                "step_total_s": round(time.perf_counter() - t_step0, 1),
                "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                "vllm_tok_per_s": vllm_resp["throughput_tok_per_s"],
                "ckpt_saved": ckpt_saved["path"] if ckpt_saved else None,
                "tasks": scored_pack["task_summaries"],
            }
            history.append(step_rec)
            append_jsonl(metrics_path, step_rec)
            wb.log(
                {**step_rec, **{f"metric/{k}": v for k, v in scored_pack["mean_metrics"].items()}},
                step=global_step,
            )
            if stop_requested:
                break
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        if r3 is not None:
            r3.remove()
        if args.signal_exit_on_done and hasattr(reward_backend, "signal_exit"):
            reward_backend.signal_exit()
        reward_backend.close()
        wb.finish()
        try:
            http_json(f"{args.vllm_url.rstrip('/')}/shutdown", {}, timeout=10.0)
        except Exception:  # noqa: BLE001
            pass

    total_delta_l2 = math.sqrt(
        sum(
            float((p.detach().float().cpu() - init_snap[n]).double().square().sum().item())
            for n, p in trainable.items()
        )
    )
    final_hf = save_named_hf_adapter(model, output_dir / "adapter", adapter_name="default")
    final_vllm = output_dir / "adapter-vllm"
    export_vllm_adapter(
        final_hf, final_vllm, family, overwrite=True, allow_vision_lora=allow_vision_lora
    )
    verify_vllm_adapter_export(
        final_vllm, family, expected_hf_dir=final_hf, allow_vision_lora=allow_vision_lora
    )

    summary_metric_sums: dict[str, float] = {}
    summary_metric_counts: dict[str, int] = {}
    for step_item in history:
        for m_key, m_val in (step_item.get("mean_metrics") or {}).items():
            summary_metric_sums[m_key] = summary_metric_sums.get(m_key, 0.0) + float(m_val)
            summary_metric_counts[m_key] = summary_metric_counts.get(m_key, 0) + 1

    summary = {
        "status": "checkpointed" if cursor_state["global_step"] < args.steps else "passed",
        "workflow": run_identity["workflow"],
        "model_family": family.name,
        "ref_mode": ref_mode,
        "advantage_norm": args.advantage_norm,
        "token_norm": args.resolved_token_norm,
        "r3_mode": effective_r3_mode,
        "tis_mode": args.tis_mode,
        "staging_keep_last": args.staging_keep_last,
        "steps_completed": len(history),
        "global_step": cursor_state["global_step"],
        "policy_version": cursor_state["policy_version"],
        "optimizer_steps": cursor_state["optimizer_steps"],
        "total_delta_l2_from_session_start": round(total_delta_l2, 6),
        "mean_reward": round(sum(h["mean_reward"] for h in history) / max(len(history), 1), 5),
        "mean_pass_rate": round(sum(h["pass_rate"] for h in history) / max(len(history), 1), 4),
        "mean_metrics": {
            k: round(summary_metric_sums[k] / summary_metric_counts[k], 5)
            for k in sorted(summary_metric_sums)
            if summary_metric_counts[k] > 0
        },
        "mean_valid_rate": round(sum(h["valid_rate"] for h in history) / max(len(history), 1), 4),
        "mean_truncation_rate": round(
            sum(h["truncation_rate"] for h in history) / max(len(history), 1), 4
        ),
        "hot_reload_probe": probe_report,
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        "total_seconds": round(time.perf_counter() - t_run0, 1),
        "checkpoints": saved_ckpts,
        "evaluator_identity": identity_box["evaluator_identity"],
    }
    atomic_write_json(output_dir / "grpo_summary.json", summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    args = arguments(argv)
    summary = experiment(args)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
