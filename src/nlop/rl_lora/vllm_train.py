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
import concurrent.futures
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
import threading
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
    ParsedToolCall,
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
    tokenize_qwen4_tool_observation,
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
from nlop.rl_lora.loss import (
    apply_truncated_failure_masking,  # noqa: F401
    cispo_sequence_loss,
    cispo_sequence_loss_reference,  # noqa: F401
    compute_dapo_group_advantages,
    compute_sign_balanced_denominators,
)
from nlop.rl_lora.r3 import CheckpointSafeR3, assert_zero_lora_dropout
from nlop.rl_lora.vllm_backend import (
    INKLING2_MINI_LAYOUT,
    MoERoutingLayout,
    OffPolicyCorrectionConfig,
    verify_prompt_token_alignment,
    vllm_routed_experts_to_r3_snapshot,
)
from nlop.rl_lora.vllm_backend import (
    cross_engine_parity_diagnostics as _base_cross_engine_parity_diagnostics,
)
from nlop.rl_lora.vllm_backend import (
    normalize_reasoning_effort as normalize_vllm_effort,
)
from nlop.telemetry import OptionalWandbLogger, append_jsonl, atomic_write_json, rename_exclusive

CHECKPOINT_SCHEMA_VERSION = 1
CHECKPOINT_KIND = "nlop.online-grpo-step-boundary"
LOSS_MODES = ("dr_grpo", "cispo")
ADVANTAGE_NORM_MODES = ("dr_grpo", "group_std")
TOKEN_NORM_MODES = ("auto", "fixed_budget", "seq_mean", "global_active")
R3_MODES = ("replay", "off")
TIS_MODES = ("clipped", "off")
REWARD_BACKENDS = ("http", "spool", "in_process")
PARITY_GATE_MODES = ("fail", "warn")
CONTROL_FAULT_MODES = ("abort", "exclude")
INFRA_FAULT_STATUSES = frozenset({"challenge_build_failed", "runtime_error", "sandbox_error"})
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


def normalize_vllm_urls(vllm_url: str, vllm_urls: Sequence[str] | str | None = None) -> list[str]:
    """Normalize single ``--vllm-url`` or multi-endpoint ``--vllm-urls`` into valid URLs."""
    raw_items: list[str] = []
    if vllm_urls is None:
        raw_items = [str(vllm_url)]
    elif isinstance(vllm_urls, str):
        raw_items = [part.strip() for part in vllm_urls.split(",")]
    else:
        for entry in vllm_urls:
            for part in str(entry).split(","):
                raw_items.append(part.strip())
    urls: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        cleaned = item.strip().rstrip("/")
        if cleaned.endswith("/v1"):
            cleaned = cleaned[:-3].rstrip("/")
        if not cleaned:
            continue
        parsed = urllib.parse.urlparse(cleaned)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Invalid vLLM worker URL: {item!r}")
        if cleaned not in seen:
            seen.add(cleaned)
            urls.append(cleaned)
    if not urls:
        raise ValueError("At least one valid vLLM worker URL is required")
    return urls


def cross_engine_parity_diagnostics(
    behavior_logprobs: Sequence[float],
    learner_logprobs: Sequence[float],
    config: OffPolicyCorrectionConfig | None = None,
    *,
    mask: Sequence[int | float | bool] | None = None,
    rollout_policy_version: int | None = None,
    train_policy_version: int | None = None,
    async_prefetch: bool = False,
) -> dict[str, Any]:
    """Cross-engine parity check with optional 1-step-stale ``--async-prefetch`` lag tolerance.

    Always fails fast on NaN/Inf, length/token mismatches, ratio overflow (``> exp(80)``),
    or version lag exceeding ``1`` (when ``async_prefetch=True``) or ``0`` (when ``False``).
    When ``async_prefetch=True`` and ``0 <= train_policy_version - rollout_policy_version <= 1``
    (specifically lag == 1), soft off-policy drift thresholds are tolerated while preserving
    all diagnostic metrics and fail-fast overflow/corrupt guards.
    """
    diag = _base_cross_engine_parity_diagnostics(
        behavior_logprobs, learner_logprobs, config, mask=mask
    )
    lag: int | None = None
    lag_tolerated = False
    failures = list(diag["failure_reasons"])
    tolerated: list[str] = []

    if rollout_policy_version is not None and train_policy_version is not None:
        r_ver = int(rollout_policy_version)
        t_ver = int(train_policy_version)
        lag = t_ver - r_ver
        abs_lag = abs(lag)
        if lag < 0:
            failures.append(
                f"rollout_policy_version ({r_ver}) exceeds train_policy_version ({t_ver})"
            )
        elif async_prefetch:
            if abs_lag > 1:
                failures.append(
                    f"policy version lag {abs_lag} ({r_ver} -> {t_ver}) exceeds async_prefetch limit 1"
                )
            elif abs_lag == 1:
                overflow_failures = [r for r in failures if "overflowed" in r]
                soft_failures = [r for r in failures if "overflowed" not in r]
                if not overflow_failures and soft_failures:
                    tolerated = soft_failures
                    failures = []
                    lag_tolerated = True
        elif abs_lag > 0:
            failures.append(
                f"policy version lag {abs_lag} ({r_ver} -> {t_ver}) not allowed without async_prefetch"
            )

    return {
        **diag,
        "rollout_policy_version": rollout_policy_version,
        "train_policy_version": train_policy_version,
        "policy_version_lag": lag,
        "lag_tolerated": lag_tolerated,
        "tolerated_failures": tolerated,
        "failure_reasons": failures,
        "passed": not failures,
    }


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
    parser.add_argument(
        "--vllm-urls",
        nargs="+",
        default=None,
        help="Optional list of rollout vLLM worker URLs for least-inflight routing & broadcast.",
    )
    parser.add_argument("--vllm-pid", type=int, default=0)
    parser.add_argument("--vllm-timeout", type=float, default=600.0)
    parser.add_argument(
        "--rollout-concurrency",
        type=int,
        default=2,
        help="Maximum concurrent per-rollout trajectory workers.",
    )
    parser.add_argument(
        "--async-prefetch",
        action="store_true",
        default=False,
        help="Enable 1-step-stale double-buffered rollout prefetch overlapped with training.",
    )
    parser.add_argument(
        "--straggler-cutoff",
        type=float,
        default=1.0,
        help="Group-completion fraction (0, 1] after which remaining straggler rollouts are cancelled.",
    )
    parser.add_argument(
        "--straggler-grace-seconds",
        type=float,
        default=0.0,
        help="Optional grace window in seconds after --straggler-cutoff is reached.",
    )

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
    parser.add_argument("--compaction-window-tokens", type=int, default=32768)
    parser.add_argument("--compact-at-tokens", type=int, default=None)
    parser.add_argument("--max-segments", type=int, default=1)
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
        help="fixed_budget (1/max_tokens), seq_mean (1/|y_i|), global_active, or auto.",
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
    parser.add_argument(
        "--max-consecutive-identical-tool-calls",
        type=int,
        default=2,
        help=(
            "Cap consecutive identical (tool_name, canonical_args) tool invocations per rollout "
            "(default 2; 0 disables)."
        ),
    )
    parser.add_argument(
        "--max-images-per-rollout",
        type=int,
        default=None,
        help="Optional bounded cap on total images (initial + tool observations) per rollout.",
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
        ("compaction_window_tokens", 128, 262144),
        ("max_segments", 1, 32),
        ("max_resample_rounds", 0, 16),
        ("min_mixed_groups", 1, 128),
        ("overlong_buffer_tokens", 0, 262144),
        ("rollout_concurrency", 1, 512),
        ("lora_rank", 1, 512),
        ("save_every", 1, 100_000),
        ("max_turns", 1, 64),
        ("seed", 0, 2**63 - 1),
    ):
        val = getattr(args, name)
        if not low <= val <= high:
            parser.error(f"--{name.replace('_', '-')} must be in {low}..{high}")

    if (
        args.compact_at_tokens is not None
        and not 1 <= args.compact_at_tokens <= args.compaction_window_tokens
    ):
        parser.error("--compact-at-tokens must be in 1..--compaction-window-tokens")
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
        ("straggler_cutoff", 0.0, 1.0, False),
        ("straggler_grace_seconds", 0.0, 3600.0, True),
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
    if args.max_consecutive_identical_tool_calls < 0:
        parser.error("--max-consecutive-identical-tool-calls must be >= 0")
    if args.max_images_per_rollout is not None and args.max_images_per_rollout < 1:
        parser.error("--max-images-per-rollout must be >= 1")

    try:
        args.resolved_vllm_urls = normalize_vllm_urls(args.vllm_url, args.vllm_urls)
    except ValueError as exc:
        parser.error(str(exc))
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

    raw_effort_str = str(args.reasoning_effort).strip().lower()
    if args.model_family == "qwen4_moe" or raw_effort_str == "off":
        try:
            if (
                args.model_family == "qwen4_moe"
                and not args._reasoning_effort_explicit
                and args.enable_thinking is not False
            ):
                args.reasoning_effort = "high"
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
    global_active_tokens: float | None = None,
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
          * ``global_active`` (multi-turn global normalization): ``token_denom = global_active_tokens``
      - Batch denominator is ALWAYS fixed ``batch_denom = B * G`` (never ``n_active``).
    """
    if tis_mode not in TIS_MODES:
        raise ValueError(f"Unsupported tis_mode: {tis_mode!r}")
    if token_norm not in ("fixed_budget", "seq_mean", "global_active"):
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
    if token_norm == "global_active":
        token_denom = (
            float(global_active_tokens)
            if (global_active_tokens is not None and float(global_active_tokens) > 0.0)
            else float(n_active)
        )
    elif token_norm == "fixed_budget":
        token_denom = float(max_tokens)
    else:
        token_denom = float(n_active)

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
    global_active_tokens: float | None = None,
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
    if token_norm not in ("fixed_budget", "seq_mean", "global_active"):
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
    if token_norm == "global_active":
        token_denom = (
            float(global_active_tokens)
            if (global_active_tokens is not None and float(global_active_tokens) > 0.0)
            else n_active
        )
    elif token_norm == "fixed_budget":
        token_denom = float(max_tokens)
    else:
        token_denom = n_active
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
            final_source = c.get("final_source")
            if isinstance(final_source, str):
                meta_dict["final_source"] = final_source
            comp_str = str(c.get("final_text") or c.get("completion") or c.get("code") or "")
            if not comp_str.strip() and isinstance(final_source, str) and final_source.strip():
                comp_str = final_source
            reward_cands.append(
                RewardCandidate(
                    candidate_id=str(c["candidate_id"]),
                    completion=comp_str,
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
    """Loopback-guarded pure-stdlib HTTP JSON client for ``POST /execute_tool`` and sessions."""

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

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.auth_token:
            headers["Authorization"] = f"Bearer {self.auth_token}"
        return headers

    def _post_raw(
        self,
        url: str,
        headers: dict[str, str],
        body: bytes,
        timeout: float | None = None,
    ) -> tuple[int, bytes]:
        req_timeout = self.timeout if timeout is None else float(timeout)
        if self._transport is not None:
            return self._transport("POST", url, headers, body, req_timeout)
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=req_timeout) as resp:
                return int(resp.status), resp.read()
        except urllib.error.HTTPError as exc:
            payload = exc.read() if exc.fp is not None else b""
            return int(exc.code), payload
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RewardMeasurementFault(
                "tool", f"Tool server transport error for POST {url}: {exc}"
            ) from exc

    def open_session(
        self,
        *,
        task_id: str,
        session_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> str | None:
        """Open a per-rollout tool session via ``POST /open_session`` (returns None if 404)."""
        req_payload: dict[str, Any] = {"task_id": str(task_id)}
        if session_id is not None:
            req_payload["session_id"] = str(session_id)
        if metadata is not None:
            req_payload["metadata"] = dict(metadata)
        body = json.dumps(req_payload, sort_keys=True, allow_nan=False).encode("utf-8")
        url = f"{self.base_url}/open_session"
        status, raw = self._post_raw(url, self._headers(), body)
        if status == 404:
            return None
        if status < 200 or status >= 300:
            snippet = raw.decode("utf-8", errors="replace")[:500]
            raise RewardMeasurementFault(
                "tool",
                f"Tool server POST {url} failed with HTTP {status}: {snippet}",
                http_status=status,
            )
        parsed = parse_strict_json(raw)
        if not isinstance(parsed, Mapping) or not parsed.get("session_id"):
            raise RewardMeasurementFault("tool", "open_session response missing session_id")
        return str(parsed["session_id"])

    def close_session(self, session_id: str) -> dict[str, Any] | None:
        """Close a per-rollout tool session via ``POST /close_session`` (returns None if 404)."""
        if not isinstance(session_id, str) or not session_id.strip():
            return None
        body = json.dumps(
            {"session_id": session_id.strip()}, sort_keys=True, allow_nan=False
        ).encode("utf-8")
        url = f"{self.base_url}/close_session"
        status, raw = self._post_raw(
            url, self._headers(), body, timeout=min(float(self.timeout), 5.0)
        )
        if status == 404:
            return None
        if status < 200 or status >= 300:
            snippet = raw.decode("utf-8", errors="replace")[:500]
            raise RewardMeasurementFault(
                "tool",
                f"Tool server POST {url} failed with HTTP {status}: {snippet}",
                http_status=status,
            )
        parsed = parse_strict_json(raw)
        return dict(parsed) if isinstance(parsed, Mapping) else {"ok": True}

    def execute_tool(
        self,
        *,
        tool_name: str,
        args: Mapping[str, Any],
        task_id: str,
        turn: int,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        payload = normalize_tool_request(
            {
                "tool_name": tool_name,
                "args": dict(args),
                "task_id": task_id,
                "turn": int(turn),
            }
        )
        if session_id is not None:
            payload["session_id"] = str(session_id)
        body = json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")
        url = f"{self.base_url}/execute_tool"
        status, raw = self._post_raw(url, self._headers(), body)
        if status < 200 or status >= 300:
            snippet = raw.decode("utf-8", errors="replace")[:500]
            raise RewardMeasurementFault(
                "tool",
                f"Tool server POST {url} failed with HTTP {status}: {snippet}",
                http_status=status,
            )
        parsed = parse_strict_json(raw)
        return normalize_tool_response(parsed)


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


def _canonical_tool_call_signature(
    tool_name: str,
    args: Mapping[str, Any] | None,
    *,
    valid_json: bool = True,
    raw_args: str = "",
) -> tuple[str, str, bool]:
    name = str(tool_name).strip()
    if valid_json:
        try:
            canon = json.dumps(
                dict(args or {}),
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
        except (TypeError, ValueError):
            canon = str(args)
    else:
        canon = str(raw_args).strip()
    return (name, canon, bool(valid_json))


def _bounded_tool_fault_response(
    exc: BaseException, *, max_error_chars: int = 1000
) -> dict[str, Any]:
    err_msg = str(exc)
    if len(err_msg) > max_error_chars:
        err_msg = err_msg[:max_error_chars] + "..."
    return {
        "ok": False,
        "output": json.dumps({"ok": False, "error": err_msg}, ensure_ascii=False),
        "done": False,
    }


def _restore_missing_stop_token_text(
    raw_text: str, tok_ids: Sequence[int], adapter: ModelFamilyAdapter
) -> str:
    if (
        tok_ids
        and adapter.stop_token_ids
        and int(tok_ids[-1]) == int(adapter.stop_token_ids[0])
        and adapter.raw_completion_eos_token
        and not raw_text.endswith(adapter.raw_completion_eos_token)
    ):
        return raw_text + adapter.raw_completion_eos_token
    return raw_text


def _validate_inkling_tool_call_envelope(
    call: ParsedToolCall, adapter: ModelFamilyAdapter
) -> ParsedToolCall:
    if not adapter.is_inkling or not call.complete or not call.valid_json:
        return call
    if call.args == {"text": call.raw_args}:
        return call
    try:
        decoded = json.loads(call.raw_args)
    except (ValueError, TypeError, RecursionError):
        return call
    if not isinstance(decoded, dict):
        return call
    keys = list(decoded.keys())
    if "args" in decoded and set(keys) <= {"name", "args"}:
        name_val = decoded.get("name")
        if (
            "name" not in decoded
            or not keys
            or keys[0] != "name"
            or not isinstance(name_val, str)
            or name_val.strip() != call.name
        ):
            return ParsedToolCall(
                name=call.name,
                args={},
                raw_args=call.raw_args,
                valid_json=False,
                complete=call.complete,
                parse_error="Inkling tool JSON envelope must start with '\"name\"' before '\"args\"'",
            )
    return call


def _callable_accepts_kwarg(fn: Any, kwarg: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == kwarg:
            return True
    return False


def _invoke_tool_callback(
    tool_executor: Any,
    *,
    tool_name: str,
    args: Mapping[str, Any],
    task_id: str,
    turn: int,
    session_id: str | None = None,
) -> dict[str, Any]:
    if not (
        (hasattr(tool_executor, "execute_tool") and callable(tool_executor.execute_tool))
        or callable(tool_executor)
    ):
        raise TypeError("tool_executor must be callable or expose execute_tool(...)")
    try:
        if hasattr(tool_executor, "execute_tool") and callable(tool_executor.execute_tool):
            fn = tool_executor.execute_tool
        else:
            fn = tool_executor
        kwargs: dict[str, Any] = {
            "tool_name": tool_name,
            "args": args,
            "task_id": task_id,
            "turn": turn,
        }
        if session_id is not None and _callable_accepts_kwarg(fn, "session_id"):
            kwargs["session_id"] = session_id
        raw = fn(**kwargs)
        return normalize_tool_response(raw)
    except (RewardMeasurementFault, TimeoutError) as exc:
        return _bounded_tool_fault_response(exc)
    except Exception as exc:
        if "timed out" in str(exc).lower():
            return _bounded_tool_fault_response(exc)
        raise


class VLLMEndpointPool:
    """Thread-safe least-inflight + round-robin router across one or more vLLM endpoints."""

    def __init__(self, endpoints: Sequence[Any]) -> None:
        ep_list = list(endpoints)
        if not ep_list:
            raise ValueError("VLLMEndpointPool requires at least one endpoint")
        self._endpoints = ep_list
        self._inflight = [0] * len(ep_list)
        self._rr = 0
        self._lock = threading.Lock()

    @property
    def endpoints(self) -> list[Any]:
        return list(self._endpoints)

    @property
    def total_inflight(self) -> int:
        with self._lock:
            return sum(self._inflight)

    @property
    def inflight_counts(self) -> list[int]:
        with self._lock:
            return list(self._inflight)

    def acquire(self) -> tuple[int, Any]:
        with self._lock:
            n = len(self._endpoints)
            best_idx = self._rr
            best_load = self._inflight[best_idx]
            for offset in range(1, n):
                cand_idx = (self._rr + offset) % n
                cand_load = self._inflight[cand_idx]
                if cand_load < best_load:
                    best_idx = cand_idx
                    best_load = cand_load
            self._inflight[best_idx] += 1
            self._rr = (best_idx + 1) % n
            return best_idx, self._endpoints[best_idx]

    def release(self, idx: int) -> None:
        with self._lock:
            self._inflight[idx] = max(0, self._inflight[idx] - 1)

    @contextlib.contextmanager
    def lease(self):
        idx, endpoint = self.acquire()
        try:
            yield idx, endpoint
        finally:
            self.release(idx)


def assert_safe_lora_hot_reload(*, load_inplace: bool, inflight_rollouts: int) -> None:
    """Forbid ``load_inplace=True`` while asynchronous rollouts are actively in-flight."""
    if bool(load_inplace) and int(inflight_rollouts) > 0:
        raise RuntimeError(
            "Forbidden load_inplace=True LoRA hot-reload while "
            f"{inflight_rollouts} async rollout(s) are actively in-flight"
        )


def _default_segment_prompt_builder(
    adapter: ModelFamilyAdapter,
    prompt_info: Mapping[str, Any],
    summary_text: str,
    segment_idx: int,
    *,
    reasoning_effort: str,
    enable_thinking: bool | None,
    tokenize_fn: Callable[[str], Sequence[int]],
) -> tuple[str, list[int], list[dict[str, Any]] | None]:
    task_text = str(prompt_info.get("prompt_text") or "")
    combined_user = (
        f"{task_text}\n\n"
        f"[Context Compaction Summary (Segment {segment_idx})]\n"
        f"{summary_text.strip() or 'Continue solving the task from the current verified state.'}"
    )
    img_paths = list(prompt_info.get("image_paths") or [])
    if not img_paths and prompt_info.get("image_path"):
        img_paths = [str(prompt_info["image_path"])]
    vllm_prompt = adapter.build_vllm_prompt(
        combined_user,
        reasoning_effort=reasoning_effort,
        enable_thinking=enable_thinking,
        include_image=bool(img_paths),
        image_count=len(img_paths),
        prefill_direct_text=False,
        system_prompt=prompt_info.get("system_prompt"),
        tool_declarations=prompt_info.get("tool_declarations"),
    )
    prompt_ids = [int(t) for t in tokenize_fn(vllm_prompt)]
    messages: list[dict[str, Any]] = []
    if prompt_info.get("system_prompt") is not None:
        messages.append({"role": "system", "content": str(prompt_info["system_prompt"])})
    messages.append({"role": "user", "content": combined_user})
    return vllm_prompt, prompt_ids, messages


DEFAULT_SANDBOX_TOOLCHAIN = "leanprover/lean4:v4.34.0"


def build_tool_session_metadata(
    prompt_info: Mapping[str, Any],
    *,
    cand_id: str,
    step: int,
    cand_idx: int,
) -> dict[str, Any]:
    """Build ``open_session`` metadata propagating workspace source and toolchain."""
    meta: dict[str, Any] = {
        "candidate_id": str(cand_id),
        "step": int(step),
        "cand_idx": int(cand_idx),
    }
    p_meta = prompt_info.get("metadata")
    p_meta_map: Mapping[str, Any] = p_meta if isinstance(p_meta, Mapping) else {}
    main_lean = (
        prompt_info.get("main_lean")
        or p_meta_map.get("main_lean")
        or prompt_info.get("challenge_source")
        or p_meta_map.get("challenge_source")
        or prompt_info.get("lean_source")
        or p_meta_map.get("lean_source")
    )
    if isinstance(main_lean, str) and main_lean:
        meta["main_lean"] = main_lean
    toolchain = prompt_info.get("lean_toolchain") or p_meta_map.get("lean_toolchain")
    if isinstance(toolchain, str) and toolchain.strip():
        meta["lean_toolchain"] = toolchain.strip()
    elif isinstance(main_lean, str) and main_lean:
        meta["lean_toolchain"] = DEFAULT_SANDBOX_TOOLCHAIN
    for key in ("declaration", "guard", "initial_files"):
        val = prompt_info.get(key) if prompt_info.get(key) is not None else p_meta_map.get(key)
        if val is not None:
            meta[key] = val
    return meta


def _close_session_safe(tool_executor: Any, session_id: str | None) -> dict[str, Any] | None:
    if session_id is None or tool_executor is None:
        return None
    close_fn = getattr(tool_executor, "close_session", None)
    if not callable(close_fn):
        return None
    try:
        raw = close_fn(session_id)
        return dict(raw) if isinstance(raw, Mapping) else None
    except Exception as exc:  # noqa: BLE001
        _LOGGER.warning("Failed to close tool session %s cleanly: %s", session_id, exc)
        return None


def run_async_per_rollout_step(
    *,
    rollout_turn_fn: Callable[[dict[str, Any], int, Any], dict[str, Any]] | None = None,
    generate_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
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
    rollout_concurrency: int = 4,
    straggler_cutoff: float = 1.0,
    straggler_grace_seconds: float = 0.0,
    compaction_window_tokens: int = 32768,
    compact_at_tokens: int | None = None,
    max_segments: int = 1,
    family: ModelFamilyAdapter | str | None = None,
    enable_thinking: bool | None = None,
    processor: Any | None = None,
    encode_tool_obs_fn: Callable[[str, Sequence[str | Path]], Sequence[int]] | None = None,
    render_segment_prompt_fn: Callable[
        [Mapping[str, Any], str, int], tuple[str, Sequence[int], list[dict[str, Any]] | None]
    ]
    | None = None,
    load_routed_fn: Callable[[str], Any] | None = None,
    save_routed_fn: Callable[[str, Any], None] | None = None,
    endpoint_pool: VLLMEndpointPool | None = None,
    vllm_urls: Sequence[str] | None = None,
    max_consecutive_identical_tool_calls: int | None = 2,
    max_images_per_rollout: int | None = None,
) -> dict[str, Any]:
    """Execute independent per-rollout async trajectory workers with compaction & straggler cutoff.

    Each ``(task_idx, cand_idx)`` runs in its own worker:
      1. Opens a tool session (if supported by ``tool_executor``) and always closes it in ``finally:``.
      2. Routes generation turns least-inflight across ``endpoint_pool`` / ``vllm_urls``.
      3. Supports ``max_segments > 1`` compaction state windows with per-segment dynamic
         ``prompt_ids``, per-segment ``merge_multiturn_routed_experts``, and ``assistant_mask=0``
         on summary-generation tokens.
      4. Enforces group-level ``straggler_cutoff`` (e.g. ``0.80``): once ``ceil(cutoff * B)``
         task groups finish (plus optional grace window), cancels remaining straggler rollouts
         and closes their sessions cleanly.
    """
    if max_turns < 1 or max_segments < 1 or rollout_concurrency < 1:
        raise ValueError("max_turns, max_segments, and rollout_concurrency must be >= 1")
    if not (0.0 < straggler_cutoff <= 1.0):
        raise ValueError("straggler_cutoff must be in (0.0, 1.0]")
    if straggler_grace_seconds < 0.0:
        raise ValueError("straggler_grace_seconds must be >= 0.0")
    if rollout_turn_fn is None and generate_fn is None:
        raise ValueError("Provide rollout_turn_fn or generate_fn")
    if (max_turns > 1 or max_segments > 1) and tokenize_fn is None:
        raise ValueError(
            "run_async_per_rollout_step with multi-turn/compaction requires tokenize_fn"
        )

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

    if endpoint_pool is None:
        eps = list(vllm_urls) if vllm_urls else ["default"]
        endpoint_pool = VLLMEndpointPool(eps)

    if rollout_turn_fn is None:
        assert generate_fn is not None

        def _default_rollout_turn(
            req_payload: dict[str, Any], _ep_idx: int, _ep: Any
        ) -> dict[str, Any]:
            resp = generate_fn(req_payload)
            v_task = resp["tasks"][0]
            return {
                "prompt_token_ids": v_task.get("prompt_token_ids"),
                "candidate": v_task["candidates"][0],
                "elapsed_seconds": float(resp.get("elapsed_seconds", 0.0)),
                "output_tokens": int(
                    resp.get(
                        "total_output_tokens", len(v_task["candidates"][0].get("token_ids", []))
                    )
                ),
                "adapter_name": resp.get("adapter_name"),
            }

        rollout_turn_fn = _default_rollout_turn

    eff_window = min(max_length, compaction_window_tokens) if max_segments > 1 else max_length
    if max_segments > 1:
        eff_compact_at = (
            int(compact_at_tokens)
            if compact_at_tokens is not None
            else max(1, int(0.85 * eff_window))
        )
    else:
        eff_compact_at = eff_window

    eff_identical_cap = (
        int(max_consecutive_identical_tool_calls)
        if max_consecutive_identical_tool_calls and max_consecutive_identical_tool_calls > 0
        else None
    )
    think_enabled = adapter.resolve_enable_thinking(
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
    )

    n_tasks = len(step_prompts)
    total_rollouts = n_tasks * group_size
    target_complete_groups = max(1, math.ceil(float(straggler_cutoff) * n_tasks))

    state_lock = threading.Lock()
    group_done_counts = [0] * n_tasks
    completed_groups_set: set[int] = set()
    cutoff_reached_event = threading.Event()
    all_done_event = threading.Event()
    cancel_event = threading.Event()
    active_sessions: dict[tuple[int, int], str] = {}
    closed_sessions: set[str] = set()
    completed_workers = 0

    def _close_session_once(sid: str | None) -> dict[str, Any] | None:
        if sid is None:
            return None
        with state_lock:
            if sid in closed_sessions:
                return None
            closed_sessions.add(sid)
        return _close_session_safe(tool_executor, sid)

    def _finalize_segment_routed(
        seg_routed_segs: Sequence[tuple[int, int, str]],
        seg_init_pids: Sequence[int],
        seg_toks: Sequence[int],
        *,
        cand_id: str,
        t_idx: int,
        c_idx: int,
        seg_idx: int,
        last_cand: Mapping[str, Any],
    ) -> tuple[str | None, Any]:
        routed_path_out: str | None = last_cand.get("routed_experts_path")
        routed_shape_out = last_cand.get("routed_experts_shape")
        if want_routed and len(seg_routed_segs) > 1:
            assert load_routed_fn is not None and save_routed_fn is not None
            loaded_segs = [
                (p_len, g_len, load_routed_fn(r_path)) for p_len, g_len, r_path in seg_routed_segs
            ]
            merged_arr = merge_multiturn_routed_experts(loaded_segs)
            expected_merged_len = len(seg_init_pids) + len(seg_toks) - 1
            actual_merged_len = (
                int(merged_arr.shape[0]) if hasattr(merged_arr, "shape") else len(merged_arr)
            )
            if actual_merged_len != expected_merged_len:
                raise RuntimeError(
                    f"Merged routed_experts length mismatch for {cand_id} seg {seg_idx}: "
                    f"expected {expected_merged_len}, got {actual_merged_len}"
                )
            step_ipc_dir.mkdir(parents=True, exist_ok=True)
            merged_path = (
                step_ipc_dir / f"s{global_step:04d}_t{t_idx}_c{c_idx}_seg{seg_idx}_merged.npy"
            )
            save_routed_fn(str(merged_path), merged_arr)
            for _p_len, _g_len, r_path in seg_routed_segs:
                if r_path and str(r_path) != str(merged_path):
                    with contextlib.suppress(OSError):
                        Path(str(r_path)).unlink(missing_ok=True)
            routed_path_out = str(merged_path)
            routed_shape_out = (
                [int(x) for x in merged_arr.shape]
                if hasattr(merged_arr, "shape")
                else [actual_merged_len]
            )
        elif want_routed and len(seg_routed_segs) == 1:
            expected_merged_len = len(seg_init_pids) + len(seg_toks) - 1
            if (
                isinstance(routed_shape_out, Sequence)
                and not isinstance(routed_shape_out, (str, bytes))
                and len(routed_shape_out) >= 1
            ):
                actual_len = int(routed_shape_out[0])
            else:
                assert load_routed_fn is not None
                arr0 = load_routed_fn(seg_routed_segs[0][2])
                actual_len = int(arr0.shape[0]) if hasattr(arr0, "shape") else len(arr0)
                routed_shape_out = (
                    [int(x) for x in arr0.shape] if hasattr(arr0, "shape") else [actual_len]
                )
            if actual_len != expected_merged_len:
                raise RuntimeError(
                    f"Merged routed_experts length mismatch for {cand_id} seg {seg_idx}: "
                    f"expected {expected_merged_len}, got {actual_len}"
                )
        return routed_path_out, routed_shape_out

    def _build_turn_request(
        *,
        task_id_str: str,
        vllm_prompt: str,
        prompt_text: str,
        prompt_ids: Sequence[int] | None,
        img_paths: Sequence[str],
        turn_max_tokens: int,
        turn_seed: int,
        turn_ipc_dir: Path,
        messages: Sequence[Mapping[str, Any]] | None = None,
        system_prompt: str | None = None,
        tool_declarations: Any | None = None,
        prefilled_open: bool = False,
        prefilled_text: bool = False,
        is_continuation: bool = False,
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "task_id": task_id_str,
            "prompt": vllm_prompt,
            "prompt_text": prompt_text,
            "image_path": img_paths[0] if img_paths else None,
            "expected_prompt_token_ids": list(prompt_ids) if prompt_ids is not None else None,
            "max_tokens": int(turn_max_tokens),
            "prefilled_open": prefilled_open,
            "prefilled_text": prefilled_text,
        }
        if len(img_paths) > 1:
            entry["image_paths"] = list(img_paths)
        if system_prompt is not None:
            entry["system_prompt"] = system_prompt
        if tool_declarations:
            entry["tool_declarations"] = tool_declarations
        if is_continuation and img_paths and messages is not None:
            entry["messages"] = [dict(m) for m in messages]
        elif (
            not img_paths
            and prompt_ids is not None
            and (is_continuation or adapter.name in ("qwen3_5", "qwen3_5_moe", "qwen4_moe"))
        ):
            entry["prompt_token_ids"] = list(prompt_ids)
        return {
            "step": int(global_step),
            "policy_version": int(policy_version),
            "model_family": adapter.name,
            "vllm_adapter_dir": str(active_vllm_dir) if active_vllm_dir is not None else None,
            "adapter_name": f"policy-v{int(policy_version):06d}",
            "reasoning_effort": str(reasoning_effort),
            "enable_thinking": enable_thinking,
            "group_size": 1,
            "seed": int(turn_seed),
            "return_routed_experts": want_routed,
            "return_prompt_token_ids": True,
            "include_raw_text": True,
            "routed_ipc_dir": str(turn_ipc_dir) if want_routed else None,
            "sampling": {
                "temperature": float(temperature),
                "top_p": float(top_p),
                "top_k": int(top_k),
                "max_tokens": int(turn_max_tokens),
                "stop_token_ids": list(adapter.stop_token_ids),
            },
            "tasks": [entry],
        }

    def _run_one_trajectory(t_idx: int, c_idx: int) -> dict[str, Any]:
        nonlocal completed_workers
        prompt_info = step_prompts[t_idx]
        task_id = str(prompt_info["id"])
        cand_id = f"s{global_step:04d}-v{policy_version:04d}-{task_id}-c{c_idx}"
        prefilled_open_flag = bool(prompt_info.get("prefilled_open", False))
        prefilled_text_flag = bool(prompt_info.get("prefilled_text", False))

        init_img_paths: list[str] = []
        raw_p_imgs = prompt_info.get("image_paths")
        if isinstance(raw_p_imgs, Sequence) and not isinstance(raw_p_imgs, (str, bytes)):
            init_img_paths = [str(p) for p in raw_p_imgs if p is not None and str(p)]
        elif prompt_info.get("image_path"):
            init_img_paths = [str(prompt_info["image_path"])]

        init_vllm_prompt = (
            str(prompt_info["vllm_prompt"])
            if prompt_info.get("vllm_prompt") is not None
            else adapter.build_vllm_prompt(
                str(prompt_info["prompt_text"]),
                reasoning_effort=reasoning_effort,
                enable_thinking=enable_thinking,
                include_image=bool(init_img_paths),
                image_count=len(init_img_paths),
                prefill_direct_text=False,
                system_prompt=prompt_info.get("system_prompt"),
                tool_declarations=prompt_info.get("tool_declarations"),
            )
        )
        base_messages: list[dict[str, Any]] = []
        if prompt_info.get("system_prompt") is not None:
            base_messages.append({"role": "system", "content": str(prompt_info["system_prompt"])})
        base_messages.append({"role": "user", "content": str(prompt_info["prompt_text"])})

        session_id: str | None = None
        if tool_executor is not None and callable(getattr(tool_executor, "open_session", None)):
            raw_sid = tool_executor.open_session(
                task_id=task_id,
                metadata=build_tool_session_metadata(
                    prompt_info, cand_id=cand_id, step=global_step, cand_idx=c_idx
                ),
            )
            if isinstance(raw_sid, Mapping):
                raw_sid = raw_sid.get("session_id")
            if raw_sid is not None and str(raw_sid):
                session_id = str(raw_sid)
                with state_lock:
                    active_sessions[(t_idx, c_idx)] = session_id

        traj_elapsed = 0.0
        traj_out_tokens = 0
        total_tool_calls = 0
        last_tool_sig: tuple[str, str, bool] | None = None
        consec_identical = 0
        stop_reason: str | None = None
        overall_truncated = False
        completed_segments: list[dict[str, Any]] = []
        all_tool_image_paths: list[str] = []
        adapter_name_seen: str | None = None

        seg_idx = 0
        seg_init_pids: list[int] | None = (
            [int(x) for x in prompt_info["prompt_ids"]]
            if prompt_info.get("prompt_ids") is not None
            else None
        )
        seg_vllm_prompt = init_vllm_prompt
        seg_messages = [dict(m) for m in base_messages]
        seg_img_paths = list(init_img_paths)
        seg_tool_img_paths: list[str] = []
        seg_rollout_toks: list[int] = []
        seg_asst_mask: list[int] = []
        seg_old_lps: list[float] = []
        last_routed_rollout_len = 0
        seg_routed_segs: list[tuple[int, int, str]] = []
        seg_turns: list[dict[str, Any]] = []
        seg_raw_chunks: list[str] = []
        last_cand: dict[str, Any] = {}
        turn_in_seg = 0

        def _commit_current_segment() -> None:
            if len(seg_rollout_toks) > last_routed_rollout_len:
                del seg_rollout_toks[last_routed_rollout_len:]
                del seg_asst_mask[last_routed_rollout_len:]
                del seg_old_lps[last_routed_rollout_len:]
            if not seg_rollout_toks and not seg_turns:
                return
            assert seg_init_pids is not None
            r_path, r_shape = _finalize_segment_routed(
                seg_routed_segs,
                seg_init_pids,
                seg_rollout_toks,
                cand_id=cand_id,
                t_idx=t_idx,
                c_idx=c_idx,
                seg_idx=seg_idx,
                last_cand=last_cand,
            )
            completed_segments.append(
                {
                    "segment_idx": seg_idx,
                    "candidate_id": cand_id if seg_idx == 0 else f"{cand_id}::seg{seg_idx}",
                    "trajectory_id": cand_id,
                    "prompt_ids": list(seg_init_pids),
                    "token_ids": list(seg_rollout_toks),
                    "token_count": len(seg_rollout_toks),
                    "assistant_mask": list(seg_asst_mask),
                    "completion_mask": list(seg_asst_mask),
                    "assistant_token_count": sum(seg_asst_mask),
                    "old_logprobs": list(seg_old_lps),
                    "turns": list(seg_turns),
                    "full_raw_text": "".join(seg_raw_chunks),
                    "tool_image_paths": list(seg_tool_img_paths),
                    "routed_experts_path": r_path,
                    "routed_experts_shape": r_shape,
                }
            )

        def _compact_into_next_segment(extra_note: str = "") -> None:
            nonlocal seg_idx, seg_init_pids, seg_vllm_prompt, seg_messages, seg_img_paths
            nonlocal seg_tool_img_paths, seg_rollout_toks, seg_asst_mask, seg_old_lps
            nonlocal last_routed_rollout_len, seg_routed_segs, seg_turns, seg_raw_chunks
            nonlocal last_cand, turn_in_seg, traj_elapsed, traj_out_tokens

            assert seg_init_pids is not None and tokenize_fn is not None
            cur_seg_len = len(seg_init_pids) + len(seg_rollout_toks)
            rem_for_summary = eff_window - cur_seg_len
            summary_text = ""

            sum_prompt_str = "Summarize your verified progress, key intermediate results, and next step concisely."
            if extra_note:
                sum_prompt_str = f"{sum_prompt_str}\nLatest observation: {extra_note[:500]}"
            sum_prompt_msg = adapter.format_tool_response(
                "compaction",
                sum_prompt_str,
                is_error=False,
                image_count=0,
                enable_thinking=think_enabled,
                include_image_pad=False,
            )
            sum_prompt_toks = [int(t) for t in tokenize_fn(sum_prompt_msg)]
            if rem_for_summary > len(sum_prompt_toks) + 1 and not cancel_event.is_set():
                seg_rollout_toks.extend(sum_prompt_toks)
                seg_asst_mask.extend([0] * len(sum_prompt_toks))
                seg_old_lps.extend([0.0] * len(sum_prompt_toks))
                seg_vllm_prompt = seg_vllm_prompt + sum_prompt_msg
                seg_raw_chunks.append(sum_prompt_msg)
                seg_messages.append(
                    {"role": "tool", "name": "compaction", "content": sum_prompt_str}
                )

                cur_p_len = len(seg_init_pids) + len(seg_rollout_toks)
                sum_budget = min(max_tokens, max(1, eff_window - cur_p_len))
                sum_req = _build_turn_request(
                    task_id_str=f"{cand_id}::seg{seg_idx}::compact",
                    vllm_prompt=seg_vllm_prompt,
                    prompt_text=seg_vllm_prompt,
                    prompt_ids=seg_init_pids + seg_rollout_toks,
                    img_paths=seg_img_paths,
                    turn_max_tokens=sum_budget,
                    turn_seed=seed
                    + global_step * 97
                    + t_idx * 131
                    + c_idx * 17
                    + seg_idx * 1009
                    + 777,
                    turn_ipc_dir=step_ipc_dir
                    / f"t{t_idx:03d}_c{c_idx:03d}_seg_{seg_idx:02d}_compact",
                    messages=seg_messages,
                    system_prompt=prompt_info.get("system_prompt"),
                    tool_declarations=prompt_info.get("tool_declarations"),
                    prefilled_open=prefilled_open_flag,
                    prefilled_text=prefilled_text_flag,
                    is_continuation=True,
                )
                with endpoint_pool.lease() as (ep_idx, ep):
                    sum_res = rollout_turn_fn(sum_req, ep_idx, ep)
                traj_elapsed += float(sum_res.get("elapsed_seconds", 0.0))
                traj_out_tokens += int(sum_res.get("output_tokens", 0))
                if sum_res.get("prompt_token_ids") is not None:
                    verify_prompt_token_alignment(
                        sum_res["prompt_token_ids"], seg_init_pids + seg_rollout_toks
                    )
                sum_cand = sum_res["candidate"]
                s_toks = [int(t) for t in sum_cand["token_ids"]]
                s_lps = [float(x) for x in sum_cand["old_logprobs"]]
                s_raw = _restore_missing_stop_token_text(
                    str(sum_cand.get("raw_text") or ""), s_toks, adapter
                )

                # CRITICAL invariant: assistant_mask = 0 on summary-generation tokens!
                seg_rollout_toks.extend(s_toks)
                seg_asst_mask.extend([0] * len(s_toks))
                seg_old_lps.extend(s_lps)
                last_routed_rollout_len = len(seg_rollout_toks)
                seg_vllm_prompt = seg_vllm_prompt + s_raw
                seg_raw_chunks.append(s_raw)
                if want_routed and sum_cand.get("routed_experts_path"):
                    seg_routed_segs.append(
                        (cur_p_len, len(s_toks), str(sum_cand["routed_experts_path"]))
                    )
                parsed_sum = adapter.parse_thinking_trace(
                    s_raw,
                    prefilled_open=prefilled_open_flag,
                    prefilled_text=prefilled_text_flag,
                    finish_reason=sum_cand.get("finish_reason"),
                )
                summary_text = parsed_sum.final_text or parsed_sum.thinking_text or s_raw
                seg_turns.append(
                    {
                        "turn": len(seg_turns),
                        "segment": seg_idx,
                        "is_compaction_summary": True,
                        "token_count": len(s_toks),
                        "finish_reason": sum_cand.get("finish_reason"),
                        "raw_text": s_raw,
                        "tool_call": None,
                        "tool_response": None,
                    }
                )
                last_cand = dict(sum_cand)

            if not summary_text:
                recent_texts = [str(t.get("raw_text") or "")[-300:] for t in seg_turns[-2:]]
                summary_text = "\n".join(x for x in recent_texts if x)
                if extra_note:
                    summary_text = f"{summary_text}\n{extra_note[:400]}".strip()

            _commit_current_segment()
            seg_idx += 1
            if render_segment_prompt_fn is not None:
                new_vp, new_pids, new_msgs = render_segment_prompt_fn(
                    prompt_info, summary_text, seg_idx
                )
            else:
                new_vp, new_pids, new_msgs = _default_segment_prompt_builder(
                    adapter,
                    prompt_info,
                    summary_text,
                    seg_idx,
                    reasoning_effort=reasoning_effort,
                    enable_thinking=enable_thinking,
                    tokenize_fn=tokenize_fn,
                )
            seg_init_pids = [int(t) for t in new_pids]
            seg_vllm_prompt = str(new_vp)
            seg_messages = [dict(m) for m in (new_msgs or base_messages)]
            seg_img_paths = list(init_img_paths)
            seg_tool_img_paths = []
            seg_rollout_toks = []
            seg_asst_mask = []
            seg_old_lps = []
            last_routed_rollout_len = 0
            seg_routed_segs = []
            seg_turns = []
            seg_raw_chunks = []
            last_cand = {}
            turn_in_seg = 0

        try:
            for global_turn in range(max_turns):
                if cancel_event.is_set():
                    stop_reason = "straggler_cutoff"
                    overall_truncated = True
                    break

                if max_segments > 1 and seg_init_pids is not None and turn_in_seg > 0:
                    cur_seg_len = len(seg_init_pids) + len(seg_rollout_toks)
                    if cur_seg_len >= eff_compact_at:
                        if seg_idx + 1 < max_segments:
                            _compact_into_next_segment()
                        else:
                            stop_reason = "max_segments"
                            overall_truncated = True
                            break

                if seg_init_pids is not None:
                    cur_seg_len = len(seg_init_pids) + len(seg_rollout_toks)
                    rem_budget = eff_window - cur_seg_len
                    if rem_budget < 1:
                        if max_segments > 1 and seg_idx + 1 < max_segments:
                            _compact_into_next_segment()
                            cur_seg_len = len(seg_init_pids) + len(seg_rollout_toks)
                            rem_budget = eff_window - cur_seg_len
                        if rem_budget < 1:
                            stop_reason = "max_length"
                            overall_truncated = True
                            break
                    turn_max_tokens = min(max_tokens, rem_budget)
                else:
                    turn_max_tokens = max_tokens

                is_cont = turn_in_seg > 0 or seg_idx > 0
                cur_pids = (seg_init_pids + seg_rollout_toks) if seg_init_pids is not None else None
                turn_ipc_dir = (
                    step_ipc_dir
                    / f"t{t_idx:03d}_c{c_idx:03d}_seg_{seg_idx:02d}_turn_{turn_in_seg:02d}"
                )
                turn_req = _build_turn_request(
                    task_id_str=f"{cand_id}::s{seg_idx}t{turn_in_seg}",
                    vllm_prompt=seg_vllm_prompt,
                    prompt_text=str(prompt_info["prompt_text"]) if not is_cont else seg_vllm_prompt,
                    prompt_ids=cur_pids,
                    img_paths=seg_img_paths,
                    turn_max_tokens=turn_max_tokens,
                    turn_seed=seed
                    + global_step * 97
                    + t_idx * 131
                    + c_idx * 17
                    + global_turn * 1009,
                    turn_ipc_dir=turn_ipc_dir,
                    messages=seg_messages,
                    system_prompt=prompt_info.get("system_prompt"),
                    tool_declarations=prompt_info.get("tool_declarations"),
                    prefilled_open=prefilled_open_flag,
                    prefilled_text=prefilled_text_flag,
                    is_continuation=is_cont,
                )
                with endpoint_pool.lease() as (ep_idx, ep):
                    turn_res = rollout_turn_fn(turn_req, ep_idx, ep)

                traj_elapsed += float(turn_res.get("elapsed_seconds", 0.0))
                traj_out_tokens += int(turn_res.get("output_tokens", 0))
                if turn_res.get("adapter_name") is not None:
                    adapter_name_seen = str(turn_res["adapter_name"])

                ret_pids = turn_res.get("prompt_token_ids")
                if seg_init_pids is None:
                    if not ret_pids:
                        raise RuntimeError(f"Task {task_id} missing prompt_token_ids on turn 0")
                    seg_init_pids = [int(t) for t in ret_pids]
                elif ret_pids is not None:
                    expected_pids = seg_init_pids + seg_rollout_toks
                    verify_prompt_token_alignment(ret_pids, expected_pids)

                prompt_len_t = len(seg_init_pids) + len(seg_rollout_toks)
                cand_t = turn_res["candidate"]
                toks_t = [int(tok) for tok in cand_t["token_ids"]]
                lps_t = [float(lp) for lp in cand_t["old_logprobs"]]
                raw_t = _restore_missing_stop_token_text(
                    str(cand_t.get("raw_text") or ""), toks_t, adapter
                )

                seg_rollout_toks.extend(toks_t)
                seg_asst_mask.extend([1] * len(toks_t))
                seg_old_lps.extend(lps_t)
                last_routed_rollout_len = len(seg_rollout_toks)
                seg_vllm_prompt = seg_vllm_prompt + raw_t
                seg_raw_chunks.append(raw_t)
                last_cand = {**cand_t, "raw_text": raw_t}
                if want_routed and cand_t.get("routed_experts_path"):
                    seg_routed_segs.append(
                        (prompt_len_t, len(toks_t), str(cand_t["routed_experts_path"]))
                    )
                seg_turns.append(
                    {
                        "turn": global_turn,
                        "segment": seg_idx,
                        "token_count": len(toks_t),
                        "finish_reason": cand_t.get("finish_reason"),
                        "raw_text": raw_t,
                        "tool_call": None,
                        "tool_response": None,
                    }
                )
                turn_in_seg += 1

                if cancel_event.is_set():
                    stop_reason = "straggler_cutoff"
                    overall_truncated = True
                    break

                finish_reason = cand_t.get("finish_reason")
                if finish_reason == "length" or cand_t.get("truncated_in_thinking"):
                    cur_seg_len = len(seg_init_pids) + len(seg_rollout_toks)
                    if (
                        max_segments > 1
                        and seg_idx + 1 < max_segments
                        and cur_seg_len >= eff_compact_at
                        and global_turn + 1 < max_turns
                    ):
                        _compact_into_next_segment()
                        continue
                    stop_reason = "length"
                    overall_truncated = True
                    break

                if max_turns == 1 and tool_executor is None:
                    stop_reason = "final_answer"
                    overall_truncated = False
                    break

                calls = [
                    _validate_inkling_tool_call_envelope(c, adapter)
                    for c in adapter.parse_tool_calls(
                        raw_t,
                        prefilled_open_think=prefilled_open_flag,
                    )
                ]
                if not calls:
                    stop_reason = "final_answer"
                    overall_truncated = False
                    break
                if any(not c.complete for c in calls):
                    stop_reason = "truncated_tool_call"
                    overall_truncated = True
                    break

                call = calls[0]
                seg_turns[-1]["tool_call"] = {
                    "name": call.name,
                    "args": call.args if call.valid_json else {},
                    "raw_args": call.raw_args,
                    "valid_json": call.valid_json,
                }
                if global_turn + 1 >= max_turns:
                    stop_reason = "max_turns"
                    overall_truncated = False
                    break
                if tool_executor is None:
                    stop_reason = "final_answer"
                    overall_truncated = False
                    break

                if eff_identical_cap is not None:
                    call_sig: Any = (
                        _canonical_tool_call_signature(
                            call.name,
                            call.args if call.valid_json else None,
                            valid_json=call.valid_json,
                            raw_args=call.raw_args,
                        )
                        if len(calls) == 1
                        else tuple(
                            _canonical_tool_call_signature(
                                c.name,
                                c.args if c.valid_json else None,
                                valid_json=c.valid_json,
                                raw_args=c.raw_args,
                            )
                            for c in calls
                        )
                    )
                    if last_tool_sig == call_sig:
                        consec_identical += 1
                    else:
                        last_tool_sig = call_sig
                        consec_identical = 1
                    if consec_identical > eff_identical_cap:
                        stop_reason = "tool_loop_cap"
                        overall_truncated = False
                        break

                all_obs_images: list[Path] = []
                vllm_tool_parts: list[str] = []
                hf_tool_parts: list[str] = []
                tool_turn_msgs: list[dict[str, Any]] = []
                asst_tc_specs: list[dict[str, Any]] = []
                any_done = False
                last_tool_resp: dict[str, Any] = {}

                for c_idx_in_turn, cur_call in enumerate(calls):
                    tc_id = f"call_{cand_id}_t{global_turn}_{c_idx_in_turn}"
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
                        tool_resp = _invoke_tool_callback(
                            tool_executor,
                            tool_name=cur_call.name,
                            args=cur_call.args,
                            task_id=task_id,
                            turn=global_turn,
                            session_id=session_id,
                        )

                    obs_images = materialize_tool_response_images(
                        tool_resp,
                        scratch_dir=step_ipc_dir / "tool_images",
                        prefix=f"{cand_id}_t{global_turn}_{c_idx_in_turn}",
                    )
                    if max_images_per_rollout is not None and obs_images:
                        rem_imgs = max(
                            0,
                            int(max_images_per_rollout) - len(seg_img_paths) - len(all_obs_images),
                        )
                        obs_images = obs_images[:rem_imgs]
                    all_obs_images.extend(obs_images)
                    total_tool_calls += 1
                    last_tool_resp = dict(tool_resp)
                    if tool_resp["done"]:
                        any_done = True

                    tool_output_text = str(tool_resp["output"])
                    is_last_call = c_idx_in_turn == len(calls) - 1
                    v_part = adapter.format_tool_response(
                        cur_call.name,
                        tool_output_text,
                        is_error=False,
                        image_count=len(obs_images),
                        enable_thinking=think_enabled,
                        include_image_pad=False,
                    )
                    h_part = adapter.format_tool_response(
                        cur_call.name,
                        tool_output_text,
                        is_error=False,
                        image_count=len(obs_images),
                        enable_thinking=think_enabled,
                        include_image_pad=True,
                    )
                    if not is_last_call:
                        if adapter.name in ("qwen4_moe", "qwen3_5", "qwen3_5_moe"):
                            asst_hdr = "<|im_start|>assistant\n"
                            if asst_hdr in v_part:
                                v_part = v_part.split(asst_hdr, 1)[0]
                            if asst_hdr in h_part:
                                h_part = h_part.split(asst_hdr, 1)[0]
                        elif adapter.name.startswith("glm5"):
                            asst_hdr = "<|assistant|>\n"
                            if asst_hdr in v_part:
                                v_part = v_part.split(asst_hdr, 1)[0]
                            if asst_hdr in h_part:
                                h_part = h_part.split(asst_hdr, 1)[0]
                    vllm_tool_parts.append(v_part)
                    hf_tool_parts.append(h_part)

                    t_msg_dict: dict[str, Any] = {
                        "role": "tool",
                        "name": cur_call.name,
                        "content": tool_output_text,
                    }
                    if adapter.name in ("qwen4_moe", "glm5_next") or adapter.is_inkling:
                        t_msg_dict["tool_call_id"] = tc_id
                    tool_turn_msgs.append(t_msg_dict)

                tool_output_text = str(last_tool_resp["output"])
                seg_turns[-1]["tool_response"] = {
                    **last_tool_resp,
                    **(
                        {"materialized_images": [str(p) for p in all_obs_images]}
                        if all_obs_images
                        else {}
                    ),
                }
                vllm_tool_msg = "".join(vllm_tool_parts)
                hf_tool_msg = "".join(hf_tool_parts)
                if (
                    adapter.name in ("qwen4_moe", "qwen3_5", "qwen3_5_moe")
                    and raw_t.rstrip(" ").endswith("<|im_end|>")
                    and not raw_t.endswith("\n")
                ):
                    if vllm_tool_msg.startswith("<|im_start|>"):
                        vllm_tool_msg = "\n" + vllm_tool_msg
                    if hf_tool_msg.startswith("<|im_start|>"):
                        hf_tool_msg = "\n" + hf_tool_msg

                if any_done:
                    seg_raw_chunks.append(vllm_tool_msg)
                    stop_reason = "tool_done"
                    overall_truncated = False
                    if not last_cand.get("final_text"):
                        last_cand["final_text"] = tool_output_text
                        last_cand["completion"] = tool_output_text
                    break

                assert tokenize_fn is not None
                if all_obs_images:
                    if encode_tool_obs_fn is not None:
                        tool_token_ids = [
                            int(tok) for tok in encode_tool_obs_fn(hf_tool_msg, all_obs_images)
                        ]
                    else:
                        tool_token_ids = encode_visual_tool_observation(
                            hf_tool_msg,
                            all_obs_images,
                            processor=processor,
                            tokenize_fn=tokenize_fn,
                        )
                else:
                    tool_token_ids = [int(tok) for tok in tokenize_fn(hf_tool_msg)]
                if not tool_token_ids:
                    raise RuntimeError(
                        f"Tokenizer produced zero tokens for tool output of {call.name!r}"
                    )

                next_seg_len = len(seg_init_pids) + len(seg_rollout_toks) + len(tool_token_ids)
                if next_seg_len >= eff_window:
                    if max_segments > 1 and seg_idx + 1 < max_segments:
                        _compact_into_next_segment(extra_note=tool_output_text)
                        continue
                    stop_reason = "max_length"
                    overall_truncated = True
                    break

                if all_obs_images:
                    obs_strs = [str(p) for p in all_obs_images]
                    seg_img_paths.extend(obs_strs)
                    seg_tool_img_paths.extend(obs_strs)
                    all_tool_image_paths.extend(obs_strs)
                if adapter.name in ("qwen4_moe", "glm5_next") or adapter.is_inkling:
                    if adapter.is_inkling:
                        parsed_prev = adapter.parse_thinking_trace(
                            raw_t,
                            prefilled_text=prefilled_text_flag,
                        )
                        vis_prefix = parsed_prev.final_text.strip()
                    else:
                        parsed_prev = adapter.parse_thinking_trace(
                            raw_t,
                            prefilled_open=prefilled_open_flag,
                        )
                        vis_prefix = parsed_prev.final_text.split("<tool_call>")[0].strip()
                    asst_turn_msg: dict[str, Any] = {
                        "role": "assistant",
                        "content": vis_prefix,
                        "tool_calls": asst_tc_specs,
                    }
                    if parsed_prev.thinking_text:
                        asst_turn_msg["reasoning_content"] = parsed_prev.thinking_text
                    seg_messages.append(asst_turn_msg)
                else:
                    seg_messages.append({"role": "assistant", "content": raw_t})
                seg_messages.extend(tool_turn_msgs)
                seg_rollout_toks.extend(tool_token_ids)
                seg_asst_mask.extend([0] * len(tool_token_ids))
                seg_old_lps.extend([0.0] * len(tool_token_ids))
                seg_vllm_prompt = seg_vllm_prompt + vllm_tool_msg
                seg_raw_chunks.append(vllm_tool_msg)

            _commit_current_segment()
            with state_lock:
                active_sessions.pop((t_idx, c_idx), None)
            close_res = _close_session_once(session_id)
            closed_final_source = (
                close_res.get("final_source")
                if isinstance(close_res, Mapping) and isinstance(close_res.get("final_source"), str)
                else None
            )
            if not completed_segments:
                # Cancelled before completing turn 0
                cand_out: dict[str, Any] = {
                    "candidate_id": cand_id,
                    "policy_version": int(policy_version),
                    "truncated": True,
                    "finish_reason": "length",
                    "stop_reason": stop_reason or "straggler_cutoff",
                    "token_ids": [],
                    "token_count": 0,
                    "assistant_token_count": 0,
                    "assistant_mask": [],
                    "completion_mask": [],
                    "old_logprobs": [],
                    "final_text": "",
                    "completion": "",
                    "code": "",
                    "num_turns": 0,
                    "tool_calls_executed": int(total_tool_calls),
                    "turns": [],
                    "full_raw_text": "",
                    "tool_image_paths": [],
                    "segments": [],
                }
            else:
                first_seg = completed_segments[0]
                truncated_final = bool(overall_truncated) or bool(last_cand.get("truncated", False))
                cand_out = {
                    **last_cand,
                    "candidate_id": cand_id,
                    "policy_version": int(policy_version),
                    "truncated": truncated_final,
                    "prompt_ids": list(first_seg["prompt_ids"]),
                    "token_ids": list(first_seg["token_ids"]),
                    "token_count": sum(s["token_count"] for s in completed_segments),
                    "assistant_token_count": sum(
                        s["assistant_token_count"] for s in completed_segments
                    ),
                    "assistant_mask": list(first_seg["assistant_mask"]),
                    "completion_mask": list(first_seg["assistant_mask"]),
                    "old_logprobs": list(first_seg["old_logprobs"]),
                    "num_turns": sum(len(s["turns"]) for s in completed_segments),
                    "num_segments": len(completed_segments),
                    "tool_calls_executed": int(total_tool_calls),
                    "turns": [t for s in completed_segments for t in s["turns"]],
                    "stop_reason": stop_reason,
                    "full_raw_text": "\n".join(s["full_raw_text"] for s in completed_segments),
                    "tool_image_paths": list(all_tool_image_paths),
                    "routed_experts_path": first_seg["routed_experts_path"],
                    "routed_experts_shape": first_seg["routed_experts_shape"],
                    "segments": completed_segments,
                }
                if truncated_final:
                    cand_out["final_text"] = ""
                    cand_out["completion"] = ""
                    cand_out["code"] = ""
            if closed_final_source is not None:
                cand_out["final_source"] = closed_final_source
            return {
                "t_idx": t_idx,
                "c_idx": c_idx,
                "prompt_token_ids": list(completed_segments[0]["prompt_ids"])
                if completed_segments
                else list(prompt_info.get("prompt_ids") or []),
                "candidate": cand_out,
                "elapsed_seconds": traj_elapsed,
                "output_tokens": traj_out_tokens,
                "adapter_name": adapter_name_seen,
            }
        finally:
            with state_lock:
                active_sessions.pop((t_idx, c_idx), None)
            _close_session_once(session_id)
            with state_lock:
                completed_workers += 1
                group_done_counts[t_idx] += 1
                if group_done_counts[t_idx] >= group_size:
                    completed_groups_set.add(t_idx)
                    if len(completed_groups_set) >= target_complete_groups:
                        cutoff_reached_event.set()
                if completed_workers >= total_rollouts:
                    all_done_event.set()

    workers = min(max(1, int(rollout_concurrency)), max(1, total_rollouts))
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
    futures_map: dict[tuple[int, int], concurrent.futures.Future[dict[str, Any]]] = {}
    straggler_cutoff_triggered = False
    t_pool_start = time.perf_counter()
    try:
        for t_idx in range(n_tasks):
            for c_idx in range(group_size):
                fut = pool.submit(_run_one_trajectory, t_idx, c_idx)
                futures_map[(t_idx, c_idx)] = fut

        if straggler_cutoff >= 1.0:
            concurrent.futures.wait(futures_map.values())
        else:
            while not all_done_event.is_set() and not cutoff_reached_event.is_set():
                # Check if any completed future raised an error early
                for fut in list(futures_map.values()):
                    if fut.done() and not fut.cancelled():
                        exc = fut.exception()
                        if exc is not None:
                            cancel_event.set()
                            raise exc
                cutoff_reached_event.wait(timeout=0.02)

            if cutoff_reached_event.is_set() and not all_done_event.is_set():
                straggler_cutoff_triggered = True
                if straggler_grace_seconds > 0.0:
                    all_done_event.wait(timeout=float(straggler_grace_seconds))
                if not all_done_event.is_set():
                    cancel_event.set()
                    # Brief cooperative window for in-flight threads to observe cancel_event
                    all_done_event.wait(timeout=0.05)
                    with state_lock:
                        lingering = list(active_sessions.values())
                    for sid in lingering:
                        threading.Thread(
                            target=_close_session_once,
                            args=(sid,),
                            name="nlop-straggler-close",
                            daemon=True,
                        ).start()
                    for fut in futures_map.values():
                        fut.cancel()
    except BaseException:
        cancel_event.set()
        with state_lock:
            lingering = list(active_sessions.values())
        for sid in lingering:
            threading.Thread(
                target=_close_session_once,
                args=(sid,),
                name="nlop-straggler-close",
                daemon=True,
            ).start()
        for fut in futures_map.values():
            fut.cancel()
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(
            wait=not straggler_cutoff_triggered, cancel_futures=straggler_cutoff_triggered
        )
    pool_wall_elapsed = max(0.0, time.perf_counter() - t_pool_start)

    # Check completed futures for exceptions before assembling results
    straggler_cancelled_count = 0
    results_grid: list[list[dict[str, Any] | None]] = [[None] * group_size for _ in range(n_tasks)]
    for (t_idx, c_idx), fut in futures_map.items():
        if fut.done() and not fut.cancelled():
            exc = fut.exception()
            if exc is not None:
                raise exc
            results_grid[t_idx][c_idx] = fut.result()
        else:
            straggler_cancelled_count += 1

    final_tasks: list[dict[str, Any]] = []
    total_out_tokens = 0
    adapter_name_out: str | None = None
    for t_idx, prompt_info in enumerate(step_prompts):
        task_id = str(prompt_info["id"])
        final_cands: list[dict[str, Any]] = []
        task_pids: list[int] = list(prompt_info.get("prompt_ids") or [])
        for c_idx in range(group_size):
            rec = results_grid[t_idx][c_idx]
            if rec is None:
                cand_id = f"s{global_step:04d}-v{policy_version:04d}-{task_id}-c{c_idx}"
                final_cands.append(
                    {
                        "candidate_id": cand_id,
                        "policy_version": int(policy_version),
                        "truncated": True,
                        "finish_reason": "length",
                        "stop_reason": "straggler_cutoff",
                        "token_ids": [],
                        "token_count": 0,
                        "assistant_token_count": 0,
                        "assistant_mask": [],
                        "completion_mask": [],
                        "old_logprobs": [],
                        "final_text": "",
                        "completion": "",
                        "code": "",
                        "num_turns": 0,
                        "tool_calls_executed": 0,
                        "turns": [],
                        "full_raw_text": "",
                        "tool_image_paths": [],
                        "segments": [],
                    }
                )
            else:
                if not task_pids and rec.get("prompt_token_ids"):
                    task_pids = list(rec["prompt_token_ids"])
                total_out_tokens += int(rec.get("output_tokens", 0))
                if rec.get("adapter_name") is not None:
                    adapter_name_out = str(rec["adapter_name"])
                final_cands.append(rec["candidate"])

        final_tasks.append(
            {
                "task_id": task_id,
                "prompt_token_count": len(task_pids),
                "prompt_token_ids": task_pids,
                "candidates": final_cands,
            }
        )

    return {
        "status": "ok",
        "step": int(global_step),
        "policy_version": int(policy_version),
        "rollout_policy_version": int(policy_version),
        "adapter_name": adapter_name_out or f"policy-v{int(policy_version):06d}",
        "elapsed_seconds": round(pool_wall_elapsed, 3),
        "total_output_tokens": total_out_tokens,
        "total_completion_tokens": total_out_tokens,
        "throughput_tok_per_s": round(total_out_tokens / max(pool_wall_elapsed, 1e-6), 1),
        "straggler_cutoff_triggered": straggler_cutoff_triggered,
        "straggler_cancelled_count": straggler_cancelled_count,
        "completed_groups": len(completed_groups_set),
        "total_groups": n_tasks,
        "tasks": final_tasks,
    }


def snapshot_curriculum_cursor(cursor_state: Mapping[str, Any]) -> dict[str, Any]:
    """Return an isolated copy of curriculum cursor fields for shadow prefetch selection."""
    return {
        "curriculum_order": list(cursor_state["curriculum_order"]),
        "curriculum_cursor": int(cursor_state["curriculum_cursor"]),
        "epoch": int(cursor_state["epoch"]),
    }


def commit_prefetch_cursor(cursor_state: dict[str, Any], after_cursor: Mapping[str, Any]) -> None:
    """Commit prefetched cursor advancement ONLY when the batch enters training."""
    cursor_state["curriculum_order"] = list(after_cursor["curriculum_order"])
    cursor_state["curriculum_cursor"] = int(after_cursor["curriculum_cursor"])
    cursor_state["epoch"] = int(after_cursor["epoch"])


class AsyncBatchPrefetcher:
    """1-step-stale double-buffered rollout prefetcher with delayed cursor commit."""

    def __init__(
        self,
        *,
        curriculum_rows: Sequence[Mapping[str, Any]],
        initial_cursor_state: Mapping[str, Any],
        batch_tasks: int,
        seed: int,
        rollout_fn: Callable[
            [int, int, Path | None, str | None, Sequence[Mapping[str, Any]]],
            dict[str, Any],
        ],
    ) -> None:
        self._rows = curriculum_rows
        self._shadow_cursor = snapshot_curriculum_cursor(initial_cursor_state)
        self._batch_tasks = int(batch_tasks)
        self._seed = int(seed)
        self._rollout_fn = rollout_fn
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self._inflight: dict[str, Any] | None = None

    @property
    def has_inflight(self) -> bool:
        return self._inflight is not None

    @property
    def inflight_vllm_dir(self) -> Path | None:
        return self._inflight["vllm_dir"] if self._inflight is not None else None

    @property
    def inflight_adapter_name(self) -> str | None:
        return self._inflight["adapter_name"] if self._inflight is not None else None

    @property
    def shadow_cursor(self) -> dict[str, Any]:
        return snapshot_curriculum_cursor(self._shadow_cursor)

    def select_resample_rows(self) -> list[dict[str, Any]]:
        """Draw disjoint resample rows after any in-flight prefetch batch and update its commit cursor."""
        step_rows = select_step_rows(
            self._rows,
            cursor_state=self._shadow_cursor,
            batch_tasks=self._batch_tasks,
            seed=self._seed,
        )
        if self._inflight is not None:
            self._inflight["after_cursor"] = snapshot_curriculum_cursor(self._shadow_cursor)
        return step_rows

    def enqueue(
        self,
        *,
        global_step: int,
        policy_version: int,
        vllm_dir: Path | None,
        adapter_name: str | None,
    ) -> None:
        if self._inflight is not None:
            raise RuntimeError("AsyncBatchPrefetcher already has an in-flight batch")
        step_rows = select_step_rows(
            self._rows,
            cursor_state=self._shadow_cursor,
            batch_tasks=self._batch_tasks,
            seed=self._seed,
        )
        after_cursor = snapshot_curriculum_cursor(self._shadow_cursor)

        def _worker() -> dict[str, Any]:
            t0 = time.perf_counter()
            resp = self._rollout_fn(global_step, policy_version, vllm_dir, adapter_name, step_rows)
            return {
                "global_step": int(global_step),
                "rollout_policy_version": int(policy_version),
                "vllm_dir": vllm_dir,
                "adapter_name": adapter_name,
                "step_rows": step_rows,
                "after_cursor": after_cursor,
                "vllm_resp": resp,
                "wall_seconds": time.perf_counter() - t0,
            }

        fut = self._pool.submit(_worker)
        self._inflight = {
            "global_step": int(global_step),
            "rollout_policy_version": int(policy_version),
            "vllm_dir": vllm_dir,
            "adapter_name": adapter_name,
            "after_cursor": after_cursor,
            "future": fut,
        }

    def pop_ready(self) -> dict[str, Any]:
        if self._inflight is None:
            raise RuntimeError("No in-flight prefetched batch to pop")
        inflight = self._inflight
        self._inflight = None
        ready = inflight["future"].result()
        ready["after_cursor"] = inflight["after_cursor"]
        return ready

    def close(self, *, wait: bool = True) -> None:
        if self._inflight is not None:
            fut = self._inflight["future"]
            if not wait:
                fut.cancel()
            else:
                with contextlib.suppress(Exception):
                    fut.result()
            self._inflight = None
        self._pool.shutdown(wait=wait, cancel_futures=not wait)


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
    max_consecutive_identical_tool_calls: int | None = 2,
    max_images_per_rollout: int | None = None,
    rollout_concurrency: int = 1,
    straggler_cutoff: float = 1.0,
    straggler_grace_seconds: float = 0.0,
    compaction_window_tokens: int = 32768,
    compact_at_tokens: int | None = None,
    max_segments: int = 1,
    endpoint_pool: VLLMEndpointPool | None = None,
    per_rollout_async: bool = False,
    render_segment_prompt_fn: Callable[
        [Mapping[str, Any], str, int], tuple[str, Sequence[int], list[dict[str, Any]] | None]
    ]
    | None = None,
) -> dict[str, Any]:
    """Execute single-turn (``max_turns == 1``) or bounded multi-turn tool rollouts.

    When ``per_rollout_async`` or ``rollout_concurrency > 1`` or ``straggler_cutoff < 1.0``
    or ``max_segments > 1``, dispatches through ``run_async_per_rollout_step``.
    Otherwise preserves exact single-turn / turn-batched execution.
    """
    if max_turns < 1:
        raise ValueError("max_turns must be >= 1")
    if max_consecutive_identical_tool_calls is not None and (
        isinstance(max_consecutive_identical_tool_calls, bool)
        or max_consecutive_identical_tool_calls < 0
    ):
        raise ValueError("max_consecutive_identical_tool_calls must be >= 0 or None")
    if max_images_per_rollout is not None and (
        isinstance(max_images_per_rollout, bool) or max_images_per_rollout < 1
    ):
        raise ValueError("max_images_per_rollout must be >= 1 or None")

    if per_rollout_async or rollout_concurrency > 1 or straggler_cutoff < 1.0 or max_segments > 1:
        return run_async_per_rollout_step(
            generate_fn=generate_fn,
            tool_executor=tool_executor,
            tokenize_fn=tokenize_fn,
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
            max_length=max_length,
            max_turns=max_turns,
            rollout_concurrency=max(1, int(rollout_concurrency)),
            straggler_cutoff=straggler_cutoff,
            straggler_grace_seconds=straggler_grace_seconds,
            compaction_window_tokens=compaction_window_tokens,
            compact_at_tokens=compact_at_tokens,
            max_segments=max_segments,
            family=family,
            enable_thinking=enable_thinking,
            processor=processor,
            encode_tool_obs_fn=encode_tool_obs_fn,
            render_segment_prompt_fn=render_segment_prompt_fn,
            load_routed_fn=load_routed_fn,
            save_routed_fn=save_routed_fn,
            endpoint_pool=endpoint_pool,
            max_consecutive_identical_tool_calls=max_consecutive_identical_tool_calls,
            max_images_per_rollout=max_images_per_rollout,
        )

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
            raw0 = _restore_missing_stop_token_text(
                str(cand0.get("raw_text") or ""), toks0, adapter
            )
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
                    "last_routed_rollout_len": len(toks0),
                    "assistant_mask": [1] * len(toks0),
                    "old_logprobs": list(lps0),
                    "routed_segments": routed_segs,
                    "last_turn_cand": {**cand0, "raw_text": raw0},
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
                    "last_tool_signature": None,
                    "consecutive_identical_tool_calls": 0,
                    "stop_reason": None,
                    "active": True,
                    "next_max_tokens": max_tokens,
                }
            )
        trajs.append(task_trajs)

    eff_identical_cap = (
        int(max_consecutive_identical_tool_calls)
        if max_consecutive_identical_tool_calls and max_consecutive_identical_tool_calls > 0
        else None
    )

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
                if call is not None:
                    call = _validate_inkling_tool_call_envelope(call, adapter)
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

                think_enabled = adapter.resolve_enable_thinking(
                    enable_thinking=enable_thinking,
                    reasoning_effort=reasoning_effort,
                )

                if eff_identical_cap is not None:
                    call_sig = _canonical_tool_call_signature(
                        call.name,
                        call.args if call.valid_json else None,
                        valid_json=call.valid_json,
                        raw_args=call.raw_args,
                    )
                    if traj["last_tool_signature"] == call_sig:
                        traj["consecutive_identical_tool_calls"] += 1
                    else:
                        traj["last_tool_signature"] = call_sig
                        traj["consecutive_identical_tool_calls"] = 1
                    if traj["consecutive_identical_tool_calls"] > eff_identical_cap:
                        cap_output = json.dumps(
                            {
                                "ok": False,
                                "error": "tool_loop_cap_reached",
                                "message": (
                                    f"Stopped: repeated identical tool call {call.name!r} "
                                    f"exceeded max_consecutive_identical_tool_calls={eff_identical_cap}."
                                ),
                            },
                            ensure_ascii=False,
                        )
                        cap_resp = {"ok": False, "output": cap_output, "done": False}
                        traj["turns"][-1]["tool_response"] = cap_resp
                        vllm_cap_msg = adapter.format_tool_response(
                            call.name,
                            cap_output,
                            is_error=False,
                            image_count=0,
                            enable_thinking=think_enabled,
                            include_image_pad=False,
                        )
                        if (
                            adapter.name in ("qwen4_moe", "qwen3_5", "qwen3_5_moe")
                            and last_raw.rstrip(" ").endswith("<|im_end|>")
                            and not last_raw.endswith("\n")
                            and vllm_cap_msg.startswith("<|im_start|>")
                        ):
                            vllm_cap_msg = "\n" + vllm_cap_msg
                        traj["full_raw_chunks"].append(vllm_cap_msg)
                        traj["active"] = False
                        traj["stop_reason"] = "tool_loop_cap"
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
                    )
                obs_images = materialize_tool_response_images(
                    tool_resp,
                    scratch_dir=step_ipc_dir / "tool_images",
                    prefix=f"{traj['candidate_id']}_t{turn}",
                )
                image_cap_omitted = False
                if max_images_per_rollout is not None and obs_images:
                    remaining_imgs = max(0, int(max_images_per_rollout) - len(traj["image_paths"]))
                    if len(obs_images) > remaining_imgs:
                        obs_images = obs_images[:remaining_imgs]
                        image_cap_omitted = True
                tool_output_text = str(tool_resp["output"])
                if image_cap_omitted and not obs_images:
                    tool_output_text = (
                        f"{tool_output_text}\n"
                        f"[image_omitted: max_images_per_rollout={int(max_images_per_rollout)} reached]"
                    )
                    tool_resp = {**dict(tool_resp), "output": tool_output_text}
                traj["turns"][-1]["tool_response"] = {
                    **dict(tool_resp),
                    **({"materialized_images": [str(p) for p in obs_images]} if obs_images else {}),
                }
                traj["tool_calls_executed"] += 1

                vllm_tool_msg = adapter.format_tool_response(
                    call.name,
                    tool_output_text,
                    is_error=False,
                    image_count=len(obs_images),
                    enable_thinking=think_enabled,
                    include_image_pad=False,
                )
                hf_tool_msg = adapter.format_tool_response(
                    call.name,
                    tool_output_text,
                    is_error=False,
                    image_count=len(obs_images),
                    enable_thinking=think_enabled,
                    include_image_pad=True,
                )
                if (
                    adapter.name in ("qwen4_moe", "qwen3_5", "qwen3_5_moe")
                    and last_raw.rstrip(" ").endswith("<|im_end|>")
                    and not last_raw.endswith("\n")
                ):
                    if vllm_tool_msg.startswith("<|im_start|>"):
                        vllm_tool_msg = "\n" + vllm_tool_msg
                    if hf_tool_msg.startswith("<|im_start|>"):
                        hf_tool_msg = "\n" + hf_tool_msg
                traj["full_raw_chunks"].append(vllm_tool_msg)

                if tool_resp["done"]:
                    traj["active"] = False
                    traj["stop_reason"] = "tool_done"
                    if not traj["last_turn_cand"].get("final_text"):
                        traj["last_turn_cand"]["final_text"] = tool_output_text
                        traj["last_turn_cand"]["completion"] = tool_output_text
                    continue

                if obs_images:
                    if encode_tool_obs_fn is not None:
                        tool_token_ids = [
                            int(tok) for tok in encode_tool_obs_fn(hf_tool_msg, obs_images)
                        ]
                    else:
                        tool_token_ids = encode_visual_tool_observation(
                            hf_tool_msg,
                            obs_images,
                            processor=processor,
                            tokenize_fn=tokenize_fn,
                        )
                else:
                    tool_token_ids = [int(tok) for tok in tokenize_fn(hf_tool_msg)]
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
                traj["cur_vllm_prompt"] = traj["cur_vllm_prompt"] + vllm_tool_msg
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
            raw_t = _restore_missing_stop_token_text(
                str(cand_t.get("raw_text") or ""), toks_t, adapter
            )
            prompt_len_t = len(traj["cur_prompt_ids"])

            traj["rollout_token_ids"].extend(toks_t)
            traj["assistant_mask"].extend([1] * len(toks_t))
            traj["old_logprobs"].extend(lps_t)
            traj["last_routed_rollout_len"] = len(traj["rollout_token_ids"])
            traj["cur_prompt_ids"] = traj["initial_prompt_ids"] + traj["rollout_token_ids"]
            traj["cur_vllm_prompt"] = traj["cur_vllm_prompt"] + raw_t
            traj["full_raw_chunks"].append(raw_t)
            traj["last_turn_cand"] = {**cand_t, "raw_text": raw_t}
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
                traj["stop_reason"]
                in ("length", "max_length", "truncated_tool_call", "straggler_cutoff")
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
        "rollout_policy_version": int(policy_version),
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
    loss_mode_val = str(getattr(args, "loss_mode", "dr_grpo"))
    if loss_mode_val != "dr_grpo":
        identity["loss_mode"] = loss_mode_val
    eps_low_val = float(getattr(args, "clip_eps_low", 0.20))
    eps_high_val = float(getattr(args, "clip_eps_high", 0.30))
    if loss_mode_val == "cispo" or abs(eps_low_val - 0.20) > 1e-12:
        identity["clip_eps_low"] = eps_low_val
    if loss_mode_val == "cispo" or abs(eps_high_val - 0.30) > 1e-12:
        identity["clip_eps_high"] = eps_high_val
    cutoff_val = float(getattr(args, "straggler_cutoff", 1.0))
    if abs(cutoff_val - 1.0) > 1e-12:
        identity["straggler_cutoff"] = cutoff_val
    if bool(getattr(args, "async_prefetch", False)):
        identity["async_prefetch"] = True
    max_seg_val = int(getattr(args, "max_segments", 1))
    if max_seg_val > 1:
        identity["max_segments"] = max_seg_val
    win_val = int(getattr(args, "compaction_window_tokens", 32768))
    if max_seg_val > 1 or win_val != 32768:
        identity["compaction_window_tokens"] = win_val
    compact_at_val = getattr(args, "compact_at_tokens", None)
    if compact_at_val is not None:
        identity["compact_at_tokens"] = int(compact_at_val)
    resample_val = int(getattr(args, "max_resample_rounds", 0))
    if resample_val > 0:
        identity["max_resample_rounds"] = resample_val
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
    loss_mode: str = "dr_grpo",
    straggler_cutoff: float = 1.0,
    penalize_truncated_failures: bool = False,
    overlong_penalty_coef: float = 0.0,
    overlong_buffer_tokens: int = 0,
    max_response_tokens: int | None = None,
) -> dict[str, Any]:
    """Score all tasks in a step, preserve abort-never-zero, and compute group advantages.

    - In ``dr_grpo`` mode: keeps all candidates from valid non-faulted groups (including
      zero-variance groups with ``adv=0.0``) so ``kl_ref`` applies across all valid groups.
    - In ``cispo`` mode (CISPO-DAPO): applies truncated-failure masking (or penalization when
      ``penalize_truncated_failures=True``) + optional soft overlong penalty, drops zero-variance
      (``std == 0.0``) groups BEFORE wave planning/backward even when ``kl_coef == 0.0``,
      and computes batch-level sign-balanced denominators ``(z_pos, z_neg)``.
    - Excludes infra/build fault tasks (``INFRA_FAULT_STATUSES`` or ``infra_fault=True``)
      from gradients and metrics without incrementing ``consecutive_control_faults``.
    """
    if loss_mode not in LOSS_MODES:
        raise ValueError(f"Unsupported loss_mode: {loss_mode!r}")

    valid_items: list[tuple[Mapping[str, Any], dict[str, Any], float]] = []
    excluded_fault_tasks: list[dict[str, Any]] = []
    straggler_excluded_tasks: list[str] = []
    task_summaries: list[dict[str, Any]] = []
    all_rewards: list[float] = []
    all_passed: list[bool] = []
    metric_sums: dict[str, float] = {}
    metric_counts: dict[str, int] = {}
    valid_ok_count = 0
    trunc_count = 0
    total_cands = 0
    valid_groups = 0
    nonzero_var_groups = 0
    dropped_zero_var_groups = 0
    infra_excluded_count = 0
    consec_ctrl = consecutive_control_faults

    aligned_entries: list[tuple[Mapping[str, Any], Any, list[dict[str, Any]]]] = []
    for prompt, v_task in zip(step_prompts, vllm_tasks, strict=True):
        if v_task["task_id"] != prompt["id"]:
            raise RuntimeError(
                f"vLLM task order mismatch: expected {prompt['id']!r}, got {v_task['task_id']!r}"
            )
        if v_task.get("prompt_token_ids") is not None and prompt.get("prompt_ids") is not None:
            verify_prompt_token_alignment(v_task["prompt_token_ids"], prompt["prompt_ids"])

        if straggler_cutoff < 1.0 and any(
            c.get("stop_reason") == "straggler_cutoff" for c in v_task["candidates"]
        ):
            straggler_excluded_tasks.append(str(prompt["id"]))
            continue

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
        aligned_entries.append((prompt, prefilled_open, raw_v_cands))

    scored_outcomes: list[tuple[str, Any]] = [("", None)] * len(aligned_entries)

    def _score_task_worker(
        pos: int,
        prompt_item: Mapping[str, Any],
        prefilled_flag: Any,
        cands: list[dict[str, Any]],
    ) -> tuple[int, str, Any]:
        try:
            res = score_task_candidates(
                reward_backend,
                task_id=prompt_item["id"],
                step=global_step,
                policy_version=policy_version,
                candidates=cands,
                identity_box=identity_box,
                family=family,
                enable_thinking=enable_thinking,
                prefilled_open=prefilled_flag,
                prompt_text=prompt_item.get("prompt_text"),
                task_metadata=prompt_item.get("metadata"),
            )
            return pos, "ok", res
        except (RewardMeasurementFault, RewardSourceError) as exc:
            return pos, "exc", exc

    if aligned_entries:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, len(aligned_entries))
        ) as score_pool:
            futs = [
                score_pool.submit(_score_task_worker, pos, prompt_item, prefilled_flag, cands)
                for pos, (prompt_item, prefilled_flag, cands) in enumerate(aligned_entries)
            ]
            for fut in concurrent.futures.as_completed(futs):
                pos, tag, payload = fut.result()
                scored_outcomes[pos] = (tag, payload)

    for (prompt, _prefilled_open, raw_v_cands), (outcome_tag, outcome_val) in zip(
        aligned_entries, scored_outcomes, strict=True
    ):
        if outcome_tag == "exc":
            exc = outcome_val
            if isinstance(exc, RewardMeasurementFault):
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
            raise exc

        scored = outcome_val

        infra_errors = [
            (str(sc.get("status") or ""), str(sc.get("error") or ""))
            for sc in scored
            if str(sc.get("status") or "") in INFRA_FAULT_STATUSES or bool(sc.get("infra_fault"))
        ]
        if infra_errors:
            err_status, err_msg = infra_errors[0]
            infra_excluded_count += 1
            excluded_fault_tasks.append(
                {
                    "task_id": prompt["id"],
                    "level": prompt.get("level"),
                    "kind": err_status or "infra_fault",
                    "error": err_msg[:300],
                }
            )
            continue

        consec_ctrl = 0
        valid_groups += 1
        rewards = [float(sc["reward"]) for sc in scored]
        passed_flags = [bool(sc.get("passed", False)) for sc in scored]
        statuses = [str(sc["status"]) for sc in scored]
        response_lengths = [
            int(vc.get("token_count", len(vc.get("token_ids") or ()))) for vc in raw_v_cands
        ]
        trunc_flags = [
            bool(
                st == "truncated"
                or vc.get("truncated", False)
                or vc.get("stop_reason")
                in ("length", "max_length", "truncated_tool_call", "straggler_cutoff")
            )
            for st, vc in zip(statuses, raw_v_cands, strict=True)
        ]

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

        if loss_mode == "cispo":
            advs, rollout_masks, eff_rewards, has_signal, r_std = compute_dapo_group_advantages(
                rewards,
                trunc_flags,
                advantage_norm=advantage_norm,
                penalize_truncated_failures=penalize_truncated_failures,
                overlong_penalty_coef=overlong_penalty_coef,
                overlong_buffer_tokens=overlong_buffer_tokens,
                response_lengths=response_lengths,
                max_response_tokens=max_response_tokens,
                passed_flags=passed_flags,
            )
            has_pass_variance = 0 < sum(1 for p in passed_flags if p) < len(passed_flags)
            has_signal = bool(has_signal and has_pass_variance)
        else:
            advs, has_signal, r_std = compute_group_advantages(rewards, mode=advantage_norm)
            has_pass_variance = 0 < sum(1 for p in passed_flags if p) < len(passed_flags)
            has_signal = bool(has_signal and has_pass_variance)
            rollout_masks = [1.0] * len(advs)
            eff_rewards = rewards

        all_rewards.extend(eff_rewards)
        all_passed.extend(passed_flags)
        total_cands += len(scored)
        valid_ok_count += sum(1 for st in statuses if st == "ok")
        trunc_count += sum(1 for tf in trunc_flags if tf)

        if has_signal:
            nonzero_var_groups += 1
        elif loss_mode == "cispo":
            dropped_zero_var_groups += 1

        if loss_mode != "cispo" or has_signal:
            for vc, adv, mu in zip(raw_v_cands, advs, rollout_masks, strict=True):
                segs = vc.get("segments")
                if isinstance(segs, list) and len(segs) > 0:
                    seg_list = segs
                else:
                    seg_list = [vc]
                for seg in seg_list:
                    if "token_ids" in seg:
                        seg_toks = seg["token_ids"] or []
                        if not seg_toks:
                            continue
                    seg_mask = seg.get("assistant_mask")
                    if seg_mask is None and seg.get("completion_mask") is not None:
                        seg_mask = seg.get("completion_mask")
                    if seg_mask is not None and sum(int(m) for m in seg_mask) == 0:
                        continue
                    seg_vc = {
                        **vc,
                        **seg,
                        "rollout_mask": float(mu),
                        "rollout_policy_version": int(vc.get("policy_version", policy_version)),
                    }
                    valid_items.append((prompt, seg_vc, float(adv)))

        task_summaries.append(
            {
                "task_id": prompt["id"],
                "level": prompt.get("level"),
                "rewards": [round(r, 4) for r in eff_rewards],
                "rollout_masks": [float(mu) for mu in rollout_masks],
                "passed": passed_flags,
                "statuses": statuses,
                "mean_metrics": {
                    k: round(task_metric_sums[k] / task_metric_counts[k], 5)
                    for k in sorted(task_metric_sums)
                    if task_metric_counts[k] > 0
                },
                "std": round(r_std, 5),
                "has_signal": has_signal,
                "tokens": [int(vc.get("token_count", 0)) for vc in raw_v_cands],
            }
        )

    if valid_items:
        item_advs = [float(adv) for _, _, adv in valid_items]
        item_mus = [float(vc.get("rollout_mask", 1.0)) for _, vc, _ in valid_items]
        item_masks = [
            vc.get("assistant_mask")
            if vc.get("assistant_mask") is not None
            else (
                vc.get("completion_mask")
                if vc.get("completion_mask") is not None
                else [1] * len(vc.get("token_ids") or ([1] * max(0, int(vc.get("token_count", 0)))))
            )
            for _, vc, _ in valid_items
        ]
        z_pos, z_neg, global_active_tokens = compute_sign_balanced_denominators(
            item_advs, item_mus, item_masks
        )
    else:
        z_pos, z_neg, global_active_tokens = 0.0, 0.0, 0.0

    mean_reward = round(sum(all_rewards) / max(len(all_rewards), 1), 5)
    pass_rate = round(sum(1 for p in all_passed if p) / max(len(all_passed), 1), 4)
    mean_metrics = {
        k: round(metric_sums[k] / metric_counts[k], 5)
        for k in sorted(metric_sums)
        if metric_counts[k] > 0
    }

    return {
        "valid_items": valid_items,
        "excluded_fault_tasks": excluded_fault_tasks,
        "straggler_excluded_tasks": straggler_excluded_tasks,
        "task_summaries": task_summaries,
        "all_rewards": all_rewards,
        "all_passed": all_passed,
        "mean_reward": mean_reward,
        "pass_rate": pass_rate,
        "mean_metrics": mean_metrics,
        "valid_ok_count": valid_ok_count,
        "trunc_count": trunc_count,
        "total_cands": total_cands,
        "valid_groups": valid_groups,
        "nonzero_var_groups": nonzero_var_groups,
        "dropped_zero_var_groups": dropped_zero_var_groups,
        "infra_excluded_count": infra_excluded_count,
        "z_pos": z_pos,
        "z_neg": z_neg,
        "global_active_tokens": global_active_tokens,
        "consecutive_control_faults": consec_ctrl,
    }


score_and_group_vllm_rollouts = _collect_valid_step_items


def merge_scored_step_packs(acc: Mapping[str, Any], nxt: Mapping[str, Any]) -> dict[str, Any]:
    """Merge two scored step packs across dynamic-sampling resample rounds."""
    valid_items = list(acc["valid_items"]) + list(nxt["valid_items"])
    if valid_items:
        item_advs = [float(adv) for _, _, adv in valid_items]
        item_mus = [float(vc.get("rollout_mask", 1.0)) for _, vc, _ in valid_items]
        item_masks = [
            vc.get("assistant_mask")
            if vc.get("assistant_mask") is not None
            else (
                vc.get("completion_mask")
                if vc.get("completion_mask") is not None
                else [1] * len(vc.get("token_ids") or ([1] * max(0, int(vc.get("token_count", 0)))))
            )
            for _, vc, _ in valid_items
        ]
        z_pos, z_neg, global_active_tokens = compute_sign_balanced_denominators(
            item_advs, item_mus, item_masks
        )
    else:
        z_pos, z_neg, global_active_tokens = 0.0, 0.0, 0.0

    all_rewards = list(acc["all_rewards"]) + list(nxt["all_rewards"])
    all_passed = list(acc["all_passed"]) + list(nxt["all_passed"])
    acc_cands = max(int(acc.get("total_cands", 0)), 0)
    nxt_cands = max(int(nxt.get("total_cands", 0)), 0)
    merged_metrics: dict[str, float] = {}
    all_metric_keys = set(acc.get("mean_metrics") or {}) | set(nxt.get("mean_metrics") or {})
    for k in sorted(all_metric_keys):
        w_sum = 0.0
        w_tot = 0
        if k in (acc.get("mean_metrics") or {}) and acc_cands > 0:
            w_sum += float(acc["mean_metrics"][k]) * acc_cands
            w_tot += acc_cands
        if k in (nxt.get("mean_metrics") or {}) and nxt_cands > 0:
            w_sum += float(nxt["mean_metrics"][k]) * nxt_cands
            w_tot += nxt_cands
        if w_tot > 0:
            merged_metrics[k] = round(w_sum / w_tot, 5)

    return {
        "valid_items": valid_items,
        "excluded_fault_tasks": list(acc["excluded_fault_tasks"])
        + list(nxt["excluded_fault_tasks"]),
        "straggler_excluded_tasks": list(acc["straggler_excluded_tasks"])
        + list(nxt["straggler_excluded_tasks"]),
        "task_summaries": list(acc["task_summaries"]) + list(nxt["task_summaries"]),
        "all_rewards": all_rewards,
        "all_passed": all_passed,
        "mean_reward": round(sum(all_rewards) / max(len(all_rewards), 1), 5),
        "pass_rate": round(sum(1 for p in all_passed if p) / max(len(all_passed), 1), 4),
        "mean_metrics": merged_metrics,
        "valid_ok_count": int(acc["valid_ok_count"]) + int(nxt["valid_ok_count"]),
        "trunc_count": int(acc["trunc_count"]) + int(nxt["trunc_count"]),
        "total_cands": acc_cands + nxt_cands,
        "valid_groups": int(acc["valid_groups"]) + int(nxt["valid_groups"]),
        "nonzero_var_groups": int(acc["nonzero_var_groups"]) + int(nxt["nonzero_var_groups"]),
        "dropped_zero_var_groups": int(acc["dropped_zero_var_groups"])
        + int(nxt["dropped_zero_var_groups"]),
        "infra_excluded_count": int(acc.get("infra_excluded_count", 0))
        + int(nxt.get("infra_excluded_count", 0)),
        "z_pos": z_pos,
        "z_neg": z_neg,
        "global_active_tokens": global_active_tokens,
        "consecutive_control_faults": int(nxt["consecutive_control_faults"]),
    }


def accumulate_cispo_resample_step(
    initial_pack: dict[str, Any],
    *,
    loss_mode: str,
    min_mixed_groups: int,
    max_resample_rounds: int,
    stop_requested: bool,
    resample_once_fn: Callable[[int], dict[str, Any]],
) -> tuple[dict[str, Any], int]:
    """Accumulate valid CISPO groups across resample rounds until ``min_mixed_groups`` is met."""
    scored_pack = initial_pack
    resample_round = 0
    while (
        loss_mode == "cispo"
        and int(scored_pack["nonzero_var_groups"]) < int(min_mixed_groups)
        and resample_round < int(max_resample_rounds)
        and not stop_requested
    ):
        resample_round += 1
        res_scored = resample_once_fn(resample_round)
        scored_pack = merge_scored_step_packs(scored_pack, res_scored)
    return scored_pack, resample_round


def resolve_step_ipc_dir(
    ipc_dir: Path,
    step_num: int,
    *,
    round_idx: int = 0,
) -> tuple[Path, Path]:
    """Return ``(step_root_ipc_dir, round_ipc_dir)`` for rollout & resample isolation."""
    if int(round_idx) < 0:
        raise ValueError(f"round_idx must be >= 0, got {round_idx}")
    step_root = Path(ipc_dir) / f"step_{int(step_num):06d}"
    return step_root, step_root / f"round_{int(round_idx):02d}"


def resolve_eff_max_response_tokens(args: argparse.Namespace) -> int:
    """Resolve effective response length cap for soft overlong penalty shaping.

    Uses ``min(max_length, compaction_window_tokens)`` when ``max_segments > 1``,
    full trajectory budget ``max_length`` whenever ``max_turns > 1`` (not per-turn
    ``max_tokens``), and ``max_tokens`` only for single-turn rollouts.
    """
    compaction_window_tokens = int(getattr(args, "compaction_window_tokens", 32768))
    max_segments = int(getattr(args, "max_segments", 1))
    max_turns = int(getattr(args, "max_turns", 1))
    if max_segments > 1:
        return min(int(args.max_length), compaction_window_tokens)
    if max_turns > 1:
        return int(args.max_length)
    return int(args.max_tokens)


def _resolve_dynamic_segment_prompt(
    base_prompt: Mapping[str, Any],
    vc: Mapping[str, Any],
    *,
    processor: Any | None = None,
) -> Mapping[str, Any]:
    """Use per-segment dynamic ``prompt_ids`` when compaction created a new segment prompt."""
    import torch

    seg_pids = vc.get("prompt_ids")
    base_pids = base_prompt.get("prompt_ids")
    eff_prompt: Mapping[str, Any] = base_prompt
    if seg_pids is not None and (base_pids is None or list(seg_pids) != list(base_pids)):
        pids_list = [int(t) for t in seg_pids]
        eff_prompt = {
            **base_prompt,
            "prompt_ids": pids_list,
            "batch": {
                "input_ids": torch.tensor([pids_list], dtype=torch.long),
                "attention_mask": torch.ones((1, len(pids_list)), dtype=torch.long),
            },
        }
    tool_img_paths = vc.get("tool_image_paths")
    if tool_img_paths:
        return augment_prompt_batch_with_tool_images(
            eff_prompt, tool_img_paths, processor=processor
        )
    return eff_prompt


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
    loss_mode: str = "dr_grpo",
    clip_eps_low: float = 0.20,
    clip_eps_high: float = 0.30,
    z_pos: float | None = None,
    z_neg: float | None = None,
    global_active_tokens: float | None = None,
    train_policy_version: int | None = None,
    async_prefetch: bool = False,
    is_multiturn: bool = False,
) -> dict[str, Any]:
    """Run sequential micro-batch backward with Dr. GRPO or Masked Sign-Balanced CISPO-DAPO."""
    import torch

    if batch_denom < 1:
        raise ValueError("batch_denom must be >= 1")
    if loss_mode not in LOSS_MODES:
        raise ValueError(f"Unsupported loss_mode: {loss_mode!r}")
    lp_fn = logprobs_fn or completion_logprobs_fast
    if load_routed_fn is None and r3_mode == "replay" and r3 is not None:
        import numpy as np

        load_routed_fn = lambda p: np.load(p)  # noqa: E731

    if not valid_items or (nonzero_var_groups == 0 and (kl_coef == 0.0 or loss_mode == "cispo")):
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
            "z_pos": 0.0,
            "z_neg": 0.0,
        }

    eff_z_pos = float(z_pos) if z_pos is not None else 0.0
    eff_z_neg = float(z_neg) if z_neg is not None else 0.0
    eff_global_active = float(global_active_tokens) if global_active_tokens is not None else 0.0
    if z_pos is None or z_neg is None or global_active_tokens is None:
        c_zp, c_zn, c_act = compute_sign_balanced_denominators(
            [float(adv) for _, _, adv in valid_items],
            [float(vc.get("rollout_mask", 1.0)) for _, vc, _ in valid_items],
            [
                vc.get("assistant_mask")
                if vc.get("assistant_mask") is not None
                else (
                    vc.get("completion_mask")
                    if vc.get("completion_mask") is not None
                    else [1] * len(vc["token_ids"])
                )
                for _, vc, _ in valid_items
            ],
        )
        if z_pos is None:
            eff_z_pos = c_zp
        if z_neg is None:
            eff_z_neg = c_zn
        if global_active_tokens is None:
            eff_global_active = c_act

    if loss_mode == "cispo" and eff_z_pos == 0.0 and eff_z_neg == 0.0 and kl_coef == 0.0:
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
            "z_pos": eff_z_pos,
            "z_neg": eff_z_neg,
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

    use_global_active_dr_grpo = loss_mode == "dr_grpo" and (
        token_norm == "global_active" or (is_multiturn and token_norm == "fixed_budget")
    )

    try:
        for item_idx, (prompt, vc, adv) in enumerate(valid_items):
            mu = float(vc.get("rollout_mask", 1.0))
            # Skip zero-contribution items ONLY when both effective advantage==0 and kl_coef==0
            if (adv == 0.0 or mu == 0.0) and kl_coef == 0.0:
                continue
            tok_ids = vc["token_ids"]
            beh_lps = vc["old_logprobs"]
            assistant_mask = vc.get("assistant_mask")
            if assistant_mask is None and vc.get("completion_mask") is not None:
                assistant_mask = vc.get("completion_mask")
            eff_prompt = _resolve_dynamic_segment_prompt(prompt, vc, processor=processor)
            snap = None
            if r3_mode == "replay" and r3 is not None:
                routed = load_routed_fn(vc["routed_experts_path"])
                snap = vllm_routed_experts_to_r3_snapshot(
                    routed,
                    router_keys_by_layer=r3.router_indices,
                    layout=moe_layout if moe_layout is not None else INKLING2_MINI_LAYOUT,
                    as_torch=True,
                )

            # 1. Reference logprobs ALWAYS at T = 1.0 under identical R3 routing (skip when kl_coef == 0.0)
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

            rollout_pv = vc.get("rollout_policy_version", vc.get("policy_version"))
            diag = cross_engine_parity_diagnostics(
                beh_lps,
                learner_old_lp_temp.float().cpu().tolist(),
                off_policy_cfg,
                mask=assistant_mask,
                rollout_policy_version=rollout_pv,
                train_policy_version=train_policy_version,
                async_prefetch=async_prefetch,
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

            if loss_mode == "cispo":
                scaled_loss, loss_m = cispo_sequence_loss(
                    new_logprobs=new_lp_temp,
                    behavior_logprobs=beh_lps,
                    advantage=adv,
                    rollout_mask=mu,
                    assistant_mask=assistant_mask,
                    z_pos=eff_z_pos,
                    z_neg=eff_z_neg,
                    eps_low=clip_eps_low,
                    eps_high=clip_eps_high,
                    kl_coef=kl_coef,
                    new_logprobs_t1=new_lp_t1 if kl_coef > 0.0 else None,
                    ref_logprobs_t1=ref_lp_t1,
                    global_active_tokens=eff_global_active,
                )
                eff_loss_batch_denom = 1.0
            else:
                if ref_lp_t1 is None:
                    ref_lp_t1 = new_lp_t1.detach()
                eff_token_norm = "global_active" if use_global_active_dr_grpo else token_norm
                eff_batch_denom = 1 if use_global_active_dr_grpo else batch_denom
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
                    token_norm=eff_token_norm,
                    max_tokens=max_tokens,
                    batch_denom=eff_batch_denom,
                    assistant_mask=assistant_mask,
                    global_active_tokens=eff_global_active if use_global_active_dr_grpo else None,
                )
                eff_loss_batch_denom = float(eff_batch_denom)

            if r3_mode == "replay" and r3 is not None and gradient_checkpointing:
                r3.set_phase("backward")
            scaled_loss.backward()
            if r3_mode == "replay" and r3 is not None:
                if gradient_checkpointing:
                    r3.verify_bwd_empty()
                r3.stop()

            items_processed += 1
            agg_pg_loss += loss_m["pg_loss"] / eff_loss_batch_denom
            agg_kl_ref_loss += loss_m["kl_loss"] / eff_loss_batch_denom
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
    if nonzero_var_groups > 0 and items_processed > 0 and len(grads) != len(trainable):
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

    if grad_norm == 0.0 and (nonzero_var_groups == 0 or items_processed == 0):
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
            "z_pos": eff_z_pos,
            "z_neg": eff_z_neg,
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
        "z_pos": eff_z_pos,
        "z_neg": eff_z_neg,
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


def should_use_per_rollout_async(args: argparse.Namespace) -> bool:
    """Enable per-rollout async workers only when multi-turn, compaction, or straggler cutoff requires it."""
    return bool(
        int(getattr(args, "max_turns", 1)) > 1
        or int(getattr(args, "max_segments", 1)) > 1
        or float(getattr(args, "straggler_cutoff", 1.0)) < 1.0
        or getattr(args, "compact_at_tokens", None) is not None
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
        if (
            not getattr(args, "_reasoning_effort_explicit", True)
            and args.enable_thinking is not False
        ):
            args.reasoning_effort = "high"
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

    resolved_vllm_urls = list(
        getattr(args, "resolved_vllm_urls", None)
        or normalize_vllm_urls(args.vllm_url, getattr(args, "vllm_urls", None))
    )
    vllm_pool = VLLMEndpointPool(resolved_vllm_urls)
    vllm_health = wait_for_vllm(
        resolved_vllm_urls[0], timeout_s=args.vllm_timeout, vllm_pid=args.vllm_pid or None
    )
    validate_vllm_worker_health(vllm_health, family=family, effective_r3_mode=effective_r3_mode)
    for extra_url in resolved_vllm_urls[1:]:
        extra_health = wait_for_vllm(extra_url, timeout_s=args.vllm_timeout)
        validate_vllm_worker_health(
            extra_health, family=family, effective_r3_mode=effective_r3_mode
        )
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
    prompt_cache_lock = threading.Lock()

    def get_encoded_prompt(row: Mapping[str, Any]) -> dict[str, Any]:
        tid = str(row.get("id") or row["task_id"])
        with prompt_cache_lock:
            if tid in prompt_cache:
                return prompt_cache[tid]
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
                if extra_key in row and row[extra_key] is not None and extra_key not in cand_meta:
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
    loss_mode = str(getattr(args, "loss_mode", "dr_grpo"))
    clip_eps_low = float(getattr(args, "clip_eps_low", 0.20))
    clip_eps_high = float(getattr(args, "clip_eps_high", 0.30))
    straggler_cutoff = float(getattr(args, "straggler_cutoff", 1.0))
    straggler_grace_seconds = float(getattr(args, "straggler_grace_seconds", 0.0))
    rollout_concurrency = int(getattr(args, "rollout_concurrency", 2))
    compaction_window_tokens = int(getattr(args, "compaction_window_tokens", 32768))
    compact_at_tokens = getattr(args, "compact_at_tokens", None)
    max_segments = int(getattr(args, "max_segments", 1))
    async_prefetch = bool(getattr(args, "async_prefetch", False))
    max_resample_rounds = int(getattr(args, "max_resample_rounds", 0))
    min_mixed_groups = int(getattr(args, "min_mixed_groups", 1))
    penalize_truncated_failures = bool(getattr(args, "penalize_truncated_failures", False))
    overlong_penalty_coef = float(getattr(args, "overlong_penalty_coef", 0.0))
    overlong_buffer_tokens = int(getattr(args, "overlong_buffer_tokens", 0))
    eff_max_response_tokens = resolve_eff_max_response_tokens(args)
    use_per_rollout_async = should_use_per_rollout_async(args)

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
        vllm_dir_for_step: Path | None,
        _adapter_name: str | None,
        rows_for_step: Sequence[Mapping[str, Any]],
        *,
        round_idx: int = 0,
    ) -> dict[str, Any]:
        prompts_for_step = [get_encoded_prompt(r) for r in rows_for_step]
        step_root_ipc_dir, step_ipc = resolve_step_ipc_dir(ipc_dir, step_num, round_idx=round_idx)
        rollout_seed = int(args.seed) + int(round_idx) * 10007
        if int(getattr(args, "max_turns", 1)) > 1 or use_per_rollout_async:

            def _gen_on_ep(req_body: dict[str, Any], _ep_idx: int, ep_url: str) -> dict[str, Any]:
                resp = http_json(
                    f"{ep_url.rstrip('/')}/generate", req_body, timeout=args.vllm_timeout
                )
                v_task = resp["tasks"][0]
                return {
                    "prompt_token_ids": v_task.get("prompt_token_ids"),
                    "candidate": v_task["candidates"][0],
                    "elapsed_seconds": float(resp.get("elapsed_seconds", 0.0)),
                    "output_tokens": int(
                        resp.get(
                            "total_output_tokens",
                            len(v_task["candidates"][0].get("token_ids", [])),
                        )
                    ),
                    "adapter_name": resp.get("adapter_name"),
                }

            if use_per_rollout_async:
                resp = run_async_per_rollout_step(
                    rollout_turn_fn=_gen_on_ep,
                    tool_executor=tool_client,
                    tokenize_fn=_tokenize_tool_text,
                    global_step=step_num,
                    policy_version=pv_for_step,
                    active_vllm_dir=vllm_dir_for_step,
                    step_prompts=prompts_for_step,
                    reasoning_effort=args.reasoning_effort,
                    group_size=args.group_size,
                    seed=rollout_seed,
                    r3_mode=effective_r3_mode,
                    step_ipc_dir=step_ipc,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    max_tokens=args.max_tokens,
                    max_length=args.max_length,
                    max_turns=int(args.max_turns),
                    rollout_concurrency=rollout_concurrency,
                    straggler_cutoff=straggler_cutoff,
                    straggler_grace_seconds=straggler_grace_seconds,
                    compaction_window_tokens=compaction_window_tokens,
                    compact_at_tokens=compact_at_tokens,
                    max_segments=max_segments,
                    family=family,
                    enable_thinking=args.enable_thinking,
                    processor=processor,
                    endpoint_pool=vllm_pool,
                    max_consecutive_identical_tool_calls=int(
                        getattr(args, "max_consecutive_identical_tool_calls", 2)
                    ),
                    max_images_per_rollout=getattr(args, "max_images_per_rollout", None),
                )
            else:

                def _gen_pooled(req_body: dict[str, Any]) -> dict[str, Any]:
                    with vllm_pool.lease() as (_idx, ep_url):
                        return http_json(
                            f"{ep_url.rstrip('/')}/generate", req_body, timeout=args.vllm_timeout
                        )

                resp = run_multiturn_rollout_step(
                    generate_fn=_gen_pooled,
                    tool_executor=tool_client,
                    tokenize_fn=_tokenize_tool_text,
                    global_step=step_num,
                    policy_version=pv_for_step,
                    active_vllm_dir=vllm_dir_for_step,
                    step_prompts=prompts_for_step,
                    reasoning_effort=args.reasoning_effort,
                    group_size=args.group_size,
                    seed=rollout_seed,
                    r3_mode=effective_r3_mode,
                    step_ipc_dir=step_ipc,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    max_tokens=args.max_tokens,
                    max_length=args.max_length,
                    max_turns=int(args.max_turns),
                    family=family,
                    enable_thinking=args.enable_thinking,
                    processor=processor,
                    max_consecutive_identical_tool_calls=int(
                        getattr(args, "max_consecutive_identical_tool_calls", 2)
                    ),
                    max_images_per_rollout=getattr(args, "max_images_per_rollout", None),
                )
        else:
            vllm_req = build_vllm_rollout_request(
                global_step=step_num,
                policy_version=pv_for_step,
                active_vllm_dir=vllm_dir_for_step,
                step_prompts=prompts_for_step,
                reasoning_effort=args.reasoning_effort,
                group_size=args.group_size,
                seed=rollout_seed,
                r3_mode=effective_r3_mode,
                step_ipc_dir=step_ipc,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                max_tokens=args.max_tokens,
                family=family,
                enable_thinking=args.enable_thinking,
            )
            with vllm_pool.lease() as (_idx, ep_url):
                resp = http_json(
                    f"{ep_url.rstrip('/')}/generate", vllm_req, timeout=args.vllm_timeout
                )
            resp.setdefault("rollout_policy_version", int(pv_for_step))
        return {
            "step_prompts": prompts_for_step,
            "vllm_resp": resp,
            "step_ipc_dir": step_root_ipc_dir,
            "round_ipc_dir": step_ipc,
        }

    prefetcher: AsyncBatchPrefetcher | None = None
    if async_prefetch and start_global_step < target_end_step:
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
            adapter_name=f"policy-v{int(cursor_state['policy_version']):06d}",
        )

    try:
        for global_step in range(start_global_step + 1, target_end_step + 1):
            if stop_requested:
                break
            t_step0 = time.perf_counter()

            if prefetcher is not None:
                ready = prefetcher.pop_ready()
                # CRITICAL: commit cursor advancement ONLY now that batch enters training!
                commit_prefetch_cursor(cursor_state, ready["after_cursor"])
                rollout_pv = int(ready["rollout_policy_version"])
                step_rows = ready["step_rows"]
                pack_out = ready["vllm_resp"]
                step_prompts = pack_out["step_prompts"]
                vllm_resp = pack_out["vllm_resp"]
                step_ipc_dir = pack_out["step_ipc_dir"]
                last_loaded_vllm_dir = ready["vllm_dir"]
                if global_step < target_end_step and not stop_requested:
                    prefetcher.enqueue(
                        global_step=global_step + 1,
                        policy_version=int(cursor_state["policy_version"]),
                        vllm_dir=active_vllm_dir,
                        adapter_name=f"policy-v{int(cursor_state['policy_version']):06d}",
                    )
            else:
                step_rows = select_step_rows(
                    curriculum_rows,
                    cursor_state=cursor_state,
                    batch_tasks=args.batch_tasks,
                    seed=args.seed,
                )
                rollout_pv = int(cursor_state["policy_version"])
                pack_out = _run_rollout_for_step(
                    global_step,
                    rollout_pv,
                    active_vllm_dir,
                    f"policy-v{rollout_pv:06d}",
                    step_rows,
                )
                step_prompts = pack_out["step_prompts"]
                vllm_resp = pack_out["vllm_resp"]
                step_ipc_dir = pack_out["step_ipc_dir"]
                last_loaded_vllm_dir = active_vllm_dir

            t_roll = float(vllm_resp["elapsed_seconds"])
            protected_after_rollout: set[Path] = {active_vllm_dir}
            if prefetcher is not None and prefetcher.inflight_vllm_dir is not None:
                protected_after_rollout.add(prefetcher.inflight_vllm_dir)
            if args.sanity_probe and int(cursor_state["policy_version"]) < 1:
                protected_after_rollout.add(vllm_v0_path)
            prune_staging_adapters(
                staging_dir,
                keep_last=args.staging_keep_last,
                protected=protected_after_rollout,
            )

            # 2. Canonical reward scoring (never routing truncated prose; abort-never-zero)
            t_score = 0.0
            t_sc0 = time.perf_counter()
            scored_pack = _collect_valid_step_items(
                step_prompts=step_prompts,
                vllm_tasks=vllm_resp["tasks"],
                reward_backend=reward_backend,
                global_step=global_step,
                policy_version=rollout_pv,
                advantage_norm=args.advantage_norm,
                on_control_fault=args.on_control_fault,
                max_consecutive_control_faults=args.max_consecutive_control_faults,
                identity_box=identity_box,
                consecutive_control_faults=consecutive_control_faults,
                family=family,
                enable_thinking=args.enable_thinking,
                loss_mode=loss_mode,
                straggler_cutoff=straggler_cutoff,
                penalize_truncated_failures=penalize_truncated_failures,
                overlong_penalty_coef=overlong_penalty_coef,
                overlong_buffer_tokens=overlong_buffer_tokens,
                max_response_tokens=eff_max_response_tokens,
            )
            t_score += time.perf_counter() - t_sc0
            consecutive_control_faults = scored_pack["consecutive_control_faults"]

            # DAPO dynamic sampling: accumulate mixed-signal groups across resample rounds
            def _resample_once(round_idx: int) -> dict[str, Any]:
                nonlocal consecutive_control_faults, step_prompts, vllm_resp, rollout_pv
                nonlocal t_roll, t_score
                res_rows = (
                    prefetcher.select_resample_rows()
                    if prefetcher is not None
                    else select_step_rows(
                        curriculum_rows,
                        cursor_state=cursor_state,
                        batch_tasks=args.batch_tasks,
                        seed=args.seed + round_idx * 10007,
                    )
                )
                res_pv = int(cursor_state["policy_version"])
                res_pack = _run_rollout_for_step(
                    global_step,
                    res_pv,
                    active_vllm_dir,
                    f"policy-v{res_pv:06d}",
                    res_rows,
                    round_idx=round_idx,
                )
                t_roll += float(res_pack["vllm_resp"]["elapsed_seconds"])
                t_res_sc0 = time.perf_counter()
                res_scored = _collect_valid_step_items(
                    step_prompts=res_pack["step_prompts"],
                    vllm_tasks=res_pack["vllm_resp"]["tasks"],
                    reward_backend=reward_backend,
                    global_step=global_step,
                    policy_version=res_pv,
                    advantage_norm=args.advantage_norm,
                    on_control_fault=args.on_control_fault,
                    max_consecutive_control_faults=args.max_consecutive_control_faults,
                    identity_box=identity_box,
                    consecutive_control_faults=consecutive_control_faults,
                    family=family,
                    enable_thinking=args.enable_thinking,
                    loss_mode=loss_mode,
                    straggler_cutoff=straggler_cutoff,
                    penalize_truncated_failures=penalize_truncated_failures,
                    overlong_penalty_coef=overlong_penalty_coef,
                    overlong_buffer_tokens=overlong_buffer_tokens,
                    max_response_tokens=eff_max_response_tokens,
                )
                t_score += time.perf_counter() - t_res_sc0
                consecutive_control_faults = res_scored["consecutive_control_faults"]
                if res_scored["nonzero_var_groups"] > 0:
                    step_prompts = res_pack["step_prompts"]
                    vllm_resp = res_pack["vllm_resp"]
                    rollout_pv = res_pv
                return res_scored

            scored_pack, resample_rounds_used = accumulate_cispo_resample_step(
                scored_pack,
                loss_mode=loss_mode,
                min_mixed_groups=min_mixed_groups,
                max_resample_rounds=max_resample_rounds,
                stop_requested=stop_requested,
                resample_once_fn=_resample_once,
            )

            if prefetcher is not None and not prefetcher.has_inflight:
                if resample_rounds_used > 0:
                    commit_prefetch_cursor(cursor_state, prefetcher.shadow_cursor)
                if global_step < target_end_step and not stop_requested:
                    prefetcher.enqueue(
                        global_step=global_step + 1,
                        policy_version=int(cursor_state["policy_version"]),
                        vllm_dir=active_vllm_dir,
                        adapter_name=f"policy-v{int(cursor_state['policy_version']):06d}",
                    )

            # 3. Trainer HF BF16 backward + optimizer + scheduler step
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
                loss_mode=loss_mode,
                clip_eps_low=clip_eps_low,
                clip_eps_high=clip_eps_high,
                z_pos=scored_pack["z_pos"],
                z_neg=scored_pack["z_neg"],
                global_active_tokens=scored_pack["global_active_tokens"],
                train_policy_version=int(cursor_state["policy_version"]),
                async_prefetch=async_prefetch,
                is_multiturn=(int(getattr(args, "max_turns", 1)) > 1 or max_segments > 1),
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
                        f"{resolved_vllm_urls[0].rstrip('/')}/probe",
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
                if prefetcher is not None and prefetcher.inflight_vllm_dir is not None:
                    protected_after_export.add(prefetcher.inflight_vllm_dir)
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
                "loss_mode": loss_mode,
                "rollout_policy_version": rollout_pv,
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
                "z_pos": round(float(bwd_res.get("z_pos", 0.0)), 4),
                "z_neg": round(float(bwd_res.get("z_neg", 0.0)), 4),
                "excluded_faults": scored_pack["excluded_fault_tasks"],
                "infra_excluded_count": int(scored_pack.get("infra_excluded_count", 0)),
                "resample_rounds_used": resample_rounds_used,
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
        if prefetcher is not None:
            prefetcher.close(wait=False)
        signal.signal(signal.SIGTERM, prev_sigterm)
        if r3 is not None:
            r3.remove()
        if args.signal_exit_on_done and hasattr(reward_backend, "signal_exit"):
            reward_backend.signal_exit()
        reward_backend.close()
        wb.finish()
        for url in resolved_vllm_urls:
            try:
                http_json(f"{url.rstrip('/')}/shutdown", {}, timeout=10.0)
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
