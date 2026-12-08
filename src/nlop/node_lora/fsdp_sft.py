"""Single-node multi-GPU FSDP2 SFT / Thinking-RFT LoRA workflow (``node_sft_rft``).

Key invariants:
  1. True ``DP=world_size`` across all FSDP2 ranks (e.g. 8 heterogeneous sequences
     per wave on 8 GPUs) with exact global token-mean CE loss weighting
     ``(local_sup_tokens / global_sup_tokens) * world_size`` cancelling FSDP2's
     ``1 / world_size`` gradient average.
  2. Uneven final training/eval waves are padded with zero-weight dummy forwards/backwards
     so all ranks execute identical NCCL/FSDP2 collective counts without deadlocking.
  3. Strict ``-100`` prompt/image token masking via family SFT rendering (preserving
     assistant EOS ``<|user|>`` without doubling and preventing ``\\n+\\n`` BPE merges)
     plus ``logits_to_keep`` or chunked ``lm_head`` completion-only CE loss.
  4. Collective fail-closed checks on nonfinite loss/gradients before ``optimizer.step()``,
     ``clip_grad_norm_`` via ``.full_tensor().item()``, non-fatal W&B logging on rank 0,
     held-out eval before & after training, in-place FSDP2 saved/reloaded adapter logit
     parity check (``rtol=1e-5, atol=1e-5``), and atomic ``adapter/`` + ``adapter-vllm/``
     export with SHA-256 verification.

Importing this module uses ONLY the Python standard library and stdlib-only
``nlop`` modules; ``torch``, ``transformers``, ``peft``, ``vllm``,
``numpy``, ``PIL``, ``safetensors``, and ``wandb`` are never imported at import time.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import hashlib
import json
import math
import os
import random
import re
import signal
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, TypeVar

from nlop.data import (
    _DEFAULT_OWNED_OUTPUT_NAMES,
    PackedSequenceStream,
    build_loss_labels,
    build_mm_token_type_ids,
    extract_row_image_paths,
    extract_row_system_prompt,
    extract_row_tool_declarations,
    load_rows,
    normalize_messages_sft_row,
    prepare_output_directory,
)
from nlop.inkling import (
    ATTN_IMPLEMENTATIONS,
    INKLING_END_MESSAGE_TOKEN,
    INKLING_END_SAMPLING_TOKEN,
    INKLING_MODEL_MARKER,
    INKLING_TEXT_MARKER,
    VISION_LORA_SCOPES,
    build_inkling_multiturn_hf_prompt,
    history_clean_text,
)
from nlop.inkling import (
    normalize_reasoning_effort as normalize_inkling_effort,
)
from nlop.model_families import (
    FP8_MODES,
    IMAGE_RESOLUTION_MODES,
    MODEL_FAMILIES,
    ModelFamilyAdapter,
    _filter_apply_chat_template_kwargs,
    build_image_processor_kwargs,
    detect_model_family,
    encode_qwen4_sft_tokens_and_labels,
    is_native_qwen4_processor,
    normalize_family_thinking_kwargs,
    normalize_qwen4_reasoning_effort,
    render_family_sft_pair,
    resolve_inkling_effort,
    resolve_model_family,
    resolve_trust_remote_code,
)
from nlop.node_lora.fsdp_loader import (
    _param_local_view,
    _run_rank0_and_broadcast_error,
    build_fsdp2_lora_model,
    gather_and_save_peft_adapter,
    inspect_fsdp_sft_checkpoint,
    load_adapter_into_fsdp2,
    load_fsdp_sft_checkpoint,
    save_fsdp_sft_checkpoint,
    save_on_cpu,
)
from nlop.node_lora.glm5_patches import (
    normalize_glm5_reasoning_effort,
    render_glm5_sft_pair,
)
from nlop.node_lora.inkling2_patches import (
    INKLING2_DEFAULT_LM_HEAD_CHUNK_SIZE,
    NODE_LORA_TARGET_PRESETS,
    chunked_lm_head_ce_loss_for_model,
    should_use_chunked_lm_head,
)
from nlop.rl_lora.checkpoint import CheckpointError
from nlop.rl_lora.vllm_train import cosine_warmup_lr_multiplier
from nlop.telemetry import OptionalWandbLogger, atomic_write_json

T = TypeVar("T")


# ---------------------------------------------------------------------------
# CPU-only CLI parser (compatible with torchrun and nlop.workflows)
# ---------------------------------------------------------------------------


def arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Single-node multi-GPU FSDP2 SFT / Thinking-RFT LoRA trainer (node_sft_rft)."
    )
    parser.add_argument(
        "--model",
        "--weights",
        dest="model",
        required=True,
        help="Pinned model ID or local weights directory (e.g. GLM-5.3-Flash).",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Immutable 40-character hexadecimal Hub commit SHA (optional for local weight dirs).",
    )
    parser.add_argument("--run-name", default="node-sft-rft")
    parser.add_argument(
        "--output-dir",
        "--out-dir",
        dest="output_dir",
        type=Path,
        required=True,
        help="Output directory for config, metrics, adapter/, and adapter-vllm/.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Dataset directory containing root-level *.jsonl splits and relative images.",
    )
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Global batch size per optimizer step across DP=world_size FSDP2 ranks.",
    )
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--min-lr",
        type=float,
        default=None,
        help="Minimum cosine LR floor (defaults to min(1e-5, lr)).",
    )
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=12288)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-image-pixels", type=int, default=256 * 28 * 28)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=None)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument(
        "--reasoning-effort",
        default="low",
        help="Reasoning effort (for GLM-5.3: strictly one of {'low', 'high', 'max'}; default 'low').",
    )
    parser.add_argument(
        "--per-row-reasoning-effort",
        action="store_true",
        default=False,
        help="Honor per-row 'reasoning_effort' when present (fallback to --reasoning-effort).",
    )
    parser.add_argument(
        "--raw-completion",
        action="store_true",
        help="Supervise raw thinking-trace completions (RFT) preserving/appending EOS.",
    )
    parser.add_argument(
        "--lazy-encode",
        action="store_true",
        help="Encode training rows lazily per step instead of materializing all rows in host RAM.",
    )
    parser.add_argument(
        "--pack-sequences",
        action="store_true",
        help="Pack text-only sequences up to --max-length with cross-document -100 boundaries.",
    )
    parser.add_argument(
        "--loss-mode",
        choices=("assistant", "full_document"),
        default="assistant",
        help="Token supervision mode ('assistant' masks prompt to -100; 'full_document' supervises all tokens).",
    )
    parser.add_argument(
        "--sft-all-turns",
        action="store_true",
        default=False,
        help=(
            "Supervise all assistant turns (preserving historical <think> blocks) on "
            "multi-turn 'messages' rows."
        ),
    )
    parser.add_argument(
        "--full-ft",
        action="store_true",
        default=False,
        help="Train full model weights under FSDP2 instead of PEFT LoRA adapters.",
    )
    parser.add_argument(
        "--save-on-cpu",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Use rank-0 CPU-offloaded StateDictOptions for final HF safetensors export "
            "(auto-enabled for --full-ft)."
        ),
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable activation/gradient checkpointing (default: on).",
    )
    parser.add_argument(
        "--activation-offload",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Wrap forward/loss construction in torch.autograd.graph.save_on_cpu(pin_memory=True) "
            "to offload gradient-checkpoint boundary activations to pinned CPU RAM (default: off)."
        ),
    )
    parser.add_argument(
        "--fsdp-cpu-offload",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Pass CPUOffloadPolicy(pin_memory=True) to FSDP2 fully_shard() so sharded parameters "
            "and gradients reside in pinned CPU RAM between layer passes (default: off)."
        ),
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=0,
        help="Save an atomic step-boundary checkpoint every N steps (0 disables periodic saves; SIGTERM still drains).",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Atomic step-boundary FSDP2 SFT checkpoint directory for full-state training resume.",
    )
    parser.add_argument(
        "--init-adapter",
        type=Path,
        default=None,
        help="Optional HF PEFT LoRA directory for adapter-only warm-start (fresh optimizer/RNG).",
    )
    parser.add_argument(
        "--export-vllm-adapter",
        action="store_true",
        default=True,
        help="Export verified BF16 vLLM-remapped adapter under output/adapter-vllm (default on).",
    )
    parser.add_argument(
        "--no-export-vllm-adapter",
        dest="export_vllm_adapter",
        action="store_false",
    )
    parser.add_argument("--eval-limit", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)

    # Model family & control-plane compatibility flags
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
    parser.add_argument("--completion-only-logits", choices=("auto", "on", "off"), default="on")
    parser.add_argument(
        "--lm-head-chunk-size",
        type=int,
        default=INKLING2_DEFAULT_LM_HEAD_CHUNK_SIZE,
        help="Token chunk size for chunked lm_head + logit_softcap CE loss on large-vocab models.",
    )
    think_group = parser.add_mutually_exclusive_group()
    think_group.add_argument(
        "--enable-thinking", dest="enable_thinking", action="store_true", default=None
    )
    think_group.add_argument("--no-thinking", dest="enable_thinking", action="store_false")

    # Optional non-fatal W&B logging on rank 0
    parser.add_argument(
        "--wandb-project",
        "--project",
        dest="wandb_project",
        default=None,
        help="Optional W&B project name; leave unset to disable W&B.",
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

    if args.revision is not None:
        if not re.fullmatch(r"[0-9a-fA-F]{40}", args.revision):
            parser.error("--revision must be an immutable 40-character hexadecimal commit SHA")
        args.revision = args.revision.lower()

    for name, low, high in (
        ("steps", 1, 100_000),
        ("batch_size", 1, 256),
        ("max_length", 128, 262144),
        ("max_new_tokens", 1, 32768),
        ("lora_rank", 1, 512),
        ("lm_head_chunk_size", 1, 16384),
        ("eval_limit", 1, 1024),
        ("seed", 0, 2**63 - 1),
    ):
        val = getattr(args, name)
        if not low <= val <= high:
            parser.error(f"--{name.replace('_', '-')} must be in {low}..{high}")

    if args.warmup_steps < 0:
        parser.error("--warmup-steps must be >= 0")
    if args.save_every < 0:
        parser.error("--save-every must be >= 0")
    if args.resume is not None and args.init_adapter is not None:
        parser.error("--resume and --init-adapter are mutually exclusive")
    if args.full_ft and args.init_adapter is not None:
        parser.error("--full-ft and --init-adapter are mutually exclusive")
    if args.lora_alpha is None:
        args.lora_alpha = args.lora_rank * 2
    if not 1 <= args.lora_alpha <= 2048:
        parser.error("--lora-alpha must be in 1..2048")

    if args.min_lr is None:
        args.min_lr = min(1e-5, args.lr) if math.isfinite(args.lr) and args.lr > 0 else 0.0

    if not math.isfinite(args.lr) or not 0.0 < args.lr <= 0.1:
        parser.error("--lr must be finite and in (0, 0.1]")
    if not math.isfinite(args.min_lr) or not 0.0 <= args.min_lr <= args.lr:
        parser.error("--min-lr must be finite and in [0, lr]")
    if not math.isfinite(args.max_grad_norm) or not 0.0 < args.max_grad_norm <= 100.0:
        parser.error("--max-grad-norm must be finite and in (0, 100]")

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
        elif "inkling" in str(args.model).lower() or any(
            tok in str(args.model).lower() for tok in ("qwen3", "qwen3.5", "qwen3_5", "goedel")
        ):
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

    return args


# ---------------------------------------------------------------------------
# Pure-Python DP=world_size token-mean loss weighting & wave planning
# ---------------------------------------------------------------------------


def compute_dp_token_loss_weight(
    local_sup_tokens: int,
    global_sup_tokens: int,
    world_size: int,
) -> float:
    """Exact per-rank FSDP2 loss multiplier for global token-mean cross-entropy.

    FSDP2 averages per-rank gradients by ``1 / world_size``. Scaling rank ``r``'s
    mean token CE loss ``L_r`` by ``(n_r / N_global) * world_size`` makes the
    FSDP2-averaged gradient equal ``sum_r (n_r / N_global) * grad(L_r)`` — exact
    global token-mean CE across heterogeneous sequence lengths on all ``world_size``
    ranks. Dummy padding slots have ``local_sup_tokens == 0`` -> weight ``0.0``.
    """
    if type(local_sup_tokens) is not int or local_sup_tokens < 0:
        raise ValueError(f"local_sup_tokens must be a non-negative int, got {local_sup_tokens!r}")
    if type(global_sup_tokens) is not int or global_sup_tokens <= 0:
        raise ValueError(f"global_sup_tokens must be a positive int, got {global_sup_tokens!r}")
    if type(world_size) is not int or world_size < 1:
        raise ValueError(f"world_size must be a positive int, got {world_size!r}")
    if local_sup_tokens > global_sup_tokens:
        raise ValueError(
            f"local_sup_tokens ({local_sup_tokens}) cannot exceed global_sup_tokens ({global_sup_tokens})"
        )
    if local_sup_tokens == 0:
        return 0.0
    return (float(local_sup_tokens) / float(global_sup_tokens)) * float(world_size)


def plan_dp_waves(
    items: Sequence[T],
    world_size: int,
    *,
    dummy_item: T | None = None,
) -> list[list[tuple[T, bool]]]:
    """Partition ``items`` into full ``world_size``-wide waves, padding uneven tail waves.

    Each wave slot is ``(item, is_real)``. When ``len(items)`` is not divisible by
    ``world_size``, trailing slots are filled with ``(pad_item, False)`` so all FSDP2
    ranks execute identical forward/backward collective counts while dummy slots
    contribute exact zero gradient and are excluded from metrics.
    """
    if type(world_size) is not int or world_size < 1:
        raise ValueError(f"world_size must be a positive int, got {world_size!r}")
    if not items:
        return []
    waves: list[list[tuple[T, bool]]] = []
    for start in range(0, len(items), world_size):
        chunk = list(items[start : start + world_size])
        pad_source = dummy_item if dummy_item is not None else chunk[0]
        wave: list[tuple[T, bool]] = [(item, True) for item in chunk]
        while len(wave) < world_size:
            wave.append((pad_source, False))
        waves.append(wave)
    return waves


def plan_modality_waves(
    items: Sequence[Mapping[str, Any]],
    world_size: int,
    *,
    dummy_item: Mapping[str, Any] | None = None,
) -> list[list[tuple[Mapping[str, Any], bool]]]:
    """Partition mixed text/vision items into modality-homogeneous ``world_size`` waves.

    Prevents FSDP2 vision-tower collective hangs by ensuring every slot in a wave
    either has images (``has_image=True``) or is text-only (``has_image=False``).
    """
    if type(world_size) is not int or world_size < 1:
        raise ValueError(f"world_size must be a positive int, got {world_size!r}")
    if not items:
        return []
    text_only = [item for item in items if not bool(item.get("has_image"))]
    vision_items = [item for item in items if bool(item.get("has_image"))]
    text_dummy = (
        dummy_item if (dummy_item is not None and not bool(dummy_item.get("has_image"))) else None
    )
    vision_dummy = (
        dummy_item if (dummy_item is not None and bool(dummy_item.get("has_image"))) else None
    )
    waves: list[list[tuple[Mapping[str, Any], bool]]] = []
    if text_only:
        waves.extend(plan_dp_waves(text_only, world_size=world_size, dummy_item=text_dummy))
    if vision_items:
        waves.extend(plan_dp_waves(vision_items, world_size=world_size, dummy_item=vision_dummy))
    return waves


def build_sft_step_indices(
    train_count: int,
    *,
    steps: int,
    batch_size: int,
    seed: int,
) -> list[list[int]]:
    """Deterministic per-step index schedule identical across all DP ranks."""
    if train_count < 1 or steps < 1 or batch_size < 1:
        raise ValueError("train_count, steps, and batch_size must be positive")
    rng = random.Random(int(seed))
    order = list(range(train_count))
    rng.shuffle(order)
    cursor = 0
    schedule: list[list[int]] = []
    for _ in range(steps):
        batch_indices: list[int] = []
        for _ in range(batch_size):
            if cursor == len(order):
                cursor = 0
                rng.shuffle(order)
            batch_indices.append(order[cursor])
            cursor += 1
        schedule.append(batch_indices)
    return schedule


# ---------------------------------------------------------------------------
# Encoding, completion-only CE loss, evaluation, and FSDP2 reload parity
# ---------------------------------------------------------------------------


def _full_scalar(val: Any) -> float:
    if hasattr(val, "full_tensor"):
        return float(val.full_tensor().item())
    if hasattr(val, "item"):
        return float(val.item())
    return float(val)


def _clip_grad_norm(
    trainable_params: Sequence[Any],
    max_grad_norm: float,
    *,
    cpu_offload: bool = False,
    device: Any = None,
) -> float:
    import torch
    import torch.distributed as dist

    if not cpu_offload:
        raw_norm = torch.nn.utils.clip_grad_norm_(list(trainable_params), max_grad_norm)
        return _full_scalar(raw_norm)

    sharded_sq_sum = 0.0
    replicated_sq_sum = 0.0
    grads: list[Any] = []
    for p in trainable_params:
        g = getattr(p, "grad", None)
        if g is None:
            continue
        local_g = _param_local_view(g)
        grads.append(local_g)
        sq = float(local_g.detach().to(dtype=torch.float64).pow(2).sum().item())
        placements = getattr(g, "placements", None) or ()
        if any(hasattr(pl, "is_shard") and pl.is_shard() for pl in placements):
            sharded_sq_sum += sq
        else:
            replicated_sq_sum += sq

    if dist.is_available() and dist.is_initialized() and device is not None:
        sq_t = torch.tensor([sharded_sq_sum], dtype=torch.float64, device=device)
        dist.all_reduce(sq_t, op=dist.ReduceOp.SUM)
        global_sq_sum = float(sq_t.item()) + replicated_sq_sum
    else:
        global_sq_sum = sharded_sq_sum + replicated_sq_sum

    total_norm = math.sqrt(global_sq_sum) if global_sq_sum >= 0.0 else float("nan")
    if max_grad_norm > 0.0 and math.isfinite(total_norm) and total_norm > 0.0:
        clip_coef = float(max_grad_norm) / (total_norm + 1e-6)
        if clip_coef < 1.0:
            for local_g in grads:
                local_g.mul_(clip_coef)
    return total_norm


def _device_batch(batch: Mapping[str, Any], device: Any) -> dict[str, Any]:
    return {
        key: value.to(device) if hasattr(value, "to") else value for key, value in batch.items()
    }


def _prepare_qwen4_sft_messages(
    row: Mapping[str, Any],
    *,
    vision: bool,
    row_image_paths: Sequence[Any],
) -> list[dict[str, Any]] | None:
    """Normalize optional full multi-turn ``row['messages']`` for native Qwen4 SFT encoding."""
    raw_messages = row.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        return None
    if not any(isinstance(m, Mapping) and m.get("role") == "assistant" for m in raw_messages):
        return None

    normalized: list[dict[str, Any]] = []
    explicit_img_slots = 0
    for msg in raw_messages:
        if not isinstance(msg, Mapping):
            continue
        role = str(msg.get("role") or "")
        content = msg.get("content")
        msg_imgs = msg.get("images")
        has_msg_imgs = isinstance(msg_imgs, list) and len(msg_imgs) > 0
        if has_msg_imgs and not vision:
            raise ValueError(f"Non-vision row {row['id']} message cannot include 'images'")

        if isinstance(content, list):
            parts = [dict(p) if isinstance(p, Mapping) else p for p in content]
            existing_imgs = sum(
                1 for p in parts if isinstance(p, Mapping) and p.get("type") == "image"
            )
            if has_msg_imgs and existing_imgs == 0:
                parts = [*({"type": "image"} for _ in msg_imgs), *parts]
                explicit_img_slots += len(msg_imgs)
            else:
                explicit_img_slots += existing_imgs
            norm_content: Any = parts
        else:
            text_val = "" if content is None else str(content)
            if has_msg_imgs:
                norm_content = [
                    *({"type": "image"} for _ in msg_imgs),
                    {"type": "text", "text": text_val},
                ]
                explicit_img_slots += len(msg_imgs)
            else:
                norm_content = text_val

        out_msg: dict[str, Any] = {"role": role, "content": norm_content}
        if msg.get("reasoning_content") is not None:
            out_msg["reasoning_content"] = msg["reasoning_content"]
        elif msg.get("reasoning") is not None:
            out_msg["reasoning_content"] = msg["reasoning"]
        if msg.get("tool_calls"):
            out_msg["tool_calls"] = msg["tool_calls"]
        if msg.get("tool_call_id") is not None:
            out_msg["tool_call_id"] = msg["tool_call_id"]
        if msg.get("name") is not None:
            out_msg["name"] = msg["name"]
        normalized.append(out_msg)

    expected_imgs = len(row_image_paths) if vision else 0
    if expected_imgs > 0 and explicit_img_slots == 0:
        for out_msg in normalized:
            if out_msg["role"] == "user":
                c = out_msg["content"]
                if isinstance(c, list):
                    out_msg["content"] = [*({"type": "image"} for _ in range(expected_imgs)), *c]
                else:
                    out_msg["content"] = [
                        *({"type": "image"} for _ in range(expected_imgs)),
                        {"type": "text", "text": str(c)},
                    ]
                explicit_img_slots = expected_imgs
                break

    if expected_imgs != explicit_img_slots:
        raise ValueError(
            f"Row {row['id']}: message image placeholders ({explicit_img_slots}) disagree with "
            f"row images ({expected_imgs})"
        )
    return normalized


_ASSISTANT_TURN_HEADERS: tuple[str, ...] = (
    "<|im_start|>assistant\n",
    "<|im_start|>assistant",
    "<|assistant|>\n",
    "<|assistant|>",
    "<|start_header_id|>assistant<|end_header_id|>\n\n",
    "<|start_header_id|>assistant<|end_header_id|>\n",
)
_TURN_END_NEWLINE_SUFFIXES: tuple[str, ...] = (
    "<|im_end|>\n",
    "<|endoftext|>\n",
    "<|eot_id|>\n",
    "<|end_message|>\n",
)


def _is_turn_supervised(msg: Mapping[str, Any], *, sft_all_turns: bool) -> bool:
    if msg.get("role") != "assistant":
        return False
    if "loss" in msg and msg["loss"] is not None:
        loss_val = msg["loss"]
        if isinstance(loss_val, bool):
            return loss_val
        if isinstance(loss_val, str):
            norm = loss_val.strip().lower()
            if norm in ("all", "true", "1", "yes"):
                return True
            if norm in ("none", "false", "0", "no", ""):
                return False
        raise ValueError(f"Unsupported message loss value: {loss_val!r}")
    return bool(sft_all_turns)


def _normalize_multiturn_messages_for_template(
    raw_messages: Sequence[Mapping[str, Any]],
    *,
    row_id: Any,
    vision: bool,
    row_image_paths: Sequence[Any],
) -> tuple[list[dict[str, Any]], list[Any], list[int]]:
    """Normalize ``messages`` for chat-template rendering and return per-turn image counts."""
    normalized: list[dict[str, Any]] = []
    explicit_img_slots = 0
    msg_images: list[Any] = []
    cum_img_counts: list[int] = []

    for msg in raw_messages:
        if not isinstance(msg, Mapping):
            raise ValueError(f"Row {row_id}: every entry in 'messages' must be a dict")
        role = str(msg.get("role") or "")
        content = msg.get("content")
        m_imgs = msg.get("images")
        has_m_imgs = isinstance(m_imgs, list) and len(m_imgs) > 0
        if has_m_imgs and not vision:
            raise ValueError(f"Non-vision row {row_id} message cannot include 'images'")
        if has_m_imgs:
            msg_images.extend(m_imgs)

        if isinstance(content, list):
            parts = [dict(p) if isinstance(p, Mapping) else p for p in content]
            existing_imgs = sum(
                1 for p in parts if isinstance(p, Mapping) and p.get("type") == "image"
            )
            if has_m_imgs and existing_imgs == 0:
                parts = [*({"type": "image"} for _ in m_imgs), *parts]
                explicit_img_slots += len(m_imgs)
            else:
                explicit_img_slots += existing_imgs
            norm_content: Any = parts
        else:
            text_val = "" if content is None else str(content)
            if has_m_imgs:
                norm_content = [
                    *({"type": "image"} for _ in m_imgs),
                    {"type": "text", "text": text_val},
                ]
                explicit_img_slots += len(m_imgs)
            else:
                norm_content = text_val

        out_msg: dict[str, Any] = {"role": role, "content": norm_content}
        if msg.get("reasoning_content") is not None:
            out_msg["reasoning_content"] = msg["reasoning_content"]
        elif msg.get("reasoning") is not None:
            out_msg["reasoning_content"] = msg["reasoning"]
        if msg.get("tool_calls"):
            out_msg["tool_calls"] = msg["tool_calls"]
        if msg.get("tool_call_id") is not None:
            out_msg["tool_call_id"] = msg["tool_call_id"]
        if msg.get("name") is not None:
            out_msg["name"] = msg["name"]
        normalized.append(out_msg)
        cum_img_counts.append(explicit_img_slots)

    expected_imgs = len(row_image_paths) if vision else 0
    if expected_imgs > 0 and explicit_img_slots == 0:
        injected = False
        for idx, out_msg in enumerate(normalized):
            if out_msg["role"] == "user" and not injected:
                c = out_msg["content"]
                if isinstance(c, list):
                    out_msg["content"] = [*({"type": "image"} for _ in range(expected_imgs)), *c]
                else:
                    out_msg["content"] = [
                        *({"type": "image"} for _ in range(expected_imgs)),
                        {"type": "text", "text": str(c)},
                    ]
                injected = True
            if injected:
                cum_img_counts[idx] = expected_imgs
        explicit_img_slots = expected_imgs if injected else 0

    if expected_imgs != explicit_img_slots:
        raise ValueError(
            f"Row {row_id}: message image placeholders ({explicit_img_slots}) disagree with "
            f"row images ({expected_imgs})"
        )
    return normalized, msg_images, cum_img_counts


def _map_char_spans_with_offsets(
    offsets: Sequence[Sequence[int]],
    spans: Sequence[tuple[int, int]],
    total_len: int,
) -> list[tuple[int, int]] | None:
    if len(offsets) != total_len or total_len == 0:
        return None
    mapped: list[tuple[int, int]] = []
    for c0, c1 in spans:
        if not (0 <= c0 < c1):
            return None
        tok_start: int | None = None
        for idx in range(total_len):
            s_off, e_off = int(offsets[idx][0]), int(offsets[idx][1])
            if e_off > c0:
                if s_off != c0:
                    return None
                tok_start = idx
                break
        if tok_start is None:
            return None
        tok_end = total_len
        for idx in range(tok_start, total_len):
            s_off = int(offsets[idx][0])
            if s_off >= c1:
                tok_end = idx
                break
        if tok_end <= tok_start:
            return None
        prev_end = int(offsets[tok_end - 1][1])
        if prev_end != c1:
            return None
        mapped.append((tok_start, tok_end))
    return mapped


def _encode_multiturn_messages_sft(
    row: Mapping[str, Any],
    processor: Any,
    *,
    vision: bool,
    max_length: int,
    family: ModelFamilyAdapter,
    reasoning_effort: str,
    enable_thinking: bool | None,
    loss_mode: str,
    sft_all_turns: bool,
    row_image_paths: Sequence[Any],
    tool_declarations: Sequence[Mapping[str, Any]] | None,
) -> dict[str, Any]:
    """Encode a Goedel-V3 / OpenAI ``messages`` row with exact per-turn loss alignment."""
    import torch

    raw_messages = row["messages"]
    has_loss_meta = any(isinstance(m, Mapping) and m.get("loss") is not None for m in raw_messages)
    all_turns_active = bool(sft_all_turns or has_loss_meta)

    if all_turns_active:
        supervised_indices = [
            idx
            for idx, msg in enumerate(raw_messages)
            if _is_turn_supervised(msg, sft_all_turns=sft_all_turns)
        ]
    else:
        last_asst = max(
            (idx for idx, msg in enumerate(raw_messages) if msg.get("role") == "assistant"),
            default=-1,
        )
        supervised_indices = [last_asst] if last_asst >= 0 else []

    if not supervised_indices:
        raise ValueError(f"{row['id']}: zero supervised assistant turns in 'messages'")

    norm_messages, msg_images, cum_img_counts = _normalize_multiturn_messages_for_template(
        raw_messages,
        row_id=row.get("id", "<unknown>"),
        vision=vision,
        row_image_paths=row_image_paths,
    )
    all_image_paths = list(row_image_paths) if row_image_paths else list(msg_images)
    has_any_image = bool(all_image_paths)
    images: list[Any] = []
    if has_any_image:
        from PIL import Image

        for img_path in all_image_paths:
            with Image.open(img_path) as source:
                images.append(source.convert("RGB"))

    extra = normalize_family_thinking_kwargs(
        family,
        processor=processor,
        reasoning_effort=reasoning_effort,
        enable_thinking=enable_thinking,
        preserve_thinking=True if all_turns_active else False,
    )
    template_kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": False,
        **extra,
    }
    if all_turns_active:
        template_kwargs["preserve_thinking"] = True
        template_kwargs["clear_thinking"] = False
    raw_tools = row.get("tools")
    effective_tools: list[dict[str, Any]] | None = None
    if isinstance(raw_tools, Sequence) and not isinstance(raw_tools, (str, bytes)) and raw_tools:
        effective_tools = [dict(t) for t in raw_tools if isinstance(t, Mapping)]
    elif tool_declarations:
        effective_tools = [dict(t) for t in tool_declarations]
    if effective_tools:
        template_kwargs["tools"] = effective_tools
    filtered_kwargs = _filter_apply_chat_template_kwargs(processor, template_kwargs)

    full_text = str(processor.apply_chat_template(norm_messages, **filtered_kwargs))

    needed_prefixes: set[int] = set()
    for k in supervised_indices:
        needed_prefixes.add(k)
        if k > 0:
            needed_prefixes.add(k - 1)
    prefix_source_msgs = norm_messages
    if not all_turns_active and len(supervised_indices) == 1:
        only_k = supervised_indices[0]
        prefix_source_msgs = [
            {mk: mv for mk, mv in m.items() if mk != "reasoning_content"}
            if (idx < only_k and m.get("role") == "assistant")
            else m
            for idx, m in enumerate(norm_messages)
        ]
    prefixes: dict[int, str] = {}
    for k in sorted(needed_prefixes):
        if k == len(norm_messages) - 1:
            prefixes[k] = full_text
        else:
            prefixes[k] = str(
                processor.apply_chat_template(prefix_source_msgs[: k + 1], **filtered_kwargs)
            )

    char_spans: list[tuple[int, int, int]] = []
    for k in supervised_indices:
        prev_prefix = "" if k == 0 else prefixes[k - 1]
        cur_prefix = prefixes[k]
        if not full_text.startswith(cur_prefix) or not cur_prefix.startswith(prev_prefix):
            if not all_turns_active and k == len(norm_messages) - 1:
                found_hdr_pos = -1
                found_hdr_len = 0
                for hdr in _ASSISTANT_TURN_HEADERS:
                    pos = full_text.rfind(hdr)
                    if pos > found_hdr_pos:
                        found_hdr_pos = pos
                        found_hdr_len = len(hdr)
                if found_hdr_pos >= 0:
                    sup_c0 = found_hdr_pos + found_hdr_len
                    sup_c1 = len(full_text)
                    if full_text.endswith(_TURN_END_NEWLINE_SUFFIXES):
                        sup_c1 -= 1
                    if sup_c1 > sup_c0:
                        char_spans.append((k, sup_c0, sup_c1))
                        continue
            raise ValueError(
                f"{row['id']}: chat template prefix mismatch at turn {k} during boundary alignment"
            )
        turn_text = cur_prefix[len(prev_prefix) :]
        header_offset = 0
        matched_hdr = False
        for hdr in _ASSISTANT_TURN_HEADERS:
            if turn_text.startswith(hdr):
                header_offset = len(hdr)
                matched_hdr = True
                break
        if not matched_hdr and k == 0:
            for hdr in _ASSISTANT_TURN_HEADERS:
                pos = turn_text.find(hdr)
                if pos >= 0:
                    header_offset = pos + len(hdr)
                    matched_hdr = True
                    break
        sup_c0 = len(prev_prefix) + header_offset
        sup_c1 = len(cur_prefix)
        if turn_text.endswith(_TURN_END_NEWLINE_SUFFIXES):
            sup_c1 -= 1
        if sup_c1 <= sup_c0:
            raise ValueError(f"{row['id']}: empty supervised assistant span at turn {k}")
        char_spans.append((k, sup_c0, sup_c1))

    def _tokenize(text: str, imgs: Sequence[Any] | None = None) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "text": [text],
            "return_tensors": "pt",
            "padding": False,
            "truncation": False,
        }
        if imgs:
            kwargs["images"] = list(imgs)
        else:
            kwargs["add_special_tokens"] = False
        return dict(processor(**kwargs))

    full = _tokenize(full_text, images if has_any_image else None)
    full.pop("position_ids", None)
    full.pop("rope_deltas", None)
    if has_any_image and full.get("mm_token_type_ids") is None and "input_ids" in full:
        full["mm_token_type_ids"] = build_mm_token_type_ids(
            full["input_ids"],
            image_token_id=family.image_pad_token_id,
            video_token_id=family.video_pad_token_id,
        )

    full_ids = [int(t) for t in full["input_ids"][0].tolist()]
    length = len(full_ids)
    if length > max_length:
        raise ValueError(
            f"{row['id']}: {length} tokens exceeds --max-length={max_length}; no truncation applied"
        )
    if has_any_image:
        if "pixel_values" not in full or not full["pixel_values"].numel():
            raise ValueError(f"{row['id']}: vision processor omitted image tensors")
    else:
        for key in ("pixel_values", "image_grid_thw"):
            if key in full:
                raise ValueError(f"{row['id']}: unexpected image tensor {key!r} for text-only row")

    token_spans: list[tuple[int, int]] | None = None
    if not has_any_image:
        tok_target = getattr(processor, "tokenizer", processor)
        try:
            off_enc = tok_target(
                text=[full_text],
                return_tensors=None,
                padding=False,
                truncation=False,
                add_special_tokens=False,
                return_offsets_mapping=True,
            )
            raw_offs = off_enc.get("offset_mapping") if isinstance(off_enc, Mapping) else None
            if isinstance(raw_offs, list) and raw_offs and isinstance(raw_offs[0], list):
                raw_offs = raw_offs[0]
            if raw_offs is not None and hasattr(raw_offs, "tolist"):
                raw_offs = raw_offs.tolist()
            if isinstance(raw_offs, Sequence):
                token_spans = _map_char_spans_with_offsets(
                    raw_offs, [(c0, c1) for _, c0, c1 in char_spans], length
                )
        except (TypeError, KeyError, ValueError):
            token_spans = None

    if token_spans is None:
        token_spans = []
        for k, c0, c1 in char_spans:
            n_imgs = cum_img_counts[k] if has_any_image else 0
            turn_imgs = images[:n_imgs] if (has_any_image and n_imgs > 0) else None
            if c0 == 0:
                start_ids: list[int] = []
            else:
                start_ids = [
                    int(t) for t in _tokenize(full_text[:c0], turn_imgs)["input_ids"][0].tolist()
                ]
            end_ids = [
                int(t) for t in _tokenize(full_text[:c1], turn_imgs)["input_ids"][0].tolist()
            ]
            if full_ids[: len(start_ids)] != start_ids or full_ids[: len(end_ids)] != end_ids:
                raise ValueError(
                    f"{row['id']}: token boundary prefix drift at turn {k} "
                    "(exact cumulative prefix alignment failed)"
                )
            if len(end_ids) <= len(start_ids):
                raise ValueError(f"{row['id']}: zero supervised tokens at turn {k}")
            token_spans.append((len(start_ids), len(end_ids)))

    if loss_mode == "full_document":
        labels = list(full_ids)
        prompt_len: int | None = None
        prompt_batch: dict[str, Any] = {
            "input_ids": full["input_ids"][:, :0],
            "attention_mask": full["attention_mask"][:, :0],
        }
    elif loss_mode == "assistant":
        labels = [-100] * length
        for tok_start, tok_end in token_spans:
            for pos in range(tok_start, tok_end):
                labels[pos] = full_ids[pos]
        first_sup = token_spans[0][0]
        prompt_len = first_sup if first_sup > 0 else None
        slice_len = first_sup if first_sup > 0 else 0
        prompt_batch = {
            "input_ids": full["input_ids"][:, :slice_len],
            "attention_mask": full["attention_mask"][:, :slice_len],
        }
        if has_any_image:
            for vkey in ("pixel_values", "image_grid_thw", "mm_token_type_ids"):
                if vkey in full:
                    prompt_batch[vkey] = (
                        full[vkey][:, :slice_len] if vkey == "mm_token_type_ids" else full[vkey]
                    )
    else:
        raise ValueError(
            f"Unsupported loss_mode {loss_mode!r}; expected 'assistant' or 'full_document'"
        )

    full["labels"] = torch.tensor([labels], dtype=full["input_ids"].dtype)
    supervised = sum(tok != -100 for tok in labels[1:])
    if supervised <= 0:
        raise ValueError(f"{row['id']}: zero supervised completion tokens")

    first_c0 = char_spans[0][1]
    return {
        "id": row["id"],
        "full": full,
        "prompt": prompt_batch,
        "tokens": length,
        "prompt_tokens": prompt_len,
        "supervised_tokens": int(supervised),
        "has_image": has_any_image,
        "rendered_prompt_sha256": hashlib.sha256(full_text[:first_c0].encode("utf-8")).hexdigest(),
        "target_sha256": hashlib.sha256(str(row.get("target", "")).encode("utf-8")).hexdigest(),
    }


def _encode_native_qwen4_multiturn_messages_sft(
    row: Mapping[str, Any],
    processor: Any,
    *,
    vision: bool,
    max_length: int,
    reasoning_effort: str,
    enable_thinking: bool | None,
    loss_mode: str,
    per_row_reasoning_effort: bool,
    sft_all_turns: bool,
    row_image_paths: Sequence[Any],
    tool_declarations: Sequence[Mapping[str, Any]] | None,
) -> dict[str, Any]:
    """Encode multi-turn ``messages`` natively via ``Qwen4ChatEncoder.encode()``.

    Preserves exact ``Qwen4ChatEncoder`` token boundaries (``\\n\\n``, ``<think>`` masking)
    while honoring per-turn ``loss`` masks and ``--sft-all-turns``.
    """
    raw_messages = [m for m in row["messages"] if isinstance(m, Mapping)]
    has_loss_meta = any(m.get("loss") is not None for m in raw_messages)
    all_turns_active = bool(sft_all_turns or has_loss_meta)

    if all_turns_active:
        sup_flags = [_is_turn_supervised(m, sft_all_turns=sft_all_turns) for m in raw_messages]
    else:
        last_asst = max(
            (idx for idx, m in enumerate(raw_messages) if m.get("role") == "assistant"),
            default=-1,
        )
        sup_flags = [idx == last_asst for idx in range(len(raw_messages))]

    if not any(sup_flags):
        raise ValueError(f"{row['id']}: zero supervised assistant turns in 'messages'")

    msg_images: list[Any] = []
    if vision:
        for m in raw_messages:
            m_imgs = m.get("images")
            if isinstance(m_imgs, list):
                msg_images.extend(m_imgs)
    all_image_paths = list(row_image_paths) if row_image_paths else msg_images
    has_any_image = bool(all_image_paths)
    images: list[Any] = []
    if has_any_image:
        from PIL import Image

        for img_path in all_image_paths:
            with Image.open(img_path) as source:
                images.append(source.convert("RGB"))

    q4_full_messages = _prepare_qwen4_sft_messages(
        row, vision=vision, row_image_paths=all_image_paths
    )
    if not q4_full_messages or len(q4_full_messages) != len(sup_flags):
        raise ValueError(f"{row['id']}: malformed multi-turn 'messages' for Qwen4 encoding")

    raw_tools = row.get("tools")
    effective_tools: list[dict[str, Any]] | None = None
    if isinstance(raw_tools, Sequence) and not isinstance(raw_tools, (str, bytes)) and raw_tools:
        effective_tools = [dict(t) for t in raw_tools if isinstance(t, Mapping)]
    elif tool_declarations:
        effective_tools = [dict(t) for t in tool_declarations]

    eff_effort = reasoning_effort
    if per_row_reasoning_effort:
        raw_row_effort = row.get("reasoning_effort")
        if isinstance(raw_row_effort, str) and raw_row_effort.strip():
            eff_effort = normalize_qwen4_reasoning_effort(
                raw_row_effort, enable_thinking=enable_thinking
            )

    first_asst = next(
        (i for i, m in enumerate(q4_full_messages) if m.get("role") == "assistant"),
        len(q4_full_messages),
    )
    q4_encoded = encode_qwen4_sft_tokens_and_labels(
        processor,
        list(q4_full_messages[:first_asst]),
        "",
        reasoning_effort=eff_effort,
        enable_thinking=enable_thinking,
        raw_completion=False,
        preserve_thinking=True if all_turns_active else False,
        tools=effective_tools,
        images=images if has_any_image else None,
        loss_mode=loss_mode,
        full_messages=q4_full_messages,
        supervised_assistant_mask=sup_flags,
    )
    length = int(q4_encoded["total_token_count"])
    if length > max_length:
        raise ValueError(
            f"{row['id']}: {length} tokens exceeds --max-length={max_length}; no truncation applied"
        )
    supervised = int(q4_encoded["supervised_tokens"])
    if supervised <= 0:
        raise ValueError(f"{row['id']}: zero supervised completion tokens")

    full = {
        k: v
        for k, v in q4_encoded.items()
        if k
        not in (
            "prompt_token_count",
            "total_token_count",
            "supervised_tokens",
            "position_ids",
            "rope_deltas",
        )
    }
    prompt_len = int(q4_encoded["prompt_token_count"])
    prompt = {
        "input_ids": full["input_ids"][:, :prompt_len],
        "attention_mask": full["attention_mask"][:, :prompt_len],
    }
    for vkey in ("pixel_values", "image_grid_thw", "mm_token_type_ids"):
        if vkey in full:
            prompt[vkey] = full[vkey][:, :prompt_len] if vkey == "mm_token_type_ids" else full[vkey]
    prompt_ids_bytes = ",".join(str(int(t)) for t in full["input_ids"][0, :prompt_len].tolist())
    return {
        "id": row["id"],
        "full": full,
        "prompt": prompt,
        "tokens": length,
        "prompt_tokens": prompt_len,
        "supervised_tokens": supervised,
        "has_image": has_any_image,
        "rendered_prompt_sha256": hashlib.sha256(prompt_ids_bytes.encode("utf-8")).hexdigest(),
        "target_sha256": hashlib.sha256(str(row.get("target", "")).encode("utf-8")).hexdigest(),
    }


def encode_node_sft_example(
    row: Mapping[str, Any],
    processor: Any,
    *,
    vision: bool,
    max_length: int,
    family: ModelFamilyAdapter,
    reasoning_effort: str = "low",
    raw_completion: bool = False,
    enable_thinking: bool | None = None,
    loss_mode: str = "assistant",
    per_row_reasoning_effort: bool = False,
    sft_all_turns: bool = False,
) -> dict[str, Any]:
    """Encode one SFT/RFT/CPT example with optional images and strict ``-100`` masking."""
    import torch

    row_image_paths = extract_row_image_paths(row) if vision else []
    row_has_image = bool(row_image_paths)
    history = row.get("resolved_history")
    if history is None:
        history = row.get("history") or []
    system_prompt = extract_row_system_prompt(row, row_id=str(row.get("id", "")))
    tool_declarations = extract_row_tool_declarations(row, row_id=str(row.get("id", "")))
    extra_image_paths: list[str] = []
    prompt_messages: list[dict[str, Any]] = []
    use_native_qwen4_tokens = bool(
        family.name == "qwen4_moe" and is_native_qwen4_processor(processor)
    )
    raw_messages = row.get("messages")
    has_messages = isinstance(raw_messages, list) and len(raw_messages) > 0
    if has_messages and not raw_completion:
        if use_native_qwen4_tokens:
            return _encode_native_qwen4_multiturn_messages_sft(
                row,
                processor,
                vision=vision,
                max_length=max_length,
                reasoning_effort=reasoning_effort,
                enable_thinking=enable_thinking,
                loss_mode=loss_mode,
                per_row_reasoning_effort=per_row_reasoning_effort,
                sft_all_turns=bool(sft_all_turns),
                row_image_paths=row_image_paths,
                tool_declarations=tool_declarations,
            )
        return _encode_multiturn_messages_sft(
            row,
            processor,
            vision=vision,
            max_length=max_length,
            family=family,
            reasoning_effort=reasoning_effort,
            enable_thinking=enable_thinking,
            loss_mode=loss_mode,
            sft_all_turns=bool(sft_all_turns),
            row_image_paths=row_image_paths,
            tool_declarations=tool_declarations,
        )

    if family.is_inkling and (
        history or system_prompt is not None or tool_declarations is not None
    ):
        eff = resolve_inkling_effort(reasoning_effort, enable_thinking=enable_thinking)
        prompt_text, extra_image_paths = build_inkling_multiturn_hf_prompt(
            str(row["prompt"]),
            history,
            reasoning_effort=eff,
            include_initial_image=row_has_image,
            system_prompt=system_prompt,
            tool_declarations=tool_declarations,
        )
        if not vision and extra_image_paths:
            raise ValueError(f"Non-vision row {row['id']} history cannot include 'feedback_image'")
        if raw_completion:
            completion = str(row["target"])
            if not completion.endswith(INKLING_END_SAMPLING_TOKEN):
                completion = completion + INKLING_END_SAMPLING_TOKEN
            full_text = prompt_text + completion
        else:
            full_text = (
                prompt_text
                + f"{INKLING_MODEL_MARKER}{INKLING_TEXT_MARKER}"
                + str(row["target"])
                + f"{INKLING_END_MESSAGE_TOKEN}{INKLING_END_SAMPLING_TOKEN}"
            )
    else:
        first_content: Any = (
            [*({"type": "image"} for _ in row_image_paths), {"type": "text", "text": row["prompt"]}]
            if row_has_image
            else row["prompt"]
        )
        if system_prompt is not None:
            prompt_messages.append({"role": "system", "content": system_prompt})
        prompt_messages.append({"role": "user", "content": first_content})
        for turn in history:
            if turn.get("tool_call") is not None or turn.get("tool_result") is not None:
                tool_call = turn["tool_call"]
                if isinstance(tool_call, Mapping):
                    t_name = str(tool_call.get("name") or turn.get("tool_name") or "")
                    t_args = (
                        tool_call["args"] if "args" in tool_call else tool_call.get("arguments", {})
                    )
                    prompt_messages.append(
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "type": "function",
                                    "function": {"name": t_name, "arguments": t_args},
                                }
                            ],
                        }
                    )
                else:
                    t_name = str(turn.get("tool_name") or "")
                    prompt_messages.append({"role": "assistant", "content": str(tool_call)})
                t_res = turn["tool_result"]
                t_res_str = t_res if isinstance(t_res, str) else json.dumps(t_res, sort_keys=True)
                prompt_messages.append({"role": "tool", "name": t_name, "content": t_res_str})
                fb_img = turn.get("feedback_image")
                if fb_img and not vision:
                    raise ValueError(
                        f"Non-vision row {row['id']} history cannot include 'feedback_image'"
                    )
                fb_text = turn.get("feedback_text")
                if vision and fb_img:
                    extra_image_paths.append(str(fb_img))
                    prompt_messages.append(
                        {
                            "role": "user",
                            "content": [
                                {"type": "image"},
                                {"type": "text", "text": str(fb_text or "")},
                            ],
                        }
                    )
                elif fb_text:
                    prompt_messages.append({"role": "user", "content": str(fb_text)})
            else:
                prompt_messages.append({"role": "assistant", "content": history_clean_text(turn)})
                fb_img = turn.get("feedback_image")
                if fb_img and not vision:
                    raise ValueError(
                        f"Non-vision row {row['id']} history cannot include 'feedback_image'"
                    )
                if vision and fb_img:
                    extra_image_paths.append(str(fb_img))
                    user_content: Any = [
                        {"type": "image"},
                        {"type": "text", "text": str(turn["feedback_text"])},
                    ]
                else:
                    user_content = str(turn["feedback_text"])
                prompt_messages.append({"role": "user", "content": user_content})

        if family.name == "glm5_next":
            prompt_text, full_text = render_glm5_sft_pair(
                processor,
                prompt_messages,
                str(row["target"]),
                reasoning_effort=reasoning_effort,
                raw_completion=raw_completion,
                clear_thinking=True,
                tools=tool_declarations,
            )
        else:
            prompt_text, full_text = render_family_sft_pair(
                family,
                processor,
                prompt_messages,
                str(row["target"]),
                reasoning_effort=reasoning_effort,
                enable_thinking=enable_thinking,
                raw_completion=raw_completion,
                preserve_thinking=False
                if (history and family.supports_preserve_thinking)
                else None,
                tools=tool_declarations,
            )

    image_paths: list[Any] = []
    if row_has_image:
        image_paths.extend(row_image_paths)
    if vision and extra_image_paths:
        image_paths.extend(extra_image_paths)
    has_any_image = bool(image_paths)

    images: list[Any] = []
    if has_any_image:
        from PIL import Image

        for img_path in image_paths:
            with Image.open(img_path) as source:
                images.append(source.convert("RGB"))

    if use_native_qwen4_tokens:
        eff_effort = reasoning_effort
        if per_row_reasoning_effort:
            raw_row_effort = row.get("reasoning_effort")
            if isinstance(raw_row_effort, str) and raw_row_effort.strip():
                eff_effort = normalize_qwen4_reasoning_effort(
                    raw_row_effort, enable_thinking=enable_thinking
                )
        q4_full_messages = (
            _prepare_qwen4_sft_messages(row, vision=vision, row_image_paths=image_paths)
            if not raw_completion
            else None
        )
        raw_rc = row.get("reasoning_content")
        if not raw_rc:
            raw_rc = row.get("thinking")
        q4_rc = str(raw_rc).strip() if isinstance(raw_rc, str) and raw_rc.strip() else None
        q4_preserve = True if (q4_full_messages is not None) else (False if history else None)
        q4_encoded = encode_qwen4_sft_tokens_and_labels(
            processor,
            prompt_messages,
            str(row["target"]),
            reasoning_effort=eff_effort,
            enable_thinking=enable_thinking,
            raw_completion=raw_completion,
            preserve_thinking=q4_preserve,
            tools=tool_declarations,
            images=images if has_any_image else None,
            loss_mode=loss_mode,
            full_messages=q4_full_messages,
            reasoning_content=q4_rc,
        )
        length = int(q4_encoded["total_token_count"])
        if length > max_length:
            raise ValueError(
                f"{row['id']}: {length} tokens exceeds --max-length={max_length}; no truncation applied"
            )
        supervised = int(q4_encoded["supervised_tokens"])
        if supervised <= 0:
            raise ValueError(f"{row['id']}: zero supervised completion tokens")
        full = {
            k: v
            for k, v in q4_encoded.items()
            if k
            not in (
                "prompt_token_count",
                "total_token_count",
                "supervised_tokens",
                "position_ids",
                "rope_deltas",
            )
        }
        prompt_len = int(q4_encoded["prompt_token_count"])
        prompt = {
            "input_ids": full["input_ids"][:, :prompt_len],
            "attention_mask": full["attention_mask"][:, :prompt_len],
        }
        for vkey in ("pixel_values", "image_grid_thw", "mm_token_type_ids"):
            if vkey in full:
                prompt[vkey] = (
                    full[vkey][:, :prompt_len] if vkey == "mm_token_type_ids" else full[vkey]
                )
        return {
            "id": row["id"],
            "full": full,
            "prompt": prompt,
            "tokens": length,
            "prompt_tokens": prompt_len,
            "supervised_tokens": supervised,
            "has_image": has_any_image,
            "rendered_prompt_sha256": hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(),
            "target_sha256": hashlib.sha256(str(row["target"]).encode("utf-8")).hexdigest(),
        }

    def _tokenize(text: str) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "text": [text],
            "return_tensors": "pt",
            "padding": False,
            "truncation": False,
        }
        if has_any_image:
            kwargs["images"] = images
        else:
            kwargs["add_special_tokens"] = False
        return dict(processor(**kwargs))

    prompt = _tokenize(prompt_text)
    full = _tokenize(full_text)
    labels = build_loss_labels(
        prompt["input_ids"][0].tolist(),
        full["input_ids"][0].tolist(),
        loss_mode=loss_mode,
    )

    for b_dict in (prompt, full):
        b_dict.pop("position_ids", None)
        b_dict.pop("rope_deltas", None)
        if has_any_image and b_dict.get("mm_token_type_ids") is None and "input_ids" in b_dict:
            b_dict["mm_token_type_ids"] = build_mm_token_type_ids(
                b_dict["input_ids"],
                image_token_id=family.image_pad_token_id,
                video_token_id=family.video_pad_token_id,
            )

    length = int(full["input_ids"].shape[1])
    if length > max_length:
        raise ValueError(
            f"{row['id']}: {length} tokens exceeds --max-length={max_length}; no truncation applied"
        )
    if has_any_image:
        if any(
            "pixel_values" not in batch or not batch["pixel_values"].numel()
            for batch in (prompt, full)
        ):
            raise ValueError(f"{row['id']}: vision processor omitted image tensors")
        for key in ("pixel_values", "image_grid_thw"):
            if key in prompt and (key not in full or not torch.equal(prompt[key], full[key])):
                raise ValueError(f"{row['id']}: prompt and full image tensors disagree: {key}")
    else:
        for key in ("pixel_values", "image_grid_thw"):
            if key in prompt or key in full:
                raise ValueError(f"{row['id']}: unexpected image tensor {key!r} for text-only row")

    full["labels"] = torch.tensor([labels], dtype=full["input_ids"].dtype)
    supervised = sum(tok != -100 for tok in labels[1:])
    if supervised <= 0:
        raise ValueError(f"{row['id']}: zero supervised completion tokens")

    return {
        "id": row["id"],
        "full": full,
        "prompt": prompt,
        "tokens": length,
        "prompt_tokens": int(prompt["input_ids"].shape[1]),
        "supervised_tokens": int(supervised),
        "has_image": has_any_image,
        "rendered_prompt_sha256": hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(),
        "target_sha256": hashlib.sha256(str(row["target"]).encode("utf-8")).hexdigest(),
    }


def completion_only_ce_loss_fsdp(
    model: Any,
    batch: Mapping[str, Any],
    *,
    prompt_tokens: int | None = None,
    device: Any,
    completion_only_logits: bool = True,
    chunked_lm_head: bool | None = None,
    lm_head_chunk_size: int = INKLING2_DEFAULT_LM_HEAD_CHUNK_SIZE,
) -> Any:
    """Exact completion-only CE loss via ``logits_to_keep`` or chunked ``lm_head`` with ``-100`` guard."""
    import torch.nn.functional as F

    dev_batch = _device_batch(batch, device)
    use_chunked = (
        bool(chunked_lm_head) if chunked_lm_head is not None else should_use_chunked_lm_head(model)
    )

    if not completion_only_logits:
        if use_chunked:
            return chunked_lm_head_ce_loss_for_model(
                model,
                dev_batch,
                prompt_tokens=None,
                chunk_size=lm_head_chunk_size,
            )
        return model(**dev_batch, use_cache=False).loss

    labels = dev_batch["labels"]
    total_tokens = int(dev_batch["input_ids"].shape[1])
    if prompt_tokens is None or not (1 <= prompt_tokens < total_tokens):
        raise ValueError(
            f"Invalid prompt_tokens={prompt_tokens} for sequence length {total_tokens}"
        )
    if bool((labels[:, :prompt_tokens] != -100).any()):
        raise ValueError("completion_only_ce_loss_fsdp requires all prompt tokens masked to -100")

    if use_chunked:
        return chunked_lm_head_ce_loss_for_model(
            model,
            dev_batch,
            prompt_tokens=prompt_tokens,
            chunk_size=lm_head_chunk_size,
        )

    keep = total_tokens - prompt_tokens + 1
    inputs = {key: val for key, val in dev_batch.items() if key != "labels"}
    outputs = model(**inputs, use_cache=False, logits_to_keep=keep)
    logits = outputs.logits
    seq_len = int(logits.shape[1])
    if seq_len == keep:
        shift_logits = logits[:, :-1, :]
    elif seq_len == total_tokens:
        shift_logits = logits[:, prompt_tokens - 1 : total_tokens - 1, :]
    else:
        raise RuntimeError(
            f"Unexpected logits sequence length {seq_len}; expected keep={keep} or {total_tokens}"
        )
    shift_labels = labels[:, prompt_tokens:]
    if int(shift_logits.shape[1]) != int(shift_labels.shape[1]):
        raise RuntimeError("Completion logits and target labels are misaligned")
    vocab = int(shift_logits.shape[-1])
    return F.cross_entropy(
        shift_logits.reshape(-1, vocab).float(),
        shift_labels.reshape(-1),
        ignore_index=-100,
    )


def evaluate_fsdp_sft(
    model: Any,
    eval_data: Sequence[Mapping[str, Any]],
    *,
    rank: int,
    world_size: int,
    device: Any,
    completion_only_logits: bool = True,
    chunked_lm_head: bool | None = None,
    lm_head_chunk_size: int = INKLING2_DEFAULT_LM_HEAD_CHUNK_SIZE,
) -> dict[str, Any]:
    """Distributed held-out eval across all FSDP2 ranks with modality-homogeneous dummy-wave padding."""
    import torch
    import torch.distributed as dist

    model.eval()
    waves = plan_modality_waves(list(eval_data), world_size=world_size)
    local_nll = 0.0
    local_tokens = 0
    local_nonfinite = 0

    # Use torch.no_grad() (never torch.inference_mode()) under FSDP2: on PyTorch 2.14+
    # multi-GPU FSDP2, inference_mode taints unsharded all_gather buffers as inference
    # tensors, causing subsequent training backward passes to raise RuntimeError.
    with torch.no_grad():
        for wave in waves:
            example, is_real = wave[rank]
            pt = (
                int(example["prompt_tokens"])
                if completion_only_logits and example.get("prompt_tokens") is not None
                else None
            )
            loss = completion_only_ce_loss_fsdp(
                model,
                example["full"],
                prompt_tokens=pt,
                device=device,
                completion_only_logits=completion_only_logits,
                chunked_lm_head=chunked_lm_head,
                lm_head_chunk_size=lm_head_chunk_size,
            )
            if is_real:
                if not bool(torch.isfinite(loss)):
                    local_nonfinite = 1
                else:
                    n = int(example["supervised_tokens"])
                    local_nll += float(loss.item()) * n
                    local_tokens += n

    if dist.is_available() and dist.is_initialized():
        stats = torch.tensor(
            [local_nll, float(local_tokens), float(local_nonfinite)],
            dtype=torch.float64,
            device=device,
        )
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        total_nll = float(stats[0].item())
        total_tokens = int(round(stats[1].item()))
        any_nonfinite = stats[2].item() > 0.0
    else:
        total_nll = local_nll
        total_tokens = local_tokens
        any_nonfinite = local_nonfinite > 0

    if any_nonfinite or total_tokens <= 0:
        raise RuntimeError("Nonfinite or empty held-out evaluation loss across FSDP2 ranks")

    mean_loss = total_nll / float(total_tokens)
    return {
        "loss": mean_loss,
        "perplexity": math.exp(min(mean_loss, 80.0)),
        "supervised_tokens": total_tokens,
        "examples": len(eval_data),
    }


def verify_fsdp2_adapter_reload_parity(
    model: Any,
    adapter_dir: Path,
    probe_example: Mapping[str, Any],
    *,
    device: Any,
    completion_only_logits: bool = True,
    rtol: float = 1e-5,
    atol: float = 1e-5,
    allow_vision_lora: bool = False,
) -> dict[str, Any]:
    """In-place FSDP2 save/zero/reload logit parity check (all ranks in lockstep).

    Saves reference final-position logits, zeroes all LoRA DTensors in-place on
    every rank, reloads ``adapter_dir`` from disk via ``load_adapter_into_fsdp2``,
    and verifies ``torch.allclose(ref, reloaded, rtol=1e-5, atol=1e-5)`` collectively.
    """
    import torch
    import torch.distributed as dist

    probe = {k: v for k, v in probe_example["full"].items() if k != "labels"}
    dev_probe = _device_batch(probe, device)
    fwd_kwargs: dict[str, Any] = {"use_cache": False}
    if completion_only_logits:
        fwd_kwargs["logits_to_keep"] = 1

    model.eval()
    # Use torch.no_grad() (never torch.inference_mode()) under FSDP2: on PyTorch 2.14+
    # multi-GPU FSDP2, inference_mode taints unsharded all_gather buffers as inference
    # tensors, causing subsequent training backward passes to raise RuntimeError.
    with torch.no_grad():
        ref_logits = model(**dev_probe, **fwd_kwargs).logits[:, -1, :].float().cpu()

    # Zero every LoRA DTensor local shard in-place to prove reload actually restores weights.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if ".lora_" in name and param.requires_grad:
                _param_local_view(param).zero_()

    load_adapter_into_fsdp2(
        model,
        adapter_dir,
        device=device,
        adapter_name="default",
        allow_vision_lora=allow_vision_lora,
    )
    if dist.is_available() and dist.is_initialized():
        dist.barrier()

    model.eval()
    # Use torch.no_grad() (never torch.inference_mode()) under FSDP2: on PyTorch 2.14+
    # multi-GPU FSDP2, inference_mode taints unsharded all_gather buffers as inference
    # tensors, causing subsequent training backward passes to raise RuntimeError.
    with torch.no_grad():
        reloaded_logits = model(**dev_probe, **fwd_kwargs).logits[:, -1, :].float().cpu()

    local_max_abs = float((ref_logits - reloaded_logits).abs().max().item())
    local_match = bool(torch.allclose(ref_logits, reloaded_logits, rtol=rtol, atol=atol))

    if dist.is_available() and dist.is_initialized():
        vec = torch.tensor(
            [local_max_abs, 0.0 if local_match else 1.0],
            dtype=torch.float64,
            device=device,
        )
        dist.all_reduce(vec, op=dist.ReduceOp.MAX)
        global_max_abs = float(vec[0].item())
        global_match = vec[1].item() == 0.0
    else:
        global_max_abs = local_max_abs
        global_match = local_match

    if not global_match:
        raise RuntimeError(
            f"FSDP2 saved/reloaded adapter logit parity FAILED: max_abs={global_max_abs:.6e} "
            f"(rtol={rtol}, atol={atol})"
        )
    return {
        "adapter_reload_logits_match": True,
        "adapter_reload_logits_max_absolute_error": global_max_abs,
        "adapter_reload_rtol": rtol,
        "adapter_reload_atol": atol,
    }


def _collective_any_flag(flag: bool, device: Any) -> bool:
    import torch
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        return bool(flag)
    t = torch.tensor([1 if flag else 0], dtype=torch.int64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(t.item() > 0)


# ---------------------------------------------------------------------------
# Main single-node FSDP2 SFT/RFT experiment loop
# ---------------------------------------------------------------------------


def _pack_row_is_train(row: Mapping[str, Any], *, default_is_train: bool = True) -> bool:
    """Return True iff a raw JSONL/Parquet row belongs to the training split for packing."""
    raw_split = row.get("split")
    if isinstance(raw_split, str) and raw_split.strip():
        return raw_split.strip().lower() == "train"
    if raw_split is None or (isinstance(raw_split, str) and not raw_split.strip()):
        return bool(default_is_train and isinstance(row.get("messages"), list) and row["messages"])
    return False


def _resolve_pack_sequence_sources(
    data_dir: Path | str | None,
    *,
    rows: Sequence[Mapping[str, Any]],
    output_dir: Path,
    rank: int,
) -> tuple[list[Path], Callable[[Mapping[str, Any]], bool] | None]:
    """Resolve JSONL/Parquet pack sources and row filter matching ``data.load_rows`` split rules."""
    import torch.distributed as dist

    if data_dir is None:
        syn_path = output_dir / ".synthetic_train.jsonl"
        if rank == 0:
            output_dir.mkdir(parents=True, exist_ok=True)
            syn_path.write_text(
                "\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n",
                encoding="utf-8",
            )
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
        return [syn_path], None

    data_root = Path(data_dir).resolve(strict=True)
    jsonl_paths = sorted(data_root.glob("*.jsonl"))
    if jsonl_paths:
        non_eval_jsonl = [
            p for p in jsonl_paths if p.stem.lower() not in {"eval", "val", "validation"}
        ]
        if non_eval_jsonl:
            return non_eval_jsonl, _pack_row_is_train
        return jsonl_paths, lambda r: _pack_row_is_train(r, default_is_train=False)

    parquet_paths = sorted(data_root.glob("*.parquet"))
    if not parquet_paths:
        raise ValueError(
            f"No root-level *.jsonl or *.parquet files in {data_root} for --pack-sequences"
        )

    pq_jsonl = output_dir / ".packed_parquet_train.jsonl"
    if rank == 0:
        import pyarrow.parquet as pq

        output_dir.mkdir(parents=True, exist_ok=True)
        with pq_jsonl.open("w", encoding="utf-8") as fh:
            for pq_path in parquet_paths:
                default_is_train = pq_path.stem.lower() not in {"eval", "val", "validation"}
                pf = pq.ParquetFile(pq_path)
                for batch in pf.iter_batches(batch_size=1024):
                    for raw_row in batch.to_pylist():
                        if not isinstance(raw_row, dict):
                            raise ValueError(f"{pq_path.name}: expected row dicts")
                        if _pack_row_is_train(raw_row, default_is_train=default_is_train):
                            fh.write(json.dumps(raw_row, sort_keys=True, ensure_ascii=False) + "\n")
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    return [pq_jsonl], None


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
        raise RuntimeError("node_sft_rft requires allocated CUDA GPUs")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("node_sft_rft requires BF16-capable CUDA GPUs")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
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


def experiment(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import torch.distributed as dist
    from transformers import AutoConfig, AutoProcessor, AutoTokenizer

    rank, _local_rank, world_size, device, mesh, created_pg = _init_distributed()
    wb = OptionalWandbLogger(run=None)
    output_dir = args.output_dir.resolve()
    output_prepared = False
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    stop_requested = False

    def _on_sigterm(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, _on_sigterm)

    try:

        def _prepare_or_validate_output() -> dict[str, Any] | None:
            if args.resume is not None:
                resumed_meta = inspect_fsdp_sft_checkpoint(args.resume)
                start_step_pre = int(resumed_meta["state"].get("global_step", -1))
                if start_step_pre < 0 or start_step_pre > args.steps:
                    raise CheckpointError(
                        f"Checkpoint global_step={start_step_pre} is out of range for --steps={args.steps}"
                    )
                has_owned = any(
                    (output_dir / name).exists() or (output_dir / name).is_symlink()
                    for name in _DEFAULT_OWNED_OUTPUT_NAMES
                )
                if has_owned and not (output_dir / "checkpoints").is_dir():
                    raise FileExistsError(
                        "Output directory already contains non-checkpointed training evidence; "
                        "choose a new --output-dir"
                    )
                output_dir.mkdir(parents=True, exist_ok=True)
                return resumed_meta
            if (output_dir / "checkpoints").exists() or (output_dir / "checkpoints").is_symlink():
                raise FileExistsError(
                    "Output directory already contains checkpoints; pass --resume or choose a new --output-dir"
                )
            prepare_output_directory(output_dir)
            return None

        _run_rank0_and_broadcast_error(
            _prepare_or_validate_output,
            rank=rank,
            context="output directory preparation",
        )
        output_prepared = True

        torch.backends.cuda.matmul.allow_tf32 = False
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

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

        config = AutoConfig.from_pretrained(str(args.model), **load_kwargs)
        vision = hasattr(config, "vision_config")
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

        rows, eval_rows, dataset_hash = load_rows(
            args.data_dir,
            vision,
            raw_completion=args.raw_completion,
            optional_images=vision,
        )
        if args.pack_sequences and any(r.get("has_image") for r in rows):
            raise ValueError("--pack-sequences only supports text-only training rows")
        eval_rows = sorted(eval_rows, key=lambda r: r["id"])[: args.eval_limit]

        img_proc_kwargs: dict[str, Any] = {}
        if vision:
            img_proc_kwargs = build_image_processor_kwargs(
                family,
                image_resolution=args.image_resolution,
                max_image_pixels=args.max_image_pixels,
            )
            processor = AutoProcessor.from_pretrained(
                str(args.model), **load_kwargs, **img_proc_kwargs
            )
        else:
            processor = AutoTokenizer.from_pretrained(str(args.model), **load_kwargs)

        lazy_mode = bool(args.lazy_encode or args.pack_sequences)
        sft_all_turns = bool(getattr(args, "sft_all_turns", False))
        full_ft = bool(getattr(args, "full_ft", False))
        save_on_cpu_arg = getattr(args, "save_on_cpu", None)
        eff_save_on_cpu = bool(full_ft) if save_on_cpu_arg is None else bool(save_on_cpu_arg)
        grad_ckpt = bool(getattr(args, "gradient_checkpointing", True))
        eff_activation_offload = bool(getattr(args, "activation_offload", False))
        eff_fsdp_cpu_offload = bool(getattr(args, "fsdp_cpu_offload", False))
        step_schedule: list[list[int]] = []
        train_by_idx: dict[int, dict[str, Any]] = {}
        if not args.pack_sequences:
            step_schedule = build_sft_step_indices(
                len(rows), steps=args.steps, batch_size=args.batch_size, seed=args.seed
            )
            if not lazy_mode:
                needed_train_indices = sorted({idx for batch in step_schedule for idx in batch})
                for idx in needed_train_indices:
                    encoded = encode_node_sft_example(
                        rows[idx],
                        processor,
                        vision=vision,
                        max_length=args.max_length,
                        family=family,
                        reasoning_effort=args.reasoning_effort,
                        raw_completion=args.raw_completion,
                        enable_thinking=args.enable_thinking,
                        loss_mode=args.loss_mode,
                        per_row_reasoning_effort=args.per_row_reasoning_effort,
                        sft_all_turns=sft_all_turns,
                    )
                    # Drop unused duplicate prompt pixel_values to halve host RAM footprint.
                    encoded.pop("prompt", None)
                    train_by_idx[idx] = encoded

        eval_data: list[dict[str, Any]] = []
        for row in eval_rows:
            encoded = encode_node_sft_example(
                row,
                processor,
                vision=vision,
                max_length=args.max_length,
                family=family,
                reasoning_effort=args.reasoning_effort,
                raw_completion=args.raw_completion,
                enable_thinking=args.enable_thinking,
                loss_mode=args.loss_mode,
                per_row_reasoning_effort=args.per_row_reasoning_effort,
                sft_all_turns=sft_all_turns,
            )
            encoded.pop("prompt", None)
            eval_data.append(encoded)

        allow_vision_lora = bool(getattr(args, "allow_vision_lora", False))
        vision_lora_scope = str(getattr(args, "vision_lora_scope", "merger"))
        ple_cpu_offload = bool(getattr(args, "ple_cpu_offload", False))

        t_load0 = time.perf_counter()
        built = build_fsdp2_lora_model(
            args.model,
            mesh=mesh,
            device=device,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.0,
            attn_implementation=args.attn_implementation,
            lora_targets=args.lora_targets,
            gradient_checkpointing=grad_ckpt,
            init_adapter=args.init_adapter,
            model_family=family.name,
            revision=args.revision,
            seed=args.seed,
            rank=rank,
            trust_remote_code=trust_remote_code,
            allow_vision_lora=allow_vision_lora,
            vision_lora_scope=vision_lora_scope,
            ple_cpu_offload=ple_cpu_offload,
            full_ft=full_ft,
            cpu_offload=eff_fsdp_cpu_offload,
        )
        load_s = time.perf_counter() - t_load0

        model = built["model"]
        trainable: dict[str, Any] = built["trainable"]
        loader_spec = built["loader_spec"]
        use_completion_only_logits = (
            args.completion_only_logits != "off"
            and not args.pack_sequences
            and args.loss_mode != "full_document"
        )
        use_chunked_lm_head = bool(
            loader_spec.use_chunked_lm_head or should_use_chunked_lm_head(model, config)
        )

        run_identity: dict[str, Any] = {
            "workflow": "node_sft_rft",
            "model": str(args.model),
            "revision": args.revision,
            "model_family": family.name,
            "dataset_sha256": dataset_hash,
            "loss_mode": args.loss_mode,
            "pack_sequences": bool(args.pack_sequences),
            "max_length": int(args.max_length),
            "batch_size": int(args.batch_size),
            "lora_rank": int(built["lora_rank"]),
            "lora_alpha": int(built["lora_alpha"]),
            "lora_targets": list(built["target_modules"]),
            "raw_completion": bool(args.raw_completion),
            "reasoning_effort": args.reasoning_effort,
            "enable_thinking": args.enable_thinking,
            "seed": int(args.seed),
            "world_size": int(world_size),
        }
        if allow_vision_lora:
            run_identity["allow_vision_lora"] = True
            run_identity["vision_lora_scope"] = vision_lora_scope
        if full_ft:
            run_identity["full_ft"] = True
        if sft_all_turns:
            run_identity["sft_all_turns"] = True

        run_config: dict[str, Any] = {
            "workflow": "node_sft_rft",
            "model": str(args.model),
            "revision": args.revision,
            "model_family": family.name,
            "run_name": args.run_name,
            "world_size": world_size,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "min_lr": args.min_lr,
            "warmup_steps": args.warmup_steps,
            "max_length": args.max_length,
            "full_ft": full_ft,
            "save_on_cpu": eff_save_on_cpu,
            "sft_all_turns": sft_all_turns,
            "gradient_checkpointing": grad_ckpt,
            "activation_offload": eff_activation_offload,
            "fsdp_cpu_offload": eff_fsdp_cpu_offload,
            "lora_rank": built["lora_rank"],
            "lora_alpha": built["lora_alpha"],
            "lora_target_count": len(built["target_modules"]),
            "reasoning_effort": args.reasoning_effort,
            "raw_completion": bool(args.raw_completion),
            "lazy_encode": bool(args.lazy_encode),
            "pack_sequences": bool(args.pack_sequences),
            "loss_mode": args.loss_mode,
            "save_every": args.save_every,
            "init_adapter": str(args.init_adapter) if args.init_adapter is not None else None,
            "resume": str(args.resume) if args.resume is not None else None,
            "resume_kind": (
                "full-checkpoint-resume"
                if args.resume is not None
                else (
                    "full-ft"
                    if full_ft
                    else (
                        "adapter-warm-start; fresh optimizer/RNG/dataloader"
                        if args.init_adapter is not None
                        else "fresh-lora"
                    )
                )
            ),
            "attn_implementation": built["attn_implementation"],
            "vision_attn_implementation": built.get("vision_attn_implementation"),
            "lora_targets_preset": built.get("lora_targets_preset", args.lora_targets),
            "trust_remote_code": trust_remote_code,
            "allow_vision_lora": allow_vision_lora,
            "vision_lora_scope": vision_lora_scope,
            "ple_cpu_offload": ple_cpu_offload,
            "kda_patched": built["kda_patched"],
            "completion_only_logits": use_completion_only_logits,
            "chunked_lm_head": use_chunked_lm_head,
            "lm_head_chunk_size": args.lm_head_chunk_size,
            "image_processor_kwargs": img_proc_kwargs,
            "dataset_sha256": dataset_hash,
            "train_examples": len(rows),
            "train_examples_encoded": len(train_by_idx),
            "eval_examples": len(eval_data),
            "load_seconds": round(load_s, 2),
            "load_stats": built["load_stats"],
            "seed": args.seed,
        }

        if rank == 0:
            atomic_write_json(output_dir / "config.json", run_config)
            atomic_write_json(
                output_dir / "eval-inputs.local.json",
                [
                    {"id": r["id"], "prompt": r["prompt"], "image": r.get("image")}
                    for r in eval_rows
                ],
            )
            atomic_write_json(
                output_dir / "eval-targets.local.json",
                [{"id": r["id"], "target": r["target"]} for r in eval_rows],
            )
            wb = OptionalWandbLogger.create(
                project=args.wandb_project,
                entity=args.wandb_entity,
                name=args.wandb_run_name or args.run_name,
                config=run_config,
            )

        stream: PackedSequenceStream | None = None
        if args.pack_sequences:
            pack_paths, pack_filter = _resolve_pack_sequence_sources(
                args.data_dir,
                rows=rows,
                output_dir=output_dir,
                rank=rank,
            )

            def _encode_raw_for_pack(raw_row: dict[str, Any]) -> dict[str, Any]:
                row_copy = dict(raw_row)
                if "messages" in row_copy and row_copy["messages"] is not None:
                    row_copy = normalize_messages_sft_row(row_copy)
                elif args.raw_completion:
                    comp = row_copy.get("raw_completion")
                    if comp is None:
                        comp = row_copy.get("target")
                    row_copy["target"] = comp
                enc = encode_node_sft_example(
                    row_copy,
                    processor,
                    vision=False,
                    max_length=args.max_length,
                    family=family,
                    reasoning_effort=args.reasoning_effort,
                    raw_completion=args.raw_completion,
                    enable_thinking=args.enable_thinking,
                    loss_mode=args.loss_mode,
                    per_row_reasoning_effort=args.per_row_reasoning_effort,
                    sft_all_turns=sft_all_turns,
                )
                return {
                    "id": str(row_copy["id"]),
                    "input_ids": enc["full"]["input_ids"][0].tolist(),
                    "labels": enc["full"]["labels"][0].tolist(),
                }

            stream = PackedSequenceStream(
                pack_paths,
                args.max_length,
                seed=args.seed,
                encode_fn=_encode_raw_for_pack,
                row_filter=pack_filter,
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

        start_step = 0
        total_input_tokens = 0
        total_sup_tokens = 0
        if args.resume is not None:
            resumed = load_fsdp_sft_checkpoint(
                args.resume,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                expected_identity=run_identity,
                device=device,
                rank=rank,
                world_size=world_size,
                full_ft=full_ft,
                allow_vision_lora=allow_vision_lora,
            )
            resumed_state = resumed["state"]
            start_step = int(resumed_state["global_step"])
            total_input_tokens = int(resumed_state.get("input_tokens", 0))
            total_sup_tokens = int(resumed_state.get("supervised_tokens", 0))
            if stream is not None:
                stream.load_state_dict(resumed_state["packed_stream_state"])

        if full_ft:
            tracked_names = sorted(trainable)[:8]
            initial_local = {
                name: _param_local_view(trainable[name]).detach().float().cpu().clone()
                for name in tracked_names
            }
        else:
            initial_local = {
                name: _param_local_view(param).detach().float().cpu().clone()
                for name, param in trainable.items()
            }

        before = evaluate_fsdp_sft(
            model,
            eval_data,
            rank=rank,
            world_size=world_size,
            device=device,
            completion_only_logits=use_completion_only_logits,
            chunked_lm_head=use_chunked_lm_head,
            lm_head_chunk_size=args.lm_head_chunk_size,
        )
        if rank == 0:
            wb.log({f"eval_before/{k}": v for k, v in before.items()}, step=start_step)
            print(json.dumps({"event": "eval_before", **before}), flush=True)

        history: list[dict[str, Any]] = []
        saved_ckpts: list[dict[str, Any]] = []
        steps_completed = start_step
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        t_train0 = time.perf_counter()

        for step_idx in range(start_step + 1, args.steps + 1):
            if _collective_any_flag(stop_requested, device):
                stop_requested = True
                break

            t_step0 = time.perf_counter()
            if stream is not None:
                packs = stream.take_packs(args.batch_size)
                batch_examples: list[dict[str, Any]] = []
                for pack in packs:
                    p_ids = pack["input_ids"]
                    p_labels = pack["labels"]
                    sup_count = sum(1 for tok in p_labels[1:] if tok != -100)
                    if sup_count <= 0:
                        raise ValueError(f"{pack['id']}: zero supervised tokens after packing")
                    batch_examples.append(
                        {
                            "id": pack["id"],
                            "full": {
                                "input_ids": torch.tensor([p_ids], dtype=torch.long),
                                "attention_mask": torch.ones((1, len(p_ids)), dtype=torch.long),
                                "labels": torch.tensor([p_labels], dtype=torch.long),
                            },
                            "tokens": len(p_ids),
                            "prompt_tokens": None,
                            "supervised_tokens": sup_count,
                            "has_image": False,
                        }
                    )
                dummy_pack = min(batch_examples, key=lambda ex: int(ex["tokens"]))
                waves = plan_dp_waves(batch_examples, world_size=world_size, dummy_item=dummy_pack)
            else:
                batch_indices = step_schedule[step_idx - 1]
                if lazy_mode:
                    batch_examples = []
                    for idx in batch_indices:
                        encoded = encode_node_sft_example(
                            rows[idx],
                            processor,
                            vision=vision,
                            max_length=args.max_length,
                            family=family,
                            reasoning_effort=args.reasoning_effort,
                            raw_completion=args.raw_completion,
                            enable_thinking=args.enable_thinking,
                            loss_mode=args.loss_mode,
                            per_row_reasoning_effort=args.per_row_reasoning_effort,
                            sft_all_turns=sft_all_turns,
                        )
                        encoded.pop("prompt", None)
                        batch_examples.append(encoded)
                else:
                    batch_examples = [train_by_idx[i] for i in batch_indices]
                waves = plan_modality_waves(batch_examples, world_size=world_size)

            global_sup_tokens = sum(int(ex["supervised_tokens"]) for ex in batch_examples)
            global_input_tokens = sum(int(ex["tokens"]) for ex in batch_examples)

            cur_lr = float(optimizer.param_groups[0]["lr"])
            optimizer.zero_grad(set_to_none=True)
            model.train()

            local_weighted_nll = 0.0
            local_nonfinite_loss = False

            for wave in waves:
                example, is_real = wave[rank]
                pt = (
                    int(example["prompt_tokens"])
                    if use_completion_only_logits and example.get("prompt_tokens") is not None
                    else None
                )
                act_ctx = (
                    torch.autograd.graph.save_on_cpu(pin_memory=True)
                    if eff_activation_offload
                    else contextlib.nullcontext()
                )
                with act_ctx:
                    loss = completion_only_ce_loss_fsdp(
                        model,
                        example["full"],
                        prompt_tokens=pt,
                        device=device,
                        completion_only_logits=use_completion_only_logits,
                        chunked_lm_head=use_chunked_lm_head,
                        lm_head_chunk_size=args.lm_head_chunk_size,
                    )
                    if is_real:
                        if not bool(torch.isfinite(loss)):
                            local_nonfinite_loss = True
                            scaled = loss.nan_to_num(0.0) * 0.0
                        else:
                            sup_toks = int(example["supervised_tokens"])
                            weight = compute_dp_token_loss_weight(
                                sup_toks, global_sup_tokens, world_size
                            )
                            local_weighted_nll += float(loss.detach().item()) * float(sup_toks)
                            scaled = loss * weight
                    else:
                        scaled = loss.nan_to_num(0.0) * 0.0
                scaled.backward()

            step_has_vision = any(bool(ex.get("has_image")) for ex in batch_examples)
            if lazy_mode:
                del batch_examples, waves

            nonfinite_grad_names = [
                name
                for name, p in trainable.items()
                if p.grad is not None and not bool(torch.isfinite(_param_local_view(p.grad)).all())
            ]
            local_nonfinite_grad = bool(nonfinite_grad_names)
            if local_nonfinite_grad:
                import sys

                print(
                    f"[rank {rank}] Nonfinite LoRA gradients at step {step_idx} "
                    f"({len(nonfinite_grad_names)} params, sample={nonfinite_grad_names[:5]})",
                    file=sys.stderr,
                    flush=True,
                )

            def _is_optional_grad_param(param_name: str) -> bool:
                low = param_name.lower()
                if ".indexer." in low:
                    return True
                if not step_has_vision and ("vision" in low or "visual" in low):
                    return True
                return False

            missing_grad_names = [
                name
                for name, p in trainable.items()
                if p.grad is None and not _is_optional_grad_param(name)
            ]
            local_missing_grad = bool(missing_grad_names)
            if local_missing_grad:
                import sys

                print(
                    f"[rank {rank}] Missing LoRA gradients at step {step_idx} "
                    f"({len(missing_grad_names)} params, sample={missing_grad_names[:5]})",
                    file=sys.stderr,
                    flush=True,
                )

            bad_flags = torch.tensor(
                [
                    1 if local_nonfinite_loss else 0,
                    1 if local_nonfinite_grad else 0,
                    1 if local_missing_grad else 0,
                ],
                dtype=torch.int64,
                device=device,
            )
            dist.all_reduce(bad_flags, op=dist.ReduceOp.MAX)
            if bad_flags[0].item() > 0:
                optimizer.zero_grad(set_to_none=True)
                raise RuntimeError(f"Nonfinite SFT training loss at step {step_idx}")
            if bad_flags[1].item() > 0:
                optimizer.zero_grad(set_to_none=True)
                raise RuntimeError(f"Nonfinite LoRA gradients at step {step_idx}")
            if bad_flags[2].item() > 0:
                optimizer.zero_grad(set_to_none=True)
                raise RuntimeError(f"Missing LoRA gradients at step {step_idx}")

            grad_norm = _clip_grad_norm(
                list(trainable.values()),
                args.max_grad_norm,
                cpu_offload=eff_fsdp_cpu_offload,
                device=device,
            )
            if _collective_any_flag(not math.isfinite(grad_norm) or grad_norm == 0.0, device):
                optimizer.zero_grad(set_to_none=True)
                raise RuntimeError(
                    f"Invalid or zero LoRA gradient norm at step {step_idx}: {grad_norm}"
                )

            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize(device)
            steps_completed = step_idx

            nll_tensor = torch.tensor([local_weighted_nll], dtype=torch.float64, device=device)
            dist.all_reduce(nll_tensor, op=dist.ReduceOp.SUM)
            step_loss = float(nll_tensor.item()) / float(global_sup_tokens)

            peak_t = torch.tensor(
                [torch.cuda.max_memory_allocated(device) / 2**30],
                dtype=torch.float64,
                device=device,
            )
            dist.all_reduce(peak_t, op=dist.ReduceOp.MAX)

            total_input_tokens += global_input_tokens
            total_sup_tokens += global_sup_tokens
            elapsed = max(time.perf_counter() - t_train0, 1e-6)
            step_s = time.perf_counter() - t_step0

            rec = {
                "step": step_idx,
                "train/loss": step_loss,
                "train/grad_norm": grad_norm,
                "train/lr": cur_lr,
                "train/step_seconds": round(step_s, 3),
                "train/input_tokens_per_second": total_input_tokens / elapsed,
                "train/supervised_tokens_per_second": total_sup_tokens / elapsed,
                "train/peak_memory_gib": round(float(peak_t.item()), 2),
            }
            history.append(rec)
            if rank == 0:
                wb.log({k: v for k, v in rec.items() if k != "step"}, step=step_idx)
                print(json.dumps({"event": "train", **rec}), flush=True)

            stop_requested = _collective_any_flag(stop_requested, device)
            should_save_ckpt = (
                args.save_every > 0 and step_idx % args.save_every == 0
            ) or stop_requested
            if should_save_ckpt:
                ckpt_state: dict[str, Any] = {
                    "global_step": step_idx,
                    "input_tokens": total_input_tokens,
                    "supervised_tokens": total_sup_tokens,
                }
                if stream is not None:
                    ckpt_state["packed_stream_state"] = stream.state_dict()
                _ckpt_dir, ckpt_meta = save_fsdp_sft_checkpoint(
                    output_dir / "checkpoints",
                    step=step_idx,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    state=ckpt_state,
                    identity=run_identity,
                    rank=rank,
                    world_size=world_size,
                    full_ft=full_ft,
                    allow_vision_lora=allow_vision_lora,
                )
                if rank == 0:
                    atomic_write_json(output_dir / "checkpoint-latest.json", ckpt_meta)
                    saved_ckpts.append(ckpt_meta)
            if stop_requested:
                break

        train_seconds = max(time.perf_counter() - t_train0, 1e-6)

        local_delta_sq = 0.0
        local_changed = 0
        local_nonfinite_param = False
        delta_items = (
            ((name, trainable[name]) for name in initial_local) if full_ft else trainable.items()
        )
        for name, param in delta_items:
            cur_local = _param_local_view(param).detach().float().cpu()
            if not bool(torch.isfinite(cur_local).all()):
                local_nonfinite_param = True
                continue
            diff = cur_local - initial_local[name]
            local_delta_sq += float(diff.double().square().sum().item())
            local_changed += int(torch.count_nonzero(diff).item())

        delta_vec = torch.tensor(
            [local_delta_sq, float(local_changed), 1.0 if local_nonfinite_param else 0.0],
            dtype=torch.float64,
            device=device,
        )
        dist.all_reduce(delta_vec, op=dist.ReduceOp.SUM)
        if delta_vec[2].item() > 0.0:
            raise RuntimeError("Nonfinite trained parameter detected after training")
        global_delta_sq = float(delta_vec[0].item())
        global_changed = int(round(delta_vec[1].item()))
        if history and (global_changed == 0 or global_delta_sq == 0.0):
            raise RuntimeError("Optimizer completed without changing any trainable weights")

        after = evaluate_fsdp_sft(
            model,
            eval_data,
            rank=rank,
            world_size=world_size,
            device=device,
            completion_only_logits=use_completion_only_logits,
            chunked_lm_head=use_chunked_lm_head,
            lm_head_chunk_size=args.lm_head_chunk_size,
        )
        if rank == 0:
            wb.log({f"eval_after/{k}": v for k, v in after.items()}, step=args.steps + 1)
            print(json.dumps({"event": "eval_after", **after}), flush=True)

        reload_report: dict[str, Any] = {}
        vllm_export_metrics: dict[str, Any] = {}
        hf_export_dir: Path | None = None
        if full_ft:
            if eff_save_on_cpu:
                hf_export_dir = save_on_cpu(
                    model,
                    output_dir / "hf_model",
                    processor=processor,
                    config=config,
                    rank=rank,
                    overwrite=True,
                )
        else:
            adapter_dir = output_dir / "adapter"
            gather_and_save_peft_adapter(
                model,
                adapter_dir,
                processor=processor,
                adapter_name="default",
                rank=rank,
                overwrite=True,
                allow_vision_lora=allow_vision_lora,
            )

            reload_report = verify_fsdp2_adapter_reload_parity(
                model,
                adapter_dir,
                eval_data[0],
                device=device,
                completion_only_logits=use_completion_only_logits,
                allow_vision_lora=allow_vision_lora,
            )

            if args.export_vllm_adapter:

                def _export_vllm_on_rank0() -> dict[str, Any]:
                    vllm_dir = output_dir / "adapter-vllm"
                    if allow_vision_lora:
                        vllm_export = loader_spec.export_vllm_adapter(
                            adapter_dir,
                            vllm_dir,
                            overwrite=True,
                            allow_vision_lora=True,
                        )
                        loader_spec.verify_vllm_adapter(
                            vllm_dir, expected_hf_dir=adapter_dir, allow_vision_lora=True
                        )
                    else:
                        vllm_export = loader_spec.export_vllm_adapter(
                            adapter_dir, vllm_dir, overwrite=True
                        )
                        loader_spec.verify_vllm_adapter(vllm_dir, expected_hf_dir=adapter_dir)
                    return {
                        "vllm_adapter_format": vllm_export.get("format"),
                        "vllm_adapter_manifest_sha256": vllm_export["manifest_sha256"],
                        "vllm_adapter_payload_sha256": vllm_export["payload_sha256"],
                        "vllm_adapter_tensor_count": vllm_export["tensor_count"],
                        "vllm_adapter_remapped_forget_gate_tensors": vllm_export.get(
                            "remapped_forget_gate_tensors", 0
                        ),
                    }

                exported_res = _run_rank0_and_broadcast_error(
                    _export_vllm_on_rank0, rank=rank, context="vLLM adapter export"
                )
                if rank == 0 and isinstance(exported_res, dict):
                    vllm_export_metrics = exported_res

        metrics: dict[str, Any] = {
            "status": "stopped_sigterm" if stop_requested else "passed",
            "workflow": "node_sft_rft",
            "model": str(args.model),
            "model_family": family.name,
            "world_size": world_size,
            "dataset_sha256": dataset_hash,
            "eval_before": before,
            "eval_after": after,
            "eval_loss_delta": after["loss"] - before["loss"],
            "lora_delta_l2": math.sqrt(global_delta_sq),
            "lora_changed_elements": global_changed,
            "full_ft": full_ft,
            "save_on_cpu": eff_save_on_cpu,
            "sft_all_turns": sft_all_turns,
            "activation_offload": eff_activation_offload,
            "fsdp_cpu_offload": eff_fsdp_cpu_offload,
            **({"hf_model_dir": str(hf_export_dir)} if hf_export_dir is not None else {}),
            **reload_report,
            "steps": args.steps,
            "steps_completed": steps_completed,
            "checkpoints": saved_ckpts,
            "lazy_encode": bool(args.lazy_encode),
            "pack_sequences": bool(args.pack_sequences),
            "loss_mode": args.loss_mode,
            "train_seconds": round(train_seconds, 2),
            "train_input_tokens": total_input_tokens,
            "train_supervised_tokens": total_sup_tokens,
            "train_input_tokens_per_second": total_input_tokens / train_seconds,
            "train_supervised_tokens_per_second": total_sup_tokens / train_seconds,
            "train_peak_memory_gib": (
                max(row["train/peak_memory_gib"] for row in history) if history else 0.0
            ),
            **vllm_export_metrics,
            "wandb_run": wb.run_info,
            "history": history,
        }
        if rank == 0:
            atomic_write_json(output_dir / "metrics.json", metrics)
            atomic_write_json(
                output_dir / "metrics-summary.json",
                {k: v for k, v in metrics.items() if k != "history"},
            )
            wb_payload: dict[str, Any] = {
                "validation/lora_delta_l2": metrics["lora_delta_l2"],
            }
            if "adapter_reload_logits_match" in reload_report:
                wb_payload["validation/adapter_reload_match"] = int(
                    reload_report["adapter_reload_logits_match"]
                )
                wb_payload["validation/adapter_reload_max_abs"] = reload_report[
                    "adapter_reload_logits_max_absolute_error"
                ]
            wb.log(wb_payload, step=args.steps + 1)
            print(
                json.dumps(
                    {
                        "event": "passed",
                        "eval_loss_delta": metrics["eval_loss_delta"],
                        "full_ft": full_ft,
                        "adapter_reload_logits_match": reload_report.get(
                            "adapter_reload_logits_match"
                        ),
                        "vllm_adapter_tensor_count": vllm_export_metrics.get(
                            "vllm_adapter_tensor_count"
                        ),
                        "hf_model_dir": str(hf_export_dir) if hf_export_dir is not None else None,
                    }
                ),
                flush=True,
            )
        return metrics
    except BaseException as exc:
        if rank == 0 and output_prepared:
            try:
                atomic_write_json(
                    output_dir / "failure.json",
                    {
                        "status": "failed",
                        "workflow": "node_sft_rft",
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    },
                )
            except Exception:  # noqa: BLE001
                pass
        raise
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        if rank == 0:
            wb.finish()
        if created_pg and dist.is_initialized():
            dist.destroy_process_group()


def main(argv: Sequence[str] | None = None) -> None:
    """Console/module entrypoint; heavy dependencies load only after CPU CLI validation."""
    experiment(arguments(argv))


if __name__ == "__main__":
    main()
