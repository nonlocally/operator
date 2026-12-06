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
import hashlib
import json
import math
import os
import random
import re
import signal
import time
from collections.abc import Mapping, Sequence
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
    build_image_processor_kwargs,
    detect_model_family,
    encode_qwen4_sft_tokens_and_labels,
    is_native_qwen4_processor,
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

    if args.revision is not None:
        if not re.fullmatch(r"[0-9a-fA-F]{40}", args.revision):
            parser.error("--revision must be an immutable 40-character hexadecimal commit SHA")
        args.revision = args.revision.lower()

    for name, low, high in (
        ("steps", 1, 100_000),
        ("batch_size", 1, 256),
        ("max_length", 128, 131072),
        ("max_new_tokens", 1, 32768),
        ("lora_rank", 1, 128),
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
    if args.lora_alpha is None:
        args.lora_alpha = args.lora_rank * 2
    if not 1 <= args.lora_alpha <= 512:
        parser.error("--lora-alpha must be in 1..512")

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
        dist.init_process_group(backend="nccl", device_id=device)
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
            gradient_checkpointing=True,
            init_adapter=args.init_adapter,
            model_family=family.name,
            revision=args.revision,
            seed=args.seed,
            rank=rank,
            trust_remote_code=trust_remote_code,
            allow_vision_lora=allow_vision_lora,
            vision_lora_scope=vision_lora_scope,
            ple_cpu_offload=ple_cpu_offload,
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
                    "adapter-warm-start; fresh optimizer/RNG/dataloader"
                    if args.init_adapter is not None
                    else "fresh-lora"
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
            if args.data_dir is None:
                syn_path = output_dir / ".synthetic_train.jsonl"
                if rank == 0:
                    syn_path.write_text(
                        "\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n",
                        encoding="utf-8",
                    )
                if dist.is_available() and dist.is_initialized():
                    dist.barrier()
                pack_paths = [syn_path]
                pack_filter = None
            else:
                pack_paths = sorted(Path(args.data_dir).resolve(strict=True).glob("*.jsonl"))
                pack_filter = lambda r: str(r.get("split", "")).strip().lower() == "train"  # noqa: E731

            def _encode_raw_for_pack(raw_row: dict[str, Any]) -> dict[str, Any]:
                row_copy = dict(raw_row)
                if args.raw_completion:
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
                allow_vision_lora=allow_vision_lora,
            )
            resumed_state = resumed["state"]
            start_step = int(resumed_state["global_step"])
            total_input_tokens = int(resumed_state.get("input_tokens", 0))
            total_sup_tokens = int(resumed_state.get("supervised_tokens", 0))
            if stream is not None:
                stream.load_state_dict(resumed_state["packed_stream_state"])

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

            raw_norm = torch.nn.utils.clip_grad_norm_(list(trainable.values()), args.max_grad_norm)
            grad_norm = _full_scalar(raw_norm)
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
        for name, param in trainable.items():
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
            raise RuntimeError("Nonfinite trained LoRA parameter detected after training")
        global_delta_sq = float(delta_vec[0].item())
        global_changed = int(round(delta_vec[1].item()))
        if history and (global_changed == 0 or global_delta_sq == 0.0):
            raise RuntimeError("Optimizer completed without changing any LoRA weights")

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

        vllm_export_metrics: dict[str, Any] = {}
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
            wb.log(
                {
                    "validation/adapter_reload_match": int(
                        reload_report["adapter_reload_logits_match"]
                    ),
                    "validation/adapter_reload_max_abs": reload_report[
                        "adapter_reload_logits_max_absolute_error"
                    ],
                    "validation/lora_delta_l2": metrics["lora_delta_l2"],
                },
                step=args.steps + 1,
            )
            print(
                json.dumps(
                    {
                        "event": "passed",
                        "eval_loss_delta": metrics["eval_loss_delta"],
                        "adapter_reload_logits_match": reload_report["adapter_reload_logits_match"],
                        "vllm_adapter_tensor_count": vllm_export_metrics.get(
                            "vllm_adapter_tensor_count"
                        ),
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
