#!/usr/bin/env python3
"""Bounded single-GPU LoRA SFT / Thinking-RFT trainer with optional W&B logging.

JSONL contract: ``{id, prompt, target, split, image?, history?, raw_completion?}``.
Images are local paths relative to ``--data-dir``. The prompt is passed verbatim
to the model's native chat template (or Inkling wire renderer). Only assistant
tokens receive loss. Source prompts, targets, and images are never uploaded by
this script.
"""

from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
import random
import re
import time
from pathlib import Path
from typing import Any

from nlop.data import (
    assistant_token_labels,
    cuda_batch,
    load_rows,
    prepare_output_directory,
    supervision_weights,
    synthetic_rows,
)
from nlop.inkling import (
    ATTN_IMPLEMENTATIONS,
    INKLING_END_MESSAGE_TOKEN,
    INKLING_END_SAMPLING_TOKEN,
    INKLING_MODEL_MARKER,
    INKLING_TEXT_MARKER,
    LORA_TARGET_PRESETS,
    build_inkling_multiturn_hf_prompt,
    detect_template_system_turn,
    extract_inkling_response,
    history_clean_text,
    is_inkling_model,
    normalize_reasoning_effort,
    resolve_attn_implementation,
    select_lora_target_modules,
    validate_inkling_vision_budget,
)
from nlop.model_families import (
    FP8_MODES,
    IMAGE_RESOLUTION_MODES,
    MODEL_FAMILIES,
    ModelFamilyAdapter,
    build_fp8_quantization_config,
    build_image_processor_kwargs,
    detect_model_family,
    export_vllm_adapter,
    parse_xml_think_trace,
    render_family_sft_pair,
    resolve_inkling_effort,
    resolve_model_family,
    verify_vllm_adapter_export,
)
from nlop.telemetry import OptionalWandbLogger, atomic_write_json

__all__ = [
    "arguments",
    "assistant_token_labels",
    "completion_only_ce_loss",
    "compute_sft_loss",
    "cuda_batch",
    "encode",
    "evaluate",
    "experiment",
    "generate",
    "load_rows",
    "main",
    "model_supports_logits_to_keep",
    "prepare_output_directory",
    "python_parses",
    "require_single_cuda_gpu",
    "supervision_weights",
    "synthetic_rows",
    "write_json",
]


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument(
        "--revision", required=True, help="Immutable 40-character model commit SHA."
    )
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Effective batch size, accumulated as single-example microbatches.",
    )
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--max-image-pixels", type=int, default=256 * 28 * 28)
    parser.add_argument(
        "--image-resolution",
        choices=IMAGE_RESOLUTION_MODES,
        default="native",
        help=(
            "Vision processor image resolution mode ('native' uses longest_edge=16777216 so "
            "high-resolution images keep full tokens; 'budget' caps at --max-image-pixels)."
        ),
    )
    parser.add_argument("--eval-limit", type=int, default=8)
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
        help=(
            "FP8 loading mode ('auto' uses FineGrainedFP8Config(dequantize=True) on FP8 checkpoints)."
        ),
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
        "--attn-implementation",
        choices=ATTN_IMPLEMENTATIONS,
        default="auto",
        help="Attention backend ('auto' selects eager for inkling2_loop or non-SDPA models).",
    )
    parser.add_argument(
        "--lora-targets",
        choices=LORA_TARGET_PRESETS,
        default="auto",
        help="Language-attention LoRA target preset.",
    )
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=None)
    parser.add_argument(
        "--init-adapter",
        type=Path,
        default=None,
        help=(
            "Optional HF PEFT LoRA directory for adapter-only warm-start "
            "(fresh optimizer/RNG/dataloader; distinct from full training resume)."
        ),
    )
    parser.add_argument(
        "--reasoning-effort",
        default=None,
        help=(
            "Optional chat-template reasoning_effort "
            "(none|minimal|low|medium|high|xhigh|max or [0.0, 0.99])."
        ),
    )
    parser.add_argument(
        "--completion-only-logits",
        choices=("auto", "on", "off"),
        default="auto",
        help="Project lm_head only on supervised completion positions via logits_to_keep.",
    )
    parser.add_argument(
        "--raw-completion",
        action="store_true",
        help="Supervise full raw completions (e.g. thinking traces) after the prompt.",
    )
    parser.add_argument(
        "--export-vllm-adapter",
        action="store_true",
        help="Export a verified vLLM-compatible adapter copy under output/adapter-vllm.",
    )
    parser.add_argument(
        "--wandb-entity",
        "--entity",
        dest="wandb_entity",
        default=None,
        help="Optional W&B entity (used only when --wandb-project is set).",
    )
    parser.add_argument(
        "--wandb-project",
        "--project",
        dest="wandb_project",
        default=None,
        help="Optional W&B project; W&B logging is disabled when omitted.",
    )
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[0-9a-fA-F]{40}", args.revision):
        parser.error("--revision must be an immutable 40-character hexadecimal commit SHA")
    args.revision = args.revision.lower()
    if not 0 <= args.seed < 2**63:
        parser.error("--seed must be in 0..2**63-1")
    if not 1 <= args.steps <= 1000:
        parser.error("--steps must be between 1 and 1000 for this bounded experiment")
    if not 128 <= args.max_length <= 32768:
        parser.error("--max-length must be between 128 and 32768")
    if not 1 <= args.batch_size <= 32 or not 1 <= args.eval_limit <= 256:
        parser.error("--batch-size must be 1..32 and --eval-limit must be 1..256")
    if (
        not math.isfinite(args.lr)
        or not 0 < args.lr <= 0.01
        or not 1 <= args.max_new_tokens <= 8192
    ):
        parser.error("--lr must be (0,0.01] and --max-new-tokens must be 1..8192")
    if args.max_image_pixels < 4 * 28 * 28:
        parser.error("--max-image-pixels must be at least 3136")
    if not 1 <= args.lora_rank <= 128:
        parser.error("--lora-rank must be between 1 and 128")
    if args.lora_alpha is None:
        args.lora_alpha = args.lora_rank * 2
    if not 1 <= args.lora_alpha <= 512:
        parser.error("--lora-alpha must be between 1 and 512")
    try:
        args.reasoning_effort = normalize_reasoning_effort(args.reasoning_effort)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def write_json(path: Path, value: Any) -> None:
    """Atomically write finite canonical JSON to ``path``."""
    atomic_write_json(path, value)


def encode(
    row: dict[str, Any],
    processor: Any,
    vision: bool,
    max_length: int,
    *,
    is_inkling: bool = False,
    model_family: ModelFamilyAdapter | str | None = None,
    reasoning_effort: str | float | None = None,
    enable_thinking: bool | None = None,
    raw_completion: bool = False,
) -> dict[str, Any]:
    import torch

    family: ModelFamilyAdapter | None = None
    if model_family is not None:
        family = resolve_model_family(model_family)
        is_inkling = family.is_inkling
    elif is_inkling:
        family = resolve_model_family("inkling2_loop")

    history = row.get("resolved_history")
    if history is None:
        history = row.get("history") or []
    extra_image_paths: list[str] = []

    if history:
        if is_inkling:
            eff = resolve_inkling_effort(reasoning_effort, enable_thinking=enable_thinking)
            prompt_text, extra_image_paths = build_inkling_multiturn_hf_prompt(
                row["prompt"],
                history,
                reasoning_effort=eff,
                include_initial_image=vision,
            )
            if raw_completion:
                completion = row["target"]
                if not completion.endswith(INKLING_END_SAMPLING_TOKEN):
                    completion = completion + INKLING_END_SAMPLING_TOKEN
                full_text = prompt_text + completion
            else:
                full_text = (
                    prompt_text
                    + f"{INKLING_MODEL_MARKER}{INKLING_TEXT_MARKER}"
                    + row["target"]
                    + f"{INKLING_END_MESSAGE_TOKEN}{INKLING_END_SAMPLING_TOKEN}"
                )
        else:
            first_content: Any = row["prompt"]
            if vision:
                first_content = [{"type": "image"}, {"type": "text", "text": row["prompt"]}]
            prompt_messages: list[dict[str, Any]] = [{"role": "user", "content": first_content}]
            for turn in history:
                prompt_messages.append({"role": "assistant", "content": history_clean_text(turn)})
                fb_img = turn.get("feedback_image")
                if vision and fb_img:
                    extra_image_paths.append(str(fb_img))
                    user_content: Any = [
                        {"type": "image"},
                        {"type": "text", "text": str(turn["feedback_text"])},
                    ]
                else:
                    user_content = str(turn["feedback_text"])
                prompt_messages.append({"role": "user", "content": user_content})
            prompt_text, full_text = render_family_sft_pair(
                family,
                processor,
                prompt_messages,
                row["target"],
                reasoning_effort=reasoning_effort,
                enable_thinking=enable_thinking,
                raw_completion=raw_completion,
                preserve_thinking=False if (family and family.supports_preserve_thinking) else None,
            )
    else:
        content: Any = row["prompt"]
        if vision:
            content = [{"type": "image"}, {"type": "text", "text": row["prompt"]}]
        prompt_messages = [{"role": "user", "content": content}]
        prompt_text, full_text = render_family_sft_pair(
            family,
            processor,
            prompt_messages,
            row["target"],
            reasoning_effort=reasoning_effort,
            enable_thinking=enable_thinking,
            raw_completion=raw_completion,
        )

    images: list[Any] = []
    if vision:
        from PIL import Image

        for img_path in [row["image_path"], *extra_image_paths]:
            with Image.open(img_path) as source:
                images.append(source.convert("RGB"))

    def tokenize(text: str) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "text": [text],
            "return_tensors": "pt",
            "padding": False,
            "truncation": False,
        }
        if vision:
            kwargs["images"] = images
        else:
            # Chat templates already include all required special tokens.
            kwargs["add_special_tokens"] = False
        return dict(processor(**kwargs))

    prompt = tokenize(prompt_text)
    full = tokenize(full_text)
    length = full["input_ids"].shape[1]
    if length > max_length:
        raise ValueError(
            f"{row['id']}: {length} tokens exceeds --max-length={max_length}; "
            "increase the limit or explicitly prepare a shorter prompt; no truncation applied"
        )
    try:
        labels = assistant_token_labels(
            prompt["input_ids"][0].tolist(), full["input_ids"][0].tolist()
        )
    except ValueError as error:
        raise ValueError(f"{row['id']}: {error}") from error
    if vision and any(
        "pixel_values" not in batch or not batch["pixel_values"].numel() for batch in (prompt, full)
    ):
        raise ValueError(f"{row['id']}: vision processor omitted image tensors")
    for key in ("pixel_values", "image_grid_thw"):
        if key in prompt and (key not in full or not torch.equal(prompt[key], full[key])):
            raise ValueError(f"{row['id']}: prompt and full image processing disagree: {key}")
    full["labels"] = torch.tensor([labels], dtype=full["input_ids"].dtype)
    supervised = sum(token != -100 for token in labels[1:])
    return {
        "id": row["id"],
        "full": full,
        "prompt": prompt,
        "tokens": length,
        "prompt_tokens": prompt["input_ids"].shape[1],
        "supervised_tokens": supervised,
        "rendered_prompt_sha256": hashlib.sha256(prompt_text.encode()).hexdigest(),
        "template_added_system_turn": detect_template_system_turn(prompt_text),
        "prefilled_open_think": prompt_text.rstrip().endswith("<think>"),
        "target_sha256": hashlib.sha256(row["target"].encode()).hexdigest(),
    }


def model_supports_logits_to_keep(model: Any) -> bool:
    """Return True when the unwrapped model forward explicitly supports logits_to_keep."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    for candidate in (base, model):
        forward = getattr(candidate, "forward", None)
        if callable(forward):
            try:
                sig = inspect.signature(forward)
            except (TypeError, ValueError):
                continue
            if "logits_to_keep" in sig.parameters:
                return True
    return False


def _infer_prompt_tokens(labels: Any) -> int:
    row_labels = labels[0].tolist()
    prompt_tokens = 0
    for token in row_labels:
        if int(token) == -100:
            prompt_tokens += 1
        else:
            break
    if prompt_tokens == 0 or prompt_tokens >= len(row_labels):
        raise ValueError(
            "Cannot infer prompt boundary from labels without masked prefix and completion"
        )
    return prompt_tokens


def completion_only_ce_loss(model: Any, batch: dict[str, Any], prompt_tokens: int) -> Any:
    """Exact completion-only CE loss using logits_to_keep to skip prompt lm_head projection.

    For a sequence of length ``T`` where positions ``0..prompt_tokens-1`` have label
    ``-100``, only hidden states ``prompt_tokens-1..T-2`` contribute to causal next-token
    cross-entropy for targets ``prompt_tokens..T-1``. Passing ``logits_to_keep=T-prompt_tokens+1``
    avoids materializing ``[T, vocab_size]`` FP32 logits while producing mathematically
    identical loss to full-sequence masked cross-entropy.
    """
    import torch
    import torch.nn.functional as F

    if "input_ids" not in batch or "labels" not in batch:
        raise ValueError("completion_only_ce_loss requires 'input_ids' and 'labels' in batch")
    total_tokens = int(batch["input_ids"].shape[1])
    if not (1 <= prompt_tokens < total_tokens):
        raise ValueError(
            f"Invalid prompt_tokens={prompt_tokens} for sequence length {total_tokens}"
        )
    labels = batch["labels"]
    if hasattr(torch, "Tensor") and isinstance(labels, torch.Tensor):
        if bool((labels[:, :prompt_tokens] != -100).any()):
            raise ValueError(
                "completion_only_ce_loss requires all prompt positions to be masked to -100"
            )
    else:
        prefix_values = labels[0, :prompt_tokens].tolist()
        if any(int(val) != -100 for val in prefix_values):
            raise ValueError(
                "completion_only_ce_loss requires all prompt positions to be masked to -100"
            )

    keep = total_tokens - prompt_tokens + 1
    inputs = {key: value for key, value in batch.items() if key != "labels"}
    outputs = model(**inputs, use_cache=False, logits_to_keep=keep)
    logits = outputs.logits
    seq_len = int(logits.shape[1])
    if seq_len == keep:
        shift_logits = logits[:, :-1, :]
    elif seq_len == total_tokens:
        shift_logits = logits[:, prompt_tokens - 1 : total_tokens - 1, :]
    else:
        raise RuntimeError(
            f"Unexpected logits sequence length {seq_len}; expected keep={keep} or full={total_tokens}"
        )
    shift_labels = labels[:, prompt_tokens:]
    if hasattr(shift_labels, "to") and hasattr(shift_logits, "device"):
        shift_labels = shift_labels.to(shift_logits.device)
    if int(shift_logits.shape[1]) != int(shift_labels.shape[1]):
        raise RuntimeError("Completion logits and target labels are misaligned")
    vocab = int(shift_logits.shape[-1])
    return F.cross_entropy(
        shift_logits.reshape(-1, vocab).float(),
        shift_labels.reshape(-1),
        ignore_index=-100,
    )


def compute_sft_loss(
    model: Any,
    batch: dict[str, Any],
    *,
    prompt_tokens: int | None = None,
    completion_only_logits: bool = False,
) -> Any:
    if not completion_only_logits:
        return model(**batch, use_cache=False).loss
    boundary = prompt_tokens if prompt_tokens is not None else _infer_prompt_tokens(batch["labels"])
    return completion_only_ce_loss(model, batch, boundary)


def evaluate(
    model: Any, examples: list[dict[str, Any]], *, completion_only_logits: bool = False
) -> dict[str, Any]:
    import torch

    model.eval()
    total_nll = 0.0
    total_tokens = 0
    with torch.inference_mode():
        for example in examples:
            loss = compute_sft_loss(
                model,
                cuda_batch(example["full"]),
                prompt_tokens=example.get("prompt_tokens"),
                completion_only_logits=completion_only_logits,
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite held-out loss: {example['id']}")
            n = example["supervised_tokens"]
            total_nll += float(loss.item()) * n
            total_tokens += n
    loss = total_nll / total_tokens
    return {
        "loss": loss,
        "perplexity": math.exp(min(loss, 80)),
        "supervised_tokens": total_tokens,
        "examples": len(examples),
    }


def generate(
    model: Any,
    processor: Any,
    example: dict[str, Any],
    max_new_tokens: int,
    *,
    parse_inkling: bool = False,
    model_family: ModelFamilyAdapter | str | None = None,
    enable_thinking: bool | None = None,
) -> str:
    import torch

    model.eval()
    batch = cuda_batch(example["prompt"])
    with torch.inference_mode():
        tokens = model.generate(
            **batch, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True
        )
    generated_tokens = tokens[:, batch["input_ids"].shape[1] :]
    if model_family is not None:
        family = resolve_model_family(model_family)
        raw_text = processor.batch_decode(generated_tokens, skip_special_tokens=False)[0]
        if family.is_inkling:
            return extract_inkling_response(raw_text)["text"]
        if family.thinking_style == "xml_think":
            if "prefilled_open_think" in example:
                prefilled_open = bool(example["prefilled_open_think"])
            elif enable_thinking is not None:
                prefilled_open = bool(enable_thinking) and family.prefills_open_think_tag
            else:
                prefilled_open = family.prefills_open_think_tag
            return parse_xml_think_trace(raw_text, prefilled_open=prefilled_open).final_text
    if parse_inkling:
        raw_text = processor.batch_decode(generated_tokens, skip_special_tokens=False)[0]
        return extract_inkling_response(raw_text)["text"]
    return processor.batch_decode(generated_tokens, skip_special_tokens=True)[0]


def python_parses(text: str) -> bool:
    match = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    source = match.group(1) if match else text
    try:
        return bool(ast.parse(source).body)
    except (SyntaxError, ValueError):
        return False


def require_single_cuda_gpu(torch: Any) -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one visible, allocated CUDA GPU is required")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This trainer requires a CUDA GPU with bfloat16 support")


def _package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for name in ("torch", "transformers", "peft", "accelerate", "wandb"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            if name != "wandb":
                raise
    return versions


def experiment(args: argparse.Namespace) -> dict[str, Any]:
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

    require_single_cuda_gpu(torch)
    prepare_output_directory(args.output_dir)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    config = AutoConfig.from_pretrained(args.model, revision=args.revision, trust_remote_code=False)
    vision = hasattr(config, "vision_config")
    family = (
        resolve_model_family(args.model_family, config=config)
        if args.model_family != "auto"
        else detect_model_family(config)
    )
    inkling = family.is_inkling if family is not None else is_inkling_model(config)
    if args.attn_implementation == "auto" and family is not None and family.is_inkling:
        attn_implementation = family.default_attn_implementation
    else:
        attn_implementation = resolve_attn_implementation(args.attn_implementation, config)
    vision_budget = validate_inkling_vision_budget(
        config, vision=vision, max_length=args.max_length
    )
    rows, eval_rows, dataset_hash = load_rows(
        args.data_dir, vision, raw_completion=args.raw_completion
    )
    eval_rows = sorted(eval_rows, key=lambda row: row["id"])[: args.eval_limit]
    img_proc_kwargs: dict[str, Any] = {}
    if vision:
        processor_kwargs: dict[str, Any] = {
            "revision": args.revision,
            "trust_remote_code": False,
        }
        if not inkling:
            img_proc_kwargs = build_image_processor_kwargs(
                family,
                image_resolution=args.image_resolution,
                max_image_pixels=args.max_image_pixels,
            )
            processor_kwargs.update(img_proc_kwargs)
        processor = AutoProcessor.from_pretrained(args.model, **processor_kwargs)
    else:
        processor = AutoTokenizer.from_pretrained(
            args.model, revision=args.revision, trust_remote_code=False
        )
    train_data = [
        encode(
            row,
            processor,
            vision,
            args.max_length,
            is_inkling=inkling,
            model_family=family,
            reasoning_effort=args.reasoning_effort,
            enable_thinking=args.enable_thinking,
            raw_completion=args.raw_completion,
        )
        for row in rows
    ]
    eval_data = [
        encode(
            row,
            processor,
            vision,
            args.max_length,
            is_inkling=inkling,
            model_family=family,
            reasoning_effort=args.reasoning_effort,
            enable_thinking=args.enable_thinking,
            raw_completion=args.raw_completion,
        )
        for row in eval_rows
    ]
    all_data = train_data + eval_data
    text_config = getattr(config, "text_config", config)
    context_limit = getattr(text_config, "max_position_embeddings", args.max_length)
    if max(item["tokens"] for item in all_data) > context_limit:
        raise ValueError(f"Prepared input exceeds the model context limit {context_limit}")
    if eval_data[0]["prompt"]["input_ids"].shape[1] + args.max_new_tokens > context_limit:
        raise ValueError("Generation prompt plus --max-new-tokens exceeds the model context limit")

    # W&B gets metrics and generated outputs when opted-in; it never gets dataset/source files.
    os.environ["WANDB_DISABLE_CODE"] = "true"
    os.environ["WANDB_DISABLE_GIT"] = "true"
    run_config: dict[str, Any] = {
        key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
    }
    run_config.update(
        {
            "task": (
                "image-to-text-sft"
                if vision
                else ("text-sft" if args.data_dir else "synthetic-code-sft")
            ),
            "vision_model": vision,
            "model_type": getattr(config, "model_type", None),
            "model_family": family.name if family is not None else "generic",
            "inkling_model": inkling,
            "fp8_mode": args.fp8_mode,
            "enable_thinking": args.enable_thinking,
            "image_resolution": args.image_resolution,
            "image_processor_kwargs": img_proc_kwargs,
            "dataset_sha256": dataset_hash,
            "train_examples": len(train_data),
            "eval_examples": len(eval_data),
            "multiturn_train_examples": sum(bool(r.get("resolved_history")) for r in rows),
            "multiturn_eval_examples": sum(bool(r.get("resolved_history")) for r in eval_rows),
            "init_adapter": str(args.init_adapter) if args.init_adapter is not None else None,
            "resume_kind": (
                "adapter-warm-start; fresh optimizer/RNG/dataloader"
                if args.init_adapter is not None
                else "fresh-lora"
            ),
            "max_observed_tokens": max(item["tokens"] for item in all_data),
            "template_added_system_turn": any(
                item["template_added_system_turn"] for item in all_data
            ),
            "rendered_prompt_hashes": {
                item["id"]: item["rendered_prompt_sha256"] for item in all_data
            },
            "lora_rank": args.lora_rank,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": 0.0,
            "dtype": "bfloat16",
            "base_dtype": "bfloat16",
            "attention": attn_implementation,
            "attn_implementation": attn_implementation,
            "attn_implementation_requested": args.attn_implementation,
            "assistant_only_loss": True,
            "raw_completion": args.raw_completion,
            "reasoning_effort": args.reasoning_effort,
            **vision_budget,
            "gpu": torch.cuda.get_device_name(0),
            "gpu_count_visible": torch.cuda.device_count(),
            "gpu_compute_capability": list(torch.cuda.get_device_capability(0)),
            "torch_cuda": torch.version.cuda,
            "model_revision": getattr(config, "_commit_hash", None),
            "versions": _package_versions(),
        }
    )
    write_json(args.output_dir / "config.json", run_config)
    # Local-only prompt references are separate from generation inputs and W&B artifacts.
    write_json(
        args.output_dir / "eval-inputs.local.json",
        [
            {"id": row["id"], "prompt": row["prompt"], "image": row.get("image")}
            for row in eval_rows
        ],
    )
    write_json(
        args.output_dir / "eval-targets.local.json",
        [{"id": row["id"], "target": row["target"]} for row in eval_rows],
    )
    wb = OptionalWandbLogger.create(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=args.run_name,
        config=run_config,
        dir=args.output_dir,
        save_code=False,
    )
    run_info = wb.run_info or {}
    run_id = run_info.get("id")
    wandb_url = run_info.get("url")
    if wb.enabled:
        print(json.dumps({"event": "wandb_online", "run_id": run_id, "url": wandb_url}), flush=True)
    write_json(
        args.output_dir / "run.json",
        {
            "run_id": run_id,
            "url": wandb_url,
            "wandb_enabled": wb.enabled,
            **({"disabled_reason": wb.disabled_reason} if wb.disabled_reason else {}),
        },
    )
    try:
        loader = AutoModelForImageTextToText if vision else AutoModelForCausalLM
        tf_major = int(str(getattr(transformers, "__version__", "4")).split(".", 1)[0])
        dtype_kwarg = (
            {"dtype": torch.bfloat16} if tf_major >= 5 else {"torch_dtype": torch.bfloat16}
        )
        quant_config, resolved_fp8_mode = build_fp8_quantization_config(args.fp8_mode, config)
        model_load_kwargs: dict[str, Any] = {
            "device_map": {"": "cuda:0"},
            "attn_implementation": attn_implementation,
            "revision": args.revision,
            "trust_remote_code": False,
            **dtype_kwarg,
        }
        if quant_config is not None:
            model_load_kwargs["quantization_config"] = quant_config
        base = loader.from_pretrained(args.model, **model_load_kwargs)
        base.config.use_cache = False
        # Explicit names make it impossible to accidentally LoRA-tune the vision tower.
        lora_preset = (
            family.default_lora_preset
            if args.lora_targets == "auto" and family is not None
            else args.lora_targets
        )
        target_modules, resolved_target_preset = select_lora_target_modules(
            base, preset=lora_preset, config=config
        )
        if args.init_adapter is not None:
            init_dir = args.init_adapter.resolve(strict=True)
            for req_file in ("adapter_config.json", "adapter_model.safetensors"):
                if not (init_dir / req_file).is_file():
                    raise FileNotFoundError(
                        f"--init-adapter missing required file {req_file!r}: {init_dir}"
                    )
            model = PeftModel.from_pretrained(base, init_dir, is_trainable=True)
        else:
            model = get_peft_model(
                base,
                LoraConfig(
                    r=args.lora_rank,
                    lora_alpha=args.lora_alpha,
                    lora_dropout=0.0,
                    target_modules=target_modules,
                    bias="none",
                    task_type="CAUSAL_LM",
                ),
            )
        if not args.no_gradient_checkpointing:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            model.enable_input_require_grads()
        supports_logits_to_keep = model_supports_logits_to_keep(model)
        if args.completion_only_logits == "on":
            if not supports_logits_to_keep:
                raise ValueError(
                    "--completion-only-logits=on requested, but model.forward does not accept "
                    "logits_to_keep"
                )
            use_completion_only_logits = True
        elif args.completion_only_logits == "auto":
            use_completion_only_logits = supports_logits_to_keep
        else:
            use_completion_only_logits = False

        trainable = {
            name: parameter
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
        if not trainable or any(
            "lora_" not in name or "visual" in name.lower() or "vision" in name.lower()
            for name in trainable
        ):
            raise RuntimeError(
                "Trainable-parameter invariant failed: only language LoRA is permitted"
            )
        initial = {
            name: parameter.detach().float().cpu().clone() for name, parameter in trainable.items()
        }
        trainable_config = {
            "trainable_parameters": sum(p.numel() for p in trainable.values()),
            "total_parameters": sum(p.numel() for p in model.parameters()),
            "lora_target_preset": resolved_target_preset,
            "lora_target_modules": target_modules,
            "completion_only_logits_active": use_completion_only_logits,
            "resolved_fp8_mode": resolved_fp8_mode,
            "adapter_dtypes": sorted({str(p.dtype) for p in trainable.values()}),
        }
        if wb.enabled and hasattr(wb.run, "config"):
            wb.run.config.update(trainable_config)
        run_config.update(trainable_config)
        write_json(args.output_dir / "config.json", run_config)
        before = evaluate(model, eval_data, completion_only_logits=use_completion_only_logits)
        sample_before = generate(
            model,
            processor,
            eval_data[0],
            args.max_new_tokens,
            parse_inkling=inkling,
            model_family=family,
            enable_thinking=args.enable_thinking,
        )
        wb.log({f"eval_before/{key}": value for key, value in before.items()}, step=0)
        print(json.dumps({"event": "eval_before", **before}), flush=True)

        optimizer = torch.optim.AdamW(trainable.values(), lr=args.lr, weight_decay=0.0)
        order = list(range(len(train_data)))
        rng = random.Random(args.seed)
        rng.shuffle(order)
        cursor = 0
        history: list[dict[str, Any]] = []
        input_tokens = supervised_tokens = 0
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        model.train()
        for step in range(1, args.steps + 1):
            batch = []
            for _ in range(args.batch_size):
                if cursor == len(order):
                    cursor = 0
                    rng.shuffle(order)
                batch.append(train_data[order[cursor]])
                cursor += 1
            weights = supervision_weights(batch)
            optimizer.zero_grad(set_to_none=True)
            weighted_loss = 0.0
            for example, weight in zip(batch, weights, strict=True):
                loss = compute_sft_loss(
                    model,
                    cuda_batch(example["full"]),
                    prompt_tokens=example["prompt_tokens"],
                    completion_only_logits=use_completion_only_logits,
                )
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite training loss at step {step}")
                (loss * weight).backward()
                weighted_loss += float(loss.detach().item()) * weight
                input_tokens += example["tokens"]
                supervised_tokens += example["supervised_tokens"]
            gradients = [p.grad for p in trainable.values() if p.grad is not None]
            if not gradients or any(not torch.isfinite(grad).all() for grad in gradients):
                raise RuntimeError(f"Missing or nonfinite adapter gradients at step {step}")
            grad_norm = torch.nn.utils.clip_grad_norm_(
                list(trainable.values()), 1.0, error_if_nonfinite=True
            )
            if float(grad_norm) == 0:
                raise RuntimeError(f"Zero adapter gradient at step {step}")
            optimizer.step()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            item = {
                "step": step,
                "train/loss": weighted_loss,
                "train/grad_norm": float(grad_norm),
                "train/input_tokens_per_second": input_tokens / elapsed,
                "train/supervised_tokens_per_second": supervised_tokens / elapsed,
                "train/peak_memory_gib": torch.cuda.max_memory_allocated() / 2**30,
            }
            history.append(item)
            wb.log({key: value for key, value in item.items() if key != "step"}, step=step)
            print(json.dumps({"event": "train", **item}), flush=True)
        train_seconds = time.perf_counter() - start
        delta_sq = 0.0
        changed = 0
        for name, parameter in trainable.items():
            if not torch.isfinite(parameter).all():
                raise RuntimeError(f"Nonfinite trained parameter: {name}")
            difference = parameter.detach().float().cpu() - initial[name]
            delta_sq += float(difference.double().square().sum())
            changed += int(torch.count_nonzero(difference))
        if changed == 0 or delta_sq == 0:
            raise RuntimeError("Optimizer completed without changing any LoRA weights")
        after = evaluate(model, eval_data, completion_only_logits=use_completion_only_logits)
        sample_after = generate(
            model,
            processor,
            eval_data[0],
            args.max_new_tokens,
            parse_inkling=inkling,
            model_family=family,
            enable_thinking=args.enable_thinking,
        )
        adapter_dir = args.output_dir / "adapter"
        model.save_pretrained(adapter_dir, safe_serialization=True)
        processor.save_pretrained(adapter_dir)
        vllm_export_metrics: dict[str, Any] = {}
        if args.export_vllm_adapter:
            vllm_dir = args.output_dir / "adapter-vllm"
            if family is not None:
                export_family = family
            elif inkling:
                export_family = resolve_model_family("inkling2_loop")
            else:
                raise ValueError(
                    "Cannot determine model family for --export-vllm-adapter from "
                    f"model_type={getattr(config, 'model_type', None)!r}; pass --model-family explicitly"
                )
            vllm_export = export_vllm_adapter(adapter_dir, vllm_dir, export_family)
            verify_vllm_adapter_export(vllm_dir, export_family, expected_hf_dir=adapter_dir)
            vllm_export_metrics = {
                "vllm_adapter_format": vllm_export.get("format"),
                "vllm_adapter_manifest_sha256": vllm_export["manifest_sha256"],
                "vllm_adapter_payload_sha256": vllm_export["payload_sha256"],
                "vllm_adapter_tensor_count": vllm_export["tensor_count"],
            }
        probe = {key: value for key, value in eval_data[0]["full"].items() if key != "labels"}
        probe_kwargs: dict[str, Any] = {"use_cache": False}
        if use_completion_only_logits:
            probe_kwargs["logits_to_keep"] = 1
        model.eval()
        with torch.inference_mode():
            reference_logits = (
                model(**cuda_batch(probe), **probe_kwargs).logits[:, -1, :].float().cpu()
            )
        # Remove adapters entirely, then load serialized weights onto the frozen base.
        del optimizer, initial, trainable
        base = model.unload()
        del model
        gc.collect()
        torch.cuda.empty_cache()
        model = PeftModel.from_pretrained(base, adapter_dir, is_trainable=False)
        model.eval()
        with torch.inference_mode():
            reloaded_logits = (
                model(**cuda_batch(probe), **probe_kwargs).logits[:, -1, :].float().cpu()
            )
        reload_max_abs = float((reference_logits - reloaded_logits).abs().max())
        reload_match = bool(torch.allclose(reference_logits, reloaded_logits, rtol=1e-5, atol=1e-5))
        if not reload_match:
            raise RuntimeError(f"Saved/reloaded adapter logits mismatch: max_abs={reload_max_abs}")
        samples = {
            "id": eval_data[0]["id"],
            "reference_sha256": eval_data[0]["target_sha256"],
            "before": sample_before,
            "after": sample_after,
            "before_python_parses": python_parses(sample_before),
            "after_python_parses": python_parses(sample_after),
            "note": "Generated output is not executed; syntax is not a functional verification score.",
        }
        metrics: dict[str, Any] = {
            "status": "passed",
            "run_id": run_id,
            "wandb_url": wandb_url,
            "wandb_enabled": wb.enabled,
            "model": args.model,
            "model_family": family.name if family is not None else "generic",
            "resolved_fp8_mode": resolved_fp8_mode,
            "attn_implementation": attn_implementation,
            "lora_target_preset": resolved_target_preset,
            "init_adapter": str(args.init_adapter) if args.init_adapter is not None else None,
            "resume_kind": (
                "adapter-warm-start; fresh optimizer/RNG/dataloader"
                if args.init_adapter is not None
                else "fresh-lora"
            ),
            "completion_only_logits_active": use_completion_only_logits,
            "dataset_sha256": dataset_hash,
            "eval_before": before,
            "eval_after": after,
            "eval_loss_delta": after["loss"] - before["loss"],
            "lora_delta_l2": math.sqrt(delta_sq),
            "lora_changed_elements": changed,
            "adapter_reload_logits_match": reload_match,
            "adapter_reload_logits_max_absolute_error": reload_max_abs,
            "adapter_reload_atol": 1e-5,
            "adapter_reload_rtol": 1e-5,
            "steps": args.steps,
            "train_seconds": train_seconds,
            "train_input_tokens": input_tokens,
            "train_supervised_tokens": supervised_tokens,
            "train_input_tokens_per_second": input_tokens / train_seconds,
            "train_supervised_tokens_per_second": supervised_tokens / train_seconds,
            "train_peak_memory_gib": max(row["train/peak_memory_gib"] for row in history),
            **vllm_export_metrics,
            "history": history,
            "interpretation": "Infrastructure and adapter-update smoke test; no capability claim.",
        }
        # Write diagnostics before syncing so a network failure never destroys local evidence.
        write_json(args.output_dir / "samples.json", samples)
        write_json(
            args.output_dir / "metrics-summary.json",
            {key: value for key, value in metrics.items() if key != "history"},
        )
        if wb.enabled:
            import wandb

            write_json(
                args.output_dir / "metrics.json", {**metrics, "status": "pending_wandb_sync"}
            )
            wb.run.log(
                {
                    **{f"eval_after/{key}": value for key, value in after.items()},
                    "validation/adapter_reload_match": int(reload_match),
                    "validation/adapter_reload_max_abs": reload_max_abs,
                    "validation/lora_delta_l2": math.sqrt(delta_sq),
                    "samples/generated": wandb.Table(
                        columns=[
                            "id",
                            "before",
                            "after",
                            "before_python_parses",
                            "after_python_parses",
                        ],
                        data=[
                            [
                                samples[key]
                                for key in (
                                    "id",
                                    "before",
                                    "after",
                                    "before_python_parses",
                                    "after_python_parses",
                                )
                            ]
                        ],
                    ),
                },
                step=args.steps + 1,
            )
            for key, value in metrics.items():
                if key not in {"history", "eval_before", "eval_after", "status"}:
                    wb.run.summary[key] = value
            wb.run.summary["status"] = "passed"
            artifact = wandb.Artifact(f"smoke-evidence-{run_id}", type="evaluation")
            artifact.add_file(str(args.output_dir / "samples.json"))
            artifact.add_file(str(args.output_dir / "metrics-summary.json"))
            wb.run.log_artifact(artifact).wait()
            checkpoint = wandb.Artifact(
                f"native-lora-{run_id}",
                type="model",
                metadata={
                    "base_model": args.model,
                    "revision": args.revision,
                    "dataset_sha256": dataset_hash,
                    "steps": args.steps,
                    "resume_kind": "adapter-only; no optimizer/RNG/dataloader state",
                },
            )
            checkpoint.add_dir(str(adapter_dir))
            saved_checkpoint = wb.run.log_artifact(checkpoint, aliases=["final"]).wait()
            wb.run.summary["adapter_artifact"] = saved_checkpoint.qualified_name
            wb.finish()
        write_json(args.output_dir / "metrics.json", metrics)
        print(
            json.dumps(
                {
                    "event": "passed",
                    "wandb_url": metrics["wandb_url"],
                    "eval_loss_delta": metrics["eval_loss_delta"],
                    "adapter_reload_logits_match": reload_match,
                }
            ),
            flush=True,
        )
        return metrics
    except BaseException as error:
        write_json(
            args.output_dir / "failure.json",
            {
                "status": "failed",
                "error_type": type(error).__name__,
                "error": str(error),
                "run_id": run_id,
                "wandb_url": wandb_url,
            },
        )
        try:
            if wb.enabled:
                wb.run.summary["status"] = "failed"
                wb.run.summary["error_type"] = type(error).__name__
                wb.finish()
        except Exception:
            pass
        raise


def main(argv: list[str] | None = None) -> None:
    """Console/module entrypoint; heavy dependencies load only after argument checks."""
    experiment(arguments(argv))


if __name__ == "__main__":
    main()
