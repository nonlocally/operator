#!/usr/bin/env python3
"""Single-GPU synchronous group-relative policy optimization over generated tokens.

The actor samples its own completions, an external ``nlop.rewards.RewardBackend``
measures them (HTTP, atomic spool, or in-process), and the same actor receives
one clipped policy-gradient update per non-flat group. No target programs,
supervised loss, reference model, or KL penalty are used.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import math
import random
import re
import signal
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from nlop.data import build_mm_token_type_ids, extract_row_image_paths, prepare_output_directory
from nlop.data import load_rows as _nlop_load_rows
from nlop.inkling import (
    ATTN_IMPLEMENTATIONS,
    LORA_TARGET_PRESETS,
    detect_template_system_turn,
    extract_inkling_response,
    is_inkling_model,
    is_thinking_enabled,
    normalize_reasoning_effort,
    remap_hf_lora_to_vllm,
    render_chat_prompt,
    resolve_attn_implementation,
    select_lora_target_modules,
    validate_inkling_vision_budget,
    verify_vllm_adapter_remap,
)
from nlop.model_families import (
    detect_model_family,
    export_vllm_adapter,
    normalize_qwen4_reasoning_effort,
    render_family_chat_prompt,
    resolve_trust_remote_code,
    verify_vllm_adapter_export,
)
from nlop.rewards import (
    RewardBatchResult,
    RewardCandidate,
    build_reward_backend,
    is_sha256_hex,
)
from nlop.rl_lora.r3 import CheckpointSafeR3, assert_zero_lora_dropout
from nlop.sft_lora.train import cuda_batch, require_single_cuda_gpu, write_json
from nlop.telemetry import OptionalWandbLogger

_RL_OWNED_OUTPUT_NAMES: tuple[str, ...] = (
    "config.json",
    "run.json",
    "metrics.json",
    "failure.json",
    "rollouts",
    "checkpoints",
    "adapter",
    "adapter-vllm",
    "wandb",
    "resume-evidence.json",
    "checkpoint-latest.json",
    "validation-probe.json",
)


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--steps", type=int, default=2, help="Total completed groups, across resumes."
    )
    parser.add_argument("--stop-after", type=int, help="Stop after this many additional groups.")
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--init-adapter",
        type=Path,
        default=None,
        help="Warm-start LoRA adapter weights with fresh optimizer/step state (not full resume).",
    )
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-image-pixels", type=int, default=256 * 28 * 28)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--clip-epsilon", type=float, default=0.2)
    parser.add_argument("--reward-timeout", type=float, default=600)
    parser.add_argument(
        "--reward-backend",
        choices=("http", "spool", "in_process"),
        default="http",
        help="Reward evaluation transport backend ('http', 'spool', or 'in_process').",
    )
    parser.add_argument(
        "--reward-url",
        default="http://127.0.0.1:8787",
        help="RewardServer base URL when --reward-backend=http.",
    )
    parser.add_argument(
        "--reward-auth-token-env",
        default=None,
        help="Environment variable containing Bearer token for RewardServer HTTP requests.",
    )
    parser.add_argument(
        "--reward-allow-non-loopback",
        action="store_true",
        help="Allow non-loopback --reward-url hosts (requires Bearer auth on RewardServer).",
    )
    parser.add_argument(
        "--spool-dir",
        type=Path,
        default=None,
        help="Directory for spool reward requests/responses (defaults to --output-dir for spool).",
    )
    parser.add_argument(
        "--expected-evaluator-identity",
        default=None,
        help="Optional 64-hex SHA-256 evaluator_identity pin enforced on every reward batch.",
    )
    parser.add_argument("--parity-max-error", type=float, default=0.1)
    parser.add_argument("--parity-mean-error", type=float, default=0.01)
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
        "--reasoning-effort",
        default=None,
        help=(
            "Optional chat-template reasoning_effort "
            "(none|minimal|low|medium|high|xhigh|max or [0.0, 0.99])."
        ),
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help=(
            "Enable non-reentrant gradient checkpointing during RL backward "
            "(requires lora_dropout=0)."
        ),
    )
    parser.add_argument(
        "--r3",
        choices=("auto", "on", "off"),
        default="auto",
        help="Checkpoint-safe Rollout Routing Replay for MoE top-k routers.",
    )
    parser.add_argument(
        "--export-vllm-adapter",
        action="store_true",
        help="Export a verified vLLM-compatible adapter copy under output/adapter-vllm.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Allow loading model/tokenizer remote code (defaults to True for qwen4_moe, False otherwise).",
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
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[0-9a-fA-F]{40}", args.revision):
        parser.error("--revision must be an immutable 40-character hexadecimal commit SHA")
    args.revision = args.revision.lower()
    if args.resume is not None and args.init_adapter is not None:
        parser.error(
            "--resume (full-state resume) and --init-adapter (adapter warmstart) "
            "are mutually exclusive"
        )
    if args.expected_evaluator_identity is not None and not is_sha256_hex(
        args.expected_evaluator_identity
    ):
        parser.error(
            "--expected-evaluator-identity must be a 64-character lowercase SHA-256 hex digest"
        )
    if args.reward_backend == "spool" and args.spool_dir is None:
        args.spool_dir = args.output_dir
    for name, low, high in (
        ("steps", 1, 1000),
        ("group_size", 2, 16),
        ("max_length", 128, 131072),
        ("max_new_tokens", 1, 8192),
        ("seed", 0, 2**63 - 1),
        ("lora_rank", 1, 128),
    ):
        if not low <= getattr(args, name) <= high:
            parser.error(f"--{name.replace('_', '-')} must be in {low}..{high}")
    if args.lora_alpha is None:
        args.lora_alpha = args.lora_rank * 2
    if not 1 <= args.lora_alpha <= 512:
        parser.error("--lora-alpha must be in 1..512")
    try:
        if (
            isinstance(args.reasoning_effort, str)
            and args.reasoning_effort.strip().lower() == "off"
        ):
            args.reasoning_effort = normalize_qwen4_reasoning_effort(args.reasoning_effort)
        else:
            args.reasoning_effort = normalize_reasoning_effort(args.reasoning_effort)
    except ValueError as exc:
        parser.error(str(exc))
    if args.stop_after is not None and not 1 <= args.stop_after <= 1000:
        parser.error("--stop-after must be in 1..1000")
    for name, high in (
        ("lr", 0.01),
        ("clip_epsilon", 0.99),
        ("reward_timeout", 3600),
        ("parity_max_error", 1),
        ("parity_mean_error", 1),
    ):
        value = getattr(args, name)
        if not math.isfinite(value) or not 0 < value <= high:
            parser.error(f"--{name.replace('_', '-')} must be finite and in (0,{high}]")
    if args.max_image_pixels < 4 * 28 * 28 or args.max_new_tokens >= args.max_length:
        parser.error("image budget must be >=3136; max-new-tokens must be below max-length")
    return args


def load_rows(data_dir: Path, vision: bool) -> tuple[list[dict], list[dict], str]:
    """Read prompt-only data; validation never contributes training groups."""
    training, validation, digest = _nlop_load_rows(
        data_dir, vision, prompt_only=True, require_eval=False
    )
    return training, sorted(validation, key=lambda row: row["id"]), digest


def encode_prompt(
    row: dict,
    processor: Any,
    vision: bool,
    token_budget: int,
    *,
    is_inkling: bool = False,
    reasoning_effort: str | float | None = None,
    model_family: Any | None = None,
) -> dict:
    content: Any = row["prompt"]
    images: list[Any] = []
    if vision:
        from PIL import Image

        img_paths = extract_row_image_paths(row)
        if img_paths:
            content = [{"type": "image"} for _ in img_paths] + [{"type": "text", "text": content}]
            for p in img_paths:
                with Image.open(p) as source:
                    images.append(source.convert("RGB"))
    if model_family is not None:
        rendered = render_family_chat_prompt(
            model_family,
            processor,
            [{"role": "user", "content": content}],
            reasoning_effort=reasoning_effort,
        )
    else:
        rendered = render_chat_prompt(
            processor,
            [{"role": "user", "content": content}],
            is_inkling=is_inkling,
            reasoning_effort=reasoning_effort,
        )
    kwargs: dict[str, Any] = {
        "text": [rendered],
        "return_tensors": "pt",
        "padding": False,
        "truncation": False,
    }
    if vision and images:
        kwargs["images"] = images
    else:
        kwargs["add_special_tokens"] = False
    batch = dict(processor(**kwargs))
    length = batch["input_ids"].shape[1]
    if not 0 < length <= token_budget:
        raise ValueError(
            f"{row['id']}: prompt length {length} exceeds untruncated budget {token_budget}"
        )
    if vision and images and ("pixel_values" not in batch or batch["pixel_values"].numel() == 0):
        raise ValueError("Vision processor omitted image tensors")
    if "labels" in batch or "position_ids" in batch:
        raise ValueError("Processor must return prompt inputs without labels or fixed position_ids")
    return {
        "id": row["id"],
        "batch": batch,
        "tokens": length,
        "rendered_prompt_sha256": hashlib.sha256(rendered.encode()).hexdigest(),
        "template_added_system_turn": detect_template_system_turn(rendered),
    }


def completion_accounting(tokens: list[int], eos_ids: list[int], max_new_tokens: int) -> dict:
    if not tokens or len(tokens) > max_new_tokens:
        raise ValueError("Sampler returned an empty or over-budget completion")
    stop = next((index for index, token in enumerate(tokens) if token in eos_ids), None)
    if stop is not None and stop != len(tokens) - 1:
        raise ValueError("Single-sequence sampler emitted tokens after EOS")
    if stop is None and len(tokens) != max_new_tokens:
        raise ValueError("Sampler stopped early without a recorded EOS")
    return {
        "token_ids": tokens,
        "token_count": len(tokens),
        "eos_observed": stop is not None,
        "truncated": stop is None,
        "completion_mask": [1] * len(tokens),
    }


def parity_diagnostics(
    sampled: list[float], replayed: list[float], max_error: float, mean_error: float
) -> dict:
    if not sampled or len(sampled) != len(replayed):
        raise ValueError("Sampler/replay token counts differ or are empty")
    if any(not math.isfinite(value) for value in sampled + replayed):
        raise ValueError("Sampler/replay contains nonfinite log probabilities")
    errors = [abs(left - right) for left, right in zip(sampled, replayed, strict=True)]
    maximum, mean = max(errors), sum(errors) / len(errors)
    return {
        "max_abs_error": maximum,
        "mean_abs_error": mean,
        "max_tolerance": max_error,
        "mean_tolerance": mean_error,
        "passed": maximum <= max_error and mean <= mean_error,
    }


def bind_evaluator_identity(
    identity: dict, response: RewardBatchResult | Mapping[str, Any]
) -> None:
    if isinstance(response, RewardBatchResult):
        actual: Any = response.evaluator_identity
    elif isinstance(response, Mapping):
        provenance = response.get("provenance")
        if isinstance(provenance, Mapping) and "evaluator_identity" in provenance:
            actual = provenance.get("evaluator_identity")
        else:
            actual = response.get("evaluator_identity")
    else:
        raise ValueError("Reward response lacks a valid evaluator_identity")

    if isinstance(actual, str):
        if not is_sha256_hex(actual):
            raise ValueError(
                "Reward response evaluator_identity string must be a 64-hex SHA-256 digest"
            )
    elif isinstance(actual, Mapping):
        if not actual:
            raise ValueError("Reward response lacks a stable evaluator_identity mapping")
        # Also reject NaN and non-JSON identity values before persisting them.
        json.dumps(dict(actual), sort_keys=True, allow_nan=False)
        actual = dict(actual)
    else:
        raise ValueError("Reward response lacks a stable evaluator_identity")

    if identity.get("evaluator_identity") is not None and identity["evaluator_identity"] != actual:
        raise ValueError("Evaluator identity changed; refusing a policy update")
    identity["evaluator_identity"] = copy.deepcopy(actual) if isinstance(actual, dict) else actual


def response_rewards(
    response: RewardBatchResult | Mapping[str, Any], candidate_ids: list[str]
) -> list[float]:
    if isinstance(response, RewardBatchResult):
        if [item.candidate_id for item in response.results] != candidate_ids:
            raise ValueError("Reward response candidate IDs differ from the sampled group")
        rewards = [item.reward for item in response.results]
    elif isinstance(response, Mapping):
        items = response["results"] if "results" in response else response.get("candidates")
        if (
            not isinstance(items, list)
            or any(not isinstance(item, Mapping) for item in items)
            or [item.get("candidate_id") for item in items] != candidate_ids
        ):
            raise ValueError("Reward response candidate IDs differ from the sampled group")
        rewards = [item.get("reward") for item in items]
    else:
        raise ValueError("Reward response must be a RewardBatchResult or mapping")

    if any(
        isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value)
        for value in rewards
    ):
        raise ValueError("Every generated candidate requires a finite numeric reward")
    return [float(value) for value in rewards]


def next_task(state: dict, count: int, seed: int) -> int:
    if state["cursor"] == len(state["order"]):
        state["epoch"] += 1
        state["order"] = list(range(count))
        random.Random(seed + state["epoch"]).shuffle(state["order"])
        state["cursor"] = 0
    index = state["order"][state["cursor"]]
    state["cursor"] += 1
    return index


def validate_state(state: dict, count: int, total_steps: int) -> None:
    if not 0 <= state["step"] <= total_steps:
        raise ValueError("Resume checkpoint exceeds requested total --steps")
    if (
        state["policy_version"] != state["optimizer_steps"]
        or not 0 <= state["optimizer_steps"] <= state["step"]
    ):
        raise ValueError("Checkpoint policy version/optimizer step counters disagree")
    if sorted(state["order"]) != list(range(count)) or not 0 <= state["cursor"] <= count:
        raise ValueError("Checkpoint data cursor does not match this dataset")


def prepare_output(output_dir: Path) -> None:
    prepare_output_directory(output_dir, owned_names=_RL_OWNED_OUTPUT_NAMES)
    (output_dir / "rollouts").mkdir()
    (output_dir / "checkpoints").mkdir()


def discard_group(
    previous_state: dict, previous_identity: dict, record: dict, path: Path
) -> tuple[dict, dict]:
    """Roll back both the cursor and any first-response evaluator binding."""
    record["status"] = "discarded_on_signal"
    write_json(path, record)
    return previous_state, previous_identity


def prepared_input_hash(prompts: list[dict]) -> str:
    """Bind restart to actual model inputs, including processed image tensors."""
    import torch

    digest = hashlib.sha256()
    for prompt in prompts:
        digest.update(
            json.dumps(
                {"id": prompt["id"], "rendered_prompt_sha256": prompt["rendered_prompt_sha256"]},
                sort_keys=True,
            ).encode()
        )
        for name, tensor in sorted(prompt["batch"].items()):
            metadata = {"name": name, "shape": list(tensor.shape), "dtype": str(tensor.dtype)}
            digest.update(json.dumps(metadata, sort_keys=True).encode())
            digest.update(
                tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
            )
    return digest.hexdigest()


def neutral_generation_config(model: Any, config_type: Any, max_new_tokens: int) -> Any:
    """Neutralize both the call config and Transformers' base-config fallback."""
    original = model.generation_config
    eos = original.eos_token_id
    config = config_type(
        bos_token_id=original.bos_token_id,
        eos_token_id=eos,
        pad_token_id=(
            original.pad_token_id
            if original.pad_token_id is not None
            else (eos[0] if isinstance(eos, list) else eos)
        ),
        do_sample=True,
        temperature=1.0,
        top_k=0,
        top_p=1.0,
        repetition_penalty=1.0,
        max_new_tokens=max_new_tokens,
        num_beams=1,
        num_return_sequences=1,
        use_cache=True,
        return_dict_in_generate=True,
        output_scores=True,
    )
    # Transformers 5.x fills None values from the model's generation_config.
    # Its removed use_model_defaults keyword cannot disable that fallback.
    model.get_base_model().generation_config = config
    model.generation_config = config
    return config


def precision_dtype(precision: str) -> Any:
    import torch

    return {"bf16": torch.bfloat16, "fp32": torch.float32}[precision]


def sample(
    model: Any,
    processor: Any,
    prompt: dict,
    generation_config: Any,
    candidate_id: str,
    policy_version: int,
    *,
    parse_inkling: bool = False,
) -> dict:
    import torch

    model.eval()
    with torch.inference_mode():
        generated = model.generate(
            **cuda_batch(prompt["batch"]),
            generation_config=generation_config,
        )
        if generated.sequences.shape[0] != 1:
            raise RuntimeError("Expected exactly one sampled sequence")
        if not torch.equal(
            generated.sequences[0, : prompt["tokens"]].cpu(), prompt["batch"]["input_ids"][0]
        ):
            raise RuntimeError("Sampler changed the input token prefix")
        tokens = generated.sequences[0, prompt["tokens"] :].tolist()
        eos = generation_config.eos_token_id
        eos_ids = [eos] if isinstance(eos, int) else list(eos or [])
        accounting = completion_accounting(tokens, eos_ids, generation_config.max_new_tokens)
        if len(generated.scores) != len(tokens):
            raise RuntimeError("Sampler scores do not align with exact generated token IDs")
        logprobs = [
            float(score[0].float().log_softmax(-1)[token].item())
            for score, token in zip(generated.scores, tokens, strict=True)
        ]
    extra: dict[str, Any] = {}
    if parse_inkling:
        raw_completion = processor.batch_decode([tokens], skip_special_tokens=False)[0]
        parsed = extract_inkling_response(raw_completion)
        completion = parsed["text"]
        extra = {
            "raw_completion": raw_completion,
            "thinking": parsed["thinking"],
            "truncated_in_thinking": parsed["truncated_in_thinking"],
        }
    else:
        completion = processor.batch_decode([tokens], skip_special_tokens=True)[0]
    return {
        "candidate_id": candidate_id,
        "policy_version": policy_version,
        **accounting,
        "old_logprobs": logprobs,
        "completion": completion,
        **extra,
    }


def completion_logprobs(
    model: Any,
    prompt: dict,
    tokens: list[int],
    *,
    image_token_id: int | None = None,
    video_token_id: int | None = None,
) -> Any:
    import torch

    batch = dict(prompt["batch"])
    batch.pop("position_ids", None)
    ids = batch["input_ids"]
    completion = torch.tensor([tokens], dtype=ids.dtype)
    batch["input_ids"] = torch.cat((ids, completion), dim=1)
    batch["attention_mask"] = torch.cat(
        (batch["attention_mask"], torch.ones_like(completion)), dim=1
    )
    if "token_type_ids" in batch:
        batch["token_type_ids"] = torch.cat(
            (batch["token_type_ids"], torch.zeros_like(completion)), dim=1
        )
    if "mm_token_type_ids" in batch:
        if image_token_id is not None or video_token_id is not None:
            comp_mm = build_mm_token_type_ids(
                completion, image_token_id=image_token_id, video_token_id=video_token_id
            ).to(dtype=batch["mm_token_type_ids"].dtype, device=batch["mm_token_type_ids"].device)
        else:
            comp_mm = torch.zeros_like(completion, dtype=batch["mm_token_type_ids"].dtype)
        batch["mm_token_type_ids"] = torch.cat((batch["mm_token_type_ids"], comp_mm), dim=1)
    elif "image_grid_thw" in batch or "video_grid_thw" in batch:
        cfg = getattr(model, "config", None)
        eff_img_id = (
            image_token_id if image_token_id is not None else getattr(cfg, "image_token_id", None)
        )
        eff_vid_id = (
            video_token_id if video_token_id is not None else getattr(cfg, "video_token_id", None)
        )
        if eff_img_id is not None or eff_vid_id is not None:
            batch["mm_token_type_ids"] = build_mm_token_type_ids(
                batch["input_ids"], image_token_id=eff_img_id, video_token_id=eff_vid_id
            )
    outputs = model(**cuda_batch(batch), use_cache=False)
    logits = outputs.logits[0, prompt["tokens"] - 1 : prompt["tokens"] + len(tokens) - 1, :]
    if logits.shape[0] != len(tokens):
        raise RuntimeError("Learner logits are not aligned to sampled completion tokens")
    return (
        logits.float()
        .log_softmax(-1)
        .gather(-1, completion[0].to(logits.device)[:, None])
        .squeeze(-1)
    )


def workflow_source_hash() -> str:
    from nlop import data as data_helpers
    from nlop import inkling as inkling_helpers
    from nlop import model_families as family_helpers
    from nlop.sft_lora import train as shared_helpers

    digest = hashlib.sha256()
    paths = [(path.name, path) for path in sorted(Path(__file__).parent.glob("*.py"))]
    paths.append(("inkling.py", Path(inkling_helpers.__file__)))
    paths.append(("model_families.py", Path(family_helpers.__file__)))
    paths.append(("data.py", Path(data_helpers.__file__)))
    paths.append(("sft_lora/train.py", Path(shared_helpers.__file__)))
    for name, path in paths:
        digest.update(name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def update_policy(
    model: Any,
    trainable: dict,
    optimizer: Any,
    prompt: dict,
    candidates: list[dict],
    advantages: list[float],
    clip_epsilon: float,
    should_stop: Any = lambda: False,
    *,
    gradient_checkpointing: bool = False,
    r3: Any | None = None,
    r3_snapshots: list[dict] | None = None,
) -> dict:
    """One group update; each completion's graph is released before the next."""
    import torch

    from nlop.rl_lora.loss import clipped_policy_loss

    if not candidates or len(candidates) != len(advantages):
        raise ValueError("A policy update requires aligned candidates and advantages")
    if r3 is not None and (r3_snapshots is None or len(r3_snapshots) != len(candidates)):
        raise ValueError("R3 policy update requires one routing snapshot per candidate")

    if gradient_checkpointing:
        # HF GradientCheckpointingLayer only checkpoints when self.training is True;
        # require lora_dropout == 0.0 so backward matches the rollout policy deterministically.
        assert_zero_lora_dropout(model)
        model.train()
        if hasattr(model, "config"):
            model.config.use_cache = False
    else:
        model.eval()

    initial = {name: value.detach().float().cpu().clone() for name, value in trainable.items()}
    optimizer.zero_grad(set_to_none=True)
    loss_metrics = []
    try:
        for index, (candidate, advantage) in enumerate(zip(candidates, advantages, strict=True)):
            if r3 is not None:
                assert r3_snapshots is not None
                r3.start_replay(r3_snapshots[index], record_bwd=gradient_checkpointing)
            new = completion_logprobs(model, prompt, candidate["token_ids"])[None, :]
            old = torch.tensor([candidate["old_logprobs"]], dtype=torch.float32, device=new.device)
            loss, stats = clipped_policy_loss(
                new,
                old,
                torch.tensor([advantage], device=new.device),
                torch.ones_like(new, dtype=torch.bool),
                clip_epsilon=clip_epsilon,
            )
            if r3 is not None:
                r3.set_phase("backward")
            (loss / len(candidates)).backward()
            if r3 is not None:
                r3.verify_bwd_empty()
                r3.stop()
            loss_metrics.append(stats)
        gradients = [
            parameter.grad for parameter in trainable.values() if parameter.grad is not None
        ]
        if not gradients or any(not torch.isfinite(grad).all() for grad in gradients):
            raise RuntimeError("Missing or nonfinite policy gradients")
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(list(trainable.values()), 1.0, error_if_nonfinite=True)
        )
        if grad_norm == 0:
            raise RuntimeError("Non-flat rewards produced zero policy gradient")
        if should_stop():
            optimizer.zero_grad(set_to_none=True)
            return {"discarded": True}
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        delta_sq = 0.0
        for name, parameter in trainable.items():
            if not torch.isfinite(parameter).all():
                raise RuntimeError("Optimizer produced nonfinite adapter parameters")
            delta_sq += float(
                (parameter.detach().float().cpu() - initial[name]).double().square().sum()
            )
        delta = math.sqrt(delta_sq)
        if delta == 0:
            raise RuntimeError("Policy optimizer completed without changing adapter parameters")
        return {
            "discarded": False,
            "loss_metrics": loss_metrics,
            "gradient_norm": grad_norm,
            "adapter_delta_l2": delta,
        }
    finally:
        if r3 is not None:
            r3.stop()
        model.eval()


def _package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for name in ("torch", "transformers", "peft", "wandb"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            if name != "wandb":
                raise
    return versions


def validate_resume_precheck(
    preview: Mapping[str, Any],
    args: argparse.Namespace,
    *,
    dataset_sha256: str | None = None,
) -> str | None:
    """Validate resume state/identity pre-model-load and return verified init_adapter_sha256."""
    from nlop.rl_lora.checkpoint import CheckpointError

    saved_state = preview["state"]
    saved_identity = preview["identity"]
    if int(saved_state["step"]) > int(args.steps):
        raise CheckpointError("Resume checkpoint exceeds requested total --steps")
    saved_eval_id = saved_identity.get("evaluator_identity")
    if (
        args.expected_evaluator_identity is not None
        and saved_eval_id is not None
        and saved_eval_id != args.expected_evaluator_identity
    ):
        raise ValueError(
            "Checkpoint evaluator_identity disagrees with --expected-evaluator-identity"
        )
    saved_init_sha = saved_identity.get("init_adapter_sha256")
    saved_preset = saved_identity.get("lora_target_preset")
    if saved_init_sha is not None:
        if not isinstance(saved_init_sha, str) or not is_sha256_hex(saved_init_sha):
            raise CheckpointError("Checkpoint identity has invalid init_adapter_sha256")
        if saved_preset != "init-adapter":
            raise CheckpointError(
                "Checkpoint identity has init_adapter_sha256 without "
                "lora_target_preset='init-adapter'"
            )
    elif saved_preset == "init-adapter":
        raise CheckpointError(
            "Checkpoint identity has lora_target_preset='init-adapter' without init_adapter_sha256"
        )

    # Fail fast before loading multi-GB base model weights on obvious objective drift.
    if saved_identity.get("schema_version") != 1 or saved_identity.get("workflow") != "rl_lora":
        raise CheckpointError("Checkpoint identity does not match rl_lora workflow")
    for key in (
        "model",
        "revision",
        "lr",
        "precision",
        "seed",
        "group_size",
        "max_length",
        "max_new_tokens",
        "max_image_pixels",
        "clip_epsilon",
        "parity_max_error",
        "parity_mean_error",
        "gradient_checkpointing",
        "reasoning_effort",
    ):
        if saved_identity.get(key) != getattr(args, key):
            raise CheckpointError(
                "Checkpoint identity does not match the requested training objective"
            )
    if dataset_sha256 is not None and saved_identity.get("dataset_sha256") != dataset_sha256:
        raise CheckpointError("Checkpoint identity does not match the requested training objective")
    if saved_init_sha is None:
        if (
            saved_identity.get("rank") != args.lora_rank
            or saved_identity.get("alpha") != args.lora_alpha
        ):
            raise CheckpointError(
                "Checkpoint identity does not match the requested training objective"
            )
        if args.lora_targets != "auto" and saved_preset != args.lora_targets:
            raise CheckpointError(
                "Checkpoint identity does not match the requested training objective"
            )
    return saved_init_sha


def experiment(args: argparse.Namespace) -> dict:
    import torch
    import transformers
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoProcessor,
        AutoTokenizer,
        GenerationConfig,
    )

    from nlop.rl_lora.checkpoint import (
        inspect_checkpoint,
        load_checkpoint,
        save_checkpoint,
    )
    from nlop.rl_lora.loss import normalized_advantages

    if args.precision == "bf16":
        require_single_cuda_gpu(torch)
    elif not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one visible, allocated CUDA GPU is required")
    prepare_output(args.output_dir)
    preview = inspect_checkpoint(args.resume) if args.resume else None
    resumed_init_adapter_sha256: str | None = (
        validate_resume_precheck(preview, args) if preview is not None else None
    )
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    eff_trust_remote_code = resolve_trust_remote_code(
        getattr(args, "trust_remote_code", None),
        weights_dir=args.model if Path(str(args.model)).is_dir() else None,
    )
    config = AutoConfig.from_pretrained(
        args.model, revision=args.revision, trust_remote_code=eff_trust_remote_code
    )
    vision = hasattr(config, "vision_config")
    family = detect_model_family(config)
    eff_trust_remote_code = resolve_trust_remote_code(
        getattr(args, "trust_remote_code", None), family=family, config=config
    )
    inkling = family.is_inkling if family is not None else is_inkling_model(config)
    if args.attn_implementation == "auto" and family is not None and family.is_inkling:
        attn_implementation = family.default_attn_implementation
    else:
        attn_implementation = resolve_attn_implementation(args.attn_implementation, config)
    vision_budget = validate_inkling_vision_budget(
        config, vision=vision, max_length=args.max_length
    )
    parse_inkling = inkling or (
        family.resolve_enable_thinking(reasoning_effort=args.reasoning_effort)
        if family is not None
        else is_thinking_enabled(args.reasoning_effort, is_inkling=inkling)
    )
    rows, validation_rows, dataset_hash = load_rows(args.data_dir, vision)
    if preview is not None:
        validate_resume_precheck(preview, args, dataset_sha256=dataset_hash)
    prompt_text_by_id = {row["id"]: row["prompt"] for row in rows}
    if vision:
        processor_kwargs: dict[str, Any] = {
            "revision": args.revision,
            "trust_remote_code": eff_trust_remote_code,
        }
        if not inkling:
            processor_kwargs["min_pixels"] = 4 * 28 * 28
            processor_kwargs["max_pixels"] = args.max_image_pixels
        processor = AutoProcessor.from_pretrained(args.model, **processor_kwargs)
    else:
        processor = AutoTokenizer.from_pretrained(
            args.model, revision=args.revision, trust_remote_code=eff_trust_remote_code
        )
    context_limit = getattr(
        getattr(config, "text_config", config), "max_position_embeddings", args.max_length
    )
    prompt_budget = min(args.max_length, context_limit) - args.max_new_tokens
    prompts = [
        encode_prompt(
            row,
            processor,
            vision,
            prompt_budget,
            is_inkling=inkling,
            reasoning_effort=args.reasoning_effort,
            model_family=family,
        )
        for row in rows
    ]
    probe_partition = "validation" if validation_rows else "train"
    validation_prompt = (
        encode_prompt(
            validation_rows[0],
            processor,
            vision,
            prompt_budget,
            is_inkling=inkling,
            reasoning_effort=args.reasoning_effort,
            model_family=family,
        )
        if validation_rows
        else prompts[0]
    )
    loader = AutoModelForImageTextToText if vision else AutoModelForCausalLM
    base_dtype = precision_dtype(args.precision)
    tf_major = int(str(getattr(transformers, "__version__", "4")).split(".", 1)[0])
    dtype_kwarg = {"dtype": base_dtype} if tf_major >= 5 else {"torch_dtype": base_dtype}
    base = loader.from_pretrained(
        args.model,
        revision=args.revision,
        trust_remote_code=eff_trust_remote_code,
        device_map={"": "cuda:0"},
        attn_implementation=attn_implementation,
        **dtype_kwarg,
    )
    init_adapter_sha256: str | None = None
    adapter_source: Path | None = None
    if args.init_adapter is not None:
        init_weights = args.init_adapter / "adapter_model.safetensors"
        if not init_weights.is_file():
            raise FileNotFoundError(f"Missing init adapter weights: {init_weights}")
        init_adapter_sha256 = hashlib.sha256(init_weights.read_bytes()).hexdigest()
        adapter_source = args.init_adapter
    elif resumed_init_adapter_sha256 is not None:
        assert args.resume is not None
        init_adapter_sha256 = resumed_init_adapter_sha256
        adapter_source = args.resume / "adapter"

    if adapter_source is not None:
        model = PeftModel.from_pretrained(base, adapter_source, is_trainable=True)
        for parameter in model.parameters():
            if parameter.requires_grad and parameter.dtype != base_dtype:
                parameter.data = parameter.data.to(dtype=base_dtype)
        active = getattr(model, "active_adapters", ["default"])[0]
        peft_cfg = model.peft_config[active]
        raw_targets = getattr(peft_cfg, "target_modules", [])
        target_modules = sorted(raw_targets) if not isinstance(raw_targets, str) else [raw_targets]
        resolved_target_preset = "init-adapter"
        lora_rank = int(getattr(peft_cfg, "r", args.lora_rank))
        lora_alpha = int(getattr(peft_cfg, "lora_alpha", args.lora_alpha))
    else:
        lora_preset = (
            family.default_lora_preset
            if args.lora_targets == "auto" and family is not None
            else args.lora_targets
        )
        target_modules, resolved_target_preset = select_lora_target_modules(
            base, preset=lora_preset, config=config
        )
        lora_rank = args.lora_rank
        lora_alpha = args.lora_alpha
        model = get_peft_model(
            base,
            LoraConfig(
                r=lora_rank,
                lora_alpha=lora_alpha,
                lora_dropout=0.0,
                target_modules=target_modules,
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )
    if args.gradient_checkpointing:
        assert_zero_lora_dropout(model)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.eval()  # Keep rollout and parity deterministic; backward toggles train() only with ckpt.
    trainable = {
        name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad
    }
    if not trainable or any(
        "lora_" not in name or "visual" in name.lower() or "vision" in name.lower()
        for name in trainable
    ):
        raise RuntimeError("Only language attention LoRA parameters may be trainable")
    optimizer = torch.optim.AdamW(trainable.values(), lr=args.lr, weight_decay=0)
    generation_config = neutral_generation_config(model, GenerationConfig, args.max_new_tokens)
    eos = generation_config.eos_token_id
    r3: CheckpointSafeR3 | None = None
    if args.r3 != "off":
        r3_kwargs: dict[str, Any] = {"require_routers": (args.r3 == "on")}
        if family is not None and family.is_moe:
            r3_kwargs["scoring_func"] = family.r3_scoring_func
            r3_kwargs["cast_weights_to_logits_dtype"] = family.r3_cast_weights_to_logits_dtype
            r3_kwargs["norm_topk_prob"] = family.r3_norm_topk_prob
            if family.router_class_names:
                r3_kwargs["router_class_names"] = family.router_class_names
        candidate_r3 = CheckpointSafeR3(model, **r3_kwargs)
        if candidate_r3.router_count > 0:
            r3 = candidate_r3
        else:
            candidate_r3.remove()
    r3_enabled = r3 is not None
    r3_router_count = r3.router_count if r3 is not None else 0
    versions = _package_versions()
    identity: dict[str, Any] = {
        key: getattr(args, key)
        for key in (
            "model",
            "revision",
            "lr",
            "precision",
            "seed",
            "group_size",
            "max_length",
            "max_new_tokens",
            "max_image_pixels",
            "clip_epsilon",
            "parity_max_error",
            "parity_mean_error",
        )
    }
    identity.update(
        schema_version=1,
        workflow="rl_lora",
        dataset_sha256=dataset_hash,
        prepared_input_sha256=prepared_input_hash(prompts + [validation_prompt]),
        rank=lora_rank,
        alpha=lora_alpha,
        lora_target_preset=resolved_target_preset,
        target_modules=target_modules,
        attn_implementation=attn_implementation,
        gradient_checkpointing=args.gradient_checkpointing,
        r3_enabled=r3_enabled,
        r3_router_count=r3_router_count,
        reasoning_effort=args.reasoning_effort,
        init_adapter_sha256=init_adapter_sha256,
        objective="sequence_mean_clipped_pg_no_kl_v1",
        reward_protocol="nlop-reward-v1",
        evaluator_identity=args.expected_evaluator_identity,
        workflow_source_sha256=workflow_source_hash(),
        versions=versions,
        generation={
            "temperature": 1.0,
            "top_k": 0,
            "top_p": 1.0,
            "repetition_penalty": 1.0,
            "eos_token_id": eos,
        },
    )
    if preview:
        saved_eval_id = preview["identity"].get("evaluator_identity")
        if saved_eval_id is not None:
            identity["evaluator_identity"] = saved_eval_id

    pinned_sha = identity.get("evaluator_identity")
    expected_identity_sha = pinned_sha if isinstance(pinned_sha, str) else None
    resolved_spool_dir = args.spool_dir
    if args.reward_backend == "spool" and resolved_spool_dir is None:
        resolved_spool_dir = args.output_dir
    reward_backend = build_reward_backend(
        args,
        expected_evaluator_identity=expected_identity_sha,
        spool_dir=resolved_spool_dir,
    )

    run_config: dict[str, Any] = {
        key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
    }
    run_config.update(
        identity=identity,
        vision_model=vision,
        model_type=getattr(config, "model_type", None),
        model_family=family.name if family is not None else "generic",
        inkling_model=inkling,
        attn_implementation=attn_implementation,
        attn_implementation_requested=args.attn_implementation,
        lora_target_preset=resolved_target_preset,
        gradient_checkpointing=args.gradient_checkpointing,
        r3_enabled=r3_enabled,
        r3_router_count=r3_router_count,
        template_added_system_turn=any(
            item["template_added_system_turn"] for item in [*prompts, validation_prompt]
        ),
        **vision_budget,
        train_examples=len(prompts),
        validation_examples=len(validation_rows),
        trainable_parameters=sum(p.numel() for p in trainable.values()),
        base_dtype=str(base_dtype),
        adapter_dtypes=sorted({str(p.dtype) for p in trainable.values()}),
        gpu=torch.cuda.get_device_name(0),
        max_prompt_tokens=max(item["tokens"] for item in prompts),
        parent_run=preview["state"].get("current_run") if preview else None,
    )
    write_json(args.output_dir / "config.json", run_config)
    wb = OptionalWandbLogger.create(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=args.run_name,
        config=run_config,
        dir=args.output_dir,
        save_code=False,
    )
    current_run = wb.run_info
    run_id = current_run["id"] if current_run is not None else None
    wandb_url = current_run["url"] if current_run is not None else None
    write_json(
        args.output_dir / "run.json",
        {
            "id": run_id,
            "url": wandb_url,
            "wandb_enabled": wb.enabled,
            "parent_run": run_config["parent_run"],
            **({"disabled_reason": wb.disabled_reason} if wb.disabled_reason else {}),
        },
    )
    stopping: dict[str, Any] = {"requested": False, "signal": None}
    previous_handler = signal.getsignal(signal.SIGTERM)

    def on_term(signum: int, _frame: Any) -> None:
        stopping.update(requested=True, signal=signum)

    signal.signal(signal.SIGTERM, on_term)
    try:
        if args.resume:
            state = load_checkpoint(args.resume, model, optimizer, expected_identity=identity)
            validate_state(state, len(prompts), args.steps)
            state["parent_run"] = state.get("current_run")
            state["current_run"] = current_run
            write_json(
                args.output_dir / "resume-evidence.json",
                {
                    "checkpoint": str(args.resume),
                    "step": state["step"],
                    "policy_version": state["policy_version"],
                    "parent_run": state["parent_run"],
                    "current_run": current_run,
                    "restored": ["adapter", "optimizer", "rng", "data_cursor", "policy_version"],
                    "in_flight_groups": (
                        "discarded; restart begins at the last completed-group checkpoint"
                    ),
                },
            )
        else:
            order = list(range(len(prompts)))
            random.Random(args.seed).shuffle(order)
            state = dict(
                step=0,
                policy_version=0,
                optimizer_steps=0,
                skipped_groups=0,
                order=order,
                cursor=0,
                epoch=0,
                current_run=current_run,
                parent_run=None,
                history=[],
            )
        initial_step, initial_updates = state["step"], state["optimizer_steps"]
        final_step = (
            min(args.steps, initial_step + args.stop_after) if args.stop_after else args.steps
        )
        optimizer.zero_grad(set_to_none=True)
        latest_checkpoint = save_checkpoint(
            args.output_dir / "checkpoints" / f"step-{state['step']:06d}",
            model,
            optimizer,
            state=state,
            identity=identity,
        )
        write_json(
            args.output_dir / "checkpoint-latest.json",
            {"path": str(latest_checkpoint), "step": state["step"]},
        )
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        for step in range(initial_step + 1, final_step + 1):
            if stopping["requested"]:
                break
            previous_state = copy.deepcopy(state)
            previous_identity = copy.deepcopy(identity)
            prompt = prompts[next_task(state, len(prompts), args.seed)]
            model.eval()
            if hasattr(model, "config"):
                model.config.use_cache = True
            candidates = []
            r3_snapshots: list[dict] = []
            for index in range(args.group_size):
                if r3 is not None:
                    r3.start_record()
                candidate = sample(
                    model,
                    processor,
                    prompt,
                    generation_config,
                    f"step-{step:06d}-candidate-{index:03d}",
                    state["policy_version"],
                    parse_inkling=parse_inkling,
                )
                if r3 is not None:
                    r3_snapshots.append(r3.finalize_record())
                candidates.append(candidate)
            record: dict[str, Any] = {
                "step": step,
                "policy_version": state["policy_version"],
                "task_id": prompt["id"],
                "rendered_prompt_sha256": prompt["rendered_prompt_sha256"],
                "candidates": candidates,
                "status": "sampled",
            }
            rollout_path = args.output_dir / "rollouts" / f"step-{step:06d}.json"
            write_json(rollout_path, record)
            model.eval()
            if hasattr(model, "config"):
                model.config.use_cache = False
            with torch.inference_mode():
                for index, candidate in enumerate(candidates):
                    if r3 is not None:
                        r3.start_replay(r3_snapshots[index], record_bwd=False)
                    replay = (
                        completion_logprobs(model, prompt, candidate["token_ids"]).cpu().tolist()
                    )
                    if r3 is not None:
                        candidate["router_flips_prevented"] = r3.router_flips_observed
                        candidate["router_total_slots"] = r3.router_total_slots
                        r3.stop()
                    candidate["replay_logprobs"] = replay
                    candidate["parity"] = parity_diagnostics(
                        candidate["old_logprobs"],
                        replay,
                        args.parity_max_error,
                        args.parity_mean_error,
                    )
            if hasattr(model, "config"):
                model.config.use_cache = True
            record["status"] = "replay_checked"
            write_json(rollout_path, record)
            if any(not candidate["parity"]["passed"] for candidate in candidates):
                raise RuntimeError(
                    "Sampler/learner log-probability parity gate failed; see rollout diagnostics"
                )
            if stopping["requested"]:
                state, identity = discard_group(
                    previous_state, previous_identity, record, rollout_path
                )
                break
            reward_candidates = [
                RewardCandidate(
                    candidate_id=candidate["candidate_id"],
                    completion=candidate["completion"],
                    task_id=prompt["id"],
                    prompt=prompt_text_by_id.get(prompt["id"]),
                )
                for candidate in candidates
            ]
            batch_result = reward_backend.score_batch(
                reward_candidates,
                task_id=prompt["id"],
                step=step,
                policy_version=state["policy_version"],
            )
            bind_evaluator_identity(identity, batch_result)
            rewards = response_rewards(batch_result, [item["candidate_id"] for item in candidates])
            advantages, has_signal = normalized_advantages(rewards)
            record.update(
                reward_response=(
                    batch_result.to_dict()
                    if isinstance(batch_result, RewardBatchResult)
                    else batch_result
                ),
                rewards=rewards,
                advantages=advantages,
                has_signal=has_signal,
            )
            write_json(rollout_path, record)
            if stopping["requested"]:
                state, identity = discard_group(
                    previous_state, previous_identity, record, rollout_path
                )
                break
            loss_metrics, grad_norm, delta = [], 0.0, 0.0
            if has_signal:
                update = update_policy(
                    model,
                    trainable,
                    optimizer,
                    prompt,
                    candidates,
                    advantages,
                    args.clip_epsilon,
                    should_stop=lambda: stopping["requested"],
                    gradient_checkpointing=args.gradient_checkpointing,
                    r3=r3,
                    r3_snapshots=r3_snapshots if r3 is not None else None,
                )
                if update["discarded"]:
                    state, identity = discard_group(
                        previous_state, previous_identity, record, rollout_path
                    )
                    break
                loss_metrics = update["loss_metrics"]
                grad_norm = update["gradient_norm"]
                delta = update["adapter_delta_l2"]
                state["optimizer_steps"] += 1
                state["policy_version"] += 1
                model.eval()
                if hasattr(model, "config"):
                    model.config.use_cache = True
                if r3 is not None:
                    r3.stop()
                record["post_update_sample"] = sample(
                    model,
                    processor,
                    prompt,
                    generation_config,
                    f"step-{step:06d}-current-policy",
                    state["policy_version"],
                    parse_inkling=parse_inkling,
                )
            else:
                state["skipped_groups"] += 1
            state["step"] = step
            router_flips_prevented = sum(
                int(item.get("router_flips_prevented", 0)) for item in candidates
            )
            router_total_slots = sum(int(item.get("router_total_slots", 0)) for item in candidates)
            record.update(
                status="updated" if has_signal else "flat_rewards_skipped",
                resulting_policy_version=state["policy_version"],
                gradient_norm=grad_norm,
                adapter_delta_l2=delta,
                loss_metrics=loss_metrics,
                router_flips_prevented=router_flips_prevented,
                router_total_slots=router_total_slots,
            )
            write_json(rollout_path, record)
            metrics = {
                "step": step,
                "policy_version": state["policy_version"],
                "optimizer_steps": state["optimizer_steps"],
                "reward_mean": sum(rewards) / len(rewards),
                "reward_min": min(rewards),
                "reward_max": max(rewards),
                "reward_spread": max(rewards) - min(rewards),
                "updated": has_signal,
                "gradient_norm": grad_norm,
                "adapter_delta_l2": delta,
                "parity_max_abs_error": max(item["parity"]["max_abs_error"] for item in candidates),
                "parity_mean_abs_error": (
                    sum(item["parity"]["mean_abs_error"] for item in candidates) / len(candidates)
                ),
                "router_flips_prevented": router_flips_prevented,
                "router_total_slots": router_total_slots,
                "completion_tokens": sum(item["token_count"] for item in candidates),
                "truncated_candidates": sum(item["truncated"] for item in candidates),
                "peak_memory_gib": torch.cuda.max_memory_allocated() / 2**30,
            }
            state["history"].append(metrics)
            optimizer.zero_grad(set_to_none=True)
            latest_checkpoint = save_checkpoint(
                args.output_dir / "checkpoints" / f"step-{step:06d}",
                model,
                optimizer,
                state=state,
                identity=identity,
            )
            write_json(
                args.output_dir / "checkpoint-latest.json",
                {"path": str(latest_checkpoint), "step": step},
            )
            wb.log(
                {f"rl/{key}": value for key, value in metrics.items() if key != "step"}, step=step
            )
            print(json.dumps({"event": record["status"], **metrics}), flush=True)
            if stopping["requested"]:
                break
        if state["step"] == args.steps and state["optimizer_steps"] == 0:
            raise RuntimeError("All reward groups were flat; no policy update was demonstrated")
        # This is a current-policy generation probe, not a domain validation score.
        model.eval()
        if hasattr(model, "config"):
            model.config.use_cache = True
        if r3 is not None:
            r3.stop()
        probe = (
            {"skipped": "termination requested", "policy_version": state["policy_version"]}
            if stopping["requested"]
            else sample(
                model,
                processor,
                validation_prompt,
                generation_config,
                "current-policy-probe",
                state["policy_version"],
                parse_inkling=parse_inkling,
            )
        )
        write_json(
            args.output_dir / "validation-probe.json",
            {
                "task_id": validation_prompt["id"],
                **probe,
                "scored": False,
                "probe_partition": probe_partition,
            },
        )
        adapter_dir = args.output_dir / "adapter"
        model.save_pretrained(adapter_dir, safe_serialization=True)
        processor.save_pretrained(adapter_dir)
        vllm_export_metrics: dict[str, Any] = {}
        if args.export_vllm_adapter:
            vllm_dir = args.output_dir / "adapter-vllm"
            if family is not None:
                vllm_export = export_vllm_adapter(adapter_dir, vllm_dir, family)
                verify_vllm_adapter_export(vllm_dir, family, expected_hf_dir=adapter_dir)
            elif inkling:
                vllm_export = remap_hf_lora_to_vllm(adapter_dir, vllm_dir)
                verify_vllm_adapter_remap(vllm_dir, expected_hf_dir=adapter_dir)
            else:
                raise ValueError(
                    "Cannot determine model family for --export-vllm-adapter from "
                    f"model_type={getattr(config, 'model_type', None)!r}"
                )
            vllm_export_metrics = {
                "vllm_adapter_manifest_sha256": vllm_export["manifest_sha256"],
                "vllm_adapter_payload_sha256": vllm_export["payload_sha256"],
                "vllm_adapter_tensor_count": vllm_export["tensor_count"],
            }
        adapter_sha256 = hashlib.sha256(
            (adapter_dir / "adapter_model.safetensors").read_bytes()
        ).hexdigest()
        checkpoint_manifest_sha256 = hashlib.sha256(
            (latest_checkpoint / "manifest.json").read_bytes()
        ).hexdigest()
        status = "passed" if state["step"] == args.steps else "checkpointed"
        final_metrics: dict[str, Any] = {
            "status": status,
            "workflow": "rl_lora",
            "model": args.model,
            "revision": args.revision,
            "precision": args.precision,
            "attn_implementation": attn_implementation,
            "gradient_checkpointing": args.gradient_checkpointing,
            "r3_enabled": r3_enabled,
            "r3_router_count": r3_router_count,
            "dataset_sha256": dataset_hash,
            "run_id": run_id,
            "wandb_url": wandb_url,
            "wandb_enabled": wb.enabled,
            "parent_run": state.get("parent_run"),
            "completed_groups": state["step"],
            "policy_version": state["policy_version"],
            "optimizer_steps": state["optimizer_steps"],
            "session_optimizer_steps": state["optimizer_steps"] - initial_updates,
            "training_performed": state["optimizer_steps"] > initial_updates,
            "skipped_groups": state["skipped_groups"],
            "latest_checkpoint": str(latest_checkpoint),
            "adapter_sha256": adapter_sha256,
            "checkpoint_manifest_sha256": checkpoint_manifest_sha256,
            "full_state_resume": bool(args.resume),
            "adapter_warmstart": bool(args.init_adapter),
            "evaluator_identity": identity["evaluator_identity"],
            **vllm_export_metrics,
            "history": state["history"],
            "elapsed_seconds": time.perf_counter() - started,
            "signal": stopping["signal"],
            "interpretation": (
                "Bounded on-policy clipped policy-gradient training; "
                "no competence claim or full GRPO service."
            ),
        }
        if wb.enabled:
            import wandb

            write_json(
                args.output_dir / "metrics.json",
                {**final_metrics, "status": "pending_wandb_sync"},
            )
            evidence = wandb.Artifact(f"rl-evidence-{run_id}", type="evaluation")
            evidence.add_dir(str(args.output_dir / "rollouts"), name="rollouts")
            evidence.add_file(str(args.output_dir / "validation-probe.json"))
            wb.run.log_artifact(evidence).wait()
            adapter = wandb.Artifact(
                f"rl-lora-{run_id}",
                type="model",
                metadata={
                    "model": args.model,
                    "revision": args.revision,
                    "policy_version": state["policy_version"],
                    "adapter_sha256": adapter_sha256,
                    "resume_kind": "adapter-only; full state in separate checkpoint",
                },
            )
            adapter.add_dir(str(adapter_dir))
            artifact = wb.run.log_artifact(adapter, aliases=["final"]).wait()
            final_metrics["adapter_artifact"] = artifact.qualified_name
            checkpoint_artifact = wandb.Artifact(
                f"rl-checkpoint-{run_id}",
                type="training-checkpoint",
                metadata={
                    "model": args.model,
                    "revision": args.revision,
                    "step": state["step"],
                    "policy_version": state["policy_version"],
                    "identity": identity,
                    "checkpoint_manifest_sha256": checkpoint_manifest_sha256,
                    "resume_kind": "full-training-state",
                },
            )
            checkpoint_artifact.add_dir(str(latest_checkpoint))
            saved_checkpoint = wb.run.log_artifact(checkpoint_artifact, aliases=["final"]).wait()
            final_metrics["checkpoint_artifact"] = saved_checkpoint.qualified_name
            write_json(
                args.output_dir / "metrics.json",
                {**final_metrics, "status": "pending_wandb_sync"},
            )
            wb.run.summary.update(
                {
                    key: value
                    for key, value in final_metrics.items()
                    if key not in {"history", "latest_checkpoint"}
                }
            )
            wb.run.summary["adapter_artifact"] = artifact.qualified_name
            wb.finish()
        write_json(args.output_dir / "metrics.json", final_metrics)
        return final_metrics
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
    finally:
        if hasattr(reward_backend, "close"):
            try:
                reward_backend.close()
            except Exception:
                pass
        if r3 is not None:
            r3.remove()
        signal.signal(signal.SIGTERM, previous_handler)


def main(argv: list[str] | None = None) -> None:
    experiment(arguments(argv))


if __name__ == "__main__":
    main()
