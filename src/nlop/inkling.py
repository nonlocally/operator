"""Model-family helpers, wire protocol constants, and LoRA remappers for Inkling models.

This module uses only the Python standard library at import time so control-plane
validation, prompt rendering, thinking-trace parsing, and pure-Python safetensors
adapter remapping work without Torch, Transformers, PEFT, or safetensors installed.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import re
import shutil
import struct
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

INKLING_MODEL_TYPE = "inkling2_loop"
INKLING_MODEL_TYPES = ("inkling2_loop", "inkling2")
QWEN35_MODEL_TYPES = ("qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text")
QWEN4_MODEL_TYPES = ("qwen4_moe", "qwen4_moe_text")
GLM5_MODEL_TYPES = ("glm5_next", "glm5_next_text", "glm5_next_moe")
ATTN_IMPLEMENTATIONS = ("auto", "sdpa", "eager")
VISION_LORA_SCOPES = ("merger", "merger+top_blocks")
LORA_TARGET_PRESETS = (
    "auto",
    "qwen-qv",
    "inkling-attn",
    "inkling-qv",
    "qwen35-attn-gdn",
    "qwen35-all-linear",
    "qwen4-attn-gdn",
    "qwen4-attn-gdn-shared",
    "qwen4-attn-gdn-indexer",
    "qwen4-attn-gdn-indexer-shared",
    "glm5-attn-kda",
)

QWEN_QV_SUFFIXES = (".self_attn.q_proj", ".self_attn.v_proj")
INKLING_ATTENTION_SUFFIXES = (
    ".self_attn.q_proj.linear",
    ".self_attn.k_proj.linear",
    ".self_attn.v_proj.linear",
    ".self_attn.o_proj.linear",
    ".self_attn.o_proj.gate_proj",
)
INKLING_QV_SUFFIXES = (
    ".self_attn.q_proj.linear",
    ".self_attn.v_proj.linear",
)
QWEN35_ATTN_GDN_SUFFIXES = (
    ".self_attn.q_proj",
    ".self_attn.k_proj",
    ".self_attn.v_proj",
    ".self_attn.o_proj",
    ".linear_attn.in_proj_qkv",
    ".linear_attn.in_proj_z",
    ".linear_attn.in_proj_b",
    ".linear_attn.in_proj_a",
    ".linear_attn.out_proj",
)
QWEN35_ALL_LINEAR_SUFFIXES = (
    *QWEN35_ATTN_GDN_SUFFIXES,
    ".mlp.gate_proj",
    ".mlp.up_proj",
    ".mlp.down_proj",
    ".mlp.shared_expert.gate_proj",
    ".mlp.shared_expert.up_proj",
    ".mlp.shared_expert.down_proj",
)
QWEN4_ATTN_GDN_SUFFIXES = (
    ".self_attn.q_proj",
    ".self_attn.k_proj",
    ".self_attn.v_proj",
    ".self_attn.o_proj",
    ".linear_attn.in_proj_qkv",
    ".linear_attn.in_proj_z",
    ".linear_attn.in_proj_b",
    ".linear_attn.in_proj_a",
    ".linear_attn.out_proj",
)
QWEN4_ATTN_GDN_INDEXER_SUFFIXES = (
    ".self_attn.q_proj",
    ".self_attn.k_proj",
    ".self_attn.v_proj",
    ".self_attn.o_proj",
    ".self_attn.indexer.index_qk_proj",
    ".linear_attn.in_proj_qkv",
    ".linear_attn.in_proj_z",
    ".linear_attn.in_proj_b",
    ".linear_attn.in_proj_a",
    ".linear_attn.out_proj",
)
QWEN4_SHARED_EXPERT_SUFFIXES = (
    ".mlp.shared_expert.gate_proj",
    ".mlp.shared_expert.up_proj",
    ".mlp.shared_expert.down_proj",
)
QWEN4_ATTN_GDN_SHARED_SUFFIXES = (
    *QWEN4_ATTN_GDN_SUFFIXES,
    *QWEN4_SHARED_EXPERT_SUFFIXES,
)
QWEN4_ATTN_GDN_INDEXER_SHARED_SUFFIXES = (
    *QWEN4_ATTN_GDN_INDEXER_SUFFIXES,
    *QWEN4_SHARED_EXPERT_SUFFIXES,
)
QWEN4_VISION_MERGER_SUFFIXES = (
    ".visual.merger.linear_fc1",
    ".visual.merger.linear_fc2",
    ".merger.linear_fc1",
    ".merger.linear_fc2",
)
QWEN4_VISION_BLOCK_SUFFIXES = (
    ".attn.qkv",
    ".attn.proj",
    ".mlp.linear_fc1",
    ".mlp.linear_fc2",
)
GLM5_ATTN_KDA_SUFFIXES = (
    ".self_attn.q_proj",
    ".self_attn.k_proj",
    ".self_attn.v_proj",
    ".self_attn.b_proj",
    ".self_attn.f_a_proj",
    ".self_attn.f_b_proj",
    ".self_attn.g_a_proj",
    ".self_attn.g_b_proj",
    ".self_attn.o_proj",
    ".self_attn.q_a_proj",
    ".self_attn.q_b_proj",
    ".self_attn.kv_a_proj_with_mqa",
    ".self_attn.kv_b_proj",
)
LORA_PRESET_SUFFIXES: dict[str, tuple[str, ...]] = {
    "qwen-qv": QWEN_QV_SUFFIXES,
    "inkling-attn": INKLING_ATTENTION_SUFFIXES,
    "inkling-qv": INKLING_QV_SUFFIXES,
    "qwen35-attn-gdn": QWEN35_ATTN_GDN_SUFFIXES,
    "qwen35-all-linear": QWEN35_ALL_LINEAR_SUFFIXES,
    "qwen4-attn-gdn": QWEN4_ATTN_GDN_SUFFIXES,
    "qwen4-attn-gdn-shared": QWEN4_ATTN_GDN_SHARED_SUFFIXES,
    "qwen4-attn-gdn-indexer": QWEN4_ATTN_GDN_INDEXER_SUFFIXES,
    "qwen4-attn-gdn-indexer-shared": QWEN4_ATTN_GDN_INDEXER_SHARED_SUFFIXES,
    "glm5-attn-kda": GLM5_ATTN_KDA_SUFFIXES,
}

INKLING_EOS_TOKEN_ID = 200006
INKLING_PAD_TOKEN_ID = 199999
INKLING_IMAGE_MARKER_ID = 200005
INKLING_IMAGE_PAD_ID = 200054
INKLING_PATCH_SIZE = 40

INKLING_SYSTEM_MARKER = "<|message_system|>"
INKLING_USER_MARKER = "<|message_user|>"
INKLING_MODEL_MARKER = "<|message_model|>"
INKLING_TOOL_MARKER = "<|message_tool|>"
INKLING_IMAGE_MARKER = "<|content_image|>"
INKLING_IMAGE_PAD_TOKEN = "<|unused_200054|>"
INKLING_THINKING_MARKER = "<|content_thinking|>"
INKLING_TEXT_MARKER = "<|content_text|>"
INKLING_XML_MARKER = "<|content_xml|>"
INKLING_TOOL_DECLARE_NAME = "tool_declare"
INKLING_INVOKE_TOOL_JSON_MARKER = "<|content_invoke_tool_json|>"
INKLING_INVOKE_TOOL_TEXT_MARKER = "<|content_invoke_tool_text|>"
INKLING_TOOL_ERROR_MARKER = "<|content_tool_error|>"
INKLING_END_MESSAGE_TOKEN = "<|end_message|>"
INKLING_END_SAMPLING_TOKEN = "<|content_model_end_sampling|>"
INKLING_END_OF_TEXT_TOKEN = "<|endoftext|>"
INKLING_DIRECT_GENERATION_PREFIX = f"{INKLING_MODEL_MARKER}{INKLING_TEXT_MARKER}"
INKLING_WIRE_MARKERS: tuple[str, ...] = (
    INKLING_SYSTEM_MARKER,
    INKLING_USER_MARKER,
    INKLING_MODEL_MARKER,
    INKLING_TOOL_MARKER,
    INKLING_IMAGE_MARKER,
    INKLING_IMAGE_PAD_TOKEN,
    INKLING_THINKING_MARKER,
    INKLING_TEXT_MARKER,
    INKLING_XML_MARKER,
    INKLING_INVOKE_TOOL_JSON_MARKER,
    INKLING_INVOKE_TOOL_TEXT_MARKER,
    INKLING_TOOL_ERROR_MARKER,
    INKLING_END_MESSAGE_TOKEN,
    INKLING_END_SAMPLING_TOKEN,
    INKLING_END_OF_TEXT_TOKEN,
    "<|start_message|>",
    "<|end_sampling|>",
)

INKLING_MIN_DYNAMIC_IMAGE_PADS = 4
INKLING_MAX_DYNAMIC_IMAGE_PADS = 1296
INKLING_MIN_VISION_VISUAL_TOKENS = 1296
INKLING_MIN_VISION_MAX_LENGTH = 4096

TRUNCATED_HISTORY_PLACEHOLDER = (
    "(previous attempt was truncated or did not produce a complete response)"
)

INKLING_REASONING_EFFORT_MAP: dict[str, float] = {
    "none": 0.0,
    "minimal": 0.1,
    "low": 0.2,
    "medium": 0.7,
    "high": 0.9,
    "xhigh": 0.99,
    "max": 0.99,
}
INKLING_MAX_REASONING_EFFORT = 0.99
_INKLING_EFFORT_PREFIX = "Thinking effort level:"

INKLING_HF_TO_VLLM_PROJECTION_MAP: dict[str, tuple[str, str]] = {
    ".self_attn.q_proj.linear.": (".attn.wq_du.", "wq_du"),
    ".self_attn.k_proj.linear.": (".attn.wk_dv.", "wk_dv"),
    ".self_attn.v_proj.linear.": (".attn.wv_dv.", "wv_dv"),
    ".self_attn.o_proj.linear.": (".attn.wo_ud.", "wo_ud"),
    ".self_attn.o_proj.gate_proj.": (".attn.gate_attn.", "gate_attn"),
}

INKLING_HF_SUFFIX_TO_VLLM_TARGET: dict[str, str] = {
    ".self_attn.q_proj.linear": "wq_du",
    ".self_attn.k_proj.linear": "wk_dv",
    ".self_attn.v_proj.linear": "wv_dv",
    ".self_attn.o_proj.linear": "wo_ud",
    ".self_attn.o_proj.gate_proj": "gate_attn",
}

# PEFT >=0.19 minimizes adapter_config.json target_modules to shortest unique suffixes
# on save_pretrained() (e.g. ["k_proj.linear", "gate_proj", "q_proj.linear", ...]).
# Match these ONLY by exact equality so non-attention paths (e.g. "mlp.gate_proj")
# and vision paths fail closed.
INKLING_PEFT_MINIMIZED_TARGET_TO_VLLM_TARGET: dict[str, str] = {
    "q_proj.linear": "wq_du",
    "k_proj.linear": "wk_dv",
    "v_proj.linear": "wv_dv",
    "o_proj.linear": "wo_ud",
    "o_proj.gate_proj": "gate_attn",
    "gate_proj": "gate_attn",
}

VLLM_INKLING_TARGET_ORDER = ("wq_du", "wk_dv", "wv_dv", "wo_ud", "gate_attn")
_VLLM_INKLING_TARGET_SET = set(VLLM_INKLING_TARGET_ORDER)

_SYSTEM_TURN_MARKERS = (
    "<|im_start|>system",
    "<|message_system|>",
    "<|start_header_id|>system<|end_header_id|>",
    "[SYSTEM_PROMPT]",
)
_USER_TURN_MARKERS = (
    "<|im_start|>user",
    "<|message_user|>",
    "<|start_header_id|>user<|end_header_id|>",
    "[INST]",
)

_REMAP_MANIFEST_SCHEMA = 1
_REMAP_FORMAT = "vllm-inkling2-loop-lora-v1"

_ANY_CODE_FENCE_RE = re.compile(r"```(?:[^\n`]+)?\s*\n(.*?)```", re.DOTALL)
_SPECIAL_TOKEN_RE = re.compile(r"<\|[^|]+\|>")
_TOKEN_BLOCK_RE = re.compile(
    r"(<\|message_model\|>|<\|content_thinking\|>|<\|content_text\|>|"
    r"<\|content_invoke_tool_json\|>|<\|content_invoke_tool_text\|>|"
    r"<\|content_tool_error\|>|<\|end_message\|>|<\|content_model_end_sampling\|>)"
)


def _config_attr(config: Any, name: str, default: Any = None) -> Any:
    if config is None:
        return default
    if isinstance(config, Mapping):
        return config.get(name, default)
    return getattr(config, name, default)


def _config_model_types(config: Any) -> tuple[str | None, str | None]:
    top = _config_attr(config, "model_type")
    text_config = _config_attr(config, "text_config")
    text = _config_attr(text_config, "model_type") if text_config is not None else None
    return (
        str(top) if isinstance(top, str) else None,
        str(text) if isinstance(text, str) else None,
    )


def is_inkling_model(config: Any) -> bool:
    """Return True when a model or text config belongs to an Inkling2 family."""
    top, text = _config_model_types(config)
    return top in INKLING_MODEL_TYPES or text in INKLING_MODEL_TYPES


def is_qwen35_model(config: Any) -> bool:
    """Return True when a model or text config belongs to Qwen3.5/3.6/3.8 (dense or MoE)."""
    top, text = _config_model_types(config)
    return top in QWEN35_MODEL_TYPES or text in QWEN35_MODEL_TYPES


def is_qwen4_model(config: Any) -> bool:
    """Return True when a model or text config belongs to Qwen4 MoE."""
    top, text = _config_model_types(config)
    return top in QWEN4_MODEL_TYPES or text in QWEN4_MODEL_TYPES


def is_glm5_model(config: Any) -> bool:
    """Return True when a model or text config belongs to the GLM-5 Next family."""
    top, text = _config_model_types(config)
    return top in GLM5_MODEL_TYPES or text in GLM5_MODEL_TYPES


def resolve_attn_implementation(requested: str, config: Any) -> str:
    """Resolve ``auto|sdpa|eager`` to the concrete attention backend for a model config."""
    if requested not in ATTN_IMPLEMENTATIONS:
        raise ValueError(
            f"Unsupported attn_implementation {requested!r}; expected one of {ATTN_IMPLEMENTATIONS}"
        )
    if requested != "auto":
        return requested
    if is_inkling_model(config):
        return "eager"
    if _config_attr(config, "_supports_sdpa", True) is False:
        return "eager"
    text_config = _config_attr(config, "text_config")
    if text_config is not None and _config_attr(text_config, "_supports_sdpa", True) is False:
        return "eager"
    return "sdpa"


def _default_linear_predicate() -> Callable[[Any], bool]:
    import torch

    return lambda module: isinstance(module, torch.nn.Linear)


_VISION_BLOCK_IDX_RE = re.compile(r"(?:^|\.)(?:blocks|layers)\.(\d+)\.")


def _match_language_linear_modules(
    model: Any,
    suffixes: tuple[str, ...],
    linear_predicate: Callable[[Any], bool],
) -> list[str]:
    return [
        name
        for name, module in model.named_modules()
        if linear_predicate(module)
        and name.endswith(suffixes)
        and "visual" not in name.lower()
        and "vision" not in name.lower()
        and "mtp" not in name.split(".")
    ]


def _match_vision_linear_modules(
    model: Any,
    *,
    scope: str = "merger",
    top_blocks: int = 6,
    linear_predicate: Callable[[Any], bool],
) -> list[str]:
    """Match opt-in vision-tower LoRA modules (``merger`` or ``merger+top_blocks``)."""
    if scope not in VISION_LORA_SCOPES:
        raise ValueError(
            f"Unsupported vision_lora_scope {scope!r}; expected one of {VISION_LORA_SCOPES}"
        )
    if type(top_blocks) is not int or top_blocks <= 0:
        raise ValueError(f"vision_top_blocks must be a positive int, got {top_blocks!r}")

    vision_linears: list[str] = [
        name
        for name, module in model.named_modules()
        if linear_predicate(module)
        and ("visual" in name.lower() or "vision" in name.lower())
        and "mtp" not in name.split(".")
    ]
    selected: list[str] = [
        name
        for name in vision_linears
        if name.endswith(QWEN4_VISION_MERGER_SUFFIXES)
        or (".merger." in name and name.endswith((".linear_fc1", ".linear_fc2", ".0", ".2")))
    ]
    if scope == "merger+top_blocks":
        block_candidates: list[tuple[int, str]] = []
        for name in vision_linears:
            if not name.endswith(QWEN4_VISION_BLOCK_SUFFIXES):
                continue
            m = _VISION_BLOCK_IDX_RE.search(name)
            if m is not None:
                block_candidates.append((int(m.group(1)), name))
        if block_candidates:
            max_idx = max(idx for idx, _ in block_candidates)
            min_idx = max(0, max_idx - top_blocks + 1)
            for idx, name in block_candidates:
                if idx >= min_idx and name not in selected:
                    selected.append(name)
    return selected


def select_lora_target_modules(
    model: Any,
    *,
    preset: str = "auto",
    config: Any | None = None,
    linear_predicate: Callable[[Any], bool] | None = None,
    allow_vision_lora: bool = False,
    vision_lora_scope: str = "merger",
    vision_top_blocks: int = 6,
) -> tuple[list[str], str]:
    """Select explicit language-attention linear modules, with opt-in vision merger/block LoRA."""
    if preset not in LORA_TARGET_PRESETS:
        raise ValueError(
            f"Unsupported lora_targets preset {preset!r}; expected one of {LORA_TARGET_PRESETS}"
        )
    if vision_lora_scope not in VISION_LORA_SCOPES:
        raise ValueError(
            f"Unsupported vision_lora_scope {vision_lora_scope!r}; "
            f"expected one of {VISION_LORA_SCOPES}"
        )
    predicate = linear_predicate if linear_predicate is not None else _default_linear_predicate()
    cfg = config if config is not None else getattr(model, "config", None)

    if preset == "auto":
        if is_inkling_model(cfg):
            resolved = "inkling-attn"
        elif is_qwen4_model(cfg):
            resolved = "qwen4-attn-gdn-indexer-shared"
        elif is_qwen35_model(cfg):
            resolved = "qwen35-attn-gdn"
        elif is_glm5_model(cfg):
            resolved = "glm5-attn-kda"
        else:
            resolved = "qwen-qv"
    else:
        resolved = preset
    suffixes = LORA_PRESET_SUFFIXES[resolved]

    matches = _match_language_linear_modules(model, suffixes, predicate)
    if not matches and preset == "auto" and cfg is None:
        inkling_matches = _match_language_linear_modules(
            model, INKLING_ATTENTION_SUFFIXES, predicate
        )
        if inkling_matches:
            matches = inkling_matches
            resolved = "inkling-attn"
    if not matches:
        raise ValueError(
            f"No supported language-attention LoRA modules found for preset {resolved!r}"
        )
    if allow_vision_lora:
        vision_matches = _match_vision_linear_modules(
            model,
            scope=vision_lora_scope,
            top_blocks=vision_top_blocks,
            linear_predicate=predicate,
        )
        for name in vision_matches:
            if name not in matches:
                matches.append(name)
    return matches, resolved


def normalize_reasoning_effort(value: str | float | int | None) -> str | float | None:
    """Validate optional reasoning_effort for Inkling's HF ``chat_template.jinja``."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("reasoning_effort cannot be a boolean")
    if isinstance(value, (int, float)):
        numeric = float(value)
        if not math.isfinite(numeric) or not 0.0 <= numeric <= INKLING_MAX_REASONING_EFFORT:
            raise ValueError(
                f"Invalid reasoning_effort {value!r}; numeric effort must be finite and in "
                f"[0.0, {INKLING_MAX_REASONING_EFFORT}]"
            )
        return numeric
    if not isinstance(value, str):
        raise ValueError(
            "reasoning_effort must be a named preset or finite number in "
            f"[0.0, {INKLING_MAX_REASONING_EFFORT}]"
        )
    stripped = value.strip()
    if not stripped:
        raise ValueError("reasoning_effort cannot be empty; omit it or pass a preset / number")
    lower = stripped.lower()
    if lower in INKLING_REASONING_EFFORT_MAP:
        return lower
    try:
        numeric = float(stripped)
    except ValueError as exc:
        presets = "|".join(INKLING_REASONING_EFFORT_MAP)
        raise ValueError(
            f"Invalid reasoning_effort {value!r}; expected one of ({presets}) or a finite "
            f"number in [0.0, {INKLING_MAX_REASONING_EFFORT}]"
        ) from exc
    if not math.isfinite(numeric) or not 0.0 <= numeric <= INKLING_MAX_REASONING_EFFORT:
        raise ValueError(
            f"Invalid reasoning_effort {value!r}; numeric effort must be finite and in "
            f"[0.0, {INKLING_MAX_REASONING_EFFORT}]"
        )
    return numeric


def normalize_inkling_wire_effort(effort: str | float | int | None) -> str:
    """Normalize Inkling reasoning effort into the wire string used in raw system prompts."""
    if effort is None:
        return "0.9"
    if isinstance(effort, bool):
        raise ValueError("reasoning_effort must be a string or float in [0.0, 0.99], not bool")
    if isinstance(effort, str):
        key = effort.strip().lower()
        if key in INKLING_REASONING_EFFORT_MAP:
            num = INKLING_REASONING_EFFORT_MAP[key]
        else:
            try:
                num = float(effort.strip())
            except ValueError as exc:
                raise ValueError(f"Unknown Inkling reasoning_effort: {effort!r}") from exc
    elif isinstance(effort, (int, float)):
        num = float(effort)
    else:
        raise ValueError(f"Unsupported reasoning_effort type: {type(effort).__name__}")
    if not math.isfinite(num) or not 0.0 <= num <= INKLING_MAX_REASONING_EFFORT:
        raise ValueError(
            f"reasoning_effort must be finite and in [0.0, {INKLING_MAX_REASONING_EFFORT}], "
            f"got {num!r}"
        )
    if num == 0.0:
        return "0"
    return f"{num:g}"


def is_thinking_enabled(
    reasoning_effort: str | float | int | None, *, is_inkling: bool = False
) -> bool:
    """Return True when thinking is active."""
    normalized = normalize_reasoning_effort(reasoning_effort)
    if normalized is None:
        return bool(is_inkling)
    if isinstance(normalized, str):
        return INKLING_REASONING_EFFORT_MAP[normalized] > 0.0
    return normalized > 0.0


def detect_template_system_turn(rendered_prompt: str) -> bool:
    """Detect template-injected system turns across Qwen, Inkling, and Llama/Mistral."""
    user_positions = [
        rendered_prompt.find(marker) for marker in _USER_TURN_MARKERS if marker in rendered_prompt
    ]
    prefix = rendered_prompt[: min(user_positions)] if user_positions else rendered_prompt
    return any(marker in prefix for marker in _SYSTEM_TURN_MARKERS)


def _rendered_prompt_disables_thinking(rendered_prompt: str) -> bool | None:
    user_positions = [
        rendered_prompt.find(marker) for marker in _USER_TURN_MARKERS if marker in rendered_prompt
    ]
    prefix = rendered_prompt[: min(user_positions)] if user_positions else rendered_prompt
    if _INKLING_EFFORT_PREFIX not in prefix:
        return None
    tail = prefix.split(_INKLING_EFFORT_PREFIX, 1)[1]
    raw_level = tail.split(INKLING_END_MESSAGE_TOKEN, 1)[0].strip().lower()
    if raw_level in INKLING_REASONING_EFFORT_MAP:
        return INKLING_REASONING_EFFORT_MAP[raw_level] == 0.0
    try:
        numeric = float(raw_level)
    except ValueError:
        return None
    return math.isfinite(numeric) and numeric == 0.0


def _needs_inkling_direct_prefill(
    rendered_prompt: str,
    *,
    is_inkling: bool,
    reasoning_effort: str | float | None,
    raw_completion: bool,
) -> bool:
    if raw_completion:
        return False
    inkling_formatted = is_inkling or (
        INKLING_USER_MARKER in rendered_prompt and INKLING_END_MESSAGE_TOKEN in rendered_prompt
    )
    if not inkling_formatted:
        return False
    tail = rendered_prompt.rsplit(INKLING_END_MESSAGE_TOKEN, 1)[-1]
    if INKLING_MODEL_MARKER in tail or INKLING_TEXT_MARKER in tail:
        return False
    prompt_disables = _rendered_prompt_disables_thinking(rendered_prompt)
    if prompt_disables is not None:
        return prompt_disables
    return reasoning_effort is not None and not is_thinking_enabled(
        reasoning_effort, is_inkling=True
    )


def _filter_apply_chat_template_kwargs(processor: Any, kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """Forward all kwargs when apply_chat_template accepts **kwargs, else filter to signature."""
    fn = getattr(processor, "apply_chat_template", None)
    if not callable(fn):
        return dict(kwargs)
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return dict(kwargs)
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return dict(kwargs)
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def _inject_inkling_tool_declarations_if_missing(
    rendered: str,
    *,
    tools: Sequence[Mapping[str, Any]] | None,
    is_inkling: bool,
) -> str:
    """Ensure Inkling ``<|message_system|>tool_declare<|content_xml|>...`` is present when ``tools`` is given."""
    if not tools:
        return rendered
    tool_marker = f"{INKLING_SYSTEM_MARKER}{INKLING_TOOL_DECLARE_NAME}{INKLING_XML_MARKER}"
    if tool_marker in rendered:
        return rendered
    inkling_formatted = is_inkling or (
        INKLING_USER_MARKER in rendered and INKLING_END_MESSAGE_TOKEN in rendered
    )
    if not inkling_formatted:
        return rendered
    tool_block = format_inkling_tool_declarations(tools)
    if not tool_block:
        return rendered
    effort_prefix = f"{INKLING_SYSTEM_MARKER}{INKLING_TEXT_MARKER}{_INKLING_EFFORT_PREFIX}"
    if effort_prefix in rendered:
        start = rendered.find(effort_prefix)
        end_pos = rendered.find(INKLING_END_MESSAGE_TOKEN, start)
        if end_pos >= 0:
            insert_at = end_pos + len(INKLING_END_MESSAGE_TOKEN)
            return rendered[:insert_at] + tool_block + rendered[insert_at:]
    for anchor in (INKLING_USER_MARKER, INKLING_MODEL_MARKER):
        pos = rendered.find(anchor)
        if pos >= 0:
            return rendered[:pos] + tool_block + rendered[pos:]
    return tool_block + rendered


def render_chat_prompt(
    processor: Any,
    prompt_messages: list[dict[str, Any]],
    *,
    is_inkling: bool = False,
    reasoning_effort: str | float | int | None = None,
    raw_completion: bool = False,
    tools: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    """Render a generation prompt, accounting for Inkling's lack of add_generation_prompt."""
    effort = normalize_reasoning_effort(reasoning_effort)
    template_kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if effort is not None:
        template_kwargs["reasoning_effort"] = effort
    if tools:
        template_kwargs["tools"] = [dict(t) for t in tools]
    filtered = _filter_apply_chat_template_kwargs(processor, template_kwargs)
    rendered = processor.apply_chat_template(prompt_messages, **filtered)
    rendered = _inject_inkling_tool_declarations_if_missing(
        rendered, tools=tools, is_inkling=is_inkling
    )
    if _needs_inkling_direct_prefill(
        rendered, is_inkling=is_inkling, reasoning_effort=effort, raw_completion=raw_completion
    ):
        rendered = rendered + INKLING_DIRECT_GENERATION_PREFIX
    return rendered


def render_sft_pair(
    processor: Any,
    prompt_messages: list[dict[str, Any]],
    target_text: str,
    *,
    is_inkling: bool = False,
    reasoning_effort: str | float | int | None = None,
    raw_completion: bool = False,
    tools: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[str, str]:
    """Render ``(prompt_text, full_text)`` for standard chat SFT or raw thinking-trace SFT."""
    effort = normalize_reasoning_effort(reasoning_effort)
    prompt_text = render_chat_prompt(
        processor,
        prompt_messages,
        is_inkling=is_inkling,
        reasoning_effort=effort,
        raw_completion=raw_completion,
        tools=tools,
    )
    if raw_completion:
        completion = target_text
        inkling_formatted = is_inkling or (
            INKLING_USER_MARKER in prompt_text and INKLING_END_MESSAGE_TOKEN in prompt_text
        )
        if inkling_formatted and not completion.endswith(INKLING_END_SAMPLING_TOKEN):
            completion = completion + INKLING_END_SAMPLING_TOKEN
        return prompt_text, prompt_text + completion

    full_messages = [*prompt_messages, {"role": "assistant", "content": target_text}]
    template_kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": False}
    if effort is not None:
        template_kwargs["reasoning_effort"] = effort
    if tools:
        template_kwargs["tools"] = [dict(t) for t in tools]
    filtered = _filter_apply_chat_template_kwargs(processor, template_kwargs)
    full_text = processor.apply_chat_template(full_messages, **filtered)
    full_text = _inject_inkling_tool_declarations_if_missing(
        full_text, tools=tools, is_inkling=is_inkling
    )
    return prompt_text, full_text


def expected_image_token_count(
    width: int, height: int, *, patch_size: int = INKLING_PATCH_SIZE
) -> int:
    """Number of ``<|unused_200054|>`` tokens emitted by Inkling image processing."""
    if width <= 0 or height <= 0 or patch_size <= 0:
        raise ValueError("image dimensions and patch_size must be positive")
    return math.ceil(height / patch_size) * math.ceil(width / patch_size)


def history_clean_text(
    turn: Mapping[str, Any], *, placeholder: str = TRUNCATED_HISTORY_PLACEHOLDER
) -> str:
    """Extract clean assistant completion text from a multi-turn history entry."""
    if (
        turn.get("truncated")
        or turn.get("truncated_in_thinking")
        or turn.get("finish_reason") == "length"
    ):
        return placeholder
    if turn.get("has_thinking") and not turn.get("has_content_text"):
        return placeholder
    text = str(turn.get("final_text") or turn.get("completion") or turn.get("code") or "").strip()
    return text if text else placeholder


def _reject_nonfinite_json(constant: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {constant}")


def _canonical_compact_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def normalize_tool_declarations(
    tool_declarations: Sequence[Mapping[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Validate and normalize tool declarations to canonical Inkling spec dicts."""
    if tool_declarations is None:
        return []
    if isinstance(tool_declarations, (str, bytes, Mapping)) or not isinstance(
        tool_declarations, Sequence
    ):
        raise ValueError("tool_declarations must be a sequence of tool mapping definitions")
    specs: list[dict[str, Any]] = []
    for idx, tool in enumerate(tool_declarations):
        if not isinstance(tool, Mapping):
            raise ValueError(
                f"tool_declarations[{idx}] must be a mapping, got {type(tool).__name__}"
            )
        if tool.get("type") == "function" and isinstance(tool.get("function"), Mapping):
            spec = dict(tool["function"])
        else:
            spec = dict(tool)
        name = spec.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"tool_declarations[{idx}] requires a non-empty string 'name'")
        # Fail closed on non-finite or non-JSON-serializable schema objects.
        _canonical_compact_json(spec)
        specs.append(spec)
    return specs


def format_inkling_tool_declarations(
    tool_declarations: Sequence[Mapping[str, Any]] | None,
) -> str:
    """Format native Inkling ``tool_declare`` system message matching ``chat_template.jinja``."""
    specs = normalize_tool_declarations(tool_declarations)
    if not specs:
        return ""
    payload = _canonical_compact_json(specs)
    return (
        f"{INKLING_SYSTEM_MARKER}{INKLING_TOOL_DECLARE_NAME}"
        f"{INKLING_XML_MARKER}{payload}{INKLING_END_MESSAGE_TOKEN}"
    )


def format_inkling_tool_call(
    tool_name: str,
    args: Mapping[str, Any] | str | None = None,
    *,
    thinking: str | None = None,
    include_end_sampling: bool = True,
) -> str:
    """Format a native Inkling model tool invocation turn."""
    if not isinstance(tool_name, str) or not tool_name.strip():
        raise ValueError("tool_name must be a non-empty string")
    if args is None:
        args_str = "{}"
    elif isinstance(args, Mapping):
        args_str = _canonical_compact_json(dict(args))
    elif isinstance(args, str):
        args_str = args.strip() or "{}"
    else:
        raise ValueError(
            f"tool_call args must be a mapping or JSON string, got {type(args).__name__}"
        )
    parts: list[str] = []
    if thinking is not None:
        if not isinstance(thinking, str):
            raise ValueError(f"thinking must be a string or None, got {type(thinking).__name__}")
        if thinking:
            parts.append(
                f"{INKLING_MODEL_MARKER}{INKLING_THINKING_MARKER}{thinking}"
                f"{INKLING_END_MESSAGE_TOKEN}"
            )
    parts.append(
        f"{INKLING_MODEL_MARKER}{tool_name.strip()}"
        f"{INKLING_INVOKE_TOOL_JSON_MARKER}{args_str}{INKLING_END_MESSAGE_TOKEN}"
    )
    if include_end_sampling:
        parts.append(INKLING_END_SAMPLING_TOKEN)
    return "".join(parts)


def format_inkling_tool_result(
    tool_name: str,
    tool_result: Any,
    *,
    is_error: bool = False,
) -> str:
    """Format a native Inkling ``<|message_tool|>`` observation message."""
    if not isinstance(tool_name, str) or not tool_name.strip():
        raise ValueError("tool_name must be a non-empty string")
    if tool_result is None:
        raise ValueError("tool_result cannot be None")
    if isinstance(tool_result, str):
        body = tool_result
    elif isinstance(tool_result, (Mapping, list)):
        body = _canonical_compact_json(tool_result)
    else:
        body = str(tool_result)
    marker = INKLING_TOOL_ERROR_MARKER if is_error else INKLING_TEXT_MARKER
    return f"{INKLING_TOOL_MARKER}{tool_name.strip()}{marker}{body}{INKLING_END_MESSAGE_TOKEN}"


@dataclass(frozen=True)
class ParsedToolCall:
    """Structured parse of one native Inkling ``<|content_invoke_tool_json|>`` call."""

    name: str
    args: dict[str, Any]
    raw_args: str
    valid_json: bool = True
    complete: bool = True
    parse_error: str | None = None


def parse_inkling_tool_calls(raw_text: str) -> list[ParsedToolCall]:
    """Extract all native Inkling JSON tool calls from a raw model completion."""
    state = "idle"
    header_buf: list[str] = []
    arg_buf: list[str] = []
    current_name = ""
    calls: list[ParsedToolCall] = []

    def _emit_call(*, complete: bool, mode: str = "tool_json") -> None:
        nonlocal arg_buf, current_name
        raw_args = "".join(arg_buf).strip()
        arg_buf = []
        name = current_name.strip()
        current_name = ""
        if not name:
            return
        if not complete:
            calls.append(
                ParsedToolCall(
                    name=name,
                    args={},
                    raw_args=raw_args,
                    valid_json=False,
                    complete=False,
                    parse_error="truncated tool call before <|end_message|>",
                )
            )
            return
        if mode == "tool_text":
            calls.append(
                ParsedToolCall(
                    name=name,
                    args={"text": raw_args},
                    raw_args=raw_args,
                    valid_json=True,
                    complete=True,
                    parse_error=None,
                )
            )
            return
        try:
            decoded = json.loads(raw_args, parse_constant=_reject_nonfinite_json)
        except (ValueError, RecursionError) as exc:
            calls.append(
                ParsedToolCall(
                    name=name,
                    args={},
                    raw_args=raw_args,
                    valid_json=False,
                    complete=True,
                    parse_error=str(exc),
                )
            )
            return
        if not isinstance(decoded, dict):
            calls.append(
                ParsedToolCall(
                    name=name,
                    args={},
                    raw_args=raw_args,
                    valid_json=False,
                    complete=True,
                    parse_error=f"tool arguments must be a JSON object, got {type(decoded).__name__}",
                )
            )
            return
        # Unwrap official Inkling-2-Mini chat_template.jinja canonical envelope
        # {"name": "<tool_name>", "args": {<actual_args>}} while staying backward
        # compatible with direct {"arg": ...} JSON payloads.
        effective_args = decoded
        if (
            isinstance(decoded.get("args"), dict)
            and set(decoded.keys()) <= {"name", "args"}
            and (
                "name" not in decoded
                or (isinstance(decoded.get("name"), str) and decoded["name"].strip() == name)
            )
        ):
            effective_args = decoded["args"]
        calls.append(
            ParsedToolCall(
                name=name,
                args=effective_args,
                raw_args=raw_args,
                valid_json=True,
                complete=True,
                parse_error=None,
            )
        )

    for part in _TOKEN_BLOCK_RE.split(raw_text):
        if not part:
            continue
        if part == INKLING_MODEL_MARKER:
            if state in ("tool_json", "tool_text"):
                _emit_call(complete=False, mode=state)
            state = "header"
            header_buf = []
        elif part == INKLING_INVOKE_TOOL_JSON_MARKER:
            if state in ("tool_json", "tool_text"):
                _emit_call(complete=False, mode=state)
            current_name = "".join(header_buf).strip()
            header_buf = []
            arg_buf = []
            state = "tool_json"
        elif part == INKLING_INVOKE_TOOL_TEXT_MARKER:
            if state in ("tool_json", "tool_text"):
                _emit_call(complete=False, mode=state)
            current_name = "".join(header_buf).strip()
            header_buf = []
            arg_buf = []
            state = "tool_text"
        elif part in (
            INKLING_THINKING_MARKER,
            INKLING_TEXT_MARKER,
            INKLING_TOOL_ERROR_MARKER,
        ):
            if state in ("tool_json", "tool_text"):
                _emit_call(complete=False, mode=state)
            header_buf = []
            state = "other"
        elif part == INKLING_END_MESSAGE_TOKEN:
            if state in ("tool_json", "tool_text"):
                _emit_call(complete=True, mode=state)
            header_buf = []
            state = "idle"
        elif part == INKLING_END_SAMPLING_TOKEN:
            if state in ("tool_json", "tool_text"):
                _emit_call(complete=False, mode=state)
            state = "done"
            break
        else:
            if state == "header":
                header_buf.append(part)
            elif state in ("tool_json", "tool_text"):
                arg_buf.append(part)

    if state in ("tool_json", "tool_text"):
        _emit_call(complete=False, mode=state)
    return calls


def parse_inkling_tool_call(raw_text: str) -> ParsedToolCall | None:
    """Return the first native Inkling JSON tool call in ``raw_text``, or ``None``."""
    calls = parse_inkling_tool_calls(raw_text)
    return calls[0] if calls else None


QWEN4_TOOL_CALL_OPEN = "<tool_call>"
QWEN4_TOOL_CALL_CLOSE = "</tool_call>"
QWEN4_TOOL_RESPONSE_OPEN = "<tool_response>"
QWEN4_TOOL_RESPONSE_CLOSE = "</tool_response>"

_QWEN4_XML_FUNC_RE = re.compile(
    r"<function=([^>\r\n]+)>\s*(.*?)\s*</function>",
    re.DOTALL,
)
_QWEN4_XML_PARAM_RE = re.compile(
    r"<parameter=([^>\r\n]+)>\s*(.*?)\s*</parameter>",
    re.DOTALL,
)


def _strip_leading_think_region(raw_text: str) -> tuple[str, bool]:
    """Return ``(visible_text, truncated_in_thinking)`` for ``<think>...</think>`` completions."""
    if "</think>" in raw_text:
        after = raw_text.rsplit("</think>", 1)[1]
        if "<think>" in after:
            return "", True
        return after, False
    if "<think>" in raw_text:
        return "", True
    return raw_text, False


def _decode_qwen4_param_value(raw_val: str) -> Any:
    stripped = raw_val.strip()
    if not stripped:
        return ""
    if (
        stripped[0] in ("{", "[", '"', "-")
        or stripped[0].isdigit()
        or stripped in ("true", "false", "null")
    ):
        try:
            return json.loads(stripped, parse_constant=_reject_nonfinite_json)
        except (ValueError, RecursionError):
            return raw_val
    return raw_val


def parse_qwen4_tool_calls(
    raw_text: str,
    *,
    prefilled_open_think: bool = False,
) -> list[ParsedToolCall]:
    """Extract all Qwen4/Qwen3.5 ``<tool_call>...</tool_call>`` invocations (XML or JSON).

    Supports both:
      - Native Qwen4 XML-ish encoding (``<function=name><parameter=k>v</parameter></function>``)
      - JSON payloads (``{"name": ..., "arguments": {...}}`` or ``{"name": ..., "args": {...}}``)
    Never parses tool calls inside an unclosed ``<think>`` region.
    """
    if prefilled_open_think and "</think>" not in raw_text:
        return []
    visible, truncated_in_think = _strip_leading_think_region(raw_text)
    if truncated_in_think or QWEN4_TOOL_CALL_OPEN not in visible:
        return []

    calls: list[ParsedToolCall] = []
    pos = 0
    while True:
        start = visible.find(QWEN4_TOOL_CALL_OPEN, pos)
        if start < 0:
            break
        body_start = start + len(QWEN4_TOOL_CALL_OPEN)
        end = visible.find(QWEN4_TOOL_CALL_CLOSE, body_start)
        if end < 0:
            raw_fragment = visible[body_start:].strip()
            func_hint = ""
            m_name = re.search(r"<function=([^>\r\n]+)>", raw_fragment)
            if m_name is not None:
                func_hint = m_name.group(1).strip()
            else:
                m_json_name = re.search(r'"name"\s*:\s*"([^"]+)"', raw_fragment)
                if m_json_name is not None:
                    func_hint = m_json_name.group(1).strip()
            calls.append(
                ParsedToolCall(
                    name=func_hint or "<truncated>",
                    args={},
                    raw_args=raw_fragment,
                    valid_json=False,
                    complete=False,
                    parse_error="truncated tool call before </tool_call>",
                )
            )
            break

        body = visible[body_start:end].strip()
        pos = end + len(QWEN4_TOOL_CALL_CLOSE)
        if not body:
            calls.append(
                ParsedToolCall(
                    name="<empty>",
                    args={},
                    raw_args="",
                    valid_json=False,
                    complete=True,
                    parse_error="empty <tool_call> block",
                )
            )
            continue

        xml_match = _QWEN4_XML_FUNC_RE.search(body)
        if xml_match is not None:
            fn_name = xml_match.group(1).strip()
            params_body = xml_match.group(2)
            parsed_args: dict[str, Any] = {}
            blank_key = False
            for pm in _QWEN4_XML_PARAM_RE.finditer(params_body):
                p_key = pm.group(1).strip()
                if not p_key:
                    blank_key = True
                    break
                p_val_raw = pm.group(2)
                if p_val_raw.startswith("\n"):
                    p_val_raw = p_val_raw[1:]
                if p_val_raw.endswith("\n"):
                    p_val_raw = p_val_raw[:-1]
                parsed_args[p_key] = _decode_qwen4_param_value(p_val_raw)
            if not fn_name:
                calls.append(
                    ParsedToolCall(
                        name="<empty>",
                        args={},
                        raw_args=body,
                        valid_json=False,
                        complete=True,
                        parse_error="empty function name in <tool_call>",
                    )
                )
            elif blank_key:
                calls.append(
                    ParsedToolCall(
                        name=fn_name,
                        args={},
                        raw_args=body,
                        valid_json=False,
                        complete=True,
                        parse_error="empty <parameter=> name in <tool_call>",
                    )
                )
            else:
                calls.append(
                    ParsedToolCall(
                        name=fn_name,
                        args=parsed_args,
                        raw_args=body,
                        valid_json=True,
                        complete=True,
                        parse_error=None,
                    )
                )
            continue

        try:
            decoded = json.loads(body, parse_constant=_reject_nonfinite_json)
        except (ValueError, RecursionError) as exc:
            calls.append(
                ParsedToolCall(
                    name="<invalid>",
                    args={},
                    raw_args=body,
                    valid_json=False,
                    complete=True,
                    parse_error=str(exc),
                )
            )
            continue
        if not isinstance(decoded, dict):
            calls.append(
                ParsedToolCall(
                    name="<invalid>",
                    args={},
                    raw_args=body,
                    valid_json=False,
                    complete=True,
                    parse_error=f"tool call payload must be a JSON object, got {type(decoded).__name__}",
                )
            )
            continue
        fn_name_val = decoded.get("name")
        if not isinstance(fn_name_val, str) or not fn_name_val.strip():
            calls.append(
                ParsedToolCall(
                    name="<missing>",
                    args={},
                    raw_args=body,
                    valid_json=False,
                    complete=True,
                    parse_error="JSON <tool_call> requires non-empty string 'name'",
                )
            )
            continue
        raw_fn_args = decoded.get("arguments")
        if raw_fn_args is None and "args" in decoded:
            raw_fn_args = decoded.get("args")
        if raw_fn_args is None:
            fn_args: dict[str, Any] = {}
        elif isinstance(raw_fn_args, str):
            stripped_args = raw_fn_args.strip()
            if not stripped_args:
                fn_args = {}
            else:
                try:
                    loaded_args = json.loads(stripped_args, parse_constant=_reject_nonfinite_json)
                except (ValueError, RecursionError) as exc:
                    calls.append(
                        ParsedToolCall(
                            name=fn_name_val.strip(),
                            args={},
                            raw_args=body,
                            valid_json=False,
                            complete=True,
                            parse_error=f"invalid JSON in tool arguments: {exc}",
                        )
                    )
                    continue
                if not isinstance(loaded_args, dict):
                    calls.append(
                        ParsedToolCall(
                            name=fn_name_val.strip(),
                            args={},
                            raw_args=body,
                            valid_json=False,
                            complete=True,
                            parse_error="tool arguments JSON string must decode to an object",
                        )
                    )
                    continue
                fn_args = loaded_args
        elif isinstance(raw_fn_args, dict):
            fn_args = raw_fn_args
        else:
            calls.append(
                ParsedToolCall(
                    name=fn_name_val.strip(),
                    args={},
                    raw_args=body,
                    valid_json=False,
                    complete=True,
                    parse_error=f"tool arguments must be dict or JSON string, got {type(raw_fn_args).__name__}",
                )
            )
            continue
        calls.append(
            ParsedToolCall(
                name=fn_name_val.strip(),
                args=fn_args,
                raw_args=body,
                valid_json=True,
                complete=True,
                parse_error=None,
            )
        )
    return calls


def parse_qwen4_tool_call(
    raw_text: str,
    *,
    prefilled_open_think: bool = False,
) -> ParsedToolCall | None:
    """Return the first Qwen4/Qwen3.5 ``<tool_call>`` in ``raw_text``, or ``None``."""
    calls = parse_qwen4_tool_calls(raw_text, prefilled_open_think=prefilled_open_think)
    return calls[0] if calls else None


_GLM5_ARG_PAIR_RE = re.compile(
    r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>",
    re.DOTALL,
)
_GLM5_BARE_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")


def _parse_json_tool_call_body(body: str) -> ParsedToolCall:
    try:
        decoded = json.loads(body, parse_constant=_reject_nonfinite_json)
    except (ValueError, RecursionError) as exc:
        return ParsedToolCall(
            name="<invalid>",
            args={},
            raw_args=body,
            valid_json=False,
            complete=True,
            parse_error=str(exc),
        )
    if not isinstance(decoded, dict):
        return ParsedToolCall(
            name="<invalid>",
            args={},
            raw_args=body,
            valid_json=False,
            complete=True,
            parse_error=f"tool call payload must be a JSON object, got {type(decoded).__name__}",
        )
    fn_name_val = decoded.get("name")
    if not isinstance(fn_name_val, str) or not fn_name_val.strip():
        return ParsedToolCall(
            name="<missing>",
            args={},
            raw_args=body,
            valid_json=False,
            complete=True,
            parse_error="JSON <tool_call> requires non-empty string 'name'",
        )
    raw_fn_args = decoded.get("arguments")
    if raw_fn_args is None and "args" in decoded:
        raw_fn_args = decoded.get("args")
    if raw_fn_args is None:
        fn_args: dict[str, Any] = {}
    elif isinstance(raw_fn_args, str):
        stripped_args = raw_fn_args.strip()
        if not stripped_args:
            fn_args = {}
        else:
            try:
                loaded_args = json.loads(stripped_args, parse_constant=_reject_nonfinite_json)
            except (ValueError, RecursionError) as exc:
                return ParsedToolCall(
                    name=fn_name_val.strip(),
                    args={},
                    raw_args=body,
                    valid_json=False,
                    complete=True,
                    parse_error=f"invalid JSON in tool arguments: {exc}",
                )
            if not isinstance(loaded_args, dict):
                return ParsedToolCall(
                    name=fn_name_val.strip(),
                    args={},
                    raw_args=body,
                    valid_json=False,
                    complete=True,
                    parse_error="tool arguments JSON string must decode to an object",
                )
            fn_args = loaded_args
    elif isinstance(raw_fn_args, dict):
        fn_args = raw_fn_args
    else:
        return ParsedToolCall(
            name=fn_name_val.strip(),
            args={},
            raw_args=body,
            valid_json=False,
            complete=True,
            parse_error=f"tool arguments must be dict or JSON string, got {type(raw_fn_args).__name__}",
        )
    return ParsedToolCall(
        name=fn_name_val.strip(),
        args=fn_args,
        raw_args=body,
        valid_json=True,
        complete=True,
        parse_error=None,
    )


def parse_glm5_tool_calls(
    raw_text: str,
    *,
    prefilled_open_think: bool = False,
) -> list[ParsedToolCall]:
    """Extract all GLM-5.3 ``<tool_call>fn_name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`` calls (with JSON fallback).

    Never parses tool calls inside an unclosed ``<think>`` region.
    """
    if prefilled_open_think and "</think>" not in raw_text:
        return []
    visible, truncated_in_think = _strip_leading_think_region(raw_text)
    if truncated_in_think or QWEN4_TOOL_CALL_OPEN not in visible:
        return []

    calls: list[ParsedToolCall] = []
    pos = 0
    while True:
        start = visible.find(QWEN4_TOOL_CALL_OPEN, pos)
        if start < 0:
            break
        body_start = start + len(QWEN4_TOOL_CALL_OPEN)
        end = visible.find(QWEN4_TOOL_CALL_CLOSE, body_start)
        if end < 0:
            raw_fragment = visible[body_start:].strip()
            func_hint = ""
            if "<arg_key>" in raw_fragment:
                func_hint = raw_fragment.split("<arg_key>", 1)[0].strip()
            else:
                m_json_name = re.search(r'"name"\s*:\s*"([^"]+)"', raw_fragment)
                if m_json_name is not None:
                    func_hint = m_json_name.group(1).strip()
                elif raw_fragment and not raw_fragment.startswith("{"):
                    first_line = raw_fragment.splitlines()[0].strip()
                    if _GLM5_BARE_NAME_RE.fullmatch(first_line):
                        func_hint = first_line
            calls.append(
                ParsedToolCall(
                    name=func_hint or "<truncated>",
                    args={},
                    raw_args=raw_fragment,
                    valid_json=False,
                    complete=False,
                    parse_error="truncated tool call before </tool_call>",
                )
            )
            break

        body = visible[body_start:end].strip()
        pos = end + len(QWEN4_TOOL_CALL_CLOSE)
        if not body:
            calls.append(
                ParsedToolCall(
                    name="<empty>",
                    args={},
                    raw_args="",
                    valid_json=False,
                    complete=True,
                    parse_error="empty <tool_call> block",
                )
            )
            continue

        if "<arg_key>" in body or "<arg_value>" in body:
            tag_indices = [
                idx for idx in (body.find("<arg_key>"), body.find("<arg_value>")) if idx >= 0
            ]
            first_tag = min(tag_indices)
            fn_name = body[:first_tag].strip()
            args_part = body[first_tag:]
            if not fn_name:
                calls.append(
                    ParsedToolCall(
                        name="<empty>",
                        args={},
                        raw_args=body,
                        valid_json=False,
                        complete=True,
                        parse_error="empty function name in <tool_call>",
                    )
                )
                continue
            matches = list(_GLM5_ARG_PAIR_RE.finditer(args_part))
            if (
                not matches
                or len(matches) != args_part.count("<arg_key>")
                or len(matches) != args_part.count("<arg_value>")
            ):
                calls.append(
                    ParsedToolCall(
                        name=fn_name,
                        args={},
                        raw_args=body,
                        valid_json=False,
                        complete=True,
                        parse_error="malformed <arg_key>/<arg_value> pair in <tool_call>",
                    )
                )
                continue
            parsed_args: dict[str, Any] = {}
            blank_key = False
            for pm in matches:
                p_key = pm.group(1).strip()
                if not p_key:
                    blank_key = True
                    break
                p_val_raw = pm.group(2)
                if p_val_raw.startswith("\n"):
                    p_val_raw = p_val_raw[1:]
                if p_val_raw.endswith("\n"):
                    p_val_raw = p_val_raw[:-1]
                parsed_args[p_key] = _decode_qwen4_param_value(p_val_raw)
            if blank_key:
                calls.append(
                    ParsedToolCall(
                        name=fn_name,
                        args={},
                        raw_args=body,
                        valid_json=False,
                        complete=True,
                        parse_error="empty <arg_key> in <tool_call>",
                    )
                )
                continue
            calls.append(
                ParsedToolCall(
                    name=fn_name,
                    args=parsed_args,
                    raw_args=body,
                    valid_json=True,
                    complete=True,
                    parse_error=None,
                )
            )
            continue

        if _GLM5_BARE_NAME_RE.fullmatch(body):
            calls.append(
                ParsedToolCall(
                    name=body,
                    args={},
                    raw_args=body,
                    valid_json=True,
                    complete=True,
                    parse_error=None,
                )
            )
            continue

        calls.append(_parse_json_tool_call_body(body))
    return calls


def parse_glm5_tool_call(
    raw_text: str,
    *,
    prefilled_open_think: bool = False,
) -> ParsedToolCall | None:
    """Return the first GLM-5.3 ``<tool_call>`` in ``raw_text``, or ``None``."""
    calls = parse_glm5_tool_calls(raw_text, prefilled_open_think=prefilled_open_think)
    return calls[0] if calls else None


def format_qwen4_tool_call(
    tool_name: str,
    args: Mapping[str, Any] | str | None = None,
    *,
    thinking: str | None = None,
    style: str = "xml",
) -> str:
    """Format a Qwen4 assistant tool invocation turn (XML-ish native or JSON)."""
    if not isinstance(tool_name, str) or not tool_name.strip():
        raise ValueError("tool_name must be a non-empty string")
    name = tool_name.strip()
    if args is None:
        args_dict: dict[str, Any] = {}
    elif isinstance(args, Mapping):
        args_dict = dict(args)
    elif isinstance(args, str):
        stripped = args.strip()
        if not stripped:
            args_dict = {}
        else:
            loaded = json.loads(stripped, parse_constant=_reject_nonfinite_json)
            if not isinstance(loaded, dict):
                raise ValueError("tool_call args JSON string must decode to an object")
            args_dict = loaded
    else:
        raise ValueError(
            f"tool_call args must be a mapping or JSON string, got {type(args).__name__}"
        )
    prefix = f"<think>{thinking.strip()}</think>" if thinking else ""
    if style == "json":
        payload = _canonical_compact_json({"name": name, "arguments": args_dict})
        return f"{prefix}{QWEN4_TOOL_CALL_OPEN}\n{payload}\n{QWEN4_TOOL_CALL_CLOSE}"
    body_lines = [f"<function={name}>"]
    for key, val in args_dict.items():
        val_text = val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)
        body_lines.append(f"<parameter={key}>\n{val_text}\n</parameter>")
    body_lines.append("</function>")
    body = "\n".join(body_lines)
    return f"{prefix}{QWEN4_TOOL_CALL_OPEN}\n{body}\n{QWEN4_TOOL_CALL_CLOSE}"


def format_qwen4_tool_result(
    tool_name: str,
    tool_result: Any,
    *,
    is_error: bool = False,
    image_count: int = 0,
    enable_thinking: bool = True,
    legacy_wrapper: bool = False,
) -> str:
    """Format a Qwen4 ``<|im_start|>tool ... <|im_end|>`` observation + next assistant turn prefix.

    Matches ``encoding_qwen4.py::_render_tool`` (lines 387-391):
    ``<|im_start|>tool\\n{content}\\n<|im_end|>\\n<|im_start|>assistant\\n<think>``
    (or ``<think></think>`` when ``enable_thinking=False``). When ``image_count > 0``,
    prepends ``<|vision_start|><|image_pad|><|vision_end|>`` placeholders inside the
    tool content so mid-turn visual tool observations align with ``Qwen4VLProcessor``.
    """
    if not isinstance(tool_name, str) or not tool_name.strip():
        raise ValueError("tool_name must be a non-empty string")
    if tool_result is None:
        raise ValueError("tool_result cannot be None")
    if isinstance(tool_result, str):
        body = tool_result
    elif isinstance(tool_result, (Mapping, list)):
        body = _canonical_compact_json(tool_result)
    else:
        body = str(tool_result)
    if is_error and not body.startswith("[tool_error"):
        body = f"[tool_error:{tool_name.strip()}] {body}"
    img_prefix = "<|vision_start|><|image_pad|><|vision_end|>" * max(0, int(image_count))
    if legacy_wrapper:
        inner = f"{QWEN4_TOOL_RESPONSE_OPEN}\n{img_prefix}{body}\n{QWEN4_TOOL_RESPONSE_CLOSE}"
    else:
        inner = f"{img_prefix}{body}"
    think_prefix = "<think>" if enable_thinking else "<think></think>"
    return f"<|im_start|>tool\n{inner}\n<|im_end|>\n<|im_start|>assistant\n{think_prefix}"


def format_qwen35_tool_result(
    tool_name: str,
    tool_result: Any,
    *,
    is_error: bool = False,
    image_count: int = 0,
    enable_thinking: bool = True,
) -> str:
    """Format a Qwen3.5 / Goedel-Prover-V3 tool response + next assistant turn prefix.

    Matches ``Goedel-Prover-V3/chat_template.jinja``:
    ``<|im_start|>user\\n<tool_response>\\n{content}\\n</tool_response><|im_end|>\\n<|im_start|>assistant\\n<think>\\n``
    (or ``<think>\\n\\n</think>\\n\\n`` when ``enable_thinking=False``).
    """
    if not isinstance(tool_name, str) or not tool_name.strip():
        raise ValueError("tool_name must be a non-empty string")
    if tool_result is None:
        raise ValueError("tool_result cannot be None")
    if isinstance(tool_result, str):
        body = tool_result
    elif isinstance(tool_result, (Mapping, list)):
        body = _canonical_compact_json(tool_result)
    else:
        body = str(tool_result)
    if is_error and not body.startswith("[tool_error"):
        body = f"[tool_error:{tool_name.strip()}] {body}"
    img_prefix = "<|vision_start|><|image_pad|><|vision_end|>" * max(0, int(image_count))
    think_prefix = "<think>\n" if enable_thinking else "<think>\n\n</think>\n\n"
    return (
        f"<|im_start|>user\n<tool_response>\n{img_prefix}{body}\n</tool_response>"
        f"<|im_end|>\n<|im_start|>assistant\n{think_prefix}"
    )


def _build_inkling_system_parts(
    *,
    reasoning_effort: str | float | int | None,
    system_prompt: str | None,
    tool_declarations: Sequence[Mapping[str, Any]] | None,
) -> list[str]:
    effort_str = normalize_inkling_wire_effort(reasoning_effort)
    parts = [
        f"{INKLING_SYSTEM_MARKER}{INKLING_TEXT_MARKER}Thinking effort level: {effort_str}"
        f"{INKLING_END_MESSAGE_TOKEN}"
    ]
    tool_block = format_inkling_tool_declarations(tool_declarations)
    if tool_block:
        parts.append(tool_block)
    if system_prompt is not None:
        if not isinstance(system_prompt, str):
            raise ValueError(
                f"system_prompt must be a string or None, got {type(system_prompt).__name__}"
            )
        if system_prompt:
            parts.append(
                f"{INKLING_SYSTEM_MARKER}{INKLING_TEXT_MARKER}{system_prompt}"
                f"{INKLING_END_MESSAGE_TOKEN}"
            )
    return parts


def build_inkling_vllm_prompt(
    user_prompt: str,
    *,
    reasoning_effort: str | float | int | None = "0.2",
    include_image: bool = True,
    prefill_direct_text: bool = False,
    system_prompt: str | None = None,
    tool_declarations: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    """Build a raw vLLM prompt string without a seed ``<|unused_200054|>`` placeholder."""
    parts = _build_inkling_system_parts(
        reasoning_effort=reasoning_effort,
        system_prompt=system_prompt,
        tool_declarations=tool_declarations,
    )
    if include_image:
        parts.append(f"{INKLING_USER_MARKER}{INKLING_IMAGE_MARKER}{INKLING_END_MESSAGE_TOKEN}")
    parts.append(
        f"{INKLING_USER_MARKER}{INKLING_TEXT_MARKER}{user_prompt}{INKLING_END_MESSAGE_TOKEN}"
    )
    if prefill_direct_text:
        parts.append(f"{INKLING_MODEL_MARKER}{INKLING_TEXT_MARKER}")
    return "".join(parts)


def build_inkling_hf_prompt(
    user_prompt: str,
    *,
    reasoning_effort: str | float | int | None = "0.2",
    include_image: bool = True,
    prefill_direct_text: bool = False,
    system_prompt: str | None = None,
    tool_declarations: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    """Build the HF ``Inkling2Processor`` prompt string matching ``chat_template.jinja``."""
    parts = _build_inkling_system_parts(
        reasoning_effort=reasoning_effort,
        system_prompt=system_prompt,
        tool_declarations=tool_declarations,
    )
    if include_image:
        parts.append(
            f"{INKLING_USER_MARKER}{INKLING_IMAGE_MARKER}{INKLING_IMAGE_PAD_TOKEN}"
            f"{INKLING_END_MESSAGE_TOKEN}"
        )
    parts.append(
        f"{INKLING_USER_MARKER}{INKLING_TEXT_MARKER}{user_prompt}{INKLING_END_MESSAGE_TOKEN}"
    )
    if prefill_direct_text:
        parts.append(f"{INKLING_MODEL_MARKER}{INKLING_TEXT_MARKER}")
    return "".join(parts)


def _is_native_tool_turn(turn: Mapping[str, Any]) -> bool:
    return turn.get("tool_call") is not None or turn.get("tool_result") is not None


def _render_inkling_history_turn(
    turn: Mapping[str, Any],
    *,
    include_image_pad: bool,
) -> tuple[str, str | None]:
    extra_img: str | None = None
    turn_parts: list[str] = []

    if _is_native_tool_turn(turn):
        tool_call = turn.get("tool_call")
        tool_result = turn.get("tool_result")
        if tool_call is None:
            raise ValueError("Native tool history turn requires 'tool_call'")
        if tool_result is None:
            raise ValueError("Native tool history turn requires 'tool_result'")
        thinking = turn.get("thinking")
        if thinking is not None and not isinstance(thinking, str):
            raise ValueError(
                f"History turn 'thinking' must be a string or None, got {type(thinking).__name__}"
            )
        explicit_name = turn.get("tool_name")
        if explicit_name is not None and (
            not isinstance(explicit_name, str) or not explicit_name.strip()
        ):
            raise ValueError("History turn 'tool_name' must be a non-empty string when provided")

        parsed_name: str | None = None
        if isinstance(tool_call, Mapping):
            call_name = tool_call.get("name") or explicit_name
            if not isinstance(call_name, str) or not call_name.strip():
                raise ValueError(
                    "Native tool history turn requires 'tool_call.name' or 'tool_name'"
                )
            parsed_name = call_name.strip()
            call_args = tool_call["args"] if "args" in tool_call else tool_call.get("arguments", {})
            turn_parts.append(
                format_inkling_tool_call(
                    parsed_name,
                    call_args,
                    thinking=thinking,
                    include_end_sampling=True,
                )
            )
        elif isinstance(tool_call, str):
            has_native_markers = any(
                marker in tool_call
                for marker in (
                    INKLING_MODEL_MARKER,
                    INKLING_INVOKE_TOOL_JSON_MARKER,
                    INKLING_INVOKE_TOOL_TEXT_MARKER,
                )
            )
            if has_native_markers:
                parsed = parse_inkling_tool_call(tool_call)
                parsed_name = parsed.name if parsed is not None else None
                rendered_call = tool_call
                if thinking and INKLING_THINKING_MARKER not in rendered_call:
                    rendered_call = (
                        f"{INKLING_MODEL_MARKER}{INKLING_THINKING_MARKER}{thinking}"
                        f"{INKLING_END_MESSAGE_TOKEN}{rendered_call}"
                    )
                if not rendered_call.endswith(INKLING_END_SAMPLING_TOKEN):
                    rendered_call = rendered_call + INKLING_END_SAMPLING_TOKEN
                turn_parts.append(rendered_call)
            else:
                if not explicit_name:
                    raise ValueError(
                        "String 'tool_call' without native markers requires 'tool_name'"
                    )
                parsed_name = explicit_name.strip()
                turn_parts.append(
                    format_inkling_tool_call(
                        parsed_name,
                        tool_call,
                        thinking=thinking,
                        include_end_sampling=True,
                    )
                )
        else:
            raise ValueError(
                f"History turn 'tool_call' must be a dict or string, got {type(tool_call).__name__}"
            )

        result_name = explicit_name.strip() if explicit_name else parsed_name
        if not result_name:
            raise ValueError(
                "Native tool history turn requires a tool name via 'tool_name' or 'tool_call'"
            )
        turn_parts.append(
            format_inkling_tool_result(
                result_name,
                tool_result,
                is_error=bool(turn.get("tool_error", False)),
            )
        )
        fb_img = turn.get("feedback_image")
        if fb_img:
            if include_image_pad:
                turn_parts.append(
                    f"{INKLING_USER_MARKER}{INKLING_IMAGE_MARKER}{INKLING_IMAGE_PAD_TOKEN}"
                    f"{INKLING_END_MESSAGE_TOKEN}"
                )
            else:
                turn_parts.append(
                    f"{INKLING_USER_MARKER}{INKLING_IMAGE_MARKER}{INKLING_END_MESSAGE_TOKEN}"
                )
            extra_img = str(fb_img)
        fb_text = turn.get("feedback_text")
        if fb_text is not None and str(fb_text):
            turn_parts.append(
                f"{INKLING_USER_MARKER}{INKLING_TEXT_MARKER}{fb_text}{INKLING_END_MESSAGE_TOKEN}"
            )
        return "".join(turn_parts), extra_img

    reply = history_clean_text(turn)
    turn_parts.append(
        f"{INKLING_MODEL_MARKER}{INKLING_TEXT_MARKER}{reply}"
        f"{INKLING_END_MESSAGE_TOKEN}{INKLING_END_SAMPLING_TOKEN}"
    )
    fb_img = turn.get("feedback_image")
    if fb_img:
        if include_image_pad:
            turn_parts.append(
                f"{INKLING_USER_MARKER}{INKLING_IMAGE_MARKER}{INKLING_IMAGE_PAD_TOKEN}"
                f"{INKLING_END_MESSAGE_TOKEN}"
            )
        else:
            turn_parts.append(
                f"{INKLING_USER_MARKER}{INKLING_IMAGE_MARKER}{INKLING_END_MESSAGE_TOKEN}"
            )
        extra_img = str(fb_img)
    fb_text = str(turn["feedback_text"])
    turn_parts.append(
        f"{INKLING_USER_MARKER}{INKLING_TEXT_MARKER}{fb_text}{INKLING_END_MESSAGE_TOKEN}"
    )
    return "".join(turn_parts), extra_img


def build_inkling_multiturn_vllm_prompt(
    initial_prompt: str,
    history: Sequence[Mapping[str, Any]] = (),
    *,
    reasoning_effort: str | float | int | None = "0.2",
    include_initial_image: bool = True,
    system_prompt: str | None = None,
    tool_declarations: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[str, list[str]]:
    """Build a dynamic visual-pad multi-turn vLLM prompt and extra image paths."""
    parts = [
        build_inkling_vllm_prompt(
            initial_prompt,
            reasoning_effort=reasoning_effort,
            include_image=include_initial_image,
            prefill_direct_text=False,
            system_prompt=system_prompt,
            tool_declarations=tool_declarations,
        )
    ]
    extra_images: list[str] = []
    for turn in history:
        chunk, fb_img = _render_inkling_history_turn(turn, include_image_pad=False)
        parts.append(chunk)
        if fb_img is not None:
            extra_images.append(fb_img)

    rendered = "".join(parts)
    if INKLING_IMAGE_PAD_TOKEN in rendered:
        raise ValueError(
            "Internal invariant violated: vLLM multi-turn prompt must never contain "
            f"{INKLING_IMAGE_PAD_TOKEN!r}"
        )
    return rendered, extra_images


def build_inkling_multiturn_hf_prompt(
    initial_prompt: str,
    history: Sequence[Mapping[str, Any]] = (),
    *,
    reasoning_effort: str | float | int | None = "0.2",
    include_initial_image: bool = True,
    system_prompt: str | None = None,
    tool_declarations: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[str, list[str]]:
    """Build the matching HF ``Inkling2Processor`` multi-turn prompt string."""
    parts = [
        build_inkling_hf_prompt(
            initial_prompt,
            reasoning_effort=reasoning_effort,
            include_image=include_initial_image,
            prefill_direct_text=False,
            system_prompt=system_prompt,
            tool_declarations=tool_declarations,
        )
    ]
    extra_images: list[str] = []
    for turn in history:
        chunk, fb_img = _render_inkling_history_turn(turn, include_image_pad=True)
        parts.append(chunk)
        if fb_img is not None:
            extra_images.append(fb_img)
    return "".join(parts), extra_images


@dataclass(frozen=True)
class ParsedThinkingTrace:
    """Structured parse of a model completion containing optional thinking blocks."""

    raw_text: str
    thinking_blocks: tuple[str, ...]
    text_blocks: tuple[str, ...]
    thinking_text: str
    final_text: str
    code: str = ""
    has_thinking: bool = False
    has_content_text: bool = False
    ended_cleanly: bool = False
    truncated_in_thinking: bool = False


def extract_code_block(text: str, *, languages: Sequence[str] | None = None) -> str:
    """Extract the last fenced code block (optionally matching ``languages``), else raw text."""
    if languages is None:
        matches = _ANY_CODE_FENCE_RE.findall(text)
    elif languages:
        escaped = "|".join(re.escape(lang) for lang in languages)
        pattern = re.compile(rf"```(?:{escaped})?\s*\n(.*?)```", re.DOTALL)
        matches = pattern.findall(text)
    else:
        pattern = re.compile(r"```\s*\n(.*?)```", re.DOTALL)
        matches = pattern.findall(text)
    if matches:
        return matches[-1].strip()
    return text.strip()


def extract_python_code(text: str) -> str:
    """Extract Python code from a model text block (fenced or raw)."""
    return extract_code_block(text, languages=("python", "py"))


def strip_inkling_wire_markers(
    text: str,
    *,
    extra_markers: Iterable[str] = (),
) -> str:
    """Remove all Inkling wire markers (plus ``extra_markers``) to a fixed point."""
    markers = tuple(m for m in (*INKLING_WIRE_MARKERS, *extra_markers) if m)
    cleaned = text
    while True:
        prev = cleaned
        for marker in markers:
            if marker in cleaned:
                cleaned = cleaned.replace(marker, "")
        if cleaned == prev:
            return cleaned


def parse_inkling_thinking_trace(
    raw_text: str,
    *,
    prefilled_text: bool = False,
    finish_reason: str | None = None,
) -> ParsedThinkingTrace:
    """Parse Inkling typed content blocks deterministically."""
    state = "text" if prefilled_text else "idle"
    last_phase: str | None = "text" if prefilled_text else None
    buf: list[str] = []
    thinking_blocks: list[str] = []
    text_blocks: list[str] = []
    saw_end_sampling = False
    saw_thinking_marker = False
    saw_text_marker = prefilled_text

    def flush() -> None:
        nonlocal buf
        chunk = "".join(buf)
        buf = []
        if state == "thinking":
            thinking_blocks.append(chunk.strip())
        elif state == "text":
            text_blocks.append(chunk.strip())

    for part in _TOKEN_BLOCK_RE.split(raw_text):
        if not part:
            continue
        if part == INKLING_MODEL_MARKER:
            flush()
            state = "header"
        elif part == INKLING_THINKING_MARKER:
            flush()
            state = "thinking"
            last_phase = "thinking"
            saw_thinking_marker = True
        elif part == INKLING_TEXT_MARKER:
            flush()
            state = "text"
            last_phase = "text"
            saw_text_marker = True
        elif part in (
            INKLING_INVOKE_TOOL_JSON_MARKER,
            INKLING_INVOKE_TOOL_TEXT_MARKER,
            INKLING_TOOL_ERROR_MARKER,
        ):
            flush()
            state = "other"
            last_phase = "other"
        elif part == INKLING_END_MESSAGE_TOKEN:
            flush()
            state = "idle"
        elif part == INKLING_END_SAMPLING_TOKEN:
            flush()
            state = "done"
            saw_end_sampling = True
            break
        else:
            if state in ("thinking", "text"):
                buf.append(part)
            elif state == "idle" and not saw_thinking_marker and not saw_text_marker:
                buf.append(part)

    if buf:
        if state == "thinking":
            thinking_blocks.append("".join(buf).strip())
        elif state == "text":
            text_blocks.append("".join(buf).strip())
        elif state == "idle":
            cleaned = _SPECIAL_TOKEN_RE.sub("", "".join(buf)).strip()
            if cleaned:
                text_blocks.append(cleaned)
                last_phase = "text"

    truncated_in_thinking = state == "thinking" or last_phase == "thinking"
    thinking_text = "\n\n".join(b for b in thinking_blocks if b)
    if truncated_in_thinking:
        return ParsedThinkingTrace(
            raw_text=raw_text,
            thinking_blocks=tuple(thinking_blocks),
            text_blocks=(),
            thinking_text=thinking_text,
            final_text="",
            code="",
            has_thinking=saw_thinking_marker,
            has_content_text=False,
            ended_cleanly=False,
            truncated_in_thinking=True,
        )

    final_text = text_blocks[-1] if text_blocks else ""
    code = extract_code_block(final_text, languages=("python", "py")) if final_text else ""
    ended_cleanly = (
        finish_reason != "length"
        and (saw_end_sampling or finish_reason == "stop")
        and bool(final_text)
    )
    return ParsedThinkingTrace(
        raw_text=raw_text,
        thinking_blocks=tuple(thinking_blocks),
        text_blocks=tuple(text_blocks),
        thinking_text=thinking_text,
        final_text=final_text,
        code=code,
        has_thinking=saw_thinking_marker,
        has_content_text=saw_text_marker,
        ended_cleanly=ended_cleanly,
        truncated_in_thinking=False,
    )


def extract_inkling_response(raw_text: str) -> dict[str, Any]:
    """Parse direct or thinking-mode Inkling completions without losing thinking boundaries."""
    prefilled_text = INKLING_TEXT_MARKER not in raw_text and INKLING_THINKING_MARKER not in raw_text
    parsed = parse_inkling_thinking_trace(raw_text, prefilled_text=prefilled_text)
    return {
        "text": parsed.final_text,
        "thinking": parsed.thinking_text if parsed.has_thinking else None,
        "truncated_in_thinking": parsed.truncated_in_thinking,
    }


def validate_inkling_vision_budget(config: Any, *, vision: bool, max_length: int) -> dict[str, Any]:
    """Validate sequence budget for Inkling vision runs where min_pixels/max_pixels are ignored."""
    if not (vision and is_inkling_model(config)):
        return {"image_pixel_budget_ignored": False}
    if max_length <= INKLING_MIN_VISION_MAX_LENGTH:
        raise ValueError(
            "Inkling-2-Mini vision processing ignores min_pixels/max_pixels and produces "
            f"{INKLING_MIN_VISION_VISUAL_TOKENS}+ visual tokens per image; "
            f"--max-length={max_length} must be > {INKLING_MIN_VISION_MAX_LENGTH} "
            "(recommended >= 8192 for direct mode, >= 10240 for thinking traces)"
        )
    return {
        "image_pixel_budget_ignored": True,
        "min_expected_visual_tokens": INKLING_MIN_VISION_VISUAL_TOKENS,
    }


def remap_inkling_lora_key(key: str) -> str:
    """Remap one HF PEFT Inkling LoRA tensor key to vLLM's Inkling2Loop naming."""
    if not isinstance(key, str) or not key:
        raise ValueError("LoRA tensor key must be a nonempty string")
    lower = key.lower()
    if "visual" in lower or "vision" in lower:
        raise ValueError(f"Vision LoRA key is not permitted in language adapter remap: {key!r}")
    if ".model.language_model." not in key:
        raise ValueError(f"Expected HF Inkling language_model prefix in LoRA key: {key!r}")

    matched_pattern: str | None = None
    matched_replacement: str | None = None
    for hf_pattern, (vllm_pattern, _target_name) in INKLING_HF_TO_VLLM_PROJECTION_MAP.items():
        if hf_pattern in key:
            if matched_pattern is not None:
                raise ValueError(f"Ambiguous Inkling projection pattern in LoRA key: {key!r}")
            matched_pattern = hf_pattern
            matched_replacement = vllm_pattern
    if matched_pattern is None or matched_replacement is None:
        raise ValueError(
            f"Unsupported Inkling HF LoRA projection key (expected one of q/k/v/o/gate): {key!r}"
        )
    return key.replace(".model.language_model.", ".model.llm.").replace(
        matched_pattern, matched_replacement
    )


def _vllm_target_from_vllm_key(key: str) -> str:
    for target in VLLM_INKLING_TARGET_ORDER:
        if f".attn.{target}." in key:
            return target
    raise ValueError(f"Unrecognized vLLM Inkling LoRA key: {key!r}")


def remap_inkling_target_modules(target_modules: Sequence[str] | str) -> list[str]:
    """Map HF Inkling target_modules list/string to deduplicated ordered vLLM target names."""
    if isinstance(target_modules, str):
        items = [target_modules]
    elif isinstance(target_modules, Sequence):
        items = list(target_modules)
    else:
        raise ValueError("adapter_config.json target_modules must be a sequence or string")
    if not items:
        raise ValueError("adapter_config.json target_modules cannot be empty")
    found: set[str] = set()
    for item in items:
        if not isinstance(item, str) or not item:
            raise ValueError(f"Invalid target_modules entry: {item!r}")
        lower = item.lower()
        if "visual" in lower or "vision" in lower:
            raise ValueError(f"Vision target_modules entry is not permitted: {item!r}")
        if item in _VLLM_INKLING_TARGET_SET:
            found.add(item)
            continue
        if item in INKLING_PEFT_MINIMIZED_TARGET_TO_VLLM_TARGET:
            found.add(INKLING_PEFT_MINIMIZED_TARGET_TO_VLLM_TARGET[item])
            continue
        mapped = None
        for suffix, vllm_name in INKLING_HF_SUFFIX_TO_VLLM_TARGET.items():
            if item.endswith(suffix) or item == suffix.lstrip("."):
                mapped = vllm_name
                break
        if mapped is None:
            raise ValueError(f"Unsupported Inkling HF target_modules entry: {item!r}")
        found.add(mapped)
    return [name for name in VLLM_INKLING_TARGET_ORDER if name in found]


def remap_inkling_state_dict(weights: Mapping[str, Any]) -> dict[str, Any]:
    """Remap an in-memory HF Inkling LoRA state dict to vLLM keys, verifying no collisions."""
    if not weights:
        raise ValueError("Cannot remap an empty LoRA state dict")
    remapped: dict[str, Any] = {}
    for key, value in weights.items():
        new_key = remap_inkling_lora_key(key)
        if new_key in remapped:
            raise ValueError(f"Remapped vLLM LoRA key collision: {new_key!r}")
        remapped[new_key] = value
    if len(remapped) != len(weights):
        raise RuntimeError("Remapped state dict tensor count does not match source tensor count")
    return remapped


def _parse_safetensors_bytes(raw: bytes) -> tuple[dict[str, Any], dict[str, str] | None, bytes]:
    if len(raw) < 8:
        raise ValueError("Invalid safetensors file: shorter than 8-byte header length prefix")
    header_len = struct.unpack("<Q", raw[:8])[0]
    if header_len == 0 or 8 + header_len > len(raw):
        raise ValueError("Invalid safetensors header length")
    try:
        header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid safetensors UTF-8 JSON header") from exc
    if not isinstance(header, dict):
        raise ValueError("Safetensors header must be a JSON object")

    metadata = header.get("__metadata__")
    if metadata is not None:
        if not isinstance(metadata, dict) or any(
            not isinstance(k, str) or not isinstance(v, str) for k, v in metadata.items()
        ):
            raise ValueError("Safetensors __metadata__ must be a string-to-string mapping")

    payload = raw[8 + header_len :]
    payload_len = len(payload)
    tensors: dict[str, Any] = {}
    spans: list[tuple[int, int, str]] = []
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid safetensors tensor descriptor for {name!r}")
        dtype = entry.get("dtype")
        shape = entry.get("shape")
        offsets = entry.get("data_offsets")
        if (
            not isinstance(dtype, str)
            or not isinstance(shape, list)
            or any(type(dim) is not int or dim < 0 for dim in shape)
            or not isinstance(offsets, list)
            or len(offsets) != 2
            or any(type(pos) is not int for pos in offsets)
        ):
            raise ValueError(f"Malformed safetensors entry for {name!r}")
        start, end = offsets
        if not (0 <= start <= end <= payload_len):
            raise ValueError(f"Out-of-bounds safetensors data_offsets for {name!r}")
        tensors[name] = entry
        spans.append((start, end, name))

    if not tensors:
        raise ValueError("Safetensors file contains zero tensors")
    spans.sort(key=lambda item: (item[0], item[1]))
    prev_end = 0
    for start, end, name in spans:
        if start < prev_end:
            raise ValueError(f"Overlapping safetensors data_offsets at {name!r}")
        prev_end = max(prev_end, end)
    return tensors, metadata, payload


def _encode_safetensors_bytes(
    tensors: Mapping[str, Any], metadata: Mapping[str, str] | None, payload: bytes
) -> bytes:
    header: dict[str, Any] = {}
    if metadata is not None:
        header["__metadata__"] = dict(metadata)
    for name in sorted(tensors):
        header[name] = tensors[name]
    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad
    return struct.pack("<Q", len(header_bytes)) + header_bytes + payload


def remap_safetensors_bytes(raw: bytes) -> tuple[bytes, dict[str, Any]]:
    """Re-key a safetensors payload from HF Inkling to vLLM with bit-identical tensor bytes."""
    tensors, metadata, payload = _parse_safetensors_bytes(raw)
    remapped = remap_inkling_state_dict(tensors)
    targets_present = {_vllm_target_from_vllm_key(vllm_key) for vllm_key in remapped}
    ordered_targets = [name for name in VLLM_INKLING_TARGET_ORDER if name in targets_present]
    output_bytes = _encode_safetensors_bytes(remapped, metadata, payload)
    info = {
        "tensor_count": len(remapped),
        "payload_bytes": len(payload),
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
        "vllm_target_modules": ordered_targets,
    }
    return output_bytes, info


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def remap_hf_lora_to_vllm(
    hf_dir: Path | str,
    vllm_dir: Path | str,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Export a vLLM-ready Inkling LoRA copy alongside a verified manifest."""
    source_dir = Path(hf_dir)
    dest_dir = Path(vllm_dir)
    weights_path = source_dir / "adapter_model.safetensors"
    config_path = source_dir / "adapter_config.json"
    if not weights_path.is_file() or not config_path.is_file():
        raise FileNotFoundError(
            f"Expected adapter_model.safetensors and adapter_config.json in {source_dir}"
        )
    if (dest_dir.exists() or dest_dir.is_symlink()) and not overwrite:
        raise FileExistsError(
            f"vLLM adapter destination already exists: {dest_dir}; pass overwrite=True to replace"
        )

    source_weights_bytes = weights_path.read_bytes()
    source_config_bytes = config_path.read_bytes()
    cfg = json.loads(source_config_bytes.decode("utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError("adapter_config.json must contain a JSON object")

    vllm_weights_bytes, remap_info = remap_safetensors_bytes(source_weights_bytes)
    expected_targets = remap_info["vllm_target_modules"]
    if "target_modules" in cfg and cfg["target_modules"] is not None:
        config_targets = remap_inkling_target_modules(cfg["target_modules"])
        if set(config_targets) != set(expected_targets):
            raise ValueError(
                "adapter_config.json target_modules disagrees with tensor keys in "
                f"adapter_model.safetensors: config={config_targets}, weights={expected_targets}"
            )
    vllm_cfg = dict(cfg)
    vllm_cfg["target_modules"] = expected_targets
    vllm_config_bytes = (json.dumps(vllm_cfg, indent=2, sort_keys=True) + "\n").encode("utf-8")

    manifest = {
        "schema_version": _REMAP_MANIFEST_SCHEMA,
        "format": _REMAP_FORMAT,
        "tensor_count": remap_info["tensor_count"],
        "payload_bytes": remap_info["payload_bytes"],
        "payload_sha256": remap_info["payload_sha256"],
        "target_modules": expected_targets,
        "source_files": {
            "adapter_model.safetensors": {
                "bytes": len(source_weights_bytes),
                "sha256": _sha256_bytes(source_weights_bytes),
            },
            "adapter_config.json": {
                "bytes": len(source_config_bytes),
                "sha256": _sha256_bytes(source_config_bytes),
            },
        },
        "output_files": {
            "adapter_model.safetensors": {
                "bytes": len(vllm_weights_bytes),
                "sha256": _sha256_bytes(vllm_weights_bytes),
            },
            "adapter_config.json": {
                "bytes": len(vllm_config_bytes),
                "sha256": _sha256_bytes(vllm_config_bytes),
            },
        },
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")

    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f".{dest_dir.name}.tmp-", dir=dest_dir.parent))
    try:
        (tmp_dir / "adapter_model.safetensors").write_bytes(vllm_weights_bytes)
        (tmp_dir / "adapter_config.json").write_bytes(vllm_config_bytes)
        (tmp_dir / "remap_manifest.json").write_bytes(manifest_bytes)
        if dest_dir.exists() or dest_dir.is_symlink():
            if not overwrite:
                raise FileExistsError(f"vLLM adapter destination already exists: {dest_dir}")
            if dest_dir.is_symlink() or dest_dir.is_file():
                dest_dir.unlink()
            else:
                shutil.rmtree(dest_dir)
        os.rename(tmp_dir, dest_dir)
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
    return {
        **manifest,
        "manifest_sha256": _sha256_bytes(manifest_bytes),
        "vllm_dir": str(dest_dir),
    }


def verify_vllm_adapter_remap(
    vllm_dir: Path | str,
    *,
    expected_hf_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Verify a remapped vLLM Inkling adapter against its manifest and optional HF source."""
    root = Path(vllm_dir)
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Remapped vLLM adapter must be a real directory: {root}")
    manifest_path = root / "remap_manifest.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise ValueError(f"Missing remap_manifest.json in {root}")
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != _REMAP_MANIFEST_SCHEMA
        or manifest.get("format") != _REMAP_FORMAT
    ):
        raise ValueError("Unsupported or malformed vLLM remap manifest")

    output_files = manifest.get("output_files")
    expected_members = {"adapter_model.safetensors", "adapter_config.json"}
    if not isinstance(output_files, dict) or set(output_files) != expected_members:
        raise ValueError(
            "Manifest output_files must cover adapter_model.safetensors and adapter_config.json"
        )

    raw_files: dict[str, bytes] = {}
    for name in sorted(expected_members):
        path = root / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing or non-regular remapped adapter file: {name}")
        data = path.read_bytes()
        entry = output_files[name]
        if (
            not isinstance(entry, dict)
            or len(data) != entry.get("bytes")
            or _sha256_bytes(data) != entry.get("sha256")
        ):
            raise ValueError(f"Remapped adapter integrity mismatch for {name}")
        raw_files[name] = data

    tensors, _metadata, payload = _parse_safetensors_bytes(raw_files["adapter_model.safetensors"])
    if len(tensors) != manifest.get("tensor_count"):
        raise ValueError("Remapped adapter tensor count disagrees with manifest")
    if len(payload) != manifest.get("payload_bytes") or _sha256_bytes(payload) != manifest.get(
        "payload_sha256"
    ):
        raise ValueError("Remapped adapter tensor payload digest disagrees with manifest")

    found_targets: set[str] = set()
    for key in tensors:
        lower = key.lower()
        if ".model.language_model." in key or ".model.llm." not in key:
            raise ValueError(f"Unexpected non-vLLM key in remapped adapter: {key!r}")
        if "visual" in lower or "vision" in lower:
            raise ValueError(f"Unexpected vision key in remapped adapter: {key!r}")
        found_targets.add(_vllm_target_from_vllm_key(key))

    cfg = json.loads(raw_files["adapter_config.json"].decode("utf-8"))
    ordered_found = [name for name in VLLM_INKLING_TARGET_ORDER if name in found_targets]
    if (
        cfg.get("target_modules") != ordered_found
        or manifest.get("target_modules") != ordered_found
    ):
        raise ValueError("Remapped adapter target_modules disagrees with serialized tensor keys")

    if expected_hf_dir is not None:
        hf_root = Path(expected_hf_dir)
        source_files = manifest.get("source_files", {})
        for name in sorted(expected_members):
            src_data = (hf_root / name).read_bytes()
            entry = source_files.get(name, {})
            if len(src_data) != entry.get("bytes") or _sha256_bytes(src_data) != entry.get(
                "sha256"
            ):
                raise ValueError(f"Source HF adapter {name} disagrees with remap manifest")
        src_tensors, _src_meta, src_payload = _parse_safetensors_bytes(
            (hf_root / "adapter_model.safetensors").read_bytes()
        )
        if len(src_tensors) != len(tensors):
            raise ValueError("HF and vLLM adapter tensor counts differ")
        if _sha256_bytes(src_payload) != _sha256_bytes(payload):
            raise ValueError("HF and vLLM adapter raw tensor payloads differ")
        expected_vllm_keys = {remap_inkling_lora_key(key) for key in src_tensors}
        if expected_vllm_keys != set(tensors):
            raise ValueError("HF remapped key set does not match vLLM adapter keys")

    return {
        "verified": True,
        "tensor_count": len(tensors),
        "target_modules": ordered_found,
        "payload_sha256": manifest["payload_sha256"],
        "manifest_sha256": _sha256_bytes(manifest_bytes),
    }
