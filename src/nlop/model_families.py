"""Multi-model family adapters, LoRA/vLLM export, thinking parsers, and processor helpers.

Supports single-node frontier MoE and dense post-training across:
  - ``inkling2_loop`` (Inkling-2-Mini, 24L looped 3x -> 48 visits, 128E/8)
  - ``qwen3_5``       (Qwen3.5-0.8B/2B/4B/9B & Qwen3.8-27B, dense GDN+FA)
  - ``qwen3_5_moe``   (Qwen3.6-35B-A3B, 40L sparse MoE GDN+FA, 256E/8, softmax R3)
  - ``qwen4_moe``     (Qwen4-35B-A3B, 40L GDN+QSA w/ indexer + PLE, 256E/8+1, softmax R3)
  - ``glm5_next``     (GLM-5.3-Flash, 45L = 3 dense + 42 MoE, 288E/8, KDA+MLA)
  - ``inkling2``      (Inkling-2-Small, 48L = 40L NVFP4 + 8L MXFP8, 384E/8)

This module uses ONLY the Python standard library at import time; ``torch``,
``transformers``, ``peft``, ``numpy``, ``PIL``, ``safetensors``, ``wandb``, and
``vllm`` are never imported at module import time.
"""

from __future__ import annotations

import enum
import hashlib
import inspect
import json
import os
import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from nlop.inkling import (
    INKLING_END_MESSAGE_TOKEN,
    INKLING_END_SAMPLING_TOKEN,
    INKLING_EOS_TOKEN_ID,
    INKLING_IMAGE_MARKER,
    INKLING_IMAGE_MARKER_ID,
    INKLING_IMAGE_PAD_ID,
    INKLING_IMAGE_PAD_TOKEN,
    INKLING_USER_MARKER,
    ParsedThinkingTrace,
    ParsedToolCall,
    _config_attr,
    _parse_safetensors_bytes,
    _sha256_bytes,
    build_inkling_hf_prompt,
    build_inkling_multiturn_vllm_prompt,
    build_inkling_vllm_prompt,
    extract_code_block,
    format_inkling_tool_result,
    format_qwen4_tool_call,
    format_qwen4_tool_result,
    format_qwen35_tool_result,
    history_clean_text,
    is_thinking_enabled,
    normalize_inkling_wire_effort,
    normalize_reasoning_effort,
    parse_glm5_tool_call,
    parse_glm5_tool_calls,
    parse_inkling_thinking_trace,
    parse_inkling_tool_call,
    parse_inkling_tool_calls,
    parse_qwen4_tool_call,
    parse_qwen4_tool_calls,
    remap_hf_lora_to_vllm,
    render_chat_prompt,
    render_sft_pair,
    verify_vllm_adapter_remap,
)
from nlop.inkling import (
    TRUNCATED_HISTORY_PLACEHOLDER as TRUNCATED_HISTORY_PLACEHOLDER,
)
from nlop.inkling import (
    build_inkling_multiturn_hf_prompt as build_inkling_multiturn_hf_prompt,
)
from nlop.inkling import (
    extract_python_code as extract_python_code,
)

MODEL_FAMILIES: tuple[str, ...] = (
    "auto",
    "inkling2_loop",
    "qwen3_5",
    "qwen3_5_moe",
    "qwen4_moe",
    "glm5_next",
    "inkling2",
)
CONCRETE_MODEL_FAMILIES: tuple[str, ...] = (
    "inkling2_loop",
    "qwen3_5",
    "qwen3_5_moe",
    "qwen4_moe",
    "glm5_next",
    "inkling2",
)

FP8_MODES: tuple[str, ...] = ("auto", "dequantize", "native")
IMAGE_RESOLUTION_MODES: tuple[str, ...] = ("native", "budget")

DEFAULT_NATIVE_SHORTEST_EDGE = 65536
DEFAULT_NATIVE_LONGEST_EDGE = 16777216
DEFAULT_BUDGET_SHORTEST_EDGE = 4 * 28 * 28

INKLING_VLLM_EXPORT_FORMAT = "vllm-inkling2-loop-lora-v1"
NATIVE_VLLM_EXPORT_FORMAT = "vllm-native-hf-peft-v1"
_EXPORT_MANIFEST_SCHEMA = 1

INKLING_STOP_TOKEN_IDS: tuple[int, ...] = (INKLING_EOS_TOKEN_ID,)
QWEN35_STOP_TOKEN_IDS: tuple[int, ...] = (248046, 248044)  # <|im_end|>, <|endoftext|>
QWEN4_STOP_TOKEN_IDS: tuple[int, ...] = (248046, 248044)  # <|im_end|>, <|endoftext|>
GLM5_STOP_TOKEN_IDS: tuple[int, ...] = (154820, 154827, 154829)  # <|endoftext|>, <|user|>, <|obs|>

QWEN35_VISION_START_TOKEN_ID = 248053  # <|vision_start|>
QWEN35_VISION_END_TOKEN_ID = 248054  # <|vision_end|>
QWEN35_IMAGE_PAD_TOKEN_ID = 248056  # <|image_pad|>

QWEN4_VISION_START_TOKEN_ID = 248053  # <|vision_start|>
QWEN4_VISION_END_TOKEN_ID = 248054  # <|vision_end|>
QWEN4_IMAGE_PAD_TOKEN_ID = 248056  # <|image_pad|>
QWEN4_VIDEO_PAD_TOKEN_ID = 248057  # <|video_pad|>
QWEN4_TOOL_CALL_OPEN_TOKEN_ID = 248058  # <tool_call>
QWEN4_TOOL_CALL_CLOSE_TOKEN_ID = 248059  # </tool_call>
QWEN4_TOOL_RESPONSE_OPEN_TOKEN_ID = 248066  # <tool_response>
QWEN4_TOOL_RESPONSE_CLOSE_TOKEN_ID = 248067  # </tool_response>
QWEN4_THINK_OPEN_TOKEN_ID = 248068  # <think>
QWEN4_THINK_CLOSE_TOKEN_ID = 248069  # </think>
QWEN4_REASONING_EFFORTS: tuple[str, ...] = ("xhigh", "high", "low", "off")

XML_STOP_TOKEN_STRINGS: tuple[str, ...] = (
    "<|im_end|>",
    "<|endoftext|>",
    "<|user|>",
    "<|observation|>",
)

_history_clean_code = history_clean_text

_EXTRA_EXPORT_VERIFIERS: dict[str, Callable[..., dict[str, Any]]] = {}


def register_vllm_export_verifier(
    format_name: str, verifier: Callable[..., dict[str, Any]]
) -> None:
    """Register an extension verifier for custom vLLM export manifest formats."""
    if not isinstance(format_name, str) or not format_name.strip():
        raise ValueError("format_name must be a non-empty string")
    if not callable(verifier):
        raise ValueError("verifier must be callable")
    _EXTRA_EXPORT_VERIFIERS[format_name] = verifier


# ---------------------------------------------------------------------------
# MoE routing layouts (looped, uniform, and hybrid dense+MoE)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MoERoutingLayout:
    """Decoder-layer MoE execution layout for looped and non-looped MoE checkpoints."""

    num_hidden_layers: int = 24
    core_start: int = 6
    core_end: int = 18
    num_passes: int = 3
    num_experts: int = 128
    num_experts_per_tok: int = 8
    moe_layer_ids: tuple[int, ...] | None = None
    nvfp4_layer_ids: tuple[int, ...] = tuple(range(0, 20))
    mxfp8_layer_ids: tuple[int, ...] = tuple(range(20, 24))

    def __post_init__(self) -> None:
        if self.num_hidden_layers <= 0:
            raise ValueError("num_hidden_layers must be positive")
        if self.num_passes < 1:
            raise ValueError("num_passes must be >= 1")
        if (
            self.num_passes > 1
            and not 0 < self.core_start < self.core_end <= self.num_hidden_layers
        ):
            raise ValueError("loop core bounds must satisfy 0 < core_start < core_end <= layers")
        if self.num_experts <= 0 or not 0 < self.num_experts_per_tok <= self.num_experts:
            raise ValueError("invalid MoE expert counts")
        if self.moe_layer_ids is not None:
            if not self.moe_layer_ids:
                raise ValueError("moe_layer_ids cannot be empty when specified")
            prev = -1
            for lid in self.moe_layer_ids:
                if type(lid) is not int or not 0 <= lid < self.num_hidden_layers:
                    raise ValueError(
                        f"moe_layer_ids entry {lid!r} out of range 0..{self.num_hidden_layers - 1}"
                    )
                if lid <= prev:
                    raise ValueError("moe_layer_ids must be strictly increasing without duplicates")
                prev = lid

    @property
    def core_len(self) -> int:
        if self.num_passes == 1:
            return 0
        return self.core_end - self.core_start

    @property
    def num_layer_visits(self) -> int:
        """Total decoder layer executions per token (48 for Inkling-2-Mini)."""
        return self.num_hidden_layers + (self.num_passes - 1) * self.core_len

    @property
    def effective_moe_layer_ids(self) -> tuple[int, ...]:
        """Ordered physical layer indices that contain an MoE router."""
        if self.moe_layer_ids is not None:
            return self.moe_layer_ids
        return tuple(range(self.num_hidden_layers))

    @property
    def num_moe_layers(self) -> int:
        """Number of physical MoE layers (matches HF ``CheckpointSafeR3.router_count``)."""
        return len(self.effective_moe_layer_ids)

    def moe_layer_index_map(self) -> dict[int, int]:
        """Map physical MoE ``layer_id`` -> 0-based HF router index."""
        return {layer_id: pos for pos, layer_id in enumerate(self.effective_moe_layer_ids)}

    def layer_visit_ids(self, layer_id: int) -> tuple[int, ...]:
        """Flat execution-order visit indices for ``layer_id``."""
        if not 0 <= layer_id < self.num_hidden_layers:
            raise ValueError(f"layer_id {layer_id} out of range 0..{self.num_hidden_layers - 1}")
        if self.num_passes == 1:
            return (layer_id,)
        if layer_id < self.core_start:
            return (layer_id,)
        if layer_id >= self.core_end:
            return (layer_id + (self.num_passes - 1) * self.core_len,)
        return tuple(layer_id + p * self.core_len for p in range(self.num_passes))

    def visit_to_layer_pass(self, visit_id: int) -> tuple[int, int]:
        """Inverse of ``layer_visit_ids``: flat visit index -> ``(layer_id, pass_idx)``."""
        if not 0 <= visit_id < self.num_layer_visits:
            raise ValueError(f"visit_id {visit_id} out of range 0..{self.num_layer_visits - 1}")
        if self.num_passes == 1:
            return visit_id, 0
        if visit_id < self.core_start:
            return visit_id, 0
        core_total = self.num_passes * self.core_len
        if visit_id < self.core_start + core_total:
            offset = visit_id - self.core_start
            return self.core_start + (offset % self.core_len), offset // self.core_len
        return self.core_end + (visit_id - self.core_start - core_total), 0

    def execution_schedule(self) -> list[tuple[int, int]]:
        """Ordered ``(layer_id, pass_idx)`` visits for one forward step."""
        return [self.visit_to_layer_pass(visit) for visit in range(self.num_layer_visits)]

    @property
    def routed_experts_dtype_name(self) -> str:
        return "uint8" if self.num_experts <= 256 else "uint16"

    @property
    def routed_experts_bytes_per_token(self) -> int:
        itemsize = 1 if self.num_experts <= 256 else 2
        return self.num_layer_visits * self.num_experts_per_tok * itemsize


InklingLoopLayout = MoERoutingLayout

INKLING2_MINI_LAYOUT = MoERoutingLayout()
INKLING2_SMALL_LAYOUT = MoERoutingLayout(
    num_hidden_layers=48,
    core_start=0,
    core_end=0,
    num_passes=1,
    num_experts=384,
    num_experts_per_tok=8,
    moe_layer_ids=None,
    nvfp4_layer_ids=tuple(range(0, 40)),
    mxfp8_layer_ids=tuple(range(40, 48)),
)
QWEN35_MOE_35B_LAYOUT = MoERoutingLayout(
    num_hidden_layers=40,
    core_start=0,
    core_end=0,
    num_passes=1,
    num_experts=256,
    num_experts_per_tok=8,
    moe_layer_ids=None,
    nvfp4_layer_ids=(),
    mxfp8_layer_ids=(),
)
QWEN4_MOE_35B_LAYOUT = MoERoutingLayout(
    num_hidden_layers=40,
    core_start=0,
    core_end=0,
    num_passes=1,
    num_experts=256,
    num_experts_per_tok=8,
    moe_layer_ids=None,
    nvfp4_layer_ids=(),
    mxfp8_layer_ids=(),
)
GLM5_FLASH_LAYOUT = MoERoutingLayout(
    num_hidden_layers=45,
    core_start=0,
    core_end=0,
    num_passes=1,
    num_experts=288,
    num_experts_per_tok=8,
    moe_layer_ids=tuple(range(3, 45)),
    nvfp4_layer_ids=(),
    mxfp8_layer_ids=(),
)


# ---------------------------------------------------------------------------
# XML <think>...</think> parser (Qwen3.5/3.6/3.8 & GLM-5.3)
# ---------------------------------------------------------------------------


def _strip_trailing_xml_stop_tokens(raw_text: str) -> tuple[str, bool]:
    text = raw_text
    saw_stop = False
    while True:
        stripped = text.rstrip()
        matched = False
        for token in XML_STOP_TOKEN_STRINGS:
            if stripped.endswith(token):
                text = stripped[: -len(token)]
                saw_stop = True
                matched = True
                break
        if not matched:
            break
    return text, saw_stop


def _extract_xml_thinking_segments(prefix: str, *, prefilled_open: bool) -> list[str]:
    segments: list[str] = []
    if "<think>" in prefix:
        parts = prefix.split("<think>")
        if prefilled_open and parts[0].strip():
            segments.append(parts[0].replace("</think>", "").strip())
        for chunk in parts[1:]:
            cleaned = chunk.replace("</think>", "").strip()
            if cleaned:
                segments.append(cleaned)
    else:
        cleaned = prefix.replace("</think>", "").strip()
        if cleaned:
            segments.append(cleaned)
    return segments


def parse_xml_think_trace(
    raw_text: str,
    *,
    prefilled_open: bool = True,
    finish_reason: str | None = None,
) -> ParsedThinkingTrace:
    """Parse ``<think>...</think>`` traces deterministically.

    Safety invariants:
      - If ``prefilled_open=True`` (the chat template ended with ``<think>``) and
        ``</think>`` is missing, returns ``truncated_in_thinking=True``, ``final_text=""``,
        and ``code=""`` so thinking prose is NEVER misrouted as the final completion.
      - If an explicit ``<think>`` opens without a matching closing ``</think>``
        (including a second unclosed ``<think>`` after an earlier block), also returns
        ``truncated_in_thinking=True``, ``final_text=""``, and ``code=""``.
      - Strips trailing ``<|im_end|>``, ``<|endoftext|>``, ``<|user|>``, and
        ``<|observation|>`` stop markers cleanly.
    """
    cleaned, saw_stop_token = _strip_trailing_xml_stop_tokens(raw_text)

    if "</think>" in cleaned:
        before_close, after_close = cleaned.rsplit("</think>", 1)
        if "<think>" in after_close:
            segments = _extract_xml_thinking_segments(before_close, prefilled_open=prefilled_open)
            trailing_thought = after_close.split("<think>", 1)[1].strip()
            if trailing_thought:
                segments.append(trailing_thought)
            thinking_text = "\n\n".join(segments)
            return ParsedThinkingTrace(
                raw_text=raw_text,
                thinking_blocks=tuple(segments),
                text_blocks=(),
                thinking_text=thinking_text,
                final_text="",
                code="",
                has_thinking=True,
                has_content_text=False,
                ended_cleanly=False,
                truncated_in_thinking=True,
            )

        segments = _extract_xml_thinking_segments(before_close, prefilled_open=prefilled_open)
        thinking_text = "\n\n".join(segments)
        final_text = after_close.strip()
        text_blocks = (final_text,) if final_text else ()
        code = extract_code_block(final_text, languages=("python", "py")) if final_text else ""
        has_thinking = bool(segments) or ("<think>" in before_close)
        has_content_text = bool(final_text)
        ended_cleanly = (
            finish_reason != "length"
            and (saw_stop_token or finish_reason == "stop")
            and has_content_text
        )
        return ParsedThinkingTrace(
            raw_text=raw_text,
            thinking_blocks=tuple(segments),
            text_blocks=text_blocks,
            thinking_text=thinking_text,
            final_text=final_text,
            code=code,
            has_thinking=has_thinking,
            has_content_text=has_content_text,
            ended_cleanly=ended_cleanly,
            truncated_in_thinking=False,
        )

    if prefilled_open or "<think>" in cleaned:
        if "<think>" in cleaned:
            thought = cleaned.split("<think>", 1)[1].strip()
        else:
            thought = cleaned.strip()
        thinking_blocks = (thought,) if thought else ()
        return ParsedThinkingTrace(
            raw_text=raw_text,
            thinking_blocks=thinking_blocks,
            text_blocks=(),
            thinking_text=thought,
            final_text="",
            code="",
            has_thinking=True,
            has_content_text=False,
            ended_cleanly=False,
            truncated_in_thinking=True,
        )

    final_text = cleaned.strip()
    text_blocks = (final_text,) if final_text else ()
    code = extract_code_block(final_text, languages=("python", "py")) if final_text else ""
    has_content_text = bool(final_text)
    ended_cleanly = (
        finish_reason != "length"
        and (saw_stop_token or finish_reason == "stop")
        and has_content_text
    )
    return ParsedThinkingTrace(
        raw_text=raw_text,
        thinking_blocks=(),
        text_blocks=text_blocks,
        thinking_text="",
        final_text=final_text,
        code=code,
        has_thinking=False,
        has_content_text=has_content_text,
        ended_cleanly=ended_cleanly,
        truncated_in_thinking=False,
    )


# ---------------------------------------------------------------------------
# Chat template capability inspection & thinking-kwarg normalization
# ---------------------------------------------------------------------------


def _extract_chat_template_text(processor_or_template: Any) -> str | None:
    if processor_or_template is None:
        return None
    if isinstance(processor_or_template, str):
        return processor_or_template
    if isinstance(processor_or_template, Mapping):
        for key in ("default", "chat_template"):
            val = processor_or_template.get(key)
            if isinstance(val, str):
                return val
        joined = "\n".join(v for v in processor_or_template.values() if isinstance(v, str))
        return joined or None
    for attr in ("chat_template",):
        val = getattr(processor_or_template, attr, None)
        if isinstance(val, str):
            return val
        if isinstance(val, Mapping):
            extracted = _extract_chat_template_text(val)
            if extracted:
                return extracted
    tok = getattr(processor_or_template, "tokenizer", None)
    if tok is not None and tok is not processor_or_template:
        return _extract_chat_template_text(tok)
    return None


def is_native_qwen4_processor(processor_or_tokenizer: Any) -> bool:
    """Return True when ``processor_or_tokenizer`` implements Qwen4's native chat encoder API."""
    if processor_or_tokenizer is None:
        return False
    cls_name = type(processor_or_tokenizer).__name__
    if cls_name in ("Qwen4VLProcessor", "Qwen4Tokenizer"):
        return True
    tok = getattr(processor_or_tokenizer, "tokenizer", None)
    if tok is not None and type(tok).__name__ == "Qwen4Tokenizer":
        return True
    if callable(getattr(processor_or_tokenizer, "tokenize_segment", None)):
        return True
    if tok is not None and callable(getattr(tok, "tokenize_segment", None)):
        return True
    if callable(getattr(processor_or_tokenizer, "normalize_messages", None)) and callable(
        getattr(processor_or_tokenizer, "apply_chat_template", None)
    ):
        return True
    return False


def inspect_chat_template_capabilities(processor_or_template: Any) -> dict[str, bool]:
    """Detect whether a chat template or native encoder accepts thinking / effort kwargs."""
    if is_native_qwen4_processor(processor_or_template):
        return {
            "known": True,
            "accepts_reasoning_effort": True,
            "accepts_enable_thinking": True,
            "accepts_preserve_thinking": True,
        }
    text = _extract_chat_template_text(processor_or_template)
    if text is None:
        return {
            "known": False,
            "accepts_reasoning_effort": False,
            "accepts_enable_thinking": False,
            "accepts_preserve_thinking": False,
        }
    return {
        "known": True,
        "accepts_reasoning_effort": "reasoning_effort" in text,
        "accepts_enable_thinking": "enable_thinking" in text,
        "accepts_preserve_thinking": "preserve_thinking" in text,
    }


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


# ---------------------------------------------------------------------------
# Pure-stdlib fallback prompt builders for Qwen3.5 & GLM-5
# ---------------------------------------------------------------------------


def build_qwen35_prompt(
    user_prompt: str,
    *,
    enable_thinking: bool = True,
    include_image: bool = True,
) -> str:
    """Build Qwen3.5/3.6/3.8 single-turn prompt matching official ChatML + ``<think>`` template."""
    img_prefix = "<|vision_start|><|image_pad|><|vision_end|>" if include_image else ""
    think_suffix = "<think>\n" if enable_thinking else "<think>\n\n</think>\n\n"
    return (
        f"<|im_start|>user\n{img_prefix}{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n{think_suffix}"
    )


def build_qwen35_multiturn_prompt(
    initial_prompt: str,
    history: Sequence[Mapping[str, Any]] = (),
    *,
    enable_thinking: bool = True,
    include_initial_image: bool = True,
) -> tuple[str, list[str]]:
    """Build Qwen3.5/3.6/3.8 multi-turn prompt with clean ``preserve_thinking=False`` history."""
    img_prefix = "<|vision_start|><|image_pad|><|vision_end|>" if include_initial_image else ""
    parts = [f"<|im_start|>user\n{img_prefix}{initial_prompt}<|im_end|>\n"]
    extra_images: list[str] = []
    for turn in history:
        reply = history_clean_text(turn)
        parts.append(f"<|im_start|>assistant\n{reply}<|im_end|>\n")
        fb_img = turn.get("feedback_image")
        fb_prefix = ""
        if fb_img:
            fb_prefix = "<|vision_start|><|image_pad|><|vision_end|>"
            extra_images.append(str(fb_img))
        fb_text = str(turn["feedback_text"])
        parts.append(f"<|im_start|>user\n{fb_prefix}{fb_text}<|im_end|>\n")
    think_suffix = "<think>\n" if enable_thinking else "<think>\n\n</think>\n\n"
    parts.append(f"<|im_start|>assistant\n{think_suffix}")
    return "".join(parts), extra_images


def build_qwen4_prompt(
    user_prompt: str,
    *,
    enable_thinking: bool = True,
    reasoning_effort: str | float | int | None = None,
    include_image: bool = True,
    image_count: int | None = None,
    system_prompt: str | None = None,
    tool_declarations: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    """Build Qwen4 single-turn prompt matching ``encoding_qwen4.py`` (tight ``<think>``)."""
    eff = normalize_qwen4_reasoning_effort(reasoning_effort, enable_thinking=enable_thinking)
    think_on = eff != "off" if eff is not None else bool(enable_thinking)
    parts: list[str] = []
    if system_prompt or tool_declarations:
        sys_chunks: list[str] = []
        if system_prompt:
            sys_chunks.append(system_prompt)
        if tool_declarations:
            tools_lines = [
                "# Tools\n\n"
                "You may call one or more functions to assist with the user query.\n\n"
                "You are provided with function signatures within <tools></tools> XML tags:\n"
                "<tools>"
            ]
            for td in tool_declarations:
                tools_lines.append(json.dumps(dict(td), ensure_ascii=False))
            tools_lines.append("</tools>")
            sys_chunks.append("\n".join(tools_lines))
        parts.append("<|im_start|>system\n" + "\n\n".join(sys_chunks) + "<|im_end|>\n")
    n_imgs = int(image_count) if image_count is not None else (1 if include_image else 0)
    img_prefix = "<|vision_start|><|image_pad|><|vision_end|>" * max(0, n_imgs)
    think_suffix = "<think>" if think_on else "<think></think>"
    parts.append(
        f"<|im_start|>user\n{img_prefix}{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n{think_suffix}"
    )
    return "".join(parts)


def build_qwen4_multiturn_prompt(
    initial_prompt: str,
    history: Sequence[Mapping[str, Any]] = (),
    *,
    enable_thinking: bool = True,
    reasoning_effort: str | float | int | None = None,
    include_initial_image: bool = True,
    initial_image_count: int | None = None,
    system_prompt: str | None = None,
    tool_declarations: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[str, list[str]]:
    """Build Qwen4 multi-turn prompt supporting tool turns and visual tool observations."""
    eff = normalize_qwen4_reasoning_effort(reasoning_effort, enable_thinking=enable_thinking)
    think_on = eff != "off" if eff is not None else bool(enable_thinking)
    parts: list[str] = []
    if system_prompt or tool_declarations:
        sys_chunks: list[str] = []
        if system_prompt:
            sys_chunks.append(system_prompt)
        if tool_declarations:
            tools_lines = [
                "# Tools\n\n"
                "You may call one or more functions to assist with the user query.\n\n"
                "You are provided with function signatures within <tools></tools> XML tags:\n"
                "<tools>"
            ]
            for td in tool_declarations:
                tools_lines.append(json.dumps(dict(td), ensure_ascii=False))
            tools_lines.append("</tools>")
            sys_chunks.append("\n".join(tools_lines))
        parts.append("<|im_start|>system\n" + "\n\n".join(sys_chunks) + "<|im_end|>\n")
    n_imgs = (
        int(initial_image_count)
        if initial_image_count is not None
        else (1 if include_initial_image else 0)
    )
    img_prefix = "<|vision_start|><|image_pad|><|vision_end|>" * max(0, n_imgs)
    parts.append(f"<|im_start|>user\n{img_prefix}{initial_prompt}<|im_end|>\n")
    extra_images: list[str] = []
    for turn in history:
        is_tool = turn.get("tool_call") is not None or turn.get("tool_result") is not None
        if is_tool:
            tc = turn.get("tool_call")
            tr = turn.get("tool_result")
            thinking = turn.get("thinking")
            if isinstance(tc, Mapping):
                tc_name = str(tc.get("name") or turn.get("tool_name") or "tool")
                tc_args = tc["args"] if "args" in tc else tc.get("arguments", {})
                rendered_tc = format_qwen4_tool_call(tc_name, tc_args, thinking=thinking)
            else:
                rendered_tc = str(tc or "")
                if thinking and "<think>" not in rendered_tc:
                    rendered_tc = f"<think>{thinking}</think>{rendered_tc}"
            if "<think>" not in rendered_tc:
                rendered_tc = f"<think></think>{rendered_tc}"
            parts.append(f"<|im_start|>assistant\n{rendered_tc}<|im_end|>\n")
            fb_img = turn.get("feedback_image")
            fb_img_prefix = ""
            if fb_img:
                fb_img_prefix = "<|vision_start|><|image_pad|><|vision_end|>"
                extra_images.append(str(fb_img))
            tr_body = tr if isinstance(tr, str) else json.dumps(tr, ensure_ascii=False)
            parts.append(f"<|im_start|>tool\n{fb_img_prefix}{tr_body}\n<|im_end|>\n")
            fb_text = turn.get("feedback_text")
            if fb_text is not None and str(fb_text):
                parts.append(f"<|im_start|>user\n{fb_text}<|im_end|>\n")
        else:
            reply = history_clean_text(turn)
            parts.append(f"<|im_start|>assistant\n<think></think>{reply}<|im_end|>\n")
            fb_img = turn.get("feedback_image")
            fb_prefix = ""
            if fb_img:
                fb_prefix = "<|vision_start|><|image_pad|><|vision_end|>"
                extra_images.append(str(fb_img))
            fb_text = str(turn["feedback_text"])
            parts.append(f"<|im_start|>user\n{fb_prefix}{fb_text}<|im_end|>\n")
    think_suffix = "<think>" if think_on else "<think></think>"
    parts.append(f"<|im_start|>assistant\n{think_suffix}")
    return "".join(parts), extra_images


def _format_glm5_system_header(
    system_prompt: str | None,
    tool_declarations: Sequence[Mapping[str, Any]] | None,
) -> str:
    if not system_prompt and not tool_declarations:
        return ""
    sys_chunks: list[str] = []
    if system_prompt:
        sys_chunks.append(system_prompt)
    if tool_declarations:
        tools_lines = [
            "# Tools\n\n"
            "You may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            "<tools>"
        ]
        for td in tool_declarations:
            tools_lines.append(json.dumps(dict(td), ensure_ascii=False))
        tools_lines.append("</tools>")
        sys_chunks.append("\n".join(tools_lines))
    return "<|system|>\n" + "\n\n".join(sys_chunks)


def build_glm5_prompt(
    user_prompt: str,
    *,
    enable_thinking: bool = True,
    include_image: bool = True,
    system_prompt: str | None = None,
    tool_declarations: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    """Build GLM-5.3 single-turn prompt matching GLM chat template conventions."""
    sys_header = _format_glm5_system_header(system_prompt, tool_declarations)
    img_prefix = "<|begin_of_image|><|image|><|end_of_image|>" if include_image else ""
    think_suffix = "<think>\n" if enable_thinking else "<think></think>\n"
    return (
        f"[gMASK]<sop>{sys_header}<|user|>\n{img_prefix}{user_prompt}<|assistant|>\n{think_suffix}"
    )


def _format_glm5_tool_call_xml(name: str, args: Any) -> str:
    if isinstance(args, Mapping):
        items = args.items()
    else:
        items = ()
    parts = [f"<tool_call>{name}"]
    for k, v in items:
        v_text = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
        parts.append(f"<arg_key>{k}</arg_key><arg_value>{v_text}</arg_value>")
    parts.append("</tool_call>")
    return "".join(parts)


def build_glm5_multiturn_prompt(
    initial_prompt: str,
    history: Sequence[Mapping[str, Any]] = (),
    *,
    enable_thinking: bool = True,
    include_initial_image: bool = True,
    system_prompt: str | None = None,
    tool_declarations: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[str, list[str]]:
    """Build GLM-5.3 multi-turn prompt with clean assistant history."""
    sys_header = _format_glm5_system_header(system_prompt, tool_declarations)
    img_prefix = "<|begin_of_image|><|image|><|end_of_image|>" if include_initial_image else ""
    parts = [f"[gMASK]<sop>{sys_header}<|user|>\n{img_prefix}{initial_prompt}"]
    extra_images: list[str] = []
    for turn in history:
        is_tool = turn.get("tool_call") is not None or turn.get("tool_result") is not None
        if is_tool:
            tc = turn.get("tool_call")
            tr = turn.get("tool_result")
            thinking = turn.get("thinking")
            if isinstance(tc, Mapping):
                tc_name = str(tc.get("name") or turn.get("tool_name") or "tool")
                tc_args = tc["args"] if "args" in tc else tc.get("arguments", {})
                rendered_tc = _format_glm5_tool_call_xml(tc_name, tc_args)
            else:
                rendered_tc = str(tc or "")
            if thinking and "<think>" not in rendered_tc:
                rendered_tc = f"<think>\n{thinking}\n</think>\n{rendered_tc}"
            elif "<think>" not in rendered_tc:
                rendered_tc = f"<think></think>\n{rendered_tc}"
            parts.append(f"<|assistant|>\n{rendered_tc}")
            fb_img = turn.get("feedback_image")
            fb_img_prefix = ""
            if fb_img:
                fb_img_prefix = "<|begin_of_image|><|image|><|end_of_image|>"
                extra_images.append(str(fb_img))
            tr_body = tr if isinstance(tr, str) else json.dumps(tr, ensure_ascii=False)
            parts.append(
                f"<|observation|><tool_response>\n{fb_img_prefix}{tr_body}\n</tool_response>"
            )
            fb_text = turn.get("feedback_text")
            if fb_text is not None and str(fb_text):
                parts.append(f"<|user|>\n{fb_text}")
        else:
            reply = history_clean_text(turn)
            parts.append(f"<|assistant|>\n{reply}")
            fb_img = turn.get("feedback_image")
            fb_prefix = ""
            if fb_img:
                fb_prefix = "<|begin_of_image|><|image|><|end_of_image|>"
                extra_images.append(str(fb_img))
            fb_text = str(turn["feedback_text"])
            parts.append(f"<|user|>\n{fb_prefix}{fb_text}")
    think_suffix = "<think>\n" if enable_thinking else "<think></think>\n"
    parts.append(f"<|assistant|>\n{think_suffix}")
    return "".join(parts), extra_images


# ---------------------------------------------------------------------------
# Frozen ModelFamilyAdapter protocol & concrete registry
# ---------------------------------------------------------------------------


@runtime_checkable
class ModelFamilyProtocol(Protocol):
    """Protocol implemented by all frozen model-family adapters."""

    @property
    def name(self) -> str: ...

    @property
    def family_name(self) -> str: ...

    @property
    def model_types(self) -> tuple[str, ...]: ...

    @property
    def default_lora_preset(self) -> str: ...

    @property
    def default_attn_implementation(self) -> str: ...

    @property
    def is_moe(self) -> bool: ...

    @property
    def is_inkling(self) -> bool: ...

    @property
    def requires_vllm_key_remap(self) -> bool: ...

    @property
    def stop_token_ids(self) -> tuple[int, ...]: ...

    @property
    def router_class_names(self) -> tuple[str, ...]: ...

    @property
    def r3_scoring_func(self) -> Literal["sigmoid", "softmax"]: ...

    @property
    def r3_cast_weights_to_logits_dtype(self) -> bool: ...

    @property
    def r3_norm_topk_prob(self) -> bool: ...

    @property
    def moe_layout(self) -> MoERoutingLayout | None: ...

    def build_moe_layout(self, config: Any | None = None) -> MoERoutingLayout | None: ...

    def render_chat_prompt(
        self,
        processor: Any,
        prompt_messages: list[dict[str, Any]],
        *,
        reasoning_effort: str | float | int | None = None,
        enable_thinking: bool | None = None,
        raw_completion: bool = False,
        preserve_thinking: bool | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> str: ...

    def render_sft_pair(
        self,
        processor: Any,
        prompt_messages: list[dict[str, Any]],
        target_text: str,
        *,
        reasoning_effort: str | float | int | None = None,
        enable_thinking: bool | None = None,
        raw_completion: bool = False,
        preserve_thinking: bool | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> tuple[str, str]: ...

    def build_hf_prompt_for_rl(
        self,
        processor: Any,
        user_prompt: str,
        include_image: bool = True,
        *,
        reasoning_effort: str | float | int | None = "0.2",
        enable_thinking: bool | None = None,
    ) -> tuple[str, str]: ...

    def parse_thinking_trace(
        self,
        raw_text: str,
        *,
        enable_thinking: bool | None = None,
        prefilled_open: bool | None = None,
        prefilled_text: bool = False,
        finish_reason: str | None = None,
    ) -> ParsedThinkingTrace: ...

    def export_vllm_adapter(
        self,
        hf_dir: Path | str,
        vllm_dir: Path | str,
        *,
        overwrite: bool = False,
        allow_vision_lora: bool = False,
    ) -> dict[str, Any]: ...

    def verify_vllm_adapter_export(
        self,
        vllm_dir: Path | str,
        *,
        expected_hf_dir: Path | str | None = None,
        allow_vision_lora: bool | None = None,
    ) -> dict[str, Any]: ...

    def parse_tool_calls(
        self,
        raw_text: str,
        *,
        prefilled_open_think: bool = False,
    ) -> list[ParsedToolCall]: ...

    def parse_tool_call(
        self,
        raw_text: str,
        *,
        prefilled_open_think: bool = False,
    ) -> ParsedToolCall | None: ...

    def format_tool_response(
        self,
        tool_name: str,
        tool_result: Any,
        *,
        is_error: bool = False,
        image_count: int = 0,
        enable_thinking: bool = True,
        include_image_pad: bool = False,
    ) -> str: ...


def _extract_first_int(cfg: Any, names: Sequence[str], default: int) -> int:
    for name in names:
        val = _config_attr(cfg, name)
        if isinstance(val, int) and not isinstance(val, bool):
            return val
    return default


@dataclass(frozen=True)
class ModelFamilyAdapter:
    """Immutable per-family descriptor and dispatch adapter for VLM SFT, RL, and eval."""

    name: str
    model_types: tuple[str, ...]
    default_lora_preset: str
    default_attn_implementation: str
    is_moe: bool
    is_inkling: bool
    requires_vllm_key_remap: bool
    stop_token_ids: tuple[int, ...]
    raw_completion_eos_token: str
    thinking_style: Literal["inkling", "xml_think"]
    prefills_open_think_tag: bool
    router_class_names: tuple[str, ...]
    r3_scoring_func: Literal["sigmoid", "softmax"] = "sigmoid"
    r3_cast_weights_to_logits_dtype: bool = False
    r3_norm_topk_prob: bool = True
    default_moe_layout: MoERoutingLayout | None = None
    image_marker_token_id: int | None = None
    image_pad_token_id: int | None = None
    image_end_token_id: int | None = None
    video_pad_token_id: int | None = None
    min_image_pads: int = 4
    max_image_pads: int = 16384
    supports_preserve_thinking: bool = False
    default_trust_remote_code: bool = False
    reasoning_efforts: tuple[str, ...] = ()

    @property
    def family_name(self) -> str:
        return self.name

    @property
    def moe_layout(self) -> MoERoutingLayout | None:
        return self.default_moe_layout

    def build_moe_layout(self, config: Any | None = None) -> MoERoutingLayout | None:
        """Build the ``MoERoutingLayout`` matching this family and optional HF config."""
        if not self.is_moe:
            return None
        if config is None:
            return self.default_moe_layout
        text_cfg = _config_attr(config, "text_config")
        cfg = text_cfg if text_cfg is not None else config
        base = self.default_moe_layout or INKLING2_MINI_LAYOUT

        num_layers = _extract_first_int(cfg, ("num_hidden_layers",), base.num_hidden_layers)
        num_experts = _extract_first_int(
            cfg, ("num_experts", "n_routed_experts", "num_local_experts"), base.num_experts
        )
        top_k = _extract_first_int(cfg, ("num_experts_per_tok", "top_k"), base.num_experts_per_tok)

        if self.name == "inkling2_loop":
            core_start = _extract_first_int(cfg, ("core_start", "loop_start"), base.core_start)
            core_end = _extract_first_int(cfg, ("core_end", "loop_end"), base.core_end)
            num_passes = _extract_first_int(cfg, ("num_passes", "num_loop_passes"), base.num_passes)
            return MoERoutingLayout(
                num_hidden_layers=num_layers,
                core_start=core_start,
                core_end=core_end,
                num_passes=num_passes,
                num_experts=num_experts,
                num_experts_per_tok=top_k,
                moe_layer_ids=base.moe_layer_ids,
                nvfp4_layer_ids=base.nvfp4_layer_ids,
                mxfp8_layer_ids=base.mxfp8_layer_ids,
            )

        first_k_dense = _extract_first_int(cfg, ("first_k_dense_replace",), -1)
        sparse_step = _extract_first_int(cfg, ("decoder_sparse_step",), 1)
        mlp_only = _config_attr(cfg, "mlp_only_layers")
        has_mlp_only = isinstance(mlp_only, Sequence) and not isinstance(mlp_only, (str, bytes))
        has_explicit_dense_spec = (
            (has_mlp_only and bool(mlp_only)) or first_k_dense >= 0 or sparse_step > 1
        )
        if has_explicit_dense_spec:
            excluded: set[int] = set()
            if first_k_dense > 0:
                excluded.update(range(min(first_k_dense, num_layers)))
            if has_mlp_only:
                excluded.update(int(x) for x in mlp_only)
            if sparse_step > 1:
                excluded.update(i for i in range(num_layers) if (i + 1) % sparse_step != 0)
            if excluded:
                moe_ids: tuple[int, ...] | None = tuple(
                    i for i in range(num_layers) if i not in excluded
                )
            else:
                moe_ids = None
        else:
            if base.moe_layer_ids is not None and num_layers == base.num_hidden_layers:
                moe_ids = base.moe_layer_ids
            else:
                moe_ids = None

        preserve_quant_layers = num_layers == base.num_hidden_layers
        return MoERoutingLayout(
            num_hidden_layers=num_layers,
            core_start=0,
            core_end=0,
            num_passes=1,
            num_experts=num_experts,
            num_experts_per_tok=top_k,
            moe_layer_ids=moe_ids,
            nvfp4_layer_ids=base.nvfp4_layer_ids if preserve_quant_layers else (),
            mxfp8_layer_ids=base.mxfp8_layer_ids if preserve_quant_layers else (),
        )

    def parse_thinking_trace(
        self,
        raw_text: str,
        *,
        enable_thinking: bool | None = None,
        prefilled_open: bool | None = None,
        prefilled_text: bool = False,
        finish_reason: str | None = None,
    ) -> ParsedThinkingTrace:
        """Parse thinking & final completion deterministically using this family's format."""
        if self.thinking_style == "inkling":
            return parse_inkling_thinking_trace(
                raw_text, prefilled_text=prefilled_text, finish_reason=finish_reason
            )
        if prefilled_open is None:
            if enable_thinking is None:
                eff_prefilled = self.prefills_open_think_tag
            else:
                eff_prefilled = bool(enable_thinking) and self.prefills_open_think_tag
        else:
            eff_prefilled = bool(prefilled_open)
        return parse_xml_think_trace(
            raw_text, prefilled_open=eff_prefilled, finish_reason=finish_reason
        )

    def normalize_thinking_kwargs(
        self,
        *,
        processor: Any | None = None,
        chat_template: Any | None = None,
        reasoning_effort: str | float | int | None = None,
        enable_thinking: bool | None = None,
        preserve_thinking: bool | None = None,
    ) -> dict[str, Any]:
        """Normalize per-family chat-template thinking kwargs without Jinja TypeErrors."""
        return normalize_family_thinking_kwargs(
            self,
            processor=processor,
            chat_template=chat_template,
            reasoning_effort=reasoning_effort,
            enable_thinking=enable_thinking,
            preserve_thinking=preserve_thinking,
        )

    def resolve_enable_thinking(
        self,
        *,
        reasoning_effort: str | float | int | None = None,
        enable_thinking: bool | None = None,
    ) -> bool:
        """Resolve effective boolean thinking toggle for prompt builders and parsers."""
        if enable_thinking is not None:
            return bool(enable_thinking)
        if reasoning_effort is not None:
            if self.name == "qwen4_moe":
                eff = normalize_qwen4_reasoning_effort(reasoning_effort)
                return eff != "off"
            if isinstance(reasoning_effort, str) and reasoning_effort.strip().lower() == "off":
                return False
            return is_thinking_enabled(reasoning_effort, is_inkling=self.is_inkling)
        return True

    def parse_tool_calls(
        self,
        raw_text: str,
        *,
        prefilled_open_think: bool = False,
    ) -> list[ParsedToolCall]:
        """Parse native tool calls from a raw model completion for this family."""
        if self.is_inkling:
            return parse_inkling_tool_calls(raw_text)
        if self.name.startswith("glm5"):
            return parse_glm5_tool_calls(raw_text, prefilled_open_think=prefilled_open_think)
        return parse_qwen4_tool_calls(raw_text, prefilled_open_think=prefilled_open_think)

    def parse_tool_call(
        self,
        raw_text: str,
        *,
        prefilled_open_think: bool = False,
    ) -> ParsedToolCall | None:
        """Return the first native tool call in ``raw_text`` for this family, or ``None``."""
        if self.is_inkling:
            return parse_inkling_tool_call(raw_text)
        if self.name.startswith("glm5"):
            return parse_glm5_tool_call(raw_text, prefilled_open_think=prefilled_open_think)
        return parse_qwen4_tool_call(raw_text, prefilled_open_think=prefilled_open_think)

    def format_tool_response(
        self,
        tool_name: str,
        tool_result: Any,
        *,
        is_error: bool = False,
        image_count: int = 0,
        enable_thinking: bool = True,
        include_image_pad: bool = False,
    ) -> str:
        """Format a tool observation turn (with optional visual placeholders) for this family."""
        n_imgs = max(0, int(image_count))
        if self.is_inkling:
            obs = format_inkling_tool_result(tool_name, tool_result, is_error=is_error)
            if n_imgs > 0:
                img_tok = (
                    f"{INKLING_USER_MARKER}{INKLING_IMAGE_MARKER}{INKLING_IMAGE_PAD_TOKEN}"
                    f"{INKLING_END_MESSAGE_TOKEN}"
                    if include_image_pad
                    else f"{INKLING_USER_MARKER}{INKLING_IMAGE_MARKER}{INKLING_END_MESSAGE_TOKEN}"
                )
                obs = obs + (img_tok * n_imgs)
            return obs
        if self.name.startswith("glm5"):
            body = tool_result if isinstance(tool_result, str) else json.dumps(tool_result)
            if is_error and not body.startswith("[tool_error"):
                body = f"[tool_error:{tool_name.strip()}] {body}"
            img_prefix = "<|begin_of_image|><|image|><|end_of_image|>" * n_imgs
            think_prefix = "<think>\n" if enable_thinking else "<think></think>\n"
            return (
                f"<|observation|><tool_response>\n{img_prefix}{body}\n</tool_response>\n"
                f"<|assistant|>\n{think_prefix}"
            )
        if self.name in ("qwen3_5", "qwen3_5_moe"):
            return format_qwen35_tool_result(
                tool_name,
                tool_result,
                is_error=is_error,
                image_count=n_imgs,
                enable_thinking=enable_thinking,
            )
        return format_qwen4_tool_result(
            tool_name,
            tool_result,
            is_error=is_error,
            image_count=n_imgs,
            enable_thinking=enable_thinking,
            legacy_wrapper=(self.name != "qwen4_moe"),
        )

    def build_vllm_prompt(
        self,
        user_prompt: str,
        *,
        reasoning_effort: str | float | int | None = "0.2",
        enable_thinking: bool | None = None,
        include_image: bool = True,
        image_count: int | None = None,
        prefill_direct_text: bool = False,
        system_prompt: str | None = None,
        tool_declarations: Sequence[Mapping[str, Any]] | None = None,
    ) -> str:
        """Build a raw single-turn vLLM prompt string for this model family."""
        if self.is_inkling:
            eff = resolve_inkling_effort(reasoning_effort, enable_thinking=enable_thinking)
            return build_inkling_vllm_prompt(
                user_prompt,
                reasoning_effort=eff,
                include_image=include_image,
                prefill_direct_text=prefill_direct_text,
                system_prompt=system_prompt,
                tool_declarations=tool_declarations,
            )
        think_on = self.resolve_enable_thinking(
            reasoning_effort=reasoning_effort, enable_thinking=enable_thinking
        )
        if self.name == "qwen4_moe":
            return build_qwen4_prompt(
                user_prompt,
                enable_thinking=think_on,
                reasoning_effort=reasoning_effort,
                include_image=include_image,
                image_count=image_count,
                system_prompt=system_prompt,
                tool_declarations=tool_declarations,
            )
        if self.name == "glm5_next":
            return build_glm5_prompt(
                user_prompt,
                enable_thinking=think_on,
                include_image=include_image,
                system_prompt=system_prompt,
                tool_declarations=tool_declarations,
            )
        return build_qwen35_prompt(
            user_prompt, enable_thinking=think_on, include_image=include_image
        )

    def build_multiturn_vllm_prompt(
        self,
        initial_prompt: str,
        history: Sequence[Mapping[str, Any]] = (),
        *,
        reasoning_effort: str | float | int | None = "0.2",
        enable_thinking: bool | None = None,
        include_initial_image: bool = True,
        initial_image_count: int | None = None,
        system_prompt: str | None = None,
        tool_declarations: Sequence[Mapping[str, Any]] | None = None,
    ) -> tuple[str, list[str]]:
        """Build a raw multi-turn vLLM prompt string + extra image paths for this family."""
        if self.is_inkling:
            eff = resolve_inkling_effort(reasoning_effort, enable_thinking=enable_thinking)
            return build_inkling_multiturn_vllm_prompt(
                initial_prompt,
                history,
                reasoning_effort=eff,
                include_initial_image=include_initial_image,
                system_prompt=system_prompt,
                tool_declarations=tool_declarations,
            )

        think_on = self.resolve_enable_thinking(
            reasoning_effort=reasoning_effort, enable_thinking=enable_thinking
        )
        if self.name == "qwen4_moe":
            return build_qwen4_multiturn_prompt(
                initial_prompt,
                history,
                enable_thinking=think_on,
                reasoning_effort=reasoning_effort,
                include_initial_image=include_initial_image,
                initial_image_count=initial_image_count,
                system_prompt=system_prompt,
                tool_declarations=tool_declarations,
            )
        if self.name == "glm5_next":
            return build_glm5_multiturn_prompt(
                initial_prompt,
                history,
                enable_thinking=think_on,
                include_initial_image=include_initial_image,
                system_prompt=system_prompt,
                tool_declarations=tool_declarations,
            )
        return build_qwen35_multiturn_prompt(
            initial_prompt,
            history,
            enable_thinking=think_on,
            include_initial_image=include_initial_image,
        )

    def resolve_raw_completion_eos(self, processor: Any | None = None) -> str:
        """Return the EOS token string to append when supervising raw completions."""
        if self.name == "glm5_next" and processor is not None:
            for candidate in (
                getattr(processor, "eos_token", None),
                getattr(getattr(processor, "tokenizer", None), "eos_token", None),
            ):
                if isinstance(candidate, str) and candidate:
                    return candidate
        return self.raw_completion_eos_token

    def build_image_processor_kwargs(
        self,
        *,
        image_resolution: str = "native",
        max_image_pixels: int = 256 * 28 * 28,
    ) -> dict[str, Any]:
        """Return native ``size={"shortest_edge", "longest_edge"}`` kwargs for HF & vLLM."""
        return build_image_processor_kwargs(
            self, image_resolution=image_resolution, max_image_pixels=max_image_pixels
        )

    def render_chat_prompt(
        self,
        processor: Any,
        prompt_messages: list[dict[str, Any]],
        *,
        reasoning_effort: str | float | int | None = None,
        enable_thinking: bool | None = None,
        raw_completion: bool = False,
        preserve_thinking: bool | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> str:
        """Render a generation prompt via ``processor.apply_chat_template`` for this family."""
        return render_family_chat_prompt(
            self.name,
            processor,
            prompt_messages,
            reasoning_effort=reasoning_effort,
            enable_thinking=enable_thinking,
            raw_completion=raw_completion,
            preserve_thinking=preserve_thinking,
            tools=tools,
        )

    def render_sft_pair(
        self,
        processor: Any,
        prompt_messages: list[dict[str, Any]],
        target_text: str,
        *,
        reasoning_effort: str | float | int | None = None,
        enable_thinking: bool | None = None,
        raw_completion: bool = False,
        preserve_thinking: bool | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> tuple[str, str]:
        """Render ``(prompt_text, full_text)`` with strict prompt-prefix invariance & family EOS."""
        return render_family_sft_pair(
            self.name,
            processor,
            prompt_messages,
            target_text,
            reasoning_effort=reasoning_effort,
            enable_thinking=enable_thinking,
            raw_completion=raw_completion,
            preserve_thinking=preserve_thinking,
            tools=tools,
        )

    def build_hf_prompt_for_rl(
        self,
        processor: Any,
        user_prompt: str,
        include_image: bool = True,
        *,
        reasoning_effort: str | float | int | None = "0.2",
        enable_thinking: bool | None = None,
        system_prompt: str | None = None,
        tool_declarations: Sequence[Mapping[str, Any]] | None = None,
    ) -> tuple[str, str]:
        """Return ``(hf_prompt, vllm_prompt)`` for cross-engine token-aligned RL."""
        return build_family_hf_prompt_for_rl(
            self.name,
            processor=processor,
            user_prompt=user_prompt,
            include_image=include_image,
            reasoning_effort=reasoning_effort,
            enable_thinking=enable_thinking,
            system_prompt=system_prompt,
            tool_declarations=tool_declarations,
        )

    def export_vllm_adapter(
        self,
        hf_dir: Path | str,
        vllm_dir: Path | str,
        *,
        overwrite: bool = False,
        allow_vision_lora: bool = False,
    ) -> dict[str, Any]:
        """Export a vLLM-ready adapter copy with verified manifest for this family."""
        return export_vllm_adapter(
            hf_dir,
            vllm_dir,
            self.name,
            overwrite=overwrite,
            allow_vision_lora=allow_vision_lora,
        )

    def verify_vllm_adapter_export(
        self,
        vllm_dir: Path | str,
        *,
        expected_hf_dir: Path | str | None = None,
        allow_vision_lora: bool | None = None,
    ) -> dict[str, Any]:
        """Verify an exported vLLM adapter against this family."""
        return verify_vllm_adapter_export(
            vllm_dir,
            self.name,
            expected_hf_dir=expected_hf_dir,
            allow_vision_lora=allow_vision_lora,
        )


INKLING2_LOOP_ADAPTER = ModelFamilyAdapter(
    name="inkling2_loop",
    model_types=("inkling2_loop",),
    default_lora_preset="inkling-attn",
    default_attn_implementation="eager",
    is_moe=True,
    is_inkling=True,
    requires_vllm_key_remap=True,
    stop_token_ids=INKLING_STOP_TOKEN_IDS,
    raw_completion_eos_token=INKLING_END_SAMPLING_TOKEN,
    thinking_style="inkling",
    prefills_open_think_tag=False,
    router_class_names=("Inkling2LoopTopKRouter",),
    r3_scoring_func="sigmoid",
    r3_cast_weights_to_logits_dtype=False,
    r3_norm_topk_prob=True,
    default_moe_layout=INKLING2_MINI_LAYOUT,
    image_marker_token_id=INKLING_IMAGE_MARKER_ID,
    image_pad_token_id=INKLING_IMAGE_PAD_ID,
    image_end_token_id=None,
    min_image_pads=4,
    max_image_pads=1296,
    supports_preserve_thinking=False,
)

INKLING2_ADAPTER = ModelFamilyAdapter(
    name="inkling2",
    model_types=("inkling2", "inkling2_text"),
    default_lora_preset="inkling-attn",
    default_attn_implementation="eager",
    is_moe=True,
    is_inkling=True,
    requires_vllm_key_remap=True,
    stop_token_ids=INKLING_STOP_TOKEN_IDS,
    raw_completion_eos_token=INKLING_END_SAMPLING_TOKEN,
    thinking_style="inkling",
    prefills_open_think_tag=False,
    router_class_names=("Inkling2TopKRouter", "Inkling2LoopTopKRouter"),
    r3_scoring_func="sigmoid",
    r3_cast_weights_to_logits_dtype=False,
    r3_norm_topk_prob=True,
    default_moe_layout=INKLING2_SMALL_LAYOUT,
    image_marker_token_id=INKLING_IMAGE_MARKER_ID,
    image_pad_token_id=INKLING_IMAGE_PAD_ID,
    image_end_token_id=None,
    min_image_pads=4,
    max_image_pads=1296,
    supports_preserve_thinking=False,
)

QWEN35_ADAPTER = ModelFamilyAdapter(
    name="qwen3_5",
    model_types=("qwen3_5", "qwen3_5_text"),
    default_lora_preset="qwen35-attn-gdn",
    default_attn_implementation="sdpa",
    is_moe=False,
    is_inkling=False,
    requires_vllm_key_remap=False,
    stop_token_ids=QWEN35_STOP_TOKEN_IDS,
    raw_completion_eos_token="<|im_end|>",
    thinking_style="xml_think",
    prefills_open_think_tag=True,
    router_class_names=(),
    r3_scoring_func="softmax",
    r3_cast_weights_to_logits_dtype=True,
    r3_norm_topk_prob=True,
    default_moe_layout=None,
    image_marker_token_id=QWEN35_VISION_START_TOKEN_ID,
    image_pad_token_id=QWEN35_IMAGE_PAD_TOKEN_ID,
    image_end_token_id=QWEN35_VISION_END_TOKEN_ID,
    min_image_pads=4,
    max_image_pads=16384,
    supports_preserve_thinking=True,
)

QWEN35_MOE_ADAPTER = ModelFamilyAdapter(
    name="qwen3_5_moe",
    model_types=("qwen3_5_moe", "qwen3_5_moe_text"),
    default_lora_preset="qwen35-attn-gdn",
    default_attn_implementation="sdpa",
    is_moe=True,
    is_inkling=False,
    requires_vllm_key_remap=False,
    stop_token_ids=QWEN35_STOP_TOKEN_IDS,
    raw_completion_eos_token="<|im_end|>",
    thinking_style="xml_think",
    prefills_open_think_tag=True,
    router_class_names=("Qwen3_5MoeTopKRouter",),
    r3_scoring_func="softmax",
    r3_cast_weights_to_logits_dtype=True,
    r3_norm_topk_prob=True,
    default_moe_layout=QWEN35_MOE_35B_LAYOUT,
    image_marker_token_id=QWEN35_VISION_START_TOKEN_ID,
    image_pad_token_id=QWEN35_IMAGE_PAD_TOKEN_ID,
    image_end_token_id=QWEN35_VISION_END_TOKEN_ID,
    min_image_pads=4,
    max_image_pads=16384,
    supports_preserve_thinking=True,
)

QWEN4_MOE_ADAPTER = ModelFamilyAdapter(
    name="qwen4_moe",
    model_types=("qwen4_moe", "qwen4_moe_text"),
    default_lora_preset="qwen4-attn-gdn-indexer-shared",
    default_attn_implementation="sdpa",
    is_moe=True,
    is_inkling=False,
    requires_vllm_key_remap=False,
    stop_token_ids=QWEN4_STOP_TOKEN_IDS,
    raw_completion_eos_token="<|im_end|>",
    thinking_style="xml_think",
    prefills_open_think_tag=True,
    router_class_names=("Qwen4MoeTextTopKRouter",),
    r3_scoring_func="softmax",
    r3_cast_weights_to_logits_dtype=True,
    r3_norm_topk_prob=True,
    default_moe_layout=QWEN4_MOE_35B_LAYOUT,
    image_marker_token_id=QWEN4_VISION_START_TOKEN_ID,
    image_pad_token_id=QWEN4_IMAGE_PAD_TOKEN_ID,
    image_end_token_id=QWEN4_VISION_END_TOKEN_ID,
    video_pad_token_id=QWEN4_VIDEO_PAD_TOKEN_ID,
    min_image_pads=4,
    max_image_pads=16384,
    supports_preserve_thinking=True,
    default_trust_remote_code=True,
    reasoning_efforts=QWEN4_REASONING_EFFORTS,
)

GLM5_NEXT_ADAPTER = ModelFamilyAdapter(
    name="glm5_next",
    model_types=("glm5_next", "glm5_next_text", "glm5_next_moe"),
    default_lora_preset="glm5-attn-kda",
    default_attn_implementation="sdpa",
    is_moe=True,
    is_inkling=False,
    requires_vllm_key_remap=False,
    stop_token_ids=GLM5_STOP_TOKEN_IDS,
    raw_completion_eos_token="<|endoftext|>",
    thinking_style="xml_think",
    prefills_open_think_tag=True,
    router_class_names=("Glm5NextTextTopkRouter", "Glm5NextTopkRouter"),
    r3_scoring_func="sigmoid",
    r3_cast_weights_to_logits_dtype=False,
    r3_norm_topk_prob=True,
    default_moe_layout=GLM5_FLASH_LAYOUT,
    image_marker_token_id=None,
    image_pad_token_id=None,
    image_end_token_id=None,
    min_image_pads=4,
    max_image_pads=16384,
    supports_preserve_thinking=False,
)

MODEL_FAMILY_REGISTRY: dict[str, ModelFamilyAdapter] = {
    "inkling2_loop": INKLING2_LOOP_ADAPTER,
    "qwen3_5": QWEN35_ADAPTER,
    "qwen3_5_moe": QWEN35_MOE_ADAPTER,
    "qwen4_moe": QWEN4_MOE_ADAPTER,
    "glm5_next": GLM5_NEXT_ADAPTER,
    "inkling2": INKLING2_ADAPTER,
}

_MODEL_TYPE_TO_FAMILY: dict[str, ModelFamilyAdapter] = {}
for _adapter in MODEL_FAMILY_REGISTRY.values():
    for _mt in _adapter.model_types:
        _MODEL_TYPE_TO_FAMILY[_mt] = _adapter


# ---------------------------------------------------------------------------
# Registry lookup & auto-dispatch
# ---------------------------------------------------------------------------


def get_model_family(name: ModelFamilyAdapter | str) -> ModelFamilyAdapter:
    """Return a registered concrete ``ModelFamilyAdapter`` by name or pass through an instance."""
    if isinstance(name, ModelFamilyAdapter):
        return name
    if name not in MODEL_FAMILY_REGISTRY:
        raise ValueError(
            f"Unsupported model family {name!r}; expected one of {CONCRETE_MODEL_FAMILIES}"
        )
    return MODEL_FAMILY_REGISTRY[name]


def load_config_json(weights_dir: str | Path | None) -> dict[str, Any] | None:
    """Read ``config.json`` from a local weights directory using only stdlib JSON."""
    if weights_dir is None:
        return None
    path = Path(weights_dir) / "config.json"
    if not path.is_file():
        return None
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def detect_model_family(
    config: Any | None = None,
    *,
    weights_dir: str | Path | None = None,
) -> ModelFamilyAdapter | None:
    """Detect a registered ``ModelFamilyAdapter`` from ``config.model_type`` or ``weights_dir``."""
    cfg = config if config is not None else load_config_json(weights_dir)
    if cfg is None:
        return None
    top_mt = _config_attr(cfg, "model_type")
    if isinstance(top_mt, str) and top_mt in _MODEL_TYPE_TO_FAMILY:
        return _MODEL_TYPE_TO_FAMILY[top_mt]
    text_cfg = _config_attr(cfg, "text_config")
    text_mt = _config_attr(text_cfg, "model_type") if text_cfg is not None else None
    if isinstance(text_mt, str) and text_mt in _MODEL_TYPE_TO_FAMILY:
        return _MODEL_TYPE_TO_FAMILY[text_mt]
    return None


def resolve_model_family(
    requested: ModelFamilyAdapter | str = "auto",
    *,
    config: Any | None = None,
    weights_dir: str | Path | None = None,
    default_fallback: str | None = None,
) -> ModelFamilyAdapter:
    """Resolve ``--model-family`` explicitly or auto-dispatch from ``config.model_type``."""
    if isinstance(requested, ModelFamilyAdapter):
        return requested
    if requested not in MODEL_FAMILIES:
        raise ValueError(
            f"Unsupported --model-family {requested!r}; expected one of {MODEL_FAMILIES}"
        )
    if requested != "auto":
        return MODEL_FAMILY_REGISTRY[requested]
    detected = detect_model_family(config, weights_dir=weights_dir)
    if detected is not None:
        return detected
    cfg = config if config is not None else load_config_json(weights_dir)
    mt = _config_attr(cfg, "model_type")
    text_cfg = _config_attr(cfg, "text_config")
    text_mt = _config_attr(text_cfg, "model_type") if text_cfg is not None else None
    if mt is None and text_mt is None and default_fallback is not None:
        return get_model_family(default_fallback)
    reported_mt = mt if mt is not None else text_mt
    raise ValueError(
        f"Cannot auto-detect registered model family from config.model_type={reported_mt!r}; "
        f"pass --model-family explicitly ({', '.join(CONCRETE_MODEL_FAMILIES)})"
    )


# ---------------------------------------------------------------------------
# Per-family thinking kwargs, prompt rendering, image processor & FP8 helpers
# ---------------------------------------------------------------------------


def resolve_trust_remote_code(
    requested: bool | None = None,
    *,
    family: ModelFamilyAdapter | str | None = None,
    config: Any | None = None,
    weights_dir: str | Path | None = None,
) -> bool:
    """Resolve ``trust_remote_code``: explicit override wins, else ``True`` for ``qwen4_moe``."""
    if requested is not None:
        return bool(requested)
    adapter: ModelFamilyAdapter | None = None
    if isinstance(family, ModelFamilyAdapter):
        adapter = family
    elif isinstance(family, str) and family in MODEL_FAMILY_REGISTRY:
        adapter = MODEL_FAMILY_REGISTRY[family]
    if adapter is None:
        adapter = detect_model_family(config, weights_dir=weights_dir)
    return bool(adapter.default_trust_remote_code) if adapter is not None else False


def normalize_qwen4_reasoning_effort(
    reasoning_effort: str | float | int | None = None,
    *,
    enable_thinking: bool | None = None,
) -> str | None:
    """Normalize reasoning effort to Qwen4's native ``('xhigh', 'high', 'low', 'off')`` vocabulary.

    Avoids ``Qwen4ChatEncoder.THINKING_MAPPING`` conflicts by resolving ``enable_thinking``
    and ``reasoning_effort`` into a single canonical Qwen4 effort level.
    """
    if enable_thinking is False:
        return "off"
    if reasoning_effort is None:
        return "low" if enable_thinking is True else None
    if isinstance(reasoning_effort, bool):
        raise ValueError("reasoning_effort cannot be a boolean")
    if isinstance(reasoning_effort, (int, float)):
        num = float(reasoning_effort)
        if num <= 0.0:
            resolved = "off"
        elif num <= 0.4:
            resolved = "low"
        elif num <= 0.85:
            resolved = "high"
        else:
            resolved = "xhigh"
    elif isinstance(reasoning_effort, str):
        key = reasoning_effort.strip().lower()
        if not key:
            raise ValueError("reasoning_effort cannot be empty")
        alias_map = {
            "off": "off",
            "none": "off",
            "minimal": "low",
            "low": "low",
            "medium": "high",
            "high": "high",
            "xhigh": "xhigh",
            "max": "xhigh",
        }
        if key in alias_map:
            resolved = alias_map[key]
        else:
            try:
                num = float(key)
            except ValueError as exc:
                raise ValueError(
                    f"Unsupported Qwen4 reasoning_effort {reasoning_effort!r}; "
                    f"expected one of {QWEN4_REASONING_EFFORTS}"
                ) from exc
            resolved = normalize_qwen4_reasoning_effort(num, enable_thinking=None) or "low"
    else:
        raise ValueError(f"Unsupported reasoning_effort type: {type(reasoning_effort).__name__}")
    if enable_thinking is True and resolved == "off":
        return "low"
    return resolved


def resolve_inkling_effort(
    reasoning_effort: str | float | int | None = None,
    *,
    enable_thinking: bool | None = None,
) -> str | float | None:
    """Resolve Inkling ``reasoning_effort`` honoring explicit ``enable_thinking`` toggles."""
    if enable_thinking is False:
        return 0.0
    normalized = normalize_reasoning_effort(reasoning_effort)
    if enable_thinking is True:
        if normalized is None or not is_thinking_enabled(normalized, is_inkling=True):
            return 0.2
        return normalized
    return normalized


def _xml_named_reasoning_effort(value: str | float | int | None, *, default: str = "low") -> str:
    """Resolve an XML-think template ``reasoning_effort`` string (never a bare float)."""
    norm = normalize_reasoning_effort(value)
    if norm is None:
        return default
    if isinstance(norm, str):
        return norm
    if norm <= 0.0:
        return "none"
    if norm <= 0.4:
        return "low"
    if norm <= 0.8:
        return "medium"
    return "xhigh"


def normalize_family_thinking_kwargs(
    family: ModelFamilyAdapter | str,
    *,
    processor: Any | None = None,
    chat_template: Any | None = None,
    reasoning_effort: str | float | int | None = None,
    enable_thinking: bool | None = None,
    preserve_thinking: bool | None = None,
) -> dict[str, Any]:
    """Build safe ``apply_chat_template`` / OpenAI ``chat_template_kwargs`` for a family."""
    adapter = get_model_family(family)
    if adapter.is_inkling:
        effort = resolve_inkling_effort(reasoning_effort, enable_thinking=enable_thinking)
        return {"reasoning_effort": effort} if effort is not None else {}

    if adapter.name == "qwen4_moe":
        q4_effort = normalize_qwen4_reasoning_effort(
            reasoning_effort, enable_thinking=enable_thinking
        )
        kwargs: dict[str, Any] = {}
        if q4_effort is not None:
            # Pass reasoning_effort ONLY (not conflicting enable_thinking) per encoding_qwen4.py
            kwargs["reasoning_effort"] = q4_effort
        if preserve_thinking is not None:
            kwargs["preserve_thinking"] = bool(preserve_thinking)
        return kwargs

    if enable_thinking is not None:
        thinking_on: bool | None = bool(enable_thinking)
    elif reasoning_effort is not None:
        if isinstance(reasoning_effort, str) and reasoning_effort.strip().lower() == "off":
            thinking_on = False
        else:
            thinking_on = is_thinking_enabled(reasoning_effort, is_inkling=False)
    else:
        thinking_on = None

    caps = inspect_chat_template_capabilities(
        chat_template if chat_template is not None else processor
    )
    kwargs = {}
    if caps["known"]:
        if caps["accepts_enable_thinking"] and thinking_on is not None:
            kwargs["enable_thinking"] = thinking_on
        if caps["accepts_reasoning_effort"]:
            if enable_thinking is False:
                kwargs["reasoning_effort"] = "none"
            elif enable_thinking is True:
                norm_eff = normalize_reasoning_effort(reasoning_effort)
                if norm_eff is None or not is_thinking_enabled(norm_eff, is_inkling=False):
                    kwargs["reasoning_effort"] = "low"
                else:
                    kwargs["reasoning_effort"] = _xml_named_reasoning_effort(norm_eff)
            elif reasoning_effort is not None:
                kwargs["reasoning_effort"] = _xml_named_reasoning_effort(reasoning_effort)
        if preserve_thinking is not None and caps["accepts_preserve_thinking"]:
            kwargs["preserve_thinking"] = bool(preserve_thinking)
    else:
        if thinking_on is not None:
            kwargs["enable_thinking"] = thinking_on
        if preserve_thinking is not None and adapter.supports_preserve_thinking:
            kwargs["preserve_thinking"] = bool(preserve_thinking)
    return kwargs


def _resolve_qwen4_chat_encoder(processor: Any) -> Any | None:
    """Return a ``Qwen4ChatEncoder`` instance when loaded via remote Qwen4 tokenizer code."""
    tok = getattr(processor, "tokenizer", processor)
    if tok is None:
        return None
    direct = getattr(tok, "chat_encoder", None)
    if direct is not None and callable(getattr(direct, "to_tokens_and_labels", None)):
        return direct
    if not callable(getattr(tok, "tokenize_segment", None)):
        return None
    mod = inspect.getmodule(type(tok))
    if mod is not None:
        encoder_cls = getattr(mod, "Qwen4ChatEncoder", None)
        if encoder_cls is not None:
            try:
                return encoder_cls(tok)
            except Exception:
                return None
    return None


def canonicalize_qwen4_openai_tools(
    tools: Sequence[Mapping[str, Any]] | None,
) -> list[dict[str, Any]] | None:
    """Canonicalize tool specs to exact OpenAI / vLLM-rs struct order for 0-drift token parity.

    Rust ``vllm-frontend-rs`` serializes ``Tool`` as ``{"type": "function", "function": {"name",
    "description", "parameters"}}`` with ``serde_json::Value`` (BTreeMap -> sorted keys) inside
    ``parameters``. Canonicalizing both HF and vLLM-rs payloads to this exact key order guarantees
    100% prompt_token_ids equality across engines.
    """
    if not tools:
        return None
    out: list[dict[str, Any]] = []
    for t in tools:
        if not isinstance(t, Mapping):
            continue
        raw_fn = t.get("function") if isinstance(t.get("function"), Mapping) else t
        fn: dict[str, Any] = {}
        if raw_fn.get("name") is not None:
            fn["name"] = str(raw_fn["name"])
        if raw_fn.get("description") is not None:
            fn["description"] = str(raw_fn["description"])
        if raw_fn.get("parameters") is not None:
            fn["parameters"] = json.loads(json.dumps(raw_fn["parameters"], sort_keys=True))
        for k in sorted(raw_fn):
            if k not in ("name", "description", "parameters", "type"):
                fn[k] = json.loads(json.dumps(raw_fn[k], sort_keys=True))
        out.append({"type": "function", "function": fn})
    return out or None


def encode_qwen4_chat_tokens(
    processor: Any,
    messages: list[dict[str, Any]],
    *,
    reasoning_effort: str | float | int | None = None,
    enable_thinking: bool | None = None,
    preserve_thinking: bool | None = None,
    tools: Sequence[Mapping[str, Any]] | None = None,
    add_generation_prompt: bool = True,
) -> list[int]:
    """Tokenize a Qwen4 conversation natively via ``encoding_qwen4.py`` (anti-injection path).

    Calls ``apply_chat_template(..., tokenize=True)`` on the native Qwen4 processor/tokenizer
    (never re-tokenizing a flat rendered string!).
    """
    extra = normalize_family_thinking_kwargs(
        QWEN4_MOE_ADAPTER,
        processor=processor,
        reasoning_effort=reasoning_effort,
        enable_thinking=enable_thinking,
        preserve_thinking=preserve_thinking,
    )
    tok = getattr(processor, "tokenizer", processor)
    target = (
        tok
        if (tok is not None and callable(getattr(tok, "apply_chat_template", None)))
        else processor
    )
    template_kwargs: dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": bool(add_generation_prompt),
        **extra,
    }
    canon_tools = canonicalize_qwen4_openai_tools(tools)
    if canon_tools:
        template_kwargs["tools"] = canon_tools
    filtered = _filter_apply_chat_template_kwargs(target, template_kwargs)
    out = target.apply_chat_template(messages, **filtered)
    if isinstance(out, Mapping) and "input_ids" in out:
        out = out["input_ids"]
    if hasattr(out, "tolist"):
        out = out.tolist()
    if isinstance(out, list) and out and isinstance(out[0], list):
        out = out[0]
    return [int(t) for t in out]


def _align_qwen4_expanded_image_labels(
    unexp_ids: Sequence[int],
    unexp_labels: Sequence[int],
    exp_ids: Sequence[int],
    *,
    image_pad_id: int = QWEN4_IMAGE_PAD_TOKEN_ID,
    video_pad_id: int = QWEN4_VIDEO_PAD_TOKEN_ID,
) -> list[int] | None:
    """Align ``to_tokens_and_labels`` across expanded visual/video pad runs at any turn position."""
    if len(unexp_ids) != len(unexp_labels):
        return None
    aligned: list[int] = []
    i = 0
    j = 0
    n_unexp = len(unexp_ids)
    n_exp = len(exp_ids)
    media_ids = (int(image_pad_id), int(video_pad_id))
    while i < n_unexp:
        u_tok_i = int(unexp_ids[i])
        if u_tok_i in media_ids:
            u_run = 0
            while i < n_unexp and int(unexp_ids[i]) == u_tok_i:
                i += 1
                u_run += 1
            e_run = 0
            while j < n_exp and int(exp_ids[j]) == u_tok_i:
                aligned.append(-100)
                j += 1
                e_run += 1
            if e_run < u_run:
                return None
        else:
            if j >= n_exp or int(exp_ids[j]) != u_tok_i:
                return None
            aligned.append(int(unexp_labels[i]))
            i += 1
            j += 1
    if j != n_exp:
        return None
    return aligned


def _count_message_image_placeholders(messages: Sequence[Mapping[str, Any]]) -> int:
    count = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, Mapping) and part.get("type") == "image":
                    count += 1
    return count


def tokenize_qwen4_tool_observation(tokenizer: Any, text: str) -> list[int]:
    """Tokenize a Qwen4 RL tool observation in 3 isolated segments matching ``Qwen4ChatEncoder``.

    Encodes:
      1. ``_sp("<|im_start|>tool\\n")`` (plus optional leading newline / visual tags)
      2. ``_dt(body, allow_special=False)`` (anti-injection & preserves trailing ``\\n`` boundary)
      3. ``_sp("\\n<|im_end|>\\n<|im_start|>assistant\\n<think>")`` (or ``<think></think>``)
    """
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    has_seg = hasattr(tok, "tokenize_segment") and callable(tok.tokenize_segment)

    def _sp(chunk: str) -> list[int]:
        if not chunk:
            return []
        if has_seg:
            return [int(t) for t in tok.tokenize_segment(chunk, allow_special=True)]
        if hasattr(tok, "encode") and callable(tok.encode):
            return [int(t) for t in tok.encode(chunk, add_special_tokens=False)]
        enc = tok(chunk, add_special_tokens=False)["input_ids"]
        if enc and isinstance(enc[0], list):
            enc = enc[0]
        return [int(t) for t in enc]

    def _dt(chunk: str) -> list[int]:
        if not chunk:
            return []
        if has_seg:
            return [int(t) for t in tok.tokenize_segment(chunk, allow_special=False)]
        if hasattr(tok, "encode") and callable(tok.encode):
            return [int(t) for t in tok.encode(chunk, add_special_tokens=False)]
        enc = tok(chunk, add_special_tokens=False)["input_ids"]
        if enc and isinstance(enc[0], list):
            enc = enc[0]
        return [int(t) for t in enc]

    open_prefix = ""
    for cand_open in ("\n<|im_start|>tool\n", "<|im_start|>tool\n"):
        if text.startswith(cand_open):
            open_prefix = cand_open
            break

    close_suffix = ""
    for cand_close in (
        "\n<|im_end|>\n<|im_start|>assistant\n<think></think>",
        "\n<|im_end|>\n<|im_start|>assistant\n<think>",
        "\n<|im_end|>\n",
    ):
        if text.endswith(cand_close):
            close_suffix = cand_close
            break

    if open_prefix and close_suffix and len(text) >= len(open_prefix) + len(close_suffix):
        middle = text[len(open_prefix) : len(text) - len(close_suffix)]
        img_tag = "<|vision_start|><|image_pad|><|vision_end|>"
        img_prefix = ""
        while middle.startswith(img_tag):
            img_prefix += img_tag
            middle = middle[len(img_tag) :]
        return _sp(open_prefix + img_prefix) + _dt(middle) + _sp(close_suffix)

    return _sp(text)


def encode_qwen4_sft_tokens_and_labels(
    processor: Any,
    prompt_messages: list[dict[str, Any]],
    target_text: str,
    *,
    reasoning_effort: str | float | int | None = None,
    enable_thinking: bool | None = None,
    raw_completion: bool = False,
    preserve_thinking: bool | None = None,
    tools: Sequence[Mapping[str, Any]] | None = None,
    images: Sequence[Any] | None = None,
    loss_mode: str = "assistant",
    image_processor_kwargs: Mapping[str, Any] | None = None,
    full_messages: list[dict[str, Any]] | None = None,
    reasoning_content: str | None = None,
    supervised_assistant_mask: Sequence[bool] | None = None,
) -> dict[str, Any]:
    """Native token-space SFT encoder for Qwen4 (``encoding_qwen4.py`` + ``Qwen4VLProcessor``).

    Preserves anti-injection segment boundaries and uses ``Qwen4ChatEncoder.to_tokens_and_labels``
    when available, expanding visual placeholder pads via ``processor(input_ids=..., images=...)``
    without re-tokenizing flat strings. Supports single-turn ``reasoning_content`` and full
    multi-turn ``full_messages`` conversations (including tool calls and mid-conversation images).
    """
    import torch

    from nlop.data import build_loss_labels, build_mm_token_type_ids

    extra = normalize_family_thinking_kwargs(
        QWEN4_MOE_ADAPTER,
        processor=processor,
        reasoning_effort=reasoning_effort,
        enable_thinking=enable_thinking,
        preserve_thinking=preserve_thinking,
    )
    tok = getattr(processor, "tokenizer", processor)
    tools_list = canonicalize_qwen4_openai_tools(tools)
    img_list = list(images) if images else []
    proc_extra = dict(image_processor_kwargs or {})

    effective_prompt_messages = prompt_messages
    if full_messages is not None and not raw_completion:
        first_asst = next(
            (i for i, m in enumerate(full_messages) if m.get("role") == "assistant"),
            len(full_messages),
        )
        if first_asst > 0:
            effective_prompt_messages = list(full_messages[:first_asst])

    prompt_ids_unexp = encode_qwen4_chat_tokens(
        processor,
        effective_prompt_messages,
        reasoning_effort=reasoning_effort,
        enable_thinking=enable_thinking,
        preserve_thinking=preserve_thinking,
        tools=tools,
        add_generation_prompt=True,
    )

    unexp_labels: list[int] | None = None
    if raw_completion:
        eos_token = QWEN4_MOE_ADAPTER.resolve_raw_completion_eos(processor)
        completion_str = _append_family_eos(target_text, eos_token)
        if callable(getattr(tok, "tokenize_segment", None)):
            comp_ids = [int(t) for t in tok.tokenize_segment(completion_str, allow_special=True)]
        else:
            comp_ids = [int(t) for t in tok.encode(completion_str, add_special_tokens=False)]
        full_ids_unexp = prompt_ids_unexp + comp_ids
    else:
        if full_messages is not None:
            conv_messages = full_messages
        else:
            asst_msg: dict[str, Any] = {"role": "assistant", "content": target_text}
            if reasoning_content and str(reasoning_content).strip():
                asst_msg["reasoning_content"] = str(reasoning_content).strip()
            conv_messages = [*prompt_messages, asst_msg]
        encoder = _resolve_qwen4_chat_encoder(processor)
        if encoder is not None and loss_mode == "assistant":
            enc_kwargs = {
                "add_generation_prompt": False,
                **{
                    k: v
                    for k, v in extra.items()
                    if k in ("reasoning_effort", "enable_thinking", "preserve_thinking")
                },
            }
            segs = encoder.encode(conv_messages, tools=tools_list, **enc_kwargs)
            full_ids_unexp, unexp_labels = encoder.to_tokens_and_labels(segs)
            full_ids_unexp = [int(t) for t in full_ids_unexp]
            unexp_labels = [int(t) for t in unexp_labels]
            if supervised_assistant_mask is not None:
                if len(supervised_assistant_mask) != len(conv_messages):
                    raise ValueError("supervised_assistant_mask must match conv_messages length")
                last_msg_idx = len(conv_messages) - 1
                keep_hist_think = bool(enc_kwargs.get("preserve_thinking", True))

                def _slice_for_prefix(end_idx: int) -> list[dict[str, Any]]:
                    sliced = conv_messages[:end_idx]
                    if keep_hist_think:
                        return sliced
                    return [
                        {mk: mv for mk, mv in m.items() if mk != "reasoning_content"}
                        if (m.get("role") == "assistant" and i < last_msg_idx)
                        else m
                        for i, m in enumerate(sliced)
                    ]

                def _encode_prefix_ids(msgs_slice: list[dict[str, Any]]) -> list[int]:
                    prefix_segs = encoder.encode(msgs_slice, tools=tools_list, **enc_kwargs)
                    if hasattr(encoder, "to_tokens") and callable(encoder.to_tokens):
                        return [int(t) for t in encoder.to_tokens(prefix_segs)]
                    ids_p, _ = encoder.to_tokens_and_labels(prefix_segs)
                    return [int(t) for t in ids_p]

                for m_idx, (msg_item, is_sup) in enumerate(
                    zip(conv_messages, supervised_assistant_mask, strict=True)
                ):
                    if msg_item.get("role") == "assistant" and not bool(is_sup):
                        before_ids = _encode_prefix_ids(_slice_for_prefix(m_idx))
                        through_ids = (
                            full_ids_unexp
                            if m_idx == last_msg_idx
                            else _encode_prefix_ids(_slice_for_prefix(m_idx + 1))
                        )
                        if (
                            full_ids_unexp[: len(before_ids)] != before_ids
                            or full_ids_unexp[: len(through_ids)] != through_ids
                        ):
                            raise ValueError(
                                f"Qwen4ChatEncoder prefix mismatch masking turn {m_idx}"
                            )
                        for pos in range(len(before_ids), len(through_ids)):
                            unexp_labels[pos] = -100
        else:
            full_ids_unexp = encode_qwen4_chat_tokens(
                processor,
                conv_messages,
                reasoning_effort=reasoning_effort,
                enable_thinking=enable_thinking,
                preserve_thinking=preserve_thinking,
                tools=tools,
                add_generation_prompt=False,
            )
            if full_ids_unexp[: len(prompt_ids_unexp)] != prompt_ids_unexp:
                eos_token = QWEN4_MOE_ADAPTER.resolve_raw_completion_eos(processor)
                close_prefix = (
                    "</think>"
                    if (extra.get("reasoning_effort") != "off" and "</think>" not in target_text)
                    else ""
                )
                comp_str = _append_family_eos(close_prefix + target_text, eos_token)
                if callable(getattr(tok, "tokenize_segment", None)):
                    comp_ids = [int(t) for t in tok.tokenize_segment(comp_str, allow_special=True)]
                else:
                    comp_ids = [int(t) for t in tok.encode(comp_str, add_special_tokens=False)]
                full_ids_unexp = prompt_ids_unexp + comp_ids

    if img_list:
        n_prompt_imgs = _count_message_image_placeholders(effective_prompt_messages)
        if n_prompt_imgs <= 0:
            n_prompt_imgs = sum(1 for t in prompt_ids_unexp if int(t) == QWEN4_IMAGE_PAD_TOKEN_ID)
        if n_prompt_imgs > 0:
            proc_prompt = processor(
                input_ids=prompt_ids_unexp,
                images=img_list[:n_prompt_imgs],
                return_tensors="pt",
                **proc_extra,
            )
            prompt_ids_exp = proc_prompt["input_ids"][0].tolist()
        else:
            prompt_ids_exp = prompt_ids_unexp
        proc_full = processor(
            input_ids=full_ids_unexp,
            images=img_list,
            return_tensors="pt",
            **proc_extra,
        )
        full_ids_exp = proc_full["input_ids"][0].tolist()
        batch: dict[str, Any] = {k: v for k, v in proc_full.items()}
        if batch.get("mm_token_type_ids") is None:
            batch["mm_token_type_ids"] = build_mm_token_type_ids(
                batch["input_ids"],
                image_token_id=QWEN4_IMAGE_PAD_TOKEN_ID,
                video_token_id=QWEN4_VIDEO_PAD_TOKEN_ID,
            )
    else:
        prompt_ids_exp = prompt_ids_unexp
        full_ids_exp = full_ids_unexp
        batch = {
            "input_ids": torch.tensor([full_ids_exp], dtype=torch.long),
            "attention_mask": torch.ones((1, len(full_ids_exp)), dtype=torch.long),
        }

    if (
        unexp_labels is not None
        and loss_mode == "assistant"
        and len(full_ids_exp) == len(unexp_labels)
    ):
        labels_list = unexp_labels
        if sum(1 for tok_lbl in labels_list[1:] if tok_lbl != -100) <= 0:
            labels_list = build_loss_labels(prompt_ids_exp, full_ids_exp, loss_mode=loss_mode)
    elif unexp_labels is not None and loss_mode == "assistant" and img_list:
        aligned = _align_qwen4_expanded_image_labels(
            full_ids_unexp,
            unexp_labels,
            full_ids_exp,
            image_pad_id=QWEN4_IMAGE_PAD_TOKEN_ID,
            video_pad_id=QWEN4_VIDEO_PAD_TOKEN_ID,
        )
        if aligned is not None:
            for p_idx in range(min(len(aligned), len(prompt_ids_exp))):
                aligned[p_idx] = -100
        if aligned is not None and sum(1 for tok_lbl in aligned[1:] if tok_lbl != -100) > 0:
            labels_list = aligned
        else:
            delta = len(full_ids_exp) - len(full_ids_unexp)
            tail_start = len(prompt_ids_unexp)
            if delta >= 0 and full_ids_exp[tail_start + delta :] == full_ids_unexp[tail_start:]:
                labels_list = ([-100] * (tail_start + delta)) + unexp_labels[tail_start:]
            else:
                labels_list = build_loss_labels(prompt_ids_exp, full_ids_exp, loss_mode=loss_mode)
    else:
        labels_list = build_loss_labels(prompt_ids_exp, full_ids_exp, loss_mode=loss_mode)

    batch["labels"] = torch.tensor([labels_list], dtype=torch.long)
    batch["prompt_token_count"] = len(prompt_ids_exp)
    batch["total_token_count"] = len(full_ids_exp)
    batch["supervised_tokens"] = sum(1 for tok_lbl in labels_list[1:] if tok_lbl != -100)
    return batch


def render_family_chat_prompt(
    family: ModelFamilyAdapter | str | None,
    processor: Any,
    prompt_messages: list[dict[str, Any]],
    *,
    reasoning_effort: str | float | int | None = None,
    enable_thinking: bool | None = None,
    raw_completion: bool = False,
    preserve_thinking: bool | None = None,
    tools: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    """Render a generation prompt via ``processor.apply_chat_template`` for any family."""
    if family is None:
        return render_chat_prompt(
            processor,
            prompt_messages,
            is_inkling=False,
            reasoning_effort=reasoning_effort,
            raw_completion=raw_completion,
            tools=tools,
        )
    adapter = get_model_family(family)
    if adapter.is_inkling:
        eff = resolve_inkling_effort(reasoning_effort, enable_thinking=enable_thinking)
        return render_chat_prompt(
            processor,
            prompt_messages,
            is_inkling=True,
            reasoning_effort=eff,
            raw_completion=raw_completion,
            tools=tools,
        )
    extra = normalize_family_thinking_kwargs(
        adapter,
        processor=processor,
        reasoning_effort=reasoning_effort,
        enable_thinking=enable_thinking,
        preserve_thinking=preserve_thinking,
    )
    template_kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
        **extra,
    }
    if tools:
        template_kwargs["tools"] = [dict(t) for t in tools]
    filtered = _filter_apply_chat_template_kwargs(processor, template_kwargs)
    return processor.apply_chat_template(prompt_messages, **filtered)


def _append_family_eos(completion: str, eos_token: str) -> str:
    if eos_token and not completion.rstrip().endswith(eos_token):
        return completion + eos_token
    return completion


def _avoid_boundary_newline_bpe_merge(prompt_text: str, completion: str) -> str:
    """Prevent ``'\\n' + '\\n'`` BPE merges across the prompt/completion boundary."""
    if prompt_text.endswith("\n") and completion.startswith("\n"):
        return completion.lstrip("\n")
    return completion


def render_family_sft_pair(
    family: ModelFamilyAdapter | str | None,
    processor: Any,
    prompt_messages: list[dict[str, Any]],
    target_text: str,
    *,
    reasoning_effort: str | float | int | None = None,
    enable_thinking: bool | None = None,
    raw_completion: bool = False,
    preserve_thinking: bool | None = None,
    tools: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[str, str]:
    """Render ``(prompt_text, full_text)`` with strict prompt-prefix invariance & family EOS."""
    if family is None:
        return render_sft_pair(
            processor,
            prompt_messages,
            target_text,
            is_inkling=False,
            reasoning_effort=reasoning_effort,
            raw_completion=raw_completion,
            tools=tools,
        )
    adapter = get_model_family(family)
    if adapter.is_inkling:
        eff = resolve_inkling_effort(reasoning_effort, enable_thinking=enable_thinking)
        return render_sft_pair(
            processor,
            prompt_messages,
            target_text,
            is_inkling=True,
            reasoning_effort=eff,
            raw_completion=raw_completion,
            tools=tools,
        )

    prompt_text = render_family_chat_prompt(
        adapter,
        processor,
        prompt_messages,
        reasoning_effort=reasoning_effort,
        enable_thinking=enable_thinking,
        raw_completion=raw_completion,
        preserve_thinking=preserve_thinking,
        tools=tools,
    )
    eos_token = adapter.resolve_raw_completion_eos(processor)
    if raw_completion:
        completion = _avoid_boundary_newline_bpe_merge(
            prompt_text, _append_family_eos(target_text, eos_token)
        )
        return prompt_text, prompt_text + completion

    extra = normalize_family_thinking_kwargs(
        adapter,
        processor=processor,
        reasoning_effort=reasoning_effort,
        enable_thinking=enable_thinking,
        preserve_thinking=preserve_thinking,
    )
    full_messages = [*prompt_messages, {"role": "assistant", "content": target_text}]
    template_kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": False,
        **extra,
    }
    if tools:
        template_kwargs["tools"] = [dict(t) for t in tools]
    filtered = _filter_apply_chat_template_kwargs(processor, template_kwargs)
    full_text = processor.apply_chat_template(full_messages, **filtered)
    if full_text.startswith(prompt_text):
        suffix = _avoid_boundary_newline_bpe_merge(prompt_text, full_text[len(prompt_text) :])
        return prompt_text, prompt_text + suffix

    if prompt_text.rstrip().endswith("<think>") and "</think>" not in target_text:
        if adapter.name == "qwen4_moe":
            close_prefix = "</think>"
        else:
            after_close = "\n\n" if adapter.name.startswith("qwen3_5") else "\n"
            close_prefix = (
                f"</think>{after_close}"
                if prompt_text.endswith("\n")
                else f"\n</think>{after_close}"
            )
        completion = _append_family_eos(close_prefix + target_text, eos_token)
    else:
        completion = _avoid_boundary_newline_bpe_merge(
            prompt_text, _append_family_eos(target_text, eos_token)
        )
    return prompt_text, prompt_text + completion


def build_image_processor_kwargs(
    family: ModelFamilyAdapter | str | None = None,
    *,
    image_resolution: str = "native",
    max_image_pixels: int = 256 * 28 * 28,
) -> dict[str, Any]:
    """Build non-deprecated ``size={"shortest_edge", "longest_edge"}`` kwargs for HF & vLLM.

    - Inkling models ignore pixel budgets (native 40px tiling) -> returns ``{}``.
    - ``image_resolution == "native"`` -> ``{"size": {"shortest_edge": 65536, "longest_edge": 16777216}}``
      so ``1440x1440`` images stay at native ``2,025`` visual tokens instead of crushing to ``448x448``.
    - ``image_resolution == "budget"`` -> ``{"size": {"shortest_edge": 3136, "longest_edge": max_image_pixels}}``.
    """
    if image_resolution not in IMAGE_RESOLUTION_MODES:
        raise ValueError(
            f"Unsupported image_resolution {image_resolution!r}; expected one of "
            f"{IMAGE_RESOLUTION_MODES}"
        )
    if family is not None:
        adapter = get_model_family(family)
        if adapter.is_inkling:
            return {}
    if image_resolution == "native":
        return {
            "size": {
                "shortest_edge": DEFAULT_NATIVE_SHORTEST_EDGE,
                "longest_edge": DEFAULT_NATIVE_LONGEST_EDGE,
            }
        }
    longest = int(max_image_pixels)
    if longest < DEFAULT_BUDGET_SHORTEST_EDGE:
        raise ValueError(f"max_image_pixels must be >= {DEFAULT_BUDGET_SHORTEST_EDGE}")
    return {
        "size": {
            "shortest_edge": DEFAULT_BUDGET_SHORTEST_EDGE,
            "longest_edge": longest,
        }
    }


def is_fp8_quantized_config(config: Any) -> bool:
    """Return True when a model or text config declares ``quantization_config.quant_method == 'fp8'``."""
    for candidate in (config, _config_attr(config, "text_config")):
        if candidate is None:
            continue
        qcfg = _config_attr(candidate, "quantization_config")
        if qcfg is None:
            continue
        method = _config_attr(qcfg, "quant_method")
        if isinstance(method, enum.Enum):
            method = method.value
        if isinstance(method, str) and method.strip().lower() == "fp8":
            return True
    return False


def should_dequantize_fp8(fp8_mode: str, config: Any) -> bool:
    """Return True when BF16 training should load an FP8 checkpoint with ``dequantize=True``."""
    if fp8_mode not in FP8_MODES:
        raise ValueError(f"Unsupported fp8_mode {fp8_mode!r}; expected one of {FP8_MODES}")
    if fp8_mode == "native":
        return False
    if fp8_mode == "dequantize":
        return True
    return is_fp8_quantized_config(config)


def build_fp8_quantization_config(fp8_mode: str, config: Any) -> tuple[Any | None, str]:
    """Lazily build ``FineGrainedFP8Config(dequantize=True)`` when FP8 dequantization is active."""
    if fp8_mode not in FP8_MODES:
        raise ValueError(f"Unsupported fp8_mode {fp8_mode!r}; expected one of {FP8_MODES}")
    if should_dequantize_fp8(fp8_mode, config):
        from transformers import FineGrainedFP8Config

        return FineGrainedFP8Config(dequantize=True), "dequantize"
    if fp8_mode == "native":
        return None, "native"
    return None, "none"


def resolve_effective_r3_mode(requested_r3_mode: str, family: ModelFamilyAdapter | str) -> str:
    """Auto-disable R3 (``'off'``) for dense families (e.g. ``qwen3_5``); preserve choice for MoE."""
    if requested_r3_mode not in ("replay", "off"):
        raise ValueError(f"Unsupported r3_mode {requested_r3_mode!r}; expected 'replay' or 'off'")
    adapter = get_model_family(family)
    if not adapter.is_moe:
        return "off"
    return requested_r3_mode


def build_family_hf_prompt_for_rl(
    family: ModelFamilyAdapter | str,
    *,
    processor: Any,
    user_prompt: str,
    include_image: bool,
    image_count: int | None = None,
    reasoning_effort: str | float | int | None = "0.2",
    enable_thinking: bool | None = None,
    preserve_thinking: bool | None = None,
    system_prompt: str | None = None,
    tool_declarations: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[str, str]:
    """Return ``(hf_prompt, vllm_prompt)`` for cross-engine token-aligned RL."""
    adapter = get_model_family(family)
    if adapter.is_inkling:
        eff = resolve_inkling_effort(reasoning_effort, enable_thinking=enable_thinking)
        wire = normalize_inkling_wire_effort(eff)
        hf_prompt = build_inkling_hf_prompt(
            user_prompt,
            reasoning_effort=wire,
            include_image=include_image,
            prefill_direct_text=False,
            system_prompt=system_prompt,
            tool_declarations=tool_declarations,
        )
        vllm_prompt = build_inkling_vllm_prompt(
            user_prompt,
            reasoning_effort=wire,
            include_image=include_image,
            prefill_direct_text=False,
            system_prompt=system_prompt,
            tool_declarations=tool_declarations,
        )
        return hf_prompt, vllm_prompt

    n_imgs = int(image_count) if image_count is not None else (1 if include_image else 0)
    if n_imgs > 0:
        content: Any = [{"type": "image"} for _ in range(n_imgs)] + [
            {"type": "text", "text": user_prompt}
        ]
    else:
        content = user_prompt
    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": content})
    rendered = render_family_chat_prompt(
        adapter,
        processor,
        messages,
        reasoning_effort=reasoning_effort,
        enable_thinking=enable_thinking,
        raw_completion=False,
        preserve_thinking=preserve_thinking,
        tools=tool_declarations,
    )
    return rendered, rendered


# ---------------------------------------------------------------------------
# Verified HF -> vLLM adapter export (Inkling remap vs native HF PEFT pass-through)
# ---------------------------------------------------------------------------


def _assert_no_vision_keys(
    keys: Sequence[Any],
    *,
    context: str,
    allow_vision_lora: bool = False,
) -> None:
    for key in keys:
        if not isinstance(key, str) or not key:
            raise ValueError(f"Invalid empty or non-string {context} entry: {key!r}")
        if allow_vision_lora:
            continue
        lower = key.lower()
        if "vision" in lower or "visual" in lower:
            raise ValueError(f"Vision key is not permitted in language {context}: {key!r}")


def _extract_native_target_modules(
    cfg: Mapping[str, Any],
    tensor_keys: Sequence[str],
    *,
    allow_vision_lora: bool = False,
) -> list[str]:
    modules_to_save = cfg.get("modules_to_save")
    if isinstance(modules_to_save, str):
        _assert_no_vision_keys(
            [modules_to_save], context="modules_to_save", allow_vision_lora=allow_vision_lora
        )
    elif isinstance(modules_to_save, Sequence):
        _assert_no_vision_keys(
            list(modules_to_save), context="modules_to_save", allow_vision_lora=allow_vision_lora
        )
    elif modules_to_save is not None:
        raise ValueError("adapter_config.json modules_to_save must be a sequence, string, or null")

    raw = cfg.get("target_modules")
    if isinstance(raw, str):
        items: list[Any] = [raw]
    elif isinstance(raw, Sequence):
        items = list(raw)
    elif raw is None:
        derived = {
            k.rsplit(".lora_", 1)[0].removeprefix("base_model.model.")
            for k in tensor_keys
            if ".lora_" in k
        }
        items = sorted(derived)
    else:
        raise ValueError("adapter_config.json target_modules must be a sequence, string, or null")
    if not items:
        raise ValueError("adapter_config.json target_modules cannot be empty")
    _assert_no_vision_keys(items, context="target_modules", allow_vision_lora=allow_vision_lora)
    return sorted(set(items))


def _export_native_hf_peft_passthrough(
    hf_dir: Path | str,
    vllm_dir: Path | str,
    adapter: ModelFamilyAdapter,
    *,
    overwrite: bool = False,
    allow_vision_lora: bool = False,
) -> dict[str, Any]:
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

    tensors, _metadata, payload = _parse_safetensors_bytes(source_weights_bytes)
    _assert_no_vision_keys(
        list(tensors.keys()),
        context="LoRA tensor key",
        allow_vision_lora=allow_vision_lora,
    )
    recorded_targets = _extract_native_target_modules(
        cfg, list(tensors.keys()), allow_vision_lora=allow_vision_lora
    )

    payload_sha256 = hashlib.sha256(payload).hexdigest()
    manifest: dict[str, Any] = {
        "schema_version": _EXPORT_MANIFEST_SCHEMA,
        "format": NATIVE_VLLM_EXPORT_FORMAT,
        "model_family": adapter.name,
        "passthrough": True,
        "tensor_count": len(tensors),
        "payload_bytes": len(payload),
        "payload_sha256": payload_sha256,
        "target_modules": recorded_targets,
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
                "bytes": len(source_weights_bytes),
                "sha256": _sha256_bytes(source_weights_bytes),
            },
            "adapter_config.json": {
                "bytes": len(source_config_bytes),
                "sha256": _sha256_bytes(source_config_bytes),
            },
        },
    }
    if allow_vision_lora:
        manifest["allow_vision_lora"] = True
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")

    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f".{dest_dir.name}.tmp-", dir=dest_dir.parent))
    try:
        (tmp_dir / "adapter_model.safetensors").write_bytes(source_weights_bytes)
        (tmp_dir / "adapter_config.json").write_bytes(source_config_bytes)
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


def _verify_native_hf_peft_passthrough(
    vllm_dir: Path | str,
    *,
    expected_hf_dir: Path | str | None = None,
    expected_family: ModelFamilyAdapter | None = None,
    allow_vision_lora: bool | None = None,
) -> dict[str, Any]:
    root = Path(vllm_dir)
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Exported vLLM adapter must be a real directory: {root}")
    manifest_path = root / "remap_manifest.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise ValueError(f"Missing remap_manifest.json in {root}")
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != _EXPORT_MANIFEST_SCHEMA
        or manifest.get("format") != NATIVE_VLLM_EXPORT_FORMAT
    ):
        raise ValueError("Unsupported or malformed native vLLM pass-through manifest")
    if expected_family is not None and manifest.get("model_family") not in (
        None,
        expected_family.name,
    ):
        raise ValueError(
            f"Export manifest model_family {manifest.get('model_family')!r} disagrees with "
            f"expected {expected_family.name!r}"
        )

    effective_allow_vision = (
        bool(manifest.get("allow_vision_lora", False))
        if allow_vision_lora is None
        else bool(allow_vision_lora)
    )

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
            raise ValueError(f"Missing or non-regular exported adapter file: {name}")
        data = path.read_bytes()
        entry = output_files[name]
        if (
            not isinstance(entry, dict)
            or len(data) != entry.get("bytes")
            or _sha256_bytes(data) != entry.get("sha256")
        ):
            raise ValueError(f"Exported adapter integrity mismatch for {name}")
        raw_files[name] = data

    tensors, _metadata, payload = _parse_safetensors_bytes(raw_files["adapter_model.safetensors"])
    if len(tensors) != manifest.get("tensor_count"):
        raise ValueError("Exported adapter tensor count disagrees with manifest")
    if len(payload) != manifest.get("payload_bytes") or _sha256_bytes(payload) != manifest.get(
        "payload_sha256"
    ):
        raise ValueError("Exported adapter tensor payload digest disagrees with manifest")
    _assert_no_vision_keys(
        list(tensors.keys()),
        context="exported adapter key",
        allow_vision_lora=effective_allow_vision,
    )

    cfg = json.loads(raw_files["adapter_config.json"].decode("utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError("Exported adapter_config.json must be a JSON object")
    recorded_targets = _extract_native_target_modules(
        cfg, list(tensors.keys()), allow_vision_lora=effective_allow_vision
    )
    if manifest.get("target_modules") != recorded_targets:
        raise ValueError("Exported adapter target_modules disagrees with manifest")

    if expected_hf_dir is not None:
        hf_root = Path(expected_hf_dir)
        source_files = manifest.get("source_files", {})
        for name in sorted(expected_members):
            src_data = (hf_root / name).read_bytes()
            entry = source_files.get(name, {})
            if len(src_data) != entry.get("bytes") or _sha256_bytes(src_data) != entry.get(
                "sha256"
            ):
                raise ValueError(f"Source HF adapter {name} disagrees with export manifest")
        src_tensors, _src_meta, src_payload = _parse_safetensors_bytes(
            (hf_root / "adapter_model.safetensors").read_bytes()
        )
        if len(src_tensors) != len(tensors):
            raise ValueError("HF and exported vLLM adapter tensor counts differ")
        if _sha256_bytes(src_payload) != _sha256_bytes(payload):
            raise ValueError("HF and exported vLLM adapter raw tensor payloads differ")
        if set(src_tensors) != set(tensors):
            raise ValueError("HF and exported vLLM pass-through adapter keys differ")

    return {
        "verified": True,
        "format": NATIVE_VLLM_EXPORT_FORMAT,
        "tensor_count": len(tensors),
        "target_modules": recorded_targets,
        "payload_sha256": manifest["payload_sha256"],
        "manifest_sha256": _sha256_bytes(manifest_bytes),
        "allow_vision_lora": effective_allow_vision,
    }


def export_vllm_adapter(
    hf_dir: Path | str,
    vllm_dir: Path | str,
    family: ModelFamilyAdapter | str,
    *,
    overwrite: bool = False,
    allow_vision_lora: bool = False,
) -> dict[str, Any]:
    """Export a vLLM-ready adapter copy with verified manifest for any supported family."""
    adapter = get_model_family(family)
    if adapter.requires_vllm_key_remap:
        return remap_hf_lora_to_vllm(hf_dir, vllm_dir, overwrite=overwrite)
    return _export_native_hf_peft_passthrough(
        hf_dir,
        vllm_dir,
        adapter,
        overwrite=overwrite,
        allow_vision_lora=allow_vision_lora,
    )


def verify_vllm_adapter_export(
    vllm_dir: Path | str,
    family: ModelFamilyAdapter | str | None = None,
    *,
    expected_hf_dir: Path | str | None = None,
    allow_vision_lora: bool | None = None,
) -> dict[str, Any]:
    """Verify an exported vLLM adapter (Inkling remap, native pass-through, or registered ext)."""
    adapter = get_model_family(family) if family is not None else None
    root = Path(vllm_dir)
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Exported vLLM adapter must be a real directory: {root}")
    manifest_path = root / "remap_manifest.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise ValueError(f"Missing remap_manifest.json in {root}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("Malformed remap_manifest.json")
    fmt = manifest.get("format")

    if isinstance(fmt, str) and fmt in _EXTRA_EXPORT_VERIFIERS:
        return _EXTRA_EXPORT_VERIFIERS[fmt](
            vllm_dir, expected_hf_dir=expected_hf_dir, expected_family=adapter
        )

    if adapter is not None:
        expected_fmt = (
            INKLING_VLLM_EXPORT_FORMAT
            if adapter.requires_vllm_key_remap
            else NATIVE_VLLM_EXPORT_FORMAT
        )
        if fmt != expected_fmt:
            raise ValueError(
                f"Export manifest format {fmt!r} does not match family {adapter.name!r} "
                f"(expected {expected_fmt!r})"
            )

    if fmt == INKLING_VLLM_EXPORT_FORMAT:
        result = verify_vllm_adapter_remap(vllm_dir, expected_hf_dir=expected_hf_dir)
        return {"format": INKLING_VLLM_EXPORT_FORMAT, **result}
    if fmt == NATIVE_VLLM_EXPORT_FORMAT:
        return _verify_native_hf_peft_passthrough(
            vllm_dir,
            expected_hf_dir=expected_hf_dir,
            expected_family=adapter,
            allow_vision_lora=allow_vision_lora,
        )
    raise ValueError(f"Unsupported vLLM adapter export manifest format: {fmt!r}")
