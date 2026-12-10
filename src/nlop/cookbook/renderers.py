"""Chat renderers, masking policies (``TrainOnWhat``), and pure-stdlib tokenization.

Provides ``tinker-cookbook``-style renderers delegating to ``nlop.model_families``
and ``nlop.inkling`` while maintaining exact prompt-prefix token invariance between
``build_generation_prompt`` and ``build_supervised_example``.

Pure-stdlib at import time: never imports ``torch``, ``transformers``, ``peft``,
``vllm``, ``numpy``, ``PIL``, ``safetensors``, or ``wandb``.
"""

from __future__ import annotations

import enum
import json
import math
import re
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from nlop.cookbook._protocols import (
    make_datum,
    make_model_input,
    make_tensor_data,
)
from nlop.inkling import (
    INKLING_END_MESSAGE_TOKEN,
    INKLING_END_SAMPLING_TOKEN,
    INKLING_EOS_TOKEN_ID,
    INKLING_INVOKE_TOOL_JSON_MARKER,
    INKLING_MODEL_MARKER,
    INKLING_SYSTEM_MARKER,
    INKLING_TEXT_MARKER,
    INKLING_THINKING_MARKER,
    INKLING_TOOL_MARKER,
    INKLING_USER_MARKER,
    INKLING_WIRE_MARKERS,
    normalize_inkling_wire_effort,
    parse_inkling_thinking_trace,
)
from nlop.model_families import (
    GLM5_STOP_TOKEN_IDS,
    QWEN35_STOP_TOKEN_IDS,
    parse_xml_think_trace,
)


class TrainOnWhat(str, enum.Enum):
    """Token supervision mask policy for supervised fine-tuning."""

    ALL_ASSISTANT_MESSAGES = "all_assistant_messages"
    LAST_ASSISTANT_MESSAGE = "last_assistant_message"
    ALL_TOKENS = "all_tokens"
    ALL_USER_AND_SYSTEM_MESSAGES = "all_user_and_system_messages"


@dataclass(frozen=True)
class Message:
    """One chat conversation turn."""

    role: str
    content: str
    thinking: str | None = None
    tool_calls: tuple[dict[str, Any], ...] | None = None
    tool_call_id: str | None = None
    trainable: bool | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.role, str) or not self.role.strip():
            raise ValueError("Message.role must be a non-empty string")
        if not isinstance(self.content, str):
            raise ValueError(f"Message.content must be a string, got {type(self.content).__name__}")
        if self.thinking is not None and not isinstance(self.thinking, str):
            raise ValueError("Message.thinking must be a string or None")
        if self.tool_calls is not None:
            if isinstance(self.tool_calls, (str, bytes)) or not isinstance(
                self.tool_calls, Sequence
            ):
                raise ValueError("Message.tool_calls must be a sequence of mappings or None")
            normalized: list[dict[str, Any]] = []
            for idx, call in enumerate(self.tool_calls):
                if not isinstance(call, Mapping):
                    raise ValueError(f"Message.tool_calls[{idx}] must be a mapping")
                normalized.append(dict(call))
            object.__setattr__(self, "tool_calls", tuple(normalized))
        if self.tool_call_id is not None and not isinstance(self.tool_call_id, str):
            raise ValueError("Message.tool_call_id must be a string or None")
        if self.trainable is not None and not isinstance(self.trainable, bool):
            raise ValueError("Message.trainable must be a bool or None")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.thinking is not None:
            out["thinking"] = self.thinking
        if self.tool_calls is not None:
            out["tool_calls"] = [dict(c) for c in self.tool_calls]
        if self.tool_call_id is not None:
            out["tool_call_id"] = self.tool_call_id
        if self.trainable is not None:
            out["trainable"] = self.trainable
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Message:
        if not isinstance(data, Mapping):
            raise ValueError(f"Expected mapping for Message, got {type(data).__name__}")
        raw_content = data.get("content")
        return cls(
            role=str(data["role"]),
            content="" if raw_content is None else str(raw_content),
            thinking=data.get("thinking"),
            tool_calls=data.get("tool_calls"),
            tool_call_id=data.get("tool_call_id"),
            trainable=data.get("trainable"),
        )


def coerce_message(item: Message | Mapping[str, Any]) -> Message:
    """Normalize a ``Message`` or chat dict into a ``Message``."""
    if isinstance(item, Message):
        return item
    if isinstance(item, Mapping):
        return Message.from_dict(item)
    raise TypeError(f"Expected Message or mapping, got {type(item).__name__}")


def coerce_messages(messages: Sequence[Message | Mapping[str, Any]]) -> list[Message]:
    """Normalize a non-empty sequence of chat messages."""
    if isinstance(messages, (str, bytes, bytearray)) or not isinstance(messages, Sequence):
        raise TypeError("messages must be a sequence of Message or dict objects")
    if not messages:
        raise ValueError("messages must be non-empty")
    return [coerce_message(m) for m in messages]


@runtime_checkable
class TokenizerProtocol(Protocol):
    """Minimal tokenizer interface compatible with HuggingFace & reference tokenizers."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...

    def decode(self, ids: Sequence[int]) -> str: ...


def _encode_text(tokenizer: TokenizerProtocol, text: str) -> list[int]:
    if not text:
        return []
    try:
        tokens = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        tokens = tokenizer.encode(text)
    return [int(t) for t in tokens]


def _resolve_special_token_id(tokenizer: Any, token: str) -> int | None:
    if hasattr(tokenizer, "token_to_id") and callable(tokenizer.token_to_id):
        tid = tokenizer.token_to_id(token)
        if isinstance(tid, int) and not isinstance(tid, bool):
            return tid
    if hasattr(tokenizer, "convert_tokens_to_ids") and callable(tokenizer.convert_tokens_to_ids):
        tid = tokenizer.convert_tokens_to_ids(token)
        unk = getattr(tokenizer, "unk_token_id", None)
        if isinstance(tid, int) and not isinstance(tid, bool) and tid >= 0 and tid != unk:
            return tid
    encoded = _encode_text(tokenizer, token)
    if len(encoded) == 1:
        return encoded[0]
    return None


_DEFAULT_SPECIAL_TOKENS: tuple[str, ...] = tuple(
    dict.fromkeys(
        (
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
            "<|system|>",
            "<|user|>",
            "<|assistant|>",
            "<|observation|>",
            "[gMASK]",
            "<sop>",
            "<think>",
            "</think>",
            "<|vision_start|>",
            "<|vision_end|>",
            "<|image_pad|>",
            *INKLING_WIRE_MARKERS,
        )
    )
)


class ByteLevelReferenceTokenizer:
    """Deterministic, lossless, pure-stdlib byte + special-token tokenizer.

    Token IDs ``0..255`` represent raw UTF-8 bytes, and token IDs ``256+``
    represent registered special chat/wire markers. Suitable for deterministic
    CPU testing and ``ReferenceCPUEngine`` runs without external tokenizer assets.
    """

    def __init__(
        self,
        *,
        special_tokens: Sequence[str] | None = None,
        extra_special_tokens: Sequence[str] = (),
        eos_token: str = "<|im_end|>",
    ) -> None:
        base = _DEFAULT_SPECIAL_TOKENS if special_tokens is None else tuple(special_tokens)
        ordered = tuple(dict.fromkeys([*base, *extra_special_tokens]))
        for tok in ordered:
            if not isinstance(tok, str) or not tok:
                raise ValueError(f"Special token must be a non-empty string, got {tok!r}")

        self._tok_to_id: dict[str, int] = {tok: 256 + i for i, tok in enumerate(ordered)}
        self._id_to_tok: dict[int, str] = {tid: tok for tok, tid in self._tok_to_id.items()}
        self._eos_token = eos_token
        self._eos_token_id = self._tok_to_id.get(eos_token, 256)

        if ordered:
            by_len = sorted(ordered, key=len, reverse=True)
            self._split_re: re.Pattern[str] | None = re.compile(
                "(" + "|".join(re.escape(tok) for tok in by_len) + ")"
            )
        else:
            self._split_re = None

    @property
    def vocab_size(self) -> int:
        return 256 + len(self._tok_to_id)

    @property
    def eos_token(self) -> str:
        return self._eos_token

    @property
    def eos_token_id(self) -> int:
        return self._eos_token_id

    @property
    def special_tokens(self) -> dict[str, int]:
        return dict(self._tok_to_id)

    def token_to_id(self, token: str) -> int | None:
        return self._tok_to_id.get(token)

    def id_to_token(self, token_id: int) -> str | None:
        return self._id_to_tok.get(token_id)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        if not isinstance(text, str):
            raise TypeError(f"Expected str, got {type(text).__name__}")
        if not text:
            return []
        if self._split_re is None:
            return list(text.encode("utf-8"))
        tokens: list[int] = []
        for part in self._split_re.split(text):
            if not part:
                continue
            special_id = self._tok_to_id.get(part)
            if special_id is not None:
                tokens.append(special_id)
            else:
                tokens.extend(part.encode("utf-8"))
        return tokens

    def decode(self, ids: Sequence[int]) -> str:
        out: list[str] = []
        byte_buf = bytearray()

        def _flush_bytes() -> None:
            if byte_buf:
                out.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for raw_id in ids:
            if isinstance(raw_id, bool) or not isinstance(raw_id, int):
                raise ValueError(f"Token id must be int, got {raw_id!r}")
            if 0 <= raw_id < 256:
                byte_buf.append(raw_id)
            elif raw_id in self._id_to_tok:
                _flush_bytes()
                out.append(self._id_to_tok[raw_id])
            else:
                raise ValueError(f"Token id {raw_id} out of vocabulary range [0, {self.vocab_size})")
        _flush_bytes()
        return "".join(out)


def datum_from_tokens_weights(
    tokens: Sequence[int],
    weights: Sequence[float],
) -> Any:
    """Build a shifted next-token supervised ``Datum`` matching Tinker's exact layout.

    Given token sequence ``tokens`` of length ``N >= 2`` and per-token supervision
    ``weights`` of length ``N``:

    - ``model_input`` = ``ModelInput.from_ints(tokens[:-1])``
    - ``target_tokens`` = ``TensorData(tokens[1:], dtype="int64")``
    - ``weights`` = ``TensorData(weights[1:], dtype="float32")``
    """
    if isinstance(tokens, (str, bytes, bytearray)) or not isinstance(tokens, Sequence):
        raise TypeError("tokens must be a sequence of ints")
    if isinstance(weights, (str, bytes, bytearray)) or not isinstance(weights, Sequence):
        raise TypeError("weights must be a sequence of floats")
    if len(tokens) != len(weights):
        raise ValueError(f"tokens length ({len(tokens)}) != weights length ({len(weights)})")
    if len(tokens) < 2:
        raise ValueError("datum_from_tokens_weights requires at least 2 tokens")

    clean_tokens: list[int] = []
    clean_weights: list[float] = []
    for idx, (tok, w) in enumerate(zip(tokens, weights)):
        if isinstance(tok, bool) or not isinstance(tok, int):
            raise ValueError(f"tokens[{idx}] must be an int, got {tok!r}")
        if isinstance(w, bool) or not isinstance(w, (int, float)):
            raise ValueError(f"weights[{idx}] must be a finite float, got {w!r}")
        fw = float(w)
        if not math.isfinite(fw) or fw < 0.0:
            raise ValueError(f"weights[{idx}] must be finite and non-negative, got {w!r}")
        clean_tokens.append(tok)
        clean_weights.append(fw)

    return make_datum(
        model_input=make_model_input(clean_tokens[:-1]),
        loss_fn_inputs={
            "target_tokens": make_tensor_data(clean_tokens[1:], dtype="int64"),
            "weights": make_tensor_data(clean_weights[1:], dtype="float32"),
        },
    )


def _format_tool_calls_xml(tool_calls: Sequence[Mapping[str, Any]] | None) -> str:
    if not tool_calls:
        return ""
    blocks = [
        f"<tool_call>\n{json.dumps(dict(call), sort_keys=True, ensure_ascii=False)}\n</tool_call>"
        for call in tool_calls
    ]
    return "\n".join(blocks)


def _should_train_message(
    message: Message,
    idx: int,
    last_assistant_idx: int,
    train_on_what: TrainOnWhat,
) -> bool:
    if message.trainable is not None:
        return message.trainable
    if train_on_what == TrainOnWhat.ALL_TOKENS:
        return True
    if train_on_what == TrainOnWhat.ALL_ASSISTANT_MESSAGES:
        return message.role == "assistant"
    if train_on_what == TrainOnWhat.LAST_ASSISTANT_MESSAGE:
        return idx == last_assistant_idx
    if train_on_what == TrainOnWhat.ALL_USER_AND_SYSTEM_MESSAGES:
        return message.role in ("user", "system")
    raise ValueError(f"Unsupported train_on_what: {train_on_what!r}")


class Renderer(ABC):
    """Base chat/conversation renderer with exact supervised token masking."""

    name: str = "base"

    def __init__(self, tokenizer: TokenizerProtocol) -> None:
        self.tokenizer = tokenizer

    def _render_prefix(self, messages: Sequence[Message]) -> str:
        del messages
        return ""

    @abstractmethod
    def _render_message_parts(
        self,
        message: Message,
        idx: int,
        messages: Sequence[Message],
        *,
        is_last_assistant: bool,
        include_thinking: bool,
        has_next: bool = False,
    ) -> tuple[str, str, str]:
        """Return ``(header, trainable_body_and_stop, trailing_separator)``."""

    @abstractmethod
    def _render_generation_suffix(self, messages: Sequence[Message], role: str) -> str:
        """Return the generation prompt header appended for ``role``."""

    @abstractmethod
    def parse_response(self, tokens: Sequence[int]) -> Message:
        """Parse generated completion tokens into a structured assistant ``Message``."""

    @abstractmethod
    def get_stop_sequences(self) -> tuple[str, ...]:
        """Return stop strings terminating assistant generation."""

    def get_stop_token_ids(self) -> tuple[int, ...]:
        """Return atomic stop token IDs resolved from ``self.tokenizer`` when available."""
        ids: list[int] = []
        for seq in self.get_stop_sequences():
            tid = _resolve_special_token_id(self.tokenizer, seq)
            if tid is not None and tid not in ids:
                ids.append(tid)
        return tuple(ids)

    def _history_includes_thinking(self) -> bool:
        return True

    def build_generation_prompt(
        self,
        messages: Sequence[Message | Mapping[str, Any]],
        role: str = "assistant",
    ) -> list[int]:
        """Render ``messages`` plus a generation prompt header for ``role`` into token IDs."""
        if not isinstance(role, str) or not role.strip():
            raise ValueError("role must be a non-empty string")
        msgs = coerce_messages(messages)
        tokens: list[int] = []
        tokens.extend(_encode_text(self.tokenizer, self._render_prefix(msgs)))
        include_hist_thinking = self._history_includes_thinking()
        for idx, msg in enumerate(msgs):
            header, body, sep = self._render_message_parts(
                msg,
                idx,
                msgs,
                is_last_assistant=False,
                include_thinking=include_hist_thinking,
                has_next=True,
            )
            tokens.extend(_encode_text(self.tokenizer, header))
            tokens.extend(_encode_text(self.tokenizer, body))
            tokens.extend(_encode_text(self.tokenizer, sep))
        tokens.extend(_encode_text(self.tokenizer, self._render_generation_suffix(msgs, role)))
        return tokens

    def build_generation_prompt_model_input(
        self,
        messages: Sequence[Message | Mapping[str, Any]],
        role: str = "assistant",
    ) -> Any:
        """Render generation prompt directly as a ``ModelInput``."""
        return make_model_input(self.build_generation_prompt(messages, role=role))

    def build_supervised_example(
        self,
        messages: Sequence[Message | Mapping[str, Any]],
        train_on_what: TrainOnWhat | str = TrainOnWhat.LAST_ASSISTANT_MESSAGE,
    ) -> tuple[list[int], list[float]]:
        """Render ``messages`` into ``(tokens, weights)`` according to ``train_on_what``."""
        policy = (
            train_on_what
            if isinstance(train_on_what, TrainOnWhat)
            else TrainOnWhat(str(train_on_what))
        )
        msgs = coerce_messages(messages)
        last_assistant_idx = -1
        for idx, msg in enumerate(msgs):
            if msg.role == "assistant":
                last_assistant_idx = idx

        tokens: list[int] = []
        weights: list[float] = []

        prefix_toks = _encode_text(self.tokenizer, self._render_prefix(msgs))
        prefix_weight = 1.0 if policy == TrainOnWhat.ALL_TOKENS else 0.0
        tokens.extend(prefix_toks)
        weights.extend([prefix_weight] * len(prefix_toks))

        include_hist_thinking = self._history_includes_thinking()
        for idx, msg in enumerate(msgs):
            is_last_asst = idx == last_assistant_idx
            train_body = _should_train_message(msg, idx, last_assistant_idx, policy)
            train_structural = policy == TrainOnWhat.ALL_TOKENS and msg.trainable is not False
            include_thinking = is_last_asst or include_hist_thinking or train_body
            header, body, sep = self._render_message_parts(
                msg,
                idx,
                msgs,
                is_last_assistant=is_last_asst,
                include_thinking=include_thinking,
                has_next=(idx < len(msgs) - 1),
            )

            h_toks = _encode_text(self.tokenizer, header)
            b_toks = _encode_text(self.tokenizer, body)
            s_toks = _encode_text(self.tokenizer, sep)

            tokens.extend(h_toks)
            weights.extend([1.0 if train_structural else 0.0] * len(h_toks))

            tokens.extend(b_toks)
            weights.extend([1.0 if train_body else 0.0] * len(b_toks))

            tokens.extend(s_toks)
            weights.extend([1.0 if train_structural else 0.0] * len(s_toks))

        return tokens, weights

    def build_supervised_datum(
        self,
        messages: Sequence[Message | Mapping[str, Any]],
        train_on_what: TrainOnWhat | str = TrainOnWhat.LAST_ASSISTANT_MESSAGE,
    ) -> Any:
        """Render ``messages`` directly into a shifted supervised ``Datum``."""
        tokens, weights = self.build_supervised_example(messages, train_on_what=train_on_what)
        return datum_from_tokens_weights(tokens, weights)


class ChatMLRenderer(Renderer):
    """Standard ChatML (``<|im_start|>role\\n...<|im_end|>\\n``) renderer."""

    name = "chatml"

    def __init__(
        self,
        tokenizer: TokenizerProtocol,
        *,
        stop_token_ids: Sequence[int] | None = None,
    ) -> None:
        super().__init__(tokenizer)
        self._explicit_stop_token_ids = (
            tuple(int(t) for t in stop_token_ids) if stop_token_ids is not None else None
        )

    def _render_message_parts(
        self,
        message: Message,
        idx: int,
        messages: Sequence[Message],
        *,
        is_last_assistant: bool,
        include_thinking: bool,
        has_next: bool = False,
    ) -> tuple[str, str, str]:
        del idx, messages, is_last_assistant
        header = f"<|im_start|>{message.role}\n"
        body_chunks: list[str] = []
        if include_thinking and message.thinking:
            body_chunks.append(f"<think>\n{message.thinking}\n</think>\n")
        if message.content:
            body_chunks.append(message.content)
        tool_block = _format_tool_calls_xml(message.tool_calls)
        if tool_block:
            if body_chunks:
                body_chunks.append("\n")
            body_chunks.append(tool_block)
        body = "".join(body_chunks) + "<|im_end|>"
        sep = "\n" if has_next or message.role != "assistant" else ""
        return header, body, sep

    def _render_generation_suffix(self, messages: Sequence[Message], role: str) -> str:
        del messages
        return f"<|im_start|>{role}\n"

    def get_stop_sequences(self) -> tuple[str, ...]:
        return ("<|im_end|>", "<|endoftext|>")

    def get_stop_token_ids(self) -> tuple[int, ...]:
        if self._explicit_stop_token_ids is not None:
            return self._explicit_stop_token_ids
        return super().get_stop_token_ids()

    def parse_response(self, tokens: Sequence[int]) -> Message:
        raw = self.tokenizer.decode(tokens)
        text = raw
        for marker in self.get_stop_sequences():
            if marker in text:
                text = text.split(marker, 1)[0]
        if "<think>" in text or "</think>" in text:
            parsed = parse_xml_think_trace(text, prefilled_open=False)
            return Message(
                role="assistant",
                content="" if parsed.truncated_in_thinking else parsed.final_text,
                thinking=parsed.thinking_text or None,
            )
        return Message(role="assistant", content=text.strip())


class Qwen35Renderer(Renderer):
    """Qwen3.5 / 3.6 / 3.8 ChatML + ``<think>`` renderer aligned with ``nlop.model_families``."""

    name = "qwen35"

    def __init__(
        self,
        tokenizer: TokenizerProtocol,
        *,
        enable_thinking: bool = True,
        strip_thinking_from_history: bool = True,
        stop_token_ids: Sequence[int] | None = None,
    ) -> None:
        super().__init__(tokenizer)
        self.enable_thinking = bool(enable_thinking)
        self.strip_thinking_from_history = bool(strip_thinking_from_history)
        self._explicit_stop_token_ids = (
            tuple(int(t) for t in stop_token_ids) if stop_token_ids is not None else None
        )

    def _history_includes_thinking(self) -> bool:
        return not self.strip_thinking_from_history

    def _render_message_parts(
        self,
        message: Message,
        idx: int,
        messages: Sequence[Message],
        *,
        is_last_assistant: bool,
        include_thinking: bool,
        has_next: bool = False,
    ) -> tuple[str, str, str]:
        del idx, messages
        sep = "\n" if has_next or message.role != "assistant" else ""
        if message.role != "assistant":
            return f"<|im_start|>{message.role}\n", f"{message.content}<|im_end|>", sep

        tool_block = _format_tool_calls_xml(message.tool_calls)
        content = message.content
        if tool_block:
            content = f"{content}\n{tool_block}" if content else tool_block

        if is_last_assistant and not has_next:
            if self.enable_thinking:
                header = "<|im_start|>assistant\n<think>\n"
                thought = f"{message.thinking}\n" if message.thinking else "\n"
                body = f"{thought}</think>\n\n{content}<|im_end|>"
            else:
                header = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
                body = f"{content}<|im_end|>"
            return header, body, sep

        header = "<|im_start|>assistant\n"
        if include_thinking and message.thinking:
            body = f"<think>\n{message.thinking}\n</think>\n\n{content}<|im_end|>"
        else:
            body = f"{content}<|im_end|>"
        return header, body, sep

    def _render_generation_suffix(self, messages: Sequence[Message], role: str) -> str:
        del messages
        if role != "assistant":
            return f"<|im_start|>{role}\n"
        think_suffix = "<think>\n" if self.enable_thinking else "<think>\n\n</think>\n\n"
        return f"<|im_start|>assistant\n{think_suffix}"

    def get_stop_sequences(self) -> tuple[str, ...]:
        return ("<|im_end|>", "<|endoftext|>")

    def get_stop_token_ids(self) -> tuple[int, ...]:
        if self._explicit_stop_token_ids is not None:
            return self._explicit_stop_token_ids
        resolved = super().get_stop_token_ids()
        return resolved if resolved else QWEN35_STOP_TOKEN_IDS

    def parse_response(self, tokens: Sequence[int]) -> Message:
        raw = self.tokenizer.decode(tokens)
        parsed = parse_xml_think_trace(raw, prefilled_open=self.enable_thinking)
        return Message(
            role="assistant",
            content="" if parsed.truncated_in_thinking else parsed.final_text,
            thinking=parsed.thinking_text or None,
        )


class GLM5Renderer(Renderer):
    """GLM-5 Next (``[gMASK]<sop>``) renderer aligned with ``nlop.model_families``."""

    name = "glm5"

    def __init__(
        self,
        tokenizer: TokenizerProtocol,
        *,
        enable_thinking: bool = True,
        strip_thinking_from_history: bool = True,
        assistant_eos_token: str = "<|user|>",
        stop_token_ids: Sequence[int] | None = None,
    ) -> None:
        super().__init__(tokenizer)
        self.enable_thinking = bool(enable_thinking)
        self.strip_thinking_from_history = bool(strip_thinking_from_history)
        self.assistant_eos_token = str(assistant_eos_token)
        self._explicit_stop_token_ids = (
            tuple(int(t) for t in stop_token_ids) if stop_token_ids is not None else None
        )

    def _history_includes_thinking(self) -> bool:
        return not self.strip_thinking_from_history

    def _render_prefix(self, messages: Sequence[Message]) -> str:
        del messages
        return "[gMASK]<sop>"

    def _render_message_parts(
        self,
        message: Message,
        idx: int,
        messages: Sequence[Message],
        *,
        is_last_assistant: bool,
        include_thinking: bool,
        has_next: bool = False,
    ) -> tuple[str, str, str]:
        prev_was_assistant_user_eos = (
            idx > 0
            and messages[idx - 1].role == "assistant"
            and self.assistant_eos_token == "<|user|>"
        )
        if message.role == "system":
            return "<|system|>\n", message.content, ""
        if message.role == "user":
            header = "\n" if prev_was_assistant_user_eos else "<|user|>\n"
            return header, message.content, ""
        if message.role == "tool":
            return "<|observation|>\n", message.content, ""
        if message.role != "assistant":
            return f"<|{message.role}|>\n", message.content, ""

        tool_block = _format_tool_calls_xml(message.tool_calls)
        content = message.content
        if tool_block:
            content = f"{content}\n{tool_block}" if content else tool_block

        if is_last_assistant and not has_next:
            if self.enable_thinking:
                header = "<|assistant|>\n<think>\n"
                thought = f"{message.thinking}\n" if message.thinking else ""
                body = f"{thought}</think>\n{content}{self.assistant_eos_token}"
            else:
                header = "<|assistant|>\n<think></think>\n"
                body = f"{content}{self.assistant_eos_token}"
            return header, body, ""

        header = "<|assistant|>\n"
        if include_thinking and message.thinking:
            body = f"<think>\n{message.thinking}\n</think>\n{content}{self.assistant_eos_token}"
        else:
            body = f"{content}{self.assistant_eos_token}"
        return header, body, ""

    def _render_generation_suffix(self, messages: Sequence[Message], role: str) -> str:
        if role == "user":
            if (
                messages
                and messages[-1].role == "assistant"
                and self.assistant_eos_token == "<|user|>"
            ):
                return "\n"
            return "<|user|>\n"
        if role != "assistant":
            return f"<|{role}|>\n"
        think_suffix = "<think>\n" if self.enable_thinking else "<think></think>\n"
        return f"<|assistant|>\n{think_suffix}"

    def get_stop_sequences(self) -> tuple[str, ...]:
        return ("<|endoftext|>", "<|user|>", "<|observation|>")

    def get_stop_token_ids(self) -> tuple[int, ...]:
        if self._explicit_stop_token_ids is not None:
            return self._explicit_stop_token_ids
        resolved = super().get_stop_token_ids()
        return resolved if resolved else GLM5_STOP_TOKEN_IDS

    def parse_response(self, tokens: Sequence[int]) -> Message:
        raw = self.tokenizer.decode(tokens)
        parsed = parse_xml_think_trace(raw, prefilled_open=self.enable_thinking)
        return Message(
            role="assistant",
            content="" if parsed.truncated_in_thinking else parsed.final_text,
            thinking=parsed.thinking_text or None,
        )


class InklingRenderer(Renderer):
    """Inkling-2 wire-protocol renderer delegating directly to ``nlop.inkling``."""

    name = "inkling"

    def __init__(
        self,
        tokenizer: TokenizerProtocol,
        *,
        reasoning_effort: str | float | int | None = "0.2",
        prefill_direct_text: bool = False,
        strip_thinking_from_history: bool = True,
        stop_token_ids: Sequence[int] | None = None,
    ) -> None:
        super().__init__(tokenizer)
        self.reasoning_effort = normalize_inkling_wire_effort(reasoning_effort)
        self.prefill_direct_text = bool(prefill_direct_text)
        self.strip_thinking_from_history = bool(strip_thinking_from_history)
        self._explicit_stop_token_ids = (
            tuple(int(t) for t in stop_token_ids) if stop_token_ids is not None else None
        )

    def _history_includes_thinking(self) -> bool:
        return not self.strip_thinking_from_history

    def _render_prefix(self, messages: Sequence[Message]) -> str:
        if (
            messages
            and messages[0].role == "system"
            and "Thinking effort level:" in messages[0].content
        ):
            return ""
        return (
            f"{INKLING_SYSTEM_MARKER}{INKLING_TEXT_MARKER}"
            f"Thinking effort level: {self.reasoning_effort}{INKLING_END_MESSAGE_TOKEN}"
        )

    def _render_message_parts(
        self,
        message: Message,
        idx: int,
        messages: Sequence[Message],
        *,
        is_last_assistant: bool,
        include_thinking: bool,
        has_next: bool = False,
    ) -> tuple[str, str, str]:
        del idx, messages, has_next
        if message.role == "system":
            return (
                f"{INKLING_SYSTEM_MARKER}{INKLING_TEXT_MARKER}",
                f"{message.content}{INKLING_END_MESSAGE_TOKEN}",
                "",
            )
        if message.role == "user":
            return (
                f"{INKLING_USER_MARKER}{INKLING_TEXT_MARKER}",
                f"{message.content}{INKLING_END_MESSAGE_TOKEN}",
                "",
            )
        if message.role == "tool":
            return (
                f"{INKLING_TOOL_MARKER}{INKLING_TEXT_MARKER}",
                f"{message.content}{INKLING_END_MESSAGE_TOKEN}",
                "",
            )
        if message.role != "assistant":
            return (
                f"{INKLING_USER_MARKER}{INKLING_TEXT_MARKER}",
                f"{message.content}{INKLING_END_MESSAGE_TOKEN}",
                "",
            )

        tool_suffix = ""
        if message.tool_calls:
            tool_suffix = "".join(
                f"{INKLING_INVOKE_TOOL_JSON_MARKER}"
                f"{json.dumps(dict(call), sort_keys=True, ensure_ascii=False)}"
                for call in message.tool_calls
            )

        if self.prefill_direct_text and is_last_assistant:
            header = f"{INKLING_MODEL_MARKER}{INKLING_TEXT_MARKER}"
            body = (
                f"{message.content}{tool_suffix}"
                f"{INKLING_END_MESSAGE_TOKEN}{INKLING_END_SAMPLING_TOKEN}"
            )
            return header, body, ""

        parts = [INKLING_MODEL_MARKER]
        if include_thinking and message.thinking:
            parts.append(f"{INKLING_THINKING_MARKER}{message.thinking}")
        parts.append(f"{INKLING_TEXT_MARKER}{message.content}{tool_suffix}")
        parts.append(f"{INKLING_END_MESSAGE_TOKEN}{INKLING_END_SAMPLING_TOKEN}")
        return "", "".join(parts), ""

    def _render_generation_suffix(self, messages: Sequence[Message], role: str) -> str:
        del messages
        if role == "assistant":
            if self.prefill_direct_text:
                return f"{INKLING_MODEL_MARKER}{INKLING_TEXT_MARKER}"
            return ""
        if role == "user":
            return f"{INKLING_USER_MARKER}{INKLING_TEXT_MARKER}"
        if role == "system":
            return f"{INKLING_SYSTEM_MARKER}{INKLING_TEXT_MARKER}"
        return f"{INKLING_TOOL_MARKER}{INKLING_TEXT_MARKER}"

    def get_stop_sequences(self) -> tuple[str, ...]:
        return (INKLING_END_SAMPLING_TOKEN,)

    def get_stop_token_ids(self) -> tuple[int, ...]:
        if self._explicit_stop_token_ids is not None:
            return self._explicit_stop_token_ids
        resolved = super().get_stop_token_ids()
        return resolved if resolved else (INKLING_EOS_TOKEN_ID,)

    def parse_response(self, tokens: Sequence[int]) -> Message:
        raw = self.tokenizer.decode(tokens)
        parsed = parse_inkling_thinking_trace(raw, prefilled_text=self.prefill_direct_text)
        return Message(
            role="assistant",
            content="" if parsed.truncated_in_thinking else parsed.final_text,
            thinking=parsed.thinking_text or None,
        )


class RoleColonRenderer(Renderer):
    """Simple ``Role: content`` plain-text renderer for base models and quick experiments."""

    name = "role_colon"

    def __init__(
        self,
        tokenizer: TokenizerProtocol,
        *,
        stop_sequence: str = "\n\n",
    ) -> None:
        super().__init__(tokenizer)
        if not isinstance(stop_sequence, str) or not stop_sequence:
            raise ValueError("stop_sequence must be a non-empty string")
        self.stop_sequence = stop_sequence

    @staticmethod
    def _role_label(role: str) -> str:
        return f"{role.strip().capitalize()}: "

    def _render_message_parts(
        self,
        message: Message,
        idx: int,
        messages: Sequence[Message],
        *,
        is_last_assistant: bool,
        include_thinking: bool,
        has_next: bool = False,
    ) -> tuple[str, str, str]:
        del idx, messages, is_last_assistant, has_next
        header = self._role_label(message.role)
        parts: list[str] = []
        if include_thinking and message.thinking:
            parts.append(f"<think>\n{message.thinking}\n</think>\n")
        parts.append(message.content)
        body = "".join(parts) + self.stop_sequence
        return header, body, ""

    def _render_generation_suffix(self, messages: Sequence[Message], role: str) -> str:
        del messages
        return self._role_label(role)

    def get_stop_sequences(self) -> tuple[str, ...]:
        if self.stop_sequence.strip():
            return (self.stop_sequence,)
        return ("\n\nUser:",)

    def parse_response(self, tokens: Sequence[int]) -> Message:
        raw = self.tokenizer.decode(tokens)
        text = raw
        for stop_seq in self.get_stop_sequences():
            if stop_seq in text:
                text = text.split(stop_seq, 1)[0]
        if "<think>" in text or "</think>" in text:
            parsed = parse_xml_think_trace(text, prefilled_open=False)
            return Message(
                role="assistant",
                content="" if parsed.truncated_in_thinking else parsed.final_text,
                thinking=parsed.thinking_text or None,
            )
        return Message(role="assistant", content=text.strip())


_RENDERER_REGISTRY: dict[str, type[Renderer]] = {
    "chatml": ChatMLRenderer,
    "qwen": ChatMLRenderer,
    "qwen35": Qwen35Renderer,
    "qwen3_5": Qwen35Renderer,
    "qwen3_5_moe": Qwen35Renderer,
    "qwen3.5": Qwen35Renderer,
    "glm5": GLM5Renderer,
    "glm5_next": GLM5Renderer,
    "glm-5": GLM5Renderer,
    "inkling": InklingRenderer,
    "inkling2": InklingRenderer,
    "inkling2_loop": InklingRenderer,
    "role_colon": RoleColonRenderer,
    "role-colon": RoleColonRenderer,
    "plain": RoleColonRenderer,
}

RENDERER_NAMES: tuple[str, ...] = ("chatml", "qwen35", "glm5", "inkling", "role_colon")


def get_renderer(
    name: str,
    tokenizer: TokenizerProtocol,
    **kwargs: Any,
) -> Renderer:
    """Instantiate a named renderer bound to ``tokenizer``."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Renderer name must be a non-empty string; supported: {RENDERER_NAMES}")
    key = name.strip().lower()
    cls = _RENDERER_REGISTRY.get(key)
    if cls is None:
        raise ValueError(
            f"Unsupported renderer {name!r}; expected one of {sorted(_RENDERER_REGISTRY)}"
        )
    return cls(tokenizer, **kwargs)
