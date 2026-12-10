"""Token-level and message-level completers backed by ``nlop.service.SamplingClient``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from nlop.cookbook._protocols import (
    SamplingClientProtocol,
    make_model_input,
    make_sampling_params,
    resolve_future,
)
from nlop.cookbook.renderers import Message, Renderer


@dataclass(frozen=True)
class TokenCompletion:
    """Single sampled token sequence with logprobs and optional MoE routing trace."""

    tokens: tuple[int, ...]
    logprobs: tuple[float, ...] | None = None
    stop_reason: str = "stop"
    text: str | None = None
    routed_experts: Any = None
    routed_experts_blob_ref: str | None = None


@dataclass(frozen=True)
class MessageCompletion:
    """Parsed assistant ``Message`` together with its raw token completion."""

    message: Message
    tokens: tuple[int, ...]
    logprobs: tuple[float, ...] | None = None
    stop_reason: str = "stop"
    routed_experts: Any = None
    routed_experts_blob_ref: str | None = None


@runtime_checkable
class TokenCompleter(Protocol):
    """Protocol for token-in / token-out policy sampling."""

    def complete(
        self,
        model_input: Any,
        stop: Sequence[int | str] = (),
    ) -> TokenCompletion: ...

    def __call__(
        self,
        model_input: Any,
        stop: Sequence[int | str] = (),
    ) -> TokenCompletion: ...


@runtime_checkable
class MessageCompleter(Protocol):
    """Protocol for chat-message policy sampling."""

    def complete(
        self,
        messages: Sequence[Message | Mapping[str, Any]],
    ) -> Message: ...

    def __call__(
        self,
        messages: Sequence[Message | Mapping[str, Any]],
    ) -> Message: ...


def _merge_sampling_params(
    base: Any,
    extra_stop: Sequence[int | str] = (),
    *,
    extra_stop_strings: Sequence[str] = (),
    extra_stop_token_ids: Sequence[int] = (),
    seed_override: int | None = None,
) -> Any:
    if base is None:
        base = make_sampling_params()

    stop_strs: list[str] = list(getattr(base, "stop", ()) or ())
    stop_ids: list[int] = list(getattr(base, "stop_token_ids", ()) or ())

    for item in extra_stop:
        if isinstance(item, bool):
            raise ValueError("Stop condition entries cannot be booleans")
        if isinstance(item, int):
            if item not in stop_ids:
                stop_ids.append(item)
        elif isinstance(item, str):
            if item not in stop_strs:
                stop_strs.append(item)
        else:
            raise TypeError(f"Unsupported stop condition entry: {item!r}")

    for s in extra_stop_strings:
        if s not in stop_strs:
            stop_strs.append(s)
    for tid in extra_stop_token_ids:
        if int(tid) not in stop_ids:
            stop_ids.append(int(tid))

    base_seed = getattr(base, "seed", None)
    return make_sampling_params(
        max_tokens=int(getattr(base, "max_tokens", 512)),
        temperature=float(getattr(base, "temperature", 1.0)),
        top_p=float(getattr(base, "top_p", 1.0)),
        top_k=int(getattr(base, "top_k", -1)),
        stop=tuple(stop_strs),
        stop_token_ids=tuple(stop_ids),
        seed=seed_override if seed_override is not None else base_seed,
        logprobs=bool(getattr(base, "logprobs", True)),
        logprobs_mode=getattr(base, "logprobs_mode", "raw"),
        return_routed_experts=bool(getattr(base, "return_routed_experts", False)),
    )


def _sequence_to_completion(seq: Any) -> TokenCompletion:
    raw_tokens = getattr(seq, "tokens", None)
    if raw_tokens is None and isinstance(seq, Mapping):
        raw_tokens = seq["tokens"]
    tokens = tuple(int(t) for t in (raw_tokens or ()))

    raw_lps = getattr(seq, "logprobs", None)
    if raw_lps is None and isinstance(seq, Mapping):
        raw_lps = seq.get("logprobs")
    logprobs = tuple(float(lp) for lp in raw_lps) if raw_lps is not None else None

    stop_reason = (
        str(seq.get("stop_reason", "stop"))
        if isinstance(seq, Mapping)
        else str(getattr(seq, "stop_reason", "stop"))
    )
    text = seq.get("text") if isinstance(seq, Mapping) else getattr(seq, "text", None)
    routed_experts = (
        seq.get("routed_experts")
        if isinstance(seq, Mapping)
        else getattr(seq, "routed_experts", None)
    )
    routed_experts_blob_ref = (
        seq.get("routed_experts_blob_ref")
        if isinstance(seq, Mapping)
        else getattr(seq, "routed_experts_blob_ref", None)
    )
    return TokenCompletion(
        tokens=tokens,
        logprobs=logprobs,
        stop_reason=stop_reason,
        text=text,
        routed_experts=routed_experts,
        routed_experts_blob_ref=routed_experts_blob_ref,
    )


class ServiceTokenCompleter:
    """Token completer backed by a ``SamplingClient``."""

    def __init__(
        self,
        sampling_client: SamplingClientProtocol,
        sampling_params: Any = None,
        *,
        timeout: float | None = None,
    ) -> None:
        self.sampling_client = sampling_client
        self.sampling_params = sampling_params or make_sampling_params()
        self.timeout = timeout

    def sample_many(
        self,
        model_input: Any,
        num_samples: int,
        stop: Sequence[int | str] = (),
        *,
        seed: int | None = None,
    ) -> list[TokenCompletion]:
        """Draw ``num_samples`` completions for ``model_input`` in one service call."""
        if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples < 1:
            raise ValueError("num_samples must be a positive integer")
        prompt = (
            model_input
            if hasattr(model_input, "to_ints")
            else make_model_input(model_input)
        )
        effective_params = _merge_sampling_params(
            self.sampling_params,
            stop,
            seed_override=seed,
        )
        future = self.sampling_client.sample(
            prompt,
            num_samples=num_samples,
            sampling_params=effective_params,
        )
        response = resolve_future(future, timeout=self.timeout)
        sequences = (
            response.get("sequences")
            if isinstance(response, Mapping)
            else getattr(response, "sequences", ())
        )
        if not sequences:
            raise RuntimeError("SamplingClient.sample returned zero sequences")
        return [_sequence_to_completion(seq) for seq in sequences]

    def complete(
        self,
        model_input: Any,
        stop: Sequence[int | str] = (),
        *,
        seed: int | None = None,
    ) -> TokenCompletion:
        """Draw one completion for ``model_input``."""
        return self.sample_many(model_input, num_samples=1, stop=stop, seed=seed)[0]

    def __call__(
        self,
        model_input: Any,
        stop: Sequence[int | str] = (),
    ) -> TokenCompletion:
        return self.complete(model_input, stop=stop)


class ServiceMessageCompleter:
    """Message completer rendering chat messages, sampling, and parsing assistant output."""

    def __init__(
        self,
        sampling_client: SamplingClientProtocol,
        renderer: Renderer,
        sampling_params: Any = None,
        *,
        timeout: float | None = None,
    ) -> None:
        self.sampling_client = sampling_client
        self.renderer = renderer
        self.sampling_params = _merge_sampling_params(
            sampling_params,
            extra_stop_strings=renderer.get_stop_sequences(),
            extra_stop_token_ids=renderer.get_stop_token_ids(),
        )
        self._token_completer = ServiceTokenCompleter(
            sampling_client=sampling_client,
            sampling_params=self.sampling_params,
            timeout=timeout,
        )

    def complete_with_details(
        self,
        messages: Sequence[Message | Mapping[str, Any]],
        *,
        role: str = "assistant",
        seed: int | None = None,
    ) -> MessageCompletion:
        """Render ``messages``, sample tokens, and return parsed message + raw details."""
        prompt_tokens = self.renderer.build_generation_prompt(messages, role=role)
        model_input = make_model_input(prompt_tokens)
        completion = self._token_completer.complete(model_input, seed=seed)
        parsed = self.renderer.parse_response(completion.tokens)
        return MessageCompletion(
            message=parsed,
            tokens=completion.tokens,
            logprobs=completion.logprobs,
            stop_reason=completion.stop_reason,
            routed_experts=completion.routed_experts,
            routed_experts_blob_ref=completion.routed_experts_blob_ref,
        )

    def complete(
        self,
        messages: Sequence[Message | Mapping[str, Any]],
        *,
        role: str = "assistant",
        seed: int | None = None,
    ) -> Message:
        """Render ``messages``, sample, and return the parsed assistant ``Message``."""
        return self.complete_with_details(messages, role=role, seed=seed).message

    def __call__(
        self,
        messages: Sequence[Message | Mapping[str, Any]],
    ) -> Message:
        return self.complete(messages)
