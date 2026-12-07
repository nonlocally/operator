"""GLM-5.3-Flash (``glm5_next``) node-level patches, rendering, and vLLM LoRA export.

Encapsulates all live-B200 verified GLM-5.3-Flash invariants without touching
``model_families.py``, ``sft_lora/``, or ``rl_lora/``:
  1. Exact 13-projection HF KDA+MLA language-only LoRA suffixes (including
     ``.self_attn.forget_gate.f_a_proj`` and ``.self_attn.forget_gate.f_b_proj`` ->
     361 language Linear modules, 0 vision keys) and matching 13 vLLM leaf names.
  2. Memory-efficient ``chunk_kda_mem_efficient`` replacement for
     ``transformers.models.glm5_next.modeling_glm5_next.chunk_kimi_delta_attention``
     using ``torch.linalg.solve_triangular`` + per-chunk ``use_reentrant=False``
     checkpointing with exact pad/unpad for non-multiple-of-64 lengths.
  3. Strict ``reasoning_effort in {"low", "high", "max"}`` validation preventing
     GLM-5.3's silent Jinja upgrade to ``Reasoning Effort: Max``.
  4. Direct SFT & Thinking-RFT rendering preserving/appending assistant EOS
     ``<|user|>`` (token ``154827``) without doubling ``<|user|><|user|>`` and
     avoiding ``\\n+\\n`` BPE merges across the prompt boundary.
  5. Verified pure-Python/BF16 HF -> vLLM adapter export stripping
     ``.self_attn.forget_gate.`` -> ``.self_attn.``, casting tensors to ``BF16``,
     enforcing zero ``.forget_gate.`` / ``vision`` / ``visual`` keys, setting
     ``inference_mode=True``, and writing an atomic SHA-256 ``remap_manifest.json``.

Importing this module uses ONLY the Python standard library; ``torch``,
``transformers``, ``peft``, ``vllm``, ``numpy``, ``PIL``, ``safetensors``, and
``wandb`` are never imported at module import time.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import json
import math
import os
import shutil
import struct
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from nlop.inkling import (
    _encode_safetensors_bytes,
    _parse_safetensors_bytes,
    _sha256_bytes,
)
from nlop.inkling import (
    parse_glm5_tool_call as parse_glm5_tool_call,
)
from nlop.inkling import (
    parse_glm5_tool_calls as parse_glm5_tool_calls,
)
from nlop.model_families import register_vllm_export_verifier

# ---------------------------------------------------------------------------
# GLM-5.3-Flash constants (live-verified on 8xB200)
# ---------------------------------------------------------------------------

GLM5_ASSISTANT_EOS_TOKEN = "<|user|>"
GLM5_ASSISTANT_EOS_TOKEN_ID = 154827
GLM5_STOP_TOKEN_IDS: tuple[int, ...] = (154827, 154820, 154829)

GLM5_VALID_REASONING_EFFORTS: tuple[str, ...] = ("low", "high", "max")
_GLM5_VALID_REASONING_EFFORT_SET = frozenset(GLM5_VALID_REASONING_EFFORTS)

GLM5_HF_FORGET_GATE_SUBSTRING = ".self_attn.forget_gate."
GLM5_VLLM_SELF_ATTN_SUBSTRING = ".self_attn."

# All 13 language KDA + MLA HF suffixes -> 361 language Linear modules (722 LoRA tensors), 0 vision.
GLM5_HF_KDA_MLA_SUFFIXES: tuple[str, ...] = (
    ".self_attn.q_proj",
    ".self_attn.k_proj",
    ".self_attn.v_proj",
    ".self_attn.b_proj",
    ".self_attn.forget_gate.f_a_proj",
    ".self_attn.forget_gate.f_b_proj",
    ".self_attn.g_a_proj",
    ".self_attn.g_b_proj",
    ".self_attn.o_proj",
    ".self_attn.q_a_proj",
    ".self_attn.q_b_proj",
    ".self_attn.kv_a_proj_with_mqa",
    ".self_attn.kv_b_proj",
)

# Matching 13 vLLM CLI --lora-target-modules leaf names in canonical order.
GLM5_VLLM_LORA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "b_proj",
    "f_a_proj",
    "f_b_proj",
    "g_a_proj",
    "g_b_proj",
    "o_proj",
    "q_a_proj",
    "q_b_proj",
    "kv_a_proj_with_mqa",
    "kv_b_proj",
)
_GLM5_VLLM_TARGET_SET = frozenset(GLM5_VLLM_LORA_TARGET_MODULES)

GLM5_VLLM_EXPORT_FORMAT = "vllm-glm5-next-lora-v1"
GLM5_VLLM_EXPORT_SCHEMA_VERSION = 1

_SAFETENSORS_DTYPE_BYTES: dict[str, int] = {
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "F64": 8,
}


# ---------------------------------------------------------------------------
# Strict reasoning_effort & SFT/RFT rendering
# ---------------------------------------------------------------------------


def normalize_glm5_reasoning_effort(effort: Any = "low") -> str:
    """Strictly validate GLM-5.3 ``reasoning_effort`` in ``{"low", "high", "max"}``.

    GLM-5.3's Jinja chat template silently upgrades unrecognized values such as
    ``"none"``, ``"medium"``, or ``"0.2"`` to ``Reasoning Effort: Max`` (causing
    near-100% length truncation). This helper fails closed on every value outside
    ``{"low", "high", "max"}``.
    """
    if not isinstance(effort, str):
        raise ValueError(
            f"GLM-5.3 reasoning_effort must be a string in {GLM5_VALID_REASONING_EFFORTS}, "
            f"got {effort!r} ({type(effort).__name__}); other values silently upgrade to Max"
        )
    normalized = effort.strip().lower()
    if normalized not in _GLM5_VALID_REASONING_EFFORT_SET:
        raise ValueError(
            f"Unsupported GLM-5.3 reasoning_effort {effort!r}; expected one of "
            f"{GLM5_VALID_REASONING_EFFORTS} (values like 'none', 'medium', or '0.2' silently "
            "upgrade GLM-5.3 to Reasoning Effort: Max)"
        )
    return normalized


def _filter_apply_chat_template_kwargs(processor: Any, kwargs: Mapping[str, Any]) -> dict[str, Any]:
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


def _avoid_boundary_newline_bpe_merge(prompt_text: str, completion: str) -> str:
    """Prevent ``'\\n' + '\\n'`` BPE merges across the prompt/completion boundary."""
    if prompt_text.endswith("\n") and completion.startswith("\n"):
        return completion.lstrip("\n")
    return completion


def _ensure_glm5_assistant_eos(completion: str) -> str:
    """Ensure completion ends with exactly one ``<|user|>`` (token 154827) without doubling."""
    eos = GLM5_ASSISTANT_EOS_TOKEN
    trimmed = completion
    saw_eos = False
    while True:
        stripped = trimmed.rstrip()
        if stripped.endswith(eos):
            trimmed = stripped[: -len(eos)]
            saw_eos = True
        else:
            break
    return (trimmed if saw_eos else completion) + eos


def render_glm5_chat_prompt(
    processor: Any,
    prompt_messages: Sequence[Mapping[str, Any]],
    *,
    reasoning_effort: str = "low",
    clear_thinking: bool = True,
    tools: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    """Render a GLM-5.3 generation prompt using strict ``reasoning_effort`` validation."""
    effort = normalize_glm5_reasoning_effort(reasoning_effort)
    template_kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
        "reasoning_effort": effort,
        "clear_thinking": bool(clear_thinking),
    }
    if tools:
        template_kwargs["tools"] = [dict(t) for t in tools]
    filtered = _filter_apply_chat_template_kwargs(processor, template_kwargs)
    return str(processor.apply_chat_template(list(prompt_messages), **filtered))


def render_glm5_sft_pair(
    processor: Any,
    prompt_messages: Sequence[Mapping[str, Any]],
    target_text: str,
    *,
    reasoning_effort: str = "low",
    raw_completion: bool = False,
    clear_thinking: bool = True,
    tools: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[str, str]:
    """Render ``(prompt_text, full_text)`` for GLM-5.3 direct SFT or Thinking-RFT.

    Guarantees:
      1. ``reasoning_effort`` strictly validated in ``{"low", "high", "max"}``.
      2. Strict ``full_text.startswith(prompt_text)`` prefix invariance for ``-100`` masking.
      3. No ``\\n`` + ``\\n`` BPE token merge across the prompt/completion boundary.
      4. Always terminates with exactly one assistant EOS ``<|user|>`` (token ``154827``),
         never omitting it (as GLM-5.3's direct-SFT Jinja template does) and never
         doubling ``<|user|><|user|>`` on raw RFT traces that already end in ``<|user|>``.
    """
    if not isinstance(target_text, str) or not target_text.strip():
        raise ValueError("target_text must be a non-empty string")
    effort = normalize_glm5_reasoning_effort(reasoning_effort)
    messages = list(prompt_messages)
    prompt_text = render_glm5_chat_prompt(
        processor,
        messages,
        reasoning_effort=effort,
        clear_thinking=clear_thinking,
        tools=tools,
    )

    if raw_completion:
        completion = _avoid_boundary_newline_bpe_merge(
            prompt_text, _ensure_glm5_assistant_eos(target_text)
        )
        full_text = prompt_text + completion
    else:
        full_messages = [*messages, {"role": "assistant", "content": target_text}]
        template_kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": False,
            "reasoning_effort": effort,
            "clear_thinking": bool(clear_thinking),
        }
        if tools:
            template_kwargs["tools"] = [dict(t) for t in tools]
        filtered = _filter_apply_chat_template_kwargs(processor, template_kwargs)
        rendered_full = str(processor.apply_chat_template(full_messages, **filtered))
        if rendered_full.startswith(prompt_text):
            suffix = rendered_full[len(prompt_text) :]
            suffix = _avoid_boundary_newline_bpe_merge(
                prompt_text, _ensure_glm5_assistant_eos(suffix)
            )
            full_text = prompt_text + suffix
        elif prompt_text.rstrip().endswith("<think>") and "</think>" not in target_text:
            close_prefix = "</think>\n" if prompt_text.endswith("\n") else "\n</think>\n"
            suffix = _ensure_glm5_assistant_eos(close_prefix + target_text)
            full_text = prompt_text + suffix
        else:
            suffix = _avoid_boundary_newline_bpe_merge(
                prompt_text, _ensure_glm5_assistant_eos(target_text)
            )
            full_text = prompt_text + suffix

    if not full_text.startswith(prompt_text) or len(full_text) <= len(prompt_text):
        raise ValueError("Rendered GLM-5.3 full_text failed strict prompt-prefix invariance")
    if not full_text.endswith(GLM5_ASSISTANT_EOS_TOKEN):
        raise ValueError("Rendered GLM-5.3 full_text is missing assistant EOS <|user|>")
    if full_text.endswith(GLM5_ASSISTANT_EOS_TOKEN * 2):
        raise ValueError("Rendered GLM-5.3 full_text contains doubled <|user|><|user|> EOS")
    return prompt_text, full_text


# ---------------------------------------------------------------------------
# Memory-efficient Kimi Delta Attention (KDA) patch for transformers glm5_next
# ---------------------------------------------------------------------------


def _l2norm_last_dim(x: Any, eps: float = 1e-6) -> Any:
    """Match ``modeling_glm5_next.l2norm`` (FP32 ``sqrt`` + ``/`` matching FLA Triton)."""
    import torch

    x_f = x.to(torch.float32)
    inv_norm = torch.sqrt((x_f * x_f).sum(dim=-1, keepdim=True) + eps)
    return x_f / inv_norm


def chunk_kda_mem_efficient(
    query: Any = None,
    key: Any = None,
    value: Any = None,
    g: Any = None,
    beta: Any = None,
    chunk_size: int = 64,
    initial_state: Any | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    scale: float | None = None,
    **kwargs: Any,
) -> tuple[Any, Any | None]:
    """Memory-efficient exact chunked Kimi Delta Attention (KDA) in pure PyTorch.

    Replaces ``modeling_glm5_next.chunk_kimi_delta_attention`` when ``fla`` is
    absent, avoiding multi-GiB per-layer ``[B, H, N_chunks, C, C, K]`` activation
    materialization by processing one ``chunk_size`` block at a time with
    ``torch.linalg.solve_triangular`` and ``use_reentrant=False`` per-chunk
    gradient checkpointing, with exact zero-padding and unpadding for lengths
    not divisible by ``chunk_size``.
    """
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    if query is None:
        query = kwargs.pop("q", None)
    if key is None:
        key = kwargs.pop("k", None)
    if value is None:
        value = kwargs.pop("v", None)
    if query is None or key is None or value is None or g is None or beta is None:
        raise ValueError("chunk_kda_mem_efficient requires query, key, value, g, and beta")
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}")

    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = _l2norm_last_dim(query)
        key = _l2norm_last_dim(key)

    if beta.ndim == 4 and beta.shape[-1] == 1:
        beta = beta.squeeze(-1)
    if g.ndim == 3:
        g = g.unsqueeze(-1).expand_as(key)

    q, k, v, g_t, beta_t = (
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, g, beta)
    )
    batch_size, num_heads, seq_len, k_head_dim = k.shape
    v_head_dim = v.shape[-1]

    eff_scale = (k_head_dim**-0.5) if scale is None else float(scale)
    q = q * eff_scale

    pad_size = (chunk_size - seq_len % chunk_size) % chunk_size
    if pad_size > 0:
        q = F.pad(q, (0, 0, 0, pad_size))
        k = F.pad(k, (0, 0, 0, pad_size))
        v = F.pad(v, (0, 0, 0, pad_size))
        g_t = F.pad(g_t, (0, 0, 0, pad_size))
        beta_t = F.pad(beta_t, (0, pad_size))

    total_len = seq_len + pad_size
    num_chunks = total_len // chunk_size
    q_chunks = q.reshape(batch_size, num_heads, num_chunks, chunk_size, k_head_dim)
    k_chunks = k.reshape(batch_size, num_heads, num_chunks, chunk_size, k_head_dim)
    v_chunks = v.reshape(batch_size, num_heads, num_chunks, chunk_size, v_head_dim)
    g_chunks = g_t.reshape(batch_size, num_heads, num_chunks, chunk_size, k_head_dim)
    beta_chunks = beta_t.reshape(batch_size, num_heads, num_chunks, chunk_size)

    device = q.device
    causal_mask = torch.tril(
        torch.ones((chunk_size, chunk_size), dtype=torch.bool, device=device), diagonal=0
    )
    strict_mask = torch.tril(
        torch.ones((chunk_size, chunk_size), dtype=torch.bool, device=device), diagonal=-1
    )
    eye = torch.eye(chunk_size, dtype=torch.float32, device=device)

    def _chunk_step(
        q_c: Any, k_c: Any, v_c: Any, g_c: Any, beta_c: Any, state: Any
    ) -> tuple[Any, Any]:
        g_cum = g_c.cumsum(dim=-2)  # [B, H, C, K]
        g_diff = g_cum.unsqueeze(-2) - g_cum.unsqueeze(-3)  # [B, H, C, C, K]
        # Mask upper triangle to 0.0 before exp and multiply by mask after exp so
        # forward is exact 0.0 and backward never sees inf * 0 NaNs.
        decay_causal = (
            torch.exp(g_diff.masked_fill(~causal_mask[:, :, None], 0.0)) * causal_mask[:, :, None]
        )

        k_beta = k_c * beta_c.unsqueeze(-1)  # [B, H, C, K]
        v_beta = v_c * beta_c.unsqueeze(-1)  # [B, H, C, V]

        # [B, H, C, C, K] -> matmul contracts K with zero extra 5D allocation.
        k_decayed_ij = decay_causal * k_c.unsqueeze(-3)
        k_decayed_ij_t = k_decayed_ij.transpose(-1, -2)  # [B, H, C, K, C]
        a_kk = (
            torch.matmul(k_beta.unsqueeze(-2), k_decayed_ij_t)
            .squeeze(-2)
            .masked_fill(~strict_mask, 0.0)
        )
        a_qk = torch.matmul(q_c.unsqueeze(-2), k_decayed_ij_t).squeeze(-2)

        lower = eye + a_kk  # unit lower-triangular [B, H, C, C]
        g_exp = torch.exp(g_cum)  # [B, H, C, K]
        rhs = torch.cat((k_beta * g_exp, v_beta), dim=-1)  # [B, H, C, K + V]
        solved = torch.linalg.solve_triangular(lower, rhs, upper=False, unitriangular=True)
        w_c, u_tilde_c = solved.split((k_head_dim, v_head_dim), dim=-1)

        u_c = u_tilde_c - torch.matmul(w_c, state)  # [B, H, C, V]
        out_c = torch.matmul(q_c * g_exp, state) + torch.matmul(a_qk, u_c)  # [B, H, C, V]

        g_end = g_cum[:, :, -1:, :]  # [B, H, 1, K]
        k_decayed = k_c * torch.exp(g_end - g_cum)  # [B, H, C, K]
        next_state = state * torch.exp(g_end).transpose(-1, -2) + torch.matmul(
            k_decayed.transpose(-1, -2), u_c
        )
        return out_c, next_state

    if initial_state is None:
        state = torch.zeros(
            (batch_size, num_heads, k_head_dim, v_head_dim),
            dtype=torch.float32,
            device=device,
        )
    else:
        state = initial_state.to(device=device, dtype=torch.float32)

    use_ckpt = torch.is_grad_enabled() and any(
        t.requires_grad for t in (q, k, v, g_t, beta_t, state)
    )
    chunk_outputs: list[Any] = []
    for idx in range(num_chunks):
        q_c = q_chunks[:, :, idx]
        k_c = k_chunks[:, :, idx]
        v_c = v_chunks[:, :, idx]
        g_c = g_chunks[:, :, idx]
        beta_c = beta_chunks[:, :, idx]
        if use_ckpt:
            out_c, state = checkpoint(
                _chunk_step, q_c, k_c, v_c, g_c, beta_c, state, use_reentrant=False
            )
        else:
            out_c, state = _chunk_step(q_c, k_c, v_c, g_c, beta_c, state)
        chunk_outputs.append(out_c)

    out = torch.cat(chunk_outputs, dim=-2)  # [B, H, T_pad, V]
    if pad_size > 0:
        out = out[:, :, :seq_len, :]
    out = out.transpose(1, 2).contiguous().to(initial_dtype)
    return out, (state if output_final_state else None)


def install_glm5_mem_efficient_kda(
    *,
    model: Any | None = None,
    force: bool = False,
) -> bool:
    """Patch ``modeling_glm5_next.chunk_kimi_delta_attention`` when ``fla`` is absent.

    Patches the module-level function, any class-level ``@use_kernelized_func``
    binding (wrapped in ``staticmethod`` so calling ``self.chunk_kimi_delta_attention``
    never passes ``self`` as ``query``), and any live module instances on ``model``.
    Returns ``True`` if the patch was installed (or already active), and ``False``
    if ``fla`` is installed and ``force=False``.
    """
    if not force and importlib.util.find_spec("fla") is not None:
        return False

    glm5_mod = importlib.import_module("transformers.models.glm5_next.modeling_glm5_next")
    current = getattr(glm5_mod, "chunk_kimi_delta_attention", None)
    if current is not chunk_kda_mem_efficient:
        if current is not None and not hasattr(glm5_mod, "_orig_chunk_kimi_delta_attention"):
            setattr(glm5_mod, "_orig_chunk_kimi_delta_attention", current)
        setattr(glm5_mod, "chunk_kimi_delta_attention", chunk_kda_mem_efficient)

    # Also update class-bound kernelized attributes (e.g. Glm5NextTextLinearAttention)
    # using staticmethod so bound-method dispatch never injects `self` as `query`.
    for attr_name in dir(glm5_mod):
        obj = getattr(glm5_mod, attr_name, None)
        if isinstance(obj, type) and "chunk_kimi_delta_attention" in getattr(obj, "__dict__", {}):
            setattr(obj, "chunk_kimi_delta_attention", staticmethod(chunk_kda_mem_efficient))

    if model is not None and hasattr(model, "modules"):
        for mod in model.modules():
            if hasattr(mod, "chunk_kimi_delta_attention"):
                setattr(mod, "chunk_kimi_delta_attention", chunk_kda_mem_efficient)
    return True


# ---------------------------------------------------------------------------
# Pure-Python IEEE-754 RNE FP32/FP16/FP64 -> BF16 conversion & GLM-5 vLLM export
# ---------------------------------------------------------------------------


def _float32_uint32_to_bf16_uint16(u: int) -> int:
    """IEEE-754 round-to-nearest-even conversion of a single uint32 FP32 bit pattern to BF16."""
    exp = u & 0x7F800000
    mant = u & 0x007FFFFF
    if exp == 0x7F800000:
        if mant != 0:
            # Canonical quiet NaN matching PyTorch float32 -> bfloat16 semantics
            return 0x7FC0
        return (u >> 16) & 0xFFFF
    rounding_bias = 0x7FFF + ((u >> 16) & 1)
    return ((u + rounding_bias) >> 16) & 0xFFFF


def _float64_uint64_to_float32_uint32(u64: int) -> int:
    """IEEE-754 round-to-nearest-even conversion of a single uint64 FP64 bit pattern to FP32.

    Matches C/PyTorch ``static_cast<float>(double)`` without ``struct.pack('<f', ...)``
    ``OverflowError`` on valid finite ``float64`` magnitudes larger than FP32 max.
    """
    sign = (u64 >> 63) & 1
    exp64 = (u64 >> 52) & 0x7FF
    frac64 = u64 & 0x000FFFFFFFFFFFFF
    if exp64 == 0x7FF:
        if frac64 != 0:
            return 0x7FC00000
        return (sign << 31) | 0x7F800000
    if exp64 == 0:
        return sign << 31
    exp32 = exp64 - 896  # exp64 - 1023 + 127
    if exp32 >= 255:
        return (sign << 31) | 0x7F800000
    if exp32 >= 1:
        keep = (sign << 31) | (exp32 << 23) | (frac64 >> 29)
        rem = frac64 & 0x1FFFFFFF
        half = 0x10000000
        if rem > half or (rem == half and (keep & 1)):
            keep += 1
        return keep & 0xFFFFFFFF
    shift = 1 - exp32
    if shift > 24:
        return sign << 31
    mant64 = (1 << 52) | frac64
    rshift = 29 + shift
    quot = mant64 >> rshift
    rem = mant64 & ((1 << rshift) - 1)
    half = 1 << (rshift - 1)
    if rem > half or (rem == half and (quot & 1)):
        quot += 1
    return ((sign << 31) | quot) & 0xFFFFFFFF


def f32_bytes_to_bf16_bytes(raw: bytes, *, use_torch: bool = True) -> bytes:
    """Convert little-endian FP32 bytes to IEEE-754 RNE little-endian BF16 bytes.

    Uses PyTorch's vectorized ``.to(torch.bfloat16)`` when ``torch`` is available
    (taking ~15 ms on 57M-param GLM-5.3 adapters on B200) and falls back to an
    identical bit-exact pure-Python IEEE-754 RNE implementation when ``torch`` is
    not installed.
    """
    if len(raw) % 4 != 0:
        raise ValueError(f"FP32 buffer length must be a multiple of 4 bytes, got {len(raw)}")
    count = len(raw) // 4
    if count == 0:
        return b""

    if use_torch and ("torch" in sys.modules or importlib.util.find_spec("torch") is not None):
        import torch

        buf = bytearray(raw)
        t_f32 = torch.frombuffer(buf, dtype=torch.float32)
        t_bf16 = t_f32.to(torch.bfloat16).contiguous()
        nan_mask = torch.isnan(t_f32)
        if bool(nan_mask.any()):
            t_bf16.view(torch.int16)[nan_mask] = 0x7FC0
        try:
            storage_bytes = t_bf16.view(torch.uint8).numpy().tobytes()
        except Exception:  # noqa: BLE001
            storage_bytes = bytes(t_bf16.untyped_storage())
        if len(storage_bytes) == count * 2:
            return storage_bytes

    u32_vals = struct.unpack(f"<{count}I", raw)
    bf16_vals = [_float32_uint32_to_bf16_uint16(u) for u in u32_vals]
    return struct.pack(f"<{count}H", *bf16_vals)


def _cast_safetensors_slice_to_bf16(
    dtype: str, raw_slice: bytes, shape: Sequence[int], *, use_torch: bool = True
) -> bytes:
    if dtype not in _SAFETENSORS_DTYPE_BYTES:
        raise ValueError(
            f"Unsupported LoRA tensor dtype {dtype!r} for GLM-5.3 BF16 vLLM export; "
            f"expected one of {sorted(_SAFETENSORS_DTYPE_BYTES)}"
        )
    elem_count = math.prod(shape) if shape else 1
    expected_bytes = elem_count * _SAFETENSORS_DTYPE_BYTES[dtype]
    if len(raw_slice) != expected_bytes:
        raise ValueError(
            f"Safetensors byte length mismatch for dtype={dtype} shape={list(shape)}: "
            f"expected {expected_bytes}, got {len(raw_slice)}"
        )
    if elem_count == 0:
        return b""
    if dtype == "BF16":
        return raw_slice
    if dtype == "F32":
        return f32_bytes_to_bf16_bytes(raw_slice, use_torch=use_torch)
    if dtype == "F16":
        vals = struct.unpack(f"<{elem_count}e", raw_slice)
        f32_bytes = struct.pack(f"<{elem_count}f", *vals)
        return f32_bytes_to_bf16_bytes(f32_bytes, use_torch=use_torch)
    if dtype == "F64":
        if use_torch and ("torch" in sys.modules or importlib.util.find_spec("torch") is not None):
            import torch

            buf = bytearray(raw_slice)
            t_f64 = torch.frombuffer(buf, dtype=torch.float64)
            t_bf16 = t_f64.to(torch.bfloat16).contiguous()
            nan_mask = torch.isnan(t_f64)
            if bool(nan_mask.any()):
                t_bf16.view(torch.int16)[nan_mask] = 0x7FC0
            try:
                storage_bytes = t_bf16.view(torch.uint8).numpy().tobytes()
            except Exception:  # noqa: BLE001
                storage_bytes = bytes(t_bf16.untyped_storage())
            if len(storage_bytes) == elem_count * 2:
                return storage_bytes
        u64_vals = struct.unpack(f"<{elem_count}Q", raw_slice)
        bf16_vals = [
            _float32_uint32_to_bf16_uint16(_float64_uint64_to_float32_uint32(u)) for u in u64_vals
        ]
        return struct.pack(f"<{elem_count}H", *bf16_vals)
    raise ValueError(f"Unsupported LoRA tensor dtype: {dtype!r}")


def _assert_no_vision_or_forget_gate(
    values: Sequence[Any], *, context: str, forbid_forget_gate: bool = True
) -> None:
    for item in values:
        if not isinstance(item, str) or not item:
            raise ValueError(f"Invalid empty or non-string {context} entry: {item!r}")
        lower = item.lower()
        if "vision" in lower or "visual" in lower:
            raise ValueError(f"Vision/visual key is forbidden in GLM-5.3 {context}: {item!r}")
        if forbid_forget_gate and "forget_gate" in lower:
            raise ValueError(
                f"Un-remapped '.forget_gate.' key is forbidden in vLLM GLM-5.3 {context}: {item!r}"
            )


def remap_glm5_lora_key(key: str) -> str:
    """Remap one HF PEFT GLM-5.3 LoRA tensor key to vLLM's ``glm5_next`` naming.

    Strips ``.self_attn.forget_gate.`` -> ``.self_attn.`` (otherwise vLLM silently
    drops ``f_a_proj``/``f_b_proj`` with HTTP 200!), rejects any ``vision``/``visual``
    keys, rejects any lingering ``.forget_gate.``, and verifies the target projection
    is one of the 13 supported ``GLM5_VLLM_LORA_TARGET_MODULES``.
    """
    if not isinstance(key, str) or not key:
        raise ValueError("GLM-5.3 LoRA tensor key must be a nonempty string")
    lower = key.lower()
    if "vision" in lower or "visual" in lower:
        raise ValueError(f"Vision/visual LoRA key is forbidden in GLM-5.3 adapter: {key!r}")
    if ".lora_" not in key:
        raise ValueError(f"Expected PEFT LoRA key containing '.lora_', got: {key!r}")

    remapped = key.replace(GLM5_HF_FORGET_GATE_SUBSTRING, GLM5_VLLM_SELF_ATTN_SUBSTRING)
    if "forget_gate" in remapped.lower():
        raise ValueError(
            f"Unexpected '.forget_gate.' remains after remapping GLM-5.3 key: {key!r} -> {remapped!r}"
        )

    module_path = remapped.rsplit(".lora_", 1)[0]
    leaf = module_path.rsplit(".", 1)[-1]
    if leaf not in _GLM5_VLLM_TARGET_SET or not module_path.endswith(f".self_attn.{leaf}"):
        raise ValueError(
            f"Unsupported GLM-5.3 LoRA target key {key!r} (remapped {remapped!r}); "
            f"expected .self_attn.<target> with target in {GLM5_VLLM_LORA_TARGET_MODULES}"
        )
    return remapped


def _vllm_target_from_remapped_glm5_key(remapped_key: str) -> str:
    if ".lora_" not in remapped_key:
        raise ValueError(f"Invalid remapped GLM-5.3 LoRA key: {remapped_key!r}")
    module_path = remapped_key.rsplit(".lora_", 1)[0]
    leaf = module_path.rsplit(".", 1)[-1]
    if leaf not in _GLM5_VLLM_TARGET_SET or not module_path.endswith(f".self_attn.{leaf}"):
        raise ValueError(f"Unrecognized vLLM GLM-5.3 LoRA key: {remapped_key!r}")
    return leaf


def remap_glm5_safetensors_bytes(
    raw: bytes, *, use_torch: bool = True
) -> tuple[bytes, dict[str, Any]]:
    """Remap HF GLM-5.3 safetensors bytes to vLLM keys and cast every tensor to BF16."""
    tensors, metadata, payload = _parse_safetensors_bytes(raw)
    remapped_entries: dict[str, tuple[str, dict[str, Any]]] = {}
    forget_gate_count = 0
    for src_key in sorted(tensors):
        dst_key = remap_glm5_lora_key(src_key)
        if dst_key in remapped_entries:
            raise ValueError(f"Remapped GLM-5.3 vLLM LoRA key collision: {dst_key!r}")
        if GLM5_HF_FORGET_GATE_SUBSTRING in src_key:
            forget_gate_count += 1
        remapped_entries[dst_key] = (src_key, tensors[src_key])

    out_tensors: dict[str, Any] = {}
    out_payload_parts: list[bytes] = []
    offset = 0
    present_targets: set[str] = set()
    for dst_key in sorted(remapped_entries):
        _src_key, entry = remapped_entries[dst_key]
        start, end = entry["data_offsets"]
        raw_slice = payload[start:end]
        bf16_slice = _cast_safetensors_slice_to_bf16(
            entry["dtype"], raw_slice, entry["shape"], use_torch=use_torch
        )
        next_offset = offset + len(bf16_slice)
        out_tensors[dst_key] = {
            "dtype": "BF16",
            "shape": list(entry["shape"]),
            "data_offsets": [offset, next_offset],
        }
        out_payload_parts.append(bf16_slice)
        offset = next_offset
        present_targets.add(_vllm_target_from_remapped_glm5_key(dst_key))

    out_payload = b"".join(out_payload_parts)
    output_bytes = _encode_safetensors_bytes(out_tensors, metadata, out_payload)
    ordered_targets = [t for t in GLM5_VLLM_LORA_TARGET_MODULES if t in present_targets]
    info = {
        "tensor_count": len(out_tensors),
        "remapped_forget_gate_tensors": forget_gate_count,
        "dtype": "BF16",
        "payload_bytes": len(out_payload),
        "payload_sha256": _sha256_bytes(out_payload),
        "vllm_target_modules": ordered_targets,
    }
    return output_bytes, info


def _validate_source_adapter_config_no_vision(cfg: Mapping[str, Any]) -> None:
    modules_to_save = cfg.get("modules_to_save")
    if isinstance(modules_to_save, str):
        _assert_no_vision_or_forget_gate(
            [modules_to_save], context="modules_to_save", forbid_forget_gate=False
        )
    elif isinstance(modules_to_save, Sequence):
        _assert_no_vision_or_forget_gate(
            list(modules_to_save), context="modules_to_save", forbid_forget_gate=False
        )
    elif modules_to_save is not None:
        raise ValueError("adapter_config.json modules_to_save must be a sequence, string, or null")

    raw_targets = cfg.get("target_modules")
    if isinstance(raw_targets, str):
        _assert_no_vision_or_forget_gate(
            [raw_targets], context="target_modules", forbid_forget_gate=False
        )
    elif isinstance(raw_targets, Sequence):
        _assert_no_vision_or_forget_gate(
            list(raw_targets), context="target_modules", forbid_forget_gate=False
        )
    elif raw_targets is not None:
        raise ValueError("adapter_config.json target_modules must be a sequence, string, or null")


def export_glm5_vllm_adapter(
    hf_dir: Path | str,
    vllm_dir: Path | str,
    *,
    overwrite: bool = False,
    use_torch: bool = True,
) -> dict[str, Any]:
    """Atomically export a GLM-5.3 HF PEFT adapter into vLLM ``glm5_next`` BF16 format.

    Strips ``.self_attn.forget_gate.`` -> ``.self_attn.``, casts every tensor to
    ``BF16``, asserts zero ``.forget_gate.`` and zero ``vision``/``visual`` keys
    remain, sets ``inference_mode=True`` in ``adapter_config.json``, and writes
    an atomic ``remap_manifest.json`` (``format="vllm-glm5-next-lora-v1"``) with
    SHA-256 digests and tensor counts.
    """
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
    _validate_source_adapter_config_no_vision(cfg)

    vllm_weights_bytes, remap_info = remap_glm5_safetensors_bytes(
        source_weights_bytes, use_torch=use_torch
    )
    out_tensors, _meta, _out_payload = _parse_safetensors_bytes(vllm_weights_bytes)
    _assert_no_vision_or_forget_gate(
        list(out_tensors.keys()), context="exported tensor key", forbid_forget_gate=True
    )

    vllm_cfg = dict(cfg)
    vllm_cfg["target_modules"] = list(remap_info["vllm_target_modules"])
    vllm_cfg["inference_mode"] = True
    vllm_config_bytes = (
        json.dumps(vllm_cfg, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")

    manifest = {
        "schema_version": GLM5_VLLM_EXPORT_SCHEMA_VERSION,
        "format": GLM5_VLLM_EXPORT_FORMAT,
        "model_family": "glm5_next",
        "dtype": "BF16",
        "tensor_count": remap_info["tensor_count"],
        "remapped_forget_gate_tensors": remap_info["remapped_forget_gate_tensors"],
        "payload_bytes": remap_info["payload_bytes"],
        "payload_sha256": remap_info["payload_sha256"],
        "target_modules": remap_info["vllm_target_modules"],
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
    manifest_bytes = (
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")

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
                os.rename(tmp_dir, dest_dir)
            else:
                backup_dir = Path(
                    tempfile.mkdtemp(prefix=f".{dest_dir.name}.old-", dir=dest_dir.parent)
                )
                backup_dir.rmdir()
                os.rename(dest_dir, backup_dir)
                try:
                    os.rename(tmp_dir, dest_dir)
                except BaseException:
                    os.rename(backup_dir, dest_dir)
                    raise
                shutil.rmtree(backup_dir, ignore_errors=True)
        else:
            os.rename(tmp_dir, dest_dir)
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return {
        **manifest,
        "manifest_sha256": _sha256_bytes(manifest_bytes),
        "vllm_dir": str(dest_dir),
    }


def verify_glm5_vllm_adapter(
    vllm_dir: Path | str,
    *,
    expected_hf_dir: Path | str | None = None,
    expected_family: Any | None = None,
    use_torch: bool = True,
) -> dict[str, Any]:
    """Fail-closed verification of a GLM-5.3 vLLM-exported BF16 adapter directory."""
    if expected_family is not None:
        expected_name = getattr(expected_family, "name", expected_family)
        if not isinstance(expected_name, str) or expected_name not in (
            "glm5_next",
            GLM5_VLLM_EXPORT_FORMAT,
        ):
            raise ValueError(
                f"Export manifest model_family 'glm5_next' (format {GLM5_VLLM_EXPORT_FORMAT!r}) "
                f"disagrees with expected family {expected_name!r}"
            )
    root = Path(vllm_dir)
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Exported GLM-5.3 vLLM adapter must be a real directory: {root}")
    manifest_path = root / "remap_manifest.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise ValueError(f"Missing remap_manifest.json in {root}")
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != GLM5_VLLM_EXPORT_SCHEMA_VERSION
        or manifest.get("format") != GLM5_VLLM_EXPORT_FORMAT
        or manifest.get("model_family") != "glm5_next"
    ):
        raise ValueError("Unsupported or malformed GLM-5.3 vLLM remap_manifest.json")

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
            raise ValueError(f"Exported GLM-5.3 adapter SHA-256 integrity mismatch for {name}")
        raw_files[name] = data

    tensors, _metadata, payload = _parse_safetensors_bytes(raw_files["adapter_model.safetensors"])
    if len(tensors) != manifest.get("tensor_count"):
        raise ValueError("Exported GLM-5.3 adapter tensor count disagrees with manifest")
    if len(payload) != manifest.get("payload_bytes") or _sha256_bytes(payload) != manifest.get(
        "payload_sha256"
    ):
        raise ValueError("Exported GLM-5.3 adapter tensor payload digest disagrees with manifest")

    _assert_no_vision_or_forget_gate(
        list(tensors.keys()), context="exported tensor key", forbid_forget_gate=True
    )
    observed_targets: set[str] = set()
    for key, descriptor in tensors.items():
        if descriptor.get("dtype") != "BF16":
            raise ValueError(
                f"Exported GLM-5.3 vLLM tensor {key!r} must have dtype BF16, "
                f"got {descriptor.get('dtype')!r}"
            )
        observed_targets.add(_vllm_target_from_remapped_glm5_key(key))
    ordered_observed = [t for t in GLM5_VLLM_LORA_TARGET_MODULES if t in observed_targets]

    cfg = json.loads(raw_files["adapter_config.json"].decode("utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError("Exported adapter_config.json must be a JSON object")
    _validate_source_adapter_config_no_vision(cfg)
    if cfg.get("inference_mode") is not True:
        raise ValueError("Exported GLM-5.3 adapter_config.json must set inference_mode=True")
    cfg_targets = cfg.get("target_modules")
    if not isinstance(cfg_targets, list) or not cfg_targets:
        raise ValueError("Exported adapter_config.json must declare non-empty target_modules list")
    _assert_no_vision_or_forget_gate(
        cfg_targets, context="exported target_modules", forbid_forget_gate=True
    )
    if cfg_targets != ordered_observed or manifest.get("target_modules") != ordered_observed:
        raise ValueError(
            "Exported GLM-5.3 target_modules disagrees with safetensors keys or manifest"
        )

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
        expected_vllm_bytes, expected_info = remap_glm5_safetensors_bytes(
            (hf_root / "adapter_model.safetensors").read_bytes(), use_torch=use_torch
        )
        exp_tensors, _exp_meta, exp_payload = _parse_safetensors_bytes(expected_vllm_bytes)
        if set(exp_tensors) != set(tensors):
            raise ValueError("Exported GLM-5.3 vLLM keys disagree with remapped HF source keys")
        if _sha256_bytes(exp_payload) != _sha256_bytes(payload):
            raise ValueError("Exported GLM-5.3 vLLM BF16 payload disagrees with HF source weights")
        if expected_info["tensor_count"] != len(tensors):
            raise ValueError("Exported GLM-5.3 tensor count disagrees with HF source")

    return {
        "verified": True,
        "format": GLM5_VLLM_EXPORT_FORMAT,
        "model_family": "glm5_next",
        "dtype": "BF16",
        "tensor_count": len(tensors),
        "remapped_forget_gate_tensors": int(manifest.get("remapped_forget_gate_tensors", 0)),
        "target_modules": ordered_observed,
        "payload_sha256": manifest["payload_sha256"],
        "manifest_sha256": _sha256_bytes(manifest_bytes),
    }


register_vllm_export_verifier(GLM5_VLLM_EXPORT_FORMAT, verify_glm5_vllm_adapter)
