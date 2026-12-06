"""Inkling-2-Small (``inkling2``, 595B / 17B) packed hybrid NVFP4+MXFP8 node-level FSDP2 patches.

Encapsulates all Inkling-2-Small FSDP2 training & vLLM-nightly RL invariants in one
isolated module without touching ``sft_lora/`` or ``rl_lora/``:
  1. Exact ``attn5`` (240 Linear modules across 48L, default) and ``attn7`` (336 modules:
     ``+relative_position_bias.linear``, ``+sink_proj``) language-only LoRA selection
     with zero vision leakage.
  2. ``Inkling2QuantizedFrozenExperts`` supporting BOTH NVFP4 (layers ``0..39``:
     ``uint8`` packed E2M1 nibbles + ``float8_e4m3fn`` ``[1, 16]`` block scales +
     FP32 ``amax`` + replicated ``nn.Buffer`` ``outer_scale_denominator = 2688.0``)
     and MXFP8 (layers ``40..47``: ``float8_e4m3fn`` weights + ``uint8`` UE8M0
     ``[1, 32]`` scales along K). Keeps ``w13`` row-interleaved as stored on disk
     (``gate = y[..., 0::2]; up = y[..., 1::2]``), runs ``Inkling2SoftcappedSwiGLU``
     in FP32 with FP32 expert accumulation, and uses a custom ``torch.autograd.Function``
     passing RAW ``nn.Parameter``s with chunked on-the-fly dequantization (``chunk_size=16``)
     and ``torch._grouped_mm`` on CUDA BF16 so zero BF16 expert weights persist across
     FSDP2 ``post_forward`` / ``pre_backward`` storage reallocations.
  3. Fused Q-tiled Attention + ``Inkling2RelativePositionBias`` + sliding K/V slicing
     patching ``Inkling2SlidingAttention.forward`` and ``Inkling2FullAttention.forward``
     directly (never global ``eager_attention_forward``), avoiding 27+ GiB
     ``[1, 48, L, L]`` RelBias materialization and slicing sliding K/V to
     ``[max(0, q_start - sliding_window + 1) : q_end]`` with per-tile
     ``use_reentrant=False`` checkpointing.
  4. Chunked ``lm_head`` + ``final_logit_softcapping`` (``tanh(x / cap) * cap``) +
     exact FP32 CE loss and completion logprobs (``chunk_size=512``) running inside
     the root FSDP2 forward context so ``lm_head`` is unsharded once and never
     materializes multi-GiB ``[L_comp, 200058]`` FP32 logit tensors.
  5. Streaming mmap-sliced NVFP4+MXFP8 checkpoint loader implementing all
     ``transformers 5.x`` ``conversion_mapping.py`` ``inkling2`` + ``inkling2_text``
     rules (including ``+1`` AttnRes query offset, ``201024 -> 200058`` ``lm_head``
     unpadding, ``model.visual.backbone`` -> ``model.vision_tower``, ``mtp.safetensors``
     skipping, and FP32 ``vision_tower.rotary_emb`` recomputation).
  6. Dedicated BF16 Inkling2 vLLM adapter exporter & fail-closed SHA-256 verifier
     supporting both ``attn5`` and ``attn7`` with exact ``model.llm.layers.{i}.attn.*``
     checkpoint naming expected by ``vllm/models/inkling2/nvidia/lora.py``.

Importing this module uses ONLY the Python standard library and stdlib-only
``nlop`` helpers; ``torch``, ``transformers``, ``peft``, ``vllm``,
``numpy``, ``PIL``, ``safetensors``, and ``wandb`` are never imported at import time.
"""

from __future__ import annotations

import contextlib
import gc
import importlib
import json
import math
import os
import re
import shutil
import tempfile
import threading
import time
import types
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from nlop.inkling import (
    LORA_TARGET_PRESETS,
    _config_attr,
    _encode_safetensors_bytes,
    _parse_safetensors_bytes,
    _sha256_bytes,
    is_inkling_model,
)
from nlop.model_families import register_vllm_export_verifier
from nlop.node_lora.glm5_patches import (
    _cast_safetensors_slice_to_bf16,
    _validate_source_adapter_config_no_vision,
)

# ---------------------------------------------------------------------------
# Inkling-2-Small constants (verified against transformers hf_overlay & vLLM)
# ---------------------------------------------------------------------------

INKLING2_STOP_TOKEN_IDS: tuple[int, ...] = (200006,)
INKLING2_NVFP4_DEFAULT_LAYERS: tuple[int, ...] = tuple(range(0, 40))
INKLING2_MXFP8_DEFAULT_LAYERS: tuple[int, ...] = tuple(range(40, 48))
INKLING2_DEFAULT_EXPERT_CHUNK_SIZE = 16
INKLING2_DEFAULT_Q_TILE_SIZE = 512
INKLING2_DEFAULT_LM_HEAD_CHUNK_SIZE = 512
INKLING2_LARGE_VOCAB_CHUNK_THRESHOLD = 150_000

# Exact NVFP4 FP4 E2M1 code table matching transformers Inkling2LoopDequantizeExperts.
INKLING2_E2M1_VALUES: tuple[float, ...] = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)

# Language-only attention LoRA suffixes on Inkling2ForConditionalGeneration (48L -> 240 or 336).
INKLING2_HF_ATTN5_SUFFIXES: tuple[str, ...] = (
    ".self_attn.q_proj.linear",
    ".self_attn.k_proj.linear",
    ".self_attn.v_proj.linear",
    ".self_attn.o_proj.linear",
    ".self_attn.o_proj.gate_proj",
)
INKLING2_HF_ATTN7_SUFFIXES: tuple[str, ...] = (
    *INKLING2_HF_ATTN5_SUFFIXES,
    ".self_attn.relative_position_bias.linear",
    ".self_attn.sink_proj",
)
INKLING2_HF_QV_SUFFIXES: tuple[str, ...] = (
    ".self_attn.q_proj.linear",
    ".self_attn.v_proj.linear",
)

NODE_LORA_TARGET_PRESETS: tuple[str, ...] = (
    *LORA_TARGET_PRESETS,
    "inkling-attn7",
)

# Matching vLLM Inkling2ForConditionalGeneration LoRA target module leaf names
# (verified directly in vllm/models/inkling2/nvidia/lora.py PACKED_MODULES_MAPPING).
INKLING2_VLLM_ATTN5_TARGET_MODULES: tuple[str, ...] = (
    "wq_du",
    "wk_dv",
    "wv_dv",
    "wo_ud",
    "gate_attn",
)
INKLING2_VLLM_ATTN7_TARGET_MODULES: tuple[str, ...] = (
    "wq_du",
    "wk_dv",
    "wv_dv",
    "wo_ud",
    "gate_attn",
    "wr_du",
    "attn_sink_proj",
)
_INKLING2_VLLM_TARGET_SET = frozenset(INKLING2_VLLM_ATTN7_TARGET_MODULES)

# Verified against transformers/conversion_mapping.py:379-396 and
# vllm/models/inkling2/nvidia/lora.py:46-58 (LORA_NAME_PREFIXES={"model.llm.": "model."}).
INKLING2_HF_TO_VLLM_ATTN_PROJECTIONS: tuple[tuple[str, str], ...] = (
    (".self_attn.q_proj.linear.", ".attn.wq_du."),
    (".self_attn.k_proj.linear.", ".attn.wk_dv."),
    (".self_attn.v_proj.linear.", ".attn.wv_dv."),
    (".self_attn.o_proj.linear.", ".attn.wo_ud."),
    (".self_attn.o_proj.gate_proj.", ".attn.gate_attn."),
    (".self_attn.relative_position_bias.linear.", ".attn.wr_du."),
    (".self_attn.sink_proj.", ".attn.attn_sink_proj."),
)

INKLING2_VLLM_EXPORT_FORMAT = "vllm-inkling2-lora-v1"
INKLING2_VLLM_EXPORT_SCHEMA_VERSION = 1

_FORBIDDEN_EXPERT_MARKERS: tuple[str, ...] = (
    ".mlp.experts.",
    ".mlp_w13.",
    ".mlp_w2.",
    ".mlp.gate_up_proj",
    ".mlp.down_proj",
)
_VLLM_INKLING2_KEY_RE = re.compile(
    r"^base_model\.model\.model\.llm\.layers\.\d+\.attn\."
    r"(wq_du|wk_dv|wv_dv|wo_ud|gate_attn|wr_du|attn_sink_proj)\.lora_(A|B)\.weight$"
)

# Per-device cache for the 2 KiB NVFP4 uint8->(low_e2m1, high_e2m1) lookup table.
# Kept outside nn.Module buffers so it never affects FSDP2 sharding or checkpoint state.
_NVFP4_BYTE_LUT_CACHE: dict[str, Any] = {}

# Thread-local active request for in-forward FSDP2-safe chunked lm_head execution.
_CHUNKED_HEAD_TLS = threading.local()


# ---------------------------------------------------------------------------
# 1. Language-only LoRA target selection (attn5 default / attn7)
# ---------------------------------------------------------------------------


def _default_linear_predicate() -> Callable[[Any], bool]:
    import torch

    return lambda module: isinstance(module, torch.nn.Linear)


def select_inkling2_lora_targets(
    model: Any,
    *,
    lora_targets: str = "auto",
    linear_predicate: Callable[[Any], bool] | None = None,
) -> list[str]:
    """Select Inkling-2-Small language-only attention Linear modules (0 vision keys).

    Presets:
      - ``"auto"``, ``"inkling-attn"``, ``"attn5"``, ``"inkling2-attn5"``:
        5 projections/layer (``q_proj.linear``, ``k_proj.linear``, ``v_proj.linear``,
        ``o_proj.linear``, ``o_proj.gate_proj`` -> 240 modules across 48L).
      - ``"inkling-attn7"``, ``"attn7"``, ``"inkling2-attn7"``:
        7 projections/layer (``attn5`` + ``relative_position_bias.linear`` + ``sink_proj``
        -> 336 modules across 48L).
      - ``"inkling-qv"``:
        2 projections/layer (``q_proj.linear``, ``v_proj.linear``).
    """
    preset_map: dict[str, tuple[str, ...]] = {
        "auto": INKLING2_HF_ATTN5_SUFFIXES,
        "inkling-attn": INKLING2_HF_ATTN5_SUFFIXES,
        "attn5": INKLING2_HF_ATTN5_SUFFIXES,
        "inkling2-attn5": INKLING2_HF_ATTN5_SUFFIXES,
        "inkling-attn7": INKLING2_HF_ATTN7_SUFFIXES,
        "attn7": INKLING2_HF_ATTN7_SUFFIXES,
        "inkling2-attn7": INKLING2_HF_ATTN7_SUFFIXES,
        "inkling-qv": INKLING2_HF_QV_SUFFIXES,
    }
    if lora_targets not in preset_map:
        raise ValueError(
            f"Unsupported Inkling2 lora_targets preset {lora_targets!r}; "
            f"expected one of {sorted(preset_map)}"
        )
    suffixes = preset_map[lora_targets]
    predicate = linear_predicate if linear_predicate is not None else _default_linear_predicate()

    targets: list[str] = []
    for name, module in model.named_modules():
        if not predicate(module):
            continue
        if not name.endswith(suffixes):
            continue
        lower = name.lower()
        if "vision" in lower or "visual" in lower:
            continue
        targets.append(name)

    targets = sorted(set(targets))
    if not targets:
        raise ValueError(
            f"select_inkling2_lora_targets matched zero language attention Linear modules for "
            f"preset {lora_targets!r}; expected suffixes {suffixes}"
        )
    leaked = [name for name in targets if "vision" in name.lower() or "visual" in name.lower()]
    if leaked:
        raise RuntimeError(f"Vision/visual modules leaked into Inkling2 LoRA targets: {leaked[:5]}")
    return targets


def infer_inkling2_lora_preset_from_targets(
    target_modules: Sequence[str] | str | None,
) -> str | None:
    """Infer Inkling2 LoRA preset (``inkling-attn7``, ``inkling-attn``, or ``inkling-qv``) from targets."""
    if target_modules is None:
        return None
    if isinstance(target_modules, str):
        items = [target_modules]
    elif isinstance(target_modules, Sequence):
        items = [str(x) for x in target_modules if str(x)]
    else:
        return None
    if not items:
        return None
    if any(
        marker in item
        for item in items
        for marker in ("relative_position_bias", "sink_proj", "wr_du", "attn_sink_proj")
    ):
        return "inkling-attn7"
    has_k_o_gate = any(
        marker in item
        for item in items
        for marker in ("k_proj", "o_proj", "gate_proj", "wk_dv", "wo_ud", "gate_attn")
    )
    has_q_or_v = any(
        marker in item for item in items for marker in ("q_proj", "v_proj", "wq_du", "wv_dv")
    )
    if has_q_or_v and not has_k_o_gate:
        return "inkling-qv"
    return None


# ---------------------------------------------------------------------------
# 2. Bit-exact NVFP4 & MXFP8 dequantization + Inkling2QuantizedFrozenExperts
# ---------------------------------------------------------------------------


def _get_nvfp4_byte_lut(device: Any) -> Any:
    import torch

    dev_key = str(device)
    lut = _NVFP4_BYTE_LUT_CACHE.get(dev_key)
    if lut is None or lut.device != device:
        e2m1_values = torch.tensor(INKLING2_E2M1_VALUES, dtype=torch.float32, device=device)
        byte_idx = torch.arange(256, dtype=torch.long, device=device)
        lut = torch.stack((e2m1_values[byte_idx & 0xF], e2m1_values[byte_idx >> 4]), dim=-1)
        _NVFP4_BYTE_LUT_CACHE[dev_key] = lut
    return lut


def dequantize_nvfp4_experts(
    weight: Any,
    scale: Any,
    amax: Any,
    outer_scale_denominator: Any,
    *,
    out_dtype: Any | None = None,
) -> Any:
    """Bit-exact NVFP4 dequantization matching HF ``Inkling2LoopDequantizeExperts``.

    - ``weight``: ``uint8`` ``[C, rows, cols // 2]`` (even elem in low nibble, odd in high nibble).
    - ``scale``: ``float8_e4m3fn`` ``[C, rows, cols // 16]`` (``[1, 16]`` blocks along K).
    - ``amax``: ``float32`` ``[C]``.
    - ``outer_scale_denominator``: ``float32`` ``[1]`` or scalar (``2688.0``).
    """
    import torch

    target_dtype = out_dtype if out_dtype is not None else torch.bfloat16
    if weight.ndim != 3 or scale.ndim != 3:
        raise ValueError(
            f"Expected 3D NVFP4 weight/scale tensors, got {tuple(weight.shape)} and {tuple(scale.shape)}"
        )
    num_e, rows, half_cols = weight.shape
    cols = half_cols * 2
    if cols % 16 != 0 or tuple(scale.shape) != (num_e, rows, cols // 16):
        raise ValueError(
            f"NVFP4 scale shape {tuple(scale.shape)} incompatible with weight {tuple(weight.shape)}"
        )
    if amax.ndim != 1 or int(amax.shape[0]) != num_e:
        raise ValueError(f"NVFP4 amax shape {tuple(amax.shape)} incompatible with C={num_e}")
    if num_e == 0:
        return torch.empty((0, rows, cols), dtype=target_dtype, device=weight.device)

    lut = _get_nvfp4_byte_lut(weight.device)
    block_scale = scale.float()
    denom = outer_scale_denominator.to(device=weight.device, dtype=torch.float32).reshape(())
    expert_factor = amax.to(device=weight.device, dtype=torch.float32) / denom
    codes = weight.to(torch.uint8).long()
    values = lut[codes].view(*block_scale.shape, 16) * block_scale[..., None]
    values = values * expert_factor[:, None, None, None]
    return values.reshape(num_e, rows, cols).to(target_dtype)


def dequantize_mxfp8_experts(
    weight: Any,
    scale: Any,
    *,
    out_dtype: Any | None = None,
) -> Any:
    """Bit-exact MXFP8 dequantization matching HF ``Inkling2LoopDequantizeExperts``.

    - ``weight``: ``float8_e4m3fn`` ``[C, rows, cols]``.
    - ``scale``: ``uint8`` UE8M0 ``[C, rows, cols // 32]`` (``[1, 32]`` blocks along K).
    """
    import torch

    target_dtype = out_dtype if out_dtype is not None else torch.bfloat16
    if weight.ndim != 3 or scale.ndim != 3:
        raise ValueError(
            f"Expected 3D MXFP8 weight/scale tensors, got {tuple(weight.shape)} and {tuple(scale.shape)}"
        )
    num_e, rows, cols = weight.shape
    if cols % 32 != 0 or tuple(scale.shape) != (num_e, rows, cols // 32):
        raise ValueError(
            f"MXFP8 scale shape {tuple(scale.shape)} incompatible with weight {tuple(weight.shape)} "
            "(expected [1, 32] scale blocks along K)"
        )
    if num_e == 0:
        return torch.empty((0, rows, cols), dtype=target_dtype, device=weight.device)

    block_scale = scale.to(device=weight.device, dtype=torch.float32)
    values = weight.float().view(*block_scale.shape, 32)
    values = values * torch.exp2(block_scale - 127.0)[..., None]
    return values.reshape(num_e, rows, cols).to(target_dtype)


def _dequantize_expert_chunk(
    quant_mode: str,
    weight: Any,
    scale: Any,
    amax: Any | None,
    outer_denom: Any | None,
    expert_ids: Any,
    out_dtype: Any,
) -> Any:
    w_sub = weight.index_select(0, expert_ids)
    s_sub = scale.index_select(0, expert_ids)
    if quant_mode == "nvfp4":
        assert amax is not None and outer_denom is not None
        a_sub = amax.index_select(0, expert_ids)
        return dequantize_nvfp4_experts(w_sub, s_sub, a_sub, outer_denom, out_dtype=out_dtype)
    if quant_mode == "mxfp8":
        return dequantize_mxfp8_experts(w_sub, s_sub, out_dtype=out_dtype)
    raise ValueError(f"Unsupported Inkling2 expert quant_mode: {quant_mode!r}")


def _grouped_linear(x: Any, weight: Any, counts: Any, *, transpose_weight: bool) -> Any:
    """Compute grouped GEMM for packed rows ``x`` ``[M, K]`` across ``C`` experts.

    - ``transpose_weight=True``: ``weight`` has shape ``[C, N, K]``, computes ``x_i @ weight[i].T``.
    - ``transpose_weight=False``: ``weight`` has shape ``[C, K, N]``, computes ``x_i @ weight[i]``.

    Uses ``torch._grouped_mm`` on CUDA BF16 when aligned and supported, falling back
    cleanly to exact per-expert ``torch.mm`` over the active chunk on CPU or unsupported shapes.
    """
    import torch

    m_total = int(x.shape[0])
    out_dim = int(weight.shape[1]) if transpose_weight else int(weight.shape[2])
    in_dim = int(weight.shape[2]) if transpose_weight else int(weight.shape[1])
    if m_total == 0:
        return torch.empty((0, out_dim), dtype=x.dtype, device=x.device)

    grouped_mm = getattr(torch, "_grouped_mm", None)
    if (
        grouped_mm is not None
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and in_dim % 8 == 0
        and out_dim % 8 == 0
    ):
        try:
            offs = torch.cumsum(counts, dim=0, dtype=torch.int32)
            w_contig = weight.contiguous()
            mat_b = w_contig.transpose(1, 2) if transpose_weight else w_contig
            return grouped_mm(x.contiguous(), mat_b, offs=offs)
        except (RuntimeError, NotImplementedError):
            pass

    out = torch.empty((m_total, out_dim), dtype=x.dtype, device=x.device)
    cursor = 0
    for idx, cnt in enumerate(counts.tolist()):
        if cnt <= 0:
            continue
        nxt = cursor + cnt
        w_i = weight[idx].t() if transpose_weight else weight[idx]
        torch.mm(x[cursor:nxt], w_i, out=out[cursor:nxt])
        cursor = nxt
    return out


def _sort_expert_assignments(top_k_index: Any, num_experts: int) -> tuple[Any, ...]:
    """Group valid ``(token_idx, top_k_pos)`` routing assignments by expert ID."""
    import torch

    top_k = int(top_k_index.shape[1])
    flat_experts = top_k_index.reshape(-1)
    valid_mask = (flat_experts >= 0) & (flat_experts < num_experts)
    valid_pos = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
    if valid_pos.numel() == 0:
        empty = valid_pos
        return empty, empty, empty, empty
    valid_experts = flat_experts.index_select(0, valid_pos)
    sort_order = torch.argsort(valid_experts, stable=True)
    sorted_experts = valid_experts.index_select(0, sort_order)
    sorted_flat_pos = valid_pos.index_select(0, sort_order)
    sorted_token_idx = torch.div(sorted_flat_pos, top_k, rounding_mode="floor")
    sorted_topk_pos = sorted_flat_pos - sorted_token_idx * top_k
    unique_experts, expert_counts = torch.unique_consecutive(sorted_experts, return_counts=True)
    return unique_experts, expert_counts, sorted_token_idx, sorted_topk_pos


def _build_quantized_experts_autograd_fn() -> type:
    import torch

    class _Inkling2QuantizedExpertsFn(torch.autograd.Function):
        @staticmethod
        def forward(  # type: ignore[override]
            ctx: Any,
            hidden_states: Any,
            top_k_index: Any,
            top_k_weights: Any,
            w13_weight: Any,
            w13_weight_scale: Any,
            w13_weight_amax: Any | None,
            w13_outer_denom: Any | None,
            w2_weight: Any,
            w2_weight_scale: Any,
            w2_weight_amax: Any | None,
            w2_outer_denom: Any | None,
            quant_mode: str,
            gate_softcap: float,
            up_softcap: float,
            chunk_size: int,
        ) -> Any:
            if hidden_states.ndim != 2 or top_k_index.ndim != 2 or top_k_weights.ndim != 2:
                raise ValueError(
                    "Expected 2D hidden_states, top_k_index, and top_k_weights, got "
                    f"{tuple(hidden_states.shape)}, {tuple(top_k_index.shape)}, "
                    f"and {tuple(top_k_weights.shape)}"
                )
            t_len, h_dim = int(hidden_states.shape[0]), int(hidden_states.shape[1])
            top_k = int(top_k_index.shape[1])
            if int(top_k_index.shape[0]) != t_len or tuple(top_k_weights.shape) != (t_len, top_k):
                raise ValueError(
                    f"Routing shapes top_k_index={tuple(top_k_index.shape)} and "
                    f"top_k_weights={tuple(top_k_weights.shape)} incompatible with "
                    f"hidden_states={tuple(hidden_states.shape)}"
                )
            chunk_size_int = int(chunk_size)
            if chunk_size_int < 1:
                raise ValueError(f"chunk_size must be >= 1, got {chunk_size!r}")

            # Save RAW nn.Parameters & nn.Buffers directly (never derived/sliced views!)
            # so FSDP2's pre_backward unshard reallocation updates the saved references.
            ctx.save_for_backward(
                hidden_states,
                top_k_index,
                top_k_weights,
                w13_weight,
                w13_weight_scale,
                w13_weight_amax,
                w13_outer_denom,
                w2_weight,
                w2_weight_scale,
                w2_weight_amax,
                w2_outer_denom,
            )
            ctx.quant_mode = quant_mode
            ctx.gate_softcap = float(gate_softcap)
            ctx.up_softcap = float(up_softcap)
            ctx.chunk_size = chunk_size_int

            compute_dtype = hidden_states.dtype
            num_experts = int(w13_weight.shape[0])
            if t_len == 0:
                return torch.zeros((0, h_dim), dtype=compute_dtype, device=hidden_states.device)

            unique_experts, expert_counts, sorted_token_idx, sorted_topk_pos = (
                _sort_expert_assignments(top_k_index, num_experts)
            )
            n_active = int(unique_experts.numel())
            if n_active == 0:
                return torch.zeros((t_len, h_dim), dtype=compute_dtype, device=hidden_states.device)

            # Collision-free (T, top_k, H) FP32 slot scatter + deterministic dim=1 reduction
            # avoids CUDA atomicAdd nondeterminism across MoE expert chunks.
            slots_fp32 = torch.zeros(
                (t_len, top_k, h_dim), dtype=torch.float32, device=hidden_states.device
            )

            counts_list = expert_counts.tolist()
            tok_offset = 0
            for c_start in range(0, n_active, chunk_size_int):
                c_end = min(c_start + chunk_size_int, n_active)
                e_ids = unique_experts[c_start:c_end]
                c_counts = expert_counts[c_start:c_end]
                m_chunk = sum(counts_list[c_start:c_end])
                tok_slice = sorted_token_idx[tok_offset : tok_offset + m_chunk]
                pos_slice = sorted_topk_pos[tok_offset : tok_offset + m_chunk]
                tok_offset += m_chunk

                x_chunk = hidden_states.index_select(0, tok_slice)
                w13_chunk = _dequantize_expert_chunk(
                    quant_mode,
                    w13_weight,
                    w13_weight_scale,
                    w13_weight_amax,
                    w13_outer_denom,
                    e_ids,
                    compute_dtype,
                )
                y = _grouped_linear(x_chunk, w13_chunk, c_counts, transpose_weight=True)
                del w13_chunk, x_chunk

                # Row-interleaved w13 as stored on disk: even=gate, odd=up.
                gate_f = y[..., 0::2].float()
                up_f = y[..., 1::2].float()
                del y
                act = (
                    (torch.tanh(gate_f / gate_softcap) * gate_softcap)
                    * torch.sigmoid(gate_f)
                    * (torch.tanh(up_f / up_softcap) * up_softcap)
                ).to(compute_dtype)
                del gate_f, up_f

                w2_chunk = _dequantize_expert_chunk(
                    quant_mode,
                    w2_weight,
                    w2_weight_scale,
                    w2_weight_amax,
                    w2_outer_denom,
                    e_ids,
                    compute_dtype,
                )
                o = _grouped_linear(act, w2_chunk, c_counts, transpose_weight=True)
                del w2_chunk, act

                r = top_k_weights[tok_slice, pos_slice].float().unsqueeze(-1)
                slots_fp32[tok_slice, pos_slice] = o.float() * r
                del o, r

            out = slots_fp32.sum(dim=1).to(compute_dtype)
            del slots_fp32
            return out

        @staticmethod
        def backward(ctx: Any, grad_output: Any) -> tuple[Any, ...]:  # type: ignore[override]
            (
                hidden_states,
                top_k_index,
                top_k_weights,
                w13_weight,
                w13_weight_scale,
                w13_weight_amax,
                w13_outer_denom,
                w2_weight,
                w2_weight_scale,
                w2_weight_amax,
                w2_outer_denom,
            ) = ctx.saved_tensors
            quant_mode: str = ctx.quant_mode
            gate_softcap: float = ctx.gate_softcap
            up_softcap: float = ctx.up_softcap
            chunk_size: int = ctx.chunk_size

            need_x_grad = bool(ctx.needs_input_grad[0])
            need_w_grad = bool(ctx.needs_input_grad[2])
            if not need_x_grad and not need_w_grad:
                return (None,) * 15

            compute_dtype = hidden_states.dtype
            num_experts = int(w13_weight.shape[0])
            t_len, h_dim = int(hidden_states.shape[0]), int(hidden_states.shape[1])
            top_k = int(top_k_index.shape[1])
            grad_x_slots: Any | None = None
            grad_w_fp32 = (
                torch.zeros(top_k_weights.shape, dtype=torch.float32, device=top_k_weights.device)
                if need_w_grad
                else None
            )

            if t_len > 0:
                unique_experts, expert_counts, sorted_token_idx, sorted_topk_pos = (
                    _sort_expert_assignments(top_k_index, num_experts)
                )
                n_active = int(unique_experts.numel())
                if n_active > 0:
                    if need_x_grad:
                        # Collision-free (T, top_k, H) FP32 slot scatter + deterministic dim=1 sum.
                        grad_x_slots = torch.zeros(
                            (t_len, top_k, h_dim),
                            dtype=torch.float32,
                            device=hidden_states.device,
                        )
                    counts_list = expert_counts.tolist()
                    tok_offset = 0
                    for c_start in range(0, n_active, chunk_size):
                        c_end = min(c_start + chunk_size, n_active)
                        e_ids = unique_experts[c_start:c_end]
                        c_counts = expert_counts[c_start:c_end]
                        m_chunk = sum(counts_list[c_start:c_end])
                        tok_slice = sorted_token_idx[tok_offset : tok_offset + m_chunk]
                        pos_slice = sorted_topk_pos[tok_offset : tok_offset + m_chunk]
                        tok_offset += m_chunk

                        x_chunk = hidden_states.index_select(0, tok_slice)
                        w13_chunk = _dequantize_expert_chunk(
                            quant_mode,
                            w13_weight,
                            w13_weight_scale,
                            w13_weight_amax,
                            w13_outer_denom,
                            e_ids,
                            compute_dtype,
                        )
                        y = _grouped_linear(x_chunk, w13_chunk, c_counts, transpose_weight=True)
                        del x_chunk

                        gate_f = y[..., 0::2].float()
                        up_f = y[..., 1::2].float()
                        del y

                        t_g = torch.tanh(gate_f / gate_softcap)
                        g_cap = t_g * gate_softcap
                        sig = torch.sigmoid(gate_f)
                        t_u = torch.tanh(up_f / up_softcap)
                        u_cap = t_u * up_softcap
                        act = (g_cap * sig * u_cap).to(compute_dtype)
                        del gate_f, up_f

                        w2_chunk = _dequantize_expert_chunk(
                            quant_mode,
                            w2_weight,
                            w2_weight_scale,
                            w2_weight_amax,
                            w2_outer_denom,
                            e_ids,
                            compute_dtype,
                        )
                        dout = grad_output.index_select(0, tok_slice).float()

                        if need_w_grad:
                            assert grad_w_fp32 is not None
                            o = _grouped_linear(act, w2_chunk, c_counts, transpose_weight=True)
                            # (tok_slice, pos_slice) pairs are strictly unique across all chunks.
                            grad_w_fp32[tok_slice, pos_slice] = (dout * o.float()).sum(dim=-1)
                            del o
                        del act

                        if need_x_grad:
                            assert grad_x_slots is not None
                            r = top_k_weights[tok_slice, pos_slice].float().unsqueeze(-1)
                            do = (dout * r).to(compute_dtype)
                            del r
                            da = _grouped_linear(do, w2_chunk, c_counts, transpose_weight=False)
                            del do, w2_chunk

                            da_f = da.float()
                            del da
                            dg_f = (
                                da_f * u_cap * ((1.0 - t_g * t_g) * sig + g_cap * sig * (1.0 - sig))
                            )
                            du_f = da_f * (g_cap * sig) * (1.0 - t_u * t_u)
                            del da_f, t_g, g_cap, sig, t_u, u_cap

                            dy = (
                                torch.stack((dg_f, du_f), dim=-1)
                                .reshape(m_chunk, -1)
                                .to(compute_dtype)
                            )
                            del dg_f, du_f

                            dx = _grouped_linear(dy, w13_chunk, c_counts, transpose_weight=False)
                            del dy, w13_chunk
                            grad_x_slots[tok_slice, pos_slice] = dx.float()
                            del dx
                        else:
                            del w13_chunk, w2_chunk, t_g, g_cap, sig, t_u, u_cap
                        del dout

            if need_x_grad:
                if grad_x_slots is not None:
                    grad_x = grad_x_slots.sum(dim=1).to(compute_dtype)
                    del grad_x_slots
                else:
                    grad_x = torch.zeros(
                        (t_len, h_dim), dtype=compute_dtype, device=hidden_states.device
                    )
            else:
                grad_x = None
            grad_w = grad_w_fp32.to(top_k_weights.dtype) if grad_w_fp32 is not None else None
            return (
                grad_x,
                None,
                grad_w,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

    return _Inkling2QuantizedExpertsFn


_QUANTIZED_EXPERTS_FN_CLS: type | None = None


def _get_quantized_experts_fn() -> type:
    global _QUANTIZED_EXPERTS_FN_CLS
    if _QUANTIZED_EXPERTS_FN_CLS is None:
        _QUANTIZED_EXPERTS_FN_CLS = _build_quantized_experts_autograd_fn()
    return _QUANTIZED_EXPERTS_FN_CLS


def create_inkling2_quantized_frozen_experts_class() -> type:
    """Lazily construct the ``nn.Module`` subclass ``Inkling2QuantizedFrozenExperts``."""
    import torch
    import torch.nn as nn

    class Inkling2QuantizedFrozenExperts(nn.Module):
        """FSDP2-safe packed NVFP4 or MXFP8 frozen MoE experts with on-the-fly chunked dequant."""

        def __init__(
            self,
            *,
            num_experts: int,
            hidden_dim: int,
            intermediate_dim: int,
            quant_mode: str,
            gate_softcap: float = 4.0,
            up_softcap: float = 25.0,
            chunk_size: int = INKLING2_DEFAULT_EXPERT_CHUNK_SIZE,
            device: Any | None = None,
        ) -> None:
            super().__init__()
            if quant_mode not in ("nvfp4", "mxfp8"):
                raise ValueError(f"quant_mode must be 'nvfp4' or 'mxfp8', got {quant_mode!r}")
            if chunk_size < 1:
                raise ValueError(f"chunk_size must be >= 1, got {chunk_size!r}")
            self.num_experts = int(num_experts)
            self.hidden_dim = int(hidden_dim)
            self.intermediate_dim = int(intermediate_dim)
            self.quant_mode = quant_mode
            self.gate_softcap = float(gate_softcap)
            self.up_softcap = float(up_softcap)
            self.chunk_size = int(chunk_size)

            kw: dict[str, Any] = {}
            if device is not None:
                kw["device"] = device

            if quant_mode == "nvfp4":
                if self.hidden_dim % 16 != 0 or self.intermediate_dim % 16 != 0:
                    raise ValueError(
                        f"NVFP4 requires hidden_dim ({self.hidden_dim}) and intermediate_dim "
                        f"({self.intermediate_dim}) divisible by 16"
                    )
                self.w13_weight = nn.Parameter(
                    torch.zeros(
                        (self.num_experts, 2 * self.intermediate_dim, self.hidden_dim // 2),
                        dtype=torch.uint8,
                        **kw,
                    ),
                    requires_grad=False,
                )
                self.w13_weight_scale = nn.Parameter(
                    torch.ones(
                        (self.num_experts, 2 * self.intermediate_dim, self.hidden_dim // 16),
                        dtype=torch.float8_e4m3fn,
                        **kw,
                    ),
                    requires_grad=False,
                )
                self.w13_weight_amax = nn.Parameter(
                    torch.ones((self.num_experts,), dtype=torch.float32, **kw),
                    requires_grad=False,
                )
                self.register_buffer(
                    "w13_weight_outer_scale_denominator",
                    torch.full((1,), 2688.0, dtype=torch.float32, **kw),
                    persistent=True,
                )
                self.w2_weight = nn.Parameter(
                    torch.zeros(
                        (self.num_experts, self.hidden_dim, self.intermediate_dim // 2),
                        dtype=torch.uint8,
                        **kw,
                    ),
                    requires_grad=False,
                )
                self.w2_weight_scale = nn.Parameter(
                    torch.ones(
                        (self.num_experts, self.hidden_dim, self.intermediate_dim // 16),
                        dtype=torch.float8_e4m3fn,
                        **kw,
                    ),
                    requires_grad=False,
                )
                self.w2_weight_amax = nn.Parameter(
                    torch.ones((self.num_experts,), dtype=torch.float32, **kw),
                    requires_grad=False,
                )
                self.register_buffer(
                    "w2_weight_outer_scale_denominator",
                    torch.full((1,), 2688.0, dtype=torch.float32, **kw),
                    persistent=True,
                )
            else:
                if self.hidden_dim % 32 != 0 or self.intermediate_dim % 32 != 0:
                    raise ValueError(
                        f"MXFP8 requires hidden_dim ({self.hidden_dim}) and intermediate_dim "
                        f"({self.intermediate_dim}) divisible by 32"
                    )
                self.w13_weight = nn.Parameter(
                    torch.zeros(
                        (self.num_experts, 2 * self.intermediate_dim, self.hidden_dim),
                        dtype=torch.float8_e4m3fn,
                        **kw,
                    ),
                    requires_grad=False,
                )
                self.w13_weight_scale = nn.Parameter(
                    torch.full(
                        (self.num_experts, 2 * self.intermediate_dim, self.hidden_dim // 32),
                        127,
                        dtype=torch.uint8,
                        **kw,
                    ),
                    requires_grad=False,
                )
                self.w13_weight_amax = None
                self.w13_weight_outer_scale_denominator = None
                self.w2_weight = nn.Parameter(
                    torch.zeros(
                        (self.num_experts, self.hidden_dim, self.intermediate_dim),
                        dtype=torch.float8_e4m3fn,
                        **kw,
                    ),
                    requires_grad=False,
                )
                self.w2_weight_scale = nn.Parameter(
                    torch.full(
                        (self.num_experts, self.hidden_dim, self.intermediate_dim // 32),
                        127,
                        dtype=torch.uint8,
                        **kw,
                    ),
                    requires_grad=False,
                )
                self.w2_weight_amax = None
                self.w2_weight_outer_scale_denominator = None

        def forward(
            self,
            hidden_states: Any,
            top_k_index: Any,
            top_k_weights: Any,
        ) -> Any:
            fn = _get_quantized_experts_fn()
            return fn.apply(
                hidden_states,
                top_k_index,
                top_k_weights,
                self.w13_weight,
                self.w13_weight_scale,
                self.w13_weight_amax,
                self.w13_weight_outer_scale_denominator,
                self.w2_weight,
                self.w2_weight_scale,
                self.w2_weight_amax,
                self.w2_weight_outer_scale_denominator,
                self.quant_mode,
                self.gate_softcap,
                self.up_softcap,
                self.chunk_size,
            )

        def extra_repr(self) -> str:
            return (
                f"quant_mode={self.quant_mode!r}, num_experts={self.num_experts}, "
                f"hidden_dim={self.hidden_dim}, intermediate_dim={self.intermediate_dim}, "
                f"chunk_size={self.chunk_size}"
            )

    return Inkling2QuantizedFrozenExperts


_INKLING2_QUANTIZED_EXPERTS_CLS: type | None = None


def get_inkling2_quantized_frozen_experts_class() -> type:
    """Return the singleton ``Inkling2QuantizedFrozenExperts`` ``nn.Module`` class."""
    global _INKLING2_QUANTIZED_EXPERTS_CLS
    if _INKLING2_QUANTIZED_EXPERTS_CLS is None:
        _INKLING2_QUANTIZED_EXPERTS_CLS = create_inkling2_quantized_frozen_experts_class()
    return _INKLING2_QUANTIZED_EXPERTS_CLS


def make_inkling2_quantized_frozen_experts(
    *,
    num_experts: int,
    hidden_dim: int,
    intermediate_dim: int,
    quant_mode: str,
    gate_softcap: float = 4.0,
    up_softcap: float = 25.0,
    chunk_size: int = INKLING2_DEFAULT_EXPERT_CHUNK_SIZE,
    device: Any | None = None,
) -> Any:
    """Instantiate an ``Inkling2QuantizedFrozenExperts`` module (lazy-importing torch)."""
    cls = get_inkling2_quantized_frozen_experts_class()
    return cls(
        num_experts=num_experts,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        quant_mode=quant_mode,
        gate_softcap=gate_softcap,
        up_softcap=up_softcap,
        chunk_size=chunk_size,
        device=device,
    )


def _locate_inkling2_decoder_layers(base: Any) -> Sequence[Any]:
    inner = getattr(base, "model", base)
    lm = getattr(inner, "language_model", inner)
    layers = getattr(lm, "layers", None)
    if layers is None:
        raise RuntimeError("Cannot locate Inkling2 decoder layers on base model")
    return layers


_QUANT_EXPERT_LAYER_RE = re.compile(r"\.layers\.(\d+)\.mlp\.experts\.(?:w13|w2)_weight$")


def parse_inkling2_quant_layers(
    checkpoint_dir: str | Path | None,
) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    """Parse ``(nvfp4_layers, mxfp8_layers)`` from ``hf_quant_config.json`` when present."""
    if checkpoint_dir is None:
        return None
    qpath = Path(checkpoint_dir) / "hf_quant_config.json"
    if not qpath.is_file():
        return None
    try:
        doc = json.loads(qpath.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(doc, Mapping):
        return None
    model_section = doc.get("model")
    if not isinstance(model_section, Mapping):
        return None
    groups = model_section.get("parameter_groups")
    if not isinstance(groups, Sequence):
        return None

    nvfp4: set[int] = set()
    mxfp8: set[int] = set()
    for group in groups:
        if not isinstance(group, Mapping):
            continue
        cdtype = str(group.get("compute_dtype") or "").strip().lower()
        if cdtype not in ("nvfp4", "mxfp8"):
            continue
        tensors = group.get("tensors")
        if not isinstance(tensors, Sequence):
            continue
        target_set = nvfp4 if cdtype == "nvfp4" else mxfp8
        for tname in tensors:
            if not isinstance(tname, str):
                continue
            m = _QUANT_EXPERT_LAYER_RE.search(tname)
            if m is not None:
                target_set.add(int(m.group(1)))

    if not nvfp4 and not mxfp8:
        return None
    overlap = nvfp4 & mxfp8
    if overlap:
        raise ValueError(
            f"hf_quant_config.json declares overlapping NVFP4 and MXFP8 layers: {sorted(overlap)}"
        )
    return tuple(sorted(nvfp4)), tuple(sorted(mxfp8))


def install_inkling2_quantized_experts(
    base: Any,
    config: Any,
    *,
    nvfp4_layers: Iterable[int] | None = None,
    mxfp8_layers: Iterable[int] | None = None,
    model_path: str | Path | None = None,
    chunk_size: int = INKLING2_DEFAULT_EXPERT_CHUNK_SIZE,
) -> dict[str, Any]:
    """Replace ``layer.mlp.experts`` with ``Inkling2QuantizedFrozenExperts`` on ``base``.

    MUST be called **AFTER** ``_cast_meta_model_dtypes(base)`` on ``device="meta"`` so
    ``uint8``, ``float8_e4m3fn``, and FP32 ``amax`` / ``outer_scale_denominator`` are
    never cast to BF16.

    When ``nvfp4_layers`` and ``mxfp8_layers`` are both ``None`` and ``model_path``
    contains ``hf_quant_config.json``, exact per-layer NVFP4/MXFP8 assignments are
    read from ``hf_quant_config.json``; otherwise defaults to ``range(0, 40)`` NVFP4
    and ``range(40, 48)`` MXFP8.
    """
    if nvfp4_layers is None and mxfp8_layers is None:
        parsed_layers = parse_inkling2_quant_layers(model_path)
        if parsed_layers is not None:
            nvfp4_layers, mxfp8_layers = parsed_layers
        else:
            nvfp4_layers = range(0, 40)
            mxfp8_layers = range(40, 48)
    else:
        nvfp4_layers = () if nvfp4_layers is None else nvfp4_layers
        mxfp8_layers = () if mxfp8_layers is None else mxfp8_layers

    nvfp4_set = {int(i) for i in nvfp4_layers}
    mxfp8_set = {int(i) for i in mxfp8_layers}
    overlap = nvfp4_set & mxfp8_set
    if overlap:
        raise ValueError(f"Layers cannot be both NVFP4 and MXFP8: {sorted(overlap)}")

    text_cfg = _config_attr(config, "text_config") or config
    num_experts = int(
        _config_attr(text_cfg, "n_routed_experts")
        or _config_attr(text_cfg, "num_local_experts")
        or _config_attr(text_cfg, "num_experts")
        or 384
    )
    hidden_dim = int(_config_attr(text_cfg, "hidden_size") or 4608)
    intermediate_dim = int(
        _config_attr(text_cfg, "moe_intermediate_size")
        or _config_attr(text_cfg, "intermediate_size")
        or 2304
    )
    gate_softcap = float(_config_attr(text_cfg, "mlp_gate_softcap", 4.0))
    up_softcap = float(_config_attr(text_cfg, "mlp_up_softcap", 25.0))

    layers = _locate_inkling2_decoder_layers(base)
    cls = get_inkling2_quantized_frozen_experts_class()
    installed_nvfp4: list[int] = []
    installed_mxfp8: list[int] = []

    for layer_idx, layer in enumerate(layers):
        if layer_idx in nvfp4_set:
            qmode = "nvfp4"
        elif layer_idx in mxfp8_set:
            qmode = "mxfp8"
        else:
            continue
        mlp = getattr(layer, "mlp", None)
        if mlp is None or not hasattr(mlp, "experts"):
            raise RuntimeError(f"Decoder layer {layer_idx} is missing mlp.experts")
        old_experts = mlp.experts
        existing_param = next(old_experts.parameters(), None)
        target_device = existing_param.device if existing_param is not None else None
        mlp.experts = cls(
            num_experts=num_experts,
            hidden_dim=hidden_dim,
            intermediate_dim=intermediate_dim,
            quant_mode=qmode,
            gate_softcap=gate_softcap,
            up_softcap=up_softcap,
            chunk_size=chunk_size,
            device=target_device,
        )
        if qmode == "nvfp4":
            installed_nvfp4.append(layer_idx)
        else:
            installed_mxfp8.append(layer_idx)

    return {
        "nvfp4_layers": installed_nvfp4,
        "mxfp8_layers": installed_mxfp8,
        "total_replaced": len(installed_nvfp4) + len(installed_mxfp8),
        "chunk_size": int(chunk_size),
    }


# ---------------------------------------------------------------------------
# 3. Fused Q-Tiled Attention + Inkling2RelativePositionBias + Sliding K/V Slicing
# ---------------------------------------------------------------------------


def _repeat_kv(hidden_states: Any, n_rep: int) -> Any:
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    expanded = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
    return expanded.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


def _inkling2_tiled_attention_core(
    attn_mod: Any,
    hidden_states: Any,
    key_hidden_states: Any,
    value_hidden_states: Any,
    attention_mask: Any | None,
    relative_distance: Any,
    *,
    conv_mask: Any | None = None,
    cache: Any | None = None,
    cache_offset: int = 0,
    q_tile_size: int = INKLING2_DEFAULT_Q_TILE_SIZE,
    kwargs: dict[str, Any],
) -> tuple[Any, Any | None]:
    """Fused Q-tiled attention + ``Inkling2RelativePositionBias`` + sliding K/V slicing.

    Never materializes full ``[B, H, L_q, L_k]`` relative position bias or attention
    score matrices; computes each ``q_tile_size`` block with exact sliding K/V slicing
    ``[max(0, q_start - sliding_window + 1) : q_end]`` on sliding layers and
    ``[0 : q_end]`` on causal full layers, checkpointing each tile with
    ``use_reentrant=False`` when gradients are enabled.
    """
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    if q_tile_size < 1:
        raise ValueError(f"q_tile_size must be >= 1, got {q_tile_size!r}")

    cache_layer_idx = int(getattr(attn_mod, "layer_idx", 0)) + int(cache_offset)
    input_shape = hidden_states.shape[:-1]
    q_len = int(hidden_states.shape[1])

    position_ids = kwargs.get("position_ids")
    if position_ids is None:
        position_ids = torch.arange(q_len, device=hidden_states.device).unsqueeze(0)

    query_states = attn_mod.q_proj(hidden_states, position_ids)
    key_states = attn_mod.k_proj(
        key_hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
    )
    value_states = attn_mod.v_proj(
        value_hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
    )

    if cache is not None:
        key_states, value_states = cache.update(
            key_states, value_states, cache_layer_idx, kwargs=kwargs
        )

    kv_len = int(key_states.shape[2])
    rpb = attn_mod.relative_position_bias
    rel_states = rpb.linear(hidden_states).view(*input_shape, rpb.num_heads, -1)
    rel_states = rpb.norm(rel_states, position_ids)
    rel_proj = rpb.proj
    rel_extent = int(rpb.rel_extent)

    sinks = attn_mod.sink_proj(hidden_states).transpose(1, 2).unsqueeze(-1)

    num_kv_groups = int(attn_mod.num_key_value_groups)
    scaling = float(attn_mod.scaling)
    dropout_p = 0.0 if not attn_mod.training else float(getattr(attn_mod, "attention_dropout", 0.0))
    is_training = bool(attn_mod.training)
    is_causal = bool(getattr(attn_mod, "is_causal", True))
    is_sliding = bool(getattr(attn_mod, "is_sliding", False))
    sliding_window = getattr(attn_mod, "sliding_window", None)
    if sliding_window is not None:
        sliding_window = int(sliding_window)

    # Normalize optional 2D/3D/4D attention masks for safe per-tile & singleton-dim slicing.
    mask_4d: Any | None = None
    mask_is_2d_padding = False
    if attention_mask is not None:
        if attention_mask.ndim == 4:
            mask_4d = attention_mask
        elif attention_mask.ndim == 3:
            mask_4d = attention_mask[:, None, :, :]
        elif attention_mask.ndim == 2:
            mask_4d = attention_mask[:, None, None, :]
            mask_is_2d_padding = True
        else:
            raise ValueError(
                f"Unsupported Inkling2 attention_mask ndim={attention_mask.ndim}; expected 2, 3, or 4"
            )

    def _is_fully_masked_out(mask_slice: Any) -> bool:
        if mask_slice.numel() == 0:
            return True
        if mask_slice.dtype == torch.bool:
            return bool((~mask_slice).all())
        if mask_is_2d_padding:
            return bool((mask_slice == 0).all())
        thresh = torch.finfo(mask_slice.dtype).min / 2.0
        return bool((mask_slice <= thresh).all())

    # Standard uncached causal self-attention allows exact K/V window slicing once we verify
    # that dropped K/V positions are genuinely masked out on each tile.
    can_try_slice_kv = (
        cache is None
        and q_len == kv_len
        and is_causal
        and (relative_distance is None or relative_distance.ndim >= 2)
    )
    default_q_offset = kv_len - q_len

    def _tile_fn(
        q_t: Any,
        k_t: Any,
        v_t: Any,
        rel_s_t: Any,
        rel_p: Any,
        sinks_t: Any,
        rel_d_t: Any,
        mask_t: Any | None,
    ) -> Any:
        rel_logits = (rel_s_t @ rel_p).transpose(1, 2)  # [B, H, B_q, rel_extent]
        gather_idx = rel_d_t.clamp(0, rel_extent - 1).expand(*rel_logits.shape[:2], -1, -1)
        pos_bias = rel_logits.gather(-1, gather_idx)
        pos_bias = pos_bias.masked_fill((rel_d_t < 0) | (rel_d_t >= rel_extent), 0.0)

        k_rep = _repeat_kv(k_t, num_kv_groups)
        v_rep = _repeat_kv(v_t, num_kv_groups)
        attn_scores = torch.matmul(q_t, k_rep.transpose(2, 3)) * scaling
        attn_scores = attn_scores + pos_bias
        if mask_t is not None:
            if mask_t.dtype == torch.bool:
                attn_scores = attn_scores.masked_fill(~mask_t, torch.finfo(attn_scores.dtype).min)
            elif mask_is_2d_padding:
                attn_scores = attn_scores.masked_fill(
                    mask_t == 0, torch.finfo(attn_scores.dtype).min
                )
            else:
                attn_scores = attn_scores + mask_t
        if (mask_t is None or mask_is_2d_padding) and is_causal:
            invalid = rel_d_t < 0
            if is_sliding and sliding_window is not None:
                invalid = invalid | (rel_d_t >= sliding_window)
            attn_scores = attn_scores.masked_fill(invalid, torch.finfo(attn_scores.dtype).min)

        combined = torch.cat([attn_scores, sinks_t], dim=-1).float()
        probs = F.softmax(combined, dim=-1)[..., :-1].to(q_t.dtype)
        if dropout_p > 0.0 and is_training:
            probs = F.dropout(probs, p=dropout_p, training=True)
        return torch.matmul(probs, v_rep).transpose(1, 2)  # [B, B_q, H, D]

    use_ckpt = torch.is_grad_enabled() and any(
        getattr(t, "requires_grad", False)
        for t in (query_states, key_states, value_states, rel_states, rel_proj, sinks)
    )

    tile_outputs: list[Any] = []
    for q_start in range(0, q_len, q_tile_size):
        q_end = min(q_start + q_tile_size, q_len)
        kv_start = 0
        kv_end = kv_len

        if can_try_slice_kv:
            cand_start = (
                max(0, q_start - sliding_window + 1)
                if (is_sliding and sliding_window is not None)
                else 0
            )
            cand_end = q_end

            if cand_start > 0:
                if mask_4d is None or mask_is_2d_padding:
                    if relative_distance is None:
                        kv_start = cand_start
                    else:
                        rel_left = relative_distance[..., q_start:q_end, :cand_start]
                        left_invalid = rel_left < 0
                        if is_sliding and sliding_window is not None:
                            left_invalid = left_invalid | (rel_left >= sliding_window)
                        if bool(left_invalid.all()):
                            kv_start = cand_start
                elif int(mask_4d.shape[3]) > 1:
                    q_sl = slice(q_start, q_end) if int(mask_4d.shape[2]) > 1 else slice(None)
                    if _is_fully_masked_out(mask_4d[:, :, q_sl, :cand_start]):
                        kv_start = cand_start

            if cand_end < kv_len:
                if mask_4d is None or mask_is_2d_padding:
                    if relative_distance is None:
                        kv_end = cand_end
                    else:
                        rel_right = relative_distance[..., q_start:q_end, cand_end:]
                        right_invalid = rel_right < 0
                        if is_sliding and sliding_window is not None:
                            right_invalid = right_invalid | (rel_right >= sliding_window)
                        if bool(right_invalid.all()):
                            kv_end = cand_end
                elif int(mask_4d.shape[3]) > 1:
                    q_sl = slice(q_start, q_end) if int(mask_4d.shape[2]) > 1 else slice(None)
                    if _is_fully_masked_out(mask_4d[:, :, q_sl, cand_end:]):
                        kv_end = cand_end

        q_t = query_states[:, :, q_start:q_end, :]
        k_t = key_states[:, :, kv_start:kv_end, :]
        v_t = value_states[:, :, kv_start:kv_end, :]
        rel_s_t = rel_states[:, q_start:q_end, :, :]
        sinks_t = sinks[:, :, q_start:q_end, :]
        if relative_distance is not None:
            rel_d_t = relative_distance[..., q_start:q_end, kv_start:kv_end]
        else:
            q_pos = (
                torch.arange(q_start, q_end, device=hidden_states.device, dtype=torch.long)
                + default_q_offset
            )
            kv_pos = torch.arange(kv_start, kv_end, device=hidden_states.device, dtype=torch.long)
            rel_d_t = q_pos[:, None] - kv_pos[None, :]
        if mask_4d is not None:
            q_sl = slice(q_start, q_end) if int(mask_4d.shape[2]) > 1 else slice(None)
            k_sl = slice(kv_start, kv_end) if int(mask_4d.shape[3]) > 1 else slice(None)
            mask_t = mask_4d[:, :, q_sl, k_sl]
        else:
            mask_t = None

        if use_ckpt:
            tile_out = checkpoint(
                _tile_fn,
                q_t,
                k_t,
                v_t,
                rel_s_t,
                rel_proj,
                sinks_t,
                rel_d_t,
                mask_t,
                use_reentrant=False,
            )
        else:
            tile_out = _tile_fn(q_t, k_t, v_t, rel_s_t, rel_proj, sinks_t, rel_d_t, mask_t)
        tile_outputs.append(tile_out)

    attn_output = torch.cat(tile_outputs, dim=1) if len(tile_outputs) > 1 else tile_outputs[0]
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = attn_mod.o_proj(attn_output, hidden_states)
    return attn_output, None


def _make_sliding_attention_forward(q_tile_size: int) -> Callable[..., tuple[Any, Any | None]]:
    """Patched forward matching ``Inkling2SlidingAttention.forward`` exact positional signature."""

    def _sliding_tiled_forward(
        self: Any,
        hidden_states: Any,
        attention_mask: Any | None,
        relative_distance: Any,
        conv_mask: Any | None = None,
        cache: Any | None = None,
        key_hidden_states: Any | None = None,
        value_hidden_states: Any | None = None,
        cache_offset: int = 0,
        **kwargs: Any,
    ) -> tuple[Any, Any | None]:
        if cache is None and "past_key_values" in kwargs:
            cache = kwargs.pop("past_key_values")
        if kwargs.get("output_attentions"):
            orig = getattr(self, "_orig_inkling2_forward", None)
            if orig is not None:
                return orig(
                    self,
                    hidden_states,
                    attention_mask,
                    relative_distance,
                    conv_mask=conv_mask,
                    cache=cache,
                    key_hidden_states=key_hidden_states,
                    value_hidden_states=value_hidden_states,
                    cache_offset=cache_offset,
                    **kwargs,
                )
        tile_sz = int(getattr(self, "_inkling2_q_tile_size", q_tile_size))
        k_in = hidden_states if key_hidden_states is None else key_hidden_states
        v_in = hidden_states if value_hidden_states is None else value_hidden_states
        return _inkling2_tiled_attention_core(
            self,
            hidden_states,
            k_in,
            v_in,
            attention_mask,
            relative_distance,
            conv_mask=conv_mask,
            cache=cache,
            cache_offset=cache_offset,
            q_tile_size=tile_sz,
            kwargs=kwargs,
        )

    _sliding_tiled_forward._is_inkling2_tiled_forward = True  # type: ignore[attr-defined]
    return _sliding_tiled_forward


def _make_full_attention_forward(q_tile_size: int) -> Callable[..., tuple[Any, Any | None]]:
    """Patched forward matching ``Inkling2FullAttention.forward`` exact positional signature."""

    def _full_tiled_forward(
        self: Any,
        hidden_states: Any,
        key_hidden_states: Any,
        value_hidden_states: Any,
        attention_mask: Any | None,
        relative_distance: Any,
        conv_mask: Any | None = None,
        cache: Any | None = None,
        cache_offset: int = 0,
        **kwargs: Any,
    ) -> tuple[Any, Any | None]:
        if cache is None and "past_key_values" in kwargs:
            cache = kwargs.pop("past_key_values")
        if kwargs.get("output_attentions"):
            orig = getattr(self, "_orig_inkling2_forward", None)
            if orig is not None:
                return orig(
                    self,
                    hidden_states,
                    key_hidden_states,
                    value_hidden_states,
                    attention_mask,
                    relative_distance,
                    conv_mask=conv_mask,
                    cache=cache,
                    cache_offset=cache_offset,
                    **kwargs,
                )
        tile_sz = int(getattr(self, "_inkling2_q_tile_size", q_tile_size))
        return _inkling2_tiled_attention_core(
            self,
            hidden_states,
            key_hidden_states,
            value_hidden_states,
            attention_mask,
            relative_distance,
            conv_mask=conv_mask,
            cache=cache,
            cache_offset=cache_offset,
            q_tile_size=tile_sz,
            kwargs=kwargs,
        )

    _full_tiled_forward._is_inkling2_tiled_forward = True  # type: ignore[attr-defined]
    return _full_tiled_forward


def install_inkling2_mem_efficient_attention(
    model: Any | None = None,
    *,
    q_tile_size: int = INKLING2_DEFAULT_Q_TILE_SIZE,
) -> bool:
    """Install fused Q-tiled Attention + RelBias directly on Inkling2 text attention classes/modules.

    Patches ONLY ``Inkling2SlidingAttention.forward`` and ``Inkling2FullAttention.forward``
    (never global ``eager_attention_forward``, which would break ``Inkling2BlockAttentionResidual``
    and ``Inkling2VisionAttention``). Returns ``True`` if at least one class or module was patched.
    """
    if not isinstance(q_tile_size, int) or isinstance(q_tile_size, bool) or q_tile_size < 1:
        raise ValueError(f"q_tile_size must be a positive integer, got {q_tile_size!r}")

    sliding_fwd = _make_sliding_attention_forward(q_tile_size)
    full_fwd = _make_full_attention_forward(q_tile_size)
    patched = False

    # 1. Patch HF transformers Inkling2 attention classes if available.
    try:
        mod = importlib.import_module("transformers.models.inkling2.modeling_inkling2")
    except ImportError:
        mod = None

    if mod is not None:
        for cls_name, fn in (
            ("Inkling2SlidingAttention", sliding_fwd),
            ("Inkling2FullAttention", full_fwd),
        ):
            cls = getattr(mod, cls_name, None)
            if isinstance(cls, type):
                cur = getattr(cls, "forward", None)
                if not getattr(cur, "_is_inkling2_tiled_forward", False):
                    if cur is not None and not hasattr(cls, "_orig_inkling2_forward"):
                        cls._orig_inkling2_forward = cur
                cls._inkling2_q_tile_size = q_tile_size
                cls.forward = fn
                patched = True

    # 2. Patch matching module instances on `model` (also supports standalone/synthetic modules).
    if model is not None and hasattr(model, "modules"):
        for sub in model.modules():
            cname = type(sub).__name__
            if cname == "Inkling2SlidingAttention":
                cls_fwd = type(sub).forward
                if not hasattr(sub, "_orig_inkling2_forward") and not getattr(
                    cls_fwd, "_is_inkling2_tiled_forward", False
                ):
                    sub._orig_inkling2_forward = cls_fwd
                sub._inkling2_q_tile_size = q_tile_size
                sub.forward = types.MethodType(sliding_fwd, sub)
                patched = True
            elif cname == "Inkling2FullAttention":
                cls_fwd = type(sub).forward
                if not hasattr(sub, "_orig_inkling2_forward") and not getattr(
                    cls_fwd, "_is_inkling2_tiled_forward", False
                ):
                    sub._orig_inkling2_forward = cls_fwd
                sub._inkling2_q_tile_size = q_tile_size
                sub.forward = types.MethodType(full_fwd, sub)
                patched = True

    return patched


# ---------------------------------------------------------------------------
# 4. Chunked lm_head + final_logit_softcapping + CE Loss / Completion Logprobs
# ---------------------------------------------------------------------------


def _extract_logit_softcap(model: Any, config: Any | None = None) -> float | None:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    sc_mod = getattr(base, "logit_softcap", None)
    if sc_mod is not None:
        val = getattr(sc_mod, "softcap", None)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and float(val) > 0.0:
            return float(val)
    cfg = config if config is not None else getattr(base, "config", None)
    for candidate in (_config_attr(cfg, "text_config"), cfg):
        val = _config_attr(candidate, "final_logit_softcapping")
        if isinstance(val, (int, float)) and not isinstance(val, bool) and float(val) > 0.0:
            return float(val)
    return None


def should_use_chunked_lm_head(model: Any, config: Any | None = None) -> bool:
    """Return True when chunked ``lm_head`` should be active (Inkling2, softcap, or >=150K vocab)."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if getattr(base, "model", None) is None or getattr(base, "lm_head", None) is None:
        return False
    cfg = config if config is not None else getattr(base, "config", None)
    if is_inkling_model(cfg):
        return True
    if _extract_logit_softcap(base, cfg) is not None:
        return True
    for candidate in (_config_attr(cfg, "text_config"), cfg):
        for attr in ("unpadded_vocab_size", "vocab_size"):
            v = _config_attr(candidate, attr)
            if (
                isinstance(v, int)
                and not isinstance(v, bool)
                and v >= INKLING2_LARGE_VOCAB_CHUNK_THRESHOLD
            ):
                return True
    lm_head = getattr(base, "lm_head", None)
    out_features = getattr(lm_head, "out_features", None)
    if isinstance(out_features, int) and out_features >= INKLING2_LARGE_VOCAB_CHUNK_THRESHOLD:
        return True
    return False


def chunked_lm_head_ce_loss(
    hidden_states: Any,
    labels: Any,
    lm_head: Callable[[Any], Any],
    *,
    logit_softcap: float | None = None,
    chunk_size: int = INKLING2_DEFAULT_LM_HEAD_CHUNK_SIZE,
    ignore_index: int = -100,
) -> Any:
    """Exact chunked FP32 ``lm_head`` + ``logit_softcap`` + cross-entropy loss.

    Avoids materializing full ``[N, V]`` FP32 logits (18-30 GiB on 200K vocab) by
    processing ``chunk_size``-token slices with ``use_reentrant=False`` checkpointing
    when gradients are enabled, accumulating ``reduction="sum"`` and dividing by the
    exact number of non-ignored target tokens.
    """
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size < 1:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}")

    h_flat = hidden_states.reshape(-1, hidden_states.shape[-1])
    y_flat = labels.reshape(-1).to(device=h_flat.device, dtype=torch.long)
    n_tokens = int(h_flat.shape[0])
    if n_tokens != int(y_flat.shape[0]):
        raise ValueError(
            f"hidden_states token count ({n_tokens}) != labels token count ({int(y_flat.shape[0])})"
        )
    if n_tokens == 0:
        raise ValueError("chunked_lm_head_ce_loss requires at least 1 token")

    softcap = float(logit_softcap) if (logit_softcap is not None and logit_softcap > 0.0) else None
    lm_head_trainable = hasattr(lm_head, "parameters") and any(
        p.requires_grad for p in lm_head.parameters()
    )
    use_ckpt = torch.is_grad_enabled() and (bool(h_flat.requires_grad) or lm_head_trainable)

    def _chunk_nll(h_c: Any, y_c: Any) -> Any:
        logits = lm_head(h_c).float()
        if softcap is not None:
            logits = torch.tanh(logits / softcap) * softcap
        return F.cross_entropy(logits, y_c, ignore_index=ignore_index, reduction="sum")

    valid_mask = y_flat != ignore_index
    total_valid = int(valid_mask.sum().item())
    if total_valid == 0:
        if torch.is_grad_enabled() and (bool(h_flat.requires_grad) or lm_head_trainable):

            def _zero_anchor(h_c: Any) -> Any:
                return lm_head(h_c).float().sum() * 0.0

            anchor = (
                checkpoint(_zero_anchor, h_flat[:1], use_reentrant=False)
                if use_ckpt
                else _zero_anchor(h_flat[:1])
            )
            return anchor + float("nan")
        return torch.tensor(float("nan"), dtype=torch.float32, device=h_flat.device)

    total_nll: Any = None
    for start in range(0, n_tokens, chunk_size):
        end = min(start + chunk_size, n_tokens)
        y_c = y_flat[start:end]
        if not bool((y_c != ignore_index).any()):
            continue
        h_c = h_flat[start:end]
        if use_ckpt:
            nll_c = checkpoint(_chunk_nll, h_c, y_c, use_reentrant=False)
        else:
            nll_c = _chunk_nll(h_c, y_c)
        total_nll = nll_c if total_nll is None else (total_nll + nll_c)

    assert total_nll is not None
    return total_nll / float(total_valid)


def chunked_lm_head_completion_logprobs(
    hidden_states: Any,
    target_ids: Any,
    lm_head: Callable[[Any], Any],
    *,
    logit_softcap: float | None = None,
    temperature: float = 1.0,
    chunk_size: int = INKLING2_DEFAULT_LM_HEAD_CHUNK_SIZE,
) -> tuple[Any, Any]:
    """Exact chunked FP32 ``lm_head`` + ``logit_softcap`` completion logprobs ``(lp_temp, lp_t1)``.

    Processes ``chunk_size``-token slices with ``use_reentrant=False`` checkpointing
    so only one ``[chunk_size, vocab]`` FP32 tensor exists at any point in forward or backward.
    """
    import torch
    from torch.utils.checkpoint import checkpoint

    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size < 1:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}")
    if isinstance(temperature, bool):
        raise ValueError(f"temperature must be positive and finite, got {temperature!r}")
    temp = float(temperature)
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"temperature must be positive and finite, got {temperature!r}")
    if logit_softcap is not None and (
        isinstance(logit_softcap, bool) or not math.isfinite(float(logit_softcap))
    ):
        raise ValueError(f"logit_softcap must be finite when provided, got {logit_softcap!r}")

    h_flat = hidden_states.reshape(-1, hidden_states.shape[-1])
    if isinstance(target_ids, torch.Tensor):
        t_flat = target_ids.reshape(-1).to(device=h_flat.device, dtype=torch.long)
    else:
        t_flat = torch.tensor(list(target_ids), dtype=torch.long, device=h_flat.device)
    n_tokens = int(h_flat.shape[0])
    if n_tokens != int(t_flat.shape[0]):
        raise ValueError(
            f"hidden_states token count ({n_tokens}) != target_ids length ({int(t_flat.shape[0])})"
        )
    if n_tokens == 0:
        raise ValueError("chunked_lm_head_completion_logprobs requires at least 1 token")

    softcap = float(logit_softcap) if (logit_softcap is not None and logit_softcap > 0.0) else None
    lm_head_trainable = hasattr(lm_head, "parameters") and any(
        p.requires_grad for p in lm_head.parameters()
    )
    use_ckpt = torch.is_grad_enabled() and (bool(h_flat.requires_grad) or lm_head_trainable)

    def _chunk_lp_t1(h_c: Any, t_c: Any) -> Any:
        logits = lm_head(h_c).float()
        if softcap is not None:
            logits = torch.tanh(logits / softcap) * softcap
        return logits.log_softmax(dim=-1).gather(-1, t_c[:, None]).squeeze(-1)

    def _chunk_lp_both(h_c: Any, t_c: Any) -> tuple[Any, Any]:
        logits = lm_head(h_c).float()
        if softcap is not None:
            logits = torch.tanh(logits / softcap) * softcap
        lp_t1_c = logits.log_softmax(dim=-1).gather(-1, t_c[:, None]).squeeze(-1)
        lp_temp_c = (logits / temp).log_softmax(dim=-1).gather(-1, t_c[:, None]).squeeze(-1)
        return lp_temp_c, lp_t1_c

    t1_parts: list[Any] = []
    temp_parts: list[Any] = []
    for start in range(0, n_tokens, chunk_size):
        end = min(start + chunk_size, n_tokens)
        h_c = h_flat[start:end]
        t_c = t_flat[start:end]
        if temp == 1.0:
            lp_t1_c = (
                checkpoint(_chunk_lp_t1, h_c, t_c, use_reentrant=False)
                if use_ckpt
                else _chunk_lp_t1(h_c, t_c)
            )
            t1_parts.append(lp_t1_c)
        else:
            lp_temp_c, lp_t1_c = (
                checkpoint(_chunk_lp_both, h_c, t_c, use_reentrant=False)
                if use_ckpt
                else _chunk_lp_both(h_c, t_c)
            )
            temp_parts.append(lp_temp_c)
            t1_parts.append(lp_t1_c)

    lp_t1 = torch.cat(t1_parts, dim=0) if len(t1_parts) > 1 else t1_parts[0]
    if lp_t1._base is not None:
        lp_t1 = lp_t1.clone()
    if temp == 1.0:
        return lp_t1, lp_t1
    lp_temp = torch.cat(temp_parts, dim=0) if len(temp_parts) > 1 else temp_parts[0]
    if lp_temp._base is not None:
        lp_temp = lp_temp.clone()
    return lp_temp, lp_t1


@contextlib.contextmanager
def _chunked_head_request(spec: dict[str, Any]) -> Iterator[dict[str, Any]]:
    prev = getattr(_CHUNKED_HEAD_TLS, "spec", None)
    _CHUNKED_HEAD_TLS.spec = spec
    try:
        yield spec
    finally:
        _CHUNKED_HEAD_TLS.spec = prev


def install_inkling2_chunked_lm_head(model: Any) -> bool:
    """Install an FSDP2-safe in-forward chunked ``lm_head`` hook on the base CausalLM module.

    When a chunked-head request is active on the current thread, ``base.forward(...)``
    runs ``self.model(...)`` and immediately computes chunked ``self.lm_head`` +
    ``logit_softcap`` CE or completion logprobs **inside** root ``fully_shard(model)``
    so ``lm_head.weight`` is unsharded exactly once per forward/backward and full
    ``[L_comp, vocab]`` logits are never allocated. When no request is active (e.g.
    ``logits_to_keep=1`` reload parity checks), ``base.forward`` runs unmodified.
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if getattr(base, "model", None) is None or getattr(base, "lm_head", None) is None:
        return False
    if getattr(base, "_inkling2_chunked_lm_head_installed", False):
        return True

    orig_forward = base.forward

    def _chunked_aware_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        req = getattr(_CHUNKED_HEAD_TLS, "spec", None)
        if req is None or req.get("target_base") is not self:
            return orig_forward(*args, **kwargs)

        # Strip CausalLM-only kwargs before invoking inner backbone self.model(...).
        inner_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k not in ("labels", "logits_to_keep", "num_logits_to_keep")
        }
        outputs = self.model(*args, **inner_kwargs)
        hidden = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
        softcap = _extract_logit_softcap(self)
        chunk_size = int(req["chunk_size"])
        mode = req["mode"]

        if mode == "ce":
            prompt_tokens = req.get("prompt_tokens")
            labels = req["labels"]
            total_tokens = int(hidden.shape[1])
            if prompt_tokens is not None:
                shift_h = hidden[:, prompt_tokens - 1 : total_tokens - 1, :]
                shift_y = labels[:, prompt_tokens:]
            else:
                shift_h = hidden[:, :-1, :]
                shift_y = labels[:, 1:]
            loss = chunked_lm_head_ce_loss(
                shift_h,
                shift_y,
                self.lm_head,
                logit_softcap=softcap,
                chunk_size=chunk_size,
            )
            req["result"] = loss
            # Return a plain dict (pytree-registered) so FSDP2's collect_grad_tensors
            # attaches root _pre_backward to unshard lm_head.weight before recomputation!
            return {"loss": loss, "logits": None}

        if mode == "logprobs":
            n_tok = int(req["n_tok"])
            target_ids = req["target_ids"]
            temperature = float(req["temperature"])
            comp_h = hidden[0, -n_tok:, :]
            if int(comp_h.shape[0]) != n_tok:
                raise RuntimeError(
                    f"Expected {n_tok} completion hidden states, got {int(comp_h.shape[0])}"
                )
            lp_temp, lp_t1 = chunked_lm_head_completion_logprobs(
                comp_h,
                target_ids,
                self.lm_head,
                logit_softcap=softcap,
                temperature=temperature,
                chunk_size=chunk_size,
            )
            req["result"] = (lp_temp, lp_t1)
            if lp_temp is lp_t1:
                return {"lp_t1": lp_t1}
            return {"lp_temp": lp_temp, "lp_t1": lp_t1}

        raise ValueError(f"Unsupported chunked head mode: {mode!r}")

    base._orig_inkling2_lm_head_forward = orig_forward
    base._inkling2_chunked_lm_head_installed = True
    base.forward = types.MethodType(_chunked_aware_forward, base)
    return True


def install_inkling2_post_peft_patches(
    model: Any,
    *,
    q_tile_size: int = INKLING2_DEFAULT_Q_TILE_SIZE,
) -> dict[str, bool]:
    """Install both fused Q-tiled attention and FSDP2-safe chunked ``lm_head`` on ``model``."""
    attn_ok = install_inkling2_mem_efficient_attention(model=model, q_tile_size=q_tile_size)
    head_ok = install_inkling2_chunked_lm_head(model)
    return {"attention_patched": attn_ok, "chunked_lm_head_installed": head_ok}


def chunked_lm_head_ce_loss_for_model(
    model: Any,
    dev_batch: Mapping[str, Any],
    *,
    prompt_tokens: int | None,
    chunk_size: int = INKLING2_DEFAULT_LM_HEAD_CHUNK_SIZE,
) -> Any:
    """Run ``model`` through its root FSDP2 forward with chunked ``lm_head`` + softcap CE loss."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if not getattr(base, "_inkling2_chunked_lm_head_installed", False):
        if not install_inkling2_chunked_lm_head(model):
            raise RuntimeError(
                "Model does not expose .model and .lm_head required for chunked lm_head CE loss"
            )
    labels = dev_batch["labels"]
    inputs = {k: v for k, v in dev_batch.items() if k != "labels"}
    req: dict[str, Any] = {
        "mode": "ce",
        "target_base": base,
        "labels": labels,
        "prompt_tokens": prompt_tokens,
        "chunk_size": int(chunk_size),
        "result": None,
    }
    with _chunked_head_request(req):
        out = model(**inputs, use_cache=False)
    if req["result"] is None:
        raise RuntimeError("Chunked lm_head CE hook was not invoked during model forward")
    if isinstance(out, Mapping) and out.get("loss") is not None:
        return out["loss"]
    return req["result"]


def chunked_completion_logprobs_fast(
    model: Any,
    prompt: Mapping[str, Any],
    tokens: Sequence[int],
    *,
    temperature: float = 1.0,
    device_transfer: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    chunk_size: int = INKLING2_DEFAULT_LM_HEAD_CHUNK_SIZE,
) -> tuple[Any, Any]:
    """FSDP2-safe chunked equivalent of ``completion_logprobs_fast`` for 200K-vocab models."""
    import torch

    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size < 1:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}")
    if isinstance(temperature, bool):
        raise ValueError(f"temperature must be positive and finite, got {temperature!r}")
    temp = float(temperature)
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"temperature must be positive and finite, got {temperature!r}")

    if device_transfer is None:
        from nlop.data import cuda_batch as device_transfer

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
        from nlop.data import build_mm_token_type_ids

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

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if not getattr(base, "_inkling2_chunked_lm_head_installed", False):
        if not install_inkling2_chunked_lm_head(model):
            raise RuntimeError(
                "Model does not expose .model and .lm_head required for chunked completion logprobs"
            )

    dev_batch = device_transfer(batch)
    req: dict[str, Any] = {
        "mode": "logprobs",
        "target_base": base,
        "n_tok": n_tok,
        "target_ids": list(tokens),
        "temperature": float(temperature),
        "chunk_size": int(chunk_size),
        "result": None,
    }
    with _chunked_head_request(req):
        out = model(**dev_batch, use_cache=False)
    if req["result"] is None:
        raise RuntimeError("Chunked lm_head logprobs hook was not invoked during model forward")
    if isinstance(out, Mapping) and "lp_t1" in out:
        lp_t1 = out["lp_t1"]
        lp_temp = out["lp_temp"] if "lp_temp" in out else lp_t1
        return lp_temp, lp_t1
    return req["result"]


# ---------------------------------------------------------------------------
# 5. Dedicated BF16 Inkling2 vLLM Adapter Exporter & Verifier (attn5 & attn7)
# ---------------------------------------------------------------------------


def _assert_no_vision_or_expert_keys(values: Sequence[Any], *, context: str) -> None:
    for item in values:
        if not isinstance(item, str) or not item:
            raise ValueError(f"Invalid empty or non-string {context} entry: {item!r}")
        lower = item.lower()
        if "vision" in lower or "visual" in lower:
            raise ValueError(f"Vision/visual key is forbidden in Inkling2 {context}: {item!r}")
        if any(marker in item for marker in _FORBIDDEN_EXPERT_MARKERS):
            raise ValueError(
                f"Quantized MoE expert key is forbidden in Inkling2 {context}: {item!r}"
            )


def remap_inkling2_lora_key(key: str) -> str:
    """Remap one HF PEFT Inkling2 LoRA key to vLLM ``Inkling2ForConditionalGeneration`` naming.

    Produces ``base_model.model.model.llm.layers.{i}.attn.{target}.lora_{A,B}.weight``
    (matching ``vllm/models/inkling2/nvidia/lora.py`` ``LORA_NAME_PREFIXES = {"model.llm.": "model."}``
    and ``rl_lora/vllm_backend.py:94-107``). Accepts HF keys rooted at:
      - ``base_model.model.model.language_model.layers.{i}...`` (ConditionalGeneration)
      - ``base_model.model.model.layers.{i}...`` (CausalLM)
      - ``base_model.model.model.llm.layers.{i}...`` (already checkpoint-prefixed)
      - same without leading ``base_model.model.``
    Supports both ``attn5`` and ``attn7`` (``+wr_du``, ``+attn_sink_proj``), and fails
    closed on vision/visual keys, quantized expert keys, or unrecognized projections.
    """
    if not isinstance(key, str) or not key:
        raise ValueError("Inkling2 LoRA tensor key must be a nonempty string")
    _assert_no_vision_or_expert_keys([key], context="LoRA tensor key")
    if ".lora_" not in key:
        raise ValueError(f"Expected PEFT LoRA key containing '.lora_', got: {key!r}")

    normalized = key if key.startswith("base_model.model.") else f"base_model.model.{key}"
    if ".model.language_model.layers." in normalized:
        normalized = normalized.replace(".model.language_model.layers.", ".model.llm.layers.", 1)
    elif ".model.llm.layers." in normalized:
        pass
    elif ".model.layers." in normalized:
        normalized = normalized.replace(".model.layers.", ".model.llm.layers.", 1)
    else:
        raise ValueError(
            f"Unrecognized Inkling2 language layer prefix in LoRA key: {key!r} "
            "(expected model.language_model.layers., model.layers., or model.llm.layers.)"
        )

    matched_hf: str | None = None
    matched_vllm: str | None = None
    for hf_sub, vllm_sub in INKLING2_HF_TO_VLLM_ATTN_PROJECTIONS:
        if hf_sub in normalized:
            if matched_hf is not None:
                raise ValueError(f"Ambiguous Inkling2 projection pattern in LoRA key: {key!r}")
            matched_hf = hf_sub
            matched_vllm = vllm_sub
    if matched_hf is None or matched_vllm is None:
        raise ValueError(
            f"Unsupported Inkling2 HF LoRA projection key {key!r}; expected one of the 7 "
            f"supported attention projections -> {INKLING2_VLLM_ATTN7_TARGET_MODULES}"
        )

    remapped = normalized.replace(matched_hf, matched_vllm, 1)
    if not _VLLM_INKLING2_KEY_RE.fullmatch(remapped):
        raise ValueError(
            f"Remapped Inkling2 vLLM LoRA key {remapped!r} (from {key!r}) failed canonical "
            "format base_model.model.model.llm.layers.<idx>.attn.<target>.lora_<A|B>.weight"
        )
    return remapped


def _vllm_target_from_remapped_inkling2_key(remapped_key: str) -> str:
    match = _VLLM_INKLING2_KEY_RE.fullmatch(remapped_key)
    if match is None:
        raise ValueError(f"Unrecognized vLLM Inkling2 LoRA key: {remapped_key!r}")
    return match.group(1)


def _validate_inkling2_lora_pairs(tensors: Mapping[str, Mapping[str, Any]]) -> None:
    """Verify every Inkling2 LoRA module has paired 2D lora_A/lora_B tensors with matching rank."""
    pairs: dict[str, dict[str, list[int]]] = {}
    for key, desc in tensors.items():
        match = _VLLM_INKLING2_KEY_RE.fullmatch(key)
        if match is None:
            raise ValueError(f"Unrecognized vLLM Inkling2 LoRA key: {key!r}")
        ab = match.group(2)
        prefix = key.rsplit(".lora_", 1)[0]
        shape = desc.get("shape")
        if not isinstance(shape, list) or len(shape) != 2 or any(int(d) <= 0 for d in shape):
            raise ValueError(f"Expected 2D non-empty LoRA tensor shape for {key!r}, got {shape!r}")
        pairs.setdefault(prefix, {})[ab] = [int(shape[0]), int(shape[1])]
    for prefix, entry in sorted(pairs.items()):
        if set(entry) != {"A", "B"}:
            raise ValueError(
                f"Incomplete Inkling2 LoRA pair for {prefix!r}: found {sorted(entry)}, "
                "expected both lora_A.weight and lora_B.weight"
            )
        if entry["A"][0] != entry["B"][1]:
            raise ValueError(
                f"Inkling2 LoRA rank mismatch for {prefix!r}: "
                f"lora_A shape {entry['A']} incompatible with lora_B shape {entry['B']}"
            )


def remap_inkling2_safetensors_bytes(
    raw: bytes, *, use_torch: bool = True
) -> tuple[bytes, dict[str, Any]]:
    """Remap HF Inkling2 safetensors bytes to vLLM keys and cast every tensor to BF16."""
    tensors, metadata, payload = _parse_safetensors_bytes(raw)
    remapped_entries: dict[str, tuple[str, dict[str, Any]]] = {}
    for src_key in sorted(tensors):
        dst_key = remap_inkling2_lora_key(src_key)
        if dst_key in remapped_entries:
            raise ValueError(f"Remapped Inkling2 vLLM LoRA key collision: {dst_key!r}")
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
        present_targets.add(_vllm_target_from_remapped_inkling2_key(dst_key))

    _validate_inkling2_lora_pairs(out_tensors)
    out_payload = b"".join(out_payload_parts)
    output_bytes = _encode_safetensors_bytes(out_tensors, metadata, out_payload)
    ordered_targets = [t for t in INKLING2_VLLM_ATTN7_TARGET_MODULES if t in present_targets]
    info = {
        "tensor_count": len(out_tensors),
        "dtype": "BF16",
        "payload_bytes": len(out_payload),
        "payload_sha256": _sha256_bytes(out_payload),
        "vllm_target_modules": ordered_targets,
    }
    return output_bytes, info


def export_inkling2_vllm_adapter(
    hf_dir: Path | str,
    vllm_dir: Path | str,
    *,
    overwrite: bool = False,
    use_torch: bool = True,
) -> dict[str, Any]:
    """Atomically export an Inkling2 HF PEFT adapter into vLLM BF16 format (``attn5`` or ``attn7``).

    Maps language attention keys to ``base_model.model.model.llm.layers.{i}.attn.{target}.lora_{A,B}.weight``,
    casts every tensor to ``BF16``, asserts zero vision/expert keys, sets ``inference_mode=True``,
    and writes an atomic SHA-256 ``remap_manifest.json`` (``format="vllm-inkling2-lora-v1"``).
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
    raw_cfg_targets = cfg.get("target_modules")
    if isinstance(raw_cfg_targets, str):
        _assert_no_vision_or_expert_keys([raw_cfg_targets], context="source target_modules")
    elif isinstance(raw_cfg_targets, Sequence):
        _assert_no_vision_or_expert_keys(list(raw_cfg_targets), context="source target_modules")

    vllm_weights_bytes, remap_info = remap_inkling2_safetensors_bytes(
        source_weights_bytes, use_torch=use_torch
    )
    out_tensors, _meta, _out_payload = _parse_safetensors_bytes(vllm_weights_bytes)
    _assert_no_vision_or_expert_keys(list(out_tensors.keys()), context="exported tensor key")

    vllm_cfg = dict(cfg)
    vllm_cfg["target_modules"] = list(remap_info["vllm_target_modules"])
    vllm_cfg["inference_mode"] = True
    vllm_config_bytes = (
        json.dumps(vllm_cfg, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")

    manifest = {
        "schema_version": INKLING2_VLLM_EXPORT_SCHEMA_VERSION,
        "format": INKLING2_VLLM_EXPORT_FORMAT,
        "model_family": "inkling2",
        "dtype": "BF16",
        "tensor_count": remap_info["tensor_count"],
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


def verify_inkling2_vllm_adapter(
    vllm_dir: Path | str,
    *,
    expected_hf_dir: Path | str | None = None,
    expected_family: Any | None = None,
    use_torch: bool = True,
) -> dict[str, Any]:
    """Fail-closed verification of an Inkling2 vLLM-exported BF16 adapter directory."""
    if expected_family is not None:
        expected_name = getattr(expected_family, "name", expected_family)
        if not isinstance(expected_name, str) or expected_name not in (
            "inkling2",
            INKLING2_VLLM_EXPORT_FORMAT,
        ):
            raise ValueError(
                f"Export manifest model_family 'inkling2' (format {INKLING2_VLLM_EXPORT_FORMAT!r}) "
                f"disagrees with expected family {expected_name!r}"
            )
    root = Path(vllm_dir)
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Exported Inkling2 vLLM adapter must be a real directory: {root}")
    manifest_path = root / "remap_manifest.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise ValueError(f"Missing remap_manifest.json in {root}")
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != INKLING2_VLLM_EXPORT_SCHEMA_VERSION
        or manifest.get("format") != INKLING2_VLLM_EXPORT_FORMAT
        or manifest.get("model_family") != "inkling2"
    ):
        raise ValueError("Unsupported or malformed Inkling2 vLLM remap_manifest.json")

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
            raise ValueError(f"Exported Inkling2 adapter SHA-256 integrity mismatch for {name}")
        raw_files[name] = data

    tensors, _metadata, payload = _parse_safetensors_bytes(raw_files["adapter_model.safetensors"])
    if len(tensors) != manifest.get("tensor_count"):
        raise ValueError("Exported Inkling2 adapter tensor count disagrees with manifest")
    if len(payload) != manifest.get("payload_bytes") or _sha256_bytes(payload) != manifest.get(
        "payload_sha256"
    ):
        raise ValueError("Exported Inkling2 adapter tensor payload digest disagrees with manifest")

    _assert_no_vision_or_expert_keys(list(tensors.keys()), context="exported tensor key")
    _validate_inkling2_lora_pairs(tensors)
    observed_targets: set[str] = set()
    for key, descriptor in tensors.items():
        if descriptor.get("dtype") != "BF16":
            raise ValueError(
                f"Exported Inkling2 vLLM tensor {key!r} must have dtype BF16, "
                f"got {descriptor.get('dtype')!r}"
            )
        observed_targets.add(_vllm_target_from_remapped_inkling2_key(key))
    ordered_observed = [t for t in INKLING2_VLLM_ATTN7_TARGET_MODULES if t in observed_targets]

    cfg = json.loads(raw_files["adapter_config.json"].decode("utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError("Exported adapter_config.json must be a JSON object")
    _validate_source_adapter_config_no_vision(cfg)
    if cfg.get("inference_mode") is not True:
        raise ValueError("Exported Inkling2 adapter_config.json must set inference_mode=True")
    cfg_targets = cfg.get("target_modules")
    if not isinstance(cfg_targets, list) or not cfg_targets:
        raise ValueError("Exported adapter_config.json must declare non-empty target_modules list")
    _assert_no_vision_or_expert_keys(cfg_targets, context="exported target_modules")
    if any(t not in _INKLING2_VLLM_TARGET_SET for t in cfg_targets):
        raise ValueError(f"Unsupported Inkling2 vLLM target_modules entries: {cfg_targets!r}")
    if cfg_targets != ordered_observed or manifest.get("target_modules") != ordered_observed:
        raise ValueError(
            "Exported Inkling2 target_modules disagrees with safetensors keys or manifest"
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
        expected_vllm_bytes, expected_info = remap_inkling2_safetensors_bytes(
            (hf_root / "adapter_model.safetensors").read_bytes(), use_torch=use_torch
        )
        exp_tensors, _exp_meta, exp_payload = _parse_safetensors_bytes(expected_vllm_bytes)
        if set(exp_tensors) != set(tensors):
            raise ValueError("Exported Inkling2 vLLM keys disagree with remapped HF source keys")
        if _sha256_bytes(exp_payload) != _sha256_bytes(payload):
            raise ValueError("Exported Inkling2 vLLM BF16 payload disagrees with HF source weights")
        if expected_info["tensor_count"] != len(tensors):
            raise ValueError("Exported Inkling2 tensor count disagrees with HF source")

    return {
        "verified": True,
        "format": INKLING2_VLLM_EXPORT_FORMAT,
        "model_family": "inkling2",
        "dtype": "BF16",
        "tensor_count": len(tensors),
        "target_modules": ordered_observed,
        "payload_sha256": manifest["payload_sha256"],
        "manifest_sha256": _sha256_bytes(manifest_bytes),
    }


# ---------------------------------------------------------------------------
# 6. Streaming NVFP4+MXFP8 Checkpoint Loader & Vision Axial RoPE Recomputation
# ---------------------------------------------------------------------------

_VISION_LAYER_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(vision_tower\.layers\.\d+)\.ln_1\."), r"\1.layernorm_before."),
    (re.compile(r"(vision_tower\.layers\.\d+)\.ln_2\."), r"\1.layernorm_after."),
    (re.compile(r"(vision_tower\.layers\.\d+)\.mlp\.c_fc\."), r"\1.mlp.fc1."),
    (re.compile(r"(vision_tower\.layers\.\d+)\.mlp\.c_proj\."), r"\1.mlp.fc2."),
    (re.compile(r"(vision_tower\.layers\.\d+)\.ls_1\.gamma$"), r"\1.lambda_1"),
    (re.compile(r"(vision_tower\.layers\.\d+)\.ls_2\.gamma$"), r"\1.lambda_2"),
)

_SCONV_WEIGHT_RE = re.compile(r"(convolution|sconv)\.weight(?!_)")
_SCONV_STATIC_RE = re.compile(r"(convolution|sconv)\.static_w$")
_SCONV_PROJ_RE = re.compile(r"(convolution|sconv)\.weight_proj$")
_QKV_INPUT_NORM_RE = re.compile(r"(q|k|v)_input_norm")
_ATTN_RES_ATTN_Q_RE = re.compile(r"attn_res\.attn_queries\.(\d+)$")
_ATTN_RES_MLP_Q_RE = re.compile(r"attn_res\.mlp_queries\.(\d+)$")


def map_inkling2_checkpoint_key_to_hf(
    ckpt_key: str,
    *,
    has_language_model_prefix: bool = True,
) -> str | None:
    """Map one raw Inkling-2-Small checkpoint safetensors key to its HF packed model key.

    Implements all ``transformers 5.x`` ``conversion_mapping.py:301-416`` rules while
    keeping packed NVFP4/MXFP8 ``mlp.experts.{w13,w2}_weight*`` keys un-renamed and
    un-interleaved for ``Inkling2QuantizedFrozenExperts``. Returns ``None`` for MTP keys.
    """
    if ckpt_key.startswith("mtp.") or ".mtp." in ckpt_key:
        return None

    # 1. Unembedding -> lm_head.weight (unpadded from 201024 -> 200058 on load).
    if ckpt_key.startswith("model.llm.unembed."):
        return "lm_head." + ckpt_key.removeprefix("model.llm.unembed.")

    # 2. Vision tower (conversion_mapping.py:309-351).
    if ckpt_key.startswith("model.visual."):
        k = "model.vision_tower." + ckpt_key.removeprefix("model.visual.")
        k = k.replace("vision_tower.backbone.embeddings.", "vision_tower.embeddings.", 1)
        if k.endswith("vision_tower.embeddings.position_embedding"):
            k = k + ".weight"
        k = k.replace("vision_tower.backbone.ln_pre.", "vision_tower.pre_layernorm.", 1)
        k = k.replace("vision_tower.backbone.layers.", "vision_tower.layers.", 1)
        k = k.replace("vision_tower.proj_in.", "vision_tower.merger.linear_1.", 1)
        k = k.replace("vision_tower.proj_out.", "vision_tower.merger.linear_2.", 1)
        for pat, repl in _VISION_LAYER_SUBS:
            k = pat.sub(repl, k)
        return k

    # 3. Language model (conversion_mapping.py:308, 360-415).
    if ckpt_key.startswith("model.llm."):
        lm_prefix = "model.language_model." if has_language_model_prefix else "model."
        suffix = ckpt_key.removeprefix("model.llm.")

        if suffix == "embed.weight":
            return lm_prefix + "embed_tokens.weight"
        if suffix.startswith("embed_norm."):
            return lm_prefix + "embed_tokens." + suffix

        # AttnRes queries (+1 offset on attn_queries.{0..46} -> layers.{1..47}!)
        m_attn = _ATTN_RES_ATTN_Q_RE.fullmatch(suffix)
        if m_attn is not None:
            layer_idx = int(m_attn.group(1)) + 1
            return f"{lm_prefix}layers.{layer_idx}.attention_input.query"
        m_mlp = _ATTN_RES_MLP_Q_RE.fullmatch(suffix)
        if m_mlp is not None:
            return f"{lm_prefix}layers.{int(m_mlp.group(1))}.mlp_input.query"
        if suffix == "attn_res.output_query":
            return lm_prefix + "final_input.query"

        # Quantized packed experts stay exact on-disk names (no dequant / no interleave!).
        if ".mlp.experts.w13_weight" in suffix or ".mlp.experts.w2_weight" in suffix:
            return lm_prefix + suffix

        s = suffix
        s = s.replace("mlp.gate.bias", "mlp.gate.e_score_correction_bias")
        s = s.replace(".attn.", ".self_attn.")
        s = s.replace("self_attn.wq_du", "self_attn.q_proj.linear")
        s = s.replace("self_attn.wk_dv", "self_attn.k_proj.linear")
        s = s.replace("self_attn.wv_dv", "self_attn.v_proj.linear")
        s = s.replace("self_attn.k_sconv.", "self_attn.k_proj.sconv.")
        s = s.replace("self_attn.v_sconv.", "self_attn.v_proj.sconv.")
        s = s.replace("self_attn.rel_logits_proj.", "self_attn.relative_position_bias.")
        s = s.replace("self_attn.wr_du", "self_attn.relative_position_bias.linear")
        s = s.replace("self_attn.q_l2_clip.", "self_attn.q_proj.norm.")
        s = s.replace("self_attn.rel_l2_clip.", "self_attn.relative_position_bias.norm.")
        s = s.replace("self_attn.wo_ud", "self_attn.o_proj.linear")
        s = s.replace("self_attn.gate_attn", "self_attn.o_proj.gate_proj")
        s = s.replace("self_attn.attn_sink_proj", "self_attn.sink_proj")
        s = s.replace("attn_sconv.", "post_attention_convolution.")
        s = s.replace("mlp_sconv.", "post_mlp_convolution.")
        s = _SCONV_WEIGHT_RE.sub(r"\1.conv1d.weight", s)
        s = _SCONV_STATIC_RE.sub(r"\1.static_weight", s)
        s = _SCONV_PROJ_RE.sub(r"\1.weight_proj.weight", s)
        s = s.replace("mlp_norm", "post_attention_layernorm")
        s = s.replace("attn_norm", "input_layernorm")
        s = _QKV_INPUT_NORM_RE.sub(r"\1_input_layernorm", s)
        return lm_prefix + s

    return ckpt_key


def _extract_rope_theta(cfg: Any, *, default: float = 10000.0) -> float:
    if cfg is None:
        return default
    rope_params = _config_attr(cfg, "rope_parameters")
    if isinstance(rope_params, Mapping):
        theta = rope_params.get("rope_theta")
        if isinstance(theta, (int, float)) and not isinstance(theta, bool) and theta > 0:
            return float(theta)
    theta_attr = _config_attr(cfg, "rope_theta")
    if isinstance(theta_attr, (int, float)) and not isinstance(theta_attr, bool) and theta_attr > 0:
        return float(theta_attr)
    return default


def recompute_inkling2_non_persistent_buffers(
    model: Any,
    config: Any,
    *,
    device: Any | None = None,
) -> list[str]:
    """Recompute meta-initialized Inkling2 vision axial RoPE buffers in FP32 on ``device``.

    Specifically recomputes ``model.vision_tower.rotary_emb.{inv_freq, original_inv_freq}``
    via ``compute_axial_rope_parameters`` (with exact fallback from ``vision_config``).
    """
    import torch

    recomputed: list[str] = []
    vision_cfg = _config_attr(config, "vision_config")
    vision_theta = _extract_rope_theta(vision_cfg, default=10000.0)

    for mod_name, mod in model.named_modules():
        if not ("rotary" in mod_name.lower() or hasattr(mod, "inv_freq")):
            continue
        inv_buf = getattr(mod, "inv_freq", None)
        if inv_buf is None or not isinstance(inv_buf, torch.Tensor):
            continue
        target_dev = torch.device(device) if device is not None else inv_buf.device

        new_inv = None
        axial_fn = getattr(mod, "compute_axial_rope_parameters", None)
        if callable(axial_fn) and hasattr(mod, "config"):
            try:
                res = axial_fn(mod.config, device=target_dev)
                if isinstance(res, tuple) and isinstance(res[0], torch.Tensor):
                    new_inv = res[0]
                    if len(res) >= 2 and hasattr(mod, "attention_scaling"):
                        mod.attention_scaling = res[1]
            except Exception:  # noqa: BLE001
                new_inv = None

        if new_inv is None or tuple(new_inv.shape) != tuple(inv_buf.shape):
            spatial_dim = int(inv_buf.numel()) * 2
            new_inv = 1.0 / (
                vision_theta
                ** (
                    torch.arange(0, spatial_dim, 2, dtype=torch.float32, device=target_dev)
                    / spatial_dim
                )
            )
            new_inv = new_inv.reshape(inv_buf.shape)

        new_inv_fp32 = new_inv.to(device=target_dev, dtype=torch.float32)
        with torch.no_grad():
            if inv_buf.dtype == torch.float32 and inv_buf.device == target_dev:
                inv_buf.copy_(new_inv_fp32)
            else:
                mod._buffers["inv_freq"] = new_inv_fp32.clone()
        recomputed.append(f"{mod_name}.inv_freq")

        orig_buf = getattr(mod, "original_inv_freq", None)
        if orig_buf is not None and isinstance(orig_buf, torch.Tensor):
            with torch.no_grad():
                if orig_buf.dtype == torch.float32 and orig_buf.device == target_dev:
                    orig_buf.copy_(new_inv_fp32)
                else:
                    mod._buffers["original_inv_freq"] = new_inv_fp32.clone()
            recomputed.append(f"{mod_name}.original_inv_freq")

    return recomputed


def _is_dtensor(tensor: Any) -> bool:
    return (
        hasattr(tensor, "to_local")
        and hasattr(tensor, "device_mesh")
        and hasattr(tensor, "placements")
    )


def _peft_base_name_to_hf_key(param_name: str) -> str:
    key = param_name
    if key.startswith("base_model.model."):
        key = key.removeprefix("base_model.model.")
    return key.replace(".base_layer.weight", ".weight").replace(".base_layer.bias", ".bias")


def _load_weight_map(checkpoint_dir: Path) -> tuple[dict[str, str], list[str]]:
    index_path = checkpoint_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index_doc = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index_doc.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Malformed model.safetensors.index.json in {checkpoint_dir}")
        shard_order = list(dict.fromkeys(weight_map.values()))
        return {str(k): str(v) for k, v in weight_map.items()}, shard_order

    single = checkpoint_dir / "model.safetensors"
    if not single.is_file():
        raise FileNotFoundError(
            f"Expected model.safetensors.index.json or model.safetensors in {checkpoint_dir}"
        )
    from safetensors import safe_open

    with safe_open(str(single), framework="pt", device="cpu") as sf:
        keys = list(sf.keys())
    return {k: "model.safetensors" for k in keys}, ["model.safetensors"]


def _copy_sliced_tensor_from_shard(
    sf: Any,
    src_key: str,
    param: Any,
    *,
    is_lm_head: bool,
    packed_exact_dtype: bool,
) -> None:
    """Slice directly from safetensors mmap into local FSDP2 DTensor shard (or replicated param)."""
    import torch

    global_shape = tuple(int(d) for d in param.shape)
    if _is_dtensor(param):
        from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

        local_shape, global_offset = compute_local_shape_and_global_offset(
            global_shape, param.device_mesh, param.placements
        )
        local_dst = param.to_local()
        slices = tuple(
            slice(int(off), int(off) + int(sz))
            for off, sz in zip(global_offset, local_shape, strict=True)
        )
    else:
        local_dst = param
        slices = tuple(slice(0, int(sz)) for sz in global_shape)

    if hasattr(sf, "get_slice"):
        py_slice = sf.get_slice(src_key)
        src_shape = tuple(int(d) for d in py_slice.get_shape())
        if src_shape == () and global_shape == (1,):
            local_src = sf.get_tensor(src_key).reshape(1)
        elif is_lm_head and len(src_shape) == len(global_shape) and src_shape[0] > global_shape[0]:
            if src_shape[1:] != global_shape[1:]:
                raise RuntimeError(
                    f"lm_head trailing shape mismatch for {src_key!r}: {src_shape} vs {global_shape}"
                )
            local_src = py_slice[slices]
        elif src_shape != global_shape:
            raise RuntimeError(
                f"Checkpoint tensor shape mismatch for {src_key!r}: "
                f"source {src_shape} != target {global_shape}"
            )
        else:
            local_src = py_slice[slices]
    else:
        full_src = sf.get_tensor(src_key)
        src_shape = tuple(int(d) for d in full_src.shape)
        if src_shape == () and global_shape == (1,):
            local_src = full_src.reshape(1)
        elif is_lm_head and len(src_shape) == len(global_shape) and src_shape[0] > global_shape[0]:
            local_src = full_src[: global_shape[0]][slices]
        elif src_shape != global_shape:
            raise RuntimeError(
                f"Checkpoint tensor shape mismatch for {src_key!r}: "
                f"source {src_shape} != target {global_shape}"
            )
        else:
            local_src = full_src[slices]

    if tuple(int(d) for d in local_src.shape) != tuple(int(d) for d in local_dst.shape):
        raise RuntimeError(
            f"Local FSDP2 shard shape mismatch for {src_key!r}: "
            f"sliced {tuple(local_src.shape)} != dst {tuple(local_dst.shape)}"
        )
    if packed_exact_dtype and local_src.dtype != local_dst.dtype:
        raise RuntimeError(
            f"Packed quantized dtype mismatch for {src_key!r}: "
            f"checkpoint {local_src.dtype} != model {local_dst.dtype}"
        )

    with torch.no_grad():
        local_dst.copy_(local_src.to(device=local_dst.device, dtype=local_dst.dtype))


def load_inkling2_quantized_checkpoint_into_fsdp2(
    model: Any,
    checkpoint_dir: str | Path,
    *,
    device: Any,
    config: Any | None = None,
    rank: int = 0,
) -> dict[str, Any]:
    """Stream Inkling-2-Small NVFP4+MXFP8 safetensors directly into FSDP2 DTensors without BF16 dequant.

    - Slices 3D packed NVFP4 (layers 0..39) and MXFP8 (layers 40..47) expert tensors
      directly from safetensors mmap into each rank's local shard (zero BF16 expansion).
    - Replicates ``outer_scale_denominator`` ``[1]`` buffers on every rank.
    - Unpads ``model.llm.unembed.weight`` (``201024 -> 200058``) into ``lm_head.weight``.
    - Applies all ``conversion_mapping.py:301-415`` rules (including ``+1`` AttnRes
      ``attn_queries`` offset and ``model.visual.backbone`` -> ``model.vision_tower``).
    - Ignores ``mtp.safetensors`` cleanly, verifies 0 missing persistent base params/buffers,
      and recomputes ``model.vision_tower.rotary_emb.{inv_freq, original_inv_freq}`` in FP32.
    """
    import torch
    from safetensors import safe_open

    ckpt_root = Path(checkpoint_dir).resolve(strict=True)
    cfg = config if config is not None else getattr(model, "config", None)
    weight_map, shard_order = _load_weight_map(ckpt_root)

    # Collect every persistent base parameter and buffer (excluding trainable LoRA params).
    target_map: dict[str, tuple[str, Any]] = {}
    persistent_keys: set[str] = set()
    for name, param in model.named_parameters():
        if ".lora_" in name:
            continue
        hf_key = _peft_base_name_to_hf_key(name)
        target_map[hf_key] = (name, param)
        persistent_keys.add(hf_key)

    non_persistent_buf_names: set[str] = set()
    for mod_name, mod in model.named_modules():
        for b_name in getattr(mod, "_non_persistent_buffers_set", ()):
            full_b = f"{mod_name}.{b_name}" if mod_name else b_name
            non_persistent_buf_names.add(full_b)
    for name, buf in model.named_buffers():
        hf_key = _peft_base_name_to_hf_key(name)
        if hf_key in target_map:
            continue
        if name not in non_persistent_buf_names:
            target_map[hf_key] = (name, buf)
            persistent_keys.add(hf_key)

    has_lm_prefix = any(k.startswith("model.language_model.") for k in target_map)

    # Build HF key -> raw checkpoint key map from weight_map (ignoring MTP shards/keys).
    hf_to_src: dict[str, str] = {}
    skipped_mtp = 0
    for src_key, shard_name in weight_map.items():
        if shard_name == "mtp.safetensors" or src_key.startswith("mtp.") or ".mtp." in src_key:
            skipped_mtp += 1
            continue
        mapped = map_inkling2_checkpoint_key_to_hf(src_key, has_language_model_prefix=has_lm_prefix)
        if mapped is None:
            skipped_mtp += 1
            continue
        target_hf_key: str | None = None
        if mapped in target_map:
            target_hf_key = mapped
        elif src_key in target_map:
            target_hf_key = src_key
        elif (
            mapped.endswith(".final_input.query")
            and mapped.replace(".final_input.query", ".output_res.query") in target_map
        ):
            target_hf_key = mapped.replace(".final_input.query", ".output_res.query")

        if target_hf_key is not None:
            if target_hf_key in hf_to_src:
                raise RuntimeError(
                    f"Duplicate Inkling2 checkpoint keys mapped to {target_hf_key!r}: "
                    f"{hf_to_src[target_hf_key]!r} and {src_key!r}"
                )
            hf_to_src[target_hf_key] = src_key

    # Group matched keys by shard so each shard is opened exactly once.
    by_shard: dict[str, list[tuple[str, str]]] = {s: [] for s in shard_order}
    for hf_key, src_key in hf_to_src.items():
        by_shard.setdefault(weight_map[src_key], []).append((hf_key, src_key))

    packed_dtypes = {torch.uint8}
    if hasattr(torch, "float8_e4m3fn"):
        packed_dtypes.add(torch.float8_e4m3fn)

    loaded_keys: set[str] = set()
    packed_tensors_loaded = 0
    t0 = time.perf_counter()

    for shard_name in shard_order:
        if shard_name == "mtp.safetensors":
            continue
        entries = by_shard.get(shard_name) or []
        if not entries:
            continue
        shard_path = ckpt_root / shard_name
        with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
            for hf_key, src_key in entries:
                _pname, param = target_map[hf_key]
                local_dtype = param.to_local().dtype if _is_dtensor(param) else param.dtype
                is_packed = local_dtype in packed_dtypes
                _copy_sliced_tensor_from_shard(
                    sf,
                    src_key,
                    param,
                    is_lm_head=(hf_key == "lm_head.weight"),
                    packed_exact_dtype=is_packed,
                )
                loaded_keys.add(hf_key)
                if is_packed:
                    packed_tensors_loaded += 1
        gc.collect()

    missing_params = persistent_keys - loaded_keys
    if missing_params:
        raise RuntimeError(
            f"Streaming Inkling2 checkpoint load missed {len(missing_params)} persistent base "
            f"parameters/buffers (first 8: {sorted(missing_params)[:8]})"
        )

    recomputed = recompute_inkling2_non_persistent_buffers(model, cfg, device=device)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "rank": rank,
        "shards_read": len([s for s in shard_order if s != "mtp.safetensors" and by_shard.get(s)]),
        "tensors_loaded": len(loaded_keys),
        "packed_quantized_tensors_loaded": packed_tensors_loaded,
        "mtp_keys_skipped": skipped_mtp,
        "recomputed_buffers": recomputed,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def __getattr__(name: str) -> Any:
    """Lazy PEP-562 attribute access for torch-dependent ``Inkling2QuantizedFrozenExperts``."""
    if name == "Inkling2QuantizedFrozenExperts":
        return get_inkling2_quantized_frozen_experts_class()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "INKLING2_DEFAULT_EXPERT_CHUNK_SIZE",
    "INKLING2_DEFAULT_LM_HEAD_CHUNK_SIZE",
    "INKLING2_DEFAULT_Q_TILE_SIZE",
    "INKLING2_E2M1_VALUES",
    "INKLING2_HF_ATTN5_SUFFIXES",
    "INKLING2_HF_ATTN7_SUFFIXES",
    "INKLING2_HF_QV_SUFFIXES",
    "INKLING2_HF_TO_VLLM_ATTN_PROJECTIONS",
    "INKLING2_LARGE_VOCAB_CHUNK_THRESHOLD",
    "INKLING2_MXFP8_DEFAULT_LAYERS",
    "INKLING2_NVFP4_DEFAULT_LAYERS",
    "INKLING2_STOP_TOKEN_IDS",
    "INKLING2_VLLM_ATTN5_TARGET_MODULES",
    "INKLING2_VLLM_ATTN7_TARGET_MODULES",
    "INKLING2_VLLM_EXPORT_FORMAT",
    "INKLING2_VLLM_EXPORT_SCHEMA_VERSION",
    "NODE_LORA_TARGET_PRESETS",
    "chunked_completion_logprobs_fast",
    "chunked_lm_head_ce_loss",
    "chunked_lm_head_ce_loss_for_model",
    "chunked_lm_head_completion_logprobs",
    "create_inkling2_quantized_frozen_experts_class",
    "dequantize_mxfp8_experts",
    "dequantize_nvfp4_experts",
    "export_inkling2_vllm_adapter",
    "get_inkling2_quantized_frozen_experts_class",
    "infer_inkling2_lora_preset_from_targets",
    "install_inkling2_chunked_lm_head",
    "install_inkling2_mem_efficient_attention",
    "install_inkling2_post_peft_patches",
    "install_inkling2_quantized_experts",
    "load_inkling2_quantized_checkpoint_into_fsdp2",
    "make_inkling2_quantized_frozen_experts",
    "map_inkling2_checkpoint_key_to_hf",
    "parse_inkling2_quant_layers",
    "recompute_inkling2_non_persistent_buffers",
    "remap_inkling2_lora_key",
    "remap_inkling2_safetensors_bytes",
    "select_inkling2_lora_targets",
    "should_use_chunked_lm_head",
    "verify_inkling2_vllm_adapter",
]


register_vllm_export_verifier(INKLING2_VLLM_EXPORT_FORMAT, verify_inkling2_vllm_adapter)
