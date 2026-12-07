"""Qwen4 MoE (``qwen4_moe``) Q-tiled memory-efficient QSA Attention + Indexer patches.

Eliminates the ``O(B * H * L^2)`` eager QSA attention OOM (~68.7 GiB at ``L=32768``) and
``O(B * L * index_n_heads * num_groups)`` indexer score-matrix OOM (4.3-17.2 GiB at
32k-65k) while preserving exact forward & backward numerical parity with Hugging Face's
``Qwen4MoeTextAttention`` and ``Qwen4MoeTextQSAIndexer``:

  1. ``Qwen4MoeTextQSAIndexer.forward`` precomputes the 1D ``[B, L, 1]`` sequence boundary
     arrays (``counts``, ``increments``, ``query_counts``, ``sequence_starts``,
     ``first_group``, ``complete_groups``) once across the full sequence (preserving exact
     ``cummax(dim=1)`` semantics on packed multi-sequence batches), then tiles queries by
     ``indexer_q_tile_size`` (default 1024, override via ``NLOP_QWEN4_INDEXER_Q_TILE_SIZE``)
     under ``torch.no_grad()`` to produce bit-for-bit identical ``topk_indices`` with
     ``<140 MiB`` peak memory.
  2. ``Qwen4MoeTextAttention.forward`` skips full-sequence ``build_attention_mask_from_topk``
     when ``_attn_implementation == "eager"`` and ``not output_attentions``, tiling queries
     by ``q_tile_size`` (default 256, override via ``NLOP_QWEN4_Q_TILE_SIZE``) and expanding
     GQA K/V inside each ``use_reentrant=False`` checkpointed tile.
  3. Patches ONLY ``Qwen4MoeTextAttention.forward`` and ``Qwen4MoeTextQSAIndexer.forward``
     (never global ``eager_attention_forward`` or ``Qwen4MoeVisionAttention``).

Importing this module uses ONLY the Python standard library; ``torch``, ``transformers``,
``peft``, ``vllm``, ``numpy``, ``PIL``, ``safetensors``, and ``wandb`` are never imported
at module import time.
"""

from __future__ import annotations

import importlib
import math
import os
import types
from collections.abc import Callable
from typing import Any

QWEN4_DEFAULT_Q_TILE_SIZE = 256
QWEN4_DEFAULT_INDEXER_Q_TILE_SIZE = 1024
QWEN4_Q_TILE_SIZE_ENV = "NLOP_QWEN4_Q_TILE_SIZE"
QWEN4_INDEXER_Q_TILE_SIZE_ENV = "NLOP_QWEN4_INDEXER_Q_TILE_SIZE"


def _resolve_positive_tile_size(
    explicit: int | None,
    *,
    env_var: str,
    default: int,
    label: str,
) -> int:
    if explicit is not None:
        if not isinstance(explicit, int) or isinstance(explicit, bool) or explicit < 1:
            raise ValueError(f"{label} must be a positive integer, got {explicit!r}")
        return explicit
    raw_env = os.environ.get(env_var)
    if raw_env is not None and raw_env.strip():
        try:
            parsed = int(raw_env.strip())
        except ValueError as exc:
            raise ValueError(f"{env_var} must be a positive integer, got {raw_env!r}") from exc
        if parsed < 1:
            raise ValueError(f"{env_var} must be a positive integer, got {parsed!r}")
        return parsed
    return default


# ---------------------------------------------------------------------------
# Reference-exact Qwen4 QSA math helpers (lazy-importing torch inside bodies)
# ---------------------------------------------------------------------------


def _rotate_half(x: Any) -> Any:
    import torch

    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(
    q: Any,
    k: Any | None = None,
    cos: Any | None = None,
    sin: Any | None = None,
    unsqueeze_dim: int = 1,
) -> Any:
    import torch

    cos_u = cos.unsqueeze(unsqueeze_dim)
    sin_u = sin.unsqueeze(unsqueeze_dim)
    rotary_dim = int(cos_u.shape[-1])

    q_rope, q_nope = q[..., :rotary_dim], q[..., rotary_dim:]
    q_rope = (q_rope * cos_u) + (_rotate_half(q_rope) * sin_u)
    q_rotated = torch.cat([q_rope, q_nope], dim=-1)

    if k is not None:
        k_rope, k_nope = k[..., :rotary_dim], k[..., rotary_dim:]
        k_rope = (k_rope * cos_u) + (_rotate_half(k_rope) * sin_u)
        k_rotated = torch.cat([k_rope, k_nope], dim=-1)
        return q_rotated, k_rotated
    return q_rotated


def _repeat_kv(hidden_states: Any, n_rep: int) -> Any:
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    expanded = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
    return expanded.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


def _select_topk_indices(scores: Any, budget: int, *, deterministic: bool = False) -> Any:
    """Select the highest-scoring entries, returning -1 for masked selections."""
    k = min(int(budget), int(scores.shape[-1]))
    if deterministic:
        top_scores, indices = scores.sort(dim=-1, descending=True, stable=True)
        top_scores, indices = top_scores[..., :k], indices[..., :k]
    else:
        top_scores, indices = scores.topk(k, dim=-1)
    return indices.masked_fill(top_scores == float("-inf"), -1)


def _prepare_compression_groups(
    states: Any,
    attention_mask: Any,
    *,
    group_size: int,
    tail: Any | None = None,
) -> tuple[Any, Any]:
    """Combine retained history with incoming valid tokens into compression groups + tail."""
    import torch
    import torch.nn.functional as F

    batch_size, seq_length, dim = states.shape
    device = states.device

    candidate_length = attention_mask.shape[-1] - 1 if attention_mask.ndim == 1 else seq_length
    num_candidates = (candidate_length + group_size - 1) // group_size

    counts = torch.atleast_2d(attention_mask[..., -(seq_length + 1) :])

    past_groups = counts[:, :1] // group_size
    new_groups = counts[:, -1:] // group_size - past_groups

    if tail is None:
        window = states.new_zeros(batch_size, (num_candidates + 1) * group_size, dim)
    else:
        window = F.pad(tail, (0, 0, 0, num_candidates * group_size))

    slots = (counts[:, 1:] - 1 - past_groups * group_size).clamp_min(0)
    valid = counts.diff(dim=1) > 0

    window.scatter_add_(
        1,
        slots[..., None].expand_as(states),
        states.masked_fill(~valid[..., None], 0),
    )

    groups = window.unflatten(1, (-1, group_size))

    batch_indices = torch.arange(batch_size, device=device)
    new_tail = groups[batch_indices, new_groups.squeeze(1)]
    return groups[:, :-1], new_tail


def _build_selection_mask(topk_indices: Any, kv_length: int) -> Any:
    """Convert selected KV indices into a boolean selection mask, ignoring invalid ``-1``."""
    import torch

    topk_valid = topk_indices.ge(0) & topk_indices.lt(kv_length)
    safe_indices = topk_indices.clamp(0, max(kv_length - 1, 0))
    selected_counts = torch.zeros(
        *topk_indices.shape[:-1],
        kv_length,
        dtype=torch.int32,
        device=topk_indices.device,
    )
    if kv_length > 0:
        selected_counts.scatter_add_(-1, safe_indices.long(), topk_valid.int())
    return selected_counts.ne(0)


# ---------------------------------------------------------------------------
# 1. Q-Tiled Qwen4MoeTextQSAIndexer
# ---------------------------------------------------------------------------


def select_compression_indices_tiled(
    q: Any,
    k: Any,
    attention_mask: Any,
    *,
    budget: int,
    group_size: int,
    index_head_dim: int,
    q_tile_size: int = QWEN4_DEFAULT_INDEXER_Q_TILE_SIZE,
    include_tail: bool = True,
    deterministic: bool = False,
) -> Any:
    """Q-tiled equivalent of HF ``Qwen4MoeTextQSAIndexer`` scoring + ``select_compression_indices``.

    Precomputes sequence boundary arrays once across the full sequence (preserving exact
    ``cummax(dim=1)`` semantics for packed multi-sequence batches), then scores and selects
    in tiles of ``q_tile_size`` queries under ``torch.no_grad()`` to avoid materializing the
    ``[B, L, index_n_heads, num_groups]`` FP32 tensor.
    """
    import torch
    import torch.nn.functional as F

    if not isinstance(q_tile_size, int) or isinstance(q_tile_size, bool) or q_tile_size < 1:
        raise ValueError(f"q_tile_size must be a positive integer, got {q_tile_size!r}")

    batch_size = int(q.shape[0])
    seq_length = int(q.shape[1])
    num_groups = int(k.shape[-2])
    out_width = int(budget) + (max(int(group_size) - 1, 0) if include_tail else 0)

    with torch.no_grad():
        attention_mask_2d = torch.atleast_2d(attention_mask)
        if seq_length == 0:
            out_dtype = torch.promote_types(torch.int32, attention_mask_2d.dtype)
            return torch.empty((batch_size, 0, out_width), dtype=out_dtype, device=q.device)

        counts = attention_mask_2d[:, -(seq_length + 1) :, None]
        increments = counts.diff(dim=1)
        query_counts = counts[:, 1:].masked_fill(increments == 0, 0)

        # A jump in cumulative valid-token counts marks a new packed sequence.
        sequence_starts = torch.where(increments > 1, query_counts - 1, 0).cummax(dim=1)[0]
        first_group = sequence_starts // group_size
        complete_groups = query_counts // group_size

        candidates = torch.arange(num_groups, device=q.device)
        offsets = torch.arange(group_size, device=q.device)
        group_budget = int(budget) // int(group_size)
        sqrt_head_dim = math.sqrt(index_head_dim)
        k_t_float = k.transpose(-1, -2).float().unsqueeze(1)

        search_mask = (
            attention_mask_2d.expand(batch_size, -1)
            if (int(attention_mask_2d.shape[0]) == 1 and batch_size > 1)
            else attention_mask_2d
        )
        prefix_offset = attention_mask_2d[0, 0]

        tile_indices: list[Any] = []
        for q_start in range(0, seq_length, q_tile_size):
            q_end = min(q_start + q_tile_size, seq_length)
            scores_t = torch.matmul(q[:, q_start:q_end].float(), k_t_float)
            scores_t = scores_t.relu().sum(dim=-2) / sqrt_head_dim

            fg_t = first_group[:, q_start:q_end]
            cg_t = complete_groups[:, q_start:q_end]
            qc_t = query_counts[:, q_start:q_end]

            invalid_t = (candidates < fg_t) | (candidates >= cg_t)
            scores_t = scores_t.masked_fill(invalid_t, float("-inf"))

            groups_t = _select_topk_indices(scores_t, group_budget, deterministic=deterministic)
            indices_t = (groups_t[..., None] * group_size + offsets).flatten(-2).clamp_min(-1)
            if int(indices_t.shape[-1]) < budget:
                indices_t = F.pad(indices_t, (0, int(budget) - int(indices_t.shape[-1])), value=-1)

            if include_tail:
                tail_t = cg_t * group_size + offsets[:-1]
                if int(tail_t.shape[0]) != batch_size:
                    tail_t = tail_t.expand(batch_size, -1, -1)
                indices_t = torch.cat((indices_t, tail_t.masked_fill(tail_t >= qc_t, -1)), dim=-1)

            kv_t = (
                torch.searchsorted(
                    search_mask, indices_t.flatten(1), right=True, out_int32=True
                ).reshape_as(indices_t)
                - 1
                + prefix_offset
            )
            tile_indices.append(kv_t)

        return torch.cat(tile_indices, dim=1) if len(tile_indices) > 1 else tile_indices[0]


def _qwen4_tiled_indexer_core(
    indexer_mod: Any,
    hidden_states: Any,
    position_embeddings: tuple[Any, Any],
    attention_mask: Any,
    *,
    cache: Any | None = None,
    indexer_q_tile_size: int = QWEN4_DEFAULT_INDEXER_Q_TILE_SIZE,
) -> Any:
    """Memory-efficient Q-tiled ``Qwen4MoeTextQSAIndexer.forward``."""
    import torch

    batch_size, seq_length, _ = hidden_states.shape
    hidden_shape = (batch_size, seq_length, -1, indexer_mod.index_head_dim)
    group_size = int(indexer_mod.compress_ratio)
    tail = cache.get_compression_tail(indexer_mod.layer_idx) if cache is not None else None

    cos, sin = position_embeddings
    qk = indexer_mod.index_qk_proj(hidden_states)
    q, k = torch.split(
        qk,
        [
            indexer_mod.index_n_heads * indexer_mod.index_head_dim,
            indexer_mod.index_kv_heads * indexer_mod.index_head_dim,
        ],
        dim=-1,
    )

    q = indexer_mod.q_layernorm(q.reshape(*hidden_shape))
    q = _apply_rotary_pos_emb(q, cos=cos, sin=sin, unsqueeze_dim=2)
    k = k.reshape(*hidden_shape).squeeze(2)

    rope_dim = int(cos.shape[-1])
    states = torch.cat(
        (k, cos.expand(batch_size, -1, -1), sin.expand(batch_size, -1, -1)),
        dim=-1,
    )

    groups, tail = _prepare_compression_groups(
        states,
        attention_mask,
        group_size=group_size,
        tail=tail,
    )

    keys, cos_groups, sin_groups = groups.split(
        [indexer_mod.index_head_dim, rope_dim, rope_dim],
        dim=-1,
    )

    k = indexer_mod.k_layernorm(keys.float().mean(dim=2).to(k.dtype))
    k = _apply_rotary_pos_emb(
        k.unsqueeze(2),
        cos=cos_groups[:, :, 0],
        sin=sin_groups[:, :, 0],
        unsqueeze_dim=2,
    ).squeeze(2)

    if cache is not None:
        k = cache.update_compressed_states(
            k,
            indexer_mod.layer_idx,
            attention_mask,
            seq_length,
            group_size=group_size,
            tail=tail,
            groups=groups,
        )

    return select_compression_indices_tiled(
        q,
        k,
        attention_mask,
        budget=int(indexer_mod.token_budget),
        group_size=group_size,
        index_head_dim=int(indexer_mod.index_head_dim),
        q_tile_size=indexer_q_tile_size,
    )


def _make_qwen4_indexer_forward(indexer_q_tile_size: int) -> Callable[..., Any]:
    """Patched forward matching ``Qwen4MoeTextQSAIndexer.forward`` signature."""

    def _indexer_tiled_forward(
        self: Any,
        hidden_states: Any,
        position_embeddings: tuple[Any, Any],
        attention_mask: Any,
        cache: Any | None = None,
        **kwargs: Any,
    ) -> Any:
        if cache is None and "past_key_values" in kwargs:
            cache = kwargs.pop("past_key_values")
        tile_sz = int(getattr(self, "_qwen4_indexer_q_tile_size", indexer_q_tile_size))
        return _qwen4_tiled_indexer_core(
            self,
            hidden_states,
            position_embeddings,
            attention_mask,
            cache=cache,
            indexer_q_tile_size=tile_sz,
        )

    _indexer_tiled_forward._is_qwen4_tiled_forward = True  # type: ignore[attr-defined]
    return _indexer_tiled_forward


# ---------------------------------------------------------------------------
# 2. Q-Tiled Qwen4MoeTextAttention
# ---------------------------------------------------------------------------


def _qwen4_tiled_attention_core(
    attn_mod: Any,
    hidden_states: Any,
    position_embeddings: tuple[Any, Any],
    attention_mask: Any | None,
    *,
    cache: Any | None = None,
    q_tile_size: int = QWEN4_DEFAULT_Q_TILE_SIZE,
    kwargs: dict[str, Any],
) -> tuple[Any, Any | None]:
    """Q-tiled memory-efficient ``Qwen4MoeTextAttention.forward`` for eager QSA attention.

    Never materializes the full ``[B, 1, L, L]`` additive mask or ``[B, H, L, L]`` FP32
    softmax matrix. Expands GQA K/V inside each ``use_reentrant=False`` checkpointed query
    tile so peak memory stays ``O(B * H * q_tile_size * kv_len)``.
    """
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    if not isinstance(q_tile_size, int) or isinstance(q_tile_size, bool) or q_tile_size < 1:
        raise ValueError(f"q_tile_size must be a positive integer, got {q_tile_size!r}")

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, attn_mod.head_dim)

    query_states, gate = torch.chunk(
        attn_mod.q_proj(hidden_states).view(*input_shape, -1, attn_mod.head_dim * 2),
        2,
        dim=-1,
    )
    gate = gate.reshape(*input_shape, -1)

    query_states = attn_mod.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
    key_states = attn_mod.k_norm(attn_mod.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = attn_mod.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = _apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if cache is not None:
        key_states, value_states = cache.update(
            key_states, value_states, attn_mod.layer_idx, kwargs=kwargs
        )

    topk_indices = attn_mod.indexer(
        hidden_states=hidden_states,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        cache=cache,
        **kwargs,
    )

    q_len = int(query_states.shape[2])
    kv_len = int(key_states.shape[2])
    if q_len == 0:
        empty_attn = query_states.new_zeros(
            (*input_shape, int(query_states.shape[1]) * int(query_states.shape[-1]))
        )
        return attn_mod.o_proj(empty_attn * torch.sigmoid(gate)), None

    num_kv_groups = int(attn_mod.num_key_value_groups)
    scaling = float(attn_mod.scaling)
    dropout_p = 0.0 if not attn_mod.training else float(getattr(attn_mod, "attention_dropout", 0.0))
    is_training = bool(attn_mod.training)

    def _tile_fn(q_t: Any, k_s: Any, v_s: Any, idx_t: Any) -> Any:
        mask_t = _build_selection_mask(idx_t, kv_len).unsqueeze(1)  # [B, 1, B_q, kv_len]
        min_dtype = torch.finfo(q_t.dtype).min
        mask_add = torch.where(
            mask_t,
            torch.zeros((), device=q_t.device, dtype=q_t.dtype),
            min_dtype,
        )
        k_rep = _repeat_kv(k_s, num_kv_groups)
        v_rep = _repeat_kv(v_s, num_kv_groups)
        attn_weights = torch.matmul(q_t, k_rep.transpose(2, 3)) * scaling + mask_add
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q_t.dtype)
        if dropout_p > 0.0 and is_training:
            attn_weights = F.dropout(attn_weights, p=dropout_p, training=True)
        return torch.matmul(attn_weights, v_rep).transpose(1, 2)  # [B, B_q, H, D]

    use_ckpt = torch.is_grad_enabled() and any(
        getattr(t, "requires_grad", False) for t in (query_states, key_states, value_states)
    )

    tile_outputs: list[Any] = []
    for q_start in range(0, q_len, q_tile_size):
        q_end = min(q_start + q_tile_size, q_len)
        q_t = query_states[:, :, q_start:q_end, :]
        idx_t = topk_indices[:, q_start:q_end, :]
        if use_ckpt:
            tile_out = checkpoint(
                _tile_fn,
                q_t,
                key_states,
                value_states,
                idx_t,
                use_reentrant=False,
            )
        else:
            tile_out = _tile_fn(q_t, key_states, value_states, idx_t)
        tile_outputs.append(tile_out)

    attn_output = torch.cat(tile_outputs, dim=1) if len(tile_outputs) > 1 else tile_outputs[0]
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = attn_output * torch.sigmoid(gate)
    attn_output = attn_mod.o_proj(attn_output)
    return attn_output, None


def _make_qwen4_attention_forward(q_tile_size: int) -> Callable[..., tuple[Any, Any | None]]:
    """Patched forward matching ``Qwen4MoeTextAttention.forward`` signature."""

    def _attention_tiled_forward(
        self: Any,
        hidden_states: Any,
        position_embeddings: tuple[Any, Any],
        attention_mask: Any | None = None,
        cache: Any | None = None,
        **kwargs: Any,
    ) -> tuple[Any, Any | None]:
        if cache is None and "past_key_values" in kwargs:
            cache = kwargs.pop("past_key_values")
        attn_impl = getattr(getattr(self, "config", None), "_attn_implementation", "eager")
        if kwargs.get("output_attentions") or attn_impl != "eager":
            orig = getattr(self, "_orig_qwen4_forward", None) or getattr(
                type(self), "_orig_qwen4_forward", None
            )
            if orig is not None:
                return orig(
                    self,
                    hidden_states,
                    position_embeddings,
                    attention_mask=attention_mask,
                    cache=cache,
                    **kwargs,
                )
        tile_sz = int(getattr(self, "_qwen4_q_tile_size", q_tile_size))
        return _qwen4_tiled_attention_core(
            self,
            hidden_states,
            position_embeddings,
            attention_mask,
            cache=cache,
            q_tile_size=tile_sz,
            kwargs=kwargs,
        )

    _attention_tiled_forward._is_qwen4_tiled_forward = True  # type: ignore[attr-defined]
    return _attention_tiled_forward


# ---------------------------------------------------------------------------
# 3. Public installer (class-level + instance-level, text QSA only)
# ---------------------------------------------------------------------------


def install_qwen4_mem_efficient_attention(
    model: Any | None = None,
    *,
    q_tile_size: int | None = None,
    indexer_q_tile_size: int | None = None,
) -> bool:
    """Install Q-tiled QSA Attention & Indexer directly on Qwen4 text QSA classes/modules.

    Patches ONLY ``Qwen4MoeTextAttention.forward`` and ``Qwen4MoeTextQSAIndexer.forward``
    (never global ``eager_attention_forward`` or ``Qwen4MoeVisionAttention``). Returns
    ``True`` if at least one class or module instance was patched.
    """
    eff_q_tile = _resolve_positive_tile_size(
        q_tile_size,
        env_var=QWEN4_Q_TILE_SIZE_ENV,
        default=QWEN4_DEFAULT_Q_TILE_SIZE,
        label="q_tile_size",
    )
    eff_idx_tile = _resolve_positive_tile_size(
        indexer_q_tile_size,
        env_var=QWEN4_INDEXER_Q_TILE_SIZE_ENV,
        default=QWEN4_DEFAULT_INDEXER_Q_TILE_SIZE,
        label="indexer_q_tile_size",
    )

    attn_fwd = _make_qwen4_attention_forward(eff_q_tile)
    indexer_fwd = _make_qwen4_indexer_forward(eff_idx_tile)
    patched = False

    # 1. Patch HF transformers Qwen4 text QSA classes if importable.
    try:
        mod = importlib.import_module("transformers.models.qwen4_moe.modeling_qwen4_moe")
    except ImportError:
        mod = None

    if mod is not None:
        for cls_name, fn, attr_name, tile_val in (
            ("Qwen4MoeTextAttention", attn_fwd, "_qwen4_q_tile_size", eff_q_tile),
            ("Qwen4MoeTextQSAIndexer", indexer_fwd, "_qwen4_indexer_q_tile_size", eff_idx_tile),
        ):
            cls = getattr(mod, cls_name, None)
            if isinstance(cls, type):
                cur = getattr(cls, "forward", None)
                if not getattr(cur, "_is_qwen4_tiled_forward", False):
                    if cur is not None and not hasattr(cls, "_orig_qwen4_forward"):
                        cls._orig_qwen4_forward = cur
                setattr(cls, attr_name, tile_val)
                cls.forward = fn
                patched = True

    # 2. Patch matching module instances on `model` (supports trust_remote_code & synthetic tests).
    if model is not None and hasattr(model, "modules"):
        for sub in model.modules():
            cname = type(sub).__name__
            if cname == "Qwen4MoeTextAttention":
                cls_fwd = type(sub).forward
                if not hasattr(sub, "_orig_qwen4_forward"):
                    if getattr(cls_fwd, "_is_qwen4_tiled_forward", False):
                        cls_orig = getattr(type(sub), "_orig_qwen4_forward", None)
                        if cls_orig is not None:
                            sub._orig_qwen4_forward = cls_orig
                    else:
                        sub._orig_qwen4_forward = cls_fwd
                sub._qwen4_q_tile_size = eff_q_tile
                sub.forward = types.MethodType(attn_fwd, sub)
                patched = True
            elif cname == "Qwen4MoeTextQSAIndexer":
                cls_fwd = type(sub).forward
                if not hasattr(sub, "_orig_qwen4_forward"):
                    if getattr(cls_fwd, "_is_qwen4_tiled_forward", False):
                        cls_orig = getattr(type(sub), "_orig_qwen4_forward", None)
                        if cls_orig is not None:
                            sub._orig_qwen4_forward = cls_orig
                    else:
                        sub._orig_qwen4_forward = cls_fwd
                sub._qwen4_indexer_q_tile_size = eff_idx_tile
                sub.forward = types.MethodType(indexer_fwd, sub)
                patched = True

    return patched


__all__ = [
    "QWEN4_DEFAULT_INDEXER_Q_TILE_SIZE",
    "QWEN4_DEFAULT_Q_TILE_SIZE",
    "QWEN4_INDEXER_Q_TILE_SIZE_ENV",
    "QWEN4_Q_TILE_SIZE_ENV",
    "install_qwen4_mem_efficient_attention",
    "select_compression_indices_tiled",
]
