"""Memory-efficient Q-Tiled QSA attention patch for ``qwen4_moe`` (``Qwen4MoeTextAttention``).

Replaces full ``[B, H, L_q, L_k]`` attention-score materialization with query-tiled
blocks of size ``q_tile_size`` (default ``512``) wrapped in per-tile
``torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`` during training,
computing ``qk * scaling`` and ``softmax`` in ``torch.float32`` with an explicit
pre-softmax all-masked-row NaN guard.

Importing this module uses ONLY the Python standard library; ``torch`` and
``transformers`` are never imported at module import time.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import math
import sys
import types
from collections.abc import Sequence
from typing import Any

QWEN4_DEFAULT_Q_TILE_SIZE = 512
QWEN_GDR_DEFAULT_BLOCK_CHUNKS = 32


def _rotate_half(x: Any) -> Any:
    import torch

    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rotary_pos_emb(
    q: Any, k: Any, cos: Any, sin: Any, unsqueeze_dim: int = 1
) -> tuple[Any, Any]:
    import torch

    cos_u = cos.unsqueeze(unsqueeze_dim)
    sin_u = sin.unsqueeze(unsqueeze_dim)
    rotary_dim = cos_u.shape[-1]
    q_rope, q_nope = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rope, k_nope = k[..., :rotary_dim], k[..., rotary_dim:]
    q_rot = (q_rope * cos_u) + (_rotate_half(q_rope) * sin_u)
    k_rot = (k_rope * cos_u) + (_rotate_half(k_rope) * sin_u)
    return torch.cat((q_rot, q_nope), dim=-1), torch.cat((k_rot, k_nope), dim=-1)


def _apply_rotary_pos_emb_single(
    x: Any, cos: Any, sin: Any, unsqueeze_dim: int | None = None
) -> Any:
    import torch

    cos_u = cos.unsqueeze(unsqueeze_dim) if unsqueeze_dim is not None else cos
    sin_u = sin.unsqueeze(unsqueeze_dim) if unsqueeze_dim is not None else sin
    rotary_dim = cos_u.shape[-1]
    x_rope, x_nope = x[..., :rotary_dim], x[..., rotary_dim:]
    x_rot = (x_rope * cos_u) + (_rotate_half(x_rope) * sin_u)
    return torch.cat((x_rot, x_nope), dim=-1)


def _repeat_kv(hidden_states: Any, n_rep: int) -> Any:
    if n_rep == 1:
        return hidden_states
    bsz, num_kv_heads, slen, head_dim = hidden_states.shape
    return (
        hidden_states[:, :, None, :, :]
        .expand(bsz, num_kv_heads, n_rep, slen, head_dim)
        .reshape(bsz, num_kv_heads * n_rep, slen, head_dim)
    )


def _call_indexer(
    indexer: Any,
    hidden_states: Any,
    position_embeddings: tuple[Any, Any],
    attention_mask: Any | None,
    past_key_values: Any | None,
) -> Any:
    fn = getattr(indexer, "forward", indexer)
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return indexer(hidden_states, position_embeddings, attention_mask, past_key_values)

    params = list(sig.parameters.values())
    if any(
        p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD) for p in params
    ):
        return indexer(hidden_states, position_embeddings, attention_mask, past_key_values)

    mapping = {
        "hidden_states": hidden_states,
        "position_embeddings": position_embeddings,
        "attention_mask": attention_mask,
        "past_key_values": past_key_values,
        "cache": past_key_values,
    }
    if all(p.name in mapping for p in params):
        kwargs = {p.name: mapping[p.name] for p in params}
        return indexer(**kwargs)
    pos_args = [hidden_states, position_embeddings, attention_mask, past_key_values]
    return indexer(*pos_args[: len(params)])


def _build_tile_masks(
    indexer_out: Any | None,
    attention_mask: Any | None,
    *,
    q0: int,
    q1: int,
    q_len: int,
    kv_len: int,
    bsz: int,
    device: Any,
) -> tuple[Any | None, Any | None]:
    import torch

    tile_bool: Any | None = None
    tile_add: Any | None = None

    if indexer_out is not None:
        if isinstance(indexer_out, (tuple, list)):
            indexer_out = indexer_out[0]
        if indexer_out is not None:
            if indexer_out.dtype == torch.bool:
                if indexer_out.ndim == 4:
                    q_sl = slice(q0, q1) if indexer_out.shape[2] > 1 else slice(None)
                    k_sl = slice(0, kv_len) if indexer_out.shape[3] > 1 else slice(None)
                    tile_bool = indexer_out[:, :, q_sl, k_sl]
                elif indexer_out.ndim == 3:
                    tile_bool = indexer_out[:, q0:q1, :kv_len].unsqueeze(1)
            else:
                # Integer topk_indices ([B, L_q, K] or [B, H, L_q, K]) with -1 invalid entries.
                idx_tile = (
                    indexer_out[:, q0:q1, :]
                    if indexer_out.ndim == 3
                    else indexer_out[:, :, q0:q1, :]
                )
                valid = (idx_tile >= 0) & (idx_tile < kv_len)
                scatter_idx = torch.where(valid, idx_tile.long(), kv_len)
                sel = torch.zeros(
                    (*idx_tile.shape[:-1], kv_len + 1), dtype=torch.bool, device=device
                )
                sel.scatter_(-1, scatter_idx, True)
                sel = sel[..., :kv_len]
                tile_bool = sel.unsqueeze(1) if idx_tile.ndim == 3 else sel

    if attention_mask is None or attention_mask.ndim == 2:
        q_abs_pos = (kv_len - q_len) + torch.arange(q0, q1, device=device, dtype=torch.long)
        k_pos = torch.arange(kv_len, device=device, dtype=torch.long)
        causal = (k_pos.unsqueeze(0) <= q_abs_pos.unsqueeze(1))[None, None, :, :]
        if attention_mask is not None:
            pad = attention_mask[:, None, None, :kv_len]
            pad_bool = pad if pad.dtype == torch.bool else (pad != 0)
            ext_bool = causal & pad_bool
        else:
            ext_bool = causal
        tile_bool = ext_bool if tile_bool is None else (tile_bool & ext_bool)
    else:
        mask_4d = attention_mask.unsqueeze(1) if attention_mask.ndim == 3 else attention_mask
        m_q = int(mask_4d.shape[2])
        m_k = int(mask_4d.shape[3])
        if m_q == 1:
            q_sl = slice(None)
        elif m_q == q_len:
            q_sl = slice(q0, q1)
        else:
            q_abs0 = kv_len - q_len + q0
            q_sl = slice(q_abs0, q_abs0 + (q1 - q0))
        k_sl = slice(0, kv_len) if m_k > 1 else slice(None)
        ext_slice = mask_4d[:, :, q_sl, k_sl]
        if ext_slice.dtype == torch.bool:
            tile_bool = ext_slice if tile_bool is None else (tile_bool & ext_slice)
        else:
            tile_add = ext_slice

    return tile_bool, tile_add


def _make_qwen4_tiled_qsa_forward(q_tile_size: int) -> Any:
    def _qwen4_tiled_qsa_forward(
        self: Any,
        hidden_states: Any,
        position_embeddings: tuple[Any, Any],
        attention_mask: Any | None = None,
        past_key_values: Any | None = None,
        **kwargs: Any,
    ) -> tuple[Any, Any | None]:
        import torch
        import torch.nn.functional as F
        from torch.utils.checkpoint import checkpoint

        if past_key_values is None and "cache" in kwargs:
            past_key_values = kwargs.pop("cache")

        if kwargs.get("output_attentions"):
            orig = getattr(self, "_orig_qwen4_qsa_forward", None) or getattr(
                type(self), "_orig_qwen4_qsa_forward", None
            )
            if orig is not None:
                return orig(
                    self,
                    hidden_states,
                    position_embeddings,
                    attention_mask,
                    past_key_values,
                    **kwargs,
                )

        indexer = getattr(self, "indexer", None)
        indexer_out = (
            _call_indexer(
                indexer, hidden_states, position_embeddings, attention_mask, past_key_values
            )
            if indexer is not None
            else None
        )

        input_shape = hidden_states.shape[:-1]
        bsz, q_len = int(input_shape[0]), int(input_shape[1])
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states, gate = torch.chunk(
            self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
        )
        gate = gate.reshape(*input_shape, -1)

        q_norm = getattr(self, "q_norm", None)
        k_norm = getattr(self, "k_norm", None)
        q_view = query_states.view(hidden_shape)
        k_view = self.k_proj(hidden_states).view(hidden_shape)
        query_states = (q_norm(q_view) if q_norm is not None else q_view).transpose(1, 2)
        key_states = (k_norm(k_view) if k_norm is not None else k_view).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        cos = cos[:, -q_len:, :]
        sin = sin[:, -q_len:, :]
        query_states, key_states = _apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": kwargs.get("cache_position")}
            key_states, value_states = past_key_values.update(
                key_states, value_states, self.layer_idx, cache_kwargs
            )

        kv_len = int(key_states.shape[2])
        num_kv_groups = int(getattr(self, "num_key_value_groups", 1))
        scaling = float(self.scaling)
        dropout_p = 0.0 if not self.training else float(getattr(self, "attention_dropout", 0.0))
        is_training = bool(self.training)
        eff_tile = int(getattr(self, "_qwen4_q_tile_size", q_tile_size))
        use_ckpt = is_training and torch.is_grad_enabled()

        def _tile_forward(
            q_tile: Any,
            k_full: Any,
            v_full: Any,
            gate_tile: Any,
            tile_bool: Any | None,
            tile_add: Any | None,
        ) -> Any:
            k_rep = _repeat_kv(k_full, num_kv_groups)
            v_rep = _repeat_kv(v_full, num_kv_groups)
            if q_tile.dtype != k_rep.dtype:
                attn_logits = torch.matmul(q_tile.float(), k_rep.float().transpose(2, 3)) * scaling
            else:
                attn_logits = torch.matmul(q_tile, k_rep.transpose(2, 3)).float() * scaling
            if tile_add is not None:
                attn_logits = attn_logits + tile_add.to(torch.float32)
            if tile_bool is not None:
                attn_logits = attn_logits.masked_fill(~tile_bool, float("-inf"))

            row_valid = tile_bool
            if tile_add is not None:
                add_valid = tile_add > (torch.finfo(tile_add.dtype).min * 0.5)
                row_valid = add_valid if row_valid is None else (row_valid & add_valid)
            if row_valid is not None:
                has_valid = row_valid.any(dim=-1, keepdim=True)
                safe_logits = torch.where(has_valid, attn_logits, 0.0)
                attn_weights = F.softmax(safe_logits, dim=-1, dtype=torch.float32)
                attn_weights = attn_weights * has_valid.to(torch.float32)
            else:
                attn_weights = F.softmax(attn_logits, dim=-1, dtype=torch.float32)

            if dropout_p > 0.0 and is_training:
                attn_weights = F.dropout(attn_weights, p=dropout_p, training=True)
            attn_weights = attn_weights.to(v_rep.dtype)
            out_tile = torch.matmul(attn_weights, v_rep).transpose(1, 2).contiguous()
            out_tile = out_tile.reshape(bsz, int(q_tile.shape[2]), -1)
            return out_tile * torch.sigmoid(gate_tile)

        tile_outputs: list[Any] = []
        for q0 in range(0, q_len, eff_tile):
            q1 = min(q0 + eff_tile, q_len)
            q_tile = query_states[:, :, q0:q1, :]
            gate_tile = gate[:, q0:q1, :]
            tile_bool, tile_add = _build_tile_masks(
                indexer_out,
                attention_mask,
                q0=q0,
                q1=q1,
                q_len=q_len,
                kv_len=kv_len,
                bsz=bsz,
                device=hidden_states.device,
            )
            can_ckpt = use_ckpt and any(
                getattr(t, "requires_grad", False)
                for t in (q_tile, key_states, value_states, gate_tile)
            )
            if can_ckpt:
                tile_out = checkpoint(
                    _tile_forward,
                    q_tile,
                    key_states,
                    value_states,
                    gate_tile,
                    tile_bool,
                    tile_add,
                    use_reentrant=False,
                )
            else:
                tile_out = _tile_forward(
                    q_tile, key_states, value_states, gate_tile, tile_bool, tile_add
                )
            tile_outputs.append(tile_out)

        attn_output = torch.cat(tile_outputs, dim=1) if len(tile_outputs) > 1 else tile_outputs[0]
        attn_output = self.o_proj(attn_output)
        return attn_output, None

    _qwen4_tiled_qsa_forward._is_qwen4_tiled_qsa_forward = True  # type: ignore[attr-defined]
    return _qwen4_tiled_qsa_forward


def _precompute_indexer_mask_stats(
    attention_mask: Any | None,
    *,
    bsz: int,
    q_len: int,
    kv_len: int,
    group_size: int,
    num_groups: int,
    q_tile_size: int,
    device: Any,
) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
    import torch
    import torch.nn.functional as F

    q_abs = (kv_len - q_len) + torch.arange(q_len, device=device, dtype=torch.long)

    if attention_mask is None:
        increments = torch.ones((bsz, kv_len), dtype=torch.long, device=device)
        counts = F.pad(increments.cumsum(dim=-1), (1, 0))
        query_counts = (q_abs + 1).unsqueeze(0).expand(bsz, -1)
        seq_start_phys = torch.zeros((bsz, q_len), dtype=torch.long, device=device)
    elif attention_mask.ndim == 2:
        m_k = min(int(attention_mask.shape[1]), kv_len)
        pad_raw = attention_mask[:, :m_k]
        pad_bool = pad_raw if pad_raw.dtype == torch.bool else (pad_raw != 0)
        if m_k < kv_len:
            pad_full = torch.ones((bsz, kv_len), dtype=torch.long, device=device)
            pad_full[:, :m_k] = pad_bool.to(torch.long)
            increments = pad_full
        else:
            increments = pad_bool.to(torch.long)
        counts = F.pad(increments.cumsum(dim=-1), (1, 0))
        q_is_valid = increments[:, q_abs]
        query_counts = counts[:, q_abs + 1] * q_is_valid
        seq_start_valid = counts[:, q_abs + 1] - query_counts
        seq_start_phys = torch.searchsorted(counts, seq_start_valid, side="right") - 1
        seq_start_phys = torch.where(
            query_counts > 0, seq_start_phys.clamp(min=0), q_abs.unsqueeze(0) + 1
        )
    else:
        mask_4d = attention_mask.unsqueeze(1) if attention_mask.ndim == 3 else attention_mask
        m_q = int(mask_4d.shape[2])
        m_k = min(int(mask_4d.shape[3]), kv_len)
        qc_chunks: list[Any] = []
        fs_chunks: list[Any] = []
        any_vis_k = torch.zeros((bsz, kv_len), dtype=torch.bool, device=device)
        need_any_vis = m_q != kv_len
        for q0 in range(0, q_len, q_tile_size):
            q1 = min(q0 + q_tile_size, q_len)
            if m_q == 1:
                m_sl = mask_4d[:, 0, :, :m_k].expand(-1, q1 - q0, -1)
            elif m_q == q_len:
                m_sl = mask_4d[:, 0, q0:q1, :m_k]
            else:
                q_abs0 = kv_len - q_len + q0
                m_sl = mask_4d[:, 0, q_abs0 : q_abs0 + (q1 - q0), :m_k]
            vis = m_sl if m_sl.dtype == torch.bool else (m_sl > (torch.finfo(m_sl.dtype).min * 0.5))
            qc_chunks.append(vis.sum(dim=-1))
            fs_chunks.append(vis.to(torch.int8).argmax(dim=-1))
            if need_any_vis:
                any_vis_k[:, :m_k] |= vis.any(dim=1)
        query_counts = torch.cat(qc_chunks, dim=1)
        first_vis_phys = torch.cat(fs_chunks, dim=1)

        if not need_any_vis:
            diag = mask_4d[:, 0, :kv_len, :m_k].diagonal(dim1=-2, dim2=-1)
            diag_bool = (
                diag if diag.dtype == torch.bool else (diag > (torch.finfo(diag.dtype).min * 0.5))
            )
            increments = diag_bool.to(torch.long)
        else:
            increments = any_vis_k.to(torch.long)
        counts = F.pad(increments.cumsum(dim=-1), (1, 0))
        seq_start_phys = torch.where(query_counts > 0, first_vis_phys, q_abs.unsqueeze(0) + 1)

    first_group = (seq_start_phys + group_size - 1) // group_size
    complete_groups = torch.clamp((q_abs.unsqueeze(0) + 1) // group_size, max=num_groups)
    if num_groups > 0:
        end_pos = num_groups * group_size
        g_counts = counts[:, group_size : end_pos + 1 : group_size] - counts[:, :end_pos:group_size]
        group_valid = g_counts == group_size
    else:
        group_valid = torch.empty((bsz, 0), dtype=torch.bool, device=device)
    return (
        increments,
        counts,
        query_counts,
        seq_start_phys,
        first_group,
        complete_groups,
        group_valid,
    )


def _select_compression_indices_tile(
    scores_tile: Any,
    *,
    q0: int,
    q1: int,
    kv_len: int,
    q_len: int,
    group_size: int,
    token_budget: int,
    increments: Any,
    query_counts: Any,
    seq_start_phys: Any,
    first_group: Any,
    complete_groups: Any,
    group_valid: Any,
) -> Any:
    import torch

    bsz, tile_q, num_groups = scores_tile.shape
    device = scores_tile.device
    q_abs_tile = (
        (kv_len - q_len) + torch.arange(q0, q1, device=device, dtype=torch.long)
    ).unsqueeze(0)
    first_g = first_group[:, q0:q1]
    comp_g = complete_groups[:, q0:q1]
    seq_s = seq_start_phys[:, q0:q1]
    qc_tile = query_counts[:, q0:q1]

    parts: list[Any] = []
    block_topk = token_budget // group_size
    k_sel = min(block_topk, num_groups)
    if k_sel > 0:
        group_ids = torch.arange(num_groups, device=device, dtype=torch.long)[None, None, :]
        candidates = (
            (group_ids >= first_g.unsqueeze(-1))
            & (group_ids < comp_g.unsqueeze(-1))
            & group_valid.unsqueeze(1)
        )
        masked_scores = scores_tile.masked_fill(~candidates, float("-inf"))
        topk_vals, topk_grp = torch.topk(masked_scores, k=k_sel, dim=-1)
        grp_ok = torch.isfinite(topk_vals)
        offsets = torch.arange(group_size, device=device, dtype=torch.int32)
        grp_toks = topk_grp.to(torch.int32).unsqueeze(-1) * group_size + offsets
        grp_toks = torch.where(grp_ok.unsqueeze(-1), grp_toks, -1).reshape(
            bsz, tile_q, k_sel * group_size
        )
        parts.append(grp_toks)

    if group_size > 1:
        h_off = torch.arange(group_size - 1, device=device, dtype=torch.int32)
        head_end = torch.minimum(first_g * group_size, q_abs_tile + 1).to(torch.int32)
        head_idx = seq_s.to(torch.int32).unsqueeze(-1) + h_off
        head_valid = (qc_tile > 0).unsqueeze(-1) & (head_idx < head_end.unsqueeze(-1))
        parts.append(torch.where(head_valid, head_idx, -1))

        tail_start = torch.maximum(comp_g * group_size, seq_s).to(torch.int32)
        tail_idx = tail_start.unsqueeze(-1) + h_off
        tail_valid = (
            (qc_tile > 0).unsqueeze(-1)
            & (tail_idx <= q_abs_tile.to(torch.int32).unsqueeze(-1))
            & (tail_idx >= head_end.unsqueeze(-1))
        )
        parts.append(torch.where(tail_valid, tail_idx, -1))

    if not parts:
        return torch.empty((bsz, tile_q, 0), dtype=torch.int32, device=device)
    out_tile = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]
    safe_idx = out_tile.clamp(min=0, max=max(0, kv_len - 1)).long()
    is_valid_tok = (out_tile >= 0) & (
        increments.unsqueeze(1).expand(-1, tile_q, -1).gather(-1, safe_idx) > 0
    )
    return torch.where(is_valid_tok, out_tile, -1)


def _make_qwen4_tiled_indexer_forward(q_tile_size: int) -> Any:
    def _qwen4_tiled_indexer_forward(
        self: Any,
        hidden_states: Any,
        position_embeddings: tuple[Any, Any],
        attention_mask: Any | None = None,
        cache: Any | None = None,
        **kwargs: Any,
    ) -> Any:
        import torch

        if cache is None and "past_key_values" in kwargs:
            cache = kwargs.pop("past_key_values")

        eff_tile = int(getattr(self, "_qwen4_indexer_q_tile_size", q_tile_size))
        bsz, q_len, _ = hidden_states.shape

        # Preserve exact cache partial-group buffering on short/decode steps (<= eff_tile).
        if cache is not None and q_len <= eff_tile:
            orig = getattr(self, "_orig_qwen4_indexer_forward", None) or getattr(
                type(self), "_orig_qwen4_indexer_forward", None
            )
            if orig is not None:
                return orig(
                    self, hidden_states, position_embeddings, attention_mask, cache, **kwargs
                )

        group_size = int(getattr(self, "compress_ratio", getattr(self, "group_size", 4)))
        n_heads = int(self.index_n_heads)
        n_kv_heads = int(getattr(self, "index_kv_heads", 1))
        head_dim = int(self.index_head_dim)
        token_budget = int(self.token_budget)

        with torch.no_grad():
            full_cos, full_sin = position_embeddings
            current_cos = full_cos[:, -q_len:, :]
            current_sin = full_sin[:, -q_len:, :]

            qk = self.index_qk_proj(hidden_states)
            q, raw_k = torch.split(qk, [n_heads * head_dim, n_kv_heads * head_dim], dim=-1)
            q = q.reshape(bsz, q_len, n_heads, head_dim)
            q_norm = getattr(self, "q_layernorm", None) or getattr(self, "q_norm", None)
            if q_norm is not None:
                q = q_norm(q)
            q = _apply_rotary_pos_emb_single(q, current_cos, current_sin, unsqueeze_dim=2)

            raw_k = raw_k.reshape(bsz, q_len, n_kv_heads, head_dim)
            if n_kv_heads == 1:
                raw_k = raw_k.squeeze(2)
            num_local_groups = q_len // group_size
            if num_local_groups > 0:
                k_blocks = raw_k[:, : num_local_groups * group_size].view(
                    bsz, num_local_groups, group_size, head_dim
                )
                k_pooled = k_blocks.float().mean(dim=2).to(raw_k.dtype)
                k_norm = getattr(self, "k_layernorm", None) or getattr(self, "k_norm", None)
                if k_norm is not None:
                    k_pooled = k_norm(k_pooled)
                group_cos = current_cos[:, ::group_size][:, :num_local_groups]
                group_sin = current_sin[:, ::group_size][:, :num_local_groups]
                k_groups = _apply_rotary_pos_emb_single(k_pooled, group_cos, group_sin)
            else:
                k_groups = raw_k[:, :0]

            if cache is not None:
                if hasattr(cache, "update_compressed_states"):
                    k_groups = cache.update_compressed_states(k_groups, self.layer_idx)
                elif hasattr(cache, "update_indexer"):
                    k_groups = cache.update_indexer(k_groups, self.layer_idx)

            num_groups = int(k_groups.shape[1])
            if attention_mask is not None and attention_mask.ndim >= 3:
                kv_len = int(attention_mask.shape[-1])
            elif attention_mask is not None and attention_mask.ndim == 2:
                kv_len = max(int(attention_mask.shape[-1]), q_len)
            elif cache is not None and hasattr(cache, "get_seq_length"):
                kv_len = max(
                    int(cache.get_seq_length(self.layer_idx)) + q_len, num_groups * group_size
                )
            else:
                kv_len = q_len

            (
                increments,
                _counts,
                query_counts,
                seq_start_phys,
                first_group,
                complete_groups,
                group_valid,
            ) = _precompute_indexer_mask_stats(
                attention_mask,
                bsz=bsz,
                q_len=q_len,
                kv_len=kv_len,
                group_size=group_size,
                num_groups=num_groups,
                q_tile_size=eff_tile,
                device=hidden_states.device,
            )

            k_t = k_groups.transpose(-1, -2).float().unsqueeze(1)  # [B, 1, D, N_groups]
            inv_sqrt_d = 1.0 / math.sqrt(head_dim)
            seq_first_q = int(q.shape[1]) == q_len
            tile_outputs: list[Any] = []
            for q0 in range(0, q_len, eff_tile):
                q1 = min(q0 + eff_tile, q_len)
                if seq_first_q:
                    scores_tile = (
                        torch.matmul(q[:, q0:q1].float(), k_t).relu().sum(dim=-2) * inv_sqrt_d
                    )
                else:
                    scores_tile = (
                        torch.matmul(q[:, :, q0:q1].float(), k_t).relu().sum(dim=1) * inv_sqrt_d
                    )
                tile_idx = _select_compression_indices_tile(
                    scores_tile,
                    q0=q0,
                    q1=q1,
                    kv_len=kv_len,
                    q_len=q_len,
                    group_size=group_size,
                    token_budget=token_budget,
                    increments=increments,
                    query_counts=query_counts,
                    seq_start_phys=seq_start_phys,
                    first_group=first_group,
                    complete_groups=complete_groups,
                    group_valid=group_valid,
                )
                tile_outputs.append(tile_idx)
            return torch.cat(tile_outputs, dim=1) if len(tile_outputs) > 1 else tile_outputs[0]

    _qwen4_tiled_indexer_forward._is_qwen4_tiled_indexer_forward = True  # type: ignore[attr-defined]
    return _qwen4_tiled_indexer_forward


def patch_qwen4_moe_qsa_indexer(
    model: Any | None = None,
    *,
    q_tile_size: int = QWEN4_DEFAULT_Q_TILE_SIZE,
) -> bool:
    """Install Q-tiled QSA indexer on ``Qwen4MoeTextQSAIndexer`` classes and/or ``model``.

    Avoids materializing the full ``[B, index_n_heads, L_q, L_kv / compress_ratio]``
    score tensor by computing compressed key scores and top-k selection in ``q_tile_size``
    query blocks inside ``torch.no_grad()``. Returns ``True`` if patched.
    """
    if not isinstance(q_tile_size, int) or isinstance(q_tile_size, bool) or q_tile_size < 1:
        raise ValueError(f"q_tile_size must be a positive integer, got {q_tile_size!r}")

    patched_fwd = _make_qwen4_tiled_indexer_forward(q_tile_size)
    patched = False

    candidate_modules: list[Any] = []
    try:
        candidate_modules.append(
            importlib.import_module("transformers.models.qwen4_moe.modeling_qwen4_moe")
        )
    except ImportError:
        pass
    for mod_name, mod_obj in list(sys.modules.items()):
        if mod_obj is not None and ("qwen4_moe" in mod_name or "modeling_qwen4" in mod_name):
            if mod_obj not in candidate_modules:
                candidate_modules.append(mod_obj)

    for mod in candidate_modules:
        cls = getattr(mod, "Qwen4MoeTextQSAIndexer", None)
        if isinstance(cls, type):
            cur = getattr(cls, "forward", None)
            if not getattr(cur, "_is_qwen4_tiled_indexer_forward", False):
                if cur is not None and not hasattr(cls, "_orig_qwen4_indexer_forward"):
                    cls._orig_qwen4_indexer_forward = cur
            cls._qwen4_indexer_q_tile_size = q_tile_size
            cls.forward = patched_fwd
            patched = True

    if model is not None and hasattr(model, "modules"):
        for sub in model.modules():
            if type(sub).__name__ == "Qwen4MoeTextQSAIndexer":
                cls_fwd = type(sub).forward
                if not hasattr(sub, "_orig_qwen4_indexer_forward") and not getattr(
                    cls_fwd, "_is_qwen4_tiled_indexer_forward", False
                ):
                    sub._orig_qwen4_indexer_forward = cls_fwd
                sub._qwen4_indexer_q_tile_size = q_tile_size
                sub.forward = types.MethodType(patched_fwd, sub)
                patched = True

    return patched


def patch_qwen4_moe_qsa(
    model: Any | None = None,
    *,
    q_tile_size: int = QWEN4_DEFAULT_Q_TILE_SIZE,
) -> bool:
    """Install Q-tiled QSA attention on ``Qwen4MoeTextAttention`` classes and/or ``model``.

    Supports both zero-arg class patching (``pre_build_patch()``) and instance patching
    (``pre_build_patch(model=model)``). Returns ``True`` if at least one class or module
    was patched.
    """
    if not isinstance(q_tile_size, int) or isinstance(q_tile_size, bool) or q_tile_size < 1:
        raise ValueError(f"q_tile_size must be a positive integer, got {q_tile_size!r}")

    patched_fwd = _make_qwen4_tiled_qsa_forward(q_tile_size)
    patched = False
    target_class_names = ("Qwen4MoeTextAttention",)

    candidate_modules: list[Any] = []
    try:
        candidate_modules.append(
            importlib.import_module("transformers.models.qwen4_moe.modeling_qwen4_moe")
        )
    except ImportError:
        pass
    for mod_name, mod_obj in list(sys.modules.items()):
        if mod_obj is not None and ("qwen4_moe" in mod_name or "modeling_qwen4" in mod_name):
            if mod_obj not in candidate_modules:
                candidate_modules.append(mod_obj)

    for mod in candidate_modules:
        for cls_name in target_class_names:
            cls = getattr(mod, cls_name, None)
            if isinstance(cls, type):
                cur = getattr(cls, "forward", None)
                if not getattr(cur, "_is_qwen4_tiled_qsa_forward", False):
                    if cur is not None and not hasattr(cls, "_orig_qwen4_qsa_forward"):
                        cls._orig_qwen4_qsa_forward = cur
                cls._qwen4_q_tile_size = q_tile_size
                cls.forward = patched_fwd
                patched = True

    if model is not None and hasattr(model, "modules"):
        for sub in model.modules():
            if type(sub).__name__ in ("Qwen4MoeTextAttention", "Qwen4ExpTextAttention"):
                cls_fwd = type(sub).forward
                if not hasattr(sub, "_orig_qwen4_qsa_forward") and not getattr(
                    cls_fwd, "_is_qwen4_tiled_qsa_forward", False
                ):
                    sub._orig_qwen4_qsa_forward = cls_fwd
                sub._qwen4_q_tile_size = q_tile_size
                sub.forward = types.MethodType(patched_fwd, sub)
                patched = True

    indexer_patched = patch_qwen4_moe_qsa_indexer(model=model, q_tile_size=q_tile_size)
    return patched or indexer_patched


_DEFAULT_CHUNK_GDR_MODULE_NAMES = (
    "transformers.models.qwen4_moe.modeling_qwen4_moe",
    "transformers.models.qwen3_5.modeling_qwen3_5",
    "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe",
)


def _is_fla_active(fn: Any) -> bool:
    """Return True if ``fla`` is installed or the wrapped kernel hub dispatch is active."""
    if importlib.util.find_spec("fla") is not None:
        return True
    try:
        closure_vars = inspect.getclosurevars(fn)
    except (TypeError, ValueError):
        return False
    return bool(closure_vars.nonlocals.get("is_new_implementation", False))


def chunk_gated_delta_rule_block_checkpointed(
    orig_fn: Any,
    query: Any,
    key: Any,
    value: Any,
    g: Any,
    beta: Any,
    chunk_size: int = 64,
    initial_state: Any | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    *,
    block_chunks: int = QWEN_GDR_DEFAULT_BLOCK_CHUNKS,
    **kwargs: Any,
) -> tuple[Any, Any | None]:
    """Run ``torch_chunk_gated_delta_rule`` in checkpointed ``block_chunks * chunk_size`` blocks.

    Materializing all ``ceil(seqlen / chunk_size)`` intra-chunk FP32 intermediates across a
    long sequence allocates ``>100 GiB`` on a single layer during autograd when ``fla`` is
    absent. Splitting along the sequence dimension at exact ``chunk_size`` multiples and
    threading the recurrent ``state`` across ``torch.utils.checkpoint.checkpoint`` bounds
    live intermediates to ``block_chunks`` chunks while remaining mathematically identical.
    """
    if block_chunks < 1:
        raise ValueError(f"block_chunks must be >= 1, got {block_chunks}")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

    import torch

    seqlen = int(query.shape[1])
    block_len = int(block_chunks) * int(chunk_size)
    cu_seqlens = kwargs.get("cu_seqlens")
    seq_idx = kwargs.get("seq_idx")

    if (
        not torch.is_grad_enabled()
        or seqlen <= block_len
        or cu_seqlens is not None
        or seq_idx is not None
        or not any(
            isinstance(t, torch.Tensor) and t.requires_grad
            for t in (query, key, value, g, beta, initial_state)
        )
    ):
        return orig_fn(
            query,
            key,
            value,
            g=g,
            beta=beta,
            chunk_size=chunk_size,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            **kwargs,
        )

    out_blocks: list[Any] = []
    state = initial_state
    for q0 in range(0, seqlen, block_len):
        q1 = min(q0 + block_len, seqlen)
        q_blk = query[:, q0:q1]
        k_blk = key[:, q0:q1]
        v_blk = value[:, q0:q1]
        g_blk = g[:, q0:q1]
        b_blk = beta[:, q0:q1]
        want_state = bool(output_final_state or q1 < seqlen)

        if state is None:

            def _run_first(
                qb: Any,
                kb: Any,
                vb: Any,
                gb: Any,
                bb: Any,
                *,
                _want: bool = want_state,
            ) -> tuple[Any, Any | None]:
                return orig_fn(
                    qb,
                    kb,
                    vb,
                    g=gb,
                    beta=bb,
                    chunk_size=chunk_size,
                    initial_state=None,
                    output_final_state=_want,
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                    **kwargs,
                )

            out_blk, state = torch.utils.checkpoint.checkpoint(
                _run_first,
                q_blk,
                k_blk,
                v_blk,
                g_blk,
                b_blk,
                use_reentrant=False,
            )
        else:

            def _run_step(
                qb: Any,
                kb: Any,
                vb: Any,
                gb: Any,
                bb: Any,
                sb: Any,
                *,
                _want: bool = want_state,
            ) -> tuple[Any, Any | None]:
                return orig_fn(
                    qb,
                    kb,
                    vb,
                    g=gb,
                    beta=bb,
                    chunk_size=chunk_size,
                    initial_state=sb,
                    output_final_state=_want,
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                    **kwargs,
                )

            out_blk, state = torch.utils.checkpoint.checkpoint(
                _run_step,
                q_blk,
                k_blk,
                v_blk,
                g_blk,
                b_blk,
                state,
                use_reentrant=False,
            )
        out_blocks.append(out_blk)

    return torch.cat(out_blocks, dim=1), (state if output_final_state else None)


def _iter_chunk_gdr_modules(target_modules: Sequence[Any] | None) -> list[Any]:
    if target_modules is not None:
        modules: list[Any] = []
        for entry in target_modules:
            if isinstance(entry, str):
                mod = sys.modules.get(entry)
                if mod is None:
                    try:
                        mod = importlib.import_module(entry)
                    except ImportError:
                        mod = None
            else:
                mod = entry
            if mod is not None and mod not in modules:
                modules.append(mod)
        return modules

    modules = []
    for name in _DEFAULT_CHUNK_GDR_MODULE_NAMES:
        mod = sys.modules.get(name)
        if mod is None:
            try:
                mod = importlib.import_module(name)
            except ImportError:
                mod = None
        if mod is not None and mod not in modules:
            modules.append(mod)

    for mod_name, mod in list(sys.modules.items()):
        if mod is None or mod in modules:
            continue
        if (
            mod_name.startswith("transformers.models.qwen4_")
            or mod_name.startswith("transformers.models.qwen3_5")
        ) and hasattr(mod, "torch_chunk_gated_delta_rule"):
            modules.append(mod)
    return modules


def patch_qwen_chunk_gated_delta_rule(
    block_chunks: int = QWEN_GDR_DEFAULT_BLOCK_CHUNKS,
    target_modules: Sequence[Any] | None = None,
    *,
    force: bool = False,
) -> bool:
    """Idempotently wrap ``torch_chunk_gated_delta_rule`` with block-wise checkpointing.

    Skips patching when an active ``fla`` kernel is detected unless ``force=True``.
    Returns ``True`` if at least one target module carries the patched function.
    """
    if block_chunks < 1:
        raise ValueError(f"block_chunks must be >= 1, got {block_chunks}")

    any_patched = False
    for mod in _iter_chunk_gdr_modules(target_modules):
        cur_fn = getattr(mod, "torch_chunk_gated_delta_rule", None)
        if cur_fn is None:
            continue

        if getattr(cur_fn, "_nlop_chunk_gdr_patched", False):
            any_patched = True
            continue

        if not force and _is_fla_active(cur_fn):
            continue

        orig_fn = cur_fn

        def _make_wrapper(wrapped_orig: Any) -> Any:
            def _patched_torch_chunk_gated_delta_rule(
                query: Any,
                key: Any,
                value: Any,
                g: Any,
                beta: Any,
                chunk_size: int = 64,
                initial_state: Any | None = None,
                output_final_state: bool = False,
                use_qk_l2norm_in_kernel: bool = False,
                **kwargs: Any,
            ) -> tuple[Any, Any | None]:
                return chunk_gated_delta_rule_block_checkpointed(
                    wrapped_orig,
                    query,
                    key,
                    value,
                    g,
                    beta,
                    chunk_size=chunk_size,
                    initial_state=initial_state,
                    output_final_state=output_final_state,
                    use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                    block_chunks=block_chunks,
                    **kwargs,
                )

            _patched_torch_chunk_gated_delta_rule._nlop_chunk_gdr_patched = True  # type: ignore[attr-defined]
            _patched_torch_chunk_gated_delta_rule._nlop_orig_fn = wrapped_orig  # type: ignore[attr-defined]
            _patched_torch_chunk_gated_delta_rule._nlop_chunk_gdr_block_chunks = block_chunks  # type: ignore[attr-defined]
            return _patched_torch_chunk_gated_delta_rule

        mod.torch_chunk_gated_delta_rule = _make_wrapper(orig_fn)
        any_patched = True

    return any_patched
