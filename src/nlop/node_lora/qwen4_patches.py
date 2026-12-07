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
import inspect
import sys
import types
from typing import Any

QWEN4_DEFAULT_Q_TILE_SIZE = 512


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

    return patched
