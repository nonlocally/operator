"""Unit & parity tests for WP4: Q-Tiled QSA (``qwen4_moe``) and GLM-5.3 / Inkling-2 tool parity."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from nlop import inkling
from nlop.model_families import (
    GLM5_NEXT_ADAPTER,
    INKLING2_ADAPTER,
    INKLING2_LOOP_ADAPTER,
    render_family_chat_prompt,
    render_family_sft_pair,
)
from nlop.node_lora import glm5_patches, qwen4_patches

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"

SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lean_check",
            "description": "Typecheck a Lean 4 snippet.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                    "timeout": {"type": "integer"},
                },
                "required": ["code"],
            },
        },
    }
]


# ---------------------------------------------------------------------------
# 1. Pure-stdlib import hygiene for qwen4_patches
# ---------------------------------------------------------------------------


def test_qwen4_patches_import_pure_stdlib_without_heavy_deps():
    probe = (
        "import sys\n"
        "import nlop.node_lora.qwen4_patches\n"
        "import nlop.node_lora.glm5_patches\n"
        "import nlop.inkling\n"
        "import nlop.model_families\n"
        "forbidden = {'torch', 'transformers', 'peft', 'vllm', 'numpy', 'PIL', 'safetensors'}\n"
        "loaded = forbidden & set(sys.modules)\n"
        "assert not loaded, f'Unexpected heavy imports: {loaded}'\n"
        "print('PURE_OK')\n"
    )
    env = {**os.environ, "PYTHONPATH": str(SRC_ROOT)}
    out = subprocess.check_output([sys.executable, "-c", probe], env=env, text=True)
    assert out.strip().endswith("PURE_OK")


# ---------------------------------------------------------------------------
# 2. Q-Tiled QSA (qwen4_patches.py)
# ---------------------------------------------------------------------------


def _build_eager_qwen4_qsa_attention_class():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _MockIndexer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fixed_topk: torch.Tensor | None = None

        def forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
            attention_mask: torch.Tensor | None = None,
            past_key_values: Any | None = None,
        ) -> torch.Tensor:
            assert self.fixed_topk is not None
            return self.fixed_topk

    class Qwen4MoeTextAttention(nn.Module):
        def __init__(
            self,
            hidden_size: int = 32,
            num_heads: int = 4,
            num_kv_heads: int = 2,
            head_dim: int = 8,
            layer_idx: int = 0,
        ) -> None:
            super().__init__()
            self.layer_idx = layer_idx
            self.head_dim = head_dim
            self.num_key_value_groups = num_heads // num_kv_heads
            self.scaling = head_dim**-0.5
            self.attention_dropout = 0.0
            self.q_proj = nn.Linear(hidden_size, num_heads * head_dim * 2, bias=False)
            self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
            self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
            self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
            self.q_norm = nn.LayerNorm(head_dim)
            self.k_norm = nn.LayerNorm(head_dim)
            self.indexer = _MockIndexer()

        def forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
            attention_mask: torch.Tensor | None = None,
            past_key_values: Any | None = None,
            **kwargs: Any,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            output_attentions = bool(kwargs.get("output_attentions", False))
            topk_indices = self.indexer(
                hidden_states, position_embeddings, attention_mask, past_key_values
            )
            input_shape = hidden_states.shape[:-1]
            bsz, q_len = input_shape
            hidden_shape = (*input_shape, -1, self.head_dim)

            query_states, gate = torch.chunk(
                self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
            )
            gate = gate.reshape(*input_shape, -1)

            query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
            key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

            cos, sin = position_embeddings
            cos = cos[:, -q_len:, :]
            sin = sin[:, -q_len:, :]
            query_states, key_states = qwen4_patches._apply_rotary_pos_emb(
                query_states, key_states, cos, sin
            )

            if past_key_values is not None:
                key_states, value_states = past_key_values.update(
                    key_states, value_states, self.layer_idx, {"sin": sin, "cos": cos}
                )

            kv_len = key_states.shape[2]
            k_rep = qwen4_patches._repeat_kv(key_states, self.num_key_value_groups)
            v_rep = qwen4_patches._repeat_kv(value_states, self.num_key_value_groups)

            attn_logits = torch.matmul(query_states, k_rep.transpose(2, 3)).float() * self.scaling

            valid = (topk_indices >= 0) & (topk_indices < kv_len)
            scatter_idx = torch.where(valid, topk_indices.long(), kv_len)
            sel_mask = torch.zeros(
                (bsz, q_len, kv_len + 1), dtype=torch.bool, device=hidden_states.device
            )
            sel_mask.scatter_(-1, scatter_idx, True)
            bool_mask = sel_mask[..., :kv_len].unsqueeze(1)

            if attention_mask is None or attention_mask.ndim == 2:
                q_abs = (kv_len - q_len) + torch.arange(q_len, device=hidden_states.device)
                k_pos = torch.arange(kv_len, device=hidden_states.device)
                causal = (k_pos[None, :] <= q_abs[:, None])[None, None, :, :]
                if attention_mask is not None:
                    pad = attention_mask[:, None, None, :kv_len].bool()
                    causal = causal & pad
                bool_mask = bool_mask & causal
                row_valid = bool_mask
            elif attention_mask.dtype == torch.bool:
                bool_mask = bool_mask & attention_mask
                row_valid = bool_mask
            else:
                attn_logits = attn_logits + attention_mask.to(torch.float32)
                add_valid = attention_mask > (torch.finfo(attention_mask.dtype).min * 0.5)
                row_valid = bool_mask & add_valid

            attn_logits = attn_logits.masked_fill(~bool_mask, float("-inf"))
            has_valid = row_valid.any(dim=-1, keepdim=True)
            safe_logits = torch.where(has_valid, attn_logits, 0.0)
            attn_weights = F.softmax(safe_logits, dim=-1, dtype=torch.float32) * has_valid.to(
                torch.float32
            )
            out = torch.matmul(attn_weights.to(v_rep.dtype), v_rep).transpose(1, 2).contiguous()
            out = out.reshape(*input_shape, -1) * torch.sigmoid(gate)
            out = self.o_proj(out)
            return out, (attn_weights if output_attentions else None)

    return Qwen4MoeTextAttention


class _FakeKVCache:
    def __init__(self, k_past: Any, v_past: Any) -> None:
        self.k_past = k_past
        self.v_past = v_past

    def update(
        self, k_new: Any, v_new: Any, layer_idx: int, cache_kwargs: Any = None
    ) -> tuple[Any, Any]:
        import torch

        assert layer_idx == 0
        return torch.cat([self.k_past, k_new], dim=2), torch.cat([self.v_past, v_new], dim=2)


def test_patch_qwen4_moe_qsa_zero_arg_and_validation(monkeypatch):
    pytest.importorskip("torch")
    with pytest.raises(ValueError, match="positive integer"):
        qwen4_patches.patch_qwen4_moe_qsa(q_tile_size=0)
    with pytest.raises(ValueError, match="positive integer"):
        qwen4_patches.patch_qwen4_moe_qsa(q_tile_size=True)

    attn_cls = _build_eager_qwen4_qsa_attention_class()
    orig_fwd = attn_cls.forward
    fake_mod = types.ModuleType("transformers.models.qwen4_moe.modeling_qwen4_moe")
    fake_mod.Qwen4MoeTextAttention = attn_cls  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers.models.qwen4_moe.modeling_qwen4_moe", fake_mod)

    assert qwen4_patches.patch_qwen4_moe_qsa(q_tile_size=128) is True
    assert getattr(attn_cls.forward, "_is_qwen4_tiled_qsa_forward", False) is True
    assert attn_cls._orig_qwen4_qsa_forward is orig_fwd
    assert attn_cls._qwen4_q_tile_size == 128


@pytest.mark.parametrize("q_len,kv_len,tile_size", [(13, 13, 5), (5, 19, 2), (1, 9, 4)])
def test_qwen4_tiled_qsa_forward_backward_all_masked_and_fallback_parity(
    monkeypatch, q_len: int, kv_len: int, tile_size: int
):
    torch = pytest.importorskip("torch")
    torch.manual_seed(42)

    attn_cls = _build_eager_qwen4_qsa_attention_class()
    ref = attn_cls(hidden_size=32, num_heads=8, num_kv_heads=2, head_dim=4)
    patched = attn_cls(hidden_size=32, num_heads=8, num_kv_heads=2, head_dim=4)
    patched.load_state_dict(ref.state_dict())
    assert qwen4_patches.patch_qwen4_moe_qsa(model=patched, q_tile_size=tile_size) is True

    bsz = 2
    x_ref = torch.randn(bsz, q_len, 32, dtype=torch.float32, requires_grad=True)
    x_pat = x_ref.detach().clone().requires_grad_(True)

    # Full KV positions for cos/sin (simulating cache + current slice).
    angles = torch.linspace(0.0, 1.5, kv_len * 4).reshape(1, kv_len, 4).expand(bsz, -1, -1)
    pos_emb = (torch.cos(angles), torch.sin(angles))

    # Build topk_indices with -1 invalid entries AND an all-(-1) row at query index 0 of batch 1.
    topk = torch.full((bsz, q_len, 4), -1, dtype=torch.int32)
    for b in range(bsz):
        for q_i in range(q_len):
            if b == 1 and q_i == 0:
                continue  # all -1 row -> must produce finite 0 weights & 0 NaN!
            abs_q = kv_len - q_len + q_i
            topk[b, q_i, 0] = 0
            topk[b, q_i, 1] = min(abs_q, kv_len - 1)
            if abs_q >= 2:
                topk[b, q_i, 2] = abs_q - 1

    ref.indexer.fixed_topk = topk
    patched.indexer.fixed_topk = topk

    if kv_len != q_len:
        past_len = kv_len - q_len
        k_past = torch.randn(bsz, 2, past_len, 4)
        v_past = torch.randn(bsz, 2, past_len, 4)
        cache_ref = _FakeKVCache(k_past.clone(), v_past.clone())
        cache_pat = _FakeKVCache(k_past.clone(), v_past.clone())
    else:
        cache_ref = None
        cache_pat = None

    # External 2D padding mask (mask out last key in batch 0 only when kv_len > 2)
    ext_2d = torch.ones((bsz, kv_len), dtype=torch.long)
    if kv_len > 2:
        ext_2d[0, 1] = 0

    # Spy on checkpoint calls during training
    ckpt_calls: list[bool] = []
    orig_ckpt = torch.utils.checkpoint.checkpoint

    def _spy_ckpt(fn, *args, **kwargs):
        ckpt_calls.append(bool(kwargs.get("use_reentrant")))
        return orig_ckpt(fn, *args, **kwargs)

    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", _spy_ckpt)

    ref.train()
    patched.train()
    out_ref, w_ref = ref(x_ref, pos_emb, attention_mask=ext_2d, past_key_values=cache_ref)
    out_pat, w_pat = patched(x_pat, pos_emb, attention_mask=ext_2d, past_key_values=cache_pat)
    assert w_ref is None and w_pat is None
    assert len(ckpt_calls) == (q_len + tile_size - 1) // tile_size
    assert all(use_reentrant is False for use_reentrant in ckpt_calls)
    assert torch.isfinite(out_pat).all()
    assert torch.allclose(out_pat, out_ref, atol=1e-4, rtol=1e-4)

    # Backward gradient parity + zero NaN on all-(-1) row
    grad_out = torch.randn_like(out_ref)
    out_ref.backward(grad_out)
    out_pat.backward(grad_out)
    assert x_pat.grad is not None and torch.isfinite(x_pat.grad).all()
    assert torch.allclose(x_pat.grad, x_ref.grad, atol=1e-4, rtol=1e-4)
    for (n_r, p_r), (n_p, p_p) in zip(
        ref.named_parameters(), patched.named_parameters(), strict=True
    ):
        if p_r.grad is not None:
            assert p_p.grad is not None, f"Missing grad for {n_p}"
            assert torch.isfinite(p_p.grad).all(), f"Non-finite grad for {n_p}"
            assert torch.allclose(p_p.grad, p_r.grad, atol=1e-4, rtol=1e-4), (
                f"Grad mismatch for {n_r}"
            )

    # External 4D additive float attention_mask parity
    ext_4d = torch.zeros((bsz, 1, q_len, kv_len), dtype=torch.float32)
    q_idx = (kv_len - q_len) + torch.arange(q_len)[:, None]
    k_idx = torch.arange(kv_len)[None, :]
    ext_4d.masked_fill_((k_idx > q_idx)[None, None, :, :], torch.finfo(torch.float32).min)
    cache_ref2 = _FakeKVCache(k_past.clone(), v_past.clone()) if kv_len != q_len else None
    cache_pat2 = _FakeKVCache(k_past.clone(), v_past.clone()) if kv_len != q_len else None
    ref.eval()
    patched.eval()
    with torch.no_grad():
        o4_ref, _ = ref(x_ref, pos_emb, attention_mask=ext_4d, past_key_values=cache_ref2)
        o4_pat, _ = patched(x_pat, pos_emb, attention_mask=ext_4d, past_key_values=cache_pat2)
        assert torch.isfinite(o4_pat).all()
        assert torch.allclose(o4_pat, o4_ref, atol=1e-4, rtol=1e-4)

        # output_attentions=True falls back to eager original forward
        cache_fb = _FakeKVCache(k_past.clone(), v_past.clone()) if kv_len != q_len else None
        o_fb, w_fb = patched(
            x_pat,
            pos_emb,
            attention_mask=ext_4d,
            past_key_values=cache_fb,
            output_attentions=True,
        )
        assert w_fb is not None
        assert torch.allclose(o_fb, o4_ref, atol=1e-4, rtol=1e-4)


def test_qwen4_tiled_qsa_matches_real_transformers_qwen4_exp_attention():
    torch = pytest.importorskip("torch")
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextAttention

    torch.manual_seed(7)
    cfg = Qwen4ExpTextConfig(
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_budget=4,
        indexer_compress_ratio=2,
        attn_implementation="eager",
    )
    cfg._attn_implementation = "eager"

    ref = Qwen4ExpTextAttention(cfg, layer_idx=0)
    patched = Qwen4ExpTextAttention(cfg, layer_idx=0)
    patched.load_state_dict(ref.state_dict())
    assert qwen4_patches.patch_qwen4_moe_qsa(model=patched, q_tile_size=3) is True

    bsz, slen = 2, 11
    x_ref = torch.randn(bsz, slen, 32, dtype=torch.float32, requires_grad=True)
    x_pat = x_ref.detach().clone().requires_grad_(True)
    angles = torch.linspace(0.0, 1.0, slen * 8).reshape(1, slen, 8).expand(bsz, -1, -1)
    pos_emb = (torch.cos(angles), torch.sin(angles))
    causal = torch.triu(
        torch.full((bsz, 1, slen, slen), torch.finfo(torch.float32).min), diagonal=1
    )

    ref.train()
    patched.train()
    out_ref, _ = ref(x_ref, pos_emb, attention_mask=causal)
    out_pat, _ = patched(x_pat, pos_emb, attention_mask=causal)
    assert torch.isfinite(out_pat).all()
    assert torch.allclose(out_pat, out_ref, atol=1e-4, rtol=1e-4)

    g = torch.randn_like(out_ref)
    out_ref.backward(g)
    out_pat.backward(g)
    assert x_pat.grad is not None and torch.isfinite(x_pat.grad).all()
    assert torch.allclose(x_pat.grad, x_ref.grad, atol=1e-4, rtol=1e-4)


def _build_untiled_qwen4_indexer_class():
    import math

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Qwen4MoeTextQSAIndexer(nn.Module):
        def __init__(
            self,
            hidden_size: int = 32,
            index_n_heads: int = 4,
            index_kv_heads: int = 1,
            index_head_dim: int = 8,
            token_budget: int = 8,
            compress_ratio: int = 4,
            layer_idx: int = 0,
        ) -> None:
            super().__init__()
            self.layer_idx = layer_idx
            self.index_n_heads = index_n_heads
            self.index_kv_heads = index_kv_heads
            self.index_head_dim = index_head_dim
            self.token_budget = token_budget
            self.compress_ratio = compress_ratio
            self.index_qk_proj = nn.Linear(
                hidden_size, (index_n_heads + index_kv_heads) * index_head_dim, bias=False
            )
            self.q_layernorm = nn.LayerNorm(index_head_dim)
            self.k_layernorm = nn.LayerNorm(index_head_dim)

        def forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
            attention_mask: torch.Tensor | None = None,
            cache: Any | None = None,
        ) -> torch.Tensor:
            bsz, q_len, _ = hidden_states.shape
            full_cos, full_sin = position_embeddings
            cur_cos = full_cos[:, -q_len:, :]
            cur_sin = full_sin[:, -q_len:, :]
            qk = self.index_qk_proj(hidden_states)
            q, raw_k = torch.split(
                qk,
                [
                    self.index_n_heads * self.index_head_dim,
                    self.index_kv_heads * self.index_head_dim,
                ],
                dim=-1,
            )
            q = self.q_layernorm(q.reshape(bsz, q_len, self.index_n_heads, self.index_head_dim))
            q = qwen4_patches._apply_rotary_pos_emb_single(q, cur_cos, cur_sin, unsqueeze_dim=2)
            raw_k = raw_k.reshape(bsz, q_len, self.index_kv_heads, self.index_head_dim).squeeze(2)
            g_sz = self.compress_ratio
            n_local = q_len // g_sz
            if n_local > 0:
                k_pooled = raw_k[:, : n_local * g_sz].view(bsz, n_local, g_sz, self.index_head_dim)
                k_pooled = self.k_layernorm(k_pooled.float().mean(dim=2).to(raw_k.dtype))
                k_groups = qwen4_patches._apply_rotary_pos_emb_single(
                    k_pooled, cur_cos[:, ::g_sz][:, :n_local], cur_sin[:, ::g_sz][:, :n_local]
                )
            else:
                k_groups = raw_k[:, :0]
            if cache is not None:
                k_groups = cache.update_compressed_states(k_groups, self.layer_idx)

            n_groups = k_groups.shape[1]
            # Untiled full [B, L_q, H, N_groups] -> [B, L_q, N_groups] score materialization
            scores = torch.matmul(
                q.float(), k_groups.transpose(-1, -2).float().unsqueeze(1)
            ).relu().sum(dim=-2) / math.sqrt(self.index_head_dim)
            kv_len = (
                int(attention_mask.shape[-1])
                if attention_mask is not None
                else (cache.get_seq_length(self.layer_idx) + q_len if cache is not None else q_len)
            )
            q_abs = (kv_len - q_len) + torch.arange(q_len, device=hidden_states.device)
            if attention_mask is None:
                increments = torch.ones(
                    (bsz, kv_len), dtype=torch.long, device=hidden_states.device
                )
                counts = F.pad(increments.cumsum(dim=-1), (1, 0))
                qc = (q_abs + 1).unsqueeze(0).expand(bsz, -1)
                seq_s = torch.zeros((bsz, q_len), dtype=torch.long, device=hidden_states.device)
            elif attention_mask.ndim == 2:
                increments = (attention_mask[:, :kv_len] != 0).long()
                counts = F.pad(increments.cumsum(dim=-1), (1, 0))
                qc = counts[:, q_abs + 1] * increments[:, q_abs]
                seq_s = torch.searchsorted(counts, counts[:, q_abs + 1] - qc, side="right") - 1
                seq_s = torch.where(qc > 0, seq_s.clamp(min=0), q_abs.unsqueeze(0) + 1)
            else:
                m4 = attention_mask[:, 0]
                vis = m4 if m4.dtype == torch.bool else (m4 > (torch.finfo(m4.dtype).min * 0.5))
                qc = vis.sum(dim=-1)
                fv = vis.to(torch.int8).argmax(dim=-1)
                increments = (
                    vis.diagonal(dim1=-2, dim2=-1).long()
                    if vis.shape[1] == kv_len
                    else vis.any(dim=1).long()
                )
                counts = F.pad(increments.cumsum(dim=-1), (1, 0))
                seq_s = torch.where(qc > 0, fv, q_abs.unsqueeze(0) + 1)

            first_g = (seq_s + g_sz - 1) // g_sz
            comp_g = torch.clamp((q_abs.unsqueeze(0) + 1) // g_sz, max=n_groups)
            g_counts = (
                counts[:, g_sz : n_groups * g_sz + 1 : g_sz] - counts[:, : n_groups * g_sz : g_sz]
                if n_groups > 0
                else torch.empty((bsz, 0), dtype=torch.long, device=hidden_states.device)
            )
            g_valid = g_counts == g_sz
            parts = []
            k_sel = min(self.token_budget // g_sz, n_groups)
            if k_sel > 0:
                g_ids = torch.arange(n_groups, device=hidden_states.device)[None, None, :]
                cands = (
                    (g_ids >= first_g.unsqueeze(-1))
                    & (g_ids < comp_g.unsqueeze(-1))
                    & g_valid.unsqueeze(1)
                )
                vals, grp = torch.topk(scores.masked_fill(~cands, float("-inf")), k=k_sel, dim=-1)
                offs = torch.arange(g_sz, device=hidden_states.device, dtype=torch.int32)
                gtoks = grp.to(torch.int32).unsqueeze(-1) * g_sz + offs
                parts.append(
                    torch.where(torch.isfinite(vals).unsqueeze(-1), gtoks, -1).reshape(
                        bsz, q_len, -1
                    )
                )
            hoff = torch.arange(g_sz - 1, device=hidden_states.device, dtype=torch.int32)
            hend = torch.minimum(first_g * g_sz, q_abs.unsqueeze(0) + 1).to(torch.int32)
            hidx = seq_s.to(torch.int32).unsqueeze(-1) + hoff
            parts.append(
                torch.where((qc > 0).unsqueeze(-1) & (hidx < hend.unsqueeze(-1)), hidx, -1)
            )
            tstart = torch.maximum(comp_g * g_sz, seq_s).to(torch.int32)
            tidx = tstart.unsqueeze(-1) + hoff
            parts.append(
                torch.where(
                    (qc > 0).unsqueeze(-1)
                    & (tidx <= q_abs.to(torch.int32).unsqueeze(0).unsqueeze(-1))
                    & (tidx >= hend.unsqueeze(-1)),
                    tidx,
                    -1,
                )
            )
            out = torch.cat(parts, dim=-1)
            safe = out.clamp(min=0, max=kv_len - 1).long()
            valid = (out >= 0) & (
                increments.unsqueeze(1).expand(-1, q_len, -1).gather(-1, safe) > 0
            )
            return torch.where(valid, out, -1)

    return Qwen4MoeTextQSAIndexer


class _FakeCompressedCache:
    def __init__(self, past_groups: Any, past_len: int) -> None:
        self.past_groups = past_groups
        self.past_len = past_len

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.past_len

    def update_compressed_states(self, new_groups: Any, layer_idx: int = 0) -> Any:
        import torch

        return torch.cat([self.past_groups, new_groups], dim=1)


def test_qwen4_tiled_qsa_indexer_exact_int32_parity_packed_padding_and_cache(monkeypatch):
    torch = pytest.importorskip("torch")
    torch.manual_seed(123)

    idx_cls = _build_untiled_qwen4_indexer_class()
    attn_cls = _build_eager_qwen4_qsa_attention_class()

    # Zero-arg patch_qwen4_moe_qsa automatically patches both Attention and QSAIndexer classes!
    fake_mod = types.ModuleType("transformers.models.qwen4_moe.modeling_qwen4_moe")
    fake_mod.Qwen4MoeTextAttention = attn_cls  # type: ignore[attr-defined]
    fake_mod.Qwen4MoeTextQSAIndexer = idx_cls  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers.models.qwen4_moe.modeling_qwen4_moe", fake_mod)

    # Construct untiled reference instance BEFORE patching the class
    ref = idx_cls(
        hidden_size=32, index_n_heads=4, index_head_dim=8, token_budget=8, compress_ratio=4
    )
    ref_orig_fwd = idx_cls.forward

    assert qwen4_patches.patch_qwen4_moe_qsa(q_tile_size=5) is True
    assert getattr(idx_cls.forward, "_is_qwen4_tiled_indexer_forward", False) is True

    # Rebind ref to its unpatched forward and create patched instance
    ref.forward = types.MethodType(ref_orig_fwd, ref)
    patched = idx_cls(
        hidden_size=32, index_n_heads=4, index_head_dim=8, token_budget=8, compress_ratio=4
    )
    patched.load_state_dict(ref.state_dict())
    assert qwen4_patches.patch_qwen4_moe_qsa_indexer(model=patched, q_tile_size=5) is True

    # 1. Packed sequences with unaligned doc jumps [0..6], [7..15], [16..20] + right padding [21..22]
    bsz, q_len = 2, 23
    x = torch.randn(bsz, q_len, 32)
    angles = torch.linspace(0.0, 2.0, q_len * 8).reshape(1, q_len, 8).expand(bsz, -1, -1)
    pos_emb = (torch.cos(angles), torch.sin(angles))

    mask_4d_bool = torch.zeros((bsz, 1, q_len, q_len), dtype=torch.bool)
    # Batch 0: 3 packed docs (0..6, 7..15, 16..20) + 2 right-pad tokens (21..22)
    for d_start, d_end in ((0, 7), (7, 16), (16, 21)):
        for qi in range(d_start, d_end):
            mask_4d_bool[0, 0, qi, d_start : qi + 1] = True
    # Batch 1: 2 left-pad tokens (0..1) + 2 packed docs (2..10, 11..22)
    for d_start, d_end in ((2, 11), (11, 23)):
        for qi in range(d_start, d_end):
            mask_4d_bool[1, 0, qi, d_start : qi + 1] = True

    mask_4d_float = torch.where(mask_4d_bool, 0.0, torch.finfo(torch.float32).min)
    mask_2d_pad = torch.ones((bsz, q_len), dtype=torch.long)
    mask_2d_pad[0, 21:] = 0
    mask_2d_pad[1, :2] = 0

    for amask in (None, mask_2d_pad, mask_4d_bool, mask_4d_float):
        ref_out = ref(x, pos_emb, attention_mask=amask)
        pat_out = patched(x, pos_emb, attention_mask=amask)
        assert pat_out.dtype == torch.int32 and not pat_out.requires_grad
        assert torch.equal(pat_out, ref_out), f"Mismatch for mask={type(amask)}"

    # 2. Short sequence (< compress_ratio)
    x_short = torch.randn(bsz, 3, 32)
    pos_short = (pos_emb[0][:, :3], pos_emb[1][:, :3])
    assert torch.equal(patched(x_short, pos_short, None), ref(x_short, pos_short, None))

    # 3. Cache with kv_len != q_len and q_len > q_tile_size (q_tile_size=3, q_len=7, kv_len=19)
    assert qwen4_patches.patch_qwen4_moe_qsa_indexer(model=patched, q_tile_size=3) is True
    past_groups = torch.randn(bsz, 3, 8)  # 12 past tokens = 3 groups
    past_len = 12
    q_cur = 7
    kv_tot = past_len + q_cur
    x_cur = torch.randn(bsz, q_cur, 32)
    angles_kv = torch.linspace(0.0, 2.0, kv_tot * 8).reshape(1, kv_tot, 8).expand(bsz, -1, -1)
    pos_kv = (torch.cos(angles_kv), torch.sin(angles_kv))
    mask_kv = torch.zeros((bsz, 1, q_cur, kv_tot), dtype=torch.bool)
    for qi in range(q_cur):
        mask_kv[0, 0, qi, : past_len + qi + 1] = True
        mask_kv[1, 0, qi, 2 : past_len + qi + 1] = True  # 2 left-pad tokens in cache

    ref_cache_out = ref(
        x_cur,
        pos_kv,
        attention_mask=mask_kv,
        cache=_FakeCompressedCache(past_groups.clone(), past_len),
    )
    pat_cache_out = patched(
        x_cur,
        pos_kv,
        attention_mask=mask_kv,
        cache=_FakeCompressedCache(past_groups.clone(), past_len),
    )
    assert torch.equal(pat_cache_out, ref_cache_out)

    # 4. End-to-end Attention + QSAIndexer forward & backward parity (with no_grad inside indexer)
    x_e2e_ref = x.detach().clone().requires_grad_(True)
    x_e2e_pat = x.detach().clone().requires_grad_(True)
    attn_ref8 = attn_cls(hidden_size=32, num_heads=4, num_kv_heads=2, head_dim=8)
    attn_ref8.indexer = ref
    attn_pat8 = attn_cls(hidden_size=32, num_heads=4, num_kv_heads=2, head_dim=8)
    attn_pat8.indexer = patched
    attn_pat8.load_state_dict(attn_ref8.state_dict())
    assert qwen4_patches.patch_qwen4_moe_qsa(model=attn_pat8, q_tile_size=5) is True

    attn_ref8.train()
    attn_pat8.train()
    out_r, _ = attn_ref8(x_e2e_ref, pos_emb, attention_mask=mask_4d_float)
    out_p, _ = attn_pat8(x_e2e_pat, pos_emb, attention_mask=mask_4d_float)
    assert torch.isfinite(out_p).all()
    assert torch.allclose(out_p, out_r, atol=1e-4, rtol=1e-4)

    grad_e2e = torch.randn_like(out_r)
    out_r.backward(grad_e2e)
    out_p.backward(grad_e2e)
    assert x_e2e_pat.grad is not None and torch.isfinite(x_e2e_pat.grad).all()
    assert torch.allclose(x_e2e_pat.grad, x_e2e_ref.grad, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# 3. GLM-5.3-Flash Tool Parity (glm5_patches.py + model_families.py)
# ---------------------------------------------------------------------------


def test_glm5_tool_rendering_parsing_and_multiturn_observation_parity():
    class _Glm5ToolProcessor:
        def apply_chat_template(
            self,
            messages: list[dict[str, Any]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = False,
            reasoning_effort: str = "low",
            clear_thinking: bool = True,
            tools: list[dict[str, Any]] | None = None,
        ) -> str:
            assert tokenize is False
            parts = ["[gMASK]<sop>"]
            if tools:
                tool_lines = "\n".join(json.dumps(t, sort_keys=True) for t in tools)
                parts.append(f"<|system|>\n<tools>\n{tool_lines}\n</tools>")
            for m in messages:
                role = m["role"]
                content = m.get("content", "")
                if role == "tool":
                    parts.append(f"<|observation|><tool_response>\n{content}\n</tool_response>")
                else:
                    parts.append(f"<|{role}|>\n{content}")
            if add_generation_prompt:
                parts.append("<|assistant|>\n<think>\n")
            return "".join(parts)

    proc = _Glm5ToolProcessor()
    msgs = [{"role": "user", "content": "Prove trivial."}]

    prompt = glm5_patches.render_glm5_chat_prompt(
        proc, msgs, reasoning_effort="low", tools=SAMPLE_TOOLS
    )
    assert "<tools>" in prompt and "lean_check" in prompt
    assert prompt.endswith("<|assistant|>\n<think>\n")

    p_sft, f_sft = glm5_patches.render_glm5_sft_pair(
        proc,
        msgs,
        "<tool_call>lean_check<arg_key>code</arg_key><arg_value>theorem p : True := trivial</arg_value></tool_call>",
        reasoning_effort="low",
        tools=SAMPLE_TOOLS,
    )
    assert p_sft == prompt
    assert f_sft.startswith(p_sft)
    assert f_sft.endswith("<|user|>")
    assert not f_sft.endswith("<|user|><|user|>")

    # ModelFamilyAdapter.render_chat_prompt & render_sft_pair forward tools
    fam_p = GLM5_NEXT_ADAPTER.render_chat_prompt(proc, msgs, tools=SAMPLE_TOOLS)
    assert "<tools>" in fam_p and "lean_check" in fam_p
    fam_sft_p, fam_sft_f = GLM5_NEXT_ADAPTER.render_sft_pair(proc, msgs, "done", tools=SAMPLE_TOOLS)
    assert "<tools>" in fam_sft_p and fam_sft_f.startswith(fam_sft_p)

    # Parse GLM-5.3 <arg_key>/<arg_value> tool calls (single, multi, typed, JSON fallback)
    raw_multi = (
        "Check both snippets.</think>\n"
        "<tool_call>lean_check"
        "<arg_key>code</arg_key><arg_value>\ntheorem a : True := trivial\n</arg_value>"
        "<arg_key>timeout</arg_key><arg_value>30</arg_value>"
        "</tool_call>\n"
        '<tool_call>{"name": "ping", "arguments": {"fast": true}}</tool_call><|observation|>'
    )
    calls = GLM5_NEXT_ADAPTER.parse_tool_calls(raw_multi, prefilled_open_think=True)
    assert len(calls) == 2
    assert calls[0].name == "lean_check"
    assert calls[0].valid_json is True and calls[0].complete is True
    assert calls[0].args == {"code": "theorem a : True := trivial", "timeout": 30}
    assert calls[1].name == "ping"
    assert calls[1].args == {"fast": True}

    single = glm5_patches.parse_glm5_tool_call("<tool_call>status_ping</tool_call>")
    assert single is not None and single.name == "status_ping" and single.args == {}

    # Unclosed <think> never emits tool calls; truncated <tool_call> reports complete=False
    assert (
        GLM5_NEXT_ADAPTER.parse_tool_calls(
            "still thinking <tool_call>lean_check<arg_key>code</arg_key><arg_value>x</arg_value></tool_call>",
            prefilled_open_think=True,
        )
        == []
    )
    trunc = GLM5_NEXT_ADAPTER.parse_tool_call(
        "ok</think><tool_call>lean_check<arg_key>code</arg_key><arg_value>partial"
    )
    assert trunc is not None and trunc.complete is False and trunc.name == "lean_check"

    # Blank/whitespace-only <arg_key> must be rejected as valid_json=False
    for blank_key_raw in (
        "</think><tool_call>lean_check<arg_key>   </arg_key><arg_value>val</arg_value></tool_call>",
        "<tool_call>lean_check<arg_key></arg_key><arg_value>val</arg_value></tool_call>",
    ):
        blank_calls = GLM5_NEXT_ADAPTER.parse_tool_calls(blank_key_raw)
        assert len(blank_calls) == 1
        assert blank_calls[0].valid_json is False
        assert blank_calls[0].complete is True
        assert blank_calls[0].args == {}
        assert blank_calls[0].parse_error is not None

    # format_tool_response matches GLM-5.3-Flash/chat_template.jinja
    obs_think = GLM5_NEXT_ADAPTER.format_tool_response(
        "lean_check", {"ok": True}, enable_thinking=True
    )
    assert obs_think == (
        '<|observation|><tool_response>\n{"ok": true}\n</tool_response>\n<|assistant|>\n<think>\n'
    )
    obs_err = GLM5_NEXT_ADAPTER.format_tool_response(
        "lean_check", "syntax error", is_error=True, image_count=1, enable_thinking=False
    )
    assert obs_err == (
        "<|observation|><tool_response>\n"
        "<|begin_of_image|><|image|><|end_of_image|>[tool_error:lean_check] syntax error\n"
        "</tool_response>\n<|assistant|>\n<think></think>\n"
    )

    # Turn-0 -> Turn-1 multi-turn roundtrip
    turn1_msgs = [
        *msgs,
        {
            "role": "assistant",
            "content": "<tool_call>lean_check<arg_key>code</arg_key><arg_value>x</arg_value></tool_call>",
        },
        {"role": "tool", "name": "lean_check", "content": "OK"},
    ]
    turn1_prompt = GLM5_NEXT_ADAPTER.render_chat_prompt(proc, turn1_msgs, tools=SAMPLE_TOOLS)
    assert "<tools>" in turn1_prompt
    assert "<|observation|><tool_response>\nOK\n</tool_response>" in turn1_prompt
    assert turn1_prompt.endswith("<|assistant|>\n<think>\n")


# ---------------------------------------------------------------------------
# 4. Inkling-2-Small Tool Parity (inkling.py + model_families.py)
# ---------------------------------------------------------------------------


def test_inkling2_tools_forwarding_and_turn0_turn1_parity():
    class _InklingNoToolsArgProcessor:
        """Simulates a template/processor whose signature does not accept tools directly."""

        def apply_chat_template(
            self,
            messages: list[dict[str, Any]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            reasoning_effort: float | str | None = None,
        ) -> str:
            assert tokenize is False
            eff = "0" if reasoning_effort == 0.0 else str(reasoning_effort or 0.9)
            out = f"<|message_system|><|content_text|>Thinking effort level: {eff}<|end_message|>"
            for m in messages:
                role = m["role"]
                if role == "assistant":
                    if m.get("tool_calls"):
                        tc = m["tool_calls"][0]["function"]
                        out += inkling.format_inkling_tool_call(
                            tc["name"], tc["arguments"], include_end_sampling=True
                        )
                    else:
                        out += f"<|message_model|><|content_text|>{m['content']}<|end_message|>"
                elif role == "tool":
                    out += inkling.format_inkling_tool_result(m.get("name", "tool"), m["content"])
                else:
                    out += f"<|message_{role}|><|content_text|>{m['content']}<|end_message|>"
            return out

    class _InklingNativeToolsProcessor:
        """Simulates Inkling-2-Small/chat_template.jinja accepting tools directly."""

        def apply_chat_template(
            self,
            messages: list[dict[str, Any]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            reasoning_effort: float | str | None = None,
            tools: list[dict[str, Any]] | None = None,
        ) -> str:
            assert tokenize is False
            eff = "0" if reasoning_effort == 0.0 else str(reasoning_effort or 0.9)
            out = f"<|message_system|><|content_text|>Thinking effort level: {eff}<|end_message|>"
            if tools:
                out += inkling.format_inkling_tool_declarations(tools)
            for m in messages:
                role = m["role"]
                if role == "assistant":
                    if m.get("tool_calls"):
                        tc = m["tool_calls"][0]["function"]
                        out += inkling.format_inkling_tool_call(
                            tc["name"], tc["arguments"], include_end_sampling=True
                        )
                    else:
                        out += f"<|message_model|><|content_text|>{m['content']}<|end_message|>"
                elif role == "tool":
                    out += inkling.format_inkling_tool_result(m.get("name", "tool"), m["content"])
                else:
                    out += f"<|message_{role}|><|content_text|>{m['content']}<|end_message|>"
            return out

    turn0_msgs = [
        {"role": "system", "content": "Solve in Lean 4."},
        {"role": "user", "content": "Prove True."},
    ]
    turn1_msgs = [
        *turn0_msgs,
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {
                        "name": "lean_check",
                        "arguments": {"code": "example : True := trivial"},
                    },
                }
            ],
        },
        {"role": "tool", "name": "lean_check", "content": "OK"},
    ]

    proc_fallback = _InklingNoToolsArgProcessor()
    proc_native = _InklingNativeToolsProcessor()

    for fam in (INKLING2_ADAPTER, INKLING2_LOOP_ADAPTER):
        # Turn 0 byte-for-byte parity between fallback injection, native template, and build_inkling_vllm_prompt
        p_fb = fam.render_chat_prompt(
            proc_fallback,
            turn0_msgs,
            reasoning_effort="0.2",
            raw_completion=True,
            tools=SAMPLE_TOOLS,
        )
        p_nat = fam.render_chat_prompt(
            proc_native, turn0_msgs, reasoning_effort="0.2", raw_completion=True, tools=SAMPLE_TOOLS
        )
        expected_t0 = inkling.build_inkling_vllm_prompt(
            "Prove True.",
            reasoning_effort="0.2",
            include_image=False,
            system_prompt="Solve in Lean 4.",
            tool_declarations=SAMPLE_TOOLS,
        )
        assert p_fb == p_nat == expected_t0
        assert p_nat.count("<|message_system|>tool_declare<|content_xml|>") == 1

        # Turn 1+ parity & SFT prefix invariance
        t1_fb = fam.render_chat_prompt(
            proc_fallback,
            turn1_msgs,
            reasoning_effort="0.2",
            raw_completion=True,
            tools=SAMPLE_TOOLS,
        )
        t1_nat = fam.render_chat_prompt(
            proc_native, turn1_msgs, reasoning_effort="0.2", raw_completion=True, tools=SAMPLE_TOOLS
        )
        assert t1_fb == t1_nat
        assert t1_nat.count("<|message_system|>tool_declare<|content_xml|>") == 1
        assert "<|message_tool|>lean_check<|content_text|>OK<|end_message|>" in t1_nat

        sft_p, sft_f = fam.render_sft_pair(
            proc_native,
            turn1_msgs,
            "QED",
            reasoning_effort="none",
            raw_completion=False,
            tools=SAMPLE_TOOLS,
        )
        assert sft_p.endswith("<|message_model|><|content_text|>")
        assert sft_f.startswith(sft_p)
        assert sft_f.count("<|message_system|>tool_declare<|content_xml|>") == 1

        # render_family_chat_prompt / render_family_sft_pair also forward tools
        rf_p = render_family_chat_prompt(
            fam.name,
            proc_native,
            turn0_msgs,
            reasoning_effort="0.2",
            raw_completion=True,
            tools=SAMPLE_TOOLS,
        )
        assert rf_p == expected_t0
        rs_p, rs_f = render_family_sft_pair(
            fam.name,
            proc_fallback,
            turn1_msgs,
            "QED",
            reasoning_effort="0.2",
            raw_completion=True,
            tools=SAMPLE_TOOLS,
        )
        assert rs_p == t1_fb and rs_f == t1_fb + "QED" + inkling.INKLING_END_SAMPLING_TOKEN


# ---------------------------------------------------------------------------
# 5. Wave 2 Cross-WP Integration Tests
# ---------------------------------------------------------------------------


def test_wave2_qwen4_pre_build_patch_wiring_and_lazy_import(monkeypatch):
    from nlop.node_lora import fsdp_loader

    probe = (
        "import sys\n"
        f"sys.path.insert(0, {str(SRC_ROOT)!r})\n"
        "import nlop\n"
        "import nlop.node_lora\n"
        "from nlop.node_lora import fsdp_loader\n"
        "assert callable(fsdp_loader.QWEN4_MOE_NODE_LOADER.pre_build_patch)\n"
        "assert 'nlop.node_lora.qwen4_patches' not in sys.modules\n"
        "forbidden = {'torch', 'transformers', 'peft', 'vllm', 'numpy', 'PIL', 'safetensors'}\n"
        "loaded = forbidden & set(sys.modules)\n"
        "assert not loaded, f'Unexpected heavy imports: {loaded}'\n"
        "print('WAVE2_LAZY_OK')\n"
    )
    out = subprocess.check_output([sys.executable, "-c", probe], text=True)
    assert out.strip().endswith("WAVE2_LAZY_OK")

    pytest.importorskip("torch")
    attn_cls = _build_eager_qwen4_qsa_attention_class()
    fake_mod = types.ModuleType("transformers.models.qwen4_moe.modeling_qwen4_moe")
    fake_mod.Qwen4MoeTextAttention = attn_cls  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers.models.qwen4_moe.modeling_qwen4_moe", fake_mod)

    spec = fsdp_loader.get_node_loader_spec("qwen4_moe")
    assert spec.pre_build_patch is not None
    assert spec.pre_build_patch() is True
    assert getattr(attn_cls.forward, "_is_qwen4_tiled_qsa_forward", False) is True

    inst = attn_cls(hidden_size=32, num_heads=4, num_kv_heads=2, head_dim=8)
    assert spec.pre_build_patch(model=inst) is True
    assert getattr(inst.forward, "_is_qwen4_tiled_qsa_forward", False) is True


def test_wave2_fsdp_grpo_sft_tools_forwarding_glm5_inkling_qwen35_qwen4():
    from nlop.model_families import QWEN4_MOE_ADAPTER, QWEN35_ADAPTER
    from nlop.node_lora import fsdp_grpo, fsdp_loader, fsdp_sft, vllm_rust_client

    # Verify qwen3_5 LoRA preset & NODE_LOADER_SPECS parity
    assert fsdp_loader.NODE_LOADER_SPECS["qwen3_5"] is fsdp_loader.QWEN35_NODE_LOADER
    assert set(vllm_rust_client.QWEN35_VLLM_LORA_TARGET_MODULES) == {
        s.rsplit(".", 1)[-1] for s in inkling.QWEN35_ATTN_GDN_SUFFIXES
    }
    assert QWEN35_ADAPTER.default_lora_preset == "qwen35-attn-gdn"

    class _MockTok:
        def __call__(self, text: Any, **_kwargs: Any) -> dict[str, Any]:
            import torch

            if isinstance(text, list):
                ids = [[10 + (ord(c) % 60) for c in t] or [10] for t in text]
                return {
                    "input_ids": torch.tensor(ids, dtype=torch.long),
                    "attention_mask": torch.ones((len(ids), len(ids[0])), dtype=torch.long),
                }
            ids = [10 + (ord(c) % 60) for c in str(text)] or [10]
            return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    class _RecordingChatProc:
        def __init__(self, *, is_inkling: bool = False) -> None:
            self.tokenizer = _MockTok()
            self.is_inkling = is_inkling
            self.calls: list[dict[str, Any]] = []

        def apply_chat_template(
            self,
            messages: list[dict[str, Any]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = False,
            reasoning_effort: Any = None,
            clear_thinking: bool | None = None,
            enable_thinking: bool | None = None,
            tools: list[dict[str, Any]] | None = None,
        ) -> str:
            assert tokenize is False
            self.calls.append(
                {
                    "messages": messages,
                    "add_generation_prompt": add_generation_prompt,
                    "reasoning_effort": reasoning_effort,
                    "clear_thinking": clear_thinking,
                    "enable_thinking": enable_thinking,
                    "tools": tools,
                }
            )
            if self.is_inkling:
                eff = str(reasoning_effort or "0.2")
                out = (
                    f"<|message_system|><|content_text|>Thinking effort level: {eff}<|end_message|>"
                )
                if tools:
                    out += inkling.format_inkling_tool_declarations(tools)
                for m in messages:
                    out += f"<|message_{m['role']}|><|content_text|>{m['content']}<|end_message|>"
                return out
            t_tag = f"<tools>{json.dumps(tools, sort_keys=True)}</tools>" if tools else ""
            body = "".join(f"<{m['role']}>{m['content']}" for m in messages)
            suffix = "<assistant><think>" if add_generation_prompt else "<eos>"
            return f"{t_tag}{body}{suffix}"

        def __call__(self, **kwargs: Any) -> dict[str, Any]:
            return self.tokenizer(kwargs["text"])

    for fam in (GLM5_NEXT_ADAPTER, INKLING2_ADAPTER, QWEN4_MOE_ADAPTER, QWEN35_ADAPTER):
        proc = _RecordingChatProc(is_inkling=fam.is_inkling)
        prompt_str, _pre_open, _pre_txt = fsdp_grpo._render_node_grpo_prompt_and_flags(
            fam,
            proc,
            "Prove trivial.",
            reasoning_effort="low" if not fam.is_inkling else "0.2",
            enable_thinking=True,
            system_prompt="Use lean_check.",
            tool_declarations=SAMPLE_TOOLS,
        )
        assert proc.calls[-1]["tools"] is not None
        assert "lean_check" in prompt_str

    # fsdp_sft forwards tools to render_glm5_sft_pair for glm5_next
    glm_proc = _RecordingChatProc(is_inkling=False)
    row = {
        "id": "glm_tool_sft_1",
        "prompt": "Prove True.",
        "target": "<think>trivial</think>done",
        "tools": SAMPLE_TOOLS,
    }
    encoded = fsdp_sft.encode_node_sft_example(
        row,
        glm_proc,
        vision=False,
        max_length=512,
        family=GLM5_NEXT_ADAPTER,
        reasoning_effort="low",
    )
    assert encoded["tokens"] > 0
    assert len(glm_proc.calls) == 2
    assert all(
        c["tools"] is not None and "lean_check" in json.dumps(c["tools"]) for c in glm_proc.calls
    )


@pytest.mark.parametrize("per_rollout_async", [False, True])
def test_wave2_fsdp_grpo_reward_server_sessions_and_multicall_parity(
    tmp_path: Path, per_rollout_async: bool
):
    import threading

    from nlop.rewards.client import RewardHTTPClient
    from nlop.rewards.protocol import ControlProbe, RewardCandidateResult, RewardSessionError
    from nlop.rewards.server import RewardServer
    from nlop.rl_lora import vllm_train
    from nlop.rl_lora.vllm_train import ToolHTTPClient

    tiny_png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aN3kAAAAASUVORK5CYII="
    opened_sids: list[str] = []
    closed_sids: list[str] = []
    seen_tool_calls: list[tuple[str, str | None]] = []
    lock = threading.Lock()

    def _open_fn(
        session_id: str, task_id: str | None = None, metadata: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        del task_id, metadata
        with lock:
            opened_sids.append(session_id)
        return {"calls": 0}

    def _close_fn(session_id: str, state: dict[str, Any] | None = None) -> None:
        del state
        with lock:
            closed_sids.append(session_id)

    def _tool_exec(
        tool_name: str,
        args: dict[str, Any],
        task_id: str,
        turn: int,
        session_id: str | None = None,
        session_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        del args, task_id, turn
        with lock:
            seen_tool_calls.append((tool_name, session_id))
        if session_state is not None:
            session_state["calls"] = int(session_state.get("calls", 0)) + 1
        out: dict[str, Any] = {"ok": True, "output": f"{tool_name}-ok", "done": False}
        if tool_name == "render_obs":
            out["feedback_image"] = f"data:image/png;base64,{tiny_png_b64}"
        return out

    def _scorer(cand: Any) -> RewardCandidateResult:
        ok = "done" in cand.completion or "good" in cand.completion
        return RewardCandidateResult(
            candidate_id=cand.candidate_id,
            reward=1.0 if ok else 0.0,
            passed=ok,
            status="ok" if ok else "wrong",
        )

    controls = (
        ControlProbe(
            name="pos",
            completion="good",
            expect_passed=True,
            exact_reward=1.0,
            expected_status="ok",
        ),
        ControlProbe(
            name="neg",
            completion="bad",
            expect_passed=False,
            exact_reward=0.0,
            expected_status="wrong",
        ),
    )

    with RewardServer(
        _scorer,
        controls=controls,
        tool_executor=_tool_exec,
        open_session_fn=_open_fn,
        close_session_fn=_close_fn,
        auto_register_sessions=False,
        control_cache_ttl_seconds=60.0,
    ) as srv:
        host, port = srv.start()
        base_url = f"http://{host}:{port}"
        tool_client = ToolHTTPClient(base_url, timeout=5.0)
        reward_client = RewardHTTPClient(base_url, timeout_seconds=5.0)

        for fam_name, fam_adapter, multi_raw in (
            (
                "glm5_next",
                GLM5_NEXT_ADAPTER,
                "Check two tools.</think>\n"
                "<tool_call>lean_check<arg_key>code</arg_key><arg_value>trivial</arg_value></tool_call>\n"
                "<tool_call>render_obs<arg_key>id</arg_key><arg_value>1</arg_value></tool_call>",
            ),
            (
                "inkling2",
                INKLING2_ADAPTER,
                inkling.format_inkling_tool_call(
                    "lean_check",
                    {"code": "trivial"},
                    thinking="plan",
                    include_end_sampling=False,
                )
                + inkling.format_inkling_tool_call(
                    "render_obs",
                    {"id": 1},
                    include_end_sampling=True,
                ),
            ),
        ):
            seen_cont_messages: list[list[dict[str, Any]]] = []

            class _FakeVLLM:
                def __init__(self, raw_turn0: str) -> None:
                    self.raw_turn0 = raw_turn0

                def generate_task(self, task: dict[str, Any], **_kw: Any) -> dict[str, Any]:
                    return self.generate_batch([task], **_kw)["tasks"][0]

                def generate_batch(self, tasks: list[dict[str, Any]], **kw: Any) -> dict[str, Any]:
                    g_sz = int(kw.get("group_size", 1))
                    out_tasks = []
                    for t in tasks:
                        if "messages" in t:
                            seen_cont_messages.append(list(t["messages"]))
                        is_cont = ("messages" in t) or ("prompt_token_ids" in t)
                        pids = t.get("expected_prompt_token_ids") or [1, 2, 3]
                        toks = [30, 31, 32]
                        cands = []
                        for ci in range(g_sz):
                            if is_cont:
                                is_win = "-c0" in str(t["task_id"])
                                if fam_name == "glm5_next":
                                    raw = "solved</think>done" if is_win else "solved</think>wrong"
                                else:
                                    word = "done" if is_win else "wrong"
                                    raw = (
                                        f"<|message_model|><|content_text|>{word}"
                                        "<|end_message|><|content_model_end_sampling|>"
                                    )
                            else:
                                raw = self.raw_turn0
                            cands.append(
                                {
                                    "candidate_id": f"{t['task_id']}-c{ci}",
                                    "token_ids": toks,
                                    "old_logprobs": [-0.2] * len(toks),
                                    "raw_text": raw,
                                    "finish_reason": "stop",
                                    "truncated": False,
                                }
                            )
                        out_tasks.append(
                            {
                                "task_id": t["task_id"],
                                "prompt_token_ids": list(pids),
                                "candidates": cands,
                                "elapsed_seconds": 0.01,
                                "completion_tokens": len(toks) * g_sz,
                            }
                        )
                    return {
                        "tasks": out_tasks,
                        "elapsed_seconds": 0.01,
                        "total_completion_tokens": 3 * g_sz * len(out_tasks),
                        "throughput_tok_per_s": 300.0,
                    }

            from nlop.node_lora import fsdp_grpo

            step_prompts = [
                {
                    "id": f"task_{fam_name}",
                    "prompt_text": "Solve with tools.",
                    "vllm_prompt": "Solve with tools.",
                    "prompt_ids": [1, 2, 3],
                    "prefilled_open": (fam_name == "glm5_next"),
                    "prefilled_text": False,
                    "tool_declarations": SAMPLE_TOOLS,
                    "metadata": None,
                }
            ]
            resp = fsdp_grpo.run_node_multiturn_rollout_step(
                vllm_client=_FakeVLLM(multi_raw),
                tool_executor=tool_client,
                tokenize_fn=lambda s: [50 + (i % 20) for i in range(max(1, min(6, len(s))))],
                encode_tool_obs_fn=lambda s, imgs: [60, 61, 62][: max(1, len(imgs) + 1)],
                step_prompts=step_prompts,
                adapter_name=None,
                group_size=2,
                policy_version=0,
                global_step=1,
                max_tokens=32,
                max_length=512,
                temperature=1.0,
                top_p=1.0,
                top_k=-1,
                reasoning_effort="low" if fam_name == "glm5_next" else "0.2",
                stop_token_ids=fam_adapter.stop_token_ids,
                return_routed_experts=False,
                step_ipc_dir=tmp_path / f"ipc_{fam_name}_{per_rollout_async}",
                max_concurrency=2,
                seed=11,
                max_turns=3,
                family=fam_adapter,
                enable_thinking=True,
                per_rollout_async=per_rollout_async,
            )

            cand = resp["tasks"][0]["candidates"][0]
            assert cand["tool_calls_executed"] == 2
            assert cand["num_turns"] == 2
            assert seen_cont_messages, f"Expected multimodal continuation messages for {fam_name}"
            cont_msgs = seen_cont_messages[0]
            asst_msgs = [m for m in cont_msgs if m.get("role") == "assistant"]
            tool_msgs = [m for m in cont_msgs if m.get("role") == "tool"]
            assert len(asst_msgs) == 1
            assert len(asst_msgs[0].get("tool_calls") or []) == 2
            assert [tc["function"]["name"] for tc in asst_msgs[0]["tool_calls"]] == [
                "lean_check",
                "render_obs",
            ]
            assert len(tool_msgs) == 2
            assert all(m.get("tool_call_id") for m in tool_msgs)

            # All sessions closed cleanly before /score; zero leaked sessions
            assert srv.active_session_count == 0
            assert len(opened_sids) == len(closed_sids)

            # /score via _collect_valid_step_items (stateless) succeeds cleanly
            packed = vllm_train._collect_valid_step_items(
                step_prompts=step_prompts,
                vllm_tasks=resp["tasks"],
                reward_backend=reward_client,
                global_step=1,
                policy_version=0,
                advantage_norm="dr_grpo",
                on_control_fault="abort",
                max_consecutive_control_faults=2,
                identity_box={"evaluator_identity": None},
                consecutive_control_faults=0,
                family=fam_adapter,
                enable_thinking=True,
            )
            assert len(packed["valid_items"]) == 2
            assert packed["nonzero_var_groups"] == 1

            # Closed session_id MUST NOT resurrect on /score (410 Gone)!
            last_sid = closed_sids[-1]
            with pytest.raises(RewardSessionError) as exc_closed:
                reward_client.score_batch(
                    [{"candidate_id": "probe", "completion": "done"}],
                    session_id=last_sid,
                )
            assert exc_closed.value.http_status == 410

        assert all(sid is not None for _name, sid in seen_tool_calls)
        assert srv.active_session_count == 0
        assert set(opened_sids) == set(closed_sids)


@pytest.mark.parametrize("use_initial_state,output_final_state", [(False, False), (True, True)])
def test_chunk_gated_delta_rule_block_checkpointed_forward_backward_parity(
    use_initial_state: bool,
    output_final_state: bool,
):
    torch = pytest.importorskip("torch")
    qwen35_mod = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    from nlop.node_lora.qwen4_patches import chunk_gated_delta_rule_block_checkpointed

    orig_fn = qwen35_mod.torch_chunk_gated_delta_rule
    orig_fn = getattr(orig_fn, "_nlop_orig_fn", orig_fn)

    torch.manual_seed(42)
    batch_size, seqlen, num_heads, k_dim, v_dim = 2, 250, 4, 8, 12
    q0 = torch.randn(batch_size, seqlen, num_heads, k_dim, dtype=torch.float32)
    k0 = torch.randn(batch_size, seqlen, num_heads, k_dim, dtype=torch.float32)
    v0 = torch.randn(batch_size, seqlen, num_heads, v_dim, dtype=torch.float32)
    g0 = -torch.rand(batch_size, seqlen, num_heads, dtype=torch.float32) * 0.5
    b0 = torch.sigmoid(torch.randn(batch_size, seqlen, num_heads, dtype=torch.float32))
    s0 = (
        torch.randn(batch_size, num_heads, k_dim, v_dim, dtype=torch.float32)
        if use_initial_state
        else None
    )

    q_ref = q0.clone().requires_grad_(True)
    k_ref = k0.clone().requires_grad_(True)
    v_ref = v0.clone().requires_grad_(True)
    g_ref = g0.clone().requires_grad_(True)
    b_ref = b0.clone().requires_grad_(True)
    s_ref = s0.clone().requires_grad_(True) if s0 is not None else None

    out_ref, state_ref = orig_fn(
        q_ref,
        k_ref,
        v_ref,
        g=g_ref,
        beta=b_ref,
        chunk_size=64,
        initial_state=s_ref,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=True,
    )
    loss_ref = (out_ref**2).mean()
    if state_ref is not None:
        loss_ref = loss_ref + 0.1 * (state_ref**2).mean()
    loss_ref.backward()

    q_blk = q0.clone().requires_grad_(True)
    k_blk = k0.clone().requires_grad_(True)
    v_blk = v0.clone().requires_grad_(True)
    g_blk = g0.clone().requires_grad_(True)
    b_blk = b0.clone().requires_grad_(True)
    s_blk = s0.clone().requires_grad_(True) if s0 is not None else None

    out_blk, state_blk = chunk_gated_delta_rule_block_checkpointed(
        orig_fn,
        q_blk,
        k_blk,
        v_blk,
        g=g_blk,
        beta=b_blk,
        chunk_size=64,
        initial_state=s_blk,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=True,
        block_chunks=2,
    )
    loss_blk = (out_blk**2).mean()
    if state_blk is not None:
        loss_blk = loss_blk + 0.1 * (state_blk**2).mean()
    loss_blk.backward()

    assert torch.allclose(out_blk, out_ref, atol=1e-5, rtol=1e-5)
    if output_final_state:
        assert state_blk is not None and state_ref is not None
        assert torch.allclose(state_blk, state_ref, atol=1e-5, rtol=1e-5)
    else:
        assert state_blk is None and state_ref is None

    for name, blk_t, ref_t in (
        ("q", q_blk, q_ref),
        ("k", k_blk, k_ref),
        ("v", v_blk, v_ref),
        ("g", g_blk, g_ref),
        ("beta", b_blk, b_ref),
    ):
        assert blk_t.grad is not None and ref_t.grad is not None, f"missing grad for {name}"
        assert torch.allclose(blk_t.grad, ref_t.grad, atol=1e-5, rtol=1e-5), f"grad mismatch {name}"
    if s0 is not None:
        assert s_blk is not None and s_ref is not None
        assert s_blk.grad is not None and s_ref.grad is not None
        assert torch.allclose(s_blk.grad, s_ref.grad, atol=1e-5, rtol=1e-5)


def test_patch_qwen_chunk_gated_delta_rule_idempotency_and_fla_guard(monkeypatch):
    import importlib.util

    torch = pytest.importorskip("torch")
    qwen35_mod = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    from nlop.node_lora.qwen4_patches import patch_qwen_chunk_gated_delta_rule

    orig_fn = getattr(
        qwen35_mod.torch_chunk_gated_delta_rule,
        "_nlop_orig_fn",
        qwen35_mod.torch_chunk_gated_delta_rule,
    )

    _orig_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, package=None: None if name == "fla" else _orig_find_spec(name, package),
    )

    fake_mod = types.ModuleType("transformers.models.qwen3_5.modeling_qwen3_5_fake")
    fake_mod.torch_chunk_gated_delta_rule = orig_fn  # type: ignore[attr-defined]

    assert patch_qwen_chunk_gated_delta_rule(block_chunks=2, target_modules=[fake_mod]) is True
    wrapped = fake_mod.torch_chunk_gated_delta_rule
    assert getattr(wrapped, "_nlop_chunk_gdr_patched", False) is True
    assert getattr(wrapped, "_nlop_orig_fn", None) is orig_fn
    assert getattr(wrapped, "_nlop_chunk_gdr_block_chunks", None) == 2

    # Idempotent re-patch keeps identical wrapper
    assert patch_qwen_chunk_gated_delta_rule(block_chunks=2, target_modules=[fake_mod]) is True
    assert fake_mod.torch_chunk_gated_delta_rule is wrapped

    torch.manual_seed(7)
    q = torch.randn(1, 160, 2, 8, requires_grad=True)
    k = torch.randn(1, 160, 2, 8, requires_grad=True)
    v = torch.randn(1, 160, 2, 8, requires_grad=True)
    g = -torch.rand(1, 160, 2, requires_grad=True) * 0.25
    beta = torch.sigmoid(torch.randn(1, 160, 2, requires_grad=True))

    out_wrapped, _ = wrapped(q, k, v, g=g, beta=beta, chunk_size=64, use_qk_l2norm_in_kernel=True)
    with torch.no_grad():
        out_ref, _ = orig_fn(q, k, v, g=g, beta=beta, chunk_size=64, use_qk_l2norm_in_kernel=True)
    assert torch.allclose(out_wrapped, out_ref, atol=1e-5, rtol=1e-5)

    # Simulate an active hub kernel closure (is_new_implementation=True): skipped unless force=True
    def _make_hub_fn(is_new_implementation: bool):
        def _hub_fn(*args, **kwargs):
            return (
                orig_fn(*args, **kwargs) if not is_new_implementation else orig_fn(*args, **kwargs)
            )

        return _hub_fn

    hub_mod = types.ModuleType("transformers.models.qwen4_moe.modeling_qwen4_fake_hub")
    hub_fn = _make_hub_fn(True)
    hub_mod.torch_chunk_gated_delta_rule = hub_fn  # type: ignore[attr-defined]
    assert patch_qwen_chunk_gated_delta_rule(block_chunks=2, target_modules=[hub_mod]) is False
    assert hub_mod.torch_chunk_gated_delta_rule is hub_fn
    assert (
        patch_qwen_chunk_gated_delta_rule(block_chunks=2, target_modules=[hub_mod], force=True)
        is True
    )
    assert getattr(hub_mod.torch_chunk_gated_delta_rule, "_nlop_chunk_gdr_patched", False) is True


def test_wave2_qwen35_and_qwen4_chunk_gdr_pre_build_patch_wiring(monkeypatch):
    import importlib.util

    from nlop.node_lora import fsdp_loader

    torch = pytest.importorskip("torch")
    qwen35_mod = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    _orig_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, package=None: None if name == "fla" else _orig_find_spec(name, package),
    )

    orig_fn = getattr(
        qwen35_mod.torch_chunk_gated_delta_rule,
        "_nlop_orig_fn",
        qwen35_mod.torch_chunk_gated_delta_rule,
    )

    def _fresh_gdr(*args, **kwargs):
        return orig_fn(*args, **kwargs)

    fake_q35 = types.ModuleType("transformers.models.qwen3_5.modeling_qwen3_5")
    fake_q35.torch_chunk_gated_delta_rule = _fresh_gdr  # type: ignore[attr-defined]
    fake_q4 = types.ModuleType("transformers.models.qwen4_moe.modeling_qwen4_moe")
    fake_q4.Qwen4MoeTextAttention = _build_eager_qwen4_qsa_attention_class()  # type: ignore[attr-defined]
    fake_q4.torch_chunk_gated_delta_rule = _fresh_gdr  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "transformers.models.qwen3_5.modeling_qwen3_5", fake_q35)
    monkeypatch.setitem(sys.modules, "transformers.models.qwen4_moe.modeling_qwen4_moe", fake_q4)

    spec_q35 = fsdp_loader.get_node_loader_spec("qwen3_5")
    spec_q35_text = fsdp_loader.get_node_loader_spec("qwen3_5_text")
    spec_q4 = fsdp_loader.get_node_loader_spec("qwen4_moe")
    assert spec_q35.pre_build_patch is not None
    assert spec_q35_text.pre_build_patch is spec_q35.pre_build_patch
    assert spec_q4.pre_build_patch is not None

    assert spec_q35.pre_build_patch() is True
    assert spec_q35.pre_build_patch(model=torch.nn.Linear(4, 4)) is True
    assert spec_q4.pre_build_patch() is True

    assert getattr(fake_q35.torch_chunk_gated_delta_rule, "_nlop_chunk_gdr_patched", False) is True
    assert getattr(fake_q4.torch_chunk_gated_delta_rule, "_nlop_chunk_gdr_patched", False) is True
