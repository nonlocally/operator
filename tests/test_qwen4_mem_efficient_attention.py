"""Rigorous forward/backward parity and isolation tests for Qwen4 Q-tiled QSA Attention + Indexer."""

from __future__ import annotations

import math
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"


def _build_reference_qwen4_modules():
    """Construct faithful reference HF Qwen4 QSA classes matching ``modeling_qwen4_moe.py``."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    import torch.nn.functional as F

    call_log: dict[str, int] = {
        "build_attention_mask_from_topk": 0,
        "eager_attention_forward": 0,
        "orig_attn_forward": 0,
        "orig_indexer_forward": 0,
        "vision_attn_forward": 0,
    }

    def create_compression_mask(
        batch_size: int,
        seq_length: int,
        attention_mask: torch.Tensor | None = None,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        positions = torch.arange(-seq_length, 1, device=device) + seq_length
        if attention_mask is None:
            return positions.expand(batch_size, -1).contiguous()
        prefix = F.pad(attention_mask.to(device=device).cumsum(-1, dtype=torch.long), (1, 0))
        return torch.where(positions < 0, positions, prefix.index_select(1, positions.clamp_min(0)))

    def create_varlen_compression_mask(
        seq_length: int,
        cu_seq_lens_q: torch.Tensor,
        group_size: int,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        cu_seq_lens_q = cu_seq_lens_q.to(device=device, dtype=torch.long)
        lengths = cu_seq_lens_q.diff()
        offsets = F.pad((lengths // group_size + 1).cumsum(0), (1, 0)) * group_size - cu_seq_lens_q
        positions = torch.arange(seq_length, device=device)
        sequence_ids = torch.searchsorted(cu_seq_lens_q[1:], positions, right=True)
        counts = positions + offsets[sequence_ids] + 1
        capacity = (cu_seq_lens_q.numel() - 2) * group_size
        return torch.cat((torch.arange(-capacity, 1, device=device), counts))

    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def apply_rotary_pos_emb(
        q: torch.Tensor,
        k: torch.Tensor | None = None,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
        unsqueeze_dim: int = 1,
    ):
        assert cos is not None and sin is not None
        cos_u = cos.unsqueeze(unsqueeze_dim)
        sin_u = sin.unsqueeze(unsqueeze_dim)
        rotary_dim = cos_u.shape[-1]
        q_rope, q_nope = q[..., :rotary_dim], q[..., rotary_dim:]
        q_rope = (q_rope * cos_u) + (rotate_half(q_rope) * sin_u)
        q_rot = torch.cat([q_rope, q_nope], dim=-1)
        if k is not None:
            k_rope, k_nope = k[..., :rotary_dim], k[..., rotary_dim:]
            k_rope = (k_rope * cos_u) + (rotate_half(k_rope) * sin_u)
            k_rot = torch.cat([k_rope, k_nope], dim=-1)
            return q_rot, k_rot
        return q_rot

    def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
        batch, num_kv_heads, slen, head_dim = hidden_states.shape
        if n_rep == 1:
            return hidden_states
        expanded = hidden_states[:, :, None, :, :].expand(
            batch, num_kv_heads, n_rep, slen, head_dim
        )
        return expanded.reshape(batch, num_kv_heads * n_rep, slen, head_dim)

    def select_topk_indices(scores: torch.Tensor, budget: int) -> torch.Tensor:
        k = min(budget, scores.shape[-1])
        top_scores, indices = scores.topk(k, dim=-1)
        return indices.masked_fill(top_scores == float("-inf"), -1)

    def prepare_compression_groups(
        states: torch.Tensor,
        attention_mask: torch.Tensor,
        group_size: int,
        tail: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
        tail_out = groups[batch_indices, new_groups.squeeze(1)]
        return groups[:, :-1], tail_out

    def select_compression_indices(
        scores: torch.Tensor,
        attention_mask: torch.Tensor,
        budget: int,
        group_size: int,
        include_tail: bool = True,
    ) -> torch.Tensor:
        attention_mask = torch.atleast_2d(attention_mask)
        counts = attention_mask[:, -(scores.shape[-2] + 1) :, None]
        increments = counts.diff(dim=1)
        query_counts = counts[:, 1:].masked_fill(increments == 0, 0)
        sequence_starts = torch.where(increments > 1, query_counts - 1, 0).cummax(dim=1)[0]
        first_group = sequence_starts // group_size
        complete_groups = query_counts // group_size
        candidates = torch.arange(scores.shape[-1], device=scores.device)
        invalid = (candidates < first_group) | (candidates >= complete_groups)
        scores = scores.masked_fill(invalid, float("-inf"))
        group_budget = budget // group_size
        groups = select_topk_indices(scores, group_budget)
        offsets = torch.arange(group_size, device=scores.device)
        indices = (groups[..., None] * group_size + offsets).flatten(-2).clamp_min(-1)
        if indices.shape[-1] < budget:
            indices = F.pad(indices, (0, budget - indices.shape[-1]), value=-1)
        if include_tail:
            tail = complete_groups * group_size + offsets[:-1]
            indices = torch.cat((indices, tail.masked_fill(tail >= query_counts, -1)), dim=-1)
        return (
            torch.searchsorted(
                attention_mask, indices.flatten(1), right=True, out_int32=True
            ).reshape_as(indices)
            - 1
            + attention_mask[0, 0]
        )

    def build_selection_mask(topk_indices: torch.Tensor, kv_length: int) -> torch.Tensor:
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

    def build_attention_mask_from_topk(
        config: Any,
        topk_indices: torch.Tensor,
        query_states: torch.Tensor,
        kv_length: int,
    ) -> torch.Tensor:
        call_log["build_attention_mask_from_topk"] += 1
        mask = build_selection_mask(topk_indices, kv_length)
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)
        if config._attn_implementation == "sdpa":
            return mask
        min_dtype = torch.finfo(query_states.dtype).min
        return torch.where(
            mask,
            torch.full((), 0.0, device=query_states.device, dtype=query_states.dtype),
            min_dtype,
        )

    def eager_attention_forward(
        module: nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        scaling: float,
        dropout: float = 0.0,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        call_log["eager_attention_forward"] += 1
        key_states = repeat_kv(key, module.num_key_value_groups)
        value_states = repeat_kv(value, module.num_key_value_groups)
        attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
        attn_weights = F.dropout(attn_weights, p=dropout, training=module.training)
        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous()
        return attn_output, attn_weights

    class RefRMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.zeros(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
            return (out * (1.0 + self.weight.float())).to(x.dtype)

    class Qwen4MoeTextQSAIndexer(nn.Module):
        def __init__(self, config: Any, layer_idx: int = 0) -> None:
            super().__init__()
            self.layer_idx = layer_idx
            self.index_n_heads = config.indexer_n_heads
            self.index_kv_heads = config.indexer_kv_heads
            self.index_head_dim = config.indexer_head_dim
            self.token_budget = config.indexer_budget
            self.compress_ratio = config.indexer_compress_ratio
            self.index_qk_proj = nn.Linear(
                config.hidden_size,
                (self.index_n_heads + self.index_kv_heads) * self.index_head_dim,
                bias=False,
            )
            self.q_layernorm = RefRMSNorm(self.index_head_dim, eps=config.rms_norm_eps)
            self.k_layernorm = RefRMSNorm(self.index_head_dim, eps=config.rms_norm_eps)

        def forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
            attention_mask: torch.Tensor,
            cache: Any | None = None,
            **kwargs: Any,
        ) -> torch.Tensor:
            call_log["orig_indexer_forward"] += 1
            batch_size, seq_length, _ = hidden_states.shape
            hidden_shape = (batch_size, seq_length, -1, self.index_head_dim)
            group_size = self.compress_ratio
            tail = cache.get_compression_tail(self.layer_idx) if cache is not None else None
            cos, sin = position_embeddings
            qk = self.index_qk_proj(hidden_states)
            q, k = torch.split(
                qk,
                [
                    self.index_n_heads * self.index_head_dim,
                    self.index_kv_heads * self.index_head_dim,
                ],
                dim=-1,
            )
            q = self.q_layernorm(q.reshape(*hidden_shape))
            q = apply_rotary_pos_emb(q, cos=cos, sin=sin, unsqueeze_dim=2)
            k = k.reshape(*hidden_shape).squeeze(2)
            rope_dim = cos.shape[-1]
            states = torch.cat(
                (k, cos.expand(batch_size, -1, -1), sin.expand(batch_size, -1, -1)), dim=-1
            )
            groups, tail = prepare_compression_groups(
                states, attention_mask, group_size=group_size, tail=tail
            )
            keys, cos_groups, sin_groups = groups.split(
                [self.index_head_dim, rope_dim, rope_dim], dim=-1
            )
            k = self.k_layernorm(keys.float().mean(dim=2).to(k.dtype))
            k = apply_rotary_pos_emb(
                k.unsqueeze(2), cos=cos_groups[:, :, 0], sin=sin_groups[:, :, 0], unsqueeze_dim=2
            ).squeeze(2)
            if cache is not None:
                k = cache.update_compressed_states(
                    k,
                    self.layer_idx,
                    attention_mask,
                    seq_length,
                    group_size=group_size,
                    tail=tail,
                    groups=groups,
                )
            scores = torch.matmul(q.float(), k.transpose(-1, -2).float().unsqueeze(1))
            scores = scores.relu().sum(dim=-2) / math.sqrt(self.index_head_dim)
            return select_compression_indices(
                scores, attention_mask, self.token_budget, group_size=group_size
            )

    class Qwen4MoeTextAttention(nn.Module):
        def __init__(self, config: Any, layer_idx: int = 0) -> None:
            super().__init__()
            self.config = config
            self.layer_idx = layer_idx
            self.head_dim = config.head_dim
            self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
            self.scaling = self.head_dim**-0.5
            self.attention_dropout = config.attention_dropout
            self.is_causal = True
            self.q_proj = nn.Linear(
                config.hidden_size, config.num_attention_heads * self.head_dim * 2, bias=False
            )
            self.k_proj = nn.Linear(
                config.hidden_size, config.num_key_value_heads * self.head_dim, bias=False
            )
            self.v_proj = nn.Linear(
                config.hidden_size, config.num_key_value_heads * self.head_dim, bias=False
            )
            self.o_proj = nn.Linear(
                config.num_attention_heads * self.head_dim, config.hidden_size, bias=False
            )
            self.q_norm = RefRMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.k_norm = RefRMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.indexer = Qwen4MoeTextQSAIndexer(config, layer_idx)

        def forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
            attention_mask: torch.Tensor | None = None,
            cache: Any | None = None,
            **kwargs: Any,
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            call_log["orig_attn_forward"] += 1
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, self.head_dim)
            query_states, gate = torch.chunk(
                self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
            )
            gate = gate.reshape(*input_shape, -1)
            query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
            key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            cos, sin = position_embeddings
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
            if cache is not None:
                key_states, value_states = cache.update(
                    key_states, value_states, self.layer_idx, kwargs=kwargs
                )
            topk_indices = self.indexer(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cache=cache,
                **kwargs,
            )
            attn_mask = build_attention_mask_from_topk(
                self.config,
                topk_indices=topk_indices,
                query_states=query_states,
                kv_length=key_states.shape[-2],
            )
            attn_output, attn_weights = eager_attention_forward(
                self,
                query_states,
                key_states,
                value_states,
                attn_mask,
                dropout=0.0 if not self.training else self.attention_dropout,
                scaling=self.scaling,
            )
            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            attn_output = attn_output * torch.sigmoid(gate)
            attn_output = self.o_proj(attn_output)
            return attn_output, attn_weights

    class Qwen4MoeVisionAttention(nn.Module):
        def __init__(self, dim: int = 16) -> None:
            super().__init__()
            self.proj = nn.Linear(dim, dim, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            call_log["vision_attn_forward"] += 1
            return self.proj(x)

    return SimpleNamespace(
        Qwen4MoeTextQSAIndexer=Qwen4MoeTextQSAIndexer,
        Qwen4MoeTextAttention=Qwen4MoeTextAttention,
        Qwen4MoeVisionAttention=Qwen4MoeVisionAttention,
        create_compression_mask=create_compression_mask,
        create_varlen_compression_mask=create_varlen_compression_mask,
        eager_attention_forward=eager_attention_forward,
        call_log=call_log,
    )


def _make_config(*, attn_impl: str = "eager", budget: int = 12, compress_ratio: int = 4):
    return SimpleNamespace(
        hidden_size=64,
        num_attention_heads=16,
        num_key_value_heads=2,  # Exact GQA ratio 8 (H=16, KV=2) matching Qwen4-35B-A3B
        head_dim=16,
        attention_dropout=0.0,
        rms_norm_eps=1e-6,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=16,
        indexer_budget=budget,
        indexer_compress_ratio=compress_ratio,
        _attn_implementation=attn_impl,
    )


def _make_rope(batch: int, seq_len: int, rotary_dim: int, dtype: Any, seed: int = 0):
    import torch

    g = torch.Generator().manual_seed(seed)
    angles = torch.randn(batch, seq_len, rotary_dim, generator=g, dtype=torch.float32) * 0.5
    return angles.cos().to(dtype), angles.sin().to(dtype)


def test_qwen4_patches_pure_stdlib_import_boundary():
    probe = (
        "import sys\n"
        f"sys.path.insert(0, {str(SRC_ROOT)!r})\n"
        "import nlop\n"
        "import nlop.node_lora\n"
        "import nlop.node_lora.qwen4_patches as qp\n"
        "assert nlop.install_qwen4_mem_efficient_attention is qp.install_qwen4_mem_efficient_attention\n"
        "assert nlop.node_lora.install_qwen4_mem_efficient_attention is qp.install_qwen4_mem_efficient_attention\n"
        "heavy = {'torch', 'transformers', 'peft', 'vllm', 'numpy', 'PIL', 'safetensors', 'wandb'}\n"
        "assert not (heavy & set(sys.modules)), f'Heavy imports leaked: {heavy & set(sys.modules)}'\n"
        "print('QWEN4_PATCHES_PURE_STDLIB_OK')\n"
    )
    out = subprocess.check_output([sys.executable, "-I", "-S", "-c", probe], text=True)
    assert out.strip().endswith("QWEN4_PATCHES_PURE_STDLIB_OK")


def test_qwen4_loader_spec_wiring():
    from nlop.node_lora.fsdp_loader import NODE_LOADER_SPECS, QWEN4_MOE_NODE_LOADER
    from nlop.node_lora.qwen4_patches import install_qwen4_mem_efficient_attention

    assert NODE_LOADER_SPECS["qwen4_moe"] is QWEN4_MOE_NODE_LOADER
    assert QWEN4_MOE_NODE_LOADER.pre_build_patch is install_qwen4_mem_efficient_attention
    assert QWEN4_MOE_NODE_LOADER.use_chunked_lm_head is True
    assert QWEN4_MOE_NODE_LOADER.default_attn_implementation == "eager"


@pytest.mark.parametrize(
    "case_name,batch,seq_len,q_tile,idx_tile,dtype_name",
    [
        ("single_fp32_nondiv", 1, 45, 13, 11, "float32"),
        ("single_bf16_nondiv", 1, 45, 13, 11, "bfloat16"),
        ("padded_batch_fp32", 2, 37, 9, 8, "float32"),
        ("padded_batch_bf16", 2, 37, 9, 8, "bfloat16"),
        ("packed_varlen_fp32", 1, 49, 10, 7, "float32"),
        ("packed_varlen_bf16", 1, 49, 10, 7, "bfloat16"),
        ("short_lt_tile_fp32", 1, 15, 64, 64, "float32"),
    ],
)
def test_qwen4_qsa_attention_and_indexer_forward_backward_parity(
    case_name: str,
    batch: int,
    seq_len: int,
    q_tile: int,
    idx_tile: int,
    dtype_name: str,
):
    torch = pytest.importorskip("torch")
    from nlop.node_lora.qwen4_patches import install_qwen4_mem_efficient_attention

    ref = _build_reference_qwen4_modules()
    dtype = getattr(torch, dtype_name)
    cfg_ref = _make_config(attn_impl="eager", budget=12, compress_ratio=4)
    cfg_pat = _make_config(attn_impl="eager", budget=12, compress_ratio=4)

    torch.manual_seed(1234)
    attn_ref = ref.Qwen4MoeTextAttention(cfg_ref, layer_idx=0).to(dtype=dtype)
    attn_pat = ref.Qwen4MoeTextAttention(cfg_pat, layer_idx=0).to(dtype=dtype)
    attn_pat.load_state_dict(attn_ref.state_dict())

    patched = install_qwen4_mem_efficient_attention(
        attn_pat, q_tile_size=q_tile, indexer_q_tile_size=idx_tile
    )
    assert patched is True

    g = torch.Generator().manual_seed(99)
    x_base = torch.randn(batch, seq_len, cfg_ref.hidden_size, generator=g).to(dtype=dtype)
    # Partial rotary dim (rotary_dim=8 < head_dim=16) to verify both rope and nope slices!
    cos, sin = _make_rope(batch, seq_len, rotary_dim=8, dtype=dtype, seed=77)

    if case_name.startswith("padded_batch"):
        pad_mask = torch.ones((batch, seq_len), dtype=torch.long)
        pad_mask[0, :7] = 0  # Left padding with all -1 topk rows
        pad_mask[1, :3] = 0
        pad_mask[1, 19:22] = 0  # Interior padding gap
        comp_mask = ref.create_compression_mask(batch, seq_len, attention_mask=pad_mask)
    elif case_name.startswith("packed_varlen"):
        cu_seq_lens_q = torch.tensor([0, 11, 18, 35, seq_len], dtype=torch.int32)
        comp_mask = ref.create_varlen_compression_mask(seq_len, cu_seq_lens_q, group_size=4)
    else:
        comp_mask = ref.create_compression_mask(batch, seq_len, attention_mask=None)

    # 1. Bit-for-bit identical indexer topk_indices!
    with torch.no_grad():
        idx_ref = attn_ref.indexer(x_base, (cos, sin), comp_mask)
        idx_pat = attn_pat.indexer(x_base, (cos, sin), comp_mask)
    assert idx_pat.dtype == idx_ref.dtype
    assert idx_pat.shape == idx_ref.shape
    assert torch.equal(idx_pat, idx_ref), f"Indexer topk_indices diverged on {case_name}"

    # 2. Forward + backward parity (training mode with checkpointed tiles)
    ref.call_log["build_attention_mask_from_topk"] = 0
    ref.call_log["eager_attention_forward"] = 0

    x_ref = x_base.clone().detach().requires_grad_(True)
    x_pat = x_base.clone().detach().requires_grad_(True)
    attn_ref.train()
    attn_pat.train()

    out_ref, _ = attn_ref(x_ref, (cos, sin), attention_mask=comp_mask)
    assert ref.call_log["build_attention_mask_from_topk"] == 1
    assert ref.call_log["eager_attention_forward"] == 1

    ref.call_log["build_attention_mask_from_topk"] = 0
    ref.call_log["eager_attention_forward"] = 0
    out_pat, w_pat = attn_pat(x_pat, (cos, sin), attention_mask=comp_mask)
    assert w_pat is None
    assert ref.call_log["build_attention_mask_from_topk"] == 0, (
        "Patched Qwen4MoeTextAttention must NEVER call full-sequence build_attention_mask_from_topk"
    )
    assert ref.call_log["eager_attention_forward"] == 0

    atol = 1e-5 if dtype == torch.float32 else 2e-2
    rtol = 1e-4 if dtype == torch.float32 else 2e-2
    grad_atol = 1e-5 if dtype == torch.float32 else 5e-2
    grad_rtol = 1e-4 if dtype == torch.float32 else 3e-2
    assert torch.allclose(out_pat, out_ref, atol=atol, rtol=rtol), (
        f"Forward mismatch on {case_name}: max_diff={(out_pat - out_ref).abs().max().item()}"
    )

    # Backward with deterministic non-uniform upstream gradient
    grad_out = torch.randn(out_ref.shape, generator=torch.Generator().manual_seed(555)).to(dtype)
    (out_ref * grad_out).sum().backward()
    (out_pat * grad_out).sum().backward()

    assert x_ref.grad is not None and x_pat.grad is not None
    assert torch.allclose(x_pat.grad, x_ref.grad, atol=grad_atol, rtol=grad_rtol), (
        f"Input grad mismatch on {case_name}: max_diff={(x_pat.grad - x_ref.grad).abs().max().item()}"
    )

    for (name_r, p_r), (name_p, p_p) in zip(
        attn_ref.named_parameters(), attn_pat.named_parameters(), strict=True
    ):
        assert name_r == name_p
        if "indexer." in name_r:
            assert p_r.grad is None and p_p.grad is None
            continue
        assert p_r.grad is not None and p_p.grad is not None, f"Missing grad on {name_r}"
        assert torch.allclose(p_p.grad, p_r.grad, atol=grad_atol, rtol=grad_rtol), (
            f"Param grad mismatch for {name_r} on {case_name}: "
            f"max_diff={(p_p.grad - p_r.grad).abs().max().item()}"
        )

    # 3. No-grad inference parity
    with torch.no_grad():
        attn_ref.eval()
        attn_pat.eval()
        eval_ref, _ = attn_ref(x_base, (cos, sin), attention_mask=comp_mask)
        eval_pat, eval_w = attn_pat(x_base, (cos, sin), attention_mask=comp_mask)
    assert eval_w is None
    assert torch.allclose(eval_pat, eval_ref, atol=atol, rtol=rtol)


def test_qwen4_patch_leaves_vision_attention_untouched_and_supports_fallbacks_and_env(
    monkeypatch: pytest.MonkeyPatch,
):
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    from nlop.node_lora.qwen4_patches import (
        QWEN4_INDEXER_Q_TILE_SIZE_ENV,
        QWEN4_Q_TILE_SIZE_ENV,
        install_qwen4_mem_efficient_attention,
        select_compression_indices_tiled,
    )

    ref = _build_reference_qwen4_modules()
    cfg = _make_config(attn_impl="eager", budget=10, compress_ratio=4)

    class FakeModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.text_attn = ref.Qwen4MoeTextAttention(cfg, layer_idx=0)
            self.vision_attn = ref.Qwen4MoeVisionAttention(dim=16)

    model = FakeModel()
    orig_vision_fwd = model.vision_attn.forward

    monkeypatch.setenv(QWEN4_Q_TILE_SIZE_ENV, "7")
    monkeypatch.setenv(QWEN4_INDEXER_Q_TILE_SIZE_ENV, "9")
    assert install_qwen4_mem_efficient_attention(model) is True
    assert model.text_attn._qwen4_q_tile_size == 7
    assert model.text_attn.indexer._qwen4_indexer_q_tile_size == 9

    # Vision attention MUST remain untouched!
    assert model.vision_attn.forward == orig_vision_fwd
    assert not hasattr(model.vision_attn, "_qwen4_q_tile_size")
    v_out = model.vision_attn(torch.randn(2, 16))
    assert v_out.shape == (2, 16)
    assert ref.call_log["vision_attn_forward"] == 1

    # Re-installing with explicit tile sizes is idempotent and preserves _orig_qwen4_forward
    orig_saved = model.text_attn._orig_qwen4_forward
    assert (
        install_qwen4_mem_efficient_attention(model, q_tile_size=12, indexer_q_tile_size=15) is True
    )
    assert model.text_attn._orig_qwen4_forward is orig_saved
    assert model.text_attn._qwen4_q_tile_size == 12
    assert model.text_attn.indexer._qwen4_indexer_q_tile_size == 15

    # output_attentions=True delegates cleanly to original forward
    x = torch.randn(1, 16, cfg.hidden_size)
    cos, sin = _make_rope(1, 16, rotary_dim=8, dtype=torch.float32)
    mask = ref.create_compression_mask(1, 16)
    ref.call_log["orig_attn_forward"] = 0
    _out, weights = model.text_attn(x, (cos, sin), attention_mask=mask, output_attentions=True)
    assert weights is not None
    assert ref.call_log["orig_attn_forward"] == 1

    # Non-eager _attn_implementation also delegates cleanly to original forward
    cfg._attn_implementation = "sdpa"
    ref.call_log["orig_attn_forward"] = 0
    _out2, _ = model.text_attn(x, (cos, sin), attention_mask=mask)
    assert ref.call_log["orig_attn_forward"] == 1

    # Edge cases: invalid env vars / tile sizes & empty sequence
    with pytest.raises(ValueError, match="q_tile_size"):
        install_qwen4_mem_efficient_attention(model, q_tile_size=0)
    monkeypatch.setenv(QWEN4_Q_TILE_SIZE_ENV, "not-an-int")
    with pytest.raises(ValueError, match=QWEN4_Q_TILE_SIZE_ENV):
        install_qwen4_mem_efficient_attention(model)
    monkeypatch.delenv(QWEN4_Q_TILE_SIZE_ENV, raising=False)
    monkeypatch.delenv(QWEN4_INDEXER_Q_TILE_SIZE_ENV, raising=False)

    empty_q = torch.empty((2, 0, 4, 16), dtype=torch.float32)
    empty_k = torch.empty((2, 0, 16), dtype=torch.float32)
    empty_mask = torch.zeros((2, 1), dtype=torch.long)
    empty_idx = select_compression_indices_tiled(
        empty_q, empty_k, empty_mask, budget=10, group_size=4, index_head_dim=16
    )
    assert tuple(empty_idx.shape) == (2, 0, 13)


def test_qwen4_class_level_patch_on_synthetic_hf_module(monkeypatch: pytest.MonkeyPatch):
    torch = pytest.importorskip("torch")
    from nlop.node_lora.qwen4_patches import install_qwen4_mem_efficient_attention

    ref = _build_reference_qwen4_modules()
    fake_mod = types.ModuleType("transformers.models.qwen4_moe.modeling_qwen4_moe")
    fake_mod.Qwen4MoeTextAttention = ref.Qwen4MoeTextAttention
    fake_mod.Qwen4MoeTextQSAIndexer = ref.Qwen4MoeTextQSAIndexer
    fake_mod.Qwen4MoeVisionAttention = ref.Qwen4MoeVisionAttention
    fake_mod.eager_attention_forward = ref.eager_attention_forward

    orig_eager = ref.eager_attention_forward
    orig_vision = ref.Qwen4MoeVisionAttention.forward
    monkeypatch.setitem(sys.modules, "transformers.models.qwen4_moe.modeling_qwen4_moe", fake_mod)

    assert install_qwen4_mem_efficient_attention(q_tile_size=8, indexer_q_tile_size=12) is True
    assert getattr(ref.Qwen4MoeTextAttention.forward, "_is_qwen4_tiled_forward", False) is True
    assert getattr(ref.Qwen4MoeTextQSAIndexer.forward, "_is_qwen4_tiled_forward", False) is True
    # Global eager_attention_forward and vision attention MUST stay untouched
    assert fake_mod.eager_attention_forward is orig_eager
    assert ref.Qwen4MoeVisionAttention.forward is orig_vision

    # Newly instantiated modules inherit the class-level patch automatically
    cfg = _make_config(attn_impl="eager", budget=8, compress_ratio=4)
    inst = ref.Qwen4MoeTextAttention(cfg, layer_idx=0)
    x = torch.randn(1, 20, cfg.hidden_size, requires_grad=True)
    cos, sin = _make_rope(1, 20, rotary_dim=8, dtype=torch.float32)
    mask = ref.create_compression_mask(1, 20)
    ref.call_log["build_attention_mask_from_topk"] = 0
    out, weights = inst(x, (cos, sin), attention_mask=mask)
    assert weights is None
    assert out.shape == x.shape
    assert ref.call_log["build_attention_mask_from_topk"] == 0
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
