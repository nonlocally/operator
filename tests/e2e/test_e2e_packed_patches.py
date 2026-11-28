"""E2E tests for Feature F10: Native Packed NVFP4/MXFP8 & Memory Patches.

Covers:
  - ``E2E-F10-T1-01``..``E2E-F10-T1-06`` (Tier 1: KDA fwd/bwd, GLM-5 BF16 export,
    NVFP4/MXFP8 dequant + quantized frozen experts, fused Q-tiled attention, chunked
    ``lm_head`` CE/logprobs, Inkling2 checkpoint key mapping & attn5/attn7 export)
  - ``E2E-F10-T2-01``..``E2E-F10-T2-05`` (Tier 2: strict GLM-5 reasoning effort & EOS,
    KDA boundary lengths + ``fla`` skip, packed experts edge cases, IEEE-754 RNE
    corners & export fail-closed, chunked head & Q-tile invalid inputs)
"""

from __future__ import annotations

import json
import math
import struct
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from nlop.inkling import _parse_safetensors_bytes
from nlop.model_families import verify_vllm_adapter_export
from nlop.node_lora import glm5_patches, inkling2_patches

# ---------------------------------------------------------------------------
# Local helpers (file-scoped; never modify shared conftest.py)
# ---------------------------------------------------------------------------


def _naive_unchunked_kda_reference(
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    *,
    use_qk_l2norm: bool = True,
    initial_state: Any | None = None,
) -> tuple[Any, Any]:
    """Sequential FP32 KDA reference matching GLM-5.3 recurrence."""
    import torch

    b, seq_len, h, k_dim = k.shape
    v_dim = v.shape[-1]
    q_f = q.to(torch.float32)
    k_f = k.to(torch.float32)
    if use_qk_l2norm:
        q_f = glm5_patches._l2norm_last_dim(q_f)
        k_f = glm5_patches._l2norm_last_dim(k_f)
    q_f = q_f * (k_dim**-0.5)
    v_f = v.to(torch.float32)
    g_f = g.to(torch.float32)
    beta_f = beta.to(torch.float32)

    state = (
        torch.zeros((b, h, k_dim, v_dim), dtype=torch.float32, device=q.device)
        if initial_state is None
        else initial_state.to(torch.float32)
    )
    outs = []
    for t in range(seq_len):
        state_dec = state * torch.exp(g_f[:, t]).unsqueeze(-1)
        k_t = k_f[:, t]
        v_t = v_f[:, t]
        b_t = beta_f[:, t].unsqueeze(-1)
        pred = (k_t.unsqueeze(-1) * state_dec).sum(dim=-2)
        u_t = b_t * (v_t - pred)
        state = state_dec + k_t.unsqueeze(-1) * u_t.unsqueeze(-2)
        o_t = (q_f[:, t].unsqueeze(-1) * state).sum(dim=-2)
        outs.append(o_t)
    return torch.stack(outs, dim=1), state


def _make_glm5_full_suffix_hf_adapter(
    dest: Path,
    synthetic_safetensors_bytes: Callable[..., bytes],
    *,
    extra_tensors: dict[str, tuple[str, list[int], bytes]] | None = None,
) -> Path:
    """Create a synthetic GLM-5 HF PEFT adapter with all 13 KDA+MLA suffixes in mixed F32/F16/BF16."""
    dest.mkdir(parents=True, exist_ok=True)
    kda_suffixes = (
        ".self_attn.q_proj",
        ".self_attn.k_proj",
        ".self_attn.v_proj",
        ".self_attn.b_proj",
        ".self_attn.forget_gate.f_a_proj",
        ".self_attn.forget_gate.f_b_proj",
        ".self_attn.g_a_proj",
        ".self_attn.g_b_proj",
        ".self_attn.o_proj",
    )
    mla_suffixes = (
        ".self_attn.q_a_proj",
        ".self_attn.q_b_proj",
        ".self_attn.kv_a_proj_with_mqa",
        ".self_attn.kv_b_proj",
        ".self_attn.o_proj",
    )

    def _pack_4(dtype: str, base: float) -> bytes:
        vals = (base, -base * 0.5, 0.25, 1.25)
        if dtype == "F32":
            return struct.pack("<4f", *vals)
        if dtype == "F16":
            return struct.pack("<4e", *vals)
        if dtype == "BF16":
            return glm5_patches.f32_bytes_to_bf16_bytes(struct.pack("<4f", *vals), use_torch=False)
        raise ValueError(dtype)

    dtypes_cycle = ("F32", "F16", "BF16")
    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    target_modules: list[str] = []
    idx = 0
    for layer_idx, suffixes in ((0, kda_suffixes), (3, mla_suffixes)):
        for suffix in suffixes:
            mod_path = f"model.language_model.layers.{layer_idx}{suffix}"
            target_modules.append(mod_path)
            dt_a = dtypes_cycle[idx % 3]
            dt_b = dtypes_cycle[(idx + 1) % 3]
            tensors[f"base_model.model.{mod_path}.lora_A.weight"] = (
                dt_a,
                [2, 2],
                _pack_4(dt_a, 0.25 * ((idx % 5) + 1)),
            )
            tensors[f"base_model.model.{mod_path}.lora_B.weight"] = (
                dt_b,
                [2, 2],
                _pack_4(dt_b, 0.125 * ((idx % 4) + 1)),
            )
            idx += 1

    if extra_tensors:
        tensors.update(extra_tensors)

    (dest / "adapter_model.safetensors").write_bytes(
        synthetic_safetensors_bytes(tensors, metadata={"format": "pt"})
    )
    cfg = {
        "peft_type": "LORA",
        "r": 4,
        "lora_alpha": 8,
        "lora_dropout": 0.0,
        "inference_mode": False,
        "target_modules": sorted(set(target_modules)),
        "task_type": "CAUSAL_LM",
    }
    (dest / "adapter_config.json").write_text(
        json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return dest


def _make_inkling2_hf_adapter_for_export(
    dest: Path,
    synthetic_safetensors_bytes: Callable[..., bytes],
    *,
    preset: str = "attn5",
    extra_tensors: dict[str, tuple[str, list[int], bytes]] | None = None,
) -> Path:
    """Create a synthetic Inkling2 HF PEFT adapter with real HF attention suffixes."""
    dest.mkdir(parents=True, exist_ok=True)
    suffixes = (
        inkling2_patches.INKLING2_HF_ATTN7_SUFFIXES
        if preset == "attn7"
        else inkling2_patches.INKLING2_HF_ATTN5_SUFFIXES
    )
    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    target_modules: list[str] = []
    for layer_idx in (0, 1):
        for s_idx, suffix in enumerate(suffixes):
            mod_path = f"model.language_model.layers.{layer_idx}{suffix}"
            target_modules.append(mod_path)
            val = 0.25 * (s_idx + 1)
            tensors[f"base_model.model.{mod_path}.lora_A.weight"] = (
                "F32",
                [2, 2],
                struct.pack("<4f", val, -val, 0.5, 1.5),
            )
            tensors[f"base_model.model.{mod_path}.lora_B.weight"] = (
                "F32",
                [2, 2],
                struct.pack("<4f", 0.125, -0.125, 0.25, 0.75),
            )
    if extra_tensors:
        tensors.update(extra_tensors)

    (dest / "adapter_model.safetensors").write_bytes(
        synthetic_safetensors_bytes(tensors, metadata={"format": "pt"})
    )
    cfg = {
        "peft_type": "LORA",
        "r": 4,
        "lora_alpha": 8,
        "lora_dropout": 0.0,
        "inference_mode": False,
        "target_modules": sorted(set(target_modules)),
        "task_type": "CAUSAL_LM",
    }
    (dest / "adapter_config.json").write_text(
        json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return dest


# ---------------------------------------------------------------------------
# Tier 1 — F10 Feature Coverage (E2E-F10-T1-01 .. E2E-F10-T1-06)
# ---------------------------------------------------------------------------


def test_e2e_f10_t1_01_chunk_kda_mem_efficient_fwd_bwd_equivalence() -> None:
    """E2E-F10-T1-01: chunk_kda_mem_efficient matches dense unchunked KDA in fwd and bwd."""
    import torch

    torch.manual_seed(101)
    b, h, seq_len, k_dim, v_dim = 2, 4, 100, 16, 16
    q = torch.randn(b, seq_len, h, k_dim, dtype=torch.float32, requires_grad=True)
    k = torch.randn(b, seq_len, h, k_dim, dtype=torch.float32, requires_grad=True)
    v = torch.randn(b, seq_len, h, v_dim, dtype=torch.float32, requires_grad=True)
    g = (-torch.rand(b, seq_len, h, k_dim, dtype=torch.float32) * 0.4 - 0.05).requires_grad_(True)
    beta = torch.sigmoid(torch.randn(b, seq_len, h, dtype=torch.float32)).requires_grad_(True)

    q_r = q.detach().clone().requires_grad_(True)
    k_r = k.detach().clone().requires_grad_(True)
    v_r = v.detach().clone().requires_grad_(True)
    g_r = g.detach().clone().requires_grad_(True)
    beta_r = beta.detach().clone().requires_grad_(True)

    ref_out, ref_state = _naive_unchunked_kda_reference(q_r, k_r, v_r, g_r, beta_r)
    out, final_state = glm5_patches.chunk_kda_mem_efficient(
        q,
        k,
        v,
        g,
        beta,
        chunk_size=64,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    assert final_state is not None
    assert torch.allclose(out, ref_out, atol=1e-4, rtol=1e-4)
    assert torch.allclose(final_state, ref_state, atol=1e-4, rtol=1e-4)

    (ref_out.sum() + ref_state.sum()).backward()
    (out.sum() + final_state.sum()).backward()

    for name, got, expected in (
        ("q", q.grad, q_r.grad),
        ("k", k.grad, k_r.grad),
        ("v", v.grad, v_r.grad),
        ("g", g.grad, g_r.grad),
        ("beta", beta.grad, beta_r.grad),
    ):
        assert got is not None and expected is not None, name
        assert torch.isfinite(got).all(), name
        assert torch.allclose(got, expected, atol=1e-4, rtol=1e-4), (
            f"grad_{name} mismatch: max_diff={(got - expected).abs().max().item()}"
        )

    with torch.no_grad():
        out_no_state, none_state = glm5_patches.chunk_kda_mem_efficient(
            q.detach(),
            k.detach(),
            v.detach(),
            g.detach(),
            beta.detach(),
            chunk_size=64,
            output_final_state=False,
            use_qk_l2norm_in_kernel=True,
        )
    assert none_state is None
    assert torch.allclose(out_no_state, out.detach(), atol=1e-6, rtol=1e-6)


def test_e2e_f10_t1_02_glm5_ieee754_rne_bf16_export_and_verify(
    tmp_path: Path,
    synthetic_safetensors_bytes: Callable[..., bytes],
) -> None:
    """E2E-F10-T1-02: GLM-5.3 RNE BF16 export strips .forget_gate. across all 13 KDA+MLA suffixes."""
    import torch

    # Verify f32_bytes_to_bf16_bytes bit-for-bit parity against torch .to(torch.bfloat16)
    f32_vals = torch.linspace(-12.5, 12.5, steps=64, dtype=torch.float32)
    raw_f32 = f32_vals.numpy().tobytes()
    expected_bf16_bytes = (
        f32_vals.to(torch.bfloat16).contiguous().view(torch.uint8).numpy().tobytes()
    )
    assert glm5_patches.f32_bytes_to_bf16_bytes(raw_f32, use_torch=False) == expected_bf16_bytes
    assert glm5_patches.f32_bytes_to_bf16_bytes(raw_f32, use_torch=True) == expected_bf16_bytes

    hf_dir = _make_glm5_full_suffix_hf_adapter(tmp_path / "hf_glm5", synthetic_safetensors_bytes)
    vllm_py = tmp_path / "vllm_py"
    vllm_pt = tmp_path / "vllm_pt"

    info_py = glm5_patches.export_glm5_vllm_adapter(hf_dir, vllm_py, use_torch=False)
    info_pt = glm5_patches.export_glm5_vllm_adapter(hf_dir, vllm_pt, use_torch=True)

    assert info_py["format"] == "vllm-glm5-next-lora-v1"
    assert info_py["dtype"] == "BF16"
    assert info_py["remapped_forget_gate_tensors"] == 4
    assert info_py["target_modules"] == list(glm5_patches.GLM5_VLLM_LORA_TARGET_MODULES)
    assert info_py["payload_sha256"] == info_pt["payload_sha256"]
    assert (vllm_py / "adapter_model.safetensors").read_bytes() == (
        vllm_pt / "adapter_model.safetensors"
    ).read_bytes()

    tensors, _meta, _payload = _parse_safetensors_bytes(
        (vllm_py / "adapter_model.safetensors").read_bytes()
    )
    assert len(tensors) == 28
    assert all(desc["dtype"] == "BF16" for desc in tensors.values())
    assert not any("forget_gate" in k for k in tensors)
    assert not any("vision" in k.lower() or "visual" in k.lower() for k in tensors)

    cfg = json.loads((vllm_py / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfg["inference_mode"] is True
    assert cfg["target_modules"] == list(glm5_patches.GLM5_VLLM_LORA_TARGET_MODULES)

    ver_py = glm5_patches.verify_glm5_vllm_adapter(vllm_py, expected_hf_dir=hf_dir, use_torch=False)
    ver_pt = glm5_patches.verify_glm5_vllm_adapter(vllm_pt, expected_hf_dir=hf_dir, use_torch=True)
    ver_dispatch = verify_vllm_adapter_export(vllm_py, family="glm5_next", expected_hf_dir=hf_dir)
    for ver in (ver_py, ver_pt, ver_dispatch):
        assert ver["verified"] is True
        assert ver["remapped_forget_gate_tensors"] == 4


def test_e2e_f10_t1_03_packed_nvfp4_mxfp8_dequant_and_frozen_experts_parity() -> None:
    """E2E-F10-T1-03: NVFP4/MXFP8 dequant + Inkling2QuantizedFrozenExperts fwd/bwd + raw Params."""
    import torch
    import torch.nn.functional as F

    from nlop.node_lora import Inkling2QuantizedFrozenExperts

    assert (
        Inkling2QuantizedFrozenExperts
        is inkling2_patches.get_inkling2_quantized_frozen_experts_class()
    )

    g = torch.Generator().manual_seed(103)
    num_e, h_dim, i_dim, n_tok, top_k = 6, 64, 32, 10, 4

    for quant_mode in ("nvfp4", "mxfp8"):
        mod_c2 = inkling2_patches.make_inkling2_quantized_frozen_experts(
            num_experts=num_e,
            hidden_dim=h_dim,
            intermediate_dim=i_dim,
            quant_mode=quant_mode,
            gate_softcap=4.0,
            up_softcap=25.0,
            chunk_size=2,
        )
        mod_c16 = Inkling2QuantizedFrozenExperts(
            num_experts=num_e,
            hidden_dim=h_dim,
            intermediate_dim=i_dim,
            quant_mode=quant_mode,
            gate_softcap=4.0,
            up_softcap=25.0,
            chunk_size=16,
        )

        with torch.no_grad():
            if quant_mode == "nvfp4":
                mod_c2.w13_weight.copy_(
                    torch.randint(0, 256, mod_c2.w13_weight.shape, generator=g, dtype=torch.uint8)
                )
                mod_c2.w13_weight_scale.copy_(
                    (torch.rand(mod_c2.w13_weight_scale.shape, generator=g) * 64.0 + 16.0).to(
                        torch.float8_e4m3fn
                    )
                )
                mod_c2.w13_weight_amax.copy_(torch.rand((num_e,), generator=g) * 4.0 + 1.0)
                mod_c2.w2_weight.copy_(
                    torch.randint(0, 256, mod_c2.w2_weight.shape, generator=g, dtype=torch.uint8)
                )
                mod_c2.w2_weight_scale.copy_(
                    (torch.rand(mod_c2.w2_weight_scale.shape, generator=g) * 64.0 + 16.0).to(
                        torch.float8_e4m3fn
                    )
                )
                mod_c2.w2_weight_amax.copy_(torch.rand((num_e,), generator=g) * 4.0 + 1.0)

                # Analytical NVFP4 check
                e2m1 = torch.tensor(inkling2_patches.INKLING2_E2M1_VALUES, dtype=torch.float32)
                w13_u8 = mod_c2.w13_weight.long()
                nib_vals = torch.stack((e2m1[w13_u8 & 0xF], e2m1[w13_u8 >> 4]), dim=-1)
                ana_w13 = (
                    nib_vals.view(num_e, 2 * i_dim, h_dim // 16, 16)
                    * mod_c2.w13_weight_scale.float()[..., None]
                    * (mod_c2.w13_weight_amax / mod_c2.w13_weight_outer_scale_denominator)[
                        :, None, None, None
                    ]
                ).reshape(num_e, 2 * i_dim, h_dim)

                w13_dense = inkling2_patches.dequantize_nvfp4_experts(
                    mod_c2.w13_weight,
                    mod_c2.w13_weight_scale,
                    mod_c2.w13_weight_amax,
                    mod_c2.w13_weight_outer_scale_denominator,
                    out_dtype=torch.float32,
                )
                assert torch.equal(w13_dense, ana_w13)
                w2_dense = inkling2_patches.dequantize_nvfp4_experts(
                    mod_c2.w2_weight,
                    mod_c2.w2_weight_scale,
                    mod_c2.w2_weight_amax,
                    mod_c2.w2_weight_outer_scale_denominator,
                    out_dtype=torch.float32,
                )
            else:
                mod_c2.w13_weight.copy_(
                    (torch.randn(mod_c2.w13_weight.shape, generator=g) * 0.5).to(
                        torch.float8_e4m3fn
                    )
                )
                mod_c2.w13_weight_scale.copy_(
                    torch.randint(
                        124, 129, mod_c2.w13_weight_scale.shape, generator=g, dtype=torch.uint8
                    )
                )
                mod_c2.w2_weight.copy_(
                    (torch.randn(mod_c2.w2_weight.shape, generator=g) * 0.5).to(torch.float8_e4m3fn)
                )
                mod_c2.w2_weight_scale.copy_(
                    torch.randint(
                        124, 129, mod_c2.w2_weight_scale.shape, generator=g, dtype=torch.uint8
                    )
                )

                # Analytical MXFP8 check
                ana_w13 = (
                    mod_c2.w13_weight.float().view(num_e, 2 * i_dim, h_dim // 32, 32)
                    * torch.exp2(mod_c2.w13_weight_scale.float() - 127.0)[..., None]
                ).reshape(num_e, 2 * i_dim, h_dim)
                w13_dense = inkling2_patches.dequantize_mxfp8_experts(
                    mod_c2.w13_weight, mod_c2.w13_weight_scale, out_dtype=torch.float32
                )
                assert torch.equal(w13_dense, ana_w13)
                w2_dense = inkling2_patches.dequantize_mxfp8_experts(
                    mod_c2.w2_weight, mod_c2.w2_weight_scale, out_dtype=torch.float32
                )

        mod_c16.load_state_dict(mod_c2.state_dict())

        x0 = torch.randn((n_tok, h_dim), generator=g, dtype=torch.float32) * 0.5
        idx = torch.randint(0, num_e, (n_tok, top_k), generator=g, dtype=torch.long)
        w0 = torch.softmax(torch.randn((n_tok, top_k), generator=g, dtype=torch.float32), dim=-1)
        dout = torch.randn((n_tok, h_dim), generator=g, dtype=torch.float32) * 0.5

        x_2 = x0.clone().requires_grad_(True)
        w_2 = w0.clone().requires_grad_(True)
        y_2 = mod_c2(x_2, idx, w_2)

        # Verify ctx.saved_tensors holds RAW nn.Parameters (never derived views)
        saved = y_2.grad_fn.saved_tensors
        assert saved[3] is mod_c2.w13_weight
        assert saved[4] is mod_c2.w13_weight_scale
        assert saved[7] is mod_c2.w2_weight
        assert saved[8] is mod_c2.w2_weight_scale
        if quant_mode == "nvfp4":
            assert saved[5] is mod_c2.w13_weight_amax
            assert saved[9] is mod_c2.w2_weight_amax

        (y_2 * dout).sum().backward()

        x_16 = x0.clone().requires_grad_(True)
        w_16 = w0.clone().requires_grad_(True)
        y_16 = mod_c16(x_16, idx, w_16)
        (y_16 * dout).sum().backward()

        # Exact chunk invariance via deterministic (T, top_k, H) FP32 slot-scatter
        assert torch.equal(y_2.detach(), y_16.detach())
        assert torch.equal(x_2.grad, x_16.grad)
        assert torch.equal(w_2.grad, w_16.grad)

        # Dense Inkling2SoftcappedSwiGLU reference (even=gate, odd=up)
        x_r = x0.clone().requires_grad_(True)
        w_r = w0.clone().requires_grad_(True)
        slot_rows = []
        for t_i in range(n_tok):
            tok_slots = []
            for k_i in range(top_k):
                e_id = int(idx[t_i, k_i].item())
                h_e = F.linear(x_r[t_i], w13_dense[e_id])
                gf, uf = h_e[0::2], h_e[1::2]
                act_e = (
                    (torch.tanh(gf / 4.0) * 4.0)
                    * torch.sigmoid(gf)
                    * (torch.tanh(uf / 25.0) * 25.0)
                )
                tok_slots.append(F.linear(act_e, w2_dense[e_id]) * w_r[t_i, k_i])
            slot_rows.append(torch.stack(tok_slots, dim=0))
        y_r = torch.stack(slot_rows, dim=0).sum(dim=1)
        (y_r * dout).sum().backward()

        assert torch.allclose(y_2.detach(), y_r.detach(), atol=1e-5, rtol=1e-5)
        assert torch.allclose(x_2.grad, x_r.grad, atol=1e-5, rtol=1e-5)
        assert torch.allclose(w_2.grad, w_r.grad, atol=1e-5, rtol=1e-5)

    # Also verify large C=384 construction works cleanly
    mod_384 = Inkling2QuantizedFrozenExperts(
        num_experts=384, hidden_dim=64, intermediate_dim=32, quant_mode="nvfp4", chunk_size=16
    )
    assert tuple(mod_384.w13_weight.shape) == (384, 64, 32)


def test_e2e_f10_t1_04_fused_qtiled_attention_sliding_and_full_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """E2E-F10-T1-04: Fused Q-tiled attention + RelBias + sliding K/V slicing matches untiled ref."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(104)

    class _QProj(nn.Module):
        def __init__(self, h: int, nh: int, hd: int) -> None:
            super().__init__()
            self.nh, self.hd = nh, hd
            self.linear = nn.Linear(h, nh * hd, bias=False)

        def forward(self, x: torch.Tensor, pos_ids: torch.Tensor) -> torch.Tensor:
            del pos_ids
            b, s, _ = x.shape
            return self.linear(x).view(b, s, self.nh, self.hd).transpose(1, 2)

    class _KVProj(nn.Module):
        def __init__(self, h: int, nkv: int, hd: int) -> None:
            super().__init__()
            self.nkv, self.hd = nkv, hd
            self.linear = nn.Linear(h, nkv * hd, bias=False)

        def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            del kwargs
            b, s, _ = x.shape
            return self.linear(x).view(b, s, self.nkv, self.hd).transpose(1, 2)

    class _OProj(nn.Module):
        def __init__(self, h: int, nh: int, hd: int) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(h, nh * hd, bias=False)
            self.linear = nn.Linear(nh * hd, h, bias=False)

        def forward(self, attn_out: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
            return self.linear(attn_out * torch.sigmoid(self.gate_proj(hidden_states)))

    class _RPB(nn.Module):
        def __init__(self, h: int, nh: int, d_rel: int, rel_ext: int) -> None:
            super().__init__()
            self.num_heads = nh
            self.rel_extent = rel_ext
            self.linear = nn.Linear(h, nh * d_rel, bias=False)
            self.proj = nn.Parameter(torch.randn(d_rel, rel_ext) * 0.2)

        def norm(self, x: torch.Tensor, pos_ids: torch.Tensor) -> torch.Tensor:
            del pos_ids
            return x

        def forward(
            self, x: torch.Tensor, rel_dist: torch.Tensor, pos_ids: torch.Tensor
        ) -> torch.Tensor:
            rs = self.norm(self.linear(x).view(*x.shape[:-1], self.num_heads, -1), pos_ids)
            rel_logits = (rs @ self.proj).transpose(1, 2)
            idx = rel_dist.clamp(0, self.rel_extent - 1).expand(*rel_logits.shape[:2], -1, -1)
            return rel_logits.gather(-1, idx).masked_fill(
                (rel_dist < 0) | (rel_dist >= self.rel_extent), 0.0
            )

    def _untiled_forward(
        mod: Any,
        hidden_states: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        attention_mask: torch.Tensor | None,
        rel_dist: torch.Tensor,
        pos_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q = mod.q_proj(hidden_states, pos_ids)
        k = mod.k_proj(k_in)
        v = mod.v_proj(v_in)
        k_rep = inkling2_patches._repeat_kv(k, mod.num_key_value_groups)
        v_rep = inkling2_patches._repeat_kv(v, mod.num_key_value_groups)
        pb = mod.relative_position_bias(hidden_states, rel_dist, pos_ids)
        sinks = mod.sink_proj(hidden_states).transpose(1, 2).unsqueeze(-1)
        scores = torch.matmul(q, k_rep.transpose(2, 3)) * mod.scaling + pb
        if attention_mask is not None:
            if attention_mask.ndim == 2:
                scores = scores.masked_fill(
                    attention_mask[:, None, None, :] == 0, torch.finfo(scores.dtype).min
                )
            else:
                scores = scores + attention_mask
        inv = rel_dist < 0
        if mod.is_sliding and mod.sliding_window is not None:
            inv = inv | (rel_dist >= mod.sliding_window)
        if attention_mask is None or attention_mask.ndim == 2:
            scores = scores.masked_fill(inv, torch.finfo(scores.dtype).min)
        probs = F.softmax(torch.cat([scores, sinks], dim=-1).float(), dim=-1)[..., :-1].to(q.dtype)
        out = (
            torch.matmul(probs, v_rep)
            .transpose(1, 2)
            .reshape(*hidden_states.shape[:-1], -1)
            .contiguous()
        )
        return mod.o_proj(out, hidden_states), probs

    class Inkling2SlidingAttention(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer_idx = 0
            self.is_sliding = True
            self.is_causal = True
            self.sliding_window = 8
            self.num_heads = 4
            self.num_key_value_heads = 2
            self.num_key_value_groups = 2
            self.head_dim = 8
            self.scaling = 8**-0.5
            self.attention_dropout = 0.0
            self.q_proj = _QProj(24, 4, 8)
            self.k_proj = _KVProj(24, 2, 8)
            self.v_proj = _KVProj(24, 2, 8)
            self.o_proj = _OProj(24, 4, 8)
            self.sink_proj = nn.Linear(24, 4, bias=False)
            self.relative_position_bias = _RPB(24, 4, 6, 10)

        def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: torch.Tensor | None,
            relative_distance: torch.Tensor,
            conv_mask: Any = None,
            cache: Any = None,
            key_hidden_states: torch.Tensor | None = None,
            value_hidden_states: torch.Tensor | None = None,
            cache_offset: int = 0,
            **kwargs: Any,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            del conv_mask, cache, cache_offset
            return _untiled_forward(
                self,
                hidden_states,
                hidden_states if key_hidden_states is None else key_hidden_states,
                hidden_states if value_hidden_states is None else value_hidden_states,
                attention_mask,
                relative_distance,
                kwargs["position_ids"],
            )

    class Inkling2FullAttention(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer_idx = 1
            self.is_sliding = False
            self.is_causal = True
            self.sliding_window = None
            self.num_heads = 4
            self.num_key_value_heads = 2
            self.num_key_value_groups = 2
            self.head_dim = 8
            self.scaling = 8**-0.5
            self.attention_dropout = 0.0
            self.q_proj = _QProj(24, 4, 8)
            self.k_proj = _KVProj(24, 2, 8)
            self.v_proj = _KVProj(24, 2, 8)
            self.o_proj = _OProj(24, 4, 8)
            self.sink_proj = nn.Linear(24, 4, bias=False)
            self.relative_position_bias = _RPB(24, 4, 6, 16)

        def forward(
            self,
            hidden_states: torch.Tensor,
            key_hidden_states: torch.Tensor,
            value_hidden_states: torch.Tensor,
            attention_mask: torch.Tensor | None,
            relative_distance: torch.Tensor,
            conv_mask: Any = None,
            cache: Any = None,
            cache_offset: int = 0,
            **kwargs: Any,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            del conv_mask, cache, cache_offset
            return _untiled_forward(
                self,
                hidden_states,
                key_hidden_states,
                value_hidden_states,
                attention_mask,
                relative_distance,
                kwargs["position_ids"],
            )

    # Verify global eager_attention_forward on transformers.models.inkling2.modeling_inkling2 stays untouched
    sentinel_eager = lambda *a, **k: ("untouched", None)  # noqa: E731
    fake_modeling = types.ModuleType("transformers.models.inkling2.modeling_inkling2")
    fake_modeling.eager_attention_forward = sentinel_eager  # type: ignore[attr-defined]
    monkeypatch.setitem(
        sys.modules, "transformers.models.inkling2.modeling_inkling2", fake_modeling
    )

    bsz, seq_len, hdim = 2, 25, 24
    pos = torch.arange(seq_len)
    rel_dist = pos[:, None] - pos[None, :]
    pos_ids = pos.unsqueeze(0).expand(bsz, -1)

    pad_2d = torch.ones((bsz, seq_len), dtype=torch.bool)
    pad_2d[1, :4] = False

    for is_sliding in (True, False):
        cls = Inkling2SlidingAttention if is_sliding else Inkling2FullAttention
        ref_mod = cls()
        pat_mod = cls()
        pat_mod.load_state_dict(ref_mod.state_dict())

        assert inkling2_patches.install_inkling2_mem_efficient_attention(pat_mod, q_tile_size=7)
        assert hasattr(pat_mod, "_orig_inkling2_forward")
        assert fake_modeling.eager_attention_forward is sentinel_eager

        inv = rel_dist < 0
        if is_sliding:
            inv = inv | (rel_dist >= 8)
        mask_4d = torch.zeros((bsz, 1, seq_len, seq_len), dtype=torch.float32)
        mask_4d = mask_4d.masked_fill(
            inv[None, None, :, :] | (~pad_2d[:, None, None, :]),
            torch.finfo(torch.float32).min,
        )

        x0 = torch.randn(bsz, seq_len, hdim)
        k0 = torch.randn(bsz, seq_len, hdim)
        v0 = torch.randn(bsz, seq_len, hdim)
        dout = torch.randn(bsz, seq_len, hdim)

        for mask_in in (mask_4d, pad_2d):
            ref_mod.zero_grad()
            pat_mod.zero_grad()
            xr = x0.clone().requires_grad_(True)
            xp = x0.clone().requires_grad_(True)
            if is_sliding:
                yr, _ = ref_mod(xr, mask_in, rel_dist, position_ids=pos_ids)
                yp, wp = pat_mod(xp, mask_in, rel_dist, position_ids=pos_ids)
            else:
                kr, vr = k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
                kp, vp = k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
                yr, _ = ref_mod(xr, kr, vr, mask_in, rel_dist, position_ids=pos_ids)
                yp, wp = pat_mod(xp, kp, vp, mask_in, rel_dist, position_ids=pos_ids)

            assert wp is None
            assert torch.allclose(yp, yr, atol=1e-5, rtol=1e-5)

            (yr * dout).sum().backward()
            (yp * dout).sum().backward()

            assert xp.grad is not None and xr.grad is not None
            assert torch.allclose(xp.grad, xr.grad, atol=1e-5, rtol=1e-5)
            if not is_sliding:
                assert torch.allclose(kp.grad, kr.grad, atol=1e-5, rtol=1e-5)
                assert torch.allclose(vp.grad, vr.grad, atol=1e-5, rtol=1e-5)
            for (pname, rp), (_, pp) in zip(
                ref_mod.named_parameters(), pat_mod.named_parameters(), strict=True
            ):
                assert pp.grad is not None and rp.grad is not None, pname
                assert torch.allclose(pp.grad, rp.grad, atol=1e-5, rtol=1e-5), pname


def test_e2e_f10_t1_05_chunked_lm_head_ce_and_completion_logprobs_parity() -> None:
    """E2E-F10-T1-05: Chunked lm_head + softcap CE loss & completion logprobs match FP32 ref."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(105)

    # should_use_chunked_lm_head check for 200K vocab vs small vocab
    mock_200k = types.SimpleNamespace(
        model=object(),
        lm_head=types.SimpleNamespace(out_features=200058),
        config=types.SimpleNamespace(model_type="qwen3_5", vocab_size=200058),
    )
    assert inkling2_patches.should_use_chunked_lm_head(mock_200k) is True
    mock_small = types.SimpleNamespace(
        model=object(),
        lm_head=types.SimpleNamespace(out_features=128),
        config=types.SimpleNamespace(model_type="qwen3_5", vocab_size=128),
    )
    assert inkling2_patches.should_use_chunked_lm_head(mock_small) is False

    vocab, hidden, seq_len, softcap, chunk_size = 128, 32, 17, 30.0, 5
    lm_head = nn.Linear(hidden, vocab, bias=False)
    lm_head.weight.requires_grad_(False)

    h0 = torch.randn(1, seq_len, hidden)
    labels = torch.randint(0, vocab, (1, seq_len))
    labels[0, :5] = -100  # entire first chunk ignored
    labels[0, 11] = -100

    hr = h0.clone().requires_grad_(True)
    logits_r = torch.tanh(lm_head(hr).float() / softcap) * softcap
    loss_r = F.cross_entropy(logits_r.reshape(-1, vocab), labels.reshape(-1), ignore_index=-100)
    loss_r.backward()

    hc = h0.clone().requires_grad_(True)
    loss_c = inkling2_patches.chunked_lm_head_ce_loss(
        hc, labels, lm_head, logit_softcap=softcap, chunk_size=chunk_size
    )
    loss_c.backward()
    assert torch.allclose(loss_c, loss_r, atol=1e-5, rtol=1e-5)
    assert hc.grad is not None and hr.grad is not None
    assert torch.allclose(hc.grad, hr.grad, atol=1e-5, rtol=1e-5)

    # Completion logprobs at T=0.7
    targets = torch.randint(0, vocab, (seq_len,))
    grad_w = torch.randn(seq_len)
    hr2 = h0.clone().requires_grad_(True)
    logits_r2 = torch.tanh(lm_head(hr2.reshape(-1, hidden)).float() / softcap) * softcap
    lp_t1_r = logits_r2.log_softmax(dim=-1).gather(-1, targets[:, None]).squeeze(-1)
    lp_temp_r = (logits_r2 / 0.7).log_softmax(dim=-1).gather(-1, targets[:, None]).squeeze(-1)
    ((lp_temp_r + 0.4 * lp_t1_r) * grad_w).sum().backward()

    hc2 = h0.clone().requires_grad_(True)
    lp_temp_c, lp_t1_c = inkling2_patches.chunked_lm_head_completion_logprobs(
        hc2, targets, lm_head, logit_softcap=softcap, temperature=0.7, chunk_size=chunk_size
    )
    ((lp_temp_c + 0.4 * lp_t1_c) * grad_w).sum().backward()

    assert torch.allclose(lp_temp_c, lp_temp_r, atol=1e-5, rtol=1e-5)
    assert torch.allclose(lp_t1_c, lp_t1_r, atol=1e-5, rtol=1e-5)
    assert hc2.grad is not None and hr2.grad is not None
    assert torch.allclose(hc2.grad, hr2.grad, atol=1e-5, rtol=1e-5)


def test_e2e_f10_t1_06_inkling2_ckpt_key_mapping_and_attn5_attn7_export(
    tmp_path: Path,
    synthetic_safetensors_bytes: Callable[..., bytes],
) -> None:
    """E2E-F10-T1-06: Inkling2 checkpoint key mapping (+1 AttnRes, MTP skip) & attn5/attn7 export."""
    mk = inkling2_patches.map_inkling2_checkpoint_key_to_hf
    for q_idx in (0, 12, 46):
        assert (
            mk(f"model.llm.attn_res.attn_queries.{q_idx}")
            == f"model.language_model.layers.{q_idx + 1}.attention_input.query"
        )
    assert mk("model.llm.attn_res.mlp_queries.0") == "model.language_model.layers.0.mlp_input.query"
    assert mk("model.llm.attn_res.output_query") == "model.language_model.final_input.query"
    assert (
        mk("model.visual.backbone.layers.0.ln_1.weight")
        == "model.vision_tower.layers.0.layernorm_before.weight"
    )
    assert mk("mtp.head.weight") is None
    assert mk("model.mtp.layers.0.weight") is None
    assert mk("model.llm.unembed.weight") == "lm_head.weight"
    assert (
        mk("model.llm.layers.0.mlp.experts.w13_weight")
        == "model.language_model.layers.0.mlp.experts.w13_weight"
    )

    for preset, expected_targets in (
        ("attn5", list(inkling2_patches.INKLING2_VLLM_ATTN5_TARGET_MODULES)),
        ("attn7", list(inkling2_patches.INKLING2_VLLM_ATTN7_TARGET_MODULES)),
    ):
        hf_dir = _make_inkling2_hf_adapter_for_export(
            tmp_path / f"hf_{preset}", synthetic_safetensors_bytes, preset=preset
        )
        vllm_dir = tmp_path / f"vllm_{preset}"
        info = inkling2_patches.export_inkling2_vllm_adapter(hf_dir, vllm_dir, use_torch=False)
        assert info["format"] == "vllm-inkling2-lora-v1"
        assert info["target_modules"] == expected_targets
        assert info["dtype"] == "BF16"
        if preset == "attn7":
            assert "wr_du" in info["target_modules"]
            assert "attn_sink_proj" in info["target_modules"]
        ver = inkling2_patches.verify_inkling2_vllm_adapter(
            vllm_dir, expected_hf_dir=hf_dir, use_torch=False
        )
        assert ver["verified"] is True
        assert ver["target_modules"] == expected_targets


# ---------------------------------------------------------------------------
# Tier 2 — F10 Boundary & Fail-Closed Cases (E2E-F10-T2-01 .. E2E-F10-T2-05)
# ---------------------------------------------------------------------------


def test_e2e_f10_t2_01_glm5_strict_reasoning_effort_and_doubled_eos_prevention(
    fake_chat_processor_factory: Any,
) -> None:
    """E2E-F10-T2-01: Invalid GLM-5 reasoning_effort rejected; doubled EOS and \\n+\\n prevented."""
    for bad in ("none", "minimal", "medium", "0.2", 0.7, True, False, None, ""):
        with pytest.raises(ValueError, match="reasoning_effort"):
            glm5_patches.normalize_glm5_reasoning_effort(bad)

    for good in ("low", "high", "max"):
        assert glm5_patches.normalize_glm5_reasoning_effort(good) == good

    proc = fake_chat_processor_factory(family="glm5_next", strict_effort=True)
    msgs = [{"role": "user", "content": "Solve x + 1 = 2."}]
    for target in (
        "\nans = 1<|user|>",
        "ans = 1<|user|>\n",
        "ans = 1<|user|><|user|>",
        "ans = 1",
    ):
        for raw in (False, True):
            prompt_text, full_text = glm5_patches.render_glm5_sft_pair(
                proc, msgs, target, reasoning_effort="low", raw_completion=raw
            )
            assert full_text.startswith(prompt_text)
            assert full_text.endswith("<|user|>")
            assert not full_text.endswith("<|user|><|user|>")
            assert not full_text[len(prompt_text) :].startswith("\n")


def test_e2e_f10_t2_02_kda_boundary_lengths_and_fla_skip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """E2E-F10-T2-02: KDA boundary lengths L in {1, 63, 64, 65} and fla presence skip."""
    import torch

    torch.manual_seed(202)
    b, h, k_dim, v_dim = 1, 2, 12, 12
    for seq_len in (1, 63, 64, 65):
        q = torch.randn(b, seq_len, h, k_dim, dtype=torch.float32, requires_grad=True)
        k = torch.randn(b, seq_len, h, k_dim, dtype=torch.float32, requires_grad=True)
        v = torch.randn(b, seq_len, h, v_dim, dtype=torch.float32, requires_grad=True)
        g = (-torch.rand(b, seq_len, h, k_dim, dtype=torch.float32) * 0.3 - 0.05).requires_grad_(
            True
        )
        beta = torch.sigmoid(torch.randn(b, seq_len, h, dtype=torch.float32)).requires_grad_(True)

        q_r = q.detach().clone().requires_grad_(True)
        k_r = k.detach().clone().requires_grad_(True)
        v_r = v.detach().clone().requires_grad_(True)
        g_r = g.detach().clone().requires_grad_(True)
        beta_r = beta.detach().clone().requires_grad_(True)

        ref_out, ref_state = _naive_unchunked_kda_reference(q_r, k_r, v_r, g_r, beta_r)
        out, state = glm5_patches.chunk_kda_mem_efficient(
            q,
            k,
            v,
            g,
            beta,
            chunk_size=64,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        assert torch.allclose(out, ref_out, atol=1e-4, rtol=1e-4)
        assert torch.allclose(state, ref_state, atol=1e-4, rtol=1e-4)

        (ref_out.sum() + ref_state.sum()).backward()
        (out.sum() + state.sum()).backward()
        for got, exp in (
            (q.grad, q_r.grad),
            (k.grad, k_r.grad),
            (v.grad, v_r.grad),
            (g.grad, g_r.grad),
            (beta.grad, beta_r.grad),
        ):
            assert got is not None and exp is not None
            assert torch.allclose(got, exp, atol=1e-3, rtol=1e-3)

    # fla presence skip vs force=True
    orig_fn = lambda *a, **k: ("orig", None)  # noqa: E731
    fake_mod = types.ModuleType("transformers.models.glm5_next.modeling_glm5_next")
    fake_mod.chunk_kimi_delta_attention = orig_fn  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers.models.glm5_next.modeling_glm5_next", fake_mod)
    monkeypatch.setattr(glm5_patches.importlib, "import_module", lambda _name: fake_mod)
    monkeypatch.setattr(
        glm5_patches.importlib.util, "find_spec", lambda name: object() if name == "fla" else None
    )

    assert glm5_patches.install_glm5_mem_efficient_kda(force=False) is False
    assert fake_mod.chunk_kimi_delta_attention is orig_fn
    assert glm5_patches.install_glm5_mem_efficient_kda(force=True) is True
    assert fake_mod.chunk_kimi_delta_attention is glm5_patches.chunk_kda_mem_efficient


def test_e2e_f10_t2_03_packed_experts_edge_cases() -> None:
    """E2E-F10-T2-03: T=0, all invalid expert IDs, non-divisible dim, and chunk boundary 1 vs 3."""
    import torch

    # (c) Non-divisible dims rejected fail-closed
    with pytest.raises(ValueError, match="divisible by 16"):
        inkling2_patches.make_inkling2_quantized_frozen_experts(
            num_experts=4, hidden_dim=20, intermediate_dim=32, quant_mode="nvfp4"
        )
    with pytest.raises(ValueError, match="divisible by 32"):
        inkling2_patches.make_inkling2_quantized_frozen_experts(
            num_experts=4, hidden_dim=48, intermediate_dim=32, quant_mode="mxfp8"
        )

    g = torch.Generator().manual_seed(203)
    num_e, h_dim, i_dim, top_k = 8, 64, 32, 4
    mod_c1 = inkling2_patches.make_inkling2_quantized_frozen_experts(
        num_experts=num_e,
        hidden_dim=h_dim,
        intermediate_dim=i_dim,
        quant_mode="nvfp4",
        chunk_size=1,
    )
    mod_c3 = inkling2_patches.make_inkling2_quantized_frozen_experts(
        num_experts=num_e,
        hidden_dim=h_dim,
        intermediate_dim=i_dim,
        quant_mode="nvfp4",
        chunk_size=3,
    )
    with torch.no_grad():
        mod_c1.w13_weight.copy_(torch.randint(0, 256, mod_c1.w13_weight.shape, dtype=torch.uint8))
        mod_c1.w13_weight_scale.copy_(
            (torch.rand(mod_c1.w13_weight_scale.shape, generator=g) * 64.0 + 16.0).to(
                torch.float8_e4m3fn
            )
        )
        mod_c1.w13_weight_amax.copy_(torch.rand((num_e,), generator=g) * 4.0 + 1.0)
        mod_c1.w2_weight.copy_(torch.randint(0, 256, mod_c1.w2_weight.shape, dtype=torch.uint8))
        mod_c1.w2_weight_scale.copy_(
            (torch.rand(mod_c1.w2_weight_scale.shape, generator=g) * 64.0 + 16.0).to(
                torch.float8_e4m3fn
            )
        )
        mod_c1.w2_weight_amax.copy_(torch.rand((num_e,), generator=g) * 4.0 + 1.0)
    mod_c3.load_state_dict(mod_c1.state_dict())

    # (a) T=0
    x_empty = torch.empty((0, h_dim), dtype=torch.float32, requires_grad=True)
    idx_empty = torch.empty((0, top_k), dtype=torch.long)
    w_empty = torch.empty((0, top_k), dtype=torch.float32, requires_grad=True)
    y_empty = mod_c1(x_empty, idx_empty, w_empty)
    assert tuple(y_empty.shape) == (0, h_dim)
    y_empty.sum().backward()
    assert x_empty.grad is not None and tuple(x_empty.grad.shape) == (0, h_dim)
    assert w_empty.grad is not None and tuple(w_empty.grad.shape) == (0, top_k)

    # (b) All invalid expert IDs (-1 and >= num_experts)
    x_inv = torch.randn((4, h_dim), dtype=torch.float32, requires_grad=True)
    idx_inv = torch.tensor([[-1, num_e, -1, num_e + 1]] * 4, dtype=torch.long)
    w_inv = torch.ones((4, top_k), dtype=torch.float32, requires_grad=True)
    y_inv = mod_c1(x_inv, idx_inv, w_inv)
    assert torch.equal(y_inv, torch.zeros((4, h_dim), dtype=torch.float32))
    y_inv.sum().backward()
    assert torch.equal(x_inv.grad, torch.zeros((4, h_dim), dtype=torch.float32))
    assert torch.equal(w_inv.grad, torch.zeros((4, top_k), dtype=torch.float32))

    # (d) chunk_size=1 vs 3 with 7 active experts
    x7 = torch.randn((10, h_dim), generator=g, dtype=torch.float32)
    idx7 = torch.tensor([[e % 7 for e in range(t, t + top_k)] for t in range(10)], dtype=torch.long)
    w7 = torch.softmax(torch.randn((10, top_k), generator=g, dtype=torch.float32), dim=-1)
    dout = torch.randn((10, h_dim), generator=g, dtype=torch.float32)

    x1 = x7.clone().requires_grad_(True)
    w1 = w7.clone().requires_grad_(True)
    y1 = mod_c1(x1, idx7, w1)
    (y1 * dout).sum().backward()

    x3 = x7.clone().requires_grad_(True)
    w3 = w7.clone().requires_grad_(True)
    y3 = mod_c3(x3, idx7, w3)
    (y3 * dout).sum().backward()

    assert torch.allclose(y1, y3, atol=1e-6, rtol=1e-6)
    assert torch.allclose(x1.grad, x3.grad, atol=1e-6, rtol=1e-6)
    assert torch.allclose(w1.grad, w3.grad, atol=1e-6, rtol=1e-6)


def test_e2e_f10_t2_04_ieee754_rne_corners_and_export_fail_closed(
    tmp_path: Path,
    synthetic_safetensors_bytes: Callable[..., bytes],
) -> None:
    """E2E-F10-T2-04: IEEE-754 RNE corner patterns & fail-closed export/verify checks."""
    import torch

    # Deterministic finite, tie-even, tie-odd, subnormal, signed-zero, and +/-inf bit patterns
    exact_u32 = [
        0x3F800000,  # 1.0 -> 0x3F80
        0x3F808000,  # tie-even -> 0x3F80
        0x3F818000,  # tie-odd -> 0x3F82
        0x00000001,  # subnormal -> 0x0000
        0x00000000,  # +0.0 -> 0x0000
        0x80000000,  # -0.0 -> 0x8000
        0x7F800000,  # +inf -> 0x7F80
        0xFF800000,  # -inf -> 0xFF80
    ]
    raw_exact = struct.pack(f"<{len(exact_u32)}I", *exact_u32)
    py_exact = glm5_patches.f32_bytes_to_bf16_bytes(raw_exact, use_torch=False)
    pt_exact = glm5_patches.f32_bytes_to_bf16_bytes(raw_exact, use_torch=True)
    ref_exact = (
        torch.frombuffer(bytearray(raw_exact), dtype=torch.float32)
        .to(torch.bfloat16)
        .contiguous()
        .view(torch.uint8)
        .numpy()
        .tobytes()
    )
    assert py_exact == pt_exact == ref_exact
    assert list(struct.unpack(f"<{len(exact_u32)}H", py_exact)) == [
        0x3F80,
        0x3F80,
        0x3F82,
        0x0000,
        0x0000,
        0x8000,
        0x7F80,
        0xFF80,
    ]

    # CPU-ISA-portable NaN preservation checks (never turning NaN into Inf)
    nan_u32 = [0x7FC00000, 0x7F800001, 0xFF800001, 0xFFC00000, 0x7FFFFFFF]
    raw_nan = struct.pack(f"<{len(nan_u32)}I", *nan_u32)
    for use_torch in (False, True):
        out_nan = glm5_patches.f32_bytes_to_bf16_bytes(raw_nan, use_torch=use_torch)
        for u16 in struct.unpack(f"<{len(nan_u32)}H", out_nan):
            as_f32 = struct.unpack("<f", struct.pack("<I", u16 << 16))[0]
            assert math.isnan(as_f32)
            assert (u16 & 0x7FC0) == 0x7FC0  # quiet-NaN preserved
            assert (u16 & 0x7FFF) != 0x7F80  # never Inf

    # Fail-closed GLM-5 export: vision key & lingering .forget_gate. key
    vis_glm = _make_glm5_full_suffix_hf_adapter(
        tmp_path / "glm_vis",
        synthetic_safetensors_bytes,
        extra_tensors={
            "base_model.model.model.visual.blocks.0.self_attn.q_proj.lora_A.weight": (
                "F32",
                [2, 2],
                struct.pack("<4f", 1.0, 2.0, 3.0, 4.0),
            )
        },
    )
    with pytest.raises(ValueError, match="[Vv]ision"):
        glm5_patches.export_glm5_vllm_adapter(vis_glm, tmp_path / "v_glm_vis")

    fg_glm = _make_glm5_full_suffix_hf_adapter(
        tmp_path / "glm_fg",
        synthetic_safetensors_bytes,
        extra_tensors={
            "base_model.model.model.language_model.layers.0.other.forget_gate.f_a_proj.lora_A.weight": (
                "F32",
                [2, 2],
                struct.pack("<4f", 1.0, 2.0, 3.0, 4.0),
            )
        },
    )
    with pytest.raises(ValueError, match="forget_gate"):
        glm5_patches.export_glm5_vllm_adapter(fg_glm, tmp_path / "v_glm_fg")

    # Fail-closed Inkling2 export: vision key & quantized expert key
    vis_ink = _make_inkling2_hf_adapter_for_export(
        tmp_path / "ink_vis",
        synthetic_safetensors_bytes,
        extra_tensors={
            "base_model.model.model.vision_tower.layers.0.self_attn.q_proj.linear.lora_A.weight": (
                "F32",
                [2, 2],
                struct.pack("<4f", 1.0, 2.0, 3.0, 4.0),
            )
        },
    )
    with pytest.raises(ValueError, match="[Vv]ision"):
        inkling2_patches.export_inkling2_vllm_adapter(vis_ink, tmp_path / "v_ink_vis")

    exp_ink = _make_inkling2_hf_adapter_for_export(
        tmp_path / "ink_exp",
        synthetic_safetensors_bytes,
        extra_tensors={
            "base_model.model.model.language_model.layers.0.mlp.experts.w13_weight.lora_A.weight": (
                "F32",
                [2, 2],
                struct.pack("<4f", 1.0, 2.0, 3.0, 4.0),
            )
        },
    )
    with pytest.raises(ValueError, match="expert"):
        inkling2_patches.export_inkling2_vllm_adapter(exp_ink, tmp_path / "v_ink_exp")

    # Tampered manifest / safetensors detection for both families
    ok_glm = _make_glm5_full_suffix_hf_adapter(tmp_path / "glm_ok", synthetic_safetensors_bytes)
    v_glm = tmp_path / "v_glm_ok"
    glm5_patches.export_glm5_vllm_adapter(ok_glm, v_glm)
    st_glm = v_glm / "adapter_model.safetensors"
    b_glm = bytearray(st_glm.read_bytes())
    b_glm[-1] ^= 0xFF
    st_glm.write_bytes(bytes(b_glm))
    with pytest.raises(ValueError, match="SHA-256"):
        glm5_patches.verify_glm5_vllm_adapter(v_glm)

    ok_ink = _make_inkling2_hf_adapter_for_export(
        tmp_path / "ink_ok", synthetic_safetensors_bytes, preset="attn5"
    )
    v_ink = tmp_path / "v_ink_ok"
    inkling2_patches.export_inkling2_vllm_adapter(ok_ink, v_ink)
    man_ink = v_ink / "remap_manifest.json"
    man_doc = json.loads(man_ink.read_text(encoding="utf-8"))
    man_doc["payload_sha256"] = "0" * 64
    man_ink.write_text(json.dumps(man_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="digest"):
        inkling2_patches.verify_inkling2_vllm_adapter(v_ink)


def test_e2e_f10_t2_05_chunked_lm_head_and_qtiled_attn_invalid_inputs() -> None:
    """E2E-F10-T2-05: total_valid=0 returns NaN; temperature <= 0 & q_tile_size < 1 raise ValueError."""
    import torch
    import torch.nn as nn

    lm_head = nn.Linear(16, 32, bias=False)
    h = torch.randn(5, 16)
    all_ignored = torch.full((5,), -100, dtype=torch.long)

    loss = inkling2_patches.chunked_lm_head_ce_loss(
        h, all_ignored, lm_head, logit_softcap=30.0, chunk_size=2
    )
    assert math.isnan(loss.item())

    targets = torch.zeros(5, dtype=torch.long)
    for bad_temp in (0.0, -1.0):
        with pytest.raises(ValueError, match="temperature"):
            inkling2_patches.chunked_lm_head_completion_logprobs(
                h, targets, lm_head, temperature=bad_temp, chunk_size=2
            )

    for bad_tile in (0, -2, False):
        with pytest.raises(ValueError, match="q_tile_size"):
            inkling2_patches.install_inkling2_mem_efficient_attention(q_tile_size=bad_tile)

    for bad_chunk in (0, -1, False):
        with pytest.raises(ValueError, match="chunk_size"):
            inkling2_patches.chunked_lm_head_ce_loss(h, all_ignored, lm_head, chunk_size=bad_chunk)
        with pytest.raises(ValueError, match="chunk_size"):
            inkling2_patches.chunked_lm_head_completion_logprobs(
                h, targets, lm_head, chunk_size=bad_chunk
            )
