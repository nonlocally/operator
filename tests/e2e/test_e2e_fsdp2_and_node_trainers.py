"""E2E tests for Features F11 & F12: FSDP2 Loader, RefAdapterSwapper, Node Trainers, & VLLMRustClient.

Covers:
  - ``E2E-F11-T1-01``..``E2E-F11-T1-05`` (Tier 1: NodeModelLoaderSpec, granular FSDP2
    ``layer.mlp``-before-``layer``, streaming FP8 & packed NVFP4/MXFP8 loaders,
    ``RefAdapterSwapper``, atomic FSDP2 GRPO checkpointing, custom spec plugin)
  - ``E2E-F11-T2-01``..``E2E-F11-T2-05`` (Tier 2: ``sdpa`` rejection & dtype preservation,
    streaming loader fail-closed checks, ``RefAdapterSwapper`` error recovery, rank-0
    error broadcast <2s, corrupt FSDP2 checkpoint & ``--resume``/``--init-adapter``)
  - ``E2E-F12-T1-01``..``E2E-F12-T1-05`` (Tier 1: ``DP=world_size`` SFT waves & loss math,
    ``evaluate_fsdp_sft`` + reload parity + backward, ``plan_grpo_waves`` & clean barrier,
    ``VLLMRustClient`` concurrent ``generate_batch`` + ``uint16`` + hot-reload probe,
    ``build_vllm_serve_command`` family defaults & ``tmpdir``)
  - ``E2E-F12-T2-01``..``E2E-F12-T2-05`` (Tier 2: single-rank fault in barrier without
    deadlock, DP weight/wave invalid inputs, non-loopback & ``fp8`` rejections,
    ``uint8`` >256 & range checks, prompt mismatch / post-EOS / HTTP 500 errors)
"""

from __future__ import annotations

import base64
import json
import math
import threading
import types
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from nlop.node_lora import (
    fsdp_grpo,
    fsdp_loader,
    fsdp_sft,
    inkling2_patches,
    vllm_rust_client,
)
from nlop.rl_lora.vllm_backend import (
    GLM5_FLASH_LAYOUT,
    MoERoutingLayout,
    VLLMRolloutError,
    encode_npy_bytes_u8,
    encode_npy_bytes_u16,
)
from tests.e2e.conftest import FakeVLLMServerState

# ---------------------------------------------------------------------------
# Local helpers (file-scoped; never modify shared conftest.py)
# ---------------------------------------------------------------------------


def _write_tiny_glm5_model_dir(model_dir: Path) -> Path:
    """Create a tiny real Glm5NextForConditionalGeneration checkpoint dir in tmp_path."""
    from safetensors.torch import save_file
    from transformers import (
        Glm5NextConfig,
        Glm5NextForConditionalGeneration,
        Glm5NextTextConfig,
        Glm5NextVisionConfig,
    )

    model_dir.mkdir(parents=True, exist_ok=True)
    tcfg = Glm5NextTextConfig(
        vocab_size=64,
        pad_token_id=0,
        hidden_size=32,
        intermediate_size=48,
        moe_intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        n_routed_experts=4,
        num_experts_per_tok=2,
        first_k_dense_replace=1,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        q_lora_rank=8,
        kv_lora_rank=8,
        qk_nope_head_dim=8,
        qk_rope_head_dim=0,
        v_head_dim=8,
        layer_types=["linear_attention", "full_attention"],
        mlp_layer_types=["dense", "sparse"],
    )
    vcfg = Glm5NextVisionConfig(
        depth=1,
        hidden_size=16,
        intermediate_size=32,
        num_heads=2,
        patch_size=4,
        temporal_patch_size=2,
        in_channels=3,
        out_hidden_size=32,
        spatial_merge_size=1,
    )
    cfg = Glm5NextConfig(text_config=tcfg, vision_config=vcfg)
    cfg.save_pretrained(model_dir)
    model = Glm5NextForConditionalGeneration(cfg)
    save_file(
        {k: v.contiguous() for k, v in model.state_dict().items()},
        str(model_dir / "model.safetensors"),
    )
    return model_dir


def _write_tiny_inkling2_config_dir(model_dir: Path) -> Path:
    """Create a tiny real Inkling2Config directory in tmp_path."""
    from transformers import Inkling2Config, Inkling2TextConfig, Inkling2VisionConfig

    model_dir.mkdir(parents=True, exist_ok=True)
    tcfg = Inkling2TextConfig(
        vocab_size=64,
        unpadded_vocab_size=64,
        pad_token_id=0,
        eos_token_id=2,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        n_routed_experts=4,
        num_experts_per_tok=2,
        layer_types=["sliding_attention", "full_attention"],
    )
    vcfg = Inkling2VisionConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        patch_size=4,
        image_size=16,
        text_hidden_size=32,
    )
    cfg = Inkling2Config(text_config=tcfg, vision_config=vcfg)
    cfg.save_pretrained(model_dir)
    return model_dir


_TINY_FSDP_CAUSALLM_CODE = """
import types
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model


class _TinyAttn(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.o_proj(torch.tanh(self.q_proj(x)))


class _TinyMLP(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.up_proj = nn.Linear(hidden, hidden * 2, bias=False)
        self.down_proj = nn.Linear(hidden * 2, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.up_proj(x)))


class _TinyLayer(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.self_attn = _TinyAttn(hidden)
        self.mlp = _TinyMLP(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.1 * self.self_attn(x)
        x = x + 0.1 * self.mlp(x)
        return x


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 16, num_layers: int = 2):
        super().__init__()
        self.config = types.SimpleNamespace(
            model_type="glm5_next", vocab_size=vocab, hidden_size=hidden
        )
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.embed_tokens = nn.Embedding(vocab, hidden)
        self.model.language_model.layers = nn.ModuleList(
            [_TinyLayer(hidden) for _ in range(num_layers)]
        )
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def get_input_embeddings(self):
        return self.model.language_model.embed_tokens

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        return {"input_ids": input_ids, **kwargs}

    def forward(self, input_ids: torch.Tensor, attention_mask=None, logits_to_keep: int = 0, **kwargs):
        del attention_mask, kwargs
        h = self.model.language_model.embed_tokens(input_ids)
        if self.training and torch.is_grad_enabled():
            h = h.detach().requires_grad_(True)
        for layer in self.model.language_model.layers:
            if self.training and torch.is_grad_enabled():
                h = torch.utils.checkpoint.checkpoint(layer, h, use_reentrant=False)
            else:
                h = layer(h)
        if isinstance(logits_to_keep, int) and logits_to_keep > 0:
            h = h[:, -logits_to_keep:, :]
        logits = self.lm_head(h)
        return types.SimpleNamespace(logits=logits)


def build_wrapped_fsdp_tiny(
    mesh, *, seed: int = 42, lora_rank: int = 4, reshard_after_forward: bool = False
):
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    torch.manual_seed(seed)
    base = _TinyCausalLM()
    for p in base.parameters():
        p.requires_grad_(False)
    lora_cfg = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_rank * 2,
        lora_dropout=0.0,
        target_modules=["q_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, lora_cfg)
    for n, p in model.named_parameters():
        if ".lora_" in n:
            p.data = p.data.to(torch.float32)
            p.requires_grad_(True)
        else:
            p.requires_grad_(False)
    if mesh is not None:
        mp_policy = MixedPrecisionPolicy(param_dtype=None, reduce_dtype=torch.float32)
        inner = model.get_base_model()
        for layer in inner.model.language_model.layers:
            fully_shard(
                layer.mlp,
                mesh=mesh,
                mp_policy=mp_policy,
                reshard_after_forward=reshard_after_forward,
            )
            fully_shard(
                layer,
                mesh=mesh,
                mp_policy=mp_policy,
                reshard_after_forward=reshard_after_forward,
            )
        fully_shard(
            model,
            mesh=mesh,
            mp_policy=mp_policy,
            reshard_after_forward=reshard_after_forward,
        )
    return model
"""


# ---------------------------------------------------------------------------
# Tier 1 — F11 Feature Coverage (E2E-F11-T1-01 .. E2E-F11-T1-05)
# ---------------------------------------------------------------------------


def test_e2e_f11_t1_01_node_loader_spec_and_build_fsdp2_granular_wrapping(
    tmp_path: Path,
    cpu_gloo_spawn: Callable[..., Any],
) -> None:
    """E2E-F11-T1-01: NodeModelLoaderSpec registry & build_fsdp2_lora_model layer.mlp-before-layer."""
    glm_spec = fsdp_loader.get_node_loader_spec("glm5_next")
    ink_spec = fsdp_loader.get_node_loader_spec("inkling2")
    assert glm_spec is fsdp_loader.GLM5_NEXT_NODE_LOADER
    assert ink_spec is fsdp_loader.INKLING2_NODE_LOADER

    model_dir = _write_tiny_glm5_model_dir(tmp_path / "tiny_glm5")
    out_dir = tmp_path / "rank_reports"
    out_dir.mkdir()

    script = f"""
import json
from pathlib import Path
import torch
import torch.distributed as dist
import torch.distributed.fsdp as fsdp_mod
from torch.distributed.fsdp import FSDPModule
from nlop.node_lora import fsdp_loader

def worker(rank, world_size, mesh):
    wrapped_order = []
    orig_fully_shard = fsdp_mod.fully_shard

    def _spy_fully_shard(module, *args, **kwargs):
        wrapped_order.append(id(module))
        return orig_fully_shard(module, *args, **kwargs)

    fsdp_mod.fully_shard = _spy_fully_shard
    try:
        built = fsdp_loader.build_fsdp2_lora_model(
            {str(model_dir)!r},
            mesh=mesh,
            device=torch.device("cpu"),
            lora_rank=4,
            lora_dropout=0.0,
            gradient_checkpointing=True,
            model_family="glm5_next",
            seed=77,
            rank=rank,
        )
    finally:
        fsdp_mod.fully_shard = orig_fully_shard

    model = built["model"]
    assert isinstance(model, FSDPModule)
    base = model.get_base_model()
    dec_layers = base.model.language_model.layers
    for layer in dec_layers:
        assert isinstance(layer.mlp, FSDPModule)
        assert isinstance(layer, FSDPModule)
        assert wrapped_order.index(id(layer.mlp)) < wrapped_order.index(id(layer))
        assert wrapped_order.index(id(layer)) < wrapped_order.index(id(model))

    # Strict FP32 modules/buffers & RoPE inv_freq stay FP32; base weights BF16 frozen; LoRA FP32 trainable
    strict_checked = 0
    bf16_checked = 0
    for name, param in model.named_parameters():
        if ".lora_" in name:
            assert param.dtype == torch.float32, name
            assert param.requires_grad is True, name
            assert "vision" not in name.lower() and "visual" not in name.lower()
        else:
            assert param.requires_grad is False, name
            if any(tok in name for tok in ("conv1d", "dt_bias", "A_log", "attn_hc.base", "attn_hc.scale", "ffn_hc.base", "ffn_hc.scale", "gate.weight")):
                assert param.dtype == torch.float32, (name, param.dtype)
                strict_checked += 1
            elif "input_layernorm.weight" in name or "q_proj.base_layer.weight" in name:
                assert param.dtype == torch.bfloat16, (name, param.dtype)
                bf16_checked += 1

    assert strict_checked >= 5
    assert bf16_checked >= 2
    rope = base.model.visual.rotary_pos_emb
    assert rope.inv_freq.dtype == torch.float32 and torch.isfinite(rope.inv_freq).all()
    assert rope.original_inv_freq.dtype == torch.float32 and torch.isfinite(rope.original_inv_freq).all()

    # Deterministic LoRA init across ranks
    gathered = fsdp_loader.gather_peft_lora_state_dict(model, rank=rank)
    if rank == 0:
        torch.save(gathered, {str(out_dir / "rank0_lora.pt")!r})
    dist.barrier()
    assert built["load_stats"]["tensors_loaded"] > 0
    (Path({str(out_dir)!r}) / f"ok_{{rank}}.txt").write_text("ok", encoding="utf-8")
"""
    res = cpu_gloo_spawn(script, world_size=2, timeout=30.0)
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert (out_dir / "ok_0.txt").is_file() and (out_dir / "ok_1.txt").is_file()


def test_e2e_f11_t1_02_streaming_fp8_and_packed_nvfp4_mxfp8_loaders(
    tmp_path: Path,
    cpu_gloo_spawn: Callable[..., Any],
) -> None:
    """E2E-F11-T1-02: Shard-grouped FP8->BF16 and packed NVFP4/MXFP8 streaming loaders on FSDP2."""
    import torch
    from safetensors.torch import save_file

    # 1. Build multi-shard FP8 checkpoint (with non-divisible dims, concat conv1d, forget_gate strip)
    fp8_dir = tmp_path / "fp8_ckpt"
    fp8_dir.mkdir()
    torch.manual_seed(1102)
    w_o = (torch.randn(150, 130) * 0.5).to(torch.float8_e4m3fn)
    s_o = torch.full((2, 2), 0.5, dtype=torch.float32)
    qc = torch.randn(16, 1, 4, dtype=torch.float32)
    kc = torch.randn(16, 1, 4, dtype=torch.float32)
    vc = torch.randn(16, 1, 4, dtype=torch.float32)
    fg = torch.randn(8, 16, dtype=torch.bfloat16)
    e_bias = torch.randn(4, dtype=torch.float32)

    s1 = {
        "model.language_model.layers.0.self_attn.o_proj.weight": w_o,
        "model.language_model.layers.0.self_attn.q_conv1d.weight": qc,
        "model.language_model.layers.0.self_attn.k_conv1d.weight": kc,
        "model.language_model.layers.0.self_attn.f_a_proj.weight": fg,
    }
    s2 = {
        "model.language_model.layers.0.self_attn.o_proj.weight_scale_inv": s_o,
        "model.language_model.layers.0.self_attn.v_conv1d.weight": vc,
        "model.language_model.layers.0.mlp.gate.e_score_correction_bias": e_bias,
    }
    save_file(s1, str(fp8_dir / "model-00001-of-00002.safetensors"))
    save_file(s2, str(fp8_dir / "model-00002-of-00002.safetensors"))
    wm = {k: "model-00001-of-00002.safetensors" for k in s1}
    wm.update({k: "model-00002-of-00002.safetensors" for k in s2})
    (fp8_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": wm}, indent=2), encoding="utf-8"
    )

    # 2. Build multi-shard Inkling2 packed NVFP4 + MXFP8 + MTP + unpad checkpoint
    ink_dir = tmp_path / "ink_ckpt"
    ink_dir.mkdir()
    num_e, hid, inter, pad_v, unpad_v = 4, 32, 32, 80, 64
    ink_s1 = {
        "model.llm.embed.weight": torch.randn(pad_v, hid, dtype=torch.bfloat16),
        "model.llm.unembed.weight": torch.randn(pad_v, hid, dtype=torch.bfloat16),
        "model.llm.attn_res.attn_queries.0": torch.randn(hid, dtype=torch.float32),
        "model.llm.layers.0.mlp.experts.w13_weight": torch.randint(
            0, 256, (num_e, 2 * inter, hid // 2), dtype=torch.uint8
        ),
        "model.llm.layers.0.mlp.experts.w13_weight_scale": torch.ones(
            num_e, 2 * inter, hid // 16, dtype=torch.float8_e4m3fn
        ),
        "model.llm.layers.0.mlp.experts.w13_weight_amax": torch.ones(num_e, dtype=torch.float32),
        "model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator": torch.tensor(
            [2688.0], dtype=torch.float32
        ),
        "model.llm.layers.0.mlp.experts.w2_weight": torch.randint(
            0, 256, (num_e, hid, inter // 2), dtype=torch.uint8
        ),
        "model.llm.layers.0.mlp.experts.w2_weight_scale": torch.ones(
            num_e, hid, inter // 16, dtype=torch.float8_e4m3fn
        ),
        "model.llm.layers.0.mlp.experts.w2_weight_amax": torch.ones(num_e, dtype=torch.float32),
        "model.llm.layers.0.mlp.experts.w2_weight_outer_scale_denominator": torch.tensor(
            [2688.0], dtype=torch.float32
        ),
    }
    ink_s2 = {
        "model.llm.layers.1.mlp.experts.w13_weight": torch.ones(
            num_e, 2 * inter, hid, dtype=torch.float8_e4m3fn
        ),
        "model.llm.layers.1.mlp.experts.w13_weight_scale": torch.full(
            (num_e, 2 * inter, hid // 32), 127, dtype=torch.uint8
        ),
        "model.llm.layers.1.mlp.experts.w2_weight": torch.ones(
            num_e, hid, inter, dtype=torch.float8_e4m3fn
        ),
        "model.llm.layers.1.mlp.experts.w2_weight_scale": torch.full(
            (num_e, hid, inter // 32), 127, dtype=torch.uint8
        ),
        "model.visual.backbone.layers.0.ln_1.weight": torch.randn(16, 16, dtype=torch.bfloat16),
    }
    ink_mtp = {"mtp.head.weight": torch.zeros(4, 4, dtype=torch.float32)}
    save_file(ink_s1, str(ink_dir / "model-00001-of-00002.safetensors"))
    save_file(ink_s2, str(ink_dir / "model-00002-of-00002.safetensors"))
    save_file(ink_mtp, str(ink_dir / "mtp.safetensors"))
    iwm = {k: "model-00001-of-00002.safetensors" for k in ink_s1}
    iwm.update({k: "model-00002-of-00002.safetensors" for k in ink_s2})
    iwm.update({k: "mtp.safetensors" for k in ink_mtp})
    (ink_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": iwm}, indent=2), encoding="utf-8"
    )
    (ink_dir / "hf_quant_config.json").write_text(
        json.dumps(
            {
                "model": {
                    "parameter_groups": [
                        {
                            "compute_dtype": "nvfp4",
                            "tensors": ["model.llm.layers.0.mlp.experts.w13_weight"],
                        },
                        {
                            "compute_dtype": "mxfp8",
                            "tensors": ["model.llm.layers.1.mlp.experts.w13_weight"],
                        },
                    ]
                }
            }
        ),
        encoding="utf-8",
    )

    script = f"""
import types
import torch
import torch.nn as nn
from safetensors.torch import load_file
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from nlop.node_lora import fsdp_loader, inkling2_patches

class _MiniRoPE(nn.Module):
    def __init__(self, d=8):
        super().__init__()
        self.register_buffer("inv_freq", torch.empty(d, dtype=torch.float32), persistent=False)
        self.register_buffer("original_inv_freq", torch.empty(d, dtype=torch.float32), persistent=False)

class _FP8Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        l0 = nn.Module()
        l0.self_attn = nn.Module()
        l0.self_attn.o_proj = nn.Module()
        l0.self_attn.o_proj.weight = nn.Parameter(torch.empty(150, 130, dtype=torch.bfloat16), requires_grad=False)
        l0.self_attn.conv1d = nn.Module()
        l0.self_attn.conv1d.weight = nn.Parameter(torch.empty(48, 1, 4, dtype=torch.float32), requires_grad=False)
        l0.self_attn.forget_gate = nn.Module()
        l0.self_attn.forget_gate.f_a_proj = nn.Module()
        l0.self_attn.forget_gate.f_a_proj.weight = nn.Parameter(torch.empty(8, 16, dtype=torch.bfloat16), requires_grad=False)
        l0.mlp = nn.Module()
        l0.mlp.gate = nn.Module()
        l0.mlp.gate.register_buffer("e_score_correction_bias", torch.empty(4, dtype=torch.float32), persistent=True)
        self.model.language_model.layers = nn.ModuleList([l0])
        self.model.visual = nn.Module()
        self.model.visual.rotary_pos_emb = _MiniRoPE(4)

class _InkModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = types.SimpleNamespace(
            vision_config=types.SimpleNamespace(rope_parameters={{"rope_theta": 10000.0}})
        )
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.embed_tokens = nn.Embedding({pad_v}, {hid})
        self.model.language_model.embed_tokens.weight.requires_grad_(False)
        l0 = nn.Module()
        l0.mlp = nn.Module()
        l0.mlp.experts = inkling2_patches.make_inkling2_quantized_frozen_experts(
            num_experts={num_e}, hidden_dim={hid}, intermediate_dim={inter}, quant_mode="nvfp4"
        )
        l1 = nn.Module()
        l1.attention_input = nn.Module()
        l1.attention_input.query = nn.Parameter(torch.empty({hid}, dtype=torch.float32), requires_grad=False)
        l1.mlp = nn.Module()
        l1.mlp.experts = inkling2_patches.make_inkling2_quantized_frozen_experts(
            num_experts={num_e}, hidden_dim={hid}, intermediate_dim={inter}, quant_mode="mxfp8"
        )
        self.model.language_model.layers = nn.ModuleList([l0, l1])
        self.model.vision_tower = nn.Module()
        v0 = nn.Module()
        v0.layernorm_before = nn.Linear(16, 16, bias=False)
        v0.layernorm_before.weight.requires_grad_(False)
        self.model.vision_tower.layers = nn.ModuleList([v0])
        self.model.vision_tower.rotary_emb = _MiniRoPE(4)
        self.lm_head = nn.Linear({hid}, {unpad_v}, bias=False)
        self.lm_head.weight.requires_grad_(False)

def worker(rank, world_size, mesh):
    mp_policy = MixedPrecisionPolicy(param_dtype=None, reduce_dtype=torch.float32)

    # Part A: FP8 streaming loader
    with torch.device("meta"):
        m_fp8 = _FP8Model()
    fully_shard(m_fp8.model.language_model.layers[0].mlp, mesh=mesh, mp_policy=mp_policy)
    fully_shard(m_fp8.model.language_model.layers[0], mesh=mesh, mp_policy=mp_policy)
    fully_shard(m_fp8, mesh=mesh, mp_policy=mp_policy)
    m_fp8.to_empty(device="cpu")
    fp8_stats = fsdp_loader.load_fp8_checkpoint_into_fsdp2(
        m_fp8, {str(fp8_dir)!r}, device=torch.device("cpu"), rank=rank
    )
    assert fp8_stats["fp8_dequantized"] == 1
    assert any("rotary_pos_emb.inv_freq" in b for b in fp8_stats["recomputed_buffers"])
    assert m_fp8.model.visual.rotary_pos_emb.inv_freq.dtype == torch.float32
    s1_raw = load_file({str(fp8_dir / "model-00001-of-00002.safetensors")!r})
    s2_raw = load_file({str(fp8_dir / "model-00002-of-00002.safetensors")!r})
    expected_o = fsdp_loader.dequantize_fp8_blockwise(
        s1_raw["model.language_model.layers.0.self_attn.o_proj.weight"],
        s2_raw["model.language_model.layers.0.self_attn.o_proj.weight_scale_inv"],
    )
    got_o = m_fp8.model.language_model.layers[0].self_attn.o_proj.weight.full_tensor()
    assert torch.equal(got_o, expected_o)
    expected_conv = torch.cat(
        [
            s1_raw["model.language_model.layers.0.self_attn.q_conv1d.weight"],
            s1_raw["model.language_model.layers.0.self_attn.k_conv1d.weight"],
            s2_raw["model.language_model.layers.0.self_attn.v_conv1d.weight"],
        ],
        dim=0,
    )
    got_conv = m_fp8.model.language_model.layers[0].self_attn.conv1d.weight.full_tensor()
    assert torch.allclose(got_conv, expected_conv, atol=1e-6)

    # Part B: Packed NVFP4/MXFP8 streaming loader
    with torch.device("meta"):
        m_ink = _InkModel()
    for lyr in m_ink.model.language_model.layers:
        fully_shard(lyr.mlp, mesh=mesh, mp_policy=mp_policy)
        fully_shard(lyr, mesh=mesh, mp_policy=mp_policy)
    fully_shard(m_ink, mesh=mesh, mp_policy=mp_policy)
    m_ink.to_empty(device="cpu")
    ink_stats = inkling2_patches.load_inkling2_quantized_checkpoint_into_fsdp2(
        m_ink, {str(ink_dir)!r}, device=torch.device("cpu"), config=m_ink.config, rank=rank
    )
    assert ink_stats["mtp_keys_skipped"] == 1
    assert ink_stats["packed_quantized_tensors_loaded"] == 8
    assert m_ink.model.language_model.layers[0].mlp.experts.w13_weight.to_local().dtype == torch.uint8
    assert m_ink.model.language_model.layers[1].mlp.experts.w13_weight.to_local().dtype == torch.float8_e4m3fn
    assert tuple(m_ink.lm_head.weight.shape) == ({unpad_v}, {hid})
    assert m_ink.model.vision_tower.rotary_emb.inv_freq.dtype == torch.float32
    assert torch.isfinite(m_ink.model.vision_tower.rotary_emb.inv_freq).all()
"""
    res = cpu_gloo_spawn(script, world_size=2, timeout=30.0)
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def test_e2e_f11_t1_03_ref_adapter_swapper_inplace_swap_and_restore(
    tmp_path: Path,
    cpu_gloo_spawn: Callable[..., Any],
) -> None:
    """E2E-F11-T1-03: RefAdapterSwapper swaps local FSDP2 DTensor shards and restores bit-for-bit."""
    ref_dir = tmp_path / "ref_adapter"
    policy_dir = tmp_path / "policy_adapter"

    script = f"""
import torch
from nlop.node_lora import fsdp_loader
{_TINY_FSDP_CAUSALLM_CODE}

def worker(rank, world_size, mesh):
    ref_model = build_wrapped_fsdp_tiny(mesh, seed=101, reshard_after_forward=True)
    with torch.no_grad():
        for n, p in ref_model.named_parameters():
            if ".lora_B." in n:
                p.to_local().fill_(0.25)
    fsdp_loader.gather_and_save_peft_adapter(ref_model, {str(ref_dir)!r}, rank=rank)

    policy_model = build_wrapped_fsdp_tiny(mesh, seed=101, reshard_after_forward=True)
    with torch.no_grad():
        for n, p in policy_model.named_parameters():
            if ".lora_A." in n:
                p.to_local().mul_(0.5)
            elif ".lora_B." in n:
                p.to_local().fill_(-0.35)
    fsdp_loader.gather_and_save_peft_adapter(policy_model, {str(policy_dir)!r}, rank=rank)

    x = torch.tensor([[1, 5, 9, 13]], dtype=torch.long)
    policy_model.eval()
    ref_model.eval()
    with torch.no_grad():
        ref_logits = ref_model(x).logits.clone()
        pol_logits_before = policy_model(x).logits.clone()
    assert not torch.allclose(ref_logits, pol_logits_before, atol=1e-4)

    swapper = fsdp_loader.RefAdapterSwapper(
        policy_model, ref_adapter_dir={str(ref_dir)!r}, pin_memory=True
    )
    assert swapper.active is False
    assert swapper.param_count == 8

    orig_locals = {{
        n: p.to_local().detach().clone()
        for n, p in policy_model.named_parameters()
        if p.requires_grad
    }}

    with swapper.use_ref():
        assert swapper.active is True
        with torch.no_grad():
            swapped_logits = policy_model(x).logits.clone()
        assert torch.allclose(swapped_logits, ref_logits, atol=1e-5, rtol=1e-5)

    assert swapper.active is False
    for n, p in policy_model.named_parameters():
        if p.requires_grad:
            assert torch.equal(p.to_local(), orig_locals[n])

    with torch.no_grad():
        pol_logits_after = policy_model(x).logits.clone()
    assert torch.equal(pol_logits_after, pol_logits_before)
"""
    res = cpu_gloo_spawn(script, world_size=2, timeout=30.0)
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def test_e2e_f11_t1_04_atomic_fsdp2_grpo_checkpoint_save_inspect_and_resume(
    tmp_path: Path,
    cpu_gloo_spawn: Callable[..., Any],
) -> None:
    """E2E-F11-T1-04: Atomic FSDP2 GRPO checkpoint save, inspect, and exact --resume across 2 ranks."""
    ckpt_dir = tmp_path / "ckpt_step_1"
    ref_dir = tmp_path / "ref_adapter"

    script = f"""
import random
import torch
import torch.distributed as dist
from nlop.node_lora import fsdp_loader
{_TINY_FSDP_CAUSALLM_CODE}

def worker(rank, world_size, mesh):
    model = build_wrapped_fsdp_tiny(mesh, seed=11)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if ".lora_B." in n:
                p.to_local().fill_(0.15)
    fsdp_loader.gather_and_save_peft_adapter(model, {str(ref_dir)!r}, rank=rank)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda s: 0.9 ** s)

    # Take 1 real optimizer step so AdamW has non-zero DTensor exp_avg / exp_avg_sq moments
    x = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    loss = model(x).logits.pow(2).mean()
    loss.backward()
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)

    identity = {{"workflow": "node_online_grpo", "model_family": "glm5_next", "world_size": world_size, "seed": 42}}
    state = {{
        "global_step": 1,
        "policy_version": 1,
        "optimizer_steps": 1,
        "curriculum_cursor": 3,
        "curriculum_order": [0, 1, 2, 3, 4, 5],
        "epoch": 0,
        "ref_mode": "ref_adapter",
    }}

    random.seed(1234 + rank)
    torch.manual_seed(5678 + rank)
    saved_lora = {{n: p.to_local().detach().clone() for n, p in model.named_parameters() if p.requires_grad}}
    saved_opt_local = {{
        i: {{k: (v.to_local().detach().clone() if hasattr(v, "to_local") else v.clone()) for k, v in opt.state[p].items()}}
        for i, p in enumerate(trainable)
    }}
    saved_last_epoch = sched.state_dict()["last_epoch"]

    fsdp_loader.save_fsdp_grpo_checkpoint(
        {str(ckpt_dir)!r},
        model=model,
        optimizer=opt,
        scheduler=sched,
        state=state,
        identity=identity,
        rank=rank,
        ref_adapter_dir={str(ref_dir)!r},
    )
    expected_rand_torch = torch.rand(4)
    expected_rand_py = random.random()

    dist.barrier()
    inspected = fsdp_loader.inspect_fsdp_grpo_checkpoint({str(ckpt_dir)!r}, expected_identity=identity)
    assert inspected["state"]["global_step"] == 1

    # Dirty live weights, optimizer moments, scheduler, and RNG
    with torch.no_grad():
        for p in trainable:
            p.to_local().zero_()
    for p in trainable:
        for k, v in opt.state[p].items():
            if hasattr(v, "to_local"):
                v.to_local().zero_()
    sched.load_state_dict({{"last_epoch": 99, "lr_lambdas": [None]}})
    _ = torch.rand(10)
    _ = random.random()

    loaded = fsdp_loader.load_fsdp_grpo_checkpoint(
        {str(ckpt_dir)!r},
        model=model,
        optimizer=opt,
        scheduler=sched,
        expected_identity=identity,
        device=torch.device("cpu"),
    )
    assert loaded["state"]["global_step"] == 1
    assert sched.state_dict()["last_epoch"] == saved_last_epoch
    for n, p in model.named_parameters():
        if p.requires_grad:
            assert torch.equal(p.to_local(), saved_lora[n])
    for i, p in enumerate(trainable):
        for k, prev_v in saved_opt_local[i].items():
            cur = opt.state[p][k]
            cur_v = cur.to_local() if hasattr(cur, "to_local") else cur
            assert torch.equal(cur_v, prev_v), (i, k)

    # Note: rank-0 rng.pt was saved on rank 0; verify rank 0 restores exact RNG stream
    if rank == 0:
        assert torch.equal(torch.rand(4), expected_rand_torch)
        assert random.random() == expected_rand_py
"""
    res = cpu_gloo_spawn(script, world_size=2, timeout=30.0)
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def test_e2e_f11_t1_05_custom_register_node_loader_spec_plugin() -> None:
    """E2E-F11-T1-05: Custom NodeModelLoaderSpec registration and lookup."""
    called: list[str] = []
    custom_name = "custom_moe_e2e"
    custom_spec = fsdp_loader.NodeModelLoaderSpec(
        family_name=custom_name,
        default_attn_implementation="eager",
        select_lora_targets=lambda _m, **_kw: called.append("targets") or ["q_proj"],
        pre_build_patch=lambda **_kw: called.append("pre") or True,
        load_weights_into_fsdp2=lambda *_a, **_kw: {"tensors_loaded": 1},
        export_vllm_adapter=lambda *_a, **_kw: {"format": "custom"},
        verify_vllm_adapter=lambda *_a, **_kw: {"verified": True},
        recompute_non_persistent_buffers=lambda *_a, **_kw: [],
    )
    try:
        fsdp_loader.register_node_loader_spec(custom_spec)
        resolved = fsdp_loader.get_node_loader_spec(custom_name)
        assert resolved is custom_spec
        assert resolved.pre_build_patch() is True
        assert resolved.select_lora_targets(object()) == ["q_proj"]
        assert resolved.verify_vllm_adapter(Path(".")) == {"verified": True}
        assert called == ["pre", "targets"]
    finally:
        fsdp_loader.NODE_LOADER_SPECS.pop(custom_name, None)

    with pytest.raises(ValueError, match="does not have a registered node FSDP2 loader"):
        fsdp_loader.get_node_loader_spec(custom_name)


# ---------------------------------------------------------------------------
# Tier 2 — F11 Boundary & Fail-Closed Cases (E2E-F11-T2-01 .. E2E-F11-T2-05)
# ---------------------------------------------------------------------------


def test_e2e_f11_t2_01_post_cast_meta_patch_dtype_preservation_and_sdpa_rejection(
    tmp_path: Path,
) -> None:
    """E2E-F11-T2-01: sdpa rejected on inkling2; packed expert dtypes stay uncast after _cast_meta_model_dtypes."""
    import torch
    import torch.nn as nn

    # (a) Reject sdpa on inkling2
    ink_cfg_dir = _write_tiny_inkling2_config_dir(tmp_path / "ink_cfg")
    with pytest.raises(ValueError, match="sdpa"):
        fsdp_loader.build_fsdp2_lora_model(
            ink_cfg_dir,
            mesh=None,
            device=torch.device("cpu"),
            attn_implementation="sdpa",
            model_family="inkling2",
        )

    # (b) Packed expert dtypes remain uint8/float8_e4m3fn/float32 after _cast_meta_model_dtypes + install
    class _DummyExperts(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.empty((4, 64, 32), dtype=torch.float32))
            self.down_proj = nn.Parameter(torch.empty((4, 32, 32), dtype=torch.float32))

    class _DummyLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.Linear(32, 32, bias=False)
            self.mlp = nn.Module()
            self.mlp.experts = _DummyExperts()

    class _DummyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.language_model = nn.Module()
            self.model.language_model.layers = nn.ModuleList([_DummyLayer(), _DummyLayer()])

    cfg = types.SimpleNamespace(
        text_config=types.SimpleNamespace(
            n_routed_experts=4, hidden_size=32, moe_intermediate_size=32
        )
    )
    with torch.device("meta"):
        base = _DummyModel()
        fsdp_loader._cast_meta_model_dtypes(base)
        inkling2_patches.install_inkling2_quantized_experts(
            base, cfg, nvfp4_layers=[0], mxfp8_layers=[1]
        )

    assert base.model.language_model.layers[0].norm.weight.dtype == torch.bfloat16
    e0 = base.model.language_model.layers[0].mlp.experts
    assert e0.w13_weight.dtype == torch.uint8
    assert e0.w13_weight_scale.dtype == torch.float8_e4m3fn
    assert e0.w13_weight_amax.dtype == torch.float32
    assert e0.w13_weight_outer_scale_denominator.dtype == torch.float32
    e1 = base.model.language_model.layers[1].mlp.experts
    assert e1.w13_weight.dtype == torch.float8_e4m3fn
    assert e1.w13_weight_scale.dtype == torch.uint8


def test_e2e_f11_t2_02_streaming_loader_fail_closed_missing_or_mismatched(tmp_path: Path) -> None:
    """E2E-F11-T2-02: Missing _scale_inv, missing persistent param, or packed dtype mismatch fails closed."""
    import torch
    import torch.nn as nn
    from safetensors.torch import save_file

    class _MinFP8(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer0 = nn.Linear(16, 16, bias=False)
            self.norm = nn.Linear(16, 16, bias=False)

    # (a) FP8 without _scale_inv
    no_scale = tmp_path / "no_scale"
    no_scale.mkdir()
    save_file(
        {
            "layer0.weight": torch.ones(16, 16, dtype=torch.float8_e4m3fn),
            "norm.weight": torch.ones(16, 16, dtype=torch.bfloat16),
        },
        str(no_scale / "model.safetensors"),
    )
    with pytest.raises(RuntimeError, match="_scale_inv"):
        fsdp_loader.load_fp8_checkpoint_into_fsdp2(_MinFP8(), no_scale, device=torch.device("cpu"))

    # (b) Missing 1 persistent layer norm weight
    missing_norm = tmp_path / "missing_norm"
    missing_norm.mkdir()
    save_file(
        {"layer0.weight": torch.ones(16, 16, dtype=torch.bfloat16)},
        str(missing_norm / "model.safetensors"),
    )
    with pytest.raises(RuntimeError, match="missed 1 persistent"):
        fsdp_loader.load_fp8_checkpoint_into_fsdp2(
            _MinFP8(), missing_norm, device=torch.device("cpu")
        )

    # (c) Inkling2 packed w13_weight saved as BF16 instead of uint8
    class _MinPacked(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.language_model = nn.Module()
            l0 = nn.Module()
            l0.mlp = nn.Module()
            l0.mlp.experts = inkling2_patches.make_inkling2_quantized_frozen_experts(
                num_experts=2, hidden_dim=32, intermediate_dim=32, quant_mode="nvfp4"
            )
            self.model.language_model.layers = nn.ModuleList([l0])

    bad_packed = tmp_path / "bad_packed"
    bad_packed.mkdir()
    save_file(
        {
            "model.llm.layers.0.mlp.experts.w13_weight": torch.ones(
                2, 64, 16, dtype=torch.bfloat16
            ),
            "model.llm.layers.0.mlp.experts.w13_weight_scale": torch.ones(
                2, 64, 2, dtype=torch.float8_e4m3fn
            ),
            "model.llm.layers.0.mlp.experts.w13_weight_amax": torch.ones(2, dtype=torch.float32),
            "model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator": torch.tensor(
                [2688.0]
            ),
            "model.llm.layers.0.mlp.experts.w2_weight": torch.zeros(2, 32, 16, dtype=torch.uint8),
            "model.llm.layers.0.mlp.experts.w2_weight_scale": torch.ones(
                2, 32, 2, dtype=torch.float8_e4m3fn
            ),
            "model.llm.layers.0.mlp.experts.w2_weight_amax": torch.ones(2, dtype=torch.float32),
            "model.llm.layers.0.mlp.experts.w2_weight_outer_scale_denominator": torch.tensor(
                [2688.0]
            ),
        },
        str(bad_packed / "model.safetensors"),
    )
    with pytest.raises(RuntimeError, match="dtype mismatch"):
        inkling2_patches.load_inkling2_quantized_checkpoint_into_fsdp2(
            _MinPacked(), bad_packed, device=torch.device("cpu")
        )


def test_e2e_f11_t2_03_ref_adapter_swapper_exception_recovery_and_validation(
    tmp_path: Path,
    cpu_gloo_spawn: Callable[..., Any],
) -> None:
    """E2E-F11-T2-03: RefAdapterSwapper exception restore, double-swap guard, & key/shape errors."""
    ref_dir = tmp_path / "ref_dir"

    script = f"""
import pytest
import torch
from nlop.node_lora import fsdp_loader
{_TINY_FSDP_CAUSALLM_CODE}

def worker(rank, world_size, mesh):
    ref_model = build_wrapped_fsdp_tiny(mesh, seed=1)
    with torch.no_grad():
        for n, p in ref_model.named_parameters():
            if ".lora_B." in n:
                p.to_local().fill_(0.5)
    fsdp_loader.gather_and_save_peft_adapter(ref_model, {str(ref_dir)!r}, rank=rank)

    pol_model = build_wrapped_fsdp_tiny(mesh, seed=2)
    with torch.no_grad():
        for n, p in pol_model.named_parameters():
            if ".lora_B." in n:
                p.to_local().fill_(-0.25)

    orig_locals = {{n: p.to_local().detach().clone() for n, p in pol_model.named_parameters() if p.requires_grad}}
    swapper = fsdp_loader.RefAdapterSwapper(pol_model, ref_adapter_dir={str(ref_dir)!r}, pin_memory=True)

    # (a) Exception inside use_ref() restores policy weights in finally
    with pytest.raises(RuntimeError, match="injected_kl_error"):
        with swapper.use_ref():
            assert swapper.active is True
            # (b) Double swap_to_ref raises RuntimeError
            with pytest.raises(RuntimeError, match="already swapped"):
                swapper.swap_to_ref()
            raise RuntimeError("injected_kl_error")

    assert swapper.active is False
    for n, p in pol_model.named_parameters():
        if p.requires_grad:
            assert torch.equal(p.to_local(), orig_locals[n])

    # (c) Vision key, unmatched key, and wrong shape fail closed
    full_ref = fsdp_loader.gather_peft_lora_state_dict(ref_model, rank=0)
    if rank == 0:
        with pytest.raises(ValueError, match="[Vv]ision"):
            fsdp_loader.RefAdapterSwapper(
                pol_model,
                ref_state_dict={{**full_ref, "base_model.model.vision.q.lora_A.weight": torch.zeros(2, 2)}},
                pin_memory=False,
            )
        with pytest.raises(ValueError, match="unmatched"):
            fsdp_loader.RefAdapterSwapper(
                pol_model,
                ref_state_dict={{**full_ref, "base_model.model.extra.k.lora_A.weight": torch.zeros(2, 2)}},
                pin_memory=False,
            )
        first_k = next(iter(full_ref))
        bad_shape = dict(full_ref)
        bad_shape[first_k] = torch.zeros(1, 1)
        with pytest.raises((ValueError, RuntimeError)):
            fsdp_loader.RefAdapterSwapper(pol_model, ref_state_dict=bad_shape, pin_memory=False)
"""
    res = cpu_gloo_spawn(script, world_size=2, timeout=30.0)
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def test_e2e_f11_t2_04_rank0_exception_broadcast_prevents_gloo_hang(
    tmp_path: Path,
    cpu_gloo_spawn: Callable[..., Any],
) -> None:
    """E2E-F11-T2-04: Rank-0 error propagates to rank 1 via broadcast_object_list in < 2s."""
    ckpt_dir = tmp_path / "ckpt_fail"
    timing_dir = tmp_path / "timing"
    timing_dir.mkdir()

    script = f"""
import time
from pathlib import Path
import torch
import torch.distributed as dist
from nlop.node_lora import fsdp_loader
{_TINY_FSDP_CAUSALLM_CODE}

def worker(rank, world_size, mesh):
    model = build_wrapped_fsdp_tiny(mesh, seed=10)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda _s: 1.0)
    identity = {{"workflow": "node_online_grpo", "model_family": "glm5_next", "world_size": world_size}}
    state = {{
        "global_step": 1,
        "policy_version": 1,
        "optimizer_steps": 1,
        "curriculum_cursor": 1,
        "curriculum_order": [0, 1],
        "epoch": 0,
        "ref_mode": "disable_adapter",
    }}

    def _failing_adapter_saver(_m, _dst):
        raise RuntimeError("disk full")

    dist.barrier()
    t0 = time.monotonic()
    caught = None
    try:
        fsdp_loader.save_fsdp_grpo_checkpoint(
            {str(ckpt_dir)!r},
            model=model,
            optimizer=opt,
            scheduler=sched,
            state=state,
            identity=identity,
            rank=rank,
            adapter_saver=_failing_adapter_saver,
        )
    except RuntimeError as exc:
        caught = str(exc)
    elapsed = time.monotonic() - t0
    assert caught is not None and "disk full" in caught, (rank, caught)
    (Path({str(timing_dir)!r}) / f"rank_{{rank}}.txt").write_text(f"{{elapsed:.6f}}", encoding="utf-8")
"""
    res = cpu_gloo_spawn(script, world_size=2, timeout=30.0)
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    for r in (0, 1):
        elapsed = float((timing_dir / f"rank_{r}.txt").read_text(encoding="utf-8"))
        assert elapsed < 2.0, f"Rank {r} took {elapsed:.3f}s (>= 2.0s) to propagate rank-0 fault"


def test_e2e_f11_t2_05_corrupt_fsdp2_checkpoint_and_resume_init_incompatibility(
    tmp_path: Path,
    cpu_gloo_spawn: Callable[..., Any],
) -> None:
    """E2E-F11-T2-05: Corrupt FSDP2 ckpt fails before mutating state; --resume + --init-adapter rejected."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "train.jsonl").write_text('{"id":"t1","prompt":"hello","split":"train"}\n')
    with pytest.raises(SystemExit) as exc_info:
        fsdp_grpo.arguments(
            [
                "--model",
                "org/model",
                "--output-dir",
                str(tmp_path / "out"),
                "--data-dir",
                str(data_dir),
                "--resume",
                str(tmp_path / "r"),
                "--init-adapter",
                str(tmp_path / "i"),
            ]
        )
    assert exc_info.value.code == 2

    ckpt_ok = tmp_path / "ckpt_ok"
    ckpt_bad_opt = tmp_path / "ckpt_bad_opt"
    ckpt_bad_sched = tmp_path / "ckpt_bad_sched"

    script = f"""
import hashlib, json, shutil
from pathlib import Path
import pytest
import torch
from nlop.node_lora import fsdp_loader
from nlop.rl_lora.checkpoint import CheckpointError
{_TINY_FSDP_CAUSALLM_CODE}

def _resign_manifest(ckpt_path: Path) -> None:
    mpath = ckpt_path / "manifest.json"
    man = json.loads(mpath.read_text(encoding="utf-8"))
    for rel, rec in man["files"].items():
        raw = (ckpt_path / rel).read_bytes()
        rec["bytes"] = len(raw)
        rec["sha256"] = hashlib.sha256(raw).hexdigest()
    mpath.write_text(json.dumps(man, indent=2, sort_keys=True) + "\\n", encoding="utf-8")

def worker(rank, world_size, mesh):
    model = build_wrapped_fsdp_tiny(mesh, seed=19)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda _s: 1.0)
    x = torch.tensor([[1, 2, 3]], dtype=torch.long)
    model(x).logits.pow(2).mean().backward()
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)

    identity = {{"workflow": "node_online_grpo", "model_family": "glm5_next", "world_size": world_size}}
    state = {{
        "global_step": 1,
        "policy_version": 1,
        "optimizer_steps": 1,
        "curriculum_cursor": 1,
        "curriculum_order": [0, 1],
        "epoch": 0,
        "ref_mode": "disable_adapter",
    }}

    # Missing ref_adapter_dir when ref_mode="ref_adapter" fails closed
    with pytest.raises((CheckpointError, RuntimeError), match="ref_adapter_dir"):
        fsdp_loader.save_fsdp_grpo_checkpoint(
            {str(tmp_path / "ckpt_missing_ref")!r},
            model=model,
            optimizer=opt,
            scheduler=sched,
            state={{**state, "ref_mode": "ref_adapter"}},
            identity=identity,
            rank=rank,
            ref_adapter_dir=None,
        )

    fsdp_loader.save_fsdp_grpo_checkpoint(
        {str(ckpt_ok)!r},
        model=model,
        optimizer=opt,
        scheduler=sched,
        state=state,
        identity=identity,
        rank=rank,
    )

    if rank == 0:
        # Prepare malformed optimizer.pt (with updated manifest) & malformed scheduler.pt
        shutil.copytree({str(ckpt_ok)!r}, {str(ckpt_bad_opt)!r})
        torch.save({{"bad": "opt"}}, {str(ckpt_bad_opt / "optimizer.pt")!r})
        _resign_manifest(Path({str(ckpt_bad_opt)!r}))

        shutil.copytree({str(ckpt_ok)!r}, {str(ckpt_bad_sched)!r})
        torch.save({{"lr_lambdas": [None]}}, {str(ckpt_bad_sched / "scheduler.pt")!r})
        _resign_manifest(Path({str(ckpt_bad_sched)!r}))

        live_before = {{
            n: fsdp_loader._param_local_view(p).detach().clone()
            for n, p in model.named_parameters()
            if p.requires_grad
        }}
        sched_before = sched.state_dict()["last_epoch"]

        # Wrong world_size in expected_identity
        with pytest.raises(CheckpointError, match="identity"):
            fsdp_loader.load_fsdp_grpo_checkpoint(
                {str(ckpt_ok)!r},
                model=model,
                optimizer=opt,
                scheduler=sched,
                expected_identity={{**identity, "world_size": 8}},
                device=torch.device("cpu"),
            )
        # Corrupt optimizer.pt
        with pytest.raises(CheckpointError, match="optimizer"):
            fsdp_loader.load_fsdp_grpo_checkpoint(
                {str(ckpt_bad_opt)!r},
                model=model,
                optimizer=opt,
                scheduler=sched,
                expected_identity=identity,
                device=torch.device("cpu"),
            )
        # Corrupt scheduler.pt (missing last_epoch)
        with pytest.raises(CheckpointError, match="last_epoch"):
            fsdp_loader.load_fsdp_grpo_checkpoint(
                {str(ckpt_bad_sched)!r},
                model=model,
                optimizer=opt,
                scheduler=sched,
                expected_identity=identity,
                device=torch.device("cpu"),
            )

        assert sched.state_dict()["last_epoch"] == sched_before
        for n, p in model.named_parameters():
            if p.requires_grad:
                assert torch.equal(fsdp_loader._param_local_view(p), live_before[n])
"""
    res = cpu_gloo_spawn(script, world_size=2, timeout=30.0)
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


# ---------------------------------------------------------------------------
# Tier 1 — F12 Feature Coverage (E2E-F12-T1-01 .. E2E-F12-T1-05)
# ---------------------------------------------------------------------------


def test_e2e_f12_t1_01_dp_world_size_token_mean_weighting_and_uneven_waves(
    tmp_path: Path,
    cpu_gloo_spawn: Callable[..., Any],
) -> None:
    """E2E-F12-T1-01: DP=4 heterogeneous sequences across 2 waves match global token-mean CE grads."""
    items_lengths = [5, 8, 11, 13, 17, 19]
    waves = fsdp_sft.plan_dp_waves(list(range(len(items_lengths))), world_size=4)
    assert len(waves) == 2
    assert [is_real for _, is_real in waves[0]] == [True, True, True, True]
    assert [is_real for _, is_real in waves[1]] == [True, True, False, False]

    script = f"""
import torch
import torch.distributed as dist
from nlop.node_lora import fsdp_sft
{_TINY_FSDP_CAUSALLM_CODE}

def _make_example(seq_len: int, idx: int):
    torch.manual_seed(500 + idx)
    ids = torch.randint(1, 30, (1, seq_len), dtype=torch.long)
    p_len = 2
    labels = ids.clone()
    labels[:, :p_len] = -100
    return {{
        "full": {{"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels}},
        "prompt_tokens": p_len,
        "supervised_tokens": seq_len - p_len,
    }}

def worker(rank, world_size, mesh):
    examples = [_make_example(L, i) for i, L in enumerate({items_lengths!r})]
    global_sup_tokens = sum(ex["supervised_tokens"] for ex in examples)
    waves = fsdp_sft.plan_dp_waves(examples, world_size=world_size)

    # Single-rank unsharded reference (identical initial weights via seed=33)
    ref_model = build_wrapped_fsdp_tiny(None, seed=33)
    ref_model.train()
    ref_loss = sum(
        fsdp_sft.completion_only_ce_loss_fsdp(
            ref_model, ex["full"], prompt_tokens=ex["prompt_tokens"], device=torch.device("cpu")
        )
        * (float(ex["supervised_tokens"]) / float(global_sup_tokens))
        for ex in examples
    )
    ref_loss.backward()
    ref_grads = {{n: p.grad.detach().clone() for n, p in ref_model.named_parameters() if p.requires_grad}}

    # 4-rank DP=4 FSDP2 execution across 2 waves (wave 1 has 2 real + 2 dummy)
    fsdp_model = build_wrapped_fsdp_tiny(mesh, seed=33)
    fsdp_model.train()
    collective_count = 0
    for wave in waves:
        ex, is_real = wave[rank]
        local_sup = ex["supervised_tokens"] if is_real else 0
        w = fsdp_sft.compute_dp_token_loss_weight(local_sup, global_sup_tokens, world_size)
        if not is_real:
            assert w == 0.0
        loss = fsdp_sft.completion_only_ce_loss_fsdp(
            fsdp_model, ex["full"], prompt_tokens=ex["prompt_tokens"], device=torch.device("cpu")
        )
        (loss * w).backward()
        collective_count += 1

    count_t = torch.tensor([collective_count], dtype=torch.int64)
    all_counts = [torch.zeros_like(count_t) for _ in range(world_size)]
    dist.all_gather(all_counts, count_t)
    assert all(int(c.item()) == 2 for c in all_counts)

    for n, p in fsdp_model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, n
            full_g = p.grad.full_tensor()
            assert torch.allclose(full_g, ref_grads[n], atol=1e-4, rtol=1e-4), (
                f"Rank {{rank}} grad mismatch on {{n}}: max_diff={{(full_g - ref_grads[n]).abs().max()}}"
            )
"""
    res = cpu_gloo_spawn(script, world_size=4, timeout=30.0)
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def test_e2e_f12_t1_02_evaluate_fsdp_sft_reload_parity_and_subsequent_backward(
    tmp_path: Path,
    cpu_gloo_spawn: Callable[..., Any],
) -> None:
    """E2E-F12-T1-02: evaluate_fsdp_sft (no_grad) + reload parity + subsequent backward succeeds."""
    adapter_dir = tmp_path / "saved_adapter"

    script = f"""
import math
import torch
import torch.distributed as dist
from nlop.node_lora import fsdp_loader, fsdp_sft
{_TINY_FSDP_CAUSALLM_CODE}

def _make_ex(seq_len: int, seed: int):
    torch.manual_seed(seed)
    ids = torch.randint(1, 30, (1, seq_len), dtype=torch.long)
    labels = ids.clone()
    labels[:, :3] = -100
    return {{
        "full": {{"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels}},
        "prompt_tokens": 3,
        "supervised_tokens": seq_len - 3,
    }}

def worker(rank, world_size, mesh):
    eval_data = [_make_ex(7, 1), _make_ex(10, 2), _make_ex(9, 3)]
    ref_model = build_wrapped_fsdp_tiny(None, seed=44)
    with torch.no_grad():
        for n, p in ref_model.named_parameters():
            if ".lora_B." in n:
                p.fill_(0.2)
    ref_model.eval()
    tot_nll = 0.0
    tot_tok = 0
    with torch.no_grad():
        for ex in eval_data:
            l = fsdp_sft.completion_only_ce_loss_fsdp(
                ref_model, ex["full"], prompt_tokens=ex["prompt_tokens"], device=torch.device("cpu")
            )
            tot_nll += float(l.item()) * ex["supervised_tokens"]
            tot_tok += ex["supervised_tokens"]
    expected_loss = tot_nll / tot_tok

    fsdp_model = build_wrapped_fsdp_tiny(mesh, seed=44)
    with torch.no_grad():
        for n, p in fsdp_model.named_parameters():
            if ".lora_B." in n:
                p.to_local().fill_(0.2)

    ev = fsdp_sft.evaluate_fsdp_sft(
        fsdp_model, eval_data, rank=rank, world_size=world_size, device=torch.device("cpu")
    )
    assert math.isclose(ev["loss"], expected_loss, rel_tol=1e-5, abs_tol=1e-5)
    assert ev["supervised_tokens"] == tot_tok

    fsdp_loader.gather_and_save_peft_adapter(fsdp_model, {str(adapter_dir)!r}, rank=rank)
    dist.barrier()

    parity = fsdp_sft.verify_fsdp2_adapter_reload_parity(
        fsdp_model, {str(adapter_dir)!r}, eval_data[0], device=torch.device("cpu")
    )
    assert parity["adapter_reload_logits_match"] is True
    assert parity["adapter_reload_logits_max_absolute_error"] <= 1e-5

    # Subsequent backward pass MUST succeed without inference_mode taint!
    fsdp_model.train()
    loss = fsdp_sft.completion_only_ce_loss_fsdp(
        fsdp_model, eval_data[0]["full"], prompt_tokens=eval_data[0]["prompt_tokens"], device=torch.device("cpu")
    )
    loss.backward()
    for n, p in fsdp_model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad.full_tensor()).all(), n
"""
    res = cpu_gloo_spawn(script, world_size=2, timeout=30.0)
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def test_e2e_f12_t1_03_plan_grpo_waves_and_collective_barrier_clean_pass(
    cpu_gloo_spawn: Callable[..., Any],
) -> None:
    """E2E-F12-T1-03: plan_grpo_waves (DP=6 and DP=4 shortest-dummy) & clean 4-rank Gloo barrier."""
    items_12 = [
        (
            {"id": f"t{i // 4}"},
            {
                "candidate_id": f"c{i}",
                "token_ids": [1] * (8 + i),
                "old_logprobs": [-0.1] * (8 + i),
                "routed_experts_b64": "dummy",
            },
            0.25 if i % 2 == 0 else -0.25,
        )
        for i in range(12)
    ]
    waves_6 = fsdp_grpo.plan_grpo_waves(items_12, world_size=6)
    assert len(waves_6) == 2
    assert all(len(w) == 6 for w in waves_6)
    assert all(slot["is_real"] and slot["loss_scale"] == 6.0 for w in waves_6 for slot in w)

    items_10 = list(items_12[:10])
    items_10[7] = (
        {"id": "t1"},
        {
            "candidate_id": "shortest-c7",
            "token_ids": [1, 2, 3],
            "old_logprobs": [-0.1, -0.2, -0.3],
            "routed_experts_b64": "dummy",
        },
        0.5,
    )
    waves_4 = fsdp_grpo.plan_grpo_waves(items_10, world_size=4)
    assert len(waves_4) == 3
    assert [s["is_real"] for s in waves_4[0]] == [True, True, True, True]
    assert [s["is_real"] for s in waves_4[1]] == [True, True, True, True]
    assert [s["is_real"] for s in waves_4[2]] == [True, True, False, False]
    for s in waves_4[2][:2]:
        assert s["loss_scale"] == 4.0
    for s in waves_4[2][2:]:
        assert s["candidate_id"] == "shortest-c7"
        assert s["loss_scale"] == 0.0
        assert s["advantage"] == 0.0

    # Real 4-rank CPU Gloo clean barrier pass
    script = """
import torch
from nlop.node_lora import fsdp_grpo

def worker(rank, world_size, mesh):
    del rank, world_size, mesh
    res = fsdp_grpo.collective_fail_closed_barrier(
        local_parity_failed=False,
        local_nonfinite_grad=False,
        local_missing_grad=False,
        local_nonfinite_loss=False,
        parity_gate="fail",
        device=torch.device("cpu"),
    )
    assert res["should_abort"] is False
    assert res["reasons"] == []
"""
    res = cpu_gloo_spawn(script, world_size=4, timeout=30.0)
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def test_e2e_f12_t1_04_vllm_rust_client_concurrent_batch_uint16_and_hot_reload_probe(
    tmp_path: Path,
    fake_vllm_http_server: Any,
) -> None:
    """E2E-F12-T1-04: VLLMRustClient concurrent generate_batch, uint16 routed experts, & hot-reload probe."""
    state = FakeVLLMServerState(
        base_model="GLM-5.3-Flash",
        model_family="glm5_next",
        num_experts=288,
        num_experts_per_tok=8,
        num_layer_visits=45,
        hot_reload_lp_shift=-0.4,
    )
    ipc_dir = tmp_path / "ipc"
    with fake_vllm_http_server(state=state) as (_srv_state, base_url):
        client = vllm_rust_client.VLLMRustClient(
            vllm_rust_client.VLLMRustClientConfig(
                base_url=base_url,
                base_model="GLM-5.3-Flash",
                model_family="glm5_next",
                layout=GLM5_FLASH_LAYOUT,
                max_concurrency=2,
            )
        )
        assert client.health()["healthy"] is True
        client.load_lora_adapter("policy-v1", tmp_path / "a1")
        client.load_lora_adapter("policy-v1b", tmp_path / "a2")

        tasks = [
            {
                "task_id": f"task-{i}",
                "prompt_text": f"Solve {i}",
                "expected_prompt_token_ids": [1, 200005, 200054, 10, 11],
            }
            for i in range(3)
        ]
        batch = client.generate_batch(
            tasks,
            adapter_name="policy-v1",
            group_size=2,
            step=1,
            max_tokens=16,
            stop_token_ids=(200006,),
            return_routed_experts=True,
            routed_ipc_dir=ipc_dir,
            max_concurrency=2,
        )
        assert [t["task_id"] for t in batch["tasks"]] == ["task-0", "task-1", "task-2"]
        for t in batch["tasks"]:
            assert len(t["candidates"]) == 2
            for c in t["candidates"]:
                assert c["routed_experts_dtype"] == "<u2"
                assert c["routed_experts_shape"] == [7, 45, 8]
                assert Path(c["routed_experts_path"]).is_file()

        probe_tok0 = client.probe_lora_hot_reload(
            "Solve 0",
            adapter_a="policy-v1",
            adapter_b="policy-v1b",
            max_tokens=16,
        )
        assert probe_tok0["logprobs_changed"] is True
        assert math.isclose(probe_tok0["max_abs"], 0.4, rel_tol=1e-6)
        client.unload_lora_adapter("policy-v1")

    # Shared-prefix & token-0 divergence over a real loopback ThreadingHTTPServer
    class _ProbeHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            n_bytes = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n_bytes).decode("utf-8"))
            model = req.get("model")
            if model == "shared-a":
                toks = [10, 11, 12, 154827]
                lps = [-0.10, -0.20, -0.05, -0.01]
            elif model == "shared-b":
                toks = [10, 11, 99, 154827]
                lps = [-0.13, -0.23, -4.00, -0.01]
            elif model == "div0-a":
                toks = [50, 154827]
                lps = [-0.25, -0.01]
            else:
                toks = [51, 154827]
                lps = [-0.75, -0.01]
            resp = {
                "prompt_token_ids": [1, 2, 3],
                "choices": [
                    {
                        "token_ids": toks,
                        "finish_reason": "stop",
                        "message": {"content": "</think>\nx=1<|user|>"},
                        "logprobs": {"content": [{"logprob": x} for x in lps]},
                    }
                ],
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _ProbeHandler)
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        probe_client = vllm_rust_client.VLLMRustClient(
            vllm_rust_client.VLLMRustClientConfig(
                base_url=f"http://127.0.0.1:{httpd.server_address[1]}",
                model_family="glm5_next",
            )
        )
        shared = probe_client.probe_lora_hot_reload("p", adapter_a="shared-a", adapter_b="shared-b")
        assert shared["logprobs_changed"] is True
        assert shared["first_divergent_token_idx"] == 2
        assert shared["shared_prefix_tokens"] == 2
        assert shared["compared_positions"] == 2
        assert math.isclose(shared["max_abs"], 0.03, rel_tol=1e-6, abs_tol=1e-6)

        div0 = probe_client.probe_lora_hot_reload("p", adapter_a="div0-a", adapter_b="div0-b")
        assert div0["logprobs_changed"] is True
        assert div0["first_divergent_token_idx"] == 0
        assert div0["compared_positions"] == 1
        assert math.isclose(div0["max_abs"], 0.5, rel_tol=1e-6, abs_tol=1e-6)
    finally:
        httpd.shutdown()
        httpd.server_close()
        th.join(timeout=2.0)


def test_e2e_f12_t1_05_build_vllm_serve_command_family_defaults_and_tmpdir(
    tmp_path: Path,
) -> None:
    """E2E-F12-T1-05: build_vllm_serve_command emits family defaults, no --reasoning-parser, & TMPDIR."""
    weights = tmp_path / "weights"
    lora_prefix = tmp_path / "adapters"
    explicit_tmp = tmp_path / "vllm_tmp"

    cmd_glm, env_glm = vllm_rust_client.build_vllm_serve_command(
        weights_path=weights,
        allowed_lora_path_prefixes=lora_prefix,
        model_family="glm5_next",
        tmpdir=explicit_tmp,
    )
    assert "--reasoning-parser" not in cmd_glm
    assert cmd_glm[cmd_glm.index("--tensor-parallel-size") + 1] == "2"
    assert cmd_glm[cmd_glm.index("--tokenizer-mode") + 1] == "glm5_next"
    assert cmd_glm[cmd_glm.index("--kv-cache-dtype") + 1] == "fp8"
    tm_idx = cmd_glm.index("--lora-target-modules")
    assert cmd_glm[tm_idx + 1 : tm_idx + 14] == [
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
    ]
    assert env_glm["TMPDIR"] == str(explicit_tmp)
    assert env_glm["VLLM_USE_RUST_FRONTEND"] == "1"

    cmd_ink, env_ink = vllm_rust_client.build_vllm_serve_command(
        weights_path=weights,
        allowed_lora_path_prefixes=lora_prefix,
        model_family="inkling2",
    )
    assert "--reasoning-parser" not in cmd_ink
    assert "--tokenizer-mode" not in cmd_ink
    assert cmd_ink[cmd_ink.index("--tensor-parallel-size") + 1] == "4"
    assert cmd_ink[cmd_ink.index("--kv-cache-dtype") + 1] == "auto"
    ink_tm = cmd_ink.index("--lora-target-modules")
    assert cmd_ink[ink_tm + 1 : ink_tm + 6] == ["wq_du", "wk_dv", "wv_dv", "wo_ud", "gate_attn"]
    assert "TMPDIR" not in env_ink

    cmd_loop, _env_loop = vllm_rust_client.build_vllm_serve_command(
        weights_path=weights,
        allowed_lora_path_prefixes=lora_prefix,
        model_family="inkling2_loop",
    )
    assert "--reasoning-parser" not in cmd_loop
    assert cmd_loop[cmd_loop.index("--tensor-parallel-size") + 1] == "1"
    assert cmd_loop[cmd_loop.index("--kv-cache-dtype") + 1] == "auto"


# ---------------------------------------------------------------------------
# Tier 2 — F12 Boundary & Fail-Closed Cases (E2E-F12-T2-01 .. E2E-F12-T2-05)
# ---------------------------------------------------------------------------


def test_e2e_f12_t2_01_single_rank_fault_in_collective_barrier_without_deadlock(
    cpu_gloo_spawn: Callable[..., Any],
) -> None:
    """E2E-F12-T2-01: Single rank-2 fault aborts all 4 Gloo ranks without deadlock."""
    script = """
import torch
from nlop.node_lora import fsdp_grpo

def worker(rank, world_size, mesh):
    del world_size, mesh
    # 1. Only rank 2 has parity failure under parity_gate="fail" -> all 4 abort
    r1 = fsdp_grpo.collective_fail_closed_barrier(
        local_parity_failed=(rank == 2),
        local_nonfinite_grad=False,
        parity_gate="fail",
        device=torch.device("cpu"),
    )
    assert r1["should_abort"] is True and r1["parity_abort"] is True

    # 2. Only rank 2 has nonfinite_grad -> all 4 abort
    r2 = fsdp_grpo.collective_fail_closed_barrier(
        local_parity_failed=False,
        local_nonfinite_grad=(rank == 2),
        parity_gate="fail",
        device=torch.device("cpu"),
    )
    assert r2["should_abort"] is True and r2["nonfinite_grad"] is True

    # 3. Only rank 2 has nonfinite_loss -> all 4 abort
    r3 = fsdp_grpo.collective_fail_closed_barrier(
        local_parity_failed=False,
        local_nonfinite_grad=False,
        local_nonfinite_loss=(rank == 2),
        parity_gate="fail",
        device=torch.device("cpu"),
    )
    assert r3["should_abort"] is True and r3["nonfinite_loss"] is True

    # 4. Under parity_gate="warn", rank 2 parity failure alone does NOT abort
    r4 = fsdp_grpo.collective_fail_closed_barrier(
        local_parity_failed=(rank == 2),
        local_nonfinite_grad=False,
        parity_gate="warn",
        device=torch.device("cpu"),
    )
    assert r4["parity_abort"] is False and r4["should_abort"] is False

    # 5. Under parity_gate="warn", rank 2 parity failure + rank 1 nonfinite_grad STILL aborts all 4
    r5 = fsdp_grpo.collective_fail_closed_barrier(
        local_parity_failed=(rank == 2),
        local_nonfinite_grad=(rank == 1),
        parity_gate="warn",
        device=torch.device("cpu"),
    )
    assert r5["parity_abort"] is False and r5["nonfinite_grad"] is True and r5["should_abort"] is True
"""
    res = cpu_gloo_spawn(script, world_size=4, timeout=30.0)
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def test_e2e_f12_t2_02_dp_token_loss_weight_and_plan_grpo_waves_boundaries() -> None:
    """E2E-F12-T2-02: Boundary and invalid inputs for compute_dp_token_loss_weight & plan_grpo_waves."""
    assert fsdp_sft.compute_dp_token_loss_weight(0, 16, 4) == 0.0
    assert fsdp_grpo.plan_grpo_waves([], world_size=4) == []
    assert fsdp_sft.plan_dp_waves([], world_size=4) == []

    for args in (
        (17, 16, 4),  # local > global
        (4, 0, 4),  # global = 0
        (4, -2, 4),  # global < 0
        (4, 16, 0),  # world_size = 0
        (-1, 16, 4),  # local < 0
        (True, 16, 4),  # bool local
    ):
        with pytest.raises(ValueError):
            fsdp_sft.compute_dp_token_loss_weight(*args)

    for bad_ws in (0, -1, True):
        with pytest.raises(ValueError):
            fsdp_grpo.plan_grpo_waves([], world_size=bad_ws)


def test_e2e_f12_t2_03_vllm_rust_client_loopback_guard_and_inkling2_fp8_rejection(
    tmp_path: Path,
) -> None:
    """E2E-F12-T2-03: Non-loopback URL rejected unless allowed; kv_cache_dtype=fp8 rejected for inkling2."""
    with pytest.raises(ValueError, match="non-loopback"):
        vllm_rust_client.VLLMRustClientConfig(base_url="http://10.0.0.5:8000")

    allowed = vllm_rust_client.VLLMRustClientConfig(
        base_url="http://10.0.0.5:8000", allow_non_loopback=True
    )
    assert allowed.normalized_base_url == "http://10.0.0.5:8000"

    for fam in ("inkling2", "inkling2_loop"):
        with pytest.raises(ValueError, match="kv_cache_dtype"):
            vllm_rust_client.build_vllm_serve_command(
                weights_path=tmp_path / "w",
                allowed_lora_path_prefixes=tmp_path / "a",
                model_family=fam,
                kv_cache_dtype="fp8",
            )

    cmd, _env = vllm_rust_client.build_vllm_serve_command(
        weights_path=tmp_path / "w",
        allowed_lora_path_prefixes=tmp_path / "a",
        model_family="inkling2",
        kv_cache_dtype="auto",
    )
    assert cmd[cmd.index("--kv-cache-dtype") + 1] == "auto"


def test_e2e_f12_t2_04_decode_routed_experts_rejects_uint8_for_gt_256_and_range_errors() -> None:
    """E2E-F12-T2-04: uint8 rejected for 288 experts; out-of-range ID 288 and bad shape rejected."""
    layout = GLM5_FLASH_LAYOUT  # num_experts=288, visits=45, top_k=8
    prompt_tokens, completion_tokens = 4, 3
    t_fwd = prompt_tokens + completion_tokens - 1  # 6

    u8_b64 = base64.b64encode(
        encode_npy_bytes_u8([[[0] * 8 for _ in range(45)] for _ in range(t_fwd)])
    ).decode("ascii")
    with pytest.raises(VLLMRolloutError, match="uint8"):
        vllm_rust_client.decode_and_validate_routed_experts(
            u8_b64,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            layout=layout,
        )

    bad_id_arr = [
        [[288 if (t == 0 and v == 0 and k == 0) else 0 for k in range(8)] for v in range(45)]
        for t in range(t_fwd)
    ]
    bad_id_b64 = base64.b64encode(encode_npy_bytes_u16(bad_id_arr)).decode("ascii")
    with pytest.raises(VLLMRolloutError, match="out of range"):
        vllm_rust_client.decode_and_validate_routed_experts(
            bad_id_b64,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            layout=layout,
        )

    bad_shape_arr = [[[0] * 8 for _ in range(45)] for _ in range(t_fwd - 1)]
    bad_shape_b64 = base64.b64encode(encode_npy_bytes_u16(bad_shape_arr)).decode("ascii")
    with pytest.raises(VLLMRolloutError):
        vllm_rust_client.decode_and_validate_routed_experts(
            bad_shape_b64,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            layout=layout,
        )


def test_e2e_f12_t2_05_vllm_rust_client_prompt_mismatch_post_eos_and_http500(
    fake_vllm_http_server: Any,
) -> None:
    """E2E-F12-T2-05: Prompt alignment off-by-1, post-EOS tokens, and HTTP 500 raise VLLMRolloutError."""
    # (a) Off-by-1 image pad mismatch via fake_vllm_http_server
    state = FakeVLLMServerState(
        base_model="Inkling-2-Small",
        model_family="inkling2",
        num_experts=16,
        num_experts_per_tok=4,
        num_layer_visits=2,
        inject_prompt_off_by_one=True,
    )
    small_layout = MoERoutingLayout(
        num_hidden_layers=2, num_passes=1, num_experts=16, num_experts_per_tok=4
    )
    with fake_vllm_http_server(state=state) as (_srv, base_url):
        client = vllm_rust_client.VLLMRustClient(
            vllm_rust_client.VLLMRustClientConfig(
                base_url=base_url,
                base_model="Inkling-2-Small",
                model_family="inkling2",
                layout=small_layout,
            )
        )
        with pytest.raises(VLLMRolloutError, match="200054"):
            client.generate_task(
                {
                    "task_id": "t-align",
                    "prompt_text": "Solve",
                    "expected_prompt_token_ids": [1, 200005, 200054, 10, 11],
                },
                group_size=1,
                max_tokens=16,
                reasoning_effort="0.2",
                return_routed_experts=False,
            )

    # (b) Post-EOS tokens and (c) HTTP 500 over real loopback ThreadingHTTPServer
    mode = {"kind": "post_eos"}

    class _ErrHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            n_bytes = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(n_bytes)
            if mode["kind"] == "http_500":
                raw = b'{"error": "internal server error"}'
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            resp = {
                "prompt_token_ids": [1, 2, 3],
                "choices": [
                    {
                        "token_ids": [21, 154827, 22],  # token 22 emitted AFTER EOS 154827
                        "finish_reason": "stop",
                        "message": {"content": "</think>\nx=1<|user|>"},
                        "logprobs": {
                            "content": [{"logprob": -0.1}, {"logprob": -0.1}, {"logprob": -0.1}]
                        },
                    }
                ],
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _ErrHandler)
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        err_client = vllm_rust_client.VLLMRustClient(
            vllm_rust_client.VLLMRustClientConfig(
                base_url=f"http://127.0.0.1:{httpd.server_address[1]}",
                model_family="glm5_next",
            )
        )
        with pytest.raises(VLLMRolloutError, match="after stop/EOS"):
            err_client.generate_task(
                {"task_id": "t-eos", "prompt_text": "Solve"},
                group_size=1,
                max_tokens=16,
                return_routed_experts=False,
            )

        mode["kind"] = "http_500"
        with pytest.raises(VLLMRolloutError, match="HTTP 500"):
            err_client.generate_task(
                {"task_id": "t-500", "prompt_text": "Solve"},
                group_size=1,
                max_tokens=16,
                return_routed_experts=False,
            )
    finally:
        httpd.shutdown()
        httpd.server_close()
        th.join(timeout=2.0)
