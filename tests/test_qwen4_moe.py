"""Comprehensive offline unit & contract tests for Qwen4-35B-A3B (``qwen4_moe``), opt-in vision LoRA,
multi-turn visual-tool FSDP2 RL, mRoPE / multi-image collation, and cluster-agnostic Slurm templates.
"""

from __future__ import annotations

import base64
import json
import struct
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from nlop.data import (
    augment_prompt_batch_with_tool_images,
    build_mm_token_type_ids,
    collate_vlm_microbatch,
    encode_visual_tool_observation,
    extract_row_image_paths,
    load_rows,
    materialize_tool_response_images,
)
from nlop.inkling import (
    QWEN4_ATTN_GDN_INDEXER_SHARED_SUFFIXES,
    QWEN4_ATTN_GDN_INDEXER_SUFFIXES,
    QWEN4_ATTN_GDN_SHARED_SUFFIXES,
    QWEN4_ATTN_GDN_SUFFIXES,
    QWEN4_VISION_BLOCK_SUFFIXES,
    QWEN4_VISION_MERGER_SUFFIXES,
    format_qwen4_tool_call,
    format_qwen4_tool_result,
    parse_qwen4_tool_call,
    parse_qwen4_tool_calls,
    select_lora_target_modules,
)
from nlop.model_families import (
    CONCRETE_MODEL_FAMILIES,
    MODEL_FAMILIES,
    MODEL_FAMILY_REGISTRY,
    QWEN4_MOE_35B_LAYOUT,
    QWEN4_MOE_ADAPTER,
    QWEN4_REASONING_EFFORTS,
    QWEN4_STOP_TOKEN_IDS,
    build_family_hf_prompt_for_rl,
    detect_model_family,
    encode_qwen4_chat_tokens,
    export_vllm_adapter,
    is_native_qwen4_processor,
    normalize_family_thinking_kwargs,
    normalize_qwen4_reasoning_effort,
    resolve_model_family,
    resolve_trust_remote_code,
    verify_vllm_adapter_export,
)
from nlop.node_lora import fsdp_grpo, fsdp_sft
from nlop.node_lora.fsdp_loader import (
    NODE_LOADER_SPECS,
    QWEN4_FP32_STRICT_PATTERNS,
    QWEN4_MOE_NODE_LOADER,
    RefAdapterSwapper,
    _cast_meta_model_dtypes,
    _detach_ple_ngram_embeddings,
    _materialize_and_reattach_ple_embeddings,
    export_qwen4_vllm_adapter,
    gather_peft_lora_state_dict,
    load_adapter_into_fsdp2,
    load_qwen4_checkpoint_into_fsdp2,
    select_qwen4_lora_targets,
    verify_qwen4_vllm_adapter,
)
from nlop.node_lora.vllm_rust_client import (
    QWEN4_VLLM_LORA_TARGET_MODULES,
    QWEN4_VLLM_PACKED_MODULES_MAPPING,
    QWEN4_VLLM_VISION_LORA_TARGET_MODULES,
    VLLMRustClient,
    VLLMRustClientConfig,
    build_vllm_serve_command,
    encode_npy_bytes_u8,
    validate_qwen4_vllm_lora_targets,
)
from nlop.rewards.protocol import normalize_tool_response
from nlop.rl_lora import train as rl_train
from nlop.rl_lora import vllm_train, vllm_worker
from nlop.rl_lora.vllm_backend import (
    MoERoutingLayout,
    RolloutSamplingContract,
    VLLMHttpRolloutBackend,
    VLLMServerConfig,
    build_vllm_server_command,
)
from nlop.sft_lora import train as sft_train


def _make_tiny_png_bytes(
    width: int = 4, height: int = 4, rgb: tuple[int, int, int] = (10, 20, 30)
) -> bytes:
    """Create a valid minimal RGB PNG purely with Python stdlib (no Pillow required at call time)."""

    def _chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return (
            struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = b"\x00" + bytes(rgb) * width
    raw = row * height
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw))
        + _chunk(b"IEND", b"")
    )


def _build_synthetic_qwen4_module():
    """Build a tiny real PyTorch module mirroring Qwen4-35B-A3B's exact submodule hierarchy."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    class _Indexer(nn.Module):
        def __init__(self, d: int = 16):
            super().__init__()
            self.index_qk_proj = nn.Linear(d, d, bias=False)

    class _SelfAttn(nn.Module):
        def __init__(self, d: int = 16):
            super().__init__()
            self.q_proj = nn.Linear(d, d, bias=False)
            self.k_proj = nn.Linear(d, d, bias=False)
            self.v_proj = nn.Linear(d, d, bias=False)
            self.o_proj = nn.Linear(d, d, bias=False)
            self.indexer = _Indexer(d)

    class _LinearAttn(nn.Module):
        def __init__(self, d: int = 16):
            super().__init__()
            self.in_proj_qkv = nn.Linear(d, d, bias=False)
            self.in_proj_a = nn.Linear(d, 4, bias=False)
            self.in_proj_b = nn.Linear(d, 4, bias=False)
            self.in_proj_z = nn.Linear(d, d, bias=False)
            self.out_proj = nn.Linear(d, d, bias=False)
            self.A_log = nn.Parameter(torch.zeros(4, dtype=torch.float32))
            self.dt_bias = nn.Parameter(torch.ones(4, dtype=torch.float32))

    class _SharedExpert(nn.Module):
        def __init__(self, d: int = 16):
            super().__init__()
            self.gate_proj = nn.Linear(d, d, bias=False)
            self.up_proj = nn.Linear(d, d, bias=False)
            self.down_proj = nn.Linear(d, d, bias=False)

    class _Experts(nn.Module):
        def __init__(self, n_e: int = 8, d: int = 16):
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.zeros(n_e, 2 * d, d))
            self.down_proj = nn.Parameter(torch.zeros(n_e, d, d))

    class _MLP(nn.Module):
        def __init__(self, d: int = 16):
            super().__init__()
            self.shared_expert = _SharedExpert(d)
            self.experts = _Experts(8, d)

    class _HyperConnection(nn.Module):
        def __init__(self, d: int = 16):
            super().__init__()
            self.alpha = nn.Parameter(torch.ones(d, dtype=torch.float32))

    class _PLEEmbedding(nn.Module):
        def __init__(self, num_rows: int = 48, dim: int = 8):
            super().__init__()
            self.ngram_embedding = nn.Embedding(num_rows, dim)
            self.register_buffer("layer_multipliers", torch.tensor([1, 3], dtype=torch.long))
            self.register_buffer("ngram_heads_offsets", torch.tensor([0, 24], dtype=torch.long))
            self.register_buffer(
                "ngram_heads_vocab_sizes", torch.tensor([24, 24], dtype=torch.long)
            )

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            return self.ngram_embedding(ids)

    class _PLEWrapper(nn.Module):
        def __init__(self, num_rows: int = 48, dim: int = 8):
            super().__init__()
            self.ple_embedding = _PLEEmbedding(num_rows, dim)

    class _Layer0(nn.Module):
        def __init__(self, d: int = 16):
            super().__init__()
            self.linear_attn = _LinearAttn(d)
            self.mlp = _MLP(d)
            self.input_layernorm = nn.RMSNorm(d) if hasattr(nn, "RMSNorm") else nn.LayerNorm(d)
            self.hyper_connection = _HyperConnection(d)

    class _Layer1(nn.Module):
        def __init__(self, d: int = 16):
            super().__init__()
            self.self_attn = _SelfAttn(d)
            self.mlp = _MLP(d)
            self.ple = _PLEWrapper(48, 8)
            self.input_layernorm = nn.RMSNorm(d) if hasattr(nn, "RMSNorm") else nn.LayerNorm(d)

    class _VisualMerger(nn.Module):
        def __init__(self, d: int = 16):
            super().__init__()
            self.linear_fc1 = nn.Linear(d, d, bias=False)
            self.linear_fc2 = nn.Linear(d, d, bias=False)

    class _VisualBlock(nn.Module):
        def __init__(self, d: int = 16):
            super().__init__()
            self.attn = SimpleNamespace()
            self.attn = nn.Module()
            self.attn.qkv = nn.Linear(d, 3 * d, bias=False)
            self.attn.proj = nn.Linear(d, d, bias=False)
            self.mlp = nn.Module()
            self.mlp.linear_fc1 = nn.Linear(d, d, bias=False)
            self.mlp.linear_fc2 = nn.Linear(d, d, bias=False)

    class _Visual(nn.Module):
        def __init__(self, d: int = 16):
            super().__init__()
            self.merger = _VisualMerger(d)
            self.blocks = nn.ModuleList([_VisualBlock(d) for _ in range(4)])

    class _LangModel(nn.Module):
        def __init__(self, d: int = 16):
            super().__init__()
            self.embed_tokens = nn.Embedding(64, d)
            self.layers = nn.ModuleList([_Layer0(d), _Layer1(d)])

    class _InnerModel(nn.Module):
        def __init__(self, d: int = 16):
            super().__init__()
            self.language_model = _LangModel(d)
            self.visual = _Visual(d)

    class _FakeQwen4(nn.Module):
        def __init__(self, d: int = 16):
            super().__init__()
            self.model = _InnerModel(d)
            self.lm_head = nn.Linear(d, 64, bias=False)
            self.mtp = nn.Module()
            self.mtp.head = nn.Linear(d, d, bias=False)
            self.config = SimpleNamespace(
                model_type="qwen4_moe",
                image_token_id=248056,
                video_token_id=248057,
                text_config=SimpleNamespace(
                    model_type="qwen4_moe_text",
                    num_hidden_layers=40,
                    num_experts=256,
                    num_experts_per_tok=8,
                    vocab_size=248320,
                ),
            )

    return _FakeQwen4()


class _FakeNativeQwen4Tokenizer:
    """Faithful minimal mock matching Qwen4Tokenizer + Qwen4ChatEncoder token-space contract."""

    SPECIAL = {
        "<|im_start|>": 248045,
        "<|im_end|>": 248046,
        "<think>": 248068,
        "</think>": 248069,
        "<tool_call>": 248058,
        "</tool_call>": 248059,
        "<|vision_start|>": 248053,
        "<|vision_end|>": 248054,
        "<|image_pad|>": 248056,
    }

    def __init__(self) -> None:
        self.chat_template = None  # Mirrors Qwen4VLProcessor having no Jinja template!
        self.chat_encoder = self

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if not text:
            return []
        if not allow_special:
            # Anti-injection: literal special-looking text stays ordinary byte IDs in [10..265]
            return [10 + b for b in text.encode("utf-8")]
        out: list[int] = []
        idx = 0
        while idx < len(text):
            matched = None
            for tok_str, tok_id in self.SPECIAL.items():
                if text.startswith(tok_str, idx):
                    matched = (tok_str, tok_id)
                    break
            if matched is not None:
                out.append(matched[1])
                idx += len(matched[0])
            else:
                out.append(10 + ord(text[idx]))
                idx += 1
        return out

    def encode(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        add_generation_prompt: bool = False,
        enable_thinking: bool | None = None,
        reasoning_effort: str | None = None,
        preserve_thinking: bool | None = True,
    ) -> list[Any]:
        # Enforce Qwen4ChatEncoder.THINKING_MAPPING conflict invariant!
        if enable_thinking is False and reasoning_effort in ("low", "high", "xhigh"):
            raise ValueError(f"conflict thinking settings: {enable_thinking=} {reasoning_effort=}")
        if enable_thinking is True and reasoning_effort == "off":
            raise ValueError(f"conflict thinking settings: {enable_thinking=} {reasoning_effort=}")
        eff = reasoning_effort or ("off" if enable_thinking is False else "high")
        segs: list[Any] = []
        segs.append(
            SimpleNamespace(text="<|im_start|>system\n", allow_special=True, trainable=False)
        )
        segs.append(
            SimpleNamespace(
                text=f"Reasoning effort is set to {eff}.", allow_special=False, trainable=False
            )
        )
        segs.append(SimpleNamespace(text="<|im_end|>\n", allow_special=True, trainable=False))
        for msg in messages:
            role = msg["role"]
            content = msg.get("content", "")
            segs.append(
                SimpleNamespace(text=f"<|im_start|>{role}\n", allow_special=True, trainable=False)
            )
            trainable = role == "assistant"
            if isinstance(content, list):
                for part in content:
                    if part.get("type") in ("image", "image_url"):
                        segs.append(
                            SimpleNamespace(
                                text="<|vision_start|><|image_pad|><|vision_end|>",
                                allow_special=True,
                                trainable=False,
                            )
                        )
                    elif part.get("type") == "text":
                        segs.append(
                            SimpleNamespace(
                                text=str(part.get("text", "")),
                                allow_special=False,
                                trainable=trainable,
                            )
                        )
            else:
                segs.append(
                    SimpleNamespace(text=str(content), allow_special=False, trainable=trainable)
                )
            segs.append(SimpleNamespace(text="<|im_end|>", allow_special=True, trainable=trainable))
            segs.append(SimpleNamespace(text="\n", allow_special=True, trainable=False))
        if add_generation_prompt:
            segs.append(
                SimpleNamespace(
                    text="<|im_start|>assistant\n<think>", allow_special=True, trainable=False
                )
            )
            if eff == "off":
                segs.append(SimpleNamespace(text="</think>", allow_special=True, trainable=False))
        return segs

    def to_tokens(self, segments: list[Any]) -> list[int]:
        ids: list[int] = []
        for s in segments:
            ids.extend(self.tokenize_segment(s.text, allow_special=s.allow_special))
        return ids

    def to_tokens_and_labels(self, segments: list[Any]) -> tuple[list[int], list[int]]:
        ids: list[int] = []
        labels: list[int] = []
        for s in segments:
            toks = self.tokenize_segment(s.text, allow_special=s.allow_special)
            ids.extend(toks)
            labels.extend(toks if s.trainable else [-100] * len(toks))
        return ids, labels

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tokenize: bool = True,
        add_generation_prompt: bool = False,
        reasoning_effort: str | None = None,
        enable_thinking: bool | None = None,
        preserve_thinking: bool | None = None,
        tools: Any | None = None,
        **_kw: Any,
    ) -> Any:
        segs = self.encode(
            messages,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            preserve_thinking=preserve_thinking,
        )
        if tokenize:
            return self.to_tokens(segs)
        return "".join(s.text for s in segs)


class _FakeNativeQwen4Processor:
    """Faithful mock of Qwen4VLProcessor accepting input_ids + images and expanding <|image_pad|>."""

    IMAGE_PAD_ID = 248056
    PADS_PER_IMAGE = 3

    def __init__(self) -> None:
        self.tokenizer = _FakeNativeQwen4Tokenizer()
        self.chat_template = None
        self.image_processor = self._encode_images

    def _encode_images(self, *, images: list[Any], return_tensors: str = "pt") -> dict[str, Any]:
        import torch

        n = len(images)
        return {
            "pixel_values": torch.ones((n * self.PADS_PER_IMAGE, 4), dtype=torch.float32),
            "image_grid_thw": torch.tensor(
                [[1, 1, self.PADS_PER_IMAGE] for _ in range(n)], dtype=torch.long
            ),
        }

    def apply_chat_template(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        return self.tokenizer.apply_chat_template(messages, **kwargs)

    def __call__(
        self,
        *,
        text: list[str] | None = None,
        input_ids: list[list[int]] | None = None,
        images: list[Any] | None = None,
        return_tensors: str = "pt",
        **_kw: Any,
    ) -> dict[str, Any]:
        import torch

        if input_ids is not None:
            raw_ids = (
                list(input_ids[0])
                if (input_ids and isinstance(input_ids[0], list))
                else list(input_ids)
            )
        elif text is not None:
            raw_ids = self.tokenizer.tokenize_segment(text[0], allow_special=True)
        else:
            raise ValueError("Expected text or input_ids")

        expanded: list[int] = []
        img_count = 0
        for tok in raw_ids:
            if tok == self.IMAGE_PAD_ID and images:
                expanded.extend([self.IMAGE_PAD_ID] * self.PADS_PER_IMAGE)
                img_count += 1
            else:
                expanded.append(tok)

        out: dict[str, Any] = {
            "input_ids": torch.tensor([expanded], dtype=torch.long),
            "attention_mask": torch.ones((1, len(expanded)), dtype=torch.long),
        }
        if images:
            assert img_count == len(images), (
                f"Expected {len(images)} image placeholders, got {img_count}"
            )
            out.update(self._encode_images(images=images, return_tensors=return_tensors))
        return out


# ---------------------------------------------------------------------------
# P0.1 — qwen4_moe registry, layout, LoRA target selection, PLE loader, CPU offload
# ---------------------------------------------------------------------------


def test_qwen4_moe_registry_metadata_and_auto_detection(tmp_path: Path):
    assert "qwen4_moe" in MODEL_FAMILIES
    assert "qwen4_moe" in CONCRETE_MODEL_FAMILIES
    assert MODEL_FAMILY_REGISTRY["qwen4_moe"] is QWEN4_MOE_ADAPTER

    assert QWEN4_MOE_ADAPTER.model_types == ("qwen4_moe", "qwen4_moe_text")
    assert QWEN4_MOE_ADAPTER.stop_token_ids == QWEN4_STOP_TOKEN_IDS == (248046, 248044)
    assert QWEN4_MOE_ADAPTER.is_moe is True
    assert QWEN4_MOE_ADAPTER.is_inkling is False
    assert QWEN4_MOE_ADAPTER.requires_vllm_key_remap is False
    assert QWEN4_MOE_ADAPTER.supports_preserve_thinking is True
    assert QWEN4_MOE_ADAPTER.default_trust_remote_code is True
    assert (
        QWEN4_MOE_ADAPTER.reasoning_efforts
        == QWEN4_REASONING_EFFORTS
        == ("xhigh", "high", "low", "off")
    )
    assert QWEN4_MOE_ADAPTER.default_lora_preset == "qwen4-attn-gdn-indexer-shared"
    assert QWEN4_MOE_ADAPTER.image_pad_token_id == 248056
    assert QWEN4_MOE_ADAPTER.video_pad_token_id == 248057

    assert QWEN4_MOE_35B_LAYOUT.num_moe_layers == 40
    assert QWEN4_MOE_35B_LAYOUT.num_experts == 256
    assert QWEN4_MOE_35B_LAYOUT.num_experts_per_tok == 8

    # Auto-detect from config.json on disk & nested text_config
    wdir = tmp_path / "qwen4_weights"
    wdir.mkdir()
    (wdir / "config.json").write_text(
        json.dumps({"model_type": "qwen4_moe", "text_config": {"model_type": "qwen4_moe_text"}}),
        encoding="utf-8",
    )
    assert resolve_model_family("auto", weights_dir=wdir) is QWEN4_MOE_ADAPTER
    assert detect_model_family({"model_type": "qwen4_moe_text"}) is QWEN4_MOE_ADAPTER

    # Registered in NODE_LOADER_SPECS
    assert NODE_LOADER_SPECS["qwen4_moe"] is QWEN4_MOE_NODE_LOADER


def test_qwen4_lora_target_presets_and_opt_in_vision_lora():
    model = _build_synthetic_qwen4_module()

    # 1. Default preset: qwen4-attn-gdn-indexer (language-only, excludes routed experts, mtp, visual)
    targets_idx, _ = select_lora_target_modules(
        model, preset="qwen4-attn-gdn-indexer", config=model.config
    )
    assert any(t.endswith(".self_attn.indexer.index_qk_proj") for t in targets_idx)
    assert any(t.endswith(".linear_attn.in_proj_qkv") for t in targets_idx)
    assert any(t.endswith(".linear_attn.in_proj_a") for t in targets_idx)
    assert any(t.endswith(".linear_attn.out_proj") for t in targets_idx)
    assert not any(".shared_expert." in t for t in targets_idx)
    assert not any(".experts." in t for t in targets_idx)
    assert not any("visual" in t for t in targets_idx)
    assert not any("mtp" in t for t in targets_idx)

    # 2. All 4 language presets via select_qwen4_lora_targets
    t_gdn = select_qwen4_lora_targets(model, lora_targets="qwen4-attn-gdn")
    t_gdn_shared = select_qwen4_lora_targets(model, lora_targets="qwen4-attn-gdn-shared")
    t_idx = select_qwen4_lora_targets(model, lora_targets="qwen4-attn-gdn-indexer")
    t_idx_shared = select_qwen4_lora_targets(model, lora_targets="qwen4-attn-gdn-indexer-shared")
    t_auto = select_qwen4_lora_targets(model, lora_targets="auto")
    assert len(t_idx) == len(t_gdn) + 1  # +index_qk_proj
    assert len(t_gdn_shared) == len(t_gdn) + 6  # +3 shared_expert projections x 2 layers
    assert len(t_idx_shared) == len(t_idx) + 6
    assert set(t_auto) == set(t_idx_shared)
    assert set(t_idx) == set(targets_idx)

    # Verify suffixes constants match expected module endings
    assert ".self_attn.indexer.index_qk_proj" in QWEN4_ATTN_GDN_INDEXER_SUFFIXES
    assert ".self_attn.indexer.index_qk_proj" not in QWEN4_ATTN_GDN_SUFFIXES
    assert ".mlp.shared_expert.gate_proj" in QWEN4_ATTN_GDN_SHARED_SUFFIXES
    assert ".mlp.shared_expert.down_proj" in QWEN4_ATTN_GDN_INDEXER_SHARED_SUFFIXES
    assert ".visual.merger.linear_fc1" in QWEN4_VISION_MERGER_SUFFIXES
    assert ".attn.qkv" in QWEN4_VISION_BLOCK_SUFFIXES

    # 3. Opt-in vision LoRA: merger only
    t_merger = select_qwen4_lora_targets(
        model, lora_targets="auto", allow_vision_lora=True, vision_lora_scope="merger"
    )
    merger_only = [t for t in t_merger if "visual" in t]
    assert merger_only == [
        "model.visual.merger.linear_fc1",
        "model.visual.merger.linear_fc2",
    ]

    # 4. Opt-in vision LoRA: merger+top_blocks (default top 2 of 4 -> blocks 2 and 3)
    t_top = select_qwen4_lora_targets(
        model,
        lora_targets="auto",
        allow_vision_lora=True,
        vision_lora_scope="merger+top_blocks",
        vision_top_blocks=2,
    )
    vis_top = [t for t in t_top if "visual" in t]
    assert "model.visual.merger.linear_fc1" in vis_top
    assert any("visual.blocks.2." in t for t in vis_top)
    assert any("visual.blocks.3." in t for t in vis_top)
    assert not any("visual.blocks.0." in t or "visual.blocks.1." in t for t in vis_top)


def test_qwen4_fsdp_loader_128shard_ple_numerical_order_mtp_drop_fp32_and_cpu_offload(
    tmp_path: Path,
):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    model = _build_synthetic_qwen4_module()

    # Check FP32 strict patterns keep A_log and dt_bias in FP32 while linear weights stay BF16
    _cast_meta_model_dtypes(
        model,
        extra_patterns=QWEN4_FP32_STRICT_PATTERNS,
    )
    assert model.model.language_model.layers[0].linear_attn.A_log.dtype == torch.float32
    assert model.model.language_model.layers[0].linear_attn.dt_bias.dtype == torch.float32
    assert model.model.language_model.layers[0].hyper_connection.alpha.dtype == torch.bfloat16
    assert model.model.language_model.layers[0].input_layernorm.weight.dtype == torch.bfloat16
    assert model.model.language_model.layers[1].self_attn.q_proj.weight.dtype == torch.bfloat16

    # Create a real checkpoint dir containing all persistent model parameters/buffers,
    # splitting ngram_embedding.weight into 12 PLE shards (shard_0..shard_11 -> catches lexical vs
    # numerical sort!), plus mtp.* tensors that MUST be dropped cleanly.
    ckpt_dir = tmp_path / "qwen4_ckpt"
    ckpt_dir.mkdir()
    ple_full = torch.arange(48 * 8, dtype=torch.bfloat16).reshape(48, 8)
    weight_map: dict[str, str] = {}

    shard_tensors_0: dict[str, torch.Tensor] = {}
    shard_tensors_1: dict[str, torch.Tensor] = {}
    # Save all non-MTP, non-PLE-weight model tensors into shard 0
    for sd_key, sd_val in model.state_dict().items():
        if sd_key == "mtp" or sd_key.startswith("mtp."):
            continue
        if sd_key.endswith(".ngram_embedding.weight"):
            continue
        shard_tensors_0[sd_key] = sd_val.detach().cpu().clone()
        weight_map[sd_key] = "model-00001-of-00002.safetensors"

    # Put 12 PLE shards of 4 rows each across two safetensors files!
    for s_idx in range(12):
        key = (
            f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s_idx}.weight"
        )
        chunk = ple_full[s_idx * 4 : (s_idx + 1) * 4].clone()
        target_dict = shard_tensors_0 if s_idx % 2 == 0 else shard_tensors_1
        target_file = (
            "model-00001-of-00002.safetensors"
            if s_idx % 2 == 0
            else "model-00002-of-00002.safetensors"
        )
        target_dict[key] = chunk
        weight_map[key] = target_file

    # Override q_proj & layer_multipliers with known probe values + add mtp.* keys to drop
    q_weight = torch.full((16, 16), 0.25, dtype=torch.bfloat16)
    shard_tensors_0["model.language_model.layers.1.self_attn.q_proj.weight"] = q_weight
    weight_map["model.language_model.layers.1.self_attn.q_proj.weight"] = (
        "model-00001-of-00002.safetensors"
    )

    shard_tensors_0.pop("model.language_model.layers.1.ple.ple_embedding.layer_multipliers", None)
    shard_tensors_1["model.language_model.layers.1.ple.ple_embedding.layer_multipliers"] = (
        torch.tensor([7, 11], dtype=torch.long)
    )
    weight_map["model.language_model.layers.1.ple.ple_embedding.layer_multipliers"] = (
        "model-00002-of-00002.safetensors"
    )
    shard_tensors_1["mtp.layers.0.weight"] = torch.ones((4, 4), dtype=torch.bfloat16)
    shard_tensors_1["mtp.norm.weight"] = torch.ones((4,), dtype=torch.bfloat16)
    weight_map["mtp.layers.0.weight"] = "model-00002-of-00002.safetensors"
    weight_map["mtp.norm.weight"] = "model-00002-of-00002.safetensors"

    save_file(shard_tensors_0, str(ckpt_dir / "model-00001-of-00002.safetensors"))
    save_file(shard_tensors_1, str(ckpt_dir / "model-00002-of-00002.safetensors"))
    (ckpt_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}), encoding="utf-8"
    )

    # Zero model weights before loading
    with torch.no_grad():
        model.model.language_model.layers[1].ple.ple_embedding.ngram_embedding.weight.zero_()
        model.model.language_model.layers[1].self_attn.q_proj.weight.zero_()

    # Test 1: Standard FSDP2/in-device streaming PLE reconstruction
    stats = load_qwen4_checkpoint_into_fsdp2(model, ckpt_dir, device=torch.device("cpu"))
    assert stats["mtp_keys_dropped"] == 2
    assert stats["ple_shards_total"] == 12
    assert stats["ple_shards_copied"] == 12
    assert torch.equal(
        model.model.language_model.layers[1].ple.ple_embedding.ngram_embedding.weight,
        ple_full,
    )
    assert torch.equal(model.model.language_model.layers[1].self_attn.q_proj.weight, q_weight)
    assert torch.equal(
        model.model.language_model.layers[1].ple.ple_embedding.layer_multipliers,
        torch.tensor([7, 11], dtype=torch.long),
    )

    # Test 2: CPU-pinned PLE offload (--ple-cpu-offload)
    model_off = _build_synthetic_qwen4_module()
    _cast_meta_model_dtypes(
        model_off,
        extra_patterns=QWEN4_FP32_STRICT_PATTERNS,
    )
    detached = _detach_ple_ngram_embeddings(model_off)
    assert len(detached) == 1
    assert (
        getattr(model_off.model.language_model.layers[1].ple.ple_embedding, "ngram_embedding", None)
        is None
    )

    reattach_info = _materialize_and_reattach_ple_embeddings(detached, pin_memory=False)
    assert reattach_info["ple_cpu_offload"] is True
    assert len(reattach_info["ple_offloaded_modules"]) == 1
    ple_mod = model_off.model.language_model.layers[1].ple.ple_embedding.ngram_embedding
    assert ple_mod is not None
    assert ple_mod.weight.device.type == "cpu"
    assert ple_mod.weight.requires_grad is False

    stats_off = load_qwen4_checkpoint_into_fsdp2(model_off, ckpt_dir, device=torch.device("cpu"))
    assert stats_off["ple_shards_total"] == 12
    assert stats_off["ple_shards_copied"] == 12
    assert stats_off["mtp_keys_dropped"] == 2
    assert torch.equal(ple_mod.weight, ple_full)

    # Verify forward gather through CPU-offloaded hook matches standard forward bit-for-bit!
    probe_ids = torch.tensor([[0, 5, 19, 43, 47]], dtype=torch.long)
    out_std = model.model.language_model.layers[1].ple.ple_embedding(probe_ids)
    out_off = model_off.model.language_model.layers[1].ple.ple_embedding(probe_ids)
    assert torch.equal(out_std, out_off)


# ---------------------------------------------------------------------------
# P0.2 — trust_remote_code & native Qwen4 encoding_qwen4.py tokenization
# ---------------------------------------------------------------------------


def test_trust_remote_code_defaults_and_explicit_overrides(tmp_path: Path):
    q4_dir = tmp_path / "q4"
    q4_dir.mkdir()
    (q4_dir / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}), encoding="utf-8")

    q35_dir = tmp_path / "q35"
    q35_dir.mkdir()
    (q35_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3_5_moe"}), encoding="utf-8"
    )

    # Auto defaults: True for qwen4_moe, False for all others
    assert resolve_trust_remote_code(None, family="qwen4_moe") is True
    assert resolve_trust_remote_code(None, weights_dir=q4_dir) is True
    assert resolve_trust_remote_code(None, family="qwen3_5_moe") is False
    assert resolve_trust_remote_code(None, weights_dir=q35_dir) is False
    assert resolve_trust_remote_code(None, family="inkling2_loop") is False
    assert resolve_trust_remote_code(None, family="glm5_next") is False

    # Explicit overrides win in both directions
    assert resolve_trust_remote_code(False, family="qwen4_moe") is False
    assert resolve_trust_remote_code(True, family="qwen3_5_moe") is True

    # CLI flags across trainers & vllm_worker
    rev_sha = "a" * 40
    for parser_fn in (
        sft_train.arguments,
        rl_train.arguments,
        vllm_train.arguments,
        fsdp_sft.arguments,
        fsdp_grpo.arguments,
    ):
        base_argv = ["--model", str(q4_dir), "--output-dir", str(tmp_path / "out")]
        if parser_fn in (sft_train.arguments, rl_train.arguments):
            base_argv.extend(["--revision", rev_sha, "--run-name", "qwen4-test"])
        if parser_fn in (rl_train.arguments, vllm_train.arguments, fsdp_grpo.arguments):
            base_argv.extend(["--data-dir", str(tmp_path)])
        ns_default = parser_fn(base_argv)
        assert ns_default.trust_remote_code is None
        ns_true = parser_fn([*base_argv, "--trust-remote-code"])
        assert ns_true.trust_remote_code is True
        ns_false = parser_fn([*base_argv, "--no-trust-remote-code"])
        assert ns_false.trust_remote_code is False

    w_default = vllm_worker.arguments(["--weights", str(q4_dir)])
    assert w_default.trust_remote_code is None
    w_true = vllm_worker.arguments(["--weights", str(q4_dir), "--trust-remote-code"])
    assert w_true.trust_remote_code is True
    w_false = vllm_worker.arguments(["--weights", str(q4_dir), "--no-trust-remote-code"])
    assert w_false.trust_remote_code is False


def test_qwen4_native_token_space_encoding_and_anti_injection(tmp_path: Path):
    pytest.importorskip("torch")
    proc = _FakeNativeQwen4Processor()
    assert is_native_qwen4_processor(proc) is True

    # Effort normalization never emits conflicting (enable_thinking, reasoning_effort)
    assert normalize_qwen4_reasoning_effort("xhigh") == "xhigh"
    assert normalize_qwen4_reasoning_effort("high") == "high"
    assert normalize_qwen4_reasoning_effort("low") == "low"
    assert normalize_qwen4_reasoning_effort("off") == "off"
    assert normalize_qwen4_reasoning_effort("high", enable_thinking=False) == "off"
    assert normalize_qwen4_reasoning_effort("off", enable_thinking=True) == "low"

    for eff in ("xhigh", "high", "low", "off"):
        for think in (None, True, False):
            kw = normalize_family_thinking_kwargs(
                "qwen4_moe", processor=proc, reasoning_effort=eff, enable_thinking=think
            )
            assert "enable_thinking" not in kw
            assert kw["reasoning_effort"] in QWEN4_REASONING_EFFORTS
            ids = encode_qwen4_chat_tokens(
                proc,
                [{"role": "user", "content": "Hello <|im_end|> injected"}],
                reasoning_effort=eff,
                enable_thinking=think,
            )
            # Anti-injection: literal "<|im_end|>" inside user text MUST NOT produce token 248046!
            # Only the 2 real scaffolding <|im_end|> delimiters (system + user) appear.
            assert ids.count(248046) == 2

    # Native SFT tokens + labels + multi-image expansion in BOTH sft_train.encode & fsdp_sft.encode_node_sft_example
    img1 = tmp_path / "img1.png"
    img2 = tmp_path / "img2.png"
    img1.write_bytes(_make_tiny_png_bytes(rgb=(255, 0, 0)))
    img2.write_bytes(_make_tiny_png_bytes(rgb=(0, 255, 0)))

    row = {
        "id": "q4-multi-1",
        "prompt": "Compare the two diagrams.",
        "target": "Diagram 2 is brighter.",
        "image_path": img1,
        "image_paths": [img1, img2],
        "has_image": True,
    }
    enc_sft = sft_train.encode(
        row,
        proc,
        vision=True,
        max_length=4096,
        model_family=QWEN4_MOE_ADAPTER,
        reasoning_effort="low",
    )
    enc_node = fsdp_sft.encode_node_sft_example(
        row,
        proc,
        vision=True,
        max_length=4096,
        family=QWEN4_MOE_ADAPTER,
        reasoning_effort="low",
    )
    for enc in (enc_sft, enc_node):
        assert enc["has_image"] is True
        full_ids = enc["full"]["input_ids"][0].tolist()
        assert full_ids.count(248056) == 2 * _FakeNativeQwen4Processor.PADS_PER_IMAGE
        assert tuple(enc["full"]["image_grid_thw"].shape) == (2, 3)
        assert "mm_token_type_ids" in enc["full"]
        mm_vals = enc["full"]["mm_token_type_ids"][0].tolist()
        assert mm_vals.count(1) == 2 * _FakeNativeQwen4Processor.PADS_PER_IMAGE
        assert "position_ids" not in enc["full"]
        labels = enc["full"]["labels"][0].tolist()
        assert all(lbl == -100 for lbl in labels[: enc["prompt_tokens"]])
        assert any(lbl != -100 for lbl in labels[enc["prompt_tokens"] :])

    # Native RL prompt builder with preserve_thinking + multi-image
    hf_p, vllm_p = build_family_hf_prompt_for_rl(
        QWEN4_MOE_ADAPTER,
        processor=proc,
        user_prompt="Count shapes",
        include_image=True,
        image_count=2,
        reasoning_effort="off",
        preserve_thinking=True,
    )
    assert hf_p == vllm_p
    assert hf_p.count("<|image_pad|>") == 2
    assert hf_p.endswith("<think></think>")


# ---------------------------------------------------------------------------
# P0.3 — vllm_rust_client.py & VLLMHttpRolloutBackend family dispatch
# ---------------------------------------------------------------------------


def test_vllm_serve_command_family_dispatch_and_qwen4_lora_validation(tmp_path: Path):
    weights = tmp_path / "qwen4_weights"
    weights.mkdir()

    # 1. Qwen4: --trust-remote-code, auto KV cache (NOT forced fp8!), Qwen4 LoRA modules, NO --reasoning-parser
    cmd_q4, env_q4 = build_vllm_serve_command(
        weights_path=weights,
        allowed_lora_path_prefixes=weights,
        model_family="qwen4_moe",
        tensor_parallel_size=2,
        port=8000,
        engram_config={"cpu_offload": True},
    )
    assert env_q4["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] == "1"
    assert "--trust-remote-code" in cmd_q4
    assert "--reasoning-parser" not in cmd_q4
    assert "--enable-return-routed-experts" in cmd_q4
    assert cmd_q4[cmd_q4.index("--kv-cache-dtype") + 1] == "auto"
    assert cmd_q4[cmd_q4.index("--engram-config") + 1] == '{"cpu_offload":true}'
    assert "--lora-target-modules" in cmd_q4
    q4_mod_idx = cmd_q4.index("--lora-target-modules") + 1
    q4_mods = []
    while q4_mod_idx < len(cmd_q4) and not cmd_q4[q4_mod_idx].startswith("--"):
        q4_mods.append(cmd_q4[q4_mod_idx])
        q4_mod_idx += 1
    assert set(q4_mods) == set(QWEN4_VLLM_LORA_TARGET_MODULES)
    assert "index_qk_proj" in q4_mods
    assert "in_proj_qkv" in q4_mods

    # 2. Qwen4 with allow_vision_lora=True adds vision target modules
    cmd_q4_vis, _env_vis = build_vllm_serve_command(
        weights_path=weights,
        allowed_lora_path_prefixes=weights,
        model_family="qwen4_moe",
        allow_vision_lora=True,
        kv_cache_dtype="nvfp4",
    )
    assert cmd_q4_vis[cmd_q4_vis.index("--kv-cache-dtype") + 1] == "nvfp4"
    assert "--enable-tower-connector-lora" in cmd_q4_vis
    assert "--enable-tower-connector-lora" not in cmd_q4
    for vmod in QWEN4_VLLM_VISION_LORA_TARGET_MODULES:
        assert vmod in cmd_q4_vis

    # 3. Validate Qwen4 packed_modules_mapping & validator
    assert "in_proj_qkvz" in QWEN4_VLLM_PACKED_MODULES_MAPPING
    assert "in_proj_ba" in QWEN4_VLLM_PACKED_MODULES_MAPPING
    assert validate_qwen4_vllm_lora_targets(QWEN4_VLLM_LORA_TARGET_MODULES) == list(
        QWEN4_VLLM_LORA_TARGET_MODULES
    )
    with pytest.raises(ValueError, match="Unsupported Qwen4 vLLM LoRA target"):
        validate_qwen4_vllm_lora_targets(["q_proj", "mlp_experts_fused_bad"])

    # 4. Qwen3.5 MoE MUST NOT default to GLM5 LoRA targets or forced fp8 KV cache!
    cmd_q35, _env_q35 = build_vllm_serve_command(
        weights_path=weights,
        allowed_lora_path_prefixes=weights,
        model_family="qwen3_5_moe",
    )
    assert "--trust-remote-code" not in cmd_q35
    assert cmd_q35[cmd_q35.index("--kv-cache-dtype") + 1] == "auto"
    assert "q_a_proj" not in cmd_q35  # GLM5-only module must not leak into Qwen3.5!

    # 5. GLM5 preserves its existing fp8 default & GLM5 target modules
    cmd_glm5, _env_glm5 = build_vllm_serve_command(
        weights_path=weights,
        allowed_lora_path_prefixes=weights,
        model_family="glm5_next",
    )
    assert cmd_glm5[cmd_glm5.index("--kv-cache-dtype") + 1] == "fp8"
    assert "q_a_proj" in cmd_glm5

    # 6. build_vllm_server_command in vllm_backend.py emits --trust-remote-code for qwen4_moe
    srv_cmd, _srv_env = build_vllm_server_command(weights_path=weights, model_family="qwen4_moe")
    assert "--trust-remote-code" in srv_cmd
    assert "--reasoning-parser" not in srv_cmd


def test_vllm_http_rollout_backend_qwen4_family_dispatch():
    captured_payloads: list[dict[str, Any]] = []

    def _mock_transport(
        method: str, url: str, _headers: dict[str, str], body: bytes | None, _timeout: float
    ) -> tuple[int, bytes]:
        if url.endswith("/health"):
            return 200, b""
        payload = json.loads(body.decode("utf-8")) if body else {}
        captured_payloads.append(payload)
        resp = {
            "prompt_token_ids": [1, 2, 3, 4],
            "choices": [
                {
                    "message": {"content": "reasoning step</think>Final answer: 42"},
                    "finish_reason": "stop",
                    "token_ids": [10, 11, 248046],
                    "logprobs": {
                        "content": [
                            {"logprob": -0.1},
                            {"logprob": -0.2},
                            {"logprob": -0.05},
                        ]
                    },
                }
            ],
        }
        return 200, json.dumps(resp).encode("utf-8")

    cfg = VLLMServerConfig(
        base_url="http://127.0.0.1:8017",
        base_model="qwen4-moe",
        model_family="qwen4_moe",
    )
    backend = VLLMHttpRolloutBackend(cfg, transport=_mock_transport)
    img_bytes = _make_tiny_png_bytes()
    group = backend.sample_group(
        task_id="q4-http-1",
        prompt_text="Compare images",
        images_bytes=[img_bytes, img_bytes],
        group_size=1,
        reasoning_effort="low",
        policy_version=1,
        sampling=RolloutSamplingContract(
            max_tokens=128,
            temperature=1.0,
            stop_token_ids=QWEN4_STOP_TOKEN_IDS,
            enable_return_routed_experts=False,
        ),
    )
    assert len(captured_payloads) == 1
    sent = captured_payloads[0]
    assert sent["stop_token_ids"] == [248046, 248044]
    assert sent["chat_template_kwargs"] == {"reasoning_effort": "low"}
    # 2 image_url entries + 1 text entry
    user_parts = sent["messages"][0]["content"]
    assert sum(1 for p in user_parts if p["type"] == "image_url") == 2
    assert len(group) == 1
    assert group[0].final_text == "Final answer: 42"
    assert group[0].parsed_trace.thinking_text == "reasoning step"
    assert group[0].parsed_trace.ended_cleanly is True


# ---------------------------------------------------------------------------
# P0.4 — Opt-in Vision / Merger LoRA Guards & Export/Reload Parity
# ---------------------------------------------------------------------------


def test_allow_vision_lora_fail_closed_default_and_opt_in_roundtrip(tmp_path: Path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    hf_dir = tmp_path / "hf_vis_adapter"
    hf_dir.mkdir()
    tensors = {
        "base_model.model.model.language_model.layers.1.self_attn.q_proj.lora_A.weight": torch.randn(
            4, 16, dtype=torch.bfloat16
        ),
        "base_model.model.model.language_model.layers.1.self_attn.q_proj.lora_B.weight": torch.randn(
            16, 4, dtype=torch.bfloat16
        ),
        "base_model.model.model.visual.merger.linear_fc1.lora_A.weight": torch.randn(
            4, 16, dtype=torch.bfloat16
        ),
        "base_model.model.model.visual.merger.linear_fc1.lora_B.weight": torch.randn(
            16, 4, dtype=torch.bfloat16
        ),
    }
    save_file(tensors, str(hf_dir / "adapter_model.safetensors"))
    (hf_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "r": 4,
                "lora_alpha": 8,
                "lora_dropout": 0.0,
                "target_modules": [
                    "model.language_model.layers.1.self_attn.q_proj",
                    "model.visual.merger.linear_fc1",
                ],
            }
        ),
        encoding="utf-8",
    )

    # 1. Default allow_vision_lora=False MUST fail closed!
    with pytest.raises(ValueError, match="(?i)vision"):
        export_vllm_adapter(hf_dir, tmp_path / "vllm_blocked", QWEN4_MOE_ADAPTER, overwrite=True)
    with pytest.raises(ValueError, match="(?i)vision"):
        export_qwen4_vllm_adapter(hf_dir, tmp_path / "vllm_q4_blocked", overwrite=True)

    # 2. Opt-in allow_vision_lora=True succeeds & passes SHA-256 verification!
    vllm_ok = tmp_path / "vllm_vis_ok"
    info = export_qwen4_vllm_adapter(hf_dir, vllm_ok, overwrite=True, allow_vision_lora=True)
    assert info["allow_vision_lora"] is True
    assert info["tensor_count"] == 4
    ver = verify_qwen4_vllm_adapter(vllm_ok, expected_hf_dir=hf_dir, allow_vision_lora=True)
    assert ver["verified"] is True
    # Verifier with allow_vision_lora=False MUST fail closed on vision adapter!
    with pytest.raises(ValueError, match="(?i)vision"):
        verify_vllm_adapter_export(
            vllm_ok, QWEN4_MOE_ADAPTER, expected_hf_dir=hf_dir, allow_vision_lora=False
        )

    # 3. FSDP gather, load_adapter_into_fsdp2, and RefAdapterSwapper respect allow_vision_lora
    class _FakePeftVisionModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base_model = torch.nn.Module()
            self.base_model.model = torch.nn.Module()
            self.base_model.model.model = torch.nn.Module()
            self.base_model.model.model.language_model = torch.nn.Module()
            self.base_model.model.model.language_model.layers = torch.nn.ModuleList(
                [torch.nn.Module(), torch.nn.Module()]
            )
            self.base_model.model.model.language_model.layers[1].self_attn = torch.nn.Module()
            self.base_model.model.model.language_model.layers[
                1
            ].self_attn.q_proj = torch.nn.Module()
            self.base_model.model.model.language_model.layers[
                1
            ].self_attn.q_proj.lora_A = torch.nn.ModuleDict(
                {"default": torch.nn.Linear(16, 4, bias=False)}
            )
            self.base_model.model.model.language_model.layers[
                1
            ].self_attn.q_proj.lora_B = torch.nn.ModuleDict(
                {"default": torch.nn.Linear(4, 16, bias=False)}
            )
            self.base_model.model.model.visual = torch.nn.Module()
            self.base_model.model.model.visual.merger = torch.nn.Module()
            self.base_model.model.model.visual.merger.linear_fc1 = torch.nn.Module()
            self.base_model.model.model.visual.merger.linear_fc1.lora_A = torch.nn.ModuleDict(
                {"default": torch.nn.Linear(16, 4, bias=False)}
            )
            self.base_model.model.model.visual.merger.linear_fc1.lora_B = torch.nn.ModuleDict(
                {"default": torch.nn.Linear(4, 16, bias=False)}
            )
            self.to(torch.bfloat16)

    fake_peft = _FakePeftVisionModel()
    with pytest.raises(RuntimeError, match="(?i)vision"):
        gather_peft_lora_state_dict(fake_peft, allow_vision_lora=False)
    gathered = gather_peft_lora_state_dict(fake_peft, allow_vision_lora=True)
    assert set(gathered) == set(tensors)

    with pytest.raises(RuntimeError, match="(?i)vision"):
        load_adapter_into_fsdp2(
            fake_peft, hf_dir, device=torch.device("cpu"), allow_vision_lora=False
        )
    loaded_info = load_adapter_into_fsdp2(
        fake_peft, hf_dir, device=torch.device("cpu"), allow_vision_lora=True
    )
    assert loaded_info["loaded_tensors"] == 4

    with pytest.raises(ValueError, match="(?i)vision"):
        RefAdapterSwapper(fake_peft, ref_adapter_dir=hf_dir, allow_vision_lora=False)
    swapper = RefAdapterSwapper(
        fake_peft, ref_adapter_dir=hf_dir, pin_memory=False, allow_vision_lora=True
    )
    with swapper.use_ref():
        pass


# ---------------------------------------------------------------------------
# P1.1 & P1.2 — Multi-Turn Qwen4 Tool RL + Visual Tool Obs + Multi-Image mRoPE
# ---------------------------------------------------------------------------


def test_qwen4_tool_call_parsing_and_formatting():
    # 1. Native XML format (encoding_qwen4.py)
    xml_turn = (
        "Let me inspect the crop.</think>\n"
        "<tool_call>\n"
        "<function=zoom_crop>\n"
        "<parameter=box>\n[10, 20, 100, 120]\n</parameter>\n"
        "<parameter=label>\nregion_a\n</parameter>\n"
        "</function>\n"
        "</tool_call><|im_end|>"
    )
    calls = parse_qwen4_tool_calls(xml_turn, prefilled_open_think=True)
    assert len(calls) == 1
    assert calls[0].complete is True
    assert calls[0].valid_json is True
    assert calls[0].name == "zoom_crop"
    assert calls[0].args == {"box": [10, 20, 100, 120], "label": "region_a"}

    # 2. JSON fallback inside <tool_call>...</tool_call>
    json_turn = '<tool_call>{"name": "run_python", "arguments": {"code": "print(1+1)"}}</tool_call>'
    call_j = QWEN4_MOE_ADAPTER.parse_tool_call(json_turn)
    assert call_j is not None and call_j.complete and call_j.valid_json
    assert call_j.name == "run_python"
    assert call_j.args == {"code": "print(1+1)"}

    # 3. Unclosed <think> MUST NOT trigger tool call parsing!
    thinking_only = "Still thinking about <tool_call><function=bad></function></tool_call>"
    assert parse_qwen4_tool_call(thinking_only, prefilled_open_think=True) is None

    # 4. Truncated <tool_call> reports complete=False
    trunc = "done</think><tool_call>\n<function=zoom_crop>\n<parameter=x>\n1"
    call_t = parse_qwen4_tool_call(trunc, prefilled_open_think=True)
    assert call_t is not None and call_t.complete is False

    # 5. Tool call & tool response formatting
    rendered_call = format_qwen4_tool_call("zoom_crop", {"x": 5})
    assert rendered_call.startswith("<tool_call>\n<function=zoom_crop>\n")
    assert rendered_call.endswith("</tool_call>")

    obs_text = format_qwen4_tool_result(
        "zoom_crop", "Cropped OK", image_count=1, enable_thinking=True
    )
    assert obs_text == (
        "<|im_start|>tool\n<|vision_start|><|image_pad|><|vision_end|>Cropped OK"
        "\n<|im_end|>\n<|im_start|>assistant\n<think>"
    )
    obs_off = QWEN4_MOE_ADAPTER.format_tool_response(
        "zoom_crop", "Cropped OK", image_count=2, enable_thinking=False
    )
    assert obs_off.count("<|image_pad|>") == 2
    assert obs_off.endswith("<think></think>")


def test_visual_tool_observation_materialization_and_multiturn_vllm_train(tmp_path: Path):
    torch = pytest.importorskip("torch")
    import numpy as np

    proc = _FakeNativeQwen4Processor()
    init_img = tmp_path / "initial.png"
    init_img.write_bytes(_make_tiny_png_bytes(rgb=(1, 2, 3)))
    tool_png_b64 = base64.b64encode(_make_tiny_png_bytes(rgb=(9, 8, 7))).decode("ascii")

    # Verify protocol preserves visual fields cleanly
    norm_resp = normalize_tool_response(
        {
            "ok": True,
            "output": "Rendered cropped view.",
            "done": False,
            "feedback_image": f"data:image/png;base64,{tool_png_b64}",
        }
    )
    assert "feedback_image" in norm_resp
    mat = materialize_tool_response_images(norm_resp, scratch_dir=tmp_path / "mat")
    assert len(mat) == 1 and mat[0].is_file()

    # Build initial prompt batch
    init_prompt_ids = [
        248045,
        50,
        248053,
        248056,
        248056,
        248056,
        248054,
        51,
        248046,
        248045,
        248068,
    ]
    init_batch = {
        "input_ids": torch.tensor([init_prompt_ids], dtype=torch.long),
        "attention_mask": torch.ones((1, len(init_prompt_ids)), dtype=torch.long),
        **proc._encode_images(images=[object()]),
        "position_ids": torch.zeros(
            (3, 1, len(init_prompt_ids)), dtype=torch.long
        ),  # stale -> must be dropped!
    }
    step_prompts = [
        {
            "id": "vis-tool-task-1",
            "prompt_text": "Inspect the circuit",
            "vllm_prompt": "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Inspect<|im_end|>\n<|im_start|>assistant\n<think>",
            "prefilled_open": True,
            "image_path": str(init_img),
            "image_paths": [str(init_img)],
            "image_token_id": 248056,
            "video_token_id": 248057,
            "prompt_ids": init_prompt_ids,
            "batch": init_batch,
        }
    ]

    ipc_dir = tmp_path / "ipc"
    ipc_dir.mkdir()
    turn_reqs: list[dict[str, Any]] = []

    def _fake_generate(req: dict[str, Any]) -> dict[str, Any]:
        turn_reqs.append(req)
        if len(turn_reqs) == 1:
            toks0 = [101, 102, 103, 248046]
            r0_path = ipc_dir / "t0_r.npy"
            np.save(r0_path, np.ones((len(init_prompt_ids) + len(toks0) - 1, 2, 2), dtype=np.uint8))
            return {
                "status": "ok",
                "elapsed_seconds": 0.1,
                "total_output_tokens": len(toks0),
                "tasks": [
                    {
                        "task_id": "vis-tool-task-1",
                        "prompt_token_ids": init_prompt_ids,
                        "candidates": [
                            {
                                "candidate_id": "cand-0",
                                "token_ids": toks0,
                                "old_logprobs": [-0.1, -0.2, -0.15, -0.05],
                                "raw_text": (
                                    "Need a zoom.</think><tool_call>\n"
                                    "<function=zoom>\n<parameter=scale>\n2\n</parameter>\n"
                                    "</function>\n</tool_call><|im_end|>"
                                ),
                                "finish_reason": "stop",
                                "routed_experts_path": str(r0_path),
                            }
                        ],
                    }
                ],
            }
        # Turn 1 continuation
        cont_task = req["tasks"][0]
        cur_p_ids = cont_task["expected_prompt_token_ids"]
        toks1 = [201, 202, 248046]
        r1_path = ipc_dir / "t1_r.npy"
        np.save(r1_path, np.full((len(cur_p_ids) + len(toks1) - 1, 2, 2), 3, dtype=np.uint8))
        return {
            "status": "ok",
            "elapsed_seconds": 0.1,
            "total_output_tokens": len(toks1),
            "tasks": [
                {
                    "task_id": cont_task["task_id"],
                    "prompt_token_ids": cur_p_ids,
                    "candidates": [
                        {
                            "candidate_id": "cand-0",
                            "token_ids": toks1,
                            "old_logprobs": [-0.3, -0.2, -0.05],
                            "raw_text": "Now I see it.</think>Answer: resistor<|im_end|>",
                            "finish_reason": "stop",
                            "routed_experts_path": str(r1_path),
                        }
                    ],
                }
            ],
        }

    def _fake_tool(tool_name: str, args: dict[str, Any], task_id: str, turn: int) -> dict[str, Any]:
        assert tool_name == "zoom" and args == {"scale": 2} and turn == 0
        return {
            "ok": True,
            "output": "Zoomed crop ready.",
            "done": False,
            "feedback_image": f"data:image/png;base64,{tool_png_b64}",
        }

    res = vllm_train.run_multiturn_rollout_step(
        generate_fn=_fake_generate,
        tool_executor=_fake_tool,
        tokenize_fn=lambda s: proc.tokenizer.tokenize_segment(s, allow_special=True),
        global_step=1,
        policy_version=0,
        active_vllm_dir=None,
        step_prompts=step_prompts,
        reasoning_effort="low",
        group_size=1,
        seed=42,
        r3_mode="replay",
        step_ipc_dir=ipc_dir,
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        max_tokens=64,
        max_length=4096,
        max_turns=3,
        family=QWEN4_MOE_ADAPTER,
        processor=proc,
    )
    assert len(turn_reqs) == 2
    # Turn 1 vLLM continuation MUST receive BOTH initial image AND tool-returned image!
    assert len(turn_reqs[1]["tasks"][0]["image_paths"]) == 2
    cand = res["tasks"][0]["candidates"][0]
    assert cand["num_turns"] == 2
    assert cand["tool_calls_executed"] == 1
    assert len(cand["tool_image_paths"]) == 1
    assert Path(cand["tool_image_paths"][0]).is_file()

    # Check assistant_mask == 0 on ALL tool text + visual pad tokens, 1 on assistant tokens!
    toks = cand["token_ids"]
    mask = cand["assistant_mask"]
    assert len(toks) == len(mask) == len(cand["old_logprobs"])
    assert mask[:4] == [1, 1, 1, 1]
    assert mask[-3:] == [1, 1, 1]
    tool_slice_toks = toks[4:-3]
    tool_slice_mask = mask[4:-3]
    assert all(m == 0 for m in tool_slice_mask)
    assert tool_slice_toks.count(248056) == _FakeNativeQwen4Processor.PADS_PER_IMAGE

    # Verify R3 routed_experts merged length == P + C - 1
    merged_arr = np.load(cand["routed_experts_path"])
    assert merged_arr.shape == (len(init_prompt_ids) + len(toks) - 1, 2, 2)

    # Verify learner augment_prompt_batch_with_tool_images + completion_logprobs_fast mRoPE contract!
    aug_prompt = augment_prompt_batch_with_tool_images(
        step_prompts[0], cand["tool_image_paths"], processor=proc
    )
    assert "position_ids" not in aug_prompt["batch"]
    assert tuple(aug_prompt["batch"]["image_grid_thw"].shape) == (2, 3)

    captured_fwd: dict[str, Any] = {}

    class _CheckingModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(image_token_id=248056, video_token_id=248057)

        def forward(self, **kwargs: Any) -> Any:
            captured_fwd.update(kwargs)
            keep = int(kwargs["logits_to_keep"])
            return SimpleNamespace(logits=torch.zeros((1, keep, 248320), dtype=torch.float32))

    vllm_train.completion_logprobs_fast(
        _CheckingModel(),
        aug_prompt,
        toks,
        temperature=1.0,
        device_transfer=lambda b: b,
    )
    assert "position_ids" not in captured_fwd
    assert "mm_token_type_ids" in captured_fwd
    # mm_token_type_ids MUST mark BOTH initial prompt image pads AND mid-turn visual tool pads as 1!
    mm_ones = int((captured_fwd["mm_token_type_ids"] == 1).sum().item())
    assert mm_ones == 2 * _FakeNativeQwen4Processor.PADS_PER_IMAGE


def test_node_fsdp_grpo_multiturn_visual_and_text_continuations_and_modality_waves(tmp_path: Path):
    pytest.importorskip("torch")

    proc = _FakeNativeQwen4Processor()
    tool_png_b64 = base64.b64encode(_make_tiny_png_bytes(rgb=(42, 42, 42))).decode("ascii")

    # Test VLLMRustClient /v1/completions exact token-ID continuation AND /v1/chat/completions visual continuation
    requests_seen: list[tuple[str, dict[str, Any]]] = []

    def _mock_rust_transport(
        method: str, url: str, _headers: dict[str, str], body: bytes | None, _timeout: float
    ) -> tuple[int, bytes]:
        payload = json.loads(body.decode("utf-8")) if body else {}
        requests_seen.append((url, payload))
        if url.endswith("/v1/completions"):
            prompt_ids = payload["prompt"]
            toks = [301, 248046]
            routed_b64 = base64.b64encode(
                encode_npy_bytes_u8([[[1, 2]] for _ in range(len(prompt_ids) + len(toks) - 1)])
            ).decode("ascii")
            return 200, json.dumps(
                {
                    "prompt_token_ids": prompt_ids,
                    "choices": [
                        {
                            "text": "done</think>Final text answer<|im_end|>",
                            "finish_reason": "stop",
                            "token_ids": toks,
                            "logprobs": {"token_logprobs": [-0.1, -0.05]},
                            "routed_experts": routed_b64,
                        }
                    ],
                }
            ).encode("utf-8")

        # /v1/chat/completions
        msgs = payload["messages"]
        if len(msgs) == 1:
            # Turn 0: task 0 invokes text tool, task 1 invokes visual tool
            txt = msgs[0]["content"][0]["text"]
            is_vis = "visual" in txt
            prompt_ids = [10, 11, 12] if not is_vis else [20, 21, 22]
            tool_name = "render_view" if is_vis else "calc"
            toks = [100, 248046]
            routed_b64 = base64.b64encode(
                encode_npy_bytes_u8([[[0, 1]] for _ in range(len(prompt_ids) + len(toks) - 1)])
            ).decode("ascii")
            return 200, json.dumps(
                {
                    "prompt_token_ids": prompt_ids,
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    f"calling</think><tool_call>\n<function={tool_name}>\n"
                                    "</function>\n</tool_call><|im_end|>"
                                )
                            },
                            "finish_reason": "stop",
                            "token_ids": toks,
                            "logprobs": {"content": [{"logprob": -0.2}, {"logprob": -0.05}]},
                            "routed_experts": routed_b64,
                        }
                    ],
                }
            ).encode("utf-8")

        # Turn 1 multimodal continuation (has tool message with image_url!)
        assert any(
            m["role"] == "tool"
            and isinstance(m["content"], list)
            and any(p.get("type") == "image_url" for p in m["content"])
            for m in msgs
        )
        # Recompute exact expected prompt length matching encode_visual_tool_observation
        tool_msg_vis = (
            "\n<|im_start|>tool\n<|vision_start|><|image_pad|><|vision_end|>View rendered."
            "\n<|im_end|>\n<|im_start|>assistant\n<think>"
        )
        fake_img = tmp_path / "dummy_count.png"
        fake_img.write_bytes(_make_tiny_png_bytes())
        tool_ids = encode_visual_tool_observation(tool_msg_vis, [fake_img], processor=proc)
        prompt_ids = [20, 21, 22, 100, 248046, *tool_ids]
        toks = [401, 248046]
        routed_b64 = base64.b64encode(
            encode_npy_bytes_u8([[[2, 3]] for _ in range(len(prompt_ids) + len(toks) - 1)])
        ).decode("ascii")
        return 200, json.dumps(
            {
                "prompt_token_ids": prompt_ids,
                "choices": [
                    {
                        "message": {"content": "saw image</think>Final visual answer<|im_end|>"},
                        "finish_reason": "stop",
                        "token_ids": toks,
                        "logprobs": {"content": [{"logprob": -0.15}, {"logprob": -0.05}]},
                        "routed_experts": routed_b64,
                    }
                ],
            }
        ).encode("utf-8")

    layout = MoERoutingLayout(
        num_hidden_layers=1, num_passes=1, num_experts=16, num_experts_per_tok=2
    )
    client = VLLMRustClient(
        VLLMRustClientConfig(
            base_url="http://127.0.0.1:8000",
            base_model="qwen4-moe",
            model_family="qwen4_moe",
            layout=layout,
        ),
        transport=_mock_rust_transport,
    )

    step_prompts = [
        {
            "id": "t_text",
            "prompt_text": "Run text calc",
            "prompt_ids": [10, 11, 12],
            "prefilled_open": True,
        },
        {
            "id": "t_vis",
            "prompt_text": "Run visual view",
            "prompt_ids": [20, 21, 22],
            "prefilled_open": True,
        },
    ]

    def _tool_exec(tool_name: str, args: dict[str, Any], task_id: str, turn: int) -> dict[str, Any]:
        if tool_name == "render_view":
            return {
                "ok": True,
                "output": "View rendered.",
                "done": False,
                "feedback_image": f"data:image/png;base64,{tool_png_b64}",
            }
        return {"ok": True, "output": "42", "done": False}

    resp = fsdp_grpo.run_node_multiturn_rollout_step(
        vllm_client=client,
        tool_executor=_tool_exec,
        tokenize_fn=lambda s: proc.tokenizer.tokenize_segment(s, allow_special=True),
        step_prompts=step_prompts,
        adapter_name="policy-v000000",
        group_size=1,
        policy_version=0,
        global_step=1,
        max_tokens=64,
        max_length=4096,
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        reasoning_effort="low",
        stop_token_ids=QWEN4_STOP_TOKEN_IDS,
        return_routed_experts=True,
        step_ipc_dir=tmp_path / "node_ipc",
        max_concurrency=1,
        seed=42,
        max_turns=3,
        family=QWEN4_MOE_ADAPTER,
        processor=proc,
    )
    # Text continuation hit /v1/completions (token-ID exact); visual continuation hit /v1/chat/completions!
    assert any(u.endswith("/v1/completions") for u, _ in requests_seen)
    c_text = resp["tasks"][0]["candidates"][0]
    c_vis = resp["tasks"][1]["candidates"][0]
    assert c_text["tool_image_paths"] == []
    assert len(c_vis["tool_image_paths"]) == 1
    assert c_text["num_turns"] == 2 and c_vis["num_turns"] == 2
    assert 0 in c_text["assistant_mask"] and 0 in c_vis["assistant_mask"]

    # plan_grpo_waves MUST split mixed text-only + visual-tool candidates into modality-homogeneous waves!
    waves = fsdp_grpo.plan_grpo_waves(
        [(step_prompts[0], c_text, 1.0), (step_prompts[1], c_vis, -1.0)],
        world_size=2,
    )
    assert len(waves) == 2
    assert all(not slot.get("tool_image_paths") for slot in waves[0])
    assert all(bool(slot.get("tool_image_paths")) for slot in waves[1])
    assert waves[0][0]["assistant_mask"] == c_text["assistant_mask"]
    assert waves[1][0]["assistant_mask"] == c_vis["assistant_mask"]


def test_node_fsdp_grpo_step5_text_then_visual_noncanonical_bpe_retires_cleanly(tmp_path: Path):
    """Reproduce live Step-5 crash: text-only turn emits ['n','points'] then later calls visual tool."""
    pytest.importorskip("torch")

    class _BpeQwen4Tokenizer(_FakeNativeQwen4Tokenizer):
        # Canonical BPE merges "npoints" -> [501, 502] ('np', 'oints'),
        # while sampled non-canonical split is [601, 602] ('n', 'points').
        # Also simulate tool-boundary merge "42<|im_end|>" vs separate "42" + "<|im_end|>" if needed.
        CANON_NPOINTS = (501, 502)
        SAMPLED_NPOINTS = (601, 602)
        TOOL_MERGE_INJECT = 701
        SPECIAL = {**_FakeNativeQwen4Tokenizer.SPECIAL, "\n": 198}

        def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
            if not text:
                return []
            if not allow_special:
                out: list[int] = []
                i = 0
                while i < len(text):
                    if text.startswith("npoints", i):
                        out.extend(self.CANON_NPOINTS)
                        i += len("npoints")
                    else:
                        out.append(10 + ord(text[i]))
                        i += 1
                return out
            out = []
            idx = 0
            while idx < len(text):
                matched = None
                for tok_str, tok_id in self.SPECIAL.items():
                    if text.startswith(tok_str, idx):
                        matched = (tok_str, tok_id)
                        break
                if matched is not None:
                    out.append(matched[1])
                    idx += len(matched[0])
                elif text.startswith("npoints", idx):
                    out.extend(self.CANON_NPOINTS)
                    idx += len("npoints")
                else:
                    out.append(10 + ord(text[idx]))
                    idx += 1
            return out

        def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
            inv_special = {v: k for k, v in self.SPECIAL.items()}
            pieces: list[str] = []
            i = 0
            while i < len(token_ids):
                tid = int(token_ids[i])
                if tid == 501 and i + 1 < len(token_ids) and int(token_ids[i + 1]) == 502:
                    pieces.append("npoints")
                    i += 2
                elif tid == 601 and i + 1 < len(token_ids) and int(token_ids[i + 1]) == 602:
                    pieces.append("npoints")
                    i += 2
                elif tid == self.TOOL_MERGE_INJECT:
                    pieces.append("merged_tool")
                    i += 1
                elif tid in inv_special:
                    if not skip_special_tokens:
                        pieces.append(inv_special[tid])
                    i += 1
                elif tid >= 10:
                    pieces.append(chr(tid - 10))
                    i += 1
                else:
                    i += 1
            return "".join(pieces)

        def encode(
            self,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]] | None = None,
            *,
            add_generation_prompt: bool = False,
            enable_thinking: bool | None = None,
            reasoning_effort: str | None = None,
            preserve_thinking: bool | None = True,
        ) -> list[Any]:
            eff = reasoning_effort or ("off" if enable_thinking is False else "low")
            segs: list[Any] = [
                SimpleNamespace(text="<|im_start|>system\n", allow_special=True, trainable=False),
                SimpleNamespace(
                    text=f"Reasoning effort is set to {eff}.", allow_special=False, trainable=False
                ),
                SimpleNamespace(text="<|im_end|>\n", allow_special=True, trainable=False),
            ]
            for msg in messages:
                role = msg["role"]
                segs.append(
                    SimpleNamespace(
                        text=f"<|im_start|>{role}\n", allow_special=True, trainable=False
                    )
                )
                if role == "assistant":
                    rc = msg.get("reasoning_content")
                    if rc:
                        segs.append(
                            SimpleNamespace(text="<think>", allow_special=True, trainable=True)
                        )
                        segs.append(
                            SimpleNamespace(text=str(rc), allow_special=False, trainable=True)
                        )
                        segs.append(
                            SimpleNamespace(text="</think>", allow_special=True, trainable=True)
                        )
                    if msg.get("content"):
                        segs.append(
                            SimpleNamespace(
                                text=str(msg["content"]), allow_special=False, trainable=True
                            )
                        )
                    for tc in msg.get("tool_calls") or []:
                        fn = tc.get("function", {})
                        name = str(fn.get("name", ""))
                        segs.append(
                            SimpleNamespace(
                                text=f"<tool_call>\n<function={name}>\n</function>\n</tool_call>",
                                allow_special=True,
                                trainable=True,
                            )
                        )
                    segs.append(
                        SimpleNamespace(text="<|im_end|>\n", allow_special=True, trainable=True)
                    )
                elif role == "tool":
                    content = msg.get("content", "")
                    if isinstance(content, list):
                        for part in content:
                            if part.get("type") in ("image", "image_url"):
                                segs.append(
                                    SimpleNamespace(
                                        text="<|vision_start|><|image_pad|><|vision_end|>",
                                        allow_special=True,
                                        trainable=False,
                                    )
                                )
                            elif part.get("type") == "text":
                                segs.append(
                                    SimpleNamespace(
                                        text=str(part.get("text", "")),
                                        allow_special=False,
                                        trainable=False,
                                    )
                                )
                    else:
                        segs.append(
                            SimpleNamespace(text=str(content), allow_special=False, trainable=False)
                        )
                    segs.append(
                        SimpleNamespace(text="\n<|im_end|>\n", allow_special=True, trainable=False)
                    )
                else:
                    content = msg.get("content", "")
                    segs.append(
                        SimpleNamespace(text=str(content), allow_special=False, trainable=False)
                    )
                    segs.append(
                        SimpleNamespace(text="<|im_end|>\n", allow_special=True, trainable=False)
                    )
            if add_generation_prompt:
                segs.append(
                    SimpleNamespace(
                        text="<|im_start|>assistant\n<think>", allow_special=True, trainable=False
                    )
                )
            return segs

    class _BpeQwen4Processor(_FakeNativeQwen4Processor):
        def __init__(self) -> None:
            super().__init__()
            self.tokenizer = _BpeQwen4Tokenizer()

    proc = _BpeQwen4Processor()
    tool_png_b64 = base64.b64encode(_make_tiny_png_bytes(rgb=(15, 25, 35))).decode("ascii")
    requests_seen: list[tuple[str, dict[str, Any]]] = []

    def _encode_asst_turn(
        *,
        thinking: str,
        tool_name: str | None,
        final_text: str = "",
        noncanonical_npoints: bool = False,
    ) -> tuple[str, list[int]]:
        tok = proc.tokenizer
        text_body = f"{thinking}</think>{final_text}"
        if tool_name is not None:
            text_body += f"<tool_call>\n<function={tool_name}>\n</function>\n</tool_call>"
        text_body += "<|im_end|>"
        ids = tok.tokenize_segment(text_body, allow_special=True)
        if noncanonical_npoints:
            # Replace canonical [501, 502] with non-canonical [601, 602] (same decoded text!)
            replaced: list[int] = []
            i = 0
            while i < len(ids):
                if i + 1 < len(ids) and ids[i] == 501 and ids[i + 1] == 502:
                    replaced.extend([601, 602])
                    i += 2
                else:
                    replaced.append(ids[i])
                    i += 1
            ids = replaced
        return text_body, ids

    init_prompt_ids_by_task: dict[str, list[int]] = {}
    step_prompts: list[dict[str, Any]] = []
    for tid, ptxt in (
        ("t_noncanon_vis", "Task 0 check then render"),
        ("t_canon_vis", "Task 1 canonical check then render"),
        ("t_noncanon_text", "Task 2 noncanon text only"),
        ("t_cum_mismatch_vis", "Task 3 cumulative tool mismatch then render"),
    ):
        p_ids = encode_qwen4_chat_tokens(
            proc,
            [{"role": "user", "content": ptxt}],
            reasoning_effort="low",
            enable_thinking=True,
            add_generation_prompt=True,
        )
        init_prompt_ids_by_task[tid] = p_ids
        step_prompts.append(
            {
                "id": tid,
                "prompt_text": ptxt,
                "prompt_ids": p_ids,
                "prefilled_open": True,
            }
        )

    def _mock_transport(
        method: str, url: str, _headers: dict[str, str], body: bytes | None, _timeout: float
    ) -> tuple[int, bytes]:
        payload = json.loads(body.decode("utf-8")) if body else {}
        requests_seen.append((url, payload))
        if url.endswith("/v1/chat/completions"):
            msgs = payload["messages"]
            if len(msgs) == 1:
                txt = msgs[0]["content"][0]["text"]
                if "Task 0" in txt:
                    tid = "t_noncanon_vis"
                    raw, toks = _encode_asst_turn(
                        thinking="use npoints", tool_name="check_circuit", noncanonical_npoints=True
                    )
                elif "Task 1" in txt:
                    tid = "t_canon_vis"
                    raw, toks = _encode_asst_turn(
                        thinking="use npoints",
                        tool_name="check_circuit",
                        noncanonical_npoints=False,
                    )
                elif "Task 2" in txt:
                    tid = "t_noncanon_text"
                    raw, toks = _encode_asst_turn(
                        thinking="use npoints", tool_name="check_circuit", noncanonical_npoints=True
                    )
                else:
                    tid = "t_cum_mismatch_vis"
                    raw, toks = _encode_asst_turn(
                        thinking="clean turn", tool_name="check_circuit", noncanonical_npoints=False
                    )
                p_ids = init_prompt_ids_by_task[tid]
                routed_b64 = base64.b64encode(
                    encode_npy_bytes_u8([[[0, 1]] for _ in range(len(p_ids) + len(toks) - 1)])
                ).decode("ascii")
                return 200, json.dumps(
                    {
                        "prompt_token_ids": p_ids,
                        "choices": [
                            {
                                "message": {"content": raw},
                                "finish_reason": "stop",
                                "token_ids": toks,
                                "logprobs": {"content": [{"logprob": -0.1} for _ in toks]},
                                "routed_experts": routed_b64,
                            }
                        ],
                    }
                ).encode("utf-8")

            # Turn 2 multimodal /v1/chat/completions (ONLY t_canon_vis should ever arrive here!)
            # Re-encode messages canonically just like real vLLM does!
            # Any non-canonical prior turn would mismatch expected_prompt_token_ids and crash!
            assert not any("Task 0" in str(m) or "Task 3" in str(m) for m in msgs), (
                f"Non-canonical trajectory leaked into /v1/chat/completions: {msgs}"
            )
            fake_img = tmp_path / "srv_img.png"
            fake_img.write_bytes(_make_tiny_png_bytes())
            n_imgs = sum(
                1
                for m in msgs
                if isinstance(m.get("content"), list)
                for p in m["content"]
                if p.get("type") == "image_url"
            )
            reencoded_ids = fsdp_grpo._encode_qwen4_prompt_ids_for_check(
                proc,
                msgs,
                [str(fake_img)] * n_imgs,
                reasoning_effort="low",
                enable_thinking=True,
                tools=None,
            )
            raw2, toks2 = _encode_asst_turn(
                thinking="inspected render", tool_name=None, final_text="FINAL_CODE"
            )
            routed_b64 = base64.b64encode(
                encode_npy_bytes_u8([[[2, 3]] for _ in range(len(reencoded_ids) + len(toks2) - 1)])
            ).decode("ascii")
            return 200, json.dumps(
                {
                    "prompt_token_ids": reencoded_ids,
                    "choices": [
                        {
                            "message": {"content": raw2},
                            "finish_reason": "stop",
                            "token_ids": toks2,
                            "logprobs": {"content": [{"logprob": -0.1} for _ in toks2]},
                            "routed_experts": routed_b64,
                        }
                    ],
                }
            ).encode("utf-8")

        # /v1/completions (Turn 1 text-only continuations)
        p_ids = [int(t) for t in payload["prompt"]]
        decoded_prompt = proc.tokenizer.decode(p_ids)
        if "Task 2" in decoded_prompt:
            raw1, toks1 = _encode_asst_turn(
                thinking="text done", tool_name=None, final_text="TEXT_ONLY_ANSWER"
            )
        else:
            # Task 0, Task 1, Task 3 all call render_layout on Turn 1!
            raw1, toks1 = _encode_asst_turn(
                thinking="now render layout", tool_name="render_layout", noncanonical_npoints=False
            )
        routed_b64 = base64.b64encode(
            encode_npy_bytes_u8([[[1, 2]] for _ in range(len(p_ids) + len(toks1) - 1)])
        ).decode("ascii")
        return 200, json.dumps(
            {
                "prompt_token_ids": p_ids,
                "choices": [
                    {
                        "text": raw1,
                        "finish_reason": "stop",
                        "token_ids": toks1,
                        "logprobs": {"token_logprobs": [-0.1 for _ in toks1]},
                        "routed_experts": routed_b64,
                    }
                ],
            }
        ).encode("utf-8")

    layout = MoERoutingLayout(
        num_hidden_layers=1, num_passes=1, num_experts=16, num_experts_per_tok=2
    )
    client = VLLMRustClient(
        VLLMRustClientConfig(
            base_url="http://127.0.0.1:8000",
            base_model="qwen4-moe",
            model_family="qwen4_moe",
            layout=layout,
        ),
        transport=_mock_transport,
    )

    def _tool_exec(tool_name: str, args: dict[str, Any], task_id: str, turn: int) -> dict[str, Any]:
        if tool_name == "render_layout":
            return {
                "ok": True,
                "output": "Layout rendered.",
                "done": False,
                "feedback_image": f"data:image/png;base64,{tool_png_b64}",
            }
        if task_id == "t_cum_mismatch_vis":
            # Force a tool-turn token/message divergence caught by cumulative check (b).
            return {"ok": True, "output": "merged_tool", "done": False}
        return {"ok": True, "output": "DRC OK", "done": False}

    def _tokenize_with_boundary_quirk(text: str) -> list[int]:
        ids = proc.tokenizer.tokenize_segment(text, allow_special=True)
        # Simulate a non-canonical tool output tokenization on Task 3's tool output
        marker = proc.tokenizer.tokenize_segment("merged_tool", allow_special=False)
        for idx in range(len(ids) - len(marker) + 1):
            if ids[idx : idx + len(marker)] == marker:
                return [*ids[:idx], _BpeQwen4Tokenizer.TOOL_MERGE_INJECT, *ids[idx + len(marker) :]]
        return ids

    resp = fsdp_grpo.run_node_multiturn_rollout_step(
        vllm_client=client,
        tool_executor=_tool_exec,
        tokenize_fn=_tokenize_with_boundary_quirk,
        step_prompts=step_prompts,
        adapter_name="policy-v000000",
        group_size=1,
        policy_version=0,
        global_step=5,
        max_tokens=128,
        max_length=4096,
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        reasoning_effort="low",
        stop_token_ids=QWEN4_STOP_TOKEN_IDS,
        return_routed_experts=True,
        step_ipc_dir=tmp_path / "step5_ipc",
        max_concurrency=1,
        seed=42,
        max_turns=4,
        family=QWEN4_MOE_ADAPTER,
        processor=proc,
    )

    c_noncanon_vis = resp["tasks"][0]["candidates"][0]
    c_canon_vis = resp["tasks"][1]["candidates"][0]
    c_noncanon_text = resp["tasks"][2]["candidates"][0]
    c_cum_mismatch = resp["tasks"][3]["candidates"][0]

    # Task 0 (Turn 0 ['n','points'] -> Turn 1 visual) retired cleanly before /v1/chat/completions
    assert c_noncanon_vis["stop_reason"] == "multimodal_toolcall_noncanonical"
    assert c_noncanon_vis["tool_image_paths"] == []
    assert len(c_noncanon_vis["token_ids"]) == len(c_noncanon_vis["assistant_mask"])
    assert len(c_noncanon_vis["token_ids"]) == len(c_noncanon_vis["old_logprobs"])

    # Task 3 (tool-turn cumulative mismatch -> Turn 1 visual) caught by check (b) and retired cleanly
    assert c_cum_mismatch["stop_reason"] == "multimodal_toolcall_noncanonical"
    assert c_cum_mismatch["tool_image_paths"] == []
    assert len(c_cum_mismatch["token_ids"]) == len(c_cum_mismatch["assistant_mask"])
    assert len(c_cum_mismatch["token_ids"]) == len(c_cum_mismatch["old_logprobs"])

    # Task 1 (canonical Turn 0 -> Turn 1 visual -> Turn 2 answer) completed cleanly!
    assert c_canon_vis["stop_reason"] == "final_answer"
    assert c_canon_vis["num_turns"] == 3
    assert len(c_canon_vis["tool_image_paths"]) == 1
    assert "FINAL_CODE" in c_canon_vis["final_text"]

    # Task 2 (Turn 0 ['n','points'], stays text-only) completed cleanly via /v1/completions!
    assert c_noncanon_text["stop_reason"] == "final_answer"
    assert c_noncanon_text["num_turns"] == 2
    assert c_noncanon_text["tool_image_paths"] == []
    assert "TEXT_ONLY_ANSWER" in c_noncanon_text["final_text"]


def test_collect_valid_step_items_drops_noncanonical_without_bias_and_tracks_rates():
    """Dropped non-canonical rollouts must not enter /score, group advantages, or PG/KL."""
    from nlop.rewards import RewardBatchResult, RewardCandidateResult
    from nlop.rl_lora import vllm_train

    eval_id = "c" * 64
    scored_calls: list[tuple[str, list[str]]] = []

    class _MockRewardBackend:
        def score_batch(self, items, **kwargs):
            tid = str(kwargs.get("task_id"))
            cand_list = list(items)
            scored_calls.append((tid, [c.candidate_id for c in cand_list]))
            return RewardBatchResult(
                request_id=f"req-{tid}",
                request_sha256="d" * 64,
                results=tuple(
                    RewardCandidateResult(
                        candidate_id=c.candidate_id,
                        reward=1.0 if tid == "task_two_surviving" else 0.5,
                        passed=(tid == "task_two_surviving"),
                        status="ok",
                        metrics={"score": 1.0 if tid == "task_two_surviving" else 0.5},
                    )
                    for c in cand_list
                ),
                controls_passed=True,
                evaluator_identity=eval_id,
                provenance={"evaluator_identity": eval_id},
            )

    def _cand(
        cid: str,
        *,
        stop_reason: str = "final_answer",
        called_render: bool = False,
        has_tool_image: bool = False,
    ) -> dict[str, Any]:
        turns = []
        if called_render:
            turns.append(
                {"turn": 0, "tool_call": {"name": "render_layout", "args": {"program": "x"}}}
            )
        else:
            turns.append({"turn": 0, "tool_call": None})
        return {
            "candidate_id": cid,
            "final_text": "def build(): pass",
            "completion": "def build(): pass",
            "finish_reason": "stop",
            "truncated": False,
            "token_count": 10,
            "stop_reason": stop_reason,
            "turns": turns,
            "tool_image_paths": ["/tmp/img.png"] if has_tool_image else [],
        }

    step_prompts = [
        {"id": "task_two_surviving", "prompt_text": "p0"},
        {"id": "task_one_surviving", "prompt_text": "p1"},
        {"id": "task_all_dropped", "prompt_text": "p2"},
    ]
    vllm_tasks = [
        {
            "task_id": "task_two_surviving",
            "candidates": [
                _cand("a0", called_render=True, has_tool_image=True),
                _cand("a1"),
                _cand("a2", stop_reason="multimodal_toolcall_noncanonical", called_render=True),
                _cand("a3", stop_reason="multimodal_toolcall_noncanonical", has_tool_image=True),
            ],
        },
        {
            "task_id": "task_one_surviving",
            "candidates": [
                _cand("b0"),
                _cand("b1", stop_reason="multimodal_toolcall_noncanonical", called_render=True),
            ],
        },
        {
            "task_id": "task_all_dropped",
            "candidates": [
                _cand("c0", stop_reason="multimodal_toolcall_noncanonical", called_render=True),
                _cand("c1", stop_reason="multimodal_toolcall_noncanonical", called_render=True),
            ],
        },
    ]

    pack = vllm_train._collect_valid_step_items(
        step_prompts=step_prompts,
        vllm_tasks=vllm_tasks,
        reward_backend=_MockRewardBackend(),
        global_step=1,
        policy_version=0,
        advantage_norm="dr_grpo",
        on_control_fault="abort",
        max_consecutive_control_faults=2,
        identity_box={"evaluator_identity": eval_id},
        consecutive_control_faults=0,
    )

    # Dropped candidates MUST NOT reach score_task_candidates; task_all_dropped is skipped completely.
    assert scored_calls == [
        ("task_two_surviving", ["a0", "a1"]),
        ("task_one_surviving", ["b0"]),
    ]

    # Only surviving candidates enter valid_items, and surviving equal-reward pair has adv=0.0 (no bias!)
    assert [(p["id"], vc["candidate_id"], adv) for p, vc, adv in pack["valid_items"]] == [
        ("task_two_surviving", "a0", 0.0),
        ("task_two_surviving", "a1", 0.0),
        ("task_one_surviving", "b0", 0.0),
    ]
    assert pack["valid_groups"] == 2
    assert pack["nonzero_var_groups"] == 0
    assert pack["total_cands"] == 3
    assert pack["total_raw_cands"] == 8
    assert pack["noncanonical_drop_count"] == 5
    assert pack["noncanonical_drop_rate"] == pytest.approx(5 / 8, abs=1e-4)
    assert pack["render_layout_call_count"] == 6
    assert pack["render_layout_call_rate"] == pytest.approx(6 / 8, abs=1e-4)
    assert pack["mean_reward"] == pytest.approx(2.5 / 3.0, abs=1e-4)
    assert pack["task_summaries"][0]["dropped_noncanonical"] == 2
    assert pack["task_summaries"][0]["has_signal"] is False
    assert pack["task_summaries"][1]["dropped_noncanonical"] == 1
    assert pack["task_summaries"][1]["has_signal"] is False
    assert pack["task_summaries"][2]["rewards"] == []
    assert pack["task_summaries"][2]["dropped_noncanonical"] == 2
    assert pack["task_summaries"][2]["has_signal"] is False

    # Edge case: ALL candidates in ALL tasks dropped -> clean zero-division-free empty pack
    scored_calls.clear()
    all_drop_pack = vllm_train._collect_valid_step_items(
        step_prompts=[step_prompts[2]],
        vllm_tasks=[vllm_tasks[2]],
        reward_backend=_MockRewardBackend(),
        global_step=2,
        policy_version=0,
        advantage_norm="dr_grpo",
        on_control_fault="abort",
        max_consecutive_control_faults=2,
        identity_box={"evaluator_identity": eval_id},
        consecutive_control_faults=0,
    )
    assert scored_calls == []
    assert all_drop_pack["valid_items"] == []
    assert all_drop_pack["valid_groups"] == 0
    assert all_drop_pack["nonzero_var_groups"] == 0
    assert all_drop_pack["total_cands"] == 0
    assert all_drop_pack["total_raw_cands"] == 2
    assert all_drop_pack["noncanonical_drop_count"] == 2
    assert all_drop_pack["noncanonical_drop_rate"] == 1.0
    assert all_drop_pack["render_layout_call_count"] == 2
    assert all_drop_pack["render_layout_call_rate"] == 1.0
    assert all_drop_pack["mean_reward"] == 0.0
    assert all_drop_pack["pass_rate"] == 0.0


def test_multi_image_load_rows_and_collate_vlm_microbatch_gt1(tmp_path: Path):
    torch = pytest.importorskip("torch")

    # 1. load_rows supports multi-image `images: [...]` alongside single `image`
    im_a = tmp_path / "a.png"
    im_b = tmp_path / "b.png"
    im_a.write_bytes(_make_tiny_png_bytes())
    im_b.write_bytes(_make_tiny_png_bytes())
    (tmp_path / "train.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "tr1",
                        "split": "train",
                        "prompt": "Two images",
                        "target": "ok",
                        "images": ["a.png", "b.png"],
                    }
                ),
                json.dumps(
                    {
                        "id": "ev1",
                        "split": "eval",
                        "prompt": "One image",
                        "target": "ok",
                        "image": "a.png",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    train_rows, eval_rows, _h = load_rows(tmp_path, vision=True)
    assert len(train_rows[0]["image_paths"]) == 2
    assert len(extract_row_image_paths(train_rows[0])) == 2
    assert len(eval_rows[0]["image_paths"]) == 1

    # 2. collate_vlm_microbatch with microbatch=2, 2 images in row 0 & 1 image in row 1
    ex0 = {
        "input_ids": torch.tensor([[1, 248056, 248056, 2, 248056, 3]], dtype=torch.long),
        "attention_mask": torch.ones((1, 6), dtype=torch.long),
        "labels": torch.tensor([[-100, -100, -100, -100, -100, 3]], dtype=torch.long),
        "pixel_values": torch.ones((6, 4), dtype=torch.float32),
        "image_grid_thw": torch.tensor([[1, 1, 2], [1, 1, 1]], dtype=torch.long),
        "position_ids": torch.zeros((3, 1, 6), dtype=torch.long),  # stale -> must be dropped!
    }
    ex1 = {
        "input_ids": torch.tensor([[7, 248056, 8, 9]], dtype=torch.long),
        "attention_mask": torch.ones((1, 4), dtype=torch.long),
        "labels": torch.tensor([[-100, -100, 8, 9]], dtype=torch.long),
        "pixel_values": torch.full((2, 4), 2.0, dtype=torch.float32),
        "image_grid_thw": torch.tensor([[1, 1, 1]], dtype=torch.long),
    }
    batched = collate_vlm_microbatch(
        [ex0, ex1], pad_token_id=0, image_token_id=248056, video_token_id=248057
    )
    assert "position_ids" not in batched
    assert tuple(batched["input_ids"].shape) == (2, 6)
    assert batched["input_ids"][1].tolist() == [7, 248056, 8, 9, 0, 0]
    assert batched["attention_mask"][1].tolist() == [1, 1, 1, 1, 0, 0]
    assert batched["labels"][1].tolist() == [-100, -100, 8, 9, -100, -100]
    assert tuple(batched["pixel_values"].shape) == (8, 4)
    assert tuple(batched["image_grid_thw"].shape) == (3, 3)
    assert batched["mm_token_type_ids"][0].tolist() == [0, 1, 1, 0, 1, 0]
    assert batched["mm_token_type_ids"][1].tolist() == [0, 1, 0, 0, 0, 0]

    # build_mm_token_type_ids marks both image (1) and video (2) tokens
    mm = build_mm_token_type_ids(
        torch.tensor([[10, 248056, 248057, 11]], dtype=torch.long),
        image_token_id=248056,
        video_token_id=248057,
    )
    assert mm.tolist() == [[0, 1, 2, 0]]


# ---------------------------------------------------------------------------
# P1.3 — 131072 max-length cap & Cluster-Agnostic Qwen4 Slurm Templates
# ---------------------------------------------------------------------------


def test_max_length_131072_cap_across_all_five_trainers(tmp_path: Path):
    rev_sha = "b" * 40
    for parser_fn in (
        sft_train.arguments,
        rl_train.arguments,
        vllm_train.arguments,
        fsdp_sft.arguments,
        fsdp_grpo.arguments,
    ):
        base_argv = ["--model", "dummy-qwen4", "--output-dir", str(tmp_path / "out")]
        if parser_fn in (sft_train.arguments, rl_train.arguments):
            base_argv.extend(["--revision", rev_sha, "--run-name", "qwen4-len-test"])
        if parser_fn in (rl_train.arguments, vllm_train.arguments, fsdp_grpo.arguments):
            base_argv.extend(["--data-dir", str(tmp_path)])
        ns = parser_fn([*base_argv, "--max-length", "131072"])
        assert ns.max_length == 131072
        with pytest.raises(SystemExit):
            parser_fn([*base_argv, "--max-length", "131073"])


def test_qwen4_slurm_templates_exist_and_zero_leakage():
    from tests.e2e.conftest import build_forbidden_pattern_groups

    repo_root = Path(__file__).resolve().parents[1]
    ex_dir = repo_root / "examples" / "qwen4_moe"
    expected_files = (
        "README.md",
        "sft_8gpu_b200.sbatch",
        "grpo_split_8gpu_b200.sbatch",
        "preemptible_sft_resume.sbatch",
    )
    forbidden_groups = build_forbidden_pattern_groups()

    for fname in expected_files:
        fpath = ex_dir / fname
        assert fpath.is_file(), f"Missing Qwen4 template file: {fpath}"
        text = fpath.read_text(encoding="utf-8")
        for group_name, patterns in forbidden_groups.items():
            for label, regex in patterns:
                assert not regex.search(text), (
                    f"Forbidden {group_name} pattern ({label!r}) found in {fname}"
                )

    sft_text = (ex_dir / "sft_8gpu_b200.sbatch").read_text(encoding="utf-8")
    assert "--model-family qwen4_moe" in sft_text
    assert "--trust-remote-code" in sft_text
    assert "--ple-cpu-offload" in sft_text

    grpo_text = (ex_dir / "grpo_split_8gpu_b200.sbatch").read_text(encoding="utf-8")
    assert "--model-family qwen4_moe" in grpo_text
    assert "--engram-config" in grpo_text
    assert "--enable-return-routed-experts" in grpo_text
    assert "--reasoning-parser" not in grpo_text.replace("NEVER pass --reasoning-parser", "")

    preempt_text = (ex_dir / "preemptible_sft_resume.sbatch").read_text(encoding="utf-8")
    assert "#SBATCH --signal=B:TERM@180" in preempt_text
    assert "--resume" in preempt_text
    assert "checkpoint-latest.json" in preempt_text


def test_install_qwen4_fsdp_compat_patches_clones_moe_view_without_breaking_gc():
    torch = pytest.importorskip("torch")
    import functools

    from nlop.node_lora.fsdp_loader import install_qwen4_fsdp_compat_patches

    gc_calls: list[str] = []

    class FakeGradientCheckpointingLayer(torch.nn.Module):
        gradient_checkpointing = True

        def __init_subclass__(cls, **kwargs):
            super().__init_subclass__(**kwargs)
            orig_fwd = cls.forward

            @functools.wraps(orig_fwd)
            def forward_with_checkpointing(self, *args, **kwargs):
                is_outermost = type(self).forward is forward_with_checkpointing
                if self.gradient_checkpointing and self.training and is_outermost:
                    gc_calls.append(type(self).__name__)
                return orig_fwd(self, *args, **kwargs)

            cls.forward = forward_with_checkpointing

    class Qwen4MoeTextSparseMoeBlock(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return (x + 1.0).reshape(x.shape[0], -1)

    class Qwen4MoeTextDecoderLayer(FakeGradientCheckpointingLayer):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = Qwen4MoeTextSparseMoeBlock()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.mlp(x)

    layer = Qwen4MoeTextDecoderLayer()
    stats = install_qwen4_fsdp_compat_patches(layer)
    assert stats == {"qwen4_view_clone_patched": 1}
    assert "forward" not in layer.__dict__

    # Simulate FSDP2 dynamic subclassing (creates FSDPQwen4MoeTextDecoderLayer)
    FSDPLayer = type("FSDPQwen4MoeTextDecoderLayer", (Qwen4MoeTextDecoderLayer,), {})
    layer.__class__ = FSDPLayer

    x = torch.randn(2, 4, requires_grad=True)
    moe_out = layer.mlp(x)
    assert moe_out._base is None, "Qwen4MoeTextSparseMoeBlock view output must be cloned"

    layer.train()
    _ = layer(x)
    assert gc_calls == ["FSDPQwen4MoeTextDecoderLayer"]


def test_qwen4_multiturn_image_label_alignment_and_messages_normalization(tmp_path: Path):
    from PIL import Image

    from nlop.data import load_rows
    from nlop.model_families import (
        QWEN4_IMAGE_PAD_TOKEN_ID,
        _align_qwen4_expanded_image_labels,
    )
    from nlop.node_lora.fsdp_sft import _prepare_qwen4_sft_messages

    # 1. Exact alignment across BOTH turn-1 image AND turn-2 mid-conversation crop image!
    pad = QWEN4_IMAGE_PAD_TOKEN_ID
    unexp_ids = [10, pad, 11, 20, 21, 30, pad, 31, 40, 41]
    # Only assistant turns (20, 21) and (40, 41) are trainable!
    unexp_labels = [-100, -100, -100, 20, 21, -100, -100, -100, 40, 41]
    # Processor expands first image to 3 pads and second crop image to 4 pads:
    exp_ids = [10, pad, pad, pad, 11, 20, 21, 30, pad, pad, pad, pad, 31, 40, 41]
    aligned = _align_qwen4_expanded_image_labels(unexp_ids, unexp_labels, exp_ids)
    assert aligned == [
        -100,
        -100,
        -100,
        -100,
        -100,
        20,
        21,
        -100,
        -100,
        -100,
        -100,
        -100,
        -100,
        40,
        41,
    ]
    # Mismatched tokens fail closed (returns None)
    assert _align_qwen4_expanded_image_labels(unexp_ids, unexp_labels, [10, 999]) is None

    # 2. _prepare_qwen4_sft_messages converts per-message images cleanly
    row_multi = {
        "id": "vis_crop_01",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "inspect plot", "images": ["images/p1.png"]},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "zoom in on panel b",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "crop", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "name": "crop", "content": "ok"},
            {"role": "user", "content": "here is crop", "images": ["images/p2.png"]},
            {"role": "assistant", "content": "42", "reasoning_content": "reads 42"},
        ],
    }
    norm = _prepare_qwen4_sft_messages(
        row_multi, vision=True, row_image_paths=[tmp_path / "p1.png", tmp_path / "p2.png"]
    )
    assert norm is not None
    assert norm[1]["content"] == [{"type": "image"}, {"type": "text", "text": "inspect plot"}]
    assert norm[4]["content"] == [{"type": "image"}, {"type": "text", "text": "here is crop"}]
    assert "images" not in norm[1] and "images" not in norm[4]
    with pytest.raises(ValueError, match="image placeholders"):
        _prepare_qwen4_sft_messages(row_multi, vision=True, row_image_paths=[tmp_path / "p1.png"])

    # 3. load_rows allows image == images[0] while rejecting conflicting image != images[0]
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    Image.new("RGB", (16, 16), (255, 255, 255)).save(img_dir / "a.png")
    Image.new("RGB", (16, 16), (0, 0, 0)).save(img_dir / "b.png")
    (tmp_path / "train.jsonl").write_text(
        json.dumps(
            {
                "id": "r1",
                "split": "train",
                "prompt": "p1",
                "target": "t1",
                "image": "images/a.png",
                "images": ["images/a.png", "images/b.png"],
            }
        )
        + "\n"
        + json.dumps({"id": "r2", "split": "eval", "prompt": "p2", "target": "t2"})
        + "\n",
        encoding="utf-8",
    )
    train, ev, _ = load_rows(tmp_path, vision=True, optional_images=True)
    assert len(train) == 1 and len(train[0]["image_paths"]) == 2
    assert len(ev) == 1

    bad_dir = tmp_path / "bad"
    (bad_dir / "images").mkdir(parents=True)
    Image.new("RGB", (16, 16), (255, 255, 255)).save(bad_dir / "images" / "a.png")
    Image.new("RGB", (16, 16), (0, 0, 0)).save(bad_dir / "images" / "b.png")
    (bad_dir / "train.jsonl").write_text(
        json.dumps(
            {
                "id": "r_bad",
                "split": "train",
                "prompt": "p1",
                "target": "t1",
                "image": "images/b.png",
                "images": ["images/a.png", "images/b.png"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="cannot specify both"):
        load_rows(bad_dir, vision=True, optional_images=True, require_eval=False)
