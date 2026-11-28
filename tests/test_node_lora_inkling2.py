"""Comprehensive CPU + 2-rank FSDP2 tests for Inkling2 packed experts and FSDP2 stack."""

from __future__ import annotations

import ast
import base64
import inspect
import json
import math
import os
import struct
import subprocess
import sys
import textwrap
import types
from pathlib import Path
from typing import Any

import pytest

from nlop.inkling import _encode_safetensors_bytes, _parse_safetensors_bytes
from nlop.model_families import (
    INKLING2_ADAPTER,
    INKLING2_LOOP_ADAPTER,
    INKLING2_SMALL_LAYOUT,
    get_model_family,
    verify_vllm_adapter_export,
)
from nlop.node_lora import (
    fsdp_grpo,
    fsdp_loader,
    fsdp_sft,
    inkling2_patches,
    vllm_rust_client,
)
from nlop.rewards import RewardBatchResult, RewardCandidate, RewardCandidateResult
from nlop.rl_lora.vllm_backend import (
    VLLMRolloutError,
    encode_npy_bytes_u8,
    encode_npy_bytes_u16,
)
from nlop.workflows import WORKFLOWS

# ---------------------------------------------------------------------------
# Pure-Python helpers for synthetic Inkling2 adapters and models
# ---------------------------------------------------------------------------


def _make_f32_safetensors(tensors: dict[str, tuple[list[int], list[float]]]) -> bytes:
    header_tensors: dict[str, Any] = {}
    payload_parts: list[bytes] = []
    offset = 0
    for key in sorted(tensors):
        shape, values = tensors[key]
        raw = struct.pack(f"<{len(values)}f", *values)
        header_tensors[key] = {
            "dtype": "F32",
            "shape": shape,
            "data_offsets": [offset, offset + len(raw)],
        }
        payload_parts.append(raw)
        offset += len(raw)
    return _encode_safetensors_bytes(header_tensors, {"format": "pt"}, b"".join(payload_parts))


def _make_synthetic_inkling2_hf_adapter(
    dest: Path,
    *,
    preset: str = "attn5",
    prefix: str = "base_model.model.model.language_model.layers",
    include_vision_key: bool = False,
    include_expert_key: bool = False,
    extra_keys: dict[str, tuple[list[int], list[float]]] | None = None,
) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    suffixes = (
        inkling2_patches.INKLING2_HF_ATTN7_SUFFIXES
        if preset == "attn7"
        else inkling2_patches.INKLING2_HF_ATTN5_SUFFIXES
    )
    tensors: dict[str, tuple[list[int], list[float]]] = {}
    target_modules: list[str] = []
    for layer_idx in (0, 47):
        for s_idx, suffix in enumerate(suffixes):
            mod_path = f"model.language_model.layers.{layer_idx}{suffix}"
            target_modules.append(mod_path)
            base_val = 0.25 * (s_idx + 1)
            tensors[f"{prefix}.{layer_idx}{suffix}.lora_A.weight"] = (
                [2, 2],
                [base_val, -base_val, 0.5, 1.5],
            )
            tensors[f"{prefix}.{layer_idx}{suffix}.lora_B.weight"] = (
                [2, 2],
                [0.125, -0.125, 0.0, 0.75],
            )
    if include_vision_key:
        tensors["base_model.model.model.vision_tower.layers.0.self_attn.q_proj.lora_A.weight"] = (
            [2, 2],
            [1.0, 2.0, 3.0, 4.0],
        )
    if include_expert_key:
        tensors[
            "base_model.model.model.language_model.layers.0.mlp.experts.w13_weight.lora_A.weight"
        ] = ([2, 2], [1.0, 2.0, 3.0, 4.0])
    if extra_keys:
        tensors.update(extra_keys)

    (dest / "adapter_model.safetensors").write_bytes(_make_f32_safetensors(tensors))
    cfg = {
        "peft_type": "LORA",
        "r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.0,
        "inference_mode": False,
        "target_modules": sorted(set(target_modules)),
    }
    (dest / "adapter_config.json").write_text(
        json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return dest


class _FakeLinear:
    pass


class _FakeNonLinear:
    pass


class _FakeInkling2Model:
    """Mimics Inkling-2-Small 48L + 27L vision_tower + quantized MoE experts."""

    def __init__(self) -> None:
        self._modules: list[tuple[str, Any]] = []
        for idx in range(48):
            prefix = f"model.language_model.layers.{idx}"
            for suffix in (
                ".self_attn.q_proj.linear",
                ".self_attn.k_proj.linear",
                ".self_attn.v_proj.linear",
                ".self_attn.o_proj.linear",
                ".self_attn.o_proj.gate_proj",
                ".self_attn.relative_position_bias.linear",
                ".self_attn.sink_proj",
            ):
                self._modules.append((prefix + suffix, _FakeLinear()))
            self._modules.append((prefix + ".self_attn.k_proj.sconv.conv1d", _FakeNonLinear()))
            self._modules.append((prefix + ".mlp.gate", _FakeNonLinear()))
            self._modules.append((prefix + ".mlp.experts", _FakeNonLinear()))
        for v_idx in range(27):
            vpref = f"model.vision_tower.layers.{v_idx}"
            for suffix in (
                ".self_attn.q_proj.linear",
                ".self_attn.k_proj.linear",
                ".self_attn.v_proj.linear",
                ".self_attn.o_proj.linear",
                ".self_attn.o_proj.gate_proj",
                ".self_attn.sink_proj",
            ):
                self._modules.append((vpref + suffix, _FakeLinear()))
        self._modules.append(("model.vision_tower.merger.linear_1", _FakeLinear()))
        self._modules.append(("lm_head", _FakeLinear()))

    def named_modules(self):
        yield from self._modules


# ---------------------------------------------------------------------------
# 1. Pure-stdlib lazy import & PEP-562 attribute access
# ---------------------------------------------------------------------------


def test_inkling2_patches_pure_stdlib_lazy_import_and_pep562():
    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    script = """
import operator as std_op
import sys
import nlop.node_lora as nl
import nlop.node_lora.inkling2_patches as ip

assert std_op.add(2, 3) == 5

forbidden = {"torch", "transformers", "peft", "vllm", "numpy", "PIL", "safetensors", "wandb"}
loaded = sorted(m for m in forbidden if m in sys.modules)
assert not loaded, f"Forbidden heavy modules imported at import time: {loaded}"

try:
    _ = ip.nonexistent_attr_for_test
    raise AssertionError("Expected AttributeError")
except AttributeError:
    pass

try:
    _ = nl.nonexistent_attr_for_test
    raise AssertionError("Expected AttributeError")
except AttributeError:
    pass

print("INKLING2_STDLIB_OK")
"""
    res = subprocess.run(
        [sys.executable, "-c", script],
        env={"PYTHONPATH": repo_src},
        capture_output=True,
        text=True,
        check=True,
    )
    assert "INKLING2_STDLIB_OK" in res.stdout


# ---------------------------------------------------------------------------
# 2. Language-only LoRA target selection (attn5 default / attn7 / qv)
# ---------------------------------------------------------------------------


def test_select_inkling2_lora_targets_attn5_attn7_qv_and_zero_vision():
    model = _FakeInkling2Model()

    def pred(m: Any) -> bool:
        return isinstance(m, _FakeLinear)

    attn5 = inkling2_patches.select_inkling2_lora_targets(
        model, lora_targets="auto", linear_predicate=pred
    )
    assert len(attn5) == 48 * 5 == 240
    assert attn5 == inkling2_patches.select_inkling2_lora_targets(
        model, lora_targets="inkling-attn", linear_predicate=pred
    )
    assert attn5 == inkling2_patches.select_inkling2_lora_targets(
        model, lora_targets="attn5", linear_predicate=pred
    )
    assert not any("vision" in n or "visual" in n or "experts" in n for n in attn5)
    assert not any("relative_position_bias" in n or "sink_proj" in n for n in attn5)

    attn7 = inkling2_patches.select_inkling2_lora_targets(
        model, lora_targets="inkling-attn7", linear_predicate=pred
    )
    assert len(attn7) == 48 * 7 == 336
    assert attn7 == inkling2_patches.select_inkling2_lora_targets(
        model, lora_targets="attn7", linear_predicate=pred
    )
    assert sum(n.endswith(".self_attn.relative_position_bias.linear") for n in attn7) == 48
    assert sum(n.endswith(".self_attn.sink_proj") for n in attn7) == 48
    assert not any("vision" in n or "visual" in n or "experts" in n for n in attn7)

    qv = inkling2_patches.select_inkling2_lora_targets(
        model, lora_targets="inkling-qv", linear_predicate=pred
    )
    assert len(qv) == 48 * 2 == 96

    with pytest.raises(ValueError, match="Unsupported Inkling2 lora_targets"):
        inkling2_patches.select_inkling2_lora_targets(
            model, lora_targets="bogus", linear_predicate=pred
        )

    empty_model = types.SimpleNamespace(named_modules=lambda: iter([]))
    with pytest.raises(ValueError, match="matched zero"):
        inkling2_patches.select_inkling2_lora_targets(empty_model, linear_predicate=pred)


# ---------------------------------------------------------------------------
# 3. Dedicated BF16 Inkling2 vLLM adapter exporter & fail-closed verifier
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset", ["attn5", "attn7"])
@pytest.mark.parametrize(
    "prefix",
    [
        "base_model.model.model.language_model.layers",
        "base_model.model.model.layers",
        "base_model.model.model.llm.layers",
        "model.language_model.layers",
    ],
)
def test_export_and_verify_inkling2_vllm_adapter_attn5_and_attn7(tmp_path, preset, prefix):
    hf_dir = _make_synthetic_inkling2_hf_adapter(tmp_path / "hf", preset=preset, prefix=prefix)
    vllm_dir = tmp_path / "vllm"

    info = inkling2_patches.export_inkling2_vllm_adapter(
        hf_dir, vllm_dir, overwrite=False, use_torch=False
    )
    expected_targets = list(
        inkling2_patches.INKLING2_VLLM_ATTN7_TARGET_MODULES
        if preset == "attn7"
        else inkling2_patches.INKLING2_VLLM_ATTN5_TARGET_MODULES
    )
    assert info["format"] == inkling2_patches.INKLING2_VLLM_EXPORT_FORMAT
    assert info["model_family"] == "inkling2"
    assert info["dtype"] == "BF16"
    assert info["target_modules"] == expected_targets
    assert info["tensor_count"] == 2 * len(expected_targets) * 2

    tensors, _meta, _payload = _parse_safetensors_bytes(
        (vllm_dir / "adapter_model.safetensors").read_bytes()
    )
    assert all(d["dtype"] == "BF16" for d in tensors.values())
    assert all(k.startswith("base_model.model.model.llm.layers.") for k in tensors)
    assert not any("vision" in k or "visual" in k for k in tensors)

    cfg = json.loads((vllm_dir / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfg["inference_mode"] is True
    assert cfg["target_modules"] == expected_targets

    verified = inkling2_patches.verify_inkling2_vllm_adapter(
        vllm_dir, expected_hf_dir=hf_dir, use_torch=False
    )
    assert verified["verified"] is True
    assert verified["target_modules"] == expected_targets
    assert verified["tensor_count"] == info["tensor_count"]

    # Overwrite guard + atomic overwrite
    with pytest.raises(FileExistsError):
        inkling2_patches.export_inkling2_vllm_adapter(
            hf_dir, vllm_dir, overwrite=False, use_torch=False
        )
    info2 = inkling2_patches.export_inkling2_vllm_adapter(
        hf_dir, vllm_dir, overwrite=True, use_torch=False
    )
    assert info2["payload_sha256"] == info["payload_sha256"]


def test_export_and_verify_inkling2_vllm_adapter_fail_closed(tmp_path):
    # 1. Reject vision key on export
    hf_vis = _make_synthetic_inkling2_hf_adapter(tmp_path / "hf_vis", include_vision_key=True)
    with pytest.raises(ValueError, match="[Vv]ision"):
        inkling2_patches.export_inkling2_vllm_adapter(hf_vis, tmp_path / "v_vis", use_torch=False)

    # 2. Reject quantized expert key on export
    hf_exp = _make_synthetic_inkling2_hf_adapter(tmp_path / "hf_exp", include_expert_key=True)
    with pytest.raises(ValueError, match="expert"):
        inkling2_patches.export_inkling2_vllm_adapter(hf_exp, tmp_path / "v_exp", use_torch=False)

    # 3. Reject unknown projection on export
    hf_unk = _make_synthetic_inkling2_hf_adapter(
        tmp_path / "hf_unk",
        extra_keys={
            "base_model.model.model.language_model.layers.0.self_attn.bogus_proj.lora_A.weight": (
                [2, 2],
                [1.0, 2.0, 3.0, 4.0],
            )
        },
    )
    with pytest.raises(ValueError, match="Unsupported Inkling2 HF LoRA projection"):
        inkling2_patches.export_inkling2_vllm_adapter(hf_unk, tmp_path / "v_unk", use_torch=False)

    # 4. Tamper detection on verify
    hf_ok = _make_synthetic_inkling2_hf_adapter(tmp_path / "hf_ok", preset="attn7")
    vllm_ok = tmp_path / "v_ok"
    inkling2_patches.export_inkling2_vllm_adapter(hf_ok, vllm_ok, use_torch=False)

    # Flip 1 byte in safetensors payload
    st_path = vllm_ok / "adapter_model.safetensors"
    orig_bytes = st_path.read_bytes()
    tampered = bytearray(orig_bytes)
    tampered[-1] ^= 0xFF
    st_path.write_bytes(bytes(tampered))
    with pytest.raises(ValueError, match="SHA-256"):
        inkling2_patches.verify_inkling2_vllm_adapter(vllm_ok, use_torch=False)
    st_path.write_bytes(orig_bytes)

    # Corrupt inference_mode=False AND update manifest hash to prove config check is independent
    cfg_path = vllm_ok / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["inference_mode"] = False
    new_cfg_bytes = (json.dumps(cfg, indent=2, sort_keys=True) + "\n").encode("utf-8")
    cfg_path.write_bytes(new_cfg_bytes)
    manifest_path = vllm_ok / "remap_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["output_files"]["adapter_config.json"]["bytes"] = len(new_cfg_bytes)
    manifest["output_files"]["adapter_config.json"]["sha256"] = inkling2_patches._sha256_bytes(
        new_cfg_bytes
    )
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    with pytest.raises(ValueError, match="inference_mode=True"):
        inkling2_patches.verify_inkling2_vllm_adapter(vllm_ok, use_torch=False)

    # Missing manifest fails closed
    manifest_path.unlink()
    with pytest.raises(ValueError, match="remap_manifest.json"):
        inkling2_patches.verify_inkling2_vllm_adapter(vllm_ok, use_torch=False)


# ---------------------------------------------------------------------------
# 4. Checkpoint key mapping (HF conversion rules)
# ---------------------------------------------------------------------------


def test_map_inkling2_checkpoint_key_to_hf_all_conversion_rules():
    mk = inkling2_patches.map_inkling2_checkpoint_key_to_hf
    # Unembedding, embedding, and MTP ignore
    assert mk("model.llm.unembed.weight") == "lm_head.weight"
    assert mk("model.llm.embed.weight") == "model.language_model.embed_tokens.weight"
    assert (
        mk("model.llm.embed_norm.weight") == "model.language_model.embed_tokens.embed_norm.weight"
    )
    assert mk("mtp.layers.0.weight") is None
    assert mk("model.mtp.head.weight") is None

    # AttnRes (+1 offset on attn_queries.{0..46} -> layers.{1..47})
    assert (
        mk("model.llm.attn_res.attn_queries.0")
        == "model.language_model.layers.1.attention_input.query"
    )
    assert (
        mk("model.llm.attn_res.attn_queries.46")
        == "model.language_model.layers.47.attention_input.query"
    )
    assert mk("model.llm.attn_res.mlp_queries.0") == "model.language_model.layers.0.mlp_input.query"
    assert (
        mk("model.llm.attn_res.mlp_queries.47") == "model.language_model.layers.47.mlp_input.query"
    )
    assert mk("model.llm.attn_res.output_query") == "model.language_model.final_input.query"

    # Quantized packed NVFP4 + MXFP8 experts preserved verbatim (no interleave/dequant rename)
    for key in (
        "model.llm.layers.0.mlp.experts.w13_weight",
        "model.llm.layers.0.mlp.experts.w13_weight_scale",
        "model.llm.layers.0.mlp.experts.w13_weight_amax",
        "model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator",
        "model.llm.layers.0.mlp.experts.w2_weight",
        "model.llm.layers.40.mlp.experts.w13_weight",
        "model.llm.layers.40.mlp.experts.w13_weight_scale",
        "model.llm.layers.47.mlp.experts.w2_weight_scale",
    ):
        assert mk(key) == "model.language_model." + key.removeprefix("model.llm.")

    # Router, attention projections, sconv, norms
    assert (
        mk("model.llm.layers.3.mlp.gate.bias")
        == "model.language_model.layers.3.mlp.gate.e_score_correction_bias"
    )
    assert (
        mk("model.llm.layers.3.attn.wq_du.weight")
        == "model.language_model.layers.3.self_attn.q_proj.linear.weight"
    )
    assert (
        mk("model.llm.layers.3.attn.wk_dv.weight")
        == "model.language_model.layers.3.self_attn.k_proj.linear.weight"
    )
    assert (
        mk("model.llm.layers.3.attn.wv_dv.weight")
        == "model.language_model.layers.3.self_attn.v_proj.linear.weight"
    )
    assert (
        mk("model.llm.layers.3.attn.wo_ud.weight")
        == "model.language_model.layers.3.self_attn.o_proj.linear.weight"
    )
    assert (
        mk("model.llm.layers.3.attn.gate_attn.weight")
        == "model.language_model.layers.3.self_attn.o_proj.gate_proj.weight"
    )
    assert (
        mk("model.llm.layers.3.attn.wr_du.weight")
        == "model.language_model.layers.3.self_attn.relative_position_bias.linear.weight"
    )
    assert (
        mk("model.llm.layers.3.attn.rel_logits_proj.proj")
        == "model.language_model.layers.3.self_attn.relative_position_bias.proj"
    )
    assert (
        mk("model.llm.layers.3.attn.attn_sink_proj.weight")
        == "model.language_model.layers.3.self_attn.sink_proj.weight"
    )
    assert (
        mk("model.llm.layers.0.attn.k_sconv.weight")
        == "model.language_model.layers.0.self_attn.k_proj.sconv.conv1d.weight"
    )
    assert (
        mk("model.llm.layers.5.attn.v_sconv.static_w")
        == "model.language_model.layers.5.self_attn.v_proj.sconv.static_weight"
    )
    assert (
        mk("model.llm.layers.5.attn.v_sconv.weight_proj")
        == "model.language_model.layers.5.self_attn.v_proj.sconv.weight_proj.weight"
    )
    assert (
        mk("model.llm.layers.0.attn_sconv.weight")
        == "model.language_model.layers.0.post_attention_convolution.conv1d.weight"
    )
    assert (
        mk("model.llm.layers.0.mlp_sconv.weight")
        == "model.language_model.layers.0.post_mlp_convolution.conv1d.weight"
    )
    assert (
        mk("model.llm.layers.0.attn_norm.weight")
        == "model.language_model.layers.0.input_layernorm.weight"
    )
    assert (
        mk("model.llm.layers.0.mlp_norm.weight")
        == "model.language_model.layers.0.post_attention_layernorm.weight"
    )
    assert (
        mk("model.llm.layers.5.q_input_norm.weight")
        == "model.language_model.layers.5.q_input_layernorm.weight"
    )

    # Vision tower
    assert (
        mk("model.visual.backbone.embeddings.position_embedding")
        == "model.vision_tower.embeddings.position_embedding.weight"
    )
    assert mk("model.visual.backbone.ln_pre.weight") == "model.vision_tower.pre_layernorm.weight"
    assert (
        mk("model.visual.backbone.layers.2.ln_1.weight")
        == "model.vision_tower.layers.2.layernorm_before.weight"
    )
    assert (
        mk("model.visual.backbone.layers.2.ln_2.bias")
        == "model.vision_tower.layers.2.layernorm_after.bias"
    )
    assert (
        mk("model.visual.backbone.layers.2.mlp.c_fc.weight")
        == "model.vision_tower.layers.2.mlp.fc1.weight"
    )
    assert (
        mk("model.visual.backbone.layers.2.mlp.c_proj.weight")
        == "model.vision_tower.layers.2.mlp.fc2.weight"
    )
    assert mk("model.visual.backbone.layers.2.ls_1.gamma") == "model.vision_tower.layers.2.lambda_1"
    assert mk("model.visual.backbone.layers.2.ls_2.gamma") == "model.vision_tower.layers.2.lambda_2"
    assert mk("model.visual.proj_in.weight") == "model.vision_tower.merger.linear_1.weight"
    assert mk("model.visual.proj_out.bias") == "model.vision_tower.merger.linear_2.bias"

    # Text-only CausalLM prefix
    assert (
        mk("model.llm.embed.weight", has_language_model_prefix=False) == "model.embed_tokens.weight"
    )
    assert (
        mk("model.llm.attn_res.output_query", has_language_model_prefix=False)
        == "model.final_input.query"
    )


# ---------------------------------------------------------------------------
# 5. vllm_rust_client family dispatch for BOTH glm5_next AND inkling2
# ---------------------------------------------------------------------------


def test_vllm_rust_client_build_serve_command_inkling2_and_glm5(tmp_path):
    inkling_weights = str(tmp_path / "models" / "Inkling-2-Small")
    runs_dir = str(tmp_path / "runs")
    vllm_tmp = tmp_path / "vllm_tmp"

    cmd_i, env_i = vllm_rust_client.build_vllm_serve_command(
        weights_path=inkling_weights,
        allowed_lora_path_prefixes=runs_dir,
        model_family="inkling2",
    )
    assert cmd_i[cmd_i.index("--served-model-name") + 1] == "Inkling-2-Small"
    assert cmd_i[cmd_i.index("--tensor-parallel-size") + 1] == "4"
    assert cmd_i[cmd_i.index("--kv-cache-dtype") + 1] == "auto"
    assert cmd_i[cmd_i.index("--gpu-memory-utilization") + 1] == "0.9"
    assert "--tokenizer-mode" not in cmd_i
    assert "--reasoning-parser" not in cmd_i
    assert "--enable-return-routed-experts" in cmd_i
    lt_idx = cmd_i.index("--lora-target-modules")
    assert cmd_i[lt_idx + 1 : lt_idx + 6] == list(
        inkling2_patches.INKLING2_VLLM_ATTN5_TARGET_MODULES
    )
    assert env_i["VLLM_USE_RUST_FRONTEND"] == "1"
    assert env_i["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] == "1"
    assert env_i["VLLM_RUNTIME_LORA_ALLOWED_PATH_PREFIXES"] == runs_dir
    assert "TMPDIR" not in env_i

    # Explicit tmpdir populates TMPDIR cleanly
    _cmd_tmp, env_tmp = vllm_rust_client.build_vllm_serve_command(
        weights_path="org/model-name",
        allowed_lora_path_prefixes=runs_dir,
        model_family="inkling2",
        tmpdir=vllm_tmp,
    )
    assert env_tmp["TMPDIR"] == str(vllm_tmp)

    # Fail-closed rejection of fp8 KV cache on Inkling2 B200 SM100
    with pytest.raises(ValueError, match="kv_cache_dtype"):
        vllm_rust_client.build_vllm_serve_command(
            weights_path=inkling_weights,
            allowed_lora_path_prefixes=runs_dir,
            model_family="inkling2",
            kv_cache_dtype="fp8",
        )

    # attn7 target modules supported cleanly
    cmd_i7, _ = vllm_rust_client.build_vllm_serve_command(
        weights_path="org/model-name",
        allowed_lora_path_prefixes=runs_dir,
        model_family="inkling2",
        lora_target_modules=inkling2_patches.INKLING2_VLLM_ATTN7_TARGET_MODULES,
    )
    lt7 = cmd_i7.index("--lora-target-modules")
    assert cmd_i7[lt7 + 1 : lt7 + 8] == list(inkling2_patches.INKLING2_VLLM_ATTN7_TARGET_MODULES)

    # Backwards compatibility for glm5_next
    cmd_g, env_g = vllm_rust_client.build_vllm_serve_command(
        weights_path="org/model-name",
        allowed_lora_path_prefixes=runs_dir,
    )
    assert cmd_g[cmd_g.index("--served-model-name") + 1] == "GLM-5.3-Flash"
    assert cmd_g[cmd_g.index("--tensor-parallel-size") + 1] == "2"
    assert cmd_g[cmd_g.index("--tokenizer-mode") + 1] == "glm5_next"
    assert cmd_g[cmd_g.index("--kv-cache-dtype") + 1] == "fp8"
    assert "TMPDIR" not in env_g


def test_vllm_rust_client_inkling2_generate_task_routed_u16_and_probe(tmp_path):
    cfg = vllm_rust_client.VLLMRustClientConfig(model_family="inkling2")
    assert cfg.base_model == "Inkling-2-Small"
    assert cfg.layout == INKLING2_SMALL_LAYOUT
    assert cfg.layout is not None
    assert cfg.layout.num_hidden_layers == 48
    assert cfg.layout.num_experts == 384

    captured_payloads: list[dict[str, Any]] = []
    # 2 prompt + 3 completion - 1 = 4 routed positions, 48 MoE layers, top-8, expert IDs up to 383 (>255 -> u16!)
    t_total = 4
    n_visits = 48
    topk = 8
    nested_u16 = [
        [[(t * 17 + v * 7 + k) % 384 for k in range(topk)] for v in range(n_visits)]
        for t in range(t_total)
    ]
    routed_b64_u16 = base64.b64encode(encode_npy_bytes_u16(nested_u16)).decode("ascii")

    def fake_transport(method, url, headers, body, timeout):
        payload = json.loads(body.decode("utf-8"))
        captured_payloads.append(payload)
        model_name = payload["model"]
        lp_shift = -0.1 if model_name == "policy-v0" else -0.5
        if payload.get("max_tokens") == 16 and payload["n"] == 1:
            # Hot-reload probe response
            resp = {
                "prompt_token_ids": [10, 11],
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "stop_reason": 200006,
                        "token_ids": [100, 101, 200006],
                        "message": {
                            "role": "assistant",
                            "content": "<|message_model|><|content_thinking|>ok<|content_text|>x=1<|content_model_end_sampling|>",
                        },
                        "logprobs": {
                            "content": [
                                {"token": "a", "logprob": lp_shift},
                                {"token": "b", "logprob": lp_shift - 0.1},
                                {"token": "e", "logprob": lp_shift - 0.2},
                            ]
                        },
                    }
                ],
            }
            return 200, json.dumps(resp).encode("utf-8")

        resp = {
            "prompt_token_ids": [10, 11],
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "stop_reason": 200006,
                    "token_ids": [201, 202, 200006],
                    "routed_experts": routed_b64_u16,
                    "message": {
                        "role": "assistant",
                        "content": (
                            "<|message_model|><|content_thinking|>plan"
                            "<|content_text|>```python\nprint(1)\n```<|content_model_end_sampling|>"
                        ),
                    },
                    "logprobs": {
                        "content": [
                            {"token": "a", "logprob": -0.2},
                            {"token": "b", "logprob": -0.3},
                            {"token": "e", "logprob": -0.05},
                        ]
                    },
                },
                {
                    "index": 1,
                    "finish_reason": "length",
                    "stop_reason": None,
                    "token_ids": [301, 302, 303],
                    "routed_experts": routed_b64_u16,
                    "message": {
                        "role": "assistant",
                        "content": "<|message_model|><|content_thinking|>still thinking forever",
                    },
                    "logprobs": {
                        "content": [
                            {"token": "x", "logprob": -0.4},
                            {"token": "y", "logprob": -0.5},
                            {"token": "z", "logprob": -0.6},
                        ]
                    },
                },
            ],
        }
        return 200, json.dumps(resp).encode("utf-8")

    client = vllm_rust_client.VLLMRustClient(cfg, transport=fake_transport)
    out = client.generate_task(
        {"task_id": "t1", "prompt_text": "Solve 1 + 1", "expected_prompt_token_ids": [10, 11]},
        adapter_name="policy-v0",
        group_size=2,
        max_tokens=3,
        reasoning_effort="0.2",
        return_routed_experts=True,
        routed_ipc_dir=tmp_path / "ipc",
    )

    req_payload = captured_payloads[0]
    assert req_payload["stop_token_ids"] == [200006]
    assert req_payload["chat_template_kwargs"] == {"reasoning_effort": 0.2}
    assert "clear_thinking" not in req_payload["chat_template_kwargs"]
    assert len(out["candidates"]) == 2

    c0, c1 = out["candidates"]
    assert c0["eos_observed"] is True
    assert c0["truncated"] is False
    assert c0["thinking_text"] == "plan"
    assert c0["code"] == "print(1)"
    assert c0["completion"] == c0["final_text"]
    assert c0["routed_experts_dtype"] == "<u2"
    assert c0["routed_experts_shape"] == [4, 48, 8]
    assert Path(c0["routed_experts_path"]).is_file()

    # Truncated inside thinking must NEVER produce executable code or completion
    assert c1["truncated"] is True
    assert c1["truncated_in_thinking"] is True
    assert c1["code"] == ""
    assert c1["final_text"] == ""
    assert c1["completion"] == ""

    # Hot-reload probe works cleanly for Inkling2
    probe = client.probe_lora_hot_reload(
        "Solve 1 + 1",
        adapter_a="policy-v0",
        adapter_b="policy-v1",
        reasoning_effort=0.2,
    )
    assert probe["logprobs_changed"] is True
    assert probe["max_abs"] == pytest.approx(0.4, abs=1e-6)

    # Reject uint8 routed_experts for 384-expert Inkling-2-Small!
    nested_u8 = [[[1 for _ in range(topk)] for _ in range(n_visits)] for _ in range(t_total)]
    routed_b64_u8 = base64.b64encode(encode_npy_bytes_u8(nested_u8)).decode("ascii")
    with pytest.raises(VLLMRolloutError, match="uint16"):
        vllm_rust_client.decode_and_validate_routed_experts(
            routed_b64_u8,
            prompt_tokens=2,
            completion_tokens=3,
            layout=INKLING2_SMALL_LAYOUT,
        )


# ---------------------------------------------------------------------------
# 6. Model families, loader spec, CLI arguments, workflows, export dispatch
# ---------------------------------------------------------------------------


def test_model_families_inkling2_small_and_mini_layouts():
    assert INKLING2_SMALL_LAYOUT.num_hidden_layers == 48
    assert INKLING2_SMALL_LAYOUT.num_experts == 384
    assert INKLING2_SMALL_LAYOUT.num_experts_per_tok == 8
    assert INKLING2_SMALL_LAYOUT.nvfp4_layer_ids == tuple(range(0, 40))
    assert INKLING2_SMALL_LAYOUT.mxfp8_layer_ids == tuple(range(40, 48))
    assert INKLING2_ADAPTER.default_moe_layout == INKLING2_SMALL_LAYOUT
    assert "inkling2_text" in INKLING2_ADAPTER.model_types
    assert get_model_family("inkling2") is INKLING2_ADAPTER

    # Dynamic layout resolution preserves NVFP4+MXFP8 for 48L Small and scales cleanly for 24L Mini
    small_cfg = types.SimpleNamespace(
        text_config=types.SimpleNamespace(
            num_hidden_layers=48, n_routed_experts=384, num_experts_per_tok=8
        )
    )
    small_layout = INKLING2_ADAPTER.build_moe_layout(small_cfg)
    assert small_layout == INKLING2_SMALL_LAYOUT

    mini_cfg = types.SimpleNamespace(
        text_config=types.SimpleNamespace(
            num_hidden_layers=24, n_routed_experts=128, num_experts_per_tok=8
        )
    )
    mini_layout = INKLING2_ADAPTER.build_moe_layout(mini_cfg)
    assert mini_layout is not None
    assert mini_layout.num_hidden_layers == 24
    assert mini_layout.num_experts == 128
    assert mini_layout.nvfp4_layer_ids == ()
    assert mini_layout.mxfp8_layer_ids == ()

    # Inkling-2-Mini loop family untouched
    assert INKLING2_LOOP_ADAPTER.default_moe_layout is not None
    assert INKLING2_LOOP_ADAPTER.default_moe_layout.num_passes == 3


def test_model_families_verify_vllm_adapter_export_inkling2_dispatch_and_mismatch(tmp_path):
    hf_dir = _make_synthetic_inkling2_hf_adapter(tmp_path / "hf", preset="attn5")
    vllm_dir = tmp_path / "vllm"
    info = inkling2_patches.export_inkling2_vllm_adapter(
        hf_dir, vllm_dir, overwrite=False, use_torch=False
    )
    assert info["format"] == "vllm-inkling2-lora-v1"

    manifest = json.loads((vllm_dir / "remap_manifest.json").read_text(encoding="utf-8"))
    assert manifest["format"] == "vllm-inkling2-lora-v1"

    # Dispatch via nlop.model_families.verify_vllm_adapter_export with family=None
    res_auto = verify_vllm_adapter_export(vllm_dir, expected_hf_dir=hf_dir)
    assert res_auto["verified"] is True
    assert res_auto["format"] == "vllm-inkling2-lora-v1"

    # Explicit matching family="inkling2" succeeds
    res_match = verify_vllm_adapter_export(vllm_dir, family="inkling2", expected_hf_dir=hf_dir)
    assert res_match["verified"] is True

    # Mismatched expected_family fails closed
    for wrong_family in ("glm5_next", "qwen3_5", "inkling2_loop"):
        with pytest.raises(ValueError, match="disagrees with expected family"):
            verify_vllm_adapter_export(vllm_dir, family=wrong_family, expected_hf_dir=hf_dir)


def test_loader_spec_vision_discovery_cli_args_and_workflows(tmp_path):
    spec = fsdp_loader.get_node_loader_spec("inkling2")
    assert spec is fsdp_loader.INKLING2_NODE_LOADER
    assert spec.default_attn_implementation == "eager"
    assert spec.default_vision_attn_implementation == "sdpa"
    assert spec.use_chunked_lm_head is True
    assert spec.post_cast_meta_patch is inkling2_patches.install_inkling2_quantized_experts
    assert spec.post_peft_patch is inkling2_patches.install_inkling2_post_peft_patches
    assert (
        spec.load_weights_into_fsdp2
        is inkling2_patches.load_inkling2_quantized_checkpoint_into_fsdp2
    )
    assert spec.export_vllm_adapter is inkling2_patches.export_inkling2_vllm_adapter
    assert spec.verify_vllm_adapter is inkling2_patches.verify_inkling2_vllm_adapter

    # vision_tower.layers discovery and _collect_fp32_strict_patterns
    fake_base = types.SimpleNamespace(
        _keep_in_fp32_modules_strict=["mlp.gate.weight"],
        model=types.SimpleNamespace(
            language_model=types.SimpleNamespace(layers=["L0", "L1"]),
            vision_tower=types.SimpleNamespace(
                _keep_in_fp32_modules_strict=["vision_norm"],
                layers=["V0", "V1", "V2"],
            ),
        ),
    )
    dec, vis = fsdp_loader._locate_decoder_layers_and_vision_blocks(fake_base)
    assert list(dec) == ["L0", "L1"]
    assert list(vis) == ["V0", "V1", "V2"]
    strict = fsdp_loader._collect_fp32_strict_patterns(fake_base)
    assert "mlp.gate.weight" in strict and "vision_norm" in strict

    # Auto-detect attn7 from init adapter config
    assert (
        fsdp_loader._infer_inkling2_lora_preset_from_init_cfg(
            {"target_modules": ["q_proj.linear", "sink_proj"]}
        )
        == "inkling-attn7"
    )
    assert (
        fsdp_loader._infer_inkling2_lora_preset_from_init_cfg(
            {"target_modules": ["wq_du", "wr_du"]}
        )
        == "inkling-attn7"
    )
    assert (
        fsdp_loader._infer_inkling2_lora_preset_from_init_cfg(
            {"target_modules": ["q_proj.linear", "k_proj.linear"]}
        )
        is None
    )

    # CLI defaults and Inkling2 effort acceptance under explicit family AND local auto config.json
    inkling_dir = tmp_path / "Inkling-2-Small"
    inkling_dir.mkdir()
    (inkling_dir / "config.json").write_text(
        json.dumps({"model_type": "inkling2", "text_config": {"model_type": "inkling2_text"}}),
        encoding="utf-8",
    )
    sft_args = fsdp_sft.arguments(
        [
            "--model",
            str(inkling_dir),
            "--data-dir",
            str(tmp_path),
            "--output-dir",
            str(tmp_path / "out"),
            "--reasoning-effort",
            "0.2",
            "--lora-targets",
            "inkling-attn7",
            "--lm-head-chunk-size",
            "256",
        ]
    )
    assert sft_args.attn_implementation == "auto"
    assert sft_args.lora_targets == "inkling-attn7"
    assert sft_args.lm_head_chunk_size == 256

    grpo_args = fsdp_grpo.arguments(
        [
            "--model",
            str(inkling_dir),
            "--data-dir",
            str(tmp_path),
            "--output-dir",
            str(tmp_path / "out_rl"),
            "--reasoning-effort",
            "medium",
            "--lora-targets",
            "inkling-attn7",
            "--lm-head-chunk-size",
            "128",
        ]
    )
    assert grpo_args.attn_implementation == "auto"
    assert grpo_args.lora_targets == "inkling-attn7"
    assert grpo_args.lm_head_chunk_size == 128

    # Workflows registry documents NVFP4+MXFP8 and TP4
    assert "NVFP4+MXFP8" in WORKFLOWS["node_sft_rft"].description
    assert "NVFP4" in WORKFLOWS["node_sft_rft"].gpu_requirements
    assert "TP4" in WORKFLOWS["node_online_grpo"].description
    assert "TP4" in WORKFLOWS["node_online_grpo"].gpu_requirements


# ---------------------------------------------------------------------------
# 7. Bit-exact NVFP4 & MXFP8 dequantization vs HF reference
# ---------------------------------------------------------------------------


def test_nvfp4_and_mxfp8_dequant_bit_exact_vs_hf_reference():
    import torch

    g = torch.Generator().manual_seed(12345)

    # --- NVFP4: test ALL 256 uint8 nibble combinations + random FP8 scales + random FP32 amax ---
    num_e, rows, cols = 4, 32, 64
    all_bytes = torch.arange(256, dtype=torch.uint8)
    w_nv = all_bytes.repeat((num_e * rows * (cols // 2)) // 256).reshape(num_e, rows, cols // 2)
    s_nv = (torch.rand((num_e, rows, cols // 16), generator=g) * 6.0 + 0.125).to(
        torch.float8_e4m3fn
    )
    amax = torch.rand((num_e,), generator=g, dtype=torch.float32) * 12.0 + 0.5
    denom = torch.tensor([2688.0], dtype=torch.float32)

    # Exact HF Inkling2LoopDequantizeExperts NVFP4 reference
    e2m1 = torch.tensor(inkling2_patches.INKLING2_E2M1_VALUES, dtype=torch.float32)
    b_idx = torch.arange(256)
    byte_lut = torch.stack((e2m1[b_idx & 0xF], e2m1[b_idx >> 4]), dim=-1)
    ref_nv_f32 = (
        byte_lut[w_nv.long()].view(num_e, rows, cols // 16, 16)
        * s_nv.float()[..., None]
        * (amax / denom)[:, None, None, None]
    ).reshape(num_e, rows, cols)

    got_nv_f32 = inkling2_patches.dequantize_nvfp4_experts(
        w_nv, s_nv, amax, denom, out_dtype=torch.float32
    )
    assert torch.max(torch.abs(got_nv_f32 - ref_nv_f32)).item() == 0.0

    got_nv_bf16 = inkling2_patches.dequantize_nvfp4_experts(
        w_nv, s_nv, amax, denom, out_dtype=torch.bfloat16
    )
    assert torch.max(torch.abs(got_nv_bf16.float() - ref_nv_f32.bfloat16().float())).item() == 0.0

    # --- MXFP8: [1, 32] UE8M0 scales along K ---
    w_mx = (torch.randn((num_e, rows, cols), generator=g) * 2.0).to(torch.float8_e4m3fn)
    s_mx = torch.randint(115, 139, (num_e, rows, cols // 32), generator=g, dtype=torch.uint8)
    ref_mx_f32 = (
        w_mx.float().view(num_e, rows, cols // 32, 32) * torch.exp2(s_mx.float() - 127.0)[..., None]
    ).reshape(num_e, rows, cols)

    got_mx_f32 = inkling2_patches.dequantize_mxfp8_experts(w_mx, s_mx, out_dtype=torch.float32)
    assert torch.max(torch.abs(got_mx_f32 - ref_mx_f32)).item() == 0.0

    got_mx_bf16 = inkling2_patches.dequantize_mxfp8_experts(w_mx, s_mx, out_dtype=torch.bfloat16)
    assert torch.max(torch.abs(got_mx_bf16.float() - ref_mx_f32.bfloat16().float())).item() == 0.0

    # Edge cases: empty num_experts == 0 and rejecting [32, 32] MXFP8 scales
    empty_nv = inkling2_patches.dequantize_nvfp4_experts(
        w_nv[:0], s_nv[:0], amax[:0], denom, out_dtype=torch.bfloat16
    )
    assert tuple(empty_nv.shape) == (0, rows, cols)
    empty_mx = inkling2_patches.dequantize_mxfp8_experts(
        w_mx[:0], s_mx[:0], out_dtype=torch.bfloat16
    )
    assert tuple(empty_mx.shape) == (0, rows, cols)

    bad_32x32_scale = torch.randint(120, 130, (num_e, rows // 32, cols // 32), dtype=torch.uint8)
    with pytest.raises(ValueError, match=r"\[1, 32\]"):
        inkling2_patches.dequantize_mxfp8_experts(w_mx, bad_32x32_scale)


# ---------------------------------------------------------------------------
# 8. Inkling2QuantizedFrozenExperts forward + backward (NVFP4 & MXFP8)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("quant_mode", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("chunk_size", [1, 3, 16])
@pytest.mark.parametrize("dtype_name", ["fp32", "bf16"])
def test_inkling2_quantized_frozen_experts_fwd_and_bwd(quant_mode, chunk_size, dtype_name):
    import torch
    import torch.nn.functional as F

    g = torch.Generator().manual_seed(99)
    dtype = torch.float32 if dtype_name == "fp32" else torch.bfloat16
    num_e, hidden_dim, inter_dim, n_tok, top_k = 6, 64, 32, 11, 3

    mod = inkling2_patches.make_inkling2_quantized_frozen_experts(
        num_experts=num_e,
        hidden_dim=hidden_dim,
        intermediate_dim=inter_dim,
        quant_mode=quant_mode,
        gate_softcap=4.0,
        up_softcap=25.0,
        chunk_size=chunk_size,
    )
    with torch.no_grad():
        if quant_mode == "nvfp4":
            mod.w13_weight.copy_(
                torch.randint(0, 256, mod.w13_weight.shape, generator=g, dtype=torch.uint8)
            )
            mod.w13_weight_scale.copy_(
                (torch.rand(mod.w13_weight_scale.shape, generator=g) * 2.0 + 0.25).to(
                    torch.float8_e4m3fn
                )
            )
            mod.w13_weight_amax.copy_(torch.rand((num_e,), generator=g) * 5.0 + 1.0)
            mod.w2_weight.copy_(
                torch.randint(0, 256, mod.w2_weight.shape, generator=g, dtype=torch.uint8)
            )
            mod.w2_weight_scale.copy_(
                (torch.rand(mod.w2_weight_scale.shape, generator=g) * 2.0 + 0.25).to(
                    torch.float8_e4m3fn
                )
            )
            mod.w2_weight_amax.copy_(torch.rand((num_e,), generator=g) * 5.0 + 1.0)
            w13_dense = inkling2_patches.dequantize_nvfp4_experts(
                mod.w13_weight,
                mod.w13_weight_scale,
                mod.w13_weight_amax,
                mod.w13_weight_outer_scale_denominator,
                out_dtype=dtype,
            )
            w2_dense = inkling2_patches.dequantize_nvfp4_experts(
                mod.w2_weight,
                mod.w2_weight_scale,
                mod.w2_weight_amax,
                mod.w2_weight_outer_scale_denominator,
                out_dtype=dtype,
            )
        else:
            mod.w13_weight.copy_(
                (torch.randn(mod.w13_weight.shape, generator=g) * 0.5).to(torch.float8_e4m3fn)
            )
            mod.w13_weight_scale.copy_(
                torch.randint(123, 129, mod.w13_weight_scale.shape, generator=g, dtype=torch.uint8)
            )
            mod.w2_weight.copy_(
                (torch.randn(mod.w2_weight.shape, generator=g) * 0.5).to(torch.float8_e4m3fn)
            )
            mod.w2_weight_scale.copy_(
                torch.randint(123, 129, mod.w2_weight_scale.shape, generator=g, dtype=torch.uint8)
            )
            w13_dense = inkling2_patches.dequantize_mxfp8_experts(
                mod.w13_weight, mod.w13_weight_scale, out_dtype=dtype
            )
            w2_dense = inkling2_patches.dequantize_mxfp8_experts(
                mod.w2_weight, mod.w2_weight_scale, out_dtype=dtype
            )

    # Interleave(dim=1) dense w13 to verify HF Inkling2Experts parity!
    w13_deinterleaved = (
        w13_dense.reshape(num_e, inter_dim, 2, hidden_dim)
        .transpose(1, 2)
        .reshape(num_e, 2 * inter_dim, hidden_dim)
        .contiguous()
    )

    x0 = (torch.randn((n_tok, hidden_dim), generator=g) * 0.5).to(dtype)
    idx = torch.randint(0, num_e, (n_tok, top_k), generator=g)
    # Include a duplicate expert in the same token AND a sentinel (num_e) expert ID!
    idx[0, 1] = idx[0, 0]
    idx[1, 2] = num_e
    weights0 = torch.softmax(torch.randn((n_tok, top_k), generator=g), dim=-1)
    dout = (torch.randn((n_tok, hidden_dim), generator=g) * 0.5).to(dtype)

    x_q = x0.clone().requires_grad_(True)
    w_q = weights0.clone().requires_grad_(True)
    y_q = mod(x_q, idx, w_q)
    (y_q * dout).sum().backward()

    # Exact HF Inkling2Experts + Inkling2SoftcappedSwiGLU reference
    x_r = x0.clone().requires_grad_(True)
    w_r = weights0.clone().requires_grad_(True)
    final_ref = torch.zeros_like(x_r, dtype=torch.float32)
    for e in range(num_e):
        tok_pos, k_pos = torch.where(idx == e)
        if tok_pos.numel() == 0:
            continue
        h_e = F.linear(x_r[tok_pos], w13_deinterleaved[e])
        gate_e, up_e = h_e.chunk(2, dim=-1)
        gf, uf = gate_e.float(), up_e.float()
        act_e = (
            (torch.tanh(gf / 4.0) * 4.0) * torch.sigmoid(gf) * (torch.tanh(uf / 25.0) * 25.0)
        ).to(dtype)
        o_e = F.linear(act_e, w2_dense[e])
        final_ref = final_ref.index_add(0, tok_pos, (o_e * w_r[tok_pos, k_pos, None]).float())
    y_r = final_ref.to(dtype)
    (y_r * dout).sum().backward()

    if dtype == torch.float32:
        assert torch.allclose(y_q.float(), y_r.float(), atol=1e-4, rtol=1e-4)
        assert x_q.grad is not None and x_r.grad is not None
        assert w_q.grad is not None and w_r.grad is not None
        assert torch.allclose(x_q.grad.float(), x_r.grad.float(), atol=1e-4, rtol=1e-4)
        assert torch.allclose(w_q.grad.float(), w_r.grad.float(), atol=1e-4, rtol=1e-4)
    else:
        assert torch.allclose(y_q.float(), y_r.float(), atol=2e-2, rtol=2e-2)
        assert x_q.grad is not None and x_r.grad is not None
        assert w_q.grad is not None and w_r.grad is not None
        # FP32 expert grad accumulation vs BF16 autograd differs only by BF16 rounding ULPs.
        assert torch.allclose(x_q.grad.float(), x_r.grad.float(), atol=5e-2, rtol=2e-2)
        rel_l2 = (x_q.grad.float() - x_r.grad.float()).norm() / x_r.grad.float().norm().clamp(
            min=1e-6
        )
        assert rel_l2.item() < 1e-2
        assert torch.allclose(w_q.grad.float(), w_r.grad.float(), atol=2e-2, rtol=2e-2)
    # Sentinel expert slot must get exact zero weight gradient
    assert w_q.grad[1, 2].item() == 0.0

    # Selective needs_input_grad paths: (True, False, False), (False, False, True), (False, False, False)
    x_only = x0.clone().requires_grad_(True)
    y_xo = mod(x_only, idx, weights0.detach())
    (y_xo * dout).sum().backward()
    assert x_only.grad is not None and torch.allclose(
        x_only.grad.float(), x_q.grad.float(), atol=1e-6
    )

    w_only = weights0.clone().requires_grad_(True)
    y_wo = mod(x0.detach(), idx, w_only)
    (y_wo * dout).sum().backward()
    assert w_only.grad is not None and torch.allclose(
        w_only.grad.float(), w_q.grad.float(), atol=1e-6
    )

    with torch.no_grad():
        y_ng = mod(x0.detach(), idx, weights0.detach())
    assert torch.allclose(y_ng.float(), y_q.detach().float(), atol=1e-6)

    # Empty batch edge case (T = 0)
    x_empty = torch.empty((0, hidden_dim), dtype=dtype, requires_grad=True)
    idx_empty = torch.empty((0, top_k), dtype=torch.long)
    w_empty = torch.empty((0, top_k), dtype=torch.float32, requires_grad=True)
    y_empty = mod(x_empty, idx_empty, w_empty)
    assert tuple(y_empty.shape) == (0, hidden_dim)
    y_empty.sum().backward()
    assert x_empty.grad is not None and tuple(x_empty.grad.shape) == (0, hidden_dim)
    assert w_empty.grad is not None and tuple(w_empty.grad.shape) == (0, top_k)


def test_quantized_experts_fn_has_zero_index_add_in_ast():
    """Verify _Inkling2QuantizedExpertsFn never calls atomicAdd-prone index_add_ / scatter_add_."""
    src = textwrap.dedent(inspect.getsource(inkling2_patches._build_quantized_experts_autograd_fn))
    tree = ast.parse(src)
    fn_cls = next(
        (
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.ClassDef) and node.name == "_Inkling2QuantizedExpertsFn"
        ),
        None,
    )
    assert fn_cls is not None, "_Inkling2QuantizedExpertsFn class missing"

    methods = {node.name: node for node in fn_cls.body if isinstance(node, ast.FunctionDef)}
    assert {"forward", "backward"}.issubset(methods)

    forbidden_attrs = {"index_add_", "index_add", "scatter_add_", "scatter_add"}
    found_forbidden = [
        node.attr
        for node in ast.walk(fn_cls)
        if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs
    ]
    assert not found_forbidden, f"Forbidden atomic accumulation ops found: {found_forbidden}"
    assert ".index_add_" not in src

    # Both forward and backward must reduce the collision-free (T, top_k, H) slot buffer via .sum(dim=1).
    for mname in ("forward", "backward"):
        has_dim1_sum = any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "sum"
            and any(
                kw.arg == "dim" and isinstance(kw.value, ast.Constant) and kw.value.value == 1
                for kw in node.keywords
            )
            for node in ast.walk(methods[mname])
        )
        assert has_dim1_sum, (
            f"_Inkling2QuantizedExpertsFn.{mname} must use .sum(dim=1) slot reduction"
        )


@pytest.mark.parametrize("quant_mode", ["nvfp4", "mxfp8"])
def test_quantized_experts_deterministic_slot_scatter_parity_and_edge_cases(quant_mode):
    """Verify collision-free (T, top_k, H) scatter gives 0.0 chunk invariance and dense parity."""
    import torch
    import torch.nn.functional as F

    fn_cls = inkling2_patches._get_quantized_experts_fn()
    assert ".index_add_" not in inspect.getsource(fn_cls)

    g = torch.Generator().manual_seed(202611)
    num_e, hidden_dim, inter_dim, n_tok, top_k = 8, 64, 32, 13, 4

    def _make_seeded_mod(chunk_size: int):
        mod = inkling2_patches.make_inkling2_quantized_frozen_experts(
            num_experts=num_e,
            hidden_dim=hidden_dim,
            intermediate_dim=inter_dim,
            quant_mode=quant_mode,
            gate_softcap=4.0,
            up_softcap=25.0,
            chunk_size=chunk_size,
        )
        return mod

    mod_c1 = _make_seeded_mod(chunk_size=1)
    with torch.no_grad():
        if quant_mode == "nvfp4":
            mod_c1.w13_weight.copy_(
                torch.randint(0, 256, mod_c1.w13_weight.shape, generator=g, dtype=torch.uint8)
            )
            # Realistic FP8 E4M3 block scales (outer_scale_denominator = 2688.0 = 6 * 448)
            # so dequantized weights are O(0.1..1.0) and outputs/grads are non-vacuous O(1..50).
            mod_c1.w13_weight_scale.copy_(
                (torch.rand(mod_c1.w13_weight_scale.shape, generator=g) * 160.0 + 32.0).to(
                    torch.float8_e4m3fn
                )
            )
            mod_c1.w13_weight_amax.copy_(torch.rand((num_e,), generator=g) * 4.0 + 0.5)
            mod_c1.w2_weight.copy_(
                torch.randint(0, 256, mod_c1.w2_weight.shape, generator=g, dtype=torch.uint8)
            )
            mod_c1.w2_weight_scale.copy_(
                (torch.rand(mod_c1.w2_weight_scale.shape, generator=g) * 160.0 + 32.0).to(
                    torch.float8_e4m3fn
                )
            )
            mod_c1.w2_weight_amax.copy_(torch.rand((num_e,), generator=g) * 4.0 + 0.5)
            w13_dense = inkling2_patches.dequantize_nvfp4_experts(
                mod_c1.w13_weight,
                mod_c1.w13_weight_scale,
                mod_c1.w13_weight_amax,
                mod_c1.w13_weight_outer_scale_denominator,
                out_dtype=torch.float32,
            )
            w2_dense = inkling2_patches.dequantize_nvfp4_experts(
                mod_c1.w2_weight,
                mod_c1.w2_weight_scale,
                mod_c1.w2_weight_amax,
                mod_c1.w2_weight_outer_scale_denominator,
                out_dtype=torch.float32,
            )
        else:
            mod_c1.w13_weight.copy_(
                (torch.randn(mod_c1.w13_weight.shape, generator=g) * 0.5).to(torch.float8_e4m3fn)
            )
            mod_c1.w13_weight_scale.copy_(
                torch.randint(
                    123, 129, mod_c1.w13_weight_scale.shape, generator=g, dtype=torch.uint8
                )
            )
            mod_c1.w2_weight.copy_(
                (torch.randn(mod_c1.w2_weight.shape, generator=g) * 0.5).to(torch.float8_e4m3fn)
            )
            mod_c1.w2_weight_scale.copy_(
                torch.randint(
                    123, 129, mod_c1.w2_weight_scale.shape, generator=g, dtype=torch.uint8
                )
            )
            w13_dense = inkling2_patches.dequantize_mxfp8_experts(
                mod_c1.w13_weight, mod_c1.w13_weight_scale, out_dtype=torch.float32
            )
            w2_dense = inkling2_patches.dequantize_mxfp8_experts(
                mod_c1.w2_weight, mod_c1.w2_weight_scale, out_dtype=torch.float32
            )

    mod_c3 = _make_seeded_mod(chunk_size=3)
    mod_c16 = _make_seeded_mod(chunk_size=16)
    mod_c3.load_state_dict(mod_c1.state_dict())
    mod_c16.load_state_dict(mod_c1.state_dict())

    x0 = torch.randn((n_tok, hidden_dim), generator=g, dtype=torch.float32) * 0.5
    idx = torch.randint(0, num_e, (n_tok, top_k), generator=g, dtype=torch.long)
    # Stress collision-free slot indexing: all slots same expert, +/- sentinels,
    # all-sentinel token, and non-adjacent duplicate + distinct experts in one token.
    idx[0, :] = 2
    idx[1, 1] = num_e
    idx[1, 3] = -1
    idx[2, :] = -1
    idx[3] = torch.tensor([2, 5, 2, 1], dtype=torch.long)
    w0 = torch.softmax(torch.randn((n_tok, top_k), generator=g, dtype=torch.float32), dim=-1)
    dout = torch.randn((n_tok, hidden_dim), generator=g, dtype=torch.float32) * 0.5

    results = []
    for mod in (mod_c1, mod_c3, mod_c16):
        xq = x0.clone().requires_grad_(True)
        wq = w0.clone().requires_grad_(True)
        yq = mod(xq, idx, wq)
        assert yq._base is None
        (yq * dout).sum().backward()
        assert xq.grad is not None and wq.grad is not None
        results.append((yq.detach(), xq.grad.detach(), wq.grad.detach()))

    # Bit-exact 0.0 invariance across chunk_size=1, 3, 16 for forward, grad_x, and grad_w!
    y1, gx1, gw1 = results[0]
    for y_other, gx_other, gw_other in results[1:]:
        assert torch.max(torch.abs(y_other - y1)).item() == 0.0
        assert torch.max(torch.abs(gx_other - gx1)).item() == 0.0
        assert torch.max(torch.abs(gw_other - gw1)).item() == 0.0

    # Guard against vacuous allclose checks (signal must be >> 1e-5 tolerance).
    assert y1.abs().max().item() > 1.0
    assert gx1.abs().max().item() > 1.0
    assert gw1.abs().max().item() > 1.0

    # Exact dense FP32 slot-summed reference (no index_add_)
    xr = x0.clone().requires_grad_(True)
    wr = w0.clone().requires_grad_(True)
    slot_rows = []
    for t_i in range(n_tok):
        tok_slots = []
        for k_i in range(top_k):
            e_id = int(idx[t_i, k_i].item())
            if e_id < 0 or e_id >= num_e:
                tok_slots.append(torch.zeros((hidden_dim,), dtype=torch.float32))
                continue
            h_e = F.linear(xr[t_i], w13_dense[e_id])
            gf, uf = h_e[0::2], h_e[1::2]
            act_e = (
                (torch.tanh(gf / 4.0) * 4.0) * torch.sigmoid(gf) * (torch.tanh(uf / 25.0) * 25.0)
            )
            o_e = F.linear(act_e, w2_dense[e_id])
            tok_slots.append(o_e * wr[t_i, k_i])
        slot_rows.append(torch.stack(tok_slots, dim=0))
    yr = torch.stack(slot_rows, dim=0).sum(dim=1)
    (yr * dout).sum().backward()

    assert xr.grad is not None and wr.grad is not None
    assert torch.allclose(y1, yr, atol=1e-5, rtol=1e-5)
    assert torch.allclose(gx1, xr.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(gw1, wr.grad, atol=1e-5, rtol=1e-5)
    # Non-adjacent duplicate slots (k=0,2 -> expert 2) get identical grad_w, distinct from k=1 (expert 5).
    assert gw1[3, 0].item() == gw1[3, 2].item()
    assert abs(gw1[3, 0].item() - gw1[3, 1].item()) > 1e-3
    # Sentinel slots & all-sentinel token have exact zero outputs/gradients
    assert torch.equal(y1[2], torch.zeros((hidden_dim,), dtype=torch.float32))
    assert torch.equal(gx1[2], torch.zeros((hidden_dim,), dtype=torch.float32))
    assert torch.equal(gw1[2], torch.zeros((top_k,), dtype=torch.float32))
    assert gw1[1, 1].item() == 0.0 and gw1[1, 3].item() == 0.0

    # Also verify exact 0.0 chunk invariance in BF16 (with BF16 top_k_weights + int32 indices
    # + non-contiguous views + use_reentrant=False activation checkpointing).
    from torch.utils.checkpoint import checkpoint

    x0_bf16 = x0.bfloat16()
    w0_bf16 = w0.bfloat16()
    dout_bf16 = dout.bfloat16()
    bf16_results = []
    for mod in (mod_c1, mod_c3, mod_c16):
        xq = x0_bf16.clone().requires_grad_(True)
        wq = w0_bf16.clone().requires_grad_(True)
        yq = mod(xq, idx, wq)
        assert yq.dtype == torch.bfloat16 and yq._base is None
        (yq * dout_bf16).sum().backward()
        assert xq.grad is not None and wq.grad is not None
        assert xq.grad.dtype == torch.bfloat16 and wq.grad.dtype == torch.bfloat16
        bf16_results.append((yq.detach(), xq.grad.detach(), wq.grad.detach()))
    yb1, gxb1, gwb1 = bf16_results[0]
    assert yb1.abs().max().item() > 1.0
    for yb_o, gxb_o, gwb_o in bf16_results[1:]:
        assert torch.max(torch.abs(yb_o.float() - yb1.float())).item() == 0.0
        assert torch.max(torch.abs(gxb_o.float() - gxb1.float())).item() == 0.0
        assert torch.max(torch.abs(gwb_o.float() - gwb1.float())).item() == 0.0

    # int32 routing indices + non-contiguous inputs/grad_output + activation checkpointing
    x_nc = x0_bf16.t().contiguous().t().detach().requires_grad_(True)
    w_nc = w0_bf16.t().contiguous().t().detach().requires_grad_(True)
    idx_i32 = idx.to(torch.int32).t().contiguous().t()
    dout_nc = dout_bf16.t().contiguous().t()
    assert not x_nc.is_contiguous() and not w_nc.is_contiguous() and not dout_nc.is_contiguous()
    y_ac = checkpoint(mod_c3, x_nc, idx_i32, w_nc, use_reentrant=False)
    y_ac.backward(dout_nc)
    assert torch.equal(y_ac.detach(), yb1)
    assert x_nc.grad is not None and torch.equal(x_nc.grad, gxb1)
    assert w_nc.grad is not None and torch.equal(w_nc.grad, gwb1)

    # Edge case 1: top_k == 1 exact forward + backward parity with dense reference
    x_k1 = x0[:4].clone().requires_grad_(True)
    idx_k1 = idx[:4, :1].clone()
    w_k1 = w0[:4, :1].clone().requires_grad_(True)
    y_k1 = mod_c3(x_k1, idx_k1, w_k1)
    (y_k1 * dout[:4]).sum().backward()
    xr_k1 = x0[:4].clone().requires_grad_(True)
    wr_k1 = w0[:4, :1].clone().requires_grad_(True)
    k1_rows = []
    for t_i in range(4):
        e_id = int(idx_k1[t_i, 0].item())
        if e_id < 0 or e_id >= num_e:
            k1_rows.append(torch.zeros((hidden_dim,), dtype=torch.float32))
            continue
        h_e = F.linear(xr_k1[t_i], w13_dense[e_id])
        gf, uf = h_e[0::2], h_e[1::2]
        act_e = (torch.tanh(gf / 4.0) * 4.0) * torch.sigmoid(gf) * (torch.tanh(uf / 25.0) * 25.0)
        k1_rows.append(F.linear(act_e, w2_dense[e_id]) * wr_k1[t_i, 0])
    yr_k1 = torch.stack(k1_rows, dim=0)
    (yr_k1 * dout[:4]).sum().backward()
    assert x_k1.grad is not None and w_k1.grad is not None
    assert xr_k1.grad is not None and wr_k1.grad is not None
    assert y_k1.abs().max().item() > 1.0
    assert torch.allclose(y_k1, yr_k1, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x_k1.grad, xr_k1.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(w_k1.grad, wr_k1.grad, atol=1e-5, rtol=1e-5)

    # Edge case 2: top_k == 0 (no slots)
    x_k0 = x0[:3].clone().requires_grad_(True)
    idx_k0 = torch.empty((3, 0), dtype=torch.long)
    w_k0 = torch.empty((3, 0), dtype=torch.float32, requires_grad=True)
    y_k0 = mod_c3(x_k0, idx_k0, w_k0)
    assert torch.equal(y_k0, torch.zeros((3, hidden_dim), dtype=torch.float32))
    (y_k0 * dout[:3]).sum().backward()
    assert x_k0.grad is not None and torch.equal(
        x_k0.grad, torch.zeros((3, hidden_dim), dtype=torch.float32)
    )
    assert w_k0.grad is not None and tuple(w_k0.grad.shape) == (3, 0)

    # Edge case 3: all tokens routed to invalid/sentinel experts (n_active == 0)
    x_inv = x0[:3].clone().requires_grad_(True)
    idx_inv = torch.full((3, top_k), num_e, dtype=torch.long)
    w_inv = w0[:3].clone().requires_grad_(True)
    y_inv = mod_c3(x_inv, idx_inv, w_inv)
    assert torch.equal(y_inv, torch.zeros((3, hidden_dim), dtype=torch.float32))
    (y_inv * dout[:3]).sum().backward()
    assert x_inv.grad is not None and torch.equal(
        x_inv.grad, torch.zeros((3, hidden_dim), dtype=torch.float32)
    )
    assert w_inv.grad is not None and torch.equal(
        w_inv.grad, torch.zeros((3, top_k), dtype=torch.float32)
    )

    # Edge case 4: invalid shapes and invalid chunk_size fail closed
    with pytest.raises(ValueError, match="Expected 2D"):
        mod_c3(x0.unsqueeze(0), idx, w0)
    with pytest.raises(ValueError, match="Routing shapes"):
        mod_c3(x0, idx[:-1], w0[:-1])
    with pytest.raises(ValueError, match="Routing shapes"):
        mod_c3(x0, idx, w0[:, :-1])
    with pytest.raises(ValueError, match="chunk_size must be >= 1"):
        fn_cls.apply(
            x0[:0],
            idx[:0],
            w0[:0],
            mod_c3.w13_weight,
            mod_c3.w13_weight_scale,
            mod_c3.w13_weight_amax,
            mod_c3.w13_weight_outer_scale_denominator,
            mod_c3.w2_weight,
            mod_c3.w2_weight_scale,
            mod_c3.w2_weight_amax,
            mod_c3.w2_weight_outer_scale_denominator,
            quant_mode,
            4.0,
            25.0,
            0,
        )


def test_install_inkling2_quantized_experts_after_cast_meta_preserves_dtypes():
    import torch
    import torch.nn as nn

    class _DummyExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.empty((8, 64, 64), dtype=torch.float32))
            self.down_proj = nn.Parameter(torch.empty((8, 64, 32), dtype=torch.float32))

    class _DummyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.Linear(64, 64, bias=False)
            self.mlp = nn.Module()
            self.mlp.gate = nn.Linear(64, 8, bias=False)
            self.mlp.experts = _DummyExperts()

    class _DummyModel(nn.Module):
        _keep_in_fp32_modules_strict = ["mlp.gate.weight"]

        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.language_model = nn.Module()
            self.model.language_model.layers = nn.ModuleList([_DummyLayer() for _ in range(4)])

    cfg = types.SimpleNamespace(
        text_config=types.SimpleNamespace(
            n_routed_experts=8,
            hidden_size=64,
            moe_intermediate_size=32,
            mlp_gate_softcap=4.0,
            mlp_up_softcap=25.0,
        )
    )
    with torch.device("meta"):
        base = _DummyModel()
        fsdp_loader._cast_meta_model_dtypes(base)
        report = inkling2_patches.install_inkling2_quantized_experts(
            base, cfg, nvfp4_layers=range(0, 2), mxfp8_layers=range(2, 4), chunk_size=4
        )
    assert report == {
        "nvfp4_layers": [0, 1],
        "mxfp8_layers": [2, 3],
        "total_replaced": 4,
        "chunk_size": 4,
    }
    for i in (0, 1):
        e = base.model.language_model.layers[i].mlp.experts
        assert e.w13_weight.dtype == torch.uint8 and e.w13_weight.device.type == "meta"
        assert e.w13_weight_scale.dtype == torch.float8_e4m3fn
        assert e.w13_weight_amax.dtype == torch.float32
        assert e.w13_weight_outer_scale_denominator.dtype == torch.float32
        assert not e.w13_weight.requires_grad
    for i in (2, 3):
        e = base.model.language_model.layers[i].mlp.experts
        assert e.w13_weight.dtype == torch.float8_e4m3fn
        assert e.w13_weight_scale.dtype == torch.uint8
        assert e.w13_weight_amax is None

    # Overlap guard
    with pytest.raises(ValueError, match="both NVFP4 and MXFP8"):
        inkling2_patches.install_inkling2_quantized_experts(
            base, cfg, nvfp4_layers=[0, 1], mxfp8_layers=[1, 2]
        )


# ---------------------------------------------------------------------------
# 9. Fused Q-Tiled Inkling2SlidingAttention & Inkling2FullAttention parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layer_kind", ["sliding", "full"])
@pytest.mark.parametrize("with_mask", [True, False])
def test_fused_qtiled_sliding_and_full_attention_fwd_and_bwd_parity(layer_kind, with_mask):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(2026)

    class _LoRALinear(nn.Module):
        def __init__(self, in_f: int, out_f: int, rank: int = 4):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(out_f, in_f) * 0.1, requires_grad=False)
            self.lora_A = nn.Parameter(torch.randn(rank, in_f) * 0.05)
            self.lora_B = nn.Parameter(torch.randn(out_f, rank) * 0.05)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.linear(x, self.weight) + F.linear(F.linear(x, self.lora_A), self.lora_B)

    class _L2Clip(nn.Module):
        def __init__(self, num_heads: int, dim: int, threshold: float, log_scaling: bool):
            super().__init__()
            self.threshold = threshold
            self.log_scaling = log_scaling
            self.scale = nn.Parameter(torch.ones(num_heads, dim), requires_grad=False)

        def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
            norm = x.float().norm(dim=-1, keepdim=True).clamp(min=1e-6)
            clipped = x.float() * (self.threshold / norm).clamp(max=1.0)
            if self.log_scaling:
                ls = 1.0 + 0.1 * torch.log1p(position_ids.float().unsqueeze(-1).unsqueeze(-1) / 4.0)
                clipped = clipped * ls
            return (clipped * self.scale.float()).to(x.dtype)

    class _QProj(nn.Module):
        def __init__(self, h: int, n_heads: int, d_head: int, log_scaling: bool):
            super().__init__()
            self.n_heads = n_heads
            self.d_head = d_head
            self.linear = _LoRALinear(h, n_heads * d_head)
            self.norm = _L2Clip(n_heads, d_head, 2.0, log_scaling)

        def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
            bsz, slen, _ = x.shape
            q = self.linear(x).view(bsz, slen, self.n_heads, self.d_head)
            return self.norm(q, position_ids).transpose(1, 2)

    class _KVProj(nn.Module):
        def __init__(self, h: int, n_kv: int, d_head: int, dynamic: bool):
            super().__init__()
            self.n_kv = n_kv
            self.d_head = d_head
            self.dynamic = dynamic
            self.linear = _LoRALinear(h, n_kv * d_head)
            self.conv_w = nn.Parameter(torch.randn(n_kv * d_head, 1, 3) * 0.1, requires_grad=False)

        def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            bsz, slen, _ = x.shape
            y = self.linear(x)
            yc = F.conv1d(y.transpose(1, 2), self.conv_w, padding=2, groups=y.shape[-1])[
                :, :, :slen
            ].transpose(1, 2)
            if self.dynamic:
                y = y + 0.25 * yc
            else:
                y = yc
            return y.view(bsz, slen, self.n_kv, self.d_head).transpose(1, 2)

    class _GatedOProj(nn.Module):
        def __init__(self, h: int, n_heads: int, d_head: int):
            super().__init__()
            self.linear = _LoRALinear(n_heads * d_head, h)
            self.gate_proj = _LoRALinear(h, n_heads * d_head)

        def forward(self, attn_out: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
            return self.linear(attn_out * torch.sigmoid(self.gate_proj(hidden_states)))

    class _RPB(nn.Module):
        def __init__(self, h: int, n_heads: int, d_rel: int, rel_extent: int, log_scaling: bool):
            super().__init__()
            self.num_heads = n_heads
            self.rel_extent = rel_extent
            self.linear = _LoRALinear(h, n_heads * d_rel)
            self.norm = _L2Clip(n_heads, d_rel, 1.5, log_scaling)
            self.proj = nn.Parameter(torch.randn(d_rel, rel_extent) * 0.2, requires_grad=False)

        def forward(self, x, rel_dist, pos_ids):
            rs = self.norm(self.linear(x).view(*x.shape[:-1], self.num_heads, -1), pos_ids)
            rel_logits = (rs @ self.proj).transpose(1, 2)
            idx = rel_dist.clamp(0, self.rel_extent - 1).expand(*rel_logits.shape[:2], -1, -1)
            pb = rel_logits.gather(-1, idx)
            return pb.masked_fill((rel_dist < 0) | (rel_dist >= self.rel_extent), 0.0)

    def _stock_eager(mod, q, k, v, mask, pos_bias, sinks):
        k_rep = inkling2_patches._repeat_kv(k, mod.num_key_value_groups)
        v_rep = inkling2_patches._repeat_kv(v, mod.num_key_value_groups)
        scores = torch.matmul(q, k_rep.transpose(2, 3)) * mod.scaling + pos_bias
        if mask is not None:
            scores = scores + mask
        else:
            inv = torch.triu(
                torch.ones((q.shape[2], k.shape[2]), dtype=torch.bool, device=q.device), diagonal=1
            )
            if mod.is_sliding and mod.sliding_window is not None:
                pos = torch.arange(q.shape[2], device=q.device)
                inv = inv | ((pos[:, None] - pos[None, :]) >= mod.sliding_window)
            scores = scores.masked_fill(inv, torch.finfo(scores.dtype).min)
        probs = F.softmax(torch.cat([scores, sinks], dim=-1).float(), dim=-1)[..., :-1].to(q.dtype)
        return torch.matmul(probs, v_rep).transpose(1, 2), probs

    class Inkling2SlidingAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer_idx = 0
            self.is_sliding = True
            self.is_causal = True
            self.sliding_window = 6
            self.num_heads = 4
            self.num_key_value_heads = 2
            self.num_key_value_groups = 2
            self.head_dim = 8
            self.scaling = self.head_dim**-0.5
            self.attention_dropout = 0.0
            self.q_proj = _QProj(32, 4, 8, log_scaling=False)
            self.k_proj = _KVProj(32, 2, 8, dynamic=False)
            self.v_proj = _KVProj(32, 2, 8, dynamic=False)
            self.o_proj = _GatedOProj(32, 4, 8)
            self.sink_proj = _LoRALinear(32, 4)
            self.relative_position_bias = _RPB(32, 4, 6, rel_extent=6, log_scaling=False)

        def forward(
            self,
            hidden_states,
            attention_mask,
            relative_distance,
            conv_mask=None,
            cache=None,
            key_hidden_states=None,
            value_hidden_states=None,
            cache_offset=0,
            **kwargs,
        ):
            k_in = hidden_states if key_hidden_states is None else key_hidden_states
            v_in = hidden_states if value_hidden_states is None else value_hidden_states
            q = self.q_proj(hidden_states, kwargs["position_ids"])
            k = self.k_proj(k_in, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset)
            v = self.v_proj(v_in, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset)
            pb = self.relative_position_bias(
                hidden_states, relative_distance, kwargs["position_ids"]
            )
            sinks = self.sink_proj(hidden_states).transpose(1, 2).unsqueeze(-1)
            out, w = _stock_eager(self, q, k, v, attention_mask, pb, sinks)
            out = out.reshape(*hidden_states.shape[:-1], -1).contiguous()
            return self.o_proj(out, hidden_states), w

    class Inkling2FullAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer_idx = 5
            self.is_sliding = False
            self.is_causal = True
            self.sliding_window = None
            self.num_heads = 4
            self.num_key_value_heads = 2
            self.num_key_value_groups = 2
            self.head_dim = 8
            self.scaling = self.head_dim**-0.5
            self.attention_dropout = 0.0
            self.q_proj = _QProj(32, 4, 8, log_scaling=True)
            self.k_proj = _KVProj(32, 2, 8, dynamic=True)
            self.v_proj = _KVProj(32, 2, 8, dynamic=True)
            self.o_proj = _GatedOProj(32, 4, 8)
            self.sink_proj = _LoRALinear(32, 4)
            self.relative_position_bias = _RPB(32, 4, 6, rel_extent=12, log_scaling=True)

        def forward(
            self,
            hidden_states,
            key_hidden_states,
            value_hidden_states,
            attention_mask,
            relative_distance,
            conv_mask=None,
            cache=None,
            cache_offset=0,
            **kwargs,
        ):
            q = self.q_proj(hidden_states, kwargs["position_ids"])
            k = self.k_proj(
                key_hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset
            )
            v = self.v_proj(
                value_hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset
            )
            pb = self.relative_position_bias(
                hidden_states, relative_distance, kwargs["position_ids"]
            )
            sinks = self.sink_proj(hidden_states).transpose(1, 2).unsqueeze(-1)
            out, w = _stock_eager(self, q, k, v, attention_mask, pb, sinks)
            out = out.reshape(*hidden_states.shape[:-1], -1).contiguous()
            return self.o_proj(out, hidden_states), w

    # Non-text attention (AttnRes / VisionAttention) must stay untouched!
    class Inkling2VisionAttention(nn.Module):
        def forward(self, x):
            return x * 2.0

    ref_mod = Inkling2SlidingAttention() if layer_kind == "sliding" else Inkling2FullAttention()
    tiled_mod = Inkling2SlidingAttention() if layer_kind == "sliding" else Inkling2FullAttention()
    tiled_mod.load_state_dict(ref_mod.state_dict())
    vision_mod = Inkling2VisionAttention()
    wrapper = nn.Module()
    wrapper.attn = tiled_mod
    wrapper.vision = vision_mod

    orig_vision_fwd = vision_mod.forward
    assert inkling2_patches.install_inkling2_mem_efficient_attention(wrapper, q_tile_size=5) is True
    assert vision_mod.forward == orig_vision_fwd

    bsz, slen, hdim = 2, 19, 32  # non-multiple of q_tile_size=5, crosses sliding_window=6!
    pos = torch.arange(slen)
    rel_dist = pos[:, None] - pos[None, :]
    pos_ids = pos.unsqueeze(0).expand(bsz, -1)
    mask = None
    if with_mask:
        inv = rel_dist < 0
        if layer_kind == "sliding":
            inv = inv | (rel_dist >= 6)
        mask = torch.zeros((bsz, 1, slen, slen), dtype=torch.float32)
        mask = mask.masked_fill(inv[None, None, :, :], torch.finfo(torch.float32).min)

    x0 = torch.randn(bsz, slen, hdim)
    k0 = torch.randn(bsz, slen, hdim)
    v0 = torch.randn(bsz, slen, hdim)
    dout = torch.randn(bsz, slen, hdim)

    x_ref = x0.clone().requires_grad_(True)
    x_til = x0.clone().requires_grad_(True)
    if layer_kind == "sliding":
        y_ref, _ = ref_mod(x_ref, mask, rel_dist, position_ids=pos_ids)
        y_til, w_til = tiled_mod(x_til, mask, rel_dist, position_ids=pos_ids)
        assert w_til is None
    else:
        k_ref, v_ref = k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
        k_til, v_til = k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
        y_ref, _ = ref_mod(x_ref, k_ref, v_ref, mask, rel_dist, position_ids=pos_ids)
        y_til, w_til = tiled_mod(x_til, k_til, v_til, mask, rel_dist, position_ids=pos_ids)
        assert w_til is None

    (y_ref * dout).sum().backward()
    (y_til * dout).sum().backward()

    assert torch.allclose(y_til, y_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x_til.grad, x_ref.grad, atol=1e-4, rtol=1e-4)
    if layer_kind == "full":
        assert torch.allclose(k_til.grad, k_ref.grad, atol=1e-4, rtol=1e-4)
        assert torch.allclose(v_til.grad, v_ref.grad, atol=1e-4, rtol=1e-4)

    # Check EVERY trainable LoRA parameter gradient (all 7 projections!)
    ref_params = dict(ref_mod.named_parameters())
    til_params = dict(tiled_mod.named_parameters())
    checked_lora = 0
    for pname, rp in ref_params.items():
        if not rp.requires_grad:
            continue
        checked_lora += 1
        tp = til_params[pname]
        assert tp.grad is not None and rp.grad is not None, pname
        assert torch.allclose(tp.grad, rp.grad, atol=1e-4, rtol=1e-4), pname
    assert checked_lora == 14  # 7 LoRA projections x (lora_A, lora_B)

    # output_attentions=True falls back cleanly to original forward
    with torch.no_grad():
        if layer_kind == "sliding":
            y_fb, w_fb = tiled_mod(x0, mask, rel_dist, position_ids=pos_ids, output_attentions=True)
        else:
            y_fb, w_fb = tiled_mod(
                x0, k0, v0, mask, rel_dist, position_ids=pos_ids, output_attentions=True
            )
    assert w_fb is not None and tuple(w_fb.shape) == (bsz, 4, slen, slen)
    assert torch.allclose(y_fb, y_ref.detach(), atol=1e-5)


@pytest.mark.parametrize("layer_kind", ["sliding", "full"])
@pytest.mark.parametrize("mask_dtype_name", ["int64", "float32"])
def test_fused_qtiled_attention_2d_non_bool_padding_masks_fwd_and_bwd(layer_kind, mask_dtype_name):
    """Regression: 2D 0/1 padding masks (int64, float32) must mask zeros cleanly in fwd & bwd."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(2027)

    class _Proj(nn.Module):
        def __init__(self, in_f: int, out_f: int):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(out_f, in_f) * 0.1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.linear(x, self.weight)

    class _QProj(nn.Module):
        def __init__(self, h: int, nh: int, hd: int):
            super().__init__()
            self.nh, self.hd = nh, hd
            self.linear = _Proj(h, nh * hd)

        def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
            return self.linear(x).view(x.shape[0], x.shape[1], self.nh, self.hd).transpose(1, 2)

    class _KVProj(nn.Module):
        def __init__(self, h: int, nkv: int, hd: int):
            super().__init__()
            self.nkv, self.hd = nkv, hd
            self.linear = _Proj(h, nkv * hd)

        def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            return self.linear(x).view(x.shape[0], x.shape[1], self.nkv, self.hd).transpose(1, 2)

    class _OProj(nn.Module):
        def __init__(self, h: int, nh: int, hd: int):
            super().__init__()
            self.linear = _Proj(nh * hd, h)

        def forward(self, attn_out: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
            return self.linear(attn_out)

    class _RPB(nn.Module):
        def __init__(self, h: int, nh: int, d_rel: int, rel_ext: int):
            super().__init__()
            self.num_heads = nh
            self.rel_extent = rel_ext
            self.linear = _Proj(h, nh * d_rel)
            self.proj = nn.Parameter(torch.randn(d_rel, rel_ext) * 0.2)

        def norm(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
            return x

        def forward(
            self, x: torch.Tensor, rel_dist: torch.Tensor, pos: torch.Tensor
        ) -> torch.Tensor:
            rs = self.linear(x).view(*x.shape[:-1], self.num_heads, -1)
            logits = (rs @ self.proj).transpose(1, 2)
            idx = rel_dist.clamp(0, self.rel_extent - 1).expand(*logits.shape[:2], -1, -1)
            return logits.gather(-1, idx).masked_fill(
                (rel_dist < 0) | (rel_dist >= self.rel_extent), 0.0
            )

    def _build_attn_class(cls_name: str, is_sliding: bool, sliding_window: int | None):
        class _Attn(nn.Module):
            def __init__(self):
                super().__init__()
                self.layer_idx = 0 if is_sliding else 5
                self.is_sliding = is_sliding
                self.is_causal = True
                self.sliding_window = sliding_window
                self.num_heads = 4
                self.num_key_value_heads = 2
                self.num_key_value_groups = 2
                self.head_dim = 4
                self.scaling = 0.5
                self.attention_dropout = 0.0
                self.q_proj = _QProj(16, 4, 4)
                self.k_proj = _KVProj(16, 2, 4)
                self.v_proj = _KVProj(16, 2, 4)
                self.o_proj = _OProj(16, 4, 4)
                self.sink_proj = nn.Linear(16, 4, bias=False)
                self.relative_position_bias = _RPB(16, 4, 4, 6)

            def _eager_forward(self, hidden_states, k_in, v_in, attention_mask, rel_dist, pos):
                q = self.q_proj(hidden_states, pos)
                k = self.k_proj(k_in)
                v = self.v_proj(v_in)
                k_rep = inkling2_patches._repeat_kv(k, self.num_key_value_groups)
                v_rep = inkling2_patches._repeat_kv(v, self.num_key_value_groups)
                pb = self.relative_position_bias(hidden_states, rel_dist, pos)
                sinks = self.sink_proj(hidden_states).transpose(1, 2).unsqueeze(-1)
                scores = torch.matmul(q, k_rep.transpose(2, 3)) * self.scaling + pb
                if attention_mask is not None:
                    scores = scores + attention_mask
                probs = F.softmax(torch.cat([scores, sinks], dim=-1).float(), dim=-1)[..., :-1].to(
                    q.dtype
                )
                out = (
                    torch.matmul(probs, v_rep)
                    .transpose(1, 2)
                    .reshape(*hidden_states.shape[:-1], -1)
                    .contiguous()
                )
                return self.o_proj(out, hidden_states), probs

        if is_sliding:

            def forward(
                self,
                hidden_states,
                attention_mask,
                relative_distance,
                conv_mask=None,
                cache=None,
                key_hidden_states=None,
                value_hidden_states=None,
                cache_offset=0,
                **kwargs,
            ):
                return self._eager_forward(
                    hidden_states,
                    hidden_states if key_hidden_states is None else key_hidden_states,
                    hidden_states if value_hidden_states is None else value_hidden_states,
                    attention_mask,
                    relative_distance,
                    kwargs["position_ids"],
                )
        else:

            def forward(
                self,
                hidden_states,
                key_hidden_states,
                value_hidden_states,
                attention_mask,
                relative_distance,
                conv_mask=None,
                cache=None,
                cache_offset=0,
                **kwargs,
            ):
                return self._eager_forward(
                    hidden_states,
                    key_hidden_states,
                    value_hidden_states,
                    attention_mask,
                    relative_distance,
                    kwargs["position_ids"],
                )

        _Attn.__name__ = cls_name
        _Attn.forward = forward
        return _Attn

    if layer_kind == "sliding":
        cls = _build_attn_class("Inkling2SlidingAttention", is_sliding=True, sliding_window=5)
    else:
        cls = _build_attn_class("Inkling2FullAttention", is_sliding=False, sliding_window=None)

    ref = cls()
    patched = cls()
    patched.load_state_dict(ref.state_dict())
    assert inkling2_patches.install_inkling2_mem_efficient_attention(patched, q_tile_size=4)

    bsz, slen, hdim = 2, 13, 16
    pos = torch.arange(slen)
    rel_dist = pos[:, None] - pos[None, :]
    pos_ids = pos.unsqueeze(0).expand(bsz, -1)

    pad_bool = torch.ones((bsz, slen), dtype=torch.bool)
    pad_bool[1, :3] = False  # left-padded batch item crossing sliding window=5 & q_tile_size=4
    pad_dtype = torch.long if mask_dtype_name == "int64" else torch.float32
    pad_2d = pad_bool.to(pad_dtype)

    inv = rel_dist < 0
    if layer_kind == "sliding":
        inv = inv | (rel_dist >= 5)
    dense_mask = torch.zeros((bsz, 1, slen, slen), dtype=torch.float32)
    dense_mask = dense_mask.masked_fill(
        inv[None, None, :, :] | (~pad_bool[:, None, None, :]),
        torch.finfo(torch.float32).min,
    )

    x0 = torch.randn(bsz, slen, hdim)
    k0 = torch.randn(bsz, slen, hdim)
    v0 = torch.randn(bsz, slen, hdim)
    dout = torch.randn(bsz, slen, hdim)

    x_ref = x0.clone().requires_grad_(True)
    x_pat = x0.clone().requires_grad_(True)
    if layer_kind == "sliding":
        y_ref, _ = ref(x_ref, dense_mask, rel_dist, position_ids=pos_ids)
        y_pat, _ = patched(x_pat, pad_2d, rel_dist, position_ids=pos_ids)
    else:
        k_ref, v_ref = k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
        k_pat, v_pat = k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
        y_ref, _ = ref(x_ref, k_ref, v_ref, dense_mask, rel_dist, position_ids=pos_ids)
        y_pat, _ = patched(x_pat, k_pat, v_pat, pad_2d, rel_dist, position_ids=pos_ids)

    (y_ref * dout).sum().backward()
    (y_pat * dout).sum().backward()

    assert torch.allclose(y_pat, y_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x_pat.grad, x_ref.grad, atol=1e-4, rtol=1e-4)
    if layer_kind == "full":
        assert torch.allclose(k_pat.grad, k_ref.grad, atol=1e-4, rtol=1e-4)
        assert torch.allclose(v_pat.grad, v_ref.grad, atol=1e-4, rtol=1e-4)
    for (pname, rp), (_, pp) in zip(
        ref.named_parameters(), patched.named_parameters(), strict=True
    ):
        assert pp.grad is not None and rp.grad is not None, pname
        assert torch.allclose(pp.grad, rp.grad, atol=1e-4, rtol=1e-4), pname

    # 2D bool mask must produce identical result, and 4D additive float mask must NOT be treated as 0/1
    with torch.no_grad():
        if layer_kind == "sliding":
            y_bool, _ = patched(x0, pad_bool, rel_dist, position_ids=pos_ids)
            y_4d, _ = patched(x0, dense_mask, rel_dist, position_ids=pos_ids)
        else:
            y_bool, _ = patched(x0, k0, v0, pad_bool, rel_dist, position_ids=pos_ids)
            y_4d, _ = patched(x0, k0, v0, dense_mask, rel_dist, position_ids=pos_ids)
    assert torch.allclose(y_bool, y_ref.detach(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(y_4d, y_ref.detach(), atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 10. Chunked lm_head + logit_softcap CE loss & completion logprobs parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("softcap", [30.0, None])
@pytest.mark.parametrize("chunk_size", [1, 7, 64])
def test_chunked_lm_head_ce_and_logprobs_fwd_and_bwd_parity(softcap, chunk_size):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(77)
    n_tok, hidden, vocab = 23, 32, 197
    lm_head = nn.Linear(hidden, vocab, bias=False)
    for p in lm_head.parameters():
        p.requires_grad_(False)

    h0 = torch.randn(n_tok, hidden)
    labels = torch.randint(0, vocab, (n_tok,))
    # Mask first 8 tokens (an entire chunk when chunk_size=7!) plus 2 interior tokens to -100
    labels[:8] = -100
    labels[12] = -100
    labels[19] = -100

    # 1. CE loss forward + backward
    h_ref = h0.clone().requires_grad_(True)
    logits_ref = lm_head(h_ref).float()
    if softcap is not None:
        logits_ref = torch.tanh(logits_ref / softcap) * softcap
    loss_ref = F.cross_entropy(logits_ref, labels, ignore_index=-100)
    loss_ref.backward()

    h_chk = h0.clone().requires_grad_(True)
    loss_chk = inkling2_patches.chunked_lm_head_ce_loss(
        h_chk, labels, lm_head, logit_softcap=softcap, chunk_size=chunk_size
    )
    loss_chk.backward()
    assert torch.allclose(loss_chk, loss_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(h_chk.grad, h_ref.grad, atol=1e-5, rtol=1e-5)

    # All -100 labels returns NaN cleanly
    all_masked = torch.full_like(labels, -100)
    assert math.isnan(
        inkling2_patches.chunked_lm_head_ce_loss(
            h0, all_masked, lm_head, logit_softcap=softcap, chunk_size=chunk_size
        ).item()
    )

    # 2. Completion logprobs at T=1.0 AND T=0.7
    targets = torch.randint(0, vocab, (n_tok,))
    grad_t = torch.randn(n_tok)
    for temp in (1.0, 0.7):
        hr = h0.clone().requires_grad_(True)
        lg = lm_head(hr).float()
        if softcap is not None:
            lg = torch.tanh(lg / softcap) * softcap
        lp_t1_r = lg.log_softmax(dim=-1).gather(-1, targets[:, None]).squeeze(-1)
        lp_tp_r = (
            lp_t1_r
            if temp == 1.0
            else (lg / temp).log_softmax(dim=-1).gather(-1, targets[:, None]).squeeze(-1)
        )
        ((lp_tp_r + 0.3 * lp_t1_r) * grad_t).sum().backward()

        hc = h0.clone().requires_grad_(True)
        lp_tp_c, lp_t1_c = inkling2_patches.chunked_lm_head_completion_logprobs(
            hc, targets, lm_head, logit_softcap=softcap, temperature=temp, chunk_size=chunk_size
        )
        assert lp_tp_c._base is None and lp_t1_c._base is None
        ((lp_tp_c + 0.3 * lp_t1_c) * grad_t).sum().backward()

        assert torch.allclose(lp_t1_c, lp_t1_r, atol=1e-5, rtol=1e-5)
        assert torch.allclose(lp_tp_c, lp_tp_r, atol=1e-5, rtol=1e-5)
        assert torch.allclose(hc.grad, hr.grad, atol=1e-5, rtol=1e-5)


def test_recompute_inkling2_non_persistent_buffers_fp32():
    import torch
    import torch.nn as nn

    class _AxialRoPE(nn.Module):
        def __init__(self, theta: float, head_dim: int):
            super().__init__()
            self.config = types.SimpleNamespace(
                head_dim=head_dim, rope_parameters={"rope_theta": theta}
            )
            self.attention_scaling = 0.0
            self.inv_freq = nn.Buffer(
                torch.empty(head_dim // 4, dtype=torch.float32), persistent=False
            )
            self.original_inv_freq = nn.Buffer(
                torch.empty(head_dim // 4, dtype=torch.float32), persistent=False
            )

        @staticmethod
        def compute_axial_rope_parameters(cfg, device=None):
            base = cfg.rope_parameters["rope_theta"]
            spatial_dim = cfg.head_dim // 2
            inv = 1.0 / (
                base ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / spatial_dim)
            )
            return inv.to(device), 1.0

    with torch.device("meta"):
        m = nn.Module()
        m.vision_tower = nn.Module()
        m.vision_tower.rotary_emb = _AxialRoPE(10000.0, 64)
    m.to_empty(device="cpu")
    m.vision_tower.rotary_emb.inv_freq.fill_(float("nan"))
    m.vision_tower.rotary_emb.original_inv_freq.fill_(float("nan"))

    cfg = types.SimpleNamespace(
        vision_config=types.SimpleNamespace(rope_parameters={"rope_theta": 10000.0})
    )
    recomputed = inkling2_patches.recompute_inkling2_non_persistent_buffers(
        m, cfg, device=torch.device("cpu")
    )
    assert "vision_tower.rotary_emb.inv_freq" in recomputed
    assert "vision_tower.rotary_emb.original_inv_freq" in recomputed
    expected = 1.0 / (10000.0 ** (torch.arange(0, 32, 2, dtype=torch.float32) / 32.0))
    assert m.vision_tower.rotary_emb.inv_freq.dtype == torch.float32
    assert torch.allclose(m.vision_tower.rotary_emb.inv_freq, expected, atol=1e-7)
    assert torch.allclose(m.vision_tower.rotary_emb.original_inv_freq, expected, atol=1e-7)


# ---------------------------------------------------------------------------
# 11. REAL 2-Rank CPU Gloo FSDP2 End-to-End Test:
#     Quantized NVFP4+MXFP8 Experts + Streaming Checkpoint Loader +
#     Root Chunked lm_head CE & Logprobs + Exact Single-Rank Grad Parity!
# ---------------------------------------------------------------------------

_FSDP2_TWO_RANK_SCRIPT = r"""
import json
import os
import sys
import types
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from nlop.node_lora import inkling2_patches as ip


class _MiniRouter(nn.Module):
    def __init__(self, hidden: int, num_experts: int, top_k: int):
        super().__init__()
        self.top_k = top_k
        self.weight = nn.Parameter(torch.empty(num_experts, hidden, dtype=torch.float32), requires_grad=False)
        self.register_buffer("e_score_correction_bias", torch.zeros(num_experts, dtype=torch.float32), persistent=True)

    def forward(self, x: torch.Tensor):
        logits = F.linear(x.float(), self.weight)
        scores = torch.sigmoid(logits)
        idx = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
        w = scores.gather(1, idx)
        w = w / (w.sum(dim=-1, keepdim=True) + 1e-20)
        return logits, w, idx


class _MiniAttnWithLoRA(nn.Module):
    def __init__(self, hidden: int, rank: int = 4):
        super().__init__()
        self.q_proj = nn.Module()
        self.q_proj.linear = nn.Linear(hidden, hidden, bias=False)
        self.q_proj.linear.weight.requires_grad_(False)
        self.q_proj.linear.lora_A = nn.Parameter(torch.empty(rank, hidden, dtype=torch.float32))
        self.q_proj.linear.lora_B = nn.Parameter(torch.empty(hidden, rank, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.q_proj.linear.weight
        base = F.linear(x, w)
        delta = F.linear(F.linear(x.float(), self.q_proj.linear.lora_A), self.q_proj.linear.lora_B).to(x.dtype)
        return base + delta


class _MiniSparseMoeBlock(nn.Module):
    def __init__(self, hidden: int, inter: int, num_experts: int, quant_mode: str):
        super().__init__()
        self.gate = _MiniRouter(hidden, num_experts, top_k=2)
        self.experts = ip.make_inkling2_quantized_frozen_experts(
            num_experts=num_experts,
            hidden_dim=hidden,
            intermediate_dim=inter,
            quant_mode=quant_mode,
            chunk_size=2,
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        b, s, d = h.shape
        flat = h.reshape(-1, d)
        _, rw, idx = self.gate(flat)
        return self.experts(flat, idx, rw).reshape(b, s, d)


class _MiniDecoderLayer(nn.Module):
    def __init__(self, hidden: int, inter: int, num_experts: int, layer_idx: int, quant_mode: str):
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = nn.Linear(hidden, hidden, bias=False)
        self.input_layernorm.weight.requires_grad_(False)
        self.self_attn = _MiniAttnWithLoRA(hidden)
        self.mlp = _MiniSparseMoeBlock(hidden, inter, num_experts, quant_mode)
        if layer_idx > 0:
            self.attention_input = nn.Module()
            self.attention_input.query = nn.Parameter(torch.empty(hidden, dtype=torch.float32), requires_grad=False)
        else:
            self.attention_input = None
        self.mlp_input = nn.Module()
        self.mlp_input.query = nn.Parameter(torch.empty(hidden, dtype=torch.float32), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.attention_input is not None:
            x = x + 0.01 * self.attention_input.query.to(x.dtype)
        h = x + 0.1 * self.self_attn(self.input_layernorm(x))
        h = h + 0.01 * self.mlp_input.query.to(h.dtype)
        moe = self.mlp(h)
        return h + 0.1 * moe


class _MiniVisionRoPE(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = types.SimpleNamespace(head_dim=16, rope_parameters={"rope_theta": 10000.0})
        self.attention_scaling = 1.0
        self.inv_freq = nn.Buffer(torch.empty(4, dtype=torch.float32), persistent=False)
        self.original_inv_freq = nn.Buffer(torch.empty(4, dtype=torch.float32), persistent=False)

    @staticmethod
    def compute_axial_rope_parameters(cfg, device=None):
        inv = 1.0 / (10000.0 ** (torch.arange(0, 8, 2, dtype=torch.float32) / 8.0))
        return inv.to(device), 1.0


class _MiniInnerModel(nn.Module):
    def __init__(self, hidden: int, inter: int, num_experts: int, padded_vocab: int):
        super().__init__()
        self.language_model = nn.Module()
        self.language_model.embed_tokens = nn.Embedding(padded_vocab, hidden)
        self.language_model.embed_tokens.weight.requires_grad_(False)
        self.language_model.layers = nn.ModuleList(
            [
                _MiniDecoderLayer(hidden, inter, num_experts, 0, "nvfp4"),
                _MiniDecoderLayer(hidden, inter, num_experts, 1, "mxfp8"),
            ]
        )
        self.language_model.final_input = nn.Module()
        self.language_model.final_input.query = nn.Parameter(
            torch.empty(hidden, dtype=torch.float32), requires_grad=False
        )
        self.vision_tower = nn.Module()
        vlayer = nn.Module()
        vlayer.layernorm_before = nn.Linear(16, 16, bias=False)
        vlayer.layernorm_before.weight.requires_grad_(False)
        self.vision_tower.layers = nn.ModuleList([vlayer])
        self.vision_tower.rotary_emb = _MiniVisionRoPE()

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache=False):
        h = self.language_model.embed_tokens(input_ids).bfloat16()
        for layer in self.language_model.layers:
            h = layer(h)
        h = h + 0.01 * self.language_model.final_input.query.to(h.dtype)
        return types.SimpleNamespace(last_hidden_state=h)


class _MiniInkling2Model(nn.Module):
    def __init__(self, hidden: int = 64, inter: int = 32, num_experts: int = 4, padded_vocab: int = 80, unpadded_vocab: int = 64):
        super().__init__()
        self.config = types.SimpleNamespace(
            model_type="inkling2",
            text_config=types.SimpleNamespace(
                model_type="inkling2_text",
                hidden_size=hidden,
                moe_intermediate_size=inter,
                n_routed_experts=num_experts,
                vocab_size=padded_vocab,
                unpadded_vocab_size=unpadded_vocab,
                final_logit_softcapping=30.0,
            ),
            vision_config=types.SimpleNamespace(rope_parameters={"rope_theta": 10000.0}),
        )
        self.model = _MiniInnerModel(hidden, inter, num_experts, padded_vocab)
        self.lm_head = nn.Linear(hidden, unpadded_vocab, bias=False)
        self.lm_head.weight.requires_grad_(False)
        self.logit_softcap = types.SimpleNamespace(softcap=30.0)

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache=False, logits_to_keep=0):
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=use_cache)
        h = out.last_hidden_state
        if isinstance(logits_to_keep, int) and logits_to_keep > 0:
            h = h[:, -logits_to_keep:, :]
        logits = torch.tanh(self.lm_head(h).float() / 30.0) * 30.0
        return types.SimpleNamespace(logits=logits)


def _write_synthetic_checkpoint(ckpt_dir: Path):
    g = torch.Generator().manual_seed(31415)
    hidden, inter, num_e, pad_v = 64, 32, 4, 80
    shard1 = {
        "model.llm.embed.weight": (torch.randn(pad_v, hidden, generator=g) * 0.2).bfloat16(),
        "model.llm.unembed.weight": (torch.randn(pad_v, hidden, generator=g) * 0.2).bfloat16(),
        "model.llm.attn_res.attn_queries.0": torch.randn(hidden, generator=g) * 0.1,
        "model.llm.attn_res.mlp_queries.0": torch.randn(hidden, generator=g) * 0.1,
        "model.llm.attn_res.mlp_queries.1": torch.randn(hidden, generator=g) * 0.1,
        "model.llm.attn_res.output_query": torch.randn(hidden, generator=g) * 0.1,
        "model.llm.layers.0.attn_norm.weight": (torch.randn(hidden, hidden, generator=g) * 0.1).bfloat16(),
        "model.llm.layers.0.attn.wq_du.weight": (torch.randn(hidden, hidden, generator=g) * 0.1).bfloat16(),
        "model.llm.layers.0.mlp.gate.weight": torch.randn(num_e, hidden, generator=g) * 0.2,
        "model.llm.layers.0.mlp.gate.bias": torch.randn(num_e, generator=g) * 0.05,
        "model.llm.layers.0.mlp.experts.w13_weight": torch.randint(0, 256, (num_e, 2 * inter, hidden // 2), generator=g, dtype=torch.uint8),
        "model.llm.layers.0.mlp.experts.w13_weight_scale": (torch.rand(num_e, 2 * inter, hidden // 16, generator=g) * 2.0 + 0.25).to(torch.float8_e4m3fn),
        "model.llm.layers.0.mlp.experts.w13_weight_amax": torch.rand(num_e, generator=g) * 4.0 + 1.0,
        "model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator": torch.tensor([2688.0], dtype=torch.float32),
        "model.llm.layers.0.mlp.experts.w2_weight": torch.randint(0, 256, (num_e, hidden, inter // 2), generator=g, dtype=torch.uint8),
        "model.llm.layers.0.mlp.experts.w2_weight_scale": (torch.rand(num_e, hidden, inter // 16, generator=g) * 2.0 + 0.25).to(torch.float8_e4m3fn),
        "model.llm.layers.0.mlp.experts.w2_weight_amax": torch.rand(num_e, generator=g) * 4.0 + 1.0,
        "model.llm.layers.0.mlp.experts.w2_weight_outer_scale_denominator": torch.tensor([2688.0], dtype=torch.float32),
    }
    shard2 = {
        "model.llm.layers.1.attn_norm.weight": (torch.randn(hidden, hidden, generator=g) * 0.1).bfloat16(),
        "model.llm.layers.1.attn.wq_du.weight": (torch.randn(hidden, hidden, generator=g) * 0.1).bfloat16(),
        "model.llm.layers.1.mlp.gate.weight": torch.randn(num_e, hidden, generator=g) * 0.2,
        "model.llm.layers.1.mlp.gate.bias": torch.randn(num_e, generator=g) * 0.05,
        "model.llm.layers.1.mlp.experts.w13_weight": (torch.randn(num_e, 2 * inter, hidden, generator=g) * 0.5).to(torch.float8_e4m3fn),
        "model.llm.layers.1.mlp.experts.w13_weight_scale": torch.randint(123, 130, (num_e, 2 * inter, hidden // 32), generator=g, dtype=torch.uint8),
        "model.llm.layers.1.mlp.experts.w2_weight": (torch.randn(num_e, hidden, inter, generator=g) * 0.5).to(torch.float8_e4m3fn),
        "model.llm.layers.1.mlp.experts.w2_weight_scale": torch.randint(123, 130, (num_e, hidden, inter // 32), generator=g, dtype=torch.uint8),
        "model.visual.backbone.layers.0.ln_1.weight": (torch.randn(16, 16, generator=g) * 0.1).bfloat16(),
    }
    mtp_shard = {"mtp.layers.0.proj.weight": torch.zeros(4, 4, dtype=torch.float32)}
    save_file(shard1, str(ckpt_dir / "model-00001-of-00002.safetensors"))
    save_file(shard2, str(ckpt_dir / "model-00002-of-00002.safetensors"))
    save_file(mtp_shard, str(ckpt_dir / "mtp.safetensors"))
    wm = {}
    for k in shard1:
        wm[k] = "model-00001-of-00002.safetensors"
    for k in shard2:
        wm[k] = "model-00002-of-00002.safetensors"
    for k in mtp_shard:
        wm[k] = "mtp.safetensors"
    (ckpt_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))


def _init_deterministic_lora(model: nn.Module):
    g = torch.Generator().manual_seed(777)
    for name, p in model.named_parameters():
        if ".lora_" not in name:
            continue
        full = torch.randn(tuple(p.shape), generator=g, dtype=torch.float32) * 0.05
        with torch.no_grad():
            if hasattr(p, "to_local"):
                from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
                lshape, goff = compute_local_shape_and_global_offset(tuple(p.shape), p.device_mesh, p.placements)
                sl = tuple(slice(o, o + s) for o, s in zip(goff, lshape))
                p.to_local().copy_(full[sl])
            else:
                p.copy_(full)


def _worker(rank: int, world_size: int, ckpt_dir: str, ref_out_path: str, port: int):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        mesh = init_device_mesh("cpu", (world_size,))
        mp_policy = MixedPrecisionPolicy(param_dtype=None, reduce_dtype=torch.float32)

        with torch.device("meta"):
            model = _MiniInkling2Model()
            for name, p in model.named_parameters():
                if ".lora_" not in name:
                    if p.dtype not in (torch.uint8, torch.float8_e4m3fn) and not any(
                        m in name for m in ("mlp.gate.weight", "query", "amax")
                    ):
                        p.data = p.data.to(torch.bfloat16)

        ip.install_inkling2_chunked_lm_head(model)
        for layer in model.model.language_model.layers:
            fully_shard(layer.mlp, mesh=mesh, mp_policy=mp_policy, reshard_after_forward=True)
            fully_shard(layer, mesh=mesh, mp_policy=mp_policy, reshard_after_forward=True)
        for vblock in model.model.vision_tower.layers:
            fully_shard(vblock, mesh=mesh, mp_policy=mp_policy, reshard_after_forward=True)
        fully_shard(model, mesh=mesh, mp_policy=mp_policy, reshard_after_forward=True)

        model.to_empty(device="cpu")
        stats = ip.load_inkling2_quantized_checkpoint_into_fsdp2(
            model, ckpt_dir, device=torch.device("cpu"), config=model.config, rank=rank
        )
        assert stats["mtp_keys_skipped"] == 1
        assert stats["packed_quantized_tensors_loaded"] == 8
        assert any("vision_tower.rotary_emb.inv_freq" in b for b in stats["recomputed_buffers"])
        _init_deterministic_lora(model)

        # 1. Chunked CE loss forward + backward across FSDP2 post_forward -> pre_backward!
        input_ids = torch.tensor([[1, 5, 9, 12, 18, 22, 31, 40, 50, 60]], dtype=torch.long)
        labels = input_ids.clone()
        labels[:, :4] = -100
        loss = ip.chunked_lm_head_ce_loss_for_model(
            model, {"input_ids": input_ids, "labels": labels}, prompt_tokens=4, chunk_size=3
        )
        loss.backward()

        # Gather LoRA grads across ranks to compare against single-rank reference
        ref = torch.load(ref_out_path, weights_only=True)
        assert abs(loss.item() - ref["ce_loss"]) < 1e-4, f"{loss.item()} vs {ref['ce_loss']}"
        for name, p in model.named_parameters():
            if ".lora_" not in name:
                continue
            assert p.grad is not None, f"Missing grad for {name}"
            full_g = p.grad.full_tensor() if hasattr(p.grad, "full_tensor") else p.grad
            assert torch.allclose(full_g, ref["ce_grads"][name], atol=1e-4, rtol=1e-4), (
                f"Grad mismatch for {name}: max_diff={(full_g - ref['ce_grads'][name]).abs().max()}"
            )

        # 2. Chunked completion logprobs forward + backward at T=0.7!
        model.zero_grad()
        prompt = {
            "batch": {
                "input_ids": input_ids[:, :4].clone(),
                "attention_mask": torch.ones((1, 4), dtype=torch.long),
            }
        }
        comp_tokens = input_ids[0, 4:].tolist()
        lp_temp, lp_t1 = ip.chunked_completion_logprobs_fast(
            model,
            prompt,
            comp_tokens,
            temperature=0.7,
            device_transfer=lambda b: b,
            chunk_size=2,
        )
        (lp_temp.sum() + 0.5 * lp_t1.sum()).backward()
        assert torch.allclose(lp_temp.detach(), ref["lp_temp"], atol=1e-4, rtol=1e-4)
        assert torch.allclose(lp_t1.detach(), ref["lp_t1"], atol=1e-4, rtol=1e-4)
        for name, p in model.named_parameters():
            if ".lora_" not in name:
                continue
            full_g = p.grad.full_tensor() if hasattr(p.grad, "full_tensor") else p.grad
            assert torch.allclose(full_g, ref["lp_grads"][name], atol=1e-4, rtol=1e-4), (
                f"LP grad mismatch for {name}"
            )

        # 3. Unchunked forward outside context still works (e.g. logits_to_keep=1 parity)
        with torch.no_grad():
            out_direct = model(input_ids=input_ids, logits_to_keep=1)
        assert tuple(out_direct.logits.shape) == (1, 1, 64)
    finally:
        dist.destroy_process_group()


def main():
    work_dir = Path(sys.argv[1])
    port = int(sys.argv[2])
    ckpt_dir = work_dir / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _write_synthetic_checkpoint(ckpt_dir)

    # Single-rank unsharded reference
    ref_model = _MiniInkling2Model()
    for name, p in ref_model.named_parameters():
        if ".lora_" not in name:
            if p.dtype not in (torch.uint8, torch.float8_e4m3fn) and not any(
                m in name for m in ("mlp.gate.weight", "query", "amax")
            ):
                p.data = p.data.to(torch.bfloat16)
    ip.load_inkling2_quantized_checkpoint_into_fsdp2(
        ref_model, ckpt_dir, device=torch.device("cpu"), config=ref_model.config, rank=0
    )
    _init_deterministic_lora(ref_model)

    input_ids = torch.tensor([[1, 5, 9, 12, 18, 22, 31, 40, 50, 60]], dtype=torch.long)
    labels = input_ids.clone()
    labels[:, :4] = -100
    out = ref_model(input_ids=input_ids)
    ce_loss = F.cross_entropy(out.logits[:, 3:-1, :].reshape(-1, 64), labels[:, 4:].reshape(-1))
    ce_loss.backward()
    ce_grads = {n: p.grad.detach().clone() for n, p in ref_model.named_parameters() if ".lora_" in n}

    ref_model.zero_grad()
    comp_tokens = input_ids[0, 4:].tolist()
    out2 = ref_model(input_ids=input_ids[:, :-1])
    comp_logits = out2.logits[0, -len(comp_tokens):, :]
    tgt = torch.tensor(comp_tokens, dtype=torch.long)
    lp_t1 = comp_logits.log_softmax(dim=-1).gather(-1, tgt[:, None]).squeeze(-1)
    lp_temp = (comp_logits / 0.7).log_softmax(dim=-1).gather(-1, tgt[:, None]).squeeze(-1)
    (lp_temp.sum() + 0.5 * lp_t1.sum()).backward()
    lp_grads = {n: p.grad.detach().clone() for n, p in ref_model.named_parameters() if ".lora_" in n}

    ref_path = work_dir / "ref.pt"
    torch.save(
        {
            "ce_loss": ce_loss.item(),
            "ce_grads": ce_grads,
            "lp_temp": lp_temp.detach(),
            "lp_t1": lp_t1.detach(),
            "lp_grads": lp_grads,
        },
        ref_path,
    )

    mp.spawn(_worker, args=(2, str(ckpt_dir), str(ref_path), port), nprocs=2, join=True)
    print("FSDP2_TWO_RANK_INKLING2_OK")


if __name__ == "__main__":
    main()
"""


def test_fsdp2_two_rank_quantized_experts_streaming_loader_and_chunked_lm_head(tmp_path):
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    script_path = tmp_path / "run_fsdp2_inkling2.py"
    script_path.write_text(_FSDP2_TWO_RANK_SCRIPT, encoding="utf-8")
    env = dict(os.environ)
    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = f"{repo_src}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else repo_src

    res = subprocess.run(
        [sys.executable, str(script_path), str(tmp_path), str(port)],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "FSDP2_TWO_RANK_INKLING2_OK" in res.stdout


def test_should_use_chunked_lm_head_and_inkling_raw_text_helpers():
    base_ink = types.SimpleNamespace(
        model=object(),
        lm_head=types.SimpleNamespace(out_features=200058),
        config=types.SimpleNamespace(model_type="inkling2"),
    )
    assert inkling2_patches.should_use_chunked_lm_head(base_ink) is True

    base_softcap = types.SimpleNamespace(
        model=object(),
        lm_head=types.SimpleNamespace(out_features=32000),
        config=types.SimpleNamespace(model_type="other", final_logit_softcapping=30.0),
    )
    assert inkling2_patches.should_use_chunked_lm_head(base_softcap) is True

    base_large_vocab = types.SimpleNamespace(
        model=object(),
        lm_head=types.SimpleNamespace(out_features=160000),
        config=types.SimpleNamespace(model_type="other"),
    )
    assert inkling2_patches.should_use_chunked_lm_head(base_large_vocab) is True

    base_small = types.SimpleNamespace(
        model=object(),
        lm_head=types.SimpleNamespace(out_features=32000),
        config=types.SimpleNamespace(model_type="qwen3_5"),
    )
    assert inkling2_patches.should_use_chunked_lm_head(base_small) is False

    # _extract_choice_raw_text preserves Inkling markers when reasoning_content appears
    choice = {"message": {"reasoning_content": "plan", "content": "x = 1"}}
    raw = vllm_rust_client._extract_choice_raw_text(choice, is_inkling=True)
    assert raw == "<|content_thinking|>plan<|content_text|>x = 1"
    parsed = INKLING2_ADAPTER.parse_thinking_trace(raw, prefilled_open=False, finish_reason="stop")
    assert parsed.thinking_text == "plan"
    assert parsed.code == "x = 1"
    assert parsed.truncated_in_thinking is False

    # prefilled_text=True mode (reasoning_effort=0.0 direct generation)
    parsed_direct = INKLING2_ADAPTER.parse_thinking_trace(
        "```python\nprint(42)\n```<|content_model_end_sampling|>",
        prefilled_open=False,
        prefilled_text=True,
        finish_reason="stop",
    )
    assert parsed_direct.thinking_text == ""
    assert parsed_direct.code == "print(42)"
    assert parsed_direct.ended_cleanly is True


def test_fsdp_sft_completion_only_ce_loss_uses_chunked_lm_head_with_softcap():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(55)
    vocab, hidden = 113, 24

    class _Inner(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(vocab, hidden)
            self.proj = nn.Linear(hidden, hidden)

        def forward(self, input_ids, attention_mask=None, use_cache=False):
            return types.SimpleNamespace(last_hidden_state=self.proj(self.emb(input_ids)))

    class _MiniLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(
                model_type="inkling2",
                text_config=types.SimpleNamespace(
                    model_type="inkling2_text",
                    final_logit_softcapping=30.0,
                    unpadded_vocab_size=vocab,
                ),
            )
            self.model = _Inner()
            self.lm_head = nn.Linear(hidden, vocab, bias=False)
            self.lm_head.weight.requires_grad_(False)
            self.logit_softcap = types.SimpleNamespace(softcap=30.0)

        def forward(self, input_ids, attention_mask=None, use_cache=False, logits_to_keep=0):
            h = self.model(
                input_ids, attention_mask=attention_mask, use_cache=use_cache
            ).last_hidden_state
            if isinstance(logits_to_keep, int) and logits_to_keep > 0:
                h = h[:, -logits_to_keep:, :]
            logits = torch.tanh(self.lm_head(h).float() / 30.0) * 30.0
            return types.SimpleNamespace(logits=logits)

    m = _MiniLM()
    # Keep embed/linear trainable to verify gradients match unchunked reference
    input_ids = torch.randint(0, vocab, (1, 15))
    labels = input_ids.clone()
    labels[:, :5] = -100
    batch = {"input_ids": input_ids, "labels": labels}

    # Unchunked reference
    out = m(input_ids=input_ids)
    loss_ref = F.cross_entropy(out.logits[:, 4:-1, :].reshape(-1, vocab), labels[:, 5:].reshape(-1))
    loss_ref.backward()
    grads_ref = {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.requires_grad}

    # Chunked via fsdp_sft.completion_only_ce_loss_fsdp
    m.zero_grad()
    loss_chk = fsdp_sft.completion_only_ce_loss_fsdp(
        m,
        batch,
        prompt_tokens=5,
        device=torch.device("cpu"),
        completion_only_logits=True,
        chunked_lm_head=True,
        lm_head_chunk_size=3,
    )
    loss_chk.backward()
    assert torch.allclose(loss_chk, loss_ref, atol=1e-5, rtol=1e-5)
    for n, p in m.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.allclose(p.grad, grads_ref[n], atol=1e-5, rtol=1e-5)

    # Unmasked prompt token still fails closed even when chunked_lm_head=True!
    bad_labels = labels.clone()
    bad_labels[0, 2] = 7
    with pytest.raises(ValueError, match="-100"):
        fsdp_sft.completion_only_ce_loss_fsdp(
            m,
            {"input_ids": input_ids, "labels": bad_labels},
            prompt_tokens=5,
            device=torch.device("cpu"),
            completion_only_logits=True,
            chunked_lm_head=True,
            lm_head_chunk_size=3,
        )


def test_grpo_inkling2_prompt_alignment_and_resume_lora_target_inference():
    """Regression: Inkling2 GRPO prompt never appends direct-text prefix & resume preserves attn7/qv."""

    class _FakeInklingProc:
        def apply_chat_template(
            self,
            messages,
            *,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=None,
            **kwargs,
        ):
            assert tokenize is False
            effort_map = {"none": 0.0, "low": 0.2, "high": 0.9}
            num = (
                effort_map[reasoning_effort]
                if isinstance(reasoning_effort, str)
                else float(0.9 if reasoning_effort is None else reasoning_effort)
            )
            eff_str = "0" if num == 0.0 else f"{num:g}"
            return (
                f"<|message_system|><|content_text|>Thinking effort level: {eff_str}"
                "<|end_message|><|message_user|><|content_text|>Solve<|end_message|>"
            )

    class _FakeGlmProc:
        def apply_chat_template(self, messages, **kwargs):
            return "[gMASK]<sop><|user|>\nSolve<|assistant|>\n<think>\n"

    inkling_fam = get_model_family("inkling2")
    proc = _FakeInklingProc()
    for effort, enable_thinking, expected_eff in (
        ("low", None, "0.2"),
        ("0.2", None, "0.2"),
        ("none", None, "0"),
        ("0", None, "0"),
        ("low", False, "0"),
        ("none", True, "0.2"),
    ):
        prompt, pre_open, pre_text = fsdp_grpo._render_node_grpo_prompt_and_flags(
            inkling_fam,
            proc,
            "Solve",
            reasoning_effort=effort,
            enable_thinking=enable_thinking,
        )
        assert f"Thinking effort level: {expected_eff}<|end_message|>" in prompt
        assert prompt.endswith("<|end_message|>")
        assert "<|message_model|><|content_text|>" not in prompt
        assert pre_open is False
        assert pre_text is False

    glm_fam = get_model_family("glm5_next")
    glm_prompt, glm_open, glm_text = fsdp_grpo._render_node_grpo_prompt_and_flags(
        glm_fam,
        _FakeGlmProc(),
        "Solve",
        reasoning_effort="low",
        enable_thinking=None,
    )
    assert glm_prompt.rstrip().endswith("<think>")
    assert glm_open is True
    assert glm_text is False

    # Resume & init-adapter LoRA preset inference across attn7, attn5, and inkling-qv
    assert (
        inkling2_patches.infer_inkling2_lora_preset_from_targets(
            ["model.language_model.layers.0.self_attn.relative_position_bias.linear"]
        )
        == "inkling-attn7"
    )
    assert (
        inkling2_patches.infer_inkling2_lora_preset_from_targets(
            [
                "model.language_model.layers.0.self_attn.q_proj.linear",
                "model.language_model.layers.0.self_attn.v_proj.linear",
            ]
        )
        == "inkling-qv"
    )
    assert (
        inkling2_patches.infer_inkling2_lora_preset_from_targets(
            [
                "model.language_model.layers.0.self_attn.q_proj.linear",
                "model.language_model.layers.0.self_attn.k_proj.linear",
                "model.language_model.layers.0.self_attn.o_proj.gate_proj",
            ]
        )
        is None
    )

    resumed_attn7 = {
        "identity": {
            "lora_targets": [
                "model.language_model.layers.0.self_attn.q_proj.linear",
                "model.language_model.layers.0.self_attn.sink_proj",
            ]
        }
    }
    resumed_qv = {
        "identity": {
            "lora_targets": [
                "model.language_model.layers.0.self_attn.q_proj.linear",
                "model.language_model.layers.0.self_attn.v_proj.linear",
            ]
        }
    }
    assert (
        fsdp_grpo._resolve_resume_lora_targets(
            "auto", family_name="inkling2", resumed_meta=resumed_attn7
        )
        == "inkling-attn7"
    )
    assert (
        fsdp_grpo._resolve_resume_lora_targets(
            "auto", family_name="inkling2", resumed_meta=resumed_qv
        )
        == "inkling-qv"
    )
    assert (
        fsdp_grpo._resolve_resume_lora_targets(
            "inkling-attn", family_name="inkling2", resumed_meta=resumed_attn7
        )
        == "inkling-attn"
    )
    assert (
        fsdp_loader._infer_inkling2_lora_preset_from_init_cfg(
            {"target_modules": ["q_proj.linear", "v_proj.linear"]}
        )
        == "inkling-qv"
    )


def test_fsdp_grpo_get_encoded_prompt_metadata_and_text_only_vision_rejection(
    tmp_path, monkeypatch
):
    """Verify AutoTokenizer fallback, metadata propagation, and text-only image-row rejection."""
    import torch
    import torch.distributed as dist
    import torch.nn as nn
    import transformers

    tokenizer_calls: list[str] = []
    captured_candidates: list[RewardCandidate] = []

    class _FakeTokenizer:
        def apply_chat_template(
            self,
            messages,
            *,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=None,
            **kwargs,
        ):
            assert tokenize is False
            return (
                "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>"
                f"<|message_user|><|content_text|>{messages[0]['content']}<|end_message|>"
            )

        def __call__(self, *, text, return_tensors="pt", padding=False, truncation=False):
            return {
                "input_ids": torch.tensor([[10, 11, 12]], dtype=torch.long),
                "attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.long),
            }

    class _RecordingRewardBackend:
        def score_batch(self, items, **_kwargs):
            cands = list(items)
            captured_candidates.extend(cands)
            return RewardBatchResult(
                request_id="req-meta",
                request_sha256="a" * 64,
                results=tuple(
                    RewardCandidateResult(
                        candidate_id=c.candidate_id,
                        reward=1.0,
                        passed=True,
                        status="ok",
                        metrics={"exact_match": 1.0},
                    )
                    for c in cands
                ),
                controls_passed=True,
                evaluator_identity="b" * 64,
                provenance={"evaluator_identity": "b" * 64},
            )

        def close(self) -> None:
            return None

    class _FakeVLLMClient:
        def __init__(self, cfg) -> None:
            self.cfg = cfg

        def wait_ready(self, timeout_s=600.0):
            return {"models": ["test-inkling2-text"]}

        def unload_lora_adapter(self, name: str) -> None:
            return None

        def load_lora_adapter(self, name: str, path: Path, load_inplace: bool = False) -> None:
            return None

        def generate_batch(self, tasks_req, **kwargs):
            group_size = int(kwargs.get("group_size", 2))
            return {
                "elapsed_seconds": 0.1,
                "throughput_tok_per_s": 100.0,
                "tasks": [
                    {
                        "task_id": t["task_id"],
                        "candidates": [
                            {
                                "candidate_id": f"{t['task_id']}_c{idx}",
                                "raw_text": (
                                    "<|message_model|><|content_thinking|>plan"
                                    "<|content_text|>42<|content_model_end_sampling|>"
                                ),
                                "finish_reason": "stop",
                                "truncated": False,
                                "token_ids": [101, 102],
                                "old_logprobs": [-0.1, -0.2],
                                "token_count": 2,
                            }
                            for idx in range(group_size)
                        ],
                    }
                    for t in tasks_req
                ],
            }

    class _TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.lora_A = nn.Parameter(torch.zeros(2, 2))

    model_dir = tmp_path / "text_only_model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": "inkling2_text"}), encoding="utf-8"
    )

    def _fake_from_pretrained_cfg(model_id, **kwargs):
        # Text-only config intentionally lacks vision_config
        return types.SimpleNamespace(
            model_type="inkling2_text",
            hidden_size=32,
            n_routed_experts=4,
            num_experts_per_tok=2,
            num_hidden_layers=2,
        )

    def _failing_processor(model_id, **kwargs):
        raise OSError("No image processor for text-only model")

    def _fake_tokenizer(model_id, **kwargs):
        tokenizer_calls.append(str(model_id))
        return _FakeTokenizer()

    monkeypatch.setattr(
        transformers.AutoConfig, "from_pretrained", staticmethod(_fake_from_pretrained_cfg)
    )
    monkeypatch.setattr(
        transformers.AutoProcessor, "from_pretrained", staticmethod(_failing_processor)
    )
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", staticmethod(_fake_tokenizer)
    )
    monkeypatch.setattr(
        fsdp_grpo, "_init_distributed", lambda: (0, 0, 1, torch.device("cpu"), None, False)
    )
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda _dev=None: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _dev=None: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _dev=None: None)
    monkeypatch.setattr(dist, "all_reduce", lambda *_a, **_kw: None)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)

    tiny = _TinyModel()
    fake_loader_spec = types.SimpleNamespace(
        use_chunked_lm_head=False,
        export_vllm_adapter=lambda hf, vllm, overwrite=True: (
            Path(vllm).mkdir(parents=True, exist_ok=True) or {"format": "stub"}
        ),
        verify_vllm_adapter=lambda vllm, expected_hf_dir=None: {"verified": True},
    )
    monkeypatch.setattr(
        fsdp_grpo,
        "build_fsdp2_lora_model",
        lambda *_a, **_kw: {
            "model": tiny,
            "trainable": {"lora_A": tiny.lora_A},
            "target_modules": ["q_proj.linear"],
            "loader_spec": fake_loader_spec,
            "lora_rank": 2,
            "lora_alpha": 4,
            "attn_implementation": "eager",
            "vision_attn_implementation": None,
            "kda_patched": False,
            "load_stats": {},
        },
    )

    def _fake_gather(model, dst, **_kw):
        dst_p = Path(dst)
        dst_p.mkdir(parents=True, exist_ok=True)
        return dst_p

    monkeypatch.setattr(fsdp_grpo, "gather_and_save_peft_adapter", _fake_gather)
    monkeypatch.setattr(
        fsdp_grpo,
        "save_fsdp_grpo_checkpoint",
        lambda path, **_kw: (
            Path(path),
            {
                "path": str(path),
                "step": 1,
                "policy_version": 0,
            },
        ),
    )
    monkeypatch.setattr(fsdp_grpo, "VLLMRustClient", _FakeVLLMClient)
    monkeypatch.setattr(fsdp_grpo, "build_reward_backend", lambda _ns: _RecordingRewardBackend())

    # 1. Text-only curriculum propagates row["metadata"] plus ground_truth/tests/entry_point/dataset
    data_text = tmp_path / "data_text"
    data_text.mkdir()
    (data_text / "train.jsonl").write_text(
        json.dumps(
            {
                "id": "task_meta_1",
                "split": "train",
                "prompt": "Implement add(a, b)",
                "ground_truth": "3",
                "tests": ["assert add(1, 2) == 3"],
                "entry_point": "add",
                "dataset": "code_unit",
                "metadata": {"source_tag": "unit", "dataset": "override_kept"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out_text = tmp_path / "out_text"
    args_text = fsdp_grpo.arguments(
        [
            "--model",
            str(model_dir),
            "--model-family",
            "inkling2",
            "--data-dir",
            str(data_text),
            "--output-dir",
            str(out_text),
            "--steps",
            "1",
            "--batch-tasks",
            "1",
            "--group-size",
            "2",
            "--kl-coef",
            "0.0",
            "--r3-mode",
            "off",
        ]
    )
    summary = fsdp_grpo.experiment(args_text)
    assert summary["status"] == "passed"
    assert tokenizer_calls == [str(model_dir)]
    assert len(captured_candidates) == 2
    for cand in captured_candidates:
        assert cand.metadata == {
            "source_tag": "unit",
            "dataset": "override_kept",
            "ground_truth": "3",
            "tests": ["assert add(1, 2) == 3"],
            "entry_point": "add",
        }

    # 2. Image row on config lacking vision_config MUST fail closed
    data_img = tmp_path / "data_img"
    data_img.mkdir()
    (data_img / "train.jsonl").write_text(
        json.dumps(
            {
                "id": "task_img_1",
                "split": "train",
                "prompt": "Describe image",
                "image": "sample.png",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    args_img = fsdp_grpo.arguments(
        [
            "--model",
            str(model_dir),
            "--model-family",
            "inkling2",
            "--data-dir",
            str(data_img),
            "--output-dir",
            str(tmp_path / "out_img"),
            "--steps",
            "1",
            "--batch-tasks",
            "1",
            "--group-size",
            "2",
            "--kl-coef",
            "0.0",
            "--r3-mode",
            "off",
        ]
    )
    with pytest.raises(ValueError, match="has no vision_config"):
        fsdp_grpo.experiment(args_img)


def test_parse_inkling2_quant_layers_and_adapter_pair_validation(tmp_path):
    """Parse NVFP4/MXFP8 layer splits from hf_quant_config.json and reject unpaired/bad LoRA."""
    ckpt_mxfp8 = tmp_path / "all_mxfp8"
    ckpt_mxfp8.mkdir()
    (ckpt_mxfp8 / "hf_quant_config.json").write_text(
        json.dumps(
            {
                "quant_method": "inkling2",
                "model": {
                    "parameter_groups": [
                        {
                            "compute_dtype": "mxfp8",
                            "tensors": [
                                "model.llm.layers.0.mlp.experts.w13_weight",
                                "model.llm.layers.0.mlp.experts.w2_weight",
                                "model.llm.layers.1.mlp.experts.w13_weight",
                                "model.llm.layers.2.mlp.experts.w2_weight",
                            ],
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    assert inkling2_patches.parse_inkling2_quant_layers(ckpt_mxfp8) == ((), (0, 1, 2))

    ckpt_hybrid = tmp_path / "hybrid"
    ckpt_hybrid.mkdir()
    (ckpt_hybrid / "hf_quant_config.json").write_text(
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
    assert inkling2_patches.parse_inkling2_quant_layers(ckpt_hybrid) == ((0,), (1,))

    ckpt_overlap = tmp_path / "overlap"
    ckpt_overlap.mkdir()
    (ckpt_overlap / "hf_quant_config.json").write_text(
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
                            "tensors": ["model.llm.layers.0.mlp.experts.w2_weight"],
                        },
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="overlapping NVFP4 and MXFP8"):
        inkling2_patches.parse_inkling2_quant_layers(ckpt_overlap)

    # Unpaired lora_A without lora_B must fail closed on export!
    unpaired_dir = tmp_path / "hf_unpaired"
    unpaired_dir.mkdir()
    unpaired_raw = _make_f32_safetensors(
        {
            "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear.lora_A.weight": (
                [2, 4],
                [1.0] * 8,
            )
        }
    )
    (unpaired_dir / "adapter_model.safetensors").write_bytes(unpaired_raw)
    (unpaired_dir / "adapter_config.json").write_text(
        json.dumps({"r": 2, "lora_alpha": 4, "target_modules": ["q_proj.linear"]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Incomplete Inkling2 LoRA pair"):
        inkling2_patches.export_inkling2_vllm_adapter(unpaired_dir, tmp_path / "v_unpaired")

    # Rank mismatch between lora_A [2, 4] and lora_B [4, 3] must fail closed!
    bad_rank_dir = tmp_path / "hf_bad_rank"
    bad_rank_dir.mkdir()
    bad_rank_raw = _make_f32_safetensors(
        {
            "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear.lora_A.weight": (
                [2, 4],
                [1.0] * 8,
            ),
            "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear.lora_B.weight": (
                [4, 3],
                [1.0] * 12,
            ),
        }
    )
    (bad_rank_dir / "adapter_model.safetensors").write_bytes(bad_rank_raw)
    (bad_rank_dir / "adapter_config.json").write_text(
        json.dumps({"r": 2, "lora_alpha": 4, "target_modules": ["q_proj.linear"]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="LoRA rank mismatch"):
        inkling2_patches.export_inkling2_vllm_adapter(bad_rank_dir, tmp_path / "v_bad_rank")

    # Quantized expert target in adapter_config.json must fail closed!
    bad_cfg_dir = tmp_path / "hf_bad_cfg"
    bad_cfg_dir.mkdir()
    valid_raw = _make_f32_safetensors(
        {
            "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear.lora_A.weight": (
                [2, 4],
                [1.0] * 8,
            ),
            "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear.lora_B.weight": (
                [4, 2],
                [1.0] * 8,
            ),
        }
    )
    (bad_cfg_dir / "adapter_model.safetensors").write_bytes(valid_raw)
    (bad_cfg_dir / "adapter_config.json").write_text(
        json.dumps(
            {"r": 2, "lora_alpha": 4, "target_modules": ["layers.0.mlp.experts.w13_weight"]}
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Quantized MoE expert key is forbidden"):
        inkling2_patches.export_inkling2_vllm_adapter(bad_cfg_dir, tmp_path / "v_bad_cfg")


def test_tiled_attention_edge_cases_masks_packed_rel_dist_cache_and_none():
    """Verify tiled attention on broadcast/2D masks, non-monotonic packed rel_dist, cache, and None."""
    import torch
    import torch.nn as nn

    torch.manual_seed(17)

    class _MiniRPB(nn.Module):
        def __init__(self, h, nh, d_rel, rel_ext):
            super().__init__()
            self.num_heads, self.rel_extent = nh, rel_ext
            self.linear = nn.Linear(h, nh * d_rel, bias=False)
            self.proj = nn.Parameter(torch.randn(d_rel, rel_ext) * 0.2)

        def norm(self, x, pos):
            return x

        def forward(self, h, rel_dist, pos):
            rs = self.linear(h).view(*h.shape[:-1], self.num_heads, -1)
            rs = self.norm(rs, pos)
            rl = (rs @ self.proj).transpose(1, 2)
            gi = rel_dist.clamp(0, self.rel_extent - 1).expand(*rl.shape[:2], -1, -1)
            pb = rl.gather(-1, gi)
            return pb.masked_fill((rel_dist < 0) | (rel_dist >= self.rel_extent), 0.0)

    class _MiniProj(nn.Module):
        def __init__(self, h, nh, hd):
            super().__init__()
            self.nh, self.hd = nh, hd
            self.linear = nn.Linear(h, nh * hd, bias=False)

        def forward(self, x, *args, **kwargs):
            b, seq_len, _ = x.shape
            return self.linear(x).view(b, seq_len, self.nh, self.hd).transpose(1, 2)

    class _MiniOProj(nn.Module):
        def __init__(self, h, nh, hd):
            super().__init__()
            self.gate_proj = nn.Linear(h, nh * hd, bias=False)
            self.linear = nn.Linear(nh * hd, h, bias=False)

        def forward(self, out, x):
            return self.linear(out * torch.sigmoid(self.gate_proj(x)))

    class Inkling2SlidingAttention(nn.Module):
        def __init__(self, h=16, nh=4, nkv=2, hd=4, d_rel=4, rel_ext=8, sw=4):
            super().__init__()
            self.layer_idx, self.is_sliding, self.sliding_window = 0, True, sw
            self.num_heads, self.num_key_value_heads, self.num_key_value_groups = (
                nh,
                nkv,
                nh // nkv,
            )
            self.head_dim, self.scaling, self.attention_dropout, self.is_causal = (
                hd,
                hd**-0.5,
                0.0,
                True,
            )
            self.q_proj = _MiniProj(h, nh, hd)
            self.k_proj = _MiniProj(h, nkv, hd)
            self.v_proj = _MiniProj(h, nkv, hd)
            self.o_proj = _MiniOProj(h, nh, hd)
            self.sink_proj = nn.Linear(h, nh, bias=False)
            self.relative_position_bias = _MiniRPB(h, nh, d_rel, rel_ext)

        def forward(
            self,
            hidden_states,
            attention_mask,
            relative_distance,
            conv_mask=None,
            cache=None,
            key_hidden_states=None,
            value_hidden_states=None,
            cache_offset=0,
            **kwargs,
        ):
            pos = kwargs["position_ids"]
            q = self.q_proj(hidden_states, pos)
            k = self.k_proj(hidden_states if key_hidden_states is None else key_hidden_states)
            v = self.v_proj(hidden_states if value_hidden_states is None else value_hidden_states)
            if cache is not None:
                k, v = cache.update(k, v, self.layer_idx + cache_offset, kwargs=kwargs)
            pb = self.relative_position_bias(hidden_states, relative_distance, pos)
            sinks = self.sink_proj(hidden_states).transpose(1, 2).unsqueeze(-1)
            k_rep = (
                k[:, :, None, :, :]
                .expand(k.shape[0], k.shape[1], self.num_key_value_groups, k.shape[2], k.shape[3])
                .reshape(k.shape[0], self.num_heads, k.shape[2], k.shape[3])
            )
            v_rep = (
                v[:, :, None, :, :]
                .expand(v.shape[0], v.shape[1], self.num_key_value_groups, v.shape[2], v.shape[3])
                .reshape(v.shape[0], self.num_heads, v.shape[2], v.shape[3])
            )
            scores = torch.matmul(q, k_rep.transpose(2, 3)) * self.scaling + pb
            if attention_mask is not None:
                scores = scores + attention_mask
            comb = torch.cat([scores, sinks], dim=-1).float()
            w = torch.softmax(comb, dim=-1)[..., :-1].to(q.dtype)
            out = (
                torch.matmul(w, v_rep)
                .transpose(1, 2)
                .reshape(*hidden_states.shape[:-1], -1)
                .contiguous()
            )
            return self.o_proj(out, hidden_states), w

    ref = Inkling2SlidingAttention()
    patched = Inkling2SlidingAttention()
    patched.load_state_dict(ref.state_dict())
    inkling2_patches.install_inkling2_mem_efficient_attention(patched, q_tile_size=3)

    x = torch.randn(1, 10, 16)
    pos = torch.arange(10).unsqueeze(0)
    rel = torch.arange(10)[:, None] - torch.arange(10)[None, :]

    # 1. Broadcast 4D mask [B, 1, 1, kv_len]
    mask_bcast = torch.zeros(1, 1, 1, 10)
    mask_bcast[:, :, :, 0] = torch.finfo(torch.float32).min
    out_ref, _ = ref(x, mask_bcast, rel, position_ids=pos)
    out_pat, _ = patched(x, mask_bcast, rel, position_ids=pos)
    assert torch.allclose(out_pat, out_ref, atol=1e-5, rtol=1e-5)

    # 2. Non-monotonic packed relative_distance with custom zero mask (must NOT drop active KV!)
    packed_pos = torch.tensor([0, 1, 2, 3, 4, 0, 1, 2, 3, 4])
    rel_packed = packed_pos[:, None] - packed_pos[None, :]
    mask_zero = torch.zeros(1, 1, 10, 10)
    out_ref_p, _ = ref(x, mask_zero, rel_packed, position_ids=pos)
    out_pat_p, _ = patched(x, mask_zero, rel_packed, position_ids=pos)
    assert torch.allclose(out_pat_p, out_ref_p, atol=1e-5, rtol=1e-5)

    # 3. relative_distance=None matches sequential causal sliding window
    sliding_mask = torch.zeros(1, 1, 10, 10)
    sliding_mask = sliding_mask.masked_fill(
        ((rel < 0) | (rel >= 4))[None, None, :, :], torch.finfo(torch.float32).min
    )
    out_ref_sw, _ = ref(x, sliding_mask, rel, position_ids=pos)
    out_pat_none, _ = patched(x, None, None, position_ids=pos)
    assert torch.allclose(out_pat_none, out_ref_sw, atol=1e-5, rtol=1e-5)

    # 4. 2D bool padding mask [B, kv_len] applies BOTH padding AND causal+sliding window
    pad_2d = torch.tensor([[False, True, True, True, True, True, True, True, True, True]])
    combined_mask = sliding_mask.masked_fill(
        ~pad_2d[:, None, None, :], torch.finfo(torch.float32).min
    )
    out_ref_2d, _ = ref(x, combined_mask, rel, position_ids=pos)
    out_pat_2d, _ = patched(x, pad_2d, rel, position_ids=pos)
    assert torch.allclose(out_pat_2d, out_ref_2d, atol=1e-5, rtol=1e-5)

    # 5. KV cache incremental decoding (q_len=2, kv_len=8)
    class _FakeCache:
        def __init__(self, kp, vp):
            self.kp, self.vp = kp, vp

        def update(self, k, v, idx, kwargs=None):
            return torch.cat([self.kp, k], dim=2), torch.cat([self.vp, v], dim=2)

    kp = torch.randn(1, 2, 6, 4)
    vp = torch.randn(1, 2, 6, 4)
    x_dec = torch.randn(1, 2, 16)
    pos_dec = torch.tensor([[6, 7]])
    rel_dec = torch.tensor([6, 7])[:, None] - torch.arange(8)[None, :]
    mask_dec = torch.zeros(1, 1, 2, 8)
    mask_dec = mask_dec.masked_fill(
        ((rel_dec < 0) | (rel_dec >= 4))[None, None, :, :], torch.finfo(torch.float32).min
    )
    out_ref_c, _ = ref(x_dec, mask_dec, rel_dec, cache=_FakeCache(kp, vp), position_ids=pos_dec)
    out_pat_c, _ = patched(x_dec, mask_dec, rel_dec, cache=_FakeCache(kp, vp), position_ids=pos_dec)
    assert torch.allclose(out_pat_c, out_ref_c, atol=1e-5, rtol=1e-5)

    # 6. output_attentions=True delegates to original forward cleanly
    out_pat_w, weights = patched(x, sliding_mask, rel, position_ids=pos, output_attentions=True)
    assert weights is not None and tuple(weights.shape) == (1, 4, 10, 10)
    assert torch.allclose(out_pat_w, out_ref_sw, atol=1e-5, rtol=1e-5)


def test_install_experts_from_hf_quant_config_string_device_rope_and_dup_key_guard(tmp_path):
    """Verify hf_quant_config auto-detection, string device in-place RoPE, and dup key rejection."""
    import torch
    import torch.nn as nn
    from safetensors.torch import save_file

    ckpt_dir = tmp_path / "mxfp8_ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "hf_quant_config.json").write_text(
        json.dumps(
            {
                "model": {
                    "parameter_groups": [
                        {
                            "compute_dtype": "mxfp8",
                            "tensors": [
                                "model.llm.layers.0.mlp.experts.w13_weight",
                                "model.llm.layers.1.mlp.experts.w13_weight",
                            ],
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )

    class _DummyExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.empty((2, 64, 32), device="meta"))

    class _DummyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.experts = _DummyExperts()

    class _DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.language_model = nn.Module()
            self.model.language_model.layers = nn.ModuleList([_DummyLayer(), _DummyLayer()])

    cfg = types.SimpleNamespace(
        text_config=types.SimpleNamespace(
            n_routed_experts=2,
            hidden_size=32,
            moe_intermediate_size=32,
            mlp_gate_softcap=4.0,
            mlp_up_softcap=25.0,
        )
    )
    base = _DummyModel()
    info = inkling2_patches.install_inkling2_quantized_experts(base, cfg, model_path=ckpt_dir)
    assert info["nvfp4_layers"] == []
    assert info["mxfp8_layers"] == [0, 1]
    assert base.model.language_model.layers[0].mlp.experts.quant_mode == "mxfp8"
    assert base.model.language_model.layers[1].mlp.experts.quant_mode == "mxfp8"

    # String device="cpu" must update existing FP32 inv_freq in-place (preserving buffer identity)
    class _MiniRoPE(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("inv_freq", torch.zeros(8, dtype=torch.float32), persistent=False)
            self.register_buffer(
                "original_inv_freq", torch.zeros(8, dtype=torch.float32), persistent=False
            )

    rope_holder = nn.Module()
    rope_holder.vision_tower = nn.Module()
    rope_holder.vision_tower.rotary_emb = _MiniRoPE()
    orig_inv_obj = rope_holder.vision_tower.rotary_emb.inv_freq
    orig_orig_obj = rope_holder.vision_tower.rotary_emb.original_inv_freq
    recomp = inkling2_patches.recompute_inkling2_non_persistent_buffers(
        rope_holder,
        {"vision_config": {"rope_parameters": {"rope_theta": 10000.0}}},
        device="cpu",
    )
    assert "vision_tower.rotary_emb.inv_freq" in recomp
    assert rope_holder.vision_tower.rotary_emb.inv_freq is orig_inv_obj
    assert rope_holder.vision_tower.rotary_emb.original_inv_freq is orig_orig_obj
    assert torch.isfinite(orig_inv_obj).all() and orig_inv_obj[0].item() == pytest.approx(1.0)

    # Duplicate mapped checkpoint keys must fail closed
    dup_ckpt = tmp_path / "dup_ckpt"
    dup_ckpt.mkdir()
    save_file(
        {
            "model.llm.embed.weight": torch.zeros(4, 4),
            "model.language_model.embed_tokens.weight": torch.ones(4, 4),
        },
        str(dup_ckpt / "model.safetensors"),
    )

    class _MiniEmbed(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.language_model = nn.Module()
            self.model.language_model.embed_tokens = nn.Embedding(4, 4)

    with pytest.raises(RuntimeError, match="Duplicate Inkling2 checkpoint keys"):
        inkling2_patches.load_inkling2_quantized_checkpoint_into_fsdp2(
            _MiniEmbed(), dup_ckpt, device=torch.device("cpu")
        )


@pytest.mark.parametrize("quant_mode", ["nvfp4", "mxfp8"])
def test_quantized_frozen_experts_default_init_finite_and_meta_safe(quant_mode: str) -> None:
    """Fresh Inkling2QuantizedFrozenExperts has finite defaults on CPU and keeps meta allocations on meta."""
    import torch

    num_e, hidden_dim, inter_dim = 4, 32, 32
    cpu_mod = inkling2_patches.make_inkling2_quantized_frozen_experts(
        num_experts=num_e,
        hidden_dim=hidden_dim,
        intermediate_dim=inter_dim,
        quant_mode=quant_mode,
        chunk_size=2,
    )
    for name, p in cpu_mod.named_parameters():
        assert p.device.type == "cpu", name
        assert torch.isfinite(p.float()).all(), f"Non-finite default parameter {name}"

    if quant_mode == "nvfp4":
        w13 = inkling2_patches.dequantize_nvfp4_experts(
            cpu_mod.w13_weight,
            cpu_mod.w13_weight_scale,
            cpu_mod.w13_weight_amax,
            cpu_mod.w13_weight_outer_scale_denominator,
            out_dtype=torch.float32,
        )
        w2 = inkling2_patches.dequantize_nvfp4_experts(
            cpu_mod.w2_weight,
            cpu_mod.w2_weight_scale,
            cpu_mod.w2_weight_amax,
            cpu_mod.w2_weight_outer_scale_denominator,
            out_dtype=torch.float32,
        )
    else:
        w13 = inkling2_patches.dequantize_mxfp8_experts(
            cpu_mod.w13_weight, cpu_mod.w13_weight_scale, out_dtype=torch.float32
        )
        w2 = inkling2_patches.dequantize_mxfp8_experts(
            cpu_mod.w2_weight, cpu_mod.w2_weight_scale, out_dtype=torch.float32
        )
    assert torch.isfinite(w13).all()
    assert torch.isfinite(w2).all()

    g = torch.Generator().manual_seed(17)
    x = torch.randn((3, hidden_dim), generator=g, dtype=torch.float32)
    idx = torch.tensor([[0, 1], [2, 3], [1, 2]], dtype=torch.long)
    rw = torch.full((3, 2), 0.5, dtype=torch.float32)
    out = cpu_mod(x, idx, rw)
    assert out.shape == (3, hidden_dim)
    assert torch.isfinite(out).all()

    meta_mod = inkling2_patches.make_inkling2_quantized_frozen_experts(
        num_experts=num_e,
        hidden_dim=hidden_dim,
        intermediate_dim=inter_dim,
        quant_mode=quant_mode,
        chunk_size=2,
        device="meta",
    )
    if quant_mode == "nvfp4":
        expected = {
            "w13_weight": ((num_e, 2 * inter_dim, hidden_dim // 2), torch.uint8),
            "w13_weight_scale": ((num_e, 2 * inter_dim, hidden_dim // 16), torch.float8_e4m3fn),
            "w13_weight_amax": ((num_e,), torch.float32),
            "w2_weight": ((num_e, hidden_dim, inter_dim // 2), torch.uint8),
            "w2_weight_scale": ((num_e, hidden_dim, inter_dim // 16), torch.float8_e4m3fn),
            "w2_weight_amax": ((num_e,), torch.float32),
        }
    else:
        expected = {
            "w13_weight": ((num_e, 2 * inter_dim, hidden_dim), torch.float8_e4m3fn),
            "w13_weight_scale": ((num_e, 2 * inter_dim, hidden_dim // 32), torch.uint8),
            "w2_weight": ((num_e, hidden_dim, inter_dim), torch.float8_e4m3fn),
            "w2_weight_scale": ((num_e, hidden_dim, inter_dim // 32), torch.uint8),
        }
    params = dict(meta_mod.named_parameters())
    assert set(params) == set(expected)
    for name, (shape, dtype) in expected.items():
        assert params[name].device.type == "meta", name
        assert tuple(params[name].shape) == shape, name
        assert params[name].dtype == dtype, name
    for b_name, buf in meta_mod.named_buffers():
        assert buf.device.type == "meta", b_name
