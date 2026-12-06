"""CPU unit tests for nlop.model_families: adapters, LoRA presets, export, and parsers."""

from __future__ import annotations

import dataclasses
import enum
import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from nlop import inkling
from nlop import model_families as nlop_model_families
from nlop.model_families import (
    DEFAULT_BUDGET_SHORTEST_EDGE,
    DEFAULT_NATIVE_LONGEST_EDGE,
    DEFAULT_NATIVE_SHORTEST_EDGE,
    GLM5_FLASH_LAYOUT,
    GLM5_NEXT_ADAPTER,
    GLM5_STOP_TOKEN_IDS,
    INKLING2_ADAPTER,
    INKLING2_LOOP_ADAPTER,
    INKLING2_MINI_LAYOUT,
    INKLING2_SMALL_LAYOUT,
    INKLING_STOP_TOKEN_IDS,
    INKLING_VLLM_EXPORT_FORMAT,
    MODEL_FAMILY_REGISTRY,
    NATIVE_VLLM_EXPORT_FORMAT,
    QWEN35_ADAPTER,
    QWEN35_MOE_35B_LAYOUT,
    QWEN35_MOE_ADAPTER,
    QWEN35_STOP_TOKEN_IDS,
    InklingLoopLayout,
    ModelFamilyProtocol,
    MoERoutingLayout,
    build_family_hf_prompt_for_rl,
    build_fp8_quantization_config,
    build_image_processor_kwargs,
    detect_model_family,
    export_vllm_adapter,
    inspect_chat_template_capabilities,
    is_fp8_quantized_config,
    normalize_family_thinking_kwargs,
    parse_xml_think_trace,
    register_vllm_export_verifier,
    render_family_sft_pair,
    resolve_effective_r3_mode,
    resolve_model_family,
    should_dequantize_fp8,
    verify_vllm_adapter_export,
)


def _make_safetensors(tensors: dict[str, tuple[str, list[int], bytes]], metadata=None) -> bytes:
    header: dict[str, object] = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    offset = 0
    chunks = []
    for name in sorted(tensors):
        dtype, shape, data = tensors[name]
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(data)],
        }
        offset += len(data)
        chunks.append(data)
    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(chunks)


class _FakeLinear:
    pass


class _FakeModel:
    def __init__(self, modules: list[tuple[str, object]], config: Any = None):
        self._modules = modules
        self.config = config

    def named_modules(self):
        return iter(self._modules)


def test_all_multi_model_modules_import_pure_stdlib_without_heavy_deps():
    probe = (
        "import sys\n"
        "from nlop import model_families, inkling, workflows, telemetry, data\n"
        "forbidden = {\n"
        "    'torch', 'transformers', 'peft', 'wandb', 'PIL', 'numpy', 'vllm',\n"
        "    'safetensors', 'scipy', 'pyarrow',\n"
        "}\n"
        "loaded = forbidden & set(sys.modules)\n"
        "assert not loaded, f'Heavy deps loaded on import: {loaded}'\n"
        "print('OK')\n"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    out = subprocess.check_output([sys.executable, "-c", probe], env=env, text=True)
    assert out.strip().endswith("OK")


def test_model_family_registry_protocol_frozen_and_auto_dispatch(tmp_path):
    assert set(MODEL_FAMILY_REGISTRY) == {
        "inkling2_loop",
        "qwen3_5",
        "qwen3_5_moe",
        "qwen4_moe",
        "glm5_next",
        "inkling2",
    }
    for name, adapter in MODEL_FAMILY_REGISTRY.items():
        assert adapter.name == name
        assert adapter.family_name == name
        assert isinstance(adapter, ModelFamilyProtocol)
        assert dataclasses.is_dataclass(adapter)
        with pytest.raises(dataclasses.FrozenInstanceError):
            adapter.name = "mutated"  # type: ignore[misc]

    assert INKLING2_LOOP_ADAPTER.stop_token_ids == INKLING_STOP_TOKEN_IDS == (200006,)
    assert INKLING2_ADAPTER.stop_token_ids == (200006,)
    assert QWEN35_ADAPTER.stop_token_ids == QWEN35_STOP_TOKEN_IDS == (248046, 248044)
    assert QWEN35_MOE_ADAPTER.stop_token_ids == (248046, 248044)
    assert GLM5_NEXT_ADAPTER.stop_token_ids == GLM5_STOP_TOKEN_IDS == (154820, 154827, 154829)

    assert (
        resolve_model_family("auto", config={"model_type": "inkling2_loop"})
        is INKLING2_LOOP_ADAPTER
    )
    assert resolve_model_family("auto", config={"model_type": "qwen3_5"}) is QWEN35_ADAPTER
    assert (
        resolve_model_family("auto", config=SimpleNamespace(model_type="qwen3_5_moe"))
        is QWEN35_MOE_ADAPTER
    )
    assert (
        resolve_model_family(
            "auto",
            config=SimpleNamespace(model_type="wrapper", text_config={"model_type": "glm5_next"}),
        )
        is GLM5_NEXT_ADAPTER
    )
    assert resolve_model_family("auto", config={"model_type": "inkling2"}) is INKLING2_ADAPTER

    wdir = tmp_path / "Qwen3.6-35B-A3B"
    wdir.mkdir()
    (wdir / "config.json").write_text(json.dumps({"model_type": "qwen3_5_moe"}), encoding="utf-8")
    assert resolve_model_family("auto", weights_dir=wdir) is QWEN35_MOE_ADAPTER

    assert detect_model_family({"model_type": "qwen3_vl"}) is None
    with pytest.raises(ValueError, match="Cannot auto-detect"):
        resolve_model_family("auto", config={"model_type": "qwen3_vl"})
    with pytest.raises(ValueError, match="Unsupported --model-family"):
        resolve_model_family("bogus_family")


def _build_qwen35_fake_model(num_layers: int, *, moe: bool, model_type: str) -> _FakeModel:
    modules: list[tuple[str, object]] = []
    for layer in range(num_layers):
        prefix = f"model.language_model.layers.{layer}"
        if (layer + 1) % 4 == 0:
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                modules.append((f"{prefix}.self_attn.{proj}", _FakeLinear()))
        else:
            for proj in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"):
                modules.append((f"{prefix}.linear_attn.{proj}", _FakeLinear()))
        if moe:
            for proj in ("gate_proj", "up_proj", "down_proj"):
                modules.append((f"{prefix}.mlp.shared_expert.{proj}", _FakeLinear()))
            modules.append((f"{prefix}.mlp.experts.0.gate_proj", _FakeLinear()))
        else:
            for proj in ("gate_proj", "up_proj", "down_proj"):
                modules.append((f"{prefix}.mlp.{proj}", _FakeLinear()))

    modules.extend(
        [
            ("model.visual.blocks.0.self_attn.q_proj", _FakeLinear()),
            ("model.visual.blocks.0.linear_attn.in_proj_qkv", _FakeLinear()),
            ("model.vision_tower.layers.0.mlp.gate_proj", _FakeLinear()),
        ]
    )
    return _FakeModel(modules, config=SimpleNamespace(model_type=model_type))


def test_qwen35_lora_presets_match_exact_live_module_counts_and_exclude_vision():
    pred = lambda mod: isinstance(mod, _FakeLinear)  # noqa: E731

    m4b = _build_qwen35_fake_model(32, moe=False, model_type="qwen3_5")
    t4b, preset4b = inkling.select_lora_target_modules(m4b, preset="auto", linear_predicate=pred)
    assert preset4b == "qwen35-attn-gdn"
    assert len(t4b) == 152
    assert all("visual" not in n and "vision" not in n and ".mlp." not in n for n in t4b)

    m27b = _build_qwen35_fake_model(64, moe=False, model_type="qwen3_5")
    t27b, preset27b = inkling.select_lora_target_modules(m27b, preset="auto", linear_predicate=pred)
    assert preset27b == "qwen35-attn-gdn"
    assert len(t27b) == 304

    m35b = _build_qwen35_fake_model(40, moe=True, model_type="qwen3_5_moe")
    t35b, preset35b = inkling.select_lora_target_modules(m35b, preset="auto", linear_predicate=pred)
    assert preset35b == "qwen35-attn-gdn"
    assert len(t35b) == 190
    assert all("experts" not in n and "visual" not in n and "vision" not in n for n in t35b)

    t_all_dense, p_all_dense = inkling.select_lora_target_modules(
        m4b, preset="qwen35-all-linear", linear_predicate=pred
    )
    assert p_all_dense == "qwen35-all-linear"
    assert len(t_all_dense) == 152 + 32 * 3
    assert all("visual" not in n and "vision" not in n for n in t_all_dense)

    t_all_moe, p_all_moe = inkling.select_lora_target_modules(
        m35b, preset="qwen35-all-linear", linear_predicate=pred
    )
    assert p_all_moe == "qwen35-all-linear"
    assert len(t_all_moe) == 190 + 40 * 3
    assert all("experts." not in n and "visual" not in n and "vision" not in n for n in t_all_moe)


def test_glm5_attn_kda_lora_preset_matches_kda_and_mla_projections_and_excludes_vision():
    modules: list[tuple[str, object]] = []
    for proj in (
        "q_proj",
        "k_proj",
        "v_proj",
        "b_proj",
        "f_a_proj",
        "f_b_proj",
        "g_a_proj",
        "g_b_proj",
        "o_proj",
    ):
        modules.append((f"model.language_model.layers.0.self_attn.{proj}", _FakeLinear()))
    for proj in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj"):
        modules.append((f"model.language_model.layers.1.self_attn.{proj}", _FakeLinear()))
    modules.extend(
        [
            ("model.language_model.layers.0.mlp.gate_proj", _FakeLinear()),
            ("model.visual.blocks.0.self_attn.q_proj", _FakeLinear()),
            ("model.vision_encoder.layers.0.self_attn.q_a_proj", _FakeLinear()),
        ]
    )
    model = _FakeModel(modules, config=SimpleNamespace(model_type="glm5_next"))
    targets, preset = inkling.select_lora_target_modules(
        model, preset="auto", linear_predicate=lambda m: isinstance(m, _FakeLinear)
    )
    assert preset == "glm5-attn-kda"
    assert len(targets) == 9 + 5
    assert all("visual" not in n and "vision" not in n and ".mlp." not in n for n in targets)


def _synthetic_qwen35_adapter_dir(root: Path, *, include_vision_key: bool = False) -> Path:
    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    targets = [
        "model.language_model.layers.0.linear_attn.in_proj_qkv",
        "model.language_model.layers.0.linear_attn.out_proj",
        "model.language_model.layers.3.self_attn.q_proj",
        "model.language_model.layers.3.self_attn.o_proj",
    ]
    if include_vision_key:
        targets.append("model.visual.blocks.0.self_attn.q_proj")
    for idx, mod in enumerate(targets):
        for mat in ("lora_A", "lora_B"):
            key = f"base_model.model.{mod}.{mat}.weight"
            tensors[key] = ("F32", [2, 2], struct.pack("<4f", float(idx), 0.5, -0.25, 1.0))
    root.mkdir(parents=True, exist_ok=True)
    (root / "adapter_model.safetensors").write_bytes(
        _make_safetensors(tensors, metadata={"format": "pt"})
    )
    cfg = {
        "peft_type": "LORA",
        "r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.0,
        "target_modules": ["in_proj_qkv", "out_proj", "q_proj", "o_proj"],
        "task_type": "CAUSAL_LM",
    }
    (root / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return root


def test_verified_passthrough_vllm_adapter_export_for_qwen_and_glm(tmp_path, monkeypatch):
    hf_dir = _synthetic_qwen35_adapter_dir(tmp_path / "hf_qwen35")
    vllm_dir = tmp_path / "vllm_qwen35"

    res = export_vllm_adapter(hf_dir, vllm_dir, "qwen3_5")
    assert res["format"] == NATIVE_VLLM_EXPORT_FORMAT == "vllm-native-hf-peft-v1"
    assert res["passthrough"] is True
    assert res["model_family"] == "qwen3_5"
    assert res["tensor_count"] == 8
    assert (vllm_dir / "remap_manifest.json").is_file()
    assert (vllm_dir / "adapter_model.safetensors").read_bytes() == (
        hf_dir / "adapter_model.safetensors"
    ).read_bytes()
    assert (vllm_dir / "adapter_config.json").read_bytes() == (
        hf_dir / "adapter_config.json"
    ).read_bytes()

    verified = verify_vllm_adapter_export(vllm_dir, "qwen3_5", expected_hf_dir=hf_dir)
    assert verified["verified"] is True
    assert verified["format"] == NATIVE_VLLM_EXPORT_FORMAT
    assert verified["tensor_count"] == 8
    assert verified["payload_sha256"] == res["payload_sha256"]
    assert verify_vllm_adapter_export(vllm_dir, expected_hf_dir=hf_dir)["verified"] is True

    with pytest.raises(ValueError, match="does not match family 'inkling2_loop'"):
        verify_vllm_adapter_export(vllm_dir, "inkling2_loop", expected_hf_dir=hf_dir)

    with pytest.raises(FileExistsError):
        export_vllm_adapter(hf_dir, vllm_dir, "qwen3_5")
    export_vllm_adapter(hf_dir, vllm_dir, "qwen3_5", overwrite=True)

    w_path = vllm_dir / "adapter_model.safetensors"
    orig = w_path.read_bytes()
    w_path.write_bytes(orig[:-1] + bytes([orig[-1] ^ 0xFF]))
    with pytest.raises(ValueError, match="integrity mismatch"):
        verify_vllm_adapter_export(vllm_dir, "qwen3_5", expected_hf_dir=hf_dir)
    w_path.write_bytes(orig)

    bad_hf = _synthetic_qwen35_adapter_dir(tmp_path / "hf_vision_leak", include_vision_key=True)
    with pytest.raises(ValueError, match="Vision key is not permitted"):
        export_vllm_adapter(bad_hf, tmp_path / "vllm_vision_leak", "qwen3_5_moe")

    bad_cfg_dir = _synthetic_qwen35_adapter_dir(tmp_path / "hf_vision_cfg")
    cfg = json.loads((bad_cfg_dir / "adapter_config.json").read_text(encoding="utf-8"))
    cfg["target_modules"] = ["q_proj", "vision_tower.q_proj"]
    (bad_cfg_dir / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="Vision key is not permitted"):
        export_vllm_adapter(bad_cfg_dir, tmp_path / "vllm_vision_cfg", "glm5_next")

    # Symlink rejection
    sym_dir = tmp_path / "sym_vllm"
    sym_dir.symlink_to(vllm_dir)
    with pytest.raises(ValueError, match="real directory"):
        verify_vllm_adapter_export(sym_dir, "qwen3_5")

    # Extra verifier extension hook (cleaned up via monkeypatch)
    custom_dir = tmp_path / "custom_vllm"
    custom_dir.mkdir()
    (custom_dir / "remap_manifest.json").write_text(
        json.dumps({"format": "custom-test-lora-v1"}), encoding="utf-8"
    )

    def _custom_verifier(d, expected_hf_dir=None, expected_family=None):
        return {
            "verified": True,
            "format": "custom-test-lora-v1",
            "dir": str(d),
            "family": expected_family.name if expected_family else None,
        }

    monkeypatch.setitem(
        nlop_model_families._EXTRA_EXPORT_VERIFIERS,
        "custom-test-lora-v1",
        _custom_verifier,
    )
    register_vllm_export_verifier("custom-test-lora-v1", _custom_verifier)
    ext_res = verify_vllm_adapter_export(custom_dir, "glm5_next")
    assert ext_res["verified"] is True and ext_res["family"] == "glm5_next"

    # Native pass-through rejects vision key in modules_to_save & non-string target_modules
    bad_mts = _synthetic_qwen35_adapter_dir(tmp_path / "hf_bad_mts")
    cfg_mts = json.loads((bad_mts / "adapter_config.json").read_text(encoding="utf-8"))
    cfg_mts["modules_to_save"] = ["model.visual.merger"]
    (bad_mts / "adapter_config.json").write_text(json.dumps(cfg_mts), encoding="utf-8")
    with pytest.raises(ValueError, match="Vision key is not permitted"):
        export_vllm_adapter(bad_mts, tmp_path / "vllm_bad_mts", "qwen3_5")

    bad_tm = _synthetic_qwen35_adapter_dir(tmp_path / "hf_bad_tm")
    cfg_tm = json.loads((bad_tm / "adapter_config.json").read_text(encoding="utf-8"))
    cfg_tm["target_modules"] = [123]
    (bad_tm / "adapter_config.json").write_text(json.dumps(cfg_tm), encoding="utf-8")
    with pytest.raises(ValueError, match="non-string target_modules"):
        export_vllm_adapter(bad_tm, tmp_path / "vllm_bad_tm", "qwen3_5")


def test_export_vllm_adapter_delegates_inkling_remap(tmp_path):
    hf_dir = tmp_path / "hf_ink"
    hf_dir.mkdir()
    key_a = "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear.lora_A.weight"
    key_b = "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear.lora_B.weight"
    (hf_dir / "adapter_model.safetensors").write_bytes(
        _make_safetensors(
            {
                key_a: ("F32", [2, 2], struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)),
                key_b: ("F32", [2, 2], struct.pack("<4f", 0.1, 0.2, 0.3, 0.4)),
            }
        )
    )
    (hf_dir / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": 8, "target_modules": ["q_proj.linear"]}),
        encoding="utf-8",
    )
    vllm_dir = tmp_path / "vllm_ink"
    res = export_vllm_adapter(hf_dir, vllm_dir, "inkling2_loop")
    assert res["format"] == INKLING_VLLM_EXPORT_FORMAT
    assert res["target_modules"] == ["wq_du"]
    assert verify_vllm_adapter_export(vllm_dir, "inkling2_loop", expected_hf_dir=hf_dir)["verified"]


def test_parse_xml_think_trace_truncation_safety_and_stop_token_stripping():
    unclosed = "Let's solve the equation:\n```python\nimport os; os.system('bad')\n```"
    p_trunc = parse_xml_think_trace(unclosed, prefilled_open=True, finish_reason="length")
    assert p_trunc.truncated_in_thinking is True
    assert p_trunc.has_thinking is True
    assert p_trunc.has_content_text is False
    assert p_trunc.ended_cleanly is False
    assert p_trunc.code == ""
    assert p_trunc.final_text == ""
    assert "equation" in p_trunc.thinking_text

    p_stop_unclosed = parse_xml_think_trace(
        "just thinking...<|im_end|>", prefilled_open=True, finish_reason="stop"
    )
    assert p_stop_unclosed.truncated_in_thinking is True
    assert p_stop_unclosed.code == ""
    assert p_stop_unclosed.final_text == ""
    assert p_stop_unclosed.ended_cleanly is False

    for stop_tok in ("<|im_end|>", "<|endoftext|>", "<|user|>", "<|observation|>"):
        raw = f"x = 2 + 2.</think>\n```python\ndef solve():\n    return 4\n```\n{stop_tok}"
        parsed = parse_xml_think_trace(raw, prefilled_open=True, finish_reason="stop")
        assert parsed.truncated_in_thinking is False
        assert parsed.has_thinking is True
        assert parsed.has_content_text is True
        assert parsed.ended_cleanly is True
        assert parsed.thinking_text == "x = 2 + 2."
        assert "def solve():" in parsed.final_text
        assert parsed.code == "def solve():\n    return 4"
        assert stop_tok not in parsed.final_text
        assert stop_tok not in parsed.code

    direct = "```python\nprint(42)\n```<|im_end|><|endoftext|>"
    p_direct = parse_xml_think_trace(direct, prefilled_open=False, finish_reason="stop")
    assert p_direct.has_thinking is False
    assert p_direct.has_content_text is True
    assert p_direct.truncated_in_thinking is False
    assert p_direct.ended_cleanly is True
    assert p_direct.code == "print(42)"

    explicit = "<think>Compute integral</think>\ndef solve(): return 7<|endoftext|>"
    p_exp = parse_xml_think_trace(explicit, prefilled_open=False, finish_reason="stop")
    assert p_exp.thinking_text == "Compute integral"
    assert p_exp.final_text == "def solve(): return 7"
    assert p_exp.code == "def solve(): return 7"
    assert p_exp.ended_cleanly is True

    p_exp_unclosed = parse_xml_think_trace("<think>Still planning", prefilled_open=False)
    assert p_exp_unclosed.truncated_in_thinking is True
    assert p_exp_unclosed.final_text == ""
    assert p_exp_unclosed.code == ""

    p_nested = parse_xml_think_trace(
        "step 1</think>draft<think>step 2 unfinished", prefilled_open=True
    )
    assert p_nested.truncated_in_thinking is True
    assert p_nested.code == ""

    p_empty = parse_xml_think_trace("", prefilled_open=True)
    assert p_empty.truncated_in_thinking is True
    assert p_empty.code == ""


def test_thinking_kwargs_normalization_and_chat_template_detection():
    for fam in ("inkling2_loop", "inkling2"):
        kw_num = normalize_family_thinking_kwargs(fam, reasoning_effort="0.2")
        assert kw_num == {"reasoning_effort": 0.2}
        assert isinstance(kw_num["reasoning_effort"], float)
        assert normalize_family_thinking_kwargs(fam, reasoning_effort="low") == {
            "reasoning_effort": "low"
        }
        assert normalize_family_thinking_kwargs(fam, enable_thinking=False) == {
            "reasoning_effort": 0.0
        }
        kw_on = normalize_family_thinking_kwargs(fam, enable_thinking=True)
        assert kw_on == {"reasoning_effort": 0.2} and isinstance(kw_on["reasoning_effort"], float)

    qwen_tmpl = "{% if enable_thinking %}<think>{% endif %}{% if preserve_thinking %}{% endif %}"
    caps_qwen = inspect_chat_template_capabilities(qwen_tmpl)
    assert caps_qwen == {
        "known": True,
        "accepts_reasoning_effort": False,
        "accepts_enable_thinking": True,
        "accepts_preserve_thinking": True,
    }
    assert normalize_family_thinking_kwargs(
        "qwen3_5", chat_template=qwen_tmpl, reasoning_effort="0.2", preserve_thinking=False
    ) == {"enable_thinking": True, "preserve_thinking": False}
    assert normalize_family_thinking_kwargs(
        "qwen3_5", chat_template=qwen_tmpl, enable_thinking=False
    ) == {"enable_thinking": False}

    effort_only_tmpl = "{% if reasoning_effort %}effort={{ reasoning_effort }}{% endif %}"
    assert normalize_family_thinking_kwargs(
        "glm5_next", chat_template=effort_only_tmpl, reasoning_effort="low"
    ) == {"reasoning_effort": "low"}

    glm_tmpl = "{% if enable_thinking %}<think>{% else %}<think></think>{% endif %}"
    assert normalize_family_thinking_kwargs(
        "glm5_next", chat_template=glm_tmpl, enable_thinking=True, preserve_thinking=False
    ) == {"enable_thinking": True}

    # enable_thinking=True overrides zero reasoning_effort symmetrically to enable_thinking=False
    assert normalize_family_thinking_kwargs(
        "inkling2", reasoning_effort="0", enable_thinking=True
    ) == {"reasoning_effort": 0.2}
    assert normalize_family_thinking_kwargs(
        "glm5_next", chat_template=effort_only_tmpl, reasoning_effort="0", enable_thinking=True
    ) == {"reasoning_effort": "low"}
    ink_prompt = INKLING2_LOOP_ADAPTER.build_vllm_prompt(
        "Solve 1+1", reasoning_effort="0", enable_thinking=True, include_image=False
    )
    assert "Thinking effort level: 0.2" in ink_prompt


def test_native_image_processor_kwargs_and_fp8_auto_dequantization(monkeypatch):
    qwen_native = build_image_processor_kwargs("qwen3_5", image_resolution="native")
    assert qwen_native == {
        "size": {
            "shortest_edge": DEFAULT_NATIVE_SHORTEST_EDGE,
            "longest_edge": DEFAULT_NATIVE_LONGEST_EDGE,
        }
    }
    assert "min_pixels" not in qwen_native and "max_pixels" not in qwen_native

    qwen_budget = build_image_processor_kwargs(
        "qwen3_5_moe", image_resolution="budget", max_image_pixels=256 * 28 * 28
    )
    assert qwen_budget == {
        "size": {
            "shortest_edge": DEFAULT_BUDGET_SHORTEST_EDGE,
            "longest_edge": 256 * 28 * 28,
        }
    }

    assert build_image_processor_kwargs("inkling2_loop", image_resolution="native") == {}
    assert build_image_processor_kwargs("inkling2", image_resolution="budget") == {}

    fp8_cfg = SimpleNamespace(model_type="qwen3_5_moe", quantization_config={"quant_method": "fp8"})
    nested_fp8_cfg = SimpleNamespace(
        model_type="glm5_next",
        text_config=SimpleNamespace(quantization_config=SimpleNamespace(quant_method="fp8")),
    )
    bf16_cfg = SimpleNamespace(model_type="qwen3_5")
    nvfp4_cfg = SimpleNamespace(
        model_type="inkling2_loop", quantization_config={"quant_method": "modelopt"}
    )

    assert is_fp8_quantized_config(fp8_cfg) is True
    assert is_fp8_quantized_config(nested_fp8_cfg) is True
    assert is_fp8_quantized_config(bf16_cfg) is False
    assert is_fp8_quantized_config(nvfp4_cfg) is False

    class QuantMethod(enum.Enum):
        FP8 = "fp8"

    assert is_fp8_quantized_config(
        SimpleNamespace(quantization_config=SimpleNamespace(quant_method=QuantMethod.FP8))
    )

    assert should_dequantize_fp8("auto", fp8_cfg) is True
    assert should_dequantize_fp8("auto", bf16_cfg) is False
    assert should_dequantize_fp8("auto", nvfp4_cfg) is False
    assert should_dequantize_fp8("dequantize", bf16_cfg) is True
    assert should_dequantize_fp8("native", fp8_cfg) is False

    created: list[dict[str, Any]] = []

    class FakeFineGrainedFP8Config:
        def __init__(self, *, dequantize: bool = False):
            self.dequantize = dequantize
            created.append({"dequantize": dequantize})

    monkeypatch.setitem(
        sys.modules, "transformers", SimpleNamespace(FineGrainedFP8Config=FakeFineGrainedFP8Config)
    )
    qcfg, mode = build_fp8_quantization_config("auto", fp8_cfg)
    assert mode == "dequantize" and isinstance(qcfg, FakeFineGrainedFP8Config) and qcfg.dequantize
    assert build_fp8_quantization_config("auto", bf16_cfg) == (None, "none")
    assert build_fp8_quantization_config("native", fp8_cfg) == (None, "native")
    assert created == [{"dequantize": True}]


def test_moe_routing_layout_aliases_nonlooped_and_hybrid_specs():
    assert InklingLoopLayout is MoERoutingLayout
    assert INKLING2_MINI_LAYOUT.num_hidden_layers == 24
    assert INKLING2_MINI_LAYOUT.num_layer_visits == 48
    assert INKLING2_MINI_LAYOUT.num_moe_layers == 24
    assert INKLING2_MINI_LAYOUT.routed_experts_dtype_name == "uint8"
    assert INKLING2_MINI_LAYOUT.layer_visit_ids(0) == (0,)
    assert INKLING2_MINI_LAYOUT.layer_visit_ids(6) == (6, 18, 30)
    assert INKLING2_MINI_LAYOUT.layer_visit_ids(18) == (42,)
    schedule = INKLING2_MINI_LAYOUT.execution_schedule()
    assert len(schedule) == 48
    for visit_id, (layer_id, pass_idx) in enumerate(schedule):
        assert INKLING2_MINI_LAYOUT.visit_to_layer_pass(visit_id) == (layer_id, pass_idx)
        assert INKLING2_MINI_LAYOUT.layer_visit_ids(layer_id)[pass_idx] == visit_id

    assert INKLING2_SMALL_LAYOUT.num_hidden_layers == 48
    assert INKLING2_SMALL_LAYOUT.num_layer_visits == 48
    assert INKLING2_SMALL_LAYOUT.num_experts == 384
    assert INKLING2_SMALL_LAYOUT.routed_experts_dtype_name == "uint16"
    assert INKLING2_SMALL_LAYOUT.nvfp4_layer_ids == tuple(range(0, 40))
    assert INKLING2_SMALL_LAYOUT.mxfp8_layer_ids == tuple(range(40, 48))

    assert QWEN35_MOE_35B_LAYOUT.num_hidden_layers == 40
    assert QWEN35_MOE_35B_LAYOUT.num_layer_visits == 40
    assert QWEN35_MOE_35B_LAYOUT.num_moe_layers == 40
    assert QWEN35_MOE_35B_LAYOUT.routed_experts_dtype_name == "uint8"
    assert QWEN35_MOE_35B_LAYOUT.visit_to_layer_pass(39) == (39, 0)

    assert GLM5_FLASH_LAYOUT.num_hidden_layers == 45
    assert GLM5_FLASH_LAYOUT.num_layer_visits == 45
    assert GLM5_FLASH_LAYOUT.moe_layer_ids == tuple(range(3, 45))
    assert GLM5_FLASH_LAYOUT.num_moe_layers == 42
    assert GLM5_FLASH_LAYOUT.routed_experts_dtype_name == "uint16"
    assert GLM5_FLASH_LAYOUT.routed_experts_bytes_per_token == 45 * 8 * 2

    built = GLM5_NEXT_ADAPTER.build_moe_layout(
        {
            "text_config": {
                "num_hidden_layers": 45,
                "n_routed_experts": 288,
                "num_experts_per_tok": 8,
                "first_k_dense_replace": 3,
            }
        }
    )
    assert built == GLM5_FLASH_LAYOUT
    assert QWEN35_ADAPTER.build_moe_layout({"num_hidden_layers": 64}) is None

    hybrid_layout = QWEN35_MOE_ADAPTER.build_moe_layout(
        {
            "num_hidden_layers": 8,
            "num_experts": 64,
            "num_experts_per_tok": 4,
            "first_k_dense_replace": 2,
            "mlp_only_layers": [5],
            "decoder_sparse_step": 2,
        }
    )
    assert hybrid_layout is not None
    assert hybrid_layout.effective_moe_layer_ids == (3, 7)

    with pytest.raises(ValueError, match="moe_layer_ids"):
        MoERoutingLayout(num_hidden_layers=4, num_passes=1, moe_layer_ids=(2, 2))


def test_model_family_mismatch_and_r3_mode_resolution():
    with pytest.raises(ValueError, match="Cannot auto-detect"):
        resolve_model_family(
            "auto", config={"model_type": "qwen3_vl"}, default_fallback="inkling2_loop"
        )
    assert (
        resolve_model_family("auto", config=None, default_fallback="inkling2_loop")
        is INKLING2_LOOP_ADAPTER
    )
    assert resolve_effective_r3_mode("replay", "qwen3_5") == "off"
    assert resolve_effective_r3_mode("replay", "qwen3_5_moe") == "replay"
    assert resolve_effective_r3_mode("off", "glm5_next") == "off"


def test_render_family_sft_pair_bpe_newline_boundary_and_strict_effort():
    class OfficialQwen35JinjaProcessor:
        chat_template = "{% if enable_thinking %}<think>{% endif %}"

        def apply_chat_template(
            self, messages, *, tokenize, add_generation_prompt, enable_thinking=True
        ):
            out = ""
            for m in messages:
                if m["role"] == "assistant":
                    out += (
                        f"<|im_start|>assistant\n<think>\n\n</think>\n\n{m['content']}<|im_end|>\n"
                    )
                else:
                    out += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
            if add_generation_prompt:
                out += "<|im_start|>assistant\n" + (
                    "<think>\n" if enable_thinking else "<think>\n\n</think>\n\n"
                )
            return out

    proc = OfficialQwen35JinjaProcessor()
    for fam in ("qwen3_5", "qwen3_5_moe"):
        for think_flag in (None, True, False):
            p_txt, f_txt = render_family_sft_pair(
                fam,
                proc,
                [{"role": "user", "content": "Solve x^2 = 4"}],
                "def solve(): return 2",
                enable_thinking=think_flag,
                raw_completion=False,
            )
            assert f_txt.startswith(p_txt)
            suffix = f_txt[len(p_txt) :]
            if think_flag is False:
                assert suffix.startswith("def solve(): return 2")
            else:
                assert suffix.startswith("</think>\n\ndef solve(): return 2")

    p_rft, f_rft = render_family_sft_pair(
        "qwen3_5",
        proc,
        [{"role": "user", "content": "Solve x^2 = 4"}],
        "\n</think>\n\ndef solve(): return 2",
        enable_thinking=True,
        raw_completion=True,
    )
    assert f_rft.startswith(p_rft)
    assert not f_rft[len(p_rft) :].startswith("\n")

    class StrictQwen38Processor:
        chat_template = (
            "{% if enable_thinking %}{% if reasoning_effort not in ['xhigh', 'medium', 'low'] %}"
            "{{ raise_exception('Unexpected reasoning effort') }}{% endif %}{% endif %}"
        )

        def apply_chat_template(
            self,
            messages,
            *,
            tokenize,
            add_generation_prompt,
            enable_thinking=True,
            reasoning_effort="xhigh",
        ):
            if enable_thinking and reasoning_effort not in ("xhigh", "medium", "low"):
                raise ValueError(f"Unexpected reasoning effort {reasoning_effort!r}")
            if not enable_thinking and reasoning_effort not in ("none", "xhigh", "medium", "low"):
                raise ValueError(f"Unexpected reasoning effort {reasoning_effort!r}")
            return f"effort={reasoning_effort}|think={enable_thinking}"

    strict_proc = StrictQwen38Processor()
    hf_p, vllm_p = build_family_hf_prompt_for_rl(
        "qwen3_5",
        processor=strict_proc,
        user_prompt="hello",
        include_image=True,
        reasoning_effort="medium",
        enable_thinking=True,
    )
    assert hf_p == vllm_p == "effort=medium|think=True"

    hf_def, _ = build_family_hf_prompt_for_rl(
        "qwen3_5",
        processor=strict_proc,
        user_prompt="hello",
        include_image=True,
        reasoning_effort="0.2",
        enable_thinking=True,
    )
    assert hf_def == "effort=low|think=True"


def test_multiturn_vllm_prompt_builders_across_families():
    history = [
        {"final_text": "answer 1", "feedback_text": "revise", "feedback_image": "img1.png"},
        {"truncated": True, "code": "leaked_draft", "feedback_text": "retry"},
    ]
    for fam in (INKLING2_LOOP_ADAPTER, QWEN35_ADAPTER, GLM5_NEXT_ADAPTER):
        prompt, extra_imgs = fam.build_multiturn_vllm_prompt("Solve 1+1", history)
        assert extra_imgs == ["img1.png"]
        assert "answer 1" in prompt
        assert "leaked_draft" not in prompt
        assert inkling.TRUNCATED_HISTORY_PLACEHOLDER in prompt
        assert inkling.INKLING_IMAGE_PAD_TOKEN not in prompt


def test_model_family_adapter_exposes_all_eight_contracted_members(tmp_path):
    class DummyChatProcessor:
        chat_template = "{% if enable_thinking %}<think>{% endif %}"

        def apply_chat_template(
            self, messages, *, tokenize, add_generation_prompt, enable_thinking=True
        ):
            assert tokenize is False
            rendered = "".join(f"{m['role']}:{m['content']}|" for m in messages)
            if add_generation_prompt:
                rendered += "<think>\n" if enable_thinking else "<think>\n\n</think>\n\n"
            return rendered

    class DummyInklingProcessor:
        def apply_chat_template(
            self, messages, *, tokenize, add_generation_prompt, reasoning_effort=None
        ):
            assert tokenize is False
            eff = "0" if reasoning_effort == 0.0 else str(reasoning_effort or 0.9)
            out = f"<|message_system|><|content_text|>Thinking effort level: {eff}<|end_message|>"
            for m in messages:
                role = "model" if m["role"] == "assistant" else m["role"]
                out += f"<|message_{role}|><|content_text|>{m['content']}<|end_message|>"
            return out

    required_members = (
        "family_name",
        "render_chat_prompt",
        "render_sft_pair",
        "build_hf_prompt_for_rl",
        "parse_thinking_trace",
        "moe_layout",
        "export_vllm_adapter",
        "verify_vllm_adapter_export",
    )
    for adapter in MODEL_FAMILY_REGISTRY.values():
        assert isinstance(adapter, ModelFamilyProtocol)
        for member in required_members:
            assert hasattr(adapter, member), f"{adapter.name} missing {member}"
        assert adapter.moe_layout is adapter.default_moe_layout

    assert QWEN35_ADAPTER.moe_layout is None
    assert QWEN35_MOE_ADAPTER.moe_layout is QWEN35_MOE_35B_LAYOUT
    assert INKLING2_LOOP_ADAPTER.moe_layout is INKLING2_MINI_LAYOUT
    assert INKLING2_ADAPTER.moe_layout is INKLING2_SMALL_LAYOUT
    assert GLM5_NEXT_ADAPTER.moe_layout is GLM5_FLASH_LAYOUT

    xml_proc = DummyChatProcessor()
    q_prompt = QWEN35_ADAPTER.render_chat_prompt(
        xml_proc, [{"role": "user", "content": "2+2"}], enable_thinking=True
    )
    assert q_prompt == "user:2+2|<think>\n"
    q_sft_p, q_sft_f = QWEN35_ADAPTER.render_sft_pair(
        xml_proc, [{"role": "user", "content": "2+2"}], "4", enable_thinking=True
    )
    assert q_sft_f.startswith(q_sft_p) and q_sft_f.endswith("</think>\n\n4<|im_end|>")

    # Test both positional and keyword calls for build_hf_prompt_for_rl
    q_rl_pos = QWEN35_ADAPTER.build_hf_prompt_for_rl(xml_proc, "Solve 2+2", False)
    q_rl_kw = QWEN35_ADAPTER.build_hf_prompt_for_rl(
        processor=xml_proc, user_prompt="Solve 2+2", include_image=False
    )
    assert q_rl_pos == q_rl_kw
    assert q_rl_pos[0] == q_rl_pos[1] == "user:Solve 2+2|<think>\n"

    parsed_xml = QWEN35_ADAPTER.parse_thinking_trace("plan</think>\n4<|im_end|>")
    assert parsed_xml.final_text == "4" and parsed_xml.ended_cleanly is True

    hf_qwen = _synthetic_qwen35_adapter_dir(tmp_path / "hf_qwen_method")
    vllm_qwen = tmp_path / "vllm_qwen_method"
    exp_qwen = QWEN35_ADAPTER.export_vllm_adapter(hf_qwen, vllm_qwen)
    assert exp_qwen["format"] == NATIVE_VLLM_EXPORT_FORMAT
    ver_qwen = QWEN35_ADAPTER.verify_vllm_adapter_export(vllm_qwen, expected_hf_dir=hf_qwen)
    assert ver_qwen["verified"] is True

    ink_proc = DummyInklingProcessor()
    i_prompt = INKLING2_LOOP_ADAPTER.render_chat_prompt(
        ink_proc, [{"role": "user", "content": "2+2"}], reasoning_effort="0"
    )
    assert i_prompt.endswith("<|message_model|><|content_text|>")
    i_sft_p, i_sft_f = INKLING2_LOOP_ADAPTER.render_sft_pair(
        ink_proc, [{"role": "user", "content": "2+2"}], "4", reasoning_effort="0"
    )
    assert i_sft_f.startswith(i_sft_p) and "4" in i_sft_f
    ink_hf_rl, ink_vllm_rl = INKLING2_LOOP_ADAPTER.build_hf_prompt_for_rl(
        ink_proc, "Solve 2+2", True, reasoning_effort="0.2"
    )
    assert inkling.INKLING_IMAGE_PAD_TOKEN in ink_hf_rl
    assert inkling.INKLING_IMAGE_PAD_TOKEN not in ink_vllm_rl

    parsed_ink = INKLING2_LOOP_ADAPTER.parse_thinking_trace(
        "<|message_model|><|content_thinking|>work<|end_message|>"
        "<|message_model|><|content_text|>4<|end_message|><|content_model_end_sampling|>"
    )
    assert parsed_ink.final_text == "4" and parsed_ink.ended_cleanly is True

    hf_ink = tmp_path / "hf_ink_method"
    hf_ink.mkdir()
    (hf_ink / "adapter_model.safetensors").write_bytes(
        _make_safetensors(
            {
                "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear.lora_A.weight": (
                    "F32",
                    [2, 2],
                    struct.pack("<4f", 1.0, 2.0, 3.0, 4.0),
                ),
                "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear.lora_B.weight": (
                    "F32",
                    [2, 2],
                    struct.pack("<4f", 0.1, 0.2, 0.3, 0.4),
                ),
            }
        )
    )
    (hf_ink / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": 8, "target_modules": ["q_proj.linear"]}),
        encoding="utf-8",
    )
    vllm_ink = tmp_path / "vllm_ink_method"
    exp_ink = INKLING2_LOOP_ADAPTER.export_vllm_adapter(hf_ink, vllm_ink)
    assert exp_ink["format"] == INKLING_VLLM_EXPORT_FORMAT
    ver_ink = INKLING2_LOOP_ADAPTER.verify_vllm_adapter_export(vllm_ink, expected_hf_dir=hf_ink)
    assert ver_ink["verified"] is True
