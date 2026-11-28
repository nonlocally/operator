"""CPU unit tests for nlop.inkling: wire constants, LoRA/vLLM remapping, prompts, and parsing."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from nlop import inkling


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


def _synthetic_inkling_adapter_dir(root: Path, *, layers: int = 24, qv_only: bool = False) -> Path:
    suffixes = inkling.INKLING_QV_SUFFIXES if qv_only else inkling.INKLING_ATTENTION_SUFFIXES
    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    target_modules: list[str] = []
    for layer in range(layers):
        for suffix in suffixes:
            module_name = f"model.language_model.layers.{layer}{suffix}"
            target_modules.append(module_name)
            for matrix in ("lora_A", "lora_B"):
                key = f"base_model.model.{module_name}.{matrix}.weight"
                payload = struct.pack("<4f", float(layer), 1.5, -0.25, 0.5)
                tensors[key] = ("F32", [2, 2], payload)
    root.mkdir(parents=True, exist_ok=True)
    raw = _make_safetensors(tensors, metadata={"format": "pt"})
    (root / "adapter_model.safetensors").write_bytes(raw)
    cfg = {
        "peft_type": "LORA",
        "r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.0,
        "target_modules": target_modules,
        "task_type": "CAUSAL_LM",
    }
    (root / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return root


def test_inkling_and_workflow_modules_import_without_training_dependencies():
    code = (
        "import sys\n"
        "from nlop import inkling, workflows\n"
        "assert not {'torch', 'transformers', 'peft', 'wandb', 'PIL', 'safetensors'} & sys.modules.keys()\n"
    )
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).parents[1] / "src"))
    completed = subprocess.run(
        [sys.executable, "-c", code], env=env, text=True, capture_output=True
    )
    assert completed.returncode == 0, completed.stderr


def test_attn_implementation_auto_resolution():
    inkling_cfg = SimpleNamespace(model_type="inkling2_loop")
    nested_inkling_cfg = SimpleNamespace(
        model_type="wrapper", text_config=SimpleNamespace(model_type="inkling2_loop")
    )
    no_sdpa_cfg = SimpleNamespace(model_type="custom_vlm", _supports_sdpa=False)
    nested_no_sdpa_cfg = SimpleNamespace(
        model_type="custom_vlm", text_config=SimpleNamespace(_supports_sdpa=False)
    )
    qwen_cfg = SimpleNamespace(model_type="qwen3_vl", _supports_sdpa=True)

    assert inkling.is_inkling_model(inkling_cfg)
    assert inkling.is_inkling_model(nested_inkling_cfg)
    assert not inkling.is_inkling_model(qwen_cfg)

    assert inkling.resolve_attn_implementation("auto", inkling_cfg) == "eager"
    assert inkling.resolve_attn_implementation("auto", nested_inkling_cfg) == "eager"
    assert inkling.resolve_attn_implementation("auto", no_sdpa_cfg) == "eager"
    assert inkling.resolve_attn_implementation("auto", nested_no_sdpa_cfg) == "eager"
    assert inkling.resolve_attn_implementation("auto", qwen_cfg) == "sdpa"

    assert inkling.resolve_attn_implementation("sdpa", inkling_cfg) == "sdpa"
    assert inkling.resolve_attn_implementation("eager", qwen_cfg) == "eager"
    with pytest.raises(ValueError, match="Unsupported attn_implementation"):
        inkling.resolve_attn_implementation("flash_attention_2", qwen_cfg)


class _FakeLinear:
    pass


class _FakeWrapper:
    pass


class _FakeModel:
    def __init__(self, modules: list[tuple[str, object]], config=None):
        self._modules = modules
        self.config = config

    def named_modules(self):
        return iter(self._modules)


def test_lora_target_selector_matches_inkling_120_modules_and_excludes_vision():
    modules: list[tuple[str, object]] = []
    for layer in range(24):
        prefix = f"model.language_model.layers.{layer}.self_attn"
        modules.append((f"{prefix}.q_proj", _FakeWrapper()))
        modules.append((f"{prefix}.q_proj.linear", _FakeLinear()))
        modules.append((f"{prefix}.k_proj", _FakeWrapper()))
        modules.append((f"{prefix}.k_proj.linear", _FakeLinear()))
        modules.append((f"{prefix}.v_proj", _FakeWrapper()))
        modules.append((f"{prefix}.v_proj.linear", _FakeLinear()))
        modules.append((f"{prefix}.o_proj", _FakeWrapper()))
        modules.append((f"{prefix}.o_proj.linear", _FakeLinear()))
        modules.append((f"{prefix}.o_proj.gate_proj", _FakeLinear()))
        modules.append((f"model.language_model.layers.{layer}.mlp.gate_proj", _FakeLinear()))
    modules.append(("model.visual.blocks.0.self_attn.q_proj.linear", _FakeLinear()))
    modules.append(("model.vision_tower.layers.0.self_attn.v_proj.linear", _FakeLinear()))

    model = _FakeModel(modules, config=SimpleNamespace(model_type="inkling2_loop"))

    def is_linear(mod):
        return isinstance(mod, _FakeLinear)

    targets, preset = inkling.select_lora_target_modules(
        model, preset="auto", linear_predicate=is_linear
    )
    assert preset == "inkling-attn"
    assert len(targets) == 120
    assert all("visual" not in name and "vision" not in name for name in targets)

    qv_targets, qv_preset = inkling.select_lora_target_modules(
        model, preset="inkling-qv", linear_predicate=is_linear
    )
    assert qv_preset == "inkling-qv"
    assert len(qv_targets) == 48
    assert all(
        name.endswith((".self_attn.q_proj.linear", ".self_attn.v_proj.linear"))
        for name in qv_targets
    )

    with pytest.raises(ValueError, match="No supported language-attention LoRA modules"):
        inkling.select_lora_target_modules(model, preset="qwen-qv", linear_predicate=is_linear)


def test_lora_target_selector_preserves_qwen_qv_behavior():
    modules = [
        ("model.language_model.layers.0.self_attn.q_proj", _FakeLinear()),
        ("model.language_model.layers.0.self_attn.k_proj", _FakeLinear()),
        ("model.language_model.layers.0.self_attn.v_proj", _FakeLinear()),
        ("model.language_model.layers.0.self_attn.o_proj", _FakeLinear()),
        ("model.visual.blocks.0.self_attn.q_proj", _FakeLinear()),
    ]
    model = _FakeModel(modules, config=SimpleNamespace(model_type="qwen3_vl"))
    targets, preset = inkling.select_lora_target_modules(
        model, preset="auto", linear_predicate=lambda mod: isinstance(mod, _FakeLinear)
    )
    assert preset == "qwen-qv"
    assert targets == [
        "model.language_model.layers.0.self_attn.q_proj",
        "model.language_model.layers.0.self_attn.v_proj",
    ]


def test_hf_to_vllm_key_remapping_and_manifest_verification(tmp_path):
    hf_dir = _synthetic_inkling_adapter_dir(tmp_path / "hf_adapter", layers=24, qv_only=False)
    vllm_dir = tmp_path / "vllm_adapter"
    result = inkling.remap_hf_lora_to_vllm(hf_dir, vllm_dir)

    assert result["tensor_count"] == 240
    assert result["target_modules"] == ["wq_du", "wk_dv", "wv_dv", "wo_ud", "gate_attn"]
    cfg = json.loads((vllm_dir / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfg["target_modules"] == ["wq_du", "wk_dv", "wv_dv", "wo_ud", "gate_attn"]

    vllm_raw = (vllm_dir / "adapter_model.safetensors").read_bytes()
    header_len = struct.unpack("<Q", vllm_raw[:8])[0]
    assert (8 + header_len) % 8 == 0
    header = json.loads(vllm_raw[8 : 8 + header_len].decode("utf-8"))
    assert header["__metadata__"] == {"format": "pt"}
    vllm_keys = [k for k in header if k != "__metadata__"]
    assert len(vllm_keys) == 240
    assert all(".model.llm." in k and ".model.language_model." not in k for k in vllm_keys)
    assert (
        "base_model.model.model.llm.layers.0.attn.wq_du.lora_A.weight" in vllm_keys
        and "base_model.model.model.llm.layers.23.attn.gate_attn.lora_B.weight" in vllm_keys
    )

    verified = inkling.verify_vllm_adapter_remap(vllm_dir, expected_hf_dir=hf_dir)
    assert verified["verified"] is True
    assert verified["tensor_count"] == 240
    assert verified["payload_sha256"] == result["payload_sha256"]

    with pytest.raises(FileExistsError):
        inkling.remap_hf_lora_to_vllm(hf_dir, vllm_dir)
    inkling.remap_hf_lora_to_vllm(hf_dir, vllm_dir, overwrite=True)

    weights_file = vllm_dir / "adapter_model.safetensors"
    original = weights_file.read_bytes()
    weights_file.write_bytes(original[:-1] + bytes([original[-1] ^ 0xFF]))
    with pytest.raises(ValueError, match="integrity mismatch"):
        inkling.verify_vllm_adapter_remap(vllm_dir, expected_hf_dir=hf_dir)
    weights_file.write_bytes(original)

    qv_hf = _synthetic_inkling_adapter_dir(tmp_path / "hf_qv", layers=4, qv_only=True)
    qv_vllm = tmp_path / "vllm_qv"
    qv_res = inkling.remap_hf_lora_to_vllm(qv_hf, qv_vllm)
    assert qv_res["tensor_count"] == 16
    assert qv_res["target_modules"] == ["wq_du", "wv_dv"]
    assert inkling.verify_vllm_adapter_remap(qv_vllm, expected_hf_dir=qv_hf)["verified"] is True


def test_remap_hf_lora_to_vllm_accepts_peft_019_minimized_target_modules_and_rejects_ambiguous(
    tmp_path,
):
    hf_dir = _synthetic_inkling_adapter_dir(tmp_path / "hf_peft019", layers=24, qv_only=False)
    cfg_path = hf_dir / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["peft_version"] = "0.19.1"
    cfg["target_modules"] = [
        "k_proj.linear",
        "o_proj.linear",
        "gate_proj",
        "q_proj.linear",
        "v_proj.linear",
    ]
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    vllm_dir = tmp_path / "vllm_peft019"
    result = inkling.remap_hf_lora_to_vllm(hf_dir, vllm_dir)
    assert result["tensor_count"] == 240
    assert result["target_modules"] == ["wq_du", "wk_dv", "wv_dv", "wo_ud", "gate_attn"]
    verified = inkling.verify_vllm_adapter_remap(vllm_dir, expected_hf_dir=hf_dir)
    assert verified["verified"] is True
    assert verified["tensor_count"] == 240

    assert inkling.remap_inkling_target_modules(["o_proj.gate_proj", "q_proj.linear"]) == [
        "wq_du",
        "gate_attn",
    ]
    assert inkling.remap_inkling_target_modules(["v_proj.linear", "q_proj.linear"]) == [
        "wq_du",
        "wv_dv",
    ]

    bad_cfg = dict(cfg, target_modules=["q_proj.linear", "v_proj.linear"])
    cfg_path.write_text(json.dumps(bad_cfg, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="disagrees with tensor keys"):
        inkling.remap_hf_lora_to_vllm(hf_dir, tmp_path / "vllm_mismatch")

    for bad_targets in (
        [],
        [""],
        ["linear"],
        ["q_proj"],
        ["down_proj"],
        ["mlp.gate_proj"],
        ["model.language_model.layers.0.mlp.gate_proj"],
        ["foo.k_proj.linear"],
        ["layers.0.q_proj.linear"],
        ["model.visual.blocks.0.self_attn.q_proj.linear"],
        ["model.vision_tower.layers.0.self_attn.o_proj.gate_proj"],
    ):
        with pytest.raises(ValueError):
            inkling.remap_inkling_target_modules(bad_targets)


@pytest.mark.parametrize(
    "bad_key",
    [
        "base_model.model.model.visual.blocks.0.self_attn.q_proj.linear.lora_A.weight",
        "base_model.model.model.layers.0.self_attn.q_proj.linear.lora_A.weight",
        "base_model.model.model.language_model.layers.0.mlp.up_proj.lora_A.weight",
        "",
    ],
)
def test_remap_inkling_lora_key_rejects_invalid_or_vision_keys(bad_key):
    with pytest.raises(ValueError):
        inkling.remap_inkling_lora_key(bad_key)


def test_remap_safetensors_rejects_corrupt_offsets():
    bad_header = json.dumps(
        {
            "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear.lora_A.weight": {
                "dtype": "F32",
                "shape": [2, 2],
                "data_offsets": [0, 32],
            }
        }
    ).encode("utf-8")
    raw = struct.pack("<Q", len(bad_header)) + bad_header + b"\x00" * 16
    with pytest.raises(ValueError, match="Out-of-bounds"):
        inkling.remap_safetensors_bytes(raw)


def test_reasoning_effort_and_system_turn_detection():
    assert inkling.normalize_reasoning_effort(None) is None
    for preset in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
        assert inkling.normalize_reasoning_effort(preset.upper()) == preset
    effort_num = inkling.normalize_reasoning_effort("0.2")
    assert effort_num == 0.2 and isinstance(effort_num, float)
    assert inkling.normalize_reasoning_effort(0.99) == 0.99
    assert inkling.normalize_reasoning_effort("0") == 0.0

    assert not inkling.is_thinking_enabled(None)
    assert inkling.is_thinking_enabled(None, is_inkling=True)
    assert not inkling.is_thinking_enabled("none", is_inkling=True)
    assert not inkling.is_thinking_enabled("0.0", is_inkling=True)
    assert not inkling.is_thinking_enabled(0.0, is_inkling=True)
    for preset in ("minimal", "low", "medium", "high", "xhigh", "max"):
        assert inkling.is_thinking_enabled(preset, is_inkling=True)
    assert inkling.is_thinking_enabled("0.2")

    for bad in ("", "nan", "inf", "-0.1", "1.0", 1.0, "1.5", "bogus", True):
        with pytest.raises(ValueError):
            inkling.normalize_reasoning_effort(bad)

    assert inkling.normalize_inkling_wire_effort(None) == "0.9"
    assert inkling.normalize_inkling_wire_effort("0") == "0"
    assert inkling.normalize_inkling_wire_effort("low") == "0.2"
    with pytest.raises(ValueError):
        inkling.normalize_inkling_wire_effort("invalid")

    assert inkling.detect_template_system_turn(
        "<|im_start|>system\nDefault<|im_end|><|im_start|>user\nHi"
    )
    assert inkling.detect_template_system_turn(
        "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>"
        "<|message_user|><|content_text|>Hi<|end_message|>"
    )
    assert not inkling.detect_template_system_turn(
        "<|message_user|><|content_text|>Hi<|end_message|>"
    )
    assert not inkling.detect_template_system_turn(
        "<|message_user|><|content_text|>Explain <|message_system|><|end_message|>"
    )


def test_inkling_chat_template_direct_vs_thinking_and_response_extraction():
    effort_map = {
        "none": 0.0,
        "minimal": 0.1,
        "low": 0.2,
        "medium": 0.7,
        "high": 0.9,
        "xhigh": 0.99,
        "max": 0.99,
    }
    observed_efforts: list[object] = []

    class RealInklingTemplateProcessor:
        def apply_chat_template(
            self, messages, *, tokenize, add_generation_prompt, reasoning_effort=None
        ):
            assert tokenize is False
            observed_efforts.append(reasoning_effort)
            if reasoning_effort is None:
                eff = 0.9
            elif isinstance(reasoning_effort, str):
                if reasoning_effort not in effort_map:
                    raise RuntimeError(
                        f"TemplateError: Unknown reasoning_effort: {reasoning_effort}"
                    )
                eff = effort_map[reasoning_effort]
            else:
                eff = float(reasoning_effort)
                if not (0.0 <= eff <= 0.99):
                    raise RuntimeError("TemplateError: reasoning_effort must be in [0.0, 0.99]")
            level_str = "0" if eff == 0.0 else str(eff)
            out = f"<|message_system|><|content_text|>Thinking effort level: {level_str}<|end_message|>"
            for msg in messages:
                if msg["role"] == "user":
                    out += f"<|message_user|><|content_text|>{msg['content']}<|end_message|>"
                elif msg["role"] == "assistant":
                    out += f"<|message_model|><|content_text|>{msg['content']}<|end_message|>"
            return out

    proc = RealInklingTemplateProcessor()
    user_msg = [{"role": "user", "content": "Solve 21 * 2"}]

    p_direct, f_direct = inkling.render_sft_pair(
        proc, user_msg, "def solve(): return 42", is_inkling=True, reasoning_effort="none"
    )
    assert p_direct.endswith("<|message_model|><|content_text|>")
    assert f_direct.startswith(p_direct)
    assert inkling.detect_template_system_turn(p_direct) is True

    p_zero = inkling.render_chat_prompt(proc, user_msg, is_inkling=True, reasoning_effort="0.0")
    assert p_zero.endswith("<|message_model|><|content_text|>")
    assert observed_efforts[-1] == 0.0 and isinstance(observed_efforts[-1], float)

    p_think = inkling.render_chat_prompt(proc, user_msg, is_inkling=True, reasoning_effort="0.2")
    assert observed_efforts[-1] == 0.2 and isinstance(observed_efforts[-1], float)
    assert "Thinking effort level: 0.2" in p_think
    assert p_think.endswith("<|end_message|>")
    assert "<|message_model|>" not in p_think

    p_medium = inkling.render_chat_prompt(
        proc, user_msg, is_inkling=True, reasoning_effort="medium"
    )
    assert observed_efforts[-1] == "medium"
    assert "Thinking effort level: 0.7" in p_medium
    assert p_medium.endswith("<|end_message|>")
    assert "<|message_model|>" not in p_medium

    p_default = inkling.render_chat_prompt(proc, user_msg, is_inkling=True, reasoning_effort=None)
    assert observed_efforts[-1] is None
    assert "Thinking effort level: 0.9" in p_default
    assert p_default.endswith("<|end_message|>")
    assert "<|message_model|>" not in p_default

    full_think = (
        "<|message_model|><|content_thinking|>Compute 21 * 2 = 42<|end_message|>"
        "<|message_model|><|content_text|>def solve():\n    return 42<|end_message|>"
        "<|content_model_end_sampling|>"
    )
    parsed = inkling.extract_inkling_response(full_think)
    assert parsed == {
        "text": "def solve():\n    return 42",
        "thinking": "Compute 21 * 2 = 42",
        "truncated_in_thinking": False,
    }

    trunc = "<|message_model|><|content_thinking|>Still factoring..."
    parsed_trunc = inkling.extract_inkling_response(trunc)
    assert parsed_trunc["text"] == ""
    assert parsed_trunc["thinking"] == "Still factoring..."
    assert parsed_trunc["truncated_in_thinking"] is True

    direct = "def solve():\n    return 42<|end_message|><|content_model_end_sampling|>"
    assert inkling.extract_inkling_response(direct) == {
        "text": "def solve():\n    return 42",
        "thinking": None,
        "truncated_in_thinking": False,
    }


def test_inkling_vision_max_length_validation():
    ink_cfg = SimpleNamespace(model_type="inkling2_loop")
    qwen_cfg = SimpleNamespace(model_type="qwen3_vl")

    with pytest.raises(ValueError, match="1296\\+ visual tokens"):
        inkling.validate_inkling_vision_budget(ink_cfg, vision=True, max_length=4096)
    info = inkling.validate_inkling_vision_budget(ink_cfg, vision=True, max_length=8192)
    assert info["image_pixel_budget_ignored"] is True
    assert info["min_expected_visual_tokens"] == 1296

    assert inkling.validate_inkling_vision_budget(ink_cfg, vision=False, max_length=4096) == {
        "image_pixel_budget_ignored": False
    }
    assert inkling.validate_inkling_vision_budget(qwen_cfg, vision=True, max_length=4096) == {
        "image_pixel_budget_ignored": False
    }


def test_inkling_prompts_multiturn_and_trace_parsing():
    assert inkling.expected_image_token_count(1440, 1440) == 36 * 36 == 1296

    vllm_p = inkling.build_inkling_vllm_prompt(
        "Solve 2+2", reasoning_effort="low", include_image=True
    )
    hf_p = inkling.build_inkling_hf_prompt("Solve 2+2", reasoning_effort="low", include_image=True)
    assert inkling.INKLING_IMAGE_PAD_TOKEN not in vllm_p
    assert inkling.INKLING_IMAGE_PAD_TOKEN in hf_p
    assert "Thinking effort level: 0.2" in vllm_p

    history = [
        {
            "final_text": "def solve():\n    return 3",
            "feedback_text": "Expected 4",
            "feedback_image": "diff1.png",
        },
        {
            "truncated_in_thinking": True,
            "code": "should_not_appear",
            "feedback_text": "Timed out",
        },
    ]
    mt_vllm, imgs_vllm = inkling.build_inkling_multiturn_vllm_prompt("Solve 2+2", history)
    mt_hf, imgs_hf = inkling.build_inkling_multiturn_hf_prompt("Solve 2+2", history)
    assert imgs_vllm == ["diff1.png"] and imgs_hf == ["diff1.png"]
    assert inkling.INKLING_IMAGE_PAD_TOKEN not in mt_vllm
    assert mt_hf.count(inkling.INKLING_IMAGE_PAD_TOKEN) == 2
    assert "def solve():\n    return 3" in mt_vllm
    assert "should_not_appear" not in mt_vllm
    assert inkling.TRUNCATED_HISTORY_PLACEHOLDER in mt_vllm

    # Trace parser + extract_code_block
    raw_trace = (
        "<|message_model|><|content_thinking|>Check arithmetic<|end_message|>"
        "<|message_model|><|content_text|>Answer:\n```python\nprint(4)\n```"
        "<|end_message|><|content_model_end_sampling|>"
    )
    parsed = inkling.parse_inkling_thinking_trace(raw_trace)
    assert parsed.ended_cleanly is True
    assert parsed.truncated_in_thinking is False
    assert parsed.thinking_text == "Check arithmetic"
    assert "Answer:" in parsed.final_text
    assert parsed.code == "print(4)"

    trunc_trace = inkling.parse_inkling_thinking_trace(
        "<|message_model|><|content_thinking|>still going", finish_reason="length"
    )
    assert trunc_trace.truncated_in_thinking is True
    assert trunc_trace.final_text == ""
    assert trunc_trace.code == ""
    assert trunc_trace.ended_cleanly is False

    assert inkling.extract_code_block("```rust\nfn main() {}\n```") == "fn main() {}"
    assert (
        inkling.extract_code_block("```rust\nfn main() {}\n```", languages=("python", "py"))
        == "```rust\nfn main() {}\n```"
    )
    assert inkling.extract_python_code("```py\nx = 1\n```") == "x = 1"


def test_verify_vllm_adapter_remap_and_remap_destination_symlink_hardening(tmp_path):
    hf_dir = _synthetic_inkling_adapter_dir(tmp_path / "hf_sym", layers=2, qv_only=True)
    vllm_ok = tmp_path / "vllm_ok"
    inkling.remap_hf_lora_to_vllm(hf_dir, vllm_ok)

    # 1. verify_vllm_adapter_remap rejects symlinked root directory
    vllm_link = tmp_path / "vllm_link"
    vllm_link.symlink_to(vllm_ok)
    with pytest.raises(ValueError, match="real directory"):
        inkling.verify_vllm_adapter_remap(vllm_link, expected_hf_dir=hf_dir)

    # 2. verify_vllm_adapter_remap rejects symlinked remap_manifest.json
    sym_manifest_dir = tmp_path / "vllm_sym_manifest"
    sym_manifest_dir.mkdir()
    for fname in ("adapter_model.safetensors", "adapter_config.json"):
        (sym_manifest_dir / fname).write_bytes((vllm_ok / fname).read_bytes())
    (sym_manifest_dir / "remap_manifest.json").symlink_to(vllm_ok / "remap_manifest.json")
    with pytest.raises(ValueError, match="remap_manifest.json"):
        inkling.verify_vllm_adapter_remap(sym_manifest_dir)

    # 3. verify_vllm_adapter_remap rejects symlinked member files
    sym_weights_dir = tmp_path / "vllm_sym_weights"
    sym_weights_dir.mkdir()
    (sym_weights_dir / "remap_manifest.json").write_bytes(
        (vllm_ok / "remap_manifest.json").read_bytes()
    )
    (sym_weights_dir / "adapter_config.json").write_bytes(
        (vllm_ok / "adapter_config.json").read_bytes()
    )
    (sym_weights_dir / "adapter_model.safetensors").symlink_to(
        vllm_ok / "adapter_model.safetensors"
    )
    with pytest.raises(ValueError, match="non-regular remapped adapter file"):
        inkling.verify_vllm_adapter_remap(sym_weights_dir)

    # 4. remap_hf_lora_to_vllm rejects dangling symlink when overwrite=False, replaces on overwrite=True
    dangling = tmp_path / "dangling_dest"
    dangling.symlink_to(tmp_path / "missing_target")
    with pytest.raises(FileExistsError):
        inkling.remap_hf_lora_to_vllm(hf_dir, dangling, overwrite=False)
    inkling.remap_hf_lora_to_vllm(hf_dir, dangling, overwrite=True)
    assert not dangling.is_symlink() and dangling.is_dir()
    assert inkling.verify_vllm_adapter_remap(dangling, expected_hf_dir=hf_dir)["verified"] is True

    # 5. remap_hf_lora_to_vllm handles symlink to existing directory without deleting target contents
    preserved_dir = tmp_path / "preserved_target"
    preserved_dir.mkdir()
    marker = preserved_dir / "keep.txt"
    marker.write_text("keep", encoding="utf-8")
    sym_existing = tmp_path / "sym_existing"
    sym_existing.symlink_to(preserved_dir)
    with pytest.raises(FileExistsError):
        inkling.remap_hf_lora_to_vllm(hf_dir, sym_existing, overwrite=False)
    inkling.remap_hf_lora_to_vllm(hf_dir, sym_existing, overwrite=True)
    assert not sym_existing.is_symlink() and sym_existing.is_dir()
    assert marker.read_text(encoding="utf-8") == "keep"
    assert (
        inkling.verify_vllm_adapter_remap(sym_existing, expected_hf_dir=hf_dir)["verified"] is True
    )

    # 6. remap_hf_lora_to_vllm handles regular file destination with overwrite=True
    regular_file = tmp_path / "regular_dest"
    regular_file.write_text("stale", encoding="utf-8")
    with pytest.raises(FileExistsError):
        inkling.remap_hf_lora_to_vllm(hf_dir, regular_file, overwrite=False)
    inkling.remap_hf_lora_to_vllm(hf_dir, regular_file, overwrite=True)
    assert regular_file.is_dir()
    assert (
        inkling.verify_vllm_adapter_remap(regular_file, expected_hf_dir=hf_dir)["verified"] is True
    )
