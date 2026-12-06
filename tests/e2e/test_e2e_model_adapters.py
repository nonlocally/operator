"""E2E-M2 tests for F3 (Multi-Family Model Adapters & Inkling Helpers)."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

from nlop import inkling, model_families, verify_prompt_token_alignment
from nlop.inkling import (
    INKLING_DIRECT_GENERATION_PREFIX,
    INKLING_END_SAMPLING_TOKEN,
    INKLING_IMAGE_PAD_TOKEN,
    INKLING_TEXT_MARKER,
    INKLING_THINKING_MARKER,
    normalize_reasoning_effort,
    select_lora_target_modules,
)
from nlop.model_families import (
    CONCRETE_MODEL_FAMILIES,
    INKLING2_LOOP_ADAPTER,
    INKLING_VLLM_EXPORT_FORMAT,
    NATIVE_VLLM_EXPORT_FORMAT,
    QWEN35_MOE_ADAPTER,
    ModelFamilyProtocol,
    build_image_processor_kwargs,
    detect_model_family,
    export_vllm_adapter,
    resolve_model_family,
    should_dequantize_fp8,
    verify_vllm_adapter_export,
)
from nlop.rl_lora.vllm_backend import VLLMRolloutError

# ---------------------------------------------------------------------------
# Tier 1 — Feature Coverage (6 tests)
# ---------------------------------------------------------------------------


def test_e2e_f3_t1_01_registry_completeness_and_detect_model_family_all_five(tmp_path: Path):
    expected = ("inkling2_loop", "inkling2", "qwen3_5", "qwen3_5_moe", "qwen4_moe", "glm5_next")
    assert set(CONCRETE_MODEL_FAMILIES) == set(expected)

    for family_name in expected:
        # Top-level config.json on disk
        wdir = tmp_path / f"weights_{family_name}"
        wdir.mkdir()
        (wdir / "config.json").write_text(json.dumps({"model_type": family_name}), encoding="utf-8")
        adapter_disk = resolve_model_family("auto", weights_dir=wdir)
        assert adapter_disk.name == family_name
        assert isinstance(adapter_disk, ModelFamilyProtocol)

        # Nested text_config dict / object
        nested_cfg = SimpleNamespace(
            model_type="vlm_wrapper", text_config={"model_type": family_name}
        )
        adapter_nested = detect_model_family(nested_cfg)
        assert adapter_nested is adapter_disk


def test_e2e_f3_t1_02_render_chat_prompt_and_sft_pair_prompt_prefix_invariance(
    fake_chat_processor_factory,
):
    msgs = [{"role": "user", "content": "Compute 2 + 2."}]

    # Inkling direct (effort=0.0) & thinking (effort=0.2)
    ink_proc = fake_chat_processor_factory("inkling2_loop")
    direct_prompt = INKLING2_LOOP_ADAPTER.render_chat_prompt(ink_proc, msgs, reasoning_effort=0.0)
    assert direct_prompt.endswith(INKLING_DIRECT_GENERATION_PREFIX)
    p_dir, f_dir = INKLING2_LOOP_ADAPTER.render_sft_pair(ink_proc, msgs, "4", reasoning_effort=0.0)
    assert f_dir.startswith(p_dir)

    p_think, f_think = INKLING2_LOOP_ADAPTER.render_sft_pair(
        ink_proc, msgs, "4", reasoning_effort=0.2
    )
    assert f_think.startswith(p_think)

    # Raw completion avoids doubled EOS
    _, f_raw_eos = INKLING2_LOOP_ADAPTER.render_sft_pair(
        ink_proc,
        msgs,
        f"4{INKLING_END_SAMPLING_TOKEN}",
        reasoning_effort=0.2,
        raw_completion=True,
    )
    assert f_raw_eos.count(INKLING_END_SAMPLING_TOKEN) == 1

    # Qwen3.5 & Qwen3.5-MoE: no doubled newline merge at prompt boundary
    qwen_proc = fake_chat_processor_factory("qwen3_5")
    for fam in ("qwen3_5", "qwen3_5_moe"):
        adapter = resolve_model_family(fam)
        p_q, f_q = adapter.render_sft_pair(
            qwen_proc, msgs, "\n\n4", enable_thinking=True, raw_completion=True
        )
        assert f_q.startswith(p_q)
        assert not f_q[len(p_q) :].startswith("\n")
        assert f_q.endswith("<|im_end|>")
        assert f_q.count("<|im_end|>") == 2  # 1 user turn + 1 assistant EOS

    # GLM-5
    glm_proc = fake_chat_processor_factory("glm5_next")
    glm_adapter = resolve_model_family("glm5_next")
    p_g, f_g = glm_adapter.render_sft_pair(glm_proc, msgs, "4", enable_thinking=True)
    assert f_g.startswith(p_g)
    assert p_g.startswith("[gMASK]<sop>")


def test_e2e_f3_t1_03_build_hf_prompt_for_rl_and_verify_prompt_token_alignment(
    fake_chat_processor_factory,
):
    ink_proc = fake_chat_processor_factory("inkling2_loop")
    hf_p, vllm_p = INKLING2_LOOP_ADAPTER.build_hf_prompt_for_rl(
        ink_proc, "Describe the scene.", include_image=True, reasoning_effort="0.2"
    )
    assert INKLING_IMAGE_PAD_TOKEN in hf_p
    assert INKLING_IMAGE_PAD_TOKEN not in vllm_p

    qwen_proc = fake_chat_processor_factory("qwen3_5")
    q_hf, q_vllm = resolve_model_family("qwen3_5").build_hf_prompt_for_rl(
        qwen_proc, "Solve x^2 = 9.", include_image=False, enable_thinking=True
    )
    assert q_hf == q_vllm

    assert verify_prompt_token_alignment([1, 200005, 200054, 10], [1, 200005, 200054, 10]) is None


def test_e2e_f3_t1_04_parse_thinking_trace_inkling_and_xml_formats():
    ink_adapter = resolve_model_family("inkling2_loop")
    ink_raw = (
        f"{INKLING_THINKING_MARKER}draft code{INKLING_TEXT_MARKER}"
        "First:\n```python\nx = 1\n```\nFinal:\n```python\ndef ans(): return 42\n```"
        f"{INKLING_END_SAMPLING_TOKEN}"
    )
    parsed_ink = ink_adapter.parse_thinking_trace(ink_raw)
    assert parsed_ink.truncated_in_thinking is False
    assert parsed_ink.ended_cleanly is True
    assert INKLING_END_SAMPLING_TOKEN not in parsed_ink.final_text
    assert parsed_ink.code == "def ans(): return 42"

    # Unfenced code / text fallback
    ink_unfenced = (
        f"{INKLING_THINKING_MARKER}reason{INKLING_TEXT_MARKER}x = 7{INKLING_END_SAMPLING_TOKEN}"
    )
    parsed_unf = ink_adapter.parse_thinking_trace(ink_unfenced)
    assert parsed_unf.final_text == "x = 7"
    assert parsed_unf.code == "x = 7"
    assert parsed_unf.ended_cleanly is True

    # XML <think> format with trailing stop tokens
    qwen_adapter = resolve_model_family("qwen3_5_moe")
    xml_raw = "<think>step 1</think>\n```py\nprint(42)\n```<|im_end|>"
    parsed_xml = qwen_adapter.parse_thinking_trace(xml_raw)
    assert parsed_xml.truncated_in_thinking is False
    assert parsed_xml.ended_cleanly is True
    assert "<|im_end|>" not in parsed_xml.final_text
    assert parsed_xml.code == "print(42)"

    glm_adapter = resolve_model_family("glm5_next")
    parsed_glm = glm_adapter.parse_thinking_trace("thought</think>\n42<|endoftext|>")
    assert parsed_glm.final_text == "42"
    assert parsed_glm.ended_cleanly is True


def test_e2e_f3_t1_05_fp8_auto_dequant_and_image_processor_kwargs():
    fp8_top = {"quantization_config": {"quant_method": "fp8"}}
    fp8_nested = {"text_config": {"quantization_config": {"quant_method": "fp8"}}}
    bf16_cfg = {"torch_dtype": "bfloat16"}

    assert should_dequantize_fp8("auto", fp8_top) is True
    assert should_dequantize_fp8("auto", fp8_nested) is True
    assert should_dequantize_fp8("auto", bf16_cfg) is False
    assert should_dequantize_fp8("native", fp8_top) is False

    assert build_image_processor_kwargs("inkling2_loop", image_resolution="native") == {}
    assert build_image_processor_kwargs("inkling2", image_resolution="budget") == {}
    assert build_image_processor_kwargs("qwen3_5_moe", image_resolution="native") == {
        "size": {"shortest_edge": 65536, "longest_edge": 16777216}
    }
    assert build_image_processor_kwargs(
        "glm5_next", image_resolution="budget", max_image_pixels=4096
    ) == {"size": {"shortest_edge": 3136, "longest_edge": 4096}}


def test_e2e_f3_t1_06_export_and_verify_vllm_adapter_inkling_remap_and_native(
    tmp_path: Path, synthetic_hf_adapter_dir
):
    # Inkling2Loop: both full 5-projection paths and PEFT-minimized target_modules
    for minimized in (False, True):
        tag = "min" if minimized else "full"
        hf_dir = synthetic_hf_adapter_dir(
            tmp_path / f"hf_ink_{tag}", family="inkling2_loop", minimized_targets=minimized
        )
        vllm_dir = tmp_path / f"vllm_ink_{tag}"
        exp = export_vllm_adapter(hf_dir, vllm_dir, "inkling2_loop")
        assert exp["format"] == INKLING_VLLM_EXPORT_FORMAT
        assert set(exp["target_modules"]) == {"wq_du", "wk_dv", "wv_dv", "wo_ud", "gate_attn"}

        raw_bytes = (vllm_dir / "adapter_model.safetensors").read_bytes()
        header_len = struct.unpack("<Q", raw_bytes[:8])[0]
        header = json.loads(raw_bytes[8 : 8 + header_len].decode("utf-8"))
        tensor_keys = [k for k in header if k != "__metadata__"]
        assert all(".model.llm." in k and ".model.language_model." not in k for k in tensor_keys)

        ver = verify_vllm_adapter_export(vllm_dir, "inkling2_loop", expected_hf_dir=hf_dir)
        assert ver["verified"] is True
        assert ver["payload_sha256"] == exp["payload_sha256"]

    # Native Qwen3.5-MoE pass-through
    hf_qwen = synthetic_hf_adapter_dir(tmp_path / "hf_qwen", family="qwen3_5_moe")
    vllm_qwen = tmp_path / "vllm_qwen"
    exp_q = QWEN35_MOE_ADAPTER.export_vllm_adapter(hf_qwen, vllm_qwen)
    assert exp_q["format"] == NATIVE_VLLM_EXPORT_FORMAT
    assert (vllm_qwen / "adapter_model.safetensors").read_bytes() == (
        hf_qwen / "adapter_model.safetensors"
    ).read_bytes()
    ver_q = QWEN35_MOE_ADAPTER.verify_vllm_adapter_export(vllm_qwen, expected_hf_dir=hf_qwen)
    assert ver_q["verified"] is True
    assert ver_q["payload_sha256"] == exp_q["payload_sha256"]


# ---------------------------------------------------------------------------
# Tier 2 — Boundary & Corner Cases (6 tests)
# ---------------------------------------------------------------------------


def test_e2e_f3_t2_01_truncation_in_thinking_safety_invariant():
    xml_adapter = resolve_model_family("qwen3_5_moe")
    ink_adapter = resolve_model_family("inkling2_loop")

    # (a) Unclosed <think> with prefilled_open=True
    r_a = xml_adapter.parse_thinking_trace("partial reasoning without close", prefilled_open=True)
    # (b) Second unclosed <think> after an earlier closed block
    r_b = xml_adapter.parse_thinking_trace(
        "<think>a</think>ok<think>unclosed", prefilled_open=False
    )
    # (c) Inkling thinking marker with no content_text marker
    r_c = ink_adapter.parse_thinking_trace(f"{INKLING_THINKING_MARKER}def exploit(): pass")
    # (d) finish_reason="length" with otherwise valid text still marks ended_cleanly=False
    r_d = xml_adapter.parse_thinking_trace("<think>done</think>\nanswer", finish_reason="length")

    for res in (r_a, r_b, r_c):
        assert res.truncated_in_thinking is True
        assert res.final_text == ""
        assert res.code == ""
        assert res.ended_cleanly is False
    assert r_d.ended_cleanly is False


def test_e2e_f3_t2_02_resolve_model_family_fails_closed_on_unregistered_model_type():
    with pytest.raises(ValueError, match="Cannot auto-detect"):
        resolve_model_family(
            "auto",
            config={"model_type": "unknown_arch_99"},
            default_fallback="qwen3_5",
        )


def test_e2e_f3_t2_03_verify_prompt_token_alignment_catches_inkling_seed_pad_off_by_one():
    vllm_ids = [1, 200005, 200054, 200054, 2]
    hf_ids = [1, 200005, 200054, 2]
    with pytest.raises(VLLMRolloutError, match="200054"):
        verify_prompt_token_alignment(vllm_ids, hf_ids)


def test_e2e_f3_t2_04_select_lora_and_export_reject_vision_keys_and_malformed_safetensors(
    tmp_path: Path, synthetic_hf_adapter_dir
):
    # (a) Model with only vision modules -> ValueError
    class _FakeLinear:
        pass

    class _VisionOnlyModel:
        config = SimpleNamespace(model_type="qwen3_5")

        def named_modules(self):
            return iter([("model.visual.self_attn.q_proj", _FakeLinear())])

    with pytest.raises(ValueError):
        select_lora_target_modules(
            _VisionOnlyModel(),
            preset="auto",
            linear_predicate=lambda m: isinstance(m, _FakeLinear),
        )

    # (b) Safetensors containing vision key -> ValueError without creating vllm_dir
    hf_vis = synthetic_hf_adapter_dir(
        tmp_path / "hf_vis", family="inkling2_loop", include_vision_key=True
    )
    vllm_vis = tmp_path / "vllm_vis"
    with pytest.raises(ValueError, match="[Vv]ision"):
        export_vllm_adapter(hf_vis, vllm_vis, "inkling2_loop")
    assert not vllm_vis.exists()

    # (c) Truncated / overlapping safetensors header -> ValueError without creating vllm_dir
    hf_bad = synthetic_hf_adapter_dir(tmp_path / "hf_bad", family="inkling2_loop")
    (hf_bad / "adapter_model.safetensors").write_bytes(b"\x10\x00\x00\x00\x00\x00\x00\x00{bad")
    vllm_bad = tmp_path / "vllm_bad"
    with pytest.raises(ValueError):
        export_vllm_adapter(hf_bad, vllm_bad, "inkling2_loop")
    assert not vllm_bad.exists()


def test_e2e_f3_t2_05_verify_vllm_adapter_export_detects_tampering_mismatch_and_symlinks(
    tmp_path: Path, synthetic_hf_adapter_dir
):
    hf_dir = synthetic_hf_adapter_dir(tmp_path / "hf_src", family="inkling2_loop")
    vllm_dir = tmp_path / "vllm_ok"
    export_vllm_adapter(hf_dir, vllm_dir, "inkling2_loop")

    # Tampered safetensors byte
    tampered_dir = tmp_path / "vllm_tampered"
    export_vllm_adapter(hf_dir, tampered_dir, "inkling2_loop")
    w_path = tampered_dir / "adapter_model.safetensors"
    orig = w_path.read_bytes()
    w_path.write_bytes(orig[:-1] + bytes([orig[-1] ^ 0xFF]))
    with pytest.raises(ValueError, match="integrity mismatch"):
        verify_vllm_adapter_export(tampered_dir, "inkling2_loop", expected_hf_dir=hf_dir)

    # Target modules mismatch vs expected_hf_dir
    other_hf = synthetic_hf_adapter_dir(
        tmp_path / "hf_other",
        family="inkling2_loop",
        seed_offset=9.0,
    )
    with pytest.raises(ValueError):
        verify_vllm_adapter_export(vllm_dir, "inkling2_loop", expected_hf_dir=other_hf)

    # Symlink directory & symlink file rejection
    sym_dir = tmp_path / "vllm_symlink"
    sym_dir.symlink_to(vllm_dir)
    with pytest.raises(ValueError, match="real directory"):
        verify_vllm_adapter_export(sym_dir, "inkling2_loop")

    sym_file_dir = tmp_path / "vllm_sym_file"
    export_vllm_adapter(hf_dir, sym_file_dir, "inkling2_loop")
    (sym_file_dir / "adapter_model.safetensors").unlink()
    (sym_file_dir / "adapter_model.safetensors").symlink_to(vllm_dir / "adapter_model.safetensors")
    with pytest.raises(ValueError):
        verify_vllm_adapter_export(sym_file_dir, "inkling2_loop")


def test_e2e_f3_t2_06_normalize_reasoning_effort_and_image_kwargs_invalid_inputs():
    for bad_effort in (True, -0.1, 1.0, float("nan"), ""):
        with pytest.raises(ValueError):
            normalize_reasoning_effort(bad_effort)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        build_image_processor_kwargs("qwen3_5_moe", image_resolution="budget", max_image_pixels=100)

    # Verify unused inkling / model_families imports work consistently
    assert inkling.normalize_reasoning_effort("medium") == "medium"
    assert model_families.resolve_effective_r3_mode("replay", "qwen3_5") == "off"
