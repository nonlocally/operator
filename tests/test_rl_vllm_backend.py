"""CPU unit tests for nlop.rl_lora.vllm_backend and nlop.rl_lora.vllm_worker.

Every test runs purely on CPU without GPUs, vLLM, or containers.
Torch, NumPy, and safetensors tests execute directly in the test environment;
pure-Python reference tests verify numerical and wire contracts independently.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from nlop import inkling as nlop_inkling
from nlop import model_families as nlop_mf
from nlop.rl_lora import vllm_backend, vllm_worker
from nlop.rl_lora.vllm_backend import (
    CONTENT_IMAGE,
    CONTENT_MODEL_END_SAMPLING,
    CONTENT_TEXT,
    CONTENT_THINKING,
    END_MESSAGE,
    GLM5_FLASH_LAYOUT,
    INKLING2_MINI_LAYOUT,
    INKLING2_SMALL_LAYOUT,
    INKLING_EOS_TOKEN_ID,
    INKLING_IMAGE_PAD_ID,
    MESSAGE_MODEL,
    QWEN35_MOE_35B_LAYOUT,
    InklingLoopLayout,
    MoERoutingLayout,
    OffPolicyCorrectionConfig,
    ParsedThinkingTrace,
    RolloutSamplingContract,
    VLLMHttpRolloutBackend,
    VLLMLoRASyncManager,
    VLLMOfflineRolloutBackend,
    VLLMRolloutError,
    VLLMServerConfig,
    build_inkling_hf_prompt,
    build_inkling_multiturn_hf_prompt,
    build_inkling_multiturn_vllm_prompt,
    build_inkling_vllm_prompt,
    build_vllm_server_command,
    cross_engine_parity_diagnostics,
    decode_npy_bytes,
    decode_routed_experts_b64,
    encode_npy_bytes_u8,
    encode_npy_bytes_u16,
    expected_image_token_count,
    extract_code_block,
    extract_python_code,
    history_clean_text,
    infer_vllm_target_modules,
    normalize_inkling_wire_effort,
    normalize_reasoning_effort,
    parse_inkling_thinking_trace,
    r3_snapshot_to_vllm_routed_experts,
    remap_adapter_dir_hf_to_vllm,
    remap_lora_key_hf_to_vllm,
    remap_lora_key_vllm_to_hf,
    tis_clipped_policy_loss,
    tis_clipped_policy_loss_reference,
    validate_routed_experts_shape,
    verify_prompt_token_alignment,
    vllm_routed_experts_to_r3_snapshot,
)
from nlop.rl_lora.vllm_worker import (
    VLLMGRPOEngine,
    coerce_routed_experts_dtype,
    dispatch_worker_request,
    is_candidate_truncated,
)
from nlop.rl_lora.vllm_worker import (
    arguments as worker_arguments,
)

# ---------------------------------------------------------------------------
# Lazy-import hygiene & shared-core re-export identity
# ---------------------------------------------------------------------------


def test_importing_vllm_modules_pulls_no_heavy_dependencies():
    probe = (
        "import sys\n"
        "import nlop.rl_lora.vllm_backend\n"
        "import nlop.rl_lora.vllm_worker\n"
        "forbidden = {\n"
        "    'torch', 'numpy', 'vllm', 'transformers', 'peft', 'safetensors',\n"
        "    'PIL', 'wandb', 'scipy', 'pyarrow',\n"
        "}\n"
        "loaded = sorted(name for name in sys.modules if name.split('.')[0] in forbidden)\n"
        "print(loaded)\n"
    )
    src_root = str(Path(vllm_backend.__file__).resolve().parents[2])
    env = {**os.environ, "PYTHONPATH": src_root}
    output = subprocess.check_output([sys.executable, "-c", probe], env=env, text=True)
    assert output.strip() == "[]"


def test_reexports_match_model_families_and_inkling_without_duplication():
    assert MoERoutingLayout is nlop_mf.MoERoutingLayout
    assert InklingLoopLayout is nlop_mf.InklingLoopLayout
    assert INKLING2_MINI_LAYOUT is nlop_mf.INKLING2_MINI_LAYOUT
    assert INKLING2_SMALL_LAYOUT is nlop_mf.INKLING2_SMALL_LAYOUT
    assert QWEN35_MOE_35B_LAYOUT is nlop_mf.QWEN35_MOE_35B_LAYOUT
    assert GLM5_FLASH_LAYOUT is nlop_mf.GLM5_FLASH_LAYOUT

    assert ParsedThinkingTrace is nlop_inkling.ParsedThinkingTrace
    assert extract_code_block is nlop_inkling.extract_code_block
    assert extract_python_code is nlop_inkling.extract_python_code
    assert parse_inkling_thinking_trace is nlop_inkling.parse_inkling_thinking_trace
    assert expected_image_token_count is nlop_inkling.expected_image_token_count
    assert history_clean_text is nlop_inkling.history_clean_text
    assert build_inkling_vllm_prompt is nlop_inkling.build_inkling_vllm_prompt
    assert build_inkling_hf_prompt is nlop_inkling.build_inkling_hf_prompt
    assert build_inkling_multiturn_vllm_prompt is nlop_inkling.build_inkling_multiturn_vllm_prompt
    assert build_inkling_multiturn_hf_prompt is nlop_inkling.build_inkling_multiturn_hf_prompt
    assert normalize_inkling_wire_effort is nlop_inkling.normalize_inkling_wire_effort
    assert normalize_reasoning_effort is nlop_inkling.normalize_inkling_wire_effort


# ---------------------------------------------------------------------------
# Looped & hybrid MoE layouts, .npy u8/u16 codecs & R3 bijection
# ---------------------------------------------------------------------------


def test_inkling2_mini_loop_layout_48_visits():
    layout = INKLING2_MINI_LAYOUT
    assert layout.num_hidden_layers == 24
    assert layout.num_layer_visits == 48
    assert layout.routed_experts_dtype_name == "uint8"
    assert layout.routed_experts_bytes_per_token == 48 * 8

    assert layout.layer_visit_ids(0) == (0,)
    assert layout.layer_visit_ids(5) == (5,)
    assert layout.layer_visit_ids(6) == (6, 18, 30)
    assert layout.layer_visit_ids(17) == (17, 29, 41)
    assert layout.layer_visit_ids(18) == (42,)
    assert layout.layer_visit_ids(23) == (47,)

    schedule = layout.execution_schedule()
    assert len(schedule) == 48
    for layer_id in range(24):
        for pass_idx, visit_id in enumerate(layout.layer_visit_ids(layer_id)):
            assert layout.visit_to_layer_pass(visit_id) == (layer_id, pass_idx)
            assert schedule[visit_id] == (layer_id, pass_idx)


def _synthetic_routed_experts(
    t_fwd: int, visits: int = 48, topk: int = 8, num_experts: int = 128
) -> list[list[list[int]]]:
    return [
        [[(t * 7 + v * 11 + k) % num_experts for k in range(topk)] for v in range(visits)]
        for t in range(t_fwd)
    ]


def test_npy_codec_roundtrips_and_matches_numpy():
    arr = _synthetic_routed_experts(t_fwd=5)
    raw = encode_npy_bytes_u8(arr)
    shape, descr, flat = decode_npy_bytes(raw)
    assert shape == (5, 48, 8)
    assert descr == "|u1"
    assert len(flat) == 5 * 48 * 8

    encoded = base64.b64encode(raw).decode("ascii")
    dec_shape, nested = decode_routed_experts_b64(encoded)
    assert dec_shape == (5, 48, 8)
    assert nested == arr

    import numpy as np

    np_loaded = np.load(io.BytesIO(raw))
    assert np_loaded.shape == (5, 48, 8)
    assert np_loaded.dtype == np.uint8
    assert np_loaded.tolist() == arr

    for dtype in (np.uint8, np.uint16, np.int32):
        buf = io.BytesIO()
        np.save(buf, np.array(arr, dtype=dtype))
        d_shape, d_nested = decode_routed_experts_b64(
            base64.b64encode(buf.getvalue()).decode("ascii")
        )
        assert d_shape == (5, 48, 8)
        assert d_nested == arr


def test_npy_u16_codec_and_glm5_flash_layout_roundtrip():
    layout = GLM5_FLASH_LAYOUT
    assert layout.num_hidden_layers == 45
    assert layout.num_moe_layers == 42
    assert layout.num_experts == 288
    assert layout.routed_experts_dtype_name == "uint16"
    assert layout.routed_experts_bytes_per_token == 45 * 8 * 2

    arr = _synthetic_routed_experts(t_fwd=4, visits=45, topk=8, num_experts=288)
    # Force expert IDs > 255 in MoE visits and arbitrary values in dense prefix layers 0..2.
    for t in range(4):
        for v in range(3, 45):
            arr[t][v][0] = 256 + ((t + v) % 32)
        for v in range(3):
            arr[t][v] = [0] * 8

    raw = encode_npy_bytes_u16(arr)
    shape, descr, _ = decode_npy_bytes(raw)
    assert shape == (4, 45, 8)
    assert descr == "<u2"

    b64 = base64.b64encode(raw).decode("ascii")
    dec_shape, decoded = decode_routed_experts_b64(b64)
    assert dec_shape == (4, 45, 8)
    assert decoded == arr

    import numpy as np

    np_loaded = np.load(io.BytesIO(raw))
    assert np_loaded.dtype == np.uint16
    assert np_loaded.tolist() == arr

    router_keys = [1000 + i for i in range(42)]
    snap = vllm_routed_experts_to_r3_snapshot(
        decoded, router_keys_by_layer=router_keys, layout=layout
    )
    assert len(snap) == 42
    assert snap[(router_keys[0], 0)] == [arr[t][3] for t in range(4)]
    assert snap[(router_keys[41], 0)] == [arr[t][44] for t in range(4)]

    reconstructed = r3_snapshot_to_vllm_routed_experts(
        snap, router_keys_by_layer=router_keys, layout=layout
    )
    assert reconstructed == arr

    with pytest.raises(ValueError, match="uint8 value out of range"):
        encode_npy_bytes_u8([[[256]]])
    with pytest.raises(ValueError, match="uint16 value out of range"):
        encode_npy_bytes_u16([[[65536]]])


def test_npy_decoder_rejects_corrupt_truncated_and_bad_base64():
    with pytest.raises(ValueError, match="magic"):
        decode_npy_bytes(b"not-a-npy-file")
    valid = encode_npy_bytes_u8(_synthetic_routed_experts(2))
    with pytest.raises(ValueError, match="Truncated"):
        decode_npy_bytes(valid[:-5])
    with pytest.raises(VLLMRolloutError, match="base64"):
        decode_routed_experts_b64("!!!not_base64!!!")


def test_vllm_routed_experts_r3_snapshot_bijection_with_custom_router_indices():
    arr = _synthetic_routed_experts(t_fwd=6)
    router_keys = [100 + i * 10 for i in range(24)]
    snap = vllm_routed_experts_to_r3_snapshot(arr, router_keys_by_layer=router_keys)
    assert len(snap) == 48
    for pass_idx, visit_id in enumerate((6, 18, 30)):
        expected_rows = [arr[t][visit_id] for t in range(6)]
        assert snap[(router_keys[6], pass_idx)] == expected_rows
    assert snap[(router_keys[23], 0)] == [arr[t][47] for t in range(6)]

    reconstructed = r3_snapshot_to_vllm_routed_experts(snap, router_keys_by_layer=router_keys)
    assert reconstructed == arr


def test_routed_experts_shape_validation_enforces_t_minus_1_and_full_sequence():
    validate_routed_experts_shape(
        (13, 48, 8), prompt_tokens=10, completion_tokens=4, prompt_start=0
    )
    with pytest.raises(VLLMRolloutError, match="shape mismatch"):
        validate_routed_experts_shape((14, 48, 8), prompt_tokens=10, completion_tokens=4)
    with pytest.raises(VLLMRolloutError, match="prompt_start=0"):
        validate_routed_experts_shape(
            (3, 48, 8),
            prompt_tokens=10,
            completion_tokens=4,
            prompt_start=10,
            require_full_sequence=True,
        )
    validate_routed_experts_shape(
        (3, 48, 8),
        prompt_tokens=10,
        completion_tokens=4,
        prompt_start=10,
        require_full_sequence=False,
    )


# ---------------------------------------------------------------------------
# HF <-> vLLM LoRA key remapping & atomic adapter staging
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "hf_key,vllm_key",
    [
        (
            "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear.lora_A.weight",
            "base_model.model.model.llm.layers.0.attn.wq_du.lora_A.weight",
        ),
        (
            "base_model.model.model.language_model.layers.6.self_attn.k_proj.linear.lora_B.weight",
            "base_model.model.model.llm.layers.6.attn.wk_dv.lora_B.weight",
        ),
        (
            "base_model.model.model.language_model.layers.12.self_attn.v_proj.linear.lora_A.weight",
            "base_model.model.model.llm.layers.12.attn.wv_dv.lora_A.weight",
        ),
        (
            "base_model.model.model.language_model.layers.17.self_attn.o_proj.linear.lora_B.weight",
            "base_model.model.model.llm.layers.17.attn.wo_ud.lora_B.weight",
        ),
        (
            "base_model.model.model.language_model.layers.23.self_attn.o_proj.gate_proj.lora_A.weight",
            "base_model.model.model.llm.layers.23.attn.gate_attn.lora_A.weight",
        ),
        (
            "base_model.model.model.language_model.layers.5.self_attn.relative_position_bias.linear.lora_A.weight",
            "base_model.model.model.llm.layers.5.attn.wr_du.lora_A.weight",
        ),
        (
            "base_model.model.model.language_model.layers.5.self_attn.sink_proj.lora_B.weight",
            "base_model.model.model.llm.layers.5.attn.attn_sink_proj.lora_B.weight",
        ),
    ],
)
def test_lora_key_remapping_is_exact_bijection_across_all_7_attention_targets(hf_key, vllm_key):
    assert remap_lora_key_hf_to_vllm(hf_key) == vllm_key
    assert remap_lora_key_vllm_to_hf(vllm_key) == hf_key


def test_quantized_moe_expert_lora_keys_are_rejected_unless_bf16_experts_enabled():
    expert_key = "base_model.model.model.llm.layers.0.mlp.experts.w13_weight.lora_A.weight"
    with pytest.raises(ValueError, match="supports_lora=False"):
        remap_lora_key_hf_to_vllm(expert_key)
    assert remap_lora_key_hf_to_vllm(expert_key, allow_bf16_experts=True) == expert_key


def test_atomic_adapter_dir_remapping_writes_config_and_manifest(tmp_path):
    hf_dir = tmp_path / "hf_step_001"
    hf_dir.mkdir()
    sample_tensors = {
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear.lora_A.weight": [
            1,
            2,
        ],
        "base_model.model.model.language_model.layers.0.self_attn.k_proj.linear.lora_A.weight": [
            3,
            4,
        ],
        "base_model.model.model.language_model.layers.0.self_attn.v_proj.linear.lora_A.weight": [
            5,
            6,
        ],
        "base_model.model.model.language_model.layers.0.self_attn.o_proj.linear.lora_A.weight": [
            7,
            8,
        ],
        "base_model.model.model.language_model.layers.0.self_attn.o_proj.gate_proj.lora_A.weight": [
            9
        ],
    }
    (hf_dir / "adapter_model.safetensors").write_text(json.dumps(sample_tensors))
    (hf_dir / "adapter_config.json").write_text(
        json.dumps({"r": 16, "lora_alpha": 32, "target_modules": ["q_proj.linear"]})
    )

    vllm_dir = tmp_path / "vllm_step_001"
    manifest = remap_adapter_dir_hf_to_vllm(
        hf_dir,
        vllm_dir,
        load_tensors=lambda p: json.loads(p.read_text()),
        save_tensors=lambda t, p: p.write_text(json.dumps(t, sort_keys=True)),
    )
    assert manifest["tensor_count"] == 5
    assert manifest["target_modules"] == ["wq_du", "gate_attn", "wk_dv", "wv_dv", "wo_ud"]
    assert len(manifest["vllm_weights_sha256"]) == 64
    vcfg = json.loads((vllm_dir / "adapter_config.json").read_text())
    assert vcfg["target_modules"] == ["wq_du", "gate_attn", "wk_dv", "wv_dv", "wo_ud"]
    remapped = json.loads((vllm_dir / "adapter_model.safetensors").read_text())
    assert infer_vllm_target_modules(list(remapped)) == manifest["target_modules"]

    with pytest.raises(FileExistsError):
        remap_adapter_dir_hf_to_vllm(
            hf_dir,
            vllm_dir,
            load_tensors=lambda p: json.loads(p.read_text()),
            save_tensors=lambda t, p: p.write_text(json.dumps(t, sort_keys=True)),
        )


def test_atomic_adapter_dir_remapping_real_safetensors(tmp_path):
    import torch
    from safetensors.torch import load_file, save_file

    hf_dir = tmp_path / "hf_st"
    hf_dir.mkdir()
    tensors = {
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear.lora_A.weight": torch.ones(
            4, 8, dtype=torch.bfloat16
        ),
        "base_model.model.model.language_model.layers.0.self_attn.sink_proj.lora_B.weight": torch.zeros(
            8, 4, dtype=torch.bfloat16
        ),
    }
    save_file(tensors, str(hf_dir / "adapter_model.safetensors"))
    (hf_dir / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 8}))

    vllm_dir = tmp_path / "vllm_st"
    manifest = remap_adapter_dir_hf_to_vllm(hf_dir, vllm_dir)
    assert manifest["target_modules"] == ["wq_du", "attn_sink_proj"]
    loaded = load_file(str(vllm_dir / "adapter_model.safetensors"))
    assert set(loaded) == {
        "base_model.model.model.llm.layers.0.attn.wq_du.lora_A.weight",
        "base_model.model.model.llm.layers.0.attn.attn_sink_proj.lora_B.weight",
    }


# ---------------------------------------------------------------------------
# Prompt rendering, image-token off-by-1 guard & thinking-trace parsing
# ---------------------------------------------------------------------------


def test_prompt_builders_and_off_by_one_image_pad_guard():
    assert expected_image_token_count(1440, 1440) == 1296
    assert normalize_reasoning_effort("none") == "0"
    assert normalize_reasoning_effort("low") == "0.2"
    assert normalize_reasoning_effort(0.2) == "0.2"
    with pytest.raises(ValueError):
        normalize_reasoning_effort(1.5)
    with pytest.raises(ValueError):
        normalize_reasoning_effort(True)

    v_prompt = build_inkling_vllm_prompt(
        "Solve the system of equations", reasoning_effort="0.2", include_image=True
    )
    h_prompt = build_inkling_hf_prompt(
        "Solve the system of equations", reasoning_effort="0.2", include_image=True
    )
    assert CONTENT_IMAGE in v_prompt
    assert "<|unused_200054|>" not in v_prompt
    assert "<|content_image|><|unused_200054|>" in h_prompt

    hf_ids = [10, 200005] + [INKLING_IMAGE_PAD_ID] * 1296 + [200009, 42]
    verify_prompt_token_alignment(hf_ids, hf_ids)

    bad_vllm_ids = [10, 200005] + [INKLING_IMAGE_PAD_ID] * 1297 + [200009, 42]
    with pytest.raises(VLLMRolloutError, match="unused_200054"):
        verify_prompt_token_alignment(bad_vllm_ids, hf_ids)


def test_thinking_trace_parser_handles_thinking_direct_and_truncation():
    raw = (
        f"{MESSAGE_MODEL}{CONTENT_THINKING}Step 1: compute the sum of squares.{END_MESSAGE}"
        f"{MESSAGE_MODEL}{CONTENT_TEXT}```python\ndef solve():\n    return 42\n```"
        f"{END_MESSAGE}{CONTENT_MODEL_END_SAMPLING}"
    )
    parsed = parse_inkling_thinking_trace(raw, finish_reason="stop")
    assert parsed.has_thinking is True
    assert parsed.has_content_text is True
    assert parsed.ended_cleanly is True
    assert parsed.truncated_in_thinking is False
    assert parsed.thinking_text == "Step 1: compute the sum of squares."
    assert parsed.final_text == "```python\ndef solve():\n    return 42\n```"
    assert parsed.code == "def solve():\n    return 42"

    direct = parse_inkling_thinking_trace(
        f"def solve():\n    return 42\n{END_MESSAGE}{CONTENT_MODEL_END_SAMPLING}",
        prefilled_text=True,
        finish_reason="stop",
    )
    assert direct.has_thinking is False
    assert direct.has_content_text is True
    assert direct.ended_cleanly is True
    assert direct.code == "def solve():\n    return 42"

    trunc = parse_inkling_thinking_trace(
        f"{MESSAGE_MODEL}{CONTENT_THINKING}Still working through intermediate steps...",
        finish_reason="length",
    )
    assert trunc.has_thinking is True
    assert trunc.has_content_text is False
    assert trunc.truncated_in_thinking is True
    assert trunc.ended_cleanly is False
    assert trunc.code == ""


# ---------------------------------------------------------------------------
# Sampling contract, cross-engine parity diagnostics & TIS/MIS objective
# ---------------------------------------------------------------------------


def test_sampling_contract_enforces_processed_logprobs_for_non_neutral_sampling():
    RolloutSamplingContract(
        temperature=1.0, top_p=1.0, top_k=-1, logprobs_mode="raw_logprobs"
    ).validate()
    RolloutSamplingContract(
        temperature=0.7, top_p=0.95, logprobs_mode="processed_logprobs"
    ).validate()
    with pytest.raises(ValueError, match="processed_logprobs"):
        RolloutSamplingContract(
            temperature=0.7, top_p=0.95, logprobs_mode="raw_logprobs"
        ).validate()
    with pytest.raises(ValueError, match="skip_special_tokens"):
        RolloutSamplingContract(skip_special_tokens=True).validate()


def test_cross_engine_parity_diagnostics_distinguishes_quant_floor_from_drift():
    beh = [-1.0, -2.0, -0.5, -1.5]
    quant_learner = [-1.03, -1.96, -0.52, -1.48]
    tis_diag = cross_engine_parity_diagnostics(
        beh, quant_learner, OffPolicyCorrectionConfig(mode="tis_clipped_pg")
    )
    assert tis_diag["passed"] is True
    assert tis_diag["mean_abs_error"] == pytest.approx(0.0275)
    assert tis_diag["k3_kl"] >= 0.0

    strict_diag = cross_engine_parity_diagnostics(
        beh, quant_learner, OffPolicyCorrectionConfig(mode="strict_parity")
    )
    assert strict_diag["passed"] is False

    broken = [-1.0, -8.5, -0.5, -1.5]
    bad_diag = cross_engine_parity_diagnostics(
        beh, broken, OffPolicyCorrectionConfig(mode="tis_clipped_pg")
    )
    assert bad_diag["passed"] is False
    assert any("max_abs_diff" in r for r in bad_diag["failure_reasons"])


def test_tis_and_mis_reference_loss_math_and_reduction_to_on_policy():
    old = [[-1.0, -2.0], [-1.5, -0.5]]
    new = [[-0.9, -2.1], [-1.5, -0.5]]
    adv = [1.0, -1.0]
    mask = [[1, 1], [1, 0]]
    loss_on, m_on = tis_clipped_policy_loss_reference(
        new, old, old, adv, mask, clip_epsilon=0.2, tis_cap=2.0
    )
    assert m_on["tis_weight_mean"] == pytest.approx(1.0)
    assert m_on["tis_clipped_fraction"] == 0.0
    assert m_on["behavior_learner_kl"] == pytest.approx(0.0)
    expected_row0 = 0.5 * (math.exp(0.1) + math.exp(-0.1))
    expected_row1 = -1.0
    assert loss_on == pytest.approx(-0.5 * (expected_row0 + expected_row1))

    beh = [[-3.0]]
    learner_old = [[-1.0]]
    loss_tis, m_tis = tis_clipped_policy_loss_reference(
        learner_old, learner_old, beh, [1.0], [[1]], tis_cap=2.0, mode="tis_clipped_pg"
    )
    assert loss_tis == pytest.approx(-2.0)
    assert m_tis["tis_weight_mean"] == pytest.approx(2.0)
    assert m_tis["tis_clipped_fraction"] == pytest.approx(1.0)

    loss_mis, m_mis = tis_clipped_policy_loss_reference(
        learner_old, learner_old, beh, [1.0], [[1]], tis_cap=2.0, mode="mis_clipped_pg"
    )
    assert loss_mis == pytest.approx(0.0)
    assert m_mis["tis_weight_mean"] == pytest.approx(0.0)
    assert m_mis["tis_clipped_fraction"] == pytest.approx(1.0)


def test_tis_clipped_policy_loss_torch_matches_reference_and_detaches_behavior():
    import torch

    new = torch.tensor([[-0.9, -2.1], [-1.5, 500.0]], dtype=torch.float64, requires_grad=True)
    learner_old = torch.tensor(
        [[-1.0, -2.0], [-1.5, -500.0]], dtype=torch.float64, requires_grad=True
    )
    behavior = torch.tensor([[-1.8, -1.9], [-1.5, -500.0]], dtype=torch.float64, requires_grad=True)
    adv = torch.tensor([1.0, -1.0], dtype=torch.float64, requires_grad=True)
    mask = torch.tensor([[1, 1], [1, 0]], dtype=torch.bool)

    loss, metrics = tis_clipped_policy_loss(
        new, learner_old, behavior, adv, mask, clip_epsilon=0.2, tis_cap=2.0, mode="tis_clipped_pg"
    )
    ref_loss, ref_metrics = tis_clipped_policy_loss_reference(
        new.detach().tolist(),
        learner_old.detach().tolist(),
        behavior.detach().tolist(),
        adv.detach().tolist(),
        mask.tolist(),
        clip_epsilon=0.2,
        tis_cap=2.0,
        mode="tis_clipped_pg",
    )
    assert loss.item() == pytest.approx(ref_loss, rel=1e-9, abs=1e-9)
    for k, v in ref_metrics.items():
        assert metrics[k] == pytest.approx(v, rel=1e-9, abs=1e-9)

    loss.backward()
    assert new.grad is not None and new.grad[1, 1].item() == 0.0
    assert learner_old.grad is None
    assert behavior.grad is None
    assert adv.grad is None


# ---------------------------------------------------------------------------
# HTTP & Offline vLLM Rollout Backends + LoRA Hot-Swap Manager
# ---------------------------------------------------------------------------


def test_vllm_server_config_loopback_guard():
    for url in (
        "http://127.0.0.1:8000",
        "http://localhost:8000",
        "http://[::1]:8000",
        "http://127.0.0.2:8000",
    ):
        cfg = VLLMServerConfig(base_url=url)
        assert cfg.normalized_base_url == url

    with pytest.raises(ValueError, match="non-loopback"):
        VLLMServerConfig(base_url="http://10.0.0.5:8000")

    allowed = VLLMServerConfig(base_url="http://10.0.0.5:8000", allow_non_loopback=True)
    assert allowed.normalized_base_url == "http://10.0.0.5:8000"


def test_vllm_http_rollout_backend_and_lora_hotswap_end_to_end(tmp_path):
    calls: list[tuple[str, str, dict | None]] = []
    prompt_ids = [101, 200005, INKLING_IMAGE_PAD_ID, 200009, 202]
    tok_ids = [301, 302, INKLING_EOS_TOKEN_ID]
    routed_b64 = base64.b64encode(
        encode_npy_bytes_u8(_synthetic_routed_experts(len(prompt_ids) + len(tok_ids) - 1))
    ).decode("ascii")
    raw_choice_text = (
        f"{MESSAGE_MODEL}{CONTENT_THINKING}Check arithmetic.{END_MESSAGE}"
        f"{MESSAGE_MODEL}{CONTENT_TEXT}```python\nprint(1)\n```{END_MESSAGE}{CONTENT_MODEL_END_SAMPLING}"
    )

    def fake_transport(method, url, headers, body, timeout):
        parsed_body = json.loads(body.decode("utf-8")) if body else None
        calls.append((method, url, parsed_body))
        if url.endswith("/health"):
            return 200, b""
        if url.endswith("/v1/models"):
            return 200, json.dumps({"data": [{"id": "Inkling-2-Mini"}]}).encode()
        if url.endswith("/v1/load_lora_adapter") or url.endswith("/v1/unload_lora_adapter"):
            return 200, b'{"status":"ok"}'
        if url.endswith("/v1/chat/completions"):
            assert parsed_body["return_token_ids"] is True
            assert parsed_body["logprobs"] is True
            assert parsed_body["skip_special_tokens"] is False
            assert parsed_body["chat_template_kwargs"] == {"reasoning_effort": "0.2"}
            choice = {
                "index": 0,
                "message": {"role": "assistant", "content": raw_choice_text},
                "token_ids": tok_ids,
                "finish_reason": "stop",
                "stop_reason": INKLING_EOS_TOKEN_ID,
                "logprobs": {"content": [{"logprob": -0.2}, {"logprob": -0.4}, {"logprob": -0.1}]},
                "routed_experts": routed_b64,
                "weight_versions": [{"weight_version": "v1", "start_index": 0, "end_index": 3}],
            }
            return 200, json.dumps(
                {"prompt_token_ids": prompt_ids, "choices": [choice, {**choice, "index": 1}]}
            ).encode()
        return 404, b"not found"

    backend = VLLMHttpRolloutBackend(
        VLLMServerConfig(base_url="http://127.0.0.1:8000", base_model="Inkling-2-Mini"),
        transport=fake_transport,
    )
    assert backend.health() == {"healthy": True, "models": ["Inkling-2-Mini"]}

    sync = VLLMLoRASyncManager(
        backend,
        staging_root=tmp_path / "staging",
        max_retained=2,
        load_tensors=lambda p: json.loads(p.read_text()),
        save_tensors=lambda t, p: p.write_text(json.dumps(t, sort_keys=True)),
    )
    for ver in range(3):
        hf_dir = tmp_path / f"hf_{ver}"
        hf_dir.mkdir()
        (hf_dir / "adapter_model.safetensors").write_text(
            json.dumps(
                {
                    "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear.lora_A.weight": [
                        ver
                    ]
                }
            )
        )
        (hf_dir / "adapter_config.json").write_text(json.dumps({"r": 8, "lora_alpha": 16}))
        info = sync.sync_hf_adapter(hf_dir, policy_version=ver)
        if ver == 2:
            assert info["evicted_adapters"] == ["policy-v000000"]
    assert sync.active_adapter_name == "policy-v000002"

    cands = backend.sample_group(
        task_id="task-01",
        prompt_text="Compute result",
        image_bytes=b"\x89PNG\r\n\x1a\nfake",
        group_size=2,
        policy_version=2,
        step=5,
        adapter_name=sync.active_adapter_name,
        sampling=RolloutSamplingContract(
            temperature=0.7, top_p=0.95, max_tokens=16, logprobs_mode="processed_logprobs"
        ),
        expected_prompt_token_ids=prompt_ids,
    )
    assert len(cands) == 2
    assert cands[0].final_text == "```python\nprint(1)\n```"
    assert cands[0].completion == cands[0].final_text
    assert cands[0].code == "print(1)"
    assert cands[0].eos_observed is True
    assert cands[0].old_logprobs == [-0.2, -0.4, -0.1]
    assert cands[0].routed_experts_shape == (7, 48, 8)
    rec = cands[0].to_rl_candidate_dict()
    assert rec["policy_version"] == 2 and rec["has_thinking"] is True
    assert rec["final_text"] == cands[0].final_text
    assert rec["completion"] == cands[0].completion
    assert rec["code"] == "print(1)"


def test_vllm_http_backend_rejects_mixed_weight_versions_and_missing_routed_experts():
    prompt_ids = [1, 2, 3]
    tok_ids = [4, INKLING_EOS_TOKEN_ID]

    def mixed_weights_transport(method, url, headers, body, timeout):
        return 200, json.dumps(
            {
                "prompt_token_ids": prompt_ids,
                "choices": [
                    {
                        "index": 0,
                        "message": {"content": "x"},
                        "token_ids": tok_ids,
                        "finish_reason": "stop",
                        "logprobs": {"content": [{"logprob": -0.1}, {"logprob": -0.2}]},
                        "weight_versions": [
                            {"weight_version": "v1", "start_index": 0, "end_index": 1},
                            {"weight_version": "v2", "start_index": 1, "end_index": 2},
                        ],
                    }
                ],
            }
        ).encode()

    backend = VLLMHttpRolloutBackend(VLLMServerConfig(), transport=mixed_weights_transport)
    with pytest.raises(VLLMRolloutError, match="multiple weight versions"):
        backend.sample_group(
            task_id="t",
            prompt_text="p",
            group_size=1,
            sampling=RolloutSamplingContract(enable_return_routed_experts=False, max_tokens=16),
        )


def test_vllm_offline_rollout_backend_and_server_command(tmp_path):
    prompt_ids = [10, 20, 30]
    tok_ids = [40, INKLING_EOS_TOKEN_ID]
    routed = _synthetic_routed_experts(len(prompt_ids) + len(tok_ids) - 1)
    recorded: dict = {}

    class FakeLLM:
        def generate(self, requests, sp, **kwargs):
            recorded["requests"] = requests
            recorded["sp"] = sp
            recorded["kwargs"] = kwargs
            out = SimpleNamespace(
                token_ids=tok_ids,
                text=(
                    f"{MESSAGE_MODEL}{CONTENT_THINKING}plan{END_MESSAGE}"
                    f"{MESSAGE_MODEL}{CONTENT_TEXT}#### 42{END_MESSAGE}"
                ),
                finish_reason="stop",
                stop_reason=INKLING_EOS_TOKEN_ID,
                logprobs=[
                    {40: SimpleNamespace(logprob=-0.5)},
                    {INKLING_EOS_TOKEN_ID: SimpleNamespace(logprob=-0.1)},
                ],
                routed_experts=routed,
                weight_versions=None,
            )
            return [SimpleNamespace(prompt_token_ids=prompt_ids, outputs=[out])]

    offline = VLLMOfflineRolloutBackend(
        FakeLLM(),
        lora_request_factory=lambda name, lid, path: ("LORA", name, lid, path),
        sampling_params_factory=lambda **kw: kw,
    )
    adapter_dir = tmp_path / "vllm_p4"
    cands, routed_out = offline.sample_group(
        task_id="t1",
        prompt_text="hello",
        group_size=1,
        policy_version=4,
        step=2,
        vllm_adapter_dir=adapter_dir,
        sampling=RolloutSamplingContract(max_tokens=16),
        expected_prompt_token_ids=prompt_ids,
    )
    assert recorded["kwargs"]["lora_request"] == ("LORA", "policy-v000004", 5, str(adapter_dir))
    assert cands[0].final_text == "#### 42"
    assert cands[0].completion == "#### 42"
    assert cands[0].old_logprobs == [-0.5, -0.1]
    assert routed_out == [routed]

    cmd, env = build_vllm_server_command(weights_path="/weights/model")
    assert "--enable-return-routed-experts" in cmd
    assert "--enable-lora" in cmd
    assert "--logprobs-mode" in cmd and "processed_logprobs" in cmd
    assert env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] == "True"
    assert "TMPDIR" not in env

    custom_tmp = tmp_path / "custom_vllm_tmp"
    _, env_tmp = build_vllm_server_command(weights_path="/weights/model", tmpdir=custom_tmp)
    assert env_tmp["TMPDIR"] == str(custom_tmp)


def test_reconstruct_chat_raw_text_does_not_forge_eos_on_length_truncation():
    prompt_ids = [10, 20, 30]
    trunc_tokens = [40, 41, 42, 43]

    def truncated_transport(method, url, headers, body, timeout):
        return 200, json.dumps(
            {
                "prompt_token_ids": prompt_ids,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "Inspect problem statement...",
                            "content": "def solve(x):\n    return (",
                        },
                        "token_ids": trunc_tokens,
                        "finish_reason": "length",
                        "logprobs": {"content": [{"logprob": -0.2}] * 4},
                    },
                    {
                        "index": 1,
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "Still thinking without final answer...",
                            "content": "",
                        },
                        "token_ids": trunc_tokens,
                        "finish_reason": "length",
                        "logprobs": {"content": [{"logprob": -0.3}] * 4},
                    },
                ],
            }
        ).encode()

    backend = VLLMHttpRolloutBackend(VLLMServerConfig(), transport=truncated_transport)
    cands = backend.sample_group(
        task_id="t-trunc",
        prompt_text="Compute result",
        group_size=2,
        sampling=RolloutSamplingContract(max_tokens=4, enable_return_routed_experts=False),
    )
    assert CONTENT_MODEL_END_SAMPLING not in cands[0].raw_text
    assert cands[0].eos_observed is False
    assert cands[0].truncated is True
    assert cands[0].parsed_trace.ended_cleanly is False
    assert cands[0].parsed_trace.has_thinking is True
    assert cands[0].parsed_trace.has_content_text is True

    assert CONTENT_MODEL_END_SAMPLING not in cands[1].raw_text
    assert cands[1].parsed_trace.truncated_in_thinking is True
    assert cands[1].parsed_trace.ended_cleanly is False

    forced = parse_inkling_thinking_trace(
        f"{MESSAGE_MODEL}{CONTENT_TEXT}x=1{END_MESSAGE}{CONTENT_MODEL_END_SAMPLING}",
        finish_reason="length",
    )
    assert forced.ended_cleanly is False


@pytest.mark.parametrize(
    "bad_key,match",
    [
        ("base_model.model.model.visual.blocks.0.attn.qkv.lora_A.weight", "vision/visual"),
        ("base_model.model.vision_tower.layers.0.self_attn.q_proj.lora_A.weight", "vision/visual"),
        (
            "base_model.model.model.language_model.layers.0.self_attn.unknown_proj.lora_A.weight",
            "Unmapped HF LoRA key",
        ),
        (
            "base_model.model.model.language_model.layers.0.mlp.gate.lora_A.weight",
            "Unmapped HF LoRA key",
        ),
        ("base_model.model.layers.0.self_attn.q_proj.linear.lora_A.weight", "prefix"),
    ],
)
def test_remap_lora_key_fails_closed_on_vision_and_unmapped_keys(bad_key, match, tmp_path):
    with pytest.raises(ValueError, match=match):
        remap_lora_key_hf_to_vllm(bad_key)

    hf_dir = tmp_path / "hf_mixed"
    hf_dir.mkdir()
    tensors = {
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear.lora_A.weight": [1],
        bad_key: [2],
    }
    (hf_dir / "adapter_model.safetensors").write_text(json.dumps(tensors))
    (hf_dir / "adapter_config.json").write_text(json.dumps({"r": 8, "lora_alpha": 16}))
    with pytest.raises(ValueError, match=match):
        remap_adapter_dir_hf_to_vllm(
            hf_dir,
            tmp_path / "vllm_mixed",
            load_tensors=lambda p: json.loads(p.read_text()),
            save_tensors=lambda t, p: p.write_text(json.dumps(t)),
        )
    assert not (tmp_path / "vllm_mixed").exists()


def test_remap_lora_key_vllm_to_hf_rejects_vision_and_unmapped_keys():
    with pytest.raises(ValueError, match="vision/visual"):
        remap_lora_key_vllm_to_hf("base_model.model.visual.blocks.0.attn.wq_du.lora_A.weight")
    with pytest.raises(ValueError, match="Unmapped vLLM LoRA key"):
        remap_lora_key_vllm_to_hf("base_model.model.model.llm.layers.0.attn.unknown.lora_A.weight")


# ---------------------------------------------------------------------------
# nlop.rl_lora.vllm_worker unit tests
# ---------------------------------------------------------------------------


def test_vllm_worker_coerce_routed_experts_dtype_u8_u16_and_bounds():
    import numpy as np

    arr_u8 = np.array([[[0, 127], [1, 42]]], dtype=np.int32)
    out_u8 = coerce_routed_experts_dtype(arr_u8, np, INKLING2_MINI_LAYOUT)
    assert out_u8.dtype == np.uint8

    # >256 experts (GLM5_FLASH_LAYOUT: 45 layers, 3 dense prefix + 42 MoE, 288 experts) -> uint16
    arr_u16 = np.zeros((2, 45, 8), dtype=np.int32)
    arr_u16[:, 3:, 0] = 287
    # Dense prefix layers 0..2 are skipped during MoE range validation.
    arr_u16[:, 0, 0] = -999
    out_u16 = coerce_routed_experts_dtype(arr_u16, np, GLM5_FLASH_LAYOUT)
    assert out_u16.dtype == np.uint16
    assert int(out_u16[0, 3, 0]) == 287

    # Out-of-range MoE expert ID must fail BEFORE narrowing cast!
    bad_neg = np.array([[[-1, 0]]], dtype=np.int32)
    with pytest.raises(VLLMRolloutError, match="out of range"):
        coerce_routed_experts_dtype(bad_neg, np, INKLING2_MINI_LAYOUT)

    bad_hi = np.zeros((1, 45, 8), dtype=np.int32)
    bad_hi[0, 10, 0] = 288
    with pytest.raises(VLLMRolloutError, match="out of range"):
        coerce_routed_experts_dtype(bad_hi, np, GLM5_FLASH_LAYOUT)

    huge_layout = MoERoutingLayout(
        num_hidden_layers=2,
        core_start=0,
        core_end=0,
        num_passes=1,
        num_experts=70000,
        num_experts_per_tok=2,
    )
    with pytest.raises(ValueError, match="uint16 capacity"):
        coerce_routed_experts_dtype(np.zeros((1, 2, 2), dtype=np.int32), np, huge_layout)


def test_vllm_worker_engine_health_generate_probe_and_shutdown(tmp_path):
    import numpy as np

    weights_dir = tmp_path / "weights_qwen_moe"
    weights_dir.mkdir()
    (weights_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5_moe",
                "num_hidden_layers": 2,
                "num_experts": 16,
                "num_experts_per_tok": 2,
            }
        ),
        encoding="utf-8",
    )

    prompt_ids = [1, 2, 3]
    stop_tok = 248046
    tok_clean = [10, 11, stop_tok]
    tok_trunc = [20, 21, 22, 23]
    routed_clean = np.full((len(prompt_ids) + len(tok_clean) - 1, 2, 2), 5, dtype=np.int32)
    routed_trunc = np.full((len(prompt_ids) + len(tok_trunc) - 1, 2, 2), 7, dtype=np.int32)

    class FakeEngineLLM:
        def generate(self, inputs, sp, **kwargs):
            lora_req = kwargs.get("lora_request")
            if len(inputs) == 1 and sp.get("temperature") == 0.0:
                # /probe call: return different logprobs depending on adapter name.
                lp = -0.1 if (lora_req and lora_req[0] == "adapter_a") else -0.8
                out = SimpleNamespace(
                    token_ids=[10, stop_tok],
                    text="answer",
                    finish_reason="stop",
                    logprobs=[{10: lp}, {stop_tok: -0.05}],
                )
                return [SimpleNamespace(prompt_token_ids=prompt_ids, outputs=[out])]

            out_0 = SimpleNamespace(
                token_ids=tok_clean,
                text="plan</think>\nFinal answer: \\boxed{42}\n```python\nx = 42\n```",
                finish_reason="stop",
                logprobs=[{10: -0.2}, {11: -0.3}, {stop_tok: -0.05}],
                routed_experts=routed_clean,
                weight_versions=None,
            )
            out_1 = SimpleNamespace(
                token_ids=tok_trunc,
                text="still thinking without closing tag",
                finish_reason="length",
                logprobs=[{20: -0.4}, {21: -0.4}, {22: -0.4}, {23: -0.4}],
                routed_experts=routed_trunc,
                weight_versions=None,
            )
            return [SimpleNamespace(prompt_token_ids=prompt_ids, outputs=[out_0, out_1])]

    engine = VLLMGRPOEngine(
        weights=weights_dir,
        model_family="auto",
        llm=FakeEngineLLM(),
        lora_request_factory=lambda name, lid, path: (name, lid, path),
        sampling_params_factory=lambda **kw: kw,
    )

    code, health = dispatch_worker_request(engine, method="GET", path="/health")
    assert code == 200
    assert health["status"] == "ok"
    assert health["model_family"] == "qwen3_5_moe"
    assert health["enable_return_routed_experts"] is True

    ipc_dir = tmp_path / "ipc"
    gen_req = {
        "step": 3,
        "policy_version": 2,
        "group_size": 2,
        "routed_ipc_dir": str(ipc_dir),
        "sampling": {"max_tokens": 4},
        "tasks": [{"task_id": "math-1", "prompt_text": "What is 6 * 7?"}],
    }
    code, gen_resp = dispatch_worker_request(
        engine,
        method="POST",
        path="/generate",
        body=json.dumps(gen_req).encode("utf-8"),
    )
    assert code == 200
    assert gen_resp["status"] == "ok"
    c0, c1 = gen_resp["tasks"][0]["candidates"]
    assert c0["truncated"] is False
    assert c0["final_text"] == "Final answer: \\boxed{42}\n```python\nx = 42\n```"
    assert c0["completion"] == c0["final_text"]
    assert c0["code"] == "x = 42"
    assert Path(c0["routed_experts_path"]).is_file()
    loaded_np = np.load(c0["routed_experts_path"])
    assert loaded_np.dtype == np.uint8
    assert loaded_np.shape == (5, 2, 2)

    assert c1["truncated"] is True
    assert c1["final_text"] == ""
    assert c1["completion"] == ""
    assert c1["code"] == ""

    probe_req = {
        "prompt_text": "What is 6 * 7?",
        "adapter_a": {"name": "adapter_a", "dir": str(tmp_path / "a"), "int_id": 1},
        "adapter_b": {"name": "adapter_b", "dir": str(tmp_path / "b"), "int_id": 2},
    }
    code, probe_resp = dispatch_worker_request(
        engine,
        method="POST",
        path="/probe",
        body=json.dumps(probe_req).encode("utf-8"),
    )
    assert code == 200
    assert probe_resp["logprobs_changed"] is True
    assert probe_resp["max_abs_logprob_diff"] == pytest.approx(0.7)

    ev = threading.Event()
    code, shut = dispatch_worker_request(engine, method="POST", path="/shutdown", shutdown_event=ev)
    assert code == 200 and shut["status"] == "shutting_down"
    assert ev.is_set()

    code_404, _ = dispatch_worker_request(engine, method="GET", path="/missing")
    assert code_404 == 404
    code_405, _ = dispatch_worker_request(engine, method="DELETE", path="/health")
    assert code_405 == 405
    code_400, err_400 = dispatch_worker_request(
        engine, method="POST", path="/generate", body=b"{not-json"
    )
    assert code_400 == 400 and "JSONDecodeError" in err_400["error"]

    assert is_candidate_truncated(
        finish_reason="length", truncated_flag=False, truncated_in_thinking=False
    )
    assert not is_candidate_truncated(
        finish_reason="stop", truncated_flag=False, truncated_in_thinking=False
    )
    assert vllm_worker is not None


def test_vllm_worker_arguments_loopback_guard(tmp_path):
    for host in ("127.0.0.1", "localhost", "[::1]"):
        args = worker_arguments(["--weights", str(tmp_path), "--host", host])
        assert args.host == host

    with pytest.raises(SystemExit) as err:
        worker_arguments(["--weights", str(tmp_path), "--host", "0.0.0.0"])
    assert err.value.code == 2

    allowed = worker_arguments(
        ["--weights", str(tmp_path), "--host", "0.0.0.0", "--allow-non-loopback"]
    )
    assert allowed.allow_non_loopback is True
