"""Thorough CPU unit tests for 2-GPU Online Dr. GRPO (vllm_train & vllm_worker).

Pure-Python contract, math, alignment, ablation, reward-fault, and atomic checkpoint
tests ALWAYS run without Torch/PEFT/GPU. Real PyTorch/PEFT autograd, CheckpointSafeR3,
and AdamW/LambdaLR continuation tests run whenever ``torch`` and ``peft`` are installed.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import math
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from nlop.inkling import (
    remap_hf_lora_to_vllm,
    select_lora_target_modules,
    verify_vllm_adapter_remap,
)
from nlop.rewards import (
    ControlProbe,
    InProcessRewardBackend,
    RewardBatchResult,
    RewardCandidate,
    RewardCandidateResult,
    RewardClientConfig,
    RewardHTTPClient,
    RewardMeasurementFault,
    RewardRequestError,
    RewardServer,
    RewardSourceError,
    SpoolRewardBackend,
    dispatch_http_request,
)
from nlop.rl_lora import vllm_train, vllm_worker
from nlop.rl_lora.checkpoint import CheckpointError
from nlop.rl_lora.vllm_backend import (
    CONTENT_MODEL_END_SAMPLING,
    CONTENT_TEXT,
    CONTENT_THINKING,
    END_MESSAGE,
    INKLING_EOS_TOKEN_ID,
    INKLING_IMAGE_MARKER_ID,
    INKLING_IMAGE_PAD_ID,
    MESSAGE_MODEL,
    OffPolicyCorrectionConfig,
    VLLMRolloutError,
    build_inkling_hf_prompt,
    build_inkling_vllm_prompt,
)
from nlop.workflows import WORKFLOWS, workflow

PIN = "0123456789abcdef0123456789abcdef01234567"
TEST_MODEL = "nonlocally/test-moe-model"
EVAL_ID_A = "a" * 64
EVAL_ID_B = "b" * 64


def _make_fake_safetensors_bytes(tensors: dict[str, list[float]]) -> bytes:
    """Create a valid minimal little-endian float32 safetensors binary without torch/numpy."""
    payload = bytearray()
    header: dict[str, object] = {}
    for name in sorted(tensors):
        vals = tensors[name]
        start = len(payload)
        for v in vals:
            payload.extend(struct.pack("<f", float(v)))
        end = len(payload)
        header[name] = {"dtype": "F32", "shape": [1, len(vals)], "data_offsets": [start, end]}
    hdr_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    return struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(payload)


def _decode_fake_safetensors_bytes(raw: bytes) -> dict[str, list[float]]:
    hdr_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    payload = raw[8 + hdr_len :]
    out: dict[str, list[float]] = {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        start, end = entry["data_offsets"]
        n = (end - start) // 4
        out[name] = list(struct.unpack(f"<{n}f", payload[start:end]))
    return out


# ---------------------------------------------------------------------------
# 1. Lazy-import hygiene, CLI defaults, and workflow registry
# ---------------------------------------------------------------------------


def test_lazy_import_and_help_load_no_heavy_or_domain_deps():
    src_root = Path(__file__).resolve().parents[1] / "src"
    probe = (
        "import sys\n"
        "import operator\n"
        "assert operator.add(1, 2) == 3\n"
        "from nlop.rl_lora import vllm_train, vllm_worker\n"
        "forbidden = {\n"
        "    'torch', 'transformers', 'peft', 'vllm', 'numpy', 'PIL', 'safetensors',\n"
        "    'wandb', 'scipy', 'pyarrow',\n"
        "}\n"
        "assert not (forbidden & set(sys.modules))\n"
        "for mod in (vllm_train, vllm_worker):\n"
        "    try:\n"
        "        mod.main(['--help'])\n"
        "    except SystemExit as exc:\n"
        "        assert exc.code == 0\n"
        "assert not (forbidden & set(sys.modules))\n"
        "print('OK')\n"
    )
    env = {**os.environ, "PYTHONPATH": str(src_root)}
    out = subprocess.check_output([sys.executable, "-c", probe], env=env, text=True)
    assert out.strip().endswith("OK")

    clean_probe = (
        "import importlib.util, sys\n"
        f"sys.path.insert(0, {str(src_root)!r})\n"
        "assert importlib.util.find_spec('torch') is None\n"
        "assert importlib.util.find_spec('numpy') is None\n"
        "import operator\n"
        "import nlop.rl_lora.vllm_train\n"
        "import nlop.rl_lora.vllm_worker\n"
        "assert operator.mul(3, 4) == 12\n"
        "print('CLEAN_OK')\n"
    )
    clean_out = subprocess.check_output([sys.executable, "-I", "-S", "-c", clean_probe], text=True)
    assert clean_out.strip().endswith("CLEAN_OK")


def test_cli_defaults_fix_all_pilot_defects_and_support_ablation_flags(tmp_path):
    base = [
        "--model",
        TEST_MODEL,
        "--revision",
        PIN,
        "--output-dir",
        str(tmp_path / "out"),
        "--data-dir",
        str(tmp_path / "data"),
    ]
    args = vllm_train.arguments(base)
    assert args.run_name == "online-grpo"
    assert args.max_tokens == 8192
    assert args.temperature == 1.0
    assert args.top_p == 1.0
    assert args.top_k == -1
    assert args.advantage_norm == "dr_grpo"
    assert args.resolved_token_norm == "fixed_budget"
    assert args.r3_mode == "replay"
    assert args.tis_mode == "clipped"
    assert args.init_adapter is None  # r0_base init by default
    assert args.wandb_project is None  # W&B gracefully disabled when unset
    assert args.wandb_entity is None
    assert args.on_control_fault == "abort"
    assert args.reward_backend == "http"
    assert args.reward_url == "http://127.0.0.1:8787"
    assert args.reward_allow_non_loopback is False
    assert args.expected_evaluator_identity is None
    assert not hasattr(args, "reward_policy")

    # Systems ablation flags: No-R3 vs R3-only vs R3+TIS
    no_r3 = vllm_train.arguments(
        base + ["--r3-mode", "off", "--tis-mode", "off", "--parity-gate", "warn"]
    )
    assert (no_r3.r3_mode, no_r3.tis_mode, no_r3.parity_gate) == ("off", "off", "warn")

    r3_only = vllm_train.arguments(base + ["--r3-mode", "replay", "--tis-mode", "off"])
    assert (r3_only.r3_mode, r3_only.tis_mode) == ("replay", "off")

    grp_std = vllm_train.arguments(base + ["--advantage-norm", "group_std"])
    assert grp_std.resolved_token_norm == "seq_mean"

    # Lower --lr than default min-lr auto-clamps min_lr smoothly
    small_lr = vllm_train.arguments(base + ["--lr", "1e-6"])
    assert small_lr.min_lr == pytest.approx(1e-6)

    # Rejects mutually exclusive --resume + --init-adapter, bad revisions, bad evaluator identity
    with pytest.raises(SystemExit):
        vllm_train.arguments(base + ["--resume", str(tmp_path), "--init-adapter", str(tmp_path)])
    with pytest.raises(SystemExit):
        vllm_train.arguments(base + ["--revision", "main"])
    with pytest.raises(SystemExit):
        vllm_train.arguments(base + ["--lr", "1e-6", "--min-lr", "5e-6"])
    with pytest.raises(SystemExit):
        vllm_train.arguments(base + ["--expected-evaluator-identity", "not-a-sha256"])


def test_workflow_registry_qualifies_2gpu_online_grpo(tmp_path):
    spec = workflow("online_grpo")
    assert spec is WORKFLOWS["online_grpo"]
    assert spec.gpus == 2
    assert spec.kind == "rl"
    assert spec.module == "nlop.rl_lora.vllm_train"
    assert spec.entrypoint == "python -m nlop.rl_lora.vllm_train"
    assert workflow("rl_lora").gpus == 1

    data = tmp_path / "data"
    data.mkdir()
    (data / "train.jsonl").write_text('{"id":"p1","prompt":"hello","split":"train"}\n')
    parsed = vllm_train.arguments(
        [
            "--model",
            TEST_MODEL,
            "--revision",
            PIN,
            "--output-dir",
            str(tmp_path / "out"),
            "--data-dir",
            str(data),
            *spec.default_train_args,
        ]
    )
    assert parsed.model_family == "auto"
    assert parsed.advantage_norm == "dr_grpo"
    assert parsed.r3_mode == "replay"
    assert parsed.tis_mode == "clipped"
    assert parsed.export_vllm_adapter is True


# ---------------------------------------------------------------------------
# 2. Exact 1,296-pad prompt alignment & vLLM worker enforcement
# ---------------------------------------------------------------------------


def test_prompt_alignment_never_hardcodes_seed_pad_and_fails_on_1297(tmp_path):
    req = vllm_train.build_vllm_rollout_request(
        global_step=1,
        policy_version=0,
        active_vllm_dir=None,
        step_prompts=[
            {
                "id": "t0",
                "prompt_text": "Summarize the visual grid",
                "image_path": str(tmp_path / "img.png"),
                "prompt_ids": [10, INKLING_IMAGE_MARKER_ID] + [INKLING_IMAGE_PAD_ID] * 1296 + [20],
            }
        ],
        reasoning_effort="0.2",
        group_size=2,
        seed=42,
        r3_mode="off",
        step_ipc_dir=tmp_path / "ipc",
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        max_tokens=8192,
    )
    prompt_str = req["tasks"][0]["prompt"]
    assert prompt_str == build_inkling_vllm_prompt(
        "Summarize the visual grid", reasoning_effort="0.2", include_image=True
    )
    assert "<|unused_200054|>" not in prompt_str
    assert "<|unused_200054|>" in build_inkling_hf_prompt(
        "Summarize the visual grid", reasoning_effort="0.2", include_image=True
    )

    # Fake vLLM engine tests exact 1,296 vs off-by-1 1,297 failure!
    class FakeLLM:
        def __init__(self, extra_pad: int = 0) -> None:
            self.extra_pad = extra_pad

        def generate(self, inputs, sp, **kwargs):
            p_ids = (
                [10, INKLING_IMAGE_MARKER_ID]
                + [INKLING_IMAGE_PAD_ID] * (1296 + self.extra_pad)
                + [20]
            )
            out_text = (
                f"{MESSAGE_MODEL}{CONTENT_THINKING}plan{END_MESSAGE}"
                f"{MESSAGE_MODEL}{CONTENT_TEXT}```python\nprint(1)\n```"
                f"{END_MESSAGE}{CONTENT_MODEL_END_SAMPLING}"
            )
            c_out = SimpleNamespace(
                token_ids=[100, 101, INKLING_EOS_TOKEN_ID],
                text=out_text,
                finish_reason="stop",
                logprobs=[{100: -0.2}, {101: -0.3}, {INKLING_EOS_TOKEN_ID: -0.1}],
                weight_versions=None,
                routed_experts=None,
            )
            return [SimpleNamespace(prompt_token_ids=p_ids, outputs=[c_out, c_out])]

    # Aligned (1,296 pads) succeeds
    ok_engine = vllm_worker.VLLMGRPOEngine(
        weights=tmp_path,
        enable_return_routed_experts=False,
        llm=FakeLLM(extra_pad=0),
        sampling_params_factory=lambda **kw: kw,
        image_loader=lambda _p: "FAKE_IMG",
    )
    resp = ok_engine.generate_batch(req)
    assert resp["status"] == "ok"
    assert resp["tasks"][0]["candidates"][0]["code"] == "print(1)"
    assert resp["tasks"][0]["candidates"][0]["final_text"] == "```python\nprint(1)\n```"
    assert resp["tasks"][0]["candidates"][0]["truncated"] is False

    # Off-by-1 (1,297 pads) fails closed!
    bad_engine = vllm_worker.VLLMGRPOEngine(
        weights=tmp_path,
        enable_return_routed_experts=False,
        llm=FakeLLM(extra_pad=1),
        sampling_params_factory=lambda **kw: kw,
        image_loader=lambda _p: "FAKE_IMG",
    )
    with pytest.raises(VLLMRolloutError, match="1297"):
        bad_engine.generate_batch(req)

    # Passing a raw prompt containing seed <|unused_200054|> fails closed immediately!
    bad_req = copy.deepcopy(req)
    bad_req["tasks"][0]["prompt"] = build_inkling_hf_prompt("x", include_image=True)
    with pytest.raises(VLLMRolloutError, match="unused_200054"):
        ok_engine.generate_batch(bad_req)


# ---------------------------------------------------------------------------
# 3. Dr. GRPO advantages, fixed B*G denominator, length bias, and T=1.0 kl_ref
# ---------------------------------------------------------------------------


def test_dr_grpo_advantages_eliminate_difficulty_bias_vs_group_std():
    # Near-zero group [0, 0, 0, 0.02] vs real signal [0, 0.1, 0.6, 0.9]
    tiny = [0.0, 0.0, 0.0, 0.02]
    real = [0.0, 0.1, 0.6, 0.9]

    adv_tiny_dr, sig_tiny, _ = vllm_train.compute_group_advantages(tiny, mode="dr_grpo")
    adv_real_dr, sig_real, _ = vllm_train.compute_group_advantages(real, mode="dr_grpo")
    assert sig_tiny and sig_real
    assert sum(adv_tiny_dr) == pytest.approx(0.0, abs=1e-12)
    assert sum(adv_real_dr) == pytest.approx(0.0, abs=1e-12)
    assert adv_tiny_dr[-1] == pytest.approx(0.015)
    assert adv_real_dr[-1] == pytest.approx(0.50)
    assert adv_tiny_dr[-1] < adv_real_dr[-1] * 0.1  # No difficulty amplification!

    # group_std reproduces the known std-normalization behavior for ablation
    adv_tiny_std, _, _ = vllm_train.compute_group_advantages(tiny, mode="group_std")
    adv_real_std, _, _ = vllm_train.compute_group_advantages(real, mode="group_std")
    assert adv_tiny_std[-1] > adv_real_std[-1]

    # Flat group -> zero advantages and has_signal=False
    adv_flat, sig_flat, std_flat = vllm_train.compute_group_advantages([0.5, 0.5, 0.5, 0.5])
    assert adv_flat == [0.0, 0.0, 0.0, 0.0] and not sig_flat and std_flat == 0.0


def test_dr_grpo_fixed_batch_denominator_and_token_budget_scaling():
    # Fixed B*G denominator: 1 active group out of 4 MUST scale by 1/16, NOT 1/4!
    common = dict(
        new_logprobs_temp=[-1.0, -1.0, -1.0, -1.0],
        learner_old_logprobs_temp=[-1.0, -1.0, -1.0, -1.0],
        behavior_logprobs=[-1.0, -1.0, -1.0, -1.0],
        new_logprobs_t1=[-1.0, -1.0, -1.0, -1.0],
        ref_logprobs_t1=[-1.2, -1.2, -1.2, -1.2],
        advantage=0.5,
        kl_coef=0.02,
        tis_mode="clipped",
        token_norm="fixed_budget",
        max_tokens=8192,
    )
    loss_fixed_16 = vllm_train.dr_grpo_sequence_loss_reference(**common, batch_denom=16)
    loss_amplified_4 = vllm_train.dr_grpo_sequence_loss_reference(**common, batch_denom=4)
    assert loss_fixed_16["scaled_loss"] == pytest.approx(loss_amplified_4["scaled_loss"] / 4.0)

    # Zero-variance valid group (adv == 0.0) STILL has positive kl_ref loss!
    flat_item = vllm_train.dr_grpo_sequence_loss_reference(
        **{**common, "advantage": 0.0, "batch_denom": 16}
    )
    assert flat_item["pg_loss"] == 0.0
    assert flat_item["kl_ref_k3"] > 0.0
    assert flat_item["scaled_loss"] == pytest.approx(0.02 * flat_item["kl_loss"] / 16.0, rel=1e-12)

    # Length bias check: fixed_budget scales linearly with token count (constant per-token weight),
    # whereas seq_mean dilutes per-token weight by 1/len(tokens).
    short = vllm_train.dr_grpo_sequence_loss_reference(
        new_logprobs_temp=[-1.0] * 10,
        learner_old_logprobs_temp=[-1.0] * 10,
        behavior_logprobs=[-1.0] * 10,
        new_logprobs_t1=[-1.0] * 10,
        ref_logprobs_t1=[-1.0] * 10,
        advantage=-0.5,
        kl_coef=0.0,
        token_norm="fixed_budget",
        max_tokens=100,
        batch_denom=16,
    )
    long_seq = vllm_train.dr_grpo_sequence_loss_reference(
        new_logprobs_temp=[-1.0] * 40,
        learner_old_logprobs_temp=[-1.0] * 40,
        behavior_logprobs=[-1.0] * 40,
        new_logprobs_t1=[-1.0] * 40,
        ref_logprobs_t1=[-1.0] * 40,
        advantage=-0.5,
        kl_coef=0.0,
        token_norm="fixed_budget",
        max_tokens=100,
        batch_denom=16,
    )
    assert long_seq["pg_loss"] == pytest.approx(4.0 * short["pg_loss"])


def test_kl_ref_always_uses_t1_logprobs_separately_from_temperature_scaled_tis():
    # Simulate temperature=0.7 where lp_temp differs from lp_t1.
    # Changing lp_temp / beh MUST NOT change kl_ref_k3 or kl_loss!
    base = vllm_train.dr_grpo_sequence_loss_reference(
        new_logprobs_temp=[-0.5, -0.6],
        learner_old_logprobs_temp=[-0.5, -0.6],
        behavior_logprobs=[-0.55, -0.65],
        new_logprobs_t1=[-1.0, -1.2],
        ref_logprobs_t1=[-1.4, -1.5],
        advantage=0.4,
        kl_coef=0.05,
        tis_mode="clipped",
        token_norm="seq_mean",
        max_tokens=100,
        batch_denom=4,
    )
    diff_temp = vllm_train.dr_grpo_sequence_loss_reference(
        new_logprobs_temp=[-0.2, -0.3],
        learner_old_logprobs_temp=[-0.2, -0.3],
        behavior_logprobs=[-0.25, -0.35],
        new_logprobs_t1=[-1.0, -1.2],
        ref_logprobs_t1=[-1.4, -1.5],
        advantage=0.4,
        kl_coef=0.05,
        tis_mode="clipped",
        token_norm="seq_mean",
        max_tokens=100,
        batch_denom=4,
    )
    assert base["kl_ref_k3"] == pytest.approx(diff_temp["kl_ref_k3"], rel=1e-12)
    assert base["kl_loss"] == pytest.approx(diff_temp["kl_loss"], rel=1e-12)
    expected_k3 = ((math.exp(-0.4) - (-0.4) - 1.0) + (math.exp(-0.3) - (-0.3) - 1.0)) / 2.0
    assert base["kl_ref_k3"] == pytest.approx(expected_k3, rel=1e-12)


# ---------------------------------------------------------------------------
# 4. Systems ablation switches (--tis-mode & --r3-mode)
# ---------------------------------------------------------------------------


def test_systems_ablation_switches_tis_off_vs_clipped_and_r3_off_vs_replay(tmp_path):
    # Large cross-engine shift: rho = exp(1.6094) ~= 5.0 > tis_cap=2.0
    args_common = dict(
        new_logprobs_temp=[-1.0, -1.0],
        learner_old_logprobs_temp=[-1.0, -1.0],
        behavior_logprobs=[-2.6094379124, -2.6094379124],
        new_logprobs_t1=[-1.0, -1.0],
        ref_logprobs_t1=[-1.0, -1.0],
        advantage=0.5,
        kl_coef=0.0,
        tis_cap=2.0,
        token_norm="seq_mean",
        max_tokens=100,
        batch_denom=4,
    )
    clipped = vllm_train.dr_grpo_sequence_loss_reference(**args_common, tis_mode="clipped")
    off = vllm_train.dr_grpo_sequence_loss_reference(**args_common, tis_mode="off")
    assert clipped["tis_weight_mean"] == pytest.approx(2.0)
    assert clipped["tis_clipped_fraction"] == pytest.approx(1.0)
    assert clipped["pg_loss"] == pytest.approx(-1.0)  # -2.0 * 0.5
    assert off["tis_weight_mean"] == pytest.approx(1.0)
    assert off["tis_clipped_fraction"] == pytest.approx(0.0)
    assert off["pg_loss"] == pytest.approx(-0.5)  # -1.0 * 0.5

    # r3_mode toggles routed_experts request flag cleanly
    for mode, expected_routed in (("replay", True), ("off", False)):
        req = vllm_train.build_vllm_rollout_request(
            global_step=1,
            policy_version=0,
            active_vllm_dir=None,
            step_prompts=[{"id": "t0", "prompt_text": "p", "image_path": None}],
            reasoning_effort="0.2",
            group_size=2,
            seed=42,
            r3_mode=mode,
            step_ipc_dir=tmp_path / "ipc",
            temperature=1.0,
            top_p=1.0,
            top_k=-1,
            max_tokens=8192,
        )
        assert req["return_routed_experts"] is expected_routed


# ---------------------------------------------------------------------------
# 5. r0_base disable_adapter() vs --init-adapter frozen 'ref' path
# ---------------------------------------------------------------------------


def test_r0_base_disable_adapter_and_init_adapter_ref_paths():
    events: list[str] = []

    class MockPeftModel:
        def __init__(self) -> None:
            self.active = "default"
            self.disabled = False
            self.config = SimpleNamespace(use_cache=True)

        def eval(self) -> None:
            events.append("eval")

        def set_adapter(self, name: str) -> None:
            self.active = name
            events.append(f"set_adapter:{name}")

        @contextlib.contextmanager
        def disable_adapter(self):
            self.disabled = True
            events.append("disable_enter")
            try:
                yield
            finally:
                self.disabled = False
                events.append("disable_exit")

    class MockR3:
        def start_replay(self, snap, *, record_bwd: bool = False) -> None:
            events.append(f"r3_start:bwd={record_bwd}")

        def stop(self) -> None:
            events.append("r3_stop")

    model = MockPeftModel()
    r3 = MockR3()
    seen_temps: list[float] = []

    def fake_lp(mdl, prompt, tokens, *, temperature: float = 1.0):
        seen_temps.append(temperature)
        val = [-1.5] if mdl.disabled else ([-2.5] if mdl.active == "ref" else [-3.5])
        return val, val

    # 1) r0_base init -> uses model.disable_adapter() at T=1.0
    out_base = vllm_train.compute_reference_logprobs(
        model,
        {"id": "t0"},
        [1, 2],
        ref_mode="disable_adapter",
        r3=r3,
        r3_snapshot={"k": "v"},
        logprobs_fn=fake_lp,
    )
    assert out_base == [-1.5]
    assert model.disabled is False and model.active == "default"
    assert seen_temps == [1.0]
    assert events == ["r3_start:bwd=False", "eval", "disable_enter", "disable_exit", "r3_stop"]

    # 2) --init-adapter warm-start -> switches to 'ref', evaluates at T=1.0, restores 'default'
    events.clear()
    seen_temps.clear()
    out_ref = vllm_train.compute_reference_logprobs(
        model,
        {"id": "t0"},
        [1, 2],
        ref_mode="ref_adapter",
        r3=r3,
        r3_snapshot={"k": "v"},
        logprobs_fn=fake_lp,
    )
    assert out_ref == [-2.5]
    assert model.active == "default"
    assert seen_temps == [1.0]
    assert events == [
        "r3_start:bwd=False",
        "eval",
        "set_adapter:ref",
        "set_adapter:default",
        "r3_stop",
    ]

    # Even if forward raises, 'default' adapter and r3.stop() are ALWAYS restored!
    events.clear()

    def failing_lp(*_args, **_kwargs):
        raise RuntimeError("oom")

    with pytest.raises(RuntimeError, match="oom"):
        vllm_train.compute_reference_logprobs(
            model,
            {"id": "t0"},
            [1],
            ref_mode="ref_adapter",
            r3=r3,
            r3_snapshot={"k": "v"},
            logprobs_fn=failing_lp,
        )
    assert model.active == "default"
    assert events[-2:] == ["set_adapter:default", "r3_stop"]


# ---------------------------------------------------------------------------
# 6. Atomic full-state step-boundary checkpoint & resume round-trip (pure CPU)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ref_mode", ["disable_adapter", "ref_adapter"])
def test_atomic_full_state_checkpoint_and_resume_roundtrip_pure_cpu(tmp_path, ref_mode):
    class FakeAdapterModel:
        def __init__(
            self, weights: dict[str, list[float]], ref_weights: dict[str, list[float]] | None = None
        ):
            self.adapters: dict[str, dict[str, list[float]]] = {"default": copy.deepcopy(weights)}
            if ref_weights is not None:
                self.adapters["ref"] = copy.deepcopy(ref_weights)

    class FakeOptimizer:
        def __init__(self, lr: float = 8e-6) -> None:
            self.param_groups = [{"lr": lr, "params": []}]
            self.state: dict[str, float] = {"step": 0, "m": 0.0, "v": 0.0}

        def step_with(self, grad: float) -> None:
            self.state["step"] += 1
            self.state["m"] = 0.9 * self.state["m"] + 0.1 * grad
            self.state["v"] = 0.95 * self.state["v"] + 0.05 * (grad * grad)

        def state_dict(self) -> dict:
            return {"param_groups": [{"lr": self.param_groups[0]["lr"]}], "state": dict(self.state)}

        def load_state_dict(self, doc: dict) -> None:
            self.param_groups[0]["lr"] = doc["param_groups"][0]["lr"]
            self.state = dict(doc["state"])

        def zero_grad(self, set_to_none: bool = True) -> None:
            return

    class FakeScheduler:
        def __init__(
            self,
            opt: FakeOptimizer,
            total_steps: int,
            warmup_steps: int,
            base_lr: float,
            min_lr: float,
        ) -> None:
            self.opt = opt
            self.total_steps = total_steps
            self.warmup_steps = warmup_steps
            self.base_lr = base_lr
            self.min_lr = min_lr
            self.last_epoch = 0
            self._apply()

        def _apply(self) -> None:
            mult = vllm_train.cosine_warmup_lr_multiplier(
                self.last_epoch,
                total_steps=self.total_steps,
                warmup_steps=self.warmup_steps,
                lr=self.base_lr,
                min_lr=self.min_lr,
            )
            self.opt.param_groups[0]["lr"] = self.base_lr * mult

        def step(self) -> None:
            self.last_epoch += 1
            self._apply()

        def state_dict(self) -> dict:
            return {"last_epoch": self.last_epoch}

        def load_state_dict(self, doc: dict) -> None:
            self.last_epoch = int(doc["last_epoch"])
            self._apply()

    hf_key = "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear.lora_A.weight"
    init_weights = {hf_key: [0.1, -0.2, 0.3, -0.4]}
    ref_weights = {hf_key: [0.05, -0.05, 0.05, -0.05]} if ref_mode == "ref_adapter" else None

    def save_adapter(mdl: FakeAdapterModel, dst: Path, name: str) -> None:
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "adapter_model.safetensors").write_bytes(
            _make_fake_safetensors_bytes(mdl.adapters[name])
        )
        (dst / "adapter_config.json").write_text(
            json.dumps({"r": 16, "lora_alpha": 32, "target_modules": ["q_proj.linear"]}) + "\n"
        )

    def load_adapter(mdl: FakeAdapterModel, raw: bytes, name: str) -> None:
        mdl.adapters[name] = _decode_fake_safetensors_bytes(raw)

    def save_tensor(obj, dst: Path) -> None:
        dst.write_text(json.dumps(obj, sort_keys=True), encoding="utf-8")

    def load_tensor(raw: bytes):
        return json.loads(raw.decode("utf-8"))

    def cap_rng():
        return {"python": list(random.getstate()), "numpy": None}, {"cpu": [1, 2, 3], "cuda": []}

    def res_rng(meta, _tensors):
        def _to_tuple(x):
            return tuple(_to_tuple(v) for v in x) if isinstance(x, list) else x

        random.setstate(_to_tuple(meta["python"]))

    curriculum = [{"id": f"t{i}", "split": "train", "prompt": f"p{i}"} for i in range(6)]
    identity = {
        "workflow": "online_grpo",
        "ref_mode": ref_mode,
        "advantage_norm": "dr_grpo",
        "r3_mode": "replay",
        "tis_mode": "clipped",
    }

    random.seed(1234)
    model = FakeAdapterModel(init_weights, ref_weights)
    opt = FakeOptimizer(lr=8e-6)
    sched = FakeScheduler(opt, total_steps=10, warmup_steps=3, base_lr=8e-6, min_lr=2e-6)
    state = {
        "global_step": 0,
        "policy_version": 0,
        "optimizer_steps": 0,
        "curriculum_cursor": 0,
        "curriculum_order": [3, 1, 5, 0, 4, 2],
        "epoch": 0,
        "ref_mode": ref_mode,
        "init_adapter_sha256": EVAL_ID_A if ref_mode == "ref_adapter" else None,
        "evaluator_identity": EVAL_ID_A,
        "wandb_run": None,
        "parent_run": None,
    }

    # Execute step 1
    rows_s1 = vllm_train.select_step_rows(curriculum, cursor_state=state, batch_tasks=2, seed=42)
    assert [r["id"] for r in rows_s1] == ["t3", "t1"]
    g1 = random.random()
    opt.step_with(g1)
    sched.step()
    model.adapters["default"][hf_key] = [x + g1 * 0.01 for x in model.adapters["default"][hf_key]]
    state["global_step"] = 1
    state["policy_version"] = 1
    state["optimizer_steps"] = 1

    # Save atomic step-boundary checkpoint
    ckpt_path, meta = vllm_train.save_vllm_grpo_checkpoint(
        tmp_path / f"ckpt_{ref_mode}" / "step-000001",
        model=model,
        optimizer=opt,
        scheduler=sched,
        state=state,
        identity=identity,
        adapter_saver=save_adapter,
        tensor_saver=save_tensor,
        rng_capture=cap_rng,
    )
    assert (ckpt_path / "checkpoint_state.json").is_file()
    assert (ckpt_path / "adapter_vllm" / "remap_manifest.json").is_file()
    assert (ckpt_path / "ref_adapter" / "adapter_model.safetensors").is_file() == (
        ref_mode == "ref_adapter"
    )
    verify_vllm_adapter_remap(ckpt_path / "adapter_vllm", expected_hf_dir=ckpt_path / "adapter")
    assert meta["global_step"] == 1

    # Cannot overwrite an existing checkpoint!
    with pytest.raises(FileExistsError):
        vllm_train.save_vllm_grpo_checkpoint(
            ckpt_path,
            model=model,
            optimizer=opt,
            scheduler=sched,
            state=state,
            identity=identity,
            adapter_saver=save_adapter,
            tensor_saver=save_tensor,
            rng_capture=cap_rng,
        )

    # Uninterrupted step 2 ground truth
    expected_rows_s2 = vllm_train.select_step_rows(
        curriculum, cursor_state=state, batch_tasks=2, seed=42
    )
    expected_lr_s2 = opt.param_groups[0]["lr"]
    expected_draw_s2 = random.random()
    opt.step_with(expected_draw_s2)
    sched.step()
    expected_opt_s2 = opt.state_dict()
    expected_sched_s2 = sched.state_dict()

    # Scramble RNG and construct fresh model/optimizer/scheduler -> Resume from checkpoint!
    random.seed(999999)
    resumed_model = FakeAdapterModel(
        {hf_key: [0.0, 0.0, 0.0, 0.0]},
        {hf_key: [9.0, 9.0, 9.0, 9.0]} if ref_mode == "ref_adapter" else None,
    )
    resumed_opt = FakeOptimizer(lr=8e-6)
    resumed_sched = FakeScheduler(
        resumed_opt, total_steps=10, warmup_steps=3, base_lr=8e-6, min_lr=2e-6
    )
    restored = vllm_train.load_vllm_grpo_checkpoint(
        ckpt_path,
        model=resumed_model,
        optimizer=resumed_opt,
        scheduler=resumed_sched,
        expected_identity=identity,
        adapter_loader=load_adapter,
        tensor_loader=load_tensor,
        rng_restore=res_rng,
    )
    resumed_state = restored["state"]
    assert resumed_state["global_step"] == 1
    assert resumed_state["curriculum_cursor"] == 2
    assert resumed_model.adapters["default"][hf_key] == pytest.approx(
        model.adapters["default"][hf_key]
    )
    if ref_mode == "ref_adapter":
        assert resumed_model.adapters["ref"][hf_key] == pytest.approx(ref_weights[hf_key])

    # Run step 2 on resumed state -> MUST match uninterrupted step 2 bit-for-bit!
    actual_rows_s2 = vllm_train.select_step_rows(
        curriculum, cursor_state=resumed_state, batch_tasks=2, seed=42
    )
    assert [r["id"] for r in actual_rows_s2] == [r["id"] for r in expected_rows_s2] == ["t5", "t0"]
    assert resumed_opt.param_groups[0]["lr"] == pytest.approx(expected_lr_s2)
    actual_draw_s2 = random.random()
    assert actual_draw_s2 == expected_draw_s2
    resumed_opt.step_with(actual_draw_s2)
    resumed_sched.step()
    assert resumed_opt.state_dict() == expected_opt_s2
    assert resumed_sched.state_dict() == expected_sched_s2

    # Fail-closed checks: identity drift & file tampering
    with pytest.raises(CheckpointError, match="identity"):
        vllm_train.inspect_vllm_grpo_checkpoint(
            ckpt_path, expected_identity={**identity, "tis_mode": "off"}
        )

    tampered_path = tmp_path / f"ckpt_{ref_mode}" / "tampered"
    shutil.copytree(ckpt_path, tampered_path)
    (tampered_path / "scheduler.pt").write_text('{"last_epoch": 999}', encoding="utf-8")
    with pytest.raises(CheckpointError, match="integrity"):
        vllm_train.inspect_vllm_grpo_checkpoint(tampered_path, expected_identity=identity)


# ---------------------------------------------------------------------------
# 7. Truncation classification & pluggable canonical rewards (abort-never-zero)
# ---------------------------------------------------------------------------


def test_truncated_candidates_never_scored_and_score_zero():
    thinking_only = f"{MESSAGE_MODEL}{CONTENT_THINKING}still thinking without answer..."
    mid_answer_trunc = (
        f"{MESSAGE_MODEL}{CONTENT_THINKING}ok{END_MESSAGE}"
        f"{MESSAGE_MODEL}{CONTENT_TEXT}def solve(x):\n    return x +"
    )
    clean_ok = (
        f"{MESSAGE_MODEL}{CONTENT_THINKING}plan{END_MESSAGE}"
        f"{MESSAGE_MODEL}{CONTENT_TEXT}```python\nprint('ok')\n```"
        f"{END_MESSAGE}{CONTENT_MODEL_END_SAMPLING}"
    )

    c0 = vllm_train.classify_rollout_candidate(
        {
            "candidate_id": "c0",
            "raw_text": thinking_only,
            "finish_reason": "length",
            "truncated": True,
        }
    )
    c1 = vllm_train.classify_rollout_candidate(
        {
            "candidate_id": "c1",
            "raw_text": mid_answer_trunc,
            "finish_reason": "length",
            "truncated": True,
        }
    )
    c2 = vllm_train.classify_rollout_candidate(
        {"candidate_id": "c2", "raw_text": clean_ok, "finish_reason": "stop", "truncated": False}
    )
    assert c0["truncated"] is True and c0["truncated_in_thinking"] is True
    assert c0["final_text"] == "" and c0["code"] == ""
    assert c1["truncated"] is True and c1["final_text"] == "" and c1["code"] == ""
    assert c2["truncated"] is False and c2["code"] == "print('ok')"
    assert c2["final_text"] == "```python\nprint('ok')\n```"

    seen_batches: list[tuple[list[RewardCandidate], dict]] = []

    class FakeRewardBackend:
        def score_batch(self, items, **kwargs):
            cand_list = list(items)
            seen_batches.append((cand_list, dict(kwargs)))
            return RewardBatchResult(
                request_id="req-1",
                request_sha256="f" * 64,
                results=tuple(
                    RewardCandidateResult(
                        candidate_id=c.candidate_id,
                        reward=0.88,
                        passed=True,
                        status="ok",
                        metrics={"exact_match": 0.88},
                    )
                    for c in cand_list
                ),
                controls_passed=True,
                evaluator_identity=EVAL_ID_A,
                provenance={"evaluator_identity": EVAL_ID_A},
            )

    identity_box: dict = {"evaluator_identity": None}
    scored = vllm_train.score_task_candidates(
        FakeRewardBackend(),
        task_id="task-1",
        step=1,
        policy_version=0,
        candidates=[c0, c2, c1],
        identity_box=identity_box,
        prompt_text="Write a greeting",
    )
    # ONLY c2 (non-truncated) was sent to the evaluator! Truncated prose NEVER routed!
    assert len(seen_batches) == 1
    assert [c.candidate_id for c in seen_batches[0][0]] == ["c2"]
    assert seen_batches[0][0][0].completion == "```python\nprint('ok')\n```"
    assert seen_batches[0][0][0].prompt == "Write a greeting"
    assert identity_box["evaluator_identity"] == EVAL_ID_A
    # Results spliced back in exact original order
    assert [(r["candidate_id"], r["status"], r["passed"], r["reward"]) for r in scored] == [
        ("c0", "truncated", False, 0.0),
        ("c2", "ok", True, 0.88),
        ("c1", "truncated", False, 0.0),
    ]

    # All-truncated task never calls evaluator at all
    seen_batches.clear()
    all_trunc = vllm_train.score_task_candidates(
        FakeRewardBackend(),
        task_id="task-1",
        step=1,
        policy_version=0,
        candidates=[c0, c1],
        identity_box=identity_box,
    )
    assert seen_batches == []
    assert all(r["status"] == "truncated" and r["reward"] == 0.0 for r in all_trunc)


def test_pluggable_reward_backends_and_abort_never_zero(tmp_path):
    class ArithmeticVerifier:
        """Lightweight domain-agnostic arithmetic verifier with explicit fault injection."""

        def __init__(
            self,
            fault_on_task: dict[str, str] | None = None,
            *,
            fail_control: bool = False,
        ) -> None:
            self.fault_on_task = fault_on_task or {}
            self.fail_control = fail_control

        def __call__(self, cand: RewardCandidate) -> RewardCandidateResult:
            tid = cand.task_id or ""
            if cand.candidate_id == "__control__:positive_add":
                if self.fail_control:
                    return RewardCandidateResult(
                        candidate_id=cand.candidate_id,
                        reward=0.0,
                        passed=False,
                        status="wrong_answer",
                    )
                return RewardCandidateResult(
                    candidate_id=cand.candidate_id,
                    reward=1.0,
                    passed=True,
                    status="ok",
                    metrics={"exact_match": 1.0},
                )
            if cand.candidate_id == "__control__:negative_wrong":
                return RewardCandidateResult(
                    candidate_id=cand.candidate_id,
                    reward=0.0,
                    passed=False,
                    status="wrong_answer",
                    metrics={"exact_match": 0.0},
                )
            if self.fault_on_task.get(tid) == "evaluator":
                raise RewardMeasurementFault("evaluator", f"Simulated evaluator fault on {tid}")

            m = re.search(r"####\s*(-?\d+)", cand.completion)
            truth = (cand.metadata or {}).get("ground_truth", "42")
            matched = m is not None and m.group(1) == str(truth)
            return RewardCandidateResult(
                candidate_id=cand.candidate_id,
                reward=1.0 if matched else 0.25,
                passed=matched,
                status="ok" if matched else "wrong_answer",
                metrics={"exact_match": 1.0 if matched else 0.0},
            )

    controls = (
        ControlProbe(
            name="positive_add",
            completion="2 + 2 = 4\n#### 4",
            expect_passed=True,
            exact_reward=1.0,
            expected_status="ok",
        ),
        ControlProbe(
            name="negative_wrong",
            completion="2 + 2 = 5\n#### 5",
            expect_passed=False,
            exact_reward=0.0,
            expected_status="wrong_answer",
        ),
    )

    # 1) InProcessRewardBackend with RewardServer works cleanly and pins evaluator_identity
    server_ok = RewardServer(
        ArithmeticVerifier(),
        controls=controls,
        evaluator_name="arith-verifier",
        evaluator_version="1.0.0",
    )
    inproc = InProcessRewardBackend(server_ok)
    box: dict = {"evaluator_identity": None}
    cands = [
        {
            "candidate_id": "c0",
            "final_text": "Answer\n#### 42",
            "finish_reason": "stop",
            "truncated": False,
            "token_count": 4,
        },
        {
            "candidate_id": "c1",
            "final_text": "Answer\n#### 7",
            "finish_reason": "stop",
            "truncated": False,
            "token_count": 4,
        },
    ]
    res = vllm_train.score_task_candidates(
        inproc,
        task_id="t0",
        step=1,
        policy_version=0,
        candidates=cands,
        identity_box=box,
        task_metadata={"ground_truth": "42"},
    )
    assert [r["reward"] for r in res] == [1.0, 0.25]
    assert [r["passed"] for r in res] == [True, False]
    assert box["evaluator_identity"] == server_ok.evaluator_identity
    assert len(box["evaluator_identity"]) == 64

    # Evaluator identity drift across requests MUST fail closed with RewardSourceError!
    drifted_server = RewardServer(
        ArithmeticVerifier(),
        controls=controls,
        evaluator_name="arith-verifier",
        evaluator_version="2.0.0",
    )
    with pytest.raises(RewardSourceError, match="drifted"):
        vllm_train.score_task_candidates(
            InProcessRewardBackend(drifted_server),
            task_id="t0",
            step=2,
            policy_version=0,
            candidates=cands,
            identity_box=box,
        )

    # 2) HTTP RewardHTTPClient + RewardServer propagates RewardMeasurementFault (abort-never-zero!)
    bad_server = RewardServer(
        ArithmeticVerifier(fault_on_task={"t0": "evaluator"}),
        controls=controls,
        evaluator_name="arith-verifier",
        evaluator_version="1.0.0",
    )
    http_client = RewardHTTPClient(
        RewardClientConfig(base_url="http://127.0.0.1:8787"),
        transport=lambda m, u, h, b, _t: (lambda s, _hdr, raw: (s, raw))(
            *dispatch_http_request(
                bad_server._service,
                method=m,
                path=u.removeprefix("http://127.0.0.1:8787"),
                headers=h,
                body=b,
            )
        ),
    )
    with pytest.raises(RewardMeasurementFault) as err:
        vllm_train.score_task_candidates(
            http_client,
            task_id="t0",
            step=1,
            policy_version=0,
            candidates=cands,
            identity_box={"evaluator_identity": None},
        )
    assert err.value.kind == "evaluator"

    # Real RewardServer ControlProbe failure raises RewardMeasurementFault(kind="control")
    ctrl_fail_server = RewardServer(
        ArithmeticVerifier(fail_control=True),
        controls=controls,
        evaluator_name="arith-verifier",
        evaluator_version="1.0.0",
    )
    with pytest.raises(RewardMeasurementFault) as real_ctrl_err:
        vllm_train.score_task_candidates(
            InProcessRewardBackend(ctrl_fail_server),
            task_id="t0",
            step=1,
            policy_version=0,
            candidates=cands,
            identity_box={"evaluator_identity": None},
        )
    assert real_ctrl_err.value.kind == "control"

    # 3) Control fault aborts by default (--on-control-fault abort), or excludes entire group when opted in
    class TaskScopedControlBackend:
        def score_batch(self, items, **kwargs):
            tid = kwargs.get("task_id")
            if tid == "t0":
                raise RewardMeasurementFault("control", "Simulated control probe failure on t0")
            cand_list = list(items)
            return RewardBatchResult(
                request_id="req-ok",
                request_sha256="e" * 64,
                results=tuple(
                    RewardCandidateResult(
                        candidate_id=c.candidate_id,
                        reward=1.0 if idx == 0 else 0.0,
                        passed=(idx == 0),
                        status="ok" if idx == 0 else "wrong_answer",
                        metrics={"exact_match": 1.0 if idx == 0 else 0.0},
                    )
                    for idx, c in enumerate(cand_list)
                ),
                controls_passed=True,
                evaluator_identity=EVAL_ID_A,
                provenance={"evaluator_identity": EVAL_ID_A},
            )

    ctrl_backend = TaskScopedControlBackend()
    step_prompts = [{"id": "t0", "level": "L2"}, {"id": "t1", "level": "L2"}]
    vllm_tasks = [{"task_id": "t0", "candidates": cands}, {"task_id": "t1", "candidates": cands}]

    with pytest.raises(RewardMeasurementFault) as ctrl_err:
        vllm_train._collect_valid_step_items(
            step_prompts=step_prompts,
            vllm_tasks=vllm_tasks,
            reward_backend=ctrl_backend,
            global_step=1,
            policy_version=0,
            advantage_norm="dr_grpo",
            on_control_fault="abort",
            max_consecutive_control_faults=2,
            identity_box={"evaluator_identity": None},
            consecutive_control_faults=0,
        )
    assert ctrl_err.value.kind == "control"

    pack = vllm_train._collect_valid_step_items(
        step_prompts=step_prompts,
        vllm_tasks=vllm_tasks,
        reward_backend=ctrl_backend,
        global_step=1,
        policy_version=0,
        advantage_norm="dr_grpo",
        on_control_fault="exclude",
        max_consecutive_control_faults=2,
        identity_box={"evaluator_identity": None},
        consecutive_control_faults=0,
    )
    # t0 excluded cleanly (NOT zero reward!), t1 retained as valid group
    assert len(pack["excluded_fault_tasks"]) == 1
    assert pack["excluded_fault_tasks"][0]["task_id"] == "t0"
    assert pack["valid_groups"] == 1
    assert len(pack["valid_items"]) == 2
    assert pack["mean_metrics"] == {"exact_match": 0.5}

    # Exceeding max_consecutive_control_faults aborts
    with pytest.raises(RuntimeError, match="consecutive control faults"):
        vllm_train._collect_valid_step_items(
            step_prompts=[step_prompts[0]],
            vllm_tasks=[vllm_tasks[0]],
            reward_backend=ctrl_backend,
            global_step=2,
            policy_version=0,
            advantage_norm="dr_grpo",
            on_control_fault="exclude",
            max_consecutive_control_faults=2,
            identity_box={"evaluator_identity": None},
            consecutive_control_faults=1,
        )

    # 4) SpoolRewardBackend rejects fault responses with RewardMeasurementFault
    spool = SpoolRewardBackend(tmp_path / "spool", timeout_seconds=5.0, poll_interval=0.01)
    req_id = "b" * 32
    req_file = tmp_path / "spool/reward_requests" / f"{req_id}.json"
    resp_file = tmp_path / "spool/reward_responses" / f"{req_id}.json"

    def _respond_fault() -> None:
        import time

        while not req_file.exists():
            time.sleep(0.005)
        tmp_resp = resp_file.with_name(f".{resp_file.name}.tmp")
        tmp_resp.write_text(
            json.dumps(
                {
                    "request_id": req_id,
                    "error": "measurement",
                    "message": "evaluator crashed",
                    "fault": {"error": "measurement", "kind": "evaluator", "message": "crashed"},
                }
            ),
            encoding="utf-8",
        )
        tmp_resp.replace(resp_file)

    responder = threading.Thread(target=_respond_fault, daemon=True)
    responder.start()
    with pytest.raises(RewardMeasurementFault) as sp_err:
        spool.score_request(
            {
                "request_id": req_id,
                "policy_version": 0,
                "step": 1,
                "task_id": "t0",
                "candidates": [{"candidate_id": "c0", "completion": "#### 42"}],
            }
        )
    responder.join(timeout=2.0)
    assert sp_err.value.kind == "evaluator"


def test_optional_wandb_logger_gracefully_disabled_when_unset():
    wb = vllm_train.OptionalWandbLogger.create(
        project=None, entity=None, name="no-wandb", config={"a": 1}
    )
    assert wb.enabled is False
    assert wb.run_info is None
    wb.log({"mean_reward": 0.5, "non_num": "ignored"}, step=1)
    wb.finish()


def test_vllm_worker_http_dispatch_health_probe_shutdown_and_loopback_guard(tmp_path):
    # Verify online_grpo workflow contract points to nlop.rl_lora.vllm_train
    spec = workflow("online_grpo")
    assert spec.module == "nlop.rl_lora.vllm_train"

    # Worker refuses non-loopback host unless --allow-non-loopback is passed
    with pytest.raises(SystemExit):
        vllm_worker.arguments(["--weights", str(tmp_path), "--host", "0.0.0.0"])
    ok_args = vllm_worker.arguments(
        ["--weights", str(tmp_path), "--host", "0.0.0.0", "--allow-non-loopback"]
    )
    assert ok_args.host == "0.0.0.0"

    # Pure HTTP dispatch checks: /health, /probe, /shutdown, 404, 405
    class ProbeLLM:
        def generate(self, inputs, sp, **kwargs):
            lora = kwargs.get("lora_request")
            lp = -0.1 if lora and lora[0] == "v0" else -0.6
            out = SimpleNamespace(
                token_ids=[100, INKLING_EOS_TOKEN_ID],
                text="ok",
                finish_reason="stop",
                logprobs=[{100: lp}, {INKLING_EOS_TOKEN_ID: -0.05}],
            )
            return [SimpleNamespace(prompt_token_ids=[1, 2], outputs=[out])]

    engine = vllm_worker.VLLMGRPOEngine(
        weights=tmp_path,
        enable_return_routed_experts=False,
        llm=ProbeLLM(),
        lora_request_factory=lambda name, iid, path: (name, iid, path),
        sampling_params_factory=lambda **kw: kw,
    )
    evt = threading.Event()
    code, health = vllm_worker.dispatch_worker_request(engine, method="GET", path="/health")
    assert code == 200 and health["status"] == "ok"

    probe_body = json.dumps(
        {
            "prompt_text": "test",
            "adapter_a": {"name": "v0", "int_id": 1, "dir": str(tmp_path / "a")},
            "adapter_b": {"name": "v1", "int_id": 2, "dir": str(tmp_path / "b")},
        }
    ).encode()
    code, probe = vllm_worker.dispatch_worker_request(
        engine, method="POST", path="/probe", body=probe_body
    )
    assert code == 200 and probe["logprobs_changed"] is True
    assert probe["max_abs_logprob_diff"] == pytest.approx(0.5)

    code, _ = vllm_worker.dispatch_worker_request(
        engine, method="POST", path="/shutdown", body=b"{}", shutdown_event=evt
    )
    assert code == 200 and evt.is_set()

    assert vllm_worker.dispatch_worker_request(engine, method="GET", path="/nope")[0] == 404
    assert vllm_worker.dispatch_worker_request(engine, method="DELETE", path="/health")[0] == 405


# ---------------------------------------------------------------------------
# 8. Real PyTorch + PEFT autograd, T=1.0 KL, & AdamW/LambdaLR resume tests
# ---------------------------------------------------------------------------


def test_torch_dr_grpo_loss_matches_reference_and_separates_t1_kl_gradients():
    torch = pytest.importorskip("torch")

    class TinyActor(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.table = torch.nn.Parameter(torch.linspace(-0.5, 0.5, 36).reshape(6, 6))

        def forward(self, input_ids, attention_mask, *, use_cache=False, logits_to_keep=None):
            assert use_cache is False
            logits = self.table[input_ids]
            if logits_to_keep is not None:
                logits = logits[:, -int(logits_to_keep) :, :]
            return SimpleNamespace(logits=logits)

    actor = TinyActor()
    prompt = {
        "id": "p0",
        "batch": {
            "input_ids": torch.tensor([[0, 1]]),
            "attention_mask": torch.ones((1, 2), dtype=torch.long),
        },
    }
    tokens = [2, 3, 4]
    lp_temp, lp_t1 = vllm_train.completion_logprobs_fast(
        actor, prompt, tokens, temperature=0.7, device_transfer=lambda b: b
    )
    ref_t1 = (lp_t1.detach() - 0.15).clone()
    beh = (lp_temp.detach() - 0.25).tolist()

    scaled_loss, metrics = vllm_train.dr_grpo_sequence_loss(
        new_logprobs_temp=lp_temp,
        learner_old_logprobs_temp=lp_temp.detach(),
        behavior_logprobs=beh,
        new_logprobs_t1=lp_t1,
        ref_logprobs_t1=ref_t1,
        advantage=0.5,
        kl_coef=0.05,
        tis_mode="clipped",
        token_norm="fixed_budget",
        max_tokens=16,
        batch_denom=16,
    )
    ref_metrics = vllm_train.dr_grpo_sequence_loss_reference(
        new_logprobs_temp=lp_temp.detach().tolist(),
        learner_old_logprobs_temp=lp_temp.detach().tolist(),
        behavior_logprobs=beh,
        new_logprobs_t1=lp_t1.detach().tolist(),
        ref_logprobs_t1=ref_t1.tolist(),
        advantage=0.5,
        kl_coef=0.05,
        tis_mode="clipped",
        token_norm="fixed_budget",
        max_tokens=16,
        batch_denom=16,
    )
    assert metrics["scaled_loss"] == pytest.approx(ref_metrics["scaled_loss"], rel=1e-5)
    assert metrics["kl_ref_k3"] == pytest.approx(ref_metrics["kl_ref_k3"], rel=1e-5)
    scaled_loss.backward()
    assert actor.table.grad is not None and bool(torch.isfinite(actor.table.grad).all())
    assert actor.table.grad[0].abs().sum().item() == 0.0  # Prompt prefix never gets gradients

    # Full backward_and_step_batch check: 1 active group + 1 flat group under fixed batch_denom=4
    # MUST process ALL 4 items (applying T=1.0 kl_ref on the flat group too!).
    class DualAdapterActor(TinyActor):
        def __init__(self) -> None:
            super().__init__()
            # Non-uniform scaling changes softmax probabilities (constant shift would be invariant!)
            self.register_buffer("base_table", self.table.detach().clone() * 0.35)
            self._disabled = False

        @contextlib.contextmanager
        def disable_adapter(self):
            self._disabled = True
            try:
                yield
            finally:
                self._disabled = False

        def forward(self, input_ids, attention_mask, *, use_cache=False, logits_to_keep=None):
            tbl = self.base_table if self._disabled else self.table
            logits = tbl[input_ids]
            if logits_to_keep is not None:
                logits = logits[:, -int(logits_to_keep) :, :]
            return SimpleNamespace(logits=logits)

    dual = DualAdapterActor()
    opt = torch.optim.AdamW([dual.table], lr=1e-2)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda _s: 1.0)
    tokens_a = [2, 3, 4]
    tokens_b = [4, 2, 5]
    lp_a, _ = vllm_train.completion_logprobs_fast(
        dual, prompt, tokens_a, temperature=0.7, device_transfer=lambda b: b
    )
    lp_b, _ = vllm_train.completion_logprobs_fast(
        dual, prompt, tokens_b, temperature=0.7, device_transfer=lambda b: b
    )
    cand_a = {"candidate_id": "ca", "token_ids": tokens_a, "old_logprobs": lp_a.detach().tolist()}
    cand_b = {"candidate_id": "cb", "token_ids": tokens_b, "old_logprobs": lp_b.detach().tolist()}
    # 2 items from active group (adv=+0.5, -0.5) + 2 items from flat group (adv=0.0, 0.0)
    valid_items = [
        (prompt, cand_a, 0.5),
        (prompt, cand_b, -0.5),
        (prompt, cand_a, 0.0),
        (prompt, cand_b, 0.0),
    ]
    res = vllm_train.backward_and_step_batch(
        model=dual,
        trainable={"table": dual.table},
        optimizer=opt,
        scheduler=sched,
        valid_items=valid_items,
        batch_denom=4,
        ref_mode="disable_adapter",
        r3=None,
        r3_mode="off",
        tis_mode="off",
        tis_cap=2.0,
        clip_epsilon=0.2,
        kl_coef=0.05,
        temperature=0.7,
        token_norm="fixed_budget",
        max_tokens=16,
        max_grad_norm=1.0,
        off_policy_cfg=OffPolicyCorrectionConfig(require_routed_experts=False),
        parity_gate="fail",
        gradient_checkpointing=False,
        global_step=1,
        nonzero_var_groups=1,
        logprobs_fn=lambda m, p, t, temperature=1.0: vllm_train.completion_logprobs_fast(
            m, p, t, temperature=temperature, device_transfer=lambda b: b
        ),
    )
    assert res["updated"] is True
    assert res["items_processed"] == 4
    assert res["kl_ref_k3"] > 0.0
    assert res["step_delta_l2"] > 0.0


def test_torch_peft_adamw_lambdalr_atomic_checkpoint_resume_roundtrip(tmp_path):
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    pytest.importorskip("safetensors")

    class InklingStubAttn(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(4, 4, bias=False)

    class InklingStubLayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = torch.nn.ModuleDict({"q_proj": InklingStubAttn()})

    class InklingStubBase(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = torch.nn.ModuleDict(
                {
                    "language_model": torch.nn.ModuleDict(
                        {"layers": torch.nn.ModuleList([InklingStubLayer()])}
                    )
                }
            )

        def forward(self, x):
            return self.model["language_model"]["layers"][0].self_attn["q_proj"].linear(x)

    def make_stack():
        torch.manual_seed(77)
        base = InklingStubBase()
        mdl = peft.get_peft_model(
            base,
            peft.LoraConfig(
                r=2,
                lora_alpha=4,
                lora_dropout=0.0,
                target_modules=["model.language_model.layers.0.self_attn.q_proj.linear"],
                bias="none",
            ),
        )
        opt = torch.optim.AdamW([p for p in mdl.parameters() if p.requires_grad], lr=1e-3)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lr_lambda=lambda s: vllm_train.cosine_warmup_lr_multiplier(
                s, total_steps=6, warmup_steps=2, lr=1e-3, min_lr=1e-4
            ),
        )
        return mdl, opt, sched

    identity = {"workflow": "online_grpo", "ref_mode": "disable_adapter", "seed": 77}
    random.seed(11)
    model, opt, sched = make_stack()
    x1 = torch.randn(2, 4)
    opt.zero_grad(set_to_none=True)
    model(x1).pow(2).mean().backward()
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)

    state = {
        "global_step": 1,
        "policy_version": 1,
        "optimizer_steps": 1,
        "curriculum_cursor": 2,
        "curriculum_order": [0, 1, 2, 3],
        "epoch": 0,
        "ref_mode": "disable_adapter",
        "init_adapter_sha256": None,
        "evaluator_identity": None,
        "wandb_run": None,
        "parent_run": None,
    }
    ckpt_dir, _ = vllm_train.save_vllm_grpo_checkpoint(
        tmp_path / "step-000001",
        model=model,
        optimizer=opt,
        scheduler=sched,
        state=state,
        identity=identity,
    )
    verify_vllm_adapter_remap(ckpt_dir / "adapter_vllm", expected_hf_dir=ckpt_dir / "adapter")

    # Uninterrupted step 2
    x2_expected = torch.randn(2, 4) + random.random()
    model(x2_expected).pow(2).mean().backward()
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)
    expected_sd = copy.deepcopy(model.state_dict())
    expected_lr_after = opt.param_groups[0]["lr"]

    # Resume into fresh model/optimizer/scheduler
    random.seed(999)
    torch.manual_seed(999)
    r_model, r_opt, r_sched = make_stack()
    vllm_train.load_vllm_grpo_checkpoint(
        ckpt_dir,
        model=r_model,
        optimizer=r_opt,
        scheduler=r_sched,
        expected_identity=identity,
    )
    x2_actual = torch.randn(2, 4) + random.random()
    assert torch.equal(x2_actual, x2_expected)
    r_model(x2_actual).pow(2).mean().backward()
    r_opt.step()
    r_sched.step()
    r_opt.zero_grad(set_to_none=True)
    assert r_opt.param_groups[0]["lr"] == pytest.approx(expected_lr_after)
    for k in expected_sd:
        assert torch.equal(r_model.state_dict()[k], expected_sd[k])


def test_r0_base_identity_sorts_targets_resume_precheck_and_zero_warmup_lr(tmp_path):
    base_argv = [
        "--model",
        TEST_MODEL,
        "--revision",
        PIN,
        "--output-dir",
        str(tmp_path / "out"),
        "--data-dir",
        str(tmp_path / "data"),
        "--steps",
        "20",
    ]
    args = vllm_train.arguments(base_argv)
    unsorted_targets = [
        "model.language_model.layers.0.self_attn.q_proj.linear",
        "model.language_model.layers.0.self_attn.k_proj.linear",
        "model.language_model.layers.10.self_attn.q_proj.linear",
        "model.language_model.layers.2.self_attn.q_proj.linear",
    ]
    sorted_targets = sorted(unsorted_targets)
    id_init = vllm_train.build_training_identity(
        args,
        curriculum_sha256="c" * 64,
        ref_mode="disable_adapter",
        init_adapter_sha256=None,
        lora_rank=16,
        lora_alpha=32,
        target_modules=unsorted_targets,
    )
    id_resume = vllm_train.build_training_identity(
        args,
        curriculum_sha256="c" * 64,
        ref_mode="disable_adapter",
        init_adapter_sha256=None,
        lora_rank=16,
        lora_alpha=32,
        target_modules=sorted_targets,
    )
    assert id_init == id_resume
    assert id_init["workflow"] == "online_grpo"
    assert "reward_policy" not in id_init
    assert id_init["lora_targets"] == sorted_targets
    assert id_init["total_steps"] == 20

    # Pre-model-load resume check accepts matching args and rejects drifted --steps / --tis-mode
    meta = {
        "identity": id_init,
        "state": {"global_step": 5, "ref_mode": "disable_adapter", "init_adapter_sha256": None},
    }
    vllm_train.validate_resume_precheck(meta, args, curriculum_sha256="c" * 64)
    with pytest.raises(CheckpointError, match="identity"):
        vllm_train.validate_resume_precheck(
            meta,
            vllm_train.arguments(base_argv + ["--tis-mode", "off"]),
            curriculum_sha256="c" * 64,
        )
    with pytest.raises(CheckpointError, match="identity"):
        vllm_train.validate_resume_precheck(
            meta,
            vllm_train.arguments(base_argv[:-2] + ["--steps", "40"]),
            curriculum_sha256="c" * 64,
        )

    # Zero-warmup cosine schedule MUST start at 1.0 * lr on step 0 and end at min_lr on final step
    m0 = vllm_train.cosine_warmup_lr_multiplier(
        0, total_steps=10, warmup_steps=0, lr=8e-6, min_lr=2e-6
    )
    m_last = vllm_train.cosine_warmup_lr_multiplier(
        9, total_steps=10, warmup_steps=0, lr=8e-6, min_lr=2e-6
    )
    assert m0 == pytest.approx(1.0)
    assert m_last == pytest.approx(2e-6 / 8e-6)

    # Rejects max_tokens > max_length
    with pytest.raises(SystemExit):
        vllm_train.arguments(base_argv + ["--max-tokens", "8192", "--max-length", "4096"])


def test_workflow_forwards_grpo_defaults_and_accepts_grpo_resume_checkpoint(tmp_path):
    # Create a real checksummed online_grpo checkpoint via pure-CPU path
    hf_key = "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear.lora_A.weight"

    def save_adapter(_mdl, dst: Path, _name: str) -> None:
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "adapter_model.safetensors").write_bytes(
            _make_fake_safetensors_bytes({hf_key: [0.1, 0.2]})
        )
        (dst / "adapter_config.json").write_text(
            json.dumps({"r": 8, "lora_alpha": 16, "target_modules": ["q_proj.linear"]}) + "\n"
        )

    opt = SimpleNamespace(param_groups=[], state_dict=lambda: {"s": 1})
    sched = SimpleNamespace(state_dict=lambda: {"last_epoch": 1})
    ckpt_dir, _ = vllm_train.save_vllm_grpo_checkpoint(
        tmp_path / "step-000001",
        model=None,
        optimizer=opt,
        scheduler=sched,
        state={
            "global_step": 1,
            "policy_version": 1,
            "optimizer_steps": 1,
            "curriculum_cursor": 1,
            "curriculum_order": [0, 1],
            "epoch": 0,
            "ref_mode": "disable_adapter",
            "init_adapter_sha256": None,
        },
        identity={"workflow": "online_grpo"},
        adapter_saver=save_adapter,
        tensor_saver=lambda obj, dst: dst.write_text(json.dumps(obj)),
        rng_capture=lambda: (
            {"python": list(random.getstate()), "numpy": None},
            {"cpu": [], "cuda": []},
        ),
    )

    inspected = vllm_train.inspect_vllm_grpo_checkpoint(
        ckpt_dir, expected_identity={"workflow": "online_grpo"}
    )
    assert inspected["state"]["global_step"] == 1
    assert inspected["identity"] == {"workflow": "online_grpo"}

    spec = workflow("online_grpo")
    assert spec.gpus == 2
    assert spec.module == "nlop.rl_lora.vllm_train"

    data = tmp_path / "data"
    data.mkdir()
    (data / "train.jsonl").write_text('{"id":"p1","prompt":"hello","split":"train"}\n')
    resumed_args = vllm_train.arguments(
        [
            "--model",
            TEST_MODEL,
            "--revision",
            PIN,
            "--output-dir",
            str(tmp_path / "out"),
            "--data-dir",
            str(data),
            *spec.default_train_args,
            "--resume",
            str(ckpt_dir),
        ]
    )
    assert resumed_args.advantage_norm == "dr_grpo"
    assert resumed_args.r3_mode == "replay"
    assert resumed_args.tis_mode == "clipped"
    assert resumed_args.resume == ckpt_dir


def test_overflow_spool_source_fault_and_full_task_id_in_worker_candidates(tmp_path):
    # Importance ratio overflow raises ValueError (not unhandled OverflowError)
    with pytest.raises(ValueError, match="overflow"):
        vllm_train.dr_grpo_sequence_loss_reference(
            new_logprobs_temp=[-1.0],
            learner_old_logprobs_temp=[-1.0],
            behavior_logprobs=[-900.0],
            new_logprobs_t1=[-1.0],
            ref_logprobs_t1=[-1.0],
            advantage=0.5,
            kl_coef=0.0,
            tis_mode="clipped",
        )

    # Spool source fault raises RewardSourceError, and unsafe request_id is rejected
    spool = SpoolRewardBackend(tmp_path / "spool", timeout_seconds=5.0, poll_interval=0.01)
    with pytest.raises(RewardRequestError, match="Unsafe"):
        spool.score_request(
            {
                "request_id": "../escape",
                "policy_version": 0,
                "step": 1,
                "task_id": "t0",
                "candidates": [{"candidate_id": "c0", "completion": "x=1"}],
            }
        )
    req_id = "d" * 32
    req_file = tmp_path / "spool/reward_requests" / f"{req_id}.json"
    resp_file = tmp_path / "spool/reward_responses" / f"{req_id}.json"

    def _respond_source_fault() -> None:
        import time

        while not req_file.exists():
            time.sleep(0.005)
        tmp_resp = resp_file.with_name(f".{resp_file.name}.tmp")
        tmp_resp.write_text(
            json.dumps(
                {
                    "request_id": req_id,
                    "error": "source",
                    "message": "missing evaluator manifest",
                    "fault": {"error": "source"},
                }
            ),
            encoding="utf-8",
        )
        tmp_resp.replace(resp_file)

    responder = threading.Thread(target=_respond_source_fault, daemon=True)
    responder.start()
    with pytest.raises(RewardSourceError, match="missing evaluator"):
        spool.score_request(
            {
                "request_id": req_id,
                "policy_version": 0,
                "step": 1,
                "task_id": "t0",
                "candidates": [{"candidate_id": "c0", "completion": "x=1"}],
            }
        )
    responder.join(timeout=2.0)

    # Full task_id preserved in candidate_id so tasks sharing a 12-char prefix never collide
    class TwoTaskLLM:
        def generate(self, inputs, _sp, **_kw):
            c = SimpleNamespace(
                token_ids=[10, INKLING_EOS_TOKEN_ID],
                text=f"{MESSAGE_MODEL}{CONTENT_TEXT}x=1{END_MESSAGE}{CONTENT_MODEL_END_SAMPLING}",
                finish_reason="stop",
                logprobs=[{10: -0.1}, {INKLING_EOS_TOKEN_ID: -0.1}],
            )
            return [SimpleNamespace(prompt_token_ids=[1, 2], outputs=[c]) for _ in inputs]

    eng = vllm_worker.VLLMGRPOEngine(
        weights=tmp_path,
        enable_return_routed_experts=False,
        llm=TwoTaskLLM(),
        sampling_params_factory=lambda **kw: kw,
    )
    out = eng.generate_batch(
        {
            "step": 1,
            "policy_version": 0,
            "group_size": 1,
            "return_routed_experts": False,
            "tasks": [
                {"task_id": "math_train_0001", "prompt_text": "a"},
                {"task_id": "math_train_0002", "prompt_text": "b"},
            ],
        }
    )
    cids = [t["candidates"][0]["candidate_id"] for t in out["tasks"]]
    assert len(set(cids)) == 2
    assert "math_train_0001" in cids[0] and "math_train_0002" in cids[1]


def test_torch_adamw_lambdalr_safetensors_numpy_checkpoint_resume_roundtrip(tmp_path):
    """Real PyTorch AdamW + LambdaLR + safetensors + NumPy/Torch RNG resume without requiring peft."""
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    st_torch = pytest.importorskip("safetensors.torch")

    hf_key = "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear.lora_A.weight"

    def save_adapter(param, dst: Path, _name: str) -> None:
        dst.mkdir(parents=True, exist_ok=True)
        st_torch.save_file(
            {hf_key: param.detach().cpu().contiguous().clone()},
            str(dst / "adapter_model.safetensors"),
        )
        (dst / "adapter_config.json").write_text(
            json.dumps({"r": 4, "lora_alpha": 8, "target_modules": ["q_proj.linear"]}) + "\n"
        )

    def load_adapter(param, raw: bytes, _name: str) -> None:
        loaded = st_torch.load(raw)
        with torch.no_grad():
            param.copy_(loaded[hf_key])

    torch.manual_seed(101)
    np.random.seed(202)
    random.seed(303)
    p = torch.nn.Parameter(torch.randn(4, 4))
    opt = torch.optim.AdamW([p], lr=8e-6, weight_decay=0.0, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lr_lambda=lambda s: vllm_train.cosine_warmup_lr_multiplier(
            s, total_steps=6, warmup_steps=2, lr=8e-6, min_lr=2e-6
        ),
    )
    (p.pow(2).sum()).backward()
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)

    state = {
        "global_step": 1,
        "policy_version": 1,
        "optimizer_steps": 1,
        "curriculum_cursor": 2,
        "curriculum_order": [0, 1, 2, 3],
        "epoch": 0,
        "ref_mode": "disable_adapter",
        "init_adapter_sha256": None,
    }
    ident = {"workflow": "online_grpo", "ref_mode": "disable_adapter", "total_steps": 6}
    ckpt, _ = vllm_train.save_vllm_grpo_checkpoint(
        tmp_path / "step-000001",
        model=p,
        optimizer=opt,
        scheduler=sched,
        state=state,
        identity=ident,
        adapter_saver=save_adapter,
    )
    verify_vllm_adapter_remap(ckpt / "adapter_vllm", expected_hf_dir=ckpt / "adapter")

    # Uninterrupted step 2
    n_exp = float(np.random.rand())
    t_exp = torch.randn(4, 4)
    r_exp = random.random()
    ((p * t_exp).sum()).backward()
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)
    p_exp = p.detach().clone()
    lr_exp = opt.param_groups[0]["lr"]

    # Corrupt scheduler.pt in a copy -> MUST fail closed without mutating live state!
    bad_ckpt = tmp_path / "bad_sched"
    shutil.copytree(ckpt, bad_ckpt)
    torch.save({"bogus": 1}, bad_ckpt / "scheduler.pt")
    mf = json.loads((bad_ckpt / "manifest.json").read_text())
    bad_bytes = (bad_ckpt / "scheduler.pt").read_bytes()
    mf["files"]["scheduler.pt"] = {
        "bytes": len(bad_bytes),
        "sha256": hashlib.sha256(bad_bytes).hexdigest(),
    }
    (bad_ckpt / "manifest.json").write_text(json.dumps(mf, sort_keys=True, indent=2) + "\n")

    p_bad = torch.nn.Parameter(torch.ones(4, 4))
    opt_bad = torch.optim.AdamW([p_bad], lr=8e-6, weight_decay=0.0, betas=(0.9, 0.95))
    sched_bad = torch.optim.lr_scheduler.LambdaLR(
        opt_bad,
        lr_lambda=lambda s: vllm_train.cosine_warmup_lr_multiplier(
            s, total_steps=6, warmup_steps=2, lr=8e-6, min_lr=2e-6
        ),
    )
    with pytest.raises(CheckpointError, match="last_epoch"):
        vllm_train.load_vllm_grpo_checkpoint(
            bad_ckpt,
            model=p_bad,
            optimizer=opt_bad,
            scheduler=sched_bad,
            expected_identity=ident,
            adapter_loader=load_adapter,
        )
    assert torch.equal(p_bad.detach(), torch.ones(4, 4))

    # Clean resume -> bit-for-bit identical step 2!
    np.random.seed(1)
    torch.manual_seed(1)
    random.seed(1)
    p2 = torch.nn.Parameter(torch.zeros(4, 4))
    opt2 = torch.optim.AdamW([p2], lr=8e-6, weight_decay=0.0, betas=(0.9, 0.95))
    sched2 = torch.optim.lr_scheduler.LambdaLR(
        opt2,
        lr_lambda=lambda s: vllm_train.cosine_warmup_lr_multiplier(
            s, total_steps=6, warmup_steps=2, lr=8e-6, min_lr=2e-6
        ),
    )
    vllm_train.load_vllm_grpo_checkpoint(
        ckpt,
        model=p2,
        optimizer=opt2,
        scheduler=sched2,
        expected_identity=ident,
        adapter_loader=load_adapter,
    )
    assert float(np.random.rand()) == n_exp
    assert torch.equal(torch.randn(4, 4), t_exp)
    assert random.random() == r_exp
    ((p2 * t_exp).sum()).backward()
    opt2.step()
    sched2.step()
    opt2.zero_grad(set_to_none=True)
    assert torch.equal(p2.detach(), p_exp)
    assert opt2.param_groups[0]["lr"] == pytest.approx(lr_exp)


def test_torch_looped_24layer_r3_nonreentrant_checkpointing_and_ablation_modes(tmp_path):
    """End-to-end 24-layer 48-visit CheckpointSafeR3 + use_reentrant=False + T=1.0 KL + ablations."""
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    from torch.utils.checkpoint import checkpoint

    from nlop.rl_lora.r3 import CheckpointSafeR3
    from nlop.rl_lora.vllm_backend import INKLING2_MINI_LAYOUT

    class Inkling2LoopTopKRouter(torch.nn.Module):
        def __init__(self, dim: int = 8) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(dim, 128, bias=False)
            self.routed_scaling_factor = 1.0

        def forward(self, x):
            logits = self.proj(x)
            scores = torch.sigmoid(logits.float())
            weights, indices = torch.topk(scores, k=8, dim=-1)
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
            return logits, weights, indices

    class MiniLoopedLayer(torch.nn.Module):
        def __init__(self, dim: int = 8) -> None:
            super().__init__()
            self.router = Inkling2LoopTopKRouter(dim)
            self.w = torch.nn.Linear(dim, dim, bias=False)
            self.lora = torch.nn.Linear(dim, dim, bias=False)
            torch.nn.init.constant_(self.lora.weight, 0.05)

        def forward(self, h, disable_lora: bool = False):
            flat = h.reshape(-1, h.shape[-1])
            _logits, weights, indices = self.router(flat)
            scale = (weights * (indices.float() + 1.0) * 1e-3).sum(dim=-1, keepdim=True)
            out = self.w(h) if disable_lora else (self.w(h) + self.lora(h))
            return h + out * scale.reshape(h.shape[0], h.shape[1], 1)

    class MiniInklingActor(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(32, 8)
            self.layers = torch.nn.ModuleList([MiniLoopedLayer(8) for _ in range(24)])
            self.head = torch.nn.Linear(8, 32, bias=False)
            self.config = SimpleNamespace(use_cache=False)
            self._disabled = False

        @contextlib.contextmanager
        def disable_adapter(self):
            self._disabled = True
            try:
                yield
            finally:
                self._disabled = False

        def forward(self, input_ids, attention_mask=None, use_cache=False, logits_to_keep=None):
            h = self.emb(input_ids)
            if self.training:
                h = h.detach().requires_grad_(True)
            for layer_id, _pass_idx in INKLING2_MINI_LAYOUT.execution_schedule():
                layer = self.layers[layer_id]
                if self.training:
                    h = checkpoint(layer, h, self._disabled, use_reentrant=False)
                else:
                    h = layer(h, self._disabled)
            logits = self.head(h)
            if logits_to_keep is not None:
                logits = logits[:, -int(logits_to_keep) :, :]
            return SimpleNamespace(logits=logits)

    torch.manual_seed(0)
    actor = MiniInklingActor()
    for p in actor.parameters():
        p.requires_grad = False
    trainable = {}
    for i, layer in enumerate(actor.layers):
        layer.lora.weight.requires_grad = True
        trainable[f"layers.{i}.lora.weight"] = layer.lora.weight

    r3 = CheckpointSafeR3(actor, require_routers=True)
    assert r3.router_count == 24
    prompt = {
        "id": "t0",
        "batch": {
            "input_ids": torch.tensor([[1, 2, 3, 4]]),
            "attention_mask": torch.ones((1, 4), dtype=torch.long),
        },
    }
    tokens = [5, 6, 7]
    routed = np.random.default_rng(7).integers(0, 128, size=(6, 48, 8), dtype=np.uint8)
    npy_path = tmp_path / "routed.npy"
    np.save(npy_path, routed)

    snap = vllm_train.vllm_routed_experts_to_r3_snapshot(
        routed, router_keys_by_layer=r3.router_indices, as_torch=True
    )
    r3.start_replay(snap, record_bwd=False)
    actor.eval()
    with torch.inference_mode():
        beh_lp, _ = vllm_train.completion_logprobs_fast(
            actor, prompt, tokens, temperature=0.7, device_transfer=lambda b: b
        )
    r3.stop()

    cand = {
        "candidate_id": "c0",
        "token_ids": tokens,
        "old_logprobs": beh_lp.tolist(),
        "routed_experts_path": str(npy_path),
    }
    opt = torch.optim.AdamW(trainable.values(), lr=1e-2)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda _s: 1.0)
    res_replay = vllm_train.backward_and_step_batch(
        model=actor,
        trainable=trainable,
        optimizer=opt,
        scheduler=sched,
        valid_items=[(prompt, cand, 0.5), (prompt, cand, 0.0)],
        batch_denom=2,
        ref_mode="disable_adapter",
        r3=r3,
        r3_mode="replay",
        tis_mode="clipped",
        tis_cap=2.0,
        clip_epsilon=0.2,
        kl_coef=0.05,
        temperature=0.7,
        token_norm="fixed_budget",
        max_tokens=16,
        max_grad_norm=1.0,
        off_policy_cfg=OffPolicyCorrectionConfig(require_routed_experts=True),
        parity_gate="fail",
        gradient_checkpointing=True,
        global_step=1,
        nonzero_var_groups=1,
        logprobs_fn=lambda m, p, t, temperature=1.0: vllm_train.completion_logprobs_fast(
            m, p, t, temperature=temperature, device_transfer=lambda b: b
        ),
        sanity_check_train_eval=True,
    )
    assert res_replay["updated"] is True
    assert res_replay["router_total_slots"] == 2 * 48 * 6
    assert res_replay["kl_ref_k3"] > 0.0
    assert res_replay["train_vs_eval_max_diff"] == pytest.approx(0.0, abs=1e-6)

    # No-R3 ablation (--r3-mode off --tis-mode off --parity-gate warn) runs cleanly with zero router slots
    res_off = vllm_train.backward_and_step_batch(
        model=actor,
        trainable=trainable,
        optimizer=opt,
        scheduler=sched,
        valid_items=[(prompt, cand, 0.5)],
        batch_denom=2,
        ref_mode="disable_adapter",
        r3=None,
        r3_mode="off",
        tis_mode="off",
        tis_cap=2.0,
        clip_epsilon=0.2,
        kl_coef=0.05,
        temperature=0.7,
        token_norm="fixed_budget",
        max_tokens=16,
        max_grad_norm=1.0,
        off_policy_cfg=OffPolicyCorrectionConfig(require_routed_experts=False),
        parity_gate="warn",
        gradient_checkpointing=True,
        global_step=2,
        nonzero_var_groups=1,
        logprobs_fn=lambda m, p, t, temperature=1.0: vllm_train.completion_logprobs_fast(
            m, p, t, temperature=temperature, device_transfer=lambda b: b
        ),
    )
    assert res_off["updated"] is True
    assert res_off["router_total_slots"] == 0
    r3.remove()


def test_extensible_mean_metrics_final_text_forwarding_and_nontest_curriculum(tmp_path):
    # 1. score_task_candidates forwards final_text (even when code == "") plus prompt & metadata
    seen: list[RewardCandidate] = []

    class MathMockBackend:
        def score_batch(self, items, **_kwargs):
            cands = list(items)
            seen.extend(cands)
            results = []
            for idx, c in enumerate(cands):
                ok = "\\boxed{42}" in c.completion
                results.append(
                    RewardCandidateResult(
                        candidate_id=c.candidate_id,
                        reward=1.0 if ok else 0.0,
                        passed=ok,
                        status="ok" if ok else "wrong_answer",
                        metrics={
                            "exact_match": 1.0 if ok else 0.0,
                            "format_ok": 1.0,
                            "step_idx": float(idx),
                        },
                    )
                )
            return RewardBatchResult(
                request_id="req-m",
                request_sha256="c" * 64,
                results=tuple(results),
                controls_passed=True,
                evaluator_identity=EVAL_ID_A,
                provenance={"evaluator_identity": EVAL_ID_A},
            )

    step_prompts = [
        {
            "id": "math_01",
            "prompt_text": "What is 6 * 7?",
            "metadata": {"ground_truth": "42"},
        }
    ]
    vllm_tasks = [
        {
            "task_id": "math_01",
            "candidates": [
                {
                    "candidate_id": "c0",
                    "raw_text": (
                        f"{MESSAGE_MODEL}{CONTENT_THINKING}6*7=42{END_MESSAGE}"
                        f"{MESSAGE_MODEL}{CONTENT_TEXT}The answer is \\boxed{{42}}."
                        f"{END_MESSAGE}{CONTENT_MODEL_END_SAMPLING}"
                    ),
                    "finish_reason": "stop",
                    "truncated": False,
                    "token_count": 12,
                },
                {
                    "candidate_id": "c1",
                    "raw_text": (
                        f"{MESSAGE_MODEL}{CONTENT_THINKING}6*7=41{END_MESSAGE}"
                        f"{MESSAGE_MODEL}{CONTENT_TEXT}The answer is \\boxed{{41}}."
                        f"{END_MESSAGE}{CONTENT_MODEL_END_SAMPLING}"
                    ),
                    "finish_reason": "stop",
                    "truncated": False,
                    "token_count": 11,
                },
                {
                    "candidate_id": "c2",
                    "raw_text": f"{MESSAGE_MODEL}{CONTENT_THINKING}still thinking",
                    "finish_reason": "length",
                    "truncated": True,
                    "token_count": 32,
                },
            ],
        }
    ]

    pack = vllm_train._collect_valid_step_items(
        step_prompts=step_prompts,
        vllm_tasks=vllm_tasks,
        reward_backend=MathMockBackend(),
        global_step=1,
        policy_version=0,
        advantage_norm="dr_grpo",
        on_control_fault="abort",
        max_consecutive_control_faults=2,
        identity_box={"evaluator_identity": None},
        consecutive_control_faults=0,
    )
    assert len(seen) == 2
    assert seen[0].completion == "The answer is \\boxed{42}."
    assert seen[1].completion == "The answer is \\boxed{41}."
    assert seen[0].prompt == "What is 6 * 7?"
    assert seen[0].metadata == {"ground_truth": "42"}

    assert pack["mean_reward"] == pytest.approx(1.0 / 3.0, abs=1e-4)
    assert pack["pass_rate"] == pytest.approx(1.0 / 3.0, abs=1e-4)
    assert pack["mean_metrics"] == {
        "exact_match": 0.5,
        "format_ok": 1.0,
        "step_idx": 0.5,
    }
    assert pack["task_summaries"][0]["passed"] == [True, False, False]
    assert pack["task_summaries"][0]["mean_metrics"] == {
        "exact_match": 0.5,
        "format_ok": 1.0,
        "step_idx": 0.5,
    }

    # 2. Staged non-test directory layout filters train vs validation cleanly
    staged = tmp_path / "staged_nontest"
    staged.mkdir(parents=True)
    (staged / "train.jsonl").write_text(
        json.dumps(
            {
                "task_id": "tr_001",
                "split": "train",
                "prompt": "Compute 3 * 14",
                "ground_truth": "42",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (staged / "val.jsonl").write_text(
        json.dumps(
            {
                "task_id": "val_001",
                "split": "validation",
                "prompt": "Compute 7 + 8",
                "ground_truth": "15",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    rows, sha = vllm_train.load_train_curriculum(staged)
    assert len(rows) == 1
    assert rows[0]["id"] == "tr_001"
    assert rows[0]["split"] == "train"
    assert len(sha) == 64

    with pytest.raises(ValueError, match="val_001"):
        vllm_train.load_train_curriculum(staged, curriculum_jsonl=staged / "val.jsonl")


def test_extract_lora_targets_and_peft_019_compaction_identity(tmp_path):
    suffixes = (
        "q_proj.linear",
        "k_proj.linear",
        "v_proj.linear",
        "o_proj.linear",
        "o_proj.gate_proj",
    )
    expected_120 = sorted(
        f"model.language_model.layers.{layer}.self_attn.{proj}"
        for layer in range(24)
        for proj in suffixes
    )
    assert len(expected_120) == 120
    tensor_dict = {
        f"base_model.model.{mod}.lora_{ab}.weight": [0.1, -0.2]
        for mod in expected_120
        for ab in ("A", "B")
    }
    assert vllm_train.extract_lora_targets_from_state_dict_keys(list(tensor_dict)) == expected_120

    # Fail-closed on empty, bare string, missing ".lora_", or empty module path
    for bad_keys in (
        [],
        "base_model.model.foo.lora_A.weight",
        ["base_model.model.lm_head.weight"],
        [".lora_A.weight"],
        ["base_model.model..lora_A.weight"],
    ):
        with pytest.raises(CheckpointError):
            vllm_train.extract_lora_targets_from_state_dict_keys(bad_keys)

    # _disambiguate_saved_target_modules rewrites "gate_proj" -> "o_proj.gate_proj" when safe
    compacted_5 = ["gate_proj", "k_proj.linear", "o_proj.linear", "q_proj.linear", "v_proj.linear"]
    cfg_clean = {"r": 16, "lora_alpha": 32, "target_modules": list(compacted_5)}
    vllm_train._disambiguate_saved_target_modules(cfg_clean, list(tensor_dict))
    assert cfg_clean["target_modules"] == [
        "k_proj.linear",
        "o_proj.gate_proj",
        "o_proj.linear",
        "q_proj.linear",
        "v_proj.linear",
    ]

    # When an actual non-attention .mlp.gate_proj is present, bare "gate_proj" is NOT rewritten
    cfg_mixed = {"r": 16, "lora_alpha": 32, "target_modules": list(compacted_5)}
    mixed_keys = list(tensor_dict) + [
        "base_model.model.model.language_model.layers.0.mlp.gate_proj.lora_A.weight"
    ]
    vllm_train._disambiguate_saved_target_modules(cfg_mixed, mixed_keys)
    assert cfg_mixed["target_modules"] == compacted_5

    # Simulate Phase 1 -> Phase 2 checkpoint round-trip with PEFT 0.19.1's 5 compacted suffixes
    def save_adapter(_mdl, dst: Path, _name: str) -> None:
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "adapter_model.safetensors").write_bytes(_make_fake_safetensors_bytes(tensor_dict))
        (dst / "adapter_config.json").write_text(
            json.dumps({"r": 16, "lora_alpha": 32, "target_modules": compacted_5}) + "\n",
            encoding="utf-8",
        )

    def load_adapter(holder: dict, raw: bytes, name: str) -> None:
        holder[name] = _decode_fake_safetensors_bytes(raw)

    base_argv = [
        "--model",
        TEST_MODEL,
        "--revision",
        PIN,
        "--output-dir",
        str(tmp_path / "out"),
        "--data-dir",
        str(tmp_path / "data"),
    ]
    args = vllm_train.arguments(base_argv)
    id_phase1 = vllm_train.build_training_identity(
        args,
        curriculum_sha256="c" * 64,
        ref_mode="disable_adapter",
        init_adapter_sha256=None,
        lora_rank=16,
        lora_alpha=32,
        target_modules=expected_120,
    )
    opt = SimpleNamespace(
        param_groups=[], state_dict=lambda: {"s": 1}, load_state_dict=lambda _d: None
    )
    sched = SimpleNamespace(state_dict=lambda: {"last_epoch": 1}, load_state_dict=lambda _d: None)
    ckpt_dir, _ = vllm_train.save_vllm_grpo_checkpoint(
        tmp_path / "step-000001",
        model=None,
        optimizer=opt,
        scheduler=sched,
        state={
            "global_step": 1,
            "policy_version": 1,
            "optimizer_steps": 1,
            "curriculum_cursor": 1,
            "curriculum_order": [0, 1],
            "epoch": 0,
            "ref_mode": "disable_adapter",
            "init_adapter_sha256": None,
        },
        identity=id_phase1,
        adapter_saver=save_adapter,
        tensor_saver=lambda obj, dst: dst.write_text(json.dumps(obj), encoding="utf-8"),
        rng_capture=lambda: (
            {"python": list(random.getstate()), "numpy": None},
            {"cpu": [], "cuda": []},
        ),
    )
    verify_vllm_adapter_remap(ckpt_dir / "adapter_vllm", expected_hf_dir=ckpt_dir / "adapter")

    # Old buggy resume identity (5 compacted suffixes) MUST fail closed
    id_buggy = vllm_train.build_training_identity(
        args,
        curriculum_sha256="c" * 64,
        ref_mode="disable_adapter",
        init_adapter_sha256=None,
        lora_rank=16,
        lora_alpha=32,
        target_modules=compacted_5,
    )
    with pytest.raises(CheckpointError, match="identity"):
        vllm_train.load_vllm_grpo_checkpoint(
            ckpt_dir,
            model={},
            optimizer=opt,
            scheduler=sched,
            expected_identity=id_buggy,
            adapter_loader=load_adapter,
            tensor_loader=lambda raw: json.loads(raw.decode("utf-8")),
            rng_restore=lambda _m, _t: None,
        )

    # Canonical resume identity derived from attached tensor keys MUST succeed
    decoded_keys = list(
        _decode_fake_safetensors_bytes(
            (ckpt_dir / "adapter/adapter_model.safetensors").read_bytes()
        )
    )
    id_fixed = vllm_train.build_training_identity(
        args,
        curriculum_sha256="c" * 64,
        ref_mode="disable_adapter",
        init_adapter_sha256=None,
        lora_rank=16,
        lora_alpha=32,
        target_modules=vllm_train.extract_lora_targets_from_state_dict_keys(decoded_keys),
    )
    loaded_holder: dict = {}
    restored = vllm_train.load_vllm_grpo_checkpoint(
        ckpt_dir,
        model=loaded_holder,
        optimizer=opt,
        scheduler=sched,
        expected_identity=id_fixed,
        adapter_loader=load_adapter,
        tensor_loader=lambda raw: json.loads(raw.decode("utf-8")),
        rng_restore=lambda _m, _t: None,
    )
    assert restored["state"]["global_step"] == 1
    assert set(loaded_holder["default"]) == set(tensor_dict)


def test_vllm_worker_main_signal_and_engine_teardown_before_shutdown_complete(
    tmp_path, monkeypatch, capsys
):
    import signal
    from http.server import HTTPServer

    events: list[str] = []

    class DummyLLM:
        def __init__(self, **_kwargs) -> None:
            events.append("llm_init")

        def __del__(self) -> None:
            events.append("llm_deleted")
            print("[DummyLLM] deleted", flush=True)

    orig_sigterm = signal.getsignal(signal.SIGTERM)
    orig_sigint = signal.getsignal(signal.SIGINT)
    sent_signal = {"done": False}
    orig_handle_request = HTTPServer.handle_request

    def _trigger_sigterm_once(self) -> None:
        if not sent_signal["done"]:
            sent_signal["done"] = True
            os.kill(os.getpid(), signal.SIGTERM)
            return
        orig_handle_request(self)

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=DummyLLM))
    monkeypatch.setattr(HTTPServer, "handle_request", _trigger_sigterm_once)

    rc = vllm_worker.main(["--weights", str(tmp_path), "--port", "0", "--disable-routed-experts"])
    assert rc == 0
    assert sent_signal["done"] is True
    assert signal.getsignal(signal.SIGTERM) is orig_sigterm
    assert signal.getsignal(signal.SIGINT) is orig_sigint

    stdout = capsys.readouterr().out
    assert "llm_deleted" in events
    assert "[DummyLLM] deleted" in stdout
    assert "[vLLM-Engine] Shutdown complete." in stdout
    assert stdout.index("[DummyLLM] deleted") < stdout.index("[vLLM-Engine] Shutdown complete.")


def test_torch_peft_019_suffix_compaction_resume_and_gate_proj_isolation(tmp_path):
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    pytest.importorskip("safetensors")

    class StubLinearWrap(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(4, 4, bias=False)

        def forward(self, x):
            return self.linear(x)

    class StubOProj(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(4, 4, bias=False)
            self.gate_proj = torch.nn.Linear(4, 4, bias=False)

        def forward(self, x):
            return self.linear(x) * torch.sigmoid(self.gate_proj(x))

    class StubSelfAttn(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = StubLinearWrap()
            self.k_proj = StubLinearWrap()
            self.v_proj = StubLinearWrap()
            self.o_proj = StubOProj()
            self.relative_position_bias = StubLinearWrap()

        def forward(self, x):
            return self.o_proj(
                self.q_proj(x) + self.k_proj(x) + self.v_proj(x) + self.relative_position_bias(x)
            )

    class StubMlp(torch.nn.Module):
        def __init__(self, *, with_gate_proj: bool = False) -> None:
            super().__init__()
            self.gate_up_proj = torch.nn.Linear(4, 4, bias=False)
            if with_gate_proj:
                self.gate_proj = torch.nn.Linear(4, 4, bias=False)

        def forward(self, x):
            out = self.gate_up_proj(x)
            if hasattr(self, "gate_proj"):
                out = out + self.gate_proj(x)
            return out

    class StubLayer(torch.nn.Module):
        def __init__(self, *, with_mlp_gate_proj: bool = False) -> None:
            super().__init__()
            self.self_attn = StubSelfAttn()
            self.mlp = StubMlp(with_gate_proj=with_mlp_gate_proj)

        def forward(self, x):
            return self.mlp(self.self_attn(x))

    class StubLanguageModel(torch.nn.Module):
        def __init__(self, *, with_mlp_gate_proj: bool = False) -> None:
            super().__init__()
            self.layers = torch.nn.ModuleList(
                [StubLayer(with_mlp_gate_proj=with_mlp_gate_proj) for _ in range(24)]
            )

        def forward(self, x):
            h = x
            for layer in self.layers:
                h = layer(h)
            return h

    class StubVisual(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList(
                [
                    torch.nn.ModuleDict(
                        {
                            "self_attn": torch.nn.ModuleDict(
                                {"qkv": torch.nn.Linear(4, 4, bias=False)}
                            )
                        }
                    )
                ]
            )

    class StubRootModel(torch.nn.Module):
        def __init__(self, *, with_mlp_gate_proj: bool = False) -> None:
            super().__init__()
            self.language_model = StubLanguageModel(with_mlp_gate_proj=with_mlp_gate_proj)
            self.visual = StubVisual()

    class InklingStub24Base(torch.nn.Module):
        def __init__(self, *, with_mlp_gate_proj: bool = False) -> None:
            super().__init__()
            self.config = SimpleNamespace(model_type="inkling2_loop")
            self.model = StubRootModel(with_mlp_gate_proj=with_mlp_gate_proj)

        def forward(self, x):
            return self.model.language_model(x)

    def make_opt_sched(mdl):
        opt = torch.optim.AdamW([p for p in mdl.parameters() if p.requires_grad], lr=1e-3)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lr_lambda=lambda s: vllm_train.cosine_warmup_lr_multiplier(
                s, total_steps=6, warmup_steps=2, lr=1e-3, min_lr=1e-4
            ),
        )
        return opt, sched

    base_argv = [
        "--model",
        TEST_MODEL,
        "--revision",
        PIN,
        "--output-dir",
        str(tmp_path / "out"),
        "--data-dir",
        str(tmp_path / "data"),
        "--steps",
        "6",
    ]
    args = vllm_train.arguments(base_argv)

    # Sub-case A: 24-layer InklingStub24Base -> PEFT 0.19 compaction -> save -> resume parity
    torch.manual_seed(42)
    random.seed(42)
    base = InklingStub24Base(with_mlp_gate_proj=False)
    base_sd = copy.deepcopy(base.state_dict())
    selected_targets, resolved_preset = select_lora_target_modules(
        base, preset="auto", config=base.config
    )
    assert resolved_preset == "inkling-attn"
    assert len(selected_targets) == 120
    expected_targets = sorted(selected_targets)

    model = peft.get_peft_model(
        base,
        peft.LoraConfig(
            r=2,
            lora_alpha=4,
            lora_dropout=0.0,
            target_modules=expected_targets,
            bias="none",
        ),
    )
    assert set(model.peft_config["default"].target_modules) == {
        "gate_proj",
        "k_proj.linear",
        "o_proj.linear",
        "q_proj.linear",
        "v_proj.linear",
    }
    targets_p1 = vllm_train.extract_attached_lora_targets(model, adapter_name="default")
    assert targets_p1 == expected_targets
    assert all("visual" not in t and "mlp" not in t for t in targets_p1)

    opt, sched = make_opt_sched(model)
    x1 = torch.randn(2, 4)
    opt.zero_grad(set_to_none=True)
    model(x1).pow(2).mean().backward()
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)

    id_p1 = vllm_train.build_training_identity(
        args,
        curriculum_sha256="c" * 64,
        ref_mode="disable_adapter",
        init_adapter_sha256=None,
        lora_rank=2,
        lora_alpha=4,
        target_modules=targets_p1,
    )
    state = {
        "global_step": 1,
        "policy_version": 1,
        "optimizer_steps": 1,
        "curriculum_cursor": 2,
        "curriculum_order": [0, 1, 2, 3],
        "epoch": 0,
        "ref_mode": "disable_adapter",
        "init_adapter_sha256": None,
        "evaluator_identity": None,
        "wandb_run": None,
        "parent_run": None,
    }
    ckpt_dir, _ = vllm_train.save_vllm_grpo_checkpoint(
        tmp_path / "step-000001",
        model=model,
        optimizer=opt,
        scheduler=sched,
        state=state,
        identity=id_p1,
    )
    saved_cfg = json.loads((ckpt_dir / "adapter/adapter_config.json").read_text(encoding="utf-8"))
    assert saved_cfg["target_modules"] == [
        "k_proj.linear",
        "o_proj.gate_proj",
        "o_proj.linear",
        "q_proj.linear",
        "v_proj.linear",
    ]
    verify_vllm_adapter_remap(ckpt_dir / "adapter_vllm", expected_hf_dir=ckpt_dir / "adapter")

    # Uninterrupted step 2 ground truth
    x2_expected = torch.randn(2, 4) + random.random()
    model(x2_expected).pow(2).mean().backward()
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)
    expected_sd = copy.deepcopy(model.state_dict())
    expected_lr_after = opt.param_groups[0]["lr"]

    # Create a legacy Phase-1-style copy with raw PEFT 0.19.1 bare "gate_proj" in adapter_config.json
    legacy_ckpt = tmp_path / "legacy-step-000001"
    shutil.copytree(ckpt_dir, legacy_ckpt)
    legacy_cfg = dict(saved_cfg)
    legacy_cfg["target_modules"] = [
        "gate_proj",
        "k_proj.linear",
        "o_proj.linear",
        "q_proj.linear",
        "v_proj.linear",
    ]
    (legacy_ckpt / "adapter/adapter_config.json").write_bytes(vllm_train._json_bytes(legacy_cfg))
    remap_hf_lora_to_vllm(legacy_ckpt / "adapter", legacy_ckpt / "adapter_vllm", overwrite=True)
    mf = json.loads((legacy_ckpt / "manifest.json").read_text(encoding="utf-8"))
    for rel in (
        "adapter/adapter_config.json",
        "adapter_vllm/adapter_config.json",
        "adapter_vllm/adapter_model.safetensors",
        "adapter_vllm/remap_manifest.json",
    ):
        raw = (legacy_ckpt / rel).read_bytes()
        mf["files"][rel] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    (legacy_ckpt / "manifest.json").write_bytes(vllm_train._json_bytes(mf))

    # Both the disambiguated checkpoint AND legacy bare-"gate_proj" checkpoint resume cleanly!
    for resume_dir in (ckpt_dir, legacy_ckpt):
        random.seed(999)
        torch.manual_seed(999)
        fresh_base = InklingStub24Base(with_mlp_gate_proj=False)
        fresh_base.load_state_dict(base_sd)
        resumed_model = peft.PeftModel.from_pretrained(
            fresh_base, str(resume_dir / "adapter"), adapter_name="default", is_trainable=True
        )
        targets_p2 = vllm_train.extract_attached_lora_targets(resumed_model, adapter_name="default")
        assert targets_p2 == targets_p1
        id_p2 = vllm_train.build_training_identity(
            args,
            curriculum_sha256="c" * 64,
            ref_mode="disable_adapter",
            init_adapter_sha256=None,
            lora_rank=2,
            lora_alpha=4,
            target_modules=targets_p2,
        )
        r_opt, r_sched = make_opt_sched(resumed_model)
        vllm_train.load_vllm_grpo_checkpoint(
            resume_dir,
            model=resumed_model,
            optimizer=r_opt,
            scheduler=r_sched,
            expected_identity=id_p2,
        )
        x2_actual = torch.randn(2, 4) + random.random()
        assert torch.equal(x2_actual, x2_expected)
        resumed_model(x2_actual).pow(2).mean().backward()
        r_opt.step()
        r_sched.step()
        r_opt.zero_grad(set_to_none=True)
        assert r_opt.param_groups[0]["lr"] == pytest.approx(expected_lr_after)
        assert set(resumed_model.state_dict()) == set(expected_sd)
        for k in expected_sd:
            assert torch.equal(resumed_model.state_dict()[k], expected_sd[k])

    # Sub-case B: Model WITH mlp.gate_proj -> disambiguation + fail-closed isolation
    mlp_gate_base = InklingStub24Base(with_mlp_gate_proj=True)
    mlp_sel, _ = select_lora_target_modules(
        mlp_gate_base, preset="auto", config=mlp_gate_base.config
    )
    assert len(mlp_sel) == 120
    mlp_model = peft.get_peft_model(
        mlp_gate_base,
        peft.LoraConfig(
            r=2,
            lora_alpha=4,
            lora_dropout=0.0,
            target_modules=sorted(mlp_sel),
            bias="none",
        ),
    )
    assert "gate_proj" not in mlp_model.peft_config["default"].target_modules
    assert "o_proj.gate_proj" in mlp_model.peft_config["default"].target_modules
    attached_mlp_model = vllm_train.extract_attached_lora_targets(mlp_model, adapter_name="default")
    assert len(attached_mlp_model) == 120
    assert all("mlp.gate_proj" not in t for t in attached_mlp_model)

    # Disambiguated ckpt_dir ("o_proj.gate_proj") loads cleanly onto InklingStub24WithMlpGateBase
    clean_mlp_base = InklingStub24Base(with_mlp_gate_proj=True)
    clean_mlp_reloaded = peft.PeftModel.from_pretrained(
        clean_mlp_base, str(ckpt_dir / "adapter"), adapter_name="default", is_trainable=True
    )
    assert vllm_train.extract_attached_lora_targets(clean_mlp_reloaded) == targets_p1

    # Legacy bare-"gate_proj" checkpoint onto InklingStub24WithMlpGateBase MUST fail closed!
    bad_mlp_base = InklingStub24Base(with_mlp_gate_proj=True)
    bad_mlp_reloaded = peft.PeftModel.from_pretrained(
        bad_mlp_base, str(legacy_ckpt / "adapter"), adapter_name="default", is_trainable=True
    )
    bad_targets = vllm_train.extract_attached_lora_targets(bad_mlp_reloaded)
    assert len(bad_targets) == 144
    assert any("mlp.gate_proj" in t for t in bad_targets)
    bad_opt, bad_sched = make_opt_sched(bad_mlp_reloaded)
    bad_id = vllm_train.build_training_identity(
        args,
        curriculum_sha256="c" * 64,
        ref_mode="disable_adapter",
        init_adapter_sha256=None,
        lora_rank=2,
        lora_alpha=4,
        target_modules=bad_targets,
    )
    with pytest.raises(CheckpointError, match="identity"):
        vllm_train.load_vllm_grpo_checkpoint(
            legacy_ckpt,
            model=bad_mlp_reloaded,
            optimizer=bad_opt,
            scheduler=bad_sched,
            expected_identity=bad_id,
        )
    with pytest.raises(CheckpointError, match="Optimizer state incompatible"):
        vllm_train.load_vllm_grpo_checkpoint(
            legacy_ckpt,
            model=bad_mlp_reloaded,
            optimizer=bad_opt,
            scheduler=bad_sched,
            expected_identity=id_p1,
        )
    clean_opt, clean_sched = make_opt_sched(clean_mlp_reloaded)
    with pytest.raises(CheckpointError, match="tensor keys"):
        vllm_train.load_vllm_grpo_checkpoint(
            legacy_ckpt,
            model=bad_mlp_reloaded,
            optimizer=clean_opt,
            scheduler=clean_sched,
            expected_identity=id_p1,
        )
