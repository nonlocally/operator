"""Comprehensive CPU unit tests for node-level multi-GPU FSDP2 LoRA."""

from __future__ import annotations

import ast
import base64
import json
import math
import struct
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from nlop import model_families
from nlop.inkling import _encode_safetensors_bytes, _parse_safetensors_bytes
from nlop.node_lora import (
    fsdp_grpo,
    fsdp_loader,
    fsdp_sft,
    glm5_patches,
    vllm_rust_client,
)
from nlop.rewards import (
    ControlProbe,
    InProcessRewardBackend,
    RewardCandidate,
    RewardCandidateResult,
    RewardHTTPClient,
    RewardServer,
    RewardSourceError,
    SpoolRewardBackend,
    build_reward_backend,
    is_loopback_host,
)
from nlop.rl_lora.checkpoint import CheckpointError
from nlop.rl_lora.vllm_backend import (
    GLM5_FLASH_LAYOUT,
    VLLMRolloutError,
    encode_npy_bytes_u8,
    encode_npy_bytes_u16,
)
from nlop.sft_lora.train import assistant_token_labels
from nlop.workflows import WORKFLOWS, workflow

PIN = "46a050bec13002ad29ee795c16e61cf4fa3c4a9c"


# ---------------------------------------------------------------------------
# Helpers for synthetic GLM-5.3 safetensors, mock models, and mock processors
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


def _make_synthetic_glm5_hf_adapter(
    dest: Path,
    *,
    include_vision_key: bool = False,
    extra_keys: dict[str, tuple[list[int], list[float]]] | None = None,
) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, tuple[list[int], list[float]]] = {}
    # KDA layer 0 (9 projections including forget_gate.f_a_proj and forget_gate.f_b_proj)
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
    target_modules: list[str] = []
    for layer_idx, suffixes in ((0, kda_suffixes), (3, mla_suffixes)):
        for s_idx, suffix in enumerate(suffixes):
            mod_path = f"model.language_model.layers.{layer_idx}{suffix}"
            target_modules.append(mod_path)
            base_val = 0.25 * (s_idx + 1)
            tensors[f"base_model.model.{mod_path}.lora_A.weight"] = (
                [2, 2],
                [base_val, -base_val, 0.5, 1.5],
            )
            tensors[f"base_model.model.{mod_path}.lora_B.weight"] = (
                [2, 2],
                [0.125, -0.125, 0.0, 0.75],
            )
    if include_vision_key:
        tensors["base_model.model.model.visual.blocks.0.self_attn.q_proj.lora_A.weight"] = (
            [2, 2],
            [1.0, 2.0, 3.0, 4.0],
        )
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


class _FakeGlm5Model:
    """Mimics GLM-5.3-Flash 45L (34 KDA + 11 MLA) + vision tower + MoE experts."""

    def __init__(self) -> None:
        self._modules: list[tuple[str, Any]] = []
        kda_layers = [i for i in range(45) if i % 4 != 3]  # 34 KDA layers
        mla_layers = [i for i in range(45) if i % 4 == 3]  # 11 MLA layers
        assert len(kda_layers) == 34 and len(mla_layers) == 11

        for idx in kda_layers:
            prefix = f"model.language_model.layers.{idx}"
            for suffix in (
                ".self_attn.q_proj",
                ".self_attn.k_proj",
                ".self_attn.v_proj",
                ".self_attn.b_proj",
                ".self_attn.forget_gate.f_a_proj",
                ".self_attn.forget_gate.f_b_proj",
                ".self_attn.g_a_proj",
                ".self_attn.g_b_proj",
                ".self_attn.o_proj",
                ".mlp.gate_proj",
                ".mlp.up_proj",
                ".mlp.down_proj",
            ):
                self._modules.append((prefix + suffix, _FakeLinear()))
            self._modules.append((prefix + ".self_attn.norm", _FakeNonLinear()))

        for idx in mla_layers:
            prefix = f"model.language_model.layers.{idx}"
            for suffix in (
                ".self_attn.q_a_proj",
                ".self_attn.q_b_proj",
                ".self_attn.kv_a_proj_with_mqa",
                ".self_attn.kv_b_proj",
                ".self_attn.o_proj",
                ".mlp.experts.0.gate_proj",
            ):
                self._modules.append((prefix + suffix, _FakeLinear()))

        # Vision tower with overlapping projection names (MUST be excluded!)
        for v_idx in range(4):
            for suffix in (
                ".self_attn.q_proj",
                ".self_attn.k_proj",
                ".self_attn.v_proj",
                ".self_attn.o_proj",
            ):
                self._modules.append((f"model.visual.blocks.{v_idx}{suffix}", _FakeLinear()))
                self._modules.append((f"model.vision_tower.layers.{v_idx}{suffix}", _FakeLinear()))

    def named_modules(self):
        return iter(self._modules)


class _MockLocalBuf:
    """Pure-Python mutable tensor buffer for RefAdapterSwapper CPU tests without torch."""

    def __init__(self, values: list[float], shape: tuple[int, ...]) -> None:
        self.values = list(values)
        self.shape = tuple(shape)
        self.nbytes = len(values) * 4

    def copy_(self, other: _MockLocalBuf) -> _MockLocalBuf:
        if other.shape != self.shape:
            raise ValueError(f"Shape mismatch: {other.shape} != {self.shape}")
        self.values[:] = list(other.values)
        return self


class _MockDTensorParam:
    def __init__(self, values: list[float], shape: tuple[int, ...], *, requires_grad: bool = True):
        self._local = _MockLocalBuf(values, shape)
        self.shape = shape
        self.requires_grad = requires_grad

    def to_local(self) -> _MockLocalBuf:
        return self._local


# ---------------------------------------------------------------------------
# 1. Pure-stdlib lazy import invariant & stdlib non-shadowing
# ---------------------------------------------------------------------------


def test_pure_stdlib_lazy_import_all_node_lora_modules():
    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    script = f"""
import operator
import sys
from pathlib import Path

assert operator.add(2, 3) == 5
assert not Path(operator.__file__).resolve().is_relative_to(Path({repo_src!r}).resolve())

import nlop
import nlop.node_lora
import nlop.node_lora.glm5_patches
import nlop.node_lora.inkling2_patches
import nlop.node_lora.fsdp_loader
import nlop.node_lora.vllm_rust_client
import nlop.node_lora.fsdp_sft
import nlop.node_lora.fsdp_grpo

assert nlop.node_lora.compute_dp_token_loss_weight(4, 16, 4) == 1.0
forbidden = {{"torch", "transformers", "peft", "vllm", "numpy", "PIL", "safetensors", "wandb"}}
loaded = sorted(m for m in forbidden if m in sys.modules)
assert not loaded, f"Forbidden heavy modules imported at import time: {{loaded}}"
print("LAZY_IMPORT_OK")
"""
    res = subprocess.run(
        [sys.executable, "-c", script],
        env={"PYTHONPATH": repo_src},
        capture_output=True,
        text=True,
        check=True,
    )
    assert "LAZY_IMPORT_OK" in res.stdout

    isolated_probe = f"""
import importlib.util
import operator
import sys
from pathlib import Path

sys.path.insert(0, {repo_src!r})
for missing_pkg in ("torch", "numpy", "peft", "transformers"):
    assert importlib.util.find_spec(missing_pkg) is None, f"{{missing_pkg}} unexpectedly visible"
assert operator.add(7, 8) == 15
assert not Path(operator.__file__).resolve().is_relative_to(Path({repo_src!r}).resolve())

import nlop
import nlop.node_lora
import nlop.node_lora.glm5_patches
import nlop.node_lora.inkling2_patches
import nlop.node_lora.fsdp_loader
import nlop.node_lora.vllm_rust_client
import nlop.node_lora.fsdp_sft
import nlop.node_lora.fsdp_grpo

assert nlop.node_lora.plan_dp_waves([1, 2, 3], world_size=2)[1][1][1] is False
print("ISOLATED_OK")
"""
    isolated_res = subprocess.run(
        [sys.executable, "-I", "-S", "-c", isolated_probe],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ISOLATED_OK" in isolated_res.stdout

    for mod_name, script_name in (
        ("nlop.node_lora.fsdp_sft", "nlop-node-sft"),
        ("nlop.node_lora.fsdp_grpo", "nlop-node-grpo"),
    ):
        help_probe = (
            "import importlib, sys\n"
            f"mod = importlib.import_module({mod_name!r})\n"
            "try:\n"
            "    mod.main(['--help'])\n"
            "except SystemExit as exc:\n"
            "    assert exc.code == 0\n"
            "forbidden = {'torch', 'transformers', 'peft', 'vllm', 'numpy', 'PIL', 'safetensors', 'wandb'}\n"
            "assert not (forbidden & set(sys.modules))\n"
            "print('HELP_OK')\n"
        )
        help_res = subprocess.run(
            [sys.executable, "-c", help_probe],
            env={"PYTHONPATH": repo_src},
            capture_output=True,
            text=True,
            check=True,
        )
        assert "HELP_OK" in help_res.stdout

        script_path = Path(sys.executable).with_name(script_name)
        assert script_path.exists(), f"Missing console script: {script_path}"
        cli_help = subprocess.run(
            [str(script_path), "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "usage:" in cli_help.stdout.lower()


# ---------------------------------------------------------------------------
# 2. GLM-5.3 reasoning_effort & SFT/RFT rendering
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("low", "low"),
        ("high", "high"),
        ("max", "max"),
        ("LOW", "low"),
        ("  High  ", "high"),
        ("MAX", "max"),
    ],
)
def test_normalize_glm5_reasoning_effort_accepts_valid(raw, expected):
    assert glm5_patches.normalize_glm5_reasoning_effort(raw) == expected
    assert glm5_patches.normalize_glm5_reasoning_effort() == "low"


@pytest.mark.parametrize(
    "bad",
    ["none", "medium", "minimal", "xhigh", "0.2", "0", "1.0", "", "   ", 0.2, 0, None, True, False],
)
def test_normalize_glm5_reasoning_effort_rejects_silent_max_triggers(bad):
    with pytest.raises(ValueError, match="reasoning_effort"):
        glm5_patches.normalize_glm5_reasoning_effort(bad)


def test_render_glm5_sft_pair_direct_sft_and_raw_rft_eos_and_bpe_boundary():
    class _Glm5MockProcessor:
        """Simulates GLM-5.3's real Jinja behavior: gen prompt adds <think>\\n; direct omits EOS."""

        def __init__(self) -> None:
            self.seen_efforts: list[str] = []

        def apply_chat_template(
            self,
            messages,
            *,
            tokenize=False,
            add_generation_prompt=False,
            reasoning_effort="low",
            clear_thinking=True,
        ):
            assert tokenize is False
            self.seen_efforts.append(reasoning_effort)
            user_txt = messages[0]["content"]
            if add_generation_prompt:
                return f"[gMASK]<sop><|user|>\n{user_txt}<|assistant|>\n<think>\n"
            # Direct SFT Jinja omits <think> prefix AND omits trailing <|user|> EOS!
            assistant_txt = messages[1]["content"]
            return f"[gMASK]<sop><|user|>\n{user_txt}<|assistant|>\n{assistant_txt}"

    proc = _Glm5MockProcessor()
    msgs = [{"role": "user", "content": "Write a Python function."}]

    # Case 1: Direct SFT — closes <think> without \n+\n merge and appends exact single <|user|>
    p_dir, full_dir = glm5_patches.render_glm5_sft_pair(
        proc, msgs, "def solve():\n    pass", reasoning_effort="low", raw_completion=False
    )
    assert full_dir.startswith(p_dir)
    suffix_dir = full_dir[len(p_dir) :]
    assert not suffix_dir.startswith("\n")  # prevents \n + \n BPE merge!
    assert suffix_dir.startswith("</think>\n")
    assert full_dir.endswith("<|user|>")
    assert not full_dir.endswith("<|user|><|user|>")
    assert proc.seen_efforts[-1] == "low"

    # Case 2: Raw RFT WITHOUT <|user|> and starting with leading \n
    p_rft1, full_rft1 = glm5_patches.render_glm5_sft_pair(
        proc,
        msgs,
        "\nStep 1: check constraints.\n</think>\n```python\nx = 1\n```",
        reasoning_effort="high",
        raw_completion=True,
    )
    assert full_rft1.startswith(p_rft1)
    assert not full_rft1[len(p_rft1) :].startswith("\n")
    assert full_rft1.endswith("<|user|>")
    assert not full_rft1.endswith("<|user|><|user|>")

    # Case 3: Raw RFT ALREADY ending in <|user|> (and doubled <|user|><|user|>) -> single <|user|>
    for raw_target in (
        "plan\n</think>\nprint(1)<|user|>",
        "plan\n</think>\nprint(1)<|user|>\n",
        "plan\n</think>\nprint(1)<|user|><|user|>",
    ):
        p_rft2, full_rft2 = glm5_patches.render_glm5_sft_pair(
            proc, msgs, raw_target, reasoning_effort="max", raw_completion=True
        )
        assert full_rft2.startswith(p_rft2)
        assert full_rft2.endswith("<|user|>")
        assert not full_rft2.endswith("<|user|><|user|>")

    # Case 4: Strict -100 prompt masking on a BPE-like tokenizer that merges \n\n into a single ID
    def _bpe_tokenize(text: str) -> list[int]:
        ids: list[int] = []
        i = 0
        while i < len(text):
            if text[i : i + 2] == "\n\n":
                ids.append(9999)  # merged double-newline token!
                i += 2
            else:
                ids.append(ord(text[i]))
                i += 1
        return ids

    p_ids = _bpe_tokenize(p_rft1)
    f_ids = _bpe_tokenize(full_rft1)
    labels = assistant_token_labels(p_ids, f_ids)
    assert labels[: len(p_ids)] == [-100] * len(p_ids)
    assert labels[len(p_ids) :] == f_ids[len(p_ids) :]

    # Case 5: Direct SFT when template DOES start with prompt_text and has leading \n & no EOS
    class _PrefixMatchProcessor:
        def apply_chat_template(
            self, messages, *, tokenize=False, add_generation_prompt=False, **_
        ):
            base = f"[gMASK]<sop><|user|>\n{messages[0]['content']}<|assistant|>\n"
            if add_generation_prompt:
                return base
            return base + "\n" + messages[1]["content"]

    p_m, full_m = glm5_patches.render_glm5_sft_pair(
        _PrefixMatchProcessor(), msgs, "x = 2", reasoning_effort="low", raw_completion=False
    )
    assert full_m == p_m + "x = 2<|user|>"

    # Rejects invalid reasoning_effort and empty target
    with pytest.raises(ValueError, match="reasoning_effort"):
        glm5_patches.render_glm5_sft_pair(proc, msgs, "x = 1", reasoning_effort="medium")
    with pytest.raises(ValueError, match="non-empty"):
        glm5_patches.render_glm5_sft_pair(proc, msgs, "   ", reasoning_effort="low")


# ---------------------------------------------------------------------------
# 3. Memory-efficient KDA patch installation & torch parity
# ---------------------------------------------------------------------------


def test_install_glm5_mem_efficient_kda_patching_behavior(monkeypatch):
    orig_fn = lambda *a, **k: ("orig", None)  # noqa: E731
    fake_mod = types.ModuleType("transformers.models.glm5_next.modeling_glm5_next")
    fake_mod.chunk_kimi_delta_attention = orig_fn  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "transformers.models.glm5_next.modeling_glm5_next", fake_mod)
    monkeypatch.setattr(glm5_patches.importlib, "import_module", lambda name: fake_mod)

    # When fla is absent -> installs patch and rebinds model instances
    monkeypatch.setattr(glm5_patches.importlib.util, "find_spec", lambda name: None)

    class _FakeLayer:
        def __init__(self):
            self.chunk_kimi_delta_attention = orig_fn

        def modules(self):
            return [self]

    fake_model = _FakeLayer()
    assert glm5_patches.install_glm5_mem_efficient_kda(model=fake_model) is True
    assert fake_mod.chunk_kimi_delta_attention is glm5_patches.chunk_kda_mem_efficient
    assert fake_mod._orig_chunk_kimi_delta_attention is orig_fn
    assert fake_model.chunk_kimi_delta_attention is glm5_patches.chunk_kda_mem_efficient

    # When fla IS present and force=False -> skips patch
    fake_mod.chunk_kimi_delta_attention = orig_fn  # type: ignore[attr-defined]
    monkeypatch.setattr(
        glm5_patches.importlib.util, "find_spec", lambda name: object() if name == "fla" else None
    )
    assert glm5_patches.install_glm5_mem_efficient_kda(force=False) is False
    assert fake_mod.chunk_kimi_delta_attention is orig_fn
    assert glm5_patches.install_glm5_mem_efficient_kda(force=True) is True
    assert fake_mod.chunk_kimi_delta_attention is glm5_patches.chunk_kda_mem_efficient


@pytest.mark.parametrize("seq_len", [64, 128, 77])
def test_chunk_kda_mem_efficient_matches_recurrent_reference(seq_len):
    import torch

    torch.manual_seed(0)
    b, h, k_dim, v_dim = 1, 2, 16, 16
    q = torch.randn(b, seq_len, h, k_dim, dtype=torch.float32, requires_grad=True)
    k = torch.randn(b, seq_len, h, k_dim, dtype=torch.float32, requires_grad=True)
    v = torch.randn(b, seq_len, h, v_dim, dtype=torch.float32, requires_grad=True)
    g = -torch.rand(b, seq_len, h, k_dim, dtype=torch.float32) * 0.5
    g.requires_grad_(True)
    beta = (
        torch.sigmoid(torch.randn(b, seq_len, h, dtype=torch.float32)).detach().requires_grad_(True)
    )

    # Exact sequential recurrent KDA reference with GLM-5.3 L2-normalized q/k
    # (in KDA, I - beta * k k^T is contractive when ||k||_2 == 1; raw randn has ||k||^2 ~ k_dim).
    q_r, k_r, v_r, g_r, beta_r = [
        t.detach().clone().requires_grad_(True) for t in (q, k, v, g, beta)
    ]
    q_s = glm5_patches._l2norm_last_dim(q_r) * (k_dim**-0.5)
    k_n = glm5_patches._l2norm_last_dim(k_r)
    state = torch.zeros(b, h, k_dim, v_dim, dtype=torch.float32)
    outs = []
    for t in range(seq_len):
        alpha_t = torch.exp(g_r[:, t]).unsqueeze(-1)  # [B, H, K, 1]
        state_dec = state * alpha_t
        k_t = k_n[:, t]  # [B, H, K]
        v_t = v_r[:, t]  # [B, H, V]
        b_t = beta_r[:, t].unsqueeze(-1)  # [B, H, 1]
        pred = (k_t.unsqueeze(-1) * state_dec).sum(dim=-2)  # [B, H, V]
        u_t = b_t * (v_t - pred)
        state = state_dec + k_t.unsqueeze(-1) * u_t.unsqueeze(-2)
        o_t = (q_s[:, t].unsqueeze(-1) * state).sum(dim=-2)
        outs.append(o_t)
    ref_out = torch.stack(outs, dim=1)
    ref_state = state

    chunk_out, chunk_state = glm5_patches.chunk_kda_mem_efficient(
        q,
        k,
        v,
        g,
        beta,
        chunk_size=64,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    assert torch.allclose(chunk_out, ref_out, rtol=1e-4, atol=1e-4)
    assert torch.allclose(chunk_state, ref_state, rtol=1e-4, atol=1e-4)

    (ref_out.sum() + ref_state.sum()).backward()
    (chunk_out.sum() + chunk_state.sum()).backward()
    for got, ref in (
        (q.grad, q_r.grad),
        (k.grad, k_r.grad),
        (v.grad, v_r.grad),
        (g.grad, g_r.grad),
        (beta.grad, beta_r.grad),
    ):
        assert torch.allclose(got, ref, rtol=1e-3, atol=1e-3)


# ---------------------------------------------------------------------------
# 4. Pure-Python FP32->BF16 & GLM-5.3 vLLM adapter export + verification
# ---------------------------------------------------------------------------


def test_f32_bytes_to_bf16_bytes_ieee754_round_to_nearest_even():
    # Exact bit patterns: +0.0, -0.0, 1.0, tie-to-even (even LSB stays), tie-to-odd (rounds up),
    # max finite -> +inf, +inf, -inf, and multiple NaN payloads -> canonical 0x7FC0
    in_u32 = [
        0x00000000,  # +0.0 -> 0x0000
        0x80000000,  # -0.0 -> 0x8000
        0x3F800000,  # 1.0 -> 0x3F80
        0x3F808000,  # exact tie with even top LSB -> 0x3F80
        0x3F818000,  # exact tie with odd top LSB -> 0x3F82
        0x7F7FFFFF,  # max finite FP32 -> 0x7F80 (+inf)
        0x7F800000,  # +inf -> 0x7F80
        0xFF800000,  # -inf -> 0xFF80
        0x7F800001,  # sNaN -> 0x7FC0 (qNaN)
        0xFF800001,  # negative sNaN -> 0x7FC0
        0xFFC00000,  # negative qNaN -> 0x7FC0
        0x7FFFFFFF,  # max positive NaN payload -> 0x7FC0
        0xFFFFFFFF,  # max negative NaN payload -> 0x7FC0
        0x7FCD33D2,  # arbitrary NaN payload -> 0x7FC0
    ]
    expected_bf16 = [
        0x0000,
        0x8000,
        0x3F80,
        0x3F80,
        0x3F82,
        0x7F80,
        0x7F80,
        0xFF80,
        0x7FC0,
        0x7FC0,
        0x7FC0,
        0x7FC0,
        0x7FC0,
        0x7FC0,
    ]
    raw_f32 = struct.pack(f"<{len(in_u32)}I", *in_u32)
    out_py = glm5_patches.f32_bytes_to_bf16_bytes(raw_f32, use_torch=False)
    out_torch = glm5_patches.f32_bytes_to_bf16_bytes(raw_f32, use_torch=True)
    assert out_py == out_torch
    got = list(struct.unpack(f"<{len(in_u32)}H", out_py))
    assert got == expected_bf16

    # Wide (>=32-element) mixed finite + NaN vector exercising AVX2/AVX-512 SIMD lanes
    wide_in_u32 = (in_u32 * 3) + [0x7FC00001, 0xFFC00001, 0x3F800000, 0xBF800000]
    wide_expected = (expected_bf16 * 3) + [0x7FC0, 0x7FC0, 0x3F80, 0xBF80]
    assert len(wide_in_u32) >= 32
    wide_raw_f32 = struct.pack(f"<{len(wide_in_u32)}I", *wide_in_u32)
    wide_out_py = glm5_patches.f32_bytes_to_bf16_bytes(wide_raw_f32, use_torch=False)
    wide_out_torch = glm5_patches.f32_bytes_to_bf16_bytes(wide_raw_f32, use_torch=True)
    assert wide_out_py == wide_out_torch
    assert list(struct.unpack(f"<{len(wide_in_u32)}H", wide_out_torch)) == wide_expected


def test_cast_safetensors_slice_to_bf16_f64_overflow_ties_subnormals_and_nans():
    f64_u64_cases = [
        0x0000000000000000,  # +0.0 -> 0x0000
        0x8000000000000000,  # -0.0 -> 0x8000
        struct.unpack("<Q", struct.pack("<d", 1e40))[0],  # > FP32 max -> +inf (0x7F80)
        struct.unpack("<Q", struct.pack("<d", -1e40))[0],  # < -FP32 max -> -inf (0xFF80)
        struct.unpack("<Q", struct.pack("<d", float("inf")))[0],  # +inf -> 0x7F80
        struct.unpack("<Q", struct.pack("<d", float("-inf")))[0],  # -inf -> 0xFF80
        (1023 << 52) | (1 << 44),  # exact tie 1.0 + 2^-8 (even LSB) -> 0x3F80
        (1023 << 52) | (1 << 45) | (1 << 44),  # exact tie 1.0 + 2^-7 + 2^-8 (odd LSB) -> 0x3F82
        (1023 << 52) | (1 << 45) | ((1 << 44) - 1),  # double-rounding odd boundary -> 0x3F82
        (1023 << 52) | (1 << 44) | 1,  # double-rounding even boundary -> 0x3F80
        (889 << 52),  # 2^-134 exact half of smallest BF16 subnormal -> 0x0000
        (889 << 52) | (1 << 40),  # 2^-134 * (1 + 2^-12) -> 0x0001
        (889 << 52) | (1 << 12),  # 2^-134 * (1 + 2^-40) double-round tie -> 0x0000
        (890 << 52),  # 2^-133 smallest BF16 subnormal -> 0x0001
        (896 << 52) | 0x000FE00000000000,  # subnormal -> min normal carry -> 0x0080
        (1150 << 52) | 0x000FE00000000000,  # max BF16 finite exact -> 0x7F7F
        (1150 << 52) | 0x000FF00000000000,  # max BF16 finite rounding up to +inf -> 0x7F80
        0x7FF0000000000001,  # +sNaN -> 0x7FC0
        0xFFF8000000000000,  # -qNaN -> 0x7FC0
        0xFFFFFFFFFFFFFFFF,  # -NaN all-ones -> 0x7FC0
        0x0000000000000001,  # double subnormal -> +0.0 (0x0000)
        0x8000000000000001,  # negative double subnormal -> -0.0 (0x8000)
    ]
    raw_f64 = struct.pack(f"<{len(f64_u64_cases)}Q", *f64_u64_cases)
    out_py = glm5_patches._cast_safetensors_slice_to_bf16(
        "F64", raw_f64, [len(f64_u64_cases)], use_torch=False
    )
    out_torch = glm5_patches._cast_safetensors_slice_to_bf16(
        "F64", raw_f64, [len(f64_u64_cases)], use_torch=True
    )
    assert out_py == out_torch
    got = list(struct.unpack(f"<{len(f64_u64_cases)}H", out_py))
    assert got[:6] == [0x0000, 0x8000, 0x7F80, 0xFF80, 0x7F80, 0xFF80]
    assert got[6:10] == [0x3F80, 0x3F82, 0x3F82, 0x3F80]
    assert got[10:17] == [0x0000, 0x0001, 0x0000, 0x0001, 0x0080, 0x7F7F, 0x7F80]
    assert got[17:] == [0x7FC0, 0x7FC0, 0x7FC0, 0x0000, 0x8000]

    # Wide (>=32-element) F64 mixed finite + NaN vector exercising AVX2/AVX-512 SIMD lanes
    wide_f64 = f64_u64_cases * 2
    assert len(wide_f64) >= 32
    wide_raw_f64 = struct.pack(f"<{len(wide_f64)}Q", *wide_f64)
    wide_f64_py = glm5_patches._cast_safetensors_slice_to_bf16(
        "F64", wide_raw_f64, [len(wide_f64)], use_torch=False
    )
    wide_f64_torch = glm5_patches._cast_safetensors_slice_to_bf16(
        "F64", wide_raw_f64, [len(wide_f64)], use_torch=True
    )
    assert wide_f64_py == wide_f64_torch
    assert list(struct.unpack(f"<{len(wide_f64)}H", wide_f64_torch)) == got * 2


def test_export_and_verify_glm5_vllm_adapter_roundtrip_and_tamper_detection(tmp_path):
    hf_dir = _make_synthetic_glm5_hf_adapter(tmp_path / "hf_adapter")
    vllm_dir = tmp_path / "vllm_adapter"

    exported = glm5_patches.export_glm5_vllm_adapter(hf_dir, vllm_dir, overwrite=False)
    assert exported["format"] == "vllm-glm5-next-lora-v1"
    assert exported["dtype"] == "BF16"
    assert exported["tensor_count"] == 28  # (9 KDA + 5 MLA) * 2 (A/B)
    assert exported["remapped_forget_gate_tensors"] == 4  # f_a_proj (A,B) + f_b_proj (A,B)
    assert exported["target_modules"] == list(glm5_patches.GLM5_VLLM_LORA_TARGET_MODULES)

    # Check raw exported safetensors directly
    out_tensors, _meta, _payload = _parse_safetensors_bytes(
        (vllm_dir / "adapter_model.safetensors").read_bytes()
    )
    assert len(out_tensors) == 28
    assert all(entry["dtype"] == "BF16" for entry in out_tensors.values())
    assert not any("forget_gate" in k for k in out_tensors)
    assert not any("vision" in k.lower() or "visual" in k.lower() for k in out_tensors)
    assert (
        "base_model.model.model.language_model.layers.0.self_attn.f_a_proj.lora_A.weight"
        in out_tensors
    )
    assert (
        "base_model.model.model.language_model.layers.0.self_attn.f_b_proj.lora_B.weight"
        in out_tensors
    )

    out_cfg = json.loads((vllm_dir / "adapter_config.json").read_text())
    assert out_cfg["inference_mode"] is True
    assert out_cfg["target_modules"] == list(glm5_patches.GLM5_VLLM_LORA_TARGET_MODULES)

    # Full verification against manifest AND HF source
    verified = glm5_patches.verify_glm5_vllm_adapter(vllm_dir, expected_hf_dir=hf_dir)
    assert verified["verified"] is True
    assert verified["tensor_count"] == 28
    assert verified["remapped_forget_gate_tensors"] == 4

    # Generic model_families.verify_vllm_adapter_export dispatch on "vllm-glm5-next-lora-v1"
    dispatched_auto = model_families.verify_vllm_adapter_export(vllm_dir, expected_hf_dir=hf_dir)
    assert dispatched_auto["verified"] is True
    assert dispatched_auto["format"] == "vllm-glm5-next-lora-v1"
    dispatched_family = model_families.verify_vllm_adapter_export(
        vllm_dir, family="glm5_next", expected_hf_dir=hf_dir
    )
    assert dispatched_family["verified"] is True
    assert dispatched_family["model_family"] == "glm5_next"
    with pytest.raises(ValueError, match="disagrees with expected family"):
        model_families.verify_vllm_adapter_export(vllm_dir, family="inkling2")

    # Refuses overwrite=False on existing destination; succeeds on overwrite=True
    with pytest.raises(FileExistsError):
        glm5_patches.export_glm5_vllm_adapter(hf_dir, vllm_dir, overwrite=False)
    glm5_patches.export_glm5_vllm_adapter(hf_dir, vllm_dir, overwrite=True)
    assert glm5_patches.verify_glm5_vllm_adapter(vllm_dir, expected_hf_dir=hf_dir)["verified"]

    # Rejects vision keys in HF source
    bad_vis = _make_synthetic_glm5_hf_adapter(tmp_path / "hf_vision", include_vision_key=True)
    with pytest.raises(ValueError, match="[Vv]ision"):
        glm5_patches.export_glm5_vllm_adapter(bad_vis, tmp_path / "vllm_vision")

    # Rejects unmapped non-attention / lingering forget_gate keys in HF source
    bad_fg = _make_synthetic_glm5_hf_adapter(
        tmp_path / "hf_bad_fg",
        extra_keys={
            "base_model.model.model.language_model.layers.0.other.forget_gate.f_a_proj.lora_A.weight": (
                [2, 2],
                [1.0, 2.0, 3.0, 4.0],
            )
        },
    )
    with pytest.raises(ValueError, match="forget_gate"):
        glm5_patches.export_glm5_vllm_adapter(bad_fg, tmp_path / "vllm_bad_fg")

    # Detects SHA-256 tamper on adapter_model.safetensors
    tampered_weights = bytearray((vllm_dir / "adapter_model.safetensors").read_bytes())
    tampered_weights[-1] ^= 0xFF
    (vllm_dir / "adapter_model.safetensors").write_bytes(bytes(tampered_weights))
    with pytest.raises(ValueError, match="SHA-256"):
        glm5_patches.verify_glm5_vllm_adapter(vllm_dir, expected_hf_dir=hf_dir)

    # Detects inference_mode=False even if manifest were rewritten around it
    glm5_patches.export_glm5_vllm_adapter(hf_dir, vllm_dir, overwrite=True)
    cfg_tampered = dict(out_cfg, inference_mode=False)
    cfg_bytes = (json.dumps(cfg_tampered, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (vllm_dir / "adapter_config.json").write_bytes(cfg_bytes)
    manifest = json.loads((vllm_dir / "remap_manifest.json").read_text())
    manifest["output_files"]["adapter_config.json"] = {
        "bytes": len(cfg_bytes),
        "sha256": glm5_patches._sha256_bytes(cfg_bytes),
    }
    (vllm_dir / "remap_manifest.json").write_text(json.dumps(manifest, indent=2))
    with pytest.raises(ValueError, match="inference_mode=True"):
        glm5_patches.verify_glm5_vllm_adapter(vllm_dir)


# ---------------------------------------------------------------------------
# 5. select_glm5_lora_targets, RefAdapterSwapper, and FSDP GRPO checkpointing
# ---------------------------------------------------------------------------


def test_select_glm5_lora_targets_exact_361_language_zero_vision():
    model = _FakeGlm5Model()
    targets = fsdp_loader.select_glm5_lora_targets(
        model, linear_predicate=lambda m: isinstance(m, _FakeLinear)
    )
    # 34 KDA layers * 9 projs + 11 MLA layers * 5 projs = 306 + 55 = 361
    assert len(targets) == 361
    assert not any("vision" in t.lower() or "visual" in t.lower() for t in targets)
    assert not any(".mlp." in t for t in targets)
    assert sum(t.endswith(".self_attn.forget_gate.f_a_proj") for t in targets) == 34
    assert sum(t.endswith(".self_attn.forget_gate.f_b_proj") for t in targets) == 34
    assert sum(t.endswith(".self_attn.kv_b_proj") for t in targets) == 11

    # Fails closed when zero modules match
    class _EmptyModel:
        def named_modules(self):
            return iter([("model.visual.blocks.0.self_attn.q_proj", _FakeLinear())])

    with pytest.raises(ValueError, match="matched zero"):
        fsdp_loader.select_glm5_lora_targets(
            _EmptyModel(), linear_predicate=lambda m: isinstance(m, _FakeLinear)
        )


def test_ref_adapter_swapper_inplace_swap_restore_and_exception_safety():
    p_a = _MockDTensorParam([1.0, 2.0, 3.0, 4.0], (2, 2))
    p_b = _MockDTensorParam([5.0, 6.0], (2, 1))
    p_frozen = _MockDTensorParam([9.0], (1,), requires_grad=False)

    class _MockFSDPModel:
        def named_parameters(self):
            return iter(
                [
                    ("base_model.model.layers.0.self_attn.q_proj.lora_A.default.weight", p_a),
                    ("base_model.model.layers.0.self_attn.q_proj.lora_B.default.weight", p_b),
                    ("base_model.model.layers.0.self_attn.q_proj.base_layer.weight", p_frozen),
                ]
            )

    ref_sd = {
        "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": _MockLocalBuf(
            [-1.0, -2.0, -3.0, -4.0], (2, 2)
        ),
        "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": _MockLocalBuf(
            [-5.0, -6.0], (2, 1)
        ),
    }

    swapper = fsdp_loader.RefAdapterSwapper(
        _MockFSDPModel(), ref_state_dict=ref_sd, pin_memory=False
    )
    assert swapper.param_count == 2
    assert swapper.bytes_per_rank == (4 + 2) * 4
    assert not swapper.active

    # Normal swap/restore
    with swapper.use_ref():
        assert swapper.active
        assert p_a.to_local().values == [-1.0, -2.0, -3.0, -4.0]
        assert p_b.to_local().values == [-5.0, -6.0]
        assert p_frozen.to_local().values == [9.0]
        # Non-reentrant guard
        with pytest.raises(RuntimeError, match="already swapped"):
            swapper.swap_to_ref()

    assert not swapper.active
    assert p_a.to_local().values == [1.0, 2.0, 3.0, 4.0]
    assert p_b.to_local().values == [5.0, 6.0]

    # Exception inside use_ref() STILL restores live policy weights!
    with pytest.raises(RuntimeError, match="boom"):
        with swapper.use_ref():
            assert p_a.to_local().values == [-1.0, -2.0, -3.0, -4.0]
            raise RuntimeError("boom")
    assert not swapper.active
    assert p_a.to_local().values == [1.0, 2.0, 3.0, 4.0]
    assert p_b.to_local().values == [5.0, 6.0]

    # Fails closed on shape mismatch
    bad_ref = {
        **ref_sd,
        "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": _MockLocalBuf([0.0], (1, 1)),
    }
    with pytest.raises(ValueError, match="shape mismatch"):
        fsdp_loader.RefAdapterSwapper(_MockFSDPModel(), ref_state_dict=bad_ref, pin_memory=False)


def test_fsdp_grpo_checkpoint_roundtrip_and_inspection(tmp_path):
    hf_src = _make_synthetic_glm5_hf_adapter(tmp_path / "init_hf")
    ckpt_dir = tmp_path / "checkpoints" / "step-000005"

    class _MockOpt:
        def __init__(self):
            self.param_groups = [{"params": [types.SimpleNamespace(grad=None)]}]
            self.state = {"state": {0: {"step": 5}}, "param_groups": [{"lr": 8e-6, "params": [0]}]}

        def state_dict(self):
            return dict(self.state)

        def load_state_dict(self, sd):
            self.state = dict(sd)

        def zero_grad(self, set_to_none=True):
            return None

    class _MockSched:
        def __init__(self):
            self.state = {"last_epoch": 5, "lr_lambdas": [None]}

        def state_dict(self):
            return dict(self.state)

        def load_state_dict(self, sd):
            self.state = dict(sd)

    opt = _MockOpt()
    sched = _MockSched()
    identity = {"workflow": "node_online_grpo", "model_family": "glm5_next", "seed": 42}
    state = {
        "global_step": 5,
        "policy_version": 5,
        "optimizer_steps": 5,
        "curriculum_cursor": 15,
        "curriculum_order": list(range(30)),
        "epoch": 0,
        "ref_mode": "ref_adapter",
    }

    def _save_adapter(_model, dst: Path) -> None:
        dst.mkdir(parents=True, exist_ok=True)
        for name in ("adapter_model.safetensors", "adapter_config.json"):
            (dst / name).write_bytes((hf_src / name).read_bytes())

    def _save_tensor(obj: Any, dst: Path) -> None:
        dst.write_bytes(json.dumps(obj).encode("utf-8"))

    saved_path, meta = fsdp_loader.save_fsdp_grpo_checkpoint(
        ckpt_dir,
        model=object(),
        optimizer=opt,
        scheduler=sched,
        state=state,
        identity=identity,
        rank=0,
        ref_adapter_dir=hf_src,
        adapter_saver=_save_adapter,
        tensor_saver=_save_tensor,
        rng_capture=lambda: (
            {"python": [3, [1, 2], None], "numpy": None},
            {"cpu": [1], "cuda": []},
        ),
    )
    assert saved_path == ckpt_dir.resolve()
    assert meta["has_ref_adapter"] is True
    assert meta["global_step"] == 5

    # Inspect SHA-256 manifest, state, and vLLM remap_manifest.json directly
    inspected = fsdp_loader.inspect_fsdp_grpo_checkpoint(ckpt_dir, expected_identity=identity)
    assert inspected["state"]["global_step"] == 5
    assert inspected["identity"] == identity
    assert (ckpt_dir / "manifest.json").is_file()
    assert (ckpt_dir / "adapter_vllm" / "remap_manifest.json").is_file()
    assert "adapter_vllm/remap_manifest.json" in inspected["manifest"]["files"]

    # Load back and verify state + identity mismatch rejection
    loaded_adapter_dirs: list[Path] = []
    restored_rng: list[Any] = []
    loaded = fsdp_loader.load_fsdp_grpo_checkpoint(
        ckpt_dir,
        model=object(),
        optimizer=opt,
        scheduler=sched,
        expected_identity=identity,
        adapter_loader=lambda _m, p: loaded_adapter_dirs.append(p),
        tensor_loader=lambda b: json.loads(b.decode("utf-8")),
        rng_restore=lambda meta_r, tens_r: restored_rng.append((meta_r, tens_r)),
    )
    assert loaded["state"]["policy_version"] == 5
    assert loaded["ref_adapter_dir"] == str(ckpt_dir / "ref_adapter")
    assert loaded_adapter_dirs == [ckpt_dir / "adapter"]
    assert len(restored_rng) == 1

    with pytest.raises(CheckpointError, match="identity"):
        fsdp_loader.load_fsdp_grpo_checkpoint(
            ckpt_dir,
            model=object(),
            optimizer=opt,
            scheduler=sched,
            expected_identity={**identity, "seed": 99},
            adapter_loader=lambda _m, _p: None,
            tensor_loader=lambda b: json.loads(b.decode("utf-8")),
            rng_restore=lambda _a, _b: None,
        )

    # Pending gradient fails closed at checkpoint save
    opt.param_groups[0]["params"][0].grad = 1.0
    with pytest.raises(CheckpointError, match="Clear gradients"):
        fsdp_loader.save_fsdp_grpo_checkpoint(
            tmp_path / "checkpoints" / "step-000006",
            model=object(),
            optimizer=opt,
            scheduler=sched,
            state=state,
            identity=identity,
            rank=0,
            ref_adapter_dir=hf_src,
            adapter_saver=_save_adapter,
            tensor_saver=_save_tensor,
            rng_capture=lambda: ({"python": [], "numpy": None}, {"cpu": [], "cuda": []}),
        )


def test_node_loader_spec_registry_lookup_and_extensibility():
    spec = fsdp_loader.get_node_loader_spec("glm5_next")
    assert spec is fsdp_loader.GLM5_NEXT_NODE_LOADER
    assert spec.default_attn_implementation == "sdpa"
    assert fsdp_loader.get_node_loader_spec("qwen3_5") is fsdp_loader.QWEN35_NODE_LOADER
    assert fsdp_loader.get_node_loader_spec("qwen3_5_text") is fsdp_loader.QWEN35_NODE_LOADER
    with pytest.raises(ValueError, match="does not have a registered node FSDP2 loader"):
        fsdp_loader.get_node_loader_spec("unknown_unregistered_family")

    # Verify unfused per-expert 2D -> fused 3D MoE planning & FP8 scale discovery
    weight_map = {
        "model.language_model.layers.3.mlp.experts.0.gate_proj.weight": "s1.safetensors",
        "model.language_model.layers.3.mlp.experts.0.gate_proj.weight_scale_inv": "s1.safetensors",
        "model.language_model.layers.3.mlp.experts.0.up_proj.weight": "s1.safetensors",
        "model.language_model.layers.3.mlp.experts.1.gate_proj.weight": "s2.safetensors",
        "model.language_model.layers.3.mlp.experts.1.up_proj.weight": "s2.safetensors",
        "model.language_model.layers.3.mlp.experts.0.down_proj.weight": "s1.safetensors",
        "model.language_model.layers.3.mlp.experts.1.down_proj.weight": "s2.safetensors",
    }
    fake_gu = types.SimpleNamespace(shape=(2, 8, 4))
    plan_gu = fsdp_loader._plan_fused_expert_load(
        "model.language_model.layers.3.mlp.experts.gate_up_proj", fake_gu, weight_map
    )
    assert plan_gu == [
        ("model.language_model.layers.3.mlp.experts.0.gate_proj.weight", 0, "gate"),
        ("model.language_model.layers.3.mlp.experts.0.up_proj.weight", 0, "up"),
        ("model.language_model.layers.3.mlp.experts.1.gate_proj.weight", 1, "gate"),
        ("model.language_model.layers.3.mlp.experts.1.up_proj.weight", 1, "up"),
    ]
    fake_dn = types.SimpleNamespace(shape=(2, 4, 4))
    plan_dn = fsdp_loader._plan_fused_expert_load(
        "model.language_model.layers.3.mlp.experts.down_proj", fake_dn, weight_map
    )
    assert plan_dn == [
        ("model.language_model.layers.3.mlp.experts.0.down_proj.weight", 0, "down"),
        ("model.language_model.layers.3.mlp.experts.1.down_proj.weight", 1, "down"),
    ]
    assert (
        fsdp_loader._find_scale_key(
            "model.language_model.layers.3.mlp.experts.0.gate_proj.weight", weight_map
        )
        == "model.language_model.layers.3.mlp.experts.0.gate_proj.weight_scale_inv"
    )
    assert (
        fsdp_loader._find_scale_key(
            "model.language_model.layers.3.mlp.experts.1.down_proj.weight", weight_map
        )
        is None
    )


# ---------------------------------------------------------------------------
# 6. vllm_rust_client: loopback guard, serve command, HTTP mock & uint16 R3
# ---------------------------------------------------------------------------


def test_vllm_rust_client_loopback_guard_and_serve_command(tmp_path):
    assert is_loopback_host("127.0.0.2") is True
    assert is_loopback_host("[::1]") is True
    assert is_loopback_host("10.0.0.5") is False

    # Loopback accepted; non-loopback rejected unless explicitly allowed
    for url in (
        "http://127.0.0.1:8000",
        "http://127.0.0.2:8000",
        "http://localhost:8017",
        "http://[::1]:8000",
    ):
        cfg = vllm_rust_client.VLLMRustClientConfig(base_url=url)
        assert cfg.normalized_base_url == url
    with pytest.raises(ValueError, match="non-loopback"):
        vllm_rust_client.VLLMRustClientConfig(base_url="http://10.0.0.5:8000")
    remote = vllm_rust_client.VLLMRustClientConfig(
        base_url="http://10.0.0.5:8000", allow_non_loopback=True
    )
    assert remote.normalized_base_url == "http://10.0.0.5:8000"

    weights_dir = tmp_path / "models" / "glm5"
    lora_prefix = tmp_path / "adapters"
    cmd, env = vllm_rust_client.build_vllm_serve_command(
        weights_path=weights_dir,
        allowed_lora_path_prefixes=lora_prefix,
    )
    assert env["VLLM_USE_RUST_FRONTEND"] == "1"
    assert env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] == "1"
    assert env["VLLM_RUNTIME_LORA_ALLOWED_PATH_PREFIXES"] == str(lora_prefix)
    assert "TMPDIR" not in env

    explicit_tmp = tmp_path / "vllm_tmp"
    _cmd_tmp, env_tmp = vllm_rust_client.build_vllm_serve_command(
        weights_path=weights_dir,
        allowed_lora_path_prefixes=lora_prefix,
        tmpdir=explicit_tmp,
    )
    assert env_tmp["TMPDIR"] == str(explicit_tmp)

    assert "--reasoning-parser" not in cmd
    assert "--tokenizer-mode" in cmd and cmd[cmd.index("--tokenizer-mode") + 1] == "glm5_next"
    assert "--kv-cache-dtype" in cmd and cmd[cmd.index("--kv-cache-dtype") + 1] == "fp8"
    assert (
        "--gpu-memory-utilization" in cmd
        and cmd[cmd.index("--gpu-memory-utilization") + 1] == "0.97"
    )
    assert (
        "--logprobs-mode" in cmd and cmd[cmd.index("--logprobs-mode") + 1] == "processed_logprobs"
    )
    assert "--enable-return-routed-experts" in cmd
    assert "--enable-lora" in cmd
    comp_cfg = json.loads(cmd[cmd.index("--compilation-config") + 1])
    assert comp_cfg == {
        "mode": 0,
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "cudagraph_capture_sizes": [1, 2, 4, 8],
    }
    tm_idx = cmd.index("--lora-target-modules")
    assert tuple(cmd[tm_idx + 1 : tm_idx + 1 + 13]) == glm5_patches.GLM5_VLLM_LORA_TARGET_MODULES


def test_vllm_rust_client_http_rollouts_uint16_routed_experts_and_hot_reload_probe(tmp_path):
    img_path = tmp_path / "input.png"
    img_bytes = b"\x89PNG\r\n\x1a\nfake-png-bytes"
    img_path.write_bytes(img_bytes)

    prompt_ids = [101, 102, 103, 104]
    comp_ok_ids = [201, 202, 154827]  # ends cleanly on <|user|> (154827)
    comp_trunc_ids = [301, 302, 303]  # truncated inside <think>

    # Build real uint16 .npy routed_experts with expert ID 287 (>255!) for GLM5_FLASH_LAYOUT (45, 8)
    t_fwd_ok = len(prompt_ids) + len(comp_ok_ids) - 1
    arr_ok = [
        [[(t + v + k + 280) % 288 for k in range(8)] for v in range(45)] for t in range(t_fwd_ok)
    ]
    b64_ok = base64.b64encode(encode_npy_bytes_u16(arr_ok)).decode("ascii")

    t_fwd_tr = len(prompt_ids) + len(comp_trunc_ids) - 1
    arr_tr = [
        [[287 if k == 0 else k for k in range(8)] for _ in range(45)] for _ in range(t_fwd_tr)
    ]
    b64_tr = base64.b64encode(encode_npy_bytes_u16(arr_tr)).decode("ascii")

    seen_requests: list[tuple[str, str, Any]] = []

    def _mock_transport(method: str, url: str, _headers: dict, body: bytes | None, _timeout: float):
        parsed_body = json.loads(body.decode("utf-8")) if body else None
        seen_requests.append((method, url, parsed_body))
        if url.endswith("/health"):
            return 200, b""
        if url.endswith("/v1/models"):
            return 200, json.dumps({"data": [{"id": "GLM-5.3-Flash"}]}).encode("utf-8")
        if url.endswith("/v1/load_lora_adapter"):
            return 200, json.dumps(
                {"status": "loaded", "lora_name": parsed_body["lora_name"]}
            ).encode()
        if url.endswith("/v1/unload_lora_adapter"):
            return 200, json.dumps({"status": "unloaded"}).encode()
        if url.endswith("/v1/chat/completions"):
            assert parsed_body["chat_template_kwargs"]["reasoning_effort"] == "low"
            assert parsed_body["return_token_ids"] is True
            assert parsed_body["logprobs"] is True
            # Probe call vs truncated-after-think call vs n=2 rollout batch
            if parsed_body["n"] == 1:
                user_content = parsed_body["messages"][0]["content"]
                text_item = (
                    user_content[-1]["text"]
                    if isinstance(user_content, list)
                    else str(user_content)
                )
                if text_item == "trunc-after-think":
                    resp = {
                        "prompt_token_ids": prompt_ids,
                        "choices": [
                            {
                                "token_ids": comp_trunc_ids,
                                "finish_reason": "length",
                                "message": {
                                    "content": "done thinking\n</think>\npartial answer cut off"
                                },
                                "logprobs": {
                                    "content": [
                                        {"logprob": -0.2},
                                        {"logprob": -0.3},
                                        {"logprob": -0.4},
                                    ]
                                },
                            }
                        ],
                    }
                    return 200, json.dumps(resp).encode("utf-8")

                model_name = parsed_body["model"]
                lp = -0.25 if model_name == "policy-v000000" else -0.75
                tok = 500 if model_name == "policy-v000000" else 501
                resp = {
                    "prompt_token_ids": prompt_ids,
                    "choices": [
                        {
                            "token_ids": [tok, 154827],
                            "finish_reason": "stop",
                            "message": {"content": "</think>\nx = 1<|user|>"},
                            "logprobs": {"content": [{"logprob": lp}, {"logprob": -0.05}]},
                        }
                    ],
                }
                return 200, json.dumps(resp).encode("utf-8")

            # Verify base64 image data-URL was encoded cleanly
            user_content = parsed_body["messages"][0]["content"]
            assert user_content[0]["type"] == "image_url"
            assert user_content[0]["image_url"]["url"].startswith("data:image/png;base64,")
            resp = {
                "prompt_token_ids": prompt_ids,
                "choices": [
                    {
                        "token_ids": comp_ok_ids,
                        "finish_reason": "stop",
                        "stop_reason": 154827,
                        "message": {
                            "content": "thinking...\n</think>\n```python\nans = 42\n```<|user|>"
                        },
                        "logprobs": {
                            "content": [{"logprob": -0.1}, {"logprob": -0.2}, {"logprob": -0.05}]
                        },
                        "routed_experts": b64_ok,
                    },
                    {
                        "token_ids": comp_trunc_ids,
                        "finish_reason": "length",
                        "message": {"content": "still thinking about code x = 1 without closing"},
                        "logprobs": {
                            "content": [{"logprob": -0.3}, {"logprob": -0.4}, {"logprob": -0.5}]
                        },
                        "routed_experts": b64_tr,
                    },
                ],
            }
            return 200, json.dumps(resp).encode("utf-8")
        return 404, b"not found"

    client = vllm_rust_client.VLLMRustClient(
        vllm_rust_client.VLLMRustClientConfig(
            base_url="http://127.0.0.1:8000",
            base_model="GLM-5.3-Flash",
            layout=GLM5_FLASH_LAYOUT,
            max_concurrency=2,
        ),
        transport=_mock_transport,
    )

    health = client.health()
    assert health == {"healthy": True, "models": ["GLM-5.3-Flash"]}
    assert client.load_lora_adapter("policy-v000001", tmp_path / "lora")["status"] == "loaded"
    assert client.unload_lora_adapter("policy-v000000")["status"] == "unloaded"

    ipc_dir = tmp_path / "ipc"
    tasks = [
        {
            "task_id": f"task-{i}",
            "prompt_text": f"Solve task {i}",
            "image_path": str(img_path),
            "expected_prompt_token_ids": prompt_ids,
            "prefilled_open": True,
        }
        for i in range(3)
    ]
    batch_res = client.generate_batch(
        tasks,
        adapter_name="policy-v000001",
        group_size=2,
        step=1,
        max_tokens=32,
        reasoning_effort="low",
        return_routed_experts=True,
        routed_ipc_dir=ipc_dir,
        max_concurrency=2,
    )
    assert [t["task_id"] for t in batch_res["tasks"]] == ["task-0", "task-1", "task-2"]
    c0, c1 = batch_res["tasks"][0]["candidates"]
    assert c0["ended_cleanly"] is True and c0["truncated"] is False
    assert c0["final_text"] == "```python\nans = 42\n```"
    assert c0["completion"] == c0["final_text"]
    assert c0["code"] == "ans = 42"
    assert c0["routed_experts_shape"] == [t_fwd_ok, 45, 8]
    assert c0["routed_experts_dtype"] == "<u2"
    assert Path(c0["routed_experts_path"]).is_file()
    # Truncated-in-thinking candidate MUST clear completion, final_text, and code!
    assert c1["truncated"] is True and c1["truncated_in_thinking"] is True
    assert c1["final_text"] == ""
    assert c1["completion"] == ""
    assert c1["code"] == ""

    # Truncated after </think> (finish_reason="length") ALSO clears completion & final_text!
    trunc_after = client.generate_task(
        {
            "task_id": "task-trunc-post",
            "prompt_text": "trunc-after-think",
            "expected_prompt_token_ids": prompt_ids,
            "prefilled_open": True,
        },
        group_size=1,
        max_tokens=32,
        return_routed_experts=False,
    )["candidates"][0]
    assert trunc_after["truncated"] is True
    assert trunc_after["truncated_in_thinking"] is False
    assert trunc_after["ended_cleanly"] is False
    assert trunc_after["final_text"] == ""
    assert trunc_after["completion"] == ""
    assert trunc_after["code"] == ""

    # Prompt token alignment drift fails closed!
    with pytest.raises(VLLMRolloutError, match="Prompt token alignment failed"):
        client.generate_task(
            {**tasks[0], "expected_prompt_token_ids": [101, 102, 999, 104]},
            group_size=2,
            max_tokens=32,
        )

    # Rejects uint8 .npy for 288-expert GLM-5.3 layout!
    u8_b64 = base64.b64encode(
        encode_npy_bytes_u8([[[0] * 8 for _ in range(45)] for _ in range(t_fwd_ok)])
    ).decode("ascii")
    with pytest.raises(VLLMRolloutError, match="uint8"):
        vllm_rust_client.decode_and_validate_routed_experts(
            u8_b64,
            prompt_tokens=len(prompt_ids),
            completion_tokens=len(comp_ok_ids),
            layout=GLM5_FLASH_LAYOUT,
        )

    # Hot-reload probe detects divergence cleanly
    probe = client.probe_lora_hot_reload(
        "Solve task 0",
        adapter_a="policy-v000000",
        adapter_b="policy-v000001",
        image_path=img_path,
        reasoning_effort="low",
        max_tokens=16,
    )
    assert probe["logprobs_changed"] is True
    assert probe["tokens_differ"] is True
    assert probe["first_divergent_token_idx"] == 0
    assert math.isclose(probe["max_abs"], 0.5, rel_tol=1e-9)
    assert math.isclose(probe["mean_abs"], 0.5, rel_tol=1e-9)


# ---------------------------------------------------------------------------
# 7. fsdp_sft & fsdp_grpo CLI, DP=8 / DP=6 math, and collective barrier
# ---------------------------------------------------------------------------


def test_fsdp_sft_cli_and_dp8_global_token_mean_weighting_math(tmp_path):
    parsed = fsdp_sft.arguments(
        [
            "--model",
            "org/model-name",
            "--output-dir",
            str(tmp_path / "out"),
            "--data-dir",
            str(tmp_path / "data"),
            "--steps",
            "10",
            "--batch-size",
            "8",
            "--reasoning-effort",
            "low",
            "--raw-completion",
        ]
    )
    assert parsed.batch_size == 8
    assert parsed.lora_rank == 16
    assert parsed.lora_alpha == 32
    assert parsed.reasoning_effort == "low"
    assert parsed.raw_completion is True
    assert parsed.export_vllm_adapter is True
    assert parsed.wandb_project is None
    assert parsed.wandb_entity is None

    # Rejects invalid GLM-5.3 reasoning_effort at CLI parse time
    with pytest.raises(SystemExit):
        fsdp_sft.arguments(
            [
                "--model",
                "org/model-name",
                "--output-dir",
                str(tmp_path / "out"),
                "--reasoning-effort",
                "medium",
            ]
        )

    # Exact DP=8 global token-mean CE identity across heterogeneous sequence lengths
    world_size = 8
    seq_lens = [120, 450, 95, 1024, 310, 88, 640, 215]
    per_rank_losses = [1.4, 0.9, 2.1, 0.65, 1.15, 1.8, 0.72, 1.33]
    global_tokens = sum(seq_lens)
    weights = [
        fsdp_sft.compute_dp_token_loss_weight(n, global_tokens, world_size) for n in seq_lens
    ]
    # FSDP2 averages gradients by 1 / world_size
    fsdp2_effective_loss = sum(w * loss for w, loss in zip(weights, per_rank_losses)) / world_size
    exact_global_token_mean = (
        sum(n * loss for n, loss in zip(seq_lens, per_rank_losses)) / global_tokens
    )
    assert math.isclose(fsdp2_effective_loss, exact_global_token_mean, rel_tol=1e-12, abs_tol=1e-12)
    assert fsdp_sft.compute_dp_token_loss_weight(0, global_tokens, world_size) == 0.0

    # Uneven wave planning (10 items across DP=8 -> wave 0 full, wave 1 = 2 real + 6 dummy)
    waves = fsdp_sft.plan_dp_waves(list(range(10)), world_size=8)
    assert len(waves) == 2
    assert all(len(w) == 8 for w in waves)
    assert all(is_real for _, is_real in waves[0])
    assert [is_real for _, is_real in waves[1]] == [
        True,
        True,
        False,
        False,
        False,
        False,
        False,
        False,
    ]

    # Modality-homogeneous waves keep vision and text items strictly separated
    mixed = [
        {"id": "t0", "has_image": False},
        {"id": "v0", "has_image": True},
        {"id": "t1", "has_image": False},
    ]
    mod_waves = fsdp_sft.plan_modality_waves(mixed, world_size=2)
    assert len(mod_waves) == 2
    assert all(len({bool(slot[0]["has_image"]) for slot in w}) == 1 for w in mod_waves)

    parsed_v02 = fsdp_sft.arguments(
        [
            "--model",
            "org/model-name",
            "--output-dir",
            str(tmp_path / "out_v02"),
            "--lazy-encode",
            "--pack-sequences",
            "--loss-mode",
            "full_document",
            "--save-every",
            "50",
        ]
    )
    assert parsed_v02.lazy_encode is True
    assert parsed_v02.pack_sequences is True
    assert parsed_v02.loss_mode == "full_document"
    assert parsed_v02.save_every == 50


def test_fsdp_grpo_cli_dp6_wave_splitting_and_collective_barrier(tmp_path):
    parsed = fsdp_grpo.arguments(
        [
            "--model",
            "org/model-name",
            "--output-dir",
            str(tmp_path / "out"),
            "--data-dir",
            str(tmp_path / "data"),
            "--vllm-url",
            "http://127.0.0.1:8000",
        ]
    )
    assert parsed.batch_tasks == 3
    assert parsed.group_size == 4
    assert parsed.max_tokens == 6144
    assert parsed.max_length == 16384
    assert parsed.reasoning_effort == "low"
    assert parsed.lora_rank == 16
    assert parsed.lora_alpha == 32
    assert parsed.rollout_concurrency == 2
    assert parsed.resolved_token_norm == "fixed_budget"
    assert parsed.reward_backend == "http"
    assert parsed.reward_url == "http://127.0.0.1:8787"
    assert parsed.reward_allow_non_loopback is False
    assert parsed.expected_evaluator_identity is None
    assert parsed.wandb_project is None
    assert parsed.wandb_entity is None
    assert not hasattr(parsed, "reward_policy")

    # Rejects --resume + --init-adapter together and invalid reasoning_effort
    with pytest.raises(SystemExit):
        fsdp_grpo.arguments(
            [
                "--model",
                "m",
                "--output-dir",
                str(tmp_path / "o"),
                "--data-dir",
                str(tmp_path / "d"),
                "--resume",
                str(tmp_path / "r"),
                "--init-adapter",
                str(tmp_path / "i"),
            ]
        )
    with pytest.raises(SystemExit):
        fsdp_grpo.arguments(
            [
                "--model",
                "m",
                "--output-dir",
                str(tmp_path / "o"),
                "--data-dir",
                str(tmp_path / "d"),
                "--reasoning-effort",
                "0.2",
            ]
        )
    with pytest.raises(SystemExit):
        fsdp_grpo.arguments(
            [
                "--model",
                "m",
                "--output-dir",
                str(tmp_path / "o"),
                "--data-dir",
                str(tmp_path / "d"),
                "--reward-policy",
                "legacy",
            ]
        )

    # DP=6 wave splitting: 12 items (B=3, G=4) -> 2 exact waves of 6 with loss_scale=6.0
    items_12 = [
        (
            {"id": f"t{i // 4}"},
            {
                "candidate_id": f"c{i}",
                "token_ids": [1] * (10 + i),
                "old_logprobs": [-0.1] * (10 + i),
                "routed_experts_path": str(tmp_path / f"r{i}.npy"),
            },
            0.25 if i % 2 == 0 else -0.25,
        )
        for i in range(12)
    ]
    waves_12 = fsdp_grpo.plan_grpo_waves(items_12, world_size=6)
    assert len(waves_12) == 2
    assert all(len(w) == 6 for w in waves_12)
    assert all(slot["is_real"] and slot["loss_scale"] == 6.0 for w in waves_12 for slot in w)

    # Uneven tail: 8 items on DP=6 -> wave 1 has 2 real + 4 dummy using SHORTEST real item
    items_8 = items_12[:8]
    # Make index 5 the shortest candidate (length 3)
    items_8[5] = (
        {"id": "t1"},
        {
            "candidate_id": "c5-short",
            "token_ids": [1, 2, 3],
            "old_logprobs": [-0.1, -0.2, -0.3],
            "routed_experts_path": str(tmp_path / "r5.npy"),
        },
        0.5,
    )
    waves_8 = fsdp_grpo.plan_grpo_waves(items_8, world_size=6)
    assert len(waves_8) == 2
    assert [s["is_real"] for s in waves_8[1]] == [True, True, False, False, False, False]
    for dummy_slot in waves_8[1][2:]:
        assert dummy_slot["candidate_id"] == "c5-short"
        assert dummy_slot["loss_scale"] == 0.0
        assert dummy_slot["advantage"] == 0.0

    # Collective fail-closed barrier: single rank fault triggers abort across ALL ranks
    all_ranks_local = [
        (False, False, False),
        (False, False, False),
        (True, False, False),  # rank 2 failed parity!
        (False, False, False),
        (False, False, False),
        (False, False, False),
    ]

    def _sim_all_reduce_max(rank_vecs: list[list[int]]) -> list[int]:
        return [max(v[i] for v in rank_vecs) for i in range(3)]

    vecs_fail = [[1 if p else 0, 1 if nf else 0, 1 if mg else 0] for p, nf, mg in all_ranks_local]
    reduced_fail = _sim_all_reduce_max(vecs_fail)
    for p, nf, mg in all_ranks_local:
        res = fsdp_grpo.collective_fail_closed_barrier(
            local_parity_failed=p,
            local_nonfinite_grad=nf,
            local_missing_grad=mg,
            parity_gate="fail",
            all_reduce_max_fn=lambda _v, r=reduced_fail: r,
        )
        assert res["should_abort"] is True
        assert res["parity_abort"] is True

    # Under parity_gate="warn", parity failure does NOT abort, but nonfinite grad STILL aborts!
    res_warn = fsdp_grpo.collective_fail_closed_barrier(
        local_parity_failed=True,
        local_nonfinite_grad=False,
        local_missing_grad=False,
        parity_gate="warn",
        all_reduce_max_fn=lambda v: v,
    )
    assert res_warn["should_abort"] is False
    res_nf = fsdp_grpo.collective_fail_closed_barrier(
        local_parity_failed=False,
        local_nonfinite_grad=True,
        local_missing_grad=False,
        parity_gate="warn",
        all_reduce_max_fn=lambda v: v,
    )
    assert res_nf["should_abort"] is True and res_nf["nonfinite_grad"] is True

    # validate_node_resume_precheck accepts matching config and rejects drift before model load
    ident = fsdp_grpo.build_node_grpo_identity(
        parsed,
        curriculum_sha256="deadbeef",
        ref_mode="disable_adapter",
        init_adapter_sha256=None,
        lora_rank=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"],
        model_family="glm5_next",
        effective_r3_mode="replay",
        world_size=6,
    )
    assert "reward_policy" not in ident
    meta = {
        "identity": ident,
        "state": {"global_step": 10, "ref_mode": "disable_adapter", "init_adapter_sha256": None},
    }
    fsdp_grpo.validate_node_resume_precheck(
        meta, parsed, curriculum_sha256="deadbeef", world_size=6
    )
    with pytest.raises(CheckpointError, match="identity"):
        fsdp_grpo.validate_node_resume_precheck(
            meta, parsed, curriculum_sha256="deadbeef", world_size=8
        )
    with pytest.raises(CheckpointError, match="exceeds --steps"):
        fsdp_grpo.validate_node_resume_precheck(
            {**meta, "state": {**meta["state"], "global_step": 999}},
            parsed,
            curriculum_sha256="deadbeef",
            world_size=6,
        )


# ---------------------------------------------------------------------------
# 8. Workflow registry & default CLI argument contracts
# ---------------------------------------------------------------------------


def test_node_workflows_registry_and_default_args(tmp_path):
    sft_wf = workflow("node_sft_rft")
    grpo_wf = workflow("node_online_grpo")
    assert sft_wf is WORKFLOWS["node_sft_rft"]
    assert sft_wf.gpus == 8 and sft_wf.kind == "sft"
    assert sft_wf.module == "nlop.node_lora.fsdp_sft"
    assert (
        sft_wf.entrypoint == "torchrun --standalone --nproc_per_node=8 -m nlop.node_lora.fsdp_sft"
    )
    assert sft_wf.artifact_contract and sft_wf.failure_behavior
    assert sft_wf.gpu_requirements and sft_wf.parity_requirements

    assert grpo_wf is WORKFLOWS["node_online_grpo"]
    assert grpo_wf.gpus == 8 and grpo_wf.kind == "rl"
    assert grpo_wf.module == "nlop.node_lora.fsdp_grpo"
    assert (
        grpo_wf.entrypoint == "torchrun --standalone --nproc_per_node=6 -m nlop.node_lora.fsdp_grpo"
    )
    assert grpo_wf.artifact_contract and grpo_wf.failure_behavior
    assert grpo_wf.gpu_requirements and grpo_wf.parity_requirements

    # All pre-existing workflows remain intact in WORKFLOWS
    for existing in (
        "sft_lora",
        "rl_lora",
        "online_grpo",
        "reward_server",
    ):
        assert existing in WORKFLOWS

    data = tmp_path / "data"
    data.mkdir()
    (data / "train.jsonl").write_text('{"id":"p1","prompt":"hello","split":"train"}\n')

    parsed_sft = fsdp_sft.arguments(
        [
            "--model",
            "org/model-name",
            "--revision",
            PIN,
            "--output-dir",
            str(tmp_path / "out_sft"),
            "--data-dir",
            str(data),
            *sft_wf.default_train_args,
        ]
    )
    assert parsed_sft.reasoning_effort == "low"
    assert parsed_sft.export_vllm_adapter is True
    assert parsed_sft.wandb_project is None
    assert parsed_sft.wandb_entity is None

    parsed_grpo = fsdp_grpo.arguments(
        [
            "--model",
            "org/model-name",
            "--revision",
            PIN,
            "--output-dir",
            str(tmp_path / "out_grpo"),
            "--data-dir",
            str(data),
            *grpo_wf.default_train_args,
        ]
    )
    assert parsed_grpo.reasoning_effort == "low"
    assert parsed_grpo.advantage_norm == "dr_grpo"
    assert parsed_grpo.r3_mode == "replay"
    assert parsed_grpo.tis_mode == "clipped"
    assert parsed_grpo.export_vllm_adapter is True
    assert parsed_grpo.wandb_project is None
    assert parsed_grpo.wandb_entity is None


# ---------------------------------------------------------------------------
# 9. Review regression tests (checkpoint key remaps, FP32 strict, KDA math,
#    vLLM-rs edge cases, NCCL error propagation, reward backend & resume)
# ---------------------------------------------------------------------------


def test_glm5_checkpoint_key_resolution_forget_gate_and_persistent_buffers():
    weight_map = {
        "model.language_model.layers.0.self_attn.f_a_proj.weight": "s1.safetensors",
        "model.language_model.layers.0.self_attn.f_a_proj.weight_scale_inv": "s1.safetensors",
        "model.language_model.layers.0.self_attn.f_b_proj.weight": "s1.safetensors",
        "model.language_model.layers.0.self_attn.dt_bias": "s1.safetensors",
        "model.language_model.layers.0.self_attn.A_log": "s1.safetensors",
        "model.layers.1.self_attn.f_a_proj.weight": "s2.safetensors",
        "model.layers.3.mlp.gate.e_score_correction_bias": "s3.safetensors",
        "visual.blocks.0.attn.qkv.weight": "s4.safetensors",
        "model.language_model.layers.3.mlp.experts.gate_up_proj.weight": "s5.safetensors",
        "model.language_model.layers.3.mlp.experts.gate_up_proj.scale_inv": "s5.safetensors",
    }

    # Live HF model names with .self_attn.forget_gate. resolve to raw checkpoint .self_attn. keys
    assert (
        fsdp_loader._resolve_direct_checkpoint_key(
            "model.language_model.layers.0.self_attn.forget_gate.f_a_proj.weight", weight_map
        )
        == "model.language_model.layers.0.self_attn.f_a_proj.weight"
    )
    assert (
        fsdp_loader._resolve_direct_checkpoint_key(
            "model.language_model.layers.0.self_attn.forget_gate.f_b_proj.weight", weight_map
        )
        == "model.language_model.layers.0.self_attn.f_b_proj.weight"
    )
    assert (
        fsdp_loader._resolve_direct_checkpoint_key(
            "model.language_model.layers.0.self_attn.forget_gate.dt_bias", weight_map
        )
        == "model.language_model.layers.0.self_attn.dt_bias"
    )
    assert (
        fsdp_loader._resolve_direct_checkpoint_key(
            "model.language_model.layers.0.self_attn.forget_gate.A_log", weight_map
        )
        == "model.language_model.layers.0.self_attn.A_log"
    )
    # Combined model.language_model. -> model. AND .forget_gate. strip
    assert (
        fsdp_loader._resolve_direct_checkpoint_key(
            "model.language_model.layers.1.self_attn.forget_gate.f_a_proj.weight", weight_map
        )
        == "model.layers.1.self_attn.f_a_proj.weight"
    )
    # Persistent buffer e_score_correction_bias with prefix strip
    assert (
        fsdp_loader._resolve_direct_checkpoint_key(
            "model.language_model.layers.3.mlp.gate.e_score_correction_bias", weight_map
        )
        == "model.layers.3.mlp.gate.e_score_correction_bias"
    )
    # Vision prefix strip + fused 3D .weight suffix + .scale_inv lookup
    assert (
        fsdp_loader._resolve_direct_checkpoint_key(
            "model.visual.blocks.0.attn.qkv.weight", weight_map
        )
        == "visual.blocks.0.attn.qkv.weight"
    )
    fused_src = fsdp_loader._resolve_direct_checkpoint_key(
        "model.language_model.layers.3.mlp.experts.gate_up_proj", weight_map
    )
    assert fused_src == "model.language_model.layers.3.mlp.experts.gate_up_proj.weight"
    assert (
        fsdp_loader._find_scale_key(fused_src, weight_map)
        == "model.language_model.layers.3.mlp.experts.gate_up_proj.scale_inv"
    )
    assert (
        fsdp_loader._find_scale_key(
            "model.language_model.layers.0.self_attn.f_a_proj.weight", weight_map
        )
        == "model.language_model.layers.0.self_attn.f_a_proj.weight_scale_inv"
    )


def test_glm5_fp32_strict_patterns_match_all_8_entries_and_preserve_rope():
    glm5_strict = [
        "e_score_correction_bias",
        "conv1d",
        "dt_bias",
        "A_log",
        "attn_hc.base",
        "attn_hc.scale",
        "ffn_hc.base",
        "ffn_hc.scale",
    ]
    fake_base = types.SimpleNamespace(
        _keep_in_fp32_modules_strict=glm5_strict,
        _keep_in_fp32_modules=["norm_extra"],
        model=types.SimpleNamespace(language_model=None, visual=None),
    )
    patterns = fsdp_loader._collect_fp32_strict_patterns(fake_base)
    assert set(glm5_strict) | {"norm_extra"} == set(patterns)

    full_param_and_buf_names = [
        "model.language_model.layers.3.mlp.gate.e_score_correction_bias",
        "model.language_model.layers.0.self_attn.conv1d.weight",
        "model.language_model.layers.0.self_attn.forget_gate.dt_bias",
        "model.language_model.layers.0.self_attn.forget_gate.A_log",
        "model.language_model.layers.0.attn_hc.base",
        "model.language_model.layers.0.attn_hc.scale",
        "model.language_model.layers.0.ffn_hc.base",
        "model.language_model.layers.0.ffn_hc.scale",
    ]
    for full_name in full_param_and_buf_names:
        assert fsdp_loader._matches_fp32_strict(full_name, patterns), full_name
    assert not fsdp_loader._matches_fp32_strict(
        "model.language_model.layers.0.self_attn.q_proj.weight", patterns
    )
    assert {"inv_freq", "original_inv_freq"} <= fsdp_loader._ALWAYS_FP32_BUFFER_NAMES


def test_install_glm5_mem_efficient_kda_patches_class_staticmethod_without_self_injection(
    monkeypatch,
):
    orig_fn = staticmethod(lambda *a, **k: ("orig", None))

    class _FakeLinearAttn:
        chunk_kimi_delta_attention = orig_fn

    fake_mod = types.ModuleType("transformers.models.glm5_next.modeling_glm5_next")
    fake_mod.chunk_kimi_delta_attention = lambda *a, **k: ("orig", None)  # type: ignore[attr-defined]
    fake_mod.Glm5NextTextLinearAttention = _FakeLinearAttn  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "transformers.models.glm5_next.modeling_glm5_next", fake_mod)
    monkeypatch.setattr(glm5_patches.importlib, "import_module", lambda _name: fake_mod)
    monkeypatch.setattr(glm5_patches.importlib.util, "find_spec", lambda _name: None)

    assert glm5_patches.install_glm5_mem_efficient_kda() is True
    assert isinstance(
        _FakeLinearAttn.__dict__["chunk_kimi_delta_attention"],
        staticmethod,
    )
    # Calling via an instance must NOT bind `self` as `query`!
    inst = _FakeLinearAttn()
    assert inst.chunk_kimi_delta_attention is glm5_patches.chunk_kda_mem_efficient


@pytest.mark.parametrize(("seq_len", "chunk_size"), [(8, 4), (11, 4), (5, 4)])
def test_pure_python_kda_chunked_formula_matches_sequential_recurrence(seq_len, chunk_size):
    """Verify the exact chunked KDA linear-algebra recurrence in pure Python (no torch needed)."""
    import random

    rng = random.Random(1234 + seq_len)
    k_dim, v_dim = 3, 2
    scale = k_dim**-0.5

    q = [[rng.gauss(0.0, 0.5) * scale for _ in range(k_dim)] for _ in range(seq_len)]
    k = [[rng.gauss(0.0, 0.5) for _ in range(k_dim)] for _ in range(seq_len)]
    v = [[rng.gauss(0.0, 0.5) for _ in range(v_dim)] for _ in range(seq_len)]
    g = [[-rng.uniform(0.05, 0.4) for _ in range(k_dim)] for _ in range(seq_len)]
    beta = [rng.uniform(0.1, 0.9) for _ in range(seq_len)]
    init_state = [[rng.gauss(0.0, 0.3) for _ in range(v_dim)] for _ in range(k_dim)]

    # 1. Exact sequential KDA recurrence
    s_seq = [list(row) for row in init_state]
    out_seq: list[list[float]] = []
    for t in range(seq_len):
        s_dec = [[s_seq[kd][vd] * math.exp(g[t][kd]) for vd in range(v_dim)] for kd in range(k_dim)]
        pred = [sum(k[t][kd] * s_dec[kd][vd] for kd in range(k_dim)) for vd in range(v_dim)]
        u_t = [beta[t] * (v[t][vd] - pred[vd]) for vd in range(v_dim)]
        s_seq = [[s_dec[kd][vd] + k[t][kd] * u_t[vd] for vd in range(v_dim)] for kd in range(k_dim)]
        o_t = [sum(q[t][kd] * s_seq[kd][vd] for kd in range(k_dim)) for vd in range(v_dim)]
        out_seq.append(o_t)

    # 2. Exact chunked WY + unit-lower-triangular solve matching chunk_kda_mem_efficient
    pad = (chunk_size - seq_len % chunk_size) % chunk_size
    q_p = q + [[0.0] * k_dim for _ in range(pad)]
    k_p = k + [[0.0] * k_dim for _ in range(pad)]
    v_p = v + [[0.0] * v_dim for _ in range(pad)]
    g_p = g + [[0.0] * k_dim for _ in range(pad)]
    b_p = beta + [0.0] * pad

    s_chk = [list(row) for row in init_state]
    out_chk: list[list[float]] = []
    for start in range(0, seq_len + pad, chunk_size):
        qc = q_p[start : start + chunk_size]
        kc = k_p[start : start + chunk_size]
        vc = v_p[start : start + chunk_size]
        gc = g_p[start : start + chunk_size]
        bc = b_p[start : start + chunk_size]

        g_cum: list[list[float]] = []
        acc = [0.0] * k_dim
        for i in range(chunk_size):
            acc = [acc[kd] + gc[i][kd] for kd in range(k_dim)]
            g_cum.append(acc)

        lower = [[1.0 if i == j else 0.0 for j in range(chunk_size)] for i in range(chunk_size)]
        a_qk = [[0.0] * chunk_size for _ in range(chunk_size)]
        for i in range(chunk_size):
            for j in range(i + 1):
                dec = [math.exp(g_cum[i][kd] - g_cum[j][kd]) for kd in range(k_dim)]
                a_qk[i][j] = sum(qc[i][kd] * dec[kd] * kc[j][kd] for kd in range(k_dim))
                if i > j:
                    lower[i][j] = sum(
                        (bc[i] * kc[i][kd]) * dec[kd] * kc[j][kd] for kd in range(k_dim)
                    )

        # Forward substitution for unit lower-triangular `lower @ [W, U_tilde] = rhs`
        w_c = [[0.0] * k_dim for _ in range(chunk_size)]
        ut_c = [[0.0] * v_dim for _ in range(chunk_size)]
        for i in range(chunk_size):
            rhs_w = [bc[i] * kc[i][kd] * math.exp(g_cum[i][kd]) for kd in range(k_dim)]
            rhs_u = [bc[i] * vc[i][vd] for vd in range(v_dim)]
            for j in range(i):
                for kd in range(k_dim):
                    rhs_w[kd] -= lower[i][j] * w_c[j][kd]
                for vd in range(v_dim):
                    rhs_u[vd] -= lower[i][j] * ut_c[j][vd]
            w_c[i] = rhs_w
            ut_c[i] = rhs_u

        u_c = [
            [
                ut_c[i][vd] - sum(w_c[i][kd] * s_chk[kd][vd] for kd in range(k_dim))
                for vd in range(v_dim)
            ]
            for i in range(chunk_size)
        ]
        for i in range(chunk_size):
            o_i = [
                sum(qc[i][kd] * math.exp(g_cum[i][kd]) * s_chk[kd][vd] for kd in range(k_dim))
                + sum(a_qk[i][j] * u_c[j][vd] for j in range(chunk_size))
                for vd in range(v_dim)
            ]
            out_chk.append(o_i)

        g_end = g_cum[-1]
        s_chk = [
            [
                s_chk[kd][vd] * math.exp(g_end[kd])
                + sum(
                    kc[j][kd] * math.exp(g_end[kd] - g_cum[j][kd]) * u_c[j][vd]
                    for j in range(chunk_size)
                )
                for vd in range(v_dim)
            ]
            for kd in range(k_dim)
        ]

    out_chk = out_chk[:seq_len]
    for t in range(seq_len):
        for vd in range(v_dim):
            assert math.isclose(out_chk[t][vd], out_seq[t][vd], rel_tol=1e-11, abs_tol=1e-11)
    for kd in range(k_dim):
        for vd in range(v_dim):
            assert math.isclose(s_chk[kd][vd], s_seq[kd][vd], rel_tol=1e-11, abs_tol=1e-11)


def test_ensure_glm5_eos_whitespace_duplicates_and_verify_modules_to_save(tmp_path):
    assert glm5_patches._ensure_glm5_assistant_eos("x = 1<|user|>\n<|user|>") == "x = 1<|user|>"
    assert glm5_patches._ensure_glm5_assistant_eos("x = 1\n<|user|>") == "x = 1\n<|user|>"
    assert glm5_patches._ensure_glm5_assistant_eos("x = 1") == "x = 1<|user|>"

    hf_dir = _make_synthetic_glm5_hf_adapter(tmp_path / "hf_m2s")
    vllm_dir = tmp_path / "vllm_m2s"
    glm5_patches.export_glm5_vllm_adapter(hf_dir, vllm_dir)

    # Smuggling a vision entry into modules_to_save even with a rewritten manifest fails closed!
    cfg = json.loads((vllm_dir / "adapter_config.json").read_text())
    cfg["modules_to_save"] = ["model.visual.merger"]
    cfg_bytes = (json.dumps(cfg, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (vllm_dir / "adapter_config.json").write_bytes(cfg_bytes)
    manifest = json.loads((vllm_dir / "remap_manifest.json").read_text())
    manifest["output_files"]["adapter_config.json"] = {
        "bytes": len(cfg_bytes),
        "sha256": glm5_patches._sha256_bytes(cfg_bytes),
    }
    (vllm_dir / "remap_manifest.json").write_text(json.dumps(manifest, indent=2))
    with pytest.raises(ValueError, match="Vision"):
        glm5_patches.verify_glm5_vllm_adapter(vllm_dir)


def test_vllm_rust_client_aborted_completion_3d_list_ipc_collision_and_probe_prefix(tmp_path):
    # 1. Early abort (no EOS, len < max_tokens, finish_reason="abort"/None) fails closed
    with pytest.raises(VLLMRolloutError, match="stopped early"):
        vllm_rust_client._validate_choice_tokens([10, 20], (154827,), 64, "abort")
    with pytest.raises(VLLMRolloutError, match="stopped early"):
        vllm_rust_client._validate_choice_tokens([10, 20], (154827,), 64, None)

    # 2. 3D JSON list routed_experts + punctuation-colliding task_ids get distinct IPC files
    prompt_ids = [1, 2, 3]
    comp_ids = [10, 154827]
    t_fwd = len(prompt_ids) + len(comp_ids) - 1
    list_3d = [[[287 if k == 0 else k for k in range(8)] for _ in range(45)] for _ in range(t_fwd)]

    shape, descr, nested = vllm_rust_client.decode_and_validate_routed_experts(
        list_3d,
        prompt_tokens=len(prompt_ids),
        completion_tokens=len(comp_ids),
        layout=GLM5_FLASH_LAYOUT,
    )
    assert shape == (t_fwd, 45, 8) and descr == "<u2" and nested[0][0][0] == 287

    bad_list = [[[288 if k == 0 else k for k in range(8)] for _ in range(45)] for _ in range(t_fwd)]
    with pytest.raises(VLLMRolloutError, match="out of range"):
        vllm_rust_client.decode_and_validate_routed_experts(
            bad_list,
            prompt_tokens=len(prompt_ids),
            completion_tokens=len(comp_ids),
            layout=GLM5_FLASH_LAYOUT,
        )

    def _transport(method: str, url: str, _headers: dict, body: bytes | None, _timeout: float):
        req = json.loads(body.decode("utf-8")) if body else {}
        if req.get("model") in ("adapter-a", "adapter-b"):
            # Probe test: first 2 tokens match with tiny delta 0.02, token 2 diverges with huge 5.0
            if req["model"] == "adapter-a":
                resp = {
                    "prompt_token_ids": prompt_ids,
                    "choices": [
                        {
                            "token_ids": [10, 11, 12, 154827],
                            "finish_reason": "stop",
                            "message": {"content": "</think>\nx=1"},
                            "logprobs": {
                                "content": [
                                    {"logprob": -0.10},
                                    {"logprob": -0.20},
                                    {"logprob": -0.05},
                                    {"logprob": -0.01},
                                ]
                            },
                        }
                    ],
                }
            else:
                resp = {
                    "prompt_token_ids": prompt_ids,
                    "choices": [
                        {
                            "token_ids": [10, 11, 99, 154827],
                            "finish_reason": "stop",
                            "message": {"content": "</think>\nx=2"},
                            "logprobs": {
                                "content": [
                                    {"logprob": -0.12},
                                    {"logprob": -0.22},
                                    {"logprob": -5.05},
                                    {"logprob": -0.01},
                                ]
                            },
                        }
                    ],
                }
            return 200, json.dumps(resp).encode("utf-8")

        resp = {
            "prompt_token_ids": prompt_ids,
            "choices": [
                {
                    "token_ids": comp_ids,
                    "finish_reason": "stop",
                    "message": {"content": "plan</think>\nx=1<|user|>"},
                    "logprobs": {"content": [{"logprob": -0.1}, {"logprob": -0.05}]},
                    "routed_experts": list_3d,
                }
            ],
        }
        return 200, json.dumps(resp).encode("utf-8")

    client = vllm_rust_client.VLLMRustClient(
        vllm_rust_client.VLLMRustClientConfig(
            base_url="http://127.0.0.1:8000", layout=GLM5_FLASH_LAYOUT, max_concurrency=2
        ),
        transport=_transport,
    )
    ipc_dir = tmp_path / "ipc_collide"
    batch = client.generate_batch(
        [
            {"task_id": "suite/task", "prompt_text": "p1"},
            {"task_id": "suite:task", "prompt_text": "p2"},
        ],
        group_size=1,
        step=1,
        max_tokens=16,
        return_routed_experts=True,
        routed_ipc_dir=ipc_dir,
    )
    p1 = batch["tasks"][0]["candidates"][0]["routed_experts_path"]
    p2 = batch["tasks"][1]["candidates"][0]["routed_experts_path"]
    assert p1 != p2
    assert Path(p1).is_file() and Path(p2).is_file()

    # Probe compares ONLY shared prefix indices 0..1 (delta 0.02), NOT divergent token index 2!
    probe = client.probe_lora_hot_reload("p1", adapter_a="adapter-a", adapter_b="adapter-b")
    assert probe["first_divergent_token_idx"] == 2
    assert probe["shared_prefix_tokens"] == 2
    assert probe["compared_positions"] == 2
    assert math.isclose(probe["max_abs"], 0.02, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(probe["mean_abs"], 0.02, rel_tol=1e-9, abs_tol=1e-9)


def test_ref_swapper_rejects_extra_and_vision_keys_and_rank0_broadcast_error(tmp_path):
    p_a = _MockDTensorParam([1.0, 2.0], (2,))

    class _MockModel:
        def named_parameters(self):
            return iter([("base_model.model.layers.0.self_attn.q_proj.lora_A.default.weight", p_a)])

    valid_ref = {
        "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": _MockLocalBuf([0.0, 0.0], (2,))
    }
    with pytest.raises(ValueError, match="Vision"):
        fsdp_loader.RefAdapterSwapper(
            _MockModel(),
            ref_state_dict={
                **valid_ref,
                "base_model.model.model.visual.blocks.0.q.lora_A.weight": _MockLocalBuf(
                    [0.0], (1,)
                ),
            },
            pin_memory=False,
        )
    with pytest.raises(ValueError, match="unmatched reference LoRA keys"):
        fsdp_loader.RefAdapterSwapper(
            _MockModel(),
            ref_state_dict={
                **valid_ref,
                "base_model.model.layers.1.self_attn.k_proj.lora_A.weight": _MockLocalBuf(
                    [0.0], (1,)
                ),
            },
            pin_memory=False,
        )

    # _run_rank0_and_broadcast_error propagates rank-0 failure to non-zero ranks without hanging
    shared_box: list[Any] = []

    def _bcast_r0(payload: Any) -> Any:
        shared_box.append(payload)
        return payload

    with pytest.raises(OSError, match="disk full"):
        fsdp_loader._run_rank0_and_broadcast_error(
            lambda: (_ for _ in ()).throw(OSError("disk full")),
            rank=0,
            context="checkpoint save",
            broadcast_fn=_bcast_r0,
        )
    assert shared_box and shared_box[-1]["status"] == "error"
    with pytest.raises(RuntimeError, match="Rank 0 checkpoint save failed.*disk full"):
        fsdp_loader._run_rank0_and_broadcast_error(
            lambda: None,
            rank=1,
            context="checkpoint save",
            broadcast_fn=lambda _p: shared_box[-1],
        )

    # collective_fail_closed_barrier aborts on local_nonfinite_loss even under parity_gate="warn"
    nf_loss = fsdp_grpo.collective_fail_closed_barrier(
        local_parity_failed=False,
        local_nonfinite_grad=False,
        local_missing_grad=False,
        local_nonfinite_loss=True,
        parity_gate="warn",
        all_reduce_max_fn=lambda v: v,
    )
    assert nf_loss["should_abort"] is True and nf_loss["nonfinite_loss"] is True

    # load_fsdp_grpo_checkpoint validates bad scheduler BEFORE mutating live model adapter
    hf_src = _make_synthetic_glm5_hf_adapter(tmp_path / "hf_val")
    ckpt_dir = tmp_path / "ckpt_val"
    identity = {"workflow": "node_online_grpo", "model_family": "glm5_next", "seed": 42}
    state = {
        "global_step": 1,
        "policy_version": 1,
        "optimizer_steps": 1,
        "curriculum_cursor": 3,
        "curriculum_order": [0, 1, 2, 3, 4, 5],
        "epoch": 0,
        "ref_mode": "disable_adapter",
    }

    class _Opt:
        param_groups = [{"params": [types.SimpleNamespace(grad=None)]}]

        def state_dict(self):
            return {"state": {}, "param_groups": [{"lr": 8e-6, "params": [0]}]}

        def load_state_dict(self, _sd):
            return None

    class _Sched:
        def state_dict(self):
            return {"last_epoch": 1, "lr_lambdas": [None]}

        def load_state_dict(self, _sd):
            return None

    fsdp_loader.save_fsdp_grpo_checkpoint(
        ckpt_dir,
        model=object(),
        optimizer=_Opt(),
        scheduler=_Sched(),
        state=state,
        identity=identity,
        rank=0,
        adapter_saver=lambda _m, dst: [
            (dst / f).write_bytes((hf_src / f).read_bytes())
            for f in ("adapter_model.safetensors", "adapter_config.json")
        ],
        tensor_saver=lambda obj, dst: dst.write_bytes(json.dumps(obj).encode("utf-8")),
        rng_capture=lambda: ({"python": [3, [1], None], "numpy": None}, {"cpu": [1], "cuda": []}),
    )
    adapter_mutated: list[bool] = []
    with pytest.raises(CheckpointError, match="last_epoch"):
        fsdp_loader.load_fsdp_grpo_checkpoint(
            ckpt_dir,
            model=object(),
            optimizer=_Opt(),
            scheduler=_Sched(),
            expected_identity=identity,
            adapter_loader=lambda _m, _p: adapter_mutated.append(True),
            tensor_loader=lambda b: (
                {"bad": "scheduler"} if b"last_epoch" in b else json.loads(b.decode("utf-8"))
            ),
            rng_restore=lambda _a, _b: None,
        )
    assert adapter_mutated == []


def test_node_sft_grpo_wandb_defaults_resume_and_reward_backend_contract(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "train.jsonl").write_text('{"id":"p1","prompt":"Compute 2+2","split":"train"}\n')

    # 1. --wandb-* default to None on both fsdp_sft and fsdp_grpo, and can be set explicitly
    sft_default = fsdp_sft.arguments(
        [
            "--model",
            "org/model-name",
            "--revision",
            PIN,
            "--output-dir",
            str(tmp_path / "sft_out"),
            "--data-dir",
            str(data),
        ]
    )
    assert sft_default.wandb_project is None
    assert sft_default.wandb_entity is None
    assert sft_default.wandb_run_name is None

    sft_wandb = fsdp_sft.arguments(
        [
            "--model",
            "org/model-name",
            "--output-dir",
            str(tmp_path / "sft_out"),
            "--data-dir",
            str(data),
            "--wandb-project",
            "open-evals",
            "--wandb-entity",
            "open-team",
            "--wandb-run-name",
            "run-1",
        ]
    )
    assert sft_wandb.wandb_project == "open-evals"
    assert sft_wandb.wandb_entity == "open-team"
    assert sft_wandb.wandb_run_name == "run-1"

    # Rejects malformed --expected-evaluator-identity at CLI parse time
    with pytest.raises(SystemExit):
        fsdp_grpo.arguments(
            [
                "--model",
                "org/model-name",
                "--output-dir",
                str(tmp_path / "grpo_bad_eval"),
                "--data-dir",
                str(data),
                "--expected-evaluator-identity",
                "not-a-sha256",
            ]
        )

    # Rejects legacy domain flags
    for legacy_flag in ("--reward-policy", "--sandbox-backend"):
        with pytest.raises(SystemExit):
            fsdp_grpo.arguments(
                [
                    "--model",
                    "org/model-name",
                    "--output-dir",
                    str(tmp_path / "grpo_legacy"),
                    "--data-dir",
                    str(data),
                    legacy_flag,
                    "x",
                ]
            )

    # 2. Build generic RewardServer + RewardBackend (InProcess, HTTP, Spool)
    def _math_scorer(cand: RewardCandidate) -> RewardCandidateResult:
        ok = cand.completion.strip() == "4"
        return RewardCandidateResult(
            candidate_id=cand.candidate_id,
            reward=1.0 if ok else 0.0,
            passed=ok,
            status="ok" if ok else "wrong_answer",
            metrics={
                "exact_match": 1.0 if ok else 0.0,
                "length_chars": float(len(cand.completion)),
            },
        )

    controls = [
        ControlProbe(
            name="positive_4",
            completion="4",
            expect_passed=True,
            exact_reward=1.0,
            expected_status="ok",
        ),
        ControlProbe(
            name="negative_5",
            completion="5",
            expect_passed=False,
            exact_reward=0.0,
            expected_status="wrong_answer",
        ),
    ]

    inproc_backend = build_reward_backend("in_process", scorer=_math_scorer, controls=controls)
    assert isinstance(inproc_backend, InProcessRewardBackend)
    expected_eval_id = inproc_backend.health()["evaluator_identity"]
    other_eval_id = ("0" if expected_eval_id[0] != "0" else "1") + expected_eval_id[1:]

    # 3. --resume precheck + --expected-evaluator-identity agreement & mismatch rejection
    resume_dir = tmp_path / "resume_ckpt"
    hf_src = _make_synthetic_glm5_hf_adapter(tmp_path / "hf_r")
    grpo_args_ok = fsdp_grpo.arguments(
        [
            "--model",
            "org/model-name",
            "--revision",
            PIN,
            "--output-dir",
            str(tmp_path / "grpo_out"),
            "--data-dir",
            str(data),
            "--resume",
            str(resume_dir),
            "--expected-evaluator-identity",
            expected_eval_id,
        ]
    )
    assert grpo_args_ok.wandb_project is None
    assert grpo_args_ok.wandb_entity is None
    assert grpo_args_ok.wandb_run_name is None

    ident = fsdp_grpo.build_node_grpo_identity(
        grpo_args_ok,
        curriculum_sha256="deadbeef",
        ref_mode="disable_adapter",
        init_adapter_sha256=None,
        lora_rank=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"],
        model_family="glm5_next",
        effective_r3_mode="replay",
        world_size=6,
    )
    assert "reward_policy" not in ident

    class _Opt:
        param_groups = [{"params": [types.SimpleNamespace(grad=None)]}]

        def state_dict(self):
            return {"state": {}, "param_groups": [{"lr": 8e-6, "params": [0]}]}

    class _Sched:
        def state_dict(self):
            return {"last_epoch": 2, "lr_lambdas": [None]}

    fsdp_loader.save_fsdp_grpo_checkpoint(
        resume_dir,
        model=object(),
        optimizer=_Opt(),
        scheduler=_Sched(),
        state={
            "global_step": 2,
            "policy_version": 2,
            "optimizer_steps": 2,
            "curriculum_cursor": 6,
            "curriculum_order": list(range(12)),
            "epoch": 0,
            "ref_mode": "disable_adapter",
            "evaluator_identity": expected_eval_id,
        },
        identity=ident,
        rank=0,
        adapter_saver=lambda _m, dst: [
            (dst / f).write_bytes((hf_src / f).read_bytes())
            for f in ("adapter_model.safetensors", "adapter_config.json")
        ],
        tensor_saver=lambda obj, dst: dst.write_bytes(json.dumps(obj).encode("utf-8")),
        rng_capture=lambda: ({"python": [3, [1], None], "numpy": None}, {"cpu": [1], "cuda": []}),
    )

    inspected = fsdp_loader.inspect_fsdp_grpo_checkpoint(resume_dir, expected_identity=ident)
    fsdp_grpo.validate_node_resume_precheck(
        inspected, grpo_args_ok, curriculum_sha256="deadbeef", world_size=6
    )

    grpo_args_drift = fsdp_grpo.arguments(
        [
            "--model",
            "org/model-name",
            "--revision",
            PIN,
            "--output-dir",
            str(tmp_path / "grpo_out_drift"),
            "--data-dir",
            str(data),
            "--resume",
            str(resume_dir),
            "--expected-evaluator-identity",
            other_eval_id,
        ]
    )
    with pytest.raises(RewardSourceError, match="evaluator_identity"):
        fsdp_grpo.validate_node_resume_precheck(
            inspected, grpo_args_drift, curriculum_sha256="deadbeef", world_size=6
        )

    # 4. build_reward_backend constructs RewardHTTPClient & SpoolRewardBackend from CLI namespaces
    with RewardServer(_math_scorer, controls=controls, host="127.0.0.1", port=0) as srv:
        srv.start()
        http_ns = fsdp_grpo.arguments(
            [
                "--model",
                "org/model-name",
                "--output-dir",
                str(tmp_path / "grpo_http"),
                "--data-dir",
                str(data),
                "--reward-backend",
                "http",
                "--reward-url",
                srv.url,
                "--expected-evaluator-identity",
                srv.evaluator_identity,
            ]
        )
        http_backend = build_reward_backend(http_ns)
        assert isinstance(http_backend, RewardHTTPClient)
        assert http_backend.health()["evaluator_identity"] == srv.evaluator_identity
        http_backend.close()

    spool_ns = fsdp_grpo.arguments(
        [
            "--model",
            "org/model-name",
            "--output-dir",
            str(tmp_path / "grpo_spool"),
            "--data-dir",
            str(data),
            "--reward-backend",
            "spool",
            "--spool-dir",
            str(tmp_path / "spool"),
        ]
    )
    spool_backend = build_reward_backend(spool_ns)
    assert isinstance(spool_backend, SpoolRewardBackend)

    # 5. Extensible mean_reward, pass_rate, and mean_metrics aggregation via _collect_valid_step_items
    identity_box = {"evaluator_identity": expected_eval_id}
    step_prompts = [{"id": "p1", "prompt_text": "Compute 2+2", "metadata": {"ground_truth": "4"}}]
    vllm_tasks = [
        {
            "task_id": "p1",
            "candidates": [
                {
                    "candidate_id": "c0",
                    "final_text": "4",
                    "completion": "4",
                    "finish_reason": "stop",
                    "truncated": False,
                    "token_count": 2,
                },
                {
                    "candidate_id": "c1",
                    "final_text": "42",
                    "completion": "42",
                    "finish_reason": "stop",
                    "truncated": False,
                    "token_count": 3,
                },
            ],
        }
    ]
    pack = fsdp_grpo._collect_valid_step_items(
        step_prompts=step_prompts,
        vllm_tasks=vllm_tasks,
        reward_backend=inproc_backend,
        global_step=1,
        policy_version=0,
        advantage_norm="dr_grpo",
        on_control_fault="abort",
        max_consecutive_control_faults=2,
        identity_box=identity_box,
        consecutive_control_faults=0,
    )
    assert pack["mean_reward"] == pytest.approx(0.5)
    assert pack["pass_rate"] == pytest.approx(0.5)
    assert pack["mean_metrics"] == {"exact_match": 0.5, "length_chars": 1.5}
    assert identity_box["evaluator_identity"] == expected_eval_id
    inproc_backend.close()


def test_glm5_hyperconnection_renames_and_conv1d_concat_planning():
    """Regression test for GLM-5.3 conversion_mapping rules (270 hc_* + 34 conv1d)."""
    weight_map: dict[str, str] = {}
    for layer_idx in (0, 44):
        for branch in ("attn", "ffn"):
            for part in ("fn", "base", "scale"):
                weight_map[f"model.language_model.layers.{layer_idx}.hc_{branch}_{part}"] = (
                    "model-00002-of-00062.safetensors"
                )
    weight_map["model.layers.3.hc_attn_fn"] = "model-00003-of-00062.safetensors"

    # All 6 HyperConnection params resolve cleanly for both model.language_model.* and model.*
    for layer_idx in (0, 44):
        for branch in ("attn", "ffn"):
            for part in ("fn", "base", "scale"):
                model_key = f"model.language_model.layers.{layer_idx}.{branch}_hc.{part}"
                expected = f"model.language_model.layers.{layer_idx}.hc_{branch}_{part}"
                assert fsdp_loader._resolve_direct_checkpoint_key(model_key, weight_map) == expected

    assert (
        fsdp_loader._resolve_direct_checkpoint_key(
            "model.language_model.layers.3.attn_hc.fn", weight_map
        )
        == "model.layers.3.hc_attn_fn"
    )

    # KDA conv1d.weight resolves to [q_conv1d, k_conv1d, v_conv1d] (dim=0), same-shard & cross-shard
    weight_map["model.language_model.layers.0.self_attn.q_conv1d.weight"] = "s01.safetensors"
    weight_map["model.language_model.layers.0.self_attn.k_conv1d.weight"] = "s01.safetensors"
    weight_map["model.language_model.layers.0.self_attn.v_conv1d.weight"] = "s02.safetensors"
    plan = fsdp_loader._plan_concat_checkpoint_load(
        "model.language_model.layers.0.self_attn.conv1d.weight", weight_map
    )
    assert plan == (
        (
            "model.language_model.layers.0.self_attn.q_conv1d.weight",
            "model.language_model.layers.0.self_attn.k_conv1d.weight",
            "model.language_model.layers.0.self_attn.v_conv1d.weight",
        ),
        0,
    )
    assert (
        fsdp_loader._plan_concat_checkpoint_load(
            "model.language_model.layers.1.self_attn.conv1d.weight", weight_map
        )
        is None
    )


def test_node_lora_forbids_torch_inference_mode_under_fsdp2():
    """torch.inference_mode() taints FSDP2 all_gather buffers, and node_lora must not hardcode /tmp."""
    node_lora_dir = Path(__file__).resolve().parents[1] / "src" / "nlop" / "node_lora"
    py_files = sorted(node_lora_dir.glob("*.py"))
    assert py_files

    for py_file in py_files:
        text = py_file.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                name = (
                    func.attr
                    if isinstance(func, ast.Attribute)
                    else (func.id if isinstance(func, ast.Name) else "")
                )
                assert name != "inference_mode", (
                    f"{py_file.name}:{node.lineno} calls inference_mode(), which taints "
                    "PyTorch 2.14+ FSDP2 all_gather buffers before backward; use torch.no_grad()"
                )
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert "/tmp" not in node.value, (
                    f"{py_file.name}:{node.lineno} contains hardcoded '/tmp' string literal: "
                    f"{node.value!r}"
                )


def test_fsdp_init_distributed_nccl_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """_init_distributed() sets an explicit NCCL watchdog timeout (default 3600s, env-overridable)."""
    import datetime

    torch = pytest.importorskip("torch")
    import torch.distributed as dist
    from torch.distributed import device_mesh

    for mod in (fsdp_grpo, fsdp_sft):
        recorded: list[dict[str, Any]] = []
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
        monkeypatch.setattr(torch.cuda, "set_device", lambda _idx: None)
        monkeypatch.setattr(dist, "is_initialized", lambda: False)
        monkeypatch.setattr(dist, "get_world_size", lambda: 4)
        monkeypatch.setattr(dist, "get_rank", lambda: 0)
        monkeypatch.setattr(device_mesh, "init_device_mesh", lambda *a, **kw: ("mesh", a, kw))
        monkeypatch.setattr(
            dist,
            "init_process_group",
            lambda **kw: recorded.append(kw),
        )
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("LOCAL_RANK", "0")
        monkeypatch.setenv("WORLD_SIZE", "4")

        monkeypatch.delenv("NLOP_NCCL_TIMEOUT_SECONDS", raising=False)
        mod._init_distributed()
        assert recorded[-1]["backend"] == "nccl"
        assert recorded[-1]["timeout"] == datetime.timedelta(seconds=3600)

        monkeypatch.setenv("NLOP_NCCL_TIMEOUT_SECONDS", "7200")
        mod._init_distributed()
        assert recorded[-1]["timeout"] == datetime.timedelta(seconds=7200)

        monkeypatch.setenv("NLOP_NCCL_TIMEOUT_SECONDS", "15")
        mod._init_distributed()
        assert recorded[-1]["timeout"] == datetime.timedelta(seconds=60)

        monkeypatch.setenv("NLOP_NCCL_TIMEOUT_SECONDS", "not-an-int")
        with pytest.raises(ValueError, match="NLOP_NCCL_TIMEOUT_SECONDS"):
            mod._init_distributed()


def test_vllm_rust_client_retries_transient_broken_pipe_and_connection_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import http.client
    import io
    import socket
    import threading
    import urllib.error
    import urllib.request

    monkeypatch.setattr(vllm_rust_client.time, "sleep", lambda _s: None)

    # 1) Retries URLError(BrokenPipeError) twice and succeeds on 3rd attempt
    attempts = 0

    class _FakeResp:
        status = 200

        def read(self) -> bytes:
            return b'{"ok": true}'

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

    def _flaky_urlopen(_req: Any, timeout: float = 1.0) -> _FakeResp:
        nonlocal attempts
        del timeout
        attempts += 1
        if attempts <= 2:
            raise urllib.error.URLError(BrokenPipeError(32, "Broken pipe"))
        return _FakeResp()

    monkeypatch.setattr(urllib.request, "urlopen", _flaky_urlopen)
    status, body = vllm_rust_client._default_http_transport(
        "POST",
        "http://127.0.0.1:8000/v1/completions",
        {"Content-Type": "application/json"},
        b"{}",
        5.0,
    )
    assert (status, body) == (200, b'{"ok": true}')
    assert attempts == 3

    # 2) Retries RemoteDisconnected & ConnectionResetError, fails after exhausting max_retries
    attempts = 0

    def _always_reset(_req: Any, timeout: float = 1.0) -> Any:
        nonlocal attempts
        del timeout
        attempts += 1
        if attempts == 1:
            raise http.client.RemoteDisconnected("Remote end closed connection without response")
        raise ConnectionResetError(104, "Connection reset by peer")

    monkeypatch.setattr(urllib.request, "urlopen", _always_reset)
    with pytest.raises(VLLMRolloutError, match="Connection reset by peer"):
        vllm_rust_client._default_http_transport(
            "POST", "http://127.0.0.1:8000/v1/completions", {}, b"{}", 5.0
        )
    assert attempts == 4

    # 3) Non-retryable TimeoutError does NOT retry
    attempts = 0

    def _timeout_urlopen(_req: Any, timeout: float = 1.0) -> Any:
        nonlocal attempts
        del timeout
        attempts += 1
        raise TimeoutError("timed out")

    monkeypatch.setattr(urllib.request, "urlopen", _timeout_urlopen)
    with pytest.raises(VLLMRolloutError, match="timed out"):
        vllm_rust_client._default_http_transport(
            "POST", "http://127.0.0.1:8000/v1/completions", {}, b"{}", 5.0
        )
    assert attempts == 1

    # 4) HTTPError returns status/body immediately without retry
    attempts = 0

    def _http_err_urlopen(_req: Any, timeout: float = 1.0) -> Any:
        nonlocal attempts
        del timeout
        attempts += 1
        raise urllib.error.HTTPError(
            "http://127.0.0.1:8000/v1/completions",
            500,
            "Internal Server Error",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(b"boom"),
        )

    monkeypatch.setattr(urllib.request, "urlopen", _http_err_urlopen)
    assert vllm_rust_client._default_http_transport(
        "POST", "http://127.0.0.1:8000/v1/completions", {}, b"{}", 5.0
    ) == (500, b"boom")
    assert attempts == 1

    # 5) Live TCP loopback socket drop on 1st connection -> succeeds on 2nd connection
    monkeypatch.undo()
    srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv_sock.bind(("127.0.0.1", 0))
    srv_sock.listen(8)
    port = srv_sock.getsockname()[1]

    def _accept_once_drop_then_ok() -> None:
        conn1, _ = srv_sock.accept()
        conn1.close()  # abrupt close before response -> RemoteDisconnected / BrokenPipe
        conn2, _ = srv_sock.accept()
        conn2.recv(4096)
        resp_body = b'{"ok": "live"}'
        conn2.sendall(
            b"HTTP/1.1 200 OK\r\n"
            b"Content-Type: application/json\r\n"
            + f"Content-Length: {len(resp_body)}\r\nConnection: close\r\n\r\n".encode()
            + resp_body
        )
        conn2.close()

    t = threading.Thread(target=_accept_once_drop_then_ok, daemon=True)
    t.start()
    try:
        st_live, body_live = vllm_rust_client._default_http_transport(
            "POST",
            f"http://127.0.0.1:{port}/v1/completions",
            {"Content-Type": "application/json"},
            b'{"prompt": [1, 2]}',
            5.0,
        )
        assert (st_live, body_live) == (200, b'{"ok": "live"}')
    finally:
        t.join(timeout=2.0)
        srv_sock.close()


def test_fsdp_grpo_exception_cleanup_skips_destroy_process_group_and_avoids_allreduce_deadlock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    import torch.distributed as dist

    # 1) Verify step_pack _broadcast_object_from_rank0 runs immediately after `if rank == 0:`
    #    with NO intervening collective all_reduce that could deadlock on Rank-0 exception.
    src = Path(fsdp_grpo.__file__).read_text(encoding="utf-8")
    rollout_marker = "Compute CISPO denominators on Rank 0 before wave planning"
    bcast_marker = "step_pack = _broadcast_object_from_rank0(step_pack, rank=rank)"
    assert rollout_marker in src
    assert src.index(rollout_marker) < src.index(bcast_marker)
    between = src[src.index(rollout_marker) : src.index(bcast_marker)]
    assert "all_reduce_sum_fn=lambda vec: vec" in between

    # 2) On unhandled exception inside experiment(), destroy_process_group MUST NOT be called
    #    (while failure.json IS written on Rank 0); on clean exit, destroy_process_group IS called.
    destroy_calls = 0

    def _fake_destroy() -> None:
        nonlocal destroy_calls
        destroy_calls += 1

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "destroy_process_group", _fake_destroy)
    monkeypatch.setattr(
        fsdp_grpo,
        "_init_distributed",
        lambda: (0, 0, 2, torch.device("cpu"), None, True),
    )
    monkeypatch.setattr(
        fsdp_grpo,
        "_run_rank0_and_broadcast_error",
        lambda fn, **_kw: fn(),
    )
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda _s: None)

    out_fail = tmp_path / "out_fail"
    args_fail = fsdp_grpo.arguments(
        [
            "--model",
            "dummy-model",
            "--data-dir",
            str(tmp_path),
            "--output-dir",
            str(out_fail),
            "--steps",
            "1",
        ]
    )

    def _boom_curriculum(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("simulated rank-0 rollout failure")

    monkeypatch.setattr(fsdp_grpo, "load_train_curriculum", _boom_curriculum)
    with pytest.raises(RuntimeError, match="simulated rank-0 rollout failure"):
        fsdp_grpo.experiment(args_fail)

    assert destroy_calls == 0
    failure_doc = json.loads((out_fail / "failure.json").read_text(encoding="utf-8"))
    assert failure_doc["status"] == "failed"
    assert failure_doc["error_type"] == "RuntimeError"
    assert "simulated rank-0 rollout failure" in failure_doc["error"]

    # Clean completion path still calls destroy_process_group()
    out_ok = tmp_path / "out_ok"
    out_ok.mkdir(parents=True)
    # Verify AST of finally block requires completed_cleanly before dist.destroy_process_group()
    tree = ast.parse(src)
    found_guarded_destroy = False
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            test_src = ast.unparse(node.test)
            body_src = ast.unparse(node)
            if "completed_cleanly" in test_src and "destroy_process_group" in body_src:
                found_guarded_destroy = True
                break
    assert found_guarded_destroy is True


def test_fsdp_grpo_move2a_eff_max_response_and_move3c_prefetch_order() -> None:
    import ast
    from pathlib import Path

    src = Path(fsdp_grpo.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    exp_fn = funcs["experiment"]
    step_fn = funcs["_run_rank0_rollout_score_and_prefetch_step"]
    exp_src = ast.unparse(exp_fn)
    assert "resolve_eff_max_response_tokens(args)" in exp_src

    exp_enq_lines = [
        node.lineno
        for node in ast.walk(exp_fn)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "prefetcher.enqueue"
    ]
    assert len(exp_enq_lines) == 1

    acc_lines = []
    enq_lines = []
    for node in ast.walk(step_fn):
        if isinstance(node, ast.Call):
            fn_name = ast.unparse(node.func)
            if fn_name == "accumulate_cispo_resample_step":
                acc_lines.append(node.lineno)
            elif fn_name == "prefetcher.enqueue":
                enq_lines.append(node.lineno)
    assert len(acc_lines) == 1
    assert len(enq_lines) == 2
    assert min(enq_lines) < acc_lines[0] < max(enq_lines)
    assert "not prefetcher.has_inflight" in ast.unparse(step_fn)


def test_p0_2_and_p0_7_fsdp_grpo_metrics_z_pos_z_neg_and_checkpoint_path() -> None:
    import ast
    from pathlib import Path

    grpo_src = Path(fsdp_grpo.__file__).read_text(encoding="utf-8")
    tree = ast.parse(grpo_src)
    funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    exp_src = ast.unparse(funcs["experiment"])
    assert "'z_pos':" in exp_src and "'z_neg':" in exp_src

    loader_src = Path(fsdp_loader.__file__).read_text(encoding="utf-8")
    assert "'path': str(destination)" in loader_src or '"path": str(destination)' in loader_src
    assert 'atomic_write_json(output_dir / "checkpoint-latest.json", ckpt_meta)' in grpo_src
