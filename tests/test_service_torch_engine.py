"""CPU unit and real-autograd tests for ``nlop.service.torch_engine``."""

from __future__ import annotations

import base64
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"

from nlop.rl_lora.vllm_backend import encode_npy_bytes_u8  # noqa: E402
from nlop.rl_lora.vllm_train import dr_grpo_sequence_loss  # noqa: E402
from nlop.service import (  # noqa: E402
    AdamParams,
    CheckpointInfo,
    Datum,
    ForwardBackwardOutput,
    LoraConfig,
    ModelInput,
    ModelMetadata,
    OperatorServiceServer,
    OptimStepResponse,
    SampleResponse,
    SamplerMetadata,
    SamplingParams,
    ServerCapabilities,
    ServiceClient,
    ServiceError,
    TensorData,
    TrainingBackendEngine,
    service_cli,
)
from nlop.service.torch_engine import (  # noqa: E402
    CheckpointIntegrityError,
    ServiceUnavailableError,
    ServiceValidationError,
    TorchAdamParams,
    TorchDatum,
    TorchLoraConfig,
    TorchLoRAEngine,
    TorchModelInput,
    TorchSamplingParams,
    TorchTensorData,
    verify_checkpoint_directory,
)

# ---------------------------------------------------------------------------
# 1. Clean-interpreter pure-stdlib import boundary
# ---------------------------------------------------------------------------


def test_torch_engine_pure_stdlib_import_boundary():
    probe = (
        "import sys\n"
        "import nlop.service as svc\n"
        "import nlop.service.torch_engine as te\n"
        "assert svc.TorchLoRAEngine is te.TorchLoRAEngine\n"
        "eng = te.TorchLoRAEngine(device='cpu')\n"
        "assert isinstance(eng, svc.TrainingBackendEngine)\n"
        "caps = eng.capabilities()\n"
        "assert isinstance(caps, svc.ServerCapabilities)\n"
        "assert caps.engine_name == 'torch'\n"
        "assert caps.extra['checkpoint_format'] == 'safetensors'\n"
        "forbidden = {\n"
        "    'torch', 'transformers', 'peft', 'vllm', 'numpy',\n"
        "    'PIL', 'safetensors', 'wandb', 'scipy', 'pyarrow',\n"
        "}\n"
        "loaded = forbidden & set(sys.modules)\n"
        "assert not loaded, f'Unexpected heavy imports at module import time: {loaded}'\n"
        "print('STDLIB_OK')\n"
    )
    env = {**os.environ, "PYTHONPATH": str(SRC_ROOT)}
    out = subprocess.check_output([sys.executable, "-c", probe], env=env, text=True)
    assert out.strip().endswith("STDLIB_OK")


def test_torch_engine_isolated_clean_env_without_torch():
    probe = (
        "import importlib.util, sys\n"
        f"sys.path.insert(0, {str(SRC_ROOT)!r})\n"
        "for pkg in ('torch', 'transformers', 'peft', 'safetensors', 'numpy'):\n"
        "    assert importlib.util.find_spec(pkg) is None\n"
        "import nlop.service as svc\n"
        "import nlop.service.torch_engine as te\n"
        "assert svc.TorchLoRAEngine is te.TorchLoRAEngine\n"
        "eng = te.TorchLoRAEngine(device='cpu')\n"
        "caps = eng.capabilities()\n"
        "assert caps.extra['torch_available'] is False\n"
        "assert 'torch' not in sys.modules\n"
        "print('ISOLATED_OK')\n"
    )
    out = subprocess.check_output([sys.executable, "-I", "-S", "-c", probe], text=True)
    assert out.strip().endswith("ISOLATED_OK")


# ---------------------------------------------------------------------------
# Tiny 2-layer PyTorch LoRA model factory (CPU autograd in < 100ms)
# ---------------------------------------------------------------------------


def _make_tiny_lora_factory(
    *,
    vocab_size: int = 32,
    hidden_dim: int = 16,
    seed: int = 7,
    with_moe_router: bool = False,
    loop_passes: int = 1,
    use_checkpointing: bool = False,
    inject_nonzero_dropout: float = 0.0,
    family: str | None = None,
    record_inference_mode_flags: list[bool] | None = None,
):
    """Build an injectable ``model_factory(base_model, lora_config, device)``."""

    def factory(base_model: str, lora_config: TorchLoraConfig, device: str) -> Any:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torch.utils.checkpoint import checkpoint as ckpt_fn

        g = torch.Generator().manual_seed(seed)

        class Inkling2LoopTopKRouter(nn.Module):
            def __init__(self, d_model: int, num_experts: int = 6, top_k: int = 2):
                super().__init__()
                self.gate = nn.Linear(d_model, num_experts, bias=False)
                with torch.no_grad():
                    self.gate.weight.copy_(torch.randn(num_experts, d_model, generator=g) * 0.25)
                self.gate.weight.requires_grad_(False)
                self.top_k = top_k
                self.routed_scaling_factor = 1.0

            def forward(self, x: torch.Tensor):
                # x: [B*T, D]
                logits = self.gate(x)
                scores = torch.sigmoid(logits.float())
                topk_w, topk_idx = torch.topk(scores, k=self.top_k, dim=-1)
                topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)
                return logits, topk_w, topk_idx

        class TinyLoRALinear(nn.Module):
            def __init__(self, in_f: int, out_f: int, rank: int, alpha: float, dropout: float):
                super().__init__()
                self.base = nn.Linear(in_f, out_f, bias=False)
                with torch.no_grad():
                    self.base.weight.copy_(torch.randn(out_f, in_f, generator=g) * 0.15)
                self.base.weight.requires_grad_(False)
                self.lora_A = nn.Parameter(torch.randn(rank, in_f, generator=g) * 0.1)
                self.lora_B = nn.Parameter(torch.randn(out_f, rank, generator=g) * 0.05)
                self.lora_dropout = nn.Dropout(p=dropout)
                self.scaling = float(alpha) / float(rank)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                base_out = self.base(x)
                lora_in = self.lora_dropout(x)
                lora_out = F.linear(F.linear(lora_in, self.lora_A), self.lora_B) * self.scaling
                return base_out + lora_out

        class TinyCausalLM(nn.Module):
            def __init__(self):
                super().__init__()
                rank = lora_config.rank
                alpha = float(lora_config.alpha) if lora_config.alpha is not None else float(2 * rank)
                drop = inject_nonzero_dropout if inject_nonzero_dropout > 0.0 else lora_config.dropout
                self.embed = nn.Embedding(vocab_size, hidden_dim)
                with torch.no_grad():
                    self.embed.weight.copy_(torch.randn(vocab_size, hidden_dim, generator=g) * 0.2)
                self.embed.weight.requires_grad_(False)

                self.layer1 = TinyLoRALinear(hidden_dim, hidden_dim, rank, alpha, drop)
                self.layer2 = TinyLoRALinear(hidden_dim, hidden_dim, rank, alpha, drop)
                self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)
                with torch.no_grad():
                    self.lm_head.weight.copy_(torch.randn(vocab_size, hidden_dim, generator=g) * 0.2)
                self.lm_head.weight.requires_grad_(False)

                self.with_moe = with_moe_router
                self.loop_passes = loop_passes
                self.use_checkpointing = use_checkpointing
                self.poison_nan = False
                if with_moe_router:
                    self.router = Inkling2LoopTopKRouter(hidden_dim, num_experts=6, top_k=2)
                    self.expert_proj = nn.Parameter(
                        torch.randn(6, hidden_dim, hidden_dim, generator=g) * 0.05,
                        requires_grad=False,
                    )

            def _moe_block(self, h: torch.Tensor) -> torch.Tensor:
                bsz, seq, dim = h.shape
                flat = h.reshape(-1, dim)
                _logits, weights, indices = self.router(flat)
                # Weighted expert combination
                out = torch.zeros_like(flat)
                for slot_k in range(indices.shape[-1]):
                    e_idx = indices[:, slot_k]
                    w_k = weights[:, slot_k : slot_k + 1]
                    mats = self.expert_proj[e_idx]  # [N, D, D]
                    proj = torch.bmm(flat.unsqueeze(1), mats).squeeze(1)
                    out = out + w_k * proj
                return h + 0.1 * out.reshape(bsz, seq, dim)

            def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
                if record_inference_mode_flags is not None:
                    record_inference_mode_flags.append(bool(torch.is_inference_mode_enabled()))
                h = self.embed(input_ids)
                h = torch.tanh(self.layer1(h))
                if self.with_moe:
                    for _ in range(self.loop_passes):
                        if self.use_checkpointing and self.training:
                            h = ckpt_fn(self._moe_block, h, use_reentrant=False)
                        else:
                            h = self._moe_block(h)
                h = h + torch.tanh(self.layer2(h))
                logits = self.lm_head(h)
                if self.poison_nan:
                    logits = logits * float("nan")
                return type("Out", (), {"logits": logits})()

        class TinyTokenizer:
            def decode(self, ids):
                return " ".join(f"t{int(i)}" for i in ids)

        model = TinyCausalLM().to(device)
        out: dict[str, Any] = {
            "model": model,
            "tokenizer": TinyTokenizer(),
            "gradient_checkpointing": use_checkpointing,
        }
        if family is not None:
            out["family"] = family
        return out

    return factory


# ---------------------------------------------------------------------------
# 2. Real autograd SFT + torch.no_grad (never inference_mode) + dynamic LR
# ---------------------------------------------------------------------------


def test_sft_cross_entropy_loss_decreases_and_forward_uses_no_grad():
    inference_flags: list[bool] = []
    engine = TorchLoRAEngine(
        device="cpu",
        model_factory=_make_tiny_lora_factory(record_inference_mode_flags=inference_flags),
    )
    meta = engine.create_model(
        "m-sft",
        "tiny/causal-lm",
        TorchLoraConfig(rank=4, alpha=8, dropout=0.0),
        seed=42,
    )
    assert isinstance(meta, ModelMetadata)
    assert meta.model_id == "m-sft"
    assert meta.extra["trainable_parameters"] > 0

    datums = [
        TorchDatum(
            model_input=TorchModelInput.from_ints([1, 2, 3, 4, 5]),
            loss_fn_inputs={
                "target_tokens": TorchTensorData((2, 3, 4, 5, 6), dtype="int64"),
                "weights": TorchTensorData((0.0, 0.0, 1.0, 1.0, 1.0), dtype="float32"),
            },
        ),
        TorchDatum(
            model_input=TorchModelInput.from_ints([7, 8, 9, 10]),
            loss_fn_inputs={
                "target_tokens": TorchTensorData((-100, 9, 10, 11), dtype="int64"),
                "weights": TorchTensorData((1.0, 1.0, 1.0, 1.0), dtype="float32"),
            },
        ),
    ]

    # forward() runs under torch.no_grad(), NEVER torch.inference_mode()
    inference_flags.clear()
    eval_before = engine.forward("m-sft", datums, "cross_entropy")
    assert inference_flags and all(flag is False for flag in inference_flags)
    assert len(eval_before.loss_fn_outputs) == 2
    assert len(eval_before.loss_fn_outputs[0]["logprobs"].data) == 5

    # Verify forward_backward loss matches forward() before stepping
    fb0 = engine.forward_backward("m-sft", datums, "cross_entropy")
    assert math.isclose(fb0.metrics["loss"], eval_before.metrics["loss"], rel_tol=1e-6, abs_tol=1e-6)
    engine.optim_step("m-sft", TorchAdamParams(learning_rate=5e-2))

    for step_idx in range(14):
        lr = 5e-2 * (0.95**step_idx)
        engine.forward_backward("m-sft", datums, "cross_entropy")
        step_out = engine.optim_step(
            "m-sft",
            TorchAdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, weight_decay=0.0),
        )
        assert step_out.step == step_idx + 2
        assert step_out.weight_version == step_idx + 2
        assert math.isclose(step_out.metrics["learning_rate"], lr, rel_tol=1e-9)

    eval_after = engine.forward("m-sft", datums, "cross_entropy")
    assert eval_after.metrics["loss"] < eval_before.metrics["loss"] * 0.5
    engine.shutdown()


def test_dynamic_lr_schedule_and_zero_lr_step():
    import torch

    engine = TorchLoRAEngine(device="cpu", model_factory=_make_tiny_lora_factory())
    engine.create_model("m-lr", "tiny/lm", TorchLoraConfig(rank=4, alpha=8), seed=1)
    datum = TorchDatum(
        model_input=TorchModelInput.from_ints([1, 2, 3, 4]),
        loss_fn_inputs={
            "target_tokens": TorchTensorData((2, 3, 4, 5), dtype="int64"),
            "weights": TorchTensorData((0.0, 1.0, 1.0, 1.0), dtype="float32"),
        },
    )

    slot = engine._models["m-lr"]
    # Step 1: non-zero LR updates weights
    w_before = [p.detach().clone() for _, p in slot.trainable_params]
    engine.forward_backward("m-lr", [datum], "cross_entropy")
    r1 = engine.optim_step("m-lr", TorchAdamParams(learning_rate=2e-2, beta1=0.85, beta2=0.98))
    assert r1.step == 1
    assert slot.optimizer.param_groups[0]["lr"] == 2e-2
    assert slot.optimizer.param_groups[0]["betas"] == (0.85, 0.98)
    assert any(
        not torch.equal(a, b.detach()) for a, (_, b) in zip(w_before, slot.trainable_params, strict=True)
    )

    # Step 2: lr=0.0 with weight_decay=0.0 keeps weights bit-exact unchanged
    w_mid = [p.detach().clone() for _, p in slot.trainable_params]
    engine.forward_backward("m-lr", [datum], "cross_entropy")
    r2 = engine.optim_step("m-lr", TorchAdamParams(learning_rate=0.0, weight_decay=0.0))
    assert r2.step == 2
    assert slot.optimizer.param_groups[0]["lr"] == 0.0
    for a, (_, b) in zip(w_mid, slot.trainable_params, strict=True):
        assert torch.equal(a, b.detach())
        assert b.grad is None

    engine.shutdown()


# ---------------------------------------------------------------------------
# 3. All RL objectives (importance_sampling, ppo, dr_grpo, cispo) & DPO
# ---------------------------------------------------------------------------


def test_rl_losses_autograd_and_dr_grpo_exact_parity():
    import torch

    engine = TorchLoRAEngine(device="cpu", model_factory=_make_tiny_lora_factory(seed=11))
    engine.create_model("m-rl", "tiny/lm", TorchLoraConfig(rank=4, alpha=8), seed=11)

    seq_in = [2, 5, 8, 11, 14]
    seq_tgt = [5, 8, 11, 14, 17]
    weights = [0.0, 0.0, 1.0, 1.0, 1.0]

    # Probe current logprobs for realistic on/off-policy ratios
    probe = engine.forward(
        "m-rl",
        [
            TorchDatum(
                model_input=TorchModelInput.from_ints(seq_in),
                loss_fn_inputs={
                    "target_tokens": TorchTensorData(tuple(seq_tgt), dtype="int64"),
                    "weights": TorchTensorData(tuple(weights), dtype="float32"),
                },
            )
        ],
        "cross_entropy",
    )
    cur_lps = list(probe.loss_fn_outputs[0]["logprobs"].data)
    beh_lps = [lp - 0.15 for lp in cur_lps]
    old_lps = [lp - 0.05 for lp in cur_lps]
    ref_lps = [lp - 0.10 for lp in cur_lps]
    adv = [0.0, 0.0, 1.25, 1.25, 1.25]

    rl_datum = TorchDatum(
        model_input=TorchModelInput.from_ints(seq_in),
        loss_fn_inputs={
            "target_tokens": TorchTensorData(tuple(seq_tgt), dtype="int64"),
            "weights": TorchTensorData(tuple(weights), dtype="float32"),
            "logprobs": TorchTensorData(tuple(beh_lps), dtype="float32"),
            "learner_old_logprobs": TorchTensorData(tuple(old_lps), dtype="float32"),
            "ref_logprobs": TorchTensorData(tuple(ref_lps), dtype="float32"),
            "advantages": TorchTensorData(tuple(adv), dtype="float32"),
        },
    )

    slot = engine._models["m-rl"]

    # Check exact numerical parity of dr_grpo with nlop.rl_lora.vllm_train.dr_grpo_sequence_loss
    dr_out = engine.forward_backward(
        "m-rl",
        [rl_datum],
        "dr_grpo",
        loss_fn_config={
            "clip_epsilon": 0.2,
            "tis_cap": 2.0,
            "tis_mode": "clipped",
            "kl_coef": 0.05,
            "token_norm": "fixed_budget",
            "max_tokens": 16,
            "batch_denom": 4,
        },
    )
    ref_loss, _ref_metrics = dr_grpo_sequence_loss(
        new_logprobs_temp=torch.tensor(cur_lps[2:], dtype=torch.float32),
        learner_old_logprobs_temp=torch.tensor(old_lps[2:], dtype=torch.float32),
        behavior_logprobs=torch.tensor(beh_lps[2:], dtype=torch.float32),
        new_logprobs_t1=torch.tensor(cur_lps[2:], dtype=torch.float32),
        ref_logprobs_t1=torch.tensor(ref_lps[2:], dtype=torch.float32),
        advantage=1.25,
        kl_coef=0.05,
        clip_epsilon=0.2,
        tis_cap=2.0,
        tis_mode="clipped",
        token_norm="fixed_budget",
        max_tokens=16,
        batch_denom=4,
    )
    assert math.isclose(dr_out.metrics["loss"], float(ref_loss.item()), rel_tol=1e-5, abs_tol=1e-6)
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0.0 for _, p in slot.trainable_params)
    slot.optimizer.zero_grad(set_to_none=True)

    # Check importance_sampling, ppo, cispo all produce finite non-zero gradients
    for loss_name, cfg in (
        ("importance_sampling", {"tis_cap": 2.0, "kl_coef": 0.02}),
        ("ppo", {"clip_epsilon": 0.2, "tis_cap": 2.0, "tis_mode": "clipped", "kl_coef": 0.02}),
        ("cispo", {"clip_low_threshold": 0.8, "clip_high_threshold": 1.2}),
    ):
        out = engine.forward_backward("m-rl", [rl_datum], loss_name, loss_fn_config=cfg)
        assert math.isfinite(out.metrics["loss"])
        assert any(
            p.grad is not None and float(p.grad.abs().sum()) > 0.0 for _, p in slot.trainable_params
        ), f"Expected non-zero grads for {loss_name}"
        slot.optimizer.zero_grad(set_to_none=True)

    # Verify CISPO preserves non-zero grad even when ratio > clip_high (unlike PPO zero-grad clip)
    extreme_old = [lp - 1.5 for lp in cur_lps]  # exp(+1.5) = 4.48 >> 1.2
    extreme_datum = TorchDatum(
        model_input=TorchModelInput.from_ints(seq_in),
        loss_fn_inputs={
            "target_tokens": TorchTensorData(tuple(seq_tgt), dtype="int64"),
            "weights": TorchTensorData(tuple(weights), dtype="float32"),
            "logprobs": TorchTensorData(tuple(extreme_old), dtype="float32"),
            "advantages": TorchTensorData(tuple(adv), dtype="float32"),
        },
    )
    engine.forward_backward("m-rl", [extreme_datum], "ppo", loss_fn_config={"clip_epsilon": 0.2})
    ppo_grad_sum = sum(float(p.grad.abs().sum()) for _, p in slot.trainable_params if p.grad is not None)
    slot.optimizer.zero_grad(set_to_none=True)
    assert ppo_grad_sum == 0.0

    engine.forward_backward(
        "m-rl",
        [extreme_datum],
        "cispo",
        loss_fn_config={"clip_low_threshold": 0.8, "clip_high_threshold": 1.2},
    )
    cispo_grad_sum = sum(float(p.grad.abs().sum()) for _, p in slot.trainable_params if p.grad is not None)
    assert cispo_grad_sum > 0.0

    engine.shutdown()


def test_dpo_preference_loss_and_margin_increase():
    engine = TorchLoRAEngine(device="cpu", model_factory=_make_tiny_lora_factory(seed=19))
    engine.create_model("m-dpo", "tiny/lm", TorchLoraConfig(rank=4, alpha=8), seed=19)

    chosen = TorchDatum(
        model_input=TorchModelInput.from_ints([1, 2, 3, 4]),
        loss_fn_inputs={
            "target_tokens": TorchTensorData((2, 3, 4, 10), dtype="int64"),
            "weights": TorchTensorData((0.0, 0.0, 1.0, 1.0), dtype="float32"),
            "ref_logprobs": TorchTensorData((0.0, 0.0, -3.5, -3.5), dtype="float32"),
        },
    )
    rejected = TorchDatum(
        model_input=TorchModelInput.from_ints([1, 2, 3, 4]),
        loss_fn_inputs={
            "target_tokens": TorchTensorData((2, 3, 4, 20), dtype="int64"),
            "weights": TorchTensorData((0.0, 0.0, 1.0, 1.0), dtype="float32"),
            "ref_logprobs": TorchTensorData((0.0, 0.0, -3.5, -3.5), dtype="float32"),
        },
    )

    with pytest.raises(ServiceValidationError, match="even number"):
        engine.forward("m-dpo", [chosen], "dpo")

    before = engine.forward("m-dpo", [chosen, rejected], "dpo", loss_fn_config={"beta": 0.2})
    for _ in range(10):
        engine.forward_backward("m-dpo", [chosen, rejected], "dpo", loss_fn_config={"beta": 0.2})
        engine.optim_step("m-dpo", TorchAdamParams(learning_rate=5e-2))
    after = engine.forward("m-dpo", [chosen, rejected], "dpo", loss_fn_config={"beta": 0.2})

    assert after.metrics["loss"] < before.metrics["loss"]
    assert after.metrics["reward_margin_mean"] > before.metrics["reward_margin_mean"]
    assert after.metrics["accuracy"] == 1.0
    engine.shutdown()


# ---------------------------------------------------------------------------
# 4. Transactional non-finite loss / grad fail-closed (no grad corruption!)
# ---------------------------------------------------------------------------


def test_transactional_nonfinite_loss_and_grad_fail_closed():
    import torch

    engine = TorchLoRAEngine(device="cpu", model_factory=_make_tiny_lora_factory(seed=23))
    engine.create_model("m-safe", "tiny/lm", TorchLoraConfig(rank=4, alpha=8), seed=23)
    slot = engine._models["m-safe"]

    good_datum = TorchDatum(
        model_input=TorchModelInput.from_ints([1, 2, 3, 4]),
        loss_fn_inputs={
            "target_tokens": TorchTensorData((2, 3, 4, 5), dtype="int64"),
            "weights": TorchTensorData((0.0, 1.0, 1.0, 1.0), dtype="float32"),
        },
    )

    # First valid accumulation establishes known gradients
    engine.forward_backward("m-safe", [good_datum], "cross_entropy")
    saved_snapshot = {name: p.grad.detach().clone() for name, p in slot.trainable_params}
    assert all(g is not None for g in saved_snapshot.values())

    # Failure case 1: overflowing importance ratio on second microbatch of a 2-datum call
    bad_overflow_datum = TorchDatum(
        model_input=TorchModelInput.from_ints([1, 2, 3, 4]),
        loss_fn_inputs={
            "target_tokens": TorchTensorData((2, 3, 4, 5), dtype="int64"),
            "weights": TorchTensorData((0.0, 1.0, 1.0, 1.0), dtype="float32"),
            "logprobs": TorchTensorData((0.0, -500.0, -500.0, -500.0), dtype="float32"),
            "advantages": TorchTensorData((0.0, 1.0, 1.0, 1.0), dtype="float32"),
        },
    )
    good_rl_datum = TorchDatum(
        model_input=TorchModelInput.from_ints([1, 2, 3, 4]),
        loss_fn_inputs={
            "target_tokens": TorchTensorData((2, 3, 4, 5), dtype="int64"),
            "weights": TorchTensorData((0.0, 1.0, 1.0, 1.0), dtype="float32"),
            "logprobs": TorchTensorData((0.0, -3.0, -3.0, -3.0), dtype="float32"),
            "advantages": TorchTensorData((0.0, 1.0, 1.0, 1.0), dtype="float32"),
        },
    )
    with pytest.raises(ServiceValidationError, match="overflowed"):
        engine.forward_backward("m-safe", [good_rl_datum, bad_overflow_datum], "importance_sampling")

    # Accumulated gradients MUST be bit-exact untouched!
    for name, p in slot.trainable_params:
        assert p.grad is not None
        assert torch.equal(p.grad, saved_snapshot[name])

    # Failure case 2: NaN logits during forward
    slot.model.poison_nan = True
    try:
        with pytest.raises(ServiceValidationError, match="non-finite logits"):
            engine.forward_backward("m-safe", [good_datum], "cross_entropy")
    finally:
        slot.model.poison_nan = False

    for name, p in slot.trainable_params:
        assert torch.equal(p.grad, saved_snapshot[name])

    # Failure case 3: non-finite gradient injected via backward hook
    first_param = slot.trainable_params[0][1]
    hook = first_param.register_hook(lambda g: torch.full_like(g, float("nan")))
    try:
        with pytest.raises(ServiceValidationError, match="Non-finite gradient"):
            engine.forward_backward("m-safe", [good_datum], "cross_entropy")
    finally:
        hook.remove()

    for name, p in slot.trainable_params:
        assert torch.equal(p.grad, saved_snapshot[name])

    # optim_step still succeeds cleanly on the uncorrupted accumulated grads
    res = engine.optim_step("m-safe", TorchAdamParams(learning_rate=1e-3))
    assert res.step == 1

    # Poisoned grad directly before optim_step -> fails closed without stepping
    first_param.grad = torch.full_like(first_param, float("inf"))
    with pytest.raises(ServiceValidationError, match="non-finite gradient"):
        engine.optim_step("m-safe", TorchAdamParams(learning_rate=1e-3))
    assert slot.step == 1
    assert slot.weight_version == 1

    engine.shutdown()


# ---------------------------------------------------------------------------
# 5. CheckpointSafeR3 replay, looped checkpointed backward & zero-dropout guard
# ---------------------------------------------------------------------------


def test_r3_dropout_guard_and_record_replay_with_checkpointed_loop(tmp_path: Path):
    # Non-zero dropout rejected in config when r3_mode == 'replay'
    engine_bad = TorchLoRAEngine(
        device="cpu",
        model_factory=_make_tiny_lora_factory(with_moe_router=True),
    )
    with pytest.raises(ServiceValidationError, match="dropout must be 0.0"):
        engine_bad.create_model(
            "m-drop1",
            "tiny/moe",
            TorchLoraConfig(rank=4, alpha=8, dropout=0.1),
            r3_mode="replay",
        )

    # Non-zero nn.Dropout module named lora_dropout rejected via assert_zero_lora_dropout
    engine_bad2 = TorchLoRAEngine(
        device="cpu",
        model_factory=_make_tiny_lora_factory(with_moe_router=True, inject_nonzero_dropout=0.2),
    )
    with pytest.raises(RuntimeError, match="zero LoRA dropout"):
        engine_bad2.create_model(
            "m-drop2",
            "tiny/moe",
            TorchLoraConfig(rank=4, alpha=8, dropout=0.0),
            r3_mode="replay",
        )

    # Full looped MoE (2 passes) + non-reentrant gradient checkpointing + R3 record -> replay
    factory = _make_tiny_lora_factory(
        seed=31,
        with_moe_router=True,
        loop_passes=2,
        use_checkpointing=True,
    )
    engine = TorchLoRAEngine(device="cpu", model_factory=factory)
    engine.create_model(
        "m-moe",
        "tiny/moe",
        TorchLoraConfig(rank=4, alpha=8, dropout=0.0),
        r3_mode="replay",
        seed=31,
    )
    assert engine._models["m-moe"].r3 is not None
    assert engine._models["m-moe"].r3.router_count == 1

    # Export exact model weights to sampler so rollout and learner weights match
    exp_dir = tmp_path / "moe-v0"
    engine.export_sampler_weights("m-moe", "v0", exp_dir)
    engine.create_sampler("s-moe", "tiny/moe", adapter_dir=exp_dir)
    prompt = TorchModelInput.from_ints([1, 2, 3])
    sampled = engine.sample(
        "s-moe",
        prompt,
        num_samples=2,
        sampling_params=TorchSamplingParams(
            max_tokens=4,
            temperature=0.8,
            seed=99,
            logprobs=True,
            return_routed_experts=True,
        ),
    )
    seq = sampled.sequences[0]
    assert seq.routed_experts is not None
    # Shape: (T_prompt + T_gen - 1, V=2 passes, topk=2) = (6, 2, 2)
    assert seq.routed_experts.shape == (6, 2, 2)
    assert seq.routed_experts.dtype == "uint8"

    def _seq_to_datum(s_item, adv_val: float) -> TorchDatum:
        full_in = list(prompt.to_ints()) + list(s_item.tokens[:-1])
        full_tgt = list(prompt.to_ints()[1:]) + list(s_item.tokens)
        mask = [0.0, 0.0] + [1.0] * len(s_item.tokens)
        beh_lps = [0.0, 0.0] + list(s_item.logprobs or ())
        adv = [0.0, 0.0] + [adv_val] * len(s_item.tokens)
        return TorchDatum(
            model_input=TorchModelInput.from_ints(full_in),
            loss_fn_inputs={
                "target_tokens": TorchTensorData(tuple(full_tgt), dtype="int64"),
                "weights": TorchTensorData(tuple(mask), dtype="float32"),
                "logprobs": TorchTensorData(tuple(beh_lps), dtype="float32"),
                "ref_logprobs": TorchTensorData(tuple(beh_lps), dtype="float32"),
                "advantages": TorchTensorData(tuple(adv), dtype="float32"),
                "routed_experts": s_item.routed_experts,
            },
        )

    datum0 = _seq_to_datum(sampled.sequences[0], 1.0)
    datum1 = _seq_to_datum(sampled.sequences[1], -1.0)

    # 1. Dr. GRPO with R3 replay under 2-pass non-reentrant gradient checkpointing
    fb = engine.forward_backward("m-moe", [datum0], "dr_grpo")
    assert fb.metrics["r3_total_slots"] == 12.0  # 6 tokens * 2 passes
    assert fb.metrics["r3_flips_observed"] == 0.0
    engine.optim_step("m-moe", TorchAdamParams(learning_rate=1e-2))

    # 2. DPO with R3 replay (exercises two-step R3-safe backward without interleaving stacks)
    dpo_fb = engine.forward_backward("m-moe", [datum0, datum1], "dpo", loss_fn_config={"beta": 0.1})
    assert math.isfinite(dpo_fb.metrics["loss"])
    engine.optim_step("m-moe", TorchAdamParams(learning_rate=1e-2))

    engine.shutdown()


# ---------------------------------------------------------------------------
# 6. Zero-pickle safetensors save_state / load_state + tamper rejection
# ---------------------------------------------------------------------------


def test_save_load_state_zero_pickle_bit_exact_and_tamper_rejected(tmp_path: Path, monkeypatch):
    import safetensors.torch as st_torch
    import torch

    factory = _make_tiny_lora_factory(seed=55)
    engine = TorchLoRAEngine(device="cpu", model_factory=factory)
    engine.create_model("m-orig", "tiny/lm", TorchLoraConfig(rank=4, alpha=8), seed=55)

    d1 = TorchDatum(
        model_input=TorchModelInput.from_ints([1, 2, 3, 4, 5]),
        loss_fn_inputs={
            "target_tokens": TorchTensorData((2, 3, 4, 5, 6), dtype="int64"),
            "weights": TorchTensorData((0.0, 0.0, 1.0, 1.0, 1.0), dtype="float32"),
        },
    )
    d2 = TorchDatum(
        model_input=TorchModelInput.from_ints([4, 5, 6, 7]),
        loss_fn_inputs={
            "target_tokens": TorchTensorData((5, 6, 7, 8), dtype="int64"),
            "weights": TorchTensorData((0.0, 1.0, 1.0, 1.0), dtype="float32"),
        },
    )

    # Advance 2 steps so AdamW exp_avg and exp_avg_sq are populated
    for lr in (3e-2, 2e-2):
        engine.forward_backward("m-orig", [d1], "cross_entropy")
        engine.optim_step("m-orig", TorchAdamParams(learning_rate=lr, weight_decay=1e-2))

    # Forbid torch.save and torch.load to prove ZERO pickle usage anywhere!
    def _forbid_torch_pickle(*_a, **_kw):
        raise AssertionError("torch.save / torch.load must NEVER be called (zero-pickle invariant)")

    monkeypatch.setattr(torch, "save", _forbid_torch_pickle)
    monkeypatch.setattr(torch, "load", _forbid_torch_pickle)

    ckpt_dir = tmp_path / "state-step-2"
    saved = engine.save_state("m-orig", "step-2", ckpt_dir)
    assert saved["step"] == 2
    assert saved["weight_version"] == 2
    assert saved["checkpoint_format"] == "safetensors"

    # Verify ZERO .pt or .pkl files exist anywhere under ckpt_dir
    all_rel = sorted(p.relative_to(ckpt_dir).as_posix() for p in ckpt_dir.rglob("*") if p.is_file())
    assert not any(rel.endswith((".pt", ".pth", ".pkl", ".pickle")) for rel in all_rel)
    assert set(all_rel) == {
        "adapter/adapter_config.json",
        "adapter/adapter_model.safetensors",
        "manifest.json",
        "optimizer.safetensors",
        "rng.json",
        "state.json",
    }

    # Branch B: create fresh model with different init seed and load full state
    engine.create_model("m-resumed", "tiny/lm", TorchLoraConfig(rank=4, alpha=8), seed=999)
    loaded = engine.load_state(
        "m-resumed",
        ckpt_dir,
        manifest={"manifest_sha256": saved["manifest_sha256"]},
        load_optimizer=True,
    )
    assert isinstance(loaded, ModelMetadata)
    assert loaded.step == 2
    assert loaded.weight_version == 2

    # Run 3 identical steps on both branches -> BIT-EXACT weights, losses, and optimizer moments!
    for lr in (1.5e-2, 1e-2, 5e-3):
        fb_a = engine.forward_backward("m-orig", [d1, d2], "cross_entropy")
        fb_b = engine.forward_backward("m-resumed", [d1, d2], "cross_entropy")
        assert fb_a.metrics["loss"] == fb_b.metrics["loss"]
        engine.optim_step("m-orig", TorchAdamParams(learning_rate=lr, weight_decay=1e-2))
        engine.optim_step("m-resumed", TorchAdamParams(learning_rate=lr, weight_decay=1e-2))

    slot_a = engine._models["m-orig"]
    slot_b = engine._models["m-resumed"]
    for (_, pa), (_, pb) in zip(slot_a.trainable_params, slot_b.trainable_params, strict=True):
        assert torch.equal(pa.detach(), pb.detach())

    # Weights-only load (load_optimizer=False) resets optimizer while preserving saved step
    engine.create_model("m-warm", "tiny/lm", TorchLoraConfig(rank=4, alpha=8), seed=123)
    warm = engine.load_state("m-warm", ckpt_dir, load_optimizer=False)
    assert isinstance(warm, ModelMetadata)
    assert warm.step == 2
    assert len(engine._models["m-warm"].optimizer.state) == 0

    # Base model mismatch rejected before deserializing tensors
    engine.create_model("m-other-base", "tiny/other-lm", TorchLoraConfig(rank=4, alpha=8), seed=123)
    with pytest.raises(CheckpointIntegrityError, match="base_model"):
        engine.load_state("m-other-base", ckpt_dir, load_optimizer=False)

    # Sampler export directory rejected by load_state (expected_kind="state")
    sampler_exp_dir = tmp_path / "sampler-only-exp"
    engine.export_sampler_weights("m-orig", "v-only", sampler_exp_dir)
    with pytest.raises(CheckpointIntegrityError, match="kind"):
        engine.load_state("m-warm", sampler_exp_dir, load_optimizer=False)

    # --- Tamper rejection BEFORE safetensors.torch.load (and torch.load) ---
    load_calls = 0
    real_st_load = st_torch.load

    def _spy_st_load(*args, **kwargs):
        nonlocal load_calls
        load_calls += 1
        return real_st_load(*args, **kwargs)

    monkeypatch.setattr(st_torch, "load", _spy_st_load)

    # Snapshot live weights before tampered load attempt
    pre_tamper_weights = [p.detach().clone() for _, p in slot_b.trainable_params]
    pre_tamper_step = slot_b.step

    # Flip 1 byte in optimizer.safetensors (keep matching directory basename for checkpoint_id)
    tampered_dir = tmp_path / "tampered" / ckpt_dir.name
    tampered_dir.mkdir(parents=True)
    for rel in all_rel:
        dst = tampered_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((ckpt_dir / rel).read_bytes())
    opt_path = tampered_dir / "optimizer.safetensors"
    raw = bytearray(opt_path.read_bytes())
    raw[-1] ^= 0x01
    opt_path.write_bytes(bytes(raw))

    with pytest.raises(CheckpointIntegrityError, match="SHA-256"):
        engine.load_state("m-resumed", tampered_dir, load_optimizer=True)
    assert load_calls == 0  # Rejected strictly BEFORE safetensors deserialization!
    assert slot_b.step == pre_tamper_step
    for orig_w, (_, cur_p) in zip(pre_tamper_weights, slot_b.trainable_params, strict=True):
        assert torch.equal(orig_w, cur_p.detach())

    # Mismatched directory basename vs manifest checkpoint_id rejected before load
    renamed_dir = tmp_path / "renamed-ckpt-dir"
    renamed_dir.mkdir()
    for rel in all_rel:
        dst = renamed_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((ckpt_dir / rel).read_bytes())
    with pytest.raises(CheckpointIntegrityError, match="checkpoint_id"):
        engine.load_state("m-resumed", renamed_dir, load_optimizer=True)
    assert load_calls == 0

    # Unexpected extra file rejected before load
    extra_dir = tmp_path / "extra" / ckpt_dir.name
    extra_dir.mkdir(parents=True)
    for rel in all_rel:
        dst = extra_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((ckpt_dir / rel).read_bytes())
    (extra_dir / "rogue.txt").write_text("sneaky", encoding="utf-8")
    with pytest.raises(CheckpointIntegrityError, match="unexpected extra files"):
        engine.load_state("m-resumed", extra_dir, load_optimizer=True)
    assert load_calls == 0

    # Symlink rejected before load
    sym_dir = tmp_path / "state-symlink"
    sym_dir.symlink_to(ckpt_dir)
    with pytest.raises(CheckpointIntegrityError, match="symlink"):
        engine.load_state("m-resumed", sym_dir, load_optimizer=True)
    assert load_calls == 0

    # Path traversal inside manifest.json rejected (manifest_sha256 recalculated cleanly)
    from nlop.service.protocol import canonical_digest

    trav_dir = tmp_path / "trav" / ckpt_dir.name
    trav_dir.mkdir(parents=True)
    bad_manifest = json.loads((ckpt_dir / "manifest.json").read_text(encoding="utf-8"))
    bad_manifest["files"]["../escape.json"] = "0" * 64
    bad_manifest.pop("manifest_sha256", None)
    bad_manifest["manifest_sha256"] = canonical_digest(bad_manifest)
    (trav_dir / "manifest.json").write_text(json.dumps(bad_manifest), encoding="utf-8")
    with pytest.raises(CheckpointIntegrityError, match="Unsafe checkpoint relative path"):
        verify_checkpoint_directory(trav_dir)

    engine.shutdown()


# ---------------------------------------------------------------------------
# 7. export_sampler_weights + verified adapter-vllm + sample + compute_logprobs
# ---------------------------------------------------------------------------


def test_export_sampler_weights_sample_compute_logprobs_and_cleanup(tmp_path: Path):
    inference_flags: list[bool] = []
    engine = TorchLoRAEngine(
        device="cpu",
        model_factory=_make_tiny_lora_factory(
            seed=77,
            family="qwen3_5",
            record_inference_mode_flags=inference_flags,
        ),
    )
    engine.create_model("m-exp", "tiny/qwen", TorchLoraConfig(rank=4, alpha=8), seed=77)
    datum = TorchDatum(
        model_input=TorchModelInput.from_ints([1, 2, 3, 4]),
        loss_fn_inputs={
            "target_tokens": TorchTensorData((2, 3, 4, 5), dtype="int64"),
            "weights": TorchTensorData((0.0, 1.0, 1.0, 1.0), dtype="float32"),
        },
    )
    engine.forward_backward("m-exp", [datum], "cross_entropy")
    engine.optim_step("m-exp", TorchAdamParams(learning_rate=5e-2))

    export_dir = tmp_path / "sampler-v1"
    exported = engine.export_sampler_weights("m-exp", "v1", export_dir)
    assert exported["vllm_exported"] is True
    assert Path(exported["vllm_adapter_dir"]).is_dir()
    assert (Path(exported["vllm_adapter_dir"]) / "remap_manifest.json").is_file()
    assert len(engine.list_sampler_snapshots()) == 1

    # Tampered export is rejected by create_sampler BEFORE loading
    bad_export = tmp_path / "bad" / export_dir.name
    bad_export.mkdir(parents=True)
    for p in export_dir.rglob("*"):
        if p.is_file():
            rel = p.relative_to(export_dir)
            (bad_export / rel).parent.mkdir(parents=True, exist_ok=True)
            (bad_export / rel).write_bytes(p.read_bytes())
    wfile = bad_export / "adapter" / "adapter_model.safetensors"
    b = bytearray(wfile.read_bytes())
    b[0] ^= 0xFF
    wfile.write_bytes(bytes(b))
    with pytest.raises(CheckpointIntegrityError, match="SHA-256"):
        engine.create_sampler("s-bad", "tiny/qwen", adapter_dir=bad_export)

    # Valid sampler matches trained model logprobs bit-exactly
    smeta = engine.create_sampler(
        "s-v1",
        "tiny/qwen",
        adapter_dir=export_dir,
        manifest={"manifest_sha256": exported["manifest_sha256"]},
    )
    assert isinstance(smeta, SamplerMetadata)
    assert smeta.extra["mode"] == "colocated"

    inference_flags.clear()
    lps = engine.compute_logprobs("s-v1", TorchModelInput.from_ints([1, 2, 3, 4]))
    assert inference_flags and all(flag is False for flag in inference_flags)
    assert len(lps) == 4
    assert lps[0] is None
    assert all(isinstance(v, float) and math.isfinite(v) and v <= 0.0 for v in lps[1:])

    # Verify trained model forward logprobs match sampler compute_logprobs on shifted targets
    fwd_check = engine.forward(
        "m-exp",
        [
            TorchDatum(
                model_input=TorchModelInput.from_ints([1, 2, 3]),
                loss_fn_inputs={
                    "target_tokens": TorchTensorData((2, 3, 4), dtype="int64"),
                    "weights": TorchTensorData((1.0, 1.0, 1.0), dtype="float32"),
                },
            )
        ],
        "cross_entropy",
    )
    for lp_s, lp_m in zip(lps[1:], fwd_check.loss_fn_outputs[0]["logprobs"].data, strict=True):
        assert math.isclose(lp_s, lp_m, rel_tol=1e-6, abs_tol=1e-6)

    # Deterministic seeded sampling + include_prompt_logprobs + top_k/top_p + stop_token_ids
    inference_flags.clear()
    sp = TorchSamplingParams(max_tokens=6, temperature=0.9, top_p=0.9, top_k=8, seed=42, logprobs=True)
    out1 = engine.sample("s-v1", TorchModelInput.from_ints([1, 2, 3]), num_samples=2, sampling_params=sp, include_prompt_logprobs=True)
    out2 = engine.sample("s-v1", TorchModelInput.from_ints([1, 2, 3]), num_samples=2, sampling_params=sp, include_prompt_logprobs=True)
    assert inference_flags and all(flag is False for flag in inference_flags)
    assert len(out1.sequences) == 2
    assert out1.sequences[0].tokens == out2.sequences[0].tokens
    assert out1.sequences[0].logprobs == out2.sequences[0].logprobs
    assert out1.sequences[1].tokens == out2.sequences[1].tokens
    assert out1.prompt_logprobs is not None and out1.prompt_logprobs[0] is None

    # Greedy (temperature=0.0) and stop_token_ids
    greedy = engine.sample(
        "s-v1",
        TorchModelInput.from_ints([1, 2, 3]),
        num_samples=1,
        sampling_params=TorchSamplingParams(max_tokens=4, temperature=0.0, logprobs=True),
    )
    first_tok = greedy.sequences[0].tokens[0]
    stopped = engine.sample(
        "s-v1",
        TorchModelInput.from_ints([1, 2, 3]),
        num_samples=1,
        sampling_params=TorchSamplingParams(
            max_tokens=4, temperature=0.0, stop_token_ids=(first_tok,), logprobs=True
        ),
    )
    assert stopped.sequences[0].tokens == (first_tok,)
    assert stopped.sequences[0].stop_reason == "stop"

    # close_model / close_sampler / shutdown cleanup
    engine.close_model("m-exp")
    with pytest.raises(KeyError, match="Unknown model_id"):
        engine.forward("m-exp", [datum], "cross_entropy")

    engine.close_sampler("s-v1")
    with pytest.raises(KeyError, match="Unknown sampler_id"):
        engine.compute_logprobs("s-v1", [1, 2])

    engine.shutdown()
    with pytest.raises(ServiceUnavailableError, match="shut down"):
        engine.create_model("m-after", "tiny/qwen", TorchLoraConfig(rank=4))


# ---------------------------------------------------------------------------
# 8. External loopback vLLM worker sampler + secret redaction
# ---------------------------------------------------------------------------


def test_external_loopback_vllm_sampler_and_secret_redaction(tmp_path: Path):
    calls: list[tuple[str, str, dict[str, Any]]] = []
    routed_b64 = base64.b64encode(encode_npy_bytes_u8([[[1, 2]], [[0, 3]]])).decode("ascii")

    def _mock_transport(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float):
        parsed = json.loads(body.decode("utf-8")) if body else {}
        calls.append((method, url, parsed))
        if url.endswith("/v1/load_lora_adapter"):
            return 200, b'{"status":"ok"}'
        if url.endswith("/v1/completions"):
            if parsed.get("max_tokens") == 0:
                return 200, json.dumps(
                    {"choices": [{"logprobs": {"token_logprobs": [None, -0.5, -0.25]}}]}
                ).encode("utf-8")
            return 200, json.dumps(
                {
                    "choices": [
                        {
                            "token_ids": [9, 10],
                            "text": "ok",
                            "finish_reason": "stop",
                            "logprobs": {"token_logprobs": [-0.3, -0.4]},
                            "routed_experts": routed_b64,
                        }
                    ]
                }
            ).encode("utf-8")
        return 500, b"boom secret-vllm-token-xyz"

    engine = TorchLoRAEngine(
        device="cpu",
        model_factory=_make_tiny_lora_factory(seed=3, family="qwen3_5"),
        vllm_http_transport=_mock_transport,
    )
    engine.create_model("m-v", "tiny/qwen", TorchLoraConfig(rank=4, alpha=8))
    exp_dir = tmp_path / "vllm-exp"
    engine.export_sampler_weights("m-v", "v1", exp_dir)

    # Non-loopback URL rejected fail-closed
    with pytest.raises(ServiceValidationError, match="non-loopback"):
        engine.create_sampler(
            "s-remote",
            "tiny/qwen",
            adapter_dir=exp_dir,
            vllm_url="http://10.0.0.5:8000",
        )

    smeta = engine.create_sampler(
        "s-vllm",
        "tiny/qwen",
        adapter_dir=exp_dir,
        vllm_url="http://127.0.0.1:8017",
        vllm_api_key="secret-vllm-token-xyz",
    )
    assert isinstance(smeta, SamplerMetadata)
    assert smeta.extra["mode"] == "vllm_http"
    assert calls[0][1] == "http://127.0.0.1:8017/v1/load_lora_adapter"

    s_out = engine.sample(
        "s-vllm",
        [1, 2, 3],
        num_samples=1,
        sampling_params=TorchSamplingParams(max_tokens=4, return_routed_experts=True),
    )
    assert s_out.sequences[0].tokens == (9, 10)
    assert s_out.sequences[0].routed_experts.shape == (2, 1, 2)

    lps = engine.compute_logprobs("s-vllm", [1, 2, 3])
    assert lps == [None, -0.5, -0.25]

    # Verify API key is redacted from error strings on failure
    def _fail_transport(*_a, **_kw):
        return 500, b"upstream error Bearer secret-vllm-token-xyz nlprop_abc123"

    engine._vllm_http_transport = _fail_transport
    with pytest.raises(ServiceUnavailableError) as exc_info:
        engine.compute_logprobs("s-vllm", [1, 2, 3])
    err_str = str(exc_info.value)
    assert "secret-vllm-token-xyz" not in err_str
    assert "nlprop_abc123" not in err_str
    assert "[REDACTED]" in err_str

    engine.shutdown()


def test_init_checkpoint_bf16_export_bool_rejection_and_close_finally_vram(
    tmp_path: Path, monkeypatch
):
    import gc

    import safetensors.torch as st_torch
    import torch

    engine = TorchLoRAEngine(
        device="cpu",
        model_factory=_make_tiny_lora_factory(seed=101, family="qwen3_5"),
    )
    engine.create_model("m-base", "tiny/qwen", TorchLoraConfig(rank=4, alpha=8), seed=101)
    datum = TorchDatum(
        model_input=TorchModelInput.from_ints([1, 2, 3, 4]),
        loss_fn_inputs={
            "target_tokens": TorchTensorData((2, 3, 4, 5), dtype="int64"),
            "weights": TorchTensorData((0.0, 1.0, 1.0, 1.0), dtype="float32"),
        },
    )
    engine.forward_backward("m-base", [datum], "cross_entropy")
    engine.optim_step("m-base", TorchAdamParams(learning_rate=3e-2))

    # Reject bools in prompt/target tokens
    with pytest.raises(ServiceValidationError, match="not bool"):
        engine.forward(
            "m-base",
            [
                {
                    "model_input": {"tokens": [True, 2, 3]},
                    "loss_fn_inputs": {"target_tokens": [2, 3, 4]},
                }
            ],
            "cross_entropy",
        )

    # BF16 verified vLLM adapter export
    bf16_dir = tmp_path / "bf16-exp"
    exp = engine.export_sampler_weights("m-base", "bf16-v1", bf16_dir, cast_bf16=True)
    assert exp["vllm_exported"] is True
    vllm_tensors = st_torch.load_file(str(Path(exp["vllm_adapter_dir"]) / "adapter_model.safetensors"))
    assert vllm_tensors and all(t.dtype == torch.bfloat16 for t in vllm_tensors.values())

    # create_model(init_checkpoint_dir=...) from valid state checkpoint
    ckpt_dir = tmp_path / "init-ckpt"
    engine.save_state("m-base", "init-s1", ckpt_dir)
    meta_init = engine.create_model(
        "m-from-ckpt",
        "tiny/qwen",
        TorchLoraConfig(rank=4, alpha=8),
        init_checkpoint_dir=ckpt_dir,
    )
    assert meta_init.step == 1
    assert meta_init.weight_version == 1

    # Tampered init_checkpoint_dir fails closed and cleans up model_id slot
    bad_dir = tmp_path / "init-bad"
    bad_dir.mkdir()
    (bad_dir / "manifest.json").write_text('{"files": {"x": "0"}}', encoding="utf-8")
    with pytest.raises(CheckpointIntegrityError):
        engine.create_model(
            "m-failed-init",
            "tiny/qwen",
            TorchLoraConfig(rank=4, alpha=8),
            init_checkpoint_dir=bad_dir,
        )
    assert "m-failed-init" not in engine._models

    # Verify close_model calls gc.collect() + torch.cuda.empty_cache() inside try/finally
    gc_calls = 0
    cuda_empty_calls = 0
    real_gc_collect = gc.collect

    def _spy_gc():
        nonlocal gc_calls
        gc_calls += 1
        return real_gc_collect()

    def _spy_empty_cache():
        nonlocal cuda_empty_calls
        cuda_empty_calls += 1

    monkeypatch.setattr(gc, "collect", _spy_gc)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", _spy_empty_cache)

    engine.close_model("m-from-ckpt")
    assert gc_calls >= 1
    assert cuda_empty_calls >= 1

    engine.shutdown()


# ---------------------------------------------------------------------------
# 9. End-to-End UDS integration: ServiceClient -> OperatorServiceServer -> TorchLoRAEngine
# ---------------------------------------------------------------------------


def test_e2e_uds_operator_service_server_with_torch_engine(tmp_path: Path):
    import shutil
    import tempfile

    import torch

    # Verify CLI --engine torch builder returns TorchLoRAEngine cleanly
    cli_eng = service_cli._build_engine("torch", device="cpu", dtype="float32")
    assert isinstance(cli_eng, TorchLoRAEngine)
    assert isinstance(cli_eng, TrainingBackendEngine)
    cli_eng.shutdown()

    # Keep AF_UNIX socket path well below macOS's 104-byte sun_path limit
    uds_dir = Path(tempfile.mkdtemp(prefix="nlop-t-", dir="/tmp"))
    uds_path = uds_dir / "svc.sock"
    ckpt_root = tmp_path / "service-ckpts"
    engine = TorchLoRAEngine(
        device="cpu",
        model_factory=_make_tiny_lora_factory(seed=202, family="qwen3_5"),
    )

    try:
        with OperatorServiceServer(
            engine=engine,
            checkpoint_dir=ckpt_root,
            uds_path=uds_path,
        ):
            client = ServiceClient(uds_path=uds_path)
            try:
                caps = client.get_server_capabilities()
                assert isinstance(caps, ServerCapabilities)
                assert caps.engine_name == "torch"
                assert caps.extra["checkpoint_format"] == "safetensors"
                assert caps.supports_uds is True

                trainer = client.create_lora_training_client(
                    base_model="tiny/qwen-uds",
                    lora_config=LoraConfig(rank=4, alpha=8, dropout=0.0),
                    seed=202,
                )
                assert isinstance(trainer.metadata, ModelMetadata)

                # 1. Real PyTorch SFT forward_backward + optim_step over UDS
                sft_datum = Datum(
                    model_input=ModelInput.from_ints([1, 2, 3, 4, 5]),
                    loss_fn_inputs={
                        "target_tokens": TensorData.from_ints([2, 3, 4, 5, 6]),
                        "weights": TensorData.from_floats([0.0, 0.0, 1.0, 1.0, 1.0]),
                    },
                )
                eval_before = trainer.forward([sft_datum], "cross_entropy").result()
                assert isinstance(eval_before, ForwardBackwardOutput)

                for step_i in range(6):
                    fb = trainer.forward_backward([sft_datum], "cross_entropy").result()
                    assert isinstance(fb, ForwardBackwardOutput)
                    opt = trainer.optim_step(
                        AdamParams(learning_rate=4e-2, beta1=0.9, beta2=0.95)
                    ).result()
                    assert isinstance(opt, OptimStepResponse)
                    assert opt.step == step_i + 1
                    assert opt.weight_version == step_i + 1

                eval_after = trainer.forward([sft_datum], "cross_entropy").result()
                assert eval_after.metrics["loss"] < eval_before.metrics["loss"]

                # 2. Real PyTorch RL (dr_grpo) over UDS
                cur_lps = list(eval_after.loss_fn_outputs[0]["logprobs"].data)
                rl_datum = Datum(
                    model_input=ModelInput.from_ints([1, 2, 3, 4, 5]),
                    loss_fn_inputs={
                        "target_tokens": TensorData.from_ints([2, 3, 4, 5, 6]),
                        "weights": TensorData.from_floats([0.0, 0.0, 1.0, 1.0, 1.0]),
                        "logprobs": TensorData.from_floats([x - 0.1 for x in cur_lps]),
                        "advantages": TensorData.from_floats([0.0, 0.0, 1.0, 1.0, 1.0]),
                    },
                )
                rl_fb = trainer.forward_backward([rl_datum], "dr_grpo").result()
                assert math.isfinite(rl_fb.metrics["loss"])
                rl_opt = trainer.optim_step(AdamParams(learning_rate=1e-2)).result()
                assert rl_opt.step == 7

                # 3. Zero-pickle .safetensors save_state + RestClient discovery
                ckpt_info = trainer.save_state("uds-step-7").result()
                assert isinstance(ckpt_info, CheckpointInfo)
                assert ckpt_info.kind == "state"
                assert ckpt_info.step == 7
                assert ckpt_info.metadata["safetensors_only"] is True
                # Verify ZERO .pt/.pkl files exist anywhere in ckpt_root!
                persisted_files = [p.name for p in ckpt_root.rglob("*") if p.is_file()]
                assert "optimizer.safetensors" in persisted_files
                assert not any(
                    fname.endswith((".pt", ".pth", ".pkl", ".pickle")) for fname in persisted_files
                )

                listed = client.create_rest_client().list_checkpoints(kind="state").result()
                assert any(c.checkpoint_id == ckpt_info.checkpoint_id for c in listed)

                # 4. Resume from verified state via create_training_client_from_state -> bit-exact
                # Mismatched LoRA rank fails closed cleanly before mutating any state.
                with pytest.raises(CheckpointIntegrityError, match="LoRA rank"):
                    client.create_training_client_from_state(
                        ckpt_info.uri,
                        lora_config=LoraConfig(rank=16, alpha=32, dropout=0.0),
                        load_optimizer=True,
                    )

                # Omitting lora_config auto-adopts saved LoRA rank=4, alpha=8 from manifest metadata
                trainer_resumed = client.create_training_client_from_state(
                    ckpt_info.uri,
                    load_optimizer=True,
                )
                assert trainer_resumed.metadata.lora_config.rank == 4
                assert trainer_resumed.metadata.lora_config.alpha == 8.0
                assert trainer_resumed.metadata.step == 7
                assert trainer_resumed.session_epoch >= 2

                # Step both trainers identically -> bit-exact next loss & weights!
                fb_orig = trainer.forward_backward([sft_datum], "cross_entropy").result()
                fb_res = trainer_resumed.forward_backward([sft_datum], "cross_entropy").result()
                assert fb_orig.metrics["loss"] == fb_res.metrics["loss"]
                trainer.optim_step(AdamParams(learning_rate=2e-2)).result()
                trainer_resumed.optim_step(AdamParams(learning_rate=2e-2)).result()

                slot_o = engine._models[trainer.model_id]
                slot_r = engine._models[trainer_resumed.model_id]
                for (_, po), (_, pr) in zip(
                    slot_o.trainable_params, slot_r.trainable_params, strict=True
                ):
                    assert torch.equal(po.detach(), pr.detach())

                # Also verify load_state on existing trainer bumps session_epoch strictly upward
                prev_epoch = trainer.session_epoch
                reloaded_meta = trainer.load_state(ckpt_info.uri, load_optimizer=True).result()
                assert reloaded_meta.step == 7
                assert trainer.session_epoch > prev_epoch

                # 5. save_weights_and_get_sampling_client -> sample + compute_logprobs over UDS
                sampler = trainer.save_weights_and_get_sampling_client(name="uds-sampler-v1")
                s_resp = sampler.sample(
                    ModelInput.from_ints([1, 2, 3]),
                    num_samples=2,
                    sampling_params=SamplingParams(max_tokens=4, temperature=0.8, seed=12),
                    include_prompt_logprobs=True,
                ).result()
                assert isinstance(s_resp, SampleResponse)
                assert len(s_resp.sequences) == 2
                assert len(s_resp.sequences[0].tokens) == 4
                assert s_resp.prompt_logprobs is not None and s_resp.prompt_logprobs[0] is None

                lps = sampler.compute_logprobs(ModelInput.from_ints([1, 2, 3, 4])).result()
                assert len(lps) == 4 and lps[0] is None
                assert all(isinstance(v, float) and math.isfinite(v) for v in lps[1:])

                # Clean close
                sampler.close()
                trainer_resumed.close()
                trainer.close()
            finally:
                client.close()
    finally:
        shutil.rmtree(uds_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 10. Adversarial review regression tests (B1-B4 & Important 1-9)
# ---------------------------------------------------------------------------


def test_out_of_vocab_token_ids_rejected_with_4xx_and_service_keeps_serving(tmp_path: Path):
    import shutil
    import tempfile

    uds_dir = Path(tempfile.mkdtemp(prefix="nlop-b1-", dir="/tmp"))
    uds_path = uds_dir / "svc.sock"
    engine = TorchLoRAEngine(
        device="cpu",
        model_factory=_make_tiny_lora_factory(vocab_size=32, seed=41),
    )

    try:
        with OperatorServiceServer(
            engine=engine,
            checkpoint_dir=tmp_path / "ckpts",
            uds_path=uds_path,
        ):
            client = ServiceClient(uds_path=uds_path)
            try:
                trainer = client.create_lora_training_client(
                    base_model="tiny/vocab32",
                    lora_config=LoraConfig(rank=4, alpha=8, dropout=0.0),
                    seed=41,
                )
                assert trainer.metadata.vocab_size == 32

                # Out-of-vocab model_input token (>= 32) -> HTTP 400 ServiceValidationError
                bad_input = Datum(
                    model_input=ModelInput.from_ints([1, 2, 999, 4]),
                    loss_fn_inputs={
                        "target_tokens": TensorData.from_ints([2, 3, 4, 5]),
                        "weights": TensorData.from_floats([0.0, 1.0, 1.0, 1.0]),
                    },
                )
                with pytest.raises(ServiceValidationError, match="out of range") as exc_in:
                    trainer.forward([bad_input], "cross_entropy").result()
                assert exc_in.value.status_code == 400

                with pytest.raises(ServiceValidationError, match="out of range") as exc_fb:
                    trainer.forward_backward([bad_input], "cross_entropy").result()
                assert exc_fb.value.status_code == 400

                # Out-of-vocab target_tokens (32 and negative != -100) -> HTTP 400
                bad_target = Datum(
                    model_input=ModelInput.from_ints([1, 2, 3, 4]),
                    loss_fn_inputs={
                        "target_tokens": TensorData.from_ints([2, 32, 4, 5]),
                        "weights": TensorData.from_floats([0.0, 1.0, 1.0, 1.0]),
                    },
                )
                with pytest.raises(ServiceValidationError, match="out of range") as exc_tgt:
                    trainer.forward_backward([bad_target], "cross_entropy").result()
                assert exc_tgt.value.status_code == 400

                bad_neg_target = Datum(
                    model_input=ModelInput.from_ints([1, 2, 3, 4]),
                    loss_fn_inputs={
                        "target_tokens": TensorData.from_ints([2, -5, 4, 5]),
                        "weights": TensorData.from_floats([0.0, 1.0, 1.0, 1.0]),
                    },
                )
                with pytest.raises(ServiceValidationError, match="ignore index"):
                    trainer.forward([bad_neg_target], "cross_entropy").result()

                # Valid datum (including -100 ignore target) still trains cleanly!
                good_datum = Datum(
                    model_input=ModelInput.from_ints([1, 2, 3, 4]),
                    loss_fn_inputs={
                        "target_tokens": TensorData.from_ints([-100, 3, 4, 5]),
                        "weights": TensorData.from_floats([0.0, 1.0, 1.0, 1.0]),
                    },
                )
                fb_ok = trainer.forward_backward([good_datum], "cross_entropy").result()
                assert math.isfinite(fb_ok.metrics["loss"])
                opt_ok = trainer.optim_step(AdamParams(learning_rate=1e-2)).result()
                assert opt_ok.step == 1

                # Sampler rejects out-of-vocab prompt on sample() and compute_logprobs(), then keeps serving
                sampler = trainer.save_weights_and_get_sampling_client(name="v1")
                with pytest.raises(ServiceValidationError, match="out of range") as exc_s:
                    sampler.sample(
                        ModelInput.from_ints([1, 32]),
                        num_samples=1,
                        sampling_params=SamplingParams(max_tokens=2),
                    ).result()
                assert exc_s.value.status_code == 400

                with pytest.raises(ServiceValidationError, match="out of range") as exc_lp:
                    sampler.compute_logprobs(ModelInput.from_ints([1, 2, 100])).result()
                assert exc_lp.value.status_code == 400

                # Service continues serving cleanly after all invalid requests
                s_ok = sampler.sample(
                    ModelInput.from_ints([1, 2, 3]),
                    num_samples=1,
                    sampling_params=SamplingParams(max_tokens=3, temperature=0.0),
                ).result()
                assert len(s_ok.sequences[0].tokens) == 3
                lp_ok = sampler.compute_logprobs(ModelInput.from_ints([1, 2, 3])).result()
                assert len(lp_ok) == 3 and lp_ok[0] is None

                sampler.close()
                trainer.close()
            finally:
                client.close()
    finally:
        shutil.rmtree(uds_dir, ignore_errors=True)


def test_vllm_sample_strict_token_ids_logprobs_and_unload_on_close(tmp_path: Path):
    calls: list[tuple[str, str, dict[str, Any]]] = []
    mode = {"response": "ok"}

    def _mock_transport(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float):
        parsed = json.loads(body.decode("utf-8")) if body else {}
        calls.append((method, url, parsed))
        if url.endswith("/v1/load_lora_adapter"):
            return 200, b'{"status":"loaded"}'
        if url.endswith("/v1/unload_lora_adapter"):
            return 200, b'{"status":"unloaded"}'
        if url.endswith("/v1/completions"):
            if mode["response"] == "ok":
                if parsed.get("echo"):
                    # 3 prompt tokens + 2 completion tokens
                    return 200, json.dumps(
                        {
                            "choices": [
                                {
                                    "token_ids": [11, 12],
                                    "text": "hi",
                                    "finish_reason": "stop",
                                    "logprobs": {
                                        "token_logprobs": [None, -0.5, -0.4, -0.2, -0.3]
                                    },
                                }
                            ]
                        }
                    ).encode("utf-8")
                return 200, json.dumps(
                    {
                        "choices": [
                            {
                                "token_ids": [11, 12],
                                "text": "hi",
                                "finish_reason": "stop",
                                "logprobs": {"token_logprobs": [-0.2, -0.3]},
                            }
                        ]
                    }
                ).encode("utf-8")
            if mode["response"] == "missing_token_ids":
                return 200, json.dumps(
                    {
                        "choices": [
                            {
                                "text": "hi",
                                "finish_reason": "stop",
                                "logprobs": {"token_logprobs": [-0.2, -0.3]},
                            }
                        ]
                    }
                ).encode("utf-8")
            if mode["response"] == "length_mismatch":
                return 200, json.dumps(
                    {
                        "choices": [
                            {
                                "token_ids": [11, 12, 13],
                                "text": "hi",
                                "finish_reason": "stop",
                                "logprobs": {"token_logprobs": [-0.2, -0.3]},
                            }
                        ]
                    }
                ).encode("utf-8")
        return 500, b"unexpected"

    # Verify CLI --vllm-url flag builds TorchLoRAEngine with default_vllm_url wired
    parsed_args = service_cli.build_parser().parse_args(
        ["--engine", "torch", "--device", "cpu", "--vllm-url", "http://127.0.0.1:8017"]
    )
    cli_engine = service_cli._build_engine(
        parsed_args.engine,
        device=parsed_args.device,
        dtype=parsed_args.dtype,
        vllm_url=parsed_args.vllm_url,
        allow_non_loopback_vllm=parsed_args.allow_non_loopback_vllm,
    )
    assert isinstance(cli_engine, TorchLoRAEngine)
    assert cli_engine._default_vllm_url == "http://127.0.0.1:8017"
    assert cli_engine.capabilities().extra["default_vllm_url_configured"] is True
    cli_engine.shutdown()

    engine = TorchLoRAEngine(
        device="cpu",
        model_factory=_make_tiny_lora_factory(seed=5, family="qwen3_5"),
        default_vllm_url="http://127.0.0.1:8017",
        vllm_http_transport=_mock_transport,
    )
    engine.create_model("m-vllm", "tiny/qwen", TorchLoraConfig(rank=4, alpha=8))
    exp_dir = tmp_path / "vllm-strict"
    engine.export_sampler_weights("m-vllm", "v1", exp_dir)
    engine.create_sampler("s-vllm", "tiny/qwen", adapter_dir=exp_dir)

    # 1. Valid call sends return_token_ids=True and enforces len(tokens) == len(logprobs)
    res = engine.sample(
        "s-vllm",
        [1, 2, 3],
        num_samples=1,
        sampling_params=TorchSamplingParams(max_tokens=4, logprobs=True),
        include_prompt_logprobs=True,
    )
    comp_req = [payload for _, url, payload in calls if url.endswith("/v1/completions")][-1]
    assert comp_req["return_token_ids"] is True
    assert res.sequences[0].tokens == (11, 12)
    assert res.sequences[0].logprobs == (-0.2, -0.3)
    assert len(res.sequences[0].tokens) == len(res.sequences[0].logprobs)
    assert res.prompt_logprobs == (None, -0.5, -0.4)

    # 2. Missing token_ids fails closed with ServiceError
    mode["response"] = "missing_token_ids"
    with pytest.raises(ServiceError, match="token_ids"):
        engine.sample("s-vllm", [1, 2, 3], num_samples=1)

    # 3. len(logprobs) != len(tokens) fails closed with ServiceError
    mode["response"] = "length_mismatch"
    with pytest.raises(ServiceError, match="logprobs length"):
        engine.sample(
            "s-vllm",
            [1, 2, 3],
            num_samples=1,
            sampling_params=TorchSamplingParams(max_tokens=4, logprobs=True),
        )

    # 4. close_sampler unloads LoRA adapter via /v1/unload_lora_adapter
    engine.close_sampler("s-vllm")
    unload_calls = [payload for _, url, payload in calls if url.endswith("/v1/unload_lora_adapter")]
    assert unload_calls == [{"lora_name": "s-vllm"}]

    engine.shutdown()


def test_optim_step_huge_lr_nonfinite_rolls_back_weights_and_adam_state():
    import torch

    engine = TorchLoRAEngine(device="cpu", model_factory=_make_tiny_lora_factory(seed=61))
    engine.create_model("m-roll", "tiny/lm", TorchLoraConfig(rank=4, alpha=8), seed=61)
    slot = engine._models["m-roll"]

    datum = TorchDatum(
        model_input=TorchModelInput.from_ints([1, 2, 3, 4]),
        loss_fn_inputs={
            "target_tokens": TorchTensorData((2, 3, 4, 5), dtype="int64"),
            "weights": TorchTensorData((0.0, 1.0, 1.0, 1.0), dtype="float32"),
        },
    )

    # Take 1 normal step so AdamW state (step, exp_avg, exp_avg_sq) is populated
    engine.forward_backward("m-roll", [datum], "cross_entropy")
    r1 = engine.optim_step("m-roll", TorchAdamParams(learning_rate=1e-2, weight_decay=1e-2))
    assert r1.step == 1
    assert len(slot.optimizer.state) > 0

    # Prepare gradients for step 2, then snapshot weights & AdamW state bit-identically
    engine.forward_backward("m-roll", [datum], "cross_entropy")
    saved_weights = [p.detach().clone() for _, p in slot.trainable_params]
    saved_opt_sd = {
        idx: {
            k: (v.detach().clone() if isinstance(v, torch.Tensor) else v)
            for k, v in pstate.items()
        }
        for idx, pstate in slot.optimizer.state_dict()["state"].items()
    }

    # Case A: Huge LR (3e38, beta1=0.0, weight_decay=1.0) executes step() and overflows FP32 params to +/-inf!
    with pytest.raises(ServiceValidationError, match="Non-finite parameter.*rolled back"):
        engine.optim_step(
            "m-roll",
            TorchAdamParams(learning_rate=3e38, beta1=0.0, beta2=0.95, weight_decay=1.0),
        )

    assert slot.step == 1
    assert slot.weight_version == 1
    assert slot.has_pending_grads is False
    assert slot.accumulated_microbatches == 0

    for orig_w, (_, cur_p) in zip(saved_weights, slot.trainable_params, strict=True):
        assert torch.equal(orig_w, cur_p.detach())
        assert cur_p.grad is None

    cur_opt_sd = slot.optimizer.state_dict()["state"]
    assert set(cur_opt_sd) == set(saved_opt_sd)
    for idx, orig_pstate in saved_opt_sd.items():
        for k, orig_v in orig_pstate.items():
            cur_v = cur_opt_sd[idx][k]
            if isinstance(orig_v, torch.Tensor):
                assert torch.equal(orig_v, cur_v)
            else:
                assert orig_v == cur_v

    # Case B: Extreme LR (1e38) triggers PyTorch step-time FP32 overflow -> also rolls back cleanly!
    engine.forward_backward("m-roll", [datum], "cross_entropy")
    with pytest.raises(ServiceValidationError, match="rolled back"):
        engine.optim_step("m-roll", TorchAdamParams(learning_rate=1e38))

    assert slot.step == 1
    assert slot.weight_version == 1
    for orig_w, (_, cur_p) in zip(saved_weights, slot.trainable_params, strict=True):
        assert torch.equal(orig_w, cur_p.detach())
        assert cur_p.grad is None
    cur_opt_sd_b = slot.optimizer.state_dict()["state"]
    for idx, orig_pstate in saved_opt_sd.items():
        for k, orig_v in orig_pstate.items():
            cur_v = cur_opt_sd_b[idx][k]
            if isinstance(orig_v, torch.Tensor):
                assert torch.equal(orig_v, cur_v)
            else:
                assert orig_v == cur_v

    # Subsequent valid step still works cleanly!
    engine.forward_backward("m-roll", [datum], "cross_entropy")
    r2 = engine.optim_step("m-roll", TorchAdamParams(learning_rate=1e-2))
    assert r2.step == 2
    assert r2.weight_version == 2
    engine.shutdown()


def test_colocated_samplers_share_resident_base_model_across_steps(tmp_path: Path):
    import shutil
    import tempfile

    import torch

    base_factory = _make_tiny_lora_factory(seed=83, family="qwen3_5")
    factory_calls = 0

    def counting_factory(base_model: str, lora_config: TorchLoraConfig, device: str) -> Any:
        nonlocal factory_calls
        factory_calls += 1
        return base_factory(base_model, lora_config, device)

    uds_dir = Path(tempfile.mkdtemp(prefix="nlop-b4-", dir="/tmp"))
    uds_path = uds_dir / "svc.sock"
    engine = TorchLoRAEngine(device="cpu", model_factory=counting_factory)

    try:
        with OperatorServiceServer(
            engine=engine,
            checkpoint_dir=tmp_path / "ckpts",
            uds_path=uds_path,
        ):
            client = ServiceClient(uds_path=uds_path)
            try:
                trainer = client.create_lora_training_client(
                    base_model="tiny/shared-qwen",
                    lora_config=LoraConfig(rank=4, alpha=8, dropout=0.0),
                    seed=83,
                )
                assert factory_calls == 1

                datum = Datum(
                    model_input=ModelInput.from_ints([1, 2, 3, 4]),
                    loss_fn_inputs={
                        "target_tokens": TensorData.from_ints([2, 3, 4, 5]),
                        "weights": TensorData.from_floats([0.0, 1.0, 1.0, 1.0]),
                    },
                )

                # Snapshot 1 before major training
                trainer.forward_backward([datum], "cross_entropy").result()
                trainer.optim_step(AdamParams(learning_rate=1e-2)).result()
                sampler_v1 = trainer.save_weights_and_get_sampling_client(name="snap-v1")
                assert factory_calls == 1  # Shared resident base model!

                # Train several more steps so weights diverge significantly
                for _ in range(8):
                    trainer.forward_backward([datum], "cross_entropy").result()
                    trainer.optim_step(AdamParams(learning_rate=8e-2)).result()

                sampler_v2 = trainer.save_weights_and_get_sampling_client(name="snap-v2")
                assert factory_calls == 1  # Still only ONE base model loaded!

                mslot = engine._models[trainer.model_id]
                shared_handle = mslot.handle
                assert shared_handle is not None
                assert shared_handle.refcount == 3  # trainer + sampler_v1 + sampler_v2

                # Snapshot live trainer weights before sampling from both snapshots
                live_weights = [p.detach().clone() for _, p in mslot.trainable_params]

                lps_v1 = sampler_v1.compute_logprobs(ModelInput.from_ints([1, 2, 3, 4])).result()
                lps_v2 = sampler_v2.compute_logprobs(ModelInput.from_ints([1, 2, 3, 4])).result()
                assert lps_v1 != lps_v2

                s1 = sampler_v1.sample(
                    ModelInput.from_ints([1, 2, 3]),
                    num_samples=1,
                    sampling_params=SamplingParams(max_tokens=3, temperature=0.0),
                ).result()
                s2 = sampler_v2.sample(
                    ModelInput.from_ints([1, 2, 3]),
                    num_samples=1,
                    sampling_params=SamplingParams(max_tokens=3, temperature=0.0),
                ).result()
                assert len(s1.sequences[0].tokens) == 3
                assert len(s2.sequences[0].tokens) == 3

                # Live trainer weights MUST be bit-exact restored after sampler swaps
                for orig_w, (_, cur_p) in zip(live_weights, mslot.trainable_params, strict=True):
                    assert torch.equal(orig_w, cur_p.detach())

                # Closing trainer keeps shared resident base model alive for open samplers!
                trainer.close()
                assert shared_handle.destroyed is False
                assert shared_handle.refcount == 2
                lps_v1_after = sampler_v1.compute_logprobs(
                    ModelInput.from_ints([1, 2, 3, 4])
                ).result()
                assert lps_v1_after == lps_v1

                sampler_v1.close()
                assert shared_handle.destroyed is False
                assert shared_handle.refcount == 1
                lps_v2_after = sampler_v2.compute_logprobs(
                    ModelInput.from_ints([1, 2, 3, 4])
                ).result()
                assert lps_v2_after == lps_v2

                # Closing final sampler destroys shared resident handle cleanly
                sampler_v2.close()
                assert shared_handle.destroyed is True
                assert shared_handle.model is None
                assert factory_calls == 1
            finally:
                client.close()
    finally:
        shutil.rmtree(uds_dir, ignore_errors=True)


def test_dpo_preference_sign_single_sided_b_chosen_and_contradiction_rejected():
    import torch

    engine = TorchLoRAEngine(device="cpu", model_factory=_make_tiny_lora_factory(seed=91))
    engine.create_model("m-dpo-sign", "tiny/lm", TorchLoraConfig(rank=4, alpha=8), seed=91)
    slot = engine._models["m-dpo-sign"]

    base_a = TorchDatum(
        model_input=TorchModelInput.from_ints([1, 2, 3, 4]),
        loss_fn_inputs={
            "target_tokens": TorchTensorData((2, 3, 4, 10), dtype="int64"),
            "weights": TorchTensorData((0.0, 0.0, 1.0, 1.0), dtype="float32"),
            "ref_logprobs": TorchTensorData((0.0, 0.0, -3.1, -2.9), dtype="float32"),
        },
    )
    base_b = TorchDatum(
        model_input=TorchModelInput.from_ints([1, 2, 3, 4]),
        loss_fn_inputs={
            "target_tokens": TorchTensorData((2, 3, 4, 22), dtype="int64"),
            "weights": TorchTensorData((0.0, 0.0, 1.0, 1.0), dtype="float32"),
            "ref_logprobs": TorchTensorData((0.0, 0.0, -3.8, -3.2), dtype="float32"),
        },
    )

    # Reference: explicit (chosen=base_b, rejected=base_a)
    ref_out = engine.forward_backward("m-dpo-sign", [base_b, base_a], "dpo", {"beta": 0.2})
    ref_grads = [p.grad.detach().clone() for _, p in slot.trainable_params]
    slot.optimizer.zero_grad(set_to_none=True)

    # Pair (a, b) where ONLY second datum b carries is_chosen=1 -> MUST match (b, a)!
    b_is_chosen = TorchDatum(
        model_input=base_b.model_input,
        loss_fn_inputs={
            **dict(base_b.loss_fn_inputs),
            "is_chosen": TorchTensorData((1.0,), dtype="float32"),
        },
    )
    out_is_chosen = engine.forward_backward(
        "m-dpo-sign", [base_a, b_is_chosen], "dpo", {"beta": 0.2}
    )
    assert math.isclose(out_is_chosen.metrics["loss"], ref_out.metrics["loss"], rel_tol=1e-6)
    assert math.isclose(
        out_is_chosen.metrics["reward_margin_mean"],
        ref_out.metrics["reward_margin_mean"],
        rel_tol=1e-6,
    )
    for rg, (_, p) in zip(ref_grads, slot.trainable_params, strict=True):
        assert torch.allclose(rg, p.grad, atol=1e-6, rtol=1e-5)
    slot.optimizer.zero_grad(set_to_none=True)

    # Pair (a, b) where ONLY second datum b carries dpo_sign=+1 -> MUST match (b, a)!
    b_pos_sign = TorchDatum(
        model_input=base_b.model_input,
        loss_fn_inputs={
            **dict(base_b.loss_fn_inputs),
            "dpo_sign": TorchTensorData((1.0,), dtype="float32"),
        },
    )
    out_pos_sign = engine.forward("m-dpo-sign", [base_a, b_pos_sign], "dpo", {"beta": 0.2})
    assert math.isclose(out_pos_sign.metrics["loss"], ref_out.metrics["loss"], rel_tol=1e-6)

    # Pair (a, b) where ONLY second datum b carries is_chosen=0 -> MUST match (a, b)!
    ref_ab = engine.forward("m-dpo-sign", [base_a, base_b], "dpo", {"beta": 0.2})
    b_rejected = TorchDatum(
        model_input=base_b.model_input,
        loss_fn_inputs={
            **dict(base_b.loss_fn_inputs),
            "is_chosen": TorchTensorData((0.0,), dtype="float32"),
        },
    )
    out_b_rej = engine.forward("m-dpo-sign", [base_a, b_rejected], "dpo", {"beta": 0.2})
    assert math.isclose(out_b_rej.metrics["loss"], ref_ab.metrics["loss"], rel_tol=1e-6)

    # Contradictory signs (both chosen or both rejected) MUST raise ServiceValidationError!
    a_is_chosen = TorchDatum(
        model_input=base_a.model_input,
        loss_fn_inputs={
            **dict(base_a.loss_fn_inputs),
            "is_chosen": TorchTensorData((1.0,), dtype="float32"),
        },
    )
    with pytest.raises(ServiceValidationError, match="opposite"):
        engine.forward("m-dpo-sign", [a_is_chosen, b_is_chosen], "dpo")

    b_zero_sign = TorchDatum(
        model_input=base_b.model_input,
        loss_fn_inputs={
            **dict(base_b.loss_fn_inputs),
            "dpo_sign": TorchTensorData((0.0,), dtype="float32"),
        },
    )
    with pytest.raises(ServiceValidationError, match="non-zero"):
        engine.forward("m-dpo-sign", [base_a, b_zero_sign], "dpo")

    engine.shutdown()


def test_lora_config_guards_cuda_rng_mismatch_use_after_close_and_insert_race(
    caplog, monkeypatch
):
    import logging

    import torch

    from nlop.service.torch_engine import (
        _filter_target_modules_for_flags,
        _parse_lora_config,
        _validate_and_decode_rng_json,
    )

    # Important 2: fractional alpha preserved cleanly without rounding to 0 or 2
    cfg_half, _, _ = _parse_lora_config({"rank": 4, "alpha": 0.5}, r3_mode="off")
    assert cfg_half.alpha == 0.5
    cfg_one_half, _, _ = _parse_lora_config({"rank": 4, "alpha": 1.5}, r3_mode="off")
    assert cfg_one_half.alpha == 1.5

    # Important 3: train_unembed=True and train_attn=False & train_mlp=False fail closed
    with pytest.raises(ServiceValidationError, match="train_unembed"):
        _parse_lora_config({"rank": 4, "train_unembed": True}, r3_mode="off")
    with pytest.raises(ServiceValidationError, match="train_attn.*train_mlp"):
        _parse_lora_config({"rank": 4, "train_attn": False, "train_mlp": False}, r3_mode="off")

    sample_mods = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    assert _filter_target_modules_for_flags(
        sample_mods, train_attn=True, train_mlp=False
    ) == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert _filter_target_modules_for_flags(
        sample_mods, train_attn=False, train_mlp=True
    ) == ["gate_proj", "up_proj", "down_proj"]

    # Important 9: unsupported bias rejected at parse time BEFORE calling model_factory
    factory_called = False

    def _forbid_factory(*_a, **_kw):
        nonlocal factory_called
        factory_called = True
        raise AssertionError("model_factory must not run on invalid bias")

    eng_bias = TorchLoRAEngine(device="cpu", model_factory=_forbid_factory)
    with pytest.raises(ServiceValidationError, match="Unsupported lora_config.bias"):
        eng_bias.create_model("m-bias", "tiny/lm", {"rank": 4, "bias": "all"})
    with pytest.raises(ServiceValidationError, match="Unsupported lora_config.bias"):
        eng_bias.create_model("m-bias2", "tiny/lm", {"rank": 4, "bias": "lora_only"})
    assert factory_called is False
    eng_bias.shutdown()

    # Important 5: CUDA RNG visible-device mismatch logs warning and restores available devices
    from nlop.service.torch_engine import _capture_rng_json

    rng_doc = _capture_rng_json(torch)
    fake_cuda_b64 = base64.b64encode(bytes([1, 2, 3, 4])).decode("ascii")
    rng_doc["torch_cuda_b64"] = [fake_cuda_b64, fake_cuda_b64]

    # Case 5a: GPU checkpoint resumed on CPU (0 visible GPUs) logs warning and succeeds
    with caplog.at_level(logging.WARNING):
        _py, _cpu, cuda_tensors_cpu = _validate_and_decode_rng_json(torch, rng_doc)
    assert cuda_tensors_cpu == []
    assert any("CUDA RNG device count differs" in rec.message for rec in caplog.records)

    # Case 5b: 2-GPU checkpoint resumed on 1 visible GPU restores 1 device with warning
    caplog.clear()
    real_gen = torch.Generator

    class _DummyCudaGen:
        def set_state(self, _tensor: Any) -> None:
            return None

    def _mock_gen(device: str = "cpu"):
        if str(device).startswith("cuda"):
            return _DummyCudaGen()
        return real_gen(device=device)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch, "Generator", _mock_gen)
    with caplog.at_level(logging.WARNING):
        _py2, _cpu2, cuda_tensors_1gpu = _validate_and_decode_rng_json(torch, rng_doc)
    assert len(cuda_tensors_1gpu) == 1
    assert any("CUDA RNG device count differs" in rec.message for rec in caplog.records)

    # Important 8: use-after-close after slot lookup raises clean KeyError (HTTP 404), never TypeError
    eng = TorchLoRAEngine(device="cpu", model_factory=_make_tiny_lora_factory(seed=13))
    eng.create_model("m-close", "tiny/lm", TorchLoraConfig(rank=4, alpha=8))
    slot = eng._models["m-close"]
    eng.close_model("m-close")
    assert slot.closed is True
    with pytest.raises(KeyError, match="Unknown model_id"):
        with slot.lock:
            eng._require_open_model_locked(slot)

    # Important 6: insert-lock race on duplicate model_id releases losing slot cleanly
    base_fac = _make_tiny_lora_factory(seed=14)
    race_engine_ref: dict[str, TorchLoRAEngine] = {}

    def racing_factory(base_model: str, lora_config: TorchLoraConfig, device: str) -> Any:
        built = base_fac(base_model, lora_config, device)
        eng_r = race_engine_ref["engine"]
        if "m-race" not in eng_r._models:
            # Simulate a concurrent thread inserting m-race before this call reaches insert lock
            eng_r._models["m-race"] = slot  # pre-occupied sentinel
        return built

    eng_race = TorchLoRAEngine(device="cpu", model_factory=racing_factory, max_models=2)
    race_engine_ref["engine"] = eng_race
    with pytest.raises(ServiceValidationError, match="already exists"):
        eng_race.create_model("m-race", "tiny/lm", TorchLoraConfig(rank=4, alpha=8))
    eng_race._models.clear()
    eng_race.shutdown()
    eng.shutdown()


# ---------------------------------------------------------------------------
# 11. Re-review regression tests (N1-N4 & SamplingParams.logprobs_mode)
# ---------------------------------------------------------------------------


def test_shared_handle_mid_swap_failure_restores_weights_and_restore_failure_poisons(
    tmp_path: Path, monkeypatch
):
    import torch

    import nlop.service.torch_engine as te_mod

    engine = TorchLoRAEngine(device="cpu", model_factory=_make_tiny_lora_factory(seed=107))
    engine.create_model("m-n1", "tiny/lm", TorchLoraConfig(rank=4, alpha=8), seed=107)
    datum = TorchDatum(
        model_input=TorchModelInput.from_ints([1, 2, 3, 4]),
        loss_fn_inputs={
            "target_tokens": TorchTensorData((2, 3, 4, 5), dtype="int64"),
            "weights": TorchTensorData((0.0, 1.0, 1.0, 1.0), dtype="float32"),
        },
    )

    # Export v0 at step 0, then advance trainer weights so s-v0 must swap weights in/out
    exp_v0 = tmp_path / "snap-v0"
    engine.export_sampler_weights("m-n1", "v0", exp_v0)
    for _ in range(3):
        engine.forward_backward("m-n1", [datum], "cross_entropy")
        engine.optim_step("m-n1", TorchAdamParams(learning_rate=5e-2))

    engine.create_sampler("s-v0", "tiny/lm", adapter_dir=exp_v0)
    mslot = engine._models["m-n1"]
    handle = mslot.handle
    assert handle is not None
    assert engine._samplers["s-v0"].handle is handle

    trainer_weights_before = [p.detach().clone() for _, p in mslot.trainable_params]
    real_copy = te_mod._copy_adapter_tensors_into_handle

    # Part A: Failure halfway through swap-in mutates param 0 then raises -> finally restores bit-exact!
    call_idx = 0

    def _fail_halfway_swap_in(torch_arg, h_arg, tensors_arg):
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            with torch_arg.no_grad():
                h_arg.adapter_param_pairs[0][1].fill_(999.0)
            raise RuntimeError("injected mid-swap copy failure")
        return real_copy(torch_arg, h_arg, tensors_arg)

    monkeypatch.setattr(te_mod, "_copy_adapter_tensors_into_handle", _fail_halfway_swap_in)
    with pytest.raises(RuntimeError, match="injected mid-swap copy failure"):
        engine.compute_logprobs("s-v0", [1, 2, 3, 4])

    assert call_idx == 2  # swap-in attempted + finally restore executed
    assert handle.poisoned is False
    for orig_w, (_, cur_p) in zip(trainer_weights_before, mslot.trainable_params, strict=True):
        assert torch.equal(orig_w, cur_p.detach())

    # Trainer and sampler remain fully healthy after recovered mid-swap error
    monkeypatch.setattr(te_mod, "_copy_adapter_tensors_into_handle", real_copy)
    ok_lps = engine.compute_logprobs("s-v0", [1, 2, 3, 4])
    assert len(ok_lps) == 4 and ok_lps[0] is None

    # Part B: Restore failure in finally poisons handle -> ALL further calls fail closed!
    restore_calls = 0

    def _fail_on_restore(torch_arg, h_arg, tensors_arg):
        nonlocal restore_calls
        restore_calls += 1
        if restore_calls == 1:
            return real_copy(torch_arg, h_arg, tensors_arg)
        raise RuntimeError("simulated CUDA device lost on restore")

    monkeypatch.setattr(te_mod, "_copy_adapter_tensors_into_handle", _fail_on_restore)
    with pytest.raises(ServiceUnavailableError, match="poisoned"):
        engine.compute_logprobs("s-v0", [1, 2, 3, 4])

    assert handle.poisoned is True
    monkeypatch.setattr(te_mod, "_copy_adapter_tensors_into_handle", real_copy)

    # Both trainer AND sampler fail closed with ServiceUnavailableError once handle is poisoned
    with pytest.raises(ServiceUnavailableError, match="poisoned"):
        engine.forward("m-n1", [datum], "cross_entropy")
    with pytest.raises(ServiceUnavailableError, match="poisoned"):
        engine.forward_backward("m-n1", [datum], "cross_entropy")
    with pytest.raises(ServiceUnavailableError, match="poisoned"):
        engine.optim_step("m-n1", TorchAdamParams(learning_rate=1e-2))
    with pytest.raises(ServiceUnavailableError, match="poisoned"):
        engine.sample("s-v0", [1, 2, 3], num_samples=1)
    with pytest.raises(ServiceUnavailableError, match="poisoned"):
        engine.compute_logprobs("s-v0", [1, 2, 3])

    engine.shutdown()


def test_peft_shared_handle_uses_save_embedding_layers_false_and_zero_hot_path_peft_calls(
    tmp_path: Path, monkeypatch
):
    import peft
    import torch
    import torch.nn as nn

    def peft_factory(_base_model: str, lora_config: TorchLoraConfig, device: str) -> Any:
        g = torch.Generator().manual_seed(131)

        class TinyBaseLM(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = nn.Embedding(24, 12)
                self.q_proj = nn.Linear(12, 12, bias=False)
                self.v_proj = nn.Linear(12, 12, bias=False)
                self.lm_head = nn.Linear(12, 24, bias=False)
                with torch.no_grad():
                    self.embed.weight.copy_(torch.randn(24, 12, generator=g) * 0.2)
                    self.q_proj.weight.copy_(torch.randn(12, 12, generator=g) * 0.2)
                    self.v_proj.weight.copy_(torch.randn(12, 12, generator=g) * 0.2)
                    self.lm_head.weight.copy_(torch.randn(24, 12, generator=g) * 0.2)

            def forward(self, input_ids: torch.Tensor, **_kwargs):
                h = self.embed(input_ids)
                h = torch.tanh(self.q_proj(h) + self.v_proj(h))
                return type("Out", (), {"logits": self.lm_head(h)})()

        base = TinyBaseLM()
        alpha_raw = (
            float(lora_config.alpha)
            if lora_config.alpha is not None
            else float(2 * lora_config.rank)
        )
        peft_alpha: int | float = int(alpha_raw) if alpha_raw.is_integer() else alpha_raw
        peft_model = peft.get_peft_model(
            base,
            peft.LoraConfig(
                r=int(lora_config.rank),
                lora_alpha=peft_alpha,
                lora_dropout=float(lora_config.dropout),
                target_modules=["q_proj", "v_proj"],
                bias="none",
            ),
        )
        return peft_model.to(device)

    get_sd_calls: list[dict[str, Any]] = []
    set_sd_calls = 0
    real_get_sd = peft.get_peft_model_state_dict
    real_set_sd = peft.set_peft_model_state_dict

    def _spy_get_sd(*args, **kwargs):
        get_sd_calls.append(dict(kwargs))
        return real_get_sd(*args, **kwargs)

    def _spy_set_sd(*args, **kwargs):
        nonlocal set_sd_calls
        set_sd_calls += 1
        return real_set_sd(*args, **kwargs)

    monkeypatch.setattr(peft, "get_peft_model_state_dict", _spy_get_sd)
    monkeypatch.setattr(peft, "set_peft_model_state_dict", _spy_set_sd)

    engine = TorchLoRAEngine(device="cpu", model_factory=peft_factory)
    engine.create_model("m-peft", "tiny/peft-lm", TorchLoraConfig(rank=4, alpha=1.5), seed=131)

    # Exactly ONE call at handle construction, explicitly with save_embedding_layers=False!
    assert len(get_sd_calls) == 1
    assert get_sd_calls[0].get("save_embedding_layers") is False
    assert set_sd_calls == 0

    datum = TorchDatum(
        model_input=TorchModelInput.from_ints([1, 2, 3, 4]),
        loss_fn_inputs={
            "target_tokens": TorchTensorData((2, 3, 4, 5), dtype="int64"),
            "weights": TorchTensorData((0.0, 1.0, 1.0, 1.0), dtype="float32"),
        },
    )
    engine.forward_backward("m-peft", [datum], "cross_entropy")
    engine.optim_step("m-peft", TorchAdamParams(learning_rate=5e-2))

    # Export v1, save state, advance trainer, create shared sampler, run off-policy swap!
    exp_v1 = tmp_path / "peft-v1"
    engine.export_sampler_weights("m-peft", "v1", exp_v1)
    engine.save_state("m-peft", "s1", tmp_path / "peft-state-1")

    for _ in range(4):
        engine.forward_backward("m-peft", [datum], "cross_entropy")
        engine.optim_step("m-peft", TorchAdamParams(learning_rate=5e-2))

    engine.create_sampler("s-peft-v1", "tiny/peft-lm", adapter_dir=exp_v1)
    assert engine._samplers["s-peft-v1"].handle is engine._models["m-peft"].handle
    lps = engine.compute_logprobs("s-peft-v1", [1, 2, 3, 4])
    assert len(lps) == 4 and lps[0] is None
    sampled = engine.sample(
        "s-peft-v1", [1, 2, 3], num_samples=1, sampling_params=TorchSamplingParams(max_tokens=3)
    )
    assert len(sampled.sequences[0].tokens) == 3

    # ZERO additional calls to get_peft_model_state_dict or set_peft_model_state_dict on hot path!
    assert len(get_sd_calls) == 1
    assert set_sd_calls == 0
    assert engine._models["m-peft"].handle.swap_copy_count == 2

    engine.shutdown()


def test_shared_handle_keyed_on_full_load_config_revision_and_fp8_mode(tmp_path: Path):
    base_factory = _make_tiny_lora_factory(seed=149)
    factory_calls = 0

    def counting_factory(base_model: str, lora_config: TorchLoraConfig, device: str) -> Any:
        nonlocal factory_calls
        factory_calls += 1
        return base_factory(base_model, lora_config, device)

    engine = TorchLoRAEngine(device="cpu", model_factory=counting_factory)
    engine.create_model(
        "m-cfg",
        "tiny/lm",
        TorchLoraConfig(rank=4, alpha=8),
        revision="rev-a",
        fp8_mode="auto",
        attn_implementation="sdpa",
    )
    assert factory_calls == 1
    trainer_handle = engine._models["m-cfg"].handle
    assert trainer_handle is not None

    exp_dir = tmp_path / "cfg-exp"
    engine.export_sampler_weights("m-cfg", "v0", exp_dir)

    # Matching load config (inherited from sampler_metadata.json) SHARES resident handle
    engine.create_sampler("s-match", "tiny/lm", adapter_dir=exp_dir)
    assert factory_calls == 1
    assert engine._samplers["s-match"].handle is trainer_handle

    # Differing revision MUST get a distinct handle
    engine.create_sampler("s-rev-b", "tiny/lm", adapter_dir=exp_dir, revision="rev-b")
    assert factory_calls == 2
    assert engine._samplers["s-rev-b"].handle is not trainer_handle

    # Differing fp8_mode MUST get a distinct handle
    engine.create_sampler("s-fp8-off", "tiny/lm", adapter_dir=exp_dir, fp8_mode="off")
    assert factory_calls == 3
    assert engine._samplers["s-fp8-off"].handle is not trainer_handle

    # Differing attn_implementation MUST get a distinct handle
    engine.create_sampler(
        "s-attn-eager", "tiny/lm", adapter_dir=exp_dir, attn_implementation="eager"
    )
    assert factory_calls == 4
    assert engine._samplers["s-attn-eager"].handle is not trainer_handle

    engine.shutdown()


def test_on_policy_shared_sampler_skips_lora_swap_until_weights_advance(
    tmp_path: Path, monkeypatch
):
    import torch

    import nlop.service.torch_engine as te_mod

    engine = TorchLoRAEngine(device="cpu", model_factory=_make_tiny_lora_factory(seed=163))
    engine.create_model("m-n4", "tiny/lm", TorchLoraConfig(rank=4, alpha=8), seed=163)
    datum = TorchDatum(
        model_input=TorchModelInput.from_ints([1, 2, 3, 4]),
        loss_fn_inputs={
            "target_tokens": TorchTensorData((2, 3, 4, 5), dtype="int64"),
            "weights": TorchTensorData((0.0, 1.0, 1.0, 1.0), dtype="float32"),
        },
    )

    engine.forward_backward("m-n4", [datum], "cross_entropy")
    engine.optim_step("m-n4", TorchAdamParams(learning_rate=4e-2))

    exp_v1 = tmp_path / "n4-v1"
    engine.export_sampler_weights("m-n4", "v1", exp_v1)
    engine.create_sampler("s-v1", "tiny/lm", adapter_dir=exp_v1)

    handle = engine._models["m-n4"].handle
    assert handle is not None
    assert engine._samplers["s-v1"].handle is handle
    assert engine._samplers["s-v1"].source_handle_id == handle.handle_id
    assert engine._samplers["s-v1"].source_handle_generation == handle.generation
    assert handle.generation == 1

    copy_calls = 0
    real_copy = te_mod._copy_adapter_tensors_into_handle

    def _spy_copy(*args, **kwargs):
        nonlocal copy_calls
        copy_calls += 1
        return real_copy(*args, **kwargs)

    monkeypatch.setattr(te_mod, "_copy_adapter_tensors_into_handle", _spy_copy)

    # On-policy sampling (resident generation == sampler source_handle_generation == 1) -> ZERO swaps!
    lps_v1_on_policy = engine.compute_logprobs("s-v1", [1, 2, 3, 4])
    s_v1_on_policy = engine.sample(
        "s-v1",
        [1, 2, 3],
        num_samples=2,
        sampling_params=TorchSamplingParams(max_tokens=3, temperature=0.8, seed=10),
    )
    assert len(s_v1_on_policy.sequences) == 2
    assert copy_calls == 0
    assert handle.swap_copy_count == 0

    # Advance trainer weights -> generation becomes 5; s-v1 is now off-policy
    for _ in range(4):
        engine.forward_backward("m-n4", [datum], "cross_entropy")
        engine.optim_step("m-n4", TorchAdamParams(learning_rate=6e-2))
    assert handle.generation == 5
    live_v5_weights = [p.detach().clone() for _, p in engine._models["m-n4"].trainable_params]

    # Sampling stale s-v1 now MUST perform swap-in + restore and match exact v1 logprobs
    lps_v1_off_policy = engine.compute_logprobs("s-v1", [1, 2, 3, 4])
    assert lps_v1_off_policy == lps_v1_on_policy
    assert handle.swap_copy_count == 1
    assert copy_calls == 2  # 1 swap-in + 1 restore
    for orig_w, (_, cur_p) in zip(
        live_v5_weights, engine._models["m-n4"].trainable_params, strict=True
    ):
        assert torch.equal(orig_w, cur_p.detach())

    # New on-policy snapshot s-v5 skips swap again (zero new copy calls!)
    exp_v5 = tmp_path / "n4-v5"
    engine.export_sampler_weights("m-n4", "v5", exp_v5)
    engine.create_sampler("s-v5", "tiny/lm", adapter_dir=exp_v5)
    lps_v5 = engine.compute_logprobs("s-v5", [1, 2, 3, 4])
    assert lps_v5 != lps_v1_on_policy
    assert handle.swap_copy_count == 1
    assert copy_calls == 2

    engine.shutdown()


def test_colocated_sample_logprobs_mode_raw_vs_processed(tmp_path: Path):
    engine = TorchLoRAEngine(device="cpu", model_factory=_make_tiny_lora_factory(seed=179))
    engine.create_model("m-lpm", "tiny/lm", TorchLoraConfig(rank=4, alpha=8), seed=179)
    exp_dir = tmp_path / "lpm-v0"
    engine.export_sampler_weights("m-lpm", "v0", exp_dir)
    engine.create_sampler("s-lpm", "tiny/lm", adapter_dir=exp_dir)

    prompt = [1, 2, 3]
    # Default logprobs_mode="raw" matches compute_logprobs even at temperature=0.6, top_p=0.85, top_k=6
    raw_resp = engine.sample(
        "s-lpm",
        prompt,
        num_samples=1,
        sampling_params=SamplingParams(
            max_tokens=4,
            temperature=0.6,
            top_p=0.85,
            top_k=6,
            seed=77,
            logprobs=True,
        ),
    )
    seq_raw = raw_resp.sequences[0]
    assert seq_raw.logprobs is not None
    full_seq = prompt + list(seq_raw.tokens)
    ref_lps = engine.compute_logprobs("s-lpm", full_seq)[len(prompt) :]
    for lp_sample, lp_ref in zip(seq_raw.logprobs, ref_lps, strict=True):
        assert lp_ref is not None
        assert math.isclose(lp_sample, lp_ref, rel_tol=1e-5, abs_tol=1e-5)

    # logprobs_mode="processed" samples the SAME tokens (same seed!) with filtered distribution logprobs
    proc_resp = engine.sample(
        "s-lpm",
        prompt,
        num_samples=1,
        sampling_params=SamplingParams(
            max_tokens=4,
            temperature=0.6,
            top_p=0.85,
            top_k=6,
            seed=77,
            logprobs=True,
            logprobs_mode="processed",
        ),
    )
    seq_proc = proc_resp.sequences[0]
    assert seq_proc.tokens == seq_raw.tokens
    assert seq_proc.logprobs is not None
    assert seq_proc.logprobs != seq_raw.logprobs
    # With T < 1.0 and top_k/top_p truncation, processed logprobs strictly exceed raw logprobs
    assert any(p > r for p, r in zip(seq_proc.logprobs, seq_raw.logprobs, strict=True))

    # Unsupported logprobs_mode rejected cleanly with ServiceValidationError
    with pytest.raises(ServiceValidationError, match="logprobs_mode"):
        engine.sample(
            "s-lpm",
            prompt,
            num_samples=1,
            sampling_params={"max_tokens": 2, "logprobs_mode": "unsupported_mode"},
        )

    # kl_coef > 0 without ref_logprobs rejected cleanly with ServiceValidationError
    no_ref_rl_datum = TorchDatum(
        model_input=TorchModelInput.from_ints([1, 2, 3, 4]),
        loss_fn_inputs={
            "target_tokens": TorchTensorData((2, 3, 4, 5), dtype="int64"),
            "weights": TorchTensorData((0.0, 1.0, 1.0, 1.0), dtype="float32"),
            "logprobs": TorchTensorData((0.0, -3.0, -3.0, -3.0), dtype="float32"),
            "advantages": TorchTensorData((0.0, 1.0, 1.0, 1.0), dtype="float32"),
        },
    )
    for rl_loss in ("importance_sampling", "ppo", "dr_grpo", "cispo"):
        with pytest.raises(ServiceValidationError, match="ref_logprobs"):
            engine.forward_backward(
                "m-lpm", [no_ref_rl_datum], rl_loss, loss_fn_config={"kl_coef": 0.05}
            )

    engine.shutdown()


# ---------------------------------------------------------------------------
# 12. Round-3 regression tests (B1 generation, B2 fp8/save_state, load_state rollback)
# ---------------------------------------------------------------------------


def test_handle_generation_rewind_load_state_and_bf16_export_never_serve_stale_weights(
    tmp_path: Path,
):
    engine = TorchLoRAEngine(device="cpu", model_factory=_make_tiny_lora_factory(seed=191))
    engine.create_model("m-gen", "tiny/lm", TorchLoraConfig(rank=4, alpha=8), seed=191)
    handle = engine._models["m-gen"].handle
    assert handle is not None
    assert handle.generation == 0

    d_a = TorchDatum(
        model_input=TorchModelInput.from_ints([1, 2, 3, 4]),
        loss_fn_inputs={
            "target_tokens": TorchTensorData((2, 3, 4, 5), dtype="int64"),
            "weights": TorchTensorData((0.0, 1.0, 1.0, 1.0), dtype="float32"),
        },
    )
    d_b = TorchDatum(
        model_input=TorchModelInput.from_ints([5, 6, 7, 8]),
        loss_fn_inputs={
            "target_tokens": TorchTensorData((6, 7, 8, 9), dtype="int64"),
            "weights": TorchTensorData((0.0, 1.0, 1.0, 1.0), dtype="float32"),
        },
    )

    # Save step-0 state (weight_version=0, generation=0)
    ckpt0 = tmp_path / "state-step-0"
    engine.save_state("m-gen", "step0", ckpt0)

    # Advance 1 step on d_a -> weight_version=1, generation=1; export v1
    engine.forward_backward("m-gen", [d_a], "cross_entropy")
    engine.optim_step("m-gen", TorchAdamParams(learning_rate=6e-2))
    assert engine._models["m-gen"].weight_version == 1
    assert handle.generation == 1

    exp_v1 = tmp_path / "gen-exp-v1"
    engine.export_sampler_weights("m-gen", "v1", exp_v1)
    engine.create_sampler("s-v1", "tiny/lm", adapter_dir=exp_v1)
    lps_v1 = engine.compute_logprobs("s-v1", [1, 2, 3, 4])
    assert handle.swap_copy_count == 0  # on-policy at generation=1

    # Advance again -> weight_version=2, generation=2
    engine.forward_backward("m-gen", [d_a], "cross_entropy")
    engine.optim_step("m-gen", TorchAdamParams(learning_rate=6e-2))
    assert handle.generation == 2

    # Rewind via load_state(step0, load_optimizer=True) -> weight_version rewinds to 0, generation=3!
    engine.load_state("m-gen", ckpt0, load_optimizer=True)
    assert engine._models["m-gen"].weight_version == 0
    assert handle.generation == 3

    # Step 1 on DIFFERENT datum d_b -> weight_version=1 AGAIN (same as v1!), generation=4!
    engine.forward_backward("m-gen", [d_b], "cross_entropy")
    engine.optim_step("m-gen", TorchAdamParams(learning_rate=6e-2))
    assert engine._models["m-gen"].weight_version == 1
    assert handle.generation == 4

    exp_v2 = tmp_path / "gen-exp-v2"
    engine.export_sampler_weights("m-gen", "v2", exp_v2)
    engine.create_sampler("s-v2", "tiny/lm", adapter_dir=exp_v2)

    # s-v2 matches (handle_id, generation=4) -> zero-copy fast path
    lps_v2 = engine.compute_logprobs("s-v2", [1, 2, 3, 4])
    assert handle.swap_copy_count == 0
    assert lps_v2 != lps_v1

    # s-v1 has SAME weight_version=1 & model_id, but stale generation=1 != 4 -> MUST swap & return exact v1!
    lps_v1_after_rewind = engine.compute_logprobs("s-v1", [1, 2, 3, 4])
    assert handle.swap_copy_count == 1
    assert lps_v1_after_rewind == lps_v1

    # BF16 downcast export on FP32 model at CURRENT generation=4 MUST still swap (exact_dtype_match=False)!
    exp_bf16 = tmp_path / "gen-exp-bf16"
    engine.export_sampler_weights("m-gen", "v2-bf16", exp_bf16, cast_bf16=True)
    engine.create_sampler("s-bf16", "tiny/lm", adapter_dir=exp_bf16)
    assert engine._samplers["s-bf16"].exact_dtype_match is False
    lps_bf16 = engine.compute_logprobs("s-bf16", [1, 2, 3, 4])
    assert handle.swap_copy_count == 2  # swapped exact BF16-quantized weights in & restored FP32
    assert len(lps_bf16) == 4 and lps_bf16[0] is None

    engine.shutdown()


def test_standalone_hf_sampler_from_non_fp8_export_never_passes_none_fp8_mode(
    tmp_path: Path, monkeypatch
):
    from nlop.model_families import build_fp8_quantization_config

    tiny_factory = _make_tiny_lora_factory(seed=211, family="qwen3_5")
    seen_fp8_modes: list[str] = []

    def _fake_load_hf_peft_model(
        self,
        *,
        torch,
        base_model,
        lora_config,
        target_preset,
        lora_bias,
        model_family,
        r3_mode,
        device,
        revision,
        fp8_mode,
        attn_implementation,
        gradient_checkpointing,
    ):
        # Call the REAL build_fp8_quantization_config so invalid fp8_mode='none' WOULD crash!
        seen_fp8_modes.append(fp8_mode)
        dummy_cfg = type("DummyCfg", (), {})()
        _quant_cfg, resolved_fp8 = build_fp8_quantization_config(fp8_mode, dummy_cfg)
        assert resolved_fp8 == "none"
        built = tiny_factory(base_model, lora_config, device)
        from nlop.model_families import resolve_model_family

        fam = resolve_model_family("qwen3_5")
        return (
            built["model"],
            built["tokenizer"],
            fam,
            None,
            "off",
            False,
            resolved_fp8,
            "sdpa",
            ("layer1", "layer2"),
        )

    monkeypatch.setattr(TorchLoRAEngine, "_load_hf_peft_model", _fake_load_hf_peft_model)

    # Note: model_factory=None so TorchLoRAEngine exercises the real _load_hf_peft_model path!
    engine = TorchLoRAEngine(device="cpu")
    # Bypass non-custom trainable-param "lora_" check since TinyLoRALinear names are layer1.lora_A/B
    engine.create_model(
        "m-hf-fp8",
        "tiny/non-fp8-qwen",
        TorchLoraConfig(rank=4, alpha=8, dropout=0.0),
        fp8_mode="auto",
    )
    assert seen_fp8_modes == ["auto"]
    exp_dir = tmp_path / "hf-non-fp8-exp"
    engine.export_sampler_weights("m-hf-fp8", "v0", exp_dir)

    meta_doc = json.loads((exp_dir / "sampler_metadata.json").read_text(encoding="utf-8"))
    assert meta_doc["requested_load_config"]["fp8_mode"] == "auto"
    assert meta_doc["resolved_load_config"]["fp8_mode"] == "none"

    # Close trainer so create_sampler MUST take the standalone _load_hf_peft_model path!
    engine.close_model("m-hf-fp8")
    smeta = engine.create_sampler("s-standalone", "tiny/non-fp8-qwen", adapter_dir=exp_dir)
    assert isinstance(smeta, SamplerMetadata)
    assert seen_fp8_modes == ["auto", "auto"]  # NEVER "none"!
    lps = engine.compute_logprobs("s-standalone", [1, 2, 3, 4])
    assert len(lps) == 4 and lps[0] is None

    engine.shutdown()


def test_sampler_from_save_state_checkpoint_shares_resident_handle(tmp_path: Path):
    base_factory = _make_tiny_lora_factory(seed=223, family="qwen3_5")
    factory_calls = 0

    def counting_factory(base_model: str, lora_config: TorchLoraConfig, device: str) -> Any:
        nonlocal factory_calls
        factory_calls += 1
        return base_factory(base_model, lora_config, device)

    engine = TorchLoRAEngine(device="cpu", model_factory=counting_factory)
    engine.create_model(
        "m-ss",
        "tiny/qwen-ss",
        TorchLoraConfig(rank=4, alpha=8, dropout=0.0),
        seed=223,
    )
    assert factory_calls == 1

    datum = TorchDatum(
        model_input=TorchModelInput.from_ints([1, 2, 3, 4]),
        loss_fn_inputs={
            "target_tokens": TorchTensorData((2, 3, 4, 5), dtype="int64"),
            "weights": TorchTensorData((0.0, 1.0, 1.0, 1.0), dtype="float32"),
        },
    )
    engine.forward_backward("m-ss", [datum], "cross_entropy")
    engine.optim_step("m-ss", TorchAdamParams(learning_rate=4e-2))

    state_dir = tmp_path / "state-shared-ckpt"
    engine.save_state("m-ss", "step-1", state_dir)

    # Creating a colocated sampler directly from a save_state checkpoint shares the resident handle!
    smeta = engine.create_sampler("s-from-state", "tiny/qwen-ss", adapter_dir=state_dir)
    assert isinstance(smeta, SamplerMetadata)
    assert factory_calls == 1
    assert engine._samplers["s-from-state"].handle is engine._models["m-ss"].handle
    assert smeta.extra["shared_base_model"] is True

    # On-policy save_state sampler matches trainer logprobs with ZERO swaps
    lps = engine.compute_logprobs("s-from-state", [1, 2, 3, 4])
    assert len(lps) == 4 and lps[0] is None
    assert engine._models["m-ss"].handle.swap_copy_count == 0

    engine.shutdown()


def test_load_state_mid_copy_failure_restores_weights_and_restore_failure_poisons(
    tmp_path: Path, monkeypatch
):
    import torch

    import nlop.service.torch_engine as te_mod

    engine = TorchLoRAEngine(device="cpu", model_factory=_make_tiny_lora_factory(seed=233))
    engine.create_model("m-ls", "tiny/lm", TorchLoraConfig(rank=4, alpha=8), seed=233)
    datum = TorchDatum(
        model_input=TorchModelInput.from_ints([1, 2, 3, 4]),
        loss_fn_inputs={
            "target_tokens": TorchTensorData((2, 3, 4, 5), dtype="int64"),
            "weights": TorchTensorData((0.0, 1.0, 1.0, 1.0), dtype="float32"),
        },
    )

    # Step 1 -> save valid checkpoint
    engine.forward_backward("m-ls", [datum], "cross_entropy")
    engine.optim_step("m-ls", TorchAdamParams(learning_rate=4e-2))
    ckpt_dir = tmp_path / "ls-step-1"
    engine.save_state("m-ls", "s1", ckpt_dir)

    # Advance to step 3 so live weights differ
    for _ in range(2):
        engine.forward_backward("m-ls", [datum], "cross_entropy")
        engine.optim_step("m-ls", TorchAdamParams(learning_rate=5e-2))

    slot = engine._models["m-ls"]
    handle = slot.handle
    assert handle is not None
    step3_weights = [p.detach().clone() for _, p in slot.trainable_params]
    gen_before = handle.generation
    real_copy = te_mod._copy_adapter_tensors_into_handle

    # Part A: Mid-copy failure during load_state mutates param 0 then fails -> rolls back bit-exact!
    calls = 0

    def _fail_first_copy(torch_arg, h_arg, tensors_arg):
        nonlocal calls
        calls += 1
        if calls == 1:
            with torch_arg.no_grad():
                h_arg.adapter_param_pairs[0][1].fill_(777.0)
            raise RuntimeError("simulated mid-load copy error")
        return real_copy(torch_arg, h_arg, tensors_arg)

    monkeypatch.setattr(te_mod, "_copy_adapter_tensors_into_handle", _fail_first_copy)
    with pytest.raises(RuntimeError, match="simulated mid-load copy error"):
        engine.load_state("m-ls", ckpt_dir, load_optimizer=True)

    assert calls == 2
    assert handle.poisoned is False
    assert handle.generation == gen_before + 1  # pessimistically bumped before mutation attempt
    assert slot.step == 3
    for orig_w, (_, cur_p) in zip(step3_weights, slot.trainable_params, strict=True):
        assert torch.equal(orig_w, cur_p.detach())

    # Part B: Restore failure during load_state rollback poisons the handle fail-closed!
    def _fail_always(_torch_arg, _h_arg, _tensors_arg):
        raise RuntimeError("simulated unrecoverable device failure")

    monkeypatch.setattr(te_mod, "_copy_adapter_tensors_into_handle", _fail_always)
    with pytest.raises(ServiceUnavailableError, match="poisoned"):
        engine.load_state("m-ls", ckpt_dir, load_optimizer=True)

    assert handle.poisoned is True
    monkeypatch.setattr(te_mod, "_copy_adapter_tensors_into_handle", real_copy)
    with pytest.raises(ServiceUnavailableError, match="poisoned"):
        engine.forward("m-ls", [datum], "cross_entropy")
    with pytest.raises(ServiceUnavailableError, match="poisoned"):
        engine.optim_step("m-ls", TorchAdamParams(learning_rate=1e-2))

    engine.shutdown()


def test_optim_step_rollback_copy_failure_poisons_handle_and_blocks_export_and_sampling(
    tmp_path: Path, monkeypatch
):
    import nlop.service.torch_engine as te_mod

    engine = TorchLoRAEngine(device="cpu", model_factory=_make_tiny_lora_factory(seed=241))
    engine.create_model("m-opt-poison", "tiny/lm", TorchLoraConfig(rank=4, alpha=8), seed=241)
    datum = TorchDatum(
        model_input=TorchModelInput.from_ints([1, 2, 3, 4]),
        loss_fn_inputs={
            "target_tokens": TorchTensorData((2, 3, 4, 5), dtype="int64"),
            "weights": TorchTensorData((0.0, 1.0, 1.0, 1.0), dtype="float32"),
        },
    )

    # Step 1 -> export on-policy shared sampler s-v1 at generation=1
    engine.forward_backward("m-opt-poison", [datum], "cross_entropy")
    engine.optim_step("m-opt-poison", TorchAdamParams(learning_rate=2e-2, weight_decay=1e-2))
    exp_v1 = tmp_path / "opt-poison-v1"
    engine.export_sampler_weights("m-opt-poison", "v1", exp_v1)
    engine.create_sampler("s-v1", "tiny/lm", adapter_dir=exp_v1)

    slot = engine._models["m-opt-poison"]
    handle = slot.handle
    assert handle is not None
    assert engine._samplers["s-v1"].handle is handle
    assert handle.generation == 1

    # Accumulate grads for step 2, then fail partway through optim_step rollback copy!
    engine.forward_backward("m-opt-poison", [datum], "cross_entropy")
    gen_before = handle.generation

    def _fail_halfway_rollback(torch_arg, trainable_params, saved_params):
        # Partially restore param 0, then fail before restoring remaining parameters.
        with torch_arg.no_grad():
            _, p0 = trainable_params[0]
            p0.copy_(saved_params[0].to(device=p0.device, dtype=p0.dtype))
        raise RuntimeError("simulated mid-rollback copy crash")

    monkeypatch.setattr(te_mod, "_restore_params_from_cpu", _fail_halfway_rollback)

    with pytest.raises(ServiceUnavailableError, match="poisoned") as exc_info:
        engine.optim_step(
            "m-opt-poison",
            TorchAdamParams(learning_rate=3e38, beta1=0.0, beta2=0.95, weight_decay=1.0),
        )
    assert isinstance(exc_info.value.__cause__, RuntimeError)
    assert "simulated mid-rollback copy crash" in str(exc_info.value.__cause__)

    # Handle MUST be poisoned and generation MUST have bumped pessimistically!
    assert handle.poisoned is True
    assert handle.generation == gen_before + 1

    # Export, save_state, training, AND sampler paths MUST all refuse the poisoned handle!
    with pytest.raises(ServiceUnavailableError, match="poisoned"):
        engine.export_sampler_weights("m-opt-poison", "corrupt", tmp_path / "corrupt-exp")
    with pytest.raises(ServiceUnavailableError, match="poisoned"):
        engine.save_state("m-opt-poison", "corrupt-state", tmp_path / "corrupt-state")
    with pytest.raises(ServiceUnavailableError, match="poisoned"):
        engine.forward("m-opt-poison", [datum], "cross_entropy")
    with pytest.raises(ServiceUnavailableError, match="poisoned"):
        engine.forward_backward("m-opt-poison", [datum], "cross_entropy")
    with pytest.raises(ServiceUnavailableError, match="poisoned"):
        engine.optim_step("m-opt-poison", TorchAdamParams(learning_rate=1e-2))
    with pytest.raises(ServiceUnavailableError, match="poisoned"):
        engine.sample("s-v1", [1, 2, 3], num_samples=1)
    with pytest.raises(ServiceUnavailableError, match="poisoned"):
        engine.compute_logprobs("s-v1", [1, 2, 3])

    engine.shutdown()
