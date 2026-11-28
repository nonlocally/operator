"""Offline CPU E2E tests for F7 (CheckpointSafeR3) and F8 (Dr. GRPO, TIS, Parity Gate, Worker, Checkpoint, Spool)."""

from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
import math
import random
import threading
import time
import urllib.error
import urllib.request
from http.server import HTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

from nlop.model_families import (
    GLM5_FLASH_LAYOUT,
    INKLING2_MINI_LAYOUT,
    QWEN35_MOE_35B_LAYOUT,
    MoERoutingLayout,
)
from nlop.rl_lora.checkpoint import (
    CheckpointError,
    inspect_checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from nlop.rl_lora.loss import clipped_policy_loss
from nlop.rl_lora.r3 import CheckpointSafeR3, R3Error, assert_zero_lora_dropout
from nlop.rl_lora.transport import request_rewards, validate_request, validate_response
from nlop.rl_lora.vllm_backend import (
    OffPolicyCorrectionConfig,
    RolloutSamplingContract,
    VLLMRolloutError,
    _check_single_weight_version,
    cross_engine_parity_diagnostics,
    decode_npy_bytes,
    decode_routed_experts_b64,
    encode_npy_bytes_u8,
    encode_npy_bytes_u16,
    r3_snapshot_to_vllm_routed_experts,
    tis_clipped_policy_loss,
    tis_clipped_policy_loss_reference,
    verify_prompt_token_alignment,
    vllm_routed_experts_to_r3_snapshot,
)
from nlop.rl_lora.vllm_train import (
    build_training_identity,
    cosine_warmup_lr_multiplier,
    dr_grpo_sequence_loss,
    dr_grpo_sequence_loss_reference,
    inspect_vllm_grpo_checkpoint,
    load_vllm_grpo_checkpoint,
    save_vllm_grpo_checkpoint,
)
from nlop.rl_lora.vllm_worker import (
    VLLMGRPOEngine,
    coerce_routed_experts_dtype,
    make_handler,
)
from tests.e2e.conftest import build_tiny_moe_bundle

PIN_REV = "0123456789abcdef0123456789abcdef01234567"
EVAL_SHA = "e" * 64


# ---------------------------------------------------------------------------
# Local helpers (file-scoped)
# ---------------------------------------------------------------------------


def _http_get_json(url: str) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        return int(resp.status), json.loads(resp.read().decode("utf-8"))


def _http_post_json(url: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    body = json.dumps(payload, allow_nan=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "Content-Length": str(len(body))},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        return int(resp.status), json.loads(resp.read().decode("utf-8"))


class _ControlledRouter(nn.Module):
    """Minimal router returning deterministic logits + top-k weights/indices."""

    def __init__(
        self,
        num_experts: int,
        top_k: int,
        *,
        logits_dtype: torch.dtype = torch.float32,
        routed_scaling_factor: float = 1.0,
        scoring_func: str = "sigmoid",
        fixed_indices: list[list[int]] | None = None,
    ) -> None:
        super().__init__()
        self.proj = nn.Linear(8, num_experts, bias=False)
        self.top_k = top_k
        self.logits_dtype = logits_dtype
        self.routed_scaling_factor = routed_scaling_factor
        self.scoring_func = scoring_func
        self.fixed_indices = fixed_indices
        self.last_output: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.proj(x).to(dtype=self.logits_dtype)
        probs = (
            torch.softmax(logits.float(), dim=-1)
            if self.scoring_func == "softmax"
            else torch.sigmoid(logits.float())
        )
        if self.fixed_indices is not None:
            idx = torch.tensor(self.fixed_indices, dtype=torch.long, device=x.device)
            w = probs.gather(1, idx)
        else:
            w, idx = torch.topk(probs, self.top_k, dim=-1)
        w = (w / (w.sum(dim=-1, keepdim=True) + 1e-20)) * self.routed_scaling_factor
        return logits, w.to(dtype=self.logits_dtype), idx


# ---------------------------------------------------------------------------
# F7 Tier 1: CheckpointSafeR3 Feature Coverage (E2E-F7-T1-01 .. 05)
# ---------------------------------------------------------------------------


def test_e2e_f7_t1_01_sigmoid_r3_record_replay_looped_use_reentrant_false() -> None:
    """E2E-F7-T1-01: Sigmoid R3 record & replay on 4L model (2 core layers looped 3x)."""
    bundle = build_tiny_moe_bundle(
        num_experts=16,
        top_k=4,
        hidden_size=32,
        num_hidden_layers=4,
        core_start=1,
        core_end=3,
        num_passes=3,
        scoring_func="sigmoid",
        lora_dropout=0.0,
        attach_peft=True,
        seed=11,
    )
    model = bundle["model"]
    base_model = bundle["base_model"]
    assert_zero_lora_dropout(model)

    r3 = CheckpointSafeR3(
        model,
        scoring_func="sigmoid",
        norm_topk_prob=True,
        require_routers=True,
    )
    assert r3.router_count == 4

    x = torch.tensor([[1, 3, 5, 7, 9]], dtype=torch.long)
    model.eval()
    base_model.use_checkpoint = False
    r3.start_record()
    with torch.no_grad():
        _ = model(x)
    snapshot = r3.finalize_record()

    # Looped core layers (indices 1 and 2 in router_indices) must have 3 visits (0..2)
    core_keys = r3.router_indices[1:3]
    for rk in core_keys:
        for visit in range(3):
            assert (rk, visit) in snapshot
            assert snapshot[(rk, visit)].shape == (5, 4)

    # Perturb router weights so live argmax would differ from recorded snapshot
    with torch.no_grad():
        for layer in base_model.model.language_model.layers:
            layer.mlp.gate.weight.add_(torch.randn_like(layer.mlp.gate.weight) * 2.0)

    # Initialize lora_B slightly non-zero so step-0 backward produces nonzero grads on both lora_A and lora_B,
    # and unfreeze router gate weights so router weight grads are also exercised.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name and param.requires_grad:
                param.normal_(std=0.02)
    for layer in base_model.model.language_model.layers:
        layer.mlp.gate.weight.requires_grad_(True)

    # Track exact replay indices and backward LIFO visit pop order
    observed_fwd_indices: dict[tuple[int, int], torch.Tensor] = {}
    observed_bwd_pops: dict[int, list[int]] = {rk: [] for rk in r3.router_indices}
    observed_bwd_indices: dict[int, list[torch.Tensor]] = {rk: [] for rk in r3.router_indices}

    def _capture_replay_hook(rk: int, visit_counter: list[int]):
        def _hook(_mod: nn.Module, _inp: Any, out: tuple[Any, Any, torch.Tensor]) -> None:
            if r3.phase == "forward":
                v = visit_counter[0]
                visit_counter[0] += 1
                observed_fwd_indices[(rk, v)] = out[2].detach().clone()
            else:
                # After R3 backward hook has popped: inspect stack length and replayed indices
                stack = r3.bwd_stack.get(rk, [])
                observed_bwd_pops[rk].append(len(stack))
                observed_bwd_indices[rk].append(out[2].detach().clone())

        return _hook

    extra_handles = []
    for rk, name in zip(r3.router_indices, r3.router_names, strict=True):
        mod = dict(model.named_modules())[name]
        extra_handles.append(mod.register_forward_hook(_capture_replay_hook(rk, [0])))

    try:
        model.train()
        base_model.use_checkpoint = True
        r3.start_replay(snapshot, record_bwd=True)
        out = model(x)
        # Forward must replay identical recorded IDs despite perturbed router weights
        for key, rec_tensor in snapshot.items():
            assert torch.equal(observed_fwd_indices[key], rec_tensor)
        for rk in core_keys:
            assert r3.bwd_stack[rk] == [0, 1, 2]

        r3.set_phase("backward")
        loss = out.logits.float().pow(2).mean()
        loss.backward()
        r3.verify_bwd_empty()

        # Backward recomputation under use_reentrant=False drains LIFO: len goes 2 -> 1 -> 0
        # and replayed index tensors match [visit 2, visit 1, visit 0] in exact LIFO order.
        for rk in core_keys:
            assert observed_bwd_pops[rk] == [2, 1, 0]
            assert not torch.equal(snapshot[(rk, 0)], snapshot[(rk, 2)])
            expected_bwd_seq = [snapshot[(rk, 2)], snapshot[(rk, 1)], snapshot[(rk, 0)]]
            assert len(observed_bwd_indices[rk]) == len(expected_bwd_seq)
            for actual_idx, expected_idx in zip(
                observed_bwd_indices[rk], expected_bwd_seq, strict=True
            ):
                assert torch.equal(actual_idx, expected_idx)
        for rk in r3.router_indices:
            if rk not in core_keys:
                assert len(observed_bwd_indices[rk]) == 1
                assert torch.equal(observed_bwd_indices[rk][0], snapshot[(rk, 0)])

        lora_grads = [
            p.grad for n, p in model.named_parameters() if "lora_" in n and p.requires_grad
        ]
        router_grads = [
            layer.mlp.gate.weight.grad for layer in base_model.model.language_model.layers
        ]
        assert lora_grads and all(
            g is not None and torch.isfinite(g).all() and g.abs().sum() > 0 for g in lora_grads
        )
        assert all(
            g is not None and torch.isfinite(g).all() and g.abs().sum() > 0 for g in router_grads
        )
    finally:
        for h in extra_handles:
            h.remove()
        r3.remove()


def test_e2e_f7_t1_02_softmax_r3_replay_scaling_and_bf16_cast() -> None:
    """E2E-F7-T1-02: Softmax R3 replay with routed_scaling_factor=2.5 and BF16 logits cast."""

    class _QwenLikeRouter(_ControlledRouter):
        pass

    _QwenLikeRouter.__name__ = "Qwen3_5MoeTopKRouter"

    class _Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate = _QwenLikeRouter(
                num_experts=16,
                top_k=4,
                logits_dtype=torch.bfloat16,
                routed_scaling_factor=2.5,
                scoring_func="softmax",
            )

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return self.gate(x)

    net = _Net()
    r3 = CheckpointSafeR3(
        net,
        scoring_func="softmax",
        norm_topk_prob=True,
        cast_weights_to_logits_dtype=True,
        require_routers=True,
    )
    try:
        x1 = torch.randn(4, 8)
        r3.start_record()
        with torch.no_grad():
            _, _, orig_idx = net(x1)
        snap = r3.finalize_record()

        x2 = torch.randn(4, 8, requires_grad=True)
        r3.start_replay(snap, record_bwd=False)
        logits, new_weights, out_idx = net(x2)
        assert logits.dtype == torch.bfloat16
        assert new_weights.dtype == torch.bfloat16
        assert torch.equal(out_idx, orig_idx)

        scores = torch.softmax(logits.float(), dim=-1)
        expected = scores.gather(1, orig_idx)
        expected = (expected / (expected.sum(dim=-1, keepdim=True) + 1e-20)) * 2.5
        expected = expected.to(torch.bfloat16)
        assert torch.equal(new_weights, expected)

        new_weights.float().sum().backward()
        assert net.gate.proj.weight.grad is not None
        assert torch.isfinite(net.gate.proj.weight.grad).all()
    finally:
        r3.remove()


@pytest.mark.parametrize("num_experts,max_id", [(288, 287), (384, 383)])
def test_e2e_f7_t1_03_gt256_experts_uint16_replay_288_and_384(
    num_experts: int, max_id: int
) -> None:
    """E2E-F7-T1-03: >256 experts (288 and 384) uint16 R3 replay without modulo-256 wrap."""
    bundle = build_tiny_moe_bundle(
        num_experts=num_experts,
        top_k=8,
        hidden_size=16,
        intermediate_size=16,
        num_hidden_layers=2,
        num_passes=1,
        lora_dropout=0.0,
        attach_peft=False,
        seed=23,
    )
    model = bundle["model"]
    r3 = CheckpointSafeR3(model, scoring_func="sigmoid", norm_topk_prob=True, strict_length=True)
    try:
        layout = MoERoutingLayout(
            num_hidden_layers=2,
            core_start=0,
            core_end=2,
            num_passes=1,
            num_experts=num_experts,
            num_experts_per_tok=8,
        )
        assert layout.routed_experts_dtype_name == "uint16"
        # Include boundary IDs 257 and max_id (287 or 383)
        raw_u16 = np.array(
            [
                [
                    [0, 1, 2, 3, 255, 256, 257, max_id],
                    [10, 20, 30, 40, 256, 257, max_id - 1, max_id],
                ]
                for _ in range(5)
            ],
            dtype=np.uint16,
        )
        snap = vllm_routed_experts_to_r3_snapshot(
            raw_u16, router_keys_by_layer=r3.router_indices, layout=layout, as_torch=True
        )
        stats = CheckpointSafeR3.snapshot_stats(snap)
        assert stats == {"router_visits": 2, "min_seq_len": 5, "max_seq_len": 5}

        captured: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        handles = []
        for name in r3.router_names:
            mod = dict(model.named_modules())[name]
            handles.append(mod.register_forward_hook(lambda _m, _i, o: captured.append(o)))

        try:
            r3.start_replay(snap, record_bwd=False)
            x = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
            with torch.no_grad():
                _ = model(x)
        finally:
            for h in handles:
                h.remove()

        assert len(captured) == 2
        for visit_idx, (logits, new_w, out_idx) in enumerate(captured):
            assert 257 in out_idx.tolist()[0]
            assert max_id in out_idx.tolist()[0]
            expected_idx = torch.tensor(raw_u16[:, visit_idx, :].astype(np.int64))
            assert torch.equal(out_idx, expected_idx)
            scores = torch.sigmoid(logits.float())
            exp_w = scores.gather(1, expected_idx)
            exp_w = exp_w / (exp_w.sum(dim=-1, keepdim=True) + 1e-20)
            assert torch.allclose(new_w.float(), exp_w, atol=1e-6)
    finally:
        r3.remove()


def test_e2e_f7_t1_04_order_invariant_flips_and_forward_only_counting() -> None:
    """E2E-F7-T1-04: Permuted same-set top-k counts 0 flips; backward recompute does not double-count."""

    class _InklingRouter(_ControlledRouter):
        pass

    _InklingRouter.__name__ = "Inkling2LoopTopKRouter"

    class _CheckpointedNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate = _InklingRouter(
                num_experts=16,
                top_k=2,
                fixed_indices=[[0, 1], [2, 3], [4, 5], [6, 7]],
            )

        def _block(self, h: torch.Tensor) -> torch.Tensor:
            _, w, _ = self.gate(h)
            return h * (1.0 + w.sum(dim=-1, keepdim=True))

        def forward(self, h: torch.Tensor) -> torch.Tensor:
            return torch.utils.checkpoint.checkpoint(self._block, h, use_reentrant=False)

    net = _CheckpointedNet()
    r3 = CheckpointSafeR3(net, scoring_func="sigmoid", require_routers=True)
    try:
        rk = r3.router_indices[0]
        # Slot 0: exact [0, 1]; Slot 1: permuted same-set [3, 2]; Slots 2 & 3: real flips
        snap = {(rk, 0): torch.tensor([[0, 1], [3, 2], [4, 8], [9, 10]], dtype=torch.long)}
        r3.start_replay(snap, record_bwd=True)
        x = torch.randn(4, 8, requires_grad=True)
        out = net(x)
        assert r3.router_flips_observed == 2
        assert r3.router_total_slots == 4

        r3.set_phase("backward")
        out.pow(2).sum().backward()
        r3.verify_bwd_empty()
        # Backward recomputation must NOT increment flip counters
        assert r3.router_flips_observed == 2
        assert r3.router_total_slots == 4
    finally:
        r3.remove()


def test_e2e_f7_t1_05_multistep_autoregressive_decode_record_and_strict_length() -> None:
    """E2E-F7-T1-05: Record prefill (P=5) + 3 decode steps (P+C-1=8) and replay seq_len 8 & 9."""
    bundle = build_tiny_moe_bundle(num_experts=16, top_k=2, num_hidden_layers=2, attach_peft=False)
    model = bundle["model"]
    r3 = CheckpointSafeR3(model, strict_length=True, require_routers=True)
    try:
        r3.start_record()
        with torch.no_grad():
            _ = model(torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long))  # prefill P=5
            for tok in (6, 7, 8):  # 3 decode steps -> total 8 rows
                _ = model(torch.tensor([[tok]], dtype=torch.long))
        snap = r3.finalize_record()
        stats = CheckpointSafeR3.snapshot_stats(snap)
        assert stats == {"router_visits": 2, "min_seq_len": 8, "max_seq_len": 8}

        captured: list[torch.Tensor] = []
        mod0 = dict(model.named_modules())[r3.router_names[0]]
        h = mod0.register_forward_hook(lambda _m, _i, o: captured.append(o[2].detach().clone()))
        try:
            for seq_len in (8, 9):
                captured.clear()
                r3.start_replay(snap, record_bwd=False)
                with torch.no_grad():
                    _ = model(torch.arange(1, seq_len + 1, dtype=torch.long).unsqueeze(0))
                assert captured[0].shape == (seq_len, 2)
                assert torch.equal(captured[0][:8], snap[(r3.router_indices[0], 0)])
        finally:
            h.remove()
    finally:
        r3.remove()


# ---------------------------------------------------------------------------
# F7 Tier 2: Boundary & Negative Testing (E2E-F7-T2-01 .. 05)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "num_experts,max_id,use_u16",
    [
        (255, 254, False),
        (256, 255, False),
        (257, 256, True),
        (288, 287, True),
        (384, 383, True),
        (65535, 65534, True),
    ],
)
def test_e2e_f7_t2_01_expert_id_boundaries_255_to_65535(
    num_experts: int, max_id: int, use_u16: bool
) -> None:
    """E2E-F7-T2-01: Expert ID boundaries 255, 256, 257, 288, 384, 65535 replay accurately."""

    class _BoundaryRouter(_ControlledRouter):
        pass

    _BoundaryRouter.__name__ = "Inkling2TopKRouter"

    class _RouterWrap(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate = _BoundaryRouter(num_experts=num_experts, top_k=2)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return self.gate(x)

    net = _RouterWrap()
    r3 = CheckpointSafeR3(net, require_routers=True)
    try:
        rk = r3.router_indices[0]
        raw_np = np.array(
            [[0, max_id], [1, max_id - 1]],
            dtype=(np.uint16 if use_u16 else np.uint8),
        )
        snap = {(rk, 0): torch.tensor(raw_np.astype(np.int64), dtype=torch.long)}
        r3.start_replay(snap, record_bwd=False)
        x = torch.randn(2, 8)
        with torch.no_grad():
            logits, w, idx = net(x)
        assert int(idx.max().item()) == max_id
        scores = torch.sigmoid(logits.float())
        exp_w = scores.gather(1, idx)
        exp_w = exp_w / (exp_w.sum(dim=-1, keepdim=True) + 1e-20)
        assert torch.allclose(w.float(), exp_w, atol=1e-6)
    finally:
        r3.remove()


def test_e2e_f7_t2_02_nonzero_lora_dropout_rejected() -> None:
    """E2E-F7-T2-02: assert_zero_lora_dropout rejects nonzero peft_config or module dropout."""
    bundle = build_tiny_moe_bundle(lora_dropout=0.05, attach_peft=True)
    with pytest.raises(RuntimeError, match="lora_dropout|default"):
        assert_zero_lora_dropout(bundle["model"])

    class _DropoutSubmod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lora_dropout = nn.Dropout(p=0.1)

    with pytest.raises(RuntimeError, match="lora_dropout"):
        assert_zero_lora_dropout(_DropoutSubmod())


def test_e2e_f7_t2_03_bwd_stack_underflow_and_undrained_leftover() -> None:
    """E2E-F7-T2-03: R3 backward LIFO stack underflow and undrained leftover raise R3Error."""
    bundle = build_tiny_moe_bundle(
        num_experts=16,
        top_k=2,
        num_hidden_layers=1,
        num_passes=2,
        core_start=0,
        core_end=1,
        attach_peft=False,
    )
    model = bundle["model"]
    r3 = CheckpointSafeR3(model, require_routers=True)
    try:
        rk = r3.router_indices[0]
        snap = {
            (rk, 0): torch.zeros(3, 2, dtype=torch.long),
            (rk, 1): torch.zeros(3, 2, dtype=torch.long),
        }
        x = torch.tensor([[1, 2, 3]], dtype=torch.long)

        # (a) Stack underflow: set_phase('backward') without prior record_bwd=True forward
        r3.start_replay(snap, record_bwd=False)
        r3.set_phase("backward")
        with pytest.raises(R3Error, match="underflow"):
            with torch.no_grad():
                _ = model(x)

        # (b) Undrained leftover: 2 forward visits with record_bwd=True, backward only once
        r3.start_replay(snap, record_bwd=True)
        with torch.no_grad():
            _ = model(x)
        assert len(r3.bwd_stack[rk]) == 2
        with pytest.raises(R3Error, match="not drained"):
            r3.verify_bwd_empty()
    finally:
        r3.remove()


def test_e2e_f7_t2_04_sequence_length_and_topk_mismatch_strict_length() -> None:
    """E2E-F7-T2-04: strict_length=True allows seq_len-1 and seq_len; rejects shorter/longer/topk."""
    bundle = build_tiny_moe_bundle(num_experts=16, top_k=8, num_hidden_layers=1, attach_peft=False)
    model = bundle["model"]
    r3 = CheckpointSafeR3(model, strict_length=True, require_routers=True)
    try:
        rk = r3.router_indices[0]
        x7 = torch.arange(1, 8, dtype=torch.long).unsqueeze(0)  # seq_len = 7

        for rec_len in (5, 8):
            r3.start_replay({(rk, 0): torch.zeros(rec_len, 8, dtype=torch.long)})
            with pytest.raises(R3Error, match="incompatible"):
                with torch.no_grad():
                    _ = model(x7)

        r3.start_replay({(rk, 0): torch.zeros(7, 4, dtype=torch.long)})
        with pytest.raises(R3Error, match="top-k width mismatch"):
            with torch.no_grad():
                _ = model(x7)

        for valid_len in (6, 7):
            r3.start_replay({(rk, 0): torch.zeros(valid_len, 8, dtype=torch.long)})
            with torch.no_grad():
                _ = model(x7)
    finally:
        r3.remove()


def test_e2e_f7_t2_05_missing_routers_empty_snapshot_and_bad_outputs() -> None:
    """E2E-F7-T2-05: Missing routers, empty snapshot, non-3-tuple router output, bad args."""
    dense = nn.Sequential(nn.Linear(8, 8))
    with pytest.raises(ValueError, match="No MoE top-k router"):
        CheckpointSafeR3(dense, require_routers=True)

    bundle = build_tiny_moe_bundle(num_experts=16, top_k=2, num_hidden_layers=1, attach_peft=False)
    r3 = CheckpointSafeR3(bundle["model"], require_routers=True)
    try:
        with pytest.raises(R3Error, match="empty"):
            r3.start_replay({})
        with pytest.raises(ValueError, match="phase"):
            r3.set_phase("eval")
    finally:
        r3.remove()

    with pytest.raises(ValueError, match="scoring_func"):
        CheckpointSafeR3(bundle["model"], scoring_func="tanh")  # type: ignore[arg-type]

    class _BadTupleRouter(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return x, x

    _BadTupleRouter.__name__ = "Inkling2TopKRouter"
    bad_net = nn.Sequential(_BadTupleRouter())
    r3_bad = CheckpointSafeR3(bad_net, require_routers=True)
    try:
        r3_bad.start_record()
        with pytest.raises(R3Error, match="3-tuple"):
            with torch.no_grad():
                _ = bad_net(torch.randn(2, 8))
    finally:
        r3_bad.remove()


# ---------------------------------------------------------------------------
# F8 Tier 1: Dr. GRPO, TIS, Parity Gate, Worker, Checkpoint, Spool (01..06)
# ---------------------------------------------------------------------------


def test_e2e_f8_t1_01_moe_routing_layout_npy_and_r3_bijections() -> None:
    """E2E-F8-T1-01: Looped, non-looped, and hybrid MoERoutingLayout .npy + R3 bijections."""
    assert INKLING2_MINI_LAYOUT.routed_experts_dtype_name == "uint8"
    assert QWEN35_MOE_35B_LAYOUT.routed_experts_dtype_name == "uint8"
    assert GLM5_FLASH_LAYOUT.routed_experts_dtype_name == "uint16"
    assert GLM5_FLASH_LAYOUT.num_moe_layers == 42
    assert GLM5_FLASH_LAYOUT.num_layer_visits == 45

    for layout in (INKLING2_MINI_LAYOUT, QWEN35_MOE_35B_LAYOUT, GLM5_FLASH_LAYOUT):
        for v in range(layout.num_layer_visits):
            lid, pid = layout.visit_to_layer_pass(v)
            assert v in layout.layer_visit_ids(lid)
            assert (
                0 <= pid < (layout.num_passes if layout.core_start <= lid < layout.core_end else 1)
            )

    # Test looped (u8) and hybrid dense+MoE (u16) full round-trip
    t_fwd = 4
    for layout in (INKLING2_MINI_LAYOUT, GLM5_FLASH_LAYOUT):
        eid_hi = min(layout.num_experts - 1, 275 if layout.num_experts > 256 else 101)
        arr = [
            [
                [
                    (eid_hi if k == 0 else (t + v + k) % layout.num_experts)
                    for k in range(layout.num_experts_per_tok)
                ]
                for v in range(layout.num_layer_visits)
            ]
            for t in range(t_fwd)
        ]
        raw = encode_npy_bytes_u16(arr) if layout.num_experts > 256 else encode_npy_bytes_u8(arr)
        shape, descr, flat = decode_npy_bytes(raw)
        assert shape == (t_fwd, layout.num_layer_visits, layout.num_experts_per_tok)
        assert descr == ("<u2" if layout.num_experts > 256 else "|u1")
        assert len(flat) == t_fwd * layout.num_layer_visits * layout.num_experts_per_tok

        b64 = base64.b64encode(raw).decode("ascii")
        dec_shape, nested = decode_routed_experts_b64(b64)
        assert dec_shape == shape

        router_keys = list(range(100, 100 + layout.num_moe_layers))
        snap = vllm_routed_experts_to_r3_snapshot(
            nested, router_keys_by_layer=router_keys, layout=layout
        )
        assert len(snap) == sum(
            len(layout.layer_visit_ids(lid)) for lid in layout.effective_moe_layer_ids
        )
        reconstructed = r3_snapshot_to_vllm_routed_experts(
            snap, router_keys_by_layer=router_keys, layout=layout
        )
        moe_set = set(layout.effective_moe_layer_ids)
        for t in range(t_fwd):
            for v in range(layout.num_layer_visits):
                lid, _ = layout.visit_to_layer_pass(v)
                if lid in moe_set:
                    assert reconstructed[t][v] == arr[t][v]
                else:
                    assert reconstructed[t][v] == [0] * layout.num_experts_per_tok


def test_e2e_f8_t1_02_tis_and_dr_grpo_loss_parity_with_reference() -> None:
    """E2E-F8-T1-02: tis_clipped_policy_loss & dr_grpo_sequence_loss match float64 reference."""
    torch.manual_seed(7)
    new_lp = (torch.randn(4, 10, dtype=torch.float64) - 2.0).requires_grad_(True)
    old_lp = new_lp.detach() + torch.randn(4, 10, dtype=torch.float64) * 0.15
    beh_lp = old_lp.detach() + torch.randn(4, 10, dtype=torch.float64) * 0.25
    advs = [1.2, -0.8, 0.4, -0.8]
    masks = torch.tensor(
        [
            [1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
        ],
        dtype=torch.bool,
    )

    for mode in ("tis_clipped_pg", "mis_clipped_pg"):
        loss_t, m_t = tis_clipped_policy_loss(
            new_lp, old_lp, beh_lp, advs, masks, clip_epsilon=0.2, tis_cap=2.0, mode=mode
        )
        loss_ref, m_ref = tis_clipped_policy_loss_reference(
            new_lp.detach().tolist(),
            old_lp.tolist(),
            beh_lp.tolist(),
            advs,
            masks.tolist(),
            clip_epsilon=0.2,
            tis_cap=2.0,
            mode=mode,
        )
        assert abs(float(loss_t.item()) - loss_ref) <= 1e-6
        for k, v in m_ref.items():
            assert abs(m_t[k] - v) <= 1e-6

    # When behavior == learner_old, TIS matches clipped_policy_loss
    old_req = old_lp.detach().clone().requires_grad_(True)
    beh_req = old_lp.detach().clone().requires_grad_(True)
    adv_t = torch.tensor(advs, dtype=torch.float64)
    loss_tis_eq, m_tis_eq = tis_clipped_policy_loss(
        new_lp, old_req, beh_req, adv_t, masks, clip_epsilon=0.2, tis_cap=2.0, mode="tis_clipped_pg"
    )
    loss_base, m_base = clipped_policy_loss(new_lp, old_lp, adv_t, masks, clip_epsilon=0.2)
    assert abs(float(loss_tis_eq.item()) - float(loss_base.item())) <= 1e-6
    assert abs(m_tis_eq["unclipped_loss"] - m_base["unclipped_loss"]) <= 1e-6

    loss_tis_eq.backward()
    assert new_lp.grad is not None and new_lp.grad.abs().sum() > 0
    assert old_req.grad is None
    assert beh_req.grad is None

    # dr_grpo_sequence_loss vs reference across token_norm & tis_mode
    n_t = (torch.randn(8, dtype=torch.float64) - 1.5).requires_grad_(True)
    o_t = (n_t.detach() + 0.05).requires_grad_(True)
    b_t = (o_t.detach() - 0.1).requires_grad_(True)
    n_1 = (torch.randn(8, dtype=torch.float64) - 1.7).requires_grad_(True)
    r_1 = (n_1.detach() + 0.03).requires_grad_(True)
    for token_norm in ("fixed_budget", "seq_mean"):
        for tis_mode in ("clipped", "off"):
            l_pt, m_pt = dr_grpo_sequence_loss(
                new_logprobs_temp=n_t,
                learner_old_logprobs_temp=o_t,
                behavior_logprobs=b_t,
                new_logprobs_t1=n_1,
                ref_logprobs_t1=r_1,
                advantage=0.75,
                kl_coef=0.02,
                tis_cap=2.0,
                tis_mode=tis_mode,
                token_norm=token_norm,
                max_tokens=64,
                batch_denom=8,
            )
            m_ref = dr_grpo_sequence_loss_reference(
                new_logprobs_temp=n_t.detach().tolist(),
                learner_old_logprobs_temp=o_t.detach().tolist(),
                behavior_logprobs=b_t.detach().tolist(),
                new_logprobs_t1=n_1.detach().tolist(),
                ref_logprobs_t1=r_1.detach().tolist(),
                advantage=0.75,
                kl_coef=0.02,
                tis_cap=2.0,
                tis_mode=tis_mode,
                token_norm=token_norm,
                max_tokens=64,
                batch_denom=8,
            )
            for k, v in m_ref.items():
                assert abs(m_pt[k] - v) <= 1e-6
    l_pt.backward()
    assert n_t.grad is not None and n_1.grad is not None
    assert o_t.grad is None and b_t.grad is None and r_1.grad is None


def test_e2e_f8_t1_03_cross_engine_parity_diagnostics_all_modes() -> None:
    """E2E-F8-T1-03: cross_engine_parity_diagnostics passes in strict, tis, and mis modes."""
    beh = [-1.0, -1.5, -2.0, -0.5]
    diag_strict = cross_engine_parity_diagnostics(
        beh,
        [-1.002, -1.498, -2.002, -0.502],
        OffPolicyCorrectionConfig(mode="strict_parity"),
    )
    assert diag_strict["passed"] is True
    assert diag_strict["failure_reasons"] == []
    assert diag_strict["max_abs_error"] == pytest.approx(0.002)

    lrn = [b + 0.05 for b in beh]
    expected_rho = math.exp(0.05)
    expected_k3 = (expected_rho - 1.0) - 0.05
    for mode in ("tis_clipped_pg", "mis_clipped_pg"):
        diag = cross_engine_parity_diagnostics(beh, lrn, OffPolicyCorrectionConfig(mode=mode))
        assert diag["passed"] is True
        assert diag["failure_reasons"] == []
        assert diag["k3_kl"] == pytest.approx(expected_k3, rel=1e-9)
        assert diag["p95_abs_error"] == pytest.approx(0.05)
        assert diag["rho_mean"] == pytest.approx(expected_rho, rel=1e-9)
        assert diag["tis_clipped_fraction"] == 0.0


def test_e2e_f8_t1_04_vllm_worker_http_endpoints_u16_ipc(tmp_path: Path) -> None:
    """E2E-F8-T1-04: VLLMGRPOEngine loopback HTTP /health, /generate (u16), /probe, /shutdown."""
    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()
    (weights_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "glm5_next",
                "num_hidden_layers": 45,
                "num_experts": 288,
                "num_experts_per_tok": 8,
                "first_k_dense_replace": 3,
            }
        ),
        encoding="utf-8",
    )

    class _FakeLLM:
        def generate(self, inputs: list[dict[str, Any]], sp: Any, **kwargs: Any) -> list[Any]:
            lora_req = kwargs.get("lora_request")
            adapter_name = getattr(lora_req, "adapter_name", "base")
            shift = -0.2 if adapter_name == "adapter-b" else 0.0
            outs = []
            for _ in inputs:
                prompt_ids = [10, 11, 12]
                tok_ids = [21, 22, 154827]
                t_total = len(prompt_ids) + len(tok_ids) - 1
                routed = np.full((t_total, 45, 8), 275, dtype=np.int64)
                cands = []
                for _ in range(int(sp["n"])):
                    lps = [{tok: SimpleNamespace(logprob=-0.4 + shift)} for tok in tok_ids]
                    cands.append(
                        SimpleNamespace(
                            token_ids=tok_ids,
                            finish_reason="stop",
                            text="<think>plan</think>42",
                            logprobs=lps,
                            routed_experts=routed,
                            weight_versions=["v1"],
                        )
                    )
                outs.append(SimpleNamespace(prompt_token_ids=prompt_ids, outputs=cands))
            return outs

    engine = VLLMGRPOEngine(
        weights=weights_dir,
        model_family="glm5_next",
        moe_layout=GLM5_FLASH_LAYOUT,
        llm=_FakeLLM(),
        lora_request_factory=lambda name, int_id, path: SimpleNamespace(
            adapter_name=name, int_id=int_id, path=path
        ),
        sampling_params_factory=lambda **kw: dict(kw),
    )
    shutdown_event = threading.Event()
    server = HTTPServer(("127.0.0.1", 0), make_handler(engine, shutdown_event))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = int(server.server_address[1])
    base = f"http://127.0.0.1:{port}"
    try:
        code, health = _http_get_json(f"{base}/health")
        assert code == 200
        assert health["model_family"] == "glm5_next"
        assert health["enable_return_routed_experts"] is True

        ipc_dir = tmp_path / "ipc"
        code, gen = _http_post_json(
            f"{base}/generate",
            {
                "step": 1,
                "policy_version": 0,
                "model_family": "glm5_next",
                "group_size": 2,
                "routed_ipc_dir": str(ipc_dir),
                "tasks": [
                    {
                        "task_id": "t1",
                        "prompt_text": "Solve 1+1",
                        "expected_prompt_token_ids": [10, 11, 12],
                    }
                ],
            },
        )
        assert code == 200
        cand = gen["tasks"][0]["candidates"][0]
        npy_path = Path(cand["routed_experts_path"])
        assert npy_path.is_file()
        shape, descr, flat = decode_npy_bytes(npy_path.read_bytes())
        assert shape == (5, 45, 8)
        assert descr == "<u2"
        assert all(val == 275 for val in flat)

        code, probe = _http_post_json(
            f"{base}/probe",
            {
                "prompt_text": "probe",
                "adapter_a": {"name": "adapter-a", "int_id": 1, "dir": str(tmp_path / "a")},
                "adapter_b": {"name": "adapter-b", "int_id": 2, "dir": str(tmp_path / "b")},
            },
        )
        assert code == 200
        assert probe["logprobs_changed"] is True
        assert probe["max_abs_logprob_diff"] == pytest.approx(0.2)

        assert not shutdown_event.is_set()
        code, sd = _http_post_json(f"{base}/shutdown", {})
        assert code == 200
        assert sd["status"] == "shutting_down"
        assert shutdown_event.is_set()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_e2e_f8_t1_05_atomic_step_boundary_checkpoints_save_inspect_load(tmp_path: Path) -> None:
    """E2E-F8-T1-05: Both rl_lora.checkpoint and vllm_train checkpoints restore weights, opt, sched, RNG, cursor."""
    # Part A: rl_lora.checkpoint
    bundle_a = build_tiny_moe_bundle(num_experts=8, top_k=2, num_hidden_layers=1, attach_peft=True)
    model_a = bundle_a["model"]
    trainable_a = [p for p in model_a.parameters() if p.requires_grad]
    opt_a = torch.optim.AdamW(trainable_a, lr=1e-3)
    loss_a = model_a(torch.tensor([[1, 2, 3]])).logits.float().pow(2).mean()
    loss_a.backward()
    opt_a.step()
    opt_a.zero_grad(set_to_none=True)

    random.seed(101)
    np.random.seed(102)
    torch.manual_seed(103)
    expected_py = random.random()
    expected_np = float(np.random.random())
    expected_th = float(torch.rand(1).item())
    # Re-seed to exact save point
    random.seed(101)
    np.random.seed(102)
    torch.manual_seed(103)
    saved_weights_a = {
        k: v.detach().clone() for k, v in model_a.named_parameters() if v.requires_grad
    }
    saved_opt_a = copy.deepcopy(opt_a.state_dict())

    id_a = {"workflow": "rl_lora", "seed": 101}
    state_a = {"step": 1, "policy_version": 1, "order": [0, 1, 2], "cursor": 2}
    ckpt_a = save_checkpoint(tmp_path / "ckpt_a", model_a, opt_a, state=state_a, identity=id_a)
    inspected_a = inspect_checkpoint(ckpt_a, expected_identity=id_a)
    assert inspected_a["state"] == state_a

    # Mutate live state
    with torch.no_grad():
        for p in trainable_a:
            p.add_(5.0)
    opt_a.state.clear()
    random.seed(999)
    np.random.seed(999)
    torch.manual_seed(999)

    restored_state_a = load_checkpoint(ckpt_a, model_a, opt_a, expected_identity=id_a)
    assert restored_state_a == state_a
    for k, v in model_a.named_parameters():
        if v.requires_grad:
            assert torch.equal(v, saved_weights_a[k])
    assert random.random() == expected_py
    assert float(np.random.random()) == expected_np
    assert float(torch.rand(1).item()) == expected_th
    assert len(opt_a.state) == len(saved_opt_a["state"])

    # Part B: vllm_train checkpoint with ref_adapter + LambdaLR
    from transformers import PretrainedConfig

    bundle_b = build_tiny_moe_bundle(num_experts=8, top_k=2, num_hidden_layers=1, attach_peft=True)
    model_b = bundle_b["model"]
    model_b.get_base_model().config = PretrainedConfig(**vars(bundle_b["config"]))
    tmp_ref = tmp_path / "tmp_ref"
    model_b.save_pretrained(tmp_ref, safe_serialization=True)
    model_b.load_adapter(str(tmp_ref), adapter_name="ref", is_trainable=False)
    model_b.set_adapter("default")

    trainable_b = [p for n, p in model_b.named_parameters() if p.requires_grad]
    opt_b = torch.optim.AdamW(trainable_b, lr=1e-3)
    sched_b = torch.optim.lr_scheduler.LambdaLR(
        opt_b,
        lr_lambda=lambda s: cosine_warmup_lr_multiplier(
            s, total_steps=4, warmup_steps=1, lr=1e-3, min_lr=1e-4
        ),
    )
    model_b(torch.tensor([[1, 2, 3]])).logits.float().pow(2).mean().backward()
    opt_b.step()
    sched_b.step()
    opt_b.zero_grad(set_to_none=True)

    args_b = SimpleNamespace(
        model="fake",
        model_family="inkling2_loop",
        revision=PIN_REV,
        steps=4,
        batch_tasks=2,
        group_size=2,
        max_tokens=32,
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        reasoning_effort="0.2",
        enable_thinking=None,
        fp8_mode="auto",
        image_resolution="native",
        lr=1e-3,
        min_lr=1e-4,
        warmup_steps=1,
        kl_coef=0.02,
        clip_epsilon=0.2,
        tis_cap=2.0,
        max_grad_norm=1.0,
        advantage_norm="dr_grpo",
        resolved_token_norm="fixed_budget",
        r3_mode="replay",
        tis_mode="clipped",
        parity_gate="fail",
        precision="fp32",
        seed=42,
    )
    targets_b = sorted(
        k.rsplit(".lora_", 1)[0].removeprefix("base_model.model.")
        for k in model_b.state_dict()
        if ".lora_" in k and ".ref." not in k
    )
    id_b = build_training_identity(
        args_b,  # type: ignore[arg-type]
        curriculum_sha256="c" * 64,
        ref_mode="ref_adapter",
        init_adapter_sha256="d" * 64,
        lora_rank=4,
        lora_alpha=8,
        target_modules=targets_b,
    )
    state_b = {
        "global_step": 1,
        "policy_version": 1,
        "optimizer_steps": 1,
        "curriculum_cursor": 2,
        "curriculum_order": [1, 0, 2, 3],
        "epoch": 0,
        "ref_mode": "ref_adapter",
        "init_adapter_sha256": "d" * 64,
    }
    saved_weights_b = {
        k: v.detach().clone() for k, v in model_b.named_parameters() if v.requires_grad
    }
    ckpt_b, _ = save_vllm_grpo_checkpoint(
        tmp_path / "ckpt_b",
        model=model_b,
        optimizer=opt_b,
        scheduler=sched_b,
        state=state_b,
        identity=id_b,
        family="inkling2_loop",
    )
    inspected_b = inspect_vllm_grpo_checkpoint(ckpt_b, expected_identity=id_b)
    assert inspected_b["manifest"]["has_ref_adapter"] is True

    with torch.no_grad():
        for p in trainable_b:
            p.zero_()
    sched_b.last_epoch = 0

    restored_b = load_vllm_grpo_checkpoint(
        ckpt_b,
        model=model_b,
        optimizer=opt_b,
        scheduler=sched_b,
        expected_identity=id_b,
        family="inkling2_loop",
    )
    assert restored_b["state"]["curriculum_cursor"] == 2
    assert sched_b.last_epoch == 1
    for k, v in model_b.named_parameters():
        if v.requires_grad:
            assert torch.equal(v, saved_weights_b[k])


def test_e2e_f8_t1_06_transport_atomic_spool_round_trip(tmp_path: Path) -> None:
    """E2E-F8-T1-06: transport.py atomic spool request/response round-trip."""
    out_dir = tmp_path / "spool_out"
    out_dir.mkdir()
    stop_evt = threading.Event()
    observed_reqs: list[dict[str, Any]] = []

    def _responder() -> None:
        req_dir = out_dir / "reward_requests"
        resp_dir = out_dir / "reward_responses"
        while not stop_evt.is_set():
            if req_dir.is_dir():
                for p in sorted(req_dir.glob("*.json")):
                    resp_p = resp_dir / p.name
                    if resp_p.exists():
                        continue
                    req_doc = json.loads(p.read_text(encoding="utf-8"))
                    validate_request(req_doc)
                    observed_reqs.append(req_doc)
                    resp_doc = {
                        "request_id": req_doc["request_id"],
                        "request_sha256": req_doc["request_sha256"],
                        "step": req_doc["step"],
                        "policy_version": req_doc["policy_version"],
                        "task_id": req_doc["task_id"],
                        "controls_passed": True,
                        "provenance": {"evaluator_identity": EVAL_SHA},
                        "results": [
                            {
                                "candidate_id": c["candidate_id"],
                                "reward": float(idx % 2),
                                "passed": bool(idx % 2),
                                "attribution": "model",
                            }
                            for idx, c in enumerate(req_doc["candidates"])
                        ],
                    }
                    tmp_resp = resp_dir / f".{p.name}.tmp"
                    tmp_resp.write_text(json.dumps(resp_doc), encoding="utf-8")
                    tmp_resp.replace(resp_p)
            time.sleep(0.02)

    t = threading.Thread(target=_responder, daemon=True)
    t.start()
    try:
        req_payload = {
            "step": 1,
            "policy_version": 0,
            "task_id": "task-001",
            "candidates": [{"candidate_id": f"c-{i}", "completion": f"ans-{i}"} for i in range(4)],
        }
        resp = request_rewards(out_dir, req_payload, timeout=5.0)
        assert len(observed_reqs) == 1
        assert len(observed_reqs[0]["request_id"]) == 32
        assert len(observed_reqs[0]["request_sha256"]) == 64
        assert [r["reward"] for r in resp["results"]] == [0.0, 1.0, 0.0, 1.0]
    finally:
        stop_evt.set()
        t.join(timeout=2.0)


# ---------------------------------------------------------------------------
# F8 Tier 2: Boundary & Negative Testing (E2E-F8-T2-01 .. 06)
# ---------------------------------------------------------------------------


def test_e2e_f8_t2_01_expert_count_codec_and_range_boundaries() -> None:
    """E2E-F8-T2-01: 256/257/65535/65536 capacity boundaries & out-of-range IDs before narrowing."""
    assert (
        MoERoutingLayout(num_experts=256, num_experts_per_tok=2).routed_experts_dtype_name
        == "uint8"
    )
    assert (
        MoERoutingLayout(num_experts=257, num_experts_per_tok=2).routed_experts_dtype_name
        == "uint16"
    )
    assert (
        MoERoutingLayout(num_experts=65535, num_experts_per_tok=2).routed_experts_dtype_name
        == "uint16"
    )

    # MoERoutingLayout(num_experts=65536) succeeds in __post_init__, fails in codecs/coercion
    layout_65536 = MoERoutingLayout(
        num_hidden_layers=1,
        core_start=0,
        core_end=1,
        num_passes=1,
        num_experts=65536,
        num_experts_per_tok=2,
    )
    arr_ok = np.array([[[0, 1]]], dtype=np.int64)
    with pytest.raises(ValueError, match="65535"):
        coerce_routed_experts_dtype(arr_ok, np, layout_65536)

    with pytest.raises(ValueError, match="uint8"):
        encode_npy_bytes_u8([[[256]]])
    with pytest.raises(ValueError, match="uint16"):
        encode_npy_bytes_u16([[[65536]]])

    # Out-of-range expert IDs (-1 or == num_experts) raise VLLMRolloutError BEFORE dtype narrowing
    layout_256 = MoERoutingLayout(
        num_hidden_layers=1,
        core_start=0,
        core_end=1,
        num_passes=1,
        num_experts=256,
        num_experts_per_tok=2,
    )
    with pytest.raises(VLLMRolloutError, match="out of range"):
        coerce_routed_experts_dtype(np.array([[[-1, 0]]], dtype=np.int64), np, layout_256)
    with pytest.raises(VLLMRolloutError, match="out of range"):
        coerce_routed_experts_dtype(np.array([[[0, 256]]], dtype=np.int64), np, layout_256)

    layout_288 = MoERoutingLayout(
        num_hidden_layers=1,
        core_start=0,
        core_end=1,
        num_passes=1,
        num_experts=288,
        num_experts_per_tok=2,
    )
    coerced = coerce_routed_experts_dtype(np.array([[[257, 287]]], dtype=np.int64), np, layout_288)
    assert coerced.dtype == np.uint16


def test_e2e_f8_t2_02_k3_kl_and_exponent_overflow_boundaries() -> None:
    """E2E-F8-T2-02: k3_kl below/at/above threshold (0.10) & exponent overflow (> 80.0)."""
    # Find d > 0 such that exp(d) - d - 1 == 0.10 via bisection
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if math.exp(mid) - mid - 1.0 <= 0.10:
            lo = mid
        else:
            hi = mid
    d_at = lo
    assert math.exp(d_at) - d_at - 1.0 <= 0.10

    cfg = OffPolicyCorrectionConfig(
        mode="tis_clipped_pg",
        max_k3_kl=0.10,
        max_seq_abs_logprob_diff=200.0,
        max_mean_abs_logprob_diff=200.0,
        max_clipped_fraction=1.0,
    )
    assert cross_engine_parity_diagnostics([0.0], [d_at - 1e-3], cfg)["passed"] is True
    assert cross_engine_parity_diagnostics([0.0], [d_at], cfg)["passed"] is True

    over = cross_engine_parity_diagnostics([0.0], [d_at + 1e-3], cfg)
    assert over["passed"] is False
    assert any("k3_kl" in reason for reason in over["failure_reasons"])

    overflow = cross_engine_parity_diagnostics([0.0], [81.0], cfg)
    assert overflow["passed"] is False
    assert any("overflowed" in reason for reason in overflow["failure_reasons"])


def test_e2e_f8_t2_03_tis_and_mis_clip_boundaries_and_invalid_cap() -> None:
    """E2E-F8-T2-03: TIS & MIS boundaries at rho in {0.49, 0.50, 1.0, 2.0, 2.01} & invalid tis_cap."""
    for rho in (0.49, 0.50, 1.0, 2.0, 2.01):
        new_lp = torch.tensor([[-1.0]], dtype=torch.float64)
        old_lp = torch.tensor([[-1.0]], dtype=torch.float64)
        beh_lp = torch.tensor([[-1.0 - math.log(rho)]], dtype=torch.float64)
        mask = torch.tensor([[1]], dtype=torch.bool)

        _, m_tis = tis_clipped_policy_loss(
            new_lp, old_lp, beh_lp, [1.0], mask, tis_cap=2.0, mode="tis_clipped_pg"
        )
        if rho <= 2.0:
            assert m_tis["tis_weight_mean"] == pytest.approx(rho, rel=1e-9)
            assert m_tis["tis_clipped_fraction"] == 0.0
        else:
            assert m_tis["tis_weight_mean"] == pytest.approx(2.0, rel=1e-9)
            assert m_tis["tis_clipped_fraction"] == 1.0

        _, m_mis = tis_clipped_policy_loss(
            new_lp, old_lp, beh_lp, [1.0], mask, tis_cap=2.0, mode="mis_clipped_pg"
        )
        if 0.50 <= rho <= 2.0:
            assert m_mis["tis_weight_mean"] == pytest.approx(rho, rel=1e-9)
            assert m_mis["tis_clipped_fraction"] == 0.0
        else:
            assert m_mis["tis_weight_mean"] == 0.0
            assert m_mis["tis_clipped_fraction"] == 1.0

    for bad_cap in (1.0, 0.5, float("nan")):
        with pytest.raises(ValueError, match="tis_cap"):
            OffPolicyCorrectionConfig(tis_cap=bad_cap)
        with pytest.raises(ValueError, match="tis_cap"):
            tis_clipped_policy_loss_reference(
                [[-1.0]], [[-1.0]], [[-1.0]], [1.0], [[1]], tis_cap=bad_cap
            )
        with pytest.raises(ValueError, match="tis_cap"):
            tis_clipped_policy_loss(
                torch.tensor([[-1.0]]),
                torch.tensor([[-1.0]]),
                torch.tensor([[-1.0]]),
                [1.0],
                torch.tensor([[1]]),
                tis_cap=bad_cap,
            )


def test_e2e_f8_t2_04_non_neutral_sampling_prompt_mismatch_and_weight_versions() -> None:
    """E2E-F8-T2-04: Non-neutral raw_logprobs, off-by-1 image pad, and mixed weight versions."""
    with pytest.raises(ValueError, match="processed_logprobs"):
        RolloutSamplingContract(temperature=0.8, logprobs_mode="raw_logprobs").validate()

    with pytest.raises(VLLMRolloutError, match="200054"):
        verify_prompt_token_alignment([1, 200005, 200054, 200054, 2], [1, 200005, 200054, 2])

    with pytest.raises(VLLMRolloutError, match="weight versions"):
        _check_single_weight_version(["v1", "v2"])


def test_e2e_f8_t2_05_corrupt_checkpoint_symlink_pending_grad_and_identity_mismatch(
    tmp_path: Path,
) -> None:
    """E2E-F8-T2-05: Corrupt SHA-256, symlink, pending grad, & identity mismatch fail closed."""
    bundle = build_tiny_moe_bundle(num_experts=8, top_k=2, num_hidden_layers=1, attach_peft=True)
    model = bundle["model"]
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1e-3)
    id_doc = {"workflow": "rl_lora", "kl_coef": 0.02}
    state = {"step": 1, "policy_version": 1, "order": [0, 1], "cursor": 1}

    # (c) Pending grad rejected before saving
    model(torch.tensor([[1, 2]])).logits.float().sum().backward()
    with pytest.raises(CheckpointError, match="Clear gradients"):
        save_checkpoint(tmp_path / "ckpt_pending", model, opt, state=state, identity=id_doc)
    opt.zero_grad(set_to_none=True)

    ckpt = save_checkpoint(tmp_path / "ckpt_ok", model, opt, state=state, identity=id_doc)

    # Save initial weights to verify load_checkpoint never mutates on failure
    with torch.no_grad():
        for p in trainable:
            p.add_(3.0)
    mutated_snap = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    # (d) Identity mismatch fails closed before mutating live model
    with pytest.raises(CheckpointError, match="identity"):
        load_checkpoint(
            ckpt, model, opt, expected_identity={"workflow": "rl_lora", "kl_coef": 0.05}
        )
    for n, p in model.named_parameters():
        if p.requires_grad:
            assert torch.equal(p, mutated_snap[n])

    # (a) Corrupt 1 byte in optimizer.pt
    corrupt_dir = tmp_path / "ckpt_corrupt"
    import shutil

    shutil.copytree(ckpt, corrupt_dir)
    opt_bytes = bytearray((corrupt_dir / "optimizer.pt").read_bytes())
    opt_bytes[-1] ^= 0xFF
    (corrupt_dir / "optimizer.pt").write_bytes(bytes(opt_bytes))
    with pytest.raises(CheckpointError, match="integrity"):
        load_checkpoint(corrupt_dir, model, opt, expected_identity=id_doc)
    for n, p in model.named_parameters():
        if p.requires_grad:
            assert torch.equal(p, mutated_snap[n])

    # (b) Symlink entry inside checkpoint directory
    sym_dir = tmp_path / "ckpt_sym"
    shutil.copytree(ckpt, sym_dir)
    extra_target = tmp_path / "outside.txt"
    extra_target.write_text("x", encoding="utf-8")
    (sym_dir / "sneaky").symlink_to(extra_target)
    with pytest.raises(CheckpointError, match="symlink|unexpected"):
        inspect_checkpoint(sym_dir, expected_identity=id_doc)


def test_e2e_f8_t2_06_corrupt_npy_and_spool_protocol_tampering() -> None:
    """E2E-F8-T2-06: Corrupt .npy buffers & tampered spool responses fail closed."""
    # Bad magic & truncated
    with pytest.raises(ValueError, match="magic"):
        decode_npy_bytes(b"NOT_NPY_DATA_1234")
    valid_u8 = encode_npy_bytes_u8([[[1, 2]]])
    with pytest.raises(ValueError, match="Truncated"):
        decode_npy_bytes(valid_u8[:-1])

    # Fortran-ordered & float32 .npy
    for arr_np, match in (
        (np.asfortranarray(np.zeros((2, 2, 2), dtype=np.uint8)), "Fortran"),
        (np.zeros((2, 2, 2), dtype=np.float32), "Unsupported"),
    ):
        buf = io.BytesIO()
        np.save(buf, arr_np)
        with pytest.raises(ValueError, match=match):
            decode_npy_bytes(buf.getvalue())

    # transport.validate_response tampering
    req = {
        "request_id": "a" * 32,
        "step": 2,
        "policy_version": 1,
        "task_id": "t1",
        "candidates": [{"candidate_id": "c0", "completion": "x"}],
    }
    req["request_sha256"] = hashlib.sha256(
        json.dumps(
            {k: req[k] for k in ("candidates", "policy_version", "step", "task_id")},
            sort_keys=True,
        ).encode()
    ).hexdigest()
    from nlop.rewards.protocol import request_digest

    req["request_sha256"] = request_digest(req)

    base_resp = {
        "request_id": req["request_id"],
        "request_sha256": req["request_sha256"],
        "step": 2,
        "policy_version": 1,
        "task_id": "t1",
        "controls_passed": True,
        "provenance": {"evaluator_identity": EVAL_SHA},
        "results": [{"candidate_id": "c0", "reward": 1.0, "attribution": "model"}],
    }
    validate_response(req, base_resp)

    bad_pv = copy.deepcopy(base_resp)
    bad_pv["policy_version"] = 99
    with pytest.raises(ValueError, match="policy_version"):
        validate_response(req, bad_pv)

    bad_attr = copy.deepcopy(base_resp)
    bad_attr["results"][0]["attribution"] = "infra"
    with pytest.raises(ValueError, match="attribution|model"):
        validate_response(req, bad_attr)

    bad_nan = copy.deepcopy(base_resp)
    bad_nan["results"][0]["reward"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        validate_response(req, bad_nan)

    bad_eval = copy.deepcopy(base_resp)
    bad_eval["provenance"] = {}
    with pytest.raises(ValueError, match="evaluator identity"):
        validate_response(req, bad_eval)
