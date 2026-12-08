"""WP3 tests for CISPO-DAPO loss, async per-rollout orchestration, compaction, straggler cutoff, and prefetch."""

from __future__ import annotations

import contextlib
import math
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from nlop.node_lora import fsdp_grpo
from nlop.rewards.protocol import RewardBatchResult, RewardCandidate, RewardCandidateResult
from nlop.rl_lora import loss as loss_mod
from nlop.rl_lora import vllm_train
from nlop.rl_lora.vllm_backend import OffPolicyCorrectionConfig


class _DummyTokenizer:
    vocab_size = 128
    pad_token_id = 0
    eos_token_id = 2

    def __call__(
        self,
        text: str | list[str],
        add_special_tokens: bool = False,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        del add_special_tokens
        if isinstance(text, list):
            all_ids = [([10 + (ord(ch) % 80) for ch in t[:24]] or [11]) for t in text]
            return {
                "input_ids": torch.tensor(all_ids, dtype=torch.long),
                "attention_mask": torch.ones((len(all_ids), len(all_ids[0])), dtype=torch.long),
            }
        ids = [10 + (ord(ch) % 80) for ch in text[:24]] or [11]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **_kwargs: Any,
    ) -> str:
        del tokenize
        parts = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages]
        if add_generation_prompt:
            parts.append("<assistant>")
        return "\n".join(parts)


# ---------------------------------------------------------------------------
# 1. CISPO Autograd & Float64 Reference Parity + Zero Guards
# ---------------------------------------------------------------------------


def test_cispo_sequence_and_batch_loss_match_float64_reference_and_gradients():
    torch.manual_seed(7)
    new_lps = torch.tensor(
        [[-0.4, -1.2, -0.7, -0.3], [-0.9, -0.5, -1.1, -0.2]],
        dtype=torch.float32,
        requires_grad=True,
    )
    beh_lps = torch.tensor(
        [[-0.5, -0.9, -0.8, -0.4], [-0.6, -0.8, -1.0, -0.2]],
        dtype=torch.float32,
    )
    advs = [1.25, -0.75]
    r_masks = [1.0, 1.0]
    a_masks = torch.tensor([[1, 1, 0, 1], [1, 0, 1, 1]], dtype=torch.int64)
    ref_lps = torch.tensor(
        [[-0.45, -1.15, -0.75, -0.35], [-0.85, -0.55, -1.05, -0.25]],
        dtype=torch.float32,
    )

    z_pos, z_neg, active_toks = loss_mod.compute_sign_balanced_denominators(
        advs, r_masks, a_masks.tolist()
    )
    assert math.isclose(z_pos, 3 * 1.25, rel_tol=1e-9)
    assert math.isclose(z_neg, 3 * 0.75, rel_tol=1e-9)
    assert math.isclose(active_toks, 6.0, rel_tol=1e-9)

    ref_batch_val, ref_metrics = loss_mod.cispo_batch_loss_reference(
        new_lps.detach().tolist(),
        beh_lps.tolist(),
        advs,
        r_masks,
        a_masks.tolist(),
        eps_low=0.20,
        eps_high=0.30,
    )
    batch_loss, batch_metrics = loss_mod.cispo_batch_loss(
        new_lps,
        beh_lps,
        advs,
        r_masks,
        a_masks,
        eps_low=0.20,
        eps_high=0.30,
    )
    assert math.isclose(float(batch_loss.item()), ref_batch_val, rel_tol=1e-5, abs_tol=1e-6)
    assert math.isclose(batch_metrics["rho_mean"], ref_metrics["rho_mean"], rel_tol=1e-5)

    # Compare summed per-sequence loss (with KL) against cispo_sequence_loss_reference
    seq_losses = []
    ref_seq_total = 0.0
    for i in range(2):
        s_loss, _s_m = loss_mod.cispo_sequence_loss(
            new_logprobs=new_lps[i],
            behavior_logprobs=beh_lps[i],
            advantage=advs[i],
            rollout_mask=r_masks[i],
            assistant_mask=a_masks[i],
            z_pos=z_pos,
            z_neg=z_neg,
            eps_low=0.20,
            eps_high=0.30,
            kl_coef=0.05,
            new_logprobs_t1=new_lps[i],
            ref_logprobs_t1=ref_lps[i],
            global_active_tokens=active_toks,
        )
        seq_losses.append(s_loss)
        ref_seq = loss_mod.cispo_sequence_loss_reference(
            new_logprobs=new_lps[i].detach().tolist(),
            behavior_logprobs=beh_lps[i].tolist(),
            advantage=advs[i],
            rollout_mask=r_masks[i],
            assistant_mask=a_masks[i].tolist(),
            z_pos=z_pos,
            z_neg=z_neg,
            eps_low=0.20,
            eps_high=0.30,
            kl_coef=0.05,
            new_logprobs_t1=new_lps[i].detach().tolist(),
            ref_logprobs_t1=ref_lps[i].tolist(),
            global_active_tokens=active_toks,
        )
        ref_seq_total += ref_seq["total_loss"]
    assert math.isclose(float(sum(seq_losses).item()), ref_seq_total, rel_tol=1e-5, abs_tol=1e-6)

    # Verify gradient vs analytical derivative (kl_coef=0 pure PG checks detached IS ratio)
    p0 = torch.tensor([-0.2, -1.5, -0.7], dtype=torch.float32, requires_grad=True)
    b0 = [-0.8, -0.7, -0.7]  # exp(0.6)=1.822 -> clipped to 1.30; exp(-0.8)=0.449 -> clipped to 0.80
    loss0, _ = loss_mod.cispo_sequence_loss(
        new_logprobs=p0,
        behavior_logprobs=b0,
        advantage=2.0,
        rollout_mask=1.0,
        assistant_mask=[1, 1, 0],
        z_pos=4.0,
        z_neg=0.0,
        eps_low=0.20,
        eps_high=0.30,
        kl_coef=0.0,
    )
    loss0.backward()
    assert p0.grad is not None
    expected_grad = torch.tensor([-1.30 * 2.0 / 4.0, -0.80 * 2.0 / 4.0, 0.0])
    assert torch.allclose(p0.grad, expected_grad, atol=1e-6)


def test_cispo_uses_behavior_logprobs_not_detached_new_logprobs():
    # If new_lp != beh_lp, clipped ratio MUST be != 1.0 (proving pi_old comes from behavior_logprobs)
    new_lp = torch.tensor([-0.1, -0.2], dtype=torch.float32, requires_grad=True)
    beh_lp = [-0.3, -0.4]  # rho = exp(0.2) ~= 1.2214 (within [0.8, 1.3])
    loss, m = loss_mod.cispo_sequence_loss(
        new_logprobs=new_lp,
        behavior_logprobs=beh_lp,
        advantage=1.0,
        rollout_mask=1.0,
        assistant_mask=[1, 1],
        z_pos=2.0,
        z_neg=0.0,
    )
    assert math.isclose(m["rho_mean"], math.exp(0.2), rel_tol=1e-5)
    loss.backward()
    expected = -math.exp(0.2) * 1.0 / 2.0
    assert torch.allclose(new_lp.grad, torch.tensor([expected, expected]), atol=1e-6)


def test_cispo_exact_sign_balanced_1_vs_7_imbalanced_gradient_mass_and_zero_guards():
    # 1 win + 7 losses with disparate active token counts (padded to max_len=8 via assistant_mask)
    rewards = [1.0] + [0.0] * 7
    advs, masks, _r, has_var, _std = loss_mod.compute_dapo_group_advantages(rewards, [False] * 8)
    assert has_var is True

    active_lengths = [5, 2, 3, 4, 5, 6, 7, 8]
    max_t = 8
    a_masks = torch.tensor([[1] * k + [0] * (max_t - k) for k in active_lengths], dtype=torch.int64)
    new_lps = torch.full((8, max_t), -0.5, dtype=torch.float32, requires_grad=True)
    beh_lps = torch.full((8, max_t), -0.5, dtype=torch.float32)

    batch_loss, m = loss_mod.cispo_batch_loss(
        new_lps, beh_lps, advs, masks, a_masks, eps_low=0.20, eps_high=0.30
    )
    batch_loss.backward()

    assert new_lps.grad is not None
    pos_mass = sum(float(new_lps.grad[i].abs().sum()) for i in range(8) if advs[i] > 0)
    neg_mass = sum(float(new_lps.grad[i].abs().sum()) for i in range(8) if advs[i] < 0)
    # Exact 1:1 gradient mass: 0.5 on positive branch + 0.5 on negative branch
    assert math.isclose(pos_mass, 0.5, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(neg_mass, 0.5, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(pos_mass, neg_mass, rel_tol=1e-6)
    assert m["z_pos"] > 0 and m["z_neg"] > 0

    # Zero guards: all masked out (Z_+ == 0, Z_- == 0) must produce clean zero loss without NaN
    zero_loss, zm = loss_mod.cispo_batch_loss(
        torch.tensor([[-0.4, -0.5]], requires_grad=True),
        torch.tensor([[-0.4, -0.5]]),
        [1.0],
        [0.0],
        torch.tensor([[1, 1]], dtype=torch.int64),
    )
    assert float(zero_loss.item()) == 0.0
    assert math.isfinite(float(zero_loss.item())) and zm["z_pos"] == 0.0 and zm["z_neg"] == 0.0


def test_fsdp2_global_denominators_and_wave_world_size_scaling_exact_parity():
    world_size = 4
    prompt_a = {"id": "pA", "prompt": "solve A"}
    # 5 items across 4 ranks -> 2 waves (second wave has 1 real + 3 dummy slots)
    items = [
        (
            prompt_a,
            {
                "candidate_id": f"c{i}",
                "token_ids": [1, 2, 3, 4] if i % 2 == 0 else [1, 2, 3],
                "old_logprobs": [-0.3, -0.4, -0.2, -0.5] if i % 2 == 0 else [-0.5, -0.2, -0.6],
                "assistant_mask": [1, 0, 1, 1] if i % 2 == 0 else [1, 1, 1],
                "rollout_mask": 1.0,
            },
            1.5 if i in (0, 3) else -0.5,
        )
        for i in range(5)
    ]
    z_pos, z_neg, g_active = fsdp_grpo.compute_global_cispo_denominators(
        items, all_reduce_sum_fn=lambda vec: vec
    )
    waves = fsdp_grpo.plan_grpo_waves(
        items, world_size, z_pos=z_pos, z_neg=z_neg, global_active_tokens=g_active
    )
    assert len(waves) == 2
    assert sum(1 for w in waves for s in w if s["is_real"]) == 5
    assert sum(1 for w in waves for s in w if not s["is_real"]) == 3

    # Reference global gradient wrt shared scalar parameter w
    w_ref = torch.tensor(0.3, dtype=torch.float32, requires_grad=True)
    ref_losses = []
    for _p, vc, adv in items:
        lp_ref = w_ref * torch.arange(1, len(vc["token_ids"]) + 1, dtype=torch.float32) * -0.1
        s_loss, _ = loss_mod.cispo_sequence_loss(
            new_logprobs=lp_ref,
            behavior_logprobs=vc["old_logprobs"],
            advantage=adv,
            rollout_mask=vc["rollout_mask"],
            assistant_mask=vc["assistant_mask"],
            z_pos=z_pos,
            z_neg=z_neg,
        )
        ref_losses.append(s_loss)
    sum(ref_losses).backward()

    # Simulated FSDP2 multi-rank per-wave forward/backward with world_size scaling + 1/world_size avg
    rank_grads = []
    for r in range(world_size):
        w_r = torch.tensor(0.3, dtype=torch.float32, requires_grad=True)
        for wave in waves:
            slot = wave[r]
            lp_r = w_r * torch.arange(1, len(slot["token_ids"]) + 1, dtype=torch.float32) * -0.1
            if slot["is_real"]:
                s_loss, _ = loss_mod.cispo_sequence_loss(
                    new_logprobs=lp_r,
                    behavior_logprobs=slot["old_logprobs"],
                    advantage=slot["advantage"],
                    rollout_mask=slot["rollout_mask"],
                    assistant_mask=slot["assistant_mask"],
                    z_pos=slot["z_pos"],
                    z_neg=slot["z_neg"],
                )
                (s_loss * float(world_size)).backward()
            else:
                (lp_r.sum() * 0.0).backward()
        rank_grads.append(float(w_r.grad.item()))

    fsdp_avg_grad = sum(rank_grads) / float(world_size)
    assert math.isclose(fsdp_avg_grad, float(w_ref.grad.item()), rel_tol=1e-6, abs_tol=1e-6)


# ---------------------------------------------------------------------------
# 2. Truncated-Failure Masking + DAPO Dynamic Sampling + Ref Skip + token_denom
# ---------------------------------------------------------------------------


def test_truncated_failure_masking_and_dapo_dynamic_sampling_with_segments():
    # Pure loss helper check for negative raw_reward + positive truncated reward
    masked_r, mu_direct = loss_mod.apply_truncated_failure_masking(
        [-1.5, 0.8, 0.0], [True, True, False]
    )
    assert masked_r == [0.0, 0.8, 0.0]
    assert mu_direct == [0.0, 1.0, 1.0]

    # End-to-end _collect_valid_step_items with compaction segments & std==0.0 group drop
    class _StubReward:
        def score_batch(self, candidates, **_kwargs):
            results = []
            for c in candidates:
                if c.candidate_id == "c1" or c.task_id == "t_std0":
                    r = 1.0
                else:
                    r = 0.0
                results.append(
                    RewardCandidateResult(
                        candidate_id=c.candidate_id,
                        reward=r,
                        passed=(r > 0),
                    )
                )
            return RewardBatchResult(
                request_id="req-1",
                request_sha256="sha-1",
                results=results,
                evaluator_identity="a" * 64,
                controls_passed=True,
                provenance={"env": "stub"},
            )

    prompts = [
        {"id": "t_mixed", "prompt_text": "p0", "prompt_ids": [1, 2], "metadata": None},
        {"id": "t_std0", "prompt_text": "p1", "prompt_ids": [3, 4], "metadata": None},
    ]
    vllm_tasks = [
        {
            "task_id": "t_mixed",
            "candidates": [
                {
                    "candidate_id": "c0",
                    "truncated": True,
                    "token_ids": [10, 11],
                    "old_logprobs": [-0.2, -0.3],
                    "assistant_mask": [1, 1],
                    "segments": [
                        {
                            "segment_idx": 0,
                            "prompt_ids": [1, 2],
                            "token_ids": [10],
                            "old_logprobs": [-0.2],
                            "assistant_mask": [1],
                        },
                        {
                            "segment_idx": 1,
                            "prompt_ids": [1, 2, 99],
                            "token_ids": [11],
                            "old_logprobs": [-0.3],
                            "assistant_mask": [1],
                        },
                    ],
                },
                {
                    "candidate_id": "c1",
                    "truncated": False,
                    "token_ids": [12, 13],
                    "old_logprobs": [-0.4, -0.5],
                    "assistant_mask": [1, 1],
                },
                {
                    "candidate_id": "c2",
                    "truncated": False,
                    "token_ids": [14],
                    "old_logprobs": [-0.6],
                    "assistant_mask": [1],
                },
            ],
        },
        {
            "task_id": "t_std0",
            "candidates": [
                {
                    "candidate_id": "z0",
                    "truncated": False,
                    "token_ids": [20],
                    "old_logprobs": [-0.1],
                    "assistant_mask": [1],
                },
                {
                    "candidate_id": "z1",
                    "truncated": False,
                    "token_ids": [21],
                    "old_logprobs": [-0.1],
                    "assistant_mask": [1],
                },
                {
                    "candidate_id": "z2",
                    "truncated": False,
                    "token_ids": [22],
                    "old_logprobs": [-0.1],
                    "assistant_mask": [1],
                },
            ],
        },
    ]

    packed = vllm_train._collect_valid_step_items(
        step_prompts=prompts,
        vllm_tasks=vllm_tasks,
        reward_backend=_StubReward(),
        global_step=1,
        policy_version=0,
        advantage_norm="dr_grpo",
        on_control_fault="abort",
        max_consecutive_control_faults=3,
        identity_box={"evaluator_identity": "a" * 64},
        consecutive_control_faults=0,
        loss_mode="cispo",
    )
    assert packed["dropped_zero_var_groups"] == 1
    assert packed["nonzero_var_groups"] == 1
    task_ids_kept = [p["id"] for p, _vc, _adv in packed["valid_items"]]
    assert all(tid == "t_mixed" for tid in task_ids_kept)
    assert len(packed["valid_items"]) == 4

    # Both compaction segments of c0 MUST carry rollout_mask == 0.0; group mean = (0 + 1 + 0)/3 = 1/3
    c0_segs = [
        (vc, adv) for _p, vc, adv in packed["valid_items"] if vc["candidate_id"].startswith("c0")
    ]
    assert len(c0_segs) == 2
    for vc_seg, adv_seg in c0_segs:
        assert vc_seg["rollout_mask"] == 0.0
        assert math.isclose(adv_seg, -1.0 / 3.0, rel_tol=1e-6)
    c1_item = [(vc, adv) for _p, vc, adv in packed["valid_items"] if vc["candidate_id"] == "c1"][0]
    assert c1_item[0]["rollout_mask"] == 1.0
    assert math.isclose(c1_item[1], 2.0 / 3.0, rel_tol=1e-6)


class _TinyLinearLM(torch.nn.Module):
    def __init__(self, vocab: int = 128) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(vocab, 8)
        self.proj = torch.nn.Linear(8, vocab, bias=False)
        self.forward_calls = 0

    def forward(self, input_ids: torch.Tensor, logits_to_keep: int | None = None, **_kwargs: Any):
        self.forward_calls += 1
        x = self.embed(input_ids)
        logits = self.proj(x)
        if logits_to_keep is not None:
            logits = logits[:, -int(logits_to_keep) :, :]
        return type("Out", (), {"logits": logits})()

    @contextlib.contextmanager
    def disable_adapter(self):
        yield


def test_multiturn_token_denom_fix_and_kl_zero_skips_ref_forward(monkeypatch):
    monkeypatch.setattr(vllm_train, "cuda_batch", lambda b: b)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_a, **_kw: None)
    model = _TinyLinearLM()
    trainable = {"proj.weight": model.proj.weight}
    opt = torch.optim.SGD([model.proj.weight], lr=1e-2)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _s: 1.0)
    prompt = {
        "id": "t0",
        "prompt_ids": [10, 11, 12],
        "batch": {
            "input_ids": torch.tensor([[10, 11, 12]], dtype=torch.long),
            "attention_mask": torch.ones((1, 3), dtype=torch.long),
        },
    }
    tok_ids = [15, 16, 17, 18]
    with torch.no_grad():
        full = torch.tensor([[10, 11, 12, 15, 16, 17, 18]], dtype=torch.long)
        logits = model(full).logits[0, 2:6, :]
        lp = (
            torch.log_softmax(logits, dim=-1).gather(-1, torch.tensor(tok_ids)[:, None]).squeeze(-1)
        )
    beh_lps = lp.tolist()
    model.forward_calls = 0

    valid_items = [
        (
            prompt,
            {
                "candidate_id": "c0",
                "token_ids": tok_ids,
                "old_logprobs": beh_lps,
                "assistant_mask": [1, 0, 1, 1],
                "rollout_mask": 1.0,
            },
            1.5,
        )
    ]

    # kl_coef=0.0 with is_multiturn=True & token_norm="fixed_budget" must:
    #   (1) run ONLY 1 forward pass (skip ref_lp forward completely!)
    #   (2) normalize by global_active_tokens (3.0) rather than batch_denom * max_tokens (1024.0)!
    res = vllm_train.backward_and_step_batch(
        model=model,
        trainable=trainable,
        optimizer=opt,
        scheduler=sched,
        valid_items=valid_items,
        batch_denom=1,
        ref_mode="disable_adapter",
        r3=None,
        r3_mode="off",
        tis_mode="off",
        tis_cap=2.0,
        clip_epsilon=0.2,
        kl_coef=0.0,
        temperature=1.0,
        token_norm="fixed_budget",
        max_tokens=1024,
        max_grad_norm=1.0,
        off_policy_cfg=OffPolicyCorrectionConfig(),
        parity_gate="off",
        gradient_checkpointing=False,
        global_step=1,
        nonzero_var_groups=1,
        global_active_tokens=3.0,
        is_multiturn=True,
    )
    assert res["updated"] is True
    assert model.forward_calls == 1
    assert math.isclose(res["pg_loss"], -1.5, rel_tol=1e-4)

    # DAPO all std==0.0 -> skip optimizer step cleanly (updated=False)
    model.forward_calls = 0
    res_skip = vllm_train.backward_and_step_batch(
        model=model,
        trainable=trainable,
        optimizer=opt,
        scheduler=sched,
        valid_items=[],
        batch_denom=1,
        ref_mode="disable_adapter",
        r3=None,
        r3_mode="off",
        tis_mode="off",
        tis_cap=2.0,
        clip_epsilon=0.2,
        kl_coef=0.0,
        temperature=1.0,
        token_norm="fixed_budget",
        max_tokens=1024,
        max_grad_norm=1.0,
        off_policy_cfg=OffPolicyCorrectionConfig(),
        parity_gate="off",
        gradient_checkpointing=False,
        global_step=2,
        nonzero_var_groups=0,
        loss_mode="cispo",
    )
    assert res_skip["updated"] is False
    assert model.forward_calls == 0


# ---------------------------------------------------------------------------
# 3. CLI Caps + Identity Backwards Compatibility + Parity Lag Tolerance
# ---------------------------------------------------------------------------


def test_cli_caps_and_identity_backwards_compatibility():
    base_argv = [
        "--model",
        "dummy-model",
        "--curriculum-jsonl",
        "dummy.jsonl",
        "--data-dir",
        "/tmp",
        "--output-dir",
        "/tmp/wp3-out",
        "--reward-url",
        "http://127.0.0.1:9001",
    ]
    v_def = vllm_train.arguments(base_argv)
    f_def = fsdp_grpo.arguments(base_argv)
    assert v_def.loss_mode == "dr_grpo" and f_def.loss_mode == "dr_grpo"

    v_id_def = vllm_train.build_training_identity(
        v_def,
        curriculum_sha256="abc",
        ref_mode="disable_adapter",
        init_adapter_sha256=None,
        lora_rank=16,
        lora_alpha=32,
        target_modules=["q_proj"],
        model_family="qwen4_moe",
        effective_r3_mode="off",
    )
    f_id_def = fsdp_grpo.build_node_grpo_identity(
        f_def,
        curriculum_sha256="abc",
        ref_mode="disable_adapter",
        init_adapter_sha256=None,
        lora_rank=16,
        lora_alpha=32,
        target_modules=["q_proj"],
        model_family="qwen4_moe",
        effective_r3_mode="off",
        world_size=2,
    )
    for k in (
        "loss_mode",
        "straggler_cutoff",
        "async_prefetch",
        "max_segments",
        "max_resample_rounds",
    ):
        assert k not in v_id_def
        assert k not in f_id_def

    wp3_argv = base_argv + [
        "--max-length",
        "262144",
        "--max-tokens",
        "262144",
        "--lora-rank",
        "512",
        "--lora-alpha",
        "2048",
        "--loss-mode",
        "cispo",
        "--vllm-urls",
        "http://127.0.0.1:8000,http://127.0.0.1:8001",
        "--async-prefetch",
        "--straggler-cutoff",
        "0.80",
        "--max-segments",
        "3",
        "--compaction-window-tokens",
        "32768",
        "--compact-at-tokens",
        "28000",
        "--max-resample-rounds",
        "2",
    ]
    v_wp3 = vllm_train.arguments(wp3_argv)
    f_wp3 = fsdp_grpo.arguments(wp3_argv)
    assert v_wp3.resolved_vllm_urls == ["http://127.0.0.1:8000", "http://127.0.0.1:8001"]
    assert f_wp3.resolved_vllm_urls == ["http://127.0.0.1:8000", "http://127.0.0.1:8001"]

    v_id_wp3 = vllm_train.build_training_identity(
        v_wp3,
        curriculum_sha256="abc",
        ref_mode="disable_adapter",
        init_adapter_sha256=None,
        lora_rank=512,
        lora_alpha=2048,
        target_modules=["q_proj"],
        model_family="qwen4_moe",
        effective_r3_mode="off",
    )
    f_id_wp3 = fsdp_grpo.build_node_grpo_identity(
        f_wp3,
        curriculum_sha256="abc",
        ref_mode="disable_adapter",
        init_adapter_sha256=None,
        lora_rank=512,
        lora_alpha=2048,
        target_modules=["q_proj"],
        model_family="qwen4_moe",
        effective_r3_mode="off",
        world_size=2,
    )
    for ident in (v_id_wp3, f_id_wp3):
        assert ident["loss_mode"] == "cispo"
        assert ident["straggler_cutoff"] == 0.80
        assert ident["async_prefetch"] is True
        assert ident["max_segments"] == 3
        assert ident["compact_at_tokens"] == 28000
        assert ident["max_resample_rounds"] == 2

    for bad_flag in (
        ["--max-length", "262145"],
        ["--lora-rank", "513"],
        ["--lora-alpha", "2049"],
    ):
        with pytest.raises(SystemExit):
            vllm_train.arguments(base_argv + bad_flag)
        with pytest.raises(SystemExit):
            fsdp_grpo.arguments(base_argv + bad_flag)


# ---------------------------------------------------------------------------
# 4. Async Per-Rollout Concurrency, Sessions, --vllm-urls, Compaction, Straggler Cutoff
# ---------------------------------------------------------------------------


def test_async_per_rollout_overlap_session_cleanup_vllm_urls_and_straggler_cutoff(tmp_path: Path):
    lock = threading.Lock()
    opened: list[str] = []
    closed: list[str] = []
    url_hits: dict[str, int] = {}

    class _TrackingToolExecutor:
        def open_session(
            self, task_id: str, metadata: dict[str, Any] | None = None, **_kwargs: Any
        ) -> str:
            cand = (metadata or {}).get("candidate_id", "c")
            sid = f"sess-{task_id}-{cand}"
            with lock:
                opened.append(sid)
            return sid

        def execute_tool(
            self, tool_name: str, args: dict[str, Any], **_kwargs: Any
        ) -> dict[str, Any]:
            if tool_name == "slow_tool":
                time.sleep(float(args.get("sleep_s", 0.25)))
            return {"ok": True, "text": "obs-ok"}

        def close_session(self, session_id: str, **_kwargs: Any) -> None:
            with lock:
                closed.append(session_id)

    def _rollout_turn_fn(req_payload: dict[str, Any], _ep_idx: int, ep_url: str) -> dict[str, Any]:
        with lock:
            url_hits[ep_url] = url_hits.get(ep_url, 0) + 1
        entry = req_payload["tasks"][0]
        tid = entry["task_id"]
        is_cont = "::s0t0" not in tid
        time.sleep(0.01)
        if not is_cont and "t4" in tid:
            raw = '<tool_call>{"name": "slow_tool", "arguments": {"sleep_s": 0.45}}</tool_call>'
        elif not is_cont:
            raw = '<tool_call>{"name": "fast_tool", "arguments": {"x": 1}}</tool_call>'
        else:
            raw = "done"
        toks = [30 + (i % 20) for i in range(6)]
        return {
            "prompt_token_ids": entry.get("expected_prompt_token_ids") or [1, 2, 3],
            "candidate": {
                "candidate_id": f"{tid}-c0",
                "token_ids": toks,
                "old_logprobs": [-0.2] * len(toks),
                "raw_text": raw,
                "finish_reason": "stop",
                "truncated": False,
            },
            "elapsed_seconds": 0.01,
            "output_tokens": len(toks),
        }

    tok = _DummyTokenizer()
    step_prompts = [
        {
            "id": f"t{i}",
            "prompt_text": f"task {i}",
            "vllm_prompt": f"<user>task {i}</user>\n<assistant>",
            "prompt_ids": [1, 2, 3],
            "prefilled_open": False,
            "prefilled_text": False,
            "image_path": None,
            "image_paths": [],
        }
        for i in range(5)
    ]

    t0 = time.monotonic()
    resp = vllm_train.run_async_per_rollout_step(
        rollout_turn_fn=_rollout_turn_fn,
        tool_executor=_TrackingToolExecutor(),
        tokenize_fn=lambda s: tok(s)["input_ids"],
        global_step=1,
        policy_version=0,
        active_vllm_dir=None,
        step_prompts=step_prompts,
        reasoning_effort="low",
        group_size=2,
        seed=42,
        r3_mode="off",
        step_ipc_dir=tmp_path / "ipc",
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        max_tokens=32,
        max_length=512,
        max_turns=3,
        rollout_concurrency=10,
        straggler_cutoff=0.80,
        straggler_grace_seconds=0.0,
        family="qwen4_moe",
        processor=tok,
        vllm_urls=["http://127.0.0.1:8000", "http://127.0.0.1:8001"],
    )
    elapsed = time.monotonic() - t0

    deadline = time.monotonic() + 1.0
    while len(closed) < len(opened) and time.monotonic() < deadline:
        time.sleep(0.01)

    assert len(opened) == 10
    assert set(opened) == set(closed)
    assert elapsed < 0.40
    assert len(url_hits) == 2 and all(v > 0 for v in url_hits.values())

    t4_res = [t for t in resp["tasks"] if t["task_id"] == "t4"][0]
    assert all(
        c["truncated"] is True and c["stop_reason"] == "straggler_cutoff"
        for c in t4_res["candidates"]
    )

    class _StragglerReward:
        def score_batch(self, candidates, **_kwargs):
            return RewardBatchResult(
                request_id="req-strag",
                request_sha256="sha-strag",
                results=[
                    RewardCandidateResult(
                        candidate_id=c.candidate_id,
                        reward=1.0 if c.candidate_id.endswith("-c0") else 0.0,
                        passed=c.candidate_id.endswith("-c0"),
                    )
                    for c in candidates
                ],
                evaluator_identity="b" * 64,
                controls_passed=True,
                provenance={"env": "stub"},
            )

    packed = vllm_train._collect_valid_step_items(
        step_prompts=step_prompts,
        vllm_tasks=resp["tasks"],
        reward_backend=_StragglerReward(),
        global_step=1,
        policy_version=0,
        advantage_norm="dr_grpo",
        on_control_fault="abort",
        max_consecutive_control_faults=3,
        identity_box={"evaluator_identity": "b" * 64},
        consecutive_control_faults=0,
        loss_mode="cispo",
        straggler_cutoff=0.80,
    )
    assert "t4" in packed["straggler_excluded_tasks"]
    assert all(p["id"] != "t4" for p, _vc, _adv in packed["valid_items"])


def test_compaction_segments_routed_merge_and_dynamic_prompt_ids(tmp_path: Path):
    turn_counter: dict[str, int] = {}

    class _CompactionToolExec:
        def execute_tool(
            self, tool_name: str, args: dict[str, Any], **_kwargs: Any
        ) -> dict[str, Any]:
            del tool_name, args
            return {"ok": True, "text": "observation " * 4}

    def _compaction_turn_fn(req_payload: dict[str, Any], _ep_idx: int, _ep: Any) -> dict[str, Any]:
        entry = req_payload["tasks"][0]
        tid = entry["task_id"]
        turn_counter[tid] = turn_counter.get(tid, 0) + 1
        p_ids = (
            entry.get("prompt_token_ids") or entry.get("expected_prompt_token_ids") or [1, 2, 3, 4]
        )
        gen_len = 8
        toks = [40 + i for i in range(gen_len)]
        is_summary = "Summarize your progress" in str(
            entry.get("prompt", "")
        ) or "Summarize your progress" in str(entry.get("prompt_text", ""))
        if is_summary:
            raw = "compact summary state"
        elif "::s0t0" in tid:
            raw = '<tool_call>{"name": "step_tool", "arguments": {"step": 1}}</tool_call>'
        else:
            raw = "final solution"
        routed_path = tmp_path / f"routed_{tid}_{turn_counter[tid]}.npy"
        np.save(routed_path, np.ones((len(p_ids) + gen_len - 1, 2, 2), dtype=np.uint8))
        return {
            "prompt_token_ids": list(p_ids),
            "candidate": {
                "candidate_id": f"{tid}-cand",
                "token_ids": toks,
                "old_logprobs": [-0.3] * gen_len,
                "raw_text": raw,
                "finish_reason": "stop",
                "truncated": False,
                "routed_experts_path": str(routed_path),
            },
            "elapsed_seconds": 0.01,
            "output_tokens": gen_len,
        }

    tok = _DummyTokenizer()
    step_prompts = [
        {
            "id": "comp_task",
            "prompt_text": "Solve multi-step problem",
            "vllm_prompt": "<user>Solve multi-step problem</user>\n<assistant>",
            "prompt_ids": [1, 2, 3, 4],
            "prefilled_open": False,
            "prefilled_text": False,
            "image_path": None,
            "image_paths": [],
        }
    ]
    resp = vllm_train.run_async_per_rollout_step(
        rollout_turn_fn=_compaction_turn_fn,
        tool_executor=_CompactionToolExec(),
        tokenize_fn=lambda s: tok(s)["input_ids"],
        global_step=1,
        policy_version=0,
        active_vllm_dir=None,
        step_prompts=step_prompts,
        reasoning_effort="low",
        group_size=1,
        seed=7,
        r3_mode="replay",
        step_ipc_dir=tmp_path / "ipc_comp",
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        max_tokens=16,
        max_length=128,
        max_turns=4,
        rollout_concurrency=1,
        compaction_window_tokens=64,
        compact_at_tokens=15,
        max_segments=2,
        family="qwen4_moe",
        processor=tok,
    )
    cand = resp["tasks"][0]["candidates"][0]
    segs = cand["segments"]
    assert len(segs) == 2
    assert segs[0]["prompt_ids"] == [1, 2, 3, 4]
    assert segs[1]["prompt_ids"] != segs[0]["prompt_ids"]
    # Summary-generation tokens MUST have assistant_mask == 0!
    assert segs[0]["assistant_mask"][-8:] == [0] * 8
    assert segs[1]["assistant_mask"][-8:] == [1] * 8
    # Merged per-segment routed experts file has exact prompt + tokens - 1 length!
    merged0 = np.load(segs[0]["routed_experts_path"])
    assert merged0.shape[0] == len(segs[0]["prompt_ids"]) + len(segs[0]["token_ids"]) - 1

    base_prompt = {
        "id": "comp_task",
        "prompt_ids": [1, 2, 3, 4],
        "batch": {
            "input_ids": torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
            "attention_mask": torch.ones((1, 4), dtype=torch.long),
        },
        "tokens": 4,
    }
    resolved_seg1 = vllm_train._resolve_dynamic_segment_prompt(base_prompt, segs[1])
    assert resolved_seg1["prompt_ids"] == segs[1]["prompt_ids"]
    assert resolved_seg1["batch"]["input_ids"][0].tolist() == segs[1]["prompt_ids"]


# ---------------------------------------------------------------------------
# 5. Hot-Reload Safety + 1-Step-Stale Prefetcher Cursor & Parity Diagnostics
# ---------------------------------------------------------------------------


def test_hot_reload_forbids_inplace_when_inflight_and_rust_pool_enforces():
    with pytest.raises(RuntimeError, match="Forbidden load_inplace=True"):
        vllm_train.assert_safe_lora_hot_reload(load_inplace=True, inflight_rollouts=1)
    vllm_train.assert_safe_lora_hot_reload(load_inplace=False, inflight_rollouts=4)
    vllm_train.assert_safe_lora_hot_reload(load_inplace=True, inflight_rollouts=0)

    loaded = []

    class _FakeRustClient:
        def __init__(self, idx: int) -> None:
            self.idx = idx

        def load_lora_adapter(self, name: str, path: Any, *, load_inplace: bool = False):
            loaded.append((self.idx, name, str(path), load_inplace))

        def unload_lora_adapter(self, name: str):
            del name

        def close(self):
            pass

    pool = fsdp_grpo.VLLMRustClientPool([_FakeRustClient(0), _FakeRustClient(1)])
    with pytest.raises(RuntimeError, match="Forbidden load_inplace=True"):
        pool.load_lora_adapter("policy-v000001", "/tmp/a", load_inplace=True, inflight_rollouts=1)
    pool.load_lora_adapter("policy-v000001", "/tmp/a", load_inplace=False, inflight_rollouts=1)
    assert len(loaded) == 2


def test_async_batch_prefetcher_delayed_cursor_commit_and_lag_parity():
    rows = [{"id": f"r{i}"} for i in range(6)]
    cursor_state = {
        "curriculum_order": [0, 1, 2, 3, 4, 5],
        "curriculum_cursor": 0,
        "epoch": 0,
        "global_step": 0,
        "policy_version": 0,
        "optimizer_steps": 0,
    }
    seen_steps = []

    def _fake_rollout(step_num, pv, vllm_dir, adapter_name, step_rows):
        del vllm_dir, adapter_name
        time.sleep(0.02)
        seen_steps.append((step_num, pv, [r["id"] for r in step_rows]))
        return {"rows": step_rows}

    prefetcher = vllm_train.AsyncBatchPrefetcher(
        curriculum_rows=rows,
        initial_cursor_state=cursor_state,
        batch_tasks=2,
        seed=11,
        rollout_fn=_fake_rollout,
    )
    try:
        prefetcher.enqueue(
            global_step=1, policy_version=0, vllm_dir=Path("/tmp/v0"), adapter_name="v0"
        )
        ready1 = prefetcher.pop_ready()
        # CRITICAL: caller cursor_state MUST still be at cursor=0 until commit_prefetch_cursor is called!
        assert cursor_state["curriculum_cursor"] == 0
        prefetcher.enqueue(
            global_step=2, policy_version=0, vllm_dir=Path("/tmp/v0"), adapter_name="v0"
        )
        vllm_train.commit_prefetch_cursor(cursor_state, ready1["after_cursor"])
        assert cursor_state["curriculum_cursor"] == 2
        ready2 = prefetcher.pop_ready()
        assert ready2["rollout_policy_version"] == 0
    finally:
        prefetcher.close()

    cfg = OffPolicyCorrectionConfig(max_k3_kl=0.02)
    beh = [-1.0, -1.2, -0.9]
    learner_slight_lag = [-0.8, -1.0, -0.7]
    diag_lag1 = vllm_train.cross_engine_parity_diagnostics(
        beh,
        learner_slight_lag,
        cfg,
        rollout_policy_version=0,
        train_policy_version=1,
        async_prefetch=True,
    )
    assert diag_lag1["passed"] is True
    assert diag_lag1["lag_tolerated"] is True

    diag_lag2 = vllm_train.cross_engine_parity_diagnostics(
        beh,
        learner_slight_lag,
        cfg,
        rollout_policy_version=0,
        train_policy_version=2,
        async_prefetch=True,
    )
    assert diag_lag2["passed"] is False

    with pytest.raises(ValueError, match="must all be finite"):
        vllm_train.cross_engine_parity_diagnostics(
            [float("nan"), -1.0],
            [-1.0, -1.0],
            cfg,
            rollout_policy_version=0,
            train_policy_version=1,
            async_prefetch=True,
        )
    diag_overflow = vllm_train.cross_engine_parity_diagnostics(
        [-90.0, -1.0],
        [-1.0, -1.0],
        cfg,
        rollout_policy_version=0,
        train_policy_version=1,
        async_prefetch=True,
    )
    assert diag_overflow["passed"] is False


# ---------------------------------------------------------------------------
# 6. Gate 2 Regression Tests (Bugs #1–#5)
# ---------------------------------------------------------------------------


def test_gate2_bug1_single_turn_default_concurrency_keeps_batched_generation():
    base_argv = [
        "--model",
        "dummy-model",
        "--curriculum-jsonl",
        "dummy.jsonl",
        "--data-dir",
        "/tmp",
        "--output-dir",
        "/tmp/wp3-out",
        "--reward-url",
        "http://127.0.0.1:9001",
    ]
    args_def = vllm_train.arguments(base_argv)
    # Default --rollout-concurrency is 2, max_turns is 1 -> MUST keep n=G batching!
    assert args_def.rollout_concurrency == 2
    assert vllm_train.should_use_per_rollout_async(args_def) is False

    assert (
        vllm_train.should_use_per_rollout_async(
            vllm_train.arguments(base_argv + ["--max-turns", "2"])
        )
        is True
    )
    assert (
        vllm_train.should_use_per_rollout_async(
            vllm_train.arguments(base_argv + ["--max-segments", "2"])
        )
        is True
    )
    assert (
        vllm_train.should_use_per_rollout_async(
            vllm_train.arguments(base_argv + ["--straggler-cutoff", "0.8"])
        )
        is True
    )
    assert (
        vllm_train.should_use_per_rollout_async(
            vllm_train.arguments(base_argv + ["--compact-at-tokens", "1024"])
        )
        is True
    )


def test_gate2_bug2_and_bug3_per_worker_ipc_isolation_and_seg1_turn0_prompt(tmp_path: Path):
    observed_turn_reqs: list[dict[str, Any]] = []
    lock = threading.Lock()

    class _TwoStepToolExec:
        def execute_tool(
            self, tool_name: str, args: dict[str, Any], **_kwargs: Any
        ) -> dict[str, Any]:
            del tool_name, args
            return {"ok": True, "text": "observation " * 4}

    def _turn_fn(req_payload: dict[str, Any], _ep_idx: int, _ep: Any) -> dict[str, Any]:
        entry = req_payload["tasks"][0]
        with lock:
            observed_turn_reqs.append(
                {
                    "task_id": entry["task_id"],
                    "routed_ipc_dir": req_payload.get("routed_ipc_dir"),
                    "prompt_text": entry.get("prompt_text"),
                    "prompt": entry.get("prompt"),
                    "prompt_token_ids": entry.get("prompt_token_ids"),
                }
            )
        tid = entry["task_id"]
        p_ids = (
            entry.get("prompt_token_ids") or entry.get("expected_prompt_token_ids") or [1, 2, 3, 4]
        )
        gen_len = 8
        toks = [40 + i for i in range(gen_len)]
        is_summary = "Summarize your verified progress" in str(entry.get("prompt", ""))
        if is_summary:
            raw = "compact summary state"
        elif "::s0t0" in tid:
            raw = '<tool_call>{"name": "step_tool", "arguments": {"step": 1}}</tool_call>'
        else:
            raw = "final answer"
        ipc_sub = Path(req_payload["routed_ipc_dir"])
        ipc_sub.mkdir(parents=True, exist_ok=True)
        routed_path = ipc_sub / "s0001_t0_c0.npy"
        np.save(routed_path, np.ones((len(p_ids) + gen_len - 1, 2, 2), dtype=np.uint8))
        return {
            "prompt_token_ids": list(p_ids),
            "candidate": {
                "candidate_id": f"{tid}-cand",
                "token_ids": toks,
                "old_logprobs": [-0.3] * gen_len,
                "raw_text": raw,
                "finish_reason": "stop",
                "truncated": False,
                "routed_experts_path": str(routed_path),
            },
            "elapsed_seconds": 0.01,
            "output_tokens": gen_len,
        }

    tok = _DummyTokenizer()
    step_prompts = [
        {
            "id": f"task_{i}",
            "prompt_text": f"Solve segment-zero problem {i}",
            "vllm_prompt": f"<user>Solve segment-zero problem {i}</user>\n<assistant>",
            "prompt_ids": [1, 2, 3, 4],
            "prefilled_open": False,
            "prefilled_text": False,
            "image_path": None,
            "image_paths": [],
        }
        for i in range(2)
    ]
    vllm_train.run_async_per_rollout_step(
        rollout_turn_fn=_turn_fn,
        tool_executor=_TwoStepToolExec(),
        tokenize_fn=lambda s: tok(s)["input_ids"],
        global_step=1,
        policy_version=0,
        active_vllm_dir=None,
        step_prompts=step_prompts,
        reasoning_effort="low",
        group_size=2,
        seed=7,
        r3_mode="replay",
        step_ipc_dir=tmp_path / "ipc_iso",
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        max_tokens=16,
        max_length=128,
        max_turns=4,
        rollout_concurrency=4,
        compaction_window_tokens=64,
        compact_at_tokens=15,
        max_segments=2,
        family="qwen4_moe",
        processor=tok,
    )

    # Bug #2: Every single turn + compaction summary call MUST get a unique routed_ipc_dir!
    ipc_dirs = [r["routed_ipc_dir"] for r in observed_turn_reqs]
    assert len(ipc_dirs) == len(set(ipc_dirs))
    assert all(d is not None for d in ipc_dirs)

    # Bug #3: Segment 1 turn 0 MUST be marked as continuation with Segment 1's compacted prompt!
    seg1_turn0_reqs = [r for r in observed_turn_reqs if "::s1t0" in r["task_id"]]
    assert len(seg1_turn0_reqs) == 4
    for req in seg1_turn0_reqs:
        assert req["prompt_token_ids"] is not None
        assert "[Context Compaction Summary (Segment 1)]" in str(req["prompt_text"])
        assert "compact summary state" in str(req["prompt_text"])


def test_gate2_bug4_fsdp_grpo_dr_grpo_global_active_no_double_division():
    import ast
    from pathlib import Path as _Path

    # Verify dr_grpo_sequence_loss with batch_denom=1 matches global_active_tokens weighting
    new_lp = torch.tensor([-0.4, -0.8, -0.5, -0.9], dtype=torch.float32, requires_grad=True)
    beh_lp = [-0.4, -0.8, -0.5, -0.9]
    ref_lp = new_lp.detach()
    loss_val, metrics = vllm_train.dr_grpo_sequence_loss(
        new_logprobs_temp=new_lp,
        learner_old_logprobs_temp=new_lp.detach(),
        behavior_logprobs=beh_lp,
        new_logprobs_t1=new_lp,
        ref_logprobs_t1=ref_lp,
        advantage=2.0,
        kl_coef=0.0,
        clip_epsilon=0.2,
        tis_cap=2.0,
        tis_mode="off",
        token_norm="global_active",
        max_tokens=1024,
        batch_denom=1,
        assistant_mask=[1, 0, 1, 1],
        global_active_tokens=3.0,
    )
    assert math.isclose(metrics["pg_loss"] / 1.0, -2.0, rel_tol=1e-5)
    assert math.isclose(float(loss_val.item()), -2.0, rel_tol=1e-5)

    # Verify fsdp_grpo.py passes eff_batch_denom (= 1 when eff_token_norm == "global_active")
    src = _Path(fsdp_grpo.__file__).read_text()
    tree = ast.parse(src)
    found_eff_batch_denom = False
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "dr_grpo_sequence_loss"
        ):
            kw_map = {kw.arg: kw.value for kw in node.keywords}
            if (
                isinstance(kw_map.get("batch_denom"), ast.Name)
                and kw_map["batch_denom"].id == "eff_batch_denom"
            ):
                found_eff_batch_denom = True
    assert found_eff_batch_denom is True
    assert "eff_batch_denom = (\n" in src or "eff_batch_denom = 1" in src


def test_gate2_bug5_prefetch_resample_cursor_no_collision_and_dict_session_unwrap(tmp_path: Path):
    # 5a: Prefetch + Resample cursor coordination (disjoint batches, monotonic after_cursor)
    rows = [{"id": f"r{i}"} for i in range(10)]
    cursor_state = {
        "curriculum_order": list(range(10)),
        "curriculum_cursor": 0,
        "epoch": 0,
        "global_step": 0,
        "policy_version": 0,
        "optimizer_steps": 0,
    }
    prefetcher = vllm_train.AsyncBatchPrefetcher(
        curriculum_rows=rows,
        initial_cursor_state=cursor_state,
        batch_tasks=2,
        seed=5,
        rollout_fn=lambda step_num, pv, _v, _a, step_rows: {
            "step": step_num,
            "pv": pv,
            "ids": [r["id"] for r in step_rows],
        },
    )
    try:
        # Step 1 prefetches [r0, r1]
        prefetcher.enqueue(global_step=1, policy_version=0, vllm_dir=None, adapter_name="v0")
        ready1 = prefetcher.pop_ready()
        assert [r["id"] for r in ready1["step_rows"]] == ["r0", "r1"]
        vllm_train.commit_prefetch_cursor(cursor_state, ready1["after_cursor"])
        assert cursor_state["curriculum_cursor"] == 2

        # Enqueue Step 2 -> reserves [r2, r3] in background while Step 1 scores
        prefetcher.enqueue(global_step=2, policy_version=0, vllm_dir=None, adapter_name="v0")
        # Step 1 std==0 triggers resample -> MUST NOT collide with Step 2's [r2, r3]!
        res_rows = prefetcher.select_resample_rows()
        assert [r["id"] for r in res_rows] == ["r4", "r5"]

        ready2 = prefetcher.pop_ready()
        assert [r["id"] for r in ready2["step_rows"]] == ["r2", "r3"]
        vllm_train.commit_prefetch_cursor(cursor_state, ready2["after_cursor"])
        assert cursor_state["curriculum_cursor"] == 6

        prefetcher.enqueue(global_step=3, policy_version=1, vllm_dir=None, adapter_name="v1")
        ready3 = prefetcher.pop_ready()
        assert [r["id"] for r in ready3["step_rows"]] == ["r6", "r7"]
    finally:
        prefetcher.close()

    # 5b: open_session returning Mapping {"ok": True, "session_id": "..."} unwraps cleanly in both runners
    closed_vllm: list[str] = []

    class _DictSessToolExec:
        def open_session(self, task_id: str, **_kwargs: Any) -> dict[str, Any]:
            return {"ok": True, "session_id": f"dict-sid-{task_id}"}

        def execute_tool(
            self, tool_name: str, args: dict[str, Any], **_kwargs: Any
        ) -> dict[str, Any]:
            del tool_name, args
            return {"ok": True, "text": "obs"}

        def close_session(self, session_id: str) -> None:
            assert isinstance(session_id, str)
            closed_vllm.append(session_id)

    tok = _DummyTokenizer()
    step_prompt = [
        {
            "id": "d0",
            "prompt_text": "hello",
            "vllm_prompt": "<user>hello</user>\n<assistant>",
            "prompt_ids": [1, 2, 3],
            "prefilled_open": False,
            "prefilled_text": False,
            "image_path": None,
            "image_paths": [],
        }
    ]
    vllm_train.run_async_per_rollout_step(
        rollout_turn_fn=lambda req, _i, _u: {
            "prompt_token_ids": [1, 2, 3],
            "candidate": {
                "candidate_id": req["tasks"][0]["task_id"],
                "token_ids": [11, 12],
                "old_logprobs": [-0.2, -0.2],
                "raw_text": "done",
                "finish_reason": "stop",
                "truncated": False,
            },
            "elapsed_seconds": 0.01,
            "output_tokens": 2,
        },
        tool_executor=_DictSessToolExec(),
        tokenize_fn=lambda s: tok(s)["input_ids"],
        global_step=1,
        policy_version=0,
        active_vllm_dir=None,
        step_prompts=step_prompt,
        reasoning_effort="low",
        group_size=1,
        seed=1,
        r3_mode="off",
        step_ipc_dir=tmp_path / "ipc_dict_vllm",
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        max_tokens=16,
        max_length=64,
        max_turns=2,
        rollout_concurrency=1,
        family="qwen4_moe",
        processor=tok,
    )
    assert closed_vllm == ["dict-sid-d0"]

    # Also test fsdp_grpo turn-batched open_session dict unwrapping
    closed_fsdp: list[str] = []

    class _FakeFSDPClient:
        def generate_batch(self, tasks, **_kwargs):
            return {
                "tasks": [
                    {
                        "task_id": tasks[0]["task_id"],
                        "prompt_token_ids": [1, 2, 3],
                        "candidates": [
                            {
                                "candidate_id": "fc0",
                                "token_ids": [11, 12],
                                "old_logprobs": [-0.2, -0.2],
                                "raw_text": "done",
                                "finish_reason": "stop",
                                "truncated": False,
                            }
                        ],
                    }
                ],
                "elapsed_seconds": 0.01,
                "total_completion_tokens": 2,
            }

    class _DictSessFSDPExec(_DictSessToolExec):
        def close_session(self, session_id: str) -> None:
            assert isinstance(session_id, str)
            closed_fsdp.append(session_id)

    fsdp_grpo.run_node_multiturn_rollout_step(
        vllm_client=_FakeFSDPClient(),
        tool_executor=_DictSessFSDPExec(),
        tokenize_fn=lambda s: tok(s)["input_ids"],
        step_prompts=step_prompt,
        adapter_name=None,
        group_size=1,
        policy_version=0,
        global_step=1,
        max_tokens=16,
        max_length=64,
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        reasoning_effort="low",
        stop_token_ids=[2],
        return_routed_experts=False,
        step_ipc_dir=tmp_path / "ipc_dict_fsdp",
        max_concurrency=1,
        seed=1,
        max_turns=2,
        family="qwen4_moe",
        processor=tok,
    )
    assert closed_fsdp == ["dict-sid-d0"]


def test_vllm_url_normalization_strips_trailing_v1_and_hits_root_health():
    from nlop.node_lora.vllm_rust_client import VLLMRustClient, VLLMRustClientConfig
    from nlop.rl_lora.vllm_backend import VLLMServerConfig

    seen_requests: list[tuple[str, str]] = []

    def _recording_transport(method: str, url: str, _headers: Any, _body: Any, _timeout: float):
        seen_requests.append((method, url))
        if url.endswith("/health"):
            return 200, b"ok"
        if url.endswith("/v1/models"):
            return 200, b'{"data": [{"id": "base-model"}]}'
        return 404, b"not found"

    for raw_url in ("http://127.0.0.1:8100/v1", "http://127.0.0.1:8100/v1/"):
        seen_requests.clear()
        cfg = VLLMRustClientConfig(base_url=raw_url, base_model="base-model")
        assert cfg.normalized_base_url == "http://127.0.0.1:8100"
        client = VLLMRustClient(cfg, transport=_recording_transport)
        res = client.health()
        assert res == {"healthy": True, "models": ["base-model"]}
        assert seen_requests == [
            ("GET", "http://127.0.0.1:8100/health"),
            ("GET", "http://127.0.0.1:8100/v1/models"),
        ]

    # Do not strip non-/v1 path suffixes (e.g. /v10) or root URLs without /v1
    assert VLLMRustClientConfig(base_url="http://127.0.0.1:8100/v10").normalized_base_url == (
        "http://127.0.0.1:8100/v10"
    )
    assert VLLMServerConfig(base_url="http://127.0.0.1:8100/v1").normalized_base_url == (
        "http://127.0.0.1:8100"
    )
    assert VLLMServerConfig(base_url="http://127.0.0.1:8100/v1/").normalized_base_url == (
        "http://127.0.0.1:8100"
    )
    assert vllm_train.normalize_vllm_urls(
        "http://127.0.0.1:8100/v1",
        ["http://127.0.0.1:8100/v1/", "http://127.0.0.1:8101/v1"],
    ) == ["http://127.0.0.1:8100", "http://127.0.0.1:8101"]


def test_turn0_qwen35_and_qwen4_text_use_completions_with_tool_call_parsing(tmp_path: Path):
    import json

    from nlop.node_lora.vllm_rust_client import (
        VLLMRustClient,
        VLLMRustClientConfig,
        build_vllm_serve_command,
    )
    from nlop.rl_lora.vllm_backend import MoERoutingLayout

    bash_tools = [
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run a shell command.",
                "parameters": {
                    "type": "object",
                    "properties": {"cmd": {"type": "string"}},
                    "required": ["cmd"],
                },
            },
        }
    ]
    tok = _DummyTokenizer()

    # 1) qwen3_5 & qwen4_moe text-only Turn 0 with tool_declarations MUST emit prompt_token_ids,
    #    hit /v1/completions with exact HF tokens, and parse <tool_call> from raw completion text.
    for fam_name, stop_ids in (("qwen3_5", [151645]), ("qwen4_moe", [248046])):
        seen_http: list[tuple[str, dict[str, Any]]] = []
        executed_tools: list[tuple[str, dict[str, Any], int]] = []

        def _transport(
            method: str,
            url: str,
            _headers: dict[str, str],
            body: bytes | None,
            _timeout: float,
            _stop: list[int] = stop_ids,
        ) -> tuple[int, bytes]:
            del method
            payload = json.loads(body.decode("utf-8")) if body else {}
            seen_http.append((url, payload))
            assert url.endswith("/v1/completions"), f"Expected /v1/completions, got {url}"
            p_ids = list(payload["prompt"])
            if len(seen_http) == 1:
                raw_txt = (
                    "plan</think>\n"
                    "<tool_call>\n"
                    "<function=bash>\n<parameter=cmd>\nlean --version\n</parameter>\n</function>\n"
                    "</tool_call>"
                )
            else:
                raw_txt = "verified</think>\nDone."
            toks = [30, 31, _stop[0]]
            return 200, json.dumps(
                {
                    "prompt_token_ids": p_ids,
                    "choices": [
                        {
                            "text": raw_txt,
                            "finish_reason": "stop",
                            "token_ids": toks,
                            "logprobs": {"token_logprobs": [-0.2, -0.3, -0.1]},
                        }
                    ],
                }
            ).encode("utf-8")

        def _exec_tool(
            tool_name: str,
            args: dict[str, Any],
            task_id: str,
            turn: int,
            _exec_log: list[tuple[str, dict[str, Any], int]] = executed_tools,
        ) -> dict[str, Any]:
            del task_id
            _exec_log.append((tool_name, dict(args), turn))
            return {"ok": True, "output": "Lean 4.34.0", "done": False}

        client = VLLMRustClient(
            VLLMRustClientConfig(
                base_url="http://127.0.0.1:8000",
                base_model="test-model",
                model_family=fam_name,
                layout=MoERoutingLayout(
                    num_hidden_layers=1, num_passes=1, num_experts=4, num_experts_per_tok=1
                ),
            ),
            transport=_transport,
        )
        step_prompts = [
            {
                "id": f"task_{fam_name}",
                "prompt_text": "Check Lean version using bash.",
                "vllm_prompt": "<|im_start|>user\nCheck Lean version using bash.<|im_end|>\n<|im_start|>assistant\n<think>\n",
                "prompt_ids": [1, 2, 3, 4],
                "prefilled_open": True,
                "prefilled_text": False,
                "tool_declarations": bash_tools,
                "image_path": None,
                "image_paths": [],
            }
        ]
        resp = fsdp_grpo.run_node_multiturn_rollout_step(
            vllm_client=client,
            tool_executor=_exec_tool,
            tokenize_fn=lambda s: tok(s)["input_ids"],
            step_prompts=step_prompts,
            adapter_name=None,
            group_size=1,
            policy_version=0,
            global_step=1,
            max_tokens=32,
            max_length=512,
            temperature=1.0,
            top_p=1.0,
            top_k=-1,
            reasoning_effort="low",
            stop_token_ids=stop_ids,
            return_routed_experts=False,
            step_ipc_dir=tmp_path / f"ipc_{fam_name}",
            max_concurrency=2,
            seed=11,
            max_turns=3,
            family=fam_name,
            processor=tok,
            per_rollout_async=True,
        )
        assert len(seen_http) == 2
        assert seen_http[0][1]["prompt"] == [1, 2, 3, 4]
        assert len(seen_http[1][1]["prompt"]) > 4
        assert executed_tools == [("bash", {"cmd": "lean --version"}, 0)]
        cand = resp["tasks"][0]["candidates"][0]
        assert cand["num_turns"] == 2
        assert cand["tool_calls_executed"] == 1

    # 2) Vision qwen3_5 Turn 0 + glm5_next/inkling2 Turn 0 keep /v1/chat/completions (no prompt_token_ids)
    img_file = tmp_path / "tiny.png"
    img_file.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    for fam_name, img_p in (
        ("qwen3_5", str(img_file)),
        ("glm5_next", None),
        ("inkling2", None),
    ):
        observed_entries: list[dict[str, Any]] = []

        def _inspect_turn_fn(
            req_payload: dict[str, Any],
            _ep_idx: int,
            _ep: Any,
            _obs: list[dict[str, Any]] = observed_entries,
        ) -> dict[str, Any]:
            entry = req_payload["tasks"][0]
            _obs.append(dict(entry))
            return {
                "prompt_token_ids": [1, 2, 3, 4],
                "candidate": {
                    "candidate_id": f"{entry['task_id']}-c0",
                    "token_ids": [20, 21],
                    "old_logprobs": [-0.1, -0.2],
                    "raw_text": "done",
                    "finish_reason": "stop",
                    "truncated": False,
                },
                "elapsed_seconds": 0.01,
                "output_tokens": 2,
            }

        vllm_train.run_async_per_rollout_step(
            rollout_turn_fn=_inspect_turn_fn,
            tool_executor=lambda **_kw: {"ok": True, "output": "ok", "done": True},
            tokenize_fn=lambda s: tok(s)["input_ids"],
            global_step=1,
            policy_version=0,
            active_vllm_dir=None,
            step_prompts=[
                {
                    "id": f"t_{fam_name}",
                    "prompt_text": "hi",
                    "vllm_prompt": "hi",
                    "prompt_ids": [1, 2, 3, 4],
                    "prefilled_open": False,
                    "prefilled_text": False,
                    "tool_declarations": bash_tools,
                    "image_path": img_p,
                    "image_paths": [img_p] if img_p else [],
                }
            ],
            reasoning_effort="low",
            group_size=1,
            seed=3,
            r3_mode="off",
            step_ipc_dir=tmp_path / f"ipc_keep_{fam_name}_{bool(img_p)}",
            temperature=1.0,
            top_p=1.0,
            top_k=-1,
            max_tokens=16,
            max_length=128,
            max_turns=2,
            rollout_concurrency=1,
            family=fam_name,
            processor=tok,
        )
        assert len(observed_entries) == 1
        assert "prompt_token_ids" not in observed_entries[0]

    # 3) build_vllm_serve_command optional --enable-auto-tool-choice / --tool-call-parser flags
    cmd_default, _ = build_vllm_serve_command(
        weights_path="/tmp/w",
        allowed_lora_path_prefixes="/tmp/lora",
        model_family="qwen3_5",
    )
    assert "--enable-auto-tool-choice" not in cmd_default
    assert "--tool-call-parser" not in cmd_default
    assert "--reasoning-parser" not in cmd_default

    cmd_tools, _ = build_vllm_serve_command(
        weights_path="/tmp/w",
        allowed_lora_path_prefixes="/tmp/lora",
        model_family="qwen3_5",
        enable_auto_tool_choice=True,
        tool_call_parser="qwen3_coder",
    )
    assert "--enable-auto-tool-choice" in cmd_tools
    assert "--tool-call-parser" in cmd_tools
    assert cmd_tools[cmd_tools.index("--tool-call-parser") + 1] == "qwen3_coder"
    assert "--reasoning-parser" not in cmd_tools

    with pytest.raises(ValueError, match="tool_call_parser"):
        build_vllm_serve_command(
            weights_path="/tmp/w",
            allowed_lora_path_prefixes="/tmp/lora",
            model_family="qwen3_5",
            tool_call_parser="   ",
        )


def test_penalize_truncated_failures_and_soft_overlong_buffer_shaping():
    # Default behavior remains strictly backward compatible (rollout_mask=0.0 on truncated failure)
    adv_def, mu_def, eff_def, sig_def, _ = loss_mod.compute_dapo_group_advantages(
        [1.0, 0.0],
        [False, True],
        advantage_norm="dr_grpo",
    )
    assert sig_def is True
    assert eff_def == [1.0, 0.0]
    assert mu_def == [1.0, 0.0]
    assert adv_def == [0.5, -0.5]

    # Case 1: Mixed [1.0, 0.0(trunc)] with penalize_truncated_failures=True & overlong_penalty_coef=0.5
    adv_mix, mu_mix, eff_mix, sig_mix, _ = loss_mod.compute_dapo_group_advantages(
        [1.0, 0.0],
        [False, True],
        advantage_norm="dr_grpo",
        penalize_truncated_failures=True,
        overlong_penalty_coef=0.5,
        overlong_buffer_tokens=4096,
        response_lengths=[2000, 32768],
        max_response_tokens=32768,
    )
    assert sig_mix is True
    assert mu_mix == [1.0, 1.0]
    assert eff_mix == [1.0, -0.5]
    assert math.isclose(adv_mix[0], 0.75, rel_tol=1e-9)
    assert math.isclose(adv_mix[1], -0.75, rel_tol=1e-9)

    # Case 2: Both raw rewards 0.0 (0/2 pass) -> shaping still records masked rewards & mu=1.0,
    # but has_signal is False so all-fail groups NEVER train on truncation differences alone.
    adv_zero, mu_zero, eff_zero, sig_zero, _ = loss_mod.compute_dapo_group_advantages(
        [0.0, 0.0],
        [False, True],
        advantage_norm="dr_grpo",
        penalize_truncated_failures=True,
        overlong_penalty_coef=0.5,
        overlong_buffer_tokens=4096,
        response_lengths=[1500, 32768],
        max_response_tokens=32768,
    )
    assert sig_zero is False
    assert mu_zero == [1.0, 1.0]
    assert eff_zero == [0.0, -0.5]
    assert adv_zero == [0.0, 0.0]

    # Case 3: Both raw rewards 1.0 (2/2 pass) with length in buffer -> shaped reward differs
    # ([1.0, 0.75]), but has_signal is False so all-pass groups NEVER train on length alone.
    adv_buf, mu_buf, eff_buf, sig_buf, _ = loss_mod.compute_dapo_group_advantages(
        [1.0, 1.0],
        [False, False],
        advantage_norm="dr_grpo",
        penalize_truncated_failures=True,
        overlong_penalty_coef=0.5,
        overlong_buffer_tokens=4096,
        response_lengths=[4000, 30720],
        max_response_tokens=32768,
    )
    assert sig_buf is False
    assert mu_buf == [1.0, 1.0]
    assert math.isclose(eff_buf[0], 1.0, rel_tol=1e-9)
    assert math.isclose(eff_buf[1], 0.75, rel_tol=1e-9)
    assert adv_buf == [0.0, 0.0]

    # Case 4: Mixed-pass group [1.0(short), 1.0(long-in-buffer), 0.0(trunc)] -> genuine signal
    # AND soft buffer lowers the overlong verified proof advantage vs the short verified proof.
    adv_m3, mu_m3, eff_m3, sig_m3, _ = loss_mod.compute_dapo_group_advantages(
        [1.0, 1.0, 0.0],
        [False, False, True],
        advantage_norm="dr_grpo",
        penalize_truncated_failures=True,
        overlong_penalty_coef=0.5,
        overlong_buffer_tokens=4096,
        response_lengths=[4000, 30720, 32768],
        max_response_tokens=32768,
        passed_flags=[True, True, False],
    )
    assert sig_m3 is True
    assert mu_m3 == [1.0, 1.0, 1.0]
    assert math.isclose(eff_m3[0], 1.0, rel_tol=1e-9)
    assert math.isclose(eff_m3[1], 0.75, rel_tol=1e-9)
    assert math.isclose(eff_m3[2], -0.5, rel_tol=1e-9)
    assert adv_m3[0] > adv_m3[1] > 0.0 > adv_m3[2]

    # Case 5: Clean overlong_penalty_coef=0.0 + penalize_truncated_failures=False preserves
    # mu_i=0 on truncated failures and exact 1.000 on verified proofs regardless of length.
    adv_clean, mu_clean, eff_clean, sig_clean, _ = loss_mod.compute_dapo_group_advantages(
        [1.0, 0.0],
        [False, True],
        advantage_norm="dr_grpo",
        penalize_truncated_failures=False,
        overlong_penalty_coef=0.0,
        overlong_buffer_tokens=4096,
        response_lengths=[32000, 32768],
        max_response_tokens=32768,
        passed_flags=[True, False],
    )
    assert sig_clean is True
    assert eff_clean == [1.0, 0.0]
    assert mu_clean == [1.0, 0.0]
    assert adv_clean == [0.5, -0.5]


def test_score_and_group_vllm_rollouts_excludes_infra_build_faults():
    long_err = "lake build failed: " + ("x" * 400)

    class _InfraFaultReward:
        def score_batch(self, candidates, **_kwargs):
            results = []
            for c in candidates:
                if c.task_id == "t_infra":
                    results.append(
                        RewardCandidateResult(
                            candidate_id=c.candidate_id,
                            reward=0.0,
                            passed=False,
                            status="challenge_build_failed",
                            error=long_err,
                        )
                    )
                else:
                    ok = c.candidate_id.endswith("-0")
                    results.append(
                        RewardCandidateResult(
                            candidate_id=c.candidate_id,
                            reward=1.0 if ok else 0.0,
                            passed=ok,
                            status="ok" if ok else "wrong",
                        )
                    )
            return RewardBatchResult(
                request_id="req-infra",
                request_sha256="sha-infra",
                results=results,
                evaluator_identity="c" * 64,
                controls_passed=True,
                provenance={"env": "stub"},
            )

    prompts = [
        {"id": "t_infra", "prompt_text": "p0", "prompt_ids": [1, 2], "metadata": None},
    ]
    vllm_tasks = [
        {
            "task_id": "t_infra",
            "candidates": [
                {
                    "candidate_id": "t_infra-0",
                    "truncated": False,
                    "token_ids": [10, 11],
                    "old_logprobs": [-0.2, -0.3],
                    "assistant_mask": [1, 1],
                },
                {
                    "candidate_id": "t_infra-1",
                    "truncated": False,
                    "token_ids": [12, 13],
                    "old_logprobs": [-0.2, -0.3],
                    "assistant_mask": [1, 1],
                },
            ],
        }
    ]
    packed_only_infra = vllm_train.score_and_group_vllm_rollouts(
        step_prompts=prompts,
        vllm_tasks=vllm_tasks,
        reward_backend=_InfraFaultReward(),
        global_step=1,
        policy_version=0,
        advantage_norm="dr_grpo",
        on_control_fault="abort",
        max_consecutive_control_faults=2,
        identity_box={"evaluator_identity": "c" * 64},
        consecutive_control_faults=1,
        loss_mode="cispo",
    )
    assert packed_only_infra["valid_items"] == []
    assert packed_only_infra["all_rewards"] == []
    assert packed_only_infra["valid_groups"] == 0
    assert packed_only_infra["infra_excluded_count"] == 1
    # Infra fault must NOT increment consecutive_control_faults
    assert packed_only_infra["consecutive_control_faults"] == 1
    assert len(packed_only_infra["excluded_fault_tasks"]) == 1
    fault_entry = packed_only_infra["excluded_fault_tasks"][0]
    assert fault_entry["task_id"] == "t_infra"
    assert fault_entry["kind"] == "challenge_build_failed"
    assert fault_entry["error"] == long_err[:300]

    # Mixed batch: infra-faulted task is excluded while valid mixed task still trains cleanly
    prompts_mixed = [
        {"id": "t_infra", "prompt_text": "p0", "prompt_ids": [1, 2], "metadata": None},
        {"id": "t_ok", "prompt_text": "p1", "prompt_ids": [3, 4], "metadata": None},
    ]
    vllm_tasks_mixed = [
        vllm_tasks[0],
        {
            "task_id": "t_ok",
            "candidates": [
                {
                    "candidate_id": "t_ok-0",
                    "truncated": False,
                    "token_ids": [20, 21],
                    "old_logprobs": [-0.2, -0.3],
                    "assistant_mask": [1, 1],
                },
                {
                    "candidate_id": "t_ok-1",
                    "truncated": False,
                    "token_ids": [22, 23],
                    "old_logprobs": [-0.4, -0.5],
                    "assistant_mask": [1, 1],
                },
            ],
        },
    ]
    packed_mixed = vllm_train.score_and_group_vllm_rollouts(
        step_prompts=prompts_mixed,
        vllm_tasks=vllm_tasks_mixed,
        reward_backend=_InfraFaultReward(),
        global_step=2,
        policy_version=0,
        advantage_norm="dr_grpo",
        on_control_fault="abort",
        max_consecutive_control_faults=2,
        identity_box={"evaluator_identity": "c" * 64},
        consecutive_control_faults=1,
        loss_mode="cispo",
    )
    assert packed_mixed["infra_excluded_count"] == 1
    assert packed_mixed["valid_groups"] == 1
    assert packed_mixed["nonzero_var_groups"] == 1
    assert packed_mixed["mean_reward"] == 0.5
    assert packed_mixed["pass_rate"] == 0.5
    assert [p["id"] for p, _, _ in packed_mixed["valid_items"]] == ["t_ok", "t_ok"]


def test_dynamic_sampling_accumulates_mixed_groups_and_cli_identity_compat():
    def _make_pack(task_id: str, mixed: bool) -> dict[str, Any]:
        prompt = {"id": task_id, "prompt_text": task_id, "prompt_ids": [1, 2], "metadata": None}
        if not mixed:
            return {
                "valid_items": [],
                "excluded_fault_tasks": [],
                "straggler_excluded_tasks": [],
                "task_summaries": [{"task_id": task_id, "has_signal": False}],
                "all_rewards": [0.0, 0.0],
                "all_passed": [False, False],
                "mean_reward": 0.0,
                "pass_rate": 0.0,
                "mean_metrics": {"tok": 100.0},
                "valid_ok_count": 0,
                "trunc_count": 2,
                "total_cands": 2,
                "valid_groups": 1,
                "nonzero_var_groups": 0,
                "dropped_zero_var_groups": 1,
                "infra_excluded_count": 0,
                "z_pos": 0.0,
                "z_neg": 0.0,
                "global_active_tokens": 0.0,
                "consecutive_control_faults": 0,
            }
        items = [
            (
                prompt,
                {
                    "candidate_id": f"{task_id}-0",
                    "token_ids": [10, 11],
                    "old_logprobs": [-0.2, -0.3],
                    "assistant_mask": [1, 1],
                    "rollout_mask": 1.0,
                },
                0.5,
            ),
            (
                prompt,
                {
                    "candidate_id": f"{task_id}-1",
                    "token_ids": [12, 13, 14],
                    "old_logprobs": [-0.2, -0.3, -0.4],
                    "assistant_mask": [1, 1, 1],
                    "rollout_mask": 1.0,
                },
                -0.5,
            ),
        ]
        return {
            "valid_items": items,
            "excluded_fault_tasks": [],
            "straggler_excluded_tasks": [],
            "task_summaries": [{"task_id": task_id, "has_signal": True}],
            "all_rewards": [1.0, 0.0],
            "all_passed": [True, False],
            "mean_reward": 0.5,
            "pass_rate": 0.5,
            "mean_metrics": {"tok": 50.0},
            "valid_ok_count": 1,
            "trunc_count": 0,
            "total_cands": 2,
            "valid_groups": 1,
            "nonzero_var_groups": 1,
            "dropped_zero_var_groups": 0,
            "infra_excluded_count": 0,
            "z_pos": 1.0,
            "z_neg": 1.5,
            "global_active_tokens": 5.0,
            "consecutive_control_faults": 0,
        }

    # Round 0 finds 1 mixed group, Round 1 finds 0, Round 2 finds 1 -> accumulates BOTH Round 0 + Round 2!
    r0 = _make_pack("r0", mixed=True)
    rounds = {
        1: _make_pack("r1", mixed=False),
        2: _make_pack("r2", mixed=True),
        3: _make_pack("r3", mixed=True),
    }
    seen_rounds: list[int] = []

    def _resample_fn(r_idx: int) -> dict[str, Any]:
        seen_rounds.append(r_idx)
        return rounds[r_idx]

    acc, used = vllm_train.accumulate_cispo_resample_step(
        r0,
        loss_mode="cispo",
        min_mixed_groups=2,
        max_resample_rounds=3,
        stop_requested=False,
        resample_once_fn=_resample_fn,
    )
    # Stopped as soon as 2 mixed groups were accumulated (did not run round 3!)
    assert seen_rounds == [1, 2]
    assert used == 2
    assert acc["nonzero_var_groups"] == 2
    assert acc["valid_groups"] == 3
    assert acc["dropped_zero_var_groups"] == 1
    assert len(acc["valid_items"]) == 4
    assert [p["id"] for p, _, _ in acc["valid_items"]] == ["r0", "r0", "r2", "r2"]
    assert math.isclose(acc["z_pos"], 2.0, rel_tol=1e-9)
    assert math.isclose(acc["z_neg"], 3.0, rel_tol=1e-9)
    assert math.isclose(acc["global_active_tokens"], 10.0, rel_tol=1e-9)

    # CLI flags & identity.json backwards compatibility
    base_argv = [
        "--model",
        "dummy-model",
        "--curriculum-jsonl",
        "dummy.jsonl",
        "--data-dir",
        "/tmp",
        "--output-dir",
        "/tmp/wp3-out",
        "--reward-url",
        "http://127.0.0.1:9001",
    ]
    v_def = vllm_train.arguments(base_argv)
    f_def = fsdp_grpo.arguments(base_argv)
    assert v_def.penalize_truncated_failures is False and f_def.penalize_truncated_failures is False
    assert v_def.overlong_penalty_coef == 0.0 and f_def.overlong_penalty_coef == 0.0
    assert v_def.overlong_buffer_tokens == 0 and f_def.overlong_buffer_tokens == 0
    assert v_def.min_mixed_groups == 1 and f_def.min_mixed_groups == 1

    v_id_def = vllm_train.build_training_identity(
        v_def,
        curriculum_sha256="abc",
        ref_mode="disable_adapter",
        init_adapter_sha256=None,
        lora_rank=16,
        lora_alpha=32,
        target_modules=["q_proj"],
        model_family="qwen4_moe",
        effective_r3_mode="off",
    )
    f_id_def = fsdp_grpo.build_node_grpo_identity(
        f_def,
        curriculum_sha256="abc",
        ref_mode="disable_adapter",
        init_adapter_sha256=None,
        lora_rank=16,
        lora_alpha=32,
        target_modules=["q_proj"],
        model_family="qwen4_moe",
        effective_r3_mode="off",
        world_size=2,
    )
    for k in (
        "penalize_truncated_failures",
        "overlong_penalty_coef",
        "overlong_buffer_tokens",
        "min_mixed_groups",
    ):
        assert k not in v_id_def
        assert k not in f_id_def

    audit_argv = base_argv + [
        "--penalize-truncated-failures",
        "--overlong-penalty-coef",
        "0.5",
        "--overlong-buffer-tokens",
        "4096",
        "--min-mixed-groups",
        "2",
    ]
    v_aud = vllm_train.arguments(audit_argv)
    f_aud = fsdp_grpo.arguments(audit_argv)
    v_id_aud = vllm_train.build_training_identity(
        v_aud,
        curriculum_sha256="abc",
        ref_mode="disable_adapter",
        init_adapter_sha256=None,
        lora_rank=16,
        lora_alpha=32,
        target_modules=["q_proj"],
        model_family="qwen4_moe",
        effective_r3_mode="off",
    )
    f_id_aud = fsdp_grpo.build_node_grpo_identity(
        f_aud,
        curriculum_sha256="abc",
        ref_mode="disable_adapter",
        init_adapter_sha256=None,
        lora_rank=16,
        lora_alpha=32,
        target_modules=["q_proj"],
        model_family="qwen4_moe",
        effective_r3_mode="off",
        world_size=2,
    )
    for ident in (v_id_aud, f_id_aud):
        assert ident["penalize_truncated_failures"] is True
        assert ident["overlong_penalty_coef"] == 0.5
        assert ident["overlong_buffer_tokens"] == 4096
        assert ident["min_mixed_groups"] == 2


def test_run_async_per_rollout_step_routed_experts_trims_trailing_tool_tokens(
    tmp_path: Path,
) -> None:
    tok = _DummyTokenizer()
    counter = {"n": 0}
    cnt_lock = threading.Lock()

    def _save_routed(
        ipc_dir: Path,
        prompt_ids: list[int],
        toks: list[int],
        *,
        corrupt_delta: int = 0,
    ) -> tuple[str, list[int]]:
        with cnt_lock:
            counter["n"] += 1
            idx = counter["n"]
        seq_len = max(1, len(prompt_ids) + len(toks) - 1 + corrupt_delta)
        arr = np.zeros((seq_len, 2, 2), dtype=np.int32)
        p = ipc_dir / f"seg_{idx}.npy"
        p.parent.mkdir(parents=True, exist_ok=True)
        np.save(p, arr)
        return str(p), list(arr.shape)

    def _make_prompt(tid: str) -> dict[str, Any]:
        return {
            "id": tid,
            "prompt_text": f"task {tid}",
            "vllm_prompt": f"<user>task {tid}</user>\n<assistant>",
            "prompt_ids": [1, 2, 3],
            "prefilled_open": False,
            "prefilled_text": False,
            "image_path": None,
            "image_paths": [],
        }

    # --- Subcase A & B: straggler_cutoff after tool append (2 segs AND 1 seg) ---
    for single_seg_only, corrupt_short in ((False, False), (True, False), (True, True)):
        fast_done = threading.Event()
        slow_in_target_tool = threading.Event()
        sub_dir = tmp_path / f"strag_{single_seg_only}_{corrupt_short}"

        class _CutoffToolExecutor:
            def execute_tool(
                self,
                *,
                tool_name: str,
                args: dict[str, Any],
                task_id: str,
                turn: int,
                **_kwargs: Any,
            ) -> dict[str, Any]:
                del tool_name, task_id, turn
                if args.get("wait_fast"):
                    slow_in_target_tool.set()
                    fast_done.wait(timeout=2.0)
                    time.sleep(0.02)
                return {
                    "ok": True,
                    "output": "tool output trailing tokens",
                    "done": False,
                }

        def _cutoff_rollout_turn(
            req_payload: dict[str, Any], _ep_idx: int, _ep_url: str
        ) -> dict[str, Any]:
            entry = req_payload["tasks"][0]
            tid = entry["task_id"]
            pids = list(entry.get("expected_prompt_token_ids") or [1, 2, 3])
            toks = [30, 31, 32, 33, 34, 35]
            if "-fast-" in tid:
                slow_in_target_tool.wait(timeout=2.0)
                raw = "done"
            elif tid.endswith("::s0t0"):
                wait_flag = "true" if single_seg_only else "false"
                raw = f'<tool_call>{{"name": "bash", "arguments": {{"wait_fast": {wait_flag}}}}}</tool_call>'
            else:
                raw = '<tool_call>{"name": "bash", "arguments": {"wait_fast": true}}</tool_call>'
            r_path, r_shape = _save_routed(
                sub_dir / "raw",
                pids,
                toks,
                corrupt_delta=-2 if (corrupt_short and "-slow-" in tid) else 0,
            )
            if "-fast-" in tid:
                fast_done.set()
            return {
                "prompt_token_ids": pids,
                "candidate": {
                    "candidate_id": f"{tid}-c0",
                    "token_ids": toks,
                    "old_logprobs": [-0.2] * len(toks),
                    "raw_text": raw,
                    "finish_reason": "stop",
                    "truncated": False,
                    "routed_experts_path": r_path,
                    "routed_experts_shape": r_shape,
                },
                "elapsed_seconds": 0.005,
                "output_tokens": len(toks),
            }

        kwargs = {
            "rollout_turn_fn": _cutoff_rollout_turn,
            "tool_executor": _CutoffToolExecutor(),
            "tokenize_fn": lambda s: tok(s)["input_ids"],
            "global_step": 1,
            "policy_version": 0,
            "active_vllm_dir": None,
            "step_prompts": [_make_prompt("fast"), _make_prompt("slow")],
            "reasoning_effort": "low",
            "group_size": 1,
            "seed": 7,
            "r3_mode": "replay",
            "step_ipc_dir": sub_dir,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": -1,
            "max_tokens": 32,
            "max_length": 512,
            "max_turns": 4,
            "rollout_concurrency": 4,
            "straggler_cutoff": 0.5,
            "straggler_grace_seconds": 0.0,
            "family": "qwen4_moe",
            "processor": tok,
        }
        if corrupt_short:
            with pytest.raises(RuntimeError, match="Merged routed_experts length mismatch"):
                vllm_train.run_async_per_rollout_step(**kwargs)
            continue

        resp = vllm_train.run_async_per_rollout_step(**kwargs)
        slow_cand = [t for t in resp["tasks"] if t["task_id"] == "slow"][0]["candidates"][0]
        assert slow_cand["stop_reason"] == "straggler_cutoff"
        assert slow_cand["truncated"] is True
        expected_turns = 1 if single_seg_only else 2
        assert len(slow_cand["turns"]) == expected_turns
        assert slow_cand["turns"][-1]["tool_response"] is not None
        assert (
            len(slow_cand["token_ids"])
            == len(slow_cand["assistant_mask"])
            == len(slow_cand["old_logprobs"])
        )
        arr = np.load(slow_cand["routed_experts_path"])
        assert arr.shape[0] == len(slow_cand["prompt_ids"]) + len(slow_cand["token_ids"]) - 1

    # --- Subcase C: max_length triggered after Turn 1 appends tool_token_ids ---
    class _LongToolExecutor:
        def execute_tool(self, **_kwargs: Any) -> dict[str, Any]:
            return {"ok": True, "output": "x" * 24, "done": False}

    def _maxlen_rollout_turn(
        req_payload: dict[str, Any], _ep_idx: int, _ep_url: str
    ) -> dict[str, Any]:
        entry = req_payload["tasks"][0]
        pids = list(entry.get("expected_prompt_token_ids") or [1, 2, 3])
        toks = [40, 41, 42, 43, 44, 45]
        r_path, r_shape = _save_routed(tmp_path / "maxlen" / "raw", pids, toks)
        return {
            "prompt_token_ids": pids,
            "candidate": {
                "candidate_id": f"{entry['task_id']}-c0",
                "token_ids": toks,
                "old_logprobs": [-0.1] * len(toks),
                "raw_text": '<tool_call>{"name": "bash", "arguments": {}}</tool_call>',
                "finish_reason": "stop",
                "truncated": False,
                "routed_experts_path": r_path,
                "routed_experts_shape": r_shape,
            },
            "elapsed_seconds": 0.005,
            "output_tokens": len(toks),
        }

    resp_len = vllm_train.run_async_per_rollout_step(
        rollout_turn_fn=_maxlen_rollout_turn,
        tool_executor=_LongToolExecutor(),
        tokenize_fn=lambda s: [20 + (ord(c) % 40) for c in s[:16]] or [21],
        global_step=2,
        policy_version=0,
        active_vllm_dir=None,
        step_prompts=[_make_prompt("maxlen")],
        reasoning_effort="low",
        group_size=1,
        seed=11,
        r3_mode="replay",
        step_ipc_dir=tmp_path / "maxlen",
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        max_tokens=32,
        max_length=40,
        max_turns=5,
        max_consecutive_identical_tool_calls=10,
        rollout_concurrency=1,
        family="qwen4_moe",
        processor=tok,
    )
    len_cand = resp_len["tasks"][0]["candidates"][0]
    assert len_cand["stop_reason"] == "max_length"
    assert len_cand["truncated"] is True
    assert len_cand["turns"][-1]["tool_response"] is not None
    arr_len = np.load(len_cand["routed_experts_path"])
    assert arr_len.shape[0] == len(len_cand["prompt_ids"]) + len(len_cand["token_ids"]) - 1

    # --- Subcase D: max_segments=2 compaction + seg 1 hitting max_segments ---
    def _compact_rollout_turn(
        req_payload: dict[str, Any], _ep_idx: int, _ep_url: str
    ) -> dict[str, Any]:
        entry = req_payload["tasks"][0]
        pids = list(entry.get("expected_prompt_token_ids") or [1, 2, 3])
        toks = [50, 51, 52, 53, 54, 55]
        is_summary = "::summary" in entry["task_id"]
        raw = (
            "summary text"
            if is_summary
            else '<tool_call>{"name": "bash", "arguments": {}}</tool_call>'
        )
        r_path, r_shape = _save_routed(tmp_path / "maxseg" / "raw", pids, toks)
        return {
            "prompt_token_ids": pids,
            "candidate": {
                "candidate_id": f"{entry['task_id']}-c0",
                "token_ids": toks,
                "old_logprobs": [-0.1] * len(toks),
                "raw_text": raw,
                "finish_reason": "stop",
                "truncated": False,
                "routed_experts_path": r_path,
                "routed_experts_shape": r_shape,
            },
            "elapsed_seconds": 0.005,
            "output_tokens": len(toks),
        }

    resp_seg = vllm_train.run_async_per_rollout_step(
        rollout_turn_fn=_compact_rollout_turn,
        tool_executor=_LongToolExecutor(),
        tokenize_fn=lambda s: [20 + (ord(c) % 40) for c in s[:10]] or [21],
        global_step=3,
        policy_version=0,
        active_vllm_dir=None,
        step_prompts=[_make_prompt("maxseg")],
        reasoning_effort="low",
        group_size=1,
        seed=13,
        r3_mode="replay",
        step_ipc_dir=tmp_path / "maxseg",
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        max_tokens=32,
        max_length=128,
        max_turns=6,
        max_consecutive_identical_tool_calls=10,
        rollout_concurrency=1,
        compaction_window_tokens=64,
        compact_at_tokens=20,
        max_segments=2,
        family="qwen4_moe",
        processor=tok,
    )
    seg_cand = resp_seg["tasks"][0]["candidates"][0]
    assert seg_cand["stop_reason"] == "max_segments"
    assert seg_cand["truncated"] is True
    assert len(seg_cand["segments"]) == 2
    for seg in seg_cand["segments"]:
        assert len(seg["token_ids"]) == len(seg["assistant_mask"]) == len(seg["old_logprobs"])
        seg_arr = np.load(seg["routed_experts_path"])
        assert seg_arr.shape[0] == len(seg["prompt_ids"]) + len(seg["token_ids"]) - 1


def test_sync_and_node_multiturn_rollout_step_routed_experts_trims_trailing_tool_tokens(
    tmp_path: Path,
) -> None:
    counter = {"n": 0}

    def _tokenize(text: str) -> list[int]:
        return [20 + (ord(c) % 40) for c in text[:18]] or [21]

    class _SyncToolExecutor:
        def execute_tool(self, **_kwargs: Any) -> dict[str, Any]:
            return {"ok": True, "output": "z" * 24, "done": False}

    for is_node in (False, True):
        for max_length_val, expected_turns in ((26, 1), (45, 2)):
            run_dir = tmp_path / f"{'node' if is_node else 'vllm'}_{expected_turns}"

            def _gen_fn(
                req_payload: dict[str, Any],
                _run_dir: Path = run_dir,
            ) -> dict[str, Any]:
                out_tasks: list[dict[str, Any]] = []
                for t in req_payload["tasks"]:
                    pids = list(t.get("expected_prompt_token_ids") or [1, 2, 3])
                    toks = [40, 41, 42, 43, 44, 45]
                    counter["n"] += 1
                    arr = np.zeros((len(pids) + len(toks) - 1, 2, 2), dtype=np.int32)
                    p = _run_dir / f"r_{counter['n']}.npy"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    np.save(p, arr)
                    out_tasks.append(
                        {
                            "task_id": t["task_id"],
                            "prompt_token_ids": pids,
                            "candidates": [
                                {
                                    "candidate_id": f"{t['task_id']}-c0",
                                    "token_ids": toks,
                                    "old_logprobs": [-0.15] * len(toks),
                                    "raw_text": '<tool_call>{"name": "bash", "arguments": {}}</tool_call>',
                                    "finish_reason": "stop",
                                    "truncated": False,
                                    "routed_experts_path": str(p),
                                    "routed_experts_shape": list(arr.shape),
                                }
                            ],
                        }
                    )
                return {
                    "status": "ok",
                    "elapsed_seconds": 0.01,
                    "total_output_tokens": 6 * len(out_tasks),
                    "total_completion_tokens": 6 * len(out_tasks),
                    "throughput_tok_per_s": 600.0,
                    "tasks": out_tasks,
                }

            prompt_list = [
                {
                    "id": "t0",
                    "prompt_text": "solve",
                    "vllm_prompt": "<user>solve</user>\n<assistant>",
                    "prompt_ids": [1, 2, 3],
                    "prefilled_open": False,
                    "prefilled_text": False,
                    "image_path": None,
                    "image_paths": [],
                }
            ]
            if is_node:

                class _NodeClient:
                    def generate_batch(
                        self, tasks: list[dict[str, Any]], **_kwargs: Any
                    ) -> dict[str, Any]:
                        return _gen_fn({"tasks": tasks})

                resp = fsdp_grpo.run_node_multiturn_rollout_step(
                    vllm_client=_NodeClient(),
                    tool_executor=_SyncToolExecutor(),
                    tokenize_fn=_tokenize,
                    step_prompts=prompt_list,
                    adapter_name=None,
                    group_size=1,
                    policy_version=0,
                    global_step=1,
                    max_tokens=32,
                    max_length=max_length_val,
                    temperature=1.0,
                    top_p=1.0,
                    top_k=-1,
                    reasoning_effort="low",
                    stop_token_ids=None,
                    return_routed_experts=True,
                    step_ipc_dir=run_dir,
                    max_concurrency=1,
                    seed=5,
                    max_turns=4,
                    family="qwen4_moe",
                    load_routed_fn=np.load,
                    save_routed_fn=lambda p, a: np.save(p, a),
                )
            else:
                resp = vllm_train.run_multiturn_rollout_step(
                    generate_fn=_gen_fn,
                    tool_executor=_SyncToolExecutor(),
                    tokenize_fn=_tokenize,
                    global_step=1,
                    policy_version=0,
                    active_vllm_dir=None,
                    step_prompts=prompt_list,
                    reasoning_effort="low",
                    group_size=1,
                    seed=5,
                    r3_mode="replay",
                    step_ipc_dir=run_dir,
                    temperature=1.0,
                    top_p=1.0,
                    top_k=-1,
                    max_tokens=32,
                    max_length=max_length_val,
                    max_turns=4,
                    family="qwen4_moe",
                    load_routed_fn=np.load,
                    save_routed_fn=lambda p, a: np.save(p, a),
                )
            task_out = resp["tasks"][0]
            cand = task_out["candidates"][0]
            assert cand["truncated"] is True
            assert len(cand["turns"]) == expected_turns
            assert cand["turns"][-1]["tool_response"] is not None
            assert (
                len(cand["token_ids"]) == len(cand["assistant_mask"]) == len(cand["old_logprobs"])
            )
            arr_out = np.load(cand["routed_experts_path"])
            assert (
                arr_out.shape[0] == len(task_out["prompt_token_ids"]) + len(cand["token_ids"]) - 1
            )


def test_resample_rounds_isolate_step_ipc_dirs_and_preserve_routed_experts(
    tmp_path: Path,
) -> None:
    import ast
    import shutil

    tok = _DummyTokenizer()
    ipc_root = tmp_path / "ipc"
    root0, round0 = vllm_train.resolve_step_ipc_dir(ipc_root, 1, round_idx=0)
    root1, round1 = vllm_train.resolve_step_ipc_dir(ipc_root, 1, round_idx=1)
    assert root0 == root1 == ipc_root / "step_000001"
    assert round0 == ipc_root / "step_000001" / "round_00"
    assert round1 == ipc_root / "step_000001" / "round_01"
    with pytest.raises(ValueError, match="round_idx"):
        vllm_train.resolve_step_ipc_dir(ipc_root, 1, round_idx=-1)

    class _MixedReward:
        def score_batch(self, candidates, **_kwargs):
            return RewardBatchResult(
                request_id="req-resamp-ipc",
                request_sha256="sha-resamp-ipc",
                results=[
                    RewardCandidateResult(
                        candidate_id=c.candidate_id,
                        reward=1.0 if c.candidate_id.endswith("-c0") else 0.0,
                        passed=c.candidate_id.endswith("-c0"),
                        status="ok",
                    )
                    for c in candidates
                ],
                evaluator_identity="b" * 64,
                controls_passed=True,
                provenance={"env": "stub"},
            )

    class _SimpleToolExecutor:
        def execute_tool(self, **_kwargs: Any) -> dict[str, Any]:
            return {"ok": True, "output": "res", "done": False}

    def _run_round(round_idx: int) -> dict[str, Any]:
        _step_root, round_ipc = vllm_train.resolve_step_ipc_dir(ipc_root, 1, round_idx=round_idx)
        # Round 0 produces length-5 turns (A), Round 1 produces length-9 turns (B != A)
        gen_len = 5 if round_idx == 0 else 9
        call_cnt = {"n": 0}

        def _rollout_turn(
            req_payload: dict[str, Any], _ep_idx: int, _ep_url: str
        ) -> dict[str, Any]:
            entry = req_payload["tasks"][0]
            tid = entry["task_id"]
            pids = list(entry.get("expected_prompt_token_ids") or [1, 2, 3])
            toks = [40 + i for i in range(gen_len)]
            is_cont = "::s0t0" not in tid
            raw = "done" if is_cont else '<tool_call>{"name": "bash", "arguments": {}}</tool_call>'
            call_cnt["n"] += 1
            seq_len = len(pids) + len(toks) - 1
            arr = np.full((seq_len, 2, 2), fill_value=round_idx + 1, dtype=np.int32)
            # Same per-round IPC directory pattern that used to collide across rounds
            p = round_ipc / f"turn_seg_{call_cnt['n']}.npy"
            p.parent.mkdir(parents=True, exist_ok=True)
            np.save(p, arr)
            return {
                "prompt_token_ids": pids,
                "candidate": {
                    "candidate_id": f"{tid}-c0",
                    "token_ids": toks,
                    "old_logprobs": [-0.1] * len(toks),
                    "raw_text": raw,
                    "finish_reason": "stop",
                    "truncated": False,
                    "routed_experts_path": str(p),
                    "routed_experts_shape": list(arr.shape),
                },
                "elapsed_seconds": 0.005,
                "output_tokens": len(toks),
            }

        step_prompts = [
            {
                "id": "same_task_id",
                "prompt_text": "solve",
                "vllm_prompt": "<user>solve</user>\n<assistant>",
                "prompt_ids": [1, 2, 3],
                "prefilled_open": False,
                "prefilled_text": False,
                "image_path": None,
                "image_paths": [],
            }
        ]
        resp = vllm_train.run_async_per_rollout_step(
            rollout_turn_fn=_rollout_turn,
            tool_executor=_SimpleToolExecutor(),
            tokenize_fn=lambda s: tok(s)["input_ids"],
            global_step=1,
            policy_version=0,
            active_vllm_dir=None,
            step_prompts=step_prompts,
            reasoning_effort="low",
            group_size=2,
            seed=7 + round_idx,
            r3_mode="replay",
            step_ipc_dir=round_ipc,
            temperature=1.0,
            top_p=1.0,
            top_k=-1,
            max_tokens=32,
            max_length=256,
            max_turns=3,
            rollout_concurrency=2,
            family="qwen4_moe",
            processor=tok,
        )
        return vllm_train.score_and_group_vllm_rollouts(
            step_prompts=step_prompts,
            vllm_tasks=resp["tasks"],
            reward_backend=_MixedReward(),
            global_step=1,
            policy_version=0,
            advantage_norm="dr_grpo",
            on_control_fault="abort",
            max_consecutive_control_faults=3,
            identity_box={"evaluator_identity": None},
            consecutive_control_faults=0,
            family="qwen4_moe",
            enable_thinking=None,
            loss_mode="cispo",
        )

    pack0 = _run_round(0)
    merged_pack, rounds_used = vllm_train.accumulate_cispo_resample_step(
        pack0,
        loss_mode="cispo",
        min_mixed_groups=2,
        max_resample_rounds=1,
        stop_requested=False,
        resample_once_fn=_run_round,
    )
    assert rounds_used == 1
    assert merged_pack["nonzero_var_groups"] == 2
    assert len(merged_pack["valid_items"]) == 4

    # First 2 items came from round_00 (length A), last 2 from round_01 (length B != A).
    # Verify both rounds kept disjoint paths on disk and exact matching lengths.
    round0_items = merged_pack["valid_items"][:2]
    round1_items = merged_pack["valid_items"][2:]
    paths_r0 = {vc["routed_experts_path"] for _, vc, _ in round0_items}
    paths_r1 = {vc["routed_experts_path"] for _, vc, _ in round1_items}
    assert paths_r0.isdisjoint(paths_r1)
    len_r0 = {np.load(vc["routed_experts_path"]).shape[0] for _, vc, _ in round0_items}
    len_r1 = {np.load(vc["routed_experts_path"]).shape[0] for _, vc, _ in round1_items}
    assert len(len_r0) == 1 and len(len_r1) == 1 and len_r0 != len_r1
    for _p, vc, _adv in merged_pack["valid_items"]:
        arr = np.load(vc["routed_experts_path"])
        assert arr.shape[0] == len(vc["prompt_ids"]) + len(vc["token_ids"]) - 1

    # Removing step_root_ipc_dir removes all round_XX subdirectories cleanly
    assert round0.is_dir() and round1.is_dir()
    shutil.rmtree(root0, ignore_errors=True)
    assert not root0.exists()

    # AST check: both vllm_train and fsdp_grpo wire round_idx into _run_rollout_for_step & _resample_once*
    for mod_path, resamp_name in (
        (Path(vllm_train.__file__), "_resample_once"),
        (Path(fsdp_grpo.__file__), "_resample_once_r0"),
    ):
        tree = ast.parse(mod_path.read_text(encoding="utf-8"))
        funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        run_fn = funcs["_run_rollout_for_step"]
        assert "round_idx" in [a.arg for a in run_fn.args.kwonlyargs]
        assert "resolve_step_ipc_dir" in ast.unparse(run_fn)
        resamp_fn = funcs[resamp_name]
        assert "round_idx=round_idx" in ast.unparse(resamp_fn)


def test_eff_max_response_tokens_and_binary_pass_variance_signal_gating() -> None:
    import types

    # Single-turn uses max_tokens
    args_st = types.SimpleNamespace(
        max_turns=1,
        max_segments=1,
        max_tokens=4096,
        max_length=32768,
        compaction_window_tokens=16384,
    )
    assert vllm_train.resolve_eff_max_response_tokens(args_st) == 4096

    # Multi-turn (max_turns > 1, max_segments == 1) MUST use max_length, NEVER per-turn max_tokens
    args_mt = types.SimpleNamespace(
        max_turns=12,
        max_segments=1,
        max_tokens=4096,
        max_length=32768,
        compaction_window_tokens=16384,
    )
    assert vllm_train.resolve_eff_max_response_tokens(args_mt) == 32768

    # Compacting multi-segment uses min(max_length, compaction_window_tokens)
    args_seg = types.SimpleNamespace(
        max_turns=12,
        max_segments=3,
        max_tokens=4096,
        max_length=32768,
        compaction_window_tokens=16384,
    )
    assert vllm_train.resolve_eff_max_response_tokens(args_seg) == 16384

    # 8/8 all-pass and 0/8 all-fail NEVER produce fake nonzero_var_groups in score_and_group_vllm_rollouts
    class _UniformReward:
        def __init__(self, all_pass: bool) -> None:
            self._all_pass = all_pass

        def score_batch(self, candidates, **_kwargs):
            return RewardBatchResult(
                request_id="req-unif",
                request_sha256="sha-unif",
                results=[
                    RewardCandidateResult(
                        candidate_id=c.candidate_id,
                        reward=1.0 if self._all_pass else 0.0,
                        passed=self._all_pass,
                        status="ok" if self._all_pass else "wrong",
                    )
                    for c in candidates
                ],
                evaluator_identity="d" * 64,
                controls_passed=True,
                provenance={"env": "stub"},
            )

    prompts = [{"id": "t0", "prompt_text": "p", "prompt_ids": [1, 2], "metadata": None}]
    cands = [
        {
            "candidate_id": f"t0-{i}",
            "truncated": (i % 2 == 1) and False,
            "token_ids": [10] * (5 if i < 4 else 29000),
            "token_count": 4000 + i * 3500,
            "old_logprobs": [-0.1] * (5 if i < 4 else 29000),
            "assistant_mask": [1] * (5 if i < 4 else 29000),
        }
        for i in range(8)
    ]
    for all_pass in (True, False):
        if not all_pass:
            cands_cur = [{**c, "truncated": (i % 2 == 1)} for i, c in enumerate(cands)]
        else:
            cands_cur = cands
        packed = vllm_train.score_and_group_vllm_rollouts(
            step_prompts=prompts,
            vllm_tasks=[{"task_id": "t0", "candidates": cands_cur}],
            reward_backend=_UniformReward(all_pass),
            global_step=1,
            policy_version=0,
            advantage_norm="dr_grpo",
            on_control_fault="abort",
            max_consecutive_control_faults=2,
            identity_box={"evaluator_identity": "d" * 64},
            consecutive_control_faults=0,
            loss_mode="cispo",
            penalize_truncated_failures=True,
            overlong_penalty_coef=0.5,
            overlong_buffer_tokens=4096,
            max_response_tokens=32768,
        )
        assert packed["nonzero_var_groups"] == 0
        assert packed["dropped_zero_var_groups"] == 1
        assert packed["valid_items"] == []


def test_async_rollout_logs_pool_wall_clock_and_enqueues_prefetch_after_resample(
    tmp_path: Path,
) -> None:
    import ast

    tok = _DummyTokenizer()

    def _rollout_turn_fn(req_payload: dict[str, Any], _ep_idx: int, _ep_url: str) -> dict[str, Any]:
        entry = req_payload["tasks"][0]
        # Each task sleeps 0.05s wall clock, while returning a misleading per-turn elapsed_seconds
        time.sleep(0.05)
        toks = [11, 12, 13, 14]
        return {
            "prompt_token_ids": [1, 2, 3],
            "candidate": {
                "candidate_id": f"{entry['task_id']}-c0",
                "token_ids": toks,
                "old_logprobs": [-0.1] * len(toks),
                "raw_text": "done",
                "finish_reason": "stop",
                "truncated": False,
            },
            "elapsed_seconds": 9.99,
            "output_tokens": len(toks),
        }

    step_prompts = [
        {
            "id": f"t{i}",
            "prompt_text": f"task {i}",
            "vllm_prompt": f"<user>task {i}</user>\n<assistant>",
            "prompt_ids": [1, 2, 3],
            "prefilled_open": False,
            "prefilled_text": False,
            "image_path": None,
            "image_paths": [],
        }
        for i in range(4)
    ]
    t0 = time.monotonic()
    resp = vllm_train.run_async_per_rollout_step(
        rollout_turn_fn=_rollout_turn_fn,
        tool_executor=None,
        tokenize_fn=lambda s: tok(s)["input_ids"],
        global_step=1,
        policy_version=0,
        active_vllm_dir=None,
        step_prompts=step_prompts,
        reasoning_effort="low",
        group_size=1,
        seed=1,
        r3_mode="off",
        step_ipc_dir=tmp_path / "unused-wallclock",
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        max_tokens=16,
        max_length=128,
        max_turns=1,
        rollout_concurrency=2,
        family="qwen4_moe",
        processor=tok,
    )
    true_elapsed = time.monotonic() - t0
    # 4 tasks @ 0.05s across concurrency=2 -> ~0.10s wall clock (NOT 9.99s mock per-task value!)
    assert 0.08 <= resp["elapsed_seconds"] <= max(true_elapsed + 0.05, 0.5)
    assert resp["elapsed_seconds"] < 1.0
    assert resp["throughput_tok_per_s"] == pytest.approx(
        resp["total_output_tokens"] / max(resp["elapsed_seconds"], 1e-6),
        rel=0.05,
    )

    # Verify both vllm_train.py and fsdp_grpo.py enqueue step+1 BEFORE accumulate_cispo_resample_step
    # (for A3 overlap) and guard post-resample cursor commit/enqueue with `not prefetcher.has_inflight`.
    for mod_path, helper_name in (
        (Path(vllm_train.__file__), "experiment"),
        (Path(fsdp_grpo.__file__), "_run_rank0_rollout_score_and_prefetch_step"),
    ):
        src = mod_path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        exp_fn = funcs["experiment"]
        step_fn = funcs[helper_name]
        exp_enq_lines = [
            node.lineno
            for node in ast.walk(exp_fn)
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "prefetcher.enqueue"
        ]
        assert len(exp_enq_lines) >= 1
        acc_lines = []
        step_enq_lines = []
        for node in ast.walk(step_fn):
            if isinstance(node, ast.Call):
                call_src = ast.unparse(node.func)
                if call_src == "accumulate_cispo_resample_step":
                    acc_lines.append(node.lineno)
                elif call_src == "prefetcher.enqueue":
                    step_enq_lines.append(node.lineno)
        assert len(acc_lines) == 1
        # Expect early pre-scoring enqueue (before resample) and guarded fallback enqueue (after resample)
        assert min(step_enq_lines) < acc_lines[0] < max(step_enq_lines)
        assert "not prefetcher.has_inflight" in ast.unparse(step_fn)


def test_p0_2_sign_preservation_theorem_exhaustive_g8() -> None:
    # Exhaustive check across ALL G=8 compositions (1..7 ok, arbitrary bf/trunc failures,
    # lengths in [1k..32k]) under:
    #   --penalize-truncated-failures --overlong-penalty-coef 0.10 --overlong-buffer-tokens 8192
    # Guarantee:
    #   min(A_ok) >= +0.0375 > 0, max(A_fail) <= -0.0375 < 0, A_trunc < A_short_bf, Z_+ > 0 and Z_- > 0
    # plus 0/8 and 8/8 dropped cleanly (has_signal=False).
    max_resp = 32768
    lam = 0.10
    buf = 8192

    # 0/8 all-fail and 8/8 all-pass must yield has_signal=False across extreme lengths
    for k_ok in (0, 8):
        raw = [1.0 if k_ok == 8 else 0.0] * 8
        trunc = [False if (k_ok == 8 or i < 4) else True for i in range(8)]
        lens = [1000, 12000, 24576, 26000, 28672, 30720, 32768, 32768]
        advs, _mu, _eff, sig, _std = loss_mod.compute_dapo_group_advantages(
            raw,
            trunc,
            advantage_norm="dr_grpo",
            penalize_truncated_failures=True,
            overlong_penalty_coef=lam,
            overlong_buffer_tokens=buf,
            response_lengths=lens,
            max_response_tokens=max_resp,
            passed_flags=[k_ok == 8] * 8,
        )
        assert sig is False
        assert advs == [0.0] * 8

    checked_cases = 0
    for k_ok in range(1, 8):
        n_fail = 8 - k_ok
        for n_trunc in range(n_fail + 1):
            n_bf = n_fail - n_trunc
            for ok_len_mode in ("short", "long_worst", "mixed"):
                for bf_len_mode in ("short", "buffer_worst"):
                    raw = [1.0] * k_ok + [0.0] * n_fail
                    passed = [True] * k_ok + [False] * n_fail
                    trunc = [False] * k_ok + [False] * n_bf + [True] * n_trunc
                    if ok_len_mode == "short":
                        ok_lens = [1000] * k_ok
                    elif ok_len_mode == "long_worst":
                        # 6 short + 1 max-buffer (1 - lam) worst case for min(A_ok)
                        ok_lens = [1000] * (k_ok - 1) + [max_resp]
                    else:
                        ok_lens = [1000 + (i * 5000) % 31768 for i in range(k_ok)]
                    if bf_len_mode == "short":
                        bf_lens = [1500] * n_bf
                    else:
                        bf_lens = [32768 if i == 0 else 1500 for i in range(n_bf)]
                    trunc_lens = [max_resp] * n_trunc
                    lens = ok_lens + bf_lens + trunc_lens

                    advs, mus, _eff, sig, _std = loss_mod.compute_dapo_group_advantages(
                        raw,
                        trunc,
                        advantage_norm="dr_grpo",
                        penalize_truncated_failures=True,
                        overlong_penalty_coef=lam,
                        overlong_buffer_tokens=buf,
                        response_lengths=lens,
                        max_response_tokens=max_resp,
                        passed_flags=passed,
                    )
                    assert sig is True
                    assert mus == [1.0] * 8
                    a_ok = advs[:k_ok]
                    a_fail = advs[k_ok:]
                    a_bf = advs[k_ok : k_ok + n_bf]
                    a_tr = advs[k_ok + n_bf :]

                    assert min(a_ok) >= 0.0375 - 1e-12
                    assert max(a_fail) <= -0.0375 + 1e-12
                    if a_bf and a_tr and bf_len_mode == "short":
                        assert max(a_tr) < min(a_bf)

                    asst_masks = [[1] * 10 for _ in range(8)]
                    z_pos, z_neg, active_tok = loss_mod.compute_sign_balanced_denominators(
                        advs, mus, asst_masks
                    )
                    assert z_pos > 0.0
                    assert z_neg > 0.0
                    assert active_tok == 80.0
                    checked_cases += 1
    assert checked_cases > 100


def test_p0_4_open_session_close_session_final_source_and_score_contract(
    tmp_path: Path,
) -> None:
    from nlop.rewards.server import RewardServer

    tok = _DummyTokenizer()
    staged_sessions: list[dict[str, Any]] = []
    closed_sessions: list[str] = []

    def _open_hook(
        session_id: str, task_id: str, metadata: dict[str, Any] | None
    ) -> dict[str, Any]:
        staged_sessions.append(
            {"session_id": session_id, "task_id": task_id, "metadata": dict(metadata or {})}
        )
        return {"main_lean": str((metadata or {}).get("main_lean") or "")}

    def _close_hook(session_id: str, state: Any) -> dict[str, Any]:
        del state
        closed_sessions.append(session_id)
        return {
            "closed": True,
            "final_source": "import Mathlib\ntheorem target : 1 = 1 := rfl\n",
        }

    def _exec_tool(tool_name: str, args: dict[str, Any], **_kwargs: Any) -> dict[str, Any]:
        del tool_name, args
        return {"ok": True, "output": "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT", "done": True}

    def _score_cand(cand: RewardCandidate, **_kwargs: Any) -> RewardCandidateResult:
        # Must receive final_source in metadata even when candidate completion is empty or prose-only
        return RewardCandidateResult(
            candidate_id=cand.candidate_id,
            reward=1.0,
            passed=True,
            status="ok",
        )

    with RewardServer(
        _score_cand,
        tool_executor=_exec_tool,
        open_session_fn=_open_hook,
        close_session_fn=_close_hook,
        verify_controls_on_start=False,
    ) as srv:
        srv.start()
        client = vllm_train.ToolHTTPClient(srv.url)
        prompt_info = {
            "id": "lean_t0",
            "prompt_text": "Prove target.",
            "vllm_prompt": "<|im_start|>user\nProve target.<|im_end|>\n<|im_start|>assistant\n<think>\n",
            "prompt_ids": [1, 2, 3],
            "prefilled_open": True,
            "challenge_source": "import Mathlib\ntheorem target : 1 = 1 := by sorry\n",
            "declaration": "target",
        }

        def _rollout_turn_fn(
            req_payload: dict[str, Any], _ep_idx: int, _ep_url: str
        ) -> dict[str, Any]:
            entry = req_payload["tasks"][0]
            pids = list(entry.get("expected_prompt_token_ids") or [1, 2, 3])
            # Assistant triggers tool_done while producing NO inline Lean markdown fences
            return {
                "prompt_token_ids": pids,
                "candidate": {
                    "candidate_id": f"{entry['task_id']}-c0",
                    "token_ids": [10, 11, 12],
                    "old_logprobs": [-0.1, -0.1, -0.1],
                    "raw_text": (
                        "Thinking.\n</think>\n"
                        '<tool_call>{"name": "bash", "arguments": {"command": "echo ok"}}</tool_call>'
                    ),
                    "finish_reason": "stop",
                    "truncated": False,
                },
                "elapsed_seconds": 0.005,
                "output_tokens": 3,
            }

        resp = vllm_train.run_async_per_rollout_step(
            rollout_turn_fn=_rollout_turn_fn,
            tool_executor=client,
            tokenize_fn=lambda s: tok(s)["input_ids"],
            global_step=1,
            policy_version=0,
            active_vllm_dir=None,
            step_prompts=[prompt_info],
            reasoning_effort="low",
            group_size=1,
            seed=5,
            r3_mode="off",
            step_ipc_dir=tmp_path / "ipc_p04",
            temperature=1.0,
            top_p=1.0,
            top_k=-1,
            max_tokens=32,
            max_length=128,
            max_turns=3,
            rollout_concurrency=1,
            family="qwen3_5",
            processor=tok,
        )
        assert len(staged_sessions) == 1
        st_meta = staged_sessions[0]["metadata"]
        assert st_meta["main_lean"] == prompt_info["challenge_source"]
        assert st_meta["lean_toolchain"] == vllm_train.DEFAULT_SANDBOX_TOOLCHAIN
        assert st_meta["declaration"] == "target"
        assert len(closed_sessions) == 1

        cand_out = resp["tasks"][0]["candidates"][0]
        assert cand_out["final_source"] == "import Mathlib\ntheorem target : 1 = 1 := rfl\n"

        # Verify score_task_candidates forwards final_source into RewardCandidate.metadata AND completion
        seen_cands: list[RewardCandidate] = []

        class _CapturingReward:
            def score_batch(self, candidates, **_kwargs):
                seen_cands.extend(candidates)
                return RewardBatchResult(
                    request_id="req-p04",
                    request_sha256="sha-p04",
                    results=[
                        RewardCandidateResult(
                            candidate_id=c.candidate_id,
                            reward=1.0,
                            passed=True,
                            status="ok",
                        )
                        for c in candidates
                    ],
                    evaluator_identity="e" * 64,
                    controls_passed=True,
                    provenance={"env": "stub"},
                )

        # Case 1: markdown-less prose completion -> final_source passed in metadata
        cand_prose = {
            **cand_out,
            "final_text": "Verified on disk!",
            "completion": "Verified on disk!",
        }
        vllm_train.score_task_candidates(
            _CapturingReward(),
            task_id="lean_t0",
            step=1,
            policy_version=0,
            candidates=[cand_prose],
            identity_box={"evaluator_identity": "e" * 64},
            family="qwen3_5",
        )
        assert len(seen_cands) == 1
        assert seen_cands[0].metadata is not None
        assert (
            seen_cands[0].metadata["final_source"]
            == "import Mathlib\ntheorem target : 1 = 1 := rfl\n"
        )

        # Case 2: empty final_text (no raw_text re-parse overriding empty completion)
        cand_empty = {
            "candidate_id": "lean_t0-empty",
            "truncated": False,
            "finish_reason": "stop",
            "stop_reason": "tool_done",
            "final_text": "",
            "completion": "",
            "code": "",
            "final_source": "import Mathlib\ntheorem target : 1 = 1 := rfl\n",
        }
        vllm_train.score_task_candidates(
            _CapturingReward(),
            task_id="lean_t0",
            step=1,
            policy_version=0,
            candidates=[cand_empty],
            identity_box={"evaluator_identity": "e" * 64},
            family="qwen3_5",
        )
        assert len(seen_cands) == 2
        assert seen_cands[1].completion == "import Mathlib\ntheorem target : 1 = 1 := rfl\n"
        assert (
            seen_cands[1].metadata is not None
            and seen_cands[1].metadata["final_source"]
            == "import Mathlib\ntheorem target : 1 = 1 := rfl\n"
        )

        # Case 3: node non-async run_node_multiturn_rollout_step stages main_lean and forwards final_source
        staged_sessions.clear()
        closed_sessions.clear()

        class _NodeVLLMClient:
            def generate_batch(self, tasks: list[dict[str, Any]], **_kwargs: Any) -> dict[str, Any]:
                t = tasks[0]
                return {
                    "status": "ok",
                    "elapsed_seconds": 0.01,
                    "total_completion_tokens": 3,
                    "tasks": [
                        {
                            "task_id": t["task_id"],
                            "prompt_token_ids": list(
                                t.get("expected_prompt_token_ids") or [1, 2, 3]
                            ),
                            "candidates": [
                                {
                                    "candidate_id": f"{t['task_id']}-c0",
                                    "token_ids": [10, 11, 12],
                                    "old_logprobs": [-0.1, -0.1, -0.1],
                                    "raw_text": (
                                        "Thinking.\n</think>\n"
                                        '<tool_call>{"name": "bash", "arguments": {"command": "echo ok"}}</tool_call>'
                                    ),
                                    "finish_reason": "stop",
                                    "truncated": False,
                                }
                            ],
                        }
                    ],
                }

        node_resp = fsdp_grpo.run_node_multiturn_rollout_step(
            vllm_client=_NodeVLLMClient(),
            tool_executor=client,
            tokenize_fn=lambda s: tok(s)["input_ids"],
            step_prompts=[prompt_info],
            adapter_name=None,
            group_size=1,
            policy_version=0,
            global_step=1,
            max_tokens=32,
            max_length=128,
            temperature=1.0,
            top_p=1.0,
            top_k=-1,
            reasoning_effort="low",
            stop_token_ids=None,
            return_routed_experts=False,
            step_ipc_dir=tmp_path / "ipc_node_p04",
            max_concurrency=1,
            seed=5,
            max_turns=3,
            family="qwen3_5",
            processor=tok,
        )
        assert len(staged_sessions) == 1
        assert staged_sessions[0]["metadata"]["main_lean"] == prompt_info["challenge_source"]
        assert (
            staged_sessions[0]["metadata"]["lean_toolchain"] == vllm_train.DEFAULT_SANDBOX_TOOLCHAIN
        )
        assert len(closed_sessions) == 1
        assert (
            node_resp["tasks"][0]["candidates"][0]["final_source"]
            == "import Mathlib\ntheorem target : 1 = 1 := rfl\n"
        )


def test_p0_6_fast_routed_experts_npy_decode_under_15ms_and_per_turn_unlink(
    tmp_path: Path,
) -> None:
    import base64
    import io

    from nlop.model_families import QWEN4_MOE_ADAPTER
    from nlop.node_lora.vllm_rust_client import (
        VLLMRolloutError,
        VLLMRustClient,
        VLLMRustClientConfig,
        decode_and_validate_routed_experts_npy_bytes,
    )

    qwen4_layout = QWEN4_MOE_ADAPTER.default_moe_layout
    assert qwen4_layout is not None

    # Build a realistic [16384, 40, 8] uint16 .npy array and base64 payload
    seq_len = 16384
    arr_big = np.full((seq_len, 40, 8), fill_value=123, dtype=np.uint16)
    buf = io.BytesIO()
    np.save(buf, arr_big, allow_pickle=False)
    npy_raw = buf.getvalue()
    b64_big = base64.b64encode(npy_raw).decode("ascii")

    # Warm up numpy import cleanly before timing pure C decode + validation
    decode_and_validate_routed_experts_npy_bytes(
        b64_big,
        prompt_tokens=16380,
        completion_tokens=5,
        layout=qwen4_layout,
    )

    # Measure steady-state C decode time (best of 3 runs to avoid OS page-fault / GC jitter)
    timings_ms: list[float] = []
    shape: tuple[int, int, int] = (0, 0, 0)
    descr = ""
    decoded_bytes = b""
    for _ in range(3):
        t0 = time.perf_counter()
        shape, descr, decoded_bytes = decode_and_validate_routed_experts_npy_bytes(
            b64_big,
            prompt_tokens=16380,
            completion_tokens=5,
            layout=qwen4_layout,
        )
        timings_ms.append((time.perf_counter() - t0) * 1000.0)
    elapsed_ms = min(timings_ms)
    assert shape == (seq_len, 40, 8)
    assert descr == "<u2"
    assert decoded_bytes == npy_raw
    # Local target is < 15ms; allow 50ms headroom for shared container/cluster CPU nodes
    assert elapsed_ms < 50.0, (
        f"Expected < 50ms C decode (<15ms local target), got {elapsed_ms:.2f}ms ({timings_ms})"
    )

    # Negative validation: out-of-range expert ID, uint8 dtype when >256 experts, bad shape
    bad_id_arr = np.zeros((16, 40, 8), dtype=np.uint16)
    bad_id_arr[0, 0, 0] = 999
    bad_id_buf = io.BytesIO()
    np.save(bad_id_buf, bad_id_arr, allow_pickle=False)
    with pytest.raises(VLLMRolloutError, match="out of range"):
        decode_and_validate_routed_experts_npy_bytes(
            base64.b64encode(bad_id_buf.getvalue()).decode("ascii"),
            prompt_tokens=10,
            completion_tokens=7,
            layout=qwen4_layout,
        )

    import dataclasses

    over256_layout = dataclasses.replace(qwen4_layout, num_experts=512)
    u8_arr = np.zeros((16, 40, 8), dtype=np.uint8)
    u8_buf = io.BytesIO()
    np.save(u8_buf, u8_arr, allow_pickle=False)
    with pytest.raises(VLLMRolloutError, match="uint8"):
        decode_and_validate_routed_experts_npy_bytes(
            base64.b64encode(u8_buf.getvalue()).decode("ascii"),
            prompt_tokens=10,
            completion_tokens=7,
            layout=over256_layout,
        )

    with pytest.raises(VLLMRolloutError, match="length|shape"):
        decode_and_validate_routed_experts_npy_bytes(
            b64_big,
            prompt_tokens=100,
            completion_tokens=5,
            layout=qwen4_layout,
        )

    # VLLMRustClient.generate_task with ipc_root writes .npy directly and keeps routed_experts_b64=None
    small_arr = np.full((11, 40, 8), fill_value=7, dtype=np.uint16)
    small_buf = io.BytesIO()
    np.save(small_buf, small_arr, allow_pickle=False)
    small_b64 = base64.b64encode(small_buf.getvalue()).decode("ascii")

    def _fake_transport(
        _method: str, _url: str, _headers: dict[str, str], _body: bytes | None, _timeout: float
    ) -> tuple[int, bytes]:
        import json

        resp = {
            "id": "cmpl-1",
            "prompt_token_ids": [1, 2, 3, 4, 5, 6, 7, 8],
            "choices": [
                {
                    "text": "done",
                    "token_ids": [20, 21, 22, 23],
                    "finish_reason": "stop",
                    "logprobs": {"content": [{"logprob": -0.1}] * 4},
                    "routed_experts": small_b64,
                }
            ],
            "usage": {"completion_tokens": 4},
        }
        return 200, json.dumps(resp).encode("utf-8")

    ipc_dir = tmp_path / "rust_ipc"
    ipc_dir.mkdir(parents=True, exist_ok=True)
    client = VLLMRustClient(
        VLLMRustClientConfig(
            base_url="http://127.0.0.1:8000",
            base_model="dummy-qwen4",
            model_family="qwen4_moe",
            layout=qwen4_layout,
        ),
        transport=_fake_transport,
    )
    gen_res = client.generate_task(
        {"task_id": "t0", "prompt_token_ids": [1, 2, 3, 4, 5, 6, 7, 8]},
        adapter_name=None,
        group_size=1,
        policy_version=0,
        step=1,
        max_tokens=16,
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        reasoning_effort="high",
        clear_thinking=True,
        stop_token_ids=[248046],
        return_routed_experts=True,
        routed_ipc_dir=ipc_dir,
    )
    cand = gen_res["candidates"][0]
    assert cand["routed_experts_b64"] is None
    assert cand["routed_experts_path"] is not None
    assert np.array_equal(np.load(cand["routed_experts_path"]), small_arr)

    # Multi-turn merge_multiturn_routed_experts unlinks intermediate per-turn .npy files while
    # preserving single-turn .npy files and the merged .npy output
    tok = _DummyTokenizer()
    per_turn_paths: list[Path] = []

    class _ToolExec:
        def execute_tool(self, **_kwargs: Any) -> dict[str, Any]:
            return {"ok": True, "output": "ok", "done": False}

    def _rollout_turn_2t(req_payload: dict[str, Any], _ep_idx: int, _ep_url: str) -> dict[str, Any]:
        entry = req_payload["tasks"][0]
        pids = list(entry.get("expected_prompt_token_ids") or [1, 2, 3])
        toks = [30, 31, 32, 33]
        is_cont = "::s0t0" not in entry["task_id"]
        raw = "done" if is_cont else '<tool_call>{"name": "bash", "arguments": {}}</tool_call>'
        arr = np.full((len(pids) + len(toks) - 1, 2, 2), fill_value=3, dtype=np.uint16)
        p = tmp_path / "mt_unlink" / f"turn_{len(per_turn_paths)}.npy"
        p.parent.mkdir(parents=True, exist_ok=True)
        np.save(p, arr)
        per_turn_paths.append(p)
        return {
            "prompt_token_ids": pids,
            "candidate": {
                "candidate_id": f"{entry['task_id']}-c0",
                "token_ids": toks,
                "old_logprobs": [-0.1] * len(toks),
                "raw_text": raw,
                "finish_reason": "stop",
                "truncated": False,
                "routed_experts_path": str(p),
                "routed_experts_shape": list(arr.shape),
            },
            "elapsed_seconds": 0.005,
            "output_tokens": len(toks),
        }

    mt_resp = vllm_train.run_async_per_rollout_step(
        rollout_turn_fn=_rollout_turn_2t,
        tool_executor=_ToolExec(),
        tokenize_fn=lambda s: tok(s)["input_ids"],
        global_step=1,
        policy_version=0,
        active_vllm_dir=None,
        step_prompts=[
            {
                "id": "t_unlink",
                "prompt_text": "solve",
                "vllm_prompt": "<user>solve</user>\n<assistant>",
                "prompt_ids": [1, 2, 3],
                "prefilled_open": False,
                "prefilled_text": False,
                "image_path": None,
                "image_paths": [],
            }
        ],
        reasoning_effort="high",
        group_size=1,
        seed=5,
        r3_mode="replay",
        step_ipc_dir=tmp_path / "mt_unlink",
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        max_tokens=32,
        max_length=256,
        max_turns=3,
        rollout_concurrency=1,
        family="qwen4_moe",
        processor=tok,
    )
    assert len(per_turn_paths) == 2
    assert all(not p.exists() for p in per_turn_paths)
    merged_out = Path(mt_resp["tasks"][0]["candidates"][0]["routed_experts_path"])
    assert merged_out.is_file()


def test_a1_tool_http_client_close_session_timeout_and_concurrent_straggler_close(
    tmp_path: Path,
):
    import json

    recorded_timeouts: list[tuple[str, float]] = []

    def _mock_transport(
        _method: str, url: str, _headers: dict[str, str], _body: bytes | None, timeout: float
    ) -> tuple[int, bytes]:
        recorded_timeouts.append((url.rsplit("/", 1)[-1], timeout))
        if url.endswith("/close_session"):
            return 200, json.dumps({"ok": True, "closed": True}).encode("utf-8")
        return 200, json.dumps({"ok": True, "output": "ok", "done": False}).encode("utf-8")

    cli_long = vllm_train.ToolHTTPClient(
        "http://127.0.0.1:8765", timeout=120.0, transport=_mock_transport
    )
    cli_long.execute_tool(tool_name="echo", args={}, task_id="t0", turn=0, session_id="s1")
    assert cli_long.close_session("s1") == {"ok": True, "closed": True}

    cli_short = vllm_train.ToolHTTPClient(
        "http://127.0.0.1:8765", timeout=2.5, transport=_mock_transport
    )
    assert cli_short.close_session("s2") == {"ok": True, "closed": True}
    assert recorded_timeouts == [
        ("execute_tool", 120.0),
        ("close_session", 5.0),
        ("close_session", 2.5),
    ]

    # Straggler cutoff closes lingering active sessions concurrently in daemon threads
    open_calls = 0
    close_started = threading.Event()
    close_threads_finished: list[float] = []
    close_lock = threading.Lock()
    slow_entered = 0
    slow_started = threading.Event()
    slow_release = threading.Event()

    class _SlowCloseTool:
        def open_session(
            self, *, task_id: str, session_id: str | None = None, metadata: Any = None
        ):
            del metadata
            nonlocal open_calls
            with close_lock:
                open_calls += 1
            return session_id or f"{task_id}-sid-{open_calls}"

        def execute_tool(self, **_kwargs: Any) -> dict[str, Any]:
            return {"ok": True, "output": "ok", "done": False}

        def close_session(self, session_id: str) -> dict[str, Any]:
            if session_id.startswith("t1"):
                close_started.set()
                time.sleep(0.25)
                with close_lock:
                    close_threads_finished.append(time.monotonic())
            return {"ok": True, "closed": True}

    tok = _DummyTokenizer()

    def _rollout_turn(req_payload: dict[str, Any], _ep_idx: int, _ep_url: str) -> dict[str, Any]:
        nonlocal slow_entered
        entry = req_payload["tasks"][0]
        tid = entry["task_id"]
        if "slow" in str(entry.get("prompt_text", "")) or "t1" in tid:
            with close_lock:
                slow_entered += 1
                if slow_entered >= 2:
                    slow_started.set()
            slow_release.wait(timeout=2.0)
        else:
            slow_started.wait(timeout=1.0)
        return {
            "prompt_token_ids": list(entry.get("expected_prompt_token_ids") or [1, 2, 3]),
            "candidate": {
                "candidate_id": f"{tid}-c0",
                "token_ids": [20, 21, 22],
                "old_logprobs": [-0.1, -0.1, -0.1],
                "raw_text": "done",
                "finish_reason": "stop",
                "truncated": False,
            },
            "elapsed_seconds": 0.005,
            "output_tokens": 3,
        }

    t0 = time.monotonic()
    try:
        out = vllm_train.run_async_per_rollout_step(
            rollout_turn_fn=_rollout_turn,
            tool_executor=_SlowCloseTool(),
            tokenize_fn=lambda s: tok(s)["input_ids"],
            global_step=1,
            policy_version=0,
            active_vllm_dir=None,
            step_prompts=[
                {
                    "id": "t0",
                    "prompt_text": "fast",
                    "vllm_prompt": "<user>fast</user>\n<assistant>",
                    "prompt_ids": [1, 2, 3],
                    "prefilled_open": False,
                    "prefilled_text": False,
                },
                {
                    "id": "t1",
                    "prompt_text": "slow",
                    "vllm_prompt": "<user>slow</user>\n<assistant>",
                    "prompt_ids": [1, 2, 3],
                    "prefilled_open": False,
                    "prefilled_text": False,
                },
            ],
            reasoning_effort="low",
            group_size=2,
            seed=11,
            r3_mode="off",
            step_ipc_dir=tmp_path / "straggler_ipc",
            temperature=1.0,
            top_p=1.0,
            top_k=-1,
            max_tokens=16,
            max_length=128,
            max_turns=2,
            rollout_concurrency=4,
            straggler_cutoff=0.5,
            straggler_grace_seconds=0.05,
        )
        wall = time.monotonic() - t0
    finally:
        slow_release.set()

    # Wait briefly for slow daemon close threads to prove concurrent execution (<0.50s sequential)
    deadline = time.monotonic() + 2.0
    while len(close_threads_finished) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)

    assert slow_started.is_set()
    assert close_started.is_set()
    # Both straggler closes blocked 0.25s each; non-blocking daemon dispatch returns fast
    assert wall < 0.25, f"Straggler close blocked caller thread: {wall:.3f}s"
    assert len(out["tasks"]) == 2


def test_a2_parallel_score_task_candidates_preserves_order_and_fault_semantics():
    import nlop.rewards.protocol as reward_proto

    step_prompts = [
        {"id": f"t{i}", "prompt_text": f"p{i}", "prompt_ids": [1, 2], "level": i} for i in range(4)
    ]
    vllm_tasks = [
        {
            "task_id": f"t{i}",
            "prompt_token_ids": [1, 2],
            "candidates": [
                {
                    "candidate_id": f"t{i}-c0",
                    "token_ids": [10, 11],
                    "assistant_mask": [1, 1],
                    "old_logprobs": [-0.2, -0.3],
                    "final_text": "ok",
                    "truncated": False,
                    "stop_reason": "stop",
                },
                {
                    "candidate_id": f"t{i}-c1",
                    "token_ids": [12, 13],
                    "assistant_mask": [1, 1],
                    "old_logprobs": [-0.2, -0.3],
                    "final_text": "bad",
                    "truncated": False,
                    "stop_reason": "stop",
                },
            ],
        }
        for i in range(4)
    ]

    eval_id = "a" * 64

    class _ParallelSlowScorer:
        def score_batch(
            self,
            candidates: list[RewardCandidate],
            *,
            task_id: str | None = None,
            step: int | None = None,
            policy_version: int | None = None,
        ) -> RewardBatchResult:
            del task_id, step, policy_version
            # Reverse sleep delays so completion order is scrambled (t3 finishes first, t0 last)
            idx = int(candidates[0].task_id[1:])
            time.sleep(0.18 if idx == 0 else 0.14 if idx == 1 else 0.10)
            if idx == 1:
                raise reward_proto.RewardMeasurementFault("control", "ctrl fault on t1")
            results = tuple(
                RewardCandidateResult(
                    candidate_id=c.candidate_id,
                    reward=1.0 if c.candidate_id.endswith("-c0") else 0.0,
                    passed=bool(c.candidate_id.endswith("-c0")),
                    status="ok",
                )
                for c in candidates
            )
            return RewardBatchResult(
                evaluator_identity=eval_id,
                results=results,
                controls_passed=True,
                request_id="req-a2",
                request_sha256="sha-a2",
                provenance={"source": "unit-test"},
            )

    t0 = time.perf_counter()
    scored_pack = vllm_train.score_and_group_vllm_rollouts(
        step_prompts=step_prompts,
        vllm_tasks=vllm_tasks,
        reward_backend=_ParallelSlowScorer(),
        global_step=1,
        policy_version=0,
        advantage_norm="dr_grpo",
        on_control_fault="exclude",
        max_consecutive_control_faults=3,
        identity_box={"evaluator_identity": eval_id},
        consecutive_control_faults=0,
        loss_mode="cispo",
        straggler_cutoff=1.0,
    )
    elapsed = time.perf_counter() - t0
    # 4 tasks * 0.10-0.18s sequentially would take >= 0.52s; ThreadPoolExecutor finishes in ~0.2s
    assert elapsed < 0.35, f"Expected parallel scoring across tasks, took {elapsed:.3f}s"
    assert [s["task_id"] for s in scored_pack["task_summaries"]] == ["t0", "t2", "t3"]
    assert [e["task_id"] for e in scored_pack["excluded_fault_tasks"]] == ["t1"]
    assert [it[0]["id"] for it in scored_pack["valid_items"]] == [
        "t0",
        "t0",
        "t2",
        "t2",
        "t3",
        "t3",
    ]


def test_a2_a3_early_prefetch_enqueue_t_score_isolation_and_cli_flags(tmp_path: Path):
    # Verify CLI flags --curriculum-jsonl, --ple-cpu-offload, --staging-keep-last, --save-every,
    # and --vllm-allow-non-loopback propagation into VLLMRustClientConfig
    parsed = fsdp_grpo.arguments(
        [
            "--model",
            "dummy-model",
            "--output-dir",
            str(tmp_path / "out"),
            "--data-dir",
            str(tmp_path / "data"),
            "--curriculum-jsonl",
            str(tmp_path / "cur.jsonl"),
            "--ple-cpu-offload",
            "--staging-keep-last",
            "5",
            "--save-every",
            "5",
            "--vllm-allow-non-loopback",
        ]
    )
    assert parsed.curriculum_jsonl == tmp_path / "cur.jsonl"
    assert parsed.ple_cpu_offload is True
    assert parsed.staging_keep_last == 5
    assert parsed.save_every == 5
    assert parsed.vllm_allow_non_loopback is True
    cfg_remote = fsdp_grpo._build_vllm_rust_client_config(
        parsed,
        base_url="http://10.0.0.5:8000",
        base_model="dummy-model",
        model_family="qwen4_moe",
        layout=None,
    )
    assert cfg_remote.allow_non_loopback is True
    parsed_local = fsdp_grpo.arguments(
        [
            "--model",
            "dummy-model",
            "--output-dir",
            str(tmp_path / "out"),
            "--data-dir",
            str(tmp_path / "data"),
        ]
    )
    with pytest.raises(ValueError, match="non-loopback"):
        fsdp_grpo._build_vllm_rust_client_config(
            parsed_local,
            base_url="http://10.0.0.5:8000",
            base_model="dummy-model",
            model_family="qwen4_moe",
            layout=None,
        )

    rows = [{"id": f"row-{i}"} for i in range(8)]
    cursor_state: dict[str, Any] = {
        "policy_version": 0,
        "curriculum_cursor": 0,
        "curriculum_order": list(range(len(rows))),
        "epoch": 0,
    }
    observed_events: list[tuple[str, Any]] = []
    inflight_during_scoring: list[bool] = []
    inflight_step_during_scoring: list[int | None] = []
    rollout_entered_step2 = threading.Event()

    def _run_rollout(
        step_num: int,
        pv: int,
        vllm_dir: Path | None,
        adapter_name: str | None,
        step_rows: list[dict[str, Any]],
        round_idx: int = 0,
    ) -> dict[str, Any]:
        del pv, vllm_dir, adapter_name
        observed_events.append(("rollout", step_num, round_idx, [r["id"] for r in step_rows]))
        if step_num == 2 and round_idx == 0:
            rollout_entered_step2.set()
            time.sleep(0.05)
        if round_idx > 0:
            # Resample rollout sleeps 0.25s: A2 must NOT count this in t_score!
            time.sleep(0.25)
        return {
            "step_prompts": [{"id": r["id"]} for r in step_rows],
            "vllm_resp": {
                "tasks": [{"task_id": r["id"], "candidates": []} for r in step_rows],
                "elapsed_seconds": 0.25 if round_idx > 0 else 0.1,
                "throughput_tok_per_s": 100.0,
            },
            "step_ipc_dir": tmp_path / f"ipc_s{step_num}_r{round_idx}",
        }

    prefetcher = vllm_train.AsyncBatchPrefetcher(
        curriculum_rows=rows,
        initial_cursor_state=cursor_state,
        batch_tasks=2,
        seed=42,
        rollout_fn=_run_rollout,
    )
    try:
        prefetcher.enqueue(
            global_step=1,
            policy_version=0,
            vllm_dir=tmp_path / "v0",
            adapter_name="policy-v000000",
        )

        def _collect_valid_step_items(
            *,
            step_prompts: list[dict[str, Any]],
            vllm_tasks: list[dict[str, Any]],
            global_step: int,
            policy_version: int,
            consecutive_control_faults: int,
            **_kwargs: Any,
        ) -> dict[str, Any]:
            del vllm_tasks, policy_version
            observed_events.append(("score", global_step, [p["id"] for p in step_prompts]))
            inflight_during_scoring.append(prefetcher.has_inflight)
            inflight_step_during_scoring.append(
                prefetcher._inflight["global_step"] if prefetcher._inflight is not None else None
            )
            time.sleep(0.02)
            # Trigger 1 resample on initial call of step 1 (call 1) and initial call of step 2 (call 3)
            has_mix = 0 if len(inflight_during_scoring) in (1, 3) else 1
            return {
                "valid_items": (
                    [
                        (
                            {"prompt_id": step_prompts[0]["id"]},
                            {"token_ids": [1, 2], "assistant_mask": [1, 1], "rollout_mask": 1.0},
                            1.0,
                        )
                    ]
                    if has_mix
                    else []
                ),
                "nonzero_var_groups": has_mix,
                "dropped_zero_var_groups": 1 - has_mix,
                "valid_groups": 1,
                "valid_ok_count": 1 if has_mix else 0,
                "trunc_count": 0,
                "total_cands": 1,
                "infra_excluded_count": 0,
                "all_rewards": [1.0 if has_mix else 0.0],
                "all_passed": [bool(has_mix)],
                "mean_reward": 1.0 if has_mix else 0.0,
                "pass_rate": 1.0 if has_mix else 0.0,
                "truncation_rate": 0.0,
                "mean_metrics": {},
                "z_pos": 2.0 if has_mix else 0.0,
                "z_neg": 0.0,
                "global_active_tokens": 2.0 if has_mix else 0.0,
                "excluded_fault_tasks": [],
                "straggler_excluded_tasks": [],
                "task_summaries": [],
                "consecutive_control_faults": consecutive_control_faults,
                "metrics": {},
            }

        step1_out = fsdp_grpo._run_rank0_rollout_score_and_prefetch_step(
            prefetcher=prefetcher,
            curriculum_rows=rows,
            cursor_state=cursor_state,
            global_step=1,
            target_end_step=2,
            stop_requested=False,
            active_vllm_dir=tmp_path / "v0",
            active_adapter_name="policy-v000000",
            batch_tasks=2,
            seed=42,
            staging_dir=tmp_path / "staging",
            staging_keep_last=2,
            loss_mode="cispo",
            min_mixed_groups=1,
            max_resample_rounds=1,
            consecutive_control_faults=0,
            run_rollout_fn=_run_rollout,
            collect_valid_step_items_fn=_collect_valid_step_items,
            collect_kwargs={},
        )

        # A3: step 2 enqueue happened BEFORE scoring step 1, and remained inflight across resample
        assert inflight_during_scoring == [True, True]
        assert inflight_step_during_scoring == [2, 2]
        assert rollout_entered_step2.wait(timeout=1.0)
        assert prefetcher.has_inflight is True
        # Step 1 committed only step 1's rows (row-0, row-1); did NOT clobber step 2's inflight cursor!
        assert cursor_state["curriculum_cursor"] == 2
        assert step1_out["resample_rounds_used"] == 1
        # A2: t_score excludes the 0.25s resample rollout sleep (~0.04s vs >= 0.25s)
        assert step1_out["t_score"] < 0.15, f"t_score leaked rollout time: {step1_out['t_score']}"
        assert math.isclose(step1_out["t_roll"], 0.35, rel_tol=1e-6)

        # Step 2 (target_end_step): no further step enqueued, not prefetcher.has_inflight lets
        # resample cursor advance cleanly onto cursor_state.
        step2_out = fsdp_grpo._run_rank0_rollout_score_and_prefetch_step(
            prefetcher=prefetcher,
            curriculum_rows=rows,
            cursor_state=cursor_state,
            global_step=2,
            target_end_step=2,
            stop_requested=False,
            active_vllm_dir=tmp_path / "v0",
            active_adapter_name="policy-v000000",
            batch_tasks=2,
            seed=42,
            staging_dir=tmp_path / "staging",
            staging_keep_last=2,
            loss_mode="cispo",
            min_mixed_groups=1,
            max_resample_rounds=1,
            consecutive_control_faults=0,
            run_rollout_fn=_run_rollout,
            collect_valid_step_items_fn=_collect_valid_step_items,
            collect_kwargs={},
        )
        assert step2_out["resample_rounds_used"] == 1
        assert prefetcher.has_inflight is False
        # Step 2 (target_end_step) committed step 2 (2), step 1 resample (2), and step 2 resample (2) -> 8
        assert cursor_state["curriculum_cursor"] == 8
        assert cursor_state["epoch"] == 0
        assert step2_out["t_score"] < 0.15
        assert math.isclose(step2_out["t_roll"], 0.35, rel_tol=1e-6)
    finally:
        prefetcher.close(wait=True)
