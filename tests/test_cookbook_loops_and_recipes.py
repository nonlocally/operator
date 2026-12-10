"""End-to-end CPU tests for cookbook SFT, RL, DPO, Distillation loops and recipes."""

from __future__ import annotations

import asyncio
import json
import math
import os
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from nlop.cookbook._protocols import (
    FallbackSampledSequence,
    FallbackSampleResponse,
    ImmediateFuture,
    extract_metrics_and_loss,
    make_model_input,
)
from nlop.cookbook.env import (
    ListRLDataset,
    StepResult,
    Trajectory,
    TrajectoryGroup,
    Transition,
)
from nlop.cookbook.preference import (
    DistillationConfig,
    DPOConfig,
    PreferencePair,
    run_dpo_loop,
    run_on_policy_distillation_loop,
)
from nlop.cookbook.recipes import (
    RECIPE_MODULES,
    distill_basic,
    dpo_basic,
    rl_code,
    rl_math,
    rl_verifier,
    sl_basic,
)
from nlop.cookbook.renderers import (
    ByteLevelReferenceTokenizer,
    ChatMLRenderer,
    Message,
    Qwen35Renderer,
    TrainOnWhat,
)
from nlop.cookbook.rl_loop import (
    SUPPORTED_RL_LOSS_FNS,
    RLConfig,
    compute_group_advantages,
    run_rl_loop,
    trajectories_to_datums,
)
from nlop.cookbook.supervised import (
    SupervisedConfig,
    cosine_lr_schedule,
    run_supervised_loop,
)
from nlop.rewards.client import InProcessRewardBackend
from nlop.rewards.protocol import (
    ControlProbe,
    RewardCandidate,
    RewardCandidateResult,
    RewardMeasurementFault,
    RewardSourceError,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"


# ---------------------------------------------------------------------------
# In-memory stub Service clients matching PR A's exact contract
# ---------------------------------------------------------------------------


@dataclass
class _StubSamplingClient:
    """Deterministic stub ``SamplingClient`` with pluggable completion & logprob rules."""

    completion_fn: Callable[[tuple[int, ...], int, Any], FallbackSampledSequence]
    logprob_fn: Callable[[tuple[int, ...]], list[float | None]] | None = None
    sample_calls: list[dict[str, Any]] = field(default_factory=list)
    logprob_calls: list[tuple[int, ...]] = field(default_factory=list)
    _counter: int = 0

    def sample(
        self,
        prompt: Any,
        num_samples: int = 1,
        sampling_params: Any = None,
        include_prompt_logprobs: bool = False,
    ) -> ImmediateFuture[FallbackSampleResponse]:
        prompt_ints = tuple(prompt.to_ints())
        self.sample_calls.append(
            {
                "prompt": prompt_ints,
                "num_samples": num_samples,
                "sampling_params": sampling_params,
                "include_prompt_logprobs": include_prompt_logprobs,
            }
        )
        seqs = []
        for _ in range(num_samples):
            idx = self._counter
            self._counter += 1
            seqs.append(self.completion_fn(prompt_ints, idx, sampling_params))
        return ImmediateFuture(FallbackSampleResponse(sequences=tuple(seqs)))

    def compute_logprobs(self, prompt: Any) -> ImmediateFuture[list[float | None]]:
        ints = tuple(prompt.to_ints())
        self.logprob_calls.append(ints)
        if self.logprob_fn is not None:
            return ImmediateFuture(self.logprob_fn(ints))
        return ImmediateFuture([None] + [-0.4 - 0.01 * (tok % 7) for tok in ints[1:]])


class _StubTrainingClient:
    """Deterministic stub ``TrainingClient`` recording calls and simulating loss descent."""

    def __init__(
        self,
        *,
        sampler_factory: Callable[[str | None], _StubSamplingClient] | None = None,
        return_nan_loss: bool = False,
    ) -> None:
        self._sampler_factory = sampler_factory
        self.return_nan_loss = return_nan_loss
        self.events: list[str] = []
        self.forward_calls: list[dict[str, Any]] = []
        self.fb_calls: list[dict[str, Any]] = []
        self.optim_calls: list[Any] = []
        self.saved_states: list[str] = []
        self.published_weights: list[str] = []
        self.sampler_snapshots: list[str | None] = []
        self.step = 0
        self.base_loss = 2.0

    def forward(
        self,
        data: Sequence[Any],
        loss_fn: str,
        loss_fn_config: Mapping[str, Any] | None = None,
    ) -> ImmediateFuture[dict[str, Any]]:
        self.events.append("forward")
        self.forward_calls.append(
            {"data": list(data), "loss_fn": loss_fn, "loss_fn_config": loss_fn_config}
        )
        loss = max(0.05, self.base_loss * 0.9)
        return ImmediateFuture({"metrics": {"loss": loss}})

    def forward_backward(
        self,
        data: Sequence[Any],
        loss_fn: str,
        loss_fn_config: Mapping[str, Any] | None = None,
    ) -> ImmediateFuture[dict[str, Any]]:
        self.events.append("forward_backward")
        self.fb_calls.append(
            {"data": list(data), "loss_fn": loss_fn, "loss_fn_config": loss_fn_config}
        )
        loss = float("nan") if self.return_nan_loss else max(0.05, self.base_loss)
        return ImmediateFuture({"metrics": {"loss": loss, "batch_datums": float(len(data))}})

    def optim_step(self, adam_params: Any) -> ImmediateFuture[dict[str, Any]]:
        self.events.append("optim_step")
        self.optim_calls.append(adam_params)
        self.step += 1
        self.base_loss = max(0.05, self.base_loss * 0.85)
        return ImmediateFuture(
            {"step": self.step, "weight_version": self.step, "metrics": {"grad_norm": 0.42}}
        )

    def save_state(self, name: str) -> ImmediateFuture[dict[str, Any]]:
        self.events.append(f"save_state:{name}")
        self.saved_states.append(name)
        return ImmediateFuture({"uri": f"nlop://checkpoints/state/{name}"})

    def load_state(self, uri: str, load_optimizer: bool = True) -> ImmediateFuture[dict[str, Any]]:
        self.events.append(f"load_state:{uri}")
        return ImmediateFuture({"uri": uri, "load_optimizer": load_optimizer})

    def save_weights_for_sampler(self, name: str) -> ImmediateFuture[dict[str, Any]]:
        self.events.append(f"save_weights_for_sampler:{name}")
        self.published_weights.append(name)
        return ImmediateFuture({"uri": f"nlop://checkpoints/sampler/{name}"})

    def save_weights_and_get_sampling_client(
        self, name: str | None = None
    ) -> _StubSamplingClient:
        self.events.append(f"snapshot:{name}")
        self.sampler_snapshots.append(name)
        if self._sampler_factory is not None:
            return self._sampler_factory(name)
        return _StubSamplingClient(
            completion_fn=lambda _p, idx, _sp: FallbackSampledSequence(
                tokens=(65 + (idx % 4), 66, 257),
                logprobs=(-0.2, -0.3, -0.1),
                stop_reason="stop",
            )
        )


# ---------------------------------------------------------------------------
# Supervised loop & LR schedule tests
# ---------------------------------------------------------------------------


def test_immediate_future_sync_and_async():
    fut = ImmediateFuture(123)
    assert fut.result(timeout=1.0) == 123

    async def _await_future() -> int:
        return await fut

    assert asyncio.run(_await_future()) == 123


def test_extract_metrics_and_loss_keys_and_fail_closed():
    import types

    # Top-level and nested loss:sum / loss:mean work across both dict and object responses
    loss1, m1 = extract_metrics_and_loss({"loss:sum": 2.5})
    assert loss1 == pytest.approx(2.5) and m1["loss"] == pytest.approx(2.5)

    loss2, m2 = extract_metrics_and_loss({"metrics": {"loss:sum": 3.75, "tokens": 10.0}})
    assert loss2 == pytest.approx(3.75) and m2["tokens"] == 10.0

    loss3, _ = extract_metrics_and_loss(
        types.SimpleNamespace(metrics={"loss:mean": 0.42}, loss_fn_outputs=())
    )
    assert loss3 == pytest.approx(0.42)

    # Missing loss MUST raise ValueError (never silently return 0.0)
    with pytest.raises(ValueError, match="missing a finite scalar loss"):
        extract_metrics_and_loss({})
    with pytest.raises(ValueError, match="missing a finite scalar loss"):
        extract_metrics_and_loss({"metrics": {"grad_norm": 1.0}})
    with pytest.raises(ValueError, match="missing a finite scalar loss"):
        extract_metrics_and_loss(types.SimpleNamespace(metrics={"grad_norm": 1.0}))


def test_cosine_lr_schedule_and_validation():
    assert cosine_lr_schedule(0, total_steps=1, base_lr=1e-4) == 1e-4
    # Linear warmup 2 steps -> peak -> strictly decreasing cosine decay staying > min_lr
    lrs = [
        cosine_lr_schedule(s, total_steps=6, base_lr=1e-3, min_lr=1e-4, warmup_steps=2)
        for s in range(6)
    ]
    assert math.isclose(lrs[0], 5e-4)
    assert math.isclose(lrs[1], 1e-3)
    assert lrs[1] > lrs[2] > lrs[3] > lrs[4] > lrs[5] > 1e-4

    # 2-step run with min_lr=0.0 MUST have strictly positive LR on EVERY step
    for warmup in (0, 1):
        two_step = [
            cosine_lr_schedule(s, total_steps=2, base_lr=1e-3, min_lr=0.0, warmup_steps=warmup)
            for s in range(2)
        ]
        assert all(val > 0.0 for val in two_step), f"zero lr in 2-step schedule: {two_step}"

    with pytest.raises(ValueError):
        cosine_lr_schedule(0, total_steps=5, base_lr=-1e-4)
    with pytest.raises(ValueError):
        cosine_lr_schedule(0, total_steps=5, base_lr=1e-4, min_lr=2e-4)


def test_supervised_loop_pipelined_eval_checkpoints_and_jsonl(tmp_path: Path, monkeypatch):
    monkeypatch.delitem(sys.modules, "wandb", raising=False)
    tok = ByteLevelReferenceTokenizer()
    renderer = ChatMLRenderer(tok)
    client = _StubTrainingClient()

    train_data = [
        {"prompt": f"Add {i} and 1", "target": str(i + 1)} for i in range(6)
    ]
    eval_data = [
        [Message("user", "Add 10 and 1"), Message("assistant", "11")],
        [Message("user", "Add 20 and 1"), Message("assistant", "21")],
    ]
    log_dir = tmp_path / "sft_run"
    cfg = SupervisedConfig(
        learning_rate=1e-3,
        min_learning_rate=1e-4,
        warmup_steps=1,
        epochs=2,
        batch_size=3,
        train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE,
        eval_every=2,
        save_every=2,
        publish_every=4,
        log_dir=log_dir,
        wandb_project=None,
        seed=7,
    )

    history = run_supervised_loop(client, train_data, renderer, cfg, eval_dataset=eval_data)
    assert len(history) == 4
    assert history[-1].loss < history[0].loss
    assert "wandb" not in sys.modules

    # Eval ran at steps 2 and 4 via forward() only
    assert [m.eval_loss is not None for m in history] == [False, True, False, True]
    assert len(client.forward_calls) == 2
    assert all(call["loss_fn"] == "cross_entropy" for call in client.fb_calls)

    # Periodic checkpoints & sampler weights
    assert client.saved_states == ["step-000002", "step-000004"]
    assert client.published_weights == ["step-000004"]
    assert history[1].checkpoint_uri == "nlop://checkpoints/state/step-000002"
    assert history[3].sampler_weights_uri == "nlop://checkpoints/sampler/step-000004"

    # JSONL + summary written atomically
    lines = [
        json.loads(line)
        for line in (log_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(lines) == 4
    summary = json.loads((log_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["steps_completed"] == 4
    assert summary["final_eval_loss"] == history[-1].eval_loss

    # Fail closed on NaN loss
    nan_client = _StubTrainingClient(return_nan_loss=True)
    with pytest.raises(ValueError, match="Non-finite"):
        run_supervised_loop(
            nan_client,
            train_data[:2],
            renderer,
            SupervisedConfig(batch_size=2, epochs=1),
        )


# ---------------------------------------------------------------------------
# RL advantage, Datum construction, and full RL loop tests
# ---------------------------------------------------------------------------


def test_compute_group_advantages_modes_and_zero_variance_skip():
    # Degenerate zero-variance group skipped
    adv_zero, has_sig = compute_group_advantages([1.0, 1.0, 1.0, 1.0], mode="dr_grpo")
    assert adv_zero == [0.0, 0.0, 0.0, 0.0] and has_sig is False

    # Dr. GRPO: unscaled r - mean(r)
    adv_dr, has_sig_dr = compute_group_advantages([1.0, 0.0, 1.0, 0.0], mode="dr_grpo")
    assert has_sig_dr is True
    assert adv_dr == [pytest.approx(0.5), pytest.approx(-0.5), pytest.approx(0.5), pytest.approx(-0.5)]

    # group_std: standardized & clipped
    adv_std, has_sig_std = compute_group_advantages(
        [10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        mode="group_std",
        adv_clip=2.0,
    )
    assert has_sig_std is True
    assert adv_std[0] == pytest.approx(2.0)

    # Validation
    with pytest.raises(ValueError, match="at least 2"):
        compute_group_advantages([1.0])
    with pytest.raises(ValueError, match="finite"):
        compute_group_advantages([1.0, float("nan")])


def test_trajectories_to_datums_alignment_and_r3_routed_experts():
    prompt = make_model_input([10, 11, 12])  # P = 3 -> prompt_pad = 2
    action = (20, 21, 22)  # A = 3
    lps = (-0.1, -0.2, -0.3)
    r3 = [[1, 2], [3, 4], [5, 6]]

    traj_pos = Trajectory(
        transitions=(
            Transition(prompt, action, lps, 0.0, True, routed_experts=r3),
        )
    )
    traj_zero = Trajectory(
        transitions=(
            Transition(prompt, (30, 31), (-0.5, -0.5), 0.0, True),
        )
    )
    group = TrajectoryGroup(trajectories=(traj_pos, traj_zero))

    datums = trajectories_to_datums(
        [group],
        [[0.75, 0.0]],
        include_routed_experts=True,
        drop_zero_advantage=True,
    )
    assert len(datums) == 1
    d = datums[0]
    assert d.model_input.to_ints() == (10, 11, 12, 20, 21)
    assert d.loss_fn_inputs["target_tokens"].data == (11, 12, 20, 21, 22)
    assert d.loss_fn_inputs["weights"].data == (0.0, 0.0, 1.0, 1.0, 1.0)
    assert d.loss_fn_inputs["logprobs"].data == pytest.approx((0.0, 0.0, -0.1, -0.2, -0.3))
    assert d.loss_fn_inputs["advantages"].data == pytest.approx((0.0, 0.0, 0.75, 0.75, 0.75))
    assert d.loss_fn_inputs["routed_experts"].dtype == "uint8"
    assert d.loss_fn_inputs["routed_experts"].shape == (5, 2)
    assert d.loss_fn_inputs["routed_experts"].data == (0, 0, 0, 0, 1, 2, 3, 4, 5, 6)

    # Per-token advantages (used by on-policy distillation)
    per_tok_datums = trajectories_to_datums(
        [TrajectoryGroup(trajectories=(traj_pos,))],
        [[[0.1, -0.2, 0.3]]],
        drop_zero_advantage=False,
    )
    assert per_tok_datums[0].loss_fn_inputs["advantages"].data == pytest.approx(
        (0.0, 0.0, 0.1, -0.2, 0.3)
    )

    # uint16 routed_experts (>255 experts, e.g., 384-expert MoE) + empty prompt edge case
    r3_u16 = [[300, 383], [12, 256]]
    traj_u16 = Trajectory(
        transitions=(
            Transition(make_model_input(()), (50, 51, 52), (-0.1, -0.2, -0.3), 0.0, True, routed_experts=r3_u16),
        )
    )
    u16_datums = trajectories_to_datums(
        [TrajectoryGroup(trajectories=(traj_u16,))],
        [[0.5]],
        include_routed_experts=True,
    )
    assert len(u16_datums) == 1
    assert u16_datums[0].model_input.to_ints() == (50, 51)
    assert u16_datums[0].loss_fn_inputs["target_tokens"].data == (51, 52)
    assert u16_datums[0].loss_fn_inputs["logprobs"].data == pytest.approx((-0.2, -0.3))
    assert u16_datums[0].loss_fn_inputs["routed_experts"].dtype == "uint16"
    assert u16_datums[0].loss_fn_inputs["routed_experts"].shape == (2, 2)


def test_multiturn_env_rollout_and_datums():
    class _TwoTurnEnv:
        def __init__(self) -> None:
            self.turns = 0

        def initial_observation(self) -> tuple[Any, tuple[int, ...]]:
            return make_model_input((1, 2)), (257,)

        def step(self, action_tokens: Sequence[int]) -> StepResult:
            self.turns += 1
            if self.turns == 1:
                next_obs = make_model_input((1, 2, *action_tokens, 9))
                return StepResult(
                    reward=0.25,
                    episode_done=False,
                    next_observation=next_obs,
                    next_stop_condition=(257,),
                )
            return StepResult(reward=0.75, episode_done=True, next_observation=None)

    class _TwoTurnBuilder:
        def make_envs(self) -> list[_TwoTurnEnv]:
            return [_TwoTurnEnv(), _TwoTurnEnv()]

        def compute_group_rewards(
            self, trajectories: Sequence[Trajectory]
        ) -> list[tuple[float, dict[str, float]]]:
            return [(1.0 if i == 0 else 0.0, {}) for i, _ in enumerate(trajectories)]

    client = _StubTrainingClient()
    history = run_rl_loop(
        client,
        ListRLDataset([_TwoTurnBuilder()], batch_size=1),
        RLConfig(group_size=2, num_steps=1, max_turns_per_episode=4),
    )
    assert len(history) == 1
    assert history[0].optimizer_stepped is True
    # 2 trajectories * 2 turns each = 4 transitions -> 4 datums
    assert history[0].num_datums == 4
    # Rewards: traj 0 = 0.25 + 0.75 + 1.0 = 2.0, traj 1 = 0.25 + 0.75 + 0.0 = 1.0 -> mean 1.5
    assert history[0].mean_reward == pytest.approx(1.5)


def test_rl_loop_skips_ref_logprobs_on_zero_advantage_trajectories():
    ref_sampler = _StubSamplingClient(
        completion_fn=lambda _p, _i, _sp: FallbackSampledSequence(tokens=(20,), logprobs=(-0.2,))
    )
    client = _StubTrainingClient()
    # Rewards [0.0, 0.5, 1.0] -> mean 0.5 -> advantages [-0.5, 0.0, +0.5]: middle traj is zero!
    builder = _ToyGroupBuilder(
        group_size=3,
        scorer=lambda trajs: [(0.0, {}), (0.5, {}), (1.0, {})][: len(trajs)],
    )
    history = run_rl_loop(
        client,
        ListRLDataset([builder], batch_size=1),
        RLConfig(group_size=3, num_steps=1, kl_coef=0.05),
        ref_sampling_client=ref_sampler,
    )
    assert history[0].optimizer_stepped is True
    assert history[0].num_datums == 2
    assert len(ref_sampler.logprob_calls) == 2

    # _attach_reference_logprobs also supports per-token advantage sequences without TypeError
    from nlop.cookbook.rl_loop import _attach_reference_logprobs

    ref_sampler_pt = _StubSamplingClient(
        completion_fn=lambda _p, _i, _sp: FallbackSampledSequence(tokens=(20,), logprobs=(-0.2,))
    )
    prompt = make_model_input((10, 11))
    t_zero = Trajectory((Transition(prompt, (20, 21), (-0.1, -0.2), 0.0, True),))
    t_nonzero = Trajectory((Transition(prompt, (22, 23), (-0.1, -0.2), 0.0, True),))
    updated = _attach_reference_logprobs(
        [TrajectoryGroup((t_zero, t_nonzero))],
        ref_sampler_pt,
        advantages=[[[0.0, 0.0], [0.0, 0.25]]],
    )
    assert len(ref_sampler_pt.logprob_calls) == 1
    assert updated[0].trajectories[0].transitions[0].action_ref_logprobs is None
    assert updated[0].trajectories[1].transitions[0].action_ref_logprobs is not None


class _ToyEnv:
    def __init__(self, prompt_tokens: tuple[int, ...]) -> None:
        self._mi = make_model_input(prompt_tokens)

    def initial_observation(self) -> tuple[Any, tuple[int, ...]]:
        return self._mi, (257,)

    def step(self, action_tokens: Sequence[int]) -> StepResult:
        del action_tokens
        return StepResult(reward=0.0, episode_done=True, next_observation=None)


class _ToyGroupBuilder:
    def __init__(
        self,
        group_size: int,
        scorer: Callable[[Sequence[Trajectory]], list[tuple[float, dict[str, float]]]],
        group_id: str = "toy",
    ) -> None:
        self.group_size = group_size
        self._scorer = scorer
        self.group_id = group_id

    def make_envs(self) -> list[_ToyEnv]:
        return [_ToyEnv((10, 11, 12)) for _ in range(self.group_size)]

    def compute_group_rewards(
        self, trajectories: Sequence[Trajectory]
    ) -> list[tuple[float, dict[str, float]]]:
        return self._scorer(trajectories)


@pytest.mark.parametrize("loss_fn", SUPPORTED_RL_LOSS_FNS)
def test_rl_loop_all_loss_fns_and_r3_replay(loss_fn: str, tmp_path: Path):
    captured_samplers: list[_StubSamplingClient] = []

    def _make_sampler(_name: str | None) -> _StubSamplingClient:
        sc = _StubSamplingClient(
            completion_fn=lambda _p, idx, _sp: FallbackSampledSequence(
                tokens=(20 + (idx % 2), 21, 257),
                logprobs=(-0.2, -0.3, -0.1),
                stop_reason="stop",
                routed_experts=[[0, 1], [2, 3], [4, 5]],
            )
        )
        captured_samplers.append(sc)
        return sc

    client = _StubTrainingClient(sampler_factory=_make_sampler)
    builder = _ToyGroupBuilder(
        group_size=4,
        scorer=lambda trajs: [
            (1.0 if t.transitions[0].action_tokens[0] == 20 else 0.0, {"hit": 1.0})
            for t in trajs
        ],
    )
    ds = ListRLDataset([builder], batch_size=1)
    log_dir = tmp_path / f"rl_{loss_fn}"

    history = run_rl_loop(
        client,
        ds,
        RLConfig(
            loss_fn=loss_fn,
            advantage_mode="dr_grpo",
            group_size=4,
            num_steps=2,
            kl_coef=0.02,
            tis_cap=2.0,
            r3_mode="replay",
            save_every=2,
            publish_every=2,
            log_dir=log_dir,
        ),
    )
    assert len(history) == 2
    assert all(m.optimizer_stepped for m in history)
    assert all(m.mean_reward == pytest.approx(0.5) for m in history)
    assert len(client.fb_calls) == 2
    assert client.fb_calls[0]["loss_fn"] == loss_fn
    assert client.fb_calls[0]["loss_fn_config"]["r3_mode"] == "replay"
    assert all("routed_experts" in d.loss_fn_inputs for d in client.fb_calls[0]["data"])
    # kl_coef=0.02 > 0 MUST snapshot frozen step-0 reference and attach ref_logprobs on every datum
    assert client.sampler_snapshots[0] == "ref-step-0"
    assert all("ref_logprobs" in d.loss_fn_inputs for d in client.fb_calls[0]["data"])
    assert len(captured_samplers[0].logprob_calls) > 0
    assert all(
        c["sampling_params"].return_routed_experts is True
        for sc in captured_samplers[1:]
        for c in sc.sample_calls
    )
    assert (log_dir / "metrics.jsonl").exists()
    assert (log_dir / "summary.json").exists()


def test_rl_loop_zero_variance_skip_and_truncated_penalty():
    # 1. All rewards identical -> zero-variance group skipped, NO optim_step
    client_skip = _StubTrainingClient()
    builder_same = _ToyGroupBuilder(
        group_size=4,
        scorer=lambda trajs: [(1.0, {}) for _ in trajs],
    )
    hist_skip = run_rl_loop(
        client_skip,
        ListRLDataset([builder_same], batch_size=1),
        RLConfig(group_size=4, num_steps=2),
    )
    assert all(not m.optimizer_stepped for m in hist_skip)
    assert all(m.skipped_zero_variance_groups == 1 for m in hist_skip)
    assert len(client_skip.optim_calls) == 0

    # 2. penalize_truncated_failures breaks tie between clean failure (0.0) and truncated (-0.1)
    def _mixed_trunc_sampler(_name: str | None) -> _StubSamplingClient:
        return _StubSamplingClient(
            completion_fn=lambda _p, idx, _sp: FallbackSampledSequence(
                tokens=(20, 21),
                logprobs=(-0.3, -0.3),
                stop_reason="length" if idx % 2 == 0 else "stop",
            )
        )

    client_pen = _StubTrainingClient(sampler_factory=_mixed_trunc_sampler)
    builder_zero = _ToyGroupBuilder(
        group_size=4,
        scorer=lambda trajs: [(0.0, {}) for _ in trajs],
    )
    hist_pen = run_rl_loop(
        client_pen,
        ListRLDataset([builder_zero], batch_size=1),
        RLConfig(
            group_size=4,
            num_steps=1,
            penalize_truncated_failures=True,
            truncated_failure_penalty=-0.2,
        ),
    )
    assert hist_pen[0].optimizer_stepped is True
    assert hist_pen[0].truncated_rollouts == 2
    assert hist_pen[0].mean_reward == pytest.approx(-0.1)


def test_rl_loop_fail_closed_on_reward_faults_and_source_errors():
    # 1. Default max_consecutive_faults=1 aborts immediately without stepping
    client1 = _StubTrainingClient()

    def _always_fault(_trajs: Sequence[Trajectory]) -> list[tuple[float, dict[str, float]]]:
        raise RewardMeasurementFault("control", "control probe failed")

    with pytest.raises(RewardMeasurementFault, match="control probe failed"):
        run_rl_loop(
            client1,
            ListRLDataset([_ToyGroupBuilder(2, _always_fault)], batch_size=1),
            RLConfig(group_size=2, num_steps=3, max_consecutive_faults=1),
        )
    assert len(client1.optim_calls) == 0

    # 2. max_consecutive_faults=2 skips 1st transient fault, resets on clean step, aborts on 2 in a row
    calls = {"n": 0}

    def _flaky_scorer(trajs: Sequence[Trajectory]) -> list[tuple[float, dict[str, float]]]:
        calls["n"] += 1
        if calls["n"] in (1, 3, 4):
            raise RewardMeasurementFault("transport", f"fault #{calls['n']}")
        return [(1.0 if i == 0 else 0.0, {}) for i, _ in enumerate(trajs)]

    client2 = _StubTrainingClient()
    with pytest.raises(RewardMeasurementFault, match="fault #4"):
        run_rl_loop(
            client2,
            ListRLDataset([_ToyGroupBuilder(2, _flaky_scorer)], batch_size=1),
            RLConfig(group_size=2, num_steps=5, max_consecutive_faults=2),
        )
    # Only call #2 succeeded -> exactly 1 optimizer step (faults NEVER trained as 0.0!)
    assert len(client2.optim_calls) == 1

    # 3. RewardSourceError ALWAYS aborts immediately regardless of max_consecutive_faults
    client3 = _StubTrainingClient()

    def _source_err(_trajs: Sequence[Trajectory]) -> list[tuple[float, dict[str, float]]]:
        raise RewardSourceError("auth failure")

    with pytest.raises(RewardSourceError, match="auth failure"):
        run_rl_loop(
            client3,
            ListRLDataset([_ToyGroupBuilder(2, _source_err)], batch_size=1),
            RLConfig(group_size=2, num_steps=3, max_consecutive_faults=5),
        )
    assert len(client3.optim_calls) == 0


# ---------------------------------------------------------------------------
# DPO & On-policy distillation tests
# ---------------------------------------------------------------------------


def test_dpo_loop_reference_snapshot_and_paired_datums(tmp_path: Path):
    tok = ByteLevelReferenceTokenizer()
    renderer = ChatMLRenderer(tok)
    ref_samplers: list[_StubSamplingClient] = []

    def _make_ref(_name: str | None) -> _StubSamplingClient:
        sc = _StubSamplingClient(
            completion_fn=lambda _p, _i, _sp: FallbackSampledSequence(tokens=(65,), logprobs=(-0.1,)),
            logprob_fn=lambda ints: [None] + [-0.25] * (len(ints) - 1),
        )
        ref_samplers.append(sc)
        return sc

    client = _StubTrainingClient(sampler_factory=_make_ref)
    pairs = [
        PreferencePair.from_raw(
            {"prompt": "2+2?", "chosen": "4", "rejected": "5", "id": "p1"}
        ),
        PreferencePair.from_raw(
            {"prompt": "3*3?", "chosen": "9", "rejected": "6", "id": "p2"}
        ),
    ]
    log_dir = tmp_path / "dpo_run"
    history = run_dpo_loop(
        client,
        pairs,
        renderer,
        DPOConfig(beta=0.2, batch_size=2, epochs=2, save_every=2, log_dir=log_dir),
    )

    assert len(history) == 2
    assert client.sampler_snapshots == ["dpo-reference"]
    assert len(ref_samplers) == 1
    assert len(ref_samplers[0].logprob_calls) == 8  # 2 pairs * 2 sides * 2 epochs
    assert client.fb_calls[0]["loss_fn"] == "dpo"
    assert client.fb_calls[0]["loss_fn_config"] == {"beta": 0.2}
    # 2 pairs -> 4 interleaved [chosen, rejected, chosen, rejected] datums
    batch_datums = client.fb_calls[0]["data"]
    assert len(batch_datums) == 4
    for d in batch_datums:
        assert "ref_logprobs" in d.loss_fn_inputs
        assert len(d.loss_fn_inputs["ref_logprobs"].data) == d.model_input.length
    assert (log_dir / "summary.json").exists()


def test_on_policy_distillation_loop_reverse_kl_advantages(tmp_path: Path):
    tok = ByteLevelReferenceTokenizer()
    renderer = ChatMLRenderer(tok)

    # Student generates 3 tokens with constant student logprob -1.0
    student_sampler = _StubSamplingClient(
        completion_fn=lambda _p, _i, _sp: FallbackSampledSequence(
            tokens=(65, 66, 67),
            logprobs=(-1.0, -1.0, -1.0),
            stop_reason="stop",
        )
    )
    # Teacher assigns constant logprob -0.25 to every token -> teacher - student = +0.75
    teacher_sampler = _StubSamplingClient(
        completion_fn=lambda _p, _i, _sp: FallbackSampledSequence(tokens=(65,), logprobs=(-0.25,)),
        logprob_fn=lambda ints: [None] + [-0.25] * (len(ints) - 1),
    )
    student_trainer = _StubTrainingClient(sampler_factory=lambda _name: student_sampler)

    prompts = ["Prompt A", "Prompt B"]
    log_dir = tmp_path / "distill_run"
    history = run_on_policy_distillation_loop(
        student_trainer,
        teacher_sampler,
        prompts,
        renderer,
        DistillationConfig(
            num_steps=2,
            batch_size=2,
            group_size=2,
            kl_penalty_coef=2.0,
            advantage_clip=5.0,
            log_dir=log_dir,
        ),
    )
    assert len(history) == 2
    # reverse KL = student_lp - teacher_lp = -1.0 - (-0.25) = -0.75
    assert history[0].mean_reverse_kl == pytest.approx(-0.75)
    assert history[0].mean_student_logprob == pytest.approx(-1.0)
    assert history[0].mean_teacher_logprob == pytest.approx(-0.25)
    assert student_trainer.fb_calls[0]["loss_fn"] == "importance_sampling"

    # Per-token advantages on action positions = kl_coef * (teacher_lp - student_lp) = 2.0 * 0.75 = 1.5
    datum0 = student_trainer.fb_calls[0]["data"][0]
    action_advs = datum0.loss_fn_inputs["advantages"].data[-3:]
    assert action_advs == pytest.approx((1.5, 1.5, 1.5))
    assert (log_dir / "metrics.jsonl").exists()


# ---------------------------------------------------------------------------
# Recipe CLI --help pure-stdlib tests & end-to-end recipe runs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mod_name", RECIPE_MODULES)
def test_all_recipe_clis_help_pure_stdlib(mod_name: str):
    probe = (
        "import importlib, sys\n"
        f"mod = importlib.import_module({mod_name!r})\n"
        "try:\n"
        "    mod.main(['--help'])\n"
        "except SystemExit as exc:\n"
        "    assert exc.code == 0, f'Unexpected exit code: {exc.code}'\n"
        "forbidden = {\n"
        "    'torch', 'transformers', 'peft', 'vllm', 'numpy', 'PIL',\n"
        "    'safetensors', 'wandb', 'httpx', 'requests', 'pydantic',\n"
        "}\n"
        "loaded = forbidden & set(sys.modules)\n"
        "assert not loaded, f'Recipe --help loaded heavy imports: {loaded}'\n"
        "print('RECIPE_HELP_OK')\n"
    )
    env = {**os.environ, "PYTHONPATH": f"{SRC_ROOT}:{REPO_ROOT}"}
    out = subprocess.check_output([sys.executable, "-c", probe], env=env, text=True)
    assert "usage:" in out.lower()
    assert "RECIPE_HELP_OK" in out


def test_recipes_end_to_end_with_stub_clients(tmp_path: Path):
    tok = ByteLevelReferenceTokenizer()

    # 1. sl_basic (synthetic + JSONL)
    sl_client = _StubTrainingClient()
    sl_args = sl_basic.build_parser().parse_args(
        ["--max-steps", "2", "--batch-size", "4", "--eval-every", "2", "--output-dir", str(tmp_path / "sl")]
    )
    sl_hist = sl_basic.run_recipe(sl_args, training_client=sl_client, tokenizer=tok)
    assert len(sl_hist) == 2 and sl_hist[1].eval_loss is not None

    sft_jsonl = tmp_path / "custom_sft.jsonl"
    sft_jsonl.write_text(
        json.dumps({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]})
        + "\n",
        encoding="utf-8",
    )
    sl_args2 = sl_basic.build_parser().parse_args(
        ["--data-jsonl", str(sft_jsonl), "--batch-size", "1", "--epochs", "1"]
    )
    sl_hist2 = sl_basic.run_recipe(sl_args2, training_client=_StubTrainingClient(), tokenizer=tok)
    assert len(sl_hist2) == 1

    # 2. rl_math with REAL MathScorer + MATH_CONTROL_PROBES
    math_tasks = tmp_path / "math_tasks.jsonl"
    math_tasks.write_text(
        json.dumps({"id": "m1", "prompt": "6 * 7?", "ground_truth": "42", "split": "train"}) + "\n",
        encoding="utf-8",
    )
    qwen_renderer = Qwen35Renderer(tok, enable_thinking=True)

    def _math_sampler(_name: str | None) -> _StubSamplingClient:
        return _StubSamplingClient(
            completion_fn=lambda _p, idx, _sp: FallbackSampledSequence(
                tokens=tuple(
                    tok.encode(
                        "6*7=42\n</think>\n\n\\boxed{42}<|im_end|>"
                        if idx % 2 == 0
                        else "6*7=41\n</think>\n\n\\boxed{41}<|im_end|>"
                    )
                ),
                logprobs=tuple(
                    -0.2
                    for _ in tok.encode(
                        "6*7=42\n</think>\n\n\\boxed{42}<|im_end|>"
                        if idx % 2 == 0
                        else "6*7=41\n</think>\n\n\\boxed{41}<|im_end|>"
                    )
                ),
                stop_reason="stop",
            )
        )

    math_client = _StubTrainingClient(sampler_factory=_math_sampler)
    math_args = rl_math.build_parser().parse_args(
        [
            "--tasks-jsonl",
            str(math_tasks),
            "--renderer",
            qwen_renderer.name,
            "--steps",
            "1",
            "--batch-tasks",
            "1",
            "--group-size",
            "2",
        ]
    )
    math_hist = rl_math.run_recipe(math_args, training_client=math_client, tokenizer=tok)
    assert len(math_hist) == 1
    assert math_hist[0].mean_reward == pytest.approx(0.5)
    assert math_hist[0].optimizer_stepped is True

    # 3. rl_code with REAL CodeSandboxScorer + CODE_CONTROL_PROBES
    code_tasks = tmp_path / "code_tasks.jsonl"
    code_tasks.write_text(
        json.dumps(
            {
                "id": "c1",
                "prompt": "Write add_pair(a, b)",
                "tests": ["assert add_pair(2, 3) == 5"],
                "split": "train",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    def _code_sampler(_name: str | None) -> _StubSamplingClient:
        good = tuple(tok.encode("```python\ndef add_pair(a, b):\n    return a + b\n```<|im_end|>"))
        bad = tuple(tok.encode("```python\ndef add_pair(a, b):\n    return 0\n```<|im_end|>"))
        return _StubSamplingClient(
            completion_fn=lambda _p, idx, _sp: FallbackSampledSequence(
                tokens=good if idx % 2 == 0 else bad,
                logprobs=tuple(-0.2 for _ in (good if idx % 2 == 0 else bad)),
                stop_reason="stop",
            )
        )

    code_client = _StubTrainingClient(sampler_factory=_code_sampler)
    code_args = rl_code.build_parser().parse_args(
        [
            "--tasks-jsonl",
            str(code_tasks),
            "--steps",
            "1",
            "--batch-tasks",
            "1",
            "--group-size",
            "2",
        ]
    )
    code_hist = rl_code.run_recipe(code_args, training_client=code_client, tokenizer=tok)
    assert len(code_hist) == 1
    assert code_hist[0].mean_reward == pytest.approx(0.5)
    assert code_hist[0].optimizer_stepped is True

    # 4. rl_verifier with generic task JSONL + custom RewardBackend + backend builder validation
    ver_tasks = tmp_path / "verifier_tasks.jsonl"
    ver_tasks.write_text(
        json.dumps(
            {
                "id": "v1",
                "prompt": "Emit the token PASS",
                "expected_keyword": "PASS",
                "split": "train",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    def _keyword_scorer(cand: RewardCandidate) -> RewardCandidateResult:
        kw = str((cand.metadata or {}).get("expected_keyword", "PASS"))
        ok = kw in cand.completion
        return RewardCandidateResult(
            candidate_id=cand.candidate_id,
            reward=1.0 if ok else 0.0,
            passed=ok,
            status="ok" if ok else "mismatch",
        )

    ver_backend = InProcessRewardBackend(
        _keyword_scorer,
        controls=(
            ControlProbe(
                name="pos_kw",
                completion="PASS",
                metadata={"expected_keyword": "PASS"},
                expect_passed=True,
                exact_reward=1.0,
            ),
            ControlProbe(
                name="neg_kw",
                completion="FAIL",
                metadata={"expected_keyword": "PASS"},
                expect_passed=False,
                exact_reward=0.0,
            ),
        ),
    )

    def _ver_sampler(_name: str | None) -> _StubSamplingClient:
        ok_toks = tuple(tok.encode("PASS<|im_end|>"))
        no_toks = tuple(tok.encode("FAIL<|im_end|>"))
        return _StubSamplingClient(
            completion_fn=lambda _p, idx, _sp: FallbackSampledSequence(
                tokens=ok_toks if idx % 2 == 0 else no_toks,
                logprobs=tuple(-0.2 for _ in (ok_toks if idx % 2 == 0 else no_toks)),
                stop_reason="stop",
            )
        )

    ver_args = rl_verifier.build_parser().parse_args(
        [
            "--tasks-jsonl",
            str(ver_tasks),
            "--steps",
            "1",
            "--batch-tasks",
            "1",
            "--group-size",
            "2",
        ]
    )
    ver_hist = rl_verifier.run_recipe(
        ver_args,
        training_client=_StubTrainingClient(sampler_factory=_ver_sampler),
        reward_backend=ver_backend,
        tokenizer=tok,
    )
    ver_backend.close()
    assert len(ver_hist) == 1 and ver_hist[0].mean_reward == pytest.approx(0.5)

    # build_verifier_backend validation: backend-specific default timeouts (120s HTTP, 600s spool, 300s Propagator)
    http_backend = rl_verifier.build_verifier_backend(
        rl_verifier.build_parser().parse_args(
            ["--tasks-jsonl", str(ver_tasks), "--reward-url", "http://127.0.0.1:8787"]
        )
    )
    assert hasattr(http_backend, "score_batch")
    assert http_backend.config.timeout_seconds == 120.0
    spool_backend = rl_verifier.build_verifier_backend(
        rl_verifier.build_parser().parse_args(
            ["--tasks-jsonl", str(ver_tasks), "--spool-dir", str(tmp_path / "spool")]
        )
    )
    assert hasattr(spool_backend, "score_batch")
    assert spool_backend.timeout_seconds == 600.0
    with pytest.raises(ValueError, match="Specify one verifier backend"):
        rl_verifier.build_verifier_backend(ver_args)

    # Propagator container verifier wiring via mocked nlop.propagator module
    import types

    captured_prop: dict[str, Any] = {}

    class _MockPropClient:
        def __init__(self, base_url: str | None = None) -> None:
            captured_prop["base_url"] = base_url

    class _MockPropRewardConfig:
        def __init__(self, **kwargs: Any) -> None:
            captured_prop["config"] = kwargs

    class _MockPropRewardBackend:
        def __init__(self, client: Any, config: Any) -> None:
            captured_prop["client"] = client
            captured_prop["cfg_obj"] = config

        def score_batch(self, items: Any, **_kwargs: Any) -> Any:
            return items

    fake_prop = types.SimpleNamespace(
        PropagatorClient=_MockPropClient,
        PropagatorRewardConfig=_MockPropRewardConfig,
        PropagatorRewardBackend=_MockPropRewardBackend,
    )
    old_prop = sys.modules.get("nlop.propagator")
    sys.modules["nlop.propagator"] = fake_prop  # type: ignore[assignment]
    try:
        prop_args = rl_verifier.build_parser().parse_args(
            [
                "--tasks-jsonl",
                str(ver_tasks),
                "--verifier-image",
                "python-sci-cpu",
                "--verifier-cmd",
                "python -m my_verifier --strict",
                "--verifier-propagator-url",
                "http://127.0.0.1:9000",
            ]
        )
        prop_backend = rl_verifier.build_verifier_backend(prop_args)
        assert isinstance(prop_backend, _MockPropRewardBackend)
        assert captured_prop["base_url"] == "http://127.0.0.1:9000"
        assert captured_prop["config"]["image"] == "python-sci-cpu"
        assert captured_prop["config"]["command"] == ("python", "-m", "my_verifier", "--strict")
        assert captured_prop["config"]["timeout_s"] == 300.0

        # Also works with --propagator-image + --verifier-cmd
        prop_args2 = rl_verifier.build_parser().parse_args(
            [
                "--tasks-jsonl",
                str(ver_tasks),
                "--propagator-image",
                "lean-verifier",
                "--verifier-cmd",
                "lean --check",
            ]
        )
        prop_backend2 = rl_verifier.build_verifier_backend(prop_args2)
        assert isinstance(prop_backend2, _MockPropRewardBackend)
        assert captured_prop["config"]["image"] == "lean-verifier"
        assert captured_prop["config"]["command"] == ("lean", "--check")
    finally:
        if old_prop is None:
            sys.modules.pop("nlop.propagator", None)
        else:
            sys.modules["nlop.propagator"] = old_prop

    # 5. dpo_basic
    dpo_args = dpo_basic.build_parser().parse_args(
        ["--epochs", "1", "--batch-size", "2", "--beta", "0.15"]
    )
    dpo_hist = dpo_basic.run_recipe(
        dpo_args,
        training_client=_StubTrainingClient(),
        tokenizer=tok,
    )
    assert len(dpo_hist) == 2

    # 6. distill_basic
    teacher = _StubSamplingClient(
        completion_fn=lambda _p, _i, _sp: FallbackSampledSequence(tokens=(65,), logprobs=(-0.2,)),
        logprob_fn=lambda ints: [None] + [-0.3] * (len(ints) - 1),
    )
    distill_args = distill_basic.build_parser().parse_args(
        ["--steps", "1", "--batch-size", "2", "--group-size", "2"]
    )
    distill_hist = distill_basic.run_recipe(
        distill_args,
        student_training_client=_StubTrainingClient(),
        teacher_sampling_client=teacher,
        tokenizer=tok,
    )
    assert len(distill_hist) == 1 and distill_hist[0].num_datums == 4
