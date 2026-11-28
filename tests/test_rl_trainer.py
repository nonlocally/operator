"""Prompt-only and causal policy-update contracts; never allocate a GPU."""

from __future__ import annotations

import copy
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from nlop.rewards import RewardBatchResult, RewardCandidateResult
from nlop.rl_lora import train

PIN = "0123456789abcdef0123456789abcdef01234567"
EVAL_SHA_A = "a" * 64
EVAL_SHA_B = "b" * 64


def cli(tmp_path):
    return [
        "--model",
        "example/model",
        "--revision",
        PIN,
        "--run-name",
        "test",
        "--output-dir",
        str(tmp_path / "output"),
        "--data-dir",
        str(tmp_path),
    ]


def test_import_and_help_require_no_training_stack():
    code = """
import sys
from nlop.rl_lora import train
forbidden = {'torch', 'transformers', 'peft', 'wandb', 'PIL', 'numpy', 'safetensors'}
assert not forbidden & sys.modules.keys(), sys.modules.keys() & forbidden
try:
    train.main(['--help'])
except SystemExit as error:
    assert error.code == 0
assert not forbidden & sys.modules.keys(), sys.modules.keys() & forbidden
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).parents[1] / "src"))
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "extra",
    [
        ["--revision", "main"],
        ["--group-size", "1"],
        ["--steps", "0"],
        ["--stop-after", "0"],
        ["--lr", "nan"],
        ["--clip-epsilon", "inf"],
        ["--max-new-tokens", "8192"],
        ["--seed", "-1"],
        ["--expected-evaluator-identity", "not-sha256"],
    ],
)
def test_cli_rejects_unbounded_or_unpinned_arguments(tmp_path, extra):
    with pytest.raises(SystemExit):
        train.arguments(cli(tmp_path) + extra)


def test_cli_total_steps_and_additional_stop_have_distinct_meanings_and_optional_wandb(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("WANDB_ENTITY", raising=False)
    defaults = train.arguments(cli(tmp_path))
    assert defaults.wandb_entity is None
    assert defaults.wandb_project is None
    assert defaults.reward_backend == "http"
    assert defaults.reward_url == "http://127.0.0.1:8787"
    assert defaults.spool_dir is None

    args = train.arguments(
        cli(tmp_path)
        + [
            "--steps",
            "4",
            "--stop-after",
            "1",
            "--resume",
            "/own/checkpoint",
            "--entity",
            "test-entity",
            "--project",
            "test-project",
            "--reward-backend",
            "spool",
        ]
    )
    assert (args.steps, args.stop_after, args.resume) == (4, 1, Path("/own/checkpoint"))
    assert args.group_size == 4
    assert args.wandb_entity == "test-entity"
    assert args.wandb_project == "test-project"
    assert args.reward_backend == "spool"
    assert args.spool_dir == tmp_path / "output"


def test_precision_is_explicit_and_defaults_to_bf16(tmp_path):
    assert train.arguments(cli(tmp_path)).precision == "bf16"
    assert train.arguments(cli(tmp_path) + ["--precision", "fp32"]).precision == "fp32"
    with pytest.raises(SystemExit):
        train.arguments(cli(tmp_path) + ["--precision", "auto"])


def test_precision_dtype_maps_to_full_float32_without_input_downcast(torch_actor):
    torch, _, _ = torch_actor
    assert train.precision_dtype("fp32") == torch.float32
    assert train.precision_dtype("bf16") == torch.bfloat16
    # The shared transfer helper supplies a device only, preserving each dtype.
    from nlop.sft_lora.train import cuda_batch

    class Transfer:
        def to(self, *args, **kwargs):
            assert args == ("cuda:0",) and kwargs == {}
            return "same dtype"

    assert cuda_batch({"pixel_values": Transfer()}) == {"pixel_values": "same dtype"}


def write_rows(root, rows):
    (root / "train.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n")


def row(identifier="one", split="train", prompt="Describe shape", **extra):
    return dict(id=identifier, split=split, prompt=prompt, **extra)


def test_train_only_is_valid_and_validation_is_separate(tmp_path):
    write_rows(tmp_path, [row()])
    training, validation, digest = train.load_rows(tmp_path, False)
    assert len(training) == 1 and validation == [] and len(digest) == 64
    write_rows(tmp_path, [row(), row("two", "validation", "Other shape")])
    training, validation, _ = train.load_rows(tmp_path, False)
    assert [item["id"] for item in training] == ["one"]
    assert [item["id"] for item in validation] == ["two"]


@pytest.mark.parametrize(
    "extra",
    [
        {"target": "gold program"},
        {"labels": [1]},
        {"answer": "gold"},
        {"completion": "seed"},
        {"split": "test"},
        {"split": "heldout"},
    ],
)
def test_supervised_targets_and_final_test_data_rejected(tmp_path, extra):
    write_rows(tmp_path, [row(**extra)])
    with pytest.raises(ValueError):
        train.load_rows(tmp_path, False)


def test_image_bytes_affect_identity_and_cannot_cross_splits(tmp_path):
    (tmp_path / "a.png").write_bytes(b"image-a")
    (tmp_path / "b.png").write_bytes(b"image-b")
    write_rows(tmp_path, [row(image="a.png"), row("two", "validation", image="b.png")])
    _, _, original = train.load_rows(tmp_path, True)
    (tmp_path / "b.png").write_bytes(b"image-c")
    _, _, changed = train.load_rows(tmp_path, True)
    assert original != changed
    (tmp_path / "b.png").write_bytes(b"image-a")
    with pytest.raises(ValueError, match="same model input"):
        train.load_rows(tmp_path, True)


def test_image_cannot_escape_dataset(tmp_path):
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"image")
    data = tmp_path / "data"
    data.mkdir()
    (data / "link.png").symlink_to(outside)
    write_rows(data, [row(image="link.png")])
    with pytest.raises(ValueError, match="escapes"):
        train.load_rows(data, True)


def test_eos_is_trained_and_truncation_is_explicit():
    ended = train.completion_accounting([5, 6, 0], [0, 9], 10)
    assert ended["token_ids"] == [5, 6, 0]
    assert ended["completion_mask"] == [1, 1, 1]
    assert ended["eos_observed"] and not ended["truncated"]
    truncated = train.completion_accounting([5, 6, 7], [0], 3)
    assert truncated["truncated"] and not truncated["eos_observed"]


@pytest.mark.parametrize("tokens,limit", [([], 3), ([1, 2, 3, 4], 3), ([1, 0, 2], 3), ([1, 2], 3)])
def test_unaccounted_sampler_stopping_is_rejected(tokens, limit):
    with pytest.raises(ValueError):
        train.completion_accounting(tokens, [0], limit)


def test_parity_gate_reports_maximum_and_mean_without_replacing_old_policy():
    old = [-1.0, -2.0]
    before = list(old)
    diagnostics = train.parity_diagnostics(old, [-1.02, -2.0], 0.03, 0.02)
    assert diagnostics["passed"] and diagnostics["max_abs_error"] == pytest.approx(0.02)
    assert diagnostics["mean_abs_error"] == pytest.approx(0.01)
    assert not train.parity_diagnostics(old, [-1.2, -2.0], 0.03, 0.02)["passed"]
    assert old == before
    with pytest.raises(ValueError):
        train.parity_diagnostics(old, [math.nan, -2.0], 0.03, 0.02)


def _batch_result(
    results: tuple[RewardCandidateResult, ...],
    *,
    evaluator_identity: str = EVAL_SHA_A,
) -> RewardBatchResult:
    return RewardBatchResult(
        request_id="req-1",
        request_sha256="c" * 64,
        results=results,
        controls_passed=True,
        evaluator_identity=evaluator_identity,
        provenance={"evaluator_identity": evaluator_identity},
    )


def test_evaluator_identity_binds_once_and_rejects_resume_drift():
    # nlop.rewards.RewardBatchResult with 64-hex SHA-256 evaluator_identity
    identity = {"evaluator_identity": None}
    batch_a = _batch_result(
        (RewardCandidateResult(candidate_id="a", reward=1.0, passed=True),),
        evaluator_identity=EVAL_SHA_A,
    )
    train.bind_evaluator_identity(identity, batch_a)
    assert identity["evaluator_identity"] == EVAL_SHA_A
    train.bind_evaluator_identity(identity, batch_a)
    batch_b = _batch_result(
        (RewardCandidateResult(candidate_id="a", reward=1.0, passed=True),),
        evaluator_identity=EVAL_SHA_B,
    )
    with pytest.raises(ValueError, match="changed"):
        train.bind_evaluator_identity(identity, batch_b)

    # Non-64-hex string evaluator_identity is rejected
    with pytest.raises(ValueError, match="64-hex"):
        train.bind_evaluator_identity(
            {"evaluator_identity": None},
            {"provenance": {"evaluator_identity": "short-id"}},
        )

    # Dict fixture compatibility
    dict_identity = {"evaluator_identity": None}
    response = {"provenance": {"evaluator_identity": {"source": "a", "policy": "fixed"}}}
    train.bind_evaluator_identity(dict_identity, response)
    train.bind_evaluator_identity(dict_identity, copy.deepcopy(response))
    response["provenance"]["evaluator_identity"]["source"] = "changed"
    with pytest.raises(ValueError, match="changed"):
        train.bind_evaluator_identity(dict_identity, response)
    assert dict_identity["evaluator_identity"]["source"] == "a"
    with pytest.raises(ValueError, match="lacks"):
        train.bind_evaluator_identity({}, {"provenance": {}})


@pytest.mark.parametrize("value", [True, "0.5", math.nan, math.inf, None])
def test_reward_validation_rejects_nonfinite_or_nonnumeric_values(value):
    with pytest.raises(ValueError):
        train.response_rewards({"candidates": [{"candidate_id": "a", "reward": value}]}, ["a"])
    with pytest.raises(ValueError):
        train.response_rewards({"results": [{"candidate_id": "a", "reward": value}]}, ["a"])


def test_rewards_must_correspond_to_exact_ordered_sample_ids():
    batch = _batch_result(
        (
            RewardCandidateResult(candidate_id="b", reward=0.0, passed=False),
            RewardCandidateResult(candidate_id="a", reward=1.0, passed=True),
        )
    )
    with pytest.raises(ValueError):
        train.response_rewards(batch, ["a", "b"])
    assert train.response_rewards(batch, ["b", "a"]) == [0.0, 1.0]

    response = {
        "candidates": [{"candidate_id": "b", "reward": 0}, {"candidate_id": "a", "reward": 1}]
    }
    with pytest.raises(ValueError):
        train.response_rewards(response, ["a", "b"])
    assert train.response_rewards(response, ["b", "a"]) == [0.0, 1.0]


def test_cursor_resume_replays_exact_remaining_task_order():
    state = {
        "step": 0,
        "policy_version": 0,
        "optimizer_steps": 0,
        "order": [2, 0, 1],
        "cursor": 0,
        "epoch": 0,
    }
    assert train.next_task(state, 3, 42) == 2
    resumed = json.loads(json.dumps(state))
    uninterrupted = [train.next_task(state, 3, 42) for _ in range(8)]
    assert [train.next_task(resumed, 3, 42) for _ in range(8)] == uninterrupted
    train.validate_state(resumed, 3, 2)
    resumed["policy_version"] = 1
    with pytest.raises(ValueError, match="counters"):
        train.validate_state(resumed, 3, 2)


def test_output_guard_allows_worker_evidence_but_rejects_previous_rl(tmp_path):
    (tmp_path / "gpus.csv").write_text("GPU preflight")
    train.prepare_output(tmp_path)
    with pytest.raises(FileExistsError):
        train.prepare_output(tmp_path)


@pytest.fixture
def torch_actor(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(train, "cuda_batch", lambda batch: batch)

    class Actor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table = torch.nn.Parameter(
                torch.arange(49, dtype=torch.float32).reshape(7, 7) / 50
            )

        def forward(self, input_ids, attention_mask, *, use_cache):
            assert use_cache is False
            assert input_ids.shape == attention_mask.shape
            return SimpleNamespace(logits=self.table[input_ids])

        def generate(self, input_ids, attention_mask, *, generation_config):
            assert not self.training
            tokens = [3, 4, 0]
            contexts = [int(input_ids[0, -1]), 3, 4]
            return SimpleNamespace(
                sequences=torch.cat((input_ids, torch.tensor([tokens])), dim=1),
                scores=tuple(self.table[context][None, :] for context in contexts),
            )

    prompt = {
        "id": "one",
        "tokens": 2,
        "batch": {
            "input_ids": torch.tensor([[1, 2]]),
            "attention_mask": torch.ones((1, 2), dtype=torch.long),
        },
    }
    return torch, Actor(), prompt


def test_replay_aligns_each_action_to_previous_token_and_includes_eos(torch_actor):
    torch, actor, prompt = torch_actor
    logprobs = train.completion_logprobs(actor, prompt, [3, 4, 0])
    expected = (
        actor.table[[2, 3, 4]].log_softmax(-1).gather(-1, torch.tensor([[3], [4], [0]])).squeeze(-1)
    )
    assert torch.equal(logprobs, expected)
    (-logprobs.sum()).backward()
    assert actor.table.grad[1].abs().sum() == 0  # Earlier prompt prediction is never in the loss.
    assert all(actor.table.grad[index].abs().sum() > 0 for index in [2, 3, 4])
    assert prompt["batch"]["input_ids"].tolist() == [[1, 2]]


def test_sample_preserves_actual_tokens_scores_policy_version_and_replay(torch_actor):
    _, actor, prompt = torch_actor
    processor = SimpleNamespace(batch_decode=lambda tokens, **kwargs: [str(tokens[0])])
    config = SimpleNamespace(eos_token_id=0, max_new_tokens=5)
    sampled = train.sample(actor, processor, prompt, config, "candidate-1", 7)
    assert sampled["token_ids"] == [3, 4, 0] and sampled["policy_version"] == 7
    replayed = train.completion_logprobs(actor, prompt, sampled["token_ids"]).detach().tolist()
    assert train.parity_diagnostics(sampled["old_logprobs"], replayed, 1e-8, 1e-8)["passed"]


def make_candidates(actor, prompt):
    return [
        {
            "token_ids": tokens,
            "old_logprobs": train.completion_logprobs(actor, prompt, tokens).detach().tolist(),
        }
        for tokens in ([3, 4, 0], [5, 0])
    ]


def test_real_group_update_changes_parameters_once_and_clears_gradients(torch_actor):
    torch, actor, prompt = torch_actor
    candidates = make_candidates(actor, prompt)
    original = actor.table.detach().clone()
    optimizer = torch.optim.AdamW(actor.parameters(), lr=0.01)
    result = train.update_policy(
        actor, dict(actor.named_parameters()), optimizer, prompt, candidates, [1.0, -1.0], 0.2
    )
    assert not result["discarded"]
    assert result["gradient_norm"] > 0 and result["adapter_delta_l2"] > 0
    assert not torch.equal(original, actor.table)
    assert actor.table.grad is None and not actor.training
    assert optimizer.state[actor.table]["step"].item() == 1


def test_signal_before_optimizer_discards_inflight_gradients_and_update(torch_actor):
    torch, actor, prompt = torch_actor
    original = actor.table.detach().clone()
    candidates = make_candidates(actor, prompt)
    optimizer = torch.optim.AdamW(actor.parameters(), lr=0.01)
    result = train.update_policy(
        actor,
        dict(actor.named_parameters()),
        optimizer,
        prompt,
        candidates,
        [1.0, -1.0],
        0.2,
        should_stop=lambda: True,
    )
    assert result == {"discarded": True}
    assert torch.equal(original, actor.table) and actor.table.grad is None
    assert not optimizer.state


def test_discarded_first_reward_binding_keeps_checkpoint_identity_unbound(tmp_path):
    previous_state = {"step": 0, "cursor": 0, "policy_version": 0}
    previous_identity = {"evaluator_identity": None}
    live_identity = copy.deepcopy(previous_identity)
    response = {"provenance": {"evaluator_identity": EVAL_SHA_A}}
    train.bind_evaluator_identity(live_identity, response)
    record = {"step": 1, "reward_response": response}
    state, identity = train.discard_group(
        previous_state, previous_identity, record, tmp_path / "rollout.json"
    )
    assert state["step"] == 0 and state["cursor"] == 0
    assert identity["evaluator_identity"] is None
    stored = json.loads((tmp_path / "rollout.json").read_text())
    assert stored["status"] == "discarded_on_signal"
    assert stored["reward_response"]["provenance"]["evaluator_identity"] == EVAL_SHA_A


def test_prepared_input_identity_covers_actual_tokens_images_and_template(torch_actor):
    torch, _, prompt = torch_actor
    prompt["rendered_prompt_sha256"] = "rendered-original"
    prompt["batch"]["pixel_values"] = torch.tensor([[1.0, 2.0]], dtype=torch.bfloat16)
    original = train.prepared_input_hash([prompt])
    assert train.prepared_input_hash([copy.deepcopy(prompt)]) == original
    prompt["batch"]["pixel_values"][0, 1] = 3
    assert train.prepared_input_hash([prompt]) != original
    prompt["batch"]["pixel_values"][0, 1] = 2
    prompt["rendered_prompt_sha256"] = "changed-template"
    assert train.prepared_input_hash([prompt]) != original
    prompt["rendered_prompt_sha256"] = "rendered-original"
    prompt["batch"]["input_ids"][0, 1] = 5
    assert train.prepared_input_hash([prompt]) != original


def test_neutral_generation_replaces_actual_base_fallback_without_removed_kwarg():
    transformers = pytest.importorskip("transformers")
    from transformers.generation.utils import GenerationMixin

    hostile = transformers.GenerationConfig(
        eos_token_id=0, pad_token_id=0, top_p=0.3, suppress_tokens=[3], forced_eos_token_id=4
    )
    base = SimpleNamespace(generation_config=hostile)
    model = SimpleNamespace(generation_config=hostile, get_base_model=lambda: base)
    neutral = train.neutral_generation_config(model, transformers.GenerationConfig, 12)
    effective, kwargs = GenerationMixin._prepare_generation_config(base, neutral)
    assert not kwargs
    assert effective.top_k == 0 and effective.top_p == 1.0 and effective.temperature == 1.0
    assert effective.suppress_tokens is None and effective.forced_eos_token_id is None
    assert effective.eos_token_id == 0 and effective.pad_token_id == 0
    assert model.generation_config is base.generation_config is neutral


def test_source_identity_includes_imported_shared_helpers(tmp_path, monkeypatch):
    from nlop.rl_lora import train
    from nlop.sft_lora import train as helpers

    runtime = tmp_path / "runtime"
    runtime.mkdir()
    (runtime / "train.py").write_text("actor version one")
    helper = tmp_path / "helper.py"
    helper.write_text("transfer without casting")
    monkeypatch.setattr(train, "__file__", str(runtime / "train.py"))
    monkeypatch.setattr(helpers, "__file__", str(helper))
    before = train.workflow_source_hash()
    helper.write_text("transfer with changed dtype")
    assert train.workflow_source_hash() != before


def test_validate_resume_precheck_init_adapter_and_drift_rejection(tmp_path):
    from nlop.rl_lora.checkpoint import CheckpointError

    init_sha = "d" * 64
    ds_sha = "e" * 64
    base_argv = cli(tmp_path) + ["--steps", "4", "--resume", str(tmp_path / "ckpt")]
    args = train.arguments(base_argv)

    def _preview(
        *,
        step: int = 1,
        init_adapter_sha256: str | None = init_sha,
        lora_target_preset: str = "init-adapter",
        rank: int = 4,
        alpha: int = 8,
        evaluator_identity: str | None = EVAL_SHA_A,
        **identity_overrides,
    ) -> dict:
        identity = {
            "schema_version": 1,
            "workflow": "rl_lora",
            "model": args.model,
            "revision": args.revision,
            "lr": args.lr,
            "precision": args.precision,
            "seed": args.seed,
            "group_size": args.group_size,
            "max_length": args.max_length,
            "max_new_tokens": args.max_new_tokens,
            "max_image_pixels": args.max_image_pixels,
            "clip_epsilon": args.clip_epsilon,
            "parity_max_error": args.parity_max_error,
            "parity_mean_error": args.parity_mean_error,
            "gradient_checkpointing": args.gradient_checkpointing,
            "reasoning_effort": args.reasoning_effort,
            "dataset_sha256": ds_sha,
            "rank": rank,
            "alpha": alpha,
            "lora_target_preset": lora_target_preset,
            "init_adapter_sha256": init_adapter_sha256,
            "evaluator_identity": evaluator_identity,
        }
        identity.update(identity_overrides)
        return {"state": {"step": step}, "identity": identity}

    # Accepts valid --init-adapter checkpoint even when CLI omits --lora-rank/--lora-targets
    assert train.validate_resume_precheck(_preview(), args, dataset_sha256=ds_sha) == init_sha

    # Rejects malformed init_adapter_sha256 / lora_target_preset combinations
    with pytest.raises(CheckpointError, match="without init_adapter_sha256"):
        train.validate_resume_precheck(
            _preview(init_adapter_sha256=None, lora_target_preset="init-adapter"),
            args,
            dataset_sha256=ds_sha,
        )
    with pytest.raises(CheckpointError, match="invalid init_adapter_sha256"):
        train.validate_resume_precheck(
            _preview(init_adapter_sha256="not-a-sha256", lora_target_preset="init-adapter"),
            args,
            dataset_sha256=ds_sha,
        )
    with pytest.raises(CheckpointError, match="without lora_target_preset"):
        train.validate_resume_precheck(
            _preview(init_adapter_sha256=init_sha, lora_target_preset="qwen-qv"),
            args,
            dataset_sha256=ds_sha,
        )

    # Rejects genuine resume drift
    with pytest.raises(CheckpointError, match="--steps"):
        train.validate_resume_precheck(_preview(step=5), args, dataset_sha256=ds_sha)
    with pytest.raises(CheckpointError, match="training objective"):
        train.validate_resume_precheck(_preview(model="other/model"), args, dataset_sha256=ds_sha)
    with pytest.raises(CheckpointError, match="training objective"):
        train.validate_resume_precheck(_preview(revision="f" * 40), args, dataset_sha256=ds_sha)
    with pytest.raises(CheckpointError, match="training objective"):
        train.validate_resume_precheck(_preview(lr=1e-4), args, dataset_sha256=ds_sha)
    with pytest.raises(CheckpointError, match="training objective"):
        train.validate_resume_precheck(_preview(precision="fp32"), args, dataset_sha256=ds_sha)
    with pytest.raises(CheckpointError, match="training objective"):
        train.validate_resume_precheck(_preview(seed=99), args, dataset_sha256=ds_sha)
    with pytest.raises(CheckpointError, match="training objective"):
        train.validate_resume_precheck(_preview(), args, dataset_sha256="f" * 64)

    args_bad_eval = train.arguments(base_argv + ["--expected-evaluator-identity", EVAL_SHA_B])
    with pytest.raises(ValueError, match="evaluator_identity"):
        train.validate_resume_precheck(_preview(), args_bad_eval, dataset_sha256=ds_sha)

    # Non-init-adapter checkpoint enforces matching rank, alpha, and explicit --lora-targets
    non_init_preview = _preview(
        init_adapter_sha256=None, lora_target_preset="qwen-qv", rank=4, alpha=8
    )
    matching_args = train.arguments(
        base_argv + ["--lora-rank", "4", "--lora-alpha", "8", "--lora-targets", "qwen-qv"]
    )
    assert (
        train.validate_resume_precheck(non_init_preview, matching_args, dataset_sha256=ds_sha)
        is None
    )
    with pytest.raises(CheckpointError, match="training objective"):
        train.validate_resume_precheck(non_init_preview, args, dataset_sha256=ds_sha)
    bad_targets_args = train.arguments(
        base_argv + ["--lora-rank", "4", "--lora-alpha", "8", "--lora-targets", "inkling-qv"]
    )
    with pytest.raises(CheckpointError, match="training objective"):
        train.validate_resume_precheck(non_init_preview, bad_targets_args, dataset_sha256=ds_sha)
