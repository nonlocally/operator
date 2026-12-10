"""Live end-to-end UDS integration tests: ``nlop.cookbook`` -> ``OperatorServiceServer``.

Drives real ``nlop.service.ServiceClient(uds_path=...)`` against a live ``0600``
Unix Domain Socket ``OperatorServiceServer(engine=ReferenceCPUEngine(...))`` across
SFT, RL (with ``RewardBackendGroupBuilder`` + R3 replay + fail-closed fault check),
DPO, on-policy distillation, and runnable cookbook recipes.
"""

from __future__ import annotations

import contextlib
import json
import math
import stat
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from nlop.cookbook._protocols import (
    make_adam_params,
    make_datum,
    make_model_input,
    make_sampling_params,
    make_tensor_data,
)
from nlop.cookbook.completers import ServiceMessageCompleter
from nlop.cookbook.env import ListRLDataset, RewardBackendGroupBuilder
from nlop.cookbook.preference import (
    DistillationConfig,
    DPOConfig,
    PreferencePair,
    run_dpo_loop,
    run_on_policy_distillation_loop,
)
from nlop.cookbook.recipes import distill_basic, dpo_basic, sl_basic
from nlop.cookbook.renderers import (
    ByteLevelReferenceTokenizer,
    ChatMLRenderer,
    Message,
    RoleColonRenderer,
    TrainOnWhat,
    datum_from_tokens_weights,
)
from nlop.cookbook.rl_loop import RLConfig, run_rl_loop
from nlop.cookbook.supervised import SupervisedConfig, run_supervised_loop
from nlop.rewards.client import InProcessRewardBackend
from nlop.rewards.protocol import (
    ControlProbe,
    RewardCandidate,
    RewardCandidateResult,
    RewardMeasurementFault,
)
from nlop.service.client import ServiceClient
from nlop.service.engine_base import ReferenceCPUEngine
from nlop.service.server import OperatorServiceServer
from nlop.service.types import (
    AdamParams,
    Datum,
    LoraConfig,
    ModelInput,
    SamplingParams,
    TensorData,
)


@contextlib.contextmanager
def _live_uds_service(
    tmp_path: Path,
    *,
    vocab_size: int = 64,
    hidden_dim: int = 8,
    num_experts: int = 4,
    top_k_experts: int = 2,
) -> Iterator[tuple[OperatorServiceServer, Path, ServiceClient]]:
    """Launch ``OperatorServiceServer(ReferenceCPUEngine)`` on a short ``0600`` UDS path."""
    ckpt_dir = tmp_path / "service_ckpts"
    engine = ReferenceCPUEngine(
        vocab_size=vocab_size,
        hidden_dim=hidden_dim,
        num_experts=num_experts,
        top_k_experts=top_k_experts,
    )
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="nlop-cb-") as short_dir:
        uds_path = Path(short_dir) / "sock" / "svc.sock"
        with OperatorServiceServer(
            engine=engine,
            checkpoint_dir=ckpt_dir,
            uds_path=uds_path,
        ) as srv:
            assert stat.S_IMODE(uds_path.parent.stat().st_mode) == 0o700
            assert stat.S_IMODE(uds_path.stat().st_mode) == 0o600
            with ServiceClient(uds_path=uds_path) as client:
                yield srv, uds_path, client


def test_cookbook_binds_directly_to_real_service_types():
    mi = make_model_input([1, 2, 3])
    td_i = make_tensor_data([2, 3, 4], dtype="int64")
    td_f = make_tensor_data([0.0, 1.0, 1.0], dtype="float32")
    datum = make_datum(mi, {"target_tokens": td_i, "weights": td_f})
    adam = make_adam_params(learning_rate=1e-3)
    sp = make_sampling_params(max_tokens=16, stop=("<|im_end|>",))

    assert isinstance(mi, ModelInput)
    assert isinstance(td_i, TensorData)
    assert isinstance(td_f, TensorData)
    assert isinstance(datum, Datum)
    assert isinstance(adam, AdamParams)
    assert isinstance(sp, SamplingParams)

    shifted = datum_from_tokens_weights([10, 20, 30], [0.0, 1.0, 1.0])
    assert isinstance(shifted, Datum)
    assert isinstance(shifted.model_input, ModelInput)
    assert isinstance(shifted.loss_fn_inputs["target_tokens"], TensorData)
    assert isinstance(shifted.loss_fn_inputs["weights"], TensorData)

    tok = ByteLevelReferenceTokenizer()
    for renderer in (ChatMLRenderer(tok), RoleColonRenderer(tok)):
        d = renderer.build_supervised_datum([Message("user", "hi"), Message("assistant", "ok")])
        assert isinstance(d, Datum)
        # Renderer stop sequences must satisfy real SamplingParams validation.
        valid_sp = make_sampling_params(
            max_tokens=8,
            stop=renderer.get_stop_sequences(),
            stop_token_ids=renderer.get_stop_token_ids(),
        )
        assert isinstance(valid_sp, SamplingParams)


def test_e2e_uds_supervised_loop_loss_decreases_and_checkpoints(tmp_path: Path):
    tok = ByteLevelReferenceTokenizer()
    renderer = ChatMLRenderer(tok)
    log_dir = tmp_path / "sft_uds_logs"

    train_rows = [
        {"prompt": "2+2", "target": "4"},
        {"prompt": "3+3", "target": "6"},
        {"prompt": "4+4", "target": "8"},
        {"prompt": "5+5", "target": "10"},
    ]
    eval_rows = [
        {"prompt": "2+2", "target": "4"},
        {"prompt": "3+3", "target": "6"},
    ]

    with _live_uds_service(tmp_path, vocab_size=tok.vocab_size, hidden_dim=8) as (
        _srv,
        _uds_path,
        service_client,
    ):
        with service_client.create_lora_training_client(
            base_model="reference-small",
            lora_config=LoraConfig(rank=4, alpha=16.0, dropout=0.0, seed=11),
        ) as training_client:
            history = run_supervised_loop(
                training_client,
                train_rows,
                renderer,
                SupervisedConfig(
                    learning_rate=5e-2,
                    min_learning_rate=1e-2,
                    epochs=4,
                    batch_size=2,
                    train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE,
                    eval_every=4,
                    save_every=4,
                    publish_every=8,
                    log_dir=log_dir,
                    seed=7,
                ),
                eval_dataset=eval_rows,
            )

            assert len(history) == 8
            assert history[-1].loss < history[0].loss
            assert history[3].eval_loss is not None and history[7].eval_loss is not None
            assert history[7].eval_loss < history[3].eval_loss
            assert history[3].checkpoint_uri is not None
            assert history[3].checkpoint_uri.startswith("nlop://checkpoints/state/")
            assert history[7].sampler_weights_uri is not None
            assert history[7].sampler_weights_uri.startswith("nlop://checkpoints/sampler_weights/")

            # Verify checkpoints are registered in RestClient
            rest = service_client.create_rest_client()
            all_ckpts = rest.list_checkpoints().result()
            uris = {c.uri for c in all_ckpts}
            assert history[3].checkpoint_uri in uris
            assert history[7].sampler_weights_uri in uris

            # Verify ServiceMessageCompleter works against the exported sampler over UDS
            with service_client.create_sampling_client(
                base_model="reference-small",
                checkpoint_uri=history[7].sampler_weights_uri,
            ) as sampler:
                completer = ServiceMessageCompleter(
                    sampler,
                    renderer,
                    make_sampling_params(max_tokens=6, temperature=0.0),
                )
                reply = completer([Message("user", "2+2")])
                assert reply.role == "assistant"
                assert isinstance(reply.content, str)

    lines = [
        json.loads(line)
        for line in (log_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(lines) == 8


def test_e2e_uds_rl_loop_with_reward_backend_group_builder_and_r3(tmp_path: Path):
    tok = ByteLevelReferenceTokenizer()
    renderer = ChatMLRenderer(tok)
    log_dir = tmp_path / "rl_uds_logs"

    # Deterministic byte-parity verifier over decoded completions so random CPU rollouts
    # reliably exhibit non-zero reward variance across a group of 6 samples.
    def _byte_parity_scorer(cand: RewardCandidate) -> RewardCandidateResult:
        raw = cand.completion.encode("utf-8", errors="ignore")
        parity = (sum(raw) % 2) == 0 if raw else False
        return RewardCandidateResult(
            candidate_id=cand.candidate_id,
            reward=1.0 if parity else 0.0,
            passed=parity,
            status="ok" if parity else "odd_sum",
            metrics={"byte_len": float(len(raw))},
        )

    controls = (
        ControlProbe(
            name="even_probe",
            completion="B",  # ord('B') = 66 (even)
            expect_passed=True,
            exact_reward=1.0,
            expected_status="ok",
        ),
        ControlProbe(
            name="odd_probe",
            completion="A",  # ord('A') = 65 (odd)
            expect_passed=False,
            exact_reward=0.0,
            expected_status="odd_sum",
        ),
    )

    with (
        InProcessRewardBackend(_byte_parity_scorer, controls=controls, evaluator_name="uds-parity")
        as reward_backend,
        _live_uds_service(
            tmp_path,
            vocab_size=tok.vocab_size,
            hidden_dim=8,
            num_experts=4,
            top_k_experts=2,
        ) as (_srv, _uds_path, service_client),
    ):
        builders = [
            RewardBackendGroupBuilder(
                backend=reward_backend,
                renderer=renderer,
                prompt_messages=f"Generate token sequence {i}",
                group_size=6,
                task_id=f"parity_{i}",
            )
            for i in range(2)
        ]
        dataset = ListRLDataset(builders, batch_size=2, shuffle=False)

        with service_client.create_lora_training_client(
            base_model="reference-moe",
            lora_config=LoraConfig(rank=4, alpha=8.0, dropout=0.0, r3_mode="replay", seed=21),
            r3_mode="replay",
        ) as training_client:
            history = run_rl_loop(
                training_client,
                dataset,
                RLConfig(
                    loss_fn="dr_grpo",
                    advantage_mode="dr_grpo",
                    group_size=6,
                    num_steps=2,
                    learning_rate=2e-2,
                    max_tokens=6,
                    temperature=1.0,
                    kl_coef=0.01,
                    tis_cap=2.0,
                    r3_mode="replay",
                    save_every=2,
                    log_dir=log_dir,
                    seed=101,
                ),
            )
            assert len(history) == 2
            assert all(m.optimizer_stepped for m in history)
            for m in history:
                assert m.loss is not None and math.isfinite(m.loss)
                assert m.extra_metrics.get("r3_replay_applied") == 1.0
                assert m.extra_metrics.get("r3_expert_match_rate", 0.0) > 0.0
            # Step 0 equals frozen ref (KL ~ 0); after step 0 updates weights, step 1 MUST have
            # strictly positive K3 KL against the frozen step-0 reference policy!
            assert history[0].extra_metrics.get("kl_penalty", -1.0) == pytest.approx(0.0, abs=1e-9)
            assert history[1].extra_metrics.get("kl_penalty", 0.0) > 0.0
            assert history[-1].checkpoint_uri is not None

            # Verify fail-closed RewardMeasurementFault leaves server step completely unchanged
            step_before = training_client.next_seq

            class _FaultingRewardBackend:
                def score_batch(self, items, **_kwargs):
                    del items
                    raise RewardMeasurementFault("transport", "simulated verifier outage")

            fault_builder = RewardBackendGroupBuilder(
                backend=_FaultingRewardBackend(),
                renderer=renderer,
                prompt_messages="Fault test",
                group_size=2,
                task_id="fault_0",
            )
            with pytest.raises(RewardMeasurementFault, match="simulated verifier outage"):
                run_rl_loop(
                    training_client,
                    ListRLDataset([fault_builder], batch_size=1),
                    RLConfig(
                        loss_fn="dr_grpo",
                        group_size=2,
                        num_steps=1,
                        max_tokens=4,
                        max_consecutive_faults=1,
                    ),
                )
            # Only the sampler export incremented seq by 1; NO forward_backward or optim_step ran!
            assert training_client.next_seq == step_before + 1


def test_e2e_uds_dpo_loop_with_frozen_reference_logprobs(tmp_path: Path):
    tok = ByteLevelReferenceTokenizer()
    renderer = ChatMLRenderer(tok)
    log_dir = tmp_path / "dpo_uds_logs"

    pairs = [
        PreferencePair.from_raw({"id": "p1", "prompt": "2+2?", "chosen": "4", "rejected": "99"}),
        PreferencePair.from_raw({"id": "p2", "prompt": "3+3?", "chosen": "6", "rejected": "77"}),
    ]

    with _live_uds_service(tmp_path, vocab_size=tok.vocab_size, hidden_dim=8) as (
        _srv,
        _uds_path,
        service_client,
    ):
        with service_client.create_lora_training_client(
            base_model="reference-small",
            lora_config=LoraConfig(rank=4, alpha=16.0, dropout=0.0, seed=31),
        ) as training_client:
            history = run_dpo_loop(
                training_client,
                pairs,
                renderer,
                DPOConfig(
                    beta=0.2,
                    learning_rate=5e-2,
                    epochs=4,
                    batch_size=2,
                    save_every=4,
                    log_dir=log_dir,
                    shuffle=False,
                ),
            )
            assert len(history) == 4
            assert history[-1].loss < history[0].loss
            assert history[-1].extra_metrics.get("reward_margin", 0.0) > 0.0
            assert history[-1].extra_metrics.get("dpo_accuracy", 0.0) == 1.0
            assert history[-1].checkpoint_uri is not None


def test_e2e_uds_on_policy_distillation_loop(tmp_path: Path):
    tok = ByteLevelReferenceTokenizer()
    renderer = ChatMLRenderer(tok)
    log_dir = tmp_path / "distill_uds_logs"

    prompts = ["Summarize binary search", "Explain hash tables"]

    with _live_uds_service(tmp_path, vocab_size=tok.vocab_size, hidden_dim=8) as (
        _srv,
        _uds_path,
        service_client,
    ):
        with (
            service_client.create_lora_training_client(
                base_model="student-ref",
                lora_config=LoraConfig(rank=4, alpha=8.0, dropout=0.0, seed=41),
            ) as student_client,
            service_client.create_sampling_client(base_model="teacher-ref") as teacher_client,
        ):
            history = run_on_policy_distillation_loop(
                student_client,
                teacher_client,
                prompts,
                renderer,
                DistillationConfig(
                    learning_rate=1e-2,
                    num_steps=2,
                    batch_size=2,
                    group_size=2,
                    max_tokens=6,
                    temperature=1.0,
                    kl_penalty_coef=1.0,
                    advantage_clip=5.0,
                    save_every=2,
                    log_dir=log_dir,
                    seed=55,
                ),
            )
            assert len(history) == 2
            assert all(m.num_datums == 4 for m in history)
            assert all(m.loss is not None and math.isfinite(m.loss) for m in history)
            assert all(math.isfinite(m.mean_reverse_kl) for m in history)
            assert history[-1].checkpoint_uri is not None


def test_e2e_uds_recipes_run_live_without_mocks(tmp_path: Path):
    tok = ByteLevelReferenceTokenizer()
    with _live_uds_service(tmp_path, vocab_size=tok.vocab_size, hidden_dim=8) as (
        _srv,
        uds_path,
        _client,
    ):
        sl_args = sl_basic.build_parser().parse_args(
            [
                "--uds-path",
                str(uds_path),
                "--base-model",
                "reference-small",
                "--lora-rank",
                "4",
                "--lora-alpha",
                "8",
                "--max-steps",
                "2",
                "--batch-size",
                "2",
                "--lr",
                "0.05",
                "--output-dir",
                str(tmp_path / "recipe_sl"),
            ]
        )
        sl_hist = sl_basic.run_recipe(sl_args)
        assert len(sl_hist) == 2 and math.isfinite(sl_hist[-1].loss)

        dpo_args = dpo_basic.build_parser().parse_args(
            [
                "--uds-path",
                str(uds_path),
                "--base-model",
                "reference-small",
                "--lora-rank",
                "4",
                "--lora-alpha",
                "8",
                "--epochs",
                "1",
                "--max-steps",
                "1",
                "--batch-size",
                "2",
                "--lr",
                "0.05",
            ]
        )
        dpo_hist = dpo_basic.run_recipe(dpo_args)
        assert len(dpo_hist) == 1 and math.isfinite(dpo_hist[0].loss)

        distill_args = distill_basic.build_parser().parse_args(
            [
                "--uds-path",
                str(uds_path),
                "--base-model",
                "student-ref",
                "--teacher-model",
                "teacher-ref",
                "--lora-rank",
                "4",
                "--lora-alpha",
                "8",
                "--steps",
                "1",
                "--batch-size",
                "2",
                "--group-size",
                "2",
                "--max-tokens",
                "4",
            ]
        )
        distill_hist = distill_basic.run_recipe(distill_args)
        assert len(distill_hist) == 1 and distill_hist[0].num_datums == 4

    # Also verify --in-process-reference works end-to-end with zero external server
    inproc_args = sl_basic.build_parser().parse_args(
        [
            "--in-process-reference",
            "--lora-rank",
            "4",
            "--max-steps",
            "2",
            "--batch-size",
            "2",
        ]
    )
    inproc_hist = sl_basic.run_recipe(inproc_args)
    assert len(inproc_hist) == 2 and all(m.learning_rate > 0.0 for m in inproc_hist)

    # Non-reference tokenizer with --in-process-reference must fail cleanly
    from nlop.cookbook.recipes._common import open_service_client

    bad_inproc_args = sl_basic.build_parser().parse_args(
        ["--in-process-reference", "--tokenizer", "some-external-hf-model"]
    )
    with pytest.raises(ValueError, match="does not support external tokenizer"):
        with open_service_client(bad_inproc_args):
            pass

    # HF-like tokenizer where len(tok) > tok.vocab_size uses max(vocab_size, len(tok))
    class _ExtendedVocabTokenizer:
        vocab_size = 256

        def __len__(self) -> int:
            return 280

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return [279] + list(text.encode("utf-8"))

        def decode(self, ids) -> str:
            return bytes(i for i in ids if 0 <= i < 256).decode("utf-8", errors="replace")

    with open_service_client(inproc_args, tokenizer=_ExtendedVocabTokenizer()) as sc:
        caps = sc.get_server_capabilities()
        assert caps.extra["vocab_size"] == 280
