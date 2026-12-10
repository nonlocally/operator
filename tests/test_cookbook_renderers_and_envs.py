"""Pure-stdlib boundary, renderer masking, completer, and RewardBackend env tests."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from examples.code_sandbox.reward_server import CODE_CONTROL_PROBES, CodeSandboxScorer
from examples.math_verifiable.reward_server import MATH_CONTROL_PROBES, MathScorer
from nlop.cookbook._protocols import (
    FallbackSampledSequence,
    FallbackSampleResponse,
    ImmediateFuture,
    make_model_input,
    make_sampling_params,
)
from nlop.cookbook.completers import ServiceMessageCompleter, ServiceTokenCompleter
from nlop.cookbook.env import (
    ListRLDataset,
    RewardBackendGroupBuilder,
    StepResult,
    Trajectory,
    TrajectoryGroup,
    Transition,
)
from nlop.cookbook.renderers import (
    ByteLevelReferenceTokenizer,
    ChatMLRenderer,
    GLM5Renderer,
    InklingRenderer,
    Message,
    Qwen35Renderer,
    RoleColonRenderer,
    TrainOnWhat,
    datum_from_tokens_weights,
    get_renderer,
)
from nlop.inkling import (
    INKLING_END_MESSAGE_TOKEN,
    INKLING_END_SAMPLING_TOKEN,
    INKLING_MODEL_MARKER,
    INKLING_TEXT_MARKER,
    INKLING_THINKING_MARKER,
)
from nlop.rewards.client import InProcessRewardBackend
from nlop.rewards.protocol import (
    RewardBatchResult,
    RewardCandidateResult,
    RewardMeasurementFault,
    RewardSourceError,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"

COOKBOOK_SUBMODULES = (
    "nlop.cookbook",
    "nlop.cookbook._protocols",
    "nlop.cookbook.renderers",
    "nlop.cookbook.completers",
    "nlop.cookbook.env",
    "nlop.cookbook.supervised",
    "nlop.cookbook.rl_loop",
    "nlop.cookbook.preference",
    "nlop.cookbook.recipes",
    "nlop.cookbook.recipes._common",
    "nlop.cookbook.recipes.sl_basic",
    "nlop.cookbook.recipes.rl_math",
    "nlop.cookbook.recipes.rl_code",
    "nlop.cookbook.recipes.rl_verifier",
    "nlop.cookbook.recipes.dpo_basic",
    "nlop.cookbook.recipes.distill_basic",
)


def test_cookbook_pure_stdlib_import_boundary_clean_interpreter():
    probe = (
        "import importlib, sys\n"
        f"for mod_name in {COOKBOOK_SUBMODULES!r}:\n"
        "    importlib.import_module(mod_name)\n"
        "import nlop.cookbook as cb\n"
        "for export_name in cb.__all__:\n"
        "    assert getattr(cb, export_name) is not None, f'Missing export: {export_name}'\n"
        "forbidden = {\n"
        "    'torch', 'transformers', 'peft', 'vllm', 'numpy', 'PIL',\n"
        "    'safetensors', 'wandb', 'scipy', 'pyarrow', 'httpx', 'requests',\n"
        "    'fastapi', 'pydantic',\n"
        "}\n"
        "loaded = forbidden & set(sys.modules)\n"
        "assert not loaded, f'Unexpected heavy imports: {loaded}'\n"
        "print('STDLIB_OK')\n"
    )
    env = {**os.environ, "PYTHONPATH": str(SRC_ROOT)}
    out = subprocess.check_output([sys.executable, "-c", probe], env=env, text=True)
    assert out.strip().endswith("STDLIB_OK")

    isolated_probe = (
        "import importlib, sys\n"
        f"sys.path.insert(0, {str(SRC_ROOT)!r})\n"
        f"for mod_name in {COOKBOOK_SUBMODULES!r}:\n"
        "    importlib.import_module(mod_name)\n"
        "import nlop.cookbook as cb\n"
        "for export_name in cb.__all__:\n"
        "    assert getattr(cb, export_name) is not None\n"
        "assert 'torch' not in sys.modules and 'numpy' not in sys.modules\n"
        "print('ISOLATED_OK')\n"
    )
    iso_out = subprocess.check_output(
        [sys.executable, "-I", "-S", "-c", isolated_probe], text=True
    )
    assert iso_out.strip().endswith("ISOLATED_OK")


def test_byte_level_reference_tokenizer_roundtrip_and_special_tokens():
    tok = ByteLevelReferenceTokenizer()
    assert tok.vocab_size > 256

    im_end_id = tok.token_to_id("<|im_end|>")
    assert im_end_id is not None and im_end_id >= 256
    assert tok.encode("<|im_end|>") == [im_end_id]
    assert tok.id_to_token(im_end_id) == "<|im_end|>"

    sample = "<|im_start|>user\nCompute π ≈ 3.14159! ∑(1..n)<|im_end|>\n<think>\nok\n</think>"
    ids = tok.encode(sample)
    assert im_end_id in ids
    assert tok.decode(ids) == sample

    # Concatenation invariant across special token boundaries
    a = "<|im_start|>user\nhello<|im_end|>\n"
    b = "<|im_start|>assistant\nworld<|im_end|>"
    assert tok.encode(a + b) == tok.encode(a) + tok.encode(b)

    with pytest.raises(ValueError, match="out of vocabulary"):
        tok.decode([999999])


@pytest.mark.parametrize(
    "renderer_name",
    ["chatml", "qwen35", "glm5", "inkling", "role_colon"],
)
def test_all_renderers_prompt_prefix_invariance_and_train_on_what(renderer_name: str):
    tok = ByteLevelReferenceTokenizer()
    renderer = get_renderer(renderer_name, tok)

    messages = [
        Message(role="system", content="You are a concise solver."),
        Message(role="user", content="What is 2 + 2?"),
        Message(role="assistant", content="4", thinking="Add two and two."),
        Message(role="user", content="And 3 * 5?"),
        Message(role="assistant", content="15", thinking="Multiply three by five."),
    ]

    # 1. LAST_ASSISTANT_MESSAGE must preserve exact prompt-prefix invariance.
    prompt_tokens = renderer.build_generation_prompt(messages[:-1])
    sup_tokens, sup_weights = renderer.build_supervised_example(
        messages, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE
    )
    assert len(sup_tokens) == len(sup_weights)
    assert sup_tokens[: len(prompt_tokens)] == prompt_tokens
    assert all(w == 0.0 for w in sup_weights[: len(prompt_tokens)])
    assert len(sup_tokens) > len(prompt_tokens)
    assert all(w == 1.0 for w in sup_weights[len(prompt_tokens) :])

    # Supervised tail decodes and round-trips through parse_response.
    tail_tokens = sup_tokens[len(prompt_tokens) :]
    parsed = renderer.parse_response(tail_tokens)
    assert parsed.role == "assistant"
    assert parsed.content == "15"

    # 2. ALL_ASSISTANT_MESSAGES supervises strictly more tokens than LAST_ASSISTANT_MESSAGE.
    all_asst_tokens, all_asst_weights = renderer.build_supervised_example(
        messages, train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES
    )
    assert len(all_asst_tokens) == len(all_asst_weights)
    assert sum(1 for w in all_asst_weights if w > 0.0) > sum(
        1 for w in sup_weights if w > 0.0
    )
    # System/user text should still have weight 0.0.
    user1_pos = tok.decode(all_asst_tokens).index("What is 2 + 2?")
    assert user1_pos >= 0
    assert any(w == 0.0 for w in all_asst_weights)

    # 3. ALL_TOKENS marks every token trainable.
    all_toks, all_weights = renderer.build_supervised_example(
        messages, train_on_what=TrainOnWhat.ALL_TOKENS
    )
    assert len(all_toks) == len(all_weights) and len(all_toks) > 0
    assert all(w == 1.0 for w in all_weights)

    # 4. ALL_USER_AND_SYSTEM_MESSAGES supervises user + system bodies, zero on assistant.
    us_toks, us_weights = renderer.build_supervised_example(
        messages, train_on_what=TrainOnWhat.ALL_USER_AND_SYSTEM_MESSAGES
    )
    assert sum(1 for w in us_weights if w > 0.0) > 0
    # Final assistant completion tokens must be 0.0.
    assert us_weights[-1] == 0.0

    # 5. Explicit per-message trainable override wins over policy.
    override_msgs = [
        Message(role="user", content="Prompt", trainable=True),
        Message(role="assistant", content="Answer", trainable=False),
    ]
    ov_toks, ov_weights = renderer.build_supervised_example(
        override_msgs, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE
    )
    assert sum(1 for w in ov_weights if w > 0.0) > 0
    assert ov_weights[-1] == 0.0


def test_renderer_aliases_and_unknown_name():
    tok = ByteLevelReferenceTokenizer()
    assert isinstance(get_renderer("qwen", tok), ChatMLRenderer)
    assert isinstance(get_renderer("qwen3_5_moe", tok), Qwen35Renderer)
    assert isinstance(get_renderer("glm5_next", tok), GLM5Renderer)
    assert isinstance(get_renderer("inkling2_loop", tok), InklingRenderer)
    assert isinstance(get_renderer("plain", tok), RoleColonRenderer)
    with pytest.raises(ValueError, match="Unsupported renderer"):
        get_renderer("nonexistent_renderer", tok)


def test_thinking_renderers_parse_and_fail_closed_on_truncated_thinking():
    tok = ByteLevelReferenceTokenizer()

    # Qwen3.5 with prefilled open <think>
    qwen = Qwen35Renderer(tok, enable_thinking=True)
    truncated_qwen = qwen.parse_response(tok.encode("still reasoning without closing tag"))
    assert truncated_qwen.content == ""
    assert truncated_qwen.thinking == "still reasoning without closing tag"

    complete_qwen = qwen.parse_response(tok.encode("step 1\n</think>\n\n42<|im_end|>"))
    assert complete_qwen.content == "42"
    assert complete_qwen.thinking == "step 1"

    qwen_nothink = Qwen35Renderer(tok, enable_thinking=False)
    prompt_str = tok.decode(qwen_nothink.build_generation_prompt([Message("user", "hi")]))
    assert prompt_str.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert qwen_nothink.parse_response(tok.encode("hello<|im_end|>")).content == "hello"

    # GLM-5 multi-turn avoids doubling <|user|><|user|>
    glm = GLM5Renderer(tok, enable_thinking=True)
    mt_prompt = tok.decode(
        glm.build_generation_prompt(
            [
                Message("user", "q1"),
                Message("assistant", "a1", thinking="t1"),
                Message("user", "q2"),
            ]
        )
    )
    assert "<|user|><|user|>" not in mt_prompt
    assert mt_prompt.startswith("[gMASK]<sop><|user|>\nq1<|assistant|>\na1<|user|>\nq2")
    assert mt_prompt.endswith("<|assistant|>\n<think>\n")
    trunc_glm = glm.parse_response(tok.encode("unfinished thought"))
    assert trunc_glm.content == ""

    # Inkling thinking trace + direct text prefill mode
    inkling = InklingRenderer(tok, reasoning_effort="0.2", prefill_direct_text=False)
    raw_inkling = (
        f"{INKLING_MODEL_MARKER}{INKLING_THINKING_MARKER}check math"
        f"{INKLING_TEXT_MARKER}99{INKLING_END_MESSAGE_TOKEN}{INKLING_END_SAMPLING_TOKEN}"
    )
    parsed_ink = inkling.parse_response(tok.encode(raw_inkling))
    assert parsed_ink.content == "99"
    assert parsed_ink.thinking == "check math"

    trunc_ink = inkling.parse_response(
        tok.encode(f"{INKLING_MODEL_MARKER}{INKLING_THINKING_MARKER}cut off mid-thought")
    )
    assert trunc_ink.content == ""
    assert trunc_ink.thinking == "cut off mid-thought"

    inkling_direct = InklingRenderer(tok, reasoning_effort="none", prefill_direct_text=True)
    direct_prompt = tok.decode(inkling_direct.build_generation_prompt([Message("user", "hi")]))
    assert direct_prompt.endswith(f"{INKLING_MODEL_MARKER}{INKLING_TEXT_MARKER}")
    parsed_direct = inkling_direct.parse_response(
        tok.encode(f"direct answer{INKLING_END_MESSAGE_TOKEN}{INKLING_END_SAMPLING_TOKEN}")
    )
    assert parsed_direct.content == "direct answer"


def test_datum_from_tokens_weights_shift_and_validation():
    datum = datum_from_tokens_weights([10, 20, 30, 40], [0.0, 0.0, 1.0, 1.0])
    assert datum.model_input.to_ints() == (10, 20, 30)
    assert datum.loss_fn_inputs["target_tokens"].data == (20, 30, 40)
    assert datum.loss_fn_inputs["target_tokens"].dtype == "int64"
    assert datum.loss_fn_inputs["weights"].data == (0.0, 1.0, 1.0)
    assert datum.loss_fn_inputs["weights"].dtype == "float32"

    with pytest.raises(ValueError, match="length"):
        datum_from_tokens_weights([1, 2, 3], [0.0, 1.0])
    with pytest.raises(ValueError, match="at least 2 tokens"):
        datum_from_tokens_weights([1], [1.0])
    with pytest.raises(ValueError, match="finite and non-negative"):
        datum_from_tokens_weights([1, 2], [0.0, float("nan")])
    with pytest.raises(ValueError, match="finite and non-negative"):
        datum_from_tokens_weights([1, 2], [0.0, -1.0])


def test_service_completers_token_and_message():
    tok = ByteLevelReferenceTokenizer()
    renderer = Qwen35Renderer(tok, enable_thinking=True)
    captured_calls: list[dict[str, Any]] = []

    class _StubSamplingClient:
        def sample(
            self,
            prompt: Any,
            num_samples: int = 1,
            sampling_params: Any = None,
            include_prompt_logprobs: bool = False,
        ) -> ImmediateFuture[FallbackSampleResponse]:
            captured_calls.append(
                {
                    "prompt": prompt.to_ints(),
                    "num_samples": num_samples,
                    "params": sampling_params,
                    "include_prompt_logprobs": include_prompt_logprobs,
                }
            )
            out_toks = tuple(tok.encode("thought\n</think>\n\n42<|im_end|>"))
            seq = FallbackSampledSequence(
                tokens=out_toks,
                logprobs=tuple(-0.5 for _ in out_toks),
                stop_reason="stop",
                routed_experts=[[1, 2], [3, 4]],
                routed_experts_blob_ref="blob://sha256:" + "a" * 64,
            )
            return ImmediateFuture(FallbackSampleResponse(sequences=(seq,) * num_samples))

        def compute_logprobs(self, prompt: Any) -> ImmediateFuture[list[float | None]]:
            return ImmediateFuture([None] + [-0.5] * (prompt.length - 1))

    client = _StubSamplingClient()
    tok_completer = ServiceTokenCompleter(
        client,
        make_sampling_params(max_tokens=64, temperature=0.7, return_routed_experts=True),
    )
    comp = tok_completer(make_model_input([1, 2, 3]), stop=(257, "<|custom|>"))
    assert comp.stop_reason == "stop"
    assert comp.routed_experts == [[1, 2], [3, 4]]
    assert comp.routed_experts_blob_ref == "blob://sha256:" + "a" * 64
    assert 257 in captured_calls[-1]["params"].stop_token_ids
    assert "<|custom|>" in captured_calls[-1]["params"].stop

    msg_completer = ServiceMessageCompleter(client, renderer)
    msg = msg_completer([Message("user", "What is 6 * 7?")])
    assert msg.role == "assistant"
    assert msg.content == "42"
    assert msg.thinking == "thought"
    assert "<|im_end|>" in captured_calls[-1]["params"].stop


def test_reward_backend_group_builder_math_and_code_scorers():
    tok = ByteLevelReferenceTokenizer()

    # 1. Real MathScorer + MATH_CONTROL_PROBES via InProcessRewardBackend
    math_backend = InProcessRewardBackend(
        MathScorer(),
        controls=MATH_CONTROL_PROBES,
        evaluator_name="test-math",
    )
    qwen = Qwen35Renderer(tok, enable_thinking=True)
    math_builder = RewardBackendGroupBuilder(
        backend=math_backend,
        renderer=qwen,
        prompt_messages="Compute 6 * 7",
        group_size=3,
        task_id="math_01",
        metadata={"ground_truth": "42"},
    )
    envs = math_builder.make_envs()
    assert len(envs) == 3
    obs, stop_cond = envs[0].initial_observation()
    assert obs.length > 0
    assert len(stop_cond) > 0
    step_res = envs[0].step([1, 2, 3])
    assert isinstance(step_res, StepResult) and step_res.episode_done is True

    def _make_traj(text: str, *, stop_reason: str = "stop") -> Trajectory:
        action = tuple(tok.encode(text))
        return Trajectory(
            transitions=(
                Transition(
                    observation=obs,
                    action_tokens=action,
                    action_logprobs=tuple(-0.2 for _ in action),
                    reward=0.0,
                    episode_done=True,
                    stop_reason=stop_reason,
                ),
            )
        )

    trajs = [
        _make_traj("6 * 7 = 42\n</think>\n\n\\boxed{42}<|im_end|>"),
        _make_traj("6 * 7 = 41\n</think>\n\n\\boxed{41}<|im_end|>"),
        # Truncated inside thinking without </think>: must score 0.0 via prefilled_open=True!
        _make_traj("6 * 7 = 42, so \\boxed{42}", stop_reason="length"),
    ]
    scored = math_builder.compute_group_rewards(trajs)
    assert [r for r, _ in scored] == [1.0, 0.0, 0.0]
    assert scored[0][1]["passed"] == 1.0
    assert scored[1][1]["passed"] == 0.0
    assert scored[2][1]["passed"] == 0.0
    math_backend.close()

    # 2. Real CodeSandboxScorer + CODE_CONTROL_PROBES via InProcessRewardBackend
    code_backend = InProcessRewardBackend(
        CodeSandboxScorer(),
        controls=CODE_CONTROL_PROBES,
        evaluator_name="test-code",
    )
    chatml = ChatMLRenderer(tok)
    code_builder = RewardBackendGroupBuilder(
        backend=code_backend,
        renderer=chatml,
        prompt_messages="Write add_pair(a, b)",
        group_size=2,
        task_id="code_01",
        metadata={"tests": ["assert add_pair(2, 3) == 5", "assert add_pair(-1, 1) == 0"]},
    )
    c_obs, _ = code_builder.make_envs()[0].initial_observation()
    good_code = tuple(tok.encode("```python\ndef add_pair(a, b):\n    return a + b\n```"))
    bad_code = tuple(tok.encode("```python\ndef add_pair(a, b):\n    return a - b\n```"))
    code_scored = code_builder.compute_group_rewards(
        [
            Trajectory((Transition(c_obs, good_code, None, 0.0, True),)),
            Trajectory((Transition(c_obs, bad_code, None, 0.0, True),)),
        ]
    )
    assert [r for r, _ in code_scored] == [1.0, 0.0]
    code_backend.close()


def test_reward_backend_group_builder_fail_closed_fault_propagation():
    tok = ByteLevelReferenceTokenizer()
    renderer = ChatMLRenderer(tok)

    def _dummy_trajs(builder: RewardBackendGroupBuilder, n: int = 2) -> list[Trajectory]:
        obs, _ = builder.make_envs()[0].initial_observation()
        return [
            Trajectory((Transition(obs, tuple(tok.encode("answer")), None, 0.0, True),))
            for _ in range(n)
        ]

    # 1. RewardMeasurementFault propagates unmodified (never converted to 0.0)
    class _FaultingBackend:
        def score_batch(self, items: Any, **_kwargs: Any) -> RewardBatchResult:
            del items
            raise RewardMeasurementFault("transport", "verifier container crashed")

    b_fault = RewardBackendGroupBuilder(_FaultingBackend(), renderer, "p", group_size=2, task_id="t1")
    with pytest.raises(RewardMeasurementFault, match="verifier container crashed"):
        b_fault.compute_group_rewards(_dummy_trajs(b_fault))

    # 2. RewardSourceError propagates unmodified
    class _DriftBackend:
        def score_batch(self, items: Any, **_kwargs: Any) -> RewardBatchResult:
            del items
            raise RewardSourceError("evaluator identity drifted")

    b_drift = RewardBackendGroupBuilder(_DriftBackend(), renderer, "p", group_size=2, task_id="t2")
    with pytest.raises(RewardSourceError, match="identity drifted"):
        b_drift.compute_group_rewards(_dummy_trajs(b_drift))

    # 3. controls_passed=False rejected fail-closed
    class _BadControlsBackend:
        def score_batch(self, items: Any, **_kwargs: Any) -> RewardBatchResult:
            return RewardBatchResult(
                request_id="req-1",
                request_sha256="0" * 64,
                results=tuple(
                    RewardCandidateResult(
                        candidate_id=c.candidate_id, reward=1.0, passed=True
                    )
                    for c in items
                ),
                controls_passed=False,
                evaluator_identity="a" * 64,
                provenance={"evaluator_identity": "a" * 64},
            )

    b_ctrl = RewardBackendGroupBuilder(
        _BadControlsBackend(), renderer, "p", group_size=2, task_id="t3"
    )
    with pytest.raises(RewardMeasurementFault, match="controls_passed"):
        b_ctrl.compute_group_rewards(_dummy_trajs(b_ctrl))

    # 4. Result count mismatch rejected fail-closed
    class _ShortBackend:
        def score_batch(self, items: Any, **_kwargs: Any) -> RewardBatchResult:
            return RewardBatchResult(
                request_id="req-2",
                request_sha256="0" * 64,
                results=(
                    RewardCandidateResult(
                        candidate_id=items[0].candidate_id, reward=1.0, passed=True
                    ),
                ),
                controls_passed=True,
                evaluator_identity="a" * 64,
                provenance={"evaluator_identity": "a" * 64},
            )

    b_short = RewardBackendGroupBuilder(_ShortBackend(), renderer, "p", group_size=2, task_id="t4")
    with pytest.raises(RewardMeasurementFault, match="count mismatch"):
        b_short.compute_group_rewards(_dummy_trajs(b_short))


def test_trajectory_group_and_list_rl_dataset():
    obs = make_model_input([1, 2, 3])
    t1 = Trajectory((Transition(obs, (4, 5), (-0.1, -0.2), 0.25, True),))
    t2 = Trajectory((Transition(obs, (6, 7), (-0.3, -0.4), 0.0, True, stop_reason="length"),))
    assert t1.truncated is False and t2.truncated is True
    tg = TrajectoryGroup(trajectories=(t1, t2), final_rewards=(1.0, 0.5))
    assert tg.get_total_rewards() == [1.25, 0.5]

    tok = ByteLevelReferenceTokenizer()
    renderer = ChatMLRenderer(tok)

    class _NoopBackend:
        def score_batch(self, items: Any, **_kw: Any) -> RewardBatchResult:
            return RewardBatchResult(
                request_id="r",
                request_sha256="0" * 64,
                results=tuple(
                    RewardCandidateResult(c.candidate_id, 1.0, True) for c in items
                ),
                controls_passed=True,
                evaluator_identity="b" * 64,
                provenance={"evaluator_identity": "b" * 64},
            )

    builders = [
        RewardBackendGroupBuilder(_NoopBackend(), renderer, f"p{i}", group_size=2, task_id=f"t{i}")
        for i in range(5)
    ]
    ds = ListRLDataset(builders, batch_size=2, shuffle=True, seed=123)
    assert len(ds) == 3
    b0 = ds.get_batch(0)
    b1 = ds.get_batch(1)
    b2 = ds.get_batch(2)
    assert [len(b0), len(b1), len(b2)] == [2, 2, 1]
    assert {b.group_id for b in (*b0, *b1, *b2)} == {f"t{i}" for i in range(5)}
    # Epoch wrap produces deterministic batch
    assert len(ds.get_batch(3)) == 2


@pytest.mark.parametrize("renderer_name", ["chatml", "qwen35", "glm5", "inkling"])
def test_renderers_handle_tool_calls_and_tool_role_messages(renderer_name: str):
    tok = ByteLevelReferenceTokenizer()
    renderer = get_renderer(renderer_name, tok)
    msgs = [
        Message(role="user", content="Check value of x"),
        Message(
            role="assistant",
            content="Calling tool",
            tool_calls=({"name": "lookup", "arguments": {"key": "x"}},),
        ),
        Message(role="tool", content='{"x": 7}', tool_call_id="call_1"),
        Message(role="assistant", content="x equals 7"),
    ]
    prompt_toks = renderer.build_generation_prompt(msgs[:-1])
    sup_toks, sup_weights = renderer.build_supervised_example(
        msgs, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE
    )
    assert sup_toks[: len(prompt_toks)] == prompt_toks
    assert all(w == 0.0 for w in sup_weights[: len(prompt_toks)])
    assert all(w == 1.0 for w in sup_weights[len(prompt_toks) :])
    rendered_text = tok.decode(sup_toks)
    assert "lookup" in rendered_text
    assert '{"x": 7}' in rendered_text
    assert renderer.parse_response(sup_toks[len(prompt_toks) :]).content == "x equals 7"


def test_message_null_content_inkling_effort_role_colon_multiparagraph_and_user_prefix():
    tok = ByteLevelReferenceTokenizer()

    # 1. Message.from_dict handles "content": None as "" (never "None")
    null_msg = Message.from_dict(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"name": "calc", "arguments": {"x": 2}}],
        }
    )
    assert null_msg.content == ""
    assert null_msg.tool_calls == ({"name": "calc", "arguments": {"x": 2}},)

    # 2. InklingRenderer ALWAYS emits "Thinking effort level:" even with explicit system prompt
    inkling = InklingRenderer(tok, reasoning_effort="0.2")
    with_sys = tok.decode(
        inkling.build_generation_prompt(
            [
                Message(role="system", content="Be brief and accurate."),
                Message(role="user", content="Compute 6 * 7."),
            ]
        )
    )
    assert "Thinking effort level: 0.2" in with_sys
    assert "Be brief and accurate." in with_sys
    # No duplication if system prompt already declares the effort line
    explicit_effort = tok.decode(
        inkling.build_generation_prompt(
            [
                Message(role="system", content="Thinking effort level: 0.7"),
                Message(role="user", content="Compute 6 * 7."),
            ]
        )
    )
    assert explicit_effort.count("Thinking effort level:") == 1

    # 3. RoleColonRenderer preserves multi-paragraph answers and \boxed{} up to "\n\nUser:"
    role_colon = RoleColonRenderer(tok)
    multi_para = (
        "Step 1: Multiply 6 by 7 to get 42.\n\n"
        "Therefore, the final answer is $\\boxed{42}$.\n\n"
        "User: Next unrelated prompt"
    )
    parsed_rc = role_colon.parse_response(tok.encode(multi_para))
    assert parsed_rc.content == (
        "Step 1: Multiply 6 by 7 to get 42.\n\nTherefore, the final answer is $\\boxed{42}$."
    )
    assert "\\boxed{42}" in parsed_rc.content

    # 4. ChatMLRenderer.parse_response strips text at/after <|im_end|> before XML think parsing
    chatml = ChatMLRenderer(tok)
    trailing_junk = "<think>\n2+2=4\n</think>\n4<|im_end|>\n<|im_start|>user\n<think>unclosed"
    parsed_chatml = chatml.parse_response(tok.encode(trailing_junk))
    assert parsed_chatml.content == "4"
    assert parsed_chatml.thinking == "2+2=4"

    # 5. ChatMLRenderer & Qwen35Renderer build_generation_prompt(..., role="user") separator alignment
    for cls in (ChatMLRenderer, Qwen35Renderer):
        r = cls(tok)
        history = [Message("user", "hi"), Message("assistant", "hello")]
        user_prompt = r.build_generation_prompt(history, role="user")
        sup_tokens, _ = r.build_supervised_example([*history, Message("user", "follow-up")])
        assert sup_tokens[: len(user_prompt)] == user_prompt
        assert tok.decode(user_prompt).endswith("<|im_end|>\n<|im_start|>user\n")
