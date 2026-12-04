"""CPU unit & integration tests for native Inkling tool-wire SFT and Multi-Turn Tool RL."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from nlop import inkling
from nlop.data import (
    extract_row_system_prompt,
    extract_row_tool_declarations,
    load_rows,
    load_train_curriculum,
)
from nlop.model_families import build_family_hf_prompt_for_rl, resolve_model_family
from nlop.node_lora import fsdp_sft
from nlop.rewards import (
    ControlProbe,
    InProcessRewardBackend,
    RewardCandidateResult,
    RewardMeasurementFault,
    RewardRequestError,
    RewardServer,
    dispatch_http_request,
)
from nlop.rewards.protocol import normalize_tool_request, normalize_tool_response
from nlop.rl_lora import vllm_train, vllm_worker
from nlop.rl_lora.loss import clipped_policy_loss
from nlop.rl_lora.r3 import CheckpointSafeR3
from nlop.rl_lora.vllm_backend import (
    INKLING_EOS_TOKEN_ID,
    MoERoutingLayout,
    OffPolicyCorrectionConfig,
    VLLMRolloutCandidate,
    cross_engine_parity_diagnostics,
    r3_snapshot_to_vllm_routed_experts,
)
from nlop.sft_lora import train as sft_train

PIN = "0123456789abcdef0123456789abcdef01234567"
SRC_ROOT = Path(__file__).resolve().parents[1] / "src"

SAMPLE_TOOLS = [
    {
        "name": "calculator",
        "description": "Evaluate a basic arithmetic expression.",
        "parameters": {
            "type": "object",
            "properties": {"expr": {"type": "string"}},
            "required": ["expr"],
        },
    },
    {
        "name": "lookup_table",
        "description": "Fetch a string value by key.",
        "parameters": {
            "type": "object",
            "properties": {"key": {"type": "string"}},
            "required": ["key"],
        },
    },
]

OPENAI_WRAPPED_TOOLS = [{"type": "function", "function": dict(spec)} for spec in SAMPLE_TOOLS]


# ---------------------------------------------------------------------------
# 1. Native Inkling Tool-Wire Prompt & Parser Parity Tests (Task 1)
# ---------------------------------------------------------------------------


def test_inkling_vllm_and_hf_prompt_byte_parity_with_tools_system_and_native_history():
    sys_prompt = "You are a precise assistant. Use tools when helpful."
    expected_tools_json = json.dumps(
        SAMPLE_TOOLS, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )

    # Single-turn text-only: vLLM and HF prompts must match BYTE-FOR-BYTE
    vllm_single = inkling.build_inkling_vllm_prompt(
        "Compute (17 * 3) + 5",
        reasoning_effort="low",
        include_image=False,
        system_prompt=sys_prompt,
        tool_declarations=SAMPLE_TOOLS,
    )
    hf_single = inkling.build_inkling_hf_prompt(
        "Compute (17 * 3) + 5",
        reasoning_effort="low",
        include_image=False,
        system_prompt=sys_prompt,
        tool_declarations=OPENAI_WRAPPED_TOOLS,
    )
    assert vllm_single == hf_single
    assert vllm_single == (
        "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>"
        f"<|message_system|>tool_declare<|content_xml|>{expected_tools_json}<|end_message|>"
        f"<|message_system|><|content_text|>{sys_prompt}<|end_message|>"
        "<|message_user|><|content_text|>Compute (17 * 3) + 5<|end_message|>"
    )

    # Multi-turn history with native tool_call dict (with and without thinking) + preformatted call
    history = [
        {
            "thinking": "First multiply 17 by 3 using calculator.",
            "tool_call": {"name": "calculator", "args": {"expr": "17 * 3"}},
            "tool_name": "calculator",
            "tool_result": "51",
        },
        {
            "tool_call": {"name": "calculator", "args": {"expr": "51 + 5"}},
            "tool_result": {"value": 56},
        },
        {
            "tool_call": (
                '<|message_model|>lookup_table<|content_invoke_tool_json|>{"key":"unit"}'
                "<|end_message|>"
            ),
            "tool_name": "lookup_table",
            "tool_result": "items",
        },
    ]
    mt_vllm, imgs_vllm = inkling.build_inkling_multiturn_vllm_prompt(
        "Compute (17 * 3) + 5 and label it.",
        history,
        reasoning_effort="0.2",
        include_initial_image=False,
        system_prompt=sys_prompt,
        tool_declarations=SAMPLE_TOOLS,
    )
    mt_hf, imgs_hf = inkling.build_inkling_multiturn_hf_prompt(
        "Compute (17 * 3) + 5 and label it.",
        history,
        reasoning_effort="0.2",
        include_initial_image=False,
        system_prompt=sys_prompt,
        tool_declarations=OPENAI_WRAPPED_TOOLS,
    )
    assert imgs_vllm == [] and imgs_hf == []
    assert mt_vllm == mt_hf
    assert (
        "<|message_model|><|content_thinking|>First multiply 17 by 3 using calculator.<|end_message|>"
        '<|message_model|>calculator<|content_invoke_tool_json|>{"expr":"17 * 3"}'
        "<|end_message|><|content_model_end_sampling|>"
        "<|message_tool|>calculator<|content_text|>51<|end_message|>"
    ) in mt_vllm
    assert (
        '<|message_model|>calculator<|content_invoke_tool_json|>{"expr":"51 + 5"}'
        "<|end_message|><|content_model_end_sampling|>"
        '<|message_tool|>calculator<|content_text|>{"value":56}<|end_message|>'
    ) in mt_vllm
    assert (
        '<|message_model|>lookup_table<|content_invoke_tool_json|>{"key":"unit"}'
        "<|end_message|><|content_model_end_sampling|>"
        "<|message_tool|>lookup_table<|content_text|>items<|end_message|>"
    ) in mt_vllm

    # Multimodal parity: only difference is the HF <|unused_200054|> seed image pad
    mm_vllm, mm_imgs_v = inkling.build_inkling_multiturn_vllm_prompt(
        "Inspect the chart and call calculator.",
        history[:1],
        reasoning_effort="low",
        include_initial_image=True,
        system_prompt=sys_prompt,
        tool_declarations=SAMPLE_TOOLS,
    )
    mm_hf, mm_imgs_h = inkling.build_inkling_multiturn_hf_prompt(
        "Inspect the chart and call calculator.",
        history[:1],
        reasoning_effort="low",
        include_initial_image=True,
        system_prompt=sys_prompt,
        tool_declarations=SAMPLE_TOOLS,
    )
    assert mm_imgs_v == [] and mm_imgs_h == []
    assert inkling.INKLING_IMAGE_PAD_TOKEN not in mm_vllm
    assert mm_hf.count(inkling.INKLING_IMAGE_PAD_TOKEN) == 1
    assert mm_hf.replace(inkling.INKLING_IMAGE_PAD_TOKEN, "") == mm_vllm


def test_inkling_multiturn_legacy_history_backward_compatibility_byte_exact():
    legacy_history = [
        {
            "final_text": "def f(x): return x + 1",
            "feedback_text": "Expected x + 2",
            "feedback_image": "step1.png",
        },
        {
            "truncated_in_thinking": True,
            "code": "do_not_leak",
            "feedback_text": "Retry with complete code",
        },
    ]
    vllm_str, vllm_imgs = inkling.build_inkling_multiturn_vllm_prompt(
        "Write f(x)",
        legacy_history,
        reasoning_effort="0.2",
        include_initial_image=True,
    )
    hf_str, hf_imgs = inkling.build_inkling_multiturn_hf_prompt(
        "Write f(x)",
        legacy_history,
        reasoning_effort="0.2",
        include_initial_image=True,
    )
    assert vllm_imgs == ["step1.png"] and hf_imgs == ["step1.png"]
    expected_vllm = (
        "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>"
        "<|message_user|><|content_image|><|end_message|>"
        "<|message_user|><|content_text|>Write f(x)<|end_message|>"
        "<|message_model|><|content_text|>def f(x): return x + 1"
        "<|end_message|><|content_model_end_sampling|>"
        "<|message_user|><|content_image|><|end_message|>"
        "<|message_user|><|content_text|>Expected x + 2<|end_message|>"
        f"<|message_model|><|content_text|>{inkling.TRUNCATED_HISTORY_PLACEHOLDER}"
        "<|end_message|><|content_model_end_sampling|>"
        "<|message_user|><|content_text|>Retry with complete code<|end_message|>"
    )
    assert vllm_str == expected_vllm
    assert hf_str.replace(inkling.INKLING_IMAGE_PAD_TOKEN, "") == expected_vllm
    assert hf_str.count(inkling.INKLING_IMAGE_PAD_TOKEN) == 2


def test_parse_inkling_tool_calls_complete_thinking_malformed_and_truncated():
    raw_envelope = (
        "<|message_model|><|content_thinking|>Use canonical chat_template envelope.<|end_message|>"
        '<|message_model|>calculator<|content_invoke_tool_json|>{"name":"calculator","args":{"expr":"2 + 3"}}'
        "<|end_message|><|content_model_end_sampling|>"
    )
    env_calls = inkling.parse_inkling_tool_calls(raw_envelope)
    assert len(env_calls) == 1
    assert env_calls[0].name == "calculator"
    assert env_calls[0].valid_json is True
    assert env_calls[0].args == {"expr": "2 + 3"}

    raw_text_tool = (
        "<|message_model|><|content_thinking|>Run raw text tool.<|end_message|>"
        "<|message_model|>script_runner<|content_invoke_tool_text|>x = 2 + 3\nprint(x)"
        "<|end_message|><|content_model_end_sampling|>"
    )
    txt_calls = inkling.parse_inkling_tool_calls(raw_text_tool)
    assert len(txt_calls) == 1
    assert txt_calls[0].name == "script_runner"
    assert txt_calls[0].valid_json is True
    assert txt_calls[0].complete is True
    assert txt_calls[0].args == {"text": "x = 2 + 3\nprint(x)"}

    raw_ok = (
        "<|message_model|><|content_thinking|>Need to add 2 and 3.<|end_message|>"
        '<|message_model|>calculator<|content_invoke_tool_json|>{"expr": "2 + 3"}'
        "<|end_message|><|content_model_end_sampling|>"
    )
    call = inkling.parse_inkling_tool_call(raw_ok)
    assert call is not None
    assert call.name == "calculator"
    assert call.args == {"expr": "2 + 3"}
    assert call.valid_json is True
    assert call.complete is True
    assert call.parse_error is None

    # Plain answer emits no tool call
    plain = (
        "<|message_model|><|content_thinking|>Done.<|end_message|>"
        "<|message_model|><|content_text|>The answer is 5.<|end_message|>"
        "<|content_model_end_sampling|>"
    )
    assert inkling.parse_inkling_tool_call(plain) is None

    # Malformed JSON inside closed tool call
    bad_json = (
        "<|message_model|>calculator<|content_invoke_tool_json|>{bad json"
        "<|end_message|><|content_model_end_sampling|>"
    )
    parsed_bad = inkling.parse_inkling_tool_call(bad_json)
    assert parsed_bad is not None
    assert parsed_bad.complete is True
    assert parsed_bad.valid_json is False
    assert parsed_bad.parse_error is not None

    # Non-dict JSON and NaN rejected
    non_dict = (
        "<|message_model|>calculator<|content_invoke_tool_json|>[1, 2, 3]"
        "<|end_message|><|content_model_end_sampling|>"
    )
    assert inkling.parse_inkling_tool_call(non_dict).valid_json is False

    nan_json = (
        '<|message_model|>calculator<|content_invoke_tool_json|>{"x": NaN}'
        "<|end_message|><|content_model_end_sampling|>"
    )
    assert inkling.parse_inkling_tool_call(nan_json).valid_json is False

    # Truncated tool call before <|end_message|>
    trunc = '<|message_model|>calculator<|content_invoke_tool_json|>{"expr": "2 + '
    parsed_trunc = inkling.parse_inkling_tool_call(trunc)
    assert parsed_trunc is not None
    assert parsed_trunc.complete is False
    assert parsed_trunc.valid_json is False


def test_data_load_rows_and_sft_encode_byte_parity_for_inkling_tool_trajectories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    class _MiniTensor:
        def __init__(self, vals: Any, dtype: str = "int64") -> None:
            self.values = vals
            self.dtype = dtype
            self.shape = (
                (len(vals), len(vals[0])) if vals and isinstance(vals[0], list) else (len(vals),)
            )

        def __getitem__(self, idx: Any) -> Any:
            return _MiniTensor(self.values[idx], self.dtype)

        def tolist(self) -> Any:
            return self.values

    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            tensor=lambda vals, dtype: _MiniTensor(vals, dtype),
            equal=lambda a, b: a.values == b.values,
        ),
    )

    sys_prompt = "Use the calculator tool before answering."
    target_trace = (
        "<|message_model|><|content_thinking|>We have 42 from calculator.<|end_message|>"
        "<|message_model|><|content_text|>42<|end_message|><|content_model_end_sampling|>"
    )
    data_dir = tmp_path / "tool_sft"
    data_dir.mkdir()
    train_row = {
        "id": "tool-train-1",
        "split": "train",
        "system_prompt": sys_prompt,
        "tools": SAMPLE_TOOLS,
        "prompt": "What is 6 * 7?",
        "history": [
            {
                "thinking": "Call calculator on 6 * 7.",
                "tool_call": {"name": "calculator", "args": {"expr": "6 * 7"}},
                "tool_name": "calculator",
                "tool_result": "42",
            }
        ],
        "raw_completion": target_trace,
    }
    eval_row = {
        "id": "tool-eval-1",
        "split": "eval",
        "system_prompt": sys_prompt,
        "tool_declarations": SAMPLE_TOOLS,
        "prompt": "What is 3 * 4?",
        "raw_completion": (
            '<|message_model|>calculator<|content_invoke_tool_json|>{"expr":"3 * 4"}'
            "<|end_message|><|content_model_end_sampling|>"
        ),
    }
    (data_dir / "data.jsonl").write_text(
        json.dumps(train_row) + "\n" + json.dumps(eval_row) + "\n", encoding="utf-8"
    )

    train_rows, eval_rows, digest = load_rows(data_dir, vision=False, raw_completion=True)
    assert len(train_rows) == 1 and len(eval_rows) == 1 and len(digest) == 64
    assert extract_row_system_prompt(train_rows[0]) == sys_prompt
    assert extract_row_tool_declarations(train_rows[0]) == SAMPLE_TOOLS
    assert extract_row_tool_declarations(eval_rows[0]) == SAMPLE_TOOLS

    curr_rows, curr_sha = load_train_curriculum(data_dir)
    assert len(curr_rows) == 1 and len(curr_sha) == 64

    # Conflicting tools vs tool_declarations fails closed
    bad_dir = tmp_path / "bad_tools"
    bad_dir.mkdir()
    bad_row = {
        **train_row,
        "tool_declarations": [{"name": "other_tool"}],
    }
    (bad_dir / "bad.jsonl").write_text(
        json.dumps(bad_row) + "\n" + json.dumps(eval_row) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="conflicting 'tools' and 'tool_declarations'"):
        load_rows(bad_dir, vision=False, raw_completion=True)

    # Byte-level tokenizer capturing exact rendered strings from sft_lora.train.encode & fsdp_sft
    class _ByteProcessor:
        def __init__(self) -> None:
            self.seen_texts: list[str] = []

        def __call__(self, *, text: list[str], **_kwargs: Any) -> dict[str, Any]:
            raw = text[0]
            self.seen_texts.append(raw)
            ids = list(raw.encode("utf-8"))
            return {
                "input_ids": _MiniTensor([ids]),
                "attention_mask": _MiniTensor([[1] * len(ids)]),
            }

    expected_vllm_prompt, _ = inkling.build_inkling_multiturn_vllm_prompt(
        train_row["prompt"],
        train_row["history"],
        reasoning_effort="0.2",
        include_initial_image=False,
        system_prompt=sys_prompt,
        tool_declarations=SAMPLE_TOOLS,
    )

    proc_sft = _ByteProcessor()
    enc_sft = sft_train.encode(
        train_rows[0],
        proc_sft,
        vision=False,
        max_length=4096,
        model_family="inkling2_loop",
        reasoning_effort="0.2",
        raw_completion=True,
    )
    assert proc_sft.seen_texts[0] == expected_vllm_prompt
    assert proc_sft.seen_texts[1] == expected_vllm_prompt + target_trace
    labels_sft = enc_sft["full"]["labels"].tolist()[0]
    prompt_len = enc_sft["prompt_tokens"]
    assert all(tok == -100 for tok in labels_sft[:prompt_len])
    assert labels_sft[prompt_len:] == list(target_trace.encode("utf-8"))

    proc_fsdp = _ByteProcessor()
    enc_fsdp = fsdp_sft.encode_node_sft_example(
        train_rows[0],
        proc_fsdp,
        vision=False,
        max_length=4096,
        family=resolve_model_family("inkling2_loop"),
        reasoning_effort="0.2",
        raw_completion=True,
    )
    assert proc_fsdp.seen_texts[0] == expected_vllm_prompt
    assert proc_fsdp.seen_texts[1] == expected_vllm_prompt + target_trace
    assert enc_fsdp["rendered_prompt_sha256"] == enc_sft["rendered_prompt_sha256"]

    # Single-turn row with tools + system_prompt (no history) also matches vLLM byte-for-byte
    expected_eval_vllm = inkling.build_inkling_vllm_prompt(
        eval_row["prompt"],
        reasoning_effort="0.2",
        include_image=False,
        system_prompt=sys_prompt,
        tool_declarations=SAMPLE_TOOLS,
    )
    proc_eval = _ByteProcessor()
    sft_train.encode(
        eval_rows[0],
        proc_eval,
        vision=False,
        max_length=4096,
        model_family="inkling2_loop",
        reasoning_effort="0.2",
        raw_completion=True,
    )
    assert proc_eval.seen_texts[0] == expected_eval_vllm

    # RL prompt helper also preserves byte parity for Inkling with system_prompt + tools
    hf_rl, vllm_rl = build_family_hf_prompt_for_rl(
        "inkling2_loop",
        processor=proc_eval,
        user_prompt=eval_row["prompt"],
        include_image=False,
        reasoning_effort="0.2",
        system_prompt=sys_prompt,
        tool_declarations=SAMPLE_TOOLS,
    )
    assert hf_rl == vllm_rl == expected_eval_vllm


# ---------------------------------------------------------------------------
# 2. Tool Execution Protocol & Optional RewardServer /execute_tool Route
# ---------------------------------------------------------------------------


def test_reward_server_execute_tool_disabled_by_default_and_enabled_when_configured():
    def _scorer(cand: Any) -> RewardCandidateResult:
        ok = cand.completion.strip() == "42"
        return RewardCandidateResult(
            candidate_id=cand.candidate_id,
            reward=1.0 if ok else 0.0,
            passed=ok,
        )

    probes = [
        ControlProbe(name="pos", completion="42", expect_passed=True, exact_reward=1.0),
        ControlProbe(name="neg", completion="0", expect_passed=False, exact_reward=0.0),
    ]

    # Disabled by default -> POST /execute_tool returns 404
    default_srv = RewardServer(_scorer, controls=probes)
    assert default_srv.has_tool_executor is False
    status, _hdrs, raw = dispatch_http_request(
        default_srv,
        method="POST",
        path="/execute_tool",
        body=json.dumps({"tool_name": "calc", "args": {}, "task_id": "t0", "turn": 0}).encode(),
    )
    assert status == 404
    assert json.loads(raw.decode())["error"] == "not_found"

    # Protocol validation helpers
    assert normalize_tool_request(
        {"tool_name": "calc", "args": {"a": 1}, "task_id": "t1", "turn": 0}
    ) == {"tool_name": "calc", "args": {"a": 1}, "task_id": "t1", "turn": 0}
    with pytest.raises(RewardRequestError):
        normalize_tool_request({"tool_name": "", "args": {}, "task_id": "t1", "turn": 0})
    with pytest.raises(RewardRequestError):
        normalize_tool_request({"tool_name": "calc", "args": [], "task_id": "t1", "turn": 0})
    with pytest.raises(RewardRequestError):
        normalize_tool_request({"tool_name": "calc", "args": {}, "task_id": "t1", "turn": -1})
    assert normalize_tool_response({"ok": True, "output": "7"}) == {
        "ok": True,
        "output": "7",
        "done": False,
    }
    with pytest.raises(RewardMeasurementFault):
        normalize_tool_response({"ok": "yes", "output": "7", "done": False})

    # Enabled with tool_executor + Bearer auth token over live loopback HTTP
    def _tool_exec(tool_name: str, args: dict[str, Any], task_id: str, turn: int) -> dict[str, Any]:
        if tool_name == "crash":
            raise RuntimeError("boom")
        if tool_name == "add":
            total = int(args["a"]) + int(args["b"])
            return {"ok": True, "output": str(total), "done": bool(args.get("finish", False))}
        return {"ok": False, "output": f"unknown tool {tool_name}", "done": False}

    token = "test-tool-bearer-secret"
    with RewardServer(_scorer, controls=probes, tool_executor=_tool_exec, auth_token=token) as srv:
        assert srv.has_tool_executor is True
        # Evaluator identity is preserved identically vs default server
        assert srv.evaluator_identity == default_srv.evaluator_identity

        # Auth check on /execute_tool
        st_unauth, _, _ = dispatch_http_request(
            srv,
            method="POST",
            path="/execute_tool",
            body=json.dumps(
                {"tool_name": "add", "args": {"a": 1, "b": 2}, "task_id": "t0", "turn": 0}
            ).encode(),
            auth_token=token,
        )
        assert st_unauth == 401

        # Crash inside tool executor maps to 503 measurement fault (never fake ok=True)
        st_crash, _, raw_crash = dispatch_http_request(
            srv,
            method="POST",
            path="/execute_tool",
            headers={"Authorization": f"Bearer {token}"},
            body=json.dumps(
                {"tool_name": "crash", "args": {}, "task_id": "t0", "turn": 0}
            ).encode(),
            auth_token=token,
        )
        assert st_crash == 503
        assert json.loads(raw_crash.decode())["kind"] == "tool"

        # Live loopback HTTP roundtrip via ToolHTTPClient
        host, port = srv.start()
        client = vllm_train.ToolHTTPClient(f"http://{host}:{port}", auth_token=token, timeout=10.0)
        res = client.execute_tool(tool_name="add", args={"a": 19, "b": 23}, task_id="t0", turn=0)
        assert res == {"ok": True, "output": "42", "done": False}
        res_done = client.execute_tool(
            tool_name="add", args={"a": 2, "b": 3, "finish": True}, task_id="t0", turn=1
        )
        assert res_done == {"ok": True, "output": "5", "done": True}

    # Loopback security guard on ToolHTTPClient
    with pytest.raises(ValueError, match="non-loopback"):
        vllm_train.ToolHTTPClient("http://10.0.0.42:8789")


# ---------------------------------------------------------------------------
# 3. CLI Flags & Checkpoint Identity Backward Compatibility
# ---------------------------------------------------------------------------


def test_vllm_train_cli_max_turns_defaults_and_validation(tmp_path: Path):
    base = [
        "--model",
        "nonlocally/test-moe",
        "--revision",
        PIN,
        "--output-dir",
        str(tmp_path / "out"),
        "--data-dir",
        str(tmp_path / "data"),
    ]
    args_default = vllm_train.arguments(base)
    assert args_default.max_turns == 1
    assert args_default.tool_server_url is None
    assert args_default.tool_timeout == 60.0
    id_single = vllm_train.build_training_identity(
        args_default,
        curriculum_sha256="a" * 64,
        ref_mode="disable_adapter",
        init_adapter_sha256=None,
        lora_rank=16,
        lora_alpha=32,
        target_modules=["q_proj"],
        model_family="inkling2_loop",
    )
    assert "max_turns" not in id_single

    # Explicit --tool-server-url with --max-turns 4
    args_mt = vllm_train.arguments(
        base + ["--max-turns", "4", "--tool-server-url", "http://127.0.0.1:8789"]
    )
    assert args_mt.max_turns == 4
    assert args_mt.tool_server_url == "http://127.0.0.1:8789"
    id_mt = vllm_train.build_training_identity(
        args_mt,
        curriculum_sha256="a" * 64,
        ref_mode="disable_adapter",
        init_adapter_sha256=None,
        lora_rank=16,
        lora_alpha=32,
        target_modules=["q_proj"],
        model_family="inkling2_loop",
    )
    assert id_mt["max_turns"] == 4
    assert id_mt != id_single

    # Fallback to --reward-url when --reward-backend http
    args_fb = vllm_train.arguments(base + ["--max-turns", "3"])
    assert args_fb.max_turns == 3

    # Rejects --max-turns > 1 without tool endpoint on spool backend
    with pytest.raises(SystemExit):
        vllm_train.arguments(base + ["--max-turns", "3", "--reward-backend", "spool"])

    # Rejects non-loopback --tool-server-url without --tool-allow-non-loopback
    with pytest.raises(SystemExit):
        vllm_train.arguments(
            base + ["--max-turns", "3", "--tool-server-url", "http://192.168.1.10:8789"]
        )

    # Rejects out-of-range --max-turns
    with pytest.raises(SystemExit):
        vllm_train.arguments(base + ["--max-turns", "0"])
    with pytest.raises(SystemExit):
        vllm_train.arguments(base + ["--max-turns", "65"])


# ---------------------------------------------------------------------------
# 4. Multi-Turn Rollout Loop: Token Concatenation, assistant_mask, & Stopping
# ---------------------------------------------------------------------------


def test_multiturn_rollout_loop_concatenation_assistant_mask_and_stopping_conditions(
    tmp_path: Path,
):
    # Deterministic integer tokenizer for tool wire strings
    tool_token_map = {
        "<|message_tool|>calc<|content_text|>10<|end_message|>": [900, 901, 902],
        "<|message_tool|>calc<|content_text|>15<|end_message|>": [910, 911, 912, 913],
        "<|message_tool|>loop_tool<|content_text|>again<|end_message|>": [920, 921],
    }

    def _tokenize_tool(text: str) -> list[int]:
        if text in tool_token_map:
            return list(tool_token_map[text])
        return [800 + (b % 50) for b in text.encode("utf-8")[:4]]

    prompt_t0 = [10, 11, 12]
    prompt_t1 = [20, 21, 22, 23]

    # Turn-0 and continuation scripted completions for 2 tasks x 2 candidates:
    #   t0 c0: Turn 0 calls calc(5+5) -> tool returns "10" -> Turn 1 calls calc(10+5) -> tool "15" -> Turn 2 answers "15"
    #   t0 c1: Turn 0 directly answers "direct-15" (1 turn, 0 tool calls)
    #   t1 c0: Turn 0 calls submit(done=True) -> stops immediately with stop_reason="tool_done"
    #   t1 c1: Turn 0..2 always calls loop_tool -> hits max_turns=3 and stops cleanly
    turn_calls: list[dict[str, Any]] = []

    class _MockMultiTurnLLM:
        def generate(self, inputs: list[dict[str, Any]], sp: Any, **_kw: Any) -> list[Any]:
            call_idx = len(turn_calls)
            turn_calls.append({"inputs": inputs, "sp": sp})

            if call_idx == 0:
                # Turn 0: 2 tasks, group_size=2
                t0_c0 = SimpleNamespace(
                    token_ids=[101, 102, INKLING_EOS_TOKEN_ID],
                    text=(
                        "<|message_model|><|content_thinking|>step1<|end_message|>"
                        '<|message_model|>calc<|content_invoke_tool_json|>{"expr":"5+5"}'
                        "<|end_message|><|content_model_end_sampling|>"
                    ),
                    finish_reason="stop",
                    logprobs=[{101: -0.2}, {102: -0.3}, {INKLING_EOS_TOKEN_ID: -0.1}],
                    weight_versions=None,
                    routed_experts=None,
                )
                t0_c1 = SimpleNamespace(
                    token_ids=[111, INKLING_EOS_TOKEN_ID],
                    text=(
                        "<|message_model|><|content_text|>direct-15"
                        "<|end_message|><|content_model_end_sampling|>"
                    ),
                    finish_reason="stop",
                    logprobs=[{111: -0.4}, {INKLING_EOS_TOKEN_ID: -0.05}],
                    weight_versions=None,
                    routed_experts=None,
                )
                t1_c0 = SimpleNamespace(
                    token_ids=[201, 202, INKLING_EOS_TOKEN_ID],
                    text=(
                        "<|message_model|><|content_thinking|>submit now<|end_message|>"
                        '<|message_model|>submit<|content_invoke_tool_json|>{"val":"ok"}'
                        "<|end_message|><|content_model_end_sampling|>"
                    ),
                    finish_reason="stop",
                    logprobs=[{201: -0.5}, {202: -0.6}, {INKLING_EOS_TOKEN_ID: -0.1}],
                    weight_versions=None,
                    routed_experts=None,
                )
                t1_c1 = SimpleNamespace(
                    token_ids=[211, INKLING_EOS_TOKEN_ID],
                    text=(
                        '<|message_model|>loop_tool<|content_invoke_tool_json|>{"step":0}'
                        "<|end_message|><|content_model_end_sampling|>"
                    ),
                    finish_reason="stop",
                    logprobs=[{211: -0.7}, {INKLING_EOS_TOKEN_ID: -0.1}],
                    weight_versions=None,
                    routed_experts=None,
                )
                return [
                    SimpleNamespace(prompt_token_ids=list(prompt_t0), outputs=[t0_c0, t0_c1]),
                    SimpleNamespace(prompt_token_ids=list(prompt_t1), outputs=[t1_c0, t1_c1]),
                ]

            if call_idx == 1:
                # Turn 1 continuations (2 trajectories for max_length=128, or 1 for tight max_length=9)
                out_reqs: list[Any] = []
                for idx, inp in enumerate(inputs):
                    p_ids = list(inp["prompt_token_ids"])
                    sp_i = sp[idx] if isinstance(sp, list) else sp
                    budget_i = int(sp_i["max_tokens"])
                    if p_ids[: len(prompt_t0)] == prompt_t0:
                        assert p_ids == prompt_t0 + [101, 102, INKLING_EOS_TOKEN_ID] + [
                            900,
                            901,
                            902,
                        ]
                        cont = SimpleNamespace(
                            token_ids=[103, 104, INKLING_EOS_TOKEN_ID],
                            text=(
                                '<|message_model|>calc<|content_invoke_tool_json|>{"expr":"10+5"}'
                                "<|end_message|><|content_model_end_sampling|>"
                            ),
                            finish_reason="stop",
                            logprobs=[
                                {103: -0.25},
                                {104: -0.35},
                                {INKLING_EOS_TOKEN_ID: -0.05},
                            ],
                            weight_versions=None,
                            routed_experts=None,
                        )
                    else:
                        assert p_ids == prompt_t1 + [211, INKLING_EOS_TOKEN_ID] + [920, 921]
                        if budget_i == 1:
                            cont = SimpleNamespace(
                                token_ids=[212],
                                text="<|message_model|>loop_tool",
                                finish_reason="length",
                                logprobs=[{212: -0.8}],
                                weight_versions=None,
                                routed_experts=None,
                            )
                        else:
                            cont = SimpleNamespace(
                                token_ids=[212, INKLING_EOS_TOKEN_ID],
                                text=(
                                    '<|message_model|>loop_tool<|content_invoke_tool_json|>{"step":1}'
                                    "<|end_message|><|content_model_end_sampling|>"
                                ),
                                finish_reason="stop",
                                logprobs=[{212: -0.8}, {INKLING_EOS_TOKEN_ID: -0.1}],
                                weight_versions=None,
                                routed_experts=None,
                            )
                    out_reqs.append(SimpleNamespace(prompt_token_ids=p_ids, outputs=[cont]))
                return out_reqs

            if call_idx == 2:
                # Turn 2 continuations
                out_reqs = []
                for inp in inputs:
                    p_ids = list(inp["prompt_token_ids"])
                    if p_ids[: len(prompt_t0)] == prompt_t0:
                        cont = SimpleNamespace(
                            token_ids=[105, INKLING_EOS_TOKEN_ID],
                            text=(
                                "<|message_model|><|content_thinking|>done<|end_message|>"
                                "<|message_model|><|content_text|>15"
                                "<|end_message|><|content_model_end_sampling|>"
                            ),
                            finish_reason="stop",
                            logprobs=[{105: -0.15}, {INKLING_EOS_TOKEN_ID: -0.02}],
                            weight_versions=None,
                            routed_experts=None,
                        )
                    else:
                        cont = SimpleNamespace(
                            token_ids=[213, INKLING_EOS_TOKEN_ID],
                            text=(
                                '<|message_model|>loop_tool<|content_invoke_tool_json|>{"step":2}'
                                "<|end_message|><|content_model_end_sampling|>"
                            ),
                            finish_reason="stop",
                            logprobs=[{213: -0.9}, {INKLING_EOS_TOKEN_ID: -0.1}],
                            weight_versions=None,
                            routed_experts=None,
                        )
                    out_reqs.append(SimpleNamespace(prompt_token_ids=p_ids, outputs=[cont]))
                return out_reqs

            raise AssertionError(f"Unexpected vLLM generate call #{call_idx}")

    tool_invocations: list[dict[str, Any]] = []

    def _mock_tool(tool_name: str, args: dict[str, Any], task_id: str, turn: int) -> dict[str, Any]:
        tool_invocations.append(
            {"tool_name": tool_name, "args": args, "task_id": task_id, "turn": turn}
        )
        if tool_name == "calc":
            return {"ok": True, "output": "10" if args["expr"] == "5+5" else "15", "done": False}
        if tool_name == "submit":
            return {"ok": True, "output": "SUBMITTED_OK", "done": True}
        if tool_name == "loop_tool":
            return {"ok": True, "output": "again", "done": False}
        raise AssertionError(f"Unexpected tool {tool_name}")

    engine = vllm_worker.VLLMGRPOEngine(
        weights=tmp_path,
        enable_return_routed_experts=False,
        llm=_MockMultiTurnLLM(),
        sampling_params_factory=lambda **kw: kw,
    )
    step_prompts = [
        {
            "id": "t0",
            "prompt_text": "Compute 5+5+5",
            "image_path": None,
            "prompt_ids": prompt_t0,
            "tool_declarations": SAMPLE_TOOLS,
        },
        {
            "id": "t1",
            "prompt_text": "Submit or loop",
            "image_path": None,
            "prompt_ids": prompt_t1,
            "tool_declarations": SAMPLE_TOOLS,
        },
    ]

    resp = vllm_train.run_multiturn_rollout_step(
        generate_fn=engine.generate_batch,
        tool_executor=_mock_tool,
        tokenize_fn=_tokenize_tool,
        global_step=1,
        policy_version=0,
        active_vllm_dir=None,
        step_prompts=step_prompts,
        reasoning_effort="0.2",
        group_size=2,
        seed=42,
        r3_mode="off",
        step_ipc_dir=tmp_path / "ipc",
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        max_tokens=16,
        max_length=128,
        max_turns=3,
        family="inkling2_loop",
    )

    assert len(turn_calls) == 3
    assert len(turn_calls[1]["inputs"]) == 2
    assert len(turn_calls[2]["inputs"]) == 2
    # Verify t0 c0: 3 turns, 2 tool calls, exact token concatenation & assistant_mask zeroing on tool tokens!
    c_t0_0 = resp["tasks"][0]["candidates"][0]
    assert c_t0_0["num_turns"] == 3
    assert c_t0_0["tool_calls_executed"] == 2
    assert c_t0_0["stop_reason"] == "final_answer"
    assert c_t0_0["final_text"] == "15"
    assert c_t0_0["token_ids"] == (
        [101, 102, INKLING_EOS_TOKEN_ID]
        + [900, 901, 902]
        + [103, 104, INKLING_EOS_TOKEN_ID]
        + [910, 911, 912, 913]
        + [105, INKLING_EOS_TOKEN_ID]
    )
    assert c_t0_0["assistant_mask"] == ([1, 1, 1] + [0, 0, 0] + [1, 1, 1] + [0, 0, 0, 0] + [1, 1])
    assert c_t0_0["old_logprobs"] == pytest.approx(
        [-0.2, -0.3, -0.1, 0.0, 0.0, 0.0, -0.25, -0.35, -0.05, 0.0, 0.0, 0.0, 0.0, -0.15, -0.02]
    )

    # Verify t0 c1: 1 turn, direct answer, all assistant_mask == 1
    c_t0_1 = resp["tasks"][0]["candidates"][1]
    assert c_t0_1["num_turns"] == 1
    assert c_t0_1["tool_calls_executed"] == 0
    assert c_t0_1["assistant_mask"] == [1, 1]

    # Verify t1 c0: tool returned done=True -> stopped at turn 0, NOT classified as truncated!
    c_t1_0 = resp["tasks"][1]["candidates"][0]
    assert c_t1_0["num_turns"] == 1
    assert c_t1_0["tool_calls_executed"] == 1
    assert c_t1_0["stop_reason"] == "tool_done"
    classified_done = vllm_train.classify_rollout_candidate(c_t1_0, family="inkling2_loop")
    assert classified_done["truncated"] is False
    assert classified_done["ended_cleanly"] is True
    assert classified_done["completion"] == "SUBMITTED_OK"

    # Verify score_task_candidates forwards trajectory metadata cleanly
    seen_meta: list[Any] = []

    def _meta_scorer(cand: Any) -> RewardCandidateResult:
        seen_meta.append((cand.candidate_id, cand.metadata))
        return RewardCandidateResult(
            candidate_id=cand.candidate_id,
            reward=1.0 if cand.completion == "SUBMITTED_OK" else 0.0,
            passed=cand.completion == "SUBMITTED_OK",
        )

    backend = InProcessRewardBackend(_meta_scorer, controls=[])
    scored_t1 = vllm_train.score_task_candidates(
        backend,
        task_id="t1",
        step=1,
        policy_version=0,
        candidates=resp["tasks"][1]["candidates"],
        identity_box={},
        family="inkling2_loop",
    )
    assert scored_t1[0]["reward"] == 1.0 and scored_t1[0]["passed"] is True
    assert seen_meta[0][1]["stop_reason"] == "tool_done"
    assert seen_meta[0][1]["tool_calls_executed"] == 1

    # Verify t1 c1: hit max_turns=3 without running a 3rd tool call or Turn 3
    c_t1_1 = resp["tasks"][1]["candidates"][1]
    assert c_t1_1["num_turns"] == 3
    assert c_t1_1["tool_calls_executed"] == 2
    assert c_t1_1["stop_reason"] == "max_turns"
    assert c_t1_1["assistant_mask"] == [1, 1, 0, 0, 1, 1, 0, 0, 1, 1]

    # Verify max_length stopping guard prevents exceeding budget
    turn_calls.clear()
    resp_tight = vllm_train.run_multiturn_rollout_step(
        generate_fn=engine.generate_batch,
        tool_executor=_mock_tool,
        tokenize_fn=_tokenize_tool,
        global_step=2,
        policy_version=0,
        active_vllm_dir=None,
        step_prompts=step_prompts,
        reasoning_effort="0.2",
        group_size=2,
        seed=42,
        r3_mode="off",
        step_ipc_dir=tmp_path / "ipc_tight",
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        max_tokens=16,
        max_length=9,  # prompt_t0 (3) + gen0 (3) + tool0 (3) == 9 >= max_length -> stops cleanly!
        max_turns=3,
        family="inkling2_loop",
    )
    # t0 c0 hits max_length before Turn 1 (3+3+3 == 9), while t1 c1 (4+2+2 == 8) gets clamped
    # to max_tokens=1 on Turn 1 and stops with stop_reason="length", never exceeding max_length=9.
    assert len(turn_calls) == 2
    assert len(turn_calls[1]["inputs"]) == 1
    assert resp_tight["tasks"][0]["candidates"][0]["stop_reason"] == "max_length"
    assert len(prompt_t0) + len(resp_tight["tasks"][0]["candidates"][0]["token_ids"]) <= 9
    assert resp_tight["tasks"][1]["candidates"][1]["stop_reason"] == "length"
    assert len(prompt_t1) + len(resp_tight["tasks"][1]["candidates"][1]["token_ids"]) == 9

    # Verify max_turns=1 executes exact single-turn path without invoking tool_executor
    single_calls = 0

    def _single_gen(req_body: dict[str, Any]) -> dict[str, Any]:
        nonlocal single_calls
        single_calls += 1
        assert "include_raw_text" not in req_body
        return {"status": "ok", "elapsed_seconds": 0.1, "throughput_tok_per_s": 10.0, "tasks": []}

    single_resp = vllm_train.run_multiturn_rollout_step(
        generate_fn=_single_gen,
        tool_executor=None,
        tokenize_fn=None,
        global_step=1,
        policy_version=0,
        active_vllm_dir=None,
        step_prompts=step_prompts,
        reasoning_effort="0.2",
        group_size=2,
        seed=42,
        r3_mode="off",
        step_ipc_dir=tmp_path / "ipc_single",
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        max_tokens=16,
        max_length=128,
        max_turns=1,
        family="inkling2_loop",
    )
    assert single_calls == 1 and single_resp["status"] == "ok"


# ---------------------------------------------------------------------------
# 5. Assistant-Only Masking in GRPO/KL Loss, Parity Gate, & CheckpointSafeR3
# ---------------------------------------------------------------------------


def test_dr_grpo_and_clipped_loss_zero_gradients_on_tool_tokens_and_parity_mask():
    torch = pytest.importorskip("torch")

    # Sequence: [A0, A1, TOOL0, TOOL1, TOOL2, A2, A3]
    mask = [1, 1, 0, 0, 0, 1, 1]
    # Put extreme finite values at masked (tool) positions to prove zero overflow & zero gradient
    new_temp = torch.tensor(
        [-0.8, -1.1, -95.0, 50.0, -80.0, -0.6, -0.9], dtype=torch.float32, requires_grad=True
    )
    old_temp = torch.tensor([-0.85, -1.05, 0.0, -100.0, 0.0, -0.65, -0.85], dtype=torch.float32)
    beh_lps = [-0.9, -1.0, 0.0, 0.0, 0.0, -0.6, -0.95]
    new_t1 = torch.tensor(
        [-1.0, -1.3, -120.0, 40.0, -90.0, -0.7, -1.2], dtype=torch.float32, requires_grad=True
    )
    ref_t1 = torch.tensor([-1.2, -1.1, 0.0, -40.0, 0.0, -0.9, -1.0], dtype=torch.float32)

    for token_norm in ("fixed_budget", "seq_mean"):
        for tis_mode in ("clipped", "off"):
            if new_temp.grad is not None:
                new_temp.grad.zero_()
            if new_t1.grad is not None:
                new_t1.grad.zero_()

            scaled_loss, metrics = vllm_train.dr_grpo_sequence_loss(
                new_logprobs_temp=new_temp,
                learner_old_logprobs_temp=old_temp,
                behavior_logprobs=beh_lps,
                new_logprobs_t1=new_t1,
                ref_logprobs_t1=ref_t1,
                advantage=0.75,
                kl_coef=0.05,
                clip_epsilon=0.2,
                tis_cap=2.0,
                tis_mode=tis_mode,
                token_norm=token_norm,
                max_tokens=16,
                batch_denom=4,
                assistant_mask=mask,
            )
            ref_metrics = vllm_train.dr_grpo_sequence_loss_reference(
                new_logprobs_temp=new_temp.detach().tolist(),
                learner_old_logprobs_temp=old_temp.tolist(),
                behavior_logprobs=beh_lps,
                new_logprobs_t1=new_t1.detach().tolist(),
                ref_logprobs_t1=ref_t1.tolist(),
                advantage=0.75,
                kl_coef=0.05,
                clip_epsilon=0.2,
                tis_cap=2.0,
                tis_mode=tis_mode,
                token_norm=token_norm,
                max_tokens=16,
                batch_denom=4,
                assistant_mask=mask,
            )
            for key in (
                "pg_loss",
                "kl_loss",
                "kl_ref_k3",
                "total_loss",
                "scaled_loss",
                "token_count",
            ):
                assert metrics[key] == pytest.approx(ref_metrics[key], rel=1e-5, abs=1e-6)
            assert metrics["token_count"] == 4.0

            scaled_loss.backward()
            assert new_temp.grad is not None and new_t1.grad is not None
            # Tool token positions (indices 2, 3, 4) MUST have EXACT 0.0 gradient!
            for tool_idx in (2, 3, 4):
                assert new_temp.grad[tool_idx].item() == 0.0
                assert new_t1.grad[tool_idx].item() == 0.0
            # Assistant token positions (indices 0, 1, 5, 6) MUST have non-zero gradients!
            for asst_idx in (0, 1, 5, 6):
                assert new_temp.grad[asst_idx].item() != 0.0
                assert new_t1.grad[asst_idx].item() != 0.0

    # Verify clipped_policy_loss in nlop.rl_lora.loss also zeroes interior masked tool tokens
    lp_new = torch.tensor([[-1.0, -1.2, 500.0, -500.0, -0.9, -1.1]], requires_grad=True)
    lp_old = torch.tensor([[-1.0, -1.2, -500.0, 500.0, -0.9, -1.1]])
    loss_cp, cp_metrics = clipped_policy_loss(
        lp_new, lp_old, [1.0], torch.tensor([[1, 1, 0, 0, 1, 1]])
    )
    loss_cp.backward()
    assert cp_metrics["completion_tokens"] == 4.0
    assert lp_new.grad[0, 2].item() == 0.0 and lp_new.grad[0, 3].item() == 0.0
    assert lp_new.grad[0, 0].item() == pytest.approx(-0.25)

    # Verify cross_engine_parity_diagnostics ignores tool tokens when mask is provided
    diag = cross_engine_parity_diagnostics(
        behavior_logprobs=[-1.0, -1.2, 0.0, 0.0, 0.0, -0.9, -1.1],
        learner_logprobs=[-1.0, -1.2, -9.5, -12.3, -7.7, -0.9, -1.1],
        config=OffPolicyCorrectionConfig(mode="strict_parity"),
        mask=mask,
    )
    assert diag["passed"] is True
    assert diag["tokens"] == 4
    assert diag["max_abs_error"] == 0.0

    # Verify VLLMRolloutCandidate exposes custom assistant_mask through completion_mask
    cand = VLLMRolloutCandidate(
        candidate_id="c0",
        policy_version=0,
        model_name="m",
        token_ids=[1, 2, 3, 4],
        old_logprobs=[-0.5, 0.0, 0.0, -0.4],
        raw_text="ok",
        parsed_trace=inkling.parse_inkling_thinking_trace("ok", prefilled_text=True),
        completion="ok",
        eos_observed=True,
        truncated=False,
        finish_reason="stop",
        stop_reason=None,
        prompt_token_ids=[10, 11],
        assistant_mask=[1, 0, 0, 1],
    )
    assert cand.completion_mask == [1, 0, 0, 1]
    assert cand.to_rl_candidate_dict()["completion_mask"] == [1, 0, 0, 1]


def test_multiturn_end_to_end_backward_with_checkpoint_safe_r3_replay_and_tool_gradient_zeroing(
    tmp_path: Path,
):
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    pytest.importorskip("peft")

    from tests.e2e.conftest import build_tiny_moe_bundle

    bundle = build_tiny_moe_bundle(
        num_experts=8,
        top_k=2,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=4,
        vocab_size=64,
        router_class_name="Inkling2LoopTopKRouter",
        scoring_func="sigmoid",
        num_passes=2,
        core_start=1,
        core_end=3,
        lora_rank=4,
        lora_dropout=0.0,
        attach_peft=True,
        seed=29,
    )
    model = bundle["model"]
    base_model = bundle["base_model"]
    layout = MoERoutingLayout(
        num_hidden_layers=4,
        core_start=1,
        core_end=3,
        num_passes=2,
        num_experts=8,
        num_experts_per_tok=2,
        nvfp4_layer_ids=(),
        mxfp8_layer_ids=(),
    )
    assert layout.num_layer_visits == 6

    r3 = CheckpointSafeR3(
        model,
        router_class_names=("Inkling2LoopTopKRouter",),
        scoring_func="sigmoid",
        require_routers=True,
    )
    assert r3.router_count == 4

    prompt_ids = [2, 3, 4, 5]
    turn0_gen = [10, 11, 12]  # ends with eos token id 12 (mock)
    tool0_toks = [40, 41, 42]  # environment tool output -> assistant_mask = 0!
    turn1_gen = [13, 14, 12]
    full_comp_tokens = turn0_gen + tool0_toks + turn1_gen
    full_assistant_mask = [1, 1, 1, 0, 0, 0, 1, 1, 1]

    prompt_batch = {
        "input_ids": torch.tensor([prompt_ids], dtype=torch.long),
        "attention_mask": torch.ones((1, len(prompt_ids)), dtype=torch.long),
    }
    prompt_entry = {
        "id": "mt-task-0",
        "prompt_text": "Compute tool value",
        "vllm_prompt": "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|><|message_user|><|content_text|>Compute tool value<|end_message|>",
        "image_path": None,
        "prompt_ids": prompt_ids,
        "batch": prompt_batch,
    }

    # Record exact router decisions & exact model logprobs on Turn 0 and Turn 1 to simulate vLLM
    model.eval()

    def _record_turn(p_ids: list[int], g_ids: list[int]) -> tuple[list[float], Any]:
        r3.start_record()
        p_dict = {
            "batch": {
                "input_ids": torch.tensor([p_ids], dtype=torch.long),
                "attention_mask": torch.ones((1, len(p_ids)), dtype=torch.long),
            }
        }
        with torch.no_grad():
            lp_t, _ = vllm_train.completion_logprobs_fast(
                model, p_dict, g_ids, temperature=1.0, device_transfer=lambda b: b
            )
        snap = r3.finalize_record()
        arr = np.asarray(
            r3_snapshot_to_vllm_routed_experts(
                snap, router_keys_by_layer=r3.router_indices, layout=layout
            ),
            dtype=np.uint8,
        )
        return lp_t.tolist(), arr

    lp0, routed0 = _record_turn(prompt_ids, turn0_gen)
    p1_ids = prompt_ids + turn0_gen + tool0_toks
    lp1, routed1 = _record_turn(p1_ids, turn1_gen)
    assert routed0.shape == (len(prompt_ids) + len(turn0_gen) - 1, 6, 2)
    assert routed1.shape == (len(p1_ids) + len(turn1_gen) - 1, 6, 2)

    # Mock vLLM worker driven through run_multiturn_rollout_step with real routed_experts .npy IPC!
    ipc_dir = tmp_path / "mt_r3_ipc"
    call_counter = 0

    def _mock_generate(req: dict[str, Any]) -> dict[str, Any]:
        nonlocal call_counter
        cur_call = call_counter
        call_counter += 1
        out_dir = Path(req["routed_ipc_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        if cur_call == 0:
            p_c0 = out_dir / "s0001_t0_c0.npy"
            p_c1 = out_dir / "s0001_t0_c1.npy"
            np.save(p_c0, routed0)
            np.save(p_c1, routed0)
            return {
                "status": "ok",
                "elapsed_seconds": 0.1,
                "total_output_tokens": 6,
                "throughput_tok_per_s": 60.0,
                "tasks": [
                    {
                        "task_id": "mt-task-0",
                        "prompt_token_ids": list(prompt_ids),
                        "candidates": [
                            {
                                "candidate_id": "s0001-v0000-mt-task-0-c0",
                                "token_ids": list(turn0_gen),
                                "old_logprobs": list(lp0),
                                "finish_reason": "stop",
                                "raw_text": (
                                    '<|message_model|>calc<|content_invoke_tool_json|>{"x":1}'
                                    "<|end_message|><|content_model_end_sampling|>"
                                ),
                                "routed_experts_path": str(p_c0),
                                "routed_experts_shape": list(routed0.shape),
                            },
                            {
                                "candidate_id": "s0001-v0000-mt-task-0-c1",
                                "token_ids": list(turn0_gen),
                                "old_logprobs": list(lp0),
                                "finish_reason": "stop",
                                "raw_text": (
                                    "<|message_model|><|content_text|>wrong"
                                    "<|end_message|><|content_model_end_sampling|>"
                                ),
                                "final_text": "wrong",
                                "has_content_text": True,
                                "routed_experts_path": str(p_c1),
                                "routed_experts_shape": list(routed0.shape),
                            },
                        ],
                    }
                ],
            }
        assert cur_call == 1
        p_t1 = out_dir / "s0001_t0_c0.npy"
        np.save(p_t1, routed1)
        return {
            "status": "ok",
            "elapsed_seconds": 0.1,
            "total_output_tokens": 3,
            "throughput_tok_per_s": 30.0,
            "tasks": [
                {
                    "task_id": req["tasks"][0]["task_id"],
                    "prompt_token_ids": list(p1_ids),
                    "candidates": [
                        {
                            "candidate_id": "cont-0",
                            "token_ids": list(turn1_gen),
                            "old_logprobs": list(lp1),
                            "finish_reason": "stop",
                            "raw_text": (
                                "<|message_model|><|content_text|>right"
                                "<|end_message|><|content_model_end_sampling|>"
                            ),
                            "final_text": "right",
                            "has_content_text": True,
                            "routed_experts_path": str(p_t1),
                            "routed_experts_shape": list(routed1.shape),
                        }
                    ],
                }
            ],
        }

    resp = vllm_train.run_multiturn_rollout_step(
        generate_fn=_mock_generate,
        tool_executor=lambda **_kw: {"ok": True, "output": "2", "done": False},
        tokenize_fn=lambda _txt: list(tool0_toks),
        global_step=1,
        policy_version=0,
        active_vllm_dir=None,
        step_prompts=[prompt_entry],
        reasoning_effort="0.2",
        group_size=2,
        seed=42,
        r3_mode="replay",
        step_ipc_dir=ipc_dir,
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        max_tokens=16,
        max_length=64,
        max_turns=3,
        family="inkling2_loop",
    )

    cand0 = resp["tasks"][0]["candidates"][0]
    cand1 = resp["tasks"][0]["candidates"][1]
    assert cand0["token_ids"] == full_comp_tokens
    assert cand0["assistant_mask"] == full_assistant_mask
    assert cand0["routed_experts_shape"] == [len(prompt_ids) + len(full_comp_tokens) - 1, 6, 2]

    # Run backward_and_step_batch with CheckpointSafeR3 replay + gradient checkpointing!
    base_model.use_checkpoint = True
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW(trainable.values(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _s: 1.0)

    captured_lp_grads: list[list[float]] = []

    def _recording_logprobs_fn(mdl: Any, pr: Any, toks: Any, *, temperature: float = 1.0):
        lp_temp, lp_t1 = vllm_train.completion_logprobs_fast(
            mdl, pr, toks, temperature=temperature, device_transfer=lambda b: b
        )
        if lp_temp.requires_grad:
            lp_temp.register_hook(lambda g: captured_lp_grads.append(g.detach().cpu().tolist()))
        return lp_temp, lp_t1

    bwd_res = vllm_train.backward_and_step_batch(
        model=model,
        trainable=trainable,
        optimizer=optimizer,
        scheduler=scheduler,
        valid_items=[(prompt_entry, cand0, 0.5), (prompt_entry, cand1, -0.5)],
        batch_denom=2,
        ref_mode="disable_adapter",
        r3=r3,
        r3_mode="replay",
        tis_mode="clipped",
        tis_cap=2.0,
        clip_epsilon=0.2,
        kl_coef=0.05,
        temperature=1.0,
        token_norm="seq_mean",
        max_tokens=16,
        max_grad_norm=1.0,
        off_policy_cfg=OffPolicyCorrectionConfig(mode="strict_parity"),
        parity_gate="fail",
        gradient_checkpointing=True,
        global_step=1,
        nonzero_var_groups=1,
        moe_layout=layout,
        logprobs_fn=_recording_logprobs_fn,
    )
    r3.remove()

    assert bwd_res["updated"] is True
    assert bwd_res["parity_passed"] is True
    assert bwd_res["beh_max_abs_err"] < 1e-4
    assert bwd_res["grad_norm"] > 0.0
    assert bwd_res["step_delta_l2"] > 0.0
    assert bwd_res["items_processed"] == 2
    assert math.isfinite(bwd_res["pg_loss"]) and math.isfinite(bwd_res["kl_ref_loss"])

    # Verify exact zero gradient wrt logprobs at the 3 <message_tool> positions (indices 3, 4, 5)!
    assert len(captured_lp_grads) == 2
    mt_cand_grad = captured_lp_grads[0]
    assert len(mt_cand_grad) == len(full_assistant_mask)
    for idx, m in enumerate(full_assistant_mask):
        if m == 0:
            assert mt_cand_grad[idx] == 0.0
        else:
            assert mt_cand_grad[idx] != 0.0


def test_completion_logprobs_fast_chunked_parity_and_gradients():
    torch = pytest.importorskip("torch")
    from nlop.rl_lora.vllm_train import completion_logprobs_fast

    torch.manual_seed(42)
    vocab = 37
    n_tok = 11
    tokens = [i % vocab for i in range(n_tok)]
    prompt = {
        "batch": {
            "input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long),
            "attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.long),
        }
    }

    for temp in (1.0, 0.5):
        raw_logits = torch.randn((1, n_tok, vocab), dtype=torch.float32, requires_grad=True)
        raw_logits_ref = raw_logits.detach().clone().requires_grad_(True)

        class _FakeModel:
            def __init__(self, out_logits):
                self.out_logits = out_logits

            def __call__(self, **_kwargs):
                return SimpleNamespace(logits=self.out_logits)

        lp_temp, lp_t1 = completion_logprobs_fast(
            _FakeModel(raw_logits),
            prompt,
            tokens,
            temperature=temp,
            device_transfer=lambda b: b,
            chunk_size=3,
        )
        # Reference unchunked computation
        tgt = torch.tensor(tokens, dtype=torch.long)
        ref_t1 = raw_logits_ref[0].log_softmax(-1).gather(-1, tgt[:, None]).squeeze(-1)
        ref_temp = (
            ref_t1
            if temp == 1.0
            else (raw_logits_ref[0] / temp).log_softmax(-1).gather(-1, tgt[:, None]).squeeze(-1)
        )

        assert torch.allclose(lp_t1, ref_t1, atol=1e-5, rtol=1e-5)
        assert torch.allclose(lp_temp, ref_temp, atol=1e-5, rtol=1e-5)

        weights = torch.linspace(0.5, 1.5, n_tok)
        ((lp_temp * weights).sum() + 0.1 * (lp_t1 * weights).sum()).backward()
        ((ref_temp * weights).sum() + 0.1 * (ref_t1 * weights).sum()).backward()
        assert raw_logits.grad is not None and raw_logits_ref.grad is not None
        assert torch.allclose(raw_logits.grad, raw_logits_ref.grad, atol=1e-5, rtol=1e-5)


def test_multiturn_pure_stdlib_import_boundary():
    probe = (
        "import importlib.util, sys\n"
        f"sys.path.insert(0, {str(SRC_ROOT)!r})\n"
        "for pkg in ('torch', 'numpy', 'peft', 'transformers', 'vllm', 'PIL', 'safetensors', 'wandb'):\n"
        "    assert importlib.util.find_spec(pkg) is None\n"
        "from nlop import inkling, data, model_families\n"
        "from nlop.rewards import protocol, server\n"
        "from nlop.rl_lora import vllm_backend, vllm_worker, vllm_train\n"
        "from nlop.sft_lora import train as sft_train\n"
        "from nlop.node_lora import fsdp_sft\n"
        "assert inkling.parse_inkling_tool_call('<|message_model|>f<|content_invoke_tool_json|>{}<|end_message|>').name == 'f'\n"
        "assert protocol.normalize_tool_request({'tool_name':'f','args':{},'task_id':'t','turn':0})['turn'] == 0\n"
        "print('STDLIB_MULTITURN_OK')\n"
    )
    out = subprocess.check_output([sys.executable, "-I", "-S", "-c", probe], text=True)
    assert out.strip().endswith("STDLIB_MULTITURN_OK")
