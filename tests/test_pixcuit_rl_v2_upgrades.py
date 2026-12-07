"""Unit & integration tests for PixCuit RL v2 operator upgrades:
- Stateful tool sessions (`rollout_id` forwarding + best-effort `/cleanup_rollout`)
- Per-row `max_turns` & `reasoning_effort` in heterogeneous GRPO batches
- `--dump-top-rollouts-every` Stage-3 on-policy SFT trajectory dumping
- `--enable-tower-connector-lora` for Qwen4 vision-merger LoRA in `build_vllm_serve_command`
"""

from __future__ import annotations

import base64
import json
import struct
import zlib
from pathlib import Path
from typing import Any

import pytest

from nlop.model_families import QWEN4_MOE_ADAPTER, resolve_model_family
from nlop.node_lora.fsdp_grpo import (
    arguments as grpo_arguments,
)
from nlop.node_lora.fsdp_grpo import (
    build_node_grpo_identity,
    dump_top_rollouts_for_step,
    resolve_row_max_turns,
    resolve_row_reasoning_effort,
    run_node_multiturn_rollout_step,
)
from nlop.node_lora.vllm_rust_client import (
    VLLMRustClient,
    VLLMRustClientConfig,
    build_vllm_serve_command,
)
from nlop.rewards.client import InProcessRewardBackend
from nlop.rewards.protocol import (
    RewardRequestError,
    normalize_cleanup_rollout_request,
    normalize_tool_request,
)
from nlop.rewards.server import RewardServer, dispatch_http_request
from nlop.rl_lora.vllm_train import (
    ToolHTTPClient,
    _collect_valid_step_items,
    _invoke_tool_callback,
)


def _tiny_png_bytes() -> bytes:
    def _chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return (
            struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0)
    raw = (b"\x00" + b"\x10\x20\x30" * 2) * 2
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw))
        + _chunk(b"IEND", b"")
    )


# ---------------------------------------------------------------------------
# 1. Stateful tool sessions: rollout_id + /cleanup_rollout
# ---------------------------------------------------------------------------


def test_tool_request_rollout_id_and_cleanup_protocol_and_server():
    # Protocol normalization preserves optional rollout_id & omits when unset
    req_plain = normalize_tool_request(
        {"tool_name": "sim", "args": {"x": 1}, "task_id": "t1", "turn": 0}
    )
    assert "rollout_id" not in req_plain
    req_stateful = normalize_tool_request(
        {
            "tool_name": "sim",
            "args": {"x": 1},
            "task_id": "t1",
            "turn": 0,
            "rollout_id": " step-000001-t1-c000 ",
        }
    )
    assert req_stateful["rollout_id"] == "step-000001-t1-c000"
    with pytest.raises(RewardRequestError, match="rollout_id"):
        normalize_tool_request(
            {"tool_name": "sim", "args": {}, "task_id": "t1", "turn": 0, "rollout_id": "   "}
        )

    assert normalize_cleanup_rollout_request({"rollout_id": "r1"}) == ["r1"]
    assert normalize_cleanup_rollout_request({"rollout_ids": ["r1", "r2", "r1"]}) == ["r1", "r2"]
    assert normalize_cleanup_rollout_request({"rollout_id": "r0", "rollout_ids": ["r1", "r0"]}) == [
        "r0",
        "r1",
    ]
    assert normalize_cleanup_rollout_request({}) == []
    with pytest.raises(RewardRequestError, match="rollout_ids"):
        normalize_cleanup_rollout_request({"rollout_ids": "not-a-list"})
    with pytest.raises(RewardRequestError, match="rollout_id"):
        normalize_cleanup_rollout_request({"rollout_id": 123})

    # Stateful executor accepting rollout_id + batch cleanup_rollout(rollout_ids=...)
    class StatefulExecutor:
        def __init__(self) -> None:
            self.sessions: dict[str, int] = {}
            self.cleaned_batches: list[list[str]] = []

        def execute_tool(
            self,
            *,
            tool_name: str,
            args: dict[str, Any],
            task_id: str,
            turn: int,
            rollout_id: str | None = None,
        ) -> dict[str, Any]:
            key = rollout_id or f"{task_id}:default"
            self.sessions[key] = self.sessions.get(key, 0) + 1
            return {"ok": True, "output": f"{tool_name}:{key}:count={self.sessions[key]}"}

        def cleanup_rollout(self, rollout_ids: list[str]) -> dict[str, Any]:
            self.cleaned_batches.append(list(rollout_ids))
            cleaned = sum(1 for rid in rollout_ids if self.sessions.pop(rid, None) is not None)
            return {"ok": True, "cleaned": cleaned}

    exec_obj = StatefulExecutor()
    srv = RewardServer(
        scorer=lambda c: {"reward": 1.0, "passed": True},
        tool_executor=exec_obj,
        auth_token="secret-token-for-test-1234",
    )

    auth_hdr = {"Authorization": "Bearer secret-token-for-test-1234"}
    st_unauth, _, _ = dispatch_http_request(
        srv,
        method="POST",
        path="/cleanup_rollout",
        body=json.dumps({"rollout_ids": ["r1"]}).encode("utf-8"),
        auth_token=srv.auth_token,
    )
    assert st_unauth == 401

    st1, _, raw1 = dispatch_http_request(
        srv,
        method="POST",
        path="/execute_tool",
        headers=auth_hdr,
        body=json.dumps(
            {
                "tool_name": "run_sim",
                "args": {},
                "task_id": "t1",
                "turn": 0,
                "rollout_id": "r-alpha",
            }
        ).encode("utf-8"),
        auth_token=srv.auth_token,
    )
    assert st1 == 200
    assert json.loads(raw1)["output"] == "run_sim:r-alpha:count=1"
    assert "r-alpha" in exec_obj.sessions

    st_cl, _, raw_cl = dispatch_http_request(
        srv,
        method="POST",
        path="/v1/cleanup_rollout",
        headers=auth_hdr,
        body=json.dumps({"rollout_ids": ["r-alpha", "r-missing"]}).encode("utf-8"),
        auth_token=srv.auth_token,
    )
    assert st_cl == 200
    assert json.loads(raw_cl) == {"ok": True, "cleaned": 1}
    assert exec_obj.sessions == {}
    assert exec_obj.cleaned_batches == [["r-alpha", "r-missing"]]

    # Legacy 4-arg executor without rollout_id or cleanup_rollout stays 100% compatible
    legacy_calls: list[tuple[str, str, int]] = []

    def legacy_tool(tool_name: str, args: dict[str, Any], task_id: str, turn: int):
        legacy_calls.append((tool_name, task_id, turn))
        return {"ok": True, "output": "legacy-ok"}

    srv_legacy = RewardServer(
        scorer=lambda c: {"reward": 1.0, "passed": True},
        tool_executor=legacy_tool,
    )
    st_leg, _, raw_leg = dispatch_http_request(
        srv_legacy,
        method="POST",
        path="/execute_tool",
        body=json.dumps(
            {
                "tool_name": "sim",
                "args": {},
                "task_id": "t1",
                "turn": 0,
                "rollout_id": "r-ignored-by-legacy",
            }
        ).encode("utf-8"),
    )
    assert st_leg == 200
    assert json.loads(raw_leg)["output"] == "legacy-ok"
    assert legacy_calls == [("sim", "t1", 0)]

    st_leg_cl, _, raw_leg_cl = dispatch_http_request(
        srv_legacy,
        method="POST",
        path="/cleanup_rollout",
        body=json.dumps({"rollout_ids": ["r-ignored-by-legacy"]}).encode("utf-8"),
    )
    assert st_leg_cl == 200
    assert json.loads(raw_leg_cl) == {"ok": True, "cleaned": 0}

    # Single-rollout_id cleanup signature cleanup_rollout(rollout_id=...)
    class SingleCleanupExecutor:
        def __init__(self) -> None:
            self.cleaned: list[str] = []

        def execute_tool(self, tool_name: str, args: dict[str, Any], task_id: str, turn: int):
            return {"ok": True, "output": "ok"}

        def cleanup_rollout(self, rollout_id: str) -> bool:
            self.cleaned.append(rollout_id)
            return True

    single_exec = SingleCleanupExecutor()
    srv_single = RewardServer(
        scorer=lambda c: {"reward": 1.0, "passed": True}, tool_executor=single_exec
    )
    res_single = srv_single.cleanup_rollout({"rollout_ids": ["a", "b"]})
    assert res_single == {"ok": True, "cleaned": 2}
    assert single_exec.cleaned == ["a", "b"]


def test_invoke_tool_callback_and_tool_http_client_rollout_id_and_cleanup():
    # 1. Legacy 4-arg callable does NOT receive rollout_id
    seen_legacy: list[tuple[Any, ...]] = []

    def fn_4arg(tool_name: str, args: dict[str, Any], task_id: str, turn: int):
        seen_legacy.append((tool_name, args, task_id, turn))
        return {"ok": True, "output": "4arg"}

    out4 = _invoke_tool_callback(
        fn_4arg, tool_name="t", args={"a": 1}, task_id="task1", turn=2, rollout_id="rid-1"
    )
    assert out4["output"] == "4arg"
    assert seen_legacy == [("t", {"a": 1}, "task1", 2)]

    # 2. 5-arg callable and **kwargs callable receive rollout_id
    seen_5arg: list[str | None] = []

    def fn_5arg(
        tool_name: str, args: dict[str, Any], task_id: str, turn: int, rollout_id: str | None = None
    ):
        seen_5arg.append(rollout_id)
        return {"ok": True, "output": f"rid={rollout_id}"}

    out5 = _invoke_tool_callback(
        fn_5arg, tool_name="t", args={}, task_id="task1", turn=0, rollout_id="rid-2"
    )
    assert out5["output"] == "rid=rid-2"
    assert seen_5arg == ["rid-2"]

    # 3. ToolHTTPClient over real loopback RewardServer
    sessions: dict[str, int] = {}

    class LiveExecutor:
        def execute_tool(
            self,
            *,
            tool_name: str,
            args: dict[str, Any],
            task_id: str,
            turn: int,
            rollout_id: str | None = None,
        ) -> dict[str, Any]:
            assert rollout_id is not None
            sessions[rollout_id] = sessions.get(rollout_id, 0) + 1
            return {"ok": True, "output": f"n={sessions[rollout_id]}"}

        def cleanup_rollout(self, rollout_ids: list[str]) -> dict[str, Any]:
            cleaned = sum(1 for rid in rollout_ids if sessions.pop(rid, None) is not None)
            return {"ok": True, "cleaned": cleaned}

    with RewardServer(
        scorer=lambda c: {"reward": 1.0, "passed": True},
        tool_executor=LiveExecutor(),
        host="127.0.0.1",
        port=0,
    ) as srv:
        srv.start()
        client = ToolHTTPClient(srv.url, timeout=10.0)
        r1 = client.execute_tool(
            tool_name="sim", args={}, task_id="t1", turn=0, rollout_id="sess-A"
        )
        r2 = client.execute_tool(
            tool_name="sim", args={}, task_id="t1", turn=1, rollout_id="sess-A"
        )
        assert r1["output"] == "n=1" and r2["output"] == "n=2"
        assert sessions == {"sess-A": 2}
        cl = client.cleanup_rollout(["sess-A"])
        assert cl == {"ok": True, "cleaned": 1}
        assert sessions == {}

    # 4. ToolHTTPClient.cleanup_rollout absorbs 404 and transport failures gracefully
    client_404 = ToolHTTPClient(
        "http://127.0.0.1:9999",
        transport=lambda _m, _u, _h, _b, _t: (404, b'{"error":"not_found"}'),
    )
    assert client_404.cleanup_rollout(["r1", "r2"]) == {
        "ok": False,
        "cleaned": 0,
        "http_status": 404,
    }

    def _boom(*_args: Any) -> tuple[int, bytes]:
        raise OSError("connection refused")

    client_err = ToolHTTPClient("http://127.0.0.1:9999", transport=_boom)
    assert client_err.cleanup_rollout(["r1"]) == {"ok": False, "cleaned": 0}


def test_run_node_multiturn_rollout_step_stateful_sessions_and_cleanup(tmp_path: Path):
    """End-to-end stateful rollout_id propagation across turns + best-effort cleanup."""

    class MockVLLM:
        def __init__(self) -> None:
            self.call_idx = 0

        def generate_batch(self, tasks: list[dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
            self.call_idx += 1
            out_tasks = []
            if self.call_idx == 1:
                for t in tasks:
                    cands = []
                    for c_idx in range(kwargs["group_size"]):
                        raw = (
                            '<tool_call>\n{"name": "inc", "arguments": {"delta": '
                            f"{c_idx + 1}"
                            "}}\n</tool_call><|im_end|>"
                        )
                        cands.append(
                            {
                                "candidate_id": f"step-000001-{t['task_id']}-c{c_idx:03d}",
                                "token_ids": [100 + c_idx, 248046],
                                "old_logprobs": [-0.1, -0.1],
                                "raw_text": raw,
                                "final_text": raw,
                                "completion": raw,
                                "finish_reason": "stop",
                                "truncated": False,
                                "truncated_in_thinking": False,
                            }
                        )
                    out_tasks.append(
                        {
                            "task_id": t["task_id"],
                            "prompt_token_ids": [1, 2, 3],
                            "candidates": cands,
                        }
                    )
            else:
                for t in tasks:
                    raw = "Final answer.<|im_end|>"
                    out_tasks.append(
                        {
                            "task_id": t["task_id"],
                            "prompt_token_ids": list(t["expected_prompt_token_ids"]),
                            "candidates": [
                                {
                                    "candidate_id": f"{t['task_id']}-c000",
                                    "token_ids": [200, 248046],
                                    "old_logprobs": [-0.2, -0.2],
                                    "raw_text": raw,
                                    "final_text": "Final answer.",
                                    "completion": "Final answer.",
                                    "finish_reason": "stop",
                                    "truncated": False,
                                    "truncated_in_thinking": False,
                                }
                            ],
                        }
                    )
            return {
                "tasks": out_tasks,
                "elapsed_seconds": 0.1,
                "total_completion_tokens": 4,
                "throughput_tok_per_s": 40.0,
            }

    seen_tool_calls: list[tuple[str | None, int, int]] = []
    cleaned_ids: list[list[str]] = []

    class SessionTool:
        def __init__(self) -> None:
            self.totals: dict[str, int] = {}

        def execute_tool(
            self,
            *,
            tool_name: str,
            args: dict[str, Any],
            task_id: str,
            turn: int,
            rollout_id: str | None = None,
        ) -> dict[str, Any]:
            assert rollout_id is not None
            self.totals[rollout_id] = self.totals.get(rollout_id, 0) + int(args["delta"])
            seen_tool_calls.append((rollout_id, turn, self.totals[rollout_id]))
            return {"ok": True, "output": f"total={self.totals[rollout_id]}"}

        def cleanup_rollout(self, rollout_ids: list[str]) -> dict[str, Any]:
            cleaned_ids.append(list(rollout_ids))
            return {"ok": True, "cleaned": len(rollout_ids)}

    step_prompts = [{"id": "taskA", "prompt_text": "Solve", "prompt_ids": [1, 2, 3]}]
    res = run_node_multiturn_rollout_step(
        vllm_client=MockVLLM(),
        tool_executor=SessionTool(),
        tokenize_fn=lambda s: [50, 51],
        step_prompts=step_prompts,
        adapter_name="policy-v000000",
        group_size=2,
        policy_version=0,
        global_step=1,
        max_tokens=128,
        max_length=1024,
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        reasoning_effort="low",
        stop_token_ids=(248046,),
        return_routed_experts=False,
        step_ipc_dir=tmp_path / "ipc",
        max_concurrency=2,
        seed=42,
        max_turns=3,
        family="qwen4_moe",
    )
    assert len(res["tasks"][0]["candidates"]) == 2
    assert seen_tool_calls == [
        ("step-000001-taskA-c000", 0, 1),
        ("step-000001-taskA-c001", 0, 2),
    ]
    assert cleaned_ids == [["step-000001-taskA-c000", "step-000001-taskA-c001"]]

    # Legacy HTTP server returning 404 on /cleanup_rollout must NOT fail the rollout step
    http_paths: list[str] = []

    def _legacy_http_transport(
        _method: str, url: str, _headers: dict[str, str], body: bytes, _timeout: float
    ) -> tuple[int, bytes]:
        path = "/" + url.split("/", 3)[-1]
        http_paths.append(path)
        if path == "/cleanup_rollout":
            return 404, b'{"error":"not_found"}'
        payload = json.loads(body.decode("utf-8"))
        assert "rollout_id" in payload
        return 200, json.dumps({"ok": True, "output": f"echo:{payload['rollout_id']}"}).encode()

    legacy_http = ToolHTTPClient("http://127.0.0.1:8788", transport=_legacy_http_transport)
    res_legacy = run_node_multiturn_rollout_step(
        vllm_client=MockVLLM(),
        tool_executor=legacy_http,
        tokenize_fn=lambda s: [50, 51],
        step_prompts=step_prompts,
        adapter_name="policy-v000000",
        group_size=2,
        policy_version=0,
        global_step=1,
        max_tokens=128,
        max_length=1024,
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        reasoning_effort="low",
        stop_token_ids=(248046,),
        return_routed_experts=False,
        step_ipc_dir=tmp_path / "ipc2",
        max_concurrency=2,
        seed=42,
        max_turns=3,
        family="qwen4_moe",
    )
    assert len(res_legacy["tasks"][0]["candidates"]) == 2
    assert "/execute_tool" in http_paths
    assert "/cleanup_rollout" in http_paths


# ---------------------------------------------------------------------------
# 2. Per-row max_turns & reasoning_effort in heterogeneous GRPO batches
# ---------------------------------------------------------------------------


def test_resolve_row_max_turns_and_reasoning_effort():
    assert resolve_row_max_turns({}, default_max_turns=10) == 10
    assert resolve_row_max_turns({"max_turns": 1}, default_max_turns=10) == 1
    assert resolve_row_max_turns({"max_turns": 4}, default_max_turns=10) == 4
    assert resolve_row_max_turns({"max_turns": 25}, default_max_turns=10) == 10
    assert resolve_row_max_turns({"max_turns": 0}, default_max_turns=10) == 1
    assert resolve_row_max_turns({"max_turns": -5}, default_max_turns=10) == 1
    with pytest.raises(ValueError, match="max_turns"):
        resolve_row_max_turns({"id": "bad", "max_turns": "4"}, default_max_turns=10)
    with pytest.raises(ValueError, match="max_turns"):
        resolve_row_max_turns({"id": "bad", "max_turns": True}, default_max_turns=10)

    assert (
        resolve_row_reasoning_effort({}, family=QWEN4_MOE_ADAPTER, default_reasoning_effort="low")
        == "low"
    )
    assert (
        resolve_row_reasoning_effort(
            {"reasoning_effort": "medium"}, family=QWEN4_MOE_ADAPTER, default_reasoning_effort="low"
        )
        == "high"
    )
    assert (
        resolve_row_reasoning_effort(
            {"reasoning_effort": "off"}, family=QWEN4_MOE_ADAPTER, default_reasoning_effort="low"
        )
        == "off"
    )
    glm5 = resolve_model_family("glm5_next")
    assert (
        resolve_row_reasoning_effort(
            {"reasoning_effort": "HIGH"}, family=glm5, default_reasoning_effort="low"
        )
        == "high"
    )


def test_heterogeneous_batch_per_row_max_turns_and_reasoning_effort(tmp_path: Path):
    """Single batch mixing 1-turn anchor (off), 3-turn task (low), and 5-turn visual task (high)."""
    img_path = tmp_path / "obs.png"
    img_path.write_bytes(_tiny_png_bytes())

    sent_payloads: list[tuple[str, dict[str, Any]]] = []
    # Track turn counts per task so taskC terminates on turn 4 (5th turn)
    turn_calls_by_prefix: dict[str, int] = {}

    def _mock_vllm_transport(
        method: str, url: str, _headers: dict[str, str], body: bytes | None, _timeout: float
    ) -> tuple[int, bytes]:
        assert method == "POST" and body is not None
        endpoint = "/" + url.split("/", 3)[-1]
        payload = json.loads(body.decode("utf-8"))
        sent_payloads.append((endpoint, payload))

        if endpoint == "/v1/chat/completions":
            msgs = payload["messages"]
            # Identify task from initial user prompt text
            user_text = ""
            for m in msgs:
                if m.get("role") == "user":
                    c = m["content"]
                    user_text = (
                        c
                        if isinstance(c, str)
                        else " ".join(p.get("text", "") for p in c if isinstance(p, dict))
                    )
                    break
            key = user_text.strip()
            call_num = turn_calls_by_prefix.get(key, 0)
            turn_calls_by_prefix[key] = call_num + 1

            # Determine expected prompt_token_ids length from messages count
            if key == "PROMPT_A":
                p_ids = [10, 11]
                raw = '<tool_call>\n{"name": "calc", "arguments": {}}\n</tool_call><|im_end|>'
                toks = [101, 248046]
            elif key == "PROMPT_B":
                p_ids = [20, 21]
                raw = '<tool_call>\n{"name": "calc", "arguments": {}}\n</tool_call><|im_end|>'
                toks = [201, 248046]
            else:
                # PROMPT_C: turn 0 emits render_layout (returns image -> subsequent turns hit chat!)
                if call_num == 0:
                    p_ids = [30, 31]
                    raw = '<tool_call>\n{"name": "render", "arguments": {}}\n</tool_call><|im_end|>'
                    toks = [301, 248046]
                elif call_num < 4:
                    # Continuation after tool image: length grows by 2 (asst) + 3 (tool) each turn
                    p_ids = [30, 31] + [301, 248046, 50, 51, 52] * call_num
                    raw = '<tool_call>\n{"name": "render", "arguments": {}}\n</tool_call><|im_end|>'
                    toks = [301, 248046]
                else:
                    p_ids = [30, 31] + [301, 248046, 50, 51, 52] * call_num
                    raw = "DONE_C<|im_end|>"
                    toks = [399, 248046]

            resp = {
                "prompt_token_ids": p_ids,
                "choices": [
                    {
                        "message": {"content": raw},
                        "token_ids": toks,
                        "finish_reason": "stop",
                        "logprobs": {"token_logprobs": [-0.1] * len(toks)},
                    }
                    for _ in range(payload["n"])
                ],
            }
            return 200, json.dumps(resp).encode("utf-8")

        # Text-only continuation via /v1/completions (Task B)
        p_ids = list(payload["prompt"])
        raw = '<tool_call>\n{"name": "calc", "arguments": {}}\n</tool_call><|im_end|>'
        toks = [201, 248046]
        resp = {
            "prompt_token_ids": p_ids,
            "choices": [
                {
                    "text": raw,
                    "token_ids": toks,
                    "finish_reason": "stop",
                    "logprobs": {"token_logprobs": [-0.1] * len(toks)},
                }
            ],
        }
        return 200, json.dumps(resp).encode("utf-8")

    vllm_client = VLLMRustClient(
        VLLMRustClientConfig(
            base_url="http://127.0.0.1:8000",
            base_model="qwen4-moe",
            model_family="qwen4_moe",
            max_concurrency=1,
        ),
        transport=_mock_vllm_transport,
    )

    tool_calls_by_task: dict[str, int] = {}

    def _tool_exec(
        *, tool_name: str, args: dict[str, Any], task_id: str, turn: int, rollout_id: str
    ) -> dict[str, Any]:
        tool_calls_by_task[task_id] = tool_calls_by_task.get(task_id, 0) + 1
        if tool_name == "render":
            return {
                "ok": True,
                "output": f"rendered turn {turn}",
                "image_base64": base64.b64encode(_tiny_png_bytes()).decode("ascii"),
            }
        return {"ok": True, "output": f"calc turn {turn}"}

    step_prompts = [
        {
            "id": "task_anchor_1turn",
            "prompt_text": "PROMPT_A",
            "prompt_ids": [10, 11],
            "max_turns": 1,
            "reasoning_effort": "off",
        },
        {
            "id": "task_mid_3turn",
            "prompt_text": "PROMPT_B",
            "prompt_ids": [20, 21],
            "max_turns": 3,
            "reasoning_effort": "low",
        },
        {
            "id": "task_deep_visual",
            "prompt_text": "PROMPT_C",
            "prompt_ids": [30, 31],
            "max_turns": 12,  # Clamped to global max_turns=8
            "reasoning_effort": "medium",  # Normalized to "high" for qwen4_moe
        },
    ]

    result = run_node_multiturn_rollout_step(
        vllm_client=vllm_client,
        tool_executor=_tool_exec,
        tokenize_fn=lambda _s: [50, 51, 52],
        encode_tool_obs_fn=lambda _s, _imgs: [50, 51, 52],
        step_prompts=step_prompts,
        adapter_name="policy-v000000",
        group_size=1,
        policy_version=0,
        global_step=1,
        max_tokens=128,
        max_length=2048,
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        reasoning_effort="low",
        stop_token_ids=(248046,),
        return_routed_experts=False,
        step_ipc_dir=tmp_path / "ipc_het",
        max_concurrency=1,
        seed=42,
        max_turns=8,
        family="qwen4_moe",
    )

    by_id = {t["task_id"]: t["candidates"][0] for t in result["tasks"]}

    # Task A: clamped/set to 1 turn -> ZERO tool calls executed despite emitting a tool call!
    cand_a = by_id["task_anchor_1turn"]
    assert cand_a["num_turns"] == 1
    assert cand_a["tool_calls_executed"] == 0
    assert cand_a["stop_reason"] == "max_turns"
    assert tool_calls_by_task.get("task_anchor_1turn", 0) == 0

    # Task B: max_turns=3 -> 3 assistant turns, 2 tool calls, stopped by per-row max_turns
    cand_b = by_id["task_mid_3turn"]
    assert cand_b["num_turns"] == 3
    assert cand_b["tool_calls_executed"] == 2
    assert cand_b["stop_reason"] == "max_turns"

    # Task C: max_turns=12 (clamped to 8) -> ran 5 turns and finished cleanly
    cand_c = by_id["task_deep_visual"]
    assert cand_c["num_turns"] == 5
    assert cand_c["tool_calls_executed"] == 4
    assert cand_c["stop_reason"] == "final_answer"

    # Verify exact per-row chat_template_kwargs.reasoning_effort on turn 0 AND multimodal continuations!
    chat_payloads = [p for ep, p in sent_payloads if ep == "/v1/chat/completions"]
    assert len(chat_payloads) >= 7  # 3 turn-0 + 4 multimodal continuations for Task C
    assert chat_payloads[0]["chat_template_kwargs"] == {"reasoning_effort": "off"}
    assert chat_payloads[1]["chat_template_kwargs"] == {"reasoning_effort": "low"}
    assert chat_payloads[2]["chat_template_kwargs"] == {"reasoning_effort": "high"}
    for cont_payload in chat_payloads[3:]:
        assert cont_payload["chat_template_kwargs"] == {"reasoning_effort": "high"}


# ---------------------------------------------------------------------------
# 3. --dump-top-rollouts-every CLI, identity invariance, and atomic JSONL
# ---------------------------------------------------------------------------


def test_dump_top_rollouts_every_cli_and_jsonl(tmp_path: Path):
    base_argv = [
        "--model",
        "qwen4-moe",
        "--model-family",
        "qwen4_moe",
        "--output-dir",
        str(tmp_path / "out"),
        "--data-dir",
        str(tmp_path / "data"),
    ]
    args_default = grpo_arguments(base_argv)
    assert args_default.dump_top_rollouts_every == 0

    args_every5 = grpo_arguments([*base_argv, "--dump-top-rollouts-every", "5"])
    assert args_every5.dump_top_rollouts_every == 5

    # Changing --dump-top-rollouts-every must NOT break checkpoint resume identity
    id_default = build_node_grpo_identity(
        args_default,
        curriculum_sha256="a" * 64,
        ref_mode="disable_adapter",
        init_adapter_sha256=None,
        lora_rank=16,
        lora_alpha=32,
        target_modules=["q_proj"],
        model_family="qwen4_moe",
        effective_r3_mode="replay",
        world_size=2,
    )
    id_every5 = build_node_grpo_identity(
        args_every5,
        curriculum_sha256="a" * 64,
        ref_mode="disable_adapter",
        init_adapter_sha256=None,
        lora_rank=16,
        lora_alpha=32,
        target_modules=["q_proj"],
        model_family="qwen4_moe",
        effective_r3_mode="replay",
        world_size=2,
    )
    assert id_default == id_every5

    with pytest.raises(SystemExit):
        grpo_arguments([*base_argv, "--dump-top-rollouts-every", "-1"])

    # Verify _collect_valid_step_items produces scored_items consumed by dump_top_rollouts_for_step
    def _scorer(cand: Any) -> dict[str, Any]:
        if "PERFECT" in cand.completion:
            return {"reward": 1.0, "passed": True, "metrics": {"drc": 1.0}}
        if "HIGH_UNPASSED" in cand.completion:
            return {"reward": 0.992, "passed": False, "metrics": {"drc": 0.99}}
        if "PASSED_085" in cand.completion:
            return {"reward": 0.85, "passed": True, "metrics": {"drc": 1.0}}
        return {"reward": 0.2, "passed": False, "metrics": {"drc": 0.0}}

    backend = InProcessRewardBackend(_scorer)
    step_prompts = [
        {
            "id": "t1",
            "prompt_text": "Design a directional coupler.",
            "prompt_ids": [1, 2],
            "level": 2,
            "reasoning_effort": "high",
        }
    ]
    vllm_tasks = [
        {
            "task_id": "t1",
            "prompt_token_ids": [1, 2],
            "candidates": [
                {
                    "candidate_id": "c0",
                    "token_ids": [10, 248046],
                    "old_logprobs": [-0.1, -0.1],
                    "raw_text": "<think>ok</think>\nLOW_FAIL<|im_end|>",
                    "finish_reason": "stop",
                    "truncated": False,
                },
                {
                    "candidate_id": "c1",
                    "token_ids": [11, 248046],
                    "old_logprobs": [-0.1, -0.1],
                    "raw_text": "<think>ok</think>\nPASSED_085<|im_end|>",
                    "finish_reason": "stop",
                    "truncated": False,
                },
                {
                    "candidate_id": "c2",
                    "token_ids": [12, 248046],
                    "old_logprobs": [-0.1, -0.1],
                    "raw_text": "<think>ok</think>\nPERFECT<|im_end|>",
                    "finish_reason": "stop",
                    "truncated": False,
                    "num_turns": 3,
                    "tool_calls_executed": 2,
                    "turns": [{"turn": 0, "raw_text": "t0"}],
                },
                {
                    "candidate_id": "c3",
                    "token_ids": [13, 248046],
                    "old_logprobs": [-0.1, -0.1],
                    "raw_text": "<think>ok</think>\nHIGH_UNPASSED<|im_end|>",
                    "finish_reason": "stop",
                    "truncated": False,
                },
            ],
        }
    ]
    scored_pack = _collect_valid_step_items(
        step_prompts=step_prompts,
        vllm_tasks=vllm_tasks,
        reward_backend=backend,
        global_step=10,
        policy_version=4,
        advantage_norm="dr_grpo",
        on_control_fault="abort",
        max_consecutive_control_faults=2,
        identity_box={"evaluator_identity": None},
        consecutive_control_faults=0,
        family="qwen4_moe",
    )
    assert len(scored_pack["scored_items"]) == 4

    out_jsonl = tmp_path / "out" / "top_rollouts.jsonl"
    # Cap to 2 -> keeps c2 (1.0) and c3 (0.992), skips c0 (0.2) and caps c1 (0.85)
    n1 = dump_top_rollouts_for_step(
        out_jsonl,
        scored_items=scored_pack["scored_items"],
        global_step=10,
        policy_version=4,
        max_per_step=2,
    )
    assert n1 == 2

    # Second append on step 20 without cap preserves earlier records and includes passed 0.85!
    n2 = dump_top_rollouts_for_step(
        out_jsonl,
        scored_items=scored_pack["scored_items"],
        global_step=20,
        policy_version=9,
        max_per_step=16,
    )
    assert n2 == 3

    records = [
        json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line
    ]
    assert len(records) == 5
    assert [r["candidate_id"] for r in records[:2]] == ["c2", "c3"]
    assert records[0]["step"] == 10
    assert records[0]["policy_version"] == 4
    assert records[0]["reward"] == 1.0
    assert records[0]["passed"] is True
    assert records[0]["completion"] == "PERFECT"
    assert records[0]["num_turns"] == 3
    assert records[0]["tool_calls_executed"] == 2
    assert records[0]["reasoning_effort"] == "high"
    assert [r["candidate_id"] for r in records[2:]] == ["c2", "c3", "c1"]
    assert (
        records[4]["step"] == 20 and records[4]["passed"] is True and records[4]["reward"] == 0.85
    )


# ---------------------------------------------------------------------------
# 4. --enable-tower-connector-lora in build_vllm_serve_command
# ---------------------------------------------------------------------------


def test_build_vllm_serve_command_enable_tower_connector_lora(tmp_path: Path):
    weights = tmp_path / "weights"
    weights.mkdir()

    # Qwen4 + allow_vision_lora=True -> MUST emit --enable-tower-connector-lora right next to --enable-lora
    cmd_q4_vis, _ = build_vllm_serve_command(
        weights_path=weights,
        allowed_lora_path_prefixes=weights,
        model_family="qwen4_moe",
        allow_vision_lora=True,
    )
    assert "--enable-lora" in cmd_q4_vis
    assert "--enable-tower-connector-lora" in cmd_q4_vis
    assert cmd_q4_vis[cmd_q4_vis.index("--enable-lora") + 1] == "--enable-tower-connector-lora"

    # Qwen4 + allow_vision_lora=False -> MUST NOT emit --enable-tower-connector-lora
    cmd_q4_lang, _ = build_vllm_serve_command(
        weights_path=weights,
        allowed_lora_path_prefixes=weights,
        model_family="qwen4_moe",
        allow_vision_lora=False,
    )
    assert "--enable-tower-connector-lora" not in cmd_q4_lang

    # Other families -> MUST NOT emit --enable-tower-connector-lora even with allow_vision_lora=True
    for other_family in ("glm5_next", "inkling2", "qwen3_5_moe"):
        cmd_other, _ = build_vllm_serve_command(
            weights_path=weights,
            allowed_lora_path_prefixes=weights,
            model_family=other_family,
            allow_vision_lora=True,
        )
        assert "--enable-tower-connector-lora" not in cmd_other
