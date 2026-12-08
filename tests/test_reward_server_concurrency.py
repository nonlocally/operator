"""Concurrency, session lifecycle, backlog, socket-timeout, and cached-control tests."""

from __future__ import annotations

import concurrent.futures
import http.client
import json
import socket
import threading
import time
from typing import Any

import pytest

from nlop.rewards.client import (
    InProcessRewardBackend,
    RewardClient,
    RewardHTTPClient,
)
from nlop.rewards.protocol import (
    ControlProbe,
    RewardCandidate,
    RewardCandidateResult,
    RewardMeasurementFault,
    RewardRequestError,
    RewardSessionError,
    dump_strict_json,
    normalize_tool_request,
)
from nlop.rewards.server import RewardServer, dispatch_http_request


def _ok_controls() -> tuple[ControlProbe, ControlProbe]:
    return (
        ControlProbe(
            name="pos",
            completion="good",
            expect_passed=True,
            exact_reward=1.0,
            expected_status="ok",
        ),
        ControlProbe(
            name="neg",
            completion="bad",
            expect_passed=False,
            exact_reward=0.0,
            expected_status="wrong",
        ),
    )


def _simple_scorer(cand: RewardCandidate) -> RewardCandidateResult:
    ok = "good" in cand.completion
    return RewardCandidateResult(
        candidate_id=cand.candidate_id,
        reward=1.0 if ok else 0.0,
        passed=ok,
        status="ok" if ok else "wrong",
    )


def test_64_concurrent_execute_tool_and_score_under_0_8s_with_zero_leaked_sessions():
    opened: list[str] = []
    closed: list[str] = []
    hook_lock = threading.Lock()
    server_ref: list[RewardServer] = []

    def _open_session(
        session_id: str, task_id: str | None, metadata: dict[str, Any]
    ) -> dict[str, Any]:
        # Must execute outside RewardService._sessions_lock!
        assert not server_ref[0]._service._sessions_lock.locked()
        with hook_lock:
            opened.append(session_id)
        return {"counter": 0, "task_id": task_id, "metadata": metadata}

    def _close_session(session_id: str, state: dict[str, Any]) -> None:
        assert not server_ref[0]._service._sessions_lock.locked()
        with hook_lock:
            closed.append(session_id)

    def _sleep_tool(
        tool_name: str,
        args: dict[str, Any],
        task_id: str,
        turn: int,
        session_id: str | None = None,
        session_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        assert not server_ref[0]._service._sessions_lock.locked()
        time.sleep(float(args.get("sleep", 0.15)))
        if session_state is not None:
            session_state["counter"] = int(session_state.get("counter", 0)) + 1
        return {
            "ok": True,
            "output": f"{tool_name}:{task_id}:{turn}:{session_id}",
            "done": False,
        }

    def _sleep_scorer(cand: RewardCandidate) -> RewardCandidateResult:
        assert not server_ref[0]._service._sessions_lock.locked()
        if not cand.candidate_id.startswith("__control__:"):
            time.sleep(0.15)
        return _simple_scorer(cand)

    with RewardServer(
        _sleep_scorer,
        controls=_ok_controls(),
        tool_executor=_sleep_tool,
        open_session_fn=_open_session,
        close_session_fn=_close_session,
        control_cache_ttl_seconds=60.0,
        backlog=128,
    ) as srv:
        server_ref.append(srv)
        host, port = srv.start()
        assert srv._httpd is not None
        assert srv._httpd.request_queue_size == 128

        base_url = f"http://{host}:{port}"

        def _worker(idx: int) -> str:
            client = RewardClient(base_url, timeout_seconds=10.0)
            sess = client.open_session(task_id=f"t{idx}", metadata={"idx": idx})
            sid = sess["session_id"]
            try:
                res = client.execute_tool(
                    tool_name="sleep",
                    args={"sleep": 0.15},
                    task_id=f"t{idx}",
                    turn=0,
                    session_id=sid,
                )
                assert res["ok"] is True
                assert sid in res["output"]
                batch = client.score_batch(
                    [{"candidate_id": f"c{idx}", "completion": "good"}],
                    task_id=f"t{idx}",
                    session_id=sid,
                )
                assert batch.rewards == [1.0]
            finally:
                close_res = client.close_session(sid)
                assert close_res == {"ok": True, "session_id": sid, "closed": True}
            return sid

        # Warm up cached control probes once before timing concurrent rollouts.
        warmup_client = RewardHTTPClient(base_url, timeout_seconds=10.0)
        warmup_client.score_batch([{"candidate_id": "warm", "completion": "good"}])

        # 64 concurrent /execute_tool calls alone must finish well below 0.8s.
        open_clients = [RewardHTTPClient(base_url, timeout_seconds=10.0) for _ in range(64)]
        sids = [
            c.open_session(task_id=f"tool_{i}")["session_id"] for i, c in enumerate(open_clients)
        ]
        try:
            t0 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=64) as pool:
                futs = [
                    pool.submit(
                        open_clients[i].execute_tool,
                        tool_name="sleep",
                        args={"sleep": 0.15},
                        task_id=f"tool_{i}",
                        turn=0,
                        session_id=sids[i],
                    )
                    for i in range(64)
                ]
                for fut in futs:
                    assert fut.result()["ok"] is True
            tool_elapsed = time.monotonic() - t0
            assert tool_elapsed < 0.8, f"64 concurrent /execute_tool took {tool_elapsed:.3f}s"
        finally:
            for c, sid in zip(open_clients, sids):
                c.close_session(sid)

        # 64 concurrent end-to-end sessioned rollouts (/open + /execute_tool + /score + /close).
        t1 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=64) as pool:
            worker_sids = list(pool.map(_worker, range(64)))
        e2e_elapsed = time.monotonic() - t1
        # Two 0.15s stages in parallel -> ~0.3-0.5s << 1.5s (vs >19s if serialized).
        assert e2e_elapsed < 1.5, f"64 concurrent rollouts took {e2e_elapsed:.3f}s"
        assert len(set(worker_sids)) == 64

        # Legacy sessionless 64 concurrent /execute_tool calls also run in parallel (< 0.8s).
        t2 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=64) as pool:
            futs = [
                pool.submit(
                    RewardHTTPClient(base_url, timeout_seconds=10.0).execute_tool,
                    tool_name="sleep",
                    args={"sleep": 0.15},
                    task_id=f"legacy_{i}",
                    turn=0,
                )
                for i in range(64)
            ]
            for fut in futs:
                assert fut.result()["ok"] is True
        legacy_elapsed = time.monotonic() - t2
        assert legacy_elapsed < 0.8, f"64 legacy /execute_tool took {legacy_elapsed:.3f}s"

        assert srv.active_session_count == 0
        assert srv.health()["active_sessions"] == 0
        assert len(opened) == 128
        assert set(opened) == set(closed)


def test_session_lifecycle_ttl_reaper_and_no_resurrection_guard():
    reaped_or_closed: list[str] = []
    lock = threading.Lock()

    def _on_close(session_id: str, state: dict[str, Any]) -> None:
        with lock:
            reaped_or_closed.append(session_id)

    def _tool(tool_name: str, args: dict[str, Any], task_id: str, turn: int) -> dict[str, Any]:
        return {"ok": True, "output": f"{tool_name}:{args}", "done": False}

    with RewardServer(
        _simple_scorer,
        controls=_ok_controls(),
        tool_executor=_tool,
        close_session_fn=_on_close,
        session_ttl_seconds=0.15,
        session_reap_interval_seconds=0.05,
        auto_register_sessions=False,
    ) as srv:
        host, port = srv.start()
        client = RewardHTTPClient(f"http://{host}:{port}", timeout_seconds=5.0)

        # 1) Unknown session_id rejected cleanly with 404 on /score and /execute_tool
        with pytest.raises(RewardSessionError) as exc_score_unk:
            client.score_batch(
                [{"candidate_id": "c1", "completion": "good"}],
                session_id="never-opened-sid",
            )
        assert exc_score_unk.value.http_status == 404

        with pytest.raises(RewardSessionError) as exc_tool_unk:
            client.execute_tool(
                tool_name="ping",
                args={},
                task_id="t0",
                turn=0,
                session_id="never-opened-sid",
            )
        assert exc_tool_unk.value.http_status == 404
        assert srv.active_session_count == 0

        # 2) Explicit open_session + close_session + idempotent double close + no resurrection (410)
        opened = client.open_session(session_id="explicit-sid-1", task_id="t1")
        assert opened["ok"] is True
        assert opened["session_id"] == "explicit-sid-1"
        assert opened["ttl_seconds"] == pytest.approx(0.15)
        assert srv.active_session_count == 1

        closed_1 = client.close_session("explicit-sid-1")
        assert closed_1 == {"ok": True, "session_id": "explicit-sid-1", "closed": True}
        closed_2 = client.close_session("explicit-sid-1")
        assert closed_2 == {"ok": True, "session_id": "explicit-sid-1", "closed": False}
        assert srv.active_session_count == 0

        with pytest.raises(RewardSessionError) as exc_closed_tool:
            client.execute_tool(
                tool_name="ping",
                args={},
                task_id="t1",
                turn=0,
                session_id="explicit-sid-1",
            )
        assert exc_closed_tool.value.http_status == 410

        with pytest.raises(RewardSessionError) as exc_closed_score:
            client.score_batch(
                [{"candidate_id": "c1", "completion": "good"}],
                session_id="explicit-sid-1",
            )
        assert exc_closed_score.value.http_status == 410

        # 3) TTL reaper automatically sweeps expired sessions and blocks resurrection (410)
        ttl_res = client.open_session(task_id="t_ttl")
        ttl_sid = ttl_res["session_id"]
        assert srv.active_session_count == 1

        deadline = time.monotonic() + 2.0
        while srv.active_session_count > 0 and time.monotonic() < deadline:
            time.sleep(0.03)
        assert srv.active_session_count == 0
        assert ttl_sid in reaped_or_closed

        with pytest.raises(RewardSessionError) as exc_exp_score:
            client.score_batch(
                [{"candidate_id": "c1", "completion": "good"}],
                session_id=ttl_sid,
            )
        assert exc_exp_score.value.http_status == 410

        with pytest.raises(RewardSessionError) as exc_exp_tool:
            client.execute_tool(
                tool_name="ping",
                args={},
                task_id="t_ttl",
                turn=0,
                session_id=ttl_sid,
            )
        assert exc_exp_tool.value.http_status == 410

    # Reaper thread joined cleanly on close()
    assert srv._service._reaper_thread is None

    # 4) auto_register_sessions=True opt-in works on /execute_tool for unknown IDs,
    #    but NEVER auto-registers on /score and NEVER resurrects closed IDs.
    with RewardServer(
        _simple_scorer,
        tool_executor=_tool,
        auto_register_sessions=True,
        session_ttl_seconds=60.0,
    ) as auto_srv:
        with pytest.raises(RewardSessionError) as exc_score_auto:
            auto_srv.score(
                {
                    "session_id": "unknown-on-score",
                    "candidates": [{"candidate_id": "c1", "completion": "good"}],
                }
            )
        assert exc_score_auto.value.http_status == 404
        assert auto_srv.active_session_count == 0

        res = auto_srv.execute_tool(
            {
                "session_id": "auto-sid-1",
                "tool_name": "ping",
                "args": {},
                "task_id": "t0",
                "turn": 0,
            }
        )
        assert res["ok"] is True
        assert auto_srv.active_session_count == 1

        auto_srv.close_session({"session_id": "auto-sid-1"})
        assert auto_srv.active_session_count == 0

        with pytest.raises(RewardSessionError) as exc_no_resurrect:
            auto_srv.execute_tool(
                {
                    "session_id": "auto-sid-1",
                    "tool_name": "ping",
                    "args": {},
                    "task_id": "t0",
                    "turn": 1,
                }
            )
        assert exc_no_resurrect.value.http_status == 410
        assert auto_srv.active_session_count == 0


def test_v1_session_routes_backlog_and_socket_timeout_unwedged():
    def _tool(tool_name: str, args: dict[str, Any], task_id: str, turn: int) -> dict[str, Any]:
        return {"ok": True, "output": "ok", "done": False}

    srv = RewardServer(
        _simple_scorer,
        controls=_ok_controls(),
        tool_executor=_tool,
        backlog=128,
        handler_timeout_seconds=0.25,
    )
    # Dispatcher /v1/open_session + /v1/close_session parity
    st_open, _, raw_open = dispatch_http_request(
        srv,
        method="POST",
        path="/v1/open_session",
        body=dump_strict_json({"task_id": "t_v1"}),
    )
    assert st_open == 200
    sid = json.loads(raw_open)["session_id"]

    st_close, _, raw_close = dispatch_http_request(
        srv,
        method="POST",
        path="/v1/close_session",
        body=dump_strict_json({"session_id": sid}),
    )
    assert st_close == 200
    assert json.loads(raw_close)["closed"] is True

    # Live socket timeout: stalled HTTP/1.1 connection closes cleanly without wedging shutdown
    with srv:
        host, port = srv.start()
        assert srv._httpd is not None
        assert srv._httpd.request_queue_size == 128

        stalled = socket.create_connection((host, port), timeout=2.0)
        stalled.sendall(b"POST /score HTTP/1.1\r\nHost: localhost\r\nContent-Length: 100\r\n\r\n{")
        # Wait past handler_timeout_seconds (0.25s) and verify server remains healthy + closes cleanly
        time.sleep(0.4)
        conn = http.client.HTTPConnection(host, port, timeout=2.0)
        conn.request("GET", "/health")
        resp = conn.getresponse()
        assert resp.status == 200
        conn.close()
        stalled.close()


def test_cached_and_startup_control_probes_avoid_per_score_amplification():
    probe_calls = 0
    cand_calls = 0
    count_lock = threading.Lock()

    class _CountingScorer:
        control_cache_ttl_seconds = 60.0

        def score_batch(self, items: list[RewardCandidate]) -> list[RewardCandidateResult]:
            nonlocal probe_calls, cand_calls
            out: list[RewardCandidateResult] = []
            for item in items:
                with count_lock:
                    if item.candidate_id.startswith("__control__:"):
                        probe_calls += 1
                    else:
                        cand_calls += 1
                out.append(_simple_scorer(item))
            return out

    with RewardServer(
        _CountingScorer(),
        controls=_ok_controls(),
        verify_controls_on_start=True,
    ) as srv:
        host, port = srv.start()
        # Verified once at startup (2 probes).
        assert probe_calls == 2
        assert cand_calls == 0

        client = RewardHTTPClient(f"http://{host}:{port}")
        for i in range(10):
            batch = client.score_batch([{"candidate_id": f"c{i}", "completion": "good"}])
            assert batch.controls_passed is True
            assert batch.rewards == [1.0]

        # Probes did NOT re-run 10x across the 10 /score requests!
        assert probe_calls == 2
        assert cand_calls == 10

    # TTL expiration triggers one refresh after TTL elapses, and broken probe still fails 503
    ttl_probes = 0

    def _ttl_scorer(cand: RewardCandidate) -> RewardCandidateResult:
        nonlocal ttl_probes
        if cand.candidate_id.startswith("__control__:"):
            ttl_probes += 1
        return _simple_scorer(cand)

    with RewardServer(
        _ttl_scorer,
        controls=_ok_controls(),
        control_cache_ttl_seconds=0.12,
    ) as ttl_srv:
        ttl_srv.score({"candidates": [{"candidate_id": "c1", "completion": "good"}]})
        ttl_srv.score({"candidates": [{"candidate_id": "c2", "completion": "good"}]})
        assert ttl_probes == 2
        time.sleep(0.15)
        ttl_srv.score({"candidates": [{"candidate_id": "c3", "completion": "good"}]})
        assert ttl_probes == 4

    broken = (
        ControlProbe(
            name="broken",
            completion="bad",
            expect_passed=True,
            exact_reward=1.0,
        ),
    )
    with RewardServer(_simple_scorer, controls=broken, control_cache_ttl_seconds=60.0) as bad_srv:
        with pytest.raises(RewardMeasurementFault, match="ControlProbe verification failed"):
            bad_srv.score({"candidates": [{"candidate_id": "c1", "completion": "good"}]})


def test_normalize_tool_request_session_id_and_inprocess_backend_helpers():
    # Legacy omitted / None session_id stays absent for exact backwards compatibility
    assert normalize_tool_request(
        {"tool_name": "calc", "args": {"a": 1}, "task_id": "t1", "turn": 0}
    ) == {"tool_name": "calc", "args": {"a": 1}, "task_id": "t1", "turn": 0}
    assert normalize_tool_request(
        {"tool_name": "calc", "args": {"a": 1}, "task_id": "t1", "turn": 0, "session_id": None}
    ) == {"tool_name": "calc", "args": {"a": 1}, "task_id": "t1", "turn": 0}

    with_sid = normalize_tool_request(
        {
            "tool_name": "calc",
            "args": {"a": 1},
            "task_id": "t1",
            "turn": 0,
            "session_id": "sess-abc_123",
        }
    )
    assert with_sid["session_id"] == "sess-abc_123"

    for bad_sid in ("", "   ", "../escape", ".hidden", "bad/sid", "bad..sid"):
        with pytest.raises(RewardRequestError):
            normalize_tool_request(
                {
                    "tool_name": "calc",
                    "args": {},
                    "task_id": "t1",
                    "turn": 0,
                    "session_id": bad_sid,
                }
            )

    def _tool(
        tool_name: str, args: dict[str, Any], task_id: str, turn: int, session_id: str | None = None
    ) -> dict[str, Any]:
        return {"ok": True, "output": f"{tool_name}:{session_id}", "done": False}

    srv = RewardServer(_simple_scorer, controls=_ok_controls(), tool_executor=_tool)
    with InProcessRewardBackend(srv) as backend:
        s = backend.open_session(task_id="t0")
        sid = s["session_id"]
        t_res = backend.execute_tool(
            tool_name="echo", args={}, task_id="t0", turn=0, session_id=sid
        )
        assert t_res == {"ok": True, "output": f"echo:{sid}", "done": False}
        b_res = backend.score_batch(
            [{"candidate_id": "c1", "completion": "good"}],
            session_id=sid,
        )
        assert b_res.rewards == [1.0]
        assert backend.close_session(sid)["closed"] is True
        assert srv.active_session_count == 0
    srv.close()


def test_close_session_aborts_owner_and_defers_after_lock_timeout():
    abort_calls: list[str] = []
    close_calls: list[str] = []

    class _AbortableTool:
        def __init__(self) -> None:
            self.entered = threading.Event()
            self.release = threading.Event()

        def abort_session(self, sid: str) -> None:
            abort_calls.append(sid)
            self.release.set()

        def execute_tool(
            self,
            tool_name: str,
            args: dict[str, Any],
            task_id: str,
            turn: int,
            session_id: str | None = None,
        ) -> dict[str, Any]:
            self.entered.set()
            assert self.release.wait(timeout=5.0)
            return {"ok": True, "output": f"{tool_name}:{session_id}", "done": False}

        def close_session(self, session_id: str, state: Any = None) -> dict[str, Any]:
            close_calls.append(session_id)
            return {"closed": True}

    abortable = _AbortableTool()
    srv1 = RewardServer(
        _simple_scorer,
        controls=_ok_controls(),
        tool_executor=abortable,
    )
    sid1 = srv1.open_session({"task_id": "t-abort"})["session_id"]

    def _run_tool1() -> None:
        srv1.execute_tool(
            {
                "tool_name": "lean_check",
                "args": {},
                "task_id": "t-abort",
                "turn": 0,
                "session_id": sid1,
            }
        )

    t1 = threading.Thread(target=_run_tool1, daemon=True)
    t1.start()
    assert abortable.entered.wait(timeout=2.0)

    t_close0 = time.monotonic()
    res1 = srv1.close_session({"session_id": sid1})
    elapsed1 = time.monotonic() - t_close0
    assert elapsed1 < 1.0
    assert res1 == {"ok": True, "session_id": sid1, "closed": True}
    assert abort_calls == [sid1]
    assert close_calls == [sid1]
    t1.join(timeout=2.0)
    srv1.close()

    # Case 2: broken abort_session + wedged tool holding entry.lock > 2.0s triggers deferred close
    wedged_entered = threading.Event()
    wedged_release = threading.Event()
    deferred_closed = threading.Event()
    wedged_abort_calls: list[str] = []

    class _WedgedTool:
        def abort_session(self, sid: str) -> None:
            wedged_abort_calls.append(sid)
            raise RuntimeError("abort ignored")

        def execute_tool(
            self,
            tool_name: str,
            args: dict[str, Any],
            task_id: str,
            turn: int,
            session_id: str | None = None,
        ) -> dict[str, Any]:
            wedged_entered.set()
            assert wedged_release.wait(timeout=5.0)
            return {"ok": True, "output": "done", "done": False}

        def close_session(self, session_id: str, state: Any = None) -> dict[str, Any]:
            close_calls.append(session_id)
            deferred_closed.set()
            return {"closed": True}

    srv2 = RewardServer(
        _simple_scorer,
        controls=_ok_controls(),
        tool_executor=_WedgedTool(),
    )
    sid2 = srv2.open_session({"task_id": "t-wedge"})["session_id"]

    def _run_tool2() -> None:
        srv2.execute_tool(
            {
                "tool_name": "lean_check",
                "args": {},
                "task_id": "t-wedge",
                "turn": 0,
                "session_id": sid2,
            }
        )

    t2 = threading.Thread(target=_run_tool2, daemon=True)
    t2.start()
    assert wedged_entered.wait(timeout=2.0)

    t_close2 = time.monotonic()
    res2 = srv2.close_session({"session_id": sid2})
    elapsed2 = time.monotonic() - t_close2
    assert 1.9 <= elapsed2 < 2.6
    assert res2 == {"ok": True, "session_id": sid2, "closed": True, "deferred": True}
    assert wedged_abort_calls == [sid2]
    assert srv2.active_session_count == 0
    assert not deferred_closed.is_set()

    wedged_release.set()
    t2.join(timeout=2.0)
    assert deferred_closed.wait(timeout=2.0)
    assert sid2 in close_calls
    srv2.close()
