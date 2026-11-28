"""Comprehensive CPU tests for ``nlop.rewards`` protocol, server SDK, clients, and CLI."""

from __future__ import annotations

import argparse
import errno
import http.client
import json
import os
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

import pytest

from nlop import workflows
from nlop.rewards import (
    DEFAULT_MAX_REQUEST_BYTES,
    FAULT_POLICY_ABORT_NEVER_ZERO,
    ControlProbe,
    ControlProbeSpec,
    InProcessRewardBackend,
    RewardBackend,
    RewardCandidate,
    RewardCandidateResult,
    RewardClientConfig,
    RewardConfigError,
    RewardHTTPClient,
    RewardMeasurementFault,
    RewardRequestError,
    RewardServer,
    RewardSourceError,
    SpoolRewardBackend,
    build_reward_backend,
    canonical_digest,
    dispatch_http_request,
    dump_strict_json,
    normalize_score_request,
    parse_strict_json,
    request_digest,
    serve_spool_directory,
    validate_request,
    validate_response,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"


def _simple_scorer(candidate: RewardCandidate) -> RewardCandidateResult:
    ok = "good" in candidate.completion
    return RewardCandidateResult(
        candidate_id=candidate.candidate_id,
        reward=1.0 if ok else 0.0,
        passed=ok,
        status="ok" if ok else "wrong",
        attribution="model",
        metrics={"len": float(len(candidate.completion))},
    )


def _simple_controls() -> tuple[ControlProbe, ControlProbe]:
    return (
        ControlProbe(
            name="positive",
            completion="good output",
            expect_passed=True,
            exact_reward=1.0,
            expected_status="ok",
        ),
        ControlProbe(
            name="negative",
            completion="bad output",
            expect_passed=False,
            exact_reward=0.0,
            expected_status="wrong",
        ),
    )


def test_pure_stdlib_lazy_exports_and_workflow_contract():
    assert ControlProbeSpec is ControlProbe
    probe = (
        "import operator\n"
        "import sys\n"
        "import nlop\n"
        "from nlop import (\n"
        "    RewardServer, ControlProbe, ControlProbeSpec, RewardCandidate,\n"
        "    RewardCandidateResult, RewardBatchResult, RewardBackend,\n"
        "    RewardClientConfig, RewardHTTPClient, SpoolRewardBackend,\n"
        "    InProcessRewardBackend, build_reward_backend,\n"
        "    RewardError, RewardRequestError, RewardConfigError,\n"
        "    RewardMeasurementFault, RewardSourceError,\n"
        ")\n"
        "assert operator.add(1, 2) == 3\n"
        "forbidden = {'torch', 'transformers', 'peft', 'vllm', 'numpy', 'PIL', 'wandb'}\n"
        "assert not (forbidden & set(sys.modules))\n"
        "print('OK')\n"
    )
    env = {**os.environ, "PYTHONPATH": str(SRC_ROOT)}
    out = subprocess.check_output([sys.executable, "-c", probe], env=env, text=True)
    assert out.strip().endswith("OK")

    wf = workflows.workflow("reward_server")
    assert wf.module == "nlop.rewards.server"
    with RewardServer(_simple_scorer, controls=_simple_controls()) as server:
        health = server.health()
        assert set(["status", "evaluator_identity", "fault_policy", "controls_count"]) <= set(
            health
        )
        res = server.score({"candidates": [{"candidate_id": "c1", "completion": "good"}]})
        assert set(["provenance", "results", "controls_passed"]) <= set(res)
        assert len(res["provenance"]["evaluator_identity"]) == 64


def test_strict_json_and_canonical_digests():
    d1 = canonical_digest({"b": 2, "a": {"y": 1, "x": 0}})
    d2 = canonical_digest({"a": {"x": 0, "y": 1}, "b": 2})
    assert d1 == d2 and len(d1) == 64

    req_a = {"request_id": "r1", "candidates": [{"candidate_id": "c1", "completion": "hi"}]}
    req_b = {**req_a, "request_sha256": "0" * 64}
    assert request_digest(req_a) == request_digest(req_b)

    for bad in (b'{"x": NaN}', b'{"x": Infinity}', b'{"x": -Infinity}', b"\xff\xfe", b"{bad"):
        with pytest.raises(RewardRequestError):
            parse_strict_json(bad)

    with pytest.raises(ValueError):
        canonical_digest({"x": float("nan")})
    with pytest.raises(ValueError):
        dump_strict_json({"x": float("inf")})


def test_request_validation_and_http_framing():
    server = RewardServer(_simple_scorer, controls=_simple_controls())

    # Field errors precede request_sha256 validation
    with pytest.raises(RewardRequestError, match="candidates must be a non-empty list"):
        validate_request(
            {
                "request_id": "r1",
                "candidates": [],
                "request_sha256": "deadbeef" * 8,
            }
        )

    bad_payloads: list[Any] = [
        ["not", "dict"],
        {"candidates": []},
        {"candidates": "not-a-list"},
        {"candidates": [{"candidate_id": "", "completion": "x"}]},
        {
            "candidates": [
                {"candidate_id": "c1", "completion": "x"},
                {"candidate_id": "c1", "completion": "y"},
            ]
        },
        {"candidates": [{"candidate_id": "c1", "completion": 123}]},
        {"step": True, "candidates": [{"candidate_id": "c1", "completion": "x"}]},
        {"policy_version": -1, "candidates": [{"candidate_id": "c1", "completion": "x"}]},
        {"request_sha256": "not-hex", "candidates": [{"candidate_id": "c1", "completion": "x"}]},
        {
            "request_id": "r1",
            "request_sha256": "a" * 64,
            "candidates": [{"candidate_id": "c1", "completion": "x"}],
        },
        {
            "candidates": [
                {"candidate_id": "c1", "completion": "x", "metadata": {"bad": float("nan")}}
            ]
        },
    ]
    for bad in bad_payloads:
        with pytest.raises(RewardRequestError):
            normalize_score_request(bad)

    # Bad dispatcher JSON -> 400
    status, _hdrs, raw = dispatch_http_request(
        server, method="POST", path="/score", body=b'{"x": NaN}'
    )
    assert status == 400
    err_doc = json.loads(raw)
    assert err_doc["fault_policy"] == FAULT_POLICY_ABORT_NEVER_ZERO
    assert "results" not in err_doc and "rewards" not in err_doc

    # Oversized body -> 413 in dispatcher & live HTTP
    status, _hdrs, _raw = dispatch_http_request(
        server, method="POST", path="/score", body=b"x" * 128, max_request_bytes=64
    )
    assert status == 413

    with RewardServer(_simple_scorer, controls=_simple_controls(), max_request_bytes=64) as small:
        host, port = small.start()
        conn = http.client.HTTPConnection(host, port, timeout=5.0)
        # Missing Content-Length on POST -> 411
        conn.putrequest("POST", "/score")
        conn.endheaders()
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 411

        # Invalid Content-Length -> 400
        conn.putrequest("POST", "/score")
        conn.putheader("Content-Length", "abc")
        conn.endheaders()
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 400

        # Oversized Content-Length -> 413
        conn.putrequest("POST", "/score")
        conn.putheader("Content-Length", "9999")
        conn.endheaders()
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 413
        conn.close()

    assert DEFAULT_MAX_REQUEST_BYTES == 4 * 1024 * 1024


def test_routing_and_score_path_parity():
    server = RewardServer(_simple_scorer, controls=_simple_controls())

    st, _h, body = dispatch_http_request(server, method="GET", path="/health")
    assert st == 200
    health = json.loads(body)
    assert health["status"] == "ok"
    assert health["controls_count"] == 2
    assert health["fault_policy"] == FAULT_POLICY_ABORT_NEVER_ZERO

    st, _h, body = dispatch_http_request(server, method="GET", path="/unknown")
    assert st == 404
    assert json.loads(body)["fault_policy"] == FAULT_POLICY_ABORT_NEVER_ZERO

    st, _h, body = dispatch_http_request(server, method="PUT", path="/score")
    assert st == 405
    assert json.loads(body)["fault_policy"] == FAULT_POLICY_ABORT_NEVER_ZERO

    st, _h, body = dispatch_http_request(server, method="POST", path="/other")
    assert st == 404

    req = dump_strict_json(
        {
            "request_id": "req-parity",
            "candidates": [
                {"candidate_id": "c1", "completion": "good"},
                {"candidate_id": "c2", "completion": "nope"},
            ],
        }
    )
    st1, _h1, b1 = dispatch_http_request(server, method="POST", path="/score", body=req)
    st2, _h2, b2 = dispatch_http_request(server, method="POST", path="/v1/score", body=req)
    assert st1 == 200 and st2 == 200
    d1, d2 = json.loads(b1), json.loads(b2)
    assert d1["results"] == d2["results"]
    assert d1["controls_passed"] is True
    assert d1["provenance"]["evaluator_identity"] == d2["provenance"]["evaluator_identity"]
    assert d1["response_sha256"] == d2["response_sha256"]


def test_batch_scorer_controls_and_abort_never_zero_faults():
    seen_batches: list[list[str]] = []

    class _BatchScorer:
        def score_batch(self, items):
            seen_batches.append([it.candidate_id for it in items])
            return [
                RewardCandidateResult(
                    candidate_id=it.candidate_id,
                    reward=1.0 if "good" in it.completion else 0.0,
                    passed="good" in it.completion,
                    status="ok" if "good" in it.completion else "wrong",
                )
                for it in items
            ]

    svc = RewardServer(_BatchScorer(), controls=_simple_controls())
    st, _h, raw = dispatch_http_request(
        svc,
        method="POST",
        path="/score",
        body=dump_strict_json({"candidates": [{"candidate_id": "c1", "completion": "good"}]}),
    )
    assert st == 200
    assert seen_batches == [["c1", "__control__:positive", "__control__:negative"]]

    # Positive control failure -> 503 abort_never_zero
    bad_pos_ctrl = (
        ControlProbe(
            name="positive_broken",
            completion="bad",
            expect_passed=True,
            min_reward=0.9,
        ),
    )
    srv_pos = RewardServer(_simple_scorer, controls=bad_pos_ctrl)
    st, _h, raw = dispatch_http_request(
        srv_pos,
        method="POST",
        path="/score",
        body=dump_strict_json({"candidates": [{"candidate_id": "c1", "completion": "good"}]}),
    )
    assert st == 503
    doc = json.loads(raw)
    assert doc["error"] == "measurement" and doc["kind"] == "control"
    assert "results" not in doc and "candidates" not in doc and "rewards" not in doc

    # Negative control failure (unexpected pass or custom check fail) -> 503
    bad_neg_ctrl = (
        ControlProbe(
            name="negative_broken",
            completion="good",
            expect_passed=False,
        ),
    )
    st, _h, raw = dispatch_http_request(
        RewardServer(_simple_scorer, controls=bad_neg_ctrl),
        method="POST",
        path="/score",
        body=dump_strict_json({"candidates": [{"candidate_id": "c1", "completion": "good"}]}),
    )
    assert st == 503 and json.loads(raw)["kind"] == "control"

    # Custom check returning failure string -> 503
    check_ctrl = (
        ControlProbe(
            name="custom_check",
            completion="good",
            expect_passed=True,
            check=lambda _res: "metric check failed",
        ),
    )
    st, _h, raw = dispatch_http_request(
        RewardServer(_simple_scorer, controls=check_ctrl),
        method="POST",
        path="/score",
        body=dump_strict_json({"candidates": [{"candidate_id": "c1", "completion": "good"}]}),
    )
    assert st == 503 and json.loads(raw)["kind"] == "control"

    # Non-finite, bool, None, or non-model attribution -> 503 (never 0.0!)
    for bad_out in (
        float("nan"),
        float("inf"),
        float("-inf"),
        None,
        True,
        {"reward": 0.0, "passed": False, "attribution": "evaluator"},
    ):
        srv = RewardServer(lambda _c, out=bad_out: out)
        st, _h, raw = dispatch_http_request(
            srv,
            method="POST",
            path="/score",
            body=dump_strict_json({"candidates": [{"candidate_id": "c1", "completion": "good"}]}),
        )
        assert st == 503
        doc = json.loads(raw)
        assert doc["fault_policy"] == FAULT_POLICY_ABORT_NEVER_ZERO
        assert "results" not in doc and "rewards" not in doc

    # Unexpected RuntimeError or batch length mismatch -> 503
    def _boom(_c):
        raise RuntimeError("backend crashed")

    st, _h, _raw = dispatch_http_request(
        RewardServer(_boom),
        method="POST",
        path="/score",
        body=dump_strict_json({"candidates": [{"candidate_id": "c1", "completion": "good"}]}),
    )
    assert st == 503

    class _MismatchBatch:
        def score_batch(self, _items):
            return []

    st, _h, raw = dispatch_http_request(
        RewardServer(_MismatchBatch()),
        method="POST",
        path="/score",
        body=dump_strict_json({"candidates": [{"candidate_id": "c1", "completion": "good"}]}),
    )
    assert st == 503 and json.loads(raw)["kind"] == "evaluator"

    # Dynamic identity drift -> 500 on both /score and /health
    class _DriftingScorer:
        def __init__(self):
            self.ver = 1

        def evaluator_identity(self):
            return {"ver": self.ver}

        def __call__(self, cand):
            self.ver = 2
            return 1.0

    drifter = _DriftingScorer()
    drift_srv = RewardServer(drifter)
    st, _h, raw = dispatch_http_request(
        drift_srv,
        method="POST",
        path="/score",
        body=dump_strict_json({"candidates": [{"candidate_id": "c1", "completion": "good"}]}),
    )
    assert st == 500 and json.loads(raw)["error"] == "source"
    st_h, _h, raw_h = dispatch_http_request(drift_srv, method="GET", path="/health")
    assert st_h == 500 and json.loads(raw_h)["error"] == "source"


def test_loopback_and_bearer_auth_security():
    with pytest.raises(RewardConfigError):
        RewardServer(_simple_scorer, host="0.0.0.0")
    with pytest.raises(RewardConfigError):
        RewardServer(
            _simple_scorer, host="192.168.1.10", allow_non_loopback=True, auth_token="short"
        )
    with pytest.raises(RewardConfigError):
        RewardServer(_simple_scorer, auth_token="")

    # IPv6 loopback allowed without allow_non_loopback (both ::1 and [::1])
    srv_v6 = RewardServer(_simple_scorer, host="::1")
    assert srv_v6.url.startswith("http://[::1]:")
    srv_v6_bracket = RewardServer(_simple_scorer, host="[::1]")
    assert srv_v6_bracket.url.startswith("http://[::1]:")
    with pytest.raises(RewardConfigError):
        RewardServer(_simple_scorer, host="[127.0.0.1]")
    with pytest.raises(RewardConfigError):
        RewardServer(_simple_scorer, host="[not-an-ip]")

    # max_request_bytes validation (Reviewer Minor 3)
    for bad_limit in (0, -1, True, False, "1024"):
        with pytest.raises(RewardConfigError, match="max_request_bytes"):
            RewardServer(_simple_scorer, max_request_bytes=bad_limit)  # type: ignore[arg-type]

    # Non-loopback allowed with >= 16 char token
    srv_pub = RewardServer(
        _simple_scorer,
        host="0.0.0.0",
        allow_non_loopback=True,
        auth_token="0123456789abcdef",
    )
    assert srv_pub.auth_token == "0123456789abcdef"

    # 401 on missing or wrong Bearer token
    req_bytes = dump_strict_json({"candidates": [{"candidate_id": "c1", "completion": "good"}]})
    st, _h, raw = dispatch_http_request(
        srv_pub, method="POST", path="/score", body=req_bytes, auth_token="0123456789abcdef"
    )
    assert st == 401 and json.loads(raw)["error"] == "unauthorized"

    st, _h, raw = dispatch_http_request(
        srv_pub,
        method="POST",
        path="/score",
        headers={"Authorization": "Bearer wrong-token-00000"},
        body=req_bytes,
        auth_token="0123456789abcdef",
    )
    assert st == 401

    st, _h, _raw = dispatch_http_request(
        srv_pub,
        method="POST",
        path="/score",
        headers={"Authorization": "Bearer 0123456789abcdef"},
        body=req_bytes,
        auth_token="0123456789abcdef",
    )
    assert st == 200


def test_http_client_live_roundtrip_and_identity_pinning():
    with pytest.raises(RewardConfigError):
        RewardClientConfig(base_url="http://10.0.0.5:8787")
    with pytest.raises(RewardConfigError):
        RewardClientConfig(timeout_seconds=0.0)
    with pytest.raises(RewardConfigError):
        RewardClientConfig(expected_evaluator_identity="bad")

    token = "secret-bearer-token-1234"
    with RewardServer(
        _simple_scorer, controls=_simple_controls(), host="127.0.0.1", port=0, auth_token=token
    ) as server:
        server.start()
        client = RewardHTTPClient(server.url, auth_token=token)
        assert isinstance(client, RewardBackend)
        health = client.health()
        assert health["evaluator_identity"] == server.evaluator_identity
        assert client.pinned_evaluator_identity == server.evaluator_identity

        batch = client.score_batch(
            [
                RewardCandidate(candidate_id="c1", completion="good"),
                {"candidate_id": "c2", "completion": "bad"},
            ],
            step=1,
            policy_version=2,
        )
        assert batch.rewards == [1.0, 0.0]
        assert batch.passed == [True, False]
        assert batch.controls_passed is True
        assert batch.evaluator_identity == server.evaluator_identity

        # Wrong auth token -> RewardSourceError
        bad_auth_client = RewardHTTPClient(server.url, auth_token="wrong")
        with pytest.raises(RewardSourceError):
            bad_auth_client.score_batch([{"candidate_id": "c1", "completion": "good"}])

    # Transport drop -> RewardMeasurementFault
    dead_client = RewardHTTPClient("http://127.0.0.1:1", timeout_seconds=0.5)
    with pytest.raises(RewardMeasurementFault) as exc_info:
        dead_client.score_batch([{"candidate_id": "c1", "completion": "good"}])
    assert exc_info.value.kind == "transport"

    # Identity drift detection via fake transport
    id1 = "a" * 64
    id2 = "b" * 64
    call_idx = 0

    def _drifting_transport(method, url, _headers, body, _timeout):
        nonlocal call_idx
        path = urllib.parse.urlsplit(url).path
        if method == "GET" and path == "/health":
            return 200, dump_strict_json({"status": "ok", "evaluator_identity": id1})
        call_idx += 1
        req = parse_strict_json(body)
        ident = id1 if call_idx == 1 else id2
        resp = {
            "request_id": req["request_id"],
            "request_sha256": req["request_sha256"],
            "controls_passed": True,
            "controls": {"passed": True},
            "results": [
                {
                    "candidate_id": req["candidates"][0]["candidate_id"],
                    "reward": 1.0,
                    "passed": True,
                    "status": "ok",
                    "attribution": "model",
                    "metrics": {},
                }
            ],
            "provenance": {"evaluator_identity": ident},
        }
        return 200, dump_strict_json(resp)

    drift_client = RewardHTTPClient("http://127.0.0.1:8787", transport=_drifting_transport)
    drift_client.health()
    drift_client.score_batch([{"candidate_id": "c1", "completion": "good"}])
    with pytest.raises(RewardSourceError, match="drifted"):
        drift_client.score_batch([{"candidate_id": "c1", "completion": "good"}])


def test_spool_backend_flock_and_fault_propagation(tmp_path: Path):
    spool_dir = tmp_path / "spool"
    server = RewardServer(_simple_scorer, controls=_simple_controls())
    backend = SpoolRewardBackend(spool_dir, timeout_seconds=5.0, poll_interval=0.05)

    errors: list[BaseException] = []

    def _run_spool():
        try:
            serve_spool_directory(server, spool_dir, poll_interval=0.05, timeout=5.0)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=_run_spool, daemon=True)
    thread.start()
    time.sleep(0.1)

    # Concurrent flock rejected
    with pytest.raises(RuntimeError, match="already owns spool"):
        serve_spool_directory(server, spool_dir, poll_interval=0.05, timeout=1.0)

    batch = backend.score_batch([{"candidate_id": "c1", "completion": "good"}])
    assert batch.rewards == [1.0]
    backend.signal_exit()
    thread.join(timeout=5.0)
    assert not errors

    # Unsafe request_id rejected (including leading-dot and '..')
    for bad_req_id in ("../escape", ".hidden_req", "bad..id"):
        with pytest.raises(RewardRequestError):
            backend.score_batch(
                [{"candidate_id": "c1", "completion": "good"}], request_id=bad_req_id
            )

    # Symlink request rejected by serve_spool_directory
    sym_spool = tmp_path / "sym_spool"
    (sym_spool / "reward_requests").mkdir(parents=True)
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    (sym_spool / "reward_requests" / "bad.json").symlink_to(outside)
    with pytest.raises(RewardRequestError, match="Invalid spool request filename"):
        serve_spool_directory(server, sym_spool, timeout=1.0, poll_interval=0.05)

    # Fault propagation over spool (NaN request -> fault file written + raised)
    fault_spool = tmp_path / "fault_spool"
    req_dir = fault_spool / "reward_requests"
    req_dir.mkdir(parents=True)
    (req_dir / "nan_req.json").write_text('{"x": NaN}', encoding="utf-8")
    with pytest.raises(RewardRequestError):
        serve_spool_directory(server, fault_spool, timeout=1.0, poll_interval=0.05, fail_fast=True)
    fault_resp = json.loads((fault_spool / "reward_responses" / "nan_req.json").read_text())
    assert "fault" in fault_resp and "results" not in fault_resp and "rewards" not in fault_resp


def test_in_process_and_build_reward_backend(tmp_path: Path, monkeypatch):
    in_proc = InProcessRewardBackend(_simple_scorer, controls=_simple_controls())
    assert isinstance(in_proc, RewardBackend)
    assert in_proc.health()["controls_count"] == 2
    batch = in_proc.score_batch([{"candidate_id": "c1", "completion": "good"}])
    assert batch.rewards == [1.0]

    # build_reward_backend
    assert isinstance(build_reward_backend("http"), RewardHTTPClient)
    assert isinstance(build_reward_backend("spool", spool_dir=tmp_path / "sp"), SpoolRewardBackend)
    assert isinstance(
        build_reward_backend("local", scorer=_simple_scorer, controls=_simple_controls()),
        InProcessRewardBackend,
    )

    monkeypatch.delenv("MISSING_NLOP_TOKEN", raising=False)
    with pytest.raises(RewardConfigError, match="unset or empty"):
        build_reward_backend("http", auth_token_env="MISSING_NLOP_TOKEN")

    with pytest.raises(RewardConfigError):
        build_reward_backend("unknown")

    ns = argparse.Namespace(reward_backend="in_process", reward_scorer=_simple_scorer)
    built = build_reward_backend(ns)
    assert isinstance(built, InProcessRewardBackend)

    # validate_response checks
    req = normalize_score_request({"candidates": [{"candidate_id": "c1", "completion": "good"}]})
    raw_resp = in_proc._server.score(req)
    validated = validate_response(req, raw_resp)
    assert validated.rewards == [1.0]


def test_reward_server_cli_spool_and_validation(tmp_path: Path):
    # Missing --spool-dir in spool mode fails closed
    res_bad = subprocess.run(
        [sys.executable, "-m", "nlop.rewards.server", "--scorer", "x:y", "--mode", "spool"],
        env={**os.environ, "PYTHONPATH": str(SRC_ROOT)},
        capture_output=True,
        text=True,
    )
    assert res_bad.returncode != 0

    # One-shot spool CLI execution with temporary scorer module
    mod_dir = tmp_path / "mods"
    mod_dir.mkdir()
    (mod_dir / "temp_scorer.py").write_text(
        "def score(cand):\n    return 1.0 if 'ok' in cand.completion else 0.0\n",
        encoding="utf-8",
    )
    spool_dir = tmp_path / "cli_spool"
    backend = SpoolRewardBackend(spool_dir)
    (spool_dir / "exit.json").write_text('{"exit": true}\n', encoding="utf-8")
    (spool_dir / "reward_requests" / "req1.json").write_bytes(
        dump_strict_json(
            {
                "request_id": "req1",
                "candidates": [{"candidate_id": "c1", "completion": "ok"}],
            }
        )
    )
    env = {**os.environ, "PYTHONPATH": f"{SRC_ROOT}{os.pathsep}{mod_dir}"}
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "nlop.rewards.server",
            "--scorer",
            "temp_scorer:score",
            "--mode",
            "spool",
            "--spool-dir",
            str(spool_dir),
            "--spool-timeout",
            "5",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(res.stdout)
    assert summary["scored_requests"] == 1
    assert summary["exited"] is True
    assert backend.responses_dir.joinpath("req1.json").is_file()


def test_ipv6_live_roundtrip_and_protocol_polish():
    # Live IPv6 [::1] RewardServer + RewardHTTPClient roundtrip (Challenger High 1)
    with RewardServer(_simple_scorer, controls=_simple_controls(), host="::1", port=0) as srv:
        host, port = srv.start()
        assert host == "::1" and port > 0
        assert srv.url == f"http://[::1]:{port}"
        client = RewardHTTPClient(srv.url)
        health = client.health()
        assert health["evaluator_identity"] == srv.evaluator_identity
        batch = client.score_batch([{"candidate_id": "c1", "completion": "good"}])
        assert batch.rewards == [1.0]
        assert batch.controls_passed is True

    # Idempotent validate_request with top-level task_id & precomputed request_sha256 (Minor 1)
    seen_task_ids: list[str | None] = []

    def _task_recording_scorer(cand: RewardCandidate) -> float:
        seen_task_ids.append(cand.task_id)
        return 1.0 if "good" in cand.completion else 0.0

    raw_req: dict[str, Any] = {
        "request_id": "req-idem-1",
        "task_id": "top-task-1",
        "candidates": [{"candidate_id": "c1", "completion": "good"}],
    }
    raw_req["request_sha256"] = request_digest(raw_req)
    norm1 = validate_request(raw_req)
    norm2 = validate_request(norm1)
    assert norm1 == norm2
    with RewardServer(_task_recording_scorer) as task_srv:
        resp = task_srv.score(norm2)
        assert resp["task_id"] == "top-task-1"
    assert seen_task_ids == ["top-task-1"]

    # Reserved '__control__:' candidate_id prefix rejected (Minor 2)
    with pytest.raises(RewardRequestError, match="__control__:"):
        normalize_score_request(
            {"candidates": [{"candidate_id": "__control__:positive", "completion": "good"}]}
        )
    st, _h, err_raw = dispatch_http_request(
        RewardServer(_simple_scorer),
        method="POST",
        path="/score",
        body=dump_strict_json(
            {"candidates": [{"candidate_id": "__control__:spoof", "completion": "good"}]}
        ),
    )
    assert st == 400 and json.loads(err_raw)["error"] == "request"


def test_http11_keepalive_connection_close_and_ipv6_loopback_consistency():
    # Early POST errors (413, 411, 400) close HTTP/1.1 connection cleanly so subsequent GET /health -> 200
    with RewardServer(_simple_scorer, controls=_simple_controls(), max_request_bytes=128) as srv:
        host, port = srv.start()
        conn = http.client.HTTPConnection(host, port, timeout=5.0)
        oversize_body = (
            b'{"candidates": [{"candidate_id": "c1", "completion": "' + b"a" * 200 + b'"}]}'
        )
        conn.request(
            "POST",
            "/score",
            body=oversize_body,
            headers={"Content-Length": str(len(oversize_body))},
        )
        r1 = conn.getresponse()
        r1.read()
        assert r1.status == 413
        assert (r1.getheader("Connection") or "").lower() == "close"

        conn.request("GET", "/health")
        r2 = conn.getresponse()
        health_body = json.loads(r2.read())
        assert r2.status == 200
        assert health_body["status"] == "ok"

        # 411 Missing Content-Length followed by GET /health -> 200
        conn.putrequest("POST", "/score")
        conn.endheaders()
        r3 = conn.getresponse()
        r3.read()
        assert r3.status == 411
        assert (r3.getheader("Connection") or "").lower() == "close"

        conn.request("GET", "/health")
        r4 = conn.getresponse()
        r4.read()
        assert r4.status == 200

        # 400 Invalid Content-Length followed by GET /health -> 200
        conn.putrequest("POST", "/score")
        conn.putheader("Content-Length", "not-an-int")
        conn.endheaders()
        r5 = conn.getresponse()
        r5.read()
        assert r5.status == 400
        assert (r5.getheader("Connection") or "").lower() == "close"

        conn.request("GET", "/health")
        r6 = conn.getresponse()
        r6.read()
        assert r6.status == 200
        conn.close()

    # Canonical IPv6 loopback detection consistent between RewardServer and RewardClientConfig
    cfg_uncompressed = RewardClientConfig(base_url="http://[0:0:0:0:0:0:0:1]:8787")
    assert cfg_uncompressed.normalized_base_url == "http://[0:0:0:0:0:0:0:1]:8787"
    srv_uncompressed = RewardServer(_simple_scorer, host="0:0:0:0:0:0:0:1", port=0)
    assert srv_uncompressed.host == "0:0:0:0:0:0:0:1"
    with pytest.raises(RewardConfigError):
        RewardClientConfig(base_url="http://[2001:db8::1]:8787")
    cfg_public_v6 = RewardClientConfig(
        base_url="http://[2001:db8::1]:8787",
        allow_non_loopback=True,
    )
    assert cfg_public_v6.allow_non_loopback is True


def test_spool_backend_handles_einval_via_os_link_and_refuses_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from nlop.rewards import client as reward_client

    spool_dir = tmp_path / "spool_einval"
    backend = SpoolRewardBackend(spool_dir, timeout_seconds=1.0, poll_interval=0.02)

    # 1) NFS-style EINVAL on rename_exclusive publishes atomically via os.link with zero .tmp files
    monkeypatch.setattr(
        reward_client,
        "rename_exclusive",
        lambda _src, _dst: (_ for _ in ()).throw(OSError(errno.EINVAL, "Invalid argument")),
    )
    target = backend.requests_dir / "req_clean.json"
    backend._write_request_exclusive(target, b'{"ok": true}\n')
    assert target.read_bytes() == b'{"ok": true}\n'
    assert [p.name for p in backend.requests_dir.iterdir()] == ["req_clean.json"]

    # 2) Existing target must raise RewardRequestError and preserve existing contents
    with pytest.raises(RewardRequestError, match="already exists"):
        backend._write_request_exclusive(target, b'{"overwrite": true}\n')
    assert target.read_bytes() == b'{"ok": true}\n'
    assert [p.name for p in backend.requests_dir.iterdir()] == ["req_clean.json"]

    # 3) Concurrent race where target appears before os.link must also raise RewardRequestError
    raced_target = backend.requests_dir / "req_raced.json"

    def _race_then_einval(_src: Path, dst: Path) -> None:
        dst.write_bytes(b'{"winner": "other"}\n')
        raise OSError(errno.EINVAL, "Invalid argument")

    monkeypatch.setattr(reward_client, "rename_exclusive", _race_then_einval)
    with pytest.raises(RewardRequestError, match="already exists"):
        backend._write_request_exclusive(raced_target, b'{"loser": "me"}\n')
    assert raced_target.read_bytes() == b'{"winner": "other"}\n'
    assert sorted(p.name for p in backend.requests_dir.iterdir()) == [
        "req_clean.json",
        "req_raced.json",
    ]

    # 4) If os.link itself returns ENOTSUP, fallback checks existence then replaces atomically
    monkeypatch.setattr(
        reward_client,
        "rename_exclusive",
        lambda _src, _dst: (_ for _ in ()).throw(OSError(errno.EINVAL, "Invalid argument")),
    )
    monkeypatch.setattr(
        reward_client.os,
        "link",
        lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.ENOTSUP, "Not supported")),
    )
    fallback_target = backend.requests_dir / "req_fallback.json"
    backend._write_request_exclusive(fallback_target, b'{"fallback": true}\n')
    assert fallback_target.read_bytes() == b'{"fallback": true}\n'
    with pytest.raises(RewardRequestError, match="already exists"):
        backend._write_request_exclusive(fallback_target, b'{"overwrite": true}\n')
    assert fallback_target.read_bytes() == b'{"fallback": true}\n'
