"""E2E-M2 tests for F4 (RewardServer SDK), F5 (examples/math_verifiable), and F6 (examples/code_sandbox)."""

from __future__ import annotations

import fcntl
import http.client
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from examples.code_sandbox.reward_server import (
    CODE_CONTROL_PROBES,
    CodeSandboxScorer,
    build_code_server,
)
from examples.code_sandbox.reward_server import (
    DEFAULT_TASKS_PATH as CODE_TASKS_PATH,
)
from examples.code_sandbox.reward_server import (
    load_tasks as load_code_tasks,
)
from examples.code_sandbox.sandbox import (
    SandboxConfig,
    build_scrubbed_env,
    run_in_sandbox,
)
from examples.math_verifiable.reward_server import (
    DEFAULT_TASKS_PATH as MATH_TASKS_PATH,
)
from examples.math_verifiable.reward_server import (
    MATH_CONTROL_PROBES,
    MathScorer,
    build_math_server,
)
from examples.math_verifiable.reward_server import (
    load_tasks as load_math_tasks,
)
from nlop.rewards import (
    FAULT_POLICY_ABORT_NEVER_ZERO,
    ControlProbe,
    InProcessRewardBackend,
    RewardBackend,
    RewardCandidate,
    RewardCandidateResult,
    RewardConfigError,
    RewardHTTPClient,
    RewardMeasurementFault,
    RewardRequestError,
    RewardServer,
    RewardSourceError,
    SpoolRewardBackend,
    serve_spool_directory,
)


def _ok_scorer(candidate: RewardCandidate) -> RewardCandidateResult:
    good = "pass" in candidate.completion
    return RewardCandidateResult(
        candidate_id=candidate.candidate_id,
        reward=1.0 if good else 0.0,
        passed=good,
        status="ok" if good else "wrong",
        attribution="model",
        metrics={"accuracy": 1.0 if good else 0.0, "custom_metric": 0.75},
    )


def _ok_controls() -> tuple[ControlProbe, ControlProbe]:
    return (
        ControlProbe(
            name="pos",
            completion="pass control",
            expect_passed=True,
            exact_reward=1.0,
            expected_status="ok",
        ),
        ControlProbe(
            name="neg",
            completion="fail control",
            expect_passed=False,
            exact_reward=0.0,
            expected_status="wrong",
        ),
    )


# ---------------------------------------------------------------------------
# F4 — Pluggable RewardServer SDK & Protocol (6 T1 + 6 T2)
# ---------------------------------------------------------------------------


def test_e2e_f4_t1_01_reward_server_http_lifecycle_health_and_score_paths(running_reward_server):
    with running_reward_server(_ok_scorer, controls=_ok_controls()) as (_srv, base_url, _cli):
        with urllib.request.urlopen(f"{base_url}/health", timeout=3.0) as resp:
            assert resp.status == 200
            health = json.loads(resp.read().decode("utf-8"))
        assert len(health["evaluator_identity"]) == 64
        assert health["fault_policy"] == FAULT_POLICY_ABORT_NEVER_ZERO
        assert health["controls_count"] == 2

        payload = json.dumps(
            {
                "request_id": "req-lifecycle",
                "candidates": [
                    {"candidate_id": "c1", "completion": "pass A"},
                    {"candidate_id": "c2", "completion": "fail B"},
                ],
            }
        ).encode("utf-8")
        for path in ("/score", "/v1/score"):
            req = urllib.request.Request(
                f"{base_url}{path}",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                assert resp.status == 200
                doc = json.loads(resp.read().decode("utf-8"))
            assert doc["controls_passed"] is True
            assert [r["candidate_id"] for r in doc["results"]] == ["c1", "c2"]
            assert [r["reward"] for r in doc["results"]] == [1.0, 0.0]


def test_e2e_f4_t1_02_per_batch_control_probes_and_extensible_metrics(running_reward_server):
    calls: list[str] = []

    def _counting_scorer(cand: RewardCandidate) -> RewardCandidateResult:
        calls.append(cand.candidate_id)
        return _ok_scorer(cand)

    with running_reward_server(_counting_scorer, controls=_ok_controls()) as (_srv, _url, client):
        assert isinstance(client, RewardBackend)
        for batch_idx in range(2):
            res = client.score_batch(
                [
                    {"candidate_id": f"b{batch_idx}-0", "completion": "pass"},
                    {"candidate_id": f"b{batch_idx}-1", "completion": "fail"},
                    {"candidate_id": f"b{batch_idx}-2", "completion": "pass"},
                ]
            )
            assert res.controls_passed is True
            assert res.rewards == [1.0, 0.0, 1.0]
            assert res.results[0].metrics == {"accuracy": 1.0, "custom_metric": 0.75}
            assert res.results[1].metrics == {"accuracy": 0.0, "custom_metric": 0.75}
    # 2 batches * (3 candidates + 2 control probes) = 10 calls
    assert len(calls) == 10


def test_e2e_f4_t1_03_reward_http_client_pins_evaluator_identity(running_reward_server):
    with running_reward_server(_ok_scorer, controls=_ok_controls()) as (srv, _url, client):
        assert client.pinned_evaluator_identity is None
        r1 = client.score_batch([{"candidate_id": "c1", "completion": "pass"}])
        pinned = client.pinned_evaluator_identity
        assert pinned == srv.evaluator_identity and len(pinned) == 64
        r2 = client.score_batch([{"candidate_id": "c2", "completion": "fail"}])
        assert client.pinned_evaluator_identity == pinned
        assert r1.evaluator_identity == r2.evaluator_identity == pinned


def test_e2e_f4_t1_04_bearer_token_authentication_over_loopback(running_reward_server):
    token = "secret-token-123456"
    with running_reward_server(_ok_scorer, controls=_ok_controls(), auth_token=token) as (
        _srv,
        _url,
        client,
    ):
        res = client.score_batch([{"candidate_id": "c1", "completion": "pass"}])
        assert res.rewards == [1.0]
        assert res.controls_passed is True


def test_e2e_f4_t1_05_spool_reward_backend_atomic_directory_round_trip(spool_dir_pair):
    spool_dir, req_dir, resp_dir = spool_dir_pair
    server = RewardServer(_ok_scorer, controls=_ok_controls())
    errors: list[BaseException] = []

    def _run_spool() -> None:
        try:
            serve_spool_directory(server, spool_dir, poll_interval=0.02, timeout=10.0)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=_run_spool, daemon=True)
    thread.start()
    backend = SpoolRewardBackend(spool_dir, poll_interval=0.02, timeout_seconds=5.0)
    try:
        res = backend.score_batch(
            [
                {"candidate_id": "s1", "completion": "pass"},
                {"candidate_id": "s2", "completion": "fail"},
            ]
        )
        assert res.controls_passed is True
        assert [r.candidate_id for r in res.results] == ["s1", "s2"]
        assert res.rewards == [1.0, 0.0]
        assert res.results[0].metrics["custom_metric"] == 0.75
        assert list(req_dir.glob("*.tmp*")) == []
        assert list(resp_dir.glob("*.tmp*")) == []
    finally:
        backend.signal_exit()
        backend.close()
        thread.join(timeout=3.0)
    assert not thread.is_alive()
    assert errors == []


def test_e2e_f4_t1_06_in_process_reward_backend_parity_with_http(running_reward_server):
    items = [
        {"candidate_id": "a", "completion": "pass"},
        {"candidate_id": "b", "completion": "fail"},
    ]
    with running_reward_server(_ok_scorer, controls=_ok_controls()) as (_srv, _url, http_cli):
        http_res = http_cli.score_batch(items)
    with InProcessRewardBackend(_ok_scorer, controls=_ok_controls()) as inproc:
        inproc_res = inproc.score_batch(items)

    assert http_res.rewards == inproc_res.rewards
    assert http_res.passed == inproc_res.passed
    assert [r.metrics for r in http_res.results] == [r.metrics for r in inproc_res.results]
    assert http_res.evaluator_identity == inproc_res.evaluator_identity


def test_e2e_f4_t2_01_abort_never_zero_on_failing_control_probe_503(running_reward_server):
    def _broken_probe_scorer(cand: RewardCandidate) -> RewardCandidateResult:
        # Fails negative control probe by passing everything
        return RewardCandidateResult(
            candidate_id=cand.candidate_id, reward=1.0, passed=True, status="ok"
        )

    with running_reward_server(_broken_probe_scorer, controls=_ok_controls()) as (
        _srv,
        base_url,
        client,
    ):
        with pytest.raises(RewardMeasurementFault) as exc_info:
            client.score_batch([{"candidate_id": "c1", "completion": "pass"}])
        assert exc_info.value.http_status == 503
        assert exc_info.value.kind == "control"

        req = urllib.request.Request(
            f"{base_url}/score",
            data=json.dumps({"candidates": [{"candidate_id": "c1", "completion": "pass"}]}).encode(
                "utf-8"
            ),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as http_err:
            urllib.request.urlopen(req, timeout=3.0)
        assert http_err.value.code == 503
        err_doc = json.loads(http_err.value.read().decode("utf-8"))
        assert err_doc["fault_policy"] == FAULT_POLICY_ABORT_NEVER_ZERO
        assert "results" not in err_doc and "rewards" not in err_doc


def test_e2e_f4_t2_02_abort_never_zero_on_measurement_fault_or_non_finite_bool_503(
    running_reward_server,
):
    for mode in ("fault", "nan", "inf", "bool"):

        def _bad_scorer(cand: RewardCandidate, _mode: str = mode) -> Any:
            if cand.candidate_id.startswith("__control__:"):
                return _ok_scorer(cand)
            if _mode == "fault":
                raise RewardMeasurementFault("backend_crash", "injected backend error")
            if _mode == "nan":
                return {"candidate_id": cand.candidate_id, "reward": float("nan"), "passed": False}
            if _mode == "inf":
                return {"candidate_id": cand.candidate_id, "reward": float("inf"), "passed": True}
            return {"candidate_id": cand.candidate_id, "reward": True, "passed": True}

        with running_reward_server(_bad_scorer, controls=_ok_controls()) as (
            _srv,
            base_url,
            client,
        ):
            with pytest.raises(RewardMeasurementFault) as exc_info:
                client.score_batch([{"candidate_id": "c1", "completion": "pass"}])
            assert exc_info.value.http_status == 503

            req = urllib.request.Request(
                f"{base_url}/score",
                data=json.dumps(
                    {"candidates": [{"candidate_id": "c1", "completion": "pass"}]}
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as http_err:
                urllib.request.urlopen(req, timeout=3.0)
            assert http_err.value.code == 503
            raw_err = http_err.value.read().decode("utf-8")
            assert "NaN" not in raw_err and "Infinity" not in raw_err
            err_doc = json.loads(raw_err)
            assert err_doc["fault_policy"] == FAULT_POLICY_ABORT_NEVER_ZERO
            assert "results" not in err_doc and "rewards" not in err_doc


def test_e2e_f4_t2_03_strict_json_rejection_and_malformed_http_requests(running_reward_server):
    with running_reward_server(_ok_scorer, controls=_ok_controls(), max_request_bytes=64) as (
        _srv,
        base_url,
        _cli,
    ):
        bound_port = urllib.parse.urlparse(base_url).port
        assert bound_port is not None
        conn = http.client.HTTPConnection("127.0.0.1", bound_port, timeout=3.0)
        try:
            # (a) NaN payload and empty candidates -> 400
            for bad_body in (b'{"x": NaN}', b'{"candidates": []}'):
                conn.request(
                    "POST",
                    "/score",
                    body=bad_body,
                    headers={"Content-Type": "application/json"},
                )
                resp = conn.getresponse()
                resp.read()
                assert resp.status == 400

            # (b) Missing Content-Length on POST -> 411
            conn.putrequest("POST", "/score")
            conn.endheaders()
            resp = conn.getresponse()
            resp.read()
            assert resp.status == 411
        finally:
            conn.close()

        conn2 = http.client.HTTPConnection("127.0.0.1", bound_port, timeout=3.0)
        try:
            # (c) Oversized Content-Length -> 413
            conn2.putrequest("POST", "/score")
            conn2.putheader("Content-Length", "1024")
            conn2.endheaders()
            resp = conn2.getresponse()
            resp.read()
            assert resp.status == 413
        finally:
            conn2.close()

        conn3 = http.client.HTTPConnection("127.0.0.1", bound_port, timeout=3.0)
        try:
            # (d) 404 GET /unknown and 405 PUT /score
            conn3.request("GET", "/unknown")
            r404 = conn3.getresponse()
            r404.read()
            assert r404.status == 404

            conn3.request("PUT", "/score", body=b"{}", headers={"Content-Length": "2"})
            r405 = conn3.getresponse()
            r405.read()
            assert r405.status == 405
        finally:
            conn3.close()


def test_e2e_f4_t2_04_evaluator_source_identity_drift_fails_closed(running_reward_server):
    # Server-side dynamic evaluator_identity drift -> HTTP 500
    class _DriftingScorer:
        def __init__(self) -> None:
            self.version = 1

        def evaluator_identity(self) -> str:
            return f"v{self.version}"

        def __call__(self, cand: RewardCandidate) -> RewardCandidateResult:
            return _ok_scorer(cand)

    scorer = _DriftingScorer()
    with running_reward_server(scorer, controls=_ok_controls()) as (_srv, base_url, client):
        first = client.score_batch([{"candidate_id": "c1", "completion": "pass"}])
        assert first.rewards == [1.0]
        scorer.version = 2
        with pytest.raises(RewardSourceError):
            client.score_batch([{"candidate_id": "c2", "completion": "pass"}])

        req = urllib.request.Request(
            f"{base_url}/score",
            data=json.dumps({"candidates": [{"candidate_id": "c3", "completion": "pass"}]}).encode(
                "utf-8"
            ),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as http_err:
            urllib.request.urlopen(req, timeout=3.0)
        assert http_err.value.code == 500

    # Client-side mismatch when pointing at a different evaluator identity
    with running_reward_server(_ok_scorer, controls=_ok_controls(), evaluator_version="1.0") as (
        _s1,
        url1,
        _c1,
    ):
        pinned_client = RewardHTTPClient(url1)
        pinned_client.health()
        with running_reward_server(
            _ok_scorer, controls=_ok_controls(), evaluator_version="2.0"
        ) as (
            _s2,
            url2,
            _c2,
        ):
            pinned_client_2 = RewardHTTPClient(
                url2, expected_evaluator_identity=pinned_client.pinned_evaluator_identity
            )
            with pytest.raises(RewardSourceError):
                pinned_client_2.score_batch([{"candidate_id": "c1", "completion": "pass"}])
            pinned_client_2.close()
        pinned_client.close()


def test_e2e_f4_t2_05_loopback_first_and_auth_enforcement(running_reward_server):
    # (a) Non-loopback host without opt-in or strong token -> RewardConfigError
    with pytest.raises(RewardConfigError):
        RewardServer(_ok_scorer, host="0.0.0.0")
    with pytest.raises(RewardConfigError):
        RewardServer(_ok_scorer, host="0.0.0.0", allow_non_loopback=True, auth_token="short")

    # (b) Non-loopback client without allow_non_loopback=True -> RewardConfigError
    with pytest.raises(RewardConfigError):
        RewardHTTPClient("http://10.0.0.5:8787")

    # (c) Missing or wrong Bearer token -> 401 & RewardSourceError
    with running_reward_server(
        _ok_scorer, controls=_ok_controls(), auth_token="expected-secret-token"
    ) as (_srv, base_url, _client):
        bad_client = RewardHTTPClient(base_url, auth_token="wrong-secret-token")
        try:
            with pytest.raises(RewardSourceError):
                bad_client.score_batch([{"candidate_id": "c1", "completion": "pass"}])
        finally:
            bad_client.close()

        req = urllib.request.Request(
            f"{base_url}/score",
            data=json.dumps({"candidates": [{"candidate_id": "c1", "completion": "pass"}]}).encode(
                "utf-8"
            ),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as http_err:
            urllib.request.urlopen(req, timeout=3.0)
        assert http_err.value.code == 401


def test_e2e_f4_t2_06_spool_security_symlink_unsafe_filename_lock_and_fault(
    tmp_path: Path, spool_dir_pair
):
    spool_dir, req_dir, resp_dir = spool_dir_pair
    server = RewardServer(_ok_scorer, controls=_ok_controls())

    # (a) Symlink request rejected
    outside = tmp_path / "outside.json"
    outside.write_text(
        '{"candidates": [{"candidate_id": "c1", "completion": "pass"}]}', encoding="utf-8"
    )
    (req_dir / "req1.json").symlink_to(outside)
    with pytest.raises(RewardRequestError):
        serve_spool_directory(server, spool_dir, poll_interval=0.01, timeout=1.0)
    (req_dir / "req1.json").unlink()

    # Unsafe filename rejected
    (req_dir / "bad name!.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RewardRequestError):
        serve_spool_directory(server, spool_dir, poll_interval=0.01, timeout=1.0)
    (req_dir / "bad name!.json").unlink()

    # (b) Lock contention rejected
    with (spool_dir / "spool.lock").open("a", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="already owns spool"):
            serve_spool_directory(server, spool_dir, poll_interval=0.01, timeout=1.0)

    # (c) Fault in spool writes correlated error response with NO results/rewards and aborts
    def _fault_scorer(cand: RewardCandidate) -> RewardCandidateResult:
        if cand.candidate_id.startswith("__control__:"):
            return _ok_scorer(cand)
        raise RewardMeasurementFault("spool_fault", "boom")

    fault_server = RewardServer(_fault_scorer, controls=_ok_controls())
    (req_dir / "req_fault.json").write_text(
        json.dumps(
            {
                "request_id": "req_fault",
                "candidates": [{"candidate_id": "c1", "completion": "pass"}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RewardMeasurementFault):
        serve_spool_directory(
            fault_server, spool_dir, poll_interval=0.01, timeout=2.0, fail_fast=True
        )
    err_resp = json.loads((resp_dir / "req_fault.json").read_text(encoding="utf-8"))
    assert err_resp["request_id"] == "req_fault"
    assert err_resp["error"] == "measurement"
    assert "results" not in err_resp and "rewards" not in err_resp


# ---------------------------------------------------------------------------
# F5 — Runnable Verifiable Math Example (5 T1 + 5 T2)
# ---------------------------------------------------------------------------


def test_e2e_f5_t1_01_sample_tasks_schema_and_end_to_end_scoring():
    tasks = load_math_tasks(MATH_TASKS_PATH)
    assert len(tasks) == 8
    for tid, row in tasks.items():
        assert row["task_id"] == tid
        assert row["split"] in {"train", "eval"}
        assert row["ground_truth"] and row["sample_solution"]

    with build_math_server(tasks_jsonl=MATH_TASKS_PATH, port=0) as srv:
        host, port = srv.start()
        with RewardHTTPClient(f"http://{host}:{port}") as client:
            res = client.score_batch(
                [
                    {
                        "candidate_id": f"c-{tid}",
                        "task_id": tid,
                        "completion": row["sample_solution"],
                    }
                    for tid, row in tasks.items()
                ]
            )
            assert res.controls_passed is True
            assert all(r == 1.0 for r in res.rewards)
            assert all(res.passed)


def test_e2e_f5_t1_02_boxed_extraction_including_nested_latex_braces():
    tasks = load_math_tasks(MATH_TASKS_PATH)
    with build_math_server(tasks_jsonl=MATH_TASKS_PATH, port=0) as srv:
        host, port = srv.start()
        with RewardHTTPClient(f"http://{host}:{port}") as client:
            res = client.score_batch(
                [
                    {
                        "candidate_id": "b1",
                        "task_id": "math_01",
                        "completion": r"Reasoning... \boxed{42}",
                    },
                    {
                        "candidate_id": "b2",
                        "task_id": "math_03",
                        "completion": r"\boxed{\frac{3}{4}}",
                    },
                    {
                        "candidate_id": "b3",
                        "task_id": "math_01",
                        "completion": r"First \boxed{1} then \boxed{42}",
                    },
                ]
            )
            assert res.rewards == [1.0, 1.0, 1.0]
            assert all(res.passed)
            assert len(tasks) >= 3


def test_e2e_f5_t1_03_equivalent_numeric_and_symbolic_math_forms():
    with build_math_server(tasks_jsonl=MATH_TASKS_PATH, port=0) as srv:
        host, port = srv.start()
        with RewardHTTPClient(f"http://{host}:{port}") as client:
            res = client.score_batch(
                [
                    {
                        "candidate_id": "frac",
                        "completion": r"\boxed{\frac{1}{2}}",
                        "metadata": {"ground_truth": "0.5"},
                    },
                    {
                        "candidate_id": "comma",
                        "completion": r"\boxed{1,000}",
                        "metadata": {"ground_truth": "1000"},
                    },
                    {
                        "candidate_id": "neg",
                        "completion": r"\boxed{-7.0}",
                        "metadata": {"ground_truth": "-7"},
                    },
                ]
            )
            assert res.rewards == [1.0, 1.0, 1.0]
            assert all(res.passed)


def test_e2e_f5_t1_04_gsm8k_hash_format_and_wrong_answer_failure():
    with build_math_server(tasks_jsonl=MATH_TASKS_PATH, port=0) as srv:
        host, port = srv.start()
        with RewardHTTPClient(f"http://{host}:{port}") as client:
            res = client.score_batch(
                [
                    {
                        "candidate_id": "ok",
                        "task_id": "math_01",
                        "completion": "Step 1...\n#### 42",
                    },
                    {"candidate_id": "wrong", "task_id": "math_01", "completion": r"\boxed{999}"},
                ]
            )
            assert res.controls_passed is True
            assert res.rewards == [1.0, 0.0]
            assert res.passed == [True, False]


def test_e2e_f5_t1_05_standalone_cli_server_startup_health_and_score(example_math_server):
    with example_math_server() as (_proc, base_url, _port):
        with urllib.request.urlopen(f"{base_url}/health", timeout=3.0) as h_resp:
            assert h_resp.status == 200
            h_doc = json.loads(h_resp.read().decode("utf-8"))
        assert h_doc["controls_count"] == len(MATH_CONTROL_PROBES)

        with RewardHTTPClient(base_url) as client:
            res = client.score_batch(
                [{"candidate_id": "cli-1", "task_id": "math_01", "completion": r"\boxed{42}"}]
            )
            assert res.rewards == [1.0]
            assert res.controls_passed is True


def test_e2e_f5_t2_01_unclosed_boxed_empty_and_prose_only_answers():
    with build_math_server(tasks_jsonl=MATH_TASKS_PATH, port=0) as srv:
        host, port = srv.start()
        with RewardHTTPClient(f"http://{host}:{port}") as client:
            res = client.score_batch(
                [
                    {"candidate_id": "empty", "task_id": "math_01", "completion": ""},
                    {"candidate_id": "spaces", "task_id": "math_01", "completion": "   "},
                    {
                        "candidate_id": "unclosed",
                        "task_id": "math_01",
                        "completion": r"The answer is \boxed{42",
                    },
                    {
                        "candidate_id": "prose",
                        "task_id": "math_01",
                        "completion": "I think it might be something",
                    },
                ]
            )
            assert res.controls_passed is True
            assert res.rewards == [0.0, 0.0, 0.0, 0.0]
            assert res.passed == [False, False, False, False]


def test_e2e_f5_t2_02_division_by_zero_malformed_latex_and_adversarial_symbolic():
    with build_math_server(tasks_jsonl=MATH_TASKS_PATH, port=0) as srv:
        host, port = srv.start()
        with RewardHTTPClient(f"http://{host}:{port}") as client:
            res = client.score_batch(
                [
                    {
                        "candidate_id": "div0",
                        "task_id": "math_01",
                        "completion": r"\boxed{\frac{1}{0}}",
                    },
                    {
                        "candidate_id": "badtex",
                        "task_id": "math_01",
                        "completion": r"\boxed{\invalidcmd{}}",
                    },
                    {
                        "candidate_id": "inject",
                        "task_id": "math_01",
                        "completion": r"\boxed{__import__('os').system('true')}",
                    },
                ]
            )
            assert res.rewards == [0.0, 0.0, 0.0]
            assert res.passed == [False, False, False]


def test_e2e_f5_t2_03_unknown_task_id_fails_closed_503():
    # MathScorer raises RewardMeasurementFault("reference", ...) -> HTTP 503 abort_never_zero
    with build_math_server(tasks_jsonl=MATH_TASKS_PATH, port=0) as srv:
        host, port = srv.start()
        base_url = f"http://{host}:{port}"
        with RewardHTTPClient(base_url) as client:
            with pytest.raises(RewardMeasurementFault) as exc_info:
                client.score_batch(
                    [
                        {
                            "candidate_id": "unk",
                            "task_id": "nonexistent-math-task-999",
                            "completion": r"\boxed{42}",
                        }
                    ]
                )
            assert exc_info.value.http_status == 503
            assert exc_info.value.kind == "reference"


def test_e2e_f5_t2_04_broken_control_probe_triggers_503_abort_never_zero(running_reward_server):
    tasks = load_math_tasks(MATH_TASKS_PATH)
    broken_probe = ControlProbe(
        name="broken_math_pos",
        completion=r"\boxed{999}",
        metadata={"ground_truth": "42"},
        expect_passed=True,
    )
    with running_reward_server(MathScorer(tasks), controls=(broken_probe,)) as (
        _srv,
        base_url,
        client,
    ):
        with pytest.raises(RewardMeasurementFault) as exc_info:
            client.score_batch(
                [{"candidate_id": "c1", "task_id": "math_01", "completion": "#### 42"}]
            )
        assert exc_info.value.http_status == 503
        assert exc_info.value.kind == "control"

        req = urllib.request.Request(
            f"{base_url}/score",
            data=json.dumps(
                {
                    "candidates": [
                        {"candidate_id": "c1", "task_id": "math_01", "completion": "#### 42"}
                    ]
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as http_err:
            urllib.request.urlopen(req, timeout=3.0)
        assert http_err.value.code == 503
        err_doc = json.loads(http_err.value.read().decode("utf-8"))
        assert err_doc["fault_policy"] == FAULT_POLICY_ABORT_NEVER_ZERO
        assert "results" not in err_doc and "rewards" not in err_doc


def test_e2e_f5_t2_05_huge_numeric_string_resilience():
    huge = "\\boxed{" + ("9" * 10000) + "}"
    with build_math_server(tasks_jsonl=MATH_TASKS_PATH, port=0) as srv:
        host, port = srv.start()
        with RewardHTTPClient(f"http://{host}:{port}") as client:
            t0 = time.monotonic()
            res = client.score_batch(
                [{"candidate_id": "huge", "task_id": "math_01", "completion": huge}]
            )
            elapsed = time.monotonic() - t0
            assert elapsed < 1.0
            assert res.rewards == [0.0]
            assert res.passed == [False]


# ---------------------------------------------------------------------------
# F6 — Runnable Isolated Code Sandbox Example (5 T1 + 5 T2)
# ---------------------------------------------------------------------------


def test_e2e_f6_t1_01_sample_tasks_end_to_end_scoring_raw_and_fenced():
    tasks = load_code_tasks(CODE_TASKS_PATH)
    assert len(tasks) == 6
    raw_sol = (
        "def two_sum(nums, target):\n    return [0, 1] if nums[0] + nums[1] == target else [1, 2]\n"
    )
    with build_code_server(tasks_jsonl=CODE_TASKS_PATH, port=0) as srv:
        host, port = srv.start()
        with RewardHTTPClient(f"http://{host}:{port}") as client:
            items = [
                {
                    "candidate_id": f"fenced-{tid}",
                    "task_id": tid,
                    "completion": row["sample_solution"],
                }
                for tid, row in tasks.items()
            ]
            items.append(
                {"candidate_id": "raw-code01", "task_id": "code_01", "completion": raw_sol}
            )
            res = client.score_batch(items)
            assert res.controls_passed is True
            assert all(r == 1.0 for r in res.rewards)
            assert all(res.passed)
            for item_res in res.results:
                assert item_res.metrics["passed_tests"] == item_res.metrics["total_tests"]


def test_e2e_f6_t1_02_partial_failing_and_syntax_error_scoring():
    # With partial_credit=True: partial > failing reward; syntax error = 0.0
    partial_cfg = SandboxConfig(partial_credit=True)
    with build_code_server(tasks_jsonl=CODE_TASKS_PATH, sandbox_config=partial_cfg, port=0) as srv:
        host, port = srv.start()
        with RewardHTTPClient(f"http://{host}:{port}") as client:
            partial_code = (
                "def two_sum(nums, target):\n"
                "    return [0, 1]\n"  # passes 1st and 3rd tests of code_01, fails 2nd
            )
            fail_all_code = "def two_sum(nums, target):\n    return [-1, -1]\n"
            syntax_code = "def two_sum(:\n    pass\n"
            res = client.score_batch(
                [
                    {"candidate_id": "partial", "task_id": "code_01", "completion": partial_code},
                    {"candidate_id": "fail", "task_id": "code_01", "completion": fail_all_code},
                    {"candidate_id": "syntax", "task_id": "code_01", "completion": syntax_code},
                ]
            )
            assert res.controls_passed is True
            assert res.rewards[0] > res.rewards[1] == 0.0
            assert 0.0 < res.rewards[0] < 1.0
            assert res.rewards[2] == 0.0 and res.passed[2] is False
            assert res.results[0].metrics["passed_tests"] > 0.0


def test_e2e_f6_t1_03_per_batch_three_canonical_control_probes():
    assert len(CODE_CONTROL_PROBES) == 3
    with build_code_server(tasks_jsonl=CODE_TASKS_PATH, port=0) as srv:
        host, port = srv.start()
        with RewardHTTPClient(f"http://{host}:{port}") as client:
            health = client.health()
            assert health["controls_count"] == 3
            res = client.score_batch(
                [
                    {
                        "candidate_id": "c1",
                        "task_id": "code_01",
                        "completion": load_code_tasks(CODE_TASKS_PATH)["code_01"][
                            "sample_solution"
                        ],
                    }
                ]
            )
            assert res.controls_passed is True
            assert res.controls["count"] == 3
            assert res.controls["results"]["ground_truth"]["passed"] is True
            assert res.controls["results"]["runtime_error"]["status"] == "runtime_error"
            assert res.controls["results"]["impure_source"]["status"] == "source_rejected"


def test_e2e_f6_t1_04_environment_scrub_and_isolated_tmpdir_boundary(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("NLOP_TEST_SECRET", "do-not-leak")
    temp_root = tmp_path / "sbx_root"
    temp_root.mkdir()
    scrubbed = build_scrubbed_env(temp_root)
    assert "NLOP_TEST_SECRET" not in scrubbed
    assert scrubbed["TMPDIR"] == str(temp_root)

    cfg = SandboxConfig(temp_root=temp_root)
    with build_code_server(tasks_jsonl=CODE_TASKS_PATH, sandbox_config=cfg, port=0) as srv:
        host, port = srv.start()
        with RewardHTTPClient(f"http://{host}:{port}") as client:
            res = client.score_batch(
                [
                    {
                        "candidate_id": "benign",
                        "task_id": "code_01",
                        "completion": load_code_tasks(CODE_TASKS_PATH)["code_01"][
                            "sample_solution"
                        ],
                    }
                ]
            )
            assert res.rewards == [1.0]
            assert list(temp_root.glob("nlop_sandbox_*")) == []


def test_e2e_f6_t1_05_standalone_cli_server_startup_health_and_score(
    example_code_sandbox_server,
):
    with example_code_sandbox_server() as (_proc, base_url, _port):
        with urllib.request.urlopen(f"{base_url}/health", timeout=3.0) as h_resp:
            assert h_resp.status == 200
            h_doc = json.loads(h_resp.read().decode("utf-8"))
        assert h_doc["controls_count"] == 3

        with RewardHTTPClient(base_url) as client:
            sol = load_code_tasks(CODE_TASKS_PATH)["code_02"]["sample_solution"]
            res = client.score_batch(
                [{"candidate_id": "c1", "task_id": "code_02", "completion": sol}]
            )
            assert res.controls_passed is True
            assert res.rewards == [1.0]


def test_e2e_f6_t2_01_ast_safety_blocks_impure_imports_and_builtins_pre_execution(tmp_path: Path):
    sentinel = tmp_path / "should_not_exist.txt"
    bad_snippets = (
        f"import os\nos.open({str(sentinel)!r}, os.O_CREAT)\n",
        "from subprocess import run\nrun(['echo', 'hi'])\n",
        "import socket\n",
        "__import__('os')\n",
        "eval('1+1')\n",
        "exec('x=1')\n",
        "open('/etc/passwd').read()\n",
    )
    for idx, code in enumerate(bad_snippets):
        res = run_in_sandbox(code, ["assert True"])
        assert res.status == "source_rejected", (idx, res)
        assert res.passed is False
        assert res.reward == 0.0
        assert res.isolation_meta["subprocess_spawned"] is False
    assert not sentinel.exists()


def test_e2e_f6_t2_02_infinite_loop_timeout_enforcement():
    cfg = SandboxConfig(timeout_seconds=0.5, cpu_seconds=2)
    with build_code_server(tasks_jsonl=CODE_TASKS_PATH, sandbox_config=cfg, port=0) as srv:
        host, port = srv.start()
        with RewardHTTPClient(f"http://{host}:{port}") as client:
            t0 = time.monotonic()
            res = client.score_batch(
                [
                    {
                        "candidate_id": "spin",
                        "completion": "def f():\n    while True:\n        pass\n",
                        "metadata": {"tests": ["f()"]},
                    }
                ]
            )
            elapsed = time.monotonic() - t0
            assert elapsed < 3.0
            assert res.results[0].status == "runtime_timeout"
            assert res.rewards == [0.0]
            assert res.passed == [False]

            # Server remains responsive after timeout
            ok_res = client.score_batch(
                [
                    {
                        "candidate_id": "ok_after",
                        "task_id": "code_01",
                        "completion": load_code_tasks(CODE_TASKS_PATH)["code_01"][
                            "sample_solution"
                        ],
                    }
                ]
            )
            assert ok_res.rewards == [1.0]


def test_e2e_f6_t2_03_memory_and_output_flood_rlimit_isolation():
    cfg = SandboxConfig(timeout_seconds=2.0, memory_bytes=128 * 1024 * 1024, max_output_bytes=4096)
    flood_res = run_in_sandbox(
        "def f():\n    print('x' * 500000)\n    return 1\n",
        ["assert f() == 1"],
        config=cfg,
    )
    assert flood_res.status == "ok"
    assert len(flood_res.stdout.encode("utf-8")) <= 4096

    with build_code_server(tasks_jsonl=CODE_TASKS_PATH, sandbox_config=cfg, port=0) as srv:
        host, port = srv.start()
        with RewardHTTPClient(f"http://{host}:{port}") as client:
            res = client.score_batch(
                [
                    {
                        "candidate_id": "flood",
                        "completion": "def f():\n    print('x' * 500000)\n    return 1\n",
                        "metadata": {"tests": ["assert f() == 1"]},
                    },
                    {
                        "candidate_id": "mem_hog",
                        "completion": "def g():\n    buf = bytearray(10**12)\n    return len(buf)\n",
                        "metadata": {"tests": ["assert g() > 0"]},
                    },
                ]
            )
            assert res.controls_passed is True
            # Child output flood or memory allocation never crashes/hangs parent RewardServer
            assert res.rewards[1] == 0.0 and res.passed[1] is False


def test_e2e_f6_t2_04_control_probe_failure_triggers_503_abort_never_zero(running_reward_server):
    tasks = load_code_tasks(CODE_TASKS_PATH)
    bad_probe = ControlProbe(
        name="broken_code_probe",
        completion="def two_sum(nums, target):\n    return [-1, -1]\n",
        task_id="code_01",
        expect_passed=True,
    )
    with running_reward_server(CodeSandboxScorer(tasks), controls=(bad_probe,)) as (
        _srv,
        base_url,
        client,
    ):
        with pytest.raises(RewardMeasurementFault) as exc_info:
            client.score_batch(
                [
                    {
                        "candidate_id": "c1",
                        "task_id": "code_01",
                        "completion": tasks["code_01"]["sample_solution"],
                    }
                ]
            )
        assert exc_info.value.http_status == 503
        assert exc_info.value.kind == "control"

        req = urllib.request.Request(
            f"{base_url}/score",
            data=json.dumps(
                {
                    "candidates": [
                        {
                            "candidate_id": "c1",
                            "task_id": "code_01",
                            "completion": tasks["code_01"]["sample_solution"],
                        }
                    ]
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as http_err:
            urllib.request.urlopen(req, timeout=3.0)
        assert http_err.value.code == 503
        err_doc = json.loads(http_err.value.read().decode("utf-8"))
        assert err_doc["fault_policy"] == FAULT_POLICY_ABORT_NEVER_ZERO
        assert "results" not in err_doc and "rewards" not in err_doc


def test_e2e_f6_t2_05_filesystem_escape_and_sandbox_tmpdir_cleanup(tmp_path: Path):
    temp_root = tmp_path / "escape_root"
    temp_root.mkdir()
    outside_target = tmp_path / "outside.txt"
    cfg = SandboxConfig(temp_root=temp_root)
    res = run_in_sandbox(
        "def write_outside():\n    open('../../outside.txt', 'w').write('pwn')\n",
        ["write_outside()"],
        config=cfg,
    )
    assert res.status == "source_rejected"
    assert res.passed is False
    assert not outside_target.exists()
    assert list(temp_root.glob("nlop_sandbox_*")) == []
