"""Unit tests for fail-closed PropagatorRewardBackend (abort_never_zero)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from nlop.propagator.client import (
    HttpResponse,
    PropagatorClient,
    extract_tar_gz_to_dict,
    pack_bytes_mapping_tar_gz,
)
from nlop.propagator.reward_backend import (
    PROPAGATOR_INFRA_FAILURE_REASONS,
    PropagatorRewardBackend,
    PropagatorRewardConfig,
    build_verifier_entrypoint_script,
    parse_verifier_output,
)
from nlop.rewards.protocol import (
    ControlProbe,
    RewardBackend,
    RewardCandidate,
    RewardConfigError,
    RewardMeasurementFault,
    RewardSourceError,
)


def _json_resp(status: int, payload: Any) -> HttpResponse:
    return HttpResponse(
        status=status,
        headers={"Content-Type": "application/json"},
        body=json.dumps(payload).encode("utf-8"),
    )


class _FakePropagatorHarness:
    """In-memory Propagator server mock for deterministic reward-backend tests."""

    def __init__(self, job_handler: Any) -> None:
        self._lock = threading.Lock()
        self._blobs: dict[str, bytes] = {}
        self._jobs: dict[str, dict[str, Any]] = {}
        self._counter = 0
        self._handler = job_handler

    def transport(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
        stream: bool,
    ) -> HttpResponse:
        if method == "POST" and url.endswith("/v1/blobs/upload-urls"):
            req = json.loads((body or b"{}").decode("utf-8"))
            dig = req["digest"]
            return _json_resp(
                200,
                {
                    "digest": dig,
                    "url": f"/v1/blobs/put/{dig}",
                    "method": "PUT",
                    "mode": "local-http",
                    "requires_api_auth": True,
                    "headers": {},
                    "expires_at": "2030-01-01T00:00:00Z",
                },
            )
        if method == "PUT" and "/v1/blobs/put/" in url:
            dig = url.split("/v1/blobs/put/", 1)[1]
            with self._lock:
                self._blobs[dig] = body or b""
            return HttpResponse(status=200, headers={}, body=b"")
        if method == "POST" and url.endswith("/v1/blobs/confirm"):
            return _json_resp(200, {"ok": True})
        if method == "POST" and url.endswith("/v1/jobs"):
            spec = json.loads((body or b"{}").decode("utf-8"))
            with self._lock:
                self._counter += 1
                job_id = f"job-rew-{self._counter}"
            in_digest = spec["input_blob"]["digest"]
            with self._lock:
                in_archive = self._blobs[in_digest]
            in_files = extract_tar_gz_to_dict(in_archive, expected_digest=in_digest)
            req_doc = json.loads(in_files["reward_request.json"].decode("utf-8"))
            record, out_files = self._handler(job_id, spec, req_doc)
            if out_files is not None:
                out_bytes, out_manifest = pack_bytes_mapping_tar_gz(out_files)
                with self._lock:
                    self._blobs[out_manifest["digest"]] = out_bytes
                record = {**record, "output_blob": out_manifest}
            with self._lock:
                self._jobs[job_id] = record
            return _json_resp(201, {"job_id": job_id, "state": "queued"})
        if method == "GET" and "/v1/jobs/" in url:
            job_id = url.rsplit("/", 1)[1]
            with self._lock:
                rec = self._jobs[job_id]
            return _json_resp(200, rec)
        if method == "POST" and url.endswith("/v1/blobs/download-urls"):
            req = json.loads((body or b"{}").decode("utf-8"))
            dig = req["digest"]
            return _json_resp(
                200,
                {
                    "digest": dig,
                    "url": f"/v1/blobs/get/{dig}",
                    "method": "GET",
                    "mode": "local-http",
                    "requires_api_auth": True,
                    "headers": {},
                    "expires_at": "2030-01-01T00:00:00Z",
                },
            )
        if method == "GET" and "/v1/blobs/get/" in url:
            dig = url.split("/v1/blobs/get/", 1)[1]
            with self._lock:
                data = self._blobs[dig]
            return HttpResponse(status=200, headers={}, body=data)
        return _json_resp(404, {"error": "not_found"})


def _default_controls() -> tuple[ControlProbe, ControlProbe]:
    return (
        ControlProbe(name="pos_ctrl", completion="42", expect_passed=True, exact_reward=1.0),
        ControlProbe(name="neg_ctrl", completion="wrong", expect_passed=False, exact_reward=0.0),
    )


def _make_config(**overrides: Any) -> PropagatorRewardConfig:
    base = {
        "image": "python-sci-cpu",
        "verifier_command": ("python3", "/input/verify.py"),
        "backend_kind": "podman-local",
        "trust_zone": "lab-vetted",
        "data_classification": "mit_low_risk_research",
        "controls": _default_controls(),
        "poll_interval_s": 0.001,
    }
    base.update(overrides)
    return PropagatorRewardConfig(**base)


def test_reward_backend_happy_path_and_model_failure_separation():
    def handler(job_id: str, spec: dict[str, Any], req_doc: dict[str, Any]):
        assert spec["max_attempts"] == 1
        assert req_doc["network_mode"] == "none"
        results = []
        for item in req_doc["candidates"] + req_doc["control_candidates"]:
            is_correct = item["completion"] == "42"
            results.append(
                {
                    "candidate_id": item["candidate_id"],
                    "reward": 1.0 if is_correct else 0.0,
                    "passed": is_correct,
                    "status": "ok" if is_correct else "wrong_answer",
                    "attribution": "model",
                }
            )
        out = {
            "request_id": req_doc["request_id"],
            "request_sha256": req_doc["request_sha256"],
            "results": results,
        }
        rec = {
            "job_id": job_id,
            "state": "succeeded",
            "reason": "ok",
            "exit_code": 0,
            "resolved_image_digest": "ghcr.io/nonlocally/python-sci-cpu@sha256:" + "1" * 64,
        }
        return rec, {"reward_result.json": json.dumps(out).encode("utf-8")}

    harness = _FakePropagatorHarness(handler)
    client = PropagatorClient(
        "https://prop.example.test", api_key="nlprop_rew_12345", transport=harness.transport
    )
    backend = PropagatorRewardBackend(client, _make_config())
    assert isinstance(backend, RewardBackend)

    # Good model answer -> 1.0, bad model answer -> 0.0 with attribution="model" (NOT a fault!).
    batch = backend.score_batch(
        [
            RewardCandidate(candidate_id="c1", completion="42"),
            RewardCandidate(candidate_id="c2", completion="bad-code-answer"),
        ],
        batch_id="b1",
        step=3,
    )
    assert batch.controls_passed is True
    assert batch.rewards == [1.0, 0.0]
    assert batch.passed == [True, False]
    assert batch.results[1].attribution == "model"
    assert batch.batch_id == "b1"
    assert batch.step == 3
    assert len(batch.evaluator_identity) == 64


@pytest.mark.parametrize("reason", sorted(PROPAGATOR_INFRA_FAILURE_REASONS))
def test_every_propagator_infra_failure_raises_measurement_fault_never_zero(reason: str):
    def failing_handler(job_id: str, spec: dict[str, Any], req_doc: dict[str, Any]):
        state = "cancelled" if reason == "cancelled_by_user" else (
            "expired" if reason == "lease_expired" else "failed"
        )
        rec = {
            "job_id": job_id,
            "state": state,
            "reason": reason,
            "exit_code": 137 if reason == "oom_killed" else 1,
            "error_message": f"simulated {reason}",
        }
        return rec, None

    harness = _FakePropagatorHarness(failing_handler)
    client = PropagatorClient(
        "https://prop.example.test", api_key="nlprop_rew_12345", transport=harness.transport
    )
    backend = PropagatorRewardBackend(client, _make_config())

    with pytest.raises(RewardMeasurementFault) as exc_info:
        backend.score_batch([{"candidate_id": "c1", "completion": "42"}])
    assert exc_info.value.kind == reason
    assert exc_info.value.http_status == 503


def test_control_probe_failure_corrupt_json_missing_id_and_non_model_attribution():
    # 1. Control probe failure -> RewardMeasurementFault("control", http_status=503).
    def bad_ctrl_handler(job_id: str, spec: dict[str, Any], req_doc: dict[str, Any]):
        results = [
            {"candidate_id": "c1", "reward": 1.0, "passed": True, "attribution": "model"},
            # Positive control wrongly returns 0.0 -> verifier is broken!
            {"candidate_id": "__control__:pos_ctrl", "reward": 0.0, "passed": False, "attribution": "model"},
            {"candidate_id": "__control__:neg_ctrl", "reward": 0.0, "passed": False, "attribution": "model"},
        ]
        out = {
            "request_id": req_doc["request_id"],
            "request_sha256": req_doc["request_sha256"],
            "results": results,
        }
        return {"job_id": job_id, "state": "succeeded", "reason": "ok", "exit_code": 0}, {
            "reward_result.json": json.dumps(out).encode("utf-8")
        }

    harness = _FakePropagatorHarness(bad_ctrl_handler)
    client = PropagatorClient(
        "https://prop.example.test", api_key="nlprop_rew_12345", transport=harness.transport
    )
    backend = PropagatorRewardBackend(client, _make_config())
    with pytest.raises(RewardMeasurementFault) as exc_info:
        backend.score_batch([{"candidate_id": "c1", "completion": "42"}])
    assert exc_info.value.kind == "control"
    assert exc_info.value.http_status == 503

    # 2. NaN / non-finite JSON rejected strictly.
    with pytest.raises(RewardMeasurementFault, match="strict JSON"):
        parse_verifier_output(
            b'{"results": [{"candidate_id": "c1", "reward": NaN, "passed": false}]}',
            expected_candidate_ids=["c1"],
        )

    # 3. Missing candidate ID rejected.
    with pytest.raises(RewardMeasurementFault, match="missing candidate_id"):
        parse_verifier_output(
            b'{"results": [{"candidate_id": "c1", "reward": 1.0, "passed": true}]}',
            expected_candidate_ids=["c1", "c2"],
        )

    # 4. Non-model attribution rejected.
    with pytest.raises(RewardMeasurementFault) as attr_exc:
        parse_verifier_output(
            json.dumps(
                {
                    "results": [
                        {
                            "candidate_id": "c1",
                            "reward": 0.0,
                            "passed": False,
                            "attribution": "sandbox_timeout",
                        }
                    ]
                }
            ).encode("utf-8"),
            expected_candidate_ids=["c1"],
        )
    assert attr_exc.value.kind == "sandbox_timeout"

    # 5. Missing output file inside output tar.gz -> RewardMeasurementFault.
    def missing_file_handler(job_id: str, spec: dict[str, Any], req_doc: dict[str, Any]):
        return {"job_id": job_id, "state": "succeeded", "reason": "ok", "exit_code": 0}, {
            "other.txt": b"no json here"
        }

    harness2 = _FakePropagatorHarness(missing_file_handler)
    client2 = PropagatorClient(
        "https://prop.example.test", api_key="nlprop_rew_12345", transport=harness2.transport
    )
    backend2 = PropagatorRewardBackend(client2, _make_config())
    with pytest.raises(RewardMeasurementFault, match="missing 'reward_result.json'"):
        backend2.score_batch([{"candidate_id": "c1", "completion": "42"}])

    # 6. Network access on sandboxed reward backend refused at config time.
    with pytest.raises(RewardConfigError, match="network_mode='none'"):
        _make_config(network_mode="bridge")

    # 7. timeout_s < walltime_s rejected at config time.
    with pytest.raises(RewardConfigError, match="timeout_s"):
        _make_config(walltime_s=300, timeout_s=100.0)


def test_identity_drift_raises_reward_source_error():
    call_num = 0

    def drifting_handler(job_id: str, spec: dict[str, Any], req_doc: dict[str, Any]):
        nonlocal call_num
        call_num += 1
        results = [
            {
                "candidate_id": item["candidate_id"],
                "reward": 1.0 if item["completion"] == "42" else 0.0,
                "passed": item["completion"] == "42",
                "attribution": "model",
            }
            for item in req_doc["candidates"] + req_doc["control_candidates"]
        ]
        # Second call drifts resolved_image_digest!
        digest_hex = ("1" * 64) if call_num == 1 else ("2" * 64)
        out = {
            "request_id": req_doc["request_id"],
            "request_sha256": req_doc["request_sha256"],
            "results": results,
        }
        rec = {
            "job_id": job_id,
            "state": "succeeded",
            "reason": "ok",
            "exit_code": 0,
            "resolved_image_digest": f"ghcr.io/nonlocally/python-sci-cpu@sha256:{digest_hex}",
        }
        return rec, {"reward_result.json": json.dumps(out).encode("utf-8")}

    harness = _FakePropagatorHarness(drifting_handler)
    client = PropagatorClient(
        "https://prop.example.test", api_key="nlprop_rew_12345", transport=harness.transport
    )
    backend = PropagatorRewardBackend(client, _make_config())

    first = backend.score_batch([{"candidate_id": "c1", "completion": "42"}])
    assert first.rewards == [1.0]

    with pytest.raises(RewardSourceError, match="drifted"):
        backend.score_batch([{"candidate_id": "c2", "completion": "42"}])

    # Mismatched expected_evaluator_identity fails at init.
    with pytest.raises(RewardSourceError, match="expected_evaluator_identity"):
        PropagatorRewardBackend(client, _make_config(expected_evaluator_identity="0" * 64))


def test_concurrent_multi_batch_fanout_preserves_deterministic_order():
    submitted_chunks: list[list[str]] = []
    lock = threading.Lock()

    def out_of_order_handler(job_id: str, spec: dict[str, Any], req_doc: dict[str, Any]):
        cids = [c["candidate_id"] for c in req_doc["candidates"]]
        # Verify every chunk includes all registered ControlProbes!
        ctrl_ids = [c["candidate_id"] for c in req_doc["control_candidates"]]
        assert ctrl_ids == ["__control__:pos_ctrl", "__control__:neg_ctrl"]
        with lock:
            submitted_chunks.append(cids)
        # Deliberately finish earlier chunks slower so ThreadPoolExecutor completes out-of-order.
        if cids[0] == "c0":
            time.sleep(0.05)
        elif cids[0] == "c2":
            time.sleep(0.02)

        results = []
        for item in req_doc["candidates"]:
            idx = int(item["candidate_id"][1:])
            results.append(
                {
                    "candidate_id": item["candidate_id"],
                    "reward": float(idx) / 10.0,
                    "passed": idx % 2 == 0,
                    "attribution": "model",
                }
            )
        results.extend(
            [
                {"candidate_id": "__control__:pos_ctrl", "reward": 1.0, "passed": True, "attribution": "model"},
                {"candidate_id": "__control__:neg_ctrl", "reward": 0.0, "passed": False, "attribution": "model"},
            ]
        )
        out = {
            "request_id": req_doc["request_id"],
            "request_sha256": req_doc["request_sha256"],
            "results": results,
        }
        rec = {
            "job_id": job_id,
            "state": "succeeded",
            "reason": "ok",
            "exit_code": 0,
            "resolved_image_digest": "ghcr.io/nonlocally/python-sci-cpu@sha256:" + "3" * 64,
        }
        return rec, {"reward_result.json": json.dumps(out).encode("utf-8")}

    harness = _FakePropagatorHarness(out_of_order_handler)
    client = PropagatorClient(
        "https://prop.example.test", api_key="nlprop_rew_12345", transport=harness.transport
    )
    backend = PropagatorRewardBackend(
        client, _make_config(batch_chunk_size=2, max_concurrency=3)
    )

    items = [{"candidate_id": f"c{i}", "completion": f"ans-{i}"} for i in range(5)]
    batch = backend.score_batch(items)

    assert len(submitted_chunks) == 3
    assert [r.candidate_id for r in batch.results] == ["c0", "c1", "c2", "c3", "c4"]
    assert batch.rewards == [0.0, 0.1, 0.2, 0.3, 0.4]
    assert len(batch.provenance["job_ids"]) == 3

    # If ANY chunk fails with OOM in a multi-chunk fan-out, entire batch fails closed (never 0.0).
    def partial_oom_handler(job_id: str, spec: dict[str, Any], req_doc: dict[str, Any]):
        if req_doc["candidates"][0]["candidate_id"] == "c2":
            return {"job_id": job_id, "state": "failed", "reason": "oom_killed", "exit_code": 137}, None
        return out_of_order_handler(job_id, spec, req_doc)

    oom_harness = _FakePropagatorHarness(partial_oom_handler)
    oom_client = PropagatorClient(
        "https://prop.example.test", api_key="nlprop_rew_12345", transport=oom_harness.transport
    )
    oom_backend = PropagatorRewardBackend(
        oom_client, _make_config(batch_chunk_size=2, max_concurrency=3)
    )
    with pytest.raises(RewardMeasurementFault) as oom_exc:
        oom_backend.score_batch(items)
    assert oom_exc.value.kind == "oom_killed"


def test_build_verifier_entrypoint_script_runs_cleanly_in_subprocess(tmp_path: Path):
    scorer_mod = tmp_path / "demo_scorer.py"
    scorer_mod.write_text(
        "def score_item(item):\n"
        "    ok = item['completion'].strip() == 'yes'\n"
        "    return {'reward': 1.0 if ok else 0.0, 'passed': ok, 'attribution': 'model'}\n",
        encoding="utf-8",
    )
    script_path = tmp_path / "run_verifier.py"
    script_path.write_text(
        build_verifier_entrypoint_script("demo_scorer:score_item"),
        encoding="utf-8",
    )
    req_path = tmp_path / "req.json"
    out_path = tmp_path / "out.json"
    req_obj = {
        "schema_version": "nlop-reward-v1",
        "request_id": "req-1",
        "request_sha256": hashlib.sha256(b"demo").hexdigest(),
        "candidates": [
            {"candidate_id": "a", "completion": "yes"},
            {"candidate_id": "b", "completion": "no"},
        ],
        "control_candidates": [{"candidate_id": "__control__:pos", "completion": "yes"}],
    }
    req_path.write_text(json.dumps(req_obj), encoding="utf-8")

    env = {"PYTHONPATH": str(tmp_path)}
    subprocess.run(
        [sys.executable, str(script_path), str(req_path), str(out_path)],
        env=env,
        check=True,
    )
    parsed_cands, parsed_ctrls, _ = parse_verifier_output(
        out_path.read_bytes(),
        expected_candidate_ids=["a", "b"],
        controls=[ControlProbe(name="pos", completion="yes", expect_passed=True, exact_reward=1.0)],
        request_id="req-1",
        request_sha256=req_obj["request_sha256"],
    )
    assert [c.reward for c in parsed_cands] == [1.0, 0.0]
    assert "pos" in parsed_ctrls


def test_reward_backend_cancels_orphaned_job_on_timeout():
    cancelled_jobs: list[str] = []

    def hanging_transport(
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
        stream: bool,
    ) -> HttpResponse:
        if method == "POST" and url.endswith("/v1/blobs/upload-urls"):
            dig = json.loads((body or b"{}").decode("utf-8"))["digest"]
            return _json_resp(
                200,
                {
                    "digest": dig,
                    "url": "/v1/blobs/put",
                    "method": "PUT",
                    "mode": "local-http",
                    "requires_api_auth": True,
                    "headers": {},
                    "expires_at": "2030-01-01T00:00:00Z",
                },
            )
        if method == "PUT" and url.endswith("/v1/blobs/put"):
            return HttpResponse(status=200, headers={}, body=b"")
        if method == "POST" and url.endswith("/v1/jobs"):
            return _json_resp(201, {"job_id": "job-orphan-1", "state": "queued"})
        if method == "GET" and url.endswith("/v1/jobs/job-orphan-1"):
            return _json_resp(200, {"job_id": "job-orphan-1", "state": "running"})
        if method == "POST" and url.endswith("/v1/jobs/job-orphan-1/cancel"):
            cancelled_jobs.append("job-orphan-1")
            return _json_resp(200, {"job_id": "job-orphan-1", "state": "cancelled"})
        return _json_resp(404, {})

    client = PropagatorClient(
        "https://prop.example.test", api_key="nlprop_rew_12345", transport=hanging_transport
    )
    cfg = _make_config(walltime_s=10, timeout_s=10.0, poll_interval_s=0.001)
    # Override wait_for_job to simulate immediate timeout so test finishes in milliseconds.
    orig_wait = client.wait_for_job

    def _instant_timeout(job_id: str, **_kw: Any) -> dict[str, Any]:
        return orig_wait(job_id, poll_interval_s=0.001, timeout_s=0.001)

    client.wait_for_job = _instant_timeout  # type: ignore[method-assign]
    backend = PropagatorRewardBackend(client, cfg)
    with pytest.raises(RewardMeasurementFault) as exc_info:
        backend.score_batch([{"candidate_id": "c1", "completion": "42"}])
    assert exc_info.value.kind == "timeout"
    assert cancelled_jobs == ["job-orphan-1"]


def test_reward_backend_cancels_running_siblings_and_skips_queued_chunks():
    """N8: When one chunk fails, active siblings are cancelled with bounded timeout and queued skipped."""
    lock = threading.Lock()
    blobs: dict[str, bytes] = {}
    submitted_cids: list[str] = []
    job_states: dict[str, str] = {}
    cancel_calls: list[tuple[str, float]] = []
    c1_running = threading.Event()
    c1_cancelled = threading.Event()
    counter = 0

    def sibling_transport(
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
        stream: bool,
    ) -> HttpResponse:
        nonlocal counter
        if method == "POST" and url.endswith("/v1/blobs/upload-urls"):
            dig = json.loads((body or b"{}").decode("utf-8"))["digest"]
            return _json_resp(
                200,
                {
                    "digest": dig,
                    "url": f"/v1/blobs/put/{dig}",
                    "method": "PUT",
                    "mode": "local-http",
                    "requires_api_auth": True,
                    "headers": {},
                    "expires_at": "2030-01-01T00:00:00Z",
                },
            )
        if method == "PUT" and "/v1/blobs/put/" in url:
            dig = url.split("/v1/blobs/put/", 1)[1]
            with lock:
                blobs[dig] = body or b""
            return HttpResponse(status=200, headers={}, body=b"")
        if method == "POST" and url.endswith("/v1/jobs"):
            spec = json.loads((body or b"{}").decode("utf-8"))
            in_dig = spec["input_blob"]["digest"]
            with lock:
                counter += 1
                jid = f"job-sib-{counter}"
                raw = blobs[in_dig]
            in_files = extract_tar_gz_to_dict(raw, expected_digest=in_dig)
            req_doc = json.loads(in_files["reward_request.json"].decode("utf-8"))
            cid = req_doc["candidates"][0]["candidate_id"]
            with lock:
                submitted_cids.append(cid)
                if cid == "c0":
                    job_states[jid] = "oom"
                else:
                    job_states[jid] = "running"
            if cid == "c1":
                c1_running.set()
            return _json_resp(201, {"job_id": jid, "state": "queued"})
        if method == "POST" and url.endswith("/cancel"):
            jid = url.rsplit("/", 2)[1]
            with lock:
                cancel_calls.append((jid, timeout))
                job_states[jid] = "cancelled"
            c1_cancelled.set()
            return _json_resp(200, {"job_id": jid, "state": "cancelled"})
        if method == "GET" and "/v1/jobs/" in url:
            jid = url.rsplit("/", 1)[1]
            with lock:
                st = job_states[jid]
            if st == "oom":
                # Wait briefly so sibling c1 is already registered in active_job_ids before failing!
                c1_running.wait(timeout=2.0)
                return _json_resp(
                    200,
                    {"job_id": jid, "state": "failed", "reason": "oom_killed", "exit_code": 137},
                )
            if st == "cancelled":
                return _json_resp(
                    200,
                    {"job_id": jid, "state": "cancelled", "reason": "cancelled_by_user", "exit_code": 143},
                )
            # Still running: wait briefly for cancel signal so polling stays fast.
            c1_cancelled.wait(timeout=0.05)
            return _json_resp(200, {"job_id": jid, "state": "running"})
        return _json_resp(404, {})

    client = PropagatorClient(
        "https://prop.example.test",
        api_key="nlprop_rew_12345",
        timeout_s=60.0,
        transport=sibling_transport,
    )
    backend = PropagatorRewardBackend(
        client,
        _make_config(batch_chunk_size=1, max_concurrency=2, poll_interval_s=0.005),
    )
    items = [
        {"candidate_id": "c0", "completion": "42"},
        {"candidate_id": "c1", "completion": "42"},
        {"candidate_id": "c2", "completion": "42"},
    ]
    with pytest.raises(RewardMeasurementFault) as exc_info:
        backend.score_batch(items)
    assert exc_info.value.kind == "oom_killed"
    # Running sibling c1 MUST have been cancelled with bounded short timeout (5.0s, not 60.0s)!
    assert len(cancel_calls) >= 1
    assert all(t <= 5.0 for _, t in cancel_calls)
    # Queued chunk c2 MUST have been skipped once abort_event was set!
    assert "c2" not in submitted_cids
