"""Unit and spool round-trip tests for ``nlop.rl_lora.transport``."""

import hashlib
import json
import threading
import time

import pytest

from nlop.rewards import ControlProbe, RewardServer
from nlop.rewards.protocol import PROTOCOL_SCHEMA_VERSION
from nlop.rewards.server import serve_spool_directory
from nlop.rl_lora.transport import (
    IDENTITY_FIELDS,
    SpoolRewardBackend,
    request_digest,
    request_rewards,
    validate_request,
    validate_response,
)
from nlop.telemetry import atomic_write_json


def request(*, schema_version: int | str = 1):
    body = {
        "schema_version": schema_version,
        "request_id": "a" * 32,
        "step": 0,
        "policy_version": 0,
        "task_id": "task",
        "candidates": [
            {"candidate_id": "a", "completion": "μ"},
            {"candidate_id": "b", "completion": "other"},
        ],
    }
    body["request_sha256"] = request_digest(body)
    return body


def response(body):
    return {
        **{key: body[key] for key in IDENTITY_FIELDS},
        "candidates": [
            {
                "candidate_id": item["candidate_id"],
                "reward": 0.5,
                "status": "ok",
                "attribution": "model",
                "metrics": {},
            }
            for item in body["candidates"]
        ],
        "provenance": {"evaluator_identity": {"hash": "stable"}},
    }


def v1_response(body):
    return {
        "schema_version": PROTOCOL_SCHEMA_VERSION,
        **{key: body[key] for key in IDENTITY_FIELDS},
        "controls_passed": True,
        "controls": {"passed": True, "count": 1},
        "results": [
            {
                "candidate_id": item["candidate_id"],
                "reward": 1.0 if idx == 0 else 0.0,
                "passed": idx == 0,
                "status": "ok",
                "attribution": "model",
                "metrics": {},
            }
            for idx, item in enumerate(body["candidates"])
        ],
        "provenance": {"evaluator_identity": "f" * 64},
    }


def test_unicode_digest_matches_canonical_scorer():
    body = request()
    content = {key: value for key, value in body.items() if key != "request_sha256"}
    assert (
        request_digest(body)
        == hashlib.sha256(
            json.dumps(
                content, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
            ).encode()
        ).hexdigest()
    )
    validate_request(body)
    body["candidates"][0]["completion"] += "tampered"
    with pytest.raises(ValueError, match="digest"):
        validate_request(body)


@pytest.mark.parametrize("field", IDENTITY_FIELDS)
def test_reject_stale_response(field):
    body = request()
    reply = response(body)
    reply[field] = "stale"
    with pytest.raises(ValueError, match="mismatched"):
        validate_response(body, reply)


@pytest.mark.parametrize("attribution", ["evaluator", "reference", "infrastructure"])
def test_infrastructure_fault_is_never_zero_reward(attribution):
    body = request()
    reply = response(body)
    reply["candidates"][0].update(attribution=attribution, reward=0)
    with pytest.raises(ValueError, match="failure"):
        validate_response(body, reply)


def test_finite_rewards_and_order_required():
    body = request()
    reply = response(body)
    reply["candidates"].reverse()
    with pytest.raises(ValueError, match="reordered"):
        validate_response(body, reply)
    reply = response(body)
    reply["candidates"][0]["reward"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        validate_response(body, reply)


def test_spool_roundtrip_waits_for_atomic_response(tmp_path):
    errors = []

    def scorer():
        try:
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                requests = list((tmp_path / "reward_requests").glob("*.json"))
                if requests:
                    body = json.loads(requests[0].read_text())
                    validate_request(body)
                    atomic_write_json(
                        tmp_path / "reward_responses" / requests[0].name, response(body)
                    )
                    return
                time.sleep(0.01)
            errors.append("no request arrived")
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=scorer)
    thread.start()
    reply = request_rewards(tmp_path, request(), timeout=5)
    thread.join(timeout=5)
    assert not errors and len(reply["candidates"]) == 2


def test_timeout_fails_instead_of_returning_reward(tmp_path):
    with pytest.raises(TimeoutError):
        request_rewards(tmp_path, request(), timeout=0.01)


def test_conductor_error_is_terminal():
    body = request()
    reply = {**{key: body[key] for key in IDENTITY_FIELDS}, "error": "control failed"}
    with pytest.raises(RuntimeError, match="control failed"):
        validate_response(body, reply)


def test_v1_response_results_and_hex_identity_accepted_and_faults_rejected():
    body = request(schema_version=PROTOCOL_SCHEMA_VERSION)
    validate_request(body)
    reply = v1_response(body)
    validate_response(body, reply)

    # Reject explicit fault payload
    fault_reply = {**reply, "fault": {"kind": "control", "message": "probe failed"}}
    with pytest.raises(RuntimeError, match="fault"):
        validate_response(body, fault_reply)

    # Reject controls_passed=False and controls.passed=False
    bad_ctrl = {**reply, "controls_passed": False}
    with pytest.raises(RuntimeError, match="control probes failed"):
        validate_response(body, bad_ctrl)

    bad_ctrl_nested = {**reply, "controls": {"passed": False}}
    with pytest.raises(RuntimeError, match="control probes failed"):
        validate_response(body, bad_ctrl_nested)

    # Reject non-64-hex non-dict evaluator_identity
    bad_ident = {**reply, "provenance": {"evaluator_identity": "not-a-sha256"}}
    with pytest.raises(ValueError, match="evaluator identity"):
        validate_response(body, bad_ident)


def test_strict_json_rejects_nan_and_symlink_guards_in_spool(tmp_path):
    # Strict JSON parser rejects NaN token inside response file on disk
    nan_dir = tmp_path / "nan_spool"
    errors: list[Exception] = []

    def bad_nan_scorer():
        try:
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                reqs = list((nan_dir / "reward_requests").glob("*.json"))
                if reqs:
                    body = json.loads(reqs[0].read_text())
                    payload = v1_response(body)
                    payload["results"][0]["reward"] = float("nan")
                    # Write raw JSON with NaN literal bypassing strict serializer
                    (nan_dir / "reward_responses" / reqs[0].name).write_text(json.dumps(payload))
                    return
                time.sleep(0.01)
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=bad_nan_scorer)
    thread.start()
    with pytest.raises(ValueError, match="strict JSON|Non-finite"):
        request_rewards(nan_dir, request(), timeout=5)
    thread.join(timeout=5)
    assert not errors

    # Symlinked output_dir rejected
    real_dir = tmp_path / "real_spool"
    real_dir.mkdir()
    link_dir = tmp_path / "link_spool"
    link_dir.symlink_to(real_dir, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        request_rewards(link_dir, request(), timeout=1)

    # Symlinked response file rejected
    sym_dir = tmp_path / "sym_resp_spool"
    outside = tmp_path / "outside.json"
    outside.write_text("{}")

    def symlink_scorer():
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            reqs = list((sym_dir / "reward_requests").glob("*.json"))
            if reqs:
                (sym_dir / "reward_responses" / reqs[0].name).symlink_to(outside)
                return
            time.sleep(0.01)

    t2 = threading.Thread(target=symlink_scorer)
    t2.start()
    with pytest.raises(ValueError, match="Invalid reward response file"):
        request_rewards(sym_dir, request(), timeout=5)
    t2.join(timeout=5)


def test_spool_reward_backend_roundtrip_with_reward_server(tmp_path):
    def scorer(item):
        ok = item.completion == "correct"
        return {
            "reward": 1.0 if ok else 0.0,
            "passed": ok,
            "metrics": {"exact": 1.0 if ok else 0.0},
        }

    controls = [
        ControlProbe(name="pos", completion="correct", expect_passed=True, exact_reward=1.0),
        ControlProbe(name="neg", completion="wrong", expect_passed=False, exact_reward=0.0),
    ]
    server = RewardServer(scorer, controls=controls, evaluator_name="transport-test")
    server_errors: list[Exception] = []

    def run_server():
        try:
            serve_spool_directory(
                server,
                tmp_path,
                poll_interval=0.01,
                timeout=5.0,
                strict_hex_ids=True,
            )
        except Exception as exc:
            server_errors.append(exc)

    thread = threading.Thread(target=run_server)
    thread.start()

    try:
        backend = SpoolRewardBackend(tmp_path, poll_interval=0.01, timeout_seconds=5.0)
        batch = backend.score_batch(
            [
                {"candidate_id": "c0", "completion": "correct"},
                {"candidate_id": "c1", "completion": "wrong"},
            ],
            task_id="t1",
            step=1,
            policy_version=0,
        )
        assert batch.rewards == [1.0, 0.0]
        assert batch.controls_passed is True
        assert backend.pinned_evaluator_identity == server.evaluator_identity

        # Also verify transport.request_rewards accepts the nlop-reward-v1 server response
        v1_reply = request_rewards(
            tmp_path,
            {
                "schema_version": PROTOCOL_SCHEMA_VERSION,
                "step": 2,
                "policy_version": 1,
                "task_id": "t2",
                "candidates": [
                    {"candidate_id": "c0", "completion": "correct"},
                    {"candidate_id": "c1", "completion": "wrong"},
                ],
            },
            timeout=5.0,
        )
        assert [row["reward"] for row in v1_reply["results"]] == [1.0, 0.0]
        assert v1_reply["provenance"]["evaluator_identity"] == server.evaluator_identity
        backend.signal_exit()
    finally:
        thread.join(timeout=5)
        server.close()

    assert not server_errors
