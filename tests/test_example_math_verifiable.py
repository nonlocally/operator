"""Offline CPU tests for ``examples/math_verifiable/``."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from examples.math_verifiable.reward_server import (
    DEFAULT_TASKS_PATH,
    MATH_CONTROL_PROBES,
    MathScorer,
    answers_equivalent,
    build_math_server,
    extract_math_answer,
    load_tasks,
)
from nlop import (
    ControlProbe,
    RewardHTTPClient,
    RewardMeasurementFault,
    RewardServer,
)
from nlop.inkling import INKLING_TEXT_MARKER, INKLING_THINKING_MARKER

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"


def test_math_answer_extraction_and_thinking_truncation():
    assert extract_math_answer(r"So the answer is \boxed{42}.") == "42"
    assert extract_math_answer(r"Nested $\boxed{\dfrac{\sqrt{2}}{2}}$") == r"\dfrac{\sqrt{2}}{2}"
    assert extract_math_answer(r"First \boxed{10}, corrected to \boxed{20}.") == "20"
    assert extract_math_answer(r"Boxed with \fbox{3/4}") == "3/4"
    assert extract_math_answer(r"Unclosed \boxed{99") is None
    assert extract_math_answer(r"The answer is \boxed{42") is None
    assert extract_math_answer(r"The answer is \fbox{42") is None
    assert extract_math_answer(r"Steps...\n#### \boxed{42") is None
    assert extract_math_answer("Steps...\n#### 1,234") == "1,234"
    assert extract_math_answer("Cost is\n#### $42.50") == "$42.50"

    assert extract_math_answer(r"<think>scratch 99</think>\boxed{42}") == "42"
    assert extract_math_answer("<think>never closed 42") is None

    inkling_ok = f"{INKLING_THINKING_MARKER}thought{INKLING_TEXT_MARKER}\\boxed{{7}}"
    assert extract_math_answer(inkling_ok) == "7"
    inkling_trunc = f"{INKLING_THINKING_MARKER}still thinking 7"
    assert extract_math_answer(inkling_trunc) is None


def test_math_equivalence_and_safety():
    assert answers_equivalent(r"\frac{1}{2}", "0.5")[0] is True
    assert answers_equivalent("50%", "0.5")[0] is True
    assert answers_equivalent("50%", "50")[0] is False
    assert answers_equivalent(r"\frac{1}{3}", "0.333")[0] is False
    assert answers_equivalent("$1,234.50", "1234.5")[0] is True
    assert answers_equivalent(r"\text{$1,234$}", "1234")[0] is True
    assert answers_equivalent(r"2\sqrt{3}", r"\sqrt{12}")[0] is True
    assert answers_equivalent(r"9\pi", "28.27433388")[0] is True
    assert answers_equivalent("x = 5", "5")[0] is True
    assert answers_equivalent("x = 2 + 3", "x = 5")[0] is True
    assert answers_equivalent("x = 5", "y = 5")[0] is False
    assert answers_equivalent(r"(1, \frac{1}{2})", "(1, 0.5)")[0] is True
    assert answers_equivalent(r"(\frac{1}{2}, \text{$1,234$})", "(0.5, 1234)") == (
        True,
        {"method": "tuple", "matched": True},
    )
    assert answers_equivalent(r"(\frac{1}{2}, $1,234$)", "(0.5, 1234)") == (
        True,
        {"method": "tuple", "matched": True},
    )
    assert answers_equivalent(r"($100, $200)", "(100, 200)") == (
        True,
        {"method": "tuple", "matched": True},
    )
    assert answers_equivalent(r"\$1,234", "1234") == (
        True,
        {"method": "exact_str", "matched": True},
    )
    assert answers_equivalent(r"-\$1,234.50", "-1234.5")[0] is True
    assert answers_equivalent(r"$\text{\$1,234}$", "1234")[0] is True
    assert answers_equivalent(r"(\frac{1}{2}, \$1,234)", "(0.5, 1234)") == (
        True,
        {"method": "tuple", "matched": True},
    )
    assert answers_equivalent("(x - 1)(x + 1)", "x^2 - 1")[0] is True

    # Deeply nested tuples on both sides must terminate cleanly without RecursionError
    deep_tuple = "(1, " * 1200 + "1" + ")" * 1200
    assert answers_equivalent(deep_tuple, deep_tuple) == (
        False,
        {"method": "tuple", "matched": False},
    )
    assert answers_equivalent("1", "1", _depth=33) == (
        False,
        {"method": "eval_error", "matched": False},
    )

    # Safety / DoS / large integer guards (no OverflowError / 503)
    big401 = "1" + "0" * 400
    assert answers_equivalent(big401, big401)[0] is True
    assert answers_equivalent(f"({big401}) + 1 - 1", big401) == (
        True,
        {"method": "exact_fraction", "matched": True},
    )
    assert answers_equivalent(big401, "42") == (
        False,
        {"method": "exact_fraction", "matched": False},
    )
    assert answers_equivalent(f"{big401} + pi", "42") == (
        False,
        {"method": "eval_error", "matched": False},
    )
    assert answers_equivalent("1" + "0" * 2500, "42") == (
        False,
        {"method": "unparsed", "matched": False},
    )
    assert answers_equivalent("1" + "0" * 5000, "42") == (
        False,
        {"method": "unparsed", "matched": False},
    )

    assert answers_equivalent("9**9**9", "1")[0] is False
    import time

    t0 = time.monotonic()
    matched, info = answers_equivalent("(((((10**100)**100)**100)**100)**100)", "1")
    elapsed = time.monotonic() - t0
    assert matched is False and info["method"] == "eval_error"
    assert elapsed < 0.05
    assert answers_equivalent("__import__('os').system('true')", "1")[0] is False


def test_math_sample_tasks_and_http_roundtrip():
    tasks = load_tasks(DEFAULT_TASKS_PATH)
    assert len(tasks) == 8
    assert all(row["split"] in {"train", "eval"} for row in tasks.values())

    with build_math_server(tasks_jsonl=DEFAULT_TASKS_PATH, port=0) as server:
        host, port = server.start()
        client = RewardHTTPClient(f"http://{host}:{port}")
        health = client.health()
        assert health["controls_count"] == len(MATH_CONTROL_PROBES)

        all_batch = client.score_batch(
            [
                {
                    "candidate_id": f"sol-{tid}",
                    "task_id": tid,
                    "completion": row["sample_solution"],
                }
                for tid, row in tasks.items()
            ]
        )
        assert all_batch.controls_passed is True
        assert all(r == 1.0 for r in all_batch.rewards)

        big401 = "1" + "0" * 400
        big5000 = "1" + "0" * 5000
        mixed = client.score_batch(
            [
                {"candidate_id": "ok", "task_id": "math_03", "completion": r"\boxed{0.75}"},
                {"candidate_id": "wrong", "task_id": "math_03", "completion": r"\boxed{0.5}"},
                {"candidate_id": "trunc", "task_id": "math_03", "completion": "<think>3/4"},
                {
                    "candidate_id": "big401_wrong",
                    "task_id": "math_01",
                    "completion": rf"\boxed{{{big401}}}",
                },
                {
                    "candidate_id": "big401_match",
                    "completion": rf"\boxed{{{big401}}}",
                    "metadata": {"ground_truth": big401},
                },
                {
                    "candidate_id": "big5000_wrong",
                    "task_id": "math_01",
                    "completion": rf"\boxed{{{big5000}}}",
                },
                {
                    "candidate_id": "tuple_currency",
                    "completion": r"\boxed{(\frac{1}{2}, \text{$1,234$})}",
                    "metadata": {"ground_truth": "(0.5, 1234)"},
                },
            ]
        )
        assert mixed.rewards == [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0]

        # Missing ground truth -> HTTP 503 abort_never_zero
        with pytest.raises(RewardMeasurementFault) as exc_info:
            client.score_batch(
                [{"candidate_id": "c1", "task_id": "missing_task", "completion": r"\boxed{1}"}]
            )
        assert exc_info.value.http_status == 503
        assert exc_info.value.kind == "reference"

    # Failing control probe -> HTTP 503
    bad_probe = ControlProbe(
        name="broken_math_probe",
        completion=r"\boxed{999}",
        metadata={"ground_truth": "1"},
        expect_passed=True,
    )
    with RewardServer(MathScorer(tasks), controls=(bad_probe,), port=0) as bad_srv:
        h, p = bad_srv.start()
        bad_client = RewardHTTPClient(f"http://{h}:{p}")
        with pytest.raises(RewardMeasurementFault) as exc_info:
            bad_client.score_batch(
                [{"candidate_id": "c1", "task_id": "math_01", "completion": "#### 42"}]
            )
        assert exc_info.value.http_status == 503
        assert exc_info.value.kind == "control"


def test_math_dual_cli_self_test():
    env = {**os.environ, "PYTHONPATH": f"{REPO_ROOT}{os.pathsep}{SRC_ROOT}"}
    r1 = subprocess.run(
        [sys.executable, "-m", "examples.math_verifiable.reward_server", "--self-test"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    r2 = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "examples" / "math_verifiable" / "reward_server.py"),
            "--self-test",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert '"status": "ok"' in r1.stdout
    assert '"status": "ok"' in r2.stdout
