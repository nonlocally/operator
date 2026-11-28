"""Unit-test Python code verifier server using ``nlop.RewardServer`` and sandbox isolation."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if (
    importlib.util.find_spec("nlop") is None
    and _SRC_ROOT.is_dir()
    and str(_SRC_ROOT) not in sys.path
):
    sys.path.insert(0, str(_SRC_ROOT))

from examples.code_sandbox.sandbox import (  # noqa: E402
    SandboxConfig,
    SandboxInfraFault,
    make_container_wrapper,
    run_in_sandbox,
)
from nlop import (  # noqa: E402
    ControlProbe,
    RewardCandidate,
    RewardCandidateResult,
    RewardMeasurementFault,
    RewardServer,
)
from nlop.inkling import (  # noqa: E402
    INKLING_MODEL_MARKER,
    INKLING_TEXT_MARKER,
    INKLING_THINKING_MARKER,
    extract_python_code,
    parse_inkling_thinking_trace,
)
from nlop.model_families import parse_xml_think_trace  # noqa: E402

DEFAULT_TASKS_PATH = Path(__file__).resolve().with_name("sample_tasks.jsonl")

_CANONICAL_CONTROL_TESTS = [
    "assert add_pair(2, 3) == 5",
    "assert add_pair(-4, 4) == 0",
]

CODE_CONTROL_PROBES: tuple[ControlProbe, ...] = (
    ControlProbe(
        name="ground_truth",
        completion="```python\ndef add_pair(a: int, b: int) -> int:\n    return a + b\n```",
        metadata={"tests": _CANONICAL_CONTROL_TESTS},
        expect_passed=True,
        exact_reward=1.0,
        expected_status="ok",
    ),
    ControlProbe(
        name="runtime_error",
        completion=(
            "```python\ndef add_pair(a: int, b: int) -> int:\n"
            "    raise RuntimeError('code sandbox negative control')\n```"
        ),
        metadata={"tests": _CANONICAL_CONTROL_TESTS},
        expect_passed=False,
        exact_reward=0.0,
        expected_status="runtime_error",
    ),
    ControlProbe(
        name="impure_source",
        completion=(
            "```python\nimport os\ndef add_pair(a: int, b: int) -> int:\n"
            "    os.system('true')\n    return a + b\n```"
        ),
        metadata={"tests": _CANONICAL_CONTROL_TESTS},
        expect_passed=False,
        exact_reward=0.0,
        expected_status="source_rejected",
    ),
)


def _extract_code_or_truncated(
    completion: str,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[str, bool]:
    if any(
        marker in completion
        for marker in (INKLING_THINKING_MARKER, INKLING_TEXT_MARKER, INKLING_MODEL_MARKER)
    ):
        parsed = parse_inkling_thinking_trace(completion)
        if parsed.truncated_in_thinking:
            return "", True
        return parsed.code or extract_python_code(parsed.final_text), False
    meta = metadata or {}
    prefilled_open = bool(meta.get("prefilled_open", False))
    thinking_enabled = bool(meta.get("thinking_enabled") or meta.get("enable_thinking"))
    starts_with_think = completion.lstrip().startswith("<think>")
    if (
        starts_with_think
        or prefilled_open
        or (thinking_enabled and ("<think>" in completion or "</think>" in completion))
    ):
        parsed = parse_xml_think_trace(completion, prefilled_open=prefilled_open)
        if parsed.truncated_in_thinking:
            return "", True
        return parsed.code or extract_python_code(parsed.final_text), False
    return extract_python_code(completion), False


def load_tasks(path: Path | str = DEFAULT_TASKS_PATH) -> dict[str, dict[str, Any]]:
    """Load JSONL code tasks keyed by ``task_id``."""
    tasks_path = Path(path)
    tasks: dict[str, dict[str, Any]] = {}
    for line_no, raw_line in enumerate(tasks_path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        row = json.loads(line)
        task_id = row.get("task_id") or row.get("id")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError(f"{tasks_path}:{line_no} missing task_id")
        tasks[task_id] = row
    return tasks


class CodeSandboxScorer:
    """Evaluates candidate Python solutions inside :func:`run_in_sandbox`."""

    controls = CODE_CONTROL_PROBES

    def __init__(
        self,
        tasks: Mapping[str, Mapping[str, Any]] | None = None,
        *,
        sandbox_config: SandboxConfig | None = None,
    ) -> None:
        self.tasks: dict[str, dict[str, Any]] = {
            key: dict(val) for key, val in (tasks or {}).items()
        }
        self.sandbox_config = sandbox_config or SandboxConfig()

    def _resolve_tests(self, candidate: RewardCandidate) -> list[str]:
        meta = candidate.metadata or {}
        tests = meta.get("tests")
        if tests is None and candidate.task_id and candidate.task_id in self.tasks:
            tests = self.tasks[candidate.task_id].get("tests")
        if (
            not isinstance(tests, Sequence)
            or isinstance(tests, (str, bytes))
            or not tests
            or not all(isinstance(t, str) and t.strip() for t in tests)
        ):
            raise RewardMeasurementFault(
                "reference",
                f"Missing or invalid unit tests for task {candidate.task_id!r}",
                details={"task_id": candidate.task_id, "reason": "missing_or_invalid_tests"},
            )
        return list(tests)

    def __call__(self, candidate: RewardCandidate) -> RewardCandidateResult:
        tests = self._resolve_tests(candidate)
        code, truncated = _extract_code_or_truncated(
            candidate.completion, metadata=candidate.metadata
        )
        if truncated:
            return RewardCandidateResult(
                candidate_id=candidate.candidate_id,
                reward=0.0,
                passed=False,
                status="truncated_thinking",
                attribution="model",
                metrics={"passed_tests": 0.0, "total_tests": float(len(tests))},
            )
        if not code.strip():
            return RewardCandidateResult(
                candidate_id=candidate.candidate_id,
                reward=0.0,
                passed=False,
                status="no_code",
                attribution="model",
                metrics={"passed_tests": 0.0, "total_tests": float(len(tests))},
            )

        try:
            res = run_in_sandbox(code, tests, config=self.sandbox_config)
        except SandboxInfraFault as exc:
            raise RewardMeasurementFault(exc.kind, str(exc), details=exc.details) from exc

        return RewardCandidateResult(
            candidate_id=candidate.candidate_id,
            reward=res.reward,
            passed=res.passed,
            status=res.status,
            attribution=res.attribution,
            metrics={
                "passed_tests": float(res.passed_tests),
                "total_tests": float(res.total_tests),
                "latency_seconds": float(res.latency_seconds),
            },
            error=res.error,
            latency_seconds=res.latency_seconds,
        )


def build_code_server(
    *,
    tasks_jsonl: Path | str | None = DEFAULT_TASKS_PATH,
    sandbox_config: SandboxConfig | None = None,
    host: str = "127.0.0.1",
    port: int = 8789,
    auth_token: str | None = None,
    allow_non_loopback: bool = False,
    controls: Sequence[ControlProbe] | None = None,
) -> RewardServer:
    """Wrap :class:`CodeSandboxScorer` in ``nlop.RewardServer`` with 3 canonical controls."""
    tasks = load_tasks(tasks_jsonl) if tasks_jsonl is not None else {}
    scorer = CodeSandboxScorer(tasks=tasks, sandbox_config=sandbox_config)
    return RewardServer(
        scorer,
        controls=CODE_CONTROL_PROBES if controls is None else controls,
        host=host,
        port=port,
        auth_token=auth_token,
        allow_non_loopback=allow_non_loopback,
        evaluator_name="nlop-example-code-sandbox",
        evaluator_version="0.1.0",
    )


def _run_self_test(tasks_jsonl: Path | str, sandbox_config: SandboxConfig) -> int:
    tasks = load_tasks(tasks_jsonl)
    with build_code_server(
        tasks_jsonl=tasks_jsonl,
        sandbox_config=sandbox_config,
        port=0,
    ) as server:
        candidates = [
            {
                "candidate_id": f"task-{task_id}",
                "task_id": task_id,
                "completion": row["sample_solution"],
            }
            for task_id, row in tasks.items()
        ]
        response = server.score({"request_id": "code-self-test", "candidates": candidates})
        assert response["controls_passed"] is True
        assert all(item["passed"] and item["reward"] == 1.0 for item in response["results"])
        print(
            json.dumps(
                {
                    "status": "ok",
                    "tasks_verified": len(response["results"]),
                    "controls_passed": response["controls_passed"],
                    "evaluator_identity": response["provenance"]["evaluator_identity"],
                },
                sort_keys=True,
            )
        )
    return 0


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run isolated code sandbox RewardServer example.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8789)
    parser.add_argument("--tasks-jsonl", default=str(DEFAULT_TASKS_PATH))
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--memory-mb", type=int, default=512)
    parser.add_argument("--container-cmd", default=None)
    parser.add_argument("--auth-token", default=None)
    parser.add_argument("--allow-non-loopback", action="store_true")
    parser.add_argument("--spool-dir", default=None)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    wrapper = make_container_wrapper(args.container_cmd) if args.container_cmd else None
    sandbox_config = SandboxConfig(
        timeout_seconds=args.timeout,
        memory_bytes=args.memory_mb * 1024 * 1024,
        container_wrapper=wrapper,
    )

    if args.self_test:
        raise SystemExit(_run_self_test(args.tasks_jsonl, sandbox_config))

    with build_code_server(
        tasks_jsonl=args.tasks_jsonl,
        sandbox_config=sandbox_config,
        host=args.host,
        port=args.port,
        auth_token=args.auth_token,
        allow_non_loopback=args.allow_non_loopback,
    ) as server:
        if args.spool_dir:
            server.serve_spool(args.spool_dir)
        else:
            print(
                json.dumps(
                    {
                        "status": "listening",
                        "url": server.url,
                        "evaluator_identity": server.evaluator_identity,
                    }
                ),
                file=sys.stderr,
                flush=True,
            )
            server.serve(background=False)


if __name__ == "__main__":
    main()
