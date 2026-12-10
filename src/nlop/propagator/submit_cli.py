"""Pure-stdlib ``nlop-submit`` CLI for Propagator fleet, workflows, rewards, and mux handoff."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from nlop.propagator.client import (
    DATA_CLASSIFICATIONS,
    PropagatorClient,
    PropagatorConfig,
    PropagatorError,
    scrub_secrets,
)
from nlop.propagator.mux_handoff import MuxAdapterPublisher, MuxAdminConfig
from nlop.propagator.reward_backend import PropagatorRewardBackend, PropagatorRewardConfig
from nlop.propagator.workflow_runner import PropagatorWorkflowRunner, WorkflowRunConfig
from nlop.rewards.protocol import RewardError
from nlop.workflows import list_workflows


def _add_propagator_conn_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--url",
        default=None,
        help="Propagator control-plane URL (defaults to $NLPROP_URL).",
    )
    parser.add_argument(
        "--api-key-file",
        type=Path,
        default=None,
        help=(
            "Path to 0600 Propagator API key file (defaults to $NLPROP_API_KEY env var "
            "or ~/.config/nonlocally/propagator-key; API keys are never accepted on CLI argv)."
        ),
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Control-plane HTTP request timeout in seconds.",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the pure-stdlib ``nlop-submit`` argument parser."""
    training_workflows = list_workflows(kind="sft") + list_workflows(kind="rl")

    parser = argparse.ArgumentParser(
        prog="nlop-submit",
        description="Submit and verify nonlocally/operator jobs via Propagator and gpu-mux.",
    )
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    # 1. fleet
    p_fleet = subparsers.add_parser(
        "fleet",
        help="Inspect Propagator fleet capacity, trust zones, RO caches, and supported images.",
    )
    _add_propagator_conn_args(p_fleet)
    p_fleet.add_argument("--json", action="store_true", help="Emit fleet capabilities as JSON.")

    # 2. workflow
    p_wf = subparsers.add_parser(
        "workflow",
        help="Submit an nlop training workflow onto Propagator.",
    )
    _add_propagator_conn_args(p_wf)
    p_wf.add_argument(
        "--workflow",
        required=True,
        choices=training_workflows,
        help="Registered nlop training workflow name.",
    )
    p_wf.add_argument(
        "--model",
        default="",
        help="Base model identifier or container path (optional if --model-ro-cache is set).",
    )
    p_wf.add_argument(
        "--model-ro-cache",
        default=None,
        help="Read-only model cache name mounted at backend-specific path (/models or /caches).",
    )
    p_wf.add_argument("--data-dir", type=Path, default=None, help="Local dataset directory to pack.")
    p_wf.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Local destination directory for pulled & verified outputs.",
    )
    p_wf.add_argument("--image", default="nlop-train", help="Propagator curated image alias or digest.")
    p_wf.add_argument("--backend-kind", default="podman-local", help="Explicit Propagator backend_kind.")
    p_wf.add_argument("--trust-zone", default="lab-vetted", help="Explicit Propagator trust_zone.")
    p_wf.add_argument(
        "--data-classification",
        default="mit_low_risk_research",
        choices=DATA_CLASSIFICATIONS,
        help="Propagator data classification level.",
    )
    p_wf.add_argument("--gpu-count", type=int, default=None, help="Override GPU count.")
    p_wf.add_argument("--gpu-model", default=None, help="Optional GPU model constraint.")
    p_wf.add_argument(
        "--ro-cache",
        action="append",
        default=[],
        help="Required read-only cache name (repeatable).",
    )
    p_wf.add_argument("--walltime", type=int, default=7200, help="Job walltime in seconds.")
    p_wf.add_argument("--reservation-id", default=None, help="Optional reservation hook ID.")
    p_wf.add_argument(
        "--max-attempts",
        type=int,
        default=1,
        help="Max Propagator attempts (default 1 to prevent blind restart from scratch).",
    )
    p_wf.add_argument("--model-family", default=None, help="Optional model family for adapter check.")
    p_wf.add_argument(
        "--follow",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Stream job logs via SSE until completion.",
    )
    p_wf.add_argument(
        "--verify-adapter",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Verify remap_manifest.json + SHA-256 after pulling outputs.",
    )
    p_wf.add_argument("--allow-overwrite", action="store_true", help="Overwrite non-empty output dir.")
    p_wf.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        help="Extra CLI argument forwarded to the training workflow (repeatable).",
    )
    p_wf.add_argument("--json", action="store_true", help="Emit workflow run result as JSON.")

    # 3. verify-reward
    p_rew = subparsers.add_parser(
        "verify-reward",
        help="Score candidate completions via isolated PropagatorRewardBackend.",
    )
    _add_propagator_conn_args(p_rew)
    p_rew.add_argument("--image", required=True, help="Curated verifier container image alias/digest.")
    p_rew.add_argument(
        "--verifier-cmd",
        required=True,
        help="Verifier command executed inside container (parsed with shlex.split).",
    )
    p_rew.add_argument(
        "--candidates-file",
        type=Path,
        required=True,
        help="Path to JSON (list or {candidates: [...]}) or JSONL file of candidates.",
    )
    p_rew.add_argument("--backend-kind", default="podman-local", help="Explicit backend_kind.")
    p_rew.add_argument("--trust-zone", default="lab-vetted", help="Explicit trust_zone.")
    p_rew.add_argument(
        "--data-classification",
        default="mit_low_risk_research",
        choices=DATA_CLASSIFICATIONS,
        help="Propagator data classification level.",
    )
    p_rew.add_argument("--chunk-size", type=int, default=None, help="Optional batch chunk size.")
    p_rew.add_argument("--max-concurrency", type=int, default=4, help="Max concurrent verifier jobs.")
    p_rew.add_argument("--walltime", type=int, default=300, help="Per-job walltime in seconds.")
    p_rew.add_argument("--json", action="store_true", help="Emit RewardBatchResult as JSON.")

    # 4. publish-adapter
    p_pub = subparsers.add_parser(
        "publish-adapter",
        help="Verify adapter SHA-256 manifest locally and hot-swap via gpu-mux /admin/swap_lora.",
    )
    p_pub.add_argument("--adapter-dir", type=Path, required=True, help="Exported adapter directory.")
    p_pub.add_argument("--adapter-name", required=True, help="Target LoRA adapter name on gpu-mux.")
    p_pub.add_argument("--adapter-version", default=None, help="Optional adapter version tag.")
    p_pub.add_argument(
        "--admin-url",
        default="http://127.0.0.1:8080",
        help="gpu-mux admin HTTP URL (loopback-only unless --allow-non-loopback + token env).",
    )
    p_pub.add_argument(
        "--admin-uds-path",
        type=Path,
        default=None,
        help="Optional gpu-mux admin Unix domain socket path (e.g. /run/gpu-mux/admin.sock).",
    )
    p_pub.add_argument(
        "--auth-token-env",
        default=None,
        help="Environment variable name holding gpu-mux admin token (never passed on CLI argv).",
    )
    p_pub.add_argument(
        "--allow-non-loopback",
        action="store_true",
        help="Allow non-loopback --admin-url (requires --auth-token-env with length >= 16).",
    )
    p_pub.add_argument("--model-family", default=None, help="Optional model family name.")
    p_pub.add_argument(
        "--expected-hf-dir",
        type=Path,
        default=None,
        help="Optional source HF adapter dir for cross-checking export integrity.",
    )
    p_pub.add_argument("--remote-path", default=None, help="Optional adapter path visible to gpu-mux.")
    p_pub.add_argument("--timeout", type=float, default=30.0, help="Admin HTTP timeout in seconds.")
    p_pub.add_argument("--json", action="store_true", help="Emit publish result as JSON.")

    return parser


def _load_candidates_file(path: Path) -> list[dict[str, Any]]:
    raw_text = path.read_text(encoding="utf-8").strip()
    if not raw_text:
        raise ValueError(f"Candidates file {path} is empty")
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        rows = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
        return rows
    if isinstance(parsed, dict) and isinstance(parsed.get("candidates"), list):
        return list(parsed["candidates"])
    if isinstance(parsed, list):
        return list(parsed)
    raise ValueError(f"Unsupported candidates JSON structure in {path}")


def _build_client(args: argparse.Namespace, *, require_auth: bool = True) -> PropagatorClient:
    cfg = PropagatorConfig.from_env_and_files(
        base_url=args.url,
        api_key_file=args.api_key_file,
        require_auth=require_auth,
        timeout_s=args.timeout,
    )
    return PropagatorClient(cfg)


def _cmd_fleet(args: argparse.Namespace) -> int:
    with _build_client(args, require_auth=False) as client:
        caps = client.discover_capabilities()
    if args.json:
        print(json.dumps(caps, indent=2, sort_keys=True))
    else:
        print(
            f"workers_online={caps['workers_online']}/{caps['workers_total']} "
            f"gpus_idle={caps['gpus_idle']}/{caps['gpus_total']} "
            f"trust_zones={','.join(caps['trust_zones']) or '-'} "
            f"ro_caches={','.join(caps['ro_caches']) or '-'}"
        )
    return 0


def _cmd_workflow(args: argparse.Namespace) -> int:
    wf_cfg = WorkflowRunConfig(
        workflow_name=args.workflow,
        model=args.model,
        model_ro_cache=args.model_ro_cache,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        image=args.image,
        backend_kind=args.backend_kind,
        trust_zone=args.trust_zone,
        data_classification=args.data_classification,
        gpu_count=args.gpu_count,
        gpu_model=args.gpu_model,
        walltime_s=args.walltime,
        required_ro_caches=tuple(args.ro_cache or ()),
        reservation_id=args.reservation_id,
        extra_args=tuple(args.extra_arg or ()),
        max_attempts=args.max_attempts,
        verify_adapter=args.verify_adapter,
        model_family=args.model_family,
        allow_overwrite=args.allow_overwrite,
    )

    def _print_log(chunk: dict[str, Any]) -> None:
        if not args.json:
            text = scrub_secrets(str(chunk.get("text", "")))
            stream = chunk.get("stream", "stdout")
            out = sys.stderr if stream == "stderr" else sys.stdout
            out.write(text)
            if not text.endswith("\n"):
                out.write("\n")
            out.flush()

    with _build_client(args, require_auth=True) as client:
        runner = PropagatorWorkflowRunner(client)
        result = runner.run(
            wf_cfg,
            follow_logs=args.follow,
            log_callback=_print_log if args.follow else None,
        )

    summary = {
        "workflow_name": result.workflow_name,
        "job_id": result.job_id,
        "state": result.state,
        "reason": result.reason,
        "exit_code": result.exit_code,
        "output_dir": str(result.output_dir) if result.output_dir else None,
        "extracted_files": list(result.extracted_files),
        "adapter_verification": result.adapter_verification,
    }
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(
            f"job_id={result.job_id} state={result.state} reason={result.reason} "
            f"exit_code={result.exit_code}"
        )
    return 0 if result.state == "succeeded" else 1


def _cmd_verify_reward(args: argparse.Namespace) -> int:
    candidates = _load_candidates_file(args.candidates_file)
    cmd_parts = tuple(shlex.split(args.verifier_cmd))
    rew_cfg = PropagatorRewardConfig(
        image=args.image,
        verifier_command=cmd_parts,
        backend_kind=args.backend_kind,
        trust_zone=args.trust_zone,
        data_classification=args.data_classification,
        batch_chunk_size=args.chunk_size,
        max_concurrency=args.max_concurrency,
        walltime_s=args.walltime,
        timeout_s=float(args.walltime) + 300.0,
    )
    with _build_client(args, require_auth=True) as client:
        backend = PropagatorRewardBackend(client, rew_cfg)
        batch = backend.score_batch(candidates)

    if args.json:
        print(json.dumps(batch.to_dict(), indent=2, sort_keys=True))
    else:
        passed_cnt = sum(1 for r in batch.results if r.passed)
        print(
            f"scored={len(batch.results)} passed={passed_cnt} "
            f"controls_passed={batch.controls_passed} "
            f"evaluator_identity={batch.evaluator_identity}"
        )
    return 0


def _cmd_publish_adapter(args: argparse.Namespace) -> int:
    auth_token: str | None = None
    if args.auth_token_env:
        auth_token = os.environ.get(args.auth_token_env)
        if not auth_token:
            raise ValueError(f"Environment variable {args.auth_token_env!r} is unset or empty")

    mux_cfg = MuxAdminConfig(
        admin_url=args.admin_url,
        admin_uds_path=args.admin_uds_path,
        auth_token=auth_token,
        allow_non_loopback=args.allow_non_loopback,
        timeout_s=args.timeout,
    )
    publisher = MuxAdapterPublisher(mux_cfg)
    res = publisher.verify_and_publish(
        args.adapter_dir,
        adapter_name=args.adapter_name,
        adapter_version=args.adapter_version,
        expected_hf_dir=args.expected_hf_dir,
        model_family=args.model_family,
        remote_path=args.remote_path,
    )
    if args.json:
        print(json.dumps(res, indent=2, sort_keys=True))
    else:
        print(
            f"published={res['published']} adapter_name={res['adapter_name']} "
            f"manifest_sha256={res['verification']['manifest_sha256']}"
        )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint for ``nlop-submit``."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.subcommand == "fleet":
            return _cmd_fleet(args)
        if args.subcommand == "workflow":
            return _cmd_workflow(args)
        if args.subcommand == "verify-reward":
            return _cmd_verify_reward(args)
        if args.subcommand == "publish-adapter":
            return _cmd_publish_adapter(args)
        parser.error(f"Unknown subcommand: {args.subcommand}")
    except (PropagatorError, RewardError, ValueError, OSError) as exc:
        sys.stderr.write(f"error: {scrub_secrets(str(exc))}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
