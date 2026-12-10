"""Pure-stdlib CLI entrypoint (``nlop-service``) for :class:`OperatorServiceServer`."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from collections.abc import Sequence
from typing import Any

from nlop.service.engine_base import ReferenceCPUEngine, TrainingBackendEngine
from nlop.service.protocol import (
    DEFAULT_MAX_INLINE_RESPONSE_BYTES,
    DEFAULT_MAX_REQUEST_BYTES,
    redact_secrets,
)
from nlop.service.server import (
    DEFAULT_MAX_STAGED_BLOB_BYTES,
    DEFAULT_STAGED_BLOBS_DIR,
    OperatorServiceServer,
)
from nlop.service.types import ServiceError, ServiceValidationError


def _env_optional_int(name: str) -> int | None:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    stripped = raw.strip()
    if not stripped.isdigit():
        raise ServiceValidationError(f"Environment variable {name} must be a non-negative integer")
    return int(stripped)


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ServiceValidationError(f"Environment variable {name} must be a number") from exc
    if value < 0.0:
        raise ServiceValidationError(f"Environment variable {name} must be >= 0")
    return value


def build_parser() -> argparse.ArgumentParser:
    """Build the ``nlop-service`` CLI argument parser using only Python stdlib."""
    parser = argparse.ArgumentParser(
        prog="nlop-service",
        description="Run the lease-fenced, idempotent nlop LoRA training & sampling service.",
    )
    parser.add_argument(
        "--uds-path",
        default=None,
        help="Unix Domain Socket path to bind (defaults to $NLPROP_SERVICE_SOCKET if set).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="TCP host to bind when --uds-path is unset (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8790,
        help="TCP port to bind when --uds-path is unset (default: 8790).",
    )
    parser.add_argument(
        "--checkpoint-dir",
        default="./nlop_checkpoints",
        help="Root directory for SHA-256 verified checkpoints and spilled blobs.",
    )
    parser.add_argument(
        "--engine",
        choices=("reference", "torch"),
        default="reference",
        help="Training/sampling backend engine ('reference' pure-Python CPU or 'torch').",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Optional torch device for --engine torch (e.g. 'cuda:0' or 'cpu'; defaults to auto).",
    )
    parser.add_argument(
        "--dtype",
        choices=("auto", "bfloat16", "float32", "float16"),
        default="auto",
        help="Model weight dtype for --engine torch (default: auto).",
    )
    parser.add_argument(
        "--vllm-url",
        default=None,
        help="Optional loopback vLLM worker base URL for --engine torch split-GPU sampling.",
    )
    parser.add_argument(
        "--allow-non-loopback-vllm",
        action="store_true",
        help="Allow a non-loopback --vllm-url for --engine torch.",
    )
    parser.add_argument(
        "--vllm-api-key-env",
        default=None,
        help="Environment variable holding optional vLLM worker API key (never pass on argv).",
    )
    parser.add_argument(
        "--lease-id",
        default=None,
        help="Active lease identifier (defaults to $NLPROP_LEASE_ID if set).",
    )
    parser.add_argument(
        "--fencing-token",
        type=int,
        default=None,
        help="Active monotonic fencing token (defaults to $NLPROP_FENCING_TOKEN if set).",
    )
    parser.add_argument(
        "--lease-file",
        default=None,
        help="Optional JSON lease-fence watcher file path.",
    )
    parser.add_argument(
        "--auth-token-env",
        default=None,
        help="Name of environment variable holding Bearer auth token (never pass token on argv).",
    )
    parser.add_argument(
        "--admin-token-env",
        default=None,
        help="Name of environment variable holding separate admin token for /v1/lease/fence.",
    )
    parser.add_argument(
        "--allow-non-loopback",
        action="store_true",
        help="Allow binding TCP on a non-loopback address (requires >=16-char auth token).",
    )
    parser.add_argument(
        "--drain-seconds",
        type=float,
        default=None,
        help="Graceful SIGTERM drain timeout in seconds (defaults to $NLPROP_DRAIN_S or 30.0).",
    )
    parser.add_argument(
        "--max-request-bytes",
        type=int,
        default=DEFAULT_MAX_REQUEST_BYTES,
        help="Maximum HTTP request body size in bytes.",
    )
    parser.add_argument(
        "--max-inline-response-bytes",
        type=int,
        default=DEFAULT_MAX_INLINE_RESPONSE_BYTES,
        help="Threshold above which forward_backward/sample JSON responses spill to result_ref.",
    )
    parser.add_argument(
        "--staged-blobs-dir",
        default=None,
        help=(
            "Confined directory for /rpc staged_blobs file reads "
            f"(defaults to $NLPROP_STAGED_BLOBS_DIR or {DEFAULT_STAGED_BLOBS_DIR})."
        ),
    )
    parser.add_argument(
        "--max-staged-blob-bytes",
        type=int,
        default=DEFAULT_MAX_STAGED_BLOB_BYTES,
        help="Maximum allowed size in bytes for any single /rpc staged blob.",
    )
    return parser


def _build_engine(
    engine_name: str,
    *,
    device: str | None = None,
    dtype: str = "auto",
    vllm_url: str | None = None,
    allow_non_loopback_vllm: bool = False,
    vllm_api_key: str | None = None,
) -> TrainingBackendEngine:
    if engine_name == "reference":
        return ReferenceCPUEngine()
    if engine_name == "torch":
        try:
            mod = importlib.import_module("nlop.service.torch_engine")
        except ModuleNotFoundError as exc:
            raise ServiceError(
                "Engine 'torch' requested, but nlop.service.torch_engine is not available"
            ) from exc
        engine_cls: Any = getattr(mod, "TorchLoRAEngine", None)
        if engine_cls is None:
            raise ServiceError("nlop.service.torch_engine does not define TorchLoRAEngine")
        return engine_cls(
            device=device,
            dtype=dtype,
            default_vllm_url=vllm_url,
            allow_non_loopback_vllm=allow_non_loopback_vllm,
            vllm_api_key=vllm_api_key,
        )
    raise ServiceValidationError(f"Unsupported engine: {engine_name!r}")


def build_server_from_args(args: argparse.Namespace) -> OperatorServiceServer:
    """Resolve CLI flags + ``NLPROP_*`` env defaults and construct :class:`OperatorServiceServer`."""
    uds_path = args.uds_path or os.environ.get("NLPROP_SERVICE_SOCKET") or None
    lease_id = args.lease_id or os.environ.get("NLPROP_LEASE_ID") or None
    fencing_token = (
        args.fencing_token
        if args.fencing_token is not None
        else _env_optional_int("NLPROP_FENCING_TOKEN")
    )
    drain_seconds = (
        args.drain_seconds
        if args.drain_seconds is not None
        else _env_float("NLPROP_DRAIN_S", 30.0)
    )
    staged_blobs_dir = (
        args.staged_blobs_dir
        or os.environ.get("NLPROP_STAGED_BLOBS_DIR")
        or DEFAULT_STAGED_BLOBS_DIR
    )

    auth_token: str | None = None
    if args.auth_token_env:
        auth_token = os.environ.get(args.auth_token_env)
        if not auth_token:
            raise ServiceValidationError(
                f"Auth token environment variable {args.auth_token_env!r} is unset or empty"
            )
    admin_token: str | None = None
    if args.admin_token_env:
        admin_token = os.environ.pop(args.admin_token_env, None)
        if not admin_token:
            raise ServiceValidationError(
                f"Admin token environment variable {args.admin_token_env!r} is unset or empty"
            )

    vllm_api_key: str | None = None
    vllm_api_key_env = getattr(args, "vllm_api_key_env", None)
    if vllm_api_key_env:
        vllm_api_key = os.environ.get(vllm_api_key_env)
        if not vllm_api_key:
            raise ServiceValidationError(
                f"vLLM API key environment variable {vllm_api_key_env!r} is unset or empty"
            )

    engine = _build_engine(
        args.engine,
        device=getattr(args, "device", None),
        dtype=getattr(args, "dtype", "auto"),
        vllm_url=getattr(args, "vllm_url", None),
        allow_non_loopback_vllm=bool(getattr(args, "allow_non_loopback_vllm", False)),
        vllm_api_key=vllm_api_key,
    )
    return OperatorServiceServer(
        engine=engine,
        checkpoint_dir=args.checkpoint_dir,
        host=args.host,
        port=args.port,
        uds_path=uds_path,
        auth_token=auth_token,
        admin_token=admin_token,
        allow_non_loopback=bool(args.allow_non_loopback),
        lease_id=lease_id,
        fencing_token=fencing_token,
        lease_file=args.lease_file,
        max_request_bytes=args.max_request_bytes,
        max_inline_response_bytes=args.max_inline_response_bytes,
        max_staged_blob_bytes=args.max_staged_blob_bytes,
        drain_timeout_seconds=drain_seconds,
        allowed_staged_blob_dir=staged_blobs_dir,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``nlop-service``."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        server = build_server_from_args(args)
        server._bind_server()
        ready_doc = {
            "event": "nlop_service_ready",
            "engine": args.engine,
            "uds_path": str(server.uds_path) if server.uds_path is not None else None,
            "url": server.url,
            "checkpoint_dir": str(server.checkpoint_store.root_dir),
            "lease_active": server.lease_fence.snapshot()["active"],
        }
        print(json.dumps(ready_doc, sort_keys=True), flush=True)
        server.serve_forever(install_signals=True)
        return 0
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        msg = redact_secrets(f"{type(exc).__name__}: {exc}")
        print(json.dumps({"event": "nlop_service_error", "error": msg}), file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
