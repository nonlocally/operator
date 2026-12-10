"""Shared pure-stdlib CLI helpers and lazy service/Propagator session wiring for recipes."""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from nlop.cookbook.renderers import (
    RENDERER_NAMES,
    ByteLevelReferenceTokenizer,
    TokenizerProtocol,
)


def add_common_recipe_args(parser: argparse.ArgumentParser, *, default_run_name: str) -> None:
    """Attach standard service, Propagator, model, renderer, and telemetry flags."""
    conn = parser.add_argument_group("service & session connection")
    conn.add_argument(
        "--service-url",
        default=None,
        help="Loopback/remote nlop-service base URL (e.g. http://127.0.0.1:8080).",
    )
    conn.add_argument(
        "--uds-path",
        type=Path,
        default=None,
        help="Unix Domain Socket path for local or container-mounted nlop-service.",
    )
    conn.add_argument(
        "--auth-token-env",
        default=None,
        help="Environment variable name holding Bearer token for nlop-service (never pass on argv).",
    )
    conn.add_argument(
        "--propagator-url",
        default=None,
        help="Propagator control-plane URL to launch a managed mode='session' training lease.",
    )
    conn.add_argument(
        "--propagator-image",
        default="nlop-train",
        help="Container image alias for Propagator training sessions.",
    )
    conn.add_argument(
        "--propagator-backend",
        default="podman-local",
        help="Propagator execution backend kind (e.g. podman-local, slurm-batch, cloud-run-job).",
    )
    conn.add_argument(
        "--propagator-trust-zone",
        default="lab-vetted",
        help="Propagator trust zone for session scheduling.",
    )
    conn.add_argument(
        "--propagator-data-classification",
        default="mit_low_risk_research",
        help="Data classification label forwarded to Propagator policy checks.",
    )
    conn.add_argument(
        "--propagator-gpu-count",
        type=int,
        default=1,
        help="GPU count requested for a Propagator session.",
    )
    conn.add_argument(
        "--propagator-gpu-model",
        default=None,
        help="Optional GPU model constraint for a Propagator session.",
    )
    conn.add_argument(
        "--in-process-reference",
        action="store_true",
        help="Run against an ephemeral in-process ReferenceCPUEngine server (requires nlop.service).",
    )

    model = parser.add_argument_group("model & rendering")
    model.add_argument(
        "--base-model",
        default="reference-cpu",
        help="Base model identifier passed to ServiceClient.create_lora_training_client.",
    )
    model.add_argument("--lora-rank", type=int, default=16, help="LoRA adapter rank.")
    model.add_argument("--lora-alpha", type=float, default=32.0, help="LoRA adapter alpha.")
    model.add_argument("--lora-dropout", type=float, default=0.0, help="LoRA adapter dropout.")
    model.add_argument(
        "--renderer",
        choices=RENDERER_NAMES,
        default="chatml",
        help="Chat renderer name for prompt/response formatting.",
    )
    model.add_argument(
        "--tokenizer",
        default="reference",
        help="'reference' for pure-stdlib ByteLevelReferenceTokenizer, or a HF tokenizer ID/path.",
    )

    run = parser.add_argument_group("logging & reproducibility")
    run.add_argument("--output-dir", type=Path, default=None, help="Directory for JSONL metrics.")
    run.add_argument("--run-name", default=default_run_name, help="Telemetry run name.")
    run.add_argument("--wandb-project", default=None, help="Optional W&B project (disabled if unset).")
    run.add_argument("--wandb-entity", default=None, help="Optional W&B entity.")
    run.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    run.add_argument("--save-every", type=int, default=0, help="Save state checkpoint every N steps.")
    run.add_argument(
        "--publish-every",
        type=int,
        default=0,
        help="Export sampler weights every N steps.",
    )


def resolve_tokenizer(spec: str) -> TokenizerProtocol:
    """Resolve ``'reference'`` to ``ByteLevelReferenceTokenizer`` or lazily load HF tokenizer."""
    key = spec.strip().lower()
    if key in ("reference", "byte", "byte-level", "byte_level"):
        return ByteLevelReferenceTokenizer()
    try:
        transformers = importlib.import_module("transformers")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"Tokenizer {spec!r} requires optional 'transformers' package, "
            "or pass --tokenizer reference for the pure-stdlib reference tokenizer."
        ) from exc
    return transformers.AutoTokenizer.from_pretrained(spec)


def read_jsonl_rows(path: Path | str) -> list[dict[str, Any]]:
    """Read non-empty JSON object rows from a UTF-8 JSONL file."""
    file_path = Path(path)
    rows: list[dict[str, Any]] = []
    for line_no, raw in enumerate(file_path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        parsed = json.loads(line)
        if not isinstance(parsed, dict):
            raise ValueError(f"{file_path}:{line_no} must be a JSON object")
        rows.append(parsed)
    return rows


def _read_env_secret(env_name: str | None) -> str | None:
    if not env_name:
        return None
    val = os.environ.get(env_name)
    if not val:
        raise ValueError(f"Environment variable {env_name!r} is unset or empty")
    return val


@contextlib.contextmanager
def open_service_client(
    args: argparse.Namespace,
    *,
    tokenizer: TokenizerProtocol | None = None,
) -> Iterator[Any]:
    """Open an ``nlop.service.ServiceClient`` over TCP, UDS, Propagator session, or CPU server."""
    try:
        service_client_mod = importlib.import_module("nlop.service.client")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "nlop.service is not installed in this environment. Pass an injected client "
            "programmatically or install the service package."
        ) from exc

    service_client_cls = getattr(service_client_mod, "ServiceClient")

    if getattr(args, "propagator_url", None):
        try:
            prop_mod = importlib.import_module("nlop.propagator")
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "--propagator-url requires nlop.propagator to be installed."
            ) from exc
        prop_client = prop_mod.PropagatorClient(base_url=args.propagator_url)
        session_cfg = prop_mod.PropagatorSessionConfig(
            base_model=args.base_model,
            image=args.propagator_image,
            backend_kind=args.propagator_backend,
            trust_zone=args.propagator_trust_zone,
            data_classification=args.propagator_data_classification,
            gpu_count=args.propagator_gpu_count,
            gpu_model=args.propagator_gpu_model,
        )
        transport = prop_mod.PropagatorSessionTransport(prop_client, session_cfg)
        with transport:
            with service_client_cls(transport=transport) as client:
                yield client
        return

    if getattr(args, "in_process_reference", False):
        server_mod = importlib.import_module("nlop.service.server")
        engine_mod = importlib.import_module("nlop.service.engine_base")
        tok_spec = str(getattr(args, "tokenizer", "reference")).strip().lower()
        is_ref_tok = tok_spec in ("reference", "byte", "byte-level", "byte_level")
        if tokenizer is not None:
            raw_vocab = getattr(tokenizer, "vocab_size", 0)
            vocab_from_attr = (
                raw_vocab if isinstance(raw_vocab, int) and not isinstance(raw_vocab, bool) else 0
            )
            vocab_from_len = 0
            if hasattr(tokenizer, "__len__"):
                try:
                    tok_len = len(tokenizer)  # type: ignore[arg-type]
                    if isinstance(tok_len, int) and not isinstance(tok_len, bool):
                        vocab_from_len = tok_len
                except TypeError:
                    vocab_from_len = 0
            vocab_size = max(vocab_from_attr, vocab_from_len)
            if vocab_size < 4:
                raise ValueError(
                    "--in-process-reference requires a tokenizer with integer vocab_size >= 4"
                )
        elif is_ref_tok:
            vocab_size = ByteLevelReferenceTokenizer().vocab_size
        else:
            raise ValueError(
                f"--in-process-reference does not support external tokenizer {args.tokenizer!r}; "
                "pass --tokenizer reference for ReferenceCPUEngine or connect to a real service "
                "via --service-url / --uds-path / --propagator-url."
            )
        engine = engine_mod.ReferenceCPUEngine(vocab_size=vocab_size, strict_vocab=True)
        out_dir = getattr(args, "output_dir", None)
        with contextlib.ExitStack() as stack:
            if out_dir is not None:
                ckpt_dir = Path(out_dir) / "checkpoints"
            else:
                ckpt_dir = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            srv = stack.enter_context(
                server_mod.OperatorServiceServer(
                    engine=engine,
                    checkpoint_dir=ckpt_dir,
                    host="127.0.0.1",
                    port=0,
                )
            )
            client = stack.enter_context(service_client_cls(base_url=srv.url))
            yield client
        return

    auth_token = _read_env_secret(getattr(args, "auth_token_env", None))
    uds_path = getattr(args, "uds_path", None)
    service_url = getattr(args, "service_url", None) or "http://127.0.0.1:8790"

    if uds_path is not None:
        with service_client_cls(uds_path=str(uds_path), auth_token=auth_token) as client:
            yield client
    else:
        with service_client_cls(base_url=service_url, auth_token=auth_token) as client:
            yield client


def create_training_client_from_args(
    service_client: Any,
    args: argparse.Namespace,
    *,
    r3_mode: str = "off",
) -> Any:
    """Create a LoRA ``TrainingClient`` from parsed recipe CLI arguments."""
    types_mod = importlib.import_module("nlop.service.types")
    lora_cfg_cls = getattr(types_mod, "LoraConfig")
    lora_kwargs: dict[str, Any] = {
        "rank": int(args.lora_rank),
        "alpha": float(args.lora_alpha),
        "dropout": float(args.lora_dropout),
    }
    try:
        lora_cfg = lora_cfg_cls(**lora_kwargs, r3_mode=r3_mode)
    except TypeError:
        lora_cfg = lora_cfg_cls(**lora_kwargs)
    return service_client.create_lora_training_client(
        base_model=args.base_model,
        lora_config=lora_cfg,
        r3_mode=r3_mode,
    )
