"""Generic remote-verifier RL recipe for ANY HTTP, spool, or containerized Propagator verifier.

Plug in any domain verifier (math, code execution, theorem provers, physics
simulators, or custom unit suites) via either:

  - ``--reward-url http://127.0.0.1:8787`` (HTTP ``RewardServer``)
  - ``--spool-dir /path/to/spool`` (atomic filesystem spool)
  - ``--verifier-image <alias> --verifier-cmd "<cmd>"`` (isolated ``--network=none``
    Propagator container execution via ``nlop.propagator.PropagatorRewardBackend``)
"""

from __future__ import annotations

import argparse
import importlib
import json
import shlex
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from nlop.cookbook._protocols import TrainingClientProtocol
from nlop.cookbook.env import ListRLDataset, RewardBackendGroupBuilder
from nlop.cookbook.recipes._common import (
    add_common_recipe_args,
    create_training_client_from_args,
    open_service_client,
    read_jsonl_rows,
    resolve_tokenizer,
)
from nlop.cookbook.renderers import Renderer, TokenizerProtocol, get_renderer
from nlop.cookbook.rl_loop import (
    SUPPORTED_ADVANTAGE_MODES,
    SUPPORTED_R3_MODES,
    SUPPORTED_RL_LOSS_FNS,
    RLConfig,
    RLStepMetrics,
    run_rl_loop,
)
from nlop.rewards.client import build_reward_backend
from nlop.rewards.protocol import RewardBackend


def load_verifier_tasks(tasks_jsonl: Path | str) -> list[dict[str, Any]]:
    """Load generic verifier tasks from a JSONL file (each row needs ``prompt``)."""
    rows = read_jsonl_rows(tasks_jsonl)
    train_rows = [row for row in rows if str(row.get("split", "train")).lower() == "train"]
    if not train_rows:
        train_rows = rows
    if not train_rows:
        raise ValueError(f"No task rows found in {tasks_jsonl}")
    for idx, row in enumerate(train_rows):
        if not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
            raise ValueError(f"Task row {idx} requires non-empty string 'prompt'")
    return train_rows


def build_verifier_backend(args: argparse.Namespace) -> RewardBackend:
    """Build a fail-closed ``RewardBackend`` from HTTP, spool, or Propagator container flags."""
    explicit_timeout = getattr(args, "reward_timeout", None)
    if getattr(args, "reward_url", None):
        return build_reward_backend(
            "http",
            base_url=args.reward_url,
            auth_token_env=getattr(args, "reward_auth_token_env", None),
            allow_non_loopback=bool(getattr(args, "reward_allow_non_loopback", False)),
            timeout_seconds=float(explicit_timeout) if explicit_timeout is not None else 120.0,
            expected_evaluator_identity=getattr(args, "expected_evaluator_identity", None),
        )

    if getattr(args, "spool_dir", None):
        return build_reward_backend(
            "spool",
            spool_dir=args.spool_dir,
            timeout_seconds=float(explicit_timeout) if explicit_timeout is not None else 600.0,
            expected_evaluator_identity=getattr(args, "expected_evaluator_identity", None),
        )

    verifier_image = getattr(args, "verifier_image", None)
    verifier_cmd = getattr(args, "verifier_cmd", None)
    if verifier_image or verifier_cmd:
        resolved_image = verifier_image or getattr(args, "propagator_image", None)
        if not resolved_image or not verifier_cmd:
            raise ValueError(
                "Container verifier mode requires BOTH --verifier-image (or --propagator-image) "
                "and --verifier-cmd"
            )
        try:
            prop_mod = importlib.import_module("nlop.propagator")
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Containerized Propagator verifier requires nlop.propagator to be installed."
            ) from exc

        prop_url = getattr(args, "verifier_propagator_url", None) or getattr(
            args, "propagator_url", None
        )
        client = (
            prop_mod.PropagatorClient(base_url=prop_url)
            if prop_url
            else prop_mod.PropagatorClient()
        )
        cmd_argv = tuple(shlex.split(verifier_cmd))
        cfg = prop_mod.PropagatorRewardConfig(
            image=resolved_image,
            command=cmd_argv,
            backend_kind=getattr(args, "verifier_backend", "podman-local"),
            trust_zone=getattr(args, "verifier_trust_zone", "lab-vetted"),
            data_classification=getattr(
                args, "verifier_data_classification", "mit_low_risk_research"
            ),
            timeout_s=float(explicit_timeout) if explicit_timeout is not None else 300.0,
            expected_evaluator_identity=getattr(args, "expected_evaluator_identity", None),
        )
        return prop_mod.PropagatorRewardBackend(client=client, config=cfg)

    raise ValueError(
        "Specify one verifier backend: --reward-url, --spool-dir, or "
        "--verifier-image + --verifier-cmd"
    )


def build_verifier_dataset(
    tasks: Sequence[Mapping[str, Any]],
    backend: RewardBackend,
    renderer: Renderer,
    *,
    group_size: int = 4,
    batch_size: int = 2,
    system_prompt: str | None = None,
    use_parsed_content: bool = False,
    seed: int = 42,
) -> ListRLDataset:
    """Wrap arbitrary verifier task rows into a ``ListRLDataset``."""
    builders: list[RewardBackendGroupBuilder] = []
    for idx, row in enumerate(tasks):
        task_id = str(row.get("task_id") or row.get("id") or f"task_{idx}")
        prompt = str(row["prompt"])
        metadata: dict[str, Any] = {}
        if isinstance(row.get("metadata"), Mapping):
            metadata.update(row["metadata"])
        for extra_key, extra_val in row.items():
            if extra_key not in {"id", "task_id", "prompt", "split", "metadata", "system"}:
                metadata.setdefault(extra_key, extra_val)
        builders.append(
            RewardBackendGroupBuilder(
                backend=backend,
                renderer=renderer,
                prompt_messages=prompt,
                group_size=group_size,
                task_id=task_id,
                system_prompt=row.get("system") or system_prompt,
                metadata=metadata or None,
                use_parsed_content=use_parsed_content,
            )
        )
    return ListRLDataset(builders, batch_size=batch_size, shuffle=True, seed=seed)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m nlop.cookbook.recipes.rl_verifier",
        description="Generic remote/containerized verifier RL recipe over nlop.service.",
    )
    add_common_recipe_args(parser, default_run_name="cookbook-rl-verifier")

    ver = parser.add_argument_group("generic verifier backend")
    ver.add_argument(
        "--tasks-jsonl",
        type=Path,
        required=True,
        help="JSONL file of verifier tasks ({id, prompt, metadata, ...}).",
    )
    ver.add_argument("--system-prompt", default=None, help="Optional default system prompt.")
    ver.add_argument(
        "--use-parsed-content",
        action="store_true",
        help="Send parsed assistant Message.content instead of raw decoded completion tokens.",
    )
    ver.add_argument("--reward-url", default=None, help="HTTP RewardServer base URL.")
    ver.add_argument("--reward-auth-token-env", default=None)
    ver.add_argument("--reward-allow-non-loopback", action="store_true")
    ver.add_argument("--spool-dir", type=Path, default=None, help="Atomic spool directory.")
    ver.add_argument(
        "--verifier-image",
        "--propagator-verifier-image",
        dest="verifier_image",
        default=None,
        help="Propagator container image alias for isolated --network=none reward execution.",
    )
    ver.add_argument(
        "--verifier-cmd",
        default=None,
        help="Command executed inside the Propagator verifier container.",
    )
    ver.add_argument(
        "--verifier-propagator-url",
        default=None,
        help="Optional separate Propagator control-plane URL for verifier jobs.",
    )
    ver.add_argument("--verifier-backend", default="podman-local")
    ver.add_argument("--verifier-trust-zone", default="lab-vetted")
    ver.add_argument("--verifier-data-classification", default="mit_low_risk_research")
    ver.add_argument(
        "--reward-timeout",
        type=float,
        default=None,
        help="Optional reward timeout in seconds (defaults: 120s HTTP, 600s spool, 300s Propagator).",
    )
    ver.add_argument("--expected-evaluator-identity", default=None)

    rl = parser.add_argument_group("RL hyperparameters")
    rl.add_argument("--loss-fn", choices=SUPPORTED_RL_LOSS_FNS, default="dr_grpo")
    rl.add_argument("--advantage-mode", choices=SUPPORTED_ADVANTAGE_MODES, default="dr_grpo")
    rl.add_argument("--steps", type=int, default=10)
    rl.add_argument("--batch-tasks", type=int, default=2)
    rl.add_argument("--group-size", type=int, default=4)
    rl.add_argument("--max-tokens", type=int, default=512)
    rl.add_argument("--temperature", type=float, default=1.0)
    rl.add_argument("--top-p", type=float, default=1.0)
    rl.add_argument("--lr", type=float, default=1e-5)
    rl.add_argument("--kl-coef", type=float, default=0.0)
    rl.add_argument("--tis-cap", type=float, default=2.0)
    rl.add_argument("--r3-mode", choices=SUPPORTED_R3_MODES, default="off")
    rl.add_argument("--penalize-truncated-failures", action="store_true")
    rl.add_argument("--max-consecutive-faults", type=int, default=1)
    return parser


def run_recipe(
    args: argparse.Namespace,
    *,
    training_client: TrainingClientProtocol | None = None,
    reward_backend: RewardBackend | None = None,
    tokenizer: TokenizerProtocol | None = None,
) -> list[RLStepMetrics]:
    """Execute the generic remote-verifier RL recipe."""
    tasks = load_verifier_tasks(args.tasks_jsonl)
    tok = tokenizer if tokenizer is not None else resolve_tokenizer(args.tokenizer)
    renderer = get_renderer(args.renderer, tok)
    owns_backend = reward_backend is None
    backend = reward_backend if reward_backend is not None else build_verifier_backend(args)

    dataset = build_verifier_dataset(
        tasks,
        backend,
        renderer,
        group_size=args.group_size,
        batch_size=args.batch_tasks,
        system_prompt=args.system_prompt,
        use_parsed_content=args.use_parsed_content,
        seed=args.seed,
    )
    cfg = RLConfig(
        loss_fn=args.loss_fn,
        advantage_mode=args.advantage_mode,
        group_size=args.group_size,
        num_steps=args.steps,
        learning_rate=args.lr,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        kl_coef=args.kl_coef,
        tis_cap=args.tis_cap,
        r3_mode=args.r3_mode,
        penalize_truncated_failures=args.penalize_truncated_failures,
        max_consecutive_faults=args.max_consecutive_faults,
        save_every=args.save_every,
        publish_every=args.publish_every,
        log_dir=args.output_dir,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        run_name=args.run_name,
        seed=args.seed,
    )

    try:
        if training_client is not None:
            return run_rl_loop(training_client, dataset, cfg)
        with open_service_client(args, tokenizer=tok) as service_client:
            with create_training_client_from_args(
                service_client, args, r3_mode=args.r3_mode
            ) as client:
                return run_rl_loop(client, dataset, cfg)
    finally:
        if owns_backend and hasattr(backend, "close") and callable(backend.close):
            backend.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    metrics = run_recipe(args)
    summary = {
        "recipe": "rl_verifier",
        "steps": len(metrics),
        "optimizer_steps": sum(1 for m in metrics if m.optimizer_stepped),
        "final_mean_reward": metrics[-1].mean_reward if metrics else None,
    }
    print(json.dumps(summary, sort_keys=True), file=sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
