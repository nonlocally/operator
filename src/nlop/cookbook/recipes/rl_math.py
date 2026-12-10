"""Verifiable math RL recipe wiring ``examples.math_verifiable`` via ``RewardBackendGroupBuilder``.

Example usage::

    python -m nlop.cookbook.recipes.rl_math \\
        --service-url http://127.0.0.1:8080 \\
        --base-model reference-cpu \\
        --renderer qwen35 --loss-fn dr_grpo --group-size 4 --steps 10
"""

from __future__ import annotations

import argparse
import importlib
import json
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
from nlop.rewards.client import InProcessRewardBackend, build_reward_backend
from nlop.rewards.protocol import RewardBackend

DEFAULT_MATH_SYSTEM_PROMPT = (
    "Solve the math problem step by step and place the final answer inside \\boxed{}."
)

_BUILTIN_FALLBACK_MATH_TASKS: tuple[dict[str, Any], ...] = (
    {
        "id": "math_builtin_01",
        "task_id": "math_builtin_01",
        "split": "train",
        "prompt": "Compute 6 * 7 and place the integer answer in \\boxed{}.",
        "ground_truth": "42",
    },
    {
        "id": "math_builtin_02",
        "task_id": "math_builtin_02",
        "split": "train",
        "prompt": "Simplify the fraction 18/24 to lowest terms inside \\boxed{}.",
        "ground_truth": r"\frac{3}{4}",
    },
    {
        "id": "math_builtin_03",
        "task_id": "math_builtin_03",
        "split": "train",
        "prompt": "Compute 1500 - 250 and place the answer inside \\boxed{}.",
        "ground_truth": "1250",
    },
    {
        "id": "math_builtin_04",
        "task_id": "math_builtin_04",
        "split": "train",
        "prompt": "Express 1/4 as a percentage inside \\boxed{}.",
        "ground_truth": r"25\%",
    },
)


def _import_math_example_module() -> Any:
    return importlib.import_module("examples.math_verifiable.reward_server")


def load_math_tasks(tasks_jsonl: Path | None = None) -> list[dict[str, Any]]:
    """Load train math tasks from ``tasks_jsonl``, example sample tasks, or built-in fallback."""
    if tasks_jsonl is not None:
        rows = read_jsonl_rows(tasks_jsonl)
    else:
        try:
            mod = _import_math_example_module()
            rows = list(mod.load_tasks(mod.DEFAULT_TASKS_PATH).values())
        except (ModuleNotFoundError, FileNotFoundError):
            rows = [dict(row) for row in _BUILTIN_FALLBACK_MATH_TASKS]

    train_rows = [row for row in rows if str(row.get("split", "train")).lower() == "train"]
    if not train_rows:
        train_rows = rows
    if not train_rows:
        raise ValueError("Math RL recipe requires at least one task row")
    return train_rows


def build_math_reward_backend(
    args: argparse.Namespace,
    tasks: Sequence[Mapping[str, Any]],
) -> RewardBackend:
    """Build either a remote ``RewardHTTPClient`` or in-process ``MathScorer`` backend."""
    if getattr(args, "reward_url", None):
        return build_reward_backend(
            "http",
            base_url=args.reward_url,
            auth_token_env=getattr(args, "reward_auth_token_env", None),
            allow_non_loopback=bool(getattr(args, "reward_allow_non_loopback", False)),
            timeout_seconds=float(getattr(args, "reward_timeout", 60.0)),
            expected_evaluator_identity=getattr(args, "expected_evaluator_identity", None),
        )
    mod = _import_math_example_module()
    task_map = {
        str(row.get("task_id") or row.get("id") or f"math_{idx}"): dict(row)
        for idx, row in enumerate(tasks)
    }
    scorer = mod.MathScorer(tasks=task_map)
    return InProcessRewardBackend(
        scorer,
        controls=mod.MATH_CONTROL_PROBES,
        evaluator_name="nlop-cookbook-math",
        evaluator_version="0.1.0",
    )


def build_math_dataset(
    tasks: Sequence[Mapping[str, Any]],
    backend: RewardBackend,
    renderer: Renderer,
    *,
    group_size: int = 4,
    batch_size: int = 2,
    system_prompt: str | None = DEFAULT_MATH_SYSTEM_PROMPT,
    seed: int = 42,
) -> ListRLDataset:
    """Wrap math task rows into a ``ListRLDataset`` of ``RewardBackendGroupBuilder``s."""
    builders: list[RewardBackendGroupBuilder] = []
    for idx, row in enumerate(tasks):
        task_id = str(row.get("task_id") or row.get("id") or f"math_{idx}")
        prompt = str(row["prompt"])
        metadata: dict[str, Any] = {}
        if isinstance(row.get("metadata"), Mapping):
            metadata.update(row["metadata"])
        if "ground_truth" in row and "ground_truth" not in metadata:
            metadata["ground_truth"] = row["ground_truth"]
        builders.append(
            RewardBackendGroupBuilder(
                backend=backend,
                renderer=renderer,
                prompt_messages=prompt,
                group_size=group_size,
                task_id=task_id,
                system_prompt=system_prompt,
                metadata=metadata or None,
            )
        )
    return ListRLDataset(builders, batch_size=batch_size, shuffle=True, seed=seed)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m nlop.cookbook.recipes.rl_math",
        description="Verifiable math online RL recipe (Dr. GRPO / PPO / CISPO / IS).",
    )
    add_common_recipe_args(parser, default_run_name="cookbook-rl-math")

    data_grp = parser.add_argument_group("math tasks & verifier")
    data_grp.add_argument(
        "--tasks-jsonl",
        type=Path,
        default=None,
        help="Path to math JSONL tasks (defaults to examples/math_verifiable/sample_tasks.jsonl).",
    )
    data_grp.add_argument(
        "--system-prompt",
        default=DEFAULT_MATH_SYSTEM_PROMPT,
        help="Optional system prompt prepended to each math task.",
    )
    data_grp.add_argument(
        "--reward-url",
        default=None,
        help="Optional external RewardServer URL; omit for in-process MathScorer.",
    )
    data_grp.add_argument("--reward-auth-token-env", default=None)
    data_grp.add_argument("--reward-allow-non-loopback", action="store_true")
    data_grp.add_argument("--reward-timeout", type=float, default=60.0)
    data_grp.add_argument("--expected-evaluator-identity", default=None)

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
    """Execute the verifiable math RL cookbook recipe."""
    tasks = load_math_tasks(args.tasks_jsonl)
    tok = tokenizer if tokenizer is not None else resolve_tokenizer(args.tokenizer)
    renderer = get_renderer(args.renderer, tok)
    owns_backend = reward_backend is None
    backend = reward_backend if reward_backend is not None else build_math_reward_backend(args, tasks)

    dataset = build_math_dataset(
        tasks,
        backend,
        renderer,
        group_size=args.group_size,
        batch_size=args.batch_tasks,
        system_prompt=args.system_prompt or None,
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
        "recipe": "rl_math",
        "steps": len(metrics),
        "optimizer_steps": sum(1 for m in metrics if m.optimizer_stepped),
        "final_mean_reward": metrics[-1].mean_reward if metrics else None,
    }
    print(json.dumps(summary, sort_keys=True), file=sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
