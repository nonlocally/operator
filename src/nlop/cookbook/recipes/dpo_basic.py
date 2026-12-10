"""Direct Preference Optimization (DPO) recipe over preference JSONL or synthetic pairs.

Example usage::

    python -m nlop.cookbook.recipes.dpo_basic \\
        --service-url http://127.0.0.1:8080 \\
        --base-model reference-cpu \\
        --renderer chatml --beta 0.1 --epochs 2 --batch-size 2
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from nlop.cookbook._protocols import SamplingClientProtocol, TrainingClientProtocol
from nlop.cookbook.preference import DPOConfig, DPOStepMetrics, PreferencePair, run_dpo_loop
from nlop.cookbook.recipes._common import (
    add_common_recipe_args,
    create_training_client_from_args,
    open_service_client,
    read_jsonl_rows,
    resolve_tokenizer,
)
from nlop.cookbook.renderers import TokenizerProtocol, get_renderer


def synthetic_preference_pairs() -> list[PreferencePair]:
    """Small built-in preference dataset for smoke testing DPO pipelines."""
    raw_pairs: list[dict[str, Any]] = [
        {
            "id": "pref-01",
            "prompt": "Write a concise Python function returning the sum of a list of numbers.",
            "chosen": "```python\ndef total(xs: list[float]) -> float:\n    return sum(xs)\n```",
            "rejected": "Just add them all up manually in a loop or something.",
        },
        {
            "id": "pref-02",
            "prompt": "What is the time complexity of binary search on a sorted array of size n?",
            "chosen": "Binary search runs in O(log n) worst-case time and O(1) auxiliary space.",
            "rejected": "Binary search is O(n^2) because it checks every pair.",
        },
        {
            "id": "pref-03",
            "prompt": "Convert 3 kilometers into meters.",
            "chosen": "3 kilometers equals 3000 meters.",
            "rejected": "3 kilometers equals 30 meters.",
        },
        {
            "id": "pref-04",
            "prompt": "Explain why hashing passwords with a salt improves security.",
            "chosen": (
                "A unique random salt prevents precomputed rainbow-table lookups and ensures "
                "identical passwords produce distinct digests."
            ),
            "rejected": "Salting makes passwords shorter so they fit in smaller columns.",
        },
    ]
    return [PreferencePair.from_raw(row) for row in raw_pairs]


def load_preference_pairs(data_jsonl: Path | None = None) -> list[PreferencePair]:
    """Load preference pairs from JSONL or return built-in synthetic pairs."""
    if data_jsonl is None:
        return synthetic_preference_pairs()
    rows = read_jsonl_rows(data_jsonl)
    if not rows:
        raise ValueError(f"No preference rows found in {data_jsonl}")
    return [PreferencePair.from_raw(row) for row in rows]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m nlop.cookbook.recipes.dpo_basic",
        description="Direct Preference Optimization (DPO) cookbook recipe over nlop.service.",
    )
    add_common_recipe_args(parser, default_run_name="cookbook-dpo-basic")

    data_grp = parser.add_argument_group("preference dataset")
    data_grp.add_argument(
        "--data-jsonl",
        type=Path,
        default=None,
        help="JSONL of {prompt, chosen, rejected} rows. Omit for built-in synthetic pairs.",
    )

    opt = parser.add_argument_group("DPO hyperparameters")
    opt.add_argument("--beta", type=float, default=0.1, help="DPO KL temperature beta.")
    opt.add_argument("--lr", type=float, default=5e-5, help="Peak learning rate.")
    opt.add_argument("--min-lr", type=float, default=0.0, help="Cosine decay floor learning rate.")
    opt.add_argument("--warmup-steps", type=int, default=0)
    opt.add_argument("--epochs", type=int, default=1)
    opt.add_argument("--max-steps", type=int, default=None)
    opt.add_argument("--batch-size", type=int, default=2)
    opt.add_argument("--weight-decay", type=float, default=0.0)
    opt.add_argument("--grad-clip-norm", type=float, default=1.0)
    opt.add_argument("--no-shuffle", action="store_true")
    return parser


def run_recipe(
    args: argparse.Namespace,
    *,
    training_client: TrainingClientProtocol | None = None,
    reference_client: SamplingClientProtocol | None = None,
    tokenizer: TokenizerProtocol | None = None,
) -> list[DPOStepMetrics]:
    """Execute the DPO cookbook recipe."""
    pairs = load_preference_pairs(args.data_jsonl)
    tok = tokenizer if tokenizer is not None else resolve_tokenizer(args.tokenizer)
    renderer = get_renderer(args.renderer, tok)
    cfg = DPOConfig(
        beta=args.beta,
        learning_rate=args.lr,
        min_learning_rate=args.min_lr,
        warmup_steps=args.warmup_steps,
        epochs=args.epochs,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        weight_decay=args.weight_decay,
        grad_clip_norm=args.grad_clip_norm,
        save_every=args.save_every,
        publish_every=args.publish_every,
        log_dir=args.output_dir,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        run_name=args.run_name,
        seed=args.seed,
        shuffle=not args.no_shuffle,
    )

    if training_client is not None:
        return run_dpo_loop(
            training_client,
            pairs,
            renderer,
            cfg,
            reference_client=reference_client,
        )

    with open_service_client(args, tokenizer=tok) as service_client:
        with create_training_client_from_args(service_client, args) as client:
            return run_dpo_loop(
                client,
                pairs,
                renderer,
                cfg,
                reference_client=reference_client,
            )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    metrics = run_recipe(args)
    summary = {
        "recipe": "dpo_basic",
        "steps": len(metrics),
        "final_loss": metrics[-1].loss if metrics else None,
    }
    print(json.dumps(summary, sort_keys=True), file=sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
