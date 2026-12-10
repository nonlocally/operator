"""Runnable supervised fine-tuning (SFT) recipe over JSONL or synthetic data.

Example usage::

    python -m nlop.cookbook.recipes.sl_basic \\
        --service-url http://127.0.0.1:8080 \\
        --base-model reference-cpu \\
        --renderer chatml \\
        --epochs 2 --batch-size 4 --lr 1e-4
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from nlop.cookbook._protocols import TrainingClientProtocol
from nlop.cookbook.recipes._common import (
    add_common_recipe_args,
    create_training_client_from_args,
    open_service_client,
    read_jsonl_rows,
    resolve_tokenizer,
)
from nlop.cookbook.renderers import (
    TokenizerProtocol,
    TrainOnWhat,
    get_renderer,
)
from nlop.cookbook.supervised import SupervisedConfig, SupervisedStepMetrics, run_supervised_loop
from nlop.data import load_rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m nlop.cookbook.recipes.sl_basic",
        description="Supervised fine-tuning (SFT) cookbook recipe over nlop.service.",
    )
    add_common_recipe_args(parser, default_run_name="cookbook-sl-basic")

    data_grp = parser.add_argument_group("dataset")
    data_grp.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory of root-level *.jsonl files ({id, prompt, target, split}). "
        "Omit to use nlop.data.synthetic_rows().",
    )
    data_grp.add_argument(
        "--data-jsonl",
        type=Path,
        default=None,
        help="Single JSONL file with {messages: [...]} or {prompt, target} rows.",
    )
    data_grp.add_argument(
        "--eval-jsonl",
        type=Path,
        default=None,
        help="Optional held-out validation JSONL file.",
    )
    data_grp.add_argument(
        "--train-on-what",
        choices=[m.value for m in TrainOnWhat],
        default=TrainOnWhat.LAST_ASSISTANT_MESSAGE.value,
        help="Supervision token mask policy.",
    )

    opt = parser.add_argument_group("optimization")
    opt.add_argument("--lr", type=float, default=1e-4, help="Peak learning rate.")
    opt.add_argument("--min-lr", type=float, default=0.0, help="Cosine decay floor learning rate.")
    opt.add_argument("--warmup-steps", type=int, default=0, help="Linear warmup steps.")
    opt.add_argument("--epochs", type=int, default=1, help="Number of passes over train data.")
    opt.add_argument("--max-steps", type=int, default=None, help="Optional cap on total steps.")
    opt.add_argument("--batch-size", type=int, default=8, help="Examples per optimizer step.")
    opt.add_argument("--weight-decay", type=float, default=0.0, help="AdamW weight decay.")
    opt.add_argument("--grad-clip-norm", type=float, default=1.0, help="Gradient norm clip.")
    opt.add_argument("--eval-every", type=int, default=0, help="Run eval forward pass every N steps.")
    opt.add_argument("--no-shuffle", action="store_true", help="Disable per-epoch shuffling.")
    return parser


def load_sft_datasets(
    *,
    data_dir: Path | None = None,
    data_jsonl: Path | None = None,
    eval_jsonl: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load train and optional eval examples from JSONL, ``nlop.data``, or synthetic fallback."""
    if data_jsonl is not None:
        train_rows = read_jsonl_rows(data_jsonl)
        eval_rows = read_jsonl_rows(eval_jsonl) if eval_jsonl is not None else []
        return train_rows, eval_rows

    train_rows, eval_rows, _sha = load_rows(data_dir, vision=False)
    if eval_jsonl is not None:
        eval_rows = read_jsonl_rows(eval_jsonl)
    return train_rows, eval_rows


def run_recipe(
    args: argparse.Namespace,
    *,
    training_client: TrainingClientProtocol | None = None,
    tokenizer: TokenizerProtocol | None = None,
) -> list[SupervisedStepMetrics]:
    """Execute the SFT cookbook recipe with an explicit or CLI-configured ``TrainingClient``."""
    train_rows, eval_rows = load_sft_datasets(
        data_dir=args.data_dir,
        data_jsonl=args.data_jsonl,
        eval_jsonl=args.eval_jsonl,
    )
    tok = tokenizer if tokenizer is not None else resolve_tokenizer(args.tokenizer)
    renderer = get_renderer(args.renderer, tok)

    cfg = SupervisedConfig(
        learning_rate=args.lr,
        min_learning_rate=args.min_lr,
        warmup_steps=args.warmup_steps,
        epochs=args.epochs,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        weight_decay=args.weight_decay,
        grad_clip_norm=args.grad_clip_norm,
        train_on_what=TrainOnWhat(args.train_on_what),
        save_every=args.save_every,
        publish_every=args.publish_every,
        eval_every=args.eval_every,
        log_dir=args.output_dir,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        run_name=args.run_name,
        seed=args.seed,
        shuffle=not args.no_shuffle,
    )

    if training_client is not None:
        return run_supervised_loop(
            training_client,
            train_rows,
            renderer,
            cfg,
            eval_dataset=eval_rows or None,
        )

    with open_service_client(args, tokenizer=tok) as service_client:
        with create_training_client_from_args(service_client, args) as client:
            return run_supervised_loop(
                client,
                train_rows,
                renderer,
                cfg,
                eval_dataset=eval_rows or None,
            )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    metrics = run_recipe(args)
    summary = {
        "recipe": "sl_basic",
        "steps": len(metrics),
        "final_loss": metrics[-1].loss if metrics else None,
        "final_eval_loss": next(
            (m.eval_loss for m in reversed(metrics) if m.eval_loss is not None),
            None,
        ),
    }
    print(json.dumps(summary, sort_keys=True), file=sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
