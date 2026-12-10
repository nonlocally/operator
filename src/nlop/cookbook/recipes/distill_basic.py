"""On-policy reverse-KL distillation recipe from a teacher ``SamplingClient`` into a student.

Example usage::

    python -m nlop.cookbook.recipes.distill_basic \\
        --service-url http://127.0.0.1:8080 \\
        --base-model reference-cpu \\
        --teacher-model reference-teacher \\
        --renderer chatml --steps 5 --batch-size 2 --group-size 2
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from nlop.cookbook._protocols import SamplingClientProtocol, TrainingClientProtocol
from nlop.cookbook.preference import (
    DistillationConfig,
    DistillationStepMetrics,
    run_on_policy_distillation_loop,
)
from nlop.cookbook.recipes._common import (
    add_common_recipe_args,
    create_training_client_from_args,
    open_service_client,
    read_jsonl_rows,
    resolve_tokenizer,
)
from nlop.cookbook.renderers import TokenizerProtocol, get_renderer


def synthetic_distillation_prompts() -> list[dict[str, Any]]:
    """Small built-in prompt set for smoke testing on-policy distillation."""
    return [
        {"id": "distill-01", "prompt": "Explain binary search in two clear sentences."},
        {"id": "distill-02", "prompt": "Write a Python function reversing a string without slicing."},
        {"id": "distill-03", "prompt": "Why do hash tables achieve O(1) average lookup time?"},
        {"id": "distill-04", "prompt": "State the difference between a stack and a queue."},
    ]


def load_distillation_prompts(prompts_jsonl: Path | None = None) -> list[dict[str, Any]]:
    """Load prompt rows from JSONL or return built-in synthetic prompts."""
    if prompts_jsonl is None:
        return synthetic_distillation_prompts()
    rows = read_jsonl_rows(prompts_jsonl)
    if not rows:
        raise ValueError(f"No prompt rows found in {prompts_jsonl}")
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m nlop.cookbook.recipes.distill_basic",
        description="On-policy reverse-KL distillation cookbook recipe over nlop.service.",
    )
    add_common_recipe_args(parser, default_run_name="cookbook-distill-basic")

    data_grp = parser.add_argument_group("distillation prompts & teacher")
    data_grp.add_argument(
        "--prompts-jsonl",
        type=Path,
        default=None,
        help="JSONL file of {prompt} or {messages} rows. Omit for built-in synthetic prompts.",
    )
    data_grp.add_argument(
        "--teacher-model",
        default=None,
        help="Base model name for teacher SamplingClient (defaults to --base-model).",
    )
    data_grp.add_argument(
        "--teacher-weights-uri",
        default=None,
        help="Optional checkpoint/sampler URI for a fine-tuned teacher adapter.",
    )

    opt = parser.add_argument_group("distillation hyperparameters")
    opt.add_argument("--steps", type=int, default=10)
    opt.add_argument("--batch-size", type=int, default=2)
    opt.add_argument("--group-size", type=int, default=2)
    opt.add_argument("--max-tokens", type=int, default=256)
    opt.add_argument("--temperature", type=float, default=1.0)
    opt.add_argument("--top-p", type=float, default=1.0)
    opt.add_argument("--kl-penalty-coef", type=float, default=1.0)
    opt.add_argument("--advantage-clip", type=float, default=5.0)
    opt.add_argument("--lr", type=float, default=2e-5)
    opt.add_argument("--min-lr", type=float, default=0.0)
    opt.add_argument("--warmup-steps", type=int, default=0)
    return parser


def run_recipe(
    args: argparse.Namespace,
    *,
    student_training_client: TrainingClientProtocol | None = None,
    teacher_sampling_client: SamplingClientProtocol | None = None,
    tokenizer: TokenizerProtocol | None = None,
) -> list[DistillationStepMetrics]:
    """Execute the on-policy distillation cookbook recipe."""
    prompts = load_distillation_prompts(args.prompts_jsonl)
    tok = tokenizer if tokenizer is not None else resolve_tokenizer(args.tokenizer)
    renderer = get_renderer(args.renderer, tok)
    cfg = DistillationConfig(
        learning_rate=args.lr,
        min_learning_rate=args.min_lr,
        warmup_steps=args.warmup_steps,
        num_steps=args.steps,
        batch_size=args.batch_size,
        group_size=args.group_size,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        kl_penalty_coef=args.kl_penalty_coef,
        advantage_clip=args.advantage_clip,
        save_every=args.save_every,
        publish_every=args.publish_every,
        log_dir=args.output_dir,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        run_name=args.run_name,
        seed=args.seed,
    )

    if student_training_client is not None and teacher_sampling_client is not None:
        return run_on_policy_distillation_loop(
            student_training_client,
            teacher_sampling_client,
            prompts,
            renderer,
            cfg,
        )

    with open_service_client(args, tokenizer=tok) as service_client:
        owns_student = student_training_client is None
        student = (
            student_training_client
            if student_training_client is not None
            else create_training_client_from_args(service_client, args)
        )
        owns_teacher = teacher_sampling_client is None
        if teacher_sampling_client is not None:
            teacher = teacher_sampling_client
        else:
            teacher_model = args.teacher_model or args.base_model
            if args.teacher_weights_uri:
                teacher = service_client.create_sampling_client(
                    model_path=args.teacher_weights_uri,
                    base_model=teacher_model,
                )
            else:
                teacher = service_client.create_sampling_client(base_model=teacher_model)
        try:
            return run_on_policy_distillation_loop(
                student,
                teacher,
                prompts,
                renderer,
                cfg,
            )
        finally:
            if owns_teacher and hasattr(teacher, "close") and callable(teacher.close):
                teacher.close()
            if owns_student and hasattr(student, "close") and callable(student.close):
                student.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    metrics = run_recipe(args)
    summary = {
        "recipe": "distill_basic",
        "steps": len(metrics),
        "final_mean_reverse_kl": metrics[-1].mean_reverse_kl if metrics else None,
    }
    print(json.dumps(summary, sort_keys=True), file=sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
