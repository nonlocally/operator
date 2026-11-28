# Verifiable Math RewardServer Example

Pure-stdlib GSM8K and MATH-500 style reward server built on `nlop.RewardServer`.

## Features

- Strips `<think>...</think>` and Inkling thinking traces fail-closed (truncated thinking yields `0.0` with `status="no_answer"`).
- Extracts answers from balanced `\boxed{...}` / `\fbox{...}`, GSM8K `#### <answer>`, or short single-line responses.
- Verifies mathematical equivalence safely using LaTeX normalization, bounded AST parsing (zero `eval()`), exact `Fraction` arithmetic, `math.isclose`, and univariate algebraic probe checks.
- Enforces positive and negative per-batch `ControlProbe` self-checks and `abort_never_zero` (`503` on missing/invalid ground truth).

## Quickstart

Run the built-in self-test (either invocation works identically):

```bash
python -m examples.math_verifiable.reward_server --self-test
python examples/math_verifiable/reward_server.py --self-test
```

Start the loopback HTTP server:

```bash
python -m examples.math_verifiable.reward_server --host 127.0.0.1 --port 8788
```

Query `/health` and `/score`:

```bash
curl -s http://127.0.0.1:8788/health
curl -s -X POST http://127.0.0.1:8788/score \
  -H 'Content-Type: application/json' \
  -d '{"task_id":"math_03","candidates":[{"candidate_id":"c1","completion":"$\\boxed{0.75}$"}]}'
```
