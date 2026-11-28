# `RewardServer` SDK (`nlop-reward-v1`) & Isolation Examples

`nlop.rewards` decouples verifiable reward measurement from GPU training behind an explicit, fail-closed JSON protocol (`nlop-reward-v1`). Infrastructure failures, missing reference data, non-finite outputs, or failed sanity controls never become silent `0.0` rewards.

---

## 1. Protocol (`nlop-reward-v1`) & Fail-Closed Guarantees (`nlop.rewards.protocol`)

- **Fault Policy (`FAULT_POLICY_ABORT_NEVER_ZERO = "abort_never_zero"`)**:
  - Model errors (wrong answer, syntax error, runtime exception, assertion failure, rejected AST, truncated thinking) return HTTP `200` with `reward=0.0`, `passed=False`, `attribution="model"`.
  - Evaluator/infrastructure faults (`RewardMeasurementFault`, non-finite rewards, non-`model` attribution, unhandled scorer exceptions, failed `ControlProbe`s) return **HTTP `503`** with zero synthesized rewards.
  - Malformed requests return **`400`** (`411` missing `Content-Length`, `413` exceeding `max_request_bytes` = 4 MiB).
  - Evaluator identity drift returns **`500`** (`RewardSourceError`).
- **Strict JSON**: `parse_strict_json` and `dump_strict_json` set `allow_nan=False`, rejecting `NaN`, `Infinity`, and `-Infinity` on both request and response boundaries.
- **Provenance & Digests**: `canonical_digest` and `request_digest` bind request inputs to the server's deterministic 64-hex SHA-256 `evaluator_identity`.
- **Per-Batch `ControlProbe` Self-Checks**: Every `POST /score` call runs all registered positive and negative `ControlProbe`s (`ControlProbeSpec`) before returning candidate results; if any probe fails its `expect_passed`, `expected_status`, `min_reward`, `max_reward`, `exact_reward`, `expected_attribution`, or custom `check`, the entire batch fails closed with HTTP `503`.

---

## 2. `RewardServer`, Clients, & Security (`server.py` & `client.py`)

`src/nlop/rewards/server.py` (1022 lines total covering `_RewardService`, HTTP/spool transports, CLI, and the ~107-line `RewardServer` public facade class) exposes:

- **HTTP Endpoints**:
  - `GET /health` -> `200` `{status, evaluator_identity, fault_policy, controls_count}`
  - `POST /score` and `POST /v1/score` -> `200` `{provenance: {evaluator_identity, ...}, results: [{candidate_id, reward, passed, status, attribution, metrics, error}], controls_passed}`
  - Status codes: `200`, `400` (bad JSON/request), `401` (invalid/missing Bearer token), `404` (unknown path), `405` (non-`GET`/`POST`), `411` (missing `Content-Length`), `413` (oversized payload), `500` (identity drift), `503` (measurement or control fault).
- **Loopback-First Security**: Binding or connecting to a non-loopback host (`host` outside `127.0.0.1`, `localhost`, `::1`) requires **both** `allow_non_loopback=True` (`--allow-non-loopback`) **and** a Bearer `auth_token` of length `>= 16` (`MIN_NON_LOOPBACK_TOKEN_LEN`).
- **Backends (`nlop.rewards.client`)**:
  - `RewardHTTPClient` (`RewardClientConfig`): pins `expected_evaluator_identity` across calls.
  - `SpoolRewardBackend`: atomic directory spool transport (`--mode spool --spool-dir ...`) for environments without HTTP sockets.
  - `InProcessRewardBackend`: zero-socket in-process adapter for unit tests.
- **Generic Trainer Contract**: All three RL trainers (`nlop-rl`, `nlop-rl-vllm`, `nlop-node-grpo`) consume `RewardBatchResult` (`reward: float` plus arbitrary `metrics: dict[str, float]`; `nlop-rl-vllm` and `nlop-node-grpo` aggregate numeric `metrics` in `_collect_valid_step_items`, while `nlop-rl` records `reward_response` in rollout records). `--on-control-fault abort|exclude` (default `abort`, paired with `--max-consecutive-control-faults`, default `2`) applies specifically to `nlop-rl-vllm` and `nlop-node-grpo`; `nlop-rl` does not accept `--on-control-fault` and always aborts fail-closed on any reward or control fault.

---

## 3. Writing a Custom `RewardServer`

Wrap any scorer callable `(RewardCandidate) -> RewardCandidateResult` (or batch scorer) with `ControlProbe`s in ~10 lines:

```python
from nlop import ControlProbe, RewardCandidate, RewardCandidateResult, RewardServer


def score_candidate(candidate: RewardCandidate) -> RewardCandidateResult:
    ok = candidate.completion.strip() == "42"
    return RewardCandidateResult(
        candidate_id=candidate.candidate_id,
        reward=1.0 if ok else 0.0,
        passed=ok,
        status="ok" if ok else "wrong_answer",
        metrics={"exact_match": 1.0 if ok else 0.0},
    )


controls = (
    ControlProbe(name="pos", completion="42", expect_passed=True, exact_reward=1.0),
    ControlProbe(name="neg", completion="41", expect_passed=False, exact_reward=0.0),
)

with RewardServer(score_candidate, controls=controls, host="127.0.0.1", port=8787) as server:
    server.serve()
```

Or launch any Python `module:attr` scorer directly via CLI:

```bash
nlop-reward-server --scorer my_pkg.rewards:score_fn --controls my_pkg.rewards:PROBES --host 127.0.0.1 --port 8787
```

---

## 4. Runnable Reference Examples

### Verifiable Math (`examples/math_verifiable/`)

- **Scorer & Probes**: `MathScorer` + 4 `MATH_CONTROL_PROBES` (`positive_boxed_fraction`, `positive_gsm8k`, `negative_wrong_answer`, `negative_truncated_thinking`).
- **Verification**: Strips `<think>...</think>` and Inkling traces fail-closed, extracts balanced `\boxed{...}` / `#### <ans>`, and checks symbolic equivalence via LaTeX normalization, bounded AST parsing (zero `eval()`), exact `Fraction`, `math.isclose`, and univariate probes. Missing/invalid task ground truth raises `RewardMeasurementFault("reference")` (HTTP `503`).
- **Run**:

```bash
python -m examples.math_verifiable.reward_server --self-test
python -m examples.math_verifiable.reward_server --host 127.0.0.1 --port 8788
```

See [`examples/math_verifiable/README.md`](../examples/math_verifiable/README.md) for `curl` examples.

### Isolated Code Sandbox (`examples/code_sandbox/`)

- **Scorer & Probes**: `CodeSandboxScorer` + 3 `CODE_CONTROL_PROBES` (`ground_truth`, `runtime_error`, `impure_source`).
- **Isolation Boundary**:
  1. Pre-execution AST gate blocks forbidden imports (`os`, `subprocess`, `socket`, `ctypes`, `importlib`, `sys`, `pathlib`, etc.), relative imports, `eval`/`exec`/`open`/`__import__`, and dunder attribute escapes as `status="source_rejected"`, `reward=0.0`, `attribution="model"`.
  2. Executes accepted code inside `sys.executable -I` in a fresh `TemporaryDirectory` with scrubbed env, `start_new_session=True`, process-group `SIGKILL` timeout, and `RLIMIT_CPU`/`FSIZE`/`NOFILE`/`CORE`/`AS`, plus optional `--container-cmd` wrapping.
  3. Writes `__started.json` before executing candidate code; failures before `__started.json`, corrupt `__result.json`, or missing unit tests raise `SandboxInfraFault` -> `RewardMeasurementFault` (HTTP `503`, never `0.0`).
- **Run**:

```bash
python -m examples.code_sandbox.reward_server --self-test
python -m examples.code_sandbox.reward_server --host 127.0.0.1 --port 8789 --timeout 5.0 --memory-mb 512
```

Supports `--spool-dir`, `--container-cmd`, `--auth-token`, and `--allow-non-loopback`. See [`examples/code_sandbox/README.md`](../examples/code_sandbox/README.md) for full options and `curl` examples.
