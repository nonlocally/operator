# Operator Cookbook (`nlop.cookbook`)

`nlop.cookbook` is a lightweight, pure-stdlib post-training library and recipe suite built directly on `nlop.service` (`TrainingClient` / `SamplingClient`), `nlop.model_families`, and `nlop.rewards`. Every recipe runs identically against:

- `nlop-service --engine reference` (pure-Python CPU smoke testing, zero ML dependencies),
- `nlop-service --engine torch` (local 1–2 GPU PyTorch/PEFT/R3/vLLM training), or
- a remote Propagator GPU session via `PropagatorSessionTransport`.

> [!NOTE]
> **Module packaging layout:** The `nlop.cookbook` package (renderers, environments, training loops, and CLI recipes) is delivered in sibling PR #17, and `nlop.propagator` (`PropagatorSessionTransport`, `PropagatorRewardBackend`) is delivered in sibling PR #15; both build directly on `nlop.service` (`nlop-service --engine reference|torch`).

---

## Core Building Blocks

### 1. Renderers & `TrainOnWhat` (`nlop.cookbook.renderers`)

Renderers convert structured multi-turn conversations (`Message`) into exact model token sequences, generation prompts, stop conditions, and per-token loss weights without prompt/completion boundary drift.

```python
from nlop.cookbook.renderers import (
    ByteLevelReferenceTokenizer,
    Message,
    TrainOnWhat,
    get_renderer,
)

tok = ByteLevelReferenceTokenizer()
renderer = get_renderer("qwen3_5", tokenizer=tok)

messages = [
    Message(role="system", content="You are a careful problem solver."),
    Message(role="user", content="Compute 17 * 23."),
    Message(role="assistant", thinking="17*20=340, 17*3=51, sum=391.", content="391"),
]

# Generation prompt for rollouts
prompt_tokens = renderer.build_generation_prompt(messages[:-1])

# Supervised token sequence + exact per-token weights
tokens, weights = renderer.build_supervised_example(
    messages,
    train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE,
)

# Parse raw generated tokens back into a structured Message (with thinking separation)
parsed = renderer.parse_response(generated_tokens)
```

#### `TrainOnWhat` Masking Modes

| Mode | Tokens Receiving Loss (`weight = 1.0`) | Typical Use Case |
|---|---|---|
| `TrainOnWhat.LAST_ASSISTANT_MESSAGE` | Only the final assistant turn (including thinking trace when enabled) | Single-turn SFT/RFT and multi-turn final-answer supervision |
| `TrainOnWhat.ALL_ASSISTANT_MESSAGES` | Every assistant turn across a multi-turn trajectory | Multi-turn tool-use and iterative refinement SFT |
| `TrainOnWhat.ALL_TOKENS` | All tokens in the rendered conversation | Full-document continual pretraining / packing |
| `TrainOnWhat.ALL_USER_AND_SYSTEM_MESSAGES` | System and user turns only | Diagnostic / prompt modeling ablations |

Built-in renderers delegate directly to `nlop.model_families` and `nlop.inkling`, supporting Qwen3.5/3.6/3.8 (`<think>...</think>` ChatML), GLM-5.3, Inkling-2 wire format, and generic HuggingFace chat templates.

---

### 2. Environments, Trajectories, & Verifiable Reward Groups (`nlop.cookbook.env`)

Online RL separates environment interaction from optimization through three small protocols:

- **`Env`:** Single episode with `initial_observation() -> (ModelInput, stop_token_ids)` and `step(action_tokens) -> StepResult(reward, episode_done, next_observation, next_stop_condition, metrics)`.
- **`EnvGroupBuilder`:** Produces a group of `G` rollouts sharing one prompt (`make_envs() -> Sequence[Env]`) and computes group rewards (`compute_group_rewards(trajectories) -> Sequence[tuple[float, dict[str, float]]]`).
- **`RLDataset`:** Supplies batches of `EnvGroupBuilder`s (`get_batch(index)`, `__len__()`).

#### Bridging Any `RewardBackend` (`RewardBackendGroupBuilder`)

`RewardBackendGroupBuilder` wraps **any** `nlop.rewards.protocol.RewardBackend`—whether `InProcessRewardBackend`, `RewardHTTPClient`, or `PropagatorRewardBackend`—into an `EnvGroupBuilder`:

```python
from nlop.cookbook.env import RewardBackendGroupBuilder
from nlop.rewards import RewardHTTPClient

backend = RewardHTTPClient("http://127.0.0.1:8788")
group_builder = RewardBackendGroupBuilder(
    task_id="math-001",
    prompt_tokens=prompt_tokens,
    stop_token_ids=renderer.get_stop_token_ids(),
    group_size=4,
    reward_backend=backend,
    parser=renderer.parse_response,
    metadata={"expected": "391"},
)
```

> [!IMPORTANT]
> `RewardBackendGroupBuilder` strictly preserves `abort_never_zero` semantics: if the underlying `RewardBackend` raises `RewardMeasurementFault` or `RewardSourceError` (e.g. a sandbox OOM, container crash, or failed `ControlProbe`), the fault propagates directly to `run_rl_loop` and is **never** silently converted into a `0.0` reward.

---

## Training Loops

### Supervised Fine-Tuning (`nlop.cookbook.supervised`)

`run_supervised_loop(training_client, dataset, renderer, config, eval_dataset=None)` executes:
1. Mini-batch construction with `renderer.build_supervised_example(..., train_on_what=...)` -> `Datum`s (`target_tokens`, `weights`).
2. Pipelined `training_client.forward_backward(batch, "cross_entropy")` + `training_client.optim_step(AdamParams(learning_rate=cosine_lr_schedule(...)))`.
3. Periodic held-out evaluation via `training_client.forward(eval_batch, "cross_entropy")`.
4. Atomic zero-pickle `save_state()` and `save_weights_for_sampler()` snapshots + JSONL metrics logging (and opt-in W&B logging).

### Online RL (`nlop.cookbook.rl_loop`)

`run_rl_loop(training_client, dataset, config)` executes synchronous on-policy / near-on-policy grouped RL:
1. Publishes current weights via `sampler = training_client.save_weights_and_get_sampling_client()`.
2. Runs concurrent group rollouts via `sampler.sample(..., logprobs=True, return_routed_experts=(r3_mode == "replay"))`.
3. Scores every group via `group_builder.compute_group_rewards(trajectories)` with bounded fault handling (`max_consecutive_faults`, never silent `0.0`).
4. Computes group advantages via `compute_group_advantages(rewards, mode="dr_grpo" | "group_std")` (zero-variance groups automatically skipped for PG while preserving K3 KL when configured).
5. Converts trajectories into RL `Datum`s (`target_tokens`, `logprobs`, `advantages`, `weights`, optional `routed_experts`) via `trajectories_to_datums(...)`.
6. Calls `training_client.forward_backward(datums, loss_fn=config.loss_fn, loss_fn_config=...)` supporting `"dr_grpo"`, `"ppo"`, `"cispo"`, and `"importance_sampling"`, followed by `training_client.optim_step(...)`.

### Preference & Distillation Loops (`nlop.cookbook.preference`)

- **`run_dpo_loop` (`DPOConfig`):** Computes frozen reference logprobs for chosen and rejected completions using `ref_sampler.compute_logprobs(...)`, packages interleaved chosen/rejected `Datum` pairs with `ref_logprobs`, and updates via `forward_backward(..., "dpo", {"beta": config.beta})` + `optim_step(...)`.
- **`run_on_policy_distillation_loop` (`DistillationConfig`):** Samples completions on-policy from the student `SamplingClient`, scores those exact token sequences under a teacher `SamplingClient.compute_logprobs(...)`, forms token-level reverse-KL advantages `A_t = teacher_lp_t - student_lp_t`, and updates the student via `forward_backward(..., "importance_sampling")` + `optim_step(...)`.

---

## Built-In Recipes (`nlop.cookbook.recipes`)

All recipes expose pure-stdlib `--help` CLIs and accept either a local service endpoint (`--uds-path` / `--service-url`) or a Propagator session.

| Recipe Module | Objective | Description |
|---|---|---|
| `nlop.cookbook.recipes.sl_basic` | `cross_entropy` | Supervised LoRA fine-tuning from JSONL or built-in synthetic data |
| `nlop.cookbook.recipes.rl_math` | `dr_grpo` / `ppo` / `cispo` / `importance_sampling` | Verifiable math RL using `examples.math_verifiable` via `RewardBackendGroupBuilder` |
| `nlop.cookbook.recipes.rl_code` | `dr_grpo` / `ppo` / `cispo` | Sandboxed Python code RL using `examples.code_sandbox` |
| `nlop.cookbook.recipes.rl_verifier` | `dr_grpo` / `ppo` / `cispo` | Generic remote-verifier RL parameterized by `--reward-url` OR `--propagator-image` + `--verifier-cmd` |
| `nlop.cookbook.recipes.dpo_basic` | `dpo` | Direct Preference Optimization from chosen/rejected JSONL pairs |
| `nlop.cookbook.recipes.distill_basic` | `importance_sampling` | On-policy student-to-teacher reverse-KL distillation |

---

## Quickstart Examples

### 1. Zero-GPU Smoke Test (`--engine reference`)

Verify the full SDK, UDS transport, renderer, and recipe loop on any CPU machine:

```bash
# Terminal 1: launch pure-stdlib CPU reference service
nlop-service --uds-path /tmp/nlop-cookbook/service.sock --checkpoint-dir /tmp/nlop-cookbook/ckpts --engine reference

# Terminal 2: run supervised fine-tuning recipe on built-in synthetic data
python -m nlop.cookbook.recipes.sl_basic \
  --uds-path /tmp/nlop-cookbook/service.sock \
  --steps 10 --learning-rate 1e-3 --lora-rank 8
```

### 2. Local GPU Training (`--engine torch`)

```bash
# Terminal 1 (GPU): start PyTorch LoRA service
nlop-service --uds-path /run/nlprop/service.sock --checkpoint-dir runs/ckpts --engine torch

# Terminal 2: run verifiable math RL with Dr. GRPO
python -m nlop.cookbook.recipes.rl_math \
  --uds-path /run/nlprop/service.sock \
  --base-model Qwen/Qwen2.5-0.5B-Instruct \
  --loss-fn dr_grpo --group-size 4 --steps 20 --learning-rate 5e-5
```

### 3. Sandboxed Code RL (`rl_code`) & Generic Container Verifier RL (`rl_verifier`)

```bash
# Sandboxed code RL against examples/code_sandbox
python -m nlop.cookbook.recipes.rl_code \
  --uds-path /run/nlprop/service.sock \
  --base-model Qwen/Qwen2.5-0.5B-Instruct \
  --loss-fn cispo --group-size 4 --steps 20

# Generic containerized verifier RL via Propagator (--network=none sandbox + ControlProbes)
python -m nlop.cookbook.recipes.rl_verifier \
  --uds-path /run/nlprop/service.sock \
  --base-model Qwen/Qwen2.5-0.5B-Instruct \
  --propagator-image python-sci-cpu \
  --verifier-cmd "python /input/verify.py" \
  --loss-fn dr_grpo --group-size 4 --steps 20
```

### 4. DPO & On-Policy Distillation

```bash
# Direct Preference Optimization
python -m nlop.cookbook.recipes.dpo_basic \
  --uds-path /run/nlprop/service.sock \
  --base-model Qwen/Qwen2.5-0.5B-Instruct \
  --beta 0.1 --steps 20 --learning-rate 5e-5

# On-policy distillation from a stronger teacher sampler
python -m nlop.cookbook.recipes.distill_basic \
  --uds-path /run/nlprop/service.sock \
  --student-model Qwen/Qwen2.5-0.5B-Instruct \
  --teacher-model Qwen/Qwen2.5-3B-Instruct \
  --steps 20 --learning-rate 1e-4
```
