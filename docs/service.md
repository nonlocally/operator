# Operator Training & Sampling Service (`nlop-service`)

`nlop.service` turns `nonlocally-operator` (`nlop`) into a disaggregated, Tinker-compatible LoRA training and sampling service (`nlop-service-v1`). Your training script stays pure Python on a laptop or CPU orchestrator—owning data pipelines, renderers, LR schedules, reward evaluation, and RL loops—while `nlop-service --engine torch` executes real PyTorch/PEFT/R3/vLLM LoRA primitives inside a local GPU process or a Propagator GPU session container.

> [!NOTE]
> **Module packaging layout:** Core service types, server, transport, and `TorchLoRAEngine` live in `nlop.service`. Sibling integrations referenced in this guide live in companion packages `nlop.propagator` (PR #15: `PropagatorSessionTransport`, `PropagatorRewardBackend`, `MuxAdapterPublisher`, `GpuYieldGuard`, `nlop-submit`) and `nlop.cookbook` (PR #17: renderers, training loops, and post-training recipes).

---

## Architecture Overview

```mermaid
flowchart LR
    Client["Cookbook / User Script (CPU)\nServiceClient / TrainingClient / SamplingClient"]
    Transport["ServiceTransport\nHTTPServiceTransport (UDS/TCP)\nor PropagatorSessionTransport"]
    Prop["Propagator Control Plane\nmode=session Lease + /v1/sessions/{id}/rpc"]
    Srv["OperatorServiceServer (nlop-service-v1)\nLeaseFence + IdempotencyStore + UDS 0600"]
    Engine["TorchLoRAEngine (--engine torch)\nPyTorch + PEFT + CheckpointSafeR3"]
    VLLM["Optional Split-GPU vLLM Worker\nLoopback /v1/completions + LoRA hot-reload"]
    Ckpt["Verified Artifact Store\nZero-pickle .safetensors + manifest.json\n+ verified adapter-vllm/"]
    Mux["Serving Multiplexer\nMuxAdapterPublisher + GpuYieldGuard"]
    Rew["PropagatorRewardBackend\n--network=none Verifier Jobs + ControlProbes"]

    Client --> Transport
    Transport -->|"direct UDS/TCP"| Srv
    Transport -->|"remote session RPC"| Prop
    Prop -->|"UDS /run/nlprop/service.sock"| Srv
    Srv --> Engine
    Engine <-->|"loopback"| VLLM
    Engine --> Ckpt
    Ckpt -->|"publish_artifact / swap_lora"| Mux
    Client <-->|"score_batch (abort_never_zero)"| Rew
```

### Core Design Invariants

1. **Pure-stdlib control plane:** Importing `nlop`, `nlop.service`, `nlop.service.torch_engine`, `nlop.propagator`, or `nlop.cookbook` pulls in **only** Python 3.11+ standard library modules. `torch`, `transformers`, `peft`, `safetensors`, `vllm`, `numpy`, `PIL`, and `wandb` are strictly lazy-loaded inside GPU runtime methods.
2. **Zero-pickle checkpoints:** Both full training state (`save_state`) and sampler exports (`export_sampler_weights`) serialize exclusively as `.safetensors` + canonical finite JSON (`allow_nan=False`) + SHA-256 `manifest.json`. Zero `.pt` or `.pkl` files are ever created or loaded.
3. **Fail-closed integrity & fencing:** Every checkpoint load verifies path safety, rejects symlinks and extra files, and checks every file's SHA-256 digest **before** deserializing any tensor. Every mutating RPC enforces lease fencing and request idempotency.

---

## Client SDK (`ServiceClient`, `TrainingClient`, `SamplingClient`, `RestClient`)

The SDK mirrors Thinking Machines' Tinker primitives with both synchronous (`.result()`) and `asyncio` (`await future`) execution via `APIFuture[T]`:

```python
from nlop.service import (
    AdamParams,
    Datum,
    LoraConfig,
    ModelInput,
    SamplingParams,
    ServiceClient,
    TensorData,
)

# Connect over local Unix domain socket (or http://127.0.0.1:8080, or PropagatorSessionTransport)
client = ServiceClient(uds_path="/run/nlprop/service.sock")
caps = client.get_server_capabilities()

# 1. Create a LoRA training session
trainer = client.create_lora_training_client(
    base_model="Qwen/Qwen2.5-0.5B-Instruct",
    lora_config=LoraConfig(rank=16, alpha=32, dropout=0.0),
    model_family="auto",
    r3_mode="off",
)

# 2. Run pipelined forward_backward + dynamic AdamW optim_step
datum = Datum(
    model_input=ModelInput.from_ints([10, 20, 30, 40]),
    loss_fn_inputs={
        "target_tokens": TensorData(data=(20, 30, 40, 50), dtype="int64"),
        "weights": TensorData(data=(0.0, 0.0, 1.0, 1.0), dtype="float32"),
    },
)
fb_future = trainer.forward_backward([datum], loss_fn="cross_entropy")
opt_future = trainer.optim_step(AdamParams(learning_rate=1e-4, beta1=0.9, beta2=0.95))
fb_out = fb_future.result()
opt_out = opt_future.result()

# 3. Checkpoint full state (adapter + AdamW moments + RNG) as zero-pickle safetensors
ckpt_info = trainer.save_state("step-0001").result()

# 4. Snapshot sampler weights and generate completions
sampler = trainer.save_weights_and_get_sampling_client(name="policy-v1")
samples = sampler.sample(
    ModelInput.from_ints([10, 20]),
    num_samples=4,
    sampling_params=SamplingParams(max_tokens=64, temperature=1.0, seed=42),
).result()
ref_logprobs = sampler.compute_logprobs(ModelInput.from_ints([10, 20, 30, 40])).result()
```

`APIFuture[T]` also integrates directly with `asyncio`:

```python
fb_out = await trainer.forward_backward_async([datum], loss_fn="cross_entropy")
opt_out = await trainer.optim_step_async(AdamParams(learning_rate=5e-5))
```

`RestClient` provides read-only checkpoint discovery (`GET /v1/checkpoints`, `GET /v1/checkpoints/{checkpoint_id}`).

---

## Wire Protocol (`nlop-service-v1`)

All request and response bodies are UTF-8 JSON serialized with strict `allow_nan=False` (any `NaN`, `Infinity`, or `-Infinity` is rejected at both request and response boundaries).

### HTTP / UDS Route Table

| Method | Path | Mutating | Purpose |
|---|---|---:|---|
| `GET` | `/v1/health` (and `/healthz` UDS probe) | No | Liveness, drain state, and active lease status |
| `GET` | `/v1/capabilities` | No | Engine kind (`reference`/`torch`), supported losses, families, R3/CUDA capabilities |
| `POST` | `/v1/lease/fence` | Control | Revoke or advance server-side lease fencing token |
| `POST` | `/v1/models` | Yes | Allocate a LoRA training model slot (`create_model`) |
| `DELETE` | `/v1/models/{model_id}` | Yes | Close model and release VRAM (`close_model`) |
| `POST` | `/v1/models/{model_id}/forward` | No | Evaluation-only forward pass under `torch.no_grad()` |
| `POST` | `/v1/models/{model_id}/forward_backward` | Yes | Microbatched loss + transactional gradient accumulation |
| `POST` | `/v1/models/{model_id}/optim_step` | Yes | Dynamic-LR AdamW update, grad-norm clip, zero grads, increment `step` & `weight_version` |
| `POST` | `/v1/models/{model_id}/save_state` | Yes | Atomic zero-pickle `.safetensors` state checkpoint + SHA-256 manifest |
| `POST` | `/v1/models/{model_id}/load_state` | Yes | Pre-verified SHA-256 checkpoint restore (`load_optimizer=True\|False`) |
| `POST` | `/v1/models/{model_id}/save_weights_for_sampler` | Yes | Atomic HF + verified `adapter-vllm/` snapshot export |
| `POST` | `/v1/samplers` | Yes | Create colocated PyTorch or external loopback vLLM sampler |
| `DELETE` | `/v1/samplers/{sampler_id}` | Yes | Close sampler and release VRAM (`close_sampler`) |
| `POST` | `/v1/samplers/{sampler_id}/sample` | No | Generate `num_samples` completions with exact behavior logprobs & optional R3 routing |
| `POST` | `/v1/samplers/{sampler_id}/compute_logprobs` | No | Compute `[None, lp_1, ..., lp_{L-1}]` prompt logprobs under `torch.no_grad()` |
| `GET` | `/v1/checkpoints` | No | List verified state and sampler checkpoints |
| `GET` | `/v1/checkpoints/{checkpoint_id}` | No | Inspect checkpoint metadata and SHA-256 manifest |

### Standard Protocol Headers

| Header | Purpose |
|---|---|
| `X-Nlop-Lease-Id` | Active lease identifier checked against `LeaseFence` |
| `X-Nlop-Fencing-Token` | Monotonic fencing token preventing split-brain mutations after lease handoff/preemption |
| `X-Nlop-Idempotency-Key` | Per-operation UUID reused automatically by `HTTPServiceTransport` across transient retries |
| `Authorization` | `Bearer <token>` validated with `hmac.compare_digest` (required for non-loopback TCP; always redacted from logs/errors) |

### Large-Payload Spill (`blob://sha256:...`)

When tensors such as MoE `routed_experts` arrays or long rollout batches exceed the inline RPC threshold (default `1 MiB`), `PropagatorSessionTransport` automatically spills fields into content-addressed Propagator blobs (`blob://sha256:<64-hex>`) and substitutes compact `BlobRef` envelopes so control-plane JSON stays small and verifiable.

---

## Security: Lease Fencing, Idempotency, UDS Hardening, & Drain

### Lease Fencing (`409 LeaseFencedError`)

Every mutating endpoint validates `(X-Nlop-Lease-Id, X-Nlop-Fencing-Token)` against `LeaseFence` **twice**: once before acquiring the per-model execution lock and again immediately after acquiring it. If a lease is revoked via `POST /v1/lease/fence` or superseded by a higher fencing token, the server fails closed with HTTP `409` without mutating weights, optimizer state, step counters, or disk.

### Request Idempotency (`409 IdempotencyConflictError`)

Mutating calls are tracked in a bounded LRU `IdempotencyStore` keyed by `(route, X-Nlop-Idempotency-Key)` storing `(request_sha256, status_code, response_bytes)`:

- **Exact retry (same key + same `request_sha256`):** Returns the exact cached response without re-running `forward_backward`, `optim_step`, or `save_state`.
- **Conflicting reuse (same key + different `request_sha256`):** Fails closed with HTTP `409`.

### Unix Domain Socket & Network Hardening

When started with `--uds-path /run/nlprop/service.sock`:
- Parent directories are created with mode `0700` (symlinks refused).
- Before replacing an existing path, the server checks `stat.S_ISSOCK` and performs a non-blocking `connect()` probe. It unlinks the socket **only** on `ECONNREFUSED` (dead socket); a live listener causes fail-closed startup abort.
- The bound socket is created with `umask(0o177)` and `chmod 0600`.
- On shutdown, the socket file is removed only if `(st_dev, st_ino)` matches the socket created by this server instance.
- TCP mode defaults to loopback (`127.0.0.1`). Binding a non-loopback interface requires **both** `--allow-non-loopback` and a Bearer auth token of at least 16 characters passed via `--auth-token-env` (never on CLI argv).

### Graceful `SIGTERM` Drain

On `SIGTERM` (or `server.begin_drain()`), the server transitions to draining mode: new mutating requests fail fast with HTTP `503 ServiceUnavailableError`, while in-flight requests finish cleanly within `--drain-seconds` and health probes remain responsive.

---

## `TorchLoRAEngine` (`--engine torch`)

`src/nlop/service/torch_engine.py` implements `TorchLoRAEngine` for real GPU (and injected CPU) PyTorch LoRA execution.

### Supported Loss Functions

| `loss_fn` | Required `loss_fn_inputs` | Optional `loss_fn_inputs` / `loss_fn_config` | Behavior |
|---|---|---|---|
| `"cross_entropy"` | `target_tokens` | `weights` (or `mask`), `token_norm` | Weighted causal next-token NLL (supports `-100` ignore index & `logits_to_keep`) |
| `"importance_sampling"` | `target_tokens`, `logprobs`, `advantages` | `weights`, `learner_old_logprobs`, `ref_logprobs`, `tis_cap`, `kl_coef` | Policy gradient with IS ratio (used by on-policy distillation & REINFORCE/IS) |
| `"ppo"` | `target_tokens`, `logprobs`, `advantages` | `weights`, `learner_old_logprobs`, `ref_logprobs`, `clip_epsilon` / `clip_low_threshold` / `clip_high_threshold`, `tis_cap`, `tis_mode`, `kl_coef` | Clipped PPO/GRPO surrogate with optional TIS/MIS cross-engine correction |
| `"dr_grpo"` | `target_tokens`, `logprobs`, `advantages` | `weights`, `learner_old_logprobs`, `ref_logprobs`, `clip_epsilon`, `tis_cap`, `tis_mode`, `token_norm` (`fixed_budget` default), `max_tokens`, `batch_denom`, `kl_coef`, `temperature` | Exact Dr. GRPO + TIS + `T=1.0` Schulman K3 reference KL |
| `"cispo"` | `target_tokens`, `logprobs`, `advantages` | `weights`, `learner_old_logprobs`, `ref_logprobs`, `clip_low_threshold`, `clip_high_threshold`, `kl_coef` | Clipped IS-weight Policy Optimization (stop-gradient clipped IS ratio multiplying `log_prob`) |
| `"dpo"` | `target_tokens` (interleaved `[chosen, rejected, ...]`) | `weights`, `ref_logprobs` (or `logprobs`), `preference_sign`/`is_chosen`, `beta` (default `0.1`), `length_normalize` | Direct Preference Optimization (`softplus(-beta * (delta_policy - delta_ref))`), R3-safe |

### Runtime Safety Guarantees

- **Pre-tensor vocab bounds validation:** Every `forward`, `forward_backward`, `sample`, and `compute_logprobs` call validates all input, prompt, and target token IDs against `0 <= token_id < vocab_size` (allowing `-100` ignore targets) **before** allocating tensors so malformed client requests return HTTP 400 without risking a CUDA device-side assert.
- **Transactional gradient accumulation:** Before each `forward_backward` call, existing `param.grad` references are stashed and cleared so microbatches accumulate into clean staging buffers. If any datum yields a non-finite loss, overflowing importance ratio, R3 error, or non-finite gradient, the call rolls back to the exact pre-call accumulated gradients and raises without corrupting accumulated state.
- **MoE Rollout Routing Replay (`CheckpointSafeR3`):** When `r3_mode="replay"`, `TorchLoRAEngine` enforces `assert_zero_lora_dropout(model)`, replays `routed_experts` during forward and non-reentrant checkpointed backward (`set_phase("backward")`), and calls `verify_bwd_empty()` to fail closed on any stack drift.
- **Autograd-safe inference (`torch.no_grad()`):** `forward()`, `sample()`, and `compute_logprobs()` strictly use `torch.no_grad()` (never `torch.inference_mode()`).
- **Dynamic per-step transactional AdamW:** `optim_step()` snapshots trainable parameters and AdamW state before stepping, updates `lr`, `betas`, `eps`, and `weight_decay`, verifies finite gradients, clips gradient norms, checks post-step parameter and optimizer-state finiteness, and rolls back bit-identically (clearing grads and preserving `step` / `weight_version`) if any non-finite value occurs.
- **Shared-base colocated samplers & split-GPU vLLM workers:** Colocated samplers created from a training slot (`save_weights_and_get_sampling_client` / `create_sampler` for the same `base_model`) share the resident base model via reference-counted handles, storing only lightweight CPU LoRA snapshots and swapping adapter weights in-place under the model lock (restoring training weights in `try/finally`). For split-GPU rollouts, start the service with `--engine torch --vllm-url http://127.0.0.1:8000` (plus optional `--vllm-api-key-env` / `--allow-non-loopback-vllm`) or configure `TorchLoRAEngine(default_vllm_url=...)` / `create_sampler(..., vllm_url=...)`; the engine loads adapters via `/v1/load_lora_adapter`, requests `return_token_ids=True` on `/v1/completions`, verifies token/logprob alignment, and unloads adapters via `/v1/unload_lora_adapter` on `close_sampler()`.
- **Deterministic VRAM release:** `close_model()`, `close_sampler()`, and `shutdown()` clear R3 hooks, optimizer state, and parameter gradients and invoke `gc.collect()` + `torch.cuda.empty_cache()` inside `try/finally`.

---

## Zero-Pickle `.safetensors` Checkpoints & Verified `adapter-vllm/` Handoff

### State Checkpoint Layout (`save_state`)

`TorchLoRAEngine.save_state()` writes atomically into a private sibling staging directory and publishes with `rename_exclusive` (falling back to atomic `os.link` of `manifest.json` last):

```text
<checkpoint_dir>/
  adapter/
    adapter_model.safetensors   # LoRA A/B weights
    adapter_config.json         # PEFT LoRA configuration
  optimizer.safetensors         # AdamW step, exp_avg, exp_avg_sq tensors (ZERO pickle!)
  rng.json                      # Python random + base64-encoded Torch CPU/CUDA ByteTensor RNG
  state.json                    # Step, weight_version, parameter_spec, optimizer param_groups
  manifest.json                 # Schema, kind, and SHA-256 + byte length for every file above
```

There are **zero `.pt` or `.pkl` files** anywhere in the checkpoint. `load_state()` calls `verify_checkpoint_directory()` first: it rejects symlinks, path traversal, missing files, and unexpected extra files, reads every file once into memory (preventing TOCTOU swaps), verifies every SHA-256 digest using `hmac.compare_digest`, validates optimizer compatibility on a disposable CPU probe, and only then restores adapter weights, optimizer state, and RNG.

### Sampler Snapshot & Verified `adapter-vllm/` Export (`export_sampler_weights`)

`export_sampler_weights()` writes:

```text
<export_dir>/
  adapter/
    adapter_model.safetensors
    adapter_config.json
  adapter-vllm/                 # Included for registered HF model families
    adapter_model.safetensors   # Remapped (Inkling) or verified pass-through (Qwen/GLM)
    adapter_config.json
    remap_manifest.json         # Tensor payload SHA-256 & target module verification
  sampler_metadata.json
  manifest.json                 # SHA-256 covering every HF + vLLM file
```

For closed-loop serving updates, `nlop.propagator.MuxAdapterPublisher` verifies `remap_manifest.json` and `adapter_model.safetensors` SHA-256 digests before issuing `POST /admin/swap_lora`, paired with `GpuYieldGuard` to safely coordinate GPU VRAM yield and guaranteed `finally` release.

---

## Propagator P1 Session Lease, RPC Relay, & Container Image

### Curated `nlop-train` Image (`deploy/nlop-train.Dockerfile`)

Build a reproducible, non-root, digest-pinned GPU service image compatible with Propagator's `--read-only` rootfs (defaulting to CUDA 12.8 for Blackwell `sm_120` GPUs):

```bash
# CUDA 12.8 default (replace @sha256:<digest> with your pinned base digest)
docker build -f deploy/nlop-train.Dockerfile \
  --build-arg BASE_IMAGE=pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime@sha256:<digest> \
  -t nlop-train:cu128 .

# CUDA 12.4 override
docker build -f deploy/nlop-train.Dockerfile \
  --build-arg BASE_IMAGE=pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime@sha256:<digest> \
  -t nlop-train:cu124 .
```

The image runs as non-root user `nlop` (`UID/GID 10001`), pre-creates Propagator's writable mountpoints (`/workspace`, `/workspace/checkpoints`, `/output`, `/run/nlprop` at mode `0700`), redirects ML caches to `/tmp` (`XDG_CACHE_HOME=/tmp/.cache`, `HF_HOME=/tmp/hf`, `TORCH_HOME=/tmp/torch`, `TRITON_CACHE_DIR=/tmp/triton`), installs `nonlocally-operator[train]`, and avoids a hard `ENTRYPOINT` so Propagator can invoke either the default session server or batch workflows (`nlop-sft`, `nlop-rl`, `nlop-node-grpo`):

```text
CMD ["nlop-service", "--uds-path", "/run/nlprop/service.sock", "--checkpoint-dir", "/workspace/checkpoints", "--engine", "torch"]
```

### Propagator P1 Session Lease & UDS Relay Contract

When running remotely on a Propagator GPU fleet (`podman-local`, `apple-container`, `slurm-batch`, or `cloud-run-job`), `PropagatorSessionTransport` manages a `mode="session"` job lease:

1. **Session allocation:** Submits a `mode="session"` spec referencing `image="nlop-train"`, GPU resources, `required_ro_caches`, `walltime_s`, `idle_timeout_s`, and `drain_s`, and waits until Propagator reports `(session_id, lease_id, fencing_token)`.
2. **In-container UDS endpoints:** Inside the container, `nlop-service` listens on `/run/nlprop/service.sock` (`0600`), serving health probes (`GET /healthz` / `GET /v1/health`) and RPC dispatch (`POST /rpc` and `nlop-service-v1` `/v1/*` routes).
3. **Control-plane RPC relay:** The client sends requests through `POST /v1/sessions/{session_id}/rpc` carrying `X-Nlop-Lease-Id`, `X-Nlop-Fencing-Token`, and `X-Nlop-Idempotency-Key`. Large binary payloads spill transparently to `blob://sha256:...`.
4. **Mid-lease artifact publishing (`publish_artifact`):** Checkpoints produced by `save_state()` and `export_sampler_weights()` can be uploaded mid-lease via `POST /v1/leases/{lease_id}/artifacts`. Because every checkpoint contains strictly `.safetensors` + JSON (zero `.pt`/`.pkl`), both training states and sampler snapshots pass Propagator's `safetensors`-only artifact security gate.
5. **Credential & data-classification hygiene:** Propagator credentials are read exclusively from `NLPROP_API_KEY` or a `0600` key file (never CLI argv), sent only to same-origin control-plane URLs (cross-origin redirects blocked), and scrubbed from all logs/errors. `lab_private_nda` data is restricted to `lab-vetted` local backends and never uploaded to signed cloud blob URLs.

### Sandboxed Verifiable Rewards (`PropagatorRewardBackend`)

For online RL with untrusted code execution, theorem provers, or containerized physics/domain verifiers, `PropagatorRewardBackend` implements `nlop.rewards.protocol.RewardBackend`:

- Bundles candidate completions together with registered `ControlProbe`s into an isolated `--network=none` Propagator job on any configured verifier image (e.g. `python-sci-cpu`, `lean-verifier`).
- Writes strict `allow_nan=False` results to `/output/reward_result.json` with a pinned `evaluator_identity`.
- Enforces **`abort_never_zero`**: any Propagator infrastructure failure (`oom_killed`, `walltime_exceeded`, `lease_expired`, `gpu_fault`, `image_pull_failed`, `nonzero_exit`, failed `ControlProbe`, or `evaluator_identity` drift) raises `RewardMeasurementFault` / `RewardSourceError`—never silently returning `0.0` rewards.

### CLI Entrypoints

```bash
# Local CPU reference engine (zero ML deps; ideal for CI and protocol testing)
nlop-service --uds-path /tmp/nlop-dev/service.sock --engine reference

# Local GPU PyTorch engine (colocated shared-base sampling)
nlop-service --uds-path /run/nlprop/service.sock --checkpoint-dir runs/ckpts --engine torch

# Local GPU PyTorch engine with split-GPU loopback vLLM rollout worker
nlop-service --uds-path /run/nlprop/service.sock --checkpoint-dir runs/ckpts \
  --engine torch --vllm-url http://127.0.0.1:8000 --vllm-api-key-env VLLM_API_KEY

# Submit batch workflows or inspect Propagator fleet capabilities (provided by nlop.propagator, PR #15)
nlop-submit fleet
nlop-submit workflow sft_lora --image nlop-train --data-dir ./dataset
```
