# Exact-Parity MoE RL (`CheckpointSafeR3`, Dr. GRPO, TIS, & 1–2 GPU Trainers)

Online RL across decoupled rollout (`vllm` / `vllm-rs`) and learner (HF / FSDP2) engines fails silently when prompt tokenization diverges, MoE routers flip discrete expert assignments between rollout and learner replay, or importance ratios explode. `nlop.rl_lora` and `nlop.sft_lora` enforce exact alignment, differentiable routing replay, and fail-closed parity gates.

---

## 1. Cross-Engine Alignment & Adapter Export

1. **Prompt Token Alignment (`verify_prompt_token_alignment`)**: Compares the exact prompt token IDs consumed by `vllm` against the HF tokenizer/processor prompt IDs prior to computing learner logprobs, failing closed on any token or vision-pad mismatch.
2. **LoRA Target Mapping (`VLLM_PACKED_MODULES_MAPPING`)**: `remap_lora_key_hf_to_vllm`, `remap_lora_key_vllm_to_hf`, `infer_vllm_target_modules`, and `remap_adapter_dir_hf_to_vllm` translate HF LoRA keys (including packed `qkv_proj` / `gate_up_proj` projections) to vLLM's expected adapter layout.
3. **IEEE-754 RNE BF16 Export**: `export_vllm_adapter` and `verify_vllm_adapter_export` verify zero vision keys, exact tensor counts, and payload SHA-256 hashes (`remap_manifest.json`) before every rollout hot-reload.

---

## 2. `CheckpointSafeR3` (`nlop.rl_lora.r3`)

`CheckpointSafeR3` hooks MoE top-$k$ router modules (`DEFAULT_ROUTER_CLASS_NAMES`: `Inkling2LoopTopKRouter`, `Inkling2TopKRouter`, `Qwen3_5MoeTopKRouter`, `Glm5NextTextTopkRouter`, `Glm5NextTopkRouter`, or custom `router_predicate`) to record discrete expert indices during rollout and replay them deterministically with differentiable weights during learner logprob computation.

### Core Invariants

- **Unified Scoring (`VALID_SCORING_FUNCS = ("sigmoid", "softmax")`)**: Recomputes differentiable gating weights in FP32 (`torch.softmax` or `torch.sigmoid`), gathers `rec_idx`, optionally normalizes top-$k$ probabilities (`norm_topk_prob`), and applies `routed_scaling_factor`.
- **Non-Reentrant Activation Checkpointing (`use_reentrant=False`)**: Looped MoE models visit core layers multiple times per forward pass (e.g., `0 -> 1 -> 2` on 3× looped `Inkling-2-Mini`), whereas backward activation recomputation runs in reverse order (`2 -> 1 -> 0`). `CheckpointSafeR3` maintains per-router LIFO `bwd_stack` queues controlled by `set_phase("forward")` and `set_phase("backward")`, and `verify_bwd_empty()` fails closed if backward recomputation underflows or leaves undrained visits.
- **Zero LoRA Dropout**: `assert_zero_lora_dropout(model)` requires `lora_dropout == 0.0` on all adapters before enabling `model.train()` with gradient checkpointing.
- **>`256` Experts (`uint8` vs `uint16` Codecs)**: `vllm_backend.py` encodes/decodes `.npy` routed-expert captures (`encode_npy_bytes_u8`, `encode_npy_bytes_u16`, `decode_npy_bytes`, `decode_routed_experts_b64`, `validate_routed_experts_shape`) and converts bijectively between flat vLLM `(tokens, num_layer_visits, top_k)` captures and `(router_idx, visit_idx)` HF snapshots via `vllm_routed_experts_to_r3_snapshot` / `r3_snapshot_to_vllm_routed_experts`. Models with `>256` experts (e.g., `GLM-5.3-Flash` 288E, `Inkling-2-Small` 384E) use `uint16`.

---

## 3. Dr. GRPO, TIS/MIS, & Fail-Closed Parity Gate (`loss.py`, `vllm_train.py`, & `vllm_backend.py`)

### Dr. GRPO & Group-Normalized Advantages

- **`nlop.rl_lora.loss.normalized_advantages(rewards)`** (used by 1-GPU `nlop-rl`): Computes population-std-normalized group advantages `(r - group_mean) / std` (with magnitude scaling before centering to prevent overflow), returning `(zeros, False)` when `scale == 0`, `std == 0`, or `scale * std <= 1e-12`.
- **`nlop.rl_lora.vllm_train.compute_group_advantages(rewards, mode="dr_grpo", ...)`** (used by `nlop-rl-vllm` and `nlop-node-grpo`): Returns `(advantages, has_signal, population_std)` and skips degenerate groups (`([0.0] * n, False, std)`) when `std <= skip_std_tol` (default `1e-6`). Default `mode="dr_grpo"` computes unscaled Dr. GRPO advantages `r - group_mean` without std division; `mode="group_std"` computes `clip((r - group_mean) / max(std, std_floor), -adv_clip, adv_clip)` (defaults `std_floor=0.01`, `adv_clip=3.0`).
- **Fixed Horizon Scaling & `T = 1.0` Reference KL**: `vllm_train.py` and `fsdp_grpo.py` normalize token losses by `1 / max_tokens` and fixed `B * G` group denominator (`--advantage-norm dr_grpo`), avoiding length bias, with `T = 1.0` Schulman K3 reference KL (`kl_ref_k3`) against the frozen initial adapter (`disable_adapter()` on single-GPU HF or `RefAdapterSwapper` on FSDP2).

### Off-Policy Correction & `OffPolicyCorrectionConfig`

`RolloutSamplingContract` enforces `skip_special_tokens=False` unconditionally, defaults to `logprobs_mode="raw_logprobs"` (valid when `is_neutral_sampler()` holds: `temperature=1.0`, `top_p=1.0`, `top_k in (-1, 0)`, `repetition_penalty=1.0`), and requires `logprobs_mode="processed_logprobs"` whenever sampling is non-neutral (`require_exact_behavior_logprobs=True`), while `build_vllm_server_command`, `VLLMGRPOEngine`, and `build_vllm_serve_command` all default `--logprobs-mode` to `"processed_logprobs"`. `cross_engine_parity_diagnostics` computes `mean_abs_error`, `max_abs_error`, `p95_abs_error`, `k3_kl`, and `tis_clipped_fraction` ($\rho = \exp(\text{learner\_old} - \text{behavior})$).

`tis_clipped_policy_loss` (verified against `tis_clipped_policy_loss_reference`) supports `tis_clipped_pg` ($\min(\rho, C)$) and `mis_clipped_pg` ($\text{clip}(\rho, 1/C, C)$) and reduces identically to `clipped_policy_loss` when `behavior_logprobs == learner_old_logprobs`.

Note the distinction between dataclass defaults and `nlop-rl-vllm` CLI defaults:

| Threshold Field | `OffPolicyCorrectionConfig` Dataclass Default (`vllm_backend.py`) | `nlop-rl-vllm` CLI Default (`vllm_train.py`) |
|---|---:|---:|
| `max_mean_abs_logprob_diff` / `--max-mean-abs-err` | `0.25` | `0.20` |
| `max_seq_abs_logprob_diff` / `--max-seq-abs-err` | `5.0` | `20.0` |
| `max_k3_kl` / `--max-k3-kl` | `0.15` | `0.10` |
| `max_clipped_fraction` / `--max-tis-clipped-frac` | `0.25` | `0.15` |
| `tis_cap` / `--tis-cap` | `2.0` | `2.0` |

When `--parity-gate fail` is active and any threshold is exceeded, the trainer refuses to run `optimizer.step()`.

---

## 4. 1–2 GPU Trainer Workflows & Step-Boundary Checkpoints

- **`nlop-sft` (`nlop.sft_lora.train`)**: 1-GPU multi-family SFT/RFT (`--model`, `--revision` required 40-hex commit SHA, `--run-name`, `--output-dir`). Uses completion-only `logits_to_keep` cross-entropy (`-100` prompt masking), verifies same-process adapter reload parity (`rtol=1e-5, atol=1e-5`), and optionally exports `adapter-vllm/`.
- **`nlop-rl` (`nlop.rl_lora.train`)**: 1-GPU synchronous grouped policy-gradient trainer (`--model`, `--revision` required 40-hex SHA, `--run-name`, `--output-dir`, `--data-dir`). Records R3 routing during `generate()` and enforces strict on-policy parity (`--parity-max-error 0.1`, `--parity-mean-error 0.01`).
- **`nlop-rl-vllm` (`nlop.rl_lora.vllm_train`)**: 2-GPU split Online Dr. GRPO (`--model`/`--weights`, supports Hub `--revision` or local weights directory, `--output-dir`/`--out-dir`, `--data-dir`, `--vllm-url http://127.0.0.1:8017`). Communicates with `VLLMGRPOEngine` (`nlop.rl_lora.vllm_worker`: `GET /health`, `POST /generate`, `POST /probe`, `POST /shutdown`) and consumes any `RewardBackend` via `--reward-backend` (`"http"`, `"spool"`, `"in_process"`).
- **Atomic Step-Boundary Checkpoints (`nlop.rl_lora.checkpoint` & `nlop.rl_lora.vllm_train`)**:
  - `nlop.rl_lora.checkpoint` (`save_checkpoint`, `load_checkpoint`, `inspect_checkpoint`): schema `1`, kind `"nlop.peft-step-boundary"`, writes SHA-256-verified snapshots (`adapter/`, `optimizer.pt`, `rng.pt`, `rng.json`, `structure.json`, `state.json`, `identity.json`, `manifest.json`) atomically for exact `--resume` in `nlop-rl`.
  - `nlop.rl_lora.vllm_train` (`save_vllm_grpo_checkpoint`, `load_vllm_grpo_checkpoint`, `inspect_vllm_grpo_checkpoint`): schema `1`, kind `"nlop.online-grpo-step-boundary"`, writes SHA-256-verified snapshots (`adapter/`, `adapter_vllm/`, optional `ref_adapter/`, `optimizer.pt`, `scheduler.pt`, `rng.pt`, `rng.json`, `checkpoint_state.json`, `identity.json`, `manifest.json`) atomically via `rename_exclusive` for exact `--resume` in `nlop-rl-vllm`.
