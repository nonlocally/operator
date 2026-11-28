# Single-Node FSDP2, Packed-Expert Patches, & Split-Node GRPO

`nlop.node_lora` scales LoRA SFT/RFT (`nlop-node-sft`) and Online Dr. GRPO (`nlop-node-grpo`) to 100B–600B-class Mixture-of-Experts checkpoints on a single 4× or 8× GPU node using PyTorch FSDP2 (`fully_shard`), shard-grouped streaming weight loaders, native `torch._grouped_mm` quantized experts, and split-node `TP_inf + FSDP_train` execution with `vllm` / `vllm-rs`.

---

## 1. Topology & Family Scope

- **`node_sft_rft` (`nlop-node-sft`, `nlop.node_lora.fsdp_sft`)**: `DP = world_size` FSDP2 SFT / Thinking-RFT across 4 or 8 GPUs (`torchrun --standalone --nproc_per_node=8 -m nlop.node_lora.fsdp_sft`), using `compute_dp_token_loss_weight` and `plan_dp_waves` for global token-mean cross-entropy parity with zero-weight dummy padding when batches are uneven.
- **`node_online_grpo` (`nlop-node-grpo`, `nlop.node_lora.fsdp_grpo`)**: Split-node 8-GPU `TP_inf + FSDP_train` Online Dr. GRPO:
  - **`TP2+FSDP6`** (default `WORKFLOWS["node_online_grpo"]` launcher): 2 GPUs run `vllm` / `vllm-rs` (`--tensor-parallel-size 2`) and 6 GPUs run `torchrun --standalone --nproc_per_node=6 -m nlop.node_lora.fsdp_grpo`.
  - **`TP4+FSDP4`**: 4 GPUs run `vllm` / `vllm-rs` (`--tensor-parallel-size 4`) and 4 GPUs run `torchrun --standalone --nproc_per_node=4 -m nlop.node_lora.fsdp_grpo`.
- **Registered `NODE_LOADER_SPECS` Families**: `fsdp_loader.py` registers `glm5_next` (`GLM5_NEXT_NODE_LOADER`) and `inkling2` (`INKLING2_NODE_LOADER`). Other families (`qwen3_5`, `qwen3_5_moe`, `inkling2_loop`) target the 1–2 GPU `sft_lora` and `rl_lora` workflows.

---

## 2. Granular FSDP2 Wrapping, Streaming Loader, & `RefAdapterSwapper`

### `NodeModelLoaderSpec` Hooks (`nlop.node_lora.fsdp_loader`)

`NodeModelLoaderSpec` decouples FSDP2 lifecycle hooks per family:
- `select_lora_targets` (`select_glm5_lora_targets` in `fsdp_loader.py`, `select_inkling2_lora_targets` in `inkling2_patches.py`: language-only LoRA target selection; fails closed on any `vision`/`visual` leak)
- `pre_build_patch` (attention/KDA patch installed before meta/FSDP build)
- `post_cast_meta_patch` (installs quantized frozen expert modules before sharding)
- `post_peft_patch` (post-PEFT hooks such as chunked `lm_head`)
- `load_weights_into_fsdp2` (shard-grouped streaming loader directly into local DTensor shards)
- `export_vllm_adapter` & `verify_vllm_adapter`
- `recompute_non_persistent_buffers` (restores FP32 RoPE `inv_freq` / `original_inv_freq` buffers after streaming load)
- `use_chunked_lm_head` (`True` for large-vocabulary `inkling2`)

### Granular Sharding & Mixed-Precision Policy

`build_fsdp2_lora_model` shards submodules in strict bottom-up order with `MixedPrecisionPolicy(param_dtype=None, reduce_dtype=torch.float32)`:
1. **`fully_shard(layer.mlp, ..., reshard_after_forward=True)` BEFORE `fully_shard(layer, ..., reshard_after_forward=True)`** across all decoder layers, ensuring MoE expert parameters reshard immediately after each MLP block.
2. `fully_shard(block)` across vision blocks (when present).
3. `fully_shard(model)` on the root model.

Strict FP32 parameters/buffers (`e_score_correction_bias`, `conv1d`, `dt_bias`, `A_log`, hyper-connection bases/scales, and non-persistent RoPE buffers) are preserved in FP32 while remaining weights run in BF16.

### Shard-Grouped Streaming Loader & `RefAdapterSwapper`

- **`load_fp8_checkpoint_into_fsdp2`**: Opens one safetensors shard at a time, dequantizes FP8 weights + `scale_inv` directly on GPU (`dequantize_fp8_blockwise`), and slices tensors directly into each rank's `param.to_local()` via `compute_local_shape_and_global_offset`, keeping host RAM delta `< 2 GiB`.
- **`RefAdapterSwapper`**: Pre-slices frozen `--init-adapter` reference LoRA tensors into each rank's exact local shard in pinned CPU memory (`~38.1 MiB/rank` on `GLM-5.3-Flash` `r=16`) and exposes `with swapper.use_ref():` for `~7.5 ms` in-place swap and restore during `T = 1.0` KL reference passes without mutating FSDP2 or PEFT wrappers.
- **FSDP2 Reload Parity Rule (`torch.no_grad()`)**: `verify_fsdp2_adapter_reload_parity` (`fsdp_sft.py`) verifies saved/reloaded adapter logits (`rtol=1e-5, atol=1e-5`) strictly under **`torch.no_grad()`**—never `torch.inference_mode()`, which triggers tensor-version/wrapper incompatibilities on PyTorch 2.14+ FSDP2.

---

## 3. Packed-Expert & Memory Patches

### `inkling2_patches.py` (NVFP4 + MXFP8 Packed MoE & Large-Vocab Memory)

- **Chunked On-the-Fly Dequantization & `torch._grouped_mm`**: `Inkling2QuantizedFrozenExperts` stores packed weights on GPU (`dequantize_nvfp4_experts` for layers `0..39`, `dequantize_mxfp8_experts` for layers `40..47`) with `w13` row-interleaved (`0::2` / `1::2`) and dequantizes into native CUDA BF16 `torch._grouped_mm` inside a raw-`Parameter` `autograd.Function` so FSDP2 all-gather/reshard hooks remain valid.
- **Deterministic `(T, top_k, H)` FP32 Slot-Scatter**: Accumulates routed expert outputs into an explicit `(T, top_k, H)` FP32 tensor before summing over `top_k`, eliminating nondeterministic atomic scatter ordering and guaranteeing `0.0` bit-exact adapter reload parity.
- **Q-Tiled Attention + RelBias**: `install_inkling2_mem_efficient_attention` patches `Inkling2SlidingAttention.forward` and `Inkling2FullAttention.forward` with `q_tile_size=512`, relative bias tiling, and sliding K/V window slicing.
- **Chunked `lm_head` + Softcap**: `install_inkling2_chunked_lm_head` (`--lm-head-chunk-size 512`), `chunked_lm_head_ce_loss`, and `chunked_lm_head_completion_logprobs` avoid materializing full `[B*L, 200K]` FP32 logit tensors.
- **LoRA Presets**: Supports 5-projection (`INKLING2_HF_ATTN5_SUFFIXES`) and 7-projection (`INKLING2_HF_ATTN7_SUFFIXES`, `"inkling-attn7"`) attention targets (`INKLING2_VLLM_EXPORT_FORMAT = "vllm-inkling2-lora-v1"`).

### `glm5_patches.py` (GLM-5.3 KDA+MLA & Strict Export)

- **Memory-Efficient KDA**: `install_glm5_mem_efficient_kda` installs `chunk_kda_mem_efficient` using `solve_triangular` to bound KDA recurrence memory.
- **Strict Reasoning Effort & Stop Tokens**: `GLM5_VALID_REASONING_EFFORTS = ("low", "high", "max")` and `GLM5_STOP_TOKEN_IDS = (154827, 154820, 154829)` (`GLM5_ASSISTANT_EOS_TOKEN = "<|user|>"`).
- **Language-Only KDA+MLA LoRA Constants & IEEE-754 RNE BF16 Export**: `GLM5_HF_KDA_MLA_SUFFIXES` (13 suffixes) and `GLM5_VLLM_LORA_TARGET_MODULES` (13 target leaf names) define the language-only KDA+MLA target set selected by `select_glm5_lora_targets` in `nlop.node_lora.fsdp_loader` (361 modules, 0 vision keys). `export_glm5_vllm_adapter` applies `f32_bytes_to_bf16_bytes` (IEEE-754 round-to-nearest-even) and strips the `.forget_gate.` infix from tensor keys (`.self_attn.forget_gate.` -> `.self_attn.`) while preserving the `f_a_proj` / `f_b_proj` LoRA tensors for `GLM5_VLLM_EXPORT_FORMAT = "vllm-glm5-next-lora-v1"`.

---

## 4. `VLLMRustClient`, Collective Barriers, & Atomic FSDP2 Checkpoints

### `VLLMRustClient` (`nlop.node_lora.vllm_rust_client`)

- `build_vllm_serve_command` launches `vllm` with `VLLM_USE_RUST_FRONTEND=1`, `VLLM_ALLOW_RUNTIME_LORA_UPDATING=1`, `VLLM_RUNTIME_LORA_ALLOWED_PATH_PREFIXES`, optional `TMPDIR`, `FULL_DECODE_ONLY`, validates `tensor_parallel_size >= 1` (defaulting to `1` for `inkling2_loop`, `2` for `glm5_next`, and `4` for `inkling2`), rejects `fp8` `kv_cache_dtype` on `inkling2`, and never passes `--reasoning-parser`.
- `VLLMRustClient` enforces loopback-by-default URL safety, verifies prompt-token alignment, decodes `uint16` (`<u2`) routed-expert captures (`decode_and_validate_routed_experts`, required when `num_experts > 256`), hot-reloads BF16 adapters (`load_lora_adapter(..., load_inplace=False)`), and runs `probe_lora_hot_reload` when `--sanity-probe` is active (raising `RuntimeError` if weights fail to alter logprobs).

### Collective Fail-Closed Barriers & Atomic Step-Boundary Resume (`fsdp_grpo.py`)

Before `optimizer.step()`, all FSDP ranks enter `collective_fail_closed_barrier` using `dist.all_reduce(..., MAX)` across four abort flags:
1. `parity_abort` (when `--parity-gate fail` detects drifted cross-engine logprobs/KL/TIS)
2. `nonfinite_grad`
3. `missing_grad`
4. `nonfinite_loss`

If any rank raises an abort condition, every rank skips the optimizer step cleanly and writes `failure.json` on rank 0 without NCCL deadlocks.

At save boundaries (`--save-every 10` or collective `SIGTERM` check via `dist.all_reduce(..., MAX)`), `save_fsdp_grpo_checkpoint` writes a SHA-256-verified directory (`adapter/`, `adapter_vllm/`, optional `ref_adapter/`, `optimizer.pt`, `scheduler.pt`, `rng.pt`, `rng.json`, `checkpoint_state.json`, `identity.json`, `manifest.json`) and publishes the step directory atomically via `_publish_tree_atomic_exclusive` (non-overwriting `rename_exclusive`), after which `fsdp_grpo.py` updates `checkpoint-latest.json` via `atomic_write_json`. Resuming via `--resume` validates exact `identity.json` (mutually exclusive with `--init-adapter`) and restores sharded optimizer, scheduler, and per-rank RNG state via `load_fsdp_grpo_checkpoint`.

### CLI Defaults Summary

| CLI | Key Required Flags | Key Defaults |
|---|---|---|
| `nlop-node-sft` | `--model`/`--weights`, `--output-dir`/`--out-dir` | `--steps 20`, `--batch-size 8`, `--lr 1e-4`, `--max-length 12288`, `--max-new-tokens 256`, `--lora-rank 16`, `--reasoning-effort low`, `--lm-head-chunk-size 512`, `--export-vllm-adapter` (`True`) |
| `nlop-node-grpo` | `--model`/`--weights`, `--output-dir`/`--out-dir`, `--data-dir` | `--steps 60`, `--batch-tasks 3`, `--group-size 4`, `--max-tokens 6144`, `--max-length 16384`, `--lr 8e-6`, `--kl-coef 0.02`, `--clip-epsilon 0.2`, `--tis-cap 2.0`, `--advantage-norm dr_grpo`, `--r3-mode replay`, `--tis-mode clipped`, `--parity-gate fail`, `--max-k3-kl 0.10`, `--save-every 10`, `--reward-backend http`, `--on-control-fault abort` |
