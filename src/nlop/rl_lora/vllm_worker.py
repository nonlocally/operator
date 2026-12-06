"""Persistent loopback vLLM rollout engine for single-node online RL.

Runs inside a vLLM runtime environment and serves loopback HTTP JSON requests
on ``127.0.0.1:<port>`` (via ``python -m nlop.rl_lora.vllm_worker``):

  - ``GET  /health``   -> engine readiness & loaded configuration
  - ``POST /generate`` -> batched ``B`` tasks x ``G`` rollouts in one continuous-batch
                          ``llm.generate`` call, optionally writing ``[P + C - 1, V, K]``
                          ``uint8``/``uint16`` ``routed_experts`` ``.npy`` files to an IPC dir
  - ``POST /probe``    -> compares two adapter versions on an identical prompt/seed to
                          verify live LoRA hot-reload changes vLLM logprobs
  - ``POST /shutdown`` -> graceful server shutdown

Importing this module pulls in only the Python standard library; ``vllm``, ``numpy``,
and ``PIL`` are imported lazily when the engine executes.
"""

from __future__ import annotations

import argparse
import gc
import json
import signal
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from nlop.inkling import INKLING_IMAGE_PAD_TOKEN as _FORBIDDEN_SEED_PAD
from nlop.model_families import (
    MODEL_FAMILIES,
    build_image_processor_kwargs,
    load_config_json,
    resolve_model_family,
    resolve_trust_remote_code,
)
from nlop.rewards.protocol import is_loopback_host
from nlop.rl_lora.vllm_backend import (
    MoERoutingLayout,
    RolloutSamplingContract,
    VLLMRolloutError,
    _check_single_weight_version,
    _extract_offline_output_logprobs,
    _validate_completion_tokens,
    validate_routed_experts_shape,
    verify_prompt_token_alignment,
)

DEFAULT_MAX_REQUEST_BYTES = 64 * 1024 * 1024


def _reject_nonfinite_json(constant: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {constant}")


def coerce_routed_experts_dtype(arr: Any, np_mod: Any, layout: MoERoutingLayout) -> Any:
    """Preserve uint16 whenever ``layout.num_experts > 256``; use uint8 only for <= 256.

    Validates MoE expert ID bounds ``[0, layout.num_experts - 1]`` BEFORE narrowing to
    unsigned integers so negative or out-of-range IDs cannot silently wrap modulo 256/65536.
    """
    if layout.num_experts > 65535:
        raise ValueError(f"layout.num_experts={layout.num_experts} exceeds uint16 capacity (65535)")
    if hasattr(arr, "size") and hasattr(arr, "min") and hasattr(arr, "max") and int(arr.size) > 0:
        check_arr = arr
        if layout.moe_layer_ids is not None and len(getattr(arr, "shape", ())) == 3:
            moe_visits = [
                v for lid in layout.effective_moe_layer_ids for v in layout.layer_visit_ids(lid)
            ]
            if int(arr.shape[1]) == layout.num_layer_visits:
                check_arr = arr[:, moe_visits, :]
        min_val = int(check_arr.min())
        max_val = int(check_arr.max())
        if min_val < 0 or max_val >= layout.num_experts:
            raise VLLMRolloutError(
                f"vLLM routed_experts expert IDs out of range [0, {layout.num_experts - 1}]: "
                f"min={min_val}, max={max_val}"
            )
    target_dtype = np_mod.uint8 if layout.num_experts <= 256 else np_mod.uint16
    if arr.dtype != target_dtype:
        arr = arr.astype(target_dtype, copy=False)
    return arr


def _validate_vllm_prompt_no_seed_pad(prompt: str) -> None:
    if _FORBIDDEN_SEED_PAD in prompt:
        raise VLLMRolloutError(
            f"Refusing vLLM prompt containing seed {_FORBIDDEN_SEED_PAD!r} placeholder: "
            "vLLM expands bare '<|content_image|>' into visual pads automatically, so a "
            "seed placeholder causes an off-by-1 alignment bug. Use "
            "build_inkling_vllm_prompt / build_inkling_multiturn_vllm_prompt."
        )


def is_candidate_truncated(
    *,
    finish_reason: str | None,
    truncated_flag: bool,
    truncated_in_thinking: bool,
) -> bool:
    """True when generation hit max_tokens or terminated inside thinking prose."""
    return bool(truncated_flag or finish_reason == "length" or truncated_in_thinking)


class VLLMGRPOEngine:
    """Persistent in-process ``vllm.LLM`` rollout server with dynamic LoRA & R3 capture."""

    def __init__(
        self,
        *,
        weights: Path,
        model_family: str = "auto",
        max_model_len: int = 16384,
        gpu_memory_utilization: float = 0.75,
        tensor_parallel_size: int = 1,
        kv_cache_dtype: str | None = None,
        mm_processor_kwargs: Mapping[str, Any] | None = None,
        max_lora_rank: int = 32,
        max_loras: int = 4,
        max_cpu_loras: int = 64,
        limit_mm_images: int = 1,
        enable_lora: bool = True,
        enable_return_routed_experts: bool = True,
        logprobs_mode: str = "processed_logprobs",
        trust_remote_code: bool | None = None,
        moe_layout: MoERoutingLayout | None = None,
        llm: Any | None = None,
        lora_request_factory: Callable[[str, int, str], Any] | None = None,
        sampling_params_factory: Callable[..., Any] | None = None,
        image_loader: Callable[[str], Any] | None = None,
    ) -> None:
        if logprobs_mode not in ("processed_logprobs", "raw_logprobs"):
            raise ValueError(f"Unsupported logprobs_mode: {logprobs_mode!r}")
        if limit_mm_images < 1:
            raise ValueError("limit_mm_images must be >= 1")
        if int(tensor_parallel_size) < 1:
            raise ValueError("tensor_parallel_size must be >= 1")
        self.weights = Path(weights)
        config_dict = load_config_json(self.weights)
        self.family = resolve_model_family(
            model_family, config=config_dict, default_fallback="inkling2_loop"
        )
        self.moe_layout = (
            moe_layout if moe_layout is not None else self.family.build_moe_layout(config_dict)
        )
        self.max_model_len = int(max_model_len)
        self.tensor_parallel_size = int(tensor_parallel_size)
        self.kv_cache_dtype = str(kv_cache_dtype) if kv_cache_dtype else None
        if mm_processor_kwargs is not None:
            self.mm_processor_kwargs: dict[str, Any] | None = dict(mm_processor_kwargs)
        elif not self.family.is_inkling:
            self.mm_processor_kwargs = build_image_processor_kwargs(
                self.family, image_resolution="native"
            )
        else:
            self.mm_processor_kwargs = None
        self.limit_mm_images = int(limit_mm_images)
        self.enable_lora = bool(enable_lora)
        self.enable_return_routed_experts = (
            bool(enable_return_routed_experts) and self.family.is_moe
        )
        self.trust_remote_code = resolve_trust_remote_code(
            trust_remote_code, family=self.family, config=config_dict
        )
        self.logprobs_mode = logprobs_mode
        self._lora_request_factory = lora_request_factory
        self._sampling_params_factory = sampling_params_factory
        self._image_loader = image_loader
        self._lock = threading.Lock()
        self._image_cache: dict[str, Any] = {}
        self._lora_ids: dict[str, int] = {}
        self._next_lora_id = 1

        t0 = time.perf_counter()
        if llm is not None:
            self.llm = llm
        else:
            from vllm import LLM

            llm_kwargs: dict[str, Any] = {
                "model": str(self.weights),
                "max_model_len": self.max_model_len,
                "gpu_memory_utilization": float(gpu_memory_utilization),
                "limit_mm_per_prompt": {"image": self.limit_mm_images},
                "enable_lora": self.enable_lora,
                "max_lora_rank": int(max_lora_rank),
                "max_loras": int(max_loras),
                "max_cpu_loras": int(max_cpu_loras),
                "logprobs_mode": self.logprobs_mode,
            }
            if self.tensor_parallel_size > 1:
                llm_kwargs["tensor_parallel_size"] = self.tensor_parallel_size
            if self.kv_cache_dtype is not None:
                llm_kwargs["kv_cache_dtype"] = self.kv_cache_dtype
            if self.mm_processor_kwargs:
                llm_kwargs["mm_processor_kwargs"] = dict(self.mm_processor_kwargs)
            if self.trust_remote_code:
                llm_kwargs["trust_remote_code"] = True
            if self.enable_return_routed_experts:
                llm_kwargs["enable_return_routed_experts"] = True
            self.llm = LLM(**llm_kwargs)
        self.load_seconds = round(time.perf_counter() - t0, 2)

    def _get_image(self, image_path: str) -> Any:
        img = self._image_cache.get(image_path)
        if img is None:
            if self._image_loader is not None:
                img = self._image_loader(image_path)
            else:
                from PIL import Image

                with Image.open(image_path) as handle:
                    img = handle.convert("RGB")
            self._image_cache[image_path] = img
        return img

    def _make_lora_request(
        self, adapter_name: str, policy_version: int, adapter_dir: str | None
    ) -> Any:
        if not adapter_dir:
            return None
        resolved = str(Path(adapter_dir))
        cache_key = f"{adapter_name}::{resolved}"
        lora_int_id = self._lora_ids.get(cache_key)
        if lora_int_id is None:
            lora_int_id = max(self._next_lora_id, int(policy_version) + 1)
            self._lora_ids[cache_key] = lora_int_id
            self._next_lora_id = lora_int_id + 1
        factory = self._lora_request_factory
        if factory is None:
            from vllm.lora.request import LoRARequest

            factory = LoRARequest
        return factory(adapter_name, lora_int_id, resolved)

    def _make_sampling_params(self, kwargs: Mapping[str, Any]) -> Any:
        factory = self._sampling_params_factory
        if factory is None:
            from vllm import SamplingParams

            factory = SamplingParams
        return factory(**kwargs)

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "weights": str(self.weights),
            "model_family": self.family.name,
            "load_seconds": self.load_seconds,
            "max_model_len": self.max_model_len,
            "tensor_parallel_size": self.tensor_parallel_size,
            "kv_cache_dtype": self.kv_cache_dtype,
            "mm_processor_kwargs": self.mm_processor_kwargs,
            "stop_token_ids": list(self.family.stop_token_ids),
            "limit_mm_images": self.limit_mm_images,
            "trust_remote_code": self.trust_remote_code,
            "enable_return_routed_experts": self.enable_return_routed_experts,
            "logprobs_mode": self.logprobs_mode,
        }

    def generate_batch(self, req: Mapping[str, Any]) -> dict[str, Any]:
        req_family = req.get("model_family")
        if req_family is not None and str(req_family) != self.family.name:
            raise VLLMRolloutError(
                f"Request model_family {req_family!r} disagrees with engine model_family "
                f"{self.family.name!r}"
            )
        step = int(req.get("step", 0))
        policy_version = int(req.get("policy_version", 0))
        adapter_dir = req.get("vllm_adapter_dir")
        adapter_name = str(req.get("adapter_name") or f"policy-v{policy_version:06d}")
        reasoning_effort = req.get("reasoning_effort", "0.2")
        enable_thinking = req.get("enable_thinking")
        group_size = int(req.get("group_size", 4))
        seed = req.get("seed")
        want_routed = bool(req.get("return_routed_experts", self.enable_return_routed_experts))
        want_logprobs = bool(req.get("return_logprobs", True))
        if want_routed and not self.enable_return_routed_experts:
            raise VLLMRolloutError(
                "Request asked for return_routed_experts=True, but engine was initialized "
                "with enable_return_routed_experts=False"
            )

        ipc_dir: Path | None = None
        if want_routed:
            raw_ipc = req.get("routed_ipc_dir")
            if not raw_ipc:
                raise ValueError("routed_ipc_dir is required when return_routed_experts=True")
            ipc_dir = Path(str(raw_ipc))
            ipc_dir.mkdir(parents=True, exist_ok=True)

        samp = req.get("sampling") or {}
        raw_stops = samp.get("stop_token_ids")
        stop_token_ids = (
            tuple(int(tok) for tok in raw_stops)
            if raw_stops is not None
            else self.family.stop_token_ids
        )
        contract = RolloutSamplingContract(
            temperature=float(samp.get("temperature", 1.0)),
            top_p=float(samp.get("top_p", 1.0)),
            top_k=int(samp.get("top_k", -1)),
            repetition_penalty=float(samp.get("repetition_penalty", 1.0)),
            max_tokens=int(samp.get("max_tokens", 8192)),
            stop_token_ids=stop_token_ids,
            logprobs_mode=self.logprobs_mode,
            enable_return_routed_experts=want_routed,
            routed_experts_prompt_start=0,
        )
        contract.validate(require_exact_behavior_logprobs=want_logprobs)

        sp_kwargs: dict[str, Any] = {
            "n": group_size,
            "temperature": contract.temperature,
            "top_p": contract.top_p,
            "top_k": contract.top_k,
            "repetition_penalty": contract.repetition_penalty,
            "max_tokens": contract.max_tokens,
            "stop_token_ids": list(contract.stop_token_ids),
            "skip_special_tokens": False,
        }
        if want_logprobs:
            sp_kwargs["logprobs"] = 0
        if want_routed:
            sp_kwargs["routed_experts_prompt_start"] = 0
        if seed is not None:
            sp_kwargs["seed"] = int(seed)
        tasks = list(req["tasks"])
        if not tasks:
            raise ValueError("tasks must be a non-empty list")

        task_max_tokens: list[int] = []
        has_per_task_max = False
        for task in tasks:
            raw_mt = task.get("max_tokens")
            if raw_mt is not None:
                if isinstance(raw_mt, bool) or not isinstance(raw_mt, int) or raw_mt < 1:
                    raise ValueError(
                        f"Task {task.get('task_id')} max_tokens must be a positive int"
                    )
                task_max_tokens.append(int(raw_mt))
                if int(raw_mt) != contract.max_tokens:
                    has_per_task_max = True
            else:
                task_max_tokens.append(contract.max_tokens)

        if has_per_task_max:
            sp: Any = [
                self._make_sampling_params({**sp_kwargs, "max_tokens": mt})
                for mt in task_max_tokens
            ]
        else:
            sp = self._make_sampling_params(sp_kwargs)
        lora_req = self._make_lora_request(adapter_name, policy_version, adapter_dir)

        vllm_inputs: list[dict[str, Any]] = []
        rendered_prompts: list[str] = []
        for task in tasks:
            image_paths: list[str] = []
            if "image_paths" in task and task["image_paths"] is not None:
                image_paths = [str(p) for p in task["image_paths"]]
            elif task.get("image_path"):
                image_paths = [str(task["image_path"])]
            if len(image_paths) > self.limit_mm_images:
                raise VLLMRolloutError(
                    f"Task {task.get('task_id')} supplies {len(image_paths)} images, "
                    f"exceeding engine limit_mm_images={self.limit_mm_images}"
                )

            raw_prompt_ids = task.get("prompt_token_ids")
            if raw_prompt_ids is not None and not image_paths:
                if (
                    not isinstance(raw_prompt_ids, Sequence)
                    or isinstance(raw_prompt_ids, (str, bytes))
                    or not raw_prompt_ids
                ):
                    raise VLLMRolloutError(
                        f"Task {task.get('task_id')} prompt_token_ids must be a non-empty list"
                    )
                prompt_str = str(task.get("prompt") or "")
                entry: dict[str, Any] = {"prompt_token_ids": [int(tok) for tok in raw_prompt_ids]}
            else:
                if "prompt" in task and task["prompt"] is not None:
                    prompt_str = str(task["prompt"])
                    if self.family.is_inkling:
                        _validate_vllm_prompt_no_seed_pad(prompt_str)
                else:
                    prompt_str = self.family.build_vllm_prompt(
                        str(task["prompt_text"]),
                        reasoning_effort=reasoning_effort,
                        enable_thinking=enable_thinking,
                        include_image=bool(image_paths),
                        image_count=len(image_paths),
                        prefill_direct_text=False,
                        system_prompt=task.get("system_prompt"),
                        tool_declarations=(
                            task.get("tool_declarations")
                            if task.get("tool_declarations") is not None
                            else task.get("tools")
                        ),
                    )
                entry = {"prompt": prompt_str}
                if image_paths:
                    loaded_imgs = [self._get_image(path) for path in image_paths]
                    entry["multi_modal_data"] = {
                        "image": loaded_imgs[0] if len(loaded_imgs) == 1 else loaded_imgs
                    }
            rendered_prompts.append(prompt_str)
            vllm_inputs.append(entry)

        with self._lock:
            t0 = time.perf_counter()
            gen_kwargs: dict[str, Any] = {}
            if lora_req is not None:
                gen_kwargs["lora_request"] = lora_req
            outputs = self.llm.generate(vllm_inputs, sp, **gen_kwargs)
            gen_s = time.perf_counter() - t0

        if len(outputs) != len(tasks):
            raise VLLMRolloutError(f"Expected {len(tasks)} RequestOutputs, got {len(outputs)}")

        np_mod = None
        if want_routed:
            import numpy as np_mod

        task_results: list[dict[str, Any]] = []
        total_out_tokens = 0
        for t_idx, (task, prompt_str, req_out) in enumerate(
            zip(tasks, rendered_prompts, outputs, strict=True)
        ):
            prompt_ids = [int(tok) for tok in (req_out.prompt_token_ids or [])]
            if not prompt_ids:
                raise VLLMRolloutError(f"Task {task['task_id']} omitted prompt_token_ids")
            expected_ids = task.get("expected_prompt_token_ids")
            if expected_ids is not None:
                verify_prompt_token_alignment(prompt_ids, expected_ids)

            if len(req_out.outputs) != group_size:
                raise VLLMRolloutError(
                    f"Task {task['task_id']}: expected {group_size} outputs, "
                    f"got {len(req_out.outputs)}"
                )

            if req.get("prefilled_open") is not None:
                prefilled_open: bool | None = bool(req["prefilled_open"])
            elif self.family.thinking_style == "xml_think":
                prefilled_open = prompt_str.rstrip().endswith("<think>")
            else:
                prefilled_open = None

            cands: list[dict[str, Any]] = []
            cur_max_tokens = task_max_tokens[t_idx]
            for c_idx, out in enumerate(req_out.outputs):
                tok_ids = [int(tok) for tok in out.token_ids]
                total_out_tokens += len(tok_ids)
                eos_observed, truncated_flag = _validate_completion_tokens(
                    tok_ids, contract.stop_token_ids, cur_max_tokens, out.finish_reason
                )
                old_logprobs = (
                    _extract_offline_output_logprobs(out, tok_ids) if want_logprobs else None
                )
                _check_single_weight_version(getattr(out, "weight_versions", None))

                npy_path_str: str | None = None
                routed_shape: list[int] | None = None
                if want_routed:
                    routed = getattr(out, "routed_experts", None)
                    if routed is None:
                        raise VLLMRolloutError("vLLM CompletionOutput omitted routed_experts")
                    layout = self.moe_layout
                    if layout is None:
                        raise VLLMRolloutError(
                            f"Cannot capture routed_experts for dense family {self.family.name!r}"
                        )
                    assert np_mod is not None and ipc_dir is not None
                    arr = np_mod.asarray(routed)
                    validate_routed_experts_shape(
                        tuple(int(x) for x in arr.shape),
                        prompt_tokens=len(prompt_ids),
                        completion_tokens=len(tok_ids),
                        prompt_start=0,
                        layout=layout,
                        require_full_sequence=True,
                    )
                    arr = coerce_routed_experts_dtype(arr, np_mod, layout)
                    npy_path = ipc_dir / f"s{step:04d}_t{t_idx}_c{c_idx}.npy"
                    np_mod.save(npy_path, arr)
                    npy_path_str = str(npy_path)
                    routed_shape = [int(x) for x in arr.shape]

                parsed = self.family.parse_thinking_trace(
                    out.text,
                    enable_thinking=enable_thinking,
                    prefilled_open=prefilled_open,
                    prefilled_text=False,
                    finish_reason=out.finish_reason,
                )
                truncated = is_candidate_truncated(
                    finish_reason=out.finish_reason,
                    truncated_flag=truncated_flag,
                    truncated_in_thinking=parsed.truncated_in_thinking,
                )
                cands.append(
                    {
                        "candidate_id": f"s{step:04d}-v{policy_version:04d}-{task['task_id']}-c{c_idx}",
                        "policy_version": policy_version,
                        "token_ids": tok_ids,
                        "token_count": len(tok_ids),
                        "old_logprobs": old_logprobs,
                        "finish_reason": out.finish_reason,
                        "eos_observed": eos_observed,
                        "truncated": truncated,
                        "has_thinking": parsed.has_thinking,
                        "has_content_text": parsed.has_content_text,
                        "truncated_in_thinking": parsed.truncated_in_thinking,
                        "ended_cleanly": parsed.ended_cleanly,
                        "final_text": "" if truncated else parsed.final_text,
                        "completion": "" if truncated else parsed.final_text,
                        "code": "" if truncated else parsed.code,
                        "raw_text": out.text if req.get("include_raw_text") else None,
                        "raw_text_tail": out.text[-240:],
                        "routed_experts_path": npy_path_str,
                        "routed_experts_shape": routed_shape,
                    }
                )
            task_results.append(
                {
                    "task_id": task["task_id"],
                    "prompt_token_count": len(prompt_ids),
                    "prompt_token_ids": prompt_ids if req.get("return_prompt_token_ids") else None,
                    "candidates": cands,
                }
            )

        tok_per_s = round(total_out_tokens / max(gen_s, 1e-6), 1)
        return {
            "status": "ok",
            "step": step,
            "policy_version": policy_version,
            "adapter_name": adapter_name if adapter_dir else "base",
            "elapsed_seconds": round(gen_s, 3),
            "total_output_tokens": total_out_tokens,
            "throughput_tok_per_s": tok_per_s,
            "tasks": task_results,
        }

    def probe_adapter_diff(self, req: Mapping[str, Any]) -> dict[str, Any]:
        """Verify hot LoRA reload changes vLLM logprobs on identical prompt and seed."""
        image_path = req.get("image_path")
        if req.get("prompt") is not None:
            prompt_str = str(req["prompt"])
            if self.family.is_inkling:
                _validate_vllm_prompt_no_seed_pad(prompt_str)
        else:
            prompt_str = self.family.build_vllm_prompt(
                str(req["prompt_text"]),
                reasoning_effort=req.get("reasoning_effort", "0.2"),
                enable_thinking=req.get("enable_thinking"),
                include_image=bool(image_path),
                prefill_direct_text=False,
            )
        entry: dict[str, Any] = {"prompt": prompt_str}
        if image_path:
            entry["multi_modal_data"] = {"image": self._get_image(str(image_path))}
        sp = self._make_sampling_params(
            {
                "n": 1,
                "temperature": 0.0,
                "max_tokens": int(req.get("max_tokens", 32)),
                "stop_token_ids": list(self.family.stop_token_ids),
                "skip_special_tokens": False,
                "logprobs": 0,
                "seed": int(req.get("seed", 42)),
            }
        )
        a_info = req["adapter_a"]
        b_info = req["adapter_b"]
        req_a = self._make_lora_request(
            a_info["name"], int(a_info.get("int_id", 1)) - 1, a_info.get("dir")
        )
        req_b = self._make_lora_request(
            b_info["name"], int(b_info.get("int_id", 2)) - 1, b_info.get("dir")
        )

        with self._lock:
            out_a = self.llm.generate(
                [entry], sp, **({"lora_request": req_a} if req_a is not None else {})
            )[0].outputs[0]
            out_b = self.llm.generate(
                [entry], sp, **({"lora_request": req_b} if req_b is not None else {})
            )[0].outputs[0]

        tok_a = [int(t) for t in out_a.token_ids]
        tok_b = [int(t) for t in out_b.token_ids]
        lp_a = _extract_offline_output_logprobs(out_a, tok_a)
        lp_b = _extract_offline_output_logprobs(out_b, tok_b)
        n_common = min(len(lp_a), len(lp_b))
        diffs = [abs(lp_a[i] - lp_b[i]) for i in range(n_common)]
        first_tok_div = next((i for i in range(n_common) if tok_a[i] != tok_b[i]), None)
        return {
            "status": "ok",
            "adapter_a": a_info["name"],
            "adapter_b": b_info["name"],
            "max_abs_logprob_diff": max(diffs) if diffs else 0.0,
            "mean_abs_logprob_diff": (sum(diffs) / len(diffs)) if diffs else 0.0,
            "tok0_abs_logprob_diff": diffs[0] if diffs else 0.0,
            "first_divergent_token_idx": first_tok_div,
            "logprobs_changed": bool(diffs and max(diffs) > 0.0),
        }


def dispatch_worker_request(
    engine: VLLMGRPOEngine,
    *,
    method: str,
    path: str,
    body: bytes = b"{}",
    shutdown_event: threading.Event | None = None,
    max_request_bytes: int = DEFAULT_MAX_REQUEST_BYTES,
) -> tuple[int, dict[str, Any]]:
    """Pure protocol dispatcher shared by HTTP handler and CPU unit tests."""
    if method == "GET":
        if path == "/health":
            return 200, engine.health()
        return 404, {"error": f"unknown path {path}"}
    if method != "POST":
        return 405, {"error": f"unsupported method {method}"}
    if body and len(body) > max_request_bytes:
        return 413, {"error": f"Request exceeds {max_request_bytes} bytes"}
    try:
        payload = (
            json.loads(body.decode("utf-8"), parse_constant=_reject_nonfinite_json) if body else {}
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError) as exc:
        return 400, {"error": f"{type(exc).__name__}: {exc}"}
    if not isinstance(payload, dict):
        return 400, {"error": "JSON payload must be an object"}
    try:
        if path == "/generate":
            return 200, engine.generate_batch(payload)
        if path == "/probe":
            return 200, engine.probe_adapter_diff(payload)
        if path == "/shutdown":
            if shutdown_event is not None:
                shutdown_event.set()
            return 200, {"status": "shutting_down"}
        return 404, {"error": f"unknown path {path}"}
    except Exception as exc:  # noqa: BLE001
        return 500, {"error": f"{type(exc).__name__}: {exc}"}


def make_handler(
    engine: VLLMGRPOEngine,
    shutdown_event: threading.Event,
    *,
    max_request_bytes: int = DEFAULT_MAX_REQUEST_BYTES,
):
    if isinstance(max_request_bytes, bool) or max_request_bytes < 1:
        raise ValueError(f"max_request_bytes must be a positive integer, got {max_request_bytes!r}")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send(self, code: int, obj: dict[str, Any], *, close_connection: bool = False) -> None:
            raw = (json.dumps(obj, allow_nan=False) + "\n").encode("utf-8")
            if close_connection:
                self.close_connection = True
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            if close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            code, obj = dispatch_worker_request(
                engine,
                method="GET",
                path=self.path,
                max_request_bytes=max_request_bytes,
            )
            self._send(code, obj)

        def do_POST(self) -> None:  # noqa: N802
            cl_values = self.headers.get_all("Content-Length") or []
            if len(cl_values) > 1:
                self._send(
                    400,
                    {"error": "Duplicate Content-Length header"},
                    close_connection=True,
                )
                return
            raw_len = cl_values[0] if cl_values else "0"
            try:
                length = int(raw_len)
            except ValueError:
                self._send(
                    400,
                    {"error": f"Invalid Content-Length: {raw_len!r}"},
                    close_connection=True,
                )
                return
            if length < 0:
                self._send(
                    400,
                    {"error": f"Invalid negative Content-Length: {length}"},
                    close_connection=True,
                )
                return
            if length > max_request_bytes:
                self._send(
                    413,
                    {"error": f"Request exceeds {max_request_bytes} bytes"},
                    close_connection=True,
                )
                return
            body = self.rfile.read(length) if length > 0 else b"{}"
            if length > 0 and len(body) != length:
                self._send(
                    400,
                    {"error": f"Truncated request body: expected {length} bytes, got {len(body)}"},
                    close_connection=True,
                )
                return
            code, obj = dispatch_worker_request(
                engine,
                method="POST",
                path=self.path,
                body=body,
                shutdown_event=shutdown_event,
                max_request_bytes=max_request_bytes,
            )
            self._send(code, obj)

    return Handler


def arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--model-family", choices=MODEL_FAMILIES, default="auto")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8017)
    parser.add_argument("--allow-non-loopback", action="store_true")
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--kv-cache-dtype", default=None)
    parser.add_argument(
        "--mm-processor-kwargs-json",
        default=None,
        help="Optional JSON object forwarded to vLLM mm_processor_kwargs.",
    )
    parser.add_argument("--max-lora-rank", type=int, default=32)
    parser.add_argument("--max-loras", type=int, default=4)
    parser.add_argument("--max-cpu-loras", type=int, default=64)
    parser.add_argument("--limit-mm-images", type=int, default=1)
    parser.add_argument("--disable-routed-experts", action="store_true")
    parser.add_argument(
        "--trust-remote-code",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Allow loading model/tokenizer remote code (defaults to True for qwen4_moe, False otherwise).",
    )
    parser.add_argument(
        "--logprobs-mode",
        choices=("processed_logprobs", "raw_logprobs"),
        default="processed_logprobs",
    )
    args = parser.parse_args(argv)
    if not is_loopback_host(args.host) and not args.allow_non_loopback:
        parser.error(f"Refusing non-loopback bind {args.host!r} without --allow-non-loopback")
    if args.limit_mm_images < 1:
        parser.error("--limit-mm-images must be >= 1")
    if args.tensor_parallel_size < 1:
        parser.error("--tensor-parallel-size must be >= 1")
    if args.mm_processor_kwargs_json is not None:
        try:
            parsed_mm = json.loads(args.mm_processor_kwargs_json)
        except json.JSONDecodeError as exc:
            parser.error(f"Invalid --mm-processor-kwargs-json: {exc}")
        if not isinstance(parsed_mm, dict):
            parser.error("--mm-processor-kwargs-json must decode to a JSON object")
        args.mm_processor_kwargs = parsed_mm
    else:
        args.mm_processor_kwargs = None
    return args


def _install_shutdown_signal_handlers(shutdown_event: threading.Event) -> dict[int, Any]:
    if threading.current_thread() is not threading.main_thread():
        return {}
    previous: dict[int, Any] = {}

    def _handle_signal(_signum: int, _frame: Any) -> None:
        shutdown_event.set()

    for sig_name in ("SIGTERM", "SIGINT"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            previous[sig] = signal.getsignal(sig)
            signal.signal(sig, _handle_signal)
    return previous


def main(argv: Sequence[str] | None = None) -> int:
    args = arguments(argv)
    shutdown_event = threading.Event()
    prev_handlers = _install_shutdown_signal_handlers(shutdown_event)
    engine: VLLMGRPOEngine | None = None
    server: HTTPServer | None = None
    try:
        engine = VLLMGRPOEngine(
            weights=args.weights,
            model_family=args.model_family,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            tensor_parallel_size=args.tensor_parallel_size,
            kv_cache_dtype=args.kv_cache_dtype,
            mm_processor_kwargs=args.mm_processor_kwargs,
            max_lora_rank=args.max_lora_rank,
            max_loras=args.max_loras,
            max_cpu_loras=args.max_cpu_loras,
            limit_mm_images=args.limit_mm_images,
            enable_return_routed_experts=not args.disable_routed_experts,
            logprobs_mode=args.logprobs_mode,
            trust_remote_code=args.trust_remote_code,
        )
        if not shutdown_event.is_set():
            server = HTTPServer((args.host, args.port), make_handler(engine, shutdown_event))
            server.timeout = 0.5
            print(f"[vLLM-Engine] Listening on http://{args.host}:{args.port}", flush=True)
            while not shutdown_event.is_set():
                server.handle_request()
    finally:
        for sig, handler in prev_handlers.items():
            signal.signal(sig, handler)
        if server is not None:
            server.server_close()
            del server
        if engine is not None:
            engine.llm = None
            del engine
        gc.collect()
        print("[vLLM-Engine] Shutdown complete.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
