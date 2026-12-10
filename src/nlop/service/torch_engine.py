"""PyTorch LoRA training and sampling engine for ``nlop-service --engine torch``.

Implements :class:`nlop.service.engine_base.TrainingBackendEngine` on top of
PyTorch, PEFT, ``CheckpointSafeR3``, and verified HF/vLLM adapter exports while
preserving a strict pure-stdlib import boundary at module load time.

Security & systems invariants:
- Zero heavy ML imports at module import time (``torch``, ``transformers``,
  ``peft``, ``safetensors``, ``vllm``, ``numpy``, ``PIL``, ``wandb`` are never
  loaded until a runtime engine method executes).
- Zero-pickle state checkpoints: ``save_state()`` serializes LoRA adapter
  weights into ``adapter/adapter_model.safetensors``, AdamW moment tensors into
  ``optimizer.safetensors``, and metadata/RNG into finite canonical JSON +
  ``nlop-checkpoint-v1`` SHA-256 ``manifest.json`` (no ``.pt`` or ``.pkl`` files).
- Pre-deserialization integrity verification: ``load_state()`` and
  ``create_sampler()`` verify path safety, ban symlinks/extra files, and verify
  every file's SHA-256 digest via :func:`nlop.service.checkpoints.verify_checkpoint_dir`
  BEFORE any tensor deserialization runs.
- Transactional gradient accumulation: non-finite losses, overflowing ratios,
  R3 errors, or non-finite gradients fail closed without mutating previously
  accumulated gradients.
- ``forward()``, ``sample()``, and ``compute_logprobs()`` execute under
  ``torch.no_grad()`` (never ``torch.inference_mode()``).
- ``close_model()``, ``close_sampler()``, and ``shutdown()`` release model,
  optimizer, grad buffers, Python references, and CUDA cache inside
  ``try/finally``.
"""

from __future__ import annotations

import base64
import contextlib
import copy
import gc
import hmac
import http.client
import importlib.util
import inspect
import json
import logging
import math
import platform
import random
import re
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from nlop.inkling import resolve_attn_implementation, select_lora_target_modules
from nlop.model_families import (
    MODEL_FAMILIES,
    ModelFamilyAdapter,
    build_fp8_quantization_config,
    detect_model_family,
    export_vllm_adapter,
    resolve_effective_r3_mode,
    resolve_model_family,
    verify_vllm_adapter_export,
)
from nlop.rewards.protocol import is_loopback_host
from nlop.rl_lora.r3 import (
    DEFAULT_ROUTER_CLASS_NAMES,
    CheckpointSafeR3,
    assert_zero_lora_dropout,
)
from nlop.rl_lora.vllm_backend import (
    MoERoutingLayout,
    cross_engine_parity_diagnostics,
    decode_routed_experts_b64,
    r3_snapshot_to_vllm_routed_experts,
    vllm_routed_experts_to_r3_snapshot,
)
from nlop.service.checkpoints import (
    verify_checkpoint_dir,
    write_verified_checkpoint,
)
from nlop.service.protocol import (
    SERVICE_PROTOCOL_VERSION,
    VALID_LOSS_FNS,
    is_safe_id,
    redact_secrets,
)
from nlop.service.types import (
    AdamParams,
    CheckpointIntegrityError,
    Datum,
    ForwardBackwardOutput,
    LoraConfig,
    ModelInput,
    ModelMetadata,
    OptimStepResponse,
    SampledSequence,
    SampleResponse,
    SamplerMetadata,
    SamplingParams,
    ServerCapabilities,
    ServiceError,
    ServiceUnavailableError,
    ServiceValidationError,
    TensorData,
)
from nlop.telemetry import (
    json_bytes,
    json_object,
    normalize_json_value,
    tuple_tree,
)

__all__ = [
    "SUPPORTED_LOSS_FNS",
    "TorchLoRAEngine",
    "ServiceError",
    "ServiceValidationError",
    "CheckpointIntegrityError",
    "ServiceUnavailableError",
    "TorchModelInput",
    "TorchTensorData",
    "TorchDatum",
    "TorchLoraConfig",
    "TorchAdamParams",
    "TorchSamplingParams",
    "TorchForwardBackwardOutput",
    "TorchOptimStepResponse",
    "TorchSampledSequence",
    "TorchSampleResponse",
    "TorchServerCapabilities",
    "TorchModelMetadata",
    "TorchSamplerMetadata",
    "verify_checkpoint_directory",
]

_LOGGER = logging.getLogger(__name__)

SUPPORTED_LOSS_FNS: tuple[str, ...] = VALID_LOSS_FNS

# Exact PR A type aliases kept for backward compatibility with standalone callers.
TorchModelInput = ModelInput
TorchTensorData = TensorData
TorchDatum = Datum
TorchLoraConfig = LoraConfig
TorchAdamParams = AdamParams
TorchSamplingParams = SamplingParams
TorchForwardBackwardOutput = ForwardBackwardOutput
TorchOptimStepResponse = OptimStepResponse
TorchSampledSequence = SampledSequence
TorchSampleResponse = SampleResponse
TorchServerCapabilities = ServerCapabilities
TorchModelMetadata = ModelMetadata
TorchSamplerMetadata = SamplerMetadata

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")


# ---------------------------------------------------------------------------
# Pure-stdlib validation, parsing, and checkpoint verification helpers
# ---------------------------------------------------------------------------


def _validate_identifier(value: str, label: str) -> str:
    if not isinstance(value, str) or not _SAFE_ID_RE.fullmatch(value) or ".." in value:
        raise ServiceValidationError(
            f"Invalid {label}: {value!r} (must match {_SAFE_ID_RE.pattern})"
        )
    return value


def _validate_finite_float(
    value: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    min_inclusive: bool = True,
    max_inclusive: bool = True,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ServiceValidationError(f"{name} must be a finite number, got {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ServiceValidationError(f"{name} must be finite, got {value!r}")
    if min_val is not None:
        if (min_inclusive and fval < min_val) or (not min_inclusive and fval <= min_val):
            op = ">=" if min_inclusive else ">"
            raise ServiceValidationError(f"{name} must be {op} {min_val}, got {fval}")
    if max_val is not None:
        if (max_inclusive and fval > max_val) or (not max_inclusive and fval >= max_val):
            op = "<=" if max_inclusive else "<"
            raise ServiceValidationError(f"{name} must be {op} {max_val}, got {fval}")
    return fval


def _validate_positive_int(value: Any, name: str, *, min_val: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < min_val:
        raise ServiceValidationError(f"{name} must be an integer >= {min_val}, got {value!r}")
    return int(value)


def _as_strict_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ServiceValidationError(f"{label} entries must be integers (not bool), got {value!r}")
    return int(value)


def _extract_attr_or_key(obj: Any, *names: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        for name in names:
            if name in obj and obj[name] is not None:
                return obj[name]
        return default
    for name in names:
        val = getattr(obj, name, None)
        if val is not None:
            return val
    return default


def _parse_lora_config(raw: Any, *, r3_mode: str) -> tuple[LoraConfig, str, str]:
    """Coerce ``raw`` to PR A :class:`LoraConfig` plus ``(target_preset, bias)``."""
    target_preset = "auto"
    bias = "none"
    if raw is None:
        cfg = LoraConfig(r3_mode="replay" if r3_mode == "replay" else "off")
    elif isinstance(raw, LoraConfig):
        eff_r3: Literal["off", "replay"] = (
            "replay" if (r3_mode == "replay" or raw.r3_mode == "replay") else "off"
        )
        cfg = LoraConfig(
            rank=raw.rank,
            alpha=raw.alpha,
            dropout=raw.dropout,
            target_modules=raw.target_modules,
            seed=raw.seed,
            train_mlp=raw.train_mlp,
            train_attn=raw.train_attn,
            train_unembed=raw.train_unembed,
            r3_mode=eff_r3,
        )
    elif isinstance(raw, Mapping):
        raw_targets = _extract_attr_or_key(raw, "target_modules", default=())
        if isinstance(raw_targets, str):
            targets: tuple[str, ...] = (raw_targets,)
        elif isinstance(raw_targets, Sequence):
            targets = tuple(str(t) for t in raw_targets)
        else:
            raise ServiceValidationError("lora_config.target_modules must be a sequence or string")
        raw_r3 = str(_extract_attr_or_key(raw, "r3_mode", default=r3_mode))
        eff_r3 = "replay" if (r3_mode == "replay" or raw_r3 == "replay") else "off"
        target_preset = str(_extract_attr_or_key(raw, "target_preset", default="auto"))
        bias = str(_extract_attr_or_key(raw, "bias", default="none"))
        if bias not in ("none", "all", "lora_only"):
            raise ServiceValidationError(f"Unsupported lora_config.bias: {bias!r}")
        cfg = LoraConfig(
            rank=_extract_attr_or_key(raw, "rank", "r", default=16),
            alpha=_extract_attr_or_key(raw, "alpha", "lora_alpha", default=None),
            dropout=_extract_attr_or_key(raw, "dropout", "lora_dropout", default=0.0),
            target_modules=targets,
            seed=_extract_attr_or_key(raw, "seed", default=None),
            train_mlp=bool(_extract_attr_or_key(raw, "train_mlp", default=True)),
            train_attn=bool(_extract_attr_or_key(raw, "train_attn", default=True)),
            train_unembed=bool(_extract_attr_or_key(raw, "train_unembed", default=False)),
            r3_mode=eff_r3,
        )
    else:
        raise ServiceValidationError(f"Unsupported lora_config type: {type(raw).__name__}")

    for mod_name in cfg.target_modules:
        lower = mod_name.lower()
        if "vision" in lower or "visual" in lower:
            raise ServiceValidationError(f"Refusing vision/visual LoRA target module: {mod_name!r}")
    if r3_mode == "replay" and cfg.dropout != 0.0:
        raise ServiceValidationError(
            f"r3_mode='replay' requires lora_config.dropout == 0.0 (got {cfg.dropout})"
        )
    return cfg, target_preset, bias


def _parse_adam_params(raw: Any) -> AdamParams:
    if raw is None:
        return AdamParams()
    if isinstance(raw, AdamParams):
        return raw
    if isinstance(raw, Mapping):
        if "grad_clip_norm" in raw:
            clip_val = raw["grad_clip_norm"]
        elif "max_grad_norm" in raw:
            clip_val = raw["max_grad_norm"]
        else:
            clip_val = 1.0
        return AdamParams(
            learning_rate=_extract_attr_or_key(raw, "learning_rate", "lr", default=1e-4),
            beta1=_extract_attr_or_key(raw, "beta1", default=0.9),
            beta2=_extract_attr_or_key(raw, "beta2", default=0.95),
            eps=_extract_attr_or_key(raw, "eps", default=1e-8),
            weight_decay=_extract_attr_or_key(raw, "weight_decay", default=0.0),
            grad_clip_norm=clip_val,
        )
    return AdamParams.from_dict(raw)


def _parse_sampling_params(raw: Any) -> SamplingParams:
    if raw is None:
        return SamplingParams()
    if isinstance(raw, SamplingParams):
        return raw
    if isinstance(raw, Mapping):
        normalized = dict(raw)
        if "max_new_tokens" in normalized and "max_tokens" not in normalized:
            normalized["max_tokens"] = normalized["max_new_tokens"]
        if normalized.get("top_k") == 0:
            normalized["top_k"] = -1
        return SamplingParams.from_dict(normalized)
    return SamplingParams.from_dict(raw)


def _extract_prompt_tokens(prompt: Any) -> tuple[int, ...]:
    if isinstance(prompt, ModelInput):
        tokens = prompt.to_ints()
    elif hasattr(prompt, "to_ints") and callable(prompt.to_ints):
        tokens = tuple(_as_strict_int(t, "prompt") for t in prompt.to_ints())
    elif isinstance(prompt, Mapping):
        if "tokens" in prompt:
            tokens = tuple(_as_strict_int(t, "prompt") for t in prompt["tokens"])
        elif "chunks" in prompt:
            tokens = ModelInput.from_dict(prompt).to_ints()
        else:
            raise ServiceValidationError("prompt mapping must contain 'tokens' or 'chunks'")
    elif isinstance(prompt, Sequence) and not isinstance(prompt, (str, bytes)):
        tokens = tuple(_as_strict_int(t, "prompt") for t in prompt)
    else:
        raise ServiceValidationError(f"Unsupported prompt type: {type(prompt).__name__}")
    if not tokens:
        raise ServiceValidationError("prompt must contain at least one token")
    if any(t < 0 for t in tokens):
        raise ServiceValidationError("prompt token IDs must be non-negative integers")
    return tokens


def _extract_tensor_field(
    loss_fn_inputs: Mapping[str, Any],
    key: str,
) -> tuple[list[float | int], tuple[int, ...] | None, str | None] | None:
    if key not in loss_fn_inputs or loss_fn_inputs[key] is None:
        return None
    val = loss_fn_inputs[key]
    if isinstance(val, TensorData):
        return list(val.data), val.shape, val.dtype
    if hasattr(val, "data") and hasattr(val, "dtype"):
        data = list(val.data)
        shape = tuple(int(s) for s in val.shape) if getattr(val, "shape", None) is not None else None
        return data, shape, str(val.dtype)
    if isinstance(val, Mapping) and "data" in val:
        data = list(val["data"])
        raw_shape = val.get("shape")
        shape = tuple(int(s) for s in raw_shape) if raw_shape is not None else None
        dtype = str(val["dtype"]) if "dtype" in val else None
        return data, shape, dtype
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
        return list(val), (len(val),), None
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return [val], (1,), None
    raise ServiceValidationError(f"Unsupported tensor field format for {key!r}")


def _extract_datum_parts(datum: Any) -> tuple[tuple[int, ...], Mapping[str, Any], Any]:
    if isinstance(datum, Datum):
        return datum.model_input.to_ints(), datum.loss_fn_inputs, None
    if isinstance(datum, Mapping):
        if "model_input" not in datum:
            raise ServiceValidationError("Datum mapping missing 'model_input'")
        tokens = _extract_prompt_tokens(datum["model_input"])
        lfi = datum.get("loss_fn_inputs")
        if not isinstance(lfi, Mapping):
            raise ServiceValidationError("Datum mapping missing 'loss_fn_inputs' mapping")
        return tokens, lfi, datum.get("routed_experts")
    if not hasattr(datum, "model_input") or not hasattr(datum, "loss_fn_inputs"):
        raise ServiceValidationError(f"Unsupported datum type: {type(datum).__name__}")
    tokens = _extract_prompt_tokens(datum.model_input)
    lfi = datum.loss_fn_inputs
    if not isinstance(lfi, Mapping):
        raise ServiceValidationError("Datum.loss_fn_inputs must be a mapping")
    return tokens, lfi, getattr(datum, "routed_experts", None)


def _derive_checkpoint_id(checkpoint_dir: Path, name: str, explicit_id: str | None) -> str:
    if explicit_id is not None and is_safe_id(explicit_id):
        return explicit_id
    dir_name = checkpoint_dir.name
    if is_safe_id(dir_name):
        return dir_name
    slug = _SLUG_RE.sub("_", name.strip()).strip(".")[:64] or "ckpt"
    return slug if is_safe_id(slug) else "ckpt"


def verify_checkpoint_directory(
    checkpoint_dir: str | Path,
    *,
    expected_manifest: Mapping[str, Any] | None = None,
    expected_kind: str | None = None,
) -> tuple[dict[str, Any], dict[str, bytes], str]:
    """Verify a checkpoint directory strictly via ``nlop.service.checkpoints.verify_checkpoint_dir``.

    Checks path safety, symlink bans, ``O_NOFOLLOW`` file reads, exact file set,
    per-file SHA-256 digests, and optional caller-provided ``manifest_sha256`` /
    ``files`` BEFORE any tensor deserialization runs.
    """
    exp_sha: str | None = None
    if expected_manifest is not None:
        raw_sha = expected_manifest.get("manifest_sha256")
        if raw_sha is not None:
            exp_sha = str(raw_sha)

    manifest, contents = verify_checkpoint_dir(
        checkpoint_dir,
        expected_manifest_sha256=exp_sha,
        expected_kind=expected_kind,
    )
    if expected_manifest is not None and isinstance(expected_manifest.get("files"), Mapping):
        exp_files = expected_manifest["files"]
        actual_files = manifest.get("files", {})
        if set(exp_files) != set(actual_files):
            raise CheckpointIntegrityError("Checkpoint file list disagrees with caller manifest")
        for rel, exp_entry in exp_files.items():
            exp_dig = exp_entry if isinstance(exp_entry, str) else exp_entry.get("sha256")
            if not isinstance(exp_dig, str) or not hmac.compare_digest(
                str(actual_files[rel]), exp_dig
            ):
                raise CheckpointIntegrityError(
                    f"Checkpoint digest for {rel!r} disagrees with caller manifest"
                )
    return manifest, contents, str(manifest["manifest_sha256"])


# ---------------------------------------------------------------------------
# Lazy ML runtime helpers (NEVER invoked at module import time)
# ---------------------------------------------------------------------------


def _require_torch() -> Any:
    try:
        import torch

        return torch
    except ImportError as exc:
        raise ServiceUnavailableError(
            "PyTorch is required for TorchLoRAEngine; install PyTorch or use --engine reference"
        ) from exc


def _require_safetensors_torch() -> Any:
    try:
        from safetensors import torch as st_torch

        return st_torch
    except ImportError as exc:
        raise ServiceUnavailableError(
            "safetensors is required for zero-pickle checkpoints; install nonlocally-operator[train]"
        ) from exc


def _model_supports_kwarg(model: Any, kwarg: str) -> bool:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    for candidate in (base, model):
        forward = getattr(candidate, "forward", None)
        if callable(forward):
            try:
                sig = inspect.signature(forward)
            except (TypeError, ValueError):
                continue
            if kwarg in sig.parameters:
                return True
    return False


def _infer_vocab_size(model: Any) -> int | None:
    cfg = getattr(model, "config", None)
    if cfg is not None:
        for obj in (getattr(cfg, "text_config", None), cfg):
            vs = getattr(obj, "vocab_size", None)
            if isinstance(vs, int) and not isinstance(vs, bool) and vs > 0:
                return vs
    lm_head = getattr(model, "lm_head", None)
    out_f = getattr(lm_head, "out_features", None)
    if isinstance(out_f, int) and not isinstance(out_f, bool) and out_f > 0:
        return out_f
    return None


def _extract_logits(outputs: Any) -> Any:
    if hasattr(outputs, "logits"):
        return outputs.logits
    if isinstance(outputs, Mapping) and "logits" in outputs:
        return outputs["logits"]
    if isinstance(outputs, tuple) and outputs:
        return outputs[0]
    return outputs


def _default_vllm_http_transport(
    method: str,
    url: str,
    headers: dict[str, str],
    body: bytes | None,
    timeout: float,
) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), resp.read()
    except urllib.error.HTTPError as exc:
        payload = exc.read() if exc.fp is not None else b""
        return int(exc.code), payload
    except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as exc:
        raise ServiceUnavailableError(
            f"vLLM worker transport error for {method} {url}: {exc}"
        ) from exc


def _capture_rng_json(torch: Any) -> dict[str, Any]:
    """Serialize Python & Torch CPU/CUDA RNG states into pure JSON (zero pickle)."""
    cpu_state = torch.get_rng_state().detach().cpu().contiguous()
    cpu_bytes = bytes(int(b) for b in cpu_state.tolist())
    cuda_states: list[str] = []
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        for state_tensor in torch.cuda.get_rng_state_all():
            raw = bytes(int(b) for b in state_tensor.detach().cpu().contiguous().tolist())
            cuda_states.append(base64.b64encode(raw).decode("ascii"))
    return {
        "python": normalize_json_value(random.getstate()),
        "torch_cpu_b64": base64.b64encode(cpu_bytes).decode("ascii"),
        "torch_cuda_b64": cuda_states,
    }


def _validate_and_decode_rng_json(
    torch: Any,
    rng_doc: Mapping[str, Any],
) -> tuple[tuple[Any, ...], Any, list[Any]]:
    """Validate RNG JSON on disposable generators BEFORE mutating global RNG state."""
    try:
        py_state = tuple_tree(rng_doc["python"])
        random.Random().setstate(py_state)
        cpu_raw = base64.b64decode(str(rng_doc["torch_cpu_b64"]).encode("ascii"), validate=True)
        cpu_tensor = torch.tensor(list(cpu_raw), dtype=torch.uint8)
        torch.Generator(device="cpu").set_state(cpu_tensor)

        raw_cuda = rng_doc.get("torch_cuda_b64", [])
        if not isinstance(raw_cuda, list):
            raise ValueError("torch_cuda_b64 must be a list")
        cuda_tensors: list[Any] = []
        cuda_count = (
            torch.cuda.device_count()
            if (torch.cuda.is_available() and torch.cuda.is_initialized())
            else 0
        )
        if raw_cuda and len(raw_cuda) != cuda_count:
            raise ValueError(
                f"CUDA RNG device count mismatch: checkpoint has {len(raw_cuda)}, "
                f"live has {cuda_count}"
            )
        for dev_idx, b64_item in enumerate(raw_cuda):
            c_raw = base64.b64decode(str(b64_item).encode("ascii"), validate=True)
            c_tensor = torch.tensor(list(c_raw), dtype=torch.uint8)
            torch.Generator(device=f"cuda:{dev_idx}").set_state(c_tensor)
            cuda_tensors.append(c_tensor)
    except Exception as exc:
        raise CheckpointIntegrityError(f"Invalid or incompatible RNG state: {exc}") from exc
    return py_state, cpu_tensor, cuda_tensors


def _serialize_optimizer_safetensors(
    torch: Any,
    st_torch: Any,
    optimizer: Any,
) -> tuple[bytes, dict[str, Any]]:
    """Serialize ``optimizer.state_dict()`` losslessly into zero-pickle safetensors + JSON."""
    sd = optimizer.state_dict()
    tensors: dict[str, Any] = {}
    state_meta: dict[str, dict[str, Any]] = {}

    for param_idx, pstate in sd.get("state", {}).items():
        idx_str = str(int(param_idx))
        entry_meta: dict[str, Any] = {}
        for key, val in pstate.items():
            if isinstance(val, torch.Tensor):
                tkey = f"p{idx_str}.{key}"
                tensors[tkey] = val.detach().cpu().contiguous().clone()
                entry_meta[str(key)] = {
                    "kind": "tensor",
                    "tensor_key": tkey,
                    "shape": list(val.shape),
                    "dtype": str(val.dtype),
                }
            else:
                entry_meta[str(key)] = {"kind": "scalar", "value": normalize_json_value(val)}
        state_meta[idx_str] = entry_meta

    param_groups_meta = [normalize_json_value(group) for group in sd.get("param_groups", [])]
    opt_bytes = bytes(st_torch.save(tensors))
    opt_meta = {
        "optimizer_class": f"{type(optimizer).__module__}.{type(optimizer).__qualname__}",
        "param_groups": param_groups_meta,
        "state": state_meta,
        "tensor_count": len(tensors),
    }
    return opt_bytes, opt_meta


def _deserialize_optimizer_safetensors(
    st_torch: Any,
    opt_bytes: bytes,
    opt_meta: Mapping[str, Any],
) -> dict[str, Any]:
    """Reconstruct ``optimizer.state_dict()`` strictly from verified safetensors bytes + JSON."""
    try:
        loaded_tensors = st_torch.load(opt_bytes)
    except Exception as exc:
        raise CheckpointIntegrityError(
            f"Failed to deserialize optimizer.safetensors: {exc}"
        ) from exc

    raw_groups = opt_meta.get("param_groups")
    raw_state = opt_meta.get("state")
    if not isinstance(raw_groups, list) or not isinstance(raw_state, Mapping):
        raise CheckpointIntegrityError("Malformed optimizer metadata in state.json")

    reconstructed_groups: list[dict[str, Any]] = []
    for grp in raw_groups:
        if not isinstance(grp, Mapping):
            raise CheckpointIntegrityError("Malformed optimizer param_group entry")
        gdict = dict(grp)
        if "betas" in gdict and isinstance(gdict["betas"], list):
            gdict["betas"] = tuple(float(b) for b in gdict["betas"])
        reconstructed_groups.append(gdict)

    reconstructed_state: dict[int, dict[str, Any]] = {}
    used_keys: set[str] = set()
    for idx_str, entry_meta in raw_state.items():
        try:
            idx = int(idx_str)
        except ValueError as exc:
            raise CheckpointIntegrityError(
                f"Invalid optimizer param index: {idx_str!r}"
            ) from exc
        if not isinstance(entry_meta, Mapping):
            raise CheckpointIntegrityError(f"Malformed optimizer state for param {idx}")
        pstate: dict[str, Any] = {}
        for key, spec in entry_meta.items():
            if not isinstance(spec, Mapping) or "kind" not in spec:
                raise CheckpointIntegrityError(f"Malformed optimizer state field {key!r}")
            if spec["kind"] == "tensor":
                tkey = spec.get("tensor_key")
                if not isinstance(tkey, str) or tkey not in loaded_tensors:
                    raise CheckpointIntegrityError(
                        f"Missing tensor {tkey!r} in optimizer.safetensors"
                    )
                tensor = loaded_tensors[tkey]
                expected_shape = spec.get("shape")
                if expected_shape is not None and list(tensor.shape) != list(expected_shape):
                    raise CheckpointIntegrityError(
                        f"Optimizer tensor {tkey!r} shape mismatch: "
                        f"expected {expected_shape}, got {list(tensor.shape)}"
                    )
                pstate[str(key)] = tensor
                used_keys.add(tkey)
            elif spec["kind"] == "scalar":
                pstate[str(key)] = spec.get("value")
            else:
                raise CheckpointIntegrityError(f"Unknown optimizer state kind: {spec['kind']!r}")
        reconstructed_state[idx] = pstate

    if used_keys != set(loaded_tensors):
        raise CheckpointIntegrityError(
            "optimizer.safetensors contains unexpected unreferenced tensors"
        )
    return {"state": reconstructed_state, "param_groups": reconstructed_groups}


def _extract_adapter_state_and_config(
    model: Any,
    trainable_params: Sequence[tuple[str, Any]],
    lora_config: LoraConfig,
    *,
    bias: str = "none",
) -> tuple[dict[str, Any], dict[str, Any], bool]:
    """Return ``(adapter_state_dict_cpu, adapter_config_dict, is_peft_model)``."""
    peft_configs = getattr(model, "peft_config", None)
    if isinstance(peft_configs, Mapping) and peft_configs:
        import peft

        adapter_name = next(iter(peft_configs))
        raw_sd = peft.get_peft_model_state_dict(model, adapter_name=adapter_name)
        adapter_sd = {
            str(name): tensor.detach().cpu().contiguous().clone()
            for name, tensor in raw_sd.items()
        }
        cfg = normalize_json_value(peft_configs[adapter_name].to_dict())
        cfg["inference_mode"] = True
        return adapter_sd, cfg, True

    adapter_sd = {
        str(name): param.detach().cpu().contiguous().clone()
        for name, param in trainable_params
    }
    inferred_targets = sorted(
        {name.rsplit(".lora_", 1)[0] if ".lora_" in name else name for name in adapter_sd}
    )
    alpha_val = float(lora_config.alpha) if lora_config.alpha is not None else float(2 * lora_config.rank)
    cfg = {
        "peft_type": "LORA",
        "r": int(lora_config.rank),
        "lora_alpha": alpha_val,
        "lora_dropout": float(lora_config.dropout),
        "bias": bias,
        "target_modules": (
            list(lora_config.target_modules)
            if lora_config.target_modules
            else inferred_targets
        ),
        "inference_mode": True,
        "custom_factory": True,
    }
    return adapter_sd, cfg, False


def _apply_verified_adapter_weights(
    torch: Any,
    model: Any,
    trainable_params: Sequence[tuple[str, Any]],
    loaded_tensors: Mapping[str, Any],
) -> None:
    """Validate and copy verified adapter tensors onto ``model`` atomically."""
    peft_configs = getattr(model, "peft_config", None)
    if isinstance(peft_configs, Mapping) and peft_configs:
        import peft

        adapter_name = next(iter(peft_configs))
        current = peft.get_peft_model_state_dict(model, adapter_name=adapter_name)
        if set(loaded_tensors) != set(current):
            raise CheckpointIntegrityError("Adapter tensor keys differ from the live PEFT model")
        for key, tensor in loaded_tensors.items():
            if tensor.shape != current[key].shape:
                raise CheckpointIntegrityError(
                    f"Adapter tensor shape mismatch for {key!r}: "
                    f"{tuple(tensor.shape)} vs {tuple(current[key].shape)}"
                )
        peft.set_peft_model_state_dict(model, dict(loaded_tensors), adapter_name=adapter_name)
        return

    named = dict(trainable_params)
    if set(loaded_tensors) != set(named):
        raise CheckpointIntegrityError(
            "Adapter tensor keys differ from live model trainable parameters"
        )
    for name, tensor in loaded_tensors.items():
        if tensor.shape != named[name].shape:
            raise CheckpointIntegrityError(
                f"Adapter tensor shape mismatch for {name!r}: "
                f"{tuple(tensor.shape)} vs {tuple(named[name].shape)}"
            )
    with torch.no_grad():
        for name, param in trainable_params:
            param.copy_(loaded_tensors[name].to(device=param.device, dtype=param.dtype))


# ---------------------------------------------------------------------------
# Internal model & sampler slots
# ---------------------------------------------------------------------------


@dataclass
class _TorchModelSlot:
    model_id: str
    base_model: str
    model_family_name: str
    family: ModelFamilyAdapter | None
    moe_layout: MoERoutingLayout | None
    r3_mode: str
    r3: CheckpointSafeR3 | None
    lora_config: LoraConfig
    lora_bias: str
    device: str
    model: Any
    tokenizer: Any
    optimizer: Any
    trainable_params: list[tuple[str, Any]]
    gradient_checkpointing_active: bool
    is_custom_factory: bool
    vocab_size: int | None = None
    step: int = 0
    weight_version: int = 0
    accumulated_microbatches: int = 0
    has_pending_grads: bool = False
    sampler_snapshot_count: int = 0
    created_at: float = field(default_factory=time.time)
    lock: threading.RLock = field(default_factory=threading.RLock)


@dataclass
class _TorchSamplerSlot:
    sampler_id: str
    base_model: str
    adapter_dir: str | None
    mode: Literal["colocated", "vllm_http"]
    device: str
    model: Any = None
    tokenizer: Any = None
    family: ModelFamilyAdapter | None = None
    moe_layout: MoERoutingLayout | None = None
    r3: CheckpointSafeR3 | None = None
    model_id: str | None = None
    checkpoint_uri: str | None = None
    weight_version: int = 0
    manifest_sha256: str | None = None
    vllm_url: str | None = None
    vllm_api_key: str | None = None
    vllm_timeout_s: float = 300.0
    vllm_model_name: str | None = None
    created_at: float = field(default_factory=time.time)
    lock: threading.RLock = field(default_factory=threading.RLock)


# ---------------------------------------------------------------------------
# TorchLoRAEngine implementation
# ---------------------------------------------------------------------------


class TorchLoRAEngine:
    """Real GPU/CPU PyTorch LoRA training and sampling backend for ``nlop-service``.

    Implements :class:`nlop.service.engine_base.TrainingBackendEngine`:
    - Full HuggingFace / PEFT / FP8 / MoE / ``CheckpointSafeR3`` execution on CUDA.
    - Injectable ``model_factory(base_model, lora_config, device)`` hook for fast
      real-autograd CPU testing with tiny ``nn.Module`` LoRA models.
    - All six service losses: ``cross_entropy``, ``importance_sampling``, ``ppo``,
      ``dr_grpo``, ``cispo``, and ``dpo``.
    - Zero-pickle ``.safetensors`` + JSON ``nlop-checkpoint-v1`` state checkpoints
      with pre-load SHA-256 verification.
    - Colocated HF sampling AND external loopback vLLM worker sampling.
    """

    def __init__(
        self,
        *,
        device: str | None = None,
        dtype: str = "auto",
        model_factory: Callable[[str, LoraConfig, str], Any] | None = None,
        gradient_checkpointing: bool | None = None,
        completion_only_logits: Literal["auto", "on", "off"] = "auto",
        vllm_http_transport: Callable[..., tuple[int, bytes]] | None = None,
        router_predicate: Callable[[str, Any], bool] | None = None,
        max_models: int = 8,
        max_samplers: int = 16,
        max_batch_size: int = 64,
        max_sequence_length: int = 32768,
    ) -> None:
        if dtype not in ("auto", "bfloat16", "float32", "float16"):
            raise ServiceValidationError(f"Unsupported dtype: {dtype!r}")
        if completion_only_logits not in ("auto", "on", "off"):
            raise ServiceValidationError(
                f"Unsupported completion_only_logits mode: {completion_only_logits!r}"
            )
        self._configured_device = device
        self._dtype_name = dtype
        self._model_factory = model_factory
        self._gradient_checkpointing_opt = gradient_checkpointing
        self._completion_only_logits = completion_only_logits
        self._vllm_http_transport = vllm_http_transport or _default_vllm_http_transport
        self._router_predicate = router_predicate
        self._max_models = _validate_positive_int(max_models, "max_models")
        self._max_samplers = _validate_positive_int(max_samplers, "max_samplers")
        self._max_batch_size = _validate_positive_int(max_batch_size, "max_batch_size")
        self._max_sequence_length = _validate_positive_int(
            max_sequence_length, "max_sequence_length"
        )

        self._lock = threading.RLock()
        self._models: dict[str, _TorchModelSlot] = {}
        self._samplers: dict[str, _TorchSamplerSlot] = {}
        self._sampler_snapshots: dict[str, dict[str, Any]] = {}
        self._closed = False

    def __enter__(self) -> TorchLoRAEngine:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.shutdown()

    # ------------------------------------------------------------------
    # Capabilities & inspection
    # ------------------------------------------------------------------

    def _resolve_device(self, torch: Any) -> str:
        if self._configured_device is not None:
            return self._configured_device
        if torch.cuda.is_available():
            return "cuda:0"
        return "cpu"

    def _resolve_torch_dtype(self, torch: Any, device: str) -> Any:
        if self._dtype_name == "float32":
            return torch.float32
        if self._dtype_name == "bfloat16":
            return torch.bfloat16
        if self._dtype_name == "float16":
            return torch.float16
        if (
            device.startswith("cuda")
            and torch.cuda.is_available()
            and torch.cuda.is_bf16_supported()
        ):
            return torch.bfloat16
        return torch.float32

    def capabilities(self) -> ServerCapabilities:
        torch_mod = sys.modules.get("torch")
        torch_available = (
            True if torch_mod is not None else importlib.util.find_spec("torch") is not None
        )
        cuda_available = False
        device_count = 0
        bf16_supported = False
        device = self._configured_device or "cpu"
        if torch_mod is not None:
            cuda_available = bool(torch_mod.cuda.is_available())
            device_count = int(torch_mod.cuda.device_count()) if cuda_available else 0
            bf16_supported = bool(cuda_available and torch_mod.cuda.is_bf16_supported())
            device = self._resolve_device(torch_mod)
        elif torch_available and self._configured_device is None:
            device = "auto"

        return ServerCapabilities(
            protocol_version=SERVICE_PROTOCOL_VERSION,
            engine_name="torch",
            supported_models=("*",),
            supported_loss_fns=SUPPORTED_LOSS_FNS,
            supports_r3_replay=True,
            supports_multimodal=False,
            supports_uds=True,
            supports_blob_refs=True,
            max_batch_size=self._max_batch_size,
            max_sequence_length=self._max_sequence_length,
            extra={
                "torch_available": torch_available,
                "cuda_available": cuda_available,
                "device": device,
                "device_count": device_count,
                "bf16_supported": bf16_supported,
                "supports_vllm_export": True,
                "supports_vllm_sampler": True,
                "supported_model_families": list(MODEL_FAMILIES),
                "checkpoint_format": "safetensors",
            },
        )

    def list_sampler_snapshots(self) -> list[dict[str, Any]]:
        with self._lock:
            return [copy.deepcopy(v) for v in self._sampler_snapshots.values()]

    def _get_model_slot(self, model_id: str) -> _TorchModelSlot:
        with self._lock:
            if self._closed:
                raise ServiceUnavailableError("TorchLoRAEngine has been shut down")
            slot = self._models.get(model_id)
            if slot is None:
                raise KeyError(f"Unknown model_id: {model_id!r}")
            return slot

    def _get_sampler_slot(self, sampler_id: str) -> _TorchSamplerSlot:
        with self._lock:
            if self._closed:
                raise ServiceUnavailableError("TorchLoRAEngine has been shut down")
            slot = self._samplers.get(sampler_id)
            if slot is None:
                raise KeyError(f"Unknown sampler_id: {sampler_id!r}")
            return slot

    # ------------------------------------------------------------------
    # Model lifecycle: create_model / close_model
    # ------------------------------------------------------------------

    def create_model(
        self,
        model_id: str,
        base_model: str,
        lora_config: LoraConfig | Mapping[str, Any],
        *,
        model_family: str = "auto",
        r3_mode: str = "off",
        init_checkpoint_dir: str | Path | None = None,
        seed: int | None = None,
        revision: str | None = None,
        fp8_mode: str = "auto",
        attn_implementation: str = "auto",
        gradient_checkpointing: bool | None = None,
    ) -> ModelMetadata:
        _validate_identifier(model_id, "model_id")
        if not isinstance(base_model, str) or not base_model.strip():
            raise ServiceValidationError("base_model must be a non-empty string")
        if r3_mode not in ("off", "replay"):
            raise ServiceValidationError(
                f"Unsupported r3_mode: {r3_mode!r}; expected 'off' or 'replay'"
            )
        if model_family != "auto" and model_family not in MODEL_FAMILIES:
            raise ServiceValidationError(
                f"Unsupported model_family: {model_family!r}; expected one of {MODEL_FAMILIES}"
            )
        parsed_lora, target_preset, lora_bias = _parse_lora_config(lora_config, r3_mode=r3_mode)
        effective_r3_req = (
            "replay" if (r3_mode == "replay" or parsed_lora.r3_mode == "replay") else "off"
        )
        effective_seed = seed if seed is not None else parsed_lora.seed
        if effective_seed is not None:
            _validate_positive_int(effective_seed, "seed", min_val=0)

        with self._lock:
            if self._closed:
                raise ServiceUnavailableError("TorchLoRAEngine has been shut down")
            if model_id in self._models:
                raise ServiceValidationError(f"model_id already exists: {model_id!r}")
            if len(self._models) >= self._max_models:
                raise ServiceUnavailableError(
                    f"Maximum active models reached ({self._max_models}); close a model first"
                )

        torch = _require_torch()
        device = self._resolve_device(torch)
        if effective_seed is not None:
            random.seed(effective_seed)
            torch.manual_seed(effective_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(effective_seed)

        tokenizer: Any = None
        family: ModelFamilyAdapter | None = None
        moe_layout: MoERoutingLayout | None = None
        router_pred = self._router_predicate
        use_gc_pref = (
            gradient_checkpointing
            if gradient_checkpointing is not None
            else self._gradient_checkpointing_opt
        )
        is_custom_factory = self._model_factory is not None

        if self._model_factory is not None:
            built = self._model_factory(base_model, parsed_lora, device)
            if isinstance(built, Mapping):
                model = built["model"]
                tokenizer = built.get("tokenizer")
                raw_fam = built.get("family")
                if raw_fam is not None:
                    family = resolve_model_family(raw_fam)
                moe_layout = built.get("moe_layout")
                if built.get("router_predicate") is not None:
                    router_pred = built["router_predicate"]
                if use_gc_pref is None and "gradient_checkpointing" in built:
                    use_gc_pref = bool(built["gradient_checkpointing"])
            elif isinstance(built, tuple) and len(built) == 2:
                model, tokenizer = built
            else:
                model = built
            if hasattr(model, "to"):
                model = model.to(device)
            if model_family != "auto" and family is None:
                family = resolve_model_family(model_family)
            effective_r3_mode = effective_r3_req
            if family is not None and not family.is_moe:
                effective_r3_mode = resolve_effective_r3_mode(effective_r3_req, family)
            use_gc = bool(use_gc_pref) if use_gc_pref is not None else False
            if use_gc and hasattr(model, "gradient_checkpointing_enable"):
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
        else:
            model, tokenizer, family, moe_layout, effective_r3_mode, use_gc = (
                self._load_hf_peft_model(
                    torch=torch,
                    base_model=base_model,
                    lora_config=parsed_lora,
                    target_preset=target_preset,
                    lora_bias=lora_bias,
                    model_family=model_family,
                    r3_mode=effective_r3_req,
                    device=device,
                    revision=revision,
                    fp8_mode=fp8_mode,
                    attn_implementation=attn_implementation,
                    gradient_checkpointing=use_gc_pref,
                )
            )

        if effective_r3_mode == "replay" or use_gc:
            if parsed_lora.dropout != 0.0:
                raise ServiceValidationError(
                    "Zero LoRA dropout is required when R3 replay or gradient checkpointing is active"
                )
            assert_zero_lora_dropout(model)

        trainable_params = [
            (name, param)
            for name, param in model.named_parameters()
            if param.requires_grad
        ]
        if not trainable_params:
            raise ServiceValidationError("Created model has zero trainable parameters")

        if not is_custom_factory:
            if any(
                "lora_" not in name or "vision" in name.lower() or "visual" in name.lower()
                for name, _ in trainable_params
            ):
                raise ServiceValidationError(
                    "Trainable-parameter invariant failed: only language LoRA parameters may train"
                )

        r3: CheckpointSafeR3 | None = None
        if effective_r3_mode == "replay":
            r3_router_names = (
                family.router_class_names if family is not None else DEFAULT_ROUTER_CLASS_NAMES
            )
            r3 = CheckpointSafeR3(
                model,
                router_class_names=r3_router_names,
                router_predicate=router_pred,
                require_routers=False,
                scoring_func=family.r3_scoring_func if family is not None else "sigmoid",
                cast_weights_to_logits_dtype=(
                    family.r3_cast_weights_to_logits_dtype if family is not None else False
                ),
                norm_topk_prob=family.r3_norm_topk_prob if family is not None else True,
            )

        optimizer = torch.optim.AdamW(
            [p for _, p in trainable_params],
            lr=1e-4,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=0.0,
        )

        final_lora = LoraConfig(
            rank=parsed_lora.rank,
            alpha=parsed_lora.alpha,
            dropout=parsed_lora.dropout,
            target_modules=parsed_lora.target_modules,
            seed=parsed_lora.seed,
            train_mlp=parsed_lora.train_mlp,
            train_attn=parsed_lora.train_attn,
            train_unembed=parsed_lora.train_unembed,
            r3_mode="replay" if effective_r3_mode == "replay" else "off",
        )

        slot = _TorchModelSlot(
            model_id=model_id,
            base_model=base_model,
            model_family_name=family.name if family is not None else model_family,
            family=family,
            moe_layout=(
                moe_layout
                if moe_layout is not None
                else (family.build_moe_layout(getattr(model, "config", None)) if family else None)
            ),
            r3_mode=effective_r3_mode,
            r3=r3,
            lora_config=final_lora,
            lora_bias=lora_bias,
            device=device,
            model=model,
            tokenizer=tokenizer,
            optimizer=optimizer,
            trainable_params=trainable_params,
            gradient_checkpointing_active=use_gc,
            is_custom_factory=is_custom_factory,
            vocab_size=_infer_vocab_size(model),
        )

        with self._lock:
            if model_id in self._models:
                self._release_model_slot(slot)
                raise ServiceValidationError(f"model_id already exists: {model_id!r}")
            self._models[model_id] = slot

        if init_checkpoint_dir is not None:
            try:
                verified_manifest, _, _ = verify_checkpoint_directory(init_checkpoint_dir)
                has_opt = "optimizer.safetensors" in verified_manifest.get("files", {})
                return self.load_state(
                    model_id,
                    init_checkpoint_dir,
                    manifest=verified_manifest,
                    load_optimizer=has_opt,
                )
            except BaseException:
                self.close_model(model_id)
                raise

        return self._build_model_metadata(slot)

    def _load_hf_peft_model(
        self,
        *,
        torch: Any,
        base_model: str,
        lora_config: LoraConfig,
        target_preset: str,
        lora_bias: str,
        model_family: str,
        r3_mode: str,
        device: str,
        revision: str | None,
        fp8_mode: str,
        attn_implementation: str,
        gradient_checkpointing: bool | None,
    ) -> tuple[Any, Any, ModelFamilyAdapter | None, MoERoutingLayout | None, str, bool]:
        import transformers
        from peft import LoraConfig as PeftLoraConfig
        from peft import get_peft_model
        from transformers import (
            AutoConfig,
            AutoModelForCausalLM,
            AutoModelForImageTextToText,
            AutoTokenizer,
        )

        cfg_kwargs: dict[str, Any] = {"trust_remote_code": False}
        if revision is not None:
            cfg_kwargs["revision"] = revision
        config = AutoConfig.from_pretrained(base_model, **cfg_kwargs)
        vision = hasattr(config, "vision_config")
        family = (
            resolve_model_family(model_family, config=config)
            if model_family != "auto"
            else detect_model_family(config)
        )
        effective_r3 = (
            resolve_effective_r3_mode(r3_mode, family) if family is not None else r3_mode
        )
        if attn_implementation == "auto" and family is not None and family.is_inkling:
            resolved_attn = family.default_attn_implementation
        else:
            resolved_attn = resolve_attn_implementation(attn_implementation, config)

        torch_dtype = self._resolve_torch_dtype(torch, device)
        tf_major = int(str(getattr(transformers, "__version__", "4")).split(".", 1)[0])
        dtype_kwarg = {"dtype": torch_dtype} if tf_major >= 5 else {"torch_dtype": torch_dtype}
        quant_config, _resolved_fp8 = build_fp8_quantization_config(fp8_mode, config)

        load_kwargs: dict[str, Any] = {
            "attn_implementation": resolved_attn,
            "trust_remote_code": False,
            **dtype_kwarg,
        }
        if revision is not None:
            load_kwargs["revision"] = revision
        if device.startswith("cuda"):
            load_kwargs["device_map"] = {"": device}
        if quant_config is not None:
            load_kwargs["quantization_config"] = quant_config

        loader = AutoModelForImageTextToText if vision else AutoModelForCausalLM
        base = loader.from_pretrained(base_model, **load_kwargs)
        if not device.startswith("cuda"):
            base = base.to(device)
        if hasattr(base, "config") and hasattr(base.config, "use_cache"):
            base.config.use_cache = False

        if lora_config.target_modules:
            target_modules = list(lora_config.target_modules)
        else:
            preset = (
                family.default_lora_preset
                if target_preset == "auto" and family is not None
                else target_preset
            )
            target_modules, _ = select_lora_target_modules(base, preset=preset, config=config)

        alpha_val = (
            float(lora_config.alpha)
            if lora_config.alpha is not None
            else float(2 * lora_config.rank)
        )
        peft_cfg = PeftLoraConfig(
            r=int(lora_config.rank),
            lora_alpha=int(round(alpha_val)),
            lora_dropout=float(lora_config.dropout),
            target_modules=target_modules,
            bias=lora_bias,
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base, peft_cfg)

        use_gc = (
            bool(gradient_checkpointing)
            if gradient_checkpointing is not None
            else (device.startswith("cuda") and lora_config.dropout == 0.0)
        )
        if use_gc:
            assert_zero_lora_dropout(model)
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()

        tokenizer = AutoTokenizer.from_pretrained(base_model, **cfg_kwargs)
        moe_layout = family.build_moe_layout(config) if family is not None else None
        return model, tokenizer, family, moe_layout, effective_r3, use_gc

    def _build_model_metadata(self, slot: _TorchModelSlot) -> ModelMetadata:
        trainable_count = sum(int(p.numel()) for _, p in slot.trainable_params)
        total_count = sum(int(p.numel()) for p in slot.model.parameters())
        return ModelMetadata(
            model_id=slot.model_id,
            base_model=slot.base_model,
            lora_config=slot.lora_config,
            model_family=slot.model_family_name,
            r3_mode=slot.r3_mode,
            step=slot.step,
            weight_version=slot.weight_version,
            vocab_size=slot.vocab_size,
            extra={
                "trainable_parameters": trainable_count,
                "total_parameters": total_count,
                "device": slot.device,
                "checkpoint_format": "safetensors",
            },
        )

    def _release_model_slot(self, slot: _TorchModelSlot) -> None:
        with slot.lock:
            try:
                if slot.r3 is not None:
                    with contextlib.suppress(Exception):
                        slot.r3.remove()
                if slot.optimizer is not None:
                    with contextlib.suppress(Exception):
                        slot.optimizer.zero_grad(set_to_none=True)
                    with contextlib.suppress(Exception):
                        slot.optimizer.state.clear()
                if slot.model is not None:
                    with contextlib.suppress(Exception):
                        for param in slot.model.parameters():
                            param.grad = None
            finally:
                slot.r3 = None
                slot.optimizer = None
                slot.trainable_params = []
                slot.model = None
                slot.tokenizer = None
                gc.collect()
                torch_mod = sys.modules.get("torch")
                if torch_mod is not None and torch_mod.cuda.is_available():
                    with contextlib.suppress(Exception):
                        torch_mod.cuda.empty_cache()

    def _release_sampler_slot(self, slot: _TorchSamplerSlot) -> None:
        with slot.lock:
            try:
                if slot.r3 is not None:
                    with contextlib.suppress(Exception):
                        slot.r3.remove()
            finally:
                slot.r3 = None
                slot.model = None
                slot.tokenizer = None
                gc.collect()
                torch_mod = sys.modules.get("torch")
                if torch_mod is not None and torch_mod.cuda.is_available():
                    with contextlib.suppress(Exception):
                        torch_mod.cuda.empty_cache()

    def close_model(self, model_id: str) -> None:
        with self._lock:
            slot = self._models.pop(model_id, None)
        if slot is None:
            raise KeyError(f"Unknown model_id: {model_id!r}")
        self._release_model_slot(slot)

    def close_sampler(self, sampler_id: str) -> None:
        with self._lock:
            slot = self._samplers.pop(sampler_id, None)
        if slot is None:
            raise KeyError(f"Unknown sampler_id: {sampler_id!r}")
        self._release_sampler_slot(slot)

    def shutdown(self) -> None:
        with self._lock:
            self._closed = True
            models = list(self._models.values())
            samplers = list(self._samplers.values())
            self._models.clear()
            self._samplers.clear()
        try:
            for slot in models:
                self._release_model_slot(slot)
            for sslot in samplers:
                self._release_sampler_slot(sslot)
        finally:
            gc.collect()
            torch_mod = sys.modules.get("torch")
            if torch_mod is not None and torch_mod.cuda.is_available():
                with contextlib.suppress(Exception):
                    torch_mod.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Forward & Forward-Backward (all 6 losses + R3 + transactional grads)
    # ------------------------------------------------------------------

    def forward(
        self,
        model_id: str,
        datums: Sequence[Any],
        loss_fn: str,
        loss_fn_config: Mapping[str, Any] | None = None,
    ) -> ForwardBackwardOutput:
        slot = self._get_model_slot(model_id)
        torch = _require_torch()
        with slot.lock:
            was_training = bool(getattr(slot.model, "training", False))
            if hasattr(slot.model, "eval"):
                slot.model.eval()
            try:
                # Strictly torch.no_grad(), never torch.inference_mode().
                with torch.no_grad():
                    return self._run_loss_pass(
                        torch=torch,
                        slot=slot,
                        datums=datums,
                        loss_fn=loss_fn,
                        loss_fn_config=loss_fn_config,
                        backward=False,
                    )
            finally:
                if was_training and hasattr(slot.model, "train"):
                    slot.model.train()

    def forward_backward(
        self,
        model_id: str,
        datums: Sequence[Any],
        loss_fn: str,
        loss_fn_config: Mapping[str, Any] | None = None,
    ) -> ForwardBackwardOutput:
        slot = self._get_model_slot(model_id)
        torch = _require_torch()
        with slot.lock:
            if slot.r3_mode == "replay" or slot.gradient_checkpointing_active:
                assert_zero_lora_dropout(slot.model)

            was_training = bool(getattr(slot.model, "training", False))
            if hasattr(slot.model, "train"):
                slot.model.train()

            # Snapshot existing accumulated grads by reference (zero copy) and clear
            # param.grad so this call executes transactionally.
            saved_grads = [param.grad for _, param in slot.trainable_params]
            for _, param in slot.trainable_params:
                param.grad = None

            try:
                result = self._run_loss_pass(
                    torch=torch,
                    slot=slot,
                    datums=datums,
                    loss_fn=loss_fn,
                    loss_fn_config=loss_fn_config,
                    backward=True,
                )
                for pname, param in slot.trainable_params:
                    if param.grad is not None and not bool(torch.isfinite(param.grad).all()):
                        raise ServiceValidationError(
                            f"Non-finite gradient detected on parameter {pname!r}; aborting batch"
                        )
            except BaseException:
                # Roll back to exact pre-call accumulated gradients on ANY error.
                for (_, param), prev in zip(slot.trainable_params, saved_grads, strict=True):
                    param.grad = prev
                raise
            finally:
                if not was_training and hasattr(slot.model, "eval"):
                    slot.model.eval()

            for (_, param), prev in zip(slot.trainable_params, saved_grads, strict=True):
                if prev is not None:
                    if param.grad is None:
                        param.grad = prev
                    else:
                        param.grad = prev.add(param.grad)

            slot.accumulated_microbatches += len(datums)
            slot.has_pending_grads = any(p.grad is not None for _, p in slot.trainable_params)
            return result

    def _prepare_datum_tensors(
        self,
        slot: _TorchModelSlot,
        datum: Any,
        *,
        loss_fn: str,
    ) -> dict[str, Any]:
        input_tokens, lfi, routed_attr = _extract_datum_parts(datum)
        seq_len = len(input_tokens)
        if seq_len > self._max_sequence_length:
            raise ServiceValidationError(
                f"Input length {seq_len} exceeds max_sequence_length={self._max_sequence_length}"
            )

        target_info = _extract_tensor_field(lfi, "target_tokens")
        if target_info is None:
            raise ServiceValidationError("Datum loss_fn_inputs missing required 'target_tokens'")
        raw_targets = [_as_strict_int(x, "target_tokens") for x in target_info[0]]
        if len(raw_targets) != seq_len:
            raise ServiceValidationError(
                f"target_tokens length ({len(raw_targets)}) must match model_input length ({seq_len})"
            )
        if any(t < -100 or (-100 < t < 0) for t in raw_targets):
            raise ServiceValidationError("target_tokens must be >= 0 or -100 (ignore index)")

        weights_info = _extract_tensor_field(lfi, "weights")
        if weights_info is None:
            weights_info = _extract_tensor_field(lfi, "mask")
        if weights_info is not None:
            raw_weights = [
                _validate_finite_float(x, "weights", min_val=0.0) for x in weights_info[0]
            ]
            if len(raw_weights) != seq_len:
                raise ServiceValidationError(
                    f"weights length ({len(raw_weights)}) must match model_input length ({seq_len})"
                )
            raw_weights = [
                0.0 if tok == -100 else w for tok, w in zip(raw_targets, raw_weights, strict=True)
            ]
        else:
            raw_weights = [0.0 if tok == -100 else 1.0 for tok in raw_targets]

        active_weight_sum = math.fsum(raw_weights)
        active_count = sum(1 for w in raw_weights if w > 0.0)
        if active_count == 0 or active_weight_sum <= 0.0:
            raise ServiceValidationError(
                "Each datum must have at least one active token with weight > 0"
            )

        def _extract_float_vec(
            name: str, *, required: bool = False, allow_scalar: bool = False
        ) -> list[float] | None:
            info = _extract_tensor_field(lfi, name)
            if info is None:
                if required:
                    raise ServiceValidationError(
                        f"Loss {loss_fn!r} requires {name!r} in loss_fn_inputs"
                    )
                return None
            vals = [_validate_finite_float(x, name) for x in info[0]]
            if len(vals) == 1 and allow_scalar:
                return vals * seq_len
            if len(vals) != seq_len:
                raise ServiceValidationError(
                    f"{name} length ({len(vals)}) must match model_input length ({seq_len})"
                )
            return vals

        is_rl = loss_fn in ("importance_sampling", "ppo", "dr_grpo", "cispo")
        raw_logprobs = _extract_float_vec("logprobs", required=is_rl)
        explicit_behavior_logprobs = _extract_float_vec("behavior_logprobs", required=False)
        explicit_learner_old = _extract_float_vec("learner_old_logprobs", required=False)
        if explicit_behavior_logprobs is not None:
            beh_logprobs = explicit_behavior_logprobs
            learner_old_logprobs = (
                explicit_learner_old if explicit_learner_old is not None else raw_logprobs
            )
        else:
            beh_logprobs = raw_logprobs
            learner_old_logprobs = explicit_learner_old
        advantages = _extract_float_vec("advantages", required=is_rl, allow_scalar=True)
        ref_logprobs = _extract_float_vec("ref_logprobs", required=False)

        routed_raw = lfi.get("routed_experts", routed_attr)
        r3_snapshot = self._resolve_r3_snapshot(slot, routed_raw)

        pref_sign: float | None = None
        pref_info = _extract_tensor_field(lfi, "preference_sign")
        if pref_info is not None and pref_info[0]:
            pref_sign = _validate_finite_float(pref_info[0][0], "preference_sign")
        else:
            chosen_info = _extract_tensor_field(lfi, "is_chosen")
            if chosen_info is not None and chosen_info[0]:
                pref_sign = 1.0 if float(chosen_info[0][0]) > 0.0 else -1.0

        return {
            "input_tokens": input_tokens,
            "target_tokens": raw_targets,
            "weights": raw_weights,
            "active_weight_sum": active_weight_sum,
            "active_count": active_count,
            "beh_logprobs": beh_logprobs,
            "learner_old_logprobs": learner_old_logprobs,
            "advantages": advantages,
            "ref_logprobs": ref_logprobs,
            "r3_snapshot": r3_snapshot,
            "pref_sign": pref_sign,
        }

    def _resolve_r3_snapshot(
        self,
        slot: _TorchModelSlot,
        routed_raw: Any,
    ) -> dict[tuple[int, int], Any] | None:
        if routed_raw is None or slot.r3 is None or slot.r3.router_count == 0:
            return None
        if isinstance(routed_raw, Mapping) and all(
            isinstance(k, tuple) and len(k) == 2 for k in routed_raw
        ):
            return dict(routed_raw)
        if isinstance(routed_raw, str):
            shape, nested = decode_routed_experts_b64(routed_raw)
        elif hasattr(routed_raw, "data") and hasattr(routed_raw, "shape"):
            shape = tuple(int(s) for s in (routed_raw.shape or ()))
            if len(shape) != 3:
                raise ServiceValidationError(
                    f"routed_experts TensorData must be 3D (T, V, topk), got shape {shape}"
                )
            t_len, n_visits, topk = shape
            flat = [int(x) for x in routed_raw.data]
            if len(flat) != t_len * n_visits * topk:
                raise ServiceValidationError("routed_experts data length disagrees with shape")
            nested = []
            stride = n_visits * topk
            for t in range(t_len):
                base_t = t * stride
                nested.append(
                    [flat[base_t + v * topk : base_t + (v + 1) * topk] for v in range(n_visits)]
                )
        elif isinstance(routed_raw, Mapping) and "data" in routed_raw and "shape" in routed_raw:
            shape = tuple(int(s) for s in routed_raw["shape"])
            if len(shape) != 3:
                raise ServiceValidationError(f"routed_experts must be 3D, got {shape}")
            t_len, n_visits, topk = shape
            flat = [int(x) for x in routed_raw["data"]]
            if len(flat) != t_len * n_visits * topk:
                raise ServiceValidationError("routed_experts data length disagrees with shape")
            nested = []
            stride = n_visits * topk
            for t in range(t_len):
                base_t = t * stride
                nested.append(
                    [flat[base_t + v * topk : base_t + (v + 1) * topk] for v in range(n_visits)]
                )
        else:
            nested = routed_raw
            if hasattr(nested, "shape"):
                shape = tuple(int(s) for s in nested.shape)
            else:
                d0 = len(nested)
                d1 = len(nested[0]) if d0 else 0
                d2 = len(nested[0][0]) if (d0 and d1) else 0
                shape = (d0, d1, d2)

        layout = slot.moe_layout
        if layout is not None:
            return vllm_routed_experts_to_r3_snapshot(
                nested,
                router_keys_by_layer=slot.r3.router_indices,
                layout=layout,
                as_torch=True,
            )

        t_len, n_visits, topk = shape
        n_routers = slot.r3.router_count
        if n_visits % n_routers != 0:
            raise ServiceValidationError(
                f"routed_experts visits ({n_visits}) not divisible by router count ({n_routers})"
            )
        num_passes = n_visits // n_routers
        if num_passes == 1:
            max_expert = 0
            for row in nested:
                for visit in row:
                    for eid in visit:
                        if int(eid) > max_expert:
                            max_expert = int(eid)
            inferred_layout = MoERoutingLayout(
                num_hidden_layers=n_routers,
                core_start=0,
                core_end=0,
                num_passes=1,
                num_experts=max(max_expert + 1, topk),
                num_experts_per_tok=topk,
                nvfp4_layer_ids=(),
                mxfp8_layer_ids=(),
            )
            return vllm_routed_experts_to_r3_snapshot(
                nested,
                router_keys_by_layer=slot.r3.router_indices,
                layout=inferred_layout,
                as_torch=True,
            )

        torch = _require_torch()
        snapshot: dict[tuple[int, int], Any] = {}
        for visit_id in range(n_visits):
            pass_idx = visit_id // n_routers
            router_pos = visit_id % n_routers
            r_key = slot.r3.router_indices[router_pos]
            per_token = [nested[t][visit_id] for t in range(t_len)]
            snapshot[(r_key, pass_idx)] = torch.tensor(per_token, dtype=torch.long)
        return snapshot

    def _compute_sequence_logprobs(
        self,
        torch: Any,
        slot: _TorchModelSlot,
        input_tokens: Sequence[int],
        target_tokens: Sequence[int],
        weights: Sequence[float],
        *,
        temperature: float = 1.0,
    ) -> tuple[Any, Any]:
        """Compute per-position ``(lp_temp, lp_t1)`` of shape ``[L]`` in float32."""
        seq_len = len(input_tokens)
        input_ids = torch.tensor([list(input_tokens)], dtype=torch.long, device=slot.device)
        attention_mask = torch.ones((1, seq_len), dtype=torch.long, device=slot.device)

        leading_zeros = 0
        for w in weights:
            if w == 0.0:
                leading_zeros += 1
            else:
                break
        use_ltk = False
        if leading_zeros > 0 and leading_zeros < seq_len:
            if self._completion_only_logits == "on":
                use_ltk = _model_supports_kwarg(slot.model, "logits_to_keep")
            elif self._completion_only_logits == "auto":
                use_ltk = (
                    not slot.is_custom_factory
                    and seq_len > 2048
                    and _model_supports_kwarg(slot.model, "logits_to_keep")
                )

        fwd_kwargs: dict[str, Any] = {}
        if _model_supports_kwarg(slot.model, "attention_mask"):
            fwd_kwargs["attention_mask"] = attention_mask
        if _model_supports_kwarg(slot.model, "use_cache"):
            fwd_kwargs["use_cache"] = False
        keep = seq_len - leading_zeros
        if use_ltk:
            fwd_kwargs["logits_to_keep"] = keep

        outputs = slot.model(input_ids=input_ids, **fwd_kwargs)
        logits = _extract_logits(outputs)
        if logits.ndim != 3 or int(logits.shape[0]) != 1:
            raise ServiceValidationError(
                f"Model logits must have shape [1, T, V], got {tuple(logits.shape)}"
            )
        vocab_size = int(logits.shape[-1])
        logits_2d = logits[0].float()
        if not bool(torch.isfinite(logits_2d).all()):
            raise ServiceValidationError("Model forward produced non-finite logits")

        safe_targets = [0 if t == -100 else t for t in target_tokens]
        if any(t >= vocab_size for t in safe_targets):
            bad_tok = max(safe_targets)
            raise ServiceValidationError(
                f"target token {bad_tok} is out of bounds for vocab_size={vocab_size}"
            )
        target_t = torch.tensor(safe_targets, dtype=torch.long, device=logits_2d.device)

        if use_ltk and int(logits_2d.shape[0]) == keep:
            active_targets = target_t[leading_zeros:]
            active_lp_t1 = (
                logits_2d.log_softmax(dim=-1).gather(-1, active_targets[:, None]).squeeze(-1)
            )
            pad_zeros = torch.zeros(leading_zeros, dtype=active_lp_t1.dtype, device=logits_2d.device)
            lp_t1 = torch.cat((pad_zeros, active_lp_t1), dim=0)
            if temperature == 1.0:
                lp_temp = lp_t1
            else:
                active_lp_temp = (
                    (logits_2d / temperature)
                    .log_softmax(dim=-1)
                    .gather(-1, active_targets[:, None])
                    .squeeze(-1)
                )
                lp_temp = torch.cat((pad_zeros, active_lp_temp), dim=0)
            return lp_temp, lp_t1

        if int(logits_2d.shape[0]) != seq_len:
            raise ServiceValidationError(
                f"Unexpected logits sequence length {int(logits_2d.shape[0])}, expected {seq_len}"
            )
        lp_t1 = logits_2d.log_softmax(dim=-1).gather(-1, target_t[:, None]).squeeze(-1)
        if temperature == 1.0:
            lp_temp = lp_t1
        else:
            lp_temp = (
                (logits_2d / temperature)
                .log_softmax(dim=-1)
                .gather(-1, target_t[:, None])
                .squeeze(-1)
            )
        return lp_temp, lp_t1

    def _run_loss_pass(
        self,
        *,
        torch: Any,
        slot: _TorchModelSlot,
        datums: Sequence[Any],
        loss_fn: str,
        loss_fn_config: Mapping[str, Any] | None,
        backward: bool,
    ) -> ForwardBackwardOutput:
        if loss_fn not in SUPPORTED_LOSS_FNS:
            raise ServiceValidationError(
                f"Unsupported loss_fn {loss_fn!r}; expected one of {SUPPORTED_LOSS_FNS}"
            )
        if not datums:
            raise ServiceValidationError("datums must be a non-empty sequence")
        if len(datums) > self._max_batch_size:
            raise ServiceValidationError(
                f"Batch size {len(datums)} exceeds max_batch_size={self._max_batch_size}"
            )
        cfg = dict(loss_fn_config) if loss_fn_config is not None else {}

        prepared = [self._prepare_datum_tensors(slot, d, loss_fn=loss_fn) for d in datums]

        if loss_fn == "dpo":
            return self._run_dpo_pass(
                torch=torch, slot=slot, prepared=prepared, cfg=cfg, backward=backward
            )

        temperature = _validate_finite_float(
            cfg.get("temperature", 1.0),
            "loss_fn_config.temperature",
            min_val=0.0,
            min_inclusive=False,
        )
        kl_coef = _validate_finite_float(
            cfg.get("kl_coef", 0.0), "loss_fn_config.kl_coef", min_val=0.0
        )
        clip_epsilon = _validate_finite_float(
            cfg.get("clip_epsilon", 0.2),
            "loss_fn_config.clip_epsilon",
            min_val=0.0,
            max_val=1.0,
            max_inclusive=False,
        )
        clip_low = _validate_finite_float(
            cfg.get("clip_low_threshold", 1.0 - clip_epsilon),
            "loss_fn_config.clip_low_threshold",
            min_val=0.0,
            min_inclusive=False,
        )
        clip_high = _validate_finite_float(
            cfg.get("clip_high_threshold", 1.0 + clip_epsilon),
            "loss_fn_config.clip_high_threshold",
            min_val=clip_low,
        )
        tis_cap_raw = cfg.get("tis_cap")
        tis_cap = (
            None
            if tis_cap_raw is None
            else _validate_finite_float(
                tis_cap_raw, "loss_fn_config.tis_cap", min_val=0.0, min_inclusive=False
            )
        )
        tis_mode = str(cfg.get("tis_mode", "auto"))
        if tis_mode not in ("auto", "off", "clipped", "mis"):
            raise ServiceValidationError(f"Unsupported tis_mode: {tis_mode!r}")

        num_datums = len(prepared)
        total_weight = math.fsum(p["active_weight_sum"] for p in prepared)
        if total_weight <= 0.0:
            raise ServiceValidationError("Batch has zero total supervision weight")
        total_active_tokens = sum(p["active_count"] for p in prepared)
        max_active_tokens = max(p["active_count"] for p in prepared)

        token_norm = str(
            cfg.get(
                "token_norm",
                "fixed_budget"
                if loss_fn == "dr_grpo"
                else (
                    "total_weight"
                    if loss_fn in ("cross_entropy", "importance_sampling", "cispo")
                    else "seq_mean"
                ),
            )
        )
        if token_norm not in ("total_weight", "seq_mean", "fixed_budget"):
            raise ServiceValidationError(f"Unsupported token_norm: {token_norm!r}")
        fixed_max_tokens = _validate_positive_int(
            cfg.get("max_tokens", cfg.get("max_completion_tokens", max_active_tokens)),
            "loss_fn_config.max_tokens",
        )
        batch_denom = _validate_positive_int(
            cfg.get("batch_denom", num_datums), "loss_fn_config.batch_denom"
        )

        loss_fn_outputs: list[dict[str, TensorData]] = []
        total_loss_scalar = 0.0
        total_nll_sum = 0.0
        ratio_weighted_sum = 0.0
        clip_weighted_sum = 0.0
        approx_kl_weighted_sum = 0.0
        kl_ref_weighted_sum = 0.0
        kl_ref_token_count = 0.0
        tis_w_weighted_sum = 0.0
        tis_clip_weighted_sum = 0.0
        beh_learner_kl_sum = 0.0
        beh_learner_tokens = 0.0
        r3_flips_total = 0
        r3_slots_total = 0

        for item in prepared:
            r3_active = bool(slot.r3 is not None and item["r3_snapshot"] is not None)
            if r3_active:
                slot.r3.start_replay(
                    item["r3_snapshot"],
                    record_bwd=bool(backward and slot.gradient_checkpointing_active),
                )
            try:
                lp_temp, lp_t1 = self._compute_sequence_logprobs(
                    torch,
                    slot,
                    item["input_tokens"],
                    item["target_tokens"],
                    item["weights"],
                    temperature=temperature,
                )
                if r3_active:
                    r3_flips_total += int(slot.r3.router_flips_observed)
                    r3_slots_total += int(slot.r3.router_total_slots)

                w_t = torch.tensor(item["weights"], dtype=torch.float32, device=lp_t1.device)
                active_mask = w_t > 0.0
                active_w_sum = float(item["active_weight_sum"])
                active_cnt = float(item["active_count"])

                if token_norm == "total_weight":
                    denom = total_weight
                elif token_norm == "fixed_budget":
                    denom = float(fixed_max_tokens) * float(batch_denom)
                else:
                    denom = active_w_sum * float(batch_denom)

                datum_kl_loss = None
                if kl_coef > 0.0 and item["ref_logprobs"] is not None:
                    ref_t = torch.tensor(
                        item["ref_logprobs"], dtype=torch.float32, device=lp_t1.device
                    )
                    delta_ref = torch.where(
                        active_mask, (ref_t - lp_t1).clamp(-20.0, 20.0), torch.zeros_like(lp_t1)
                    )
                    k3_tokens = delta_ref.exp() - delta_ref - 1.0
                    datum_kl_loss = (w_t * k3_tokens).sum() / denom
                    kl_ref_weighted_sum += float((w_t * k3_tokens).sum().detach().cpu().item())
                    kl_ref_token_count += active_w_sum

                if loss_fn == "cross_entropy":
                    nll_weighted = -(w_t * lp_t1).sum()
                    datum_loss = nll_weighted / denom
                    total_nll_sum += float(nll_weighted.detach().cpu().item())
                else:
                    beh_t = torch.tensor(
                        item["beh_logprobs"], dtype=torch.float32, device=lp_temp.device
                    )
                    old_t = (
                        torch.tensor(
                            item["learner_old_logprobs"],
                            dtype=torch.float32,
                            device=lp_temp.device,
                        )
                        if item["learner_old_logprobs"] is not None
                        else beh_t
                    )
                    adv_t = torch.tensor(
                        item["advantages"], dtype=torch.float32, device=lp_temp.device
                    )
                    zeros = torch.zeros_like(lp_temp)
                    log_ratio = torch.where(active_mask, lp_temp - old_t, zeros)
                    ratio = log_ratio.exp()
                    if not bool(torch.isfinite(ratio).all()):
                        raise ServiceValidationError(
                            "Importance ratios overflowed; logprobs are incompatible"
                        )

                    has_cross_engine = item["learner_old_logprobs"] is not None
                    effective_tis = (
                        ("clipped" if has_cross_engine else "off")
                        if tis_mode == "auto"
                        else tis_mode
                    )
                    if effective_tis in ("clipped", "mis"):
                        eff_cap = 2.0 if tis_cap is None else tis_cap
                        log_rho = torch.where(active_mask, old_t - beh_t, zeros)
                        rho = log_rho.exp()
                        if not bool(torch.isfinite(rho).all()):
                            raise ServiceValidationError("TIS behavior/learner ratio overflowed")
                        if effective_tis == "clipped":
                            tis_w = rho.clamp(max=eff_cap).detach()
                            tis_clipped = (rho > eff_cap).float()
                        else:
                            inv_cap = 1.0 / eff_cap
                            in_band = (rho >= inv_cap) & (rho <= eff_cap)
                            tis_w = torch.where(in_band, rho, zeros).detach()
                            tis_clipped = (~in_band).float()
                        with torch.no_grad():
                            tis_w_weighted_sum += float((w_t * tis_w).sum().cpu().item())
                            tis_clip_weighted_sum += float((w_t * tis_clipped).sum().cpu().item())
                            if has_cross_engine:
                                active_beh = [
                                    b
                                    for b, w in zip(
                                        item["beh_logprobs"], item["weights"], strict=True
                                    )
                                    if w > 0.0
                                ]
                                active_old = [
                                    o
                                    for o, w in zip(
                                        item["learner_old_logprobs"], item["weights"], strict=True
                                    )
                                    if w > 0.0
                                ]
                                diag = cross_engine_parity_diagnostics(active_beh, active_old)
                                beh_learner_kl_sum += float(diag["k3_kl"]) * active_cnt
                                beh_learner_tokens += active_cnt
                    else:
                        tis_w = torch.ones_like(lp_temp)
                        tis_w_weighted_sum += active_w_sum

                    if loss_fn == "importance_sampling":
                        if tis_cap is not None and not has_cross_engine:
                            eff_ratio = ratio.clamp(max=tis_cap)
                            clipped_ind = (ratio > tis_cap).float()
                        else:
                            eff_ratio = ratio
                            clipped_ind = torch.zeros_like(ratio)
                        surrogate = tis_w * eff_ratio * adv_t
                        datum_loss = -(w_t * surrogate).sum() / denom
                    elif loss_fn in ("ppo", "dr_grpo"):
                        unclipped = ratio * adv_t
                        clipped_surr = ratio.clamp(clip_low, clip_high) * adv_t
                        surrogate = tis_w * torch.minimum(unclipped, clipped_surr)
                        clipped_ind = ((ratio < clip_low) | (ratio > clip_high)).float()
                        datum_loss = -(w_t * surrogate).sum() / denom
                    elif loss_fn == "cispo":
                        clipped_w = ratio.clamp(clip_low, clip_high).detach()
                        clipped_ind = ((ratio < clip_low) | (ratio > clip_high)).float()
                        surrogate = tis_w * clipped_w * adv_t * lp_temp
                        datum_loss = -(w_t * surrogate).sum() / denom
                    else:
                        raise ServiceValidationError(f"Unsupported loss_fn: {loss_fn!r}")

                    if datum_kl_loss is not None:
                        datum_loss = datum_loss + kl_coef * datum_kl_loss

                    with torch.no_grad():
                        ratio_weighted_sum += float((w_t * ratio).sum().cpu().item())
                        clip_weighted_sum += float((w_t * clipped_ind).sum().cpu().item())
                        approx_kl_t = (ratio - 1.0) - log_ratio
                        approx_kl_weighted_sum += float((w_t * approx_kl_t).sum().cpu().item())

                if not bool(torch.isfinite(datum_loss)):
                    raise ServiceValidationError(f"Non-finite {loss_fn} loss encountered")

                if backward:
                    if r3_active:
                        slot.r3.set_phase("backward")
                    datum_loss.backward()
                    if r3_active:
                        slot.r3.verify_bwd_empty()

                total_loss_scalar += float(datum_loss.detach().cpu().item())
                lp_out = [float(x) for x in lp_t1.detach().cpu().tolist()]
                loss_fn_outputs.append({"logprobs": TensorData.from_floats(lp_out)})
            finally:
                if r3_active:
                    slot.r3.stop()

        if not math.isfinite(total_loss_scalar):
            raise ServiceValidationError(f"Non-finite aggregated {loss_fn} loss")

        metrics: dict[str, float] = {
            "loss": float(total_loss_scalar),
            "num_datums": float(num_datums),
            "active_tokens": float(total_active_tokens),
            "total_weight": float(total_weight),
        }
        if loss_fn == "cross_entropy":
            mean_ce = total_nll_sum / total_weight
            metrics["loss:sum"] = float(total_nll_sum)
            metrics["perplexity"] = float(math.exp(min(mean_ce, 80.0)))
            metrics["supervised_tokens"] = float(total_active_tokens)
        else:
            metrics["ratio_mean"] = float(ratio_weighted_sum / total_weight)
            metrics["clip_fraction"] = float(clip_weighted_sum / total_weight)
            metrics["approx_kl"] = float(approx_kl_weighted_sum / total_weight)
            metrics["tis_weight_mean"] = float(tis_w_weighted_sum / total_weight)
            metrics["tis_clipped_fraction"] = float(tis_clip_weighted_sum / total_weight)
            if beh_learner_tokens > 0.0:
                metrics["behavior_learner_kl"] = float(beh_learner_kl_sum / beh_learner_tokens)
            if kl_ref_token_count > 0.0:
                metrics["kl_ref_k3"] = float(kl_ref_weighted_sum / kl_ref_token_count)
        if r3_slots_total > 0:
            metrics["r3_replay_applied"] = 1.0
            metrics["r3_flips_observed"] = float(r3_flips_total)
            metrics["r3_total_slots"] = float(r3_slots_total)
            metrics["r3_flip_rate"] = float(r3_flips_total / r3_slots_total)

        return ForwardBackwardOutput(
            loss_fn_outputs=tuple(loss_fn_outputs),
            metrics=metrics,
            step=slot.step,
            weight_version=slot.weight_version,
        )

    def _run_dpo_pass(
        self,
        *,
        torch: Any,
        slot: _TorchModelSlot,
        prepared: list[dict[str, Any]],
        cfg: dict[str, Any],
        backward: bool,
    ) -> ForwardBackwardOutput:
        import torch.nn.functional as F

        if len(prepared) % 2 != 0:
            raise ServiceValidationError(
                f"DPO requires an even number of datums (chosen/rejected pairs), got {len(prepared)}"
            )
        beta = _validate_finite_float(
            cfg.get("beta", 0.1), "loss_fn_config.beta", min_val=0.0, min_inclusive=False
        )
        length_normalize = bool(cfg.get("length_normalize", False))
        num_pairs = len(prepared) // 2

        loss_fn_outputs: list[dict[str, TensorData]] = [{} for _ in prepared]
        total_loss = 0.0
        correct_pairs = 0
        chosen_reward_sum = 0.0
        rejected_reward_sum = 0.0
        margin_sum = 0.0
        total_active_tokens = sum(p["active_count"] for p in prepared)

        for pair_idx in range(num_pairs):
            idx_a = 2 * pair_idx
            idx_b = idx_a + 1
            a, b = prepared[idx_a], prepared[idx_b]
            if (
                a["pref_sign"] is not None
                and b["pref_sign"] is not None
                and (a["pref_sign"] * b["pref_sign"] >= 0.0)
            ):
                raise ServiceValidationError(
                    "DPO pair preference signs must be opposite (+1 chosen, -1 rejected)"
                )
            if a["pref_sign"] is not None and a["pref_sign"] < 0.0:
                chosen_idx, rejected_idx = idx_b, idx_a
                chosen, rejected = b, a
            else:
                chosen_idx, rejected_idx = idx_a, idx_b
                chosen, rejected = a, b

            def _ref_score(item: dict[str, Any]) -> float:
                ref_vals = (
                    item["ref_logprobs"]
                    if item["ref_logprobs"] is not None
                    else (
                        item["beh_logprobs"]
                        if item["beh_logprobs"] is not None
                        else [0.0] * len(item["weights"])
                    )
                )
                s = math.fsum(w * r for w, r in zip(item["weights"], ref_vals, strict=True))
                return s / item["active_weight_sum"] if length_normalize else s

            ref_chosen = _ref_score(chosen)
            ref_rejected = _ref_score(rejected)

            r3_any = bool(
                slot.r3 is not None
                and (chosen["r3_snapshot"] is not None or rejected["r3_snapshot"] is not None)
            )

            if backward and r3_any:
                with torch.no_grad():
                    _, lp_pos_ng = self._run_single_with_r3(torch, slot, chosen, backward=False)
                    _, lp_neg_ng = self._run_single_with_r3(torch, slot, rejected, backward=False)
                    w_pos_ng = torch.tensor(
                        chosen["weights"], dtype=torch.float32, device=lp_pos_ng.device
                    )
                    w_neg_ng = torch.tensor(
                        rejected["weights"], dtype=torch.float32, device=lp_neg_ng.device
                    )
                    s_pos_val = float((w_pos_ng * lp_pos_ng).sum().cpu().item())
                    s_neg_val = float((w_neg_ng * lp_neg_ng).sum().cpu().item())
                    if length_normalize:
                        s_pos_val /= chosen["active_weight_sum"]
                        s_neg_val /= rejected["active_weight_sum"]
                    r_chosen = beta * (s_pos_val - ref_chosen)
                    r_rejected = beta * (s_neg_val - ref_rejected)
                    margin_val = r_chosen - r_rejected
                    pair_loss_val = float(F.softplus(torch.tensor(-margin_val)).item()) / num_pairs
                    coeff_pos = (
                        -beta * float(torch.sigmoid(torch.tensor(-margin_val)).item()) / num_pairs
                    )
                    coeff_neg = -coeff_pos

                lp_pos_out = self._dpo_r3_backward_side(
                    torch, slot, chosen, coeff_pos, length_normalize=length_normalize
                )
                lp_neg_out = self._dpo_r3_backward_side(
                    torch, slot, rejected, coeff_neg, length_normalize=length_normalize
                )
            else:
                _, lp_pos = self._compute_sequence_logprobs(
                    torch, slot, chosen["input_tokens"], chosen["target_tokens"], chosen["weights"]
                )
                _, lp_neg = self._compute_sequence_logprobs(
                    torch,
                    slot,
                    rejected["input_tokens"],
                    rejected["target_tokens"],
                    rejected["weights"],
                )
                w_pos = torch.tensor(chosen["weights"], dtype=torch.float32, device=lp_pos.device)
                w_neg = torch.tensor(
                    rejected["weights"], dtype=torch.float32, device=lp_neg.device
                )
                s_pos = (w_pos * lp_pos).sum()
                s_neg = (w_neg * lp_neg).sum()
                if length_normalize:
                    s_pos = s_pos / chosen["active_weight_sum"]
                    s_neg = s_neg / rejected["active_weight_sum"]

                margin = beta * ((s_pos - s_neg) - (ref_chosen - ref_rejected))
                pair_loss = F.softplus(-margin) / float(num_pairs)
                if not bool(torch.isfinite(pair_loss)):
                    raise ServiceValidationError("Non-finite DPO loss encountered")
                if backward:
                    pair_loss.backward()

                pair_loss_val = float(pair_loss.detach().cpu().item())
                r_chosen = float((beta * (s_pos.detach() - ref_chosen)).cpu().item())
                r_rejected = float((beta * (s_neg.detach() - ref_rejected)).cpu().item())
                margin_val = float(margin.detach().cpu().item())
                lp_pos_out = [float(x) for x in lp_pos.detach().cpu().tolist()]
                lp_neg_out = [float(x) for x in lp_neg.detach().cpu().tolist()]

            total_loss += pair_loss_val
            chosen_reward_sum += r_chosen
            rejected_reward_sum += r_rejected
            margin_sum += margin_val
            if margin_val > 0.0:
                correct_pairs += 1
            loss_fn_outputs[chosen_idx] = {"logprobs": TensorData.from_floats(lp_pos_out)}
            loss_fn_outputs[rejected_idx] = {"logprobs": TensorData.from_floats(lp_neg_out)}

        acc = float(correct_pairs / num_pairs)
        mean_margin = float(margin_sum / num_pairs)
        metrics = {
            "loss": float(total_loss),
            "accuracy": acc,
            "dpo_accuracy": acc,
            "chosen_reward_mean": float(chosen_reward_sum / num_pairs),
            "rejected_reward_mean": float(rejected_reward_sum / num_pairs),
            "reward_margin_mean": mean_margin,
            "reward_margin": mean_margin,
            "num_pairs": float(num_pairs),
            "num_datums": float(len(prepared)),
            "active_tokens": float(total_active_tokens),
        }
        return ForwardBackwardOutput(
            loss_fn_outputs=tuple(loss_fn_outputs),
            metrics=metrics,
            step=slot.step,
            weight_version=slot.weight_version,
        )

    def _run_single_with_r3(
        self,
        torch: Any,
        slot: _TorchModelSlot,
        item: dict[str, Any],
        *,
        backward: bool,
    ) -> tuple[Any, Any]:
        r3_active = bool(slot.r3 is not None and item["r3_snapshot"] is not None)
        if r3_active:
            slot.r3.start_replay(
                item["r3_snapshot"],
                record_bwd=bool(backward and slot.gradient_checkpointing_active),
            )
        try:
            return self._compute_sequence_logprobs(
                torch, slot, item["input_tokens"], item["target_tokens"], item["weights"]
            )
        finally:
            if r3_active and not backward:
                slot.r3.stop()

    def _dpo_r3_backward_side(
        self,
        torch: Any,
        slot: _TorchModelSlot,
        item: dict[str, Any],
        coeff: float,
        *,
        length_normalize: bool,
    ) -> list[float]:
        r3_active = bool(slot.r3 is not None and item["r3_snapshot"] is not None)
        if r3_active:
            slot.r3.start_replay(
                item["r3_snapshot"],
                record_bwd=bool(slot.gradient_checkpointing_active),
            )
        try:
            _, lp = self._compute_sequence_logprobs(
                torch, slot, item["input_tokens"], item["target_tokens"], item["weights"]
            )
            w_t = torch.tensor(item["weights"], dtype=torch.float32, device=lp.device)
            score = (w_t * lp).sum()
            if length_normalize:
                score = score / item["active_weight_sum"]
            surrogate = score * float(coeff)
            if r3_active:
                slot.r3.set_phase("backward")
            surrogate.backward()
            if r3_active:
                slot.r3.verify_bwd_empty()
            return [float(x) for x in lp.detach().cpu().tolist()]
        finally:
            if r3_active:
                slot.r3.stop()

    # ------------------------------------------------------------------
    # Optimizer step with dynamic AdamW hyperparams
    # ------------------------------------------------------------------

    def optim_step(
        self,
        model_id: str,
        adam_params: AdamParams | Mapping[str, Any],
    ) -> OptimStepResponse:
        slot = self._get_model_slot(model_id)
        parsed = _parse_adam_params(adam_params)
        torch = _require_torch()

        with slot.lock:
            for group in slot.optimizer.param_groups:
                group["lr"] = parsed.learning_rate
                group["betas"] = (parsed.beta1, parsed.beta2)
                group["eps"] = parsed.eps
                group["weight_decay"] = parsed.weight_decay

            grad_params: list[Any] = []
            for pname, param in slot.trainable_params:
                if param.grad is not None:
                    if not bool(torch.isfinite(param.grad).all()):
                        raise ServiceValidationError(
                            f"Refusing optim_step: non-finite gradient on {pname!r}"
                        )
                    grad_params.append(param)

            grad_norm = 0.0
            clipped = False
            if grad_params:
                if parsed.grad_clip_norm is not None and parsed.grad_clip_norm > 0.0:
                    norm_tensor = torch.nn.utils.clip_grad_norm_(
                        grad_params,
                        parsed.grad_clip_norm,
                        error_if_nonfinite=True,
                    )
                    grad_norm = float(norm_tensor.detach().cpu().item())
                    clipped = grad_norm > parsed.grad_clip_norm
                else:
                    sq_sum = sum(
                        float(p.grad.detach().float().square().sum().cpu().item())
                        for p in grad_params
                    )
                    grad_norm = math.sqrt(sq_sum)
                    if not math.isfinite(grad_norm):
                        raise ServiceValidationError("Refusing optim_step: non-finite grad norm")

            slot.optimizer.step()

            for pname, param in slot.trainable_params:
                if not bool(torch.isfinite(param).all()):
                    raise ServiceValidationError(
                        f"Non-finite parameter {pname!r} after optim_step"
                    )

            slot.optimizer.zero_grad(set_to_none=True)
            accum = slot.accumulated_microbatches
            slot.accumulated_microbatches = 0
            slot.has_pending_grads = False
            slot.step += 1
            slot.weight_version += 1

            metrics = {
                "step": float(slot.step),
                "weight_version": float(slot.weight_version),
                "grad_norm": float(grad_norm),
                "learning_rate": float(parsed.learning_rate),
                "beta1": float(parsed.beta1),
                "beta2": float(parsed.beta2),
                "weight_decay": float(parsed.weight_decay),
                "clipped": 1.0 if clipped else 0.0,
                "accumulated_microbatches": float(accum),
            }
            return OptimStepResponse(
                metrics=metrics,
                step=slot.step,
                weight_version=slot.weight_version,
            )

    # ------------------------------------------------------------------
    # Zero-pickle safetensors checkpoints: save_state / load_state
    # ------------------------------------------------------------------

    def save_state(
        self,
        model_id: str,
        name: str,
        checkpoint_dir: str | Path,
        *,
        checkpoint_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        _validate_identifier(name, "checkpoint name")
        slot = self._get_model_slot(model_id)
        torch = _require_torch()
        st_torch = _require_safetensors_torch()

        with slot.lock:
            if any(p.grad is not None for _, p in slot.trainable_params):
                raise ServiceValidationError(
                    "Clear or apply pending gradients via optim_step() before save_state()"
                )
            adapter_sd, adapter_cfg, is_peft = _extract_adapter_state_and_config(
                slot.model,
                slot.trainable_params,
                slot.lora_config,
                bias=slot.lora_bias,
            )
            adapter_bytes = bytes(st_torch.save(adapter_sd))
            opt_bytes, opt_meta = _serialize_optimizer_safetensors(torch, st_torch, slot.optimizer)
            rng_doc = _capture_rng_json(torch)

            state_doc = {
                "name": name,
                "model_id": slot.model_id,
                "base_model": slot.base_model,
                "model_family": slot.model_family_name,
                "r3_mode": slot.r3_mode,
                "step": int(slot.step),
                "weight_version": int(slot.weight_version),
                "is_peft_model": bool(is_peft),
                "lora_config": slot.lora_config.to_dict(),
                "parameter_spec": [
                    {
                        "name": pname,
                        "shape": list(param.shape),
                        "dtype": str(param.dtype),
                    }
                    for pname, param in slot.trainable_params
                ],
                "optimizer": opt_meta,
                "runtime": {
                    "python": platform.python_version(),
                    "torch": str(torch.__version__),
                },
            }

            files: dict[str, bytes] = {
                "adapter/adapter_model.safetensors": adapter_bytes,
                "adapter/adapter_config.json": json_bytes(
                    adapter_cfg, error_cls=CheckpointIntegrityError
                ),
                "optimizer.safetensors": opt_bytes,
                "rng.json": json_bytes(rng_doc, error_cls=CheckpointIntegrityError),
                "state.json": json_bytes(state_doc, error_cls=CheckpointIntegrityError),
            }
            dest = Path(checkpoint_dir).absolute()
            ckpt_id = _derive_checkpoint_id(dest, name, checkpoint_id)
            merged_meta = {
                **dict(metadata or {}),
                "checkpoint_format": "safetensors",
                "safetensors_only": True,
                "engine": "torch",
                "model_family": slot.model_family_name,
            }
            manifest = write_verified_checkpoint(
                dest,
                files,
                kind="state",
                checkpoint_id=ckpt_id,
                model_id=slot.model_id,
                base_model=slot.base_model,
                name=name,
                step=int(slot.step),
                weight_version=int(slot.weight_version),
                metadata=merged_meta,
            )
            return {
                **manifest,
                "checkpoint_dir": str(dest),
                "checkpoint_format": "safetensors",
                "manifest": manifest,
            }

    def load_state(
        self,
        model_id: str,
        checkpoint_dir: str | Path,
        manifest: Mapping[str, Any] | None = None,
        load_optimizer: bool = True,
    ) -> ModelMetadata:
        slot = self._get_model_slot(model_id)

        # CRITICAL: Verify SHA-256 of EVERY file BEFORE touching safetensors/torch!
        _verified_manifest, contents, _manifest_sha256 = verify_checkpoint_directory(
            checkpoint_dir,
            expected_manifest=manifest,
        )
        required = {
            "adapter/adapter_model.safetensors",
            "adapter/adapter_config.json",
        }
        if load_optimizer:
            required.update({"optimizer.safetensors", "state.json", "rng.json"})
        missing = required - set(contents)
        if missing:
            raise CheckpointIntegrityError(
                f"State checkpoint missing required files: {sorted(missing)}"
            )

        state_doc = (
            json_object(contents["state.json"], "state.json", error_cls=CheckpointIntegrityError)
            if "state.json" in contents
            else {}
        )
        rng_doc = (
            json_object(contents["rng.json"], "rng.json", error_cls=CheckpointIntegrityError)
            if "rng.json" in contents
            else {}
        )
        _adapter_cfg = json_object(
            contents["adapter/adapter_config.json"],
            "adapter_config.json",
            error_cls=CheckpointIntegrityError,
        )

        torch = _require_torch()
        st_torch = _require_safetensors_torch()

        with slot.lock:
            try:
                adapter_tensors = st_torch.load(contents["adapter/adapter_model.safetensors"])
            except Exception as exc:
                raise CheckpointIntegrityError(
                    f"Failed to load verified adapter_model.safetensors: {exc}"
                ) from exc

            saved_spec = state_doc.get("parameter_spec")
            if isinstance(saved_spec, list):
                live_spec = [
                    {"name": n, "shape": list(p.shape), "dtype": str(p.dtype)}
                    for n, p in slot.trainable_params
                ]
                if len(saved_spec) != len(live_spec) or any(
                    a["name"] != b["name"] or a["shape"] != b["shape"]
                    for a, b in zip(saved_spec, live_spec, strict=True)
                ):
                    raise CheckpointIntegrityError(
                        "Checkpoint parameter_spec disagrees with live model trainable parameters"
                    )

            opt_state_dict: dict[str, Any] | None = None
            py_rng: tuple[Any, ...] | None = None
            cpu_rng: Any = None
            cuda_rngs: list[Any] = []

            if load_optimizer:
                opt_meta = state_doc.get("optimizer")
                if not isinstance(opt_meta, Mapping):
                    raise CheckpointIntegrityError("state.json missing 'optimizer' metadata")
                opt_state_dict = _deserialize_optimizer_safetensors(
                    st_torch, contents["optimizer.safetensors"], opt_meta
                )
                py_rng, cpu_rng, cuda_rngs = _validate_and_decode_rng_json(torch, rng_doc)
                try:
                    probe_params = [
                        p.detach().cpu().clone().requires_grad_(True)
                        for _, p in slot.trainable_params
                    ]
                    probe_opt = torch.optim.AdamW(probe_params)
                    probe_opt.load_state_dict(copy.deepcopy(opt_state_dict))
                    del probe_opt, probe_params
                except Exception as exc:
                    raise CheckpointIntegrityError(
                        f"Optimizer state is incompatible with live optimizer: {exc}"
                    ) from exc

            _apply_verified_adapter_weights(
                torch, slot.model, slot.trainable_params, adapter_tensors
            )

            if load_optimizer and opt_state_dict is not None:
                slot.optimizer.load_state_dict(opt_state_dict)
                slot.optimizer.zero_grad(set_to_none=True)
                if py_rng is not None:
                    random.setstate(py_rng)
                if cpu_rng is not None:
                    torch.set_rng_state(cpu_rng)
                if cuda_rngs:
                    torch.cuda.set_rng_state_all(cuda_rngs)
                slot.step = int(state_doc.get("step", 0))
                slot.weight_version = int(state_doc.get("weight_version", slot.weight_version))
            else:
                slot.optimizer = torch.optim.AdamW(
                    [p for _, p in slot.trainable_params],
                    lr=1e-4,
                    betas=(0.9, 0.95),
                    eps=1e-8,
                    weight_decay=0.0,
                )
                slot.optimizer.zero_grad(set_to_none=True)
                slot.step = 0
                slot.weight_version += 1

            slot.accumulated_microbatches = 0
            slot.has_pending_grads = False
            return self._build_model_metadata(slot)

    # ------------------------------------------------------------------
    # Sampler weight export (HF + verified vLLM adapter + SHA-256 manifest)
    # ------------------------------------------------------------------

    def export_sampler_weights(
        self,
        model_id: str,
        name: str,
        export_dir: str | Path,
        *,
        checkpoint_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        cast_bf16: bool | None = None,
    ) -> dict[str, Any]:
        _validate_identifier(name, "sampler snapshot name")
        slot = self._get_model_slot(model_id)
        torch = _require_torch()
        st_torch = _require_safetensors_torch()

        with slot.lock:
            adapter_sd, adapter_cfg, _is_peft = _extract_adapter_state_and_config(
                slot.model,
                slot.trainable_params,
                slot.lora_config,
                bias=slot.lora_bias,
            )
            use_bf16 = (
                bool(cast_bf16)
                if cast_bf16 is not None
                else (slot.device.startswith("cuda") and not slot.is_custom_factory)
            )
            if use_bf16:
                adapter_sd = {
                    k: (v.to(dtype=torch.bfloat16).contiguous() if v.is_floating_point() else v)
                    for k, v in adapter_sd.items()
                }
            adapter_bytes = bytes(st_torch.save(adapter_sd))
            adapter_cfg_bytes = json_bytes(adapter_cfg, error_cls=CheckpointIntegrityError)

            files: dict[str, bytes] = {
                "adapter/adapter_model.safetensors": adapter_bytes,
                "adapter/adapter_config.json": adapter_cfg_bytes,
            }

            vllm_exported = False
            vllm_export_info: dict[str, Any] | None = None
            if slot.family is not None:
                with tempfile.TemporaryDirectory(prefix="nlop-vllm-export-") as tmp_root:
                    tmp_path = Path(tmp_root)
                    hf_tmp = tmp_path / "adapter"
                    hf_tmp.mkdir(mode=0o700)
                    (hf_tmp / "adapter_model.safetensors").write_bytes(adapter_bytes)
                    (hf_tmp / "adapter_config.json").write_bytes(adapter_cfg_bytes)
                    vllm_tmp = tmp_path / "adapter-vllm"
                    vllm_export_info = export_vllm_adapter(hf_tmp, vllm_tmp, slot.family)
                    verify_vllm_adapter_export(vllm_tmp, slot.family, expected_hf_dir=hf_tmp)
                    for child in sorted(vllm_tmp.rglob("*")):
                        if child.is_file():
                            rel = child.relative_to(vllm_tmp).as_posix()
                            files[f"adapter-vllm/{rel}"] = child.read_bytes()
                    vllm_exported = True

            slot.sampler_snapshot_count += 1
            snapshot_id = f"{slot.model_id}:v{slot.weight_version}:{name}"

            meta_doc = {
                "snapshot_id": snapshot_id,
                "name": name,
                "model_id": slot.model_id,
                "base_model": slot.base_model,
                "model_family": slot.model_family_name,
                "step": int(slot.step),
                "weight_version": int(slot.weight_version),
                "snapshot_index": int(slot.sampler_snapshot_count),
                "lora_config": slot.lora_config.to_dict(),
                "vllm_exported": vllm_exported,
                "vllm_export_format": (
                    vllm_export_info.get("format") if vllm_export_info is not None else None
                ),
            }
            files["sampler_metadata.json"] = json_bytes(
                meta_doc, error_cls=CheckpointIntegrityError
            )

            dest = Path(export_dir).absolute()
            ckpt_id = _derive_checkpoint_id(dest, name, checkpoint_id)
            merged_meta = {
                **dict(metadata or {}),
                "checkpoint_format": "safetensors",
                "safetensors_only": True,
                "snapshot_id": snapshot_id,
                "vllm_exported": vllm_exported,
                "vllm_export_format": (
                    vllm_export_info.get("format") if vllm_export_info is not None else None
                ),
            }
            manifest = write_verified_checkpoint(
                dest,
                files,
                kind="sampler_weights",
                checkpoint_id=ckpt_id,
                model_id=slot.model_id,
                base_model=slot.base_model,
                name=name,
                step=int(slot.step),
                weight_version=int(slot.weight_version),
                metadata=merged_meta,
            )
            record = {
                **manifest,
                "snapshot_id": snapshot_id,
                "export_dir": str(dest),
                "adapter_dir": str(dest / "adapter"),
                "vllm_adapter_dir": str(dest / "adapter-vllm") if vllm_exported else None,
                "vllm_exported": vllm_exported,
                "snapshot_index": int(slot.sampler_snapshot_count),
                "manifest": manifest,
            }
            with self._lock:
                self._sampler_snapshots[snapshot_id] = copy.deepcopy(record)
            return record

    # ------------------------------------------------------------------
    # Sampler lifecycle: create_sampler / sample / compute_logprobs
    # ------------------------------------------------------------------

    def create_sampler(
        self,
        sampler_id: str,
        base_model: str,
        adapter_dir: str | Path | None = None,
        manifest: Mapping[str, Any] | None = None,
        *,
        vllm_url: str | None = None,
        allow_non_loopback: bool = False,
        vllm_api_key: str | None = None,
        vllm_timeout_s: float = 300.0,
        model_family: str = "auto",
        lora_config: Any = None,
        revision: str | None = None,
        fp8_mode: str = "auto",
        attn_implementation: str = "auto",
    ) -> SamplerMetadata:
        _validate_identifier(sampler_id, "sampler_id")
        if not isinstance(base_model, str) or not base_model.strip():
            raise ServiceValidationError("base_model must be a non-empty string")
        with self._lock:
            if self._closed:
                raise ServiceUnavailableError("TorchLoRAEngine has been shut down")
            if sampler_id in self._samplers:
                raise ServiceValidationError(f"sampler_id already exists: {sampler_id!r}")
            if len(self._samplers) >= self._max_samplers:
                raise ServiceUnavailableError(
                    f"Maximum active samplers reached ({self._max_samplers})"
                )

        verified_contents: dict[str, bytes] | None = None
        verified_manifest: dict[str, Any] | None = None
        manifest_sha256: str | None = None
        resolved_adapter_dir: Path | None = None
        if adapter_dir is not None:
            resolved_adapter_dir = Path(adapter_dir)
            verified_manifest, verified_contents, manifest_sha256 = verify_checkpoint_directory(
                resolved_adapter_dir,
                expected_manifest=manifest,
            )

        src_model_id = (
            str(verified_manifest["model_id"])
            if verified_manifest is not None and verified_manifest.get("model_id")
            else None
        )
        src_uri = (
            str(verified_manifest["uri"])
            if verified_manifest is not None and verified_manifest.get("uri")
            else None
        )
        src_weight_version = (
            int(verified_manifest.get("weight_version", 0))
            if verified_manifest is not None
            else 0
        )

        # Mode A: external loopback vLLM worker sampler (split-GPU rollouts)
        if vllm_url is not None:
            parsed_url = urllib.parse.urlparse(vllm_url)
            if parsed_url.scheme not in ("http", "https") or not parsed_url.hostname:
                raise ServiceValidationError(f"Invalid vllm_url: {vllm_url!r}")
            if not allow_non_loopback and not is_loopback_host(parsed_url.hostname):
                raise ServiceValidationError(
                    f"Refusing non-loopback vllm_url {vllm_url!r} without allow_non_loopback=True"
                )
            norm_url = vllm_url.rstrip("/")
            vllm_model_name = base_model
            if resolved_adapter_dir is not None:
                vllm_sub = resolved_adapter_dir / "adapter-vllm"
                lora_load_path = (
                    vllm_sub if vllm_sub.is_dir() else (resolved_adapter_dir / "adapter")
                )
                if vllm_sub.is_dir():
                    fam_obj = (
                        resolve_model_family(model_family) if model_family != "auto" else None
                    )
                    verify_vllm_adapter_export(vllm_sub, fam_obj)
                self._vllm_post_json(
                    norm_url,
                    "/v1/load_lora_adapter",
                    {"lora_name": sampler_id, "lora_path": str(lora_load_path.resolve())},
                    api_key=vllm_api_key,
                    timeout=vllm_timeout_s,
                )
                vllm_model_name = sampler_id

            slot = _TorchSamplerSlot(
                sampler_id=sampler_id,
                base_model=base_model,
                adapter_dir=str(resolved_adapter_dir.absolute()) if resolved_adapter_dir else None,
                mode="vllm_http",
                device="remote",
                model_id=src_model_id,
                checkpoint_uri=src_uri,
                weight_version=src_weight_version,
                manifest_sha256=manifest_sha256,
                vllm_url=norm_url,
                vllm_api_key=vllm_api_key,
                vllm_timeout_s=_validate_finite_float(
                    vllm_timeout_s, "vllm_timeout_s", min_val=0.0, min_inclusive=False
                ),
                vllm_model_name=vllm_model_name,
            )
            with self._lock:
                self._samplers[sampler_id] = slot
            return self._build_sampler_metadata(slot)

        # Mode B: colocated PyTorch / HF sampler
        torch = _require_torch()
        device = self._resolve_device(torch)
        adapter_bytes: bytes | None = None
        adapter_cfg: dict[str, Any] | None = None
        if verified_contents is not None:
            if "adapter/adapter_model.safetensors" in verified_contents:
                adapter_bytes = verified_contents["adapter/adapter_model.safetensors"]
                adapter_cfg = json_object(
                    verified_contents["adapter/adapter_config.json"],
                    "adapter_config.json",
                    error_cls=CheckpointIntegrityError,
                )
            elif "adapter_model.safetensors" in verified_contents:
                adapter_bytes = verified_contents["adapter_model.safetensors"]
                adapter_cfg = json_object(
                    verified_contents["adapter_config.json"],
                    "adapter_config.json",
                    error_cls=CheckpointIntegrityError,
                )
            else:
                raise CheckpointIntegrityError(
                    "Verified adapter_dir does not contain adapter_model.safetensors"
                )

        parsed_lora, target_preset, lora_bias = _parse_lora_config(
            lora_config
            if lora_config is not None
            else (
                {
                    "rank": adapter_cfg.get("r", 16),
                    "alpha": adapter_cfg.get("lora_alpha"),
                    "dropout": 0.0,
                    "target_modules": adapter_cfg.get("target_modules") or (),
                }
                if adapter_cfg is not None
                else None
            ),
            r3_mode="off",
        )

        tokenizer: Any = None
        family: ModelFamilyAdapter | None = None
        moe_layout: MoERoutingLayout | None = None
        router_pred = self._router_predicate

        if self._model_factory is not None:
            built = self._model_factory(base_model, parsed_lora, device)
            if isinstance(built, Mapping):
                model = built["model"]
                tokenizer = built.get("tokenizer")
                if built.get("family") is not None:
                    family = resolve_model_family(built["family"])
                moe_layout = built.get("moe_layout")
                if built.get("router_predicate") is not None:
                    router_pred = built["router_predicate"]
            elif isinstance(built, tuple) and len(built) == 2:
                model, tokenizer = built
            else:
                model = built
            if hasattr(model, "to"):
                model = model.to(device)
        else:
            model, tokenizer, family, moe_layout, _, _ = self._load_hf_peft_model(
                torch=torch,
                base_model=base_model,
                lora_config=parsed_lora,
                target_preset=target_preset,
                lora_bias=lora_bias,
                model_family=model_family,
                r3_mode="off",
                device=device,
                revision=revision,
                fp8_mode=fp8_mode,
                attn_implementation=attn_implementation,
                gradient_checkpointing=False,
            )

        if adapter_bytes is not None:
            st_torch = _require_safetensors_torch()
            try:
                loaded_tensors = st_torch.load(adapter_bytes)
            except Exception as exc:
                raise CheckpointIntegrityError(
                    f"Failed to deserialize verified sampler adapter: {exc}"
                ) from exc
            trainable_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
            _apply_verified_adapter_weights(torch, model, trainable_params, loaded_tensors)

        if hasattr(model, "eval"):
            model.eval()
        for param in model.parameters():
            param.requires_grad_(False)

        r3_router_names = (
            family.router_class_names if family is not None else DEFAULT_ROUTER_CLASS_NAMES
        )
        r3 = CheckpointSafeR3(
            model,
            router_class_names=r3_router_names,
            router_predicate=router_pred,
            require_routers=False,
            scoring_func=family.r3_scoring_func if family is not None else "sigmoid",
            cast_weights_to_logits_dtype=(
                family.r3_cast_weights_to_logits_dtype if family is not None else False
            ),
            norm_topk_prob=family.r3_norm_topk_prob if family is not None else True,
        )
        if r3.router_count == 0:
            r3.remove()
            r3 = None

        slot = _TorchSamplerSlot(
            sampler_id=sampler_id,
            base_model=base_model,
            adapter_dir=str(resolved_adapter_dir.absolute()) if resolved_adapter_dir else None,
            mode="colocated",
            device=device,
            model=model,
            tokenizer=tokenizer,
            family=family,
            moe_layout=moe_layout,
            r3=r3,
            model_id=src_model_id,
            checkpoint_uri=src_uri,
            weight_version=src_weight_version,
            manifest_sha256=manifest_sha256,
        )
        with self._lock:
            self._samplers[sampler_id] = slot
        return self._build_sampler_metadata(slot)

    def _build_sampler_metadata(self, slot: _TorchSamplerSlot) -> SamplerMetadata:
        extra: dict[str, Any] = {
            "mode": slot.mode,
            "device": slot.device,
        }
        if slot.adapter_dir is not None:
            extra["adapter_dir"] = slot.adapter_dir
        if slot.vllm_url is not None:
            extra["vllm_url"] = slot.vllm_url
        return SamplerMetadata(
            sampler_id=slot.sampler_id,
            base_model=slot.base_model,
            model_id=slot.model_id,
            checkpoint_uri=slot.checkpoint_uri,
            weight_version=slot.weight_version,
            manifest_sha256=slot.manifest_sha256,
            extra=extra,
        )

    def _vllm_post_json(
        self,
        base_url: str,
        path: str,
        payload: Mapping[str, Any],
        *,
        api_key: str | None,
        timeout: float,
    ) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        status, raw = self._vllm_http_transport(
            "POST", f"{base_url}{path}", headers, body, float(timeout)
        )
        if status < 200 or status >= 300:
            secrets = (api_key,) if api_key else ()
            msg = redact_secrets(raw.decode("utf-8", errors="replace")[:512], extra_secrets=secrets)
            raise ServiceUnavailableError(f"vLLM worker {path} failed with HTTP {status}: {msg}")
        if not raw:
            return {}
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeError) as exc:
            raise ServiceUnavailableError(f"vLLM worker returned invalid JSON: {exc}") from exc
        return parsed if isinstance(parsed, dict) else {"data": parsed}

    def sample(
        self,
        sampler_id: str,
        prompt: Any,
        num_samples: int = 1,
        sampling_params: SamplingParams | Mapping[str, Any] | None = None,
        include_prompt_logprobs: bool = False,
    ) -> SampleResponse:
        slot = self._get_sampler_slot(sampler_id)
        prompt_tokens = _extract_prompt_tokens(prompt)
        n = _validate_positive_int(num_samples, "num_samples")
        params = _parse_sampling_params(sampling_params)

        with slot.lock:
            if slot.mode == "vllm_http":
                return self._sample_vllm_http(
                    slot,
                    prompt_tokens=prompt_tokens,
                    num_samples=n,
                    params=params,
                    include_prompt_logprobs=include_prompt_logprobs,
                )
            return self._sample_colocated(
                slot,
                prompt_tokens=prompt_tokens,
                num_samples=n,
                params=params,
                include_prompt_logprobs=include_prompt_logprobs,
            )

    def _sample_vllm_http(
        self,
        slot: _TorchSamplerSlot,
        *,
        prompt_tokens: tuple[int, ...],
        num_samples: int,
        params: SamplingParams,
        include_prompt_logprobs: bool,
    ) -> SampleResponse:
        assert slot.vllm_url is not None
        body: dict[str, Any] = {
            "model": slot.vllm_model_name or slot.base_model,
            "prompt": list(prompt_tokens),
            "n": num_samples,
            "max_tokens": params.max_tokens,
            "temperature": params.temperature,
            "top_p": params.top_p,
            "logprobs": 1 if params.logprobs else None,
            "echo": bool(include_prompt_logprobs),
        }
        if params.top_k > 0:
            body["top_k"] = params.top_k
        if params.stop:
            body["stop"] = list(params.stop)
        if params.stop_token_ids:
            body["stop_token_ids"] = list(params.stop_token_ids)
        if params.seed is not None:
            body["seed"] = params.seed
        if params.return_routed_experts:
            body["return_routed_experts"] = True

        resp = self._vllm_post_json(
            slot.vllm_url,
            "/v1/completions",
            body,
            api_key=slot.vllm_api_key,
            timeout=slot.vllm_timeout_s,
        )
        choices = resp.get("choices") or []
        if len(choices) != num_samples:
            raise ServiceUnavailableError(
                f"vLLM worker returned {len(choices)} choices, expected {num_samples}"
            )

        sequences: list[SampledSequence] = []
        prompt_lps: tuple[float | None, ...] | None = None
        for choice in choices:
            tok_ids = tuple(int(t) for t in (choice.get("token_ids") or ()))
            lp_block = choice.get("logprobs") or {}
            raw_lps = lp_block.get("token_logprobs")
            if params.logprobs and isinstance(raw_lps, list):
                if include_prompt_logprobs and len(raw_lps) >= len(prompt_tokens):
                    if prompt_lps is None:
                        prompt_lps = tuple(
                            None if x is None else float(x) for x in raw_lps[: len(prompt_tokens)]
                        )
                    comp_lps = tuple(float(x) for x in raw_lps[len(prompt_tokens) :])
                else:
                    comp_lps = tuple(float(x) for x in raw_lps)
            else:
                comp_lps = None

            routed_td: TensorData | None = None
            routed_b64 = choice.get("routed_experts")
            if isinstance(routed_b64, str) and routed_b64:
                shape, nested = decode_routed_experts_b64(routed_b64)
                flat = [int(e) for row in nested for visit in row for e in visit]
                max_e = max(flat) if flat else 0
                dtype_name: Literal["uint8", "uint16"] = "uint8" if max_e <= 255 else "uint16"
                routed_td = TensorData(data=tuple(flat), dtype=dtype_name, shape=shape)

            sequences.append(
                SampledSequence(
                    tokens=tok_ids,
                    logprobs=comp_lps,
                    stop_reason=str(choice.get("finish_reason") or "length"),
                    text=choice.get("text"),
                    routed_experts=routed_td,
                    routed_experts_blob_ref=None,
                )
            )
        return SampleResponse(
            sequences=tuple(sequences),
            prompt_logprobs=prompt_lps,
            sampler_id=slot.sampler_id,
            weight_version=slot.weight_version,
            metrics={"num_samples": float(len(sequences)), "prompt_tokens": float(len(prompt_tokens))},
        )

    def _sample_colocated(
        self,
        slot: _TorchSamplerSlot,
        *,
        prompt_tokens: tuple[int, ...],
        num_samples: int,
        params: SamplingParams,
        include_prompt_logprobs: bool,
    ) -> SampleResponse:
        torch = _require_torch()
        was_training = bool(getattr(slot.model, "training", False))
        if hasattr(slot.model, "eval"):
            slot.model.eval()

        stop_id_set = set(params.stop_token_ids)
        sequences: list[SampledSequence] = []
        prompt_logprobs_out: tuple[float | None, ...] | None = None

        try:
            # Strictly torch.no_grad(), never torch.inference_mode().
            with torch.no_grad():
                if include_prompt_logprobs:
                    prompt_logprobs_out = tuple(
                        self._compute_logprobs_colocated_unlocked(torch, slot, prompt_tokens)
                    )

                for sample_idx in range(num_samples):
                    gen = torch.Generator(device="cpu")
                    if params.seed is not None:
                        gen.manual_seed(int(params.seed) + sample_idx)
                    else:
                        gen.seed()

                    cur_tokens = list(prompt_tokens)
                    generated: list[int] = []
                    gen_logprobs: list[float] = []
                    stop_reason = "length"

                    for _step in range(params.max_tokens):
                        input_ids = torch.tensor([cur_tokens], dtype=torch.long, device=slot.device)
                        fwd_kwargs: dict[str, Any] = {}
                        if _model_supports_kwarg(slot.model, "use_cache"):
                            fwd_kwargs["use_cache"] = False
                        outputs = slot.model(input_ids=input_ids, **fwd_kwargs)
                        logits = _extract_logits(outputs)
                        next_logits = logits[0, -1, :].float()
                        if not bool(torch.isfinite(next_logits).all()):
                            raise ServiceValidationError("Model produced non-finite sampling logits")

                        if params.temperature == 0.0:
                            log_probs = next_logits.log_softmax(dim=-1)
                            next_tok = int(torch.argmax(next_logits).item())
                            tok_lp = float(log_probs[next_tok].item())
                        else:
                            scaled = next_logits / float(params.temperature)
                            vocab = int(scaled.shape[-1])
                            if params.top_k > 0 and params.top_k < vocab:
                                top_vals, _ = torch.topk(scaled, params.top_k)
                                threshold = top_vals[-1]
                                scaled = torch.where(
                                    scaled < threshold,
                                    torch.tensor(float("-inf"), device=scaled.device),
                                    scaled,
                                )
                            if params.top_p < 1.0:
                                sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
                                sorted_probs = sorted_logits.softmax(dim=-1)
                                cum_probs = torch.cumsum(sorted_probs, dim=-1)
                                remove_mask = cum_probs > float(params.top_p)
                                remove_mask[1:] = remove_mask[:-1].clone()
                                remove_mask[0] = False
                                sorted_logits = torch.where(
                                    remove_mask,
                                    torch.tensor(float("-inf"), device=scaled.device),
                                    sorted_logits,
                                )
                                filtered = torch.full_like(scaled, float("-inf"))
                                filtered.scatter_(0, sorted_idx, sorted_logits)
                                scaled = filtered

                            log_probs = scaled.log_softmax(dim=-1)
                            probs_cpu = log_probs.exp().detach().cpu()
                            next_tok = int(
                                torch.multinomial(probs_cpu, num_samples=1, generator=gen).item()
                            )
                            tok_lp = float(log_probs[next_tok].item())

                        generated.append(next_tok)
                        gen_logprobs.append(tok_lp)
                        cur_tokens.append(next_tok)

                        if next_tok in stop_id_set:
                            stop_reason = "stop"
                            break
                        if (
                            params.stop
                            and slot.tokenizer is not None
                            and hasattr(slot.tokenizer, "decode")
                        ):
                            decoded_so_far = str(slot.tokenizer.decode(generated))
                            if any(s and decoded_so_far.endswith(s) for s in params.stop):
                                stop_reason = "stop"
                                break

                    text: str | None = None
                    if slot.tokenizer is not None and hasattr(slot.tokenizer, "decode"):
                        text = str(slot.tokenizer.decode(generated))

                    routed_td: TensorData | None = None
                    if params.return_routed_experts and slot.r3 is not None and generated:
                        routed_td = self._capture_routed_experts_colocated(
                            torch, slot, list(prompt_tokens) + generated[:-1]
                        )

                    sequences.append(
                        SampledSequence(
                            tokens=tuple(generated),
                            logprobs=tuple(gen_logprobs) if params.logprobs else None,
                            stop_reason=stop_reason,
                            text=text,
                            routed_experts=routed_td,
                            routed_experts_blob_ref=None,
                        )
                    )
        finally:
            if was_training and hasattr(slot.model, "train"):
                slot.model.train()

        return SampleResponse(
            sequences=tuple(sequences),
            prompt_logprobs=prompt_logprobs_out,
            sampler_id=slot.sampler_id,
            weight_version=slot.weight_version,
            metrics={
                "num_samples": float(len(sequences)),
                "prompt_tokens": float(len(prompt_tokens)),
                "generated_tokens": float(sum(len(s.tokens) for s in sequences)),
            },
        )

    def _capture_routed_experts_colocated(
        self,
        torch: Any,
        slot: _TorchSamplerSlot,
        full_prefix_tokens: Sequence[int],
    ) -> TensorData:
        assert slot.r3 is not None
        slot.r3.start_record()
        try:
            input_ids = torch.tensor(
                [list(full_prefix_tokens)], dtype=torch.long, device=slot.device
            )
            fwd_kwargs: dict[str, Any] = {}
            if _model_supports_kwarg(slot.model, "use_cache"):
                fwd_kwargs["use_cache"] = False
            slot.model(input_ids=input_ids, **fwd_kwargs)
            snapshot = slot.r3.finalize_record()
        finally:
            slot.r3.stop()

        layout = slot.moe_layout
        if layout is not None:
            nested = r3_snapshot_to_vllm_routed_experts(
                snapshot,
                router_keys_by_layer=slot.r3.router_indices,
                layout=layout,
            )
            num_experts = layout.num_experts
        else:
            n_routers = slot.r3.router_count
            passes_per_router = max(pass_idx for _, pass_idx in snapshot) + 1
            sample_tensor = next(iter(snapshot.values()))
            topk = int(sample_tensor.shape[-1])
            max_e = max(int(t.max().item()) for t in snapshot.values()) if snapshot else 0
            num_experts = max(max_e + 1, topk)
            if passes_per_router == 1:
                inferred_layout = MoERoutingLayout(
                    num_hidden_layers=n_routers,
                    core_start=0,
                    core_end=0,
                    num_passes=1,
                    num_experts=num_experts,
                    num_experts_per_tok=topk,
                    nvfp4_layer_ids=(),
                    mxfp8_layer_ids=(),
                )
                nested = r3_snapshot_to_vllm_routed_experts(
                    snapshot,
                    router_keys_by_layer=slot.r3.router_indices,
                    layout=inferred_layout,
                )
            else:
                t_len = int(sample_tensor.shape[0])
                ordered_visits: list[list[list[int]]] = []
                for pass_idx in range(passes_per_router):
                    for r_key in slot.r3.router_indices:
                        ordered_visits.append(snapshot[(r_key, pass_idx)].tolist())
                nested = [
                    [ordered_visits[v][t] for v in range(len(ordered_visits))]
                    for t in range(t_len)
                ]

        t_len = len(nested)
        n_visits = len(nested[0]) if t_len else 0
        topk = len(nested[0][0]) if (t_len and n_visits) else 0
        flat = [int(e) for row in nested for visit in row for e in visit]
        dtype_name: Literal["uint8", "uint16"] = "uint8" if num_experts <= 256 else "uint16"
        return TensorData(data=tuple(flat), dtype=dtype_name, shape=(t_len, n_visits, topk))

    def compute_logprobs(self, sampler_id: str, prompt: Any) -> list[float | None]:
        slot = self._get_sampler_slot(sampler_id)
        prompt_tokens = _extract_prompt_tokens(prompt)

        with slot.lock:
            if slot.mode == "vllm_http":
                assert slot.vllm_url is not None
                resp = self._vllm_post_json(
                    slot.vllm_url,
                    "/v1/completions",
                    {
                        "model": slot.vllm_model_name or slot.base_model,
                        "prompt": list(prompt_tokens),
                        "max_tokens": 0,
                        "echo": True,
                        "logprobs": 1,
                    },
                    api_key=slot.vllm_api_key,
                    timeout=slot.vllm_timeout_s,
                )
                choices = resp.get("choices") or []
                if not choices:
                    raise ServiceUnavailableError("vLLM compute_logprobs returned empty choices")
                raw_lps = (choices[0].get("logprobs") or {}).get("token_logprobs") or []
                if len(raw_lps) != len(prompt_tokens):
                    raise ServiceUnavailableError(
                        f"vLLM compute_logprobs length mismatch: got {len(raw_lps)}, "
                        f"expected {len(prompt_tokens)}"
                    )
                return [None if x is None else float(x) for x in raw_lps]

            torch = _require_torch()
            was_training = bool(getattr(slot.model, "training", False))
            if hasattr(slot.model, "eval"):
                slot.model.eval()
            try:
                # Strictly torch.no_grad(), never torch.inference_mode().
                with torch.no_grad():
                    return self._compute_logprobs_colocated_unlocked(torch, slot, prompt_tokens)
            finally:
                if was_training and hasattr(slot.model, "train"):
                    slot.model.train()

    def _compute_logprobs_colocated_unlocked(
        self,
        torch: Any,
        slot: _TorchSamplerSlot,
        prompt_tokens: tuple[int, ...],
    ) -> list[float | None]:
        if len(prompt_tokens) == 1:
            return [None]
        input_ids = torch.tensor([list(prompt_tokens)], dtype=torch.long, device=slot.device)
        fwd_kwargs: dict[str, Any] = {}
        if _model_supports_kwarg(slot.model, "use_cache"):
            fwd_kwargs["use_cache"] = False
        outputs = slot.model(input_ids=input_ids, **fwd_kwargs)
        logits = _extract_logits(outputs)[0].float()
        if not bool(torch.isfinite(logits).all()):
            raise ServiceValidationError("Model produced non-finite logits in compute_logprobs")
        shift_logits = logits[:-1, :]
        shift_targets = torch.tensor(
            list(prompt_tokens[1:]), dtype=torch.long, device=logits.device
        )
        vocab_size = int(shift_logits.shape[-1])
        if int(shift_targets.max().item()) >= vocab_size:
            raise ServiceValidationError(
                f"Prompt token {int(shift_targets.max().item())} exceeds vocab_size={vocab_size}"
            )
        lps = shift_logits.log_softmax(dim=-1).gather(-1, shift_targets[:, None]).squeeze(-1)
        return [None, *[float(x) for x in lps.detach().cpu().tolist()]]
