"""Node-level FSDP2 model construction, streaming FP8->BF16 loader, RefAdapterSwapper, and checkpoints.

Implements the live-B200 verified multi-GPU FSDP2 recipe for 300B+ multimodal MoE
models (starting with ``GLM-5.3-Flash`` / ``glm5_next``, architected around
``model_families.py`` hooks so future node families such as ``inkling2`` NVFP4
plug in cleanly):
  1. Language-only LoRA target selection (``select_glm5_lora_targets`` -> exact 13
     KDA+MLA HF suffixes including ``.self_attn.forget_gate.{f_a_proj,f_b_proj}``,
     361 modules, 0 vision keys).
  2. Granular FSDP2 sharding: ``fully_shard(layer.mlp, ..., reshard_after_forward=True)``
     BEFORE ``fully_shard(layer, ..., reshard_after_forward=True)`` across all decoder
     layers (saving ~27.4 GiB reserved VRAM on 6xB200), plus ``fully_shard(block)`` for
     vision blocks and ``fully_shard(model)`` with ``MixedPrecisionPolicy(param_dtype=None,
     reduce_dtype=torch.float32)``.
  3. Shard-grouped streaming FP8->BF16 weight loader keeping host RAM delta ``< 2 GiB``
     by opening one safetensors shard at a time, dequantizing FP8 weights on GPU, and
     slicing directly into each rank's ``param.to_local()`` via
     ``compute_local_shape_and_global_offset``.
  4. In-place ``RefAdapterSwapper`` (~38.1 MiB/rank pinned CPU memory, ~7.5 ms swap/restore)
     avoiding FSDP2/PEFT wrapper mutation during KL reference passes.
  5. Rank-0 gathered PEFT adapter save, in-place FSDP2 adapter reload (for ``--init-adapter``
     and same-process reload logit parity checks), and atomic step-boundary FSDP2 GRPO
     checkpointing compatible with ``inspect_vllm_grpo_checkpoint``.

Importing this module uses ONLY the Python standard library and stdlib-only
``nlop`` modules; ``torch``, ``transformers``, ``peft``, ``safetensors``,
and ``numpy`` are never imported at module import time.
"""

from __future__ import annotations

import contextlib
import copy
import errno
import gc
import hashlib
import inspect
import io
import json
import math
import os
import random
import re
import shutil
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nlop.inkling import (
    QWEN4_ATTN_GDN_INDEXER_SHARED_SUFFIXES,
    QWEN4_ATTN_GDN_INDEXER_SUFFIXES,
    QWEN4_ATTN_GDN_SHARED_SUFFIXES,
    QWEN4_ATTN_GDN_SUFFIXES,
    QWEN35_ALL_LINEAR_SUFFIXES,
    QWEN35_ATTN_GDN_SUFFIXES,
    VISION_LORA_SCOPES,
    _config_attr,
    _match_vision_linear_modules,
)
from nlop.model_families import (
    ModelFamilyAdapter,
    export_vllm_adapter,
    resolve_model_family,
    resolve_trust_remote_code,
    verify_vllm_adapter_export,
)
from nlop.node_lora.glm5_patches import (
    GLM5_HF_FORGET_GATE_SUBSTRING,
    GLM5_HF_KDA_MLA_SUFFIXES,
    GLM5_VLLM_SELF_ATTN_SUBSTRING,
    _validate_source_adapter_config_no_vision,
    export_glm5_vllm_adapter,
    install_glm5_mem_efficient_kda,
    verify_glm5_vllm_adapter,
)
from nlop.node_lora.inkling2_patches import (
    export_inkling2_vllm_adapter,
    infer_inkling2_lora_preset_from_targets,
    install_inkling2_mem_efficient_attention,
    install_inkling2_post_peft_patches,
    install_inkling2_quantized_experts,
    load_inkling2_quantized_checkpoint_into_fsdp2,
    recompute_inkling2_non_persistent_buffers,
    select_inkling2_lora_targets,
    verify_inkling2_vllm_adapter,
)
from nlop.rl_lora.checkpoint import (
    CheckpointError,
    _verify_sft_checkpoint_snapshot,
    publish_sft_checkpoint,
    verify_sft_checkpoint,
)
from nlop.rl_lora.r3 import assert_zero_lora_dropout
from nlop.rl_lora.vllm_train import (
    _CORE_CHECKPOINT_FILES,
    _REF_ADAPTER_FILES,
    CHECKPOINT_KIND,
    CHECKPOINT_SCHEMA_VERSION,
    _normalize_config,
    _read_grpo_checkpoint_snapshot,
    _validate_grpo_checkpoint_state,
    inspect_vllm_grpo_checkpoint,
)
from nlop.telemetry import (
    fsync_path,
    json_bytes,
    json_object,
    normalize_json_value,
    rename_exclusive,
    tuple_tree,
)

# ---------------------------------------------------------------------------
# Per-family node loader hook registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NodeModelLoaderSpec:
    """Per-family hooks for node-level FSDP2 model building, streaming load, and vLLM export."""

    family_name: str
    default_attn_implementation: str
    select_lora_targets: Callable[..., list[str]]
    pre_build_patch: Callable[..., bool] | None
    load_weights_into_fsdp2: Callable[..., dict[str, Any]]
    export_vllm_adapter: Callable[..., dict[str, Any]]
    verify_vllm_adapter: Callable[..., dict[str, Any]]
    recompute_non_persistent_buffers: Callable[..., list[str]]
    default_vision_attn_implementation: str | None = None
    post_cast_meta_patch: Callable[..., Any] | None = None
    post_peft_patch: Callable[..., Any] | None = None
    use_chunked_lm_head: bool = False
    extra_fp32_strict_patterns: tuple[str, ...] = ()


def _default_linear_predicate() -> Callable[[Any], bool]:
    import torch

    return lambda module: isinstance(module, torch.nn.Linear)


QWEN4_FP32_STRICT_PATTERNS: tuple[str, ...] = (
    "linear_attn.A_log",
    "linear_attn.dt_bias",
)

QWEN35_FP32_STRICT_PATTERNS: tuple[str, ...] = (
    "linear_attn.A_log",
    "linear_attn.dt_bias",
)


def select_qwen35_lora_targets(
    model: Any,
    *,
    lora_targets: str = "auto",
    allow_vision_lora: bool = False,
    vision_lora_scope: str = "merger",
    vision_top_blocks: int = 6,
    linear_predicate: Callable[[Any], bool] | None = None,
) -> list[str]:
    """Select Qwen3.5/3.8 language GDN+FA (or all-linear) LoRA modules with 0 vision leakage."""
    if vision_lora_scope not in VISION_LORA_SCOPES:
        raise ValueError(
            f"Unsupported vision_lora_scope {vision_lora_scope!r}; "
            f"expected one of {VISION_LORA_SCOPES}"
        )
    predicate = linear_predicate if linear_predicate is not None else _default_linear_predicate()
    if lora_targets in ("auto", "qwen35-attn-gdn"):
        suffixes = QWEN35_ATTN_GDN_SUFFIXES
    elif lora_targets == "qwen35-all-linear":
        suffixes = QWEN35_ALL_LINEAR_SUFFIXES
    else:
        raise ValueError(
            f"Unsupported Qwen3.5 lora_targets preset {lora_targets!r}; expected one of "
            "('auto', 'qwen35-attn-gdn', 'qwen35-all-linear')"
        )

    targets: list[str] = []
    for name, module in model.named_modules():
        if not predicate(module):
            continue
        parts = name.split(".")
        if "mtp" in parts or "experts" in parts:
            continue
        lower = name.lower()
        if "vision" in lower or "visual" in lower:
            continue
        if name.endswith(suffixes):
            targets.append(name)

    targets = sorted(set(targets))
    if not targets:
        raise ValueError(
            f"select_qwen35_lora_targets matched zero language Linear modules for preset "
            f"{lora_targets!r} (expected suffixes {suffixes})"
        )
    if allow_vision_lora:
        vision_matches = _match_vision_linear_modules(
            model,
            scope=vision_lora_scope,
            top_blocks=vision_top_blocks,
            linear_predicate=predicate,
        )
        for vname in vision_matches:
            if vname not in targets:
                targets.append(vname)
        targets = sorted(set(targets))
    else:
        leaked = [n for n in targets if "vision" in n.lower() or "visual" in n.lower()]
        if leaked:
            raise RuntimeError(
                f"Vision/visual modules leaked into Qwen3.5 LoRA targets: {leaked[:5]}"
            )
    return targets


def export_qwen35_vllm_adapter(
    hf_dir: Path | str,
    vllm_dir: Path | str,
    *,
    overwrite: bool = False,
    allow_vision_lora: bool = False,
) -> dict[str, Any]:
    """Export a Qwen3.5 HF PEFT adapter via verified native pass-through manifest."""
    return export_vllm_adapter(
        hf_dir,
        vllm_dir,
        "qwen3_5",
        overwrite=overwrite,
        allow_vision_lora=allow_vision_lora,
    )


def verify_qwen35_vllm_adapter(
    vllm_dir: Path | str,
    *,
    expected_hf_dir: Path | str | None = None,
    allow_vision_lora: bool | None = None,
) -> dict[str, Any]:
    """Verify an exported Qwen3.5 vLLM adapter against its manifest and optional HF source."""
    return verify_vllm_adapter_export(
        vllm_dir,
        "qwen3_5",
        expected_hf_dir=expected_hf_dir,
        allow_vision_lora=allow_vision_lora,
    )


def recompute_qwen35_non_persistent_buffers(
    model: Any,
    config: Any,
    *,
    device: Any | None = None,
) -> list[str]:
    """Recompute Qwen3.5 non-persistent text + vision RoPE buffers (inv_freq / original_inv_freq)."""
    return recompute_glm5_non_persistent_buffers(model, config, device=device)


def select_qwen4_lora_targets(
    model: Any,
    *,
    lora_targets: str = "auto",
    allow_vision_lora: bool = False,
    vision_lora_scope: str = "merger",
    vision_top_blocks: int = 6,
    linear_predicate: Callable[[Any], bool] | None = None,
) -> list[str]:
    """Select Qwen4 MoE LoRA linear modules (QSA + indexer + GDN + optional shared_expert + opt-in vision).

    Keeps fused 3D routed experts (``mlp.experts``) and any ``mtp.*`` modules frozen.
    """
    if vision_lora_scope not in VISION_LORA_SCOPES:
        raise ValueError(
            f"Unsupported vision_lora_scope {vision_lora_scope!r}; "
            f"expected one of {VISION_LORA_SCOPES}"
        )
    predicate = linear_predicate if linear_predicate is not None else _default_linear_predicate()
    if lora_targets in ("auto", "qwen4-attn-gdn-indexer-shared"):
        suffixes = QWEN4_ATTN_GDN_INDEXER_SHARED_SUFFIXES
    elif lora_targets == "qwen4-attn-gdn-indexer":
        suffixes = QWEN4_ATTN_GDN_INDEXER_SUFFIXES
    elif lora_targets == "qwen4-attn-gdn-shared":
        suffixes = QWEN4_ATTN_GDN_SHARED_SUFFIXES
    elif lora_targets == "qwen4-attn-gdn":
        suffixes = QWEN4_ATTN_GDN_SUFFIXES
    else:
        raise ValueError(
            f"Unsupported Qwen4 lora_targets preset {lora_targets!r}; expected one of "
            "('auto', 'qwen4-attn-gdn', 'qwen4-attn-gdn-shared', "
            "'qwen4-attn-gdn-indexer', 'qwen4-attn-gdn-indexer-shared')"
        )

    targets: list[str] = []
    for name, module in model.named_modules():
        if not predicate(module):
            continue
        if "mtp" in name.split("."):
            continue
        lower = name.lower()
        if "vision" in lower or "visual" in lower:
            continue
        if name.endswith(suffixes):
            targets.append(name)

    targets = sorted(set(targets))
    if not targets:
        raise ValueError(
            f"select_qwen4_lora_targets matched zero language Linear modules for preset "
            f"{lora_targets!r} (expected suffixes {suffixes})"
        )
    if allow_vision_lora:
        vision_matches = _match_vision_linear_modules(
            model,
            scope=vision_lora_scope,
            top_blocks=vision_top_blocks,
            linear_predicate=predicate,
        )
        for vname in vision_matches:
            if vname not in targets:
                targets.append(vname)
        targets = sorted(set(targets))
    else:
        leaked = [n for n in targets if "vision" in n.lower() or "visual" in n.lower()]
        if leaked:
            raise RuntimeError(
                f"Vision/visual modules leaked into Qwen4 LoRA targets: {leaked[:5]}"
            )
    return targets


def export_qwen4_vllm_adapter(
    hf_dir: Path | str,
    vllm_dir: Path | str,
    *,
    overwrite: bool = False,
    allow_vision_lora: bool = False,
) -> dict[str, Any]:
    """Export a Qwen4 HF PEFT adapter via verified native pass-through manifest."""
    return export_vllm_adapter(
        hf_dir,
        vllm_dir,
        "qwen4_moe",
        overwrite=overwrite,
        allow_vision_lora=allow_vision_lora,
    )


def verify_qwen4_vllm_adapter(
    vllm_dir: Path | str,
    *,
    expected_hf_dir: Path | str | None = None,
    allow_vision_lora: bool | None = None,
) -> dict[str, Any]:
    """Verify an exported Qwen4 vLLM adapter against its manifest and optional HF source."""
    return verify_vllm_adapter_export(
        vllm_dir,
        "qwen4_moe",
        expected_hf_dir=expected_hf_dir,
        allow_vision_lora=allow_vision_lora,
    )


def recompute_qwen4_non_persistent_buffers(
    model: Any,
    config: Any,
    *,
    device: Any | None = None,
) -> list[str]:
    """Recompute Qwen4 non-persistent text + vision RoPE buffers (inv_freq / original_inv_freq)."""
    return recompute_glm5_non_persistent_buffers(model, config, device=device)


def select_glm5_lora_targets(
    model: Any,
    *,
    linear_predicate: Callable[[Any], bool] | None = None,
) -> list[str]:
    """Select exact GLM-5.3 language KDA+MLA Linear modules (361 modules, 0 vision keys).

    Matches ``GLM5_HF_KDA_MLA_SUFFIXES`` (including ``.self_attn.forget_gate.f_a_proj``
    and ``.self_attn.forget_gate.f_b_proj``) and fails closed if any ``vision``/``visual``
    module leaks in or if zero modules match.
    """
    predicate = linear_predicate if linear_predicate is not None else _default_linear_predicate()
    targets: list[str] = []
    for name, module in model.named_modules():
        if not predicate(module):
            continue
        if not name.endswith(GLM5_HF_KDA_MLA_SUFFIXES):
            continue
        lower = name.lower()
        if "vision" in lower or "visual" in lower:
            continue
        targets.append(name)

    targets = sorted(set(targets))
    if not targets:
        raise ValueError(
            "select_glm5_lora_targets matched zero language KDA/MLA Linear modules; "
            f"expected suffixes {GLM5_HF_KDA_MLA_SUFFIXES}"
        )
    leaked = [name for name in targets if "vision" in name.lower() or "visual" in name.lower()]
    if leaked:
        raise RuntimeError(f"Vision/visual modules leaked into GLM-5.3 LoRA targets: {leaked[:5]}")
    return targets


# ---------------------------------------------------------------------------
# DTensor / FSDP2 parameter & key helpers
# ---------------------------------------------------------------------------


def _is_dtensor(tensor: Any) -> bool:
    return (
        hasattr(tensor, "to_local")
        and hasattr(tensor, "device_mesh")
        and hasattr(tensor, "placements")
    )


def _param_local_view(param: Any) -> Any:
    return param.to_local() if hasattr(param, "to_local") else param


def _peft_param_to_safetensors_key(param_name: str, *, adapter_name: str = "default") -> str:
    """Map live PEFT param name ``...lora_A.<adapter>.weight`` -> saved safetensors key."""
    key = param_name
    for marker in (".lora_A.", ".lora_B.", ".lora_embedding_A.", ".lora_embedding_B."):
        needle = f"{marker}{adapter_name}."
        if needle in key:
            key = key.replace(needle, marker, 1)
            break
    if not key.startswith("base_model.model."):
        key = f"base_model.model.{key}"
    return key


def _peft_base_param_to_checkpoint_key(param_name: str) -> str:
    """Map live PEFT-wrapped base parameter name back to original HF checkpoint tensor name."""
    key = param_name
    if key.startswith("base_model.model."):
        key = key.removeprefix("base_model.model.")
    key = key.replace(".base_layer.weight", ".weight").replace(".base_layer.bias", ".bias")
    return key


def _slice_full_tensor_into_param(param: Any, full_tensor: Any) -> None:
    """Slice a full tensor directly into a local FSDP2 DTensor shard (or full unsharded param)."""
    import torch

    if _is_dtensor(param):
        from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

        local_shape, global_offset = compute_local_shape_and_global_offset(
            tuple(full_tensor.shape), param.device_mesh, param.placements
        )
        slices = tuple(
            slice(off, off + sz) for off, sz in zip(global_offset, local_shape, strict=True)
        )
        local_dst = param.to_local()
        local_view = full_tensor[slices]
        if tuple(local_view.shape) != tuple(local_dst.shape):
            raise RuntimeError(
                f"Local FSDP2 shard shape mismatch: sliced {tuple(local_view.shape)} != "
                f"param.to_local() {tuple(local_dst.shape)} (global={tuple(full_tensor.shape)})"
            )
        with torch.no_grad():
            local_dst.copy_(local_view.to(device=local_dst.device, dtype=local_dst.dtype))
    else:
        if tuple(full_tensor.shape) != tuple(param.shape):
            raise RuntimeError(
                f"Parameter shape mismatch: source {tuple(full_tensor.shape)} != "
                f"target {tuple(param.shape)}"
            )
        with torch.no_grad():
            param.copy_(full_tensor.to(device=param.device, dtype=param.dtype))


def _slice_full_tensor_to_local_copy(
    param: Any, full_tensor: Any, *, pin_memory: bool = False
) -> Any:
    """Return a CPU tensor sliced to ``param``'s local shard shape (optionally pinned)."""
    import torch

    if _is_dtensor(param):
        from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

        local_shape, global_offset = compute_local_shape_and_global_offset(
            tuple(full_tensor.shape), param.device_mesh, param.placements
        )
        slices = tuple(
            slice(off, off + sz) for off, sz in zip(global_offset, local_shape, strict=True)
        )
        local_view = full_tensor[slices]
        expected_shape = tuple(param.to_local().shape)
        if tuple(local_view.shape) != expected_shape:
            raise RuntimeError(
                f"Local shard shape mismatch while slicing ref tensor: {tuple(local_view.shape)} "
                f"!= {expected_shape}"
            )
        out = (
            local_view.detach().to(device="cpu", dtype=param.to_local().dtype).contiguous().clone()
        )
    else:
        if tuple(full_tensor.shape) != tuple(param.shape):
            raise RuntimeError(
                f"Ref tensor shape mismatch: {tuple(full_tensor.shape)} != {tuple(param.shape)}"
            )
        out = full_tensor.detach().to(device="cpu", dtype=param.dtype).contiguous().clone()

    if pin_memory and torch.cuda.is_available():
        out = out.pin_memory()
    return out


# ---------------------------------------------------------------------------
# Streaming FP8 -> BF16 dequantization & non-persistent buffer recomputation
# ---------------------------------------------------------------------------


def _extract_fp8_block_size(config: Any | None) -> tuple[int, int]:
    default = (128, 128)
    if config is None:
        return default
    for candidate in (config, _config_attr(config, "text_config")):
        qcfg = _config_attr(candidate, "quantization_config")
        if qcfg is None:
            continue
        wbs = _config_attr(qcfg, "weight_block_size")
        if isinstance(wbs, Sequence) and len(wbs) == 2:
            b0, b1 = int(wbs[0]), int(wbs[1])
            if b0 > 0 and b1 > 0:
                return (b0, b1)
    return default


def dequantize_fp8_blockwise(
    weight: Any,
    scale_inv: Any,
    *,
    block_size: tuple[int, int] = (128, 128),
    out_dtype: Any | None = None,
) -> Any:
    """Dequantize an FP8 tensor using its inverse scale (scalar, per-channel, or 2D/3D blockwise)."""
    import torch

    target_dtype = out_dtype if out_dtype is not None else torch.bfloat16
    w_f32 = weight.to(dtype=torch.float32)
    s = scale_inv.to(device=weight.device, dtype=torch.float32)

    if s.ndim == 0 or s.numel() == 1 or tuple(s.shape) == tuple(w_f32.shape):
        return (w_f32 * s).to(dtype=target_dtype)

    if s.ndim == 1 and w_f32.ndim >= 2 and int(s.shape[0]) == int(w_f32.shape[0]):
        s = s.reshape((int(w_f32.shape[0]),) + (1,) * (w_f32.ndim - 1))
        return (w_f32 * s).to(dtype=target_dtype)

    if s.ndim != w_f32.ndim:
        raise ValueError(
            f"Incompatible FP8 weight shape {tuple(w_f32.shape)} and scale_inv shape "
            f"{tuple(s.shape)}"
        )

    ndim = w_f32.ndim
    for dim in range(ndim):
        w_dim = int(w_f32.shape[dim])
        s_dim = int(s.shape[dim])
        if s_dim == w_dim or s_dim == 1:
            continue
        # Prefer declared block_size on the last two dimensions so non-divisible dims
        # (e.g. 1500 with block_size=128 -> ceil(1500/128)=12) expand with exact 128 stride.
        blk: int | None = None
        if dim == ndim - 2 and (w_dim + block_size[0] - 1) // block_size[0] == s_dim:
            blk = block_size[0]
        elif dim == ndim - 1 and (w_dim + block_size[1] - 1) // block_size[1] == s_dim:
            blk = block_size[1]
        else:
            blk = math.ceil(w_dim / s_dim)
        s = s.repeat_interleave(blk, dim=dim)
        if int(s.shape[dim]) > w_dim:
            s = s.narrow(dim, 0, w_dim)

    return (w_f32 * s).to(dtype=target_dtype)


def _extract_rope_theta(cfg: Any, *, default: float = 10000.0) -> float:
    if cfg is None:
        return default
    rope_params = _config_attr(cfg, "rope_parameters")
    if isinstance(rope_params, Mapping):
        theta = rope_params.get("rope_theta")
        if isinstance(theta, (int, float)) and not isinstance(theta, bool) and theta > 0:
            return float(theta)
    theta_attr = _config_attr(cfg, "rope_theta")
    if isinstance(theta_attr, (int, float)) and not isinstance(theta_attr, bool) and theta_attr > 0:
        return float(theta_attr)
    return default


def recompute_glm5_non_persistent_buffers(
    model: Any,
    config: Any,
    *,
    device: Any | None = None,
) -> list[str]:
    """Recompute meta-initialized non-persistent RoPE buffers (vision + text) on ``device``.

    Specifically guarantees ``model.visual.rotary_pos_emb.{inv_freq, original_inv_freq}``
    are recomputed cleanly from ``config.vision_config.rope_parameters["rope_theta"]``
    (plus any text ``rotary_emb`` ``inv_freq`` / ``original_inv_freq`` buffers).
    """
    import torch

    recomputed: list[str] = []
    vision_cfg = _config_attr(config, "vision_config")
    text_cfg = _config_attr(config, "text_config") or config
    vision_theta = _extract_rope_theta(vision_cfg, default=10000.0)
    text_theta = _extract_rope_theta(text_cfg, default=10000.0)

    for mod_name, mod in model.named_modules():
        if not ("rotary" in mod_name.lower() or hasattr(mod, "inv_freq")):
            continue
        inv_buf = getattr(mod, "inv_freq", None)
        if inv_buf is None or not isinstance(inv_buf, torch.Tensor):
            continue
        target_dev = device if device is not None else inv_buf.device
        is_vision = "visual" in mod_name.lower() or "vision" in mod_name.lower()

        new_inv = None
        if is_vision:
            axial_fn = getattr(mod, "compute_axial_rope_parameters", None)
            if callable(axial_fn) and hasattr(mod, "config"):
                try:
                    res = axial_fn(mod.config, device=target_dev)
                    if isinstance(res, tuple) and isinstance(res[0], torch.Tensor):
                        new_inv = res[0]
                        if len(res) >= 2 and hasattr(mod, "attention_scaling"):
                            mod.attention_scaling = res[1]
                except Exception:  # noqa: BLE001
                    new_inv = None
        else:
            rope_init_fn = getattr(mod, "rope_init_fn", None)
            if callable(rope_init_fn) and hasattr(mod, "config"):
                try:
                    res = rope_init_fn(mod.config, device=target_dev)
                    if isinstance(res, tuple) and isinstance(res[0], torch.Tensor):
                        new_inv = res[0]
                        if len(res) >= 2 and hasattr(mod, "attention_scaling"):
                            mod.attention_scaling = res[1]
                except Exception:  # noqa: BLE001
                    new_inv = None

        if new_inv is None or tuple(new_inv.shape) != tuple(inv_buf.shape):
            dim = int(inv_buf.numel()) * 2
            theta = vision_theta if is_vision else text_theta
            new_inv = 1.0 / (
                theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=target_dev) / dim)
            )
            new_inv = new_inv.reshape(inv_buf.shape)

        # RoPE inv_freq / original_inv_freq MUST remain FP32 (never BF16).
        new_inv_fp32 = new_inv.to(device=target_dev, dtype=torch.float32)
        with torch.no_grad():
            if inv_buf.dtype == torch.float32 and inv_buf.device == target_dev:
                inv_buf.copy_(new_inv_fp32)
            else:
                mod._buffers["inv_freq"] = new_inv_fp32.clone()
        recomputed.append(f"{mod_name}.inv_freq")

        orig_buf = getattr(mod, "original_inv_freq", None)
        if orig_buf is not None and isinstance(orig_buf, torch.Tensor):
            with torch.no_grad():
                if orig_buf.dtype == torch.float32 and orig_buf.device == target_dev:
                    orig_buf.copy_(new_inv_fp32)
                else:
                    mod._buffers["original_inv_freq"] = new_inv_fp32.clone()
            recomputed.append(f"{mod_name}.original_inv_freq")

    return recomputed


def _load_weight_map(checkpoint_dir: Path) -> tuple[dict[str, str], list[str]]:
    index_path = checkpoint_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index_doc = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index_doc.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Malformed model.safetensors.index.json in {checkpoint_dir}")
        shard_order = list(dict.fromkeys(weight_map.values()))
        return {str(k): str(v) for k, v in weight_map.items()}, shard_order

    single = checkpoint_dir / "model.safetensors"
    if not single.is_file():
        raise FileNotFoundError(
            f"Expected model.safetensors.index.json or model.safetensors in {checkpoint_dir}"
        )
    from safetensors import safe_open

    with safe_open(str(single), framework="pt", device="cpu") as sf:
        keys = list(sf.keys())
    return {k: "model.safetensors" for k in keys}, ["model.safetensors"]


def _find_scale_key(ckpt_key: str, weight_map: Mapping[str, str]) -> str | None:
    candidates = [
        f"{ckpt_key}_scale_inv",
        f"{ckpt_key}.scale_inv",
    ]
    if ckpt_key.endswith(".weight"):
        stem = ckpt_key[: -len(".weight")]
        candidates.extend((f"{stem}.weight_scale_inv", f"{stem}.scale_inv"))
    for candidate in candidates:
        if candidate and candidate in weight_map:
            return candidate
    return None


_GLM5_HC_RE = re.compile(r"\.(attn|ffn)_hc\.(fn|base|scale)$")


def _resolve_direct_checkpoint_key(
    ckpt_key: str,
    weight_map: Mapping[str, str],
) -> str | None:
    """Resolve a live HF parameter/buffer name to its raw safetensors checkpoint key.

    Handles ``transformers 5.x`` ``glm5_next`` ``conversion_mapping.py`` renamings:
      - ``.self_attn.forget_gate.{f_a_proj,f_b_proj,dt_bias,A_log}`` -> ``.self_attn.{...}``
      - ``.{attn,ffn}_hc.{fn,base,scale}`` -> ``.hc_{attn,ffn}_{fn,base,scale}``
      - ``model.language_model.`` -> ``model.`` (combined with forget_gate / hc renames)
      - ``model.visual.`` -> ``visual.``
      - fused 3D expert parameter names with or without trailing ``.weight``
    """
    base_candidates: list[str] = [ckpt_key]
    if GLM5_HF_FORGET_GATE_SUBSTRING in ckpt_key:
        base_candidates.append(
            ckpt_key.replace(GLM5_HF_FORGET_GATE_SUBSTRING, GLM5_VLLM_SELF_ATTN_SUBSTRING)
        )
    if _GLM5_HC_RE.search(ckpt_key):
        base_candidates.append(_GLM5_HC_RE.sub(r".hc_\1_\2", ckpt_key))
    if ckpt_key.startswith("model.language_model."):
        no_lm = ckpt_key.replace("model.language_model.", "model.", 1)
        base_candidates.append(no_lm)
        if GLM5_HF_FORGET_GATE_SUBSTRING in no_lm:
            base_candidates.append(
                no_lm.replace(GLM5_HF_FORGET_GATE_SUBSTRING, GLM5_VLLM_SELF_ATTN_SUBSTRING)
            )
        if _GLM5_HC_RE.search(no_lm):
            base_candidates.append(_GLM5_HC_RE.sub(r".hc_\1_\2", no_lm))
    elif ckpt_key.startswith("model.") and not ckpt_key.startswith(
        ("model.visual.", "model.vision_tower.")
    ):
        with_lm = ckpt_key.replace("model.", "model.language_model.", 1)
        base_candidates.append(with_lm)
        if GLM5_HF_FORGET_GATE_SUBSTRING in with_lm:
            base_candidates.append(
                with_lm.replace(GLM5_HF_FORGET_GATE_SUBSTRING, GLM5_VLLM_SELF_ATTN_SUBSTRING)
            )
        if _GLM5_HC_RE.search(with_lm):
            base_candidates.append(_GLM5_HC_RE.sub(r".hc_\1_\2", with_lm))
    if ckpt_key.startswith("model.visual."):
        base_candidates.append(ckpt_key.removeprefix("model."))

    seen: set[str] = set()
    for cand in base_candidates:
        if cand in seen:
            continue
        seen.add(cand)
        if cand in weight_map:
            return cand
        if not cand.endswith(".weight") and f"{cand}.weight" in weight_map:
            return f"{cand}.weight"
    return None


def _plan_concat_checkpoint_load(
    ckpt_key: str,
    weight_map: Mapping[str, str],
) -> tuple[tuple[str, ...], int] | None:
    """Detect concatenated ``transformers 5.x`` ``glm5_next`` KDA ``conv1d`` weights.

    Maps ``...self_attn.conv1d.{weight,bias}`` back to checkpoint keys
    ``[...self_attn.q_conv1d.{leaf}, ...self_attn.k_conv1d.{leaf}, ...self_attn.v_conv1d.{leaf}]``
    concatenated along ``dim=0`` (matching ``conversion_mapping.py:799-807``).
    """
    leaf: str | None = None
    for candidate_leaf in ("weight", "bias"):
        suffix = f".self_attn.conv1d.{candidate_leaf}"
        if ckpt_key.endswith(suffix):
            leaf = candidate_leaf
            prefix = ckpt_key[: -len(f".conv1d.{candidate_leaf}")]
            break
    if leaf is None:
        return None

    prefixes = [prefix]
    if prefix.startswith("model.language_model."):
        prefixes.append(prefix.replace("model.language_model.", "model.", 1))
    for p in prefixes:
        src_keys = (
            f"{p}.q_conv1d.{leaf}",
            f"{p}.k_conv1d.{leaf}",
            f"{p}.v_conv1d.{leaf}",
        )
        if all(k in weight_map for k in src_keys):
            return src_keys, 0
    return None


def _plan_fused_expert_load(
    ckpt_key: str,
    param: Any,
    weight_map: Mapping[str, str],
) -> list[tuple[str, int, str]] | None:
    """Detect unfused per-expert 2D checkpoint keys for a fused 3D MoE parameter.

    In ``transformers 5.x``, ``Glm5NextExperts`` may fuse per-expert 2D weights
    ``...mlp.experts.{e}.{gate_proj,up_proj,down_proj}.weight`` into 3D tensors
    ``...mlp.experts.gate_up_proj`` ``[E, 2*I, H]`` and ``...mlp.experts.down_proj``
    ``[E, H, I]``. Returns ``[(src_ckpt_key, expert_idx, piece), ...]`` only for the
    expert slice owned by the local FSDP2 shard, or ``None`` if not a fused expert param.
    """
    if ckpt_key.endswith(".experts.gate_up_proj"):
        prefix = ckpt_key[: -len(".gate_up_proj")]
        if f"{prefix}.0.gate_proj.weight" not in weight_map:
            return None
        pieces = (("gate_proj.weight", "gate"), ("up_proj.weight", "up"))
    elif ckpt_key.endswith(".experts.down_proj"):
        prefix = ckpt_key[: -len(".down_proj")]
        if f"{prefix}.0.down_proj.weight" not in weight_map:
            return None
        pieces = (("down_proj.weight", "down"),)
    else:
        return None

    shape = tuple(int(d) for d in param.shape)
    if len(shape) != 3:
        return None
    num_experts = shape[0]
    if _is_dtensor(param):
        from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

        local_shape, global_offset = compute_local_shape_and_global_offset(
            shape, param.device_mesh, param.placements
        )
        e_start = int(global_offset[0])
        e_end = e_start + int(local_shape[0])
    else:
        e_start, e_end = 0, num_experts

    plan: list[tuple[str, int, str]] = []
    for e_idx in range(e_start, e_end):
        for suffix, piece in pieces:
            src_key = f"{prefix}.{e_idx}.{suffix}"
            if src_key not in weight_map:
                raise RuntimeError(
                    f"Missing per-expert checkpoint key {src_key!r} for fused parameter {ckpt_key!r}"
                )
            plan.append((src_key, e_idx, piece))
    return plan


def _copy_2d_expert_into_fused_param(
    param: Any,
    expert_2d: Any,
    *,
    expert_idx: int,
    piece: str,
) -> None:
    """Copy one dequantized 2D expert matrix directly into its slice of a 3D FSDP2 shard."""
    import torch

    shape = tuple(int(d) for d in param.shape)
    if _is_dtensor(param):
        from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

        local_shape, global_offset = compute_local_shape_and_global_offset(
            shape, param.device_mesh, param.placements
        )
        local_dst = param.to_local()
        local_e = expert_idx - int(global_offset[0])
        row_off, row_sz = int(global_offset[1]), int(local_shape[1])
        col_off, col_sz = int(global_offset[2]), int(local_shape[2])
    else:
        local_dst = param
        local_e = expert_idx
        row_off, row_sz = 0, shape[1]
        col_off, col_sz = 0, shape[2]

    if piece == "down":
        sub = expert_2d[row_off : row_off + row_sz, col_off : col_off + col_sz]
        with torch.no_grad():
            local_dst[local_e].copy_(sub.to(device=local_dst.device, dtype=local_dst.dtype))
        return

    half_rows = shape[1] // 2
    piece_start = 0 if piece == "gate" else half_rows
    piece_end = piece_start + half_rows
    overlap_start = max(row_off, piece_start)
    overlap_end = min(row_off + row_sz, piece_end)
    if overlap_start >= overlap_end:
        return
    src_r0 = overlap_start - piece_start
    src_r1 = overlap_end - piece_start
    dst_r0 = overlap_start - row_off
    dst_r1 = overlap_end - row_off
    sub = expert_2d[src_r0:src_r1, col_off : col_off + col_sz]
    with torch.no_grad():
        local_dst[local_e, dst_r0:dst_r1, :].copy_(
            sub.to(device=local_dst.device, dtype=local_dst.dtype)
        )


_PLE_SHARD_RE = re.compile(r"^(.*)\.shard_(\d+)\.weight$")


def _plan_ple_sharded_load(
    ckpt_key: str,
    param: Any,
    weight_map: Mapping[str, str],
    ckpt_root: Path,
) -> list[tuple[str, int, int, int]] | None:
    """Detect numerically-sharded Qwen4 PLE ``ngram_embedding.shard_{0..N-1}.weight`` keys.

    Returns ``[(src_key, shard_idx, global_row_start, global_row_end), ...]`` sorted strictly
    by numerical ``shard_idx`` (NEVER lexicographically!) using header-only ``get_slice()``
    metadata inspection (zero tensor bytes loaded during planning).
    """
    if not ckpt_key.endswith(".ngram_embedding.weight"):
        return None
    stem = ckpt_key[: -len(".weight")]
    candidate_stems = [stem]
    if stem.startswith("model.language_model."):
        candidate_stems.append(stem.replace("model.language_model.", "model.", 1))

    matched_shards: list[tuple[int, str]] = []
    for cand_stem in candidate_stems:
        prefix = f"{cand_stem}.shard_"
        found: list[tuple[int, str]] = []
        for wkey in weight_map:
            if not wkey.startswith(prefix) or not wkey.endswith(".weight"):
                continue
            m = _PLE_SHARD_RE.match(wkey)
            if m is not None and m.group(1) == cand_stem:
                found.append((int(m.group(2)), wkey))
        if found:
            matched_shards = sorted(found, key=lambda item: item[0])
            break
    if not matched_shards:
        return None

    from safetensors import safe_open

    # Inspect shard row counts via header-only get_slice() grouped by safetensors file.
    by_file: dict[str, list[str]] = {}
    for _idx, src_key in matched_shards:
        by_file.setdefault(weight_map[src_key], []).append(src_key)

    shard_shapes: dict[str, tuple[int, ...]] = {}
    for shard_file, keys in by_file.items():
        with safe_open(str(ckpt_root / shard_file), framework="pt", device="cpu") as sf:
            for src_key in keys:
                shard_shapes[src_key] = tuple(int(d) for d in sf.get_slice(src_key).get_shape())

    expected_rows, expected_cols = int(param.shape[0]), int(param.shape[1])
    plan: list[tuple[str, int, int, int]] = []
    row_cursor = 0
    for shard_idx, src_key in matched_shards:
        shape = shard_shapes[src_key]
        if len(shape) != 2 or shape[1] != expected_cols:
            raise RuntimeError(
                f"PLE shard {src_key!r} has incompatible shape {shape}; "
                f"expected (*, {expected_cols}) for {ckpt_key!r}"
            )
        next_cursor = row_cursor + shape[0]
        plan.append((src_key, shard_idx, row_cursor, next_cursor))
        row_cursor = next_cursor

    if row_cursor != expected_rows:
        raise RuntimeError(
            f"PLE shard row sum ({row_cursor}) != target parameter rows ({expected_rows}) "
            f"for {ckpt_key!r} across {len(plan)} shards"
        )
    return plan


def _copy_ple_shard_into_param(
    param: Any,
    shard_tensor: Any,
    *,
    global_row_start: int,
    global_row_end: int,
) -> bool:
    """Copy the overlapping row slice of one PLE shard into a DTensor or CPU-offloaded param."""
    import torch

    shape = tuple(int(d) for d in param.shape)
    if _is_dtensor(param):
        from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

        local_shape, global_offset = compute_local_shape_and_global_offset(
            shape, param.device_mesh, param.placements
        )
        local_dst = param.to_local()
        l_row0 = int(global_offset[0])
        l_row1 = l_row0 + int(local_shape[0])
        l_col0 = int(global_offset[1])
        l_col1 = l_col0 + int(local_shape[1])
    else:
        local_dst = param
        l_row0, l_row1 = 0, shape[0]
        l_col0, l_col1 = 0, shape[1]

    ov0 = max(l_row0, global_row_start)
    ov1 = min(l_row1, global_row_end)
    if ov0 >= ov1:
        return False
    src_r0 = ov0 - global_row_start
    src_r1 = ov1 - global_row_start
    dst_r0 = ov0 - l_row0
    dst_r1 = ov1 - l_row0
    sub = shard_tensor[src_r0:src_r1, l_col0:l_col1]
    with torch.no_grad():
        local_dst[dst_r0:dst_r1, :].copy_(sub.to(device=local_dst.device, dtype=local_dst.dtype))
    return True


def _detach_ple_ngram_embeddings(base: Any) -> list[tuple[str, Any, Any]]:
    """Detach ``*.ple_embedding.ngram_embedding`` modules before FSDP2 sharding for CPU offload."""
    detached: list[tuple[str, Any, Any]] = []
    for mod_name, mod in base.named_modules():
        if "ngram_embedding" in getattr(mod, "_modules", {}) and (
            mod_name.endswith("ple_embedding") or "ple" in mod_name.split(".")
        ):
            emb = mod._modules.pop("ngram_embedding")
            if emb is not None:
                for p in emb.parameters():
                    p.requires_grad_(False)
                detached.append(
                    (f"{mod_name}.ngram_embedding" if mod_name else "ngram_embedding", mod, emb)
                )
    return detached


def _install_cpu_embedding_offload_hooks(emb_mod: Any) -> None:
    """Ensure ``nn.Embedding`` on CPU seamlessly gathers indices from CUDA and returns on input device."""
    if getattr(emb_mod, "_nlop_cpu_offload_hooked", False):
        return

    device_stack: list[Any] = []

    def _pre_hook(module: Any, args: tuple[Any, ...]) -> tuple[Any, ...]:
        if not args:
            device_stack.append(None)
            return args
        ids = args[0]
        weight_dev = module.weight.device
        if hasattr(ids, "device") and ids.device != weight_dev:
            device_stack.append(ids.device)
            return (ids.to(device=weight_dev, non_blocking=False), *args[1:])
        device_stack.append(None)
        return args

    def _post_hook(_module: Any, _args: Any, output: Any) -> Any:
        orig_dev = device_stack.pop() if device_stack else None
        if orig_dev is not None and hasattr(output, "to") and output.device != orig_dev:
            return output.to(device=orig_dev, non_blocking=False)
        return output

    emb_mod.register_forward_pre_hook(_pre_hook)
    emb_mod.register_forward_hook(_post_hook)
    emb_mod._nlop_cpu_offload_hooked = True


def _materialize_and_reattach_ple_embeddings(
    detached: list[tuple[str, Any, Any]],
    *,
    pin_memory: bool = False,
) -> dict[str, Any]:
    """Materialize detached PLE ``ngram_embedding`` tables on CPU RAM (pinned if CUDA available)."""
    import torch

    offloaded_names: list[str] = []
    pinned_count = 0
    total_bytes = 0
    for full_name, parent_mod, emb_mod in detached:
        emb_mod.to_empty(device="cpu")
        for p in emb_mod.parameters():
            p.requires_grad_(False)
            total_bytes += int(p.numel() * p.element_size())
            if pin_memory and torch.cuda.is_available():
                try:
                    p.data = p.data.pin_memory()
                    pinned_count += 1
                except RuntimeError:
                    pass
        _install_cpu_embedding_offload_hooks(emb_mod)
        parent_mod._modules["ngram_embedding"] = emb_mod
        offloaded_names.append(full_name)
    return {
        "ple_cpu_offload": bool(offloaded_names),
        "ple_offloaded_modules": offloaded_names,
        "ple_cpu_bytes": total_bytes,
        "ple_cpu_pinned": pinned_count > 0,
    }


def load_qwen4_checkpoint_into_fsdp2(
    model: Any,
    checkpoint_dir: str | Path,
    *,
    device: Any,
    config: Any | None = None,
    rank: int = 0,
) -> dict[str, Any]:
    """Stream Qwen4 MoE safetensors shards into FSDP2 DTensors (and/or CPU-offloaded PLE).

    Specifically handles:
      - Dropping ``mtp.*`` multi-token prediction checkpoint keys cleanly (~1.65 GB saved).
      - Streaming the 128 numerically-sharded ``*.ngram_embedding.shard_{0..127}.weight``
        tensors via row-overlap slicing directly into FSDP2 DTensors OR CPU-offloaded PLE
        weight memory (~320 MB peak per shard instead of 40.96 GB peak concat).
      - Streaming all standard BF16/FP32/optional-FP8 parameters and persistent PLE buffers
        (``layer_multipliers``, ``ngram_heads_offsets``, ``ngram_heads_vocab_sizes``).
      - Recomputing non-persistent text + vision RoPE ``inv_freq`` / ``original_inv_freq`` buffers.
    """
    import torch
    from safetensors import safe_open

    ckpt_root = Path(checkpoint_dir).resolve(strict=True)
    cfg = config if config is not None else getattr(model, "config", None)
    block_size = _extract_fp8_block_size(cfg)
    raw_weight_map, raw_shard_order = _load_weight_map(ckpt_root)

    mtp_keys_dropped = sum(1 for k in raw_weight_map if k == "mtp" or k.startswith("mtp."))
    weight_map = {
        k: v for k, v in raw_weight_map.items() if not (k == "mtp" or k.startswith("mtp."))
    }
    shard_order = list(dict.fromkeys(v for v in raw_shard_order if v in set(weight_map.values())))

    target_map: dict[str, tuple[str, Any]] = {}
    persistent_keys: set[str] = set()
    for name, param in model.named_parameters():
        if ".lora_" in name:
            continue
        ckpt_key = _peft_base_param_to_checkpoint_key(name)
        if ckpt_key == "mtp" or ckpt_key.startswith("mtp."):
            continue
        target_map[ckpt_key] = (name, param)
        persistent_keys.add(ckpt_key)

    non_persistent_buf_names: set[str] = set()
    for mod_name, mod in model.named_modules():
        for b_name in getattr(mod, "_non_persistent_buffers_set", ()):
            full_b = f"{mod_name}.{b_name}" if mod_name else b_name
            non_persistent_buf_names.add(full_b)
    for name, buf in model.named_buffers():
        ckpt_key = _peft_base_param_to_checkpoint_key(name)
        if ckpt_key in target_map or ckpt_key == "mtp" or ckpt_key.startswith("mtp."):
            continue
        is_non_persistent = name in non_persistent_buf_names
        if not is_non_persistent:
            target_map[ckpt_key] = (name, buf)
            persistent_keys.add(ckpt_key)
        elif _resolve_direct_checkpoint_key(ckpt_key, weight_map) is not None:
            target_map[ckpt_key] = (name, buf)

    direct_by_shard: dict[str, list[tuple[str, str]]] = {s: [] for s in shard_order}
    ple_by_shard: dict[str, list[tuple[str, str, int, int, int]]] = {s: [] for s in shard_order}
    ple_expected: dict[str, int] = {}
    ple_seen: dict[str, int] = {}
    ple_shards_copied = 0
    ple_shards_total = 0

    for ckpt_key, (_pname, param) in target_map.items():
        direct_src = _resolve_direct_checkpoint_key(ckpt_key, weight_map)
        if direct_src is not None:
            direct_by_shard.setdefault(weight_map[direct_src], []).append((ckpt_key, direct_src))
            continue
        ple_plan = _plan_ple_sharded_load(ckpt_key, param, weight_map, ckpt_root)
        if ple_plan is not None:
            ple_expected[ckpt_key] = len(ple_plan)
            ple_seen[ckpt_key] = 0
            ple_shards_total += len(ple_plan)
            for src_key, shard_idx, r0, r1 in ple_plan:
                ple_by_shard.setdefault(weight_map[src_key], []).append(
                    (ckpt_key, src_key, shard_idx, r0, r1)
                )

    fp8_dtypes = tuple(
        getattr(torch, dt_name)
        for dt_name in ("float8_e4m3fn", "float8_e4m3fnuz", "float8_e5m2", "float8_e5m2fnuz")
        if hasattr(torch, dt_name)
    )
    loaded_keys: set[str] = set()
    dequantized_count = 0
    t0 = time.perf_counter()

    def _load_tensor(
        sf: Any, shard_name: str, src_key: str, target_dev: Any, target_dtype: Any
    ) -> Any:
        nonlocal dequantized_count
        tensor = sf.get_tensor(src_key).to(device=target_dev, non_blocking=False)
        scale_key = _find_scale_key(src_key, weight_map)
        if scale_key is not None:
            scale_shard = weight_map[scale_key]
            if scale_shard == shard_name:
                scale_inv = sf.get_tensor(scale_key)
            else:
                with safe_open(str(ckpt_root / scale_shard), framework="pt", device="cpu") as ssf:
                    scale_inv = ssf.get_tensor(scale_key)
            deq = dequantize_fp8_blockwise(
                tensor, scale_inv, block_size=block_size, out_dtype=target_dtype
            )
            del tensor, scale_inv
            dequantized_count += 1
            return deq
        if fp8_dtypes and tensor.dtype in fp8_dtypes:
            raise RuntimeError(
                f"FP8 tensor {src_key!r} is missing its corresponding _scale_inv tensor"
            )
        return tensor

    def _prefetch_shards_to_page_cache(paths: list[Path], max_workers: int = 8) -> None:
        from concurrent.futures import ThreadPoolExecutor

        def _read_one(p: Path) -> None:
            buf = bytearray(16 * 1024 * 1024)
            with p.open("rb") as fh:
                while fh.readinto(buf):
                    pass

        if not paths:
            return
        workers = max(1, min(max_workers, len(paths)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_read_one, paths))

    active_shards = [
        ckpt_root / s
        for s in shard_order
        if (direct_by_shard.get(s) or ple_by_shard.get(s)) and (ckpt_root / s).is_file()
    ]
    if rank == 0 and len(active_shards) > 1:
        _prefetch_shards_to_page_cache(active_shards, max_workers=8)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()

    for shard_name in shard_order:
        shard_direct = direct_by_shard.get(shard_name) or []
        shard_ple = ple_by_shard.get(shard_name) or []
        if not shard_direct and not shard_ple:
            continue
        shard_path = ckpt_root / shard_name
        with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
            for ckpt_key, src_key in shard_direct:
                _pname, param = target_map[ckpt_key]
                local_view = _param_local_view(param)
                loaded_t = _load_tensor(
                    sf, shard_name, src_key, local_view.device, local_view.dtype
                )
                _slice_full_tensor_into_param(param, loaded_t)
                del loaded_t
                loaded_keys.add(ckpt_key)

            for ckpt_key, src_key, _shard_idx, r0, r1 in shard_ple:
                _pname, param = target_map[ckpt_key]
                # Check row overlap BEFORE reading tensor bytes from safetensors!
                shape = tuple(int(d) for d in param.shape)
                if _is_dtensor(param):
                    from torch.distributed.tensor._utils import (
                        compute_local_shape_and_global_offset,
                    )

                    l_shape, g_off = compute_local_shape_and_global_offset(
                        shape, param.device_mesh, param.placements
                    )
                    l_r0 = int(g_off[0])
                    l_r1 = l_r0 + int(l_shape[0])
                else:
                    l_r0, l_r1 = 0, shape[0]
                if max(l_r0, r0) < min(l_r1, r1):
                    shard_t = sf.get_tensor(src_key)
                    if _copy_ple_shard_into_param(
                        param, shard_t, global_row_start=r0, global_row_end=r1
                    ):
                        ple_shards_copied += 1
                    del shard_t
                ple_seen[ckpt_key] += 1
        gc.collect()

    for ckpt_key, expected_n in ple_expected.items():
        if ple_seen.get(ckpt_key, 0) == expected_n:
            loaded_keys.add(ckpt_key)

    missing_params = persistent_keys - loaded_keys
    if "lm_head.weight" in missing_params:
        embed_candidates = [
            "model.language_model.embed_tokens.weight",
            "model.embed_tokens.weight",
        ]
        embed_key = next((k for k in embed_candidates if k in weight_map), None)
        tie_word_emb = bool(
            _config_attr(cfg, "tie_word_embeddings", False)
            or _config_attr(_config_attr(cfg, "text_config"), "tie_word_embeddings", False)
        )
        if embed_key is not None and tie_word_emb:
            with safe_open(
                str(ckpt_root / weight_map[embed_key]), framework="pt", device="cpu"
            ) as sf:
                emb = sf.get_tensor(embed_key).to(device=device)
            _slice_full_tensor_into_param(target_map["lm_head.weight"][1], emb)
            del emb
            loaded_keys.add("lm_head.weight")
            missing_params.discard("lm_head.weight")

    if missing_params:
        raise RuntimeError(
            f"Qwen4 streaming checkpoint load missed {len(missing_params)} persistent parameters/buffers "
            f"(first 5: {sorted(missing_params)[:5]})"
        )

    recomputed = recompute_qwen4_non_persistent_buffers(model, cfg, device=device)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "rank": rank,
        "shards_read": len(shard_order),
        "tensors_loaded": len(loaded_keys),
        "fp8_dequantized": dequantized_count,
        "mtp_keys_dropped": mtp_keys_dropped,
        "ple_shards_total": ple_shards_total,
        "ple_shards_copied": ple_shards_copied,
        "recomputed_buffers": recomputed,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def load_fp8_checkpoint_into_fsdp2(
    model: Any,
    checkpoint_dir: str | Path,
    *,
    device: Any,
    config: Any | None = None,
    rank: int = 0,
) -> dict[str, Any]:
    """Stream safetensors shards sequentially into FSDP2 DTensors with on-GPU FP8->BF16 dequant.

    Keeps host RAM delta minimal (< 2 GiB on 314B GLM-5.3-Flash) by opening one shard
    at a time, dequantizing each FP8 tensor+scale_inv pair directly on ``device``,
    slicing into ``param.to_local()`` via ``compute_local_shape_and_global_offset``,
    handling both fused 3D MoE tensors and unfused per-expert 2D MoE safetensors keys,
    and recomputing non-persistent vision/text RoPE buffers immediately afterward.
    """
    import torch
    from safetensors import safe_open

    ckpt_root = Path(checkpoint_dir).resolve(strict=True)
    cfg = config if config is not None else getattr(model, "config", None)
    block_size = _extract_fp8_block_size(cfg)
    weight_map, shard_order = _load_weight_map(ckpt_root)

    # Build checkpoint_key -> (model_param_name, param_or_buffer) lookup excluding LoRA weights.
    target_map: dict[str, tuple[str, Any]] = {}
    persistent_keys: set[str] = set()
    for name, param in model.named_parameters():
        if ".lora_" in name:
            continue
        ckpt_key = _peft_base_param_to_checkpoint_key(name)
        target_map[ckpt_key] = (name, param)
        persistent_keys.add(ckpt_key)

    # Identify persistent buffers (e.g. e_score_correction_bias on all 42 MoE routers) vs
    # non-persistent buffers (e.g. rotary_pos_emb.{inv_freq,original_inv_freq}).
    non_persistent_buf_names: set[str] = set()
    for mod_name, mod in model.named_modules():
        for b_name in getattr(mod, "_non_persistent_buffers_set", ()):
            full_b = f"{mod_name}.{b_name}" if mod_name else b_name
            non_persistent_buf_names.add(full_b)
    for name, buf in model.named_buffers():
        ckpt_key = _peft_base_param_to_checkpoint_key(name)
        if ckpt_key in target_map:
            continue
        is_non_persistent = name in non_persistent_buf_names
        if not is_non_persistent:
            target_map[ckpt_key] = (name, buf)
            persistent_keys.add(ckpt_key)
        elif _resolve_direct_checkpoint_key(ckpt_key, weight_map) is not None:
            target_map[ckpt_key] = (name, buf)

    # Group direct keys, concatenated KDA conv1d keys, and unfused per-expert 2D MoE sub-keys by shard.
    direct_by_shard: dict[str, list[tuple[str, str]]] = {shard: [] for shard in shard_order}
    concat_by_shard: dict[str, list[tuple[str, tuple[str, ...], int]]] = {
        shard: [] for shard in shard_order
    }
    expert_by_shard: dict[str, list[tuple[str, str, int, str]]] = {
        shard: [] for shard in shard_order
    }
    fused_expert_expected: dict[str, int] = {}
    fused_expert_loaded: dict[str, int] = {}

    for ckpt_key, (_pname, param) in target_map.items():
        direct_src = _resolve_direct_checkpoint_key(ckpt_key, weight_map)
        if direct_src is not None:
            direct_by_shard.setdefault(weight_map[direct_src], []).append((ckpt_key, direct_src))
            continue
        concat_plan = _plan_concat_checkpoint_load(ckpt_key, weight_map)
        if concat_plan is not None:
            src_keys, cat_dim = concat_plan
            concat_by_shard.setdefault(weight_map[src_keys[0]], []).append(
                (ckpt_key, src_keys, cat_dim)
            )
            continue
        alt_key = (
            ckpt_key.replace("model.language_model.", "model.", 1)
            if ckpt_key.startswith("model.language_model.")
            else None
        )
        plan = _plan_fused_expert_load(ckpt_key, param, weight_map)
        if plan is None and alt_key is not None:
            plan = _plan_fused_expert_load(alt_key, param, weight_map)
        if plan is not None:
            fused_expert_expected[ckpt_key] = len(plan)
            fused_expert_loaded[ckpt_key] = 0
            for src_key, e_idx, piece in plan:
                expert_by_shard.setdefault(weight_map[src_key], []).append(
                    (ckpt_key, src_key, e_idx, piece)
                )

    fp8_dtypes = tuple(
        getattr(torch, dt_name)
        for dt_name in ("float8_e4m3fn", "float8_e4m3fnuz", "float8_e5m2", "float8_e5m2fnuz")
        if hasattr(torch, dt_name)
    )

    loaded_keys: set[str] = set()
    dequantized_count = 0
    t0 = time.perf_counter()

    def _load_and_maybe_dequant(sf: Any, shard_name: str, src_key: str, target_dtype: Any) -> Any:
        nonlocal dequantized_count
        tensor = sf.get_tensor(src_key).to(device=device, non_blocking=False)
        scale_key = _find_scale_key(src_key, weight_map)
        if scale_key is not None:
            scale_shard = weight_map[scale_key]
            if scale_shard == shard_name:
                scale_inv = sf.get_tensor(scale_key)
            else:
                with safe_open(str(ckpt_root / scale_shard), framework="pt", device="cpu") as ssf:
                    scale_inv = ssf.get_tensor(scale_key)
            deq = dequantize_fp8_blockwise(
                tensor, scale_inv, block_size=block_size, out_dtype=target_dtype
            )
            del tensor, scale_inv
            dequantized_count += 1
            return deq
        if fp8_dtypes and tensor.dtype in fp8_dtypes:
            raise RuntimeError(
                f"FP8 tensor {src_key!r} is missing its corresponding _scale_inv tensor"
            )
        return tensor

    for shard_name in shard_order:
        shard_direct = direct_by_shard.get(shard_name) or []
        shard_concat = concat_by_shard.get(shard_name) or []
        shard_expert = expert_by_shard.get(shard_name) or []
        if not shard_direct and not shard_concat and not shard_expert:
            continue
        shard_path = ckpt_root / shard_name
        with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
            for ckpt_key, src_key in shard_direct:
                _param_name, param = target_map[ckpt_key]
                target_dtype = _param_local_view(param).dtype
                loaded_tensor = _load_and_maybe_dequant(sf, shard_name, src_key, target_dtype)
                _slice_full_tensor_into_param(param, loaded_tensor)
                del loaded_tensor
                loaded_keys.add(ckpt_key)

            for ckpt_key, src_keys, cat_dim in shard_concat:
                _param_name, param = target_map[ckpt_key]
                target_dtype = _param_local_view(param).dtype
                parts: list[Any] = []
                for src_key in src_keys:
                    src_shard = weight_map[src_key]
                    if src_shard == shard_name:
                        part = _load_and_maybe_dequant(sf, shard_name, src_key, target_dtype)
                    else:
                        with safe_open(
                            str(ckpt_root / src_shard), framework="pt", device="cpu"
                        ) as xsf:
                            part = _load_and_maybe_dequant(xsf, src_shard, src_key, target_dtype)
                    parts.append(part.to(dtype=target_dtype))
                merged = torch.cat(parts, dim=cat_dim)
                _slice_full_tensor_into_param(param, merged)
                del parts, merged
                loaded_keys.add(ckpt_key)

            for ckpt_key, src_key, e_idx, piece in shard_expert:
                _param_name, param = target_map[ckpt_key]
                target_dtype = _param_local_view(param).dtype
                expert_2d = _load_and_maybe_dequant(sf, shard_name, src_key, target_dtype)
                _copy_2d_expert_into_fused_param(param, expert_2d, expert_idx=e_idx, piece=piece)
                del expert_2d
                fused_expert_loaded[ckpt_key] += 1
        gc.collect()

    for ckpt_key, expected_n in fused_expert_expected.items():
        if fused_expert_loaded.get(ckpt_key, 0) == expected_n:
            loaded_keys.add(ckpt_key)

    # Handle tied lm_head <-> embed_tokens when tie_word_embeddings=True and lm_head omitted.
    missing_params = persistent_keys - loaded_keys
    if "lm_head.weight" in missing_params:
        embed_candidates = [
            "model.language_model.embed_tokens.weight",
            "model.embed_tokens.weight",
        ]
        embed_key = next((k for k in embed_candidates if k in weight_map), None)
        tie_word_emb = bool(
            _config_attr(cfg, "tie_word_embeddings", False)
            or _config_attr(_config_attr(cfg, "text_config"), "tie_word_embeddings", False)
        )
        if embed_key is not None and tie_word_emb:
            with safe_open(
                str(ckpt_root / weight_map[embed_key]), framework="pt", device="cpu"
            ) as sf:
                emb = sf.get_tensor(embed_key).to(device=device)
            _slice_full_tensor_into_param(target_map["lm_head.weight"][1], emb)
            del emb
            loaded_keys.add("lm_head.weight")
            missing_params.discard("lm_head.weight")

    if missing_params:
        raise RuntimeError(
            f"Streaming checkpoint load missed {len(missing_params)} persistent base parameters/buffers "
            f"(first 5: {sorted(missing_params)[:5]})"
        )

    recomputed = recompute_glm5_non_persistent_buffers(model, cfg, device=device)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "rank": rank,
        "shards_read": len(shard_order),
        "tensors_loaded": len(loaded_keys),
        "fp8_dequantized": dequantized_count,
        "recomputed_buffers": recomputed,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Granular FSDP2 model construction + deterministic LoRA init
# ---------------------------------------------------------------------------


def _collect_fp32_strict_patterns(base: Any) -> list[str]:
    """Collect union of ``_keep_in_fp32_modules_strict`` and ``_keep_in_fp32_modules``."""
    patterns: list[str] = []
    seen: set[str] = set()
    containers: list[Any] = [base]
    inner = getattr(base, "model", None)
    if inner is not None:
        containers.append(inner)
        for sub_name in ("language_model", "visual", "vision_tower"):
            sub = getattr(inner, sub_name, None)
            if sub is not None:
                containers.append(sub)
    for obj in containers:
        for attr in ("_keep_in_fp32_modules_strict", "_keep_in_fp32_modules"):
            vals = getattr(obj, attr, None)
            if vals:
                for item in vals:
                    pat = str(item)
                    if pat and pat not in seen:
                        seen.add(pat)
                        patterns.append(pat)
    return patterns


def _matches_fp32_strict(full_name: str, patterns: Sequence[str]) -> bool:
    for pat in patterns:
        if not pat:
            continue
        if pat in full_name:
            return True
        try:
            if re.search(pat, full_name):
                return True
        except re.error:
            continue
    return False


_ALWAYS_FP32_BUFFER_NAMES = frozenset({"inv_freq", "original_inv_freq"})


def _cast_meta_model_dtypes(
    base: Any,
    *,
    extra_patterns: Sequence[str] = (),
    allow_fp32_strict: bool = True,
) -> list[str]:
    """Cast base weights to BF16 while keeping ``_keep_in_fp32_modules_strict`` & RoPE in FP32.

    Matches patterns against BOTH module names AND full ``<module>.<param/buffer>``
    names so parameter/buffer-level entries in GLM-5.3 / Qwen4 ``_keep_in_fp32_modules_strict``
    (``e_score_correction_bias``, ``conv1d``, ``dt_bias``, ``A_log``, ``hyper_connection``,
    ``gated_residual``, norms, etc.) stay in FP32, preserves non-persistent RoPE ``inv_freq`` /
    ``original_inv_freq`` buffers in FP32, and preserves tied parameter object identity.
    """
    import torch

    patterns = _collect_fp32_strict_patterns(base) if allow_fp32_strict else []
    if allow_fp32_strict:
        for pat in extra_patterns:
            if pat and pat not in patterns:
                patterns.append(str(pat))
    fp32_kept: list[str] = []
    memo: dict[tuple[int, Any], Any] = {}

    for mod_name, mod in base.named_modules():
        non_persistent = getattr(mod, "_non_persistent_buffers_set", ())
        for p_name, param in list(mod._parameters.items()):
            if param is None or not param.is_floating_point():
                continue
            full_name = f"{mod_name}.{p_name}" if mod_name else p_name
            keep_fp32 = bool(patterns) and _matches_fp32_strict(full_name, patterns)
            target_dtype = torch.float32 if keep_fp32 else torch.bfloat16
            if keep_fp32:
                fp32_kept.append(full_name)
            if param.dtype != target_dtype:
                cache_key = (id(param), target_dtype)
                if cache_key not in memo:
                    memo[cache_key] = torch.nn.Parameter(
                        param.to(dtype=target_dtype), requires_grad=param.requires_grad
                    )
                mod._parameters[p_name] = memo[cache_key]
        for b_name, buf in list(mod._buffers.items()):
            if buf is None or not buf.is_floating_point():
                continue
            full_name = f"{mod_name}.{b_name}" if mod_name else b_name
            keep_fp32 = (
                b_name in _ALWAYS_FP32_BUFFER_NAMES
                or b_name in non_persistent
                or (bool(patterns) and _matches_fp32_strict(full_name, patterns))
            )
            target_dtype = torch.float32 if keep_fp32 else torch.bfloat16
            if keep_fp32:
                fp32_kept.append(full_name)
            if buf.dtype != target_dtype:
                mod._buffers[b_name] = buf.to(dtype=target_dtype)
    return fp32_kept


def _init_fsdp2_fresh_lora(model: Any, *, seed: int = 42) -> int:
    """Deterministically initialize sharded LoRA A (Kaiming uniform) and LoRA B (exact zero)."""
    import torch

    lora_params = sorted(
        ((name, param) for name, param in model.named_parameters() if param.requires_grad),
        key=lambda item: item[0],
    )
    for idx, (name, param) in enumerate(lora_params):
        local = _param_local_view(param)
        if ".lora_B." in name:
            with torch.no_grad():
                local.zero_()
        elif ".lora_A." in name:
            # Generate full global Kaiming matrix on CPU with identical seed across all ranks
            # so fan_in and per-rank slices match single-GPU initialization exactly.
            gen = torch.Generator(device="cpu").manual_seed(int(seed) + idx * 1009 + 17)
            full_a = torch.empty(tuple(param.shape), dtype=torch.float32, device="cpu")
            torch.nn.init.kaiming_uniform_(full_a, a=math.sqrt(5), generator=gen)
            _slice_full_tensor_into_param(param, full_a)
        else:
            raise RuntimeError(f"Unexpected non-LoRA trainable parameter during init: {name!r}")
    return len(lora_params)


def _locate_decoder_layers_and_vision_blocks(base: Any) -> tuple[Sequence[Any], Sequence[Any]]:
    inner = getattr(base, "model", base)
    lm = getattr(inner, "language_model", inner)
    decoder_layers = getattr(lm, "layers", None)
    if decoder_layers is None:
        raise RuntimeError("Cannot locate decoder layers on base model for granular FSDP2 sharding")
    vision_blocks: Sequence[Any] = ()
    visual = getattr(inner, "visual", None)
    if visual is not None:
        vision_blocks = getattr(visual, "blocks", None) or getattr(visual, "layers", ()) or ()
    if not vision_blocks:
        vision_tower = getattr(inner, "vision_tower", None)
        if vision_tower is not None:
            vision_blocks = (
                getattr(vision_tower, "layers", None) or getattr(vision_tower, "blocks", ()) or ()
            )
    return decoder_layers, vision_blocks


def _call_select_lora_targets(
    fn: Callable[..., list[str]],
    base: Any,
    *,
    lora_targets: str,
    allow_vision_lora: bool = False,
    vision_lora_scope: str = "merger",
    vision_top_blocks: int = 6,
) -> list[str]:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(base)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    kwargs: dict[str, Any] = {}
    if "lora_targets" in sig.parameters or has_var_kw:
        kwargs["lora_targets"] = lora_targets
    if "allow_vision_lora" in sig.parameters or has_var_kw:
        kwargs["allow_vision_lora"] = allow_vision_lora
    if "vision_lora_scope" in sig.parameters or has_var_kw:
        kwargs["vision_lora_scope"] = vision_lora_scope
    if "vision_top_blocks" in sig.parameters or has_var_kw:
        kwargs["vision_top_blocks"] = vision_top_blocks
    return fn(base, **kwargs)


def _infer_inkling2_lora_preset_from_init_cfg(init_cfg: Mapping[str, Any]) -> str | None:
    return infer_inkling2_lora_preset_from_targets(init_cfg.get("target_modules"))


def _call_post_cast_meta_patch(
    fn: Callable[..., Any],
    base: Any,
    config: Any,
    *,
    model_path: str | Path,
) -> Any:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(base, config)
    if "model_path" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    ):
        return fn(base, config, model_path=model_path)
    return fn(base, config)


def _move_module_buffers_to_device(root_mod: Any, target_device: Any) -> int:
    """Move all non-None module buffers to ``target_device`` without touching FSDP parameters."""
    moved = 0
    for mod in root_mod.modules():
        for b_name, buf in list(mod._buffers.items()):
            if buf is not None and buf.device != target_device:
                mod._buffers[b_name] = buf.to(device=target_device)
                moved += 1
    return moved


def build_fsdp2_lora_model(
    model_path: str | Path,
    *,
    mesh: Any,
    device: Any,
    lora_rank: int = 16,
    lora_alpha: int | None = None,
    lora_dropout: float = 0.0,
    attn_implementation: str = "auto",
    lora_targets: str = "auto",
    gradient_checkpointing: bool = True,
    init_adapter: str | Path | None = None,
    model_family: str = "auto",
    revision: str | None = None,
    seed: int = 42,
    install_kda_patch: bool = True,
    rank: int = 0,
    trust_remote_code: bool | None = None,
    allow_vision_lora: bool = False,
    vision_lora_scope: str = "merger",
    vision_top_blocks: int = 6,
    ple_cpu_offload: bool = False,
    full_ft: bool = False,
    cpu_offload: bool = False,
) -> dict[str, Any]:
    """Build a meta-initialized, granularly FSDP2-sharded BF16/packed-quant+LoRA (or full-FT) model and stream weights.

    Granular FSDP2 wrapping order (live-verified on 4x/6x/8xB200):
      1. ``fully_shard(layer.mlp, mesh=mesh, mp_policy=mp, reshard_after_forward=True)``
      2. ``fully_shard(layer, mesh=mesh, mp_policy=mp, reshard_after_forward=True)``
      3. ``fully_shard(block, mesh=mesh, mp_policy=mp, reshard_after_forward=True)`` for vision blocks
      4. ``fully_shard(model, mesh=mesh, mp_policy=mp, reshard_after_forward=True)``
    with ``MixedPrecisionPolicy(param_dtype=None, reduce_dtype=torch.float32)``.
    When ``cpu_offload=True``, every ``fully_shard(...)`` call receives
    ``offload_policy=CPUOffloadPolicy(pin_memory=True)`` so sharded parameters and
    gradients reside in pinned CPU RAM when not actively executing forward/backward.
    When ``ple_cpu_offload=True``, Qwen4's frozen ``ple_embedding.ngram_embedding`` table
    is detached before ``fully_shard``/``to_empty(device)``, materialized on host CPU RAM,
    and re-attached so GPU resident weights drop by ~40.96 GB.
    When ``full_ft=True``, PEFT LoRA wrapping is skipped and trainable floating-point
    parameters have ``requires_grad_(True)`` before ``fully_shard``.
    """
    import torch
    from peft import LoraConfig, get_peft_model
    from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, fully_shard
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

    if full_ft and init_adapter is not None:
        raise ValueError("--init-adapter is not supported when full_ft=True")
    if not full_ft and gradient_checkpointing and float(lora_dropout) != 0.0:
        raise ValueError("gradient_checkpointing requires lora_dropout == 0.0")
    if vision_lora_scope not in VISION_LORA_SCOPES:
        raise ValueError(
            f"Unsupported vision_lora_scope {vision_lora_scope!r}; "
            f"expected one of {VISION_LORA_SCOPES}"
        )

    eff_trust_remote_code = resolve_trust_remote_code(
        trust_remote_code,
        family=model_family if model_family != "auto" else None,
        weights_dir=model_path,
    )
    load_kwargs: dict[str, Any] = {"trust_remote_code": eff_trust_remote_code}
    if Path(str(model_path)).is_dir():
        load_kwargs["local_files_only"] = True
    if revision is not None:
        load_kwargs["revision"] = revision

    config = AutoConfig.from_pretrained(str(model_path), **load_kwargs)
    family = resolve_model_family(model_family, config=config)
    spec = get_node_loader_spec(family)

    kda_patched = False
    if install_kda_patch and spec.pre_build_patch is not None:
        kda_patched = bool(spec.pre_build_patch())

    if family.is_inkling and attn_implementation == "sdpa":
        raise ValueError(
            f"{family.name!r} text attention does not support attn_implementation='sdpa' "
            "(per-token attention sinks + AttnRes); pass 'auto' (resolves text=eager, vision=sdpa) "
            "or 'eager'"
        )
    eff_attn = (
        spec.default_attn_implementation if attn_implementation == "auto" else attn_implementation
    )
    eff_vision_attn = (
        (spec.default_vision_attn_implementation or eff_attn)
        if attn_implementation == "auto"
        else attn_implementation
    )
    config._attn_implementation = eff_attn
    config.use_cache = False
    text_cfg = getattr(config, "text_config", None)
    if text_cfg is not None:
        text_cfg._attn_implementation = eff_attn
        if hasattr(text_cfg, "use_cache"):
            text_cfg.use_cache = False
    vision_cfg = getattr(config, "vision_config", None)
    if vision_cfg is not None:
        vision_cfg._attn_implementation = eff_vision_attn
        if hasattr(vision_cfg, "use_cache"):
            vision_cfg.use_cache = False

    resolved_rank = 0 if full_ft else int(lora_rank)
    resolved_alpha = (
        0 if full_ft else (int(lora_alpha) if lora_alpha is not None else resolved_rank * 2)
    )
    resolved_lora_targets = "full_ft" if full_ft else str(lora_targets)
    if init_adapter is not None:
        init_cfg_path = Path(init_adapter) / "adapter_config.json"
        if not init_cfg_path.is_file():
            raise FileNotFoundError(f"Missing --init-adapter adapter_config.json: {init_cfg_path}")
        init_cfg = json.loads(init_cfg_path.read_text(encoding="utf-8"))
        if not isinstance(init_cfg, dict):
            raise ValueError(
                f"--init-adapter adapter_config.json must be a JSON object: {init_cfg_path}"
            )
        if not allow_vision_lora:
            _validate_source_adapter_config_no_vision(init_cfg)
        if "r" in init_cfg:
            resolved_rank = int(init_cfg["r"])
        if "lora_alpha" in init_cfg:
            resolved_alpha = int(init_cfg["lora_alpha"])
        if resolved_lora_targets == "auto" and family.name == "inkling2":
            inferred = _infer_inkling2_lora_preset_from_init_cfg(init_cfg)
            if inferred is not None:
                resolved_lora_targets = inferred

    with torch.device("meta"):
        if family.name == "glm5_next":
            from transformers import Glm5NextForConditionalGeneration

            base = Glm5NextForConditionalGeneration(config)
        elif family.name == "inkling2":
            from transformers import Inkling2ForConditionalGeneration

            base = Inkling2ForConditionalGeneration(config)
        else:
            from_cfg_kwargs: dict[str, Any] = {"attn_implementation": eff_attn}
            if eff_trust_remote_code:
                from_cfg_kwargs["trust_remote_code"] = True
            is_text_only_cfg = not hasattr(config, "vision_config") and str(
                _config_attr(config, "model_type") or ""
            ) in ("qwen3_5_text", "qwen3_5_moe_text")
            if is_text_only_cfg:
                base = AutoModelForCausalLM.from_config(config, **from_cfg_kwargs)
            else:
                try:
                    base = AutoModelForImageTextToText.from_config(config, **from_cfg_kwargs)
                except ValueError:
                    base = AutoModelForCausalLM.from_config(config, **from_cfg_kwargs)
        base.config.use_cache = False
        inner_vt = getattr(getattr(base, "model", None), "vision_tower", None)
        if inner_vt is not None and hasattr(inner_vt, "config"):
            inner_vt.config._attn_implementation = eff_vision_attn

        _cast_meta_model_dtypes(
            base,
            extra_patterns=spec.extra_fp32_strict_patterns,
            allow_fp32_strict=not full_ft,
        )

        # Install packed quantized experts AFTER _cast_meta_model_dtypes so uint8 / float8_e4m3fn
        # / FP32 amax & outer_scale_denominator are never cast to BF16!
        if spec.post_cast_meta_patch is not None:
            _call_post_cast_meta_patch(
                spec.post_cast_meta_patch, base, config, model_path=model_path
            )

        if full_ft:
            target_modules: list[str] = []
            model = base
            for name, param in model.named_parameters():
                lower = name.lower()
                is_vis = "vision" in lower or "visual" in lower
                is_mtp = "mtp" in name.split(".")
                if param.is_floating_point() and not is_mtp and (allow_vision_lora or not is_vis):
                    param.requires_grad_(True)
                else:
                    param.requires_grad_(False)
        else:
            target_modules = _call_select_lora_targets(
                spec.select_lora_targets,
                base,
                lora_targets=resolved_lora_targets,
                allow_vision_lora=allow_vision_lora,
                vision_lora_scope=vision_lora_scope,
                vision_top_blocks=vision_top_blocks,
            )
            lora_cfg = LoraConfig(
                r=resolved_rank,
                lora_alpha=resolved_alpha,
                lora_dropout=float(lora_dropout),
                target_modules=target_modules,
                bias="none",
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(base, lora_cfg)

            # Keep base weights frozen (BF16/FP32-strict/packed-quant) and LoRA master weights in FP32.
            for name, param in model.named_parameters():
                if ".lora_" in name:
                    if not allow_vision_lora and (
                        "vision" in name.lower() or "visual" in name.lower()
                    ):
                        raise RuntimeError(f"Vision parameter leaked into LoRA: {name!r}")
                    param.data = param.data.to(dtype=torch.float32)
                    param.requires_grad_(True)
                else:
                    param.requires_grad_(False)

    if (
        install_kda_patch
        and spec.pre_build_patch is not None
        and (kda_patched or family.name in ("qwen4_moe", "inkling2"))
    ):
        kda_patched = bool(spec.pre_build_patch(model=model)) or kda_patched
    if spec.post_peft_patch is not None:
        spec.post_peft_patch(model)

    if gradient_checkpointing:
        if not full_ft:
            assert_zero_lora_dropout(model)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    # Granular FSDP2 wrapping: layer.mlp BEFORE layer on every decoder layer!
    mp_policy = MixedPrecisionPolicy(param_dtype=None, reduce_dtype=torch.float32)
    shard_kwargs: dict[str, Any] = {
        "mesh": mesh,
        "mp_policy": mp_policy,
        "reshard_after_forward": True,
    }
    if cpu_offload:
        shard_kwargs["offload_policy"] = CPUOffloadPolicy(pin_memory=True)
    inner_base = model.get_base_model() if hasattr(model, "get_base_model") else model
    detached_ple: list[tuple[str, Any, Any]] = []
    if ple_cpu_offload:
        detached_ple = _detach_ple_ngram_embeddings(inner_base)
    decoder_layers, vision_blocks = _locate_decoder_layers_and_vision_blocks(inner_base)
    for layer in decoder_layers:
        if hasattr(layer, "mlp") and layer.mlp is not None:
            fully_shard(layer.mlp, **shard_kwargs)
        fully_shard(layer, **shard_kwargs)
    for block in vision_blocks:
        fully_shard(block, **shard_kwargs)
    fully_shard(model, **shard_kwargs)

    # Materialize sharded local tensors on CPU when cpu_offload=True (FSDP2 CPUOffloadPolicy
    # requires all FSDP parameters on CPU before lazy_init), keeping compute buffers on device.
    target_compute_device = torch.device(device)
    param_device = torch.device("cpu") if cpu_offload else device
    model.to_empty(device=param_device)
    if cpu_offload and target_compute_device.type != "cpu":
        _move_module_buffers_to_device(model, target_compute_device)
    ple_offload_stats: dict[str, Any] = {
        "ple_cpu_offload": False,
        "ple_offloaded_modules": [],
        "ple_cpu_bytes": 0,
        "ple_cpu_pinned": False,
    }
    if detached_ple:
        ple_offload_stats = _materialize_and_reattach_ple_embeddings(detached_ple, pin_memory=False)

    load_stats = spec.load_weights_into_fsdp2(
        model, model_path, device=device, config=config, rank=rank
    )
    if cpu_offload and target_compute_device.type != "cpu":
        _move_module_buffers_to_device(model, target_compute_device)
    if ple_offload_stats["ple_cpu_offload"]:
        load_stats = {**load_stats, **ple_offload_stats}
    if not full_ft:
        if init_adapter is not None:
            load_adapter_into_fsdp2(
                model,
                init_adapter,
                device=device,
                adapter_name="default",
                allow_vision_lora=allow_vision_lora,
            )
        else:
            _init_fsdp2_fresh_lora(model, seed=seed)

    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if not trainable:
        raise RuntimeError(
            "FSDP2 build produced zero trainable parameters"
            if full_ft
            else "FSDP2 LoRA build produced zero trainable parameters"
        )
    if not full_ft and any(".lora_" not in n for n in trainable):
        raise RuntimeError("Trainable parameter invariant violated: only LoRA parameters permitted")
    if not allow_vision_lora and any(
        "vision" in n.lower() or "visual" in n.lower() for n in trainable
    ):
        raise RuntimeError(
            "Trainable parameter invariant violated: only language parameters permitted"
        )

    return {
        "model": model,
        "config": config,
        "family": family,
        "loader_spec": spec,
        "target_modules": target_modules,
        "trainable": trainable,
        "full_ft": bool(full_ft),
        "lora_rank": resolved_rank,
        "lora_alpha": resolved_alpha,
        "lora_targets_preset": resolved_lora_targets,
        "attn_implementation": eff_attn,
        "vision_attn_implementation": eff_vision_attn,
        "kda_patched": kda_patched,
        "trust_remote_code": eff_trust_remote_code,
        "allow_vision_lora": bool(allow_vision_lora),
        "vision_lora_scope": vision_lora_scope if allow_vision_lora else None,
        "ple_cpu_offload": bool(ple_offload_stats["ple_cpu_offload"]),
        "cpu_offload": bool(cpu_offload),
        "load_stats": load_stats,
    }


# ---------------------------------------------------------------------------
# In-place RefAdapterSwapper (pre-sliced local shards, zero FSDP2 mutation)
# ---------------------------------------------------------------------------


def _resolve_ref_tensor_for_param(
    param_name: str,
    ref_state_dict: Mapping[str, Any],
    *,
    adapter_name: str = "default",
) -> tuple[str, Any]:
    candidates = [
        param_name,
        _peft_param_to_safetensors_key(param_name, adapter_name=adapter_name),
    ]
    st_key = candidates[1]
    if st_key.startswith("base_model.model."):
        candidates.append(st_key.removeprefix("base_model.model."))
    for cand in candidates:
        if cand in ref_state_dict:
            return cand, ref_state_dict[cand]
    raise KeyError(
        f"Missing reference LoRA tensor for parameter {param_name!r} (tried {candidates})"
    )


class RefAdapterSwapper:
    """In-place FSDP2 local-shard LoRA swapper for frozen ``--init-adapter`` KL reference passes.

    Pre-slices frozen reference LoRA tensors into each rank's exact ``param.to_local()``
    shape in pinned CPU memory (~38.1 MiB/rank on GLM-5.3 r=16) and exposes
    ``with swapper.use_ref():`` for ~7.5 ms in-place swap & restore without ever
    mutating FSDP2 or PEFT wrappers.
    """

    def __init__(
        self,
        model: Any,
        *,
        ref_state_dict: Mapping[str, Any] | None = None,
        ref_adapter_dir: str | Path | None = None,
        adapter_name: str = "default",
        pin_memory: bool = True,
        allow_vision_lora: bool = False,
    ) -> None:
        if (ref_state_dict is None) == (ref_adapter_dir is None):
            raise ValueError("Provide exactly one of ref_state_dict or ref_adapter_dir")

        loaded_state: Mapping[str, Any]
        if ref_adapter_dir is not None:
            from safetensors.torch import load_file

            weights_path = Path(ref_adapter_dir) / "adapter_model.safetensors"
            if not weights_path.is_file():
                raise FileNotFoundError(f"Missing ref adapter weights: {weights_path}")
            loaded_state = load_file(str(weights_path), device="cpu")
        else:
            assert ref_state_dict is not None
            loaded_state = ref_state_dict

        for key in loaded_state:
            if not isinstance(key, str) or (
                not allow_vision_lora and ("vision" in key.lower() or "visual" in key.lower())
            ):
                raise ValueError(
                    f"Vision/visual or invalid key is not permitted in RefAdapterSwapper: {key!r}"
                )

        self.adapter_name = adapter_name
        self.allow_vision_lora = bool(allow_vision_lora)
        self._params: list[tuple[str, Any]] = []
        self._ref_shards: dict[str, Any] = {}
        self._backup_shards: dict[str, Any] = {}
        self._active = False

        trainable_lora = [
            (name, param)
            for name, param in model.named_parameters()
            if getattr(param, "requires_grad", False) and ".lora_" in name
        ]
        if not trainable_lora:
            raise ValueError("RefAdapterSwapper found zero trainable LoRA parameters on model")

        matched_ref_keys: set[str] = set()
        total_bytes = 0
        for name, param in trainable_lora:
            if not allow_vision_lora and ("vision" in name.lower() or "visual" in name.lower()):
                raise ValueError(
                    f"Vision parameter is not permitted in RefAdapterSwapper: {name!r}"
                )
            matched_key, src = _resolve_ref_tensor_for_param(
                name, loaded_state, adapter_name=adapter_name
            )
            matched_ref_keys.add(matched_key)
            local = _param_local_view(param)
            if (
                hasattr(local, "detach")
                and hasattr(local, "numel")
                and hasattr(local, "element_size")
            ):
                # Real torch Tensor / DTensor path
                ref_shard = _slice_full_tensor_to_local_copy(param, src, pin_memory=pin_memory)
                import torch

                backup = torch.empty_like(ref_shard)
                if pin_memory and torch.cuda.is_available():
                    backup = backup.pin_memory()
                total_bytes += int(ref_shard.numel() * ref_shard.element_size())
            else:
                # Lightweight CPU mock tensor path for unit tests without torch
                if (
                    hasattr(src, "shape")
                    and hasattr(local, "shape")
                    and tuple(src.shape) != tuple(local.shape)
                ):
                    raise ValueError(
                        f"Ref shard shape mismatch for {name!r}: {src.shape} != {local.shape}"
                    )
                ref_shard = copy.deepcopy(src)
                backup = copy.deepcopy(local)
                total_bytes += int(getattr(ref_shard, "nbytes", 0))

            self._params.append((name, param))
            self._ref_shards[name] = ref_shard
            self._backup_shards[name] = backup

        extra_ref_keys = sorted(set(loaded_state) - matched_ref_keys)
        if extra_ref_keys:
            raise ValueError(
                f"RefAdapterSwapper received {len(extra_ref_keys)} unmatched reference LoRA keys "
                f"(first 5: {extra_ref_keys[:5]})"
            )

        self.bytes_per_rank = total_bytes

    @property
    def active(self) -> bool:
        return self._active

    @property
    def param_count(self) -> int:
        return len(self._params)

    def swap_to_ref(self) -> None:
        if self._active:
            raise RuntimeError("RefAdapterSwapper is already swapped to ref weights")
        torch_mod = sys.modules.get("torch")
        no_grad = torch_mod.no_grad() if torch_mod is not None else contextlib.nullcontext()
        swapped: list[tuple[str, Any]] = []
        try:
            with no_grad:
                for name, param in self._params:
                    local = _param_local_view(param)
                    backup = self._backup_shards[name]
                    ref_shard = self._ref_shards[name]
                    backup.copy_(local)
                    try:
                        local.copy_(ref_shard, non_blocking=True)
                    except TypeError:
                        local.copy_(ref_shard)
                    swapped.append((name, param))
            self._active = True
        except BaseException:
            with no_grad:
                for name, param in swapped:
                    _param_local_view(param).copy_(self._backup_shards[name])
            raise

    def restore_policy(self) -> None:
        if not self._active:
            return
        torch_mod = sys.modules.get("torch")
        no_grad = torch_mod.no_grad() if torch_mod is not None else contextlib.nullcontext()
        with no_grad:
            for name, param in self._params:
                local = _param_local_view(param)
                backup = self._backup_shards[name]
                try:
                    local.copy_(backup, non_blocking=True)
                except TypeError:
                    local.copy_(backup)
        self._active = False

    @contextlib.contextmanager
    def use_ref(self) -> Iterator[None]:
        """Temporarily swap frozen reference LoRA shards into ``param.to_local()``."""
        self.swap_to_ref()
        try:
            yield
        finally:
            self.restore_policy()


# ---------------------------------------------------------------------------
# Rank-0 gathered PEFT adapter save & FSDP2 in-place adapter reload
# ---------------------------------------------------------------------------


def _atomic_replace_dir(tmp_dir: Path, dest_dir: Path, *, overwrite: bool) -> None:
    if dest_dir.exists() or dest_dir.is_symlink():
        if not overwrite:
            raise FileExistsError(f"Destination already exists: {dest_dir}")
        if dest_dir.is_symlink() or dest_dir.is_file():
            dest_dir.unlink()
            os.rename(tmp_dir, dest_dir)
        else:
            backup = Path(tempfile.mkdtemp(prefix=f".{dest_dir.name}.old-", dir=dest_dir.parent))
            backup.rmdir()
            os.rename(dest_dir, backup)
            try:
                os.rename(tmp_dir, dest_dir)
            except BaseException:
                os.rename(backup, dest_dir)
                raise
            shutil.rmtree(backup, ignore_errors=True)
    else:
        os.rename(tmp_dir, dest_dir)


def _gather_dtensor_to_cpu(val: Any, *, rank: int = 0) -> Any:
    """Collectively gather a DTensor (including CPU-offloaded CUDA-mesh DTensors) to CPU on rank 0."""
    import torch

    if not hasattr(val, "full_tensor"):
        if isinstance(val, torch.Tensor):
            return val.detach().cpu().contiguous().clone() if rank == 0 else None
        return copy.deepcopy(val) if rank == 0 else None

    mesh = getattr(val, "device_mesh", None)
    mesh_dev_type = str(getattr(mesh, "device_type", "") or "")
    val_dev = getattr(val, "device", None)
    val_dev_type = str(getattr(val_dev, "type", "") or "")

    full_val = None
    tmp_dtensor = None
    local_compute = None
    try:
        if (
            val_dev_type == "cpu"
            and mesh_dev_type
            and mesh_dev_type != "cpu"
            and hasattr(val, "to_local")
        ):
            from torch.distributed.tensor import DTensor

            if mesh_dev_type == "cuda":
                compute_dev = torch.device("cuda", torch.cuda.current_device())
            else:
                compute_dev = torch.device(mesh_dev_type)
            local_compute = val.to_local().detach().to(device=compute_dev)
            tmp_dtensor = DTensor.from_local(
                local_compute,
                mesh,
                val.placements,
                run_check=False,
                shape=val.shape,
                stride=val.stride(),
            )
            full_val = tmp_dtensor.full_tensor()
        else:
            full_val = val.full_tensor()

        if rank == 0:
            return full_val.detach().cpu().contiguous().clone()
        return None
    finally:
        del full_val, tmp_dtensor, local_compute


def gather_peft_lora_state_dict(
    model: Any,
    *,
    adapter_name: str = "default",
    rank: int = 0,
    allow_vision_lora: bool = False,
) -> dict[str, Any]:
    """Collectively gather trainable LoRA DTensors in deterministic order (returns full dict on rank 0)."""
    lora_params = sorted(
        (
            (name, param)
            for name, param in model.named_parameters()
            if getattr(param, "requires_grad", False) and ".lora_" in name
        ),
        key=lambda item: item[0],
    )
    if not lora_params:
        raise CheckpointError(f"Model has zero trainable LoRA parameters for {adapter_name!r}")

    gathered: dict[str, Any] = {}
    for name, param in lora_params:
        if not allow_vision_lora and ("vision" in name.lower() or "visual" in name.lower()):
            raise CheckpointError(f"Refusing to gather vision LoRA parameter: {name!r}")
        st_key = _peft_param_to_safetensors_key(name, adapter_name=adapter_name)
        cpu_tensor = _gather_dtensor_to_cpu(param, rank=rank)
        if rank == 0:
            gathered[st_key] = cpu_tensor
    return gathered


def _run_rank0_and_broadcast_error(
    fn: Callable[[], Any],
    *,
    rank: int,
    context: str,
    broadcast_fn: Callable[[Any], Any] | None = None,
) -> Any:
    """Run ``fn()`` on rank 0 and broadcast success/failure to all ranks without NCCL deadlock.

    If ``fn()`` raises on rank 0, broadcasts the error payload to all other ranks
    before re-raising on rank 0, so non-zero ranks raise immediately instead of
    hanging indefinitely in ``dist.barrier()``.
    """

    def _default_broadcast(payload: Any) -> Any:
        if "torch" not in sys.modules:
            return payload
        import torch.distributed as dist

        if not (dist.is_available() and dist.is_initialized()):
            return payload
        box = [payload if rank == 0 else None]
        dist.broadcast_object_list(box, src=0)
        return box[0]

    bcast = broadcast_fn or _default_broadcast
    result: Any = None
    status: dict[str, Any] = {"status": "ok"}
    if rank == 0:
        try:
            result = fn()
        except BaseException as exc:
            bcast(
                {
                    "status": "error",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
            raise
    status = bcast(status)
    if isinstance(status, Mapping) and status.get("status") != "ok":
        raise RuntimeError(
            f"Rank 0 {context} failed ({status.get('error_type')}): {status.get('error')}"
        )
    return result


def gather_and_save_peft_adapter(
    model: Any,
    dest_dir: str | Path,
    *,
    processor: Any | None = None,
    adapter_name: str = "default",
    rank: int = 0,
    overwrite: bool = True,
    allow_vision_lora: bool = False,
) -> Path:
    """Gather FSDP2 LoRA weights onto rank 0 and atomically save a HF PEFT adapter directory."""
    dest = Path(dest_dir).absolute()
    state_dict = gather_peft_lora_state_dict(
        model,
        adapter_name=adapter_name,
        rank=rank,
        allow_vision_lora=allow_vision_lora,
    )

    def _write_on_rank0() -> None:
        from safetensors.torch import save_file

        if not state_dict:
            raise CheckpointError(f"Gathered PEFT state dict is empty for adapter {adapter_name!r}")
        if not allow_vision_lora:
            for key in state_dict:
                if "vision" in key.lower() or "visual" in key.lower():
                    raise CheckpointError(f"Vision key forbidden in saved PEFT adapter: {key!r}")
        if not hasattr(model, "peft_config") or adapter_name not in model.peft_config:
            raise CheckpointError(f"Model missing peft_config[{adapter_name!r}]")
        cfg = _normalize_config(model.peft_config[adapter_name].to_dict())
        target_modules = sorted(
            {
                key.rsplit(".lora_", 1)[0].removeprefix("base_model.model.")
                for key in state_dict
                if ".lora_" in key
            }
        )
        cfg["target_modules"] = target_modules
        cfg["inference_mode"] = True

        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(tempfile.mkdtemp(prefix=f".{dest.name}.tmp-", dir=dest.parent))
        try:
            save_file(state_dict, str(tmp_dir / "adapter_model.safetensors"))
            (tmp_dir / "adapter_config.json").write_bytes(
                json_bytes(cfg, error_cls=CheckpointError)
            )
            if processor is not None and hasattr(processor, "save_pretrained"):
                processor.save_pretrained(str(tmp_dir))
            _atomic_replace_dir(tmp_dir, dest, overwrite=overwrite)
        finally:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)

    _run_rank0_and_broadcast_error(_write_on_rank0, rank=rank, context="PEFT adapter save")
    return dest


def load_adapter_into_fsdp2(
    model: Any,
    adapter_dir: str | Path,
    *,
    device: Any | None = None,
    adapter_name: str = "default",
    allow_vision_lora: bool = False,
) -> dict[str, Any]:
    """Load a saved HF PEFT adapter directly into live FSDP2 LoRA DTensors."""
    from safetensors.torch import load_file

    src = Path(adapter_dir)
    weights_path = src / "adapter_model.safetensors"
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing adapter_model.safetensors in {src}")
    loaded = load_file(str(weights_path), device="cpu")
    if not loaded:
        raise CheckpointError(f"Adapter safetensors is empty: {weights_path}")
    if not allow_vision_lora:
        for key in loaded:
            if "vision" in key.lower() or "visual" in key.lower():
                raise CheckpointError(f"Refusing vision LoRA key in {weights_path}: {key!r}")

    all_lora = [(name, param) for name, param in model.named_parameters() if ".lora_" in name]
    named_lora = [(name, param) for name, param in all_lora if f".{adapter_name}." in name]
    if named_lora:
        lora_params = named_lora
    else:
        lora_params = [
            (name, param) for name, param in all_lora if getattr(param, "requires_grad", False)
        ]
    if not lora_params:
        raise CheckpointError(f"Model contains zero LoRA parameters for adapter {adapter_name!r}")

    expected_keys = {
        _peft_param_to_safetensors_key(name, adapter_name=adapter_name): (name, param)
        for name, param in lora_params
    }
    if set(loaded) != set(expected_keys):
        extra = sorted(set(loaded) - set(expected_keys))[:5]
        missing = sorted(set(expected_keys) - set(loaded))[:5]
        raise CheckpointError(
            f"Adapter keys disagree with FSDP2 model LoRA parameters "
            f"(extra={extra}, missing={missing})"
        )

    for st_key, (_name, param) in sorted(expected_keys.items()):
        tensor = loaded[st_key]
        if tuple(tensor.shape) != tuple(param.shape):
            raise CheckpointError(
                f"Adapter tensor shape mismatch for {st_key!r}: "
                f"{tuple(tensor.shape)} != {tuple(param.shape)}"
            )

    for st_key, (_name, param) in sorted(expected_keys.items()):
        tensor = loaded[st_key]
        if device is not None and not _is_dtensor(param):
            tensor = tensor.to(device=device)
        _slice_full_tensor_into_param(param, tensor)

    return {"loaded_tensors": len(expected_keys), "adapter_dir": str(src)}


# ---------------------------------------------------------------------------
# FSDP2 step-boundary GRPO checkpointing (compatible with inspect_vllm_grpo_checkpoint)
# ---------------------------------------------------------------------------


def _gather_fsdp_optimizer_state_dict(optimizer: Any, *, rank: int = 0) -> dict[str, Any]:
    """Collectively gather DTensor optimizer moments in deterministic sorted key order."""
    import torch

    raw_sd = optimizer.state_dict()
    gathered_state: dict[Any, dict[str, Any]] = {}
    for param_id in sorted(raw_sd.get("state", {})):
        entry = raw_sd["state"][param_id]
        gathered_entry: dict[str, Any] = {}
        for key in sorted(entry):
            val = entry[key]
            if hasattr(val, "full_tensor"):
                gathered_val = _gather_dtensor_to_cpu(val, rank=rank)
                if rank == 0:
                    gathered_entry[key] = gathered_val
            elif isinstance(val, torch.Tensor):
                if rank == 0:
                    gathered_entry[key] = val.detach().cpu().clone()
            elif rank == 0:
                gathered_entry[key] = copy.deepcopy(val)
        if rank == 0:
            gathered_state[param_id] = gathered_entry
    if rank != 0:
        return {}
    return {
        "state": gathered_state,
        "param_groups": copy.deepcopy(raw_sd.get("param_groups", [])),
    }


def _reshard_optimizer_state_dict_for_fsdp(
    optimizer: Any,
    full_opt_state: Mapping[str, Any],
) -> dict[str, Any]:
    """Re-shard a rank-0 CPU optimizer state dict back onto each FSDP2 rank's DTensor params."""
    import torch

    flat_params: list[Any] = []
    for group in optimizer.param_groups:
        flat_params.extend(group["params"])

    raw_groups = full_opt_state.get("param_groups")
    raw_state = full_opt_state.get("state")
    if not isinstance(raw_groups, list) or not isinstance(raw_state, Mapping):
        raise CheckpointError("Malformed optimizer.pt state dict")

    # Map saved param index -> live Parameter object by group/position order.
    param_by_id: dict[Any, Any] = {}
    flat_idx = 0
    for saved_group in raw_groups:
        for pid in saved_group.get("params", []):
            if flat_idx >= len(flat_params):
                raise CheckpointError("Checkpoint optimizer has more parameters than live model")
            param_by_id[pid] = flat_params[flat_idx]
            flat_idx += 1
    if flat_idx != len(flat_params):
        raise CheckpointError(
            f"Checkpoint optimizer parameter count ({flat_idx}) != live ({len(flat_params)})"
        )

    dtensor_cls = None
    compute_local_fn = None
    sharded_state: dict[Any, dict[str, Any]] = {}
    for pid, entry in raw_state.items():
        if pid not in param_by_id:
            raise CheckpointError(f"Unknown optimizer parameter id {pid!r} in checkpoint")
        param = param_by_id[pid]
        new_entry: dict[str, Any] = {}
        for key, val in entry.items():
            if (
                isinstance(val, torch.Tensor)
                and val.ndim > 0
                and tuple(val.shape) == tuple(param.shape)
                and _is_dtensor(param)
            ):
                if dtensor_cls is None or compute_local_fn is None:
                    from torch.distributed.tensor import DTensor as dtensor_cls
                    from torch.distributed.tensor._utils import (
                        compute_local_shape_and_global_offset as compute_local_fn,
                    )

                local_param = _param_local_view(param)
                local_shape, global_offset = compute_local_fn(
                    tuple(val.shape), param.device_mesh, param.placements
                )
                slices = tuple(
                    slice(off, off + sz) for off, sz in zip(global_offset, local_shape, strict=True)
                )
                local_slice = (
                    val[slices]
                    .detach()
                    .to(device=local_param.device, dtype=local_param.dtype)
                    .contiguous()
                    .clone()
                )
                if tuple(local_slice.shape) != tuple(local_param.shape):
                    raise CheckpointError(
                        f"Optimizer state local shard shape mismatch for key {key!r}: "
                        f"{tuple(local_slice.shape)} != {tuple(local_param.shape)}"
                    )
                new_entry[key] = dtensor_cls.from_local(
                    local_slice,
                    param.device_mesh,
                    param.placements,
                    shape=param.shape,
                    stride=param.stride(),
                )
            elif isinstance(val, torch.Tensor) and val.ndim > 0:
                new_entry[key] = val.to(device=param.device, dtype=param.dtype)
            elif isinstance(val, torch.Tensor):
                # Keep 0-d AdamW step tensor as plain CPU float32 tensor.
                new_entry[key] = val.detach().cpu().clone()
            else:
                new_entry[key] = copy.deepcopy(val)
        sharded_state[pid] = new_entry

    return {
        "state": sharded_state,
        "param_groups": copy.deepcopy(raw_groups),
    }


def _capture_rng_rank() -> tuple[dict[str, Any], dict[str, Any]]:
    import torch

    numpy_mod = sys.modules.get("numpy")
    numpy_state = None
    if numpy_mod is not None:
        algo, keys, pos, has_gauss, cached_gauss = numpy_mod.random.get_state()
        numpy_state = {
            "version": numpy_mod.__version__,
            "algorithm": algo,
            "keys": keys.tolist(),
            "position": int(pos),
            "has_gauss": int(has_gauss),
            "cached_gauss": float(cached_gauss),
        }
    cuda_states = (
        [torch.cuda.get_rng_state(torch.cuda.current_device())]
        if torch.cuda.is_available() and torch.cuda.is_initialized()
        else []
    )
    return (
        {"python": normalize_json_value(random.getstate()), "numpy": numpy_state},
        {"cpu": torch.get_rng_state(), "cuda": cuda_states},
    )


def _validate_rng_rank(
    rng_meta: Mapping[str, Any], rng_tensors: Mapping[str, Any]
) -> tuple[Any, Any, Any, list[Any]]:
    import torch

    try:
        py_state = tuple_tree(rng_meta["python"])
        random.Random().setstate(py_state)
        if (
            not isinstance(rng_tensors, Mapping)
            or set(rng_tensors) != {"cpu", "cuda"}
            or not isinstance(rng_tensors["cuda"], list)
        ):
            raise ValueError("Invalid Torch RNG keys")
        torch.Generator(device="cpu").set_state(rng_tensors["cpu"])
        saved_cuda = rng_tensors["cuda"]
        if saved_cuda and torch.cuda.is_available() and torch.cuda.is_initialized():
            cur_dev = torch.cuda.current_device()
            if len(saved_cuda) == 1:
                torch.Generator(device=f"cuda:{cur_dev}").set_state(saved_cuda[0])
            elif len(saved_cuda) == torch.cuda.device_count():
                for idx, st in enumerate(saved_cuda):
                    torch.Generator(device=f"cuda:{idx}").set_state(st)
            else:
                raise ValueError("CUDA RNG state count incompatible with local GPU")
        saved_np = rng_meta.get("numpy")
        np_mod = None
        np_state = None
        if saved_np is not None:
            import numpy as np_mod

            if np_mod.__version__ != saved_np["version"]:
                raise ValueError("NumPy version differs from checkpoint")
            np_state = (
                saved_np["algorithm"],
                np_mod.asarray(saved_np["keys"], dtype="uint32"),
                int(saved_np["position"]),
                int(saved_np["has_gauss"]),
                float(saved_np["cached_gauss"]),
            )
            np_mod.random.RandomState().set_state(np_state)
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise CheckpointError(f"Invalid or incompatible checkpoint RNG state: {exc}") from exc
    return py_state, np_mod, np_state, saved_cuda


def _apply_rng_rank(
    validated: tuple[Any, Any, Any, list[Any]], rng_tensors: Mapping[str, Any]
) -> None:
    import torch

    py_state, np_mod, np_state, saved_cuda = validated
    random.setstate(py_state)
    torch.set_rng_state(rng_tensors["cpu"])
    if saved_cuda and torch.cuda.is_available() and torch.cuda.is_initialized():
        if len(saved_cuda) == 1:
            torch.cuda.set_rng_state(saved_cuda[0], device=torch.cuda.current_device())
        else:
            torch.cuda.set_rng_state_all(saved_cuda)
    if np_mod is not None and np_state is not None:
        np_mod.random.set_state(np_state)


def _restore_rng_rank(rng_meta: Mapping[str, Any], rng_tensors: Mapping[str, Any]) -> None:
    validated = _validate_rng_rank(rng_meta, rng_tensors)
    _apply_rng_rank(validated, rng_tensors)


def _publish_tree_atomic_exclusive(source: Path, destination: Path) -> None:
    try:
        rename_exclusive(source, destination)
        return
    except OSError as exc:
        if exc.errno not in {errno.ENOTSUP, errno.EINVAL}:
            raise
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Checkpoint destination already exists: {destination}")
    os.rename(source, destination)


def inspect_fsdp_grpo_checkpoint(
    path: str | Path,
    *,
    expected_identity: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify SHA-256 manifest and metadata of an FSDP2 GRPO checkpoint without loading tensors."""
    return inspect_vllm_grpo_checkpoint(path, expected_identity=expected_identity)


def save_fsdp_grpo_checkpoint(
    path: str | Path,
    *,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    state: Mapping[str, Any],
    identity: Mapping[str, Any],
    rank: int = 0,
    ref_adapter_dir: str | Path | None = None,
    adapter_saver: Callable[[Any, Path], None] | None = None,
    vllm_exporter: Callable[[Path, Path], dict[str, Any]] | None = None,
    tensor_saver: Callable[[Any, Path], None] | None = None,
    rng_capture: Callable[[], tuple[dict[str, Any], Any]] | None = None,
    allow_vision_lora: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Atomically save a rank-0 gathered FSDP2 GRPO step-boundary checkpoint with SHA-256 manifest.

    Every rank MUST call this function together so DTensor gathers complete cleanly.
    Only rank 0 writes files and atomically publishes ``path``.
    """
    destination = Path(path).absolute()
    state_dict = dict(state)
    identity_dict = dict(identity)
    _validate_grpo_checkpoint_state(state_dict)
    if not identity_dict:
        raise CheckpointError("Checkpoint identity must be a non-empty mapping")

    # Enforce zero pending gradients on every rank at step boundary.
    for group in getattr(optimizer, "param_groups", []):
        for param in group.get("params", []):
            if getattr(param, "grad", None) is not None:
                raise CheckpointError("Clear gradients before saving a step-boundary checkpoint")

    # All ranks participate in gathering adapter + optimizer DTensors.
    gathered_opt = (
        _gather_fsdp_optimizer_state_dict(optimizer, rank=rank)
        if tensor_saver is None
        else (optimizer.state_dict() if rank == 0 else {})
    )
    gathered_adapter: dict[str, Any] | None = None
    if adapter_saver is None:
        gathered_adapter = gather_peft_lora_state_dict(
            model, adapter_name="default", rank=rank, allow_vision_lora=allow_vision_lora
        )

    meta: dict[str, Any] = {}

    def _write_checkpoint_on_rank0() -> dict[str, Any]:
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Checkpoint destination already exists: {destination}")

        state_bytes = json_bytes(state_dict, error_cls=CheckpointError)
        identity_bytes = json_bytes(identity_dict, error_cls=CheckpointError)
        rng_json, rng_tensors = rng_capture() if rng_capture is not None else _capture_rng_rank()
        rng_json_bytes = json_bytes(rng_json, error_cls=CheckpointError)

        def _default_save_tensor(obj: Any, dst: Path) -> None:
            import torch

            torch.save(obj, dst)

        save_tensor = tensor_saver or _default_save_tensor

        def _default_vllm_export(hf_dir: Path, vllm_dir: Path) -> dict[str, Any]:
            fam_name = str(identity_dict.get("model_family") or "glm5_next")
            spec = NODE_LOADER_SPECS.get(fam_name, GLM5_NEXT_NODE_LOADER)
            exp_sig = inspect.signature(spec.export_vllm_adapter)
            exp_kw: dict[str, Any] = {"overwrite": True}
            if "allow_vision_lora" in exp_sig.parameters:
                exp_kw["allow_vision_lora"] = allow_vision_lora
            info = spec.export_vllm_adapter(hf_dir, vllm_dir, **exp_kw)
            ver_sig = inspect.signature(spec.verify_vllm_adapter)
            ver_kw: dict[str, Any] = {"expected_hf_dir": hf_dir}
            if "allow_vision_lora" in ver_sig.parameters:
                ver_kw["allow_vision_lora"] = allow_vision_lora
            spec.verify_vllm_adapter(vllm_dir, **ver_kw)
            return info

        export_fn = vllm_exporter or _default_vllm_export

        has_ref = state_dict["ref_mode"] == "ref_adapter"
        if has_ref and ref_adapter_dir is None:
            raise CheckpointError(
                "ref_mode='ref_adapter' requires ref_adapter_dir for checkpointing"
            )
        expected_files = set(_CORE_CHECKPOINT_FILES) | (
            set(_REF_ADAPTER_FILES) if has_ref else set()
        )

        destination.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=f".{destination.name}.tmp-", dir=destination.parent))
        try:
            adapter_dst = tmp / "adapter"
            adapter_dst.mkdir(parents=True, exist_ok=True)
            if adapter_saver is not None:
                adapter_saver(model, adapter_dst)
            else:
                from safetensors.torch import save_file

                assert gathered_adapter is not None
                cfg = _normalize_config(model.peft_config["default"].to_dict())
                cfg["target_modules"] = sorted(
                    {
                        k.rsplit(".lora_", 1)[0].removeprefix("base_model.model.")
                        for k in gathered_adapter
                        if ".lora_" in k
                    }
                )
                cfg["inference_mode"] = True
                save_file(gathered_adapter, str(adapter_dst / "adapter_model.safetensors"))
                (adapter_dst / "adapter_config.json").write_bytes(
                    json_bytes(cfg, error_cls=CheckpointError)
                )

            export_fn(adapter_dst, tmp / "adapter_vllm")

            if has_ref:
                assert ref_adapter_dir is not None
                ref_src = Path(ref_adapter_dir)
                ref_dst = tmp / "ref_adapter"
                ref_dst.mkdir(parents=True, exist_ok=True)
                for fname in ("adapter_config.json", "adapter_model.safetensors"):
                    src_file = ref_src / fname
                    if not src_file.is_file():
                        raise CheckpointError(
                            f"Missing ref adapter file for checkpoint: {src_file}"
                        )
                    (ref_dst / fname).write_bytes(src_file.read_bytes())

            save_tensor(gathered_opt, tmp / "optimizer.pt")
            save_tensor(scheduler.state_dict(), tmp / "scheduler.pt")
            save_tensor(rng_tensors, tmp / "rng.pt")
            (tmp / "rng.json").write_bytes(rng_json_bytes)
            (tmp / "checkpoint_state.json").write_bytes(state_bytes)
            (tmp / "identity.json").write_bytes(identity_bytes)

            records: dict[str, dict[str, Any]] = {}
            for rel in sorted(expected_files):
                member = tmp / rel
                if not member.is_file():
                    raise CheckpointError(f"Staged checkpoint missing required file: {rel}")
                member.chmod(0o600)
                data = member.read_bytes()
                records[rel] = {
                    "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
                fsync_path(member)

            manifest = {
                "schema_version": CHECKPOINT_SCHEMA_VERSION,
                "kind": CHECKPOINT_KIND,
                "has_ref_adapter": has_ref,
                "files": records,
            }
            manifest_bytes = json_bytes(manifest, error_cls=CheckpointError)
            manifest_path = tmp / "manifest.json"
            manifest_path.write_bytes(manifest_bytes)
            manifest_path.chmod(0o600)
            fsync_path(manifest_path)
            fsync_path(tmp)
            _publish_tree_atomic_exclusive(tmp, destination)
            fsync_path(destination.parent)

            return {
                "path": str(destination),
                "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                "global_step": state_dict["global_step"],
                "policy_version": state_dict["policy_version"],
                "has_ref_adapter": has_ref,
            }
        finally:
            if tmp.exists():
                shutil.rmtree(tmp, ignore_errors=True)

    written_meta = _run_rank0_and_broadcast_error(
        _write_checkpoint_on_rank0, rank=rank, context="FSDP2 GRPO checkpoint save"
    )
    if rank == 0 and isinstance(written_meta, dict):
        meta = written_meta
    return destination, meta


def load_fsdp_grpo_checkpoint(
    path: str | Path,
    *,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    expected_identity: Mapping[str, Any],
    device: Any | None = None,
    adapter_loader: Callable[[Any, Path], None] | None = None,
    tensor_loader: Callable[[bytes], Any] | None = None,
    rng_restore: Callable[[Mapping[str, Any], Any], None] | None = None,
    vllm_verifier: Callable[..., dict[str, Any]] | None = None,
    verify_vllm_remap: bool = True,
    allow_vision_lora: bool | None = None,
) -> dict[str, Any]:
    """Verify SHA-256 manifest and restore FSDP2 LoRA, sharded optimizer, scheduler, RNG, and state."""
    root = Path(path)
    manifest, contents = _read_grpo_checkpoint_snapshot(root)
    state = json_object(
        contents["checkpoint_state.json"], "checkpoint_state.json", error_cls=CheckpointError
    )
    identity = json_object(contents["identity.json"], "identity.json", error_cls=CheckpointError)
    rng_meta = json_object(contents["rng.json"], "rng.json", error_cls=CheckpointError)
    _validate_grpo_checkpoint_state(state)
    if json_bytes(identity, error_cls=CheckpointError) != json_bytes(
        dict(expected_identity), error_cls=CheckpointError
    ):
        raise CheckpointError(
            "Checkpoint identity does not match requested training objective/ablation config"
        )
    eff_allow_vision = (
        bool(identity.get("allow_vision_lora", False))
        if allow_vision_lora is None
        else bool(allow_vision_lora)
    )

    if verify_vllm_remap:
        if vllm_verifier is not None:
            verifier = vllm_verifier
        else:
            fam_name = str(identity.get("model_family") or "glm5_next")
            verifier = NODE_LOADER_SPECS.get(fam_name, GLM5_NEXT_NODE_LOADER).verify_vllm_adapter
        ver_sig = inspect.signature(verifier)
        ver_kw: dict[str, Any] = {"expected_hf_dir": root / "adapter"}
        if "allow_vision_lora" in ver_sig.parameters:
            ver_kw["allow_vision_lora"] = eff_allow_vision
        verifier(root / "adapter_vllm", **ver_kw)

    def _default_load_tensor(raw: bytes) -> Any:
        import torch

        return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)

    load_tensor = tensor_loader or _default_load_tensor
    try:
        opt_state = load_tensor(contents["optimizer.pt"])
        sched_state = load_tensor(contents["scheduler.pt"])
        rng_tensors = load_tensor(contents["rng.pt"])
    except Exception as exc:  # noqa: BLE001
        raise CheckpointError(f"Cannot safely deserialize FSDP2 checkpoint state: {exc}") from exc

    # Validate scheduler & optimizer state BEFORE mutating live model/optimizer/scheduler!
    if not isinstance(sched_state, Mapping) or not sched_state:
        raise CheckpointError("LR scheduler state must be a non-empty mapping")
    prev_sched_state = copy.deepcopy(scheduler.state_dict())
    if isinstance(prev_sched_state, Mapping) and "last_epoch" in prev_sched_state:
        if "last_epoch" not in sched_state or type(sched_state["last_epoch"]) is not int:
            raise CheckpointError("LR scheduler state missing integer 'last_epoch'")
        if "lr_lambdas" in prev_sched_state and "lr_lambdas" not in sched_state:
            raise CheckpointError("LambdaLR scheduler state missing 'lr_lambdas'")
    if (
        not isinstance(opt_state, Mapping)
        or "state" not in opt_state
        or "param_groups" not in opt_state
    ):
        raise CheckpointError("Malformed optimizer.pt state dict")

    prepared_opt_state = (
        _reshard_optimizer_state_dict_for_fsdp(optimizer, opt_state)
        if tensor_loader is None
        else opt_state
    )

    try:
        opt_probe = copy.deepcopy(optimizer)
    except Exception:  # noqa: BLE001
        opt_probe = None

    if opt_probe is not None:
        try:
            opt_probe.load_state_dict(copy.deepcopy(prepared_opt_state))
            del opt_probe
        except Exception as exc:  # noqa: BLE001
            raise CheckpointError(
                f"Optimizer state incompatible with current optimizer: {exc}"
            ) from exc
        prev_opt_state = copy.deepcopy(optimizer.state_dict())
    else:
        prev_opt_state = copy.deepcopy(optimizer.state_dict())
        try:
            optimizer.load_state_dict(copy.deepcopy(prepared_opt_state))
        except Exception as exc:  # noqa: BLE001
            optimizer.load_state_dict(prev_opt_state)
            raise CheckpointError(
                f"Optimizer state incompatible with current optimizer: {exc}"
            ) from exc
        optimizer.load_state_dict(copy.deepcopy(prev_opt_state))

    prev_lrs = [group.get("lr") for group in getattr(optimizer, "param_groups", [])]
    try:
        scheduler.load_state_dict(copy.deepcopy(sched_state))
    except Exception as exc:  # noqa: BLE001
        scheduler.load_state_dict(copy.deepcopy(prev_sched_state))
        for group, old_lr in zip(getattr(optimizer, "param_groups", []), prev_lrs, strict=True):
            if old_lr is not None:
                group["lr"] = old_lr
        raise CheckpointError(
            f"LR scheduler state incompatible with current scheduler: {exc}"
        ) from exc
    scheduler.load_state_dict(copy.deepcopy(prev_sched_state))
    for group, old_lr in zip(getattr(optimizer, "param_groups", []), prev_lrs, strict=True):
        if old_lr is not None:
            group["lr"] = old_lr

    validated_rng = _validate_rng_rank(rng_meta, rng_tensors) if rng_restore is None else None

    def _snapshot_fsdp_model(mdl: Any) -> tuple[str, Any]:
        if hasattr(mdl, "named_parameters"):
            if adapter_loader is None:
                params = [
                    (param, _param_local_view(param).detach().clone())
                    for name, param in mdl.named_parameters()
                    if ".lora_" in name
                ]
            else:
                params = [
                    (param, _param_local_view(param).detach().clone())
                    for _name, param in mdl.named_parameters()
                ]
            return ("params", params)
        if isinstance(mdl, dict):
            return ("dict", copy.deepcopy(mdl))
        return ("none", None)

    def _restore_fsdp_model(mdl: Any, snapshot: tuple[str, Any]) -> None:
        kind, payload = snapshot
        if kind == "params" and payload:
            import torch

            with torch.no_grad():
                for param, saved_local in payload:
                    _param_local_view(param).copy_(saved_local)
        elif kind == "dict":
            mdl.clear()
            mdl.update(payload)

    prev_model_snapshot = _snapshot_fsdp_model(model)

    try:
        if adapter_loader is not None:
            adapter_loader(model, root / "adapter")
        else:
            load_adapter_into_fsdp2(
                model,
                root / "adapter",
                device=device,
                adapter_name="default",
                allow_vision_lora=eff_allow_vision,
            )

        optimizer.load_state_dict(copy.deepcopy(prepared_opt_state))
        scheduler.load_state_dict(copy.deepcopy(sched_state))

        if rng_restore is not None:
            rng_restore(rng_meta, rng_tensors)
        else:
            assert validated_rng is not None
            _apply_rng_rank(validated_rng, rng_tensors)

        if hasattr(optimizer, "zero_grad"):
            optimizer.zero_grad(set_to_none=True)
    except Exception:
        _restore_fsdp_model(model, prev_model_snapshot)
        optimizer.load_state_dict(copy.deepcopy(prev_opt_state))
        scheduler.load_state_dict(copy.deepcopy(prev_sched_state))
        for group, old_lr in zip(getattr(optimizer, "param_groups", []), prev_lrs, strict=True):
            if old_lr is not None:
                group["lr"] = old_lr
        raise

    has_ref = bool(manifest.get("has_ref_adapter", False))
    return {
        "state": state,
        "identity": identity,
        "manifest": manifest,
        "vllm_adapter_dir": str(root / "adapter_vllm"),
        "ref_adapter_dir": str(root / "ref_adapter") if has_ref else None,
    }


# ---------------------------------------------------------------------------
# FSDP2 step-boundary SFT checkpointing (reuses atomic publish/verify core)
# ---------------------------------------------------------------------------


_SHARDED_SFT_CHECKPOINT_KIND = "nlop.fsdp-sharded-sft"
_SHARDED_SFT_CHECKPOINT_SCHEMA = 1
_STREAM_SHA256_CHUNK_BYTES = 8 * 1024 * 1024


def _stream_sha256_and_size(path: Path) -> tuple[int, str]:
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_STREAM_SHA256_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
            total += len(chunk)
    return total, h.hexdigest()


def _dedup_and_shard_hf_state_dict(
    state_dict: Mapping[str, Any],
    *,
    tie_word_embeddings: bool = False,
    max_shard_bytes: int = 5 * 1024**3,
) -> list[dict[str, Any]]:
    """Detach/CPU-copy tensors, resolve shared storage (e.g. tied lm_head), and split into shards."""
    import torch

    cleaned: dict[str, torch.Tensor] = {}
    seen_ptrs: dict[tuple[int, int, tuple[int, ...], str], str] = {}
    for key in sorted(state_dict):
        val = state_dict[key]
        if not isinstance(val, torch.Tensor):
            continue
        t = val.detach().to(device="cpu").contiguous()
        storage_id = (
            t.untyped_storage().data_ptr(),
            int(t.storage_offset()),
            tuple(t.shape),
            str(t.dtype),
        )
        if storage_id in seen_ptrs:
            existing_key = seen_ptrs[storage_id]
            if tie_word_embeddings and (
                key == "lm_head.weight" or existing_key == "lm_head.weight"
            ):
                if key == "lm_head.weight":
                    continue
                cleaned.pop("lm_head.weight", None)
                cleaned[key] = t
                seen_ptrs[storage_id] = key
                continue
            t = t.clone()
        else:
            seen_ptrs[storage_id] = key
        cleaned[key] = t

    if not cleaned:
        raise CheckpointError("save_on_cpu() collected zero tensors from model state dict")

    # Under world_size >= 2 FSDP2 CPU offload (StateDictOptions(full_state_dict=True,
    # cpu_offload=True)), DTensor gathering allocates distinct CPU buffers for tied
    # embed_tokens.weight and lm_head.weight, so pointer deduplication alone leaves
    # lm_head.weight in the exported state dict. Deduplicate by matching embedding tensor.
    if tie_word_embeddings and "lm_head.weight" in cleaned:
        lm_head_t = cleaned["lm_head.weight"]
        embed_candidates = [
            "model.embed_tokens.weight",
            "model.language_model.embed_tokens.weight",
            "language_model.model.embed_tokens.weight",
            "model.language_model.model.embed_tokens.weight",
            "embed_tokens.weight",
        ]
        for k in cleaned:
            if k not in embed_candidates and k.endswith(".embed_tokens.weight"):
                embed_candidates.append(k)
        for embed_key in embed_candidates:
            embed_t = cleaned.get(embed_key)
            if (
                embed_t is not None
                and embed_t.shape == lm_head_t.shape
                and embed_t.dtype == lm_head_t.dtype
                and torch.equal(lm_head_t, embed_t)
            ):
                cleaned.pop("lm_head.weight")
                break

    shards: list[dict[str, Any]] = []
    cur_shard: dict[str, Any] = {}
    cur_bytes = 0
    for key, tensor in cleaned.items():
        nbytes = int(tensor.numel() * tensor.element_size())
        if cur_shard and cur_bytes + nbytes > max_shard_bytes:
            shards.append(cur_shard)
            cur_shard = {}
            cur_bytes = 0
        cur_shard[key] = tensor
        cur_bytes += nbytes
    if cur_shard:
        shards.append(cur_shard)
    return shards


def save_on_cpu(
    model: Any,
    dest_dir: str | Path,
    *,
    processor: Any | None = None,
    config: Any | None = None,
    rank: int = 0,
    overwrite: bool = True,
    max_shard_bytes: int = 5 * 1024**3,
) -> Path:
    """Stream rank-0 CPU-offloaded HF safetensors export using FSDP2 ``StateDictOptions``.

    Uses ``StateDictOptions(full_state_dict=True, cpu_offload=True)`` so all ranks
    stream one shard at a time onto rank-0 CPU RAM (O(1 shard) CUDA overhead),
    handles tied ``lm_head.weight`` <-> ``embed_tokens.weight``, shards >5 GiB, and
    synchronizes via ``dist.barrier()``.
    """
    import torch
    import torch.distributed as dist
    from safetensors.torch import save_file
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

    dest = Path(dest_dir).absolute()
    cfg = config if config is not None else getattr(model, "config", None)
    tie_word_emb = bool(
        _config_attr(cfg, "tie_word_embeddings", False)
        or _config_attr(_config_attr(cfg, "text_config"), "tie_word_embeddings", False)
    )

    if isinstance(model, torch.nn.Module):
        full_sd = get_model_state_dict(
            model,
            options=StateDictOptions(full_state_dict=True, cpu_offload=True),
        )
    elif hasattr(model, "state_dict") and callable(model.state_dict):
        full_sd = model.state_dict() if rank == 0 else {}
    else:
        raise CheckpointError("save_on_cpu() requires a model with state_dict()")

    def _write_hf_on_rank0() -> None:
        shards = _dedup_and_shard_hf_state_dict(
            full_sd,
            tie_word_embeddings=tie_word_emb,
            max_shard_bytes=max_shard_bytes,
        )
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(tempfile.mkdtemp(prefix=f".{dest.name}.tmp-", dir=dest.parent))
        try:
            if len(shards) == 1:
                save_file(shards[0], str(tmp_dir / "model.safetensors"), metadata={"format": "pt"})
            else:
                total_size = 0
                weight_map: dict[str, str] = {}
                n_shards = len(shards)
                for idx, shard_sd in enumerate(shards, start=1):
                    fname = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
                    save_file(shard_sd, str(tmp_dir / fname), metadata={"format": "pt"})
                    for k, t in shard_sd.items():
                        weight_map[k] = fname
                        total_size += int(t.numel() * t.element_size())
                index_doc = {
                    "metadata": {"total_size": total_size},
                    "weight_map": weight_map,
                }
                (tmp_dir / "model.safetensors.index.json").write_bytes(
                    json_bytes(index_doc, error_cls=CheckpointError)
                )
            if cfg is not None and hasattr(cfg, "save_pretrained"):
                cfg.save_pretrained(str(tmp_dir))
            if processor is not None and hasattr(processor, "save_pretrained"):
                processor.save_pretrained(str(tmp_dir))
            _atomic_replace_dir(tmp_dir, dest, overwrite=overwrite)
        finally:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)

    _run_rank0_and_broadcast_error(_write_hf_on_rank0, rank=rank, context="save_on_cpu HF export")
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    return dest


def _strip_dtensors_to_local_cpu(obj: Any) -> Any:
    """Recursively convert any DTensor/Tensor to a plain detached CPU Tensor (weights_only-safe)."""
    import torch

    if _is_dtensor(obj):
        return obj.to_local().detach().to(device="cpu").contiguous().clone()
    if isinstance(obj, torch.Tensor):
        return obj.detach().to(device="cpu").contiguous().clone()
    if isinstance(obj, dict):
        return {k: _strip_dtensors_to_local_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_strip_dtensors_to_local_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_strip_dtensors_to_local_cpu(v) for v in obj)
    return copy.deepcopy(obj)


def _verify_sharded_sft_checkpoint_snapshot(
    ckpt_dir: Path | str,
    *,
    expected_identity: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, bytes]]:
    """Streaming SHA-256 verification for sharded full-FT FSDP2 checkpoints (zero full-file RAM load)."""
    root = Path(ckpt_dir)
    if root.is_symlink() or not root.is_dir():
        raise CheckpointError("Checkpoint must be a real directory, not a symlink")
    manifest_path = root / "manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise CheckpointError("Checkpoint missing regular manifest.json")
    try:
        manifest = json_object(
            manifest_path.read_bytes(), "manifest.json", error_cls=CheckpointError
        )
        if (
            manifest.get("schema_version") != _SHARDED_SFT_CHECKPOINT_SCHEMA
            or manifest.get("kind") != _SHARDED_SFT_CHECKPOINT_KIND
        ):
            raise CheckpointError("Unsupported sharded SFT checkpoint schema")
        entries = manifest.get("files")
        if not isinstance(entries, dict) or not entries:
            raise CheckpointError("Checkpoint manifest missing files mapping")
        if "identity.json" not in entries or "state.json" not in entries:
            raise CheckpointError("Checkpoint manifest must include identity.json and state.json")

        expected_files: set[str] = set()
        expected_dirs: set[str] = set()
        for raw_rel in entries:
            if (
                not isinstance(raw_rel, str)
                or not raw_rel
                or raw_rel.startswith("/")
                or "\\" in raw_rel
            ):
                raise CheckpointError(f"Invalid checkpoint relative path: {raw_rel!r}")
            parts = raw_rel.split("/")
            if any(part in ("", ".", "..") for part in parts):
                raise CheckpointError(f"Unsafe checkpoint relative path: {raw_rel!r}")
            rel = "/".join(parts)
            if rel == "manifest.json":
                raise CheckpointError("manifest.json cannot appear in manifest files")
            expected_files.add(rel)
            for i in range(1, len(parts)):
                expected_dirs.add("/".join(parts[:i]))

        allowed_entries = expected_files | expected_dirs | {"manifest.json"}
        for entry in root.rglob("*"):
            rel = entry.relative_to(root).as_posix()
            if entry.is_symlink() or rel not in allowed_entries:
                raise CheckpointError(f"Checkpoint contains symlink or unexpected entry: {rel}")
            if rel in expected_dirs:
                if not entry.is_dir():
                    raise CheckpointError(f"Expected directory at checkpoint entry: {rel}")
            elif not entry.is_file():
                raise CheckpointError(f"Expected regular file at checkpoint entry: {rel}")

        meta_contents: dict[str, bytes] = {}
        for rel in sorted(expected_files):
            rec = entries[rel]
            if not isinstance(rec, dict) or set(rec) != {"sha256", "bytes"}:
                raise CheckpointError(f"Malformed manifest checksum entry for {rel}")
            member = root / rel
            nbytes, sha_hex = _stream_sha256_and_size(member)
            if nbytes != rec["bytes"] or sha_hex != rec["sha256"]:
                raise CheckpointError(f"Checkpoint integrity check failed: {rel}")
            if rel in ("identity.json", "state.json"):
                meta_contents[rel] = member.read_bytes()
    except OSError as exc:
        raise CheckpointError(
            f"Cannot read complete sharded SFT checkpoint from {root}: {exc}"
        ) from exc

    state = json_object(meta_contents["state.json"], "state.json", error_cls=CheckpointError)
    identity = json_object(
        meta_contents["identity.json"], "identity.json", error_cls=CheckpointError
    )
    if not identity:
        raise CheckpointError("Checkpoint identity.json cannot be empty")
    if expected_identity is not None and json_bytes(
        identity, error_cls=CheckpointError
    ) != json_bytes(dict(expected_identity), error_cls=CheckpointError):
        raise CheckpointError("Checkpoint identity does not match expected training objective")
    return {"manifest": manifest, "identity": identity, "state": state}, meta_contents


def inspect_fsdp_sft_checkpoint(
    path: str | Path,
    *,
    expected_identity: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify SHA-256 manifest and metadata of an FSDP2 SFT checkpoint without loading tensors."""
    root = Path(path)
    manifest_path = root / "manifest.json"
    if manifest_path.is_file() and not manifest_path.is_symlink():
        try:
            manifest = json_object(
                manifest_path.read_bytes(), "manifest.json", error_cls=CheckpointError
            )
            if manifest.get("kind") == _SHARDED_SFT_CHECKPOINT_KIND:
                inspected, _ = _verify_sharded_sft_checkpoint_snapshot(
                    root, expected_identity=expected_identity
                )
                return inspected
        except OSError:
            pass
    return verify_sft_checkpoint(path, expected_identity=expected_identity)


def _save_fsdp_full_ft_sharded_sft_checkpoint(
    root_path: Path,
    *,
    step: int,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    state_dict: dict[str, Any],
    identity_dict: dict[str, Any],
    rank: int,
    world_size: int | None,
    tensor_saver: Callable[[Any, Path], None] | None,
    rng_capture: Callable[[], tuple[dict[str, Any], Any]] | None,
) -> tuple[Path, dict[str, Any]]:
    """Save sharded model + sharded optimizer state per-rank without full-tensor optimizer gather."""
    import torch
    import torch.distributed as dist

    dist_active = dist.is_available() and dist.is_initialized()
    eff_world_size = (
        int(world_size)
        if world_size is not None
        else (int(dist.get_world_size()) if dist_active else 1)
    )
    if eff_world_size < 1:
        raise CheckpointError(f"world_size must be >= 1, got {eff_world_size}")

    destination = root_path / f"step_{step:06d}"

    def _create_stage_on_rank0() -> str:
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Checkpoint destination already exists: {destination}")
        root_path.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=f".{destination.name}.tmp-", dir=root_path))
        (stage / "shards").mkdir(mode=0o700, parents=True, exist_ok=True)
        return str(stage)

    stage_str = _run_rank0_and_broadcast_error(
        _create_stage_on_rank0, rank=rank, context="sharded SFT checkpoint stage setup"
    )
    if dist_active:
        box = [stage_str if rank == 0 else None]
        dist.broadcast_object_list(box, src=0)
        stage = Path(str(box[0]))
    else:
        stage = Path(stage_str)

    try:
        # Extract sharded model & optimizer state (NEVER calling _gather_fsdp_optimizer_state_dict).
        if isinstance(model, torch.nn.Module):
            from torch.distributed.checkpoint.state_dict import (
                StateDictOptions,
                get_model_state_dict,
                get_optimizer_state_dict,
            )

            raw_msd = get_model_state_dict(
                model,
                options=StateDictOptions(full_state_dict=False, cpu_offload=True),
            )
            sharded_model_sd = _strip_dtensors_to_local_cpu(raw_msd)
            if tensor_saver is None:
                raw_osd = get_optimizer_state_dict(
                    model,
                    optimizer,
                    options=StateDictOptions(full_state_dict=False, cpu_offload=True),
                )
                sharded_opt_sd = _strip_dtensors_to_local_cpu(raw_osd)
            else:
                sharded_opt_sd = _strip_dtensors_to_local_cpu(optimizer.state_dict())
        else:
            sharded_model_sd = (
                _strip_dtensors_to_local_cpu(model.state_dict())
                if hasattr(model, "state_dict") and callable(model.state_dict)
                else {}
            )
            sharded_opt_sd = _strip_dtensors_to_local_cpu(optimizer.state_dict())

        rng_json, rng_tensors = rng_capture() if rng_capture is not None else _capture_rng_rank()
        rng_json_bytes = json_bytes(rng_json, error_cls=CheckpointError)

        def _default_save_tensor(obj: Any, dst: Path) -> None:
            torch.save(obj, dst)

        save_tensor = tensor_saver or _default_save_tensor

        model_rel = f"shards/rank_{rank:04d}_model.pt"
        opt_rel = f"shards/rank_{rank:04d}_opt.pt"
        rng_pt_rel = f"shards/rank_{rank:04d}_rng.pt"
        rng_json_rel = f"shards/rank_{rank:04d}_rng.json"

        save_tensor(sharded_model_sd, stage / model_rel)
        save_tensor(sharded_opt_sd, stage / opt_rel)
        save_tensor(rng_tensors, stage / rng_pt_rel)
        (stage / rng_json_rel).write_bytes(rng_json_bytes)

        del sharded_model_sd, sharded_opt_sd

        local_records: dict[str, dict[str, Any]] = {}
        for rel in (model_rel, opt_rel, rng_pt_rel, rng_json_rel):
            member = stage / rel
            member.chmod(0o600)
            fsync_path(member)
            nbytes, sha_hex = _stream_sha256_and_size(member)
            local_records[rel] = {"bytes": nbytes, "sha256": sha_hex}

        if dist_active:
            all_rank_records: list[dict[str, dict[str, Any]]] = [{} for _ in range(eff_world_size)]
            dist.all_gather_object(all_rank_records, local_records)
        else:
            all_rank_records = [local_records]

        def _finalize_on_rank0() -> dict[str, Any]:
            records: dict[str, dict[str, Any]] = {}
            for r_recs in all_rank_records:
                records.update(r_recs)

            sched_path = stage / "scheduler.pt"
            save_tensor(scheduler.state_dict(), sched_path)
            (stage / "identity.json").write_bytes(
                json_bytes(identity_dict, error_cls=CheckpointError)
            )
            (stage / "state.json").write_bytes(json_bytes(state_dict, error_cls=CheckpointError))
            for rel in ("scheduler.pt", "identity.json", "state.json"):
                member = stage / rel
                member.chmod(0o600)
                fsync_path(member)
                nbytes, sha_hex = _stream_sha256_and_size(member)
                records[rel] = {"bytes": nbytes, "sha256": sha_hex}

            manifest = {
                "schema_version": _SHARDED_SFT_CHECKPOINT_SCHEMA,
                "kind": _SHARDED_SFT_CHECKPOINT_KIND,
                "step": int(step),
                "full_ft": True,
                "world_size": eff_world_size,
                "files": records,
            }
            manifest_bytes = json_bytes(manifest, error_cls=CheckpointError)
            manifest_path = stage / "manifest.json"
            manifest_path.write_bytes(manifest_bytes)
            manifest_path.chmod(0o600)
            fsync_path(manifest_path)
            fsync_path(stage / "shards")
            fsync_path(stage)
            _publish_tree_atomic_exclusive(stage, destination)
            fsync_path(root_path)
            return {
                "path": str(destination),
                "step": step,
                "full_ft": True,
                "world_size": eff_world_size,
                "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            }

        written_meta = _run_rank0_and_broadcast_error(
            _finalize_on_rank0, rank=rank, context="sharded SFT checkpoint publish"
        )
        meta = written_meta if (rank == 0 and isinstance(written_meta, dict)) else {}
        return destination, meta
    finally:
        if rank == 0 and stage.exists():
            shutil.rmtree(stage, ignore_errors=True)


def save_fsdp_sft_checkpoint(
    root: str | Path,
    *,
    step: int,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    state: Mapping[str, Any],
    identity: Mapping[str, Any],
    rank: int = 0,
    world_size: int | None = None,
    full_ft: bool = False,
    adapter_saver: Callable[[Any, Path], None] | None = None,
    tensor_saver: Callable[[Any, Path], None] | None = None,
    rng_capture: Callable[[], tuple[dict[str, Any], Any]] | None = None,
    allow_vision_lora: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Atomically save an FSDP2 SFT step-boundary checkpoint (LoRA gathered or full-FT sharded)."""
    root_path = Path(root).absolute()
    state_dict = dict(state)
    identity_dict = dict(identity)
    if not identity_dict:
        raise CheckpointError("Checkpoint identity must be a non-empty mapping")
    if not state_dict:
        raise CheckpointError("Checkpoint state must be a non-empty mapping")

    for group in getattr(optimizer, "param_groups", []):
        for param in group.get("params", []):
            if getattr(param, "grad", None) is not None:
                raise CheckpointError("Clear gradients before saving a step-boundary checkpoint")

    if full_ft:
        return _save_fsdp_full_ft_sharded_sft_checkpoint(
            root_path,
            step=step,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            state_dict=state_dict,
            identity_dict=identity_dict,
            rank=rank,
            world_size=world_size,
            tensor_saver=tensor_saver,
            rng_capture=rng_capture,
        )

    gathered_opt = (
        _gather_fsdp_optimizer_state_dict(optimizer, rank=rank)
        if tensor_saver is None
        else (optimizer.state_dict() if rank == 0 else {})
    )
    gathered_adapter: dict[str, Any] | None = None
    if adapter_saver is None:
        gathered_adapter = gather_peft_lora_state_dict(
            model, adapter_name="default", rank=rank, allow_vision_lora=allow_vision_lora
        )

    meta: dict[str, Any] = {}

    def _write_on_rank0() -> dict[str, Any]:
        rng_json, rng_tensors = rng_capture() if rng_capture is not None else _capture_rng_rank()
        rng_json_bytes = json_bytes(rng_json, error_cls=CheckpointError)

        def _default_save_tensor(obj: Any, dst: Path) -> None:
            import torch

            torch.save(obj, dst)

        save_tensor = tensor_saver or _default_save_tensor

        root_path.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=".sft-stage-", dir=root_path))
        try:
            adapter_dst = stage / "adapter"
            adapter_dst.mkdir(mode=0o700, parents=True, exist_ok=True)
            if adapter_saver is not None:
                adapter_saver(model, adapter_dst)
            else:
                from safetensors.torch import save_file

                assert gathered_adapter is not None
                cfg = _normalize_config(model.peft_config["default"].to_dict())
                cfg["target_modules"] = sorted(
                    {
                        k.rsplit(".lora_", 1)[0].removeprefix("base_model.model.")
                        for k in gathered_adapter
                        if ".lora_" in k
                    }
                )
                cfg["inference_mode"] = True
                save_file(gathered_adapter, str(adapter_dst / "adapter_model.safetensors"))
                (adapter_dst / "adapter_config.json").write_bytes(
                    json_bytes(cfg, error_cls=CheckpointError)
                )

            save_tensor(gathered_opt, stage / "optimizer.pt")
            save_tensor(scheduler.state_dict(), stage / "scheduler.pt")
            save_tensor(rng_tensors, stage / "rng.pt")

            files: dict[str, bytes] = {
                "adapter/adapter_config.json": (adapter_dst / "adapter_config.json").read_bytes(),
                "adapter/adapter_model.safetensors": (
                    adapter_dst / "adapter_model.safetensors"
                ).read_bytes(),
                "optimizer.pt": (stage / "optimizer.pt").read_bytes(),
                "scheduler.pt": (stage / "scheduler.pt").read_bytes(),
                "rng.pt": (stage / "rng.pt").read_bytes(),
                "rng.json": rng_json_bytes,
            }
        finally:
            if stage.exists():
                shutil.rmtree(stage, ignore_errors=True)

        ckpt_dir = publish_sft_checkpoint(
            root_path,
            step=step,
            files=files,
            identity=identity_dict,
            state=state_dict,
        )
        manifest_bytes = (ckpt_dir / "manifest.json").read_bytes()
        return {
            "path": str(ckpt_dir),
            "step": step,
            "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        }

    written_meta = _run_rank0_and_broadcast_error(
        _write_on_rank0, rank=rank, context="FSDP2 SFT checkpoint save"
    )
    if rank == 0 and isinstance(written_meta, dict):
        meta = written_meta
    return root_path / f"step_{step:06d}", meta


def _load_fsdp_full_ft_sharded_sft_checkpoint(
    root: Path,
    *,
    inspected: dict[str, Any],
    model: Any,
    optimizer: Any,
    scheduler: Any,
    rank: int,
    world_size: int | None,
    tensor_loader: Callable[[bytes], Any] | None,
    rng_restore: Callable[[Mapping[str, Any], Any], None] | None,
) -> dict[str, Any]:
    """Verify and restore a sharded full-FT FSDP2 SFT checkpoint without gathering full optimizer state."""
    import torch
    import torch.distributed as dist

    dist_active = dist.is_available() and dist.is_initialized()
    eff_world_size = (
        int(world_size)
        if world_size is not None
        else (int(dist.get_world_size()) if dist_active else 1)
    )
    manifest = inspected["manifest"]
    saved_ws = manifest.get("world_size")
    if saved_ws != eff_world_size:
        raise CheckpointError(
            f"Sharded full-FT checkpoint world_size ({saved_ws}) != current world_size ({eff_world_size})"
        )

    entries = manifest["files"]
    model_rel = f"shards/rank_{rank:04d}_model.pt"
    opt_rel = f"shards/rank_{rank:04d}_opt.pt"
    rng_pt_rel = f"shards/rank_{rank:04d}_rng.pt"
    rng_json_rel = f"shards/rank_{rank:04d}_rng.json"
    required = {model_rel, opt_rel, rng_pt_rel, rng_json_rel, "scheduler.pt"}
    missing = required - set(entries)
    if missing:
        raise CheckpointError(f"Sharded FSDP2 SFT checkpoint missing files: {sorted(missing)}")

    rng_meta = json_object(
        (root / rng_json_rel).read_bytes(), rng_json_rel, error_cls=CheckpointError
    )

    def _default_load_tensor(raw: bytes) -> Any:
        return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)

    load_tensor = tensor_loader or _default_load_tensor
    try:
        saved_model_sd = load_tensor((root / model_rel).read_bytes())
        saved_opt_sd = load_tensor((root / opt_rel).read_bytes())
        sched_state = load_tensor((root / "scheduler.pt").read_bytes())
        rng_tensors = load_tensor((root / rng_pt_rel).read_bytes())
    except Exception as exc:  # noqa: BLE001
        raise CheckpointError(
            f"Cannot safely deserialize sharded FSDP2 SFT checkpoint state: {exc}"
        ) from exc

    if not isinstance(saved_model_sd, Mapping):
        raise CheckpointError("Malformed sharded model state dict")
    if (
        not isinstance(saved_opt_sd, Mapping)
        or "state" not in saved_opt_sd
        or "param_groups" not in saved_opt_sd
    ):
        raise CheckpointError("Malformed sharded optimizer state dict")
    if not isinstance(sched_state, Mapping) or not sched_state:
        raise CheckpointError("LR scheduler state must be a non-empty mapping")

    prev_sched_state = copy.deepcopy(scheduler.state_dict())
    if isinstance(prev_sched_state, Mapping) and "last_epoch" in prev_sched_state:
        if "last_epoch" not in sched_state or type(sched_state["last_epoch"]) is not int:
            raise CheckpointError("LR scheduler state missing integer 'last_epoch'")
        if "lr_lambdas" in prev_sched_state and "lr_lambdas" not in sched_state:
            raise CheckpointError("LambdaLR scheduler state missing 'lr_lambdas'")

    validated_rng = _validate_rng_rank(rng_meta, rng_tensors) if rng_restore is None else None

    if isinstance(model, torch.nn.Module) and tensor_loader is None:
        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions,
            set_optimizer_state_dict,
        )

        live_sd = model.state_dict()
        missing_model_keys = sorted(set(live_sd) - set(saved_model_sd))
        if missing_model_keys:
            raise CheckpointError(
                f"Sharded model checkpoint missing keys (first 5: {missing_model_keys[:5]})"
            )
        named_params = dict(model.named_parameters())
        dtensor_cls = None
        reconstructed_opt_state: dict[Any, Any] = {}
        for p_fqn, entry in saved_opt_sd["state"].items():
            if p_fqn not in named_params:
                raise CheckpointError(f"Unknown parameter {p_fqn!r} in sharded optimizer state")
            live_p = named_params[p_fqn]
            local_p = _param_local_view(live_p)
            rec_entry: dict[str, Any] = {}
            for k, v in entry.items():
                if isinstance(v, torch.Tensor) and v.ndim > 0 and _is_dtensor(live_p):
                    if dtensor_cls is None:
                        from torch.distributed.tensor import DTensor as dtensor_cls

                    if tuple(v.shape) != tuple(local_p.shape):
                        raise CheckpointError(
                            f"Sharded optimizer state shape mismatch for {p_fqn}.{k}: "
                            f"{tuple(v.shape)} != {tuple(local_p.shape)}"
                        )
                    rec_entry[k] = dtensor_cls.from_local(
                        v.to(device=local_p.device),
                        live_p.device_mesh,
                        live_p.placements,
                        shape=live_p.shape,
                        stride=live_p.stride(),
                    )
                elif isinstance(v, torch.Tensor) and v.ndim > 0:
                    rec_entry[k] = v.to(device=local_p.device)
                elif isinstance(v, torch.Tensor):
                    rec_entry[k] = v.detach().cpu().clone()
                else:
                    rec_entry[k] = copy.deepcopy(v)
            reconstructed_opt_state[p_fqn] = rec_entry
        prepared_opt_sd = {
            "state": reconstructed_opt_state,
            "param_groups": copy.deepcopy(saved_opt_sd["param_groups"]),
        }

        with torch.no_grad():
            for k, live_t in live_sd.items():
                src_t = saved_model_sd[k]
                local_dst = _param_local_view(live_t)
                if tuple(src_t.shape) != tuple(local_dst.shape):
                    raise CheckpointError(
                        f"Sharded model parameter shape mismatch for {k!r}: "
                        f"{tuple(src_t.shape)} != {tuple(local_dst.shape)}"
                    )
                local_dst.copy_(src_t.to(device=local_dst.device, dtype=local_dst.dtype))

        set_optimizer_state_dict(
            model,
            optimizer,
            optim_state_dict=prepared_opt_sd,
            options=StateDictOptions(full_state_dict=False),
        )
    else:
        optimizer.load_state_dict(copy.deepcopy(saved_opt_sd))

    scheduler.load_state_dict(copy.deepcopy(sched_state))
    if rng_restore is not None:
        rng_restore(rng_meta, rng_tensors)
    else:
        assert validated_rng is not None
        _apply_rng_rank(validated_rng, rng_tensors)
    if hasattr(optimizer, "zero_grad"):
        optimizer.zero_grad(set_to_none=True)
    if dist_active:
        dist.barrier()
    return inspected


def load_fsdp_sft_checkpoint(
    path: str | Path,
    *,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    expected_identity: Mapping[str, Any],
    device: Any | None = None,
    rank: int = 0,
    world_size: int | None = None,
    full_ft: bool = False,
    adapter_loader: Callable[[Any, Path], None] | None = None,
    tensor_loader: Callable[[bytes], Any] | None = None,
    rng_restore: Callable[[Mapping[str, Any], Any], None] | None = None,
    allow_vision_lora: bool | None = None,
) -> dict[str, Any]:
    """Verify SHA-256 manifest + identity and restore FSDP2 SFT model, optimizer, scheduler, RNG."""
    root = Path(path)
    manifest_path = root / "manifest.json"
    is_sharded_ckpt = False
    if manifest_path.is_file() and not manifest_path.is_symlink():
        try:
            manifest_preview = json_object(
                manifest_path.read_bytes(), "manifest.json", error_cls=CheckpointError
            )
            is_sharded_ckpt = manifest_preview.get("kind") == _SHARDED_SFT_CHECKPOINT_KIND
        except OSError:
            is_sharded_ckpt = False

    if full_ft and not is_sharded_ckpt:
        raise CheckpointError(
            "full_ft=True requires a sharded full-FT SFT checkpoint (nlop.fsdp-sharded-sft)"
        )
    if is_sharded_ckpt:
        inspected, _ = _verify_sharded_sft_checkpoint_snapshot(
            root, expected_identity=expected_identity
        )
        return _load_fsdp_full_ft_sharded_sft_checkpoint(
            root,
            inspected=inspected,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            rank=rank,
            world_size=world_size,
            tensor_loader=tensor_loader,
            rng_restore=rng_restore,
        )

    inspected, contents = _verify_sft_checkpoint_snapshot(path, expected_identity=expected_identity)
    eff_allow_vision = (
        bool(expected_identity.get("allow_vision_lora", False))
        if allow_vision_lora is None
        else bool(allow_vision_lora)
    )
    required = {
        "adapter/adapter_config.json",
        "adapter/adapter_model.safetensors",
        "optimizer.pt",
        "scheduler.pt",
        "rng.pt",
        "rng.json",
    }
    missing = required - set(contents)
    if missing:
        raise CheckpointError(f"FSDP2 SFT checkpoint missing required files: {sorted(missing)}")

    rng_meta = json_object(contents["rng.json"], "rng.json", error_cls=CheckpointError)

    def _default_load_tensor(raw: bytes) -> Any:
        import torch

        return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)

    load_tensor = tensor_loader or _default_load_tensor
    try:
        opt_state = load_tensor(contents["optimizer.pt"])
        sched_state = load_tensor(contents["scheduler.pt"])
        rng_tensors = load_tensor(contents["rng.pt"])
    except Exception as exc:  # noqa: BLE001
        raise CheckpointError(
            f"Cannot safely deserialize FSDP2 SFT checkpoint state: {exc}"
        ) from exc

    if not isinstance(sched_state, Mapping) or not sched_state:
        raise CheckpointError("LR scheduler state must be a non-empty mapping")
    prev_sched_state = copy.deepcopy(scheduler.state_dict())
    if isinstance(prev_sched_state, Mapping) and "last_epoch" in prev_sched_state:
        if "last_epoch" not in sched_state or type(sched_state["last_epoch"]) is not int:
            raise CheckpointError("LR scheduler state missing integer 'last_epoch'")
        if "lr_lambdas" in prev_sched_state and "lr_lambdas" not in sched_state:
            raise CheckpointError("LambdaLR scheduler state missing 'lr_lambdas'")
    if (
        not isinstance(opt_state, Mapping)
        or "state" not in opt_state
        or "param_groups" not in opt_state
    ):
        raise CheckpointError("Malformed optimizer.pt state dict")

    prepared_opt_state = (
        _reshard_optimizer_state_dict_for_fsdp(optimizer, opt_state)
        if tensor_loader is None
        else opt_state
    )

    try:
        opt_probe = copy.deepcopy(optimizer)
    except Exception:  # noqa: BLE001
        opt_probe = None

    if opt_probe is not None:
        try:
            opt_probe.load_state_dict(copy.deepcopy(prepared_opt_state))
            del opt_probe
        except Exception as exc:  # noqa: BLE001
            raise CheckpointError(
                f"Optimizer state incompatible with current optimizer: {exc}"
            ) from exc
        prev_opt_state = copy.deepcopy(optimizer.state_dict())
    else:
        prev_opt_state = copy.deepcopy(optimizer.state_dict())
        try:
            optimizer.load_state_dict(copy.deepcopy(prepared_opt_state))
        except Exception as exc:  # noqa: BLE001
            optimizer.load_state_dict(prev_opt_state)
            raise CheckpointError(
                f"Optimizer state incompatible with current optimizer: {exc}"
            ) from exc
        optimizer.load_state_dict(copy.deepcopy(prev_opt_state))

    prev_lrs = [group.get("lr") for group in getattr(optimizer, "param_groups", [])]
    try:
        scheduler.load_state_dict(copy.deepcopy(sched_state))
    except Exception as exc:  # noqa: BLE001
        scheduler.load_state_dict(copy.deepcopy(prev_sched_state))
        for group, old_lr in zip(getattr(optimizer, "param_groups", []), prev_lrs, strict=True):
            if old_lr is not None:
                group["lr"] = old_lr
        raise CheckpointError(
            f"LR scheduler state incompatible with current scheduler: {exc}"
        ) from exc
    scheduler.load_state_dict(copy.deepcopy(prev_sched_state))
    for group, old_lr in zip(getattr(optimizer, "param_groups", []), prev_lrs, strict=True):
        if old_lr is not None:
            group["lr"] = old_lr

    validated_rng = _validate_rng_rank(rng_meta, rng_tensors) if rng_restore is None else None

    def _snapshot_fsdp_model(mdl: Any) -> tuple[str, Any]:
        if hasattr(mdl, "named_parameters"):
            if adapter_loader is None:
                params = [
                    (param, _param_local_view(param).detach().clone())
                    for name, param in mdl.named_parameters()
                    if ".lora_" in name
                ]
            else:
                params = [
                    (param, _param_local_view(param).detach().clone())
                    for _name, param in mdl.named_parameters()
                ]
            return ("params", params)
        if isinstance(mdl, dict):
            return ("dict", copy.deepcopy(mdl))
        return ("none", None)

    def _restore_fsdp_model(mdl: Any, snapshot: tuple[str, Any]) -> None:
        kind, payload = snapshot
        if kind == "params" and payload:
            import torch

            with torch.no_grad():
                for param, saved_local in payload:
                    _param_local_view(param).copy_(saved_local)
        elif kind == "dict":
            mdl.clear()
            mdl.update(payload)

    prev_model_snapshot = _snapshot_fsdp_model(model)
    root = Path(path)

    try:
        if adapter_loader is not None:
            adapter_loader(model, root / "adapter")
        else:
            load_adapter_into_fsdp2(
                model,
                root / "adapter",
                device=device,
                adapter_name="default",
                allow_vision_lora=eff_allow_vision,
            )

        optimizer.load_state_dict(copy.deepcopy(prepared_opt_state))
        scheduler.load_state_dict(copy.deepcopy(sched_state))

        if rng_restore is not None:
            rng_restore(rng_meta, rng_tensors)
        else:
            assert validated_rng is not None
            _apply_rng_rank(validated_rng, rng_tensors)

        if hasattr(optimizer, "zero_grad"):
            optimizer.zero_grad(set_to_none=True)
    except Exception:
        _restore_fsdp_model(model, prev_model_snapshot)
        optimizer.load_state_dict(copy.deepcopy(prev_opt_state))
        scheduler.load_state_dict(copy.deepcopy(prev_sched_state))
        for group, old_lr in zip(getattr(optimizer, "param_groups", []), prev_lrs, strict=True):
            if old_lr is not None:
                group["lr"] = old_lr
        raise

    return inspected


# ---------------------------------------------------------------------------
# Concrete family spec registrations
# ---------------------------------------------------------------------------

GLM5_NEXT_NODE_LOADER = NodeModelLoaderSpec(
    family_name="glm5_next",
    default_attn_implementation="sdpa",
    default_vision_attn_implementation="sdpa",
    select_lora_targets=select_glm5_lora_targets,
    pre_build_patch=install_glm5_mem_efficient_kda,
    load_weights_into_fsdp2=load_fp8_checkpoint_into_fsdp2,
    export_vllm_adapter=export_glm5_vllm_adapter,
    verify_vllm_adapter=verify_glm5_vllm_adapter,
    recompute_non_persistent_buffers=recompute_glm5_non_persistent_buffers,
)

INKLING2_NODE_LOADER = NodeModelLoaderSpec(
    family_name="inkling2",
    default_attn_implementation="eager",
    default_vision_attn_implementation="sdpa",
    select_lora_targets=select_inkling2_lora_targets,
    pre_build_patch=install_inkling2_mem_efficient_attention,
    post_cast_meta_patch=install_inkling2_quantized_experts,
    post_peft_patch=install_inkling2_post_peft_patches,
    load_weights_into_fsdp2=load_inkling2_quantized_checkpoint_into_fsdp2,
    export_vllm_adapter=export_inkling2_vllm_adapter,
    verify_vllm_adapter=verify_inkling2_vllm_adapter,
    recompute_non_persistent_buffers=recompute_inkling2_non_persistent_buffers,
    use_chunked_lm_head=True,
)


def install_qwen4_fsdp_compat_patches(model: Any) -> dict[str, int]:
    """Ensure FSDP2-wrapped Qwen4 MoE blocks never return a view tensor during training.

    ``Qwen4MoeTextSparseMoeBlock.forward`` ends with ``expert_output.reshape(...)``, which
    returns a view tensor. PyTorch FSDP2 warns that returning a view from a ``fully_shard``
    module can drop its pre-backward hook and skip the all-gather during backward, leading to
    corrupted/nonfinite gradients. Cloning view outputs when grad is enabled eliminates this.

    IMPORTANT: Never patch ``Qwen4MoeTextDecoderLayer.forward`` as an instance attribute!
    ``Qwen4MoeTextDecoderLayer`` inherits ``GradientCheckpointingLayer``, whose
    ``__init_subclass__`` checks ``type(self).forward is forward_with_checkpointing``;
    shadowing ``forward`` in ``mod.__dict__`` breaks gradient checkpointing once ``fully_shard``
    dynamically subclasses the layer into ``FSDPQwen4MoeTextDecoderLayer``.
    """
    import types

    import torch

    patched = 0
    for mod in model.modules():
        cls_name = type(mod).__name__
        if cls_name != "Qwen4MoeTextSparseMoeBlock":
            continue
        if getattr(mod, "_nlop_qwen4_view_clone_patched", False):
            continue
        orig_forward = mod.forward

        def _make_safe_forward(fn: Any) -> Any:
            def _safe_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
                out = fn(*args, **kwargs)
                if not torch.is_grad_enabled():
                    return out
                if isinstance(out, torch.Tensor):
                    return out.clone() if out._base is not None else out
                if isinstance(out, tuple):
                    changed = False
                    items = []
                    for item in out:
                        if isinstance(item, torch.Tensor) and item._base is not None:
                            items.append(item.clone())
                            changed = True
                        else:
                            items.append(item)
                    return tuple(items) if changed else out
                return out

            return _safe_forward

        mod.forward = types.MethodType(_make_safe_forward(orig_forward), mod)
        mod._nlop_qwen4_view_clone_patched = True
        patched += 1
    return {"qwen4_view_clone_patched": patched}


def _lazy_patch_qwen4_moe_qsa(
    model: Any | None = None,
    *,
    q_tile_size: int = 512,
    block_chunks: int = 32,
) -> bool:
    from nlop.node_lora.qwen4_patches import (
        patch_qwen4_moe_qsa,
        patch_qwen_chunk_gated_delta_rule,
    )

    qsa_patched = patch_qwen4_moe_qsa(model=model, q_tile_size=q_tile_size)
    gdr_patched = patch_qwen_chunk_gated_delta_rule(block_chunks=block_chunks)
    return qsa_patched or gdr_patched


def _lazy_patch_qwen35_chunk_gdr(
    model: Any | None = None,
    *,
    block_chunks: int = 32,
) -> bool:
    del model
    from nlop.node_lora.qwen4_patches import patch_qwen_chunk_gated_delta_rule

    return patch_qwen_chunk_gated_delta_rule(block_chunks=block_chunks)


QWEN4_MOE_NODE_LOADER = NodeModelLoaderSpec(
    family_name="qwen4_moe",
    # Eager attention avoids PyTorch 2.14 SM100 (B200) cuDNN SDPA backward NaNs on Qwen4's
    # sparse top-k QSA attention mask (30/40 layers are linear GDN; verified live on 2xB200).
    default_attn_implementation="eager",
    default_vision_attn_implementation="sdpa",
    select_lora_targets=select_qwen4_lora_targets,
    pre_build_patch=_lazy_patch_qwen4_moe_qsa,
    post_peft_patch=install_qwen4_fsdp_compat_patches,
    load_weights_into_fsdp2=load_qwen4_checkpoint_into_fsdp2,
    export_vllm_adapter=export_qwen4_vllm_adapter,
    verify_vllm_adapter=verify_qwen4_vllm_adapter,
    recompute_non_persistent_buffers=recompute_qwen4_non_persistent_buffers,
    extra_fp32_strict_patterns=QWEN4_FP32_STRICT_PATTERNS,
)

QWEN35_NODE_LOADER = NodeModelLoaderSpec(
    family_name="qwen3_5",
    default_attn_implementation="sdpa",
    default_vision_attn_implementation="sdpa",
    select_lora_targets=select_qwen35_lora_targets,
    pre_build_patch=_lazy_patch_qwen35_chunk_gdr,
    load_weights_into_fsdp2=load_fp8_checkpoint_into_fsdp2,
    export_vllm_adapter=export_qwen35_vllm_adapter,
    verify_vllm_adapter=verify_qwen35_vllm_adapter,
    recompute_non_persistent_buffers=recompute_qwen35_non_persistent_buffers,
    extra_fp32_strict_patterns=QWEN35_FP32_STRICT_PATTERNS,
)

NODE_LOADER_SPECS: dict[str, NodeModelLoaderSpec] = {
    "glm5_next": GLM5_NEXT_NODE_LOADER,
    "inkling2": INKLING2_NODE_LOADER,
    "qwen3_5": QWEN35_NODE_LOADER,
    "qwen3_5_text": QWEN35_NODE_LOADER,
    "qwen4_moe": QWEN4_MOE_NODE_LOADER,
}


def register_node_loader_spec(spec: NodeModelLoaderSpec) -> None:
    """Register an additional model-family node FSDP2 loader (e.g. future ``inkling2`` NVFP4)."""
    NODE_LOADER_SPECS[spec.family_name] = spec


def get_node_loader_spec(family: ModelFamilyAdapter | str) -> NodeModelLoaderSpec:
    """Look up the registered node-level FSDP2 loader hooks for a model family."""
    name = family.name if isinstance(family, ModelFamilyAdapter) else str(family)
    if name not in NODE_LOADER_SPECS:
        raise ValueError(
            f"Model family {name!r} does not have a registered node FSDP2 loader; "
            f"available: {sorted(NODE_LOADER_SPECS)}"
        )
    return NODE_LOADER_SPECS[name]
