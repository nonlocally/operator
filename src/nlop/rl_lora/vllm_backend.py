"""High-throughput vLLM rollout backend, LoRA hot-swap, R3 adapter, and TIS objective.

Supports online RL across single-node dense, looped MoE, and hybrid dense+MoE
architectures (with uint8 and uint16 routed-expert capture, HF <-> vLLM LoRA
remapping, cross-engine K3 KL parity gating, and TIS/MIS clipped surrogates).

Importing this module pulls in only the Python standard library. Optional runtime
dependencies (``torch``, ``numpy``, ``safetensors``, ``vllm``) are imported lazily
when their specific helpers are invoked.
"""

from __future__ import annotations

import ast
import base64
import hashlib
import http.client
import json
import math
import os
import struct
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nlop.inkling import (
    INKLING_END_MESSAGE_TOKEN,
    INKLING_END_OF_TEXT_TOKEN,
    INKLING_END_SAMPLING_TOKEN,
    INKLING_IMAGE_MARKER,
    INKLING_IMAGE_PAD_TOKEN,
    INKLING_INVOKE_TOOL_JSON_MARKER,
    INKLING_INVOKE_TOOL_TEXT_MARKER,
    INKLING_MODEL_MARKER,
    INKLING_SYSTEM_MARKER,
    INKLING_TEXT_MARKER,
    INKLING_THINKING_MARKER,
    INKLING_TOOL_ERROR_MARKER,
    INKLING_TOOL_MARKER,
    INKLING_USER_MARKER,
    strip_inkling_wire_markers,
)
from nlop.inkling import (
    INKLING_EOS_TOKEN_ID as INKLING_EOS_TOKEN_ID,
)
from nlop.inkling import (
    INKLING_IMAGE_MARKER_ID as INKLING_IMAGE_MARKER_ID,
)
from nlop.inkling import (
    INKLING_IMAGE_PAD_ID as INKLING_IMAGE_PAD_ID,
)
from nlop.inkling import (
    INKLING_PAD_TOKEN_ID as INKLING_PAD_TOKEN_ID,
)
from nlop.inkling import (
    INKLING_PATCH_SIZE as INKLING_PATCH_SIZE,
)
from nlop.inkling import (
    TRUNCATED_HISTORY_PLACEHOLDER as TRUNCATED_HISTORY_PLACEHOLDER,
)
from nlop.inkling import (
    ParsedThinkingTrace as ParsedThinkingTrace,
)
from nlop.inkling import (
    build_inkling_hf_prompt as build_inkling_hf_prompt,
)
from nlop.inkling import (
    build_inkling_multiturn_hf_prompt as build_inkling_multiturn_hf_prompt,
)
from nlop.inkling import (
    build_inkling_multiturn_vllm_prompt as build_inkling_multiturn_vllm_prompt,
)
from nlop.inkling import (
    build_inkling_vllm_prompt as build_inkling_vllm_prompt,
)
from nlop.inkling import (
    expected_image_token_count as expected_image_token_count,
)
from nlop.inkling import (
    extract_code_block as extract_code_block,
)
from nlop.inkling import (
    extract_python_code as extract_python_code,
)
from nlop.inkling import (
    history_clean_text as history_clean_text,
)
from nlop.inkling import (
    normalize_inkling_wire_effort as normalize_inkling_wire_effort,
)
from nlop.inkling import (
    parse_inkling_thinking_trace as parse_inkling_thinking_trace,
)
from nlop.model_families import (
    GLM5_FLASH_LAYOUT as GLM5_FLASH_LAYOUT,
)
from nlop.model_families import (
    INKLING2_MINI_LAYOUT as INKLING2_MINI_LAYOUT,
)
from nlop.model_families import (
    INKLING2_SMALL_LAYOUT as INKLING2_SMALL_LAYOUT,
)
from nlop.model_families import (
    QWEN4_MOE_35B_LAYOUT as QWEN4_MOE_35B_LAYOUT,
)
from nlop.model_families import (
    QWEN35_MOE_35B_LAYOUT as QWEN35_MOE_35B_LAYOUT,
)
from nlop.model_families import (
    InklingLoopLayout as InklingLoopLayout,
)
from nlop.model_families import (
    ModelFamilyAdapter,
    get_model_family,
    resolve_trust_remote_code,
)
from nlop.model_families import (
    MoERoutingLayout as MoERoutingLayout,
)
from nlop.rewards.protocol import is_loopback_host

# Wire string normalizer ("0", "0.2", "0.9") expected by vLLM prompts & HTTP chat templates.
normalize_reasoning_effort = normalize_inkling_wire_effort

MESSAGE_SYSTEM = INKLING_SYSTEM_MARKER
MESSAGE_USER = INKLING_USER_MARKER
MESSAGE_MODEL = INKLING_MODEL_MARKER
MESSAGE_TOOL = INKLING_TOOL_MARKER
CONTENT_TEXT = INKLING_TEXT_MARKER
CONTENT_IMAGE = INKLING_IMAGE_MARKER
CONTENT_THINKING = INKLING_THINKING_MARKER
CONTENT_XML = "<|content_xml|>"
CONTENT_INVOKE_TOOL_JSON = INKLING_INVOKE_TOOL_JSON_MARKER
CONTENT_INVOKE_TOOL_TEXT = INKLING_INVOKE_TOOL_TEXT_MARKER
CONTENT_TOOL_ERROR = INKLING_TOOL_ERROR_MARKER
END_MESSAGE = INKLING_END_MESSAGE_TOKEN
CONTENT_MODEL_END_SAMPLING = INKLING_END_SAMPLING_TOKEN
END_OF_TEXT = INKLING_END_OF_TEXT_TOKEN

# ---------------------------------------------------------------------------
# LoRA projection mapping constants (7 attention targets + BF16 experts)
# ---------------------------------------------------------------------------

VLLM_PACKED_MODULES_MAPPING: dict[str, tuple[str, ...]] = {
    "qkvr": ("wq_du", "wr_du", "gate_attn", "attn_sink_proj", "wk_dv", "wv_dv"),
    "mlp": ("mlp_w13", "mlp_w2"),
}

VLLM_SUPPORTED_ATTN_LORA_TARGETS: tuple[str, ...] = (
    "wq_du",
    "wr_du",
    "gate_attn",
    "attn_sink_proj",
    "wk_dv",
    "wv_dv",
    "wo_ud",
)

VLLM_DEFAULT_ATTN5_TARGETS: tuple[str, ...] = (
    "wq_du",
    "wk_dv",
    "wv_dv",
    "wo_ud",
    "gate_attn",
)

HF_LANGUAGE_PREFIX = ".model.language_model."
VLLM_LANGUAGE_PREFIX = ".model.llm."

HF_TO_VLLM_ATTN_PROJECTIONS: tuple[tuple[str, str], ...] = (
    (".self_attn.q_proj.linear.", ".attn.wq_du."),
    (".self_attn.relative_position_bias.linear.", ".attn.wr_du."),
    (".self_attn.o_proj.gate_proj.", ".attn.gate_attn."),
    (".self_attn.sink_proj.", ".attn.attn_sink_proj."),
    (".self_attn.k_proj.linear.", ".attn.wk_dv."),
    (".self_attn.v_proj.linear.", ".attn.wv_dv."),
    (".self_attn.o_proj.linear.", ".attn.wo_ud."),
)

VLLM_TO_HF_ATTN_PROJECTIONS: tuple[tuple[str, str], ...] = tuple(
    (vllm_sub, hf_sub) for hf_sub, vllm_sub in HF_TO_VLLM_ATTN_PROJECTIONS
)

_EXPERT_KEY_MARKERS = (
    ".mlp.experts.",
    ".mlp_w13.",
    ".mlp_w2.",
    ".mlp.gate_up_proj",
    ".mlp.down_proj",
)
_BF16_EXPERT_KEY_MARKERS = (".mlp.experts.w13_weight.", ".mlp.experts.w2_weight.")


class VLLMRolloutError(RuntimeError):
    """Raised when vLLM rollout serving, LoRA hot-swap, or alignment checks fail."""


# ---------------------------------------------------------------------------
# LoRA key remapping & atomic vLLM adapter staging
# ---------------------------------------------------------------------------


def _has_vision_component(key: str) -> bool:
    lower = key.lower()
    return "visual" in lower or "vision" in lower


def remap_lora_key_hf_to_vllm(key: str, *, allow_bf16_experts: bool = False) -> str:
    """Remap one HF PEFT Inkling2Loop LoRA tensor key to vLLM's checkpoint naming.

    Fails closed on vision/visual keys, quantized MoE expert keys (unless
    ``allow_bf16_experts=True``), and any unrecognized/unmapped module key.

    vLLM's model mapper subsequently maps ``model.llm.`` -> ``model.`` and packs
    ``wq_du``/``wr_du``/``gate_attn``/``attn_sink_proj``/``wk_dv``/``wv_dv``
    into ``qkvr``.
    """
    if _has_vision_component(key):
        raise ValueError(f"Refusing vision/visual LoRA key {key!r}: only language LoRA is allowed")
    if any(marker in key for marker in _EXPERT_KEY_MARKERS):
        if not allow_bf16_experts:
            raise ValueError(
                f"Refusing quantized MoE expert LoRA key {key!r}: quantized NVFP4/MXFP8 "
                "experts set supports_lora=False in vLLM (requires explicit BF16 MoE expert "
                "wrappers)."
            )
        if not any(marker in key for marker in _BF16_EXPERT_KEY_MARKERS):
            raise ValueError(f"Unsupported BF16 MoE expert LoRA key {key!r}")
        if HF_LANGUAGE_PREFIX in key:
            return key.replace(HF_LANGUAGE_PREFIX, VLLM_LANGUAGE_PREFIX)
        if key.startswith("model.language_model."):
            return "model.llm." + key.removeprefix("model.language_model.")
        if VLLM_LANGUAGE_PREFIX in key or key.startswith("model.llm."):
            return key
        raise ValueError(f"Unrecognized language prefix on BF16 expert LoRA key {key!r}")

    if HF_LANGUAGE_PREFIX in key:
        remapped = key.replace(HF_LANGUAGE_PREFIX, VLLM_LANGUAGE_PREFIX)
    elif key.startswith("model.language_model."):
        remapped = "model.llm." + key.removeprefix("model.language_model.")
    else:
        raise ValueError(
            f"Unmapped HF LoRA key {key!r}: missing expected language model prefix "
            f"{HF_LANGUAGE_PREFIX!r}"
        )

    for hf_sub, vllm_sub in HF_TO_VLLM_ATTN_PROJECTIONS:
        if hf_sub in remapped:
            return remapped.replace(hf_sub, vllm_sub)
    raise ValueError(
        f"Unmapped HF LoRA key {key!r}: module is not one of the 7 supported "
        "Inkling2Loop attention projections"
    )


def remap_lora_key_vllm_to_hf(key: str) -> str:
    """Inverse of ``remap_lora_key_hf_to_vllm`` for supported attention LoRA keys."""
    if _has_vision_component(key):
        raise ValueError(f"Refusing vision/visual LoRA key {key!r}")
    if VLLM_LANGUAGE_PREFIX in key:
        remapped = key.replace(VLLM_LANGUAGE_PREFIX, HF_LANGUAGE_PREFIX)
    elif key.startswith("model.llm."):
        remapped = "model.language_model." + key.removeprefix("model.llm.")
    else:
        raise ValueError(
            f"Unmapped vLLM LoRA key {key!r}: missing expected prefix {VLLM_LANGUAGE_PREFIX!r}"
        )
    for vllm_sub, hf_sub in VLLM_TO_HF_ATTN_PROJECTIONS:
        if vllm_sub in remapped:
            return remapped.replace(vllm_sub, hf_sub)
    raise ValueError(
        f"Unmapped vLLM LoRA key {key!r}: module is not one of the 7 supported "
        "Inkling2 attention projections"
    )


def infer_vllm_target_modules(remapped_keys: Sequence[str]) -> list[str]:
    """Extract sorted vLLM LoRA target module leaf names from remapped safetensor keys."""
    found: set[str] = set()
    for key in remapped_keys:
        for target in VLLM_SUPPORTED_ATTN_LORA_TARGETS:
            if f".attn.{target}." in key:
                found.add(target)
                break
        else:
            if ".mlp.experts.w13_weight." in key:
                found.add("w13_weight")
            elif ".mlp.experts.w2_weight." in key:
                found.add("w2_weight")
    ordered = [name for name in VLLM_SUPPORTED_ATTN_LORA_TARGETS if name in found]
    for extra in sorted(found - set(ordered)):
        ordered.append(extra)
    if not ordered:
        raise ValueError("No supported Inkling2 vLLM LoRA target modules found in adapter keys")
    return ordered


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def remap_adapter_dir_hf_to_vllm(
    hf_dir: str | Path,
    vllm_dir: str | Path,
    *,
    allow_bf16_experts: bool = False,
    overwrite: bool = False,
    load_tensors: Callable[[Path], Mapping[str, Any]] | None = None,
    save_tensors: Callable[[Mapping[str, Any], Path], None] | None = None,
) -> dict[str, Any]:
    """Atomically remap a saved HF PEFT adapter directory into a vLLM-servable adapter.

    Stages files into a private sibling directory and replaces ``vllm_dir`` atomically
    so a running vLLM server never observes a partially written safetensors file.
    """
    import shutil

    src = Path(hf_dir).resolve(strict=True)
    dst = Path(vllm_dir).absolute()
    src_weights = src / "adapter_model.safetensors"
    src_config = src / "adapter_config.json"
    if not src_weights.is_file() or not src_config.is_file():
        raise FileNotFoundError(
            f"HF adapter directory {src} must contain adapter_model.safetensors and "
            "adapter_config.json"
        )
    if dst.exists() and not overwrite:
        raise FileExistsError(f"vLLM adapter destination already exists: {dst}")

    if load_tensors is None or save_tensors is None:
        from safetensors.torch import load_file, save_file

        if load_tensors is None:
            load_tensors = lambda path: load_file(str(path))  # noqa: E731
        if save_tensors is None:
            save_tensors = lambda tensors, path: save_file(dict(tensors), str(path))  # noqa: E731

    raw_weights = load_tensors(src_weights)
    if not raw_weights:
        raise ValueError("HF adapter contains no tensors")
    remapped: dict[str, Any] = {}
    for key, tensor in raw_weights.items():
        new_key = remap_lora_key_hf_to_vllm(key, allow_bf16_experts=allow_bf16_experts)
        if new_key in remapped:
            raise ValueError(f"Duplicate remapped vLLM LoRA key: {new_key}")
        remapped[new_key] = tensor
    if len(remapped) != len(raw_weights):
        raise ValueError("Remapped tensor count disagrees with source adapter")

    target_modules = infer_vllm_target_modules(list(remapped.keys()))
    cfg = json.loads(src_config.read_text(encoding="utf-8"))
    vcfg = dict(cfg)
    vcfg["target_modules"] = target_modules

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{dst.name}.tmp-", dir=dst.parent))
    try:
        out_weights = tmp / "adapter_model.safetensors"
        out_config = tmp / "adapter_config.json"
        save_tensors(remapped, out_weights)
        out_config.write_text(
            json.dumps(vcfg, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        manifest = {
            "source_adapter_dir": str(src),
            "vllm_adapter_dir": str(dst),
            "source_weights_sha256": _file_sha256(src_weights),
            "vllm_weights_sha256": _file_sha256(out_weights),
            "tensor_count": len(remapped),
            "target_modules": target_modules,
            "allow_bf16_experts": allow_bf16_experts,
        }
        (tmp / "remap_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        if dst.exists():
            backup = Path(tempfile.mkdtemp(prefix=f".{dst.name}.old-", dir=dst.parent))
            backup.rmdir()
            dst.replace(backup)
            try:
                tmp.replace(dst)
            except BaseException:
                backup.replace(dst)
                raise
            shutil.rmtree(backup, ignore_errors=True)
        else:
            tmp.replace(dst)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
    return manifest


# ---------------------------------------------------------------------------
# Prompt token alignment verification
# ---------------------------------------------------------------------------


def verify_prompt_token_alignment(
    vllm_prompt_token_ids: Sequence[int],
    hf_prompt_token_ids: Sequence[int],
) -> None:
    """Fail closed if vLLM and HF tokenized prompts diverge by even one token.

    Specifically diagnoses the Inkling2 ``<|unused_200054|>`` seed-placeholder
    off-by-one bug when raw HF templates are passed verbatim to vLLM.
    """
    v_ids = list(vllm_prompt_token_ids)
    h_ids = list(hf_prompt_token_ids)
    if v_ids == h_ids:
        return
    v_img_pads = v_ids.count(INKLING_IMAGE_PAD_ID)
    h_img_pads = h_ids.count(INKLING_IMAGE_PAD_ID)
    if v_img_pads == h_img_pads + 1 and len(v_ids) == len(h_ids) + 1:
        raise VLLMRolloutError(
            f"Prompt token alignment failed: vLLM produced {v_img_pads} image pad tokens "
            f"(ID {INKLING_IMAGE_PAD_ID}) vs HF's {h_img_pads}. Remove the seed "
            f"{INKLING_IMAGE_PAD_TOKEN} token from raw vLLM prompts (use "
            "build_inkling_vllm_prompt or /v1/chat/completions with InklingRenderer)."
        )
    mismatch_idx = next(
        (i for i, (a, b) in enumerate(zip(v_ids, h_ids)) if a != b),
        min(len(v_ids), len(h_ids)),
    )
    lo = max(0, mismatch_idx - 2)
    hi = mismatch_idx + 6
    raise VLLMRolloutError(
        f"Prompt token alignment failed: len(vllm)={len(v_ids)} vs len(hf)={len(h_ids)}, "
        f"first mismatch at index {mismatch_idx} "
        f"(vllm[{lo}:{hi}]={v_ids[lo:hi]} vs hf[{lo}:{hi}]={h_ids[lo:hi]})"
    )


# ---------------------------------------------------------------------------
# Pure-stdlib .npy decoding & vLLM <-> CheckpointSafeR3 conversion
# ---------------------------------------------------------------------------

_NPY_MAGIC = b"\x93NUMPY"
_NPY_DTYPES: dict[str, tuple[str, int]] = {
    "|u1": ("B", 1),
    "<u1": ("B", 1),
    ">u1": ("B", 1),
    "u1": ("B", 1),
    "<u2": ("<H", 2),
    ">u2": (">H", 2),
    "<i2": ("<h", 2),
    ">i2": (">h", 2),
    "<i4": ("<i", 4),
    ">i4": (">i", 4),
    "<u4": ("<I", 4),
    ">u4": (">I", 4),
    "<i8": ("<q", 8),
    ">i8": (">q", 8),
}


def decode_npy_bytes(raw: bytes) -> tuple[tuple[int, ...], str, list[int]]:
    """Decode a C-contiguous integer ``.npy`` buffer without requiring NumPy.

    Returns ``(shape, descr, flat_values)`` and fails closed on truncated,
    Fortran-ordered, object, or unsupported dtypes.
    """
    if len(raw) < 10 or raw[:6] != _NPY_MAGIC:
        raise ValueError("Invalid .npy magic header")
    major, minor = raw[6], raw[7]
    if major == 1:
        header_len = struct.unpack("<H", raw[8:10])[0]
        offset = 10
    elif major in (2, 3):
        if len(raw) < 12:
            raise ValueError("Truncated .npy v2/v3 header")
        header_len = struct.unpack("<I", raw[8:12])[0]
        offset = 12
    else:
        raise ValueError(f"Unsupported .npy format version {major}.{minor}")
    if offset + header_len > len(raw):
        raise ValueError("Truncated .npy header payload")
    header_text = raw[offset : offset + header_len].decode("latin1").strip()
    try:
        header = ast.literal_eval(header_text)
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"Malformed .npy header dict: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError("Expected dict in .npy header")
    if header.get("fortran_order"):
        raise ValueError("Fortran-ordered .npy routed_experts arrays are unsupported")
    descr = str(header.get("descr", ""))
    if descr not in _NPY_DTYPES:
        raise ValueError(f"Unsupported .npy integer dtype for routed_experts: {descr!r}")
    shape = header.get("shape")
    if not isinstance(shape, tuple) or any(type(d) is not int or d < 0 for d in shape):
        raise ValueError(f"Invalid .npy shape: {shape!r}")
    fmt_unit, itemsize = _NPY_DTYPES[descr]
    count = math.prod(shape) if shape else 1
    payload = raw[offset + header_len :]
    if len(payload) != count * itemsize:
        raise ValueError(
            f"Truncated or oversized .npy data: expected {count * itemsize} bytes, got {len(payload)}"
        )
    if count == 0:
        return shape, descr, []
    endian = fmt_unit[0] if len(fmt_unit) == 2 else ""
    code = fmt_unit[-1]
    values = list(struct.unpack(f"{endian}{count}{code}", payload))
    return shape, descr, values


def encode_npy_bytes_u8(array_3d: Sequence[Sequence[Sequence[int]]]) -> bytes:
    """Encode a 3D ``uint8`` nested list into canonical C-contiguous ``.npy`` v1.0 bytes."""
    d0 = len(array_3d)
    d1 = len(array_3d[0]) if d0 else 0
    d2 = len(array_3d[0][0]) if (d0 and d1) else 0
    flat = bytearray()
    for row in array_3d:
        if len(row) != d1:
            raise ValueError("Ragged 3D array on axis 1")
        for visit in row:
            if len(visit) != d2:
                raise ValueError("Ragged 3D array on axis 2")
            for val in visit:
                if not 0 <= int(val) <= 255:
                    raise ValueError(f"uint8 value out of range: {val}")
                flat.append(int(val))
    header_dict = f"{{'descr': '|u1', 'fortran_order': False, 'shape': ({d0}, {d1}, {d2}), }}"
    preamble_len = 10
    pad = (64 - ((preamble_len + len(header_dict) + 1) % 64)) % 64
    header_bytes = (header_dict + (" " * pad) + "\n").encode("latin1")
    return (
        _NPY_MAGIC
        + bytes([1, 0])
        + struct.pack("<H", len(header_bytes))
        + header_bytes
        + bytes(flat)
    )


def encode_npy_bytes_u16(array_3d: Sequence[Sequence[Sequence[int]]]) -> bytes:
    """Encode a 3D little-endian ``uint16`` nested list into canonical ``.npy`` v1.0 bytes."""
    d0 = len(array_3d)
    d1 = len(array_3d[0]) if d0 else 0
    d2 = len(array_3d[0][0]) if (d0 and d1) else 0
    flat = bytearray()
    for row in array_3d:
        if len(row) != d1:
            raise ValueError("Ragged 3D array on axis 1")
        for visit in row:
            if len(visit) != d2:
                raise ValueError("Ragged 3D array on axis 2")
            for val in visit:
                ival = int(val)
                if not 0 <= ival <= 65535:
                    raise ValueError(f"uint16 value out of range: {val}")
                flat.extend(struct.pack("<H", ival))
    header_dict = f"{{'descr': '<u2', 'fortran_order': False, 'shape': ({d0}, {d1}, {d2}), }}"
    preamble_len = 10
    pad = (64 - ((preamble_len + len(header_dict) + 1) % 64)) % 64
    header_bytes = (header_dict + (" " * pad) + "\n").encode("latin1")
    return (
        _NPY_MAGIC
        + bytes([1, 0])
        + struct.pack("<H", len(header_bytes))
        + header_bytes
        + bytes(flat)
    )


def decode_routed_experts_b64(encoded: str) -> tuple[tuple[int, int, int], list[list[list[int]]]]:
    """Decode vLLM's base64-encoded ``.npy`` routed-experts payload to nested ints."""
    try:
        raw = base64.b64decode(encoded.encode("ascii"), validate=True)
    except Exception as exc:
        raise VLLMRolloutError(f"Invalid base64 routed_experts payload: {exc}") from exc
    shape, _descr, flat = decode_npy_bytes(raw)
    if len(shape) != 3:
        raise VLLMRolloutError(f"Expected 3D routed_experts array, got shape {shape}")
    t_len, n_visits, topk = shape
    nested: list[list[list[int]]] = []
    stride_t = n_visits * topk
    for t in range(t_len):
        base_t = t * stride_t
        visits: list[list[int]] = []
        for v in range(n_visits):
            start = base_t + v * topk
            visits.append(flat[start : start + topk])
        nested.append(visits)
    return (t_len, n_visits, topk), nested


def validate_routed_experts_shape(
    shape: tuple[int, ...],
    *,
    prompt_tokens: int,
    completion_tokens: int,
    prompt_start: int = 0,
    layout: MoERoutingLayout = INKLING2_MINI_LAYOUT,
    require_full_sequence: bool = True,
) -> None:
    """Verify exact ``(T_prompt + T_gen - 1 - prompt_start, V, topk)`` routed-experts shape."""
    if prompt_tokens <= 0 or completion_tokens <= 0:
        raise ValueError("prompt_tokens and completion_tokens must be positive")
    if prompt_start < 0:
        raise ValueError("prompt_start must be non-negative")
    if require_full_sequence and prompt_start != 0:
        raise VLLMRolloutError(
            f"Full-sequence R3 replay requires routed_experts_prompt_start=0, got {prompt_start}"
        )
    expected_t = prompt_tokens + completion_tokens - 1 - prompt_start
    expected = (expected_t, layout.num_layer_visits, layout.num_experts_per_tok)
    if tuple(shape) != expected:
        raise VLLMRolloutError(
            f"routed_experts shape mismatch: expected {expected} "
            f"(prompt={prompt_tokens}, completion={completion_tokens}, prompt_start={prompt_start}), "
            f"got {tuple(shape)}"
        )


def _routed_experts_to_nested(
    routed_experts: Any,
) -> tuple[tuple[int, int, int], list[list[list[int]]]]:
    if hasattr(routed_experts, "shape") and hasattr(routed_experts, "tolist"):
        shape = tuple(int(x) for x in routed_experts.shape)
        if len(shape) != 3:
            raise ValueError(f"Expected 3D routed_experts array, got shape {shape}")
        return (shape[0], shape[1], shape[2]), routed_experts.tolist()
    if isinstance(routed_experts, Sequence) and not isinstance(routed_experts, (str, bytes)):
        d0 = len(routed_experts)
        d1 = len(routed_experts[0]) if d0 else 0
        d2 = len(routed_experts[0][0]) if (d0 and d1) else 0
        return (d0, d1, d2), [[[int(e) for e in visit] for visit in row] for row in routed_experts]
    raise TypeError(f"Unsupported routed_experts container: {type(routed_experts).__name__}")


def vllm_routed_experts_to_r3_snapshot(
    routed_experts: Any,
    *,
    router_keys_by_layer: Sequence[int] | None = None,
    layout: MoERoutingLayout = INKLING2_MINI_LAYOUT,
    as_torch: bool = False,
) -> dict[tuple[int, int], Any]:
    """Convert vLLM flat-visit ``[T_fwd, V, topk]`` routed experts into a ``CheckpointSafeR3`` snapshot.

    Maps each flat vLLM visit index ``v`` belonging to an MoE layer to ``(router_key, pass_idx)``:
    - Looped MoE (e.g. 24 layers, core ``6..18`` looped 3x -> 48 visits)
    - Non-looped uniform MoE (e.g. 40 layers, ``num_passes=1``): ``v -> (key[v], 0)``
    - Hybrid dense+MoE (e.g. ``moe_layer_ids=tuple(range(3, 45))``): dense prefix
      indices ``0..2`` are skipped, and vLLM buffer indices ``3..44`` map bijectively onto
      ``router_keys_by_layer[0..41]``.

    Pass ``router_keys_by_layer`` (the ``layout.num_moe_layers`` module indices from
    ``CheckpointSafeR3.router_indices``) to match ``CheckpointSafeR3.records`` directly; if omitted,
    uses each MoE layer's physical ``layer_id``.
    """
    shape, nested = _routed_experts_to_nested(routed_experts)
    t_fwd, n_visits, topk = shape
    if n_visits != layout.num_layer_visits or topk != layout.num_experts_per_tok:
        raise ValueError(
            f"Expected routed_experts trailing dims ({layout.num_layer_visits}, "
            f"{layout.num_experts_per_tok}), got ({n_visits}, {topk})"
        )
    layer_to_pos = layout.moe_layer_index_map()
    expected_routers = layout.num_moe_layers
    if router_keys_by_layer is not None:
        if len(router_keys_by_layer) != expected_routers:
            raise ValueError(
                f"router_keys_by_layer must have length {expected_routers}, "
                f"got {len(router_keys_by_layer)}"
            )
        keys = [int(k) for k in router_keys_by_layer]
    else:
        keys = list(layout.effective_moe_layer_ids)

    torch_mod = None
    if as_torch:
        import torch as torch_mod

    snapshot: dict[tuple[int, int], Any] = {}
    for visit_id in range(n_visits):
        layer_id, pass_idx = layout.visit_to_layer_pass(visit_id)
        router_pos = layer_to_pos.get(layer_id)
        if router_pos is None:
            continue
        per_token = [nested[t][visit_id] for t in range(t_fwd)]
        for row in per_token:
            for expert_id in row:
                if not 0 <= expert_id < layout.num_experts:
                    raise ValueError(
                        f"Routed expert id {expert_id} out of range 0..{layout.num_experts - 1}"
                    )
        value: Any = (
            torch_mod.tensor(per_token, dtype=torch_mod.long)
            if torch_mod is not None
            else per_token
        )
        snapshot[(keys[router_pos], pass_idx)] = value
    return snapshot


def r3_snapshot_to_vllm_routed_experts(
    snapshot: Mapping[tuple[int, int], Any],
    *,
    router_keys_by_layer: Sequence[int] | None = None,
    layout: MoERoutingLayout = INKLING2_MINI_LAYOUT,
) -> list[list[list[int]]]:
    """Inverse of ``vllm_routed_experts_to_r3_snapshot`` -> ``[T_fwd][V][topk]``."""
    layer_to_pos = layout.moe_layer_index_map()
    expected_routers = layout.num_moe_layers
    keys = (
        [int(k) for k in router_keys_by_layer]
        if router_keys_by_layer is not None
        else list(layout.effective_moe_layer_ids)
    )
    if len(keys) != expected_routers:
        raise ValueError(f"Expected {expected_routers} router keys")
    per_visit: list[list[list[int]] | None] = []
    t_fwd: int | None = None
    for visit_id in range(layout.num_layer_visits):
        layer_id, pass_idx = layout.visit_to_layer_pass(visit_id)
        router_pos = layer_to_pos.get(layer_id)
        if router_pos is None:
            per_visit.append(None)
            continue
        entry = snapshot[(keys[router_pos], pass_idx)]
        rows = entry.tolist() if hasattr(entry, "tolist") else [[int(x) for x in r] for r in entry]
        if t_fwd is None:
            t_fwd = len(rows)
        elif len(rows) != t_fwd:
            raise ValueError("Inconsistent sequence lengths across R3 snapshot visits")
        per_visit.append(rows)
    if t_fwd is None:
        raise ValueError("R3 snapshot contained zero MoE visits")
    zero_row = [0] * layout.num_experts_per_tok
    return [
        [
            per_visit[visit_id][t] if per_visit[visit_id] is not None else list(zero_row)
            for visit_id in range(layout.num_layer_visits)
        ]
        for t in range(t_fwd)
    ]


# ---------------------------------------------------------------------------
# Sampling contract, cross-engine parity diagnostics, and TIS/MIS objective
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RolloutSamplingContract:
    """Explicit sampling + auxiliary-output contract between vLLM and the learner."""

    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    repetition_penalty: float = 1.0
    max_tokens: int = 6144
    stop_token_ids: tuple[int, ...] = (INKLING_EOS_TOKEN_ID,)
    logprobs_mode: str = "raw_logprobs"
    enable_return_routed_experts: bool = True
    routed_experts_prompt_start: int = 0
    skip_special_tokens: bool = False

    def is_neutral_sampler(self) -> bool:
        """True when sampling distribution equals unscaled, unfiltered model softmax."""
        return (
            self.temperature == 1.0
            and self.top_p == 1.0
            and self.top_k in (-1, 0)
            and self.repetition_penalty == 1.0
        )

    def validate(self, *, require_exact_behavior_logprobs: bool = True) -> None:
        if not math.isfinite(self.temperature) or not 0.0 <= self.temperature <= 2.0:
            raise ValueError("temperature must be finite and in [0.0, 2.0]")
        if not math.isfinite(self.top_p) or not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be finite and in (0.0, 1.0]")
        if self.top_k < -1:
            raise ValueError("top_k must be >= -1 (-1 or 0 disables top-k)")
        if not math.isfinite(self.repetition_penalty) or self.repetition_penalty <= 0.0:
            raise ValueError("repetition_penalty must be finite and positive")
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        if self.logprobs_mode not in ("raw_logprobs", "processed_logprobs"):
            raise ValueError(
                "logprobs_mode must be 'raw_logprobs' or 'processed_logprobs', "
                f"got {self.logprobs_mode!r}"
            )
        if self.skip_special_tokens:
            raise ValueError(
                "skip_special_tokens must be False so structured thinking and content "
                "delimiters are preserved"
            )
        if self.routed_experts_prompt_start < 0:
            raise ValueError("routed_experts_prompt_start must be >= 0")
        if (
            require_exact_behavior_logprobs
            and not self.is_neutral_sampler()
            and self.logprobs_mode != "processed_logprobs"
        ):
            raise ValueError(
                "Non-neutral sampling (temperature/top_p/top_k/repetition_penalty modified) "
                "requires vLLM --logprobs-mode processed_logprobs so returned logprobs match "
                "the actual behavior distribution; raw_logprobs is invalid as an IS denominator."
            )


@dataclass(frozen=True)
class OffPolicyCorrectionConfig:
    """Configuration for cross-engine quantized -> BF16/FP32 TIS/MIS correction & gating."""

    mode: str = "tis_clipped_pg"  # "strict_parity" | "tis_clipped_pg" | "mis_clipped_pg"
    tis_cap: float = 2.0
    max_mean_abs_logprob_diff: float = 0.25
    max_seq_abs_logprob_diff: float = 5.0
    max_k3_kl: float = 0.15
    max_clipped_fraction: float = 0.25
    strict_max_abs_error: float = 0.1
    strict_mean_abs_error: float = 0.01
    require_routed_experts: bool = True

    def __post_init__(self) -> None:
        if self.mode not in ("strict_parity", "tis_clipped_pg", "mis_clipped_pg"):
            raise ValueError(f"Unsupported off-policy correction mode: {self.mode!r}")
        if not math.isfinite(self.tis_cap) or self.tis_cap <= 1.0:
            raise ValueError("tis_cap must be finite and strictly greater than 1.0")
        for field_name in (
            "max_mean_abs_logprob_diff",
            "max_seq_abs_logprob_diff",
            "max_k3_kl",
            "strict_max_abs_error",
            "strict_mean_abs_error",
        ):
            val = getattr(self, field_name)
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{field_name} must be finite and positive")
        if (
            not math.isfinite(self.max_clipped_fraction)
            or not 0.0 < self.max_clipped_fraction <= 1.0
        ):
            raise ValueError("max_clipped_fraction must be finite and in (0, 1]")


def cross_engine_parity_diagnostics(
    behavior_logprobs: Sequence[float],
    learner_logprobs: Sequence[float],
    config: OffPolicyCorrectionConfig | None = None,
    *,
    mask: Sequence[int | float | bool] | None = None,
) -> dict[str, Any]:
    """Measure rollout-vs-learner log-probability divergence and enforce safety gates.

    ``behavior_logprobs`` are ``log pi_vllm(y_t | y_<t)`` and ``learner_logprobs`` are
    ``log pi_hf(y_t | y_<t)`` (BF16/FP32 with R3 replay). When ``mask`` is provided
    (e.g. multi-turn ``assistant_mask``), parity metrics and gates evaluate ONLY
    active (``mask == 1``) assistant tokens, ignoring environment-injected tool tokens.
    """
    cfg = config or OffPolicyCorrectionConfig()
    if not behavior_logprobs or len(behavior_logprobs) != len(learner_logprobs):
        raise ValueError("behavior_logprobs and learner_logprobs must be nonempty and equal length")
    b_all = [float(x) for x in behavior_logprobs]
    l_all = [float(x) for x in learner_logprobs]
    if any(not math.isfinite(x) for x in b_all) or any(not math.isfinite(x) for x in l_all):
        raise ValueError("behavior_logprobs and learner_logprobs must all be finite")

    if mask is not None:
        if len(mask) != len(b_all):
            raise ValueError("mask length must match behavior_logprobs and learner_logprobs")
        b_lps: list[float] = []
        l_lps: list[float] = []
        for b_val, l_val, m_raw in zip(b_all, l_all, mask, strict=True):
            m_val = 1.0 if m_raw is True else (0.0 if m_raw is False else float(m_raw))
            if not math.isfinite(m_val) or m_val not in (0.0, 1.0):
                raise ValueError("mask must contain only finite zero/one values")
            if m_val == 1.0:
                b_lps.append(b_val)
                l_lps.append(l_val)
        if not b_lps:
            raise ValueError("mask requires at least one active assistant token")
    else:
        b_lps = b_all
        l_lps = l_all

    diffs = [l_lp - b_lp for b_lp, l_lp in zip(b_lps, l_lps, strict=True)]
    abs_diffs = [abs(d) for d in diffs]
    sorted_abs = sorted(abs_diffs)
    p95_idx = min(len(sorted_abs) - 1, int(0.95 * (len(sorted_abs) - 1)))

    # Clamp exponent argument at 80 solely to avoid float overflow in diagnostics;
    # real overflow is caught below as a gate failure.
    rhos: list[float] = []
    overflowed = False
    for d in diffs:
        if d > 80.0:
            overflowed = True
            rhos.append(math.exp(80.0))
        else:
            rhos.append(math.exp(d))

    max_abs = max(abs_diffs)
    mean_abs = math.fsum(abs_diffs) / len(abs_diffs)
    k3_kl = math.fsum((r - 1.0) - d for r, d in zip(rhos, diffs, strict=True)) / len(diffs)
    if cfg.mode == "mis_clipped_pg":
        inv_cap = 1.0 / cfg.tis_cap
        clipped_count = sum(1 for r in rhos if r < inv_cap or r > cfg.tis_cap)
    else:
        clipped_count = sum(1 for r in rhos if r > cfg.tis_cap)
    clipped_frac = clipped_count / len(rhos)

    failures: list[str] = []
    if overflowed:
        failures.append("importance ratio exponent overflowed (> exp(80))")
    if cfg.mode == "strict_parity":
        if max_abs > cfg.strict_max_abs_error:
            failures.append(f"max_abs_diff {max_abs:.6f} > {cfg.strict_max_abs_error}")
        if mean_abs > cfg.strict_mean_abs_error:
            failures.append(f"mean_abs_diff {mean_abs:.6f} > {cfg.strict_mean_abs_error}")
    else:
        if max_abs > cfg.max_seq_abs_logprob_diff:
            failures.append(f"max_abs_diff {max_abs:.6f} > {cfg.max_seq_abs_logprob_diff}")
        if mean_abs > cfg.max_mean_abs_logprob_diff:
            failures.append(f"mean_abs_diff {mean_abs:.6f} > {cfg.max_mean_abs_logprob_diff}")
        if k3_kl > cfg.max_k3_kl:
            failures.append(f"k3_kl {k3_kl:.6f} > {cfg.max_k3_kl}")
        if clipped_frac > cfg.max_clipped_fraction:
            failures.append(f"tis_clipped_fraction {clipped_frac:.4f} > {cfg.max_clipped_fraction}")

    return {
        "mode": cfg.mode,
        "tokens": len(diffs),
        "max_abs_error": max_abs,
        "mean_abs_error": mean_abs,
        "p95_abs_error": sorted_abs[p95_idx],
        "rho_mean": math.fsum(rhos) / len(rhos),
        "rho_min": min(rhos),
        "rho_max": max(rhos),
        "k3_kl": k3_kl,
        "tis_cap": cfg.tis_cap,
        "tis_clipped_fraction": clipped_frac,
        "passed": not failures,
        "failure_reasons": failures,
    }


def tis_clipped_policy_loss_reference(
    new_logprobs: Sequence[Sequence[float]],
    learner_old_logprobs: Sequence[Sequence[float]],
    behavior_logprobs: Sequence[Sequence[float]],
    advantages: Sequence[float],
    masks: Sequence[Sequence[int | float | bool]],
    *,
    clip_epsilon: float = 0.2,
    tis_cap: float = 2.0,
    mode: str = "tis_clipped_pg",
) -> tuple[float, dict[str, float]]:
    """Pure-Python float64 reference implementation of TIS/MIS clipped policy loss.

    Matches ``tis_clipped_policy_loss`` identically and reduces to
    ``nlop.rl_lora.loss.clipped_policy_loss`` when
    ``behavior_logprobs == learner_old_logprobs``.
    """
    if not math.isfinite(clip_epsilon) or not 0.0 < clip_epsilon < 1.0:
        raise ValueError("clip_epsilon must be finite and between zero and one")
    if not math.isfinite(tis_cap) or tis_cap <= 1.0:
        raise ValueError("tis_cap must be finite and greater than one")
    if mode not in ("tis_clipped_pg", "mis_clipped_pg"):
        raise ValueError(f"Unsupported TIS loss mode: {mode!r}")

    n_seq = len(new_logprobs)
    if (
        n_seq == 0
        or len(learner_old_logprobs) != n_seq
        or len(behavior_logprobs) != n_seq
        or len(advantages) != n_seq
        or len(masks) != n_seq
    ):
        raise ValueError("All inputs must be nonempty with matching sequence count")

    inv_cap = 1.0 / tis_cap
    seq_losses: list[float] = []
    seq_unclipped: list[float] = []
    seq_ratios: list[float] = []
    seq_clips: list[float] = []
    seq_approx_kl: list[float] = []
    seq_tis_w: list[float] = []
    seq_tis_clip: list[float] = []
    seq_bl_kl: list[float] = []
    lengths: list[int] = []

    for i in range(n_seq):
        adv = float(advantages[i])
        if not math.isfinite(adv):
            raise ValueError("advantages must all be finite")
        row_new = list(new_logprobs[i])
        row_old = list(learner_old_logprobs[i])
        row_beh = list(behavior_logprobs[i])
        row_mask = list(masks[i])
        if not row_new or not (len(row_new) == len(row_old) == len(row_beh) == len(row_mask)):
            raise ValueError("Per-sequence token lengths must be nonempty and equal")
        active = 0
        s_loss = s_unclip = s_ratio = s_clip = s_akl = s_tw = s_tc = s_bkl = 0.0
        for new_lp, old_lp, beh_lp, m_raw in zip(row_new, row_old, row_beh, row_mask, strict=True):
            n_val, o_val, b_val = float(new_lp), float(old_lp), float(beh_lp)
            if not (math.isfinite(n_val) and math.isfinite(o_val) and math.isfinite(b_val)):
                raise ValueError("Log probabilities must be finite, including masked positions")
            m_val = 1.0 if m_raw is True else (0.0 if m_raw is False else float(m_raw))
            if not math.isfinite(m_val) or m_val not in (0.0, 1.0):
                raise ValueError("masks must contain only finite zero/one values")
            if m_val == 0.0:
                continue
            active += 1
            log_r = n_val - o_val
            log_rho = o_val - b_val
            try:
                r = math.exp(log_r)
                rho = math.exp(log_rho)
            except OverflowError as exc:
                raise ValueError(
                    "importance ratios overflowed; log probabilities are incompatible"
                ) from exc
            if not (math.isfinite(r) and math.isfinite(rho)):
                raise ValueError("importance ratios overflowed; log probabilities are incompatible")

            if mode == "tis_clipped_pg":
                w = min(rho, tis_cap)
                is_tis_clipped = 1.0 if rho > tis_cap else 0.0
            else:
                in_band = inv_cap <= rho <= tis_cap
                w = rho if in_band else 0.0
                is_tis_clipped = 0.0 if in_band else 1.0

            unclipped = r * adv
            clipped = min(max(r, 1.0 - clip_epsilon), 1.0 + clip_epsilon) * adv
            s_loss += w * min(unclipped, clipped)
            s_unclip += w * unclipped
            s_ratio += r
            s_clip += 1.0 if (r < 1.0 - clip_epsilon or r > 1.0 + clip_epsilon) else 0.0
            s_akl += (r - 1.0) - log_r
            s_tw += w
            s_tc += is_tis_clipped
            s_bkl += (rho - 1.0) - log_rho

        if active == 0:
            raise ValueError("each sequence requires at least one completion token")
        lengths.append(active)
        seq_losses.append(s_loss / active)
        seq_unclipped.append(s_unclip / active)
        seq_ratios.append(s_ratio / active)
        seq_clips.append(s_clip / active)
        seq_approx_kl.append(s_akl / active)
        seq_tis_w.append(s_tw / active)
        seq_tis_clip.append(s_tc / active)
        seq_bl_kl.append(s_bkl / active)

    loss = -(math.fsum(seq_losses) / n_seq)
    if not math.isfinite(loss):
        raise ValueError("policy loss is not finite")
    metrics = {
        "loss": loss,
        "unclipped_loss": -(math.fsum(seq_unclipped) / n_seq),
        "ratio_mean": math.fsum(seq_ratios) / n_seq,
        "clip_fraction": math.fsum(seq_clips) / n_seq,
        "approx_kl": math.fsum(seq_approx_kl) / n_seq,
        "tis_weight_mean": math.fsum(seq_tis_w) / n_seq,
        "tis_clipped_fraction": math.fsum(seq_tis_clip) / n_seq,
        "behavior_learner_kl": math.fsum(seq_bl_kl) / n_seq,
        "completion_tokens": float(sum(lengths)),
        "mean_sequence_tokens": float(sum(lengths)) / n_seq,
        "advantage_mean": math.fsum(float(a) for a in advantages) / n_seq,
        "sequences": float(n_seq),
    }
    return loss, metrics


def tis_clipped_policy_loss(
    new_logprobs: Any,
    learner_old_logprobs: Any,
    behavior_logprobs: Any,
    advantages: Any,
    masks: Any,
    *,
    clip_epsilon: float = 0.2,
    tis_cap: float = 2.0,
    mode: str = "tis_clipped_pg",
) -> tuple[Any, dict[str, float]]:
    """Differentiable sequence-mean TIS/MIS clipped policy surrogate (PyTorch).

    Computes detached cross-engine importance weights
    ``w_it = min(exp(learner_old_lp - behavior_lp), tis_cap)`` (TIS) or
    ``w_it = rho_it * 1[1/tis_cap <= rho_it <= tis_cap]`` (MIS), multiplied onto
    the PPO/GRPO clipped surrogate ``min(r_it * A_i, clip(r_it, 1-eps, 1+eps) * A_i)``
    where ``r_it = exp(new_lp - learner_old_lp)``.

    Gradients flow ONLY through ``new_logprobs``; ``learner_old_logprobs``,
    ``behavior_logprobs``, ``advantages``, and ``masks`` are strictly detached.
    """
    import torch

    if not math.isfinite(clip_epsilon) or not 0.0 < clip_epsilon < 1.0:
        raise ValueError("clip_epsilon must be finite and between zero and one")
    if not math.isfinite(tis_cap) or tis_cap <= 1.0:
        raise ValueError("tis_cap must be finite and greater than one")
    if mode not in ("tis_clipped_pg", "mis_clipped_pg"):
        raise ValueError(f"Unsupported TIS loss mode: {mode!r}")

    for name, tensor in (
        ("new_logprobs", new_logprobs),
        ("learner_old_logprobs", learner_old_logprobs),
        ("behavior_logprobs", behavior_logprobs),
    ):
        if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point():
            raise TypeError(f"{name} must be a floating-point tensor")
        if tensor.ndim != 2 or any(size == 0 for size in tensor.shape):
            raise ValueError(f"{name} must have a nonempty [sequences, tokens] shape")
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"{name} must be finite, including masked positions")

    if (
        learner_old_logprobs.shape != new_logprobs.shape
        or behavior_logprobs.shape != new_logprobs.shape
    ):
        raise ValueError("new, learner_old, and behavior log probability shapes must match")
    if not isinstance(masks, torch.Tensor) or masks.is_complex():
        raise TypeError("masks must be a real-valued or boolean tensor")
    if masks.shape != new_logprobs.shape:
        raise ValueError("mask shape must match log probabilities")
    if not bool(torch.isfinite(masks).all()) or not bool(((masks == 0) | (masks == 1)).all()):
        raise ValueError("masks must contain only finite zero/one values")

    dtype = (
        torch.float64
        if torch.float64
        in (new_logprobs.dtype, learner_old_logprobs.dtype, behavior_logprobs.dtype)
        else torch.float32
    )
    current = new_logprobs.to(dtype=dtype)
    previous = learner_old_logprobs.detach().to(device=current.device, dtype=dtype)
    behavior = behavior_logprobs.detach().to(device=current.device, dtype=dtype)
    weights = torch.as_tensor(advantages, device=current.device, dtype=dtype).detach()
    if weights.shape != (current.shape[0],):
        raise ValueError("advantages must have shape [sequences]")
    if not bool(torch.isfinite(weights).all()):
        raise ValueError("advantages must all be finite")
    mask = masks.detach().to(device=current.device, dtype=dtype)
    lengths = mask.sum(dim=1)
    if not bool((lengths > 0).all()):
        raise ValueError("each sequence requires at least one completion token")

    active = mask.bool()
    zeros = torch.zeros_like(current)
    log_ratio = torch.where(active, current - previous, zeros)
    log_rho = torch.where(active, previous - behavior, zeros)
    ratio = log_ratio.exp()
    rho = log_rho.exp()
    if not bool(torch.isfinite(ratio).all()) or not bool(torch.isfinite(rho).all()):
        raise ValueError("importance ratios overflowed; log probabilities are incompatible")

    if mode == "tis_clipped_pg":
        tis_weight = rho.clamp(max=tis_cap).detach()
        tis_clipped = (rho > tis_cap).to(dtype)
    else:
        inv_cap = 1.0 / tis_cap
        in_band = (rho >= inv_cap) & (rho <= tis_cap)
        tis_weight = torch.where(in_band, rho, zeros).detach()
        tis_clipped = (~in_band).to(dtype)

    unclipped = ratio * weights[:, None]
    clipped = ratio.clamp(1.0 - clip_epsilon, 1.0 + clip_epsilon) * weights[:, None]
    weighted_surrogate = tis_weight * torch.minimum(unclipped, clipped)

    def sequence_mean(values: Any) -> Any:
        return ((values * mask).sum(dim=1) / lengths).mean()

    loss = -sequence_mean(weighted_surrogate)
    if not bool(torch.isfinite(loss)):
        raise ValueError("policy loss is not finite")

    with torch.no_grad():
        metric_tensors = {
            "loss": loss,
            "unclipped_loss": -sequence_mean(tis_weight * unclipped),
            "ratio_mean": sequence_mean(ratio),
            "clip_fraction": sequence_mean(
                ((ratio < 1.0 - clip_epsilon) | (ratio > 1.0 + clip_epsilon)).to(dtype)
            ),
            "approx_kl": sequence_mean((ratio - 1.0) - log_ratio),
            "tis_weight_mean": sequence_mean(tis_weight),
            "tis_clipped_fraction": sequence_mean(tis_clipped),
            "behavior_learner_kl": sequence_mean((rho - 1.0) - log_rho),
            "completion_tokens": lengths.sum(),
            "mean_sequence_tokens": lengths.mean(),
            "advantage_mean": weights.mean(),
        }
        metrics = {key: float(value.detach().cpu()) for key, value in metric_tensors.items()}
        metrics["sequences"] = float(current.shape[0])
    return loss, metrics


# ---------------------------------------------------------------------------
# Rollout record & vLLM HTTP / Offline backends + LoRA hot-swap manager
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VLLMServerConfig:
    """Connection & protocol settings for a vLLM OpenAI-compatible rollout server."""

    base_url: str = "http://127.0.0.1:8000"
    base_model: str = "Inkling-2-Mini"
    api_key: str | None = None
    timeout_seconds: float = 600.0
    use_chat_completions: bool = True
    allow_non_loopback: bool = False
    model_family: str = "inkling2_loop"
    layout: MoERoutingLayout | None = None

    def __post_init__(self) -> None:
        family = get_model_family(self.model_family)
        object.__setattr__(self, "model_family", family.name)
        if self.layout is None:
            object.__setattr__(self, "layout", family.default_moe_layout or INKLING2_MINI_LAYOUT)
        parsed = urllib.parse.urlparse(self.base_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Invalid vLLM base_url: {self.base_url!r}")
        if not self.allow_non_loopback and not is_loopback_host(parsed.hostname):
            raise ValueError(
                f"Refusing non-loopback vLLM URL {self.base_url!r} without allow_non_loopback=True"
            )
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be finite and positive")
        if not self.base_model.strip():
            raise ValueError("base_model must be a nonempty string")

    @property
    def normalized_base_url(self) -> str:
        cleaned = self.base_url.strip().rstrip("/")
        if cleaned.endswith("/v1"):
            cleaned = cleaned[:-3].rstrip("/")
        return cleaned

    @property
    def family_adapter(self) -> ModelFamilyAdapter:
        return get_model_family(self.model_family)


@dataclass
class VLLMRolloutCandidate:
    """One sampled completion with exact token IDs, behavior logprobs, and R3 routing."""

    candidate_id: str
    policy_version: int
    model_name: str
    token_ids: list[int]
    old_logprobs: list[float]
    raw_text: str
    parsed_trace: ParsedThinkingTrace
    completion: str
    eos_observed: bool
    truncated: bool
    finish_reason: str | None
    stop_reason: int | str | None
    prompt_token_ids: list[int] | None
    routed_experts_b64: str | None = None
    routed_experts_shape: tuple[int, int, int] | None = None
    weight_versions: list[Any] | None = None
    logprobs_mode: str = "raw_logprobs"
    final_text: str | None = None
    code: str | None = None
    assistant_mask: list[int] | None = None

    def __post_init__(self) -> None:
        if self.final_text is None:
            self.final_text = self.parsed_trace.final_text
        if self.code is None:
            self.code = self.parsed_trace.code
        if self.assistant_mask is not None:
            if len(self.assistant_mask) != len(self.token_ids):
                raise ValueError("assistant_mask length must match token_ids length")
            if any(m not in (0, 1) for m in self.assistant_mask):
                raise ValueError("assistant_mask must contain only 0 or 1")

    @property
    def token_count(self) -> int:
        return len(self.token_ids)

    @property
    def completion_mask(self) -> list[int]:
        if self.assistant_mask is not None:
            return list(self.assistant_mask)
        return [1] * len(self.token_ids)

    def to_rl_candidate_dict(self) -> dict[str, Any]:
        """Convert into the schema consumed by ``nlop.rl_lora.train`` & ``transport``."""
        return {
            "candidate_id": self.candidate_id,
            "policy_version": self.policy_version,
            "model_name": self.model_name,
            "token_ids": list(self.token_ids),
            "token_count": self.token_count,
            "eos_observed": self.eos_observed,
            "truncated": self.truncated,
            "finish_reason": self.finish_reason,
            "stop_reason": self.stop_reason,
            "completion_mask": self.completion_mask,
            "old_logprobs": list(self.old_logprobs),
            "logprobs_mode": self.logprobs_mode,
            "raw_text": self.raw_text,
            "thinking_text": self.parsed_trace.thinking_text,
            "has_thinking": self.parsed_trace.has_thinking,
            "has_content_text": self.parsed_trace.has_content_text,
            "truncated_in_thinking": self.parsed_trace.truncated_in_thinking,
            "final_text": self.final_text,
            "completion": self.completion,
            "code": self.code,
            "routed_experts_shape": (
                list(self.routed_experts_shape) if self.routed_experts_shape is not None else None
            ),
            "weight_versions": self.weight_versions,
        }


HttpTransport = Callable[[str, str, dict[str, str], bytes | None, float], tuple[int, bytes]]


def _default_http_transport(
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
        raise VLLMRolloutError(f"vLLM HTTP transport error for {method} {url}: {exc}") from exc


def _validate_completion_tokens(
    tokens: list[int],
    stop_token_ids: Sequence[int],
    max_tokens: int,
    finish_reason: str | None,
) -> tuple[bool, bool]:
    if not tokens or len(tokens) > max_tokens:
        raise VLLMRolloutError(
            f"vLLM returned empty or over-budget completion: len={len(tokens)}, max={max_tokens}"
        )
    stop_set = set(stop_token_ids)
    stop_pos = next((idx for idx, tok in enumerate(tokens) if tok in stop_set), None)
    if stop_pos is not None and stop_pos != len(tokens) - 1:
        raise VLLMRolloutError(
            f"vLLM emitted tokens after stop/EOS token at index {stop_pos} of {len(tokens)}"
        )
    eos_observed = stop_pos is not None
    truncated = finish_reason == "length" or (not eos_observed and len(tokens) == max_tokens)
    if not eos_observed and not truncated and finish_reason != "stop":
        raise VLLMRolloutError(
            f"vLLM stopped early (len={len(tokens)} < max={max_tokens}) without EOS or stop reason "
            f"(finish_reason={finish_reason!r})"
        )
    return eos_observed, truncated


def _validate_logprobs(logprobs: list[float], expected_len: int) -> None:
    if len(logprobs) != expected_len:
        raise VLLMRolloutError(
            f"Behavior logprobs count ({len(logprobs)}) != completion token count ({expected_len})"
        )
    for idx, lp in enumerate(logprobs):
        if not math.isfinite(lp) or lp > 1e-5:
            raise VLLMRolloutError(f"Invalid logprob at token index {idx}: {lp!r}")


def _extract_chat_choice_logprobs(choice: Mapping[str, Any], token_count: int) -> list[float]:
    lp_obj = choice.get("logprobs")
    if not isinstance(lp_obj, Mapping) or not isinstance(lp_obj.get("content"), list):
        raise VLLMRolloutError("vLLM chat response omitted choice.logprobs.content")
    content = lp_obj["content"]
    out: list[float] = []
    for item in content:
        if not isinstance(item, Mapping) or item.get("logprob") is None:
            raise VLLMRolloutError("vLLM chat logprobs item is missing numeric logprob")
        out.append(float(item["logprob"]))
    _validate_logprobs(out, token_count)
    return out


def _extract_completion_choice_logprobs(choice: Mapping[str, Any], token_count: int) -> list[float]:
    lp_obj = choice.get("logprobs")
    if not isinstance(lp_obj, Mapping) or not isinstance(lp_obj.get("token_logprobs"), list):
        raise VLLMRolloutError("vLLM completion response omitted choice.logprobs.token_logprobs")
    raw = lp_obj["token_logprobs"]
    if any(item is None for item in raw):
        raise VLLMRolloutError("vLLM completion token_logprobs contains None")
    out = [float(item) for item in raw]
    _validate_logprobs(out, token_count)
    return out


def _check_single_weight_version(weight_versions: Any) -> None:
    if weight_versions is None:
        return
    if not isinstance(weight_versions, list):
        raise VLLMRolloutError(
            f"Unexpected weight_versions format: {type(weight_versions).__name__}"
        )
    unique = set()
    for span in weight_versions:
        if isinstance(span, Mapping):
            unique.add(span.get("weight_version"))
        elif hasattr(span, "weight_version"):
            unique.add(span.weight_version)
        else:
            unique.add(str(span))
    if len(unique) > 1:
        raise VLLMRolloutError(
            f"Candidate was generated across multiple weight versions ({sorted(map(str, unique))}); "
            "refusing mixed-policy trajectory in synchronous RL"
        )


class VLLMHttpRolloutBackend:
    """HTTP client for a running vLLM server with LoRA hot-swap & R3 capture."""

    def __init__(
        self,
        config: VLLMServerConfig,
        *,
        transport: HttpTransport | None = None,
    ) -> None:
        self.config = config
        self._transport = transport or _default_http_transport

    def _headers(self, json_body: bool = True) -> dict[str, str]:
        headers: dict[str, str] = {}
        if json_body:
            headers["Content-Type"] = "application/json"
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    def _request_json(
        self,
        method: str,
        path: str,
        payload: Mapping[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> Any:
        url = f"{self.config.normalized_base_url}{path}"
        body = json.dumps(payload, allow_nan=False).encode("utf-8") if payload is not None else None
        status, raw = self._transport(
            method,
            url,
            self._headers(json_body=payload is not None),
            body,
            self.config.timeout_seconds if timeout is None else timeout,
        )
        if status < 200 or status >= 300:
            snippet = raw.decode("utf-8", errors="replace")[:500]
            raise VLLMRolloutError(f"vLLM {method} {path} failed with HTTP {status}: {snippet}")
        if not raw.strip():
            return {}
        try:
            return json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            return {"message": raw.decode("utf-8", errors="replace")}

    def health(self) -> dict[str, Any]:
        """Check ``GET /health`` and list loaded models/adapters via ``GET /v1/models``."""
        url = f"{self.config.normalized_base_url}/health"
        status, raw = self._transport("GET", url, self._headers(json_body=False), None, 30.0)
        if status != 200:
            raise VLLMRolloutError(
                f"vLLM /health returned HTTP {status}: {raw.decode('utf-8', errors='replace')[:200]}"
            )
        models = self._request_json("GET", "/v1/models", timeout=30.0)
        model_ids = [
            item.get("id")
            for item in models.get("data", [])
            if isinstance(item, Mapping) and isinstance(item.get("id"), str)
        ]
        return {"healthy": True, "models": model_ids}

    def load_lora_adapter(
        self,
        lora_name: str,
        lora_path: str | Path,
        *,
        load_inplace: bool = False,
    ) -> dict[str, Any]:
        """Hot-load a vLLM-remapped LoRA adapter via ``POST /v1/load_lora_adapter``.

        Requires the vLLM server to be launched with ``VLLM_ALLOW_RUNTIME_LORA_UPDATING=True``
        and ``--enable-lora``.
        """
        if not lora_name.strip():
            raise ValueError("lora_name must be nonempty")
        return self._request_json(
            "POST",
            "/v1/load_lora_adapter",
            {
                "lora_name": lora_name,
                "lora_path": str(Path(lora_path)),
                "load_inplace": bool(load_inplace),
            },
            timeout=120.0,
        )

    def unload_lora_adapter(self, lora_name: str) -> dict[str, Any]:
        """Unload a superseded LoRA adapter via ``POST /v1/unload_lora_adapter``."""
        if not lora_name.strip():
            raise ValueError("lora_name must be nonempty")
        return self._request_json(
            "POST",
            "/v1/unload_lora_adapter",
            {"lora_name": lora_name},
            timeout=60.0,
        )

    def sample_group(
        self,
        *,
        task_id: str,
        prompt_text: str,
        group_size: int = 4,
        policy_version: int = 0,
        step: int = 0,
        adapter_name: str | None = None,
        image_bytes: bytes | None = None,
        images_bytes: Sequence[bytes] | None = None,
        image_mime: str = "image/png",
        reasoning_effort: str | float | int | None = "0.2",
        enable_thinking: bool | None = None,
        system_prompt: str | None = None,
        tool_declarations: Sequence[Mapping[str, Any]] | None = None,
        prefill_direct_text: bool = False,
        sampling: RolloutSamplingContract | None = None,
        expected_prompt_token_ids: Sequence[int] | None = None,
        seed: int | None = None,
        require_exact_behavior_logprobs: bool = True,
    ) -> list[VLLMRolloutCandidate]:
        """Sample a synchronized group of ``group_size`` completions from vLLM."""
        if group_size < 1:
            raise ValueError("group_size must be >= 1")
        if policy_version < 0 or step < 0:
            raise ValueError("policy_version and step must be non-negative")
        family = self.config.family_adapter
        if sampling is None:
            contract = RolloutSamplingContract(
                stop_token_ids=family.stop_token_ids,
                enable_return_routed_experts=family.is_moe,
            )
        else:
            contract = sampling
        contract.validate(require_exact_behavior_logprobs=require_exact_behavior_logprobs)
        model_name = adapter_name or self.config.base_model
        if family.is_inkling:
            effort_str = normalize_reasoning_effort(reasoning_effort)
            chat_template_kwargs: dict[str, Any] = {"reasoning_effort": effort_str}
        else:
            chat_template_kwargs = family.normalize_thinking_kwargs(
                reasoning_effort=reasoning_effort,
                enable_thinking=enable_thinking,
            )

        all_images: list[bytes] = []
        if images_bytes is not None:
            all_images = [bytes(img) for img in images_bytes]
        elif image_bytes is not None:
            all_images = [bytes(image_bytes)]

        if self.config.use_chat_completions:
            if prefill_direct_text:
                raise ValueError(
                    "prefill_direct_text=True requires use_chat_completions=False "
                    "(or assistant continuation); use raw /v1/completions for prefilled direct mode"
                )
            messages: list[dict[str, Any]] = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            content: list[dict[str, Any]] = []
            for img_b in all_images:
                b64_img = base64.b64encode(img_b).decode("ascii")
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{image_mime};base64,{b64_img}"},
                    }
                )
            content.append({"type": "text", "text": prompt_text})
            messages.append({"role": "user", "content": content})
            payload: dict[str, Any] = {
                "model": model_name,
                "messages": messages,
                "n": group_size,
                "temperature": contract.temperature,
                "top_p": contract.top_p,
                "top_k": contract.top_k,
                "repetition_penalty": contract.repetition_penalty,
                "max_tokens": contract.max_tokens,
                "stop_token_ids": list(contract.stop_token_ids),
                "skip_special_tokens": False,
                "logprobs": True,
                "top_logprobs": 0,
                "return_token_ids": True,
                "return_weight_versions": True,
                "routed_experts_prompt_start": contract.routed_experts_prompt_start,
            }
            if chat_template_kwargs:
                payload["chat_template_kwargs"] = chat_template_kwargs
            if tool_declarations:
                payload["tools"] = [dict(t) for t in tool_declarations]
            if seed is not None:
                payload["seed"] = int(seed)
            data = self._request_json("POST", "/v1/chat/completions", payload)
            prompt_token_ids = data.get("prompt_token_ids")
        else:
            if all_images:
                raise ValueError(
                    "Multimodal image inputs over HTTP require use_chat_completions=True "
                    "(OpenAI /v1/completions does not transport image bytes; use "
                    "VLLMOfflineRolloutBackend for raw-prompt multimodal generation)"
                )
            rendered = family.build_vllm_prompt(
                prompt_text,
                reasoning_effort=reasoning_effort,
                enable_thinking=enable_thinking,
                include_image=False,
                prefill_direct_text=prefill_direct_text,
                system_prompt=system_prompt,
                tool_declarations=tool_declarations,
            )
            payload = {
                "model": model_name,
                "prompt": rendered,
                "n": group_size,
                "temperature": contract.temperature,
                "top_p": contract.top_p,
                "top_k": contract.top_k,
                "repetition_penalty": contract.repetition_penalty,
                "max_tokens": contract.max_tokens,
                "stop_token_ids": list(contract.stop_token_ids),
                "skip_special_tokens": False,
                "logprobs": 0,
                "return_token_ids": True,
                "return_weight_versions": True,
                "routed_experts_prompt_start": contract.routed_experts_prompt_start,
            }
            if seed is not None:
                payload["seed"] = int(seed)
            data = self._request_json("POST", "/v1/completions", payload)
            choices_preview = data.get("choices") or []
            prompt_token_ids = (
                choices_preview[0].get("prompt_token_ids")
                if choices_preview and isinstance(choices_preview[0], Mapping)
                else data.get("prompt_token_ids")
            )

        choices = data.get("choices")
        if not isinstance(choices, list) or len(choices) != group_size:
            raise VLLMRolloutError(
                f"Expected {group_size} choices for task {task_id}, got "
                f"{len(choices) if isinstance(choices, list) else type(choices).__name__}"
            )
        if (
            prompt_token_ids is None
            or not isinstance(prompt_token_ids, list)
            or not prompt_token_ids
        ):
            raise VLLMRolloutError("vLLM response omitted prompt_token_ids (return_token_ids=True)")
        prompt_ids = [int(t) for t in prompt_token_ids]
        if expected_prompt_token_ids is not None:
            verify_prompt_token_alignment(prompt_ids, expected_prompt_token_ids)

        think_enabled = family.resolve_enable_thinking(
            reasoning_effort=reasoning_effort, enable_thinking=enable_thinking
        )
        assert self.config.layout is not None
        candidates: list[VLLMRolloutCandidate] = []
        for idx, choice in enumerate(choices):
            if not isinstance(choice, Mapping):
                raise VLLMRolloutError(f"Malformed choice at index {idx}")
            raw_token_ids = choice.get("token_ids")
            if not isinstance(raw_token_ids, list) or not raw_token_ids:
                raise VLLMRolloutError(f"Choice {idx} omitted token_ids")
            token_ids = [int(t) for t in raw_token_ids]
            finish_reason = choice.get("finish_reason")
            stop_reason = choice.get("stop_reason")
            eos_observed, truncated = _validate_completion_tokens(
                token_ids, contract.stop_token_ids, contract.max_tokens, finish_reason
            )
            if self.config.use_chat_completions:
                old_logprobs = _extract_chat_choice_logprobs(choice, len(token_ids))
                msg = choice.get("message") or {}
                raw_text = _reconstruct_chat_raw_text(
                    msg,
                    eos_observed=eos_observed,
                    finish_reason=finish_reason,
                    is_inkling=family.is_inkling,
                )
            else:
                old_logprobs = _extract_completion_choice_logprobs(choice, len(token_ids))
                raw_text = str(choice.get("text", ""))

            weight_versions = choice.get("weight_versions")
            _check_single_weight_version(weight_versions)

            routed_b64 = choice.get("routed_experts")
            routed_shape: tuple[int, int, int] | None = None
            if contract.enable_return_routed_experts:
                if not isinstance(routed_b64, str) or not routed_b64:
                    raise VLLMRolloutError(
                        f"Choice {idx} omitted routed_experts; launch vLLM with "
                        "--enable-return-routed-experts"
                    )
                routed_shape, _ = decode_routed_experts_b64(routed_b64)
                validate_routed_experts_shape(
                    routed_shape,
                    prompt_tokens=len(prompt_ids),
                    completion_tokens=len(token_ids),
                    prompt_start=contract.routed_experts_prompt_start,
                    layout=self.config.layout,
                    require_full_sequence=(contract.routed_experts_prompt_start == 0),
                )

            parsed = family.parse_thinking_trace(
                raw_text,
                enable_thinking=think_enabled,
                prefilled_text=prefill_direct_text,
                finish_reason=finish_reason,
            )
            candidates.append(
                VLLMRolloutCandidate(
                    candidate_id=f"step-{step:06d}-candidate-{idx:03d}",
                    policy_version=policy_version,
                    model_name=model_name,
                    token_ids=token_ids,
                    old_logprobs=old_logprobs,
                    raw_text=raw_text,
                    parsed_trace=parsed,
                    completion=parsed.final_text,
                    final_text=parsed.final_text,
                    code=parsed.code,
                    eos_observed=eos_observed,
                    truncated=truncated,
                    finish_reason=finish_reason,
                    stop_reason=stop_reason,
                    prompt_token_ids=prompt_ids,
                    routed_experts_b64=routed_b64 if isinstance(routed_b64, str) else None,
                    routed_experts_shape=routed_shape,
                    weight_versions=weight_versions,
                    logprobs_mode=contract.logprobs_mode,
                )
            )
        return candidates


def _strip_xml_think_tags(text: str) -> str:
    cleaned = text
    while True:
        prev = cleaned
        for marker in ("</think>", "<think>"):
            if marker in cleaned:
                cleaned = cleaned.replace(marker, "")
        if cleaned == prev:
            return cleaned


def _reconstruct_chat_raw_text(
    message: Mapping[str, Any],
    *,
    eos_observed: bool = False,
    finish_reason: str | None = None,
    is_inkling: bool = True,
) -> str:
    """Reconstruct family-framed text when vLLM's reasoning parser splits reasoning & content.

    Closing markers (``<|end_message|>``, ``<|content_model_end_sampling|>``, ``</think>``)
    are only appended when generation actually stopped cleanly, never on length truncation.
    """
    content = message.get("content") or ""
    reasoning = message.get("reasoning_content") or message.get("reasoning")
    if not is_inkling:
        safe_reasoning = _strip_xml_think_tags(reasoning) if isinstance(reasoning, str) else ""
        has_reasoning = bool(safe_reasoning)
        has_content = isinstance(content, str) and bool(content.strip())
        if has_reasoning:
            if has_content:
                return f"<think>{safe_reasoning}</think>{content}"
            return f"<think>{safe_reasoning}"
        return str(content)

    safe_reasoning = (
        strip_inkling_wire_markers(reasoning, extra_markers=("</think>", "<think>"))
        if isinstance(reasoning, str)
        else ""
    )
    has_reasoning = bool(safe_reasoning)
    if (
        not has_reasoning
        and isinstance(content, str)
        and (CONTENT_THINKING in content or CONTENT_TEXT in content)
    ):
        return content
    stopped_cleanly = (eos_observed or finish_reason == "stop") and finish_reason != "length"
    has_content = isinstance(content, str) and bool(content.strip())
    parts: list[str] = []
    if has_reasoning:
        if has_content or stopped_cleanly:
            parts.append(f"{MESSAGE_MODEL}{CONTENT_THINKING}{safe_reasoning}{END_MESSAGE}")
        else:
            parts.append(f"{MESSAGE_MODEL}{CONTENT_THINKING}{safe_reasoning}")
    if has_content:
        if stopped_cleanly:
            parts.append(f"{MESSAGE_MODEL}{CONTENT_TEXT}{content}{END_MESSAGE}")
        else:
            parts.append(f"{MESSAGE_MODEL}{CONTENT_TEXT}{content}")
    if parts:
        if stopped_cleanly:
            parts.append(CONTENT_MODEL_END_SAMPLING)
        return "".join(parts)
    return str(content)


class VLLMLoRASyncManager:
    """Versioned HF -> vLLM adapter remapper & live LoRA hot-swap coordinator.

    Stages every policy version into a distinct immutable directory
    ``<staging_root>/policy-vNNNNNN``, loads it into vLLM under a unique name,
    and unloads superseded adapters once ``max_retained`` is exceeded.
    """

    def __init__(
        self,
        backend: VLLMHttpRolloutBackend,
        staging_root: str | Path,
        *,
        name_prefix: str = "policy-v",
        max_retained: int = 2,
        allow_bf16_experts: bool = False,
        load_tensors: Callable[[Path], Mapping[str, Any]] | None = None,
        save_tensors: Callable[[Mapping[str, Any], Path], None] | None = None,
    ) -> None:
        if max_retained < 1:
            raise ValueError("max_retained must be >= 1")
        self.backend = backend
        self.staging_root = Path(staging_root)
        self.name_prefix = name_prefix
        self.max_retained = max_retained
        self.allow_bf16_experts = allow_bf16_experts
        self._load_tensors = load_tensors
        self._save_tensors = save_tensors
        self._loaded_names: list[str] = []
        self.active_adapter_name: str | None = None
        self.active_policy_version: int | None = None

    def sync_hf_adapter(self, hf_adapter_dir: str | Path, *, policy_version: int) -> dict[str, Any]:
        """Remap ``hf_adapter_dir`` and hot-load it into vLLM for ``policy_version``."""
        if policy_version < 0:
            raise ValueError("policy_version must be non-negative")
        adapter_name = f"{self.name_prefix}{policy_version:06d}"
        if adapter_name in self._loaded_names:
            raise ValueError(f"Adapter {adapter_name!r} is already loaded")
        vllm_dir = self.staging_root / adapter_name
        manifest = remap_adapter_dir_hf_to_vllm(
            hf_adapter_dir,
            vllm_dir,
            allow_bf16_experts=self.allow_bf16_experts,
            overwrite=False,
            load_tensors=self._load_tensors,
            save_tensors=self._save_tensors,
        )
        # Unload oldest adapter BEFORE loading if we are at capacity so vLLM's
        # max_loras slot limit is never exceeded.
        evicted: list[str] = []
        while len(self._loaded_names) >= self.max_retained:
            oldest = self._loaded_names[0]
            self.backend.unload_lora_adapter(oldest)
            self._loaded_names.pop(0)
            evicted.append(oldest)
        self.backend.load_lora_adapter(adapter_name, vllm_dir, load_inplace=False)
        self._loaded_names.append(adapter_name)
        self.active_adapter_name = adapter_name
        self.active_policy_version = policy_version
        return {
            **manifest,
            "adapter_name": adapter_name,
            "policy_version": policy_version,
            "evicted_adapters": evicted,
        }


def _extract_offline_output_logprobs(output: Any, token_ids: list[int]) -> list[float]:
    """Extract sampled-token logprobs from vLLM ``CompletionOutput.logprobs``.

    Handles both ``list[dict[int, Logprob]]`` and ``FlatLogprobs``.
    """
    lp_container = getattr(output, "logprobs", None)
    if lp_container is None:
        raise VLLMRolloutError("Offline vLLM CompletionOutput omitted logprobs")
    if len(lp_container) != len(token_ids):
        raise VLLMRolloutError(
            f"Offline logprobs length ({len(lp_container)}) != token count ({len(token_ids)})"
        )
    extracted: list[float] = []
    for step_idx, (tok, entry) in enumerate(zip(token_ids, lp_container, strict=True)):
        if isinstance(entry, Mapping):
            lp_obj = entry.get(tok)
            if lp_obj is None:
                raise VLLMRolloutError(
                    f"Sampled token {tok} missing from logprobs dict at step {step_idx}"
                )
            val = float(lp_obj.logprob if hasattr(lp_obj, "logprob") else lp_obj)
        elif hasattr(entry, "logprob"):
            val = float(entry.logprob)
        else:
            raise VLLMRolloutError(
                f"Unsupported offline logprob entry at step {step_idx}: {entry!r}"
            )
        extracted.append(val)
    _validate_logprobs(extracted, len(token_ids))
    return extracted


class VLLMOfflineRolloutBackend:
    """In-process ``vllm.LLM`` rollout adapter (single-GPU sleep/wake or dedicated engine)."""

    def __init__(
        self,
        llm: Any,
        *,
        model_family: str = "inkling2_loop",
        layout: MoERoutingLayout | None = None,
        lora_request_factory: Callable[[str, int, str], Any] | None = None,
        sampling_params_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.llm = llm
        self.family = get_model_family(model_family)
        self.layout = (
            layout
            if layout is not None
            else (self.family.default_moe_layout or INKLING2_MINI_LAYOUT)
        )
        self._lora_request_factory = lora_request_factory
        self._sampling_params_factory = sampling_params_factory

    def _make_sampling_params(
        self,
        contract: RolloutSamplingContract,
        *,
        group_size: int,
        seed: int | None,
    ) -> Any:
        factory = self._sampling_params_factory
        if factory is None:
            from vllm import SamplingParams

            factory = SamplingParams
        kwargs: dict[str, Any] = {
            "n": group_size,
            "temperature": contract.temperature,
            "top_p": contract.top_p,
            "top_k": contract.top_k,
            "repetition_penalty": contract.repetition_penalty,
            "max_tokens": contract.max_tokens,
            "stop_token_ids": list(contract.stop_token_ids),
            "skip_special_tokens": False,
            "logprobs": 0,
            "routed_experts_prompt_start": contract.routed_experts_prompt_start,
        }
        if seed is not None:
            kwargs["seed"] = int(seed)
        return factory(**kwargs)

    def _make_lora_request(
        self, adapter_name: str, policy_version: int, vllm_adapter_dir: Path
    ) -> Any:
        factory = self._lora_request_factory
        if factory is None:
            from vllm.lora.request import LoRARequest

            factory = LoRARequest
        # vLLM requires lora_int_id >= 1 and unique per adapter revision.
        return factory(adapter_name, policy_version + 1, str(vllm_adapter_dir))

    def sleep(self, level: int = 1) -> None:
        """Offload vLLM KV cache / weights to CPU during colocated HF backward."""
        if not hasattr(self.llm, "sleep"):
            raise VLLMRolloutError("vLLM engine does not expose sleep()")
        self.llm.sleep(level=level)

    def wake_up(self, tags: list[str] | None = None) -> None:
        """Restore vLLM weights / KV cache onto GPU before rollout."""
        if not hasattr(self.llm, "wake_up"):
            raise VLLMRolloutError("vLLM engine does not expose wake_up()")
        self.llm.wake_up(tags=tags)

    def sample_group(
        self,
        *,
        task_id: str,
        prompt_text: str,
        image: Any | None = None,
        group_size: int = 4,
        policy_version: int = 0,
        step: int = 0,
        vllm_adapter_dir: str | Path | None = None,
        adapter_name: str | None = None,
        reasoning_effort: str | float | int | None = "0.2",
        enable_thinking: bool | None = None,
        prefill_direct_text: bool = False,
        sampling: RolloutSamplingContract | None = None,
        expected_prompt_token_ids: Sequence[int] | None = None,
        seed: int | None = None,
        require_exact_behavior_logprobs: bool = True,
    ) -> tuple[list[VLLMRolloutCandidate], list[Any]]:
        """Generate a group via ``llm.generate`` and return ``(candidates, routed_experts_list)``."""
        contract = sampling or RolloutSamplingContract(
            stop_token_ids=self.family.stop_token_ids,
            enable_return_routed_experts=self.family.is_moe,
        )
        contract.validate(require_exact_behavior_logprobs=require_exact_behavior_logprobs)
        rendered = self.family.build_vllm_prompt(
            prompt_text,
            reasoning_effort=reasoning_effort,
            enable_thinking=enable_thinking,
            include_image=image is not None,
            prefill_direct_text=prefill_direct_text,
        )
        req: dict[str, Any] = {"prompt": rendered}
        if image is not None:
            req["multi_modal_data"] = {"image": image}
        sp = self._make_sampling_params(contract, group_size=group_size, seed=seed)
        lora_req = None
        model_label = "base"
        if vllm_adapter_dir is not None:
            model_label = adapter_name or f"policy-v{policy_version:06d}"
            lora_req = self._make_lora_request(model_label, policy_version, Path(vllm_adapter_dir))

        gen_kwargs: dict[str, Any] = {}
        if lora_req is not None:
            gen_kwargs["lora_request"] = lora_req
        outputs = self.llm.generate([req], sp, **gen_kwargs)
        if len(outputs) != 1:
            raise VLLMRolloutError(
                f"Expected 1 RequestOutput for task {task_id}, got {len(outputs)}"
            )
        req_out = outputs[0]
        prompt_ids = [int(t) for t in (req_out.prompt_token_ids or [])]
        if not prompt_ids:
            raise VLLMRolloutError("Offline vLLM RequestOutput omitted prompt_token_ids")
        if expected_prompt_token_ids is not None:
            verify_prompt_token_alignment(prompt_ids, expected_prompt_token_ids)
        if len(req_out.outputs) != group_size:
            raise VLLMRolloutError(
                f"Expected {group_size} CompletionOutputs, got {len(req_out.outputs)}"
            )

        candidates: list[VLLMRolloutCandidate] = []
        routed_list: list[Any] = []
        for idx, out in enumerate(req_out.outputs):
            token_ids = [int(t) for t in out.token_ids]
            eos_observed, truncated = _validate_completion_tokens(
                token_ids, contract.stop_token_ids, contract.max_tokens, out.finish_reason
            )
            old_logprobs = _extract_offline_output_logprobs(out, token_ids)
            _check_single_weight_version(getattr(out, "weight_versions", None))
            routed = getattr(out, "routed_experts", None)
            routed_shape: tuple[int, int, int] | None = None
            if contract.enable_return_routed_experts:
                if routed is None:
                    raise VLLMRolloutError(
                        f"Offline CompletionOutput {idx} omitted routed_experts; initialize LLM "
                        "with enable_return_routed_experts=True"
                    )
                routed_shape, _ = _routed_experts_to_nested(routed)
                validate_routed_experts_shape(
                    routed_shape,
                    prompt_tokens=len(prompt_ids),
                    completion_tokens=len(token_ids),
                    prompt_start=contract.routed_experts_prompt_start,
                    layout=self.layout,
                    require_full_sequence=(contract.routed_experts_prompt_start == 0),
                )
            routed_list.append(routed)
            think_enabled = self.family.resolve_enable_thinking(
                reasoning_effort=reasoning_effort, enable_thinking=enable_thinking
            )
            parsed = self.family.parse_thinking_trace(
                out.text,
                enable_thinking=think_enabled,
                prefilled_text=prefill_direct_text,
                finish_reason=out.finish_reason,
            )
            candidates.append(
                VLLMRolloutCandidate(
                    candidate_id=f"step-{step:06d}-candidate-{idx:03d}",
                    policy_version=policy_version,
                    model_name=model_label,
                    token_ids=token_ids,
                    old_logprobs=old_logprobs,
                    raw_text=out.text,
                    parsed_trace=parsed,
                    completion=parsed.final_text,
                    final_text=parsed.final_text,
                    code=parsed.code,
                    eos_observed=eos_observed,
                    truncated=truncated,
                    finish_reason=out.finish_reason,
                    stop_reason=getattr(out, "stop_reason", None),
                    prompt_token_ids=prompt_ids,
                    routed_experts_shape=routed_shape,
                    weight_versions=getattr(out, "weight_versions", None),
                    logprobs_mode=contract.logprobs_mode,
                )
            )
        return candidates, routed_list


def build_vllm_server_command(
    *,
    weights_path: str | Path,
    host: str = "127.0.0.1",
    port: int = 8000,
    max_model_len: int = 16384,
    gpu_memory_utilization: float = 0.75,
    max_lora_rank: int = 32,
    max_loras: int = 2,
    logprobs_mode: str = "processed_logprobs",
    enable_return_routed_experts: bool = True,
    tmpdir: str | Path | None = None,
    model_family: str | None = None,
    trust_remote_code: bool | None = None,
    limit_mm_images: int = 1,
) -> tuple[list[str], dict[str, str]]:
    """Return the canonical ``vllm serve`` command & env vars for online RL."""
    if logprobs_mode not in ("raw_logprobs", "processed_logprobs"):
        raise ValueError(f"Unsupported logprobs_mode: {logprobs_mode!r}")
    eff_trust_remote_code = resolve_trust_remote_code(
        trust_remote_code, family=model_family, weights_dir=weights_path
    )
    cmd = [
        "python3",
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        str(weights_path),
        "--host",
        host,
        "--port",
        str(port),
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--limit-mm-per-prompt",
        json.dumps({"image": int(limit_mm_images)}),
        "--enable-lora",
        "--max-lora-rank",
        str(max_lora_rank),
        "--max-loras",
        str(max_loras),
        "--logprobs-mode",
        logprobs_mode,
    ]
    if eff_trust_remote_code:
        cmd.append("--trust-remote-code")
    if enable_return_routed_experts:
        cmd.append("--enable-return-routed-experts")
    env = {
        "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    if tmpdir is not None:
        env["TMPDIR"] = str(tmpdir)
    if os.environ.get("VLLM_LOGGING_LEVEL"):
        env["VLLM_LOGGING_LEVEL"] = os.environ["VLLM_LOGGING_LEVEL"]
    return cmd, env
