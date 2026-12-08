"""Loopback-guarded HTTP client for ``VLLM_USE_RUST_FRONTEND=1 vllm serve``.

Designed for split-node Online Dr. GRPO on single-node multi-GPU topologies
(for example ``TP2 vLLM-rs + FSDP6`` for ``glm5_next`` and ``TP4 vLLM-nightly +
FSDP4 Packed`` for ``inkling2``):
  - Strict loopback guard (via ``is_loopback_host``, supporting ``127.0.0.1``,
    ``localhost``, ``::1``, ``[::1]``, ``127.0.0.2``, etc., unless explicitly
    overridden with ``allow_non_loopback=True``).
  - Concurrent ``ThreadPoolExecutor`` rollout pipelining across ``B`` tasks
    (``--max-num-seqs 8``).
  - Base64 data-URL multimodal image encoding, ``return_token_ids=True``,
    ``logprobs=True``, and optional ``return_routed_experts=True`` with
    ``uint16`` ``.npy`` decoding (>256 experts),
    ``validate_routed_experts_shape(..., layout=...)``, and exact
    ``verify_prompt_token_alignment``.
  - Family-dispatched thinking trace parsing that NEVER leaks truncated
    thinking or partial post-``</think>`` text into ``final_text``,
    ``completion``, or ``code``.
  - Runtime LoRA hot-reload (``/v1/load_lora_adapter``,
    ``/v1/unload_lora_adapter``) and ``probe_lora_hot_reload`` verification.
  - ``build_vllm_serve_command`` emitting family-specific ``vllm-rs`` flags and
    env vars (including the ``--kv-cache-dtype auto`` B200 SM100 guardrail for
    ``inkling2``, optional ``tmpdir``, and NEVER emitting ``--reasoning-parser``
    on RL servers).

Importing this module uses ONLY the Python standard library and stdlib-only
``nlop`` modules; ``torch``, ``transformers``, ``peft``, ``vllm``, ``numpy``,
``PIL``, ``safetensors``, and ``wandb`` are never imported.
"""

from __future__ import annotations

import ast
import base64
import binascii
import concurrent.futures
import errno
import hashlib
import http.client
import json
import math
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nlop.inkling import normalize_reasoning_effort as normalize_inkling_effort
from nlop.inkling import strip_inkling_wire_markers
from nlop.model_families import (
    ModelFamilyAdapter,
    get_model_family,
    normalize_qwen4_reasoning_effort,
    resolve_trust_remote_code,
)
from nlop.node_lora.glm5_patches import (
    GLM5_STOP_TOKEN_IDS,
    GLM5_VLLM_LORA_TARGET_MODULES,
    normalize_glm5_reasoning_effort,
)
from nlop.node_lora.inkling2_patches import (
    INKLING2_VLLM_ATTN5_TARGET_MODULES,
)
from nlop.rewards.protocol import is_loopback_host
from nlop.rl_lora.vllm_backend import (
    _NPY_DTYPES,
    _NPY_MAGIC,
    GLM5_FLASH_LAYOUT,
    MoERoutingLayout,
    VLLMRolloutError,
    decode_npy_bytes,
    encode_npy_bytes_u8,
    encode_npy_bytes_u16,
    validate_routed_experts_shape,
    verify_prompt_token_alignment,
)

HttpTransport = Callable[[str, str, dict[str, str], bytes | None, float], tuple[int, bytes]]

_MIME_BY_SUFFIX: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

_DEFAULT_COMPILATION_CONFIG: dict[str, Any] = {
    "mode": 0,
    "cudagraph_mode": "FULL_DECODE_ONLY",
    "cudagraph_capture_sizes": [1, 2, 4, 8],
}

# Verified against vLLM ``Qwen4ExpForConditionalGeneration.packed_modules_mapping``.
QWEN4_VLLM_PACKED_MODULES_MAPPING: dict[str, tuple[str, ...]] = {
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "gate_up_proj": ("gate_proj", "up_proj"),
    "qkv": ("qkv",),
    "in_proj_qkvz": ("in_proj_qkv", "in_proj_z"),
    "in_proj_ba": ("in_proj_b", "in_proj_a"),
    "kv_proj": ("key_proj", "value_proj"),
    "input_mix_weight_down_block_inject": (
        "input_mix_weight_down",
        "block_inject_weight",
        "_input_mix_padding",
    ),
}

QWEN4_VLLM_LORA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "index_qk_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_b",
    "in_proj_a",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

QWEN4_VLLM_VISION_LORA_TARGET_MODULES: tuple[str, ...] = (
    "linear_fc1",
    "linear_fc2",
    "qkv",
    "proj",
)

QWEN35_VLLM_LORA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_b",
    "in_proj_a",
    "out_proj",
)

QWEN35_VLLM_ALL_LINEAR_LORA_TARGET_MODULES: tuple[str, ...] = (
    *QWEN35_VLLM_LORA_TARGET_MODULES,
    "gate_proj",
    "up_proj",
    "down_proj",
)


def validate_qwen4_vllm_lora_targets(
    targets: Sequence[str],
    *,
    allow_vision_lora: bool = False,
    allow_indexer: bool = True,
) -> list[str]:
    """Validate Qwen4 LoRA target module leaf names against vLLM ``Qwen4Exp`` LoRA support."""
    allowed = set(QWEN4_VLLM_LORA_TARGET_MODULES)
    if not allow_indexer:
        allowed.discard("index_qk_proj")
    for unpacked in QWEN4_VLLM_PACKED_MODULES_MAPPING.values():
        for name in unpacked:
            if name not in ("qkv", "_input_mix_padding"):
                allowed.add(name)
    if allow_vision_lora:
        allowed.update(QWEN4_VLLM_VISION_LORA_TARGET_MODULES)

    cleaned: list[str] = []
    for raw in targets:
        leaf = str(raw).strip().rsplit(".", 1)[-1]
        if not leaf:
            continue
        if leaf not in allowed:
            raise ValueError(
                f"Unsupported Qwen4 vLLM LoRA target module {raw!r} (leaf {leaf!r}); "
                f"allowed={sorted(allowed)}"
            )
        if leaf not in cleaned:
            cleaned.append(leaf)
    if not cleaned:
        raise ValueError("Qwen4 vLLM LoRA targets cannot be empty")
    return cleaned


_RETRYABLE_ERRNOS = frozenset(
    {
        errno.EPIPE,
        errno.ECONNRESET,
        errno.ECONNREFUSED,
        errno.ECONNABORTED,
    }
)


def _is_retryable_transport_error(exc: BaseException) -> bool:
    """Return True for pre-response socket/keep-alive drops safe to retry on a fresh socket."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(
            cur,
            (
                BrokenPipeError,
                ConnectionResetError,
                ConnectionAbortedError,
                ConnectionRefusedError,
                http.client.RemoteDisconnected,
                http.client.BadStatusLine,
            ),
        ):
            return True
        if isinstance(cur, OSError) and getattr(cur, "errno", None) in _RETRYABLE_ERRNOS:
            return True
        reason = getattr(cur, "reason", None)
        if isinstance(reason, BaseException) and id(reason) not in seen:
            cur = reason
            continue
        cur = cur.__cause__ or cur.__context__
    return False


def _default_http_transport(
    method: str,
    url: str,
    headers: dict[str, str],
    body: bytes | None,
    timeout: float,
    *,
    max_retries: int = 3,
) -> tuple[int, bytes]:
    t0 = time.monotonic()
    eff_timeout = max(0.05, float(timeout))
    deadline = t0 + eff_timeout
    for attempt in range(max_retries + 1):
        rem_timeout = eff_timeout if attempt == 0 else max(0.05, deadline - time.monotonic())
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=rem_timeout) as resp:
                return int(resp.status), resp.read()
        except urllib.error.HTTPError as exc:
            payload = exc.read() if exc.fp is not None else b""
            return int(exc.code), payload
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as exc:
            if attempt < max_retries and _is_retryable_transport_error(exc):
                now = time.monotonic()
                if now < deadline:
                    backoff = min(0.05 * (2**attempt), max(0.0, deadline - now))
                    if backoff > 0.0:
                        time.sleep(backoff)
                    continue
            raise VLLMRolloutError(
                f"vLLM-rs HTTP transport error for {method} {url}: {exc}"
            ) from exc
    raise AssertionError("unreachable")


def _infer_image_mime(image_path: str | Path | None, default: str = "image/png") -> str:
    if image_path is None:
        return default
    return _MIME_BY_SUFFIX.get(Path(image_path).suffix.lower(), default)


def encode_image_data_url(
    *,
    image_bytes: bytes | None = None,
    image_path: str | Path | None = None,
    image_mime: str | None = None,
) -> str:
    """Encode an image into an OpenAI-compatible ``data:<mime>;base64,...`` URL."""
    if image_bytes is None:
        if image_path is None:
            raise ValueError("Provide image_bytes or image_path to encode_image_data_url")
        raw = Path(image_path).read_bytes()
        mime = image_mime or _infer_image_mime(image_path)
    else:
        raw = bytes(image_bytes)
        mime = image_mime or _infer_image_mime(image_path)
    if not raw:
        raise ValueError("Image payload cannot be empty")
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _parse_npy_header_fast(raw: bytes) -> tuple[tuple[int, ...], str, int]:
    """Parse ``.npy`` v1/v2/v3 header and validate exact byte length without unpacking elements."""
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
    payload_offset = offset + header_len
    if payload_offset > len(raw):
        raise ValueError("Truncated .npy header payload")
    header_text = raw[offset:payload_offset].decode("latin1").strip()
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
    _fmt_unit, itemsize = _NPY_DTYPES[descr]
    count = math.prod(shape) if shape else 1
    if len(raw) - payload_offset != count * itemsize:
        raise ValueError(
            f"Truncated or oversized .npy data: expected {count * itemsize} bytes, "
            f"got {len(raw) - payload_offset}"
        )
    return shape, descr, payload_offset


def decode_and_validate_routed_experts_npy_bytes(
    routed_payload: str,
    *,
    prompt_tokens: int,
    completion_tokens: int,
    prompt_start: int = 0,
    layout: MoERoutingLayout = GLM5_FLASH_LAYOUT,
) -> tuple[tuple[int, int, int], str, bytes]:
    """Fast C-level base64 + NumPy header/range validation returning raw ``.npy`` bytes.

    Decodes base64 once and validates shape, dtype (forbidding uint8 when ``num_experts > 256``),
    and ``0 <= id < num_experts`` in C via ``np.frombuffer`` with zero Python element loops.
    """
    if not isinstance(routed_payload, str) or not routed_payload:
        raise VLLMRolloutError("Missing or empty routed_experts base64 payload")
    try:
        raw = binascii.a2b_base64(routed_payload, strict_mode=(len(routed_payload) <= 65536))
    except Exception as exc:
        raise VLLMRolloutError(f"Invalid base64 routed_experts payload: {exc}") from exc

    try:
        shape, descr, payload_offset = _parse_npy_header_fast(raw)
    except ValueError as exc:
        raise VLLMRolloutError(f"Invalid routed_experts .npy payload: {exc}") from exc
    if len(shape) != 3:
        raise VLLMRolloutError(f"Expected 3D routed_experts .npy array, got shape {shape}")
    num_experts = layout.num_experts
    if num_experts > 256 and descr in ("|u1", "<u1", ">u1", "u1"):
        raise VLLMRolloutError(
            f"routed_experts .npy dtype {descr!r} (uint8) cannot represent "
            f"{num_experts} experts (>256); expected uint16 (<u2)"
        )
    validate_routed_experts_shape(
        shape,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        prompt_start=prompt_start,
        layout=layout,
        require_full_sequence=(prompt_start == 0),
    )

    import numpy as np

    arr = np.frombuffer(raw, dtype=np.dtype(descr), offset=payload_offset)
    if arr.size > 0:
        if np.issubdtype(arr.dtype, np.unsignedinteger):
            arr_max = int(arr.max())
            if arr_max >= num_experts:
                raise VLLMRolloutError(
                    f"routed_experts id {arr_max} out of range 0..{num_experts - 1}"
                )
        else:
            arr_min = int(arr.min())
            arr_max = int(arr.max())
            if arr_min < 0 or arr_max >= num_experts:
                bad_id = arr_min if arr_min < 0 else arr_max
                raise VLLMRolloutError(
                    f"routed_experts id {bad_id} out of range 0..{num_experts - 1}"
                )
    t_len, n_visits, topk = shape
    return (t_len, n_visits, topk), descr, raw


def decode_and_validate_routed_experts(
    routed_payload: Any,
    *,
    prompt_tokens: int,
    completion_tokens: int,
    prompt_start: int = 0,
    layout: MoERoutingLayout = GLM5_FLASH_LAYOUT,
) -> tuple[tuple[int, int, int], str, list[list[list[int]]]]:
    """Decode base64 ``.npy`` (or 3D list) routed_experts, enforce ``uint16`` for >256 experts & shape."""
    num_experts = layout.num_experts
    if isinstance(routed_payload, str):
        if not routed_payload:
            raise VLLMRolloutError("Missing or empty routed_experts base64 payload")
        try:
            raw = base64.b64decode(routed_payload.encode("ascii"), validate=True)
        except Exception as exc:
            raise VLLMRolloutError(f"Invalid base64 routed_experts payload: {exc}") from exc

        shape, descr, flat = decode_npy_bytes(raw)
        if len(shape) != 3:
            raise VLLMRolloutError(f"Expected 3D routed_experts .npy array, got shape {shape}")
        if num_experts > 256 and descr in ("|u1", "<u1", ">u1", "u1"):
            raise VLLMRolloutError(
                f"routed_experts .npy dtype {descr!r} (uint8) cannot represent "
                f"{num_experts} experts (>256); expected uint16 (<u2)"
            )
        validate_routed_experts_shape(
            shape,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            prompt_start=prompt_start,
            layout=layout,
            require_full_sequence=(prompt_start == 0),
        )
        t_len, n_visits, topk = shape
        nested: list[list[list[int]]] = []
        stride_t = n_visits * topk
        for t in range(t_len):
            base_t = t * stride_t
            visits: list[list[int]] = []
            for v in range(n_visits):
                start = base_t + v * topk
                row = flat[start : start + topk]
                for expert_id in row:
                    if not 0 <= expert_id < num_experts:
                        raise VLLMRolloutError(
                            f"routed_experts id {expert_id} out of range 0..{num_experts - 1}"
                        )
                visits.append(row)
            nested.append(visits)
        return (t_len, n_visits, topk), descr, nested

    if isinstance(routed_payload, list) and routed_payload:
        t_len = len(routed_payload)
        if not isinstance(routed_payload[0], list) or not routed_payload[0]:
            raise VLLMRolloutError("Expected 3D routed_experts list [T, V, topk]")
        n_visits = len(routed_payload[0])
        if not isinstance(routed_payload[0][0], list) or not routed_payload[0][0]:
            raise VLLMRolloutError("Expected 3D routed_experts list [T, V, topk]")
        topk = len(routed_payload[0][0])
        shape_3d = (t_len, n_visits, topk)
        validate_routed_experts_shape(
            shape_3d,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            prompt_start=prompt_start,
            layout=layout,
            require_full_sequence=(prompt_start == 0),
        )
        nested_list: list[list[list[int]]] = []
        for row_t in routed_payload:
            if not isinstance(row_t, list) or len(row_t) != n_visits:
                raise VLLMRolloutError("Ragged routed_experts list along layer/visit axis")
            visits_t: list[list[int]] = []
            for visit_row in row_t:
                if not isinstance(visit_row, list) or len(visit_row) != topk:
                    raise VLLMRolloutError("Ragged routed_experts list along top-k axis")
                int_row: list[int] = []
                for val in visit_row:
                    if isinstance(val, bool) or not isinstance(val, int):
                        raise VLLMRolloutError(f"Non-integer expert id in routed_experts: {val!r}")
                    if not 0 <= val < num_experts:
                        raise VLLMRolloutError(
                            f"routed_experts id {val} out of range 0..{num_experts - 1}"
                        )
                    int_row.append(val)
                visits_t.append(int_row)
            nested_list.append(visits_t)
        descr = "<u2" if num_experts > 256 else "|u1"
        return shape_3d, descr, nested_list

    raise VLLMRolloutError(
        "Missing or invalid routed_experts payload; expected base64 .npy string or 3D int list"
    )


def _default_served_model_name(family: ModelFamilyAdapter) -> str:
    if family.name == "glm5_next":
        return "GLM-5.3-Flash"
    if family.name == "inkling2":
        return "Inkling-2-Small"
    if family.name == "inkling2_loop":
        return "Inkling-2-Mini"
    if family.name == "qwen4_moe":
        return "Qwen4-35B-A3B"
    if family.name == "qwen3_5_moe":
        return "Qwen3.5-MoE"
    if family.name == "qwen3_5":
        return "Qwen3.5"
    return family.name


def _normalize_family_client_effort_and_kwargs(
    family: ModelFamilyAdapter,
    *,
    reasoning_effort: str | float | int | None,
    clear_thinking: bool,
) -> tuple[Any, dict[str, Any]]:
    if family.name == "glm5_next":
        effort = normalize_glm5_reasoning_effort(reasoning_effort)
        return effort, {
            "reasoning_effort": effort,
            "clear_thinking": bool(clear_thinking),
        }
    if family.name == "qwen4_moe":
        effort = normalize_qwen4_reasoning_effort(reasoning_effort)
        ctk: dict[str, Any] = {}
        if effort is not None:
            ctk["reasoning_effort"] = effort
        return effort, ctk
    if family.is_inkling:
        effort = normalize_inkling_effort(reasoning_effort)
        ctk = {}
        if effort is not None:
            ctk["reasoning_effort"] = effort
        return effort, ctk
    ctk = family.normalize_thinking_kwargs(reasoning_effort=reasoning_effort)
    return ctk.get("reasoning_effort", reasoning_effort), ctk


def _default_stop_token_ids(family: ModelFamilyAdapter) -> tuple[int, ...]:
    if family.name == "glm5_next":
        return GLM5_STOP_TOKEN_IDS
    return family.stop_token_ids


def build_vllm_serve_command(
    *,
    weights_path: str | Path,
    allowed_lora_path_prefixes: str | Path,
    model_family: str = "glm5_next",
    served_model_name: str | None = None,
    host: str = "127.0.0.1",
    port: int = 8000,
    tensor_parallel_size: int | None = None,
    max_model_len: int = 16384,
    max_num_seqs: int = 8,
    gpu_memory_utilization: float | None = None,
    kv_cache_dtype: str | None = None,
    tokenizer_mode: str | None = None,
    logprobs_mode: str = "processed_logprobs",
    enable_return_routed_experts: bool = True,
    max_lora_rank: int = 16,
    max_loras: int = 2,
    lora_target_modules: Sequence[str] | None = None,
    cudagraph_capture_sizes: Sequence[int] = (1, 2, 4, 8),
    tmpdir: str | Path | None = None,
    trust_remote_code: bool | None = None,
    allow_vision_lora: bool = False,
    engram_config: Mapping[str, Any] | str | None = None,
    limit_mm_images: int | None = None,
    enable_auto_tool_choice: bool = False,
    tool_call_parser: str | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Build the ``vllm-rs`` serve command and required env vars for RL.

    CRITICAL invariants:
      - Sets ``VLLM_USE_RUST_FRONTEND=1``, ``VLLM_ALLOW_RUNTIME_LORA_UPDATING=1``,
        ``VLLM_RUNTIME_LORA_ALLOWED_PATH_PREFIXES``, and sets ``TMPDIR`` when
        ``tmpdir`` is provided.
      - Uses ``--compilation-config`` with ``FULL_DECODE_ONLY`` and capture sizes ``[1,2,4,8]``.
      - Dispatches per family (never defaulting non-Inkling models to GLM-5 targets or FP8 KV):
        - ``glm5_next``: TP2, ``--tokenizer-mode glm5_next``, ``--kv-cache-dtype fp8``,
          and 13 GLM-5.3 ``--lora-target-modules`` leaf names.
        - ``inkling2`` / ``inkling2_loop``: TP4/TP1, ``--kv-cache-dtype auto`` (rejecting ``fp8``),
          and Inkling attention LoRA target leaf names.
        - ``qwen4_moe``: ``--trust-remote-code`` (default True), ``--kv-cache-dtype auto``
          (configurable, e.g. ``bfloat16`` or ``nvfp4``), Qwen4 ``SupportsLoRA`` target modules
          matching ``Qwen4ExpForConditionalGeneration.packed_modules_mapping`` (plus vision
          targets when ``allow_vision_lora=True``), optional ``--engram-config``.
        - ``qwen3_5`` / ``qwen3_5_moe``: ``--kv-cache-dtype auto`` and Qwen3.5 GDN+FA targets.
      - NEVER passes ``--reasoning-parser`` on RL servers so raw thinking tokens stay intact in
        ``message.content`` and align 1:1 with ``token_ids`` & ``logprobs``.
    """
    family = get_model_family(model_family)
    prefix_str = str(allowed_lora_path_prefixes).strip()
    if not prefix_str:
        raise ValueError("allowed_lora_path_prefixes must be a non-empty path prefix")
    if logprobs_mode not in ("processed_logprobs", "raw_logprobs"):
        raise ValueError(f"Unsupported logprobs_mode: {logprobs_mode!r}")

    eff_trust_remote_code = resolve_trust_remote_code(trust_remote_code, family=family)
    eff_served_name = (
        served_model_name if served_model_name is not None else _default_served_model_name(family)
    )
    if tensor_parallel_size is None:
        if family.name == "inkling2":
            eff_tp = 4
        elif family.name in ("inkling2_loop", "qwen3_5", "qwen3_5_moe"):
            eff_tp = 1
        else:
            eff_tp = 2
    else:
        eff_tp = int(tensor_parallel_size)
    if gpu_memory_utilization is None:
        eff_gpu_mem = 0.97 if family.name == "glm5_next" else 0.90
    else:
        eff_gpu_mem = float(gpu_memory_utilization)
    if kv_cache_dtype is None:
        eff_kv_cache = "fp8" if family.name == "glm5_next" else "auto"
    else:
        eff_kv_cache = str(kv_cache_dtype).strip()
    if family.is_inkling and eff_kv_cache.lower().startswith("fp8"):
        raise ValueError(
            f"Unsupported kv_cache_dtype={eff_kv_cache!r} for {family.name!r} on B200 SM100; "
            "use 'auto' or 'bfloat16' (fp8 raises ValueError at vLLM startup)"
        )
    if tokenizer_mode is None:
        eff_tok_mode: str | None = "glm5_next" if family.name == "glm5_next" else None
    else:
        eff_tok_mode = str(tokenizer_mode).strip() or None
    if lora_target_modules is None:
        if family.is_inkling:
            eff_lora_targets: Sequence[str] = INKLING2_VLLM_ATTN5_TARGET_MODULES
        elif family.name == "glm5_next":
            eff_lora_targets = GLM5_VLLM_LORA_TARGET_MODULES
        elif family.name == "qwen4_moe":
            eff_lora_targets = (
                (*QWEN4_VLLM_LORA_TARGET_MODULES, *QWEN4_VLLM_VISION_LORA_TARGET_MODULES)
                if allow_vision_lora
                else QWEN4_VLLM_LORA_TARGET_MODULES
            )
        else:
            eff_lora_targets = QWEN35_VLLM_LORA_TARGET_MODULES
    else:
        eff_lora_targets = lora_target_modules

    if eff_tp < 1:
        raise ValueError("tensor_parallel_size must be >= 1")
    if max_model_len < 128 or max_num_seqs < 1:
        raise ValueError("max_model_len must be >= 128 and max_num_seqs >= 1")
    if not (0.1 <= eff_gpu_mem <= 0.99):
        raise ValueError("gpu_memory_utilization must be in [0.1, 0.99]")
    if max_lora_rank < 1 or max_loras < 1:
        raise ValueError("max_lora_rank and max_loras must be >= 1")
    if limit_mm_images is not None and int(limit_mm_images) < 1:
        raise ValueError("limit_mm_images must be >= 1")
    eff_tool_call_parser: str | None = None
    if tool_call_parser is not None:
        eff_tool_call_parser = str(tool_call_parser).strip()
        if not eff_tool_call_parser:
            raise ValueError("tool_call_parser must be a non-empty string when provided")
    targets = [str(t).strip() for t in eff_lora_targets if str(t).strip()]
    if not targets:
        raise ValueError("lora_target_modules cannot be empty")

    compilation_cfg = {
        **_DEFAULT_COMPILATION_CONFIG,
        "cudagraph_capture_sizes": [int(x) for x in cudagraph_capture_sizes],
    }

    cmd = [
        "vllm",
        "serve",
        str(weights_path),
        "--served-model-name",
        str(eff_served_name),
        "--host",
        str(host),
        "--port",
        str(int(port)),
        "--tensor-parallel-size",
        str(eff_tp),
    ]
    if eff_trust_remote_code:
        cmd.append("--trust-remote-code")
    if eff_tok_mode is not None:
        cmd.extend(["--tokenizer-mode", eff_tok_mode])
    if limit_mm_images is not None:
        cmd.extend(["--limit-mm-per-prompt", json.dumps({"image": int(limit_mm_images)})])
    if engram_config is not None:
        engram_str = (
            engram_config
            if isinstance(engram_config, str)
            else json.dumps(dict(engram_config), separators=(",", ":"))
        )
        cmd.extend(["--engram-config", engram_str])
    cmd.extend(
        [
            "--kv-cache-dtype",
            eff_kv_cache,
            "--gpu-memory-utilization",
            str(eff_gpu_mem),
            "--max-model-len",
            str(int(max_model_len)),
            "--max-num-seqs",
            str(int(max_num_seqs)),
            "--compilation-config",
            json.dumps(compilation_cfg, separators=(",", ":")),
            "--logprobs-mode",
            str(logprobs_mode),
            "--enable-lora",
            "--max-lora-rank",
            str(int(max_lora_rank)),
            "--max-loras",
            str(int(max_loras)),
            "--lora-target-modules",
            *targets,
        ]
    )
    if enable_return_routed_experts and family.is_moe:
        cmd.append("--enable-return-routed-experts")
    if enable_auto_tool_choice:
        cmd.append("--enable-auto-tool-choice")
    if eff_tool_call_parser is not None:
        cmd.extend(["--tool-call-parser", eff_tool_call_parser])

    env = {
        "VLLM_USE_RUST_FRONTEND": "1",
        "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "1",
        "VLLM_RUNTIME_LORA_ALLOWED_PATH_PREFIXES": prefix_str,
    }
    if tmpdir is not None:
        env["TMPDIR"] = str(tmpdir)
    return cmd, env


@dataclass(frozen=True)
class VLLMRustClientConfig:
    """Connection and protocol configuration for a loopback ``vllm-rs`` RL rollout server."""

    base_url: str = "http://127.0.0.1:8000"
    base_model: str | None = None
    api_key: str | None = None
    timeout_seconds: float = 600.0
    allow_non_loopback: bool = False
    model_family: str = "glm5_next"
    layout: MoERoutingLayout | None = None
    max_concurrency: int = 2

    def __post_init__(self) -> None:
        family = get_model_family(self.model_family)
        resolved_base_model = (
            _default_served_model_name(family) if self.base_model is None else self.base_model
        )
        resolved_layout = (
            (family.default_moe_layout or GLM5_FLASH_LAYOUT) if self.layout is None else self.layout
        )
        object.__setattr__(self, "model_family", family.name)
        object.__setattr__(self, "base_model", resolved_base_model)
        object.__setattr__(self, "layout", resolved_layout)

        parsed = urllib.parse.urlparse(self.base_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(f"Invalid vLLM-rs base_url: {self.base_url!r}")
        if not self.allow_non_loopback and not is_loopback_host(parsed.hostname):
            raise ValueError(
                f"Refusing non-loopback vLLM-rs URL {self.base_url!r} without "
                "allow_non_loopback=True"
            )
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0.0:
            raise ValueError("timeout_seconds must be finite and positive")
        if not isinstance(resolved_base_model, str) or not resolved_base_model.strip():
            raise ValueError("base_model must be a nonempty string")
        if self.max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")

    @property
    def normalized_base_url(self) -> str:
        cleaned = self.base_url.strip().rstrip("/")
        if cleaned.endswith("/v1"):
            cleaned = cleaned[:-3].rstrip("/")
        return cleaned

    @property
    def family_adapter(self) -> ModelFamilyAdapter:
        return get_model_family(self.model_family)


def _extract_choice_logprobs(choice: Mapping[str, Any], token_count: int) -> list[float]:
    lp_obj = choice.get("logprobs")
    if not isinstance(lp_obj, Mapping):
        raise VLLMRolloutError("vLLM-rs choice omitted logprobs object")
    if isinstance(lp_obj.get("content"), list):
        items = lp_obj["content"]
        if len(items) != token_count:
            raise VLLMRolloutError(
                f"vLLM-rs logprobs.content length ({len(items)}) != token_ids length ({token_count})"
            )
        out: list[float] = []
        for idx, item in enumerate(items):
            if not isinstance(item, Mapping) or item.get("logprob") is None:
                raise VLLMRolloutError(f"vLLM-rs logprobs item {idx} missing numeric logprob")
            val = float(item["logprob"])
            if not math.isfinite(val) or val > 1e-5:
                raise VLLMRolloutError(f"Invalid vLLM-rs logprob at index {idx}: {val!r}")
            out.append(val)
        return out
    if isinstance(lp_obj.get("token_logprobs"), list):
        raw_lps = lp_obj["token_logprobs"]
        if len(raw_lps) != token_count:
            raise VLLMRolloutError(
                f"vLLM-rs logprobs.token_logprobs length ({len(raw_lps)}) != token_ids length ({token_count})"
            )
        out = []
        for idx, val_raw in enumerate(raw_lps):
            if val_raw is None:
                raise VLLMRolloutError(f"vLLM-rs token_logprobs[{idx}] is None")
            val = float(val_raw)
            if not math.isfinite(val) or val > 1e-5:
                raise VLLMRolloutError(f"Invalid vLLM-rs logprob at index {idx}: {val!r}")
            out.append(val)
        return out
    raise VLLMRolloutError("vLLM-rs choice omitted logprobs.content and logprobs.token_logprobs")


def _validate_choice_tokens(
    token_ids: list[int],
    stop_token_ids: Sequence[int],
    max_tokens: int,
    finish_reason: str | None,
) -> tuple[bool, bool]:
    if not token_ids or len(token_ids) > max_tokens:
        raise VLLMRolloutError(
            f"vLLM-rs returned empty or over-budget completion: len={len(token_ids)}, max={max_tokens}"
        )
    stop_set = set(stop_token_ids)
    stop_pos = next((idx for idx, tok in enumerate(token_ids) if tok in stop_set), None)
    if stop_pos is not None and stop_pos != len(token_ids) - 1:
        raise VLLMRolloutError(
            f"vLLM-rs emitted tokens after stop/EOS token at index {stop_pos} of {len(token_ids)}"
        )
    eos_observed = stop_pos is not None
    truncated = finish_reason == "length" or (not eos_observed and len(token_ids) == max_tokens)
    if not eos_observed and not truncated and finish_reason not in ("stop", "tool_calls"):
        raise VLLMRolloutError(
            f"vLLM-rs stopped early (len={len(token_ids)} < max={max_tokens}) without EOS or "
            f"stop reason (finish_reason={finish_reason!r})"
        )
    return eos_observed, truncated


def _strip_xml_think_markers(text: str) -> str:
    """Strip ``</think>`` and ``<think>`` to a fixed point so split tags cannot re-form."""
    cleaned = text
    while True:
        prev = cleaned
        for marker in ("</think>", "<think>"):
            if marker in cleaned:
                cleaned = cleaned.replace(marker, "")
        if cleaned == prev:
            return cleaned


def _reconstruct_tool_calls_xml(tool_calls: Any) -> str:
    if not isinstance(tool_calls, list) or not tool_calls:
        return ""
    blocks: list[str] = []
    for tc in tool_calls:
        if not isinstance(tc, Mapping):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        raw_args = fn.get("arguments")
        if isinstance(raw_args, str):
            try:
                args_obj: Any = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                args_obj = {"raw": raw_args}
        elif isinstance(raw_args, Mapping):
            args_obj = dict(raw_args)
        else:
            args_obj = {}
        payload = json.dumps({"name": name, "arguments": args_obj}, ensure_ascii=False)
        blocks.append(f"<tool_call>\n{payload}\n</tool_call>")
    return "\n".join(blocks)


def _extract_choice_raw_text(choice: Mapping[str, Any], *, is_inkling: bool = False) -> str:
    msg = choice.get("message")
    if not isinstance(msg, Mapping):
        if "text" in choice:
            text_val = choice.get("text")
            return "" if text_val is None else str(text_val)
        raise VLLMRolloutError("vLLM-rs chat choice missing message object")
    content = msg.get("content")
    reasoning = msg.get("reasoning_content") or msg.get("reasoning")
    tool_calls = msg.get("tool_calls")
    tc_block = "" if is_inkling else _reconstruct_tool_calls_xml(tool_calls)
    has_content = isinstance(content, str) and bool(content.strip())
    if isinstance(reasoning, str) and reasoning:
        # RL servers must NOT use --reasoning-parser, but if a reasoning field appears,
        # reconstruct cleanly without silently dropping the thinking segment or leaking
        # thinking prose if reasoning itself contains a literal closing marker.
        if is_inkling:
            safe_reasoning = strip_inkling_wire_markers(
                reasoning, extra_markers=("</think>", "<think>")
            )
            if safe_reasoning:
                if has_content:
                    return f"<|content_thinking|>{safe_reasoning}<|content_text|>{content}"
                return f"<|content_thinking|>{safe_reasoning}"
        else:
            safe_reasoning = _strip_xml_think_markers(reasoning)
            if safe_reasoning:
                if has_content:
                    base = f"<think>{safe_reasoning}</think>\n{content}"
                    if tc_block and "<tool_call>" not in base:
                        return f"{base}\n{tc_block}"
                    return base
                if tc_block:
                    return f"<think>{safe_reasoning}</think>\n{tc_block}"
                return f"<think>{safe_reasoning}"
    if content is None or (isinstance(content, str) and not content.strip()):
        return tc_block
    base = str(content)
    if tc_block and "<tool_call>" not in base:
        return f"{base}\n{tc_block}"
    return base


class VLLMRustClient:
    """Loopback-guarded HTTP client for ``vllm-rs`` rollout generation and runtime LoRA updates."""

    def __init__(
        self,
        config: VLLMRustClientConfig,
        *,
        transport: HttpTransport | None = None,
    ) -> None:
        self.config = config
        self._transport = transport or _default_http_transport

    def _headers(self, *, json_body: bool = True) -> dict[str, str]:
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
            raise VLLMRolloutError(f"vLLM-rs {method} {path} failed with HTTP {status}: {snippet}")
        if not raw.strip():
            return {}
        try:
            return json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            return {"message": raw.decode("utf-8", errors="replace")}

    def health(self) -> dict[str, Any]:
        """Verify ``GET /health`` (HTTP 200) and fetch loaded models via ``GET /v1/models``."""
        url = f"{self.config.normalized_base_url}/health"
        status, raw = self._transport("GET", url, self._headers(json_body=False), None, 30.0)
        if status != 200:
            snippet = raw.decode("utf-8", errors="replace")[:200]
            raise VLLMRolloutError(f"vLLM-rs /health returned HTTP {status}: {snippet}")
        models_doc = self._request_json("GET", "/v1/models", timeout=30.0)
        model_ids = [
            item["id"]
            for item in models_doc.get("data", [])
            if isinstance(item, Mapping) and isinstance(item.get("id"), str)
        ]
        return {"healthy": True, "models": model_ids}

    def wait_ready(self, *, timeout_s: float = 600.0, poll_interval: float = 2.0) -> dict[str, Any]:
        t0 = time.monotonic()
        last_err: Exception | None = None
        while time.monotonic() - t0 < timeout_s:
            try:
                return self.health()
            except Exception as exc:  # noqa: BLE001
                last_err = exc
            time.sleep(poll_interval)
        raise TimeoutError(
            f"vLLM-rs server at {self.config.base_url} not ready within {timeout_s}s: {last_err}"
        )

    def load_lora_adapter(
        self,
        lora_name: str,
        lora_path: str | Path,
        *,
        load_inplace: bool = False,
    ) -> dict[str, Any]:
        """Hot-load a verified vLLM-remapped LoRA adapter via ``POST /v1/load_lora_adapter``."""
        if not isinstance(lora_name, str) or not lora_name.strip():
            raise ValueError("lora_name must be a nonempty string")
        return self._request_json(
            "POST",
            "/v1/load_lora_adapter",
            {
                "lora_name": lora_name.strip(),
                "lora_path": str(Path(lora_path)),
                "load_inplace": bool(load_inplace),
            },
            timeout=120.0,
        )

    def unload_lora_adapter(self, lora_name: str) -> dict[str, Any]:
        """Unload a superseded LoRA adapter via ``POST /v1/unload_lora_adapter``."""
        if not isinstance(lora_name, str) or not lora_name.strip():
            raise ValueError("lora_name must be a nonempty string")
        return self._request_json(
            "POST",
            "/v1/unload_lora_adapter",
            {"lora_name": lora_name.strip()},
            timeout=60.0,
        )

    def _build_chat_messages(self, task: Mapping[str, Any]) -> list[dict[str, Any]]:
        if "messages" in task and task["messages"] is not None:
            return list(task["messages"])
        prompt_text = str(task.get("prompt_text") or task.get("prompt") or "")
        if not prompt_text:
            raise ValueError(f"Task {task.get('task_id')!r} requires non-empty prompt_text")
        messages: list[dict[str, Any]] = []
        sys_prompt = task.get("system_prompt")
        if isinstance(sys_prompt, str) and sys_prompt.strip():
            messages.append({"role": "system", "content": sys_prompt})
        content: list[dict[str, Any]] = []
        raw_image_paths = task.get("image_paths")
        raw_image_bytes_list = task.get("images_bytes")
        if isinstance(raw_image_bytes_list, Sequence) and not isinstance(
            raw_image_bytes_list, (str, bytes)
        ):
            for img_b in raw_image_bytes_list:
                data_url = encode_image_data_url(
                    image_bytes=img_b, image_mime=task.get("image_mime")
                )
                content.append({"type": "image_url", "image_url": {"url": data_url}})
        elif isinstance(raw_image_paths, Sequence) and not isinstance(
            raw_image_paths, (str, bytes)
        ):
            for img_p in raw_image_paths:
                if img_p is None or not str(img_p):
                    continue
                data_url = encode_image_data_url(
                    image_path=img_p, image_mime=task.get("image_mime")
                )
                content.append({"type": "image_url", "image_url": {"url": data_url}})
        else:
            image_bytes = task.get("image_bytes")
            image_path = task.get("image_path")
            if image_bytes is not None or image_path is not None:
                data_url = encode_image_data_url(
                    image_bytes=image_bytes,
                    image_path=image_path,
                    image_mime=task.get("image_mime"),
                )
                content.append({"type": "image_url", "image_url": {"url": data_url}})
        content.append({"type": "text", "text": prompt_text})
        messages.append({"role": "user", "content": content})
        return messages

    def generate_task(
        self,
        task: Mapping[str, Any],
        *,
        adapter_name: str | None = None,
        group_size: int = 4,
        policy_version: int = 0,
        step: int = 0,
        max_tokens: int = 6144,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = -1,
        reasoning_effort: str | float | int | None = "low",
        clear_thinking: bool = True,
        stop_token_ids: Sequence[int] | None = None,
        return_routed_experts: bool = True,
        routed_ipc_dir: str | Path | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Generate a group of ``group_size`` completions for one task."""
        if group_size < 1:
            raise ValueError("group_size must be >= 1")
        family = self.config.family_adapter
        _effort, chat_template_kwargs = _normalize_family_client_effort_and_kwargs(
            family, reasoning_effort=reasoning_effort, clear_thinking=clear_thinking
        )
        eff_stop_ids = (
            tuple(int(t) for t in stop_token_ids)
            if stop_token_ids is not None
            else _default_stop_token_ids(family)
        )
        task_id = str(task.get("task_id") or task.get("id") or "task")
        model_name = adapter_name or str(self.config.base_model)
        eff_max_tokens = int(task.get("max_tokens", max_tokens))
        use_raw_completions = (
            task.get("prompt_token_ids") is not None
            and task.get("messages") is None
            and not task.get("image_path")
            and not task.get("image_paths")
            and not task.get("image_bytes")
            and not task.get("images_bytes")
        )
        if use_raw_completions:
            payload: dict[str, Any] = {
                "model": model_name,
                "prompt": [int(t) for t in task["prompt_token_ids"]],
                "n": int(group_size),
                "temperature": float(temperature),
                "top_p": float(top_p),
                "top_k": int(top_k),
                "max_tokens": eff_max_tokens,
                "stop_token_ids": list(eff_stop_ids),
                "skip_special_tokens": False,
                "logprobs": 0,
                "return_token_ids": True,
            }
            if return_routed_experts:
                payload["return_routed_experts"] = True
                payload["routed_experts_prompt_start"] = 0
            if seed is not None:
                payload["seed"] = int(seed)
            endpoint = "/v1/completions"
        else:
            messages = self._build_chat_messages(task)
            payload = {
                "model": model_name,
                "messages": messages,
                "n": int(group_size),
                "temperature": float(temperature),
                "top_p": float(top_p),
                "top_k": int(top_k),
                "max_tokens": eff_max_tokens,
                "stop_token_ids": list(eff_stop_ids),
                "skip_special_tokens": False,
                "logprobs": True,
                "top_logprobs": 0,
                "return_token_ids": True,
            }
            if chat_template_kwargs:
                payload["chat_template_kwargs"] = chat_template_kwargs
            tools = task.get("tool_declarations") or task.get("tools")
            if tools:
                from nlop.model_families import canonicalize_qwen4_openai_tools

                canon_tools = canonicalize_qwen4_openai_tools(tools)
                if canon_tools:
                    payload["tools"] = canon_tools
            if return_routed_experts:
                payload["return_routed_experts"] = True
                payload["routed_experts_prompt_start"] = 0
            if seed is not None:
                payload["seed"] = int(seed)
            endpoint = "/v1/chat/completions"

        t0 = time.perf_counter()
        data = self._request_json("POST", endpoint, payload)
        elapsed = time.perf_counter() - t0

        choices = data.get("choices")
        if not isinstance(choices, list) or len(choices) != group_size:
            raise VLLMRolloutError(
                f"Expected {group_size} choices for task {task_id!r}, got "
                f"{len(choices) if isinstance(choices, list) else type(choices).__name__}"
            )

        prompt_token_ids = data.get("prompt_token_ids")
        if prompt_token_ids is None and choices and isinstance(choices[0], Mapping):
            prompt_token_ids = choices[0].get("prompt_token_ids")
        if not isinstance(prompt_token_ids, list) or not prompt_token_ids:
            raise VLLMRolloutError(
                "vLLM-rs response omitted prompt_token_ids (return_token_ids=True)"
            )
        prompt_ids = [int(t) for t in prompt_token_ids]

        expected_prompt_ids = task.get("expected_prompt_token_ids")
        if expected_prompt_ids is not None:
            verify_prompt_token_alignment(prompt_ids, expected_prompt_ids)

        default_prefilled_open = family.prefills_open_think_tag and family.resolve_enable_thinking(
            reasoning_effort=reasoning_effort
        )
        prefilled_open = bool(task.get("prefilled_open", default_prefilled_open))
        prefilled_text = bool(task.get("prefilled_text", False))
        ipc_root = Path(routed_ipc_dir) if routed_ipc_dir is not None else None
        if ipc_root is not None:
            ipc_root.mkdir(parents=True, exist_ok=True)

        assert self.config.layout is not None
        candidates: list[dict[str, Any]] = []
        total_completion_tokens = 0
        for idx, choice in enumerate(choices):
            if not isinstance(choice, Mapping):
                raise VLLMRolloutError(f"Malformed choice {idx} for task {task_id!r}")
            raw_token_ids = choice.get("token_ids")
            if not isinstance(raw_token_ids, list) or not raw_token_ids:
                raise VLLMRolloutError(f"Choice {idx} omitted token_ids")
            token_ids = [int(t) for t in raw_token_ids]
            total_completion_tokens += len(token_ids)
            finish_reason = choice.get("finish_reason")
            stop_reason = choice.get("stop_reason")

            eos_observed, truncated_by_len = _validate_choice_tokens(
                token_ids, eff_stop_ids, eff_max_tokens, finish_reason
            )
            old_logprobs = _extract_choice_logprobs(choice, len(token_ids))
            raw_text = _extract_choice_raw_text(choice, is_inkling=family.is_inkling)
            parsed = family.parse_thinking_trace(
                raw_text,
                prefilled_open=prefilled_open,
                prefilled_text=prefilled_text,
                finish_reason=finish_reason,
            )
            truncated = bool(truncated_by_len or parsed.truncated_in_thinking)
            clean_final = "" if truncated else parsed.final_text
            clean_code = "" if truncated else parsed.code

            routed_raw = choice.get("routed_experts")
            routed_b64: str | None = None
            routed_shape: tuple[int, int, int] | None = None
            routed_dtype: str | None = None
            routed_path: str | None = None
            if return_routed_experts:
                if isinstance(routed_raw, str) and ipc_root is not None:
                    routed_shape, routed_dtype, npy_bytes = (
                        decode_and_validate_routed_experts_npy_bytes(
                            routed_raw,
                            prompt_tokens=len(prompt_ids),
                            completion_tokens=len(token_ids),
                            prompt_start=0,
                            layout=self.config.layout,
                        )
                    )
                    routed_b64 = None
                else:
                    routed_shape, routed_dtype, nested_routed = decode_and_validate_routed_experts(
                        routed_raw,
                        prompt_tokens=len(prompt_ids),
                        completion_tokens=len(token_ids),
                        prompt_start=0,
                        layout=self.config.layout,
                    )
                    if isinstance(routed_raw, str):
                        npy_bytes = base64.b64decode(routed_raw.encode("ascii"))
                        routed_b64 = routed_raw
                    else:
                        npy_bytes = (
                            encode_npy_bytes_u16(nested_routed)
                            if self.config.layout.num_experts > 256
                            else encode_npy_bytes_u8(nested_routed)
                        )
                        routed_b64 = base64.b64encode(npy_bytes).decode("ascii")
                if ipc_root is not None:
                    safe_tid = "".join(
                        ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in task_id
                    ).strip("_")[:48]
                    tid_hash = hashlib.sha256(task_id.encode("utf-8")).hexdigest()[:8]
                    npy_path = ipc_root / f"step_{step:06d}_{safe_tid}_{tid_hash}_c{idx:03d}.npy"
                    npy_path.write_bytes(npy_bytes)
                    routed_path = str(npy_path)

            candidates.append(
                {
                    "candidate_id": f"step-{step:06d}-{task_id}-c{idx:03d}",
                    "policy_version": int(policy_version),
                    "model_name": model_name,
                    "token_ids": token_ids,
                    "token_count": len(token_ids),
                    "old_logprobs": old_logprobs,
                    "raw_text": raw_text,
                    "thinking_text": parsed.thinking_text,
                    "final_text": clean_final,
                    "completion": clean_final,
                    "code": clean_code,
                    "has_thinking": parsed.has_thinking,
                    "has_content_text": parsed.has_content_text,
                    "truncated_in_thinking": parsed.truncated_in_thinking,
                    "ended_cleanly": parsed.ended_cleanly and not truncated,
                    "eos_observed": eos_observed,
                    "truncated": truncated,
                    "finish_reason": finish_reason,
                    "stop_reason": stop_reason,
                    "routed_experts_b64": routed_b64
                    if (return_routed_experts and routed_path is None)
                    else None,
                    "routed_experts_path": routed_path,
                    "routed_experts_shape": list(routed_shape)
                    if routed_shape is not None
                    else None,
                    "routed_experts_dtype": routed_dtype,
                }
            )

        return {
            "task_id": task_id,
            "prompt_token_ids": prompt_ids,
            "candidates": candidates,
            "elapsed_seconds": elapsed,
            "completion_tokens": total_completion_tokens,
        }

    def generate_batch(
        self,
        tasks: Sequence[Mapping[str, Any]],
        *,
        adapter_name: str | None = None,
        group_size: int = 4,
        policy_version: int = 0,
        step: int = 0,
        max_tokens: int = 6144,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = -1,
        reasoning_effort: str | float | int | None = "low",
        clear_thinking: bool = True,
        stop_token_ids: Sequence[int] | None = None,
        return_routed_experts: bool = True,
        routed_ipc_dir: str | Path | None = None,
        max_concurrency: int | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Generate rollouts for ``B`` tasks concurrently via ``ThreadPoolExecutor``, preserving order."""
        if not tasks:
            raise ValueError("generate_batch requires at least one task")
        family = self.config.family_adapter
        effort, _ctk = _normalize_family_client_effort_and_kwargs(
            family, reasoning_effort=reasoning_effort, clear_thinking=clear_thinking
        )
        workers = min(
            len(tasks),
            max_concurrency if max_concurrency is not None else self.config.max_concurrency,
        )
        if workers < 1:
            raise ValueError("max_concurrency must be >= 1")

        t0 = time.perf_counter()

        def _run_one(item: tuple[int, Mapping[str, Any]]) -> dict[str, Any]:
            idx, task = item
            task_seed = None if seed is None else int(seed) + idx * 31
            return self.generate_task(
                task,
                adapter_name=adapter_name,
                group_size=group_size,
                policy_version=policy_version,
                step=step,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                reasoning_effort=effort,
                clear_thinking=clear_thinking,
                stop_token_ids=stop_token_ids,
                return_routed_experts=return_routed_experts,
                routed_ipc_dir=routed_ipc_dir,
                seed=task_seed,
            )

        if workers == 1 or len(tasks) == 1:
            results = [_run_one((i, t)) for i, t in enumerate(tasks)]
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(_run_one, enumerate(tasks)))

        elapsed = max(time.perf_counter() - t0, 1e-6)
        total_tokens = sum(int(r["completion_tokens"]) for r in results)
        return {
            "tasks": results,
            "elapsed_seconds": round(elapsed, 3),
            "total_completion_tokens": total_tokens,
            "throughput_tok_per_s": round(total_tokens / elapsed, 2),
        }

    def probe_lora_hot_reload(
        self,
        prompt_text: str,
        *,
        adapter_a: str,
        adapter_b: str,
        image_path: str | Path | None = None,
        image_bytes: bytes | None = None,
        reasoning_effort: str | float | int | None = "low",
        prefilled_open: bool | None = None,
        prefilled_text: bool = False,
        max_tokens: int = 16,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Verify LoRA hot-reload changes logprobs cleanly between ``adapter_a`` and ``adapter_b``."""
        family = self.config.family_adapter
        effort, _ctk = _normalize_family_client_effort_and_kwargs(
            family, reasoning_effort=reasoning_effort, clear_thinking=True
        )
        probe_task: dict[str, Any] = {
            "task_id": "hot-reload-probe",
            "prompt_text": prompt_text,
            "image_path": image_path,
            "image_bytes": image_bytes,
            "prefilled_open": (
                family.prefills_open_think_tag if prefilled_open is None else bool(prefilled_open)
            ),
            "prefilled_text": bool(prefilled_text),
        }
        res_a = self.generate_task(
            probe_task,
            adapter_name=adapter_a,
            group_size=1,
            max_tokens=max_tokens,
            temperature=0.0,
            top_p=1.0,
            top_k=-1,
            reasoning_effort=effort,
            return_routed_experts=False,
            seed=seed,
        )
        res_b = self.generate_task(
            probe_task,
            adapter_name=adapter_b,
            group_size=1,
            max_tokens=max_tokens,
            temperature=0.0,
            top_p=1.0,
            top_k=-1,
            reasoning_effort=effort,
            return_routed_experts=False,
            seed=seed,
        )
        cand_a = res_a["candidates"][0]
        cand_b = res_b["candidates"][0]
        toks_a = cand_a["token_ids"]
        toks_b = cand_b["token_ids"]
        lps_a = cand_a["old_logprobs"]
        lps_b = cand_b["old_logprobs"]

        common = min(len(toks_a), len(toks_b))
        first_div: int | None = next((i for i in range(common) if toks_a[i] != toks_b[i]), None)
        if first_div is None and len(toks_a) != len(toks_b):
            first_div = common
        shared_prefix = first_div if first_div is not None else common
        # Compare logprobs over identical shared-prefix tokens when non-empty;
        # if divergence occurs at index 0, compare top-1 position 0.
        lp_span = shared_prefix if shared_prefix > 0 else min(1, len(lps_a), len(lps_b))
        lp_span = min(lp_span, len(lps_a), len(lps_b))
        diffs = [abs(lps_a[i] - lps_b[i]) for i in range(lp_span)]
        max_abs = max(diffs) if diffs else 0.0
        mean_abs = (math.fsum(diffs) / len(diffs)) if diffs else 0.0
        tokens_differ = toks_a != toks_b
        logprobs_changed = bool(tokens_differ or max_abs > 1e-6)
        return {
            "adapter_a": adapter_a,
            "adapter_b": adapter_b,
            "tokens_differ": tokens_differ,
            "first_divergent_token_idx": first_div,
            "shared_prefix_tokens": shared_prefix,
            "compared_positions": lp_span,
            "max_abs": max_abs,
            "mean_abs": mean_abs,
            "logprobs_changed": logprobs_changed,
        }
