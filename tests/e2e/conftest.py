"""Shared offline CPU E2E test harness and fixtures for ``nonlocally/operator`` (``nlop``)."""

from __future__ import annotations

import base64
import contextlib
import json
import os
import re
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
import zlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_PATH = REPO_ROOT / "src"
VENV_PYTHON = Path(sys.executable)

REQUIRED_COMMIT_TRAILERS: tuple[str, ...] = (
    "Co-Authored-By: Claude <noreply@anthropic.com>",
    "Co-authored-by: Codex <codex@openai.com>",
    "Co-authored-by: Homi <322615700+Homi@users.noreply.github.com>",
)


# ---------------------------------------------------------------------------
# 1. Path & Python Environment Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def src_path() -> Path:
    return SRC_PATH


@pytest.fixture(scope="session")
def venv_python() -> Path:
    return VENV_PYTHON


def make_clean_python_env(
    extra_env: Mapping[str, str] | None = None,
    *,
    include_repo_root: bool = False,
) -> dict[str, str]:
    """Build an isolated environment dict with ``PYTHONNOUSERSITE=1`` and ``PYTHONPATH``."""
    env = dict(os.environ)
    py_path = f"{SRC_PATH}{os.pathsep}{REPO_ROOT}" if include_repo_root else str(SRC_PATH)
    env["PYTHONPATH"] = py_path
    env["PYTHONNOUSERSITE"] = "1"
    if extra_env:
        env.update(extra_env)
    return env


def exec_clean_python(
    code: str,
    *,
    cwd: Path | str | None = None,
    extra_env: Mapping[str, str] | None = None,
    isolated: bool = False,
    timeout: float = 15.0,
) -> subprocess.CompletedProcess[str]:
    """Execute ``code`` in a fresh Python subprocess.

    When ``isolated=True``, passes ``-I -S`` so ``.venv`` site-packages are stripped
    and prepends ``sys.path.insert(0, str(SRC_PATH))`` so ``nlop`` resolves purely
    from ``src/`` with zero third-party packages visible.
    """
    if isolated:
        script = f"import sys\nsys.path.insert(0, {str(SRC_PATH)!r})\n{code}"
        cmd = [sys.executable, "-I", "-S", "-c", script]
        env = dict(os.environ)
        if extra_env:
            env.update(extra_env)
    else:
        cmd = [sys.executable, "-c", code]
        env = make_clean_python_env(extra_env)
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


@pytest.fixture
def clean_python_env() -> dict[str, str]:
    return make_clean_python_env()


@pytest.fixture
def run_clean_python() -> Callable[..., subprocess.CompletedProcess[str]]:
    return exec_clean_python


# ---------------------------------------------------------------------------
# 2. Pure-Stdlib Binary Safetensors & HF Adapter Builders
# ---------------------------------------------------------------------------


def make_synthetic_safetensors_bytes(
    tensors: Mapping[str, tuple[str, Sequence[int], bytes]],
    metadata: Mapping[str, str] | None = None,
) -> bytes:
    """Pure-stdlib binary safetensors encoder (no ``torch`` or ``safetensors`` dep)."""
    header: dict[str, Any] = {}
    if metadata is not None:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    offset = 0
    chunks: list[bytes] = []
    for name in sorted(tensors):
        dtype, shape, data = tensors[name]
        header[name] = {
            "dtype": dtype,
            "shape": [int(dim) for dim in shape],
            "data_offsets": [offset, offset + len(data)],
        }
        offset += len(data)
        chunks.append(data)
    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad
    return struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(chunks)


def make_synthetic_hf_adapter_dir(
    dest_dir: Path | str,
    family: str = "inkling2_loop",
    *,
    include_vision_key: bool = False,
    minimized_targets: bool = False,
    attn7: bool = False,
    include_forget_gate: bool = True,
    target_modules_override: Sequence[str] | None = None,
    lora_rank: int = 4,
    lora_alpha: int = 8,
    dtype: str = "F32",
    seed_offset: float = 0.0,
) -> Path:
    """Create a valid synthetic PEFT HF adapter directory in pure stdlib."""
    root = Path(dest_dir)
    root.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, tuple[str, list[int], bytes]] = {}

    if dtype == "F32":
        elem_fmt = "<4f"
    elif dtype == "BF16":
        elem_fmt = None
    else:
        raise ValueError(f"Unsupported synthetic adapter dtype: {dtype!r}")

    def _vec4(val: float) -> bytes:
        vals = (val, 0.5, -0.25, 1.0)
        if dtype == "F32":
            assert elem_fmt is not None
            return struct.pack(elem_fmt, *vals)
        out = bytearray()
        for fval in vals:
            bits = struct.unpack("<I", struct.pack("<f", fval))[0]
            out.extend(struct.pack("<H", (bits >> 16) & 0xFFFF))
        return bytes(out)

    if family == "inkling2_loop":
        projs = [
            "self_attn.q_proj.linear",
            "self_attn.k_proj.linear",
            "self_attn.v_proj.linear",
            "self_attn.o_proj.linear",
            "self_attn.o_proj.gate_proj",
        ]
        default_targets = (
            [
                "q_proj.linear",
                "k_proj.linear",
                "v_proj.linear",
                "o_proj.linear",
                "gate_proj",
            ]
            if minimized_targets
            else [
                "model.language_model.layers.0.self_attn.q_proj.linear",
                "model.language_model.layers.0.self_attn.k_proj.linear",
                "model.language_model.layers.0.self_attn.v_proj.linear",
                "model.language_model.layers.0.self_attn.o_proj.linear",
                "model.language_model.layers.0.self_attn.o_proj.gate_proj",
            ]
        )
        prefix = "model.language_model.layers.0"
    elif family == "inkling2":
        projs = [
            "self_attn.wq_du",
            "self_attn.wk_dv",
            "self_attn.wv_dv",
            "self_attn.wo_ud",
            "self_attn.gate_attn",
        ]
        if attn7:
            projs.extend(["self_attn.wr_du", "self_attn.attn_sink_proj"])
        default_targets = [p.split(".")[-1] for p in projs]
        prefix = "model.language_model.layers.0"
    elif family in ("qwen3_5", "qwen3_5_moe"):
        projs = [
            "linear_attn.in_proj_qkv",
            "linear_attn.out_proj",
            "self_attn.q_proj",
            "self_attn.o_proj",
        ]
        default_targets = ["in_proj_qkv", "out_proj", "q_proj", "o_proj"]
        prefix = "model.language_model.layers.0"
    elif family == "glm5_next":
        projs = [
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.b_proj",
            "self_attn.g_a_proj",
            "self_attn.g_b_proj",
            "self_attn.o_proj",
            "self_attn.q_a_proj",
            "self_attn.q_b_proj",
            "self_attn.kv_a_proj_with_mqa",
            "self_attn.kv_b_proj",
        ]
        if include_forget_gate:
            projs.extend(
                [
                    "self_attn.forget_gate.f_a_proj",
                    "self_attn.forget_gate.f_b_proj",
                ]
            )
        else:
            projs.extend(["self_attn.f_a_proj", "self_attn.f_b_proj"])
        default_targets = [
            "q_proj",
            "k_proj",
            "v_proj",
            "b_proj",
            "f_a_proj",
            "f_b_proj",
            "g_a_proj",
            "g_b_proj",
            "o_proj",
            "q_a_proj",
            "q_b_proj",
            "kv_a_proj_with_mqa",
            "kv_b_proj",
        ]
        prefix = "model.language_model.layers.0"
    else:
        raise ValueError(f"Unsupported family for synthetic adapter: {family!r}")

    full_mods = [f"{prefix}.{p}" for p in projs]
    if include_vision_key:
        full_mods.append("model.visual.blocks.0.self_attn.q_proj")

    for idx, mod in enumerate(full_mods):
        for mat in ("lora_A", "lora_B"):
            key = f"base_model.model.{mod}.{mat}.weight"
            tensors[key] = (dtype, [2, 2], _vec4(float(idx) + seed_offset))

    (root / "adapter_model.safetensors").write_bytes(
        make_synthetic_safetensors_bytes(tensors, metadata={"format": "pt"})
    )
    cfg = {
        "peft_type": "LORA",
        "r": int(lora_rank),
        "lora_alpha": int(lora_alpha),
        "lora_dropout": 0.0,
        "target_modules": (
            list(target_modules_override)
            if target_modules_override is not None
            else default_targets
        ),
        "task_type": "CAUSAL_LM",
    }
    (root / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return root


@pytest.fixture
def synthetic_safetensors_bytes() -> Callable[..., bytes]:
    return make_synthetic_safetensors_bytes


@pytest.fixture
def synthetic_hf_adapter_dir() -> Callable[..., Path]:
    return make_synthetic_hf_adapter_dir


# ---------------------------------------------------------------------------
# 3. FakeChatProcessor & Pure-Stdlib Dummy PNG + JSONL Dataset Helpers
# ---------------------------------------------------------------------------


class FakeChatProcessor:
    """Minimal stdlib chat template processor covering Inkling, Qwen3.5, and GLM-5."""

    def __init__(self, family: str = "qwen3_5", *, strict_effort: bool = False) -> None:
        self.family = family
        self.strict_effort = strict_effort
        if family in ("qwen3_5", "qwen3_5_moe"):
            self.chat_template = (
                "{% if enable_thinking %}<think>{% endif %}"
                "{% if preserve_thinking %}{% endif %}"
                "{% if reasoning_effort %}{% endif %}"
            )
            self.tokenizer = SimpleNamespace(eos_token="<|im_end|>")
        elif family == "glm5_next":
            self.chat_template = (
                "{% if enable_thinking %}<think>{% endif %}"
                "{% if clear_thinking %}{% endif %}"
                "{% if reasoning_effort %}{% endif %}"
            )
            self.tokenizer = SimpleNamespace(eos_token="<|endoftext|>")
        else:
            self.chat_template = "{% if reasoning_effort %}{% endif %}"
            self.tokenizer = SimpleNamespace(eos_token="<|content_model_end_sampling|>")

    def apply_chat_template(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        reasoning_effort: Any = None,
        enable_thinking: bool = True,
        preserve_thinking: bool | None = None,
        clear_thinking: bool | None = None,
    ) -> str:
        assert tokenize is False
        del preserve_thinking, clear_thinking
        if self.family in ("inkling2_loop", "inkling2"):
            eff = "0" if reasoning_effort == 0.0 else str(reasoning_effort or 0.9)
            out = f"<|message_system|><|content_text|>Thinking effort level: {eff}<|end_message|>"
            for msg in messages:
                role = "model" if msg["role"] == "assistant" else msg["role"]
                content = msg.get("content", "")
                if isinstance(content, list):
                    parts = [
                        "<|content_image|>"
                        if item.get("type") == "image"
                        else str(item.get("text", ""))
                        for item in content
                    ]
                    text = "".join(parts)
                else:
                    text = str(content)
                if role == "model":
                    if reasoning_effort == 0.0:
                        out += f"<|message_model|><|content_text|>{text}<|end_message|>"
                    else:
                        out += (
                            f"<|message_model|><|content_thinking|>plan"
                            f"<|content_text|>{text}<|end_message|>"
                        )
                else:
                    out += f"<|message_{role}|><|content_text|>{text}<|end_message|>"
            return out

        if self.family == "glm5_next":
            if self.strict_effort and reasoning_effort not in (None, "low", "high", "max"):
                raise ValueError(f"Unsupported GLM-5 reasoning effort: {reasoning_effort!r}")
            out = "[gMASK]<sop>"
            for msg in messages:
                role = msg["role"]
                content = str(msg.get("content", ""))
                if role == "assistant":
                    out += f"<|assistant|>\n<think>\n</think>\n{content}<|user|>"
                elif role == "system":
                    out += f"<|system|>\n{content}"
                else:
                    out += f"<|user|>\n{content}"
            if add_generation_prompt:
                out += "<|assistant|>\n" + (
                    "<think>\n" if enable_thinking else "<think>\n</think>\n"
                )
            return out

        # Qwen3.5 / Qwen3.5-MoE
        if (
            self.strict_effort
            and enable_thinking
            and reasoning_effort
            not in (
                None,
                "xhigh",
                "medium",
                "low",
            )
        ):
            raise ValueError(f"Unexpected reasoning effort {reasoning_effort!r}")
        out = ""
        for msg in messages:
            role = msg["role"]
            content = msg.get("content", "")
            if isinstance(content, list):
                text = "".join(
                    "<image>" if item.get("type") == "image" else str(item.get("text", ""))
                    for item in content
                )
            else:
                text = str(content)
            if role == "assistant":
                out += f"<|im_start|>assistant\n<think>\n\n</think>\n\n{text}<|im_end|>\n"
            else:
                out += f"<|im_start|>{role}\n{text}<|im_end|>\n"
        if add_generation_prompt:
            out += "<|im_start|>assistant\n" + (
                "<think>\n" if enable_thinking else "<think>\n\n</think>\n\n"
            )
        return out


@pytest.fixture
def fake_chat_processor_factory() -> type[FakeChatProcessor]:
    return FakeChatProcessor


def make_dummy_png(path: Path | str, *, width: int = 1, height: int = 1) -> Path:
    """Create a valid RGBA PNG file using only stdlib ``zlib`` and ``struct``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def _chunk(chunk_type: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    raw_rows = b"".join(b"\x00" + (b"\xff\x00\x00\xff" * width) for _ in range(height))
    idat = zlib.compress(raw_rows)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
    )
    out_path.write_bytes(png_bytes)
    return out_path


@pytest.fixture
def dummy_png_factory() -> Callable[..., Path]:
    return make_dummy_png


def write_jsonl_dataset_rows(
    dest_dir: Path | str,
    rows: Sequence[Mapping[str, Any]],
    *,
    filename: str = "dataset.jsonl",
) -> Path:
    """Write deterministic JSONL rows into ``dest_dir / filename``."""
    root = Path(dest_dir)
    root.mkdir(parents=True, exist_ok=True)
    target = root / filename
    lines = [json.dumps(dict(row), sort_keys=True) for row in rows]
    target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return target


@pytest.fixture
def write_jsonl_dataset() -> Callable[..., Path]:
    return write_jsonl_dataset_rows


# ---------------------------------------------------------------------------
# 4. Live RewardServer, Spool, & Example Subprocess Server Harness
# ---------------------------------------------------------------------------


def _poll_http_health(url: str, *, timeout: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=1.0) as resp:
                if resp.status == 200:
                    return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            last_err = exc
        time.sleep(0.05)
    raise TimeoutError(f"Server at {url}/health not ready within {timeout}s: {last_err}")


@contextlib.contextmanager
def running_reward_server_ctx(
    scorer: Any,
    *,
    controls: Sequence[Any] | None = None,
    auth_token: str | None = None,
    host: str = "127.0.0.1",
    port: int = 0,
    **kwargs: Any,
) -> Iterator[tuple[Any, str, Any]]:
    """Context manager yielding ``(server, base_url, RewardHTTPClient)`` with guaranteed cleanup."""
    from nlop.rewards import RewardHTTPClient, RewardServer

    server = RewardServer(
        scorer,
        controls=controls,
        host=host,
        port=port,
        auth_token=auth_token,
        **kwargs,
    )
    client = None
    try:
        bound_host, bound_port = server.start()
        base_url = f"http://{bound_host}:{bound_port}"
        _poll_http_health(base_url, timeout=5.0)
        client = RewardHTTPClient(base_url, auth_token=auth_token)
        yield server, base_url, client
    finally:
        if client is not None:
            client.close()
        server.close()


@pytest.fixture
def running_reward_server() -> Callable[..., contextlib.AbstractContextManager[Any]]:
    return running_reward_server_ctx


@pytest.fixture
def spool_dir_pair(tmp_path: Path) -> Iterator[tuple[Path, Path, Path]]:
    """Provide ``(spool_dir, requests_dir, responses_dir)`` and signal ``exit.json`` on teardown."""
    spool = tmp_path / "spool"
    req_dir = spool / "reward_requests"
    resp_dir = spool / "reward_responses"
    req_dir.mkdir(parents=True, exist_ok=True)
    resp_dir.mkdir(parents=True, exist_ok=True)
    try:
        yield spool, req_dir, resp_dir
    finally:
        (spool / "exit.json").write_text('{"exit": true}\n', encoding="utf-8")


def _reserve_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextlib.contextmanager
def _running_example_cli_server(
    module: str,
    *,
    auth_token: str | None = None,
    extra_args: Sequence[str] = (),
    extra_env: Mapping[str, str] | None = None,
) -> Iterator[tuple[subprocess.Popen[str], str, int]]:
    port = _reserve_free_port()
    base_url = f"http://127.0.0.1:{port}"
    cmd = [sys.executable, "-m", module, "--host", "127.0.0.1", "--port", str(port)]
    if auth_token is not None:
        cmd.extend(["--auth-token", auth_token])
    cmd.extend(extra_args)
    env = make_clean_python_env(extra_env, include_repo_root=True)
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=2.0)
                raise RuntimeError(
                    f"{module} exited early rc={proc.returncode}: stdout={out!r}, stderr={err!r}"
                )
            try:
                _poll_http_health(base_url, timeout=0.4)
                break
            except TimeoutError:
                continue
        else:
            raise TimeoutError(f"{module} did not pass /health within 8s")
        yield proc, base_url, port
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)


@pytest.fixture
def example_math_server() -> Callable[..., contextlib.AbstractContextManager[Any]]:
    def _launch(
        *,
        auth_token: str | None = None,
        extra_args: Sequence[str] = (),
        extra_env: Mapping[str, str] | None = None,
    ) -> contextlib.AbstractContextManager[tuple[subprocess.Popen[str], str, int]]:
        return _running_example_cli_server(
            "examples.math_verifiable.reward_server",
            auth_token=auth_token,
            extra_args=extra_args,
            extra_env=extra_env,
        )

    return _launch


@pytest.fixture
def example_code_sandbox_server() -> Callable[..., contextlib.AbstractContextManager[Any]]:
    def _launch(
        *,
        auth_token: str | None = None,
        extra_args: Sequence[str] = (),
        extra_env: Mapping[str, str] | None = None,
    ) -> contextlib.AbstractContextManager[tuple[subprocess.Popen[str], str, int]]:
        return _running_example_cli_server(
            "examples.code_sandbox.reward_server",
            auth_token=auth_token,
            extra_args=extra_args,
            extra_env=extra_env,
        )

    return _launch


# ---------------------------------------------------------------------------
# 5. Tiny CPU MoE CausalLM Factory (for E2E-M3 / E2E-M4)
# ---------------------------------------------------------------------------


def build_tiny_moe_bundle(
    *,
    num_experts: int = 16,
    top_k: int = 2,
    hidden_size: int = 32,
    intermediate_size: int = 48,
    num_hidden_layers: int = 2,
    vocab_size: int = 64,
    router_class_name: str = "Inkling2LoopTopKRouter",
    scoring_func: str = "sigmoid",
    routed_scaling_factor: float = 1.0,
    num_passes: int = 1,
    core_start: int = 0,
    core_end: int | None = None,
    lora_rank: int = 4,
    lora_dropout: float = 0.0,
    attach_peft: bool = True,
    model_dir: Path | None = None,
    model_type: str = "inkling2_loop",
    seed: int = 17,
) -> dict[str, Any]:
    """Build a tiny CPU MoE CausalLM + PEFT LoRA + mock tokenizer/processor + config.json."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(seed)
    eff_core_end = num_hidden_layers if core_end is None else core_end

    def _make_router_cls(cls_name: str) -> type[nn.Module]:
        class _BaseTinyRouter(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = nn.Parameter(
                    torch.randn(num_experts, hidden_size, dtype=torch.float32) * 0.05
                )
                self.top_k = top_k
                self.routed_scaling_factor = routed_scaling_factor

            def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, ...]:
                flat = hidden_states.reshape(-1, hidden_size)
                logits = F.linear(flat.float(), self.weight.float())
                if scoring_func == "softmax":
                    probs = torch.softmax(logits, dim=-1)
                else:
                    probs = torch.sigmoid(logits)
                w, idx = torch.topk(probs, self.top_k, dim=-1)
                w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                w = (w * self.routed_scaling_factor).to(logits.dtype)
                return logits, w, idx

        _BaseTinyRouter.__name__ = cls_name
        _BaseTinyRouter.__qualname__ = cls_name
        return _BaseTinyRouter

    RouterCls = _make_router_cls(router_class_name)

    class _TinyAttention(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Module()
            self.q_proj.linear = nn.Linear(hidden_size, hidden_size, bias=False)
            self.k_proj = nn.Module()
            self.k_proj.linear = nn.Linear(hidden_size, hidden_size, bias=False)
            self.v_proj = nn.Module()
            self.v_proj.linear = nn.Linear(hidden_size, hidden_size, bias=False)
            self.o_proj = nn.Module()
            self.o_proj.linear = nn.Linear(hidden_size, hidden_size, bias=False)
            self.o_proj.gate_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            q = self.q_proj.linear(x)
            k = self.k_proj.linear(x)
            v = self.v_proj.linear(x)
            attn_out = self.o_proj.linear(q + 0.1 * k + 0.1 * v)
            return attn_out * torch.sigmoid(self.o_proj.gate_proj(x))

    class _TinyMoEBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate = RouterCls()
            self.experts_w = nn.Parameter(torch.randn(num_experts, hidden_size, hidden_size) * 0.03)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, s, h = x.shape
            flat = x.reshape(-1, h)
            _logits, weights, indices = self.gate(flat)
            out = torch.zeros_like(flat)
            for k_idx in range(top_k):
                exp_ids = indices[:, k_idx]
                w_k = weights[:, k_idx : k_idx + 1].to(flat.dtype)
                proj = torch.bmm(flat.unsqueeze(1), self.experts_w[exp_ids]).squeeze(1)
                out = out + proj * w_k
            return out.reshape(b, s, h)

    class _TinyDecoderLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = _TinyAttention()
            self.mlp = _TinyMoEBlock()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + 0.1 * self.self_attn(x)
            x = x + 0.1 * self.mlp(x)
            return x

    class _TinyLanguageModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
            self.layers = nn.ModuleList([_TinyDecoderLayer() for _ in range(num_hidden_layers)])

        def forward(self, input_ids: torch.Tensor, *, use_checkpoint: bool = False) -> torch.Tensor:
            h = self.embed_tokens(input_ids)
            for idx, layer in enumerate(self.layers):
                passes = num_passes if (core_start <= idx < eff_core_end) else 1
                for _ in range(passes):
                    if use_checkpoint:
                        h = torch.utils.checkpoint.checkpoint(layer, h, use_reentrant=False)
                    else:
                        h = layer(h)
            return h

    class _TinyModelHolder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.language_model = _TinyLanguageModel()

    class _TinyMoECausalLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                model_type=model_type,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                num_hidden_layers=num_hidden_layers,
                num_experts=num_experts,
                num_experts_per_tok=top_k,
                vocab_size=vocab_size,
            )
            self.model = _TinyModelHolder()
            self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
            self.use_checkpoint = False

        def get_input_embeddings(self) -> nn.Embedding:
            return self.model.language_model.embed_tokens

        def prepare_inputs_for_generation(
            self, input_ids: torch.Tensor, **kwargs: Any
        ) -> dict[str, Any]:
            return {"input_ids": input_ids, **kwargs}

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            logits_to_keep: int = 0,
            **kwargs: Any,
        ) -> SimpleNamespace:
            del attention_mask, kwargs
            h = self.model.language_model(
                input_ids, use_checkpoint=self.use_checkpoint and self.training
            )
            if logits_to_keep > 0:
                h = h[:, -logits_to_keep:, :]
            logits = self.lm_head(h)
            return SimpleNamespace(logits=logits, last_hidden_state=h)

    base_model = _TinyMoECausalLM()
    if attach_peft:
        lora_cfg = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_rank * 2,
            lora_dropout=lora_dropout,
            target_modules=[
                "q_proj.linear",
                "k_proj.linear",
                "v_proj.linear",
                "o_proj.linear",
                "o_proj.gate_proj",
            ],
            task_type="CAUSAL_LM",
        )
        wrapped_model = get_peft_model(base_model, lora_cfg)
    else:
        wrapped_model = base_model

    if model_dir is not None:
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        cfg_doc = {
            "model_type": model_type,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "num_hidden_layers": num_hidden_layers,
            "num_experts": num_experts,
            "num_experts_per_tok": top_k,
            "vocab_size": vocab_size,
        }
        (model_dir / "config.json").write_text(
            json.dumps(cfg_doc, indent=2) + "\n", encoding="utf-8"
        )

    class _MockTokenizer:
        eos_token_id = 2
        pad_token_id = 0
        eos_token = "<|content_model_end_sampling|>"

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            if not text:
                return []
            return [((ord(ch) % (vocab_size - 4)) + 4) for ch in text[:32]]

        def __call__(
            self,
            text: str | Sequence[str],
            return_tensors: str | None = None,
            **kwargs: Any,
        ) -> dict[str, Any]:
            del kwargs
            if isinstance(text, str):
                ids = self.encode(text) or [4]
                if return_tensors == "pt":
                    t = torch.tensor([ids], dtype=torch.long)
                    return {"input_ids": t, "attention_mask": torch.ones_like(t)}
                return {"input_ids": ids}
            batch_ids = [self.encode(t) or [4] for t in text]
            return {"input_ids": batch_ids}

    tokenizer = _MockTokenizer()
    return {
        "model": wrapped_model,
        "base_model": base_model,
        "tokenizer": tokenizer,
        "processor": FakeChatProcessor(family=model_type),
        "config": base_model.config,
        "model_dir": model_dir,
    }


@pytest.fixture
def tiny_moe_model_factory() -> Callable[..., dict[str, Any]]:
    return build_tiny_moe_bundle


# ---------------------------------------------------------------------------
# 6. Packed Quant Safetensors Builder (for E2E-M3 / E2E-M4)
# ---------------------------------------------------------------------------


def build_tiny_packed_quant_safetensors(
    dest_dir: Path | str,
    *,
    num_experts: int = 8,
    hidden_dim: int = 32,
    intermediate_dim: int = 32,
    nvfp4_layers: Sequence[int] = (0,),
    mxfp8_layers: Sequence[int] = (1,),
    include_mtp: bool = True,
    include_fp8_non_divisible: bool = True,
    include_forget_gate: bool = True,
    vocab_size: int = 64,
    seed: int = 23,
) -> Path:
    """Create multi-shard packed NVFP4 + MXFP8 + FP8 + conv1d + MTP safetensors fixture."""
    if hidden_dim % 16 != 0 or intermediate_dim % 16 != 0:
        raise ValueError("NVFP4 requires hidden_dim and intermediate_dim divisible by 16")
    if hidden_dim % 32 != 0 or intermediate_dim % 32 != 0:
        raise ValueError("MXFP8 requires hidden_dim and intermediate_dim divisible by 32")

    import torch
    from safetensors.torch import save_file

    torch.manual_seed(seed)
    root = Path(dest_dir)
    root.mkdir(parents=True, exist_ok=True)

    shard_0: dict[str, torch.Tensor] = {}
    shard_1: dict[str, torch.Tensor] = {}
    weight_map: dict[str, str] = {}
    param_groups: list[dict[str, Any]] = []

    def _add(shard: dict[str, torch.Tensor], shard_name: str, key: str, t: torch.Tensor) -> None:
        shard[key] = t
        weight_map[key] = shard_name

    # Embed & unembed
    _add(
        shard_0,
        "model-00001-of-00002.safetensors",
        "model.llm.embed_tokens.weight",
        torch.randn(vocab_size, hidden_dim, dtype=torch.bfloat16) * 0.02,
    )
    _add(
        shard_1,
        "model-00002-of-00002.safetensors",
        "model.llm.unembed.weight",
        torch.randn(vocab_size, hidden_dim, dtype=torch.bfloat16) * 0.02,
    )

    for layer_idx in nvfp4_layers:
        p = f"model.llm.layers.{layer_idx}.mlp.experts"
        w13_key = f"{p}.w13_weight"
        w2_key = f"{p}.w2_weight"
        _add(
            shard_0,
            "model-00001-of-00002.safetensors",
            w13_key,
            torch.randint(
                0, 256, (num_experts, 2 * intermediate_dim, hidden_dim // 2), dtype=torch.uint8
            ),
        )
        _add(
            shard_0,
            "model-00001-of-00002.safetensors",
            f"{p}.w13_weight_scale",
            torch.ones(
                num_experts, 2 * intermediate_dim, hidden_dim // 16, dtype=torch.float8_e4m3fn
            ),
        )
        _add(
            shard_0,
            "model-00001-of-00002.safetensors",
            f"{p}.w13_weight_amax",
            torch.full((num_experts,), 1.0, dtype=torch.float32),
        )
        _add(
            shard_0,
            "model-00001-of-00002.safetensors",
            f"{p}.w13_weight_outer_scale_denominator",
            torch.tensor([2688.0], dtype=torch.float32),
        )
        _add(
            shard_0,
            "model-00001-of-00002.safetensors",
            w2_key,
            torch.randint(
                0, 256, (num_experts, hidden_dim, intermediate_dim // 2), dtype=torch.uint8
            ),
        )
        _add(
            shard_0,
            "model-00001-of-00002.safetensors",
            f"{p}.w2_weight_scale",
            torch.ones(num_experts, hidden_dim, intermediate_dim // 16, dtype=torch.float8_e4m3fn),
        )
        _add(
            shard_0,
            "model-00001-of-00002.safetensors",
            f"{p}.w2_weight_amax",
            torch.full((num_experts,), 1.0, dtype=torch.float32),
        )
        _add(
            shard_0,
            "model-00001-of-00002.safetensors",
            f"{p}.w2_weight_outer_scale_denominator",
            torch.tensor([2688.0], dtype=torch.float32),
        )
        param_groups.append({"compute_dtype": "nvfp4", "tensors": [w13_key, w2_key]})

    for layer_idx in mxfp8_layers:
        p = f"model.llm.layers.{layer_idx}.mlp.experts"
        w13_key = f"{p}.w13_weight"
        w2_key = f"{p}.w2_weight"
        _add(
            shard_1,
            "model-00002-of-00002.safetensors",
            w13_key,
            torch.ones(num_experts, 2 * intermediate_dim, hidden_dim, dtype=torch.float8_e4m3fn),
        )
        _add(
            shard_1,
            "model-00002-of-00002.safetensors",
            f"{p}.w13_weight_scale",
            torch.full(
                (num_experts, 2 * intermediate_dim, hidden_dim // 32), 127, dtype=torch.uint8
            ),
        )
        _add(
            shard_1,
            "model-00002-of-00002.safetensors",
            w2_key,
            torch.ones(num_experts, hidden_dim, intermediate_dim, dtype=torch.float8_e4m3fn),
        )
        _add(
            shard_1,
            "model-00002-of-00002.safetensors",
            f"{p}.w2_weight_scale",
            torch.full((num_experts, hidden_dim, intermediate_dim // 32), 127, dtype=torch.uint8),
        )
        param_groups.append({"compute_dtype": "mxfp8", "tensors": [w13_key, w2_key]})

    if include_fp8_non_divisible:
        # Non-divisible by 128 dims (e.g. 150 x 130) with ceil-div _scale_inv [2, 2]
        _add(
            shard_1,
            "model-00002-of-00002.safetensors",
            "model.language_model.layers.0.self_attn.o_proj.weight",
            torch.ones(150, 130, dtype=torch.float8_e4m3fn),
        )
        _add(
            shard_1,
            "model-00002-of-00002.safetensors",
            "model.language_model.layers.0.self_attn.o_proj.weight_scale_inv",
            torch.full((2, 2), 0.5, dtype=torch.float32),
        )
        for conv_name in ("q_conv1d", "k_conv1d", "v_conv1d"):
            _add(
                shard_0,
                "model-00001-of-00002.safetensors",
                f"model.language_model.layers.0.self_attn.{conv_name}.weight",
                torch.randn(hidden_dim, 1, 4, dtype=torch.bfloat16) * 0.02,
            )

    if include_forget_gate:
        _add(
            shard_0,
            "model-00001-of-00002.safetensors",
            "model.language_model.layers.0.self_attn.forget_gate.f_a_proj.weight",
            torch.randn(8, hidden_dim, dtype=torch.bfloat16) * 0.02,
        )

    save_file(shard_0, str(root / "model-00001-of-00002.safetensors"))
    save_file(shard_1, str(root / "model-00002-of-00002.safetensors"))

    if include_mtp:
        mtp_tensors = {"mtp.head.weight": torch.randn(vocab_size, hidden_dim, dtype=torch.bfloat16)}
        save_file(mtp_tensors, str(root / "mtp.safetensors"))
        weight_map["mtp.head.weight"] = "mtp.safetensors"

    index_doc = {"metadata": {"total_size": 0}, "weight_map": weight_map}
    (root / "model.safetensors.index.json").write_text(
        json.dumps(index_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    quant_cfg = {"model": {"parameter_groups": param_groups}}
    (root / "hf_quant_config.json").write_text(
        json.dumps(quant_cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return root


@pytest.fixture
def tiny_packed_quant_safetensors_builder() -> Callable[..., Path]:
    return build_tiny_packed_quant_safetensors


# ---------------------------------------------------------------------------
# 7. Fake Dual-Protocol vLLM / vllm-rs + VLLMGRPOEngine HTTP Server
# ---------------------------------------------------------------------------


@dataclass
class FakeVLLMServerState:
    """Mutable state configuring ``fake_vllm_http_server`` responses."""

    base_model: str = "fake-moe-model"
    model_family: str = "inkling2_loop"
    num_experts: int = 16
    num_experts_per_tok: int = 4
    num_layer_visits: int = 2
    delta_lp: float = 0.0
    hot_reload_lp_shift: float = -0.35
    inject_prompt_off_by_one: bool = False
    loaded_adapters: dict[str, str] = None  # type: ignore[assignment]
    request_log: list[tuple[str, str, dict[str, Any]]] = None  # type: ignore[assignment]
    shutdown_called: bool = False

    def __post_init__(self) -> None:
        if self.loaded_adapters is None:
            self.loaded_adapters = {}
        if self.request_log is None:
            self.request_log = []


@contextlib.contextmanager
def running_fake_vllm_http_server(
    *,
    state: FakeVLLMServerState | None = None,
    port: int = 0,
) -> Iterator[tuple[FakeVLLMServerState, str]]:
    """Loopback ThreadingHTTPServer speaking both OpenAI/vllm-rs and VLLMGRPOEngine endpoints."""
    from nlop.rl_lora.vllm_backend import encode_npy_bytes_u8, encode_npy_bytes_u16

    srv_state = state or FakeVLLMServerState()
    lock = threading.Lock()
    shutdown_evt = threading.Event()

    def _build_routed_b64(seq_len: int) -> str:
        eid = min(srv_state.num_experts - 1, 257 if srv_state.num_experts > 256 else 3)
        arr = [
            [
                [(eid if (t + v + k) % 2 == 0 else 1) for k in range(srv_state.num_experts_per_tok)]
                for v in range(srv_state.num_layer_visits)
            ]
            for t in range(seq_len)
        ]
        raw = encode_npy_bytes_u16(arr) if srv_state.num_experts > 256 else encode_npy_bytes_u8(arr)
        return base64.b64encode(raw).decode("ascii")

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, doc: Mapping[str, Any]) -> None:
            raw = (json.dumps(doc, allow_nan=False) + "\n").encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            with lock:
                srv_state.request_log.append(("GET", self.path, {}))
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "model_family": srv_state.model_family,
                        "base_model": srv_state.base_model,
                        "enable_return_routed_experts": True,
                        "logprobs_mode": "raw_logprobs",
                    },
                )
                return
            if self.path == "/v1/models":
                models = [{"id": srv_state.base_model}] + [
                    {"id": name} for name in sorted(srv_state.loaded_adapters)
                ]
                self._send_json(200, {"object": "list", "data": models})
                return
            self._send_json(404, {"error": f"Unknown GET path {self.path}"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length) if length > 0 else b"{}"
            payload = json.loads(body.decode("utf-8")) if body else {}
            with lock:
                srv_state.request_log.append(("POST", self.path, payload))

            if self.path == "/v1/load_lora_adapter":
                name = str(payload["lora_name"])
                srv_state.loaded_adapters[name] = str(payload["lora_path"])
                self._send_json(200, {"status": "loaded", "lora_name": name})
                return

            if self.path == "/v1/unload_lora_adapter":
                name = str(payload["lora_name"])
                srv_state.loaded_adapters.pop(name, None)
                self._send_json(200, {"status": "unloaded", "lora_name": name})
                return

            if self.path in ("/v1/chat/completions", "/v1/completions"):
                n_choices = int(payload.get("n", 1))
                model_name = str(payload.get("model", srv_state.base_model))
                prompt_ids = [1, 200005, 200054, 10, 11]
                if srv_state.inject_prompt_off_by_one:
                    prompt_ids = [1, 200005, 200054, 200054, 10, 11]
                tok_ids = [21, 22, 200006]
                adapter_shift = (
                    srv_state.hot_reload_lp_shift
                    if model_name != srv_state.base_model
                    and model_name in srv_state.loaded_adapters
                    else 0.0
                )
                if model_name != srv_state.base_model and model_name.endswith("b"):
                    adapter_shift += srv_state.hot_reload_lp_shift
                lps = [-0.5 + srv_state.delta_lp + adapter_shift for _ in tok_ids]
                want_routed = bool(payload.get("return_routed_experts", False))
                routed_b64 = (
                    _build_routed_b64(len(prompt_ids) + len(tok_ids) - 1) if want_routed else None
                )
                choices = []
                for idx in range(n_choices):
                    ch: dict[str, Any] = {
                        "index": idx,
                        "token_ids": tok_ids,
                        "prompt_token_ids": prompt_ids,
                        "finish_reason": "stop",
                        "stop_reason": 200006,
                        "text": "<|content_thinking|>ok<|content_text|>42",
                        "message": {"content": "<|content_thinking|>ok<|content_text|>42"},
                        "logprobs": {
                            "content": [
                                {"token": f"t{t}", "logprob": lps[i]} for i, t in enumerate(tok_ids)
                            ]
                        },
                        "weight_versions": ["v0"],
                    }
                    if routed_b64 is not None:
                        ch["routed_experts"] = routed_b64
                    choices.append(ch)
                self._send_json(
                    200,
                    {"id": "cmpl-fake", "prompt_token_ids": prompt_ids, "choices": choices},
                )
                return

            if self.path == "/generate":
                tasks = list(payload.get("tasks", []))
                group_size = int(payload.get("group_size", 2))
                ipc_dir = payload.get("routed_ipc_dir")
                want_routed = bool(payload.get("return_routed_experts", False))
                if want_routed and ipc_dir:
                    Path(str(ipc_dir)).mkdir(parents=True, exist_ok=True)
                prompt_ids = [1, 200005, 200054, 10, 11]
                if srv_state.inject_prompt_off_by_one:
                    prompt_ids = [1, 200005, 200054, 200054, 10, 11]
                tok_ids = [21, 22, 200006]
                out_tasks = []
                for t_idx, task in enumerate(tasks):
                    cands = []
                    for c_idx in range(group_size):
                        routed_path = None
                        if want_routed and ipc_dir:
                            import numpy as np

                            eid = min(
                                srv_state.num_experts - 1,
                                257 if srv_state.num_experts > 256 else 3,
                            )
                            dtype = np.uint16 if srv_state.num_experts > 256 else np.uint8
                            arr = np.full(
                                (
                                    len(prompt_ids) + len(tok_ids) - 1,
                                    srv_state.num_layer_visits,
                                    srv_state.num_experts_per_tok,
                                ),
                                eid,
                                dtype=dtype,
                            )
                            p = Path(str(ipc_dir)) / f"fake_t{t_idx}_c{c_idx}.npy"
                            np.save(p, arr)
                            routed_path = str(p)
                        cands.append(
                            {
                                "candidate_id": f"{task['task_id']}-c{c_idx}",
                                "policy_version": int(payload.get("policy_version", 0)),
                                "token_ids": tok_ids,
                                "token_count": len(tok_ids),
                                "old_logprobs": [-0.5 + srv_state.delta_lp for _ in tok_ids],
                                "finish_reason": "stop",
                                "eos_observed": True,
                                "truncated": False,
                                "final_text": "42",
                                "completion": "42",
                                "code": "",
                                "routed_experts_path": routed_path,
                            }
                        )
                    out_tasks.append(
                        {
                            "task_id": task["task_id"],
                            "prompt_token_count": len(prompt_ids),
                            "prompt_token_ids": prompt_ids,
                            "candidates": cands,
                        }
                    )
                self._send_json(200, {"status": "ok", "tasks": out_tasks})
                return

            if self.path == "/probe":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "logprobs_changed": True,
                        "max_abs_logprob_diff": abs(srv_state.hot_reload_lp_shift),
                    },
                )
                return

            if self.path == "/shutdown":
                srv_state.shutdown_called = True
                shutdown_evt.set()
                self._send_json(200, {"status": "shutting_down"})
                return

            self._send_json(404, {"error": f"Unknown POST path {self.path}"})

    httpd = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    bound_port = int(httpd.server_address[1])
    base_url = f"http://127.0.0.1:{bound_port}"
    try:
        _poll_http_health(base_url, timeout=5.0)
        yield srv_state, base_url
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2.0)


@pytest.fixture
def fake_vllm_http_server() -> Callable[..., contextlib.AbstractContextManager[Any]]:
    return running_fake_vllm_http_server


# ---------------------------------------------------------------------------
# 8. CPU Gloo Spawn Harness with Watchdog Timeout (for E2E-M3 / E2E-M4)
# ---------------------------------------------------------------------------


def run_cpu_gloo_script(
    script_body: str,
    *,
    work_dir: Path,
    world_size: int = 2,
    timeout: float = 30.0,
    extra_env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run ``mp.spawn`` Gloo distributed script in an isolated subprocess with watchdog timeout."""
    port = _reserve_free_port()
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    script_path = work_dir / f"_gloo_worker_{uuid.uuid4().hex[:8]}.py"
    wrapper = (
        "import os\n"
        "import torch.distributed as dist\n"
        "import torch.multiprocessing as mp\n"
        "from torch.distributed.device_mesh import init_device_mesh\n"
        f"{script_body}\n"
        "def _entry(rank, world_size):\n"
        "    dist.init_process_group(backend='gloo', rank=rank, world_size=world_size)\n"
        "    try:\n"
        "        mesh = init_device_mesh('cpu', (world_size,))\n"
        "        worker(rank, world_size, mesh)\n"
        "    finally:\n"
        "        if dist.is_initialized():\n"
        "            dist.destroy_process_group()\n"
        "if __name__ == '__main__':\n"
        f"    mp.spawn(_entry, args=({world_size},), nprocs={world_size}, join=True)\n"
    )
    script_path.write_text(wrapper, encoding="utf-8")
    env = make_clean_python_env(
        {
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(port),
            **(dict(extra_env) if extra_env else {}),
        }
    )
    return subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(work_dir),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


@pytest.fixture
def cpu_gloo_spawn(tmp_path: Path) -> Callable[..., subprocess.CompletedProcess[str]]:
    def _spawn(
        script_body: str,
        *,
        world_size: int = 2,
        timeout: float = 30.0,
        extra_env: Mapping[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        return run_cpu_gloo_script(
            script_body,
            work_dir=tmp_path,
            world_size=world_size,
            timeout=timeout,
            extra_env=extra_env,
        )

    return _spawn


# ---------------------------------------------------------------------------
# 9. Dynamic Anti-Leakage Pattern Builder (Zero Literal Banned Substrings)
# ---------------------------------------------------------------------------


def build_forbidden_pattern_groups() -> dict[str, list[tuple[str, re.Pattern[str]]]]:
    """Dynamically assemble banned domain, cluster, launcher, and credential regexes in memory."""
    domain_substrings = [
        ("pix", "cell"),
        ("rc", "01"),
        ("rc", "-01"),
        ("pho", "tonic"),
        ("gds", "factory"),
        ("gd", "stk"),
        ("shaped_", "v3b"),
        ("sky", "rl"),
        ("michae", "langelo"),
        ("all", "_ious"),
        ("all_rc", "01s"),
    ]
    domain_words = [
        ("i", "ou"),
        ("di", "ce"),
        ("mi", "les"),
    ]
    cluster_substrings = [
        ("/scra", "tch/"),
        ("/or", "cd/"),
        ("aadar", "wal_mit"),
        ("engag", "ing"),
        ("mit_nor", "mal_gpu"),
        ("mit_pre", "emptabl"),
        ("mit", "-entity"),
        ("c8i-", "node"),
        ("ai", "cr"),
        ("train", "ing_infra"),
        ("Co", "m8"),
        ("homi-", "cadence"),
        ("3015", "6926"),
        ("3015", "6927"),
        ("2893", "7232"),
        ("3015", "6388"),
    ]
    launcher_boundaries = [
        ("cluster.", "py"),
        ("worker.", "py"),
        ("cli.", "py"),
    ]
    profile_globs = [
        ("configs/" + "engag", r"ing[^/\s]*\.json"),
    ]
    credential_regex_parts = [
        ("WANDB_API" + "_KEY", r"\s*=\s*['\"][A-Za-z0-9_-]{16,}['\"]"),
        ("hf_", r"[A-Za-z0-9]{20,}"),
        ("ghp_", r"[A-Za-z0-9]{20,}"),
        ("github_" + "pat_", r"[A-Za-z0-9_]{20,}"),
        ("wandb_" + "v1_", r"[A-Za-z0-9_]{20,}"),
        ("-----BEGIN ", r"(?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    ]

    groups: dict[str, list[tuple[str, re.Pattern[str]]]] = {
        "domain": (
            [(a + b, re.compile(re.escape(a + b), re.IGNORECASE)) for a, b in domain_substrings]
            + [
                (
                    a + b,
                    re.compile(rf"(?<![a-z]){re.escape(a + b)}(?![a-z])", re.IGNORECASE),
                )
                for a, b in domain_words
            ]
        ),
        "cluster": [
            (a + b, re.compile(re.escape(a + b), re.IGNORECASE)) for a, b in cluster_substrings
        ],
        "launcher_files": (
            [
                (
                    a + b,
                    re.compile(
                        rf"(?<![A-Za-z0-9_]){re.escape(a + b)}(?![A-Za-z0-9_])",
                        re.IGNORECASE,
                    ),
                )
                for a, b in launcher_boundaries
            ]
            + [(a + b, re.compile(a + b, re.IGNORECASE)) for a, b in profile_globs]
        ),
        "credentials": [
            (prefix, re.compile(prefix + suffix)) for prefix, suffix in credential_regex_parts
        ],
    }
    return groups


@pytest.fixture(scope="session")
def forbidden_pattern_groups() -> dict[str, list[tuple[str, re.Pattern[str]]]]:
    return build_forbidden_pattern_groups()


@pytest.fixture(scope="session")
def required_commit_trailers() -> tuple[str, ...]:
    return REQUIRED_COMMIT_TRAILERS
