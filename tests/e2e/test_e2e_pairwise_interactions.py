"""Offline CPU E2E tests for Tier 3: Cross-Feature Pairwise Interactions (E2E-T3-01 .. E2E-T3-20)."""

from __future__ import annotations

import base64
import copy
import json
import math
import struct
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Callable
from http.server import HTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import PretrainedConfig

import nlop.data as nlop_data
import nlop.rl_lora.vllm_train as vllm_train
from examples.code_sandbox import (
    CODE_CONTROL_PROBES,
    CodeSandboxScorer,
    build_code_server,
)
from examples.code_sandbox import (
    load_tasks as load_code_tasks,
)
from examples.math_verifiable import (
    build_math_server,
)
from examples.math_verifiable import (
    load_tasks as load_math_tasks,
)
from nlop.model_families import (
    GLM5_FLASH_LAYOUT,
    INKLING2_MINI_LAYOUT,
    QWEN35_MOE_35B_LAYOUT,
    MoERoutingLayout,
    export_vllm_adapter,
    get_model_family,
    render_family_sft_pair,
    verify_vllm_adapter_export,
)
from nlop.node_lora import (
    fsdp_grpo,
    fsdp_loader,
    glm5_patches,
    inkling2_patches,
    vllm_rust_client,
)
from nlop.rewards import (
    ControlProbe,
    RewardBackend,
    RewardBatchResult,
    RewardCandidateResult,
    RewardHTTPClient,
    RewardMeasurementFault,
    RewardServer,
)
from nlop.rl_lora.r3 import CheckpointSafeR3
from nlop.rl_lora.vllm_backend import (
    OffPolicyCorrectionConfig,
    cross_engine_parity_diagnostics,
    decode_npy_bytes,
    encode_npy_bytes_u8,
    encode_npy_bytes_u16,
    vllm_routed_experts_to_r3_snapshot,
)
from nlop.rl_lora.vllm_worker import VLLMGRPOEngine, make_handler
from nlop.telemetry import atomic_write_json
from nlop.workflows import WORKFLOWS
from tests.e2e.conftest import (
    REPO_ROOT,
    FakeChatProcessor,
    FakeVLLMServerState,
    build_forbidden_pattern_groups,
    build_tiny_moe_bundle,
    exec_clean_python,
    make_clean_python_env,
    make_synthetic_hf_adapter_dir,
    make_synthetic_safetensors_bytes,
    running_reward_server_ctx,
    write_jsonl_dataset_rows,
)

PIN_REV = "0123456789abcdef0123456789abcdef01234567"


# ---------------------------------------------------------------------------
# File-scoped helpers (never modify conftest.py)
# ---------------------------------------------------------------------------


def _http_get_json(url: str) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        return int(resp.status), json.loads(resp.read().decode("utf-8"))


def _http_post_json(url: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    body = json.dumps(payload, allow_nan=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "Content-Length": str(len(body))},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        return int(resp.status), json.loads(resp.read().decode("utf-8"))


def _make_inkling2_hf_adapter_dir(
    dest: Path,
    *,
    preset: str = "attn5",
    scale: float = 1.0,
) -> Path:
    """Create a synthetic Inkling2 HF PEFT adapter with real HF attention module names."""
    dest.mkdir(parents=True, exist_ok=True)
    suffixes = (
        inkling2_patches.INKLING2_HF_ATTN7_SUFFIXES
        if preset == "attn7"
        else inkling2_patches.INKLING2_HF_ATTN5_SUFFIXES
    )
    tensors: dict[str, tuple[str, list[int], bytes]] = {}
    target_modules: list[str] = []
    for layer_idx in (0, 1):
        for s_idx, suffix in enumerate(suffixes):
            mod_path = f"model.language_model.layers.{layer_idx}{suffix}"
            target_modules.append(mod_path)
            v = 0.25 * (s_idx + 1) * scale
            tensors[f"base_model.model.{mod_path}.lora_A.weight"] = (
                "F32",
                [2, 2],
                struct.pack("<4f", v, -v, 0.5 * scale, 1.25 * scale),
            )
            tensors[f"base_model.model.{mod_path}.lora_B.weight"] = (
                "F32",
                [2, 2],
                struct.pack("<4f", 0.125 * scale, -0.125 * scale, 0.25 * scale, 0.5 * scale),
            )
    (dest / "adapter_model.safetensors").write_bytes(
        make_synthetic_safetensors_bytes(tensors, metadata={"format": "pt"})
    )
    cfg = {
        "peft_type": "LORA",
        "r": 4,
        "lora_alpha": 8,
        "lora_dropout": 0.0,
        "inference_mode": False,
        "target_modules": sorted(set(target_modules)),
        "task_type": "CAUSAL_LM",
    }
    (dest / "adapter_config.json").write_text(
        json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return dest


def _mock_cuda_for_vllm_train(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _dev=0: "CPU-Simulated-GPU")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=0: (9, 0))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda _dev=None: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _dev=None: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _dev=None: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(nlop_data, "cuda_batch", lambda batch, device="cuda:0": dict(batch))
    monkeypatch.setattr(vllm_train, "cuda_batch", lambda batch, device="cuda:0": dict(batch))
    import peft.peft_model as peft_pm
    import peft.utils.other as peft_other
    import peft.utils.save_and_load as peft_sal

    monkeypatch.setattr(peft_sal, "infer_device", lambda: "cpu")
    monkeypatch.setattr(peft_pm, "infer_device", lambda: "cpu")
    monkeypatch.setattr(peft_other, "infer_device", lambda: "cpu")


def _prepare_vllm_train_bundle(model_dir: Path, *, seed: int = 17) -> dict[str, Any]:
    vocab_size = 64
    bundle = build_tiny_moe_bundle(
        num_experts=16,
        top_k=2,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        vocab_size=vocab_size,
        num_passes=1,
        core_start=0,
        core_end=2,
        lora_dropout=0.0,
        attach_peft=False,
        model_dir=model_dir,
        model_type="inkling2_loop",
        seed=seed,
    )
    base_model = bundle["base_model"]
    cfg_ns = vars(base_model.config)
    cfg_ns.update(
        {
            "core_start": 0,
            "core_end": 2,
            "num_passes": 1,
            "max_position_embeddings": 1024,
            "use_cache": False,
        }
    )
    base_model.config = PretrainedConfig(**cfg_ns)
    bundle["config"] = base_model.config
    base_model.generation_config = SimpleNamespace(bos_token_id=1, eos_token_id=2, pad_token_id=0)

    cfg_path = model_dir / "config.json"
    cfg_doc = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_doc.update(
        {
            "core_start": 0,
            "core_end": 2,
            "num_passes": 1,
            "max_position_embeddings": 1024,
        }
    )
    cfg_path.write_text(json.dumps(cfg_doc, indent=2) + "\n", encoding="utf-8")

    class _FullMockProcessor(FakeChatProcessor):
        def __init__(self) -> None:
            super().__init__(family="inkling2_loop")
            self.vocab_size = vocab_size
            self.eos_token_id = 2
            self.pad_token_id = 0

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            if not text:
                return []
            return [((ord(ch) % (vocab_size - 6)) + 4) for ch in text]

        def __call__(
            self,
            text: str | list[str],
            return_tensors: str | None = None,
            **kwargs: Any,
        ) -> dict[str, Any]:
            del kwargs
            s = text[0] if isinstance(text, list) else text
            ids = self.encode(s) or [4]
            if return_tensors == "pt":
                t = torch.tensor([ids], dtype=torch.long)
                return {"input_ids": t, "attention_mask": torch.ones_like(t)}
            return {"input_ids": ids}

        def save_pretrained(self, dest: Path | str) -> None:
            p = Path(dest)
            p.mkdir(parents=True, exist_ok=True)
            (p / "tokenizer_config.json").write_text(
                '{"tokenizer_class":"Mock"}\n', encoding="utf-8"
            )

    bundle["processor"] = _FullMockProcessor()
    return bundle


def _patch_transformers_for_vllm_train(
    monkeypatch: pytest.MonkeyPatch, bundle: dict[str, Any]
) -> None:
    import transformers

    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        staticmethod(lambda *_a, **_kw: copy.deepcopy(bundle["config"])),
    )
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM,
        "from_pretrained",
        staticmethod(lambda *_a, **_kw: copy.deepcopy(bundle["base_model"])),
    )
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda *_a, **_kw: bundle["processor"]),
    )
    monkeypatch.setattr(
        transformers.AutoProcessor,
        "from_pretrained",
        staticmethod(lambda *_a, **_kw: bundle["processor"]),
    )


def _start_worker_for_vllm_train(
    model_dir: Path,
    bundle: dict[str, Any],
    *,
    temperature: float = 0.8,
    completions_pair: tuple[str, str] = ("42", "99"),
    state_box: dict[str, Any] | None = None,
) -> tuple[HTTPServer, threading.Thread, str]:
    srv_box = state_box if state_box is not None else {"delta_lp": 0.0}

    class _FakeLLM:
        def generate(self, inputs: list[dict[str, Any]], sp: Any, **kwargs: Any) -> list[Any]:
            del kwargs
            n = int(sp["n"])
            outs = []
            for inp in inputs:
                prompt_ids = bundle["processor"](inp["prompt"])["input_ids"]
                tok_ids = [10, 11, 12]
                t_len = len(prompt_ids) + len(tok_ids) - 1
                routed = np.zeros((t_len, 2, 2), dtype=np.uint8)
                routed[:, :, 1] = 1
                with torch.no_grad():
                    seq = torch.tensor([prompt_ids + tok_ids[:-1]], dtype=torch.long)
                    logits = bundle["base_model"](seq).logits[0, -len(tok_ids) :, :]
                    lps_vec = (logits.float() / float(temperature)).log_softmax(-1)
                    exact_lps = [float(lps_vec[i, tok].item()) for i, tok in enumerate(tok_ids)]

                cands = []
                for c_idx in range(n):
                    ans = completions_pair[c_idx % len(completions_pair)]
                    text = (
                        "<|message_model|><|content_thinking|>done<|end_message|>"
                        f"<|message_model|><|content_text|>{ans}<|end_message|>"
                        "<|content_model_end_sampling|>"
                    )
                    lps = [
                        {tok: SimpleNamespace(logprob=exact_lps[i] + float(srv_box["delta_lp"]))}
                        for i, tok in enumerate(tok_ids)
                    ]
                    cands.append(
                        SimpleNamespace(
                            token_ids=tok_ids,
                            finish_reason="stop",
                            text=text,
                            logprobs=lps,
                            routed_experts=routed,
                            weight_versions=["v0"],
                        )
                    )
                outs.append(SimpleNamespace(prompt_token_ids=prompt_ids, outputs=cands))
            return outs

    engine = VLLMGRPOEngine(
        weights=model_dir,
        model_family="inkling2_loop",
        llm=_FakeLLM(),
        lora_request_factory=lambda name, int_id, path: SimpleNamespace(
            adapter_name=name, int_id=int_id, path=path
        ),
        sampling_params_factory=lambda **kw: dict(kw),
    )
    shutdown_evt = threading.Event()
    server = HTTPServer(("127.0.0.1", 0), make_handler(engine, shutdown_evt))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://127.0.0.1:{server.server_address[1]}"


_TINY_GLM5_FSDP_SCRIPT_PREAMBLE = """
import types
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

class _TinyKdaAttn(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.forget_gate = nn.Module()
        self.forget_gate.f_a_proj = nn.Linear(hidden, hidden // 2, bias=False)
        self.forget_gate.f_b_proj = nn.Linear(hidden // 2, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fg = self.forget_gate.f_b_proj(torch.tanh(self.forget_gate.f_a_proj(x)))
        return self.o_proj(torch.tanh(self.q_proj(x))) + 0.1 * fg

class _TinyMLP(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.up_proj = nn.Linear(hidden, hidden * 2, bias=False)
        self.down_proj = nn.Linear(hidden * 2, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.up_proj(x)))

class _TinyLayer(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.self_attn = _TinyKdaAttn(hidden)
        self.mlp = _TinyMLP(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.1 * self.self_attn(x)
        x = x + 0.1 * self.mlp(x)
        return x

class _TinyGlm5CausalLM(nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 16, num_layers: int = 2):
        super().__init__()
        self.config = types.SimpleNamespace(
            model_type="glm5_next", vocab_size=vocab, hidden_size=hidden
        )
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.embed_tokens = nn.Embedding(vocab, hidden)
        self.model.language_model.layers = nn.ModuleList(
            [_TinyLayer(hidden) for _ in range(num_layers)]
        )
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def get_input_embeddings(self):
        return self.model.language_model.embed_tokens

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        return {"input_ids": input_ids, **kwargs}

    def forward(self, input_ids: torch.Tensor, attention_mask=None, logits_to_keep: int = 0, **kwargs):
        del attention_mask, kwargs
        h = self.model.language_model.embed_tokens(input_ids)
        if self.training and torch.is_grad_enabled():
            h = h.detach().requires_grad_(True)
        for layer in self.model.language_model.layers:
            if self.training and torch.is_grad_enabled():
                h = torch.utils.checkpoint.checkpoint(layer, h, use_reentrant=False)
            else:
                h = layer(h)
        if isinstance(logits_to_keep, int) and logits_to_keep > 0:
            h = h[:, -logits_to_keep:, :]
        return types.SimpleNamespace(logits=self.lm_head(h))

def build_glm5_fsdp_tiny(mesh, *, seed: int = 42, lora_rank: int = 4, reshard_after_forward: bool = False):
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    torch.manual_seed(seed)
    base = _TinyGlm5CausalLM()
    for p in base.parameters():
        p.requires_grad_(False)
    lora_cfg = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_rank * 2,
        lora_dropout=0.0,
        target_modules=["q_proj", "o_proj", "f_a_proj", "f_b_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, lora_cfg)
    for n, p in model.named_parameters():
        if ".lora_" in n:
            p.data = p.data.to(torch.float32)
            p.requires_grad_(True)
        else:
            p.requires_grad_(False)
    if mesh is not None:
        mp_policy = MixedPrecisionPolicy(param_dtype=None, reduce_dtype=torch.float32)
        inner = model.get_base_model()
        for layer in inner.model.language_model.layers:
            fully_shard(layer.mlp, mesh=mesh, mp_policy=mp_policy, reshard_after_forward=reshard_after_forward)
            fully_shard(layer, mesh=mesh, mp_policy=mp_policy, reshard_after_forward=reshard_after_forward)
        fully_shard(model, mesh=mesh, mp_policy=mp_policy, reshard_after_forward=reshard_after_forward)
    return model
"""


# ---------------------------------------------------------------------------
# Tier 3: Cross-Feature Pairwise Interactions (E2E-T3-01 .. E2E-T3-20)
# ---------------------------------------------------------------------------


def test_e2e_t3_01_pure_stdlib_rewards_import_and_live_http_score() -> None:
    """E2E-T3-01 (F1 + F4): Importing nlop.rewards in isolated Python pulls zero ML deps while serving /score."""
    code = """
import json
import sys
import urllib.request
from types import SimpleNamespace

from nlop.rewards import (
    ControlProbe,
    RewardCandidateResult,
    RewardHTTPClient,
    RewardServer,
    SpoolRewardBackend,
)

heavy = {"torch", "transformers", "peft", "safetensors", "numpy", "PIL", "wandb", "vllm"}
assert not (set(sys.modules) & heavy), f"Leaked heavy deps at import: {set(sys.modules) & heavy}"
assert SpoolRewardBackend is not None

def _score(cands):
    return [
        RewardCandidateResult(
            candidate_id=c.candidate_id,
            reward=1.0 if "ok" in c.completion else 0.0,
            passed="ok" in c.completion,
            metrics={"len": float(len(c.completion))},
        )
        for c in cands
    ]

controls = [
    ControlProbe(name="pos", completion="ok", expect_passed=True, exact_reward=1.0),
    ControlProbe(name="neg", completion="bad", expect_passed=False, exact_reward=0.0),
]

srv = RewardServer(
    SimpleNamespace(score_batch=_score), controls=controls, host="127.0.0.1", port=0, batch=True
)
srv.start()
try:
    with urllib.request.urlopen(f"{srv.url}/health", timeout=3.0) as resp:
        assert resp.status == 200
        health = json.loads(resp.read().decode("utf-8"))
        assert health["status"] == "ok"
        assert health["controls_count"] == 2
    with RewardHTTPClient(srv.url) as client:
        res = client.score_batch(
            [{"candidate_id": "c1", "completion": "ok!"}],
            request_id="req-t3-01",
        )
        assert res.controls_passed is True
        assert res.rewards == [1.0]
        assert res.results[0].metrics == {"len": 3.0}
finally:
    srv.close()

assert not (set(sys.modules) & heavy), f"Leaked heavy deps after HTTP score: {set(sys.modules) & heavy}"
print("T3_01_OK")
"""
    res = exec_clean_python(code, isolated=True)
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "T3_01_OK" in res.stdout


def test_e2e_t3_02_data_load_rows_multi_family_sft_pair_and_assistant_masking(
    tmp_path: Path,
) -> None:
    """E2E-T3-02 (F2 + F3): load_rows + render_family_sft_pair + assistant_token_labels across 3 families."""
    data_dir = tmp_path / "multi_family_data"
    write_jsonl_dataset_rows(
        data_dir,
        [
            {"id": "row-qwen", "split": "train", "prompt": "Add 1 and 2.", "target": "3"},
            {"id": "row-ink", "split": "train", "prompt": "Add 3 and 4.", "target": "7"},
            {"id": "row-glm", "split": "val", "prompt": "Add 5 and 6.", "target": "11"},
        ],
    )
    train_rows, eval_rows, digest = nlop_data.load_rows(data_dir, vision=False)
    assert len(train_rows) == 2
    assert len(eval_rows) == 1
    assert len(digest) == 64

    all_rows = train_rows + eval_rows
    family_configs = [
        ("qwen3_5", {"reasoning_effort": "low"}, "<|im_end|>"),
        ("inkling2_loop", {"reasoning_effort": 0.0}, "<|end_message|>"),
        ("glm5_next", {"reasoning_effort": "low"}, "<|user|>"),
    ]
    for fam_name, kwargs, eos_marker in family_configs:
        proc = FakeChatProcessor(family=fam_name, strict_effort=(fam_name == "glm5_next"))
        for row in all_rows:
            prompt_text, full_text = render_family_sft_pair(
                fam_name,
                proc,
                [{"role": "user", "content": row["prompt"]}],
                row["target"],
                **kwargs,
            )
            assert full_text.startswith(prompt_text)
            comp_text = full_text[len(prompt_text) :]
            assert eos_marker in comp_text
            assert row["target"] in comp_text

            prompt_ids = [ord(ch) + 10 for ch in prompt_text]
            comp_ids = [ord(ch) + 10 for ch in comp_text]
            full_ids = prompt_ids + comp_ids
            labels = nlop_data.assistant_token_labels(prompt_ids, full_ids)
            assert labels[: len(prompt_ids)] == [-100] * len(prompt_ids)
            assert labels[len(prompt_ids) :] == comp_ids


def test_e2e_t3_03_parse_thinking_trace_truncation_safety_with_code_sandbox(
    tmp_path: Path,
) -> None:
    """E2E-T3-03 (F3 + F6): Truncated thinking never executes in code_sandbox RewardServer; clean code scores 1.0."""
    sentinel = tmp_path / "must_not_be_created.txt"
    tasks = load_code_tasks()
    sample_sol = tasks["code_01"]["sample_solution"]

    qwen_adapter = get_model_family("qwen3_5")
    ink_adapter = get_model_family("inkling2_loop")

    unclosed_qwen = f"import os\nopen({str(sentinel)!r}, 'w').write('leak')"
    parsed_q = qwen_adapter.parse_thinking_trace(
        unclosed_qwen, prefilled_open=True, finish_reason="length"
    )
    assert parsed_q.truncated_in_thinking is True
    assert parsed_q.final_text == ""
    assert parsed_q.code == ""
    assert parsed_q.ended_cleanly is False

    unclosed_ink = f"<|content_thinking|>import os\nopen({str(sentinel)!r}, 'w').write('leak')"
    parsed_i = ink_adapter.parse_thinking_trace(
        unclosed_ink, prefilled_open=False, finish_reason="length"
    )
    assert parsed_i.truncated_in_thinking is True
    assert parsed_i.final_text == ""
    assert parsed_i.code == ""

    parsed_clean = qwen_adapter.parse_thinking_trace(
        sample_sol.removeprefix("<think>"), prefilled_open=True, finish_reason="stop"
    )
    assert parsed_clean.truncated_in_thinking is False
    assert "def two_sum" in parsed_clean.code

    srv = build_code_server(host="127.0.0.1", port=0)
    srv.start()
    try:
        with RewardHTTPClient(srv.url) as client:
            batch = client.score_batch(
                [
                    {
                        "candidate_id": "trunc-qwen",
                        "task_id": "code_01",
                        "completion": parsed_q.code,
                        "metadata": {"truncated_in_thinking": parsed_q.truncated_in_thinking},
                    },
                    {
                        "candidate_id": "trunc-ink",
                        "task_id": "code_01",
                        "completion": parsed_i.code,
                        "metadata": {"truncated_in_thinking": parsed_i.truncated_in_thinking},
                    },
                    {
                        "candidate_id": "trunc-raw-ink",
                        "task_id": "code_01",
                        "completion": unclosed_ink,
                    },
                    {
                        "candidate_id": "clean-sol",
                        "task_id": "code_01",
                        "completion": parsed_clean.code,
                    },
                ]
            )
        assert batch.controls_passed is True
        assert batch.rewards == [0.0, 0.0, 0.0, 1.0]
        assert batch.passed == [False, False, False, True]
        assert batch.results[0].status == "no_code"
        assert batch.results[1].status == "no_code"
        assert batch.results[2].status == "truncated_thinking"
        assert batch.results[3].metrics["passed_tests"] == 3.0
        assert batch.results[3].metrics["total_tests"] == 3.0
        assert "latency_seconds" in batch.results[3].metrics
        assert not sentinel.exists()
    finally:
        srv.close()


def test_e2e_t3_04_polymorphic_reward_backend_math_and_code_servers() -> None:
    """E2E-T3-04 (F4 + F5 + F6): Generic RewardHTTPClient scores both math_verifiable and code_sandbox identically."""
    math_tasks = load_math_tasks()
    code_tasks = load_code_tasks()

    def _run_generic_scoring(
        backend: RewardBackend, items: list[dict[str, Any]]
    ) -> tuple[RewardBatchResult, dict[str, Any]]:
        assert isinstance(backend, RewardBackend)
        health = backend.health()  # type: ignore[attr-defined]
        res = backend.score_batch(items)
        return res, health

    math_srv = build_math_server(host="127.0.0.1", port=0)
    code_srv = build_code_server(host="127.0.0.1", port=0)
    math_srv.start()
    code_srv.start()
    try:
        with RewardHTTPClient(math_srv.url) as m_cli, RewardHTTPClient(code_srv.url) as c_cli:
            m_res, m_health = _run_generic_scoring(
                m_cli,
                [
                    {
                        "candidate_id": "m0",
                        "task_id": "math_01",
                        "completion": math_tasks["math_01"]["sample_solution"],
                    },
                    {
                        "candidate_id": "m1",
                        "task_id": "math_01",
                        "completion": "\\boxed{999}",
                    },
                ],
            )
            c_res, c_health = _run_generic_scoring(
                c_cli,
                [
                    {
                        "candidate_id": "c0",
                        "task_id": "code_01",
                        "completion": code_tasks["code_01"]["sample_solution"],
                    },
                    {
                        "candidate_id": "c1",
                        "task_id": "code_01",
                        "completion": "def two_sum(nums, target): return []",
                    },
                ],
            )
            assert m_health["fault_policy"] == "abort_never_zero"
            assert c_health["fault_policy"] == "abort_never_zero"
            assert m_cli.pinned_evaluator_identity == m_res.evaluator_identity
            assert c_cli.pinned_evaluator_identity == c_res.evaluator_identity
            assert m_cli.pinned_evaluator_identity != c_cli.pinned_evaluator_identity

            assert m_res.controls_passed is True and c_res.controls_passed is True
            assert m_res.rewards == [1.0, 0.0]
            assert c_res.rewards == [1.0, 0.0]
            assert set(m_res.results[0].metrics) == {"extracted", "matched"}
            assert set(c_res.results[0].metrics) == {
                "passed_tests",
                "total_tests",
                "latency_seconds",
            }
    finally:
        math_srv.close()
        code_srv.close()


def test_e2e_t3_05_output_dir_guard_vllm_export_verify_and_atomic_metrics(
    tmp_path: Path,
) -> None:
    """E2E-T3-05 (F2 + F3): prepare_output_directory + export_vllm_adapter + atomic_write_json + fail-closed rerun."""
    out_dir = tmp_path / "run_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "preflight.json").write_text('{"ok": true}\n', encoding="utf-8")

    nlop_data.prepare_output_directory(out_dir)
    assert (out_dir / "preflight.json").is_file()

    hf_dir = make_synthetic_hf_adapter_dir(out_dir / "adapter", family="inkling2_loop")
    vllm_dir = out_dir / "adapter-vllm"
    export_info = export_vllm_adapter(hf_dir, vllm_dir, family="inkling2_loop")
    assert export_info["format"] == "vllm-inkling2-loop-lora-v1"

    ver = verify_vllm_adapter_export(vllm_dir, family="inkling2_loop", expected_hf_dir=hf_dir)
    assert ver["verified"] is True

    metrics_path = out_dir / "metrics.json"
    atomic_write_json(metrics_path, {"eval_loss": 0.125, "verified": True})
    assert json.loads(metrics_path.read_text(encoding="utf-8"))["eval_loss"] == 0.125
    assert list(out_dir.glob("*.tmp*")) == []

    # Re-running prepare_output_directory fails closed without corrupting adapter-vllm/
    with pytest.raises(FileExistsError):
        nlop_data.prepare_output_directory(out_dir)

    ver_after = verify_vllm_adapter_export(vllm_dir, family="inkling2_loop", expected_hf_dir=hf_dir)
    assert ver_after["verified"] is True
    assert ver_after["payload_sha256"] == ver["payload_sha256"]


def test_e2e_t3_06_examples_static_and_runtime_agnosticism() -> None:
    """E2E-T3-06 (F5 + F6 + F13): Examples source files, sample tasks, and live /health+/score JSON have zero leaks."""
    pattern_groups = build_forbidden_pattern_groups()

    def _assert_clean_text(label: str, text: str) -> None:
        for group_name, patterns in pattern_groups.items():
            for pat_label, regex in patterns:
                hit = regex.search(text)
                assert hit is None, f"{label} leaked {group_name}/{pat_label}: {hit.group(0)!r}"

    for ex_subdir in ("math_verifiable", "code_sandbox"):
        ex_dir = REPO_ROOT / "examples" / ex_subdir
        for path in sorted(ex_dir.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                _assert_clean_text(str(path.relative_to(REPO_ROOT)), path.read_text("utf-8"))

    math_tasks = load_math_tasks()
    code_tasks = load_code_tasks()

    math_srv = build_math_server(host="127.0.0.1", port=0)
    code_srv = build_code_server(host="127.0.0.1", port=0)
    math_srv.start()
    code_srv.start()
    try:
        for name, base_url, payload in (
            (
                "math",
                math_srv.url,
                {
                    "request_id": "ag-math",
                    "candidates": [
                        {
                            "candidate_id": "ok",
                            "task_id": "math_01",
                            "completion": math_tasks["math_01"]["sample_solution"],
                        },
                        {
                            "candidate_id": "bad",
                            "task_id": "math_01",
                            "completion": "\\boxed{999}",
                        },
                    ],
                },
            ),
            (
                "code",
                code_srv.url,
                {
                    "request_id": "ag-code",
                    "candidates": [
                        {
                            "candidate_id": "ok",
                            "task_id": "code_01",
                            "completion": code_tasks["code_01"]["sample_solution"],
                        },
                        {
                            "candidate_id": "bad",
                            "task_id": "code_01",
                            "completion": "import os\n",
                        },
                    ],
                },
            ),
        ):
            code_h, health_doc = _http_get_json(f"{base_url}/health")
            assert code_h == 200
            _assert_clean_text(f"{name}:health", json.dumps(health_doc))
            code_s, score_doc = _http_post_json(f"{base_url}/score", payload)
            assert code_s == 200
            _assert_clean_text(f"{name}:score", json.dumps(score_doc))
    finally:
        math_srv.close()
        code_srv.close()


def test_e2e_t3_07_model_family_moe_layout_and_checkpoint_safe_r3() -> None:
    """E2E-T3-07 (F3 + F7 + F8): build_moe_layout + MoERoutingLayout + CheckpointSafeR3 across 3 MoE families."""

    def _build_family_router_model(
        *,
        router_cls_name: str,
        num_layers: int,
        moe_layer_ids: tuple[int, ...],
        num_experts: int,
        top_k: int,
        scoring_func: str,
        core_start: int = 0,
        core_end: int = 0,
        num_passes: int = 1,
    ) -> nn.Module:
        class _Router(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = nn.Parameter(torch.randn(num_experts, 8) * 0.05)

            def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                logits = F.linear(x, self.weight)
                probs = (
                    torch.softmax(logits, dim=-1)
                    if scoring_func == "softmax"
                    else torch.sigmoid(logits)
                )
                w, idx = torch.topk(probs, top_k, dim=-1)
                w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                return logits, w, idx

        _Router.__name__ = router_cls_name
        _Router.__qualname__ = router_cls_name
        moe_set = set(moe_layer_ids)

        class _Layer(nn.Module):
            def __init__(self, lid: int) -> None:
                super().__init__()
                self.proj = nn.Linear(8, 8, bias=False)
                self.gate = _Router() if lid in moe_set else None

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h = self.proj(x)
                if self.gate is not None:
                    flat = h.reshape(-1, 8)
                    _l, w, _i = self.gate(flat)
                    h = h + 0.05 * w.sum(dim=-1, keepdim=True).view(h.shape[0], h.shape[1], 1)
                return h

        class _Net(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = nn.ModuleList([_Layer(i) for i in range(num_layers)])

            def forward(self, x: torch.Tensor, *, use_ckpt: bool = False) -> torch.Tensor:
                for lid, layer in enumerate(self.layers):
                    passes = num_passes if (core_start <= lid < core_end) else 1
                    for _ in range(passes):
                        if use_ckpt:
                            x = torch.utils.checkpoint.checkpoint(layer, x, use_reentrant=False)
                        else:
                            x = layer(x)
                return x

        return _Net()

    specs = [
        (
            "inkling2_loop",
            INKLING2_MINI_LAYOUT,
            {
                "model_type": "inkling2_loop",
                "num_hidden_layers": 24,
                "core_start": 6,
                "core_end": 18,
                "num_passes": 3,
                "num_experts": 128,
                "num_experts_per_tok": 8,
            },
            "uint8",
        ),
        (
            "qwen3_5_moe",
            QWEN35_MOE_35B_LAYOUT,
            {
                "model_type": "qwen3_5_moe",
                "text_config": {
                    "model_type": "qwen3_5_moe_text",
                    "num_hidden_layers": 40,
                    "num_experts": 256,
                    "num_experts_per_tok": 8,
                },
            },
            "uint8",
        ),
        (
            "glm5_next",
            GLM5_FLASH_LAYOUT,
            {
                "model_type": "glm5_next",
                "text_config": {
                    "model_type": "glm5_next_text",
                    "num_hidden_layers": 45,
                    "first_k_dense_replace": 3,
                    "n_routed_experts": 288,
                    "num_experts_per_tok": 8,
                },
            },
            "uint16",
        ),
    ]

    for fam_name, expected_layout, cfg_dict, expected_dtype in specs:
        fam = get_model_family(fam_name)
        layout = fam.build_moe_layout(cfg_dict)
        assert layout == expected_layout
        assert layout.routed_experts_dtype_name == expected_dtype

        net = _build_family_router_model(
            router_cls_name=fam.router_class_names[0],
            num_layers=layout.num_hidden_layers,
            moe_layer_ids=layout.effective_moe_layer_ids,
            num_experts=layout.num_experts,
            top_k=layout.num_experts_per_tok,
            scoring_func=fam.r3_scoring_func,
            core_start=layout.core_start,
            core_end=layout.core_end,
            num_passes=layout.num_passes,
        )
        r3 = CheckpointSafeR3(
            net,
            router_class_names=fam.router_class_names,
            scoring_func=fam.r3_scoring_func,
            cast_weights_to_logits_dtype=fam.r3_cast_weights_to_logits_dtype,
            norm_topk_prob=fam.r3_norm_topk_prob,
            require_routers=True,
        )
        assert r3.router_count == layout.num_moe_layers

        seq_len = 4
        x = torch.randn(1, seq_len, 8, requires_grad=True)
        arr = [
            [
                [
                    (275 if (k == 0 and layout.num_experts > 256) else (t + v + k) % 16)
                    for k in range(layout.num_experts_per_tok)
                ]
                for v in range(layout.num_layer_visits)
            ]
            for t in range(seq_len)
        ]
        raw = encode_npy_bytes_u16(arr) if layout.num_experts > 256 else encode_npy_bytes_u8(arr)
        shape, descr, flat = decode_npy_bytes(raw)
        assert shape == (seq_len, layout.num_layer_visits, layout.num_experts_per_tok)
        assert descr == ("<u2" if layout.num_experts > 256 else "|u1")
        if layout.num_experts > 256:
            assert 275 in flat

        nested = [
            [
                flat[
                    (t * layout.num_layer_visits + v) * layout.num_experts_per_tok : (
                        t * layout.num_layer_visits + v + 1
                    )
                    * layout.num_experts_per_tok
                ]
                for v in range(layout.num_layer_visits)
            ]
            for t in range(seq_len)
        ]
        snap = vllm_routed_experts_to_r3_snapshot(
            nested, router_keys_by_layer=r3.router_indices, layout=layout, as_torch=True
        )
        net.train()
        r3.start_replay(snap, record_bwd=True)
        out = net(x, use_ckpt=True)
        r3.set_phase("backward")
        out.pow(2).mean().backward()
        r3.verify_bwd_empty()
        r3.remove()


def test_e2e_t3_08_spool_reward_backend_with_fsdp_grpo_fault_preserves_checkpoint(
    tmp_path: Path,
    cpu_gloo_spawn: Callable[..., Any],
) -> None:
    """E2E-T3-08 (F4 + F12): SpoolRewardBackend + fsdp_grpo metrics; 503/spool fault aborts before step & keeps ckpt."""
    spool_dir = tmp_path / "spool"
    (spool_dir / "reward_requests").mkdir(parents=True, exist_ok=True)
    (spool_dir / "reward_responses").mkdir(parents=True, exist_ok=True)
    ckpt_dir = tmp_path / "ckpt_step_1"
    data_dir = tmp_path / "data"
    write_jsonl_dataset_rows(data_dir, [{"id": "t0", "split": "train", "prompt": "Solve 1+1"}])

    spool_state = {"fail_control": False}

    def _scorer(cands: list[Any]) -> list[RewardCandidateResult]:
        if spool_state["fail_control"]:
            raise RewardMeasurementFault("evaluator", "injected spool evaluator fault")
        out = []
        for idx, c in enumerate(cands):
            if c.candidate_id.startswith("__control__"):
                out.append(
                    RewardCandidateResult(candidate_id=c.candidate_id, reward=1.0, passed=True)
                )
            else:
                r = 1.0 if idx % 2 == 0 else 0.0
                out.append(
                    RewardCandidateResult(
                        candidate_id=c.candidate_id,
                        reward=r,
                        passed=bool(r),
                        metrics={"custom_accuracy": r, "latency_ms": 12.5},
                    )
                )
        return out

    probe = ControlProbe(name="pos", completion="ok", expect_passed=True, exact_reward=1.0)
    srv = RewardServer(SimpleNamespace(score_batch=_scorer), controls=[probe], batch=True)
    stop_evt = threading.Event()
    srv_thread = threading.Thread(
        target=lambda: srv.serve_spool(
            spool_dir,
            poll_interval=0.02,
            timeout=25.0,
            fail_fast=False,
            stop_when=stop_evt.is_set,
        ),
        daemon=True,
    )
    srv_thread.start()

    # Step 1: clean spool scoring -> fsdp_grpo._collect_valid_step_items -> 2-rank FSDP2 update -> checkpoint
    # Step 2: write trigger file on host so spool switches to fault mode; verify rank-0 fault aborts before opt.step
    fault_flag = tmp_path / "trigger_fault.flag"

    def _watch_fault() -> None:
        while not stop_evt.is_set():
            if fault_flag.exists():
                spool_state["fail_control"] = True
                return
            time.sleep(0.02)

    watch_thread = threading.Thread(target=_watch_fault, daemon=True)
    watch_thread.start()

    script = f"""
from pathlib import Path
import torch
import torch.distributed as dist
from nlop.node_lora import fsdp_grpo, fsdp_loader
from nlop.rewards import RewardMeasurementFault, SpoolRewardBackend
{_TINY_GLM5_FSDP_SCRIPT_PREAMBLE}

def worker(rank, world_size, mesh):
    model = build_glm5_fsdp_tiny(mesh, seed=21, reshard_after_forward=False)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1e-2)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda _s: 1.0)
    identity = {{"workflow": "node_online_grpo", "model_family": "glm5_next", "world_size": world_size}}
    identity_box = {{"evaluator_identity": None}}

    spool_be = SpoolRewardBackend({str(spool_dir)!r}, timeout_seconds=10.0, poll_interval=0.02) if rank == 0 else None

    # --- Step 1 (healthy spool with extensible metrics) ---
    step1_pack = None
    if rank == 0:
        assert spool_be is not None
        prompts = [{{"id": "t0", "prompt_text": "Solve 1+1"}}]
        vtasks = [{{
            "task_id": "t0",
            "candidates": [
                {{"candidate_id": "c0", "final_text": "2", "finish_reason": "stop", "token_count": 2, "token_ids": [5, 6], "old_logprobs": [-0.5, -0.5]}},
                {{"candidate_id": "c1", "final_text": "3", "finish_reason": "stop", "token_count": 2, "token_ids": [7, 8], "old_logprobs": [-0.5, -0.5]}},
            ],
        }}]
        collected = fsdp_grpo._collect_valid_step_items(
            step_prompts=prompts,
            vllm_tasks=vtasks,
            reward_backend=spool_be,
            global_step=1,
            policy_version=0,
            advantage_norm="dr_grpo",
            on_control_fault="abort",
            max_consecutive_control_faults=2,
            identity_box=identity_box,
            consecutive_control_faults=0,
        )
        assert collected["mean_metrics"]["custom_accuracy"] == 0.5
        assert collected["mean_metrics"]["latency_ms"] == 12.5
        step1_pack = fsdp_grpo.plan_grpo_waves(collected["valid_items"], world_size)

    waves = fsdp_grpo._broadcast_object_from_rank0(step1_pack, rank=rank)
    opt.zero_grad(set_to_none=True)
    for w in waves:
        slot = w[rank]
        toks = torch.tensor([slot["token_ids"]], dtype=torch.long)
        loss = model(toks).logits.float().pow(2).mean() * float(slot["loss_scale"])
        loss.backward()
    barrier = fsdp_grpo.collective_fail_closed_barrier(
        local_parity_failed=False, local_nonfinite_grad=False, device=torch.device("cpu")
    )
    assert barrier["should_abort"] is False
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)

    state1 = {{
        "global_step": 1, "policy_version": 1, "optimizer_steps": 1,
        "curriculum_cursor": 1, "curriculum_order": [0], "epoch": 0, "ref_mode": "disable_adapter",
    }}
    fsdp_loader.save_fsdp_grpo_checkpoint(
        {str(ckpt_dir)!r}, model=model, optimizer=opt, scheduler=sched,
        state=state1, identity=identity, rank=rank,
    )
    dist.barrier()

    snap_after_step1 = {{n: fsdp_loader._param_local_view(p).detach().clone() for n, p in model.named_parameters() if p.requires_grad}}

    # --- Step 2 (spool triggers abort_never_zero fault) ---
    if rank == 0:
        Path({str(fault_flag)!r}).write_text("1", encoding="utf-8")
        import time as _t
        _t.sleep(0.08)

    def _run_step2_reward():
        assert spool_be is not None
        return fsdp_grpo._collect_valid_step_items(
            step_prompts=[{{"id": "t0", "prompt_text": "Solve 1+1"}}],
            vllm_tasks=[{{"task_id": "t0", "candidates": [
                {{"candidate_id": "c2", "final_text": "2", "finish_reason": "stop", "token_count": 2}},
                {{"candidate_id": "c3", "final_text": "3", "finish_reason": "stop", "token_count": 2}},
            ]}}],
            reward_backend=spool_be,
            global_step=2, policy_version=1, advantage_norm="dr_grpo",
            on_control_fault="abort", max_consecutive_control_faults=2,
            identity_box=identity_box, consecutive_control_faults=0,
        )

    caught = None
    try:
        fsdp_loader._run_rank0_and_broadcast_error(_run_step2_reward, rank=rank, context="spool reward step 2")
    except (RewardMeasurementFault, RuntimeError) as exc:
        caught = str(exc)
    assert caught is not None and "spool evaluator fault" in caught

    # Weights must be untouched and step-1 checkpoint remains valid
    for n, p in model.named_parameters():
        if p.requires_grad:
            assert torch.equal(fsdp_loader._param_local_view(p), snap_after_step1[n])
    inspected = fsdp_loader.inspect_fsdp_grpo_checkpoint({str(ckpt_dir)!r}, expected_identity=identity)
    assert inspected["state"]["global_step"] == 1
"""
    try:
        res = cpu_gloo_spawn(script, world_size=2, timeout=30.0)
        assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    finally:
        stop_evt.set()
        (spool_dir / "exit.json").write_text('{"exit": true}\n', encoding="utf-8")
        srv_thread.join(timeout=3.0)
        watch_thread.join(timeout=2.0)


def test_e2e_t3_09_workflows_registry_matches_cli_help_and_contracts() -> None:
    """E2E-T3-09 (F2 + F9 + F12): WORKFLOWS entries match actual module --help CLIs & artifact/gpu contracts."""
    assert set(WORKFLOWS) == {
        "sft_lora",
        "rl_lora",
        "online_grpo",
        "node_sft_rft",
        "node_online_grpo",
        "reward_server",
    }
    assert WORKFLOWS["reward_server"].gpus == 0

    env = make_clean_python_env()
    for name, wf in WORKFLOWS.items():
        assert len(wf.artifact_contract) >= 1
        assert bool(wf.failure_behavior)
        if wf.kind in ("sft", "rl"):
            assert wf.gpus >= 1
        proc = subprocess.run(
            [sys.executable, "-m", wf.module, "--help"],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        assert proc.returncode == 0, f"{name} ({wf.module}) --help failed: {proc.stderr}"
        if wf.kind == "reward":
            assert "--scorer" in proc.stdout and "--port" in proc.stdout
        else:
            assert "--output-dir" in proc.stdout and "--model" in proc.stdout


def test_e2e_t3_10_family_export_node_spec_and_vllm_rust_client_hot_reload(
    tmp_path: Path,
    fake_vllm_http_server: Any,
) -> None:
    """E2E-T3-10 (F3 + F11 + F12): ModelFamilyAdapter + NodeModelLoaderSpec export verified by VLLMRustClient."""
    # 1. GLM-5 family export + NodeModelLoaderSpec export/verify
    glm_hf = make_synthetic_hf_adapter_dir(tmp_path / "glm_hf", family="glm5_next")
    glm_vllm_fam = tmp_path / "glm_vllm_fam"
    glm_vllm_spec = tmp_path / "glm_vllm_spec"
    glm_fam = get_model_family("glm5_next")
    glm_spec = fsdp_loader.get_node_loader_spec("glm5_next")
    glm_exp_fam = glm_fam.export_vllm_adapter(glm_hf, glm_vllm_fam)
    assert glm_exp_fam["format"] == "vllm-native-hf-peft-v1"
    assert (
        glm_fam.verify_vllm_adapter_export(glm_vllm_fam, expected_hf_dir=glm_hf)["verified"] is True
    )
    glm_exp_spec = glm_spec.export_vllm_adapter(glm_hf, glm_vllm_spec)
    assert glm_exp_spec["format"] == "vllm-glm5-next-lora-v1"
    assert glm_spec.verify_vllm_adapter(glm_vllm_spec, expected_hf_dir=glm_hf)["verified"] is True

    # 2. Inkling2 NodeModelLoaderSpec export (HF names) + ModelFamilyAdapter verify
    ink_hf_a = _make_inkling2_hf_adapter_dir(tmp_path / "ink_hf_a", preset="attn5", scale=1.0)
    ink_hf_b = _make_inkling2_hf_adapter_dir(tmp_path / "ink_hf_b", preset="attn5", scale=2.0)
    ink_vllm_a = tmp_path / "ink_vllm_a"
    ink_vllm_b = tmp_path / "ink_vllm_b"
    ink_fam = get_model_family("inkling2")
    ink_spec = fsdp_loader.get_node_loader_spec("inkling2")
    ink_spec.export_vllm_adapter(ink_hf_a, ink_vllm_a)
    ink_spec.export_vllm_adapter(ink_hf_b, ink_vllm_b)
    assert ink_fam.verify_vllm_adapter_export(ink_vllm_a, expected_hf_dir=ink_hf_a)["verified"]
    assert ink_fam.verify_vllm_adapter_export(ink_vllm_b, expected_hf_dir=ink_hf_b)["verified"]

    state = FakeVLLMServerState(
        base_model="Inkling-2-Small",
        model_family="inkling2",
        num_experts=16,
        num_experts_per_tok=4,
        num_layer_visits=2,
        hot_reload_lp_shift=-0.45,
    )
    with fake_vllm_http_server(state=state) as (srv_state, base_url):
        client = vllm_rust_client.VLLMRustClient(
            vllm_rust_client.VLLMRustClientConfig(
                base_url=base_url,
                base_model="Inkling-2-Small",
                model_family="inkling2",
                layout=MoERoutingLayout(
                    num_hidden_layers=2, num_passes=1, num_experts=16, num_experts_per_tok=4
                ),
            )
        )
        client.load_lora_adapter("policy-v1", ink_vllm_a)
        client.load_lora_adapter("policy-v1b", ink_vllm_b)
        assert srv_state.loaded_adapters["policy-v1"] == str(ink_vllm_a)
        assert srv_state.loaded_adapters["policy-v1b"] == str(ink_vllm_b)

        probe = client.probe_lora_hot_reload(
            "Solve x", adapter_a="policy-v1", adapter_b="policy-v1b"
        )
        assert probe["logprobs_changed"] is True
        assert math.isclose(probe["max_abs"], 0.45, rel_tol=1e-6)


def test_e2e_t3_11_r3_hybrid_u16_layout_vllm_worker_ipc_and_parity_gate(
    tmp_path: Path,
) -> None:
    """E2E-T3-11 (F7 + F8): VLLMGRPOEngine 288E hybrid u16 .npy IPC -> R3 replay (use_reentrant=False) + parity."""
    weights_dir = tmp_path / "glm5_weights"
    weights_dir.mkdir()
    (weights_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "glm5_next",
                "num_hidden_layers": 45,
                "first_k_dense_replace": 3,
                "n_routed_experts": 288,
                "num_experts_per_tok": 8,
            }
        ),
        encoding="utf-8",
    )

    torch.manual_seed(311)

    class Glm5NextTextTopkRouter(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(288, 16) * 0.03)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            logits = F.linear(x, self.weight)
            probs = torch.sigmoid(logits)
            w, idx = torch.topk(probs, 8, dim=-1)
            w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            return logits, w, idx

    class _HybridLayer(nn.Module):
        def __init__(self, is_moe: bool) -> None:
            super().__init__()
            self.proj = nn.Linear(16, 16, bias=False)
            self.gate = Glm5NextTextTopkRouter() if is_moe else None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.proj(x) * 0.1 + x
            if self.gate is not None:
                _l, w, _i = self.gate(h.reshape(-1, 16))
                h = h + 0.02 * w.sum(dim=-1, keepdim=True).view(h.shape[0], h.shape[1], 1)
            return h

    class _Hybrid45Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(32, 16)
            self.layers = nn.ModuleList([_HybridLayer(i >= 3) for i in range(45)])
            self.lm_head = nn.Linear(16, 32, bias=False)

        def forward(self, input_ids: torch.Tensor, *, use_ckpt: bool = False) -> torch.Tensor:
            h = self.embed(input_ids)
            if use_ckpt:
                h = h.detach().requires_grad_(True)
            for layer in self.layers:
                if use_ckpt:
                    h = torch.utils.checkpoint.checkpoint(layer, h, use_reentrant=False)
                else:
                    h = layer(h)
            return self.lm_head(h)

    model = _Hybrid45Model()
    r3 = CheckpointSafeR3(
        model,
        scoring_func="sigmoid",
        router_class_names=("Glm5NextTextTopkRouter",),
        require_routers=True,
    )
    assert r3.router_count == 42

    prompt_ids = [2, 3, 4]
    tok_ids = [5, 6, 31]

    class _HybridFakeLLM:
        def generate(self, inputs: list[dict[str, Any]], sp: Any, **kwargs: Any) -> list[Any]:
            del kwargs
            outs = []
            for _ in inputs:
                seq = torch.tensor([prompt_ids + tok_ids[:-1]], dtype=torch.long)
                r3.start_record()
                with torch.no_grad():
                    logits = model(seq, use_ckpt=False)[0, -len(tok_ids) :, :]
                snap_rec = r3.finalize_record()
                r3.stop()
                lps_vec = logits.float().log_softmax(-1)
                exact_lps = [float(lps_vec[i, tok].item()) for i, tok in enumerate(tok_ids)]

                # Build (T_total, 45, 8) uint16 routed experts array with >256 IDs (275, 287)
                t_tot = len(prompt_ids) + len(tok_ids) - 1
                routed = np.zeros((t_tot, 45, 8), dtype=np.uint16)
                for rk_idx, lid in zip(r3.router_indices, range(3, 45), strict=True):
                    routed[:, lid, :] = snap_rec[(rk_idx, 0)].numpy().astype(np.uint16)
                routed[:, 3, 0] = 287
                routed[:, 44, 1] = 275

                cands = [
                    SimpleNamespace(
                        token_ids=tok_ids,
                        finish_reason="stop",
                        text="<think>plan</think>42",
                        logprobs=[
                            {tok: SimpleNamespace(logprob=exact_lps[i])}
                            for i, tok in enumerate(tok_ids)
                        ],
                        routed_experts=routed,
                        weight_versions=["v0"],
                    )
                    for _ in range(int(sp["n"]))
                ]
                outs.append(SimpleNamespace(prompt_token_ids=prompt_ids, outputs=cands))
            return outs

    engine = VLLMGRPOEngine(
        weights=weights_dir,
        model_family="glm5_next",
        moe_layout=GLM5_FLASH_LAYOUT,
        logprobs_mode="raw_logprobs",
        llm=_HybridFakeLLM(),
        lora_request_factory=lambda n, i, p: SimpleNamespace(adapter_name=n, int_id=i, path=p),
        sampling_params_factory=lambda **kw: dict(kw),
    )
    shutdown_evt = threading.Event()
    srv = HTTPServer(("127.0.0.1", 0), make_handler(engine, shutdown_evt))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        base_url = f"http://127.0.0.1:{srv.server_address[1]}"
        ipc_dir = tmp_path / "ipc"
        code, gen = _http_post_json(
            f"{base_url}/generate",
            {
                "step": 1,
                "policy_version": 0,
                "model_family": "glm5_next",
                "group_size": 2,
                "routed_ipc_dir": str(ipc_dir),
                "sampling": {"stop_token_ids": [31]},
                "tasks": [{"task_id": "t0", "prompt": "Solve x"}],
            },
        )
        assert code == 200
        cand = gen["tasks"][0]["candidates"][0]
        npy_path = Path(cand["routed_experts_path"])
        assert npy_path.is_file()
        routed_arr = np.load(npy_path)
        assert routed_arr.dtype == np.uint16
        assert routed_arr.shape == (len(prompt_ids) + len(tok_ids) - 1, 45, 8)

        snap = vllm_routed_experts_to_r3_snapshot(
            routed_arr,
            router_keys_by_layer=r3.router_indices,
            layout=GLM5_FLASH_LAYOUT,
            as_torch=True,
        )
        assert len(snap) == 42
        assert int(snap[(r3.router_indices[0], 0)][0, 0].item()) == 287
        assert int(snap[(r3.router_indices[-1], 0)][0, 1].item()) == 275

        model.train()
        r3.start_replay(snap, record_bwd=True)
        seq = torch.tensor([prompt_ids + tok_ids[:-1]], dtype=torch.long)
        logits_rep = model(seq, use_ckpt=True)[0, -len(tok_ids) :, :]
        lps_rep = logits_rep.float().log_softmax(-1)
        learner_lps = [float(lps_rep[i, tok].item()) for i, tok in enumerate(tok_ids)]

        diag = cross_engine_parity_diagnostics(
            cand["old_logprobs"],
            learner_lps,
            OffPolicyCorrectionConfig(mode="tis_clipped_pg", max_k3_kl=0.01),
        )
        assert diag["passed"] is True
        assert diag["k3_kl"] <= 0.01

        r3.set_phase("backward")
        (-lps_rep.sum()).backward()
        r3.verify_bwd_empty()
    finally:
        r3.remove()
        srv.shutdown()
        srv.server_close()
        th.join(timeout=2.0)


def test_e2e_t3_12_r3_packed_quantized_experts_and_chunked_lm_head_backward() -> None:
    """E2E-T3-12 (F7 + F10): CheckpointSafeR3 + Inkling2QuantizedFrozenExperts (NVFP4/MXFP8) + chunked_completion_logprobs_fast."""
    torch.manual_seed(312)
    h_dim, i_dim, num_e, top_k, vocab, softcap = 32, 32, 8, 2, 48, 30.0

    class Inkling2TopKRouter(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(num_e, h_dim) * 0.08)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            logits = F.linear(x.float(), self.weight.float())
            probs = torch.sigmoid(logits)
            w, idx = torch.topk(probs, top_k, dim=-1)
            w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            return logits, w, idx

    def _build_pair(quant_modes: tuple[str, str]):
        g = torch.Generator().manual_seed(3120)

        class _PackedLayer(nn.Module):
            def __init__(self, qm: str) -> None:
                super().__init__()
                self.q_proj = nn.Linear(h_dim, h_dim, bias=False)
                self.gate = Inkling2TopKRouter()
                self.experts = inkling2_patches.make_inkling2_quantized_frozen_experts(
                    num_experts=num_e,
                    hidden_dim=h_dim,
                    intermediate_dim=i_dim,
                    quant_mode=qm,
                    chunk_size=2,
                )
                with torch.no_grad():
                    if qm == "nvfp4":
                        self.experts.w13_weight.copy_(
                            torch.randint(
                                0,
                                256,
                                self.experts.w13_weight.shape,
                                generator=g,
                                dtype=torch.uint8,
                            )
                        )
                        self.experts.w13_weight_scale.copy_(
                            (
                                torch.rand(self.experts.w13_weight_scale.shape, generator=g) * 64.0
                                + 16.0
                            ).to(torch.float8_e4m3fn)
                        )
                        self.experts.w13_weight_amax.copy_(
                            torch.rand((num_e,), generator=g) * 4.0 + 1.0
                        )
                        self.experts.w2_weight.copy_(
                            torch.randint(
                                0, 256, self.experts.w2_weight.shape, generator=g, dtype=torch.uint8
                            )
                        )
                        self.experts.w2_weight_scale.copy_(
                            (
                                torch.rand(self.experts.w2_weight_scale.shape, generator=g) * 64.0
                                + 16.0
                            ).to(torch.float8_e4m3fn)
                        )
                        self.experts.w2_weight_amax.copy_(
                            torch.rand((num_e,), generator=g) * 4.0 + 1.0
                        )
                    else:
                        self.experts.w13_weight.copy_(
                            (torch.randn(self.experts.w13_weight.shape, generator=g) * 0.4).to(
                                torch.float8_e4m3fn
                            )
                        )
                        self.experts.w13_weight_scale.copy_(
                            torch.randint(
                                124,
                                129,
                                self.experts.w13_weight_scale.shape,
                                generator=g,
                                dtype=torch.uint8,
                            )
                        )
                        self.experts.w2_weight.copy_(
                            (torch.randn(self.experts.w2_weight.shape, generator=g) * 0.4).to(
                                torch.float8_e4m3fn
                            )
                        )
                        self.experts.w2_weight_scale.copy_(
                            torch.randint(
                                124,
                                129,
                                self.experts.w2_weight_scale.shape,
                                generator=g,
                                dtype=torch.uint8,
                            )
                        )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                b, s, h = x.shape
                att = self.q_proj(x)
                flat = (x + 0.1 * att).reshape(-1, h)
                _l, rw, idx = self.gate(flat)
                moe = self.experts(flat, idx, rw).reshape(b, s, h)
                return x + 0.1 * att + 0.1 * moe

        class _PackedBackbone(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed_tokens = nn.Embedding(vocab, h_dim)
                self.embed_tokens.weight.requires_grad_(False)
                self.layers = nn.ModuleList([_PackedLayer(qm) for qm in quant_modes])

            def forward(
                self, input_ids: torch.Tensor, attention_mask: Any = None, **_kwargs: Any
            ) -> SimpleNamespace:
                del attention_mask
                h = self.embed_tokens(input_ids).detach().requires_grad_(True)
                for layer in self.layers:
                    h = torch.utils.checkpoint.checkpoint(layer, h, use_reentrant=False)
                return SimpleNamespace(last_hidden_state=h)

        class _PackedModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.config = SimpleNamespace(
                    model_type="inkling2",
                    final_logit_softcapping=softcap,
                )
                self.model = _PackedBackbone()
                self.lm_head = nn.Linear(h_dim, vocab, bias=False)
                self.lm_head.weight.requires_grad_(False)
                self.logit_softcap = SimpleNamespace(softcap=softcap)

            def forward(
                self, input_ids: torch.Tensor, attention_mask: Any = None, logits_to_keep: int = 0
            ) -> SimpleNamespace:
                h = self.model(input_ids, attention_mask=attention_mask).last_hidden_state
                if logits_to_keep > 0:
                    h = h[:, -logits_to_keep:, :]
                logits = torch.tanh(self.lm_head(h).float() / softcap) * softcap
                return SimpleNamespace(logits=logits, last_hidden_state=h)

        return _PackedModel()

    packed_model = _build_pair(("nvfp4", "mxfp8"))

    # Build dense dequantized reference sharing identical embed, q_proj, gate, and lm_head weights
    class _DenseRefLayer(nn.Module):
        def __init__(self, src_layer: nn.Module, qm: str) -> None:
            super().__init__()
            self.q_proj = copy.deepcopy(src_layer.q_proj)
            self.gate = copy.deepcopy(src_layer.gate)
            ex = src_layer.experts
            if qm == "nvfp4":
                w13 = inkling2_patches.dequantize_nvfp4_experts(
                    ex.w13_weight,
                    ex.w13_weight_scale,
                    ex.w13_weight_amax,
                    ex.w13_weight_outer_scale_denominator,
                    out_dtype=torch.float32,
                )
                w2 = inkling2_patches.dequantize_nvfp4_experts(
                    ex.w2_weight,
                    ex.w2_weight_scale,
                    ex.w2_weight_amax,
                    ex.w2_weight_outer_scale_denominator,
                    out_dtype=torch.float32,
                )
            else:
                w13 = inkling2_patches.dequantize_mxfp8_experts(
                    ex.w13_weight, ex.w13_weight_scale, out_dtype=torch.float32
                )
                w2 = inkling2_patches.dequantize_mxfp8_experts(
                    ex.w2_weight, ex.w2_weight_scale, out_dtype=torch.float32
                )
            self.register_buffer("w13", w13)
            self.register_buffer("w2", w2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, s, h = x.shape
            att = self.q_proj(x)
            flat = (x + 0.1 * att).reshape(-1, h)
            _l, rw, idx = self.gate(flat)
            out_slots = []
            for t_i in range(flat.shape[0]):
                tok_acc = torch.zeros(h, dtype=torch.float32)
                for k_i in range(top_k):
                    eid = int(idx[t_i, k_i].item())
                    proj = F.linear(flat[t_i], self.w13[eid])
                    gf, uf = proj[0::2], proj[1::2]
                    act = (
                        (torch.tanh(gf / 4.0) * 4.0)
                        * torch.sigmoid(gf)
                        * (torch.tanh(uf / 25.0) * 25.0)
                    )
                    tok_acc = tok_acc + F.linear(act, self.w2[eid]) * rw[t_i, k_i]
                out_slots.append(tok_acc)
            moe = torch.stack(out_slots, dim=0).reshape(b, s, h)
            return x + 0.1 * att + 0.1 * moe

    class _DenseRefModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = copy.deepcopy(packed_model.model.embed_tokens)
            self.layers = nn.ModuleList(
                [
                    _DenseRefLayer(packed_model.model.layers[0], "nvfp4"),
                    _DenseRefLayer(packed_model.model.layers[1], "mxfp8"),
                ]
            )
            self.lm_head = copy.deepcopy(packed_model.lm_head)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            h = self.embed(input_ids)
            for layer in self.layers:
                h = layer(h)
            return torch.tanh(self.lm_head(h).float() / softcap) * softcap

    dense_ref = _DenseRefModel()
    prompt_batch = {
        "batch": {
            "input_ids": torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
            "attention_mask": torch.ones((1, 4), dtype=torch.long),
        }
    }
    comp_tokens = [5, 6, 7, 8, 9]

    r3_packed = CheckpointSafeR3(
        packed_model,
        scoring_func="sigmoid",
        norm_topk_prob=True,
        router_class_names=("Inkling2TopKRouter",),
        require_routers=True,
    )
    r3_ref = CheckpointSafeR3(
        dense_ref,
        scoring_func="sigmoid",
        norm_topk_prob=True,
        router_class_names=("Inkling2TopKRouter",),
        require_routers=True,
    )
    try:
        seq = torch.cat(
            [prompt_batch["batch"]["input_ids"], torch.tensor([comp_tokens[:-1]])], dim=1
        )
        r3_packed.start_record()
        with torch.no_grad():
            _ = packed_model(seq)
        snap = r3_packed.finalize_record()
        r3_packed.stop()

        packed_model.train()
        r3_packed.start_replay(snap, record_bwd=True)
        lp_temp, lp_t1 = inkling2_patches.chunked_completion_logprobs_fast(
            packed_model,
            prompt_batch,
            comp_tokens,
            temperature=0.8,
            device_transfer=lambda b: b,
            chunk_size=3,
        )
        r3_packed.set_phase("backward")
        (-(lp_temp.sum() + 0.5 * lp_t1.sum())).backward()
        r3_packed.verify_bwd_empty()

        # Dense reference replay with identical snapshot
        snap_ref = {
            (r3_ref.router_indices[i], 0): snap[(r3_packed.router_indices[i], 0)].clone()
            for i in range(2)
        }
        r3_ref.start_replay(snap_ref, record_bwd=False)
        logits_ref = dense_ref(seq)[0, -len(comp_tokens) :, :]
        tgt = torch.tensor(comp_tokens, dtype=torch.long)
        ref_t1 = logits_ref.log_softmax(-1).gather(-1, tgt[:, None]).squeeze(-1)
        ref_temp = (logits_ref / 0.8).log_softmax(-1).gather(-1, tgt[:, None]).squeeze(-1)
        (-(ref_temp.sum() + 0.5 * ref_t1.sum())).backward()

        assert torch.isfinite(lp_temp).all() and torch.isfinite(lp_t1).all()
        assert torch.isfinite(ref_temp).all() and torch.isfinite(ref_t1).all()
        assert torch.allclose(lp_temp.detach(), ref_temp.detach(), atol=1e-4, rtol=1e-4)
        assert torch.allclose(lp_t1.detach(), ref_t1.detach(), atol=1e-4, rtol=1e-4)
        for i in range(2):
            pg = packed_model.model.layers[i].q_proj.weight.grad
            rg = dense_ref.layers[i].q_proj.weight.grad
            assert pg is not None and rg is not None
            assert torch.allclose(pg, rg, atol=1e-4, rtol=1e-4)
    finally:
        r3_packed.remove()
        r3_ref.remove()


def test_e2e_t3_13_vllm_train_tis_kl_parity_gate_abort_and_atomic_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """E2E-T3-13 (F8 + F9): vllm_train step 1 saves ckpt -> step 2 parity drift aborts pre-step -> clean resume."""
    model_dir = tmp_path / "model"
    bundle = _prepare_vllm_train_bundle(model_dir, seed=91)
    data_dir = tmp_path / "data"
    write_jsonl_dataset_rows(
        data_dir,
        [
            {"id": "t0", "split": "train", "prompt": "Solve task 0"},
            {"id": "t1", "split": "train", "prompt": "Solve task 1"},
        ],
    )
    curr_path = data_dir / "curriculum.jsonl"
    curr_path.write_text((data_dir / "dataset.jsonl").read_text(encoding="utf-8"), encoding="utf-8")

    def _scorer(cands: list[Any]) -> list[RewardCandidateResult]:
        return [
            RewardCandidateResult(
                candidate_id=c.candidate_id,
                reward=1.0 if c.completion.strip() == "42" else 0.0,
                passed=c.completion.strip() == "42",
            )
            for c in cands
        ]

    controls = [ControlProbe(name="pos_42", completion="42", expect_passed=True, exact_reward=1.0)]
    _mock_cuda_for_vllm_train(monkeypatch)
    _patch_transformers_for_vllm_train(monkeypatch, bundle)

    srv_box = {"delta_lp": 0.0}
    worker_srv, worker_th, vllm_url = _start_worker_for_vllm_train(
        model_dir, bundle, temperature=0.8, state_box=srv_box
    )
    try:
        with running_reward_server_ctx(
            SimpleNamespace(score_batch=_scorer), controls=controls, batch=True
        ) as (_rs, reward_url, _cli):
            common = [
                "--model",
                str(model_dir),
                "--revision",
                PIN_REV,
                "--data-dir",
                str(data_dir),
                "--curriculum-jsonl",
                str(curr_path),
                "--vllm-url",
                vllm_url,
                "--reward-backend",
                "http",
                "--reward-url",
                reward_url,
                "--steps",
                "2",
                "--batch-tasks",
                "1",
                "--group-size",
                "2",
                "--temperature",
                "0.8",
                "--kl-coef",
                "0.02",
                "--max-tokens",
                "32",
                "--max-length",
                "256",
                "--lora-rank",
                "4",
                "--precision",
                "fp32",
                "--seed",
                "42",
                "--model-family",
                "inkling2_loop",
                "--no-gradient-checkpointing",
            ]

            out1 = tmp_path / "stage1"
            sum1 = vllm_train.experiment(
                vllm_train.arguments(common + ["--output-dir", str(out1), "--stop-after", "1"])
            )
            assert sum1["status"] == "checkpointed"
            ckpt1 = out1 / "checkpoints" / "step-000001"
            step1_weights = load_file(str(ckpt1 / "adapter" / "adapter_model.safetensors"))

            # Inject parity drift on step 2: parity gate aborts BEFORE optimizer step
            srv_box["delta_lp"] = 2.0
            out_fail = tmp_path / "stage2_fail"
            with pytest.raises(RuntimeError, match="parity gate FAILED"):
                vllm_train.experiment(
                    vllm_train.arguments(
                        common
                        + [
                            "--output-dir",
                            str(out_fail),
                            "--resume",
                            str(ckpt1),
                            "--parity-gate",
                            "fail",
                        ]
                    )
                )
            assert not (out_fail / "checkpoints" / "step-000002").exists()
            step1_weights_after = load_file(str(ckpt1 / "adapter" / "adapter_model.safetensors"))
            for k in step1_weights:
                assert torch.equal(step1_weights[k], step1_weights_after[k])

            # Restore clean behavior logprobs and resume to complete step 2
            srv_box["delta_lp"] = 0.0
            out2 = tmp_path / "stage2_ok"
            sum2 = vllm_train.experiment(
                vllm_train.arguments(common + ["--output-dir", str(out2), "--resume", str(ckpt1)])
            )
            assert sum2["status"] == "passed"
            assert sum2["policy_version"] == 2
            assert sum2["optimizer_steps"] == 2
    finally:
        worker_srv.shutdown()
        worker_srv.server_close()
        worker_th.join(timeout=2.0)


def test_e2e_t3_14_inkling2_node_loader_quantized_fsdp2_and_ref_adapter_swapper(
    tmp_path: Path,
    cpu_gloo_spawn: Callable[..., Any],
) -> None:
    """E2E-T3-14 (F10 + F11): NodeModelLoaderSpec('inkling2') + build_fsdp2_lora_model + packed experts + RefAdapterSwapper."""
    from transformers import (
        Inkling2Config,
        Inkling2ForConditionalGeneration,
        Inkling2TextConfig,
        Inkling2VisionConfig,
    )

    model_dir = tmp_path / "inkling2_packed_ckpt"
    model_dir.mkdir(parents=True, exist_ok=True)
    hidden, inter, num_e = 32, 32, 4
    tcfg = Inkling2TextConfig(
        vocab_size=64,
        unpadded_vocab_size=64,
        pad_token_id=0,
        eos_token_id=2,
        hidden_size=hidden,
        moe_intermediate_size=inter,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        n_routed_experts=num_e,
        num_experts_per_tok=2,
        layer_types=["sliding_attention", "full_attention"],
    )
    vcfg = Inkling2VisionConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        patch_size=4,
        image_size=16,
        text_hidden_size=hidden,
    )
    cfg = Inkling2Config(text_config=tcfg, vision_config=vcfg)
    cfg.save_pretrained(model_dir)
    base_inst = Inkling2ForConditionalGeneration(cfg)
    sd = base_inst.state_dict()

    shard0: dict[str, torch.Tensor] = {}
    shard1: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if ".mlp.experts." in k:
            continue
        t = v.contiguous()
        if "layers.0." in k or "embed_tokens" in k:
            shard0[k] = t
        else:
            shard1[k] = t

    # Layer 0 NVFP4 packed experts in shard0
    p0 = "model.language_model.layers.0.mlp.experts"
    shard0[f"{p0}.w13_weight"] = torch.randint(
        0, 256, (num_e, 2 * inter, hidden // 2), dtype=torch.uint8
    )
    shard0[f"{p0}.w13_weight_scale"] = torch.ones(
        num_e, 2 * inter, hidden // 16, dtype=torch.float8_e4m3fn
    )
    shard0[f"{p0}.w13_weight_amax"] = torch.ones(num_e, dtype=torch.float32)
    shard0[f"{p0}.w13_weight_outer_scale_denominator"] = torch.tensor([2688.0], dtype=torch.float32)
    shard0[f"{p0}.w2_weight"] = torch.randint(
        0, 256, (num_e, hidden, inter // 2), dtype=torch.uint8
    )
    shard0[f"{p0}.w2_weight_scale"] = torch.ones(
        num_e, hidden, inter // 16, dtype=torch.float8_e4m3fn
    )
    shard0[f"{p0}.w2_weight_amax"] = torch.ones(num_e, dtype=torch.float32)
    shard0[f"{p0}.w2_weight_outer_scale_denominator"] = torch.tensor([2688.0], dtype=torch.float32)

    # Layer 1 MXFP8 packed experts in shard1
    p1 = "model.language_model.layers.1.mlp.experts"
    shard1[f"{p1}.w13_weight"] = torch.ones(num_e, 2 * inter, hidden, dtype=torch.float8_e4m3fn)
    shard1[f"{p1}.w13_weight_scale"] = torch.full(
        (num_e, 2 * inter, hidden // 32), 127, dtype=torch.uint8
    )
    shard1[f"{p1}.w2_weight"] = torch.ones(num_e, hidden, inter, dtype=torch.float8_e4m3fn)
    shard1[f"{p1}.w2_weight_scale"] = torch.full(
        (num_e, hidden, inter // 32), 127, dtype=torch.uint8
    )

    mtp = {"mtp.head.weight": torch.zeros(4, 4, dtype=torch.float32)}
    save_file(shard0, str(model_dir / "model-00001-of-00002.safetensors"))
    save_file(shard1, str(model_dir / "model-00002-of-00002.safetensors"))
    save_file(mtp, str(model_dir / "mtp.safetensors"))
    wm = {k: "model-00001-of-00002.safetensors" for k in shard0}
    wm.update({k: "model-00002-of-00002.safetensors" for k in shard1})
    wm.update({k: "mtp.safetensors" for k in mtp})
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": wm}, indent=2), encoding="utf-8"
    )
    (model_dir / "hf_quant_config.json").write_text(
        json.dumps(
            {
                "model": {
                    "parameter_groups": [
                        {"compute_dtype": "nvfp4", "tensors": [f"{p0}.w13_weight"]},
                        {"compute_dtype": "mxfp8", "tensors": [f"{p1}.w13_weight"]},
                    ]
                }
            }
        ),
        encoding="utf-8",
    )

    ref_dir = tmp_path / "ref_adapter"

    script = f"""
import torch
import torch.distributed as dist
from nlop.node_lora import fsdp_loader

def worker(rank, world_size, mesh):
    del world_size
    built = fsdp_loader.build_fsdp2_lora_model(
        {str(model_dir)!r},
        mesh=mesh,
        device=torch.device("cpu"),
        lora_rank=4,
        lora_dropout=0.0,
        attn_implementation="auto",
        lora_targets="auto",
        gradient_checkpointing=True,
        model_family="inkling2",
        seed=55,
        rank=rank,
    )
    model = built["model"]
    assert built["attn_implementation"] == "eager"
    assert built["vision_attn_implementation"] == "sdpa"
    assert built["load_stats"]["mtp_keys_skipped"] == 1

    base = model.get_base_model()
    e0 = base.model.language_model.layers[0].mlp.experts
    e1 = base.model.language_model.layers[1].mlp.experts
    assert e0.w13_weight.to_local().dtype == torch.uint8
    assert e0.w13_weight_scale.to_local().dtype == torch.float8_e4m3fn
    assert e0.w13_weight_amax.to_local().dtype == torch.float32
    assert e1.w13_weight.to_local().dtype == torch.float8_e4m3fn
    assert e1.w13_weight_scale.to_local().dtype == torch.uint8
    assert base.model.vision_tower.rotary_emb.inv_freq.dtype == torch.float32

    # Save distinct reference adapter, then mutate policy LoRA weights
    with torch.no_grad():
        for n, p in model.named_parameters():
            if ".lora_B." in n:
                p.to_local().fill_(0.25)
    fsdp_loader.gather_and_save_peft_adapter(model, {str(ref_dir)!r}, rank=rank)
    dist.barrier()
    with torch.no_grad():
        for n, p in model.named_parameters():
            if ".lora_B." in n:
                p.to_local().fill_(-0.15)

    swapper = fsdp_loader.RefAdapterSwapper(model, ref_adapter_dir={str(ref_dir)!r}, pin_memory=True)
    x = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)

    # Reference KL pass under torch.no_grad() (never inference_mode)
    model.eval()
    with swapper.use_ref(), torch.no_grad():
        ref_logits = model(input_ids=x).logits.detach().clone()
    assert swapper.active is False

    # Policy forward + backward immediately after RefAdapterSwapper without DTensor errors
    model.train()
    pol_logits = model(input_ids=x).logits
    assert not torch.allclose(pol_logits.detach(), ref_logits, atol=1e-4)
    loss = (pol_logits.float() - ref_logits.float()).pow(2).mean()
    loss.backward()
    for n, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad.full_tensor()).all(), n
"""
    res = cpu_gloo_spawn(script, world_size=2, timeout=30.0)
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def test_e2e_t3_15_fsdp_sft_reload_parity_glm5_export_and_vllm_rust_load(
    tmp_path: Path,
    cpu_gloo_spawn: Callable[..., Any],
    fake_vllm_http_server: Any,
) -> None:
    """E2E-T3-15 (F11 + F12): fsdp_sft DP=2 uneven waves -> reload parity -> GLM-5 BF16 export -> VLLMRustClient load."""
    hf_dir = tmp_path / "hf_adapter"
    vllm_dir = tmp_path / "vllm_adapter"

    script = f"""
import math
import torch
import torch.distributed as dist
from nlop.node_lora import fsdp_loader, fsdp_sft, glm5_patches
{_TINY_GLM5_FSDP_SCRIPT_PREAMBLE}

def _make_ex(seq_len: int, seed: int):
    torch.manual_seed(seed)
    ids = torch.randint(1, 30, (1, seq_len), dtype=torch.long)
    labels = ids.clone()
    labels[:, :3] = -100
    return {{
        "full": {{"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels}},
        "prompt_tokens": 3,
        "supervised_tokens": seq_len - 3,
    }}

def worker(rank, world_size, mesh):
    model = build_glm5_fsdp_tiny(mesh, seed=41, reshard_after_forward=False)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=5e-3)

    train_items = [_make_ex(7, 1), _make_ex(9, 2), _make_ex(11, 3)]
    eval_items = [_make_ex(8, 10), _make_ex(10, 11)]
    waves = fsdp_sft.plan_dp_waves(train_items, world_size=world_size)
    assert len(waves) == 2

    for _step in range(2):
        global_sup = sum(ex["supervised_tokens"] for ex in train_items)
        opt.zero_grad(set_to_none=True)
        model.train()
        for wave in waves:
            ex, is_real = wave[rank]
            w = fsdp_sft.compute_dp_token_loss_weight(
                ex["supervised_tokens"] if is_real else 0, global_sup, world_size
            )
            loss = fsdp_sft.completion_only_ce_loss_fsdp(
                model, ex["full"], prompt_tokens=ex["prompt_tokens"], device=torch.device("cpu")
            )
            (loss * w).backward()
        opt.step()

    ev = fsdp_sft.evaluate_fsdp_sft(model, eval_items, rank=rank, world_size=world_size, device=torch.device("cpu"))
    assert math.isfinite(ev["loss"]) and ev["supervised_tokens"] == 12

    fsdp_loader.gather_and_save_peft_adapter(model, {str(hf_dir)!r}, rank=rank)
    dist.barrier()
    parity = fsdp_sft.verify_fsdp2_adapter_reload_parity(
        model, {str(hf_dir)!r}, eval_items[0], device=torch.device("cpu")
    )
    assert parity["adapter_reload_logits_match"] is True

    if rank == 0:
        info = glm5_patches.export_glm5_vllm_adapter({str(hf_dir)!r}, {str(vllm_dir)!r}, overwrite=True)
        assert info["dtype"] == "BF16"
        assert info["remapped_forget_gate_tensors"] > 0
        ver = glm5_patches.verify_glm5_vllm_adapter({str(vllm_dir)!r}, expected_hf_dir={str(hf_dir)!r})
        assert ver["verified"] is True
"""
    res = cpu_gloo_spawn(script, world_size=2, timeout=30.0)
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    srv_state = FakeVLLMServerState(
        base_model="GLM-5.3-Flash",
        model_family="glm5_next",
        num_experts=288,
        num_experts_per_tok=8,
        num_layer_visits=45,
    )
    with fake_vllm_http_server(state=srv_state) as (st, base_url):
        client = vllm_rust_client.VLLMRustClient(
            vllm_rust_client.VLLMRustClientConfig(
                base_url=base_url,
                base_model="GLM-5.3-Flash",
                model_family="glm5_next",
                layout=GLM5_FLASH_LAYOUT,
            )
        )
        client.load_lora_adapter("sft-v2", vllm_dir)
        assert st.loaded_adapters["sft-v2"] == str(vllm_dir)
        batch = client.generate_batch(
            [
                {
                    "task_id": "g0",
                    "prompt_text": "Hello",
                    "expected_prompt_token_ids": [1, 200005, 200054, 10, 11],
                }
            ],
            adapter_name="sft-v2",
            group_size=1,
            return_routed_experts=False,
        )
        assert len(batch["tasks"]) == 1


def test_e2e_t3_16_glm5_strict_effort_kda_patch_collective_barrier_and_u16_decode(
    tmp_path: Path,
    cpu_gloo_spawn: Callable[..., Any],
) -> None:
    """E2E-T3-16 (F10 + F12): GLM-5 strict effort + chunk_kda_mem_efficient + collective barrier + u16 decode."""
    with pytest.raises(ValueError, match="reasoning_effort"):
        glm5_patches.normalize_glm5_reasoning_effort("medium")
    assert glm5_patches.normalize_glm5_reasoning_effort("low") == "low"

    # VLLMRustClient u16 decoding for 288E layout
    t_fwd = 5
    arr = [
        [[275 if k == 0 else (t + v + k) % 16 for k in range(8)] for v in range(45)]
        for t in range(t_fwd)
    ]
    b64_u16 = base64.b64encode(encode_npy_bytes_u16(arr)).decode("ascii")
    shape, descr, nested = vllm_rust_client.decode_and_validate_routed_experts(
        b64_u16, prompt_tokens=3, completion_tokens=3, layout=GLM5_FLASH_LAYOUT
    )
    assert shape == (5, 45, 8) and descr == "<u2" and nested[0][0][0] == 275

    script = """
import torch
from nlop.node_lora import fsdp_grpo, fsdp_loader, glm5_patches
{_TINY_GLM5_FSDP_SCRIPT_PREAMBLE}

def worker(rank, world_size, mesh):
    model = build_glm5_fsdp_tiny(mesh, seed=31, reshard_after_forward=False)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1e-3)

    # Valid KDA wave on 2 ranks
    torch.manual_seed(10 + rank)
    q = torch.randn(1, 16, 2, 8, dtype=torch.float32, requires_grad=True)
    k = torch.randn(1, 16, 2, 8, dtype=torch.float32, requires_grad=True)
    v = torch.randn(1, 16, 2, 8, dtype=torch.float32, requires_grad=True)
    g = (-torch.rand(1, 16, 2, 8, dtype=torch.float32) * 0.2 - 0.05).requires_grad_(True)
    beta = torch.sigmoid(torch.randn(1, 16, 2, dtype=torch.float32)).requires_grad_(True)
    kda_out, _ = glm5_patches.chunk_kda_mem_efficient(
        q, k, v, g, beta, chunk_size=8, use_qk_l2norm_in_kernel=True
    )
    toks = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    loss = model(toks).logits.float().pow(2).mean() + 0.01 * kda_out.pow(2).mean()
    loss.backward()

    # Inject non-finite gradient ONLY on rank 1
    if rank == 1:
        with torch.no_grad():
            fsdp_loader._param_local_view(trainable[0].grad).fill_(float("nan"))

    local_nf = any(
        p.grad is not None and not bool(torch.isfinite(fsdp_loader._param_local_view(p.grad)).all())
        for p in trainable
    )
    barrier = fsdp_grpo.collective_fail_closed_barrier(
        local_parity_failed=False,
        local_nonfinite_grad=local_nf,
        parity_gate="fail",
        device=torch.device("cpu"),
    )
    assert barrier["should_abort"] is True
    assert barrier["nonfinite_grad"] is True
    opt.zero_grad(set_to_none=True)
"""
    script = script.format(_TINY_GLM5_FSDP_SCRIPT_PREAMBLE=_TINY_GLM5_FSDP_SCRIPT_PREAMBLE)
    res = cpu_gloo_spawn(script, world_size=2, timeout=30.0)
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def test_e2e_t3_17_pure_stdlib_import_boundary_rl_and_node_modules() -> None:
    """E2E-T3-17 (F1 + F2 + F9 + F12): All rl_lora/node_lora/sft_lora submodules + WORKFLOWS + OptionalWandbLogger(None) stay pure stdlib."""
    code = """
import importlib
import sys

modules = [
    "nlop",
    "nlop.telemetry",
    "nlop.data",
    "nlop.workflows",
    "nlop.sft_lora",
    "nlop.sft_lora.train",
    "nlop.rl_lora",
    "nlop.rl_lora.r3",
    "nlop.rl_lora.loss",
    "nlop.rl_lora.vllm_backend",
    "nlop.rl_lora.vllm_worker",
    "nlop.rl_lora.vllm_train",
    "nlop.rl_lora.train",
    "nlop.rl_lora.transport",
    "nlop.rl_lora.checkpoint",
    "nlop.node_lora",
    "nlop.node_lora.glm5_patches",
    "nlop.node_lora.inkling2_patches",
    "nlop.node_lora.fsdp_loader",
    "nlop.node_lora.fsdp_sft",
    "nlop.node_lora.fsdp_grpo",
    "nlop.node_lora.vllm_rust_client",
]
for mod in modules:
    importlib.import_module(mod)

heavy = {"torch", "transformers", "peft", "safetensors", "numpy", "PIL", "wandb", "vllm"}
assert not (set(sys.modules) & heavy), f"Heavy deps imported eagerly: {set(sys.modules) & heavy}"

from nlop.telemetry import OptionalWandbLogger
from nlop.workflows import WORKFLOWS, workflow

assert {"sft_lora", "rl_lora", "online_grpo", "node_sft_rft", "node_online_grpo", "reward_server"} == set(WORKFLOWS)
assert workflow("reward_server").gpus == 0
wb = OptionalWandbLogger.create(project=None, entity=None, name="t3-17", config={"lr": 1e-4})
assert wb.enabled is False and wb.run is None
wb.log({"loss": 0.5}, step=1)
wb.finish()
assert not (set(sys.modules) & heavy)
print("T3_17_OK")
"""
    res = exec_clean_python(code, isolated=True)
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "T3_17_OK" in res.stdout


def test_e2e_t3_18_multi_family_adapter_alignment_across_worker_rust_client_and_node_specs(
    tmp_path: Path,
) -> None:
    """E2E-T3-18 (F3 + F8 + F10 + F12): All 4 MoE families align across VLLMGRPOEngine, VLLMRustClient, NodeModelLoaderSpec, & exports."""
    cases = [
        ("inkling2_loop", "sigmoid", "uint8", 48, "<|content_thinking|>p<|content_text|>42"),
        ("qwen3_5_moe", "softmax", "uint8", 40, "<think>p</think>42"),
        ("glm5_next", "sigmoid", "uint16", 45, "<think>p</think>42"),
        ("inkling2", "sigmoid", "uint16", 48, "<|content_thinking|>p<|content_text|>42"),
    ]
    for fam_name, exp_r3, exp_dtype, exp_visits, trace in cases:
        fam = get_model_family(fam_name)
        layout = fam.build_moe_layout()
        assert layout is not None
        assert fam.r3_scoring_func == exp_r3
        assert layout.routed_experts_dtype_name == exp_dtype
        assert layout.num_layer_visits == exp_visits

        parsed = fam.parse_thinking_trace(trace, prefilled_open=False, finish_reason="stop")
        assert parsed.final_text == "42"
        assert parsed.truncated_in_thinking is False

        w_dir = tmp_path / f"w_{fam_name}"
        w_dir.mkdir()
        (w_dir / "config.json").write_text(json.dumps({"model_type": fam_name}), encoding="utf-8")
        engine = VLLMGRPOEngine(
            weights=w_dir, model_family=fam_name, moe_layout=layout, llm=object()
        )
        health = engine.health()
        assert health["model_family"] == fam_name
        assert health["stop_token_ids"] == list(fam.stop_token_ids)
        assert health["enable_return_routed_experts"] is True

        rust_cfg = vllm_rust_client.VLLMRustClientConfig(model_family=fam_name, layout=layout)
        assert rust_cfg.family_adapter.name == fam_name

        if fam_name == "inkling2":
            hf_dir = _make_inkling2_hf_adapter_dir(tmp_path / f"hf_{fam_name}", preset="attn5")
        else:
            hf_dir = make_synthetic_hf_adapter_dir(tmp_path / f"hf_{fam_name}", family=fam_name)
        vllm_dir = tmp_path / f"vllm_{fam_name}"
        fam.export_vllm_adapter(hf_dir, vllm_dir)
        assert fam.verify_vllm_adapter_export(vllm_dir, expected_hf_dir=hf_dir)["verified"] is True

        if fam_name in ("glm5_next", "inkling2"):
            spec = fsdp_loader.get_node_loader_spec(fam_name)
            vllm_spec_dir = tmp_path / f"vllm_spec_{fam_name}"
            spec.export_vllm_adapter(hf_dir, vllm_spec_dir)
            assert (
                spec.verify_vllm_adapter(vllm_spec_dir, expected_hf_dir=hf_dir)["verified"] is True
            )


def test_e2e_t3_19_math_reward_server_with_vllm_train_and_abort_never_zero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """E2E-T3-19 (F4 + F5 + F9): examples/math_verifiable RewardServer <-> vllm_train + HTTP 503 abort_never_zero."""
    model_dir = tmp_path / "model"
    bundle = _prepare_vllm_train_bundle(model_dir, seed=97)
    data_dir = tmp_path / "data"
    math_tasks = load_math_tasks()
    write_jsonl_dataset_rows(
        data_dir,
        [{"id": "math_01", "split": "train", "prompt": math_tasks["math_01"]["prompt"]}],
    )
    curr_path = data_dir / "curriculum.jsonl"
    curr_path.write_text((data_dir / "dataset.jsonl").read_text(encoding="utf-8"), encoding="utf-8")

    _mock_cuda_for_vllm_train(monkeypatch)
    _patch_transformers_for_vllm_train(monkeypatch, bundle)
    worker_srv, worker_th, vllm_url = _start_worker_for_vllm_train(
        model_dir, bundle, temperature=0.8, completions_pair=("\\boxed{42}", "\\boxed{99}")
    )

    healthy_srv = build_math_server(host="127.0.0.1", port=0)
    broken_probe = ControlProbe(
        name="broken_math_probe",
        completion="\\boxed{999999}",
        expect_passed=True,
        exact_reward=1.0,
    )
    broken_srv = build_math_server(host="127.0.0.1", port=0, controls=[broken_probe])
    healthy_srv.start()
    broken_srv.start()
    try:
        out_ok = tmp_path / "out_ok"
        common = [
            "--model",
            str(model_dir),
            "--revision",
            PIN_REV,
            "--data-dir",
            str(data_dir),
            "--curriculum-jsonl",
            str(curr_path),
            "--vllm-url",
            vllm_url,
            "--reward-backend",
            "http",
            "--steps",
            "1",
            "--batch-tasks",
            "1",
            "--group-size",
            "2",
            "--temperature",
            "0.8",
            "--kl-coef",
            "0.02",
            "--max-tokens",
            "32",
            "--max-length",
            "256",
            "--lora-rank",
            "4",
            "--precision",
            "fp32",
            "--model-family",
            "inkling2_loop",
            "--no-gradient-checkpointing",
        ]
        summary = vllm_train.experiment(
            vllm_train.arguments(
                common + ["--output-dir", str(out_ok), "--reward-url", healthy_srv.url]
            )
        )
        assert summary["status"] == "passed"
        assert summary["mean_reward"] == pytest.approx(0.5)
        assert summary["mean_metrics"]["extracted"] == pytest.approx(1.0)
        assert summary["mean_metrics"]["matched"] == pytest.approx(0.5)

        # Failing ControlProbe returns HTTP 503; vllm_train aborts without zeroing rewards or stepping
        out_abort = tmp_path / "out_abort"
        with pytest.raises(RewardMeasurementFault):
            vllm_train.experiment(
                vllm_train.arguments(
                    common
                    + [
                        "--output-dir",
                        str(out_abort),
                        "--reward-url",
                        broken_srv.url,
                        "--on-control-fault",
                        "abort",
                    ]
                )
            )
        assert not (out_abort / "checkpoints" / "step-000001").exists()
        assert not (out_abort / "adapter" / "adapter_model.safetensors").exists()
    finally:
        healthy_srv.close()
        broken_srv.close()
        worker_srv.shutdown()
        worker_srv.server_close()
        worker_th.join(timeout=2.0)


def test_e2e_t3_20_code_sandbox_truncation_safety_in_vllm_train_and_fsdp_grpo(
    tmp_path: Path,
) -> None:
    """E2E-T3-20 (F4 + F6 + F9 + F12): Length-truncated impure prose never reaches code_sandbox RewardServer."""
    code_tasks = load_code_tasks()
    sentinel = tmp_path / "truncated_escape.txt"
    scored_ids: list[str] = []

    base_scorer = CodeSandboxScorer(tasks=code_tasks)

    class _SpyScorer:
        def __call__(self, candidate: Any) -> RewardCandidateResult:
            if not candidate.candidate_id.startswith("__control__"):
                scored_ids.append(candidate.candidate_id)
            return base_scorer(candidate)

    spy_srv = RewardServer(
        _SpyScorer(),
        controls=CODE_CONTROL_PROBES,
        host="127.0.0.1",
        port=0,
        evaluator_name="code_sandbox_spy",
        batch=False,
    )
    spy_srv.start()
    try:
        prompts = [{"id": "code_01", "prompt_text": code_tasks["code_01"]["prompt"]}]
        v_tasks = [
            {
                "task_id": "code_01",
                "candidates": [
                    {
                        "candidate_id": "cand-pass",
                        "raw_text": code_tasks["code_01"]["sample_solution"],
                        "finish_reason": "stop",
                        "truncated": False,
                        "token_count": 20,
                    },
                    {
                        "candidate_id": "cand-fail",
                        "raw_text": "<think>fast</think>```python\ndef two_sum(nums, target):\n    return []\n```",
                        "finish_reason": "stop",
                        "truncated": False,
                        "token_count": 10,
                    },
                    {
                        "candidate_id": "cand-trunc-impure",
                        "raw_text": f"<think>import os\nopen({str(sentinel)!r}, 'w').write('bad')",
                        "finish_reason": "length",
                        "truncated": True,
                        "token_count": 32,
                    },
                ],
            }
        ]

        qwen_fam = get_model_family("qwen3_5")
        with RewardHTTPClient(spy_srv.url) as client:
            for trainer_mod in (vllm_train, fsdp_grpo):
                scored_ids.clear()
                pack = trainer_mod._collect_valid_step_items(
                    step_prompts=prompts,
                    vllm_tasks=v_tasks,
                    reward_backend=client,
                    global_step=1,
                    policy_version=0,
                    advantage_norm="dr_grpo",
                    on_control_fault="abort",
                    max_consecutive_control_faults=2,
                    identity_box={"evaluator_identity": None},
                    consecutive_control_faults=0,
                    family=qwen_fam,
                    enable_thinking=True,
                )
                assert scored_ids == ["cand-pass", "cand-fail"]
                assert "cand-trunc-impure" not in scored_ids
                assert pack["trunc_count"] == 1
                assert len(pack["valid_items"]) == 3
                assert pack["mean_metrics"]["passed_tests"] == pytest.approx(1.5)
                assert pack["mean_metrics"]["total_tests"] == pytest.approx(3.0)
                assert not sentinel.exists()
    finally:
        spy_srv.close()
