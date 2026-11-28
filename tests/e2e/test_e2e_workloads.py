"""E2E-M4 Tier 4 Real-World Application Workloads (``E2E-T4-01`` .. ``E2E-T4-10``).

All 10 workloads execute 100% offline on CPU using ``pytest``'s ``tmp_path``,
loopback HTTP servers, real filesystem spool directories, isolated Python
subprocesses, tiny-tensor CPU models, and 2-rank CPU Gloo FSDP2 spawns.
"""

from __future__ import annotations

import base64
import copy
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import tomllib
import types
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.e2e.conftest import (
    REQUIRED_COMMIT_TRAILERS,
    FakeChatProcessor,
    build_forbidden_pattern_groups,
    build_tiny_moe_bundle,
    exec_clean_python,
    make_dummy_png,
    make_synthetic_hf_adapter_dir,
    running_reward_server_ctx,
    write_jsonl_dataset_rows,
)

PIN_REV = "0123456789abcdef0123456789abcdef01234567"


# ---------------------------------------------------------------------------
# File-scoped local helpers (never modify conftest.py)
# ---------------------------------------------------------------------------


def _scan_texts_against_forbidden(
    items: Sequence[tuple[str, str]],
    groups: Mapping[str, list[tuple[str, re.Pattern[str]]]],
    *,
    include_launcher_paths: bool = False,
) -> list[str]:
    hits: list[str] = []
    content_patterns = groups["domain"] + groups["cluster"] + groups["credentials"]
    for label_path, text in items:
        for pat_name, regex in content_patterns:
            if regex.search(text):
                hits.append(f"{label_path} matched {pat_name!r}")
        if include_launcher_paths:
            for pat_name, regex in groups["launcher_files"]:
                if regex.search(label_path):
                    hits.append(f"{label_path} path matched {pat_name!r}")
    return hits


def _mock_cuda_single_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    import peft.peft_model as peft_pm
    import peft.utils.other as peft_other
    import peft.utils.save_and_load as peft_sal
    import torch

    import nlop.data as nlop_data
    import nlop.rl_lora.vllm_train as vllm_train
    import nlop.sft_lora.train as sft_train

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
    monkeypatch.setattr(sft_train, "cuda_batch", lambda batch, device="cuda:0": dict(batch))
    monkeypatch.setattr(vllm_train, "cuda_batch", lambda batch, device="cuda:0": dict(batch))
    monkeypatch.setattr(peft_sal, "infer_device", lambda: "cpu")
    monkeypatch.setattr(peft_pm, "infer_device", lambda: "cpu")
    monkeypatch.setattr(peft_other, "infer_device", lambda: "cpu")


def _prepare_inkling_loop_bundle(
    model_dir: Path,
    *,
    num_hidden_layers: int = 2,
    core_start: int = 0,
    num_passes: int = 1,
    num_experts: int = 16,
    top_k: int = 2,
    vocab_size: int = 64,
    seed: int = 17,
) -> dict[str, Any]:
    import torch
    from transformers import PretrainedConfig

    bundle = build_tiny_moe_bundle(
        num_experts=num_experts,
        top_k=top_k,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=num_hidden_layers,
        vocab_size=vocab_size,
        num_passes=num_passes,
        core_start=core_start,
        core_end=num_hidden_layers,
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
            "core_start": core_start,
            "core_end": num_hidden_layers,
            "num_passes": num_passes,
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
            "core_start": core_start,
            "core_end": num_hidden_layers,
            "num_passes": num_passes,
            "max_position_embeddings": 1024,
        }
    )
    cfg_path.write_text(json.dumps(cfg_doc, indent=2) + "\n", encoding="utf-8")

    def _gc_enable(self: Any, **_kwargs: Any) -> None:
        self.use_checkpoint = True

    def _enable_input_grads(self: Any) -> None:
        emb = self.get_input_embeddings()
        if not getattr(emb, "_nlop_input_grad_hook", False):
            emb.register_forward_hook(lambda _m, _i, o: o.requires_grad_(True))
            emb._nlop_input_grad_hook = True

    base_model.gradient_checkpointing_enable = types.MethodType(_gc_enable, base_model)
    base_model.enable_input_require_grads = types.MethodType(_enable_input_grads, base_model)
    base_model.supports_gradient_checkpointing = True

    def _generate(
        self: Any,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        max_new_tokens: int = 4,
        generation_config: Any | None = None,
        **kwargs: Any,
    ) -> Any:
        del attention_mask, kwargs
        was_training = self.training
        self.eval()
        max_tok = (
            int(generation_config.max_new_tokens)
            if generation_config is not None
            else int(max_new_tokens)
        )
        steps = min(3, max_tok)
        eos_id = (
            int(generation_config.eos_token_id)
            if generation_config is not None and isinstance(generation_config.eos_token_id, int)
            else 2
        )
        cur = input_ids.clone()
        scores: list[torch.Tensor] = []
        with torch.no_grad():
            for idx in range(steps):
                inp = cur if idx == 0 else cur[:, -1:]
                logits = self(inp).logits[:, -1, :]
                scores.append(logits)
                next_tok = eos_id if idx == steps - 1 else (10 + idx)
                cur = torch.cat(
                    [cur, torch.tensor([[next_tok]], dtype=cur.dtype, device=cur.device)], dim=1
                )
        if was_training:
            self.train()
        if generation_config is not None and getattr(
            generation_config, "return_dict_in_generate", False
        ):
            return SimpleNamespace(sequences=cur, scores=tuple(scores))
        return cur

    base_model.generate = types.MethodType(_generate, base_model)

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

        def batch_decode(self, sequences: Any, skip_special_tokens: bool = False) -> list[str]:
            del skip_special_tokens
            rows = sequences.tolist() if hasattr(sequences, "tolist") else sequences
            return [
                "<|message_model|><|content_thinking|>ok<|end_message|>"
                "<|message_model|><|content_text|>\\boxed{42}<|end_message|>"
                "<|content_model_end_sampling|>"
                for _ in rows
            ]

        def save_pretrained(self, dest: Path | str) -> None:
            p = Path(dest)
            p.mkdir(parents=True, exist_ok=True)
            (p / "tokenizer_config.json").write_text(
                '{"tokenizer_class":"Mock"}\n', encoding="utf-8"
            )

    bundle["processor"] = _FullMockProcessor()
    return bundle


def _patch_transformers_loader(
    monkeypatch: pytest.MonkeyPatch,
    bundle: dict[str, Any],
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
    monkeypatch.setattr(
        transformers,
        "GenerationConfig",
        lambda **kw: SimpleNamespace(**kw),
    )


def _start_fake_vllm_grpo_worker(
    model_dir: Path,
    bundle: dict[str, Any],
    *,
    temperature: float = 1.0,
    num_layer_visits: int = 2,
    top_k: int = 2,
    cand_text_fn: Callable[[int, int, int, str], tuple[str, str]],
    ref_model_for_logprobs: Any | None = None,
) -> tuple[HTTPServer, threading.Thread, str]:
    import numpy as np
    import torch

    from nlop.rl_lora.vllm_worker import VLLMGRPOEngine, make_handler

    scoring_model = ref_model_for_logprobs or bundle["base_model"]

    class _EngineFakeLLM:
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, inputs: list[dict[str, Any]], sp: Any, **kwargs: Any) -> list[Any]:
            self.calls += 1
            del kwargs
            n = int(sp["n"])
            outs = []
            for t_idx, inp in enumerate(inputs):
                prompt_str = str(inp["prompt"])
                prompt_ids = bundle["processor"](prompt_str)["input_ids"]
                tok_ids = [10, 11, 12]
                t_len = len(prompt_ids) + len(tok_ids) - 1
                routed = np.zeros((t_len, num_layer_visits, top_k), dtype=np.uint8)
                routed[:, :, 1] = 1
                with torch.no_grad():
                    seq = torch.tensor([prompt_ids + tok_ids[:-1]], dtype=torch.long)
                    logits = scoring_model(seq).logits[0, -len(tok_ids) :, :]
                    lps_vec = (logits.float() / float(temperature)).log_softmax(-1)
                    exact_lps = [float(lps_vec[i, tok].item()) for i, tok in enumerate(tok_ids)]

                cands = []
                for c_idx in range(n):
                    text, fin = cand_text_fn(self.calls, t_idx, c_idx, prompt_str)
                    lps = [
                        {tok: SimpleNamespace(logprob=exact_lps[i])}
                        for i, tok in enumerate(tok_ids)
                    ]
                    cands.append(
                        SimpleNamespace(
                            token_ids=tok_ids,
                            finish_reason=fin,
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
        llm=_EngineFakeLLM(),
        lora_request_factory=lambda name, int_id, path: SimpleNamespace(
            adapter_name=name, int_id=int_id, path=path
        ),
        sampling_params_factory=lambda **kw: dict(kw),
    )
    shutdown_evt = threading.Event()
    server = HTTPServer(("127.0.0.1", 0), make_handler(engine, shutdown_evt))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    return server, thread, url


# ---------------------------------------------------------------------------
# E2E-T4-01: Clean-Env Package & Multi-Family SFT Prep Pipeline
# ---------------------------------------------------------------------------


def test_e2e_t4_01_clean_env_package_and_multi_family_sft_prep_pipeline(
    tmp_path: Path,
    repo_root: Path,
    src_path: Path,
) -> None:
    """E2E-T4-01: Clean -I -S package boundary + multi-family SFT prep + vLLM export + zero leakage."""
    data_dir = tmp_path / "sft_data"
    write_jsonl_dataset_rows(
        data_dir,
        [
            {
                "id": "ink_1",
                "split": "train",
                "family": "inkling2_loop",
                "prompt": "Compute 6 * 7.",
                "target": "42",
            },
            {
                "id": "qwen_1",
                "split": "train",
                "family": "qwen3_5_moe",
                "prompt": "Simplify 18/24.",
                "target": "3/4",
            },
            {
                "id": "glm_1",
                "split": "val",
                "family": "glm5_next",
                "prompt": "Expand (x - 1)(x + 1).",
                "target": "x^2 - 1",
            },
        ],
    )

    hf_adapters = {
        "inkling2_loop": make_synthetic_hf_adapter_dir(
            tmp_path / "hf_inkling", family="inkling2_loop"
        ),
        "qwen3_5_moe": make_synthetic_hf_adapter_dir(tmp_path / "hf_qwen", family="qwen3_5_moe"),
        "glm5_next": make_synthetic_hf_adapter_dir(tmp_path / "hf_glm5", family="glm5_next"),
    }
    out_dir = tmp_path / "prep_out"
    vllm_exports = {fam: tmp_path / f"vllm_{fam}" for fam in hf_adapters}

    # Execute the entire multi-family SFT prep + vLLM export pipeline inside an isolated
    # ``-I -S`` Python interpreter (zero site-packages, zero third-party ML deps).
    script = f"""
import importlib.util
import json
import operator
from pathlib import Path
import sys

for heavy in ("torch", "transformers", "peft", "safetensors", "numpy", "PIL", "wandb", "vllm"):
    assert importlib.util.find_spec(heavy) is None, f"{{heavy}} unexpectedly visible in -I -S"

import nlop
from nlop.data import assistant_token_labels, load_rows, prepare_output_directory
from nlop.model_families import export_vllm_adapter, render_family_sft_pair, resolve_model_family, verify_vllm_adapter_export
from nlop.telemetry import OptionalWandbLogger, append_jsonl, atomic_write_json

assert nlop is not operator
assert operator.add(2, 3) == 5
assert operator.itemgetter(1)([10, 20]) == 20
assert Path(nlop.__file__).resolve().is_relative_to(Path({str(src_path)!r}).resolve())
assert not Path(operator.__file__).resolve().is_relative_to(Path({str(src_path)!r}).resolve())

class _StdlibProc:
    def __init__(self, family: str) -> None:
        self.family = family
        if family == "qwen3_5_moe":
            self.chat_template = "{{% if enable_thinking %}}<think>{{% endif %}}{{% if reasoning_effort %}}{{% endif %}}"
            self.tokenizer = type("Tok", (), {{"eos_token": "<|im_end|>"}})()
        elif family == "glm5_next":
            self.chat_template = "{{% if enable_thinking %}}<think>{{% endif %}}{{% if clear_thinking %}}{{% endif %}}{{% if reasoning_effort %}}{{% endif %}}"
            self.tokenizer = type("Tok", (), {{"eos_token": "<|endoftext|>"}})()
        else:
            self.chat_template = "{{% if reasoning_effort %}}{{% endif %}}"
            self.tokenizer = type("Tok", (), {{"eos_token": "<|content_model_end_sampling|>"}})()

    def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=False, reasoning_effort=None, enable_thinking=True, preserve_thinking=None, clear_thinking=None):
        assert tokenize is False
        del preserve_thinking, clear_thinking
        if self.family == "inkling2_loop":
            eff = "0" if reasoning_effort == 0.0 else str(reasoning_effort or 0.9)
            out = f"<|message_system|><|content_text|>Thinking effort level: {{eff}}<|end_message|>"
            for m in messages:
                role = "model" if m["role"] == "assistant" else m["role"]
                txt = str(m["content"])
                if role == "model":
                    out += f"<|message_model|><|content_text|>{{txt}}<|end_message|>"
                else:
                    out += f"<|message_{{role}}|><|content_text|>{{txt}}<|end_message|>"
            return out
        if self.family == "glm5_next":
            out = "[gMASK]<sop>"
            for m in messages:
                if m["role"] == "assistant":
                    out += f"<|assistant|>\\n<think>\\n</think>\\n{{m['content']}}<|user|>"
                else:
                    out += f"<|{{m['role']}}|>\\n{{m['content']}}"
            if add_generation_prompt:
                out += "<|assistant|>\\n" + ("<think>\\n" if enable_thinking else "<think>\\n</think>\\n")
            return out
        out = ""
        for m in messages:
            if m["role"] == "assistant":
                out += f"<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n{{m['content']}}<|im_end|>\\n"
            else:
                out += f"<|im_start|>{{m['role']}}\\n{{m['content']}}<|im_end|>\\n"
        if add_generation_prompt:
            out += "<|im_start|>assistant\\n" + ("<think>\\n" if enable_thinking else "<think>\\n\\n</think>\\n\\n")
        return out

train_rows, eval_rows, dataset_sha = load_rows(Path({str(data_dir)!r}), vision=False)
assert len(train_rows) == 2 and len(eval_rows) == 1 and len(dataset_sha) == 64

wb = OptionalWandbLogger.create(project=None, entity=None, name="t4-01", config={{"dataset_sha": dataset_sha}})
assert wb.enabled is False and wb.run is None and wb.disabled_reason is None
wb.log({{"prepared": 1}}, step=0)
wb.finish()

out_dir = Path({str(out_dir)!r})
prepare_output_directory(out_dir)

hf_map = { {k: str(v) for k, v in hf_adapters.items()}!r}
vllm_map = { {k: str(v) for k, v in vllm_exports.items()}!r}

family_reports = {{}}
for row in train_rows + eval_rows:
    fam_name = row["family"]
    adapter = resolve_model_family(fam_name)
    proc = _StdlibProc(fam_name)
    effort = 0.0 if fam_name == "inkling2_loop" else "low"
    prompt_txt, full_txt = render_family_sft_pair(
        adapter,
        proc,
        [{{"role": "user", "content": row["prompt"]}}],
        row["target"],
        reasoning_effort=effort,
    )
    assert full_txt.startswith(prompt_txt)
    p_ids = [ord(ch) + 10 for ch in prompt_txt]
    f_ids = [ord(ch) + 10 for ch in full_txt]
    labels = assistant_token_labels(p_ids, f_ids)
    assert labels[: len(p_ids)] == [-100] * len(p_ids)
    assert labels[len(p_ids) :] == f_ids[len(p_ids) :]

    exp_res = export_vllm_adapter(hf_map[fam_name], vllm_map[fam_name], fam_name)
    ver_res = verify_vllm_adapter_export(vllm_map[fam_name], fam_name, expected_hf_dir=hf_map[fam_name])
    assert ver_res["verified"] is True
    assert exp_res["payload_sha256"] == ver_res["payload_sha256"]
    family_reports[fam_name] = {{
        "supervised_tokens": len(f_ids) - len(p_ids),
        "payload_sha256": ver_res["payload_sha256"],
        "format": ver_res["format"],
    }}
    append_jsonl(out_dir / "prep.jsonl", {{"id": row["id"], "family": fam_name, "supervised_tokens": len(f_ids) - len(p_ids)}})

atomic_write_json(out_dir / "metrics.json", {{"status": "ok", "dataset_sha256": dataset_sha, "families": family_reports}}, fsync=True)

forbidden_mods = {{"torch", "transformers", "peft", "safetensors", "numpy", "PIL", "wandb", "vllm"}}
assert not (forbidden_mods & set(sys.modules)), f"Unexpected heavy imports: {{forbidden_mods & set(sys.modules)}}"

try:
    prepare_output_directory(out_dir)
    raise AssertionError("Expected FileExistsError when re-running prepare_output_directory")
except FileExistsError:
    pass
print("T4_01_OK")
"""
    res = exec_clean_python(script, cwd=repo_root, isolated=True, timeout=20.0)
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "T4_01_OK" in res.stdout

    # Verify zero .tmp leftovers and zero leaked domain/cluster/credential terms across outputs
    assert list(out_dir.rglob("*.tmp*")) == []
    assert (out_dir / "metrics.json").is_file()
    assert (out_dir / "prep.jsonl").is_file()

    scan_items: list[tuple[str, str]] = [
        ("metrics.json", (out_dir / "metrics.json").read_text(encoding="utf-8")),
        ("prep.jsonl", (out_dir / "prep.jsonl").read_text(encoding="utf-8")),
    ]
    for fam, vdir in vllm_exports.items():
        for name in ("remap_manifest.json", "adapter_config.json"):
            p = vdir / name
            assert p.is_file(), p
            scan_items.append((f"{fam}/{name}", p.read_text(encoding="utf-8")))
    hits = _scan_texts_against_forbidden(scan_items, build_forbidden_pattern_groups())
    assert not hits, f"Leaked forbidden terms in prep outputs: {hits}"


# ---------------------------------------------------------------------------
# E2E-T4-02: Verifiable Math Online RL Scoring Service
# ---------------------------------------------------------------------------


def test_e2e_t4_02_verifiable_math_online_rl_scoring_service(
    repo_root: Path,
    example_math_server: Any,
) -> None:
    """E2E-T4-02: Live math_verifiable CLI subprocess + Bearer auth + all sample_tasks + 503 fault."""
    from examples.math_verifiable import build_math_server, load_tasks
    from nlop.rewards import (
        FAULT_POLICY_ABORT_NEVER_ZERO,
        ControlProbe,
        RewardHTTPClient,
        RewardMeasurementFault,
        RewardSourceError,
    )

    secret = "t4-math-bearer-secret-987654"
    tasks = load_tasks(repo_root / "examples" / "math_verifiable" / "sample_tasks.jsonl")
    assert len(tasks) == 8

    with example_math_server(auth_token=secret) as (_proc, base_url, _port):
        # Unauthenticated requests fail closed with HTTP 401
        raw_req = urllib.request.Request(
            f"{base_url}/score",
            data=json.dumps(
                {
                    "candidates": [
                        {
                            "candidate_id": "unauth",
                            "task_id": "math_01",
                            "completion": r"\boxed{42}",
                        }
                    ]
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as http_err:
            urllib.request.urlopen(raw_req, timeout=3.0)
        assert http_err.value.code == 401

        with RewardHTTPClient(base_url) as unauth_client:
            with pytest.raises(RewardSourceError):
                unauth_client.score_batch(
                    [{"candidate_id": "u1", "task_id": "math_01", "completion": r"\boxed{42}"}]
                )

        with RewardHTTPClient(base_url, auth_token=secret) as client:
            health = client.health()
            assert health["status"] == "ok"
            ident_health = client.pinned_evaluator_identity
            assert isinstance(ident_health, str) and len(ident_health) == 64

            # Batch 1: tasks 1..4 with mixed ####, \boxed, equivalent fraction/float, wrong & empty
            batch1 = client.score_batch(
                [
                    {
                        "candidate_id": "m1_gsm",
                        "task_id": "math_01",
                        "completion": "6*7=42\n#### 42",
                    },
                    {
                        "candidate_id": "m2_comma",
                        "task_id": "math_02",
                        "completion": r"\boxed{1,250}",
                    },
                    {
                        "candidate_id": "m3_frac",
                        "task_id": "math_03",
                        "completion": r"Result: \boxed{0.75}",
                    },
                    {
                        "candidate_id": "m4_sol",
                        "task_id": "math_04",
                        "completion": tasks["math_04"]["sample_solution"],
                    },
                    {
                        "candidate_id": "m1_wrong",
                        "task_id": "math_01",
                        "completion": r"\boxed{999999}",
                    },
                    {"candidate_id": "m1_empty", "task_id": "math_01", "completion": ""},
                ]
            )
            assert batch1.controls_passed is True
            assert batch1.rewards == [1.0, 1.0, 1.0, 1.0, 0.0, 0.0]
            assert batch1.passed == [True, True, True, True, False, False]
            assert batch1.evaluator_identity == ident_health
            assert client.pinned_evaluator_identity == ident_health

            # Batch 2: remaining tasks 5..8 + wrong/empty checks; identity stays pinned
            batch2 = client.score_batch(
                [
                    {"candidate_id": "m5_pct", "task_id": "math_05", "completion": r"\boxed{25\%}"},
                    {
                        "candidate_id": "m6_tuple",
                        "task_id": "math_06",
                        "completion": tasks["math_06"]["sample_solution"],
                    },
                    {
                        "candidate_id": "m7_alg",
                        "task_id": "math_07",
                        "completion": tasks["math_07"]["sample_solution"],
                    },
                    {
                        "candidate_id": "m8_pi",
                        "task_id": "math_08",
                        "completion": tasks["math_08"]["sample_solution"],
                    },
                    {
                        "candidate_id": "m8_wrong",
                        "task_id": "math_08",
                        "completion": r"\boxed{4\pi}",
                    },
                ]
            )
            assert batch2.controls_passed is True
            assert batch2.rewards == [1.0, 1.0, 1.0, 1.0, 0.0]
            assert batch2.passed == [True, True, True, True, False]
            assert client.pinned_evaluator_identity == ident_health

    # Second server instance with a broken control probe triggers 503 abort_never_zero
    broken_probe = ControlProbe(
        name="broken_math_probe",
        completion=r"\boxed{999}",
        metadata={"ground_truth": "42"},
        expect_passed=True,
    )
    with build_math_server(
        tasks_jsonl=repo_root / "examples" / "math_verifiable" / "sample_tasks.jsonl",
        port=0,
        controls=(broken_probe,),
    ) as bad_srv:
        host, port = bad_srv.start()
        bad_url = f"http://{host}:{port}"
        with RewardHTTPClient(bad_url) as bad_client:
            with pytest.raises(RewardMeasurementFault) as exc_info:
                bad_client.score_batch(
                    [{"candidate_id": "c1", "task_id": "math_01", "completion": r"\boxed{42}"}]
                )
            assert exc_info.value.http_status == 503
            assert exc_info.value.kind == "control"

        fault_req = urllib.request.Request(
            f"{bad_url}/score",
            data=json.dumps(
                {
                    "candidates": [
                        {"candidate_id": "c1", "task_id": "math_01", "completion": r"\boxed{42}"}
                    ]
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as http_503:
            urllib.request.urlopen(fault_req, timeout=3.0)
        assert http_503.value.code == 503
        err_doc = json.loads(http_503.value.read().decode("utf-8"))
        assert err_doc["fault_policy"] == FAULT_POLICY_ABORT_NEVER_ZERO
        assert "results" not in err_doc and "rewards" not in err_doc


# ---------------------------------------------------------------------------
# E2E-T4-03: Isolated Code-Sandbox Scoring Pipeline (HTTP + Spool)
# ---------------------------------------------------------------------------


def test_e2e_t4_03_isolated_code_sandbox_scoring_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    spool_dir_pair: tuple[Path, Path, Path],
) -> None:
    """E2E-T4-03: Thinking parser + CodeSandboxScorer over HTTP and Spool + env and tmpdir isolation."""
    from examples.code_sandbox import (
        CODE_CONTROL_PROBES,
        CodeSandboxScorer,
        SandboxConfig,
        build_scrubbed_env,
    )
    from nlop.model_families import get_model_family
    from nlop.rewards import RewardServer, SpoolRewardBackend
    from nlop.rewards.server import serve_spool_directory

    monkeypatch.setenv("NLOP_T4_SECRET", "must-not-leak-to-child")
    sbx_tmp = tmp_path / "sbx_tmp"
    sbx_tmp.mkdir()
    scrubbed = build_scrubbed_env(sbx_tmp)
    assert "NLOP_T4_SECRET" not in scrubbed
    assert scrubbed["TMPDIR"] == str(sbx_tmp)

    tasks = {
        "sq_task": {
            "task_id": "sq_task",
            "tests": ["assert sq(2) == 4", "assert sq(3) == 9"],
        }
    }
    cfg = SandboxConfig(timeout_seconds=1.0, cpu_seconds=2, partial_credit=True, temp_root=sbx_tmp)
    inner_scorer = CodeSandboxScorer(tasks=tasks, sandbox_config=cfg)

    control_calls: list[list[str]] = []

    def _counting_scorer(cand: Any) -> Any:
        if str(cand.candidate_id).startswith("__control__:"):
            control_calls.append([str(cand.candidate_id)])
        return inner_scorer(cand)

    # Multi-family thinking trace parsing (Qwen3.5 XML + Inkling2-Loop)
    qwen_fam = get_model_family("qwen3_5")
    ink_fam = get_model_family("inkling2_loop")

    passing_xml = qwen_fam.parse_thinking_trace(
        "plan</think>\n```python\ndef sq(x):\n    return x * x\n```<|im_end|>",
        prefilled_open=True,
        finish_reason="stop",
    )
    assert not passing_xml.truncated_in_thinking and "def sq" in passing_xml.code

    trunc_xml = qwen_fam.parse_thinking_trace(
        "<think>import os\nos.system('echo oops')",
        prefilled_open=False,
        finish_reason="length",
    )
    assert trunc_xml.truncated_in_thinking is True
    assert trunc_xml.final_text == "" and trunc_xml.code == "" and trunc_xml.ended_cleanly is False

    trunc_ink = ink_fam.parse_thinking_trace(
        "<|content_thinking|>import os\nos.listdir('.')",
        finish_reason="length",
    )
    assert trunc_ink.truncated_in_thinking is True
    assert trunc_ink.final_text == "" and trunc_ink.code == ""

    sentinel = tmp_path / "ast_sentinel.txt"
    candidates = [
        {
            "candidate_id": "c_pass",
            "task_id": "sq_task",
            "completion": f"```python\n{passing_xml.code}\n```",
        },
        {
            "candidate_id": "c_part",
            "task_id": "sq_task",
            "completion": "def sq(x):\n    return x + 2\n",
        },
        {
            "candidate_id": "c_loop",
            "task_id": "sq_task",
            "completion": "def sq(x):\n    while True:\n        pass\n",
        },
        {
            "candidate_id": "c_impure",
            "task_id": "sq_task",
            "completion": f"import os\nos.open({str(sentinel)!r}, os.O_CREAT)\ndef sq(x): return x*x\n",
        },
        {
            "candidate_id": "c_trunc",
            "task_id": "sq_task",
            "completion": "<|content_thinking|>import os\ndef sq(x): return x*x",
        },
    ]

    def _assert_batch_results(res: Any) -> None:
        assert res.controls_passed is True
        assert res.controls["count"] == 3
        by_id = {r.candidate_id: r for r in res.results}
        assert by_id["c_pass"].reward == 1.0 and by_id["c_pass"].passed is True
        assert by_id["c_pass"].metrics["passed_tests"] == 2.0
        assert by_id["c_pass"].metrics["total_tests"] == 2.0
        assert 0.0 < by_id["c_part"].reward < 1.0
        assert by_id["c_part"].reward == pytest.approx(0.5)
        assert by_id["c_part"].passed is False
        assert by_id["c_loop"].reward == 0.0 and by_id["c_loop"].status == "runtime_timeout"
        assert by_id["c_impure"].reward == 0.0 and by_id["c_impure"].status == "source_rejected"
        assert by_id["c_trunc"].reward == 0.0 and by_id["c_trunc"].status == "truncated_thinking"
        assert not sentinel.exists()
        assert list(sbx_tmp.glob("nlop_sandbox_*")) == []

    # 1. Score over live HTTP RewardServer
    with running_reward_server_ctx(_counting_scorer, controls=CODE_CONTROL_PROBES) as (
        _srv,
        _base_url,
        http_client,
    ):
        http_res = http_client.score_batch(candidates)
        _assert_batch_results(http_res)
        assert len(control_calls) == 3

    # 2. Score over SpoolRewardBackend
    spool_dir, _req_dir, _resp_dir = spool_dir_pair
    spool_srv = RewardServer(_counting_scorer, controls=CODE_CONTROL_PROBES)
    stop_evt = threading.Event()
    spool_thread = threading.Thread(
        target=serve_spool_directory,
        args=(spool_srv, spool_dir),
        kwargs={"poll_interval": 0.02, "timeout": 20.0, "stop_when": stop_evt.is_set},
        daemon=True,
    )
    spool_thread.start()
    try:
        with SpoolRewardBackend(
            spool_dir, poll_interval=0.02, timeout_seconds=15.0
        ) as spool_client:
            spool_res = spool_client.score_batch(candidates)
            _assert_batch_results(spool_res)
            spool_client.signal_exit()
    finally:
        stop_evt.set()
        spool_thread.join(timeout=3.0)
        spool_srv.close()

    # Both HTTP and Spool ran all 3 canonical ControlProbes per batch (3 + 3 = 6)
    assert len(control_calls) == 6
    assert spool_res.rewards == http_res.rewards


# ---------------------------------------------------------------------------
# E2E-T4-04: Multi-Domain Reward-Plugged RL Loop
# ---------------------------------------------------------------------------


def test_e2e_t4_04_multi_domain_reward_plugged_rl_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """E2E-T4-04: Identical 2-step RL trainer plugged with math_verifiable then code_sandbox + 503 abort."""
    from examples.code_sandbox import CODE_CONTROL_PROBES, CodeSandboxScorer, SandboxConfig
    from examples.math_verifiable import MATH_CONTROL_PROBES, MathScorer
    from nlop.rewards import InProcessRewardBackend, RewardMeasurementFault
    from nlop.rl_lora import vllm_train

    model_dir = tmp_path / "model"
    bundle = _prepare_inkling_loop_bundle(model_dir, seed=73)
    _mock_cuda_single_gpu(monkeypatch)
    _patch_transformers_loader(monkeypatch, bundle)

    # Verify InProcessRewardBackend works identically with MathScorer
    in_proc = InProcessRewardBackend(
        MathScorer({"m0": {"ground_truth": "42"}}), controls=MATH_CONTROL_PROBES
    )
    in_proc_res = in_proc.score_batch(
        [{"candidate_id": "ip1", "task_id": "m0", "completion": r"\boxed{42}"}]
    )
    assert in_proc_res.controls_passed is True and in_proc_res.rewards == [1.0]

    # Mock active wandb run to verify OptionalWandbLogger logs extensible metrics cleanly
    logged_steps: list[tuple[int, dict[str, Any]]] = []
    finished_runs: list[bool] = []

    class _FakeWandbRun:
        id = "t4-04-run"
        url = "https://example.invalid/t4-04"

        def log(self, data: Mapping[str, Any], *, step: int) -> None:
            logged_steps.append((step, dict(data)))

        def finish(self) -> None:
            finished_runs.append(True)

    monkeypatch.setitem(
        sys.modules, "wandb", types.SimpleNamespace(init=lambda **_kw: _FakeWandbRun())
    )

    # --- Domain 1: math_verifiable (2-step full pass) ---
    math_data = tmp_path / "math_data"
    write_jsonl_dataset_rows(
        math_data,
        [
            {"id": "m0", "split": "train", "prompt": "What is 6*7?", "ground_truth": "42"},
            {"id": "m1", "split": "train", "prompt": "What is 3*4?", "ground_truth": "12"},
        ],
    )
    math_tasks = {"m0": {"ground_truth": "42"}, "m1": {"ground_truth": "12"}}
    math_out = tmp_path / "math_rl_out"

    w_math, th_math, vllm_math_url = _start_fake_vllm_grpo_worker(
        model_dir,
        bundle,
        cand_text_fn=lambda _call, _t, c, prompt_s: (
            (
                "<|message_model|><|content_thinking|>plan<|end_message|>"
                f"<|message_model|><|content_text|>\\boxed{{{('42' if '6*7' in prompt_s else '12') if c == 0 else '99'}}}<|end_message|>"
                "<|content_model_end_sampling|>"
            ),
            "stop",
        ),
    )
    try:
        with running_reward_server_ctx(MathScorer(math_tasks), controls=MATH_CONTROL_PROBES) as (
            _srv,
            reward_url,
            _cli,
        ):
            args_math = vllm_train.arguments(
                [
                    "--model",
                    str(model_dir),
                    "--revision",
                    PIN_REV,
                    "--output-dir",
                    str(math_out),
                    "--data-dir",
                    str(math_data),
                    "--vllm-url",
                    vllm_math_url,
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
                    "--lr",
                    "1e-4",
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
                    "--wandb-project",
                    "nlop-test",
                ]
            )
            args_math.export_vllm_adapter = False
            math_summary = vllm_train.experiment(args_math)
    finally:
        w_math.shutdown()
        w_math.server_close()
        th_math.join(timeout=2.0)

    assert math_summary["status"] == "passed"
    assert math_summary["global_step"] == 2
    assert "extracted" in math_summary["mean_metrics"]
    assert "matched" in math_summary["mean_metrics"]
    math_lines = [
        json.loads(line)
        for line in (math_out / "grpo_metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [r["step"] for r in math_lines] == [1, 2]
    assert len(logged_steps) >= 2 and finished_runs == [True]

    # --- Domain 2: code_sandbox (step 1 succeeds + ckpt; step 2 503 control failure aborts) ---
    code_data = tmp_path / "code_data"
    code_tests = ["assert f(2) == 4", "assert f(3) == 6"]
    write_jsonl_dataset_rows(
        code_data,
        [
            {"id": "c0", "split": "train", "prompt": "Write f(x)=2*x", "tests": code_tests},
            {"id": "c1", "split": "train", "prompt": "Write f(x)=2*x again", "tests": code_tests},
        ],
    )
    code_scorer = CodeSandboxScorer(
        {"c0": {"tests": code_tests}, "c1": {"tests": code_tests}},
        sandbox_config=SandboxConfig(timeout_seconds=2.0),
    )
    fault_state = {"calls": 0, "fail_control": False}

    def _code_with_step2_fault(cand: Any) -> Any:
        if (
            str(cand.candidate_id).startswith("__control__:ground_truth")
            and fault_state["fail_control"]
        ):
            from nlop.rewards import RewardCandidateResult

            return RewardCandidateResult(
                candidate_id=cand.candidate_id,
                reward=0.0,
                passed=False,
                status="wrong_answer",
            )
        return code_scorer(cand)

    def _code_cand_text(_call: int, _t: int, c: int, _prompt_s: str) -> tuple[str, str]:
        if c == 0:
            fault_state["calls"] += 1
            if fault_state["calls"] >= 2:
                fault_state["fail_control"] = True
            body = "```python\ndef f(x):\n    return 2 * x\n```"
        else:
            body = "```python\ndef f(x):\n    return 0\n```"
        return (
            f"<|message_model|><|content_thinking|>ok<|end_message|>"
            f"<|message_model|><|content_text|>{body}<|end_message|>"
            "<|content_model_end_sampling|>",
            "stop",
        )

    code_out = tmp_path / "code_rl_out"
    w_code, th_code, vllm_code_url = _start_fake_vllm_grpo_worker(
        model_dir, bundle, cand_text_fn=_code_cand_text
    )
    try:
        with running_reward_server_ctx(_code_with_step2_fault, controls=CODE_CONTROL_PROBES) as (
            _srv,
            code_reward_url,
            _cli,
        ):
            args_code = vllm_train.arguments(
                [
                    "--model",
                    str(model_dir),
                    "--revision",
                    PIN_REV,
                    "--output-dir",
                    str(code_out),
                    "--data-dir",
                    str(code_data),
                    "--vllm-url",
                    vllm_code_url,
                    "--reward-backend",
                    "http",
                    "--reward-url",
                    code_reward_url,
                    "--steps",
                    "2",
                    "--save-every",
                    "1",
                    "--batch-tasks",
                    "1",
                    "--group-size",
                    "2",
                    "--lr",
                    "1e-4",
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
            )
            args_code.export_vllm_adapter = False
            with pytest.raises(RewardMeasurementFault) as exc_info:
                vllm_train.experiment(args_code)
            assert exc_info.value.http_status == 503
    finally:
        w_code.shutdown()
        w_code.server_close()
        th_code.join(timeout=2.0)

    # Step 1 checkpoint & extensible code metrics preserved; step 2 never stepped optimizer
    step1_meta = vllm_train.inspect_vllm_grpo_checkpoint(code_out / "checkpoints" / "step-000001")
    assert step1_meta["state"]["global_step"] == 1
    assert step1_meta["state"]["optimizer_steps"] == 1
    assert not (code_out / "checkpoints" / "step-000002").exists()
    code_lines = [
        json.loads(line)
        for line in (code_out / "grpo_metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(code_lines) == 1
    assert "passed_tests" in code_lines[0]["mean_metrics"]
    assert "total_tests" in code_lines[0]["mean_metrics"]


# ---------------------------------------------------------------------------
# E2E-T4-05: Open-Source Release & Governance Gate
# ---------------------------------------------------------------------------


def test_e2e_t4_05_open_source_release_and_governance_gate(repo_root: Path) -> None:
    """E2E-T4-05: ruff check/format, WORKFLOWS, docs telemetry, zero leakage, & unsigned 3-trailer git log."""
    ruff_bin = str(Path(sys.executable).parent / "ruff")
    if not Path(ruff_bin).is_file():
        resolved = shutil.which("ruff")
        assert resolved, "Could not locate ruff executable"
        ruff_bin = resolved

    chk = subprocess.run(
        [ruff_bin, "check", "."], cwd=str(repo_root), capture_output=True, text=True
    )
    assert chk.returncode == 0, chk.stdout + chk.stderr
    fmt = subprocess.run(
        [ruff_bin, "format", "--check", "."], cwd=str(repo_root), capture_output=True, text=True
    )
    assert fmt.returncode == 0, fmt.stdout + fmt.stderr

    # Packaging & LICENSE
    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["name"] == "nonlocally-operator"
    assert pyproject["project"]["dependencies"] == []
    assert pyproject["project"]["license"] == "MIT"
    license_txt = (repo_root / "LICENSE").read_text(encoding="utf-8")
    assert (
        "MIT License" in license_txt
        and "Permission is hereby granted, free of charge" in license_txt
    )

    # WORKFLOWS completeness
    from nlop import workflows

    assert set(workflows.WORKFLOWS) == {
        "sft_lora",
        "rl_lora",
        "online_grpo",
        "node_sft_rft",
        "node_online_grpo",
        "reward_server",
    }
    for name, wf in workflows.WORKFLOWS.items():
        assert importlib.util.find_spec(wf.module) is not None, name
        assert wf.entrypoint.strip(), name
        assert wf.artifact_contract, name
        assert wf.failure_behavior.strip(), name
        assert wf.gpu_requirements.strip(), name
        assert wf.gpus >= (1 if wf.kind in {"sft", "rl"} else 0), name

    # README.md & docs/*.md checks (unconditional + conditional M5 telemetry table)
    groups = build_forbidden_pattern_groups()
    docs_entries: list[tuple[str, str]] = []
    readme_text = (repo_root / "README.md").read_text(encoding="utf-8")
    docs_entries.append(("README.md", readme_text))
    docs_dir = repo_root / "docs"
    if docs_dir.is_dir():
        for md in sorted(docs_dir.glob("*.md")):
            docs_entries.append((f"docs/{md.name}", md.read_text(encoding="utf-8")))
    combined_docs = "\n\n".join(txt for _, txt in docs_entries)
    doc_hits = _scan_texts_against_forbidden(docs_entries, groups)
    assert not doc_hits, f"Leakage in docs: {doc_hits}"

    assert "44/60" not in combined_docs, "Found stale 44/60 snapshot text in docs"
    assert "at fork time" not in combined_docs.lower(), "Found stale 'at fork time' text in docs"

    has_telemetry = (
        "telemetry" in readme_text.lower() or "82.7" in readme_text or "148.43" in readme_text
    ) and "inkling-2-small" in readme_text.lower()
    if os.environ.get("NLOP_REQUIRE_M5_DOCS") == "1" or has_telemetry:
        for tok in (
            "Qwen3.5",
            "82.7 GiB",
            "0.00043",
            "0.00055",
            "Qwen3.6-35B-A3B-FP8",
            "90.6 GiB",
            "0.00235",
            "33.1%",
            "59.0%",
            "Inkling-2-Mini",
            "0.00461",
            "160.1M",
            "GLM-5.3-Flash",
            "134.0",
            "159.0 GiB",
            "0.00321",
            "0.00373",
            "54.82%",
            "178/178",
            "Inkling-2-Small",
            "148.1 GiB",
            "915",
            "924",
            "148.43 GiB",
            "0.00214",
            "0.00244",
            "29.81%",
            "58,054,358",
            "38.3ms",
            "0.037%",
            "639.4 tok/s",
            "60/60",
            "123.10 GiB",
            "129,811",
        ):
            assert tok in readme_text, f"Missing verified telemetry token {tok!r}"

    # Working tree + full git history zero-leakage scan
    ls_out = subprocess.check_output(
        ["git", "-C", str(repo_root), "ls-files", "--cached", "--others", "--exclude-standard"],
        text=True,
    )
    tree_items: list[tuple[str, str]] = []
    for rel in sorted(ls_out.splitlines()):
        rel_s = rel.strip()
        if not rel_s:
            continue
        p = repo_root / rel_s
        if p.is_file() and "__pycache__" not in p.parts:
            try:
                tree_items.append((rel_s, p.read_text(encoding="utf-8")))
            except (OSError, UnicodeDecodeError):
                continue
    tree_hits = _scan_texts_against_forbidden(tree_items, groups, include_launcher_paths=True)
    assert not tree_hits, "Working tree leakage:\n" + "\n".join(tree_hits)

    log_out = subprocess.check_output(
        ["git", "--no-pager", "-C", str(repo_root), "log", "--all", "-p"],
        text=True,
        errors="replace",
    )
    filtered_log = "\n".join(
        line
        for line in log_out.splitlines()
        if not line.startswith(("Author:", "Commit:", "    Co-authored-by: Homi"))
    )
    hist_hits = _scan_texts_against_forbidden([("git-history", filtered_log)], groups)
    assert not hist_hits, f"Git history leakage: {hist_hits}"

    # 100% unsigned commits with exact 3 trailers once each
    sep_rec, sep_fld = "\x1e", "\x1f"
    commits_raw = subprocess.check_output(
        ["git", "-C", str(repo_root), "log", f"--format={sep_rec}%H{sep_fld}%G?{sep_fld}%B"],
        text=True,
    )
    records = [r for r in commits_raw.split(sep_rec) if r.strip()]
    assert records
    for rec in records:
        chash, gpg, body = rec.split(sep_fld, 2)
        assert gpg == "N", f"{chash}: expected unsigned commit (%G?='N'), got {gpg!r}"
        lines = [line.strip() for line in body.splitlines()]
        for trailer in REQUIRED_COMMIT_TRAILERS:
            assert sum(1 for line in lines if line == trailer) == 1, (
                f"{chash}: trailer {trailer!r} count != 1"
            )


# ---------------------------------------------------------------------------
# E2E-T4-06: End-to-End 2-Stage Offline Verifiable Math Post-Training
# ---------------------------------------------------------------------------


def test_e2e_t4_06_end_to_end_two_stage_offline_verifiable_math_post_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """E2E-T4-06: SFT -> --init-adapter Online Dr. GRPO (R3 2-pass LIFO + T=0.8 TIS + T=1.0 KL) -> --resume."""
    from peft import PeftModel

    from examples.math_verifiable import MATH_CONTROL_PROBES, MathScorer
    from nlop.rl_lora import vllm_train
    from nlop.sft_lora import train as sft_train

    model_dir = tmp_path / "model"
    # 3 layers with core [1..3) x 2 passes = 5 router visits -> exercises multi-pass LIFO R3 stack!
    bundle = _prepare_inkling_loop_bundle(
        model_dir, num_hidden_layers=3, core_start=1, num_passes=2, seed=83
    )
    _mock_cuda_single_gpu(monkeypatch)
    _patch_transformers_loader(monkeypatch, bundle)

    # Stage 1: SFT warmup
    sft_data = tmp_path / "sft_data"
    write_jsonl_dataset_rows(
        sft_data,
        [
            {"id": "s1", "split": "train", "prompt": "Compute 6*7.", "target": r"\boxed{42}"},
            {"id": "s2", "split": "train", "prompt": "Compute 3*4.", "target": r"\boxed{12}"},
            {"id": "se", "split": "eval", "prompt": "Compute 2+2.", "target": r"\boxed{4}"},
        ],
    )
    sft_out = tmp_path / "sft_out"
    sft_metrics = sft_train.experiment(
        sft_train.arguments(
            [
                "--model",
                str(model_dir),
                "--revision",
                PIN_REV,
                "--data-dir",
                str(sft_data),
                "--run-name",
                "t4-06-sft",
                "--output-dir",
                str(sft_out),
                "--steps",
                "2",
                "--model-family",
                "inkling2_loop",
                "--lora-rank",
                "4",
                "--lr",
                "1e-4",
                "--completion-only-logits",
                "on",
                "--no-gradient-checkpointing",
            ]
        )
    )
    assert sft_metrics["status"] == "passed"
    assert sft_metrics["completion_only_logits_active"] is True
    assert sft_metrics["adapter_reload_logits_match"] is True
    assert sft_metrics["adapter_reload_logits_max_absolute_error"] <= 1e-5
    init_adapter_dir = sft_out / "adapter"
    assert (init_adapter_dir / "adapter_model.safetensors").is_file()

    # Reference model initialized with Stage-1 SFT adapter so fake vLLM logprobs align closely
    ref_peft = PeftModel.from_pretrained(copy.deepcopy(bundle["base_model"]), init_adapter_dir)
    ref_peft.eval()

    # Stage 2: Online Dr. GRPO (--init-adapter -> --stop-after 2 -> --resume to step 4)
    rl_data = tmp_path / "rl_data"
    write_jsonl_dataset_rows(
        rl_data,
        [
            {"id": "m0", "split": "train", "prompt": "Compute 6*7.", "ground_truth": "42"},
            {"id": "m1", "split": "train", "prompt": "Compute 9*5.", "ground_truth": "45"},
        ],
    )
    curr_path = rl_data / "curriculum.jsonl"
    curr_path.write_text((rl_data / "dataset.jsonl").read_text(encoding="utf-8"), encoding="utf-8")

    math_tasks = {"m0": {"ground_truth": "42"}, "m1": {"ground_truth": "45"}}

    def _math_cand(_call: int, _t_idx: int, c_idx: int, prompt_s: str) -> tuple[str, str]:
        ans = ("42" if "6*7" in prompt_s else "45") if c_idx == 0 else "999"
        return (
            f"<|message_model|><|content_thinking|>step<|end_message|>"
            f"<|message_model|><|content_text|>\\boxed{{{ans}}}<|end_message|>"
            "<|content_model_end_sampling|>",
            "stop",
        )

    w_srv, w_th, vllm_url = _start_fake_vllm_grpo_worker(
        model_dir,
        bundle,
        temperature=0.8,
        num_layer_visits=5,
        top_k=2,
        cand_text_fn=_math_cand,
        ref_model_for_logprobs=ref_peft,
    )
    out_stage1 = tmp_path / "rl_stage1"
    out_stage2 = tmp_path / "rl_stage2"
    try:
        with running_reward_server_ctx(MathScorer(math_tasks), controls=MATH_CONTROL_PROBES) as (
            _rs,
            reward_url,
            reward_cli,
        ):
            pinned_id = reward_cli.health()["evaluator_identity"]

            def _rl_argv(out_p: Path, extra: list[str]) -> list[str]:
                return [
                    "--model",
                    str(model_dir),
                    "--revision",
                    PIN_REV,
                    "--output-dir",
                    str(out_p),
                    "--data-dir",
                    str(rl_data),
                    "--curriculum-jsonl",
                    str(curr_path),
                    "--vllm-url",
                    vllm_url,
                    "--reward-backend",
                    "http",
                    "--reward-url",
                    reward_url,
                    "--expected-evaluator-identity",
                    pinned_id,
                    "--steps",
                    "4",
                    "--save-every",
                    "2",
                    "--batch-tasks",
                    "1",
                    "--group-size",
                    "2",
                    "--temperature",
                    "0.8",
                    "--kl-coef",
                    "0.02",
                    "--lr",
                    "5e-5",
                    "--warmup-steps",
                    "1",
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
                    "--gradient-checkpointing",
                    *extra,
                ]

            # 2a: --init-adapter + --stop-after 2 (ref_mode="ref_adapter", use_reentrant=False R3)
            sum_2a = vllm_train.experiment(
                vllm_train.arguments(
                    _rl_argv(
                        out_stage1, ["--init-adapter", str(init_adapter_dir), "--stop-after", "2"]
                    )
                )
            )
            assert sum_2a["status"] == "checkpointed"
            assert sum_2a["global_step"] == 2
            assert sum_2a["ref_mode"] == "ref_adapter"
            ckpt2 = out_stage1 / "checkpoints" / "step-000002"
            meta2 = vllm_train.inspect_vllm_grpo_checkpoint(ckpt2)
            assert meta2["state"]["evaluator_identity"] == pinned_id
            assert (ckpt2 / "ref_adapter" / "adapter_model.safetensors").is_file()

            # 2b: --resume to step 4
            sum_2b = vllm_train.experiment(
                vllm_train.arguments(_rl_argv(out_stage2, ["--resume", str(ckpt2)]))
            )
    finally:
        w_srv.shutdown()
        w_srv.server_close()
        w_th.join(timeout=2.0)

    assert sum_2b["status"] == "passed"
    assert sum_2b["global_step"] == 4
    assert sum_2b["policy_version"] == 4
    assert sum_2b["optimizer_steps"] == 4
    assert sum_2b["ref_mode"] == "ref_adapter"
    assert sum_2b["r3_mode"] == "replay"
    assert sum_2b["evaluator_identity"] == pinned_id
    assert "matched" in sum_2b["mean_metrics"]
    lines_2b = [
        json.loads(line)
        for line in (out_stage2 / "grpo_metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [r["step"] for r in lines_2b] == [3, 4]
    assert all(r["kl_ref_k3"] >= 0.0 and r["parity_passed"] is True for r in lines_2b)


# ---------------------------------------------------------------------------
# E2E-T4-07: Offline Isolated Code-Sandbox RL Loop with Truncation & Fault Isolation
# ---------------------------------------------------------------------------


def test_e2e_t4_07_offline_isolated_code_sandbox_rl_with_truncation_and_fault_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """E2E-T4-07: vllm_train + CodeSandboxScorer + truncated unsafe prose pre-filter + 503 abort."""
    from examples.code_sandbox import CODE_CONTROL_PROBES, CodeSandboxScorer, SandboxConfig
    from nlop.rewards import RewardCandidateResult, RewardMeasurementFault
    from nlop.rl_lora import vllm_train

    model_dir = tmp_path / "model"
    bundle = _prepare_inkling_loop_bundle(model_dir, seed=89)
    _mock_cuda_single_gpu(monkeypatch)
    _patch_transformers_loader(monkeypatch, bundle)

    data_dir = tmp_path / "code_rl_data"
    tests = ["assert two_sum([2, 7], 9) == [0, 1]", "assert two_sum([3, 3], 6) == [0, 1]"]
    write_jsonl_dataset_rows(
        data_dir,
        [
            {"id": "c0", "split": "train", "prompt": "Implement two_sum", "tests": tests},
            {"id": "c1", "split": "train", "prompt": "Implement two_sum 2", "tests": tests},
        ],
    )
    curr_path = data_dir / "curriculum.jsonl"
    curr_path.write_text((data_dir / "dataset.jsonl").read_text(encoding="utf-8"), encoding="utf-8")

    base_scorer = CodeSandboxScorer(
        {"c0": {"tests": tests}, "c1": {"tests": tests}},
        sandbox_config=SandboxConfig(timeout_seconds=2.0),
    )
    seen_completions: list[str] = []
    probe_ctl = {"fail_control": False}

    def _spy_scorer(cand: Any) -> Any:
        if str(cand.candidate_id).startswith("__control__:"):
            if probe_ctl["fail_control"]:
                return RewardCandidateResult(
                    candidate_id=cand.candidate_id,
                    reward=0.0,
                    passed=False,
                    status="wrong_answer",
                )
            return base_scorer(cand)
        seen_completions.append(str(cand.completion))
        return base_scorer(cand)

    def _cand_fn(call_idx: int, _t_idx: int, c_idx: int, _prompt_s: str) -> tuple[str, str]:
        if c_idx == 0:
            return (
                "<|message_model|><|content_thinking|>ok<|end_message|>"
                "<|message_model|><|content_text|>```python\n"
                "def two_sum(nums, target):\n"
                "    seen = {}\n"
                "    for i, v in enumerate(nums):\n"
                "        if target - v in seen:\n"
                "            return [seen[target - v], i]\n"
                "        seen[v] = i\n"
                "    return []\n"
                "```<|end_message|><|content_model_end_sampling|>",
                "stop",
            )
        if c_idx == 1:
            return (
                "<|message_model|><|content_thinking|>ok<|end_message|>"
                "<|message_model|><|content_text|>```python\n"
                "def two_sum(nums, target):\n    return [-1, -1]\n"
                "```<|end_message|><|content_model_end_sampling|>",
                "stop",
            )
        # Candidate 2: length-truncated thinking prose containing impure open('/etc/passwd')
        if call_idx >= 2:
            probe_ctl["fail_control"] = True
        return (
            "<|message_model|><|content_thinking|>open('/etc/passwd').read()",
            "length",
        )

    w_srv, w_th, vllm_url = _start_fake_vllm_grpo_worker(model_dir, bundle, cand_text_fn=_cand_fn)
    out_dir = tmp_path / "code_grpo_out"
    try:
        with running_reward_server_ctx(_spy_scorer, controls=CODE_CONTROL_PROBES) as (
            _rs,
            reward_url,
            _cli,
        ):
            args = vllm_train.arguments(
                [
                    "--model",
                    str(model_dir),
                    "--revision",
                    PIN_REV,
                    "--output-dir",
                    str(out_dir),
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
                    "--save-every",
                    "1",
                    "--batch-tasks",
                    "1",
                    "--group-size",
                    "3",
                    "--lr",
                    "1e-4",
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
            )
            args.export_vllm_adapter = False
            with pytest.raises(RewardMeasurementFault) as exc_info:
                vllm_train.experiment(args)
            assert exc_info.value.http_status == 503
    finally:
        w_srv.shutdown()
        w_srv.server_close()
        w_th.join(timeout=2.0)

    # Truncated prose NEVER reached CodeSandboxScorer (only 2 non-truncated cands/step * 2 steps)
    assert not any("open('/etc/passwd')" in comp for comp in seen_completions)
    assert len(seen_completions) == 4

    step1_rec = json.loads(
        (out_dir / "grpo_metrics.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert step1_rec["step"] == 1
    assert step1_rec["truncated"] == 1
    assert step1_rec["mean_metrics"]["passed_tests"] == pytest.approx(1.0)
    assert step1_rec["mean_metrics"]["total_tests"] == pytest.approx(2.0)
    ckpt1 = vllm_train.inspect_vllm_grpo_checkpoint(out_dir / "checkpoints" / "step-000001")
    assert ckpt1["state"]["global_step"] == 1
    assert not (out_dir / "checkpoints" / "step-000002").exists()


# ---------------------------------------------------------------------------
# E2E-T4-08: Multi-Rank CPU Gloo FSDP2 Packed NVFP4+MXFP8 Thinking-RFT
# ---------------------------------------------------------------------------


def _write_tiny_inkling2_packed_checkpoint(
    dest_dir: Path,
    *,
    num_experts: int = 288,
    hidden_dim: int = 32,
    intermediate_dim: int = 32,
    vocab_size: int = 64,
) -> Path:
    import torch
    from safetensors.torch import save_file
    from transformers import (
        Inkling2Config,
        Inkling2ForConditionalGeneration,
        Inkling2TextConfig,
        Inkling2VisionConfig,
    )

    dest_dir.mkdir(parents=True, exist_ok=True)
    tcfg = Inkling2TextConfig(
        vocab_size=vocab_size,
        unpadded_vocab_size=vocab_size,
        pad_token_id=0,
        eos_token_id=2,
        hidden_size=hidden_dim,
        intermediate_size=intermediate_dim,
        moe_intermediate_size=intermediate_dim,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        n_routed_experts=num_experts,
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
        text_hidden_size=hidden_dim,
    )
    cfg = Inkling2Config(text_config=tcfg, vision_config=vcfg, image_token_id=3)
    cfg.save_pretrained(dest_dir)
    torch.manual_seed(408)
    m_ref = Inkling2ForConditionalGeneration(cfg)

    s0: dict[str, torch.Tensor] = {}
    s1: dict[str, torch.Tensor] = {}
    wm: dict[str, str] = {}
    for k, v in m_ref.state_dict().items():
        if "layers.0.mlp.experts." in k or "layers.1.mlp.experts." in k:
            continue
        t = v.contiguous()
        if "layers.1." in k or k == "lm_head.weight":
            s1[k] = t
            wm[k] = "model-00002-of-00002.safetensors"
        else:
            s0[k] = t
            wm[k] = "model-00001-of-00002.safetensors"

    p0 = "model.language_model.layers.0.mlp.experts"
    for ek, ev in (
        (
            f"{p0}.w13_weight",
            torch.randint(
                0, 256, (num_experts, 2 * intermediate_dim, hidden_dim // 2), dtype=torch.uint8
            ),
        ),
        (
            f"{p0}.w13_weight_scale",
            torch.ones(
                num_experts, 2 * intermediate_dim, hidden_dim // 16, dtype=torch.float8_e4m3fn
            ),
        ),
        (f"{p0}.w13_weight_amax", torch.ones(num_experts, dtype=torch.float32)),
        (f"{p0}.w13_weight_outer_scale_denominator", torch.tensor([2688.0], dtype=torch.float32)),
        (
            f"{p0}.w2_weight",
            torch.randint(
                0, 256, (num_experts, hidden_dim, intermediate_dim // 2), dtype=torch.uint8
            ),
        ),
        (
            f"{p0}.w2_weight_scale",
            torch.ones(num_experts, hidden_dim, intermediate_dim // 16, dtype=torch.float8_e4m3fn),
        ),
        (f"{p0}.w2_weight_amax", torch.ones(num_experts, dtype=torch.float32)),
        (f"{p0}.w2_weight_outer_scale_denominator", torch.tensor([2688.0], dtype=torch.float32)),
    ):
        s0[ek] = ev
        wm[ek] = "model-00001-of-00002.safetensors"

    p1 = "model.language_model.layers.1.mlp.experts"
    for ek, ev in (
        (
            f"{p1}.w13_weight",
            torch.ones(num_experts, 2 * intermediate_dim, hidden_dim, dtype=torch.float8_e4m3fn),
        ),
        (
            f"{p1}.w13_weight_scale",
            torch.full(
                (num_experts, 2 * intermediate_dim, hidden_dim // 32), 127, dtype=torch.uint8
            ),
        ),
        (
            f"{p1}.w2_weight",
            torch.ones(num_experts, hidden_dim, intermediate_dim, dtype=torch.float8_e4m3fn),
        ),
        (
            f"{p1}.w2_weight_scale",
            torch.full((num_experts, hidden_dim, intermediate_dim // 32), 127, dtype=torch.uint8),
        ),
    ):
        s1[ek] = ev
        wm[ek] = "model-00002-of-00002.safetensors"

    save_file(s0, str(dest_dir / "model-00001-of-00002.safetensors"))
    save_file(s1, str(dest_dir / "model-00002-of-00002.safetensors"))
    save_file({"mtp.head.weight": torch.zeros(4, 4)}, str(dest_dir / "mtp.safetensors"))
    wm["mtp.head.weight"] = "mtp.safetensors"
    (dest_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": wm}, indent=2), encoding="utf-8"
    )
    (dest_dir / "hf_quant_config.json").write_text(
        json.dumps(
            {
                "model": {
                    "parameter_groups": [
                        {"compute_dtype": "nvfp4", "tensors": [f"{p0}.w13_weight"]},
                        {"compute_dtype": "mxfp8", "tensors": [f"{p1}.w13_weight"]},
                    ]
                }
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return dest_dir


def test_e2e_t4_08_multi_rank_cpu_gloo_fsdp2_packed_nvfp4_mxfp8_thinking_rft(
    tmp_path: Path,
    cpu_gloo_spawn: Callable[..., Any],
) -> None:
    """E2E-T4-08: 2-rank CPU Gloo FSDP2 packed NVFP4+MXFP8 Thinking-RFT + reload parity + vLLM export."""
    from nlop.node_lora import inkling2_patches

    model_dir = _write_tiny_inkling2_packed_checkpoint(tmp_path / "ink2_ckpt", num_experts=288)
    data_dir = tmp_path / "rft_data"
    make_dummy_png(data_dir / "img.png")
    write_jsonl_dataset_rows(
        data_dir,
        [
            {
                "id": "rft_1",
                "split": "train",
                "prompt": "Compute 2+2.",
                "image": "img.png",
                "raw_completion": "<|message_model|><|content_thinking|>2+2=4<|content_text|>4<|content_model_end_sampling|>",
            },
            {
                "id": "rft_2",
                "split": "train",
                "prompt": "Compute 3*5 nicely.",
                "image": "img.png",
                "raw_completion": "<|message_model|><|content_thinking|>3*5=15<|content_text|>15<|content_model_end_sampling|>",
            },
            {
                "id": "rft_3",
                "split": "train",
                "prompt": "Compute 10-3 with care.",
                "image": "img.png",
                "raw_completion": "<|message_model|><|content_thinking|>10-3=7<|content_text|>7<|content_model_end_sampling|>",
            },
            {
                "id": "rft_ev1",
                "split": "eval",
                "prompt": "Compute 1+1.",
                "image": "img.png",
                "raw_completion": "<|message_model|><|content_thinking|>1+1=2<|content_text|>2<|content_model_end_sampling|>",
            },
        ],
    )
    out_dir = tmp_path / "fsdp_rft_out"

    script = f"""
import json
from pathlib import Path
from types import SimpleNamespace
import torch
import transformers
from transformers import AutoProcessor, AutoTokenizer
from nlop.node_lora import fsdp_sft, fsdp_loader

class _InkProc:
    def __init__(self) -> None:
        self.chat_template = "{{% if reasoning_effort %}}{{% endif %}}"
        self.tokenizer = SimpleNamespace(eos_token="<|content_model_end_sampling|>")

    def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=False, reasoning_effort=None, **kw):
        assert tokenize is False
        del add_generation_prompt, kw
        eff = "0" if reasoning_effort == 0.0 else str(reasoning_effort or "0.2")
        out = f"<|message_system|><|content_text|>Thinking effort level: {{eff}}<|end_message|>"
        for m in messages:
            role = "model" if m["role"] == "assistant" else m["role"]
            c = m.get("content", "")
            txt = "".join(str(x.get("text", "")) for x in c) if isinstance(c, list) else str(c)
            out += f"<|message_{{role}}|><|content_text|>{{txt}}<|end_message|>"
        return out

    def __call__(self, text=None, images=None, return_tensors=None, **kw):
        del kw
        s = text[0] if isinstance(text, list) else str(text)
        text_ids = [((ord(ch) % 58) + 4) for ch in s] or [4]
        ids = ([1, 3] + text_ids) if images is not None else text_ids
        if return_tensors == "pt":
            t = torch.tensor([ids], dtype=torch.long)
            out = {{"input_ids": t, "attention_mask": torch.ones_like(t)}}
            if images is not None:
                out["pixel_values"] = torch.full((1, 8, 8, 3), 0.25, dtype=torch.bfloat16)
                out["image_grid_thw"] = torch.tensor([[1, 1, 1]], dtype=torch.long)
            return out
        return {{"input_ids": ids}}

    def save_pretrained(self, dst):
        p = Path(dst)
        p.mkdir(parents=True, exist_ok=True)
        (p / "tokenizer_config.json").write_text('{{"tokenizer_class":"Mock"}}\\n', encoding="utf-8")

def worker(rank, world_size, mesh):
    proc = _InkProc()
    AutoProcessor.from_pretrained = staticmethod(lambda *_a, **_kw: proc)
    AutoTokenizer.from_pretrained = staticmethod(lambda *_a, **_kw: proc)
    torch.cuda.reset_peak_memory_stats = lambda _d=None: None
    torch.cuda.max_memory_allocated = lambda _d=None: 0
    torch.cuda.synchronize = lambda _d=None: None
    fsdp_sft._init_distributed = lambda: (rank, rank, world_size, torch.device("cpu"), mesh, False)

    args = fsdp_sft.arguments([
        "--model", {str(model_dir)!r},
        "--output-dir", {str(out_dir)!r},
        "--data-dir", {str(data_dir)!r},
        "--model-family", "inkling2",
        "--lora-targets", "inkling-attn7",
        "--lora-rank", "4",
        "--steps", "2",
        "--batch-size", "3",
        "--lr", "1e-3",
        "--max-length", "256",
        "--completion-only-logits", "on",
        "--lm-head-chunk-size", "16",
        "--raw-completion",
    ])
    res = fsdp_sft.experiment(args)
    assert res["status"] == "passed"
    assert res["model_family"] == "inkling2"
    assert res["adapter_reload_logits_match"] is True
    assert res["adapter_reload_logits_max_absolute_error"] <= 1e-5
    assert res["lora_delta_l2"] > 0.0
"""
    res = cpu_gloo_spawn(script, world_size=2, timeout=30.0)
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    cfg_doc = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg_doc["load_stats"]["mtp_keys_skipped"] >= 1
    assert cfg_doc["load_stats"]["packed_quantized_tensors_loaded"] == 8
    assert cfg_doc["lora_target_count"] == 14  # 2 layers * 7 attn7 projections

    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["status"] == "passed"
    assert metrics["steps"] == 2
    assert (out_dir / "adapter" / "adapter_model.safetensors").is_file()
    vllm_dir = out_dir / "adapter-vllm"
    assert (vllm_dir / "remap_manifest.json").is_file()
    ver = inkling2_patches.verify_inkling2_vllm_adapter(
        vllm_dir, expected_hf_dir=out_dir / "adapter"
    )
    assert ver["verified"] is True


# ---------------------------------------------------------------------------
# E2E-T4-09: Split-Node Online Dr. GRPO (TP_inf + FSDP2, u16 R3, Swapper, Resume)
# ---------------------------------------------------------------------------


def _write_tiny_glm5_with_init_adapter(
    model_dir: Path,
    init_adapter_dir: Path,
    *,
    num_experts: int = 288,
) -> tuple[Any, Any]:
    import torch
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import save_file
    from transformers import (
        Glm5NextConfig,
        Glm5NextForConditionalGeneration,
        Glm5NextTextConfig,
        Glm5NextVisionConfig,
    )

    from nlop.node_lora.fsdp_loader import select_glm5_lora_targets

    model_dir.mkdir(parents=True, exist_ok=True)
    tcfg = Glm5NextTextConfig(
        vocab_size=64,
        pad_token_id=0,
        hidden_size=32,
        intermediate_size=48,
        moe_intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        n_routed_experts=num_experts,
        num_experts_per_tok=2,
        first_k_dense_replace=1,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        q_lora_rank=8,
        kv_lora_rank=8,
        qk_nope_head_dim=8,
        qk_rope_head_dim=0,
        v_head_dim=8,
        layer_types=["linear_attention", "full_attention"],
        mlp_layer_types=["dense", "sparse"],
    )
    vcfg = Glm5NextVisionConfig(
        depth=1,
        hidden_size=16,
        intermediate_size=32,
        num_heads=2,
        patch_size=4,
        temporal_patch_size=2,
        in_channels=3,
        out_hidden_size=32,
        spatial_merge_size=1,
    )
    cfg = Glm5NextConfig(text_config=tcfg, vision_config=vcfg)
    cfg.save_pretrained(model_dir)
    torch.manual_seed(409)
    base_model = Glm5NextForConditionalGeneration(cfg)
    save_file(
        {k: v.contiguous() for k, v in base_model.state_dict().items()},
        str(model_dir / "model.safetensors"),
    )

    targets = select_glm5_lora_targets(base_model)
    peft_model = get_peft_model(
        copy.deepcopy(base_model),
        LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0.0,
            target_modules=targets,
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    with torch.no_grad():
        for n, p in peft_model.named_parameters():
            if ".lora_B." in n:
                p.fill_(0.02)
    init_adapter_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(init_adapter_dir))
    peft_model.eval()
    return cfg, peft_model


def _glm5_prompt_ids(prompt_str: str) -> list[int]:
    return [((ord(ch) % 54) + 4) for ch in prompt_str[:24]] or [4]


def _start_fake_glm5_vllm_rs_server(
    scoring_model: Any,
    *,
    num_experts: int = 288,
    num_layer_visits: int = 2,
    top_k: int = 2,
    rank1_drift_on_step2: bool = False,
) -> tuple[ThreadingHTTPServer, threading.Thread, str, dict[str, Any]]:
    import torch

    from nlop.rl_lora.vllm_backend import encode_npy_bytes_u16

    state: dict[str, Any] = {"loaded": {}, "call": 0, "step1_calls": 0}
    lock = threading.Lock()
    prompt_str = "[gMASK]<sop><|user|>\nSolve 6*7<|assistant|>\n<think>\n"
    prompt_ids = _glm5_prompt_ids(prompt_str)
    tok_ids = [21, 22, 23]

    with torch.no_grad():
        seq = torch.tensor([prompt_ids + tok_ids[:-1]], dtype=torch.long)
        logits = scoring_model(seq).logits[0, -len(tok_ids) :, :]
        lps_vec = logits.float().log_softmax(-1)
        exact_lps = [float(lps_vec[i, tok].item()) for i, tok in enumerate(tok_ids)]

    eid_high = min(num_experts - 1, 287)
    t_len = len(prompt_ids) + len(tok_ids) - 1
    routed_arr = [
        [
            [(eid_high if (t + v + k) % 2 == 0 else 1) for k in range(top_k)]
            for v in range(num_layer_visits)
        ]
        for t in range(t_len)
    ]
    routed_b64 = base64.b64encode(encode_npy_bytes_u16(routed_arr)).decode("ascii")

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send(self, code: int, doc: Mapping[str, Any]) -> None:
            raw = (json.dumps(doc, allow_nan=False) + "\n").encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send(200, {"status": "ok", "model_family": "glm5_next"})
                return
            if self.path == "/v1/models":
                with lock:
                    models = [{"id": "GLM-5.3-Flash"}] + [
                        {"id": k} for k in sorted(state["loaded"])
                    ]
                self._send(200, {"object": "list", "data": models})
                return
            self._send(404, {"error": self.path})

        def do_POST(self) -> None:
            n_bytes = int(self.headers.get("Content-Length", "0") or "0")
            payload = json.loads(self.rfile.read(n_bytes).decode("utf-8")) if n_bytes else {}
            if self.path == "/v1/load_lora_adapter":
                with lock:
                    state["loaded"][str(payload["lora_name"])] = str(payload["lora_path"])
                self._send(200, {"status": "loaded"})
                return
            if self.path == "/v1/unload_lora_adapter":
                with lock:
                    state["loaded"].pop(str(payload["lora_name"]), None)
                self._send(200, {"status": "unloaded"})
                return
            if self.path in ("/v1/chat/completions", "/v1/completions"):
                with lock:
                    state["call"] += 1
                    cur_call = state["call"]
                model_name = str(payload.get("model", ""))
                n_choices = int(payload.get("n", 1))
                # Probe calls send max_tokens=16 and n=1; shift logprobs for policy-v000001
                is_probe = n_choices == 1 and int(payload.get("max_tokens", 0)) == 16
                is_step2_rollout = (not is_probe) and (
                    "v000001" in model_name or (rank1_drift_on_step2 and cur_call >= 2)
                )
                shift = -0.35 if (is_probe and "v000001" in model_name) else 0.0

                choices = []
                for idx in range(n_choices):
                    ans = "42" if idx == 0 else "99"
                    # In rank1_drift_on_step2 mode, candidate 1 (handled by rank 1) gets -10.0 LP drift
                    cand_shift = (
                        -10.0 if (rank1_drift_on_step2 and is_step2_rollout and idx == 1) else shift
                    )
                    lps = [
                        {"token": f"t{t}", "logprob": exact_lps[i] + cand_shift}
                        for i, t in enumerate(tok_ids)
                    ]
                    ch: dict[str, Any] = {
                        "index": idx,
                        "token_ids": tok_ids,
                        "prompt_token_ids": prompt_ids,
                        "finish_reason": "stop",
                        "stop_reason": None,
                        "message": {"content": f"plan</think>\n\\boxed{{{ans}}}<|user|>"},
                        "logprobs": {"content": lps},
                    }
                    if payload.get("return_routed_experts"):
                        ch["routed_experts"] = routed_b64
                    choices.append(ch)
                self._send(
                    200,
                    {"id": "cmpl-glm5", "prompt_token_ids": prompt_ids, "choices": choices},
                )
                return
            self._send(404, {"error": self.path})

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, thread, f"http://127.0.0.1:{httpd.server_address[1]}", state


_GLM5_PROCESSOR_CODE = """
class _GlmProc:
    def __init__(self):
        self.chat_template = "{% if enable_thinking %}<think>{% endif %}{% if clear_thinking %}{% endif %}{% if reasoning_effort %}{% endif %}"
        self.tokenizer = SimpleNamespace(eos_token="<|endoftext|>")

    def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=False, reasoning_effort="low", enable_thinking=True, clear_thinking=True, **kw):
        assert tokenize is False
        del clear_thinking, kw
        out = "[gMASK]<sop>"
        for m in messages:
            c = m.get("content", "")
            txt = "".join(str(x.get("text", "")) for x in c) if isinstance(c, list) else str(c)
            out += f"<|{m['role']}|>\\n{txt}"
        if add_generation_prompt:
            out += "<|assistant|>\\n<think>\\n"
        return out

    def __call__(self, text=None, return_tensors=None, **kw):
        del kw
        s = text[0] if isinstance(text, list) else str(text)
        ids = [((ord(ch) % 54) + 4) for ch in s[:24]] or [4]
        if return_tensors == "pt":
            t = torch.tensor([ids], dtype=torch.long)
            return {"input_ids": t, "attention_mask": torch.ones_like(t)}
        return {"input_ids": ids}

    def save_pretrained(self, dst):
        p = Path(dst)
        p.mkdir(parents=True, exist_ok=True)
        (p / "tokenizer_config.json").write_text('{"tokenizer_class":"Mock"}\\n', encoding="utf-8")
"""


def test_e2e_t4_09_split_node_online_grpo_cpu_gloo_uint16_r3_ref_swapper_and_resume(
    tmp_path: Path,
    cpu_gloo_spawn: Callable[..., Any],
) -> None:
    """E2E-T4-09: Split-node Online Dr. GRPO (2-rank Gloo FSDP2, 288E u16 R3, RefAdapterSwapper, KDA, Resume)."""
    from examples.math_verifiable import MATH_CONTROL_PROBES, MathScorer
    from nlop.node_lora import glm5_patches

    model_dir = tmp_path / "glm5_model"
    init_adapter_dir = tmp_path / "init_adapter"
    _cfg, ref_peft = _write_tiny_glm5_with_init_adapter(
        model_dir, init_adapter_dir, num_experts=288
    )

    data_dir = tmp_path / "rl_data"
    write_jsonl_dataset_rows(
        data_dir,
        [{"id": "m0", "split": "train", "prompt": "Solve 6*7", "ground_truth": "42"}],
    )
    curr_path = data_dir / "curriculum.jsonl"
    curr_path.write_text((data_dir / "dataset.jsonl").read_text(encoding="utf-8"), encoding="utf-8")

    out1 = tmp_path / "grpo_stage1"
    out2 = tmp_path / "grpo_stage2"

    vllm_httpd, vllm_th, vllm_url, _vstate = _start_fake_glm5_vllm_rs_server(
        ref_peft, num_experts=288, num_layer_visits=2, top_k=2
    )
    try:
        with running_reward_server_ctx(
            MathScorer({"m0": {"ground_truth": "42"}}), controls=MATH_CONTROL_PROBES
        ) as (_rs, reward_url, _cli):
            # Stage 1: --init-adapter -> --stop-after 1 --sanity-probe (group_size=3 -> 2 waves w/ dummy!)
            script_stage1 = f"""
from pathlib import Path
from types import SimpleNamespace
import torch
from transformers import AutoProcessor, AutoTokenizer
from nlop.node_lora import fsdp_grpo
{_GLM5_PROCESSOR_CODE}

def worker(rank, world_size, mesh):
    proc = _GlmProc()
    AutoProcessor.from_pretrained = staticmethod(lambda *_a, **_kw: proc)
    AutoTokenizer.from_pretrained = staticmethod(lambda *_a, **_kw: proc)
    torch.cuda.reset_peak_memory_stats = lambda _d=None: None
    torch.cuda.max_memory_allocated = lambda _d=None: 0
    torch.cuda.synchronize = lambda _d=None: None
    fsdp_grpo._init_distributed = lambda: (rank, rank, world_size, torch.device("cpu"), mesh, False)

    args = fsdp_grpo.arguments([
        "--model", {str(model_dir)!r},
        "--output-dir", {str(out1)!r},
        "--data-dir", {str(data_dir)!r},
        "--curriculum-jsonl", {str(curr_path)!r},
        "--vllm-url", {vllm_url!r},
        "--vllm-base-model", "GLM-5.3-Flash",
        "--reward-backend", "http",
        "--reward-url", {reward_url!r},
        "--init-adapter", {str(init_adapter_dir)!r},
        "--model-family", "glm5_next",
        "--reasoning-effort", "low",
        "--lora-rank", "4",
        "--steps", "2",
        "--stop-after", "1",
        "--save-every", "1",
        "--batch-tasks", "1",
        "--group-size", "3",
        "--lr", "5e-5",
        "--kl-coef", "0.02",
        "--max-tokens", "32",
        "--max-length", "256",
        "--sanity-probe",
    ])
    summary = fsdp_grpo.experiment(args)
    if rank == 0:
        assert summary["status"] == "checkpointed"
        assert summary["steps_completed"] == 1
        assert summary["optimizer_steps"] == 1
        assert summary["probe_report"]["logprobs_changed"] is True
"""
            res1 = cpu_gloo_spawn(script_stage1, world_size=2, timeout=30.0)
            assert res1.returncode == 0, f"Stage 1 STDOUT:\n{res1.stdout}\nSTDERR:\n{res1.stderr}"

            # Stage 2: --resume from step-000001 to step 2
            ckpt1 = out1 / "checkpoints" / "step-000001"
            script_stage2 = f"""
from pathlib import Path
from types import SimpleNamespace
import torch
from transformers import AutoProcessor, AutoTokenizer
from nlop.node_lora import fsdp_grpo
{_GLM5_PROCESSOR_CODE}

def worker(rank, world_size, mesh):
    proc = _GlmProc()
    AutoProcessor.from_pretrained = staticmethod(lambda *_a, **_kw: proc)
    AutoTokenizer.from_pretrained = staticmethod(lambda *_a, **_kw: proc)
    torch.cuda.reset_peak_memory_stats = lambda _d=None: None
    torch.cuda.max_memory_allocated = lambda _d=None: 0
    torch.cuda.synchronize = lambda _d=None: None
    fsdp_grpo._init_distributed = lambda: (rank, rank, world_size, torch.device("cpu"), mesh, False)

    args = fsdp_grpo.arguments([
        "--model", {str(model_dir)!r},
        "--output-dir", {str(out2)!r},
        "--data-dir", {str(data_dir)!r},
        "--curriculum-jsonl", {str(curr_path)!r},
        "--vllm-url", {vllm_url!r},
        "--vllm-base-model", "GLM-5.3-Flash",
        "--reward-backend", "http",
        "--reward-url", {reward_url!r},
        "--resume", {str(ckpt1)!r},
        "--model-family", "glm5_next",
        "--reasoning-effort", "low",
        "--lora-rank", "4",
        "--steps", "2",
        "--save-every", "1",
        "--batch-tasks", "1",
        "--group-size", "3",
        "--lr", "5e-5",
        "--kl-coef", "0.02",
        "--max-tokens", "32",
        "--max-length", "256",
    ])
    summary = fsdp_grpo.experiment(args)
    if rank == 0:
        assert summary["status"] == "passed"
        assert summary["steps_completed"] == 2
        assert summary["optimizer_steps"] == 2
        assert summary["policy_version"] == 2
"""
            res2 = cpu_gloo_spawn(script_stage2, world_size=2, timeout=30.0)
            assert res2.returncode == 0, f"Stage 2 STDOUT:\n{res2.stdout}\nSTDERR:\n{res2.stderr}"
    finally:
        vllm_httpd.shutdown()
        vllm_httpd.server_close()
        vllm_th.join(timeout=2.0)

    cfg1 = json.loads((out1 / "config.json").read_text(encoding="utf-8"))
    assert cfg1["kda_patched"] is True
    assert cfg1["r3_router_count"] == 1
    assert cfg1["ref_swapper_mib_per_rank"] >= 0.0

    summary2 = json.loads((out2 / "grpo_summary.json").read_text(encoding="utf-8"))
    assert summary2["status"] == "passed"
    assert summary2["steps_completed"] == 2
    assert summary2["optimizer_steps"] == 2
    assert summary2["policy_version"] == 2
    assert "matched" in summary2["mean_metrics"]

    metrics_lines = [
        json.loads(line)
        for line in (out2 / "grpo_metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(metrics_lines) == 1 and metrics_lines[0]["step"] == 2
    assert metrics_lines[0]["kl_ref_k3"] >= 0.0
    ver = glm5_patches.verify_glm5_vllm_adapter(
        out2 / "adapter-vllm", expected_hf_dir=out2 / "adapter"
    )
    assert ver["verified"] is True


# ---------------------------------------------------------------------------
# E2E-T4-10: Split-Node Collective Fault Recovery & Single-Rank Barrier Stress
# ---------------------------------------------------------------------------


def test_e2e_t4_10_split_node_collective_fault_recovery_and_single_rank_barrier(
    tmp_path: Path,
    cpu_gloo_spawn: Callable[..., Any],
) -> None:
    """E2E-T4-10: Step-2 rank-1-only k3_kl > max_k3_kl aborts BOTH Gloo ranks <5s before optimizer.step()."""
    from examples.math_verifiable import MATH_CONTROL_PROBES, MathScorer
    from nlop.node_lora import fsdp_loader

    model_dir = tmp_path / "glm5_model"
    init_adapter_dir = tmp_path / "init_adapter"
    _cfg, ref_peft = _write_tiny_glm5_with_init_adapter(
        model_dir, init_adapter_dir, num_experts=288
    )

    data_dir = tmp_path / "rl_data"
    write_jsonl_dataset_rows(
        data_dir,
        [{"id": "m0", "split": "train", "prompt": "Solve 6*7", "ground_truth": "42"}],
    )
    out_dir = tmp_path / "grpo_fault_out"
    rank_reports = tmp_path / "rank_reports"
    rank_reports.mkdir()

    vllm_httpd, vllm_th, vllm_url, _vstate = _start_fake_glm5_vllm_rs_server(
        ref_peft,
        num_experts=288,
        num_layer_visits=2,
        top_k=2,
        rank1_drift_on_step2=True,
    )
    try:
        with running_reward_server_ctx(
            MathScorer({"m0": {"ground_truth": "42"}}), controls=MATH_CONTROL_PROBES
        ) as (_rs, reward_url, _cli):
            script = f"""
import json, time
from pathlib import Path
from types import SimpleNamespace
import torch
from transformers import AutoProcessor, AutoTokenizer
from nlop.node_lora import fsdp_grpo
{_GLM5_PROCESSOR_CODE}

def worker(rank, world_size, mesh):
    proc = _GlmProc()
    AutoProcessor.from_pretrained = staticmethod(lambda *_a, **_kw: proc)
    AutoTokenizer.from_pretrained = staticmethod(lambda *_a, **_kw: proc)
    torch.cuda.reset_peak_memory_stats = lambda _d=None: None
    torch.cuda.max_memory_allocated = lambda _d=None: 0
    torch.cuda.synchronize = lambda _d=None: None
    fsdp_grpo._init_distributed = lambda: (rank, rank, world_size, torch.device("cpu"), mesh, False)

    step2_t0 = {{"t": None}}
    orig_barrier = fsdp_grpo.collective_fail_closed_barrier

    def _timed_barrier(**kw):
        if kw.get("local_parity_failed") or any(
            getattr(a, "get", lambda _k: None) for a in ()
        ):
            pass
        if step2_t0["t"] is None:
            # 1st call is step 1 (clean); record time right when step 2 enters barrier
            step2_t0["t"] = time.monotonic()
        else:
            step2_t0["t2"] = time.monotonic()
        return orig_barrier(**kw)

    fsdp_grpo.collective_fail_closed_barrier = _timed_barrier

    args = fsdp_grpo.arguments([
        "--model", {str(model_dir)!r},
        "--output-dir", {str(out_dir)!r},
        "--data-dir", {str(data_dir)!r},
        "--vllm-url", {vllm_url!r},
        "--vllm-base-model", "GLM-5.3-Flash",
        "--reward-backend", "http",
        "--reward-url", {reward_url!r},
        "--init-adapter", {str(init_adapter_dir)!r},
        "--model-family", "glm5_next",
        "--reasoning-effort", "low",
        "--lora-rank", "4",
        "--steps", "2",
        "--save-every", "1",
        "--batch-tasks", "1",
        "--group-size", "2",
        "--max-k3-kl", "0.1",
        "--parity-gate", "fail",
        "--lr", "5e-5",
        "--max-tokens", "32",
        "--max-length", "256",
    ])
    caught = None
    t_abort = None
    try:
        fsdp_grpo.experiment(args)
    except RuntimeError as exc:
        caught = str(exc)
        t_abort = time.monotonic()

    assert caught is not None and "Collective fail-closed barrier triggered at step 2" in caught, (
        f"Rank {{rank}} unexpected result: {{caught!r}}"
    )
    prop_s = t_abort - step2_t0["t2"]
    assert prop_s < 5.0, f"Rank {{rank}} post-barrier fault propagation took {{prop_s:.2f}}s >= 5s"
    (Path({str(rank_reports)!r}) / f"rank_{{rank}}.json").write_text(
        json.dumps({{"rank": rank, "prop_s": prop_s, "error": caught}}),
        encoding="utf-8",
    )
"""
            res = cpu_gloo_spawn(script, world_size=2, timeout=30.0)
            assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    finally:
        vllm_httpd.shutdown()
        vllm_httpd.server_close()
        vllm_th.join(timeout=2.0)

    # Both ranks aborted simultaneously < 5s, step-1 checkpoint intact, optimizer_steps unchanged
    for rank in (0, 1):
        rep = json.loads((rank_reports / f"rank_{rank}.json").read_text(encoding="utf-8"))
        assert rep["prop_s"] < 5.0

    ckpt1 = out_dir / "checkpoints" / "step-000001"
    meta1 = fsdp_loader.inspect_fsdp_grpo_checkpoint(ckpt1)
    assert meta1["state"]["global_step"] == 1
    assert meta1["state"]["optimizer_steps"] == 1
    assert not (out_dir / "checkpoints" / "step-000002").exists()
    failure_doc = json.loads((out_dir / "failure.json").read_text(encoding="utf-8"))
    assert failure_doc["status"] == "failed"
    assert "Collective fail-closed barrier triggered at step 2" in failure_doc["error"]
