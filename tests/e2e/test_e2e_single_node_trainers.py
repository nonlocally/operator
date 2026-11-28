"""Offline CPU E2E tests for F9 (Single-node 1-2 GPU sft_lora, rl_lora, and vllm_train trainers)."""

from __future__ import annotations

import copy
import json
import threading
import types
from http.server import HTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import PretrainedConfig

import nlop.data as nlop_data
import nlop.rl_lora.train as rl_train
import nlop.rl_lora.vllm_train as vllm_train
import nlop.sft_lora.train as sft_train
from nlop.rewards import (
    ControlProbe,
    RewardCandidateResult,
    RewardMeasurementFault,
    RewardServer,
    RewardSourceError,
)
from nlop.rl_lora.checkpoint import CheckpointError, inspect_checkpoint
from nlop.rl_lora.vllm_worker import VLLMGRPOEngine, make_handler
from tests.e2e.conftest import (
    FakeChatProcessor,
    build_tiny_moe_bundle,
    running_reward_server_ctx,
    write_jsonl_dataset_rows,
)

PIN_REV = "0123456789abcdef0123456789abcdef01234567"
EVAL_SHA = "f" * 64


# ---------------------------------------------------------------------------
# Local CPU Trainer Mock Harness (file-scoped)
# ---------------------------------------------------------------------------


def _mock_cuda_single_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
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
    monkeypatch.setattr(rl_train, "cuda_batch", lambda batch, device="cuda:0": dict(batch))
    monkeypatch.setattr(vllm_train, "cuda_batch", lambda batch, device="cuda:0": dict(batch))
    import peft.peft_model as peft_pm
    import peft.utils.other as peft_other
    import peft.utils.save_and_load as peft_sal

    monkeypatch.setattr(peft_sal, "infer_device", lambda: "cpu")
    monkeypatch.setattr(peft_pm, "infer_device", lambda: "cpu")
    monkeypatch.setattr(peft_other, "infer_device", lambda: "cpu")


def _prepare_trainer_bundle(
    model_dir: Path,
    *,
    num_hidden_layers: int = 2,
    num_experts: int = 16,
    top_k: int = 2,
    vocab_size: int = 64,
    seed: int = 17,
) -> dict[str, Any]:
    bundle = build_tiny_moe_bundle(
        num_experts=num_experts,
        top_k=top_k,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=num_hidden_layers,
        vocab_size=vocab_size,
        num_passes=1,
        core_start=0,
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
            "core_start": 0,
            "core_end": num_hidden_layers,
            "num_passes": 1,
            "max_position_embeddings": 1024,
            "use_cache": False,
        }
    )
    base_model.config = PretrainedConfig(**cfg_ns)
    bundle["config"] = base_model.config
    base_model.generation_config = SimpleNamespace(bos_token_id=1, eos_token_id=2, pad_token_id=0)

    # Update config.json on disk so load_config_json sees looped layout bounds cleanly
    cfg_path = model_dir / "config.json"
    cfg_doc = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_doc.update(
        {
            "core_start": 0,
            "core_end": num_hidden_layers,
            "num_passes": 1,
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
        gen_idx = getattr(self, "_nlop_gen_idx", 0)
        self._nlop_gen_idx = gen_idx + 1
        tok_base = 10 + (gen_idx % 8) * 3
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
                next_tok = eos_id if idx == steps - 1 else (tok_base + idx)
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
            out: list[str] = []
            rows = sequences.tolist() if hasattr(sequences, "tolist") else sequences
            for seq in rows:
                out.append(
                    "<|message_model|><|content_thinking|>ok<|end_message|>"
                    "<|message_model|><|content_text|>def f(x):\n    return x + 1<|end_message|>"
                    "<|content_model_end_sampling|>"
                )
                del seq
            return out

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
    *,
    fresh_base_factory: Any | None = None,
    call_counter: dict[str, int] | None = None,
) -> None:
    import transformers

    def _from_pretrained_cfg(*_args: Any, **_kwargs: Any) -> Any:
        return copy.deepcopy(bundle["config"])

    def _from_pretrained_model(*_args: Any, **_kwargs: Any) -> Any:
        if call_counter is not None:
            call_counter["model_loads"] = call_counter.get("model_loads", 0) + 1
        if fresh_base_factory is not None:
            return fresh_base_factory()
        # Return a deep copy so multiple runs in one test start from identical base weights
        return copy.deepcopy(bundle["base_model"])

    def _from_pretrained_tok(*_args: Any, **_kwargs: Any) -> Any:
        return bundle["processor"]

    monkeypatch.setattr(
        transformers.AutoConfig, "from_pretrained", staticmethod(_from_pretrained_cfg)
    )
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM, "from_pretrained", staticmethod(_from_pretrained_model)
    )
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", staticmethod(_from_pretrained_tok)
    )
    monkeypatch.setattr(
        transformers.AutoProcessor, "from_pretrained", staticmethod(_from_pretrained_tok)
    )
    monkeypatch.setattr(
        transformers,
        "GenerationConfig",
        lambda **kw: SimpleNamespace(**kw),
    )


# ---------------------------------------------------------------------------
# F9 Tier 1: Single-Node 1-2 GPU Trainers (E2E-F9-T1-01 .. 05)
# ---------------------------------------------------------------------------


def test_e2e_f9_t1_01_sft_completion_only_ce_equivalence_and_reload_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """E2E-F9-T1-01: completion_only_ce_loss matches full masked CE + grads & SFT reload parity."""
    bundle = _prepare_trainer_bundle(tmp_path / "model", seed=31)
    # Part A: direct completion_only_ce_loss equivalence & grad parity
    from peft import LoraConfig, get_peft_model

    peft_m = get_peft_model(
        copy.deepcopy(bundle["base_model"]),
        LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0.0,
            target_modules=[
                "q_proj.linear",
                "k_proj.linear",
                "v_proj.linear",
                "o_proj.linear",
                "o_proj.gate_proj",
            ],
            task_type="CAUSAL_LM",
        ),
    )
    assert sft_train.model_supports_logits_to_keep(peft_m) is True
    peft_m.eval()

    input_ids = torch.tensor([[4, 5, 6, 7, 10, 11, 12, 2]], dtype=torch.long)
    labels = torch.tensor([[-100, -100, -100, -100, 10, 11, 12, 2]], dtype=torch.long)
    batch = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids), "labels": labels}

    loss_ltk = sft_train.completion_only_ce_loss(peft_m, batch, prompt_tokens=4)
    loss_ltk.backward()
    grads_ltk = {
        n: p.grad.detach().clone() for n, p in peft_m.named_parameters() if p.grad is not None
    }
    peft_m.zero_grad(set_to_none=True)

    full_logits = peft_m(input_ids=input_ids, attention_mask=batch["attention_mask"]).logits
    loss_full = F.cross_entropy(
        full_logits[:, :-1, :].reshape(-1, full_logits.shape[-1]).float(),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )
    loss_full.backward()
    grads_full = {
        n: p.grad.detach().clone() for n, p in peft_m.named_parameters() if p.grad is not None
    }

    assert abs(float(loss_ltk.item()) - float(loss_full.item())) <= 1e-5
    assert set(grads_ltk) == set(grads_full) and grads_ltk
    for name in grads_ltk:
        assert torch.allclose(grads_ltk[name], grads_full[name], atol=1e-5, rtol=1e-5)

    # Part B: end-to-end sft_lora.train.experiment reload parity on CPU
    data_dir = tmp_path / "data"
    write_jsonl_dataset_rows(
        data_dir,
        [
            {
                "id": "tr1",
                "split": "train",
                "prompt": "Write add(x)",
                "target": "def add(x): return x + 1",
            },
            {
                "id": "tr2",
                "split": "train",
                "prompt": "Write mul(x)",
                "target": "def mul(x): return x * 2",
            },
            {
                "id": "ev1",
                "split": "eval",
                "prompt": "Write sub(x)",
                "target": "def sub(x): return x - 1",
            },
        ],
    )
    _mock_cuda_single_gpu(monkeypatch)
    _patch_transformers_loader(monkeypatch, bundle)

    out_dir = tmp_path / "sft_out"
    args = sft_train.arguments(
        [
            "--model",
            str(tmp_path / "model"),
            "--revision",
            PIN_REV,
            "--data-dir",
            str(data_dir),
            "--run-name",
            "e2e-sft-parity",
            "--output-dir",
            str(out_dir),
            "--steps",
            "2",
            "--model-family",
            "inkling2_loop",
            "--lora-rank",
            "4",
            "--completion-only-logits",
            "on",
            "--no-gradient-checkpointing",
        ]
    )
    metrics = sft_train.experiment(args)
    assert metrics["status"] == "passed"
    assert metrics["completion_only_logits_active"] is True
    assert metrics["adapter_reload_logits_match"] is True
    assert metrics["adapter_reload_logits_max_absolute_error"] <= 1e-5
    assert (out_dir / "adapter" / "adapter_model.safetensors").is_file()


def test_e2e_f9_t1_02_sft_init_adapter_warm_start_vs_fresh_lora(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """E2E-F9-T1-02: SFT --init-adapter warm-start records distinct resume_kind and loads run-1 weights."""
    bundle = _prepare_trainer_bundle(tmp_path / "model", seed=37)
    data_dir = tmp_path / "data"
    write_jsonl_dataset_rows(
        data_dir,
        [
            {
                "id": "tr1",
                "split": "train",
                "prompt": "Write inc(x)",
                "target": "def inc(x): return x + 1",
            },
            {
                "id": "ev1",
                "split": "eval",
                "prompt": "Write dec(x)",
                "target": "def dec(x): return x - 1",
            },
        ],
    )
    _mock_cuda_single_gpu(monkeypatch)
    _patch_transformers_loader(monkeypatch, bundle)

    out1 = tmp_path / "run1"
    args1 = sft_train.arguments(
        [
            "--model",
            str(tmp_path / "model"),
            "--revision",
            PIN_REV,
            "--data-dir",
            str(data_dir),
            "--run-name",
            "sft-run1",
            "--output-dir",
            str(out1),
            "--steps",
            "2",
            "--model-family",
            "inkling2_loop",
            "--lora-rank",
            "4",
            "--completion-only-logits",
            "on",
            "--no-gradient-checkpointing",
        ]
    )
    m1 = sft_train.experiment(args1)
    assert m1["resume_kind"] == "fresh-lora"
    run1_cfg = json.loads((out1 / "config.json").read_text(encoding="utf-8"))
    assert run1_cfg["resume_kind"] == "fresh-lora"
    run1_weights = load_file(str(out1 / "adapter" / "adapter_model.safetensors"))

    # Capture initial weights seen at step 1 start in run 2 via PeftModel.from_pretrained
    out2 = tmp_path / "run2"
    args2 = sft_train.arguments(
        [
            "--model",
            str(tmp_path / "model"),
            "--revision",
            PIN_REV,
            "--data-dir",
            str(data_dir),
            "--run-name",
            "sft-run2",
            "--output-dir",
            str(out2),
            "--steps",
            "1",
            "--lr",
            "1e-4",
            "--init-adapter",
            str(out1 / "adapter"),
            "--model-family",
            "inkling2_loop",
            "--lora-rank",
            "4",
            "--completion-only-logits",
            "on",
            "--no-gradient-checkpointing",
        ]
    )
    m2 = sft_train.experiment(args2)
    run2_cfg = json.loads((out2 / "config.json").read_text(encoding="utf-8"))
    assert run2_cfg["resume_kind"] == "adapter-warm-start; fresh optimizer/RNG/dataloader"
    assert m2["resume_kind"] == "adapter-warm-start; fresh optimizer/RNG/dataloader"
    assert m2["init_adapter"] == str(out1 / "adapter")
    # Run 2 started from run1 weights and moved further (eval_before of run2 == eval_after of run1)
    assert m2["eval_before"]["loss"] == pytest.approx(m1["eval_after"]["loss"], rel=1e-5, abs=1e-5)
    run2_weights = load_file(str(out2 / "adapter" / "adapter_model.safetensors"))
    assert any(not torch.equal(run1_weights[k], run2_weights[k]) for k in run1_weights)


def test_e2e_f9_t1_03_sync_grpo_full_group_update_r3_parity_spool_ckpt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """E2E-F9-T1-03: 1-GPU sync GRPO (rl_lora.train) with R3, parity gate, spool reward, & ckpt."""
    bundle = _prepare_trainer_bundle(tmp_path / "model", seed=41)
    data_dir = tmp_path / "data"
    write_jsonl_dataset_rows(
        data_dir,
        [
            {"id": "p1", "split": "train", "prompt": "Task one prompt"},
            {"id": "v1", "split": "validation", "prompt": "Validation prompt"},
        ],
    )
    spool_dir = tmp_path / "spool"
    spool_dir.mkdir()

    def _spool_scorer(cands: list[Any]) -> list[RewardCandidateResult]:
        out: list[RewardCandidateResult] = []
        cand_idx = 0
        for c in cands:
            if c.candidate_id.startswith("__control__"):
                out.append(
                    RewardCandidateResult(candidate_id=c.candidate_id, reward=1.0, passed=True)
                )
            else:
                out.append(
                    RewardCandidateResult(
                        candidate_id=c.candidate_id,
                        reward=float(cand_idx % 2),
                        passed=bool(cand_idx % 2),
                    )
                )
                cand_idx += 1
        return out

    probe = ControlProbe(
        name="pos",
        completion="ok",
        expect_passed=True,
        exact_reward=1.0,
    )
    srv = RewardServer(SimpleNamespace(score_batch=_spool_scorer), controls=[probe], batch=True)
    stop_evt = threading.Event()
    srv_thread = threading.Thread(
        target=lambda: srv.serve_spool(
            spool_dir, poll_interval=0.02, timeout=15.0, stop_when=stop_evt.is_set
        ),
        daemon=True,
    )
    srv_thread.start()

    _mock_cuda_single_gpu(monkeypatch)
    _patch_transformers_loader(monkeypatch, bundle)

    out_dir = tmp_path / "rl_out"
    try:
        args = rl_train.arguments(
            [
                "--model",
                str(tmp_path / "model"),
                "--revision",
                PIN_REV,
                "--run-name",
                "e2e-sync-grpo",
                "--output-dir",
                str(out_dir),
                "--data-dir",
                str(data_dir),
                "--steps",
                "1",
                "--group-size",
                "4",
                "--precision",
                "fp32",
                "--lora-rank",
                "4",
                "--r3",
                "on",
                "--reward-backend",
                "spool",
                "--spool-dir",
                str(spool_dir),
                "--max-new-tokens",
                "8",
                "--max-length",
                "256",
            ]
        )
        res = rl_train.experiment(args)
    finally:
        stop_evt.set()
        (spool_dir / "exit.json").write_text('{"exit": true}\n', encoding="utf-8")
        srv_thread.join(timeout=3.0)

    assert res["status"] == "passed"
    assert res["r3_enabled"] is True
    assert res["r3_router_count"] == 2
    assert res["optimizer_steps"] == 1
    assert res["policy_version"] == 1

    rollout = json.loads((out_dir / "rollouts" / "step-000001.json").read_text(encoding="utf-8"))
    assert len(rollout["candidates"]) == 4
    assert all(c["parity"]["passed"] is True for c in rollout["candidates"])
    assert (out_dir / "validation-probe.json").is_file()
    ckpt_meta = inspect_checkpoint(out_dir / "checkpoints" / "step-000001")
    assert ckpt_meta["state"]["step"] == 1


def _start_fake_worker_for_bundle(
    model_dir: Path,
    bundle: dict[str, Any],
    *,
    temperature: float = 1.0,
    group_size: int = 2,
    include_truncated_task_idx: int | None = None,
    seed_offset: float = 0.0,
) -> tuple[HTTPServer, threading.Thread, str]:
    """Start real VLLMGRPOEngine HTTPServer using tiny model logprobs for exact parity."""
    import numpy as np

    class _EngineFakeLLM:
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, inputs: list[dict[str, Any]], sp: Any, **kwargs: Any) -> list[Any]:
            self.calls += 1
            del kwargs
            n = int(sp["n"])
            outs = []
            for t_idx, inp in enumerate(inputs):
                prompt_ids = bundle["processor"](inp["prompt"])["input_ids"]
                tok_ids = [10, 11, 12]
                t_len = len(prompt_ids) + len(tok_ids) - 1
                routed = np.zeros((t_len, 2, 2), dtype=np.uint8)
                routed[:, :, 1] = 1
                cands = []
                with torch.no_grad():
                    seq = torch.tensor([prompt_ids + tok_ids[:-1]], dtype=torch.long)
                    logits = bundle["base_model"](seq).logits[0, -len(tok_ids) :, :]
                    lps_vec = (logits.float() / float(temperature)).log_softmax(-1)
                    exact_lps = [float(lps_vec[i, tok].item()) for i, tok in enumerate(tok_ids)]

                for c_idx in range(n):
                    is_trunc = (
                        include_truncated_task_idx is not None
                        and t_idx == include_truncated_task_idx
                        and c_idx == n - 1
                    )
                    if is_trunc:
                        text = "<|message_model|><|content_thinking|>partial reasoning unclosed"
                        fin = "length"
                    else:
                        ans = "42" if (t_idx == 1 or c_idx == 0) else "99"
                        text = (
                            "<|message_model|><|content_thinking|>done<|end_message|>"
                            f"<|message_model|><|content_text|>{ans}<|end_message|>"
                            "<|content_model_end_sampling|>"
                        )
                        fin = "stop"
                    lps = [
                        {tok: SimpleNamespace(logprob=exact_lps[i] + seed_offset)}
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


def test_e2e_f9_t1_04_vllm_train_dr_grpo_tis_r3_kl_and_generic_rewards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """E2E-F9-T1-04: 2-GPU Online Dr. GRPO step with TIS (T=0.8), R3, T=1.0 KL on 0-var & trunc."""
    model_dir = tmp_path / "model"
    bundle = _prepare_trainer_bundle(model_dir, seed=43)
    data_dir = tmp_path / "data"
    write_jsonl_dataset_rows(
        data_dir,
        [
            {"id": "t_var", "split": "train", "prompt": "Task nonzero variance"},
            {"id": "t_zero", "split": "train", "prompt": "Task zero variance"},
            {"id": "t_trunc", "split": "train", "prompt": "Task with truncation"},
        ],
    )
    # Deterministic curriculum order [0, 1, 2]
    curr_path = data_dir / "curriculum.jsonl"
    curr_path.write_text((data_dir / "dataset.jsonl").read_text(encoding="utf-8"), encoding="utf-8")

    scored_completions: list[str] = []

    def _scorer(cands: list[Any]) -> list[RewardCandidateResult]:
        out = []
        for c in cands:
            if not c.candidate_id.startswith("__control__"):
                scored_completions.append(c.completion)
            ok = c.completion.strip() == "42"
            out.append(
                RewardCandidateResult(
                    candidate_id=c.candidate_id,
                    reward=(1.0 if ok else 0.0),
                    passed=ok,
                    metrics={"accuracy": 1.0 if ok else 0.0, "custom_score": 0.75},
                )
            )
        return out

    controls = [
        ControlProbe(name="pos_42", completion="42", expect_passed=True, exact_reward=1.0),
        ControlProbe(name="neg_0", completion="0", expect_passed=False, exact_reward=0.0),
    ]

    _mock_cuda_single_gpu(monkeypatch)
    _patch_transformers_loader(monkeypatch, bundle)
    worker_srv, worker_thread, vllm_url = _start_fake_worker_for_bundle(
        model_dir, bundle, temperature=0.8, group_size=2, include_truncated_task_idx=2
    )

    out_dir = tmp_path / "vllm_grpo_out"
    try:
        with running_reward_server_ctx(
            SimpleNamespace(score_batch=_scorer), controls=controls, batch=True
        ) as (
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
                    "1",
                    "--batch-tasks",
                    "3",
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
            )
            summary = vllm_train.experiment(args)
    finally:
        worker_srv.shutdown()
        worker_srv.server_close()
        worker_thread.join(timeout=2.0)

    assert summary["status"] == "passed"
    assert summary["ref_mode"] == "disable_adapter"
    assert summary["r3_mode"] == "replay"
    assert summary["policy_version"] == 1
    assert "accuracy" in summary["mean_metrics"]
    assert summary["mean_metrics"]["custom_score"] == pytest.approx(0.75)
    # Truncated candidate (task 2, cand 1) must NOT be sent to RewardServer
    assert len(scored_completions) == 5
    assert "partial reasoning" not in " ".join(scored_completions)

    step_rec = json.loads(
        (out_dir / "grpo_metrics.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert step_rec["batch_denom"] == 6
    assert step_rec["truncated"] == 1
    assert step_rec["valid_groups"] == 3
    assert step_rec["nonzero_var_groups"] == 2
    assert step_rec["parity_passed"] is True
    assert step_rec["kl_ref_k3"] >= 0.0

    # Verify T=0.8 TIS vs T=1.0 KL in completion_logprobs_fast directly
    prompt_batch = {"batch": bundle["processor"]("Task nonzero variance", return_tensors="pt")}
    lp_temp, lp_t1 = vllm_train.completion_logprobs_fast(
        bundle["base_model"], prompt_batch, [10, 11, 12], temperature=0.8
    )
    assert not torch.allclose(lp_temp, lp_t1)


def test_e2e_f9_t1_05_vllm_train_stop_after_and_resume_equivalence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """E2E-F9-T1-05: Uninterrupted 2-step Online Dr. GRPO matches --stop-after 1 + --resume."""
    model_dir = tmp_path / "model"
    bundle = _prepare_trainer_bundle(model_dir, seed=53)
    data_dir = tmp_path / "data"
    write_jsonl_dataset_rows(
        data_dir,
        [
            {"id": "t0", "split": "train", "prompt": "Prompt zero"},
            {"id": "t1", "split": "train", "prompt": "Prompt one"},
        ],
    )
    curr_path = data_dir / "curriculum.jsonl"
    curr_path.write_text((data_dir / "dataset.jsonl").read_text(encoding="utf-8"), encoding="utf-8")

    def _scorer(cands: list[Any]) -> list[RewardCandidateResult]:
        return [
            RewardCandidateResult(
                candidate_id=c.candidate_id,
                reward=(1.0 if c.completion.strip() == "42" else 0.0),
                passed=(c.completion.strip() == "42"),
            )
            for c in cands
        ]

    controls = [ControlProbe(name="pos_42", completion="42", expect_passed=True, exact_reward=1.0)]

    _mock_cuda_single_gpu(monkeypatch)
    _patch_transformers_loader(monkeypatch, bundle)

    def _common_argv(out: Path) -> list[str]:
        return [
            "--model",
            str(model_dir),
            "--revision",
            PIN_REV,
            "--output-dir",
            str(out),
            "--data-dir",
            str(data_dir),
            "--curriculum-jsonl",
            str(curr_path),
            "--reward-backend",
            "http",
            "--steps",
            "2",
            "--batch-tasks",
            "1",
            "--group-size",
            "2",
            "--temperature",
            "1.0",
            "--lr",
            "1e-4",
            "--warmup-steps",
            "1",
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
            "77",
            "--model-family",
            "inkling2_loop",
            "--no-gradient-checkpointing",
        ]

    with running_reward_server_ctx(
        SimpleNamespace(score_batch=_scorer), controls=controls, batch=True
    ) as (
        _rs,
        reward_url,
        _cli,
    ):
        # Run A: uninterrupted 0 -> 2
        w_a, th_a, url_a = _start_fake_worker_for_bundle(
            model_dir, bundle, temperature=1.0, group_size=2
        )
        out_unint = tmp_path / "uninterrupted"
        try:
            sum_a = vllm_train.experiment(
                vllm_train.arguments(
                    _common_argv(out_unint) + ["--vllm-url", url_a, "--reward-url", reward_url]
                )
            )
        finally:
            w_a.shutdown()
            w_a.server_close()
            th_a.join(timeout=2.0)

        # Run B Stage 1: --stop-after 1
        w_b1, th_b1, url_b1 = _start_fake_worker_for_bundle(
            model_dir, bundle, temperature=1.0, group_size=2
        )
        out_b1 = tmp_path / "stage1"
        try:
            sum_b1 = vllm_train.experiment(
                vllm_train.arguments(
                    _common_argv(out_b1)
                    + ["--stop-after", "1", "--vllm-url", url_b1, "--reward-url", reward_url]
                )
            )
        finally:
            w_b1.shutdown()
            w_b1.server_close()
            th_b1.join(timeout=2.0)

        assert sum_b1["status"] == "checkpointed"
        assert sum_b1["global_step"] == 1

        # Run B Stage 2: --resume from stage1/checkpoints/step-000001
        w_b2, th_b2, url_b2 = _start_fake_worker_for_bundle(
            model_dir, bundle, temperature=1.0, group_size=2
        )
        out_b2 = tmp_path / "stage2"
        try:
            sum_b2 = vllm_train.experiment(
                vllm_train.arguments(
                    _common_argv(out_b2)
                    + [
                        "--resume",
                        str(out_b1 / "checkpoints" / "step-000001"),
                        "--vllm-url",
                        url_b2,
                        "--reward-url",
                        reward_url,
                    ]
                )
            )
        finally:
            w_b2.shutdown()
            w_b2.server_close()
            th_b2.join(timeout=2.0)

    assert sum_a["status"] == "passed"
    assert sum_b2["status"] == "passed"
    assert sum_b2["policy_version"] == sum_a["policy_version"] == 2
    assert sum_b2["optimizer_steps"] == sum_a["optimizer_steps"] == 2

    rec_a2 = json.loads(
        (out_unint / "grpo_metrics.jsonl").read_text(encoding="utf-8").splitlines()[-1]
    )
    rec_b2 = json.loads(
        (out_b2 / "grpo_metrics.jsonl").read_text(encoding="utf-8").splitlines()[-1]
    )
    assert rec_b2["lr"] == pytest.approx(rec_a2["lr"])

    w_unint = load_file(str(out_unint / "adapter" / "adapter_model.safetensors"))
    w_resumed = load_file(str(out_b2 / "adapter" / "adapter_model.safetensors"))
    assert set(w_unint) == set(w_resumed)
    for k in w_unint:
        assert torch.allclose(w_unint[k], w_resumed[k], atol=1e-6, rtol=1e-6)


# ---------------------------------------------------------------------------
# F9 Tier 2: Boundary & Negative Testing (E2E-F9-T2-01 .. 05)
# ---------------------------------------------------------------------------


def test_e2e_f9_t2_01_sft_prompt_mask_violation_and_reload_parity_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """E2E-F9-T2-01: Unmasked prompt label & corrupted adapter reload parity both fail closed."""
    bundle = _prepare_trainer_bundle(tmp_path / "model", seed=61)
    # (a) Prompt mask violation
    bad_batch = {
        "input_ids": torch.tensor([[4, 5, 6, 7, 10, 11]], dtype=torch.long),
        "attention_mask": torch.ones((1, 6), dtype=torch.long),
        "labels": torch.tensor([[5, -100, -100, -100, 10, 11]], dtype=torch.long),
    }
    with pytest.raises(ValueError, match="-100"):
        sft_train.completion_only_ce_loss(bundle["base_model"], bad_batch, prompt_tokens=4)

    # (b) Corrupt saved adapter_model.safetensors before PeftModel.from_pretrained reload check
    data_dir = tmp_path / "data"
    write_jsonl_dataset_rows(
        data_dir,
        [
            {"id": "tr1", "split": "train", "prompt": "Write f(x)", "target": "def f(x): return x"},
            {"id": "ev1", "split": "eval", "prompt": "Write g(x)", "target": "def g(x): return x"},
        ],
    )
    _mock_cuda_single_gpu(monkeypatch)
    _patch_transformers_loader(monkeypatch, bundle)

    from peft import PeftModel

    orig_from_pretrained = PeftModel.from_pretrained

    def _corrupting_from_pretrained(base: Any, model_id: Any, *args: Any, **kwargs: Any) -> Any:
        if not kwargs.get("is_trainable", True):
            st_path = Path(model_id) / "adapter_model.safetensors"
            tensors = load_file(str(st_path))
            corrupted = {k: v + 0.5 for k, v in tensors.items()}
            save_file(corrupted, str(st_path))
        return orig_from_pretrained(base, model_id, *args, **kwargs)

    monkeypatch.setattr(PeftModel, "from_pretrained", staticmethod(_corrupting_from_pretrained))

    args = sft_train.arguments(
        [
            "--model",
            str(tmp_path / "model"),
            "--revision",
            PIN_REV,
            "--data-dir",
            str(data_dir),
            "--run-name",
            "sft-corrupt-reload",
            "--output-dir",
            str(tmp_path / "out"),
            "--steps",
            "1",
            "--model-family",
            "inkling2_loop",
            "--lora-rank",
            "4",
            "--completion-only-logits",
            "on",
            "--no-gradient-checkpointing",
        ]
    )
    with pytest.raises(RuntimeError, match="mismatch"):
        sft_train.experiment(args)


def test_e2e_f9_t2_02_dataset_leakage_split_rejection_and_no_truncation(
    tmp_path: Path,
) -> None:
    """E2E-F9-T2-02: Cross-split leakage, test/heldout split, over-budget, and RL target rejected."""
    bundle = _prepare_trainer_bundle(tmp_path / "model", seed=67)

    # (a) Same (prompt, image) in train and eval
    d_leak = tmp_path / "d_leak"
    d_leak.mkdir()
    (d_leak / "a.png").write_bytes(b"img-bytes")
    write_jsonl_dataset_rows(
        d_leak,
        [
            {"id": "1", "split": "train", "prompt": "Same prompt", "target": "x", "image": "a.png"},
            {"id": "2", "split": "eval", "prompt": "Same prompt", "target": "y", "image": "a.png"},
        ],
    )
    with pytest.raises(ValueError, match="same model input"):
        nlop_data.load_rows(d_leak, vision=True)

    # (b) split="test" / "heldout"
    for bad_split in ("test", "heldout"):
        d_bad = tmp_path / f"d_{bad_split}"
        write_jsonl_dataset_rows(
            d_bad,
            [
                {"id": "1", "split": "train", "prompt": "ok", "target": "x"},
                {"id": "2", "split": bad_split, "prompt": "bad", "target": "y"},
            ],
        )
        with pytest.raises(ValueError, match="Reserved split"):
            nlop_data.load_rows(d_bad, vision=False)

    # (c) Row exceeding max_length in sft_train.encode (no truncation)
    with pytest.raises(ValueError, match="no truncation"):
        sft_train.encode(
            {"id": "long1", "prompt": "Long prompt text " * 4, "target": "def f(): return 1"},
            bundle["processor"],
            vision=False,
            max_length=12,
            model_family="inkling2_loop",
        )

    # (d) RL prompt-only row containing "target"
    d_rl = tmp_path / "d_rl"
    write_jsonl_dataset_rows(
        d_rl,
        [{"id": "r1", "split": "train", "prompt": "Solve it", "target": "leaked_answer"}],
    )
    with pytest.raises(ValueError, match="target"):
        rl_train.load_rows(d_rl, vision=False)


def test_e2e_f9_t2_03_all_flat_rewards_identity_drift_and_measurement_fault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """E2E-F9-T2-03: All-flat 1-GPU GRPO fails; evaluator drift & HTTP 503 abort-never-zero."""
    # (a) All-flat rewards in 1-GPU sync GRPO
    model_dir = tmp_path / "model"
    bundle = _prepare_trainer_bundle(model_dir, seed=71)
    data_dir = tmp_path / "data"
    write_jsonl_dataset_rows(data_dir, [{"id": "p1", "split": "train", "prompt": "Flat prompt"}])
    _mock_cuda_single_gpu(monkeypatch)
    _patch_transformers_loader(monkeypatch, bundle)

    flat_probe = ControlProbe(name="pos", completion="ok", expect_passed=True, exact_reward=1.0)
    with running_reward_server_ctx(
        SimpleNamespace(
            score_batch=lambda cands: [
                RewardCandidateResult(candidate_id=c.candidate_id, reward=1.0, passed=True)
                for c in cands
            ]
        ),
        controls=[flat_probe],
        batch=True,
    ) as (_srv, reward_url, _cli):
        args = rl_train.arguments(
            [
                "--model",
                str(model_dir),
                "--revision",
                PIN_REV,
                "--run-name",
                "flat-grpo",
                "--output-dir",
                str(tmp_path / "flat_out"),
                "--data-dir",
                str(data_dir),
                "--steps",
                "1",
                "--group-size",
                "4",
                "--precision",
                "fp32",
                "--lora-rank",
                "4",
                "--r3",
                "on",
                "--reward-backend",
                "http",
                "--reward-url",
                reward_url,
                "--max-new-tokens",
                "8",
                "--max-length",
                "256",
            ]
        )
        with pytest.raises(RuntimeError, match="All reward groups were flat"):
            rl_train.experiment(args)

    # (b) Evaluator identity drift on step 2 raises RewardSourceError
    class _DriftingBackend:
        def __init__(self) -> None:
            self.calls = 0

        def score_batch(self, items: Any, **_kwargs: Any) -> Any:
            self.calls += 1
            ident = ("a" * 64) if self.calls == 1 else ("b" * 64)
            return SimpleNamespace(
                evaluator_identity=ident,
                controls_passed=True,
                results=[
                    RewardCandidateResult(candidate_id=it.candidate_id, reward=1.0, passed=True)
                    for it in items
                ],
            )

    ibox: dict[str, Any] = {"evaluator_identity": None}
    drift_be = _DriftingBackend()
    prompts = [{"id": "p1", "prompt_text": "hi"}]
    v_tasks = [
        {
            "task_id": "p1",
            "candidates": [
                {"candidate_id": "c0", "final_text": "42", "finish_reason": "stop"},
                {"candidate_id": "c1", "final_text": "99", "finish_reason": "stop"},
            ],
        }
    ]
    vllm_train._collect_valid_step_items(
        step_prompts=prompts,
        vllm_tasks=v_tasks,
        reward_backend=drift_be,  # type: ignore[arg-type]
        global_step=1,
        policy_version=0,
        advantage_norm="dr_grpo",
        on_control_fault="abort",
        max_consecutive_control_faults=2,
        identity_box=ibox,
        consecutive_control_faults=0,
    )
    with pytest.raises(RewardSourceError, match="drifted"):
        vllm_train._collect_valid_step_items(
            step_prompts=prompts,
            vllm_tasks=v_tasks,
            reward_backend=drift_be,  # type: ignore[arg-type]
            global_step=2,
            policy_version=1,
            advantage_norm="dr_grpo",
            on_control_fault="abort",
            max_consecutive_control_faults=2,
            identity_box=ibox,
            consecutive_control_faults=0,
        )

    # (c) Live HTTP 503 non-control RewardMeasurementFault aborts without synthesizing 0.0
    def _faulty_scorer(_cands: Any) -> Any:
        raise RewardMeasurementFault("evaluator", "simulator unavailable")

    with running_reward_server_ctx(
        SimpleNamespace(score_batch=_faulty_scorer), controls=[], batch=True
    ) as (
        _srv2,
        _url2,
        client2,
    ):
        with pytest.raises(RewardMeasurementFault, match="simulator unavailable"):
            vllm_train._collect_valid_step_items(
                step_prompts=prompts,
                vllm_tasks=v_tasks,
                reward_backend=client2,
                global_step=1,
                policy_version=0,
                advantage_norm="dr_grpo",
                on_control_fault="exclude",  # non-control fault still aborts even in exclude mode
                max_consecutive_control_faults=5,
                identity_box={"evaluator_identity": None},
                consecutive_control_faults=0,
            )


def test_e2e_f9_t2_04_on_control_fault_exclude_vs_abort() -> None:
    """E2E-F9-T2-04: --on-control-fault exclude skips, resets on clean, aborts at threshold; abort stops immediately."""
    state = {"fail_control": True}

    def _scorer(cands: list[Any]) -> list[RewardCandidateResult]:
        return [
            RewardCandidateResult(
                candidate_id=c.candidate_id,
                reward=(
                    0.0
                    if (c.candidate_id.startswith("__control__") and state["fail_control"])
                    else 1.0
                ),
                passed=(
                    False
                    if (c.candidate_id.startswith("__control__") and state["fail_control"])
                    else True
                ),
            )
            for c in cands
        ]

    probe = ControlProbe(name="pos", completion="ok", expect_passed=True, exact_reward=1.0)
    prompts = [{"id": "t0", "prompt_text": "p0"}]
    v_tasks = [
        {
            "task_id": "t0",
            "candidates": [
                {
                    "candidate_id": "c0",
                    "final_text": "ok",
                    "finish_reason": "stop",
                    "token_count": 2,
                },
                {
                    "candidate_id": "c1",
                    "final_text": "ok",
                    "finish_reason": "stop",
                    "token_count": 2,
                },
            ],
        }
    ]

    with running_reward_server_ctx(
        SimpleNamespace(score_batch=_scorer), controls=[probe], batch=True
    ) as (_srv, _url, client):
        # 1. Mode "abort": aborts on 1st control fault
        state["fail_control"] = True
        with pytest.raises(RewardMeasurementFault):
            vllm_train._collect_valid_step_items(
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
            )

        # 2. Mode "exclude" with threshold=2: 1 fault -> excluded (count=1), clean -> resets (0)
        ibox = {"evaluator_identity": None}
        res_excl = vllm_train._collect_valid_step_items(
            step_prompts=prompts,
            vllm_tasks=v_tasks,
            reward_backend=client,
            global_step=1,
            policy_version=0,
            advantage_norm="dr_grpo",
            on_control_fault="exclude",
            max_consecutive_control_faults=2,
            identity_box=ibox,
            consecutive_control_faults=0,
        )
        assert res_excl["consecutive_control_faults"] == 1
        assert len(res_excl["excluded_fault_tasks"]) == 1
        assert res_excl["valid_items"] == []

        state["fail_control"] = False
        res_clean = vllm_train._collect_valid_step_items(
            step_prompts=prompts,
            vllm_tasks=v_tasks,
            reward_backend=client,
            global_step=2,
            policy_version=0,
            advantage_norm="dr_grpo",
            on_control_fault="exclude",
            max_consecutive_control_faults=2,
            identity_box=ibox,
            consecutive_control_faults=res_excl["consecutive_control_faults"],
        )
        assert res_clean["consecutive_control_faults"] == 0
        assert len(res_clean["valid_items"]) == 2

        # Now 2 consecutive control faults must abort
        state["fail_control"] = True
        res_f1 = vllm_train._collect_valid_step_items(
            step_prompts=prompts,
            vllm_tasks=v_tasks,
            reward_backend=client,
            global_step=3,
            policy_version=0,
            advantage_norm="dr_grpo",
            on_control_fault="exclude",
            max_consecutive_control_faults=2,
            identity_box=ibox,
            consecutive_control_faults=res_clean["consecutive_control_faults"],
        )
        assert res_f1["consecutive_control_faults"] == 1
        with pytest.raises(RuntimeError, match="Aborting after 2 consecutive control faults"):
            vllm_train._collect_valid_step_items(
                step_prompts=prompts,
                vllm_tasks=v_tasks,
                reward_backend=client,
                global_step=4,
                policy_version=0,
                advantage_norm="dr_grpo",
                on_control_fault="exclude",
                max_consecutive_control_faults=2,
                identity_box=ibox,
                consecutive_control_faults=res_f1["consecutive_control_faults"],
            )


def test_e2e_f9_t2_05_mutually_exclusive_resume_init_adapter_and_resume_precheck(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """E2E-F9-T2-05: CLI rejects --resume + --init-adapter (exit 2); fast resume precheck before model load."""
    data_dir = tmp_path / "data"
    write_jsonl_dataset_rows(data_dir, [{"id": "t0", "split": "train", "prompt": "p0"}])

    with pytest.raises(SystemExit) as exc_rl:
        rl_train.arguments(
            [
                "--model",
                "m",
                "--revision",
                PIN_REV,
                "--run-name",
                "r",
                "--output-dir",
                str(tmp_path / "o1"),
                "--data-dir",
                str(data_dir),
                "--resume",
                str(tmp_path / "ckpt"),
                "--init-adapter",
                str(tmp_path / "init"),
            ]
        )
    assert exc_rl.value.code == 2

    with pytest.raises(SystemExit) as exc_vllm:
        vllm_train.arguments(
            [
                "--model",
                "m",
                "--output-dir",
                str(tmp_path / "o2"),
                "--data-dir",
                str(data_dir),
                "--resume",
                str(tmp_path / "ckpt"),
                "--init-adapter",
                str(tmp_path / "init"),
            ]
        )
    assert exc_vllm.value.code == 2

    # Save a valid step-2 vllm_train checkpoint, then verify validate_resume_precheck fails BEFORE loading model
    model_dir = tmp_path / "model"
    bundle = _prepare_trainer_bundle(model_dir, seed=79)
    from peft import LoraConfig, get_peft_model

    peft_m = get_peft_model(
        copy.deepcopy(bundle["base_model"]),
        LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0.0,
            target_modules=[
                "q_proj.linear",
                "k_proj.linear",
                "v_proj.linear",
                "o_proj.linear",
                "o_proj.gate_proj",
            ],
            task_type="CAUSAL_LM",
        ),
    )
    opt = torch.optim.AdamW([p for p in peft_m.parameters() if p.requires_grad], lr=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda _s: 1.0)

    base_argv = [
        "--model",
        str(model_dir),
        "--revision",
        PIN_REV,
        "--output-dir",
        str(tmp_path / "out_precheck"),
        "--data-dir",
        str(data_dir),
        "--steps",
        "4",
        "--kl-coef",
        "0.02",
        "--lora-rank",
        "4",
        "--precision",
        "fp32",
        "--model-family",
        "inkling2_loop",
    ]
    args_ok = vllm_train.arguments(base_argv)
    _, curr_sha = vllm_train.load_train_curriculum(data_dir)
    targets = vllm_train.extract_attached_lora_targets(peft_m, adapter_name="default")
    identity_ok = vllm_train.build_training_identity(
        args_ok,
        curriculum_sha256=curr_sha,
        ref_mode="disable_adapter",
        init_adapter_sha256=None,
        lora_rank=4,
        lora_alpha=8,
        target_modules=targets,
        model_family="inkling2_loop",
        effective_r3_mode="replay",
    )
    ckpt_dir, _ = vllm_train.save_vllm_grpo_checkpoint(
        tmp_path / "step-000002",
        model=peft_m,
        optimizer=opt,
        scheduler=sched,
        state={
            "global_step": 2,
            "policy_version": 2,
            "optimizer_steps": 2,
            "curriculum_cursor": 0,
            "curriculum_order": [0],
            "epoch": 1,
            "ref_mode": "disable_adapter",
            "init_adapter_sha256": None,
        },
        identity=identity_ok,
        family="inkling2_loop",
    )

    _mock_cuda_single_gpu(monkeypatch)
    counters = {"model_loads": 0}
    _patch_transformers_loader(monkeypatch, bundle, call_counter=counters)

    # Mismatched --kl-coef must fail BEFORE AutoModelForCausalLM.from_pretrained
    args_bad_kl = vllm_train.arguments(base_argv + ["--kl-coef", "0.05", "--resume", str(ckpt_dir)])
    with pytest.raises(CheckpointError, match="identity"):
        vllm_train.experiment(args_bad_kl)
    assert counters["model_loads"] == 0

    # --steps < checkpoint.global_step must fail BEFORE AutoModelForCausalLM.from_pretrained
    args_bad_steps = vllm_train.arguments(
        [a for a in base_argv] + ["--steps", "1", "--resume", str(ckpt_dir)]
    )
    with pytest.raises(CheckpointError, match="exceeds --steps"):
        vllm_train.experiment(args_bad_steps)
    assert counters["model_loads"] == 0


def test_e2e_f9_t2_06_rl_init_adapter_stop_after_resume_and_drift_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """E2E-F9-T2-06: SFT -> nlop-rl --init-adapter --stop-after -> --resume parity & drift guard."""
    import hashlib

    model_dir = tmp_path / "model"
    bundle = _prepare_trainer_bundle(model_dir, seed=53)

    def _rng_seeded_generate(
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
                next_tok = (
                    eos_id
                    if idx == steps - 1
                    else int(torch.randint(10, 32, (1,), device=cur.device).item())
                )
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

    bundle["base_model"].generate = types.MethodType(_rng_seeded_generate, bundle["base_model"])
    sft_data = tmp_path / "sft_data"
    write_jsonl_dataset_rows(
        sft_data,
        [
            {
                "id": "s1",
                "split": "train",
                "prompt": "Solve x+1",
                "target": "def f(x): return x + 1",
            },
            {
                "id": "s2",
                "split": "train",
                "prompt": "Solve x+2",
                "target": "def g(x): return x + 2",
            },
            {
                "id": "se1",
                "split": "eval",
                "prompt": "Solve x-1",
                "target": "def h(x): return x - 1",
            },
        ],
    )
    rl_data = tmp_path / "rl_data"
    write_jsonl_dataset_rows(
        rl_data,
        [
            {"id": "r1", "split": "train", "prompt": "Task one prompt"},
            {"id": "r2", "split": "train", "prompt": "Task two prompt"},
            {"id": "rv1", "split": "validation", "prompt": "Validation prompt"},
        ],
    )
    rl_data_alt = tmp_path / "rl_data_alt"
    write_jsonl_dataset_rows(
        rl_data_alt,
        [
            {"id": "r1", "split": "train", "prompt": "Different task prompt"},
            {"id": "rv1", "split": "validation", "prompt": "Validation prompt"},
        ],
    )

    _mock_cuda_single_gpu(monkeypatch)
    counters = {"model_loads": 0}
    _patch_transformers_loader(monkeypatch, bundle, call_counter=counters)

    # Stage 1: SFT with non-default --lora-rank 4
    sft_out = tmp_path / "sft_out"
    sft_args = sft_train.arguments(
        [
            "--model",
            str(model_dir),
            "--revision",
            PIN_REV,
            "--data-dir",
            str(sft_data),
            "--run-name",
            "e2e-sft-r4",
            "--output-dir",
            str(sft_out),
            "--steps",
            "2",
            "--model-family",
            "inkling2_loop",
            "--lora-rank",
            "4",
            "--no-gradient-checkpointing",
        ]
    )
    sft_res = sft_train.experiment(sft_args)
    assert sft_res["status"] == "passed"
    init_adapter = sft_out / "adapter"
    expected_init_sha = hashlib.sha256(
        (init_adapter / "adapter_model.safetensors").read_bytes()
    ).hexdigest()

    def _scorer_a(cands: list[Any]) -> list[RewardCandidateResult]:
        out: list[RewardCandidateResult] = []
        idx = 0
        for c in cands:
            if c.candidate_id.startswith("__control__"):
                out.append(
                    RewardCandidateResult(candidate_id=c.candidate_id, reward=1.0, passed=True)
                )
            else:
                out.append(
                    RewardCandidateResult(
                        candidate_id=c.candidate_id,
                        reward=float(idx % 2),
                        passed=bool(idx % 2),
                    )
                )
                idx += 1
        return out

    def _scorer_b(cands: list[Any]) -> list[RewardCandidateResult]:
        return _scorer_a(cands)

    probe = ControlProbe(name="pos", completion="ok", expect_passed=True, exact_reward=1.0)
    with (
        running_reward_server_ctx(
            SimpleNamespace(score_batch=_scorer_a),
            controls=[probe],
            batch=True,
            evaluator_name="eval-a",
        ) as (
            _srv_a,
            url_a,
            _cli_a,
        ),
        running_reward_server_ctx(
            SimpleNamespace(score_batch=_scorer_b),
            controls=[probe],
            batch=True,
            evaluator_name="eval-b",
        ) as (
            _srv_b,
            url_b,
            _cli_b,
        ),
    ):

        def _rl_cli(
            out_dir: Path, extra: list[str], *, data_dir: Path = rl_data, url: str = url_a
        ) -> list[str]:
            return [
                "--model",
                str(model_dir),
                "--revision",
                PIN_REV,
                "--run-name",
                out_dir.name,
                "--output-dir",
                str(out_dir),
                "--data-dir",
                str(data_dir),
                "--steps",
                "2",
                "--group-size",
                "2",
                "--precision",
                "fp32",
                "--r3",
                "on",
                "--reward-backend",
                "http",
                "--reward-url",
                url,
                "--max-new-tokens",
                "8",
                "--max-length",
                "256",
                *extra,
            ]

        # Baseline uninterrupted 2-step --init-adapter run (CLI omits --lora-rank, defaults to 8)
        out_unint = tmp_path / "rl_unint"
        res_unint = rl_train.experiment(
            rl_train.arguments(_rl_cli(out_unint, ["--init-adapter", str(init_adapter)]))
        )
        assert res_unint["status"] == "passed"

        # Stage 2A: --init-adapter --stop-after 1
        out1 = tmp_path / "rl_part1"
        res1 = rl_train.experiment(
            rl_train.arguments(
                _rl_cli(out1, ["--init-adapter", str(init_adapter), "--stop-after", "1"])
            )
        )
        assert res1["status"] == "checkpointed"
        assert res1["adapter_warmstart"] is True
        assert res1["full_state_resume"] is False
        ckpt1 = out1 / "checkpoints" / "step-000001"
        meta1 = inspect_checkpoint(ckpt1)
        assert meta1["identity"]["lora_target_preset"] == "init-adapter"
        assert meta1["identity"]["init_adapter_sha256"] == expected_init_sha
        assert meta1["identity"]["rank"] == 4

        # Stage 2B: --resume WITHOUT --init-adapter and WITHOUT --lora-rank 4
        out2 = tmp_path / "rl_part2"
        res2 = rl_train.experiment(rl_train.arguments(_rl_cli(out2, ["--resume", str(ckpt1)])))
        assert res2["status"] == "passed"
        assert res2["full_state_resume"] is True
        assert res2["adapter_warmstart"] is False
        assert res2["completed_groups"] == 2

        cfg2 = json.loads((out2 / "config.json").read_text(encoding="utf-8"))
        assert cfg2["identity"]["lora_target_preset"] == "init-adapter"
        assert cfg2["identity"]["init_adapter_sha256"] == expected_init_sha
        assert cfg2["identity"]["rank"] == 4

        ckpt2 = out2 / "checkpoints" / "step-000002"
        meta2 = inspect_checkpoint(ckpt2)
        assert meta2["identity"]["lora_target_preset"] == "init-adapter"
        assert meta2["identity"]["init_adapter_sha256"] == expected_init_sha

        w_unint = load_file(str(out_unint / "adapter" / "adapter_model.safetensors"))
        w_resumed = load_file(str(out2 / "adapter" / "adapter_model.safetensors"))
        assert set(w_unint) == set(w_resumed)
        for key in w_unint:
            assert torch.allclose(w_unint[key], w_resumed[key], atol=1e-6, rtol=1e-6)

        # Stage 3: Negative resume security checks still fail closed (pre-load checks avoid model_loads)
        loads_before = counters["model_loads"]
        with pytest.raises(CheckpointError, match="training objective"):
            args_bad_model = rl_train.arguments(
                _rl_cli(tmp_path / "rl_bad_model", ["--resume", str(ckpt1)])
            )
            args_bad_model.model = str(tmp_path / "other_model")
            rl_train.experiment(args_bad_model)
        assert counters["model_loads"] == loads_before

        with pytest.raises(CheckpointError, match="training objective"):
            args_bad_rev = rl_train.arguments(
                _rl_cli(tmp_path / "rl_bad_rev", ["--resume", str(ckpt1)])
            )
            args_bad_rev.revision = "a" * 40
            rl_train.experiment(args_bad_rev)
        assert counters["model_loads"] == loads_before

        with pytest.raises(CheckpointError, match="training objective"):
            rl_train.experiment(
                rl_train.arguments(
                    _rl_cli(tmp_path / "rl_bad_lr", ["--resume", str(ckpt1), "--lr", "0.0001"])
                )
            )
        assert counters["model_loads"] == loads_before

        with pytest.raises(CheckpointError, match="training objective"):
            rl_train.experiment(
                rl_train.arguments(
                    _rl_cli(
                        tmp_path / "rl_bad_data", ["--resume", str(ckpt1)], data_dir=rl_data_alt
                    )
                )
            )
        assert counters["model_loads"] == loads_before

        with pytest.raises(RewardSourceError):
            rl_train.experiment(
                rl_train.arguments(
                    _rl_cli(tmp_path / "rl_bad_eval", ["--resume", str(ckpt1)], url=url_b)
                )
            )
