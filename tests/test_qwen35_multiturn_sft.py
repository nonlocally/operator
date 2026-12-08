"""CPU unit and integration tests for WP1: qwen3_5 FSDP2 loader, Goedel-V3 multi-turn SFT,
guarded save_on_cpu(), --full-ft sharded checkpointing, and CLI cap bumps.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from nlop.data import PackedSequenceStream, load_rows, normalize_messages_sft_row
from nlop.model_families import resolve_model_family
from nlop.node_lora import fsdp_loader, fsdp_sft
from nlop.node_lora.vllm_rust_client import (
    QWEN35_VLLM_ALL_LINEAR_LORA_TARGET_MODULES,
    QWEN35_VLLM_LORA_TARGET_MODULES,
)
from nlop.rl_lora.checkpoint import CheckpointError

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_safetensors_file(path: Path, tensors: dict[str, Any]) -> None:
    from safetensors.torch import save_file

    save_file(tensors, str(path), metadata={"format": "pt"})


def _build_bpe_chat_tokenizer():
    """Build a tiny fast BPE tokenizer with ChatML + <think> special tokens."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    corpus = [
        " ".join(
            [
                "system user assistant tool developer",
                "You are a helpful prover. Tools bash command",
                "Prove theorem Main.lean sorry exact rfl simp",
                "Thinking reply tool_call function arguments",
                "0123456789 abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ",
                "{}[]():.,'\"\\/\n\t-_=+<>!@#%^&*|",
            ]
        )
    ]
    tok_base = Tokenizer(models.BPE())
    tok_base.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok_base.decoder = decoders.ByteLevel()
    specials = [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
    ]
    trainer = trainers.BpeTrainer(special_tokens=specials, min_frequency=1)
    tok_base.train_from_iterator(corpus, trainer=trainer)
    fast = PreTrainedTokenizerFast(tokenizer_object=tok_base)
    fast.add_special_tokens(
        {
            "eos_token": "<|im_end|>",
            "pad_token": "<|endoftext|>",
            "additional_special_tokens": specials,
        }
    )
    return fast


class _SyntheticQwen35ChatProcessor:
    """Tokenizer + ChatML template mimicking Qwen3.5/3.8 preserve_thinking & clear_thinking."""

    chat_template = (
        "{% if enable_thinking %}<think>{% endif %}"
        "{% if preserve_thinking %}{% endif %}"
        "{% if clear_thinking %}{% endif %}"
    )

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        self.seen_template_kwargs: list[dict[str, Any]] = []

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        tools: list[dict[str, Any]] | None = None,
        enable_thinking: bool = True,
        preserve_thinking: bool = False,
        clear_thinking: bool = True,
    ) -> str:
        assert tokenize is False
        self.seen_template_kwargs.append(
            {
                "add_generation_prompt": add_generation_prompt,
                "has_tools": bool(tools),
                "enable_thinking": enable_thinking,
                "preserve_thinking": preserve_thinking,
                "clear_thinking": clear_thinking,
            }
        )
        parts: list[str] = []
        last_asst = max(
            (i for i, m in enumerate(messages) if m.get("role") == "assistant"),
            default=-1,
        )
        for idx, msg in enumerate(messages):
            role = msg["role"]
            if role == "system":
                sys_body = str(msg.get("content") or "")
                if tools:
                    t_json = json.dumps(tools, sort_keys=True, separators=(",", ":"))
                    sys_body = f"{sys_body}\n<tools>{t_json}</tools>"
                parts.append(f"<|im_start|>system\n{sys_body}<|im_end|>\n")
            elif role == "user":
                parts.append(f"<|im_start|>user\n{msg.get('content') or ''}<|im_end|>\n")
            elif role == "tool":
                parts.append(
                    f"<|im_start|>user\n<tool_response>\n{msg.get('content') or ''}\n"
                    "</tool_response><|im_end|>\n"
                )
            elif role == "assistant":
                rc = msg.get("reasoning_content") or ""
                content = msg.get("content") or ""
                tcs = msg.get("tool_calls") or []
                keep_think = bool(preserve_thinking) or (not clear_thinking) or (idx == last_asst)
                body = ""
                if keep_think and rc:
                    body += f"<think>\n{rc}\n</think>\n\n"
                elif not keep_think:
                    body += ""
                body += str(content)
                for tc in tcs:
                    fn = tc.get("function", tc)
                    body += (
                        "\n<tool_call>\n"
                        + json.dumps(
                            {"name": fn.get("name"), "arguments": fn.get("arguments")},
                            sort_keys=True,
                        )
                        + "\n</tool_call>"
                    )
                parts.append(f"<|im_start|>assistant\n{body}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n" + ("<think>\n" if enable_thinking else ""))
        return "".join(parts)

    def __call__(self, **kwargs: Any) -> dict[str, Any]:
        return dict(self.tokenizer(**kwargs))


def _reference_goedel_v3_tokens_and_loss(
    processor: _SyntheticQwen35ChatProcessor,
    row: dict[str, Any],
) -> tuple[list[int], list[int], int, int]:
    """Compute reference Goedel-V3 token ids & loss mask per dataset card contract."""
    msgs = row["messages"]
    tools = row.get("tools")
    full_text = processor.apply_chat_template(
        msgs,
        tokenize=False,
        add_generation_prompt=False,
        tools=tools,
        enable_thinking=True,
        preserve_thinking=True,
        clear_thinking=False,
    )
    full_ids = processor.tokenizer(full_text, add_special_tokens=False)["input_ids"]
    labels = [-100] * len(full_ids)
    for k, msg in enumerate(msgs):
        if msg.get("role") != "assistant":
            continue
        loss_val = msg.get("loss")
        if loss_val not in ("all", True):
            continue
        prev_txt = (
            ""
            if k == 0
            else processor.apply_chat_template(
                msgs[:k],
                tokenize=False,
                add_generation_prompt=False,
                tools=tools,
                enable_thinking=True,
                preserve_thinking=True,
                clear_thinking=False,
            )
        )
        cur_txt = processor.apply_chat_template(
            msgs[: k + 1],
            tokenize=False,
            add_generation_prompt=False,
            tools=tools,
            enable_thinking=True,
            preserve_thinking=True,
            clear_thinking=False,
        )
        hdr = "<|im_start|>assistant\n"
        assert cur_txt.startswith(prev_txt + hdr)
        c0 = len(prev_txt) + len(hdr)
        c1 = len(cur_txt) - 1 if cur_txt.endswith("<|im_end|>\n") else len(cur_txt)
        s_ids = processor.tokenizer(full_text[:c0], add_special_tokens=False)["input_ids"]
        e_ids = processor.tokenizer(full_text[:c1], add_special_tokens=False)["input_ids"]
        assert full_ids[: len(s_ids)] == s_ids and full_ids[: len(e_ids)] == e_ids
        for p in range(len(s_ids), len(e_ids)):
            labels[p] = full_ids[p]
    return full_ids, labels, len(full_ids), sum(1 for x in labels if x != -100)


# ---------------------------------------------------------------------------
# 1. Pure-stdlib lazy import invariant for WP1 modules
# ---------------------------------------------------------------------------


def test_wp1_modules_keep_pure_stdlib_import_boundary() -> None:
    probe = (
        "import sys\n"
        f"sys.path.insert(0, {str(SRC_ROOT)!r})\n"
        "import nlop.data\n"
        "import nlop.node_lora.fsdp_loader\n"
        "import nlop.node_lora.fsdp_sft\n"
        "import nlop.node_lora.vllm_rust_client\n"
        "spec = nlop.node_lora.fsdp_loader.get_node_loader_spec('qwen3_5')\n"
        "spec_txt = nlop.node_lora.fsdp_loader.get_node_loader_spec('qwen3_5_text')\n"
        "assert spec is spec_txt\n"
        "forbidden = {'torch', 'transformers', 'peft', 'vllm', 'numpy', 'PIL', 'safetensors', 'wandb', 'pyarrow'}\n"
        "loaded = forbidden & set(sys.modules)\n"
        "assert not loaded, f'Heavy deps loaded: {loaded}'\n"
        "print('PURE_OK')\n"
    )
    out = subprocess.check_output([sys.executable, "-c", probe], text=True)
    assert out.strip().endswith("PURE_OK")


# ---------------------------------------------------------------------------
# 2. qwen3_5 & qwen3_5_text NODE_LOADER_SPECS, targets, FP8, tied lm_head, FSDP2
# ---------------------------------------------------------------------------


def test_qwen35_node_loader_spec_targets_and_vllm_alignment() -> None:
    torch = pytest.importorskip("torch")
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config, Qwen3_5TextConfig

    spec = fsdp_loader.get_node_loader_spec("qwen3_5")
    spec_text = fsdp_loader.get_node_loader_spec("qwen3_5_text")
    assert spec is fsdp_loader.QWEN35_NODE_LOADER
    assert spec_text is fsdp_loader.QWEN35_NODE_LOADER
    assert spec.extra_fp32_strict_patterns == ("linear_attn.A_log", "linear_attn.dt_bias")

    txt_cfg = Qwen3_5TextConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        vocab_size=128,
    )
    vlm_cfg = Qwen3_5Config(
        text_config=txt_cfg.to_dict(),
        vision_config={
            "depth": 2,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "out_hidden_size": 32,
        },
    )
    with torch.device("meta"):
        m_vlm = AutoModelForImageTextToText.from_config(vlm_cfg, attn_implementation="sdpa")
        m_txt = AutoModelForCausalLM.from_config(txt_cfg, attn_implementation="sdpa")

    # 3 GDN layers * 5 projs + 1 FA layer * 4 projs = 19 modules, 0 vision leakage
    t_vlm = fsdp_loader.select_qwen35_lora_targets(m_vlm, lora_targets="auto")
    assert len(t_vlm) == 19
    assert all("visual" not in n and "vision" not in n for n in t_vlm)
    assert {n.rsplit(".", 1)[-1] for n in t_vlm} == set(QWEN35_VLLM_LORA_TARGET_MODULES)

    t_all = fsdp_loader.select_qwen35_lora_targets(m_txt, lora_targets="qwen35-all-linear")
    assert len(t_all) == 19 + 4 * 3
    assert {n.rsplit(".", 1)[-1] for n in t_all} == set(QWEN35_VLLM_ALL_LINEAR_LORA_TARGET_MODULES)

    t_vis = fsdp_loader.select_qwen35_lora_targets(
        m_vlm, lora_targets="auto", allow_vision_lora=True, vision_lora_scope="merger+top_blocks"
    )
    assert len(t_vis) > len(t_vlm)
    assert any("visual" in n for n in t_vis)

    with pytest.raises(ValueError, match="Unsupported Qwen3.5 lora_targets"):
        fsdp_loader.select_qwen35_lora_targets(m_txt, lora_targets="bad-preset")


def test_qwen35_bidirectional_keys_fp8_scale_inv_tied_lm_head_and_fsdp_order(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    import torch.distributed as dist
    import torch.distributed.fsdp as fsdp_mod
    from torch.distributed.device_mesh import init_device_mesh
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config, Qwen3_5TextConfig

    # 1. Bidirectional key resolution unit checks
    weight_map = {
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": "s1.safetensors",
        "model.layers.1.self_attn.q_proj.weight": "s1.safetensors",
    }
    assert (
        fsdp_loader._resolve_direct_checkpoint_key(
            "model.layers.0.linear_attn.in_proj_qkv.weight", weight_map
        )
        == "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
    )
    assert (
        fsdp_loader._resolve_direct_checkpoint_key(
            "model.language_model.layers.1.self_attn.q_proj.weight", weight_map
        )
        == "model.layers.1.self_attn.q_proj.weight"
    )

    # 2. Build a real qwen3_5_text checkpoint with FP8 block scales & tied lm_head omitted
    txt_dir = tmp_path / "qwen35_text_fp8"
    txt_dir.mkdir()
    txt_cfg = Qwen3_5TextConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        vocab_size=64,
        tie_word_embeddings=True,
        quantization_config={"quant_method": "fp8", "weight_block_size": [16, 16]},
    )
    txt_cfg.save_pretrained(txt_dir)
    with torch.device("cpu"):
        ref_txt = AutoModelForCausalLM.from_config(txt_cfg, attn_implementation="sdpa")
    ckpt_tensors: dict[str, torch.Tensor] = {}
    for k, v in ref_txt.state_dict().items():
        if k == "lm_head.weight":
            continue  # Omit tied lm_head.weight to verify embed_tokens fallback!
        # Store Linear weights in float8_e4m3fn + weight_scale_inv; store others in BF16.
        if v.ndim == 2 and "embed_tokens" not in k and k.endswith(".weight"):
            w_fp8 = torch.ones_like(v, dtype=torch.float8_e4m3fn)
            s_rows = (v.shape[0] + 15) // 16
            s_cols = (v.shape[1] + 15) // 16
            ckpt_tensors[k] = w_fp8
            ckpt_tensors[f"{k}_scale_inv"] = torch.full((s_rows, s_cols), 0.25, dtype=torch.float32)
        else:
            ckpt_tensors[k] = v.detach().to(torch.bfloat16).contiguous()
    _make_safetensors_file(txt_dir / "model.safetensors", ckpt_tensors)

    # Also build a VLM qwen3_5 checkpoint using text-only keys (model.layers.*) to test
    # bidirectional load into Qwen3_5ForConditionalGeneration (model.language_model.layers.*)
    vlm_dir = tmp_path / "qwen35_vlm"
    vlm_dir.mkdir()
    vlm_cfg = Qwen3_5Config(
        text_config=txt_cfg.to_dict(),
        vision_config={
            "depth": 2,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "out_hidden_size": 32,
        },
        tie_word_embeddings=True,
    )
    vlm_cfg.save_pretrained(vlm_dir)
    with torch.device("cpu"):
        ref_vlm = AutoModelForImageTextToText.from_config(vlm_cfg, attn_implementation="sdpa")
    vlm_tensors: dict[str, torch.Tensor] = {}
    for k, v in ref_vlm.state_dict().items():
        if k == "lm_head.weight":
            continue
        mapped_k = (
            k.replace("model.language_model.", "model.", 1)
            if k.startswith("model.language_model.")
            else k
        )
        vlm_tensors[mapped_k] = v.detach().to(torch.bfloat16).contiguous()
    _make_safetensors_file(vlm_dir / "model.safetensors", vlm_tensors)

    if dist.is_initialized():
        dist.destroy_process_group()
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(_free_port())
    dist.init_process_group("gloo", rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1,))
        wrapped_modules: list[Any] = []
        orig_fully_shard = fsdp_mod.fully_shard

        def _spy_fully_shard(mod: Any, *args: Any, **kwargs: Any) -> Any:
            wrapped_modules.append(mod)
            return orig_fully_shard(mod, *args, **kwargs)

        fsdp_mod.fully_shard = _spy_fully_shard
        try:
            built_txt = fsdp_loader.build_fsdp2_lora_model(
                txt_dir,
                mesh=mesh,
                device=torch.device("cpu"),
                lora_rank=4,
                gradient_checkpointing=True,
                model_family="auto",
                rank=0,
            )
            built_vlm = fsdp_loader.build_fsdp2_lora_model(
                vlm_dir,
                mesh=mesh,
                device=torch.device("cpu"),
                lora_rank=4,
                gradient_checkpointing=True,
                model_family="qwen3_5",
                rank=0,
            )
        finally:
            fsdp_mod.fully_shard = orig_fully_shard

        assert built_txt["family"].name == "qwen3_5"
        assert built_txt["load_stats"]["fp8_dequantized"] > 0
        # Verify A_log and dt_bias remain FP32 while projections are BF16
        m_txt = built_txt["model"]
        base_txt = m_txt.get_base_model()
        assert base_txt.model.layers[0].linear_attn.A_log.dtype == torch.float32
        assert base_txt.model.layers[0].linear_attn.dt_bias.dtype == torch.float32
        assert (
            base_txt.model.layers[0].linear_attn.in_proj_qkv.base_layer.weight.dtype
            == torch.bfloat16
        )
        # Verify FP8 dequantization value: 1.0 * 0.25 == 0.25
        in_proj_w = (
            base_txt.model.layers[0].linear_attn.in_proj_qkv.base_layer.weight.to_local().float()
        )
        assert torch.allclose(
            in_proj_w,
            torch.full_like(in_proj_w, 0.25),
            atol=1e-3,
        )
        # Verify tied lm_head matches embed_tokens
        assert torch.equal(
            base_txt.lm_head.weight.to_local(),
            base_txt.model.embed_tokens.weight.to_local(),
        )
        # Verify non-persistent RoPE inv_freq stayed FP32
        assert base_txt.model.rotary_emb.inv_freq.dtype == torch.float32

        # Verify granular FSDP2 wrapping order: mlp before layer, layers before vision & root
        vlm_base = built_vlm["model"].get_base_model()
        idx_mlp0 = wrapped_modules.index(vlm_base.model.language_model.layers[0].mlp)
        idx_layer0 = wrapped_modules.index(vlm_base.model.language_model.layers[0])
        idx_vis0 = wrapped_modules.index(vlm_base.model.visual.blocks[0])
        idx_root = wrapped_modules.index(built_vlm["model"])
        assert idx_mlp0 < idx_layer0 < idx_vis0 < idx_root
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


# ---------------------------------------------------------------------------
# 3. Goedel-V3 multi-turn schema (data.py) & all-turn SFT token/loss parity
# ---------------------------------------------------------------------------


def test_data_load_rows_goedel_v3_messages_and_strict_legacy_validation(tmp_path: Path) -> None:
    # Legacy row validation remains strict (missing target fails)
    bad_legacy = tmp_path / "bad_legacy"
    bad_legacy.mkdir()
    (bad_legacy / "train.jsonl").write_text(
        json.dumps({"id": "l1", "prompt": "p", "split": "train"}) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="nonempty string 'target'"):
        load_rows(bad_legacy, vision=False)

    # Goedel-V3 messages schema in train.jsonl + val.jsonl (omitted split inferred from filename)
    gdir = tmp_path / "goedel_v3"
    gdir.mkdir()
    tools = [
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run shell command",
                "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
            },
        }
    ]
    train_row_0 = {
        "key": "palomar/demo#thm@synthetic",
        "task_id": "t_demo",
        "run": 1,
        "copy": 0,
        "segment": 0,
        "segments": 2,
        "num_tokens": 120,
        "loss_tokens": 60,
        "tools": tools,
        "messages": [
            {"role": "system", "content": "Prove the Lean 4 theorem."},
            {"role": "user", "content": "Prove 1 + 1 = 2 in Main.lean."},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Let us run lake env lean.",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "bash", "arguments": '{"command": "ls"}'},
                    }
                ],
                "loss": "all",
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "Main.lean"},
            {
                "role": "assistant",
                "content": "Done.",
                "reasoning_content": "rfl works.",
                "loss": "all",
            },
        ],
    }
    train_row_1 = {
        **train_row_0,
        "segment": 1,  # same key/copy, different segment -> distinct synthesized id
    }
    val_row = {
        "key": "numina/val_01",
        "task_id": "t_val",
        "tools": tools,
        "messages": [
            {"role": "system", "content": "Prove the Lean 4 theorem."},
            {"role": "user", "content": "Prove 2 + 2 = 4 in Main.lean."},
            {
                "role": "assistant",
                "content": "Proof complete.",
                "reasoning_content": "norm_num closes it.",
                "loss": "all",
            },
        ],
    }
    (gdir / "train.jsonl").write_text(
        "\n".join(json.dumps(r) for r in (train_row_0, train_row_1)) + "\n", encoding="utf-8"
    )
    (gdir / "val.jsonl").write_text(json.dumps(val_row) + "\n", encoding="utf-8")

    tr, ev, sha = load_rows(gdir, vision=False)
    assert len(tr) == 2 and len(ev) == 1 and len(sha) == 64
    assert tr[0]["id"] != tr[1]["id"]
    assert tr[0]["tool_declarations"] is not None
    assert ev[0]["split"] == "eval"
    assert ev[0]["prompt"] == "Prove 2 + 2 = 4 in Main.lean."

    # Cross-split leakage still fails closed for messages rows
    (gdir / "val.jsonl").write_text(
        json.dumps({**val_row, "messages": train_row_0["messages"]}) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="same model input"):
        load_rows(gdir, vision=False)


def test_encode_node_sft_example_goedel_v3_all_turns_exact_token_and_loss_parity(
    tmp_path: Path,
) -> None:
    tok = _build_bpe_chat_tokenizer()
    proc = _SyntheticQwen35ChatProcessor(tok)
    family = resolve_model_family("qwen3_5")

    tools = [
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run shell command",
                "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
            },
        }
    ]
    row: dict[str, Any] = {
        "id": "goedel-val-01",
        "split": "val",
        "tools": tools,
        "messages": [
            {"role": "system", "content": "You are a Lean 4 prover."},
            {"role": "user", "content": "Prove theorem Main.lean."},
            {
                "role": "assistant",
                "content": "Checking Main.lean first.",
                "reasoning_content": "Let me inspect Main.lean before writing a proof.",
                "tool_calls": [
                    {
                        "id": "tc_1",
                        "type": "function",
                        "function": {"name": "bash", "arguments": '{"command": "cat Main.lean"}'},
                    }
                ],
                "loss": "all",
            },
            {
                "role": "tool",
                "tool_call_id": "tc_1",
                "content": "theorem t : 1 + 1 = 2 := by sorry",
            },
            {
                "role": "assistant",
                "content": "Forced close draft.",
                "reasoning_content": "Cut thinking turn that must NOT be trained.",
                "loss": False,
            },
            {"role": "user", "content": "Please finish the proof cleanly."},
            {
                "role": "assistant",
                "content": "All done.",
                "reasoning_content": "simp solves it directly.",
                "loss": True,
            },
        ],
    }
    ref_ids, ref_labels, ref_num_tokens, ref_loss_tokens = _reference_goedel_v3_tokens_and_loss(
        proc, row
    )
    row["num_tokens"] = ref_num_tokens
    row["loss_tokens"] = ref_loss_tokens
    row["tool_declarations"] = [tools[0]["function"]]

    proc.seen_template_kwargs.clear()
    enc = fsdp_sft.encode_node_sft_example(
        row,
        proc,
        vision=False,
        max_length=8192,
        family=family,
        reasoning_effort="low",
    )

    # Verify preserve_thinking=True and clear_thinking=False were passed
    assert proc.seen_template_kwargs
    assert all(
        kw["preserve_thinking"] is True and kw["clear_thinking"] is False
        for kw in proc.seen_template_kwargs
    )

    got_ids = enc["full"]["input_ids"][0].tolist()
    got_labels = enc["full"]["labels"][0].tolist()

    # Exact parity with reference Goedel-V3 num_tokens & loss_tokens (0 boundary leakage)
    assert got_ids == ref_ids
    assert got_labels == ref_labels
    assert enc["tokens"] == ref_num_tokens
    assert enc["supervised_tokens"] == ref_loss_tokens

    # Check supervised text contains historical <think>, tool_call, final turn, and <|im_end|>,
    # and strictly excludes system, user, tool, header, and loss=False turn!
    sup_tokens = [tok_id for tok_id in got_labels if tok_id != -100]
    sup_decoded = tok.decode(sup_tokens, skip_special_tokens=False)
    assert "Let me inspect Main.lean before writing a proof." in sup_decoded
    assert "cat Main.lean" in sup_decoded
    assert "simp solves it directly." in sup_decoded
    assert "All done." in sup_decoded
    assert "<|im_end|>" in sup_decoded
    assert "You are a Lean 4 prover." not in sup_decoded
    assert "theorem t : 1 + 1 = 2 := by sorry" not in sup_decoded
    assert "Cut thinking turn that must NOT be trained." not in sup_decoded
    assert "<|im_start|>assistant" not in sup_decoded

    # Verify cumulative prefix fallback (without return_offsets_mapping) matches identically
    class _SlowLikeWrapper:
        chat_template = proc.chat_template

        def apply_chat_template(self, *args: Any, **kwargs: Any) -> str:
            return proc.apply_chat_template(*args, **kwargs)

        def __call__(self, **kwargs: Any) -> dict[str, Any]:
            if kwargs.get("return_offsets_mapping"):
                raise TypeError("slow tokenizer does not support offset_mapping")
            return proc(**kwargs)

    enc_slow = fsdp_sft.encode_node_sft_example(
        row,
        _SlowLikeWrapper(),
        vision=False,
        max_length=8192,
        family=family,
        reasoning_effort="low",
    )
    assert enc_slow["full"]["input_ids"][0].tolist() == ref_ids
    assert enc_slow["full"]["labels"][0].tolist() == ref_labels

    # Verify --sft-all-turns supervises all assistant turns when loss metadata is omitted
    row_no_loss = {
        "id": "no-loss-meta",
        "messages": [{k: v for k, v in m.items() if k != "loss"} for m in row["messages"]],
    }
    enc_last_only = fsdp_sft.encode_node_sft_example(
        row_no_loss, proc, vision=False, max_length=8192, family=family, sft_all_turns=False
    )
    enc_all_turns = fsdp_sft.encode_node_sft_example(
        row_no_loss, proc, vision=False, max_length=8192, family=family, sft_all_turns=True
    )
    assert enc_all_turns["supervised_tokens"] > enc_last_only["supervised_tokens"]
    dec_last_only = tok.decode(
        [t for t in enc_last_only["full"]["labels"][0].tolist() if t != -100],
        skip_special_tokens=False,
    )
    assert "Let me inspect Main.lean" not in dec_last_only
    assert "simp solves it directly." in dec_last_only


# ---------------------------------------------------------------------------
# 4. --full-ft, sharded checkpointing (zero full opt gather), & save_on_cpu()
# ---------------------------------------------------------------------------


def test_full_ft_fsdp2_sharded_checkpoint_and_save_on_cpu_without_full_opt_gather(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    import torch.distributed as dist
    from safetensors.torch import load_file
    from torch.distributed.device_mesh import init_device_mesh
    from transformers import AutoModelForCausalLM
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    model_dir = tmp_path / "tiny_qwen35_text"
    model_dir.mkdir()
    cfg = Qwen3_5TextConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        linear_conv_kernel_dim=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        vocab_size=64,
        tie_word_embeddings=True,
    )
    cfg.save_pretrained(model_dir)
    with torch.device("cpu"):
        init_m = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa")
    _make_safetensors_file(
        model_dir / "model.safetensors",
        {
            k: v.detach().to(torch.bfloat16).contiguous()
            for k, v in init_m.state_dict().items()
            if k != "lm_head.weight"
        },
    )

    if dist.is_initialized():
        dist.destroy_process_group()
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(_free_port())
    dist.init_process_group("gloo", rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1,))
        built = fsdp_loader.build_fsdp2_lora_model(
            model_dir,
            mesh=mesh,
            device=torch.device("cpu"),
            gradient_checkpointing=True,
            model_family="qwen3_5",
            rank=0,
            full_ft=True,
        )
        assert built["full_ft"] is True
        assert built["target_modules"] == []
        assert built["lora_rank"] == 0
        assert built["lora_alpha"] == 0
        model = built["model"]
        assert not hasattr(model, "peft_config")
        assert len(built["trainable"]) > 0
        assert all(".lora_" not in n for n in built["trainable"])

        opt = torch.optim.AdamW(built["trainable"].values(), lr=1e-3, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda _s: 1.0)

        # Run 1 synthetic backward+step so optimizer moments are populated
        inp = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        logits = model(input_ids=inp, use_cache=False).logits
        loss = logits.float().square().mean()
        loss.backward()
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)

        # Guard: _gather_fsdp_optimizer_state_dict MUST NEVER be called under full_ft=True
        monkeypatch.setattr(
            fsdp_loader,
            "_gather_fsdp_optimizer_state_dict",
            lambda *_a, **_kw: (_ for _ in ()).throw(
                AssertionError("_gather_fsdp_optimizer_state_dict must not be called in full_ft")
            ),
        )

        identity = {"workflow": "node_sft_rft", "model_family": "qwen3_5", "full_ft": True}
        state = {"global_step": 1, "input_tokens": 4, "supervised_tokens": 3}
        ckpt_root = tmp_path / "ckpts"
        ckpt_dir, meta = fsdp_loader.save_fsdp_sft_checkpoint(
            ckpt_root,
            step=1,
            model=model,
            optimizer=opt,
            scheduler=sched,
            state=state,
            identity=identity,
            rank=0,
            world_size=1,
            full_ft=True,
        )
        assert meta["full_ft"] is True
        assert (ckpt_dir / "shards" / "rank_0000_model.pt").is_file()
        assert (ckpt_dir / "shards" / "rank_0000_opt.pt").is_file()
        assert not (ckpt_dir / "optimizer.pt").exists()

        inspected = fsdp_loader.inspect_fsdp_sft_checkpoint(ckpt_dir, expected_identity=identity)
        assert inspected["state"] == state

        # Snapshot saved parameter tensor, zero model & opt, then verify exact resume!
        saved_embed = model.model.embed_tokens.weight.to_local().detach().clone()
        with torch.no_grad():
            for p in built["trainable"].values():
                p.to_local().zero_()
            for group in opt.param_groups:
                for p in group["params"]:
                    if p in opt.state:
                        for v in opt.state[p].values():
                            if hasattr(v, "to_local"):
                                v.to_local().zero_()

        loaded = fsdp_loader.load_fsdp_sft_checkpoint(
            ckpt_dir,
            model=model,
            optimizer=opt,
            scheduler=sched,
            expected_identity=identity,
            device=torch.device("cpu"),
            rank=0,
            world_size=1,
            full_ft=True,
        )
        assert loaded["state"] == state
        assert torch.equal(model.model.embed_tokens.weight.to_local(), saved_embed)

        # Tamper detection on shard file fails closed via streaming SHA-256
        shard_path = ckpt_dir / "shards" / "rank_0000_opt.pt"
        orig_bytes = shard_path.read_bytes()
        shard_path.write_bytes(orig_bytes[:-1] + bytes([orig_bytes[-1] ^ 0xFF]))
        with pytest.raises(CheckpointError, match="integrity check failed"):
            fsdp_loader.inspect_fsdp_sft_checkpoint(ckpt_dir, expected_identity=identity)
        shard_path.write_bytes(orig_bytes)

        # Guarded save_on_cpu() HF export (single shard & multi-shard index)
        hf_single = fsdp_loader.save_on_cpu(
            model, tmp_path / "hf_single", config=cfg, rank=0, overwrite=True
        )
        assert (hf_single / "model.safetensors").is_file()
        assert (hf_single / "config.json").is_file()
        sd_single = load_file(str(hf_single / "model.safetensors"))
        assert "model.embed_tokens.weight" in sd_single
        assert "lm_head.weight" not in sd_single  # tied weight deduplicated cleanly

        hf_sharded = fsdp_loader.save_on_cpu(
            model,
            tmp_path / "hf_sharded",
            config=cfg,
            rank=0,
            overwrite=True,
            max_shard_bytes=1024,
        )
        assert (hf_sharded / "model.safetensors.index.json").is_file()
        idx_doc = json.loads((hf_sharded / "model.safetensors.index.json").read_text())
        assert len(set(idx_doc["weight_map"].values())) > 1
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


# ---------------------------------------------------------------------------
# 5. CLI cap bumps, new flags, and backwards-compatible defaults
# ---------------------------------------------------------------------------


def test_fsdp_sft_cli_cap_bumps_and_new_flags(tmp_path: Path) -> None:
    base = ["--model", "Qwen/Qwen3.8-27B", "--output-dir", str(tmp_path / "out")]

    defaults = fsdp_sft.arguments(base)
    assert defaults.max_length == 12288
    assert defaults.lora_rank == 16
    assert defaults.lora_alpha == 32
    assert defaults.full_ft is False
    assert defaults.sft_all_turns is False
    assert defaults.save_on_cpu is None
    assert defaults.gradient_checkpointing is True

    bumped = fsdp_sft.arguments(
        base
        + [
            "--max-length",
            "262144",
            "--lora-rank",
            "512",
            "--lora-alpha",
            "2048",
            "--full-ft",
            "--sft-all-turns",
            "--save-on-cpu",
            "--no-gradient-checkpointing",
        ]
    )
    assert bumped.max_length == 262144
    assert bumped.lora_rank == 512
    assert bumped.lora_alpha == 2048
    assert bumped.full_ft is True
    assert bumped.sft_all_turns is True
    assert bumped.save_on_cpu is True
    assert bumped.gradient_checkpointing is False

    for bad_flag, bad_val in (
        ("--max-length", "262145"),
        ("--lora-rank", "513"),
        ("--lora-alpha", "2049"),
    ):
        with pytest.raises(SystemExit):
            fsdp_sft.arguments(base + [bad_flag, bad_val])

    # --full-ft and --init-adapter are mutually exclusive
    with pytest.raises(SystemExit):
        fsdp_sft.arguments(base + ["--full-ft", "--init-adapter", str(tmp_path / "ad")])


# ---------------------------------------------------------------------------
# 6. Gate 2 Regressions: world_size=2 save_on_cpu() tied dedup & --pack-sequences
# ---------------------------------------------------------------------------


def _gloo_worker_save_on_cpu_world2(
    rank: int,
    port: int,
    model_dir_str: str,
    hf_out_str: str,
    diag_path_str: str,
) -> None:
    import torch
    import torch.distributed as dist
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
    from torch.distributed.device_mesh import init_device_mesh
    from transformers import AutoConfig

    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
    )
    try:
        mesh = init_device_mesh("cpu", (2,))
        cfg = AutoConfig.from_pretrained(model_dir_str, local_files_only=True)
        built = fsdp_loader.build_fsdp2_lora_model(
            model_dir_str,
            mesh=mesh,
            device=torch.device("cpu"),
            gradient_checkpointing=False,
            model_family="qwen3_5",
            rank=rank,
            full_ft=True,
        )
        model = built["model"]
        # Confirm world_size=2 FSDP2 CPU offload allocates distinct data_ptrs on rank 0
        # for tied embed_tokens.weight and lm_head.weight while keeping equal values.
        full_sd = get_model_state_dict(
            model,
            options=StateDictOptions(full_state_dict=True, cpu_offload=True),
        )
        if rank == 0:
            emb_t = full_sd["model.embed_tokens.weight"]
            head_t = full_sd["lm_head.weight"]
            Path(diag_path_str).write_text(
                json.dumps(
                    {
                        "both_present": True,
                        "distinct_ptrs": emb_t.untyped_storage().data_ptr()
                        != head_t.untyped_storage().data_ptr(),
                        "values_equal": bool(torch.equal(emb_t, head_t)),
                    }
                ),
                encoding="utf-8",
            )
        dist.barrier()
        fsdp_loader.save_on_cpu(
            model,
            Path(hf_out_str),
            config=cfg,
            rank=rank,
            overwrite=True,
        )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_save_on_cpu_world_size_2_gloo_dedups_tied_lm_head(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    import torch.multiprocessing as mp
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    model_dir = tmp_path / "tiny_qwen35_w2"
    model_dir.mkdir()
    cfg = Qwen3_5TextConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        linear_conv_kernel_dim=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        vocab_size=64,
        tie_word_embeddings=True,
    )
    cfg.save_pretrained(model_dir)
    with torch.device("cpu"):
        init_m = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa")
    orig_sd = {
        k: v.detach().to(torch.bfloat16).contiguous()
        for k, v in init_m.state_dict().items()
        if k != "lm_head.weight"
    }
    _make_safetensors_file(model_dir / "model.safetensors", orig_sd)

    hf_out = tmp_path / "hf_world2"
    diag_path = tmp_path / "diag.json"
    port = _free_port()
    mp.spawn(
        _gloo_worker_save_on_cpu_world2,
        args=(port, str(model_dir), str(hf_out), str(diag_path)),
        nprocs=2,
        join=True,
    )

    diag = json.loads(diag_path.read_text(encoding="utf-8"))
    assert diag["both_present"] is True
    assert diag["values_equal"] is True
    assert diag["distinct_ptrs"] is True

    saved_sd = load_file(str(hf_out / "model.safetensors"))
    assert "model.embed_tokens.weight" in saved_sd
    assert "lm_head.weight" not in saved_sd
    assert torch.equal(saved_sd["model.embed_tokens.weight"], orig_sd["model.embed_tokens.weight"])

    # Untied configs must still keep lm_head.weight even if tensor values match
    untied_shards = fsdp_loader._dedup_and_shard_hf_state_dict(
        {
            "model.embed_tokens.weight": orig_sd["model.embed_tokens.weight"].clone(),
            "lm_head.weight": orig_sd["model.embed_tokens.weight"].clone(),
        },
        tie_word_embeddings=False,
    )
    assert "lm_head.weight" in untied_shards[0]
    assert "model.embed_tokens.weight" in untied_shards[0]


def test_pack_sequences_messages_omitted_split_and_parquet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    tok = _build_bpe_chat_tokenizer()
    proc = _SyntheticQwen35ChatProcessor(tok)
    family = resolve_model_family("qwen3_5")

    train_row_1 = {
        "key": "goedel-train-1",
        "messages": [
            {"role": "user", "content": "Prove 1 + 1 = 2."},
            {
                "role": "assistant",
                "reasoning_content": "trivial",
                "content": "by rfl",
                "loss": "all",
            },
        ],
    }
    train_row_2 = {
        "key": "goedel-train-2",
        "messages": [
            {"role": "user", "content": "Prove 2 + 2 = 4."},
            {
                "role": "assistant",
                "reasoning_content": "also trivial",
                "content": "by decide",
                "loss": "all",
            },
        ],
    }
    explicit_eval_in_train = {
        "key": "goedel-eval-explicit",
        "split": "eval",
        "messages": [
            {"role": "user", "content": "Must not train (explicit eval)."},
            {"role": "assistant", "content": "excluded", "loss": "all"},
        ],
    }
    eval_file_row = {
        "key": "goedel-eval-file",
        "messages": [
            {"role": "user", "content": "Must not train (from eval file)."},
            {"role": "assistant", "content": "eval only", "loss": "all"},
        ],
    }

    # Verify strict legacy rejection when omitting split without messages
    assert fsdp_sft._pack_row_is_train({"id": "leg-1", "prompt": "hi", "target": "ok"}) is False
    assert (
        fsdp_sft._pack_row_is_train(
            {"id": "leg-2", "prompt": "hi", "target": "ok", "split": "train"}
        )
        is True
    )
    assert fsdp_sft._pack_row_is_train(train_row_1) is True
    assert fsdp_sft._pack_row_is_train(explicit_eval_in_train) is False

    # 1. JSONL directory with Goedel-V3 rows omitting "split"
    jsonl_dir = tmp_path / "jsonl_data"
    jsonl_dir.mkdir()
    (jsonl_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(r) for r in (train_row_1, train_row_2, explicit_eval_in_train)) + "\n",
        encoding="utf-8",
    )
    (jsonl_dir / "eval.jsonl").write_text(
        json.dumps(eval_file_row) + "\n",
        encoding="utf-8",
    )
    loaded_train, loaded_eval, _ = load_rows(jsonl_dir, vision=False)
    assert len(loaded_train) == 2
    assert len(loaded_eval) == 2

    out_jsonl = tmp_path / "out_jsonl"
    pack_paths, pack_filter = fsdp_sft._resolve_pack_sequence_sources(
        jsonl_dir,
        rows=loaded_train,
        output_dir=out_jsonl,
        rank=0,
    )
    assert pack_paths == [jsonl_dir / "train.jsonl"]

    def _encode_raw(raw_row: dict[str, Any]) -> dict[str, Any]:
        rc = normalize_messages_sft_row(dict(raw_row))
        enc = fsdp_sft.encode_node_sft_example(
            rc, proc, vision=False, max_length=2048, family=family, sft_all_turns=True
        )
        return {
            "id": str(rc["id"]),
            "input_ids": enc["full"]["input_ids"][0].tolist(),
            "labels": enc["full"]["labels"][0].tolist(),
        }

    stream_jsonl = PackedSequenceStream(
        pack_paths,
        2048,
        seed=11,
        encode_fn=_encode_raw,
        row_filter=pack_filter,
    )
    packs = stream_jsonl.take_packs(1)
    assert len(packs) == 1
    assert set(packs[0]["doc_ids"]) == {str(r["id"]) for r in loaded_train}

    # 2. Parquet directory with Goedel-V3 rows omitting "split"
    pq_dir = tmp_path / "pq_data"
    pq_dir.mkdir()
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq

        pq.write_table(pa.Table.from_pylist([train_row_1, train_row_2]), pq_dir / "train.parquet")
        pq.write_table(pa.Table.from_pylist([eval_file_row]), pq_dir / "eval.parquet")
    except ImportError:
        import types

        (pq_dir / "train.parquet").write_text(
            json.dumps([train_row_1, train_row_2]), encoding="utf-8"
        )
        (pq_dir / "eval.parquet").write_text(json.dumps([eval_file_row]), encoding="utf-8")

        class _FakeBatch:
            def __init__(self, rows: list[dict[str, Any]]) -> None:
                self._rows = rows

            def to_pylist(self) -> list[dict[str, Any]]:
                return list(self._rows)

        class _FakeParquetFile:
            def __init__(self, path: Path | str) -> None:
                self._rows = json.loads(Path(path).read_text(encoding="utf-8"))

            def iter_batches(self, batch_size: int = 1024):
                for idx in range(0, len(self._rows), batch_size):
                    yield _FakeBatch(self._rows[idx : idx + batch_size])

        fake_pq = types.ModuleType("pyarrow.parquet")
        fake_pq.read_table = lambda path: _FakeBatch(  # type: ignore[attr-defined]
            json.loads(Path(path).read_text(encoding="utf-8"))
        )
        fake_pq.ParquetFile = _FakeParquetFile  # type: ignore[attr-defined]
        fake_pa = types.ModuleType("pyarrow")
        fake_pa.parquet = fake_pq  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "pyarrow", fake_pa)
        monkeypatch.setitem(sys.modules, "pyarrow.parquet", fake_pq)

    loaded_pq_train, loaded_pq_eval, _ = load_rows(pq_dir, vision=False)
    assert len(loaded_pq_train) == 2
    assert len(loaded_pq_eval) == 1

    out_pq = tmp_path / "out_pq"
    pq_pack_paths, pq_pack_filter = fsdp_sft._resolve_pack_sequence_sources(
        pq_dir,
        rows=loaded_pq_train,
        output_dir=out_pq,
        rank=0,
    )
    stream_pq = PackedSequenceStream(
        pq_pack_paths,
        2048,
        seed=11,
        encode_fn=_encode_raw,
        row_filter=pq_pack_filter,
    )
    pq_packs = stream_pq.take_packs(1)
    assert len(pq_packs) == 1
    assert set(pq_packs[0]["doc_ids"]) == {str(r["id"]) for r in loaded_pq_train}


# ---------------------------------------------------------------------------
# 7. --activation-offload & --fsdp-cpu-offload toggles + export parity
# ---------------------------------------------------------------------------


def test_activation_offload_and_fsdp_cpu_offload_cli_and_fsdp2_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import nlop
    import nlop.node_lora

    assert len(nlop.__all__) == 142
    assert len(nlop.node_lora.__all__) == 74

    base = ["--model", "Qwen/Qwen3.8-27B", "--output-dir", str(tmp_path / "out_cli")]
    defaults = fsdp_sft.arguments(base)
    assert defaults.activation_offload is False
    assert defaults.fsdp_cpu_offload is False

    enabled = fsdp_sft.arguments(base + ["--activation-offload", "--fsdp-cpu-offload"])
    assert enabled.activation_offload is True
    assert enabled.fsdp_cpu_offload is True

    disabled = fsdp_sft.arguments(
        base + ["--activation-offload", "--no-activation-offload", "--no-fsdp-cpu-offload"]
    )
    assert disabled.activation_offload is False
    assert disabled.fsdp_cpu_offload is False

    torch = pytest.importorskip("torch")
    import torch.distributed as dist
    import torch.distributed.fsdp as fsdp_mod
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import CPUOffloadPolicy
    from transformers import AutoModelForCausalLM
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    model_dir = tmp_path / "tiny_qwen35_offload"
    model_dir.mkdir()
    cfg = Qwen3_5TextConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        linear_conv_kernel_dim=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        vocab_size=64,
        tie_word_embeddings=True,
    )
    cfg.save_pretrained(model_dir)
    with torch.device("cpu"):
        init_m = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa")
    _make_safetensors_file(
        model_dir / "model.safetensors",
        {
            k: v.detach().to(torch.bfloat16).contiguous()
            for k, v in init_m.state_dict().items()
            if k != "lm_head.weight"
        },
    )

    if dist.is_initialized():
        dist.destroy_process_group()
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(_free_port())
    dist.init_process_group("gloo", rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1,))
        orig_fully_shard = fsdp_mod.fully_shard
        recorded_offload: list[Any] = []

        def _spy_fully_shard(mod: Any, *args: Any, **kwargs: Any) -> Any:
            recorded_offload.append(kwargs.get("offload_policy", "OMITTED"))
            return orig_fully_shard(mod, *args, **kwargs)

        monkeypatch.setattr(fsdp_mod, "fully_shard", _spy_fully_shard)

        # Default cpu_offload=False omits offload_policy completely
        built_off = fsdp_loader.build_fsdp2_lora_model(
            model_dir,
            mesh=mesh,
            device=torch.device("cpu"),
            gradient_checkpointing=True,
            model_family="qwen3_5",
            rank=0,
            full_ft=True,
            cpu_offload=False,
        )
        assert built_off["cpu_offload"] is False
        assert recorded_offload and all(pol == "OMITTED" for pol in recorded_offload)

        # cpu_offload=True passes CPUOffloadPolicy(pin_memory=True) to every fully_shard()
        recorded_offload.clear()
        built_on = fsdp_loader.build_fsdp2_lora_model(
            model_dir,
            mesh=mesh,
            device=torch.device("cpu"),
            gradient_checkpointing=True,
            model_family="qwen3_5",
            rank=0,
            full_ft=True,
            cpu_offload=True,
        )
        assert built_on["cpu_offload"] is True
        assert recorded_offload and all(
            isinstance(pol, CPUOffloadPolicy) and pol.pin_memory is True for pol in recorded_offload
        )

        # Verify forward + backward + _clip_grad_norm(cpu_offload=True) + AdamW + checkpoint + save_on_cpu
        m = built_on["model"]
        opt = torch.optim.AdamW(built_on["trainable"].values(), lr=1e-3, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda _s: 1.0)
        inp = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        logits = m(input_ids=inp, use_cache=False).logits
        loss = logits.float().square().mean()
        loss.backward()
        gnorm = fsdp_sft._clip_grad_norm(
            list(built_on["trainable"].values()),
            1.0,
            cpu_offload=True,
            device=torch.device("cpu"),
        )
        assert gnorm > 0.0
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)

        ckpt_dir, _meta = fsdp_loader.save_fsdp_sft_checkpoint(
            tmp_path / "ckpts_cpu_offload",
            step=1,
            model=m,
            optimizer=opt,
            scheduler=sched,
            state={"global_step": 1},
            identity={"workflow": "node_sft_rft", "full_ft": True},
            rank=0,
            world_size=1,
            full_ft=True,
        )
        assert (ckpt_dir / "shards" / "rank_0000_model.pt").is_file()
        hf_dir = fsdp_loader.save_on_cpu(
            m, tmp_path / "hf_cpu_offload", config=cfg, rank=0, overwrite=True
        )
        assert (hf_dir / "model.safetensors").is_file()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_activation_offload_wraps_only_forward_not_backward(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    import torch.distributed as dist
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    tok = _build_bpe_chat_tokenizer()
    proc = _SyntheticQwen35ChatProcessor(tok)

    model_dir = tmp_path / "mock_qwen35"
    model_dir.mkdir()
    cfg = Qwen3_5TextConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        linear_conv_kernel_dim=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        vocab_size=64,
        tie_word_embeddings=True,
    )
    cfg.save_pretrained(model_dir)

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    train_row = {
        "id": "t1",
        "split": "train",
        "messages": [
            {"role": "user", "content": "Prove 1+1=2"},
            {"role": "assistant", "content": "by rfl", "loss": "all"},
        ],
    }
    eval_row = {
        "id": "e1",
        "split": "eval",
        "messages": [
            {"role": "user", "content": "Prove 2+2=4"},
            {"role": "assistant", "content": "by rfl", "loss": "all"},
        ],
    }
    (data_dir / "train.jsonl").write_text(json.dumps(train_row) + "\n", encoding="utf-8")
    (data_dir / "eval.jsonl").write_text(json.dumps(eval_row) + "\n", encoding="utf-8")

    class _TinyMod(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(4, dtype=torch.float32))

    tiny_model = _TinyMod()
    events: list[str] = []

    def _fake_loss_fn(*_args: Any, **_kwargs: Any) -> Any:
        events.append("forward")
        t = (tiny_model.w**2).sum()

        class _LossProxy:
            def __init__(self, inner: Any) -> None:
                self._inner = inner

            def detach(self) -> Any:
                return self._inner.detach()

            def __mul__(self, other: Any) -> "_LossProxy":
                return _LossProxy(self._inner * other)

            def nan_to_num(self, val: float = 0.0) -> "_LossProxy":
                return _LossProxy(self._inner.nan_to_num(val))

            def backward(self) -> None:
                events.append("backward")
                self._inner.backward()

            @property
            def shape(self) -> Any:
                return self._inner.shape

            @property
            def dtype(self) -> Any:
                return self._inner.dtype

            def item(self) -> float:
                return float(self._inner.item())

            def isfinite(self) -> Any:
                return torch.isfinite(self._inner)

        proxy = _LossProxy(t)
        return proxy

    orig_isfinite = torch.isfinite
    monkeypatch.setattr(
        torch,
        "isfinite",
        lambda x: x.isfinite() if hasattr(x, "_inner") else orig_isfinite(x),
    )

    class _SpySaveOnCpu:
        def __init__(self, *, pin_memory: bool = False, **_kw: Any) -> None:
            events.append(f"enter_save_on_cpu(pin_memory={pin_memory})")

        def __enter__(self) -> "_SpySaveOnCpu":
            return self

        def __exit__(self, *_args: Any) -> None:
            events.append("exit_save_on_cpu")

    monkeypatch.setattr(torch.autograd.graph, "save_on_cpu", _SpySaveOnCpu)
    monkeypatch.setattr(fsdp_sft, "completion_only_ce_loss_fsdp", _fake_loss_fn)
    monkeypatch.setattr(
        fsdp_sft,
        "evaluate_fsdp_sft",
        lambda *_a, **_kw: {"loss": 1.0, "perplexity": 2.71, "supervised_tokens": 2, "examples": 1},
    )
    monkeypatch.setattr(
        fsdp_sft,
        "_init_distributed",
        lambda: (0, 0, 1, torch.device("cpu"), None, False),
    )
    monkeypatch.setattr(
        fsdp_sft,
        "build_fsdp2_lora_model",
        lambda *_a, **kw: {
            "model": tiny_model,
            "config": cfg,
            "family": resolve_model_family("qwen3_5"),
            "loader_spec": fsdp_loader.get_node_loader_spec("qwen3_5"),
            "target_modules": [],
            "trainable": {"w": tiny_model.w},
            "full_ft": bool(kw.get("full_ft", False)),
            "lora_rank": 0,
            "lora_alpha": 0,
            "lora_targets_preset": "full_ft",
            "attn_implementation": "sdpa",
            "vision_attn_implementation": None,
            "kda_patched": False,
            "trust_remote_code": False,
            "allow_vision_lora": False,
            "vision_lora_scope": None,
            "ple_cpu_offload": False,
            "cpu_offload": bool(kw.get("cpu_offload", False)),
            "load_stats": {},
        },
    )
    monkeypatch.setattr(fsdp_sft, "save_on_cpu", lambda *_a, **kw: tmp_path / "hf_out")
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, op=None: tensor, raising=False)
    monkeypatch.setattr(dist, "barrier", lambda: None, raising=False)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda _s: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda _d=None: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _d=None: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda _d=None: 0)

    import transformers

    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        classmethod(lambda cls, *_a, **_kw: cfg),
    )
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        classmethod(lambda cls, *_a, **_kw: proc),
    )

    out_dir = tmp_path / "exp_act_offload"
    args = fsdp_sft.arguments(
        [
            "--model",
            str(model_dir),
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(out_dir),
            "--steps",
            "1",
            "--batch-size",
            "1",
            "--full-ft",
            "--activation-offload",
        ]
    )
    metrics = fsdp_sft.experiment(args)
    assert events == [
        "enter_save_on_cpu(pin_memory=True)",
        "forward",
        "exit_save_on_cpu",
        "backward",
    ]
    assert metrics["activation_offload"] is True
    assert metrics["fsdp_cpu_offload"] is False
    cfg_written = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg_written["activation_offload"] is True
    assert cfg_written["fsdp_cpu_offload"] is False

    # Disabled: save_on_cpu context manager MUST NOT be entered
    events.clear()
    out_dir_off = tmp_path / "exp_no_offload"
    args_off = fsdp_sft.arguments(
        [
            "--model",
            str(model_dir),
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(out_dir_off),
            "--steps",
            "1",
            "--batch-size",
            "1",
            "--full-ft",
        ]
    )
    metrics_off = fsdp_sft.experiment(args_off)
    assert events == ["forward", "backward"]
    assert metrics_off["activation_offload"] is False
    assert metrics_off["fsdp_cpu_offload"] is False


def test_fsdp_cpu_offload_materializes_params_on_cpu_and_buffers_on_compute_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression test for SG3-v3 startup crash: cpu_offload=True must materialize FSDP2
    parameters (including root-wrapped visual.patch_embed) via to_empty(device='cpu'),
    keep buffers on the compute device, and pass FSDP2 _validate_cpu_offload_params.
    """
    torch = pytest.importorskip("torch")
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from transformers import AutoModelForImageTextToText
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config

    vlm_dir = tmp_path / "tiny_qwen35_vlm"
    vlm_dir.mkdir()
    vlm_cfg = Qwen3_5Config(
        text_config={
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "linear_conv_kernel_dim": 2,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_num_key_heads": 1,
            "linear_num_value_heads": 2,
            "vocab_size": 64,
            "tie_word_embeddings": True,
        },
        vision_config={
            "hidden_size": 16,
            "intermediate_size": 32,
            "depth": 1,
            "num_heads": 2,
            "patch_size": 2,
            "in_channels": 3,
            "out_hidden_size": 16,
            "spatial_merge_size": 1,
        },
        tie_word_embeddings=True,
    )
    vlm_cfg.save_pretrained(vlm_dir)
    with torch.device("cpu"):
        init_vlm = AutoModelForImageTextToText.from_config(vlm_cfg, attn_implementation="sdpa")
    _make_safetensors_file(
        vlm_dir / "model.safetensors",
        {
            k: v.detach().to(torch.bfloat16).contiguous()
            for k, v in init_vlm.state_dict().items()
            if k != "lm_head.weight"
        },
    )

    if dist.is_initialized():
        dist.destroy_process_group()
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(_free_port())
    dist.init_process_group("gloo", rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1,))

        # 1. Verify simulated CUDA compute device: to_empty gets CPU, buffers target CUDA
        to_empty_devices: list[torch.device] = []
        buffer_target_devices: list[torch.device] = []
        loader_target_devices: list[torch.device] = []

        orig_to_empty = torch.nn.Module.to_empty

        def _spy_to_empty(self_mod: Any, *, device: Any, recurse: bool = True) -> Any:
            to_empty_devices.append(torch.device(device))
            return orig_to_empty(self_mod, device=device, recurse=recurse)

        def _spy_move_buffers(root_mod: Any, target_dev: Any) -> int:
            buffer_target_devices.append(torch.device(target_dev))
            # Keep buffers on CPU in this CUDA-less macOS test while recording exact target_dev
            return sum(1 for _ in root_mod.buffers())

        def _spy_load_weights(
            model: Any, ckpt_dir: Any, *, device: Any, config: Any = None, rank: int = 0
        ) -> dict[str, Any]:
            loader_target_devices.append(torch.device(device))
            return {"tensors_loaded": 0}

        import dataclasses

        spec = fsdp_loader.get_node_loader_spec("qwen3_5")
        spy_spec = dataclasses.replace(spec, load_weights_into_fsdp2=_spy_load_weights)
        monkeypatch.setattr(torch.nn.Module, "to_empty", _spy_to_empty)
        monkeypatch.setattr(fsdp_loader, "_move_module_buffers_to_device", _spy_move_buffers)
        monkeypatch.setattr(fsdp_loader, "get_node_loader_spec", lambda _fam: spy_spec)

        fake_cuda = torch.device("cuda", 0)
        built_sim = fsdp_loader.build_fsdp2_lora_model(
            vlm_dir,
            mesh=mesh,
            device=fake_cuda,
            gradient_checkpointing=True,
            model_family="qwen3_5",
            rank=0,
            full_ft=True,
            cpu_offload=True,
        )
        assert built_sim["cpu_offload"] is True
        assert to_empty_devices == [torch.device("cpu")]
        assert buffer_target_devices == [fake_cuda, fake_cuda]
        assert loader_target_devices == [fake_cuda]
        # Every parameter including root-wrapped visual.patch_embed.proj.weight is on CPU
        for pname, p in built_sim["model"].named_parameters():
            assert p.device.type == "cpu", f"{pname} unexpectedly on {p.device}"

        # Restore original hooks for real end-to-end VLM FSDP2 Gloo run
        monkeypatch.undo()

        # 2. Real end-to-end VLM build + forward (triggers FSDP2 _validate_cpu_offload_params)
        #    + activation_offload forward-only wrapping + backward + _clip_grad_norm + AdamW
        built_real = fsdp_loader.build_fsdp2_lora_model(
            vlm_dir,
            mesh=mesh,
            device=torch.device("cpu"),
            gradient_checkpointing=True,
            model_family="qwen3_5",
            rank=0,
            full_ft=True,
            cpu_offload=True,
        )
        vlm = built_real["model"]
        assert all(p.device.type == "cpu" for p in vlm.parameters())
        assert any(getattr(b, "device", None) == torch.device("cpu") for b in vlm.buffers())

        opt = torch.optim.AdamW(built_real["trainable"].values(), lr=1e-3, weight_decay=0.0)
        inp = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        with torch.autograd.graph.save_on_cpu(pin_memory=True):
            out = vlm(input_ids=inp, use_cache=False)
            loss = out.logits.float().square().mean()
        loss.backward()
        gnorm = fsdp_sft._clip_grad_norm(
            list(built_real["trainable"].values()),
            1.0,
            cpu_offload=True,
            device=torch.device("cpu"),
        )
        assert gnorm > 0.0
        opt.step()
        opt.zero_grad(set_to_none=True)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_gather_dtensor_to_cpu_handles_cuda_mesh_cpu_offloaded_dtensors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CPU-offloaded DTensors on a cuda-typed mesh must stage onto the compute device before
    .full_tensor() inside gather_peft_lora_state_dict, _gather_fsdp_optimizer_state_dict,
    and save_fsdp_sft_checkpoint.
    """
    torch = pytest.importorskip("torch")
    import torch.distributed.tensor as dt_mod
    from peft import LoraConfig

    class _FakeMesh:
        device_type = "cuda"

    class _FakeCudaMeshDTensor:
        def __init__(self, local: Any, dev_type: str = "cpu") -> None:
            self._local = local
            self.device = torch.device(dev_type)
            self.device_mesh = _FakeMesh()
            self.placements = ("Shard(0)",)
            self.shape = local.shape
            self._stride = local.stride()

        def to_local(self) -> Any:
            return self._local

        def stride(self) -> tuple[int, ...]:
            return self._stride

        def full_tensor(self) -> Any:
            if self.device.type == "cpu" and self.device_mesh.device_type == "cuda":
                raise RuntimeError("No backend type associated with device type cpu")
            return self._local.detach().clone()

    staged_devices: list[str] = []
    orig_tensor_to = torch.Tensor.to

    def _mock_to(self_t: Any, *args: Any, **kwargs: Any) -> Any:
        dev = kwargs.get("device", args[0] if args else None)
        if dev is not None and str(dev).startswith("cuda"):
            staged_devices.append(str(dev))
            return self_t.detach().clone()
        return orig_tensor_to(self_t, *args, **kwargs)

    class _StagedDTensor:
        @staticmethod
        def from_local(
            local_t: Any,
            mesh: Any,
            placements: Any,
            *,
            run_check: bool = False,
            shape: Any = None,
            stride: Any = None,
        ) -> _FakeCudaMeshDTensor:
            assert run_check is False
            assert mesh.device_type == "cuda"
            return _FakeCudaMeshDTensor(local_t, dev_type="cuda")

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.Tensor, "to", _mock_to)
    monkeypatch.setattr(dt_mod, "DTensor", _StagedDTensor)

    w_a = torch.tensor([[1.0, 2.0]], dtype=torch.float32)
    w_b = torch.tensor([[3.0], [4.0]], dtype=torch.float32)
    dt_a = _FakeCudaMeshDTensor(w_a, dev_type="cpu")
    dt_b = _FakeCudaMeshDTensor(w_b, dev_type="cpu")
    dt_a.requires_grad = True
    dt_b.requires_grad = True

    class _FakePeftModel:
        def __init__(self) -> None:
            self.peft_config = {"default": LoraConfig(r=1, lora_alpha=2, target_modules=["q_proj"])}

        def named_parameters(self):
            return [
                ("base_model.model.layers.0.self_attn.q_proj.lora_A.default.weight", dt_a),
                ("base_model.model.layers.0.self_attn.q_proj.lora_B.default.weight", dt_b),
            ]

    class _FakeOpt:
        param_groups = [{"params": [dt_a, dt_b]}]

        def state_dict(self) -> dict[str, Any]:
            return {
                "state": {
                    0: {
                        "step": torch.tensor(5.0),
                        "exp_avg": _FakeCudaMeshDTensor(w_a * 0.1, dev_type="cpu"),
                        "exp_avg_sq": _FakeCudaMeshDTensor(w_a * 0.01, dev_type="cpu"),
                    },
                    1: {
                        "step": torch.tensor(5.0),
                        "exp_avg": _FakeCudaMeshDTensor(w_b * 0.1, dev_type="cpu"),
                        "exp_avg_sq": _FakeCudaMeshDTensor(w_b * 0.01, dev_type="cpu"),
                    },
                },
                "param_groups": [{"params": [0, 1], "lr": 1e-4}],
            }

    class _FakeSched:
        def state_dict(self) -> dict[str, Any]:
            return {"last_epoch": 5}

    model = _FakePeftModel()
    opt = _FakeOpt()

    # Rank 0 gathers full CPU tensors; rank 1 participates in collective without returning payload
    gathered_lora_r0 = fsdp_loader.gather_peft_lora_state_dict(model, rank=0)
    gathered_lora_r1 = fsdp_loader.gather_peft_lora_state_dict(model, rank=1)
    assert gathered_lora_r1 == {}
    assert torch.equal(
        gathered_lora_r0["base_model.model.layers.0.self_attn.q_proj.lora_A.weight"], w_a
    )
    assert torch.equal(
        gathered_lora_r0["base_model.model.layers.0.self_attn.q_proj.lora_B.weight"], w_b
    )

    gathered_opt_r0 = fsdp_loader._gather_fsdp_optimizer_state_dict(opt, rank=0)
    gathered_opt_r1 = fsdp_loader._gather_fsdp_optimizer_state_dict(opt, rank=1)
    assert gathered_opt_r1 == {}
    assert torch.allclose(gathered_opt_r0["state"][0]["exp_avg"], w_a * 0.1)
    assert torch.allclose(gathered_opt_r0["state"][1]["exp_avg_sq"], w_b * 0.01)
    assert staged_devices and all(d.startswith("cuda") for d in staged_devices)

    ckpt_dir, _meta = fsdp_loader.save_fsdp_sft_checkpoint(
        tmp_path / "ckpt_lora_offload",
        step=5,
        model=model,
        optimizer=opt,
        scheduler=_FakeSched(),
        state={"global_step": 5},
        identity={"workflow": "node_sft_rft", "fsdp_cpu_offload": True},
        rank=0,
        world_size=2,
        full_ft=False,
    )
    assert (ckpt_dir / "adapter" / "adapter_model.safetensors").is_file()
    assert (ckpt_dir / "optimizer.pt").is_file()


def _gloo_worker_lora_cpu_offload_ckpt_resume_world2(
    rank: int,
    port: int,
    model_dir_str: str,
    ckpt_root_str: str,
    result_path_str: str,
) -> None:
    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
    )
    try:
        mesh = init_device_mesh("cpu", (2,))
        built = fsdp_loader.build_fsdp2_lora_model(
            model_dir_str,
            mesh=mesh,
            device=torch.device("cpu"),
            lora_rank=4,
            lora_alpha=8,
            gradient_checkpointing=True,
            model_family="qwen3_5",
            rank=rank,
            full_ft=False,
            cpu_offload=True,
        )
        model = built["model"]
        opt = torch.optim.AdamW(built["trainable"].values(), lr=1e-2, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambda _s: 1.0)

        inp = torch.tensor([[1 + rank, 2, 3, 4]], dtype=torch.long)
        loss = model(input_ids=inp, use_cache=False).logits.float().square().mean()
        loss.backward()
        fsdp_sft._clip_grad_norm(
            list(built["trainable"].values()), 1.0, cpu_offload=True, device=torch.device("cpu")
        )
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)

        identity = {"workflow": "node_sft_rft", "model_family": "qwen3_5"}
        ckpt_dir, _meta = fsdp_loader.save_fsdp_sft_checkpoint(
            Path(ckpt_root_str),
            step=1,
            model=model,
            optimizer=opt,
            scheduler=sched,
            state={"global_step": 1},
            identity=identity,
            rank=rank,
            world_size=2,
            full_ft=False,
        )
        dist.barrier()

        first_name, first_param = sorted(built["trainable"].items())[0]
        saved_local = first_param.to_local().detach().clone()
        saved_exp_avg = opt.state[first_param]["exp_avg"].to_local().detach().clone()

        with torch.no_grad():
            for p in built["trainable"].values():
                p.to_local().zero_()
                if p in opt.state:
                    for v in opt.state[p].values():
                        if hasattr(v, "to_local"):
                            v.to_local().zero_()

        loaded = fsdp_loader.load_fsdp_sft_checkpoint(
            ckpt_dir,
            model=model,
            optimizer=opt,
            scheduler=sched,
            expected_identity=identity,
            device=torch.device("cpu"),
            rank=rank,
            world_size=2,
            full_ft=False,
        )
        assert loaded["state"] == {"global_step": 1}
        restored_match = bool(
            torch.allclose(first_param.to_local(), saved_local, rtol=1e-6, atol=1e-6)
        )
        opt_match = bool(
            torch.allclose(
                opt.state[first_param]["exp_avg"].to_local(),
                saved_exp_avg,
                rtol=1e-6,
                atol=1e-6,
            )
        )
        if rank == 0:
            Path(result_path_str).write_text(
                json.dumps(
                    {
                        "param": first_name,
                        "restored_match": restored_match,
                        "opt_match": opt_match,
                    }
                ),
                encoding="utf-8",
            )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_lora_cpu_offload_world_size_2_save_and_resume_checkpoint(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    import torch.multiprocessing as mp
    from transformers import AutoModelForCausalLM
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    model_dir = tmp_path / "tiny_qwen35_lora_w2"
    model_dir.mkdir()
    cfg = Qwen3_5TextConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        linear_conv_kernel_dim=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        vocab_size=64,
        tie_word_embeddings=True,
    )
    cfg.save_pretrained(model_dir)
    with torch.device("cpu"):
        init_m = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa")
    _make_safetensors_file(
        model_dir / "model.safetensors",
        {
            k: v.detach().to(torch.bfloat16).contiguous()
            for k, v in init_m.state_dict().items()
            if k != "lm_head.weight"
        },
    )

    ckpt_root = tmp_path / "ckpts_w2_lora"
    result_path = tmp_path / "w2_resume.json"
    mp.spawn(
        _gloo_worker_lora_cpu_offload_ckpt_resume_world2,
        args=(_free_port(), str(model_dir), str(ckpt_root), str(result_path)),
        nprocs=2,
        join=True,
    )
    res = json.loads(result_path.read_text(encoding="utf-8"))
    assert res["restored_match"] is True
    assert res["opt_match"] is True


def test_p0_3_qwen35_tool_response_template_exact_token_parity() -> None:
    tok = _build_bpe_chat_tokenizer()
    proc = _SyntheticQwen35ChatProcessor(tok)

    # Multi-turn prefix ending just before assistant turn 1's tool call, then tool output containing
    # trailing newline and literal special-token text.
    body = '{"returncode":0,"output":"Main.lean compiled\\n<|im_end|>\\n"}'
    msgs = [
        {"role": "system", "content": "You are a Lean prover."},
        {"role": "user", "content": "Prove target."},
        {
            "role": "assistant",
            "reasoning_content": "Let me run bash.",
            "content": "",
            "tool_calls": [{"name": "bash", "arguments": {"command": "lean Main.lean"}}],
        },
        {"role": "tool", "name": "bash", "content": body},
    ]
    full_rendered = proc.apply_chat_template(
        msgs,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
        preserve_thinking=True,
        clear_thinking=False,
    )
    prefix_rendered = proc.apply_chat_template(
        msgs[:-1],
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=True,
        preserve_thinking=True,
        clear_thinking=False,
    )
    assert full_rendered.startswith(prefix_rendered)
    expected_tool_suffix = full_rendered[len(prefix_rendered) :]

    for fam_name in ("qwen3_5", "qwen3_5_moe"):
        adapter = resolve_model_family(fam_name)
        formatted = adapter.format_tool_response(
            "bash",
            body,
            enable_thinking=True,
        )
        assert formatted == expected_tool_suffix
        assert formatted.startswith("<|im_start|>user\n<tool_response>\n")
        assert formatted.endswith("\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n")

        got_ids = tok(formatted, add_special_tokens=False)["input_ids"]
        exp_ids = tok(expected_tool_suffix, add_special_tokens=False)["input_ids"]
        assert got_ids == exp_ids
