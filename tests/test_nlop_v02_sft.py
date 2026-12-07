"""CPU unit and contract tests for nlop v0.2 streaming/VLM/CPT/checkpointing SFT upgrades."""

from __future__ import annotations

import contextlib
import errno
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from nlop.data import (
    PackedSequenceStream,
    build_loss_labels,
    load_rows,
    load_vlm_rows,
)
from nlop.model_families import resolve_model_family
from nlop.node_lora import fsdp_loader, fsdp_sft
from nlop.rl_lora import checkpoint as rl_ckpt
from nlop.sft_lora import train as sft_train

PIN = "0123456789abcdef0123456789abcdef01234567"
SRC_ROOT = Path(__file__).resolve().parents[1] / "src"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _MiniTensor:
    def __init__(self, values: Any, dtype: str = "int64") -> None:
        self.values = values
        self.dtype = dtype
        if isinstance(values, list) and values and isinstance(values[0], list):
            self.shape = (len(values), len(values[0]))
        elif isinstance(values, list):
            self.shape = (len(values),)
        else:
            self.shape = ()

    def __getitem__(self, index: Any) -> _MiniTensor:
        if isinstance(index, tuple):
            rows, cols = index
            return _MiniTensor([row[cols] for row in self.values[rows]], self.dtype)
        return _MiniTensor(self.values[index], self.dtype)

    def tolist(self) -> Any:
        return self.values

    def numel(self) -> int:
        if not self.shape:
            return 1
        prod = 1
        for dim in self.shape:
            prod *= dim
        return prod

    def to(self, _device: Any) -> _MiniTensor:
        return self


# ---------------------------------------------------------------------------
# 1. Optional per-row VLM images & modality-homogeneous waves
# ---------------------------------------------------------------------------


def test_load_vlm_rows_optional_images_and_fail_closed_guards(tmp_path: Path) -> None:
    data_dir = tmp_path / "mixed_vlm"
    img_dir = data_dir / "imgs"
    img_dir.mkdir(parents=True)
    (img_dir / "fig1.png").write_bytes(b"PNG_1")
    (img_dir / "fig2.png").write_bytes(b"PNG_2")

    rows = [
        {"id": "t1", "prompt": "text only 1", "target": "a1", "split": "train"},
        {
            "id": "t2",
            "prompt": "vision 1",
            "target": "a2",
            "split": "train",
            "image": "imgs/fig1.png",
        },
        {"id": "t3", "prompt": "text only 2", "target": "a3", "split": "train"},
        {
            "id": "t4",
            "prompt": "vision 2",
            "target": "a4",
            "split": "train",
            "image": "imgs/fig2.png",
        },
        {"id": "e1", "prompt": "eval text", "target": "ae1", "split": "eval"},
    ]
    (data_dir / "all.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    train, ev, digest = load_vlm_rows(data_dir, allow_images=True)
    assert len(digest) == 64
    assert [r["id"] for r in ev] == ["e1"]
    assert ev[0]["has_image"] is False and ev[0]["image_path"] is None
    assert {r["id"]: bool(r["has_image"]) for r in train} == {
        "t1": False,
        "t2": True,
        "t3": False,
        "t4": True,
    }
    assert train[0]["image_path"] is None
    assert train[1]["image_path"] == (img_dir / "fig1.png").resolve()

    # Default load_rows(..., vision=True, optional_images=False) still rejects missing image.
    with pytest.raises(ValueError, match="requires an image path"):
        load_rows(data_dir, vision=True)

    # allow_images=False (vision=False) rejects any row with an image or feedback_image.
    with pytest.raises(ValueError, match="cannot include 'image'"):
        load_vlm_rows(data_dir, allow_images=False)

    fb_dir = tmp_path / "fb_non_vis"
    (fb_dir / "imgs").mkdir(parents=True)
    (fb_dir / "imgs" / "fb.png").write_bytes(b"FB")
    (fb_dir / "data.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "m1",
                        "prompt": "p1",
                        "target": "a1",
                        "split": "train",
                        "history": [{"feedback_text": "diff", "feedback_image": "imgs/fb.png"}],
                    }
                ),
                json.dumps({"id": "e1", "prompt": "p2", "target": "a2", "split": "eval"}),
            ]
        )
        + "\n"
    )
    with pytest.raises(ValueError, match="feedback_image"):
        load_vlm_rows(fb_dir, allow_images=False)

    # Multi-turn row without initial image but with feedback_image marks has_image=True.
    mt_train, _, _ = load_vlm_rows(fb_dir, allow_images=True)
    assert mt_train[0]["image_path"] is None
    assert mt_train[0]["has_image"] is True

    # Cross-split text-only prompt leakage still fails closed under optional_images=True.
    leak_dir = tmp_path / "leak"
    leak_dir.mkdir()
    (leak_dir / "d.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"id": "x1", "prompt": "dup", "target": "t1", "split": "train"}),
                json.dumps({"id": "x2", "prompt": "dup", "target": "t2", "split": "eval"}),
            ]
        )
        + "\n"
    )
    with pytest.raises(ValueError, match="same model input"):
        load_vlm_rows(leak_dir, allow_images=True)


def test_plan_modality_waves_homogeneous_and_ignores_mismatched_dummy() -> None:
    items = [
        {"id": "t1", "has_image": False},
        {"id": "v1", "has_image": True},
        {"id": "t2", "has_image": False},
        {"id": "t3", "has_image": False},
        {"id": "v2", "has_image": True},
    ]
    waves = fsdp_sft.plan_modality_waves(
        items,
        world_size=2,
        dummy_item={"id": "pad-text", "has_image": False},
    )
    assert len(waves) == 3  # 2 text waves (3 items -> 2+2), 1 vision wave (2 items)
    seen_real: list[str] = []
    for wave in waves:
        assert len(wave) == 2
        modalities = {bool(slot[0]["has_image"]) for slot in wave}
        assert len(modalities) == 1, f"Mixed modality wave: {wave}"
        for item, is_real in wave:
            if is_real:
                seen_real.append(item["id"])
    assert set(seen_real) == {"t1", "t2", "t3", "v1", "v2"}
    assert len(seen_real) == 5
    # Text tail wave used the compatible text dummy; vision wave stayed pure vision.
    assert waves[1][1] == ({"id": "pad-text", "has_image": False}, False)
    assert fsdp_sft.plan_modality_waves([], world_size=4) == []
    with pytest.raises(ValueError, match="positive int"):
        fsdp_sft.plan_modality_waves(items, world_size=0)


def test_conditional_image_loading_in_encode_and_encode_node_sft_example(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            tensor=lambda vals, dtype: _MiniTensor(vals, dtype),
            equal=lambda a, b: a.values == b.values,
        ),
    )

    pil_opens: list[Path] = []

    def _fake_open(path: Path) -> Any:
        pil_opens.append(Path(path))
        return contextlib.nullcontext(SimpleNamespace(convert=lambda _m: "RGB_IMG"))

    fake_pil_image = SimpleNamespace(open=_fake_open)
    monkeypatch.setitem(sys.modules, "PIL", SimpleNamespace(Image=fake_pil_image))
    monkeypatch.setitem(sys.modules, "PIL.Image", fake_pil_image)

    class _MixedProcessor:
        def __init__(self, *, inject_unexpected_pv: bool = False) -> None:
            self.calls: list[dict[str, Any]] = []
            self.inject_unexpected_pv = inject_unexpected_pv

        def apply_chat_template(
            self,
            _messages: Any,
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = False,
            **_kw: Any,
        ) -> str:
            assert tokenize is False
            return "prompt" if add_generation_prompt else "full"

        def __call__(self, **kwargs: Any) -> dict[str, Any]:
            self.calls.append(kwargs)
            ids = [1, 2, 3] if kwargs["text"] == ["prompt"] else [1, 2, 3, 4, 5]
            out: dict[str, Any] = {
                "input_ids": _MiniTensor([ids]),
                "attention_mask": _MiniTensor([[1] * len(ids)]),
            }
            if "images" in kwargs or self.inject_unexpected_pv:
                out["pixel_values"] = _MiniTensor([[1.0, 2.0]])
            return out

    # Text-only row with vision=True must NOT open PIL images or pass images= to processor.
    proc_text = _MixedProcessor()
    text_row = {"id": "tx1", "prompt": "p", "target": "t", "image_path": None}
    enc_sft = sft_train.encode(text_row, proc_text, vision=True, max_length=16)
    assert enc_sft["has_image"] is False
    assert pil_opens == []
    assert all(
        "images" not in call and call["add_special_tokens"] is False for call in proc_text.calls
    )

    family = resolve_model_family("qwen3_5")
    proc_node = _MixedProcessor()
    enc_node = fsdp_sft.encode_node_sft_example(
        text_row, proc_node, vision=True, max_length=16, family=family
    )
    assert enc_node["has_image"] is False
    assert pil_opens == []
    assert all(
        "images" not in call and call["add_special_tokens"] is False for call in proc_node.calls
    )

    # Unexpected pixel_values on text-only row must fail closed.
    with pytest.raises(ValueError, match="unexpected image tensor"):
        sft_train.encode(
            text_row, _MixedProcessor(inject_unexpected_pv=True), vision=True, max_length=16
        )
    with pytest.raises(ValueError, match="unexpected image tensor"):
        fsdp_sft.encode_node_sft_example(
            text_row,
            _MixedProcessor(inject_unexpected_pv=True),
            vision=True,
            max_length=16,
            family=family,
        )

    # Vision row with image_path DOES open PIL and assert pixel_values.
    img_path = tmp_path / "im.png"
    img_path.write_bytes(b"PNG")
    vis_row = {"id": "v1", "prompt": "p", "target": "t", "image_path": img_path}
    proc_vis = _MixedProcessor()
    enc_vis = fsdp_sft.encode_node_sft_example(
        vis_row, proc_vis, vision=True, max_length=16, family=family
    )
    assert enc_vis["has_image"] is True
    assert pil_opens == [img_path]
    assert all(call["images"] == ["RGB_IMG"] for call in proc_vis.calls)


# ---------------------------------------------------------------------------
# 2. PackedSequenceStream, build_loss_labels, and packed loss/eval guard
# ---------------------------------------------------------------------------


def test_build_loss_labels_assistant_and_full_document() -> None:
    assert build_loss_labels([10, 11, 12], [10, 11, 12, 40, 41], loss_mode="assistant") == [
        -100,
        -100,
        -100,
        40,
        41,
    ]
    assert build_loss_labels([10, 11, 12], [10, 11, 12, 40, 41], loss_mode="full_document") == [
        10,
        11,
        12,
        40,
        41,
    ]
    assert build_loss_labels([], [10, 11, 12], loss_mode="full_document") == [10, 11, 12]

    with pytest.raises(ValueError, match="full_ids cannot be empty"):
        build_loss_labels([], [], loss_mode="full_document")
    with pytest.raises(ValueError, match="exact prompt-token prefix"):
        build_loss_labels([10, 99], [10, 11, 12], loss_mode="full_document")
    with pytest.raises(ValueError, match="Unsupported loss_mode"):
        build_loss_labels([10], [10, 11], loss_mode="unknown")


def test_packed_sequence_stream_boundary_guard_and_exact_resume(tmp_path: Path) -> None:
    items = [
        {"id": "d0", "input_ids": [10, 11, 12], "labels": [-100, 11, 12]},
        {"id": "d1", "input_ids": [20, 21, 22, 23], "labels": [-100, -100, 22, 23]},
        {"id": "d2", "input_ids": [30, 31], "labels": [-100, 31]},
        {"id": "d3", "input_ids": [40, 41, 42, 43, 44], "labels": [40, 41, 42, 43, 44]},
        {"id": "d4", "input_ids": [50, 51, 52], "labels": [-100, 51, 52]},
    ]
    shard = tmp_path / "train.jsonl"
    shard.write_text("\n".join(json.dumps(x) for x in items) + "\n")

    s1 = PackedSequenceStream([shard], max_length=8, seed=7)
    all_packs = s1.take_packs(4)
    assert len(all_packs) == 4

    seen_docs: set[str] = set()
    for pack in all_packs:
        assert len(pack["input_ids"]) <= 8
        assert len(pack["input_ids"]) == len(pack["labels"]) == len(pack["segment_ids"])
        # Cross-document boundary guard: segment_ids[i] != segment_ids[i-1] -> labels[i] == -100.
        for i in range(1, len(pack["segment_ids"])):
            if pack["segment_ids"][i] != pack["segment_ids"][i - 1]:
                assert pack["labels"][i] == -100, f"Cross-doc bleed at {i}: {pack}"
        assert pack["supervised_tokens"] == sum(1 for tok in pack["labels"][1:] if tok != -100)
        seen_docs.update(pack["doc_ids"])
    assert {x["id"] for x in items}.issubset(seen_docs)

    # Exact bitwise resume across mid-epoch state_dict (including pending buffer).
    s2 = PackedSequenceStream([shard], max_length=8, seed=7)
    first_two = s2.take_packs(2)
    state = s2.state_dict()
    assert isinstance(json.dumps(state), str)

    s3 = PackedSequenceStream([shard], max_length=8, seed=7)
    s3.load_state_dict(state)
    next_two = s3.take_packs(2)
    assert first_two + next_two == all_packs

    # Oversized record fails closed (never silently truncated).
    bad_shard = tmp_path / "oversized.jsonl"
    bad_shard.write_text(
        json.dumps({"id": "big", "input_ids": list(range(9)), "labels": list(range(9))}) + "\n"
    )
    s_bad = PackedSequenceStream([bad_shard], max_length=8, seed=7)
    with pytest.raises(ValueError, match="no truncation applied"):
        s_bad.take_packs(1)

    # eos_token_id appends EOS cleanly and validates length after append.
    eos_shard = tmp_path / "eos.jsonl"
    eos_shard.write_text(
        json.dumps({"id": "e0", "input_ids": [1, 2], "labels": [1, 2]})
        + "\n"
        + json.dumps({"id": "e1", "input_ids": [3, 4], "labels": [3, 4]})
        + "\n"
    )
    s_eos = PackedSequenceStream([eos_shard], max_length=8, seed=3, eos_token_id=99)
    eos_pack = s_eos.take_packs(1)[0]
    assert eos_pack["input_ids"].count(99) == 2
    assert eos_pack["labels"][3] == -100  # second doc start masked!
    assert eos_pack["labels"][-1] == 99


def test_packed_and_full_doc_loss_evaluation_guards_without_torch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _ScalarLoss(float):
        def item(self) -> float:
            return float(self)

    fake_functional = SimpleNamespace()
    fake_nn = SimpleNamespace(functional=fake_functional)
    fake_dist = SimpleNamespace(is_available=lambda: False, is_initialized=lambda: False)
    fake_torch = SimpleNamespace(
        isfinite=lambda x: True,
        inference_mode=contextlib.nullcontext,
        no_grad=contextlib.nullcontext,
        nn=fake_nn,
        distributed=fake_dist,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.nn", fake_nn)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", fake_functional)
    monkeypatch.setitem(sys.modules, "torch.distributed", fake_dist)

    seen_calls: list[dict[str, Any]] = []

    class _FakeModel:
        def eval(self) -> None:
            return None

        def __call__(self, **kwargs: Any) -> Any:
            seen_calls.append(kwargs)
            assert "logits_to_keep" not in kwargs
            return SimpleNamespace(loss=_ScalarLoss(1.25))

    # Packed example with interior prompt -100s & boundary -100s and prompt_tokens=None.
    packed_example = {
        "id": "pack-0",
        "full": {
            "input_ids": _MiniTensor([[10, 11, 12, 20, 21, 22]]),
            "attention_mask": _MiniTensor([[1, 1, 1, 1, 1, 1]]),
            "labels": _MiniTensor([[-100, 11, 12, -100, 21, 22]]),
        },
        "prompt_tokens": None,
        "supervised_tokens": 4,
    }
    res_single = sft_train.evaluate(_FakeModel(), [packed_example], completion_only_logits=False)
    assert res_single["loss"] == pytest.approx(1.25)
    assert res_single["supervised_tokens"] == 4

    res_fsdp = fsdp_sft.evaluate_fsdp_sft(
        _FakeModel(),
        [packed_example],
        rank=0,
        world_size=1,
        device="cpu",
        completion_only_logits=False,
        chunked_lm_head=False,
    )
    assert res_fsdp["loss"] == pytest.approx(1.25)
    assert res_fsdp["supervised_tokens"] == 4
    assert len(seen_calls) == 2

    # Verify completion_only_logits=True on packed labels fails closed cleanly if misconfigured.
    with pytest.raises(ValueError, match="Invalid prompt_tokens"):
        fsdp_sft.completion_only_ce_loss_fsdp(
            _FakeModel(),
            packed_example["full"],
            prompt_tokens=None,
            device="cpu",
            completion_only_logits=True,
            chunked_lm_head=False,
        )


def test_cli_flags_v02_on_sft_lora_and_fsdp_sft(tmp_path: Path) -> None:
    # sft_lora --steps lifted to 100_000 and new v0.2 flags parsed.
    sft_args = sft_train.arguments(
        [
            "--revision",
            PIN,
            "--run-name",
            "v02",
            "--output-dir",
            str(tmp_path / "out"),
            "--steps",
            "100000",
            "--lazy-encode",
            "--pack-sequences",
            "--loss-mode",
            "full_document",
            "--save-every",
            "500",
        ]
    )
    assert sft_args.steps == 100_000
    assert sft_args.lazy_encode is True
    assert sft_args.pack_sequences is True
    assert sft_args.loss_mode == "full_document"
    assert sft_args.save_every == 500
    assert sft_args.resume is None

    with pytest.raises(SystemExit):
        sft_train.arguments(
            [
                "--revision",
                PIN,
                "--run-name",
                "bad",
                "--output-dir",
                str(tmp_path / "out"),
                "--steps",
                "100001",
            ]
        )
    with pytest.raises(SystemExit):
        sft_train.arguments(
            [
                "--revision",
                PIN,
                "--run-name",
                "bad",
                "--output-dir",
                str(tmp_path / "out"),
                "--resume",
                str(tmp_path / "r"),
                "--init-adapter",
                str(tmp_path / "i"),
            ]
        )

    # fsdp_sft new v0.2 flags parsed and validated.
    fsdp_args = fsdp_sft.arguments(
        [
            "--model",
            "org/model",
            "--output-dir",
            str(tmp_path / "fsdp_out"),
            "--steps",
            "50000",
            "--lazy-encode",
            "--pack-sequences",
            "--loss-mode",
            "full_document",
            "--save-every",
            "250",
            "--resume",
            str(tmp_path / "ckpt"),
        ]
    )
    assert fsdp_args.steps == 50_000
    assert fsdp_args.lazy_encode is True
    assert fsdp_args.pack_sequences is True
    assert fsdp_args.loss_mode == "full_document"
    assert fsdp_args.save_every == 250
    assert fsdp_args.resume == tmp_path / "ckpt"

    with pytest.raises(SystemExit):
        fsdp_sft.arguments(
            [
                "--model",
                "org/model",
                "--output-dir",
                str(tmp_path / "fsdp_bad"),
                "--resume",
                str(tmp_path / "r"),
                "--init-adapter",
                str(tmp_path / "i"),
            ]
        )


# ---------------------------------------------------------------------------
# 3. Atomic step-boundary SFT checkpointing & verification
# ---------------------------------------------------------------------------


def test_publish_and_verify_sft_checkpoint_atomic_tamper_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt_root = tmp_path / "ckpts"
    identity = {"model": "test-model", "lora_rank": 64, "loss_mode": "full_document"}
    state = {"global_step": 12, "epoch": 1, "cursor": 48}

    ckpt_dir = rl_ckpt.publish_sft_checkpoint(
        ckpt_root,
        step=12,
        files={"adapter/weights.bin": b"FAKE_ADAPTER_BYTES", "optimizer.bin": b"FAKE_OPT"},
        identity=identity,
        state=state,
    )
    assert ckpt_dir.name == "step_000012"
    verified = rl_ckpt.verify_sft_checkpoint(ckpt_dir, expected_identity=identity)
    assert verified["state"] == state
    assert verified["identity"] == identity

    # Tamper detection (1 byte flipped)
    (ckpt_dir / "adapter" / "weights.bin").write_bytes(b"CORRUPT_ADAPTER_BY")
    with pytest.raises(rl_ckpt.CheckpointError, match="integrity"):
        rl_ckpt.verify_sft_checkpoint(ckpt_dir, expected_identity=identity)

    # Restore valid bytes; test identity mismatch rejection
    (ckpt_dir / "adapter" / "weights.bin").write_bytes(b"FAKE_ADAPTER_BYTES")
    with pytest.raises(rl_ckpt.CheckpointError, match="identity"):
        rl_ckpt.verify_sft_checkpoint(
            ckpt_dir, expected_identity={**identity, "loss_mode": "assistant"}
        )

    # Symlink rejection
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"FAKE_OPT")
    (ckpt_dir / "optimizer.bin").unlink()
    (ckpt_dir / "optimizer.bin").symlink_to(outside)
    with pytest.raises(rl_ckpt.CheckpointError, match="symlink"):
        rl_ckpt.verify_sft_checkpoint(ckpt_dir, expected_identity=identity)

    # Exclusive publication refuses overwrite
    with pytest.raises(FileExistsError):
        rl_ckpt.publish_sft_checkpoint(
            ckpt_root,
            step=12,
            files={"adapter/weights.bin": b"NEW"},
            identity=identity,
            state=state,
        )

    # Filesystem without exclusive rename uses mkdir + os.link manifest-last fallback cleanly
    monkeypatch.setattr(
        rl_ckpt,
        "_rename_exclusive",
        lambda _s, _d: (_ for _ in ()).throw(OSError(errno.ENOTSUP, "unsupported")),
    )
    fb_dir = rl_ckpt.publish_sft_checkpoint(
        ckpt_root,
        step=13,
        files={"adapter/weights.bin": b"FALLBACK_BYTES"},
        identity=identity,
        state={**state, "global_step": 13},
    )
    assert fb_dir.name == "step_000013"
    assert (
        rl_ckpt.verify_sft_checkpoint(fb_dir, expected_identity=identity)["state"]["global_step"]
        == 13
    )

    # Derived vLLM export sibling dir (regular files only) is tolerated on --resume
    vllm_dir = fb_dir / "adapter-vllm"
    vllm_dir.mkdir()
    (vllm_dir / "adapter_config.json").write_text('{"r": 64}\n', encoding="utf-8")
    (vllm_dir / "adapter_model.safetensors").write_bytes(b"VLLM_EXPORT_BYTES")
    assert (
        rl_ckpt.verify_sft_checkpoint(fb_dir, expected_identity=identity)["state"]["global_step"]
        == 13
    )

    # Arbitrary unexpected files and symlinks inside adapter-vllm are still rejected fail-closed
    (vllm_dir / "escape.bin").symlink_to(outside)
    with pytest.raises(rl_ckpt.CheckpointError, match="symlink"):
        rl_ckpt.verify_sft_checkpoint(fb_dir, expected_identity=identity)
    (vllm_dir / "escape.bin").unlink()

    (fb_dir / "rogue.txt").write_text("unexpected", encoding="utf-8")
    with pytest.raises(rl_ckpt.CheckpointError, match="unexpected entry"):
        rl_ckpt.verify_sft_checkpoint(fb_dir, expected_identity=identity)


def test_save_and_load_sft_checkpoint_and_fsdp_roundtrip_cpu(tmp_path: Path) -> None:
    identity = {"workflow": "node_sft_rft", "loss_mode": "assistant", "seed": 42}
    state = {"global_step": 3, "input_tokens": 120, "supervised_tokens": 80}

    class _Opt:
        def __init__(self) -> None:
            self.param_groups = [{"params": [SimpleNamespace(grad=None)]}]
            self.sd = {"state": {0: {"step": 3}}, "param_groups": [{"lr": 1e-4, "params": [0]}]}

        def state_dict(self) -> dict[str, Any]:
            return dict(self.sd)

        def load_state_dict(self, sd: dict[str, Any]) -> None:
            self.sd = dict(sd)

        def zero_grad(self, set_to_none: bool = True) -> None:
            del set_to_none

    class _Sched:
        def __init__(self) -> None:
            self.sd = {"last_epoch": 3, "lr_lambdas": [None]}

        def state_dict(self) -> dict[str, Any]:
            return dict(self.sd)

        def load_state_dict(self, sd: dict[str, Any]) -> None:
            self.sd = dict(sd)

    opt = _Opt()
    sched = _Sched()

    def _save_adapter(_m: Any, dst: Path) -> None:
        (dst / "adapter_config.json").write_text('{"r": 8}\n', encoding="utf-8")
        (dst / "adapter_model.safetensors").write_bytes(b"ADAPTER_SAFETENSORS")

    def _save_tensor(obj: Any, dst: Path) -> None:
        dst.write_bytes(json.dumps(obj).encode("utf-8"))

    ckpt_root = tmp_path / "fsdp_ckpts"
    ckpt_path, meta = fsdp_loader.save_fsdp_sft_checkpoint(
        ckpt_root,
        step=3,
        model=object(),
        optimizer=opt,
        scheduler=sched,
        state=state,
        identity=identity,
        rank=0,
        adapter_saver=_save_adapter,
        tensor_saver=_save_tensor,
        rng_capture=lambda: (
            {"python": [3, [1, 2], None], "numpy": None},
            {"cpu": [1], "cuda": []},
        ),
    )
    assert meta["step"] == 3
    assert (
        fsdp_loader.inspect_fsdp_sft_checkpoint(ckpt_path, expected_identity=identity)["state"]
        == state
    )

    loaded_adapters: list[Path] = []
    restored_rng: list[Any] = []
    loaded = fsdp_loader.load_fsdp_sft_checkpoint(
        ckpt_path,
        model=object(),
        optimizer=opt,
        scheduler=sched,
        expected_identity=identity,
        adapter_loader=lambda _m, p: loaded_adapters.append(p),
        tensor_loader=lambda b: json.loads(b.decode("utf-8")),
        rng_restore=lambda m, t: restored_rng.append((m, t)),
    )
    assert loaded["state"] == state
    assert loaded_adapters == [ckpt_path / "adapter"]
    assert len(restored_rng) == 1

    # Tamper fails BEFORE tensor_loader is called!
    (ckpt_path / "optimizer.pt").write_bytes(b"TAMPERED")
    with pytest.raises(rl_ckpt.CheckpointError, match="integrity"):
        fsdp_loader.load_fsdp_sft_checkpoint(
            ckpt_path,
            model=object(),
            optimizer=opt,
            scheduler=sched,
            expected_identity=identity,
            adapter_loader=lambda _m, _p: pytest.fail("Should not load adapter after tamper"),
            tensor_loader=lambda _b: pytest.fail("Should not deserialize after tamper"),
            rng_restore=lambda _m, _t: pytest.fail("Should not restore RNG after tamper"),
        )


def test_isolated_clean_env_v02_helpers_stay_pure_stdlib() -> None:
    probe = (
        "import importlib.util, sys\n"
        f"sys.path.insert(0, {str(SRC_ROOT)!r})\n"
        "for missing in ('torch', 'numpy', 'peft', 'transformers', 'PIL', 'safetensors', 'wandb'):\n"
        "    assert importlib.util.find_spec(missing) is None\n"
        "import nlop\n"
        "from nlop.data import PackedSequenceStream, build_loss_labels, load_vlm_rows\n"
        "from nlop.node_lora.fsdp_sft import plan_modality_waves\n"
        "from nlop.rl_lora.checkpoint import publish_sft_checkpoint, verify_sft_checkpoint\n"
        "assert nlop.__version__ == '0.1.0'\n"
        "assert len(nlop.node_lora.__all__) == 75\n"
        "assert len(nlop.__all__) == 143\n"
        "assert build_loss_labels([1], [1, 2], loss_mode='full_document') == [1, 2]\n"
        "assert len(plan_modality_waves([{'id': 'a', 'has_image': False}, {'id': 'b', 'has_image': True}], 2)) == 2\n"
        "heavy = {'torch', 'transformers', 'peft', 'vllm', 'numpy', 'PIL', 'safetensors', 'wandb'}\n"
        "assert not (heavy & set(sys.modules))\n"
        "print('V02_ISOLATED_OK')\n"
    )
    out = subprocess.check_output([sys.executable, "-I", "-S", "-c", probe], text=True)
    assert out.strip().endswith("V02_ISOLATED_OK")
