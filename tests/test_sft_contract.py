"""CPU checks for the SFT data, loss, and artifact boundaries."""

from __future__ import annotations

import contextlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from nlop.sft_lora import train

PIN = "0123456789abcdef0123456789abcdef01234567"


def cli_args(tmp_path: Path) -> list[str]:
    return ["--revision", PIN, "--run-name", "unit", "--output-dir", str(tmp_path / "output")]


def test_import_and_help_do_not_load_training_dependencies():
    code = """
import sys
import nlop.sft_lora
from nlop.sft_lora import train
forbidden = {'torch', 'transformers', 'peft', 'wandb', 'PIL', 'numpy', 'safetensors'}
assert not forbidden & sys.modules.keys(), sys.modules.keys() & forbidden
try:
    train.main(['--help'])
except SystemExit as exc:
    assert exc.code == 0
else:
    raise AssertionError('help must exit')
assert not forbidden & sys.modules.keys(), sys.modules.keys() & forbidden
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).parents[1] / "src"))
    completed = subprocess.run(
        [sys.executable, "-c", code], env=env, text=True, capture_output=True
    )
    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize("revision", ["main", "v1", "abc123", "a" * 39, "a" * 41, "z" * 40])
def test_cli_requires_immutable_revision(tmp_path, revision):
    args = cli_args(tmp_path)
    args[1] = revision
    with pytest.raises(SystemExit):
        train.arguments(args)


def test_cli_wandb_entity_and_project_are_optional_and_default_none(tmp_path, monkeypatch):
    monkeypatch.delenv("WANDB_ENTITY", raising=False)
    defaults = train.arguments(cli_args(tmp_path))
    assert defaults.wandb_entity is None
    assert defaults.wandb_project is None
    parsed = train.arguments(
        cli_args(tmp_path) + ["--entity", "explicit-entity", "--project", "explicit-project"]
    )
    assert parsed.wandb_entity == "explicit-entity"
    assert parsed.wandb_project == "explicit-project"


@pytest.mark.parametrize("value", ["nan", "inf", "-1", "0"])
def test_cli_refuses_invalid_learning_rate(tmp_path, value):
    with pytest.raises(SystemExit):
        train.arguments(cli_args(tmp_path) + ["--lr", value])


def test_main_forwards_parsed_arguments_without_changing_process_argv(tmp_path, monkeypatch):
    received = []
    monkeypatch.setattr(train, "experiment", received.append)
    train.main(cli_args(tmp_path) + ["--steps", "3", "--batch-size", "2"])
    assert received[0].steps == 3
    assert received[0].batch_size == 2
    assert received[0].revision == PIN


def row(identifier="train-a", split="train", prompt="input-a", **extra):
    return {"id": identifier, "split": split, "prompt": prompt, "target": "answer", **extra}


def write_rows(directory, rows):
    (directory / "data.jsonl").write_text("\n".join(json.dumps(item) for item in rows) + "\n")


@pytest.mark.parametrize("validation_split", ["eval", "val", "validation"])
def test_load_rows_accepts_explicit_validation_aliases(tmp_path, validation_split):
    write_rows(tmp_path, [row(), row("validation-b", validation_split, "input-b")])
    training, validation, digest = train.load_rows(tmp_path, vision=False)
    assert [item["id"] for item in training] == ["train-a"]
    assert [item["id"] for item in validation] == ["validation-b"]
    assert len(digest) == 64


@pytest.mark.parametrize("reserved", ["test", "heldout"])
def test_final_test_split_is_never_silently_used_as_validation(tmp_path, reserved):
    write_rows(tmp_path, [row(), row("final-test", reserved, "input-b")])
    with pytest.raises(ValueError, match="Reserved split"):
        train.load_rows(tmp_path, vision=False)


def test_rejects_duplicate_ids_and_cross_split_inputs(tmp_path):
    write_rows(tmp_path, [row(), row("train-a", "eval", "input-b")])
    with pytest.raises(ValueError, match="Duplicate record id"):
        train.load_rows(tmp_path, vision=False)
    write_rows(tmp_path, [row(), row("eval-b", "eval", "input-a", target="different answer")])
    with pytest.raises(ValueError, match="same model input"):
        train.load_rows(tmp_path, vision=False)


def test_images_contribute_to_split_identity_and_dataset_hash(tmp_path):
    (tmp_path / "a.png").write_bytes(b"image-a")
    (tmp_path / "b.png").write_bytes(b"image-b")
    write_rows(tmp_path, [row(image="a.png"), row("eval-b", "eval", "input-a", image="b.png")])
    _, _, before = train.load_rows(tmp_path, vision=True)
    (tmp_path / "b.png").write_bytes(b"image-c")
    _, _, after = train.load_rows(tmp_path, vision=True)
    assert before != after
    (tmp_path / "b.png").write_bytes(b"image-a")
    with pytest.raises(ValueError, match="same model input"):
        train.load_rows(tmp_path, vision=True)


def test_image_symlink_cannot_escape_data_directory(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"image")
    (data / "link.png").symlink_to(outside)
    write_rows(data, [row(image="link.png"), row("eval-b", "eval", "input-b", image="link.png")])
    with pytest.raises(ValueError, match="escapes data directory"):
        train.load_rows(data, vision=True)


def test_missing_validation_and_missing_vision_data_are_errors(tmp_path):
    write_rows(tmp_path, [row()])
    with pytest.raises(ValueError, match="validation record"):
        train.load_rows(tmp_path, vision=False)
    with pytest.raises(ValueError, match="requires --data-dir"):
        train.load_rows(None, vision=True)


def test_completion_mask_excludes_prompt_and_images_but_keeps_end_token():
    assert train.assistant_token_labels([1, 999, 999, 2], [1, 999, 999, 2, 7, 8, 3]) == [
        -100,
        -100,
        -100,
        -100,
        7,
        8,
        3,
    ]


@pytest.mark.parametrize("prompt,full", [([], [7]), ([1, 2], [1, 3, 7]), ([1, 2], [1, 2])])
def test_completion_mask_rejects_prefix_drift_or_empty_completion(prompt, full):
    with pytest.raises(ValueError):
        train.assistant_token_labels(prompt, full)


def test_microbatch_accumulation_is_a_token_mean():
    weights = train.supervision_weights([{"supervised_tokens": 2}, {"supervised_tokens": 6}])
    loss = sum(weight * mean_loss for weight, mean_loss in zip(weights, [2.0, 4.0], strict=True))
    assert loss == pytest.approx(sum([2.0] * 2 + [4.0] * 6) / 8)
    assert loss != (2.0 + 4.0) / 2


@pytest.mark.parametrize("counts", [[], [0], [-1], [1.5], [True]])
def test_microbatch_accumulation_rejects_unsupervised_examples(counts):
    with pytest.raises(ValueError):
        train.supervision_weights([{"supervised_tokens": count} for count in counts])


class Tensor:
    """Tiny tensor fake for processor routing; it performs no training math."""

    def __init__(self, values, dtype="int64"):
        self.values = values
        self.dtype = dtype
        self.shape = (
            (len(values), len(values[0]))
            if values and isinstance(values[0], list)
            else (len(values),)
        )

    def __getitem__(self, index):
        if isinstance(index, tuple):
            rows, columns = index
            return Tensor([item[columns] for item in self.values[rows]], self.dtype)
        return Tensor(self.values[index], self.dtype)

    def tolist(self):
        return self.values

    def numel(self):
        return math.prod(self.shape)

    def to(self, device):
        assert device == "cuda:0"
        return self


@pytest.fixture
def fake_torch(monkeypatch):
    stub = SimpleNamespace(
        tensor=lambda values, dtype: Tensor(values, dtype),
        equal=lambda a, b: a.values == b.values,
        isfinite=lambda value: math.isfinite(float(value)),
        inference_mode=contextlib.nullcontext,
    )
    monkeypatch.setitem(sys.modules, "torch", stub)
    return stub


class Processor:
    def __init__(self, drift=False):
        self.calls = []
        self.drift = drift

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize is False
        return "prompt" if add_generation_prompt else "full"

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        ids = [1, 999, 2]
        if kwargs["text"] == ["full"]:
            ids = ([1, 888, 2] if self.drift else ids) + [7, 3]
        return {"input_ids": Tensor([ids]), "attention_mask": Tensor([[1] * len(ids)])}


def test_encode_keeps_exact_mask_and_never_truncates(fake_torch):
    processor = Processor()
    encoded = train.encode(row(), processor, vision=False, max_length=5)
    assert encoded["full"]["labels"].tolist() == [[-100, -100, -100, 7, 3]]
    assert encoded["supervised_tokens"] == 2
    assert encoded["tokens"] == 5
    assert "labels" not in encoded["prompt"]
    assert all(
        call["truncation"] is False and call["add_special_tokens"] is False
        for call in processor.calls
    )
    with pytest.raises(ValueError, match="no truncation applied"):
        train.encode(row(), Processor(), vision=False, max_length=4)
    with pytest.raises(ValueError, match="exact prompt-token prefix"):
        train.encode(row(), Processor(drift=True), vision=False, max_length=5)


@pytest.mark.parametrize("image_mode", ["valid", "missing", "empty", "changed", "missing-full"])
def test_vision_requires_matching_nonempty_image_tensors(fake_torch, monkeypatch, image_mode):
    rgb_image = object()
    source = SimpleNamespace(convert=lambda mode: rgb_image if mode == "RGB" else None)
    monkeypatch.setitem(
        sys.modules,
        "PIL",
        SimpleNamespace(Image=SimpleNamespace(open=lambda path: contextlib.nullcontext(source))),
    )

    class ImageProcessor(Processor):
        def __call__(self, **kwargs):
            assert kwargs["images"] == [rgb_image]
            batch = super().__call__(**kwargs)
            full = kwargs["text"] == ["full"]
            if image_mode == "missing" or image_mode == "missing-full" and full:
                return batch
            values = (
                []
                if image_mode == "empty"
                else [[2.0 if full and image_mode == "changed" else 1.0]]
            )
            batch["pixel_values"] = Tensor(values)
            batch["image_grid_thw"] = Tensor([[1, 2, 2]])
            return batch

    if image_mode == "valid":
        encoded = train.encode(row(image_path=Path("unused.png")), ImageProcessor(), True, 5)
        assert encoded["full"]["labels"].tolist() == [[-100, -100, -100, 7, 3]]
        assert "pixel_values" in encoded["prompt"]
    else:
        with pytest.raises(ValueError, match="image tensors|image processing disagree"):
            train.encode(row(image_path=Path("unused.png")), ImageProcessor(), True, 5)


def test_evaluation_is_supervised_token_weighted(fake_torch):
    class Loss(float):
        def item(self):
            return float(self)

    class Model:
        def eval(self):
            pass

        def __call__(self, value, *, use_cache):
            assert use_cache is False
            return SimpleNamespace(loss=Loss(value.values[0]))

    examples = [
        {"id": "short", "full": {"value": Tensor([2.0])}, "supervised_tokens": 2},
        {"id": "long", "full": {"value": Tensor([4.0])}, "supervised_tokens": 6},
    ]
    metrics = train.evaluate(Model(), examples)
    assert metrics["loss"] == 3.5
    assert metrics["supervised_tokens"] == 8


def test_generation_receives_prompt_only_and_decodes_only_new_tokens(fake_torch):
    class Model:
        def eval(self):
            pass

        def generate(self, **kwargs):
            assert set(kwargs) == {"input_ids", "max_new_tokens", "do_sample", "use_cache"}
            assert kwargs["input_ids"].tolist() == [[1, 2, 3]]
            assert kwargs["do_sample"] is False
            return Tensor([[1, 2, 3, 8, 9]])

    class Decoder:
        def batch_decode(self, values, *, skip_special_tokens):
            assert values.tolist() == [[8, 9]]
            assert skip_special_tokens is True
            return ["generated completion"]

    example = {
        "prompt": {"input_ids": Tensor([[1, 2, 3]])},
        "full": {"input_ids": Tensor([[1, 2, 3, 42]]), "labels": Tensor([[-100, -100, -100, 42]])},
    }
    assert train.generate(Model(), Decoder(), example, 20) == "generated completion"


@pytest.mark.parametrize("count,bf16", [(0, True), (2, True), (1, False)])
def test_cuda_guard_rejects_wrong_allocation_or_precision(count, bf16):
    torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: count > 0,
            device_count=lambda: count,
            is_bf16_supported=lambda: bf16,
        )
    )
    with pytest.raises(RuntimeError):
        train.require_single_cuda_gpu(torch)


def test_output_guard_preserves_partial_training_and_allows_worker_preflight(tmp_path):
    (tmp_path / "gpus.csv").write_text("preflight")
    train.prepare_output_directory(tmp_path)
    (tmp_path / "config.json").write_text("previous config")
    with pytest.raises(FileExistsError):
        train.prepare_output_directory(tmp_path)
    assert (tmp_path / "config.json").read_text() == "previous config"
    assert (tmp_path / "gpus.csv").read_text() == "preflight"


def test_json_output_rejects_nonfinite_metrics_without_replacing_record(tmp_path):
    output = tmp_path / "metrics.json"
    train.write_json(output, {"status": "pending_wandb_sync"})
    with pytest.raises(ValueError):
        train.write_json(output, {"loss": math.nan})
    assert json.loads(output.read_text()) == {"status": "pending_wandb_sync"}


def test_python_parse_probe_never_executes_generated_program(tmp_path):
    marker = tmp_path / "must-not-exist"
    source = f"from pathlib import Path\nPath({str(marker)!r}).write_text('executed')"
    assert train.python_parses(source)
    assert not marker.exists()


def test_multiturn_history_load_rows_security_hash_and_leakage_guards(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "t1.png").write_bytes(b"target-1")
    (data / "diff1.png").write_bytes(b"diff-1")
    (data / "v1.png").write_bytes(b"val-target-1")
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"escape")
    (data / "escape.png").symlink_to(outside)

    mt_row = {
        "id": "train-mt-1",
        "split": "train",
        "prompt": "Solve multi-step math expression",
        "image": "t1.png",
        "history": [
            {
                "code": "draft_code()",
                "feedback_text": "Turn 1 diff: fix missing term.",
                "feedback_image": "diff1.png",
            }
        ],
        "raw_completion": (
            "<|message_model|><|content_thinking|>fix<|end_message|>"
            "<|message_model|><|content_text|>fixed()<|end_message|>"
        ),
    }
    # Same task can contribute both a 1-shot row and a multi-turn repair row in train
    oneshot_row = {
        "id": "train-1s-1",
        "split": "train",
        "prompt": "Solve multi-step math expression",
        "image": "t1.png",
        "raw_completion": (
            "<|message_model|><|content_thinking|>ok<|end_message|>"
            "<|message_model|><|content_text|>good()<|end_message|>"
        ),
    }
    val_row = {
        "id": "val-1",
        "split": "validation",
        "prompt": "Evaluate arithmetic tree",
        "image": "v1.png",
        "raw_completion": "<|message_model|><|content_text|>solve_tree()<|end_message|>",
    }
    write_rows(data, [oneshot_row, mt_row, val_row])
    tr, ev, digest_a = train.load_rows(data, vision=True, raw_completion=True)
    assert len(tr) == 2 and len(ev) == 1
    assert tr[1]["resolved_history"][0]["feedback_image"] == str((data / "diff1.png").resolve())

    # Modifying feedback_image bytes must change dataset_sha256
    (data / "diff1.png").write_bytes(b"diff-1-modified")
    _, _, digest_b = train.load_rows(data, vision=True, raw_completion=True)
    assert digest_a != digest_b

    # Symlink escape in feedback_image must fail closed
    bad_escape = dict(
        mt_row, history=[{"code": "x", "feedback_text": "fix", "feedback_image": "escape.png"}]
    )
    write_rows(data, [bad_escape, val_row])
    with pytest.raises(ValueError, match="escapes data directory"):
        train.load_rows(data, vision=True, raw_completion=True)

    # Cross-split leakage (train multi-turn vs eval 1-shot on same prompt+image) fails closed
    leaked_val = dict(val_row, prompt="Solve multi-step math expression", image="t1.png")
    write_rows(data, [mt_row, leaked_val])
    with pytest.raises(ValueError, match="same model input"):
        train.load_rows(data, vision=True, raw_completion=True)


def test_multiturn_inkling_encode_masks_all_prior_turns_and_passes_all_images(
    tmp_path, monkeypatch
):
    img_a = object()
    img_b = object()
    p_a = tmp_path / "target.png"
    p_b = tmp_path / "diff.png"
    p_a.write_bytes(b"a")
    p_b.write_bytes(b"b")

    def fake_open(path):
        obj = img_a if Path(path) == p_a else img_b
        return contextlib.nullcontext(
            SimpleNamespace(convert=lambda mode: obj if mode == "RGB" else None)
        )

    monkeypatch.setitem(sys.modules, "PIL", SimpleNamespace(Image=SimpleNamespace(open=fake_open)))

    class FakeTensor:
        def __init__(self, vals, dtype="int64"):
            self.vals = vals
            self.dtype = dtype
            self.shape = (len(vals), len(vals[0]))

        def __getitem__(self, idx):
            return FakeTensor([self.vals[idx]], self.dtype) if isinstance(idx, int) else self

        def tolist(self):
            return self.vals[0] if len(self.vals) == 1 else self.vals

        def numel(self):
            return self.shape[0] * self.shape[1]

    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            tensor=lambda vals, dtype: FakeTensor(vals, dtype),
            equal=lambda a, b: a.vals == b.vals,
        ),
    )

    seen_images = []

    class MultiImageByteProcessor:
        def __call__(self, *, text, images, return_tensors, padding, truncation):
            seen_images.append(list(images))
            ids = list(text[0].encode("utf-8"))
            return {
                "input_ids": FakeTensor([ids]),
                "attention_mask": FakeTensor([[1] * len(ids)]),
                "pixel_values": FakeTensor([[float(len(images))]]),
                "image_grid_thw": FakeTensor([[len(images), 2, 2]]),
            }

    row_item = {
        "id": "mt-encode-1",
        "prompt": "Repair arithmetic helper",
        "image_path": p_a,
        "resolved_history": [
            {
                "code": "bad_draft_code()",
                "feedback_text": "Check output mismatch on negative input.",
                "feedback_image": str(p_b),
            }
        ],
        "target": (
            "<|message_model|><|content_thinking|>repair plan<|end_message|>"
            "<|message_model|><|content_text|>good_code()<|end_message|>"
        ),
    }
    encoded = train.encode(
        row_item,
        MultiImageByteProcessor(),
        vision=True,
        max_length=4096,
        is_inkling=True,
        reasoning_effort="0.2",
        raw_completion=True,
    )
    assert seen_images == [[img_a, img_b], [img_a, img_b]]
    prompt_len = encoded["prompt_tokens"]
    full_ids = encoded["full"]["input_ids"].vals[0]
    labels = encoded["full"]["labels"].vals[0]
    assert labels[:prompt_len] == [-100] * prompt_len
    assert labels[prompt_len:] == full_ids[prompt_len:]
    supervised_text = bytes(labels[prompt_len:]).decode("utf-8")
    assert supervised_text.startswith("<|message_model|><|content_thinking|>repair plan")
    assert supervised_text.endswith("<|content_model_end_sampling|>")
    assert "bad_draft_code" not in supervised_text
    assert "negative input" not in supervised_text


def test_cli_accepts_init_adapter_path(tmp_path):
    adapter_dir = tmp_path / "prev_adapter"
    parsed = train.arguments(cli_args(tmp_path) + ["--init-adapter", str(adapter_dir)])
    assert parsed.init_adapter == adapter_dir


def test_torch_completion_only_ce_loss_matches_full_masked_ce():
    import torch
    import torch.nn.functional as F

    torch.manual_seed(11)

    class ToyCausalLM(torch.nn.Module):
        def __init__(self, vocab: int = 13, dim: int = 8) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(vocab, dim)
            self.proj = torch.nn.Linear(dim, dim, bias=False)
            self.lm_head = torch.nn.Linear(dim, vocab, bias=False)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            labels: torch.Tensor | None = None,
            *,
            use_cache: bool = False,
            logits_to_keep: int = 0,
        ):
            assert use_cache is False
            hidden = torch.tanh(self.proj(self.emb(input_ids)))
            if logits_to_keep > 0:
                hidden = hidden[:, -logits_to_keep:, :]
            logits = self.lm_head(hidden)
            loss = None
            if labels is not None:
                shift_logits = logits[:, :-1, :].reshape(-1, logits.shape[-1]).float()
                shift_labels = labels[:, 1:].reshape(-1)
                loss = F.cross_entropy(shift_logits, shift_labels, ignore_index=-100)
            return SimpleNamespace(logits=logits, loss=loss)

    model = ToyCausalLM()
    assert train.model_supports_logits_to_keep(model) is True

    prompt_tokens = 4
    input_ids = torch.tensor([[1, 5, 2, 7, 9, 4, 11]])
    attention_mask = torch.ones_like(input_ids)
    labels = torch.tensor([[-100, -100, -100, -100, 9, 4, 11]])
    batch = {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

    full_loss = train.compute_sft_loss(model, batch, completion_only_logits=False)
    full_loss.backward()
    full_grads = {name: p.grad.detach().clone() for name, p in model.named_parameters()}

    model.zero_grad(set_to_none=True)
    kept_loss = train.compute_sft_loss(
        model, batch, prompt_tokens=prompt_tokens, completion_only_logits=True
    )
    kept_loss.backward()
    kept_grads = {name: p.grad.detach().clone() for name, p in model.named_parameters()}

    assert torch.allclose(kept_loss, full_loss, rtol=1e-6, atol=1e-6)
    for name in full_grads:
        assert torch.allclose(kept_grads[name], full_grads[name], rtol=1e-6, atol=1e-6)

    # Also verify inferred prompt boundary works when prompt_tokens is omitted.
    inferred_loss = train.compute_sft_loss(model, batch, completion_only_logits=True)
    assert torch.allclose(inferred_loss, full_loss, rtol=1e-6, atol=1e-6)

    # Fail closed if prompt positions are not strictly masked to -100.
    unmasked_batch = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": torch.tensor([[-100, 5, -100, -100, 9, 4, 11]]),
    }
    with pytest.raises(ValueError, match="-100"):
        train.completion_only_ce_loss(model, unmasked_batch, prompt_tokens)


def test_load_rows_optional_images_and_steps_ceiling_v02(tmp_path):
    (tmp_path / "a.png").write_bytes(b"img-a")
    write_rows(
        tmp_path,
        [
            row("t-vis", "train", "p1", image="a.png"),
            row("t-txt", "train", "p2"),
            row("e-txt", "eval", "p3"),
        ],
    )
    tr, ev, _ = train.load_rows(tmp_path, vision=True, optional_images=True)
    assert [r["has_image"] for r in tr] == [True, False]
    assert tr[1]["image_path"] is None and ev[0]["image_path"] is None

    parsed = train.arguments(cli_args(tmp_path) + ["--steps", "10000", "--save-every", "100"])
    assert parsed.steps == 10000 and parsed.save_every == 100
