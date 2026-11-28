"""Actual CPU PEFT/AdamW continuation tests; no model downloads or GPU jobs."""

import copy
import errno
import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
numpy = pytest.importorskip("numpy")
pytest.importorskip("safetensors")

from nlop.rl_lora import checkpoint  # noqa: E402

IDENTITY = {
    "model": "local-tiny-pinned-base",
    "revision": "a" * 40,
    "processor_sha256": "b" * 64,
    "dataset_sha256": "c" * 64,
    "objective": "test-step-boundary",
    "lr": 0.01,
    "evaluator_identity": {"sha256": "d" * 64},
}


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = torch.nn.Linear(4, 4)
        self.v_proj = torch.nn.Linear(4, 2)

    def forward(self, inputs):
        return self.v_proj(torch.tanh(self.q_proj(inputs)))


def model_optimizer():
    # Reconstruct the same frozen base without downloading anything.
    torch.manual_seed(123)
    model = peft.get_peft_model(
        TinyModel(),
        peft.LoraConfig(
            r=2,
            lora_alpha=4,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.2,
            bias="none",
        ),
    )
    model.train()
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=0.01,
    )
    return model, optimizer


def state():
    return {
        "step": 0,
        "policy_version": 0,
        "optimizer_steps": 0,
        "order": [2, 0, 3, 1],
        "cursor": 0,
        "history": [],
        "current_run": {"id": "original-run", "url": "https://tracker.example/original"},
        "parent_run": None,
    }


def update(model, optimizer, saved_state):
    task = saved_state["order"][saved_state["cursor"]]
    inputs = torch.randn(3, 4) + random.random() + float(numpy.random.random())
    target = torch.full((3, 2), task / 4)
    optimizer.zero_grad(set_to_none=True)
    loss = torch.nn.functional.mse_loss(model(inputs), target)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    saved_state["cursor"] += 1
    saved_state["step"] += 1
    saved_state["policy_version"] += 1
    saved_state["optimizer_steps"] += 1
    saved_state["history"].append(float(loss.detach()))
    return inputs, float(loss.detach())


def assert_nested_equal(first, second):
    if isinstance(first, torch.Tensor):
        assert torch.equal(first, second)
    elif isinstance(first, dict):
        assert first.keys() == second.keys()
        for key in first:
            assert_nested_equal(first[key], second[key])
    elif isinstance(first, (list, tuple)):
        assert len(first) == len(second)
        for left, right in zip(first, second, strict=True):
            assert_nested_equal(left, right)
    else:
        assert first == second


@pytest.fixture
def saved(tmp_path):
    random.seed(17)
    numpy.random.seed(29)
    model, optimizer = model_optimizer()
    progress = state()
    update(model, optimizer, progress)
    path = checkpoint.save_checkpoint(
        tmp_path / "step-000001",
        model,
        optimizer,
        state=progress,
        identity=IDENTITY,
    )
    return path, model, optimizer, progress


def test_reconstructed_training_matches_uninterrupted_next_update(saved):
    path, original_model, original_optimizer, progress = saved
    expected_input, expected_loss = update(original_model, original_optimizer, progress)
    expected_parameters = copy.deepcopy(original_model.state_dict())
    expected_optimizer = copy.deepcopy(original_optimizer.state_dict())
    expected_draws = (random.random(), float(numpy.random.random()), torch.rand(4))

    random.seed(999)
    numpy.random.seed(999)
    resumed_model, resumed_optimizer = model_optimizer()
    restored = checkpoint.load_checkpoint(
        path,
        resumed_model,
        resumed_optimizer,
        expected_identity=IDENTITY,
    )
    assert restored["cursor"] == 1
    assert restored["step"] == restored["policy_version"] == 1
    assert restored["current_run"]["id"] == "original-run"
    actual_input, actual_loss = update(resumed_model, resumed_optimizer, restored)
    assert torch.equal(actual_input, expected_input)
    assert actual_loss == expected_loss
    assert_nested_equal(resumed_model.state_dict(), expected_parameters)
    assert_nested_equal(resumed_optimizer.state_dict(), expected_optimizer)
    assert restored == progress
    assert random.random() == expected_draws[0]
    assert float(numpy.random.random()) == expected_draws[1]
    assert torch.equal(torch.rand(4), expected_draws[2])
    assert all(
        parameter.requires_grad
        for group in resumed_optimizer.param_groups
        for parameter in group["params"]
    )


def test_inspection_is_lazy_and_returns_verified_parent_state(saved):
    path, *_ = saved
    code = (
        "import json,sys; from nlop.rl_lora.checkpoint import inspect_checkpoint; "
        "result=inspect_checkpoint(sys.argv[1]); "
        "assert 'torch' not in sys.modules and 'peft' not in sys.modules; "
        "print(json.dumps(result['state']))"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    result = subprocess.run(
        [sys.executable, "-c", code, str(path)], capture_output=True, text=True, check=True, env=env
    )
    assert json.loads(result.stdout)["current_run"]["id"] == "original-run"


def test_serialized_optimizer_and_rng_always_use_weights_only(saved, monkeypatch):
    path, *_ = saved
    model, optimizer = model_optimizer()
    original = torch.load
    calls = []

    def observed(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, "load", observed)
    checkpoint.load_checkpoint(path, model, optimizer, expected_identity=IDENTITY)
    assert len(calls) == 2
    assert all(call["weights_only"] is True and call["map_location"] == "cpu" for call in calls)


@pytest.mark.parametrize(
    "filename",
    [
        "optimizer.pt",
        "rng.pt",
        "adapter/adapter_model.safetensors",
        "state.json",
    ],
)
def test_tampering_fails_before_deserialization_or_mutation(saved, monkeypatch, filename):
    path, *_ = saved
    model, optimizer = model_optimizer()
    before = copy.deepcopy(model.state_dict())
    original_rng = torch.get_rng_state().clone()
    (path / filename).write_bytes((path / filename).read_bytes() + b"tampered")

    def forbidden(*_args, **_kwargs):
        pytest.fail("Tensor deserialization preceded integrity validation")

    monkeypatch.setattr(torch, "load", forbidden)
    with pytest.raises(checkpoint.CheckpointError, match="integrity"):
        checkpoint.load_checkpoint(path, model, optimizer, expected_identity=IDENTITY)
    assert_nested_equal(before, model.state_dict())
    assert optimizer.state_dict()["state"] == {}
    assert torch.equal(original_rng, torch.get_rng_state())


@pytest.mark.parametrize("filename", ["manifest.json", "rng.json", "optimizer.pt"])
def test_missing_snapshot_members_fail_closed(saved, filename):
    path, *_ = saved
    (path / filename).unlink()
    with pytest.raises(checkpoint.CheckpointError, match="complete"):
        checkpoint.inspect_checkpoint(path)


def test_incompatible_identity_fails_before_tensor_deserialization(saved, monkeypatch):
    path, *_ = saved
    model, optimizer = model_optimizer()
    monkeypatch.setattr(torch, "load", lambda *_a, **_kw: pytest.fail("Unexpected tensor read"))
    with pytest.raises(checkpoint.CheckpointError, match="identity"):
        checkpoint.load_checkpoint(
            path, model, optimizer, expected_identity={**IDENTITY, "dataset_sha256": "e" * 64}
        )


def test_optimizer_parameter_order_is_checked_before_load(saved, monkeypatch):
    path, *_ = saved
    model, _optimizer = model_optimizer()
    optimizer = torch.optim.AdamW(
        list(reversed([parameter for parameter in model.parameters() if parameter.requires_grad])),
        lr=0.01,
    )
    monkeypatch.setattr(torch, "load", lambda *_a, **_kw: pytest.fail("Unexpected tensor read"))
    with pytest.raises(checkpoint.CheckpointError, match="parameter mapping"):
        checkpoint.load_checkpoint(path, model, optimizer, expected_identity=IDENTITY)


def rehash(path, filename):
    manifest = json.loads((path / "manifest.json").read_text())
    contents = (path / filename).read_bytes()
    manifest["files"][filename] = {
        "bytes": len(contents),
        "sha256": hashlib.sha256(contents).hexdigest(),
    }
    (path / "manifest.json").write_text(json.dumps(manifest))


def test_invalid_optimizer_structure_does_not_mutate_model(saved):
    path, *_ = saved
    torch.save({"state": {}, "param_groups": []}, path / "optimizer.pt")
    rehash(path, "optimizer.pt")
    model, optimizer = model_optimizer()
    before = copy.deepcopy(model.state_dict())
    with pytest.raises(checkpoint.CheckpointError, match="Optimizer state"):
        checkpoint.load_checkpoint(path, model, optimizer, expected_identity=IDENTITY)
    assert_nested_equal(before, model.state_dict())


def test_invalid_rng_structure_does_not_mutate_model(saved):
    path, *_ = saved
    torch.save({"cpu": torch.ones(2), "cuda": []}, path / "rng.pt")
    rehash(path, "rng.pt")
    model, optimizer = model_optimizer()
    before = copy.deepcopy(model.state_dict())
    with pytest.raises(checkpoint.CheckpointError, match="RNG state"):
        checkpoint.load_checkpoint(path, model, optimizer, expected_identity=IDENTITY)
    assert_nested_equal(before, model.state_dict())


def test_symlinks_and_manifest_traversal_are_rejected(saved, tmp_path):
    path, *_ = saved
    link = tmp_path / "checkpoint-link"
    link.symlink_to(path, target_is_directory=True)
    with pytest.raises(checkpoint.CheckpointError, match="symlink"):
        checkpoint.inspect_checkpoint(link)
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["files"]["../outside"] = manifest["files"].pop("optimizer.pt")
    (path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(checkpoint.CheckpointError, match="file names"):
        checkpoint.inspect_checkpoint(path)


def test_member_symlinks_rejected_even_if_target_has_identical_bytes(saved, tmp_path):
    path, *_ = saved
    outside = tmp_path / "optimizer-copy.pt"
    outside.write_bytes((path / "optimizer.pt").read_bytes())
    (path / "optimizer.pt").unlink()
    (path / "optimizer.pt").symlink_to(outside)
    with pytest.raises(checkpoint.CheckpointError, match="symlink"):
        checkpoint.inspect_checkpoint(path)


def test_save_rejects_pending_gradients(tmp_path):
    model, optimizer = model_optimizer()
    model(torch.ones(1, 4)).sum().backward()
    with pytest.raises(checkpoint.CheckpointError, match="Clear gradients"):
        checkpoint.save_checkpoint(
            tmp_path / "pending", model, optimizer, state=state(), identity=IDENTITY
        )
    assert not (tmp_path / "pending").exists()


def test_existing_checkpoint_is_never_overwritten(saved):
    path, model, optimizer, progress = saved
    original = (path / "manifest.json").read_bytes()
    with pytest.raises(FileExistsError):
        checkpoint.save_checkpoint(path, model, optimizer, state=progress, identity=IDENTITY)
    assert (path / "manifest.json").read_bytes() == original


def test_publish_does_not_replace_directory_created_during_save(tmp_path, monkeypatch):
    model, optimizer = model_optimizer()
    original = checkpoint._rename_exclusive

    def concurrent_directory(source, destination):
        destination.mkdir()
        original(source, destination)

    monkeypatch.setattr(checkpoint, "_rename_exclusive", concurrent_directory)
    with pytest.raises(FileExistsError):
        checkpoint.save_checkpoint(
            tmp_path / "step", model, optimizer, state=state(), identity=IDENTITY
        )
    assert (tmp_path / "step").is_dir()
    assert list((tmp_path / "step").iterdir()) == []
    assert list(tmp_path.iterdir()) == [tmp_path / "step"]


def test_interrupted_publication_leaves_no_incomplete_checkpoint(tmp_path, monkeypatch):
    model, optimizer = model_optimizer()

    def fail(_source, _destination):
        raise OSError("simulated publication failure")

    monkeypatch.setattr(checkpoint, "_rename_exclusive", fail)
    with pytest.raises(OSError, match="publication"):
        checkpoint.save_checkpoint(
            tmp_path / "step", model, optimizer, state=state(), identity=IDENTITY
        )
    assert list(tmp_path.iterdir()) == []


def test_unsupported_exclusive_rename_uses_manifest_commit_marker(tmp_path, monkeypatch):
    model, optimizer = model_optimizer()
    progress = state()
    update(model, optimizer, progress)

    def unsupported(_source, _destination):
        raise OSError(errno.EINVAL, "Filesystem lacks exclusive rename")

    original_link = checkpoint.os.link
    observations = []

    def publish_marker(source, destination, **kwargs):
        root = Path(destination).parent
        with pytest.raises(checkpoint.CheckpointError, match="complete"):
            checkpoint.inspect_checkpoint(root)
        observations.append(
            {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
        )
        original_link(source, destination, **kwargs)

    monkeypatch.setattr(checkpoint, "_rename_exclusive", unsupported)
    monkeypatch.setattr(checkpoint.os, "link", publish_marker)
    path = checkpoint.save_checkpoint(
        tmp_path / "fallback", model, optimizer, state=progress, identity=IDENTITY
    )
    assert observations == [checkpoint._FILES]
    assert checkpoint.inspect_checkpoint(path)["state"] == progress
    restored_model, restored_optimizer = model_optimizer()
    restored = checkpoint.load_checkpoint(
        path, restored_model, restored_optimizer, expected_identity=IDENTITY
    )
    assert restored == progress
    assert_nested_equal(model.state_dict(), restored_model.state_dict())
    assert_nested_equal(optimizer.state_dict(), restored_optimizer.state_dict())
    assert list(tmp_path.iterdir()) == [path]


def test_fallback_failure_before_manifest_cannot_publish_partial_snapshot(tmp_path, monkeypatch):
    model, optimizer = model_optimizer()

    def unsupported(_source, _destination):
        raise OSError(errno.ENOTSUP, "Filesystem lacks exclusive rename")

    def fail_marker(_source, _destination, **_kwargs):
        raise OSError("simulated manifest publication failure")

    monkeypatch.setattr(checkpoint, "_rename_exclusive", unsupported)
    monkeypatch.setattr(checkpoint.os, "link", fail_marker)
    with pytest.raises(OSError, match="manifest publication"):
        checkpoint.save_checkpoint(
            tmp_path / "fallback", model, optimizer, state=state(), identity=IDENTITY
        )
    assert list(tmp_path.iterdir()) == []


def test_fallback_respects_a_destination_created_during_save(tmp_path, monkeypatch):
    model, optimizer = model_optimizer()
    destination = tmp_path / "fallback"

    def concurrent_claim(_source, path):
        path.mkdir()
        (path / "owned-by-other-attempt").write_text("preserve me")
        raise OSError(errno.EINVAL, "Filesystem lacks exclusive rename")

    monkeypatch.setattr(checkpoint, "_rename_exclusive", concurrent_claim)
    with pytest.raises(FileExistsError):
        checkpoint.save_checkpoint(destination, model, optimizer, state=state(), identity=IDENTITY)
    assert (destination / "owned-by-other-attempt").read_text() == "preserve me"
    assert list(tmp_path.iterdir()) == [destination]


def test_incomplete_data_cursor_is_rejected_before_save(tmp_path):
    model, optimizer = model_optimizer()
    broken = state()
    del broken["cursor"]
    with pytest.raises(checkpoint.CheckpointError, match="cursor"):
        checkpoint.save_checkpoint(
            tmp_path / "step", model, optimizer, state=broken, identity=IDENTITY
        )


def test_wandb_disabled_current_run_none_or_omitted_succeeds(tmp_path):
    model, optimizer = model_optimizer()
    state_none = {**state(), "current_run": None}
    path_none = checkpoint.save_checkpoint(
        tmp_path / "step-none", model, optimizer, state=state_none, identity=IDENTITY
    )
    inspected_none = checkpoint.inspect_checkpoint(path_none, expected_identity=IDENTITY)
    assert inspected_none["state"]["current_run"] is None
    assert inspected_none["manifest"]["kind"] == "nlop.peft-step-boundary"

    resumed_model, resumed_optimizer = model_optimizer()
    restored_none = checkpoint.load_checkpoint(
        path_none, resumed_model, resumed_optimizer, expected_identity=IDENTITY
    )
    assert restored_none["current_run"] is None

    state_omitted = state()
    del state_omitted["current_run"]
    path_omitted = checkpoint.save_checkpoint(
        tmp_path / "step-omitted", model, optimizer, state=state_omitted, identity=IDENTITY
    )
    inspected_omitted = checkpoint.inspect_checkpoint(path_omitted, expected_identity=IDENTITY)
    assert "current_run" not in inspected_omitted["state"]


@pytest.mark.parametrize(
    "bad_run",
    [
        "not-a-dict",
        123,
        [],
        {},
        {"id": "missing-url"},
        {"url": "https://tracker.example/missing-id"},
    ],
)
def test_malformed_current_run_fails_closed(tmp_path, bad_run):
    model, optimizer = model_optimizer()
    broken = {**state(), "current_run": bad_run}
    with pytest.raises(checkpoint.CheckpointError, match="current_run"):
        checkpoint.save_checkpoint(
            tmp_path / "bad-run", model, optimizer, state=broken, identity=IDENTITY
        )
