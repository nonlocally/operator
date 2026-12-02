"""CPU unit tests for RL hot-reload ``staging/`` adapter auto-pruning."""

from __future__ import annotations

import errno
import logging
import shutil
from pathlib import Path

import pytest

from nlop import rl_lora
from nlop.node_lora import fsdp_grpo
from nlop.rl_lora import vllm_train
from nlop.rl_lora.vllm_train import DEFAULT_STAGING_KEEP_LAST, prune_staging_adapters

PIN = "0123456789abcdef0123456789abcdef01234567"
TEST_MODEL = "nonlocally/test-moe-model"


def _make_adapter_dir(root: Path, name: str) -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "adapter_model.safetensors").write_bytes(b"fake-weights-" + name.encode("utf-8"))
    (d / "adapter_config.json").write_text('{"r": 16}\n', encoding="utf-8")
    return d


def test_prune_staging_adapters_keeps_newest_and_deletes_in_numeric_order(tmp_path: Path) -> None:
    # Zero-padded vllm_vNNNNNN convention used by vllm_train.py / fsdp_grpo.py
    padded_dir = tmp_path / "staging_padded"
    padded_dir.mkdir()
    for ver in (0, 1, 2, 9, 10, 11, 12):
        _make_adapter_dir(padded_dir, f"vllm_v{ver:06d}")

    removed = prune_staging_adapters(padded_dir, keep_last=3)
    assert removed == [
        padded_dir / "vllm_v000000",
        padded_dir / "vllm_v000001",
        padded_dir / "vllm_v000002",
        padded_dir / "vllm_v000009",
    ]
    remaining = sorted(p.name for p in padded_dir.iterdir())
    assert remaining == ["vllm_v000010", "vllm_v000011", "vllm_v000012"]

    # Unpadded multi-digit names must also sort numerically (v9 < v10, NOT lexicographically)
    unpadded_dir = tmp_path / "staging_unpadded"
    unpadded_dir.mkdir()
    for ver in (1, 2, 3, 9, 10, 11, 12):
        _make_adapter_dir(unpadded_dir, f"vllm_v{ver}")

    removed_unpadded = prune_staging_adapters(unpadded_dir, keep_last=3)
    assert removed_unpadded == [
        unpadded_dir / "vllm_v1",
        unpadded_dir / "vllm_v2",
        unpadded_dir / "vllm_v3",
        unpadded_dir / "vllm_v9",
    ]
    remaining_unpadded = sorted(p.name for p in unpadded_dir.iterdir())
    assert remaining_unpadded == ["vllm_v10", "vllm_v11", "vllm_v12"]


def test_prune_staging_adapters_prunes_hf_and_vllm_prefixes_independently(tmp_path: Path) -> None:
    staging_dir = tmp_path / "staging"
    staging_dir.mkdir()
    for ver in range(6):
        _make_adapter_dir(staging_dir, f"hf_v{ver:06d}")
        _make_adapter_dir(staging_dir, f"vllm_v{ver:06d}")
    # Orphan newer hf export (e.g. interrupted before vllm export): vllm still retains its newest 3
    _make_adapter_dir(staging_dir, "hf_v000006")

    removed = prune_staging_adapters(staging_dir, keep_last=3)
    assert removed == [
        staging_dir / "hf_v000000",
        staging_dir / "vllm_v000000",
        staging_dir / "hf_v000001",
        staging_dir / "vllm_v000001",
        staging_dir / "hf_v000002",
        staging_dir / "vllm_v000002",
        staging_dir / "hf_v000003",
    ]
    remaining = sorted(p.name for p in staging_dir.iterdir())
    assert remaining == [
        "hf_v000004",
        "hf_v000005",
        "hf_v000006",
        "vllm_v000003",
        "vllm_v000004",
        "vllm_v000005",
    ]


def test_prune_staging_adapters_respects_protected_paths_even_when_older(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staging_dir = tmp_path / "staging"
    staging_dir.mkdir()
    for ver in range(6):
        _make_adapter_dir(staging_dir, f"vllm_v{ver:06d}")

    external_ckpt_dir = tmp_path / "checkpoints" / "step-000010" / "adapter_vllm"
    external_ckpt_dir.mkdir(parents=True)

    # Mix resolved, relative, and external paths in `protected`
    monkeypatch.chdir(tmp_path)
    protected = {
        staging_dir.resolve() / "vllm_v000000",
        Path("staging") / "vllm_v000002",
        external_ckpt_dir,
    }
    removed = prune_staging_adapters(staging_dir, keep_last=2, protected=protected)
    assert removed == [
        staging_dir / "vllm_v000001",
        staging_dir / "vllm_v000003",
    ]
    remaining = sorted(p.name for p in staging_dir.iterdir())
    assert remaining == ["vllm_v000000", "vllm_v000002", "vllm_v000004", "vllm_v000005"]
    assert external_ckpt_dir.is_dir()


def test_prune_staging_adapters_disabled_when_keep_last_nonpositive(tmp_path: Path) -> None:
    staging_dir = tmp_path / "staging"
    staging_dir.mkdir()
    for ver in range(5):
        _make_adapter_dir(staging_dir, f"vllm_v{ver:06d}")
        _make_adapter_dir(staging_dir, f"hf_v{ver:06d}")

    assert prune_staging_adapters(staging_dir, keep_last=0) == []
    assert prune_staging_adapters(staging_dir, keep_last=-2) == []
    assert len(list(staging_dir.iterdir())) == 10

    # Non-existent directory is a clean no-op
    assert prune_staging_adapters(tmp_path / "does_not_exist", keep_last=3) == []

    # Booleans are rejected rather than silently treated as 0/1
    with pytest.raises(TypeError, match="integer"):
        prune_staging_adapters(staging_dir, keep_last=True)


def test_prune_staging_adapters_leaves_non_versioned_entries_and_symlinks_untouched(
    tmp_path: Path,
) -> None:
    staging_dir = tmp_path / "staging"
    staging_dir.mkdir()
    for ver in range(5):
        _make_adapter_dir(staging_dir, f"vllm_v{ver:06d}")

    # Non-versioned files and directories
    (staging_dir / "notes.txt").write_text("keep me\n", encoding="utf-8")
    (staging_dir / "hf_v000000").write_text("file not dir\n", encoding="utf-8")
    for name in ("custom_backup", "vllm_latest", "hf_v", "vllm_v000000_bak", "policy-v000000"):
        d = staging_dir / name
        d.mkdir()
        (d / "sentinel.txt").write_text("intact", encoding="utf-8")

    # Symlinked directory matching the version regex must NEVER be followed or removed
    outside_target = tmp_path / "outside_adapter"
    outside_target.mkdir()
    (outside_target / "important.bin").write_bytes(b"do-not-delete")
    symlink_entry = staging_dir / "hf_v000001"
    symlink_entry.symlink_to(outside_target, target_is_directory=True)

    # Also add real hf_v000002..hf_v000005 so hf_v000001 would be "old" if symlinks weren't skipped
    for ver in range(2, 6):
        _make_adapter_dir(staging_dir, f"hf_v{ver:06d}")

    removed = prune_staging_adapters(staging_dir, keep_last=2)
    assert removed == [
        staging_dir / "vllm_v000000",
        staging_dir / "vllm_v000001",
        staging_dir / "hf_v000002",
        staging_dir / "vllm_v000002",
        staging_dir / "hf_v000003",
    ]
    assert (staging_dir / "notes.txt").read_text(encoding="utf-8") == "keep me\n"
    assert (staging_dir / "hf_v000000").read_text(encoding="utf-8") == "file not dir\n"
    for name in ("custom_backup", "vllm_latest", "hf_v", "vllm_v000000_bak", "policy-v000000"):
        assert (staging_dir / name / "sentinel.txt").read_text(encoding="utf-8") == "intact"
    assert symlink_entry.is_symlink()
    assert (outside_target / "important.bin").read_bytes() == b"do-not-delete"


def test_prune_staging_adapters_handles_oserror_gracefully_and_logs_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    staging_dir = tmp_path / "staging"
    staging_dir.mkdir()
    for ver in range(6):
        _make_adapter_dir(staging_dir, f"vllm_v{ver:06d}")

    real_rmtree = shutil.rmtree
    flaky_target = staging_dir / "vllm_v000001"
    seen_ignore_errors: list[bool] = []

    def _flaky_rmtree(path: Path | str, ignore_errors: bool = False, *args, **kwargs) -> None:
        seen_ignore_errors.append(ignore_errors)
        if Path(path) == flaky_target:
            raise OSError(errno.ESTALE, "Stale NFS file handle", str(path))
        real_rmtree(path, ignore_errors=ignore_errors, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", _flaky_rmtree)

    with caplog.at_level(logging.WARNING, logger=vllm_train.__name__):
        removed = prune_staging_adapters(staging_dir, keep_last=3)

    assert all(flag is False for flag in seen_ignore_errors)
    assert removed == [
        staging_dir / "vllm_v000000",
        staging_dir / "vllm_v000002",
    ]
    assert flaky_target.is_dir()
    remaining = sorted(p.name for p in staging_dir.iterdir())
    assert remaining == ["vllm_v000001", "vllm_v000003", "vllm_v000004", "vllm_v000005"]
    assert any(
        "vllm_v000001" in rec.getMessage() and "Stale NFS file handle" in rec.getMessage()
        for rec in caplog.records
    )

    # Listing error on staging_dir also logs warning and returns [] without crashing
    def _failing_iterdir(self: Path):
        if self == staging_dir:
            raise OSError(errno.EIO, "Transient NFS I/O error", str(self))
        return iter(())

    caplog.clear()
    monkeypatch.setattr(Path, "iterdir", _failing_iterdir)
    with caplog.at_level(logging.WARNING, logger=vllm_train.__name__):
        assert prune_staging_adapters(staging_dir, keep_last=3) == []
    assert any("Transient NFS I/O error" in rec.getMessage() for rec in caplog.records)


def test_cli_parses_staging_keep_last_default_and_custom_values(tmp_path: Path) -> None:
    base = [
        "--model",
        TEST_MODEL,
        "--revision",
        PIN,
        "--output-dir",
        str(tmp_path / "out"),
        "--data-dir",
        str(tmp_path / "data"),
    ]
    for parser_fn in (vllm_train.arguments, fsdp_grpo.arguments):
        default_args = parser_fn(base)
        assert default_args.staging_keep_last == DEFAULT_STAGING_KEEP_LAST == 3

        custom_args = parser_fn(base + ["--staging-keep-last", "5"])
        assert custom_args.staging_keep_last == 5

        disabled_args = parser_fn(base + ["--staging-keep-last", "0"])
        assert disabled_args.staging_keep_last == 0

        with pytest.raises(SystemExit):
            parser_fn(base + ["--staging-keep-last", "-1"])

    # Changing --staging-keep-last must NOT change immutable checkpoint training identity
    args_a = vllm_train.arguments(base + ["--staging-keep-last", "3"])
    args_b = vllm_train.arguments(base + ["--staging-keep-last", "0"])
    id_a = vllm_train.build_training_identity(
        args_a,
        curriculum_sha256="a" * 64,
        ref_mode="disable_adapter",
        init_adapter_sha256=None,
        lora_rank=16,
        lora_alpha=32,
        target_modules=["layers.0.self_attn.q_proj"],
        model_family="inkling2_loop",
        effective_r3_mode="replay",
    )
    id_b = vllm_train.build_training_identity(
        args_b,
        curriculum_sha256="a" * 64,
        ref_mode="disable_adapter",
        init_adapter_sha256=None,
        lora_rank=16,
        lora_alpha=32,
        target_modules=["layers.0.self_attn.q_proj"],
        model_family="inkling2_loop",
        effective_r3_mode="replay",
    )
    assert id_a == id_b
    assert "staging_keep_last" not in id_a


@pytest.mark.parametrize("keep_last", [1, 3])
def test_simulated_multistep_rl_lifecycle_bounds_staging_dirs(
    tmp_path: Path, keep_last: int
) -> None:
    """Mirror vllm_train.experiment() rollout -> export -> prune lifecycle over 12 steps."""
    staging_dir = tmp_path / "staging"
    staging_dir.mkdir()
    _make_adapter_dir(staging_dir, "hf_v000000")
    active_vllm_dir = _make_adapter_dir(staging_dir, "vllm_v000000")
    vllm_v0_path = active_vllm_dir
    last_loaded_vllm_dir: Path | None = None
    pv = 0

    for _step in range(1, 13):
        # Rollout uses active_vllm_dir; must exist on disk
        assert active_vllm_dir.is_dir()
        last_loaded_vllm_dir = active_vllm_dir
        protected_after_rollout = {active_vllm_dir}
        if pv < 1:
            protected_after_rollout.add(vllm_v0_path)
        prune_staging_adapters(staging_dir, keep_last=keep_last, protected=protected_after_rollout)
        assert active_vllm_dir.is_dir()

        # Backward updates policy and exports next version
        pv += 1
        _make_adapter_dir(staging_dir, f"hf_v{pv:06d}")
        vllm_cur = _make_adapter_dir(staging_dir, f"vllm_v{pv:06d}")
        active_vllm_dir = vllm_cur

        # Sanity probe at pv == 1 requires both vllm_v0_path and vllm_cur
        if pv == 1:
            assert vllm_v0_path.is_dir()
            assert vllm_cur.is_dir()

        protected_after_export = {active_vllm_dir, last_loaded_vllm_dir}
        prune_staging_adapters(staging_dir, keep_last=keep_last, protected=protected_after_export)
        assert active_vllm_dir.is_dir()
        assert last_loaded_vllm_dir.is_dir()

        hf_dirs = [p for p in staging_dir.iterdir() if p.name.startswith("hf_v")]
        vllm_dirs = [p for p in staging_dir.iterdir() if p.name.startswith("vllm_v")]
        assert len(hf_dirs) <= keep_last
        # With keep_last == 1, previous loaded vLLM dir stays protected until next rollout loads active
        assert len(vllm_dirs) <= max(keep_last, 2)


def test_rl_lora_package_exports_prune_staging_adapters() -> None:
    assert rl_lora.prune_staging_adapters is prune_staging_adapters
    assert rl_lora.DEFAULT_STAGING_KEEP_LAST == 3
