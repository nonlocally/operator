"""Packaging hygiene, stdlib non-shadowing, telemetry, data, workflows, and leakage tests."""

from __future__ import annotations

import ctypes
import errno
import importlib
import importlib.metadata
import json
import os
import re
import subprocess
import sys
import tomllib
import types
from pathlib import Path
from typing import Any

import pytest

import nlop
from nlop import data as nlop_data
from nlop import telemetry, workflows

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"


def test_stdlib_operator_not_shadowed_and_pure_stdlib_import_boundary():
    m3_exports = (
        "CheckpointSafeR3",
        "R3Error",
        "assert_zero_lora_dropout",
        "DEFAULT_ROUTER_CLASS_NAMES",
        "VALID_SCORING_FUNCS",
        "normalized_advantages",
        "clipped_policy_loss",
        "MoERoutingLayout",
        "OffPolicyCorrectionConfig",
        "RolloutSamplingContract",
        "cross_engine_parity_diagnostics",
        "tis_clipped_policy_loss",
        "tis_clipped_policy_loss_reference",
        "verify_prompt_token_alignment",
        "VLLMServerConfig",
        "VLLMRolloutCandidate",
        "VLLMHttpRolloutBackend",
        "VLLMOfflineRolloutBackend",
        "VLLMLoRASyncManager",
        "VLLMGRPOEngine",
        "CheckpointError",
        "save_checkpoint",
        "load_checkpoint",
        "inspect_checkpoint",
        "compute_group_advantages",
        "cosine_warmup_lr_multiplier",
        "dr_grpo_sequence_loss",
        "completion_only_ce_loss",
    )
    probe = (
        "import operator\n"
        "from pathlib import Path\n"
        "assert operator.add(2, 3) == 5\n"
        "assert operator.attrgetter('real')(7) == 7\n"
        "op_path = Path(operator.__file__).resolve()\n"
        f"assert not op_path.is_relative_to(Path({str(SRC_ROOT)!r}).resolve())\n"
        "import sys\n"
        "import nlop\n"
        "import nlop.telemetry\n"
        "import nlop.data\n"
        "import nlop.workflows\n"
        "import nlop.inkling\n"
        "import nlop.model_families\n"
        "import nlop.rewards\n"
        "import nlop.rewards.protocol\n"
        "import nlop.rewards.server\n"
        "import nlop.rewards.client\n"
        "import nlop.rl_lora\n"
        "import nlop.rl_lora.r3\n"
        "import nlop.rl_lora.loss\n"
        "import nlop.rl_lora.vllm_backend\n"
        "import nlop.rl_lora.vllm_worker\n"
        "import nlop.rl_lora.vllm_train\n"
        "import nlop.rl_lora.train\n"
        "import nlop.rl_lora.transport\n"
        "import nlop.rl_lora.checkpoint\n"
        "import nlop.sft_lora\n"
        "import nlop.sft_lora.train\n"
        "import nlop.node_lora\n"
        "import nlop.node_lora.glm5_patches\n"
        "import nlop.node_lora.inkling2_patches\n"
        "import nlop.node_lora.fsdp_loader\n"
        "import nlop.node_lora.vllm_rust_client\n"
        "import nlop.node_lora.fsdp_sft\n"
        "import nlop.node_lora.fsdp_grpo\n"
        "import nlop.service\n"
        "import nlop.service.types\n"
        "import nlop.service.protocol\n"
        "import nlop.service.checkpoints\n"
        "import nlop.service.engine_base\n"
        "import nlop.service.torch_engine\n"
        "import nlop.service.server\n"
        "import nlop.service.client\n"
        "import nlop.service.service_cli\n"
        "assert nlop.RewardServer is nlop.rewards.RewardServer\n"
        "assert nlop.RewardHTTPClient is nlop.rewards.RewardHTTPClient\n"
        "assert nlop.ControlProbe is nlop.rewards.ControlProbe\n"
        "assert nlop.__version__ == '0.1.0'\n"
        f"for name in {m3_exports!r}:\n"
        "    assert getattr(nlop, name) is not None, f'Missing M3 export: {name}'\n"
        "assert nlop.CheckpointSafeR3 is nlop.rl_lora.CheckpointSafeR3\n"
        "assert nlop.normalized_advantages is nlop.rl_lora.normalized_advantages\n"
        "assert nlop.completion_only_ce_loss is nlop.sft_lora.completion_only_ce_loss\n"
        "assert len(nlop.node_lora.__all__) == 74\n"
        "assert len(nlop.__all__) == 142\n"
        "assert 'Inkling2QuantizedFrozenExperts' not in nlop.node_lora.__all__\n"
        "assert 'Inkling2QuantizedFrozenExperts' not in nlop.__all__\n"
        "for name in nlop.node_lora.__all__:\n"
        "    val = getattr(nlop.node_lora, name)\n"
        "    assert val is not None, f'Missing node_lora export: {name}'\n"
        "    assert getattr(nlop, name) is val, f'Mismatched nlop export: {name}'\n"
        "for name in nlop.__all__:\n"
        "    assert getattr(nlop, name) is not None, f'Missing nlop export: {name}'\n"
        "for name in nlop.service.__all__:\n"
        "    assert getattr(nlop.service, name) is not None, f'Missing nlop.service export: {name}'\n"
        "forbidden = {\n"
        "    'torch', 'transformers', 'peft', 'vllm', 'numpy', 'PIL',\n"
        "    'safetensors', 'wandb', 'scipy', 'pyarrow',\n"
        "    'httpx', 'requests', 'fastapi', 'pydantic',\n"
        "}\n"
        "loaded = forbidden & set(sys.modules)\n"
        "assert not loaded, f'Unexpected heavy imports: {loaded}'\n"
        "print('OK')\n"
    )
    env = {**os.environ, "PYTHONPATH": str(SRC_ROOT)}
    out = subprocess.check_output([sys.executable, "-c", probe], env=env, text=True)
    assert out.strip().endswith("OK")

    # CLI --help subprocess checks must also keep heavy ML libs unloaded.
    for mod_name in (
        "nlop.service.service_cli",
        "nlop.sft_lora.train",
        "nlop.rl_lora.train",
        "nlop.rl_lora.vllm_train",
        "nlop.node_lora.fsdp_sft",
        "nlop.node_lora.fsdp_grpo",
    ):
        help_probe = (
            "import importlib, sys\n"
            f"mod = importlib.import_module({mod_name!r})\n"
            "try:\n"
            "    mod.main(['--help'])\n"
            "except SystemExit as exc:\n"
            "    assert exc.code == 0, f'Unexpected exit code: {exc.code}'\n"
            "forbidden = {'torch', 'numpy', 'peft', 'transformers', 'safetensors', 'vllm', 'PIL', 'wandb'}\n"
            "loaded = forbidden & set(sys.modules)\n"
            "assert not loaded, f'CLI --help loaded heavy imports: {loaded}'\n"
            "print('HELP_OK')\n"
        )
        help_out = subprocess.check_output([sys.executable, "-c", help_probe], env=env, text=True)
        assert "HELP_OK" in help_out

    for script_name in (
        "nlop-service",
        "nlop-sft",
        "nlop-rl",
        "nlop-rl-vllm",
        "nlop-node-sft",
        "nlop-node-grpo",
    ):
        script_path = Path(sys.executable).with_name(script_name)
        assert script_path.exists(), f"Missing console entrypoint: {script_path}"
        res = subprocess.run(
            [str(script_path), "--help"], text=True, capture_output=True, check=True
        )
        assert "usage:" in res.stdout.lower()


def test_isolated_clean_env_without_torch_on_sys_path():
    probe = (
        "import importlib.util, operator, sys\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(SRC_ROOT)!r})\n"
        "for missing_pkg in ('torch', 'numpy', 'peft', 'transformers'):\n"
        "    assert importlib.util.find_spec(missing_pkg) is None, f'{missing_pkg} unexpectedly visible'\n"
        "assert operator.add(2, 3) == 5\n"
        "assert not Path(operator.__file__).resolve().is_relative_to(Path("
        f"{str(SRC_ROOT)!r}).resolve())\n"
        "import nlop\n"
        "import nlop.workflows\n"
        "import nlop.rewards\n"
        "import nlop.rl_lora\n"
        "import nlop.rl_lora.r3\n"
        "import nlop.rl_lora.loss\n"
        "import nlop.rl_lora.vllm_backend\n"
        "import nlop.rl_lora.vllm_worker\n"
        "import nlop.rl_lora.transport\n"
        "import nlop.rl_lora.checkpoint\n"
        "import nlop.rl_lora.train\n"
        "import nlop.rl_lora.vllm_train\n"
        "import nlop.sft_lora\n"
        "import nlop.sft_lora.train\n"
        "import nlop.node_lora\n"
        "import nlop.node_lora.glm5_patches\n"
        "import nlop.node_lora.inkling2_patches\n"
        "import nlop.node_lora.fsdp_loader\n"
        "import nlop.node_lora.vllm_rust_client\n"
        "import nlop.node_lora.fsdp_sft\n"
        "import nlop.node_lora.fsdp_grpo\n"
        "import nlop.service\n"
        "import nlop.service.types\n"
        "import nlop.service.protocol\n"
        "import nlop.service.checkpoints\n"
        "import nlop.service.engine_base\n"
        "import nlop.service.torch_engine\n"
        "import nlop.service.server\n"
        "import nlop.service.client\n"
        "import nlop.service.service_cli\n"
        "for name in nlop.service.__all__:\n"
        "    assert getattr(nlop.service, name) is not None, f'Missing nlop.service export: {name}'\n"
        "assert nlop.CheckpointSafeR3 is nlop.rl_lora.r3.CheckpointSafeR3\n"
        "assert nlop.normalized_advantages is nlop.rl_lora.loss.normalized_advantages\n"
        "assert nlop.RewardServer is nlop.rewards.RewardServer\n"
        "adv, non_degenerate = nlop.normalized_advantages([1.0, 3.0])\n"
        "assert non_degenerate is True and len(adv) == 2\n"
        "assert len(nlop.node_lora.__all__) == 74\n"
        "assert 'Inkling2QuantizedFrozenExperts' not in nlop.node_lora.__all__\n"
        "for name in nlop.node_lora.__all__:\n"
        "    assert getattr(nlop.node_lora, name) is not None, f'Missing node_lora export: {name}'\n"
        "assert nlop.compute_dp_token_loss_weight is nlop.node_lora.compute_dp_token_loss_weight\n"
        "assert nlop.compute_dp_token_loss_weight(25, 100, 8) == 2.0\n"
        "assert nlop.compute_dp_token_loss_weight(0, 100, 8) == 0.0\n"
        "assert nlop.normalize_glm5_reasoning_effort is nlop.node_lora.normalize_glm5_reasoning_effort\n"
        "assert nlop.normalize_glm5_reasoning_effort('HIGH') == 'high'\n"
        "assert 'torch' not in sys.modules\n"
        "print('CLEAN_ISOLATED_OK')\n"
    )
    out = subprocess.check_output([sys.executable, "-I", "-S", "-c", probe], text=True)
    assert out.strip().endswith("CLEAN_ISOLATED_OK")


def test_packaging_metadata_license_python_version_and_scripts():
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = pyproject["project"]
    assert project["name"] == "nonlocally-operator"
    assert project["version"] == "0.1.0"
    assert project["license"] == "MIT"
    assert project["license-files"] == ["LICENSE"]
    assert project["dependencies"] == []
    assert ">=3.11" in project["requires-python"]
    assert pyproject["tool"]["setuptools"]["packages"]["find"]["where"] == ["src"]

    license_text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "MIT License" in license_text
    assert "Permission is hereby granted, free of charge" in license_text

    py_ver = (REPO_ROOT / ".python-version").read_text(encoding="utf-8").strip()
    assert py_ver == "3.12"

    scripts = project.get("scripts", {})
    expected_scripts = {
        "nlop-workflows": "nlop.workflows:main",
        "nlop-reward-server": "nlop.rewards.server:main",
        "nlop-service": "nlop.service.service_cli:main",
        "nlop-sft": "nlop.sft_lora.train:main",
        "nlop-rl": "nlop.rl_lora.train:main",
        "nlop-rl-vllm": "nlop.rl_lora.vllm_train:main",
        "nlop-node-sft": "nlop.node_lora.fsdp_sft:main",
        "nlop-node-grpo": "nlop.node_lora.fsdp_grpo:main",
    }
    for script_name, target in expected_scripts.items():
        assert scripts.get(script_name) == target
    for script_name, target in scripts.items():
        mod_name, attr_name = target.split(":", 1)
        mod = importlib.import_module(mod_name)
        assert callable(getattr(mod, attr_name)), f"{script_name} -> {target} not callable"

    dist = importlib.metadata.distribution("nonlocally-operator")
    assert dist.version == "0.1.0"
    assert all("; extra ==" in req for req in (dist.requires or []))
    installed_eps = {ep.name: ep.value for ep in dist.entry_points}
    for script_name, target in expected_scripts.items():
        assert installed_eps.get(script_name) == target

    env = {**os.environ, "PYTHONPATH": str(SRC_ROOT)}
    res = subprocess.run(
        [sys.executable, "-m", "nlop.workflows", "--json"],
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    parsed = json.loads(res.stdout)
    assert set(parsed) == {
        "sft_lora",
        "rl_lora",
        "online_grpo",
        "node_sft_rft",
        "node_online_grpo",
        "reward_server",
    }


def test_workflows_registry_contract():
    expected_keys = {
        "sft_lora",
        "rl_lora",
        "online_grpo",
        "node_sft_rft",
        "node_online_grpo",
        "reward_server",
    }
    assert set(workflows.WORKFLOWS) == expected_keys
    assert set(workflows.list_workflows()) == expected_keys
    assert set(workflows.list_workflows(kind="sft")) == {"sft_lora", "node_sft_rft"}
    assert set(workflows.list_workflows(kind="rl")) == {
        "rl_lora",
        "online_grpo",
        "node_online_grpo",
    }
    assert set(workflows.list_workflows(kind="reward")) == {"reward_server"}

    for key in expected_keys:
        spec = workflows.workflow(key)
        assert spec is workflows.WORKFLOWS[key]
        assert isinstance(spec, workflows.Workflow)
        assert spec.module.startswith("nlop.")
        assert spec.kind in {"sft", "rl", "reward"}
        assert spec.gpus >= 0
        assert spec.description.strip()
        assert spec.entrypoint.strip()
        assert len(spec.artifact_contract) >= 2
        assert spec.failure_behavior.strip()
        assert spec.gpu_requirements.strip()
        assert spec.parity_requirements.strip()

    with pytest.raises(ValueError, match="Unsupported workflow"):
        workflows.workflow("missing_workflow")
    with pytest.raises(ValueError, match="Unsupported workflow kind"):
        workflows.list_workflows(kind="unknown")

    assert nlop.WORKFLOWS is workflows.WORKFLOWS
    assert nlop.workflow("sft_lora") is workflows.workflow("sft_lora")


def test_telemetry_atomic_io_and_optional_wandb(tmp_path, monkeypatch):
    # project=None returns disabled logger without importing wandb
    monkeypatch.delitem(sys.modules, "wandb", raising=False)
    disabled = telemetry.OptionalWandbLogger.create(
        project=None, entity=None, name="noop", config={"a": 1}
    )
    assert disabled.enabled is False
    assert disabled.run_info is None
    assert "wandb" not in sys.modules
    disabled.log({"loss": 0.1}, step=1)
    disabled.finish()

    # Failing wandb.init degrades gracefully
    def _failing_init(**_kwargs):
        raise RuntimeError("CommError: project not found")

    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(init=_failing_init))
    wb = telemetry.OptionalWandbLogger.create(
        project="demo-project", entity="test-entity", name="smoke", config={"step": 0}
    )
    assert wb.enabled is False
    assert wb.disabled_reason is not None and "CommError" in wb.disabled_reason
    wb.log({"mean_reward": 0.5}, step=1)
    wb.finish()

    # Flaky log / finish never raise
    class _FlakyRun:
        id = "run-1"
        url = "https://example.invalid/run-1"

        def log(self, *_a, **_kw):
            raise RuntimeError("transient drop")

        def finish(self):
            raise RuntimeError("finish drop")

    wb_flaky = telemetry.OptionalWandbLogger(run=_FlakyRun())
    assert wb_flaky.enabled is True
    assert wb_flaky.run_info == {"id": "run-1", "url": "https://example.invalid/run-1"}
    wb_flaky.log({"loss": 1.0, "nan_val": float("nan"), "flag": True}, step=1)
    wb_flaky.finish()
    assert wb_flaky.enabled is False

    # Sanitization and JSON helpers
    assert telemetry.sanitize_metrics(
        {"a": 1, "b": 2.5, "c": True, "d": float("nan"), "e": float("inf"), "f": "str"}
    ) == {"a": 1, "b": 2.5}
    assert telemetry.tuple_tree([[1, 2], [3]]) == ((1, 2), (3,))
    norm = telemetry.normalize_json_value({"p": Path("foo/bar"), "s": {"b", "a"}, "t": (1, 2)})
    assert norm == {"p": "foo/bar", "s": ["a", "b"], "t": [1, 2]}

    with pytest.raises(ValueError):
        telemetry.json_bytes({"x": float("nan")})
    with pytest.raises(ValueError):
        telemetry.json_bytes({"x": float("inf")})
    assert telemetry.json_object(b'{"k": 1}\n') == {"k": 1}
    with pytest.raises(ValueError):
        telemetry.json_object(b"[1, 2]")

    out_json = tmp_path / "sub" / "doc.json"
    telemetry.atomic_write_json(out_json, {"ok": True, "path": Path("x")}, fsync=True)
    assert json.loads(out_json.read_text(encoding="utf-8")) == {"ok": True, "path": "x"}

    out_jsonl = tmp_path / "sub" / "metrics.jsonl"
    telemetry.append_jsonl(out_jsonl, {"step": 1, "loss": 0.5})
    telemetry.append_jsonl(out_jsonl, {"step": 2, "loss": 0.25})
    lines = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines()]
    assert lines == [{"loss": 0.5, "step": 1}, {"loss": 0.25, "step": 2}]

    src_dir = tmp_path / "src_dir"
    dst_dir = tmp_path / "dst_dir"
    src_dir.mkdir()
    (src_dir / "file.txt").write_text("hello", encoding="utf-8")
    try:
        telemetry.rename_exclusive(src_dir, dst_dir)
    except OSError as exc:
        if exc.errno not in {errno.ENOTSUP, errno.EINVAL}:
            raise
        assert src_dir.is_dir()
        assert (src_dir / "file.txt").read_text(encoding="utf-8") == "hello"
        assert not dst_dir.exists()
    else:
        assert (dst_dir / "file.txt").read_text(encoding="utf-8") == "hello"

        dup_dir = tmp_path / "dup_dir"
        dup_dir.mkdir()
        with pytest.raises(OSError):
            telemetry.rename_exclusive(dup_dir, dst_dir)


def test_rename_exclusive_linux_renameat2_mocked(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    calls: list[tuple[Any, ...]] = []
    fake_errno = 0
    fake_rc = 0

    def _fake_renameat2(*args):
        calls.append(args)
        return fake_rc

    _fake_renameat2.argtypes = []
    _fake_renameat2.restype = ctypes.c_int

    class _FakeLib:
        renameat2 = staticmethod(_fake_renameat2)

    monkeypatch.setattr(ctypes, "CDLL", lambda *_a, **_kw: _FakeLib())
    monkeypatch.setattr(ctypes, "get_errno", lambda: fake_errno)

    telemetry.rename_exclusive(src, dst)
    assert calls == [(-100, os.fsencode(src), -100, os.fsencode(dst), 1)]

    fake_rc = -1
    fake_errno = errno.EEXIST
    with pytest.raises(OSError) as exc_eexist:
        telemetry.rename_exclusive(src, dst)
    assert exc_eexist.value.errno == errno.EEXIST

    fake_errno = errno.EINVAL
    with pytest.raises(OSError) as exc_einval:
        telemetry.rename_exclusive(src, dst)
    assert exc_einval.value.errno == errno.EINVAL


def test_data_loaders_curriculum_masking_and_output_dir(tmp_path):
    # Synthetic fallback
    train_syn, eval_syn, sha_syn = nlop_data.load_rows(None, vision=False)
    assert len(train_syn) > 0 and len(eval_syn) > 0 and len(sha_syn) == 64

    with pytest.raises(ValueError, match="requires --data-dir"):
        nlop_data.load_rows(None, vision=True)
    with pytest.raises(ValueError, match="requires --data-dir"):
        nlop_data.load_rows(None, vision=False, prompt_only=True)

    # JSONL validation: eval/val/validation normalized, test/heldout rejected, cross-split dedup
    d_good = tmp_path / "good"
    d_good.mkdir()
    (d_good / "part1.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"id": "t1", "prompt": "p1", "target": "a1", "split": "train"}),
                json.dumps({"id": "e1", "prompt": "p2", "target": "a2", "split": "validation"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    tr, ev, _ = nlop_data.load_rows(d_good, vision=False)
    assert len(tr) == 1 and len(ev) == 1

    # raw_completion mode
    d_rft = tmp_path / "rft"
    d_rft.mkdir()
    (d_rft / "rft.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "r1",
                        "prompt": "Solve 2+2",
                        "raw_completion": "<think>4</think>4",
                        "split": "train",
                    }
                ),
                json.dumps(
                    {
                        "id": "r2",
                        "prompt": "Solve 3+3",
                        "raw_completion": "<think>6</think>6",
                        "split": "val",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    tr_rft, ev_rft, _ = nlop_data.load_rows(d_rft, vision=False, raw_completion=True)
    assert tr_rft[0]["target"] == "<think>4</think>4" and len(ev_rft) == 1

    # prompt_only mode rejects supervised targets and supports require_eval=False
    d_po = tmp_path / "prompt_only"
    d_po.mkdir()
    (d_po / "prompts.jsonl").write_text(
        json.dumps({"id": "p1", "prompt": "Solve 5*5", "split": "train"}) + "\n",
        encoding="utf-8",
    )
    tr_po, ev_po, _ = nlop_data.load_rows(d_po, vision=False, prompt_only=True, require_eval=False)
    assert len(tr_po) == 1 and ev_po == []

    (d_po / "bad.jsonl").write_text(
        json.dumps({"id": "p2", "prompt": "x", "target": "y", "split": "train"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="prompt-only"):
        nlop_data.load_rows(d_po, vision=False, prompt_only=True, require_eval=False)

    # Reserved split rejected
    d_bad = tmp_path / "bad_split"
    d_bad.mkdir()
    (d_bad / "rows.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"id": "t1", "prompt": "p1", "target": "a1", "split": "train"}),
                json.dumps({"id": "t2", "prompt": "p2", "target": "a2", "split": "test"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Reserved split"):
        nlop_data.load_rows(d_bad, vision=False)

    # Symlink escape blocked
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"png")
    d_vis = tmp_path / "vis"
    d_vis.mkdir()
    (d_vis / "escape.png").symlink_to(outside)
    (d_vis / "vis.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "v1",
                        "prompt": "p1",
                        "target": "a1",
                        "split": "train",
                        "image": "escape.png",
                    }
                ),
                json.dumps(
                    {
                        "id": "v2",
                        "prompt": "p2",
                        "target": "a2",
                        "split": "eval",
                        "image": "escape.png",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="escapes data directory"):
        nlop_data.load_rows(d_vis, vision=True)

    # Curriculum + deterministic cursor wrap
    curr_rows, curr_sha = nlop_data.load_train_curriculum(d_good)
    assert len(curr_rows) == 1 and len(curr_sha) == 64
    cursor_state = {"curriculum_order": [0], "curriculum_cursor": 1, "epoch": 0}
    picked = nlop_data.select_step_rows(curr_rows, cursor_state=cursor_state, batch_tasks=2, seed=7)
    assert len(picked) == 2 and cursor_state["epoch"] == 2

    # Masking & supervision weights
    assert nlop_data.assistant_token_labels([1, 2], [1, 2, 3, 4]) == [-100, -100, 3, 4]
    with pytest.raises(ValueError, match="exact prompt-token prefix"):
        nlop_data.assistant_token_labels([1, 9], [1, 2, 3])
    assert nlop_data.supervision_weights([{"supervised_tokens": 1}, {"supervised_tokens": 3}]) == [
        0.25,
        0.75,
    ]

    # Output dir guard & duck-typed cuda_batch
    out_dir = tmp_path / "run_out"
    nlop_data.prepare_output_directory(out_dir)
    (out_dir / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError):
        nlop_data.prepare_output_directory(out_dir)

    dangling_out = tmp_path / "run_out_dangling_sym"
    dangling_out.mkdir()
    (dangling_out / "config.json").symlink_to(tmp_path / "nonexistent_config.json")
    with pytest.raises(FileExistsError):
        nlop_data.prepare_output_directory(dangling_out)

    live_sym_out = tmp_path / "run_out_live_sym"
    live_sym_out.mkdir()
    real_adapter = tmp_path / "real_adapter"
    real_adapter.mkdir()
    (live_sym_out / "adapter").symlink_to(real_adapter)
    with pytest.raises(FileExistsError):
        nlop_data.prepare_output_directory(live_sym_out)

    class _FakeTensor:
        def to(self, device):
            return ("moved", device)

    moved = nlop_data.cuda_batch({"ids": _FakeTensor(), "meta": "x"}, device="cuda:0")
    assert moved == {"ids": ("moved", "cuda:0"), "meta": "x"}


def test_static_leakage_and_domain_agnosticism_across_files_and_git_history():
    forbidden_fragments = [
        ("pix", "cell"),
        ("rc", "01"),
        ("rc", "-01"),
        ("pho", "tonic"),
        ("gds", "factory"),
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
        ("gd", "stk"),
        ("shaped_", "v3b"),
        ("sky", "rl"),
        ("michae", "langelo"),
        ("all", "_ious"),
        ("all_rc", "01s"),
    ]
    filename_boundary_fragments = [
        ("cluster.", "py"),
        ("worker.", "py"),
        ("cli.", "py"),
    ]
    word_boundary_fragments = [
        ("i", "ou"),
        ("di", "ce"),
        ("mi", "les"),
    ]
    patterns = (
        [
            (left + right, re.compile(re.escape(left + right), re.IGNORECASE))
            for left, right in forbidden_fragments
        ]
        + [
            (
                left + right,
                re.compile(
                    rf"(?<![A-Za-z0-9_]){re.escape(left + right)}(?![A-Za-z0-9_])",
                    re.IGNORECASE,
                ),
            )
            for left, right in filename_boundary_fragments
        ]
        + [
            (
                left + right,
                re.compile(rf"(?<![a-z]){re.escape(left + right)}(?![a-z])", re.IGNORECASE),
            )
            for left, right in word_boundary_fragments
        ]
    )

    scan_roots = [
        "src",
        "tests",
        "examples",
        "docs",
        "README.md",
        "pyproject.toml",
        ".github",
        ".gitignore",
        "LICENSE",
        ".python-version",
        "uv.lock",
    ]
    files_to_scan: list[Path] = []
    for entry in scan_roots:
        path = REPO_ROOT / entry
        if path.is_file():
            files_to_scan.append(path)
        elif path.is_dir():
            for child in path.rglob("*"):
                if child.is_file() and "__pycache__" not in child.parts:
                    files_to_scan.append(child)

    hits: list[str] = []
    for file_path in sorted(files_to_scan):
        try:
            text = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for label, regex in patterns:
            if regex.search(text):
                hits.append(f"{file_path.relative_to(REPO_ROOT)} matched {label!r}")

    if (REPO_ROOT / ".git").exists():
        log_out = subprocess.check_output(
            ["git", "--no-pager", "-C", str(REPO_ROOT), "log", "--all", "-p"],
            text=True,
            errors="replace",
        )
        filtered_lines = [
            line
            for line in log_out.splitlines()
            if not line.startswith(("Author:", "Commit:", "    Co-authored-by: Homi"))
        ]
        history_text = "\n".join(filtered_lines)
        for label, regex in patterns:
            if regex.search(history_text):
                hits.append(f"git history matched {label!r}")

    assert not hits, "Domain/cluster/credential leakage detected:\n" + "\n".join(hits)
