"""E2E-M2 tests for F1 (Packaging & Pure-Stdlib Import Boundary) and F2 (Telemetry, Data, Workflows)."""

from __future__ import annotations

import importlib.util
import json
import sys
import tomllib
import types
from pathlib import Path

import pytest

import nlop
from nlop import data as nlop_data
from nlop import telemetry, workflows

# ---------------------------------------------------------------------------
# F1 — Open-Source nlop Packaging & Pure-Stdlib Import Boundary (6 T1 + 5 T2)
# ---------------------------------------------------------------------------


def test_e2e_f1_t1_01_clean_env_import_and_stdlib_operator_non_shadowing(
    run_clean_python, src_path: Path
):
    code = (
        "import operator\n"
        "import nlop\n"
        "from pathlib import Path\n"
        "assert nlop is not operator\n"
        "assert operator.add(2, 3) == 5\n"
        "assert operator.itemgetter(1)([10, 20]) == 20\n"
        f"assert Path(nlop.__file__).resolve().is_relative_to(Path({str(src_path / 'nlop')!r}).resolve())\n"
        # Also reverse order: import nlop then operator
        "import importlib\n"
        "op2 = importlib.import_module('operator')\n"
        "assert op2 is operator\n"
        f"assert not Path(op2.__file__).resolve().is_relative_to(Path({str(src_path)!r}).resolve())\n"
    )
    proc = run_clean_python(code)
    assert proc.returncode == 0, proc.stderr


def test_e2e_f1_t1_02_pure_stdlib_import_boundary_across_core_submodules(run_clean_python):
    code = (
        "import sys\n"
        "import nlop\n"
        "import nlop.telemetry\n"
        "import nlop.data\n"
        "import nlop.inkling\n"
        "import nlop.model_families\n"
        "import nlop.workflows\n"
        "import nlop.rewards\n"
        "heavy = {'torch', 'transformers', 'peft', 'safetensors', 'numpy', 'PIL', 'wandb', 'vllm'}\n"
        "loaded = heavy & set(sys.modules)\n"
        "assert not loaded, f'Unexpected heavy imports: {loaded}'\n"
    )
    proc = run_clean_python(code)
    assert proc.returncode == 0, proc.stderr


def test_e2e_f1_t1_03_pyproject_metadata_and_zero_base_dependencies(repo_root: Path):
    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    project = pyproject["project"]
    assert project["name"] == "nonlocally-operator"
    assert project["dependencies"] == []
    assert ">=3.11" in project["requires-python"]
    assert pyproject["tool"]["setuptools"]["packages"]["find"]["where"] == ["src"]


def test_e2e_f1_t1_04_mit_license_compliance(repo_root: Path):
    license_text = (repo_root / "LICENSE").read_text(encoding="utf-8")
    assert "MIT License" in license_text
    assert "Permission is hereby granted, free of charge" in license_text
    assert "WITHOUT WARRANTY OF ANY KIND" in license_text


def test_e2e_f1_t1_05_lazy_top_level_public_exports_resolution(run_clean_python):
    code = (
        "import sys\n"
        "import nlop\n"
        "assert nlop.__version__ == '0.1.0'\n"
        "symbols = (\n"
        "    nlop.RewardServer,\n"
        "    nlop.ControlProbe,\n"
        "    nlop.RewardHTTPClient,\n"
        "    nlop.CheckpointSafeR3,\n"
        "    nlop.ModelFamilyAdapter,\n"
        ")\n"
        "assert all(sym is not None for sym in symbols)\n"
        "assert 'torch' not in sys.modules\n"
    )
    proc = run_clean_python(code)
    assert proc.returncode == 0, proc.stderr


def test_e2e_f1_t1_06_isolated_environment_import_parity(run_clean_python):
    code = (
        "import importlib.util, operator, sys\n"
        "assert importlib.util.find_spec('torch') is None\n"
        "assert importlib.util.find_spec('numpy') is None\n"
        "import nlop\n"
        "assert nlop.__version__ == '0.1.0'\n"
        "assert operator.add(4, 6) == 10\n"
        "assert 'torch' not in sys.modules\n"
    )
    proc = run_clean_python(code, isolated=True)
    assert proc.returncode == 0, proc.stderr


def test_e2e_f1_t2_01_blocked_heavy_dep_import_trap(run_clean_python):
    code = (
        "import importlib, importlib.abc, sys\n"
        "BLOCKED = {'torch', 'transformers', 'peft', 'safetensors', 'numpy', 'PIL', 'wandb', 'vllm'}\n"
        "class _PoisonFinder(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        root = fullname.split('.', 1)[0]\n"
        "        if root in BLOCKED:\n"
        "            raise ImportError(f'Blocked heavy import: {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _PoisonFinder())\n"
        "modules = (\n"
        "    'nlop', 'nlop.telemetry', 'nlop.data', 'nlop.inkling',\n"
        "    'nlop.model_families', 'nlop.workflows', 'nlop.rewards',\n"
        "    'nlop.rewards.protocol', 'nlop.rewards.server', 'nlop.rewards.client',\n"
        "    'nlop.sft_lora', 'nlop.sft_lora.train',\n"
        "    'nlop.rl_lora', 'nlop.rl_lora.r3', 'nlop.rl_lora.loss',\n"
        "    'nlop.rl_lora.vllm_backend', 'nlop.rl_lora.vllm_worker',\n"
        "    'nlop.rl_lora.vllm_train', 'nlop.rl_lora.train',\n"
        "    'nlop.rl_lora.transport', 'nlop.rl_lora.checkpoint',\n"
        "    'nlop.node_lora', 'nlop.node_lora.glm5_patches',\n"
        "    'nlop.node_lora.inkling2_patches', 'nlop.node_lora.fsdp_loader',\n"
        "    'nlop.node_lora.vllm_rust_client', 'nlop.node_lora.fsdp_sft',\n"
        "    'nlop.node_lora.fsdp_grpo',\n"
        ")\n"
        "for mod_name in modules:\n"
        "    importlib.import_module(mod_name)\n"
    )
    proc = run_clean_python(code)
    assert proc.returncode == 0, proc.stderr


def test_e2e_f1_t2_02_unknown_top_level_attribute_fails_closed():
    with pytest.raises(AttributeError):
        _ = nlop.nonexistent_symbol_xyz


def test_e2e_f1_t2_03_node_lora_and_rl_lora_lazy_import_boundary(run_clean_python):
    code = (
        "import sys\n"
        "import nlop.node_lora\n"
        "import nlop.rl_lora.r3\n"
        "import nlop.rl_lora.loss\n"
        "import nlop.rl_lora.vllm_backend\n"
        "forbidden = {'torch', 'vllm', 'peft', 'transformers'}\n"
        "assert not (forbidden & set(sys.modules))\n"
    )
    proc = run_clean_python(code)
    assert proc.returncode == 0, proc.stderr


def test_e2e_f1_t2_04_operator_unaffected_when_src_is_cwd(run_clean_python, src_path: Path):
    code = (
        "import operator, nlop\n"
        "from pathlib import Path\n"
        "op_path = Path(operator.__file__).resolve()\n"
        "assert op_path.name == 'operator.py'\n"
        f"assert not op_path.is_relative_to(Path({str(src_path)!r}).resolve())\n"
        "assert operator.mul(3, 7) == 21\n"
    )
    proc = run_clean_python(code, cwd=src_path)
    assert proc.returncode == 0, proc.stderr


def test_e2e_f1_t2_05_console_scripts_resolve_callable(run_clean_python, repo_root: Path):
    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    scripts = pyproject["project"]["scripts"]
    assert scripts
    code = (
        "import importlib, sys\n"
        f"scripts = {scripts!r}\n"
        "for name, target in scripts.items():\n"
        "    mod_name, attr_name = target.split(':', 1)\n"
        "    mod = importlib.import_module(mod_name)\n"
        "    fn = getattr(mod, attr_name)\n"
        "    assert callable(fn), f'{name} target {target} not callable'\n"
        "assert not ({'torch', 'vllm', 'peft', 'transformers'} & set(sys.modules))\n"
    )
    proc = run_clean_python(code)
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# F2 — Shared Telemetry, Data, & Workflow Registry (7 T1 + 7 T2)
# ---------------------------------------------------------------------------


def test_e2e_f2_t1_01_optional_wandb_logger_disabled_by_default(monkeypatch):
    monkeypatch.delitem(sys.modules, "wandb", raising=False)
    for proj in (None, "", "   "):
        logger = telemetry.OptionalWandbLogger.create(
            project=proj, entity=None, name="r1", config={"lr": 1e-4}
        )
        assert logger.enabled is False
        assert logger.run is None
        assert logger.run_info is None
        assert logger.disabled_reason is None
        logger.log({"loss": 0.25}, step=1)
        logger.finish()
        assert "wandb" not in sys.modules


def test_e2e_f2_t1_02_optional_wandb_logger_active_metric_filtering():
    logged: list[tuple[dict[str, float | int], int]] = []
    finished: list[bool] = []

    class _FakeRun:
        id = "run-abc"
        url = "https://example.invalid/run-abc"

        def log(self, metrics, *, step: int) -> None:
            logged.append((dict(metrics), step))

        def finish(self) -> None:
            finished.append(True)

    logger = telemetry.OptionalWandbLogger(run=_FakeRun())
    assert logger.enabled is True
    assert logger.run_info == {"id": "run-abc", "url": "https://example.invalid/run-abc"}
    logger.log(
        {
            "loss": 0.5,
            "step_ok": True,
            "nan": float("nan"),
            "inf": float("inf"),
            "tag": "x",
        },
        step=1,
    )
    assert logged == [({"loss": 0.5}, 1)]
    logger.finish()
    assert finished == [True]
    assert logger.run is None
    assert logger.enabled is False


def test_e2e_f2_t1_03_atomic_json_and_jsonl_writers(tmp_path: Path):
    out_json = tmp_path / "artifacts" / "summary.json"
    payload = {"step": 3, "mean_reward": 0.75, "path": Path("sub/file")}
    telemetry.atomic_write_json(out_json, payload, fsync=True)
    assert json.loads(out_json.read_text(encoding="utf-8")) == {
        "step": 3,
        "mean_reward": 0.75,
        "path": "sub/file",
    }
    assert list(out_json.parent.glob("*.tmp*")) == []

    out_jsonl = tmp_path / "artifacts" / "metrics.jsonl"
    rec1 = {"step": 1, "loss": 0.8}
    rec2 = {"step": 2, "loss": 0.4}
    telemetry.append_jsonl(out_jsonl, rec1, fsync=True)
    telemetry.append_jsonl(out_jsonl, rec2, fsync=True)
    parsed = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines()]
    assert parsed == [rec1, rec2]
    assert list(out_jsonl.parent.glob("*.tmp*")) == []


def test_e2e_f2_t1_04_load_rows_valid_jsonl_and_deterministic_digest(
    tmp_path: Path, write_jsonl_dataset, dummy_png_factory
):
    data_dir = tmp_path / "ds"
    img_path = dummy_png_factory(data_dir / "images" / "img.png")
    assert img_path.is_file()

    write_jsonl_dataset(
        data_dir,
        [
            {
                "id": "tr1",
                "prompt": "train prompt",
                "target": "train target",
                "split": "train",
                "image": "images/img.png",
            },
            {
                "id": "ev1",
                "prompt": "eval prompt 1",
                "target": "eval target 1",
                "split": "eval",
                "image": "images/img.png",
            },
        ],
        filename="a.jsonl",
    )
    write_jsonl_dataset(
        data_dir,
        [
            {
                "id": "ev2",
                "prompt": "eval prompt 2",
                "target": "eval target 2",
                "split": "val",
                "image": "images/img.png",
            },
            {
                "id": "ev3",
                "prompt": "eval prompt 3",
                "target": "eval target 3",
                "split": "validation",
                "image": "images/img.png",
            },
        ],
        filename="b.jsonl",
    )

    tr1, ev1, sha1 = nlop_data.load_rows(data_dir, vision=True)
    tr2, ev2, sha2 = nlop_data.load_rows(data_dir, vision=True)
    assert len(tr1) == 1 and len(ev1) == 3
    assert [row["id"] for row in ev1] == ["ev1", "ev2", "ev3"]
    assert len(sha1) == 64 and sha1 == sha2
    assert tr1 == tr2 and ev1 == ev2


def test_e2e_f2_t1_05_load_train_curriculum_and_select_step_rows_deterministic_cursor(
    tmp_path: Path, write_jsonl_dataset
):
    data_dir = tmp_path / "curriculum"
    write_jsonl_dataset(
        data_dir,
        [{"id": f"task_{i}", "prompt": f"Solve {i} + {i}", "split": "train"} for i in range(5)],
    )
    rows, sha = nlop_data.load_train_curriculum(data_dir)
    assert len(rows) == 5 and len(sha) == 64

    cursor_a: dict[str, object] = {
        "curriculum_order": list(range(len(rows))),
        "curriculum_cursor": 0,
        "epoch": 0,
    }
    batch_a1 = nlop_data.select_step_rows(rows, cursor_state=cursor_a, batch_tasks=3, seed=42)
    batch_a2 = nlop_data.select_step_rows(rows, cursor_state=cursor_a, batch_tasks=3, seed=42)
    seen_ids_first_epoch = [r["id"] for r in batch_a1] + [r["id"] for r in batch_a2[:2]]
    assert len(set(seen_ids_first_epoch)) == 5
    assert cursor_a["epoch"] == 1

    cursor_b: dict[str, object] = {
        "curriculum_order": list(range(len(rows))),
        "curriculum_cursor": 0,
        "epoch": 0,
    }
    batch_b1 = nlop_data.select_step_rows(rows, cursor_state=cursor_b, batch_tasks=3, seed=42)
    batch_b2 = nlop_data.select_step_rows(rows, cursor_state=cursor_b, batch_tasks=3, seed=42)
    assert [r["id"] for r in batch_a1 + batch_a2] == [r["id"] for r in batch_b1 + batch_b2]


def test_e2e_f2_t1_06_assistant_token_labels_and_cuda_batch_cpu_passthrough():
    labels = nlop_data.assistant_token_labels([10, 20, 30], [10, 20, 30, 40, 50])
    assert labels == [-100, -100, -100, 40, 50]

    moved = nlop_data.cuda_batch({"input_ids": [10, 20], "meta": "x"}, device="cpu")
    assert moved == {"input_ids": [10, 20], "meta": "x"}


def test_e2e_f2_t1_07_workflows_registry_contract_completeness():
    assert workflows.WORKFLOWS
    for name, spec in workflows.WORKFLOWS.items():
        assert workflows.workflow(name) is spec
        assert spec.module.strip()
        assert spec.entrypoint.strip()
        assert len(spec.artifact_contract) >= 1
        assert spec.failure_behavior.strip()
        assert spec.gpu_requirements.strip()
        assert spec.kind in {"sft", "rl", "reward"}
        assert spec.gpus >= 0
        if spec.kind in {"sft", "rl"}:
            assert spec.gpus >= 1
        assert importlib.util.find_spec(spec.module) is not None
    assert workflows.WORKFLOWS["reward_server"].gpus == 0


def test_e2e_f2_t2_01_optional_wandb_logger_degrades_gracefully_on_errors(monkeypatch, capsys):
    def _boom_init(**_kwargs):
        raise RuntimeError("wandb init failed offline")

    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(init=_boom_init))
    logger = telemetry.OptionalWandbLogger.create(
        project="demo", entity="org", name="r2", config={"lr": 1e-4}
    )
    assert logger.enabled is False
    assert logger.run is None
    assert logger.disabled_reason is not None and "RuntimeError" in logger.disabled_reason

    class _ExplodingRun:
        id = "bad"
        url = "https://example.invalid/bad"

        def log(self, *_a, **_kw):
            raise OSError("log failed")

        def finish(self):
            raise OSError("finish failed")

    active = telemetry.OptionalWandbLogger(run=_ExplodingRun())
    active.log({"loss": 1.0}, step=1)
    active.finish()
    assert active.run is None
    err_out = capsys.readouterr().err
    assert "wandb_disabled" in err_out
    assert "wandb_log_warning" in err_out
    assert "wandb_finish_warning" in err_out


def test_e2e_f2_t2_02_atomic_json_rejects_nan_inf_and_preserves_existing(tmp_path: Path):
    out = tmp_path / "out.json"
    telemetry.atomic_write_json(out, {"ok": 1})
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            telemetry.atomic_write_json(out, {"bad": bad})
    assert json.loads(out.read_text(encoding="utf-8")) == {"ok": 1}
    assert list(tmp_path.glob("*.tmp*")) == []


def test_e2e_f2_t2_03_load_rows_rejects_reserved_splits_duplicates_and_leakage(
    tmp_path: Path, write_jsonl_dataset
):
    for bad_split in ("test", "heldout"):
        d = tmp_path / f"split_{bad_split}"
        write_jsonl_dataset(
            d,
            [
                {"id": "1", "prompt": "p1", "target": "t1", "split": "train"},
                {"id": "2", "prompt": "p2", "target": "t2", "split": bad_split},
            ],
        )
        with pytest.raises(ValueError, match="Reserved split"):
            nlop_data.load_rows(d, vision=False)

    d_dup = tmp_path / "dup_id"
    write_jsonl_dataset(
        d_dup,
        [
            {"id": "same", "prompt": "p1", "target": "t1", "split": "train"},
            {"id": "same", "prompt": "p2", "target": "t2", "split": "eval"},
        ],
    )
    with pytest.raises(ValueError, match="Duplicate"):
        nlop_data.load_rows(d_dup, vision=False)

    d_leak = tmp_path / "cross_leak"
    write_jsonl_dataset(
        d_leak,
        [
            {"id": "1", "prompt": "identical prompt", "target": "a", "split": "train"},
            {"id": "2", "prompt": "identical prompt", "target": "b", "split": "eval"},
        ],
    )
    with pytest.raises(ValueError, match="appears in train and eval"):
        nlop_data.load_rows(d_leak, vision=False)


def test_e2e_f2_t2_04_load_rows_blocks_path_traversal_and_symlink_escape(
    tmp_path: Path, write_jsonl_dataset, dummy_png_factory
):
    secret = dummy_png_factory(tmp_path / "secret.png")
    for case_name, rel_img in (
        ("traversal", "../secret.png"),
        ("absolute", str(secret)),
        ("symlink", "link.png"),
    ):
        d = tmp_path / f"case_{case_name}"
        d.mkdir(parents=True, exist_ok=True)
        if case_name == "symlink":
            (d / "link.png").symlink_to(secret)
        write_jsonl_dataset(
            d,
            [
                {
                    "id": "1",
                    "prompt": "p1",
                    "target": "a1",
                    "split": "train",
                    "image": rel_img,
                },
                {
                    "id": "2",
                    "prompt": "p2",
                    "target": "a2",
                    "split": "eval",
                    "image": rel_img,
                },
            ],
        )
        with pytest.raises(ValueError):
            nlop_data.load_rows(d, vision=True)


def test_e2e_f2_t2_05_assistant_token_labels_fails_closed():
    with pytest.raises(ValueError):
        nlop_data.assistant_token_labels([1, 2], [1, 3, 4])
    with pytest.raises(ValueError):
        nlop_data.assistant_token_labels([1, 2], [1, 2])
    with pytest.raises(ValueError):
        nlop_data.assistant_token_labels([], [1, 2, 3])


def test_e2e_f2_t2_06_prepare_output_directory_owned_guard_and_preflight(tmp_path: Path):
    owned_file_dir = tmp_path / "owned_file"
    owned_file_dir.mkdir()
    (owned_file_dir / "metrics.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(FileExistsError):
        nlop_data.prepare_output_directory(owned_file_dir)

    owned_subdir = tmp_path / "owned_subdir"
    (owned_subdir / "adapter").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        nlop_data.prepare_output_directory(owned_subdir)

    preflight_dir = tmp_path / "preflight_ok"
    preflight_dir.mkdir()
    preflight_file = preflight_dir / "preflight.json"
    preflight_file.write_text('{"ok": true}\n', encoding="utf-8")
    nlop_data.prepare_output_directory(preflight_dir)
    assert preflight_file.read_text(encoding="utf-8") == '{"ok": true}\n'


def test_e2e_f2_t2_07_load_train_curriculum_non_train_and_unknown_workflow(
    tmp_path: Path, write_jsonl_dataset
):
    curr_path = write_jsonl_dataset(
        tmp_path,
        [
            {"id": "1", "prompt": "p1", "split": "train"},
            {"id": "2", "prompt": "p2", "split": "eval"},
        ],
        filename="curriculum.jsonl",
    )
    with pytest.raises(ValueError, match="non-train"):
        nlop_data.load_train_curriculum(tmp_path, curriculum_jsonl=curr_path)

    with pytest.raises(ValueError, match="Unsupported workflow"):
        workflows.workflow("unknown_wf")
