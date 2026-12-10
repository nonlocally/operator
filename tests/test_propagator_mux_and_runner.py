"""Unit tests for MuxAdapterPublisher, GpuYieldGuard, PropagatorWorkflowRunner, and nlop-submit."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from nlop.model_families import export_vllm_adapter
from nlop.propagator import submit_cli
from nlop.propagator.client import (
    HttpResponse,
    PropagatorClient,
    PropagatorPolicyError,
    pack_directory_tar_gz,
)
from nlop.propagator.mux_handoff import (
    AdapterVerificationError,
    GpuYieldError,
    GpuYieldGuard,
    MuxAdapterPublisher,
    MuxAdminConfig,
    MuxConfigError,
    verify_adapter_directory,
)
from nlop.propagator.workflow_runner import (
    PropagatorWorkflowRunner,
    WorkflowRunConfig,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"


def _json_resp(status: int, payload: Any) -> HttpResponse:
    return HttpResponse(
        status=status,
        headers={"Content-Type": "application/json"},
        body=json.dumps(payload).encode("utf-8"),
    )


def _write_fake_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header: dict[str, Any] = {}
    payload = bytearray()
    for name, (dtype, shape, raw_bytes) in tensors.items():
        start = len(payload)
        payload.extend(raw_bytes)
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [start, len(payload)],
        }
    hdr_bytes = json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(payload))


def _create_verified_vllm_adapter(tmp_path: Path, name: str = "demo") -> tuple[Path, Path]:
    hf_dir = tmp_path / f"{name}-hf"
    vllm_dir = tmp_path / f"{name}-vllm"
    hf_dir.mkdir(parents=True)
    _write_fake_safetensors(
        hf_dir / "adapter_model.safetensors",
        {
            "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": (
                "BF16",
                [2, 2],
                b"\x01\x02" * 4,
            ),
            "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": (
                "BF16",
                [2, 2],
                b"\x03\x04" * 4,
            ),
        },
    )
    (hf_dir / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "r": 2, "target_modules": ["q_proj"]}),
        encoding="utf-8",
    )
    export_vllm_adapter(hf_dir, vllm_dir, family="qwen3_5")
    return hf_dir, vllm_dir


# ---------------------------------------------------------------------------
# MuxAdapterPublisher tests
# ---------------------------------------------------------------------------


def test_mux_adapter_publisher_verifies_sha256_and_rejects_1byte_tamper_before_swap(
    tmp_path: Path,
):
    hf_dir, vllm_dir = _create_verified_vllm_adapter(tmp_path, "valid")
    calls: list[tuple[str, str, dict[str, str], dict[str, Any]]] = []

    def mux_transport(
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
    ) -> HttpResponse:
        calls.append((method, url, dict(headers), json.loads((body or b"{}").decode("utf-8"))))
        return _json_resp(200, {"swapped": True, "adapter_name": "policy-v1"})

    cfg = MuxAdminConfig(
        admin_url="http://127.0.0.1:8080",
        auth_token="mux_secret_token_0123456789",
    )
    assert "mux_secret_token" not in repr(cfg)
    publisher = MuxAdapterPublisher(cfg, transport=mux_transport)

    # 1. Valid adapter passes verification and calls POST /admin/swap_lora.
    res = publisher.verify_and_publish(
        vllm_dir,
        adapter_name="policy-v1",
        adapter_version="step-10",
        expected_hf_dir=hf_dir,
        model_family="qwen3_5",
    )
    assert res["published"] is True
    assert len(calls) == 1
    method, url, hdrs, body = calls[0]
    assert method == "POST"
    assert url == "http://127.0.0.1:8080/admin/swap_lora"
    assert hdrs["x-gpu-mux-admin"] == "mux_secret_token_0123456789"
    assert not any(k.lower().startswith("proxy-") for k in hdrs)
    assert body["adapter_name"] == "policy-v1"
    assert body["manifest_sha256"] == res["verification"]["manifest_sha256"]

    # 2. Flip 1 byte in adapter_model.safetensors -> MUST fail BEFORE calling swap_lora!
    weights_path = vllm_dir / "adapter_model.safetensors"
    orig = bytearray(weights_path.read_bytes())
    orig[-1] ^= 0x01
    weights_path.write_bytes(bytes(orig))

    calls.clear()
    with pytest.raises(AdapterVerificationError, match="SHA-256 mismatch"):
        publisher.verify_and_publish(vllm_dir, adapter_name="policy-v2")
    assert calls == []  # ZERO network calls!

    # 3. Unexpected extra file or symlink in adapter dir rejected BEFORE swap_lora!
    _, vllm_extra = _create_verified_vllm_adapter(tmp_path, "extra")
    (vllm_extra / "rogue.bin").write_bytes(b"sneaky")
    with pytest.raises(AdapterVerificationError, match="Unexpected"):
        publisher.verify_and_publish(vllm_extra, adapter_name="policy-v3")
    assert calls == []

    _, vllm_sym = _create_verified_vllm_adapter(tmp_path, "sym")
    sym_root = tmp_path / "sym-adapter-link"
    sym_root.symlink_to(vllm_sym)
    with pytest.raises(AdapterVerificationError, match="symlink"):
        verify_adapter_directory(sym_root)


def test_mux_admin_config_loopback_and_token_guards():
    # Non-loopback refused by default.
    with pytest.raises(MuxConfigError, match="non-loopback"):
        MuxAdminConfig(admin_url="http://192.168.1.50:8080")

    # Non-loopback refused with short token (< 16 chars).
    with pytest.raises(MuxConfigError, match="length >= 16"):
        MuxAdminConfig(
            admin_url="http://192.168.1.50:8080",
            allow_non_loopback=True,
            auth_token="too-short",
        )

    # Non-loopback allowed when BOTH allow_non_loopback=True AND len(auth_token) >= 16.
    ok_cfg = MuxAdminConfig(
        admin_url="https://mux-host.local:8443",
        allow_non_loopback=True,
        auth_token="a-valid-secret-token-with-enough-length",
    )
    assert ok_cfg.admin_url == "https://mux-host.local:8443"

    # UDS config accepted cleanly.
    uds_cfg = MuxAdminConfig(admin_uds_path="/run/gpu-mux/admin.sock")
    assert str(uds_cfg.admin_uds_path) == "/run/gpu-mux/admin.sock"


# ---------------------------------------------------------------------------
# GpuYieldGuard tests (locked gpu-mux contract)
# ---------------------------------------------------------------------------


def test_gpu_yield_guard_sleep_mode_allows_managed_pids_and_residual_vram():
    events: list[tuple[str, dict[str, Any]]] = []

    def mux_transport(
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
    ) -> HttpResponse:
        req = json.loads((body or b"{}").decode("utf-8")) if body else {}
        events.append((url, req))
        if url.endswith("/admin/yield/acquire"):
            assert req["mode"] == "sleep"
            assert req["min_free_vram_mib"] == 80_000
            assert req["ttl_s"] == 300.0
            assert req["lease_id"] == "lease-7"
            return _json_resp(
                200,
                {
                    "reservation_id": "res-101",
                    "lease_id": "lease-7",
                    "epoch": 3,
                    # Sleeping gpu-mux vLLM process intentionally keeps ~2.1 GiB residual VRAM!
                    "managed_pids_by_gpu": {"0": [{"pid": 4242, "start_ticks": 987654}]},
                    "used_vram_mib_by_gpu": {"0": 2150},
                    "free_vram_mib_by_gpu": {"0": 93_500},
                    "idle_floor_mib_by_gpu": {"0": 2150},
                },
            )
        if url.endswith("/admin/yield/renew"):
            assert req["reservation_id"] == "res-101"
            assert req["epoch"] == 3
            assert req["ttl_s"] == 600.0
            return _json_resp(200, {"ok": True, "ttl_s": 600.0})
        if url.endswith("/admin/yield/release"):
            assert req["reservation_id"] == "res-101"
            assert req["lease_id"] == "lease-7"
            assert req["epoch"] == 3
            return _json_resp(200, {"released": True})
        return _json_resp(404, {"error": "not_found"})

    # External probe also sees the sleeping managed PID + 93,500 MiB free -> MUST PASS!
    def probe_gpu(gpu_id: str) -> dict[str, Any]:
        return {
            "free_vram_mib": 93_500,
            "compute_pids": [{"pid": 4242, "start_ticks": 987654}],
        }

    cfg = MuxAdminConfig(admin_url="http://127.0.0.1:8080", auth_token="secret-mux-token-1234")
    guard = GpuYieldGuard(
        cfg,
        min_free_vram_mib=80_000,
        mode="sleep",
        ttl_s=300.0,
        lease_id="lease-7",
        gpu_probe=probe_gpu,
        transport=mux_transport,
    )
    with guard as state:
        assert state.reservation_id == "res-101"
        assert state.epoch == 3
        assert state.free_vram_mib_by_gpu["0"] == 93_500.0
        guard.renew(ttl_s=600.0)

    assert guard.released is True
    assert [u.rsplit("/", 1)[1] for u, _ in events] == ["acquire", "renew", "release"]


def test_gpu_yield_guard_rejects_insufficient_vram_foreign_pid_and_stop_mode_pids():
    released_calls: list[dict[str, Any]] = []

    def make_transport(acquire_payload: dict[str, Any]):
        def _tr(
            method: str,
            url: str,
            headers: dict[str, str],
            body: bytes | None,
            timeout: float,
        ) -> HttpResponse:
            req = json.loads((body or b"{}").decode("utf-8")) if body else {}
            if url.endswith("/admin/yield/acquire"):
                return _json_resp(200, acquire_payload)
            if url.endswith("/admin/status"):
                return _json_resp(200, acquire_payload)
            if url.endswith("/admin/yield/release"):
                released_calls.append(req)
                return _json_resp(200, {"released": True})
            return _json_resp(404, {})

        return _tr

    cfg = MuxAdminConfig(admin_url="http://127.0.0.1:8080")

    # 1. Insufficient free VRAM -> fails closed AND releases reservation!
    released_calls.clear()
    guard_low_vram = GpuYieldGuard(
        cfg,
        min_free_vram_mib=80_000,
        mode="sleep",
        wait_vram_timeout_s=0.0,
        transport=make_transport(
            {
                "reservation_id": "res-low",
                "epoch": 1,
                "managed_pids_by_gpu": {"0": []},
                "free_vram_mib_by_gpu": {"0": 12_000},
                "used_vram_mib_by_gpu": {"0": 80_000},
                "idle_floor_mib_by_gpu": {"0": 2_000},
            }
        ),
    )
    with pytest.raises(GpuYieldError, match="free_vram_mib"):
        with guard_low_vram:
            pass
    assert len(released_calls) == 1
    assert released_calls[0]["reservation_id"] == "res-low"

    # 2. mode="sleep" rejects unmanaged foreign compute PID AND releases!
    released_calls.clear()
    guard_foreign = GpuYieldGuard(
        cfg,
        min_free_vram_mib=80_000,
        mode="sleep",
        wait_vram_timeout_s=0.0,
        gpu_probe=lambda _g: {
            "free_vram_mib": 90_000,
            "compute_pids": [{"pid": 9999, "start_ticks": 111}],
        },
        transport=make_transport(
            {
                "reservation_id": "res-for",
                "epoch": 2,
                "managed_pids_by_gpu": {"0": [{"pid": 4242, "start_ticks": 987654}]},
                "free_vram_mib_by_gpu": {"0": 90_000},
            }
        ),
    )
    with pytest.raises(GpuYieldError, match="unmanaged compute PIDs"):
        with guard_foreign:
            pass
    assert len(released_calls) == 1

    # 2b. mode="sleep" also rejects PID reuse when pid matches but start_ticks differs!
    released_calls.clear()
    guard_pid_reuse = GpuYieldGuard(
        cfg,
        min_free_vram_mib=80_000,
        mode="sleep",
        wait_vram_timeout_s=0.0,
        gpu_probe=lambda _g: {
            "free_vram_mib": 90_000,
            "compute_pids": [{"pid": 4242, "start_ticks": 999999}],
        },
        transport=make_transport(
            {
                "reservation_id": "res-reuse",
                "epoch": 2,
                "managed_pids_by_gpu": {"0": [{"pid": 4242, "start_ticks": 987654}]},
                "free_vram_mib_by_gpu": {"0": 90_000},
            }
        ),
    )
    with pytest.raises(GpuYieldError, match="unmanaged compute PIDs"):
        with guard_pid_reuse:
            pass
    assert len(released_calls) == 1

    # 3. mode="stop" rejects ANY compute PID AND releases!
    released_calls.clear()
    guard_stop = GpuYieldGuard(
        cfg,
        min_free_vram_mib=80_000,
        mode="stop",
        wait_vram_timeout_s=0.0,
        transport=make_transport(
            {
                "reservation_id": "res-stop",
                "epoch": 4,
                "managed_pids_by_gpu": {"0": [{"pid": 4242, "start_ticks": 987654}]},
                "free_vram_mib_by_gpu": {"0": 92_000},
            }
        ),
    )
    with pytest.raises(GpuYieldError, match="zero compute PIDs"):
        with guard_stop:
            pass
    assert len(released_calls) == 1

    # 4. Invalid mode (e.g., "evict") rejected cleanly at config time.
    with pytest.raises(MuxConfigError, match="Unsupported yield mode"):
        GpuYieldGuard(cfg, min_free_vram_mib=1024, mode="evict")  # type: ignore[arg-type]


def test_gpu_yield_guard_guaranteed_release_on_exception_and_retry():
    release_attempts = 0

    def flaky_release_transport(
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
    ) -> HttpResponse:
        nonlocal release_attempts
        if url.endswith("/admin/yield/acquire"):
            return _json_resp(
                200,
                {
                    "reservation_id": "res-exc",
                    "epoch": 9,
                    "managed_pids_by_gpu": {"0": []},
                    "free_vram_mib_by_gpu": {"0": 90_000},
                },
            )
        if url.endswith("/admin/yield/release"):
            release_attempts += 1
            if release_attempts == 1:
                return _json_resp(503, {"error": "temporary busy"})
            return _json_resp(200, {"released": True})
        return _json_resp(404, {})

    cfg = MuxAdminConfig(admin_url="http://127.0.0.1:8080")
    guard = GpuYieldGuard(
        cfg,
        min_free_vram_gib=64.0,
        mode="stop",
        release_retries=3,
        release_retry_delay_s=0.0,
        transport=flaky_release_transport,
    )
    with pytest.raises(RuntimeError, match="training OOM"):
        with guard:
            raise RuntimeError("training OOM")
    assert release_attempts == 2
    assert guard.released is True


def test_gpu_yield_guard_preserves_acquire_epoch_across_vram_wait_status_polls():
    status_polls = 0
    release_payloads: list[dict[str, Any]] = []

    def polling_transport(
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
    ) -> HttpResponse:
        nonlocal status_polls
        req = json.loads((body or b"{}").decode("utf-8")) if body else {}
        if url.endswith("/admin/yield/acquire"):
            # Initially VRAM is still draining (40_000 < 80_000), epoch == 17.
            return _json_resp(
                200,
                {
                    "reservation_id": "res-wait",
                    "lease_id": "lease-wait",
                    "epoch": 17,
                    "managed_pids_by_gpu": {"0": [{"pid": 777, "start_ticks": 555}]},
                    "free_vram_mib_by_gpu": {"0": 40_000},
                },
            )
        if url.endswith("/admin/status"):
            status_polls += 1
            # /admin/status returns null epoch on poll 1 and a different epoch on poll 2!
            return _json_resp(
                200,
                {
                    "epoch": None if status_polls == 1 else 999,
                    "managed_pids_by_gpu": {"0": [{"pid": 777, "start_ticks": 555}]},
                    "free_vram_mib_by_gpu": {"0": 45_000 if status_polls == 1 else 90_000},
                },
            )
        if url.endswith("/admin/yield/release"):
            release_payloads.append(req)
            return _json_resp(200, {"released": True})
        return _json_resp(404, {})

    cfg = MuxAdminConfig(admin_url="http://127.0.0.1:8080")
    guard = GpuYieldGuard(
        cfg,
        min_free_vram_mib=80_000,
        mode="sleep",
        wait_vram_timeout_s=5.0,
        poll_interval_s=0.001,
        transport=polling_transport,
    )
    with guard as state:
        assert status_polls == 2
        assert state.epoch == 17
        assert state.free_vram_mib_by_gpu["0"] == 90_000.0
    # Release MUST send acquire's original epoch == 17!
    assert len(release_payloads) == 1
    assert release_payloads[0]["reservation_id"] == "res-wait"
    assert release_payloads[0]["epoch"] == 17


# ---------------------------------------------------------------------------
# PropagatorWorkflowRunner & nlop-submit CLI tests
# ---------------------------------------------------------------------------


def test_workflow_runner_spec_construction_all_workflows_and_nda_guard():
    client = PropagatorClient("https://prop.example.test", api_key="nlprop_wf_12345")
    runner = PropagatorWorkflowRunner(client)

    for wf_name, expected_mod in (
        ("sft_lora", "nlop.sft_lora.train"),
        ("rl_lora", "nlop.rl_lora.train"),
        ("online_grpo", "nlop.rl_lora.vllm_train"),
        ("node_sft_rft", "nlop.node_lora.fsdp_sft"),
        ("node_online_grpo", "nlop.node_lora.fsdp_grpo"),
    ):
        backend = "slurm-batch" if wf_name.startswith("node_") else "podman-local"
        zone = "federated-slurm" if wf_name.startswith("node_") else "lab-vetted"
        cfg = WorkflowRunConfig(
            workflow_name=wf_name,
            model_ro_cache="base/qwen-7b",
            backend_kind=backend,
            trust_zone=zone,
            data_classification="mit_low_risk_research",
            extra_args=("--steps", "10"),
        )
        spec = runner.build_job_spec(cfg)
        assert spec["max_attempts"] == 1
        assert spec["trust_zone"] == zone
        assert spec["backend_kind"] == backend
        assert spec["required_ro_caches"] == ["base/qwen-7b"]
        assert expected_mod in spec["command"]
        expected_model_path = (
            "/caches/base/qwen-7b" if backend == "slurm-batch" else "/models/base/qwen-7b"
        )
        assert expected_model_path in spec["command"]

    # NDA rejected on federated-slurm / cloud-isolated.
    with pytest.raises(PropagatorPolicyError, match="lab_private_nda"):
        WorkflowRunConfig(
            workflow_name="sft_lora",
            model="demo/m",
            backend_kind="cloud-run-job",
            trust_zone="cloud-isolated",
            data_classification="lab_private_nda",
        )

    # Secrets refused in WorkflowRunConfig.env.
    with pytest.raises(PropagatorPolicyError, match="secret"):
        WorkflowRunConfig(
            workflow_name="sft_lora",
            model="demo/m",
            env={"HF_TOKEN": "hf_secret_1234567890abcdef"},
        )


def test_workflow_runner_end_to_end_pull_and_adapter_verification(tmp_path: Path):
    data_dir = tmp_path / "dataset"
    data_dir.mkdir()
    (data_dir / "train.jsonl").write_text('{"id":"1","prompt":"hi","target":"yo","split":"train"}\n')

    # Prepare a real verified vLLM adapter output archive.
    stage_out = tmp_path / "remote_output"
    hf_dir, _ = _create_verified_vllm_adapter(tmp_path, "pulled")
    (stage_out / "adapter").mkdir(parents=True)
    for f in hf_dir.iterdir():
        (stage_out / "adapter" / f.name).write_bytes(f.read_bytes())
    export_vllm_adapter(stage_out / "adapter", stage_out / "adapter-vllm", family="qwen3_5")
    out_archive, out_manifest = pack_directory_tar_gz(stage_out)

    blobs: dict[str, bytes] = {out_manifest["digest"]: out_archive}

    def wf_transport(
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
        stream: bool,
    ) -> HttpResponse:
        if method == "POST" and url.endswith("/v1/blobs/upload-urls"):
            dig = json.loads((body or b"{}").decode("utf-8"))["digest"]
            return _json_resp(
                200,
                {
                    "digest": dig,
                    "url": f"/v1/blobs/put/{dig}",
                    "method": "PUT",
                    "mode": "local-http",
                    "requires_api_auth": True,
                    "headers": {},
                    "expires_at": "2030-01-01T00:00:00Z",
                },
            )
        if method == "PUT" and "/v1/blobs/put/" in url:
            dig = url.split("/v1/blobs/put/", 1)[1]
            blobs[dig] = body or b""
            return HttpResponse(status=200, headers={}, body=b"")
        if method == "POST" and url.endswith("/v1/blobs/confirm"):
            return _json_resp(200, {"ok": True})
        if method == "POST" and url.endswith("/v1/jobs"):
            return _json_resp(201, {"job_id": "job-wf-1", "state": "queued"})
        if "/v1/jobs/job-wf-1/logs" in url and stream:
            return HttpResponse(
                status=200,
                headers={},
                lines=[
                    "id: 0",
                    "event: log",
                    'data: {"seq": 0, "stream": "stdout", "text": "step 1 done"}',
                    "",
                    "event: done",
                    'data: {"state": "succeeded"}',
                    "",
                ],
            )
        if method == "GET" and url.endswith("/v1/jobs/job-wf-1"):
            return _json_resp(
                200,
                {
                    "job_id": "job-wf-1",
                    "state": "succeeded",
                    "reason": "ok",
                    "exit_code": 0,
                    "output_blob": out_manifest,
                },
            )
        if method == "POST" and url.endswith("/v1/blobs/download-urls"):
            dig = json.loads((body or b"{}").decode("utf-8"))["digest"]
            return _json_resp(
                200,
                {
                    "digest": dig,
                    "url": f"/v1/blobs/get/{dig}",
                    "method": "GET",
                    "mode": "local-http",
                    "requires_api_auth": True,
                    "headers": {},
                    "expires_at": "2030-01-01T00:00:00Z",
                },
            )
        if method == "GET" and "/v1/blobs/get/" in url:
            dig = url.split("/v1/blobs/get/", 1)[1]
            return HttpResponse(status=200, headers={}, body=blobs[dig])
        return _json_resp(404, {"error": "not_found"})

    client = PropagatorClient(
        "https://prop.example.test", api_key="nlprop_wf_12345", transport=wf_transport
    )
    runner = PropagatorWorkflowRunner(client)
    pulled_dir = tmp_path / "local_out"
    logs_seen: list[str] = []

    res = runner.run(
        WorkflowRunConfig(
            workflow_name="sft_lora",
            model="demo/qwen",
            data_dir=data_dir,
            output_dir=pulled_dir,
            model_family="qwen3_5",
        ),
        follow_logs=True,
        log_callback=lambda c: logs_seen.append(str(c["text"])),
        poll_interval_s=0.001,
    )
    assert res.state == "succeeded"
    assert logs_seen == ["step 1 done"]
    assert res.adapter_verification is not None
    assert res.adapter_verification["verified"] is True

    # Tamper adapter inside remote output -> post-pull verification MUST fail closed!
    wpath = stage_out / "adapter-vllm" / "adapter_model.safetensors"
    tampered = bytearray(wpath.read_bytes())
    tampered[-1] ^= 0xFF
    wpath.write_bytes(bytes(tampered))
    bad_archive, bad_manifest = pack_directory_tar_gz(stage_out)
    blobs[bad_manifest["digest"]] = bad_archive
    out_manifest.clear()
    out_manifest.update(bad_manifest)

    with pytest.raises(AdapterVerificationError, match="SHA-256 mismatch"):
        runner.run(
            WorkflowRunConfig(
                workflow_name="sft_lora",
                model="demo/qwen",
                output_dir=tmp_path / "local_out_bad",
                model_family="qwen3_5",
            ),
            follow_logs=False,
            poll_interval_s=0.001,
        )


def test_submit_cli_help_no_api_key_flag_and_pure_stdlib():
    parser = submit_cli.build_parser()
    help_text = parser.format_help()
    assert "fleet" in help_text
    assert "workflow" in help_text
    assert "verify-reward" in help_text
    assert "publish-adapter" in help_text

    # Confirm ZERO --api-key or --auth-token raw secret argv flags on any subcommand!
    for sub in ("fleet", "workflow", "verify-reward", "publish-adapter"):
        res = subprocess.run(
            [sys.executable, "-m", "nlop.propagator.submit_cli", sub, "--help"],
            env={"PYTHONPATH": str(SRC_ROOT)},
            text=True,
            capture_output=True,
            check=True,
        )
        assert "--api-key " not in res.stdout
        assert "--auth-token " not in res.stdout
