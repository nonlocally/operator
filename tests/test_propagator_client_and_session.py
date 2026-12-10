"""Unit tests for pure-stdlib PropagatorClient, tar.gz security, and PropagatorSessionTransport."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from nlop.propagator.client import (
    DEFAULT_MAX_ARTIFACT_BYTES,
    MAX_INPUT_BLOB_BYTES,
    BlobArchiveError,
    HttpResponse,
    PropagatorApiError,
    PropagatorAuthError,
    PropagatorClient,
    PropagatorConfig,
    PropagatorPolicyError,
    extract_tar_gz_to_dict,
    fit_input_blob_manifest_for_job_spec,
    pack_bytes_mapping_tar_gz,
    pack_directory_tar_gz,
    read_api_key_file,
    ro_cache_mount_path,
    scrub_secrets,
    unpack_tar_gz_safe,
    validate_data_classification,
    validate_env_mapping,
)
from nlop.propagator.session_transport import (
    MissingIdempotencyKeyError,
    PropagatorSessionConfig,
    PropagatorSessionTransport,
    SessionConflictError,
    SessionEpochChangedError,
    SessionLeaseFencedError,
    SessionSequenceError,
    SessionTransportError,
    map_rest_to_rpc,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"


def _json_resp(status: int, payload: Any, headers: dict[str, str] | None = None) -> HttpResponse:
    return HttpResponse(
        status=status,
        headers=dict(headers or {"Content-Type": "application/json"}),
        body=json.dumps(payload).encode("utf-8"),
    )


def test_clean_interpreter_pure_stdlib_propagator_imports():
    probe = (
        "import sys\n"
        f"sys.path.insert(0, {str(SRC_ROOT)!r})\n"
        "import nlop.propagator\n"
        "import nlop.propagator.client\n"
        "import nlop.propagator.session_transport\n"
        "import nlop.propagator.reward_backend\n"
        "import nlop.propagator.workflow_runner\n"
        "import nlop.propagator.mux_handoff\n"
        "import nlop.propagator.submit_cli\n"
        "for name in nlop.propagator.__all__:\n"
        "    assert getattr(nlop.propagator, name) is not None, name\n"
        "forbidden = {\n"
        "    'httpx', 'requests', 'pydantic', 'typer', 'fastapi',\n"
        "    'torch', 'vllm', 'numpy', 'safetensors', 'transformers', 'peft',\n"
        "}\n"
        "loaded = forbidden & set(sys.modules)\n"
        "assert not loaded, f'Forbidden imports loaded: {loaded}'\n"
        "print('STDLIB_ONLY_OK')\n"
    )
    out = subprocess.check_output([sys.executable, "-I", "-S", "-c", probe], text=True)
    assert out.strip().endswith("STDLIB_ONLY_OK")


def test_config_key_file_permissions_and_env_precedence(tmp_path: Path):
    key_file = tmp_path / "propagator-key"
    key_file.write_text("nlprop_secret_key_from_file_123456\n", encoding="utf-8")

    # Group/world readable key file MUST be refused.
    os.chmod(key_file, 0o644)
    with pytest.raises(PropagatorAuthError, match="0600"):
        read_api_key_file(key_file)

    os.chmod(key_file, 0o640)
    with pytest.raises(PropagatorAuthError, match="0600"):
        read_api_key_file(key_file)

    os.chmod(key_file, 0o604)
    with pytest.raises(PropagatorAuthError, match="0600"):
        read_api_key_file(key_file)

    # 0600 file succeeds.
    os.chmod(key_file, 0o600)
    assert read_api_key_file(key_file) == "nlprop_secret_key_from_file_123456"

    # Symlink key file MUST be refused even if target is 0600.
    sym_key = tmp_path / "key-link"
    sym_key.symlink_to(key_file)
    with pytest.raises(PropagatorAuthError):
        read_api_key_file(sym_key)

    # Env precedence: NLPROP_API_KEY > key file.
    cfg_file = PropagatorConfig.from_env_and_files(
        base_url="https://prop.example.test",
        api_key_file=key_file,
        environ={},
    )
    assert cfg_file.api_key == "nlprop_secret_key_from_file_123456"
    assert "nlprop_secret" not in repr(cfg_file)

    cfg_env = PropagatorConfig.from_env_and_files(
        environ={
            "NLPROP_URL": "https://prop.example.test/",
            "NLPROP_API_KEY": "nlprop_env_token_999999",
            "PROP_SERVERLESS_ID_TOKEN": "idtoken_abcdef123456",
        },
        api_key_file=key_file,
    )
    assert cfg_env.base_url == "https://prop.example.test"
    assert cfg_env.api_key == "nlprop_env_token_999999"
    assert cfg_env.serverless_id_token == "idtoken_abcdef123456"
    assert "nlprop_env_token" not in repr(cfg_env)
    assert "idtoken_abcdef" not in repr(cfg_env)


def test_same_origin_auth_signed_url_no_leak_and_redirect_block():
    seen_calls: list[tuple[str, str, dict[str, str]]] = []
    blob_data = b"hello propagator blob"
    digest = f"sha256:{hashlib.sha256(blob_data).hexdigest()}"

    def fake_transport(
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
        stream: bool,
    ) -> HttpResponse:
        seen_calls.append((method, url, dict(headers)))
        if url == "https://prop.example.test/v1/blobs/upload-urls":
            return _json_resp(
                200,
                {
                    "digest": digest,
                    "url": "https://storage.googleapis.com/bucket/obj?sig=abc",
                    "method": "PUT",
                    "mode": "gcs-v4",
                    "requires_api_auth": False,
                    "headers": {
                        "Content-Type": "application/octet-stream",
                        "X-Goog-Meta-Test": "1",
                        "Authorization": "Bearer injected-bad",
                    },
                    "expires_at": "2030-01-01T00:00:00Z",
                },
            )
        if url.startswith("https://storage.googleapis.com/"):
            return HttpResponse(status=200, headers={}, body=b"")
        if url == "https://prop.example.test/v1/blobs/confirm":
            return _json_resp(200, {"ok": True, "digest": digest})
        if url == "https://prop.example.test/v1/whoami":
            return HttpResponse(
                status=302,
                headers={"Location": "https://evil.example.test/steal"},
                body=b"",
            )
        if url == "https://prop.example.test/v1/blobs/download-urls":
            # Malicious server asks client to send API auth to a cross-origin URL.
            return _json_resp(
                200,
                {
                    "digest": digest,
                    "url": "https://evil.example.test/v1/blobs/x",
                    "method": "GET",
                    "mode": "lab-http",
                    "requires_api_auth": True,
                    "headers": {},
                    "expires_at": "2030-01-01T00:00:00Z",
                },
            )
        return _json_resp(404, {"error": "not_found"})

    client = PropagatorClient(
        "https://prop.example.test",
        api_key="nlprop_secret_token_abc123",
        serverless_id_token="serverless_jwt_xyz987",
        transport=fake_transport,
    )

    res = client.upload_blob(blob_data, classification="mit_low_risk_research")
    assert res["digest"] == digest
    assert res["mode"] == "gcs-v4"

    # Control plane call gets both auth headers.
    cp_headers = seen_calls[0][2]
    assert cp_headers["Authorization"] == "Bearer nlprop_secret_token_abc123"
    assert cp_headers["X-Serverless-Authorization"] == "Bearer serverless_jwt_xyz987"

    # Cross-origin GCS PUT MUST NOT receive Authorization or X-Serverless-Authorization!
    gcs_headers = seen_calls[1][2]
    lower_gcs = {k.lower() for k in gcs_headers}
    assert "authorization" not in lower_gcs
    assert "x-serverless-authorization" not in lower_gcs
    assert gcs_headers.get("X-Goog-Meta-Test") == "1"

    # Cross-origin redirect MUST be blocked.
    with pytest.raises(PropagatorPolicyError, match="redirect blocked"):
        client.whoami()

    # Cross-origin requires_api_auth=True MUST be refused before issuing request.
    with pytest.raises(PropagatorAuthError, match="cross-origin"):
        client.download_blob(digest, classification="mit_low_risk_research")


def test_secret_scrubbing_on_errors():
    secret = "nlprop_super_secret_value_001"
    raw = f"Failed auth with Authorization: Bearer topsecretbearer999 and {secret}"
    scrubbed = scrub_secrets(raw, extra_secrets=["topsecretbearer999"])
    assert secret not in scrubbed
    assert "topsecretbearer999" not in scrubbed
    assert "[REDACTED]" in scrubbed

    def err_transport(*_a: Any) -> HttpResponse:
        return _json_resp(
            500,
            {"error": f"leaked key {secret} and Bearer anothersecret12345"},
        )

    client = PropagatorClient(
        "https://prop.example.test",
        api_key=secret,
        transport=err_transport,
    )
    with pytest.raises(PropagatorApiError) as exc_info:
        client.whoami()
    msg = str(exc_info.value)
    assert secret not in msg
    assert "anothersecret12345" not in msg

    # Provider token patterns MUST be redacted by scrub_secrets() AND rejected in JobSpec.env!
    provider_tokens = [
        "sk-proj-AbCdEf1234567890xyz",
        "sk-ant-api03-AbCdEf1234567890",
        "xoxb-1234567890-abcdef",
        "xoxp-9876543210-zyxwvu",
        "glpat-AbCdEf1234567890",
        "ghp_AbCdEf123456789012345678",
        "ghs_XyZ1234567890abcdef",
        "hf_AbCdEf1234567890",
        "AKIAIOSFODNN7EXAMPLE",
        "sk-1234567890abcdef1234",
    ]
    for tok in provider_tokens:
        cleaned = scrub_secrets(f"leaked provider token={tok} in error")
        assert tok not in cleaned, f"Failed to scrub {tok!r}: {cleaned!r}"
        assert "[REDACTED]" in cleaned
        with pytest.raises(PropagatorPolicyError, match="secret"):
            validate_env_mapping({"NORMAL_VAR": tok})

    # Secret-looking env keys (including HUGGING_FACE_HUB_TOKEN, HF_HUB_TOKEN, SLACK_TOKEN) rejected!
    for secret_key in (
        "HUGGING_FACE_HUB_TOKEN",
        "HF_HUB_TOKEN",
        "SLACK_TOKEN",
        "MY_SERVICE_AUTH_KEY",
        "DB_PASSWORD",
        "CUSTOM_PRIVATE_KEY",
    ):
        with pytest.raises(PropagatorPolicyError, match="secret-looking"):
            validate_env_mapping({secret_key: "harmless-placeholder"})
    # Non-secret tokenizer flag remains permitted.
    assert validate_env_mapping({"TOKENIZERS_PARALLELISM": "false"}) == {
        "TOKENIZERS_PARALLELISM": "false"
    }


def test_tar_gz_deterministic_packing_and_security_guards(tmp_path: Path):
    src = tmp_path / "src_dir"
    (src / "sub").mkdir(parents=True)
    (src / "a.txt").write_text("alpha", encoding="utf-8")
    (src / "sub" / "b.bin").write_bytes(b"\x00\x01\x02")

    raw1, man1 = pack_directory_tar_gz(src)
    raw2, man2 = pack_directory_tar_gz(src)
    assert raw1 == raw2
    assert man1 == man2
    assert man1["file_count"] == 2
    assert man1["total_bytes"] == 8

    out_dir = tmp_path / "unpacked"
    extracted = unpack_tar_gz_safe(raw1, out_dir, expected_digest=man1["digest"])
    assert extracted == ["a.txt", "sub/b.bin"]
    assert (out_dir / "a.txt").read_text(encoding="utf-8") == "alpha"
    assert (out_dir / "sub" / "b.bin").read_bytes() == b"\x00\x01\x02"

    # Digest mismatch rejected.
    with pytest.raises(BlobArchiveError, match="digest mismatch"):
        unpack_tar_gz_safe(raw1, tmp_path / "bad_dig", expected_digest="sha256:" + "0" * 64)

    # Symlink in source directory rejected.
    sym_src = tmp_path / "sym_src"
    sym_src.mkdir()
    (sym_src / "link.txt").symlink_to(src / "a.txt")
    with pytest.raises(BlobArchiveError, match="Symlinks"):
        pack_directory_tar_gz(sym_src)

    # Hardlink in source directory rejected.
    hl_src = tmp_path / "hl_src"
    hl_src.mkdir()
    orig = hl_src / "orig.txt"
    orig.write_text("data", encoding="utf-8")
    os.link(orig, hl_src / "dup.txt")
    with pytest.raises(BlobArchiveError, match="Hardlinks"):
        pack_directory_tar_gz(hl_src)

    # Malicious archive with ../ traversal rejected.
    buf_trav = io.BytesIO()
    with gzip.GzipFile(fileobj=buf_trav, mode="wb", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tf:
            ti = tarfile.TarInfo("../escape.txt")
            ti.size = 4
            tf.addfile(ti, io.BytesIO(b"evil"))
    with pytest.raises(BlobArchiveError, match="traversal"):
        unpack_tar_gz_safe(buf_trav.getvalue(), tmp_path / "out_trav")

    # Malicious archive with symlink member rejected.
    buf_sym = io.BytesIO()
    with gzip.GzipFile(fileobj=buf_sym, mode="wb", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tf:
            ti = tarfile.TarInfo("evil_link")
            ti.type = tarfile.SYMTYPE
            ti.linkname = "/etc/passwd"
            tf.addfile(ti)
    with pytest.raises(BlobArchiveError, match="Symlinks"):
        unpack_tar_gz_safe(buf_sym.getvalue(), tmp_path / "out_sym")

    # Decompression bomb rejected via max_bytes bound.
    big_bytes, _ = pack_bytes_mapping_tar_gz({"zeros.bin": b"\x00" * 50_000})
    with pytest.raises(BlobArchiveError, match="exceeds"):
        unpack_tar_gz_safe(big_bytes, tmp_path / "out_bomb", max_bytes=4096)
    with pytest.raises(BlobArchiveError, match="exceeds"):
        extract_tar_gz_to_dict(big_bytes, max_bytes=4096)


def test_data_classification_gates_env_secret_guard_and_ro_cache_mount_paths():
    # Restricted refused by default.
    with pytest.raises(PropagatorPolicyError, match="restricted"):
        validate_data_classification("restricted", "lab-vetted", "podman-local")

    # lab_private_nda refused on non-lab zones/backends.
    with pytest.raises(PropagatorPolicyError, match="lab_private_nda"):
        validate_data_classification("lab_private_nda", "cloud-isolated", "cloud-run-job")
    with pytest.raises(PropagatorPolicyError, match="lab_private_nda"):
        validate_data_classification("lab_private_nda", "federated-slurm", "slurm-batch")

    # Valid lab-vetted NDA placement passes.
    validate_data_classification("lab_private_nda", "lab-vetted", "podman-local")
    validate_data_classification("lab_private_nda", "lab-vetted", "apple-container")

    # Mismatched trust_zone/backend_kind rejected.
    with pytest.raises(PropagatorPolicyError):
        validate_data_classification("public", "lab-vetted", "cloud-run-job")

    # Plaintext JobSpec.env secret guard.
    with pytest.raises(PropagatorPolicyError, match="secret"):
        validate_env_mapping({"WANDB_API_KEY": "some-key-value"})
    with pytest.raises(PropagatorPolicyError, match="secret"):
        validate_env_mapping({"SAFE_VAR": "nlprop_leaked_token_12345"})
    with pytest.raises(PropagatorPolicyError, match="secret"):
        validate_env_mapping({"AUTH_HDR": "Bearer supersecretvalue999"})
    assert validate_env_mapping({"NLOP_RUN_NAME": "sft-demo"}) == {"NLOP_RUN_NAME": "sft-demo"}

    # Backend-specific RO cache mount paths.
    assert ro_cache_mount_path("podman-local", "base/qwen-7b") == "/models/base/qwen-7b"
    assert ro_cache_mount_path("apple-container", "base/qwen-7b") == "/caches/base/qwen-7b"
    assert ro_cache_mount_path("slurm-batch", "base/qwen-7b") == "/caches/base/qwen-7b"

    # NDA blob upload & download MUST refuse mode == 'gcs-v4'.
    blob = b"nda payload"
    digest = f"sha256:{hashlib.sha256(blob).hexdigest()}"

    def gcs_transport(method: str, url: str, *_a: Any) -> HttpResponse:
        return _json_resp(
            200,
            {
                "digest": digest,
                "url": "https://storage.googleapis.com/bucket/nda",
                "method": "PUT" if "upload" in url else "GET",
                "mode": "gcs-v4",
                "requires_api_auth": False,
                "headers": {},
                "expires_at": "2030-01-01T00:00:00Z",
            },
        )

    client = PropagatorClient(
        "https://prop.example.test", api_key="nlprop_test_key_123", transport=gcs_transport
    )
    with pytest.raises(PropagatorPolicyError, match="gcs-v4"):
        client.upload_blob(blob, classification="lab_private_nda")
    with pytest.raises(PropagatorPolicyError, match="gcs-v4"):
        client.download_blob(digest, classification="lab_private_nda")

    # create_job refuses missing explicit trust_zone / backend_kind.
    with pytest.raises(PropagatorPolicyError, match="explicit trust_zone"):
        client.create_job({"image": "nlop-train", "command": ["echo", "hi"]})


def test_fleet_discovery_mid_lease_artifacts_and_sse_reconnect():
    artifact_bytes, artifact_manifest = pack_bytes_mapping_tar_gz({"adapter.txt": b"weights"})
    artifact_digest = artifact_manifest["digest"]
    sse_calls: list[dict[str, str]] = []
    routes_hit: list[str] = []

    def fake_transport(
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
        stream: bool,
    ) -> HttpResponse:
        routes_hit.append(f"{method} {url}")
        if url.endswith("/v1/fleet/summary"):
            return _json_resp(
                200,
                {
                    "generated_at": "2026-12-09T00:00:00Z",
                    "queue_counts": {"queued": 1, "running": 2},
                    "workers_total": 2,
                    "workers_online": 2,
                    "workers_quarantined": 0,
                    "gpus_total": 8,
                    "gpus_idle": 4,
                    "gpus_busy": 4,
                    "gpus_held": 0,
                    "workers": [
                        {
                            "worker_id": "w1",
                            "worker_name": "lab-gpu-1",
                            "trust_zone": "lab-vetted",
                            "backend_kind": "podman-local",
                            "status": "online",
                            "slots_idle": 2,
                            "slots_busy": 2,
                            "slots_held": 0,
                            "ro_caches": ["models/base-7b", "datasets/math"],
                            "supported_images": ["nlop-train", "python-sci-cpu"],
                            "max_gpus_per_job": 4,
                            "gpus": [{"gpu_model": "H100-80GB", "status": "idle"}],
                        },
                        {
                            "worker_id": "w2",
                            "worker_name": "mac-cpu-1",
                            "trust_zone": "lab-vetted",
                            "backend_kind": "apple-container",
                            "status": "online",
                            "slots_idle": 4,
                            "slots_busy": 0,
                            "slots_held": 0,
                            "gpus": [],
                        },
                    ],
                },
            )
        if url.endswith("/v1/leases/lease-1/artifacts/upload-url"):
            return _json_resp(
                200,
                {
                    "digest": artifact_digest,
                    "url": "/v1/blobs/local-put",
                    "method": "PUT",
                    "mode": "local-http",
                    "requires_api_auth": True,
                    "headers": {},
                    "expires_at": "2030-01-01T00:00:00Z",
                },
            )
        if url.endswith("/v1/blobs/local-put"):
            assert body == artifact_bytes
            return HttpResponse(status=200, headers={"x-lab-blob-receipt": "rcpt-42"}, body=b"")
        if url.endswith("/v1/leases/lease-1/artifacts"):
            parsed = json.loads((body or b"{}").decode("utf-8"))
            assert parsed["receipt"] == "rcpt-42"
            return _json_resp(200, {"artifact_id": "art-1", "digest": artifact_digest})
        if url.endswith("/v1/sessions/sess-1/artifacts"):
            return _json_resp(200, {"artifacts": [{"artifact_id": "art-1", "digest": artifact_digest}]})
        if url.endswith("/v1/sessions/sess-1/artifacts/art-1/download-url"):
            return _json_resp(
                200,
                {
                    "digest": artifact_digest,
                    "url": "/v1/blobs/local-get",
                    "method": "GET",
                    "mode": "local-http",
                    "requires_api_auth": True,
                    "headers": {},
                    "expires_at": "2030-01-01T00:00:00Z",
                },
            )
        if url.endswith("/v1/blobs/local-get"):
            return HttpResponse(status=200, headers={}, body=artifact_bytes)
        if "/v1/jobs/job-sse/logs" in url and stream:
            sse_calls.append(dict(headers))
            if len(sse_calls) == 1:
                lines = [
                    "retry: 0",
                    ": keepalive",
                    "id: 0",
                    "event: log",
                    'data: {"seq": 0, "stream": "stdout", "text": "line0"}',
                    "",
                    "event: reconnect",
                    'data: {"next_seq": 1}',
                    "",
                ]
                return HttpResponse(status=200, headers={}, lines=lines)
            lines = [
                "id: 0",
                "event: log",
                'data: {"seq": 0, "stream": "stdout", "text": "line0"}',
                "",
                "id: 1",
                "event: log",
                'data: {"seq": 1, "stream": "stdout", "text": "line1"}',
                "",
                "event: done",
                'data: {"state": "succeeded"}',
                "",
            ]
            return HttpResponse(status=200, headers={}, lines=lines)
        if url.endswith("/v1/jobs/job-sse"):
            return _json_resp(200, {"job_id": "job-sse", "state": "running"})
        return _json_resp(404, {"error": "not_found"})

    client = PropagatorClient(
        "https://prop.example.test",
        api_key="nlprop_test_key_123",
        sse_reconnect_delay_s=0.0,
        transport=fake_transport,
    )

    caps = client.discover_capabilities()
    assert caps["ro_caches"] == ["datasets/math", "models/base-7b"]
    assert caps["supported_images"] == ["nlop-train", "python-sci-cpu"]
    assert caps["max_gpus_per_job"] == 4
    assert caps["workers"][1]["max_gpus_per_job"] is None

    up = client.upload_lease_artifact(
        "lease-1",
        artifact_bytes,
        artifact_manifest,
        worker_instance_id="wi-1",
        artifact_name="step-10",
    )
    assert up["ok"] is True
    assert up["receipt"] == "rcpt-42"

    listed = client.list_session_artifacts("sess-1")
    assert listed[0]["artifact_id"] == "art-1"
    pulled = client.download_session_artifact("sess-1", "art-1")
    assert pulled == artifact_bytes

    chunks = list(client.stream_logs("job-sse"))
    assert [c["text"] for c in chunks] == ["line0", "line1"]
    assert sse_calls[1]["Last-Event-ID"] == "0"


def test_rest_to_rpc_mapping_covers_all_service_routes():
    assert map_rest_to_rpc("GET", "/v1/capabilities") == ("capabilities", {})
    assert map_rest_to_rpc("POST", "/v1/models", {"base_model": "m"}) == (
        "create_model",
        {"base_model": "m"},
    )
    assert map_rest_to_rpc("DELETE", "/v1/models/m1") == ("close_model", {"model_id": "m1"})
    assert map_rest_to_rpc("POST", "/v1/models/m1/forward", {"datums": []}) == (
        "forward",
        {"datums": [], "model_id": "m1"},
    )
    assert map_rest_to_rpc("POST", "/v1/models/m1/forward_backward", {"datums": []}) == (
        "forward_backward",
        {"datums": [], "model_id": "m1"},
    )
    assert map_rest_to_rpc("POST", "/v1/models/m1/optim_step", {"lr": 1e-4}) == (
        "optim_step",
        {"lr": 1e-4, "model_id": "m1"},
    )
    assert map_rest_to_rpc("POST", "/v1/models/m1/save_state", {"name": "s1"}) == (
        "save_state",
        {"name": "s1", "model_id": "m1"},
    )
    assert map_rest_to_rpc("POST", "/v1/models/m1/load_state", {"path": "p"}) == (
        "load_state",
        {"path": "p", "model_id": "m1"},
    )
    assert map_rest_to_rpc("POST", "/v1/models/m1/save_weights_for_sampler", {"name": "w"}) == (
        "save_weights_for_sampler",
        {"name": "w", "model_id": "m1"},
    )
    assert map_rest_to_rpc("POST", "/v1/samplers", {"base_model": "m"}) == (
        "create_sampler",
        {"base_model": "m"},
    )
    assert map_rest_to_rpc("DELETE", "/v1/samplers/s1") == ("close_sampler", {"sampler_id": "s1"})
    assert map_rest_to_rpc("POST", "/v1/samplers/s1/sample", {"prompt": [1]}) == (
        "sample",
        {"prompt": [1], "sampler_id": "s1"},
    )
    assert map_rest_to_rpc("POST", "/v1/samplers/s1/compute_logprobs", {"prompt": [1]}) == (
        "compute_logprobs",
        {"prompt": [1], "sampler_id": "s1"},
    )
    assert map_rest_to_rpc("GET", "/v1/checkpoints") == ("list_checkpoints", {})
    assert map_rest_to_rpc("GET", "/v1/checkpoints/ckpt-1") == (
        "get_checkpoint",
        {"checkpoint_id": "ckpt-1"},
    )


def test_session_transport_lifecycle_spill_result_ref_409_and_close():
    stored_blobs: dict[str, bytes] = {}
    rpc_requests: list[tuple[dict[str, str], dict[str, Any]]] = []
    poll_count = 0
    cancelled: list[str] = []

    large_result_obj = {"loss": 0.42, "metrics": {"tokens": 2048}}
    large_result_bytes = json.dumps(large_result_obj).encode("utf-8")
    large_result_digest = f"sha256:{hashlib.sha256(large_result_bytes).hexdigest()}"
    stored_blobs[large_result_digest] = large_result_bytes

    corrupt_digest = "sha256:" + "a" * 64
    stored_blobs[corrupt_digest] = b'{"corrupted": true}'

    def fake_transport(
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
        stream: bool,
    ) -> HttpResponse:
        nonlocal poll_count
        if method == "POST" and url.endswith("/v1/sessions"):
            spec = json.loads((body or b"{}").decode("utf-8"))
            assert spec["mode"] == "session"
            assert spec["max_attempts"] == 1
            assert spec["session"]["require_safetensors_adapters"] is True
            assert spec["session"]["service_socket"] == "/run/nlprop/service.sock"
            return _json_resp(201, {"session_id": "sess-99", "state": "queued"})

        if method == "GET" and url.endswith("/v1/sessions/sess-99"):
            poll_count += 1
            if poll_count == 1:
                return _json_resp(200, {"session_id": "sess-99", "state": "queued"})
            return _json_resp(
                200,
                {
                    "session_id": "sess-99",
                    "state": "running",
                    "active_lease_id": "lease-abc",
                    "fencing_token": "fence-xyz",
                    "session_epoch": 7,
                    "relay_url": "https://prop.example.test",
                },
            )

        if method == "POST" and url.endswith("/v1/blobs/upload-urls"):
            req = json.loads((body or b"{}").decode("utf-8"))
            dig = req["digest"]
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
            stored_blobs[dig] = body or b""
            return HttpResponse(status=200, headers={}, body=b"")

        if method == "POST" and url.endswith("/v1/blobs/confirm"):
            return _json_resp(200, {"ok": True})

        if method == "POST" and url.endswith("/v1/blobs/download-urls"):
            req = json.loads((body or b"{}").decode("utf-8"))
            dig = req["digest"]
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
            return HttpResponse(status=200, headers={}, body=stored_blobs[dig])

        if method == "POST" and url.endswith("/v1/sessions/sess-99/rpc"):
            env = json.loads((body or b"{}").decode("utf-8"))
            rpc_requests.append((dict(headers), env))
            rpc_method = env["method"]
            if rpc_method == "forward_backward":
                return _json_resp(200, {"status": 200, "result_ref": f"blob://{large_result_digest}"})
            if rpc_method == "sample":
                return _json_resp(200, {"status": 200, "result_ref": f"blob://{corrupt_digest}"})
            if rpc_method == "forward":
                return _json_resp(
                    409,
                    {
                        "code": "sequence_out_of_order",
                        "message": "seq mismatch",
                        "expected_seq": 5,
                        "observed_seq": 9,
                    },
                )
            if rpc_method == "save_state":
                return _json_resp(
                    409,
                    {
                        "code": "idempotency_conflict",
                        "message": "Please retry with a fresh idempotency key",
                    },
                )
            if rpc_method == "load_state":
                return _json_resp(
                    409,
                    {
                        "code": "conflict",
                        "message": "Please wait before repeating this operation",
                    },
                )
            if rpc_method == "optim_step":
                return _json_resp(
                    409,
                    {
                        "code": "session_epoch_changed",
                        "message": "epoch rotated",
                        "current_epoch": 8,
                        "observed_epoch": 7,
                        "restored_step": 12,
                        "current_fencing_token": "fence-new",
                        "prior_fencing_token": "fence-xyz",
                        "restored_artifact": "art-12",
                    },
                )
            return _json_resp(200, {"status": 200, "result": {"ok": True}, "result_ref": None})

        if method == "POST" and url.endswith("/v1/sessions/sess-99/cancel"):
            cancelled.append("sess-99")
            return _json_resp(200, {"session_id": "sess-99", "state": "cancelled"})

        return _json_resp(404, {"error": "not_found"})

    client = PropagatorClient(
        "https://prop.example.test",
        api_key="nlprop_test_session_key",
        transport=fake_transport,
    )
    cfg = PropagatorSessionConfig(
        base_model="demo/model",
        backend_kind="podman-local",
        trust_zone="lab-vetted",
        data_classification="mit_low_risk_research",
        required_ro_caches=("models/demo",),
        blob_spill_threshold_bytes=280,
        poll_interval_s=0.001,
    )
    assert cfg.ro_cache_paths() == {"models/demo": "/models/models/demo"}

    with PropagatorSessionTransport(cfg, client=client) as transport:
        assert transport.session_id == "sess-99"
        assert transport.lease_id == "lease-abc"
        assert transport.fencing_token == "fence-xyz"
        assert transport.session_epoch == 7

        # 1. Oversized payload spills to canonical $blob_ref envelope AND transparent result_ref works!
        # B3: Mutating request without caller key MUST raise ValueError / MissingIdempotencyKeyError!
        big_payload = {"datums": [{"text": "X" * 400}]}
        with pytest.raises((MissingIdempotencyKeyError, ValueError)):
            transport.request(
                "POST",
                "/v1/models/m1/forward_backward",
                payload=json.dumps(big_payload).encode("utf-8"),
            )

        st, resp_bytes = transport.request(
            "POST",
            "/v1/models/m1/forward_backward",
            payload=json.dumps(big_payload).encode("utf-8"),
            headers={"X-Nlop-Idempotency-Key": "fb-key-1", "X-Nlop-Seq": "1"},
        )
        assert st == 200
        assert json.loads(resp_bytes.decode("utf-8")) == large_result_obj

        # Retry with the same caller key sends IDENTICAL request_id & idempotency_key!
        st_retry, _ = transport.request(
            "POST",
            "/v1/models/m1/forward_backward",
            payload=json.dumps(big_payload).encode("utf-8"),
            headers={"X-Nlop-Idempotency-Key": "fb-key-1", "X-Nlop-Seq": "1"},
        )
        assert st_retry == 200
        assert rpc_requests[1][1]["idempotency_key"] == rpc_requests[0][1]["idempotency_key"] == "fb-key-1"
        assert rpc_requests[1][1]["request_id"] == rpc_requests[0][1]["request_id"] == "fb-key-1"

        hdrs0, env0 = rpc_requests[0]
        assert hdrs0["X-Nlop-Lease-Id"] == "lease-abc"
        assert hdrs0["X-Nlop-Fencing-Token"] == "fence-xyz"
        assert hdrs0["X-Nlop-Seq"] == "1"
        # X-Nlop-Session-Epoch MUST NOT be auto-filled from Propagator fencing_token / session!
        assert "X-Nlop-Session-Epoch" not in hdrs0
        assert hdrs0["Idempotency-Key"] == env0["idempotency_key"] == "fb-key-1"
        assert hdrs0["X-Request-Id"] == env0["request_id"] == "fb-key-1"
        assert env0["method"] == "forward_backward"
        spilled_field = env0["payload"]["datums"][0]["text"]
        assert isinstance(spilled_field, dict)
        expected_blob_raw = json.dumps("X" * 400).encode("utf-8")
        expected_hex = hashlib.sha256(expected_blob_raw).hexdigest()
        assert spilled_field == {
            "$blob_ref": f"blob://sha256:{expected_hex}",
            "sha256": expected_hex,
            "size_bytes": len(expected_blob_raw),
            "content_type": "application/json",
        }
        assert env0["blob_refs"] == {"datums[0].text": f"blob://sha256:{expected_hex}"}
        assert json.loads(stored_blobs[f"sha256:{expected_hex}"].decode("utf-8")) == "X" * 400

        # 1b. Explicit JSON "result_ref": null unwraps "result" cleanly without blob fetch!
        cap_st, cap_bytes = transport.request("GET", "/v1/capabilities")
        assert cap_st == 200
        assert json.loads(cap_bytes.decode("utf-8")) == {"ok": True}

        # 2. result_ref SHA-256 mismatch MUST fail closed with BlobArchiveError!
        with pytest.raises(BlobArchiveError, match="digest mismatch"):
            transport.request("POST", "/v1/samplers/s1/sample", payload=b'{"prompt": [1]}')

        # 3. 409 sequence_out_of_order surfaces distinctly WITHOUT retry and keeps session alive!
        rpc_before = len(rpc_requests)
        with pytest.raises(SessionSequenceError) as seq_exc:
            transport.request(
                "POST",
                "/v1/models/m1/forward",
                payload=b'{"datums": []}',
                headers={"X-Nlop-Seq": "9"},
            )
        assert len(rpc_requests) == rpc_before + 1  # ZERO retries!
        assert seq_exc.value.expected_seq == 5
        assert seq_exc.value.observed_seq == 9
        assert seq_exc.value.is_relay_gap is False
        assert transport.is_fenced is False

        # 3b. 409 with "please" in message / idempotency_conflict MUST NOT fence the transport!
        with pytest.raises(SessionConflictError) as idem_exc:
            transport.request(
                "POST",
                "/v1/models/m1/save_state",
                payload=b'{"name": "s1"}',
                headers={"X-Nlop-Idempotency-Key": "save-1"},
            )
        assert not isinstance(idem_exc.value, SessionLeaseFencedError)
        assert idem_exc.value.code == "idempotency_conflict"
        assert transport.is_fenced is False

        with pytest.raises(SessionConflictError) as please_exc:
            transport.request(
                "POST",
                "/v1/models/m1/load_state",
                payload=b'{"path": "p"}',
                headers={"X-Nlop-Idempotency-Key": "load-1"},
            )
        assert not isinstance(please_exc.value, SessionLeaseFencedError)
        assert please_exc.value.code == "conflict"
        assert transport.is_fenced is False

        # 4. 409 session_epoch_changed surfaces BOTH PR #16 & propagator#29 fields and fences!
        rpc_before = len(rpc_requests)
        with pytest.raises(SessionEpochChangedError) as ep_exc:
            transport.request(
                "POST",
                "/v1/models/m1/optim_step",
                payload=b'{"lr": 0.001}',
                headers={"X-Nlop-Idempotency-Key": "opt-1", "X-Nlop-Session-Epoch": "7"},
            )
        assert len(rpc_requests) == rpc_before + 1  # ZERO retries!
        assert ep_exc.value.current_epoch == 8
        assert ep_exc.value.expected_epoch == 8
        assert ep_exc.value.observed_epoch == 7
        assert ep_exc.value.restored_step == 12
        assert ep_exc.value.current_fencing_token == "fence-new"
        assert ep_exc.value.prior_fencing_token == "fence-xyz"
        assert ep_exc.value.restored_artifact == "art-12"
        assert transport.is_fenced is True

        # 5. Further mutating RPCs after fencing fail closed immediately (0 network calls).
        with pytest.raises(SessionLeaseFencedError):
            transport.request(
                "POST",
                "/v1/models/m1/save_state",
                payload=b'{"name": "s1"}',
                headers={"X-Nlop-Idempotency-Key": "save-2"},
            )

    # 6. Context exit cleanly cancelled the session exactly once.
    assert cancelled == ["sess-99"]
    transport.close()
    assert cancelled == ["sess-99"]


def test_session_transport_nda_relay_guard_and_direct_loopback():
    # lab_private_nda without lab_relay_url / direct UDS / direct loopback MUST fail closed (403).
    with pytest.raises(PropagatorPolicyError, match="cloud RPC relay") as exc_info:
        PropagatorSessionConfig(
            base_model="private/model",
            backend_kind="podman-local",
            trust_zone="lab-vetted",
            data_classification="lab_private_nda",
        )
    assert exc_info.value.http_status == 403

    # With explicit lab_relay_url it routes ONLY to lab_relay_url and does NOT leak serverless ID token.
    seen_urls: list[str] = []
    relay_headers: dict[str, str] = {}

    def lab_transport(
        method: str,
        url: str,
        headers: dict[str, str],
        *_a: Any,
    ) -> HttpResponse:
        seen_urls.append(url)
        if url.endswith("/v1/sessions"):
            return _json_resp(201, {"session_id": "sess-nda"})
        if url.endswith("/v1/sessions/sess-nda"):
            return _json_resp(
                200,
                {
                    "session_id": "sess-nda",
                    "state": "running",
                    "active_lease_id": "l-nda",
                    "fencing_token": "f-nda",
                    "relay_url": "https://lab-relay.local:8443",
                },
            )
        if url == "https://lab-relay.local:8443/v1/sessions/sess-nda/rpc":
            relay_headers.update(headers)
            return _json_resp(200, {"status": 200, "result": {"ok": True}})
        if url.endswith("/v1/sessions/sess-nda/drain"):
            return _json_resp(200, {"draining": True})
        if url.endswith("/v1/sessions/sess-nda/cancel"):
            return _json_resp(200, {"state": "cancelled"})
        return _json_resp(404, {"error": "not_found"})

    client = PropagatorClient(
        "https://cloud-control.example.test",
        api_key="nlprop_nda_test_123456",
        serverless_id_token="cloud_serverless_secret_jwt_999",
        transport=lab_transport,
    )
    cfg = PropagatorSessionConfig(
        base_model="private/model",
        backend_kind="podman-local",
        trust_zone="lab-vetted",
        data_classification="lab_private_nda",
        lab_relay_url="https://lab-relay.local:8443",
        poll_interval_s=0.001,
    )
    with PropagatorSessionTransport(cfg, client=client) as tr:
        status, raw = tr.request("GET", "/v1/capabilities")
        assert status == 200
        assert json.loads(raw.decode("utf-8")) == {"ok": True}
        assert tr.drain() == {"draining": True}
    assert "https://lab-relay.local:8443/v1/sessions/sess-nda/rpc" in seen_urls
    assert "X-Serverless-Authorization" not in relay_headers

    # Direct loopback HTTP fallback works end-to-end against an ephemeral localhost server.
    seen_direct_headers: dict[str, str] = {}

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, *_a: Any) -> None:
            return

        def do_GET(self) -> None:  # noqa: N802
            seen_direct_headers.update({k.lower(): v for k, v in self.headers.items()})
            body = b'{"status":"ok"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        port = srv.server_address[1]
        direct_cfg = PropagatorSessionConfig(
            base_model="local/model",
            backend_kind="podman-local",
            trust_zone="lab-vetted",
            data_classification="lab_private_nda",
            direct_url=f"http://127.0.0.1:{port}",
            lease_id="direct-l1",
            fencing_token="direct-f1",
        )
        with PropagatorSessionTransport(direct_cfg) as direct_tr:
            st, data = direct_tr.request("GET", "/v1/health")
            assert st == 200
            assert json.loads(data.decode("utf-8")) == {"status": "ok"}
        assert seen_direct_headers["x-nlop-lease-id"] == "direct-l1"
        assert seen_direct_headers["x-nlop-fencing-token"] == "direct-f1"
    finally:
        srv.shutdown()
        srv.server_close()

    # Non-loopback direct_url rejected.
    with pytest.raises(PropagatorPolicyError, match="loopback"):
        PropagatorSessionConfig(
            base_model="m",
            direct_url="http://10.0.0.5:8080",
        )

    # Lease fenced 409 on direct path raises SessionLeaseFencedError cleanly.
    class _FenceHandler(BaseHTTPRequestHandler):
        def log_message(self, *_a: Any) -> None:
            return

        def do_POST(self) -> None:  # noqa: N802
            body = b'{"code":"lease_fenced","message":"stale lease"}'
            self.send_response(409)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv2 = ThreadingHTTPServer(("127.0.0.1", 0), _FenceHandler)
    t2 = threading.Thread(target=srv2.serve_forever, daemon=True)
    t2.start()
    try:
        port2 = srv2.server_address[1]
        direct_cfg2 = PropagatorSessionConfig(
            base_model="local/model",
            direct_url=f"http://127.0.0.1:{port2}",
        )
        with PropagatorSessionTransport(direct_cfg2) as tr2:
            with pytest.raises(SessionLeaseFencedError):
                tr2.request(
                    "POST",
                    "/v1/models/m1/optim_step",
                    payload=b"{}",
                    headers={"X-Nlop-Idempotency-Key": "direct-opt-1"},
                )
            assert tr2.is_fenced is True
            assert tr2.last_conflict_code == "lease_fenced"
    finally:
        srv2.shutdown()
        srv2.server_close()

    # Closed transport rejects new requests.
    with pytest.raises(SessionTransportError, match="closed"):
        tr2.request("GET", "/v1/health")


def test_upload_blob_confirm_mode_rules_and_artifact_size_limits():
    assert MAX_INPUT_BLOB_BYTES == 256 * 1024 * 1024
    assert DEFAULT_MAX_ARTIFACT_BYTES == 8 * 1024 * 1024 * 1024

    payload = b"mode confirm check payload"
    digest = f"sha256:{hashlib.sha256(payload).hexdigest()}"

    for mode, target_url, req_auth, expect_confirm in (
        ("local-http", "/v1/blobs/local-put", True, False),
        ("gcs-v4", "https://storage.googleapis.com/b/obj?sig=1", False, True),
        ("lab-http", "https://prop.example.test/lab-blobs/put", True, True),
    ):
        confirm_calls: list[dict[str, Any]] = []

        def _transport(
            method: str,
            url: str,
            headers: dict[str, str],
            body: bytes | None,
            timeout: float,
            stream: bool,
            *,
            _mode: str = mode,
            _turl: str = target_url,
            _auth: bool = req_auth,
            _cc: list[dict[str, Any]] = confirm_calls,
        ) -> HttpResponse:
            if method == "POST" and url.endswith("/v1/blobs/upload-urls"):
                return _json_resp(
                    200,
                    {
                        "digest": digest,
                        "url": _turl,
                        "method": "PUT",
                        "mode": _mode,
                        "requires_api_auth": _auth,
                        "headers": {},
                        "expires_at": "2030-01-01T00:00:00Z",
                    },
                )
            if method == "PUT":
                hdrs = {"x-lab-blob-receipt": "lab-rcpt-1"} if _mode == "lab-http" else {}
                return HttpResponse(status=200, headers=hdrs, body=b"")
            if method == "POST" and url.endswith("/v1/blobs/confirm"):
                if _mode == "local-http":
                    return _json_resp(403, {"error": "local-http auto-confirms"})
                parsed = json.loads((body or b"{}").decode("utf-8"))
                _cc.append(parsed)
                return _json_resp(200, {"ok": True, "digest": parsed["digest"]})
            return _json_resp(404, {"error": "not_found"})

        client = PropagatorClient(
            "https://prop.example.test",
            api_key="nlprop_mode_test_1234",
            transport=_transport,
        )
        assert client.max_artifact_bytes == DEFAULT_MAX_ARTIFACT_BYTES
        res = client.upload_blob(payload, classification="mit_low_risk_research")
        assert res["mode"] == mode
        if expect_confirm:
            assert len(confirm_calls) == 1
            assert confirm_calls[0]["digest"] == digest
            if mode == "lab-http":
                assert confirm_calls[0]["receipt"] == "lab-rcpt-1"
        else:
            assert confirm_calls == []
            assert res["confirm_response"] is None

        # Explicit max_bytes override enforces custom limit cleanly.
        with pytest.raises(BlobArchiveError, match="exceeds max size"):
            client.upload_blob(payload, classification="mit_low_risk_research", max_bytes=8)


def test_upload_blob_file_streaming_over_real_http_and_security_guards(tmp_path: Path):
    file_data = (b"checkpoint-chunk-" * 400)  # ~6.8 KiB across multiple 1 KiB chunks
    file_digest = f"sha256:{hashlib.sha256(file_data).hexdigest()}"
    ckpt_file = tmp_path / "ckpt.tar.gz"
    ckpt_file.write_bytes(file_data)

    received: dict[str, Any] = {"puts": [], "confirms": [], "mode": "local-http"}

    class _StreamHandler(BaseHTTPRequestHandler):
        def log_message(self, *_a: Any) -> None:
            return

        def do_POST(self) -> None:  # noqa: N802
            cl = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(cl).decode("utf-8")) if cl else {}
            if self.path == "/v1/blobs/upload-urls":
                resp = json.dumps(
                    {
                        "digest": req["digest"],
                        "url": "/v1/blobs/stream-target",
                        "method": "PUT",
                        "mode": received["mode"],
                        "requires_api_auth": True,
                        "headers": {},
                        "expires_at": "2030-01-01T00:00:00Z",
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
                return
            if self.path == "/v1/blobs/confirm":
                if received["mode"] == "local-http":
                    body = b'{"error":"forbidden on local-http"}'
                    self.send_response(403)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                received["confirms"].append(req)
                resp = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
                return
            self.send_response(404)
            self.end_headers()

        def do_PUT(self) -> None:  # noqa: N802
            cl = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(cl)
            received["puts"].append(body)
            self.send_response(200)
            if received["mode"] == "lab-http":
                self.send_header("x-lab-blob-receipt", "stream-rcpt-99")
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _StreamHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        port = srv.server_address[1]
        client = PropagatorClient(
            f"http://127.0.0.1:{port}",
            api_key="nlprop_stream_test_key",
            max_artifact_bytes=DEFAULT_MAX_ARTIFACT_BYTES,
        )

        # 1. local-http streaming PUT succeeds in 1 KiB chunks and SKIPS /v1/blobs/confirm!
        res_local = client.upload_blob_file(
            ckpt_file,
            classification="mit_low_risk_research",
            chunk_size=1024,
        )
        assert res_local["digest"] == file_digest
        assert res_local["size_bytes"] == len(file_data)
        assert received["puts"][-1] == file_data
        assert received["confirms"] == []

        # 2. lab-http streaming PUT succeeds AND calls /v1/blobs/confirm with receipt!
        received["mode"] = "lab-http"
        res_lab = client.upload_blob_file(
            ckpt_file,
            classification="lab_private_nda",
            chunk_size=1024,
        )
        assert res_lab["digest"] == file_digest
        assert res_lab["receipt"] == "stream-rcpt-99"
        assert len(received["confirms"]) == 1
        assert received["confirms"][0]["receipt"] == "stream-rcpt-99"

        # 3. Symlink file rejected (O_NOFOLLOW) and size > max_bytes rejected.
        sym_ckpt = tmp_path / "sym-ckpt.tar.gz"
        sym_ckpt.symlink_to(ckpt_file)
        with pytest.raises(BlobArchiveError):
            client.upload_blob_file(sym_ckpt)

        with pytest.raises(BlobArchiveError, match="exceeds max size"):
            client.upload_blob_file(ckpt_file, max_bytes=1024)
    finally:
        srv.shutdown()
        srv.server_close()


def test_session_transport_auto_seq_presend_failure_open_cleanup_timeouts_and_relay_gap():
    seen_timeouts: list[tuple[float, float]] = []
    seen_seqs: list[str] = []
    seen_headers: list[dict[str, str]] = []
    cancelled_ids: list[str] = []

    def tr(
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
        stream: bool,
    ) -> HttpResponse:
        if method == "POST" and url.endswith("/v1/sessions"):
            return _json_resp(201, {"session_id": "sess-auto"})
        if method == "GET" and url.endswith("/v1/sessions/sess-auto"):
            return _json_resp(
                200,
                {
                    "session_id": "sess-auto",
                    "state": "running",
                    "active_lease_id": "lease-1",
                    "fencing_token": "fence-999",
                },
            )
        if method == "POST" and url.endswith("/v1/sessions/sess-auto/rpc"):
            env = json.loads((body or b"{}").decode("utf-8"))
            seen_timeouts.append((env["timeout_s"], timeout))
            seen_headers.append(dict(headers))
            if "X-Nlop-Seq" in headers:
                seen_seqs.append(headers["X-Nlop-Seq"])
            if env["method"] == "forward":
                # Relay-gap 409: sequence_out_of_order WITHOUT expected_seq!
                return _json_resp(
                    409,
                    {"code": "sequence_out_of_order", "message": "relay gap detected"},
                )
            # Non-envelope application payload containing an int "status" field MUST NOT be stripped!
            if env["method"] == "health":
                return _json_resp(200, {"status": 1, "healthy": True, "step": 4})
            return _json_resp(200, {"ok": True, "result": {"done": True}})
        if method == "POST" and url.endswith("/v1/sessions/sess-auto/cancel"):
            cancelled_ids.append("sess-auto")
            return _json_resp(200, {"state": "cancelled"})
        return _json_resp(404, {"error": "not_found"})

    client = PropagatorClient("https://prop.example.test", api_key="nlprop_k_1234", transport=tr)
    cfg = PropagatorSessionConfig(
        base_model="demo/m",
        auto_sequence=True,
        http_timeout_margin_s=15.0,
        poll_interval_s=0.001,
    )
    with PropagatorSessionTransport(cfg, client=client) as session:
        # B4: Pre-send failures (bad route, invalid JSON, missing mutating key) MUST NOT consume seq!
        with pytest.raises(SessionTransportError):
            session.request("POST", "/v1/unknown/route", payload=b"{}")
        with pytest.raises(SessionTransportError):
            session.request("POST", "/v1/models/m1/forward_backward", payload=b"{bad json")
        with pytest.raises(MissingIdempotencyKeyError):
            session.request("POST", "/v1/models/m1/optim_step", payload=b"{}")

        # First real send MUST get seq == "1" (zero seqs burned by the 3 pre-send errors above!).
        st, raw = session.request(
            "POST",
            "/v1/models/m1/optim_step",
            payload=b'{"lr": 0.001}',
            headers={"X-Nlop-Idempotency-Key": "opt-seq-1"},
            timeout=900.0,  # Clamped to 600.0 for relay; HTTP timeout = 615.0!
        )
        assert st == 200
        assert json.loads(raw.decode("utf-8")) == {"done": True}
        assert seen_seqs == ["1"]
        # Timeout layering: relay_timeout_s clamped to 600.0, HTTP socket timeout = 615.0 > 600.0!
        assert seen_timeouts[0] == (600.0, 615.0)
        # X-Nlop-Session-Epoch MUST NOT be auto-filled from fencing_token!
        assert "X-Nlop-Session-Epoch" not in seen_headers[0]

        # Strict relay envelope detection: {"status": 1, "healthy": true, "step": 4} returned intact!
        h_st, h_raw = session.request("GET", "/v1/health")
        assert h_st == 200
        assert json.loads(h_raw.decode("utf-8")) == {"status": 1, "healthy": True, "step": 4}
        assert seen_seqs == ["1", "2"]

        # Relay-gap 409 (sequence_out_of_order without expected_seq) flagged with is_relay_gap=True!
        with pytest.raises(SessionSequenceError) as gap_exc:
            session.request("POST", "/v1/models/m1/forward", payload=b"{}")
        assert gap_exc.value.is_relay_gap is True
        assert gap_exc.value.expected_seq is None

    assert cancelled_ids == ["sess-auto"]

    # B5: open() failing AFTER session creation MUST cancel the created session!
    leaked_cancelled: list[str] = []

    def fail_open_tr(method: str, url: str, *_a: Any) -> HttpResponse:
        if method == "POST" and url.endswith("/v1/sessions"):
            return _json_resp(201, {"session_id": "sess-fail-open"})
        if method == "GET" and url.endswith("/v1/sessions/sess-fail-open"):
            return _json_resp(500, {"error": "control plane crash during wait"})
        if method == "POST" and url.endswith("/v1/sessions/sess-fail-open/cancel"):
            leaked_cancelled.append("sess-fail-open")
            return _json_resp(200, {"state": "cancelled"})
        return _json_resp(404, {})

    fail_client = PropagatorClient(
        "https://prop.example.test", api_key="nlprop_k_1234", transport=fail_open_tr
    )
    tr_fail = PropagatorSessionTransport(
        PropagatorSessionConfig(base_model="demo/m", poll_interval_s=0.001),
        client=fail_client,
    )
    with pytest.raises(PropagatorApiError):
        tr_fail.open()
    assert leaked_cancelled == ["sess-fail-open"]


def test_sse_503_reconnect_paginated_terminal_logs_and_lean_job_spec():
    sse_attempts = 0
    get_log_cursors: list[int] = []

    def sse_tr(
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
        stream: bool,
    ) -> HttpResponse:
        nonlocal sse_attempts
        if "/v1/jobs/job-pg/logs" in url and stream:
            sse_attempts += 1
            if sse_attempts == 1:
                return _json_resp(503, {"error": "gateway restart"})
            return HttpResponse(status=200, headers={}, lines=[])
        if method == "GET" and url.endswith("/v1/jobs/job-pg"):
            state = "running" if sse_attempts == 1 else "succeeded"
            return _json_resp(200, {"job_id": "job-pg", "state": state})
        if "/v1/jobs/job-pg/logs" in url and not stream:
            after = int(url.split("after_seq=")[1].split("&")[0])
            get_log_cursors.append(after)
            if after == 0:
                return _json_resp(
                    200,
                    {
                        "chunks": [{"seq": 0, "text": "p0"}, {"seq": 1, "text": "p1"}],
                        "next_seq": 2,
                    },
                )
            if after == 2:
                return _json_resp(
                    200,
                    {
                        "chunks": [{"seq": 2, "text": "p2"}],
                        "next_seq": 3,
                    },
                )
            return _json_resp(200, {"chunks": [], "next_seq": 3})
        return _json_resp(404, {})

    client = PropagatorClient(
        "https://prop.example.test",
        api_key="nlprop_k_1234",
        sse_reconnect_delay_s=0.0,
        transport=sse_tr,
    )
    logs = list(client.stream_logs("job-pg"))
    assert [c["text"] for c in logs] == ["p0", "p1", "p2"]
    assert get_log_cursors == [0, 2, 3]

    # 96 KiB lean input_blob manifest fallback when file list is huge!
    huge_manifest = {
        "digest": "sha256:" + "a" * 64,
        "total_bytes": 100_000,
        "file_count": 2000,
        "archive_format": "tar.gz",
        "files": [
            {"path": f"dir/file_{i:04d}.json", "size_bytes": 50, "sha256": "b" * 64}
            for i in range(2000)
        ],
    }
    fitted = fit_input_blob_manifest_for_job_spec(
        {"image": "nlop-train", "command": ["echo", "ok"]},
        huge_manifest,
    )
    assert "files" not in fitted["input_blob"]
    assert fitted["input_blob"]["digest"] == huge_manifest["digest"]
    assert fitted["input_blob"]["file_count"] == 2000
