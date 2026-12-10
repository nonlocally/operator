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
import time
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
    assert_no_secrets_in_env,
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
from nlop.propagator.workflow_runner import WorkflowRunConfig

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

    # Provider token patterns (N1: length- and boundary-accurate) MUST be redacted AND rejected!
    provider_tokens = [
        "hf_" + "A" * 30,
        "ghp_" + "B" * 36,
        "ghs_" + "C" * 36,
        "github_pat_" + "D" * 22,
        "glpat-" + "E" * 20,
        "sk-proj-" + "F" * 20,
        "sk-svcacct-" + "L" * 20,
        "sk-admin-" + "M" * 20,
        "sk-None-" + "N" * 20,
        "sk-ant-api03-" + "G" * 20,
        "sk-" + "H" * 32,
        "sk_live_" + "I" * 16,
        "pk_live_" + "J" * 16,
        "xoxb-1234567890-abcdef",
        "xoxp-9876543210-zyxwvu",
        "xapp-1-A0123456789-abcdef",
        "AKIAIOSFODNN7EXAMPLE",
        "ASIAIOSFODNN7EXAMPLE",
        "AIza" + "K" * 35,
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.sig_0123456789abcdef",
        "nlprop_leaked_token_12345",
        "Bearer supersecretvalue999",
        "-----BEGIN PRIVATE KEY-----MIIEvAIBADANBg==-----END PRIVATE KEY-----",
    ]
    for tok in provider_tokens:
        cleaned = scrub_secrets(f"leaked provider token={tok} in error")
        assert tok not in cleaned, f"Failed to scrub {tok!r}: {cleaned!r}"
        assert "[REDACTED]" in cleaned
        with pytest.raises(PropagatorPolicyError, match="secret"):
            validate_env_mapping({"NORMAL_VAR": tok})

    # Multi-line PEM private key block is scrubbed AND rejected by assert_no_secrets_in_env!
    multiline_pem = "-----BEGIN PRIVATE KEY-----\nMIIEvAIBADANBg==\n-----END PRIVATE KEY-----"
    assert "MIIEvAIBADANBg==" not in scrub_secrets(f"pem:\n{multiline_pem}\nend")
    with pytest.raises(PropagatorPolicyError, match="secret"):
        assert_no_secrets_in_env({"NORMAL_VAR": multiline_pem})

    # N1/F7a negative value probes: benign paths/identifiers MUST NOT be falsely redacted or blocked!
    benign_values = [
        "/data/hf_cache",
        "/data/hf_datasets",
        "hf_transfer",
        "s3://b/ghp_mirror",
        "my-sk-0123456789abcdefghij",
        "sk-learn-style-model-name-is-long",
        "sk-test-run-2024-12-10-abc",
    ]
    for benign in benign_values:
        assert scrub_secrets(f"path={benign}") == f"path={benign}"
        assert validate_env_mapping({"NORMAL_VAR": benign}) == {"NORMAL_VAR": benign}

    # N1/F6 positive key probes: exact and suffixed secret env keys MUST be rejected!
    for secret_key in (
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "HF_HUB_TOKEN",
        "GITHUB_TOKEN",
        "GITLAB_TOKEN",
        "SLACK_TOKEN",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "WANDB_API_KEY",
        "TOKEN",
        "SECRET",
        "PASSWORD",
        "PASSWD",
        "PWD",
        "PASS",
        "API_KEY",
        "AZURE_OPENAI_KEY",
        "OPENAI_KEY",
        "ENCRYPTION_KEY",
        "SIGNING_KEY",
        "PRIVATE_KEY",
        "SECRET_KEY",
        "STRIPE_SECRET_KEY",
        "AWS_SECRET_ACCESS_KEY",
        "MASTER_KEY",
        "MY_SERVICE_API_KEY",
        "DB_PASSWORD",
        "CUSTOM_PRIVATE_KEY",
        "APP_SIGNING_KEY",
        "DATA_ENCRYPTION_KEY",
        "SERVICE_CREDENTIALS",
    ):
        with pytest.raises(PropagatorPolicyError, match="secret-looking"):
            validate_env_mapping({secret_key: "harmless-placeholder"})

    # N1/F6 negative key probes: all 25 benign training/tokenizer/git/path env keys MUST be allowed!
    benign_keys = (
        "PAD_TOKEN_ID",
        "EOS_TOKEN_ID",
        "BOS_TOKEN",
        "EOS_TOKEN",
        "PAD_TOKEN",
        "UNK_TOKEN",
        "SEP_TOKEN",
        "CLS_TOKEN",
        "MASK_TOKEN",
        "MAX_TOKEN_LEN",
        "TOKEN_BUDGET",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN",
        "HF_TOKEN_PATH",
        "GIT_AUTHOR_NAME",
        "GIT_AUTHOR_EMAIL",
        "AUTHZ_MODE",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "PRIVATE_KEY_PATH",
        "TOKENIZERS_PARALLELISM",
        "NCCL_DEBUG",
        "CUDA_LAUNCH_BLOCKING",
        "PYTORCH_CUDA_ALLOC_CONF",
        "HF_HOME",
        "HF_DATASETS_CACHE",
        "WANDB_MODE",
    )
    assert len(benign_keys) == 25
    for ok_key in benign_keys:
        assert validate_env_mapping({ok_key: "non-secret-val"}) == {ok_key: "non-secret-val"}

    # N1 end-to-end allowed_env_keys wiring across PropagatorClient.create_job,
    # WorkflowRunConfig, and PropagatorSessionConfig (while still rejecting secret values!).
    submitted_specs: list[dict[str, Any]] = []

    def ok_job_transport(
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
        stream: bool,
    ) -> HttpResponse:
        if method == "POST" and url.endswith("/v1/jobs"):
            spec = json.loads((body or b"{}").decode("utf-8"))
            submitted_specs.append(spec)
            return _json_resp(201, {"job_id": "job-allow-1", "state": "queued"})
        return _json_resp(404, {})

    allow_client = PropagatorClient(
        "https://prop.example.test",
        api_key="nlprop_allow_test_1234",
        transport=ok_job_transport,
    )
    job_spec_base = {
        "image": "nlop-train",
        "command": ["echo", "hi"],
        "trust_zone": "lab-vetted",
        "backend_kind": "podman-local",
        "data_classification": "mit_low_risk_research",
        "env": {"CUSTOM_MODEL_TOKEN": "non-secret-label"},
    }
    with pytest.raises(PropagatorPolicyError, match="secret-looking"):
        allow_client.create_job(job_spec_base)

    created = allow_client.create_job(
        job_spec_base, allowed_env_keys=frozenset({"CUSTOM_MODEL_TOKEN"})
    )
    assert created["job_id"] == "job-allow-1"
    assert submitted_specs[-1]["env"] == {"CUSTOM_MODEL_TOKEN": "non-secret-label"}

    # Client-level PropagatorConfig.allowed_env_keys also works cleanly.
    cfg_allow = PropagatorConfig(
        base_url="https://prop.example.test",
        api_key="nlprop_allow_test_1234",
        allowed_env_keys=frozenset({"CUSTOM_MODEL_TOKEN"}),
    )
    allow_client2 = PropagatorClient(cfg_allow, transport=ok_job_transport)
    assert allow_client2.create_job(job_spec_base)["job_id"] == "job-allow-1"

    # Even with an allowlisted key, an actual secret VALUE is STILL rejected!
    with pytest.raises(PropagatorPolicyError, match="secret/token value"):
        allow_client.create_job(
            {**job_spec_base, "env": {"CUSTOM_MODEL_TOKEN": "hf_" + "Z" * 32}},
            allowed_env_keys=frozenset({"CUSTOM_MODEL_TOKEN"}),
        )

    # WorkflowRunConfig and PropagatorSessionConfig honor allowed_env_keys too.
    wf_cfg = WorkflowRunConfig(
        workflow_name="sft_lora",
        model="demo/m",
        env={"CUSTOM_MODEL_TOKEN": "non-secret-label"},
        allowed_env_keys=frozenset({"CUSTOM_MODEL_TOKEN"}),
    )
    assert wf_cfg.allowed_env_keys == frozenset({"CUSTOM_MODEL_TOKEN"})
    sess_cfg = PropagatorSessionConfig(
        base_model="demo/m",
        env={"CUSTOM_MODEL_TOKEN": "non-secret-label"},
        allowed_env_keys=frozenset({"CUSTOM_MODEL_TOKEN"}),
    )
    assert sess_cfg.allowed_env_keys == frozenset({"CUSTOM_MODEL_TOKEN"})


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
    assert map_rest_to_rpc("GET", "/v1/models/m1") == ("get_model", {"model_id": "m1"})
    assert map_rest_to_rpc("GET", "/v1/samplers/s1") == ("get_sampler", {"sampler_id": "s1"})
    assert map_rest_to_rpc("POST", "/v1/lease/fence", {"fencing_token": "2"}) == (
        "fence_lease",
        {"fencing_token": "2"},
    )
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
                    "fencing_token": 77,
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
                        "current_fencing_token": "88",
                        "prior_fencing_token": "77",
                        "restored_artifact": "art-12",
                    },
                )
            if rpc_method == "save_weights_for_sampler":
                return _json_resp(
                    409,
                    {
                        "code": "lease_fenced",
                        "message": "lease revoked by coordinator",
                        "lease_id": "lease-abc",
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
        raise_on_409=True,
    )
    assert cfg.ro_cache_paths() == {"models/demo": "/models/models/demo"}

    with PropagatorSessionTransport(cfg, client=client) as transport:
        assert transport.session_id == "sess-99"
        assert transport.lease_id == "lease-abc"
        assert transport.fencing_token == "77"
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
        # B1: Relay mode matches propagator#29 SessionRpcRequest (extra="forbid") + v1_router headers!
        assert hdrs0["X-Nlop-Lease-Id"] == "lease-abc"
        assert hdrs0["X-NLProp-Fencing-Token"] == "77"
        assert "X-Nlop-Fencing-Token" not in hdrs0
        assert "X-NLProp-Lease-Id" not in hdrs0
        assert env0["expected_fencing_token"] == 77
        assert "lease_id" not in env0
        assert "fencing_token" not in env0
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

        # 4. 409 session_epoch_changed surfaces BOTH PR #16 & propagator#29 fields without fencing lease!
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
        assert ep_exc.value.current_fencing_token == "88"
        assert ep_exc.value.prior_fencing_token == "77"
        assert ep_exc.value.restored_artifact == "art-12"
        assert transport.is_fenced is False

        # 5. Exact lease_fenced 409 marks transport fenced; further mutations fail closed (0 net calls).
        with pytest.raises(SessionLeaseFencedError):
            transport.request(
                "POST",
                "/v1/models/m1/save_weights_for_sampler",
                payload=b'{"name": "w1"}',
                headers={"X-Nlop-Idempotency-Key": "sw-1"},
            )
        assert transport.is_fenced is True

        rpc_before_blocked = len(rpc_requests)
        with pytest.raises(SessionLeaseFencedError):
            transport.request(
                "POST",
                "/v1/models/m1/save_state",
                payload=b'{"name": "s1"}',
                headers={"X-Nlop-Idempotency-Key": "save-2"},
            )
        assert len(rpc_requests) == rpc_before_blocked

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
                    "fencing_token": 101,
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
            raise_on_409=True,
        )
        with PropagatorSessionTransport(direct_cfg2) as tr2:
            with pytest.raises(SessionLeaseFencedError):
                tr2.request(
                    "POST",
                    "/v1/models/m1/optim_step",
                    payload=b"{}",
                    headers={"X-Nlop-Idempotency-Key": "direct-opt-1"},
                )
            # F2: Direct mode MUST NEVER permanently self-fence!
            assert tr2.is_fenced is False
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
                    "fencing_token": 999,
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
        raise_on_409=True,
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
        # Read-only health MUST NOT assign or increment X-Nlop-Seq (N5)!
        h_st, h_raw = session.request("GET", "/v1/health")
        assert h_st == 200
        assert json.loads(h_raw.decode("utf-8")) == {"status": 1, "healthy": True, "step": 4}
        assert seen_seqs == ["1"]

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


def test_session_transport_fence_lease_exempt_and_fresh_key():
    """N2/F5: POST /v1/lease/fence works without caller key and mints a fresh key per call."""
    seen_rpcs: list[tuple[dict[str, str], dict[str, Any]]] = []

    def tr(
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
        stream: bool,
    ) -> HttpResponse:
        if method == "POST" and url.endswith("/v1/sessions/sess-f/rpc"):
            env = json.loads((body or b"{}").decode("utf-8"))
            seen_rpcs.append((dict(headers), env))
            return _json_resp(200, {"status": 200, "result": {"fenced": True}})
        return _json_resp(404, {})

    client = PropagatorClient("https://prop.example.test", api_key="nlprop_k_1234", transport=tr)
    cfg = PropagatorSessionConfig(
        base_model="demo/m",
        session_id="sess-f",
        lease_id="lease-f",
        fencing_token="1",
    )
    transport = PropagatorSessionTransport(cfg, client=client, cancel_on_close=False)

    payload = b'{"lease_id": "lease-f", "fencing_token": "2"}'
    st1, raw1 = transport.request("POST", "/v1/lease/fence", payload=payload)
    st2, raw2 = transport.request("POST", "/v1/lease/fence", payload=payload)
    assert st1 == 200 and st2 == 200
    assert json.loads(raw1.decode("utf-8")) == {"fenced": True}
    assert json.loads(raw2.decode("utf-8")) == {"fenced": True}
    assert len(seen_rpcs) == 2
    assert seen_rpcs[0][1]["method"] == "fence_lease"
    assert seen_rpcs[0][1]["idempotency_key"].startswith("fence-")
    assert seen_rpcs[1][1]["idempotency_key"].startswith("fence-")
    # F5: Repeated revokes after un-revoke MUST NOT share a deduplicated key!
    assert seen_rpcs[0][1]["idempotency_key"] != seen_rpcs[1][1]["idempotency_key"]
    assert seen_rpcs[0][1]["request_id"] != seen_rpcs[1][1]["request_id"]
    assert "X-Nlop-Seq" not in seen_rpcs[0][0]

    # Caller-supplied explicit key on fence_lease is still preserved verbatim.
    st3, _ = transport.request(
        "POST",
        "/v1/lease/fence",
        payload=payload,
        headers={"X-Nlop-Idempotency-Key": "explicit-fence-k1"},
    )
    assert st3 == 200
    assert seen_rpcs[2][1]["idempotency_key"] == "explicit-fence-k1"


def test_session_transport_readonly_nonblocking_and_short_timeout_layering():
    """N3/N8: Read-only health/sample finish promptly during a slow blocking mutation + short timeout."""
    mutation_entered = threading.Event()
    release_mutation = threading.Event()
    recorded_calls: list[tuple[str, float, float, str | None]] = []
    rec_lock = threading.Lock()

    def tr(
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
        stream: bool,
    ) -> HttpResponse:
        if method == "POST" and url.endswith("/v1/sessions/sess-conc/rpc"):
            env = json.loads((body or b"{}").decode("utf-8"))
            rpc_m = env["method"]
            with rec_lock:
                recorded_calls.append((rpc_m, env["timeout_s"], timeout, headers.get("X-Nlop-Seq")))
            if rpc_m == "forward_backward" and env["payload"].get("model_id") == "m1":
                mutation_entered.set()
                release_mutation.wait(timeout=5.0)
                return _json_resp(200, {"status": 200, "result": {"loss": 0.5}})
            return _json_resp(200, {"status": 200, "result": {"ok": rpc_m}})
        return _json_resp(404, {})

    client = PropagatorClient("https://prop.example.test", api_key="nlprop_k_1234", transport=tr)
    cfg = PropagatorSessionConfig(
        base_model="demo/m",
        session_id="sess-conc",
        lease_id="lease-c",
        fencing_token="2",
        auto_sequence=True,
        http_timeout_margin_s=15.0,
    )
    transport = PropagatorSessionTransport(cfg, client=client, cancel_on_close=False)

    mut_result: list[tuple[int, bytes]] = []
    mut_errors: list[BaseException] = []

    def _run_slow_mutation() -> None:
        try:
            mut_result.append(
                transport.request(
                    "POST",
                    "/v1/models/m1/forward_backward",
                    payload=b'{"datums": []}',
                    headers={"X-Nlop-Idempotency-Key": "slow-fb-1"},
                    timeout=30.0,
                )
            )
        except BaseException as exc:  # noqa: BLE001
            mut_errors.append(exc)

    worker = threading.Thread(target=_run_slow_mutation, daemon=True)
    worker.start()
    try:
        assert mutation_entered.wait(timeout=2.0), "slow mutation did not enter transport"

        # 1. Read-only health & sample complete immediately while m1 mutation is blocked!
        t0 = time.monotonic()
        h_st, h_raw = transport.request("GET", "/v1/health", timeout=0.5)
        s_st, s_raw = transport.request(
            "POST", "/v1/samplers/s1/sample", payload=b'{"prompt": [1]}', timeout=0.5
        )
        # 2. A mutation on a DIFFERENT model m2 also runs without waiting for m1!
        m2_st, m2_raw = transport.request(
            "POST",
            "/v1/models/m2/optim_step",
            payload=b'{"lr": 0.001}',
            headers={"X-Nlop-Idempotency-Key": "m2-opt-1"},
            timeout=0.5,
        )
        elapsed = time.monotonic() - t0
        assert h_st == 200 and json.loads(h_raw.decode("utf-8")) == {"ok": "health"}
        assert s_st == 200 and json.loads(s_raw.decode("utf-8")) == {"ok": "sample"}
        assert m2_st == 200 and json.loads(m2_raw.decode("utf-8")) == {"ok": "optim_step"}
        assert elapsed < 0.4

        # 3. Another mutation on the SAME model m1 with tiny timeout respects lock timeout!
        with pytest.raises(SessionTransportError) as lock_exc:
            transport.request(
                "POST",
                "/v1/models/m1/optim_step",
                payload=b'{"lr": 0.001}',
                headers={"X-Nlop-Idempotency-Key": "m1-opt-blocked"},
                timeout=0.05,
            )
        assert lock_exc.value.code == "timeout"
        assert lock_exc.value.http_status == 504
    finally:
        release_mutation.set()
        worker.join(timeout=2.0)

    assert not mut_errors
    assert mut_result[0][0] == 200

    # Verify short timeout layering (0.5s caller -> relay 1.0s, HTTP socket 2.0s, NOT 16.0s!)
    by_method = {m: (rt, ht, seq) for m, rt, ht, seq in recorded_calls}
    assert by_method["health"] == (1.0, 2.0, None)
    assert by_method["sample"] == (1.0, 2.0, None)
    assert by_method["optim_step"] == (1.0, 2.0, "1")


def test_session_transport_default_409_return_and_timeout_resync_recovery():
    """N4: Default raise_on_409=False returns (409, body) cleanly + timeout -> get_model -> retry."""
    rpc_log: list[tuple[dict[str, str], dict[str, Any]]] = []
    fb_attempts = 0

    def tr(
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
        stream: bool,
    ) -> HttpResponse:
        nonlocal fb_attempts
        if method == "POST" and url.endswith("/v1/sessions/sess-r/rpc"):
            env = json.loads((body or b"{}").decode("utf-8"))
            rpc_log.append((dict(headers), env))
            m = env["method"]
            if m == "forward_backward":
                fb_attempts += 1
                if fb_attempts == 1:
                    # Simulate ambiguous transport timeout on first attempt!
                    raise PropagatorApiError("gateway read timeout", code="timeout", http_status=504)
                return _json_resp(200, {"status": 200, "result": {"loss": 0.25, "step": 1}})
            if m == "get_model":
                return _json_resp(
                    200,
                    {
                        "status": 200,
                        "result": {"model_id": env["payload"]["model_id"], "next_seq": 1, "session_epoch": 5},
                    },
                )
            if m == "forward":
                return _json_resp(
                    409,
                    {"code": "sequence_out_of_order", "expected_seq": 2, "observed_seq": 4},
                )
            if m == "optim_step":
                return _json_resp(
                    409,
                    {"code": "session_epoch_changed", "current_epoch": 6, "observed_epoch": 5},
                )
            if m == "save_state":
                return _json_resp(
                    409,
                    {"code": "lease_fenced", "message": "stale lease", "lease_id": "lease-r"},
                )
            return _json_resp(200, {"status": 200, "result": {"ok": True}})
        return _json_resp(404, {})

    client = PropagatorClient("https://prop.example.test", api_key="nlprop_k_1234", transport=tr)
    cfg = PropagatorSessionConfig(
        base_model="demo/m",
        session_id="sess-r",
        lease_id="lease-r",
        fencing_token="3",
    )
    assert cfg.raise_on_409 is False  # Default ServiceTransport parity with HTTPServiceTransport!
    transport = PropagatorSessionTransport(cfg, client=client, cancel_on_close=False)

    # 1. Ambiguous timeout on keyed mutation -> resync via GET /v1/models/m1 -> retry with SAME key!
    with pytest.raises(PropagatorApiError) as to_exc:
        transport.request(
            "POST",
            "/v1/models/m1/forward_backward",
            payload=b'{"datums": []}',
            headers={"X-Nlop-Idempotency-Key": "fb-resync-1", "X-Nlop-Seq": "1"},
        )
    assert to_exc.value.code == "timeout"

    gm_st, gm_raw = transport.request("GET", "/v1/models/m1")
    assert gm_st == 200
    gm_doc = json.loads(gm_raw.decode("utf-8"))
    assert gm_doc == {"model_id": "m1", "next_seq": 1, "session_epoch": 5}
    assert rpc_log[-1][1]["method"] == "get_model"

    rt_st, rt_raw = transport.request(
        "POST",
        "/v1/models/m1/forward_backward",
        payload=b'{"datums": []}',
        headers={
            "X-Nlop-Idempotency-Key": "fb-resync-1",
            "X-Nlop-Seq": str(gm_doc["next_seq"]),
            "X-Nlop-Session-Epoch": str(gm_doc["session_epoch"]),
        },
    )
    assert rt_st == 200
    assert json.loads(rt_raw.decode("utf-8")) == {"loss": 0.25, "step": 1}
    assert rpc_log[0][1]["idempotency_key"] == rpc_log[2][1]["idempotency_key"] == "fb-resync-1"
    assert rpc_log[0][1]["request_id"] == rpc_log[2][1]["request_id"] == "fb-resync-1"

    # 2. 409 sequence_out_of_order & session_epoch_changed return (409, body) WITHOUT fencing!
    s_st, s_body = transport.request("POST", "/v1/models/m1/forward", payload=b"{}")
    assert s_st == 409
    assert json.loads(s_body.decode("utf-8"))["code"] == "sequence_out_of_order"
    assert transport.is_fenced is False

    e_st, e_body = transport.request(
        "POST",
        "/v1/models/m1/optim_step",
        payload=b"{}",
        headers={"X-Nlop-Idempotency-Key": "opt-ep-1"},
    )
    assert e_st == 409
    assert json.loads(e_body.decode("utf-8"))["code"] == "session_epoch_changed"
    assert transport.is_fenced is False

    # 3. Exact lease_fenced 409 returns (409, body) AND fences transport (0 net calls thereafter!).
    f_st, f_body = transport.request(
        "POST",
        "/v1/models/m1/save_state",
        payload=b'{"name": "s1"}',
        headers={"X-Nlop-Idempotency-Key": "save-fence-1"},
    )
    assert f_st == 409
    assert json.loads(f_body.decode("utf-8"))["code"] == "lease_fenced"
    assert transport.is_fenced is True

    calls_before = len(rpc_log)
    f2_st, f2_body = transport.request(
        "POST",
        "/v1/models/m1/save_state",
        payload=b'{"name": "s2"}',
        headers={"X-Nlop-Idempotency-Key": "save-fence-2"},
    )
    assert f2_st == 409
    assert json.loads(f2_body.decode("utf-8"))["code"] == "lease_fenced"
    assert len(rpc_log) == calls_before  # ZERO network calls once fenced!


def test_session_transport_per_model_auto_sequence_retry_reuse_and_load_state_reset():
    """N5: auto_sequence is per-model, mutation-only, reuses seq on retry, and resets on load_state."""
    sent: list[tuple[str, str | None, str | None, str]] = []
    fail_once = {"done": False}

    def tr(
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
        stream: bool,
    ) -> HttpResponse:
        if method == "POST" and url.endswith("/v1/sessions/sess-mseq/rpc"):
            env = json.loads((body or b"{}").decode("utf-8"))
            m = env["method"]
            mid = env["payload"].get("model_id")
            sent.append((m, mid, headers.get("X-Nlop-Seq"), env["idempotency_key"]))
            if m == "forward_backward" and mid == "m1" and not fail_once["done"]:
                fail_once["done"] = True
                raise PropagatorApiError("transient timeout", code="timeout", http_status=504)
            return _json_resp(200, {"status": 200, "result": {"ok": True}})
        return _json_resp(404, {})

    client = PropagatorClient("https://prop.example.test", api_key="nlprop_k_1234", transport=tr)
    cfg = PropagatorSessionConfig(
        base_model="demo/m",
        session_id="sess-mseq",
        lease_id="lease-ms",
        fencing_token="4",
        auto_sequence=True,
    )
    transport = PropagatorSessionTransport(cfg, client=client, cancel_on_close=False)

    # Read-only calls NEVER increment or attach X-Nlop-Seq.
    transport.request("GET", "/v1/health")
    transport.request("GET", "/v1/models/m1")
    transport.request("POST", "/v1/models/m1/forward", payload=b"{}")
    transport.request("POST", "/v1/samplers/s1/sample", payload=b'{"prompt": [1]}')
    assert all(seq is None for _, _, seq, _ in sent)

    # m1 mutation 1 fails with timeout -> gets seq=1.
    with pytest.raises(PropagatorApiError):
        transport.request(
            "POST",
            "/v1/models/m1/forward_backward",
            payload=b"{}",
            headers={"X-Nlop-Idempotency-Key": "m1-k1"},
        )
    # Retry with SAME key reuses seq=1!
    transport.request(
        "POST",
        "/v1/models/m1/forward_backward",
        payload=b"{}",
        headers={"X-Nlop-Idempotency-Key": "m1-k1"},
    )
    # m1 mutation 2 gets seq=2; m2 mutation 1 gets independent seq=1!
    transport.request(
        "POST",
        "/v1/models/m1/optim_step",
        payload=b"{}",
        headers={"X-Nlop-Idempotency-Key": "m1-k2"},
    )
    transport.request(
        "POST",
        "/v1/models/m2/forward_backward",
        payload=b"{}",
        headers={"X-Nlop-Idempotency-Key": "m2-k1"},
    )
    # load_state on m1 sends seq=3 and resets m1's seq counter (without affecting m2!).
    transport.request(
        "POST",
        "/v1/models/m1/load_state",
        payload=b'{"path": "ckpt-1"}',
        headers={"X-Nlop-Idempotency-Key": "m1-load"},
    )
    transport.request(
        "POST",
        "/v1/models/m1/forward_backward",
        payload=b"{}",
        headers={"X-Nlop-Idempotency-Key": "m1-post-load"},
    )
    transport.request(
        "POST",
        "/v1/models/m2/optim_step",
        payload=b"{}",
        headers={"X-Nlop-Idempotency-Key": "m2-k2"},
    )

    mut_trace = [(m, mid, seq, k) for m, mid, seq, k in sent if seq is not None]
    assert mut_trace == [
        ("forward_backward", "m1", "1", "m1-k1"),
        ("forward_backward", "m1", "1", "m1-k1"),
        ("optim_step", "m1", "2", "m1-k2"),
        ("forward_backward", "m2", "1", "m2-k1"),
        ("load_state", "m1", "3", "m1-load"),
        ("forward_backward", "m1", "1", "m1-post-load"),
        ("optim_step", "m2", "2", "m2-k2"),
    ]


def test_sse_reconnect_counter_reset_on_progress_and_open_cancel_retry():
    """N6/N7: SSE reconnect count resets after chunk progress; open() preserves ownership on cancel fail."""
    sse_attempt = 0

    def sse_prog_tr(
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
        stream: bool,
    ) -> HttpResponse:
        nonlocal sse_attempt
        if "/v1/jobs/job-long/logs" in url and stream:
            sse_attempt += 1
            if sse_attempt <= 4:
                return HttpResponse(
                    status=200,
                    headers={},
                    lines=[
                        f"id: {sse_attempt - 1}",
                        "event: log",
                        f'data: {{"seq": {sse_attempt - 1}, "text": "chunk-{sse_attempt}"}}',
                        "",
                    ],
                )
            return HttpResponse(
                status=200,
                headers={},
                lines=["event: done", 'data: {"state": "succeeded"}', ""],
            )
        if method == "GET" and url.endswith("/v1/jobs/job-long"):
            return _json_resp(200, {"job_id": "job-long", "state": "running"})
        return _json_resp(404, {})

    # max_sse_reconnects=2 would fail after 4 drops UNLESS progress resets the counter!
    client = PropagatorClient(
        "https://prop.example.test",
        api_key="nlprop_k_1234",
        max_sse_reconnects=2,
        sse_reconnect_delay_s=0.0,
        transport=sse_prog_tr,
    )
    chunks = list(client.stream_logs("job-long"))
    assert [c["text"] for c in chunks] == ["chunk-1", "chunk-2", "chunk-3", "chunk-4"]

    # N6b: Terminal log pagination hitting safety cap raises PropagatorApiError instead of truncating!
    def endless_pages_tr(
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
        stream: bool,
    ) -> HttpResponse:
        if "/v1/jobs/job-cap/logs" in url and stream:
            return HttpResponse(status=200, headers={}, lines=[])
        if method == "GET" and url.endswith("/v1/jobs/job-cap"):
            return _json_resp(200, {"job_id": "job-cap", "state": "succeeded"})
        if "/v1/jobs/job-cap/logs" in url and not stream:
            after = int(url.split("after_seq=")[1].split("&")[0])
            return _json_resp(
                200,
                {"chunks": [{"seq": after, "text": f"line-{after}"}], "next_seq": after + 1},
            )
        return _json_resp(404, {})

    cap_client = PropagatorClient(
        "https://prop.example.test",
        api_key="nlprop_k_1234",
        sse_reconnect_delay_s=0.0,
        transport=endless_pages_tr,
    )
    with pytest.raises(PropagatorApiError) as cap_exc:
        list(cap_client.stream_logs("job-cap"))
    assert cap_exc.value.code == "log_pagination_truncated"

    # N7: If open() cancel fails with 503, _owns_session remains True so close() retries cancel!
    cancel_attempts = 0

    def fail_then_ok_cancel_tr(method: str, url: str, *_a: Any) -> HttpResponse:
        nonlocal cancel_attempts
        if method == "POST" and url.endswith("/v1/sessions"):
            return _json_resp(201, {"session_id": "sess-retry-cancel"})
        if method == "GET" and url.endswith("/v1/sessions/sess-retry-cancel"):
            return _json_resp(500, {"error": "wait failed"})
        if method == "POST" and url.endswith("/v1/sessions/sess-retry-cancel/cancel"):
            cancel_attempts += 1
            if cancel_attempts == 1:
                return _json_resp(503, {"error": "transient cancel outage"})
            return _json_resp(200, {"state": "cancelled"})
        return _json_resp(404, {})

    c2 = PropagatorClient(
        "https://prop.example.test", api_key="nlprop_k_1234", transport=fail_then_ok_cancel_tr
    )
    tr = PropagatorSessionTransport(
        PropagatorSessionConfig(base_model="demo/m", poll_interval_s=0.001),
        client=c2,
    )
    with pytest.raises(PropagatorApiError):
        tr.open()
    assert cancel_attempts == 1
    assert tr.close_error is not None
    # Follow-up close() MUST retry cancellation because _owns_session was preserved!
    tr.close()
    assert cancel_attempts == 2
    assert tr.close_error is None


def test_direct_mode_no_synthetic_fencing_headers_and_relay_lease_rotation_and_epochs():
    """F1/F2: Direct mode sends zero synthetic X-Nlop-Fencing-Token; update_lease unblocks relay."""
    captured_direct: list[tuple[str, dict[str, str]]] = []

    class _DirectEchoHandler(BaseHTTPRequestHandler):
        def log_message(self, *_a: Any) -> None:
            return

        def do_POST(self) -> None:  # noqa: N802
            cl = int(self.headers.get("Content-Length", "0"))
            if cl:
                self.rfile.read(cl)
            captured_direct.append((self.path, {k.lower(): v for k, v in self.headers.items()}))
            body = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _DirectEchoHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        port = srv.server_address[1]
        direct_cfg = PropagatorSessionConfig(
            base_model="local/m",
            direct_url=f"http://127.0.0.1:{port}",
        )
        with PropagatorSessionTransport(direct_cfg) as direct_tr:
            assert direct_tr.lease_id is None
            assert direct_tr.fencing_token is None
            for idx, route in enumerate(
                ("/v1/models", "/v1/models/m1/forward_backward", "/v1/models/m1/optim_step")
            ):
                st, _ = direct_tr.request(
                    "POST",
                    route,
                    payload=b"{}",
                    headers={"X-Nlop-Idempotency-Key": f"dir-k-{idx}"},
                )
                assert st == 200
        assert len(captured_direct) == 3
        for route, hdrs in captured_direct:
            assert "x-nlop-fencing-token" not in hdrs, f"Unexpected fencing token on {route}"
            assert "x-nlop-lease-id" not in hdrs, f"Unexpected lease id on {route}"
    finally:
        srv.shutdown()
        srv.server_close()

    # F1 + F2 on relay mode: lease_epoch parsed, caller X-Nlop-* preserved, unattributed 409 does
    # NOT fence transport, attributed 409 DOES fence, and update_lease(new_l, new_tok) unblocks!
    relay_calls: list[tuple[dict[str, str], dict[str, Any]]] = []

    def relay_tr(
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
        stream: bool,
    ) -> HttpResponse:
        if method == "POST" and url.endswith("/v1/sessions"):
            return _json_resp(201, {"session_id": "sess-rot"})
        if method == "GET" and url.endswith("/v1/sessions/sess-rot"):
            return _json_resp(
                200,
                {
                    "session_id": "sess-rot",
                    "state": "running",
                    "active_lease_id": "lease-v1",
                    "fencing_token": 101,
                    "lease_epoch": 11,
                },
            )
        if method == "POST" and url.endswith("/v1/sessions/sess-rot/rpc"):
            env = json.loads((body or b"{}").decode("utf-8"))
            relay_calls.append((dict(headers), env))
            if env["method"] == "save_state" and env["payload"].get("name") == "inner-unattributed":
                # Inner service 409 with different/absent lease_id & no fence header -> no self-fence!
                return _json_resp(
                    409, {"code": "lease_fenced", "details": {"lease_id": "other-svc-lease"}}
                )
            if env["method"] == "save_state" and headers.get("X-Nlop-Lease-Id") == "lease-v1":
                return _json_resp(
                    409,
                    {"code": "lease_fenced", "lease_id": "lease-v1"},
                    headers={"X-Nlop-Lease-Fenced": "true"},
                )
            return _json_resp(200, {"status": 200, "result": {"saved": True}})
        if method == "POST" and url.endswith("/v1/sessions/sess-rot/cancel"):
            return _json_resp(200, {"state": "cancelled"})
        return _json_resp(404, {})

    c = PropagatorClient("https://prop.example.test", api_key="nlprop_k_1234", transport=relay_tr)
    with PropagatorSessionTransport(
        PropagatorSessionConfig(base_model="demo/m", poll_interval_s=0.001),
        client=c,
    ) as tr:
        assert tr.lease_epoch == 11
        assert tr.session_epoch == 11

        # B1: Conflicting caller lease/fencing headers are STRIPPED in relay mode so Propagator's
        # X-Nlop-Lease-Id + X-NLProp-Fencing-Token + body expected_fencing_token always agree!
        st_ok, _ = tr.request(
            "POST",
            "/v1/models/m1/optim_step",
            payload=b"{}",
            headers={
                "X-Nlop-Idempotency-Key": "caller-k1",
                "X-Nlop-Lease-Id": "svc-lease-7",
                "X-Nlop-Fencing-Token": "42",
                "X-NLProp-Lease-Id": "spoof-lease",
                "X-NLProp-Fencing-Token": "999",
            },
        )
        assert st_ok == 200
        h0, e0 = relay_calls[-1]
        assert h0["X-Nlop-Lease-Id"] == "lease-v1"
        assert h0["X-NLProp-Fencing-Token"] == "101"
        assert "X-Nlop-Fencing-Token" not in h0
        assert "X-NLProp-Lease-Id" not in h0
        assert e0["expected_fencing_token"] == 101
        assert "lease_id" not in e0
        assert "fencing_token" not in e0

        # Unattributed inner 409 does NOT fence Propagator transport!
        st_inner, _ = tr.request(
            "POST",
            "/v1/models/m1/save_state",
            payload=b'{"name": "inner-unattributed"}',
            headers={"X-Nlop-Idempotency-Key": "k-inner"},
        )
        assert st_inner == 409
        assert tr.is_fenced is False

        # Relay-attributed lease_fenced 409 fences lease-v1...
        st_fenced, _ = tr.request(
            "POST",
            "/v1/models/m1/save_state",
            payload=b'{"name": "real"}',
            headers={"X-Nlop-Idempotency-Key": "k-fence-1"},
        )
        assert st_fenced == 409
        assert tr.is_fenced is True

        # ...blocking another mutation on lease-v1 with 0 network calls...
        before_cnt = len(relay_calls)
        st_blk, _ = tr.request(
            "POST",
            "/v1/models/m1/save_state",
            payload=b'{"name": "blocked"}',
            headers={"X-Nlop-Idempotency-Key": "k-fence-2"},
        )
        assert st_blk == 409
        assert len(relay_calls) == before_cnt

        # ...and update_lease(new_lease, new_token) clears fencing and allows the next mutation!
        tr.update_lease("lease-v2", 102, lease_epoch=12)
        assert tr.is_fenced is False
        assert tr.lease_epoch == 12
        assert tr.fencing_token == "102"
        st_after, raw_after = tr.request(
            "POST",
            "/v1/models/m1/save_state",
            payload=b'{"name": "after-rotation"}',
            headers={"X-Nlop-Idempotency-Key": "k-after-rot"},
        )
        assert st_after == 200
        assert json.loads(raw_after.decode("utf-8")) == {"saved": True}
        assert relay_calls[-1][0]["X-Nlop-Lease-Id"] == "lease-v2"
        assert relay_calls[-1][0]["X-NLProp-Fencing-Token"] == "102"
        assert relay_calls[-1][1]["expected_fencing_token"] == 102
        assert "lease_id" not in relay_calls[-1][1]
        assert "fencing_token" not in relay_calls[-1][1]


def test_auto_sequence_non_sequenced_methods_400_rollback_resync_and_relay_sequence_gap():
    """F3/F4/F7b: create_model/create_sampler/close_model don't consume seq; 400 rolls back;
    expected_seq resyncs; relay_sequence_gap parsed cleanly; lock wait deducts from wire budget."""
    seen: list[tuple[str, str | None, str, float]] = []
    fb_count = 0

    def tr(
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
        stream: bool,
    ) -> HttpResponse:
        nonlocal fb_count
        if method == "POST" and url.endswith("/v1/sessions/sess-f3/rpc"):
            env = json.loads((body or b"{}").decode("utf-8"))
            m = env["method"]
            seen.append((m, headers.get("X-Nlop-Seq"), env["idempotency_key"], env["timeout_s"]))
            if m == "forward_backward":
                fb_count += 1
                if fb_count == 1:
                    return _json_resp(400, {"error": "bad_datum"})
                if fb_count == 2:
                    return _json_resp(422, {"error": "validation_error"})
                return _json_resp(200, {"status": 200, "result": {"ok": True}})
            if m == "optim_step" and env["idempotency_key"] == "k-ooo":
                return _json_resp(
                    409,
                    {"code": "sequence_out_of_order", "expected_seq": 7, "observed_seq": 2},
                )
            if m == "forward":
                return _json_resp(
                    409,
                    {"code": "relay_sequence_gap", "message": "relay saw gap"},
                )
            return _json_resp(200, {"status": 200, "result": {"ok": True}})
        return _json_resp(404, {})

    client = PropagatorClient("https://prop.example.test", api_key="nlprop_k_1234", transport=tr)
    cfg = PropagatorSessionConfig(
        base_model="demo/m",
        session_id="sess-f3",
        lease_id="lease-f3",
        fencing_token="5",
        auto_sequence=True,
    )
    transport = PropagatorSessionTransport(cfg, client=client, cancel_on_close=False)

    # F3: create_model, create_sampler (even with model_id in body!), and close_model MUST NOT consume seq!
    transport.request(
        "POST",
        "/v1/models",
        payload=b'{"model_id": "m1", "base_model": "demo/m"}',
        headers={"X-Nlop-Idempotency-Key": "k-cm"},
    )
    transport.request(
        "POST",
        "/v1/samplers",
        payload=b'{"model_id": "m1"}',
        headers={"X-Nlop-Idempotency-Key": "k-cs"},
    )
    transport.request(
        "DELETE",
        "/v1/models/m-old",
        headers={"X-Nlop-Idempotency-Key": "k-close"},
    )
    assert [(m, seq) for m, seq, _, _ in seen] == [
        ("create_model", None),
        ("create_sampler", None),
        ("close_model", None),
    ]

    # F4: 400 and 422 definite 4xx roll back seq=1 so the next valid mutation ALSO gets seq=1!
    st400, _ = transport.request(
        "POST",
        "/v1/models/m1/forward_backward",
        payload=b'{"datums": []}',
        headers={"X-Nlop-Idempotency-Key": "k-bad-400"},
    )
    assert st400 == 400
    st422, _ = transport.request(
        "POST",
        "/v1/models/m1/forward_backward",
        payload=b'{"datums": []}',
        headers={"X-Nlop-Idempotency-Key": "k-bad-422"},
    )
    assert st422 == 422
    st200, _ = transport.request(
        "POST",
        "/v1/models/m1/forward_backward",
        payload=b'{"datums": []}',
        headers={"X-Nlop-Idempotency-Key": "k-good-1"},
    )
    assert st200 == 200

    # F4: 409 sequence_out_of_order with expected_seq=7 resyncs local cursor -> next call sends 7!
    st409, _ = transport.request(
        "POST",
        "/v1/models/m1/optim_step",
        payload=b"{}",
        headers={"X-Nlop-Idempotency-Key": "k-ooo"},
    )
    assert st409 == 409
    st_resynced, _ = transport.request(
        "POST",
        "/v1/models/m1/optim_step",
        payload=b"{}",
        headers={"X-Nlop-Idempotency-Key": "k-after-ooo"},
    )
    assert st_resynced == 200

    seq_trace = [(m, seq, k) for m, seq, k, _ in seen if seq is not None]
    assert seq_trace == [
        ("forward_backward", "1", "k-bad-400"),
        ("forward_backward", "1", "k-bad-422"),
        ("forward_backward", "1", "k-good-1"),
        ("optim_step", "2", "k-ooo"),
        ("optim_step", "7", "k-after-ooo"),
    ]

    # F4: propagator#29 relay_sequence_gap parsed cleanly as SessionSequenceError(is_relay_gap=True)!
    tr_raise = PropagatorSessionTransport(
        PropagatorSessionConfig(
            base_model="demo/m",
            session_id="sess-f3",
            lease_id="lease-f3",
            fencing_token="5",
            raise_on_409=True,
        ),
        client=client,
        cancel_on_close=False,
    )
    with pytest.raises(SessionSequenceError) as gap_exc:
        tr_raise.request("POST", "/v1/models/m1/forward", payload=b"{}")
    assert gap_exc.value.code == "relay_sequence_gap"
    assert gap_exc.value.is_relay_gap is True
    assert tr_raise.last_conflict_code == "relay_sequence_gap"

    # F7b: Single monotonic deadline across per-model lock wait + wire send!
    entered = threading.Event()
    release = threading.Event()
    direct_timeouts: list[float] = []

    def slow_tr(
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
        stream: bool,
    ) -> HttpResponse:
        env = json.loads((body or b"{}").decode("utf-8"))
        if env["idempotency_key"] == "hold-1":
            entered.set()
            release.wait(timeout=2.0)
        else:
            direct_timeouts.append(env["timeout_s"])
        return _json_resp(200, {"status": 200, "result": {"ok": True}})

    c_slow = PropagatorClient("https://prop.example.test", api_key="nlprop_k_1234", transport=slow_tr)
    tr_slow = PropagatorSessionTransport(cfg, client=c_slow, cancel_on_close=False)

    holder = threading.Thread(
        target=lambda: tr_slow.request(
            "POST",
            "/v1/models/m9/forward_backward",
            payload=b"{}",
            headers={"X-Nlop-Idempotency-Key": "hold-1"},
            timeout=5.0,
        ),
        daemon=True,
    )
    holder.start()
    try:
        assert entered.wait(timeout=2.0)

        def _release_soon() -> None:
            time.sleep(0.15)
            release.set()

        threading.Thread(target=_release_soon, daemon=True).start()
        # Caller gives 2.0s total budget; ~0.15s spent waiting for lock -> wire gets < 1.95s!
        st_w, _ = tr_slow.request(
            "POST",
            "/v1/models/m9/optim_step",
            payload=b"{}",
            headers={"X-Nlop-Idempotency-Key": "wait-2"},
            timeout=2.0,
        )
        assert st_w == 200
        assert len(direct_timeouts) == 1
        assert direct_timeouts[0] < 1.92
    finally:
        release.set()
        holder.join(timeout=2.0)


def _assert_valid_propagator_session_rpc_body(body: dict[str, Any]) -> None:
    """Strict pure-stdlib validator matching propagator#29 SessionRpcRequest (extra='forbid')."""
    allowed_fields = {
        "method",
        "payload",
        "request_id",
        "idempotency_key",
        "expected_fencing_token",
        "session_epoch",
        "seq",
        "blob_refs",
        "timeout_s",
    }
    extra = set(body) - allowed_fields
    assert not extra, f"Forbidden extra SessionRpcRequest fields emitted: {sorted(extra)}"
    for req_key in ("method", "payload", "request_id", "idempotency_key"):
        assert req_key in body, f"Missing required field {req_key!r}"
    assert isinstance(body["method"], str) and body["method"].strip()
    assert isinstance(body["payload"], dict)
    assert isinstance(body["request_id"], str) and body["request_id"].strip()
    assert isinstance(body["idempotency_key"], str) and body["idempotency_key"].strip()
    for int_field in ("expected_fencing_token", "session_epoch", "seq"):
        if int_field in body:
            val = body[int_field]
            assert type(val) is int, f"{int_field} must be strict int, got {type(val).__name__}"
            assert 1 <= val <= 2_147_483_647, f"{int_field} out of int32 bounds: {val}"
    if "timeout_s" in body:
        tval = body["timeout_s"]
        assert isinstance(tval, (int, float)) and not isinstance(tval, bool)
        assert 1.0 <= float(tval) <= 600.0, f"timeout_s out of [1.0, 600.0]: {tval}"
    if "blob_refs" in body:
        assert isinstance(body["blob_refs"], dict)
        for ref_uri in body["blob_refs"].values():
            assert isinstance(ref_uri, str) and ref_uri.startswith("blob://sha256:")
            assert len(ref_uri) == len("blob://sha256:") + 64

    # Also validate directly against propagator.domain.models.SessionRpcRequest when importable.
    try:
        from propagator.domain.models import SessionRpcRequest  # type: ignore[import-not-found]
    except ImportError:
        return
    SessionRpcRequest.model_validate(body)


def test_relay_rpc_request_matches_propagator_session_rpc_schema():
    """B1 contract test: every relay request body conforms to propagator#29 9-field schema."""
    emitted_bodies: list[dict[str, Any]] = []
    emitted_headers: list[dict[str, str]] = []

    def capture_tr(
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
            return HttpResponse(status=200, headers={}, body=b"")
        if method == "POST" and url.endswith("/v1/sessions/sess-schema/rpc"):
            parsed = json.loads((body or b"{}").decode("utf-8"))
            emitted_bodies.append(parsed)
            emitted_headers.append(dict(headers))
            return _json_resp(200, {"status": 200, "result": {"ok": True}})
        return _json_resp(404, {})

    client = PropagatorClient(
        "https://prop.example.test", api_key="nlprop_schema_1234", transport=capture_tr
    )
    cfg = PropagatorSessionConfig(
        base_model="demo/m",
        session_id="sess-schema",
        lease_id="lease-schema",
        fencing_token=17,
        blob_spill_threshold_bytes=280,
        auto_sequence=True,
    )
    transport = PropagatorSessionTransport(cfg, client=client, cancel_on_close=False)

    # Exercise reads, mutations, blob_refs spill, fence_lease, get_sampler, save/load, timeouts.
    transport.request("GET", "/v1/health", timeout=0.2)
    transport.request("GET", "/v1/capabilities", timeout=9999.0)
    transport.request("GET", "/v1/models/m1")
    transport.request("GET", "/v1/samplers/s1")
    transport.request("GET", "/v1/checkpoints")
    transport.request("GET", "/v1/checkpoints/ckpt-1")
    transport.request("POST", "/v1/models/m1/forward", payload=b'{"datums": []}')
    transport.request("POST", "/v1/samplers/s1/sample", payload=b'{"prompt": [1]}')
    transport.request("POST", "/v1/samplers/s1/compute_logprobs", payload=b'{"prompt": [1]}')
    transport.request("POST", "/v1/lease/fence", payload=b'{"revoke": true}')
    transport.request(
        "POST",
        "/v1/models",
        payload=b'{"base_model": "demo/m"}',
        headers={"X-Nlop-Idempotency-Key": "k-cm"},
    )
    transport.request(
        "POST",
        "/v1/models/m1/forward_backward",
        payload=json.dumps({"datums": [{"text": "A" * 400}]}).encode("utf-8"),
        headers={"X-Nlop-Idempotency-Key": "k-fb", "X-Nlop-Session-Epoch": "3"},
    )
    transport.request(
        "POST",
        "/v1/models/m1/optim_step",
        payload=b'{"lr": 0.001}',
        headers={"X-Nlop-Idempotency-Key": "k-opt", "X-Nlop-Session-Epoch": "3"},
    )
    transport.request(
        "POST",
        "/v1/models/m1/save_state",
        payload=b'{"name": "s1"}',
        headers={"X-Nlop-Idempotency-Key": "k-save"},
    )
    transport.request(
        "POST",
        "/v1/models/m1/load_state",
        payload=b'{"path": "s1"}',
        headers={"X-Nlop-Idempotency-Key": "k-load"},
    )
    transport.request(
        "POST",
        "/v1/models/m1/save_weights_for_sampler",
        payload=b'{"name": "w1"}',
        headers={"X-Nlop-Idempotency-Key": "k-sw"},
    )
    transport.request(
        "POST",
        "/v1/samplers",
        payload=b'{"model_id": "m1"}',
        headers={"X-Nlop-Idempotency-Key": "k-cs"},
    )
    transport.request(
        "DELETE",
        "/v1/samplers/s1",
        headers={"X-Nlop-Idempotency-Key": "k-ds"},
    )
    transport.request(
        "DELETE",
        "/v1/models/m1",
        headers={"X-Nlop-Idempotency-Key": "k-dm"},
    )
    # Direct PropagatorClient.session_rpc without lease_id/fencing_token & out-of-range timeout clamp.
    client.session_rpc(
        "sess-schema",
        rpc_method="health",
        payload={},
        request_id="req-bare",
        idempotency_key="idem-bare",
        timeout_s=0.1,
    )
    client.session_rpc(
        "sess-schema",
        rpc_method="health",
        payload={},
        request_id="req-hi",
        idempotency_key="idem-hi",
        timeout_s=5000.0,
    )

    assert len(emitted_bodies) == 21
    for body_doc in emitted_bodies:
        _assert_valid_propagator_session_rpc_body(body_doc)
    assert emitted_bodies[-2]["timeout_s"] == 1.0
    assert emitted_bodies[-1]["timeout_s"] == 600.0
    assert any("blob_refs" in b and "seq" in b and "session_epoch" in b for b in emitted_bodies)

    # Non-numeric / bool / out-of-range fencing tokens MUST raise ValueError locally!
    for bad_token in ("not-an-int", "fence-xyz", "", 0, -1, True, False, 2_147_483_648):
        with pytest.raises(ValueError, match="fencing_token"):
            PropagatorSessionConfig(
                base_model="demo/m",
                session_id="sess-bad",
                lease_id="lease-bad",
                fencing_token=bad_token,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="fencing_token"):
            transport.update_lease("lease-new", bad_token)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="expected_fencing_token"):
            client.session_rpc(
                "sess-schema",
                rpc_method="health",
                request_id="r1",
                idempotency_key="k1",
                fencing_token=bad_token,  # type: ignore[arg-type]
            )


def test_strict_propagator_relay_forbid_extra_and_conflicting_caller_headers():
    """B1 strict relay test: extra='forbid' (422), header cross-check (400), conflicting caller
    headers stripped, create_model->forward_backward->optim_step + 504 exact-once retry."""
    active_lease = "prop-lease-77"
    active_token = 42
    applied_steps = 0
    idem_cache: dict[str, dict[str, Any]] = {}
    opt_attempts = 0
    allowed_body_keys = {
        "method",
        "payload",
        "request_id",
        "idempotency_key",
        "expected_fencing_token",
        "session_epoch",
        "seq",
        "blob_refs",
        "timeout_s",
    }

    def strict_relay_tr(
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
        stream: bool,
    ) -> HttpResponse:
        nonlocal applied_steps, opt_attempts
        if not (method == "POST" and url.endswith("/v1/sessions/sess-strict/rpc")):
            return _json_resp(404, {"error": "not_found"})

        parsed = json.loads((body or b"{}").decode("utf-8"))
        # 1. Enforce Pydantic extra="forbid" -> 422 on ANY unknown field!
        extra_keys = set(parsed) - allowed_body_keys
        if extra_keys:
            return _json_resp(422, {"error": "validation_error", "extra_fields": sorted(extra_keys)})
        # 2. Enforce int32 bounds & timeout_s in [1.0, 600.0].
        eft = parsed.get("expected_fencing_token")
        if type(eft) is not int or not (1 <= eft <= 2_147_483_647):
            return _json_resp(422, {"error": "invalid_expected_fencing_token"})
        if "timeout_s" in parsed and not (1.0 <= float(parsed["timeout_s"]) <= 600.0):
            return _json_resp(422, {"error": "invalid_timeout_s"})

        # 3. Enforce propagator#29 v1_router.py:729-775 header cross-check!
        h_lower = {k.lower(): v for k, v in headers.items()}
        hdr_lease = h_lower.get("x-nlop-lease-id")
        hdr_nlprop_tok = h_lower.get("x-nlprop-fencing-token")
        hdr_nlop_tok = h_lower.get("x-nlop-fencing-token")
        if hdr_nlop_tok is not None and hdr_nlprop_tok is not None and hdr_nlop_tok != hdr_nlprop_tok:
            return _json_resp(400, {"error": "fencing headers disagree"})
        if hdr_nlprop_tok != str(eft):
            return _json_resp(400, {"error": "fencing header disagrees with expected_fencing_token"})
        if hdr_lease != active_lease or eft != active_token:
            return _json_resp(
                409,
                {"code": "lease_fenced", "lease_id": active_lease},
                headers={"X-Nlop-Lease-Fenced": "true"},
            )

        idem_key = parsed["idempotency_key"]
        rpc_m = parsed["method"]
        if idem_key in idem_cache:
            return _json_resp(200, {"status": 200, "result": idem_cache[idem_key]})

        if rpc_m == "create_model":
            res = {"model_id": "m-strict-1", "session_epoch": 1}
            idem_cache[idem_key] = res
            return _json_resp(200, {"status": 200, "result": res})
        if rpc_m == "forward_backward":
            res = {"loss": 0.75, "seq": parsed.get("seq")}
            idem_cache[idem_key] = res
            return _json_resp(200, {"status": 200, "result": res})
        if rpc_m == "optim_step":
            opt_attempts += 1
            applied_steps += 1
            res = {"step": applied_steps, "seq": parsed.get("seq")}
            idem_cache[idem_key] = res
            if opt_attempts == 1:
                # Commit succeeded on server, but relay drops response with 504!
                return _json_resp(504, {"error": "gateway_timeout"})
            return _json_resp(200, {"status": 200, "result": res})
        return _json_resp(200, {"status": 200, "result": {"ok": True}})

    client = PropagatorClient(
        "https://prop.example.test", api_key="nlprop_strict_1234", transport=strict_relay_tr
    )
    cfg = PropagatorSessionConfig(
        base_model="demo/m",
        session_id="sess-strict",
        lease_id=active_lease,
        fencing_token=active_token,
        auto_sequence=True,
    )
    transport = PropagatorSessionTransport(cfg, client=client, cancel_on_close=False)

    # Caller passes deliberately conflicting local lease/fencing headers on every call!
    conflicting = {
        "X-Nlop-Lease-Id": "caller-local-lease-WRONG",
        "X-Nlop-Fencing-Token": "99999",
        "X-NLProp-Lease-Id": "caller-spoof-lease",
        "X-NLProp-Fencing-Token": "88888",
    }

    st_cm, raw_cm = transport.request(
        "POST",
        "/v1/models",
        payload=b'{"base_model": "demo/m"}',
        headers={**conflicting, "X-Nlop-Idempotency-Key": "k-cm-1"},
    )
    assert st_cm == 200
    assert json.loads(raw_cm.decode("utf-8"))["model_id"] == "m-strict-1"

    st_fb, raw_fb = transport.request(
        "POST",
        "/v1/models/m-strict-1/forward_backward",
        payload=b'{"datums": []}',
        headers={**conflicting, "X-Nlop-Idempotency-Key": "k-fb-1"},
    )
    assert st_fb == 200
    assert json.loads(raw_fb.decode("utf-8")) == {"loss": 0.75, "seq": 1}

    # First optim_step gets 504 after server commit -> auto_sequence retains seq=2 for same key!
    st_opt1, _ = transport.request(
        "POST",
        "/v1/models/m-strict-1/optim_step",
        payload=b'{"lr": 0.001}',
        headers={**conflicting, "X-Nlop-Idempotency-Key": "k-opt-1"},
    )
    assert st_opt1 == 504
    assert applied_steps == 1

    # Exact retry with same idempotency_key reuses seq=2 and applies EXACTLY ONCE!
    st_opt2, raw_opt2 = transport.request(
        "POST",
        "/v1/models/m-strict-1/optim_step",
        payload=b'{"lr": 0.001}',
        headers={**conflicting, "X-Nlop-Idempotency-Key": "k-opt-1"},
    )
    assert st_opt2 == 200
    assert json.loads(raw_opt2.decode("utf-8")) == {"step": 1, "seq": 2}
    assert applied_steps == 1
