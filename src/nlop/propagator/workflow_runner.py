"""Submit and monitor ``nlop.workflows`` training jobs on Propagator with verified adapter pull."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nlop.propagator.client import (
    PropagatorClient,
    PropagatorPolicyError,
    fit_input_blob_manifest_for_job_spec,
    pack_directory_tar_gz,
    ro_cache_mount_path,
    unpack_tar_gz_safe,
    validate_data_classification,
    validate_env_mapping,
    validate_relative_posix_path,
)
from nlop.propagator.mux_handoff import verify_adapter_directory
from nlop.workflows import workflow as get_workflow

TRAINING_WORKFLOW_KINDS: frozenset[str] = frozenset({"sft", "rl"})
DISTRIBUTED_WORKFLOWS: frozenset[str] = frozenset({"node_sft_rft", "node_online_grpo"})


@dataclass(frozen=True)
class WorkflowRunConfig:
    """Validated specification for running an ``nlop.workflows`` training job on Propagator."""

    workflow_name: str
    model: str = ""
    model_ro_cache: str | None = None
    data_dir: Path | str | None = None
    output_dir: Path | str | None = None
    image: str = "nlop-train"
    backend_kind: str = "podman-local"
    trust_zone: str = "lab-vetted"
    data_classification: str = "mit_low_risk_research"
    queue_class: str = "batch"
    gpu_count: int | None = None
    gpu_model: str | None = None
    cpu_cores: int = 8
    memory_gib: int = 64
    shm_size_gib: int = 16
    disk_gib: int = 100
    walltime_s: int = 7200
    required_ro_caches: tuple[str, ...] = ()
    reservation_id: str | None = None
    extra_args: tuple[str, ...] = ()
    include_default_train_args: bool = True
    env: Mapping[str, str] = field(default_factory=dict)
    allowed_env_keys: frozenset[str] = field(default_factory=frozenset)
    idempotency_key: str | None = None
    max_attempts: int = 1
    output_globs: tuple[str, ...] = ("**/*",)
    verify_adapter: bool = True
    model_family: str | None = None
    allow_restricted: bool = False
    allow_overwrite: bool = False

    def __post_init__(self) -> None:
        wf = get_workflow(self.workflow_name)
        if wf.kind not in TRAINING_WORKFLOW_KINDS:
            raise PropagatorPolicyError(
                f"Workflow {self.workflow_name!r} has kind={wf.kind!r}; "
                f"PropagatorWorkflowRunner supports training workflows {sorted(TRAINING_WORKFLOW_KINDS)}"
            )

        if isinstance(self.allowed_env_keys, (str, bytes)):
            raise PropagatorPolicyError("allowed_env_keys must be an iterable of env key names")
        normalized_allow = frozenset(str(k) for k in self.allowed_env_keys)
        object.__setattr__(self, "allowed_env_keys", normalized_allow)
        validate_data_classification(
            self.data_classification,
            self.trust_zone,
            self.backend_kind,
            allow_restricted=self.allow_restricted,
        )
        validate_env_mapping(
            self.env, reject_secrets=True, allowed_env_keys=normalized_allow
        )

        caches_list = list(self.required_ro_caches)
        if self.model_ro_cache is not None:
            cleaned_model_cache = validate_relative_posix_path(
                self.model_ro_cache, allow_glob=False
            )
            if cleaned_model_cache not in caches_list:
                caches_list.append(cleaned_model_cache)
            if not self.model.strip():
                object.__setattr__(
                    self,
                    "model",
                    ro_cache_mount_path(self.backend_kind, cleaned_model_cache),
                )
        for cache_name in caches_list:
            validate_relative_posix_path(cache_name, allow_glob=False)
        object.__setattr__(self, "required_ro_caches", tuple(caches_list))

        if not isinstance(self.model, str) or not self.model.strip():
            raise PropagatorPolicyError("model (or model_ro_cache) must be a non-empty string")
        if not isinstance(self.image, str) or not self.image.strip():
            raise PropagatorPolicyError("image must be a non-empty string")

        effective_gpus = wf.gpus if self.gpu_count is None else self.gpu_count
        if isinstance(effective_gpus, bool) or not isinstance(effective_gpus, int) or effective_gpus < 0:
            raise PropagatorPolicyError("gpu_count must be a non-negative integer")
        object.__setattr__(self, "gpu_count", effective_gpus)

        if self.shm_size_gib > self.memory_gib:
            raise PropagatorPolicyError(
                f"shm_size_gib ({self.shm_size_gib}) cannot exceed memory_gib ({self.memory_gib})"
            )
        if isinstance(self.max_attempts, bool) or not isinstance(self.max_attempts, int) or self.max_attempts < 1:
            raise PropagatorPolicyError("max_attempts must be >= 1")
        if self.walltime_s < 10:
            raise PropagatorPolicyError("walltime_s must be >= 10")
        for glob in self.output_globs:
            validate_relative_posix_path(glob, allow_glob=True)
        for arg in self.extra_args:
            if not isinstance(arg, str) or "\x00" in arg:
                raise PropagatorPolicyError(f"Unsafe workflow CLI arg: {arg!r}")

    def ro_cache_paths(self) -> dict[str, str]:
        """Return container mount paths for every cache in ``required_ro_caches``."""
        return {
            cache: ro_cache_mount_path(self.backend_kind, cache)
            for cache in self.required_ro_caches
        }


@dataclass(frozen=True)
class WorkflowRunResult:
    """Outcome of a submitted & completed Propagator workflow run."""

    workflow_name: str
    job_id: str
    state: str
    reason: str | None
    exit_code: int | None
    job_record: dict[str, Any]
    output_dir: Path | None = None
    extracted_files: tuple[str, ...] = ()
    adapter_verification: dict[str, Any] | None = None


def _collect_provided_flags(args: tuple[str, ...]) -> set[str]:
    flags: set[str] = set()
    for token in args:
        if token.startswith("--"):
            flags.add(token.split("=", 1)[0])
    return flags


def _merge_default_train_args(
    default_args: tuple[str, ...],
    extra_args: tuple[str, ...],
) -> list[str]:
    """Include ``default_args`` while respecting caller overrides in ``extra_args``."""
    provided = _collect_provided_flags(extra_args)
    merged: list[str] = []
    idx = 0
    while idx < len(default_args):
        token = default_args[idx]
        if token.startswith("--"):
            flag_name = token.split("=", 1)[0]
            has_value = (
                "=" not in token
                and idx + 1 < len(default_args)
                and not default_args[idx + 1].startswith("--")
            )
            if flag_name in provided:
                idx += 2 if has_value else 1
                continue
            merged.append(token)
            if has_value:
                merged.append(default_args[idx + 1])
                idx += 2
            else:
                idx += 1
        else:
            merged.append(token)
            idx += 1
    merged.extend(extra_args)
    return merged


class PropagatorWorkflowRunner:
    """Submits ``nlop.workflows`` jobs to Propagator, streams logs, and verifies pulled adapters."""

    def __init__(self, client: PropagatorClient) -> None:
        self._client = client

    def build_command(
        self,
        config: WorkflowRunConfig,
        *,
        has_input_data: bool = False,
    ) -> list[str]:
        """Construct the exact container command for any registered ``nlop.workflows`` entry."""
        wf = get_workflow(config.workflow_name)
        assert config.gpu_count is not None

        if config.workflow_name in DISTRIBUTED_WORKFLOWS:
            if config.workflow_name == "node_online_grpo" and config.gpu_count >= 8:
                nproc = 6
            else:
                nproc = max(1, config.gpu_count)
            cmd = [
                "torchrun",
                "--standalone",
                f"--nproc_per_node={nproc}",
                "-m",
                wf.module,
            ]
        else:
            cmd = ["python3", "-m", wf.module]

        cmd.extend(["--model", config.model, "--output-dir", "/output"])
        if has_input_data or config.data_dir is not None:
            cmd.extend(["--data-dir", "/input"])

        if config.include_default_train_args:
            cmd.extend(_merge_default_train_args(wf.default_train_args, config.extra_args))
        else:
            cmd.extend(config.extra_args)
        return cmd

    def build_job_spec(
        self,
        config: WorkflowRunConfig,
        *,
        input_blob: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Validate placement, classification, and env, then construct a Propagator ``JobSpec``."""
        validate_data_classification(
            config.data_classification,
            config.trust_zone,
            config.backend_kind,
            allow_restricted=config.allow_restricted,
        )
        env = validate_env_mapping(
            config.env, reject_secrets=True, allowed_env_keys=config.allowed_env_keys
        )
        assert config.gpu_count is not None

        resources: dict[str, Any] = {
            "cpu_cores": config.cpu_cores,
            "memory_gib": config.memory_gib,
            "disk_gib": config.disk_gib,
            "shm_size_gib": config.shm_size_gib,
            "gpu_count": config.gpu_count,
            "walltime_s": config.walltime_s,
        }
        if config.gpu_model is not None:
            resources["gpu_model"] = config.gpu_model

        spec: dict[str, Any] = {
            "image": config.image,
            "command": self.build_command(config, has_input_data=input_blob is not None),
            "env": env,
            "resources": resources,
            "data_classification": config.data_classification,
            "trust_zone": config.trust_zone,
            "backend_kind": config.backend_kind,
            "queue_class": config.queue_class,
            "required_ro_caches": list(config.required_ro_caches),
            "output_globs": list(config.output_globs),
            "max_attempts": config.max_attempts,
        }
        if config.reservation_id is not None:
            spec["reservation_id"] = config.reservation_id
        if config.idempotency_key is not None:
            spec["idempotency_key"] = config.idempotency_key
        if input_blob is not None:
            spec = fit_input_blob_manifest_for_job_spec(spec, input_blob)
        return spec

    def submit(self, config: WorkflowRunConfig) -> dict[str, Any]:
        """Pack/validate spec <= 96 KiB, upload dataset if provided, and submit the job."""
        validate_data_classification(
            config.data_classification,
            config.trust_zone,
            config.backend_kind,
            allow_restricted=config.allow_restricted,
        )

        archive_bytes: bytes | None = None
        input_manifest: dict[str, Any] | None = None
        if config.data_dir is not None:
            archive_bytes, input_manifest = pack_directory_tar_gz(config.data_dir)

        # Build & validate 96 KiB JobSpec (stripping per-file list if needed) BEFORE uploading!
        spec = self.build_job_spec(config, input_blob=input_manifest)

        if archive_bytes is not None and input_manifest is not None:
            self._client.upload_blob(
                archive_bytes,
                classification=config.data_classification,
                digest=input_manifest["digest"],
                allow_restricted=config.allow_restricted,
            )

        return self._client.create_job(
            spec,
            allow_restricted=config.allow_restricted,
            allowed_env_keys=config.allowed_env_keys,
        )

    def _verify_pulled_adapters(
        self,
        output_root: Path,
        *,
        model_family: str | None = None,
    ) -> dict[str, Any] | None:
        hf_dir = output_root / "adapter"
        expected_hf = hf_dir if hf_dir.is_dir() and not hf_dir.is_symlink() else None
        for candidate_name in ("adapter-vllm", "adapter_vllm"):
            vllm_dir = output_root / candidate_name
            if vllm_dir.exists() or vllm_dir.is_symlink():
                return verify_adapter_directory(
                    vllm_dir,
                    expected_hf_dir=expected_hf,
                    model_family=model_family,
                )
        if expected_hf is not None and (expected_hf / "remap_manifest.json").exists():
            return verify_adapter_directory(expected_hf, model_family=model_family)
        return None

    def run(
        self,
        config: WorkflowRunConfig,
        *,
        follow_logs: bool = True,
        log_callback: Callable[[dict[str, Any]], None] | None = None,
        poll_interval_s: float = 1.0,
        timeout_s: float = 7200.0,
    ) -> WorkflowRunResult:
        """Submit, optionally stream SSE logs, wait for completion, pull & verify outputs."""
        created = self.submit(config)
        job_id = str(created["job_id"])

        if follow_logs or log_callback is not None:
            for chunk in self._client.stream_logs(job_id):
                if log_callback is not None:
                    log_callback(chunk)

        final_record = self._client.wait_for_job(
            job_id,
            poll_interval_s=poll_interval_s,
            timeout_s=timeout_s,
        )
        state = str(final_record.get("state", "unknown"))
        reason = final_record.get("reason")
        exit_code = final_record.get("exit_code")

        extracted: list[str] = []
        verification: dict[str, Any] | None = None
        output_path: Path | None = None
        if (
            config.output_dir is not None
            and state == "succeeded"
            and isinstance(final_record.get("output_blob"), Mapping)
        ):
            output_path = Path(config.output_dir)
            digest = str(final_record["output_blob"]["digest"])
            out_bytes = self._client.download_blob(
                digest,
                job_id=job_id,
                classification=config.data_classification,
            )
            extracted = unpack_tar_gz_safe(
                out_bytes,
                output_path,
                expected_digest=digest,
                allow_overwrite=config.allow_overwrite,
            )
            if config.verify_adapter:
                verification = self._verify_pulled_adapters(
                    output_path,
                    model_family=config.model_family,
                )

        return WorkflowRunResult(
            workflow_name=config.workflow_name,
            job_id=job_id,
            state=state,
            reason=str(reason) if reason is not None else None,
            exit_code=int(exit_code) if isinstance(exit_code, int) else None,
            job_record=final_record,
            output_dir=output_path,
            extracted_files=tuple(extracted),
            adapter_verification=verification,
        )
