"""Fail-closed sandboxed verifiable RL reward backend dispatched onto Propagator."""

from __future__ import annotations

import concurrent.futures
import hashlib
import logging
import math
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from nlop.propagator.client import (
    BlobArchiveError,
    PropagatorApiError,
    PropagatorAuthError,
    PropagatorClient,
    PropagatorError,
    PropagatorPolicyError,
    extract_tar_gz_to_dict,
    pack_bytes_mapping_tar_gz,
    scrub_secrets,
    validate_data_classification,
    validate_env_mapping,
    validate_relative_posix_path,
)
from nlop.rewards.protocol import (
    FAULT_POLICY_ABORT_NEVER_ZERO,
    OPTIONAL_IDENTITY_FIELDS,
    PROTOCOL_SCHEMA_VERSION,
    ControlProbe,
    RewardBatchResult,
    RewardCandidate,
    RewardCandidateResult,
    RewardConfigError,
    RewardMeasurementFault,
    RewardRequestError,
    RewardSourceError,
    canonical_digest,
    dump_strict_json,
    is_sha256_hex,
    normalize_score_request,
    parse_strict_json,
)

_LOGGER = logging.getLogger(__name__)
DEFAULT_CANCEL_TIMEOUT_S = 5.0

PROPAGATOR_INFRA_FAILURE_REASONS: frozenset[str] = frozenset(
    {
        "oom_killed",
        "walltime_exceeded",
        "lease_expired",
        "gpu_fault",
        "worker_teardown_failed",
        "input_fetch_failed",
        "output_upload_failed",
        "image_pull_failed",
        "image_policy_rejected",
        "unschedulable",
        "cancelled_by_user",
        "nonzero_exit",
        "internal_error",
    }
)


@dataclass(frozen=True)
class PropagatorRewardConfig:
    """Configuration for :class:`PropagatorRewardBackend`."""

    image: str
    verifier_command: tuple[str, ...]
    evaluator_name: str = "propagator-verifier"
    evaluator_version: str = "0.1.0"
    backend_kind: str = "podman-local"
    trust_zone: str = "lab-vetted"
    data_classification: str = "mit_low_risk_research"
    queue_class: str = "interactive"
    cpu_cores: int = 2
    memory_gib: int = 4
    disk_gib: int = 8
    shm_size_gib: int = 1
    gpu_count: int = 0
    gpu_model: str | None = None
    walltime_s: int = 300
    timeout_s: float = 360.0
    poll_interval_s: float = 0.5
    batch_chunk_size: int | None = None
    max_concurrency: int = 4
    required_ro_caches: tuple[str, ...] = ()
    reservation_id: str | None = None
    env: Mapping[str, str] = field(default_factory=dict)
    allowed_env_keys: frozenset[str] = field(default_factory=frozenset)
    controls: tuple[ControlProbe, ...] = ()
    expected_evaluator_identity: str | None = None
    network_mode: str = "none"
    request_filename: str = "reward_request.json"
    result_filename: str = "reward_result.json"
    extra_input_files: Mapping[str, bytes] = field(default_factory=dict)
    max_attempts: int = 1
    allow_restricted: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.image, str) or not self.image.strip():
            raise RewardConfigError("PropagatorRewardConfig.image must be a non-empty string")
        if (
            not isinstance(self.verifier_command, Sequence)
            or isinstance(self.verifier_command, (str, bytes))
            or len(self.verifier_command) == 0
            or not all(isinstance(arg, str) and arg and "\x00" not in arg for arg in self.verifier_command)
        ):
            raise RewardConfigError(
                "PropagatorRewardConfig.verifier_command must be a non-empty tuple of strings"
            )
        object.__setattr__(self, "verifier_command", tuple(self.verifier_command))

        if self.network_mode != "none":
            raise RewardConfigError(
                f"Sandboxed PropagatorRewardBackend requires network_mode='none', got {self.network_mode!r}"
            )
        if not isinstance(self.evaluator_name, str) or not self.evaluator_name.strip():
            raise RewardConfigError("evaluator_name must be a non-empty string")
        if not isinstance(self.evaluator_version, str) or not self.evaluator_version.strip():
            raise RewardConfigError("evaluator_version must be a non-empty string")

        if isinstance(self.allowed_env_keys, (str, bytes)):
            raise RewardConfigError("allowed_env_keys must be an iterable of env key names")
        normalized_allow = frozenset(str(k) for k in self.allowed_env_keys)
        object.__setattr__(self, "allowed_env_keys", normalized_allow)

        try:
            validate_data_classification(
                self.data_classification,
                self.trust_zone,
                self.backend_kind,
                allow_restricted=self.allow_restricted,
            )
            validate_env_mapping(
                self.env, reject_secrets=True, allowed_env_keys=normalized_allow
            )
            for cache_name in self.required_ro_caches:
                validate_relative_posix_path(cache_name, allow_glob=False)
            validate_relative_posix_path(self.request_filename, allow_glob=False)
            validate_relative_posix_path(self.result_filename, allow_glob=False)
            for rel_name in self.extra_input_files:
                validate_relative_posix_path(rel_name, allow_glob=False)
        except PropagatorPolicyError as exc:
            raise RewardConfigError(str(exc)) from exc

        if self.shm_size_gib > self.memory_gib:
            raise RewardConfigError(
                f"shm_size_gib ({self.shm_size_gib}) cannot exceed memory_gib ({self.memory_gib})"
            )
        if isinstance(self.max_concurrency, bool) or not isinstance(self.max_concurrency, int) or self.max_concurrency < 1:
            raise RewardConfigError("max_concurrency must be an integer >= 1")
        if self.batch_chunk_size is not None and (
            isinstance(self.batch_chunk_size, bool)
            or not isinstance(self.batch_chunk_size, int)
            or self.batch_chunk_size < 1
        ):
            raise RewardConfigError("batch_chunk_size must be a positive integer when provided")
        if isinstance(self.walltime_s, bool) or not isinstance(self.walltime_s, int) or self.walltime_s < 10:
            raise RewardConfigError("walltime_s must be an integer >= 10")
        for fname in ("timeout_s", "poll_interval_s"):
            val = getattr(self, fname)
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
                or float(val) <= 0
            ):
                raise RewardConfigError(f"{fname} must be finite and positive")
        if float(self.timeout_s) < float(self.walltime_s):
            raise RewardConfigError(
                f"timeout_s ({self.timeout_s}) must be >= walltime_s ({self.walltime_s})"
            )
        if self.expected_evaluator_identity is not None and not is_sha256_hex(
            self.expected_evaluator_identity
        ):
            raise RewardConfigError(
                "expected_evaluator_identity must be a 64-character lowercase SHA-256 hex digest"
            )

        seen_controls: set[str] = set()
        resolved_controls = tuple(self.controls)
        for probe in resolved_controls:
            if not isinstance(probe, ControlProbe):
                raise RewardConfigError(
                    f"controls entries must be ControlProbe instances, got {type(probe).__name__}"
                )
            if probe.name in seen_controls:
                raise RewardConfigError(f"Duplicate ControlProbe name {probe.name!r}")
            seen_controls.add(probe.name)
        object.__setattr__(self, "controls", resolved_controls)


def build_verifier_entrypoint_script(
    callable_import: str | None = None,
    *,
    cli_command: Sequence[str] | None = None,
    request_path: str = "/input/reward_request.json",
    output_path: str = "/output/reward_result.json",
) -> str:
    """Generate a pure-stdlib container harness script writing strict ``allow_nan=False`` JSON.

    Exactly one of ``callable_import`` (``"pkg.mod:fn"``) or ``cli_command`` must be supplied.
    Model failures (wrong answer, failing test, syntax error in completion) must be returned
    with exit code 0 and ``attribution="model", reward=0.0, passed=False``; unhandled crashes
    exit non-zero so the outer :class:`PropagatorRewardBackend` raises ``RewardMeasurementFault``.
    """
    if bool(callable_import) == bool(cli_command):
        raise RewardConfigError(
            "Provide exactly one of callable_import ('module:attr') or cli_command"
        )
    if callable_import is not None:
        if ":" not in callable_import:
            raise RewardConfigError("callable_import must be of the form 'module.path:attr'")
        mod_name, attr_name = callable_import.split(":", 1)
        if not mod_name.strip() or not attr_name.strip():
            raise RewardConfigError("callable_import must specify non-empty module and attribute")
        return f'''#!/usr/bin/env python3
"""Pure-stdlib Propagator verifier container harness (callable mode)."""
from __future__ import annotations

import importlib
import json
import math
import os
import sys
from pathlib import Path


def _reject_nonfinite(constant: str) -> None:
    raise ValueError(f"Non-finite JSON constant rejected: {{constant}}")


def _coerce_item(item_id: str, raw: object) -> dict:
    if isinstance(raw, dict):
        out = dict(raw)
        out.setdefault("candidate_id", item_id)
        out.setdefault("attribution", "model")
        out.setdefault("status", "ok")
        if "passed" not in out and isinstance(out.get("reward"), (int, float)):
            out["passed"] = float(out["reward"]) > 0.0
        return out
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite reward for {{item_id!r}}")
        return {{"candidate_id": item_id, "reward": val, "passed": val > 0.0, "status": "ok", "attribution": "model"}}
    raise TypeError(f"Unsupported verifier output type {{type(raw).__name__}} for {{item_id!r}}")


def main() -> None:
    req_path = Path(sys.argv[1] if len(sys.argv) > 1 else {request_path!r})
    out_path = Path(sys.argv[2] if len(sys.argv) > 2 else {output_path!r})
    req = json.loads(req_path.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
    mod = importlib.import_module({mod_name!r})
    scorer = getattr(mod, {attr_name!r})
    items = list(req["candidates"]) + list(req.get("control_candidates", []))
    if hasattr(scorer, "score_batch") and callable(scorer.score_batch):
        raw_results = list(scorer.score_batch(items))
    else:
        fn = scorer if callable(scorer) else scorer.score
        raw_results = [fn(item) for item in items]
    if len(raw_results) != len(items):
        raise RuntimeError(f"Result count mismatch: expected {{len(items)}}, got {{len(raw_results)}}")
    results = [_coerce_item(item["candidate_id"], raw) for item, raw in zip(items, raw_results)]
    payload = {{
        "schema_version": req.get("schema_version", "nlop-reward-v1"),
        "request_id": req["request_id"],
        "request_sha256": req["request_sha256"],
        "results": results,
    }}
    encoded = (json.dumps(payload, sort_keys=True, allow_nan=False) + "\\n").encode("utf-8")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_bytes(encoded)
    os.replace(tmp_path, out_path)


if __name__ == "__main__":
    main()
'''

    assert cli_command is not None
    cmd_list = [str(part) for part in cli_command]
    return f'''#!/usr/bin/env python3
"""Pure-stdlib Propagator verifier container harness (CLI mode)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


def _reject_nonfinite(constant: str) -> None:
    raise ValueError(f"Non-finite JSON constant rejected: {{constant}}")


def main() -> None:
    req_path = Path(sys.argv[1] if len(sys.argv) > 1 else {request_path!r})
    out_path = Path(sys.argv[2] if len(sys.argv) > 2 else {output_path!r})
    raw_req = req_path.read_bytes()
    json.loads(raw_req.decode("utf-8"), parse_constant=_reject_nonfinite)
    proc = subprocess.run({cmd_list!r}, input=raw_req, capture_output=True, check=False)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr.decode("utf-8", errors="replace"))
        sys.exit(proc.returncode or 1)
    parsed = json.loads(proc.stdout.decode("utf-8"), parse_constant=_reject_nonfinite)
    encoded = (json.dumps(parsed, sort_keys=True, allow_nan=False) + "\\n").encode("utf-8")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_bytes(encoded)
    os.replace(tmp_path, out_path)


if __name__ == "__main__":
    main()
'''


def parse_verifier_output(
    raw_bytes: bytes,
    *,
    expected_candidate_ids: Sequence[str],
    controls: Sequence[ControlProbe] = (),
    request_id: str | None = None,
    request_sha256: str | None = None,
) -> tuple[tuple[RewardCandidateResult, ...], dict[str, dict[str, Any]], dict[str, Any]]:
    """Fail-closed parser for container verifier strict-JSON results and ControlProbes.

    Returns ``(candidate_results, control_results_by_name, raw_payload)``.
    Raises :class:`RewardMeasurementFault` (never synthesizing 0.0) on any protocol,
    attribution, missing-candidate, non-finite, or ControlProbe failure.
    """
    try:
        data = parse_strict_json(raw_bytes)
    except RewardRequestError as exc:
        raise RewardMeasurementFault(
            "protocol",
            f"Verifier output is not valid strict JSON: {exc}",
            http_status=503,
        ) from exc

    if not isinstance(data, Mapping):
        raise RewardMeasurementFault(
            "protocol",
            "Verifier output must be a JSON object",
            http_status=503,
        )

    # Check explicit fault/error envelope before anything else.
    if "error" in data or "fault" in data:
        fault = data.get("fault") if isinstance(data.get("fault"), Mapping) else {}
        err_type = str(fault.get("error") or data.get("error") or "measurement")
        msg = scrub_secrets(str(fault.get("message") or data.get("message") or err_type))
        if err_type == "source":
            raise RewardSourceError(msg)
        details = fault.get("details") if isinstance(fault.get("details"), Mapping) else None
        raise RewardMeasurementFault(
            str(fault.get("kind", "evaluator")),
            msg,
            details=details,
            http_status=503,
        )

    if request_id is not None and "request_id" in data and data["request_id"] != request_id:
        raise RewardMeasurementFault(
            "evaluator",
            f"Verifier output request_id mismatch: expected {request_id!r}, got {data['request_id']!r}",
            details={"expected": request_id, "observed": data["request_id"]},
            http_status=503,
        )
    if (
        request_sha256 is not None
        and "request_sha256" in data
        and data["request_sha256"] != request_sha256
    ):
        raise RewardMeasurementFault(
            "evaluator",
            "Verifier output request_sha256 mismatch",
            details={"expected": request_sha256, "observed": data["request_sha256"]},
            http_status=503,
        )

    if data.get("controls_passed") is False:
        raise RewardMeasurementFault(
            "control",
            "Verifier reported controls_passed=False",
            details={"controls": data.get("controls")},
            http_status=503,
        )

    raw_results = data.get("results")
    if not isinstance(raw_results, list):
        raise RewardMeasurementFault(
            "protocol",
            "Verifier output missing 'results' list",
            http_status=503,
        )

    by_id: dict[str, Mapping[str, Any]] = {}
    for idx, row in enumerate(raw_results):
        if not isinstance(row, Mapping):
            raise RewardMeasurementFault(
                "protocol",
                f"Verifier results[{idx}] must be a JSON object",
                http_status=503,
            )
        cid = row.get("candidate_id")
        if not isinstance(cid, str) or not cid:
            raise RewardMeasurementFault(
                "evaluator",
                f"Verifier results[{idx}] missing non-empty candidate_id",
                http_status=503,
            )
        if cid in by_id:
            raise RewardMeasurementFault(
                "evaluator",
                f"Duplicate candidate_id {cid!r} in verifier output",
                details={"candidate_id": cid},
                http_status=503,
            )
        by_id[cid] = row

    # Also inspect optional separate control_results / controls.results mapping.
    extra_ctrl_map: dict[str, Mapping[str, Any]] = {}
    raw_ctrl_results = data.get("control_results")
    if isinstance(raw_ctrl_results, Mapping):
        for k, v in raw_ctrl_results.items():
            if isinstance(v, Mapping):
                extra_ctrl_map[str(k)] = v
    elif isinstance(data.get("controls"), Mapping):
        nested = data["controls"].get("results")
        if isinstance(nested, Mapping):
            for k, v in nested.items():
                if isinstance(v, Mapping):
                    extra_ctrl_map[str(k)] = v

    # Validate every ControlProbe FIRST so a broken verifier never leaks into candidate rewards.
    expected_ctrl_ids = {f"__control__:{probe.name}" for probe in controls}
    control_results: dict[str, dict[str, Any]] = {}
    control_failures: dict[str, list[str]] = {}
    for probe in controls:
        ctrl_cid = f"__control__:{probe.name}"
        raw_ctrl = by_id.get(ctrl_cid)
        if raw_ctrl is None:
            raw_ctrl = extra_ctrl_map.get(probe.name) or extra_ctrl_map.get(ctrl_cid)
        if raw_ctrl is None:
            control_failures[probe.name] = [f"Missing ControlProbe result for {ctrl_cid!r}"]
            continue
        row_copy = dict(raw_ctrl)
        row_copy.setdefault("candidate_id", ctrl_cid)
        try:
            coerced = RewardCandidateResult.from_mapping(row_copy, expected_candidate_id=ctrl_cid)
        except RewardMeasurementFault as exc:
            control_failures[probe.name] = [str(exc)]
            continue
        reasons = probe.evaluate_result(coerced)
        if reasons:
            control_failures[probe.name] = reasons
        else:
            control_results[probe.name] = coerced.to_dict()

    if control_failures:
        raise RewardMeasurementFault(
            "control",
            f"ControlProbe verification failed: {sorted(control_failures)}",
            details={"failures": control_failures},
            http_status=503,
        )

    # Validate every expected candidate in exact requested order; reject missing or unexpected IDs.
    expected_set = set(expected_candidate_ids)
    allowed_ids = expected_set | expected_ctrl_ids
    unexpected_ids = sorted(set(by_id) - allowed_ids)
    if unexpected_ids:
        raise RewardMeasurementFault(
            "evaluator",
            f"Verifier output contained unexpected candidate_id(s): {unexpected_ids}",
            details={"unexpected_ids": unexpected_ids},
            http_status=503,
        )

    missing_ids = [cid for cid in expected_candidate_ids if cid not in by_id]
    if missing_ids:
        raise RewardMeasurementFault(
            "evaluator",
            f"Verifier output missing candidate_id(s): {missing_ids}",
            details={"missing_ids": missing_ids},
            http_status=503,
        )

    parsed_candidates = tuple(
        RewardCandidateResult.from_mapping(by_id[cid], expected_candidate_id=cid)
        for cid in expected_candidate_ids
    )
    return parsed_candidates, control_results, dict(data)


class PropagatorRewardBackend:
    """Fail-closed verifiable RL :class:`RewardBackend` executing inside Propagator containers.

    Strictly separates model failures (exit 0 + ``attribution='model'``, ``reward=0.0``,
    ``passed=False``) from Propagator/container infrastructure failures, which ALWAYS raise
    :class:`RewardMeasurementFault` (never synthesizing ``0.0``).
    """

    def __init__(
        self,
        client: PropagatorClient,
        config: PropagatorRewardConfig,
    ) -> None:
        self._client = client
        self.config = config
        self._pin_lock = threading.Lock()
        self._base_identity, self._descriptor = self._compute_base_identity()
        self._pinned_evaluator_identity: str = self._base_identity
        self._pinned_image_digest: str | None = None
        self._pinned_remote_identity: str | None = None

        if (
            config.expected_evaluator_identity is not None
            and config.expected_evaluator_identity != self._base_identity
        ):
            raise RewardSourceError(
                f"Configured expected_evaluator_identity {config.expected_evaluator_identity} "
                f"does not match computed PropagatorRewardBackend identity {self._base_identity}"
            )

    def _compute_base_identity(self) -> tuple[str, dict[str, Any]]:
        cfg = self.config
        extra_digests = {
            path: hashlib.sha256(content).hexdigest()
            for path, content in sorted(cfg.extra_input_files.items())
        }
        descriptor: dict[str, Any] = {
            "schema": PROTOCOL_SCHEMA_VERSION,
            "backend": "propagator",
            "evaluator_name": cfg.evaluator_name,
            "evaluator_version": cfg.evaluator_version,
            "fault_policy": FAULT_POLICY_ABORT_NEVER_ZERO,
            "image": cfg.image,
            "verifier_command": list(cfg.verifier_command),
            "network_mode": cfg.network_mode,
            "required_ro_caches": list(cfg.required_ro_caches),
            "extra_input_digests": extra_digests,
            "controls": [probe.descriptor() for probe in cfg.controls],
        }
        return canonical_digest(descriptor), descriptor

    @property
    def evaluator_identity(self) -> str:
        return self._pinned_evaluator_identity

    @property
    def pinned_image_digest(self) -> str | None:
        with self._pin_lock:
            return self._pinned_image_digest

    def _pin_runtime_provenance(
        self,
        *,
        resolved_image_digest: Any,
        remote_identity: Any,
    ) -> None:
        with self._pin_lock:
            if isinstance(resolved_image_digest, str) and resolved_image_digest.strip():
                digest = resolved_image_digest.strip()
                if self._pinned_image_digest is None:
                    self._pinned_image_digest = digest
                elif self._pinned_image_digest != digest:
                    raise RewardSourceError(
                        f"Propagator resolved_image_digest drifted mid-run: expected "
                        f"{self._pinned_image_digest!r}, got {digest!r}"
                    )

            if remote_identity is not None:
                if not is_sha256_hex(remote_identity):
                    raise RewardSourceError(
                        f"Verifier reported invalid evaluator_identity: {remote_identity!r}"
                    )
                if (
                    self.config.expected_evaluator_identity is not None
                    and remote_identity != self.config.expected_evaluator_identity
                ):
                    raise RewardSourceError(
                        f"Verifier evaluator_identity {remote_identity} does not match "
                        f"expected {self.config.expected_evaluator_identity}"
                    )
                if self._pinned_remote_identity is None:
                    self._pinned_remote_identity = remote_identity
                elif self._pinned_remote_identity != remote_identity:
                    raise RewardSourceError(
                        f"Verifier evaluator_identity drifted mid-run: expected "
                        f"{self._pinned_remote_identity}, got {remote_identity}"
                    )

    def _build_chunk_job_spec(
        self,
        input_manifest: Mapping[str, Any],
        *,
        idempotency_key: str,
    ) -> dict[str, Any]:
        cfg = self.config
        resources: dict[str, Any] = {
            "cpu_cores": cfg.cpu_cores,
            "memory_gib": cfg.memory_gib,
            "disk_gib": cfg.disk_gib,
            "shm_size_gib": cfg.shm_size_gib,
            "gpu_count": cfg.gpu_count,
            "walltime_s": cfg.walltime_s,
        }
        if cfg.gpu_model is not None:
            resources["gpu_model"] = cfg.gpu_model

        spec: dict[str, Any] = {
            "image": cfg.image,
            "command": list(cfg.verifier_command),
            "env": validate_env_mapping(
                cfg.env, reject_secrets=True, allowed_env_keys=cfg.allowed_env_keys
            ),
            "resources": resources,
            "data_classification": cfg.data_classification,
            "trust_zone": cfg.trust_zone,
            "backend_kind": cfg.backend_kind,
            "queue_class": cfg.queue_class,
            "required_ro_caches": list(cfg.required_ro_caches),
            "input_blob": dict(input_manifest),
            "output_globs": [cfg.result_filename],
            "max_attempts": cfg.max_attempts,
            "idempotency_key": idempotency_key,
        }
        if cfg.reservation_id is not None:
            spec["reservation_id"] = cfg.reservation_id
        return spec

    def _cancel_job_best_effort(self, job_id: str) -> None:
        try:
            self._client.cancel_job(job_id, timeout_s=DEFAULT_CANCEL_TIMEOUT_S)
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning(
                "Failed to cancel Propagator verifier job %s: %s",
                job_id,
                scrub_secrets(str(exc)),
            )

    def _execute_chunk(
        self,
        chunk_candidates: list[dict[str, Any]],
        *,
        parent_request: Mapping[str, Any],
        chunk_index: int,
        active_job_ids: set[str] | None = None,
        active_lock: threading.Lock | None = None,
        abort_event: threading.Event | None = None,
    ) -> tuple[tuple[RewardCandidateResult, ...], dict[str, dict[str, Any]], dict[str, Any]]:
        cfg = self.config
        if abort_event is not None and abort_event.is_set():
            raise RewardMeasurementFault(
                "cancelled_by_user",
                "Verifier chunk skipped after sibling chunk failure",
                http_status=503,
            )

        chunk_req_id = (
            f"{parent_request['request_id']}-c{chunk_index}"
            if chunk_index >= 0
            else str(parent_request["request_id"])
        )
        chunk_payload: dict[str, Any] = {
            "schema_version": PROTOCOL_SCHEMA_VERSION,
            "request_id": chunk_req_id,
            "candidates": chunk_candidates,
            "control_candidates": [probe.to_candidate_dict() for probe in cfg.controls],
            "fault_policy": FAULT_POLICY_ABORT_NEVER_ZERO,
            "network_mode": cfg.network_mode,
        }
        for field_name in OPTIONAL_IDENTITY_FIELDS:
            if field_name in parent_request:
                chunk_payload[field_name] = parent_request[field_name]
        chunk_payload["request_sha256"] = canonical_digest(chunk_payload)

        input_files: dict[str, bytes] = dict(cfg.extra_input_files)
        input_files[cfg.request_filename] = dump_strict_json(chunk_payload)

        job_id = ""
        try:
            archive_bytes, input_manifest = pack_bytes_mapping_tar_gz(input_files)
            self._client.upload_blob(
                archive_bytes,
                classification=cfg.data_classification,
                digest=input_manifest["digest"],
                allow_restricted=cfg.allow_restricted,
            )
            if abort_event is not None and abort_event.is_set():
                raise RewardMeasurementFault(
                    "cancelled_by_user",
                    "Verifier chunk aborted before submit after sibling chunk failure",
                    http_status=503,
                )
            spec = self._build_chunk_job_spec(
                input_manifest,
                idempotency_key=f"reward-{chunk_payload['request_sha256'][:32]}",
            )
            created = self._client.create_job(
                spec,
                allow_restricted=cfg.allow_restricted,
                allowed_env_keys=cfg.allowed_env_keys,
            )
            job_id = str(created.get("job_id") or "")
            if not job_id:
                raise RewardMeasurementFault(
                    "propagator_infra",
                    "Propagator /v1/jobs response missing job_id",
                    http_status=503,
                )
            if active_job_ids is not None and active_lock is not None:
                with active_lock:
                    active_job_ids.add(job_id)
            if abort_event is not None and abort_event.is_set():
                self._cancel_job_best_effort(job_id)
                raise RewardMeasurementFault(
                    "cancelled_by_user",
                    "Verifier chunk cancelled immediately after sibling chunk failure",
                    details={"job_id": job_id},
                    http_status=503,
                )
            try:
                final_job = self._client.wait_for_job(
                    job_id,
                    poll_interval_s=cfg.poll_interval_s,
                    timeout_s=cfg.timeout_s,
                )
            except BaseException:
                self._cancel_job_best_effort(job_id)
                raise
            finally:
                if active_job_ids is not None and active_lock is not None and job_id:
                    with active_lock:
                        active_job_ids.discard(job_id)
        except RewardMeasurementFault:
            raise
        except PropagatorAuthError as exc:
            raise RewardSourceError(f"Propagator authentication failed: {exc}") from exc
        except PropagatorApiError as exc:
            kind = "timeout" if exc.code == "timeout" else "transport"
            raise RewardMeasurementFault(
                kind,
                f"Propagator reward job error ({exc.code}): {exc}",
                details={"code": exc.code, "http_status": exc.http_status, "job_id": job_id or None},
                http_status=503,
            ) from exc
        except (BlobArchiveError, PropagatorPolicyError, PropagatorError, OSError, TimeoutError) as exc:
            raise RewardMeasurementFault(
                "propagator_infra",
                f"Propagator reward dispatch failed: {scrub_secrets(str(exc))}",
                details={"job_id": job_id or None},
                http_status=503,
            ) from exc

        state = str(final_job.get("state") or "")
        reason = final_job.get("reason")
        exit_code = final_job.get("exit_code")
        err_msg = final_job.get("error_message")

        if (
            state != "succeeded"
            or (reason is not None and reason != "ok")
            or exit_code not in (None, 0)
        ):
            fault_kind = (
                str(reason)
                if isinstance(reason, str) and reason in PROPAGATOR_INFRA_FAILURE_REASONS
                else "propagator_infra"
            )
            raise RewardMeasurementFault(
                fault_kind,
                scrub_secrets(
                    f"Propagator verifier job {job_id!r} failed "
                    f"(state={state!r}, reason={reason!r}, exit_code={exit_code!r}, "
                    f"error={err_msg!r})"
                ),
                details={
                    "job_id": job_id,
                    "state": state,
                    "reason": reason,
                    "exit_code": exit_code,
                    "error_message": scrub_secrets(str(err_msg)) if err_msg else None,
                },
                http_status=503,
            )

        output_blob = final_job.get("output_blob")
        if not isinstance(output_blob, Mapping) or not isinstance(output_blob.get("digest"), str):
            raise RewardMeasurementFault(
                "propagator_infra",
                f"Propagator verifier job {job_id!r} succeeded without output_blob manifest",
                details={"job_id": job_id},
                http_status=503,
            )

        digest = str(output_blob["digest"])
        try:
            out_archive = self._client.download_blob(
                digest,
                job_id=job_id,
                classification=cfg.data_classification,
            )
            extracted = extract_tar_gz_to_dict(out_archive, expected_digest=digest)
        except PropagatorAuthError as exc:
            raise RewardSourceError(f"Propagator auth failed downloading output: {exc}") from exc
        except (PropagatorError, BlobArchiveError, OSError) as exc:
            raise RewardMeasurementFault(
                "propagator_infra",
                f"Failed to fetch/unpack verifier output blob for {job_id!r}: {scrub_secrets(str(exc))}",
                details={"job_id": job_id, "digest": digest},
                http_status=503,
            ) from exc

        result_bytes = extracted.get(cfg.result_filename)
        if result_bytes is None:
            raise RewardMeasurementFault(
                "protocol",
                f"Verifier output archive for job {job_id!r} missing {cfg.result_filename!r}",
                details={"job_id": job_id, "files": sorted(extracted)},
                http_status=503,
            )

        expected_ids = [item["candidate_id"] for item in chunk_candidates]
        cand_results, ctrl_results, raw_out = parse_verifier_output(
            result_bytes,
            expected_candidate_ids=expected_ids,
            controls=cfg.controls,
            request_id=chunk_req_id,
            request_sha256=chunk_payload["request_sha256"],
        )

        # Verify & pin evaluator identity + resolved image digest across jobs/chunks.
        remote_prov = raw_out.get("provenance") if isinstance(raw_out.get("provenance"), Mapping) else {}
        remote_identity = remote_prov.get("evaluator_identity")
        self._pin_runtime_provenance(
            resolved_image_digest=final_job.get("resolved_image_digest"),
            remote_identity=remote_identity,
        )

        chunk_meta = {
            "job_id": job_id,
            "resolved_image_digest": final_job.get("resolved_image_digest"),
            "remote_evaluator_identity": remote_identity,
        }
        return cand_results, ctrl_results, chunk_meta

    def score_batch(
        self,
        items: Sequence[RewardCandidate | Mapping[str, Any]],
        *,
        request_id: str | None = None,
        batch_id: str | None = None,
        task_id: str | None = None,
        step: int | None = None,
        policy_version: int | None = None,
    ) -> RewardBatchResult:
        """Score candidates inside isolated ``--network=none`` Propagator jobs."""
        payload: dict[str, Any] = {"candidates": list(items)}
        if request_id is not None:
            payload["request_id"] = request_id
        if batch_id is not None:
            payload["batch_id"] = batch_id
        if task_id is not None:
            payload["task_id"] = task_id
        if step is not None:
            payload["step"] = step
        if policy_version is not None:
            payload["policy_version"] = policy_version

        normalized = normalize_score_request(payload, require_digest=False)
        candidates: list[dict[str, Any]] = normalized["candidates"]

        chunk_size = self.config.batch_chunk_size
        if chunk_size is None or len(candidates) <= chunk_size:
            chunks = [candidates]
        else:
            chunks = [
                candidates[i : i + chunk_size] for i in range(0, len(candidates), chunk_size)
            ]

        if len(chunks) == 1:
            cand_res, ctrl_res, meta = self._execute_chunk(
                chunks[0], parent_request=normalized, chunk_index=-1
            )
            all_results = cand_res
            chunk_metas = [meta]
            merged_controls = ctrl_res
        else:
            max_workers = min(self.config.max_concurrency, len(chunks))
            ordered_outputs: list[
                tuple[tuple[RewardCandidateResult, ...], dict[str, dict[str, Any]], dict[str, Any]] | None
            ] = [None] * len(chunks)
            active_job_ids: set[str] = set()
            active_lock = threading.Lock()
            abort_event = threading.Event()
            cancelled_siblings: set[str] = set()
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
                future_to_idx = {
                    pool.submit(
                        self._execute_chunk,
                        chunk,
                        parent_request=normalized,
                        chunk_index=idx,
                        active_job_ids=active_job_ids,
                        active_lock=active_lock,
                        abort_event=abort_event,
                    ): idx
                    for idx, chunk in enumerate(chunks)
                }
                first_error: BaseException | None = None
                for fut in concurrent.futures.as_completed(future_to_idx):
                    idx = future_to_idx[fut]
                    try:
                        ordered_outputs[idx] = fut.result()
                    except BaseException as exc:  # noqa: BLE001
                        if first_error is None:
                            first_error = exc
                        abort_event.set()
                        for other in future_to_idx:
                            other.cancel()
                        with active_lock:
                            to_cancel = [
                                jid for jid in active_job_ids if jid not in cancelled_siblings
                            ]
                            cancelled_siblings.update(to_cancel)
                        for jid in to_cancel:
                            self._cancel_job_best_effort(jid)
                if first_error is not None:
                    raise first_error

            flattened: list[RewardCandidateResult] = []
            chunk_metas = []
            merged_controls = {}
            for idx, entry in enumerate(ordered_outputs):
                assert entry is not None
                c_res, ctrl_res, meta = entry
                flattened.extend(c_res)
                chunk_metas.append(meta)
                if idx == 0:
                    merged_controls = ctrl_res
            all_results = tuple(flattened)

        # Ensure exact original candidate ordering.
        expected_order = [c["candidate_id"] for c in candidates]
        observed_order = [r.candidate_id for r in all_results]
        if observed_order != expected_order:
            raise RewardMeasurementFault(
                "evaluator",
                "Candidate result ordering mismatch after chunk merge",
                details={"expected": expected_order, "observed": observed_order},
                http_status=503,
            )

        provenance: dict[str, Any] = {
            "evaluator_identity": self.evaluator_identity,
            "evaluator_name": self.config.evaluator_name,
            "evaluator_version": self.config.evaluator_version,
            "fault_policy": FAULT_POLICY_ABORT_NEVER_ZERO,
            "resolved_image_digest": self.pinned_image_digest,
            "job_ids": [m["job_id"] for m in chunk_metas],
            "descriptor": self._descriptor,
        }
        controls_dict: dict[str, Any] = {
            "passed": True,
            "count": len(self.config.controls),
            "results": merged_controls,
        }
        response_for_digest: dict[str, Any] = {
            "schema_version": PROTOCOL_SCHEMA_VERSION,
            "request_id": normalized["request_id"],
            "request_sha256": normalized["request_sha256"],
            "results": [r.to_dict() for r in all_results],
            "controls_passed": True,
            "controls": controls_dict,
            "provenance": provenance,
        }
        for field_name in OPTIONAL_IDENTITY_FIELDS:
            if field_name in normalized:
                response_for_digest[field_name] = normalized[field_name]
        resp_sha = canonical_digest(response_for_digest)

        return RewardBatchResult(
            request_id=normalized["request_id"],
            request_sha256=normalized["request_sha256"],
            results=all_results,
            controls_passed=True,
            evaluator_identity=self.evaluator_identity,
            provenance=provenance,
            controls=controls_dict,
            batch_id=normalized.get("batch_id"),
            task_id=normalized.get("task_id"),
            step=normalized.get("step"),
            policy_version=normalized.get("policy_version"),
            schema_version=PROTOCOL_SCHEMA_VERSION,
            response_sha256=resp_sha,
        )

    def close(self) -> None:
        return

    def __enter__(self) -> PropagatorRewardBackend:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
