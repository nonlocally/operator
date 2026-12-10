"""Pure-stdlib integration layer bridging ``nlop`` with ``nonlocally/propagator`` and ``gpu-mux``."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Client, config, security, and archive helpers
    "MAX_INPUT_BLOB_BYTES": ("nlop.propagator.client", "MAX_INPUT_BLOB_BYTES"),
    "MAX_BLOB_BYTES": ("nlop.propagator.client", "MAX_BLOB_BYTES"),
    "DEFAULT_MAX_ARTIFACT_BYTES": ("nlop.propagator.client", "DEFAULT_MAX_ARTIFACT_BYTES"),
    "MAX_BLOB_FILES": ("nlop.propagator.client", "MAX_BLOB_FILES"),
    "DATA_CLASSIFICATIONS": ("nlop.propagator.client", "DATA_CLASSIFICATIONS"),
    "LAB_LOCAL_BACKENDS": ("nlop.propagator.client", "LAB_LOCAL_BACKENDS"),
    "TERMINAL_JOB_STATES": ("nlop.propagator.client", "TERMINAL_JOB_STATES"),
    "PropagatorError": ("nlop.propagator.client", "PropagatorError"),
    "PropagatorAuthError": ("nlop.propagator.client", "PropagatorAuthError"),
    "PropagatorPolicyError": ("nlop.propagator.client", "PropagatorPolicyError"),
    "PropagatorApiError": ("nlop.propagator.client", "PropagatorApiError"),
    "BlobArchiveError": ("nlop.propagator.client", "BlobArchiveError"),
    "HttpResponse": ("nlop.propagator.client", "HttpResponse"),
    "PropagatorConfig": ("nlop.propagator.client", "PropagatorConfig"),
    "PropagatorClient": ("nlop.propagator.client", "PropagatorClient"),
    "scrub_secrets": ("nlop.propagator.client", "scrub_secrets"),
    "default_api_key_file": ("nlop.propagator.client", "default_api_key_file"),
    "read_api_key_file": ("nlop.propagator.client", "read_api_key_file"),
    "ro_cache_mount_path": ("nlop.propagator.client", "ro_cache_mount_path"),
    "assert_no_secrets_in_env": ("nlop.propagator.client", "assert_no_secrets_in_env"),
    "validate_env_mapping": ("nlop.propagator.client", "validate_env_mapping"),
    "validate_zone_backend_pairing": ("nlop.propagator.client", "validate_zone_backend_pairing"),
    "validate_data_classification": ("nlop.propagator.client", "validate_data_classification"),
    "validate_blob_transfer_target": ("nlop.propagator.client", "validate_blob_transfer_target"),
    "is_same_origin": ("nlop.propagator.client", "is_same_origin"),
    "pack_directory_tar_gz": ("nlop.propagator.client", "pack_directory_tar_gz"),
    "pack_bytes_mapping_tar_gz": ("nlop.propagator.client", "pack_bytes_mapping_tar_gz"),
    "unpack_tar_gz_safe": ("nlop.propagator.client", "unpack_tar_gz_safe"),
    "extract_tar_gz_to_dict": ("nlop.propagator.client", "extract_tar_gz_to_dict"),
    # Session transport
    "DEFAULT_MAX_RPC_BODY_BYTES": (
        "nlop.propagator.session_transport",
        "DEFAULT_MAX_RPC_BODY_BYTES",
    ),
    "SessionTransportError": ("nlop.propagator.session_transport", "SessionTransportError"),
    "MissingIdempotencyKeyError": (
        "nlop.propagator.session_transport",
        "MissingIdempotencyKeyError",
    ),
    "SessionConflictError": ("nlop.propagator.session_transport", "SessionConflictError"),
    "SessionLeaseFencedError": ("nlop.propagator.session_transport", "SessionLeaseFencedError"),
    "SessionEpochChangedError": ("nlop.propagator.session_transport", "SessionEpochChangedError"),
    "SessionSequenceError": ("nlop.propagator.session_transport", "SessionSequenceError"),
    "PropagatorSessionConfig": ("nlop.propagator.session_transport", "PropagatorSessionConfig"),
    "PropagatorSessionLease": ("nlop.propagator.session_transport", "PropagatorSessionLease"),
    "PropagatorSessionTransport": (
        "nlop.propagator.session_transport",
        "PropagatorSessionTransport",
    ),
    "map_rest_to_rpc": ("nlop.propagator.session_transport", "map_rest_to_rpc"),
    # Remote fail-closed reward backend
    "PROPAGATOR_INFRA_FAILURE_REASONS": (
        "nlop.propagator.reward_backend",
        "PROPAGATOR_INFRA_FAILURE_REASONS",
    ),
    "PropagatorRewardConfig": ("nlop.propagator.reward_backend", "PropagatorRewardConfig"),
    "PropagatorRewardBackend": ("nlop.propagator.reward_backend", "PropagatorRewardBackend"),
    "build_verifier_entrypoint_script": (
        "nlop.propagator.reward_backend",
        "build_verifier_entrypoint_script",
    ),
    "parse_verifier_output": ("nlop.propagator.reward_backend", "parse_verifier_output"),
    # Workflow submission runner
    "WorkflowRunConfig": ("nlop.propagator.workflow_runner", "WorkflowRunConfig"),
    "WorkflowRunResult": ("nlop.propagator.workflow_runner", "WorkflowRunResult"),
    "PropagatorWorkflowRunner": ("nlop.propagator.workflow_runner", "PropagatorWorkflowRunner"),
    # Verified LoRA handoff & GPU yield guard
    "VALID_YIELD_MODES": ("nlop.propagator.mux_handoff", "VALID_YIELD_MODES"),
    "MuxError": ("nlop.propagator.mux_handoff", "MuxError"),
    "MuxConfigError": ("nlop.propagator.mux_handoff", "MuxConfigError"),
    "AdapterVerificationError": ("nlop.propagator.mux_handoff", "AdapterVerificationError"),
    "GpuYieldError": ("nlop.propagator.mux_handoff", "GpuYieldError"),
    "MuxAdminConfig": ("nlop.propagator.mux_handoff", "MuxAdminConfig"),
    "MuxAdapterPublisher": ("nlop.propagator.mux_handoff", "MuxAdapterPublisher"),
    "GpuYieldState": ("nlop.propagator.mux_handoff", "GpuYieldState"),
    "GpuYieldGuard": ("nlop.propagator.mux_handoff", "GpuYieldGuard"),
    "verify_adapter_directory": ("nlop.propagator.mux_handoff", "verify_adapter_directory"),
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _LAZY_EXPORTS[name]
    module = importlib.import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
