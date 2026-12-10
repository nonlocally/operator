"""Pure-stdlib LoRA training & sampling service SDK, wire protocol, and reference engine."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Types & errors
    "EncodedTextChunk": ("nlop.service.types", "EncodedTextChunk"),
    "ImageChunk": ("nlop.service.types", "ImageChunk"),
    "ModelInput": ("nlop.service.types", "ModelInput"),
    "TensorData": ("nlop.service.types", "TensorData"),
    "Datum": ("nlop.service.types", "Datum"),
    "LoraConfig": ("nlop.service.types", "LoraConfig"),
    "AdamParams": ("nlop.service.types", "AdamParams"),
    "SamplingParams": ("nlop.service.types", "SamplingParams"),
    "ForwardBackwardOutput": ("nlop.service.types", "ForwardBackwardOutput"),
    "OptimStepResponse": ("nlop.service.types", "OptimStepResponse"),
    "SampledSequence": ("nlop.service.types", "SampledSequence"),
    "SampleResponse": ("nlop.service.types", "SampleResponse"),
    "CheckpointInfo": ("nlop.service.types", "CheckpointInfo"),
    "ServerCapabilities": ("nlop.service.types", "ServerCapabilities"),
    "LeaseContext": ("nlop.service.types", "LeaseContext"),
    "ModelMetadata": ("nlop.service.types", "ModelMetadata"),
    "SamplerMetadata": ("nlop.service.types", "SamplerMetadata"),
    "ServiceError": ("nlop.service.types", "ServiceError"),
    "ServiceAuthError": ("nlop.service.types", "ServiceAuthError"),
    "ServiceValidationError": ("nlop.service.types", "ServiceValidationError"),
    "LeaseFencedError": ("nlop.service.types", "LeaseFencedError"),
    "IdempotencyConflictError": ("nlop.service.types", "IdempotencyConflictError"),
    "SequenceOrderError": ("nlop.service.types", "SequenceOrderError"),
    "SessionEpochChangedError": ("nlop.service.types", "SessionEpochChangedError"),
    "AmbiguousCommitError": ("nlop.service.types", "AmbiguousCommitError"),
    "CommittedResultLostError": ("nlop.service.types", "CommittedResultLostError"),
    "CheckpointIntegrityError": ("nlop.service.types", "CheckpointIntegrityError"),
    "ServiceUnavailableError": ("nlop.service.types", "ServiceUnavailableError"),
    # Protocol
    "SERVICE_PROTOCOL_VERSION": ("nlop.service.protocol", "SERVICE_PROTOCOL_VERSION"),
    "HEADER_LEASE_ID": ("nlop.service.protocol", "HEADER_LEASE_ID"),
    "HEADER_FENCING_TOKEN": ("nlop.service.protocol", "HEADER_FENCING_TOKEN"),
    "HEADER_IDEMPOTENCY_KEY": ("nlop.service.protocol", "HEADER_IDEMPOTENCY_KEY"),
    "HEADER_SEQ": ("nlop.service.protocol", "HEADER_SEQ"),
    "HEADER_SESSION_EPOCH": ("nlop.service.protocol", "HEADER_SESSION_EPOCH"),
    "BlobRef": ("nlop.service.protocol", "BlobRef"),
    "canonical_digest": ("nlop.service.protocol", "canonical_digest"),
    "canonical_json": ("nlop.service.protocol", "canonical_json"),
    "dump_strict_json": ("nlop.service.protocol", "dump_strict_json"),
    "parse_strict_json": ("nlop.service.protocol", "parse_strict_json"),
    "redact_secrets": ("nlop.service.protocol", "redact_secrets"),
    # Checkpoints
    "CHECKPOINT_SCHEMA_VERSION": ("nlop.service.checkpoints", "CHECKPOINT_SCHEMA_VERSION"),
    "CheckpointStore": ("nlop.service.checkpoints", "CheckpointStore"),
    "build_checkpoint_uri": ("nlop.service.checkpoints", "build_checkpoint_uri"),
    "parse_checkpoint_uri": ("nlop.service.checkpoints", "parse_checkpoint_uri"),
    "verify_checkpoint_dir": ("nlop.service.checkpoints", "verify_checkpoint_dir"),
    "write_verified_checkpoint": ("nlop.service.checkpoints", "write_verified_checkpoint"),
    # Engines
    "TrainingBackendEngine": ("nlop.service.engine_base", "TrainingBackendEngine"),
    "ReferenceCPUEngine": ("nlop.service.engine_base", "ReferenceCPUEngine"),
    "TorchLoRAEngine": ("nlop.service.torch_engine", "TorchLoRAEngine"),
    # Server
    "LeaseFence": ("nlop.service.server", "LeaseFence"),
    "IdempotencyStore": ("nlop.service.server", "IdempotencyStore"),
    "OperatorServiceServer": ("nlop.service.server", "OperatorServiceServer"),
    # Client
    "ServiceTransport": ("nlop.service.client", "ServiceTransport"),
    "HTTPServiceTransport": ("nlop.service.client", "HTTPServiceTransport"),
    "APIFuture": ("nlop.service.client", "APIFuture"),
    "ServiceClient": ("nlop.service.client", "ServiceClient"),
    "TrainingClient": ("nlop.service.client", "TrainingClient"),
    "SamplingClient": ("nlop.service.client", "SamplingClient"),
    "RestClient": ("nlop.service.client", "RestClient"),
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
