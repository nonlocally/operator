"""Versioned, atomic file-spool exchange between GPU actor and reward evaluator."""

from __future__ import annotations

import json
import math
import time
import uuid
from pathlib import Path
from typing import Any

from nlop.rewards.client import SpoolRewardBackend
from nlop.rewards.protocol import (
    DEFAULT_MAX_REQUEST_BYTES,
    PROTOCOL_SCHEMA_VERSION,
    is_safe_id,
    is_sha256_hex,
    parse_strict_json,
    request_digest,
)
from nlop.telemetry import atomic_write_json, json_object

IDENTITY_FIELDS = ("request_id", "request_sha256", "step", "policy_version", "task_id")
MAX_REQUEST_BYTES = DEFAULT_MAX_REQUEST_BYTES

__all__ = [
    "IDENTITY_FIELDS",
    "MAX_REQUEST_BYTES",
    "SpoolRewardBackend",
    "request_digest",
    "request_rewards",
    "validate_request",
    "validate_response",
]


def validate_request(request: dict[str, Any]) -> None:
    """Validate a canonical correlated spool reward request."""
    schema_version = request.get("schema_version")
    if schema_version not in (1, PROTOCOL_SCHEMA_VERSION):
        raise ValueError("Unsupported reward protocol")
    is_legacy = schema_version == 1
    if not is_safe_id(request.get("request_id"), strict_hex=is_legacy):
        raise ValueError("Invalid reward request ID")
    if request_digest(request) != request.get("request_sha256"):
        raise ValueError("Reward request digest mismatch")
    for field in ("step", "policy_version"):
        value = request.get(field)
        if value is None and not is_legacy:
            continue
        if type(value) is not int or value < 0:
            raise ValueError(f"Invalid reward {field}")
    task_id = request.get("task_id")
    if is_legacy:
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("Missing reward task ID")
    elif task_id is not None and (not isinstance(task_id, str) or not task_id):
        raise ValueError("Invalid reward task ID")

    candidates = request.get("candidates")
    if is_legacy:
        if not isinstance(candidates, list) or not 2 <= len(candidates) <= 32:
            raise ValueError("Expected 2..32 reward candidates")
    elif not isinstance(candidates, list) or not candidates:
        raise ValueError("Expected nonempty reward candidates list")

    ids = []
    for item in candidates:
        if not isinstance(item, dict) or not isinstance(item.get("completion"), str):
            raise ValueError("Malformed reward candidate")
        identity = item.get("candidate_id")
        if not isinstance(identity, str) or not identity or len(identity) > 128:
            raise ValueError("Invalid reward candidate ID")
        ids.append(identity)
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate reward candidate IDs")


def validate_response(request: dict[str, Any], response: dict[str, Any]) -> None:
    """Validate both ``nlop-reward-v1`` and legacy correlated spool reward responses."""
    if not isinstance(response, dict):
        raise ValueError("Reward response must be a JSON object")
    for key in IDENTITY_FIELDS:
        if key in request and response.get(key) != request[key]:
            raise ValueError(f"Stale or mismatched reward response: {key}")
    if response.get("error"):
        raise RuntimeError(f"Reward conductor failed: {response['error']}")
    if response.get("fault"):
        raise RuntimeError(f"Reward conductor fault: {response['fault']}")
    if response.get("controls_passed") is False:
        raise RuntimeError("Reward response control probes failed")
    controls = response.get("controls")
    if isinstance(controls, dict) and controls.get("passed") is False:
        raise RuntimeError("Reward response control probes failed")

    expected = [item["candidate_id"] for item in request["candidates"]]
    if "results" in response and "candidates" not in response:
        rows = response.get("results")
    else:
        rows = response.get("candidates")

    if (
        not isinstance(rows, list)
        or [item.get("candidate_id") if isinstance(item, dict) else None for item in rows]
        != expected
    ):
        raise ValueError("Reward candidates missing, reordered or duplicated")
    for item in rows:
        reward = item.get("reward")
        if type(reward) not in (int, float) or not math.isfinite(reward):
            raise ValueError("Reward must be finite")
        if item.get("attribution") != "model":
            raise ValueError(
                "Only a model outcome can become a reward; unknown or measurement failure"
            )
    provenance = response.get("provenance")
    identity = provenance.get("evaluator_identity") if isinstance(provenance, dict) else None
    if not (is_sha256_hex(identity) or (isinstance(identity, dict) and bool(identity))):
        raise ValueError("Reward response lacks stable evaluator identity")


def request_rewards(
    output_dir: Path, request: dict[str, Any], *, timeout: float = 600
) -> dict[str, Any]:
    """Write a correlated spool request atomically and await its validated response."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Reward timeout must be finite and positive")
    root = Path(output_dir)
    if root.is_symlink():
        raise ValueError(f"Spool output_dir must not be a symlink: {root}")

    schema_version = request.get("schema_version", 1)
    request = {**request, "schema_version": schema_version, "request_id": uuid.uuid4().hex}
    request["request_sha256"] = request_digest(request)
    validate_request(request)
    encoded = json.dumps(
        request, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    if len(encoded) > MAX_REQUEST_BYTES:
        raise ValueError("Reward request exceeds protocol size bound")

    requests, responses = root / "reward_requests", root / "reward_responses"
    requests.mkdir(mode=0o700, parents=True, exist_ok=True)
    responses.mkdir(mode=0o700, parents=True, exist_ok=True)
    if requests.is_symlink() or responses.is_symlink():
        raise ValueError("Spool directories must not be symlinks")

    filename = f"{request['request_id']}.json"
    req_path = requests / filename
    if req_path.exists() or req_path.is_symlink():
        raise ValueError(f"Spool request path invalid or already exists: {req_path}")
    atomic_write_json(req_path, request, fsync=True)

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response_path = responses / filename
        if response_path.is_symlink():
            raise ValueError("Invalid reward response file")
        if response_path.exists():
            if not response_path.is_file() or response_path.stat().st_size > MAX_REQUEST_BYTES:
                raise ValueError("Invalid reward response file")
            raw_bytes = response_path.read_bytes()
            parsed = parse_strict_json(raw_bytes)
            if not isinstance(parsed, dict):
                raise ValueError("Invalid reward response JSON object")
            response = json_object(raw_bytes, "reward response")
            validate_response(request, response)
            return response
        time.sleep(min(0.25, max(0.0, deadline - time.monotonic())))
    raise TimeoutError(f"No reward response within {timeout}s for {request['request_id']}")
