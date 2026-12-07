"""Pure-stdlib reward protocol types, strict JSON codecs, digests, and fault hierarchy."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import math
import re
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from nlop.telemetry import normalize_json_value

PROTOCOL_SCHEMA_VERSION = "nlop-reward-v1"
FAULT_POLICY_ABORT_NEVER_ZERO = "abort_never_zero"
VALID_FAULT_POLICIES = (FAULT_POLICY_ABORT_NEVER_ZERO,)
DEFAULT_MAX_REQUEST_BYTES = 4 * 1024 * 1024
MIN_NON_LOOPBACK_TOKEN_LEN = 16
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
OPTIONAL_IDENTITY_FIELDS = ("batch_id", "task_id", "step", "policy_version")

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_HEX_32_RE = re.compile(r"^[a-f0-9]{32}$")


class RewardError(RuntimeError):
    """Base exception for all ``nlop.rewards`` protocol and execution errors."""


class RewardRequestError(RewardError, ValueError):
    """Malformed or invalid score request (maps to HTTP 400 / 411 / 413)."""


class RewardConfigError(RewardError, ValueError):
    """Invalid server, client, backend, or control-probe configuration."""


class RewardMeasurementFault(RewardError):
    """Evaluator, reference, control, or transport fault (HTTP 503, never 0.0)."""

    def __init__(
        self,
        kind: str,
        message: str | None = None,
        *,
        details: Mapping[str, Any] | None = None,
        http_status: int | None = None,
    ) -> None:
        self.kind = str(kind)
        self.details = dict(details or {})
        self.http_status = http_status
        if message is not None:
            rendered = message
        elif self.details:
            rendered = (
                f"{self.kind} fault: "
                f"{json.dumps(normalize_json_value(self.details), sort_keys=True, default=str)}"
            )
        else:
            rendered = f"{self.kind} fault"
        super().__init__(rendered)


class RewardSourceError(RewardError):
    """Fatal evaluator identity drift, missing provenance, or auth failure (HTTP 500 / 401)."""


class RewardSessionError(RewardError):
    """Session lifecycle error (unknown -> HTTP 404, closed/expired -> HTTP 410)."""

    def __init__(
        self,
        message: str,
        *,
        http_status: int = 404,
        kind: str = "session_not_found",
        session_id: str | None = None,
    ) -> None:
        self.http_status = int(http_status)
        self.kind = str(kind)
        self.session_id = session_id
        super().__init__(message)


def is_sha256_hex(value: Any) -> bool:
    """Return ``True`` when ``value`` is a lowercase 64-hex SHA-256 digest."""
    return isinstance(value, str) and bool(_SHA256_HEX_RE.fullmatch(value))


def is_loopback_host(host: str | None) -> bool:
    """Return ``True`` when ``host`` is ``localhost`` or a canonical IPv4/IPv6 loopback address."""
    if not isinstance(host, str) or not host.strip():
        return False
    cleaned = host.strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    if cleaned.lower() == "localhost" or cleaned in LOOPBACK_HOSTS:
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def is_safe_id(value: Any, *, strict_hex: bool = False) -> bool:
    """Return ``True`` when ``value`` is a safe path-component request identifier."""
    if not isinstance(value, str) or not value or value.startswith(".") or ".." in value:
        return False
    pattern = _HEX_32_RE if strict_hex else _SAFE_ID_RE
    return bool(pattern.fullmatch(value))


def _reject_nonfinite(constant: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {constant}")


def parse_strict_json(raw: bytes | bytearray | str) -> Any:
    """Decode UTF-8 JSON while strictly rejecting ``NaN``, ``Infinity``, and ``-Infinity``."""
    try:
        text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw
        if not isinstance(text, str):
            raise TypeError(f"Expected bytes or str, got {type(raw).__name__}")
        return json.loads(text, parse_constant=_reject_nonfinite)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError, RecursionError) as exc:
        raise RewardRequestError(f"Invalid strict JSON payload: {exc}") from exc


def canonical_json(value: Any) -> str:
    """Render deterministic finite UTF-8 JSON with ``allow_nan=False``."""
    return json.dumps(
        normalize_json_value(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def dump_strict_json(value: Any, *, indent: int | None = None) -> bytes:
    """Serialize ``value`` to strict finite JSON bytes ending in a newline."""
    rendered = json.dumps(
        normalize_json_value(value),
        sort_keys=True,
        indent=indent,
        allow_nan=False,
    )
    return (rendered + "\n").encode("utf-8")


def canonical_digest(value: Any) -> str:
    """Return the SHA-256 hex digest of ``canonical_json(value)``."""
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def request_digest(request: Mapping[str, Any]) -> str:
    """Return the canonical SHA-256 digest of a score request ignoring ``request_sha256``."""
    body = {key: value for key, value in request.items() if key != "request_sha256"}
    return canonical_digest(body)


def _validate_finite_float(value: Any, label: str, error_cls: type[Exception]) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise error_cls(f"{label} must be a finite number, got {type(value).__name__}")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise error_cls(f"{label} must be finite, got {value!r}")
    return numeric


@dataclass(frozen=True)
class RewardCandidate:
    """One candidate completion submitted to a reward evaluator."""

    candidate_id: str
    completion: str
    task_id: str | None = None
    prompt: str | None = None
    metadata: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_id, str) or not self.candidate_id.strip():
            raise RewardRequestError("candidate_id must be a non-empty string")
        if not isinstance(self.completion, str):
            raise RewardRequestError("completion must be a string")
        if self.task_id is not None and (not isinstance(self.task_id, str) or not self.task_id):
            raise RewardRequestError("task_id must be a non-empty string when provided")
        if self.prompt is not None and not isinstance(self.prompt, str):
            raise RewardRequestError("prompt must be a string when provided")
        if self.metadata is not None and not isinstance(self.metadata, Mapping):
            raise RewardRequestError("metadata must be a mapping when provided")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "candidate_id": self.candidate_id,
            "completion": self.completion,
        }
        if self.task_id is not None:
            payload["task_id"] = self.task_id
        if self.prompt is not None:
            payload["prompt"] = self.prompt
        if self.metadata is not None:
            payload["metadata"] = normalize_json_value(dict(self.metadata))
        return payload

    def __getitem__(self, key: str) -> Any:
        if key in {"candidate_id", "completion", "task_id", "prompt", "metadata"}:
            return getattr(self, key)
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        if key in {"candidate_id", "completion", "task_id", "prompt", "metadata"}:
            value = getattr(self, key)
            return default if value is None else value
        return default

    def __contains__(self, key: object) -> bool:
        return key in {"candidate_id", "completion", "task_id", "prompt", "metadata"}


@dataclass(frozen=True)
class RewardCandidateResult:
    """Verified per-candidate evaluation result."""

    candidate_id: str
    reward: float
    passed: bool
    status: str = "ok"
    attribution: str = "model"
    metrics: dict[str, float] = field(default_factory=dict)
    error: str | None = None
    latency_seconds: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_id, str) or not self.candidate_id:
            raise RewardMeasurementFault("evaluator", "Result candidate_id must be non-empty")
        if self.attribution != "model":
            raise RewardMeasurementFault(
                str(self.attribution),
                f"Non-model attribution {self.attribution!r} for candidate {self.candidate_id!r}",
                details={"candidate_id": self.candidate_id, "attribution": self.attribution},
            )
        reward = _validate_finite_float(self.reward, "reward", RewardMeasurementFault)
        object.__setattr__(self, "reward", reward)
        if not isinstance(self.passed, bool):
            raise RewardMeasurementFault("evaluator", "Result 'passed' must be a boolean")
        if not isinstance(self.status, str) or not self.status:
            raise RewardMeasurementFault("evaluator", "Result 'status' must be a non-empty string")
        clean_metrics: dict[str, float] = {}
        for key, value in dict(self.metrics).items():
            clean_metrics[str(key)] = _validate_finite_float(
                value, f"metrics[{key!r}]", RewardMeasurementFault
            )
        object.__setattr__(self, "metrics", clean_metrics)
        if self.latency_seconds is not None:
            latency = _validate_finite_float(
                self.latency_seconds, "latency_seconds", RewardMeasurementFault
            )
            object.__setattr__(self, "latency_seconds", latency)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "candidate_id": self.candidate_id,
            "reward": self.reward,
            "passed": self.passed,
            "status": self.status,
            "attribution": self.attribution,
            "metrics": dict(self.metrics),
        }
        if self.error is not None:
            payload["error"] = self.error
        if self.latency_seconds is not None:
            payload["latency_seconds"] = self.latency_seconds
        return payload

    @classmethod
    def from_mapping(
        cls,
        raw: Mapping[str, Any],
        *,
        expected_candidate_id: str | None = None,
    ) -> RewardCandidateResult:
        if not isinstance(raw, Mapping):
            raise RewardMeasurementFault("evaluator", "Candidate result must be a mapping")
        cid = raw.get("candidate_id")
        if not isinstance(cid, str) or not cid:
            raise RewardMeasurementFault("evaluator", "Candidate result missing candidate_id")
        if expected_candidate_id is not None and cid != expected_candidate_id:
            raise RewardMeasurementFault(
                "evaluator",
                f"Candidate ID mismatch: expected {expected_candidate_id!r}, got {cid!r}",
                details={"expected": expected_candidate_id, "observed": cid},
            )
        attribution = raw.get("attribution", "model")
        if attribution != "model":
            raise RewardMeasurementFault(
                str(attribution),
                details={
                    "candidate_id": cid,
                    "attribution": attribution,
                    "status": raw.get("status"),
                    "error": raw.get("error"),
                },
            )
        raw_reward = raw.get("reward")
        reward = _validate_finite_float(
            raw_reward,
            f"results[{cid!r}].reward",
            lambda msg: RewardMeasurementFault("evaluator", msg, details={"candidate_id": cid}),
        )
        passed = raw.get("passed")
        if not isinstance(passed, bool):
            raise RewardMeasurementFault(
                "evaluator",
                f"results[{cid!r}].passed must be a boolean",
                details={"candidate_id": cid},
            )
        status = raw.get("status", "ok")
        if not isinstance(status, str) or not status:
            raise RewardMeasurementFault(
                "evaluator",
                f"results[{cid!r}].status must be a non-empty string",
                details={"candidate_id": cid},
            )
        raw_metrics = raw.get("metrics", {})
        if raw_metrics is None:
            raw_metrics = {}
        if not isinstance(raw_metrics, Mapping):
            raise RewardMeasurementFault(
                "evaluator",
                f"results[{cid!r}].metrics must be a mapping",
                details={"candidate_id": cid},
            )
        metrics: dict[str, float] = {}
        for k, v in raw_metrics.items():
            metrics[str(k)] = _validate_finite_float(
                v,
                f"results[{cid!r}].metrics[{k!r}]",
                lambda msg: RewardMeasurementFault("evaluator", msg, details={"candidate_id": cid}),
            )
        error = raw.get("error")
        if error is not None and not isinstance(error, str):
            error = str(error)
        latency = raw.get("latency_seconds")
        if latency is not None:
            latency = _validate_finite_float(
                latency,
                f"results[{cid!r}].latency_seconds",
                lambda msg: RewardMeasurementFault("evaluator", msg, details={"candidate_id": cid}),
            )
        return cls(
            candidate_id=cid,
            reward=reward,
            passed=passed,
            status=status,
            attribution="model",
            metrics=metrics,
            error=error,
            latency_seconds=latency,
        )


@dataclass(frozen=True)
class ControlProbe:
    """Canonical positive or negative control probe executed on every scored batch."""

    name: str
    completion: str
    expect_passed: bool = True
    task_id: str | None = None
    prompt: str | None = None
    metadata: Mapping[str, Any] | None = None
    expected_status: str | tuple[str, ...] | None = None
    min_reward: float | None = None
    max_reward: float | None = None
    exact_reward: float | None = None
    expected_attribution: str = "model"
    check: Callable[[RewardCandidateResult], bool | str | None] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise RewardConfigError("ControlProbe.name must be a non-empty string")
        if not isinstance(self.completion, str):
            raise RewardConfigError(f"ControlProbe {self.name!r} completion must be a string")
        if not isinstance(self.expect_passed, bool):
            raise RewardConfigError(f"ControlProbe {self.name!r} expect_passed must be bool")
        if self.task_id is not None and (not isinstance(self.task_id, str) or not self.task_id):
            raise RewardConfigError(
                f"ControlProbe {self.name!r} task_id must be a non-empty string when provided"
            )
        if self.prompt is not None and not isinstance(self.prompt, str):
            raise RewardConfigError(f"ControlProbe {self.name!r} prompt must be a string")
        if self.metadata is not None and not isinstance(self.metadata, Mapping):
            raise RewardConfigError(f"ControlProbe {self.name!r} metadata must be a mapping")
        if self.expected_status is not None:
            if isinstance(self.expected_status, str):
                if not self.expected_status:
                    raise RewardConfigError(
                        f"ControlProbe {self.name!r} expected_status cannot be empty"
                    )
            elif isinstance(self.expected_status, tuple) and self.expected_status:
                if not all(isinstance(s, str) and s for s in self.expected_status):
                    raise RewardConfigError(
                        f"ControlProbe {self.name!r} expected_status tuple entries must be strings"
                    )
            else:
                raise RewardConfigError(
                    f"ControlProbe {self.name!r} expected_status must be str or non-empty tuple"
                )
        for field_name in ("min_reward", "max_reward", "exact_reward"):
            val = getattr(self, field_name)
            if val is not None:
                object.__setattr__(
                    self,
                    field_name,
                    _validate_finite_float(
                        val, f"ControlProbe({self.name!r}).{field_name}", RewardConfigError
                    ),
                )
        if (
            self.min_reward is not None
            and self.max_reward is not None
            and self.min_reward > self.max_reward
        ):
            raise RewardConfigError(f"ControlProbe {self.name!r} has min_reward > max_reward")
        if not isinstance(self.expected_attribution, str) or not self.expected_attribution:
            raise RewardConfigError(
                f"ControlProbe {self.name!r} expected_attribution must be a non-empty string"
            )
        if self.check is not None and not callable(self.check):
            raise RewardConfigError(f"ControlProbe {self.name!r} check must be callable")

    def to_candidate(self, *, candidate_id: str | None = None) -> RewardCandidate:
        return RewardCandidate(
            candidate_id=candidate_id or f"__control__:{self.name}",
            completion=self.completion,
            task_id=self.task_id,
            prompt=self.prompt,
            metadata=self.metadata,
        )

    def to_candidate_dict(self, *, candidate_id: str | None = None) -> dict[str, Any]:
        return self.to_candidate(candidate_id=candidate_id).to_dict()

    def descriptor(self) -> dict[str, Any]:
        """Return a deterministic JSON-safe descriptor for ``evaluator_identity``."""
        desc: dict[str, Any] = {
            "name": self.name,
            "completion": self.completion,
            "expect_passed": self.expect_passed,
            "task_id": self.task_id,
            "prompt": self.prompt,
            "metadata": normalize_json_value(dict(self.metadata)) if self.metadata else None,
            "expected_status": (
                list(self.expected_status)
                if isinstance(self.expected_status, tuple)
                else self.expected_status
            ),
            "min_reward": self.min_reward,
            "max_reward": self.max_reward,
            "exact_reward": self.exact_reward,
            "expected_attribution": self.expected_attribution,
        }
        if self.check is not None:
            desc["check_name"] = getattr(self.check, "__qualname__", type(self.check).__name__)
        return desc

    def evaluate_result(self, result: RewardCandidateResult) -> list[str]:
        """Validate ``result`` against all probe expectations, returning failure reasons."""
        reasons: list[str] = []
        if result.attribution != self.expected_attribution:
            reasons.append(
                f"attribution expected {self.expected_attribution!r}, got {result.attribution!r}"
            )
        if (
            isinstance(result.reward, bool)
            or not isinstance(result.reward, (int, float))
            or not math.isfinite(result.reward)
        ):
            reasons.append(f"non-finite reward {result.reward!r}")
            return reasons
        if result.passed is not self.expect_passed:
            reasons.append(f"passed expected {self.expect_passed!r}, got {result.passed!r}")
        if self.expected_status is not None:
            allowed = (
                (self.expected_status,)
                if isinstance(self.expected_status, str)
                else self.expected_status
            )
            if result.status not in allowed:
                reasons.append(f"status expected one of {allowed!r}, got {result.status!r}")
        if self.min_reward is not None and result.reward < self.min_reward:
            reasons.append(f"reward {result.reward} < min_reward {self.min_reward}")
        if self.max_reward is not None and result.reward > self.max_reward:
            reasons.append(f"reward {result.reward} > max_reward {self.max_reward}")
        if self.exact_reward is not None and not math.isclose(
            result.reward, self.exact_reward, rel_tol=1e-9, abs_tol=1e-12
        ):
            reasons.append(f"reward {result.reward} != exact_reward {self.exact_reward}")
        if self.check is not None:
            try:
                verdict = self.check(result)
            except Exception as exc:  # noqa: BLE001
                reasons.append(f"check raised {type(exc).__name__}: {exc}")
            else:
                if verdict is False:
                    reasons.append("custom check returned False")
                elif isinstance(verdict, str) and verdict:
                    reasons.append(verdict)
        return reasons


ControlProbeSpec = ControlProbe


@dataclass(frozen=True)
class RewardBatchResult:
    """Verified batch evaluation response."""

    request_id: str
    request_sha256: str
    results: tuple[RewardCandidateResult, ...]
    controls_passed: bool
    evaluator_identity: str
    provenance: dict[str, Any]
    controls: dict[str, Any] = field(default_factory=dict)
    batch_id: str | None = None
    task_id: str | None = None
    step: int | None = None
    policy_version: int | None = None
    schema_version: str = PROTOCOL_SCHEMA_VERSION
    response_sha256: str = ""

    @property
    def rewards(self) -> list[float]:
        return [item.reward for item in self.results]

    @property
    def passed(self) -> list[bool]:
        return [item.passed for item in self.results]

    @property
    def statuses(self) -> list[str]:
        return [item.status for item in self.results]

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "request_id": self.request_id,
            "request_sha256": self.request_sha256,
            "results": [item.to_dict() for item in self.results],
            "controls_passed": self.controls_passed,
            "controls": dict(self.controls),
            "provenance": dict(self.provenance),
        }
        if self.batch_id is not None:
            payload["batch_id"] = self.batch_id
        if self.task_id is not None:
            payload["task_id"] = self.task_id
        if self.step is not None:
            payload["step"] = self.step
        if self.policy_version is not None:
            payload["policy_version"] = self.policy_version
        if self.response_sha256:
            payload["response_sha256"] = self.response_sha256
        return payload


@runtime_checkable
class RewardBackend(Protocol):
    """Domain-agnostic reward backend protocol consumed by RL trainers."""

    def score_batch(
        self,
        items: Sequence[RewardCandidate | Mapping[str, Any]],
        **kwargs: Any,
    ) -> RewardBatchResult: ...


def normalize_score_request(payload: Any, *, require_digest: bool = False) -> dict[str, Any]:
    """Validate and normalize a score request, checking fields before ``request_sha256``."""
    if not isinstance(payload, Mapping):
        raise RewardRequestError("score request must be a JSON object")

    raw_request_id = payload.get("request_id")
    if raw_request_id is None:
        if require_digest:
            raise RewardRequestError("request_id must be a non-empty string")
        request_id = uuid.uuid4().hex
    elif isinstance(raw_request_id, str) and raw_request_id.strip():
        if (
            raw_request_id.startswith(".")
            or ".." in raw_request_id
            or "/" in raw_request_id
            or "\\" in raw_request_id
        ):
            raise RewardRequestError(f"Unsafe request_id: {raw_request_id!r}")
        request_id = raw_request_id
    else:
        raise RewardRequestError("request_id must be a non-empty string")

    normalized: dict[str, Any] = {"request_id": request_id}

    top_task_id = payload.get("task_id")
    if top_task_id is not None:
        if not isinstance(top_task_id, str) or not top_task_id.strip():
            raise RewardRequestError("task_id must be a non-empty string when provided")
        normalized["task_id"] = top_task_id

    batch_id = payload.get("batch_id")
    if batch_id is not None:
        if not isinstance(batch_id, str) or not batch_id.strip():
            raise RewardRequestError("batch_id must be a non-empty string when provided")
        normalized["batch_id"] = batch_id

    for int_field in ("step", "policy_version"):
        if int_field in payload and payload[int_field] is not None:
            val = payload[int_field]
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise RewardRequestError(f"{int_field} must be a non-negative integer")
            normalized[int_field] = val

    if "schema_version" in payload and payload["schema_version"] is not None:
        sv = payload["schema_version"]
        if not isinstance(sv, str) or not sv.strip():
            raise RewardRequestError("schema_version must be a non-empty string")
        normalized["schema_version"] = sv

    if "session_id" in payload and payload["session_id"] is not None:
        sid = payload["session_id"]
        if not isinstance(sid, str) or not sid.strip() or not is_safe_id(sid):
            raise RewardRequestError("session_id must be a non-empty safe string when provided")
        normalized["session_id"] = sid

    candidates = payload.get("candidates")
    if (
        not isinstance(candidates, Sequence)
        or isinstance(candidates, (str, bytes, bytearray))
        or len(candidates) == 0
    ):
        raise RewardRequestError("candidates must be a non-empty list")

    seen_ids: set[str] = set()
    norm_candidates: list[dict[str, Any]] = []
    for idx, item in enumerate(candidates):
        if isinstance(item, RewardCandidate):
            item_map: Mapping[str, Any] = item.to_dict()
        elif isinstance(item, Mapping):
            item_map = item
        else:
            raise RewardRequestError(f"candidates[{idx}] must be an object or RewardCandidate")
        cid = item_map.get("candidate_id")
        comp = item_map.get("completion")
        if not isinstance(cid, str) or not cid.strip():
            raise RewardRequestError(f"candidates[{idx}].candidate_id must be a non-empty string")
        if cid.startswith("__control__:"):
            raise RewardRequestError(
                f"candidates[{idx}].candidate_id uses reserved '__control__:' prefix"
            )
        if cid in seen_ids:
            raise RewardRequestError(f"Duplicate candidate_id {cid!r} in candidates")
        seen_ids.add(cid)
        if not isinstance(comp, str):
            raise RewardRequestError(f"candidates[{idx}].completion must be a string")

        entry: dict[str, Any] = {"candidate_id": cid, "completion": comp}
        cand_task = item_map.get("task_id")
        if cand_task is not None:
            if not isinstance(cand_task, str) or not cand_task.strip():
                raise RewardRequestError(
                    f"candidates[{idx}].task_id must be a non-empty string when provided"
                )
            entry["task_id"] = cand_task
        cand_prompt = item_map.get("prompt")
        if cand_prompt is not None:
            if not isinstance(cand_prompt, str):
                raise RewardRequestError(f"candidates[{idx}].prompt must be a string when provided")
            entry["prompt"] = cand_prompt
        cand_meta = item_map.get("metadata")
        if cand_meta is not None:
            if not isinstance(cand_meta, Mapping):
                raise RewardRequestError(
                    f"candidates[{idx}].metadata must be a mapping when provided"
                )
            try:
                entry["metadata"] = normalize_json_value(dict(cand_meta))
            except (ValueError, TypeError, RecursionError) as exc:
                raise RewardRequestError(
                    f"candidates[{idx}].metadata contains invalid or deeply nested JSON: {exc}"
                ) from exc
        norm_candidates.append(entry)

    normalized["candidates"] = norm_candidates

    # Reject non-finite floats or non-JSON-serializable objects in metadata before digest check.
    try:
        canonical_json(normalized)
    except (ValueError, TypeError, RecursionError) as exc:
        raise RewardRequestError(
            f"Score request contains non-finite or invalid JSON data: {exc}"
        ) from exc

    raw_digest = payload.get("request_sha256")
    if raw_digest is not None:
        if not is_sha256_hex(raw_digest):
            raise RewardRequestError("request_sha256 must be a 64-character lowercase SHA-256 hex")
        try:
            expected = request_digest(payload)
        except (ValueError, TypeError, RecursionError) as exc:
            raise RewardRequestError(
                f"Score request contains non-finite or invalid JSON data: {exc}"
            ) from exc
        if raw_digest != expected:
            raise RewardRequestError(
                f"request_sha256 mismatch: expected {expected}, got {raw_digest}"
            )
        normalized["request_sha256"] = raw_digest
    elif require_digest:
        raise RewardRequestError("request_sha256 is required")
    else:
        normalized["request_sha256"] = request_digest(normalized)

    return normalized


def validate_request(request: Any) -> dict[str, Any]:
    """Strictly validate a canonical score request requiring ``request_sha256``."""
    return normalize_score_request(request, require_digest=True)


def validate_provenance(response: Mapping[str, Any]) -> str:
    """Validate that ``response.provenance.evaluator_identity`` is a 64-hex SHA-256 digest."""
    provenance = response.get("provenance")
    if not isinstance(provenance, Mapping):
        raise RewardSourceError("Reward response lacks provenance mapping")
    identity = provenance.get("evaluator_identity")
    if not is_sha256_hex(identity):
        raise RewardSourceError(
            "Reward response provenance.evaluator_identity must be a 64-hex SHA-256 digest"
        )
    return identity


def validate_response(request: Mapping[str, Any], response: Any) -> RewardBatchResult:
    """Fail-closed validation of a reward server/spool response against its request."""
    if not isinstance(response, Mapping):
        raise RewardMeasurementFault("protocol", "Reward response must be a JSON object")

    if response.get("request_id") != request.get("request_id"):
        raise RewardMeasurementFault(
            "evaluator",
            "Response request_id mismatch",
            details={"expected": request.get("request_id"), "observed": response.get("request_id")},
        )
    if "request_sha256" in request and response.get("request_sha256") != request.get(
        "request_sha256"
    ):
        raise RewardMeasurementFault(
            "evaluator",
            "Response request_sha256 mismatch",
            details={
                "expected": request.get("request_sha256"),
                "observed": response.get("request_sha256"),
            },
        )
    for field_name in OPTIONAL_IDENTITY_FIELDS:
        if field_name in request and response.get(field_name) != request.get(field_name):
            raise RewardMeasurementFault(
                "evaluator",
                f"Response identity field {field_name!r} mismatch",
                details={
                    "field": field_name,
                    "expected": request.get(field_name),
                    "observed": response.get(field_name),
                },
            )

    if response.get("controls_passed") is not True:
        raise RewardMeasurementFault(
            "control",
            "Reward response controls_passed is not True",
            details={"controls_passed": response.get("controls_passed")},
        )
    controls = response.get("controls")
    if controls is not None:
        if not isinstance(controls, Mapping) or controls.get("passed") is not True:
            raise RewardMeasurementFault("control", "Reward response controls.passed is not True")

    raw_results = response.get("results")
    expected_ids = [item["candidate_id"] for item in request["candidates"]]
    if not isinstance(raw_results, list) or len(raw_results) != len(expected_ids):
        raise RewardMeasurementFault(
            "evaluator",
            "Candidate result count mismatch",
            details={
                "expected": len(expected_ids),
                "observed": len(raw_results) if isinstance(raw_results, list) else None,
            },
        )

    parsed_results = tuple(
        RewardCandidateResult.from_mapping(row, expected_candidate_id=expected_id)
        for expected_id, row in zip(expected_ids, raw_results)
    )

    evaluator_identity = validate_provenance(response)

    response_sha256 = response.get("response_sha256", "")
    if response_sha256:
        if not is_sha256_hex(response_sha256):
            raise RewardMeasurementFault("evaluator", "Malformed response_sha256 digest")
        expected_resp_sha = canonical_digest(
            {k: v for k, v in response.items() if k != "response_sha256"}
        )
        if response_sha256 != expected_resp_sha:
            raise RewardMeasurementFault(
                "evaluator",
                "response_sha256 verification failed",
                details={"expected": expected_resp_sha, "observed": response_sha256},
            )

    return RewardBatchResult(
        request_id=str(response["request_id"]),
        request_sha256=str(response.get("request_sha256") or request.get("request_sha256", "")),
        results=parsed_results,
        controls_passed=True,
        evaluator_identity=evaluator_identity,
        provenance=dict(response["provenance"]),
        controls=dict(controls) if isinstance(controls, Mapping) else {"passed": True},
        batch_id=response.get("batch_id"),
        task_id=response.get("task_id"),
        step=response.get("step"),
        policy_version=response.get("policy_version"),
        schema_version=str(response.get("schema_version", PROTOCOL_SCHEMA_VERSION)),
        response_sha256=str(response_sha256),
    )


def normalize_open_session_request(payload: Any) -> dict[str, Any]:
    """Validate and normalize a ``POST /open_session`` JSON request."""
    if payload is None:
        payload_map: Mapping[str, Any] = {}
    elif isinstance(payload, Mapping):
        payload_map = payload
    else:
        raise RewardRequestError("open_session request must be a JSON object")

    raw_sid = payload_map.get("session_id")
    if raw_sid is None:
        session_id = uuid.uuid4().hex
    elif isinstance(raw_sid, str) and raw_sid.strip() and is_safe_id(raw_sid):
        session_id = raw_sid
    else:
        raise RewardRequestError("session_id must be a non-empty safe string when provided")

    normalized: dict[str, Any] = {"session_id": session_id}

    task_id = payload_map.get("task_id")
    if task_id is not None:
        if not isinstance(task_id, str) or not task_id.strip():
            raise RewardRequestError("task_id must be a non-empty string when provided")
        normalized["task_id"] = task_id

    raw_meta = payload_map.get("metadata")
    if raw_meta is not None:
        if not isinstance(raw_meta, Mapping):
            raise RewardRequestError("metadata must be a mapping when provided")
        try:
            norm_meta = normalize_json_value(dict(raw_meta))
            canonical_json(norm_meta)
        except (ValueError, TypeError, RecursionError) as exc:
            raise RewardRequestError(
                f"metadata contains non-finite or invalid JSON data: {exc}"
            ) from exc
        normalized["metadata"] = norm_meta

    raw_ttl = payload_map.get("ttl_seconds")
    if raw_ttl is not None:
        ttl = _validate_finite_float(raw_ttl, "ttl_seconds", RewardRequestError)
        if ttl <= 0:
            raise RewardRequestError("ttl_seconds must be positive when provided")
        normalized["ttl_seconds"] = ttl

    return normalized


def normalize_close_session_request(payload: Any) -> dict[str, Any]:
    """Validate and normalize a ``POST /close_session`` JSON request."""
    if not isinstance(payload, Mapping):
        raise RewardRequestError("close_session request must be a JSON object")
    raw_sid = payload.get("session_id")
    if not isinstance(raw_sid, str) or not raw_sid.strip() or not is_safe_id(raw_sid):
        raise RewardRequestError("session_id must be a non-empty safe string")
    return {"session_id": raw_sid}


def normalize_tool_request(payload: Any) -> dict[str, Any]:
    """Validate and normalize a ``POST /execute_tool`` JSON request."""
    if not isinstance(payload, Mapping):
        raise RewardRequestError("tool execution request must be a JSON object")
    tool_name = payload.get("tool_name")
    if not isinstance(tool_name, str) or not tool_name.strip():
        raise RewardRequestError("tool_name must be a non-empty string")
    raw_args = payload.get("args")
    if not isinstance(raw_args, Mapping):
        raise RewardRequestError("args must be a JSON object")
    task_id = payload.get("task_id")
    if not isinstance(task_id, str) or not task_id.strip():
        raise RewardRequestError("task_id must be a non-empty string")
    turn = payload.get("turn")
    if isinstance(turn, bool) or not isinstance(turn, int) or turn < 0:
        raise RewardRequestError("turn must be a non-negative integer")
    try:
        norm_args = normalize_json_value(dict(raw_args))
        canonical_json(norm_args)
    except (ValueError, TypeError, RecursionError) as exc:
        raise RewardRequestError(f"args contains non-finite or invalid JSON data: {exc}") from exc
    normalized: dict[str, Any] = {
        "tool_name": tool_name.strip(),
        "args": norm_args,
        "task_id": task_id,
        "turn": int(turn),
    }
    raw_sid = payload.get("session_id")
    if raw_sid is not None:
        if not isinstance(raw_sid, str) or not raw_sid.strip() or not is_safe_id(raw_sid):
            raise RewardRequestError("session_id must be a non-empty safe string when provided")
        normalized["session_id"] = raw_sid
    return normalized


def normalize_tool_response(payload: Any) -> dict[str, Any]:
    """Validate and normalize a ``POST /execute_tool`` JSON response.

    Preserves optional multimodal visual observation fields (``feedback_image``,
    ``image_path``, ``image_base64``, ``image_mime``, ``images``) when provided
    by a visual tool server (e.g., ``run_python`` figure rendering or ``crop_bbox``).
    """
    if not isinstance(payload, Mapping):
        raise RewardMeasurementFault("tool", "Tool execution response must be a JSON object")
    ok = payload.get("ok")
    if not isinstance(ok, bool):
        raise RewardMeasurementFault("tool", "Tool response 'ok' must be a boolean")
    output = payload.get("output")
    if not isinstance(output, str):
        raise RewardMeasurementFault("tool", "Tool response 'output' must be a string")
    done = payload.get("done", False)
    if not isinstance(done, bool):
        raise RewardMeasurementFault("tool", "Tool response 'done' must be a boolean")
    normalized: dict[str, Any] = {
        "ok": ok,
        "output": output,
        "done": done,
    }
    for str_key in ("feedback_image", "image_path", "image_base64", "image_mime"):
        val = payload.get(str_key)
        if val is not None:
            if not isinstance(val, str):
                raise RewardMeasurementFault(
                    "tool", f"Tool response {str_key!r} must be a string when provided"
                )
            if val.strip():
                normalized[str_key] = val
    raw_images = payload.get("images")
    if raw_images is not None:
        if isinstance(raw_images, (str, bytes)) or not isinstance(raw_images, Sequence):
            raise RewardMeasurementFault(
                "tool", "Tool response 'images' must be a list of strings/mappings when provided"
            )
        norm_images: list[Any] = []
        for idx, item in enumerate(raw_images):
            if isinstance(item, str) and item.strip():
                norm_images.append(item)
            elif isinstance(item, Mapping):
                norm_images.append(normalize_json_value(dict(item)))
            else:
                raise RewardMeasurementFault(
                    "tool", f"Tool response images[{idx}] must be a non-empty string or object"
                )
        if norm_images:
            normalized["images"] = norm_images
    return normalized
