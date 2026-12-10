"""RL environment, trajectory, dataset, and fail-closed ``RewardBackend`` bridge abstractions.

Implements ``tinker-cookbook``-style ``Env`` / ``EnvGroupBuilder`` / ``RLDataset``
protocols plus ``RewardBackendEnv`` and ``RewardBackendGroupBuilder`` bridging any
``nlop.rewards.protocol.RewardBackend`` (in-process, HTTP, spool, or Propagator
container verifiers) with strict ``abort_never_zero`` fault propagation.
"""

from __future__ import annotations

import inspect
import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from nlop.cookbook._protocols import make_model_input
from nlop.cookbook.renderers import (
    GLM5Renderer,
    Message,
    Qwen35Renderer,
    Renderer,
    coerce_messages,
)
from nlop.rewards.protocol import (
    RewardBackend,
    RewardCandidate,
    RewardMeasurementFault,
)


def _validate_finite_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number, got {type(value).__name__}")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return numeric


def _clean_metrics(metrics: Mapping[str, Any] | None) -> dict[str, float]:
    if not metrics:
        return {}
    cleaned: dict[str, float] = {}
    for key, value in metrics.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Metric {key!r} must be a finite number, got {type(value).__name__}")
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError(f"Metric {key!r} must be finite, got {value!r}")
        cleaned[str(key)] = numeric
    return cleaned


@dataclass(frozen=True)
class StepResult:
    """Outcome of one environment step."""

    reward: float
    episode_done: bool
    next_observation: Any | None
    next_stop_condition: tuple[int | str, ...] = ()
    metrics: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "reward", _validate_finite_float(self.reward, "reward"))
        if not isinstance(self.episode_done, bool):
            raise ValueError("episode_done must be a boolean")
        object.__setattr__(self, "next_stop_condition", tuple(self.next_stop_condition))
        object.__setattr__(self, "metrics", _clean_metrics(self.metrics))


@dataclass(frozen=True)
class Transition:
    """Recorded single-step transition inside an RL trajectory."""

    observation: Any
    action_tokens: tuple[int, ...]
    action_logprobs: tuple[float, ...] | None
    reward: float
    episode_done: bool
    metrics: dict[str, float] = field(default_factory=dict)
    routed_experts: Any = None
    stop_reason: str = "stop"
    routed_experts_blob_ref: str | None = None
    action_ref_logprobs: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        toks = tuple(int(t) for t in self.action_tokens)
        object.__setattr__(self, "action_tokens", toks)
        if self.action_logprobs is not None:
            lps = tuple(
                _validate_finite_float(lp, "action_logprob") for lp in self.action_logprobs
            )
            if len(lps) != len(toks):
                raise ValueError(
                    f"action_logprobs length ({len(lps)}) != action_tokens length ({len(toks)})"
                )
            object.__setattr__(self, "action_logprobs", lps)
        if self.action_ref_logprobs is not None:
            ref_lps = tuple(
                _validate_finite_float(lp, "action_ref_logprob")
                for lp in self.action_ref_logprobs
            )
            if len(ref_lps) != len(toks):
                raise ValueError(
                    f"action_ref_logprobs length ({len(ref_lps)}) != "
                    f"action_tokens length ({len(toks)})"
                )
            object.__setattr__(self, "action_ref_logprobs", ref_lps)
        object.__setattr__(self, "reward", _validate_finite_float(self.reward, "reward"))
        if not isinstance(self.episode_done, bool):
            raise ValueError("episode_done must be a boolean")
        object.__setattr__(self, "metrics", _clean_metrics(self.metrics))
        object.__setattr__(self, "stop_reason", str(self.stop_reason))


@dataclass(frozen=True)
class Trajectory:
    """Complete episode trajectory consisting of one or more ``Transition``s."""

    transitions: tuple[Transition, ...]
    final_observation: Any | None = None

    def __post_init__(self) -> None:
        items = tuple(self.transitions)
        if not items:
            raise ValueError("Trajectory must contain at least one Transition")
        object.__setattr__(self, "transitions", items)

    @property
    def total_step_reward(self) -> float:
        return math.fsum(t.reward for t in self.transitions)

    @property
    def total_action_tokens(self) -> int:
        return sum(len(t.action_tokens) for t in self.transitions)

    @property
    def truncated(self) -> bool:
        return any(t.stop_reason == "length" for t in self.transitions)


@dataclass(frozen=True)
class TrajectoryGroup:
    """Group of trajectories sampled from the same prompt/task for group-relative RL."""

    trajectories: tuple[Trajectory, ...]
    final_rewards: tuple[float, ...] = ()
    metrics: dict[str, float] = field(default_factory=dict)
    per_trajectory_metrics: tuple[dict[str, float], ...] = ()
    group_id: str | None = None

    def __post_init__(self) -> None:
        trajs = tuple(self.trajectories)
        if not trajs:
            raise ValueError("TrajectoryGroup must contain at least one Trajectory")
        object.__setattr__(self, "trajectories", trajs)

        rewards = tuple(_validate_finite_float(r, "final_reward") for r in self.final_rewards)
        if rewards and len(rewards) != len(trajs):
            raise ValueError(
                f"final_rewards length ({len(rewards)}) != trajectories length ({len(trajs)})"
            )
        object.__setattr__(self, "final_rewards", rewards)
        object.__setattr__(self, "metrics", _clean_metrics(self.metrics))

        per_m = tuple(_clean_metrics(m) for m in self.per_trajectory_metrics)
        if per_m and len(per_m) != len(trajs):
            raise ValueError(
                "per_trajectory_metrics length must match trajectories length when provided"
            )
        object.__setattr__(self, "per_trajectory_metrics", per_m)

    def get_total_rewards(self) -> list[float]:
        """Return total reward per trajectory (sum of step rewards plus group final reward)."""
        if self.final_rewards:
            return [
                traj.total_step_reward + final_r
                for traj, final_r in zip(self.trajectories, self.final_rewards)
            ]
        return [traj.total_step_reward for traj in self.trajectories]


@runtime_checkable
class Env(Protocol):
    """Single-episode RL environment protocol."""

    def initial_observation(self) -> tuple[Any, tuple[int | str, ...]]: ...

    def step(self, action_tokens: Sequence[int]) -> StepResult: ...


@runtime_checkable
class EnvGroupBuilder(Protocol):
    """Factory building a group of ``Env``s and batch-scoring their trajectories."""

    def make_envs(self) -> Sequence[Env]: ...

    def compute_group_rewards(
        self,
        trajectories: Sequence[Trajectory],
    ) -> Sequence[tuple[float, dict[str, float]]]: ...


@runtime_checkable
class RLDataset(Protocol):
    """Batched dataset yielding ``EnvGroupBuilder`` groups for RL steps."""

    def get_batch(self, index: int) -> Sequence[EnvGroupBuilder]: ...

    def __len__(self) -> int: ...


class RewardBackendEnv:
    """Single-turn RL environment whose group reward is evaluated by a ``RewardBackend``."""

    def __init__(
        self,
        model_input: Any,
        *,
        stop_condition: Sequence[int | str] = (),
        task_id: str | None = None,
        prompt_text: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.model_input = (
            model_input if hasattr(model_input, "to_ints") else make_model_input(model_input)
        )
        self.stop_condition: tuple[int | str, ...] = tuple(stop_condition)
        self.task_id = task_id
        self.prompt_text = prompt_text
        self.metadata = dict(metadata) if metadata is not None else None

    def initial_observation(self) -> tuple[Any, tuple[int | str, ...]]:
        return self.model_input, self.stop_condition

    def step(self, action_tokens: Sequence[int]) -> StepResult:
        return StepResult(
            reward=0.0,
            episode_done=True,
            next_observation=None,
            next_stop_condition=(),
            metrics={"action_tokens": float(len(action_tokens))},
        )


def _call_score_batch(
    backend: RewardBackend,
    candidates: Sequence[RewardCandidate],
    *,
    task_id: str | None = None,
    step: int | None = None,
    policy_version: int | None = None,
) -> Any:
    kwargs: dict[str, Any] = {}
    if task_id is not None:
        kwargs["task_id"] = task_id
    if step is not None:
        kwargs["step"] = step
    if policy_version is not None:
        kwargs["policy_version"] = policy_version

    if not kwargs:
        return backend.score_batch(candidates)

    fn = backend.score_batch
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(candidates, **kwargs)

    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if accepts_var_kw:
        return fn(candidates, **kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(candidates, **filtered)


class RewardBackendGroupBuilder:
    """Bridges any ``nlop.rewards.protocol.RewardBackend`` into ``EnvGroupBuilder``.

    Batch-scores an entire rollout group in a single ``backend.score_batch(...)``
    call and enforces strict fail-closed semantics: ``RewardMeasurementFault`` and
    ``RewardSourceError`` are NEVER caught or converted into ``0.0`` rewards.
    """

    def __init__(
        self,
        backend: RewardBackend,
        renderer: Renderer,
        prompt_messages: Sequence[Message | Mapping[str, Any]] | str,
        *,
        group_size: int = 4,
        task_id: str | None = None,
        system_prompt: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        use_parsed_content: bool = False,
        completion_extractor: Callable[[Trajectory], str] | None = None,
    ) -> None:
        if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
            raise ValueError("group_size must be a positive integer")
        if task_id is not None and (not isinstance(task_id, str) or not task_id.strip()):
            raise ValueError("task_id must be a non-empty string when provided")

        self.backend = backend
        self.renderer = renderer
        self.group_size = group_size
        self.task_id = task_id
        self.metadata = dict(metadata) if metadata is not None else None
        self.use_parsed_content = bool(use_parsed_content)
        self.completion_extractor = completion_extractor

        if isinstance(prompt_messages, str):
            msgs: list[Message] = []
            if system_prompt:
                msgs.append(Message(role="system", content=system_prompt))
            msgs.append(Message(role="user", content=prompt_messages))
            self.prompt_messages = tuple(msgs)
            self.prompt_text = prompt_messages
        else:
            coerced = coerce_messages(prompt_messages)
            if system_prompt and coerced[0].role != "system":
                coerced = [Message(role="system", content=system_prompt), *coerced]
            self.prompt_messages = tuple(coerced)
            user_msgs = [m.content for m in coerced if m.role == "user"]
            self.prompt_text = user_msgs[-1] if user_msgs else coerced[-1].content

        self._model_input = self.renderer.build_generation_prompt_model_input(self.prompt_messages)
        stop_ids = self.renderer.get_stop_token_ids()
        self._stop_condition: tuple[int | str, ...] = (
            stop_ids if stop_ids else self.renderer.get_stop_sequences()
        )

    @property
    def group_id(self) -> str | None:
        return self.task_id

    def make_envs(self) -> list[RewardBackendEnv]:
        return [
            RewardBackendEnv(
                self._model_input,
                stop_condition=self._stop_condition,
                task_id=self.task_id,
                prompt_text=self.prompt_text,
                metadata=self.metadata,
            )
            for _ in range(self.group_size)
        ]

    def _extract_completion(self, trajectory: Trajectory) -> str:
        if self.completion_extractor is not None:
            return str(self.completion_extractor(trajectory))
        tokens = trajectory.transitions[-1].action_tokens
        if self.use_parsed_content:
            return self.renderer.parse_response(tokens).content
        return self.renderer.tokenizer.decode(tokens)

    def _candidate_metadata(self, trajectory: Trajectory) -> dict[str, Any] | None:
        meta: dict[str, Any] = dict(self.metadata) if self.metadata is not None else {}
        if isinstance(self.renderer, (Qwen35Renderer, GLM5Renderer)):
            meta.setdefault("prefilled_open", bool(self.renderer.enable_thinking))
            meta.setdefault("thinking_enabled", bool(self.renderer.enable_thinking))
        if trajectory.truncated:
            meta.setdefault("truncated", True)
        return meta if meta else None

    def compute_group_rewards(
        self,
        trajectories: Sequence[Trajectory],
        *,
        step: int | None = None,
        policy_version: int | None = None,
    ) -> list[tuple[float, dict[str, float]]]:
        """Batch-score ``trajectories`` via ``self.backend`` with fail-closed validation."""
        if not trajectories:
            raise ValueError("trajectories must be non-empty")

        prefix = self.task_id or "group"
        candidates: list[RewardCandidate] = []
        expected_ids: list[str] = []
        for idx, traj in enumerate(trajectories):
            cid = f"{prefix}-c{idx}"
            expected_ids.append(cid)
            candidates.append(
                RewardCandidate(
                    candidate_id=cid,
                    completion=self._extract_completion(traj),
                    task_id=self.task_id,
                    prompt=self.prompt_text,
                    metadata=self._candidate_metadata(traj),
                )
            )

        # Intentionally DO NOT catch RewardMeasurementFault / RewardSourceError.
        batch_result = _call_score_batch(
            self.backend,
            candidates,
            task_id=self.task_id,
            step=step,
            policy_version=policy_version,
        )

        controls_passed = getattr(batch_result, "controls_passed", None)
        if controls_passed is not True:
            raise RewardMeasurementFault(
                "control",
                "RewardBackend returned controls_passed != True",
                details={"task_id": self.task_id, "controls_passed": controls_passed},
            )

        results = getattr(batch_result, "results", None)
        if not isinstance(results, Sequence) or len(results) != len(trajectories):
            raise RewardMeasurementFault(
                "evaluator",
                "RewardBackend result count mismatch",
                details={
                    "task_id": self.task_id,
                    "expected": len(trajectories),
                    "observed": len(results) if isinstance(results, Sequence) else None,
                },
            )

        scored: list[tuple[float, dict[str, float]]] = []
        for expected_cid, item in zip(expected_ids, results):
            obs_cid = getattr(item, "candidate_id", None)
            if obs_cid != expected_cid:
                raise RewardMeasurementFault(
                    "evaluator",
                    f"RewardBackend candidate_id mismatch: expected {expected_cid!r}, "
                    f"got {obs_cid!r}",
                    details={"expected": expected_cid, "observed": obs_cid},
                )
            attribution = getattr(item, "attribution", None)
            if attribution != "model":
                raise RewardMeasurementFault(
                    str(attribution or "evaluator"),
                    f"Non-model attribution {attribution!r} for {expected_cid!r}",
                    details={"candidate_id": expected_cid, "attribution": attribution},
                )
            raw_reward = getattr(item, "reward", None)
            if (
                isinstance(raw_reward, bool)
                or not isinstance(raw_reward, (int, float))
                or not math.isfinite(float(raw_reward))
            ):
                raise RewardMeasurementFault(
                    "evaluator",
                    f"Non-finite reward {raw_reward!r} for {expected_cid!r}",
                    details={"candidate_id": expected_cid},
                )
            item_metrics = _clean_metrics(getattr(item, "metrics", None))
            passed = getattr(item, "passed", None)
            if isinstance(passed, bool):
                item_metrics["passed"] = 1.0 if passed else 0.0
            scored.append((float(raw_reward), item_metrics))

        return scored


class ListRLDataset:
    """Deterministic batched ``RLDataset`` backed by an in-memory list of group builders."""

    def __init__(
        self,
        builders: Sequence[EnvGroupBuilder],
        *,
        batch_size: int = 4,
        shuffle: bool = False,
        seed: int = 42,
    ) -> None:
        if not builders:
            raise ValueError("ListRLDataset requires at least one EnvGroupBuilder")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self._builders: tuple[EnvGroupBuilder, ...] = tuple(builders)
        self.batch_size = batch_size
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self._num_batches = math.ceil(len(self._builders) / self.batch_size)

    def __len__(self) -> int:
        return self._num_batches

    def get_batch(self, index: int) -> list[EnvGroupBuilder]:
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ValueError(f"Batch index must be a non-negative int, got {index!r}")
        epoch = index // self._num_batches
        batch_in_epoch = index % self._num_batches
        order = list(range(len(self._builders)))
        if self.shuffle:
            random.Random(self.seed + epoch).shuffle(order)
        start = batch_in_epoch * self.batch_size
        end = min(start + self.batch_size, len(order))
        return [self._builders[i] for i in order[start:end]]
