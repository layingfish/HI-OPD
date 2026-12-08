"""Terminal-anchored turn credit and frozen batch statistics."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import isclose, isfinite
from statistics import fmean, pstdev
from types import MappingProxyType


@dataclass(frozen=True)
class TurnCredit:
    delta: tuple[float, ...]
    normalized: tuple[float, ...]
    valid: tuple[bool, ...]
    constant_critic: bool


@dataclass(frozen=True)
class BatchStats:
    baselines: Mapping[str, float]
    scale: float


def decision_turns(valid: Sequence[bool]) -> int:
    """Count the valid prefix. Truncated turns may only occur at the end."""
    turns = sum(valid)
    if not all(valid[:turns]):
        raise ValueError("Valid turns must form a prefix")
    return turns


def turn_credit(
    values: Sequence[float] | None,
    baseline: float,
    reward: float,
    valid: Sequence[bool],
    scale: float,
) -> TurnCredit:
    """Assign credit summing to reward minus baseline over the valid prefix.

    Values are the critic's estimates C_0 through C_T. Missing estimates
    trigger the original uniform fallback. Trailing truncated turns get zero.
    """
    if not (0 <= baseline <= 1 and 0 <= reward <= 1):
        raise ValueError("Baseline and reward must be in [0, 1]")
    if not (isfinite(scale) and scale > 0):
        raise ValueError("Credit scale must be finite and positive")
    turns = decision_turns(valid)
    if values is not None and (
        len(values) != turns + 1 or not all(0 <= value <= 1 for value in values)
    ):
        raise ValueError("Expected T+1 critic values in [0, 1]")

    total = reward - baseline
    if turns == 0:
        deltas = ()
    elif values is None:
        deltas = (total / turns,) * turns
    else:
        residual = total - (values[-1] - values[0])
        deltas = tuple(
            after - before + residual / turns
            for before, after in zip(values, values[1:])
        )
    if turns and not isclose(sum(deltas), total, abs_tol=1e-9):
        raise ArithmeticError("Turn credits do not sum to reward minus baseline")
    deltas += (0.0,) * (len(valid) - turns)
    return TurnCredit(
        delta=deltas,
        normalized=tuple(delta / scale for delta in deltas),
        valid=tuple(valid),
        constant_critic=values is None or len(set(values)) == 1,
    )


class CreditHistory:
    """Maintain return and credit statistics in one rollout coordinator.

    Startup returns are (task type, normalized reward) pairs in arrival order.
    Report finished episodes in arrival order. A retry with the same batch
    and episode ID replaces its earlier report.
    """

    def __init__(
        self,
        task_types: Iterable[str],
        startup_returns: Iterable[tuple[str, float]] = (),
        *,
        initial_scale: float,
        scale_window_batches: int = 10,
        scale_floor_fraction: float = 0.25,
        type_window: int = 8,
        pooled_window: int = 48,
        prior_strength: float = 2.0,
    ):
        self._task_types = tuple(dict.fromkeys(task_types))
        self._startup = list(startup_returns)
        if not self._task_types:
            raise ValueError("At least one task type is required")
        for task_type, reward in self._startup:
            self._validate_return(task_type, reward)
        if not (isfinite(initial_scale) and initial_scale > 0
                and isfinite(scale_floor_fraction) and scale_floor_fraction > 0
                and isfinite(prior_strength) and prior_strength >= 0):
            raise ValueError("Invalid scale or return prior")
        if min(scale_window_batches, type_window, pooled_window) < 1:
            raise ValueError("Statistics windows must be positive")
        self._initial_scale = initial_scale
        self._scale_window = scale_window_batches
        self._scale_floor = scale_floor_fraction * initial_scale
        self._type_window = type_window
        self._pooled_window = pooled_window
        self._prior_strength = prior_strength
        self._reports: dict[int, dict[str, tuple[str, float, TurnCredit]]] = {}
        self._snapshots: dict[int, BatchStats] = {}

    def _validate_return(self, task_type: str, reward: float) -> None:
        if task_type not in self._task_types or not 0 <= reward <= 1:
            raise ValueError("Unknown task type or reward outside [0, 1]")

    def report(
        self, batch: int, episode_id: str, task_type: str, reward: float, credit: TurnCredit,
    ) -> None:
        self._validate_return(task_type, reward)
        reports = self._reports.setdefault(batch, {})
        reports.pop(episode_id, None)
        reports[episode_id] = (task_type, reward, credit)

    def snapshot(self, batch: int) -> BatchStats:
        """Freeze statistics from earlier batches on first access to this batch."""
        if batch in self._snapshots:
            return self._snapshots[batch]
        history = self._startup.copy()
        recent_deltas = []
        for previous in sorted(self._reports):
            if previous >= batch:
                break
            for task_type, reward, credit in self._reports[previous].values():
                history.append((task_type, reward))
                if previous >= batch - self._scale_window and not credit.constant_critic:
                    recent_deltas.extend(
                        delta for delta, valid in zip(credit.delta, credit.valid) if valid
                    )
        pooled = fmean(reward for _, reward in history[-self._pooled_window:]) if history else 0.0
        baselines = {}
        for task_type in self._task_types:
            returns = [reward for kind, reward in history if kind == task_type][-self._type_window:]
            baselines[task_type] = (
                (sum(returns) + self._prior_strength * pooled)
                / (len(returns) + self._prior_strength) if returns else pooled
            )
        scale = self._initial_scale
        if batch > self._scale_window:
            if len(recent_deltas) >= 2:
                scale = max(pstdev(recent_deltas), self._scale_floor)
            else:
                previous = max((key for key in self._snapshots if key < batch), default=None)
                if previous is not None:
                    scale = self._snapshots[previous].scale
        stats = BatchStats(MappingProxyType(baselines), scale)
        self._snapshots[batch] = stats
        return stats
