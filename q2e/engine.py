"""Core engine types and orchestration for the Quantum Quotient Engine (Q2E)."""

from __future__ import annotations

from typing import Dict, Iterable, List

import numpy as np

from q2e.quotients import apply_delta, validate_qstate
from q2e.reasoner import HeuristicReasoner
from q2e.stability import compute_stability, compute_stability_forces
from q2e.types import QDelta, QState, QVector, QuotientName, StepRecord


class Q2EEngine:
    """Quotient-based control engine that evolves and stabilizes Q-states."""

    def __init__(
        self,
        initial_state: QState,
        reasoner: HeuristicReasoner | None = None,
        force_gain: float = 0.15,
        max_step_delta: float = 0.25,
    ) -> None:
        validate_qstate(initial_state)
        self._state = initial_state
        self._reasoner = reasoner or HeuristicReasoner()
        self._force_gain = force_gain
        self._max_step_delta = max_step_delta
        self._step = 0

    @property
    def state(self) -> QState:
        return self._state

    @property
    def step_count(self) -> int:
        return self._step

    def step(self, user_text: str, model_text: str) -> StepRecord:
        pre_state = self._state
        heuristic_delta = self._reasoner.estimate_delta(pre_state, user_text, model_text)
        stability = compute_stability(pre_state)
        force_delta = compute_stability_forces(stability, gain=self._force_gain)
        outlier_corrections = self._clip_delta(heuristic_delta, self._max_step_delta)

        combined = apply_delta(pre_state, heuristic_delta)
        combined = apply_delta(combined, force_delta)
        post_state = apply_delta(combined, outlier_corrections)

        validate_qstate(post_state)
        self._state = post_state
        record = StepRecord(
            step=self._step,
            user_text=user_text,
            model_text=model_text,
            pre_state=pre_state,
            heuristic_delta=heuristic_delta,
            force_delta=force_delta,
            outlier_corrections=outlier_corrections,
            post_state=post_state,
            stability=compute_stability(post_state),
        )
        self._step += 1
        return record

    def _clip_delta(self, delta: QDelta, limit: float) -> QDelta:
        clipped: Dict[QuotientName, QVector] = {}
        for name, vector in delta.values.items():
            arr = np.array(vector, dtype=float)
            arr = np.clip(arr, -limit, limit)
            clipped[name] = arr.tolist()
        return QDelta(values=clipped)


def default_state(value: float = 0.5) -> QState:
    """Construct a baseline QState with all quotients initialized to a value."""

    return QState(
        values={
            "understanding": [value, value, value],
            "confidence": [value, value, value],
            "coherence": [value, value, value],
        }
    )


def flatten_qstate(state: QState, order: Iterable[QuotientName] | None = None) -> np.ndarray:
    """Flatten a QState into a consistent numpy vector."""

    order = list(order or ["understanding", "confidence", "coherence"])
    vectors: list[float] = []
    for name in order:
        vectors.extend(state.values[name])
    return np.array(vectors, dtype=float)
