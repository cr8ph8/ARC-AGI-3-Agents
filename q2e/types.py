"""Shared datatypes for Q2E."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal

QVector = List[float]
QuotientName = Literal["understanding", "confidence", "coherence"]


@dataclass(frozen=True)
class QState:
    """Snapshot of all quotient vectors at a given step."""

    values: Dict[QuotientName, QVector]


@dataclass(frozen=True)
class QDelta:
    """Increment for each quotient (same keys and shapes as QState.values)."""

    values: Dict[QuotientName, QVector]


@dataclass(frozen=True)
class Stability:
    """Stability functional V(Q) and diagnostics."""

    V_total: float
    status: Literal["stable", "marginal", "unstable"]
    components: Dict[str, float]
    forces: Dict[QuotientName, QVector]
    contradictions: Dict[str, str]


@dataclass(frozen=True)
class StepRecord:
    """Full record of one engine step, suitable for logging."""

    step: int
    user_text: str
    model_text: str
    pre_state: QState
    heuristic_delta: QDelta
    force_delta: QDelta
    outlier_corrections: QDelta
    post_state: QState
    stability: Stability
