"""Stability functional and force calculations for Q2E."""

from __future__ import annotations

from typing import Dict

import numpy as np

from q2e.types import QDelta, QState, QVector, QuotientName, Stability


def compute_stability(state: QState) -> Stability:
    """Compute a simple quadratic stability functional and diagnostics."""

    vectors = list(state.values.values())
    stack = np.array(vectors, dtype=float)
    mean = stack.mean(axis=0)
    alignment = float(np.mean(np.square(stack - mean)))
    coherence = float(np.mean(np.square(stack - stack.mean())))
    consistency = float(np.mean(np.square(stack)))

    components = {
        "alignment": alignment,
        "coherence": coherence,
        "consistency": consistency,
    }
    V_total = sum(components.values())

    if V_total < 0.1:
        status = "stable"
    elif V_total < 0.3:
        status = "marginal"
    else:
        status = "unstable"

    contradictions = _detect_contradictions(state)
    forces = _compute_forces(state, mean)

    return Stability(
        V_total=V_total,
        status=status,
        components=components,
        forces=forces,
        contradictions=contradictions,
    )


def compute_stability_forces(stability: Stability, gain: float = 0.1) -> QDelta:
    scaled: Dict[QuotientName, QVector] = {}
    for name, vector in stability.forces.items():
        scaled[name] = [value * gain for value in vector]
    return QDelta(values=scaled)


def _compute_forces(state: QState, mean: np.ndarray) -> Dict[QuotientName, QVector]:
    forces: Dict[QuotientName, QVector] = {}
    for name, vector in state.values.items():
        diff = np.array(vector, dtype=float) - mean
        forces[name] = (-diff).tolist()
    return forces


def _detect_contradictions(state: QState) -> Dict[str, str]:
    contradictions: Dict[str, str] = {}
    understanding = np.array(state.values["understanding"], dtype=float)
    confidence = np.array(state.values["confidence"], dtype=float)
    coherence = np.array(state.values["coherence"], dtype=float)

    if np.any(confidence > understanding + 0.4):
        contradictions["overconfidence"] = "Confidence exceeds understanding by > 0.4"
    if np.any(coherence < 0.2):
        contradictions["low_coherence"] = "Coherence is below 0.2 in at least one band"
    if np.any(understanding < 0.2) and np.any(confidence > 0.7):
        contradictions["miscalibration"] = "High confidence with low understanding"

    return contradictions
