"""Quotient vector helpers for Q2E."""

from __future__ import annotations

from dataclasses import replace
from typing import Dict

from q2e.types import QDelta, QState, QVector, QuotientName

VECTOR_DIMENSION = 3


def validate_vector(vector: QVector) -> None:
    if len(vector) != VECTOR_DIMENSION:
        raise ValueError(f"Expected QVector length {VECTOR_DIMENSION}, got {len(vector)}")


def validate_qstate(state: QState) -> None:
    required_keys: set[QuotientName] = {
        "understanding",
        "confidence",
        "coherence",
    }
    if set(state.values.keys()) != required_keys:
        missing = required_keys - set(state.values.keys())
        extra = set(state.values.keys()) - required_keys
        raise ValueError(f"QState keys mismatch. Missing={missing}, Extra={extra}")
    for vector in state.values.values():
        validate_vector(vector)


def add_vectors(left: QVector, right: QVector) -> QVector:
    validate_vector(left)
    validate_vector(right)
    return [l + r for l, r in zip(left, right, strict=True)]


def scale_vector(vector: QVector, scale: float) -> QVector:
    validate_vector(vector)
    return [value * scale for value in vector]


def apply_delta(state: QState, delta: QDelta) -> QState:
    validate_qstate(state)
    updated: Dict[QuotientName, QVector] = {}
    for name, vector in state.values.items():
        increment = delta.values.get(name, [0.0, 0.0, 0.0])
        updated[name] = add_vectors(vector, increment)
    return replace(state, values=updated)
