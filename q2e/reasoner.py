"""Heuristic reasoning layer for Q2E."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from q2e.types import QDelta, QState, QVector, QuotientName

_WORD_RE = re.compile(r"\b\w+\b")


@dataclass(frozen=True)
class HeuristicReasoner:
    """Lightweight heuristic reasoner that produces quotient deltas."""

    surface_weight: float = 0.02
    structural_weight: float = 0.015
    relational_weight: float = 0.01

    def estimate_delta(self, state: QState, user_text: str, model_text: str) -> QDelta:
        user_tokens = _token_count(user_text)
        model_tokens = _token_count(model_text)
        ratio = model_tokens / max(user_tokens, 1)

        understanding = self._score_vector(model_tokens, bias=0.05)
        confidence = self._score_vector(ratio * 10, bias=0.02)
        coherence = self._score_vector(_lexical_overlap(user_text, model_text), bias=0.03)

        values = {
            "understanding": understanding,
            "confidence": confidence,
            "coherence": coherence,
        }
        return QDelta(values=values)

    def _score_vector(self, magnitude: float, bias: float) -> QVector:
        base = np.array(
            [
                self.surface_weight * magnitude,
                self.structural_weight * magnitude,
                self.relational_weight * magnitude,
            ],
            dtype=float,
        )
        return (base + bias).tolist()


def _token_count(text: str) -> int:
    return len(_WORD_RE.findall(text.lower()))


def _lexical_overlap(left: str, right: str) -> float:
    left_tokens = set(_WORD_RE.findall(left.lower()))
    right_tokens = set(_WORD_RE.findall(right.lower()))
    if not left_tokens and not right_tokens:
        return 0.0
    intersection = len(left_tokens & right_tokens)
    union = len(left_tokens | right_tokens)
    return intersection / max(union, 1)
