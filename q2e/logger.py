"""Structured logging for Q2E engine steps."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List

from q2e.types import StepRecord


@dataclass
class Q2ELogger:
    """In-memory logger for Q2E step records."""

    records: List[StepRecord] = field(default_factory=list)

    def log(self, record: StepRecord) -> None:
        self.records.append(record)

    def extend(self, records: Iterable[StepRecord]) -> None:
        self.records.extend(records)

    def summary(self) -> dict[str, float]:
        if not self.records:
            return {"steps": 0, "avg_stability": 0.0}
        avg_stability = sum(r.stability.V_total for r in self.records) / len(self.records)
        return {"steps": len(self.records), "avg_stability": avg_stability}
