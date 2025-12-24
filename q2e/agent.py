"""Agent loop wrapper that can be wired to an LLM frontend."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

from q2e.engine import Q2EEngine
from q2e.logger import Q2ELogger
from q2e.types import StepRecord

Responder = Callable[[str], str]


@dataclass
class Q2EAgent:
    """Minimal agent loop that drives the Q2E engine."""

    engine: Q2EEngine
    responder: Responder
    logger: Q2ELogger | None = None

    def run(self, prompts: Iterable[str]) -> list[StepRecord]:
        records: list[StepRecord] = []
        for prompt in prompts:
            response = self.responder(prompt)
            record = self.engine.step(prompt, response)
            records.append(record)
            if self.logger:
                self.logger.log(record)
        return records
