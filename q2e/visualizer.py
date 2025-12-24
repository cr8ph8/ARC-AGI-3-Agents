"""Visualization utilities for Q2E histories."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import matplotlib.pyplot as plt

from q2e.types import StepRecord


@dataclass(frozen=True)
class Q2EVisualizer:
    """Plot time series for Q2E step records."""

    def plot_stability(self, records: Iterable[StepRecord]) -> plt.Figure:
        steps = [record.step for record in records]
        values = [record.stability.V_total for record in records]
        fig, ax = plt.subplots()
        ax.plot(steps, values, marker="o")
        ax.set_xlabel("Step")
        ax.set_ylabel("Stability V(Q)")
        ax.set_title("Q2E Stability Over Time")
        ax.grid(True, linestyle="--", alpha=0.4)
        return fig

    def plot_quotients(self, records: Iterable[StepRecord]) -> plt.Figure:
        steps = [record.step for record in records]
        fig, ax = plt.subplots()
        for name in ("understanding", "confidence", "coherence"):
            series = [record.post_state.values[name][0] for record in records]
            ax.plot(steps, series, marker="o", label=name)
        ax.set_xlabel("Step")
        ax.set_ylabel("Surface-level quotient")
        ax.set_title("Q2E Quotients (Surface Band)")
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.4)
        return fig
