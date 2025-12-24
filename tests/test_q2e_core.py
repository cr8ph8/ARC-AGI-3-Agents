import math

from q2e.engine import Q2EEngine, default_state
from q2e.reasoner import HeuristicReasoner
from q2e.stability import compute_stability


def test_compute_stability_status() -> None:
    state = default_state(value=0.1)
    stability = compute_stability(state)
    assert stability.status in {"stable", "marginal", "unstable"}
    assert stability.V_total >= 0.0


def test_engine_step_updates_state() -> None:
    engine = Q2EEngine(initial_state=default_state())
    record = engine.step("Explain Q2E.", "Q2E is a quotient-based engine.")
    assert record.step == 0
    assert record.pre_state != record.post_state
    assert record.stability.status in {"stable", "marginal", "unstable"}


def test_reasoner_delta_shape() -> None:
    reasoner = HeuristicReasoner()
    state = default_state()
    delta = reasoner.estimate_delta(state, "short", "response")
    for vector in delta.values.values():
        assert len(vector) == 3
        assert all(math.isfinite(value) for value in vector)
