"""Entry point for running a small Q2E demonstration."""

from __future__ import annotations

from q2e.agent import Q2EAgent
from q2e.engine import Q2EEngine, default_state
from q2e.logger import Q2ELogger
from q2e.visualizer import Q2EVisualizer


def simple_responder(prompt: str) -> str:
    return f"Acknowledged: {prompt}."  # placeholder for an LLM response


def main() -> None:
    engine = Q2EEngine(initial_state=default_state())
    logger = Q2ELogger()
    agent = Q2EAgent(engine=engine, responder=simple_responder, logger=logger)

    prompts = [
        "Summarize the control objective.",
        "Explain how stability is computed.",
        "Provide a concise closing statement.",
    ]
    records = agent.run(prompts)

    visualizer = Q2EVisualizer()
    stability_fig = visualizer.plot_stability(records)
    quotient_fig = visualizer.plot_quotients(records)

    stability_fig.tight_layout()
    quotient_fig.tight_layout()
    stability_fig.savefig("q2e_stability.png")
    quotient_fig.savefig("q2e_quotients.png")

    summary = logger.summary()
    print("Q2E demo complete.")
    print(f"Steps: {summary['steps']}, Avg stability: {summary['avg_stability']:.3f}")


if __name__ == "__main__":
    main()
