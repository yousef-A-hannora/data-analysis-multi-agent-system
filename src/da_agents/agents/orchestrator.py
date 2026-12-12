"""Orchestrator agent: decides which worker runs next and what it should do."""
from __future__ import annotations

from ..config import Settings
from ..llm import LLMClient, parse_json
from ..state import AnalysisState
from . import prompts
from .common import clip, history_text, model_name

WORKERS = ("analyst", "visualizer", "reporter")


def make_orchestrator(llm: LLMClient, settings: Settings):
    def orchestrator(state: AnalysisState) -> dict:
        iterations = state.get("iterations", 0) + 1
        has_analysis = any(s["agent"] == "analyst" and s.get("ok") for s in state.get("steps", []))

        if iterations > settings.max_iterations:
            decision = {"next": "reporter", "instruction": "Write the final report with the results so far.",
                        "reason": f"Reached the limit of {settings.max_iterations} steps."}
            used_model = ""
        else:
            user = (
                f"User question: {state['question']}\n\n"
                f"Dataset profile:\n{clip(state.get('profile', ''), 4000)}\n\n"
                f"Completed steps:\n{history_text(state)}\n\n"
                f"Step {iterations} of at most {settings.max_iterations}. Decide the next action."
            )
            raw = llm.complete(prompts.ORCHESTRATOR, user)
            used_model = model_name(llm)
            try:
                decision = parse_json(raw)
            except ValueError:
                decision = {}
            nxt = str(decision.get("next", "")).strip().lower()
            if nxt not in WORKERS:
                # Unusable answer: start with analysis if nothing was computed yet, else wrap up.
                nxt = "reporter" if has_analysis else "analyst"
                decision = {
                    "next": nxt,
                    "instruction": decision.get("instruction") or (
                        "Write the final report." if nxt == "reporter" else f"Analyze the data to answer: {state['question']}"
                    ),
                    "reason": "Fallback: orchestrator reply could not be parsed.",
                }
            decision["next"] = nxt

        instruction = str(decision.get("instruction") or "")
        return {
            "iterations": iterations,
            "next_agent": decision["next"],
            "instruction": instruction,
            "steps": [{
                "agent": "orchestrator",
                "instruction": f"-> {decision['next']}: {instruction}",
                "output": str(decision.get("reason", "")),
                "ok": True,
                "model": used_model,
            }],
        }

    return orchestrator


def route(state: AnalysisState) -> str:
    return state.get("next_agent", "reporter")
