"""Helpers shared by agents."""
from __future__ import annotations

from ..state import AnalysisState


def clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + " ...[truncated]"


def history_text(state: AnalysisState, per_step: int = 1500) -> str:
    """Summary of completed worker steps, for the next agent's context."""
    parts = []
    n = 0
    for s in state.get("steps", []):
        if s["agent"] not in ("analyst", "visualizer"):
            continue
        n += 1
        status = "OK" if s.get("ok") else "FAILED"
        figs = ", ".join(f.split("/")[-1].split("\\")[-1] for f in s.get("figures", []))
        parts.append(
            f"### Step {n} - {s['agent']} [{status}]\nTask: {s.get('instruction', '')}\n"
            f"Result:\n{clip(s.get('output', ''), per_step)}" + (f"\nCharts: {figs}" if figs else "")
        )
    return "\n\n".join(parts) if parts else "(no steps yet)"


def model_name(llm) -> str:
    return getattr(llm, "last_model", None) or ""
