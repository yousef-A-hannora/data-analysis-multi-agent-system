"""Reporter agent: writes the final Markdown report and saves it as report.md."""
from __future__ import annotations

from pathlib import Path

from ..llm import LLMClient
from ..state import AnalysisState
from . import prompts
from .common import clip, history_text, model_name


def make_reporter(llm: LLMClient):
    def reporter(state: AnalysisState) -> dict:
        figures = [Path(f).name for f in state.get("figures", [])]
        user = (
            f"User question: {state['question']}\n\n"
            f"Dataset profile:\n{clip(state.get('profile', ''), 2500)}\n\n"
            f"Analysis results:\n{history_text(state, per_step=2500)}\n\n"
            f"Chart files available to embed: {', '.join(figures) if figures else '(none)'}"
        )
        report = llm.complete(prompts.REPORTER, user).strip()
        out = Path(state["output_dir"])
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.md").write_text(report, encoding="utf-8")
        return {
            "report": report,
            "steps": [{"agent": "reporter", "instruction": "Write final report", "output": report,
                       "ok": True, "model": model_name(llm)}],
        }

    return reporter
