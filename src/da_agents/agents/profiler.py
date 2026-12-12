"""Profiler agent: describes the dataset. Deterministic (no LLM call) to save free-tier quota."""
from __future__ import annotations

from ..data import load_dataset, profile_dataframe
from ..state import AnalysisState


def make_profiler():
    def profiler(state: AnalysisState) -> dict:
        try:
            profile = profile_dataframe(load_dataset(state["data_path"]))
            ok = True
        except Exception as e:
            profile, ok = f"Could not load dataset: {e}", False
        return {
            "profile": profile,
            "iterations": 0,
            "steps": [{"agent": "profiler", "instruction": "Profile the dataset", "output": profile, "ok": ok}],
        }

    return profiler
