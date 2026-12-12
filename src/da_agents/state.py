"""Shared LangGraph state passed between the orchestrator and worker agents."""
from __future__ import annotations

import operator
from typing import Annotated, TypedDict


class Step(TypedDict, total=False):
    agent: str          # profiler | orchestrator | analyst | visualizer | reporter
    instruction: str    # what the agent was asked to do
    output: str         # what it produced (printed results, decision, report...)
    code: str           # code that ran (analyst / visualizer)
    ok: bool
    figures: list[str]
    model: str          # which OpenRouter model answered


class AnalysisState(TypedDict, total=False):
    question: str
    data_path: str
    output_dir: str
    profile: str
    steps: Annotated[list[Step], operator.add]
    figures: Annotated[list[str], operator.add]
    next_agent: str
    instruction: str
    iterations: int
    report: str
