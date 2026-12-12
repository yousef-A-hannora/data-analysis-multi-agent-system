"""LangGraph wiring: orchestrator-based (supervisor) architecture.

    START -> profiler -> orchestrator --(route)--> analyst    --+
                              ^                   visualizer --+--> back to orchestrator
                              |                   reporter   --> END
                              +-----------------------------------+
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from langgraph.graph import END, START, StateGraph

from .agents.coders import make_analyst, make_visualizer
from .agents.orchestrator import make_orchestrator, route
from .agents.profiler import make_profiler
from .agents.reporter import make_reporter
from .config import PROJECT_ROOT, Settings, load_settings
from .llm import LLMClient, OpenRouterLLM
from .state import AnalysisState


def build_graph(llm: LLMClient, settings: Settings):
    g = StateGraph(AnalysisState)
    g.add_node("profiler", make_profiler())
    g.add_node("orchestrator", make_orchestrator(llm, settings))
    g.add_node("analyst", make_analyst(llm, settings))
    g.add_node("visualizer", make_visualizer(llm, settings))
    g.add_node("reporter", make_reporter(llm))

    g.add_edge(START, "profiler")
    g.add_edge("profiler", "orchestrator")
    g.add_conditional_edges("orchestrator", route, {"analyst": "analyst", "visualizer": "visualizer", "reporter": "reporter"})
    g.add_edge("analyst", "orchestrator")
    g.add_edge("visualizer", "orchestrator")
    g.add_edge("reporter", END)
    return g.compile()


def new_output_dir() -> str:
    return str(PROJECT_ROOT / "outputs" / datetime.now().strftime("%Y%m%d-%H%M%S"))


def initial_state(question: str, data_path: str, output_dir: str) -> AnalysisState:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    return {"question": question, "data_path": str(Path(data_path).resolve()), "output_dir": output_dir,
            "steps": [], "figures": [], "iterations": 0}


def recursion_limit(settings: Settings) -> int:
    # profiler + (orchestrator + worker) per iteration + final orchestrator/reporter, with headroom
    return 2 * settings.max_iterations + 10


def run_analysis(question: str, data_path: str, output_dir: str | None = None,
                 llm: LLMClient | None = None, settings: Settings | None = None) -> AnalysisState:
    settings = settings or load_settings()
    llm = llm or OpenRouterLLM(settings)
    graph = build_graph(llm, settings)
    state = initial_state(question, data_path, output_dir or new_output_dir())
    return graph.invoke(state, {"recursion_limit": recursion_limit(settings)})
