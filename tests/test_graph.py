import pandas as pd
import pytest

from da_agents.config import Settings
from da_agents.graph import run_analysis


class FakeLLM:
    """Returns scripted replies per agent, keyed by a marker in the system prompt."""

    def __init__(self, script: dict[str, list[str]]):
        self.script = {k: list(v) for k, v in script.items()}
        self.calls: list[str] = []
        self.prompts: list[str] = []

    def complete(self, system: str, user: str) -> str:
        for role in ("ORCHESTRATOR", "ANALYST", "VISUALIZER", "REPORTER"):
            if role in system:
                self.calls.append(role)
                self.prompts.append(user)
                replies = self.script[role]
                return replies.pop(0) if len(replies) > 1 else replies[0]
        raise AssertionError("unknown agent")


@pytest.fixture
def csv_path(tmp_path):
    p = tmp_path / "sales.csv"
    pd.DataFrame({"region": ["N", "S", "N", "E"], "sales": [10, 20, 30, 40]}).to_csv(p, index=False)
    return str(p)


@pytest.fixture
def settings():
    return Settings(api_key="x", models=["m:free"], max_iterations=4, max_code_retries=2, code_timeout=60)


def test_full_route_produces_report(tmp_path, csv_path, settings):
    llm = FakeLLM({
        "ORCHESTRATOR": [
            '{"next": "analyst", "instruction": "total sales by region", "reason": "need numbers"}',
            '```json\n{"next": "visualizer", "instruction": "bar chart of sales by region"}\n```',
            '{"next": "reporter", "instruction": "summarize"}',
        ],
        "ANALYST": ["```python\nprint(df.groupby('region')['sales'].sum())\n```"],
        "VISUALIZER": ["```python\ndf.groupby('region')['sales'].sum().plot(kind='bar')\n```"],
        "REPORTER": ["# Report\nNorth leads."],
    })
    state = run_analysis("Which region sells most?", csv_path, str(tmp_path / "out"), llm=llm, settings=settings)
    agents = [s["agent"] for s in state["steps"]]
    assert agents == ["profiler", "orchestrator", "analyst", "orchestrator", "visualizer", "orchestrator", "reporter"]
    assert "N" in state["steps"][2]["output"] and "40" in state["steps"][2]["output"]
    assert len(state["figures"]) == 1
    assert state["report"].startswith("# Report")
    assert (tmp_path / "out" / "report.md").exists()
    # analyst output was passed to the reporter
    assert "40" in llm.prompts[-1]


def test_analyst_repairs_failing_code(tmp_path, csv_path, settings):
    llm = FakeLLM({
        "ORCHESTRATOR": ['{"next": "analyst", "instruction": "mean sales"}', '{"next": "reporter"}'],
        "ANALYST": ["print(df['salez'].mean())", "print(df['sales'].mean())"],
        "REPORTER": ["done"],
    })
    state = run_analysis("avg?", csv_path, str(tmp_path / "out"), llm=llm, settings=settings)
    analyst = [s for s in state["steps"] if s["agent"] == "analyst"][0]
    assert analyst["ok"] and "25" in analyst["output"]
    assert llm.calls.count("ANALYST") == 2
    assert "salez" in llm.prompts[2]  # error was fed back on the retry


def test_max_iterations_forces_reporter(tmp_path, csv_path, settings):
    llm = FakeLLM({
        "ORCHESTRATOR": ['{"next": "analyst", "instruction": "again"}'],
        "ANALYST": ["print(1)"],
        "REPORTER": ["final"],
    })
    state = run_analysis("loop", csv_path, str(tmp_path / "out"), llm=llm, settings=settings)
    assert state["report"] == "final"
    assert llm.calls.count("ORCHESTRATOR") <= settings.max_iterations


def test_garbage_orchestrator_output_still_finishes(tmp_path, csv_path, settings):
    llm = FakeLLM({
        "ORCHESTRATOR": ["I am not sure what to do", '{"next": "dance"}'],
        "ANALYST": ["print(df.shape)"],
        "REPORTER": ["ok"],
    })
    state = run_analysis("?", csv_path, str(tmp_path / "out"), llm=llm, settings=settings)
    assert state["report"] == "ok"
