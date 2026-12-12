# Multi-Agent Data Analyst (LangGraph + OpenRouter free models)

Ask a question about a CSV/Excel file; an **orchestrator** agent plans the work and
delegates to specialist agents, then a reporter writes a Markdown report with charts.

```
START -> Profiler -> Orchestrator --route--> Analyst    --+
                         ^                   Visualizer --+--> back to Orchestrator
                         |                   Reporter   --> END
                         +-----------------------------------+
```

| Agent | Role | Uses LLM |
|---|---|---|
| Profiler | Column types, missing values, stats, sample rows | No (saves quota) |
| Orchestrator | Chooses next agent + writes its instruction (JSON) | Yes |
| Analyst | Writes & runs pandas code; repairs it on errors (up to 3x) | Yes |
| Visualizer | Writes & runs matplotlib code; charts saved as PNG | Yes |
| Reporter | Final Markdown report (`report.md`) | Yes |

## Tutorial

[`tutorial.ipynb`](tutorial.ipynb) walks through the whole project step by step: architecture,
the LLM layer, the code sandbox, shared state, each agent, the graph, a fake-LLM test drive and a live run.
An Arabic version is in [`tutorial_ar.ipynb`](tutorial_ar.ipynb) (نسخة عربية من الدرس).

## Setup (Windows / PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env   # then put your OPENROUTER_API_KEY in .env
```

## Run

Web UI:
```powershell
.venv\Scripts\python -m streamlit run app.py
```

CLI:
```powershell
.venv\Scripts\python main.py sample_data/sales.csv "Which region and product drive revenue?"
```

Outputs (report + charts) go to `outputs/<timestamp>/`.

## Configuration (`.env`)

- `OPENROUTER_MODELS` — comma-separated free models tried in order (fallback on rate limits/errors).
  Leave empty to auto-pick free models from OpenRouter's model list.
- `MAX_ITERATIONS` (8), `MAX_CODE_RETRIES` (3), `CODE_TIMEOUT` seconds (60).

## Notes

- Free models are rate-limited (~20 req/min, low daily cap). One question uses ~4–10 calls.
- Agents don't use tool calling (free models are unreliable at it); they return JSON / code
  blocks that the code parses.
- Generated code runs in a separate process with a timeout, but it is **not a security sandbox**.
  Use only data you trust.

## Tests

```powershell
.venv\Scripts\python -m pytest
```
Tests use a fake LLM, so they don't consume API quota.

## Project layout

```
src/da_agents/
  config.py        settings from .env, free-model discovery
  llm.py           OpenRouter client with fallback, JSON/code parsing
  data.py          dataset loading + profiling
  sandbox.py       runs generated code in a subprocess
  state.py         LangGraph shared state
  graph.py         graph wiring + run_analysis()
  agents/          orchestrator, profiler, coders (analyst/visualizer), reporter, prompts
app.py             Streamlit UI
main.py            CLI
```
