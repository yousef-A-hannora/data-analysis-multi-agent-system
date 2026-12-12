# Data Analysis Multi-Agent System — Design (short)

## Intent
An orchestrator-based multi-agent system (LangGraph) that answers natural-language
questions about a tabular dataset, using only free OpenRouter models. Likely a course
project (NTI) to demonstrate the orchestrator pattern.

## Goals
- User supplies a CSV/Excel file + a question; system returns findings, charts, and a Markdown report.
- Orchestrator plans, routes to workers, reviews results, decides next step / finish.
- Workers: Profiler, Analyst (pandas code + self-repair), Visualizer (matplotlib PNGs), Reporter.
- Streamlit UI showing each agent's steps live; also a CLI.

## Non-goals / anti-goals
- Not a secure sandbox: generated code runs locally (fine for demos, not untrusted input).
- No database connectors, no auth, no multi-user.
- Must not depend on tool-calling support (free models are unreliable at it).

## Constraints
- Free OpenRouter models: ~20 req/min, low daily cap → minimal calls, retry with backoff, fallback model list.
- API key in `.env` only (`OPENROUTER_API_KEY`), never in code; `.env` git-ignored.

## Approaches
1. **Supervisor graph with structured JSON routing (chosen)** — orchestrator node returns JSON
   `{next_agent, instruction}`; workers are graph nodes; conditional edges route back to orchestrator.
   Works with any chat model, easy to visualize, explicit loop cap.
2. Tool-calling supervisor (`create_supervisor` / handoff tools) — less code, but depends on
   tool-calling, which free models do poorly.
3. Fixed pipeline (profile→analyze→plot→report) — reliable but not really orchestration.

## Builder's calls
- Python + venv, `langgraph`, `langchain-openai` (OpenRouter is OpenAI-compatible), pandas, matplotlib, streamlit.
- Model list configurable in `.env`; default chain of free models with fallback.
- Max orchestrator iterations (default 8) and max code-repair retries (default 3).
