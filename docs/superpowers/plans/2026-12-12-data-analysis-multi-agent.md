# Data Analysis Multi-Agent System Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** LangGraph orchestrator + worker agents that answer questions about a CSV/Excel file using free OpenRouter models.

**Architecture:** Supervisor graph. `START → profiler → orchestrator`; orchestrator returns JSON `{next, instruction, reason}` and a conditional edge routes to `analyst | visualizer | reporter`; analyst/visualizer return to orchestrator; reporter → `END`. Generated code runs in a subprocess with a timeout.

**Tech Stack:** Python 3.14, langgraph, langchain-openai (OpenRouter base URL), pandas, numpy, matplotlib, openpyxl, streamlit, python-dotenv, pytest.

**Spec:** `docs/superpowers/specs/2026-12-12-data-analysis-multi-agent-design.md`

## Global Constraints
- API key only from env `OPENROUTER_API_KEY` (`.env`, git-ignored). Never in code.
- Only free models (`:free` suffix). Model list from `OPENROUTER_MODELS` (comma-separated) or auto-discovered from `https://openrouter.ai/api/v1/models`.
- No reliance on tool calling: all agent outputs are plain text / JSON parsed by code.
- `MAX_ITERATIONS` default 8, `MAX_CODE_RETRIES` default 3, code timeout 60 s.
- Tests never call the network (fake LLM).

## Review Focus
- Model returns JSON wrapped in prose or ```json fences → `parse_json` still extracts it; invalid `next` → falls back to `reporter`.
- 429 / provider error / empty content → retry next model in list; all fail → clear `LLMError` message.
- Generated code raises or loops forever → error fed back to the model up to 3 times; timeout kills subprocess.
- Orchestrator never chooses reporter → forced to reporter at `MAX_ITERATIONS`.
- Excel file, or CSV with odd encoding → `load_dataset` handles `.xlsx/.xls/.csv` and latin-1 fallback.

---

### Task 1: Project setup + config + LLM client
**Files:** `requirements.txt`, `.env`, `.env.example`, `.gitignore`, `src/da_agents/{__init__,config,llm}.py`, `tests/test_llm.py`
**Produces:** `Settings` (`api_key, models: list[str], max_iterations, max_code_retries, code_timeout`), `load_settings() -> Settings`; `class LLMClient(Protocol): complete(system: str, user: str) -> str`; `OpenRouterLLM(settings)`; `parse_json(text: str) -> dict`; `extract_code(text: str) -> str`; `LLMError`.
- [ ] Tests: `parse_json` handles fenced, prose-wrapped, raw JSON; `extract_code` takes the ```python block or raw text; `OpenRouterLLM` falls through to the 2nd model when the 1st raises (monkeypatched).
- [ ] Implement; run `pytest tests/test_llm.py`.

### Task 2: Data loading + code sandbox
**Files:** `src/da_agents/{data,sandbox}.py`, `tests/test_sandbox.py`
**Produces:** `load_dataset(path: str) -> pd.DataFrame`; `profile_dataframe(df) -> str`; `run_code(code: str, data_path: str, output_dir: str, timeout: int) -> ExecResult(ok: bool, stdout: str, error: str, figures: list[str])`.
- [ ] Tests: printing `df.shape` returns stdout; raising code → `ok=False` with traceback; `while True` → timeout error; a plotted figure → PNG path in `figures`.
- [ ] Implement (subprocess `python -I`, Agg backend, auto-save open figures); run tests.

### Task 3: Agents + graph
**Files:** `src/da_agents/state.py`, `src/da_agents/agents/{orchestrator,profiler,analyst,visualizer,reporter,prompts}.py`, `src/da_agents/graph.py`, `tests/test_graph.py`
**Produces:** `build_graph(llm: LLMClient, settings: Settings) -> CompiledGraph`; `run_analysis(question, data_path, output_dir, llm=None, settings=None) -> dict` (final state).
- [ ] Tests (scripted fake LLM): route profiler→orchestrator→analyst→orchestrator→reporter→END produces `report`; analyst retries once after failing code; orchestrator that always says `analyst` is forced to reporter at max iterations.
- [ ] Implement; run tests.

### Task 4: Interfaces + README + live check
**Files:** `app.py` (Streamlit), `main.py` (CLI), `sample_data/sales.csv`, `README.md`
- [ ] Streamlit: upload, question box, streams each agent step (`graph.stream(stream_mode="updates")`), shows code, output, charts, final report + download.
- [ ] CLI: `python main.py data.csv "question"` → prints steps, writes `outputs/<run>/report.md`.
- [ ] Live run against OpenRouter with sample data; Streamlit smoke test in browser.
