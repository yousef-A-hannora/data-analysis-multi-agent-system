"""Streamlit UI.  Run:  streamlit run app.py"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from da_agents.config import load_settings  # noqa: E402
from da_agents.data import load_dataset  # noqa: E402
from da_agents.graph import build_graph, initial_state, new_output_dir, recursion_limit  # noqa: E402
from da_agents.llm import LLMError, OpenRouterLLM  # noqa: E402

st.set_page_config(page_title="Multi-Agent Data Analyst", page_icon="📊", layout="wide")

LABELS = {"profiler": "📋 Profiler", "orchestrator": "🧭 Orchestrator", "analyst": "🔢 Analyst",
          "visualizer": "📈 Visualizer", "reporter": "📝 Reporter"}


@st.cache_resource
def get_settings():
    return load_settings()


def render_report(report: str, out_dir: str) -> None:
    """Render Markdown, replacing ![..](file.png) with real images from the run folder."""
    parts = re.split(r"!\[([^\]]*)\]\(([^)]+)\)", report)
    for i in range(0, len(parts), 3):
        if parts[i].strip():
            st.markdown(parts[i])
        if i + 2 < len(parts):
            img = Path(out_dir) / Path(parts[i + 2]).name
            if img.exists():
                st.image(str(img), caption=parts[i + 1] or None)


st.title("📊 Multi-Agent Data Analyst")
st.caption("LangGraph orchestrator + specialist agents · free OpenRouter models")

try:
    settings = get_settings()
except Exception as e:
    st.error(f"Configuration error: {e}")
    st.stop()

with st.sidebar:
    st.subheader("Models (tried in order)")
    for m in settings.models:
        st.code(m, language=None)
    st.caption(f"Max orchestrator steps: {settings.max_iterations} · code retries: {settings.max_code_retries}")
    st.warning("Generated code runs on this machine. Use only data you trust.", icon="⚠️")

uploaded = st.file_uploader("Upload a dataset", type=["csv", "xlsx", "xls", "tsv", "parquet"])
use_sample = st.checkbox("Use the sample sales dataset", value=uploaded is None)

data_path = None
if uploaded is not None:
    out_dir_for_upload = Path("outputs/uploads")
    out_dir_for_upload.mkdir(parents=True, exist_ok=True)
    data_path = out_dir_for_upload / uploaded.name
    data_path.write_bytes(uploaded.getvalue())
elif use_sample:
    data_path = Path("sample_data/sales.csv")

if data_path:
    try:
        preview = load_dataset(str(data_path))
        with st.expander(f"Preview: {Path(data_path).name} — {preview.shape[0]} rows × {preview.shape[1]} columns"):
            st.dataframe(preview.head(50), use_container_width=True)
    except Exception as e:
        st.error(f"Could not read the file: {e}")
        data_path = None

question = st.text_area("Your question", placeholder="e.g. Which region and product drive revenue, and do discounts increase sales?")
run = st.button("Run analysis", type="primary", disabled=not (data_path and question.strip()))

if run:
    out_dir = new_output_dir()
    llm = OpenRouterLLM(settings)
    graph = build_graph(llm, settings)
    report = ""
    st.subheader("Agent activity")
    status = st.status("Agents are working...", expanded=True)
    try:
        for update in graph.stream(initial_state(question, str(data_path), out_dir),
                                   {"recursion_limit": recursion_limit(settings)}, stream_mode="updates"):
            for node, delta in update.items():
                for step in delta.get("steps", []):
                    label = LABELS.get(node, node)
                    model = f" · `{step['model']}`" if step.get("model") else ""
                    if node == "orchestrator":
                        status.markdown(f"**{label}** {step['instruction']}{model}  \n_{step.get('output', '')}_")
                    elif node in ("analyst", "visualizer"):
                        icon = "✅" if step.get("ok") else "❌"
                        with status.expander(f"{icon} {label}: {step.get('instruction', '')[:90]}"):
                            st.code(step.get("code", ""), language="python")
                            st.text(step.get("output", ""))
                            for f in step.get("figures", []):
                                st.image(f)
                    elif node == "profiler":
                        with status.expander(f"{label}: dataset profile"):
                            st.text(step.get("output", ""))
                    elif node == "reporter":
                        status.markdown(f"**{label}** wrote the final report{model}")
                if node == "reporter":
                    report = delta.get("report", "")
        status.update(label="Done", state="complete", expanded=False)
    except LLMError as e:
        status.update(label="Models unavailable", state="error")
        st.error(f"All free models failed (rate limit or outage). Wait a minute and try again.\n\n{e}")
    except Exception as e:
        status.update(label="Error", state="error")
        st.exception(e)

    if report:
        st.subheader("Report")
        render_report(report, out_dir)
        st.download_button("Download report (Markdown)", report, file_name="report.md")
        st.caption(f"Saved to {out_dir}")
