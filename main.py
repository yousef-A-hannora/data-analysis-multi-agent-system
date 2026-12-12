"""Command-line entry point.

Usage:
    python main.py sample_data/sales.csv "Which region and product drive revenue?"
"""
from __future__ import annotations

import argparse
import sys

sys.path.insert(0, "src")

from da_agents.config import load_settings  # noqa: E402
from da_agents.graph import build_graph, initial_state, new_output_dir, recursion_limit  # noqa: E402
from da_agents.llm import OpenRouterLLM  # noqa: E402

ICONS = {"profiler": "[PROFILER]", "orchestrator": "[ORCHESTRATOR]", "analyst": "[ANALYST]",
         "visualizer": "[VISUALIZER]", "reporter": "[REPORTER]"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-agent data analysis (LangGraph + OpenRouter free models)")
    parser.add_argument("data", help="Path to a .csv / .xlsx / .tsv / .parquet file")
    parser.add_argument("question", help="Your question about the data")
    parser.add_argument("--out", default=None, help="Output folder (default: outputs/<timestamp>)")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    settings = load_settings()
    llm = OpenRouterLLM(settings)
    graph = build_graph(llm, settings)
    out_dir = args.out or new_output_dir()
    print(f"Models: {', '.join(settings.models)}\nOutput: {out_dir}\n")

    final_report = ""
    for update in graph.stream(initial_state(args.question, args.data, out_dir),
                               {"recursion_limit": recursion_limit(settings)}, stream_mode="updates"):
        for node, delta in update.items():
            for step in delta.get("steps", []):
                model = f"  ({step['model']})" if step.get("model") else ""
                print(f"{ICONS.get(node, node)} {step.get('instruction', '')}{model}")
                if node in ("analyst", "visualizer"):
                    status = "ok" if step.get("ok") else "FAILED"
                    print(f"  status: {status}")
                    print("  " + step.get("output", "").replace("\n", "\n  ")[:1500])
                elif node == "orchestrator":
                    print(f"  reason: {step.get('output', '')}")
                print()
            if node == "reporter":
                final_report = delta.get("report", "")

    print("=" * 70 + "\n" + final_report + "\n" + "=" * 70)
    print(f"Report and charts saved in: {out_dir}")


if __name__ == "__main__":
    main()
