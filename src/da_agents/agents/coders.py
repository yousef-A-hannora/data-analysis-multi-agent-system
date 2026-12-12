"""Analyst and Visualizer agents: write code, run it, repair it on errors."""
from __future__ import annotations

from ..config import Settings
from ..llm import LLMClient, extract_code
from ..sandbox import run_code
from ..state import AnalysisState
from . import prompts
from .common import clip, history_text, model_name


def _make_coder(name: str, system_prompt: str, llm: LLMClient, settings: Settings):
    def coder(state: AnalysisState) -> dict:
        instruction = state.get("instruction") or state["question"]
        base = (
            f"Overall question: {state['question']}\n\n"
            f"Your task: {instruction}\n\n"
            f"Dataset profile:\n{clip(state.get('profile', ''), 4000)}\n\n"
            f"Earlier results:\n{history_text(state, per_step=800)}"
        )
        prompt, code, result = base, "", None
        for attempt in range(settings.max_code_retries + 1):
            code = extract_code(llm.complete(system_prompt, prompt))
            result = run_code(code, state["data_path"], state["output_dir"], timeout=settings.code_timeout)
            if result.ok:
                break
            prompt = (
                f"{base}\n\nYour previous code:\n```python\n{code}\n```\n"
                f"It failed with this error:\n{clip(result.error, 2000)}\n\n"
                f"Fix the code (attempt {attempt + 2}). Reply with ONLY one ```python code block."
            )

        output = result.stdout if result.ok else f"{result.stdout}\nERROR:\n{clip(result.error, 1500)}".strip()
        return {
            "steps": [{
                "agent": name,
                "instruction": instruction,
                "code": code,
                "output": output or "(no printed output)",
                "ok": result.ok,
                "figures": result.figures,
                "model": model_name(llm),
            }],
            "figures": result.figures,
        }

    return coder


def make_analyst(llm: LLMClient, settings: Settings):
    return _make_coder("analyst", prompts.ANALYST, llm, settings)


def make_visualizer(llm: LLMClient, settings: Settings):
    return _make_coder("visualizer", prompts.VISUALIZER, llm, settings)
