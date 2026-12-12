"""OpenRouter LLM client with model fallback, plus helpers to parse model output.

Agents never use tool calling (free models are unreliable at it); they get plain text
back and we parse JSON / code blocks out of it ourselves.
"""
from __future__ import annotations

import json
import re
import time
from typing import Protocol

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from .config import Settings

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


class LLMError(RuntimeError):
    pass


class LLMClient(Protocol):
    def complete(self, system: str, user: str) -> str: ...


class OpenRouterLLM:
    """Tries each configured free model in order until one answers."""

    def __init__(self, settings: Settings, retry_delay: float = 2.0, rounds: int = 2):
        self.settings = settings
        self.retry_delay = retry_delay
        self.rounds = rounds  # full passes over the model list before giving up
        self.last_model: str | None = None
        self._clients: dict[str, ChatOpenAI] = {}

    def _client(self, model: str) -> ChatOpenAI:
        if model not in self._clients:
            self._clients[model] = ChatOpenAI(
                model=model,
                api_key=self.settings.api_key,
                base_url=OPENROUTER_BASE_URL,
                temperature=0.1,
                timeout=120,
                max_retries=0,  # we handle retries/fallback ourselves
            )
        return self._clients[model]

    def _call_model(self, model: str, system: str, user: str) -> str:
        resp = self._client(model).invoke([SystemMessage(content=system), HumanMessage(content=user)])
        content = resp.content
        if isinstance(content, list):  # some providers return content parts
            content = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
        return content or ""

    def complete(self, system: str, user: str) -> str:
        errors: list[str] = []
        for round_no in range(self.rounds):
            for model in self.settings.models:
                try:
                    text = self._call_model(model, system, user)
                    if text.strip():
                        self.last_model = model
                        return text
                    errors.append(f"{model}: empty response")
                except Exception as e:  # rate limit, provider error, timeout...
                    errors.append(f"{model}: {str(e)[:200]}")
            if round_no < self.rounds - 1:
                time.sleep(self.retry_delay * (round_no + 1))
        raise LLMError("All models failed:\n" + "\n".join(errors[-len(self.settings.models):]))


_FENCE_RE = re.compile(r"```(?:json|python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def parse_json(text: str) -> dict:
    """Extract the first JSON object from model output (raw, fenced or prose-wrapped)."""
    candidates = [m.group(1) for m in _FENCE_RE.finditer(text)] + [text]
    for cand in candidates:
        cand = cand.strip()
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        # scan for a balanced {...} block
        start = cand.find("{")
        while start != -1:
            depth, in_str, esc = 0, False, False
            for i in range(start, len(cand)):
                ch = cand[i]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                elif ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            obj = json.loads(cand[start : i + 1])
                            if isinstance(obj, dict):
                                return obj
                        except json.JSONDecodeError:
                            pass
                        break
            start = cand.find("{", start + 1)
    raise ValueError(f"No JSON object found in model output: {text[:200]!r}")


def extract_code(text: str) -> str:
    """Return the first fenced code block, or the whole text if there is none."""
    m = _FENCE_RE.search(text)
    return (m.group(1) if m else text).strip()
