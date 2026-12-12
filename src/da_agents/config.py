"""Settings loaded from environment / .env file."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import requests
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_URL = "https://openrouter.ai/api/v1/models"


@dataclass
class Settings:
    api_key: str
    models: list[str]
    max_iterations: int = 8
    max_code_retries: int = 3
    code_timeout: int = 60


def discover_free_models(limit: int = 5) -> list[str]:
    """Ask OpenRouter which models are free right now (largest context first)."""
    data = requests.get(MODELS_URL, timeout=30).json()["data"]
    free = [m for m in data if m["id"].endswith(":free")]
    free.sort(key=lambda m: -(m.get("context_length") or 0))
    return [m["id"] for m in free[:limit]]


def load_settings() -> Settings:
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set. Put it in the .env file.")
    models = [m.strip() for m in os.getenv("OPENROUTER_MODELS", "").split(",") if m.strip()]
    if not models:
        models = discover_free_models()
    return Settings(
        api_key=api_key,
        models=models,
        max_iterations=int(os.getenv("MAX_ITERATIONS", 8)),
        max_code_retries=int(os.getenv("MAX_CODE_RETRIES", 3)),
        code_timeout=int(os.getenv("CODE_TIMEOUT", 60)),
    )
