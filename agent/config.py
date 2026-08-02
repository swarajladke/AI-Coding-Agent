"""Runtime configuration.

The agent talks to OpenRouter through its OpenAI-compatible endpoint, so any
model available there can be swapped in with an environment variable and no
code change. The only hard requirement is tool-calling support.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

DEFAULT_OPENROUTER_MODEL = "deepseek/deepseek-chat-v3-0324"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"


@dataclass(frozen=True)
class Settings:
    api_key: str
    model: str
    base_url: str = OPENROUTER_BASE_URL
    temperature: float = 0.0
    max_explore_steps: int = 14
    max_edit_steps: int = 22
    max_repair_attempts: int = 2


def load_settings(model: str | None = None) -> Settings:
    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    openrouter_key = os.environ.get("OPENROUTER_API_KEY", "").strip()

    if groq_key:
        api_key = groq_key
        base_url = os.environ.get("OPENAI_BASE_URL", GROQ_BASE_URL)
        default_model = DEFAULT_GROQ_MODEL
    elif openrouter_key:
        api_key = openrouter_key
        base_url = os.environ.get("OPENAI_BASE_URL", OPENROUTER_BASE_URL)
        default_model = DEFAULT_OPENROUTER_MODEL
    else:
        raise SystemExit(
            "Neither GROQ_API_KEY nor OPENROUTER_API_KEY is set. Add your key to .env"
        )

    selected_model = model or os.environ.get("AGENT_MODEL", default_model)
    return Settings(
        api_key=api_key,
        model=selected_model,
        base_url=base_url,
    )
