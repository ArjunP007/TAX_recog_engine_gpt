from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "").strip()
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-5.1").strip() or "gpt-5.1"
    openai_timeout_seconds: float = float(os.getenv("OPENAI_TIMEOUT_SECONDS", "30"))
    # Defaults optimized for deterministic extraction tasks
    openai_default_temperature: float = float(os.getenv("OPENAI_TEMPERATURE", "0"))
    openai_max_retries: int = int(os.getenv("OPENAI_MAX_RETRIES", "3"))
    openai_backoff_base: float = float(os.getenv("OPENAI_BACKOFF_BASE", "1.0"))


def get_settings() -> Settings:
    return Settings()
