from __future__ import annotations

from dataclasses import dataclass
from dotenv import load_dotenv
import os


@dataclass(frozen=True)
class Settings:
    mistral_api_key: str
    mistral_model: str = "mistral-large-latest"
    logs_dir: str = "logs"


def load_settings() -> Settings:
    load_dotenv()

    api_key = os.getenv("MISTRAL_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "MISTRAL_API_KEY is missing. Put it into .env (see .env.example)."
        )

    model = os.getenv("MISTRAL_MODEL", "mistral-large-latest").strip() or "mistral-large-latest"
    logs_dir = os.getenv("LOGS_DIR", "logs").strip() or "logs"

    return Settings(mistral_api_key=api_key, mistral_model=model, logs_dir=logs_dir)