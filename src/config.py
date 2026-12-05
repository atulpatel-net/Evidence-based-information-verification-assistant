"""Application configuration and logging setup.

Loads environment variables from `.env` without loading any ML models or
initializing external API clients at import time.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR: Path = Path(__file__).resolve().parent.parent

# Load .env if present; existing process environment variables take precedence.
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings loaded from environment variables."""

    base_dir: Path
    deberta_model_path: Path
    deberta_api_url: str
    deberta_api_key: str
    tavily_api_key: str
    qwen_api_url: str
    qwen_api_key: str
    tesseract_cmd: str
    log_level: str

    # Preserved model & ranking defaults from notebook configuration
    deberta_max_length: int = 384
    minilm_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"


def get_settings() -> Settings:
    """Return runtime settings resolved from environment variables."""
    raw_deberta = os.getenv(
        "DEBERTA_MODEL_PATH", "models/three_class_verifier_final"
    ).strip()
    deberta_path = Path(raw_deberta)
    if not deberta_path.is_absolute():
        deberta_path = BASE_DIR / deberta_path

    return Settings(
        base_dir=BASE_DIR,
        deberta_model_path=deberta_path,
        deberta_api_url=os.getenv("DEBERTA_API_URL", "").strip(),
        deberta_api_key=os.getenv("DEBERTA_API_KEY", "").strip(),
        tavily_api_key=os.getenv("TAVILY_API_KEY", "").strip(),
        qwen_api_url=os.getenv("QWEN_API_URL", "").strip(),
        qwen_api_key=os.getenv("QWEN_API_KEY", "").strip(),
        tesseract_cmd=os.getenv("TESSERACT_CMD", "").strip(),
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO",
    )


def setup_logging(level: str | None = None) -> logging.Logger:
    """Configure root logging and return the application logger."""
    resolved_level = (level or get_settings().log_level).upper()
    logging.basicConfig(
        level=getattr(logging, resolved_level, logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    return logging.getLogger("info_veri_assis")
