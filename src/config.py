"""Settings read from environment variables (and .env)."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Large enough that nearly every slide stays in one piece.
CHUNK_TOKENS = 800
CHUNK_OVERLAP_TOKENS = 80


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class Settings:
    api_key: str
    chat_model: str = "anthropic/claude-haiku-5.5"
    embedding_model: str = "openai/text-embedding-3-small"
    # Deliberately lenient: it only rejects clearly unrelated questions.
    min_similarity: float = 0.2
    top_k: int = 6
    # Let the chat model reorder search results. Slower; see the README.
    rerank: bool = False
    # Read pages with formulas, pictures or broken text from an image.
    vision: bool = True
    vision_model: str = ""  # empty: same as chat_model
    max_vision_pages: int = 200  # per PDF, to limit the cost of a whole textbook
    # Show the raw passages behind each answer.
    debug: bool = False
    data_dir: Path = ROOT / "data"


def _flag(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    return raw in ("1", "true", "yes", "on") if raw else default


def _count(name: str, default: int, smallest: int) -> int:
    raw = os.getenv(name) or str(default)
    try:
        value = int(raw)
    except ValueError:
        value = smallest - 1
    if value < smallest:
        raise ConfigError(f"{name} must be a whole number from {smallest}, got {raw!r}.")
    return value


def load_settings() -> Settings:
    load_dotenv(ROOT / ".env")
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise ConfigError(
            "OPENROUTER_API_KEY is not set. Copy .env.example to .env, "
            "add your key, and restart the app."
        )
    raw = os.getenv("MIN_SIMILARITY") or str(Settings.min_similarity)
    try:
        min_similarity = float(raw)
    except ValueError:
        raise ConfigError(f"MIN_SIMILARITY must be a number, got {raw!r}.") from None
    return Settings(
        api_key=api_key,
        chat_model=os.getenv("CHAT_MODEL") or Settings.chat_model,
        embedding_model=os.getenv("EMBEDDING_MODEL") or Settings.embedding_model,
        min_similarity=min_similarity,
        top_k=_count("TOP_K", Settings.top_k, 1),
        rerank=_flag("RERANK", Settings.rerank),
        vision=_flag("VISION", Settings.vision),
        vision_model=os.getenv("VISION_MODEL") or Settings.vision_model,
        max_vision_pages=_count("MAX_VISION_PAGES", Settings.max_vision_pages, 0),
        debug=_flag("DEBUG_SOURCES", Settings.debug),
    )
