"""
utils.py — Shared utilities: config loading, safe getters, text normalisation.
"""

import re
import yaml
import logging
from pathlib import Path
from datetime import date, datetime
from typing import Any, Optional

logger = logging.getLogger(__name__)

# ─── Config ────────────────────────────────────────────────────────────────────

def load_config(config_path: str = "config.yaml") -> dict:
    """Load YAML config file. Returns empty dict on failure."""
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except FileNotFoundError:
        logger.warning("config.yaml not found, using defaults.")
        return {}
    except yaml.YAMLError as e:
        logger.error(f"Bad YAML in config: {e}")
        return {}


# ─── Safe accessors ────────────────────────────────────────────────────────────

def safe_get(obj: Any, *keys, default=None) -> Any:
    """Safely traverse nested dicts/lists without raising KeyError/TypeError."""
    cur = obj
    for key in keys:
        if cur is None:
            return default
        try:
            cur = cur[key]
        except (KeyError, IndexError, TypeError):
            return default
    return cur if cur is not None else default


def safe_float(val, default: float = 0.0) -> float:
    """Convert value to float safely."""
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def safe_int(val, default: int = 0) -> int:
    """Convert value to int safely."""
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


# ─── Date utilities ────────────────────────────────────────────────────────────

def parse_date(date_str: Optional[str]) -> Optional[date]:
    """Parse ISO date string (YYYY-MM-DD) to date object."""
    if not date_str:
        return None
    try:
        return datetime.strptime(str(date_str)[:10], "%Y-%m-%d").date()
    except ValueError:
        return None


def days_since(date_str: Optional[str], reference: Optional[date] = None) -> Optional[int]:
    """Return days since a date string (from today or reference date)."""
    d = parse_date(date_str)
    if d is None:
        return None
    ref = reference or date.today()
    return (ref - d).days


# ─── Text utilities ────────────────────────────────────────────────────────────

def normalise_text(text: str) -> str:
    """Lowercase, remove punctuation (keep spaces), collapse whitespace."""
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def truncate(text: str, max_chars: int = 200) -> str:
    """Truncate text to max_chars for display."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0] + "…"


# ─── Normalisation helpers ─────────────────────────────────────────────────────

def clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    """Clamp float to [lo, hi]."""
    return max(lo, min(hi, value))


def normalise_score(raw: float, lo: float = 0.0, hi: float = 1.0) -> float:
    """Alias for clamp — ensures score is always 0–1."""
    return clamp(raw, lo, hi)


# ─── Skill name normalisation ──────────────────────────────────────────────────

# Canonical aliases: maps various spellings to a canonical form
SKILL_ALIASES: dict[str, str] = {
    "ml": "machine learning",
    "ai": "artificial intelligence",
    "nlp": "natural language processing",
    "llm": "large language models",
    "llms": "large language models",
    "dl": "deep learning",
    "cv": "computer vision",
    "rl": "reinforcement learning",
    "sql": "sql",
    "py": "python",
    "pytorch": "pytorch",
    "tensorflow": "tensorflow",
    "tf": "tensorflow",
    "aws": "aws",
    "gcp": "gcp",
    "azure": "azure",
    "k8s": "kubernetes",
    "es": "elasticsearch",
    "faiss": "faiss",
    "bm25": "bm25",
    "rag": "retrieval augmented generation",
    "lora": "lora",
    "qlora": "qlora",
    "peft": "peft",
    "xgb": "xgboost",
    "xgboost": "xgboost",
    "lgbm": "lightgbm",
    "lightgbm": "lightgbm",
    "bert": "bert",
    "gpt": "gpt",
    "t5": "t5",
    "spark": "apache spark",
    "pyspark": "apache spark",
    "airflow": "apache airflow",
    "kafka": "apache kafka",
    "dbt": "dbt",
}


def normalise_skill(skill_name: str) -> str:
    """Return canonical lowercase skill name."""
    lower = skill_name.lower().strip()
    return SKILL_ALIASES.get(lower, lower)
