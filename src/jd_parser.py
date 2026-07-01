"""
jd_parser.py — Parse a raw Job Description text into a structured role profile.

No external APIs. Pure text analysis using keyword matching and pattern rules.
All decisions are transparent and auditable.
"""

import re
import logging
from typing import Optional
from src.utils import normalise_text, normalise_skill, load_config

logger = logging.getLogger(__name__)


# ─── Skill taxonomy for this JD type (AI/ML Engineering) ──────────────────────
# These are canonical skill clusters used for matching.

MUST_HAVE_SKILL_KEYWORDS: list[tuple[str, list[str]]] = [
    # (canonical_label, [trigger_words_in_JD])
    ("python",                  ["python"]),
    ("machine learning",        ["machine learning", "ml engineer", "ml systems", "applied ml"]),
    ("embeddings retrieval",    ["embeddings", "embedding-based", "sentence-transformers", "bge", "e5", "dense retrieval"]),
    ("vector database",         ["vector database", "pinecone", "weaviate", "qdrant", "milvus", "faiss", "opensearch", "elasticsearch"]),
    ("ranking systems",         ["ranking", "ranker", "learning-to-rank", "ltr", "ndcg", "mrr", "map"]),
    ("nlp",                     ["nlp", "natural language", "information retrieval", "text"]),
    ("sql",                     ["sql"]),
    ("model evaluation",        ["evaluation framework", "a/b testing", "offline benchmark", "model monitoring"]),
    ("production ml",           ["production", "shipped", "deployed", "real users", "at scale"]),
]

NICE_TO_HAVE_SKILL_KEYWORDS: list[tuple[str, list[str]]] = [
    ("llm fine-tuning",         ["fine-tuning", "lora", "qlora", "peft", "fine-tune"]),
    ("learning to rank",        ["learning-to-rank", "xgboost", "neural ranking"]),
    ("hr tech",                 ["hr-tech", "recruiting", "talent", "hrtech", "marketplace"]),
    ("distributed systems",     ["distributed", "large-scale inference", "spark", "kafka"]),
    ("open source",             ["open-source", "open source", "github", "contributions"]),
    ("airflow",                 ["airflow"]),
    ("cloud platforms",         ["aws", "gcp", "azure", "cloud"]),
    ("feature pipelines",       ["feature pipeline", "feature engineering"]),
    ("experiment design",       ["experiment design", "a/b test", "experimentation"]),
]

SOFT_SKILL_KEYWORDS: list[tuple[str, list[str]]] = [
    ("communication",           ["communication", "writing", "writes", "async"]),
    ("ownership",               ["ownership", "founding", "scrappy", "startup"]),
    ("practical mindset",       ["practical", "shipper", "product-engineering"]),
    ("collaboration",           ["collaboration", "cross-functional", "pm", "stakeholder"]),
]

SENIORITY_MARKERS = {
    "junior":   ["junior", "entry", "intern", "associate", "0-2", "0-3"],
    "mid":      ["mid-level", "mid level", "2-4", "3-5"],
    "senior":   ["senior", "staff", "principal", "lead", "5-9", "5+ years", "founding"],
    "manager":  ["manager", "head of", "director", "vp of"],
}

WORK_MODE_MARKERS = {
    "remote":  ["remote", "work from home", "wfh", "fully remote"],
    "hybrid":  ["hybrid", "flexible cadence", "tue/thu", "2 days"],
    "onsite":  ["onsite", "on-site", "in-office", "full-time office"],
}

LOCATION_MARKERS = [
    "bengaluru", "bangalore", "mumbai", "delhi", "ncr", "hyderabad",
    "pune", "noida", "chennai", "kolkata", "india", "remote india",
]

EXPERIENCE_PATTERN = re.compile(
    r"(\d+)\s*[-–—to]+\s*(\d+)\s*years?|(\d+)\+?\s*years?",
    re.IGNORECASE,
)


# ─── Main parser ───────────────────────────────────────────────────────────────

def parse_jd(jd_text: str, config: Optional[dict] = None) -> dict:
    """
    Parse raw JD text into a structured role profile dict.

    Returns:
        {
            must_have_skills: list[str],
            nice_to_have_skills: list[str],
            seniority_level: str,
            years_experience_min: int,
            years_experience_max: int,
            domain_context: str,
            soft_skills: list[str],
            location_preference: list[str],
            work_mode: str,
            jd_text_blob: str,   # normalised, used for TF-IDF
            raw_text: str,
        }
    """
    if not jd_text or not jd_text.strip():
        logger.warning("Empty JD text passed to parse_jd.")
        return _empty_role_profile()

    raw_text = jd_text.strip()
    norm = normalise_text(raw_text)

    must_have   = _extract_skills(norm, MUST_HAVE_SKILL_KEYWORDS)
    nice_to_have = _extract_skills(norm, NICE_TO_HAVE_SKILL_KEYWORDS)
    soft_skills  = _extract_skills(norm, SOFT_SKILL_KEYWORDS)
    seniority    = _detect_seniority(norm)
    exp_min, exp_max = _extract_experience_range(norm)
    work_mode    = _detect_work_mode(norm)
    locations    = _extract_locations(norm)
    domain       = _infer_domain(norm)

    # Build a rich text blob for TF-IDF (concat the key signal parts)
    jd_blob = _build_jd_blob(must_have, nice_to_have, soft_skills, domain, seniority, raw_text)

    profile = {
        "must_have_skills":       must_have,
        "nice_to_have_skills":    nice_to_have,
        "seniority_level":        seniority,
        "years_experience_min":   exp_min,
        "years_experience_max":   exp_max,
        "domain_context":         domain,
        "soft_skills":            soft_skills,
        "location_preference":    locations,
        "work_mode":              work_mode,
        "jd_text_blob":           jd_blob,
        "raw_text":               raw_text,
    }

    logger.info(
        f"JD parsed: seniority={seniority}, exp={exp_min}-{exp_max}yrs, "
        f"must_have={len(must_have)}, nice={len(nice_to_have)}, "
        f"work_mode={work_mode}, locations={locations}"
    )
    return profile


# ─── Private helpers ───────────────────────────────────────────────────────────

def _extract_skills(norm_text: str, taxonomy: list[tuple[str, list[str]]]) -> list[str]:
    """Return list of canonical skill labels whose trigger words appear in text."""
    found = []
    for label, triggers in taxonomy:
        if any(t in norm_text for t in triggers):
            found.append(label)
    return found


def _detect_seniority(norm_text: str) -> str:
    """Detect seniority level from text."""
    for level, markers in SENIORITY_MARKERS.items():
        if any(m in norm_text for m in markers):
            return level
    return "mid"  # default


def _extract_experience_range(norm_text: str) -> tuple[int, int]:
    """Extract min/max years of experience from text."""
    matches = EXPERIENCE_PATTERN.findall(norm_text)
    ranges = []
    for m in matches:
        lo, hi, single = m
        if lo and hi:
            ranges.append((int(lo), int(hi)))
        elif single:
            val = int(single)
            ranges.append((val, val + 3))

    if not ranges:
        return 3, 8  # sensible default

    # Use the first range found (usually the primary requirement)
    lo = min(r[0] for r in ranges)
    hi = max(r[1] for r in ranges)
    return lo, hi


def _detect_work_mode(norm_text: str) -> str:
    """Return 'remote', 'hybrid', or 'onsite'."""
    for mode, markers in WORK_MODE_MARKERS.items():
        if any(m in norm_text for m in markers):
            return mode
    return "onsite"


def _extract_locations(norm_text: str) -> list[str]:
    """Return list of location strings mentioned in JD."""
    found = [loc for loc in LOCATION_MARKERS if loc in norm_text]
    return found if found else ["india"]


def _infer_domain(norm_text: str) -> str:
    """Infer high-level domain from text."""
    domain_signals = {
        "AI/ML Engineering":       ["machine learning", "ml engineer", "ai engineer", "ranking", "retrieval", "embeddings"],
        "Data Engineering":        ["data engineering", "data pipeline", "etl", "spark", "airflow"],
        "Software Engineering":    ["software engineer", "backend", "frontend", "full stack"],
        "Data Science":            ["data science", "data scientist", "analytics"],
        "NLP/IR":                  ["natural language", "information retrieval", "nlp", "search"],
    }
    scores = {}
    for domain, keywords in domain_signals.items():
        scores[domain] = sum(1 for k in keywords if k in norm_text)

    return max(scores, key=scores.get) if max(scores.values()) > 0 else "Engineering"


def _build_jd_blob(
    must_have: list[str],
    nice_to_have: list[str],
    soft_skills: list[str],
    domain: str,
    seniority: str,
    raw_text: str,
) -> str:
    """
    Build a rich text blob for TF-IDF similarity.
    We upweight must-have skills by repeating them.
    """
    parts = []
    # Repeat must-haves 3x to upweight in TF-IDF
    for skill in must_have:
        parts.extend([skill] * 3)
    for skill in nice_to_have:
        parts.extend([skill] * 1)
    parts.append(domain)
    parts.append(seniority)
    # Add a truncated raw text to capture nuance
    parts.append(normalise_text(raw_text[:2000]))
    return " ".join(parts)


def _empty_role_profile() -> dict:
    return {
        "must_have_skills":       [],
        "nice_to_have_skills":    [],
        "seniority_level":        "mid",
        "years_experience_min":   3,
        "years_experience_max":   8,
        "domain_context":         "Engineering",
        "soft_skills":            [],
        "location_preference":    ["india"],
        "work_mode":              "onsite",
        "jd_text_blob":           "",
        "raw_text":               "",
    }
