"""
candidate_parser.py — Parse raw candidate JSON records into normalised profiles.

Extracts the key signals needed for scoring without inferring protected attributes.
All parsing is deterministic and transparent.
"""

import logging
from datetime import date
from typing import Optional
from src.utils import (
    safe_get, safe_float, safe_int, normalise_text, normalise_skill,
    days_since, clamp
)

logger = logging.getLogger(__name__)

# Proficiency → numeric weight (used for skill strength estimation)
PROFICIENCY_SCORE = {
    "expert":       1.00,
    "advanced":     0.80,
    "intermediate": 0.55,
    "beginner":     0.25,
}

# Company tiers for quality signal (not used for scoring — only for trajectory)
TIER_1_COMPANIES = {
    "google", "meta", "amazon", "microsoft", "apple", "netflix",
    "openai", "deepmind", "anthropic", "nvidia", "uber", "airbnb",
    "stripe", "databricks", "confluent", "hugging face", "cohere",
}
PRODUCT_COMPANIES = {
    "flipkart", "swiggy", "zomato", "paytm", "phonepe", "razorpay",
    "meesho", "cred", "zepto", "slice", "freshworks", "chargebee",
    "zoho", "cleartax", "sharechat", "dream11", "browserstack",
    "hasura", "setu", "posthog", "redrob",
}
SERVICES_FIRMS = {
    "tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini",
    "hcl", "tech mahindra", "mphasis", "hexaware", "mindtree",
    "ltimindtree", "persistent", "zensar",
}

# ML/AI title keywords that indicate genuine ML background
ML_TITLE_KEYWORDS = {
    "machine learning", "ml engineer", "ai engineer", "data scientist",
    "nlp engineer", "research scientist", "applied scientist",
    "deep learning", "computer vision", "speech", "ranking engineer",
    "recommendation", "search engineer", "analytics engineer",
}
DATA_ENG_TITLE_KEYWORDS = {
    "data engineer", "platform engineer", "backend engineer",
    "analytics engineer", "software engineer",
}

# Skills that are strong signals for the AI Engineer JD
STRONG_AI_SKILLS = {
    "python", "machine learning", "deep learning", "nlp",
    "natural language processing", "large language models", "llm",
    "embeddings", "transformers", "bert", "gpt", "t5",
    "faiss", "vector database", "elasticsearch", "milvus",
    "ranking", "recommendation", "information retrieval",
    "pytorch", "tensorflow", "scikit-learn",
    "sql", "apache spark", "apache airflow", "kafka",
    "fine-tuning", "lora", "qlora", "peft",
    "model evaluation", "a/b testing", "experiment design",
    "feature engineering", "feature pipeline",
    "xgboost", "lightgbm",
    "aws", "gcp", "azure",
    "docker", "kubernetes",
    "github", "open source",
}


def parse_candidate(record: dict) -> dict:
    """
    Parse a raw candidate JSON record into a normalised profile dict.

    Args:
        record: Raw candidate JSON dict (one record from candidates.jsonl or sample_candidates.json)

    Returns:
        Normalised candidate profile dict.
    """
    cid = safe_get(record, "candidate_id", default="UNKNOWN")

    # ── Profile basics ──
    profile = safe_get(record, "profile", default={})
    name            = safe_get(profile, "anonymized_name", default="Unknown")
    headline        = safe_get(profile, "headline", default="")
    summary         = safe_get(profile, "summary", default="")
    location        = safe_get(profile, "location", default="")
    country         = safe_get(profile, "country", default="")
    years_exp       = safe_float(safe_get(profile, "years_of_experience", default=0))
    current_title   = safe_get(profile, "current_title", default="")
    current_company = safe_get(profile, "current_company", default="")
    current_size    = safe_get(profile, "current_company_size", default="")
    current_industry= safe_get(profile, "current_industry", default="")

    # ── Skills ──
    raw_skills = safe_get(record, "skills", default=[])
    skills_parsed = _parse_skills(raw_skills)
    strong_skills = [s for s in skills_parsed if s["is_strong_signal"]]

    # ── Career history ──
    career_history = safe_get(record, "career_history", default=[])
    career_signals = _parse_career(career_history)

    # ── Education ──
    education = safe_get(record, "education", default=[])
    edu_signal = _parse_education(education)

    # ── Certifications / languages ──
    certifications = safe_get(record, "certifications", default=[])
    languages = safe_get(record, "languages", default=[])

    # ── Redrob signals ──
    redrob = safe_get(record, "redrob_signals", default={})
    behavioral = _parse_behavioral(redrob)

    # ── Build text blob for TF-IDF ──
    text_blob = _build_text_blob(
        headline, summary, current_title, current_industry,
        skills_parsed, career_history, certifications
    )

    parsed = {
        "candidate_id":           cid,
        "anonymized_name":        name,
        "headline":               headline,
        "summary":                summary,
        "location":               location,
        "country":                country,
        "years_of_experience":    years_exp,
        "current_title":          current_title,
        "current_company":        current_company,
        "current_company_size":   current_size,
        "current_industry":       current_industry,
        "skills":                 skills_parsed,
        "strong_skills":          strong_skills,
        "career_trajectory":      career_signals,
        "education":              edu_signal,
        "behavioral":             behavioral,
        "certifications":         certifications,
        "languages":              languages,
        "text_for_embedding":     text_blob,
    }

    return parsed


def _parse_skills(raw_skills: list) -> list[dict]:
    """Parse raw skills list into normalised, enriched skill dicts."""
    parsed = []
    for s in raw_skills:
        if not isinstance(s, dict):
            continue
        name = safe_get(s, "name", default="")
        if not name:
            continue
        prof = safe_get(s, "proficiency", default="beginner").lower()
        prof_score = PROFICIENCY_SCORE.get(prof, 0.25)
        endorsements = safe_int(safe_get(s, "endorsements", default=0))
        duration_m = safe_int(safe_get(s, "duration_months", default=0))

        canonical = normalise_skill(name)
        is_strong = canonical in STRONG_AI_SKILLS

        # Trust score: proficiency × endorsement boost × duration bonus
        endorse_boost = min(1.0, endorsements / 20.0)  # saturates at 20 endorsements
        duration_bonus = 0.1 if duration_m >= 12 else 0.0
        trust_score = clamp(prof_score * 0.7 + endorse_boost * 0.2 + duration_bonus)

        parsed.append({
            "name":           name,
            "canonical":      canonical,
            "proficiency":    prof,
            "prof_score":     prof_score,
            "endorsements":   endorsements,
            "duration_months": duration_m,
            "trust_score":    trust_score,
            "is_strong_signal": is_strong,
        })
    return parsed


def _parse_career(career_history: list) -> dict:
    """
    Analyse career history for trajectory quality signals.

    Returns:
        {
            has_ml_title: bool,            # any past/current ML/AI role
            has_data_eng_title: bool,
            ml_months: int,                # months in ML/AI roles
            product_company_exp: bool,     # worked at product company
            services_only: bool,           # only worked at services firms
            is_currently_coding: bool,     # current role involves code
            avg_tenure_months: float,
            total_roles: int,
            role_titles: list[str],
            descriptions_blob: str,        # concatenated for TF-IDF
        }
    """
    if not career_history:
        return _empty_career_signals()

    has_ml_title = False
    has_data_eng_title = False
    ml_months = 0
    product_exp = False
    services_only = True
    descriptions = []
    titles = []
    tenures = []

    for role in career_history:
        title = safe_get(role, "title", default="").lower()
        company = safe_get(role, "company", default="").lower()
        duration = safe_int(safe_get(role, "duration_months", default=0))
        desc = safe_get(role, "description", default="")

        titles.append(title)
        descriptions.append(desc)
        tenures.append(duration)

        # ML title check
        if any(kw in title for kw in ML_TITLE_KEYWORDS):
            has_ml_title = True
            ml_months += duration

        if any(kw in title for kw in DATA_ENG_TITLE_KEYWORDS):
            has_data_eng_title = True

        # Company quality
        if any(t in company for t in PRODUCT_COMPANIES | TIER_1_COMPANIES):
            product_exp = True
            services_only = False
        elif not any(s in company for s in SERVICES_FIRMS):
            # Not explicitly services — could be product
            services_only = False

    avg_tenure = sum(tenures) / len(tenures) if tenures else 0

    return {
        "has_ml_title":       has_ml_title,
        "has_data_eng_title": has_data_eng_title,
        "ml_months":          ml_months,
        "product_company_exp": product_exp,
        "services_only":      services_only,
        "avg_tenure_months":  avg_tenure,
        "total_roles":        len(career_history),
        "role_titles":        titles,
        "descriptions_blob":  " ".join(descriptions),
    }


def _parse_education(education: list) -> dict:
    """Summarise education signals."""
    if not education:
        return {"highest_degree": "unknown", "tier": "unknown", "fields": [], "has_relevant_field": False}

    degree_order = {"ph.d": 5, "phd": 5, "doctorate": 5, "m.tech": 4, "m.e.": 4, "m.sc": 4,
                    "mba": 4, "m.s.": 4, "ms": 4, "b.tech": 3, "b.e.": 3, "b.sc": 3,
                    "b.s.": 3, "be": 3, "diploma": 2, "certificate": 1}

    relevant_fields = {
        "computer science", "machine learning", "data science", "artificial intelligence",
        "information technology", "statistics", "mathematics", "electrical engineering",
        "electronics", "signal processing", "computational linguistics"
    }

    best_degree = "unknown"
    best_degree_rank = 0
    tiers = []
    fields = []

    for edu in education:
        deg = safe_get(edu, "degree", default="").lower()
        field = safe_get(edu, "field_of_study", default="").lower()
        tier = safe_get(edu, "tier", default="unknown")

        fields.append(field)
        tiers.append(tier)

        for dkey, drank in degree_order.items():
            if dkey in deg and drank > best_degree_rank:
                best_degree_rank = drank
                best_degree = deg
                break

    # Best tier seen
    tier_priority = {"tier_1": 4, "tier_2": 3, "tier_3": 2, "tier_4": 1, "unknown": 0}
    best_tier = max(tiers, key=lambda t: tier_priority.get(t, 0)) if tiers else "unknown"
    has_relevant = any(any(rf in f for rf in relevant_fields) for f in fields)

    return {
        "highest_degree":     best_degree,
        "tier":               best_tier,
        "fields":             fields,
        "has_relevant_field": has_relevant,
    }


def _parse_behavioral(redrob: dict) -> dict:
    """Extract and normalise behavioral/platform signals."""
    open_to_work       = bool(safe_get(redrob, "open_to_work_flag", default=False))
    response_rate      = safe_float(safe_get(redrob, "recruiter_response_rate", default=0.0))
    last_active        = safe_get(redrob, "last_active_date", default=None)
    completeness       = safe_float(safe_get(redrob, "profile_completeness_score", default=0.0))
    notice_days        = safe_int(safe_get(redrob, "notice_period_days", default=90))
    github_score       = safe_float(safe_get(redrob, "github_activity_score", default=-1))
    interview_rate     = safe_float(safe_get(redrob, "interview_completion_rate", default=0.0))
    offer_rate         = safe_float(safe_get(redrob, "offer_acceptance_rate", default=-1.0))
    verified_email     = bool(safe_get(redrob, "verified_email", default=False))
    verified_phone     = bool(safe_get(redrob, "verified_phone", default=False))
    linkedin           = bool(safe_get(redrob, "linkedin_connected", default=False))
    saved_by_recruiters= safe_int(safe_get(redrob, "saved_by_recruiters_30d", default=0))
    search_appearances = safe_int(safe_get(redrob, "search_appearance_30d", default=0))
    connections        = safe_int(safe_get(redrob, "connection_count", default=0))
    skill_assessments  = safe_get(redrob, "skill_assessment_scores", default={})

    days_inactive = days_since(last_active)

    return {
        "open_to_work":           open_to_work,
        "recruiter_response_rate":response_rate,
        "days_since_active":      days_inactive,
        "profile_completeness":   completeness / 100.0,  # normalise to 0-1
        "notice_period_days":     notice_days,
        "github_score":           github_score,  # -1 means no GitHub
        "interview_completion_rate": interview_rate,
        "offer_acceptance_rate":  offer_rate,    # -1 means no history
        "verified_email":         verified_email,
        "verified_phone":         verified_phone,
        "linkedin_connected":     linkedin,
        "saved_by_recruiters_30d": saved_by_recruiters,
        "search_appearances_30d": search_appearances,
        "connection_count":       connections,
        "skill_assessment_scores": skill_assessments,
    }


def _build_text_blob(
    headline: str,
    summary: str,
    current_title: str,
    current_industry: str,
    skills: list[dict],
    career_history: list,
    certifications: list,
) -> str:
    """Build a rich text representation for TF-IDF matching."""
    parts = []

    # Title and headline are high signal — repeat for emphasis
    parts.extend([normalise_text(current_title)] * 3)
    parts.extend([normalise_text(headline)] * 2)
    parts.append(normalise_text(current_industry))
    parts.append(normalise_text(summary))

    # Skill names — stronger skills repeated more
    for skill in skills:
        canonical = skill.get("canonical", "")
        if not canonical:
            continue
        repeats = 2 if skill.get("is_strong_signal") else 1
        parts.extend([canonical] * repeats)

    # Career descriptions (truncated)
    for role in (career_history or []):
        title = normalise_text(safe_get(role, "title", default=""))
        desc = normalise_text(safe_get(role, "description", default="")[:500])
        parts.append(title)
        parts.append(desc)

    # Certifications
    for cert in (certifications or []):
        parts.append(normalise_text(safe_get(cert, "name", default="")))

    return " ".join(p for p in parts if p)


def _empty_career_signals() -> dict:
    return {
        "has_ml_title":       False,
        "has_data_eng_title": False,
        "ml_months":          0,
        "product_company_exp": False,
        "services_only":      True,
        "avg_tenure_months":  0,
        "total_roles":        0,
        "role_titles":        [],
        "descriptions_blob":  "",
    }
