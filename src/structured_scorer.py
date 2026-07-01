"""
structured_scorer.py — Rule-based structured scoring of candidates against a JD.

Each scoring function is deterministic, transparent, and auditable.
No black boxes — every score can be explained.

Score breakdown:
  1. must_have_skill_score   — coverage of JD must-have skills
  2. nice_to_have_score      — coverage of nice-to-have skills
  3. experience_score        — years of experience alignment
  4. title_score             — current/past title relevance
  5. industry_score          — industry/domain alignment
  6. education_score         — education quality signal
  7. final_structured_score  — weighted sum of above
"""

import logging
import math
from src.utils import clamp, normalise_skill, safe_float

logger = logging.getLogger(__name__)

# Default weights if not overridden by config
DEFAULT_STRUCTURED_WEIGHTS = {
    "must_have_skills":   0.35,
    "nice_to_have_skills": 0.10,
    "experience_years":   0.20,
    "title_alignment":    0.15,
    "industry_domain":    0.10,
    "education":          0.10,
}

# ML/AI title keywords — for title alignment scoring
ML_SENIORITY_MAP = {
    # Strong ML fit
    "ml engineer": 1.0,
    "machine learning engineer": 1.0,
    "ai engineer": 1.0,
    "senior ml engineer": 1.0,
    "senior ai engineer": 1.0,
    "staff ml engineer": 1.0,
    "applied scientist": 0.95,
    "research scientist": 0.85,
    "nlp engineer": 0.90,
    "search engineer": 0.90,
    "ranking engineer": 0.90,
    "recommendation engineer": 0.90,
    "data scientist": 0.75,
    # Data engineering — partial fit
    "data engineer": 0.60,
    "analytics engineer": 0.55,
    "backend engineer": 0.45,
    "software engineer": 0.40,
    "platform engineer": 0.45,
    # Weak or no fit
    "marketing manager": 0.05,
    "hr manager": 0.05,
    "accountant": 0.02,
    "civil engineer": 0.10,
    "mechanical engineer": 0.10,
    "graphic designer": 0.02,
    "content writer": 0.05,
    "project manager": 0.10,
    "business analyst": 0.15,
    "customer support": 0.02,
    "sales executive": 0.02,
    "operations manager": 0.05,
}

# Relevant industries for AI Engineer role
AI_RELEVANT_INDUSTRIES = {
    "software": 1.0,
    "it services": 0.55,    # can be services firms — partial fit
    "technology": 1.0,
    "internet": 0.95,
    "fintech": 0.85,
    "edtech": 0.80,
    "healthtech": 0.75,
    "saas": 0.95,
    "e-commerce": 0.80,
    "ai": 1.0,
    "artificial intelligence": 1.0,
    "data": 0.90,
    "analytics": 0.85,
    "research": 0.70,
    "manufacturing": 0.20,
    "retail": 0.20,
    "banking": 0.40,
    "finance": 0.40,
    "healthcare": 0.50,
    "media": 0.30,
    "paper products": 0.05,
}

DEGREE_SCORES = {
    "ph.d": 0.95, "phd": 0.95, "doctorate": 0.95,
    "m.tech": 0.80, "m.e.": 0.80, "m.s.": 0.80, "ms": 0.80,
    "m.sc": 0.75, "mba": 0.55,
    "b.tech": 0.65, "b.e.": 0.65, "b.sc": 0.55,
    "b.s.": 0.55, "be": 0.65,
    "diploma": 0.30,
    "unknown": 0.20,
}

TIER_SCORES = {
    "tier_1": 1.00,
    "tier_2": 0.75,
    "tier_3": 0.50,
    "tier_4": 0.25,
    "unknown": 0.20,
}


def score_candidate(
    candidate: dict,
    role_profile: dict,
    config: dict = None,
) -> dict:
    """
    Compute a structured score for a candidate against a role profile.

    Returns:
        {
            structured_score: float [0, 1],
            must_have_score: float,
            nice_to_have_score: float,
            experience_score: float,
            title_score: float,
            industry_score: float,
            education_score: float,
            matched_must_have: list[str],
            matched_nice_to_have: list[str],
            score_breakdown: dict,
        }
    """
    cfg = config or {}
    weights = cfg.get("structured_weights", DEFAULT_STRUCTURED_WEIGHTS)

    must_have_score, matched_must, unmatched_must = _score_must_have_skills(candidate, role_profile)
    nice_score, matched_nice = _score_nice_to_have_skills(candidate, role_profile)
    exp_score, exp_detail = _score_experience(candidate, role_profile)
    title_score, title_detail = _score_title(candidate, role_profile)
    industry_score = _score_industry(candidate, role_profile)
    edu_score = _score_education(candidate)

    # Weighted sum
    structured = (
        weights.get("must_have_skills",    0.35) * must_have_score +
        weights.get("nice_to_have_skills", 0.10) * nice_score +
        weights.get("experience_years",    0.20) * exp_score +
        weights.get("title_alignment",     0.15) * title_score +
        weights.get("industry_domain",     0.10) * industry_score +
        weights.get("education",           0.10) * edu_score
    )

    return {
        "structured_score":       clamp(structured),
        "must_have_score":        must_have_score,
        "nice_to_have_score":     nice_score,
        "experience_score":       exp_score,
        "title_score":            title_score,
        "industry_score":         industry_score,
        "education_score":        edu_score,
        "matched_must_have":      matched_must,
        "unmatched_must_have":    unmatched_must,
        "matched_nice_to_have":   matched_nice,
        "score_breakdown": {
            "must_have":    round(must_have_score, 4),
            "nice_to_have": round(nice_score, 4),
            "experience":   round(exp_score, 4),
            "title":        round(title_score, 4),
            "industry":     round(industry_score, 4),
            "education":    round(edu_score, 4),
            "exp_detail":   exp_detail,
            "title_detail": title_detail,
        },
    }


# ─── Individual scoring functions ──────────────────────────────────────────────

def _score_must_have_skills(candidate: dict, role_profile: dict) -> tuple[float, list, list]:
    """
    Score coverage of must-have skills.

    Strategy:
    - For each must-have skill, check if any candidate skill canonically matches.
    - Weight by skill trust score (proficiency × endorsements × duration).
    - Partial credit for beginner proficiency.

    Returns (score, matched_list, unmatched_list)
    """
    must_haves = role_profile.get("must_have_skills", [])
    if not must_haves:
        return 1.0, [], []

    candidate_skills = {s["canonical"]: s for s in candidate.get("skills", [])}
    # Also include normalised versions of all skill names for fuzzy matching
    candidate_skill_set = set(candidate_skills.keys())
    # Add partial word matches
    candidate_skill_words = set()
    for s in candidate_skill_set:
        candidate_skill_words.update(s.split())

    matched = []
    unmatched = []
    total_weight = 0.0
    earned_weight = 0.0

    for skill_label in must_haves:
        weight = 1.0  # each must-have counts equally
        total_weight += weight

        # Check for match in candidate skill set
        best_match = _find_skill_match(skill_label, candidate_skills)
        if best_match is not None:
            trust = candidate_skills[best_match].get("trust_score", 0.5)
            earned_weight += weight * clamp(trust + 0.2)  # small bonus for having the skill at all
            matched.append(skill_label)
        else:
            # Check if any career description mentions the skill
            career_text = candidate.get("career_trajectory", {}).get("descriptions_blob", "").lower()
            text_blob = candidate.get("text_for_embedding", "").lower()
            if any(word in career_text or word in text_blob for word in skill_label.split()):
                earned_weight += weight * 0.30  # weak implicit signal
                matched.append(f"{skill_label} (implied)")
            else:
                unmatched.append(skill_label)

    score = earned_weight / total_weight if total_weight > 0 else 0.0
    return clamp(score), matched, unmatched


def _find_skill_match(skill_label: str, candidate_skills: dict) -> str | None:
    """Find the best matching candidate skill for a given label."""
    label_words = set(skill_label.lower().split())
    label_norm = normalise_skill(skill_label)

    # Exact canonical match
    if label_norm in candidate_skills:
        return label_norm

    # Partial match: skill label words subset of candidate skill
    for cskill in candidate_skills:
        cwords = set(cskill.split())
        # Match if any significant word overlaps (ignore short words)
        significant_label = {w for w in label_words if len(w) > 2}
        significant_cand = {w for w in cwords if len(w) > 2}
        if significant_label and significant_cand & significant_label:
            return cskill

    return None


def _score_nice_to_have_skills(candidate: dict, role_profile: dict) -> tuple[float, list]:
    """Score coverage of nice-to-have skills. Lower weight, simpler logic."""
    nice_haves = role_profile.get("nice_to_have_skills", [])
    if not nice_haves:
        return 0.5, []  # neutral if none specified

    candidate_skills = {s["canonical"]: s for s in candidate.get("skills", [])}
    career_text = candidate.get("career_trajectory", {}).get("descriptions_blob", "").lower()

    matched = []
    for skill_label in nice_haves:
        best = _find_skill_match(skill_label, candidate_skills)
        if best is not None:
            matched.append(skill_label)
        elif any(w in career_text for w in skill_label.split() if len(w) > 3):
            matched.append(f"{skill_label} (career)")

    score = len(matched) / len(nice_haves) if nice_haves else 0.5
    return clamp(score), matched


def _score_experience(candidate: dict, role_profile: dict) -> tuple[float, str]:
    """
    Score experience alignment.

    Logic:
    - Perfect score for experience within [min, max] range.
    - Graduated penalty outside the range.
    - Seniority context applies: 'senior' roles tolerate overqualification less harshly.
    """
    years = safe_float(candidate.get("years_of_experience", 0))
    exp_min = role_profile.get("years_experience_min", 3)
    exp_max = role_profile.get("years_experience_max", 9)
    seniority = role_profile.get("seniority_level", "senior")

    if years == 0:
        return 0.30, "no experience data"

    if exp_min <= years <= exp_max:
        score = 1.0
        detail = f"{years}yr in range [{exp_min}-{exp_max}]"
    elif years < exp_min:
        # Under-qualified: penalty proportional to gap
        gap = exp_min - years
        score = max(0.1, 1.0 - (gap / exp_min) * 0.6)
        detail = f"{years}yr < min {exp_min}yr (gap={gap:.1f})"
    else:
        # Over-qualified: mild penalty (over-qualified can still fit)
        gap = years - exp_max
        penalty = min(0.3, gap * 0.05)  # max 30% penalty for overqualification
        score = 1.0 - penalty
        detail = f"{years}yr > max {exp_max}yr (over by {gap:.1f})"

    # ML career months bonus (candidate with actual ML experience preferred)
    ml_months = candidate.get("career_trajectory", {}).get("ml_months", 0)
    if ml_months >= 24:
        score = clamp(score + 0.05)
        detail += f", {ml_months}mo ML exp"

    return clamp(score), detail


def _score_title(candidate: dict, role_profile: dict) -> tuple[float, str]:
    """
    Score title alignment.

    Checks current title and best past ML title.
    This is the primary anti-keyword-stuffing signal — a Marketing Manager
    with Python listed cannot fake a relevant title.
    """
    current_title = candidate.get("current_title", "").lower().strip()
    seniority = role_profile.get("seniority_level", "senior")

    # Check current title first
    current_score = _lookup_title_score(current_title)

    # Check career history for best ML title
    past_titles = candidate.get("career_trajectory", {}).get("role_titles", [])
    best_past_score = max(
        (_lookup_title_score(t) for t in past_titles if t),
        default=0.0
    )

    # Weight: current title matters more but past ML experience is a strong positive
    score = current_score * 0.65 + best_past_score * 0.35

    detail = f"current='{current_title}'({current_score:.2f}), best_past=({best_past_score:.2f})"
    return clamp(score), detail


def _lookup_title_score(title: str) -> float:
    """Look up title score from map, with partial matching."""
    title_lower = title.lower().strip()

    # Exact match
    if title_lower in ML_SENIORITY_MAP:
        return ML_SENIORITY_MAP[title_lower]

    # Partial match: find the highest-scoring title that's a substring
    best = 0.0
    for key, val in ML_SENIORITY_MAP.items():
        if key in title_lower or title_lower in key:
            best = max(best, val)

    # Keyword match fallback
    if best == 0.0:
        if any(kw in title_lower for kw in ["machine learning", "ml", "ai", "nlp", "data science"]):
            best = 0.70
        elif any(kw in title_lower for kw in ["engineer", "developer", "programmer"]):
            best = 0.35
        elif any(kw in title_lower for kw in ["analyst", "scientist"]):
            best = 0.30

    return clamp(best)


def _score_industry(candidate: dict, role_profile: dict) -> float:
    """Score industry/domain alignment."""
    current_industry = candidate.get("current_industry", "").lower()

    # Direct lookup
    for industry_key, score in AI_RELEVANT_INDUSTRIES.items():
        if industry_key in current_industry:
            return score

    # Check career history industries
    career_text = candidate.get("career_trajectory", {}).get("descriptions_blob", "").lower()
    best = 0.2  # default low
    for industry_key, score in AI_RELEVANT_INDUSTRIES.items():
        if industry_key in career_text:
            best = max(best, score * 0.7)  # partial credit for past experience

    # Extra: services-only penalty
    if candidate.get("career_trajectory", {}).get("services_only", False):
        best *= 0.7  # penalty for pure services background

    return clamp(best)


def _score_education(candidate: dict) -> float:
    """Score education quality for this role."""
    edu = candidate.get("education", {})
    if not edu:
        return 0.30

    degree = edu.get("highest_degree", "unknown")
    tier = edu.get("tier", "unknown")
    has_relevant = edu.get("has_relevant_field", False)

    # Lookup degree score
    deg_score = 0.30
    for dkey, dval in DEGREE_SCORES.items():
        if dkey in degree:
            deg_score = dval
            break

    tier_score = TIER_SCORES.get(tier, 0.20)
    relevance_bonus = 0.15 if has_relevant else 0.0

    # Weighted combination
    edu_score = deg_score * 0.45 + tier_score * 0.40 + relevance_bonus
    return clamp(edu_score)
