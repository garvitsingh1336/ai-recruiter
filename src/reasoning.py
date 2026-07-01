"""
reasoning.py — Generate deterministic, human-readable recruiter-style reasoning.

Every reasoning string is:
- Built from observable facts (no hallucination)
- Transparent about what signals drove the decision
- Compact enough to fit in the submission CSV `reasoning` column
- Free of bias signals (no name/gender/ethnicity/age inferences)
"""

import logging
from src.utils import truncate

logger = logging.getLogger(__name__)

# Max chars for the reasoning column in the submission CSV
MAX_REASONING_CHARS = 300


def generate_reasoning(
    candidate: dict,
    role_profile: dict,
    structured_result: dict,
    behavioral_result: dict,
    semantic_score: float,
    final_score: float,
) -> str:
    """
    Generate a concise, factual reasoning string for the submission CSV.

    Format mirrors the sample_submission.csv style:
      "[Title] with [N]yrs; [M] core skills matched; response rate [R]."
    But enriched with key signals for transparency.

    Returns:
        A single-line string ≤ MAX_REASONING_CHARS.
    """
    name = candidate.get("current_title", "Unknown")
    years = candidate.get("years_of_experience", 0)
    matched_must = structured_result.get("matched_must_have", [])
    unmatched = structured_result.get("unmatched_must_have", [])
    resp_rate = candidate.get("behavioral", {}).get("recruiter_response_rate", 0.0)
    avail = behavioral_result.get("availability_flag", "uncertain")
    title_score = structured_result.get("title_score", 0.0)
    exp_score = structured_result.get("experience_score", 0.0)
    matched_nice = structured_result.get("matched_nice_to_have", [])
    services_only = candidate.get("career_trajectory", {}).get("services_only", False)
    has_ml_title = candidate.get("career_trajectory", {}).get("has_ml_title", False)
    ml_months = candidate.get("career_trajectory", {}).get("ml_months", 0)
    github_score = candidate.get("behavioral", {}).get("github_score", -1)
    notice_days = behavioral_result.get("notice_period_days", 90)
    edu = candidate.get("education", {})
    tier = edu.get("tier", "unknown")

    parts = []

    # Core identity
    parts.append(f"{name} with {years:.1f}yrs")

    # Skill coverage
    parts.append(f"{len(matched_must)} of {len(role_profile.get('must_have_skills', []))} core skills matched")

    # Response signal
    parts.append(f"response rate {resp_rate:.0%}")

    # ML background signal
    if has_ml_title and ml_months >= 12:
        parts.append(f"{ml_months}mo ML exp")
    elif title_score < 0.25:
        parts.append("non-ML title")

    # Availability
    if avail == "available":
        parts.append("actively available")
    elif avail == "uncertain":
        parts.append("low activity/engagement")

    # Services-only flag
    if services_only:
        parts.append("services-firm background")

    # Notice period (if short — positive signal)
    if notice_days <= 30:
        parts.append(f"notice≤30d")
    elif notice_days > 90:
        parts.append(f"notice={notice_days}d")

    # GitHub (if notable)
    if github_score >= 60:
        parts.append(f"GitHub={github_score:.0f}/100")

    # Education tier
    if tier in ("tier_1", "tier_2"):
        parts.append(f"edu:{tier}")

    # Build string
    reasoning = "; ".join(parts) + "."
    return reasoning[:MAX_REASONING_CHARS]


def generate_full_explanation(
    candidate: dict,
    role_profile: dict,
    structured_result: dict,
    behavioral_result: dict,
    semantic_score: float,
    final_score: float,
    rank: int,
) -> dict:
    """
    Generate a rich, multi-field explanation for audit/debug output.

    Returns a dict with:
        strengths, concerns, fit_summary, recommendation
    """
    name = candidate.get("current_title", "Unknown")
    cid = candidate.get("candidate_id", "")
    years = candidate.get("years_of_experience", 0)
    matched_must = structured_result.get("matched_must_have", [])
    unmatched = structured_result.get("unmatched_must_have", [])
    matched_nice = structured_result.get("matched_nice_to_have", [])
    avail = behavioral_result.get("availability_flag", "uncertain")
    title_score = structured_result.get("title_score", 0.0)
    structured_score = structured_result.get("structured_score", 0.0)
    behavioral_score = behavioral_result.get("behavioral_score", 0.0)
    has_ml_title = candidate.get("career_trajectory", {}).get("has_ml_title", False)
    ml_months = candidate.get("career_trajectory", {}).get("ml_months", 0)
    services_only = candidate.get("career_trajectory", {}).get("services_only", False)
    notice_days = behavioral_result.get("notice_period_days", 90)
    github = candidate.get("behavioral", {}).get("github_score", -1)
    edu = candidate.get("education", {})

    # ── Strengths ──
    strengths = []
    if matched_must:
        strengths.append(f"Covers {len(matched_must)}/{len(role_profile.get('must_have_skills',[]))} must-have skills: {', '.join(matched_must[:4])}")
    if has_ml_title and ml_months >= 24:
        strengths.append(f"Genuine ML/AI background ({ml_months} months in ML roles)")
    if avail in ("available", "probably_available"):
        strengths.append("Actively available / responsive to recruiters")
    if notice_days <= 30:
        strengths.append(f"Sub-30d notice period ({notice_days}d) — fast to start")
    if matched_nice:
        strengths.append(f"Nice-to-have: {', '.join(matched_nice[:3])}")
    if github >= 60:
        strengths.append(f"Strong GitHub activity ({github:.0f}/100)")
    if edu.get("tier") in ("tier_1", "tier_2"):
        strengths.append(f"Strong education ({edu.get('tier')}, {edu.get('highest_degree','')})")
    if candidate.get("career_trajectory", {}).get("product_company_exp"):
        strengths.append("Product company experience")

    # ── Concerns ──
    concerns = []
    if title_score < 0.25 and not has_ml_title:
        concerns.append(f"Title mismatch: '{name}' is not an ML/AI role")
    if unmatched:
        concerns.append(f"Missing must-have skills: {', '.join(unmatched[:4])}")
    if services_only:
        concerns.append("Entire career at services/outsourcing firms — JD explicitly flags this as a disqualifier")
    if avail == "uncertain":
        concerns.append("Low platform engagement — may not be actively looking")
    if notice_days > 90:
        concerns.append(f"Long notice period ({notice_days}d) — sourcing risk")
    if github < 0:
        concerns.append("No GitHub linked — hard to verify open-source / coding activity")
    if years < role_profile.get("years_experience_min", 3):
        concerns.append(f"Under-experienced ({years}yr vs min {role_profile.get('years_experience_min')}yr)")

    # ── Fit summary ──
    if final_score >= 0.75:
        fit = "Strong fit"
    elif final_score >= 0.55:
        fit = "Moderate fit"
    elif final_score >= 0.35:
        fit = "Weak fit"
    else:
        fit = "Poor fit"

    # ── Recommendation ──
    if final_score >= 0.75 and avail in ("available", "probably_available"):
        recommendation = "RECOMMEND — Strong skill alignment + good availability. Priority shortlist."
    elif final_score >= 0.60:
        recommendation = "CONSIDER — Reasonable fit; worth a call to assess depth."
    elif final_score >= 0.40:
        recommendation = "MAYBE — Partial skill match or availability concerns. Lower priority."
    else:
        recommendation = "PASS — Poor fit for this role. Title/skill mismatch."

    return {
        "strengths":      strengths if strengths else ["Profile reviewed — limited signals available"],
        "concerns":       concerns if concerns else ["No major concerns identified"],
        "fit_summary":    fit,
        "recommendation": recommendation,
        "score_detail": {
            "final":      round(final_score, 4),
            "semantic":   round(semantic_score, 4),
            "structured": round(structured_score, 4),
            "behavioral": round(behavioral_score, 4),
        },
    }
