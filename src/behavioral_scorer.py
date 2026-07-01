"""
behavioral_scorer.py — Score candidate behavioral/platform signals.

These signals measure whether a candidate is actually available and responsive —
a key factor that separates paper-perfect candidates from real hiring opportunities.

All scoring is deterministic, transparent, and bias-free.
No protected attributes (age, gender, name, etc.) are used.
"""

import logging
import math
from datetime import date
from src.utils import clamp, safe_float, safe_int

logger = logging.getLogger(__name__)

DEFAULT_BEHAVIORAL_WEIGHTS = {
    "open_to_work":           0.15,
    "response_rate":          0.20,
    "activity_recency":       0.15,
    "profile_completeness":   0.10,
    "interview_completion":   0.15,
    "notice_period":          0.10,
    "github_activity":        0.10,
    "verification":           0.05,
}

# Notice period thresholds
IDEAL_NOTICE_DAYS = 30
ACCEPTABLE_NOTICE_DAYS = 90
MAX_NOTICE_DAYS = 180


def score_behavioral(candidate: dict, config: dict = None) -> dict:
    """
    Compute behavioral engagement score from redrob platform signals.

    Returns:
        {
            behavioral_score: float [0, 1],
            open_to_work_score: float,
            response_rate_score: float,
            activity_score: float,
            completeness_score: float,
            interview_score: float,
            notice_score: float,
            github_score: float,
            verification_score: float,
            score_breakdown: dict,
            availability_flag: str,   # "available", "probably_available", "uncertain", "unavailable"
        }
    """
    cfg = config or {}
    weights = cfg.get("behavioral_weights", DEFAULT_BEHAVIORAL_WEIGHTS)
    activity_config = cfg.get("activity", {})

    behavioral = candidate.get("behavioral", {})
    if not behavioral:
        return _empty_behavioral_result()

    open_score    = _score_open_to_work(behavioral)
    resp_score    = _score_response_rate(behavioral)
    activity_score = _score_activity_recency(behavioral, activity_config)
    complete_score = _score_profile_completeness(behavioral)
    interview_score = _score_interview_completion(behavioral)
    notice_score  = _score_notice_period(behavioral, cfg.get("notice_period", {}))
    github_score  = _score_github_activity(behavioral)
    verify_score  = _score_verification(behavioral)

    behavioral_total = (
        weights.get("open_to_work",         0.15) * open_score +
        weights.get("response_rate",        0.20) * resp_score +
        weights.get("activity_recency",     0.15) * activity_score +
        weights.get("profile_completeness", 0.10) * complete_score +
        weights.get("interview_completion", 0.15) * interview_score +
        weights.get("notice_period",        0.10) * notice_score +
        weights.get("github_activity",      0.10) * github_score +
        weights.get("verification",         0.05) * verify_score
    )

    # Availability flag: used in reasoning text
    avail_flag = _availability_flag(behavioral, open_score, resp_score, activity_score)

    return {
        "behavioral_score":     clamp(behavioral_total),
        "open_to_work_score":   open_score,
        "response_rate_score":  resp_score,
        "activity_score":       activity_score,
        "completeness_score":   complete_score,
        "interview_score":      interview_score,
        "notice_score":         notice_score,
        "github_activity_score": github_score,
        "verification_score":   verify_score,
        "availability_flag":    avail_flag,
        "notice_period_days":   behavioral.get("notice_period_days", 90),
        "score_breakdown": {
            "open_to_work":        round(open_score, 4),
            "response_rate":       round(resp_score, 4),
            "activity_recency":    round(activity_score, 4),
            "profile_completeness": round(complete_score, 4),
            "interview_completion": round(interview_score, 4),
            "notice_period":       round(notice_score, 4),
            "github_activity":     round(github_score, 4),
            "verification":        round(verify_score, 4),
        },
    }


# ─── Individual signal scorers ─────────────────────────────────────────────────

def _score_open_to_work(behavioral: dict) -> float:
    """Open-to-work flag is a strong availability signal."""
    return 1.0 if behavioral.get("open_to_work") else 0.3


def _score_response_rate(behavioral: dict) -> float:
    """
    Recruiter response rate. Higher = better.
    A candidate who never responds to recruiters is effectively unavailable.
    """
    rate = safe_float(behavioral.get("recruiter_response_rate", 0.0))
    # Sigmoid-like scaling: emphasise difference in mid-range
    # 0.0 → 0.0, 0.3 → 0.45, 0.5 → 0.65, 0.7 → 0.80, 1.0 → 1.0
    score = 1.0 - math.exp(-3.0 * rate)
    return clamp(score)


def _score_activity_recency(behavioral: dict, activity_cfg: dict = None) -> float:
    """
    Recency of last activity. Recently active = likely in the market.
    """
    activity_cfg = activity_cfg or {}
    active_within = activity_cfg.get("active_within_days", 30)
    stale_after = activity_cfg.get("stale_after_days", 180)

    days = behavioral.get("days_since_active")
    if days is None:
        return 0.50  # unknown — neutral

    if days <= active_within:
        return 1.0
    elif days >= stale_after:
        return 0.0
    else:
        # Linear decay between active_within and stale_after
        fraction = (days - active_within) / (stale_after - active_within)
        return clamp(1.0 - fraction)


def _score_profile_completeness(behavioral: dict) -> float:
    """Profile completeness directly from platform."""
    completeness = safe_float(behavioral.get("profile_completeness", 0.0))
    # Already normalised 0-1 by candidate_parser
    return clamp(completeness)


def _score_interview_completion(behavioral: dict) -> float:
    """
    Interview completion rate.
    Candidates who ghost interviews are a hiring risk.
    """
    rate = safe_float(behavioral.get("interview_completion_rate", 0.5))
    # Penalty curve: below 0.5 is a red flag
    if rate >= 0.8:
        return 1.0
    elif rate >= 0.5:
        return 0.6 + (rate - 0.5) * 1.6  # 0.5→0.6, 0.8→1.0
    else:
        return rate * 1.0  # linear, 0 → 0, 0.5 → 0.5


def _score_notice_period(behavioral: dict, notice_cfg: dict = None) -> float:
    """
    Notice period scoring.
    Sub-30 days = ideal; 30-90 = acceptable; 90+ = penalised.
    """
    notice_cfg = notice_cfg or {}
    ideal_max = notice_cfg.get("ideal_max_days", IDEAL_NOTICE_DAYS)
    acceptable_max = notice_cfg.get("acceptable_max_days", ACCEPTABLE_NOTICE_DAYS)

    days = safe_int(behavioral.get("notice_period_days", 90))

    if days <= ideal_max:
        return 1.0
    elif days <= acceptable_max:
        # Linear decay from ideal to acceptable
        fraction = (days - ideal_max) / (acceptable_max - ideal_max)
        return clamp(1.0 - fraction * 0.4)  # max 40% penalty at acceptable_max
    else:
        # Beyond acceptable — stronger penalty
        excess = days - acceptable_max
        return clamp(0.60 - excess * 0.005)  # further decay


def _score_github_activity(behavioral: dict) -> float:
    """
    GitHub activity score.
    -1 means no GitHub linked — neutral (not penalised, not rewarded).
    0-100 is the activity score.
    """
    raw = safe_float(behavioral.get("github_score", -1))
    if raw < 0:
        return 0.40  # no GitHub: neutral-ish (don't penalise absence heavily)
    return clamp(raw / 100.0)


def _score_verification(behavioral: dict) -> float:
    """Email and phone verification increases trust in candidate identity."""
    verified_email = behavioral.get("verified_email", False)
    verified_phone = behavioral.get("verified_phone", False)
    count = int(verified_email) + int(verified_phone)
    return count / 2.0


def _availability_flag(
    behavioral: dict,
    open_score: float,
    resp_score: float,
    activity_score: float,
) -> str:
    """
    Determine an availability flag for use in reasoning text.
    """
    open_to_work = behavioral.get("open_to_work", False)
    days_inactive = behavioral.get("days_since_active") or 999
    response_rate = safe_float(behavioral.get("recruiter_response_rate", 0.0))

    if open_to_work and days_inactive <= 60 and response_rate >= 0.4:
        return "available"
    elif open_to_work or (days_inactive <= 90 and response_rate >= 0.3):
        return "probably_available"
    elif days_inactive > 180 or response_rate < 0.1:
        return "uncertain"
    else:
        return "probably_available"


def _empty_behavioral_result() -> dict:
    return {
        "behavioral_score":      0.40,
        "open_to_work_score":    0.30,
        "response_rate_score":   0.30,
        "activity_score":        0.50,
        "completeness_score":    0.40,
        "interview_score":       0.50,
        "notice_score":          0.60,
        "github_activity_score": 0.40,
        "verification_score":    0.0,
        "availability_flag":     "uncertain",
        "notice_period_days":    90,
        "score_breakdown":       {},
    }
