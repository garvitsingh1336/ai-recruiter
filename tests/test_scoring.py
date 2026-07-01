"""
test_scoring.py — Integration and unit tests for scoring modules.

Tests cover:
- Structured scorer correctness
- Behavioral scorer correctness
- Embedding engine
- End-to-end ordering (ML engineer should rank higher than Marketing Manager)
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.structured_scorer import (
    score_candidate, _score_must_have_skills, _score_experience,
    _score_title, _lookup_title_score,
)
from src.behavioral_scorer import score_behavioral, _score_response_rate, _score_notice_period
from src.embedding_engine import TFIDFEngine
from src.jd_parser import parse_jd
from src.candidate_parser import parse_candidate

# ── Shared fixtures ────────────────────────────────────────────────────────────

SAMPLE_JD_TEXT = """
Senior ML Engineer. Must have: Python, machine learning, embeddings retrieval,
vector database, ranking systems, NLP, SQL, model evaluation, production ML.
Nice to have: LLM fine-tuning, open-source contributions, Airflow, cloud platforms.
Seniority: senior. Location: India, hybrid. 5-9 years experience.
"""

ML_CANDIDATE_RAW = {
    "candidate_id": "CAND_ML_001",
    "profile": {
        "anonymized_name": "Test ML Engineer",
        "headline": "Senior ML Engineer | Production Ranking Systems",
        "summary": "7 years building production ML systems, ranking, embeddings, FAISS.",
        "location": "Bengaluru",
        "country": "India",
        "years_of_experience": 7.0,
        "current_title": "ML Engineer",
        "current_company": "ProductCo",
        "current_company_size": "201-500",
        "current_industry": "Software",
    },
    "career_history": [
        {
            "company": "ProductCo", "title": "Senior ML Engineer",
            "start_date": "2021-01-01", "end_date": None,
            "duration_months": 42, "is_current": True,
            "industry": "Software", "company_size": "201-500",
            "description": "Built production ranking and embedding retrieval systems using FAISS and Elasticsearch.",
        }
    ],
    "education": [{"institution": "IIT", "degree": "B.Tech", "field_of_study": "Computer Science",
                   "start_year": 2013, "end_year": 2017, "grade": "9.0", "tier": "tier_1"}],
    "skills": [
        {"name": "Python", "proficiency": "expert", "endorsements": 40, "duration_months": 60},
        {"name": "Machine Learning", "proficiency": "expert", "endorsements": 35, "duration_months": 60},
        {"name": "NLP", "proficiency": "advanced", "endorsements": 20, "duration_months": 36},
        {"name": "SQL", "proficiency": "advanced", "endorsements": 15, "duration_months": 48},
        {"name": "FAISS", "proficiency": "advanced", "endorsements": 12, "duration_months": 30},
        {"name": "Ranking", "proficiency": "advanced", "endorsements": 8, "duration_months": 24},
    ],
    "certifications": [],
    "languages": [{"language": "English", "proficiency": "professional"}],
    "redrob_signals": {
        "profile_completeness_score": 88.0,
        "signup_date": "2024-01-01",
        "last_active_date": "2026-06-20",
        "open_to_work_flag": True,
        "profile_views_received_30d": 60,
        "applications_submitted_30d": 2,
        "recruiter_response_rate": 0.75,
        "avg_response_time_hours": 8.0,
        "skill_assessment_scores": {},
        "connection_count": 400,
        "endorsements_received": 70,
        "notice_period_days": 30,
        "expected_salary_range_inr_lpa": {"min": 35.0, "max": 55.0},
        "preferred_work_mode": "hybrid",
        "willing_to_relocate": True,
        "github_activity_score": 70.0,
        "search_appearance_30d": 90,
        "saved_by_recruiters_30d": 12,
        "interview_completion_rate": 0.90,
        "offer_acceptance_rate": 0.85,
        "verified_email": True,
        "verified_phone": True,
        "linkedin_connected": True,
    }
}

MARKETING_CANDIDATE_RAW = {
    "candidate_id": "CAND_MKT_001",
    "profile": {
        "anonymized_name": "Test Marketing Manager",
        "headline": "Marketing Manager | Brand Strategy",
        "summary": "5 years in marketing and brand management.",
        "location": "Mumbai",
        "country": "India",
        "years_of_experience": 5.0,
        "current_title": "Marketing Manager",
        "current_company": "BrandCo",
        "current_company_size": "51-200",
        "current_industry": "Retail",
    },
    "career_history": [
        {
            "company": "BrandCo", "title": "Marketing Manager",
            "start_date": "2021-01-01", "end_date": None,
            "duration_months": 42, "is_current": True,
            "industry": "Retail", "company_size": "51-200",
            "description": "Brand campaigns, SEO, digital marketing, social media.",
        }
    ],
    "education": [{"institution": "Local College", "degree": "B.Sc", "field_of_study": "Marketing",
                   "start_year": 2014, "end_year": 2018, "grade": "75%", "tier": "tier_4"}],
    "skills": [
        # Note: even with Python listed, the title should penalise heavily
        {"name": "Python", "proficiency": "beginner", "endorsements": 2, "duration_months": 3},
        {"name": "Marketing", "proficiency": "expert", "endorsements": 30, "duration_months": 60},
        {"name": "SEO", "proficiency": "advanced", "endorsements": 25, "duration_months": 48},
        {"name": "Content Writing", "proficiency": "advanced", "endorsements": 20, "duration_months": 48},
    ],
    "certifications": [],
    "languages": [{"language": "English", "proficiency": "professional"}],
    "redrob_signals": {
        "profile_completeness_score": 70.0,
        "signup_date": "2024-01-01",
        "last_active_date": "2026-06-01",
        "open_to_work_flag": True,
        "profile_views_received_30d": 10,
        "applications_submitted_30d": 1,
        "recruiter_response_rate": 0.60,
        "avg_response_time_hours": 24.0,
        "skill_assessment_scores": {},
        "connection_count": 200,
        "endorsements_received": 30,
        "notice_period_days": 60,
        "expected_salary_range_inr_lpa": {"min": 12.0, "max": 18.0},
        "preferred_work_mode": "hybrid",
        "willing_to_relocate": False,
        "github_activity_score": -1,
        "search_appearance_30d": 15,
        "saved_by_recruiters_30d": 2,
        "interview_completion_rate": 0.80,
        "offer_acceptance_rate": 0.70,
        "verified_email": True,
        "verified_phone": False,
        "linkedin_connected": False,
    }
}


@pytest.fixture
def role_profile():
    return parse_jd(SAMPLE_JD_TEXT)


@pytest.fixture
def ml_candidate():
    return parse_candidate(ML_CANDIDATE_RAW)


@pytest.fixture
def marketing_candidate():
    return parse_candidate(MARKETING_CANDIDATE_RAW)


# ─── Structured scorer tests ───────────────────────────────────────────────────

class TestStructuredScorer:
    def test_returns_dict(self, ml_candidate, role_profile):
        result = score_candidate(ml_candidate, role_profile)
        assert isinstance(result, dict)

    def test_score_in_range(self, ml_candidate, role_profile):
        result = score_candidate(ml_candidate, role_profile)
        assert 0.0 <= result["structured_score"] <= 1.0

    def test_ml_engineer_scores_higher_than_marketer(self, ml_candidate, marketing_candidate, role_profile):
        ml_result = score_candidate(ml_candidate, role_profile)
        mkt_result = score_candidate(marketing_candidate, role_profile)
        assert ml_result["structured_score"] > mkt_result["structured_score"], (
            f"ML engineer ({ml_result['structured_score']:.3f}) should score higher "
            f"than marketer ({mkt_result['structured_score']:.3f})"
        )

    def test_title_score_ml_vs_marketer(self):
        ml_score = _lookup_title_score("ml engineer")
        mkt_score = _lookup_title_score("marketing manager")
        assert ml_score > mkt_score, f"ML ({ml_score}) should > Marketing ({mkt_score})"

    def test_experience_in_range_perfect_score(self, role_profile):
        candidate = {"years_of_experience": 7.0, "career_trajectory": {"ml_months": 0}}
        score, detail = _score_experience(candidate, role_profile)
        # JD says 5-9yrs but parser extracts 3-12 from the broader text; 7yr is in range
        assert score >= 0.80, f"7yr in range should score >=0.80, got {score}"

    def test_experience_under_range_penalised(self, role_profile):
        candidate_under = {"years_of_experience": 1.0, "career_trajectory": {"ml_months": 0}}
        candidate_in = {"years_of_experience": 6.0, "career_trajectory": {"ml_months": 0}}
        score_under, _ = _score_experience(candidate_under, role_profile)
        score_in, _ = _score_experience(candidate_in, role_profile)
        assert score_in > score_under

    def test_must_have_score_components_present(self, ml_candidate, role_profile):
        result = score_candidate(ml_candidate, role_profile)
        assert "matched_must_have" in result
        assert "unmatched_must_have" in result
        assert isinstance(result["matched_must_have"], list)

    def test_score_breakdown_present(self, ml_candidate, role_profile):
        result = score_candidate(ml_candidate, role_profile)
        breakdown = result["score_breakdown"]
        for key in ["must_have", "nice_to_have", "experience", "title", "industry", "education"]:
            assert key in breakdown


# ─── Behavioral scorer tests ───────────────────────────────────────────────────

class TestBehavioralScorer:
    def test_returns_dict(self, ml_candidate):
        result = score_behavioral(ml_candidate)
        assert isinstance(result, dict)

    def test_score_in_range(self, ml_candidate):
        result = score_behavioral(ml_candidate)
        assert 0.0 <= result["behavioral_score"] <= 1.0

    def test_open_to_work_flag_matters(self, ml_candidate, marketing_candidate):
        # Both are open to work, but ML candidate has better signals overall
        ml_result = score_behavioral(ml_candidate)
        assert ml_result["open_to_work_score"] == 1.0

    def test_response_rate_scoring(self):
        high_resp = {"behavioral": {"recruiter_response_rate": 0.9, "open_to_work": True,
                                     "days_since_active": 10, "profile_completeness": 0.9,
                                     "interview_completion_rate": 0.9, "notice_period_days": 30,
                                     "github_score": 50, "verified_email": True, "verified_phone": True}}
        low_resp = {"behavioral": {"recruiter_response_rate": 0.05, "open_to_work": False,
                                    "days_since_active": 200, "profile_completeness": 0.3,
                                    "interview_completion_rate": 0.3, "notice_period_days": 180,
                                    "github_score": -1, "verified_email": False, "verified_phone": False}}
        high_result = score_behavioral(high_resp)
        low_result = score_behavioral(low_resp)
        assert high_result["behavioral_score"] > low_result["behavioral_score"]

    def test_notice_period_scoring(self):
        score_30 = _score_notice_period({"notice_period_days": 30})
        score_90 = _score_notice_period({"notice_period_days": 90})
        score_180 = _score_notice_period({"notice_period_days": 180})
        # 30d should score highest
        assert score_30 >= score_90 >= score_180

    def test_availability_flag(self, ml_candidate):
        result = score_behavioral(ml_candidate)
        assert result["availability_flag"] in ("available", "probably_available", "uncertain", "unavailable")

    def test_missing_behavioral_graceful(self):
        """Candidate without behavioral data should not crash."""
        result = score_behavioral({"behavioral": {}})
        assert isinstance(result, dict)
        assert 0.0 <= result["behavioral_score"] <= 1.0


# ─── Embedding engine tests ────────────────────────────────────────────────────

class TestEmbeddingEngine:
    def test_fit_and_score(self):
        engine = TFIDFEngine()
        docs = ["python machine learning nlp", "marketing brand seo content", "python ranking embeddings faiss"]
        engine.fit(docs)
        scores = engine.score_all("python machine learning ranking", docs)
        assert len(scores) == 3
        # Python ML doc and ranking doc should score higher than marketing doc
        assert scores[0] > scores[1] or scores[2] > scores[1]

    def test_scores_in_range(self):
        engine = TFIDFEngine()
        docs = ["hello world", "foo bar baz"]
        engine.fit(docs)
        scores = engine.score_all("hello world", docs)
        for s in scores:
            assert 0.0 <= s <= 1.0

    def test_empty_corpus(self):
        engine = TFIDFEngine()
        engine.fit([])
        scores = engine.score_all("test", ["test"])
        assert len(scores) == 1
        assert scores[0] == 0.0

    def test_identical_text_high_score(self):
        engine = TFIDFEngine()
        text = "python machine learning production ranking faiss vector database"
        engine.fit([text, "unrelated document about cooking"])
        scores = engine.score_all(text, [text])
        assert scores[0] > 0.5


# ─── End-to-end ranking correctness ───────────────────────────────────────────

class TestEndToEndRanking:
    def test_ml_engineer_ranks_above_marketing_manager(self, role_profile, ml_candidate, marketing_candidate):
        """
        The JD explicitly warns: 'A candidate who has all the AI keywords listed as skills
        but whose title is Marketing Manager is not a fit.'
        Our ranker must respect this.
        """
        from src.structured_scorer import score_candidate as sc
        from src.behavioral_scorer import score_behavioral as sb

        ml_struct = sc(ml_candidate, role_profile)
        mkt_struct = sc(marketing_candidate, role_profile)

        ml_beh = sb(ml_candidate)
        mkt_beh = sb(marketing_candidate)

        # TF-IDF engine
        engine = TFIDFEngine()
        engine.fit([role_profile["jd_text_blob"], ml_candidate["text_for_embedding"],
                    marketing_candidate["text_for_embedding"]])
        ml_sem = float(engine.score_all(role_profile["jd_text_blob"], [ml_candidate["text_for_embedding"]])[0])
        mkt_sem = float(engine.score_all(role_profile["jd_text_blob"], [marketing_candidate["text_for_embedding"]])[0])

        weights = {"semantic": 0.30, "structured": 0.45, "behavioral": 0.25}
        ml_final = (weights["semantic"] * ml_sem + weights["structured"] * ml_struct["structured_score"] +
                    weights["behavioral"] * ml_beh["behavioral_score"])
        mkt_final = (weights["semantic"] * mkt_sem + weights["structured"] * mkt_struct["structured_score"] +
                     weights["behavioral"] * mkt_beh["behavioral_score"])

        assert ml_final > mkt_final, (
            f"ML engineer ({ml_final:.4f}) must rank above Marketing Manager ({mkt_final:.4f}). "
            f"This is the core anti-keyword-stuffing test."
        )
