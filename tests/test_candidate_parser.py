"""
test_candidate_parser.py — Unit tests for candidate parser module.
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.candidate_parser import parse_candidate, _parse_skills, _parse_career, _parse_education, _parse_behavioral

# ── Fixtures ───────────────────────────────────────────────────────────────────

GOOD_CANDIDATE = {
    "candidate_id": "CAND_0000001",
    "profile": {
        "anonymized_name": "Test User",
        "headline": "ML Engineer | Python, PyTorch",
        "summary": "Senior ML engineer with 7 years building production ranking systems.",
        "location": "Bengaluru, Karnataka",
        "country": "India",
        "years_of_experience": 7.0,
        "current_title": "ML Engineer",
        "current_company": "Testcorp",
        "current_company_size": "201-500",
        "current_industry": "Software",
    },
    "career_history": [
        {
            "company": "Testcorp",
            "title": "ML Engineer",
            "start_date": "2022-01-01",
            "end_date": None,
            "duration_months": 30,
            "is_current": True,
            "industry": "Software",
            "company_size": "201-500",
            "description": "Built production ranking and recommendation systems using PyTorch and FAISS.",
        },
        {
            "company": "Oldcorp",
            "title": "Data Scientist",
            "start_date": "2018-01-01",
            "end_date": "2021-12-31",
            "duration_months": 48,
            "is_current": False,
            "industry": "Software",
            "company_size": "501-1000",
            "description": "ML models for fraud detection, feature pipelines on Spark.",
        },
    ],
    "education": [
        {
            "institution": "IIT Bombay",
            "degree": "B.Tech",
            "field_of_study": "Computer Science",
            "start_year": 2013,
            "end_year": 2017,
            "grade": "8.5 CGPA",
            "tier": "tier_1",
        }
    ],
    "skills": [
        {"name": "Python", "proficiency": "expert", "endorsements": 45, "duration_months": 60},
        {"name": "PyTorch", "proficiency": "advanced", "endorsements": 20, "duration_months": 36},
        {"name": "FAISS", "proficiency": "advanced", "endorsements": 10, "duration_months": 24},
        {"name": "SQL", "proficiency": "advanced", "endorsements": 15, "duration_months": 48},
        {"name": "Machine Learning", "proficiency": "expert", "endorsements": 50, "duration_months": 72},
    ],
    "certifications": [
        {"name": "AWS Certified ML Specialty", "issuer": "AWS", "year": 2023}
    ],
    "languages": [
        {"language": "English", "proficiency": "professional"}
    ],
    "redrob_signals": {
        "profile_completeness_score": 90.0,
        "signup_date": "2024-01-01",
        "last_active_date": "2026-06-15",
        "open_to_work_flag": True,
        "profile_views_received_30d": 50,
        "applications_submitted_30d": 3,
        "recruiter_response_rate": 0.80,
        "avg_response_time_hours": 12.0,
        "skill_assessment_scores": {"Python": 90.0, "Machine Learning": 85.0},
        "connection_count": 500,
        "endorsements_received": 80,
        "notice_period_days": 30,
        "expected_salary_range_inr_lpa": {"min": 30.0, "max": 50.0},
        "preferred_work_mode": "hybrid",
        "willing_to_relocate": True,
        "github_activity_score": 75.0,
        "search_appearance_30d": 100,
        "saved_by_recruiters_30d": 15,
        "interview_completion_rate": 0.95,
        "offer_acceptance_rate": 0.80,
        "verified_email": True,
        "verified_phone": True,
        "linkedin_connected": True,
    }
}

MINIMAL_CANDIDATE = {
    "candidate_id": "CAND_0000002",
    "profile": {
        "anonymized_name": "Minimal User",
        "headline": "",
        "summary": "",
        "location": "",
        "country": "",
        "years_of_experience": 0,
        "current_title": "Unknown",
        "current_company": "",
        "current_company_size": "1-10",
        "current_industry": "",
    },
    "career_history": [],
    "education": [],
    "skills": [],
    "certifications": [],
    "languages": [],
    "redrob_signals": {
        "profile_completeness_score": 10.0,
        "signup_date": "2024-01-01",
        "last_active_date": "2024-02-01",
        "open_to_work_flag": False,
        "profile_views_received_30d": 0,
        "applications_submitted_30d": 0,
        "recruiter_response_rate": 0.0,
        "avg_response_time_hours": 999.0,
        "skill_assessment_scores": {},
        "connection_count": 0,
        "endorsements_received": 0,
        "notice_period_days": 180,
        "expected_salary_range_inr_lpa": {"min": 0, "max": 0},
        "preferred_work_mode": "remote",
        "willing_to_relocate": False,
        "github_activity_score": -1,
        "search_appearance_30d": 0,
        "saved_by_recruiters_30d": 0,
        "interview_completion_rate": 0.0,
        "offer_acceptance_rate": -1,
        "verified_email": False,
        "verified_phone": False,
        "linkedin_connected": False,
    }
}


class TestParseCandidate:
    def test_returns_dict(self):
        result = parse_candidate(GOOD_CANDIDATE)
        assert isinstance(result, dict)

    def test_required_fields_present(self):
        result = parse_candidate(GOOD_CANDIDATE)
        required = [
            "candidate_id", "anonymized_name", "headline", "summary",
            "location", "country", "years_of_experience", "current_title",
            "current_company", "skills", "strong_skills", "career_trajectory",
            "education", "behavioral", "text_for_embedding",
        ]
        for field in required:
            assert field in result, f"Missing field: {field}"

    def test_candidate_id_preserved(self):
        result = parse_candidate(GOOD_CANDIDATE)
        assert result["candidate_id"] == "CAND_0000001"

    def test_skills_parsed(self):
        result = parse_candidate(GOOD_CANDIDATE)
        assert isinstance(result["skills"], list)
        assert len(result["skills"]) == 5

    def test_strong_skills_identified(self):
        result = parse_candidate(GOOD_CANDIDATE)
        strong = result["strong_skills"]
        assert len(strong) > 0
        # Python should be a strong skill
        strong_names = [s["canonical"] for s in strong]
        assert "python" in strong_names

    def test_career_trajectory_signals(self):
        result = parse_candidate(GOOD_CANDIDATE)
        traj = result["career_trajectory"]
        assert traj["has_ml_title"] is True
        assert traj["ml_months"] >= 30

    def test_education_parsed(self):
        result = parse_candidate(GOOD_CANDIDATE)
        edu = result["education"]
        assert edu["tier"] == "tier_1"
        assert edu["has_relevant_field"] is True

    def test_behavioral_parsed(self):
        result = parse_candidate(GOOD_CANDIDATE)
        beh = result["behavioral"]
        assert beh["open_to_work"] is True
        assert beh["recruiter_response_rate"] == 0.80
        assert beh["github_score"] == 75.0

    def test_text_blob_nonempty(self):
        result = parse_candidate(GOOD_CANDIDATE)
        assert len(result["text_for_embedding"]) > 50

    def test_minimal_candidate_no_crash(self):
        """Parser should handle empty/minimal candidate gracefully."""
        result = parse_candidate(MINIMAL_CANDIDATE)
        assert isinstance(result, dict)
        assert result["candidate_id"] == "CAND_0000002"
        assert result["skills"] == []
        assert result["career_trajectory"]["has_ml_title"] is False


class TestParseSkills:
    def test_empty_skills(self):
        result = _parse_skills([])
        assert result == []

    def test_skill_fields_present(self):
        raw = [{"name": "Python", "proficiency": "expert", "endorsements": 30, "duration_months": 24}]
        result = _parse_skills(raw)
        assert len(result) == 1
        skill = result[0]
        assert "canonical" in skill
        assert "trust_score" in skill
        assert "prof_score" in skill
        assert "is_strong_signal" in skill

    def test_expert_proficiency_score(self):
        raw = [{"name": "Python", "proficiency": "expert", "endorsements": 20, "duration_months": 12}]
        result = _parse_skills(raw)
        assert result[0]["prof_score"] == 1.0

    def test_trust_score_clamped(self):
        raw = [{"name": "Python", "proficiency": "expert", "endorsements": 999, "duration_months": 999}]
        result = _parse_skills(raw)
        assert 0.0 <= result[0]["trust_score"] <= 1.0

    def test_bad_record_skipped(self):
        raw = [None, {"name": "Python", "proficiency": "beginner", "endorsements": 0}]
        result = _parse_skills(raw)
        assert len(result) == 1


class TestParseCareer:
    def test_empty_career(self):
        result = _parse_career([])
        assert result["has_ml_title"] is False
        assert result["total_roles"] == 0

    def test_ml_title_detected(self):
        career = [
            {
                "company": "Testco", "title": "ML Engineer",
                "start_date": "2022-01-01", "end_date": None,
                "duration_months": 24, "is_current": True,
                "industry": "Software", "company_size": "201-500",
                "description": "Built ML models.",
            }
        ]
        result = _parse_career(career)
        assert result["has_ml_title"] is True
        assert result["ml_months"] == 24


class TestParseEducation:
    def test_empty_education(self):
        result = _parse_education([])
        assert result["highest_degree"] == "unknown"

    def test_btech_cs(self):
        edu = [
            {
                "institution": "IIT Delhi",
                "degree": "B.Tech",
                "field_of_study": "Computer Science",
                "start_year": 2015,
                "end_year": 2019,
                "grade": "9.0 CGPA",
                "tier": "tier_1",
            }
        ]
        result = _parse_education(edu)
        assert "b.tech" in result["highest_degree"]
        assert result["tier"] == "tier_1"
        assert result["has_relevant_field"] is True
