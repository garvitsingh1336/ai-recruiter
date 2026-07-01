"""
test_jd_parser.py — Unit tests for JD parsing module.
"""

import pytest
import sys
import os

# Ensure src is on path when running from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.jd_parser import parse_jd, _detect_seniority, _extract_experience_range, _detect_work_mode

SAMPLE_JD = """
Senior AI Engineer — Founding Team

We are looking for a Senior Machine Learning Engineer to own the intelligence layer
of our product. You will build production-grade embeddings retrieval systems, work
with vector databases (Milvus, FAISS, Elasticsearch), design evaluation frameworks
(NDCG, MRR, A/B testing), and ship features in Python.

Nice to have: LLM fine-tuning (LoRA, QLoRA), Airflow, Apache Spark, open-source contributions.

Must have: Strong Python, SQL, NLP, embeddings retrieval, ranking systems, production ML.

Location: Pune/Noida, India. Hybrid work. 5-9 years experience required.
"""

EMPTY_JD = ""

NON_ML_JD = """
Marketing Manager position. 3+ years experience in digital marketing, SEO, content.
Remote work allowed. Must have: Excel, PowerPoint, content writing.
"""


class TestParseJD:
    def test_returns_dict(self):
        result = parse_jd(SAMPLE_JD)
        assert isinstance(result, dict)

    def test_required_keys_present(self):
        result = parse_jd(SAMPLE_JD)
        required_keys = [
            "must_have_skills", "nice_to_have_skills", "seniority_level",
            "years_experience_min", "years_experience_max", "domain_context",
            "soft_skills", "location_preference", "work_mode",
            "jd_text_blob", "raw_text",
        ]
        for key in required_keys:
            assert key in result, f"Missing key: {key}"

    def test_must_have_skills_detected(self):
        result = parse_jd(SAMPLE_JD)
        must_have = result["must_have_skills"]
        assert isinstance(must_have, list)
        assert len(must_have) > 0, "Should detect at least one must-have skill"
        # Python must be detected
        assert "python" in must_have, f"Expected 'python' in must_have, got {must_have}"

    def test_nice_to_have_detected(self):
        result = parse_jd(SAMPLE_JD)
        nice = result["nice_to_have_skills"]
        assert isinstance(nice, list)
        assert len(nice) > 0

    def test_seniority_senior(self):
        result = parse_jd(SAMPLE_JD)
        assert result["seniority_level"] == "senior"

    def test_experience_range_extracted(self):
        result = parse_jd(SAMPLE_JD)
        assert result["years_experience_min"] >= 5
        assert result["years_experience_max"] >= result["years_experience_min"]

    def test_work_mode_hybrid(self):
        result = parse_jd(SAMPLE_JD)
        assert result["work_mode"] == "hybrid"

    def test_location_india(self):
        result = parse_jd(SAMPLE_JD)
        locs = result["location_preference"]
        assert any("india" in l or "pune" in l or "noida" in l for l in locs)

    def test_jd_blob_nonempty(self):
        result = parse_jd(SAMPLE_JD)
        assert len(result["jd_text_blob"]) > 20

    def test_empty_jd_returns_defaults(self):
        result = parse_jd(EMPTY_JD)
        assert isinstance(result, dict)
        assert result["must_have_skills"] == []
        assert result["seniority_level"] == "mid"

    def test_domain_ai_ml(self):
        result = parse_jd(SAMPLE_JD)
        assert "AI" in result["domain_context"] or "ML" in result["domain_context"] or "NLP" in result["domain_context"]


class TestDetectSeniority:
    def test_senior(self):
        assert _detect_seniority("senior engineer 5 years") == "senior"

    def test_junior(self):
        assert _detect_seniority("junior developer entry level") == "junior"

    def test_default_mid(self):
        assert _detect_seniority("developer position") == "mid"


class TestExtractExperience:
    def test_range_extraction(self):
        lo, hi = _extract_experience_range("5 to 9 years experience required")
        assert lo == 5
        assert hi == 9

    def test_single_years(self):
        lo, hi = _extract_experience_range("5+ years required")
        assert lo == 5
        assert hi >= 5

    def test_default_on_no_match(self):
        lo, hi = _extract_experience_range("no years specified here")
        assert lo >= 0
        assert hi >= lo


class TestDetectWorkMode:
    def test_hybrid(self):
        assert _detect_work_mode("hybrid work arrangement") == "hybrid"

    def test_remote(self):
        assert _detect_work_mode("fully remote work from home") == "remote"

    def test_default_onsite(self):
        assert _detect_work_mode("no mode specified") == "onsite"
