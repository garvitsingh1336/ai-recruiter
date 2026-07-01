# AI Recruiter — Offline Candidate Ranking System

Production-grade offline candidate ranking system for the **Redrob Intelligent Candidate Discovery & Ranking Challenge**.

Ranks candidates the way an experienced recruiter would — based on **fit**, not keyword overlap — using a transparent hybrid scoring pipeline with no external APIs, no GPU, and no network calls.

---

## Quick Start

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run on sample candidates (50 records, for testing)
python run.py --jd data/job_description.txt --candidates data/sample_candidates.json --out output/submission.csv

# 3. Run on the full challenge dataset (candidates.jsonl)
python run.py --jd data/job_description.txt --candidates data/candidates.jsonl --out output/submission.csv

# 4. Run with extended audit output (full score breakdown)
python run.py --jd data/job_description.txt --candidates data/candidates.jsonl --out output/submission.csv --extended output/audit.csv

# 5. Validate submission against challenge rules
python validate_submission.py output/submission.csv
```

---

## Project Structure

```
ai-recruiter/
├── run.py                          # CLI entry point
├── config.yaml                     # Scoring weights (all configurable)
├── requirements.txt                # Minimal dependencies
├── validate_submission.py          # Official challenge validator
├── submission_metadata_template.yaml
├── data/
│   ├── job_description.txt         # Parsed from official job_description.docx
│   ├── sample_candidates.json      # 50 candidates (for testing)
│   └── candidate_schema.json       # Official schema
├── src/
│   ├── utils.py                    # Config, safe getters, text normalisation
│   ├── jd_parser.py                # JD -> structured role profile
│   ├── candidate_parser.py         # Raw JSON -> normalised candidate profile
│   ├── embedding_engine.py         # TF-IDF cosine similarity engine
│   ├── structured_scorer.py        # Rule-based skill/experience/title scoring
│   ├── behavioral_scorer.py        # Platform engagement signal scoring
│   ├── reasoning.py                # Deterministic explanation generator
│   └── aggregator.py               # Pipeline orchestrator + CSV output
├── tests/
│   ├── test_jd_parser.py
│   ├── test_candidate_parser.py
│   └── test_scoring.py
└── output/
    ├── submission.csv              # Official submission (4 columns)
    └── audit.csv                   # Extended score breakdown
```

---

## Architecture

### Why this design?

The challenge requires:
- **Offline** (no network/API calls during ranking)
- **CPU-only** (no GPU)
- **Reproducible** (deterministic output)
- **Bias-free** (no protected attributes)
- **Transparent** (auditable reasoning)

We use a **3-layer hybrid scoring** approach:

```
Final Score = 0.30 * Semantic + 0.45 * Structured + 0.25 * Behavioral
```

All weights are configurable in `config.yaml`.

### Layer 1 — Semantic (TF-IDF Cosine Similarity, 30%)

- Fits a TF-IDF vectorizer on all candidate text blobs + JD text
- Must-have skills are repeated 3× in the JD blob to upweight them
- Computes cosine similarity between JD and each candidate's text representation
- Captures implicit skill mentions in career descriptions that structured fields miss
- **No neural models. No downloads. Pure scikit-learn.**

### Layer 2 — Structured Scoring (Rule-based, 45%)

Five transparent sub-scores:

| Sub-score | Weight | What it measures |
|---|---|---|
| Must-have skill coverage | 35% | Coverage of 9 JD must-have skills, weighted by trust (proficiency × endorsements × duration) |
| Experience alignment | 20% | Years of experience fit to JD range; bonus for actual ML role months |
| Title alignment | 15% | Current and past title relevance — primary anti-keyword-stuffing signal |
| Industry/domain | 10% | Current industry relevance to AI/ML space |
| Education | 10% | Degree level × institution tier × field relevance |
| Nice-to-have coverage | 10% | Coverage of 9 nice-to-have skills |

**Key anti-keyword-stuffing mechanism:** A Marketing Manager with "Python" in their skills cannot fake an ML Engineer title. The title alignment score gives Marketing Manager 0.05/1.0 vs ML Engineer 1.0/1.0.

### Layer 3 — Behavioral Signals (Platform Engagement, 25%)

| Signal | Weight | Why it matters |
|---|---|---|
| Recruiter response rate | 20% | A candidate who never responds is effectively unavailable |
| Open-to-work flag | 15% | Explicit availability signal |
| Activity recency | 15% | Active in last 30d = in the market; >180d inactive = stale |
| Interview completion rate | 15% | Ghosting interviews is a sourcing risk |
| Notice period | 10% | Sub-30d preferred; long notice = lower priority |
| GitHub activity | 10% | Open-source engagement (0-100 score; -1 = no GitHub, neutral) |
| Profile completeness | 10% | Completeness as proxy for engagement quality |
| Verification | 5% | Verified email/phone = higher identity trust |

---

## Submission Format

The output CSV matches the official spec exactly:

```csv
candidate_id,rank,score,reasoning
CAND_0000031,1,0.5028,"Recommendation Systems Engineer with 6.0yrs; 7 of 9 core skills matched; response rate 75%"
...
```

- **Exactly 4 columns**: `candidate_id, rank, score, reasoning`
- **Exactly 100 rows** (from the full `candidates.jsonl`)
- **Scores non-increasing** by rank (enforced programmatically)
- **Tie-breaking**: equal scores → candidate_id ascending (as required)

---

## Scoring Transparency

Every score is deterministic and auditable. The extended `audit.csv` contains:

- All 6 structured sub-scores
- All 8 behavioral sub-scores
- Matched and unmatched must-have skills
- Availability flag
- Full strengths / concerns / recommendation

---

## Design Decisions & Tradeoffs

### Why TF-IDF and not sentence-transformers?

- The challenge requires offline, no-network execution
- sentence-transformers requires downloading 100MB+ models
- TF-IDF with bigrams captures most of the signal needed for keyword-rich JDs
- Runtime: ~0.1s for 50 candidates, ~5-10s for 50,000 candidates

### Why 45% structured weight (higher than semantic)?

- Semantic similarity alone is gameable by keyword stuffing in summaries
- Structured rules enforce the JD's explicit intent (title must match, experience must fit)
- The JD explicitly says: "A Marketing Manager with Python listed is NOT a fit"

### Why behavioral signals at 25%?

- The JD explicitly says to down-weight candidates with low engagement
- A perfect-on-paper candidate with 5% response rate is a waste of recruiter time
- This is the "hiring opportunity" dimension, not just the "hiring fit" dimension

### No bias

- No age, gender, name, or ethnicity inference
- Only observable professional signals used
- `anonymized_name` is only used for display, never scored

---

## Running Tests

```powershell
python -m pytest tests/ -v
```

All 59 tests should pass, including the critical end-to-end test:
> `TestEndToEndRanking::test_ml_engineer_ranks_above_marketing_manager`

This test verifies the core anti-keyword-stuffing property: an ML Engineer must rank higher than a Marketing Manager who keyword-stuffed their skills list, even if the marketer has slightly better behavioral signals.

---

## Configuration

Edit `config.yaml` to tune weights:

```yaml
weights:
  semantic:    0.30   # TF-IDF cosine similarity
  structured:  0.45   # Rule-based scoring
  behavioral:  0.25   # Platform engagement signals
```

---

## Dependencies

```
pandas>=1.5.0
numpy>=1.23.0
scikit-learn>=1.2.0
pyyaml>=6.0
pytest>=7.0.0
```

No neural models. No heavy downloads. Works on any Python 3.8+ environment.

---

## Reproduce Command (for submission_metadata.yaml)

```bash
python run.py --jd data/job_description.txt --candidates ./candidates.jsonl --out ./submission.csv
```

Runtime: under 5 minutes on CPU with 16GB RAM.
