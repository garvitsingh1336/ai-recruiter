"""
aggregator.py - Aggregate semantic, structured, and behavioral scores into final ranking.

Designed to handle large datasets (100K+ candidates) efficiently:
- Streaming JSONL parsing (constant memory)
- Two-pass approach: first pass collects text blobs for TF-IDF fit,
  second pass scores all candidates
- Produces submission CSV (candidate_id, rank, score, reasoning)
  and optional extended audit CSV
"""

import logging
import csv
import json
import os
import time
from pathlib import Path
from typing import Optional, Iterator

import numpy as np

from src.jd_parser import parse_jd
from src.candidate_parser import parse_candidate
from src.embedding_engine import TFIDFEngine
from src.structured_scorer import score_candidate
from src.behavioral_scorer import score_behavioral
from src.reasoning import generate_reasoning, generate_full_explanation
from src.utils import load_config, clamp

logger = logging.getLogger(__name__)

DEFAULT_WEIGHTS = {
    "semantic":    0.30,
    "structured":  0.45,
    "behavioral":  0.25,
}

# For large JSONL files, build TF-IDF vocabulary on a sample to avoid RAM issues
TFIDF_SAMPLE_SIZE = 5000   # candidates sampled for TF-IDF vocab fitting
PROGRESS_INTERVAL = 5000   # log progress every N candidates


def run_pipeline(
    jd_path: str,
    candidates_path: str,
    out_path: str,
    config_path: str = "config.yaml",
    extended_out_path: Optional[str] = None,
    top_n: int = 100,
) -> list[dict]:
    """
    Full ranking pipeline: JD -> Candidates -> Scored + Ranked -> CSV output.

    Handles both small JSON arrays (sample_candidates.json) and large JSONL
    files (candidates.jsonl, 100K+ records) efficiently.

    Args:
        jd_path:            Path to JD text file.
        candidates_path:    Path to candidates JSON or JSONL file.
        out_path:           Output path for submission CSV.
        config_path:        Path to config.yaml.
        extended_out_path:  Optional path for extended audit CSV.
        top_n:              Number of candidates to output (default: 100).

    Returns:
        List of top-N ranked result dicts (sorted by final_score descending).
    """
    t_start = time.time()
    config = load_config(config_path)
    weights = config.get("weights", DEFAULT_WEIGHTS)

    # ── 1. Parse JD ─────────────────────────────────────────────────────────
    logger.info(f"Parsing JD from {jd_path}")
    jd_text = Path(jd_path).read_text(encoding="utf-8")
    role_profile = parse_jd(jd_text, config)
    logger.info(
        f"Role profile: seniority={role_profile['seniority_level']}, "
        f"must_have={role_profile['must_have_skills']}"
    )

    # ── 2. Determine file type ───────────────────────────────────────────────
    path_obj = Path(candidates_path)
    if not path_obj.exists():
        raise FileNotFoundError(f"Candidates file not found: {candidates_path}")

    is_large = path_obj.suffix.lower() == ".jsonl" and path_obj.stat().st_size > 10 * 1024 * 1024

    if is_large:
        logger.info(f"Large JSONL detected ({path_obj.stat().st_size / 1e6:.1f} MB). Using streaming mode.")
        results = _run_streaming(candidates_path, role_profile, config, weights)
    else:
        logger.info(f"Small file detected. Using in-memory mode.")
        results = _run_in_memory(candidates_path, role_profile, config, weights)

    # ── 3. Sort and rank ─────────────────────────────────────────────────────
    # Primary: final_score descending (rounded to 4dp, matching CSV output)
    # Tie-break: candidate_id ascending (required by validate_submission.py)
    logger.info(f"Sorting {len(results)} candidates...")
    results.sort(key=lambda x: (-round(x["final_score"], 4), x["candidate_id"]))

    for rank_idx, result in enumerate(results):
        result["rank"] = rank_idx + 1

    # ── 4. Generate reasoning for top-N ─────────────────────────────────────
    logger.info(f"Generating reasoning for top {top_n}...")
    for result in results[:top_n]:
        reasoning = generate_reasoning(
            candidate=result["candidate"],
            role_profile=role_profile,
            structured_result=result["structured_detail"],
            behavioral_result=result["behavioral_detail"],
            semantic_score=result["semantic_score"],
            final_score=result["final_score"],
        )
        result["reasoning"] = reasoning

        full_exp = generate_full_explanation(
            candidate=result["candidate"],
            role_profile=role_profile,
            structured_result=result["structured_detail"],
            behavioral_result=result["behavioral_detail"],
            semantic_score=result["semantic_score"],
            final_score=result["final_score"],
            rank=result["rank"],
        )
        result["full_explanation"] = full_exp

    # ── 5. Write output CSVs ─────────────────────────────────────────────────
    logger.info(f"Writing submission CSV to {out_path}")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    _write_submission_csv(results[:top_n], out_path)

    if extended_out_path:
        logger.info(f"Writing extended audit CSV to {extended_out_path}")
        _write_extended_csv(results[:top_n], extended_out_path)

    elapsed = time.time() - t_start
    logger.info(
        f"Pipeline complete in {elapsed:.1f}s. "
        f"Top candidate: {results[0]['candidate_id']} (score={results[0]['final_score']:.4f})"
    )
    return results


# ─── In-memory mode (small files) ─────────────────────────────────────────────

def _run_in_memory(
    candidates_path: str,
    role_profile: dict,
    config: dict,
    weights: dict,
) -> list[dict]:
    """Load all candidates into memory, fit TF-IDF on full corpus, score all."""
    raw_candidates = _load_candidates_small(candidates_path)
    logger.info(f"Loaded {len(raw_candidates)} candidates")

    parsed = _parse_all(raw_candidates)
    logger.info(f"Parsed {len(parsed)} candidates")

    # Fit TF-IDF on full corpus
    engine = TFIDFEngine(max_features=8000, ngram_range=(1, 2))
    corpus = [role_profile["jd_text_blob"]] + [c["text_for_embedding"] for c in parsed]
    engine.fit(corpus)
    logger.info(f"TF-IDF fitted: vocab={len(engine.vectorizer.vocabulary_)}")

    # Score all candidates
    candidate_texts = [c["text_for_embedding"] for c in parsed]
    semantic_scores = engine.score_all(role_profile["jd_text_blob"], candidate_texts)

    results = []
    for i, candidate in enumerate(parsed):
        semantic = float(semantic_scores[i]) if i < len(semantic_scores) else 0.0
        result = _score_one(candidate, role_profile, config, weights, semantic)
        results.append(result)

    return results


# ─── Streaming mode (large JSONL files) ───────────────────────────────────────

def _run_streaming(
    candidates_path: str,
    role_profile: dict,
    config: dict,
    weights: dict,
) -> list[dict]:
    """
    Two-pass streaming approach for large JSONL files.

    Pass 1: Parse all candidates, collect text blobs for TF-IDF vocab,
            compute structured + behavioral scores, store lightweight result.
    Pass 2: Transform text blobs using fitted TF-IDF, compute semantic scores,
            combine into final scores.

    This approach avoids loading all 100K raw JSON records simultaneously,
    keeping memory usage manageable.
    """
    # --- Pass 1: Parse and structured/behavioral score all candidates ---
    logger.info("Pass 1: Parsing and structured/behavioral scoring...")
    lightweight_results = []   # stores essential fields only
    text_blobs = []            # for TF-IDF
    sample_texts = []          # sample for TF-IDF fitting
    total = 0
    errors = 0

    t0 = time.time()
    with open(candidates_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
                candidate = parse_candidate(raw)
                struct_result = score_candidate(candidate, role_profile, config)
                beh_result = score_behavioral(candidate, config)

                blob = candidate["text_for_embedding"]
                text_blobs.append(blob)

                # Collect sample for TF-IDF fitting
                if total < TFIDF_SAMPLE_SIZE:
                    sample_texts.append(blob)

                # Store lightweight result (only what's needed for final ranking)
                lightweight_results.append({
                    "candidate_id":       candidate["candidate_id"],
                    "candidate_name":     candidate["anonymized_name"],
                    "current_title":      candidate["current_title"],
                    "years_of_experience": candidate["years_of_experience"],
                    "location":           candidate["location"],
                    "country":            candidate["country"],
                    "structured_score":   struct_result["structured_score"],
                    "behavioral_score":   beh_result["behavioral_score"],
                    "structured_detail":  struct_result,
                    "behavioral_detail":  beh_result,
                    "candidate":          candidate,  # keep for reasoning
                    "blob_index":         total,      # index into text_blobs
                })
                total += 1

                if total % PROGRESS_INTERVAL == 0:
                    elapsed = time.time() - t0
                    rate = total / elapsed
                    logger.info(f"  Pass 1: {total:,} candidates processed ({rate:.0f}/s)...")

            except json.JSONDecodeError as e:
                logger.warning(f"Line {line_num}: bad JSON - {e}")
                errors += 1
            except Exception as e:
                errors += 1
                if errors <= 5:
                    logger.warning(f"Line {line_num}: parse error - {e}")

    t1 = time.time()
    logger.info(
        f"Pass 1 complete: {total:,} candidates in {t1-t0:.1f}s "
        f"({total/(t1-t0):.0f}/s), {errors} errors"
    )

    # --- Fit TF-IDF on sample ---
    logger.info(f"Fitting TF-IDF on {len(sample_texts):,} sample documents...")
    engine = TFIDFEngine(max_features=12000, ngram_range=(1, 2))
    fit_corpus = [role_profile["jd_text_blob"]] + sample_texts
    engine.fit(fit_corpus)
    logger.info(f"TF-IDF fitted: vocab={len(engine.vectorizer.vocabulary_)}")

    # --- Pass 2: Compute semantic scores in batches ---
    logger.info("Pass 2: Computing semantic scores...")
    BATCH_SIZE = 2000
    semantic_scores_all = np.zeros(total, dtype=np.float32)

    for batch_start in range(0, total, BATCH_SIZE):
        batch_end = min(batch_start + BATCH_SIZE, total)
        batch_texts = text_blobs[batch_start:batch_end]
        batch_scores = engine.score_all(role_profile["jd_text_blob"], batch_texts)
        semantic_scores_all[batch_start:batch_end] = batch_scores
        if batch_start % 20000 == 0 and batch_start > 0:
            logger.info(f"  Pass 2: {batch_end:,}/{total:,} semantic scores computed")

    # Free memory
    del text_blobs

    t2 = time.time()
    logger.info(f"Pass 2 complete in {t2-t1:.1f}s")

    # --- Combine scores ---
    logger.info("Combining scores into final ranking...")
    semantic_w = config.get("weights", DEFAULT_WEIGHTS).get("semantic", 0.30)
    structured_w = config.get("weights", DEFAULT_WEIGHTS).get("structured", 0.45)
    behavioral_w = config.get("weights", DEFAULT_WEIGHTS).get("behavioral", 0.25)

    results = []
    for lr in lightweight_results:
        idx = lr["blob_index"]
        semantic = float(semantic_scores_all[idx])
        structured = lr["structured_score"]
        behavioral = lr["behavioral_score"]

        final = clamp(semantic_w * semantic + structured_w * structured + behavioral_w * behavioral)

        results.append({
            **lr,
            "final_score":    final,
            "semantic_score": semantic,
        })

    return results


# ─── Scoring helper ────────────────────────────────────────────────────────────

def _score_one(
    candidate: dict,
    role_profile: dict,
    config: dict,
    weights: dict,
    semantic: float,
) -> dict:
    """Score a single candidate and return a result dict."""
    structured_result = score_candidate(candidate, role_profile, config)
    behavioral_result = score_behavioral(candidate, config)

    structured = structured_result["structured_score"]
    behavioral = behavioral_result["behavioral_score"]

    final = clamp(
        weights.get("semantic",   0.30) * semantic +
        weights.get("structured", 0.45) * structured +
        weights.get("behavioral", 0.25) * behavioral
    )

    return {
        "candidate_id":       candidate["candidate_id"],
        "candidate_name":     candidate["anonymized_name"],
        "current_title":      candidate["current_title"],
        "years_of_experience": candidate["years_of_experience"],
        "location":           candidate["location"],
        "country":            candidate["country"],
        "final_score":        final,
        "semantic_score":     semantic,
        "structured_score":   structured,
        "behavioral_score":   behavioral,
        "structured_detail":  structured_result,
        "behavioral_detail":  behavioral_result,
        "candidate":          candidate,
        "role_profile":       role_profile,
    }


# ─── Parsing helpers ───────────────────────────────────────────────────────────

def _parse_all(raw_candidates: list) -> list[dict]:
    """Parse all raw records. Skip failed ones."""
    parsed = []
    for raw in raw_candidates:
        try:
            parsed.append(parse_candidate(raw))
        except Exception as e:
            cid = raw.get("candidate_id", "UNKNOWN")
            logger.warning(f"Failed to parse {cid}: {e}")
    return parsed


def _load_candidates_small(path: str) -> list[dict]:
    """Load small candidates file (JSON array or small JSONL)."""
    path_obj = Path(path)
    suffix = path_obj.suffix.lower()

    if suffix == ".json":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else [data]

    elif suffix == ".jsonl":
        records = []
        with open(path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as e:
                    logger.warning(f"Line {line_num}: bad JSON - {e}")
        return records
    else:
        raise ValueError(f"Unsupported format: {suffix}")


# ─── CSV writers ───────────────────────────────────────────────────────────────

def _write_submission_csv(results: list[dict], out_path: str) -> None:
    """
    Write the official submission CSV:
    candidate_id, rank, score, reasoning
    Scores are enforced to be non-increasing by rank.
    """
    results = _enforce_monotone_scores(results)

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for r in results:
            writer.writerow([
                r["candidate_id"],
                r["rank"],
                round(r["final_score"], 4),
                r.get("reasoning", ""),
            ])


def _enforce_monotone_scores(results: list[dict]) -> list[dict]:
    """Ensure scores are non-increasing by rank (required by challenge spec)."""
    if not results:
        return results
    prev_score = results[0]["final_score"]
    for r in results[1:]:
        if r["final_score"] > prev_score:
            r["final_score"] = prev_score
        else:
            prev_score = r["final_score"]
    return results


def _write_extended_csv(results: list[dict], out_path: str) -> None:
    """Write extended audit CSV with full score breakdown."""
    fieldnames = [
        "rank", "candidate_id", "candidate_name", "current_title",
        "years_of_experience", "location", "country",
        "final_score", "semantic_score", "structured_score", "behavioral_score",
        "must_have_score", "nice_to_have_score", "experience_score",
        "title_score", "industry_score", "education_score",
        "matched_must_have", "unmatched_must_have",
        "availability_flag", "notice_period_days",
        "strengths", "concerns", "recommendation", "reasoning",
    ]

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()

        for r in results:
            sd = r.get("structured_detail", {})
            bd = r.get("behavioral_detail", {})
            exp = r.get("full_explanation", {})

            writer.writerow({
                "rank":                  r["rank"],
                "candidate_id":          r["candidate_id"],
                "candidate_name":        r["candidate_name"],
                "current_title":         r["current_title"],
                "years_of_experience":   r["years_of_experience"],
                "location":              r["location"],
                "country":              r["country"],
                "final_score":           round(r["final_score"], 4),
                "semantic_score":        round(r["semantic_score"], 4),
                "structured_score":      round(r.get("structured_score", 0), 4),
                "behavioral_score":      round(r.get("behavioral_score", 0), 4),
                "must_have_score":       round(sd.get("must_have_score", 0), 4),
                "nice_to_have_score":    round(sd.get("nice_to_have_score", 0), 4),
                "experience_score":      round(sd.get("experience_score", 0), 4),
                "title_score":           round(sd.get("title_score", 0), 4),
                "industry_score":        round(sd.get("industry_score", 0), 4),
                "education_score":       round(sd.get("education_score", 0), 4),
                "matched_must_have":     " | ".join(sd.get("matched_must_have", [])),
                "unmatched_must_have":   " | ".join(sd.get("unmatched_must_have", [])),
                "availability_flag":     bd.get("availability_flag", ""),
                "notice_period_days":    bd.get("notice_period_days", ""),
                "strengths":             " | ".join(exp.get("strengths", [])),
                "concerns":              " | ".join(exp.get("concerns", [])),
                "recommendation":        exp.get("recommendation", ""),
                "reasoning":             r.get("reasoning", ""),
            })
