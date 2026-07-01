"""
run.py - CLI entry point for the AI Recruiter ranking pipeline.

Usage:
    python run.py --jd data/job_description.txt --candidates data/sample_candidates.json --out output/submission.csv

Full run on the challenge dataset:
    python run.py --jd data/job_description.txt --candidates data/candidates.jsonl --out output/submission.csv --extended output/audit.csv
"""

import argparse
import logging
import sys
import time
from pathlib import Path


def setup_logging(level: str = "INFO") -> None:
    import io
    # Force UTF-8 on Windows to avoid cp1252 encoding errors
    stream = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(stream)],
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AI Recruiter — offline candidate ranking pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run on sample candidates (50 records)
  python run.py --jd data/job_description.txt --candidates data/sample_candidates.json --out output/submission.csv

  # Run on full challenge dataset
  python run.py --jd data/job_description.txt --candidates data/candidates.jsonl --out output/submission.csv

  # With extended audit output
  python run.py --jd data/job_description.txt --candidates data/sample_candidates.json --out output/submission.csv --extended output/audit.csv

  # Validate output against challenge rules
  python validate_submission.py output/submission.csv
        """
    )
    parser.add_argument(
        "--jd",
        required=True,
        help="Path to job description text file",
    )
    parser.add_argument(
        "--candidates",
        required=True,
        help="Path to candidates JSON or JSONL file",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output path for submission CSV",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to config.yaml (default: config.yaml)",
    )
    parser.add_argument(
        "--extended",
        default=None,
        help="Optional: output path for extended audit CSV with full score breakdown",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=100,
        help="Number of candidates to output (default: 100, as required by the challenge)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Run validate_submission.py on the output after ranking",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    logger = logging.getLogger("run")

    # Validate inputs
    if not Path(args.jd).exists():
        logger.error(f"JD file not found: {args.jd}")
        sys.exit(1)
    if not Path(args.candidates).exists():
        logger.error(f"Candidates file not found: {args.candidates}")
        sys.exit(1)

    logger.info("=" * 60)
    logger.info("AI Recruiter — Offline Ranking Pipeline")
    logger.info("=" * 60)
    logger.info(f"JD:          {args.jd}")
    logger.info(f"Candidates:  {args.candidates}")
    logger.info(f"Output:      {args.out}")
    logger.info(f"Config:      {args.config}")
    logger.info(f"Top-N:       {args.top_n}")
    if args.extended:
        logger.info(f"Extended:    {args.extended}")
    logger.info("=" * 60)

    # Import here to allow setup_logging to configure first
    from src.aggregator import run_pipeline

    start = time.time()
    try:
        results = run_pipeline(
            jd_path=args.jd,
            candidates_path=args.candidates,
            out_path=args.out,
            config_path=args.config,
            extended_out_path=args.extended,
            top_n=args.top_n,
        )
    except FileNotFoundError as e:
        logger.error(str(e))
        sys.exit(1)
    except Exception as e:
        logger.exception(f"Pipeline failed: {e}")
        sys.exit(1)

    elapsed = time.time() - start

    # Print top-10 summary
    logger.info("")
    logger.info("--- Top 10 Results " + "-" * 46)
    logger.info(f"{'Rank':<5} {'ID':<14} {'Title':<30} {'Yrs':>4} {'Score':>7}")
    logger.info("-" * 65)
    for r in results[:10]:
        logger.info(
            f"{r['rank']:<5} {r['candidate_id']:<14} "
            f"{r['current_title'][:29]:<30} "
            f"{r['years_of_experience']:>4.1f} "
            f"{r['final_score']:>7.4f}"
        )
    logger.info("-" * 65)
    logger.info(f"Total candidates ranked: {len(results)}")
    logger.info(f"Elapsed: {elapsed:.2f}s")
    logger.info(f"Submission written to: {args.out}")
    if args.extended:
        logger.info(f"Audit CSV written to:  {args.extended}")
    logger.info("")

    # Optional: run validator
    if args.validate:
        import subprocess
        logger.info("Running validate_submission.py...")
        result = subprocess.run(
            [sys.executable, "validate_submission.py", args.out],
            capture_output=True, text=True, encoding="utf-8", errors="replace"
        )
        if result.returncode == 0:
            logger.info("[OK] Submission is VALID.")
        else:
            logger.warning("[FAIL] Submission FAILED validation:")
            logger.warning(result.stdout)
            logger.warning(result.stderr)


if __name__ == "__main__":
    main()
