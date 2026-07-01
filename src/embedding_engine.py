"""
embedding_engine.py — Lightweight offline semantic similarity using TF-IDF + cosine.

No neural models, no network calls. Pure scikit-learn.
Works on CPU with any Python 3.8+ environment.
"""

import logging
import numpy as np
from typing import Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.utils import clamp

logger = logging.getLogger(__name__)


class TFIDFEngine:
    """
    TF-IDF based semantic similarity engine.

    Usage:
        engine = TFIDFEngine()
        engine.fit([candidate_texts])
        scores = engine.score_all(jd_text_blob, candidate_texts)
    """

    def __init__(self, max_features: int = 8000, ngram_range: tuple = (1, 2)):
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.fitted = False

    def fit(self, corpus: list[str]) -> None:
        """Fit the TF-IDF vectorizer on the candidate corpus + JD texts."""
        if not corpus:
            logger.warning("Empty corpus passed to TFIDFEngine.fit()")
            return

        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            sublinear_tf=True,       # apply 1 + log(tf) to reduce impact of very common terms
            min_df=1,                 # include rare terms (small corpus)
            max_df=0.95,              # exclude near-universal terms
            strip_accents="unicode",
            token_pattern=r"(?u)\b[a-z][a-z0-9\-\.]*\b",
        )
        self.vectorizer.fit(corpus)
        self.fitted = True
        logger.info(f"TF-IDF fitted on {len(corpus)} documents, vocab={len(self.vectorizer.vocabulary_)}")

    def score_all(self, jd_blob: str, candidate_blobs: list[str]) -> np.ndarray:
        """
        Compute cosine similarity between the JD blob and each candidate blob.

        Returns:
            np.ndarray of shape (n_candidates,) with scores in [0, 1].
        """
        if not self.fitted or self.vectorizer is None:
            logger.error("TFIDFEngine not fitted. Call fit() first.")
            return np.zeros(len(candidate_blobs))

        if not candidate_blobs:
            return np.array([])

        all_texts = [jd_blob] + candidate_blobs
        tfidf_matrix = self.vectorizer.transform(all_texts)

        jd_vec = tfidf_matrix[0]
        candidate_vecs = tfidf_matrix[1:]

        # cosine_similarity returns shape (1, n_candidates)
        sims = cosine_similarity(jd_vec, candidate_vecs).flatten()

        # Clamp to [0, 1] — cosine similarity can be slightly negative due to float precision
        return np.clip(sims, 0.0, 1.0)

    def score_one(self, jd_blob: str, candidate_blob: str) -> float:
        """Score a single candidate against the JD."""
        scores = self.score_all(jd_blob, [candidate_blob])
        return float(scores[0]) if len(scores) > 0 else 0.0
