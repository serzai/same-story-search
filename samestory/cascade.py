"""Shared shortlist scoring for the offline experiment and the web app."""

from collections.abc import Iterable

import numpy as np

from samestory import retrieval
from samestory import validation

CANDIDATES = 200
SHORTLIST = 100
PAIRS = 30
PENALTIES = (0.0, 0.25, 0.5, 1.0, 2.0)
PENALTY = 1.0
CATALOG_YEAR = 2026


def year_bonus(years: np.ndarray) -> np.ndarray:
    """Halves the bonus every decade relative to the frozen catalog."""
    age = np.maximum(0, CATALOG_YEAR - years.astype(float))
    return 0.12 * np.exp2(-age / 10)


def fuse(words: np.ndarray, neighbors: np.ndarray) -> retrieval.SearchResult:
    """Fuses the first 200 rows per channel and retains the best 100."""
    return retrieval.rrf(words[:CANDIDATES], neighbors[:CANDIDATES], SHORTLIST)


def overlaps(source: str, genres: Iterable[str]) -> np.ndarray:
    """Returns Jaccard penalties, with zero for unconstrained queries."""
    query = validation.tags(source)
    values = []
    for text in genres:
        movie = validation.tags(text)
        common = query & movie
        values.append(len(common) / len(query | movie) if common else 0.0)
    return np.asarray(values, dtype=np.float64)


def rerank(
    rows: np.ndarray,
    scores: np.ndarray,
    overlap: np.ndarray,
    penalty: float,
    k: int = 10,
    *,
    years: np.ndarray | None = None,
    support: np.ndarray | None = None,
) -> retrieval.SearchResult:
    """Normalizes shortlist scores and applies preferences before top-k.

    Args:
        rows: Catalog rows in shortlist order.
        scores: Pair logits or RRF scores for the same rows.
        overlap: Genre Jaccard coefficient for each row.
        penalty: Cost of complete overlap in normalized score units.
        k: Number of output rows.
        years: Release years in shortlist order, if recency is requested.
        support: Optional log-scaled fraction of the vote cap.

    Returns:
        Ranked rows and adjusted scores. Equal scores prefer lower TMDB IDs.
    """
    if not len(rows):
        return rows, scores
    span = float(np.ptp(scores))
    normalized = (scores - scores.min()) / (span or 1.0)
    final = normalized - penalty * overlap
    if years is not None:
        final += year_bonus(years)
    if support is not None:
        final += 0.28 * support
    order = np.lexsort((rows, -final))[:k]
    return rows[order], final[order]
