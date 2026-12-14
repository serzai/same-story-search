"""Unit tests for vector space diagnostics and PCA spectrum."""

import numpy as np
import pandas as pd

from samestory import analysis
from samestory import compression


def test_norm_coordinate_and_pca_spectrum_on_synthetic_data() -> None:
    rng = np.random.default_rng(20260605)
    latent = rng.standard_normal((120, 4)).astype(np.float32)
    basis = rng.standard_normal((4, 16)).astype(np.float32)
    vectors = compression.l2_normalize(latent @ basis)

    stats = analysis.norm_and_coordinate_stats(vectors, sample_rows=50)
    assert stats["norms"]["max_abs_dev_from_1"] < 1e-5
    assert stats["dim"] == 16

    spec = analysis.full_corpus_pca_spectrum(vectors)
    assert spec["participation_ratio"] < 8.0
    assert spec["cumulative_variance"][-1] > 0.9999


def test_cosine_distributions_separates_relevant_from_random() -> None:
    vectors = np.eye(6, dtype=np.float32)
    queries = vectors[:2].copy()
    doc_ids = np.arange(10, 16, dtype=np.int64)
    query_ids = np.array([10, 11], dtype=np.int64)
    qrels = pd.DataFrame(
        [(10, 10, 2), (11, 11, 1)], columns=["query_id", "id", "grade"]
    )
    nn_scores = np.ones((2, 10), dtype=np.float32)

    summary, raw = analysis.cosine_distributions(
        vectors,
        queries,
        doc_ids,
        query_ids,
        qrels,
        nn_scores,
        n_random_pairs=50,
    )
    assert summary["relevant_all"]["mean"] == 1.0
    assert summary["random_pairs"]["mean"] == 0.0
    assert len(raw["random"]) == 50
