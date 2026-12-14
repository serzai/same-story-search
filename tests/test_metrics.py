"""Unit tests for hand-computed IR metrics, ANN overlap, and Wilcoxon tests."""

import math
import pathlib

import numpy as np
import pandas as pd
import pytest

from samestory import metrics


def test_ndcg_matches_hand_calculation_with_graded_gains() -> None:
    qrels = {10: 2, 20: 1, 30: 2}
    # Ranked list: grade=1 at rank 1, non-relevant at rank 2, grade=2 at 3.
    ranked = [20, 99, 10, 30]
    dcg = (
        (2**1 - 1) / math.log2(2)
        + (2**2 - 1) / math.log2(4)
        + (2**2 - 1) / math.log2(5)
    )
    idcg = (
        (2**2 - 1) / math.log2(2)
        + (2**2 - 1) / math.log2(3)
        + (2**1 - 1) / math.log2(4)
    )
    assert metrics.ndcg_at_k(ranked, qrels, k=4) == pytest.approx(dcg / idcg)
    assert metrics.ndcg_at_k([30, 10, 20], qrels, k=3) == pytest.approx(1.0)
    assert metrics.ndcg_at_k([99, 98], qrels, k=2) == 0.0
    assert metrics.ndcg_at_k([10], {}, k=10) == 0.0
    assert metrics.ndcg_at_k([10], qrels, k=0) == 0.0


def test_mrr_ap_and_recall_match_hand_calculation() -> None:
    qrels = {1: 2, 3: 1, 5: 1}
    ranked = [2, 3, 4, 1]
    # Relevant hits at rank 2 (P@2=1/2) and rank 4 (P@4=2/4); 3 total relevant.
    assert metrics.mrr_at_k(ranked, qrels, k=4) == pytest.approx(0.5)
    assert metrics.mrr_at_k(ranked, qrels, k=1) == 0.0
    assert metrics.ap_at_k(ranked, qrels, k=4) == pytest.approx(
        (0.5 + 0.5) / 3.0
    )
    assert metrics.recall_at_k(ranked, qrels, k=4) == pytest.approx(2.0 / 3.0)
    # Duplicate IDs inside top-k must not inflate recall.
    assert metrics.recall_at_k([1, 1, 1], qrels, k=3) == pytest.approx(
        1.0 / 3.0
    )


def test_ann_recall_measures_exact_neighbor_overlap() -> None:
    exact = [10, 20, 30, 40]
    candidate = [20, 99, 10, 88, 30]
    assert metrics.ann_recall_at_k(candidate, exact, k=4) == pytest.approx(0.5)
    assert metrics.ann_recall_at_k(exact, exact, k=4) == pytest.approx(1.0)
    assert metrics.ann_recall_at_k(candidate, [], k=4) == 0.0


def test_evaluate_queries_preserves_order_and_handles_missing(
    tmp_path: pathlib.Path,
) -> None:
    qrels_path = tmp_path / "qrels.csv"
    pd.DataFrame(
        [(100, 1, 2), (100, 2, 1), (200, 5, 2)],
        columns=["query_id", "id", "grade"],
    ).to_csv(qrels_path, index=False)
    qrels = metrics.load_qrels(qrels_path)

    frame = pd.DataFrame(
        [(100, 1, 1, 0.9), (100, 9, 2, 0.5)],
        columns=["query_id", "id", "rank", "score"],
    )
    rankings = metrics.rankings_from_frame(frame)
    reference = {100: [1, 2], 200: [5, 6]}

    per_query = metrics.evaluate_queries(
        rankings, qrels, query_ids=[100, 200], k=2, reference=reference
    )
    assert per_query["query_id"].tolist() == [100, 200]
    assert per_query["mrr@2"].tolist() == [1.0, 0.0]
    assert per_query["ann_recall@2"].tolist() == [0.5, 0.0]
    summary = metrics.summarize_metrics(per_query)
    assert summary["mrr@2"] == pytest.approx(0.5)
    assert summary["ann_recall@2"] == pytest.approx(0.25)


def test_wilcoxon_and_holm_bonferroni() -> None:
    baseline = np.array([0.1, 0.2, 0.1, 0.3, 0.2, 0.1, 0.2, 0.3, 0.1, 0.2])
    better = baseline + 0.15
    res = metrics.wilcoxon_test(better, baseline, n_bootstrap=1000)
    assert res["mean_diff"] == pytest.approx(0.15)
    assert res["effect_size_r"] == pytest.approx(1.0)
    assert res["n_improved"] == 10
    assert res["n_worsened"] == 0
    assert res["p_value"] < 0.01
    assert res["ci_low"] > 0.0

    tied = metrics.wilcoxon_test(baseline, baseline, n_bootstrap=500)
    assert tied["p_value"] == 1.0
    assert tied["effect_size_r"] == 0.0
    assert tied["n_tied"] == 10

    adjusted = metrics.holm_bonferroni([0.01, 0.04, 0.03, 0.20])
    assert adjusted == pytest.approx([0.04, 0.09, 0.09, 0.20])

    with pytest.raises(ValueError, match="non-empty"):
        metrics.wilcoxon_test([1.0], [1.0, 2.0])
