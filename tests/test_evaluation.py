"""Tests for held-out judgments and the descriptive genre statistic."""

import pandas as pd
import pytest

from samestory import evaluation


def test_russian_replay_scores_only_the_common_pool():
    report = evaluation.russian()
    assert report["n_pairs"] == 394
    assert report["n_queries"] == 20
    assert report["systems"]["v2"]["ndcg@10"] == pytest.approx(0.6015119074)
    assert report["systems"]["v1"]["ndcg@10"] == pytest.approx(0.6130128863)
    assert report["v2_vs_v1"]["n_tied"] == 1
    assert report["repeat_matches"] == 31


def test_recency_replay_has_shared_judgments_for_both_lists():
    report = evaluation.recency()
    assert report["n_pairs"] == 427
    assert report["systems"]["v2"]["since_2020"] == 161
    assert report["systems"]["recent"]["since_2020"] == 182
    assert report["systems"]["recent"]["ndcg@10"] == pytest.approx(0.789288)


def test_catalog_comparison_judges_identical_queries():
    report = evaluation.russian(rated=True)
    assert set(report["systems"]) == {"v2", "rated", "refit", "mix"}
    assert report["n_queries"] == 20
    assert report["mix_vs_rated"]["n_queries"] == 20
    assert report["refit_vs_rated"]["n_queries"] == 20


def test_disjoint_skips_text_only_queries_and_checks_all_source_genres():
    queries = pd.DataFrame({"query_id": [1, 2], "source_id": [10, None]})
    genres = {10: "Comedy, Drama", 20: "Drama", 30: "Action"}
    rankings = {1: [20, 30], 2: [30, 30]}
    assert evaluation.disjoint(queries, genres, rankings) == 0.5


def test_agreement_rejects_foreign_pairs_and_excludes_unrepeated_rows():
    primary = pd.DataFrame(
        {
            "pool_id": ["pool"] * 4,
            "query_id": [1, 1, 1, 2],
            "id": [10, 11, 12, 13],
            "grade": [0, 1, 2, 2],
            "source": ["model"] * 4,
        }
    )
    repeat = primary.iloc[:3].copy()
    assert evaluation.agreement(primary, repeat)["linear_kappa"] == 1
    repeat.loc[0, "grade"] = 1
    scores = evaluation.agreement(primary, repeat)
    assert scores["agreement"] == pytest.approx(2 / 3)
    assert scores["linear_kappa"] == pytest.approx(4 / 7)
    repeat.loc[1, "id"] = 40
    with pytest.raises(ValueError, match="repeat"):
        evaluation.agreement(primary, repeat)


def test_frozen_rankings_cover_the_labeled_sample():
    pool = evaluation.frozen_pool()
    grades = pool.read_labels(
        sorted(evaluation.LABELS.glob("part*.csv")), "model"
    )
    assert len(grades) == 40
    assert len(pool.items) == 1192
    for row in pool.queries.itertuples():
        if pd.isna(row.source_id):
            qid = row.query_id
            assert (
                pool.rankings["final"][qid] == pool.rankings["no_penalty"][qid]
            )
