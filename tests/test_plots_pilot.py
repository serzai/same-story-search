"""Checks deterministic selection and equal pools in the text pilot."""

import pandas as pd
import pytest

from samestory import plots_pilot


def test_select_pairs_ignores_grades_and_breaks_ties_by_query_id() -> None:
    labels = pd.DataFrame(
        [(q, i, 0) for q in range(40, 0, -1) for i in range(5 + (q == 39))],
        columns=["query_id", "id", "grade"],
    )
    pairs = plots_pilot.select_pairs(labels, set(range(6)))
    assert set(pairs.query_id) == {7, 8, 9, 10, 11, 12, 13, 39}
    assert plots_pilot.select_pairs(labels, set(range(4))).empty
    grades = labels.assign(grade=2)
    pd.testing.assert_frame_equal(
        pairs, plots_pilot.select_pairs(grades, set(range(6)))
    )


def test_results_include_only_judged_movies_and_keep_zero_scores() -> None:
    movies = pd.DataFrame(
        {
            "id": [11, 12, 13],
            "overview": ["lost", "home", "lost"],
            "plot": ["blue", "red", "red"],
            "abstract": ["identity", "identity", "red"],
        }
    ).set_index("id")
    labels = pd.DataFrame(
        {
            "query_id": [7, 7],
            "id": [12, 11],
            "grade": [2, 0],
        }
    )
    result = plots_pilot.compare(movies, labels, {7: "red"})
    assert result.system.to_list() == ["S0", "S1", "S2", "S3"]
    assert result["mrr@10"].to_list() == [0.5, 1.0, 0.5, 1.0]
    assert result["ndcg@10"].to_list() == pytest.approx(
        [0.63093, 1.0, 0.63093, 1.0]
    )
    assert result.grade_2.to_list() == [1] * 4
    assert result.grade_1.to_list() == [0] * 4
    assert result.grade_0.to_list() == [1] * 4
