"""Tests for relevance labels derived from hidden TMDB tags."""

import pandas as pd
import pytest

from samestory import validation


def test_labels_use_row_positions_and_skip_any_genre_overlap():
    films = pd.DataFrame(
        {
            "genres": [
                "Drama, Crime",
                "Action",
                "Action",
                "Action, crime",
                "Action",
                "",
            ],
            "keywords": [
                "fire, game, bet",
                "Fire, bet",
                "GAME, game",
                "fire, bet",
                None,
                "game",
            ],
        },
        index=[16, 23, 45, 50, 91, 123],
    )
    assert validation.make_queries(films, count=1) == {0: {1: 2, 2: 1}}
    with pytest.raises(ValueError):
        validation.make_queries(films, count=2)


def test_sample_does_not_depend_on_titles_or_descriptions():
    films = pd.DataFrame(
        {
            "genres": ["Action", "Comedy", "Drama", "Mystery"] * 4,
            "keywords": ["twin, letter, reunion"] * 16,
        }
    )
    expected = validation.make_queries(films, count=4)
    edited = films.assign(title="Other", overview="Unrelated")
    repeated = validation.make_queries(edited, count=4, seed=20260605)
    assert list(expected) == list(repeated)
    assert len(expected) == 4
    assert expected != validation.make_queries(edited, count=4, seed=7)
    for query, labels in expected.items():
        assert query not in labels
        assert len(labels) == 12
        assert set(labels.values()) == {2}


def test_rare_and_frequent_keywords_use_document_frequencies():
    films = pd.DataFrame(
        {
            "genres": ["Drama"] + ["Action"] * 5,
            "keywords": ["a, b, c, d", "a, b, c", "c, c", "b", "c, d", "d"],
        }
    )
    # Tags b and d occur in three films each. Tag c occurs in four.
    # Dropping c leaves two matches in row 1 and one each in rows 3, 4 and 5.
    queries = validation.make_queries(films, 1, max_df=3, rare_df=3)
    assert queries == {0: {1: 2, 3: 1, 4: 1, 5: 1}}
    with pytest.raises(ValueError, match="Only 0"):
        validation.make_queries(films, 1, max_df=3, rare_df=2)


def test_two_common_tags_can_be_partial_if_the_rare_ones_are_missing():
    films = pd.DataFrame(
        {
            "genres": ["Drama"] + ["Comedy"] * 5,
            "keywords": ["a, b, c, d"] * 2 + ["a, b"] * 3 + [None],
        }
    )
    queries = validation.make_queries(films, count=1)
    assert queries == {0: {1: 2, 2: 1, 3: 1, 4: 1}}


def test_query_count_must_be_positive():
    with pytest.raises(ValueError, match="positive"):
        validation.make_queries(pd.DataFrame(), count=0)
