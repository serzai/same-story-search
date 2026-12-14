"""Tests for preparing the rated serving snapshot."""

import pandas as pd
import pytest

from samestory import live


def test_threshold_and_zero_ratings_preserve_embedding_rows():
    films = pd.DataFrame({"id": [5, 6, 9, 10], "vote_average": [0, 9, 6, 8]})
    votes = pd.Series({10: 5, 5: 31, 9: 7, 6: 4})
    selected = live.rated(films, votes)
    assert selected.index.tolist() == [2, 3]
    assert selected.votes.tolist() == [7, 5]
    with pytest.raises(ValueError, match="vote counts"):
        live.rated(films, votes.drop(10))


def test_longer_plots_prefer_current_source_then_cmu():
    movies = pd.DataFrame(
        {"id": [10, 20, 30], "overview": ["abc"] * 3, "plot": ["long", "", "a"]}
    )
    info = live.enrich(
        movies, pd.Series({10: "another", 20: "detailed", 30: "b"})
    )
    assert info.origin.tolist() == ["wikipedia", "cmu", "tmdb"]
    assert info.context.tolist() == ["long", "detailed", ""]
