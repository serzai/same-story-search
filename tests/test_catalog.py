"""Tests catalog cleaning and plot matching by TMDB ID."""

import json
import pathlib

import pandas as pd
import pytest

from samestory import catalog


def movie(key: int, **changes) -> dict[str, object]:
    row = {
        "id": key,
        "title": f"Film {key}",
        "overview": (
            f"Team {key} has one hour to plan a surprise "
            "before their neighbours return from work"
        ),
        "status": "Released",
        "release_date": "2026-12-13",
        "adult": False,
        "runtime": 90,
        "genres": "Comedy, Adventure",
        "keywords": "",
        "production_countries": "Italy",
        "original_language": "it",
        "poster_path": "",
        "popularity": 2.3,
        "vote_average": 5.2,
    }
    return row | changes


def build_sample(tmp_path: pathlib.Path, movies, plots=()):
    tmdb = tmp_path / "movies.csv"
    wiki = tmp_path / "plots.csv"
    output = tmp_path / "data/movies.parquet"
    report = tmp_path / "reports/catalog.json"
    pd.DataFrame(movies).to_csv(tmdb, index=False)
    stories = pd.DataFrame(plots, columns=["tmdb_id", "plot"])
    stories["wikipedia_link"] = [f"url-{i}" for i in stories.index]
    stories.to_csv(wiki, index=False)
    catalog.build_catalog(tmdb, wiki, output, report)
    return pd.read_parquet(output), json.loads(report.read_text())


def test_last_id_wins_before_filtering(tmp_path):
    rows = [
        movie(9),
        movie(1),
        movie(2, adult=True),
        movie(3, release_date="2026-12-14"),
        movie(4, release_date="2017-02-29"),
        movie(5, title="   "),
        movie(6, overview="one " * 14),
        movie(7, genres=""),
        movie(8, status="Planned"),
        movie(10),
        movie(10, overview=""),
    ]
    films, report = build_sample(tmp_path, rows)
    assert films["id"].tolist() == [1, 9]
    assert films["year"].tolist() == [2026, 2026]
    assert report["counts"]["raw"] == 11
    assert report["counts"]["unique_ids"] == 10
    assert report["counts"]["catalog"] == 2
    assert report["numeric"]["words"]["ks"] == pytest.approx(0.2)


def test_dedup_prefers_feature_then_known_runtime_then_smaller_id(tmp_path):
    phrase = movie(42)["overview"]
    rows = [
        movie(3, runtime=0, overview=phrase),
        movie(4, runtime=42, overview=phrase.upper()),
        movie(8, runtime=92, overview=phrase + "!"),
        movie(9, runtime=120, overview=phrase.replace(" ", "   ")),
        movie(12, runtime=0),
        movie(15, runtime=15, overview=movie(12)["overview"]),
    ]
    films, _ = build_sample(tmp_path, rows)
    assert films["id"].tolist() == [8, 15]


def test_left_join_has_one_row_per_movie_and_separate_texts(tmp_path):
    rows = [movie(1, keywords="space"), movie(42)]
    plots = [
        (1.0, "short"),
        (1.0, "longer plot"),
        (55.0, "unknown"),
        (None, "no id"),
    ]
    films, report = build_sample(tmp_path, rows, plots)
    assert films["plot"].tolist() == ["longer plot", ""]
    assert films["wikipedia_link"].tolist() == ["url-1", ""]
    assert films["keywords"].tolist() == ["space", ""]
    assert films["overview"].tolist() == [row["overview"] for row in rows]
    assert report["counts"]["with_plot"] == 1
    assert report["categories"]["genres"]["js_bits"] == pytest.approx(0)


def test_distribution_shift():
    assert catalog.ks_distance([1, 2, 2, 3], [1, 3]) == pytest.approx(0.25)
    assert catalog.ks_distance([2, 2, 3], [3, 2, 2]) == 0
    assert catalog.js_divergence([1, 0], [0, 1]) == pytest.approx(1)


def test_missing_values_do_not_remove_other_movies(tmp_path):
    rows = [movie(1, runtime=None), movie(2, adult=""), movie(3, adult="FALSE")]
    films, report = build_sample(tmp_path, rows)
    assert films["id"].tolist() == [1, 3]
    assert films["runtime"].tolist() == [0, 90]
    assert report["numeric"]["runtime"]["after"]["n"] == 1
    assert report["counts"]["unknown_runtime"] == 1
