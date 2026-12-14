"""Tests the HTTP service without downloading the corpus or ONNX weights."""

import json
from unittest import mock

from fastapi import testclient
import numpy as np
import pandas as pd
import pytest

from samestory import neural
from samestory import service
from samestory import titles


@pytest.mark.parametrize("parameter", ["pca", "adapter"])
def test_server_rejects_mixed_model_versions(tmp_path, monkeypatch, parameter):
    pca = tmp_path / "pca.npz"
    adapter = tmp_path / "adapter.npz"
    monkeypatch.setattr(service.live, "ROOT", tmp_path)
    pca.write_bytes(b"projection")
    adapter.write_bytes(b"adapter")
    manifest = {
        "sha256": {
            "pca.npz": service.dataset.sha256(pca),
            "adapter.npz": service.dataset.sha256(adapter),
        },
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / f"{parameter}.npz").write_bytes(b"another snapshot")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        service.Engine.load()


class Search:
    def search(self, query, k, exclude):
        rows = np.array([i for i in range(3) if i != exclude])
        return rows, np.ones(len(rows))


class Identity:
    def transform(self, vectors, dim):
        return vectors


@pytest.fixture
def client():
    frame = pd.DataFrame(
        {
            "id": [11, 12, 13],
            "title": ["Time", "Time Machine", "Time"],
            "overview": ["Loop", "Loop again", "Try again"],
            "year": [2001, 2002, 2003],
            "popularity": [4, 8, 6],
            "genres": ["Drama", "Drama", "Comedy, Action"],
            "poster_path": [None, "None", "/oYuLEt3zVCKq57qu2F8dT7NIa6f.jpg"],
        }
    )
    engine = service.Engine(
        service.Catalog(frame.convert_dtypes(dtype_backend="pyarrow")),
        Search(),
        Search(),
        Identity(),
        lambda text: np.ones(2),
        lambda q, docs: np.array([1.0, 1.0])
        if len(docs) == 2
        else np.array([1.0, 0.1, 0.9]),
    )
    with testclient.TestClient(service.create_app(lambda: engine)) as http:
        yield http


def test_catalog_suggestions_and_static_files(client):
    assert "SameStory" in client.get("/").text
    assert client.get("/api/genres").json()["genres"] == [
        "Action",
        "Comedy",
        "Drama",
    ]
    hits = client.get("/api/suggest?q=time").json()["movies"]
    assert [m["id"] for m in hits] == [13, 11, 12]
    assert hits[-1]["poster_path"] is None
    assert client.get("/api/suggest?q=11").json()["movies"][0]["id"] == 11


@pytest.fixture
def saga(client):
    engine = client.app.state.engine
    names = pd.DataFrame(
        [
            (11, "Звёздные войны. Эпизод IV", "ru"),
            (12, "Империя наносит ответный удар", "ru"),
            (12, "Империя", "alias"),
            (11, "Звёздные войны", "series"),
            (12, "Звёздные войны", "series"),
        ],
        columns=["id", "title", "kind"],
    )
    engine.catalog = service.Catalog(engine.catalog.movies, names)
    return client


@pytest.mark.parametrize(
    "name",
    ["звездные войны", " «ЗВЁЗДНЫЕ ВОЙНЫ» ", "звездные вой", "звезные войны"],
)
def test_series_search_skips_plot_models(saga, name):
    saga.app.state.engine.encode = mock.Mock(side_effect=AssertionError)
    data = saga.get("/api/search", params={"q": name}).json()
    assert data["by_title"]
    assert [film["id"] for film in data["results"]] == [11, 12]
    assert data["results"][0]["title_ru"] == "Звёздные войны. Эпизод IV"


def test_titles_support_suggestions_aliases_and_explicit_year(saga):
    def ids(name):
        hits = saga.get("/api/search", params={"q": name}).json()
        return [r["id"] for r in hits["results"]]

    assert ids("Империя") == [12]
    assert ids("Time (2001)") == [11]
    assert ids("Звездные войны 2002") == [12]
    assert ids("Time") == [13, 11]
    data = saga.get("/api/suggest", params={"q": "звездн"}).json()
    assert [m["id"] for m in data["movies"]] == [11, 12]


def test_explicit_similarity_and_free_plots_are_not_title_results(saga):
    result = saga.get("/api/search", params={"q": "как звездные войны"}).json()
    assert result["source"]["id"] == 11
    assert 11 not in [r["id"] for r in result["results"]]
    for q in ["война в космосе", "Как спасти принцессу от империи?"]:
        data = saga.get("/api/search", params={"q": q}).json()
        assert not data["by_title"] and data["source"] is None
    data = saga.get("/api/search?q=Time&plot_only=true").json()
    assert not data["by_title"]
    assert not titles.normalize(" … ? ")


@pytest.mark.parametrize("mode", ["final", "hybrid", "dense", "bm25"])
def test_mode_and_source_exclusion(client, mode):
    data = client.get(
        f"/api/search?mode={mode}&movie_id=11&different_genre=true"
    ).json()
    assert data["source"]["title"] == "Time"
    assert data["penalty_applied"] == (mode == "final")
    assert {m["id"] for m in data["results"]} == {12, 13}
    assert data["timing"]["total_ms"] >= data["timing"]["encode_ms"]
    if mode == "final":
        assert data["results"][0]["id"] == 13


def test_genre_constraint_is_optional_and_soft(client):
    url = "/api/search?q=loop&different_genre=true"
    assert not client.get(url).json()["penalty_applied"]
    data = client.get(url + "&exclude_genre=Drama").json()
    assert data["penalty_applied"]
    assert [m["id"] for m in data["results"]] == [13, 11, 12]


def test_recency_breaks_close_ties_only_in_smart_search(client):
    engine = client.app.state.engine
    engine.catalog.movies["year"] = [1960, 2026, 2021]
    engine.rerank = lambda q, docs: np.array([1.0, 0.1, 0.96])
    url = "/api/search?q=loop"
    original = client.get(url).json()
    recent = client.get(url + "&prefer_recent=true").json()
    assert [m["id"] for m in original["results"]] == [11, 13, 12]
    assert [m["id"] for m in recent["results"]] == [13, 11, 12]
    for mode in ("dense", "bm25", "hybrid"):
        base = f"{url}&mode={mode}"
        assert (
            client.get(base).json()["results"]
            == client.get(base + "&prefer_recent=true").json()["results"]
        )


def test_recency_preserves_source_exclusion_and_genre_penalty(client):
    engine = client.app.state.engine
    engine.catalog.movies["year"] = [1998, 2026, 1950]
    url = "/api/search?movie_id=11&prefer_recent=true&different_genre=true"
    data = client.get(url).json()
    assert [movie["id"] for movie in data["results"]] == [13, 12]


def test_russian_search_uses_projected_vector_and_original_text(client):
    engine = client.app.state.engine
    engine.ru_adapter = mock.Mock(return_value=np.array([0.6, 0.8]))
    engine.lexical.search = mock.Mock(side_effect=AssertionError)
    engine.index.search = mock.Mock(wraps=engine.index.search)
    engine.rerank = mock.Mock(wraps=engine.rerank)
    text = "Снова и снова один и тот же день"
    params = dict(q=text, movie_id=11, different_genre=True)
    data = client.get("/api/search", params=params).json()
    np.testing.assert_array_equal(engine.ru_adapter.call_args.args[0], [1, 1])
    vector, depth, row = engine.index.search.call_args.args
    np.testing.assert_allclose(vector, [0.6, 0.8])
    assert (depth, row) == (30, 0)
    engine.rerank.assert_called_once_with(text, ["Loop again", "Try again"])
    assert data["penalty_applied"]
    assert [movie["id"] for movie in data["results"]] == [13, 12]


@pytest.mark.parametrize(
    "mode,text",
    [
        ("final", "An English plot with ё"),
        ("final", ""),
        ("final", "2026"),
        ("bm25", "петля времени"),
        ("dense", "петля времени"),
        ("hybrid", "петля времени"),
    ],
)
def test_other_modes_and_movie_search_keep_their_rankings(client, mode, text):
    params = dict(mode=mode, q=text, movie_id=11)
    before = client.get("/api/search", params=params).json()
    client.app.state.engine.ru_adapter = mock.Mock(side_effect=AssertionError)
    after = client.get("/api/search", params=params).json()
    assert after["results"] == before["results"]


def test_missing_adapter_keeps_hybrid_search(client):
    engine = client.app.state.engine
    engine.lexical.search = mock.Mock(wraps=engine.lexical.search)
    response = client.get("/api/search", params={"q": "петля времени"})
    assert response.status_code == 200
    engine.lexical.search.assert_called_once()


def test_russian_adapter_projects_then_normalizes(tmp_path):
    path = tmp_path / "weights.npz"
    weight = np.eye(256, dtype=np.float32)
    weight[0, 1] = 4
    bias = np.zeros(256, dtype=np.float32)
    bias[0] = 2
    np.savez(path, weight=weight, bias=bias)
    adapter = neural.RussianAdapter(path)
    result = adapter(np.eye(256, dtype=np.float32)[0])
    assert result.dtype == np.float32
    np.testing.assert_allclose(result[:2], [0.6, 0.8])
    np.testing.assert_allclose(np.linalg.norm(result), 1)


@pytest.mark.parametrize("size,value", [(128, 0.0), (256, np.nan)])
def test_russian_adapter_rejects_bad_weights(tmp_path, size, value):
    path = tmp_path / "weights.npz"
    np.savez(path, weight=np.eye(size), bias=np.full(size, value))
    with pytest.raises(ValueError):
        neural.RussianAdapter(path)


@pytest.mark.parametrize(
    "params,status",
    [
        ("q=%20", 422),
        ("movie_id=99", 404),
        ("mode=random&q=x", 422),
        ("q=x&exclude_genre=Bad", 422),
        ("movie_id=-3", 422),
    ],
)
def test_bad_request(client, params, status):
    assert client.get("/api/search?" + params).status_code == status


def test_missing_posters_do_not_trigger_requests(client):
    movies = client.get("/api/suggest?q=time").json()["movies"]
    assert [m["poster_path"] for m in movies[1:]] == [None, None]
    for movie_id in [11, 12, 99]:
        assert client.get(f"/api/posters/{movie_id}.jpg").status_code == 404


def test_poster_uses_only_the_catalog_path(client, monkeypatch):
    calls = []

    def fetch(path):
        calls.append(path)
        return b"\xff\xd8\xffimage"

    monkeypatch.setattr(service.posters, "fetch", fetch)
    result = client.get("/api/posters/13.jpg?path=ignored")
    assert calls == ["/oYuLEt3zVCKq57qu2F8dT7NIa6f.jpg"]
    assert result.content == b"\xff\xd8\xffimage"
    assert result.headers["content-type"] == "image/jpeg"
    assert "max-age=" in result.headers["cache-control"]
    assert client.get("/api/posters/unknown.jpg").status_code == 422
