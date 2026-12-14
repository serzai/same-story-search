"""Checks blind candidate pooling, data integrity, and paired comparisons."""

import json

import numpy as np
import pandas as pd
import pytest

from samestory import judging


def _queries() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "query_id": [21, 22],
            "source_id": [500, None],
            "text": ["Экзамен", "A test </script>"],
            "lexical_text": ["Exam", "A test </script>"],
            "language": ["ru", "en"],
            "origin": ["catalog_prompt", "authored"],
        }
    )


def _rankings() -> dict[str, pd.DataFrame]:
    frame = pd.DataFrame(
        {
            "query_id": [21] * 11 + [22] * 11,
            "rank": list(range(1, 12)) * 2,
            "id": list(range(1, 12)) * 2,
        }
    )
    final = frame.copy()
    final["id"] = [12, *range(1, 11)] * 2
    return {"bm25": frame, "numpy": frame.copy(), "final": final}


def _pool() -> judging.Pool:
    return judging.Pool.create(_queries(), _rankings())


def test_queries_are_balanced_and_provenance_is_explicit():
    queries = pd.read_csv("queries/iteration2.csv")
    assert queries.query_id.tolist() == list(range(1, 41))
    assert queries.source_id.nunique() == 20
    assert (queries.origin == "user_example").sum() == 1
    assert queries[["text", "lexical_text"]].notna().all().all()
    assert queries.text.nunique() == 40
    assert queries.language.value_counts().to_dict() == {"en": 20, "ru": 20}
    english = queries[queries.language == "en"]
    assert english.text.tolist() == english.lexical_text.tolist()
    a, b = judging.split_queries(queries)
    assert not set(a) & set(b)
    for ids in (a, b):
        part = queries[queries.query_id.isin(ids)]
        assert len(part) == 20
        assert (part.language == "ru").sum() == 10
        assert part.source_id.notna().sum() == 10


def test_pool_is_rank_independent_deduplicated_and_reproducible():
    pool = _pool()
    assert len(pool.items) == 22
    assert not pool.items.duplicated(["query_id", "id"]).any()
    assert 11 not in pool.items.id.to_list()
    assert pool.items.grade.isna().all()
    reversed_frames = {
        key: frame.iloc[::-1] for key, frame in reversed(_rankings().items())
    }
    other = judging.Pool.create(_queries(), reversed_frames)
    pd.testing.assert_frame_equal(pool.items, other.items)
    queries = _queries().astype({"source_id": "Int64"})
    assert pool.key == judging.Pool.create(queries, reversed_frames).key
    changed = _queries()
    changed.loc[0, "text"] = "Different query"
    assert pool.key != judging.Pool.create(changed, _rankings()).key


@pytest.mark.parametrize(
    ("field", "value"),
    [("rank", 2), ("id", 2), ("id", 500), ("query_id", 99), ("id", np.nan)],
)
def test_invalid_rankings_are_rejected(field, value):
    frames = _rankings()
    frames["final"].loc[0, field] = value
    with pytest.raises(ValueError):
        judging.Pool.create(_queries(), frames)


def test_no_query_may_disappear():
    frames = _rankings()
    frames["final"] = frames["final"].iloc[:11]
    with pytest.raises(ValueError):
        judging.Pool.create(_queries(), frames)


def test_short_rankings_and_nullable_ids_are_rejected():
    frames = _rankings()
    frames["bm25"] = frames["bm25"].iloc[:-2]
    with pytest.raises(ValueError):
        judging.Pool.create(_queries(), frames)
    frames = _rankings()
    frames["numpy"]["id"] = frames["numpy"].id.astype("Int64")
    frames["numpy"].loc[0, "id"] = pd.NA
    with pytest.raises(ValueError):
        judging.Pool.create(_queries(), frames)


def test_missing_foreign_duplicate_or_invalid_labels_are_rejected(tmp_path):
    pool = _pool()
    filled = pool.items.assign(grade=1)
    for frame in (
        filled.iloc[:-1],
        filled.assign(grade=1.5),
        filled.assign(grade=3),
        filled.assign(grade=-1),
        filled.assign(pool_id="other"),
        filled.assign(id=666),
        filled.drop(columns="pool_id"),
        pool.items,
        pd.concat([filled, filled.iloc[[0]]]),
    ):
        file = tmp_path / "labels.csv"
        frame.to_csv(file, index=False)
        for source in ("expert", "model"):
            with pytest.raises(ValueError):
                pool.read_labels([file], source)


def test_two_shards_score_against_the_same_query_order(tmp_path):
    pool = _pool()
    labels = pool.items.assign(grade=np.where(pool.items.id == 12, 2, 0))
    paths = []
    for query_id in (22, 21):
        path = tmp_path / f"{query_id}.csv"
        labels[labels.query_id == query_id].to_csv(path, index=False)
        paths.append(path)
    qrels = pool.read_labels(paths, "expert")
    model_path = tmp_path / "model.csv"
    labels.assign(source="model").to_csv(model_path, index=False)
    assert pool.read_labels([model_path], "model") == qrels
    results = judging.evaluate(pool, qrels, tmp_path, "expert")
    assert results["systems"]["final"]["ndcg@10"] == 1
    assert results["systems"]["bm25"]["mrr@10"] == 0
    assert results["comparisons"]["bm25"]["n_improved"] == 2
    assert results["comparisons"]["numpy"]["p_holm"] <= 1
    assert results["source"] == "expert"
    assert json.loads((tmp_path / "metrics.json").read_text()) == results
    assert pd.read_csv(tmp_path / "failures.csv").empty


def test_failure_cases_exclude_queries_without_positive_labels(tmp_path):
    pool = _pool()
    labels = {(21, 10): 2}
    qrels = {qid: {} for qid in [21, 22]}
    for row in pool.items.itertuples():
        qrels[row.query_id][row.id] = labels.get((row.query_id, row.id), 0)
    results = judging.evaluate(pool, qrels, tmp_path, "model")
    assert results["queries_without_positives"] == [22]
    assert results["systems"]["bm25"]["recall@10"] == 0.5
    failures = pd.read_csv(tmp_path / "failures.csv")
    assert failures.query_id.tolist() == [21]
    assert failures.final_ndcg.tolist() == [0]
    assert failures.gap.iloc[0] > 0


def test_html_hides_method_names_and_escapes_catalog_data(tmp_path):
    pool = _pool()
    ids = list(range(1, 13)) + [500]
    movies = pd.DataFrame(
        {
            "id": ids,
            "title": [f"Film {i}" for i in ids],
            "overview": ["</script><img src=x>"] * len(ids),
            "year": 2020,
            "genres": "Comedy",
        }
    )
    path = tmp_path / "catalog.parquet"
    movies.to_parquet(path, index=False)
    judging.prepare(pool, path, tmp_path)
    for name in ["judge.html", "judge_a.html", "judge_b.html"]:
        html = (tmp_path / name).read_text()
        assert "bm25" not in html and "numpy" not in html
        assert "</script><img" not in html and "A test </script>" not in html
        assert "source_id" not in html and '"rank"' not in html
        assert "localStorage" in html
        assert pool.key in html
    assert len(pd.read_csv(tmp_path / "pool.csv")) == 22
    records = (tmp_path / "blind.jsonl").read_text().splitlines()
    assert len(records) == 2
    first = json.loads(records[0])
    assert first["source_title"] == "Film 500"
    assert len(first["items"]) == 11
    assert first["items"][0]["pool_id"] == pool.key
    assert "rank" not in first["items"][0]


def test_model_input_cannot_be_imported_as_expert_labels(tmp_path):
    pool = _pool()
    path = tmp_path / "labels.csv"
    pool.items.assign(grade=1, source="model").to_csv(path, index=False)
    with pytest.raises(ValueError):
        pool.read_labels([path], "expert")
