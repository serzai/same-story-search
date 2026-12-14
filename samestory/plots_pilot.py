"""Compares four plot representations on a fixed, judged candidate pool."""

import pathlib

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from samestory import metrics
from samestory import retrieval

REPORTS = pathlib.Path("reports/iteration2")
# Exclude prompts and results already visible to the abstract writer.
EXPOSED = {1, 2, 3, 4, 5, 6, 15, 21, 23, 27, 38}


def _movies(ids: set[int]) -> pd.DataFrame:
    """Streams catalog batches and retains English Wikipedia plots."""
    catalog = pq.ParquetFile("data/catalog.parquet")
    wanted = pa.array(sorted(ids), type=pa.int64())
    columns = ["id", "overview", "plot", "wikipedia_link"]
    films = []
    for batch in catalog.iter_batches(2048, columns=columns, use_threads=False):
        selected = batch.filter(pc.is_in(batch["id"], value_set=wanted))
        for movie in selected.to_pylist():
            link = movie["wikipedia_link"] or ""
            plot = movie["plot"].strip()
            if (
                link.startswith(
                    ("https://en.wikipedia.org/", "http://en.wikipedia.org/")
                )
                and len(plot.split()) >= 50
                and plot != movie["overview"].strip()
            ):
                films.append(movie)
    return pd.DataFrame(films).set_index("id")


def select_pairs(labels: pd.DataFrame, available: set[int]) -> pd.DataFrame:
    """Selects eight pools by coverage only, favoring lower IDs in ties."""
    pairs = labels.loc[
        ~labels.query_id.isin(EXPOSED) & labels.id.isin(available),
        ["query_id", "id"],
    ]
    counts = pairs.groupby("query_id", sort=True).size()
    chosen = counts[counts >= 5].nlargest(8).index
    return pairs[pairs.query_id.isin(chosen)]


def compare(
    movies: pd.DataFrame, labels: pd.DataFrame, queries: dict[int, str]
) -> pd.DataFrame:
    """Reranks the same judged candidates with one BM25 index per text type.

    Args:
        movies: Overviews, plots and frozen abstracts indexed by TMDB ID.
        labels: Unique query-movie pairs and their relevance grades.
        queries: English lexical query text by query ID.

    Returns:
        Per-query metrics and grade counts for S0 through S3.
    """
    movies = movies.sort_index()
    texts = {
        "S0": movies.overview,
        "S1": movies["plot"],
        "S2": movies.abstract,
        "S3": movies.overview + " " + movies["plot"] + " " + movies.abstract,
    }
    rows = []
    for system, documents in texts.items():
        index = retrieval.BM25.build(documents)
        for qid, group in labels.groupby("query_id"):
            qrels = dict(zip(group.id, group.grade, strict=True))
            hits, values = index.search(queries[qid], len(movies))
            # BM25 drops zero-score hits. Put them last in TMDB ID order.
            scores = np.zeros(len(movies))
            scores[hits] = values
            candidates = movies.index.get_indexer(sorted(qrels))
            if (candidates < 0).any():
                raise ValueError("Missing pilot movie")
            order = retrieval.top(scores[candidates], 10)
            ranked = movies.index[candidates[order]].tolist()
            rows.append(
                {
                    "system": system,
                    "query_id": qid,
                    "grade_0": int(group.grade.eq(0).sum()),
                    "grade_1": int(group.grade.eq(1).sum()),
                    "grade_2": int(group.grade.eq(2).sum()),
                    "ndcg@10": metrics.ndcg_at_k(ranked, qrels),
                    "mrr@10": metrics.mrr_at_k(ranked, qrels),
                    "ranking": " ".join(map(str, ranked)),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    """Verifies the frozen subset and writes a reproducible pilot table."""
    labels = pd.concat(
        pd.read_csv(path)
        for path in sorted((REPORTS / "labels").glob("part*.csv"))
    )
    if not labels.source.eq("model").all() or labels.pool_id.nunique() != 1:
        raise ValueError("Expected one model judgment pool")
    movies = _movies(set(labels.id))
    pairs = select_pairs(labels, set(movies.index))
    abstracts = pd.read_csv(REPORTS / "pilot_abstracts.csv").set_index("id")
    if set(pairs.id) != set(abstracts.index):
        raise ValueError("Candidate IDs do not match frozen abstracts")
    movies = abstracts.join(movies, validate="one_to_one")
    judged = pairs.merge(labels, on=["query_id", "id"], validate="one_to_one")
    queries = pd.read_csv("queries/iteration2.csv").set_index("query_id")
    results = compare(movies, judged, queries.lexical_text.to_dict())
    results.to_csv(REPORTS / "pilot.csv", index=False)
    print(results.groupby("system")[["ndcg@10", "mrr@10"]].mean())


if __name__ == "__main__":
    main()
