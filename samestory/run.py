"""Measures retrieval time and exports rankings for one method."""

import argparse
from collections.abc import Callable
import json
import pathlib
import platform
import resource
import sys
import time

import numpy as np
import pandas as pd

from samestory import dataset
from samestory import retrieval

Search = Callable[[int, str, int], tuple[np.ndarray, np.ndarray]]

OUTPUT = pathlib.Path("outputs")
METHODS = ("bm25", "numpy", "faiss", "rrf")
DEPTH = 100


def load_vectors(
    data: pathlib.Path,
    output: pathlib.Path,
    ids: np.ndarray | pd.Series,
    query_ids: np.ndarray | pd.Series,
) -> tuple[np.ndarray, np.ndarray]:
    """Opens the document and query matrices as read-only memory maps.

    Args:
        data: Directory containing the dataset manifest.
        output: Directory containing the exported embeddings.
        ids: Expected TMDB IDs in catalog order.
        query_ids: Expected source movie IDs in query order.

    Returns:
        The document and query matrices, in that order.

    Raises:
        ValueError: The manifest, row order, dtype or shape does not match.
    """
    meta = json.loads((output / "encoding.json").read_text(encoding="utf-8"))
    if meta["manifest_sha256"] != dataset.sha256(data / "manifest.json"):
        raise ValueError("Vectors belong to a different dataset manifest")

    def matrix(name, keys, expected):
        if not np.array_equal(np.load(output / f"{keys}.npy"), expected):
            raise ValueError(f"Wrong row order: {keys}")
        values = np.load(output / f"{name}.npy", mmap_mode="r")
        if (
            values.ndim != 2
            or len(values) != len(expected)
            or values.dtype != np.float32
        ):
            raise ValueError(f"Invalid vectors: {name}")
        return values

    documents = matrix("vectors", "ids", ids)
    queries = matrix("queries", "query_ids", query_ids)
    if documents.shape[1] != queries.shape[1]:
        raise ValueError("Vector dimensions differ")
    return documents, queries


def hybrid_search(
    lexical: retrieval.BM25,
    dense: retrieval.NumpyIndex,
    text: str,
    vector: np.ndarray,
    exclude: int | None = None,
    k: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Fuses two top-100 rankings and returns up to k rows with RRF scores."""
    words, _ = lexical.search(text, DEPTH, exclude)
    neighbors, _ = dense.search(vector, DEPTH, exclude)
    return retrieval.rrf(words, neighbors, k)


def _build_index(
    method: str,
    data: pathlib.Path,
    output: pathlib.Path,
    ids: np.ndarray,
    query_ids: pd.Series,
    catalog_hash: str,
) -> Search:
    """Prepares a search function taking query position, text and source row."""
    if method == "bm25":
        texts = pd.read_parquet(data / "catalog.parquet", columns=["overview"])
        index = retrieval.BM25.build(texts.overview)
        index.save(output / "bm25.npz", catalog_hash)
        return lambda i, text, row: index.search(text, DEPTH, row)

    vectors, queries = load_vectors(data, output, ids, query_ids)
    index = (
        retrieval.FaissIndex(vectors)
        if method == "faiss"
        else retrieval.NumpyIndex(vectors)
    )
    if method != "rrf":
        return lambda i, text, row: index.search(queries[i], DEPTH, row)

    lexical = retrieval.BM25.load(output / "bm25.npz", catalog_hash)

    def hybrid(i: int, text: str, row: int) -> tuple[np.ndarray, np.ndarray]:
        return hybrid_search(lexical, index, text, queries[i], row, DEPTH)

    return hybrid


def _benchmark(
    search: Search, queries: pd.DataFrame, ids: np.ndarray
) -> tuple[pd.DataFrame, np.ndarray]:
    """Warms up the index and times each search without result serialization."""
    source = pd.Index(ids).get_indexer(queries.query_id)
    if (source < 0).any():
        raise ValueError("Query id missing from catalog")
    for i in range(min(5, len(queries))):
        search(i, queries.overview.iat[i], source[i])

    results = []
    times = []
    for i, (qid, text) in enumerate(queries.itertuples(index=False, name=None)):
        start = time.perf_counter()
        rows, scores = search(i, text, source[i])
        times.append(time.perf_counter() - start)
        results.extend(
            (qid, doc_id, rank, score)
            for rank, (doc_id, score) in enumerate(
                zip(ids[rows], scores, strict=True), 1
            )
        )
    return pd.DataFrame(
        results, columns=["query_id", "id", "rank", "score"]
    ), np.array(times)


def run(
    method: str,
    data: pathlib.Path = dataset.DATA,
    output: pathlib.Path = OUTPUT,
    reports: pathlib.Path = dataset.REPORTS,
) -> dict[str, int | float | str]:
    """Runs one baseline over the complete query set.

    Args:
        method: One of the names in METHODS.
        data: Dataset directory.
        output: Directory for embeddings, indexes and rankings.
        reports: Destination for run statistics.

    Returns:
        Timing and memory statistics written to the JSON report.

    Raises:
        ValueError: The method is unknown or the input files do not match.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    manifest = dataset.check(data)
    output.mkdir(exist_ok=True, parents=True)
    reports.mkdir(exist_ok=True, parents=True)
    ids = pd.read_parquet(
        data / "catalog.parquet", columns=["id"]
    ).id.to_numpy()
    queries = pd.read_csv(data / "queries.csv", keep_default_na=False)

    start = time.perf_counter()
    catalog_hash = manifest["sha256"]["catalog.parquet"]
    search = _build_index(
        method, data, output, ids, queries.query_id, catalog_hash
    )
    build_time = time.perf_counter() - start
    ranking, times = _benchmark(search, queries, ids)
    ranking.to_parquet(output / f"{method}.parquet", index=False)
    if method == "numpy":
        ranking[ranking["rank"] <= 10].to_csv(
            output / "exact_top10.csv", index=False
        )

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    stats = {
        "method": method,
        "documents": len(ids),
        "queries": len(queries),
        "catalog_sha256": catalog_hash,
        "depth": DEPTH,
        "setup_seconds": build_time,
        "p50_ms": np.percentile(times, 50) * 1000,
        "p95_ms": np.percentile(times, 95) * 1000,
        "qps": len(queries) / times.sum(),
        "peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024,
        "platform": platform.platform(),
    }
    (reports / f"{method}.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8"
    )
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=METHODS)
    print(run(parser.parse_args().method))
