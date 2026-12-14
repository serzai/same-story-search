"""Builds comparable rankings for catalog queries and the blind pool."""

from collections.abc import Iterator
import pathlib
import time

import numpy as np
import pandas as pd

from samestory import ann
from samestory import cascade
from samestory import compression
from samestory import dataset
from samestory import neural
from samestory import retrieval
from samestory import run

PCA = run.OUTPUT / "iteration1/artifacts/pca_384.npz"
COMPRESSED = run.OUTPUT / "iteration1/compressed"
AUTO = neural.ROOT / "auto"
BLIND = neural.ROOT / "judging"
QUERIES = pathlib.Path("queries/iteration2.csv")


def questions(blind: bool) -> pd.DataFrame:
    """Returns query texts, English lexical texts and optional movie IDs."""
    if blind:
        return pd.read_csv(QUERIES, dtype={"source_id": "Int64"})
    frame = pd.read_csv(dataset.DATA / "queries.csv", keep_default_na=False)
    return frame.assign(
        source_id=frame.query_id,
        text=frame.overview,
        lexical_text=frame.overview,
    )


def source_rows(queries: pd.DataFrame, ids: np.ndarray) -> np.ndarray:
    """Maps source IDs to rows, reserving -1 for standalone text."""
    rows = pd.Index(ids).get_indexer(queries.source_id.fillna(-1))
    if ((rows < 0) & queries.source_id.notna()).any():
        raise ValueError("Unknown source movie ID")
    return rows


def exact_batch(
    documents: np.ndarray,
    queries: np.ndarray,
    sources: np.ndarray,
    depth: int = 10,
    chunk: int = 8192,
) -> retrieval.SearchResult:
    """Streams the catalog once for a small batch of evaluation queries."""
    available = len(documents) - int(np.any(sources >= 0))
    if not 0 < depth <= available:
        raise ValueError("Invalid depth after excluding source movies")
    rows = np.empty((len(queries), 0), dtype=np.int64)
    values = np.empty((len(queries), 0), dtype=np.float32)
    for start in range(0, len(documents), chunk):
        block = documents[start : start + chunk]
        scores = queries @ block.T
        positions = np.arange(start, start + len(block))
        scores[positions == sources[:, None]] = -np.inf
        merged = np.concatenate([values, scores], axis=1)
        candidates = np.concatenate(
            [rows, np.broadcast_to(positions, scores.shape)], axis=1
        )
        best = np.stack([retrieval.top(line, depth) for line in merged])
        rows = np.take_along_axis(candidates, best, axis=1)
        values = np.take_along_axis(merged, best, axis=1)
    return rows, values


def write_ranking(
    folder: pathlib.Path,
    name: str,
    qids: np.ndarray,
    ids: np.ndarray,
    rows: np.ndarray,
    scores: np.ndarray,
) -> None:
    """Writes only real hits, using external TMDB IDs and one-based ranks."""
    folder.mkdir(exist_ok=True, parents=True)
    query, rank = np.nonzero(rows >= 0)
    frame = pd.DataFrame(
        {
            "query_id": qids[query],
            "id": ids[rows[query, rank]],
            "rank": rank + 1,
            "score": scores[query, rank],
        }
    )
    frame.to_parquet(folder / f"{name}.parquet", index=False)


def read_ranking(
    path: pathlib.Path, qids: np.ndarray
) -> retrieval.SearchResult:
    """Rejects an ANN cache with a different query order."""
    with np.load(path) as result:
        if not np.array_equal(result["query_ids"], qids):
            raise ValueError(f"Different query order in {path}")
        return result["rows"], result["scores"]


def lexical(blind: bool) -> None:
    """Caches up to 200 BM25 hits per query, using -1 for absent hits."""
    folder = BLIND if blind else AUTO
    folder.mkdir(parents=True, exist_ok=True)
    ids = np.load(run.OUTPUT / "ids.npy")
    queries = questions(blind)
    sources = source_rows(queries, ids)
    manifest = dataset.check(dataset.DATA)
    index = retrieval.BM25.load(
        run.OUTPUT / "bm25.npz", manifest["sha256"]["catalog.parquet"]
    )
    shape = (len(queries), cascade.CANDIDATES)
    rows = np.full(shape, -1, dtype=np.int32)
    scores = np.zeros(shape, dtype=np.float32)
    for i, text in enumerate(queries.lexical_text):
        source = int(sources[i]) if sources[i] >= 0 else None
        hits, values = index.search(text, cascade.CANDIDATES, source)
        rows[i, : len(hits)] = hits
        scores[i, : len(hits)] = values
    np.savez(
        folder / "bm25.npz",
        rows=rows,
        scores=scores,
        query_ids=queries.query_id,
    )


def blind_dense() -> None:
    """Encodes the independent prompts and retrieves exact and ANN rankings."""
    BLIND.mkdir(parents=True, exist_ok=True)
    queries = questions(True)
    ids = np.load(run.OUTPUT / "ids.npy")
    sources = source_rows(queries, ids)
    encoder = neural.QueryEncoder()
    vectors = np.stack([encoder(text) for text in queries.text])
    del encoder
    pca = compression.PCAProjector.load(PCA)
    projected = pca.transform(vectors, 256)
    for name, path, matrix in [
        ("numpy", run.OUTPUT / "vectors.npy", vectors),
        ("compressed", COMPRESSED / "pca_256_fp32.npy", projected),
    ]:
        docs = np.load(path, mmap_mode="r")
        rows, values = exact_batch(docs, matrix, sources)
        write_ranking(
            BLIND / "rankings",
            name,
            queries.query_id.to_numpy(),
            ids,
            rows,
            values,
        )
        del docs

    index = ann.load_index()
    results = [
        index.search(vector, cascade.CANDIDATES, int(row) if row >= 0 else None)
        for vector, row in zip(projected, sources, strict=True)
    ]
    np.savez(
        BLIND / "ann.npz",
        query_ids=queries.query_id,
        rows=np.stack([r for r, _ in results]),
        scores=np.stack([v for _, v in results]),
    )


def shortlist(blind: bool) -> None:
    """Fuses and exports the evaluation shortlist without hidden tags."""
    folder = BLIND if blind else AUTO
    queries = questions(blind)
    qids = queries.query_id.to_numpy()
    ids = np.load(run.OUTPUT / "ids.npy")
    path = folder / "ann.npz" if blind else ann.DIRECTORY / "top200.npz"
    neighbors, scores = read_ranking(path, qids)
    words, lexical_scores = read_ranking(folder / "bm25.npz", qids)
    ranking_dir = folder / "rankings"
    write_ranking(ranking_dir, "ann", qids, ids, neighbors, scores)
    write_ranking(ranking_dir, "bm25", qids, ids, words, lexical_scores)
    if not blind:
        exact, values = read_ranking(ann.DIRECTORY / "exact.npz", qids)
        write_ranking(ranking_dir, "compressed", qids, ids, exact, values)
    fused = [
        cascade.fuse(hits[hits >= 0], dense)
        for hits, dense in zip(words, neighbors, strict=True)
    ]
    rows = np.stack([r for r, _ in fused])
    scores = np.stack([v for _, v in fused])
    source = source_rows(queries, ids)
    if np.any(source[:, None] == rows):
        raise ValueError("Source movie leaked into the shortlist")
    write_ranking(ranking_dir, "rrf", qids, ids, rows, scores)
    np.savez(
        folder / "shortlist.npz",
        query_ids=qids,
        rows=rows[:, : cascade.PAIRS],
        scores=scores[:, : cascade.PAIRS],
    )


def score_pairs(blind: bool, threads: int = 1) -> None:
    """Scores only 30 pairs per query and caches logits for all ablations."""
    folder = BLIND if blind else AUTO
    queries = questions(blind)
    qids = queries.query_id.to_numpy()
    rows, _ = read_ranking(folder / "shortlist.npz", qids)
    frame = pd.read_parquet(
        dataset.DATA / "catalog.parquet",
        columns=["overview"],
        dtype_backend="pyarrow",
        use_threads=False,
    )
    model = neural.Reranker(threads)
    logits = np.empty(rows.shape, dtype=np.float32)
    times = np.empty(len(rows))
    for i, text in enumerate(queries.text):
        docs = frame.overview.iloc[rows[i]].tolist()
        start = time.perf_counter()
        if blind:
            logits[i] = model(text, docs)
        else:
            # Group long catalog pairs by length to limit padding on 8 GB.
            order = np.argsort([len(d) for d in docs], kind="stable")
            for part in np.array_split(order, 5):
                logits[i, part] = model(text, [docs[j] for j in part])
        times[i] = time.perf_counter() - start
        if i % 25 == 0:
            elapsed = times[: i + 1].sum()
            print(f"Reranked {i + 1}/{len(rows)} in {elapsed:.1f}s", flush=True)
    if not np.isfinite(logits).all():
        raise ValueError("Non-finite reranker scores")
    np.savez(
        folder / "logits.npz",
        rows=rows,
        query_ids=qids,
        scores=logits,
        seconds=times,
        threads=threads,
    )


def variants(
    rows: np.ndarray,
    lexical: np.ndarray,
    logits: np.ndarray,
    sources: np.ndarray,
    genres: np.ndarray,
) -> Iterator[tuple[str, retrieval.SearchResult]]:
    """Reuses identical candidates for all treatments and ablations."""
    overlap = [
        cascade.overlaps(genres[s] if s >= 0 else "", genres[hits])
        for s, hits in zip(sources, rows, strict=True)
    ]
    for penalty in (*cascade.PENALTIES, None):
        scores = logits
        if penalty is None:
            name, penalty, scores = "no_rerank", cascade.PENALTY, lexical
        elif penalty == cascade.PENALTY:
            name = "final"
        elif penalty == 0:
            name = "no_penalty"
        else:
            name = f"lambda_{penalty:g}"
        ranked = [
            cascade.rerank(hits, values, distance, penalty)
            for hits, values, distance in zip(
                rows, scores, overlap, strict=True
            )
        ]
        yield (
            name,
            (
                np.stack([r for r, _ in ranked]),
                np.stack([v for _, v in ranked]),
            ),
        )


def finalize(blind: bool, path: pathlib.Path | None = None) -> None:
    """Exports ranked ablations, checking alignment with the scored pairs."""
    folder = BLIND if blind else AUTO
    queries = questions(blind)
    qids = queries.query_id.to_numpy()
    ids = np.load(run.OUTPUT / "ids.npy")
    sources = source_rows(queries, ids)
    genres = (
        pd.read_parquet(dataset.DATA / "catalog.parquet", columns=["genres"])
        .genres.fillna("")
        .to_numpy()
    )
    rows, scores = read_ranking(folder / "shortlist.npz", qids)
    scored, logits = read_ranking(path or folder / "logits.npz", qids)
    if (
        not np.array_equal(rows, scored)
        or logits.shape != rows.shape
        or not np.isfinite(logits).all()
    ):
        raise ValueError("Reranker scores do not match the shortlist")
    for name, result in variants(rows, scores, logits, sources, genres):
        if not blind or not name.startswith("lambda"):
            write_ranking(folder / "rankings", name, qids, ids, *result)
