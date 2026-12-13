"""Checks embedding and ranking integrity after a complete baseline run."""

import json
import pathlib

import numpy as np
import pandas as pd

from samestory import dataset
from samestory import run


def _check_norms(matrix: np.ndarray) -> None:
    """Checks normalized embeddings in chunks to keep memory use bounded."""
    for start in range(0, len(matrix), 4096):
        norms = np.linalg.norm(matrix[start : start + 4096], axis=1)
        if not np.allclose(norms, 1, atol=1e-5):
            raise ValueError(f"Invalid L2 norm in rows starting at {start}")


def _check_ranking(
    method: str, frame: pd.DataFrame, ids: pd.Series, sources: pd.Series
) -> None:
    """Checks that ranks are consecutive and refer to valid candidate IDs."""
    groups = frame.groupby("query_id", sort=False)
    depth = min(run.DEPTH, len(ids) - 1)
    if (
        frame.query_id.eq(frame.id).any()
        or frame.duplicated(["query_id", "id"]).any()
        or not frame.id.isin(ids).all()
        or not frame.query_id.isin(sources).all()
        or not np.isfinite(frame.score).all()
        or not frame["rank"].eq(groups.cumcount() + 1).all()
        or frame["rank"].gt(depth).any()
    ):
        raise ValueError(f"Invalid ranking: {method}")
    if method != "bm25" and len(frame) != depth * len(sources):
        raise ValueError(f"Incomplete ranking: {method}")


def verify(
    data: pathlib.Path = dataset.DATA, output: pathlib.Path = run.OUTPUT
) -> dict:
    """Checks all four rankings and counts identical ordered exact top tens.

    Args:
        data: Directory containing the catalog, queries and manifest.
        output: Directory containing embeddings and rankings.

    Returns:
        Row counts and the number of queries with identical exact results.

    Raises:
        ValueError: The embeddings, rankings or reference file are invalid.
    """
    dataset.check(data)
    ids = pd.read_parquet(data / "catalog.parquet", columns=["id"]).id
    sources = pd.read_csv(data / "queries.csv", usecols=["query_id"]).query_id
    for matrix in run.load_vectors(data, output, ids, sources):
        _check_norms(matrix)

    rows = {}
    exact = {}
    for method in run.METHODS:
        frame = pd.read_parquet(output / f"{method}.parquet")
        _check_ranking(method, frame, ids, sources)
        rows[method] = len(frame)
        if method in ("numpy", "faiss"):
            top = frame[frame["rank"] <= 10]
            exact[method] = top.groupby("query_id").id.agg(tuple)
            if method == "numpy":
                reference = output / "exact_top10.csv"
                expected = top.to_csv(index=False)
                if reference.read_text(encoding="utf-8") != expected:
                    raise ValueError("Invalid NumPy reference file")

    identical = exact["numpy"].eq(exact["faiss"])
    return {"rows": rows, "same_top10_order": int(identical.sum())}


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
