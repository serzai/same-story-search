"""Fits a residual query projection using paired E5 features."""

import argparse
import json
import pathlib

import numpy as np

from samestory import batch
from samestory import compression
from samestory import neural

SPLIT = 1024


def fit(
    source: np.ndarray, target: np.ndarray, penalty: float
) -> tuple[np.ndarray, np.ndarray]:
    """Fits an affine map with ridge regularization towards the identity."""
    x = source - source.mean(0)
    y = target - target.mean(0)
    eye = np.eye(x.shape[1])
    delta = np.linalg.solve(x.T @ x + penalty * eye, x.T @ (y - x))
    weight = (eye + delta).astype(np.float32)
    return weight, target.mean(0) - source.mean(0) @ weight


def hits(docs: np.ndarray, queries: np.ndarray, rows: np.ndarray) -> int:
    """Counts known films in the exact top ten without popularity priors."""
    found = 0
    for start in range(0, len(rows), 64):
        part = slice(start, start + 64)
        scores = queries[part] @ docs.T
        top = np.argpartition(scores, -10, axis=1)[:, -10:]
        found += np.any(top == rows[part, None], axis=1).sum()
    return int(found)


def train(path: pathlib.Path, output: pathlib.Path = neural.RU_ADAPTER) -> None:
    """Selects the target and penalty on dev before one held-out test."""
    pca = compression.PCAProjector.load(batch.PCA)
    ids = np.load("outputs/ids.npy")
    docs = np.load(batch.COMPRESSED / "pca_256_fp32.npy", mmap_mode="r")
    with np.load(path, allow_pickle=False) as pairs:
        rows = np.searchsorted(ids, pairs["ids"])
        if (
            len(np.unique(rows)) != len(rows)
            or len(rows) <= 2 * SPLIT
            or (rows >= len(ids)).any()
            or not np.array_equal(ids[rows], pairs["ids"])
            or np.isin(ids[rows], np.load("outputs/query_ids.npy")).any()
        ):
            raise ValueError("Invalid training split")
        query = pca.transform(pairs["ru"], 256)
        targets = {
            "english": pca.transform(pairs["en"], 256),
            "passage": docs[rows],
        }
    train_end = len(rows) - 2 * SPLIT
    dev = slice(train_end, -SPLIT)
    test = slice(-SPLIT, None)
    trials = []
    for name, target in targets.items():
        for penalty in (1, 4, 16, 64, 256):
            weight, bias = fit(query[:train_end], target[:train_end], penalty)
            projected = compression.l2_normalize(query[dev] @ weight + bias)
            score = hits(docs, projected, rows[dev])
            trials.append(dict(target=name, penalty=penalty, hits=score))
            print(trials[-1], flush=True)
    best = max(trials, key=lambda trial: trial["hits"])
    target = targets[best["target"]]
    weight, bias = fit(query[:-SPLIT], target[:-SPLIT], best["penalty"])
    prediction = compression.l2_normalize(query[test] @ weight + bias)
    report = {
        "fit_before_dev": train_end,
        "fit_final": len(rows) - SPLIT,
        "dev_size": SPLIT,
        "test_size": SPLIT,
        "dev": trials,
        "selected": best,
        "raw_hits": hits(docs, query[test], rows[test]),
        "adapted_hits": hits(docs, prediction, rows[test]),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, weight=weight, bias=bias)
    result = pathlib.Path("reports/alignment.json")
    result.write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=pathlib.Path)
    parser.add_argument(
        "--output", type=pathlib.Path, default=neural.RU_ADAPTER
    )
    args = parser.parse_args()
    train(args.features, args.output)
