"""Rebuilds only the iteration 0 and 1 artifacts needed for the final run."""

import argparse
import pathlib

import numpy as np
import pandas as pd

from samestory import batch
from samestory import compression
from samestory import dataset
from samestory import neural
from samestory import retrieval
from samestory import run


def prepare() -> None:
    """Checks the public snapshot and materializes missing local inputs."""
    manifest = dataset.check(dataset.DATA)
    catalog = dataset.DATA / "catalog.parquet"
    if not (run.OUTPUT / "bm25.npz").is_file():
        overviews = pd.read_parquet(catalog, columns=["overview"]).overview
        lexical = retrieval.BM25.build(overviews)
        lexical.save(
            run.OUTPUT / "bm25.npz", manifest["sha256"]["catalog.parquet"]
        )
        del lexical, overviews

    ids = pd.read_parquet(catalog, columns=["id"]).id
    qids = batch.questions(False).query_id
    docs, queries = run.load_vectors(dataset.DATA, run.OUTPUT, ids, qids)
    batch.PCA.parent.mkdir(exist_ok=True, parents=True)
    batch.COMPRESSED.mkdir(exist_ok=True, parents=True)
    if not batch.PCA.exists():
        pca = compression.PCAProjector.fit(docs, 384)
        pca.save(batch.PCA)
    else:
        pca = compression.PCAProjector.load(batch.PCA)
    for name, vectors in [("pca", docs), ("queries", queries)]:
        path = batch.COMPRESSED / f"{name}_256_fp32.npy"
        if not path.exists():
            np.save(path, pca.transform(vectors, 256))
        matrix = np.load(path, mmap_mode="r")
        if matrix.shape != (len(vectors), 256) or matrix.dtype != np.float32:
            raise ValueError(f"Invalid compressed matrix: {path}")


def main() -> None:
    """Runs each heavy dependency in its own interpreter via reproduce2.sh."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-scores", type=pathlib.Path)
    parser.add_argument(
        "stage", choices=("prepare", "exact", "export", "auto", "blind")
    )
    args = parser.parse_args()
    stage = args.stage
    if args.gpu_scores and stage != "auto":
        parser.error("--gpu-scores requires auto")
    if stage == "prepare":
        prepare()
    elif stage == "exact":
        if not (run.OUTPUT / "numpy.parquet").exists():
            run.run("numpy", reports=neural.ROOT / "baseline")
    elif stage == "export":
        if not (neural.MODELS / "e5_int8.onnx").exists():
            from samestory import iteration1

            print(iteration1._prepare_onnx_models())
    else:
        blind = stage == "blind"
        batch.lexical(blind)
        if blind:
            batch.blind_dense()
        batch.shortlist(blind)
        if not args.gpu_scores:
            batch.score_pairs(blind, threads=2 if blind else 3)
        batch.finalize(blind, args.gpu_scores)


if __name__ == "__main__":
    main()
