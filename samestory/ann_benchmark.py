"""Builds and times the iteration 2 indexes in isolated CPU processes."""

import argparse
import dataclasses
import json
import os
import pathlib
import resource
import subprocess
import sys
import time

import faiss
import numpy as np

from samestory import ann
from samestory import retrieval

OUTPUT = ann.DIRECTORY
COMPRESSED = pathlib.Path("outputs/iteration1/compressed")
PROBES = (1, 4, 8, 16, 32, 64, 128)
CELLS = 512


@dataclasses.dataclass(frozen=True)
class Setting:
    """One search setting. Index builds are shared across search parameters.

    Attributes:
        kind: Algorithm family.
        dim: Vector space, 256 for PCA or 768 for the original E5.
        m: PQ subquantizers or HNSW maximum upper layer connections.
        value: IVF nprobe or HNSW efSearch.
        shortlist: Exact rerank depth; zero keeps the native scores.
    """

    kind: str
    dim: int = 256
    m: int = 0
    value: int = 0
    shortlist: int = 0

    @property
    def key(self) -> str:
        """Shared construction key for one trained index."""
        key = f"{self.kind}_{self.dim}"
        if self.kind in ("manual", "ivf", "pq", "ivfsq8"):
            key += f"_{CELLS}"
        if self.m:
            key += f"_m{self.m}"
        return key

    @property
    def name(self) -> str:
        """File stem including all query-time settings."""
        if self.kind == "numpy":
            return "exact"
        suffix = f"_{self.value}" if self.value else ""
        if self.shortlist:
            suffix += f"_r{self.shortlist}"
        return self.key + suffix


SELECTED = Setting("ivf", value=64)


def configurations() -> list[Setting]:
    """Returns the fixed search grid in execution order."""
    grid = [Setting("numpy"), Setting("flat")]
    for kind in ("ivf", "manual"):
        grid.extend(Setting(kind, value=n) for n in PROBES)
    for m in (16, 32):
        for n in (8, 32, 64):
            for depth in (0, 100, 300):
                grid.append(Setting("pq", m=m, value=n, shortlist=depth))
    for m in (16, 32):
        for ef in (16, 32, 64, 128):
            grid.append(Setting("hnsw", m=m, value=ef))
    grid.append(Setting("sq8"))
    for kind in ("ivf", "ivfsq8"):
        grid.extend(Setting(kind, dim=768, value=n) for n in (16, 64, 128))
    # Isolate PQ error by visiting every cell with the larger codebook.
    grid.append(Setting("pq", m=32, value=CELLS))
    return grid


def _matrix(dim: int, queries: bool = False) -> np.memmap:
    if dim == 256:
        name = "queries_256_fp32.npy" if queries else "pca_256_fp32.npy"
        return np.load(COMPRESSED / name, mmap_mode="r")
    name = "queries" if queries else "vectors"
    return np.load(f"outputs/{name}.npy", mmap_mode="r")


def _centers(vectors: np.memmap) -> tuple[np.ndarray, float]:
    path = OUTPUT / f"centers_{vectors.shape[1]}_{CELLS}.npy"
    timing = path.with_suffix(".json")
    source = pathlib.Path(vectors.filename)
    if (
        path.exists()
        and timing.exists()
        and (path.stat().st_mtime_ns > source.stat().st_mtime_ns)
    ):
        return np.load(path), json.loads(timing.read_text())["coarse_seconds"]
    start = time.perf_counter()
    centers = ann.train_centers(vectors, CELLS)
    elapsed = time.perf_counter() - start
    np.save(path, centers)
    timing.write_text(json.dumps({"coarse_seconds": elapsed}))
    return centers, elapsed


def _native(vectors: np.ndarray, setting: Setting) -> faiss.Index:
    dim = setting.dim
    if setting.kind == "hnsw":
        index = faiss.IndexHNSWFlat(dim, setting.m, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = 48
        index.hnsw.rng = faiss.RandomGenerator(ann.SEED)
    elif setting.kind == "sq8":
        index = faiss.IndexScalarQuantizer(
            dim, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT
        )
        index.train(vectors)
    else:
        index = faiss.IndexFlatIP(dim)
    index.add(vectors)
    return index


def _build(setting: Setting) -> None:
    vectors = _matrix(setting.dim)
    coarse = 0.0
    if setting.kind in ("manual", "ivf", "pq", "ivfsq8"):
        centers, coarse = _centers(vectors)
        start = time.perf_counter()
        if setting.kind == "manual":
            index = ann.IVFFlat.build(vectors, centers)
        else:
            index = ann.faiss_ivf(
                vectors, centers, m=setting.m, scalar=setting.kind == "ivfsq8"
            )
    else:
        start = time.perf_counter()
        index = _native(vectors, setting)
    elapsed = coarse + time.perf_counter() - start
    if setting.kind == "manual":
        index.save(OUTPUT / f"{setting.key}.npz")
    else:
        ann.save_index(index, OUTPUT / f"{setting.key}.faiss")
    meta = {"build_seconds": elapsed, "coarse_seconds": coarse}
    (OUTPUT / f"{setting.key}.build.json").write_text(json.dumps(meta))
    print(setting.key, "built", round(elapsed, 2), flush=True)


def _index(setting: Setting):
    if setting.kind == "numpy":
        path = COMPRESSED / "pca_256_fp32.npy"
        return retrieval.NumpyIndex(_matrix(setting.dim)), path.stat().st_size
    if setting.kind == "manual":
        path = OUTPUT / f"{setting.key}.npz"
        index = ann.IVFFlat.load(path)
        index.nprobe = setting.value
        return index, path.stat().st_size
    path = OUTPUT / f"{setting.key}.faiss"
    backend = ann.load_index(path)
    if setting.kind == "hnsw":
        backend.index.hnsw.efSearch = setting.value
    elif setting.value:
        backend.index.nprobe = setting.value
    if setting.shortlist:
        backend.vectors = _matrix(setting.dim)
        backend.shortlist = setting.shortlist
    return backend, path.stat().st_size


def search_batch(
    index: ann.IVFFlat | ann.FaissSearch | retrieval.NumpyIndex,
    queries: np.ndarray,
    sources: np.ndarray,
    depth: int = 100,
    *,
    allow_partial: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Times each query and records ranked row indices, scores and seconds."""
    rows = np.full((len(queries), depth), -1, dtype=np.int32)
    scores = np.full_like(rows, -np.inf, dtype=np.float32)
    times = np.empty(len(queries))
    for i, vector in enumerate(queries):
        start = time.perf_counter()
        found, values = index.search(vector, depth, sources[i])
        times[i] = time.perf_counter() - start
        if (len(found) != depth and not allow_partial) or sources[i] in found:
            raise ValueError(f"Invalid ANN output for query {i}")
        rows[i, : len(found)] = found
        scores[i, : len(found)] = values
    return rows, scores, times


def _scanned(index, queries: np.ndarray, count: int) -> float:
    if isinstance(index, ann.IVFFlat):
        sizes = np.diff(index.offsets)
        totals = [
            sizes[retrieval.top(index.centers @ vector, index.nprobe)].sum()
            for vector in queries
        ]
        return float(np.mean(totals))
    if isinstance(index, ann.FaissSearch):
        if hasattr(index.index, "nprobe"):
            return faiss.cvar.indexIVF_stats.ndis / len(queries)
        if hasattr(index.index, "hnsw"):
            return faiss.cvar.hnsw_stats.ndis / len(queries)
    return float(count)


def _run(setting: Setting, *, serve: bool = False) -> None:
    index, index_bytes = _index(setting)
    ids = np.load("outputs/ids.npy")
    query_ids = np.load("outputs/query_ids.npy")
    queries = _matrix(setting.dim, queries=True)
    sources = np.searchsorted(ids, query_ids)
    if np.any(sources == len(ids)) or not np.array_equal(
        ids[sources], query_ids
    ):
        raise ValueError("Source movie IDs are missing or out of order")
    depth = 200 if serve else 100
    # A single IVF cell can contain fewer than 100 films. Keep nprobe fixed.
    partial = not serve and setting.kind in ("manual", "ivf", "ivfsq8", "pq")
    search_batch(index, queries[:5], sources[:5], depth, allow_partial=partial)
    faiss.cvar.indexIVF_stats.reset()
    faiss.cvar.hnsw_stats.reset()
    rows, scores, times = search_batch(
        index, queries, sources, depth, allow_partial=partial
    )
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    scanned = _scanned(index, queries, len(ids))
    name = setting.name
    if serve:
        name = "top200"
        ann.save_index(index.index)
    np.savez(
        OUTPUT / f"{name}.npz",
        rows=rows,
        scores=scores,
        query_ids=query_ids,
        seconds=times,
    )
    build = 0.0
    if setting.kind != "numpy":
        path = OUTPUT / f"{setting.key}.build.json"
        build = json.loads(path.read_text())["build_seconds"]
    stats = {
        "name": name,
        **dataclasses.asdict(setting),
        "index_build_seconds": build,
        "index_bytes": index_bytes,
        "rerank_vector_bytes": _matrix(setting.dim).nbytes
        if setting.shortlist
        else 0,
        "peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024,
        "p50_ms": np.percentile(times, 50) * 1000,
        "p95_ms": np.percentile(times, 95) * 1000,
        "qps": len(queries) / times.sum(),
        "scanned": scanned,
        "fraction_scanned": scanned / len(ids),
        "short_lists": int((rows[:, -1] < 0).sum()),
    }
    (OUTPUT / f"{name}.json").write_text(json.dumps(stats, indent=2))
    print(name, "p50", round(stats["p50_ms"], 3), "ms", flush=True)


def _worker(action: str, name: str) -> None:
    env = os.environ.copy()
    for prefix in ("OMP", "OPENBLAS", "MKL", "NUMEXPR"):
        env[prefix + "_NUM_THREADS"] = "1"
    env["VECLIB_MAXIMUM_THREADS"] = "1"
    subprocess.run(
        [sys.executable, "-m", "samestory.ann_benchmark", action, name],
        env=env,
        check=True,
    )


def main() -> None:
    """Runs the complete grid, or a single build or search subprocess."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("all", "build", "run", "serve"))
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    faiss.omp_set_num_threads(1)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    grid = {s.name: s for s in configurations()}
    if args.action == "serve":
        if args.names and args.names != [SELECTED.name]:
            parser.error(f"Service index is fixed to {SELECTED.name}")
        _run(SELECTED, serve=True)
        return
    for name in args.names:
        if name not in grid:
            parser.error(f"Unknown configuration {name}")
    if args.action in ("build", "run"):
        if len(args.names) != 1:
            parser.error("Choose exactly one configuration")
        setting = grid[args.names[0]]
        if args.action == "run":
            _run(setting)
        elif setting.kind != "numpy":
            _build(setting)
        return
    built = set()
    for name in args.names or grid:
        setting = grid[name]
        if setting.kind != "numpy" and setting.key not in built:
            _worker("build", name)
            built.add(setting.key)
        _worker("run", name)
    if not args.names:
        _worker("serve", SELECTED.name)
        subprocess.run(
            [sys.executable, "-m", "samestory.ann_report"], check=True
        )


if __name__ == "__main__":
    main()
