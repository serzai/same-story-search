"""CLI runner for Iteration 1: baseline eval, analysis, compression, ONNX.

All heavy benchmarks execute in isolated subprocesses with pinned thread counts
so peak RSS and latency measurements are uncontaminated across configurations.
"""

import argparse
import json
import os
import pathlib
import platform
import resource
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from samestory import analysis
from samestory import compression
from samestory import dataset
from samestory import encode
from samestory import metrics
from samestory import quantization
from samestory import retrieval
from samestory import run

ITER1_OUT = pathlib.Path("outputs/iteration1")
PLOTS_DIR = pathlib.Path("reports/plots")
SEED = 20260605
EVAL_K = 10


def _peak_rss_bytes() -> int:
    """Returns process peak resident set size in bytes."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def _cpu_info() -> dict[str, object]:
    """Collects reproducible hardware and library version metadata."""
    brand = platform.processor()
    if sys.platform == "darwin":
        proc = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            brand = proc.stdout.strip()
    return {
        "platform": platform.platform(),
        "cpu": brand,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"),
    }


def _child_env(threads: int = 1) -> dict[str, str]:
    """Builds a single/fixed-thread environment for isolated benchmark runs."""
    env = os.environ.copy()
    val = str(threads)
    env["OMP_NUM_THREADS"] = val
    env["OPENBLAS_NUM_THREADS"] = val
    env["VECLIB_MAXIMUM_THREADS"] = val
    env["MKL_NUM_THREADS"] = val
    return env


def _load_catalog_and_queries(
    data: pathlib.Path,
) -> tuple[np.ndarray, pd.DataFrame, dict[int, dict[int, int]]]:
    """Loads catalog IDs, queries DataFrame, and positive qrels dictionary."""
    dataset.check(data)
    ids = pd.read_parquet(
        data / "catalog.parquet", columns=["id"]
    ).id.to_numpy()
    queries = pd.read_csv(data / "queries.csv", keep_default_na=False)
    qrels = metrics.load_qrels(data / "qrels.csv")
    return ids, queries, qrels


def _reference_top10(output: pathlib.Path) -> dict[int, list[int]]:
    """Loads exact B1 top-10 neighbor lists keyed by query_id."""
    exact_path = output / "exact_top10.csv"
    if not exact_path.exists():
        raise FileNotFoundError(
            f"Missing {exact_path}. Run 'iteration1 baseline' first."
        )
    frame = pd.read_csv(exact_path)
    return metrics.rankings_from_frame(frame)


def _search_all_queries(
    index,
    query_vectors: np.ndarray,
    ids: np.ndarray,
    query_ids: np.ndarray,
    *,
    depth: int = run.DEPTH,
    warmup: int = 5,
) -> tuple[dict[int, list[int]], np.ndarray]:
    """Warms up index and times sequential search across all queries."""
    source = pd.Index(ids).get_indexer(query_ids)
    if (source < 0).any():
        raise ValueError("Query ID missing from catalog")
    for i in range(min(warmup, len(query_ids))):
        index.search(query_vectors[i], depth, int(source[i]))

    rankings: dict[int, list[int]] = {}
    times = np.empty(len(query_ids), dtype=np.float64)
    for i, qid in enumerate(query_ids):
        start = time.perf_counter()
        rows, _ = index.search(query_vectors[i], depth, int(source[i]))
        times[i] = time.perf_counter() - start
        rankings[int(qid)] = [int(doc_id) for doc_id in ids[rows]]
    return rankings, times


def run_baseline(
    data: pathlib.Path = dataset.DATA,
    output: pathlib.Path = run.OUTPUT,
    reports: pathlib.Path = dataset.REPORTS,
) -> dict[str, object]:
    """Reproduces missing B0-B3 rankings and evaluates them with hand metrics.

    Writes any newly reproduced B0-B3 timing JSONs to a temporary directory so
    Iteration 0 baseline reports in reports/*.json remain untouched.
    """
    ids, queries, qrels = _load_catalog_and_queries(data)
    tmp_reports = ITER1_OUT / "iter0_repro_reports"
    tmp_reports.mkdir(parents=True, exist_ok=True)
    per_q_dir = ITER1_OUT / "per_query"
    per_q_dir.mkdir(parents=True, exist_ok=True)

    for method in run.METHODS:
        if not (output / f"{method}.parquet").exists() or (
            method == "numpy" and not (output / "exact_top10.csv").exists()
        ):
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    (
                        "import pathlib; from samestory import run; "
                        f"run.run({method!r}, "
                        f"reports=pathlib.Path({str(tmp_reports)!r}))"
                    ),
                ],
                env=_child_env(1),
                check=True,
            )

    ref_top10 = _reference_top10(output)
    query_ids = queries["query_id"].to_numpy()
    per_query_tables: dict[str, pd.DataFrame] = {}
    summary_rows: dict[str, dict[str, float]] = {}

    for method in run.METHODS:
        frame = pd.read_parquet(output / f"{method}.parquet")
        rankings = metrics.rankings_from_frame(frame)
        pq = metrics.evaluate_queries(
            rankings, qrels, query_ids, k=EVAL_K, reference=ref_top10
        )
        pq.to_csv(per_q_dir / f"baseline_{method}.csv", index=False)
        per_query_tables[method] = pq
        summary_rows[method] = metrics.summarize_metrics(pq)

    tests_vs_bm25 = {}
    pvals = []
    keys = ["numpy", "faiss", "rrf"]
    for method in keys:
        res = metrics.wilcoxon_test(
            per_query_tables[method]["ndcg@10"],
            per_query_tables["bm25"]["ndcg@10"],
            seed=SEED,
        )
        tests_vs_bm25[method] = res
        pvals.append(res["p_value"])
    for method, adj in zip(keys, metrics.holm_bonferroni(pvals), strict=True):
        tests_vs_bm25[method]["p_value_holm"] = adj

    rrf_vs_numpy = metrics.wilcoxon_test(
        per_query_tables["rrf"]["ndcg@10"],
        per_query_tables["numpy"]["ndcg@10"],
        seed=SEED,
    )

    payload = {
        "seed": SEED,
        "k": EVAL_K,
        "n_queries": len(query_ids),
        "metrics": summary_rows,
        "wilcoxon_ndcg10_vs_bm25": tests_vs_bm25,
        "wilcoxon_ndcg10_rrf_vs_numpy": rrf_vs_numpy,
    }
    (reports / "baseline_metrics.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    return payload


def run_analysis(
    data: pathlib.Path = dataset.DATA,
    output: pathlib.Path = run.OUTPUT,
    reports: pathlib.Path = dataset.REPORTS,
) -> dict[str, object]:
    """Runs Experiment 1: vector space geometry, PCA spectrum, and UMAP."""
    ITER1_OUT.mkdir(parents=True, exist_ok=True)
    ids, queries, _ = _load_catalog_and_queries(data)
    vectors, q_vectors = run.load_vectors(data, output, ids, queries.query_id)
    qrels_frame = pd.read_csv(data / "qrels.csv")

    exact_df = pd.read_csv(output / "exact_top10.csv")
    exact_df = exact_df.sort_values(["query_id", "rank"], kind="stable")
    nn_scores = exact_df["score"].to_numpy(dtype=np.float32).reshape(-1, 10)

    t0 = time.perf_counter()
    norm_stats = analysis.norm_and_coordinate_stats(vectors, seed=SEED)
    cos_stats, raw_cos = analysis.cosine_distributions(
        vectors,
        q_vectors,
        ids,
        queries["query_id"].to_numpy(),
        qrels_frame,
        nn_scores,
        seed=SEED,
    )
    np.savez(ITER1_OUT / "cosines.npz", **raw_cos)

    pca_spec = analysis.full_corpus_pca_spectrum(vectors)
    umap_df, umap_meta = analysis.compute_umap_sample(
        vectors, data / "catalog.parquet", sample_size=10_000, seed=SEED
    )
    umap_df.to_parquet(ITER1_OUT / "umap_sample.parquet", index=False)

    payload = {
        "seed": SEED,
        "elapsed_seconds": time.perf_counter() - t0,
        "hardware": _cpu_info(),
        "norms_and_coordinates": norm_stats,
        "cosines": cos_stats,
        "pca_spectrum": {
            k: v
            for k, v in pca_spec.items()
            if k not in ("explained_variance_ratio", "cumulative_variance")
        },
        "umap": umap_meta,
    }
    np.savez(
        ITER1_OUT / "pca_spectrum.npz",
        explained_variance_ratio=np.asarray(
            pca_spec["explained_variance_ratio"], dtype=np.float64
        ),
        cumulative_variance=np.asarray(
            pca_spec["cumulative_variance"], dtype=np.float64
        ),
    )
    (reports / "analysis.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    return payload


def _prepare_compression_artifacts(
    data: pathlib.Path, output: pathlib.Path
) -> dict[str, float]:
    """Fits and saves shared PCA and SQ8 transforms on documents only."""
    art_dir = ITER1_OUT / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    ids, queries, _ = _load_catalog_and_queries(data)
    vectors, _ = run.load_vectors(data, output, ids, queries.query_id)

    timings: dict[str, float] = {}
    pca_path = art_dir / "pca_384.npz"
    if not pca_path.exists():
        t0 = time.perf_counter()
        pca = compression.PCAProjector.fit(vectors, max_dim=384)
        timings["pca_fit_s"] = time.perf_counter() - t0
        pca.save(pca_path)
    else:
        timings["pca_fit_s"] = 0.0

    sq8_768_path = art_dir / "sq8_768.npz"
    if not sq8_768_path.exists():
        t0 = time.perf_counter()
        sq8 = compression.ScalarQuantizer8.fit(vectors)
        timings["sq8_768_fit_s"] = time.perf_counter() - t0
        sq8.save(sq8_768_path)
    else:
        timings["sq8_768_fit_s"] = 0.0

    sq8_256_path = art_dir / "sq8_pca256.npz"
    if not sq8_256_path.exists():
        t0 = time.perf_counter()
        pca = compression.PCAProjector.load(pca_path)
        docs_256 = pca.transform(vectors, dim=256, dtype=np.float32)
        sq8_256 = compression.ScalarQuantizer8.fit(docs_256)
        timings["sq8_pca256_fit_s"] = time.perf_counter() - t0
        sq8_256.save(sq8_256_path)
    else:
        timings["sq8_pca256_fit_s"] = 0.0
    return timings


def _bench_one_compression(
    config_name: str,
    data: pathlib.Path = dataset.DATA,
    output: pathlib.Path = run.OUTPUT,
) -> dict[str, object]:
    """Benchmarks one vector compression config in an isolated process."""
    configs = {c["name"]: c for c in compression.compression_configs()}
    cfg = configs[config_name]
    art_dir = ITER1_OUT / "artifacts"
    per_q_dir = ITER1_OUT / "per_query"
    per_q_dir.mkdir(parents=True, exist_ok=True)
    comp_dir = ITER1_OUT / "compressed"
    comp_dir.mkdir(parents=True, exist_ok=True)

    ids, queries, qrels = _load_catalog_and_queries(data)
    query_ids = queries["query_id"].to_numpy()
    vectors, q_vectors = run.load_vectors(data, output, ids, query_ids)
    ref_top10 = _reference_top10(output)
    orig_bytes = int(vectors.shape[0] * vectors.shape[1] * 4)

    t0 = time.perf_counter()
    method = str(cfg["method"])
    dim = int(cfg["dim"])
    precision = str(cfg["precision"])
    vec_file = comp_dir / f"{config_name}.npy"

    if method == "original" and precision == "fp32":
        doc_mat = vectors
        q_mat = np.asarray(q_vectors, dtype=np.float32)
        index = retrieval.NumpyIndex(doc_mat)
        disk_bytes = (output / "vectors.npy").stat().st_size
        transform_s = 0.0
    elif method == "original" and precision == "fp16":
        doc_mat = compression.convert_to_fp16(vectors)
        q_mat = np.asarray(q_vectors, dtype=np.float32)
        transform_s = time.perf_counter() - t0
        np.save(vec_file, doc_mat)
        disk_bytes = vec_file.stat().st_size
        index = compression.ChunkedFloat16Index(doc_mat)
    elif method == "pca":
        pca = compression.PCAProjector.load(art_dir / "pca_384.npz")
        out_dtype = np.float16 if precision == "fp16" else np.float32
        doc_mat = pca.transform(vectors, dim=dim, dtype=out_dtype)
        q_mat = pca.transform(q_vectors, dim=dim, dtype=np.float32)
        transform_s = time.perf_counter() - t0
        np.save(vec_file, doc_mat)
        disk_bytes = vec_file.stat().st_size
        index = (
            compression.ChunkedFloat16Index(doc_mat)
            if precision == "fp16"
            else retrieval.NumpyIndex(doc_mat)
        )
    elif method == "sq8":
        sq8 = compression.ScalarQuantizer8.load(art_dir / "sq8_768.npz")
        codes = sq8.encode(vectors)
        q_mat = np.asarray(q_vectors, dtype=np.float32)
        transform_s = time.perf_counter() - t0
        np.save(vec_file, codes)
        disk_bytes = (
            vec_file.stat().st_size + (art_dir / "sq8_768.npz").stat().st_size
        )
        index = compression.SQ8Index(codes, sq8)
    elif method == "pca_sq8":
        pca = compression.PCAProjector.load(art_dir / "pca_384.npz")
        sq8 = compression.ScalarQuantizer8.load(art_dir / "sq8_pca256.npz")
        docs_red = pca.transform(vectors, dim=dim, dtype=np.float32)
        codes = sq8.encode(docs_red)
        del docs_red
        q_mat = pca.transform(q_vectors, dim=dim, dtype=np.float32)
        transform_s = time.perf_counter() - t0
        np.save(vec_file, codes)
        disk_bytes = (
            vec_file.stat().st_size
            + (art_dir / "sq8_pca256.npz").stat().st_size
        )
        index = compression.SQ8Index(codes, sq8)
    else:
        raise ValueError(f"Unsupported compression config: {config_name}")

    if precision == "fp32":
        rankings, times = _search_all_queries(index, q_mat, ids, query_ids)
        timed_queries = len(query_ids)
    else:
        source = pd.Index(ids).get_indexer(query_ids)
        if (source < 0).any():
            raise ValueError("Query ID missing from catalog")
        # Time 100 sequential single queries for accurate on-the-fly latency,
        # then score all 1,000 queries in streamed blocks for exact metrics.
        timed_queries = min(100, len(query_ids))
        _, times = _search_all_queries(
            index,
            q_mat[:timed_queries],
            ids,
            query_ids[:timed_queries],
            depth=run.DEPTH,
            warmup=5,
        )
        batch_rows, _ = index.search_batch(
            q_mat, k=run.DEPTH, exclude_rows=source
        )
        rankings = {
            int(qid): [int(doc_id) for doc_id in ids[batch_rows[i]]]
            for i, qid in enumerate(query_ids)
        }
    per_q = metrics.evaluate_queries(
        rankings, qrels, query_ids, k=EVAL_K, reference=ref_top10
    )
    per_q.to_csv(per_q_dir / f"comp_{config_name}.csv", index=False)
    summary = metrics.summarize_metrics(per_q)

    bytes_per_vec = (
        4 if precision == "fp32" else (2 if precision == "fp16" else 1)
    )
    payload_bytes = int(vectors.shape[0] * dim * bytes_per_vec)

    result = {
        "name": config_name,
        "method": method,
        "dim": dim,
        "precision": precision,
        "timed_queries": int(timed_queries),
        "ndcg@10": summary["ndcg@10"],
        "mrr@10": summary["mrr@10"],
        "map@10": summary["map@10"],
        "recall@10": summary["recall@10"],
        "top10_overlap_b1": summary["ann_recall@10"],
        "p50_ms": float(np.percentile(times, 50) * 1000.0),
        "p95_ms": float(np.percentile(times, 95) * 1000.0),
        "qps": float(timed_queries / times.sum()),
        "transform_seconds": float(transform_s),
        "payload_bytes": payload_bytes,
        "disk_bytes": int(disk_bytes),
        "compression_ratio": float(orig_bytes / payload_bytes),
        "peak_rss_bytes": _peak_rss_bytes(),
    }
    out_json = ITER1_OUT / f"comp_{config_name}.json"
    out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def run_compression(
    data: pathlib.Path = dataset.DATA,
    output: pathlib.Path = run.OUTPUT,
    reports: pathlib.Path = dataset.REPORTS,
) -> dict[str, object]:
    """Runs Experiment 2 across all compression configs in child processes."""
    fit_timings = _prepare_compression_artifacts(data, output)
    rows = []
    for cfg in compression.compression_configs():
        name = str(cfg["name"])
        print(f"Benchmarking compression config: {name}", flush=True)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "samestory.iteration1",
                "_bench_compression",
                "--config",
                name,
            ],
            env=_child_env(1),
            check=True,
        )
        rows.append(
            json.loads(
                (ITER1_OUT / f"comp_{name}.json").read_text(encoding="utf-8")
            )
        )

    per_q_dir = ITER1_OUT / "per_query"
    base_pq = pd.read_csv(per_q_dir / "comp_orig_768_fp32.csv")
    base_ndcg = base_pq["ndcg@10"].to_numpy()
    base_mean = float(base_ndcg.mean())

    pvals = []
    non_base_rows = []
    for row in rows:
        row["delta_ndcg10_vs_b1"] = float(row["ndcg@10"] - base_mean)
        if row["name"] == "orig_768_fp32":
            row["wilcoxon_vs_b1"] = None
            continue
        cand_pq = pd.read_csv(per_q_dir / f"comp_{row['name']}.csv")
        wtest = metrics.wilcoxon_test(
            cand_pq["ndcg@10"].to_numpy(), base_ndcg, seed=SEED
        )
        row["wilcoxon_vs_b1"] = wtest
        pvals.append(wtest["p_value"])
        non_base_rows.append(row)

    for row, adj in zip(
        non_base_rows, metrics.holm_bonferroni(pvals), strict=True
    ):
        row["wilcoxon_vs_b1"]["p_value_holm"] = adj

    payload = {
        "seed": SEED,
        "hardware": _cpu_info(),
        "fit_timings": fit_timings,
        "configs": rows,
    }
    (reports / "compression.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )

    flat = []
    for row in rows:
        w = row["wilcoxon_vs_b1"] or {}
        flat.append(
            {
                "name": row["name"],
                "method": row["method"],
                "dim": row["dim"],
                "precision": row["precision"],
                "ndcg@10": row["ndcg@10"],
                "delta_ndcg10_vs_b1": row["delta_ndcg10_vs_b1"],
                "mrr@10": row["mrr@10"],
                "map@10": row["map@10"],
                "recall@10": row["recall@10"],
                "top10_overlap_b1": row["top10_overlap_b1"],
                "p50_ms": row["p50_ms"],
                "p95_ms": row["p95_ms"],
                "qps": row["qps"],
                "disk_mb": row["disk_bytes"] / 1e6,
                "peak_rss_mb": row["peak_rss_bytes"] / 1e6,
                "compression_ratio": row["compression_ratio"],
                "transform_s": row["transform_seconds"],
                "wilcoxon_p_holm": w.get("p_value_holm"),
                "effect_r": w.get("effect_size_r"),
            }
        )
    pd.DataFrame(flat).to_csv(reports / "compression_table.csv", index=False)
    return payload


def _prepare_onnx_models() -> dict[str, object]:
    """Exports FP32 ONNX, verifies numerical parity with PyTorch, then INT8."""
    import torch  # pylint: disable=import-outside-toplevel

    models_dir = ITER1_OUT / "models"
    fp32_path = models_dir / "e5_fp32.onnx"
    int8_path = models_dir / "e5_int8.onnx"
    model_source = dataset.DATA / "e5"
    source = model_source if model_source.is_dir() else encode.MODEL

    export_s = 0.0
    if not fp32_path.exists():
        t0 = time.perf_counter()
        quantization.export_onnx_fp32(fp32_path, source)
        export_s = time.perf_counter() - t0

    # Verify numerical closeness of PyTorch FP32 vs ONNX FP32 before INT8.
    torch.set_num_threads(1)
    sample_texts = [
        "query: A heist movie set in a university where nobody steals money.",
        "query: Ученики планируют сложную аферу, чтобы сдать экзамен.",
        "query: Two strangers trapped in a time loop on a train.",
    ]
    pt_enc = encode.Encoder("cpu", source)
    pt_vecs = pt_enc(sample_texts)
    del pt_enc

    ort_fp32 = quantization.OnnxEncoder(fp32_path, source, num_threads=1)
    ort_vecs = ort_fp32(sample_texts)
    del ort_fp32

    cosines = np.einsum("ij,ij->i", pt_vecs, ort_vecs)
    max_abs_diff = float(np.max(np.abs(pt_vecs - ort_vecs)))
    min_cos = float(np.min(cosines))
    if min_cos < 0.9999:
        raise RuntimeError(
            f"ONNX FP32 parity check failed: min_cosine={min_cos:.6f}"
        )

    quant_s = 0.0
    if not int8_path.exists():
        t0 = time.perf_counter()
        quantization.quantize_onnx_int8(fp32_path, int8_path)
        quant_s = time.perf_counter() - t0

    return {
        "export_fp32_seconds": export_s,
        "quantize_int8_seconds": quant_s,
        "parity_min_cosine": min_cos,
        "parity_max_abs_diff": max_abs_diff,
    }


def _bench_one_backend(
    backend: str,
    threads: int = 1,
    data: pathlib.Path = dataset.DATA,
    output: pathlib.Path = run.OUTPUT,
) -> dict[str, object]:
    """Benchmarks one CPU query encoder backend in an isolated subprocess."""
    ids, queries, qrels = _load_catalog_and_queries(data)
    query_ids = queries["query_id"].to_numpy()
    texts = queries["overview"].tolist()
    vectors, ref_queries = run.load_vectors(data, output, ids, query_ids)
    ref_top10 = _reference_top10(output)
    model_source = dataset.DATA / "e5"
    source = model_source if model_source.is_dir() else encode.MODEL
    models_dir = ITER1_OUT / "models"

    t_load = time.perf_counter()
    if backend == "pytorch_fp32":
        import torch  # pylint: disable=import-outside-toplevel

        torch.set_num_threads(threads)
        encoder = encode.Encoder("cpu", source)
        load_s = time.perf_counter() - t_load
        model_bytes = int(
            sum(
                p.numel() * p.element_size() for p in encoder.model.parameters()
            )
            + sum(b.numel() * b.element_size() for b in encoder.model.buffers())
        )
    elif backend == "onnx_fp32":
        path = models_dir / "e5_fp32.onnx"
        encoder = quantization.OnnxEncoder(path, source, num_threads=threads)
        load_s = time.perf_counter() - t_load
        model_bytes = quantization.onnx_artifact_bytes(path)
    elif backend == "onnx_int8":
        path = models_dir / "e5_int8.onnx"
        encoder = quantization.OnnxEncoder(path, source, num_threads=threads)
        load_s = time.perf_counter() - t_load
        model_bytes = quantization.onnx_artifact_bytes(path)
    else:
        raise ValueError(f"Unknown backend: {backend}")

    q_vecs, enc_times = quantization.benchmark_single_queries(
        encoder, texts, prefix="query", warmup=5
    )
    encode_peak_rss = _peak_rss_bytes()

    cos_to_ref = np.einsum(
        "ij,ij->i", q_vecs, np.asarray(ref_queries, dtype=np.float32)
    )
    np.save(ITER1_OUT / f"q_emb_{backend}.npy", q_vecs)

    # Evaluate against the original FP32 document vectors (B1 setup).
    index = retrieval.NumpyIndex(vectors)
    rankings, search_times = _search_all_queries(
        index, q_vecs, ids, query_ids, depth=run.DEPTH, warmup=5
    )
    per_q = metrics.evaluate_queries(
        rankings, qrels, query_ids, k=EVAL_K, reference=ref_top10
    )
    per_q_dir = ITER1_OUT / "per_query"
    per_q_dir.mkdir(parents=True, exist_ok=True)
    per_q.to_csv(per_q_dir / f"quant_{backend}.csv", index=False)
    summary = metrics.summarize_metrics(per_q)

    e2e_times = enc_times + search_times
    result = {
        "backend": backend,
        "threads": threads,
        "model_size_bytes": model_bytes,
        "load_time_s": float(load_s),
        "encode_p50_ms": float(np.percentile(enc_times, 50) * 1000.0),
        "encode_p95_ms": float(np.percentile(enc_times, 95) * 1000.0),
        "encode_qps": float(len(texts) / enc_times.sum()),
        "search_p50_ms": float(np.percentile(search_times, 50) * 1000.0),
        "search_p95_ms": float(np.percentile(search_times, 95) * 1000.0),
        "e2e_p50_ms": float(np.percentile(e2e_times, 50) * 1000.0),
        "e2e_p95_ms": float(np.percentile(e2e_times, 95) * 1000.0),
        "encode_peak_rss_bytes": int(encode_peak_rss),
        "total_peak_rss_bytes": _peak_rss_bytes(),
        "cosine_vs_ref": {
            "mean": float(cos_to_ref.mean()),
            "median": float(np.median(cos_to_ref)),
            "q05": float(np.quantile(cos_to_ref, 0.05)),
            "min": float(cos_to_ref.min()),
        },
        "ndcg@10": summary["ndcg@10"],
        "mrr@10": summary["mrr@10"],
        "map@10": summary["map@10"],
        "recall@10": summary["recall@10"],
        "top10_overlap_b1": summary["ann_recall@10"],
    }
    (ITER1_OUT / f"quant_{backend}.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def run_quantization(
    threads: int = 1, reports: pathlib.Path = dataset.REPORTS
) -> dict[str, object]:
    """Runs Experiment 3: PyTorch FP32 vs ONNX FP32 vs ONNX INT8 on CPU."""
    prep_out = ITER1_OUT / "quant_prep.json"
    subprocess.run(
        [sys.executable, "-m", "samestory.iteration1", "_prep_onnx"],
        env=_child_env(1),
        check=True,
    )
    prep = json.loads(prep_out.read_text(encoding="utf-8"))

    backends = ("pytorch_fp32", "onnx_fp32", "onnx_int8")
    rows = []
    for backend in backends:
        print(f"Benchmarking query encoder backend: {backend}", flush=True)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "samestory.iteration1",
                "_bench_quantization",
                "--backend",
                backend,
                "--threads",
                str(threads),
            ],
            env=_child_env(threads),
            check=True,
        )
        rows.append(
            json.loads(
                (ITER1_OUT / f"quant_{backend}.json").read_text(
                    encoding="utf-8"
                )
            )
        )

    per_q_dir = ITER1_OUT / "per_query"
    base_pq = pd.read_csv(per_q_dir / "baseline_numpy.csv")
    base_ndcg = base_pq["ndcg@10"].to_numpy()
    base_mean = float(base_ndcg.mean())
    base_mrr = float(base_pq["mrr@10"].mean())

    pvals = []
    for row in rows:
        cand_pq = pd.read_csv(per_q_dir / f"quant_{row['backend']}.csv")
        row["delta_ndcg10_vs_b1"] = float(row["ndcg@10"] - base_mean)
        row["delta_mrr10_vs_b1"] = float(row["mrr@10"] - base_mrr)
        wtest = metrics.wilcoxon_test(
            cand_pq["ndcg@10"].to_numpy(), base_ndcg, seed=SEED
        )
        row["wilcoxon_vs_b1"] = wtest
        pvals.append(wtest["p_value"])
    for row, adj in zip(rows, metrics.holm_bonferroni(pvals), strict=True):
        row["wilcoxon_vs_b1"]["p_value_holm"] = adj

    payload = {
        "seed": SEED,
        "threads": threads,
        "hardware": _cpu_info(),
        "export_and_parity": prep,
        "backends": rows,
    }
    (reports / "quantization.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    return payload


def run_plots(reports: pathlib.Path = dataset.REPORTS) -> list[str]:
    """Generates all 8 Iteration 1 figures into reports/plots/."""
    import matplotlib  # pylint: disable=import-outside-toplevel

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # pylint: disable=import-outside-toplevel

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    count = len(np.load(run.OUTPUT / "ids.npy", mmap_mode="r"))
    saved = []

    # 1. PCA cumulative explained variance.
    spec = np.load(ITER1_OUT / "pca_spectrum.npz")
    cumvar = spec["cumulative_variance"]
    dims = np.arange(1, len(cumvar) + 1)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(dims, cumvar * 100.0, linewidth=2.0, color="#1f77b4")
    for target in (80, 90, 95):
        ax.axhline(target, linestyle="--", color="gray", alpha=0.5)
    for d in (128, 256, 384):
        v = cumvar[d - 1] * 100.0
        ax.scatter([d], [v], zorder=5, color="#d62728")
        ax.annotate(
            f"d={d}: {v:.1f}%",
            xy=(d, v),
            xytext=(d + 18, v - 5),
            fontsize=9,
        )
    ax.set_xlabel("Number of PCA components")
    ax.set_ylabel("Cumulative explained variance (%)")
    ax.set_title(
        f"PCA Cumulative Explained Variance ({count:,} E5 Movie Vectors)"
    )
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p = PLOTS_DIR / "pca_explained_variance.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    saved.append(str(p))

    # 2. UMAP colored by primary genre.
    umap_df = pd.read_parquet(ITER1_OUT / "umap_sample.parquet")
    fig, ax = plt.subplots(figsize=(8.0, 6.0))
    for genre, grp in umap_df.groupby("genre", sort=False):
        ax.scatter(
            grp["umap_x"],
            grp["umap_y"],
            s=6,
            alpha=0.55,
            label=f"{genre} ({len(grp)})",
        )
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.set_title("UMAP Projection of 10,000 Stratified E5 Embeddings by Genre")
    ax.legend(markerscale=3, fontsize=8, loc="best", frameon=True)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    p = PLOTS_DIR / "umap_genres.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    saved.append(str(p))

    # 3. Cosine similarity distributions.
    cos = np.load(ITER1_OUT / "cosines.npz")
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.hist(
        cos["random"], bins=60, density=True, alpha=0.55, label="Random pairs"
    )
    ax.hist(
        cos["relevant"],
        bins=60,
        density=True,
        alpha=0.55,
        label="qrels relevant pairs",
    )
    ax.hist(
        cos["nn_top10"],
        bins=60,
        density=True,
        alpha=0.55,
        label="Exact top-10 neighbors",
    )
    ax.set_xlabel("Cosine similarity")
    ax.set_ylabel("Density")
    ax.set_title("Cosine Similarity Distributions (Anisotropy & Separation)")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p = PLOTS_DIR / "cosine_distributions.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    saved.append(str(p))

    comp = pd.read_csv(reports / "compression_table.csv")

    # 4. nDCG@10 vs dimensionality.
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    fp32 = comp[
        (comp["precision"] == "fp32")
        & (comp["method"].isin(["original", "pca"]))
    ].sort_values("dim")
    fp16 = comp[
        (comp["precision"] == "fp16")
        & (comp["method"].isin(["original", "pca"]))
    ].sort_values("dim")
    ax.plot(
        fp32["dim"],
        fp32["ndcg@10"],
        marker="o",
        linewidth=2,
        label="FP32 (Original / PCA)",
    )
    ax.plot(
        fp16["dim"],
        fp16["ndcg@10"],
        marker="s",
        linestyle="--",
        linewidth=2,
        label="FP16 (Original / PCA)",
    )
    sq8 = comp[comp["method"].isin(["sq8", "pca_sq8"])]
    ax.scatter(
        sq8["dim"],
        sq8["ndcg@10"],
        marker="^",
        s=90,
        color="#2ca02c",
        zorder=5,
        label="SQ8 INT8",
    )
    ax.set_xlabel("Vector dimensionality")
    ax.set_ylabel("nDCG@10 (auto qrels)")
    ax.set_title("nDCG@10 vs Dimensionality across Precisions")
    ax.set_xticks([128, 256, 384, 768])
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p = PLOTS_DIR / "ndcg_vs_dimensionality.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    saved.append(str(p))

    # 5. nDCG@10 vs memory (disk MB).
    mem_offsets = {
        "pca_128_fp16": (6, 8),
        "pca_128_fp32": (6, -12),
        "orig_768_fp32": (-72, -14),
        "pca_256_sq8": (6, -12),
    }
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    ax.scatter(comp["disk_mb"], comp["ndcg@10"], s=75, color="#1f77b4")
    for _, row in comp.iterrows():
        dx, dy = mem_offsets.get(row["name"], (6, 5))
        ax.annotate(
            row["name"],
            (row["disk_mb"], row["ndcg@10"]),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8,
        )
    ax.set_xlim(50, 1730)
    ax.set_xlabel("Vector storage on disk (MB)")
    ax.set_ylabel("nDCG@10")
    ax.set_title(f"Quality vs Storage Footprint ({count:,} Documents)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p = PLOTS_DIR / "ndcg_vs_memory.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    saved.append(str(p))

    # 6. nDCG@10 vs search latency (p50 ms).
    lat_offsets = {
        "orig_768_fp16": (-76, -14),
        "pca_128_fp32": (6, 8),
        "pca_128_fp16": (6, -12),
    }
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    ax.scatter(comp["p50_ms"], comp["ndcg@10"], s=75, color="#ff7f0e")
    for _, row in comp.iterrows():
        dx, dy = lat_offsets.get(row["name"], (6, 5))
        ax.annotate(
            row["name"],
            (row["p50_ms"], row["ndcg@10"]),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8,
        )
    ax.set_xlim(-20, 920)
    ax.set_xlabel("Search p50 latency (ms, single-thread CPU)")
    ax.set_ylabel("nDCG@10")
    ax.set_title("Quality vs Exhaustive Search Latency")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p = PLOTS_DIR / "ndcg_vs_latency.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    saved.append(str(p))

    # 7. Compression ratio vs relative quality loss (%).
    base_ndcg = float(
        comp.loc[comp["name"] == "orig_768_fp32", "ndcg@10"].iloc[0]
    )
    loss_pct = (base_ndcg - comp["ndcg@10"]) / max(base_ndcg, 1e-12) * 100.0
    comp_offsets = {
        "orig_768_fp32": (6, 8),
        "orig_768_fp16": (6, -12),
        "pca_128_fp16": (-74, -14),
        "pca_256_sq8": (-70, 8),
    }
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    ax.scatter(comp["compression_ratio"], loss_pct, s=75, color="#d62728")
    ax.axhline(0.0, linestyle="--", color="gray", alpha=0.5)
    for idx, row in comp.iterrows():
        dx, dy = comp_offsets.get(row["name"], (6, 5))
        ax.annotate(
            row["name"],
            (row["compression_ratio"], loss_pct.loc[idx]),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8,
        )
    ax.set_xlim(0.4, 13.0)
    ax.set_xlabel("Storage compression ratio (x vs 768-dim FP32)")
    ax.set_ylabel("Relative nDCG@10 loss vs B1 (%)")
    ax.set_title("Compression Ratio vs Quality Loss")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p = PLOTS_DIR / "compression_vs_quality_loss.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    saved.append(str(p))

    # 8. PyTorch FP32 vs ONNX FP32 vs ONNX INT8.
    qdata = json.loads(
        (reports / "quantization.json").read_text(encoding="utf-8")
    )["backends"]
    labels = [b["backend"] for b in qdata]
    enc_p50 = [b["encode_p50_ms"] for b in qdata]
    enc_p95 = [b["encode_p95_ms"] for b in qdata]
    search_p50 = [b["search_p50_ms"] for b in qdata]
    sizes_mb = [b["model_size_bytes"] / 1e6 for b in qdata]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    x = np.arange(len(labels))
    axes[0].bar(x - 0.18, enc_p50, width=0.35, label="Encode p50 (ms)")
    axes[0].bar(x + 0.18, enc_p95, width=0.35, label="Encode p95 (ms)")
    axes[0].bar(
        x - 0.18,
        search_p50,
        bottom=enc_p50,
        width=0.35,
        alpha=0.45,
        label="FP32 Search p50 (ms)",
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Latency (ms)")
    axes[0].set_title("CPU Query Encoding & End-to-End Latency (batch=1)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(x, sizes_mb, width=0.5, color=["#1f77b4", "#ff7f0e", "#2ca02c"])
    for xi, val in zip(x, sizes_mb, strict=True):
        axes[1].text(xi, val + 15, f"{val:.0f} MB", ha="center", fontsize=9)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Model size (MB)")
    axes[1].set_title("Model Footprint on Disk")
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    p = PLOTS_DIR / "model_quantization_comparison.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    saved.append(str(p))

    return saved


def main() -> None:
    """Entry point for running Iteration 1 stages via CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=[
            "baseline",
            "analysis",
            "compression",
            "quantization",
            "plots",
            "all",
            "_bench_compression",
            "_prep_onnx",
            "_bench_quantization",
        ],
    )
    parser.add_argument("--config", default="")
    parser.add_argument("--backend", default="")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()

    if args.stage == "baseline":
        print(json.dumps(run_baseline(), indent=2))
    elif args.stage == "analysis":
        print(json.dumps(run_analysis(), indent=2))
    elif args.stage == "compression":
        print(json.dumps(run_compression(), indent=2))
    elif args.stage == "quantization":
        print(json.dumps(run_quantization(threads=args.threads), indent=2))
    elif args.stage == "plots":
        print(json.dumps(run_plots(), indent=2))
    elif args.stage == "all":
        run_baseline()
        run_analysis()
        run_compression()
        run_quantization(threads=args.threads)
        run_plots()
    elif args.stage == "_bench_compression":
        _bench_one_compression(args.config)
    elif args.stage == "_prep_onnx":
        ITER1_OUT.mkdir(parents=True, exist_ok=True)
        res = _prepare_onnx_models()
        (ITER1_OUT / "quant_prep.json").write_text(
            json.dumps(res, indent=2) + "\n", encoding="utf-8"
        )
    elif args.stage == "_bench_quantization":
        _bench_one_backend(args.backend, threads=args.threads)


if __name__ == "__main__":
    main()
