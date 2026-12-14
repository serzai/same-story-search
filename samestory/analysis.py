"""Vector space diagnostics for E5 movie embeddings (Iteration 1, Exp. 1).

Computes norm and coordinate statistics, cosine similarity distributions
(random, qrels-relevant, and exact nearest neighbors), anisotropy indicators,
exact full-corpus PCA variance spectrum, effective dimensionality, and a
reproducible stratified UMAP projection by primary genre.
"""

from collections.abc import Sequence
import math
import pathlib

import numpy as np
import pandas as pd

SEED = 20260605
CHUNK_SIZE = 16_384


def _summary_quantiles(values: np.ndarray) -> dict[str, float]:
    """Computes basic distribution statistics for a 1D numeric array."""
    qs = np.quantile(values, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    return {
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "q01": float(qs[0]),
        "q05": float(qs[1]),
        "q25": float(qs[2]),
        "median": float(qs[3]),
        "q75": float(qs[4]),
        "q95": float(qs[5]),
        "q99": float(qs[6]),
        "max": float(values.max()),
    }


def norm_and_coordinate_stats(
    vectors: np.ndarray, *, seed: int = SEED, sample_rows: int = 50_000
) -> dict[str, object]:
    """Summarizes L2 norms over all rows and coordinate distributions.

    Args:
        vectors: Document embedding matrix of shape (n_docs, dim).
        seed: Seed for coordinate quantile subsampling.
        sample_rows: Number of rows used for coordinate quantile estimates.

    Returns:
        Norm summary over all vectors plus per-coordinate statistics.
    """
    n_docs, dim = vectors.shape
    norms = np.empty(n_docs, dtype=np.float64)
    coord_sum = np.zeros(dim, dtype=np.float64)
    coord_sq_sum = np.zeros(dim, dtype=np.float64)

    for start in range(0, n_docs, CHUNK_SIZE):
        block = np.asarray(
            vectors[start : start + CHUNK_SIZE], dtype=np.float64
        )
        norms[start : start + len(block)] = np.linalg.norm(block, axis=1)
        coord_sum += block.sum(axis=0)
        coord_sq_sum += (block * block).sum(axis=0)

    mean_vec = coord_sum / n_docs
    coord_var = np.maximum(coord_sq_sum / n_docs - mean_vec * mean_vec, 0.0)
    coord_std = np.sqrt(coord_var)

    rng = np.random.default_rng(seed)
    idx = rng.choice(n_docs, size=min(sample_rows, n_docs), replace=False)
    sample_vals = np.asarray(vectors[np.sort(idx)], dtype=np.float32).ravel()

    return {
        "n_docs": int(n_docs),
        "dim": int(dim),
        "norms": {
            **_summary_quantiles(norms),
            "max_abs_dev_from_1": float(np.max(np.abs(norms - 1.0))),
        },
        "coordinates": _summary_quantiles(sample_vals),
        "per_dim_mean_range": [float(mean_vec.min()), float(mean_vec.max())],
        "per_dim_std_range": [float(coord_std.min()), float(coord_std.max())],
        "mean_vector_norm": float(np.linalg.norm(mean_vec)),
    }


def cosine_distributions(
    vectors: np.ndarray,
    queries: np.ndarray,
    doc_ids: np.ndarray,
    query_ids: np.ndarray,
    qrels_frame: pd.DataFrame,
    nn_top10_scores: np.ndarray,
    *,
    n_random_pairs: int = 50_000,
    seed: int = SEED,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    """Computes cosine similarity distributions for random, qrels, and NN pairs.

    Args:
        vectors: L2-normalized document vectors (n_docs, dim).
        queries: L2-normalized query vectors (n_queries, dim).
        doc_ids: Catalog TMDB IDs aligned with vectors.
        query_ids: Query TMDB IDs aligned with queries.
        qrels_frame: Positive qrels with columns query_id, id, grade.
        nn_top10_scores: Exact top-10 cosine scores per query, shape (n_q, 10).
        n_random_pairs: Number of random distinct document pairs to sample.
        seed: Random seed for pair sampling.

    Returns:
        Pair of (JSON-serializable summary dict, raw 1D similarity arrays).
    """
    n_docs = len(vectors)
    rng = np.random.default_rng(seed)
    left = rng.integers(0, n_docs, size=n_random_pairs)
    right = rng.integers(0, n_docs - 1, size=n_random_pairs)
    right = np.where(right >= left, right + 1, right)

    rand_sims = np.empty(n_random_pairs, dtype=np.float32)
    for start in range(0, n_random_pairs, CHUNK_SIZE):
        end = start + CHUNK_SIZE
        a = np.asarray(vectors[left[start:end]], dtype=np.float32)
        b = np.asarray(vectors[right[start:end]], dtype=np.float32)
        rand_sims[start:end] = np.einsum("ij,ij->i", a, b)

    doc_lookup = pd.Index(doc_ids)
    q_lookup = pd.Index(query_ids)
    q_pos = q_lookup.get_indexer(qrels_frame["query_id"].to_numpy())
    d_pos = doc_lookup.get_indexer(qrels_frame["id"].to_numpy())
    valid = (q_pos >= 0) & (d_pos >= 0)
    q_pos = q_pos[valid]
    d_pos = d_pos[valid]
    grades = qrels_frame["grade"].to_numpy()[valid]

    rel_sims = np.empty(len(q_pos), dtype=np.float32)
    for start in range(0, len(q_pos), CHUNK_SIZE):
        end = start + CHUNK_SIZE
        qv = np.asarray(queries[q_pos[start:end]], dtype=np.float32)
        dv = np.asarray(vectors[d_pos[start:end]], dtype=np.float32)
        rel_sims[start:end] = np.einsum("ij,ij->i", qv, dv)

    top1_sims = np.asarray(nn_top10_scores[:, 0], dtype=np.float32)
    top10_sims = np.asarray(nn_top10_scores.ravel(), dtype=np.float32)

    rand_mean = float(rand_sims.mean())
    rand_std = float(rand_sims.std())
    rel_mean = float(rel_sims.mean())
    top1_mean = float(top1_sims.mean())

    summary = {
        "random_pairs": _summary_quantiles(rand_sims),
        "relevant_all": _summary_quantiles(rel_sims),
        "relevant_grade1": _summary_quantiles(rel_sims[grades == 1]),
        "relevant_grade2": _summary_quantiles(rel_sims[grades == 2]),
        "nn_top1": _summary_quantiles(top1_sims),
        "nn_top10": _summary_quantiles(top10_sims),
        "anisotropy": {
            "random_mean_cosine": rand_mean,
            "random_std_cosine": rand_std,
            "isotropic_expected_std": 1.0 / math.sqrt(vectors.shape[1]),
            "relevant_minus_random": rel_mean - rand_mean,
            "relevant_z_separation": (rel_mean - rand_mean)
            / max(rand_std, 1e-12),
            "top1_minus_random": top1_mean - rand_mean,
        },
    }
    raw = {
        "random": rand_sims,
        "relevant": rel_sims,
        "nn_top1": top1_sims,
        "nn_top10": top10_sims,
    }
    return summary, raw


def full_corpus_pca_spectrum(vectors: np.ndarray) -> dict[str, object]:
    """Computes exact covariance eigenspectrum over all vectors in chunks.

    Using exact chunked accumulation avoids sampling error while keeping peak
    memory bounded to O(CHUNK_SIZE * dim).

    Returns:
        Dictionary with eigenvalues, cumulative variance ratios, component
        counts for variance thresholds, and effective dimensionality metrics.
    """
    n_docs, dim = vectors.shape
    mean_vec = np.zeros(dim, dtype=np.float64)
    for start in range(0, n_docs, CHUNK_SIZE):
        block = np.asarray(
            vectors[start : start + CHUNK_SIZE], dtype=np.float64
        )
        mean_vec += block.sum(axis=0)
    mean_vec /= n_docs

    cov = np.zeros((dim, dim), dtype=np.float64)
    for start in range(0, n_docs, CHUNK_SIZE):
        block = np.asarray(
            vectors[start : start + CHUNK_SIZE], dtype=np.float64
        )
        centered = block - mean_vec
        cov += centered.T @ centered
    cov /= max(n_docs - 1, 1)

    eigvals, _ = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals[::-1], 0.0)
    total_var = float(eigvals.sum())
    ratios = eigvals / max(total_var, 1e-12)
    cumvar = np.cumsum(ratios)

    pos = ratios[ratios > 0.0]
    entropy_rank = float(np.exp(-np.sum(pos * np.log(pos))))
    participation_ratio = float((total_var**2) / np.sum(eigvals**2))

    milestones = {}
    for target in (0.50, 0.80, 0.90, 0.95, 0.99):
        k = int(np.searchsorted(cumvar, target) + 1)
        milestones[f"dims_for_{int(target * 100)}pct"] = min(k, dim)

    at_dims = {
        str(d): float(cumvar[d - 1])
        for d in (32, 64, 128, 256, 384, 512, 768)
        if d <= dim
    }
    return {
        "total_variance": total_var,
        "participation_ratio": participation_ratio,
        "spectral_entropy_rank": entropy_rank,
        "top1_variance_share": float(ratios[0]),
        "top10_variance_share": float(cumvar[9]),
        "milestones": milestones,
        "cumulative_at_dims": at_dims,
        "explained_variance_ratio": ratios.tolist(),
        "cumulative_variance": cumvar.tolist(),
    }


def _primary_genre(genres_value: object) -> str:
    """Extracts the first listed genre or 'Unknown'."""
    if genres_value is None or (
        isinstance(genres_value, float) and math.isnan(genres_value)
    ):
        return "Unknown"
    if isinstance(genres_value, (list, tuple, np.ndarray)):
        return str(genres_value[0]).strip() if len(genres_value) else "Unknown"
    text = str(genres_value).strip()
    if not text:
        return "Unknown"
    return text.split(",")[0].strip() or "Unknown"


def compute_umap_sample(
    vectors: np.ndarray,
    catalog_path: pathlib.Path,
    *,
    sample_size: int = 10_000,
    top_genres: int = 8,
    seed: int = SEED,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Builds a reproducible stratified UMAP 2D projection by primary genre.

    Args:
        vectors: Document embedding matrix aligned with catalog.parquet.
        catalog_path: Path to data/catalog.parquet.
        sample_size: Total points projected with UMAP.
        top_genres: Number of most frequent primary genres included.
        seed: Random seed for both sampling and UMAP.

    Returns:
        Tuple of (DataFrame with columns row, genre, umap_x, umap_y,
        metadata dictionary explaining the subsample).
    """
    import umap  # pylint: disable=import-outside-toplevel

    genres_raw = pd.read_parquet(catalog_path, columns=["genres"])["genres"]
    primary = genres_raw.map(_primary_genre)
    counts = primary[primary != "Unknown"].value_counts()
    chosen_genres: Sequence[str] = counts.head(top_genres).index.tolist()

    mask = primary.isin(chosen_genres)
    eligible_rows = np.flatnonzero(mask.to_numpy())
    eligible_genres = primary.to_numpy()[eligible_rows]

    rng = np.random.default_rng(seed)
    picked_rows = []
    picked_genres = []
    total_eligible = len(eligible_rows)
    for genre in chosen_genres:
        g_rows = eligible_rows[eligible_genres == genre]
        quota = max(1, round(sample_size * len(g_rows) / total_eligible))
        quota = min(quota, len(g_rows))
        selected = rng.choice(g_rows, size=quota, replace=False)
        picked_rows.append(selected)
        picked_genres.extend([genre] * quota)

    rows = np.concatenate(picked_rows)
    order = np.argsort(rows)
    rows = rows[order]
    labels = [picked_genres[i] for i in order]

    sub_vecs = np.asarray(vectors[rows], dtype=np.float32)
    reducer = umap.UMAP(
        n_neighbors=15,
        min_dist=0.1,
        metric="cosine",
        random_state=seed,
    )
    coords = reducer.fit_transform(sub_vecs)
    frame = pd.DataFrame(
        {
            "row": rows,
            "genre": labels,
            "umap_x": coords[:, 0].astype(np.float32),
            "umap_y": coords[:, 1].astype(np.float32),
        }
    )
    meta = {
        "sample_size": int(len(frame)),
        "method": "proportional stratified sample across top-8 primary genres",
        "top_genres": list(chosen_genres),
        "genre_counts_in_sample": frame["genre"].value_counts().to_dict(),
        "umap_params": {"n_neighbors": 15, "min_dist": 0.1, "metric": "cosine"},
        "seed": seed,
    }
    return frame, meta
