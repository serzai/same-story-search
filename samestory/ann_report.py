"""Evaluates saved ANN rankings and plots the measured Pareto frontiers."""

import json
import pathlib

import numpy as np
import pandas as pd

from samestory import ann_benchmark as benchmark
from samestory import metrics

OUTPUT = benchmark.OUTPUT
REPORT = pathlib.Path("reports/iteration2")
STYLES = {
    "numpy": ("NumPy Flat", "s", "#303A48"),
    "flat": ("FAISS Flat", "D", "#78879B"),
    "manual": ("NumPy IVF", "s", "#068378"),
    "ivf": ("FAISS IVF", "o", "#1D5FD0"),
    "pq": ("IVF-PQ", "^", "#B53F73"),
    "rerank": ("IVF-PQ + exact", "v", "#EE9241"),
    "hnsw": ("HNSW", "P", "#8044BF"),
    "sq8": ("SQ8", "D", "#729D21"),
    "orig": ("IVF 768", "o", "#43ADC0"),
    "ivfsq8": ("IVF-SQ8 768", "X", "#90562C"),
}


def measure(
    ids: np.ndarray,
    query_ids: np.ndarray,
    rows: np.ndarray,
    reference: np.ndarray,
    qrels: dict[int, dict[int, int]],
) -> pd.DataFrame:
    """Computes per-query relevance and overlap in the same vector space.

    Args:
        ids: Movie IDs in catalog order.
        query_ids: Source movie ID per query.
        rows: Retrieved rows in score order, with -1 for trailing empty slots.
        reference: Exact rows in the same query order.
        qrels: Automatic grades keyed by source ID and movie ID.

    Returns:
        One row of relevance and ANN metrics per source movie.

    Raises:
        ValueError: A ranking contains invalid rows or misaligned queries.
    """
    for matrix in (reference, rows):
        if (
            matrix.ndim != 2
            or matrix.shape != reference.shape
            or len(matrix) != len(query_ids)
            or np.any(matrix < (0 if matrix is reference else -1))
            or np.any(matrix >= len(ids))
        ):
            raise ValueError("Invalid catalog rows or query order")
        ordered = np.sort(matrix, axis=1)
        if (
            np.any((matrix[:, :-1] == -1) & (matrix[:, 1:] >= 0))
            or np.any((matrix >= 0) & (ids[matrix] == query_ids[:, None]))
            or np.any((ordered[:, 1:] >= 0) & (np.diff(ordered, axis=1) == 0))
        ):
            raise ValueError("Invalid catalog rows or query order")
    ranked = {
        qid: ids[found[found >= 0]]
        for qid, found in zip(query_ids, rows, strict=True)
    }
    exact = dict(zip(query_ids, ids[reference], strict=True))
    results = metrics.evaluate_queries(
        ranked, qrels, query_ids, reference=exact
    )
    results["ann_recall@100"] = [
        metrics.ann_recall_at_k(ranked[qid], exact[qid], k=100)
        for qid in query_ids
    ]
    return results


def _rows(name: str, query_ids: np.ndarray) -> np.ndarray:
    with np.load(OUTPUT / f"{name}.npz", allow_pickle=False) as data:
        if not np.array_equal(data["query_ids"], query_ids):
            raise ValueError(f"Unexpected query order in {name}")
        return data["rows"]


def _original(ids: np.ndarray, query_ids: np.ndarray) -> np.ndarray:
    frame = pd.read_parquet("outputs/numpy.parquet")
    ranked = metrics.rankings_from_frame(frame)
    movies = np.array([ranked[qid][:100] for qid in query_ids])
    rows = np.searchsorted(ids, movies)
    if np.any(rows == len(ids)) or not np.array_equal(ids[rows], movies):
        raise ValueError("The iteration 0 reference uses a different catalog")
    return rows


def _summarize() -> pd.DataFrame:
    ids = np.load("outputs/ids.npy")
    query_ids = np.load("outputs/query_ids.npy")
    qrels = metrics.load_qrels(pathlib.Path("data/qrels.csv"))
    references = {
        256: _rows("exact", query_ids),
        768: _original(ids, query_ids),
    }
    details = OUTPUT / "per_query"
    details.mkdir(exist_ok=True)
    records = []
    for setting in benchmark.configurations():
        path = OUTPUT / f"{setting.name}.json"
        record = json.loads(path.read_text())
        rows = _rows(setting.name, query_ids)
        frame = measure(ids, query_ids, rows, references[setting.dim], qrels)
        frame["orig_overlap@10"] = [
            metrics.ann_recall_at_k(found, original, 10)
            for found, original in zip(rows, references[768], strict=True)
        ]
        frame.to_csv(details / f"{setting.name}.csv", index=False)
        records.append({**record, **metrics.summarize_metrics(frame)})
    return pd.DataFrame(records)


def frontier(
    data: pd.DataFrame, x: str, y: str, *, maximize_x: bool = False
) -> pd.DataFrame:
    """Finds points maximizing y for minimum cost or maximum throughput."""
    ordered = data.sort_values([x, y], ascending=[not maximize_x, False])
    best = ordered[y].cummax().shift(fill_value=-np.inf)
    return ordered.loc[ordered[y] > best]


def _plot(data: pd.DataFrame) -> None:
    # Avoid loading fonts during metric-only evaluations.
    from matplotlib import figure  # pylint: disable=import-outside-toplevel
    from matplotlib import ticker  # pylint: disable=import-outside-toplevel

    data = data.copy()
    data["family"] = data["kind"]
    data.loc[data["shortlist"] > 0, "family"] = "rerank"
    data.loc[(data["kind"] == "ivf") & (data["dim"] == 768), "family"] = "orig"
    data["rss_mb"] = data["peak_rss_bytes"] / 1e6
    pca = data.loc[data["dim"] == 256]
    panels = [
        (pca, "p50_ms", "ann_recall@10", "Задержка p50, мс"),
        (pca, "qps", "ann_recall@10", "Запросов в секунду"),
        (data, "rss_mb", "ndcg@10", "Пиковый RSS, МБ"),
    ]
    chart = figure.Figure(figsize=(14, 5.3))
    axes = chart.subplots(1, len(panels))
    chart.subplots_adjust(
        left=0.06, right=0.99, bottom=0.28, top=0.83, wspace=0.29
    )
    for axis, (frame, x, y, label) in zip(axes, panels, strict=True):
        curve = frontier(frame, x, y, maximize_x=x == "qps")
        axis.plot(
            curve[x],
            curve[y],
            "--",
            lw=1.2,
            color="#8996A4",
            label="Парето",
            zorder=1,
        )
        for family, (name, marker, color) in STYLES.items():
            subset = frame.loc[frame["family"] == family]
            if not subset.empty:
                axis.scatter(
                    subset[x],
                    subset[y],
                    label=name,
                    marker=marker,
                    s=48,
                    c=color,
                    edgecolors="white",
                    linewidths=0.6,
                    zorder=2,
                )
        chosen = frame.loc[frame["name"] == benchmark.SELECTED.name]
        axis.scatter(
            chosen[x],
            chosen[y],
            s=135,
            facecolors="none",
            edgecolors="#132030",
            linewidths=1.5,
            label="IVF 512 / 64",
            zorder=3,
        )
        axis.set_axisbelow(True)
        axis.grid(color="#DAE2E9", alpha=0.8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["bottom", "left"]].set_color("#A8B1BC")
        if x == "rss_mb":
            axis.xaxis.set_major_locator(ticker.MaxNLocator(5))
        else:
            axis.set_xscale("log")
            axis.xaxis.set_minor_formatter(ticker.NullFormatter())
            axis.xaxis.set_major_formatter(
                ticker.FuncFormatter(lambda v, _: f"{v:g}")
            )
        axis.set_xlabel(label, labelpad=8)
        axis.set_ylabel("nDCG@10" if y == "ndcg@10" else "ANN Recall@10")
    chart.suptitle(
        "Полнота поиска на PCA-256 и качество по автоматической разметке",
        fontsize=15,
        fontweight="bold",
        y=0.96,
    )
    chart.legend(
        *axes[-1].get_legend_handles_labels(),
        loc="lower center",
        ncol=6,
        frameon=False,
        handletextpad=0.35,
        columnspacing=1.5,
    )
    chart.savefig(REPORT / "ann_pareto.png", dpi=180)


def main() -> None:
    """Summarizes the complete grid, failing on missing or invalid rankings."""
    table = _summarize()
    REPORT.mkdir(parents=True, exist_ok=True)
    table.to_csv(REPORT / "ann.csv", index=False, float_format="%.9g")
    _plot(table)


if __name__ == "__main__":
    main()
