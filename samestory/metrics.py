"""Ranking, exact-neighbor overlap, and paired significance metrics.

All IR metrics are implemented directly in Python/NumPy following the course
definitions:
  - nDCG@k: graded gain (2**grade - 1) with log2(rank + 1) discount.
  - MRR@k: reciprocal of the first 1-based rank with grade > 0 inside top-k.
  - MAP@k: mean over queries of AP@k, where AP@k divides the sum of
    precisions at relevant positions inside top-k by the total number of
    relevant documents in qrels for that query.
  - Recall@k: fraction of all relevant qrels documents found inside top-k.
  - ANN Recall@k: fraction of exact top-k neighbors recovered inside top-k.
"""

from collections.abc import Mapping
from collections.abc import Sequence
import math
import pathlib

import numpy as np
import pandas as pd
from scipy import stats

SEED = 20260605


def dcg_at_k(grades: Sequence[int | float], k: int) -> float:
    """Computes discounted cumulative gain with exponential graded gains.

    Args:
        grades: Relevance grades in ranked order.
        k: Rank cutoff depth.

    Returns:
        Sum of (2**grade - 1) / log2(rank + 1) over the first k positions.
    """
    if k <= 0:
        return 0.0
    total = 0.0
    for rank, grade in enumerate(grades[:k], start=1):
        if grade > 0:
            total += (2.0**grade - 1.0) / math.log2(rank + 1.0)
    return total


def ndcg_at_k(
    ranked: Sequence[int], qrels: Mapping[int, int], k: int = 10
) -> float:
    """Computes normalized DCG@k for one query against graded qrels."""
    if k <= 0:
        return 0.0
    ideal_grades = sorted((g for g in qrels.values() if g > 0), reverse=True)
    ideal = dcg_at_k(ideal_grades, k)
    if ideal == 0.0:
        return 0.0
    gains = [qrels.get(doc_id, 0) for doc_id in ranked[:k]]
    return dcg_at_k(gains, k) / ideal


def mrr_at_k(
    ranked: Sequence[int], qrels: Mapping[int, int], k: int = 10
) -> float:
    """Computes reciprocal rank of the first relevant item inside top-k."""
    if k <= 0:
        return 0.0
    for rank, doc_id in enumerate(ranked[:k], start=1):
        if qrels.get(doc_id, 0) > 0:
            return 1.0 / rank
    return 0.0


def ap_at_k(
    ranked: Sequence[int], qrels: Mapping[int, int], k: int | None = None
) -> float:
    """Computes average precision up to depth k for one query.

    Any item with grade > 0 is treated as relevant. The denominator is the
    total number of relevant documents in qrels for the query.
    """
    total_relevant = sum(1 for grade in qrels.values() if grade > 0)
    if total_relevant == 0:
        return 0.0
    cutoff = len(ranked) if k is None else max(k, 0)
    hits = 0
    precision_sum = 0.0
    for rank, doc_id in enumerate(ranked[:cutoff], start=1):
        if qrels.get(doc_id, 0) > 0:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / total_relevant


def recall_at_k(
    ranked: Sequence[int], qrels: Mapping[int, int], k: int = 10
) -> float:
    """Computes relevance recall@k against all positive qrels entries."""
    if k <= 0:
        return 0.0
    relevant = {doc_id for doc_id, grade in qrels.items() if grade > 0}
    if not relevant:
        return 0.0
    found = sum(1 for doc_id in set(ranked[:k]) if doc_id in relevant)
    return found / len(relevant)


def ann_recall_at_k(
    ranked: Sequence[int], reference: Sequence[int], k: int = 10
) -> float:
    """Computes fraction of exact top-k neighbors found in candidate top-k."""
    if k <= 0:
        return 0.0
    target = set(reference[:k])
    if not target:
        return 0.0
    return len(set(ranked[:k]) & target) / len(target)


def load_qrels(path: pathlib.Path) -> dict[int, dict[int, int]]:
    """Loads positive qrels CSV with columns query_id, id, grade."""
    frame = pd.read_csv(path)
    qrels: dict[int, dict[int, int]] = {}
    for qid, doc_id, grade in frame[["query_id", "id", "grade"]].itertuples(
        index=False, name=None
    ):
        qrels.setdefault(int(qid), {})[int(doc_id)] = int(grade)
    return qrels


def rankings_from_frame(frame: pd.DataFrame) -> dict[int, list[int]]:
    """Extracts rank-ordered document ID lists per query from a DataFrame."""
    ordered = frame.sort_values(["query_id", "rank"], kind="stable")
    rankings: dict[int, list[int]] = {}
    for qid, group in ordered.groupby("query_id", sort=False):
        rankings[int(qid)] = [int(doc_id) for doc_id in group["id"].tolist()]
    return rankings


def evaluate_queries(
    rankings: Mapping[int, Sequence[int]],
    qrels: Mapping[int, Mapping[int, int]],
    query_ids: Sequence[int],
    k: int = 10,
    reference: Mapping[int, Sequence[int]] | None = None,
) -> pd.DataFrame:
    """Computes per-query IR metrics and optional overlap with exact top-k.

    Args:
        rankings: Predicted document ID lists keyed by query_id.
        qrels: Relevance grades keyed by query_id and document ID.
        query_ids: Fixed query order used across all evaluated systems.
        k: Evaluation cutoff depth.
        reference: Optional exact neighbor lists (e.g., B1 FP32 top-k) for
            computing exact-search overlap separately from qrels metrics.

    Returns:
        DataFrame with one row per query_id and per-query metric columns.
    """
    rows = []
    for raw_qid in query_ids:
        qid = int(raw_qid)
        ranked = rankings.get(qid, ())
        judgments = qrels.get(qid, {})
        record: dict[str, int | float] = {
            "query_id": qid,
            f"ndcg@{k}": ndcg_at_k(ranked, judgments, k),
            f"mrr@{k}": mrr_at_k(ranked, judgments, k),
            f"map@{k}": ap_at_k(ranked, judgments, k),
            f"recall@{k}": recall_at_k(ranked, judgments, k),
        }
        if reference is not None:
            record[f"ann_recall@{k}"] = ann_recall_at_k(
                ranked, reference.get(qid, ()), k
            )
        rows.append(record)
    return pd.DataFrame(rows)


def summarize_metrics(per_query: pd.DataFrame) -> dict[str, float]:
    """Averages all numeric metric columns except query_id."""
    columns = [col for col in per_query.columns if col != "query_id"]
    return {col: float(per_query[col].mean()) for col in columns}


def wilcoxon_test(
    candidate: Sequence[float],
    baseline: Sequence[float],
    *,
    seed: int = SEED,
    n_bootstrap: int = 5000,
    alpha: float = 0.05,
) -> dict[str, float | int]:
    """Runs a paired two-sided Wilcoxon signed-rank test with bootstrap CI.

    Uses zero_method="wilcox" (drops exact zero differences, matching standard
    paired rank testing when many queries have identical top-k lists). Reports
    the matched-pairs rank-biserial correlation as effect size alongside the
    paired bootstrap confidence interval of the mean difference.

    Args:
        candidate: Per-query metric values for the tested system.
        baseline: Per-query metric values for the reference system.
        seed: Random seed for paired bootstrap resampling.
        n_bootstrap: Number of bootstrap replicates.
        alpha: Significance level for the (1 - alpha) confidence interval.

    Returns:
        Dictionary with mean/median difference, CI bounds, rank-biserial
        effect size, Wilcoxon statistic, p-value, and win/loss/tie counts.

    Raises:
        ValueError: Input sequences differ in length or are empty.
    """
    cand = np.asarray(candidate, dtype=np.float64)
    base = np.asarray(baseline, dtype=np.float64)
    if (
        cand.ndim != 1
        or base.ndim != 1
        or len(cand) != len(base)
        or not len(cand)
    ):
        raise ValueError("Candidate and baseline must be non-empty 1D arrays")

    diff = cand - base
    nonzero = diff[diff != 0.0]
    n_improved = int(np.sum(diff > 0.0))
    n_worsened = int(np.sum(diff < 0.0))
    n_tied = int(np.sum(diff == 0.0))

    if len(nonzero) == 0:
        stat = 0.0
        p_value = 1.0
        rank_biserial = 0.0
    else:
        result = stats.wilcoxon(
            diff, zero_method="wilcox", alternative="two-sided"
        )
        stat = float(result.statistic)
        p_value = float(result.pvalue)
        ranks = stats.rankdata(np.abs(nonzero))
        w_pos = float(np.sum(ranks[nonzero > 0.0]))
        w_neg = float(np.sum(ranks[nonzero < 0.0]))
        rank_biserial = (w_pos - w_neg) / (w_pos + w_neg)

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(diff), size=(n_bootstrap, len(diff)))
    boot_means = diff[indices].mean(axis=1)
    ci_low, ci_high = np.quantile(boot_means, [alpha / 2.0, 1.0 - alpha / 2.0])

    return {
        "n_queries": int(len(diff)),
        "mean_diff": float(diff.mean()),
        "median_diff": float(np.median(diff)),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "effect_size_r": float(rank_biserial),
        "statistic": stat,
        "p_value": p_value,
        "n_improved": n_improved,
        "n_worsened": n_worsened,
        "n_tied": n_tied,
    }


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Adjusts p-values with the step-down Holm-Bonferroni procedure."""
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda idx: p_values[idx])
    adjusted = [0.0] * m
    running_max = 0.0
    for step, idx in enumerate(order):
        scaled = min(1.0, p_values[idx] * (m - step))
        running_max = max(running_max, scaled)
        adjusted[idx] = running_max
    return adjusted
