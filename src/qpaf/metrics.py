"""Retrieval metrics, paired bootstrap confidence intervals, latency, and GPU cost.

Report mapping:
- §2.7.1 (Table 2.1) & §3.8.1: Candidate coverage, Recall@k, Hit@k, MRR@10, and nDCG@10.
- §2.7.2 & §3.8.2: Mean paired differences, win/tie/loss, 10,000-replicate query and
  stratified document-cluster bootstrap 95% CIs, and non-inferiority checks.
- §2.7.3 & §3.8.3: Replay latency summary (`t_base + I_Qwen * t_Qwen`) and Modal L4 GPU
  cost per 1,000 queries (`L4_USD_PER_SECOND = 0.000206`).
"""
from __future__ import annotations

from collections import defaultdict
import math
from typing import Mapping, Sequence

import numpy as np

L4_USD_PER_SECOND: float = 0.000206


def rank_items(item_ids: Sequence[str], scores: Sequence[float]) -> list[int]:
    """Return item indices ordered by descending score, tie-breaking by ascending ``item_id`` (§3.8.1)."""
    if len(item_ids) != len(scores):
        raise ValueError("item_ids and scores must have the same length")
    return sorted(range(len(item_ids)), key=lambda i: (-float(scores[i]), item_ids[i]))


def candidate_coverage(
    candidate_sets: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Mapping[str, float]],
) -> float:
    """Fraction of queries whose candidate pool contains at least one relevant item (§2.7.1)."""
    qids = sorted(qrels)
    if not qids:
        raise ValueError("qrels must be non-empty")
    hits = 0
    for qid in qids:
        relevant = {item for item, grade in qrels[qid].items() if float(grade) > 0.0}
        candidates = set(candidate_sets.get(qid, ()))
        if relevant & candidates:
            hits += 1
    return hits / len(qids)


def query_metrics(
    ranked_rels: Sequence[float],
    relevant_total_gains: Sequence[float] | int,
    *,
    ks: Sequence[int] = (1, 3, 10),
    graded: bool = False,
) -> dict[str, float]:
    """Compute per-query nDCG@10, MRR@10, Recall@k, and Hit@k (§2.7.1, §3.8.1).

    Args:
        ranked_rels: Relevance grades in ranked order (positive values are relevant).
        relevant_total_gains: Either total count of binary relevant items (int) or
            sequence of all positive relevance grades for the query (for IDCG).
        ks: Cutoffs for Recall@k and Hit@k.
        graded: If True, DCG uses raw linear gain values; otherwise binary 0/1 indicator.
    """
    if isinstance(relevant_total_gains, bool):
        raise ValueError("relevant_total_gains must be a positive int or sequence of grades, not bool")
    if isinstance(relevant_total_gains, int):
        if relevant_total_gains < 1:
            raise ValueError("relevant_total_gains must be positive")
        relevant_count = relevant_total_gains
        ideal_gains = [1.0] * relevant_count
    else:
        raw_ideal = sorted((float(g) for g in relevant_total_gains if float(g) > 0.0), reverse=True)
        if not raw_ideal:
            raise ValueError("relevant_total_gains must contain at least one positive gain")
        relevant_count = len(raw_ideal)
        ideal_gains = raw_ideal if graded else [1.0] * relevant_count

    gains = [float(r) if graded else (1.0 if float(r) > 0.0 else 0.0) for r in ranked_rels]
    binary = [1 if float(r) > 0.0 else 0 for r in ranked_rels]

    idcg10 = sum(g / math.log2(i + 2) for i, g in enumerate(ideal_gains[:10]))
    dcg10 = sum(g / math.log2(i + 2) for i, g in enumerate(gains[:10]))
    first_hit = next((i for i, b in enumerate(binary[:10]) if b), None)

    out: dict[str, float] = {
        "ndcg_at_10": (dcg10 / idcg10) if idcg10 > 0.0 else 0.0,
        "mrr_at_10": (1.0 / (first_hit + 1)) if first_hit is not None else 0.0,
    }
    for k in ks:
        hits_k = sum(binary[:k])
        out[f"recall_at_{k}"] = hits_k / relevant_count
        out[f"hit_at_{k}"] = 1.0 if hits_k > 0 else 0.0
    return out


def evaluate_rankings(
    rankings: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Mapping[str, float]],
    *,
    ks: Sequence[int] = (1, 3, 10),
    graded: bool = False,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Evaluate ranked item lists across all queries in ``qrels`` (§3.8.1).

    Queries with known relevant items but no relevant candidate stay in the evaluation
    and receive zero.
    """
    qids = sorted(qrels)
    if not qids:
        raise ValueError("qrels must be non-empty")
    per_query: dict[str, dict[str, float]] = {}
    for qid in qids:
        rel_map = {item: float(grade) for item, grade in qrels[qid].items() if float(grade) > 0.0}
        ranked_items = rankings.get(qid, ())
        ranked_rels = [rel_map.get(item, 0.0) for item in ranked_items]
        total_spec: Sequence[float] | int = list(rel_map.values()) if graded else len(rel_map)
        per_query[qid] = query_metrics(ranked_rels, total_spec, ks=ks, graded=graded)

    metric_names = list(per_query[qids[0]].keys())
    aggregate = {
        name: float(sum(per_query[q][name] for q in qids) / len(qids))
        for name in metric_names
    }
    return aggregate, per_query


def paired_bootstrap_ci(
    values_a: Mapping[str, float],
    values_b: Mapping[str, float],
    *,
    clusters: Mapping[str, str] | None = None,
    strata: Mapping[str, str] | None = None,
    resamples: int = 10_000,
    seed: int = 20260820,
    tolerance: float = 1e-12,
) -> dict:
    """Compute paired mean difference ``A - B``, win/tie/loss, and 95% bootstrap CI (§2.7.2, §3.8.2).

    Supports:
    - Query-level resampling (``clusters=None, strata=None``)
    - Document-cluster resampling (``clusters`` provided, ``strata=None``)
    - Stratified document-cluster resampling (``clusters`` and ``strata`` provided); a stratum
      containing a single cluster contributes that cluster deterministically to every replicate.
    """
    qids = sorted(values_a)
    if not qids or set(qids) != set(values_b):
        raise ValueError("values_a and values_b must cover identical non-empty query IDs")
    if resamples < 1:
        raise ValueError("resamples must be positive")

    deltas = np.array([float(values_a[q]) - float(values_b[q]) for q in qids], dtype=np.float64)
    if not np.isfinite(deltas).all():
        raise ValueError("Metric values must be finite")

    wins = int(np.count_nonzero(deltas > tolerance))
    ties = int(np.count_nonzero(np.abs(deltas) <= tolerance))
    losses = int(np.count_nonzero(deltas < -tolerance))

    rng = np.random.default_rng(seed)
    boot = np.empty(resamples, dtype=np.float64)
    n_queries = len(qids)

    if clusters is None and strata is None:
        unit = "query"
        for start in range(0, resamples, 256):
            batch_n = min(256, resamples - start)
            idx = rng.integers(0, n_queries, size=(batch_n, n_queries))
            boot[start : start + batch_n] = deltas[idx].mean(axis=1)
    elif strata is None:
        unit = "cluster"
        if set(clusters) != set(qids):
            raise ValueError("clusters must cover all query IDs")
        by_cluster: dict[str, list[int]] = defaultdict(list)
        for i, q in enumerate(qids):
            by_cluster[clusters[q]].append(i)
        c_keys = sorted(by_cluster)
        c_sums = np.array([deltas[by_cluster[c]].sum() for c in c_keys], dtype=np.float64)
        c_counts = np.array([len(by_cluster[c]) for c in c_keys], dtype=np.float64)
        n_c = len(c_keys)
        for start in range(0, resamples, 256):
            batch_n = min(256, resamples - start)
            idx = rng.integers(0, n_c, size=(batch_n, n_c))
            boot[start : start + batch_n] = c_sums[idx].sum(axis=1) / c_counts[idx].sum(axis=1)
    else:
        effective_clusters = {q: q for q in qids} if clusters is None else clusters
        unit = "stratified_query" if clusters is None else "stratified_cluster"
        if set(effective_clusters) != set(qids) or set(strata) != set(qids):
            raise ValueError("clusters and strata must cover all query IDs")
        by_stratum_cluster: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
        for i, q in enumerate(qids):
            by_stratum_cluster[strata[q]][effective_clusters[q]].append(i)

        stratum_names = sorted(by_stratum_cluster)
        stratum_weights = []
        stratum_arrays = []
        for s_name in stratum_names:
            c_map = by_stratum_cluster[s_name]
            c_keys = sorted(c_map)
            c_sums = np.array([deltas[c_map[c]].sum() for c in c_keys], dtype=np.float64)
            c_counts = np.array([len(c_map[c]) for c in c_keys], dtype=np.float64)
            stratum_weights.append(float(c_counts.sum()) / n_queries)
            stratum_arrays.append((c_sums, c_counts))

        boot.fill(0.0)
        for weight, (c_sums, c_counts) in zip(stratum_weights, stratum_arrays):
            n_c = len(c_sums)
            if n_c == 1:
                boot += weight * (float(c_sums[0]) / float(c_counts[0]))
            else:
                for start in range(0, resamples, 256):
                    batch_n = min(256, resamples - start)
                    idx = rng.integers(0, n_c, size=(batch_n, n_c))
                    boot[start : start + batch_n] += weight * (c_sums[idx].sum(axis=1) / c_counts[idx].sum(axis=1))

    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "query_count": n_queries,
        "mean_delta": float(deltas.mean()),
        "ci95": [float(lo), float(hi)],
        "wtl": {"wins": wins, "ties": ties, "losses": losses},
        "bootstrap": {"unit": unit, "resamples": resamples, "seed": seed},
    }


def check_non_inferiority(ci95: Sequence[float], tolerance: float) -> bool:
    """Return True iff the lower 95% CI bound strictly exceeds ``-tolerance`` (§3.6.2)."""
    if len(ci95) != 2 or not (math.isfinite(ci95[0]) and math.isfinite(ci95[1])):
        raise ValueError("ci95 must be a pair of finite numbers")
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tolerance must be finite and non-negative")
    return float(ci95[0]) > -float(tolerance)


def replay_latency_summary(
    t_base_ms: Mapping[str, float],
    t_qwen_ms: Mapping[str, float],
    called_qwen: Mapping[str, bool],
) -> dict[str, float]:
    """Compute mean, p50, and p95 latency for ``t_replay(q) = t_base(q) + I_Qwen(q) * t_Qwen(q)`` (§3.8.3)."""
    qids = sorted(t_base_ms)
    if not qids or not (set(qids) == set(t_qwen_ms) == set(called_qwen)):
        raise ValueError("t_base_ms, t_qwen_ms, and called_qwen must share identical non-empty query IDs")
    replayed = np.empty(len(qids), dtype=np.float64)
    for i, q in enumerate(qids):
        tb = float(t_base_ms[q])
        tq = float(t_qwen_ms[q])
        if not (math.isfinite(tb) and math.isfinite(tq)) or tb < 0.0 or tq < 0.0:
            raise ValueError(f"Query {q}: latencies must be finite and non-negative")
        replayed[i] = tb + (tq if bool(called_qwen[q]) else 0.0)
    p50, p95 = np.percentile(replayed, [50.0, 95.0])
    return {
        "mean_ms": float(replayed.mean()),
        "p50_ms": float(p50),
        "p95_ms": float(p95),
    }


def estimate_gpu_cost_per_1k(mean_ms: float, rate_usd_per_s: float = L4_USD_PER_SECOND) -> float:
    """Estimate GPU cost in USD per 1,000 queries: ``1000 * (mean_ms / 1000) * rate`` (§3.8.3)."""
    if not (math.isfinite(mean_ms) and math.isfinite(rate_usd_per_s)) or mean_ms < 0.0 or rate_usd_per_s < 0.0:
        raise ValueError("mean_ms and rate_usd_per_s must be finite and non-negative")
    return float(1000.0 * (mean_ms / 1000.0) * rate_usd_per_s)
