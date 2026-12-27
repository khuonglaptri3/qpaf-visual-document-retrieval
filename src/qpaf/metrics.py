"""Retrieval metrics, paired bootstrap 95% CIs, latency, and L4 GPU cost (§2.7, §3.8)."""
from __future__ import annotations

from collections import defaultdict
import math
from typing import Mapping, Sequence

import numpy as np

L4_USD_PER_SECOND: float = 0.000206


def rank_items(item_ids: Sequence[str], scores: Sequence[float]) -> list[int]:
    """Indices sorted by descending score, tie-breaking by ascending ``item_id`` (§3.8.1)."""
    if len(item_ids) != len(scores):
        raise ValueError("item_ids and scores must have the same length")
    return sorted(range(len(item_ids)), key=lambda i: (-float(scores[i]), item_ids[i]))


def candidate_coverage(candidate_sets: Mapping[str, Sequence[str]], qrels: Mapping[str, Mapping[str, float]]) -> float:
    """Fraction of queries with at least one relevant item in ``C(q)`` (§2.7.1)."""
    if not qrels:
        raise ValueError("qrels must be non-empty")
    hits = sum(
        bool({item for item, g in rels.items() if float(g) > 0} & set(candidate_sets.get(q, ())))
        for q, rels in qrels.items()
    )
    return hits / len(qrels)


def query_metrics(
    ranked_rels: Sequence[float],
    relevant_total_gains: Sequence[float] | int,
    *,
    ks: Sequence[int] = (1, 3, 10),
    graded: bool = False,
) -> dict[str, float]:
    """Compute per-query nDCG@10, MRR@10, Recall@k, and Hit@k (§2.7.1, §3.8.1)."""
    if isinstance(relevant_total_gains, bool):
        raise ValueError("relevant_total_gains must be a positive int or sequence, not bool")
    if isinstance(relevant_total_gains, int):
        if relevant_total_gains < 1:
            raise ValueError("relevant_total_gains must be positive")
        rel_count, ideal = relevant_total_gains, [1.0] * relevant_total_gains
    else:
        pos = sorted((float(g) for g in relevant_total_gains if float(g) > 0), reverse=True)
        if not pos:
            raise ValueError("relevant_total_gains must contain at least one positive gain")
        rel_count, ideal = len(pos), (pos if graded else [1.0] * len(pos))

    gains = [float(r) if graded else (1.0 if float(r) > 0 else 0.0) for r in ranked_rels]
    binary = [1 if float(r) > 0 else 0 for r in ranked_rels]
    idcg10 = sum(g / math.log2(i + 2) for i, g in enumerate(ideal[:10]))
    dcg10 = sum(g / math.log2(i + 2) for i, g in enumerate(gains[:10]))
    first_hit = next((i for i, b in enumerate(binary[:10]) if b), None)

    out = {"ndcg_at_10": dcg10 / idcg10 if idcg10 > 0 else 0.0, "mrr_at_10": 1.0 / (first_hit + 1) if first_hit is not None else 0.0}
    for k in ks:
        hits_k = sum(binary[:k])
        out[f"recall_at_{k}"] = hits_k / rel_count
        out[f"hit_at_{k}"] = 1.0 if hits_k > 0 else 0.0
    return out


def evaluate_rankings(
    rankings: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Mapping[str, float]],
    *,
    ks: Sequence[int] = (1, 3, 10),
    graded: bool = False,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Evaluate ranked lists across all queries in ``qrels`` (missing relevant items score 0)."""
    qids = sorted(qrels)
    if not qids:
        raise ValueError("qrels must be non-empty")
    per_q: dict[str, dict[str, float]] = {}
    for q in qids:
        rel_map = {item: float(g) for item, g in qrels[q].items() if float(g) > 0}
        rels = [rel_map.get(item, 0.0) for item in rankings.get(q, ())]
        per_q[q] = query_metrics(rels, list(rel_map.values()) if graded else len(rel_map), ks=ks, graded=graded)
    agg = {k: sum(per_q[q][k] for q in qids) / len(qids) for k in per_q[qids[0]]}
    return agg, per_q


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
    """Paired mean difference ``A - B``, win/tie/loss, and 95% bootstrap CI (§2.7.2, §3.8.2)."""
    qids = sorted(values_a)
    if not qids or set(qids) != set(values_b) or resamples < 1:
        raise ValueError("values_a and values_b must share non-empty query IDs and resamples >= 1")
    deltas = np.array([float(values_a[q]) - float(values_b[q]) for q in qids], dtype=np.float64)
    if not np.isfinite(deltas).all():
        raise ValueError("Metric values must be finite")

    rng, boot, n_q = np.random.default_rng(seed), np.zeros(resamples, dtype=np.float64), len(qids)
    eff_clusters = {q: q for q in qids} if clusters is None else clusters
    eff_strata = {q: "_all" for q in qids} if strata is None else strata
    if set(eff_clusters) != set(qids) or set(eff_strata) != set(qids):
        raise ValueError("clusters and strata must cover all query IDs")

    unit = (
        "query" if (clusters is None and strata is None)
        else "cluster" if strata is None
        else "stratified_query" if clusters is None
        else "stratified_cluster"
    )

    by_stratum: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i, q in enumerate(qids):
        by_stratum[eff_strata[q]][eff_clusters[q]].append(i)

    for s_name in sorted(by_stratum):
        c_map = by_stratum[s_name]
        c_keys = sorted(c_map)
        c_sums = np.array([deltas[c_map[c]].sum() for c in c_keys], dtype=np.float64)
        c_counts = np.array([len(c_map[c]) for c in c_keys], dtype=np.float64)
        weight, n_c = float(c_counts.sum()) / n_q, len(c_keys)
        if n_c == 1:
            boot += weight * (float(c_sums[0]) / float(c_counts[0]))
        else:
            for start in range(0, resamples, 256):
                batch_n = min(256, resamples - start)
                idx = rng.integers(0, n_c, size=(batch_n, n_c))
                boot[start : start + batch_n] += weight * (c_sums[idx].sum(axis=1) / c_counts[idx].sum(axis=1))

    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "query_count": n_q,
        "mean_delta": float(deltas.mean()),
        "ci95": [float(lo), float(hi)],
        "wtl": {
            "wins": int(np.count_nonzero(deltas > tolerance)),
            "ties": int(np.count_nonzero(np.abs(deltas) <= tolerance)),
            "losses": int(np.count_nonzero(deltas < -tolerance)),
        },
        "bootstrap": {"unit": unit, "resamples": resamples, "seed": seed},
    }


def check_non_inferiority(ci95: Sequence[float], tolerance: float) -> bool:
    """Return True iff lower 95% CI bound ``lo > -tolerance`` (§3.6.2)."""
    if len(ci95) != 2 or not all(math.isfinite(x) for x in (*ci95, tolerance)) or tolerance < 0.0:
        raise ValueError("Valid finite ci95 pair and non-negative tolerance are required")
    return float(ci95[0]) > -float(tolerance)


def replay_latency_summary(
    base_ms: Mapping[str, float],
    qwen_ms: Mapping[str, float],
    called_qwen: Mapping[str, bool],
) -> dict[str, float]:
    """Summarize replay time ``t_replay = t_base + I_Qwen · t_Qwen`` (mean, p50, p95) (§3.8.3)."""
    qids = sorted(base_ms)
    if not qids or not (set(qids) == set(qwen_ms) == set(called_qwen)):
        raise ValueError("base_ms, qwen_ms, and called_qwen must share identical non-empty query IDs")
    base = np.array([float(base_ms[q]) for q in qids], dtype=np.float64)
    qwen = np.array([float(qwen_ms[q]) for q in qids], dtype=np.float64)
    if not (np.isfinite(base).all() and np.isfinite(qwen).all()) or (base < 0.0).any() or (qwen < 0.0).any():
        raise ValueError("Replay latencies must be finite and non-negative")
    times = base + np.where([bool(called_qwen[q]) for q in qids], qwen, 0.0)
    p50, p95 = np.percentile(times, [50.0, 95.0])
    return {"queries": len(qids), "mean_ms": float(times.mean()), "p50_ms": float(p50), "p95_ms": float(p95), "total_s": float(times.sum()) / 1000.0}


def estimate_gpu_cost_per_1k(mean_ms: float, *, rate_usd_per_s: float = L4_USD_PER_SECOND, n_queries: int = 1000) -> float:
    """Estimated GPU cost ``N · (mean_ms / 1000) · rate_L4`` in USD (§3.8.3)."""
    if not (math.isfinite(mean_ms) and math.isfinite(rate_usd_per_s)) or mean_ms < 0 or rate_usd_per_s < 0 or n_queries < 0:
        raise ValueError("mean_ms, rate_usd_per_s, and n_queries must be finite and non-negative")
    return float(n_queries) * (float(mean_ms) / 1000.0) * float(rate_usd_per_s)
