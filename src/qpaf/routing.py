"""Selective routing policies for Qwen3-Reranker-4B (§3.6, §3.7.3).

Report mapping:
- §3.6.1 (Figure 3.8): Score margin ``d(q) = S_(1)(q) - S_(2)(q)`` (`score_margin`)
  and tolerance-constrained minimum-call threshold calibration (`calibrate_margin_threshold`).
- §3.6.2: Margin-ordered call budget replay (`replay_budget_curve`) and matched-budget /
  domain-quota random control (`random_control_replay`).
- §3.7.3 (Figure 3.9): Eight observable routing features (`extract_router_features`) and
  standardized ridge expected-gain router (`RidgeGainRouter`).
"""
from __future__ import annotations

from collections import defaultdict
import math
from typing import Mapping, Sequence

import numpy as np

ROUTER_FEATURES: tuple[str, ...] = (
    "query_words",
    "candidate_count",
    "bge_top_gap",
    "fusion_present",
    "fusion_top_gap",
    "bge_fusion_top_disagreement",
    "mean_ocr_words",
    "empty_ocr_fraction",
)


def score_margin(scores: Sequence[float]) -> float:
    """Compute top-two score gap ``d(q) = S_(1)(q) - S_(2)(q)`` (§3.6.1).

    Returns ``0.0`` when fewer than two candidates are present.
    """
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("scores must be 1D")
    if arr.size < 2:
        return 0.0
    if not np.isfinite(arr).all():
        raise ValueError("scores must be finite")
    top2 = np.sort(arr)[-2:]
    return float(top2[1] - top2[0])


def calibrate_margin_threshold(
    margins: Mapping[str, float],
    full_ndcg: Mapping[str, float],
    base_ndcg: Mapping[str, float],
    full_hit1: Mapping[str, float],
    base_hit1: Mapping[str, float],
    *,
    tol_ndcg: float = 0.005,
    tol_hit1: float = 0.01,
) -> dict:
    """Select minimum-call feasible margin threshold ``τ*`` on the calibration set (§3.6.1).

    Routes query ``q`` to Qwen4B iff ``d(q) < τ``. Tests all midpoints between consecutive
    distinct sorted margins plus extremes ``(-inf, +inf)``, selecting the threshold with
    fewest calls among those satisfying ``N(τ) >= N_full - tol_ndcg`` and
    ``H(τ) >= H_full - tol_hit1``.
    """
    qids = sorted(margins)
    if not qids or not (set(qids) == set(full_ndcg) == set(base_ndcg) == set(full_hit1) == set(base_hit1)):
        raise ValueError("All metric maps must share identical non-empty query IDs")
    if not (math.isfinite(tol_ndcg) and math.isfinite(tol_hit1)) or tol_ndcg < 0.0 or tol_hit1 < 0.0:
        raise ValueError("tol_ndcg and tol_hit1 must be finite and non-negative")

    n = len(qids)
    m_arr = np.array([float(margins[q]) for q in qids], dtype=np.float64)
    fn = np.array([float(full_ndcg[q]) for q in qids], dtype=np.float64)
    bn = np.array([float(base_ndcg[q]) for q in qids], dtype=np.float64)
    fh = np.array([float(full_hit1[q]) for q in qids], dtype=np.float64)
    bh = np.array([float(base_hit1[q]) for q in qids], dtype=np.float64)
    if not all(np.isfinite(arr).all() for arr in (m_arr, fn, bn, fh, bh)):
        raise ValueError("margins and metric values must all be finite")

    n_full = float(fn.mean())
    h_full = float(fh.mean())

    distinct = sorted(set(float(x) for x in m_arr))
    candidates: list[float] = [-math.inf]
    for a, b in zip(distinct, distinct[1:]):
        candidates.append(0.5 * (a + b))
    candidates.append(math.inf)

    best: dict | None = None
    for tau in candidates:
        routed = m_arr < tau
        calls = int(routed.sum())
        mean_n = float(np.where(routed, fn, bn).mean())
        mean_h = float(np.where(routed, fh, bh).mean())
        if mean_n >= n_full - tol_ndcg - 1e-12 and mean_h >= h_full - tol_hit1 - 1e-12:
            if best is None or calls < best["calls"]:
                best = {
                    "threshold": float(tau),
                    "calls": calls,
                    "call_rate": calls / n,
                    "mean_ndcg": mean_n,
                    "mean_hit1": mean_h,
                    "delta_ndcg": mean_n - n_full,
                    "delta_hit1": mean_h - h_full,
                }
    assert best is not None  # +inf always calls all queries and matches full metrics
    return best


def replay_budget_curve(
    margins: Mapping[str, float],
    full_metrics: Mapping[str, float],
    base_metrics: Mapping[str, float],
    *,
    budgets: Sequence[int] | None = None,
) -> list[dict]:
    """Replay margin-ordered Qwen4B routing over call budgets ``B`` (§3.6.2).

    Queries are ordered by increasing margin ``d(q)``, breaking ties by ascending ``query_id``.
    """
    qids = sorted(margins)
    if not qids or not (set(qids) == set(full_metrics) == set(base_metrics)):
        raise ValueError("margins, full_metrics, and base_metrics must share identical non-empty query IDs")
    order = sorted(qids, key=lambda q: (float(margins[q]), q))
    n = len(order)
    budget_list = list(range(n + 1)) if budgets is None else [int(b) for b in budgets]

    base_total = sum(float(base_metrics[q]) for q in order)
    gains = np.array([float(full_metrics[q]) - float(base_metrics[q]) for q in order], dtype=np.float64)
    prefix_gains = np.concatenate(([0.0], np.cumsum(gains)))

    curve = []
    for b in budget_list:
        if b < 0 or b > n:
            raise ValueError(f"budget {b} out of range [0, {n}]")
        mean_val = (base_total + float(prefix_gains[b])) / n
        curve.append({"budget": b, "call_rate": b / n, "mean_metric": mean_val})
    return curve


def random_control_replay(
    full_metrics: Mapping[str, float],
    base_metrics: Mapping[str, float],
    budget: int,
    *,
    draws: int = 1000,
    seed: int = 20261209,
    domains: Mapping[str, str] | None = None,
) -> dict:
    """Evaluate uniform random query selection at matched total or per-domain budget (§3.6.2)."""
    qids = sorted(full_metrics)
    if not qids or set(qids) != set(base_metrics):
        raise ValueError("full_metrics and base_metrics must share identical non-empty query IDs")
    n = len(qids)
    if budget < 0 or budget > n:
        raise ValueError(f"budget {budget} out of range [0, {n}]")
    if draws < 1:
        raise ValueError("draws must be positive")

    rng = np.random.default_rng(seed)
    base_arr = np.array([float(base_metrics[q]) for q in qids], dtype=np.float64)
    gain_arr = np.array([float(full_metrics[q]) - float(base_metrics[q]) for q in qids], dtype=np.float64)
    base_sum = float(base_arr.sum())

    if domains is None:
        means = np.empty(draws, dtype=np.float64)
        for d in range(draws):
            chosen = rng.choice(n, size=budget, replace=False) if budget > 0 else np.empty(0, dtype=np.intp)
            means[d] = (base_sum + float(gain_arr[chosen].sum())) / n
    else:
        if set(domains) != set(qids):
            raise ValueError("domains must cover the exact same query IDs")
        groups: dict[str, list[int]] = defaultdict(list)
        for idx, q in enumerate(qids):
            groups[domains[q]].append(idx)
        ordered_domains = sorted(groups)
        frac = budget / n
        quotas = {dom: int(math.floor(frac * len(groups[dom]))) for dom in ordered_domains}
        remainder = budget - sum(quotas.values())
        # Allocate any rounding remainder deterministically by largest fractional part
        by_rem = sorted(
            ordered_domains,
            key=lambda dom: (-(frac * len(groups[dom]) - quotas[dom]), dom),
        )
        for dom in by_rem[:remainder]:
            quotas[dom] += 1

        means = np.empty(draws, dtype=np.float64)
        for d in range(draws):
            added = 0.0
            for dom in ordered_domains:
                k_dom = quotas[dom]
                if k_dom > 0:
                    pool = groups[dom]
                    chosen = rng.choice(pool, size=k_dom, replace=False)
                    added += float(gain_arr[chosen].sum())
            means[d] = (base_sum + added) / n

    return {
        "budget": budget,
        "call_rate": budget / n,
        "mean_metric": float(means.mean()),
        "std_metric": float(means.std(ddof=1)) if draws > 1 else 0.0,
        "draws": draws,
    }


def extract_router_features(
    query_text: str,
    page_texts: Sequence[str],
    bge_scores: Sequence[float],
    fusion_scores: Sequence[float] | None = None,
) -> np.ndarray:
    """Compute the 8 observable features ``f_route(q)`` for expected-gain routing (§3.7.3)."""
    n_cand = len(page_texts)
    if n_cand == 0 or len(bge_scores) != n_cand:
        raise ValueError("page_texts and bge_scores must be non-empty and aligned")
    bge = np.asarray(bge_scores, dtype=np.float64)
    bge_top_idx = int(np.argmax(bge))
    bge_gap = score_margin(bge)

    if fusion_scores is not None:
        if len(fusion_scores) != n_cand:
            raise ValueError("fusion_scores must align with page_texts")
        fused = np.asarray(fusion_scores, dtype=np.float64)
        fusion_present = 1.0
        fusion_gap = score_margin(fused)
        disagreement = float(int(bge_top_idx != int(np.argmax(fused))))
    else:
        fusion_present = 0.0
        fusion_gap = 0.0
        disagreement = 0.0

    word_counts = [len(text.split()) for text in page_texts]
    mean_ocr = float(np.mean(word_counts))
    empty_frac = float(sum(1 for c in word_counts if c == 0) / n_cand)

    return np.array(
        [
            float(len(query_text.split())),
            float(n_cand),
            bge_gap,
            fusion_present,
            fusion_gap,
            disagreement,
            mean_ocr,
            empty_frac,
        ],
        dtype=np.float64,
    )


class RidgeGainRouter:
    """Standardized ridge regression router predicting Qwen4B nDCG@10 gain over BGE (§3.7.3).

    Minimizes ``sum_q (y(q) - (β_0 + β^T f_route(q)))^2 + α ||β||_2^2`` (intercept unpenalized)
    and routes a query to Qwen4B iff ``Δ(q) - η · t_Qwen > 0``.
    """

    def __init__(self, alpha: float = 1.0):
        if not math.isfinite(alpha) or alpha <= 0.0:
            raise ValueError("alpha must be finite and positive")
        self.alpha = float(alpha)
        self.means: np.ndarray | None = None
        self.scales: np.ndarray | None = None
        self.intercept: float = 0.0
        self.coef: np.ndarray | None = None
        self.mean_qwen_ms: float = 0.0

    def fit(self, X: np.ndarray, y: Sequence[float], *, mean_qwen_ms: float = 0.0) -> "RidgeGainRouter":
        features = np.asarray(X, dtype=np.float64)
        targets = np.asarray(y, dtype=np.float64)
        if features.ndim != 2 or targets.ndim != 1 or features.shape[0] != targets.shape[0] or features.shape[0] == 0:
            raise ValueError("X [N, D] and y [N] must be non-empty and aligned")
        if not np.isfinite(features).all() or not np.isfinite(targets).all():
            raise ValueError("X and y must be finite")

        means = features.mean(axis=0)
        scales = features.std(axis=0)
        scales = np.where(scales > 0.0, scales, 1.0)
        Z = (features - means) / scales

        intercept = float(targets.mean())
        y_centered = targets - intercept
        gram = Z.T @ Z + self.alpha * np.eye(Z.shape[1], dtype=np.float64)
        rhs = Z.T @ y_centered

        self.means = means
        self.scales = scales
        self.intercept = intercept
        self.coef = np.linalg.solve(gram, rhs)
        self.mean_qwen_ms = float(mean_qwen_ms)
        return self

    def predict_gain(self, X: np.ndarray) -> np.ndarray:
        if self.coef is None or self.means is None or self.scales is None:
            raise RuntimeError("RidgeGainRouter must be fitted before calling predict_gain")
        features = np.asarray(X, dtype=np.float64)
        Z = (features - self.means) / self.scales
        return self.intercept + Z @ self.coef

    def should_call_qwen(self, X: np.ndarray, *, eta: float = 0.0) -> np.ndarray:
        """Return bool array marking queries where ``Δ(q) - η · t_Qwen > 0`` (§3.6.1, §3.7.3)."""
        if not math.isfinite(eta) or eta < 0.0:
            raise ValueError("eta must be finite and non-negative")
        return (self.predict_gain(X) - eta * self.mean_qwen_ms) > 0.0
