"""Selective Qwen4B routing: score-margin τ*, budget replay, and Ridge router (§3.6, §3.7.3)."""
from __future__ import annotations

from collections import defaultdict
import math
from typing import Mapping, Sequence

import numpy as np

ROUTER_FEATURES: tuple[str, ...] = (
    "query_words", "candidate_count", "bge_top_gap", "fusion_present",
    "fusion_top_gap", "bge_fusion_top_disagreement", "mean_ocr_words", "empty_ocr_fraction",
)


def score_margin(scores: Sequence[float]) -> float:
    """Top-two score gap ``d(q) = S_(1)(q) - S_(2)(q)``; returns ``0.0`` if ``< 2`` items (§3.6.1)."""
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 1 or (arr.size and not np.isfinite(arr).all()):
        raise ValueError("scores must be a finite 1D array")
    if arr.size < 2:
        return 0.0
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
    """Choose minimum-call threshold ``τ*`` (route iff ``d(q) < τ*``) within tolerances (§3.6.1)."""
    qids = sorted(margins)
    if not qids or not (set(qids) == set(full_ndcg) == set(base_ndcg) == set(full_hit1) == set(base_hit1)):
        raise ValueError("All metric maps must share identical non-empty query IDs")
    if not (math.isfinite(tol_ndcg) and math.isfinite(tol_hit1)) or tol_ndcg < 0.0 or tol_hit1 < 0.0:
        raise ValueError("tol_ndcg and tol_hit1 must be finite and non-negative")

    m_arr = np.array([float(margins[q]) for q in qids], dtype=np.float64)
    fn, bn = np.array([float(full_ndcg[q]) for q in qids]), np.array([float(base_ndcg[q]) for q in qids])
    fh, bh = np.array([float(full_hit1[q]) for q in qids]), np.array([float(base_hit1[q]) for q in qids])
    if not all(np.isfinite(a).all() for a in (m_arr, fn, bn, fh, bh)):
        raise ValueError("margins and metric values must all be finite")

    n_full, h_full = float(fn.mean()), float(fh.mean())
    uniq = sorted(set(float(x) for x in m_arr))
    candidates = [-math.inf, *(0.5 * (a + b) for a, b in zip(uniq, uniq[1:])), math.inf]

    best: dict | None = None
    for tau in candidates:
        routed = m_arr < tau
        calls = int(routed.sum())
        mean_n, mean_h = float(np.where(routed, fn, bn).mean()), float(np.where(routed, fh, bh).mean())
        if mean_n >= n_full - tol_ndcg - 1e-12 and mean_h >= h_full - tol_hit1 - 1e-12:
            if best is None or calls < best["calls"]:
                best = {"threshold": float(tau), "calls": calls, "call_rate": calls / len(qids),
                        "mean_ndcg": mean_n, "mean_hit1": mean_h, "delta_ndcg": mean_n - n_full, "delta_hit1": mean_h - h_full}
    assert best is not None
    return best


def replay_budget_curve(
    margins: Mapping[str, float],
    full_metrics: Mapping[str, float],
    base_metrics: Mapping[str, float],
    *,
    budgets: Sequence[int] | None = None,
) -> list[dict]:
    """Replay margin-ordered routing (ascending ``d(q)``, tie-break ``query_id``) (§3.6.2)."""
    qids = sorted(margins)
    if not qids or not (set(qids) == set(full_metrics) == set(base_metrics)):
        raise ValueError("margins, full_metrics, and base_metrics must share identical query IDs")
    order = sorted(qids, key=lambda q: (float(margins[q]), q))
    n = len(order)
    base_sum = sum(float(base_metrics[q]) for q in order)
    prefix = np.concatenate(([0.0], np.cumsum([float(full_metrics[q]) - float(base_metrics[q]) for q in order])))
    budget_list = list(range(n + 1)) if budgets is None else [int(b) for b in budgets]
    if any(b < 0 or b > n for b in budget_list):
        raise ValueError(f"budget out of range [0, {n}]")
    return [{"budget": b, "call_rate": b / n, "mean_metric": (base_sum + float(prefix[b])) / n} for b in budget_list]


def random_control_replay(
    full_metrics: Mapping[str, float],
    base_metrics: Mapping[str, float],
    budget: int,
    *,
    draws: int = 1000,
    seed: int = 20261209,
    domains: Mapping[str, str] | None = None,
) -> dict:
    """Uniform random selection control at matched total or domain-proportional budget (§3.6.2)."""
    qids = sorted(full_metrics)
    n = len(qids)
    if not qids or set(qids) != set(base_metrics) or not (0 <= budget <= n) or draws < 1:
        raise ValueError("Invalid metrics, budget, or draws")

    rng = np.random.default_rng(seed)
    base_sum = sum(float(base_metrics[q]) for q in qids)
    gains = np.array([float(full_metrics[q]) - float(base_metrics[q]) for q in qids], dtype=np.float64)

    if domains is None:
        means = np.array([(base_sum + (float(gains[rng.choice(n, budget, replace=False)].sum()) if budget else 0.0)) / n for _ in range(draws)])
    else:
        if set(domains) != set(qids):
            raise ValueError("domains must cover the exact same query IDs")
        groups: dict[str, list[int]] = defaultdict(list)
        for idx, q in enumerate(qids):
            groups[domains[q]].append(idx)
        doms, frac = sorted(groups), budget / n
        quotas = {d: int(math.floor(frac * len(groups[d]))) for d in doms}
        for d in sorted(doms, key=lambda dom: (-(frac * len(groups[dom]) - quotas[dom]), dom))[: budget - sum(quotas.values())]:
            quotas[d] += 1
        means = np.array([
            (base_sum + sum(float(gains[rng.choice(groups[d], quotas[d], replace=False)].sum()) for d in doms if quotas[d] > 0)) / n
            for _ in range(draws)
        ])

    return {"budget": budget, "call_rate": budget / n, "mean_metric": float(means.mean()),
            "std_metric": float(means.std(ddof=1)) if draws > 1 else 0.0, "draws": draws}


def extract_router_features(
    query_text: str,
    page_texts: Sequence[str],
    bge_scores: Sequence[float],
    fusion_scores: Sequence[float] | None = None,
) -> np.ndarray:
    """8 observable features ``f_route(q)`` for expected-gain routing (§3.7.3)."""
    n_cand = len(page_texts)
    if n_cand == 0 or len(bge_scores) != n_cand:
        raise ValueError("page_texts and bge_scores must be non-empty and aligned")
    bge = np.asarray(bge_scores, dtype=np.float64)
    if fusion_scores is not None:
        if len(fusion_scores) != n_cand:
            raise ValueError("fusion_scores must align with page_texts")
        fused = np.asarray(fusion_scores, dtype=np.float64)
        f_present, f_gap, disagree = 1.0, score_margin(fused), float(int(np.argmax(bge)) != int(np.argmax(fused)))
    else:
        f_present = f_gap = disagree = 0.0

    word_counts = [len(t.split()) for t in page_texts]
    return np.array([
        float(len(query_text.split())), float(n_cand), score_margin(bge),
        f_present, f_gap, disagree, float(np.mean(word_counts)),
        sum(c == 0 for c in word_counts) / n_cand,
    ], dtype=np.float64)


class RidgeGainRouter:
    """Standardized Ridge router: call Qwen4B iff ``Δ(q) - η · t_Qwen > 0`` (§3.7.3, Fig. 3.9)."""

    def __init__(self, alpha: float = 1.0):
        if not math.isfinite(alpha) or alpha <= 0.0:
            raise ValueError("alpha must be finite and positive")
        self.alpha, self.intercept, self.mean_qwen_ms = float(alpha), 0.0, 0.0
        self.means = self.scales = self.coef = None

    def fit(self, X: np.ndarray, y: Sequence[float], *, mean_qwen_ms: float = 0.0) -> "RidgeGainRouter":
        feats, targets = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)
        if feats.ndim != 2 or targets.ndim != 1 or feats.shape[0] != targets.shape[0] or feats.shape[0] == 0:
            raise ValueError("X [N, D] and y [N] must be non-empty and aligned")
        if not (np.isfinite(feats).all() and np.isfinite(targets).all()):
            raise ValueError("X and y must be finite")
        self.means = feats.mean(axis=0)
        std = feats.std(axis=0)
        self.scales = np.where(std > 0.0, std, 1.0)
        Z = (feats - self.means) / self.scales
        self.intercept = float(targets.mean())
        self.coef = np.linalg.solve(Z.T @ Z + self.alpha * np.eye(Z.shape[1]), Z.T @ (targets - self.intercept))
        self.mean_qwen_ms = float(mean_qwen_ms)
        return self

    def predict_gain(self, X: np.ndarray) -> np.ndarray:
        if self.coef is None or self.means is None or self.scales is None:
            raise RuntimeError("RidgeGainRouter must be fitted before calling predict_gain")
        return self.intercept + ((np.asarray(X, dtype=np.float64) - self.means) / self.scales) @ self.coef

    def should_call_qwen(self, X: np.ndarray, *, eta: float = 0.0) -> np.ndarray:
        if not math.isfinite(eta) or eta < 0.0:
            raise ValueError("eta must be finite and non-negative")
        return (self.predict_gain(X) - eta * self.mean_qwen_ms) > 0.0
