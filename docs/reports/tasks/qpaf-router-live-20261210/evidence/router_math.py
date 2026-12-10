"""Pure-math threshold selection, random/AURC baselines, Williams 8x8 schedule, bootstrap & verdicts."""

from __future__ import annotations

import hashlib
import math
import random
import re
from numbers import Real
from typing import Any, Sequence

ARMS: tuple[str, ...] = (
    "static_0",
    "qpaf_sa_0",
    "static_router_25pct",
    "qpaf_sa_router_25pct",
    "static_router_tol",
    "qpaf_sa_router_tol",
    "static_100",
    "qpaf_sa_100",
)

DEFAULT_LAMBDA_TRANSFER: float = 0.8
DEFAULT_TOP_K: int = 20
DEFAULT_CHANNEL_DEPTH: int = 200
DEFAULT_TOL_NDCG10: float = -0.005
DEFAULT_TOL_HIT1: float = -0.01
DEFAULT_BOOTSTRAP_DRAWS: int = 10_000
DEFAULT_BOOTSTRAP_SEED: int = 20261209
DEFAULT_MC_RANDOM_DRAWS: int = 1_000
DEFAULT_WILLIAMS_SEED: int = 20261210
TIE_TOL: float = 1e-12

METRIC_NAMES: tuple[str, ...] = ("ndcg10", "hit1", "hit3", "recall1", "recall20")
DOMAIN_CANONICAL_ORDER: tuple[str, ...] = ("physics", "energy")
RIDGE_FEATURE_NAMES: tuple[str, ...] = (
    "gap_fused",
    "gap_bm25",
    "gap_dense",
    "gap_visual",
    "max_bm25",
    "max_dense",
    "max_visual",
    "mean_disagreement_bm25_dense_top20",
    "mean_disagreement_bm25_visual_top20",
    "mean_disagreement_dense_visual_top20",
    "norm_query_length",
)


def _validate_finite_real(value: Any, name: str) -> float:
    """Validate that `value` is a finite real scalar (excluding bool)."""
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _validate_non_bool_int(value: Any, name: str, *, minimum: int = 0) -> int:
    """Validate that `value` is a non-boolean integer >= `minimum`."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return int(value)


def _validate_float_array(
    values: Sequence[float] | Any,
    name: str,
    *,
    expected_len: int | None = None,
    allow_empty: bool = False,
) -> Any:
    """Convert `values` to a validated 1D finite float64 NumPy array."""
    import numpy as np

    raw_list = list(values) if not isinstance(values, np.ndarray) else values
    if not isinstance(values, np.ndarray):
        for idx, item in enumerate(raw_list):
            _validate_finite_real(item, f"{name}[{idx}]")
    arr = np.asarray(raw_list, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}")
    if not allow_empty and len(arr) == 0:
        raise ValueError(f"{name} must not be empty")
    if expected_len is not None and len(arr) != expected_len:
        raise ValueError(f"{name} length {len(arr)} != expected {expected_len}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _validate_lambda(lam: float) -> float:
    """Validate blending coefficient `lam` lies in [0.0, 1.0]."""
    lam_f = _validate_finite_real(lam, "lam")
    if lam_f < 0.0 or lam_f > 1.0:
        raise ValueError(f"lam must lie in [0.0, 1.0], got {lam!r}")
    return lam_f


def _domain_rng_seed(base_seed: int, domain: str) -> int:
    """Derive a deterministic per-domain RNG seed independent of dict key order."""
    digest = hashlib.sha256(f"{int(base_seed)}::{domain}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def _ordered_domains(domains: Sequence[str]) -> list[str]:
    """Order domains canonically (`physics`, `energy`, then sorted others)."""
    name_set = set(domains)
    ordered = [d for d in DOMAIN_CANONICAL_ORDER if d in name_set]
    ordered.extend(sorted(name_set - set(ordered)))
    return ordered


def minmax(values: Any) -> Any:
    """Min-max normalize `values` along axis 0 into [0, 1]; constant columns map to 0.0."""
    import numpy as np

    arr = np.asarray(values, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("minmax received non-finite values")
    if arr.size == 0:
        return arr.copy()
    low = arr.min(axis=0)
    high = arr.max(axis=0)
    span = high - low
    return (arr - low) / np.where(span > 0.0, span, 1.0)


def ordered_positions(page_ids: Sequence[str], scores: Sequence[float] | Any) -> Any:
    """Return indices ordered by score descending, breaking ties by UTF-8 page_id ascending."""
    import numpy as np

    scores_arr = _validate_float_array(scores, "scores", expected_len=len(page_ids), allow_empty=True)
    if not page_ids:
        return np.empty(0, dtype=np.intp)
    order = sorted(
        range(len(page_ids)),
        key=lambda i: (-float(scores_arr[i]), page_ids[i].encode("utf-8")),
    )
    return np.asarray(order, dtype=np.intp)


def top_k_pages(
    page_ids: Sequence[str],
    scores: Sequence[float] | Any,
    k: int = DEFAULT_TOP_K,
) -> list[str]:
    """Return top-`k` page IDs ordered by score desc then UTF-8 page_id asc."""
    import numpy as np

    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or int(k) < 0:
        raise ValueError(f"k must be a non-negative integer, got {k!r}")
    order = ordered_positions(page_ids, scores)
    return [page_ids[int(i)] for i in order[: int(k)]]


def union_shortlists(shortlists_by_arm: dict[str, Sequence[str]]) -> list[str]:
    """Deduplicate shortlists across arms and sort deterministically by UTF-8 bytes."""
    seen: set[str] = set()
    for pages in shortlists_by_arm.values():
        seen.update(pages)
    return sorted(seen, key=lambda p: p.encode("utf-8"))


def compute_stage1_gap(page_ids: Sequence[str], base_scores: Sequence[float] | Any) -> float:
    """Compute top1 - top2 Stage-1 margin under deterministic UTF-8 tie-breaking."""
    if len(page_ids) != len(base_scores):
        raise ValueError("page_ids and base_scores lengths must match")
    scores_arr = _validate_float_array(
        base_scores, "base_scores", expected_len=len(page_ids), allow_empty=True
    )
    if len(page_ids) < 2:
        return 0.0
    order = ordered_positions(page_ids, scores_arr)
    return float(scores_arr[int(order[0])] - scores_arr[int(order[1])])


def score_full_pool(
    page_ids: Sequence[str],
    base_scores: Sequence[float] | Any,
    rerank_by_page: dict[str, float] | None,
    lam: float,
    k: int = DEFAULT_TOP_K,
) -> Any:
    """Apply Phase-1 F9 full-pool scoring: 2 + mix inside own top-k, base_scores outside."""
    import numpy as np

    lam_f = _validate_lambda(lam)
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or int(k) < 0:
        raise ValueError(f"k must be a non-negative integer, got {k!r}")

    pages = list(page_ids)
    base = _validate_float_array(base_scores, "base_scores", expected_len=len(pages), allow_empty=True)
    if not pages or int(k) == 0:
        return base.copy()

    top_idx = ordered_positions(pages, base)[: int(k)]
    top_pages = [pages[int(i)] for i in top_idx]
    base_top = minmax(base[top_idx])

    if lam_f == 0.0:
        mixed = base_top
    else:
        if rerank_by_page is None:
            raise ValueError("rerank_by_page is required when lam > 0")
        rerank_vals = np.empty(len(top_pages), dtype=np.float64)
        for idx, pid in enumerate(top_pages):
            if pid not in rerank_by_page:
                raise ValueError(f"Missing rerank score for page {pid!r}")
            rerank_vals[idx] = _validate_finite_real(rerank_by_page[pid], f"rerank[{pid!r}]")
        rerank_top = minmax(rerank_vals)
        mixed = rerank_top if lam_f == 1.0 else (1.0 - lam_f) * base_top + lam_f * rerank_top

    scores = base.copy()
    scores[top_idx] = 2.0 + mixed
    return scores


def _positive_qrels(qrels_q: dict[str, float]) -> dict[str, float]:
    """Validate query judgments and extract positive relevance entries (`score > 0`)."""
    if not isinstance(qrels_q, dict):
        raise ValueError(f"Expected dict for query qrels, got {type(qrels_q).__name__}")
    positives: dict[str, float] = {}
    for pid, raw_grade in qrels_q.items():
        grade = _validate_finite_real(raw_grade, f"qrels[{pid!r}]")
        if grade < 0.0:
            raise ValueError(f"Negative relevance grade {grade} for page {pid!r}")
        if grade > 0.0:
            positives[str(pid)] = grade
    return positives


def rank_pages(scores_by_page: dict[str, float]) -> list[str]:
    """Rank pages by score descending, breaking ties by UTF-8 page_id ascending."""
    if not isinstance(scores_by_page, dict):
        raise ValueError(f"scores_by_page must be a dict, got {type(scores_by_page).__name__}")
    validated = {
        str(pid): _validate_finite_real(val, f"score[{pid!r}]")
        for pid, val in scores_by_page.items()
    }
    return sorted(validated.keys(), key=lambda pid: (-validated[pid], pid.encode("utf-8")))


def score_query_ranking(
    ranked_pages: Sequence[str],
    original_qrels_q: dict[str, float],
    *,
    graded: bool,
) -> dict[str, float]:
    """Score ranked pages preserving full original `IDCG`; return 0.0 when no positives exist."""
    ranked = list(ranked_pages)
    if len(set(ranked)) != len(ranked):
        raise ValueError("ranked_pages must not contain duplicate page IDs")

    positives = _positive_qrels(original_qrels_q)
    relevant_total = len(positives)
    if relevant_total == 0:
        return {metric: 0.0 for metric in METRIC_NAMES}

    if graded:
        gains = [positives.get(p, 0.0) for p in ranked[:10]]
        ideal_gains = sorted(positives.values(), reverse=True)[:10]
    else:
        gains = [1.0 if p in positives else 0.0 for p in ranked[:10]]
        ideal_gains = [1.0] * min(10, relevant_total)

    dcg10 = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal_dcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal_gains))
    ndcg10 = float(dcg10 / ideal_dcg) if ideal_dcg > 0.0 else 0.0

    pos_flags = [1 if p in positives else 0 for p in ranked[:20]]
    hits_1 = sum(pos_flags[:1])
    hits_3 = sum(pos_flags[:3])
    hits_20 = sum(pos_flags[:20])

    return {
        "ndcg10": ndcg10,
        "hit1": 1.0 if hits_1 > 0 else 0.0,
        "hit3": 1.0 if hits_3 > 0 else 0.0,
        "recall1": float(hits_1 / relevant_total),
        "recall20": float(hits_20 / relevant_total),
    }


def build_qpaf13_features_numpy(
    raw_scores: Any,
    query_text: str,
    page_ids: Sequence[str],
    *,
    query_length_cap: int = 64,
) -> tuple[Any, Any]:
    """Compute exact 13 `qpaf13_v1` features `[N, 13]` and min-max scores `[N, 3]` in float64."""
    import numpy as np

    raw = np.asarray(raw_scores, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 3 or raw.shape[0] != len(page_ids) or len(page_ids) == 0:
        raise ValueError(f"Expected non-empty [N, 3] raw_scores aligned with page_ids, got {raw.shape}")
    if not np.isfinite(raw).all():
        raise ValueError("raw_scores contains non-finite values")
    if len(set(page_ids)) != len(page_ids):
        raise ValueError("page_ids must be unique within a query")
    cap = _validate_non_bool_int(query_length_cap, "query_length_cap", minimum=1)

    n = len(page_ids)
    norm = minmax(raw)
    reciprocal = np.empty((n, 3), dtype=np.float64)
    for ch in range(3):
        order = sorted(range(n), key=lambda i: (-float(raw[i, ch]), str(page_ids[i])))
        for rank_idx, pos in enumerate(order, start=1):
            reciprocal[pos, ch] = 1.0 / float(rank_idx)

    gaps = np.zeros(3, dtype=np.float64)
    if n > 1:
        sorted_norm = np.sort(norm, axis=0)
        gaps = sorted_norm[-1] - sorted_norm[-2]
    gaps_mat = np.broadcast_to(gaps[None, :], (n, 3))

    disagreements = np.stack(
        (
            np.abs(norm[:, 0] - norm[:, 1]),
            np.abs(norm[:, 0] - norm[:, 2]),
            np.abs(norm[:, 1] - norm[:, 2]),
        ),
        axis=1,
    )
    q_len = min(len(re.findall(r"\w+", str(query_text))), cap) / float(cap)
    len_col = np.full((n, 1), q_len, dtype=np.float64)

    features = np.concatenate((norm, reciprocal, gaps_mat, disagreements, len_col), axis=1)
    return features, norm


def score_labgate_numpy(
    raw_scores: Any,
    query_text: str,
    page_ids: Sequence[str],
    state_dict: dict[str, Any],
    *,
    query_length_cap: int = 64,
) -> Any:
    """Evaluate `LabGate` (`granularity='page'`, `hidden=0`) in pure float64 NumPy."""
    import numpy as np

    features, norm = build_qpaf13_features_numpy(
        raw_scores, query_text, page_ids, query_length_cap=query_length_cap
    )
    log_anchor = np.asarray(state_dict["log_anchor"], dtype=np.float64)
    weight = np.asarray(state_dict["delta.weight"], dtype=np.float64)
    bias = np.asarray(state_dict["delta.bias"], dtype=np.float64)

    logits = log_anchor[None, :] + (features @ weight.T) + bias[None, :]
    logits_shift = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits_shift)
    weights = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    return (weights * norm).sum(axis=1)


def enumerate_feasible_thresholds(gaps: Sequence[float]) -> list[dict[str, Any]]:
    """Enumerate all `m + 1` finite thresholds separating sorted distinct `gaps` under `gap < tau`."""
    gaps_arr = _validate_float_array(gaps, "gaps")
    n = len(gaps_arr)
    unique_vals = sorted({float(g) for g in gaps_arr.tolist()})
    m = len(unique_vals)

    taus: list[float] = [unique_vals[0] - 1.0]
    for idx in range(m - 1):
        v_lo = unique_vals[idx]
        v_hi = unique_vals[idx + 1]
        mid = 0.5 * (v_lo + v_hi)
        if not (v_lo < mid <= v_hi):
            mid = math.nextafter(v_lo, math.inf)
        if not math.isfinite(mid) or not (v_lo < mid <= v_hi):
            raise ValueError(f"Failed to construct separating finite threshold between {v_lo} and {v_hi}")
        taus.append(float(mid))
    taus.append(unique_vals[-1] + 1.0)

    out: list[dict[str, Any]] = []
    for tau in taus:
        if not math.isfinite(tau):
            raise ValueError(f"Non-finite feasible threshold generated: {tau!r}")
        routed_count = int((gaps_arr < tau).sum())
        out.append(
            {
                "tau": float(tau),
                "routed_count": routed_count,
                "routed_rate": float(routed_count / n),
            }
        )
    return out


def select_tau_25pct(
    gaps: Sequence[float],
    target_fraction: float = 0.25,
) -> dict[str, Any]:
    """Select finite feasible threshold nearest `floor(target_fraction * N)`; ties prefer fewer calls."""
    frac = _validate_finite_real(target_fraction, "target_fraction")
    if frac < 0.0 or frac > 1.0:
        raise ValueError(f"target_fraction must lie in [0, 1], got {frac}")
    feasible = enumerate_feasible_thresholds(gaps)
    n = len(gaps)
    target_count = math.floor(frac * n)
    best = min(
        feasible,
        key=lambda item: (abs(item["routed_count"] - target_count), item["routed_count"]),
    )
    return {
        "tau": float(best["tau"]),
        "routed_count": int(best["routed_count"]),
        "total_queries": int(n),
        "target_fraction": float(frac),
        "target_count": int(target_count),
        "dev_rate_actual": float(best["routed_count"] / n),
        "feasible_threshold_count": int(len(feasible)),
    }


def select_tau_tol(
    gaps: Sequence[float],
    ndcg_before: Sequence[float],
    ndcg_after: Sequence[float],
    hit1_before: Sequence[float],
    hit1_after: Sequence[float],
    *,
    tol_ndcg10: float = DEFAULT_TOL_NDCG10,
    tol_hit1: float = DEFAULT_TOL_HIT1,
) -> dict[str, Any]:
    """Scan all `m + 1` feasible thresholds (no early stop) for smallest `k` within both `ref_100` tolerances."""
    import numpy as np

    gaps_arr = _validate_float_array(gaps, "gaps")
    n = len(gaps_arr)
    nb_arr = _validate_float_array(ndcg_before, "ndcg_before", expected_len=n)
    na_arr = _validate_float_array(ndcg_after, "ndcg_after", expected_len=n)
    hb_arr = _validate_float_array(hit1_before, "hit1_before", expected_len=n)
    ha_arr = _validate_float_array(hit1_after, "hit1_after", expected_len=n)
    tol_n = _validate_finite_real(tol_ndcg10, "tol_ndcg10")
    tol_h = _validate_finite_real(tol_hit1, "tol_hit1")

    ref100_ndcg10 = float(na_arr.mean())
    ref100_hit1 = float(ha_arr.mean())
    ndcg_floor = ref100_ndcg10 + tol_n
    hit1_floor = ref100_hit1 + tol_h

    feasible = enumerate_feasible_thresholds(gaps_arr)
    curve: list[dict[str, Any]] = []
    passing: list[dict[str, Any]] = []

    for item in feasible:
        tau = float(item["tau"])
        mask = gaps_arr < tau
        ndcg_val = float(np.where(mask, na_arr, nb_arr).mean())
        hit1_val = float(np.where(mask, ha_arr, hb_arr).mean())
        meets_n = bool(ndcg_val >= ndcg_floor)
        meets_h = bool(hit1_val >= hit1_floor)
        meets_both = bool(meets_n and meets_h)
        rec = {
            "tau": tau,
            "routed_count": int(item["routed_count"]),
            "routed_rate": float(item["routed_rate"]),
            "ndcg10": ndcg_val,
            "hit1": hit1_val,
            "meets_ndcg10": meets_n,
            "meets_hit1": meets_h,
            "meets_both": meets_both,
        }
        curve.append(rec)
        if meets_both:
            passing.append(rec)

    if not passing:
        raise ValueError("No feasible threshold satisfies tolerances (even at 100% routing)")
    chosen = min(passing, key=lambda rec: rec["routed_count"])
    return {
        "tau": float(chosen["tau"]),
        "routed_count": int(chosen["routed_count"]),
        "total_queries": int(n),
        "routed_rate": float(chosen["routed_rate"]),
        "ndcg10": float(chosen["ndcg10"]),
        "hit1": float(chosen["hit1"]),
        "ref100_ndcg10": float(ref100_ndcg10),
        "ref100_hit1": float(ref100_hit1),
        "delta_vs_ref100_ndcg10": float(chosen["ndcg10"] - ref100_ndcg10),
        "delta_vs_ref100_hit1": float(chosen["hit1"] - ref100_hit1),
        "tol_ndcg10": float(tol_n),
        "tol_hit1": float(tol_h),
        "feasible_curve": curve,
    }


def compute_help_harm_summary(
    before: Sequence[float],
    after: Sequence[float],
    *,
    tol: float = TIE_TOL,
) -> dict[str, Any]:
    """Summarize per-query Qwen help/unchanged/hurt counts, rates, and conditional deltas."""
    b_arr = _validate_float_array(before, "before")
    a_arr = _validate_float_array(after, "after", expected_len=len(b_arr))
    tol_f = _validate_finite_real(tol, "tol")
    if tol_f < 0.0:
        raise ValueError(f"tol must be non-negative, got {tol_f}")

    n = len(b_arr)
    deltas = a_arr - b_arr
    helped_mask = deltas > tol_f
    hurt_mask = deltas < -tol_f
    unchanged_mask = ~(helped_mask | hurt_mask)

    helped_count = int(helped_mask.sum())
    unchanged_count = int(unchanged_mask.sum())
    hurt_count = int(hurt_mask.sum())

    return {
        "total_queries": int(n),
        "tol": float(tol_f),
        "mean_before": float(b_arr.mean()),
        "mean_after": float(a_arr.mean()),
        "net_mean_delta": float(deltas.mean()),
        "helped_count": helped_count,
        "helped_rate": float(helped_count / n),
        "unchanged_count": unchanged_count,
        "unchanged_rate": float(unchanged_count / n),
        "hurt_count": hurt_count,
        "hurt_rate": float(hurt_count / n),
        "conditional_mean_gain_helped": float(deltas[helped_mask].mean()) if helped_count > 0 else 0.0,
        "conditional_mean_loss_hurt": float(deltas[hurt_mask].mean()) if hurt_count > 0 else 0.0,
    }


def exact_random_expectation(
    mean_before: float,
    mean_after: float,
    budget: int,
    total: int,
) -> float:
    """Return exact analytical expectation of uniform without-replacement random routing."""
    mb = _validate_finite_real(mean_before, "mean_before")
    ma = _validate_finite_real(mean_after, "mean_after")
    tot = _validate_non_bool_int(total, "total", minimum=1)
    bud = _validate_non_bool_int(budget, "budget", minimum=0)
    if bud > tot:
        raise ValueError(f"budget ({bud}) cannot exceed total ({tot})")
    return float(mb + (float(bud) / float(tot)) * (ma - mb))


def _summarize_mc_draws(
    exact_val: float,
    draws_arr: Any,
    *,
    is_constant: bool,
) -> dict[str, Any]:
    """Summarize exact analytical value and Monte Carlo quantiles (`p5`, `mean`, `p95`)."""
    import numpy as np

    if is_constant:
        return {
            "exact_expectation": float(exact_val),
            "mc_mean": float(exact_val),
            "mc_std": 0.0,
            "mc_p5": float(exact_val),
            "mc_p50": float(exact_val),
            "mc_p95": float(exact_val),
        }
    p5, p50, p95 = np.percentile(draws_arr, [5.0, 50.0, 95.0])
    return {
        "exact_expectation": float(exact_val),
        "mc_mean": float(draws_arr.mean()),
        "mc_std": float(draws_arr.std(ddof=0)),
        "mc_p5": float(p5),
        "mc_p50": float(p50),
        "mc_p95": float(p95),
    }


def stratified_random_curve_by_domain(
    before_by_domain: dict[str, Any],
    after_by_domain: dict[str, Any],
    quotas_by_domain: dict[str, int],
    *,
    draws: int = DEFAULT_MC_RANDOM_DRAWS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Evaluate exact analytical + stratified without-replacement MC random routing per domain."""
    import numpy as np

    n_draws = _validate_non_bool_int(draws, "draws", minimum=1)
    seed_i = _validate_non_bool_int(seed, "seed", minimum=0)
    if not before_by_domain or set(before_by_domain.keys()) != set(after_by_domain.keys()) or set(
        before_by_domain.keys()
    ) != set(quotas_by_domain.keys()):
        raise ValueError("before_by_domain, after_by_domain, and quotas_by_domain must share non-empty keys")

    domains = _ordered_domains(list(before_by_domain.keys()))
    counts: dict[str, int] = {}
    budgets: dict[str, int] = {}
    per_domain_out: dict[str, dict[str, Any]] = {}
    draws_by_domain: dict[str, np.ndarray] = {}
    exact_by_domain: dict[str, float] = {}

    for dom in domains:
        b_arr = _validate_float_array(before_by_domain[dom], f"before[{dom}]")
        a_arr = _validate_float_array(after_by_domain[dom], f"after[{dom}]", expected_len=len(b_arr))
        n_d = len(b_arr)
        b_d = _validate_non_bool_int(quotas_by_domain[dom], f"quotas[{dom}]", minimum=0)
        if b_d > n_d:
            raise ValueError(f"Quota {b_d} exceeds query count {n_d} in domain {dom!r}")
        counts[dom] = n_d
        budgets[dom] = b_d

        mean_b = float(b_arr.mean())
        mean_a = float(a_arr.mean())
        exact_d = exact_random_expectation(mean_b, mean_a, b_d, n_d)
        exact_by_domain[dom] = exact_d

        if b_d == 0:
            mc_arr = np.full(n_draws, mean_b, dtype=np.float64)
            is_const = True
        elif b_d == n_d:
            mc_arr = np.full(n_draws, mean_a, dtype=np.float64)
            is_const = True
        else:
            deltas = a_arr - b_arr
            rng = np.random.default_rng(_domain_rng_seed(seed_i, dom))
            noise = rng.random((n_draws, n_d))
            chosen = np.argpartition(noise, b_d, axis=1)[:, :b_d]
            mc_arr = mean_b + (deltas[chosen].sum(axis=1) / float(n_d))
            is_const = False

        draws_by_domain[dom] = mc_arr
        summary = _summarize_mc_draws(exact_d, mc_arr, is_constant=is_const)
        summary.update(
            {
                "total_queries": int(n_d),
                "budget": int(b_d),
                "rate": float(b_d / n_d),
                "mean_before": mean_b,
                "mean_after": mean_a,
            }
        )
        per_domain_out[dom] = summary

    total_n = sum(counts.values())
    weights = {dom: float(counts[dom] / total_n) for dom in domains}

    pooled_exact = float(sum(weights[dom] * exact_by_domain[dom] for dom in domains))
    pooled_draws = np.zeros(n_draws, dtype=np.float64)
    for dom in domains:
        pooled_draws += weights[dom] * draws_by_domain[dom]
    all_const = all(budgets[d] in (0, counts[d]) for d in domains)
    pooled_out = _summarize_mc_draws(pooled_exact, pooled_draws, is_constant=all_const)
    pooled_out.update(
        {
            "total_queries": int(total_n),
            "budget": int(sum(budgets.values())),
            "rate": float(sum(budgets.values()) / total_n),
            "weights": weights,
        }
    )

    macro_weight = 1.0 / float(len(domains))
    macro_exact = float(sum(exact_by_domain[dom] for dom in domains) * macro_weight)
    macro_draws = np.zeros(n_draws, dtype=np.float64)
    for dom in domains:
        macro_draws += macro_weight * draws_by_domain[dom]
    macro_out = _summarize_mc_draws(macro_exact, macro_draws, is_constant=all_const)
    macro_out.update({"domain_count": int(len(domains))})

    return {
        "draws": int(n_draws),
        "seed": int(seed_i),
        "domains": domains,
        "quotas_by_domain": budgets,
        "per_domain": per_domain_out,
        "pooled": pooled_out,
        "macro2": macro_out,
    }


def compute_aurc_vs_random(
    gaps: Sequence[float],
    qids: Sequence[str],
    before: Sequence[float],
    after: Sequence[float],
) -> dict[str, Any]:
    """Compute exact margin curve sorted by `(gap, qid)` vs analytical random across `B = 0..N`."""
    import numpy as np

    gaps_arr = _validate_float_array(gaps, "gaps")
    n = len(gaps_arr)
    qid_list = [str(q) for q in qids]
    if len(qid_list) != n or len(set(qid_list)) != n or any(not q.strip() for q in qid_list):
        raise ValueError("qids must be non-empty unique strings aligned with gaps")
    b_arr = _validate_float_array(before, "before", expected_len=n)
    a_arr = _validate_float_array(after, "after", expected_len=n)

    order = sorted(range(n), key=lambda i: (float(gaps_arr[i]), qid_list[i].encode("utf-8")))
    deltas_sorted = a_arr[order] - b_arr[order]
    mean_before = float(b_arr.mean())
    mean_after = float(a_arr.mean())

    cum_deltas = np.concatenate(([0.0], np.cumsum(deltas_sorted)))
    margin_curve = mean_before + cum_deltas / float(n)
    random_curve = np.array(
        [exact_random_expectation(mean_before, mean_after, b, n) for b in range(n + 1)],
        dtype=np.float64,
    )
    diff_curve = margin_curve - random_curve

    sampled_grid: list[dict[str, Any]] = []
    for pct in (0, 10, 25, 50, 75, 90, 100):
        budget = n if pct == 100 else math.floor((pct / 100.0) * n)
        sampled_grid.append(
            {
                "pct": int(pct),
                "budget": int(budget),
                "rate": float(budget / n),
                "margin": float(margin_curve[budget]),
                "random_expectation": float(random_curve[budget]),
                "diff_vs_random": float(diff_curve[budget]),
            }
        )

    return {
        "total_queries": int(n),
        "mean_before": mean_before,
        "mean_after": mean_after,
        "aurc_margin": float(margin_curve.mean()),
        "aurc_random": float(random_curve.mean()),
        "aurc_vs_random": float(diff_curve.mean()),
        "sampled_grid": sampled_grid,
        "order_qids": [qid_list[i] for i in order],
    }


def _extract_ridge_row_features(row: dict[str, Any], dom: str, idx: int) -> list[float]:
    """Extract the 11 label-free Stage-1 diagnostic features from one query row."""
    if "features" in row:
        vals = [float(_validate_finite_real(v, f"{dom}[{idx}].features[{k}]")) for k, v in enumerate(row["features"])]
        if len(vals) != len(RIDGE_FEATURE_NAMES):
            raise ValueError(f"Expected {len(RIDGE_FEATURE_NAMES)} features, got {len(vals)}")
        return vals
    return [
        _validate_finite_real(row[name], f"{dom}[{idx}].{name}")
        for name in RIDGE_FEATURE_NAMES
    ]


def _fit_predict_standardized_ridge(
    x_train: Any,
    y_train: Any,
    x_test: Any,
    alpha: float,
) -> Any:
    """Fit standardized Ridge regression on `(x_train, y_train)` and predict on `x_test`."""
    import numpy as np

    mu = x_train.mean(axis=0)
    sd = np.where(x_train.std(axis=0) > 1e-12, x_train.std(axis=0), 1.0)
    z_tr = (x_train - mu) / sd
    z_te = (x_test - mu) / sd
    y_mu = float(y_train.mean())
    y_c = y_train - y_mu
    eye = np.eye(z_tr.shape[1], dtype=np.float64)
    weights = np.linalg.solve(z_tr.T @ z_tr + float(alpha) * eye, z_tr.T @ y_c)
    return y_mu + (z_te @ weights)


def _pearson_corr(x: Any, y: Any) -> float:
    """Compute safe finite Pearson correlation returning 0.0 for constant vectors."""
    import numpy as np

    xc = x - x.mean()
    yc = y - y.mean()
    denom = float(np.sqrt(np.dot(xc, xc) * np.dot(yc, yc)))
    if denom <= 1e-15:
        return 0.0
    return float(np.clip(np.dot(xc, yc) / denom, -1.0, 1.0))


def fit_lodo_ridge_utility_diagnostic(
    domain_rows: dict[str, list[dict[str, Any]]],
    *,
    alphas: Sequence[float] = (0.1, 1.0, 10.0, 100.0),
) -> dict[str, Any]:
    """Leave-one-domain-out standardized Ridge predicting `delta_ndcg10` vs margin `AURC_vs_random`."""
    import numpy as np

    if not isinstance(domain_rows, dict) or len(domain_rows) < 2:
        raise ValueError("fit_lodo_ridge_utility_diagnostic requires at least 2 domains")
    alpha_list = [_validate_finite_real(a, "alpha") for a in alphas]
    if not alpha_list or any(a <= 0.0 for a in alpha_list):
        raise ValueError(f"alphas must be non-empty positive reals, got {alphas!r}")

    domains = sorted(domain_rows.keys())
    x_by_dom: dict[str, np.ndarray] = {}
    y_by_dom: dict[str, np.ndarray] = {}
    before_by_dom: dict[str, np.ndarray] = {}
    after_by_dom: dict[str, np.ndarray] = {}
    gaps_by_dom: dict[str, np.ndarray] = {}
    qids_by_dom: dict[str, list[str]] = {}

    for dom in domains:
        rows = domain_rows[dom]
        if not rows:
            raise ValueError(f"Domain {dom!r} has no rows")
        feats: list[list[float]] = []
        nb_list: list[float] = []
        na_list: list[float] = []
        gf_list: list[float] = []
        q_list: list[str] = []
        for idx, row in enumerate(rows):
            qid = str(row.get("qid", row.get("query_id", ""))).strip()
            if not qid:
                raise ValueError(f"Row {idx} in {dom!r} missing qid")
            q_list.append(qid)
            nb = _validate_finite_real(row["ndcg_before"], f"{dom}[{idx}].ndcg_before")
            na = _validate_finite_real(row["ndcg_after"], f"{dom}[{idx}].ndcg_after")
            gf = _validate_finite_real(row["gap_fused"], f"{dom}[{idx}].gap_fused")
            feats.append(_extract_ridge_row_features(row, dom, idx))
            nb_list.append(nb)
            na_list.append(na)
            gf_list.append(gf)
        if len(set(q_list)) != len(q_list):
            raise ValueError(f"Duplicate qid in domain {dom!r}")
        x_by_dom[dom] = np.asarray(feats, dtype=np.float64)
        before_by_dom[dom] = np.asarray(nb_list, dtype=np.float64)
        after_by_dom[dom] = np.asarray(na_list, dtype=np.float64)
        y_by_dom[dom] = after_by_dom[dom] - before_by_dom[dom]
        gaps_by_dom[dom] = np.asarray(gf_list, dtype=np.float64)
        qids_by_dom[dom] = q_list

    oof_preds: dict[str, np.ndarray] = {}
    oof_preds_by_alpha: dict[float, dict[str, np.ndarray]] = {a: {} for a in alpha_list}
    selected_alpha_by_dom: dict[str, float] = {}
    per_domain_out: dict[str, dict[str, Any]] = {}

    for held_dom in domains:
        train_doms = [d for d in domains if d != held_dom]

        # Select alpha strictly inside `train_doms` (never touch `held_dom`).
        best_alpha = alpha_list[0]
        best_cv_mse = math.inf
        for alpha in alpha_list:
            sq_errs: list[float] = []
            if len(train_doms) >= 2:
                for inner_val in train_doms:
                    inner_tr = [d for d in train_doms if d != inner_val]
                    x_tr = np.concatenate([x_by_dom[d] for d in inner_tr], axis=0)
                    y_tr = np.concatenate([y_by_dom[d] for d in inner_tr], axis=0)
                    pred_val = _fit_predict_standardized_ridge(x_tr, y_tr, x_by_dom[inner_val], alpha)
                    sq_errs.extend(((pred_val - y_by_dom[inner_val]) ** 2).tolist())
            else:
                only_d = train_doms[0]
                n_only = len(y_by_dom[only_d])
                k_folds = min(5, n_only)
                if k_folds >= 2:
                    for f_idx in range(k_folds):
                        val_mask = np.array([i % k_folds == f_idx for i in range(n_only)], dtype=bool)
                        tr_mask = ~val_mask
                        pred_val = _fit_predict_standardized_ridge(
                            x_by_dom[only_d][tr_mask], y_by_dom[only_d][tr_mask], x_by_dom[only_d][val_mask], alpha
                        )
                        sq_errs.extend(((pred_val - y_by_dom[only_d][val_mask]) ** 2).tolist())
                else:
                    sq_errs.append(0.0)
            mse_val = float(np.mean(sq_errs))
            if mse_val < best_cv_mse:
                best_cv_mse = mse_val
                best_alpha = alpha

        selected_alpha_by_dom[held_dom] = float(best_alpha)
        x_train_full = np.concatenate([x_by_dom[d] for d in train_doms], axis=0)
        y_train_full = np.concatenate([y_by_dom[d] for d in train_doms], axis=0)

        for alpha in alpha_list:
            oof_preds_by_alpha[alpha][held_dom] = _fit_predict_standardized_ridge(
                x_train_full, y_train_full, x_by_dom[held_dom], alpha
            )

        pred_held = oof_preds_by_alpha[best_alpha][held_dom]
        oof_preds[held_dom] = pred_held

        margin_res = compute_aurc_vs_random(
            gaps_by_dom[held_dom], qids_by_dom[held_dom], before_by_dom[held_dom], after_by_dom[held_dom]
        )
        ridge_res = compute_aurc_vs_random(
            -pred_held, qids_by_dom[held_dom], before_by_dom[held_dom], after_by_dom[held_dom]
        )
        per_domain_out[held_dom] = {
            "queries": int(len(qids_by_dom[held_dom])),
            "selected_alpha": float(best_alpha),
            "oof_rmse": float(np.sqrt(np.mean((pred_held - y_by_dom[held_dom]) ** 2))),
            "oof_pearson_r": _pearson_corr(pred_held, y_by_dom[held_dom]),
            "margin_aurc_vs_random": float(margin_res["aurc_vs_random"]),
            "ridge_aurc_vs_random": float(ridge_res["aurc_vs_random"]),
            "delta_aurc_ridge_minus_margin": float(
                ridge_res["aurc_vs_random"] - margin_res["aurc_vs_random"]
            ),
        }

    ns_qids = [f"{dom}::{q}" for dom in domains for q in qids_by_dom[dom]]
    all_before = np.concatenate([before_by_dom[dom] for dom in domains], axis=0)
    all_after = np.concatenate([after_by_dom[dom] for dom in domains], axis=0)
    all_gaps = np.concatenate([gaps_by_dom[dom] for dom in domains], axis=0)
    all_preds = np.concatenate([oof_preds[dom] for dom in domains], axis=0)
    all_y = all_after - all_before

    pooled_margin = compute_aurc_vs_random(all_gaps, ns_qids, all_before, all_after)
    pooled_ridge = compute_aurc_vs_random(-all_preds, ns_qids, all_before, all_after)

    alpha_sweep: dict[str, Any] = {}
    for alpha in alpha_list:
        p_alpha = np.concatenate([oof_preds_by_alpha[alpha][dom] for dom in domains], axis=0)
        aurc_alpha = compute_aurc_vs_random(-p_alpha, ns_qids, all_before, all_after)
        alpha_sweep[str(alpha)] = {
            "alpha": float(alpha),
            "ridge_aurc_vs_random": float(aurc_alpha["aurc_vs_random"]),
            "oof_pearson_r": _pearson_corr(p_alpha, all_y),
        }

    return {
        "feature_names": list(RIDGE_FEATURE_NAMES),
        "alphas": [float(a) for a in alpha_list],
        "selected_alpha_by_domain": selected_alpha_by_dom,
        "per_domain": per_domain_out,
        "pooled_oof": {
            "queries": int(len(ns_qids)),
            "oof_rmse": float(np.sqrt(np.mean((all_preds - all_y) ** 2))),
            "oof_pearson_r": _pearson_corr(all_preds, all_y),
            "margin_aurc_vs_random": float(pooled_margin["aurc_vs_random"]),
            "ridge_aurc_vs_random": float(pooled_ridge["aurc_vs_random"]),
            "delta_aurc_ridge_minus_margin": float(
                pooled_ridge["aurc_vs_random"] - pooled_margin["aurc_vs_random"]
            ),
            "margin_sampled_grid": pooled_margin["sampled_grid"],
            "ridge_sampled_grid": pooled_ridge["sampled_grid"],
        },
        "alpha_sweep": alpha_sweep,
    }


def build_williams_8x8_schedule(
    n_queries: int,
    *,
    arms: Sequence[str] = ARMS,
    seed: int = DEFAULT_WILLIAMS_SEED,
) -> list[list[str]]:
    """Build carryover-balanced 8x8 Williams Latin Square schedule in pure stdlib."""
    n_q = _validate_non_bool_int(n_queries, "n_queries", minimum=0)
    seed_i = _validate_non_bool_int(seed, "seed", minimum=0)
    arm_list = [str(a) for a in arms]
    if len(arm_list) != 8 or len(set(arm_list)) != 8:
        raise ValueError(f"arms must contain 8 distinct names, got {arm_list!r}")

    if n_q == 0:
        return []

    offsets = (0, 1, -1, 2, -2, 3, -3, 4)
    base_rows = [[arm_list[(i + off) % 8] for off in offsets] for i in range(8)]
    rng = random.Random(seed_i)
    schedule: list[list[str]] = []
    n_blocks = (n_q + 7) // 8
    for _ in range(n_blocks):
        block = [list(row) for row in base_rows]
        rng.shuffle(block)
        schedule.extend(block)
    return schedule[:n_q]


def verify_williams_balance(
    arm_orders: Sequence[Sequence[str]],
    *,
    arms: Sequence[str] = ARMS,
) -> dict[str, Any]:
    """Verify exact position and ordered predecessor-pair balance per complete 8-query block."""
    arm_list = [str(a) for a in arms]
    if len(arm_list) != 8 or len(set(arm_list)) != 8:
        raise ValueError(f"arms must contain 8 distinct names, got {arm_list!r}")
    expected_set = set(arm_list)

    orders = [list(row) for row in arm_orders]
    total_queries = len(orders)
    invalid_rows: list[int] = []
    for idx, row in enumerate(orders):
        if len(row) != 8 or set(row) != expected_set:
            invalid_rows.append(idx)

    full_blocks_count = total_queries // 8
    partial_tail_size = total_queries % 8

    position_counts: dict[str, list[int]] = {a: [0] * 8 for a in arm_list}
    predecessor_pair_counts: dict[str, dict[str, int]] = {
        a: {b: 0 for b in arm_list if b != a} for a in arm_list
    }
    block_failures: list[dict[str, Any]] = []

    for b_idx in range(full_blocks_count):
        block = orders[b_idx * 8 : (b_idx + 1) * 8]
        b_pos = {a: [0] * 8 for a in arm_list}
        b_pairs = {a: {b: 0 for b in arm_list if b != a} for a in arm_list}
        valid_block_rows = True
        for row in block:
            if len(row) != 8 or set(row) != expected_set:
                valid_block_rows = False
                continue
            for pos, arm in enumerate(row):
                b_pos[arm][pos] += 1
                position_counts[arm][pos] += 1
            for pos in range(7):
                prev_arm, next_arm = row[pos], row[pos + 1]
                b_pairs[prev_arm][next_arm] += 1
                predecessor_pair_counts[prev_arm][next_arm] += 1

        bad_positions = [
            arm for arm in arm_list if any(cnt != 1 for cnt in b_pos[arm])
        ]
        bad_pairs = [
            f"{a}->{b}:{b_pairs[a][b]}"
            for a in arm_list
            for b in arm_list
            if a != b and b_pairs[a][b] != 1
        ]
        if not valid_block_rows or bad_positions or bad_pairs:
            block_failures.append(
                {
                    "block_index": int(b_idx),
                    "valid_permutations": valid_block_rows,
                    "bad_position_arms": bad_positions,
                    "bad_pair_counts": bad_pairs[:16],
                }
            )

    tail_rows = orders[full_blocks_count * 8 :]
    tail_valid = all(len(r) == 8 and set(r) == expected_set for r in tail_rows)
    verified = bool(
        total_queries > 0
        and not invalid_rows
        and not block_failures
        and tail_valid
    )

    return {
        "williams_balance_verified": verified,
        "total_queries": int(total_queries),
        "full_blocks_count": int(full_blocks_count),
        "partial_tail_size": int(partial_tail_size),
        "partial_tail_block": {
            "query_count": int(partial_tail_size),
            "valid_permutations": bool(tail_valid),
            "arm_orders": tail_rows,
        },
        "invalid_permutation_rows": invalid_rows,
        "block_failures": block_failures,
        "position_counts": position_counts,
        "predecessor_pair_counts": predecessor_pair_counts,
    }


class _UnionFind:
    """Deterministic disjoint-set structure with lexicographic tie-breaking."""

    def __init__(self) -> None:
        self._parent: dict[tuple[str, str], tuple[str, str]] = {}

    def find(self, item: tuple[str, str]) -> tuple[str, str]:
        if item not in self._parent:
            self._parent[item] = item
            return item
        root = item
        while self._parent[root] != root:
            root = self._parent[root]
        cur = item
        while cur != root:
            nxt = self._parent[cur]
            self._parent[cur] = root
            cur = nxt
        return root

    def union(self, a: tuple[str, str], b: tuple[str, str]) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if ra < rb:
            self._parent[rb] = ra
        else:
            self._parent[ra] = rb


def build_connected_doc_clusters(
    qids: Sequence[str],
    qrels: dict[str, dict[str, float]],
    page_to_doc: dict[str, str],
) -> list[list[str]]:
    """Build within-domain connected components on `(qid, positive_doc_id)` sorted by smallest qid."""
    qid_list = [str(q) for q in qids]
    if len(set(qid_list)) != len(qid_list):
        raise ValueError("qids must not contain duplicates")
    if not qid_list:
        return []

    uf = _UnionFind()
    no_pos_qids: set[str] = set()
    for qid in sorted(qid_list, key=lambda q: q.encode("utf-8")):
        positives = _positive_qrels(qrels.get(qid, {}))
        if not positives:
            no_pos_qids.add(qid)
            continue
        q_node = ("q", qid)
        for pid in sorted(positives):
            if pid not in page_to_doc:
                raise ValueError(f"Missing page_to_doc mapping for positive page {pid!r} of query {qid!r}")
            did = str(page_to_doc[pid]).strip()
            if not did:
                raise ValueError(f"Empty doc_id in page_to_doc for positive page {pid!r}")
            uf.union(q_node, ("doc", did))

    grouped: dict[str, list[str]] = {}
    for qid in qid_list:
        if qid in no_pos_qids:
            cid = f"__no_pos__::{qid}"
        else:
            root = uf.find(("q", qid))
            cid = f"{root[0]}::{root[1]}"
        grouped.setdefault(cid, []).append(qid)

    clusters = [sorted(members, key=lambda q: q.encode("utf-8")) for members in grouped.values()]
    clusters.sort(key=lambda c: (c[0].encode("utf-8"), len(c)))
    return clusters


def _summarize_bootstrap_scalar(
    obs_mean: float,
    boot_draws: Any,
    *,
    is_constant: bool,
) -> dict[str, Any]:
    """Compute bootstrap std, variance, and 95% percentile CI for a bootstrap sample vector."""
    import numpy as np

    if is_constant:
        return {
            "mean": float(obs_mean),
            "bootstrap_std": 0.0,
            "bootstrap_var": 0.0,
            "ci95": [float(obs_mean), float(obs_mean)],
        }
    var = float(np.var(boot_draws, ddof=0))
    std = float(math.sqrt(var))
    lo, hi = np.percentile(boot_draws, [2.5, 97.5])
    return {
        "mean": float(obs_mean),
        "bootstrap_std": std,
        "bootstrap_var": var,
        "ci95": [float(lo), float(hi)],
    }


def stratified_cluster_bootstrap(
    values_by_domain: dict[str, dict[str, float]],
    clusters_by_domain: dict[str, list[list[str]]],
    *,
    draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Run within-domain stratified document-clustered bootstrap preserving domain query weights."""
    import numpy as np

    n_draws = _validate_non_bool_int(draws, "draws", minimum=1)
    seed_i = _validate_non_bool_int(seed, "seed", minimum=0)
    if not values_by_domain or set(values_by_domain.keys()) != set(clusters_by_domain.keys()):
        raise ValueError("values_by_domain and clusters_by_domain must share non-empty domain keys")

    domains = _ordered_domains(list(values_by_domain.keys()))
    query_counts: dict[str, int] = {}
    cluster_counts: dict[str, int] = {}
    single_cluster_domains: list[str] = []
    boot_by_domain: dict[str, np.ndarray] = {}
    obs_means: dict[str, float] = {}
    per_domain_out: dict[str, dict[str, Any]] = {}

    for dom in domains:
        q_vals = values_by_domain[dom]
        clusters = clusters_by_domain[dom]
        if not q_vals or not clusters:
            raise ValueError(f"Domain {dom!r} must have non-empty values and clusters")

        flat_qids: list[str] = []
        c_sums_list: list[float] = []
        c_sizes_list: list[float] = []
        for c_idx, cluster in enumerate(clusters):
            if not cluster:
                raise ValueError(f"Empty cluster at index {c_idx} in domain {dom!r}")
            c_sum = 0.0
            for qid in cluster:
                if qid not in q_vals:
                    raise ValueError(f"Missing value for query {qid!r} in domain {dom!r}")
                c_sum += _validate_finite_real(q_vals[qid], f"values[{dom!r}][{qid!r}]")
                flat_qids.append(qid)
            c_sums_list.append(c_sum)
            c_sizes_list.append(float(len(cluster)))

        if len(set(flat_qids)) != len(flat_qids) or set(flat_qids) != set(q_vals.keys()):
            raise ValueError(f"Clusters in domain {dom!r} do not partition values keys exactly")

        n_d = len(flat_qids)
        k_d = len(clusters)
        query_counts[dom] = n_d
        cluster_counts[dom] = k_d

        c_sums = np.asarray(c_sums_list, dtype=np.float64)
        c_sizes = np.asarray(c_sizes_list, dtype=np.float64)
        obs_d = float(c_sums.sum() / c_sizes.sum())
        obs_means[dom] = obs_d

        if k_d == 1:
            single_cluster_domains.append(dom)
            boot_d = np.full(n_draws, obs_d, dtype=np.float64)
        else:
            rng = np.random.default_rng(_domain_rng_seed(seed_i, dom))
            boot_d = np.empty(n_draws, dtype=np.float64)
            chunk = max(1, min(n_draws, 10_000_000 // k_d))
            pos = 0
            while pos < n_draws:
                cur = min(chunk, n_draws - pos)
                idx_mat = rng.integers(0, k_d, size=(cur, k_d))
                boot_d[pos : pos + cur] = c_sums[idx_mat].sum(axis=1) / c_sizes[idx_mat].sum(axis=1)
                pos += cur

        boot_by_domain[dom] = boot_d
        dom_summary = _summarize_bootstrap_scalar(obs_d, boot_d, is_constant=(k_d == 1))
        dom_summary["queries"] = int(n_d)
        dom_summary["clusters"] = int(k_d)
        per_domain_out[dom] = dom_summary

    total_n = sum(query_counts.values())
    weights = {dom: float(query_counts[dom] / total_n) for dom in domains}
    for dom in domains:
        per_domain_out[dom]["weight"] = weights[dom]

    obs_pooled = float(sum(weights[dom] * obs_means[dom] for dom in domains))
    boot_pooled = np.zeros(n_draws, dtype=np.float64)
    variance_contributions: dict[str, float] = {}
    for dom in domains:
        w = weights[dom]
        boot_pooled += w * boot_by_domain[dom]
        variance_contributions[dom] = (
            0.0 if cluster_counts[dom] == 1 else float((w ** 2) * per_domain_out[dom]["bootstrap_var"])
        )

    all_single = all(cluster_counts[dom] == 1 for dom in domains)
    pooled_out = _summarize_bootstrap_scalar(obs_pooled, boot_pooled, is_constant=all_single)
    pooled_out.update(
        {
            "queries": int(total_n),
            "clusters": int(sum(cluster_counts.values())),
            "weights": weights,
            "variance_contributions": variance_contributions,
        }
    )

    macro_w = 1.0 / float(len(domains))
    obs_macro = float(sum(obs_means[dom] for dom in domains) * macro_w)
    boot_macro = np.zeros(n_draws, dtype=np.float64)
    for dom in domains:
        boot_macro += macro_w * boot_by_domain[dom]
    macro_out = _summarize_bootstrap_scalar(obs_macro, boot_macro, is_constant=all_single)
    macro_out.update(
        {
            "domain_count": int(len(domains)),
            "queries": int(total_n),
            "clusters": int(sum(cluster_counts.values())),
        }
    )

    return {
        "draws": int(n_draws),
        "seed": int(seed_i),
        "domains": domains,
        "weights": weights,
        "query_counts": query_counts,
        "cluster_counts": cluster_counts,
        "single_cluster_domains": single_cluster_domains,
        "pooled_ci_conditional_on_single_cluster_domains": bool(single_cluster_domains),
        "variance_contributions": variance_contributions,
        "per_domain": per_domain_out,
        "pooled": pooled_out,
        "macro2": macro_out,
    }


def paired_router_vs_random_bootstrap(
    chosen_by_domain: dict[str, dict[str, float]],
    before_by_domain: dict[str, dict[str, float]],
    after_by_domain: dict[str, dict[str, float]],
    quotas_by_domain: dict[str, int],
    clusters_by_domain: dict[str, list[list[str]]],
    *,
    draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Run stratified cluster bootstrap of paired query-level `chosen_q - E[random_q]`."""
    keys = set(chosen_by_domain.keys())
    if (
        not keys
        or keys != set(before_by_domain.keys())
        or keys != set(after_by_domain.keys())
        or keys != set(quotas_by_domain.keys())
        or keys != set(clusters_by_domain.keys())
    ):
        raise ValueError(
            "chosen_by_domain, before_by_domain, after_by_domain, quotas_by_domain, "
            "and clusters_by_domain must share non-empty domain keys"
        )

    paired_diff_by_domain: dict[str, dict[str, float]] = {}
    for dom in _ordered_domains(list(keys)):
        c_map = chosen_by_domain[dom]
        b_map = before_by_domain[dom]
        a_map = after_by_domain[dom]
        q_keys = set(c_map.keys())
        if not q_keys or q_keys != set(b_map.keys()) or q_keys != set(a_map.keys()):
            raise ValueError(
                f"Domain {dom!r} must have matching non-empty query keys across chosen, before, and after"
            )
        n_d = len(q_keys)
        b_d = _validate_non_bool_int(quotas_by_domain[dom], f"quotas_by_domain[{dom}]", minimum=0)
        if b_d > n_d:
            raise ValueError(f"Quota {b_d} exceeds query count {n_d} in domain {dom!r}")
        p_d = float(b_d / n_d)

        diff_dom: dict[str, float] = {}
        for qid in sorted(q_keys, key=lambda q: q.encode("utf-8")):
            c_q = _validate_finite_real(c_map[qid], f"chosen[{dom!r}][{qid!r}]")
            b_q = _validate_finite_real(b_map[qid], f"before[{dom!r}][{qid!r}]")
            a_q = _validate_finite_real(a_map[qid], f"after[{dom!r}][{qid!r}]")
            if b_d == 0:
                rand_q = b_q
            elif b_d == n_d:
                rand_q = a_q
            else:
                # Equal to (1 - p_d) * b_q + p_d * a_q while exact when b_q == a_q in IEEE-754.
                rand_q = b_q + p_d * (a_q - b_q)
            diff_dom[qid] = float(c_q - rand_q)
        paired_diff_by_domain[dom] = diff_dom

    return stratified_cluster_bootstrap(
        paired_diff_by_domain,
        clusters_by_domain,
        draws=draws,
        seed=seed,
    )


def _extract_ci_bounds(summary: dict[str, Any], label: str) -> tuple[float, float, float]:
    """Validate and extract `(mean, ci95_low, ci95_high)` from a bootstrap summary dict."""
    if not isinstance(summary, dict) or "mean" not in summary or "ci95" not in summary:
        raise ValueError(f"{label} must contain 'mean' and 'ci95'")
    ci = summary["ci95"]
    if not isinstance(ci, (list, tuple)) or len(ci) != 2:
        raise ValueError(f"{label}.ci95 must have 2 elements, got {ci!r}")
    return (
        _validate_finite_real(summary["mean"], f"{label}.mean"),
        _validate_finite_real(ci[0], f"{label}.ci95[0]"),
        _validate_finite_real(ci[1], f"{label}.ci95[1]"),
    )


def _evaluate_scope_conditions(
    contrasts: dict[str, Any],
    *,
    tol_ndcg10: float,
    tol_hit1: float,
    scope_name: str,
) -> dict[str, Any]:
    """Evaluate all 5 CI conditions and point-estimate flags for one scope (`pooled` or domain)."""
    required = (
        "static_tol_vs_static_100",
        "qpaf_sa_tol_vs_qpaf_sa_100",
        "qpaf_sa_tol_vs_static_tol",
        "calls_qpaf_sa_tol_minus_static_tol",
        "latency_ms_qpaf_sa_tol_minus_static_tol",
    )
    for key in required:
        if key not in contrasts:
            raise ValueError(f"{scope_name} missing required contrast {key!r}")

    st_n_mean, st_n_lo, _ = _extract_ci_bounds(
        contrasts["static_tol_vs_static_100"]["ndcg10"], f"{scope_name}.static_self.ndcg10"
    )
    st_h_mean, st_h_lo, _ = _extract_ci_bounds(
        contrasts["static_tol_vs_static_100"]["hit1"], f"{scope_name}.static_self.hit1"
    )
    sa_n_mean, sa_n_lo, _ = _extract_ci_bounds(
        contrasts["qpaf_sa_tol_vs_qpaf_sa_100"]["ndcg10"], f"{scope_name}.qpaf_sa_self.ndcg10"
    )
    sa_h_mean, sa_h_lo, _ = _extract_ci_bounds(
        contrasts["qpaf_sa_tol_vs_qpaf_sa_100"]["hit1"], f"{scope_name}.qpaf_sa_self.hit1"
    )
    di_n_mean, di_n_lo, _ = _extract_ci_bounds(
        contrasts["qpaf_sa_tol_vs_static_tol"]["ndcg10"], f"{scope_name}.direct_ni.ndcg10"
    )
    di_h_mean, di_h_lo, _ = _extract_ci_bounds(
        contrasts["qpaf_sa_tol_vs_static_tol"]["hit1"], f"{scope_name}.direct_ni.hit1"
    )
    calls_mean, _, calls_hi = _extract_ci_bounds(
        contrasts["calls_qpaf_sa_tol_minus_static_tol"], f"{scope_name}.calls_delta"
    )
    lat_mean, _, lat_hi = _extract_ci_bounds(
        contrasts["latency_ms_qpaf_sa_tol_minus_static_tol"], f"{scope_name}.latency_delta"
    )

    conds = {
        "SelfRetain(static)": bool(st_n_lo > tol_ndcg10 and st_h_lo > tol_hit1),
        "SelfRetain(qpaf_sa)": bool(sa_n_lo > tol_ndcg10 and sa_h_lo > tol_hit1),
        "DirectNI": bool(di_n_lo > tol_ndcg10 and di_h_lo > tol_hit1),
        "CallsReduced": bool(calls_hi < 0.0),
        "LatencyFaster": bool(lat_hi < 0.0),
    }
    point_checks = {
        "SelfRetain(static)_point": bool(st_n_mean >= tol_ndcg10 and st_h_mean >= tol_hit1),
        "SelfRetain(qpaf_sa)_point": bool(sa_n_mean >= tol_ndcg10 and sa_h_mean >= tol_hit1),
        "DirectNI_point": bool(di_n_mean >= tol_ndcg10 and di_h_mean >= tol_hit1),
        "CallsReduced_point": bool(calls_mean < 0.0),
        "LatencyFaster_point": bool(lat_mean < 0.0),
    }
    call_pass = bool(
        conds["SelfRetain(static)"]
        and conds["SelfRetain(qpaf_sa)"]
        and conds["DirectNI"]
        and conds["CallsReduced"]
    )
    lat_pass = bool(
        conds["SelfRetain(static)"]
        and conds["SelfRetain(qpaf_sa)"]
        and conds["DirectNI"]
        and conds["LatencyFaster"]
    )
    return {
        "conditions": conds,
        "point_estimate_checks": point_checks,
        "call_saving_pass": call_pass,
        "live_latency_pass": lat_pass,
    }


def evaluate_router_verdicts(
    pooled_contrasts: dict[str, Any],
    per_domain_contrasts: dict[str, dict[str, Any]],
    cluster_counts: dict[str, int],
    *,
    tol_ndcg10: float = DEFAULT_TOL_NDCG10,
    tol_hit1: float = DEFAULT_TOL_HIT1,
) -> dict[str, Any]:
    """Evaluate 2-tier call-saving verdict, separate live-latency verdict, and `K_d = 1` guards."""
    tol_n = _validate_finite_real(tol_ndcg10, "tol_ndcg10")
    tol_h = _validate_finite_real(tol_hit1, "tol_hit1")
    if not cluster_counts or set(per_domain_contrasts.keys()) != set(cluster_counts.keys()):
        raise ValueError("per_domain_contrasts and cluster_counts must share non-empty domain keys")

    domains = _ordered_domains(list(cluster_counts.keys()))
    k_map = {d: _validate_non_bool_int(cluster_counts[d], f"cluster_counts[{d}]", minimum=1) for d in domains}
    single_domains = [d for d in domains if k_map[d] == 1]
    non_single_domains = [d for d in domains if k_map[d] > 1]
    k1_guard_triggered = bool(single_domains)

    pooled_eval = _evaluate_scope_conditions(
        pooled_contrasts, tol_ndcg10=tol_n, tol_hit1=tol_h, scope_name="pooled"
    )
    per_dom_eval = {
        d: _evaluate_scope_conditions(
            per_domain_contrasts[d], tol_ndcg10=tol_n, tol_hit1=tol_h, scope_name=f"domain[{d}]"
        )
        for d in domains
    }

    if not non_single_domains:
        call_verdict = "DEGENERATE_CLUSTERS_NO_VARIANCE"
        lat_verdict = "DEGENERATE_CLUSTERS_NO_VARIANCE"
    elif single_domains:
        if not pooled_eval["call_saving_pass"]:
            call_verdict = "CALL_SAVING_NOT_CONFIRMED"
        elif all(per_dom_eval[d]["call_saving_pass"] for d in non_single_domains):
            call_verdict = "CALL_SAVING_CONFIRMED"
        else:
            call_verdict = "CONDITIONAL_ON_SINGLE_CLUSTER_DOMAIN"

        if not pooled_eval["live_latency_pass"]:
            lat_verdict = "LIVE_LATENCY_FASTER_NOT_CONFIRMED"
        elif all(per_dom_eval[d]["live_latency_pass"] for d in non_single_domains):
            lat_verdict = "LIVE_LATENCY_FASTER_CONFIRMED"
        else:
            lat_verdict = "CONDITIONAL_ON_SINGLE_CLUSTER_DOMAIN"
    else:
        call_verdict = (
            "CALL_SAVING_CONFIRMED" if pooled_eval["call_saving_pass"] else "CALL_SAVING_NOT_CONFIRMED"
        )
        lat_verdict = (
            "LIVE_LATENCY_FASTER_CONFIRMED"
            if pooled_eval["live_latency_pass"]
            else "LIVE_LATENCY_FASTER_NOT_CONFIRMED"
        )

    return {
        "tol_ndcg10": float(tol_n),
        "tol_hit1": float(tol_h),
        "cluster_counts": k_map,
        "single_cluster_domains": single_domains,
        "non_single_cluster_domains": non_single_domains,
        "k1_guard_triggered": k1_guard_triggered,
        "call_saving_verdict": call_verdict,
        "live_latency_verdict": lat_verdict,
        "raw_latency_faster": bool(pooled_eval["conditions"]["LatencyFaster"]),
        "pooled_conditions": pooled_eval["conditions"],
        "pooled_point_estimate_checks": pooled_eval["point_estimate_checks"],
        "per_domain_conditions": {d: per_dom_eval[d]["conditions"] for d in domains},
        "per_domain_point_estimate_checks": {
            d: per_dom_eval[d]["point_estimate_checks"] for d in domains
        },
    }
