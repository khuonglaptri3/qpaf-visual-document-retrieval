"""Pure-NumPy multi-seed ranking math, stratified cluster bootstrap, and verdict classifier."""

from __future__ import annotations

import hashlib
import math
from numbers import Real
from typing import Any, Sequence

import numpy as np

SEEDS: tuple[int, ...] = (20260820, 20260821, 20260822)
BOOTSTRAP_DRAWS: int = 10_000
BOOTSTRAP_SEED: int = 20261209
TIE_TOL: float = 1e-12
G3_MAGNITUDE_REF: float = 0.01

MODEL_NAMES: tuple[str, ...] = ("trained_static", "qarf_v1", "qpaf_v1", "qarf_sa", "qpaf_sa")
TRACK_NAMES: tuple[str, ...] = ("tuned", "shared_recipe")
METRIC_NAMES: tuple[str, ...] = ("ndcg10", "hit1", "hit3", "recall1", "recall20")
CONFIRMATION_SUBSET_ORDER: tuple[str, ...] = ("finance_en", "biomedical", "esg", "economics")
PRIMARY_CONTRASTS: tuple[tuple[str, str, str], ...] = (
    ("qpaf_v1 - qarf_v1", "qpaf_v1", "qarf_v1"),
    ("qpaf_sa - qarf_sa", "qpaf_sa", "qarf_sa"),
    ("qpaf_sa - trained_static", "qpaf_sa", "trained_static"),
    ("qpaf_v1 - trained_static", "qpaf_v1", "trained_static"),
)


def _validate_finite_real(value: Any, name: str) -> float:
    """Validate that `value` is a finite real number (excluding bool)."""
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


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
    """Rank pages by score descending, breaking ties deterministically by UTF-8 bytes asc."""
    if not isinstance(scores_by_page, dict):
        raise ValueError(f"scores_by_page must be a dict, got {type(scores_by_page).__name__}")
    validated: dict[str, float] = {}
    for pid, raw_score in scores_by_page.items():
        if not isinstance(pid, str) or not pid:
            raise ValueError(f"Invalid page_id {pid!r} in scores_by_page")
        validated[pid] = _validate_finite_real(raw_score, f"score[{pid!r}]")
    return sorted(
        validated.keys(),
        key=lambda pid: (-validated[pid], pid.encode("utf-8")),
    )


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


def _resolve_seed_map(
    model: str,
    model_preds: dict[Any, dict[str, dict[str, float]]],
    seed: int,
) -> dict[str, dict[str, float]]:
    """Resolve `{qid: {page_id: score}}` for `seed`, handling int/str keys and static fallback."""
    seed_str = str(seed)
    if seed_str in model_preds:
        return model_preds[seed_str]
    if seed in model_preds:
        return model_preds[seed]
    if model == "trained_static" and "static" in model_preds:
        return model_preds["static"]
    raise ValueError(f"Missing predictions for model {model!r}, seed {seed_str!r}")


def compute_multiseed_query_metrics(
    predictions_by_model_seed: dict[str, dict[str, dict[str, dict[str, float]]]],
    original_qrels: dict[str, dict[str, float]],
    locked_qids: Sequence[str],
    *,
    graded: bool,
) -> dict[str, Any]:
    """Compute per-seed metrics, 3-seed metric averages, and separate score-averaged ensemble."""
    qids = list(locked_qids)
    if not qids or len(set(qids)) != len(qids):
        raise ValueError("locked_qids must be non-empty without duplicates")
    if not predictions_by_model_seed:
        raise ValueError("predictions_by_model_seed must not be empty")

    # Pre-validate qrels once across locked queries.
    validated_qrels = {qid: dict(original_qrels.get(qid, {})) for qid in qids}
    for qid, q_map in validated_qrels.items():
        _positive_qrels(q_map)

    per_seed: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    seed_averaged_per_query: dict[str, dict[str, dict[str, float]]] = {}
    ensemble_score_averaged: dict[str, dict[str, dict[str, float]]] = {}

    for model, model_preds in predictions_by_model_seed.items():
        if not isinstance(model_preds, dict):
            raise ValueError(f"Predictions for {model!r} must be a dict")
        per_seed[model] = {}
        resolved_by_seed: dict[str, dict[str, dict[str, float]]] = {}
        for seed in SEEDS:
            seed_str = str(seed)
            s_map = _resolve_seed_map(model, model_preds, seed)
            resolved_by_seed[seed_str] = s_map
            per_seed[model][seed_str] = {}
            for qid in qids:
                if qid not in s_map:
                    raise ValueError(
                        f"Missing predictions for model={model!r}, seed={seed_str!r}, qid={qid!r}"
                    )
                ranked = rank_pages(s_map[qid])
                per_seed[model][seed_str][qid] = score_query_ranking(
                    ranked, validated_qrels[qid], graded=graded
                )

        seed_averaged_per_query[model] = {}
        ensemble_score_averaged[model] = {}
        num_seeds = float(len(SEEDS))

        for qid in qids:
            seed_averaged_per_query[model][qid] = {
                metric: float(
                    sum(per_seed[model][str(s)][qid][metric] for s in SEEDS) / num_seeds
                )
                for metric in METRIC_NAMES
            }

            first_scores = resolved_by_seed[str(SEEDS[0])][qid]
            ref_pages = set(first_scores.keys())
            for seed in SEEDS[1:]:
                other_pages = set(resolved_by_seed[str(seed)][qid].keys())
                if other_pages != ref_pages:
                    raise ValueError(
                        f"Candidate page mismatch across seeds for model={model!r}, qid={qid!r}"
                    )
            avg_scores = {
                pid: float(
                    sum(float(resolved_by_seed[str(s)][qid][pid]) for s in SEEDS) / num_seeds
                )
                for pid in ref_pages
            }
            ens_ranked = rank_pages(avg_scores)
            ensemble_score_averaged[model][qid] = score_query_ranking(
                ens_ranked, validated_qrels[qid], graded=graded
            )

    return {
        "per_seed": per_seed,
        "seed_averaged_per_query": seed_averaged_per_query,
        "ensemble_score_averaged": ensemble_score_averaged,
    }


def compute_wtl(
    deltas_by_qid: dict[str, float],
    qids: Sequence[str],
    *,
    tie_tol: float = TIE_TOL,
) -> dict[str, int]:
    """Count wins (`> tie_tol`), ties (`|d| <= tie_tol`), and losses (`< -tie_tol`)."""
    tol = _validate_finite_real(tie_tol, "tie_tol")
    if tol < 0.0:
        raise ValueError(f"tie_tol must be non-negative, got {tol}")

    win = 0
    tie = 0
    loss = 0
    for qid in qids:
        if qid not in deltas_by_qid:
            raise ValueError(f"Missing delta for query {qid!r}")
        delta = _validate_finite_real(deltas_by_qid[qid], f"delta[{qid!r}]")
        if delta > tol:
            win += 1
        elif delta < -tol:
            loss += 1
        else:
            tie += 1
    return {"win": win, "tie": tie, "loss": loss}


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


def build_subset_clusters(
    locked_qids: Sequence[str],
    original_qrels: dict[str, dict[str, float]],
    original_page_to_doc: dict[str, str],
) -> dict[str, Any]:
    """Build within-subset connected components on `(qid, positive_doc_id)` bipartite graph."""
    qids = list(locked_qids)
    if len(set(qids)) != len(qids):
        raise ValueError("locked_qids must not contain duplicates")
    if not qids:
        return {"cluster_count": 0, "clusters": [], "cluster_of_query": {}}

    uf = _UnionFind()
    no_pos_qids: set[str] = set()
    for qid in sorted(qids, key=lambda q: q.encode("utf-8")):
        positives = _positive_qrels(original_qrels.get(qid, {}))
        if not positives:
            no_pos_qids.add(qid)
            continue
        q_node = ("q", qid)
        for pid in sorted(positives):
            if pid not in original_page_to_doc:
                raise ValueError(
                    f"Missing original_page_to_doc mapping for positive page {pid!r} of query {qid!r}"
                )
            did = str(original_page_to_doc[pid]).strip()
            if not did:
                raise ValueError(
                    f"Empty doc_id in original_page_to_doc for positive page {pid!r}"
                )
            uf.union(q_node, ("doc", did))

    grouped: dict[str, list[str]] = {}
    cluster_of_query: dict[str, str] = {}
    for qid in qids:
        if qid in no_pos_qids:
            cid = f"__no_pos__::{qid}"
        else:
            root = uf.find(("q", qid))
            cid = f"{root[0]}::{root[1]}"
        cluster_of_query[qid] = cid
        grouped.setdefault(cid, []).append(qid)

    clusters = [
        sorted(members, key=lambda q: q.encode("utf-8"))
        for members in grouped.values()
    ]
    clusters.sort(key=lambda c: (c[0].encode("utf-8"), len(c)))
    return {
        "cluster_count": len(clusters),
        "clusters": clusters,
        "cluster_of_query": cluster_of_query,
    }


def _ordered_subset_names(subset_names: Sequence[str]) -> list[str]:
    """Order subsets canonically (`finance_en`, `biomedical`, `esg`, `economics`, then sorted)."""
    name_set = set(subset_names)
    ordered = [slug for slug in CONFIRMATION_SUBSET_ORDER if slug in name_set]
    ordered.extend(sorted(name_set - set(ordered)))
    return ordered


def _alpha_ci_spec(alpha: float) -> tuple[str, float, float]:
    """Map two-sided alpha level (e.g. 0.05 or 0.025) to `(ci_key, pct_low, pct_high)`."""
    alpha_f = _validate_finite_real(alpha, "alpha")
    if not (0.0 < alpha_f < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha_f}")
    if math.isclose(alpha_f, 0.05, rel_tol=0.0, abs_tol=1e-12):
        key = "ci95"
    elif math.isclose(alpha_f, 0.025, rel_tol=0.0, abs_tol=1e-12):
        key = "ci975"
    else:
        pct_str = f"{(1.0 - alpha_f) * 100.0:g}".replace(".", "")
        key = f"ci{pct_str}"
    pct_low = 100.0 * (alpha_f / 2.0)
    pct_high = 100.0 * (1.0 - alpha_f / 2.0)
    return key, pct_low, pct_high


def _summarize_bootstrap_draws(
    obs_mean: float,
    boot_draws: np.ndarray,
    alpha_specs: Sequence[tuple[str, float, float]],
    *,
    is_constant: bool = False,
) -> dict[str, Any]:
    """Compute bootstrap std, variance, and percentile CIs for one scalar vector."""
    if is_constant:
        var = 0.0
        std = 0.0
        ci_map = {key: [float(obs_mean), float(obs_mean)] for key, _, _ in alpha_specs}
    else:
        var = float(np.var(boot_draws, ddof=0))
        std = float(np.sqrt(var))
        pct_points = [p for _, lo, hi in alpha_specs for p in (lo, hi)]
        pct_vals = np.percentile(boot_draws, pct_points)
        ci_map = {
            key: [float(pct_vals[2 * idx]), float(pct_vals[2 * idx + 1])]
            for idx, (key, _, _) in enumerate(alpha_specs)
        }
    return {
        "mean": float(obs_mean),
        "bootstrap_std": std,
        "bootstrap_var": var,
        **ci_map,
    }


def _subset_rng_seed(base_seed: int, subset_name: str) -> int:
    """Derive a deterministic per-subset RNG seed independent of subset dict ordering."""
    digest = hashlib.sha256(f"{int(base_seed)}::{subset_name}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def stratified_cluster_bootstrap(
    deltas_by_subset: dict[str, dict[str, float]],
    clusters_by_subset: dict[str, list[list[str]]],
    locked_counts_by_subset: dict[str, int],
    *,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    alpha_levels: tuple[float, ...] = (0.05, 0.025),
) -> dict[str, Any]:
    """Run within-subset stratified document-clustered bootstrap preserving locked weights."""
    if isinstance(draws, bool) or not isinstance(draws, int) or draws < 1:
        raise ValueError(f"draws must be a positive integer, got {draws!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    if not deltas_by_subset:
        raise ValueError("deltas_by_subset must not be empty")
    if set(deltas_by_subset.keys()) != set(clusters_by_subset.keys()) or set(
        deltas_by_subset.keys()
    ) != set(locked_counts_by_subset.keys()):
        raise ValueError(
            "deltas_by_subset, clusters_by_subset, and locked_counts_by_subset must share keys"
        )

    alpha_specs = [_alpha_ci_spec(a) for a in alpha_levels]
    subsets = _ordered_subset_names(list(deltas_by_subset.keys()))

    total_locked = 0
    for slug in subsets:
        n_locked = locked_counts_by_subset[slug]
        if isinstance(n_locked, bool) or not isinstance(n_locked, int) or n_locked < 1:
            raise ValueError(f"locked_counts_by_subset[{slug!r}] must be >= 1, got {n_locked!r}")
        total_locked += n_locked

    weights = {slug: float(locked_counts_by_subset[slug] / total_locked) for slug in subsets}
    boot_by_subset: dict[str, np.ndarray] = {}
    obs_means: dict[str, float] = {}
    by_subset_out: dict[str, dict[str, Any]] = {}
    single_cluster_subsets: list[str] = []
    cluster_counts_by_subset: dict[str, int] = {}

    for slug in subsets:
        q_deltas = deltas_by_subset[slug]
        clusters = clusters_by_subset[slug]
        if not clusters:
            raise ValueError(f"clusters_by_subset[{slug!r}] must not be empty")

        flat_qids: list[str] = []
        cluster_sums_list: list[float] = []
        cluster_sizes_list: list[float] = []
        for c_idx, cluster in enumerate(clusters):
            if not cluster:
                raise ValueError(f"Empty cluster at index {c_idx} in subset {slug!r}")
            c_sum = 0.0
            for qid in cluster:
                if qid not in q_deltas:
                    raise ValueError(f"Missing delta for query {qid!r} in subset {slug!r}")
                c_sum += _validate_finite_real(q_deltas[qid], f"delta[{slug!r}][{qid!r}]")
                flat_qids.append(qid)
            cluster_sums_list.append(c_sum)
            cluster_sizes_list.append(float(len(cluster)))

        if len(set(flat_qids)) != len(flat_qids):
            raise ValueError(f"Duplicate query IDs across clusters in subset {slug!r}")
        if len(flat_qids) != locked_counts_by_subset[slug] or set(flat_qids) != set(q_deltas.keys()):
            raise ValueError(
                f"Cluster query set for {slug!r} does not match locked count {locked_counts_by_subset[slug]}"
            )

        cluster_sums = np.asarray(cluster_sums_list, dtype=np.float64)
        cluster_sizes = np.asarray(cluster_sizes_list, dtype=np.float64)
        k_d = len(clusters)
        cluster_counts_by_subset[slug] = k_d
        obs_d = float(cluster_sums.sum() / cluster_sizes.sum())
        obs_means[slug] = obs_d

        if k_d == 1:
            single_cluster_subsets.append(slug)
            boot_d = np.full(draws, obs_d, dtype=np.float64)
        else:
            rng = np.random.default_rng(_subset_rng_seed(seed, slug))
            boot_d = np.empty(draws, dtype=np.float64)
            chunk_size = max(1, min(draws, 10_000_000 // k_d))
            pos = 0
            while pos < draws:
                cur = min(chunk_size, draws - pos)
                idx_mat = rng.integers(0, k_d, size=(cur, k_d))
                sums = cluster_sums[idx_mat].sum(axis=1)
                counts = cluster_sizes[idx_mat].sum(axis=1)
                boot_d[pos : pos + cur] = sums / counts
                pos += cur

        boot_by_subset[slug] = boot_d
        summary_d = _summarize_bootstrap_draws(
            obs_d, boot_d, alpha_specs, is_constant=(k_d == 1)
        )
        summary_d["queries"] = int(locked_counts_by_subset[slug])
        summary_d["clusters"] = int(k_d)
        summary_d["weight"] = float(weights[slug])
        by_subset_out[slug] = summary_d

    obs_pooled = float(sum(weights[slug] * obs_means[slug] for slug in subsets))
    boot_pooled = np.zeros(draws, dtype=np.float64)
    variance_contributions: dict[str, float] = {}
    for slug in subsets:
        w = weights[slug]
        boot_pooled += w * boot_by_subset[slug]
        variance_contributions[slug] = float((w ** 2) * by_subset_out[slug]["bootstrap_var"])

    pooled_constant = all(cluster_counts_by_subset[slug] == 1 for slug in subsets)
    pooled_out = _summarize_bootstrap_draws(
        obs_pooled, boot_pooled, alpha_specs, is_constant=pooled_constant
    )
    pooled_out["queries"] = int(total_locked)
    pooled_out["clusters"] = int(sum(cluster_counts_by_subset.values()))
    pooled_out["weights"] = weights
    pooled_out["variance_contributions"] = variance_contributions
    if "finance_en" in subsets:
        pooled_out["finance_en_variance_contribution"] = variance_contributions["finance_en"]

    num_subsets = float(len(subsets))
    obs_macro = float(sum(obs_means[slug] for slug in subsets) / num_subsets)
    boot_macro = np.zeros(draws, dtype=np.float64)
    for slug in subsets:
        boot_macro += boot_by_subset[slug]
    boot_macro /= num_subsets

    macro_out = _summarize_bootstrap_draws(
        obs_macro, boot_macro, alpha_specs, is_constant=pooled_constant
    )
    macro_out["subset_count"] = int(len(subsets))
    macro_out["queries"] = int(total_locked)
    macro_out["clusters"] = int(sum(cluster_counts_by_subset.values()))

    return {
        "draws": int(draws),
        "seed": int(seed),
        "subsets": subsets,
        "locked_counts_by_subset": {slug: int(locked_counts_by_subset[slug]) for slug in subsets},
        "weights": weights,
        "cluster_counts_by_subset": cluster_counts_by_subset,
        "single_cluster_subsets": single_cluster_subsets,
        "pooled_ci_conditional_on_single_finance_cluster": (
            cluster_counts_by_subset.get("finance_en") == 1
        ),
        "by_subset": by_subset_out,
        "pooled": pooled_out,
        "macro_equal": macro_out,
    }


def _extract_seed_means(per_seed_means: dict[Any, float], label: str) -> dict[str, float]:
    """Extract and validate finite per-seed means for all 3 pre-registered seeds."""
    if not isinstance(per_seed_means, dict):
        raise ValueError(f"{label} must be a dict")
    out: dict[str, float] = {}
    for seed in SEEDS:
        seed_str = str(seed)
        if seed_str in per_seed_means:
            raw = per_seed_means[seed_str]
        elif seed in per_seed_means:
            raw = per_seed_means[seed]
        else:
            raise ValueError(f"{label} missing seed {seed_str!r}")
        out[seed_str] = _validate_finite_real(raw, f"{label}[{seed_str!r}]")
    return out


def _validate_ci_summary(
    summary: dict[str, Any],
    ci_key: str,
    label: str,
) -> tuple[float, float, float]:
    """Extract `(mean, ci_low, ci_high)` from a bootstrap summary dictionary."""
    if not isinstance(summary, dict) or "mean" not in summary or ci_key not in summary:
        raise ValueError(f"{label} must contain 'mean' and {ci_key!r}")
    mean_val = _validate_finite_real(summary["mean"], f"{label}.mean")
    ci_vals = summary[ci_key]
    if not isinstance(ci_vals, (list, tuple)) or len(ci_vals) != 2:
        raise ValueError(f"{label}.{ci_key} must be a 2-element interval, got {ci_vals!r}")
    ci_low = _validate_finite_real(ci_vals[0], f"{label}.{ci_key}[0]")
    ci_high = _validate_finite_real(ci_vals[1], f"{label}.{ci_key}[1]")
    return mean_val, ci_low, ci_high


def evaluate_contrast_pass(
    pooled_summary: dict[str, Any],
    per_seed_means_pooled: dict[str, float],
    *,
    v2_pooled_summary: dict[str, Any] | None = None,
    v2_per_seed_means: dict[str, float] | None = None,
    finance_k: int = 6,
    ci_key: str = "ci95",
) -> dict[str, Any]:
    """Evaluate §5.2.3 & §5.3.1 PASS criteria including `K_finance_en == 1` replication guard."""
    if isinstance(finance_k, bool) or not isinstance(finance_k, int) or finance_k < 1:
        raise ValueError(f"finance_k must be >= 1, got {finance_k!r}")

    pooled_mean, ci_low, ci_high = _validate_ci_summary(pooled_summary, ci_key, "pooled_summary")
    seed_means = _extract_seed_means(per_seed_means_pooled, "per_seed_means_pooled")
    pos_seed_count = sum(1 for v in seed_means.values() if v > 0.0)
    all_seeds_pos = pos_seed_count == len(SEEDS)
    ci_lower_pos = ci_low > 0.0
    pass_base_pooled = bool(ci_lower_pos and all_seeds_pos)
    meets_g3_ref = bool(pooled_mean >= G3_MAGNITUDE_REF)

    v2_block: dict[str, Any] | None = None
    pass_base_v2: bool | None = None
    if v2_pooled_summary is not None or v2_per_seed_means is not None:
        if v2_pooled_summary is None or v2_per_seed_means is None:
            raise ValueError(
                "v2_pooled_summary and v2_per_seed_means must be provided together"
            )
        v2_mean, v2_low, v2_high = _validate_ci_summary(
            v2_pooled_summary, ci_key, "v2_pooled_summary"
        )
        v2_seed_means = _extract_seed_means(v2_per_seed_means, "v2_per_seed_means")
        v2_pos_count = sum(1 for v in v2_seed_means.values() if v > 0.0)
        v2_all_pos = v2_pos_count == len(SEEDS)
        v2_low_pos = v2_low > 0.0
        pass_base_v2 = bool(v2_low_pos and v2_all_pos)
        v2_block = {
            "mean": v2_mean,
            "ci": [v2_low, v2_high],
            "ci_lower_positive": v2_low_pos,
            "per_seed_means": v2_seed_means,
            "positive_seed_count": v2_pos_count,
            "all_seeds_positive": v2_all_pos,
            "pass_base_v2_pooled": pass_base_v2,
        }

    is_single_finance = finance_k == 1
    if is_single_finance:
        if pass_base_v2 is None:
            raise ValueError(
                "v2_pooled_summary and v2_per_seed_means are required when finance_k == 1"
            )
        if pass_base_pooled and pass_base_v2:
            passed = True
            status = "PASS"
        elif pass_base_pooled and not pass_base_v2:
            passed = False
            status = "CONDITIONAL_ON_SINGLE_FINANCE_CLUSTER"
        else:
            passed = False
            status = "NOT_CONFIRMED"
    else:
        passed = pass_base_pooled
        status = "PASS" if passed else "NOT_CONFIRMED"

    return {
        "passed": passed,
        "status": status,
        "ci_key": ci_key,
        "mean": pooled_mean,
        "ci": [ci_low, ci_high],
        "ci_lower_positive": ci_lower_pos,
        "per_seed_means": seed_means,
        "positive_seed_count": pos_seed_count,
        "all_seeds_positive": all_seeds_pos,
        "pass_base_pooled": pass_base_pooled,
        "meets_g3_0p01_ref": meets_g3_ref,
        "g3_magnitude_ref": G3_MAGNITUDE_REF,
        "finance_k": int(finance_k),
        "pooled_ci_conditional_on_single_finance_cluster": is_single_finance,
        "v2_replication": v2_block,
    }


def _lookup_contrast(
    contrasts: dict[str, Any],
    primary_key: str,
    alias_key: str | None = None,
) -> dict[str, Any]:
    """Fetch a required contrast evaluation allowing canonical or short static alias keys."""
    if primary_key in contrasts:
        return contrasts[primary_key]
    if alias_key and alias_key in contrasts:
        return contrasts[alias_key]
    raise ValueError(f"Missing contrast {primary_key!r} in track results")


def _axis1_class(v1_passed: bool, sa_passed: bool) -> str:
    """Classify Axis 1 (`QPAF - QARF`) outcome per §5.3.3."""
    if v1_passed and sa_passed:
        return "BOTH_V1_AND_SA"
    if v1_passed:
        return "V1_ONLY"
    if sa_passed:
        return "SA_ONLY"
    return "NEITHER"


def _axis1_pass_set(classification: str) -> frozenset[str]:
    """Return confirmed formulation set corresponding to an Axis 1 classification."""
    if classification == "BOTH_V1_AND_SA":
        return frozenset({"v1", "sa"})
    if classification == "V1_ONLY":
        return frozenset({"v1"})
    if classification == "SA_ONLY":
        return frozenset({"sa"})
    return frozenset()


def _reconcile_axis1(tuned_cls: str, shared_cls: str) -> dict[str, Any]:
    """Reconcile Tuned vs Shared-recipe classifications on Axis 1 per §5.3.5."""
    t_set = _axis1_pass_set(tuned_cls)
    s_set = _axis1_pass_set(shared_cls)
    intersection = sorted(t_set & s_set)

    if t_set == s_set:
        token = "CONCORDANT"
        statement_vi = f"Hai nhánh Tuned và Shared-recipe đồng thuận: {tuned_cls}."
    elif s_set < t_set:
        token = "PASS_IN_TUNED_UNCONFIRMED_IN_SHARED"
        statement_vi = "đạt tiêu chí xác nhận ở nhánh Tuned, chưa xác nhận ở nhánh Shared-recipe"
    elif t_set < s_set:
        token = "PASS_IN_SHARED_UNCONFIRMED_IN_TUNED"
        statement_vi = "đạt tiêu chí xác nhận ở nhánh Shared-recipe, chưa xác nhận ở nhánh Tuned"
    else:
        token = "SPLIT_FORMULATION"
        statement_vi = (
            f"Hai nhánh lệch công thức (Tuned={tuned_cls}, Shared-recipe={shared_cls}); "
            "không khẳng định khác biệt giữa các công thức hay giữa hai nhánh, "
            f"giới hạn phần giao xác nhận chung: {intersection}."
        )

    return {
        "token": token,
        "tuned_classification": tuned_cls,
        "shared_recipe_classification": shared_cls,
        "confirmed_intersection": intersection,
        "requires_direct_did_ci_for_cross_track_claim": True,
        "prohibited_claims": [
            "tuning-dependent",
            "disappears when tuned",
            "statistically different between tracks without direct difference-of-differences CI",
        ],
        "standard_statement_vi": statement_vi,
    }


def _reconcile_axis2(tuned_cls: str, shared_cls: str) -> dict[str, Any]:
    """Reconcile Tuned vs Shared-recipe classifications on Axis 2 per §5.3.5."""
    confirmed = "DEPLOYABLE_SA_STAGE1_CONFIRMED"
    if tuned_cls == shared_cls:
        token = "CONCORDANT"
        intersection = ["qpaf_sa - trained_static"] if tuned_cls == confirmed else []
        statement_vi = f"Hai nhánh Tuned và Shared-recipe đồng thuận: {tuned_cls}."
    elif tuned_cls == confirmed:
        token = "PASS_IN_TUNED_UNCONFIRMED_IN_SHARED"
        intersection = []
        statement_vi = "đạt tiêu chí xác nhận ở nhánh Tuned, chưa xác nhận ở nhánh Shared-recipe"
    else:
        token = "PASS_IN_SHARED_UNCONFIRMED_IN_TUNED"
        intersection = []
        statement_vi = "đạt tiêu chí xác nhận ở nhánh Shared-recipe, chưa xác nhận ở nhánh Tuned"

    return {
        "token": token,
        "tuned_classification": tuned_cls,
        "shared_recipe_classification": shared_cls,
        "confirmed_intersection": intersection,
        "requires_direct_did_ci_for_cross_track_claim": True,
        "prohibited_claims": [
            "tuning-dependent",
            "disappears when tuned",
            "statistically different between tracks without direct difference-of-differences CI",
        ],
        "standard_statement_vi": statement_vi,
    }


def classify_verdict(track_results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Classify Axis 1, Axis 2, Bonferroni secondary check, and reconciliations per §5.3."""
    for track in TRACK_NAMES:
        if track not in track_results:
            raise ValueError(f"track_results missing required track {track!r}")

    axis1_by_track: dict[str, dict[str, Any]] = {}
    axis2_by_track: dict[str, dict[str, Any]] = {}
    bonferroni_by_track: dict[str, dict[str, Any]] = {}

    for track in TRACK_NAMES:
        tdata = track_results[track]
        contrasts = tdata["contrasts"] if isinstance(tdata, dict) and "contrasts" in tdata else tdata
        c_v1 = _lookup_contrast(contrasts, "qpaf_v1 - qarf_v1")
        c_sa = _lookup_contrast(contrasts, "qpaf_sa - qarf_sa")
        c_sa_static = _lookup_contrast(contrasts, "qpaf_sa - trained_static", "qpaf_sa - static")
        c_v1_static = _lookup_contrast(contrasts, "qpaf_v1 - trained_static", "qpaf_v1 - static")

        a1_cls = _axis1_class(bool(c_v1["passed"]), bool(c_sa["passed"]))
        axis1_by_track[track] = {
            "classification": a1_cls,
            "v1_passed": bool(c_v1["passed"]),
            "sa_passed": bool(c_sa["passed"]),
            "v1_status": c_v1["status"],
            "sa_status": c_sa["status"],
            "v1_meets_g3_0p01_ref": bool(c_v1["meets_g3_0p01_ref"]),
            "sa_meets_g3_0p01_ref": bool(c_sa["meets_g3_0p01_ref"]),
        }

        a2_cls = (
            "DEPLOYABLE_SA_STAGE1_CONFIRMED"
            if bool(c_sa_static["passed"])
            else "DEPLOYABLE_STAGE1_OPEN"
        )
        axis2_by_track[track] = {
            "classification": a2_cls,
            "primary_contrast": "qpaf_sa - trained_static",
            "sa_static_passed": bool(c_sa_static["passed"]),
            "sa_static_status": c_sa_static["status"],
            "secondary_v1_static_passed": bool(c_v1_static["passed"]),
            "secondary_v1_static_status": c_v1_static["status"],
        }

        bonf_raw = tdata.get("bonferroni_static") if isinstance(tdata, dict) else None
        if isinstance(bonf_raw, dict):
            b_sa = _lookup_contrast(bonf_raw, "qpaf_sa - trained_static", "qpaf_sa - static")
            b_v1 = _lookup_contrast(bonf_raw, "qpaf_v1 - trained_static", "qpaf_v1 - static")
            bonferroni_by_track[track] = {
                "available": True,
                "alpha_per_test": 0.025,
                "ci_key": "ci975",
                "qpaf_sa - trained_static": {
                    "passed": bool(b_sa["passed"]),
                    "status": b_sa["status"],
                    "ci": b_sa["ci"],
                    "mean": b_sa["mean"],
                },
                "qpaf_v1 - trained_static": {
                    "passed": bool(b_v1["passed"]),
                    "status": b_v1["status"],
                    "ci": b_v1["ci"],
                    "mean": b_v1["mean"],
                },
                "dual_classification": _axis1_class(bool(b_v1["passed"]), bool(b_sa["passed"])),
            }
        else:
            bonferroni_by_track[track] = {
                "available": False,
                "alpha_per_test": 0.025,
                "ci_key": "ci975",
            }

    return {
        "axis1": {
            "tuned": axis1_by_track["tuned"],
            "shared_recipe": axis1_by_track["shared_recipe"],
            "reconciliation": _reconcile_axis1(
                axis1_by_track["tuned"]["classification"],
                axis1_by_track["shared_recipe"]["classification"],
            ),
        },
        "axis2": {
            "scope": "stage1_ndcg10_qwen_off",
            "scope_note": (
                "Strictly scoped to Stage-1 nDCG@10 with Qwen3-Reranker-4B OFF; "
                "does not generalize to full Qwen-enabled reranking pipelines."
            ),
            "tuned": axis2_by_track["tuned"],
            "shared_recipe": axis2_by_track["shared_recipe"],
            "reconciliation": _reconcile_axis2(
                axis2_by_track["tuned"]["classification"],
                axis2_by_track["shared_recipe"]["classification"],
            ),
        },
        "bonferroni_static_secondary": bonferroni_by_track,
    }
