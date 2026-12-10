"""Offline Phase-1 router analyzer, policy locker, pre-seal parity verifier & create-once opener."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from audit_live_sets import FORBIDDEN_FIELDS, LIVE_SPECS, compute_allowed_page_ids_sha256
from router_math import (
    ARMS,
    DEFAULT_BOOTSTRAP_DRAWS,
    DEFAULT_BOOTSTRAP_SEED,
    DEFAULT_CHANNEL_DEPTH,
    DEFAULT_LAMBDA_TRANSFER,
    DEFAULT_MC_RANDOM_DRAWS,
    DEFAULT_TOL_HIT1,
    DEFAULT_TOL_NDCG10,
    DEFAULT_TOP_K,
    DEFAULT_WILLIAMS_SEED,
    METRIC_NAMES,
    TIE_TOL,
    _ordered_domains,
    _positive_qrels,
    _validate_finite_real,
    _validate_non_bool_int,
    build_connected_doc_clusters,
    compute_aurc_vs_random,
    compute_help_harm_summary,
    compute_stage1_gap,
    enumerate_feasible_thresholds,
    evaluate_router_verdicts,
    exact_random_expectation,
    fit_lodo_ridge_utility_diagnostic,
    minmax,
    ordered_positions,
    paired_router_vs_random_bootstrap,
    score_full_pool,
    score_labgate_numpy,
    score_query_ranking,
    select_tau_25pct,
    select_tau_tol,
    stratified_cluster_bootstrap,
    stratified_random_curve_by_domain,
    top_k_pages,
    verify_williams_balance,
)

SCHEMA_VERSION: str = "1.0"
L4_RATE_USD_PER_S: float = 0.000206
OFFLINE_ARMS: tuple[str, ...] = ("static", "qpaf_sa", "qpaf_v1")
LIVE_FAMILIES: tuple[str, ...] = ("static", "qpaf_sa")
BUDGET_GRID_FRACTIONS: tuple[float, ...] = (0.0, 0.25, 0.50, 0.75, 1.0)


def _sha256_bytes(data: bytes) -> str:
    """Return lowercase hexadecimal SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def _compute_sha256(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file on disk."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Missing file for SHA-256 computation: {target}")
    digest = hashlib.sha256()
    with target.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_bool(value: Any, name: str) -> bool:
    """Validate that `value` is a strict Python bool (not int/str/None)."""
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {value!r}")
    return value


def _assert_no_forbidden_keys(obj: Any, *, reject_qrels_key: bool = False) -> None:
    """Recursively reject forbidden keys (and optionally raw `qrels` keys) in any payload."""
    if isinstance(obj, dict):
        keys = set(obj.keys())
        forbidden = keys & FORBIDDEN_FIELDS
        if forbidden:
            raise ValueError(f"Payload contains forbidden fields: {sorted(forbidden)}")
        if reject_qrels_key:
            qrels_hits = {k for k in keys if str(k).lower() in {"qrels", "qrels_by_domain"}}
            if qrels_hits:
                raise ValueError(f"Refusing payload containing qrels keys: {sorted(qrels_hits)}")
        for value in obj.values():
            _assert_no_forbidden_keys(value, reject_qrels_key=reject_qrels_key)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_forbidden_keys(item, reject_qrels_key=reject_qrels_key)


def _canonical_json_bytes(
    payload: Any,
    *,
    sort_keys: bool = True,
    reject_qrels_key: bool = False,
) -> bytes:
    """Serialize payload as canonical UTF-8 LF JSON rejecting NaN/Inf and forbidden keys."""
    _assert_no_forbidden_keys(payload, reject_qrels_key=reject_qrels_key)
    return (
        json.dumps(
            payload,
            indent=2,
            sort_keys=sort_keys,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _write_json_new(
    path: Path,
    payload: Any,
    *,
    reject_qrels_key: bool = False,
) -> bytes:
    """Write canonical JSON create-once (`xb`); raises FileExistsError if destination exists."""
    target = Path(path)
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = _canonical_json_bytes(payload, sort_keys=True, reject_qrels_key=reject_qrels_key)
    with target.open("xb") as handle:
        handle.write(raw)
    return raw


def _write_json_atomic(
    path: Path,
    payload: Any,
    *,
    reject_qrels_key: bool = False,
) -> bytes:
    """Atomically write canonical UTF-8 JSON rejecting NaN/Inf and forbidden keys."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = _canonical_json_bytes(payload, sort_keys=True, reject_qrels_key=reject_qrels_key)
    tmp = target.with_name(f"{target.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, target)
    return raw


def _load_json_file(path: Path, label: str) -> Any:
    """Load UTF-8 JSON file, raising FileNotFoundError with context if missing."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Missing {label} file: {target}")
    return json.loads(target.read_bytes().decode("utf-8"))


def _find_repo_root(start: Path) -> Path:
    """Locate the current worktree/checkout root containing the live-router task directory."""
    for candidate in (start, *start.parents):
        if (candidate / "docs" / "reports" / "tasks" / "qpaf-router-live-20261210").is_dir():
            return candidate
    return start.parent


def _find_data_root(repo_root: Path) -> Path:
    """Locate data root (`repo_root`, or main checkout when `repo_root` is a git worktree)."""
    sentinel = Path("data") / "raw" / "vidoseek-e91a92b" / "vidoseek.json"
    if (repo_root / sentinel).is_file():
        return repo_root
    if (repo_root / ".git").is_file():
        for candidate in repo_root.parents:
            if (candidate / sentinel).is_file():
                return candidate
    return repo_root


def _resolve_predictions_by_domain(
    predictions_by_domain: dict[str, Path] | None,
    physics_predictions_path: Path | None,
    energy_predictions_path: Path | None,
) -> dict[str, Path]:
    """Resolve and validate `{slug: Path}` for both `physics` and `energy`."""
    if predictions_by_domain is not None:
        resolved = {str(k): Path(v) for k, v in predictions_by_domain.items()}
    else:
        if physics_predictions_path is None or energy_predictions_path is None:
            raise ValueError(
                "Must provide either predictions_by_domain or both physics/energy predictions paths"
            )
        resolved = {
            "physics": Path(physics_predictions_path),
            "energy": Path(energy_predictions_path),
        }
    if set(resolved.keys()) != {"physics", "energy"}:
        raise ValueError(f"Expected predictions for physics and energy, got {sorted(resolved.keys())}")
    return resolved


def _cache_pair_key(
    model: str,
    revision: str,
    prompt_sha256: str,
    max_length: int,
    query_text: str,
    page_id: str,
    ocr_text: str,
) -> str:
    """Compute Phase-1 SHA-256 cache key for `(query_text, page_id, ocr_text)`."""
    q_sha = _sha256_bytes(query_text.encode("utf-8"))
    o_sha = _sha256_bytes(ocr_text.encode("utf-8"))
    payload = json.dumps(
        [model, revision, prompt_sha256, int(max_length), q_sha, page_id, o_sha],
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _load_queries_map(queries_json_path: Path) -> dict[str, str]:
    """Load `{query_id: query_text}` from `vidoseek.json` or `{qid: text}` / `queries.json`."""
    raw = _load_json_file(queries_json_path, "queries json")
    if isinstance(raw, dict) and "examples" in raw and isinstance(raw["examples"], list):
        return {
            str(ex["uid"]): str(ex["query"])
            for ex in raw["examples"]
            if isinstance(ex, dict) and "uid" in ex and "query" in ex
        }
    if isinstance(raw, dict) and "queries" in raw:
        q_raw = raw["queries"]
        if isinstance(q_raw, list):
            return {str(item[0]): str(item[1]) for item in q_raw}
        if isinstance(q_raw, dict):
            return {str(k): str(v) for k, v in q_raw.items()}
    if isinstance(raw, dict):
        return {str(k): str(v) for k, v in raw.items()}
    raise ValueError(f"Unsupported queries schema in {queries_json_path}")


def _load_ocr_texts(ocr_path: Path) -> dict[str, str]:
    """Load `{page_id: text}` from M2.6 list or dict JSON."""
    payload = _load_json_file(ocr_path, "OCR resolved_pages")
    if isinstance(payload, dict):
        return {str(k): str(v) for k, v in payload.items()}
    if isinstance(payload, list):
        out: dict[str, str] = {}
        for row in payload:
            if not isinstance(row, dict) or "page_id" not in row or "text" not in row:
                raise ValueError("Invalid OCR list entry")
            out[str(row["page_id"])] = str(row["text"])
        return out
    raise ValueError(f"Unsupported OCR schema in {ocr_path}")


def _load_qwen_pair_scores_from_file(qwen_path: Path) -> dict[tuple[str, str], float]:
    """Load `{(qid, pid): score}` from a Phase-1 `qwen_scores.json` payload."""
    payload = _load_json_file(qwen_path, "qwen scores")
    if not isinstance(payload, dict) or "pairs" not in payload or "scores" not in payload:
        raise ValueError(f"Expected 'pairs' and 'scores' in {qwen_path}")
    return {
        (str(pair[0]), str(pair[1])): _validate_finite_real(score, f"qwen[{pair!r}]")
        for pair, score in zip(payload["pairs"], payload["scores"], strict=True)
    }


def _load_vidore_stage1_cache(cache_dir: Path, slug: str) -> dict[str, Any]:
    """Load `stage1_cache.json.gz` or `stage1_cache.json` for one Phase-1 ViDoRe domain."""
    gz_path = cache_dir / slug / "stage1_cache.json.gz"
    if gz_path.is_file():
        return json.loads(gzip.decompress(gz_path.read_bytes()).decode("utf-8"))
    raw_path = cache_dir / slug / "stage1_cache.json"
    if raw_path.is_file():
        return json.loads(raw_path.read_bytes().decode("utf-8"))
    raise FileNotFoundError(
        f"Missing Phase-1 ViDoRe Stage-1 raw channel cache for {slug!r} at {gz_path}. "
        f"Download at $0 GPU via: modal volume get jev-khuong "
        f"controlled-ablation-20261209/vidore_v3_{slug}/stage1_cache.json.gz {gz_path}"
    )


def _evaluate_offline_split(
    *,
    split_name: str,
    domain_payloads: dict[str, dict[str, Any]],
    lam: float,
    top_k: int,
    graded: bool,
    mc_draws: int,
    draws: int,
    seed: int,
    arms: Sequence[str] = OFFLINE_ARMS,
) -> dict[str, Any]:
    """Evaluate offline help/harm, AURC_vs_random, MC random grid & thresholds for one split."""
    domains = sorted(domain_payloads.keys())
    per_arm_out: dict[str, Any] = {}

    clusters_by_domain: dict[str, list[list[str]]] = {}
    qids_by_domain: dict[str, list[str]] = {}
    for dom in domains:
        dp = domain_payloads[dom]
        qids_d = sorted([str(q) for q in dp["qids"]], key=lambda q: q.encode("utf-8"))
        qids_by_domain[dom] = qids_d
        clusters_by_domain[dom] = build_connected_doc_clusters(qids_d, dp["qrels"], dp["page_to_doc"])

    for arm in arms:
        gaps_by_dom: dict[str, list[float]] = {}
        ndcg_b_dom: dict[str, np.ndarray] = {}
        ndcg_a_dom: dict[str, np.ndarray] = {}
        hit1_b_dom: dict[str, np.ndarray] = {}
        hit1_a_dom: dict[str, np.ndarray] = {}
        ndcg_b_pq_dom: dict[str, dict[str, float]] = {}
        ndcg_a_pq_dom: dict[str, dict[str, float]] = {}
        hit1_b_pq_dom: dict[str, dict[str, float]] = {}
        hit1_a_pq_dom: dict[str, dict[str, float]] = {}

        all_gaps: list[float] = []
        all_qids_ns: list[str] = []
        all_ndcg_b: list[float] = []
        all_ndcg_a: list[float] = []
        all_hit1_b: list[float] = []
        all_hit1_a: list[float] = []

        for dom in domains:
            dp = domain_payloads[dom]
            qids_d = qids_by_domain[dom]
            gate_map = dp["gate_scores"][arm]
            qwen_map = dp["qwen_scores"]
            qrels_map = dp["qrels"]

            g_list: list[float] = []
            nb_list: list[float] = []
            na_list: list[float] = []
            hb_list: list[float] = []
            ha_list: list[float] = []
            nb_pq: dict[str, float] = {}
            na_pq: dict[str, float] = {}
            hb_pq: dict[str, float] = {}
            ha_pq: dict[str, float] = {}

            for qid in qids_d:
                p_scores = gate_map[qid]
                pages = sorted(p_scores.keys(), key=lambda p: p.encode("utf-8"))
                base_arr = np.asarray([float(p_scores[p]) for p in pages], dtype=np.float64)
                gap = compute_stage1_gap(pages, base_arr)
                ranked_0 = top_k_pages(pages, base_arr, k=top_k)
                own_top = ranked_0[:top_k]
                rerank_own = {p: float(qwen_map[(qid, p)]) for p in own_top}
                full_100 = score_full_pool(pages, base_arr, rerank_own, lam=lam, k=top_k)
                ranked_100 = top_k_pages(pages, full_100, k=top_k)

                m0 = score_query_ranking(ranked_0, qrels_map.get(qid, {}), graded=graded)
                m100 = score_query_ranking(ranked_100, qrels_map.get(qid, {}), graded=graded)

                g_list.append(gap)
                nb_list.append(m0["ndcg10"])
                na_list.append(m100["ndcg10"])
                hb_list.append(m0["hit1"])
                ha_list.append(m100["hit1"])
                nb_pq[qid] = m0["ndcg10"]
                na_pq[qid] = m100["ndcg10"]
                hb_pq[qid] = m0["hit1"]
                ha_pq[qid] = m100["hit1"]

                all_gaps.append(gap)
                all_qids_ns.append(f"{dom}::{qid}" if len(domains) > 1 else qid)
                all_ndcg_b.append(m0["ndcg10"])
                all_ndcg_a.append(m100["ndcg10"])
                all_hit1_b.append(m0["hit1"])
                all_hit1_a.append(m100["hit1"])

            gaps_by_dom[dom] = g_list
            ndcg_b_dom[dom] = np.asarray(nb_list, dtype=np.float64)
            ndcg_a_dom[dom] = np.asarray(na_list, dtype=np.float64)
            hit1_b_dom[dom] = np.asarray(hb_list, dtype=np.float64)
            hit1_a_dom[dom] = np.asarray(ha_list, dtype=np.float64)
            ndcg_b_pq_dom[dom] = nb_pq
            ndcg_a_pq_dom[dom] = na_pq
            hit1_b_pq_dom[dom] = hb_pq
            hit1_a_pq_dom[dom] = ha_pq

        hh_ndcg = compute_help_harm_summary(all_ndcg_b, all_ndcg_a, tol=TIE_TOL)
        hh_hit1 = compute_help_harm_summary(all_hit1_b, all_hit1_a, tol=TIE_TOL)
        aurc_ndcg = compute_aurc_vs_random(all_gaps, all_qids_ns, all_ndcg_b, all_ndcg_a)
        aurc_hit1 = compute_aurc_vs_random(all_gaps, all_qids_ns, all_hit1_b, all_hit1_a)
        tau25 = select_tau_25pct(all_gaps, target_fraction=0.25)
        tautol = select_tau_tol(
            all_gaps,
            all_ndcg_b,
            all_ndcg_a,
            all_hit1_b,
            all_hit1_a,
            tol_ndcg10=DEFAULT_TOL_NDCG10,
            tol_hit1=DEFAULT_TOL_HIT1,
        )

        # Evaluate margin vs stratified MC random + cluster CI at key budget grid fractions & k_tol.
        budget_grid: list[dict[str, Any]] = []
        n_total = len(all_gaps)
        grid_points: list[tuple[str, int]] = [
            (f"{int(round(f * 100))}pct", math.floor(f * n_total))
            for f in (0.10, 0.25, 0.50, 0.75, 0.90)
        ]
        grid_points.append(("k_tol", int(tautol["routed_count"])))

        # Sort queries globally for exact budget matching in pooled curve, and also track stratified MC.
        sorted_global_idx = sorted(
            range(n_total), key=lambda i: (all_gaps[i], all_qids_ns[i].encode("utf-8"))
        )
        # Pre-index global query -> (dom, qid)
        flat_dom_qid: list[tuple[str, str]] = [
            (dom, qid) for dom in domains for qid in qids_by_domain[dom]
        ]

        for label, budget in grid_points:
            chosen_idx = set(sorted_global_idx[:budget])
            # Count per-domain routed under this global margin cutoff so MC random matches exact domain quotas!
            quotas_d = {dom: 0 for dom in domains}
            margin_ndcg_pq: dict[str, dict[str, float]] = {dom: {} for dom in domains}
            margin_hit1_pq: dict[str, dict[str, float]] = {dom: {} for dom in domains}
            for g_idx, (dom, qid) in enumerate(flat_dom_qid):
                routed = g_idx in chosen_idx
                if routed:
                    quotas_d[dom] += 1
                margin_ndcg_pq[dom][qid] = (
                    ndcg_a_pq_dom[dom][qid] if routed else ndcg_b_pq_dom[dom][qid]
                )
                margin_hit1_pq[dom][qid] = (
                    hit1_a_pq_dom[dom][qid] if routed else hit1_b_pq_dom[dom][qid]
                )

            mc_n = stratified_random_curve_by_domain(
                ndcg_b_dom, ndcg_a_dom, quotas_d, draws=mc_draws, seed=seed
            )
            mc_h = stratified_random_curve_by_domain(
                hit1_b_dom, hit1_a_dom, quotas_d, draws=mc_draws, seed=seed
            )
            boot_diff_n = paired_router_vs_random_bootstrap(
                margin_ndcg_pq,
                ndcg_b_pq_dom,
                ndcg_a_pq_dom,
                quotas_d,
                clusters_by_domain,
                draws=draws,
                seed=seed,
            )
            boot_diff_h = paired_router_vs_random_bootstrap(
                margin_hit1_pq,
                hit1_b_pq_dom,
                hit1_a_pq_dom,
                quotas_d,
                clusters_by_domain,
                draws=draws,
                seed=seed,
            )
            margin_n_mean = float(np.mean([all_ndcg_a[i] if i in chosen_idx else all_ndcg_b[i] for i in range(n_total)]))
            margin_h_mean = float(np.mean([all_hit1_a[i] if i in chosen_idx else all_hit1_b[i] for i in range(n_total)]))
            budget_grid.append(
                {
                    "label": label,
                    "budget": int(budget),
                    "rate": float(budget / n_total),
                    "quotas_by_domain": quotas_d,
                    "ndcg10": {
                        "margin": margin_n_mean,
                        "random_exact": float(mc_n["pooled"]["exact_expectation"]),
                        "random_mc_mean": float(mc_n["pooled"]["mc_mean"]),
                        "random_mc_p5": float(mc_n["pooled"]["mc_p5"]),
                        "random_mc_p95": float(mc_n["pooled"]["mc_p95"]),
                        "diff_margin_minus_random": float(boot_diff_n["pooled"]["mean"]),
                        "diff_ci95": boot_diff_n["pooled"]["ci95"],
                    },
                    "hit1": {
                        "margin": margin_h_mean,
                        "random_exact": float(mc_h["pooled"]["exact_expectation"]),
                        "random_mc_mean": float(mc_h["pooled"]["mc_mean"]),
                        "random_mc_p5": float(mc_h["pooled"]["mc_p5"]),
                        "random_mc_p95": float(mc_h["pooled"]["mc_p95"]),
                        "diff_margin_minus_random": float(boot_diff_h["pooled"]["mean"]),
                        "diff_ci95": boot_diff_h["pooled"]["ci95"],
                    },
                }
            )

        tautol_compact = dict(tautol)
        tautol_compact["feasible_curve_count"] = len(tautol["feasible_curve"])
        tautol_compact.pop("feasible_curve", None)

        per_arm_out[arm] = {
            "help_harm_ndcg10": hh_ndcg,
            "help_harm_hit1": hh_hit1,
            "aurc_ndcg10": {
                k: v for k, v in aurc_ndcg.items() if k != "order_qids"
            },
            "aurc_hit1": {
                k: v for k, v in aurc_hit1.items() if k != "order_qids"
            },
            "tau_25pct": tau25,
            "tau_tol": tautol_compact,
            "budget_grid_vs_random": budget_grid,
            "per_query": {
                dom: {
                    qid: {
                        "gap": float(gaps_by_dom[dom][idx]),
                        "ndcg10_before": float(ndcg_b_pq_dom[dom][qid]),
                        "ndcg10_after": float(ndcg_a_pq_dom[dom][qid]),
                        "hit1_before": float(hit1_b_pq_dom[dom][qid]),
                        "hit1_after": float(hit1_a_pq_dom[dom][qid]),
                    }
                    for idx, qid in enumerate(qids_by_domain[dom])
                }
                for dom in domains
            },
        }

    return {
        "dataset": split_name,
        "graded": bool(graded),
        "lambda_used": float(lam),
        "top_k": int(top_k),
        "domains": domains,
        "query_counts_by_domain": {d: len(qids_by_domain[d]) for d in domains},
        "total_queries": int(sum(len(qids_by_domain[d]) for d in domains)),
        "cluster_counts_by_domain": {d: len(clusters_by_domain[d]) for d in domains},
        "arms": per_arm_out,
    }


def analyze_offline(
    phase1_cache_dir: Path,
    phase1_policy_path: Path,
    raw_scores_path: Path,
    queries_json_path: Path,
    out_path: Path,
    *,
    ocr_path: Path | None = None,
    vidore_stage1_cache_dir: Path | None = None,
    mc_draws: int = DEFAULT_MC_RANDOM_DRAWS,
    draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Run `$0` GPU offline router analysis on Phase-1 caches (`ViDoSeek clean` + `ViDoRe V3`)."""
    import pandas as pd

    cache_root = Path(phase1_cache_dir)
    policy = _load_json_file(phase1_policy_path, "phase1 frozen policy")
    _assert_no_forbidden_keys(policy, reject_qrels_key=True)

    lam_clean = float(policy.get("lambda_clean", 0.9))
    lam_transfer = float(policy.get("lambda_transfer", DEFAULT_LAMBDA_TRANSFER))
    top_k = int(policy.get("top_k", DEFAULT_TOP_K))
    cache_meta = policy["cache_meta"]

    repo_root = _find_repo_root(Path(__file__).resolve())
    data_root = _find_data_root(repo_root)
    resolved_ocr = (
        Path(ocr_path)
        if ocr_path is not None
        else data_root
        / "results"
        / "m2.6"
        / "RUN-QPAF-M2_6-FULL-OCR-001-20261019T135838Z-A01"
        / "output"
        / "resolved_pages.json"
    )
    ocr_map = _load_ocr_texts(resolved_ocr)
    queries_map = _load_queries_map(queries_json_path)

    # 1. Load ViDoSeek clean (`val_clean` 171q, `test_clean` 228q).
    splits_clean = _load_json_file(cache_root / "vidoseek_clean" / "splits_clean.json", "splits_clean")["splits"]
    qrels_val = _load_json_file(cache_root / "vidoseek_clean" / "qrels_val_clean.json", "qrels_val_clean")
    qrels_test = _load_json_file(cache_root / "vidoseek_clean" / "qrels_test_clean_sealed.json", "qrels_test_clean")
    vs_gates = _load_json_file(cache_root / "vidoseek_run" / "vidoseek_gates.json", "vidoseek_gates")
    vs_qwen_cache = _load_json_file(cache_root / "vidoseek_run" / "vidoseek_qwen_cache.json", "vidoseek_qwen_cache")
    vs_p2d = _load_json_file(cache_root / "vidoseek_run" / "vidoseek_page_to_doc.json", "vidoseek_page_to_doc")

    def _resolve_vidoseek_qwen(qids: Sequence[str], gate_scores_split: dict[str, dict[str, dict[str, float]]]) -> dict[tuple[str, str], float]:
        pair_scores: dict[tuple[str, str], float] = {}
        for arm in OFFLINE_ARMS:
            for qid in qids:
                pmap = gate_scores_split[arm][qid]
                pages = sorted(pmap.keys(), key=lambda p: p.encode("utf-8"))
                arr = np.asarray([float(pmap[p]) for p in pages], dtype=np.float64)
                for pid in top_k_pages(pages, arr, k=top_k):
                    pair = (qid, pid)
                    if pair in pair_scores:
                        continue
                    key = _cache_pair_key(
                        str(cache_meta["model"]),
                        str(cache_meta["revision"]),
                        str(cache_meta["prompt_sha256"]),
                        int(cache_meta["max_length"]),
                        queries_map[qid],
                        pid,
                        ocr_map[pid],
                    )
                    if key not in vs_qwen_cache:
                        raise ValueError(f"Missing ViDoSeek Qwen cache entry for {pair!r}")
                    pair_scores[pair] = _validate_finite_real(vs_qwen_cache[key], f"qwen{pair!r}")
        return pair_scores

    val_qids = list(splits_clean["val_clean"])
    test_qids = list(splits_clean["test_clean"])
    val_qwen = _resolve_vidoseek_qwen(val_qids, vs_gates["clean"]["val_page_scores"])
    test_qwen = _resolve_vidoseek_qwen(test_qids, vs_gates["clean"]["test_page_scores"])

    val_eval = _evaluate_offline_split(
        split_name="vidoseek_val_clean",
        domain_payloads={
            "vidoseek_val_clean": {
                "qids": val_qids,
                "gate_scores": vs_gates["clean"]["val_page_scores"],
                "qwen_scores": val_qwen,
                "qrels": qrels_val,
                "page_to_doc": vs_p2d,
            }
        },
        lam=lam_clean,
        top_k=top_k,
        graded=False,
        mc_draws=mc_draws,
        draws=draws,
        seed=seed,
    )
    test_eval = _evaluate_offline_split(
        split_name="vidoseek_test_clean",
        domain_payloads={
            "vidoseek_test_clean": {
                "qids": test_qids,
                "gate_scores": vs_gates["clean"]["test_page_scores"],
                "qwen_scores": test_qwen,
                "qrels": qrels_test,
                "page_to_doc": vs_p2d,
            }
        },
        lam=lam_clean,
        top_k=top_k,
        graded=False,
        mc_draws=mc_draws,
        draws=draws,
        seed=seed,
    )

    # 2. Load Phase-1 ViDoRe V3 (`hr`, `pharmaceuticals`, `industrial`, 965q, graded=True).
    vidore_root = cache_root / "vidore_run"
    vidore_domains = ("hr", "pharmaceuticals", "industrial")
    vidore_payloads: dict[str, dict[str, Any]] = {}
    vidore_queries_by_dom: dict[str, dict[str, str]] = {}
    for slug in vidore_domains:
        s_dir = vidore_root / slug
        pack = _load_json_file(s_dir / "dataset_pack.json", f"{slug} dataset_pack")
        g_scores = _load_json_file(s_dir / "gate_scores.json", f"{slug} gate_scores")
        q_json = _load_json_file(s_dir / "queries.json", f"{slug} queries")
        vidore_queries_by_dom[slug] = {str(item[0]): str(item[1]) for item in q_json["queries"]}
        vidore_payloads[slug] = {
            "qids": list(pack["query_ids"]),
            "gate_scores": g_scores,
            "qwen_scores": _load_qwen_pair_scores_from_file(s_dir / "qwen_scores.json"),
            "qrels": _load_json_file(s_dir / "qrels.json", f"{slug} qrels"),
            "page_to_doc": _load_json_file(s_dir / "page_to_doc.json", f"{slug} page_to_doc"),
        }

    vidore_eval = _evaluate_offline_split(
        split_name="vidore_v3_dev",
        domain_payloads=vidore_payloads,
        lam=lam_transfer,
        top_k=top_k,
        graded=True,
        mc_draws=mc_draws,
        draws=draws,
        seed=seed,
    )

    # 3. Compute `tau_val_clean_25pct` using the exact `transfer` checkpoint on 171 `val_clean` queries.
    raw_df = pd.read_parquet(
        raw_scores_path,
        columns=["query_id", "page_id", "bm25_score", "dense_score", "visual_score"],
    )
    val_set = set(val_qids)
    raw_val_df = raw_df[raw_df["query_id"].isin(val_set)]
    transfer_anchor = np.asarray(policy["transfer"]["anchor"], dtype=np.float64)
    transfer_sa_sd = policy["transfer"]["state_dicts"]["qpaf_sa"]

    transfer_val_gaps: dict[str, list[float]] = {"static": [], "qpaf_sa": []}
    grouped_raw: dict[str, tuple[list[str], np.ndarray]] = {}
    for qid, grp in raw_val_df.groupby("query_id", sort=False):
        grp_sorted = grp.sort_values("page_id")
        grouped_raw[str(qid)] = (
            grp_sorted["page_id"].astype(str).tolist(),
            grp_sorted[["bm25_score", "dense_score", "visual_score"]].to_numpy(dtype=np.float64),
        )

    for qid in sorted(val_qids, key=lambda q: q.encode("utf-8")):
        if qid not in grouped_raw:
            raise ValueError(f"raw_scores.parquet missing val_clean query_id {qid!r}")
        pids, raw_arr = grouped_raw[qid]
        st_arr = minmax(raw_arr) @ transfer_anchor
        sa_arr = score_labgate_numpy(raw_arr, queries_map[qid], pids, transfer_sa_sd, query_length_cap=64)
        transfer_val_gaps["static"].append(compute_stage1_gap(pids, st_arr))
        transfer_val_gaps["qpaf_sa"].append(compute_stage1_gap(pids, sa_arr))

    tau_val_clean_25pct = {
        fam: select_tau_25pct(transfer_val_gaps[fam], target_fraction=0.25)
        for fam in LIVE_FAMILIES
    }

    # Replay `tau_val_clean_25pct` transfer onto 965 ViDoRe V3 queries.
    vidoseek_to_vidore_transfer: dict[str, Any] = {}
    for fam in LIVE_FAMILIES:
        tau_tr = float(tau_val_clean_25pct[fam]["tau"])
        dev_rate = float(tau_val_clean_25pct[fam]["dev_rate_actual"])
        arm_pq = vidore_eval["arms"][fam]["per_query"]
        routed_flags: list[float] = []
        ndcgs: list[float] = []
        hit1s: list[float] = []
        per_dom_tr: dict[str, Any] = {}
        for slug in vidore_domains:
            d_routed: list[float] = []
            d_n: list[float] = []
            d_h: list[float] = []
            for qrec in arm_pq[slug].values():
                r_flag = qrec["gap"] < tau_tr
                d_routed.append(1.0 if r_flag else 0.0)
                d_n.append(qrec["ndcg10_after"] if r_flag else qrec["ndcg10_before"])
                d_h.append(qrec["hit1_after"] if r_flag else qrec["hit1_before"])
            d_rate = float(np.mean(d_routed))
            per_dom_tr[slug] = {
                "queries": int(len(d_routed)),
                "routed_count": int(sum(d_routed)),
                "routed_rate": d_rate,
                "shift_pp": float(100.0 * (d_rate - dev_rate)),
                "ndcg10": float(np.mean(d_n)),
                "hit1": float(np.mean(d_h)),
            }
            routed_flags.extend(d_routed)
            ndcgs.extend(d_n)
            hit1s.extend(d_h)
        pooled_rate = float(np.mean(routed_flags))
        vidoseek_to_vidore_transfer[fam] = {
            "tau_val_clean_25pct": tau_tr,
            "val_clean_dev_rate_actual": dev_rate,
            "pooled": {
                "queries": int(len(routed_flags)),
                "routed_count": int(sum(routed_flags)),
                "routed_rate": pooled_rate,
                "shift_pp": float(100.0 * (pooled_rate - dev_rate)),
                "ndcg10": float(np.mean(ndcgs)),
                "hit1": float(np.mean(hit1s)),
            },
            "per_domain": per_dom_tr,
        }

    # 4. LODO Ridge utility diagnostic on ViDoRe V3 (`hr`, `pharmaceuticals`, `industrial`).
    s1_root = Path(vidore_stage1_cache_dir) if vidore_stage1_cache_dir is not None else vidore_root
    stage1_raw_by_dom = {slug: _load_vidore_stage1_cache(s1_root, slug) for slug in vidore_domains}

    lodo_diagnostics: dict[str, Any] = {}
    for fam in LIVE_FAMILIES:
        domain_rows: dict[str, list[dict[str, Any]]] = {}
        arm_pq = vidore_eval["arms"][fam]["per_query"]
        for slug in vidore_domains:
            cands = stage1_raw_by_dom[slug]["candidates"]
            q_texts = vidore_queries_by_dom[slug]
            g_map = vidore_payloads[slug]["gate_scores"][fam]
            rows_d: list[dict[str, Any]] = []
            for qid in sorted(vidore_payloads[slug]["qids"], key=lambda q: q.encode("utf-8")):
                cand = cands[qid]
                pids = [str(p) for p in cand["page_ids"]]
                raw_arr = np.asarray(cand["raw_scores"], dtype=np.float64)
                norm_arr = minmax(raw_arr)
                pid_to_idx = {pid: idx for idx, pid in enumerate(pids)}

                ch_gaps: list[float] = []
                ch_maxs: list[float] = []
                for col in range(3):
                    ch_maxs.append(float(raw_arr[:, col].max()))
                    if len(pids) >= 2:
                        s_col = np.sort(norm_arr[:, col])
                        ch_gaps.append(float(s_col[-1] - s_col[-2]))
                    else:
                        ch_gaps.append(0.0)

                f_scores = g_map[qid]
                f_pages = sorted(f_scores.keys(), key=lambda p: p.encode("utf-8"))
                f_arr = np.asarray([float(f_scores[p]) for p in f_pages], dtype=np.float64)
                top20_pids = top_k_pages(f_pages, f_arr, k=top_k)
                top20_idx = [pid_to_idx[p] for p in top20_pids]
                top20_norm = norm_arr[top20_idx]
                d_01 = float(np.mean(np.abs(top20_norm[:, 0] - top20_norm[:, 1])))
                d_02 = float(np.mean(np.abs(top20_norm[:, 0] - top20_norm[:, 2])))
                d_12 = float(np.mean(np.abs(top20_norm[:, 1] - top20_norm[:, 2])))
                norm_qlen = min(len(re.findall(r"\w+", q_texts[qid])), 64) / 64.0

                q_eval = arm_pq[slug][qid]
                rows_d.append(
                    {
                        "qid": qid,
                        "gap_fused": float(q_eval["gap"]),
                        "gap_bm25": ch_gaps[0],
                        "gap_dense": ch_gaps[1],
                        "gap_visual": ch_gaps[2],
                        "max_bm25": ch_maxs[0],
                        "max_dense": ch_maxs[1],
                        "max_visual": ch_maxs[2],
                        "mean_disagreement_bm25_dense_top20": d_01,
                        "mean_disagreement_bm25_visual_top20": d_02,
                        "mean_disagreement_dense_visual_top20": d_12,
                        "norm_query_length": float(norm_qlen),
                        "ndcg_before": float(q_eval["ndcg10_before"]),
                        "ndcg_after": float(q_eval["ndcg10_after"]),
                    }
                )
            domain_rows[slug] = rows_d
        lodo_diagnostics[fam] = fit_lodo_ridge_utility_diagnostic(domain_rows)

    # Strip verbose per_query from committed JSON? Keep compact summary or keep per_query?
    # Keeping per_query in offline-router-analysis.json makes it ~1.2 MB and directly auditable,
    # or keeping summary + per-domain metrics cleanly. Let's keep per_query out of the committed summary?
    # Wait: lock-policy only needs tau_tol, tau_25pct, tau_val_clean_25pct, and README needs the tables.
    # Stripping bulky raw `per_query` keeps offline-router-analysis.json compact (~100 KB) while keeping all metrics!
    for eval_block in (val_eval, test_eval, vidore_eval):
        for arm_dict in eval_block["arms"].values():
            arm_dict.pop("per_query", None)

    analysis = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
        "qrels_live_read": False,
        "bootstrap_draws": int(draws),
        "bootstrap_seed": int(seed),
        "mc_random_draws": int(mc_draws),
        "tol_ndcg10": DEFAULT_TOL_NDCG10,
        "tol_hit1": DEFAULT_TOL_HIT1,
        "lambda_clean": lam_clean,
        "lambda_transfer": lam_transfer,
        "top_k": top_k,
        "datasets": {
            "vidoseek_val_clean": val_eval,
            "vidoseek_test_clean": test_eval,
            "vidore_v3_dev": vidore_eval,
        },
        "tau_val_clean_25pct": tau_val_clean_25pct,
        "vidoseek_to_vidore_transfer_diagnostic": vidoseek_to_vidore_transfer,
        "lodo_ridge_utility_diagnostic": lodo_diagnostics,
    }
    _write_json_atomic(out_path, analysis, reject_qrels_key=True)
    return analysis


def lock_policy(
    offline_analysis_path: Path,
    phase1_policy_path: Path,
    audit_path: Path,
    manifest_path: Path,
    out_path: Path,
) -> dict[str, Any]:
    """Lock `tau_tol`, `tau_25pct`, `tau_val_clean_25pct`, and Phase-1 weights before live Modal GPU."""
    offline = _load_json_file(offline_analysis_path, "offline router analysis")
    phase1 = _load_json_file(phase1_policy_path, "phase1 frozen policy")
    audit = _load_json_file(audit_path, "live overlap audit")
    manifest = _load_json_file(manifest_path, "live queries manifest")

    for name, payload in (
        ("offline_analysis", offline),
        ("phase1_policy", phase1),
        ("audit", audit),
        ("manifest", manifest),
    ):
        _assert_no_forbidden_keys(payload, reject_qrels_key=True)
        if not isinstance(payload, dict):
            raise ValueError(f"{name} must be a JSON object")

    if offline.get("qrels_live_read") is not False:
        raise ValueError("offline_analysis must certify qrels_live_read == False")
    if phase1.get("qrels_test_read") is not False:
        raise ValueError("phase1_policy must certify qrels_test_read == False")
    if audit.get("qrels_read") is not False:
        raise ValueError("audit must certify qrels_read == False")
    if manifest.get("qrels_read") is not False:
        raise ValueError("manifest must certify qrels_read == False")

    vidore_arms = offline["datasets"]["vidore_v3_dev"]["arms"]
    tau_tol_out = {
        fam: {
            "tau": float(vidore_arms[fam]["tau_tol"]["tau"]),
            "routed_count": int(vidore_arms[fam]["tau_tol"]["routed_count"]),
            "total_queries": int(vidore_arms[fam]["tau_tol"]["total_queries"]),
            "routed_rate": float(vidore_arms[fam]["tau_tol"]["routed_rate"]),
            "ndcg10": float(vidore_arms[fam]["tau_tol"]["ndcg10"]),
            "hit1": float(vidore_arms[fam]["tau_tol"]["hit1"]),
            "ref100_ndcg10": float(vidore_arms[fam]["tau_tol"]["ref100_ndcg10"]),
            "ref100_hit1": float(vidore_arms[fam]["tau_tol"]["ref100_hit1"]),
        }
        for fam in LIVE_FAMILIES
    }
    tau_25_out = {
        fam: {
            "tau": float(vidore_arms[fam]["tau_25pct"]["tau"]),
            "routed_count": int(vidore_arms[fam]["tau_25pct"]["routed_count"]),
            "total_queries": int(vidore_arms[fam]["tau_25pct"]["total_queries"]),
            "target_count": int(vidore_arms[fam]["tau_25pct"]["target_count"]),
            "dev_rate_actual": float(vidore_arms[fam]["tau_25pct"]["dev_rate_actual"]),
        }
        for fam in LIVE_FAMILIES
    }
    tau_val_clean_25 = {
        fam: {
            "tau": float(offline["tau_val_clean_25pct"][fam]["tau"]),
            "routed_count": int(offline["tau_val_clean_25pct"][fam]["routed_count"]),
            "total_queries": int(offline["tau_val_clean_25pct"][fam]["total_queries"]),
            "target_count": int(offline["tau_val_clean_25pct"][fam]["target_count"]),
            "dev_rate_actual": float(offline["tau_val_clean_25pct"][fam]["dev_rate_actual"]),
        }
        for fam in LIVE_FAMILIES
    }

    manifest_subsets = manifest.get("subsets", {})
    locked_counts = {slug: int(info["query_count"]) for slug, info in manifest_subsets.items()}

    policy = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
        "qrels_live_read": False,
        "arms": list(ARMS),
        "live_specs": dict(LIVE_SPECS),
        "lambda_transfer": float(phase1.get("lambda_transfer", DEFAULT_LAMBDA_TRANSFER)),
        "top_k": int(phase1.get("top_k", DEFAULT_TOP_K)),
        "channel_depth": int(phase1.get("channel_depth", DEFAULT_CHANNEL_DEPTH)),
        "tol_ndcg10": DEFAULT_TOL_NDCG10,
        "tol_hit1": DEFAULT_TOL_HIT1,
        "bootstrap_draws": DEFAULT_BOOTSTRAP_DRAWS,
        "bootstrap_seed": DEFAULT_BOOTSTRAP_SEED,
        "mc_random_draws": DEFAULT_MC_RANDOM_DRAWS,
        "williams_seed": DEFAULT_WILLIAMS_SEED,
        "l4_rate_usd_per_s": L4_RATE_USD_PER_S,
        "cache_meta": phase1["cache_meta"],
        "transfer": {
            "anchor": phase1["transfer"]["anchor"],
            "state_dicts": phase1["transfer"]["state_dicts"],
        },
        "phase1_transfer_thresholds_25pct": phase1["transfer"].get("router_thresholds_25pct", {}),
        "tau_tol": tau_tol_out,
        "tau_25pct": tau_25_out,
        "tau_val_clean_25pct": tau_val_clean_25,
        "locked_query_counts": locked_counts,
        "total_locked_queries": int(sum(locked_counts.values())),
        "inputs_sha256": {
            "offline_analysis": _compute_sha256(offline_analysis_path),
            "phase1_policy": _compute_sha256(phase1_policy_path),
            "audit": _compute_sha256(audit_path),
            "manifest": _compute_sha256(manifest_path),
        },
    }
    _write_json_atomic(out_path, policy, reject_qrels_key=True)
    return policy


def verify_pre_seal_live_vs_replay(
    live_payloads_by_domain: dict[str, dict[str, Any]],
    policy: dict[str, Any],
    *,
    max_gap_diff_abort: float = 1e-3,
    max_routing_mismatch_rate_abort: float = 0.01,
) -> dict[str, Any]:
    """Run Check A (`<= 1e-12` same-logit recomputation) & Check B (`bf16` live vs replay) before seal."""
    if not live_payloads_by_domain:
        raise ValueError("live_payloads_by_domain must not be empty")
    lam = float(policy.get("lambda_transfer", DEFAULT_LAMBDA_TRANSFER))
    top_k = int(policy.get("top_k", DEFAULT_TOP_K))
    tau_25 = policy["tau_25pct"]
    tau_tol = policy["tau_tol"]

    same_logit_max_diff = 0.0
    same_logit_rank_mismatches = 0
    total_routing_mismatches = 0
    total_top20_mismatches = 0
    total_top10_mismatches = 0
    max_abs_gap_diff_global = 0.0
    by_domain_arm_policy: dict[str, dict[str, Any]] = {}

    domains = _ordered_domains(list(live_payloads_by_domain.keys()))
    for slug in domains:
        payload = live_payloads_by_domain[slug]
        queries = payload.get("queries", [])
        n_q = len(queries)
        if n_q == 0:
            raise ValueError(f"Domain {slug!r} has zero queries in live payload")
        by_domain_arm_policy[slug] = {}

        # Check A: exact <= 1e-12 same-logit recomputation for `static_100` and `qpaf_sa_100`.
        for arm100 in ("static_100", "qpaf_sa_100"):
            for qrec in queries:
                qid = str(qrec["query_id"])
                arm_rec = qrec["arms"][arm100]
                if arm_rec.get("routed") is not True:
                    raise ValueError(f"{slug}/{qid}/{arm100} must have routed == True")
                s1_ids = [str(p) for p in arm_rec["stage1_top20_ids"]]
                s1_scores = np.asarray(arm_rec["stage1_top20_scores"], dtype=np.float64)
                qw_logits = [
                    _validate_finite_real(x, f"{slug}/{qid}/{arm100}/qwen[{i}]")
                    for i, x in enumerate(arm_rec["qwen_top20_logits"])
                ]
                if not s1_ids or len(s1_ids) != len(s1_scores) or len(s1_ids) != len(qw_logits):
                    raise ValueError(f"Mismatched Stage-1/Qwen top-20 arrays for {slug}/{qid}/{arm100}")
                if len(set(s1_ids)) != len(s1_ids):
                    raise ValueError(f"Duplicate page_ids in stage1_top20_ids for {slug}/{qid}/{arm100}")

                rerank_map = dict(zip(s1_ids, qw_logits))
                recomp_scores = score_full_pool(s1_ids, s1_scores, rerank_map, lam=lam, k=top_k)
                recomp_order = ordered_positions(s1_ids, recomp_scores)[:top_k]
                recomp_top20 = [s1_ids[int(i)] for i in recomp_order]
                live_top20 = [str(p) for p in arm_rec["ranked_top20"]]
                if recomp_top20 != live_top20:
                    same_logit_rank_mismatches += 1
                    raise ValueError(
                        f"Check A rank recomputation mismatch in {slug}/{qid}/{arm100}: "
                        f"recomp[:3]={recomp_top20[:3]} != live[:3]={live_top20[:3]}"
                    )
                for score_key in ("final_top20_scores", "ranked_top20_scores"):
                    if score_key in arm_rec and arm_rec[score_key] is not None:
                        stored = np.asarray(arm_rec[score_key], dtype=np.float64)
                        recomp_vals = np.asarray(
                            [recomp_scores[int(i)] for i in recomp_order], dtype=np.float64
                        )
                        if stored.shape != recomp_vals.shape or not np.isfinite(stored).all():
                            raise ValueError(f"Check A score shape/finiteness mismatch in {slug}/{qid}/{arm100}")
                        diff = float(np.max(np.abs(stored - recomp_vals)))
                        same_logit_max_diff = max(same_logit_max_diff, diff)
                        if diff > TIE_TOL:
                            raise ValueError(
                                f"Check A score recomputation diff {diff} > 1e-12 in {slug}/{qid}/{arm100}"
                            )

        # Check B: independent bf16 invocations (`*_router_*` vs replay from `*_0` + `*_100`).
        specs = (
            ("static", "static_0", "static_100", "static_router_25pct", float(tau_25["static"]["tau"])),
            ("static", "static_0", "static_100", "static_router_tol", float(tau_tol["static"]["tau"])),
            ("qpaf_sa", "qpaf_sa_0", "qpaf_sa_100", "qpaf_sa_router_25pct", float(tau_25["qpaf_sa"]["tau"])),
            ("qpaf_sa", "qpaf_sa_0", "qpaf_sa_100", "qpaf_sa_router_tol", float(tau_tol["qpaf_sa"]["tau"])),
        )
        for family, arm0, arm100, arm_router, tau in specs:
            max_gap_diff = 0.0
            routing_mismatch_qids: list[str] = []
            top20_mismatch_qids: list[str] = []
            top10_mismatch_qids: list[str] = []

            for qrec in queries:
                qid = str(qrec["query_id"])
                rec_0 = qrec["arms"][arm0]
                rec_100 = qrec["arms"][arm100]
                rec_live = qrec["arms"][arm_router]

                if rec_0.get("routed") is not False:
                    raise ValueError(f"{slug}/{qid}/{arm0} must have routed == False")
                gap_0 = _validate_finite_real(rec_0["gap"], f"{slug}/{qid}/{arm0}.gap")
                gap_100 = _validate_finite_real(rec_100["gap"], f"{slug}/{qid}/{arm100}.gap")
                gap_live = _validate_finite_real(rec_live["gap"], f"{slug}/{qid}/{arm_router}.gap")

                routed_live = _validate_bool(rec_live.get("routed"), f"{slug}/{qid}/{arm_router}.routed")
                if routed_live != (gap_live < tau):
                    raise ValueError(
                        f"Internal routing inconsistency in {slug}/{qid}/{arm_router}: "
                        f"routed={routed_live}, gap={gap_live}, tau={tau}"
                    )

                gap_diff = max(abs(gap_live - gap_0), abs(gap_100 - gap_0))
                max_gap_diff = max(max_gap_diff, gap_diff)
                max_abs_gap_diff_global = max(max_abs_gap_diff_global, gap_diff)

                routed_replay = bool(gap_0 < tau)
                ranked_replay = (
                    [str(p) for p in rec_100["ranked_top20"]]
                    if routed_replay
                    else [str(p) for p in rec_0["ranked_top20"]]
                )
                ranked_live = [str(p) for p in rec_live["ranked_top20"]]

                if routed_live != routed_replay:
                    routing_mismatch_qids.append(qid)
                if ranked_live[:20] != ranked_replay[:20]:
                    top20_mismatch_qids.append(qid)
                if ranked_live[:10] != ranked_replay[:10]:
                    top10_mismatch_qids.append(qid)

            mismatch_rate = float(len(routing_mismatch_qids) / n_q)
            if max_gap_diff > max_gap_diff_abort or mismatch_rate > max_routing_mismatch_rate_abort:
                raise ValueError(
                    f"Pre-seal parity ABORT on {slug}/{arm_router}: "
                    f"max_abs_gap_diff={max_gap_diff:.6g} (limit {max_gap_diff_abort}), "
                    f"routing_mismatch_rate={mismatch_rate:.6g} (limit {max_routing_mismatch_rate_abort})"
                )

            total_routing_mismatches += len(routing_mismatch_qids)
            total_top20_mismatches += len(top20_mismatch_qids)
            total_top10_mismatches += len(top10_mismatch_qids)

            by_domain_arm_policy[slug][arm_router] = {
                "family": family,
                "tau": tau,
                "queries": int(n_q),
                "max_abs_gap_diff": float(max_gap_diff),
                "routing_mismatch_count": int(len(routing_mismatch_qids)),
                "routing_mismatch_rate": mismatch_rate,
                "routing_mismatch_qids": routing_mismatch_qids,
                "top20_order_mismatch_count": int(len(top20_mismatch_qids)),
                "top20_order_mismatch_qids": top20_mismatch_qids,
                "top10_order_mismatch_count": int(len(top10_mismatch_qids)),
                "top10_order_mismatch_qids": top10_mismatch_qids,
            }

    exact_match = bool(total_routing_mismatches == 0 and total_top20_mismatches == 0)
    return {
        "same_logit_recompute_max_diff": float(same_logit_max_diff),
        "same_logit_rank_mismatches": int(same_logit_rank_mismatches),
        "max_abs_gap_diff": float(max_abs_gap_diff_global),
        "max_gap_diff_abort": float(max_gap_diff_abort),
        "max_routing_mismatch_rate_abort": float(max_routing_mismatch_rate_abort),
        "systematic_abort": False,
        "replay_exact_policy_match": exact_match,
        "total_routing_mismatches": int(total_routing_mismatches),
        "total_top20_order_mismatches": int(total_top20_mismatches),
        "total_top10_order_mismatches": int(total_top10_mismatches),
        "by_domain_arm_policy": by_domain_arm_policy,
    }


def _validate_live_domain_payload(
    slug: str,
    payload: dict[str, Any],
    manifest_subset: dict[str, Any],
    policy_sha: str,
) -> None:
    """Validate label-free live domain predictions against manifest and frozen policy."""
    _assert_no_forbidden_keys(payload, reject_qrels_key=True)
    if payload.get("qrels_read") is not False:
        raise ValueError(f"Live payload for {slug!r} must certify qrels_read == False")
    if payload.get("policy_sha256") != policy_sha:
        raise ValueError(
            f"Policy SHA-256 mismatch in {slug!r}: {payload.get('policy_sha256')} != {policy_sha}"
        )
    if payload.get("allowed_page_ids_sha256") != manifest_subset.get("allowed_page_ids_sha256"):
        raise ValueError(f"allowed_page_ids_sha256 mismatch in {slug!r}")
    if payload.get("domain") != manifest_subset.get("dataset"):
        raise ValueError(f"Dataset mismatch in {slug!r}")
    if payload.get("revision") != manifest_subset.get("revision"):
        raise ValueError(f"Revision mismatch in {slug!r}")

    expected_qids = [str(q["query_id"]) for q in manifest_subset["queries"]]
    queries = payload.get("queries", [])
    actual_qids = [str(q["query_id"]) for q in queries]
    if actual_qids != expected_qids:
        raise ValueError(
            f"Query ordering or coverage mismatch in {slug!r}: expected {len(expected_qids)}, got {len(actual_qids)}"
        )
    expected_arms = set(ARMS)
    for idx, qrec in enumerate(queries):
        if int(qrec.get("manifest_index", idx)) != idx:
            raise ValueError(f"Manifest index mismatch at {slug}[{idx}]")
        if set(qrec.get("arms", {}).keys()) != expected_arms:
            raise ValueError(f"Missing live arms at {slug}/{qrec['query_id']}")
        for arm in ARMS:
            arm_rec = qrec["arms"][arm]
            _validate_bool(arm_rec.get("routed"), f"{slug}/{qrec['query_id']}/{arm}.routed")
            _validate_finite_real(arm_rec["gap"], f"{slug}/{qrec['query_id']}/{arm}.gap")
            _validate_finite_real(arm_rec["latency_ms"], f"{slug}/{qrec['query_id']}/{arm}.latency_ms")


def seal_live_predictions(
    *,
    policy_path: Path,
    manifest_path: Path,
    out_seal_path: Path,
    predictions_by_domain: dict[str, Path] | None = None,
    physics_predictions_path: Path | None = None,
    energy_predictions_path: Path | None = None,
    max_gap_diff_abort: float = 1e-3,
    max_routing_mismatch_rate_abort: float = 0.01,
) -> dict[str, Any]:
    """Run Williams balance + pre-seal parity check and write create-once `seal` (`qrels_read: false`)."""
    seal_dest = Path(out_seal_path)
    if seal_dest.exists():
        raise FileExistsError(f"Refusing to overwrite existing seal receipt: {seal_dest}")

    pred_paths = _resolve_predictions_by_domain(
        predictions_by_domain, physics_predictions_path, energy_predictions_path
    )
    policy = _load_json_file(policy_path, "frozen policy")
    manifest = _load_json_file(manifest_path, "live queries manifest")
    _assert_no_forbidden_keys(policy, reject_qrels_key=True)
    _assert_no_forbidden_keys(manifest, reject_qrels_key=True)
    if policy.get("qrels_live_read") is not False:
        raise ValueError("Policy must certify qrels_live_read == False")
    if manifest.get("qrels_read") is not False:
        raise ValueError("Manifest must certify qrels_read == False")

    policy_sha = _compute_sha256(policy_path)
    manifest_sha = _compute_sha256(manifest_path)

    live_payloads: dict[str, dict[str, Any]] = {}
    pred_shas: dict[str, str] = {}
    pred_sizes: dict[str, int] = {}
    williams_by_domain: dict[str, Any] = {}
    domain_query_counts: dict[str, int] = {}

    for slug in _ordered_domains(list(pred_paths.keys())):
        p_path = pred_paths[slug]
        raw_bytes = p_path.read_bytes()
        pred_shas[slug] = _sha256_bytes(raw_bytes)
        pred_sizes[slug] = len(raw_bytes)
        payload = json.loads(raw_bytes.decode("utf-8"))
        manifest_sub = manifest["subsets"][slug]
        _validate_live_domain_payload(slug, payload, manifest_sub, policy_sha)

        arm_orders = [q["arm_order"] for q in payload["queries"]]
        w_res = verify_williams_balance(arm_orders, arms=ARMS)
        if not w_res["williams_balance_verified"]:
            raise ValueError(f"Williams 8x8 balance verification failed for {slug!r}: {w_res['block_failures']}")
        williams_by_domain[slug] = w_res
        domain_query_counts[slug] = len(payload["queries"])
        live_payloads[slug] = payload

    parity = verify_pre_seal_live_vs_replay(
        live_payloads,
        policy,
        max_gap_diff_abort=max_gap_diff_abort,
        max_routing_mismatch_rate_abort=max_routing_mismatch_rate_abort,
    )

    seal = {
        "schema_version": SCHEMA_VERSION,
        "qrels_read": False,
        "policy_file": Path(policy_path).name,
        "policy_sha256": policy_sha,
        "manifest_file": Path(manifest_path).name,
        "manifest_sha256": manifest_sha,
        "predictions_files": {slug: Path(p).name for slug, p in pred_paths.items()},
        "predictions_sha256": pred_shas,
        "predictions_size_bytes": pred_sizes,
        "domain_query_counts": domain_query_counts,
        "total_locked_queries": int(sum(domain_query_counts.values())),
        "williams_balance_verified": True,
        "williams_by_domain": williams_by_domain,
        "pre_seal_parity": parity,
        "replay_exact_policy_match": bool(parity["replay_exact_policy_match"]),
        "sealed_utc": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
    }
    _write_json_new(seal_dest, seal, reject_qrels_key=True)
    return seal


def verify_committed_seal_before_qrels(
    seal_path: Path,
    *,
    repo_root: Path,
    policy_path: Path,
    manifest_path: Path,
    predictions_by_domain: dict[str, Path],
    out_path: Path,
    require_committed_seal: bool = True,
) -> dict[str, Any]:
    """Verify committed seal bytes (`git show HEAD:...`), flags & all 4 SHA-256 digests BEFORE qrels."""
    out_dest = Path(out_path)
    if out_dest.exists():
        raise FileExistsError(f"Refusing to overwrite existing live results file: {out_dest}")

    seal_file = Path(seal_path)
    if not seal_file.is_file():
        raise FileNotFoundError(f"Missing seal receipt: {seal_file}")
    seal_bytes = seal_file.read_bytes()
    seal = json.loads(seal_bytes.decode("utf-8"))
    if not isinstance(seal, dict):
        raise ValueError("Seal receipt must be a JSON object")
    _assert_no_forbidden_keys(seal, reject_qrels_key=True)

    if require_committed_seal:
        resolved_root = Path(repo_root).resolve()
        try:
            rel_seal = seal_file.resolve().relative_to(resolved_root).as_posix()
        except ValueError as exc:
            raise ValueError(
                f"Seal file {seal_file} is outside repo_root {resolved_root}"
            ) from exc
        proc = subprocess.run(
            ["git", "-C", str(resolved_root), "show", f"HEAD:{rel_seal}"],
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            raise ValueError(
                f"Seal file {rel_seal!r} is not committed in git HEAD: "
                f"{proc.stderr.decode('utf-8', errors='replace').strip()}"
            )
        if proc.stdout != seal_bytes:
            raise ValueError(
                f"Seal file {rel_seal!r} on disk differs from git HEAD:{rel_seal}"
            )

    if seal.get("qrels_read") is not False:
        raise ValueError("Seal must certify qrels_read == False")
    if seal.get("williams_balance_verified") is not True:
        raise ValueError("Seal must certify williams_balance_verified == True")
    pre_seal = seal.get("pre_seal_parity")
    if not isinstance(pre_seal, dict) or pre_seal.get("systematic_abort") is not False:
        raise ValueError("Seal pre_seal_parity must certify systematic_abort == False")

    sealed_utc_raw = seal.get("sealed_utc")
    if not isinstance(sealed_utc_raw, str) or not sealed_utc_raw.strip():
        raise ValueError("Seal missing valid 'sealed_utc'")
    sealed_dt = datetime.fromisoformat(sealed_utc_raw)
    if sealed_dt.tzinfo is None:
        raise ValueError(f"sealed_utc must be timezone-aware UTC, got {sealed_utc_raw!r}")
    if sealed_dt >= datetime.now(timezone.utc):
        raise ValueError(f"Invalid seal timestamp order: sealed_utc {sealed_utc_raw} >= now")

    policy_sha = _compute_sha256(policy_path)
    if seal.get("policy_sha256") != policy_sha:
        raise ValueError(
            f"Policy SHA-256 mismatch: seal={seal.get('policy_sha256')} != actual={policy_sha}"
        )
    manifest_sha = _compute_sha256(manifest_path)
    if seal.get("manifest_sha256") != manifest_sha:
        raise ValueError(
            f"Manifest SHA-256 mismatch: seal={seal.get('manifest_sha256')} != actual={manifest_sha}"
        )

    expected_pred_shas = seal.get("predictions_sha256")
    if not isinstance(expected_pred_shas, dict) or set(expected_pred_shas.keys()) != set(
        predictions_by_domain.keys()
    ):
        raise ValueError("Seal predictions_sha256 domain keys do not match predictions_by_domain")

    actual_pred_shas: dict[str, str] = {}
    for slug, pred_path in predictions_by_domain.items():
        actual_sha = _compute_sha256(pred_path)
        if expected_pred_shas[slug] != actual_sha:
            raise ValueError(
                f"Predictions SHA-256 mismatch for {slug!r}: "
                f"seal={expected_pred_shas[slug]} != actual={actual_sha}"
            )
        actual_pred_shas[slug] = actual_sha

    policy = _load_json_file(policy_path, "frozen policy")
    manifest = _load_json_file(manifest_path, "live queries manifest")
    _assert_no_forbidden_keys(policy, reject_qrels_key=True)
    _assert_no_forbidden_keys(manifest, reject_qrels_key=True)
    if policy.get("qrels_live_read") is not False:
        raise ValueError("Policy indicates live qrels were already read")
    if manifest.get("qrels_read") is not False:
        raise ValueError("Manifest indicates qrels were already read")

    return {
        "seal": seal,
        "sealed_dt": sealed_dt,
        "policy": policy,
        "manifest": manifest,
        "policy_sha256": policy_sha,
        "manifest_sha256": manifest_sha,
        "predictions_sha256": actual_pred_shas,
    }


def download_pinned_qrels(
    specs: dict[str, dict[str, str]],
    cache_dir: Path,
) -> dict[str, list[Path]]:
    """Download ONLY `qrels/*.parquet` shards for pinned 40-char HF revisions (post-seal only)."""
    import requests

    base_dir = Path(cache_dir)
    out: dict[str, list[Path]] = {}
    for slug in _ordered_domains(list(specs.keys())):
        spec = specs[slug]
        dataset = str(spec["dataset"]).strip()
        revision = str(spec["revision"]).strip().lower()
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError(f"Revision for {slug!r} must be a pinned 40-char SHA-1, got {revision!r}")

        tree_url = f"https://huggingface.co/api/datasets/{dataset}/tree/{revision}/qrels"
        resp = requests.get(tree_url, timeout=(20, 60))
        resp.raise_for_status()
        entries = resp.json()
        shard_paths = sorted(
            item["path"]
            for item in entries
            if isinstance(item, dict)
            and isinstance(item.get("path"), str)
            and item["path"].startswith("qrels/")
            and item["path"].endswith(".parquet")
        )
        if not shard_paths:
            raise ValueError(f"No qrels/*.parquet shards found at {tree_url}")

        target_dir = base_dir / slug / revision / "qrels"
        target_dir.mkdir(parents=True, exist_ok=True)
        local_files: list[Path] = []
        for rel_path in shard_paths:
            url = f"https://huggingface.co/datasets/{dataset}/resolve/{revision}/{rel_path}"
            dest = target_dir / Path(rel_path).name
            if not dest.is_file() or dest.stat().st_size == 0:
                tmp = dest.with_name(f"{dest.name}.{uuid.uuid4().hex}.tmp")
                with requests.get(url, timeout=(20, 120), stream=True) as stream:
                    stream.raise_for_status()
                    with tmp.open("wb") as handle:
                        for chunk in stream.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                handle.write(chunk)
                os.replace(tmp, dest)
            local_files.append(dest)
        out[slug] = local_files
    return out


def parse_qrels_allow_list(
    parquet_paths: Sequence[Path],
) -> tuple[dict[str, dict[str, float]], str]:
    """Read strictly `{query_id, corpus_id, score}` from qrels parquets (stripping forbidden columns)."""
    import pyarrow.parquet as pq

    if not parquet_paths:
        raise ValueError("parquet_paths must not be empty")

    qrels: dict[str, dict[str, float]] = {}
    for raw_path in parquet_paths:
        shard = Path(raw_path)
        pf = pq.ParquetFile(shard)
        schema_names = set(pf.schema_arrow.names)
        qid_col = "query_id" if "query_id" in schema_names else ("query-id" if "query-id" in schema_names else "")
        cid_col = "corpus_id" if "corpus_id" in schema_names else ("corpus-id" if "corpus-id" in schema_names else "")
        if not qid_col or not cid_col or "score" not in schema_names:
            raise ValueError(
                f"Qrels parquet {shard} missing allow-listed columns; found {sorted(schema_names)}"
            )

        selected_cols = [qid_col, cid_col, "score"]
        for batch in pf.iter_batches(batch_size=512, columns=selected_cols):
            for row in batch.to_pylist():
                qid = "" if row[qid_col] is None else str(row[qid_col]).strip()
                cid = "" if row[cid_col] is None else str(row[cid_col]).strip()
                if not qid or not cid:
                    raise ValueError(f"Empty query_id or corpus_id in {shard}")
                score = _validate_finite_real(row["score"], f"qrels[{qid!r}][{cid!r}]")
                if score < 0.0:
                    raise ValueError(f"Negative qrels score {score} for ({qid!r}, {cid!r})")
                q_map = qrels.setdefault(qid, {})
                if cid in q_map and not math.isclose(q_map[cid], score, rel_tol=0.0, abs_tol=TIE_TOL):
                    raise ValueError(
                        f"Conflicting duplicate qrels score for ({qid!r}, {cid!r}): {q_map[cid]} vs {score}"
                    )
                q_map[cid] = score

    canonical = {
        qid: {cid: qrels[qid][cid] for cid in sorted(qrels[qid], key=lambda c: c.encode("utf-8"))}
        for qid in sorted(qrels.keys(), key=lambda q: q.encode("utf-8"))
    }
    sha = _sha256_bytes(_canonical_json_bytes(canonical, sort_keys=True))
    return canonical, sha


def _resolve_page_to_doc_by_domain(
    domains: Sequence[str],
    live_payloads: dict[str, dict[str, Any]],
    manifest: dict[str, Any],
    *,
    page_to_doc_by_domain: dict[str, dict[str, str]] | None,
    hf_audit_dir: Path | None,
) -> dict[str, dict[str, str]]:
    """Resolve `{slug: {corpus_id: doc_id}}` from explicit arg, live predictions, or HF corpus parquets."""
    if page_to_doc_by_domain is not None:
        return {
            slug: {str(k): str(v) for k, v in page_to_doc_by_domain[slug].items()}
            for slug in domains
        }

    out: dict[str, dict[str, str]] = {}
    for slug in domains:
        p2d: dict[str, str] = {}
        if hf_audit_dir is not None:
            rev = manifest["subsets"][slug]["revision"]
            corpus_dir = Path(hf_audit_dir) / slug / rev / "corpus"
            shards = sorted(corpus_dir.glob("*.parquet")) if corpus_dir.is_dir() else []
            if shards:
                import pyarrow.parquet as pq

                for shard in shards:
                    pf = pq.ParquetFile(shard)
                    for batch in pf.iter_batches(batch_size=256, columns=["corpus_id", "doc_id"]):
                        for row in batch.to_pylist():
                            p2d[str(row["corpus_id"])] = str(row["doc_id"])
        if not p2d and "page_to_doc" in live_payloads[slug]:
            p2d = {str(k): str(v) for k, v in live_payloads[slug]["page_to_doc"].items()}
        if not p2d:
            raise ValueError(
                f"Missing page_to_doc mapping for {slug!r}; provide page_to_doc in predictions, "
                "--hf-audit-dir, or page_to_doc_by_domain"
            )
        out[slug] = p2d
    return out


def _aggregate_live_arm_summary(
    per_query_live: dict[str, dict[str, dict[str, Any]]],
    domains: Sequence[str],
    arm: str,
    *,
    l4_rate_usd_per_s: float = L4_RATE_USD_PER_S,
) -> dict[str, dict[str, Any]]:
    """Compute per-domain, `pooled`, and `macro2` quality, call-rate, and live-latency summaries."""
    per_domain_summary: dict[str, dict[str, Any]] = {}
    counts: dict[str, int] = {}

    for dom in domains:
        q_map = per_query_live[dom][arm]
        n_d = len(q_map)
        counts[dom] = n_d
        ms_vals = np.asarray([float(v["ms"]) for v in q_map.values()], dtype=np.float64)
        routed_vals = [float(v["routed"]) for v in q_map.values()]
        mean_ms = float(ms_vals.mean())
        p50, p95 = np.percentile(ms_vals, [50.0, 95.0])
        summary = {
            metric: float(np.mean([float(v[metric]) for v in q_map.values()]))
            for metric in METRIC_NAMES
        }
        summary.update(
            {
                "queries": int(n_d),
                "called_queries": int(sum(1 for r in routed_vals if r > 0.5)),
                "call_rate": float(np.mean(routed_vals)),
                "mean_ms": mean_ms,
                "p50_ms": float(p50),
                "p95_ms": float(p95),
                "gpu_s_per_1000q": mean_ms,
                "l4_usd_per_1000q": float(mean_ms * l4_rate_usd_per_s),
            }
        )
        per_domain_summary[dom] = summary

    total_n = sum(counts.values())
    weights = {dom: float(counts[dom] / total_n) for dom in domains}
    pooled_ms = np.concatenate(
        [np.asarray([float(v["ms"]) for v in per_query_live[dom][arm].values()], dtype=np.float64) for dom in domains]
    )
    pooled_mean_ms = float(pooled_ms.mean())
    p50_p, p95_p = np.percentile(pooled_ms, [50.0, 95.0])
    pooled_summary = {
        metric: float(sum(weights[dom] * per_domain_summary[dom][metric] for dom in domains))
        for metric in METRIC_NAMES
    }
    pooled_called = sum(per_domain_summary[dom]["called_queries"] for dom in domains)
    pooled_summary.update(
        {
            "queries": int(total_n),
            "called_queries": int(pooled_called),
            "call_rate": float(pooled_called / total_n),
            "mean_ms": pooled_mean_ms,
            "p50_ms": float(p50_p),
            "p95_ms": float(p95_p),
            "gpu_s_per_1000q": pooled_mean_ms,
            "l4_usd_per_1000q": float(pooled_mean_ms * l4_rate_usd_per_s),
        }
    )

    macro_w = 1.0 / float(len(domains))
    macro_summary = {
        metric: float(sum(per_domain_summary[dom][metric] for dom in domains) * macro_w)
        for metric in METRIC_NAMES
    }
    macro_mean_ms = float(sum(per_domain_summary[dom]["mean_ms"] for dom in domains) * macro_w)
    macro_summary.update(
        {
            "domain_count": int(len(domains)),
            "queries": int(total_n),
            "call_rate": float(sum(per_domain_summary[dom]["call_rate"] for dom in domains) * macro_w),
            "mean_ms": macro_mean_ms,
            "p50_ms": float(sum(per_domain_summary[dom]["p50_ms"] for dom in domains) * macro_w),
            "p95_ms": float(sum(per_domain_summary[dom]["p95_ms"] for dom in domains) * macro_w),
            "gpu_s_per_1000q": macro_mean_ms,
            "l4_usd_per_1000q": float(macro_mean_ms * l4_rate_usd_per_s),
        }
    )
    return {
        "per_domain": per_domain_summary,
        "pooled": pooled_summary,
        "macro2": macro_summary,
    }


def _evaluate_replay_at_quotas(
    *,
    quotas_by_domain: dict[str, int],
    domains: Sequence[str],
    qids_by_domain: dict[str, list[str]],
    replay_gaps_by_domain: dict[str, dict[str, dict[str, float]]],
    replay_metrics_0: dict[str, dict[str, dict[str, dict[str, float]]]],
    replay_metrics_100: dict[str, dict[str, dict[str, dict[str, float]]]],
    clusters_by_domain: dict[str, list[list[str]]],
    draws: int,
    mc_draws: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run per-domain top-`B_d` `(gap, qid)` replay + stratified random + bootstrap (NO live latency)."""
    per_domain_out: dict[str, dict[str, Any]] = {}
    replay_pq_out: dict[str, dict[str, dict[str, dict[str, float]]]] = {
        dom: {} for dom in domains
    }
    counts = {dom: len(qids_by_domain[dom]) for dom in domains}
    total_n = sum(counts.values())
    weights = {dom: float(counts[dom] / total_n) for dom in domains}

    for dom in domains:
        qids_d = qids_by_domain[dom]
        b_d = int(quotas_by_domain[dom])
        per_domain_out[dom] = {}
        for fam in LIVE_FAMILIES:
            gaps_map = replay_gaps_by_domain[dom][fam]
            ordered = sorted(qids_d, key=lambda q: (gaps_map[q], q.encode("utf-8")))
            routed_set = set(ordered[:b_d])
            pq_fam: dict[str, dict[str, float]] = {}
            for qid in qids_d:
                routed = qid in routed_set
                src_m = replay_metrics_100[dom][fam][qid] if routed else replay_metrics_0[dom][fam][qid]
                pq_fam[qid] = {
                    "ndcg10": float(src_m["ndcg10"]),
                    "hit1": float(src_m["hit1"]),
                    "routed": 1.0 if routed else 0.0,
                }
            replay_pq_out[dom][fam] = pq_fam
            per_domain_out[dom][fam] = {
                "queries": int(len(qids_d)),
                "routed_count": int(b_d),
                "routed_rate": float(b_d / len(qids_d)),
                "ndcg10": float(np.mean([pq_fam[q]["ndcg10"] for q in qids_d])),
                "hit1": float(np.mean([pq_fam[q]["hit1"] for q in qids_d])),
            }

    pooled_out: dict[str, Any] = {}
    macro_out: dict[str, Any] = {}
    for fam in LIVE_FAMILIES:
        pooled_out[fam] = {
            "queries": int(total_n),
            "routed_count": int(sum(per_domain_out[d][fam]["routed_count"] for d in domains)),
            "routed_rate": float(sum(per_domain_out[d][fam]["routed_count"] for d in domains) / total_n),
            "ndcg10": float(sum(weights[d] * per_domain_out[d][fam]["ndcg10"] for d in domains)),
            "hit1": float(sum(weights[d] * per_domain_out[d][fam]["hit1"] for d in domains)),
        }
        macro_out[fam] = {
            "domain_count": int(len(domains)),
            "routed_rate": float(sum(per_domain_out[d][fam]["routed_rate"] for d in domains) / len(domains)),
            "ndcg10": float(sum(per_domain_out[d][fam]["ndcg10"] for d in domains) / len(domains)),
            "hit1": float(sum(per_domain_out[d][fam]["hit1"] for d in domains) / len(domains)),
        }

    # Stratified cluster bootstrap of QPAF-SA - static at matched quota B_d.
    contrast_out: dict[str, Any] = {}
    for metric in ("ndcg10", "hit1"):
        deltas = {
            dom: {
                qid: replay_pq_out[dom]["qpaf_sa"][qid][metric]
                - replay_pq_out[dom]["static"][qid][metric]
                for qid in qids_by_domain[dom]
            }
            for dom in domains
        }
        contrast_out[metric] = stratified_cluster_bootstrap(
            deltas, clusters_by_domain, draws=draws, seed=seed
        )

    # Stratified random baseline + paired query-level `margin_q - E[random_q]` cluster CIs.
    random_by_fam_metric: dict[str, dict[str, Any]] = {}
    contrast_vs_random: dict[str, dict[str, Any]] = {}
    for fam in LIVE_FAMILIES:
        random_by_fam_metric[fam] = {}
        contrast_vs_random[fam] = {}
        for metric in ("ndcg10", "hit1"):
            b_dom = {
                dom: np.asarray([replay_metrics_0[dom][fam][q][metric] for q in qids_by_domain[dom]], dtype=np.float64)
                for dom in domains
            }
            a_dom = {
                dom: np.asarray([replay_metrics_100[dom][fam][q][metric] for q in qids_by_domain[dom]], dtype=np.float64)
                for dom in domains
            }
            random_by_fam_metric[fam][metric] = stratified_random_curve_by_domain(
                b_dom, a_dom, quotas_by_domain, draws=mc_draws, seed=seed
            )
            chosen_dom = {
                dom: {q: replay_pq_out[dom][fam][q][metric] for q in qids_by_domain[dom]}
                for dom in domains
            }
            before_dom = {
                dom: {q: float(replay_metrics_0[dom][fam][q][metric]) for q in qids_by_domain[dom]}
                for dom in domains
            }
            after_dom = {
                dom: {q: float(replay_metrics_100[dom][fam][q][metric]) for q in qids_by_domain[dom]}
                for dom in domains
            }
            contrast_vs_random[fam][metric] = paired_router_vs_random_bootstrap(
                chosen_dom,
                before_dom,
                after_dom,
                quotas_by_domain,
                clusters_by_domain,
                draws=draws,
                seed=seed,
            )

    summary_record = {
        "live_latency_ms": None,
        "latency_note": "replay_only_no_live_latency",
        "quotas_by_domain": {dom: int(quotas_by_domain[dom]) for dom in domains},
        "per_domain": per_domain_out,
        "pooled": pooled_out,
        "macro2": macro_out,
        "contrast_qpaf_sa_minus_static": contrast_out,
        "contrast_vs_random": contrast_vs_random,
        "random_baseline": {
            "quotas_by_domain": {dom: int(quotas_by_domain[dom]) for dom in domains},
            "by_family": random_by_fam_metric,
        },
    }
    pq_record = {
        "quotas_by_domain": {dom: int(quotas_by_domain[dom]) for dom in domains},
        "per_domain": replay_pq_out,
    }
    return summary_record, pq_record


def _boot_live_policy_contrasts(
    per_query_live: dict[str, dict[str, dict[str, dict[str, Any]]]],
    clusters_by_domain: dict[str, list[list[str]]],
    domains: Sequence[str],
    *,
    policy_tag: str,
    draws: int,
    seed: int,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Compute all 5 primary contrasts (`pooled`, `macro2`, `per_domain`) for `tol` or `25pct`."""
    arm_st = f"static_router_{policy_tag}"
    arm_sa = f"qpaf_sa_router_{policy_tag}"
    key_st_self = f"static_{policy_tag}_vs_static_100"
    key_sa_self = f"qpaf_sa_{policy_tag}_vs_qpaf_sa_100"
    key_dir = f"qpaf_sa_{policy_tag}_vs_static_{policy_tag}"
    key_calls = f"calls_qpaf_sa_{policy_tag}_minus_static_{policy_tag}"
    key_lat = f"latency_ms_qpaf_sa_{policy_tag}_minus_static_{policy_tag}"

    def _boot(left_arm: str, right_arm: str, field: str) -> dict[str, Any]:
        vals = {
            dom: {
                qid: float(per_query_live[dom][left_arm][qid][field])
                - float(per_query_live[dom][right_arm][qid][field])
                for qid in per_query_live[dom][left_arm]
            }
            for dom in domains
        }
        return stratified_cluster_bootstrap(vals, clusters_by_domain, draws=draws, seed=seed)

    b_st_n = _boot(arm_st, "static_100", "ndcg10")
    b_st_h = _boot(arm_st, "static_100", "hit1")
    b_sa_n = _boot(arm_sa, "qpaf_sa_100", "ndcg10")
    b_sa_h = _boot(arm_sa, "qpaf_sa_100", "hit1")
    b_dir_n = _boot(arm_sa, arm_st, "ndcg10")
    b_dir_h = _boot(arm_sa, arm_st, "hit1")
    b_calls = _boot(arm_sa, arm_st, "routed")
    b_lat = _boot(arm_sa, arm_st, "ms")

    scoped: dict[str, dict[str, Any]] = {}
    for scope in ("pooled", "macro2"):
        scoped[scope] = {
            key_st_self: {"ndcg10": b_st_n[scope], "hit1": b_st_h[scope]},
            key_sa_self: {"ndcg10": b_sa_n[scope], "hit1": b_sa_h[scope]},
            key_dir: {"ndcg10": b_dir_n[scope], "hit1": b_dir_h[scope]},
            key_calls: b_calls[scope],
            key_lat: b_lat[scope],
        }
    per_domain = {
        dom: {
            key_st_self: {"ndcg10": b_st_n["per_domain"][dom], "hit1": b_st_h["per_domain"][dom]},
            key_sa_self: {"ndcg10": b_sa_n["per_domain"][dom], "hit1": b_sa_h["per_domain"][dom]},
            key_dir: {"ndcg10": b_dir_n["per_domain"][dom], "hit1": b_dir_h["per_domain"][dom]},
            key_calls: b_calls["per_domain"][dom],
            key_lat: b_lat["per_domain"][dom],
        }
        for dom in domains
    }
    return scoped, per_domain


def open_live_results(
    *,
    seal_path: Path,
    policy_path: Path,
    manifest_path: Path,
    qrels_cache_dir: Path,
    out_path: Path,
    predictions_by_domain: dict[str, Path] | None = None,
    physics_predictions_path: Path | None = None,
    energy_predictions_path: Path | None = None,
    repo_root: Path | None = None,
    hf_audit_dir: Path | None = None,
    page_to_doc_by_domain: dict[str, dict[str, str]] | None = None,
    require_committed_seal: bool = True,
    qrels_downloader: Callable[[dict[str, dict[str, str]], Path], dict[str, Sequence[Path]]] = download_pinned_qrels,
    draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    mc_draws: int = DEFAULT_MC_RANDOM_DRAWS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Verify committed seal before any qrels download, open once, and write create-once live results."""
    pred_paths = _resolve_predictions_by_domain(
        predictions_by_domain, physics_predictions_path, energy_predictions_path
    )
    resolved_repo_root = (
        Path(repo_root)
        if repo_root is not None
        else _find_repo_root(Path(__file__).resolve())
    )

    # STRICT TRUST BOUNDARY: verify committed seal & all 4 SHA-256 digests BEFORE downloading qrels!
    verified = verify_committed_seal_before_qrels(
        seal_path,
        repo_root=resolved_repo_root,
        policy_path=policy_path,
        manifest_path=manifest_path,
        predictions_by_domain=pred_paths,
        out_path=out_path,
        require_committed_seal=require_committed_seal,
    )
    seal = verified["seal"]
    policy = verified["policy"]
    manifest = verified["manifest"]
    sealed_dt = verified["sealed_dt"]

    domains = _ordered_domains(list(pred_paths.keys()))
    specs = {slug: dict(LIVE_SPECS[slug]) for slug in domains}
    for slug in domains:
        sub_m = manifest["subsets"][slug]
        specs[slug]["dataset"] = sub_m["dataset"]
        specs[slug]["revision"] = sub_m["revision"]

    qrels_files_by_domain = qrels_downloader(specs, Path(qrels_cache_dir))
    opened_dt = datetime.now(timezone.utc)
    if sealed_dt >= opened_dt:
        raise ValueError(
            f"Invalid seal timestamp order: sealed_utc={seal['sealed_utc']} >= opened_utc={opened_dt.isoformat()}"
        )

    qrels_by_domain: dict[str, dict[str, dict[str, float]]] = {}
    qrels_sha_by_domain: dict[str, str] = {}
    for slug in domains:
        qrels_d, q_sha = parse_qrels_allow_list(qrels_files_by_domain[slug])
        qrels_by_domain[slug] = qrels_d
        qrels_sha_by_domain[slug] = q_sha

    live_payloads = {
        slug: json.loads(pred_paths[slug].read_bytes().decode("utf-8"))
        for slug in domains
    }
    p2d_by_domain = _resolve_page_to_doc_by_domain(
        domains,
        live_payloads,
        manifest,
        page_to_doc_by_domain=page_to_doc_by_domain,
        hf_audit_dir=hf_audit_dir,
    )

    qids_by_domain: dict[str, list[str]] = {}
    affected_by_domain: dict[str, list[str]] = {}
    no_pos_by_domain: dict[str, list[str]] = {}
    unaffected_by_domain: dict[str, list[str]] = {}
    clusters_by_domain: dict[str, list[list[str]]] = {}
    doc_counts_by_domain: dict[str, int] = {}

    per_query_live: dict[str, dict[str, dict[str, dict[str, Any]]]] = {dom: {arm: {} for arm in ARMS} for dom in domains}
    replay_gaps: dict[str, dict[str, dict[str, float]]] = {dom: {"static": {}, "qpaf_sa": {}} for dom in domains}
    replay_m0: dict[str, dict[str, dict[str, dict[str, float]]]] = {dom: {"static": {}, "qpaf_sa": {}} for dom in domains}
    replay_m100: dict[str, dict[str, dict[str, dict[str, float]]]] = {dom: {"static": {}, "qpaf_sa": {}} for dom in domains}

    for slug in domains:
        s_manifest = manifest["subsets"][slug]
        doc_counts_by_domain[slug] = int(s_manifest["doc_count"])
        locked_qids = [str(q["query_id"]) for q in s_manifest["queries"]]
        qids_by_domain[slug] = locked_qids

        p2d = dict(p2d_by_domain[slug])
        ex_docs = set(s_manifest.get("excluded_doc_ids", []))
        ex_pages = set(s_manifest.get("excluded_page_ids", [])) | {
            pid for pid, did in p2d.items() if did in ex_docs
        }
        for pid in ex_pages:
            p2d.setdefault(pid, f"__excluded_page__::{pid}")

        qrels_sub = qrels_by_domain[slug]
        affected: list[str] = []
        no_pos: list[str] = []
        unaffected: list[str] = []
        for qid in locked_qids:
            positives = list(_positive_qrels(qrels_sub.get(qid, {})).keys())
            if not positives:
                no_pos.append(qid)
            elif any(pid in ex_pages for pid in positives):
                affected.append(qid)
            else:
                unaffected.append(qid)
        affected_by_domain[slug] = sorted(affected, key=lambda q: q.encode("utf-8"))
        no_pos_by_domain[slug] = sorted(no_pos, key=lambda q: q.encode("utf-8"))
        unaffected_by_domain[slug] = unaffected

        clusters_by_domain[slug] = build_connected_doc_clusters(locked_qids, qrels_sub, p2d)

        for qrec in live_payloads[slug]["queries"]:
            qid = str(qrec["query_id"])
            q_qrels = qrels_sub.get(qid, {})
            for arm in ARMS:
                arm_rec = qrec["arms"][arm]
                routed_flag = _validate_bool(arm_rec.get("routed"), f"{slug}/{qid}/{arm}.routed")
                scores = score_query_ranking(arm_rec["ranked_top20"], q_qrels, graded=True)
                per_query_live[slug][arm][qid] = {
                    "ndcg10": float(scores["ndcg10"]),
                    "hit1": float(scores["hit1"]),
                    "hit3": float(scores["hit3"]),
                    "recall1": float(scores["recall1"]),
                    "recall20": float(scores["recall20"]),
                    "routed": 1.0 if routed_flag else 0.0,
                    "ms": float(arm_rec["latency_ms"]),
                }
            for fam, arm0, arm100 in (
                ("static", "static_0", "static_100"),
                ("qpaf_sa", "qpaf_sa_0", "qpaf_sa_100"),
            ):
                replay_gaps[slug][fam][qid] = float(qrec["arms"][arm0]["gap"])
                replay_m0[slug][fam][qid] = per_query_live[slug][arm0][qid]
                replay_m100[slug][fam][qid] = per_query_live[slug][arm100][qid]

    cluster_counts = {slug: len(clusters_by_domain[slug]) for slug in domains}
    locked_counts = {slug: len(qids_by_domain[slug]) for slug in domains}
    total_locked = sum(locked_counts.values())
    weights = {slug: float(locked_counts[slug] / total_locked) for slug in domains}

    # Live 8-arm summary (with live latency metrics attached ONLY here!).
    live_arms_by_domain: dict[str, dict[str, Any]] = {slug: {} for slug in domains}
    live_arms_pooled: dict[str, Any] = {}
    live_arms_macro2: dict[str, Any] = {}
    l4_rate = float(policy.get("l4_rate_usd_per_s", L4_RATE_USD_PER_S))
    for arm in ARMS:
        agg = _aggregate_live_arm_summary(per_query_live, domains, arm, l4_rate_usd_per_s=l4_rate)
        for slug in domains:
            live_arms_by_domain[slug][arm] = agg["per_domain"][slug]
        live_arms_pooled[arm] = agg["pooled"]
        live_arms_macro2[arm] = agg["macro2"]

    # tau_25pct call-rate shift measured strictly against `dev_rate_actual` (`k_25pct / 965`).
    tau_25_shift: dict[str, Any] = {}
    for fam in LIVE_FAMILIES:
        arm_25 = f"{fam}_router_25pct"
        dev_actual = float(policy["tau_25pct"][fam]["dev_rate_actual"])
        tau_25_shift[fam] = {
            "tau": float(policy["tau_25pct"][fam]["tau"]),
            "dev_routed_count": int(policy["tau_25pct"][fam]["routed_count"]),
            "dev_total_queries": int(policy["tau_25pct"][fam]["total_queries"]),
            "dev_rate_actual": dev_actual,
            "per_domain": {
                slug: {
                    "live_rate": float(live_arms_by_domain[slug][arm_25]["call_rate"]),
                    "shift_pp": float(100.0 * (live_arms_by_domain[slug][arm_25]["call_rate"] - dev_actual)),
                }
                for slug in domains
            },
            "pooled": {
                "live_rate": float(live_arms_pooled[arm_25]["call_rate"]),
                "shift_pp": float(100.0 * (live_arms_pooled[arm_25]["call_rate"] - dev_actual)),
            },
            "macro2": {
                "live_rate": float(live_arms_macro2[arm_25]["call_rate"]),
                "shift_pp": float(100.0 * (live_arms_macro2[arm_25]["call_rate"] - dev_actual)),
            },
        }

    # Stratified cluster bootstrap contrasts & verdicts.
    tol_scoped, tol_per_dom = _boot_live_policy_contrasts(
        per_query_live, clusters_by_domain, domains, policy_tag="tol", draws=draws, seed=seed
    )
    p25_scoped, p25_per_dom = _boot_live_policy_contrasts(
        per_query_live, clusters_by_domain, domains, policy_tag="25pct", draws=draws, seed=seed
    )
    verdicts = evaluate_router_verdicts(
        tol_scoped["pooled"],
        tol_per_dom,
        cluster_counts,
        tol_ndcg10=float(policy.get("tol_ndcg10", DEFAULT_TOL_NDCG10)),
        tol_hit1=float(policy.get("tol_hit1", DEFAULT_TOL_HIT1)),
    )

    # Measurement 1: per-domain matched-budget replay (`B_d = min(calls_static,d, calls_qpaf,d)`) + budget grid.
    replay_matched_budget: dict[str, Any] = {}
    pq_replay_matched: dict[str, Any] = {}
    for policy_name, st_arm, sa_arm in (
        ("tau_tol", "static_router_tol", "qpaf_sa_router_tol"),
        ("tau_25pct", "static_router_25pct", "qpaf_sa_router_25pct"),
    ):
        quotas = {
            slug: min(
                int(live_arms_by_domain[slug][st_arm]["called_queries"]),
                int(live_arms_by_domain[slug][sa_arm]["called_queries"]),
            )
            for slug in domains
        }
        mb_sum, mb_pq = _evaluate_replay_at_quotas(
            quotas_by_domain=quotas,
            domains=domains,
            qids_by_domain=qids_by_domain,
            replay_gaps_by_domain=replay_gaps,
            replay_metrics_0=replay_m0,
            replay_metrics_100=replay_m100,
            clusters_by_domain=clusters_by_domain,
            draws=draws,
            mc_draws=mc_draws,
            seed=seed,
        )
        replay_matched_budget[policy_name] = mb_sum
        pq_replay_matched[policy_name] = mb_pq

    replay_budget_grid: dict[str, Any] = {}
    pq_replay_grid: dict[str, Any] = {}
    for frac in BUDGET_GRID_FRACTIONS:
        pct_key = f"{int(round(frac * 100))}pct"
        quotas = {
            slug: (locked_counts[slug] if frac == 1.0 else math.floor(frac * locked_counts[slug]))
            for slug in domains
        }
        g_sum, g_pq = _evaluate_replay_at_quotas(
            quotas_by_domain=quotas,
            domains=domains,
            qids_by_domain=qids_by_domain,
            replay_gaps_by_domain=replay_gaps,
            replay_metrics_0=replay_m0,
            replay_metrics_100=replay_m100,
            clusters_by_domain=clusters_by_domain,
            draws=draws,
            mc_draws=mc_draws,
            seed=seed,
        )
        replay_budget_grid[pct_key] = g_sum
        pq_replay_grid[pct_key] = g_pq

    # ViDoSeek transfer threshold replay (`tau_val_clean_25pct`, no live latency!).
    replay_vidoseek_transfer: dict[str, Any] = {}
    for fam in LIVE_FAMILIES:
        t_cfg = policy["tau_val_clean_25pct"][fam]
        tau_tr = float(t_cfg["tau"])
        dev_actual_vs = float(t_cfg["dev_rate_actual"])
        per_dom_tr: dict[str, Any] = {}
        for slug in domains:
            qids_d = qids_by_domain[slug]
            routed_q = [q for q in qids_d if replay_gaps[slug][fam][q] < tau_tr]
            routed_set = set(routed_q)
            n_vals = [
                replay_m100[slug][fam][q]["ndcg10"] if q in routed_set else replay_m0[slug][fam][q]["ndcg10"]
                for q in qids_d
            ]
            h_vals = [
                replay_m100[slug][fam][q]["hit1"] if q in routed_set else replay_m0[slug][fam][q]["hit1"]
                for q in qids_d
            ]
            r_rate = float(len(routed_q) / len(qids_d))
            per_dom_tr[slug] = {
                "queries": int(len(qids_d)),
                "routed_count": int(len(routed_q)),
                "routed_rate": r_rate,
                "shift_pp": float(100.0 * (r_rate - dev_actual_vs)),
                "ndcg10": float(np.mean(n_vals)),
                "hit1": float(np.mean(h_vals)),
            }
        pooled_routed = sum(per_dom_tr[s]["routed_count"] for s in domains)
        pooled_rate = float(pooled_routed / total_locked)
        replay_vidoseek_transfer[fam] = {
            "live_latency_ms": None,
            "latency_note": "replay_only_no_live_latency",
            "tau": tau_tr,
            "dev_rate_actual": dev_actual_vs,
            "per_domain": per_dom_tr,
            "pooled": {
                "queries": int(total_locked),
                "routed_count": int(pooled_routed),
                "routed_rate": pooled_rate,
                "shift_pp": float(100.0 * (pooled_rate - dev_actual_vs)),
                "ndcg10": float(sum(weights[s] * per_dom_tr[s]["ndcg10"] for s in domains)),
                "hit1": float(sum(weights[s] * per_dom_tr[s]["hit1"] for s in domains)),
            },
            "macro2": {
                "routed_rate": float(sum(per_dom_tr[s]["routed_rate"] for s in domains) / len(domains)),
                "shift_pp": float(100.0 * ((sum(per_dom_tr[s]["routed_rate"] for s in domains) / len(domains)) - dev_actual_vs)),
                "ndcg10": float(sum(per_dom_tr[s]["ndcg10"] for s in domains) / len(domains)),
                "hit1": float(sum(per_dom_tr[s]["hit1"] for s in domains) / len(domains)),
            },
        }

    # Live-vs-replay sensitivity at locked thresholds (essential whenever `replay_exact_policy_match is False`).
    live_vs_replay_sens: dict[str, Any] = {}
    for p_name, tau_block in (("tau_tol", policy["tau_tol"]), ("tau_25pct", policy["tau_25pct"])):
        tag = "tol" if p_name == "tau_tol" else "25pct"
        fam_sens: dict[str, Any] = {}
        for fam in LIVE_FAMILIES:
            arm_live = f"{fam}_router_{tag}"
            tau_val = float(tau_block[fam]["tau"])
            dom_sens: dict[str, Any] = {}
            for slug in domains:
                qids_d = qids_by_domain[slug]
                routed_rep = {q for q in qids_d if replay_gaps[slug][fam][q] < tau_val}
                rep_n = float(
                    np.mean(
                        [
                            replay_m100[slug][fam][q]["ndcg10"] if q in routed_rep else replay_m0[slug][fam][q]["ndcg10"]
                            for q in qids_d
                        ]
                    )
                )
                rep_h = float(
                    np.mean(
                        [
                            replay_m100[slug][fam][q]["hit1"] if q in routed_rep else replay_m0[slug][fam][q]["hit1"]
                            for q in qids_d
                        ]
                    )
                )
                live_n = float(live_arms_by_domain[slug][arm_live]["ndcg10"])
                live_h = float(live_arms_by_domain[slug][arm_live]["hit1"])
                dom_sens[slug] = {
                    "live_ndcg10": live_n,
                    "replay_ndcg10": rep_n,
                    "abs_delta_ndcg10": float(abs(live_n - rep_n)),
                    "live_hit1": live_h,
                    "replay_hit1": rep_h,
                    "abs_delta_hit1": float(abs(live_h - rep_h)),
                }
            p_live_n = float(live_arms_pooled[arm_live]["ndcg10"])
            p_live_h = float(live_arms_pooled[arm_live]["hit1"])
            p_rep_n = float(sum(weights[s] * dom_sens[s]["replay_ndcg10"] for s in domains))
            p_rep_h = float(sum(weights[s] * dom_sens[s]["replay_hit1"] for s in domains))
            fam_sens[fam] = {
                "per_domain": dom_sens,
                "pooled": {
                    "live_ndcg10": p_live_n,
                    "replay_ndcg10": p_rep_n,
                    "abs_delta_ndcg10": float(abs(p_live_n - p_rep_n)),
                    "live_hit1": p_live_h,
                    "replay_hit1": p_rep_h,
                    "abs_delta_hit1": float(abs(p_live_h - p_rep_h)),
                },
            }
        live_vs_replay_sens[p_name] = fam_sens

    # Optional answerable_unaffected_queries sensitivity if exclusions or zero-positive queries exist.
    any_excl_or_nopos = any(affected_by_domain.values()) or any(no_pos_by_domain.values())
    sensitivity_unaffected: dict[str, Any] | None = None
    if any_excl_or_nopos:
        sensitivity_unaffected = {
            "label": "answerable_unaffected_queries",
            "query_counts_by_domain": {s: len(unaffected_by_domain[s]) for s in domains},
            "total_queries": int(sum(len(unaffected_by_domain[s]) for s in domains)),
            "per_domain": {
                s: {
                    arm: {
                        metric: (
                            float(np.mean([per_query_live[s][arm][q][metric] for q in unaffected_by_domain[s]]))
                            if unaffected_by_domain[s]
                            else 0.0
                        )
                        for metric in ("ndcg10", "hit1")
                    }
                    for arm in ARMS
                }
                for s in domains
            },
        }

    qrels_sha_combined = _sha256_bytes(
        _canonical_json_bytes({s: qrels_sha_by_domain[s] for s in domains}, sort_keys=True)
    )
    opened_utc = opened_dt.isoformat(timespec="microseconds")

    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "graded": True,
        "bootstrap_draws": int(draws),
        "bootstrap_seed": int(seed),
        "mc_random_draws": int(mc_draws),
        "domains": domains,
        "arms": list(ARMS),
        "locked_queries_by_domain": locked_counts,
        "total_locked_queries": int(total_locked),
        "doc_counts_by_domain": doc_counts_by_domain,
        "cluster_counts_by_domain": cluster_counts,
        "single_cluster_domains": [d for d in domains if cluster_counts[d] == 1],
        "pooled_ci_conditional_on_single_cluster_domains": any(
            cluster_counts[d] == 1 for d in domains
        ),
        "queries_affected_by_doc_exclusion": affected_by_domain,
        "queries_affected_by_doc_exclusion_count": int(sum(len(v) for v in affected_by_domain.values())),
        "queries_without_positive": no_pos_by_domain,
        "queries_without_positive_count": int(sum(len(v) for v in no_pos_by_domain.values())),
        "answerable_unaffected_queries": sensitivity_unaffected,
        "policy_sha256": verified["policy_sha256"],
        "manifest_sha256": verified["manifest_sha256"],
        "predictions_sha256": verified["predictions_sha256"],
        "qrels_sha256_by_domain": qrels_sha_by_domain,
        "qrels_sha256": qrels_sha_combined,
        "seal": seal,
        "sealed_utc": seal["sealed_utc"],
        "opened_utc": opened_utc,
        "replay_exact_policy_match": bool(seal["replay_exact_policy_match"]),
        "live_arms": {
            "per_domain": live_arms_by_domain,
            "pooled": live_arms_pooled,
            "macro2": live_arms_macro2,
        },
        "tau_25pct_call_rate_shift": tau_25_shift,
        "live_contrasts": {
            "tau_tol": {**tol_scoped, "per_domain": tol_per_dom},
            "tau_25pct": {**p25_scoped, "per_domain": p25_per_dom},
        },
        "verdicts": verdicts,
        "replay_matched_budget": replay_matched_budget,
        "replay_budget_grid": replay_budget_grid,
        "replay_vidoseek_transfer": replay_vidoseek_transfer,
        "live_vs_replay_metric_sensitivity": live_vs_replay_sens,
        "bootstrap_inputs": {
            "domains": domains,
            "locked_query_counts": locked_counts,
            "clusters": clusters_by_domain,
            "per_query_live": per_query_live,
            "per_query_replay": {
                "matched_budget": pq_replay_matched,
                "budget_grid": pq_replay_grid,
            },
        },
    }
    _write_json_new(out_path, result, reject_qrels_key=True)
    return result


def _cli_analyze_offline(args: argparse.Namespace) -> int:
    res = analyze_offline(
        args.phase1_cache,
        args.phase1_policy,
        args.raw_scores,
        args.queries_json,
        args.out,
        ocr_path=args.ocr,
        vidore_stage1_cache_dir=args.vidore_stage1_cache_dir,
        mc_draws=args.mc_draws,
        draws=args.draws,
        seed=args.seed,
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "qrels_live_read": res["qrels_live_read"],
                "vidore_965_tau_tol": {
                    fam: res["datasets"]["vidore_v3_dev"]["arms"][fam]["tau_tol"]["routed_count"]
                    for fam in LIVE_FAMILIES
                },
                "out": str(args.out),
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
    return 0


def _cli_lock_policy(args: argparse.Namespace) -> int:
    policy = lock_policy(
        args.offline_analysis,
        args.phase1_policy,
        args.audit,
        args.manifest,
        args.out,
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "qrels_live_read": policy["qrels_live_read"],
                "policy_sha256": _compute_sha256(args.out),
                "tau_tol": policy["tau_tol"],
                "tau_25pct": policy["tau_25pct"],
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
    return 0


def _cli_seal(args: argparse.Namespace) -> int:
    seal = seal_live_predictions(
        policy_path=args.policy,
        manifest_path=args.manifest,
        out_seal_path=args.out_seal,
        physics_predictions_path=args.physics_predictions,
        energy_predictions_path=args.energy_predictions,
        max_gap_diff_abort=args.max_gap_diff_abort,
        max_routing_mismatch_rate_abort=args.max_routing_mismatch_rate_abort,
    )
    print(json.dumps(seal, indent=2, sort_keys=True, allow_nan=False))
    return 0


def _cli_open(args: argparse.Namespace) -> int:
    res = open_live_results(
        seal_path=args.seal,
        policy_path=args.policy,
        manifest_path=args.manifest,
        physics_predictions_path=args.physics_predictions,
        energy_predictions_path=args.energy_predictions,
        qrels_cache_dir=args.qrels_cache_dir,
        out_path=args.out,
        repo_root=args.repo_root,
        hf_audit_dir=args.hf_audit_dir,
        require_committed_seal=args.require_committed_seal,
        draws=args.draws,
        mc_draws=args.mc_draws,
        seed=args.seed,
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "total_locked_queries": res["total_locked_queries"],
                "cluster_counts_by_domain": res["cluster_counts_by_domain"],
                "verdicts": res["verdicts"],
                "replay_exact_policy_match": res["replay_exact_policy_match"],
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Mục 4 offline router analyzer, policy locker, pre-seal parity gate, and create-once opener."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_off = sub.add_parser("analyze-offline", help="Analyze Phase-1 caches ($0 GPU) before locking thresholds.")
    p_off.add_argument("--phase1-cache", type=Path, required=True)
    p_off.add_argument("--phase1-policy", type=Path, required=True)
    p_off.add_argument("--raw-scores", type=Path, required=True)
    p_off.add_argument("--queries-json", type=Path, required=True)
    p_off.add_argument("--ocr", type=Path, default=None)
    p_off.add_argument("--vidore-stage1-cache-dir", type=Path, default=None)
    p_off.add_argument("--mc-draws", type=int, default=DEFAULT_MC_RANDOM_DRAWS)
    p_off.add_argument("--draws", type=int, default=DEFAULT_BOOTSTRAP_DRAWS)
    p_off.add_argument("--seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    p_off.add_argument("--out", type=Path, required=True)
    p_off.set_defaults(handler=_cli_analyze_offline)

    p_lock = sub.add_parser("lock-policy", help="Lock live router policy and thresholds before GPU run.")
    p_lock.add_argument("--offline-analysis", type=Path, required=True)
    p_lock.add_argument("--phase1-policy", type=Path, required=True)
    p_lock.add_argument("--audit", type=Path, required=True)
    p_lock.add_argument("--manifest", type=Path, required=True)
    p_lock.add_argument("--out", type=Path, required=True)
    p_lock.set_defaults(handler=_cli_lock_policy)

    p_seal = sub.add_parser("seal", help="Verify Williams balance & pre-seal parity, then seal predictions.")
    p_seal.add_argument("--physics-predictions", type=Path, required=True)
    p_seal.add_argument("--energy-predictions", type=Path, required=True)
    p_seal.add_argument("--policy", type=Path, required=True)
    p_seal.add_argument("--manifest", type=Path, required=True)
    p_seal.add_argument("--out-seal", type=Path, required=True)
    p_seal.add_argument("--max-gap-diff-abort", type=float, default=1e-3)
    p_seal.add_argument("--max-routing-mismatch-rate-abort", type=float, default=0.01)
    p_seal.set_defaults(handler=_cli_seal)

    p_open = sub.add_parser("open", help="Verify committed seal, download qrels once, and write create-once results.")
    p_open.add_argument("--physics-predictions", type=Path, required=True)
    p_open.add_argument("--energy-predictions", type=Path, required=True)
    p_open.add_argument("--seal", type=Path, required=True)
    p_open.add_argument("--policy", type=Path, required=True)
    p_open.add_argument("--manifest", type=Path, required=True)
    p_open.add_argument("--qrels-cache-dir", type=Path, required=True)
    p_open.add_argument("--hf-audit-dir", type=Path, default=None)
    p_open.add_argument("--repo-root", type=Path, default=None)
    p_open.add_argument(
        "--require-committed-seal",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    p_open.add_argument("--draws", type=int, default=DEFAULT_BOOTSTRAP_DRAWS)
    p_open.add_argument("--mc-draws", type=int, default=DEFAULT_MC_RANDOM_DRAWS)
    p_open.add_argument("--seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    p_open.add_argument("--out", type=Path, required=True)
    p_open.set_defaults(handler=_cli_open)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `analyze-offline`, `lock-policy`, `seal`, and `open`."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
