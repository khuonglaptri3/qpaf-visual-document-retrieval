"""Sealed evaluation engine, historical replay parity, and document-clustered bootstrap."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from numbers import Real
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ablation_math import (
    _validate_lambda,
    ordered_positions,
    resolve_cache,
    score_full_pool,
    score_in_shortlist,
    shortlist_overlap_stats,
    top_k_pages,
    union_shortlists,
)
from split_vidoseek import EXPECTED_OCR_SHA256, compute_sha256, verify_sha256

DEFAULT_TOP_K = 20
DEFAULT_CHANNEL_DEPTH = 200
DEFAULT_BOOTSTRAP_DRAWS = 10_000
DEFAULT_BOOTSTRAP_SEED = 20261209
DEFAULT_NDCG_TOL = -0.005
DEFAULT_HIT1_TOL = -0.01
TIE_TOL = 1e-12

HELDOUT_ROWS = ("static", "qarf", "qpaf", "f7_static_qwen4b", "f9_qpaf_qwen4b")
EXPECTED_EC12_PAIRS_SHA256 = (
    "4bdaf2de17bcc38b06e0f17ddcf4c8b3b3a94c68e09a60c8f307e00a1afe1f6c"
)

QWEN_MODEL_ID = "Qwen/Qwen3-Reranker-4B"
QWEN_REVISION = "22e683669bc0f0bd69640a1354a6d0aebcfeede5"
QWEN_MAX_LENGTH = 1024
QWEN_INSTRUCTION = "Given a question, retrieve the document page that contains the answer"
QWEN_SYSTEM_PROMPT = (
    '<|im_start|>system\nJudge whether the Document meets the requirements based on '
    'the Query and the Instruct provided. Note that the answer can only be "yes" or '
    '"no".<|im_end|>\n<|im_start|>user\n'
)
QWEN_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
QWEN_PROMPT_TEMPLATE = (
    f"{QWEN_SYSTEM_PROMPT}<Instruct>: {QWEN_INSTRUCTION}\n"
    "<Query>: {query}\n<Document>: {document}"
    f"{QWEN_SUFFIX}"
)
DEFAULT_PROMPT_SHA256 = hashlib.sha256(
    QWEN_PROMPT_TEMPLATE.encode("utf-8")
).hexdigest()
DEFAULT_CACHE_META = {
    "model": QWEN_MODEL_ID,
    "revision": QWEN_REVISION,
    "prompt_sha256": DEFAULT_PROMPT_SHA256,
    "max_length": QWEN_MAX_LENGTH,
}

RATE_METRICS = ("ndcg10", "recall1", "recall3", "recall20", "hit1", "hit3", "hit20")
ALL_SCORE_METRICS = (*RATE_METRICS, "relevant_in_top20")
BOOTSTRAP_METRICS = ("ndcg10", "hit1", "recall1", "hit3", "recall3")
SHORTLIST_BOOTSTRAP_METRICS = (*BOOTSTRAP_METRICS, "recall20", "hit20")


def _sha256_bytes(data: bytes) -> str:
    """Return lowercase hexadecimal SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def _canonical_json_bytes(payload: Any, *, sort_keys: bool = True) -> bytes:
    """Serialize payload as canonical UTF-8 JSON rejecting NaN/Inf."""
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


def _write_json_new(path: Path, payload: Any, *, sort_keys: bool = True) -> bytes:
    """Write JSON create-once (`xb`); raises FileExistsError if destination exists."""
    target = Path(path)
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = _canonical_json_bytes(payload, sort_keys=sort_keys)
    with target.open("xb") as handle:
        handle.write(raw)
    return raw


def _write_json_overwrite(path: Path, payload: Any, *, sort_keys: bool = True) -> str:
    """Write canonical JSON and return its SHA-256 digest."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = _canonical_json_bytes(payload, sort_keys=sort_keys)
    target.write_bytes(raw)
    return _sha256_bytes(raw)


def _validate_finite_real(value: Any, name: str) -> float:
    """Validate that `value` is a finite real number (excluding bool)."""
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _positive_qrels(qrels_q: dict[str, int]) -> dict[str, float]:
    """Validate query judgments and extract positive relevance entries."""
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


def score_ranking(
    ranked_pages: Sequence[str],
    qrels_q: dict[str, int],
    *,
    graded: bool,
) -> dict[str, float]:
    """Score a ranked page list against page qrels using binary or linear-gain ViDoRe metrics."""
    ranked = list(ranked_pages)
    if len(set(ranked)) != len(ranked):
        raise ValueError("ranked_pages must not contain duplicate page IDs")

    positives = _positive_qrels(qrels_q)
    relevant_total = len(positives)
    if relevant_total == 0:
        return {
            "ndcg10": 0.0,
            "recall1": 0.0,
            "recall3": 0.0,
            "recall20": 0.0,
            "hit1": 0.0,
            "hit3": 0.0,
            "hit20": 0.0,
            "relevant_in_top20": 0,
            "has_positive": False,
        }

    if graded:
        gains = [positives.get(p, 0.0) for p in ranked[:20]]
        ideal_gains = sorted(positives.values(), reverse=True)[:10]
    else:
        gains = [1.0 if p in positives else 0.0 for p in ranked[:20]]
        ideal_gains = [1.0] * min(10, relevant_total)

    dcg10 = sum(g / math.log2(i + 2) for i, g in enumerate(gains[:10]))
    ideal_dcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal_gains))
    ndcg10 = float(dcg10 / ideal_dcg) if ideal_dcg > 0.0 else 0.0

    pos_flags = [1 if p in positives else 0 for p in ranked[:20]]
    hits_1 = sum(pos_flags[:1])
    hits_3 = sum(pos_flags[:3])
    hits_20 = sum(pos_flags[:20])

    return {
        "ndcg10": ndcg10,
        "recall1": float(hits_1 / relevant_total),
        "recall3": float(hits_3 / relevant_total),
        "recall20": float(hits_20 / relevant_total),
        "hit1": 1.0 if hits_1 > 0 else 0.0,
        "hit3": 1.0 if hits_3 > 0 else 0.0,
        "hit20": 1.0 if hits_20 > 0 else 0.0,
        "relevant_in_top20": int(hits_20),
        "has_positive": True,
    }


class _UnionFind:
    """Deterministic disjoint-set over `(kind, key)` tuples with lexicographic root choice."""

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


def connected_doc_clusters(
    query_ids: Sequence[str],
    qrels: dict[str, dict[str, int]],
    page_to_doc: dict[str, str],
    fallback_doc_by_query: dict[str, str] | None = None,
) -> dict[str, str]:
    """Group queries into connected-component clusters over `(query_id, doc_id)` positive edges."""
    qids = list(query_ids)
    if len(set(qids)) != len(qids):
        raise ValueError("query_ids must not contain duplicates")
    if not qids:
        return {}

    uf = _UnionFind()
    for qid in sorted(qids):
        q_node = ("q", qid)
        positives = _positive_qrels(qrels.get(qid, {}))
        if positives:
            for pid in sorted(positives):
                if pid not in page_to_doc:
                    raise ValueError(
                        f"Missing page_to_doc mapping for positive page {pid!r} of query {qid!r}"
                    )
                uf.union(q_node, ("doc", str(page_to_doc[pid])))
        else:
            if fallback_doc_by_query and qid in fallback_doc_by_query and fallback_doc_by_query[qid]:
                fallback_doc = str(fallback_doc_by_query[qid])
            else:
                fallback_doc = f"__unmapped__:{qid}"
            uf.union(q_node, ("doc", fallback_doc))

    cluster_of_q: dict[str, str] = {}
    for qid in qids:
        root = uf.find(("q", qid))
        cluster_of_q[qid] = f"{root[0]}:{root[1]}"
    return cluster_of_q


def clustered_paired_bootstrap(
    a_by_q: dict[str, float],
    b_by_q: dict[str, float],
    cluster_of_q: dict[str, str],
    *,
    draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Paired cluster bootstrap computing query-weighted cluster mean of `a - b`."""
    if not a_by_q or set(a_by_q.keys()) != set(b_by_q.keys()):
        raise ValueError("a_by_q and b_by_q must be non-empty with identical query keys")
    if isinstance(draws, bool) or not isinstance(draws, int) or draws < 1:
        raise ValueError(f"draws must be a positive integer, got {draws!r}")

    qids = sorted(a_by_q.keys())
    diffs = np.empty(len(qids), dtype=np.float64)
    cluster_sums_map: dict[str, float] = defaultdict(float)
    cluster_counts_map: dict[str, int] = defaultdict(int)

    for idx, qid in enumerate(qids):
        if qid not in cluster_of_q:
            raise ValueError(f"Missing cluster assignment for query {qid!r}")
        a_val = _validate_finite_real(a_by_q[qid], f"a_by_q[{qid!r}]")
        b_val = _validate_finite_real(b_by_q[qid], f"b_by_q[{qid!r}]")
        diff = a_val - b_val
        diffs[idx] = diff
        cid = str(cluster_of_q[qid])
        cluster_sums_map[cid] += diff
        cluster_counts_map[cid] += 1

    cluster_ids = sorted(cluster_sums_map.keys())
    cluster_sums = np.array(
        [cluster_sums_map[cid] for cid in cluster_ids], dtype=np.float64
    )
    cluster_counts = np.array(
        [cluster_counts_map[cid] for cid in cluster_ids], dtype=np.float64
    )
    num_clusters = len(cluster_ids)

    rng = np.random.default_rng(seed)
    chunk_size = max(1, min(draws, 20_000_000 // max(1, num_clusters)))
    boot_means = np.empty(draws, dtype=np.float64)
    pos = 0
    while pos < draws:
        cur = min(chunk_size, draws - pos)
        idx_mat = rng.integers(0, num_clusters, size=(cur, num_clusters))
        sums = cluster_sums[idx_mat].sum(axis=1)
        counts = cluster_counts[idx_mat].sum(axis=1)
        boot_means[pos : pos + cur] = sums / counts
        pos += cur

    low, high = np.percentile(boot_means, [2.5, 97.5])
    return {
        "delta": float(diffs.mean()),
        "ci95": [float(low), float(high)],
        "wins": int((diffs > TIE_TOL).sum()),
        "ties": int((np.abs(diffs) <= TIE_TOL).sum()),
        "losses": int((diffs < -TIE_TOL).sum()),
        "queries": len(qids),
        "clusters": num_clusters,
    }


def evaluate_primary_non_inferiority(
    ndcg_boot: dict,
    hit1_boot: dict,
    *,
    ndcg_tol: float = DEFAULT_NDCG_TOL,
    hit1_tol: float = DEFAULT_HIT1_TOL,
) -> dict[str, Any]:
    """Evaluate strict two-bound non-inferiority (`ci95_lower > tol`) on nDCG@10 and Hit@1."""
    if "ci95" not in ndcg_boot or len(ndcg_boot["ci95"]) != 2:
        raise ValueError("ndcg_boot must contain a 2-element ci95 interval")
    if "ci95" not in hit1_boot or len(hit1_boot["ci95"]) != 2:
        raise ValueError("hit1_boot must contain a 2-element ci95 interval")

    ndcg_low = _validate_finite_real(ndcg_boot["ci95"][0], "ndcg10_ci95_lower")
    hit1_low = _validate_finite_real(hit1_boot["ci95"][0], "hit1_ci95_lower")
    ndcg_tol_f = _validate_finite_real(ndcg_tol, "ndcg_tol")
    hit1_tol_f = _validate_finite_real(hit1_tol, "hit1_tol")

    ndcg_pass = bool(ndcg_low > ndcg_tol_f)
    hit1_pass = bool(hit1_low > hit1_tol_f)
    return {
        "passed": bool(ndcg_pass and hit1_pass),
        "ndcg10_pass": ndcg_pass,
        "hit1_pass": hit1_pass,
        "ndcg10_ci95_lower": ndcg_low,
        "hit1_ci95_lower": hit1_low,
        "ndcg_tol": ndcg_tol_f,
        "hit1_tol": hit1_tol_f,
    }


def select_symmetric_lambda(
    val_static_ndcg: dict[float, float],
    val_qpaf_ndcg: dict[float, float],
) -> float:
    """Select lambda maximizing `0.5 * (static + qpaf)` on validation; ties pick smaller lambda."""
    if not val_static_ndcg or not val_qpaf_ndcg:
        raise ValueError("Validation nDCG maps must be non-empty")

    static_norm = {_validate_lambda(k): _validate_finite_real(v, f"static[{k!r}]") for k, v in val_static_ndcg.items()}
    qpaf_norm = {_validate_lambda(k): _validate_finite_real(v, f"qpaf[{k!r}]") for k, v in val_qpaf_ndcg.items()}
    if set(static_norm.keys()) != set(qpaf_norm.keys()):
        raise ValueError("Lambda grids for static and qpaf must match exactly")

    lambdas = sorted(static_norm.keys())
    best_lam = max(
        lambdas,
        key=lambda lam: (0.5 * (static_norm[lam] + qpaf_norm[lam]), -lam),
    )
    return float(best_lam)


def _canonical_arm_order(gate_scores: dict[str, dict[str, dict[str, float]]]) -> list[str]:
    """Order gate arm names deterministically while requiring `static` and `qpaf_sa`."""
    if "static" not in gate_scores or "qpaf_sa" not in gate_scores:
        raise ValueError("gate_scores must include both 'static' and 'qpaf_sa'")
    ordered = ["static", "qpaf_sa"]
    if "qpaf_v1" in gate_scores:
        ordered.append("qpaf_v1")
    for arm in sorted(gate_scores.keys()):
        if arm not in ordered:
            ordered.append(arm)
    return ordered


def _normalized_extra_lambdas(extra_lambdas: Sequence[float]) -> list[float]:
    """Validate and deduplicate extra lambda values preserving order."""
    out: list[float] = []
    seen: set[float] = set()
    for raw in extra_lambdas:
        lam = _validate_lambda(raw)
        if lam not in seen:
            seen.add(lam)
            out.append(lam)
    return out


def build_ablation_predictions(
    dataset_pack: dict,
    gate_scores: dict[str, dict[str, dict[str, float]]],
    qwen_scores: dict[tuple[str, str], float],
    *,
    shared_lambda: float,
    extra_lambdas: Sequence[float] = (),
) -> dict:
    """Build deterministic top-20 ranked lists for Table A (within-S), Table B, and Table C (F9)."""
    dataset = str(dataset_pack.get("dataset", "")).strip()
    if not dataset:
        raise ValueError("dataset_pack must include a non-empty 'dataset' string")

    query_ids = list(dataset_pack.get("query_ids", []))
    if not query_ids or len(set(query_ids)) != len(query_ids):
        raise ValueError("dataset_pack['query_ids'] must be non-empty with unique query IDs")

    page_ids_by_query = dataset_pack.get("page_ids_by_query")
    if not isinstance(page_ids_by_query, dict):
        raise ValueError("dataset_pack['page_ids_by_query'] must be a dict")

    top_k = int(dataset_pack.get("top_k", DEFAULT_TOP_K))
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")

    shared_lam = _validate_lambda(shared_lambda)
    extras = _normalized_extra_lambdas(extra_lambdas)
    arms = _canonical_arm_order(gate_scores)
    table_a_sources = ("static", "qpaf_sa")

    # Pre-validate per-query page lists, compute each gate's own top-k shortlist, and check Qwen coverage.
    shortlists: dict[str, dict[str, list[str]]] = {arm: {} for arm in arms}
    base_arrays: dict[str, dict[str, np.ndarray]] = {arm: {} for arm in arms}
    qwen_by_q: dict[str, dict[str, float]] = {}

    for qid in query_ids:
        if qid not in page_ids_by_query:
            raise ValueError(f"Missing page_ids_by_query entry for {qid!r}")
        pages = list(page_ids_by_query[qid])
        if not pages or len(set(pages)) != len(pages):
            raise ValueError(f"Query {qid!r} must have non-empty unique candidate page IDs")

        for arm in arms:
            arm_q_map = gate_scores[arm].get(qid)
            if not isinstance(arm_q_map, dict):
                raise ValueError(f"Missing gate_scores[{arm!r}][{qid!r}]")
            arr = np.empty(len(pages), dtype=np.float64)
            for idx, pid in enumerate(pages):
                if pid not in arm_q_map:
                    raise ValueError(f"Missing score for ({arm}, {qid}, {pid})")
                arr[idx] = _validate_finite_real(arm_q_map[pid], f"gate[{arm}][{qid}][{pid}]")
            base_arrays[arm][qid] = arr
            shortlists[arm][qid] = top_k_pages(pages, arr, k=top_k)

        union_pages = union_shortlists({arm: shortlists[arm][qid] for arm in arms})
        q_rerank: dict[str, float] = {}
        for pid in union_pages:
            pair = (qid, pid)
            if pair not in qwen_scores:
                raise ValueError(f"Missing Qwen4B score for union pair {pair!r}")
            q_rerank[pid] = _validate_finite_real(qwen_scores[pair], f"qwen[{pair!r}]")
        qwen_by_q[qid] = q_rerank

    # Table A: strictly within S (score_in_shortlist), for S=static and S=qpaf_sa.
    table_a: dict[str, dict[str, dict[str, list[str]]]] = {}
    for src in table_a_sources:
        src_arms: dict[str, dict[str, list[str]]] = {}
        for base in arms:
            src_arms[f"{base}|S"] = {}
            src_arms[f"{base}+qwen4b|S"] = {}
            for ex_lam in extras:
                src_arms[f"{base}+qwen4b@lam{ex_lam:.1f}|S"] = {}

        for qid in query_ids:
            s_pages = shortlists[src][qid]
            rerank_s = {p: qwen_by_q[qid][p] for p in s_pages}
            for base in arms:
                base_map = gate_scores[base][qid]
                src_arms[f"{base}|S"][qid] = [
                    p for p, _ in score_in_shortlist(s_pages, base_map, None, lam=0.0)
                ]
                src_arms[f"{base}+qwen4b|S"][qid] = [
                    p
                    for p, _ in score_in_shortlist(
                        s_pages, base_map, rerank_s, lam=shared_lam
                    )
                ]
                for ex_lam in extras:
                    src_arms[f"{base}+qwen4b@lam{ex_lam:.1f}|S"][qid] = [
                        p
                        for p, _ in score_in_shortlist(
                            s_pages, base_map, rerank_s, lam=ex_lam
                        )
                    ]
        table_a[src] = src_arms

    # Table B: shortlist isolation (shortlist_pages, overlap vs static, pure_qwen, fixed_static_prior).
    table_b: dict[str, dict[str, Any]] = {}
    for src in arms:
        pure_qwen: dict[str, list[str]] = {}
        fixed_static_prior: dict[str, list[str]] = {}
        shortlist_pages_map: dict[str, list[str]] = {}
        overlap_map: dict[str, dict[str, float]] = {}

        for qid in query_ids:
            s_pages = shortlists[src][qid]
            rerank_s = {p: qwen_by_q[qid][p] for p in s_pages}
            static_base = gate_scores["static"][qid]
            shortlist_pages_map[qid] = list(s_pages)
            overlap_map[qid] = shortlist_overlap_stats(s_pages, shortlists["static"][qid])
            pure_qwen[qid] = [
                p for p, _ in score_in_shortlist(s_pages, static_base, rerank_s, lam=1.0)
            ]
            fixed_static_prior[qid] = [
                p
                for p, _ in score_in_shortlist(
                    s_pages, static_base, rerank_s, lam=shared_lam
                )
            ]

        overlap_keys = ("jaccard", "shared_count", "only_a_count", "only_b_count", "diff_count")
        overlap_mean = {
            k: float(np.mean([overlap_map[q][k] for q in query_ids])) for k in overlap_keys
        }
        table_b[src] = {
            "pure_qwen": pure_qwen,
            "fixed_static_prior": fixed_static_prior,
            "shortlist_pages": shortlist_pages_map,
            "overlap": overlap_map,
            "overlap_mean": overlap_mean,
        }

    # Table C: natural full-pool F9 pipelines using score_full_pool with each gate's own top-k.
    table_c: dict[str, dict[str, list[str]]] = {}
    for arm in arms:
        table_c[arm] = {}
        table_c[f"{arm}+qwen4b"] = {}
        for ex_lam in extras:
            table_c[f"{arm}+qwen4b@lam{ex_lam:.1f}"] = {}

    for qid in query_ids:
        pages = list(page_ids_by_query[qid])
        for arm in arms:
            base_arr = base_arrays[arm][qid]
            own_s = shortlists[arm][qid]
            rerank_own = {p: qwen_by_q[qid][p] for p in own_s}

            scores_base = score_full_pool(pages, base_arr, None, lam=0.0, k=top_k)
            table_c[arm][qid] = top_k_pages(pages, scores_base, k=top_k)

            scores_qwen = score_full_pool(
                pages, base_arr, rerank_own, lam=shared_lam, k=top_k
            )
            table_c[f"{arm}+qwen4b"][qid] = top_k_pages(pages, scores_qwen, k=top_k)

            for ex_lam in extras:
                scores_ex = score_full_pool(
                    pages, base_arr, rerank_own, lam=ex_lam, k=top_k
                )
                table_c[f"{arm}+qwen4b@lam{ex_lam:.1f}"][qid] = top_k_pages(
                    pages, scores_ex, k=top_k
                )

    return {
        "schema_version": "1.0",
        "dataset": dataset,
        "top_k": top_k,
        "shared_lambda": shared_lam,
        "extra_lambdas": extras,
        "arms": arms,
        "query_ids": query_ids,
        "table_a": table_a,
        "table_b": table_b,
        "table_c": table_c,
    }


def _assert_no_qrels_in_predictions(predictions: dict) -> None:
    """Guard Label Trust Zone 4: sealed predictions must never embed qrels."""
    if "qrels" in predictions:
        raise ValueError("Predictions payload must not contain 'qrels'")
    for key in ("dataset", "query_ids", "table_a", "table_b", "table_c"):
        if key not in predictions:
            raise ValueError(f"Predictions payload missing required key {key!r}")


def seal_predictions(
    predictions: dict,
    policy_path: Path,
    out_pred: Path,
    out_seal: Path,
) -> dict:
    """Write canonical sorted predictions JSON and SHA-256 seal create-once with zero qrels."""
    _assert_no_qrels_in_predictions(predictions)
    policy_file = Path(policy_path)
    if not policy_file.is_file():
        raise FileNotFoundError(f"Missing frozen policy file: {policy_file}")
    pred_dest = Path(out_pred)
    seal_dest = Path(out_seal)
    if pred_dest.exists():
        raise FileExistsError(f"Refusing to overwrite existing predictions: {pred_dest}")
    if seal_dest.exists():
        raise FileExistsError(f"Refusing to overwrite existing seal: {seal_dest}")

    pred_bytes = _write_json_new(pred_dest, predictions, sort_keys=True)
    policy_sha = compute_sha256(policy_file)
    seal = {
        "schema_version": "1.0",
        "dataset": str(predictions["dataset"]),
        "predictions_file": pred_dest.name,
        "predictions_sha256": _sha256_bytes(pred_bytes),
        "predictions_size_bytes": len(pred_bytes),
        "policy_file": policy_file.name,
        "policy_sha256": policy_sha,
        "query_count": len(predictions["query_ids"]),
        "qrels_read": False,
        "sealed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    _write_json_new(seal_dest, seal, sort_keys=True)
    return seal


def _score_arms_map(
    arms_ranked: dict[str, dict[str, list[str]]],
    query_ids: Sequence[str],
    qrels: dict[str, dict[str, int]],
    *,
    graded: bool,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, dict[str, Any]]]]:
    """Score `{arm: {qid: ranked_pages}}` uniformly into `(mean_by_arm, per_query_by_arm)`."""
    mean_by_arm: dict[str, dict[str, float]] = {}
    per_query_by_arm: dict[str, dict[str, dict[str, Any]]] = {}
    expected_qset = set(query_ids)

    for arm, by_q in arms_ranked.items():
        if set(by_q.keys()) != expected_qset:
            raise ValueError(
                f"Arm {arm!r} query coverage mismatch: expected {len(expected_qset)}, got {len(by_q)}"
            )
        per_q = {
            qid: score_ranking(by_q[qid], qrels.get(qid, {}), graded=graded)
            for qid in query_ids
        }
        per_query_by_arm[arm] = per_q
        mean_by_arm[arm] = {
            metric: float(np.mean([per_q[qid][metric] for qid in query_ids]))
            for metric in ALL_SCORE_METRICS
        }
    return mean_by_arm, per_query_by_arm


def _compute_contrasts(
    per_query_by_arm: dict[str, dict[str, dict[str, Any]]],
    contrast_specs: Sequence[tuple[str, str, str]],
    cluster_of_q: dict[str, str],
    metrics: Sequence[str],
    *,
    draws: int,
    seed: int,
) -> dict[str, dict[str, Any]]:
    """Compute clustered paired bootstrap summaries for each `(label, left_arm, right_arm)`."""
    out: dict[str, dict[str, Any]] = {}
    for label, left_arm, right_arm in contrast_specs:
        if left_arm not in per_query_by_arm or right_arm not in per_query_by_arm:
            continue
        left_pq = per_query_by_arm[left_arm]
        right_pq = per_query_by_arm[right_arm]
        out[label] = {
            metric: clustered_paired_bootstrap(
                {q: float(left_pq[q][metric]) for q in left_pq},
                {q: float(right_pq[q][metric]) for q in right_pq},
                cluster_of_q,
                draws=draws,
                seed=seed,
            )
            for metric in metrics
        }
    return out


def _contrast_specs_for_arms(
    available_arms: set[str],
    *,
    suffix: str = "",
    extra_lambdas: Sequence[float] = (),
) -> list[tuple[str, str, str]]:
    """Generate canonical contrast tuples for Table A (`suffix='|S'`) and Table C (`suffix=''`)."""
    specs: list[tuple[str, str, str]] = [
        ("static+qwen4b - qpaf_sa+qwen4b", f"static+qwen4b{suffix}", f"qpaf_sa+qwen4b{suffix}"),
        ("qpaf_sa+qwen4b - static+qwen4b", f"qpaf_sa+qwen4b{suffix}", f"static+qwen4b{suffix}"),
        ("qpaf_sa+qwen4b - qpaf_sa", f"qpaf_sa+qwen4b{suffix}", f"qpaf_sa{suffix}"),
        ("static+qwen4b - static", f"static+qwen4b{suffix}", f"static{suffix}"),
    ]
    if f"qpaf_v1{suffix}" in available_arms and f"qpaf_v1+qwen4b{suffix}" in available_arms:
        specs.extend(
            [
                ("static+qwen4b - qpaf_v1+qwen4b", f"static+qwen4b{suffix}", f"qpaf_v1+qwen4b{suffix}"),
                ("qpaf_v1+qwen4b - static+qwen4b", f"qpaf_v1+qwen4b{suffix}", f"static+qwen4b{suffix}"),
                ("qpaf_v1+qwen4b - qpaf_v1", f"qpaf_v1+qwen4b{suffix}", f"qpaf_v1{suffix}"),
                ("qpaf_sa+qwen4b - qpaf_v1+qwen4b", f"qpaf_sa+qwen4b{suffix}", f"qpaf_v1+qwen4b{suffix}"),
            ]
        )
    for ex_lam in extra_lambdas:
        tag = f"@lam{ex_lam:.1f}"
        specs.extend(
            [
                (
                    f"static+qwen4b{tag} - qpaf_sa+qwen4b{tag}",
                    f"static+qwen4b{tag}{suffix}",
                    f"qpaf_sa+qwen4b{tag}{suffix}",
                ),
                (
                    f"qpaf_sa+qwen4b{tag} - static+qwen4b{tag}",
                    f"qpaf_sa+qwen4b{tag}{suffix}",
                    f"static+qwen4b{tag}{suffix}",
                ),
                (
                    f"qpaf_sa+qwen4b{tag} - qpaf_sa",
                    f"qpaf_sa+qwen4b{tag}{suffix}",
                    f"qpaf_sa{suffix}",
                ),
                (
                    f"static+qwen4b{tag} - static",
                    f"static+qwen4b{tag}{suffix}",
                    f"static{suffix}",
                ),
            ]
        )
    return specs


def open_and_score(
    pred_path: Path,
    seal_path: Path,
    policy_path: Path,
    qrels: dict[str, dict[str, int]],
    page_to_doc: dict[str, str],
    out_result: Path,
    *,
    graded: bool,
    fallback_doc_by_query: dict[str, str] | None = None,
    bootstrap_draws: int = DEFAULT_BOOTSTRAP_DRAWS,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict:
    """Verify SHA-256 seal & policy once, score Tables A/B/C with doc-clustered CIs, write create-once."""
    out_file = Path(out_result)
    if out_file.exists():
        raise FileExistsError(f"Refusing to overwrite existing result file: {out_file}")

    pred_file = Path(pred_path)
    seal_file = Path(seal_path)
    policy_file = Path(policy_path)
    seal = json.loads(seal_file.read_bytes().decode("utf-8"))
    if seal.get("qrels_read") is True:
        raise ValueError("Seal indicates qrels were already read before sealing")

    pred_bytes = pred_file.read_bytes()
    pred_sha = _sha256_bytes(pred_bytes)
    policy_sha = compute_sha256(policy_file)
    if seal.get("predictions_sha256") != pred_sha:
        raise ValueError(
            f"Predictions SHA-256 mismatch: seal={seal.get('predictions_sha256')} != actual={pred_sha}"
        )
    if seal.get("policy_sha256") != policy_sha:
        raise ValueError(
            f"Policy SHA-256 mismatch: seal={seal.get('policy_sha256')} != actual={policy_sha}"
        )

    predictions = json.loads(pred_bytes.decode("utf-8"))
    query_ids = list(predictions.get("query_ids", []))
    if not query_ids or len(set(query_ids)) != len(query_ids):
        raise ValueError("Sealed predictions must contain non-empty unique query_ids")
    if qrels and not (set(query_ids) & set(qrels.keys())):
        raise ValueError("qrels has zero query overlap with sealed predictions")

    cluster_of_q = connected_doc_clusters(
        query_ids, qrels, page_to_doc, fallback_doc_by_query=fallback_doc_by_query
    )
    cluster_count = len(set(cluster_of_q.values()))
    extra_lambdas = _normalized_extra_lambdas(predictions.get("extra_lambdas", ()))

    # Score Table A across shortlist sources.
    table_a_out: dict[str, dict[str, Any]] = {}
    for src, src_arms in predictions["table_a"].items():
        mean_a, pq_a = _score_arms_map(src_arms, query_ids, qrels, graded=graded)
        specs_a = _contrast_specs_for_arms(
            set(src_arms.keys()), suffix="|S", extra_lambdas=extra_lambdas
        )
        comp_a = _compute_contrasts(
            pq_a,
            specs_a,
            cluster_of_q,
            BOOTSTRAP_METRICS,
            draws=bootstrap_draws,
            seed=bootstrap_seed,
        )
        table_a_out[src] = {
            "mean": mean_a,
            "per_query": pq_a,
            "comparisons": comp_a,
        }

    # Score Table B: shortlist candidate recall/hit, pure_qwen, fixed_static_prior, and overlap.
    table_b_by_src: dict[str, dict[str, Any]] = {}
    pure_qwen_pq: dict[str, dict[str, dict[str, Any]]] = {}
    fixed_prior_pq: dict[str, dict[str, dict[str, Any]]] = {}
    shortlist_pq: dict[str, dict[str, dict[str, Any]]] = {}

    for src, entry in predictions["table_b"].items():
        mean_b, pq_b = _score_arms_map(
            {
                "shortlist": entry["shortlist_pages"],
                "pure_qwen": entry["pure_qwen"],
                "fixed_static_prior": entry["fixed_static_prior"],
            },
            query_ids,
            qrels,
            graded=graded,
        )
        shortlist_pq[src] = pq_b["shortlist"]
        pure_qwen_pq[src] = pq_b["pure_qwen"]
        fixed_prior_pq[src] = pq_b["fixed_static_prior"]
        table_b_by_src[src] = {
            "shortlist": {"mean": mean_b["shortlist"], "per_query": pq_b["shortlist"]},
            "pure_qwen": {"mean": mean_b["pure_qwen"], "per_query": pq_b["pure_qwen"]},
            "fixed_static_prior": {
                "mean": mean_b["fixed_static_prior"],
                "per_query": pq_b["fixed_static_prior"],
            },
            "overlap": {
                "mean": entry["overlap_mean"],
                "per_query": entry["overlap"],
            },
        }

    shortlist_specs = [("qpaf_sa_shortlist - static_shortlist", "qpaf_sa", "static")]
    if "qpaf_v1" in predictions["table_b"]:
        shortlist_specs.append(("qpaf_v1_shortlist - static_shortlist", "qpaf_v1", "static"))
        shortlist_specs.append(("qpaf_sa_shortlist - qpaf_v1_shortlist", "qpaf_sa", "qpaf_v1"))

    table_b_out = {
        "by_shortlist": table_b_by_src,
        "comparisons": {
            "shortlist": _compute_contrasts(
                shortlist_pq,
                shortlist_specs,
                cluster_of_q,
                ("recall20", "hit20", "relevant_in_top20"),
                draws=bootstrap_draws,
                seed=bootstrap_seed,
            ),
            "pure_qwen": _compute_contrasts(
                pure_qwen_pq,
                shortlist_specs,
                cluster_of_q,
                SHORTLIST_BOOTSTRAP_METRICS,
                draws=bootstrap_draws,
                seed=bootstrap_seed,
            ),
            "fixed_static_prior": _compute_contrasts(
                fixed_prior_pq,
                shortlist_specs,
                cluster_of_q,
                SHORTLIST_BOOTSTRAP_METRICS,
                draws=bootstrap_draws,
                seed=bootstrap_seed,
            ),
        },
    }

    # Score Table C (natural full-pool F9 pipelines).
    mean_c, pq_c = _score_arms_map(
        predictions["table_c"], query_ids, qrels, graded=graded
    )
    specs_c = _contrast_specs_for_arms(
        set(predictions["table_c"].keys()), suffix="", extra_lambdas=extra_lambdas
    )
    comp_c = _compute_contrasts(
        pq_c,
        specs_c,
        cluster_of_q,
        BOOTSTRAP_METRICS,
        draws=bootstrap_draws,
        seed=bootstrap_seed,
    )
    table_c_out = {
        "mean": mean_c,
        "per_query": pq_c,
        "comparisons": comp_c,
    }

    primary_comp = table_a_out["static"]["comparisons"]["static+qwen4b - qpaf_sa+qwen4b"]
    primary_ni = evaluate_primary_non_inferiority(
        primary_comp["ndcg10"], primary_comp["hit1"]
    )

    queries_with_pos = int(
        sum(1 for qid in query_ids if _positive_qrels(qrels.get(qid, {})))
    )
    qrels_canonical = _canonical_json_bytes(
        {qid: qrels.get(qid, {}) for qid in sorted(query_ids)}, sort_keys=True
    )

    result = {
        "schema_version": "1.0",
        "dataset": predictions["dataset"],
        "graded": bool(graded),
        "queries": len(query_ids),
        "queries_with_positive": queries_with_pos,
        "queries_without_positive": len(query_ids) - queries_with_pos,
        "clusters": cluster_count,
        "cluster_of_query": cluster_of_q,
        "bootstrap_draws": int(bootstrap_draws),
        "bootstrap_seed": int(bootstrap_seed),
        "shared_lambda": predictions.get("shared_lambda"),
        "extra_lambdas": extra_lambdas,
        "predictions_sha256": pred_sha,
        "policy_sha256": policy_sha,
        "qrels_sha256": _sha256_bytes(qrels_canonical),
        "seal": seal,
        "opened_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "primary_non_inferiority": primary_ni,
        "table_a": table_a_out,
        "table_b": table_b_out,
        "table_c": table_c_out,
    }
    _write_json_new(out_file, result, sort_keys=True)
    return result


def replay_vidoseek_heldout(predictions_gz: Path, qrels_path: Path) -> dict:
    """Replay committed F7/F9 TEST-172 `test_predictions.csv.gz` against `qrels_test_sealed.json`."""
    pred_path = Path(predictions_gz)
    qrels_file = Path(qrels_path)
    qrels = json.loads(qrels_file.read_text(encoding="utf-8"))

    pages_by_q: dict[str, list[str]] = defaultdict(list)
    seen_pairs: dict[str, set[str]] = defaultdict(set)
    scores_by_row: dict[str, dict[str, list[float]]] = {
        row_name: defaultdict(list) for row_name in HELDOUT_ROWS
    }

    expected_header = ["query_id", "page_id", *HELDOUT_ROWS]
    with gzip.open(pred_path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != expected_header:
            raise ValueError(
                f"Unexpected prediction CSV header: {reader.fieldnames!r} != {expected_header!r}"
            )
        for record in reader:
            qid = record["query_id"]
            pid = record["page_id"]
            if pid in seen_pairs[qid]:
                raise ValueError(f"Duplicate page {pid!r} for query {qid!r} in {pred_path}")
            seen_pairs[qid].add(pid)
            pages_by_q[qid].append(pid)
            for row_name in HELDOUT_ROWS:
                val = float(record[row_name])
                if not math.isfinite(val):
                    raise ValueError(
                        f"Non-finite score {val!r} for ({qid}, {pid}, {row_name})"
                    )
                scores_by_row[row_name][qid].append(val)

    if set(pages_by_q.keys()) != set(qrels.keys()):
        raise ValueError(
            f"Query ID mismatch: predictions={len(pages_by_q)}, qrels={len(qrels)}"
        )

    query_ids = sorted(qrels.keys())
    per_query: dict[str, dict[str, dict[str, float]]] = {
        row_name: {} for row_name in HELDOUT_ROWS
    }
    mean: dict[str, dict[str, float]] = {}

    for row_name in HELDOUT_ROWS:
        for qid in query_ids:
            pages = pages_by_q[qid]
            scores_arr = np.array(scores_by_row[row_name][qid], dtype=np.float64)
            order = ordered_positions(pages, scores_arr)
            ranked = [pages[int(i)] for i in order]
            per_query[row_name][qid] = score_ranking(ranked, qrels[qid], graded=False)
        mean[row_name] = {
            metric: float(
                np.mean([per_query[row_name][qid][metric] for qid in query_ids])
            )
            for metric in RATE_METRICS
        }

    return {
        "dataset": "vidoseek",
        "split": "test_172",
        "queries": len(query_ids),
        "rows": list(HELDOUT_ROWS),
        "mean": mean,
        "per_query": per_query,
        "predictions_sha256": compute_sha256(pred_path),
        "qrels_sha256": compute_sha256(qrels_file),
    }


def load_ec12_qwen_cache(
    ec12_scores_json: Path,
    test_predictions_gz: Path,
    test_ids_path: Path,
    ocr_path: Path,
    queries_path: Path,
    meta: dict,
) -> dict[str, float]:
    """Reconstruct exact 3,440 `ec12` pairs matching `prepare.py`, verify SHAs, return cache map."""
    verify_sha256(Path(ocr_path), EXPECTED_OCR_SHA256)
    ids = Path(test_ids_path).read_text(encoding="utf-8").split()
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError("test_ids_path must contain non-empty unique query IDs")

    query_text = json.loads(Path(queries_path).read_text(encoding="utf-8"))
    ocr_records = json.loads(Path(ocr_path).read_text(encoding="utf-8"))
    ocr = {entry["page_id"]: entry["text"] for entry in ocr_records}

    data: dict[str, list[dict[str, str]]] = defaultdict(list)
    with gzip.open(Path(test_predictions_gz), "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            data[row["query_id"]].append(row)

    pack = {
        "dataset": "vidoseek",
        "partition": "test",
        "synthetic": False,
        "top_k": 20,
        "queries": {qid: query_text[qid] for qid in ids},
        "pages": {},
        "pairs": [],
        "base_scores": [],
    }
    for qid in ids:
        candidates = data[qid]
        ranked = sorted(candidates, key=lambda r: -float(r["qpaf"]))[:20]
        if len(ranked) != 20:
            raise ValueError(f"Expected 20 ranked pages for {qid}, got {len(ranked)}")
        f9_top = {r["page_id"] for r in candidates if float(r["f9_qpaf_qwen4b"]) >= 2}
        if f9_top != {r["page_id"] for r in ranked}:
            raise ValueError(f"F9 top-20 shortlist mismatch for {qid}")
        for r in sorted(ranked, key=lambda r: r["page_id"]):
            page_id = r["page_id"]
            if page_id not in ocr:
                raise ValueError(f"Missing OCR text for page {page_id!r}")
            pack["pages"][page_id] = ocr[page_id]
            pack["pairs"].append([qid, page_id])
            pack["base_scores"].append(float(r["qpaf"]))

    pack_bytes = _canonical_json_bytes(pack, sort_keys=False)
    reconstructed_sha = _sha256_bytes(pack_bytes)
    if reconstructed_sha != EXPECTED_EC12_PAIRS_SHA256:
        raise ValueError(
            f"Reconstructed ec12 pairs SHA-256 {reconstructed_sha} != {EXPECTED_EC12_PAIRS_SHA256}"
        )

    ec12_data = json.loads(Path(ec12_scores_json).read_bytes().decode("utf-8"))
    if ec12_data.get("pairs_sha256") != reconstructed_sha:
        raise ValueError(
            f"ec12 scores JSON pairs_sha256 {ec12_data.get('pairs_sha256')} != {reconstructed_sha}"
        )
    scores = ec12_data.get("scores", [])
    if len(scores) != len(pack["pairs"]):
        raise ValueError(
            f"ec12 score count {len(scores)} != reconstructed pairs {len(pack['pairs'])}"
        )

    manifest = ec12_data.get("manifest", {})
    if manifest.get("model") != meta["model"] or manifest.get("revision") != meta["revision"]:
        raise ValueError("ec12 manifest model/revision does not match cache meta")
    if "input_cap" in manifest and int(manifest["input_cap"]) != int(meta["max_length"]):
        raise ValueError("ec12 manifest input_cap does not match cache meta max_length")

    from ablation_math import cache_pair_key

    cache_map: dict[str, float] = {}
    for (qid, pid), raw_score in zip(pack["pairs"], scores, strict=True):
        val = _validate_finite_real(raw_score, f"ec12[{qid}, {pid}]")
        key = cache_pair_key(
            str(meta["model"]),
            str(meta["revision"]),
            str(meta["prompt_sha256"]),
            int(meta["max_length"]),
            query_text[qid],
            pid,
            ocr[pid],
        )
        if key in cache_map and not math.isclose(cache_map[key], val, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"Conflicting duplicate cache key {key}")
        cache_map[key] = val
    return cache_map


def _route_threshold(gaps: Sequence[float], fraction: float = 0.25) -> float:
    """Compute top1-top2 score gap threshold at `fraction` matching `benchmark.py`."""
    ordered = sorted(float(g) for g in gaps)
    idx = int(len(ordered) * fraction)
    if not 0 <= idx < len(ordered):
        raise ValueError("Empty gap list or invalid fraction for router threshold")
    return float(ordered[idx])


def _resolve_qwen_for_shortlists(
    qwen_path: Path,
    union_pairs: list[tuple[str, str]],
    queries: dict[str, str] | None,
    ocr: dict[str, str] | None,
    meta: dict,
) -> dict[tuple[str, str], float]:
    """Resolve Qwen scores covering `union_pairs` from either pair-score JSON or cache-key JSON."""
    payload = json.loads(Path(qwen_path).read_bytes().decode("utf-8"))
    if isinstance(payload, dict) and "pairs" in payload and "scores" in payload:
        direct = {
            (str(pair[0]), str(pair[1])): _validate_finite_real(raw_s, f"qwen[{pair!r}]")
            for pair, raw_s in zip(payload["pairs"], payload["scores"], strict=True)
        }
        missing = [p for p in union_pairs if p not in direct]
        if missing:
            raise ValueError(f"Qwen scores JSON missing {len(missing)} union pairs, e.g. {missing[0]}")
        return direct
    if isinstance(payload, dict):
        cache_map = {str(k): _validate_finite_real(v, f"cache[{k!r}]") for k, v in payload.items()}
        if queries is None or ocr is None:
            raise ValueError("queries and ocr files are required when loading a cache-key Qwen map")
        hits, missing = resolve_cache(union_pairs, queries, ocr, cache_map, meta)
        if missing:
            raise ValueError(
                f"Qwen cache missing {len(missing)} union pairs, e.g. {missing[0]}"
            )
        return hits
    raise ValueError(f"Unsupported Qwen scores payload in {qwen_path}")


def _load_ocr_texts(
    ocr_path: Path, expected_sha256: str | None = None
) -> dict[str, str]:
    """Load `{page_id: text}` from M2.6 list JSON or `{page_id: text}` dict JSON."""
    if expected_sha256 is not None:
        if not expected_sha256.strip():
            raise ValueError("expected_sha256 must be non-empty when provided")
        verify_sha256(ocr_path, expected_sha256)
    payload = json.loads(Path(ocr_path).read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    if isinstance(payload, dict):
        for pid, text in payload.items():
            if not isinstance(pid, str) or not pid.strip() or not isinstance(text, str):
                raise ValueError(f"Invalid OCR dict entry for page_id={pid!r}")
            out[pid] = text
        return out
    if isinstance(payload, list):
        for row in payload:
            if not isinstance(row, dict) or "page_id" not in row or "text" not in row:
                raise ValueError(
                    "Invalid OCR list entry: expected mapping with 'page_id' and 'text'"
                )
            pid, text = row["page_id"], row["text"]
            if not isinstance(pid, str) or not pid.strip() or not isinstance(text, str):
                raise ValueError(f"Invalid OCR list entry for page_id={pid!r}")
            if pid in out:
                raise ValueError(f"Duplicate page_id {pid!r} in OCR list")
            out[pid] = text
        return out
    raise ValueError(f"Unsupported OCR JSON schema in {ocr_path}: expected dict or list")


def _cli_replay_historical(args: argparse.Namespace) -> int:
    replayed = replay_vidoseek_heldout(args.predictions, args.qrels)
    summary: dict[str, Any] = {
        "queries": replayed["queries"],
        "mean": replayed["mean"],
        "predictions_sha256": replayed["predictions_sha256"],
        "qrels_sha256": replayed["qrels_sha256"],
    }
    if args.expected_result is not None:
        expected = json.loads(args.expected_result.read_text(encoding="utf-8"))
        max_diff = 0.0
        for row in HELDOUT_ROWS:
            for metric in ("ndcg10", "recall1", "recall3"):
                diff = abs(replayed["mean"][row][metric] - expected["mean"][row][metric])
                max_diff = max(max_diff, diff)
                if diff > TIE_TOL:
                    raise ValueError(
                        f"Historical mean replay mismatch on {row}.{metric}: {diff}"
                    )
                for qid, exp_q in expected["per_query"][row].items():
                    qdiff = abs(replayed["per_query"][row][qid][metric] - exp_q[metric])
                    max_diff = max(max_diff, qdiff)
                    if qdiff > TIE_TOL:
                        raise ValueError(
                            f"Historical per-query replay mismatch on {row}.{qid}.{metric}: {qdiff}"
                        )
        summary["parity_max_abs_diff"] = max_diff

    if args.f7_dev is not None and args.f9_dev is not None:
        f7 = json.loads(args.f7_dev.read_text(encoding="utf-8"))
        f9 = json.loads(args.f9_dev.read_text(encoding="utf-8"))
        val_static = {float(l): float(v) for l, v in zip(f7["lambdas"], f7["mean_by_lambda"])}
        val_qpaf = {float(l): float(v) for l, v in zip(f9["lambdas"], f9["mean_by_lambda"]["qpaf"])}
        summary["lambda_transfer"] = select_symmetric_lambda(val_static, val_qpaf)

    if args.out is not None:
        _write_json_overwrite(args.out, {**summary, "per_query": replayed["per_query"]})
    else:
        print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _cli_lock_policy(args: argparse.Namespace) -> int:
    gates_data = json.loads(args.gates_json.read_text(encoding="utf-8"))
    val_qrels = json.loads(args.val_qrels.read_text(encoding="utf-8"))
    f7 = json.loads(args.f7_dev.read_text(encoding="utf-8"))
    f9 = json.loads(args.f9_dev.read_text(encoding="utf-8"))

    f7_grid = {float(l): float(v) for l, v in zip(f7["lambdas"], f7["mean_by_lambda"])}
    f9_grid = {float(l): float(v) for l, v in zip(f9["lambdas"], f9["mean_by_lambda"]["qpaf"])}
    lambda_transfer = select_symmetric_lambda(f7_grid, f9_grid)

    val_scores = gates_data["clean"].get("val_page_scores") or gates_data["clean"]["page_scores"]
    val_qids = sorted(val_qrels.keys())
    for arm in ("static", "qpaf_sa"):
        if not set(val_qids) <= set(val_scores[arm].keys()):
            raise ValueError(f"val_page_scores[{arm!r}] missing val_qrels query IDs")

    union_val_pairs = [
        (qid, pid)
        for qid in val_qids
        for pid in union_shortlists(
            {
                arm: top_k_pages(
                    sorted(val_scores[arm][qid].keys(), key=lambda p: p.encode("utf-8")),
                    np.array(
                        [
                            val_scores[arm][qid][p]
                            for p in sorted(
                                val_scores[arm][qid].keys(), key=lambda p: p.encode("utf-8")
                            )
                        ],
                        dtype=np.float64,
                    ),
                    k=DEFAULT_TOP_K,
                )
                for arm in ("static", "qpaf_sa")
            }
        )
    ]
    if args.expected_ocr_sha256 is not None and args.ocr is None:
        raise ValueError("--expected-ocr-sha256 requires --ocr")
    queries = json.loads(args.queries.read_text(encoding="utf-8")) if args.queries else None
    ocr = (
        _load_ocr_texts(args.ocr, args.expected_ocr_sha256) if args.ocr else None
    )
    qwen_map = _resolve_qwen_for_shortlists(
        args.qwen_cache, union_val_pairs, queries, ocr, DEFAULT_CACHE_META
    )

    lambdas = [round(i * 0.1, 1) for i in range(11)]
    val_curve: dict[str, dict[float, float]] = {"static": {}, "qpaf_sa": {}}
    for arm in ("static", "qpaf_sa"):
        for lam in lambdas:
            ndcgs = []
            for qid in val_qids:
                pages = sorted(val_scores[arm][qid].keys(), key=lambda p: p.encode("utf-8"))
                base_arr = np.array([val_scores[arm][qid][p] for p in pages], dtype=np.float64)
                own_top = top_k_pages(pages, base_arr, k=DEFAULT_TOP_K)
                rerank_map = {p: qwen_map[(qid, p)] for p in own_top}
                full = score_full_pool(pages, base_arr, rerank_map, lam=lam, k=DEFAULT_TOP_K)
                ranked = top_k_pages(pages, full, k=DEFAULT_TOP_K)
                ndcgs.append(score_ranking(ranked, val_qrels[qid], graded=False)["ndcg10"])
            val_curve[arm][lam] = float(np.mean(ndcgs))

    lambda_clean = select_symmetric_lambda(val_curve["static"], val_curve["qpaf_sa"])

    clean_thresholds: dict[str, float] = {}
    for arm, q_map in val_scores.items():
        gaps = []
        for qid in val_qids:
            vals = sorted((float(v) for v in q_map[qid].values()), reverse=True)
            gaps.append(vals[0] - vals[1] if len(vals) >= 2 else 0.0)
        clean_thresholds[arm] = _route_threshold(gaps, 0.25)

    transfer_thresholds: dict[str, float] = {}
    m28_val_scores = gates_data.get("transfer", {}).get("val_page_scores", {})
    for arm, q_map in m28_val_scores.items():
        gaps = []
        for qid in sorted(q_map.keys()):
            vals = sorted((float(v) for v in q_map[qid].values()), reverse=True)
            gaps.append(vals[0] - vals[1] if len(vals) >= 2 else 0.0)
        if gaps:
            transfer_thresholds[arm] = _route_threshold(gaps, 0.25)

    policy = {
        "schema_version": "1.0",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "top_k": DEFAULT_TOP_K,
        "channel_depth": DEFAULT_CHANNEL_DEPTH,
        "bootstrap_draws": DEFAULT_BOOTSTRAP_DRAWS,
        "bootstrap_seed": DEFAULT_BOOTSTRAP_SEED,
        "non_inferiority": {
            "primary_table": "table_a",
            "primary_shortlist": "static",
            "direction": "static+qwen4b - qpaf_sa+qwen4b",
            "ndcg10_tol": DEFAULT_NDCG_TOL,
            "hit1_tol": DEFAULT_HIT1_TOL,
        },
        "lambda_clean": lambda_clean,
        "lambda_transfer": lambda_transfer,
        "val_clean_lambda_curve": {
            "lambdas": lambdas,
            "static": [val_curve["static"][l] for l in lambdas],
            "qpaf_sa": [val_curve["qpaf_sa"][l] for l in lambdas],
            "symmetric_mean": [
                0.5 * (val_curve["static"][l] + val_curve["qpaf_sa"][l]) for l in lambdas
            ],
        },
        "transfer_dev_lambda_curve": {
            "lambdas": f7["lambdas"],
            "f7_static": f7["mean_by_lambda"],
            "f9_qpaf": f9["mean_by_lambda"]["qpaf"],
            "symmetric_mean": [
                0.5 * (float(a) + float(b))
                for a, b in zip(f7["mean_by_lambda"], f9["mean_by_lambda"]["qpaf"])
            ],
        },
        "clean": {
            "anchor": gates_data["clean"]["anchor"],
            "state_dicts": gates_data["clean"]["state_dicts"],
            "router_thresholds_25pct": clean_thresholds,
        },
        "transfer": {
            "anchor": gates_data["transfer"]["anchor"],
            "state_dicts": gates_data["transfer"]["state_dicts"],
            "router_thresholds_25pct": transfer_thresholds,
        },
        "cache_meta": DEFAULT_CACHE_META,
        "inputs_sha256": {
            "gates_json": compute_sha256(args.gates_json),
            "val_qrels": compute_sha256(args.val_qrels),
            "f7_dev": compute_sha256(args.f7_dev),
            "f9_dev": compute_sha256(args.f9_dev),
        },
        "qrels_test_read": False,
    }
    _write_json_overwrite(args.out, policy, sort_keys=True)
    print(
        json.dumps(
            {
                "status": "ok",
                "lambda_clean": lambda_clean,
                "lambda_transfer": lambda_transfer,
                "policy_sha256": compute_sha256(args.out),
            }
        )
    )
    return 0


def _collect_union_pairs_from_gates(
    gates_data: dict,
    *,
    top_k: int = DEFAULT_TOP_K,
) -> list[tuple[str, str]]:
    """Collect deduplicated top-k union `(qid, pid)` pairs across all splits in `gates_data`."""
    pair_set: set[tuple[str, str]] = set()
    sources: list[dict] = []

    def _maybe_add_source(candidate: Any) -> None:
        if (
            isinstance(candidate, dict)
            and "static" in candidate
            and "qpaf_sa" in candidate
            and isinstance(candidate["static"], dict)
        ):
            sources.append(candidate)

    _maybe_add_source(gates_data.get("page_scores"))
    for section_key in ("clean", "transfer"):
        section = gates_data.get(section_key)
        if isinstance(section, dict):
            for val in section.values():
                _maybe_add_source(val)

    for arm_map in sources:
        if not arm_map:
            continue
        arms = _canonical_arm_order(arm_map)
        qids = sorted(arm_map[arms[0]].keys())
        for qid in qids:
            shortlists_q: dict[str, list[str]] = {}
            for arm in arms:
                q_scores = arm_map[arm][qid]
                pages = sorted(q_scores.keys(), key=lambda p: p.encode("utf-8"))
                arr = np.array([q_scores[p] for p in pages], dtype=np.float64)
                shortlists_q[arm] = top_k_pages(pages, arr, k=top_k)
            for pid in union_shortlists(shortlists_q):
                pair_set.add((qid, pid))

    return sorted(pair_set, key=lambda p: (p[0].encode("utf-8"), p[1].encode("utf-8")))


def _cli_build_pairs(args: argparse.Namespace) -> int:
    gates_data = json.loads(args.gates_json.read_text(encoding="utf-8"))
    queries_all = json.loads(args.queries.read_text(encoding="utf-8"))
    expected_ocr_sha = args.expected_ocr_sha256
    if args.ec12_scores is not None:
        if expected_ocr_sha is not None and expected_ocr_sha.strip().lower() != EXPECTED_OCR_SHA256:
            raise ValueError(
                f"--expected-ocr-sha256 {expected_ocr_sha} conflicts with required M2.6 "
                f"OCR SHA-256 {EXPECTED_OCR_SHA256} for --ec12-scores"
            )
        expected_ocr_sha = EXPECTED_OCR_SHA256
    ocr_all = _load_ocr_texts(args.ocr, expected_ocr_sha)
    actual_ocr_sha = compute_sha256(args.ocr)

    cache_map: dict[str, float] = {}
    ec12_cache: dict[str, float] = {}
    if args.ec12_scores is not None:
        if args.test_predictions_gz is None or args.test_ids is None:
            raise ValueError(
                "--test-predictions-gz and --test-ids are required with --ec12-scores"
            )
        ec12_cache = load_ec12_qwen_cache(
            args.ec12_scores,
            args.test_predictions_gz,
            args.test_ids,
            args.ocr,
            args.queries,
            DEFAULT_CACHE_META,
        )
        cache_map.update(ec12_cache)

    if args.existing_cache is not None and args.existing_cache.exists():
        extra = json.loads(args.existing_cache.read_text(encoding="utf-8"))
        for k, v in extra.items():
            cache_map[str(k)] = _validate_finite_real(v, f"existing_cache[{k!r}]")

    union_pairs = _collect_union_pairs_from_gates(gates_data, top_k=args.top_k)
    hits, missing_pairs = resolve_cache(
        union_pairs, queries_all, ocr_all, cache_map, DEFAULT_CACHE_META
    )

    out_payload = {
        "meta": DEFAULT_CACHE_META,
        "queries": {q: queries_all[q] for q in sorted({qid for qid, _ in missing_pairs})},
        "pages": {p: ocr_all[p] for p in sorted({pid for _, pid in missing_pairs})},
        "pairs": [[q, p] for q, p in missing_pairs],
    }
    _write_json_overwrite(args.out_pairs, out_payload, sort_keys=True)

    if args.out_cache is not None:
        _write_json_overwrite(args.out_cache, cache_map, sort_keys=True)

    parity_pairs: list[list[str]] = []
    if args.out_parity_pairs is not None:
        if ec12_cache:
            from ablation_math import cache_pair_key

            hit_list = sorted(
                (
                    (q, p)
                    for (q, p) in hits
                    if cache_pair_key(
                        DEFAULT_CACHE_META["model"],
                        DEFAULT_CACHE_META["revision"],
                        DEFAULT_CACHE_META["prompt_sha256"],
                        DEFAULT_CACHE_META["max_length"],
                        queries_all[q],
                        p,
                        ocr_all[p],
                    )
                    in ec12_cache
                ),
                key=lambda p: (p[0].encode("utf-8"), p[1].encode("utf-8")),
            )
        else:
            hit_list = sorted(hits.keys(), key=lambda p: (p[0].encode("utf-8"), p[1].encode("utf-8")))
        count = min(args.parity_count, len(hit_list))
        if count > 0:
            indices = sorted({int(i * len(hit_list) / count) for i in range(count)})
            parity_pairs = [[hit_list[i][0], hit_list[i][1]] for i in indices]
        parity_payload = {
            "meta": DEFAULT_CACHE_META,
            "queries": {q: queries_all[q] for q in sorted({q for q, _ in parity_pairs})},
            "pages": {p: ocr_all[p] for p in sorted({p for _, p in parity_pairs})},
            "pairs": parity_pairs,
        }
        _write_json_overwrite(args.out_parity_pairs, parity_payload, sort_keys=True)

    manifest = {
        "schema_version": "1.0",
        "meta": DEFAULT_CACHE_META,
        "top_k": args.top_k,
        "union_pair_count": len(union_pairs),
        "cache_hits": len(hits),
        "cache_misses": len(missing_pairs),
        "parity_pair_count": len(parity_pairs),
        "out_pairs_sha256": compute_sha256(args.out_pairs),
        "ocr_sha256": actual_ocr_sha,
    }
    _write_json_overwrite(args.out_manifest, manifest, sort_keys=True)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


def _cli_seal(args: argparse.Namespace) -> int:
    dataset_pack = json.loads(args.dataset_pack.read_text(encoding="utf-8"))
    gate_scores = json.loads(args.gate_scores.read_text(encoding="utf-8"))
    policy = json.loads(args.policy.read_text(encoding="utf-8"))
    if args.shared_lambda is not None:
        shared_lam = float(args.shared_lambda)
    elif args.lambda_key is not None:
        if args.lambda_key not in policy:
            raise ValueError(f"Policy missing {args.lambda_key!r}")
        shared_lam = float(policy[args.lambda_key])
    elif "lambda_transfer" in policy and "lambda_clean" not in policy:
        shared_lam = float(policy["lambda_transfer"])
    elif "lambda_clean" in policy and "lambda_transfer" not in policy:
        shared_lam = float(policy["lambda_clean"])
    elif "shared_lambda" in policy:
        shared_lam = float(policy["shared_lambda"])
    else:
        raise ValueError(
            "Policy defines multiple lambdas; pass --shared-lambda or --lambda-key"
        )

    arms = _canonical_arm_order(gate_scores)
    top_k = int(dataset_pack.get("top_k", DEFAULT_TOP_K))
    union_pairs: list[tuple[str, str]] = []
    for qid in dataset_pack["query_ids"]:
        pages = list(dataset_pack["page_ids_by_query"][qid])
        shortlists_q = {
            arm: top_k_pages(
                pages,
                np.array([gate_scores[arm][qid][p] for p in pages], dtype=np.float64),
                k=top_k,
            )
            for arm in arms
        }
        for pid in union_shortlists(shortlists_q):
            union_pairs.append((qid, pid))

    if args.expected_ocr_sha256 is not None and args.ocr is None:
        raise ValueError("--expected-ocr-sha256 requires --ocr")
    queries = json.loads(args.queries.read_text(encoding="utf-8")) if args.queries else None
    ocr = (
        _load_ocr_texts(args.ocr, args.expected_ocr_sha256) if args.ocr else None
    )
    qwen_scores = _resolve_qwen_for_shortlists(
        args.qwen_scores, union_pairs, queries, ocr, policy.get("cache_meta", DEFAULT_CACHE_META)
    )
    preds = build_ablation_predictions(
        dataset_pack,
        gate_scores,
        qwen_scores,
        shared_lambda=shared_lam,
        extra_lambdas=args.extra_lambdas or (),
    )
    seal = seal_predictions(preds, args.policy, args.out_pred, args.out_seal)
    print(json.dumps(seal, indent=2, sort_keys=True))
    return 0


def _cli_open(args: argparse.Namespace) -> int:
    qrels = json.loads(args.qrels.read_text(encoding="utf-8"))
    page_to_doc = json.loads(args.page_to_doc.read_text(encoding="utf-8"))
    fallback = (
        json.loads(args.fallback_doc.read_text(encoding="utf-8"))
        if args.fallback_doc is not None
        else None
    )
    result = open_and_score(
        args.predictions,
        args.seal,
        args.policy,
        qrels,
        page_to_doc,
        args.out,
        graded=bool(args.graded),
        fallback_doc_by_query=fallback,
        bootstrap_draws=args.draws,
        bootstrap_seed=args.seed,
    )
    print(
        json.dumps(
            {
                "dataset": result["dataset"],
                "queries": result["queries"],
                "clusters": result["clusters"],
                "primary_non_inferiority": result["primary_non_inferiority"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Controlled static vs QPAF + Qwen4B ablation evaluation engine."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_lock = sub.add_parser("lock-policy", help="Lock shared lambdas and thresholds on dev.")
    p_lock.add_argument("--gates-json", type=Path, required=True)
    p_lock.add_argument("--val-qrels", type=Path, required=True)
    p_lock.add_argument("--qwen-cache", type=Path, required=True)
    p_lock.add_argument("--f7-dev", type=Path, required=True)
    p_lock.add_argument("--f9-dev", type=Path, required=True)
    p_lock.add_argument("--queries", type=Path)
    p_lock.add_argument("--ocr", type=Path)
    p_lock.add_argument("--expected-ocr-sha256", type=str)
    p_lock.add_argument("--out", type=Path, required=True)
    p_lock.set_defaults(handler=_cli_lock_policy)

    p_pairs = sub.add_parser("build-pairs", help="Deduplicate union pairs and reuse ec12 cache.")
    p_pairs.add_argument("--gates-json", type=Path, required=True)
    p_pairs.add_argument("--queries", type=Path, required=True)
    p_pairs.add_argument("--ocr", type=Path, required=True)
    p_pairs.add_argument("--expected-ocr-sha256", type=str)
    p_pairs.add_argument("--ec12-scores", type=Path)
    p_pairs.add_argument("--test-predictions-gz", type=Path)
    p_pairs.add_argument("--test-ids", type=Path)
    p_pairs.add_argument("--existing-cache", type=Path)
    p_pairs.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    p_pairs.add_argument("--parity-count", type=int, default=20)
    p_pairs.add_argument("--out-pairs", type=Path, required=True)
    p_pairs.add_argument("--out-parity-pairs", type=Path)
    p_pairs.add_argument("--out-cache", type=Path)
    p_pairs.add_argument("--out-manifest", type=Path, required=True)
    p_pairs.set_defaults(handler=_cli_build_pairs)

    p_seal = sub.add_parser("seal", help="Build and SHA-256 seal Table A/B/C predictions.")
    p_seal.add_argument("--dataset-pack", type=Path, required=True)
    p_seal.add_argument("--gate-scores", type=Path, required=True)
    p_seal.add_argument("--qwen-scores", type=Path, required=True)
    p_seal.add_argument("--policy", type=Path, required=True)
    p_seal.add_argument("--shared-lambda", type=float)
    p_seal.add_argument("--lambda-key", choices=("lambda_clean", "lambda_transfer"))
    p_seal.add_argument("--extra-lambdas", type=float, nargs="*")
    p_seal.add_argument("--queries", type=Path)
    p_seal.add_argument("--ocr", type=Path)
    p_seal.add_argument("--expected-ocr-sha256", type=str)
    p_seal.add_argument("--out-pred", type=Path, required=True)
    p_seal.add_argument("--out-seal", type=Path, required=True)
    p_seal.set_defaults(handler=_cli_seal)

    p_open = sub.add_parser("open", help="Open sealed predictions once and score.")
    p_open.add_argument("--predictions", type=Path, required=True)
    p_open.add_argument("--seal", type=Path, required=True)
    p_open.add_argument("--policy", type=Path, required=True)
    p_open.add_argument("--qrels", type=Path, required=True)
    p_open.add_argument("--page-to-doc", type=Path, required=True)
    p_open.add_argument("--fallback-doc", type=Path)
    p_open.add_argument("--graded", action="store_true")
    p_open.add_argument("--draws", type=int, default=DEFAULT_BOOTSTRAP_DRAWS)
    p_open.add_argument("--seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    p_open.add_argument("--out", type=Path, required=True)
    p_open.set_defaults(handler=_cli_open)

    p_replay = sub.add_parser(
        "replay-historical", help="Replay TEST-172 predictions and check <=1e-12 parity."
    )
    p_replay.add_argument("--predictions", type=Path, required=True)
    p_replay.add_argument("--qrels", type=Path, required=True)
    p_replay.add_argument("--expected-result", type=Path)
    p_replay.add_argument("--f7-dev", type=Path)
    p_replay.add_argument("--f9-dev", type=Path)
    p_replay.add_argument("--out", type=Path)
    p_replay.set_defaults(handler=_cli_replay_historical)

    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
