"""Pure-NumPy shortlist union, cache key matching, and separated ranking math."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Sequence

import numpy as np

REQUIRED_CACHE_META_KEYS = ("model", "revision", "prompt_sha256", "max_length")


def _sha256_text(text: str) -> str:
    """Return lowercase hexadecimal SHA-256 digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _validate_scores_1d(
    values: np.ndarray | Sequence[float],
    expected_len: int | None = None,
    *,
    name: str = "scores",
) -> np.ndarray:
    """Validate that `values` is a finite 1D float64 array of expected length."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}")
    if expected_len is not None and len(arr) != expected_len:
        raise ValueError(
            f"{name} length mismatch: expected {expected_len}, got {len(arr)}"
        )
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values")
    return arr


def _validate_lambda(lam: float) -> float:
    """Validate blending coefficient `lam` lies in [0.0, 1.0]."""
    lam_f = float(lam)
    if not math.isfinite(lam_f) or lam_f < 0.0 or lam_f > 1.0:
        raise ValueError(f"lam must be finite and in [0.0, 1.0], got {lam!r}")
    return lam_f


def _extract_finite_page_scores(
    page_ids: Sequence[str],
    score_map: dict[str, float],
    *,
    label: str,
) -> np.ndarray:
    """Extract finite float64 scores for every page in `page_ids` from `score_map`."""
    vals = np.empty(len(page_ids), dtype=np.float64)
    for idx, pid in enumerate(page_ids):
        if pid not in score_map:
            raise ValueError(f"Missing score for page {pid!r} in {label}")
        val = float(score_map[pid])
        if not math.isfinite(val):
            raise ValueError(f"Non-finite score {val!r} for page {pid!r} in {label}")
        vals[idx] = val
    return vals


def minmax(values: np.ndarray) -> np.ndarray:
    """Min-max normalize `values` along axis 0 into [0, 1]; constant columns map to 0.0."""
    arr = np.asarray(values, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("minmax received non-finite values")
    if arr.size == 0:
        return arr.copy()
    low = arr.min(axis=0)
    high = arr.max(axis=0)
    span = high - low
    return (arr - low) / np.where(span > 0.0, span, 1.0)


def ordered_positions(page_ids: Sequence[str], scores: np.ndarray) -> np.ndarray:
    """Return indices ordered by score descending, breaking ties by UTF-8 page_id ascending."""
    scores_arr = _validate_scores_1d(scores, len(page_ids), name="scores")
    if not page_ids:
        return np.empty(0, dtype=np.intp)
    order = sorted(
        range(len(page_ids)),
        key=lambda i: (-float(scores_arr[i]), page_ids[i].encode("utf-8")),
    )
    return np.asarray(order, dtype=np.intp)


def top_k_pages(page_ids: Sequence[str], scores: np.ndarray, k: int = 20) -> list[str]:
    """Return the top-`k` page IDs ordered by score desc then UTF-8 page_id asc."""
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or int(k) < 0:
        raise ValueError(f"k must be a non-negative integer, got {k!r}")
    order = ordered_positions(page_ids, scores)
    return [page_ids[int(i)] for i in order[: int(k)]]


def union_shortlists(shortlists_by_arm: dict[str, list[str]]) -> list[str]:
    """Deduplicate shortlists across arms and sort deterministically by UTF-8 bytes."""
    seen: set[str] = set()
    for pages in shortlists_by_arm.values():
        seen.update(pages)
    return sorted(seen, key=lambda p: p.encode("utf-8"))


def shortlist_overlap_stats(s_a: Sequence[str], s_b: Sequence[str]) -> dict[str, float]:
    """Compute Jaccard, shared count, and per-arm difference counts between two shortlists."""
    set_a = set(s_a)
    set_b = set(s_b)
    shared = len(set_a & set_b)
    only_a = len(set_a - set_b)
    only_b = len(set_b - set_a)
    union_size = len(set_a | set_b)
    jaccard = float(shared / union_size) if union_size > 0 else 1.0
    return {
        "jaccard": jaccard,
        "shared_count": int(shared),
        "only_a_count": int(only_a),
        "only_b_count": int(only_b),
        "diff_count": int(only_a),
    }


def score_in_shortlist(
    shortlist_ids: Sequence[str],
    base_by_page: dict[str, float],
    rerank_by_page: dict[str, float] | None,
    lam: float,
) -> list[tuple[str, float]]:
    """Rank strictly inside `shortlist_ids` via (1 - lam)*minmax(base) + lam*minmax(rerank)."""
    lam_f = _validate_lambda(lam)
    pages = list(shortlist_ids)
    if len(set(pages)) != len(pages):
        raise ValueError("shortlist_ids must not contain duplicate page IDs")

    base_vals = _extract_finite_page_scores(pages, base_by_page, label="base_by_page")
    rerank_vals: np.ndarray | None = None
    if lam_f > 0.0:
        if rerank_by_page is None:
            raise ValueError("rerank_by_page is required when lam > 0")
        rerank_vals = _extract_finite_page_scores(
            pages, rerank_by_page, label="rerank_by_page"
        )

    if not pages:
        return []

    base_norm = minmax(base_vals)
    if lam_f == 0.0:
        mixed = base_norm
    elif lam_f == 1.0:
        assert rerank_vals is not None
        mixed = minmax(rerank_vals)
    else:
        assert rerank_vals is not None
        mixed = (1.0 - lam_f) * base_norm + lam_f * minmax(rerank_vals)

    order = ordered_positions(pages, mixed)
    return [(pages[int(i)], float(mixed[int(i)])) for i in order]


def score_full_pool(
    page_ids: Sequence[str],
    base_scores: np.ndarray,
    rerank_by_page: dict[str, float] | None,
    lam: float,
    k: int = 20,
) -> np.ndarray:
    """Apply F9 full-pool scoring: 2 + mix inside own top-k, base_scores outside."""
    lam_f = _validate_lambda(lam)
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or int(k) < 0:
        raise ValueError(f"k must be a non-negative integer, got {k!r}")

    pages = list(page_ids)
    base = _validate_scores_1d(base_scores, len(pages), name="base_scores")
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
        rerank_vals = _extract_finite_page_scores(
            top_pages, rerank_by_page, label="rerank_by_page"
        )
        rerank_top = minmax(rerank_vals)
        mixed = rerank_top if lam_f == 1.0 else (1.0 - lam_f) * base_top + lam_f * rerank_top

    scores = base.copy()
    scores[top_idx] = 2.0 + mixed
    return scores


def cache_pair_key(
    model: str,
    revision: str,
    prompt_sha256: str,
    max_length: int,
    query_text: str,
    page_id: str,
    ocr_text: str,
) -> str:
    """Compute SHA-256 hex cache key over canonical JSON of model/prompt/query/page/OCR."""
    canonical_tuple = [
        model,
        revision,
        prompt_sha256,
        int(max_length),
        _sha256_text(query_text),
        page_id,
        _sha256_text(ocr_text),
    ]
    payload = json.dumps(canonical_tuple, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def resolve_cache(
    union_pairs: list[tuple[str, str]],
    queries: dict[str, str],
    ocr: dict[str, str],
    cache_map: dict[str, float],
    meta: dict,
) -> tuple[dict[tuple[str, str], float], list[tuple[str, str]]]:
    """Split `union_pairs` into cached hits and uncached missing pairs."""
    missing_meta = [k for k in REQUIRED_CACHE_META_KEYS if k not in meta]
    if missing_meta:
        raise ValueError(f"meta missing required keys: {missing_meta}")

    model = str(meta["model"])
    revision = str(meta["revision"])
    prompt_sha256 = str(meta["prompt_sha256"])
    max_length = int(meta["max_length"])

    hits: dict[tuple[str, str], float] = {}
    missing_pairs: list[tuple[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()

    for qid, pid in union_pairs:
        pair = (qid, pid)
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        if qid not in queries:
            raise ValueError(f"Missing query text for query_id {qid!r}")
        if pid not in ocr:
            raise ValueError(f"Missing OCR text for page_id {pid!r}")

        key = cache_pair_key(
            model,
            revision,
            prompt_sha256,
            max_length,
            queries[qid],
            pid,
            ocr[pid],
        )
        if key in cache_map:
            val = float(cache_map[key])
            if not math.isfinite(val):
                raise ValueError(f"Non-finite cached score {val!r} for pair {pair!r}")
            hits[pair] = val
        else:
            missing_pairs.append(pair)

    return hits, missing_pairs


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Compute 1-based average ranks in pure NumPy (matching scipy rankdata average)."""
    n = len(values)
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def bf16_parity_report(
    ref_scores: Sequence[float],
    new_scores: Sequence[float],
) -> dict[str, float]:
    """Compute pure-NumPy diff and tie-aware Spearman correlation between two score vectors."""
    ref = _validate_scores_1d(ref_scores, name="ref_scores")
    if len(ref) == 0:
        raise ValueError("ref_scores and new_scores must not be empty")
    new = _validate_scores_1d(new_scores, expected_len=len(ref), name="new_scores")

    abs_diff = np.abs(new - ref)
    rx = _average_ranks(ref)
    ry = _average_ranks(new)
    rx_c = rx - rx.mean()
    ry_c = ry - ry.mean()
    denom = float(np.sqrt(np.dot(rx_c, rx_c) * np.dot(ry_c, ry_c)))
    if denom == 0.0:
        spearman_r = 1.0 if (np.all(rx_c == 0.0) and np.all(ry_c == 0.0)) else 0.0
    else:
        spearman_r = float(np.clip(np.dot(rx_c, ry_c) / denom, -1.0, 1.0))

    return {
        "count": int(len(ref)),
        "max_abs_diff": float(abs_diff.max()),
        "mean_abs_diff": float(abs_diff.mean()),
        "spearman_r": spearman_r,
    }
