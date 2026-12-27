"""Stage-1 retrieval channels, min-max normalization, and 13 QPAF features (§2.2–§2.4, §3.3.1)."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re
from typing import Sequence

import numpy as np

FEATURE_NAMES: tuple[str, ...] = (
    "score_bm25", "score_dense", "score_visual",
    "rr_bm25", "rr_dense", "rr_visual",
    "gap_bm25", "gap_dense", "gap_visual",
    "disagreement_bm25_dense", "disagreement_bm25_visual", "disagreement_dense_visual",
    "query_length",
)
_TOKEN_RE = re.compile(r"\w+")
_PAGE_ID = re.compile(r"(.+)_page_(\d{4})")


@dataclass(frozen=True)
class FeatureBatch:
    """Batch of 13 gate features ``[B, N, 13]``, normalized scores ``[B, N, 3]``, and mask ``[B, N]``."""

    values: np.ndarray
    scores: np.ndarray
    mask: np.ndarray


def validate_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.dtype != np.bool_ or tuple(arr.shape) != tuple(shape):
        raise ValueError(f"mask must be bool with shape {tuple(shape)}, got {arr.dtype} {arr.shape}")
    return arr


def bm25_scores(queries: Sequence[str], texts: Sequence[str], k1: float = 1.2, b: float = 0.75) -> np.ndarray:
    """Channel 1 — Lexical BM25 with positive Robertson IDF (§2.2)."""
    docs = [Counter(_TOKEN_RE.findall(t.lower())) for t in texts]
    lengths = np.array([sum(d.values()) for d in docs], dtype=np.float64)
    avg_len = float(lengths.mean()) if lengths.size else 0.0
    out = np.zeros((len(queries), len(texts)), dtype=np.float64)
    if avg_len == 0.0:
        return out

    vocab = {tok for q in queries for tok in _TOKEN_RE.findall(q.lower())}
    n_docs = len(texts)
    term_score: dict[str, np.ndarray] = {}
    for tok in vocab:
        tf = np.array([d[tok] for d in docs], dtype=np.float64)
        df = int((tf > 0).sum())
        idf = math.log1p((n_docs - df + 0.5) / (df + 0.5))
        denom = tf + k1 * (1.0 - b + b * lengths / avg_len)
        term_score[tok] = np.divide(idf * tf * (k1 + 1.0), denom, out=np.zeros_like(tf), where=denom != 0.0)

    for qi, q in enumerate(queries):
        for tok in _TOKEN_RE.findall(q.lower()):
            out[qi] += term_score[tok]
    return out


def dense_cosine_score(query_vec: np.ndarray, page_vecs: np.ndarray) -> np.ndarray:
    """Channel 2 — BGE-M3 dense cosine similarity ``e_q · e_p`` on unit vectors (§2.3.1)."""
    q = np.asarray(query_vec, dtype=np.float64)
    p = np.asarray(page_vecs, dtype=np.float64)
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    p = p / np.maximum(np.linalg.norm(p, axis=-1, keepdims=True), 1e-12)
    return p @ q


def maxsim_score(query_vecs: np.ndarray, page_patch_vecs: np.ndarray) -> float:
    """Channel 3 — ColQwen2.5 late-interaction MaxSim ``sum_i max_j (u_i · v_j)`` (§2.3.2)."""
    u = np.asarray(query_vecs, dtype=np.float64)       # [L_q, D] query token vectors
    v = np.asarray(page_patch_vecs, dtype=np.float64)  # [L_p, D] page image patch vectors
    if u.ndim != 2 or v.ndim != 2 or u.shape[1] != v.shape[1] or u.size == 0 or v.size == 0:
        raise ValueError("query_vecs [L_q, D] and page_patch_vecs [L_p, D] must be non-empty 2D with same D")
    return float((u @ v.T).max(axis=1).sum())


def select_candidates(
    raw_scores: np.ndarray,
    page_ids: Sequence[str],
    *,
    top_k: int = 200,
    expand_document: bool = False,
) -> np.ndarray:
    """Return page-ID-sorted row indices into one query's [page, BM25/dense/visual] scores.

    The union takes the top k pages per channel. Expansion follows A003 and
    requires canonical {document}_page_{NNNN} IDs. Index raw_scores with the
    result before min-max normalizing the final candidate pool.
    """
    if isinstance(top_k, (bool, np.bool_)) or not isinstance(top_k, (int, np.integer)) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if (len(page_ids) == 0
            or any(not isinstance(p, str) or not p or p != p.strip() or any(c in p for c in "\r\n\t")
                   for p in page_ids) or len(set(page_ids)) != len(page_ids)):
        raise ValueError("page_ids must be unique, non-empty, unpadded strings")
    raw = np.asarray(raw_scores)
    if raw.shape != (len(page_ids), 3) or raw.dtype.kind not in "fiu":
        raise ValueError("raw_scores must be a real [pages, 3] array")
    raw = raw.astype(np.float64, copy=False)
    if not np.isfinite(raw).all():
        raise ValueError("Every full-corpus score must be finite")

    names = np.asarray(page_ids)
    depth = min(top_k, len(names))
    orders = [np.lexsort((names, -channel)) for channel in raw.T]
    candidates = set(np.concatenate([order[:depth] for order in orders]))

    if expand_document:
        documents = []
        for page_id in page_ids:
            match = _PAGE_ID.fullmatch(page_id)
            if match is None:
                raise ValueError(f"Non-canonical page ID for document expansion: {page_id!r}")
            documents.append(match.group(1))

        # Sum reciprocal ranks in BM25, dense, visual order over the full corpus.
        rrf = np.zeros(len(names), dtype=np.float64)
        reciprocal_ranks = 1.0 / (60 + np.arange(1, len(names) + 1))
        for order in orders:
            rrf[order] += reciprocal_ranks

        best_by_document: dict[str, float] = {}
        for document, score in zip(documents, rrf):
            best_by_document[document] = max(best_by_document.get(document, 0.0), float(score))
        selected = min(best_by_document, key=lambda document: (-best_by_document[document], document))
        missing = [i for i, document in enumerate(documents) if document == selected and i not in candidates]
        missing.sort(key=lambda i: (-rrf[i], names[i]))
        candidates.update(missing[:3 * depth - len(candidates)])

    return np.array(sorted(candidates, key=names.__getitem__), dtype=np.intp)


def minmax_normalize(values: np.ndarray | Sequence[float]) -> np.ndarray:
    """Min-max normalize along axis 0 into ``[0, 1]``; flat columns map to ``0.0`` (§2.4, §3.2.3)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()
    if not np.isfinite(arr).all():
        raise ValueError("minmax_normalize received non-finite values")
    low, high = arr.min(axis=0), arr.max(axis=0)
    span = high - low
    norm = (arr - low) / np.where(span > 0.0, span, 1.0)
    if not np.isfinite(norm).all():
        raise ValueError("Score range overflows min-max normalization")
    return norm


def build_features(
    raw_scores: np.ndarray,
    query_texts: Sequence[str],
    page_ids: Sequence[Sequence[str]],
    mask: np.ndarray | None = None,
    *,
    query_length_cap: int = 64,
) -> FeatureBatch:
    """Build the 13 label-free query-page features ``φ(q, p)`` (Table 3.1)."""
    raw = np.asarray(raw_scores, dtype=np.float64)
    if raw.ndim != 3 or raw.shape[-1] != 3 or min(raw.shape[:2]) < 1:
        raise ValueError("raw_scores must have non-empty shape [batch, candidates, 3]")
    if isinstance(query_length_cap, bool) or not isinstance(query_length_cap, int) or query_length_cap < 1:
        raise ValueError("query_length_cap must be a positive integer")

    batch_n, cand_n, _ = raw.shape
    if len(query_texts) != batch_n or any(not isinstance(t, str) for t in query_texts):
        raise ValueError("One query string is required per batch row")
    if len(page_ids) != batch_n or any(len(ids) != cand_n for ids in page_ids):
        raise ValueError("page_ids must align with [batch, candidates]")

    active = np.ones((batch_n, cand_n), dtype=np.bool_) if mask is None else validate_mask(mask, (batch_n, cand_n)).copy()
    if not active.any(axis=1).all() or not np.isfinite(raw[active]).all():
        raise ValueError("Every query needs at least one active candidate with finite scores")

    norm_all = np.zeros_like(raw)
    feats = np.zeros((batch_n, cand_n, 13), dtype=np.float64)

    for qi in range(batch_n):
        valid = np.flatnonzero(active[qi])
        ids = [page_ids[qi][int(i)] for i in valid]
        if any(not isinstance(p, str) or not p.strip() for p in ids) or len(set(ids)) != len(ids):
            raise ValueError("Active page_ids must be non-empty and unique within a query")

        vals = raw[qi, valid]
        norm = minmax_normalize(vals)  # 1-3: normalized scores (BM25, BGE-M3, ColQwen2.5)
        norm_all[qi, valid] = norm

        # 4-6: reciprocal ranks per channel (ties broken by ascending page_id)
        rr = np.empty_like(norm)
        for ch in range(3):
            for rank_i, idx in enumerate(sorted(range(len(ids)), key=lambda i: (-float(vals[i, ch]), ids[i])), start=1):
                rr[idx, ch] = 1.0 / rank_i

        # 7-9: top-two score margins per channel
        gaps = np.sort(norm, axis=0)[-1] - np.sort(norm, axis=0)[-2] if len(ids) > 1 else np.zeros(3)

        # 10-12: pairwise absolute channel disagreements
        dis = np.stack((np.abs(norm[:, 0] - norm[:, 1]), np.abs(norm[:, 0] - norm[:, 2]), np.abs(norm[:, 1] - norm[:, 2])), axis=-1)

        # 13: normalized query length capped at 64 words
        q_len = np.full((len(ids), 1), min(len(_TOKEN_RE.findall(query_texts[qi])), query_length_cap) / query_length_cap)
        feats[qi, valid] = np.concatenate((norm, rr, np.broadcast_to(gaps, (len(ids), 3)), dis, q_len), axis=-1)

    return FeatureBatch(values=feats, scores=norm_all, mask=active)
