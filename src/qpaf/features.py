"""Retrieval preprocessing and the 13 label-free QPAF/QARF gate features.

Report mapping:
- §2.2: Positive Robertson IDF BM25 lexical scoring (`bm25_scores`).
- §2.4 & §3.2.3: Per-query min-max score normalization (`minmax_normalize`).
- §3.3.1 (Table 3.1): The 13 ordered query-page features φ(q, p) (`build_features`).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re
from typing import Sequence

import numpy as np

FEATURE_NAMES: tuple[str, ...] = (
    "score_bm25",
    "score_dense",
    "score_visual",
    "rr_bm25",
    "rr_dense",
    "rr_visual",
    "gap_bm25",
    "gap_dense",
    "gap_visual",
    "disagreement_bm25_dense",
    "disagreement_bm25_visual",
    "disagreement_dense_visual",
    "query_length",
)

_TOKEN_RE = re.compile(r"\w+")


@dataclass(frozen=True)
class FeatureBatch:
    """Aligned batch of gate features, normalized channel scores, and candidate mask.

    Attributes:
        values: Float64 array of shape ``[batch, candidates, 13]`` ordered as ``FEATURE_NAMES``.
        scores: Float64 array of shape ``[batch, candidates, 3]`` (BM25, BGE-M3, ColQwen2.5) in ``[0, 1]``.
        mask: Bool array of shape ``[batch, candidates]`` marking active candidates.
    """

    values: np.ndarray
    scores: np.ndarray
    mask: np.ndarray


def validate_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Validate that ``mask`` is a bool array matching ``[batch, candidates]``."""
    arr = np.asarray(mask)
    if arr.dtype != np.bool_ or tuple(arr.shape) != tuple(shape):
        raise ValueError(f"mask must be bool with shape {tuple(shape)}, got {arr.dtype} {arr.shape}")
    return arr


def bm25_scores(
    queries: Sequence[str],
    texts: Sequence[str],
    k1: float = 1.2,
    b: float = 0.75,
) -> np.ndarray:
    """Compute BM25 scores using positive Robertson IDF (§2.2).

    Both queries and page texts are lowercased and tokenized into Unicode word
    sequences (``\\w+``). Uses ``IDF(t) = ln(1 + (N - d_t + 0.5) / (d_t + 0.5))``.
    """
    tokenized = [Counter(_TOKEN_RE.findall(text.lower())) for text in texts]
    lengths = np.array([sum(doc.values()) for doc in tokenized], dtype=np.float64)
    avg_len = float(lengths.mean()) if len(lengths) else 0.0
    output = np.zeros((len(queries), len(texts)), dtype=np.float64)
    if avg_len == 0.0:
        return output

    vocabulary = {term for query in queries for term in _TOKEN_RE.findall(query.lower())}
    term_scores: dict[str, np.ndarray] = {}
    n_docs = len(texts)
    for term in vocabulary:
        freq = np.array([doc[term] for doc in tokenized], dtype=np.float64)
        df = int((freq > 0).sum())
        idf = math.log1p((n_docs - df + 0.5) / (df + 0.5))
        denom = freq + k1 * (1.0 - b + b * lengths / avg_len)
        term_scores[term] = np.divide(
            idf * freq * (k1 + 1.0),
            denom,
            out=np.zeros_like(freq),
            where=denom != 0.0,
        )

    for qi, query in enumerate(queries):
        for term in _TOKEN_RE.findall(query.lower()):
            output[qi] += term_scores[term]
    return output


def minmax_normalize(values: np.ndarray | Sequence[float]) -> np.ndarray:
    """Min-max normalize along axis 0 into ``[0, 1]`` (§2.4, §3.2.3).

    When all scores in a column are equal (``max == min``), maps that column to ``0.0``.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()
    if not np.isfinite(arr).all():
        raise ValueError("minmax_normalize received non-finite values")
    low = arr.min(axis=0)
    high = arr.max(axis=0)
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
    """Build the 13 label-free features φ(q, p) for a batch of queries (Table 3.1).

    Args:
        raw_scores: Float array ``[batch, candidates, 3]`` ordered ``(BM25, BGE-M3, ColQwen2.5)``.
        query_texts: One query string per batch row.
        page_ids: Candidate page IDs aligned with ``[batch, candidates]``.
        mask: Optional bool array ``[batch, candidates]`` (defaults to all True).
        query_length_cap: Upper cap on query word count before dividing by cap (default 64).
    """
    raw = np.asarray(raw_scores, dtype=np.float64)
    if raw.ndim != 3 or raw.shape[-1] != 3 or min(raw.shape[:2]) < 1:
        raise ValueError("raw_scores must be a non-empty float array of shape [batch, candidates, 3]")
    if isinstance(query_length_cap, bool) or not isinstance(query_length_cap, int) or query_length_cap < 1:
        raise ValueError("query_length_cap must be a positive integer")

    batch_size, count, _ = raw.shape
    if len(query_texts) != batch_size or any(not isinstance(t, str) for t in query_texts):
        raise ValueError("One query string is required per batch row")
    if len(page_ids) != batch_size or any(len(ids) != count for ids in page_ids):
        raise ValueError("page_ids must align with [batch, candidates]")

    active_mask = (
        np.ones((batch_size, count), dtype=np.bool_)
        if mask is None
        else validate_mask(mask, (batch_size, count)).copy()
    )
    if not active_mask.any(axis=1).all():
        raise ValueError("Every query needs at least one active candidate")
    if not np.isfinite(raw[active_mask]).all():
        raise ValueError("Every active candidate needs three finite scores")

    normalized = np.zeros_like(raw)
    features = np.zeros((batch_size, count, len(FEATURE_NAMES)), dtype=np.float64)

    for qi in range(batch_size):
        valid = np.flatnonzero(active_mask[qi])
        ids = [page_ids[qi][int(i)] for i in valid]
        if any(not isinstance(pid, str) or not pid.strip() for pid in ids) or len(set(ids)) != len(ids):
            raise ValueError("Active page_ids must be non-empty and unique within a query")

        vals = raw[qi, valid]
        norm = minmax_normalize(vals)
        normalized[qi, valid] = norm

        # Indices 4-6: Reciprocal ranks per channel (ties broken by ascending page_id)
        reciprocal = np.empty_like(norm)
        for ch in range(3):
            order = sorted(range(len(ids)), key=lambda idx: (-float(vals[idx, ch]), ids[idx]))
            for rank_pos, idx in enumerate(order, start=1):
                reciprocal[idx, ch] = 1.0 / rank_pos

        # Indices 7-9: Top-two normalized score margins per channel (0.0 for single page)
        gaps = np.zeros(3, dtype=np.float64)
        if len(ids) > 1:
            sorted_norm = np.sort(norm, axis=0)
            gaps = sorted_norm[-1] - sorted_norm[-2]

        # Indices 10-12: Pairwise absolute score differences (channel disagreement)
        disagreements = np.stack(
            (
                np.abs(norm[:, 0] - norm[:, 1]),
                np.abs(norm[:, 0] - norm[:, 2]),
                np.abs(norm[:, 1] - norm[:, 2]),
            ),
            axis=-1,
        )

        # Index 13: Capped normalized query length
        q_len = min(len(_TOKEN_RE.findall(query_texts[qi])), query_length_cap) / query_length_cap
        q_col = np.full((len(ids), 1), q_len, dtype=np.float64)

        features[qi, valid] = np.concatenate(
            (norm, reciprocal, np.broadcast_to(gaps, (len(ids), 3)), disagreements, q_col),
            axis=-1,
        )

    return FeatureBatch(values=features, scores=normalized, mask=active_mask)
