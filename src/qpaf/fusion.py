"""Score fusion baselines, adaptive gates (QPAF/QARF/QPAF-SA), and ranking losses.

Report mapping:
- §3.3.1–3.3.2: Original linear ``FusionGate`` (42 params) for QPAF (page) and QARF (query).
- §3.3.3–3.3.4: 66-point simplex grid, static fusion, CombSUM, and RRF (k0=60).
- §3.4: Pairwise logistic loss, nDCG-weighted pairwise loss, Spearman loss-alignment
  diagnostic, static-anchored gate (``AnchoredFusionGate``), and listwise loss.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np

from .features import FEATURE_NAMES, FeatureBatch, minmax_normalize, validate_mask

LOG_TAU_BOUNDS: tuple[float, float] = (math.log(1e-3), 0.0)


@dataclass(frozen=True)
class FusionOutput:
    """Gate channel weights ``[batch, candidates, 3]`` and fused scores ``[batch, candidates]``."""

    weights: np.ndarray
    scores: np.ndarray


@dataclass(frozen=True)
class PairwiseLoss:
    """Summary returned by pairwise ranking loss functions (§3.4)."""

    loss: float
    valid_queries: int
    skipped_queries: int
    pairs: int


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, x)


def _logsumexp(x: np.ndarray, axis: int = -1) -> np.ndarray:
    peak = np.max(x, axis=axis, keepdims=True)
    return np.squeeze(peak, axis=axis) + np.log(np.sum(np.exp(x - peak), axis=axis))


def simplex_grid(denominator: int = 10) -> list[tuple[float, float, float]]:
    """Return the 3-channel simplex weight grid in steps of ``1 / denominator`` (§3.3.3).

    With ``denominator=10``, yields 66 weight triples ``(a/10, b/10, c/10)`` with ``a+b+c=10``.
    """
    if isinstance(denominator, bool) or not isinstance(denominator, int) or denominator < 1:
        raise ValueError("denominator must be a positive integer")
    return [
        (a / denominator, b / denominator, (denominator - a - b) / denominator)
        for a in range(denominator + 1)
        for b in range(denominator - a + 1)
    ]


def combsum_scores(raw_scores: np.ndarray) -> np.ndarray:
    """Equal-weight CombSUM baseline ``(s_BM25 + s_BGE + s_visual) / 3`` (§2.4, §3.3.4)."""
    norm = minmax_normalize(raw_scores)
    return norm.mean(axis=-1)


def rrf_scores(raw_scores: np.ndarray, page_ids: Sequence[str], k0: int = 60) -> np.ndarray:
    """Reciprocal Rank Fusion ``sum_m 1 / (k0 + r_m(q, p))`` with ``k0=60`` (§2.4, §3.3.4)."""
    raw = np.asarray(raw_scores, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 3 or len(page_ids) != raw.shape[0]:
        raise ValueError("raw_scores must have shape [candidates, 3] aligned with page_ids")
    if k0 <= 0:
        raise ValueError("k0 must be positive")
    out = np.zeros(raw.shape[0], dtype=np.float64)
    for ch in range(3):
        order = sorted(range(raw.shape[0]), key=lambda i: (-float(raw[i, ch]), page_ids[i]))
        for rank_pos, idx in enumerate(order, start=1):
            out[idx] += 1.0 / (k0 + rank_pos)
    return out


def static_scores(raw_scores: np.ndarray, weights: Sequence[float]) -> np.ndarray:
    """Static linear fusion ``sum_m w_m * s_m(q, p)`` over normalized scores (§3.3.3)."""
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != (3,) or not np.isfinite(w).all() or (w < 0.0).any() or not math.isclose(float(w.sum()), 1.0, abs_tol=1e-9):
        raise ValueError("weights must be three finite non-negative numbers summing to 1")
    norm = minmax_normalize(raw_scores)
    return norm @ w


def _ndcg_at_10_binary(page_ids: Sequence[str], scores: np.ndarray, labels: Sequence[int], relevant_total: int) -> float:
    order = sorted(range(len(page_ids)), key=lambda i: (-float(scores[i]), page_ids[i]))[:10]
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(10, relevant_total)))
    if ideal == 0.0:
        return 0.0
    dcg = sum(float(labels[idx]) / math.log2(rank_i + 2) for rank_i, idx in enumerate(order))
    return dcg / ideal


def fit_static_weights(queries: Sequence[Mapping], denominator: int = 10) -> dict:
    """Select the simplex weight triple maximizing mean training nDCG@10 (§3.3.3).

    Each item in ``queries`` provides ``page_ids``, ``raw_scores`` ``[N, 3]``,
    binary ``labels``, and ``relevant_total``.
    """
    if not queries:
        raise ValueError("queries must be non-empty")
    grid = simplex_grid(denominator)
    best_weights = grid[0]
    best_ndcg = -math.inf
    for weights in grid:
        total = 0.0
        for q in queries:
            s = static_scores(q["raw_scores"], weights)
            total += _ndcg_at_10_binary(q["page_ids"], s, q["labels"], int(q["relevant_total"]))
        mean_ndcg = total / len(queries)
        if mean_ndcg > best_ndcg + 1e-12:
            best_weights = weights
            best_ndcg = mean_ndcg
    return {
        "weights": best_weights,
        "train_ndcg_at_10": best_ndcg,
        "grid_denominator": denominator,
        "candidates": len(grid),
    }


def _fuse_batch(scores: np.ndarray, weights: np.ndarray, mask: np.ndarray) -> np.ndarray:
    active_scores = scores[mask]
    active_weights = weights[mask]
    if (
        not np.isfinite(active_scores).all()
        or not np.isfinite(active_weights).all()
        or (active_scores < -1e-12).any()
        or (active_scores > 1.0 + 1e-12).any()
        or (active_weights < -1e-12).any()
        or not np.allclose(active_weights.sum(axis=-1), 1.0, rtol=1e-6, atol=1e-7)
    ):
        raise ValueError("Normalized scores must be in [0, 1] and weights must form simplex vectors")
    active = np.where(mask[..., None], weights, 0.0)
    clean_scores = np.where(mask[..., None], scores, 0.0)
    return (clean_scores * active).sum(axis=-1)


class FusionGate:
    """Original linear fusion gate for QPAF (page) and QARF (query) (§3.3.1–3.3.2).

    Maps 13 features ``φ(q, p)`` (QPAF) or their per-query mean ``x(q)`` (QARF)
    through ``Linear(13, 3)`` (39 coefficients + 3 biases = 42 parameters) and softmax.
    """

    def __init__(self, granularity: str = "page", *, temperature: float = 1.0, seed: int = 20260820):
        if granularity not in ("query", "page"):
            raise ValueError("granularity must be 'query' or 'page'")
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise ValueError("temperature must be finite and positive")
        self.granularity = granularity
        self.temperature = float(temperature)
        rng = np.random.default_rng(seed)
        bound = 1.0 / math.sqrt(len(FEATURE_NAMES))
        self.weights_matrix = rng.uniform(-bound, bound, size=(3, len(FEATURE_NAMES))).astype(np.float64)
        self.bias = rng.uniform(-bound, bound, size=(3,)).astype(np.float64)

    @property
    def parameter_count(self) -> int:
        return int(self.weights_matrix.size + self.bias.size)

    def forward(self, batch: FeatureBatch) -> FusionOutput:
        if not isinstance(batch, FeatureBatch):
            raise ValueError("FusionGate requires a FeatureBatch")
        values, scores, mask = batch.values, batch.scores, batch.mask
        validate_mask(mask, values.shape[:2])
        if values.ndim != 3 or values.shape[-1] != len(FEATURE_NAMES):
            raise ValueError("FeatureBatch values must have shape [batch, candidates, 13]")
        frozen = np.where(mask[..., None], values, 0.0)
        if self.granularity == "query":
            counts = mask.sum(axis=1, keepdims=True).astype(np.float64)
            query_means = frozen.sum(axis=1) / counts
            logits = (query_means @ self.weights_matrix.T + self.bias)[:, None, :]
            logits = np.broadcast_to(logits, (values.shape[0], values.shape[1], 3))
        else:
            logits = frozen @ self.weights_matrix.T + self.bias
        weights = np.where(mask[..., None], _softmax(logits / self.temperature), 0.0)
        return FusionOutput(weights=weights, scores=_fuse_batch(scores, weights, mask))

    def to_torch_module(self):
        """Return an equivalent PyTorch ``nn.Module`` for GPU training (lazy-imports torch)."""
        import torch
        from torch import nn

        gate = self

        class _TorchFusionGate(nn.Module):
            def __init__(self):
                super().__init__()
                self.granularity = gate.granularity
                self.temperature = gate.temperature
                self.linear = nn.Linear(len(FEATURE_NAMES), 3, dtype=torch.float64)
                with torch.no_grad():
                    self.linear.weight.copy_(torch.from_numpy(gate.weights_matrix))
                    self.linear.bias.copy_(torch.from_numpy(gate.bias))

            def forward(self, values, scores, mask):
                x = torch.where(mask[..., None], values, 0.0)
                if self.granularity == "query":
                    x = x.sum(dim=1) / mask.sum(dim=1, keepdim=True)
                    logits = self.linear(x)[:, None, :].expand(-1, values.shape[1], -1)
                else:
                    logits = self.linear(x)
                weights = torch.where(mask[..., None], torch.softmax(logits / self.temperature, dim=-1), 0.0)
                return weights, (weights * torch.where(mask[..., None], scores, 0.0)).sum(dim=-1)

        return _TorchFusionGate()


class AnchoredFusionGate:
    """Static-anchored residual gate QPAF-SA / QARF-SA (§3.4, Figure 3.6).

    Computes ``w = softmax((log(w0 + ε) + Δ(x)) / T)`` where ``Δ`` is a zero-initialized
    ``13 -> 3`` linear residual, so epoch 0 reproduces the frozen static anchor exactly.
    """

    def __init__(
        self,
        anchor: Sequence[float],
        granularity: str = "page",
        *,
        epsilon: float = 1e-6,
        temperature: float = 1.0,
    ):
        w0 = np.asarray(anchor, dtype=np.float64)
        if (
            granularity not in ("query", "page")
            or w0.shape != (3,)
            or (w0 < 0.0).any()
            or not math.isclose(float(w0.sum()), 1.0, abs_tol=1e-9)
        ):
            raise ValueError("anchor must be three non-negative weights summing to 1; granularity query/page")
        if not (math.isfinite(epsilon) and epsilon > 0.0 and math.isfinite(temperature) and temperature > 0.0):
            raise ValueError("epsilon and temperature must be finite and positive")
        self.anchor = w0
        self.granularity = granularity
        self.epsilon = float(epsilon)
        self.temperature = float(temperature)
        self.log_anchor = np.log(w0 + self.epsilon)
        self.delta_weight = np.zeros((3, len(FEATURE_NAMES)), dtype=np.float64)
        self.delta_bias = np.zeros((3,), dtype=np.float64)
        self.log_tau = 0.0

    def clamped_log_tau(self) -> float:
        return float(min(max(self.log_tau, LOG_TAU_BOUNDS[0]), LOG_TAU_BOUNDS[1]))

    def forward(self, batch: FeatureBatch) -> FusionOutput:
        if not isinstance(batch, FeatureBatch):
            raise ValueError("AnchoredFusionGate requires a FeatureBatch")
        values, scores, mask = batch.values, batch.scores, batch.mask
        validate_mask(mask, values.shape[:2])
        frozen = np.where(mask[..., None], values, 0.0)
        if self.granularity == "query":
            counts = mask.sum(axis=1, keepdims=True).astype(np.float64)
            query_means = frozen.sum(axis=1) / counts
            residual = (query_means @ self.delta_weight.T + self.delta_bias)[:, None, :]
            residual = np.broadcast_to(residual, (values.shape[0], values.shape[1], 3))
        else:
            residual = frozen @ self.delta_weight.T + self.delta_bias
        logits = (self.log_anchor + residual) / self.temperature
        weights = np.where(mask[..., None], _softmax(logits), 0.0)
        return FusionOutput(weights=weights, scores=_fuse_batch(scores, weights, mask))

    def to_torch_module(self):
        """Return an equivalent PyTorch ``nn.Module`` for GPU training (lazy-imports torch)."""
        import torch
        from torch import nn

        gate = self

        class _TorchAnchoredGate(nn.Module):
            def __init__(self):
                super().__init__()
                self.granularity = gate.granularity
                self.temperature = gate.temperature
                self.register_buffer("log_anchor", torch.from_numpy(gate.log_anchor.copy()))
                self.delta = nn.Linear(len(FEATURE_NAMES), 3, dtype=torch.float64)
                with torch.no_grad():
                    self.delta.weight.copy_(torch.from_numpy(gate.delta_weight))
                    self.delta.bias.copy_(torch.from_numpy(gate.delta_bias))
                self.log_tau = nn.Parameter(torch.tensor(gate.log_tau, dtype=torch.float64))

            def forward(self, values, scores, mask):
                x = torch.where(mask[..., None], values, 0.0)
                if self.granularity == "query":
                    x = x.sum(dim=1) / mask.sum(dim=1, keepdim=True)
                    residual = self.delta(x)[:, None, :].expand(-1, values.shape[1], -1)
                else:
                    residual = self.delta(x)
                weights = torch.where(
                    mask[..., None],
                    torch.softmax((self.log_anchor + residual) / self.temperature, dim=-1),
                    0.0,
                )
                return weights, (weights * torch.where(mask[..., None], scores, 0.0)).sum(dim=-1)

        return _TorchAnchoredGate()


def pairwise_logistic_loss(scores: np.ndarray, labels: np.ndarray, mask: np.ndarray) -> PairwiseLoss:
    """Query-averaged pairwise logistic loss ``log(1 + exp(S(q, p-) - S(q, p+)))`` (§3.4)."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    m = validate_mask(mask, s.shape)
    if s.ndim != 2 or y.shape != s.shape:
        raise ValueError("scores and labels must align as [batch, candidates]")
    if not np.isfinite(s[m]).all() or not np.isin(y[m], (0, 1)).all():
        raise ValueError("Active scores must be finite and labels binary 0/1")

    losses: list[float] = []
    pair_count = 0
    for qi in range(s.shape[0]):
        pos = s[qi, m[qi] & (y[qi] == 1)]
        neg = s[qi, m[qi] & (y[qi] == 0)]
        if pos.size == 0 or neg.size == 0:
            continue
        diffs = neg[None, :] - pos[:, None]
        losses.append(float(_softplus(diffs).mean()))
        pair_count += int(pos.size * neg.size)
    if not losses:
        raise ValueError("No query has both a positive and a negative candidate")
    return PairwiseLoss(
        loss=float(np.mean(losses)),
        valid_queries=len(losses),
        skipped_queries=s.shape[0] - len(losses),
        pairs=pair_count,
    )


def ndcg_weighted_pairwise_loss(
    scores: np.ndarray,
    labels: np.ndarray,
    mask: np.ndarray,
    *,
    cutoff: int = 10,
) -> PairwiseLoss:
    """Pairwise logistic loss weighted by rank-discount swaps ``|d(r+) - d(r-)|`` (§3.4).

    Supports binary ``0/1`` labels (and optional ``-1`` for unjudged pages excluded from pairs).
    Raises ``ValueError`` if a query has both positive and negative pages but total pair weight is 0.
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    m = validate_mask(mask, s.shape)
    if s.ndim != 2 or y.shape != s.shape:
        raise ValueError("scores and labels must align as [batch, candidates]")
    if not np.isfinite(s[m]).all() or not np.isin(y[m], (-1, 0, 1)).all():
        raise ValueError("Active scores must be finite and labels in {-1, 0, 1}")

    losses: list[float] = []
    pair_count = 0
    for qi in range(s.shape[0]):
        active = np.flatnonzero(m[qi])
        order = active[np.argsort(-s[qi, active], kind="stable")]
        discounts = np.zeros(s.shape[1], dtype=np.float64)
        for rank_pos, idx in enumerate(order[:cutoff], start=1):
            discounts[idx] = 1.0 / math.log2(rank_pos + 1.0)

        pos_idx = active[y[qi, active] == 1]
        neg_idx = active[y[qi, active] == 0]
        if pos_idx.size == 0 or neg_idx.size == 0:
            continue

        weights = np.abs(discounts[pos_idx][:, None] - discounts[neg_idx][None, :])
        total_weight = float(weights.sum())
        if total_weight <= 0.0:
            raise ValueError(f"Query {qi}: total rank-discount pair weight is zero")
        diffs = s[qi, neg_idx][None, :] - s[qi, pos_idx][:, None]
        losses.append(float((weights * _softplus(diffs)).sum() / total_weight))
        pair_count += int(pos_idx.size * neg_idx.size)

    if not losses:
        raise ValueError("No query has both a positive and a negative candidate")
    return PairwiseLoss(
        loss=float(np.mean(losses)),
        valid_queries=len(losses),
        skipped_queries=s.shape[0] - len(losses),
        pairs=pair_count,
    )


def listwise_loss(
    scores: np.ndarray,
    labels: np.ndarray,
    mask: np.ndarray,
    log_tau: float = 0.0,
) -> tuple[float, int]:
    """Multi-positive listwise cross-entropy ``-log sum_{u in G(q)} P(u | q)`` (§3.4)."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    m = validate_mask(mask, s.shape)
    if s.ndim != 2 or y.shape != s.shape:
        raise ValueError("scores and labels must align as [batch, candidates]")
    if not np.isfinite(s[m]).all() or not np.isin(y[m], (0, 1)).all():
        raise ValueError("Active scores must be finite and labels binary 0/1")
    if not math.isfinite(log_tau):
        raise ValueError("log_tau must be finite")
    tau = math.exp(float(log_tau))
    if not math.isfinite(tau) or tau <= 0.0:
        raise ValueError("exp(log_tau) must be positive and finite")

    losses: list[float] = []
    for qi in range(s.shape[0]):
        active = m[qi]
        pos = active & (y[qi] == 1)
        neg = active & (y[qi] == 0)
        if not pos.any() or not neg.any():
            continue
        logits = s[qi, active] / tau
        pos_logits = s[qi, pos] / tau
        losses.append(float(_logsumexp(logits) - _logsumexp(pos_logits)))

    if not losses:
        return 0.0, 0
    return float(np.mean(losses)), len(losses)


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and values[order[j]] == values[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def loss_alignment_diagnostic(grid_losses: Sequence[float], grid_ndcgs: Sequence[float]) -> dict:
    """Compute Spearman ρ_s and nDCG@10 shortfall G_loss across static grid points (§3.4).

    Passes the training-set diagnostic when ``spearman_rho <= -0.5`` and ``shortfall <= 0.01``.
    """
    losses = np.asarray(grid_losses, dtype=np.float64)
    ndcgs = np.asarray(grid_ndcgs, dtype=np.float64)
    if losses.ndim != 1 or ndcgs.shape != losses.shape or losses.size < 2:
        raise ValueError("grid_losses and grid_ndcgs must be aligned 1D arrays of length >= 2")
    r_loss = _average_ranks(losses)
    r_ndcg = _average_ranks(ndcgs)
    r_loss_c = r_loss - r_loss.mean()
    r_ndcg_c = r_ndcg - r_ndcg.mean()
    denom = float(np.linalg.norm(r_loss_c) * np.linalg.norm(r_ndcg_c))
    rho = float((r_loss_c @ r_ndcg_c) / denom) if denom > 0.0 else 0.0
    min_loss_idx = int(np.argmin(losses))
    shortfall = float(np.max(ndcgs) - ndcgs[min_loss_idx])
    return {
        "spearman_rho": rho,
        "shortfall": shortfall,
        "min_loss_index": min_loss_idx,
        "passed": bool(rho <= -0.5 and shortfall <= 0.01),
    }
