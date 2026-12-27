"""Score fusion baselines, QPAF/QARF/QPAF-SA gates, and ranking losses (§3.3–§3.4)."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np

from .features import FEATURE_NAMES, FeatureBatch, minmax_normalize, validate_mask

LOG_TAU_BOUNDS: tuple[float, float] = (math.log(1e-3), 0.0)


@dataclass(frozen=True)
class FusionOutput:
    weights: np.ndarray  # [batch, candidates, 3]
    scores: np.ndarray   # [batch, candidates]


@dataclass(frozen=True)
class PairwiseLoss:
    loss: float
    valid_queries: int
    skipped_queries: int
    pairs: int


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - np.max(z, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def _logsumexp(x: np.ndarray) -> float:
    m = float(np.max(x))
    return m + float(np.log(np.sum(np.exp(x - m))))


def _validate_ranking_inputs(scores, labels, mask, allowed_labels: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s, y = np.asarray(scores, dtype=np.float64), np.asarray(labels, dtype=np.int64)
    m = validate_mask(mask, s.shape)
    if s.ndim != 2 or y.shape != s.shape or not np.isfinite(s[m]).all() or not np.isin(y[m], allowed_labels).all():
        raise ValueError("scores/labels must align as finite [B, N] with valid labels")
    return s, y, m


def simplex_grid(denominator: int = 10) -> list[tuple[float, float, float]]:
    """66-point 3-channel simplex weight grid ``(a/10, b/10, c/10)`` (§3.3.3)."""
    if isinstance(denominator, bool) or not isinstance(denominator, int) or denominator < 1:
        raise ValueError("denominator must be a positive integer")
    return [(a / denominator, b / denominator, (denominator - a - b) / denominator)
            for a in range(denominator + 1) for b in range(denominator - a + 1)]


def combsum_scores(raw_scores: np.ndarray) -> np.ndarray:
    """Equal-weight CombSUM baseline ``(s_1 + s_2 + s_3) / 3`` (§2.4)."""
    return minmax_normalize(raw_scores).mean(axis=-1)


def rrf_scores(raw_scores: np.ndarray, page_ids: Sequence[str], k0: int = 60) -> np.ndarray:
    """Reciprocal Rank Fusion ``sum_m 1 / (k0 + r_m)`` with ``k0=60`` (§2.4, §3.3.4)."""
    raw = np.asarray(raw_scores, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 3 or len(page_ids) != raw.shape[0] or k0 <= 0:
        raise ValueError("raw_scores [N, 3], aligned page_ids, and k0 > 0 are required")
    out = np.zeros(raw.shape[0], dtype=np.float64)
    for ch in range(3):
        for rank_i, idx in enumerate(sorted(range(raw.shape[0]), key=lambda i: (-float(raw[i, ch]), page_ids[i])), start=1):
            out[idx] += 1.0 / (k0 + rank_i)
    return out


def static_scores(raw_scores: np.ndarray, weights: Sequence[float]) -> np.ndarray:
    """Static linear fusion ``sum_m w_m^0 · s_m`` (§3.3.3)."""
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != (3,) or not np.isfinite(w).all() or (w < 0).any() or not math.isclose(float(w.sum()), 1.0, abs_tol=1e-9):
        raise ValueError("weights must be three finite non-negative numbers summing to 1")
    return minmax_normalize(raw_scores) @ w


def fit_static_weights(queries: Sequence[Mapping], denominator: int = 10) -> dict:
    """Pick the static weight vector maximizing mean training nDCG@10 (§3.3.3)."""
    if not queries:
        raise ValueError("queries must be non-empty")
    grid = simplex_grid(denominator)
    best_w, best_ndcg = grid[0], -math.inf
    for w in grid:
        total = 0.0
        for q in queries:
            s = static_scores(q["raw_scores"], w)
            order = sorted(range(len(q["page_ids"])), key=lambda i: (-float(s[i]), q["page_ids"][i]))[:10]
            ideal = sum(1.0 / math.log2(i + 2) for i in range(min(10, int(q["relevant_total"]))))
            dcg = sum(float(q["labels"][idx]) / math.log2(r + 2) for r, idx in enumerate(order))
            total += (dcg / ideal) if ideal > 0 else 0.0
        mean_ndcg = total / len(queries)
        if mean_ndcg > best_ndcg + 1e-12:
            best_w, best_ndcg = w, mean_ndcg
    return {"weights": best_w, "train_ndcg_at_10": best_ndcg, "grid_denominator": denominator, "candidates": len(grid)}


def _fuse_batch(scores: np.ndarray, weights: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return (np.where(mask[..., None], scores, 0.0) * np.where(mask[..., None], weights, 0.0)).sum(axis=-1)


def _linear_logits(values: np.ndarray, mask: np.ndarray, W: np.ndarray, b: np.ndarray, granularity: str) -> np.ndarray:
    x = np.where(mask[..., None], values, 0.0)
    if granularity == "query":
        q_mean = x.sum(axis=1) / mask.sum(axis=1, keepdims=True)
        return np.broadcast_to((q_mean @ W.T + b)[:, None, :], (values.shape[0], values.shape[1], 3))
    return x @ W.T + b


class FusionGate:
    """Original 42-parameter linear gate for QPAF (page) and QARF (query) (§3.3.1–§3.3.2)."""

    def __init__(self, granularity: str = "page", *, temperature: float = 1.0, seed: int = 20260820):
        if granularity not in ("query", "page") or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("granularity must be 'query'/'page' and temperature > 0")
        self.granularity, self.temperature = granularity, float(temperature)
        rng, bound = np.random.default_rng(seed), 1.0 / math.sqrt(len(FEATURE_NAMES))
        self.weights_matrix = rng.uniform(-bound, bound, size=(3, len(FEATURE_NAMES)))
        self.bias = rng.uniform(-bound, bound, size=(3,))

    @classmethod
    def from_checkpoint(cls, path):
        """Load an original QPAF or QARF gate from its PyTorch checkpoint."""
        import torch

        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        method = checkpoint["method"]
        if (checkpoint["format"] != "qpaf-m24-checkpoint-v1"
                or method not in ("QPAF", "QARF")
                or tuple(checkpoint["feature_names"]) != FEATURE_NAMES):
            raise ValueError("Expected an original QPAF or QARF checkpoint with the standard features")
        gate = cls(granularity="page" if method == "QPAF" else "query")
        state = checkpoint["model_state"]
        weight = state["gate.weight"].numpy()
        bias = state["gate.bias"].numpy()
        if weight.shape != gate.weights_matrix.shape or bias.shape != gate.bias.shape:
            raise ValueError("Checkpoint weights do not match the fusion gate")
        gate.weights_matrix = weight.copy()
        gate.bias = bias.copy()
        return gate

    @property
    def parameter_count(self) -> int:
        return int(self.weights_matrix.size + self.bias.size)

    def forward(self, batch: FeatureBatch) -> FusionOutput:
        mask = validate_mask(batch.mask, batch.values.shape[:2])
        logits = _linear_logits(batch.values, mask, self.weights_matrix, self.bias, self.granularity)
        weights = np.where(mask[..., None], _softmax(logits / self.temperature), 0.0)
        return FusionOutput(weights=weights, scores=_fuse_batch(batch.scores, weights, mask))

    def to_torch_module(self):
        import torch
        from torch import nn

        gate = self

        class _TorchGate(nn.Module):
            def __init__(self):
                super().__init__()
                self.granularity, self.temperature = gate.granularity, gate.temperature
                self.linear = nn.Linear(len(FEATURE_NAMES), 3, dtype=torch.float64)
                with torch.no_grad():
                    self.linear.weight.copy_(torch.from_numpy(gate.weights_matrix))
                    self.linear.bias.copy_(torch.from_numpy(gate.bias))

            def forward(self, values, scores, mask):
                x = torch.where(mask[..., None], values, 0.0)
                logits = (self.linear(x.sum(1) / mask.sum(1, keepdim=True))[:, None, :].expand(-1, values.shape[1], -1)
                          if self.granularity == "query" else self.linear(x))
                w = torch.where(mask[..., None], torch.softmax(logits / self.temperature, dim=-1), 0.0)
                return w, (w * torch.where(mask[..., None], scores, 0.0)).sum(dim=-1)

        return _TorchGate()


class AnchoredFusionGate:
    """Static-anchored QPAF-SA / QARF-SA: ``w = softmax((log(w0 + ε) + Δ(x)) / T)`` (§3.4, Fig. 3.6)."""

    def __init__(self, anchor: Sequence[float], granularity: str = "page", *, epsilon: float = 1e-6, temperature: float = 1.0):
        w0 = np.asarray(anchor, dtype=np.float64)
        if (granularity not in ("query", "page") or w0.shape != (3,) or (w0 < 0).any()
                or not math.isclose(float(w0.sum()), 1.0, abs_tol=1e-9) or epsilon <= 0 or temperature <= 0):
            raise ValueError("anchor must sum to 1 with granularity query/page and positive epsilon/temperature")
        self.anchor, self.granularity, self.epsilon, self.temperature = w0, granularity, float(epsilon), float(temperature)
        self.log_anchor = np.log(w0 + self.epsilon)
        self.delta_weight = np.zeros((3, len(FEATURE_NAMES)), dtype=np.float64)
        self.delta_bias = np.zeros((3,), dtype=np.float64)
        self.log_tau = 0.0

    def clamped_log_tau(self) -> float:
        return float(min(max(self.log_tau, LOG_TAU_BOUNDS[0]), LOG_TAU_BOUNDS[1]))

    def forward(self, batch: FeatureBatch) -> FusionOutput:
        mask = validate_mask(batch.mask, batch.values.shape[:2])
        residual = _linear_logits(batch.values, mask, self.delta_weight, self.delta_bias, self.granularity)
        weights = np.where(mask[..., None], _softmax((self.log_anchor + residual) / self.temperature), 0.0)
        return FusionOutput(weights=weights, scores=_fuse_batch(batch.scores, weights, mask))

    def to_torch_module(self):
        import torch
        from torch import nn

        gate = self

        class _TorchAnchoredGate(nn.Module):
            def __init__(self):
                super().__init__()
                self.granularity, self.temperature = gate.granularity, gate.temperature
                self.register_buffer("log_anchor", torch.from_numpy(gate.log_anchor.copy()))
                self.delta = nn.Linear(len(FEATURE_NAMES), 3, dtype=torch.float64)
                with torch.no_grad():
                    self.delta.weight.copy_(torch.from_numpy(gate.delta_weight))
                    self.delta.bias.copy_(torch.from_numpy(gate.delta_bias))
                self.log_tau = nn.Parameter(torch.tensor(gate.log_tau, dtype=torch.float64))

            def forward(self, values, scores, mask):
                x = torch.where(mask[..., None], values, 0.0)
                res = (self.delta(x.sum(1) / mask.sum(1, keepdim=True))[:, None, :].expand(-1, values.shape[1], -1)
                       if self.granularity == "query" else self.delta(x))
                w = torch.where(mask[..., None], torch.softmax((self.log_anchor + res) / self.temperature, dim=-1), 0.0)
                return w, (w * torch.where(mask[..., None], scores, 0.0)).sum(dim=-1)

        return _TorchAnchoredGate()


def pairwise_logistic_loss(scores: np.ndarray, labels: np.ndarray, mask: np.ndarray) -> PairwiseLoss:
    """Query-averaged pairwise logistic loss ``log(1 + exp(S- - S+))`` (§3.4)."""
    s, y, m = _validate_ranking_inputs(scores, labels, mask, (0, 1))
    losses, pairs = [], 0
    for qi in range(s.shape[0]):
        pos, neg = s[qi, m[qi] & (y[qi] == 1)], s[qi, m[qi] & (y[qi] == 0)]
        if pos.size and neg.size:
            losses.append(float(np.logaddexp(0.0, neg[None, :] - pos[:, None]).mean()))
            pairs += int(pos.size * neg.size)
    if not losses:
        raise ValueError("No query has both a positive and a negative candidate")
    return PairwiseLoss(float(np.mean(losses)), len(losses), s.shape[0] - len(losses), pairs)


def ndcg_weighted_pairwise_loss(scores: np.ndarray, labels: np.ndarray, mask: np.ndarray, *, cutoff: int = 10) -> PairwiseLoss:
    """Rank-discount weighted pairwise logistic loss ``|d(r+) - d(r-)|`` (§3.4)."""
    s, y, m = _validate_ranking_inputs(scores, labels, mask, (-1, 0, 1))
    losses, pairs = [], 0
    for qi in range(s.shape[0]):
        active = np.flatnonzero(m[qi])
        discounts = np.zeros(s.shape[1], dtype=np.float64)
        for r, idx in enumerate(active[np.argsort(-s[qi, active], kind="stable")][:cutoff], start=1):
            discounts[idx] = 1.0 / math.log2(r + 1.0)
        pos_i, neg_i = active[y[qi, active] == 1], active[y[qi, active] == 0]
        if not (pos_i.size and neg_i.size):
            continue
        w = np.abs(discounts[pos_i][:, None] - discounts[neg_i][None, :])
        if float(w.sum()) <= 0.0:
            raise ValueError(f"Query {qi}: total rank-discount pair weight is zero")
        losses.append(float((w * np.logaddexp(0.0, s[qi, neg_i][None, :] - s[qi, pos_i][:, None])).sum() / w.sum()))
        pairs += int(pos_i.size * neg_i.size)
    if not losses:
        raise ValueError("No query has both a positive and a negative candidate")
    return PairwiseLoss(float(np.mean(losses)), len(losses), s.shape[0] - len(losses), pairs)


def listwise_loss(scores: np.ndarray, labels: np.ndarray, mask: np.ndarray, log_tau: float = 0.0) -> tuple[float, int]:
    """Multi-positive listwise cross-entropy ``-log sum_{u in G(q)} P(u | q)`` (§3.4)."""
    s, y, m = _validate_ranking_inputs(scores, labels, mask, (0, 1))
    if not math.isfinite(log_tau) or not math.isfinite(math.exp(float(log_tau))) or math.exp(float(log_tau)) <= 0.0:
        raise ValueError("log_tau must yield a finite positive temperature")
    tau = math.exp(float(log_tau))
    losses = [
        _logsumexp(s[qi, m[qi]] / tau) - _logsumexp(s[qi, m[qi] & (y[qi] == 1)] / tau)
        for qi in range(s.shape[0])
        if (m[qi] & (y[qi] == 1)).any() and (m[qi] & (y[qi] == 0)).any()
    ]
    return (float(np.mean(losses)), len(losses)) if losses else (0.0, 0)


def _average_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks, i = np.empty(len(x), dtype=np.float64), 0
    while i < len(x):
        j = i + 1
        while j < len(x) and x[order[j]] == x[order[i]]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return ranks


def loss_alignment_diagnostic(grid_losses: Sequence[float], grid_ndcgs: Sequence[float]) -> dict:
    """Spearman ρ_s and nDCG@10 shortfall across static grid points (§3.4)."""
    losses, ndcgs = np.asarray(grid_losses, dtype=np.float64), np.asarray(grid_ndcgs, dtype=np.float64)
    if losses.ndim != 1 or ndcgs.shape != losses.shape or losses.size < 2:
        raise ValueError("grid_losses and grid_ndcgs must be aligned 1D arrays of length >= 2")
    rl, rn = _average_ranks(losses), _average_ranks(ndcgs)
    rl_c, rn_c = rl - rl.mean(), rn - rn.mean()
    denom = float(np.linalg.norm(rl_c) * np.linalg.norm(rn_c))
    rho = float((rl_c @ rn_c) / denom) if denom > 0.0 else 0.0
    min_i = int(np.argmin(losses))
    shortfall = float(np.max(ndcgs) - ndcgs[min_i])
    return {"spearman_rho": rho, "shortfall": shortfall, "min_loss_index": min_i, "passed": bool(rho <= -0.5 and shortfall <= 0.01)}
