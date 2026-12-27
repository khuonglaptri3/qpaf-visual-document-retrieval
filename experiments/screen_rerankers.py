"""Convert live screening backend readouts to scores for the same OCR shortlist."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike

# The archived Kev adapter already computes the scalar score via the official Noul API.
KEV_ARCHIVE = "63bf8ce51ed83cff26b74f1362ae6a91368642b3:src/qpaf/jev/backends.py"

READOUT_COLUMNS = {
    "kev-0.8b": ("P(false)", "P(true)"),
    "nano-jev": ("irrelevant", "partial", "direct"),
    "rsi-jev-2b": ("irrelevant", "relevant"),
    "kalm-reranker-nano": ("relevance",),
    "kalm-reranker-small": ("relevance",),
}


def score_screening_pairs(
    backend: str,
    pairs: Sequence[tuple[str, str]],
    readout: Callable[[Sequence[tuple[str, str]]], ArrayLike],
) -> list[float]:
    """Score (query, OCR text) pairs using an initialized model callback.

    The callback returns CPU values in pair order and arranges the columns as listed
    above. Nano-Jev and RSI-Jev return logits, Kev returns unrounded Noul probabilities,
    and each KaLM backend returns one scalar decoder score per pair.
    """
    if backend not in READOUT_COLUMNS:
        raise ValueError(f"Unknown screening backend {backend!r}")
    if not pairs:
        return []

    values = np.asarray(readout(pairs), dtype=np.float64)
    width = len(READOUT_COLUMNS[backend])
    shape = (len(pairs),) if width == 1 else (len(pairs), width)
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError(f"{backend} requires finite readouts of shape {shape}")

    if width == 1:
        return values.tolist()
    if backend == "kev-0.8b":
        if ((values < 0) | (values > 1)).any():
            raise ValueError("Kev Noul probabilities must lie in [0, 1]")
        return values[:, 1].tolist()

    exp_logits = np.exp(values - values.max(axis=1, keepdims=True))
    probabilities = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    if backend == "nano-jev":
        return (probabilities[:, 2] + 0.5 * probabilities[:, 1]).tolist()
    return probabilities[:, 1].tolist()
