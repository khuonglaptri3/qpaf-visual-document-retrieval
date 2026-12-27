"""Differentiable Top-KD for a BGE student and a fixed Qwen teacher shortlist."""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def torch_top_kd_loss(
    student_logits: torch.Tensor,
    teacher_scores: Sequence[float] | torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Compute T² KL(teacher || student) over one aligned shortlist."""
    import torch
    from torch.nn import functional as F

    student = student_logits.double()
    teacher = torch.as_tensor(teacher_scores, dtype=student.dtype, device=student.device).detach()
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if student.ndim != 1 or teacher.shape != student.shape or student.numel() == 0:
        raise ValueError("Student and teacher must share a nonempty one-dimensional shortlist")
    if not torch.isfinite(student).all() or not torch.isfinite(teacher).all():
        raise ValueError("Student logits and teacher scores must be finite")

    student_log_probs = F.log_softmax((student - student.max()) / temperature, dim=0)
    teacher_probs = F.softmax((teacher - teacher.max()) / temperature, dim=0)
    return F.kl_div(student_log_probs, teacher_probs, reduction="sum") * temperature ** 2


def train_bge_top_kd_step(
    model,
    tokenizer,
    optimizer: torch.optim.Optimizer,
    query: str,
    shortlist: Sequence[tuple[str, float]],
    *,
    temperature: float = 1.0,
    max_length: int = 512,
) -> float:
    """Update the BGE encoder on one training query.

    Each shortlist entry pairs OCR text with its frozen Qwen yes-minus-no logit.
    """
    if not shortlist:
        raise ValueError("Training requires a nonempty shortlist")

    pages, teacher_scores = zip(*shortlist)
    encoded = tokenizer(
        [query] * len(pages), list(pages), padding=True, truncation=True,
        max_length=max_length, return_tensors="pt",
    )
    device = next(model.parameters()).device
    inputs = {name: tensor.to(device) for name, tensor in encoded.items()}

    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(**inputs).logits
    if logits.shape != (len(pages), 1):
        raise ValueError("BGE must return one classifier logit per pair")

    loss = torch_top_kd_loss(logits[:, 0], teacher_scores, temperature)
    loss.backward()
    optimizer.step()
    return loss.detach().item()
