"""Modal worker for training QPAF, QARF, QPAF-SA, and QARF-SA fusion gates (Report §3.4, §4.3–4.4).

Uses ``qpaf.features.build_features`` and ``qpaf.fusion.{FusionGate, AnchoredFusionGate}``
directly so training and offline evaluation share one implementation.
"""
from __future__ import annotations

from pathlib import Path

from qpaf.fusion import AnchoredFusionGate, FusionGate

MODAL_SPEC = {
    "app_name": "qpaf-train-gates",
    "gpu": "L4",
    "report_section": "§3.4, §4.3–4.4",
    "default_seeds": (20260820, 20260821, 20260822),
    "archive_reference": "archive/full-research-history:docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/modal_train_gates.py",
}


def make_gate(kind: str, granularity: str, *, anchor=(0.0, 0.1, 0.9), seed: int = 20260820):
    """Instantiate a fusion gate matching Report §3.3–3.4."""
    if kind == "original":
        return FusionGate(granularity=granularity, seed=seed)
    if kind == "anchored":
        return AnchoredFusionGate(anchor=anchor, granularity=granularity)
    raise ValueError(f"Unsupported gate kind: {kind!r}")


def build_modal_app():
    """Construct the Modal App lazily so CPU-only environments can import this module."""
    import modal

    repo_src = Path(__file__).resolve().parents[2] / "src"
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("numpy>=1.26", "torch>=2.5")
        .add_local_dir(str(repo_src), remote_path="/root/src")
    )
    app = modal.App(MODAL_SPEC["app_name"], image=image)

    @app.function(gpu=MODAL_SPEC["gpu"], timeout=1800)
    def train_single_gate(
        raw_scores: list,
        query_texts: list[str],
        page_ids: list[list[str]],
        labels: list[list[int]],
        *,
        kind: str = "anchored",
        granularity: str = "page",
        anchor: tuple[float, float, float] = (0.0, 0.1, 0.9),
        epochs: int = 20,
        lr: float = 1e-2,
        seed: int = 20260820,
    ) -> dict:
        import sys
        import numpy as np
        import torch

        sys.path.insert(0, "/root/src")
        from qpaf.features import build_features

        batch = build_features(np.asarray(raw_scores, dtype=np.float64), query_texts, page_ids)
        gate = make_gate(kind, granularity, anchor=anchor, seed=seed)
        module = gate.to_torch_module().cuda()
        values = torch.from_numpy(batch.values).cuda()
        scores = torch.from_numpy(batch.scores).cuda()
        mask = torch.from_numpy(batch.mask).cuda()
        y = torch.tensor(labels, dtype=torch.long, device="cuda")

        opt = torch.optim.Adam(module.parameters(), lr=lr)
        last_loss = 0.0
        for _ in range(epochs):
            opt.zero_grad()
            _, fused = module(values, scores, mask)
            # Multi-positive listwise cross-entropy (§3.4)
            tau = torch.exp(module.log_tau.clamp(-6.907755, 0.0)) if hasattr(module, "log_tau") else 1.0
            logits = fused / tau
            log_z = torch.logsumexp(logits.masked_fill(~mask, float("-inf")), dim=1)
            log_pos = torch.logsumexp(logits.masked_fill(~(mask & (y == 1)), float("-inf")), dim=1)
            loss = (log_z - log_pos).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(module.parameters(), 5.0)
            opt.step()
            last_loss = float(loss.item())
        return {"kind": kind, "granularity": granularity, "seed": seed, "final_loss": last_loss}

    return app
