"""Modal GPU worker for live EN->FR selective routing to Qwen4B (Report §3.6, §4.6).

Computes query margin ``d(q) = S_(1) - S_(2)`` via ``qpaf.routing.score_margin`` and invokes
Qwen3-Reranker-4B only when ``d(q) < tau``, timing each warm request on NVIDIA L4.
"""
from __future__ import annotations

from pathlib import Path

from qpaf.rerank import RERANKER_SPECS, interpolate_scores, select_top_k
from qpaf.routing import score_margin

MODAL_SPEC = {
    "app_name": "qpaf-live-router",
    "gpu": "L4",
    "report_section": "§3.6, §4.6",
    "default_lambda": 0.8,
    "frozen_thresholds": {"static": 0.139371, "qpaf_sa": 0.138786},
    "archive_reference": "archive/full-research-history:docs/reports/tasks/qpaf-router-live-20261210/evidence/modal_live_router.py",
}


def should_route(first_scores: list[float], threshold: float) -> bool:
    """Return True iff query score margin ``d(q) < threshold`` (§3.6.1)."""
    return score_margin(first_scores) < threshold


def build_modal_app():
    """Construct the Modal App lazily so CPU-only environments can import this module."""
    import modal

    repo_src = Path(__file__).resolve().parents[2] / "src"
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("numpy>=1.26", "torch>=2.5", "transformers>=4.48")
        .add_local_dir(str(repo_src), remote_path="/root/src")
    )
    app = modal.App(MODAL_SPEC["app_name"], image=image)

    @app.function(gpu=MODAL_SPEC["gpu"], timeout=1800)
    def run_live_query(
        query: str,
        page_ids: list[str],
        page_texts: list[str],
        first_scores: list[float],
        *,
        threshold: float,
        lam: float = 0.8,
        top_k: int = 20,
    ) -> dict:
        import sys
        import time
        import torch

        sys.path.insert(0, "/root/src")
        from qpaf.rerank import score_pairs_qwen

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        called = should_route(first_scores, threshold)
        if called:
            top = select_top_k(page_ids, first_scores, k=top_k)
            pairs = [(query, page_texts[i]) for i in top]
            spec = RERANKER_SPECS["qwen3-reranker-4b"]
            qwen_vals = score_pairs_qwen(pairs, model_id=spec["model_id"], revision=spec.get("revision"))
            final = interpolate_scores(first_scores, page_ids, dict(zip(top, qwen_vals)), lam=lam, k=top_k).tolist()
        else:
            final = list(first_scores)
        torch.cuda.synchronize()
        return {"called_qwen": called, "final_scores": final, "latency_ms": (time.perf_counter() - t0) * 1000.0}

    return app
