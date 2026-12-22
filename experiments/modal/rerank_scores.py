"""Modal GPU worker for OCR-based top-20 shortlist reranking (Report §3.5, §4.4–4.5).

Uses ``qpaf.rerank.{score_pairs_bge, score_pairs_qwen, RERANKER_SPECS}`` on NVIDIA L4.
"""
from __future__ import annotations

from pathlib import Path

from qpaf.rerank import RERANKER_SPECS

MODAL_SPEC = {
    "app_name": "qpaf-rerank-scores",
    "gpu": "L4",
    "report_section": "§3.5, §4.4–4.5",
    "models": ("bge-reranker-v2-m3", "qwen3-reranker-4b"),
    "archive_reference": "archive/full-research-history:docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/modal_qwen_score.py",
}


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
    def score_shortlist(
        pairs: list[tuple[str, str]],
        backend: str = "qwen3-reranker-4b",
        batch_size: int = 4,
        max_length: int = 2048,
    ) -> dict:
        import sys
        import time
        import torch

        sys.path.insert(0, "/root/src")
        from qpaf.rerank import score_pairs_bge, score_pairs_qwen

        spec = RERANKER_SPECS[backend]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if backend == "bge-reranker-v2-m3":
            scores = score_pairs_bge(pairs, model_id=spec["model_id"], batch_size=batch_size, max_length=max_length)
        elif backend in ("qwen3-reranker-4b", "qwen3-reranker-0.6b"):
            scores = score_pairs_qwen(
                pairs,
                model_id=spec["model_id"],
                revision=spec.get("revision"),
                batch_size=batch_size,
                max_length=max_length,
            )
        else:
            raise ValueError(f"Unsupported backend for direct Modal scoring: {backend!r}")
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {"backend": backend, "scores": scores, "elapsed_ms": elapsed_ms}

    return app
