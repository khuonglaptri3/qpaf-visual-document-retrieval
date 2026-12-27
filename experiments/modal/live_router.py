"""Live EN->FR margin routing to Qwen4B (Report §3.6, §4.6)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
import time

from qpaf.rerank import RERANKER_SPECS, TOP_K, interpolate_scores, select_top_k
from qpaf.routing import score_margin

MODAL_SPEC = {
    "app_name": "qpaf-live-router",
    "gpu": "L4",
    "report_section": "§3.6, §4.6",
    "default_lambda": 0.8,
    "frozen_thresholds": {"static": 0.139371, "qpaf_sa": 0.138786},
    "archive_reference": "64653974415b4a492ae66be3394f5bb3b5179c30:docs/reports/tasks/qpaf-router-live-20261210/evidence/modal_live_router.py",
}


def should_route(first_scores: Sequence[float], threshold: float) -> bool:
    """Route if the highest two first-stage scores are closer than the threshold."""
    return score_margin(first_scores) < threshold


def run_routed_query(
    query: str,
    retrieve: Callable[[str], tuple[Sequence[str], Sequence[str], Sequence[float]]],
    score_qwen: Callable[[Sequence[tuple[str, str]]], Sequence[float]],
    *,
    threshold: float,
    lam: float = 0.8,
    top_k: int = TOP_K,
    synchronize: Callable[[], None] | None = None,
) -> dict:
    """Time raw query to final ranking with preloaded retrieval and Qwen callbacks.

    The retriever returns aligned page IDs, OCR texts, and first-stage scores.
    Pass the device synchronizer for asynchronous GPU work.
    """
    if synchronize is not None:
        synchronize()
    started = time.perf_counter()
    page_ids, page_texts, first_scores = retrieve(query)
    if len(page_ids) != len(page_texts) or len(page_ids) != len(first_scores):
        raise ValueError("Candidates must have aligned IDs, OCR texts, and first-stage scores")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")

    called = bool(len(page_ids)) and should_route(first_scores, threshold)
    if called:
        shortlist = select_top_k(page_ids, first_scores, k=top_k)
        pairs = [(query, page_texts[i]) for i in shortlist]
        qwen_scores = dict(zip(shortlist, score_qwen(pairs), strict=True))
        final = interpolate_scores(first_scores, page_ids, qwen_scores, lam=lam, k=top_k).tolist()
    else:
        final = list(first_scores)
    ranked_page_ids = [page_ids[i] for i in select_top_k(page_ids, final, k=len(page_ids))]

    if synchronize is not None:
        synchronize()
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return {
        "called_qwen": called, "final_scores": final, "ranked_page_ids": ranked_page_ids,
        "latency_ms": elapsed_ms,
    }


def build_modal_app():
    """Construct the shortlist-only Modal app for direct scoring."""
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
        top_k: int = TOP_K,
    ) -> dict:
        """Time routing of supplied candidates, including Qwen model load when called."""
        import sys
        import torch

        sys.path.insert(0, "/root/src")
        from qpaf.rerank import score_pairs_qwen

        spec = RERANKER_SPECS["qwen3-reranker-4b"]

        def score(pairs):
            return score_pairs_qwen(pairs, model_id=spec["model_id"], revision=spec.get("revision"))

        return run_routed_query(
            query, lambda _: (page_ids, page_texts, first_scores), score,
            threshold=threshold, lam=lam, top_k=top_k, synchronize=torch.cuda.synchronize,
        )

    return app
