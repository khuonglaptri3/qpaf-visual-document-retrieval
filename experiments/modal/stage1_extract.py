"""Modal GPU worker for Stage-1 three-channel retrieval extraction (Report §3.2, §4.3).

Extracts BM25 (OCR lexical), BGE-M3 (OCR dense), and ColQwen2.5 (visual MaxSim) scores
over a page corpus without reading qrels.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

from qpaf.features import bm25_scores

MODAL_SPEC = {
    "app_name": "qpaf-stage1-extract",
    "gpu": "L4",
    "report_section": "§3.2, §4.3",
    "channels": ("bm25", "BAAI/bge-m3", "vidore/colqwen2.5-v0.2"),
    "archive_reference": "archive/full-research-history:docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/modal_stage1_extract.py",
}


def compute_lexical_channel(queries: Sequence[str], page_texts: Sequence[str]) -> list[list[float]]:
    """Compute Stage-1 BM25 scores locally or inside a Modal container."""
    return bm25_scores(queries, page_texts, k1=1.2, b=0.75).tolist()


def build_modal_app():
    """Construct the Modal App lazily so CPU-only environments can import this module."""
    import modal

    repo_src = Path(__file__).resolve().parents[2] / "src"
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("numpy>=1.26", "torch>=2.5", "transformers>=4.48", "sentence-transformers>=3.0", "colpali-engine>=0.3")
        .add_local_dir(str(repo_src), remote_path="/root/src")
    )
    app = modal.App(MODAL_SPEC["app_name"], image=image)

    @app.function(gpu=MODAL_SPEC["gpu"], timeout=1800)
    def score_stage1_text_channels(queries: list[str], page_texts: list[str], batch_size: int = 32) -> dict:
        import sys

        sys.path.insert(0, "/root/src")
        from sentence_transformers import SentenceTransformer
        from qpaf.features import bm25_scores as run_bm25

        bm25 = run_bm25(queries, page_texts, k1=1.2, b=0.75).tolist()
        dense_model = SentenceTransformer("BAAI/bge-m3", device="cuda")
        q_emb = dense_model.encode(queries, batch_size=batch_size, normalize_embeddings=True)
        p_emb = dense_model.encode(page_texts, batch_size=batch_size, normalize_embeddings=True)
        dense = (q_emb @ p_emb.T).tolist()
        return {"bm25": bm25, "bge_m3": dense}

    return app
