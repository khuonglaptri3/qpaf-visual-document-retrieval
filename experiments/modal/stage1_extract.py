"""Stage-1 three-channel retrieval extraction: BM25, BGE-M3, and ColQwen2.5 (Report §2.2–§2.3, §3.2).

Structured as 3 symmetric channel functions so each channel's initialization and scoring rule
can be inspected directly:
  1. compute_lexical_channel() — BM25 on OCR text (CPU/GPU)
  2. compute_dense_channel()   — BGE-M3 dense cosine on OCR text (GPU)
  3. compute_visual_channel()  — ColQwen2.5 late-interaction MaxSim on page images (GPU)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from qpaf.features import bm25_scores, dense_cosine_score, maxsim_score

# Pinned Stage-1 channel models matching Report §2.2–§2.3 & §3.2
BGE_MODEL_ID = "BAAI/bge-m3"
BGE_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
COLQWEN_BASE_ID = "vidore/colqwen2.5-base"
COLQWEN_BASE_REVISION = "92908120384b7a2110c5beda3ab29cbdb2c08e49"
COLQWEN_ADAPTER_ID = "vidore/colqwen2.5-v0.2"
COLQWEN_ADAPTER_REVISION = "dcbe8d9cede518bce830488364ba0e40c873645b"

MODAL_SPEC = {
    "app_name": "qpaf-stage1-extract",
    "gpu": "L4",
    "report_section": "§3.2, §4.3",
    "channels": ("bm25", BGE_MODEL_ID, COLQWEN_ADAPTER_ID),
    "archive_reference": "archive/full-research-history:docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/modal_stage1_extract.py",
}


# --- Channel 1: Lexical BM25 on page OCR (§2.2) ---
def compute_lexical_channel(queries: Sequence[str], page_texts: Sequence[str]) -> list[list[float]]:
    """Score (queries, OCR page texts) with positive-IDF BM25 (k1=1.2, b=0.75)."""
    return bm25_scores(queries, page_texts, k1=1.2, b=0.75).tolist()


# --- Channel 2: Dense BGE-M3 on page OCR (§2.3.1) ---
def compute_dense_channel(
    queries: Sequence[str],
    page_texts: Sequence[str],
    *,
    batch_size: int = 32,
    device: str = "cuda",
) -> list[list[float]]:
    """Load pinned BGE-M3, encode unit embeddings, and compute dense cosine scores."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(BGE_MODEL_ID, revision=BGE_REVISION, device=device)
    q_embs = model.encode(list(queries), batch_size=batch_size, normalize_embeddings=True)
    p_embs = model.encode(list(page_texts), batch_size=batch_size, normalize_embeddings=True)
    return [dense_cosine_score(q_vec, p_embs).tolist() for q_vec in q_embs]


# --- Channel 3: Visual ColQwen2.5 MaxSim on page images (§2.3.2) ---
def load_colqwen25(device: str = "cuda") -> tuple[Any, Any]:
    """Initialize pinned ColQwen2.5 base + v0.2 LoRA adapter and processor."""
    import torch
    from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor
    from peft import PeftModel

    processor = ColQwen2_5_Processor.from_pretrained(COLQWEN_ADAPTER_ID, revision=COLQWEN_ADAPTER_REVISION, use_fast=False)
    processor.query_prefix = "Query: "
    processor.image_processor.max_pixels = 200704
    base = ColQwen2_5.from_pretrained(
        COLQWEN_BASE_ID,
        revision=COLQWEN_BASE_REVISION,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": device},
    )
    model = PeftModel.from_pretrained(base, COLQWEN_ADAPTER_ID, revision=COLQWEN_ADAPTER_REVISION).eval()
    return processor, model


def compute_visual_channel(
    queries: Sequence[str],
    page_images: Sequence[Any],
    *,
    batch_size: int = 4,
    device: str = "cuda",
) -> list[list[float]]:
    """Encode page images and queries into multi-vectors and score with late-interaction MaxSim."""
    import torch

    processor, model = load_colqwen25(device=device)
    page_vecs: list[Any] = []
    with torch.inference_mode():
        for start in range(0, len(page_images), batch_size):
            tokens = processor.process_images(list(page_images[start : start + batch_size])).to(device)
            for vec in model(**tokens):
                page_vecs.append(vec[vec.abs().sum(-1) > 0].float().cpu().numpy())

        scores: list[list[float]] = []
        for q in queries:
            q_tokens = processor.process_queries([q]).to(device)
            q_vec = model(**q_tokens)[0]
            q_arr = q_vec[q_vec.abs().sum(-1) > 0].float().cpu().numpy()
            scores.append([maxsim_score(q_arr, p_arr) for p_arr in page_vecs])
    return scores


# --- Modal L4 Cloud Entrypoint ---
def build_modal_app():
    """Construct the Modal App lazily so CPU-only environments can import this module."""
    import modal

    repo_src = Path(__file__).resolve().parents[2] / "src"
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            "numpy>=1.26", "torch>=2.5", "transformers>=4.48",
            "sentence-transformers>=3.0", "colpali-engine>=0.3", "peft>=0.13", "pillow>=10.0",
        )
        .add_local_dir(str(repo_src), remote_path="/root/src")
        .env({"PYTHONPATH": "/root/src"})
    )
    app = modal.App(MODAL_SPEC["app_name"], image=image)

    @app.function(gpu=MODAL_SPEC["gpu"], timeout=1800)
    def score_stage1_text_channels(queries: list[str], page_texts: list[str], batch_size: int = 32) -> dict:
        import sys

        sys.path.insert(0, "/root/src")
        return {
            "bm25": compute_lexical_channel(queries, page_texts),
            "bge_m3": compute_dense_channel(queries, page_texts, batch_size=batch_size),
        }

    @app.function(gpu=MODAL_SPEC["gpu"], timeout=1800)
    def score_stage1_visual_channel(queries: list[str], image_bytes_list: list[bytes], batch_size: int = 4) -> dict:
        import io
        import sys
        from PIL import Image

        sys.path.insert(0, "/root/src")
        images = [Image.open(io.BytesIO(raw)).convert("RGB") for raw in image_bytes_list]
        try:
            return {"colqwen25": compute_visual_channel(queries, images, batch_size=batch_size)}
        finally:
            for img in images:
                img.close()

    return app
