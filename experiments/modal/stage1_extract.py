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
    processor.image_processor.max_pixels = processor.image_processor.size["longest_edge"] = 200704
    processor.image_processor.min_pixels = processor.image_processor.size["shortest_edge"] = 3136
    base = ColQwen2_5.from_pretrained(
        COLQWEN_BASE_ID,
        revision=COLQWEN_BASE_REVISION,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": device},
    )
    model = PeftModel.from_pretrained(base, COLQWEN_ADAPTER_ID, revision=COLQWEN_ADAPTER_REVISION).eval()
    return processor, model


def _visual_array(vectors: Any):
    # The archived shards contain bfloat16 tensors, which NumPy cannot read directly.
    if hasattr(vectors, "detach"):
        return vectors.detach().float().cpu().numpy()
    return vectors


def compute_visual_channel(
    queries: Sequence[str],
    page_images: Sequence[Any] | None = None,
    *,
    page_vectors: Sequence[Any] | None = None,
    query_vectors: Sequence[Any] | None = None,
    batch_size: int = 4,
    device: str = "cuda",
) -> list[list[float]]:
    """Score one MaxSim value per query-page pair with images or unpadded vectors.

    Precompute both page and query vectors to score locally without loading the model.
    """
    if (page_images is None) == (page_vectors is None):
        raise ValueError("Provide either page_images or page_vectors")
    if query_vectors is not None and len(queries) != len(query_vectors):
        raise ValueError("Provide one precomputed vector matrix per query")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    page_arrays = [_visual_array(vec) for vec in page_vectors] if page_vectors is not None else []
    query_arrays = [_visual_array(vec) for vec in query_vectors] if query_vectors is not None else []
    if page_images is not None or query_vectors is None:
        import torch

        processor, model = load_colqwen25(device=device)
        with torch.inference_mode():
            if page_images is not None:
                for start in range(0, len(page_images), batch_size):
                    tokens = processor.process_images(list(page_images[start:start + batch_size])).to(device)
                    page_arrays.extend(_visual_array(vec[vec.abs().sum(-1) > 0]) for vec in model(**tokens))
            if query_vectors is None:
                for query in queries:
                    tokens = processor.process_queries([query]).to(device)
                    vec = model(**tokens)[0]
                    query_arrays.append(_visual_array(vec[vec.abs().sum(-1) > 0]))

    return [[maxsim_score(query, page) for page in page_arrays] for query in query_arrays]


def score_stage1_text_channels(queries: list[str], page_texts: list[str], batch_size: int = 32) -> dict:
    return {
        "bm25": compute_lexical_channel(queries, page_texts),
        "bge_m3": compute_dense_channel(queries, page_texts, batch_size=batch_size),
    }


def score_stage1_visual_channel(
    queries: list[str],
    image_bytes_list: list[bytes] | None = None,
    batch_size: int = 4,
    *,
    page_vectors: Sequence[Any] | None = None,
    query_vectors: Sequence[Any] | None = None,
) -> dict:
    """Score ordered pages from serialized image bytes or precomputed embeddings."""
    if image_bytes_list is None:
        return {"colqwen25": compute_visual_channel(
            queries, page_vectors=page_vectors, query_vectors=query_vectors, batch_size=batch_size,
        )}

    from contextlib import ExitStack
    from io import BytesIO
    from PIL import Image

    with ExitStack() as stack:
        images = []
        for raw in image_bytes_list:
            with Image.open(BytesIO(raw)) as image:
                images.append(stack.enter_context(image.convert("RGB")))
        return {"colqwen25": compute_visual_channel(
            queries, images, page_vectors=page_vectors, query_vectors=query_vectors, batch_size=batch_size,
        )}


# --- Modal L4 Cloud Entrypoint ---
def build_modal_app():
    """Construct the Modal App lazily so CPU-only environments can import this module."""
    import modal

    repo = Path(__file__).resolve().parents[2]
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            "numpy>=1.26", "torch==2.7.1", "torchvision==0.22.1",
            "transformers==4.53.3", "sentence-transformers==3.4.1",
            "colpali-engine==0.3.12", "peft==0.16.0", "huggingface-hub==0.34.4", "Pillow==11.3.0",
        )
        .env({"PYTHONPATH": "/root/src:/root"})
        .add_local_dir(str(repo / "src"), remote_path="/root/src")
        .add_local_dir(str(repo / "experiments"), remote_path="/root/experiments")
    )
    app = modal.App(MODAL_SPEC["app_name"], image=image)
    app.function(gpu=MODAL_SPEC["gpu"], timeout=1800)(score_stage1_text_channels)
    app.function(gpu=MODAL_SPEC["gpu"], timeout=1800)(score_stage1_visual_channel)
    return app
