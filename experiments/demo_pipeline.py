"""Short runnable end-to-end demo: Stage-1 QPAF (best_checkpoint.pt) -> Stage-2 (+2) -> Max-Pool.

Run with zero arguments:
    python experiments/demo_pipeline.py
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qpaf.features import bm25_scores, build_features
from qpaf.fusion import FusionGate
from qpaf.rerank import aggregate_document_scores, interpolate_scores, select_top_k

CKPT = ROOT / "checkpoints" / "best_checkpoint.pt"


def main() -> None:
    query = "annual revenue chart 2024"
    pages = ["report_1", "report_2", "slides_1", "slides_2"]
    ocr_texts = [
        "Annual report 2024 overview title page",
        "Total annual revenue 2024 reached 14 billion chart",
        "Company overview and team introduction",
        "Revenue summary table and 2024 financial highlights",
    ]

    # 1. Stage-1 three-channel scores: BM25 (computed live) + BGE-M3 + ColQwen2.5
    s_bm25 = bm25_scores([query], ocr_texts)[0]
    s_dense = np.array([0.42, 0.86, 0.25, 0.78])
    s_visual = np.array([15.2, 14.8, 7.1, 11.4])
    raw = np.stack([s_bm25, s_dense, s_visual], axis=1)[None, :, :]  # [1, 4, 3]

    # 2. Build 13 features & score with trained QPAF best_checkpoint.pt
    batch = build_features(raw, [query], [pages])
    gate = FusionGate.from_checkpoint(CKPT)
    out = gate.forward(batch)
    s1 = out.scores[0]

    print(f"Query: {query!r}")
    print("\n--- Stage 1: QPAF (best_checkpoint.pt, 42 params) ---")
    for p, w, sc in zip(pages, out.weights[0], s1):
        print(f"  {p:10s} | w=[BM25:{w[0]:.3f}, BGE:{w[1]:.3f}, ColQwen:{w[2]:.3f}] | S_g={sc:.4f}")

    # 3. Stage 2: Top-3 shortlist + OCR reranker interpolation (+2 offset)
    top = select_top_k(pages, s1, k=3)
    print("\nTop-3 Shortlist -> Stage 2:", [pages[i] for i in top])
    rerank_logits = {top[0]: 1.1, top[1]: 6.4, top[2]: -1.8}
    s2 = interpolate_scores(s1, pages, rerank_logits, lam=0.8, k=3)
    print("\n--- Stage 2: After OCR Rerank (Top-3 in [2, 3], rest in [0, 1]) ---")
    for i in select_top_k(pages, s2, k=len(pages)):
        print(f"  {pages[i]:10s} | S_final={s2[i]:.4f}")

    # 4. Document-level Max-Pool (ViMDoc protocol)
    docs, doc_scores = aggregate_document_scores(pages, s2)
    print("\n--- Document Max-Pool ---")
    for d, sc in zip(docs, doc_scores):
        print(f"  {d:10s} | S_doc={sc:.4f}")


if __name__ == "__main__":
    main()
