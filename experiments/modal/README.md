# Modal GPU Workers

Consolidated cloud GPU workers used to generate the cached retrieval scores, trained gates, reranker scores, and live L4 latency measurements reported in Chapter 4.

| Worker | Report Section | Role |
|---|---|---|
| `stage1_extract.py` | §3.2, §4.3 | Extract BM25, BGE-M3, and ColQwen2.5 Stage-1 candidate scores |
| `train_gates.py` | §3.4, §4.3–4.4 | Train QPAF, QARF, QPAF-SA, and QARF-SA fusion gates across seeds |
| `rerank_scores.py` | §3.5, §4.4–4.5 | Score top-20 query-OCR shortlists with Qwen3-Reranker-4B on NVIDIA L4 |
| `live_router.py` | §3.6, §4.6 | Measure live EN→FR selective routing latency and quality on NVIDIA L4 |
| `heaven_online.py` | §4.7 | Run protocol-matched online HEAVEN retrieval on ViDoSeek TEST-172 (NVIDIA L4) |

> **Note:** Running these workers requires a configured Modal account (`pip install -e ".[modal]"` and `modal token new`). Offline verification of all report tables does **not** require Modal or a GPU; run `python experiments/obj*.py` or `python -m unittest discover -s tests -v`.
