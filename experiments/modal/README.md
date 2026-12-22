# Modal GPU Workers

Clean, self-contained Modal GPU worker modules aligned with `src/qpaf/` for cloud execution on NVIDIA L4 GPUs.

| Worker | Report Section | Role | Archived Historical Run Script |
|---|---|---|---|
| `stage1_extract.py` | §3.2, §4.3 | Extract BM25 & BGE-M3 / ColQwen2.5 Stage-1 scores | `archive/full-research-history:docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/modal_stage1_extract.py` |
| `train_gates.py` | §3.4, §4.3–4.4 | Train `FusionGate` / `AnchoredFusionGate` on GPU | `archive/full-research-history:docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/modal_train_gates.py` |
| `rerank_scores.py` | §3.5, §4.4–4.5 | Score top-20 query-OCR shortlists (BGE / Qwen4B) on L4 | `archive/full-research-history:docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/modal_qwen_score.py` |
| `live_router.py` | §3.6, §4.6 | Live score-margin selective routing (`d(q) < τ*`) on L4 | `archive/full-research-history:docs/reports/tasks/qpaf-router-live-20261210/evidence/modal_live_router.py` |
| `heaven_online.py` | §4.7 | Warm online L4 latency & cost benchmarking wrapper | `research/heaven-vidoseek-test172-20261210:docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/modal_heaven_worker.py` |

## Notes

- **Self-contained on `main`:** Every module here imports only stdlib, `src/qpaf/`, and lazy `modal` inside `build_modal_app()` (no dependency on archived sprint files).
- **Exact historical orchestration harnesses:** The original multi-thousand-line cloud harnesses (including Modal volume locking, Williams 8x8 schedules, and HEAVEN DLA/DSE index builders) are preserved verbatim at the archive branches/tags listed in the right-hand column.
- **Offline verification:** Verifying Tables 4.1–4.7 does **not** require Modal or a GPU; run `python experiments/obj*.py` or `python -m unittest discover -s tests -v`.
