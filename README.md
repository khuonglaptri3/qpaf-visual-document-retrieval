# QPAF — Query-Page Adaptive Fusion for Visual Document Retrieval

**Project on Artificial Intelligence (POAI) — Group 01**  
**Members:** Tran Dinh Khuong (23110035) · Bui Tran Tan Phat (23110052) · Tran Huynh Xuan Thanh (23110060)  
**Instructor:** Assoc. Prof. Hoang Van Dung · **Reviewer:** PhD. Nguyen Thanh Tuan

Repository structured **1-to-1 with the final report & 22-slide presentation** so every equation, split, checkpoint, experiment, and live demo can be opened directly during Q&A.

---

## 1. Quick 22-Slide Defense Index (`23110035_23110060_23110052_TLCN.pptx`)

| Slide | Topic | Code on `main` | Key Functions / Artifacts |
|---:|---|---|---|
| **01–02** | Title & End-to-End Pipeline | [`README.md`](README.md), [`src/qpaf/`](src/qpaf/) | Overview & system flow |
| **03, 08** | 3-Channel Stage-1 Scoring (BM25, BGE-M3, ColQwen2.5) | [`src/qpaf/features.py`](src/qpaf/features.py), [`experiments/modal/stage1_extract.py`](experiments/modal/stage1_extract.py) | `bm25_scores`, `dense_cosine_score`, `maxsim_score`, `compute_lexical_channel`, `compute_dense_channel`, `load_colqwen25`, `compute_visual_channel` |
| **04, 09** | Candidate Pool (Top-200 Union, RRF Doc Expansion, Min-Max) | [`src/qpaf/features.py`](src/qpaf/features.py), [`src/qpaf/metrics.py`](src/qpaf/metrics.py) | `select_candidates`, `minmax_normalize`, `candidate_coverage` |
| **05** | Datasets, Splits (Original & Disjoint) & Protocol | [`experiments/split_vidoseek_original.py`](experiments/split_vidoseek_original.py), [`experiments/split_vidoseek.py`](experiments/split_vidoseek.py), [`src/qpaf/metrics.py`](src/qpaf/metrics.py) | `create_deterministic_splits`, `build_clean_split`, `query_metrics`, `paired_bootstrap_ci`, `check_non_inferiority`, `estimate_gpu_cost_per_1k` |
| **06, 20** | Contributions & Conclusions | [`experiments/`](experiments/), [`checkpoints/best_checkpoint.pt`](checkpoints/best_checkpoint.pt) | Offline Table 4.1–4.7 scripts + best checkpoint |
| **07** | Related Works Baselines | [`src/qpaf/fusion.py`](src/qpaf/fusion.py), [`src/qpaf/rerank.py`](src/qpaf/rerank.py) | `combsum_scores`, `rrf_scores`, `RERANKER_SPECS` |
| **10–11** | QPAF / QPAF-SA Architecture, Losses & Training | [`src/qpaf/fusion.py`](src/qpaf/fusion.py), [`experiments/modal/train_gates.py`](experiments/modal/train_gates.py), [`checkpoints/best_checkpoint.pt`](checkpoints/best_checkpoint.pt) | `simplex_grid`, `fit_static_weights`, `FusionGate`, `FusionGate.from_checkpoint`, `AnchoredFusionGate`, `pairwise_logistic_loss`, `listwise_loss`, `loss_alignment_diagnostic`, `pairwise_training_loss`, `train_gate` |
| **12** | 13 Label-Free Features `φ(q, p)` | [`src/qpaf/features.py`](src/qpaf/features.py) | `FEATURE_NAMES`, `build_features` |
| **13** | Stage 2: Top-20 OCR Reranking, 5-Fold `λ` & Max-Pool | [`src/qpaf/rerank.py`](src/qpaf/rerank.py), [`experiments/modal/rerank_scores.py`](experiments/modal/rerank_scores.py) | `select_top_k`, `interpolate_scores`, `fit_lambda`, `fit_lambda_oof`, `document_of`, `aggregate_document_scores`, `score_pairs_bge`, `score_pairs_qwen` |
| **14** | Obj. 1 & 2 Results (Tables 4.1–4.2, §4.3.3) | [`experiments/obj1_qpaf_vs_qarf.py`](experiments/obj1_qpaf_vs_qarf.py), [`experiments/obj2_qpaf_vs_static.py`](experiments/obj2_qpaf_vs_static.py) | Frozen verified JSON summaries under `results/obj1_*`, `results/obj2_*` |
| **15** | Obj. 3 Controlled Reranking Ablation (Tables 4.3–4.4) | [`experiments/controlled_rerank.py`](experiments/controlled_rerank.py), [`experiments/obj3_rerank_ablation.py`](experiments/obj3_rerank_ablation.py) | `compare_shortlists` (live cached-score arms) + frozen Table 4.3–4.4 summary |
| **16** | Online Benchmark vs. HEAVEN (Table 4.7) | [`experiments/modal/heaven_online.py`](experiments/modal/heaven_online.py), [`experiments/online_heaven_bench.py`](experiments/online_heaven_bench.py) | `benchmark_online`, `summarize_online_timings`, pinned HEAVEN CLI + frozen Table 4.7 summary |
| **17** | Obj. 4 Reranker Screening & L4 Cost (Table 4.5) | [`experiments/screen_rerankers.py`](experiments/screen_rerankers.py), [`experiments/obj4_rerank_cost.py`](experiments/obj4_rerank_cost.py) | `score_screening_pairs` (Kev / Nano-Jev / RSI-Jev / KaLM) + frozen Table 4.5 summary |
| **18** | Obj. 5 Selective Routing & Top-KD (Table 4.6) | [`src/qpaf/routing.py`](src/qpaf/routing.py), [`experiments/modal/live_router.py`](experiments/modal/live_router.py), [`src/qpaf/distillation.py`](src/qpaf/distillation.py), [`experiments/obj5_selective_routing.py`](experiments/obj5_selective_routing.py) | `score_margin`, `calibrate_margin_threshold`, `replay_budget_curve`, `RidgeGainRouter`, `run_routed_query`, `torch_top_kd_loss`, `train_bge_top_kd_step` |
| **19** | Live PDF Evidence Search Demo (§4.9) | [`src/qpaf/demo_app.py`](src/qpaf/demo_app.py), [`demo/pdf-evidence-search/`](demo/pdf-evidence-search/) | `Uploads`, `bm25_hits`, `bge_scores`, `DemoLibrary`, `run.ps1` |
| **21–22** | References & Archive | [`checkpoints/README.md`](checkpoints/README.md) | Tag `archive/full-research-history` |

> **Note:** Scripts `experiments/obj*.py` and `experiments/online_heaven_bench.py` load frozen provenance-tracked JSONs under `results/` for fast offline verification without GPU. Live training, Stage-1 extraction, reranking, routing, and HEAVEN timing live in `src/qpaf/`, `experiments/modal/`, `experiments/controlled_rerank.py`, and `experiments/screen_rerankers.py`.

---

## 2. Repository Layout

```text
qpaf-visual-document-retrieval/
├── README.md
├── pyproject.toml
├── checkpoints/
│   ├── README.md                         # Provenance for best_checkpoint.pt (Dev-171 nDCG@10 = 0.8679)
│   └── best_checkpoint.pt                # Original ViDoSeek QPAF gate (seed 20260822, epoch 20)
├── src/qpaf/                             # Core algorithms mapped 1-to-1 to Chapter 3 & §4.9
│   ├── features.py                       # BM25, BGE-M3 cosine, ColQwen2.5 MaxSim, Top-200 union & expansion, 13 features
│   ├── fusion.py                         # Static 66-grid, CombSUM, RRF, FusionGate (+ from_checkpoint), QPAF-SA, losses
│   ├── rerank.py                         # Top-20 shortlist, +2 interpolation, fit_lambda / fit_lambda_oof, Max-Pool, Top-KD
│   ├── routing.py                        # Margin d(q), τ* calibration, budget & random replay, RidgeGainRouter
│   ├── distillation.py                   # Differentiable PyTorch Top-KD loss & BGE training step
│   ├── metrics.py                        # Coverage, Recall@k, Hit@k, MRR@10, nDCG@10, cluster bootstrap CI, L4 cost
│   └── demo_app.py                       # Local HTTP server + PDF/image upload OCR + F9/F7 & BGE replay
├── experiments/                          # Split scripts, controlled arms, screening, report tables, Modal GPU workers
│   ├── split_vidoseek_original.py        # Original 70/15/15 ViDoSeek split (799 / 171 / 172)
│   ├── split_vidoseek.py                 # Document-disjoint ViDoSeek split (Table 3.4, 228 test queries)
│   ├── controlled_rerank.py              # Slide 15 / Table 4.3 cached-score controlled reranking arms
│   ├── screen_rerankers.py               # Slide 17 / Table 4.5 Kev / Nano-Jev / RSI-Jev / KaLM readout scoring
│   ├── obj1_qpaf_vs_qarf.py … online_heaven_bench.py   # Offline verification of Tables 4.1–4.7
│   └── modal/                            # stage1_extract, train_gates, rerank_scores, live_router, heaven_online
├── demo/pdf-evidence-search/             # Web UI & 1-click launchers (§4.9)
├── results/                              # Frozen provenance-tracked JSONs + SHA-256 demo archives
└── tests/                                # Offline unittest suite covering math, checkpoints, splits, parity & demo
```

---

## 3. Quickstart

### Run All Tests (No GPU Required)

```powershell
$env:PYTHONPATH = "$PWD\src;$PWD"
python -m unittest discover -s tests -v
```

### Verify Report Tables (Tables 4.1–4.7, Offline)

```powershell
$env:PYTHONPATH = "$PWD\src;$PWD"
python experiments\obj1_qpaf_vs_qarf.py
python experiments\obj2_qpaf_vs_static.py
python experiments\obj3_rerank_ablation.py
python experiments\obj4_rerank_cost.py
python experiments\obj5_selective_routing.py
python experiments\online_heaven_bench.py
```

### Launch the PDF Evidence Search Demo (§4.9)

```powershell
python -m pip install -e ".[demo]"
.\demo\pdf-evidence-search\run.ps1 -Port 8766
```

Then open `http://127.0.0.1:8766/` (see [`demo/pdf-evidence-search/README.md`](demo/pdf-evidence-search/README.md)).

---

## 4. Full Research History & Appendix B Branches

Intermediate sprint runs, raw caches, and all 23 multi-seed/ablation checkpoints remain preserved in Git history rather than cluttering `main`:

- **Full research archive tag:** `archive/full-research-history`
- **All 23 gate checkpoints snapshot:** commit `55ed9ff`
- **HEAVEN benchmark branch:** `research/heaven-vidoseek-test172-20261210`
- **Team extension branches (Appendix B):** `research/jev-khuong-model`, `research/jev-phat-data-infra`, `research/jev-thanh-baselines`
