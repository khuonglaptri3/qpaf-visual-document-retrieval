# QPAF — Query-Page Adaptive Fusion for Visual Document Retrieval

**Project on Artificial Intelligence (POAI) — Group 01**  
**Members:** Tran Dinh Khuong (23110035) · Bui Tran Tan Phat (23110052) · Tran Huynh Xuan Thanh (23110060)  
**Instructor:** Assoc. Prof. Hoang Van Dung · **Reviewer:** PhD. Nguyen Thanh Tuan

Repository structured **1-to-1 with the final project report** (`GROUP01_POAI_23110060_23110052_23110035.docx`) so every equation, method, experiment table, and live demo can be inspected and verified directly.

---

## 1. System Overview

```text
Query + Page OCR / Page Images
  ├── BM25 (lexical OCR)       ─┐
  ├── BGE-M3 (dense OCR)        ├─► Candidate Union + Per-Query Min-Max Norm [0, 1]
  └── ColQwen2.5 (visual MaxSim)┘
                │
                ▼
      Stage 1: Score Fusion Gate (13 features φ(q, p))
        • Static 66-point grid / CombSUM / RRF (k0=60)
        • QARF (query-level) vs QPAF (query-page, 42 params)
        • QARF-SA vs QPAF-SA (static-anchored residual + listwise loss)
                │
                ▼
      Stage 2: Top-20 OCR Reranking & Score Interpolation
        • S_final = 2 + (1 - λ)·minmax(S_g) + λ·minmax(R) on top-20
        • Rerankers: BGE-v2-m3, Qwen3-Reranker-4B / 0.6B, Kev, Nano-Jev, RSI-Jev, KaLM
        • Selective Routing: score-margin τ* & Ridge expected-gain router
        • Page-level ranking (ViDoSeek, ViDoRe) / Doc max-pool (ViMDoc)
```

---

## 2. Report-to-Code Map (Quick Defense Reference)

### Chapter 2 & Chapter 3 — Core Methods (`src/qpaf/`)

| Report Section / Table | Concept / Equation | File & Key Symbols |
|---|---|---|
| §2.2–§2.4, §3.2, §3.3.1 (**Table 3.1**) | Positive-IDF BM25, BGE-M3 dense cosine, ColQwen2.5 MaxSim, min-max norm, **13 features `φ(q, p)`** | [`src/qpaf/features.py`](src/qpaf/features.py) — `bm25_scores`, `dense_cosine_score`, `maxsim_score`, `minmax_normalize`, `build_features` |
| §3.3–§3.4 (**Table 3.2**, Fig. 3.3–3.6) | 66-point static grid, CombSUM, RRF (`k0=60`), Original QPAF/QARF (`Linear(13, 3)`), QPAF-SA/QARF-SA, pairwise / nDCG-weighted / listwise losses, Spearman diagnostic | [`src/qpaf/fusion.py`](src/qpaf/fusion.py) — `simplex_grid`, `fit_static_weights`, `FusionGate`, `AnchoredFusionGate`, `pairwise_logistic_loss`, `ndcg_weighted_pairwise_loss`, `listwise_loss`, `loss_alignment_diagnostic` · Trained `.pt` weights in [`checkpoints/`](checkpoints/README.md) |
| §3.7.1 (**Table 3.4**) | ViDoSeek disjoint split by PDF and query family, with 228 test queries across 58 PDFs | [`experiments/split_vidoseek.py`](experiments/split_vidoseek.py) · `build_clean_split`, `_assert_split_invariants` |
| §3.5 (**Table 3.3**, Fig. 3.7), §3.7.3 | Top-20 shortlist, score interpolation `2 + (1-λ)Sg + λR`, `λ` calibration, ViMDoc document max-pool, Top-KD `T_d^2·KL`, reranker specs & scoring adapters | [`src/qpaf/rerank.py`](src/qpaf/rerank.py) — `select_top_k`, `interpolate_scores`, `fit_lambda`, `aggregate_document_scores`, `top_kd_loss`, `RERANKER_SPECS` |
| §3.6 (Fig. 3.8), §3.7.3 (Fig. 3.9) | Score margin `d(q)`, tolerance-constrained threshold `τ*`, matched-budget & random control replay, 8-feature `RidgeGainRouter` | [`src/qpaf/routing.py`](src/qpaf/routing.py) — `score_margin`, `calibrate_margin_threshold`, `replay_budget_curve`, `random_control_replay`, `extract_router_features`, `RidgeGainRouter` |
| §2.7 (**Table 2.1**), §3.8 | Coverage, Recall@k, Hit@k, MRR@10, nDCG@10, 10k-replicate query & stratified cluster bootstrap 95% CI, replay latency & L4 GPU cost (`$0.000206/s`) | [`src/qpaf/metrics.py`](src/qpaf/metrics.py) — `candidate_coverage`, `query_metrics`, `evaluate_rankings`, `paired_bootstrap_ci`, `check_non_inferiority`, `replay_latency_summary`, `estimate_gpu_cost_per_1k` |
| §4.9 (Fig. 4.5–4.12) | Local PDF evidence search, F9/F7 & BGE TEST-172 replay, PDF/image upload + `vie+eng` OCR | [`src/qpaf/demo_app.py`](src/qpaf/demo_app.py) & [`demo/pdf-evidence-search/`](demo/pdf-evidence-search/) |

### Chapter 4 — Experiments & Frozen Results (`experiments/` + `results/`)

Every report script below runs offline without GPU to load provenance-tracked frozen results and print the corresponding report table:

| Report Section & Table | Experiment | Command | Frozen Results |
|---|---|---|---|
| §4.2 (**Table 4.1**) | Objective 1 — Original QPAF vs QARF (ViDoSeek dev 171 & TEST-172, feature ablation) | `python experiments/obj1_qpaf_vs_qarf.py` | `results/obj1_qpaf_vs_qarf/` |
| §4.3 (**Table 4.2**, §4.3.3) | Objective 2 — QPAF / QPAF-SA vs Static (ViDoRe 584 multiseed & ViMDoc 8,904 confirmation) | `python experiments/obj2_qpaf_vs_static.py` | `results/obj2_qpaf_vs_static/` |
| §4.4 (**Tables 4.3–4.4**) | Objective 3 — Shortlist & OCR Reranking Ablation (ViDoRe V3 965 + Historical F7/F9) | `python experiments/obj3_rerank_ablation.py` | `results/obj3_rerank_ablation/` |
| §4.5 (**Table 4.5**) | Objective 4 — Reranker Quality, Warm L4 Latency & Cost (TEST-172: BGE / RSI-Jev / Qwen4B) | `python experiments/obj4_rerank_cost.py` | `results/obj4_rerank_cost/` |
| §4.6 (**Table 4.6**) | Objective 5 — Selective Routing (EN→FR 610 live, TEST-172 cascade, Top-KD dev) | `python experiments/obj5_selective_routing.py` | `results/obj5_selective_routing/` |
| §4.7 (**Table 4.7**) | Online Retrieval Benchmark — HEAVEN vs Static+Qwen4B vs QPAF+Qwen4B (TEST-172) | `python experiments/online_heaven_bench.py` | `results/online_heaven/` |

Cloud GPU workers used to generate cached scores, trained gates, and live L4 timings are consolidated under [`experiments/modal/`](experiments/modal/README.md).

---

## 3. Repository Layout

```text
qpaf-visual-document-retrieval/
├── README.md
├── pyproject.toml
├── src/qpaf/                     # 6 core modules mapped 1-to-1 to Chapter 3 & §4.9
│   ├── features.py
│   ├── fusion.py
│   ├── rerank.py
│   ├── routing.py
│   ├── metrics.py
│   └── demo_app.py
├── experiments/                  # Report scripts, split_vidoseek.py, and Modal GPU workers
│   ├── obj1_qpaf_vs_qarf.py
│   ├── obj2_qpaf_vs_static.py
│   ├── obj3_rerank_ablation.py
│   ├── obj4_rerank_cost.py
│   ├── obj5_selective_routing.py
│   ├── online_heaven_bench.py
│   └── modal/
├── demo/pdf-evidence-search/     # Web UI & 1-click launchers (§4.9)
├── checkpoints/                  # 23 trained QPAF/QARF/QPAF-SA PyTorch checkpoints (.pt)
├── results/                      # Compact provenance-tracked JSONs + SHA-256 demo archives
└── tests/                        # Offline unittest suites for math, report parity, splitting, and demo
```

---

## 4. Quickstart

### Install & Run All Tests (No GPU Required)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
$env:PYTHONPATH = "$PWD\src;$PWD"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### Verify Report Tables (Tables 4.1–4.7)

```powershell
$env:PYTHONPATH = "$PWD\src;$PWD"
.\.venv\Scripts\python.exe experiments\obj1_qpaf_vs_qarf.py
.\.venv\Scripts\python.exe experiments\obj2_qpaf_vs_static.py
.\.venv\Scripts\python.exe experiments\obj3_rerank_ablation.py
.\.venv\Scripts\python.exe experiments\obj4_rerank_cost.py
.\.venv\Scripts\python.exe experiments\obj5_selective_routing.py
.\.venv\Scripts\python.exe experiments\online_heaven_bench.py
```

### Inspect the ViDoSeek Disjoint Split (Table 3.4)

```powershell
.\.venv\Scripts\python.exe experiments\split_vidoseek.py --help
```

The generator uses the historical ViDoSeek examples, M2.8 relevance judgments, raw scores and OCR inputs.

### Launch the PDF Evidence Search Demo (§4.9)

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[demo]"
.\demo\pdf-evidence-search\run.ps1 -Port 8766
```

Then open `http://127.0.0.1:8766/` (see [`demo/pdf-evidence-search/README.md`](demo/pdf-evidence-search/README.md) for local PDF/cache setup and optional `tesserocr` + CPU BGE ONNX).

---

## 5. Full Research History & Appendix B Branches

To keep `main` concise and easy to audit, intermediate sprint milestones (`m11`–`m56`), raw per-query caches, and full audit logs are preserved in Git history rather than duplicated on `main`:

- **Full research archive tag:** `archive/full-research-history` (checkout with `git checkout archive/full-research-history`).
- **HEAVEN benchmark branch:** `research/heaven-vidoseek-test172-20261210`.
- **Team extension branches referenced in Report Appendix B:**
  - `research/jev-khuong-model` (Tran Dinh Khuong)
  - `research/jev-phat-data-infra` (Bui Tran Tan Phat)
  - `research/jev-thanh-baselines` (Tran Huynh Xuan Thanh)
- Every compacted JSON under `results/` includes a `provenance` block (`source_branch`, `source_path`, `source_sha256`) linking back to the original uncompacted artifact.
