# Multi-Seed QPAF vs QARF vs Trained Static (Qwen OFF) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement, execute, and verify the Mục 3 controlled 5-row multi-seed ablation (`trained static`, `QARF-v1`, `QPAF-v1`, `QARF-SA`, `QPAF-SA`; Qwen OFF) across 3 seeds (`20260820`, `20260821`, `20260822`) and 2 formulations (`v1` & `SA`) on leak-free ViDoSeek `train_clean`/`val_clean`, Phase-1 diagnostics (`test_clean` + Phase-1 ViDoRe V3), and 4 untouched English confirmation subsets (`vidore_v3_finance_en` + 3 ViDoRe V2 EN subsets).

**Architecture:** Clean two-stage separation: (1) local label-free overlap auditing & strict allow-list query manifest locking; (2) Modal CPU Tesseract 5.3.0 M2.3 OCR for ViDoRe V2 (`$0` GPU) followed by one-time label-free Modal L4 Stage-1 3-channel extraction (`BM25` + `BGE-M3` + `ColQwen2.5`, Qwen OFF, persisted to Modal Volume `jev-khuong`); (3) Modal CPU 5-row matched 6-config × 3-seed training (`72` gate fits + `trained static`) and CPU scoring over Stage-1 caches; (4) local SHA-256 sealing before single one-time confirmation `qrels` opening, stratified cluster bootstrap, Macro-4 sensitivity, and pre-registered verdict classification.

**Tech Stack:** Local Python (`python` = `anaconda3`, NumPy/Pandas/PyArrow/stdlib `unittest`, NO local PyTorch); Modal CLI (`.venv/Scripts/modal.exe` with `PYTHONUTF8=1` and `PYTHONIOENCODING=utf-8`); Modal Debian-slim containers (`requirements/m22-modal.lock`, `tesseract-ocr 5.3.0` for V2 OCR); existing repo modules `src/qpaf/m12`, `src/qpaf/m24`, `src/qpaf/lab`, and Phase-1 utilities under `docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/`.

**Spec:** `docs/reports/tasks/qpaf-qarf-multiseed-20261209/superpowers/spec.md`

---

## Global Constraints

- **Worktree & Branch:** All edits happen strictly inside `.worktrees/qpaf-qarf-multiseed-20261209` on branch `research/qpaf-qarf-multiseed-20261209` under `docs/reports/tasks/qpaf-qarf-multiseed-20261209/`. ZERO modifications to `docs/reports/tasks/qpaf-controlled-ablation-20261209/` or repo `src/`.
- **External gitignored assets & cache:** Read gitignored Phase-1/M2.8 assets from main checkout `C:/Users/lanph/OneDrive/Desktop/Artificial_Intelligent_Project/` (`raw_scores.parquet` SHA-256 `56d0c82efda9264c117611ddd7135fe2384b68a3ec60fbdfd80fb964c386622b`, `splits_clean.json`, `qrels_train_clean.json`, `qrels_val_clean.json`, `qrels_test_clean_sealed.json`, `page_hashes.csv`, Phase-1 `.cache/controlled-ablation-20261209/`); write all new local non-git run caches to `C:/Users/lanph/OneDrive/Desktop/Artificial_Intelligent_Project/.cache/qpaf-qarf-multiseed-20261209/`. Never commit `.parquet`, raw OCR/markdown, `qrels_*.json`, or `.pt` weights.
- **Exact pinned seeds, grid, and tie-breaks:** `SEEDS = (20260820, 20260821, 20260822)`; `TUNING_GRID = [(lr, wd) for lr in (0.005, 0.01, 0.02) for wd in (0.0, 1e-4)]`; tie-break within `1e-12`: canonical `(0.01, 0.0)` first, then smaller `lr`, then smaller `wd`. Ranking tie-break: score descending, UTF-8 bytes of `page_id` ascending.
- **Exact pinned confirmation HF revisions (40-char SHA-1):**
  - `finance_en`: `vidore/vidore_v3_finance_en` @ `7f432c176d82e27546501ad8064a713ac3071809` (V3, `markdown`, filter `language == "english"`)
  - `biomedical`: `vidore/biomedical_lectures_eng_v2` @ `e82eb2f3e9f701688e6f3ba41fffad68c5b3b5fa` (V2, Tesseract M2.3 OCR)
  - `esg`: `vidore/esg_reports_eng_v2` @ `9c88db1f8b7b5e7a629ed3cbaf1056ee170db9bb` (V2, Tesseract M2.3 OCR, filter EN if `language` present)
  - `economics`: `vidore/economics_reports_eng_v2` @ `d4fba7cf3d620c42810d961435afcfaaa0678e8d` (V2, Tesseract M2.3 OCR)
  - Prior Live CS reference: `vidore/vidore_v3_computer_science` @ `d5cc75883d92e294f0c0fc2662551c9708a06ebc`
- **Pinned retrieval & OCR:** `BM25` (`k1=1.5`, `b=0.75`, `\w+` lowercase), `BAAI/bge-m3` @ `5617a9f61b028005a4858fdac845db406aefb181`, `vidore/colqwen2.5-v0.2` @ `dcbe8d9cede518bce830488364ba0e40c873645b` on `vidore/colqwen2.5-base` @ `92908120384b7a2110c5beda3ab29cbdb2c08e49`, `CHANNEL_DEPTH = 200`, **Qwen OFF** (`no reranker, no router`), Tesseract `eng` `oem=3` `psm=3` `omp_threads=1` `timeout=15s`.
- **Budget & Modal safety:** Hard L4 GPU cap **`$2.50 USD`** (`$0.000206/L4-s`), `timeout=1800`, `retries=0`, Modal Volume `jev-khuong` root `/jev/qpaf-qarf-multiseed-20261209/`, JSON `bytes` return values, `if modal.is_local():` image guards.
- **Bootstrap & statistical discipline:** `10,000`-draw within-subset stratified document-clustered bootstrap (`seed = 20261209`), preserving locked `w_d = N_d / sum(N_j)` for `Confirmation Pooled` and equal `1/4` for `Macro-4`. Primary `PASS` requires `CI95_lower > 0` AND `3/3` positive seeds (plus simultaneous `V2-pooled` `PASS` when `K_finance_en == 1`).

## Review Focus

1. **V2 vs V3 schema & auxiliary-field leakage:** V2 uses hyphenated columns (`query-id`, `corpus-id`, `doc-id`) and carries `gpt-4o-reasoning`, `answer`, `is-answerable`, `summary`; V3 carries `raw_answers`, `content_type`, `bounding_boxes`; V2 `biomedical`/`economics` lack a `language` column. Every loader must strictly allow-list fields and never leak forbidden fields or crash on absent `language` -> pinned in Task 1 (`test_allow_list_strips_forbidden_v2_and_v3_columns`) and Task 2 (`test_qrels_allow_list_parser_strips_v2_and_v3_aux_fields`).
2. **Degenerate `K_finance_en == 1` & locked subset weights in stratified bootstrap:** If Finance EN forms 1 connected component, Finance EN contributes `0.0` bootstrap variance while holding `>50%` pooled weight; naive unstratified resampling would also corrupt locked `w_d`. -> pinned in Task 2 (`test_stratified_cluster_bootstrap_preserves_weights_and_handles_k1_finance`).
3. **Preserving locked denominator $N_d$ and full original `IDCG` on excluded pages or zero-positive queries:** Removing excluded pages from `IDCG` or silently dropping `queries_without_positive` inflates nDCG or mutates the sealed cohort after opening. -> pinned in Task 2 (`test_open_preserves_locked_denominator_and_full_idcg_on_excluded_pages_and_zero_positives`).
4. **Separating per-seed metric averaging from score-averaged ensemble & allowing independent `v1` best epochs:** Primary W/T/L and CI95 must run on $\bar{\Delta}(q) = \frac{1}{3}\sum_s \Delta_s(q)$ (NOT ensemble rankings), and `Shared-recipe v1` must allow `QARF-v1` and `QPAF-v1` to select distinct `best_epoch` values on `val_clean`. -> pinned in Task 2 (`test_seed_averaged_metric_differs_from_score_averaged_ensemble`) and Task 3 (`test_v1_shared_recipe_allows_independent_best_epochs_and_tie_break_order`).
5. **Isolated `/root/` Modal worker imports, blank-page preservation in V2 Tesseract OCR, `$2.50` cap, & test-label leak refusal:** Modal containers execute workers at `/root/` without repo cwd; Tesseract returning empty text must keep `""` so visual retrieval preserves the page; training must reject any test/diagnostic/confirmation ID in `qrels`. -> pinned in Task 3 (`test_v2_ocr_preserves_empty_pages_for_visual_channel`, `test_modal_workers_isolated_root_import_and_budget_guard`).

---

## File Structure

All new files live strictly under `docs/reports/tasks/qpaf-qarf-multiseed-20261209/`:

| File | Responsibility |
| --- | --- |
| `evidence/audit_confirmation.py` | Label-free V2/V3 allow-list loader, doc/image-hash/query overlap auditor, deterministic exclusion (vs prior -> drop from confirmation; confirmation vs confirmation -> drop from BOTH), manifest locker |
| `evidence/multiseed_math.py` | Graded/binary `nDCG@10` + secondary metrics preserving full `IDCG`, per-seed metric averaging $\bar{\Delta}(q)$ + W/T/L, separate `3-seed score-averaged ensemble`, within-subset connected clusters, stratified 10,000-draw cluster bootstrap (`Pooled`, `Macro-4`, `V3-only`, `V2-pooled`, Bonferroni `97.5%`), and full verdict classifier incl. `K_finance == 1` guard |
| `evidence/multiseed_engine.py` | `lock-policy`, `seal` (per-subset + `v2-pooled` + `confirmation-pooled` with `<slug>::` namespacing, `qrels_read: false`), `open` (create-once, allow-list `qrels` loader, `sealed_utc < opened_utc`), `eval-diagnostic` (for `test_clean` & Phase-1 ViDoRe V3) |
| `evidence/modal_v2_ocr.py` | Label-free Modal CPU Tesseract 5.3.0 M2.3 OCR worker for V2 EN corpora -> `/jev/qpaf-qarf-multiseed-20261209/<slug>/ocr_texts.json.gz` |
| `evidence/modal_stage1_extract.py` | Label-free Modal L4 Stage-1 3-channel extractor (`BM25`/`BGE-M3`/`ColQwen2.5`, Qwen OFF, `$2.50` cap) for V3 `markdown` and V2 OCR -> `/jev/qpaf-qarf-multiseed-20261209/<slug>/stage1_cache.json.gz` |
| `evidence/modal_train_eval_cpu.py` | Modal CPU 5-row trainer (`trained static` + 6-config × 3-seed × 4-gate = 72 fits on `train_clean`/`val_clean`, `assert_no_test_label_leak`) and CPU scorer over cached Stage-1 pools |
| `evidence/test_multiseed.py` | Full local `unittest` TDD suite covering all modules & Review Focus items |
| `evidence/verify_bundle.py` | Independent end-to-end verification suite (`--check-hashes`, `--require-local-cache`, `--check-branch-base`) |
| `README.md`, `evidence/workflow.md`, `evidence/verification.json`, `evidence/hashes.json` | Final Vietnamese defense report, execution trace, verification receipt, and SHA-256 manifest |

---

### Task 1: Allow-List Schema Sanitizer & Pre-Stage-1 Overlap Auditor

**Files:**
- Create: `docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/audit_confirmation.py`
- Create: `docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/test_multiseed.py`

**Interfaces:**
- Consumes: HF pinned confirmation metadata/parquets (V3 `finance_en`, V2 `biomedical`/`esg`/`economics`), prior references (`vidoseek.json`, `vidoseek-clean-split-manifest.json`, `page_hashes.csv`, Phase-1 `page_to_doc.json` & `dataset_pack.json`, Live CS `documents_metadata` & `queries`, optional ViMDoc `doc_ids`).
- Produces in `audit_confirmation.py`:
  - `CONFIRMATION_SPECS: dict[str, dict[str, str]]` (4 slugs with exact `repo_id`, `revision`, `version` `"v3"`/`"v2"`, `text_source` `"markdown"`/`"tesseract_m23"`)
  - `sanitize_query_rows(rows: Sequence[dict[str, Any]], *, version: str) -> list[dict[str, str]]` (strict allow-list `{query_id, query, language}` + EN filter; rejects empty IDs/queries; strips `gpt-4o-reasoning`, `raw_answers`, `answer`, etc.)
  - `sanitize_corpus_rows(rows: Sequence[dict[str, Any]], *, version: str) -> list[dict[str, Any]]` (strict allow-list `{corpus_id, doc_id, image_sha256}` — computes SHA-256 of raw image bytes without keeping raw bytes in JSON output)
  - `normalize_doc_stem(value: str) -> str`, `normalize_query_text(text: str) -> str`, `token_jaccard(a: str, b: str) -> float`
  - `run_overlap_audit(confirmation_corpora: dict[str, list[dict[str, Any]]], confirmation_queries: dict[str, list[dict[str, str]]], prior_references: dict[str, dict[str, Any]], *, jaccard_threshold: float = 0.85, min_jaccard_tokens: int = 4) -> tuple[dict[str, Any], dict[str, Any]]` returning `(overlap_audit_payload, locked_queries_manifest_payload)`
  - CLI `main()` supporting `--prior-cache-root`, `--data-root`, `--out-audit`, `--out-manifest`, `--download-dir`, `--include-live-cs` (never touches `qrels`!).

- [ ] **Step 1: Write failing tests (`TestAuditConfirmation`) in `evidence/test_multiseed.py`**

Tests to include:
- `test_allow_list_strips_forbidden_v2_and_v3_columns`: feed V2 rows with `query-id`, `query`, `gpt-4o-reasoning`, `answer`, `summary` (and without `language` for `biomedical`/`economics`) and V3 rows with `query_id`, `query`, `language` (`english`/`french`), `raw_answers`, `answer`, `query_types`; assert non-EN V3 rows filtered out, V2 rows without `language` kept as `"english"`, and output dicts contain ONLY `{"query_id", "query", "language"}` (zero forbidden keys anywhere).
- `test_overlap_vs_prior_excludes_from_confirmation_only`: inject a `doc_id` match against `vidoseek`, an `image_sha256` match against `vidoseek` `page_hashes.csv`, an exact normalized query match against `phase1_vidore`, and a `>= 0.85` token-Jaccard query match (`>= 4` tokens) against `live_cs`; assert those exact docs/queries appear in `excluded_doc_ids` / `excluded_query_ids` and are removed from `locked_queries_manifest`, while short `< 4`-token queries with high Jaccard are NOT false-flagged unless exact match.
- `test_overlap_between_two_confirmation_subsets_excludes_from_both`: inject a shared `image_sha256` between `finance_en` and `economics`, a shared normalized `doc_id` between `biomedical` and `esg`, and a shared query between `finance_en` and `esg`; assert ALL colliding docs and queries are excluded from **BOTH** confirmation subsets and recorded in `audit_scope` + pairwise collision tables.
- `test_namespaced_keys_prevent_cross_subset_id_collisions`: give `finance_en` and `biomedical` identical raw `query_id="0"` and `corpus_id="1"`; assert locked manifest preserves per-subset native IDs and distinct namespaced keys `"finance_en::0"` vs `"biomedical::0"`.

- [ ] **Step 2: Run test to verify RED**

Run: `python -m unittest docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/test_multiseed.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'audit_confirmation'`). Capture log to `evidence/t1-red.txt`.

- [ ] **Step 3: Implement `evidence/audit_confirmation.py`**

Implement all interfaces above using pure Python stdlib + `pyarrow`/`pandas` (no `torch` import). In the HF downloader path (only invoked from CLI, mocked/bypassed in unit tests), download ONLY `queries/*` and `corpus/*` parquets (plus `documents_metadata/*` for `live_cs`), explicitly asserting `"qrels"` is never requested in any HF URL, and record full `audit_scope` per prior dataset (`doc_ids_checked`, `queries_checked`, `image_sha256_checked`, exact source paths/revisions).

- [ ] **Step 4: Run test to verify GREEN**

Run: `python -m unittest docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/test_multiseed.py -v`
Expected: PASS (4/4 tests `OK`). Capture log to `evidence/t1-green.txt`.

- [ ] **Step 5: Commit Task 1**

```powershell
git add docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/audit_confirmation.py docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/test_multiseed.py docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/t1-red.txt docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/t1-green.txt
git commit -m "feat(multiseed): add allow-list schema sanitizer and pre-Stage-1 overlap auditor"
```

---

### Task 2: Multi-Seed Math, Stratified Cluster Bootstrap, Verdict Matrix & Seal/Open Engine

**Files:**
- Create: `docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/multiseed_math.py`
- Create: `docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/multiseed_engine.py`
- Modify: `docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/test_multiseed.py` (append `TestMultiseedMathAndEngine`)

**Interfaces:**
- Consumes: `audit_confirmation.CONFIRMATION_SPECS`, Phase-1 `ablation_math.ordered_positions` (or local pure-NumPy identical UTF-8 tie-breaker so `multiseed_math.py` has zero brittle cross-folder import assumptions!).
- Produces in `multiseed_math.py`:
  - `SEEDS = (20260820, 20260821, 20260822)`, `BOOTSTRAP_DRAWS = 10_000`, `BOOTSTRAP_SEED = 20261209`, `TIE_TOL = 1e-12`, `G3_MAGNITUDE_REF = 0.01`
  - `rank_pages(scores_by_page: dict[str, float]) -> list[str]` (score descending, UTF-8 bytes of `page_id` ascending; rejects NaN/Inf)
  - `score_query_ranking(ranked_pages: Sequence[str], original_qrels_q: dict[str, float], *, graded: bool) -> dict[str, float]` (`ndcg10`, `hit1`, `hit3`, `recall1`, `recall20`; computes `IDCG` over ALL positive entries in `original_qrels_q`, returns `0.0` for all metrics when `relevant_total == 0`)
  - `compute_multiseed_query_metrics(predictions_by_model_seed: dict[str, dict[str, dict[str, dict[str, float]]]], original_qrels: dict[str, dict[str, float]], locked_qids: Sequence[str], *, graded: bool) -> dict[str, Any]` returning separate blocks:
    - `per_seed`: `{model: {seed_str: {qid: metrics}}}`
    - `seed_averaged_per_query`: `{model: {qid: mean_over_3_seeds(metrics)}}`
    - `ensemble_score_averaged`: `{model: {qid: metrics_from_mean_predicted_score}}` (strictly separate!)
  - `compute_wtl(deltas_by_qid: dict[str, float], qids: Sequence[str], *, tie_tol: float = 1e-12) -> dict[str, int]` (`win`, `tie`, `loss`)
  - `build_subset_clusters(locked_qids: Sequence[str], original_qrels: dict[str, dict[str, float]], original_page_to_doc: dict[str, str]) -> dict[str, Any]` (bipartite `(qid, positive_doc_id)` connected components strictly within one subset; fallback singleton cluster `f"__no_pos__::{qid}"` when `relevant_total == 0`; returns `cluster_count`, `clusters` list of sorted qid lists, `cluster_of_query`)
  - `stratified_cluster_bootstrap(deltas_by_subset: dict[str, dict[str, float]], clusters_by_subset: dict[str, list[list[str]]], locked_counts_by_subset: dict[str, int], *, draws: int = 10_000, seed: int = 20261209, alpha_levels: tuple[float, ...] = (0.05, 0.025)) -> dict[str, Any]` (independent within-subset cluster resampling per draw; ratio-of-sums $\hat{\mu}_d^{(b)}$; returns `by_subset`, `pooled` using exact locked $w_d = N_d / \sum N_j$, `macro_equal` using $\frac{1}{|D|}\sum_d \hat{\mu}_d^{(b)}$, with `ci95` and optional Bonferroni `ci975`, plus `single_cluster_subsets: list[str]`)
  - `evaluate_contrast_pass(pooled_summary: dict[str, Any], per_seed_means_pooled: dict[str, float], *, v2_pooled_summary: dict[str, Any] | None = None, v2_per_seed_means: dict[str, float] | None = None, finance_k: int = 6, ci_key: str = "ci95") -> dict[str, Any]` (implements exact §5.2.3 & §5.3.1 rule incl. `CONDITIONAL_ON_SINGLE_FINANCE_CLUSTER` when `finance_k == 1` and `meets_g3_0p01_ref`)
  - `classify_verdict(track_results: dict[str, dict[str, Any]]) -> dict[str, Any]` (implements exact §5.3.3–5.3.5: Axis 1 `BOTH_V1_AND_SA`/`V1_ONLY`/`SA_ONLY`/`NEITHER`, Axis 2 `DEPLOYABLE_SA_STAGE1_CONFIRMED`/`DEPLOYABLE_STAGE1_OPEN`, Bonferroni secondary check, and separate Axis 1 & Axis 2 reconciliation `CONCORDANT`/`PASS_IN_TUNED_UNCONFIRMED_IN_SHARED`/`PASS_IN_SHARED_UNCONFIRMED_IN_TUNED`/`SPLIT_FORMULATION`).
- Produces in `multiseed_engine.py`:
  - `parse_qrels_allow_list(rows: Sequence[dict[str, Any]], *, version: str) -> dict[str, dict[str, float]]` (extracts ONLY `{query_id, corpus_id, score}`, strips `is-answerable`, `answer`, `content_type`, `bounding_boxes`; rejects negative/non-finite scores)
  - `lock_policy(...) -> dict[str, Any]` (writes `frozen-policy.json` with `qrels_confirmation_read: false`, `trained_static`, locked Tuned & Shared-recipe hyperparameters/checkpoints & `val_clean` grid summary)
  - `seal_predictions(...) -> dict[str, Any]` (writes sealed prediction JSON + `*.seal.json` receipt with `qrels_read: false`, `policy_sha256`, `predictions_sha256`, `predictions_size_bytes`, `sealed_utc`, `subset_locked_counts`; refuses if predictions contain any `qrels` key)
  - `open_confirmation(...) -> dict[str, Any]` (verifies policy & predictions SHA-256, checks `sealed_utc < opened_utc`, refuses to overwrite existing output (`xb`), parses confirmation `qrels` via `parse_qrels_allow_list`, computes full `Confirmation Pooled`, `Macro-4`, `V3-only`, `V2-pooled`, per-subset, per-seed + seed-averaged + separate `3-seed score-averaged ensemble`, logs `queries_affected_by_doc_exclusion` & `queries_without_positive` + optional `answerable_unaffected_queries` sensitivity, runs `classify_verdict`)
  - `evaluate_diagnostic(...) -> dict[str, Any]` (same 5-row multi-seed math for `test_clean` and Phase-1 ViDoRe V3)
  - CLI subcommands: `lock-policy`, `seal`, `open`, `eval-diagnostic`.

- [ ] **Step 1: Append failing tests (`TestMultiseedMathAndEngine`) to `evidence/test_multiseed.py`**

Tests to include:
- `test_qrels_allow_list_parser_strips_v2_and_v3_aux_fields`: pass V2 rows containing `query-id`, `corpus-id`, `score`, `is-answerable`, `answer` and V3 rows containing `query_id`, `corpus_id`, `score`, `content_type`, `bounding_boxes`; assert clean `{qid: {pid: float(score)}}` output and rejection of negative/NaN scores.
- `test_seed_averaged_metric_differs_from_score_averaged_ensemble`: construct a deterministic 3-seed synthetic query where each individual seed ranks page A slightly behind B (`ndcg_seed_avg` lower), yet score averaging across the 3 seeds flips A above B (`ensemble_score_averaged` higher); assert `seed_averaged_per_query` and `ensemble_score_averaged` produce the exact distinct expected values and `compute_wtl` operates strictly on $\bar{\Delta}(q)$.
- `test_open_preserves_locked_denominator_and_full_idcg_on_excluded_pages_and_zero_positives`: create a subset with 3 locked queries: q1 normal, q2 whose original positive page `p_dup` was excluded (`excluded_doc_ids`) so `p_dup` is absent from predictions, q3 with zero positive rows in `qrels`; assert primary `locked_queries == 3`, q2's `IDCG` still includes `p_dup` (so q2's `ndcg10` is NOT inflated to 1.0), q3 scores `0.0` across all 5 models, `queries_affected_by_doc_exclusion == ["q2"]`, `queries_without_positive == ["q3"]`, and sensitivity block `answerable_unaffected_queries` evaluates strictly `["q1"]`.
- `test_stratified_cluster_bootstrap_preserves_weights_and_handles_k1_finance`: build 4 synthetic subsets where `finance_en` has `K=1` cluster (`30` queries, delta `+0.05`) and 3 V2 subsets have multiple clusters (`10` queries each, deltas around `0.00` with wide CI crossing `0`); assert (a) `finance_en` bootstrap CI width is `0.0`, (b) pooled mean equals exact locked-weight sum $\sum w_d \bar{\Delta}_d$ and `macro_equal` equals $\frac{1}{4}\sum \bar{\Delta}_d$, (c) `evaluate_contrast_pass(..., finance_k=1)` returns `status == "CONDITIONAL_ON_SINGLE_FINANCE_CLUSTER"` and `passed == False` even when pooled CI95 lower > 0 because `V2-pooled` fails; then flip V2 to positive CI95 > 0 & 3/3 seeds > 0 and assert `passed == True`.
- `test_verdict_matrix_covers_all_axes_reconciliation_and_bonferroni`: test all 4 Axis-1 classes (`BOTH_V1_AND_SA`, `V1_ONLY`, `SA_ONLY`, `NEITHER`), both Axis-2 classes (`DEPLOYABLE_SA_STAGE1_CONFIRMED`, `DEPLOYABLE_STAGE1_OPEN`), Bonferroni `97.5%` secondary check, G3 `+0.01` reference flag, and all 4 reconciliation tokens (`CONCORDANT`, `PASS_IN_TUNED_UNCONFIRMED_IN_SHARED`, `PASS_IN_SHARED_UNCONFIRMED_IN_TUNED`, `SPLIT_FORMULATION`) verifying strict non-overclaiming wording metadata.
- `test_seal_and_open_reject_tamper_overwrite_and_bad_utc`: run full `lock-policy -> seal -> open` round-trip in `TemporaryDirectory`; assert 1-byte mutation to predictions or policy raises `ValueError`, re-running `open` onto existing output raises `FileExistsError`, and `sealed_utc >= opened_utc` is rejected.

- [ ] **Step 2: Run test to verify RED**

Run: `python -m unittest docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/test_multiseed.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'multiseed_math'`).

- [ ] **Step 3: Implement `evidence/multiseed_math.py` and `evidence/multiseed_engine.py`**

Implement cleanly in pure Python + NumPy (no `torch`), matching all interfaces and spec §5.1–§5.3 formulas verbatim.

- [ ] **Step 4: Run test to verify GREEN**

Run: `python -m unittest docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/test_multiseed.py -v`
Expected: PASS (10/10 tests `OK`).

- [ ] **Step 5: Commit Task 2**

```powershell
git add docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/multiseed_math.py docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/multiseed_engine.py docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/test_multiseed.py
git commit -m "feat(multiseed): add 3-seed metric averaging, stratified cluster bootstrap, verdict matrix, and seal/open engine"
```

---

### Task 3: Modal CPU V2 OCR Worker, Modal L4 Stage-1 Extractor & Modal CPU 72-Run Trainer/Scorer

**Files:**
- Create: `docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/modal_v2_ocr.py`
- Create: `docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/modal_stage1_extract.py`
- Create: `docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/modal_train_eval_cpu.py`
- Modify: `docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/test_multiseed.py` (append `TestModalWorkersAndGrid`)

**Interfaces:**
- Consumes: Phase-1 `budget_guard.py` (or self-contained budget ledger helpers with `HARD_CAP_USD = 2.50`, `RATE_USD_PER_S = 0.000206` so Task 3 has zero cross-folder fragility while keeping identical `budget-ledger.json` schema!), `src/qpaf/m12`, `src/qpaf/m24`, `src/qpaf/lab`, `audit_confirmation.CONFIRMATION_SPECS`.
- Produces in `modal_v2_ocr.py`:
  - Modal image installing `tesseract-ocr` + `tesseract-ocr-eng` (`apt_install`) + `Pillow`/`pyarrow`/`huggingface_hub`, `if modal.is_local():` guarded, `VOLUME_OUT_ROOT = "/jev/qpaf-qarf-multiseed-20261209"`.
  - `normalize_ocr_result(text: str | None, *, timed_out: bool = False, error: str | None = None) -> dict[str, Any]`: empty/whitespace -> `text=""`, `status="NO_TEXT_DETECTED"`, `preserve_page=True` (NEVER drops a visual page!).
  - Modal CPU function `ocr_v2_subset(domain: str, revision: str, excluded_doc_ids: list[str], workers: int = 8) -> bytes`: runs Tesseract (`--oem 3 --psm 3 -l eng`, `OMP_THREAD_LIMIT=1`, timeout `15s` per page) on corpus images (excluding `excluded_doc_ids`), saves `/jev/qpaf-qarf-multiseed-20261209/<slug>/ocr_texts.json.gz` (atomic write + `weights.commit()`), returns JSON summary bytes (NO raw OCR text returned to git!).
- Produces in `modal_stage1_extract.py`:
  - `HARD_CAP_USD = 2.50`, `RATE_USD_PER_S = 0.000206`, `CHANNEL_DEPTH = 200`.
  - Pure-Python ledger helper `check_and_record_budget(ledger_path: Path, step_id: str, gpu_seconds: float, *, estimated_next_usd: float = 0.0, cap_usd: float = 2.50, metadata: dict | None = None) -> dict` (raises `RuntimeError` if spend or estimated next step exceeds `$2.50`).
  - Modal L4 functions `encode_visual_shard(...)` (optional when `visual_shards > 1`, e.g., `finance_en`) and `extract_stage1_subset(slug: str, domain: str, revision: str, version: str, query_rows: list[dict[str, str]], excluded_doc_ids: list[str], visual_shards: int = 1) -> bytes`:
    - Verifies `query_rows` keys strictly subset of `{"query_id", "query", "language"}` (rejects forbidden keys!).
    - For `version == "v3"`, reads native `markdown` column; for `version == "v2"`, reloads `/jev/qpaf-qarf-multiseed-20261209/<slug>/ocr_texts.json.gz` and verifies exact `page_ids` match!
    - Runs `BM25` + `BGE-M3` + `ColQwen2.5` (NO Qwen!), takes top-200 union per channel, saves `/jev/qpaf-qarf-multiseed-20261209/<slug>/stage1_cache.json.gz` (with `page_to_doc`, `queries`, `candidates` `{page_ids, raw_scores}`, `excluded_doc_ids`), commits Volume, returns compact manifest JSON bytes (`page_count`, `doc_count`, `query_count`, `gpu_seconds`, `stage1_sha256`, `page_to_doc` for local cluster building).
- Produces in `modal_train_eval_cpu.py`:
  - `SEEDS = (20260820, 20260821, 20260822)`, `TUNING_GRID = [(0.005, 0.0), (0.005, 1e-4), (0.01, 0.0), (0.01, 1e-4), (0.02, 0.0), (0.02, 1e-4)]`, `CANONICAL_CONFIG = (0.01, 0.0)`.
  - `assert_no_test_label_leak(qrels_train: dict, qrels_val: dict, forbidden_ids: set[str]) -> None`
  - `select_best_grid_config(grid_val_scores: dict[tuple[float, float], dict[int, float]], *, tie_tol: float = 1e-12) -> tuple[float, float]` (maximizes 3-seed mean `val_clean` `nDCG@10`; exact tie-break: canonical `(0.01, 0.0)` first within `tie_tol`, then smaller `lr`, then smaller `wd`).
  - Modal CPU function `train_and_score_all(...) -> bytes`:
    - Verifies M2.8 `raw_scores.parquet` SHA-256 (`56d0c82e...`), asserts zero test/diagnostic/confirmation ID overlap in `qrels_train`/`qrels_val`.
    - Fits `trained static` (66-point simplex grid on `train_clean`).
    - Trains all 72 models (`QARF-v1`, `QPAF-v1`, `QARF-SA`, `QPAF-SA` × 6 `(lr, wd)` × 3 seeds) on `train_clean`, evaluating `v1` epoch-by-epoch on `val_clean` (selecting independent `best_epoch` per gate & seed!) and `SA` weight-averaged epochs `20..40` on `val_clean`.
    - Selects locked `Tuned` config per gate via `select_best_grid_config` AND locks `Shared-recipe` `(0.01, 0.0)` for all 4 gates.
    - Scores all 5 rows (`trained_static`, `qarf_v1`, `qpaf_v1`, `qarf_sa`, `qpaf_sa`) × 3 seeds for BOTH `tuned` and `shared_recipe` tracks on:
      1. `vidoseek_test_clean` (228q)
      2. Phase-1 ViDoRe V3 (`hr`, `pharmaceuticals`, `industrial` read from `/jev/controlled-ablation-20261209/<slug>/stage1_cache.json.gz`)
      3. All 4 untouched confirmation subsets (`finance_en`, `biomedical`, `esg`, `economics` read from `/jev/qpaf-qarf-multiseed-20261209/<slug>/stage1_cache.json.gz`)
    - Persists full predictions + serialized weights/grid summary to `/jev/qpaf-qarf-multiseed-20261209/train_eval_bundle.json.gz` and returns JSON bytes (pure `$0.00` GPU!).

- [ ] **Step 1: Append failing tests (`TestModalWorkersAndGrid`) to `evidence/test_multiseed.py`**

Tests to include:
- `test_v1_shared_recipe_allows_independent_best_epochs_and_tie_break_order`: verify `select_best_grid_config` picks canonical `(0.01, 0.0)` on tie within `1e-12`, else smaller `lr`, else smaller `wd`; and verify a mock `Shared-recipe v1` grid summary records distinct `best_epoch` per gate (`QARF-v1` vs `QPAF-v1`) on the same seed without raising.
- `test_v2_ocr_preserves_empty_pages_for_visual_channel`: verify `normalize_ocr_result("", timed_out=False)` and `normalize_ocr_result("   \n")` return `text == ""`, `status == "NO_TEXT_DETECTED"`, `preserve_page is True`.
- `test_trainer_rejects_test_diagnostic_and_confirmation_ids_in_qrels`: verify `assert_no_test_label_leak` raises `ValueError` whenever any `test_clean`, Phase-1 ViDoRe, or confirmation ID appears in `qrels_train` or `qrels_val`.
- `test_stage1_rejects_forbidden_query_fields_and_enforces_2p50_budget_cap`: verify `modal_stage1_extract.validate_query_rows` rejects `gpt-4o-reasoning` / `raw_answers`, and `check_and_record_budget` blocks when cumulative or estimated next spend exceeds `$2.50` USD.
- `test_modal_workers_isolated_root_import_and_budget_guard`: copy each of `modal_v2_ocr.py`, `modal_stage1_extract.py`, `modal_train_eval_cpu.py` into an isolated temp dir mimicking `/root/` with mocked `modal.is_local() == False` and verify each imports cleanly with zero `FileNotFoundError` / repo-relative import errors.

- [ ] **Step 2: Run test to verify RED**

Run: `python -m unittest docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/test_multiseed.py -v`
Expected: FAIL (`ModuleNotFoundError`). Capture `evidence/t3-red.txt`.

- [ ] **Step 3: Implement `modal_v2_ocr.py`, `modal_stage1_extract.py`, and `modal_train_eval_cpu.py`**

Implement all 3 workers cleanly with pure-stdlib local entrypoints (compatible with `.venv/Scripts/modal.exe` on Windows where local `torch`/`pyarrow` are unavailable!). All PyTorch/PyArrow/PIL/Tesseract imports stay strictly inside remote Modal function bodies.

- [ ] **Step 4: Run full TDD suite to verify GREEN**

Run:
- `python -m unittest docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/test_multiseed.py -v`
- `python -m unittest docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/test_ablation.py -v`
- `python -m unittest discover -s tests -p "test_external*.py" -v`
- `.venv/Scripts/python.exe -c "import sys; sys.path.insert(0, 'docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence'); import modal_v2_ocr, modal_stage1_extract, modal_train_eval_cpu; print('MODAL_VENV_IMPORTS_OK')"`

Expected: ALL pass (0 failures). Capture `evidence/test-suite-green.txt`.

- [ ] **Step 5: Commit Task 3**

```powershell
git add docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/modal_v2_ocr.py docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/modal_stage1_extract.py docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/modal_train_eval_cpu.py docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/test_multiseed.py docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/t3-red.txt docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/test-suite-green.txt
git commit -m "feat(multiseed): add Modal CPU V2 OCR, L4 Stage-1 extractor, and CPU 72-run multi-seed trainer with TDD suite"
```

---

### Task 4: Phase-A Execution — Label-Free Overlap Audit, V2 Tesseract OCR (CPU) & Confirmation Stage-1 (L4)

**Files:**
- Create: `docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/confirmation-overlap-audit.json`
- Create: `docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/confirmation-queries-manifest.json`
- Create: `docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/v2-ocr-summary.json`
- Create: `docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/stage1-summary.json`
- Create: `docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/budget-ledger.json`
- Create: `docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/*.calls.json` & `*.log` (for OCR + Stage-1 jobs)

**Interfaces:**
- Consumes: `audit_confirmation.py`, `modal_v2_ocr.py`, `modal_stage1_extract.py`.
- Produces: Locked confirmation query manifest + overlap audit + persistent Volume caches `/jev/qpaf-qarf-multiseed-20261209/<slug>/stage1_cache.json.gz` for all 4 confirmation subsets + local `page_to_doc.json` under `.cache/qpaf-qarf-multiseed-20261209/` (ZERO `qrels` touched!).

- [ ] **Step 1: Run label-free overlap audit & lock confirmation query manifest**

Run `audit_confirmation.py` locally against all 4 pinned HF confirmation subsets and all prior sets (`ViDoSeek`, Phase-1 `ViDoRe V3`, `Live CS`, optional `ViMDoc`). Verify `qrels` was NEVER requested, inspect exact `audit_scope`, `excluded_doc_ids`, `excluded_query_ids`, and locked query counts $N_d$ across the 4 subsets.

- [ ] **Step 2: Run Modal CPU Tesseract 5.3.0 OCR (`$0.00` GPU) on 3 ViDoRe V2 subsets**

Run `.venv/Scripts/modal.exe run` on `modal_v2_ocr.py` for `biomedical`, `esg`, and `economics` (`PYTHONUTF8=1`, `PYTHONIOENCODING=utf-8`). Record `v2-ocr-summary.json` (total pages = `3,006` minus any excluded docs, `NO_TEXT_DETECTED` counts, `0` unpreserved visual pages, SHA-256 of Volume `ocr_texts.json.gz`), plus call journals/logs.

- [ ] **Step 3: Run Modal L4 Stage-1 3-channel extraction (`<= $2.50` cap, NO Qwen) on all 4 confirmation subsets**

Run `.venv/Scripts/modal.exe run` on `modal_stage1_extract.py` sequentially for `economics` (452p), `biomedical` (1,016p), `esg` (1,538p), and `finance_en` (2,942p; `visual_shards=1` or `2` if needed). After EACH subset, update & verify `evidence/budget-ledger.json` stays well under `$2.50` USD and verify `page_count`, `doc_count`, `query_count` match `confirmation-queries-manifest.json`. Save per-subset `page_to_doc.json` under `.cache/qpaf-qarf-multiseed-20261209/confirmation/<slug>/`.

- [ ] **Step 4: Verify zero forbidden files and commit Phase-A evidence**

Run `git status --short` (confirm zero `.parquet`, zero OCR text, zero `qrels` tracked/untracked in worktree), then commit all Phase-A manifests, summaries, call journals, logs, and `budget-ledger.json`.

---

### Task 5: Phase-B Execution — CPU 72-Run Multi-Seed Training, Policy Locking & Diagnostic Evaluation (`$0.00` GPU)

**Files:**
- Create: `docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/training-grid-summary.json`
- Create: `docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/frozen-policy.json`
- Create: `docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/diagnostic-vidoseek-clean-results.json`
- Create: `docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/diagnostic-vidore-p1-results.json`
- Create: `docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/train-eval-cpu.calls.json` & `train-eval-cpu.log`

**Interfaces:**
- Consumes: `modal_train_eval_cpu.py`, `multiseed_engine.py`, verified M2.8 `raw_scores.parquet` (`56d0c82e...`), `splits_clean.json`, `qrels_train_clean.json`, `qrels_val_clean.json`, Phase-1 Volume caches `/jev/controlled-ablation-20261209/`, new confirmation Volume caches `/jev/qpaf-qarf-multiseed-20261209/`.
- Produces: Locked `frozen-policy.json` (`qrels_confirmation_read: false`), full `72`-run grid summary (`val_clean` per-seed & 3-seed means + `v1` `best_epoch` per gate & seed), diagnostic JSONs for `ViDoSeek test_clean` and Phase-1 `ViDoRe V3`, and local unsealed confirmation predictions stored in `.cache/qpaf-qarf-multiseed-20261209/confirmation/predictions_raw.json`.

- [ ] **Step 1: Execute `modal_train_eval_cpu.py` on Modal CPU (`$0.00` GPU)**

Verify `assert_no_test_label_leak` logs pass, all 72 gate trainings finish with finite parameters, `trained static` anchor matches Phase-1 `train_clean` fit, and predictions for diagnostic + confirmation sets are returned and written cleanly to `.cache/qpaf-qarf-multiseed-20261209/`.

- [ ] **Step 2: Lock `frozen-policy.json` & commit `training-grid-summary.json`**

Run `multiseed_engine.py lock-policy` writing `evidence/frozen-policy.json` (`qrels_confirmation_read: false`, locked Tuned & Shared-recipe configs, SHA-256 of inputs & Stage-1 caches).

- [ ] **Step 3: Evaluate diagnostic sets (`test_clean` and Phase-1 ViDoRe V3) locally**

Run `multiseed_engine.py eval-diagnostic` on `ViDoSeek test_clean` (228q / 58 clusters) and Phase-1 `ViDoRe V3` (`hr`/`pharmaceuticals`/`industrial` — 965q / stratified within-domain clusters), writing `evidence/diagnostic-vidoseek-clean-results.json` and `evidence/diagnostic-vidore-p1-results.json`. Confirm zero confirmation `qrels` have been downloaded or read!

- [ ] **Step 4: Commit Phase-B evidence**

Verify clean git status (zero raw predictions or `qrels` in worktree) and commit `training-grid-summary.json`, `frozen-policy.json`, both diagnostic result JSONs, and Modal CPU call log/journal.

---

### Task 6: Phase-C Execution — Seal Confirmation Predictions & Single One-Time Open (`$0.00` GPU)

**Files:**
- Create: `docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/confirmation-predictions.seal.json`
- Create: `docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/confirmation-results.json`

**Interfaces:**
- Consumes: `multiseed_engine.py` (`seal` & `open`), `evidence/frozen-policy.json`, `evidence/confirmation-queries-manifest.json`, `.cache/qpaf-qarf-multiseed-20261209/confirmation/predictions_raw.json`, and (ONLY in Step 2 after seal commit!) pinned HF `qrels` parquets parsed strictly through `parse_qrels_allow_list`.
- Produces: Immutable SHA-256 seal receipt (`qrels_read: false`, `sealed_utc < opened_utc`) committed BEFORE opening, and create-once `confirmation-results.json` with full `Confirmation Pooled`, `Macro-4`, `V3-only`, `V2-pooled`, per-subset, per-seed (`20260820/21/22`), seed-averaged, separate `3-seed score-averaged ensemble`, `K_d` cluster counts (incl. `K_finance_en == 1` check), `queries_affected_by_doc_exclusion`, `queries_without_positive`, optional `answerable_unaffected_queries` sensitivity, and pre-registered verdict classification.

- [ ] **Step 1: Seal confirmation predictions (ZERO `qrels` read) and commit seal receipt**

Run `multiseed_engine.py seal` producing `.cache/qpaf-qarf-multiseed-20261209/confirmation/predictions_sealed.json` and `evidence/confirmation-predictions.seal.json` (`qrels_read: false`). Commit `evidence/confirmation-predictions.seal.json` BEFORE downloading any confirmation `qrels`!

- [ ] **Step 2: Download confirmation `qrels` ONCE (allow-list only) & run `multiseed_engine.py open`**

Download pinned `qrels/*` parquets for the 4 confirmation subsets into `.cache/qpaf-qarf-multiseed-20261209/confirmation/_qrels_downloads/`, verify `sealed_utc < opened_utc`, and run `multiseed_engine.py open` (create-once) writing `evidence/confirmation-results.json`.

- [ ] **Step 3: Inspect & commit `confirmation-results.json`**

Verify all finite numbers, exact locked query counts, cluster counts $K_d$, `K_finance_en` guard behavior, and pre-registered verdict JSON fields, then commit `evidence/confirmation-results.json`.

---

### Task 7: Final Vietnamese Report, Independent Verification Suite & SHA-256 Manifest

**Files:**
- Create: `docs/reports/tasks/qpaf-qarf-multiseed-20261209/README.md`
- Create: `docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/workflow.md`
- Create: `docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/verify_bundle.py`
- Create: `docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/verification.json`
- Create: `docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/hashes.json`

**Interfaces:**
- Consumes: All committed JSON evidence from Tasks 4–6.
- Produces: Complete defense-ready Vietnamese `README.md` (with every table required by spec §5 & §7 and exact statistical wording from spec §5.2–§5.3), `workflow.md` (exact commands, Modal App URLs, SHA-256 receipts, budget ledger), independent `verify_bundle.py` (`--check-hashes`, `--require-local-cache`, `--check-branch-base` — fresh-clone and post-merge safe by default!), `verification.json`, and `hashes.json`.

- [ ] **Step 1: Implement `evidence/verify_bundle.py` (8 independent checks)**

Checks:
1. `1_unit_tests`: runs `test_multiseed.py`, `test_ablation.py`, and `tests/test_external*.py` (accepting `OK` / `OK (skipped=...)` via `UNITTEST_OK_RE`).
2. `2_seals_and_opening`: verifies `frozen-policy.json` (`qrels_confirmation_read is False`), `confirmation-predictions.seal.json` (`qrels_read is False`, `sealed_utc < opened_utc`, exact SHA-256 chain with `confirmation-results.json`), plus local `.cache` file check when present on disk (required only when `--require-local-cache` is passed).
3. `3_audit_and_schema_hygiene`: verifies `confirmation-overlap-audit.json` & `confirmation-queries-manifest.json` contain zero forbidden fields (`gpt-4o-reasoning`, `raw_answers`, `answer`, `summary`, `is-answerable`, `content_type`, `bounding_boxes`), exact 4 pinned HF SHAs, and locked $N_d$ match `confirmation-results.json`.
4. `4_results_and_verdict_recomputation`: verifies zero NaN/Inf across all JSONs, independently recomputes `Confirmation Pooled` weights, `Macro-4` means, `K_finance_en == 1` guard, Axis 1 / Axis 2 / reconciliation verdicts, and confirms `3-seed score-averaged ensemble` is kept separate from primary seed-averaged results.
5. `5_budget_ledger`: independently recomputes GPU-seconds × `$0.000206` and asserts total `<= $2.50` USD and exact match with `stage1-summary.json`.
6. `6_git_hygiene`: confirms zero forbidden files (`.parquet`, `resolved_pages.json`, `ocr_texts*`, `qrels*`, `*.pt`), zero modifications to `docs/reports/tasks/qpaf-controlled-ablation-20261209/`, clean working tree outside task dir, and gates `2295b34..HEAD` single-branch diff check behind `--check-branch-base`.
7. `7_markdown_links`: resolves all relative links and Modal app URLs in `README.md` and `evidence/workflow.md`.
8. `8_hashes_manifest` (`--check-hashes`): verifies `evidence/hashes.json` matches every other tracked task file byte-for-byte and `verification.json` has `overall_passed: true`.

- [ ] **Step 2: Write `README.md` and `evidence/workflow.md`**

Report all required tables verbatim from committed JSONs (zero transcription errors!):
- Executive summary with pre-registered verdict (exact §5.3 wording; if `K_finance_en == 1`, explicitly state conditional Finance CI & `V2-pooled` replication check; if `QPAF-SA − static` passes, state strictly "lợi thế `nDCG@10` ở tầng 1 khi tắt Qwen").
- Table 1 (Primary): Confirmation Pooled & Macro-4 — 5 rows × 3 seeds (`20260820/21/22` + 3-seed mean) + `QPAF − QARF` & `QPAF − static` paired deltas, stratified cluster CI95, W/T/L, G3 `+0,01` ref, Bonferroni `97,5%` secondary check — for BOTH `Tuned` and `Shared-recipe`.
- Table 2: Separate `V3-only` (`finance_en`, highlighting actual $K_{\text{finance\_en}}$), `V2-pooled` (3 V2 EN subsets), and per-subset breakdown (`N_d`, actual docs, $K_d$, OCR/markdown source, audit exclusions & `queries_without_positive` sensitivity if > 0).
- Table 3 (Secondary, explicitly separated): `3-seed score-averaged ensemble` results.
- Table 4 (Diagnostic): `ViDoSeek test_clean` (228q / 58 clusters) and Phase-1 `ViDoRe V3` (`hr`, `pharmaceuticals`, `industrial` — 965q) + `training-grid-summary` (selected `(lr, wd)` & `v1` `best_epoch` per gate & seed).
- Table 5: Budget ledger (`<= $2.50` USD), cached Modal Volume artifacts, honest limitations, and parameterized PowerShell reproduction commands (`$repoRoot = (git rev-parse --show-toplevel).Trim()`).

- [ ] **Step 3: Run `verify_bundle.py`, generate `hashes.json`, commit, and re-verify**

Run:
1. `python docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/verify_bundle.py --require-local-cache --check-branch-base` (writes `verification.json`)
2. Generate `evidence/hashes.json` covering all other tracked task files.
3. Commit Task 7 files cleanly.
4. Run BOTH post-commit verification commands and confirm exit `0` (`overall_passed: true`):
   - `python docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/verify_bundle.py --check-hashes`
   - `python docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/verify_bundle.py --check-hashes --require-local-cache --check-branch-base`
