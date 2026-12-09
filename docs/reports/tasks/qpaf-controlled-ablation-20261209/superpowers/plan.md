# Controlled Static vs QPAF + Qwen4B Ablation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement, test, and execute the Phase-1 controlled ablation (Spec §1–7) measuring how much quality changes when replacing QPAF (`QPAF-SA` primary, `QPAF-v1` secondary) with fixed static weights under identical 3-channel retrieval, top-20 shortlist, `Qwen3-Reranker-4B`, and locked shared $\lambda$ on clean document-disjoint ViDoSeek and three untouched English ViDoRe V3 domains.

**Architecture:** Pure-Python/NumPy local modules handle M2.8/M2.6 SHA-256 verification, leak-free document/family splitting, shortlist union/cache deduplication, Table A/B (within-$S$) and Table C (full-pool F9) scoring, SHA-256 prediction sealing, create-once qrels opening, and document-clustered 10,000-draw bootstrap evaluation. Thin Modal workers handle PyTorch gate training on CPU (`train_clean`/`val_clean` labels only), label-free 1-pass corpus encoding + top-200 3-channel retrieval per ViDoRe V3 domain on L4, and label-free sharded `Qwen3-Reranker-4B` scoring on deduplicated union pairs persisted directly to Modal Volume `jev-khuong`.

**Tech Stack:** Local `C:\ProgramData\anaconda3\python.exe` (`numpy`, `pandas`, `pyarrow`, `unittest`, stdlib); Modal CLI `.venv/Scripts/modal.exe` (profile `tlcn-group1`, volume `jev-khuong`, L4 GPU, `requirements/m22-modal.lock`); pinned HF checkpoints (`BAAI/bge-m3`, `vidore/colqwen2.5-v0.2`, `Qwen/Qwen3-Reranker-4B`).

**Spec:** `docs/reports/tasks/qpaf-controlled-ablation-20261209/superpowers/spec.md`

## Global Constraints

- Worktree & branch: `.worktrees/qpaf-controlled-ablation-20261209` on `research/qpaf-controlled-ablation-20261209`; all task artifacts under `docs/reports/tasks/qpaf-controlled-ablation-20261209/`; raw OCR/markdown and `.parquet` caches stay outside git (under `.cache/controlled-ablation-20261209/` and Modal Volume `/jev/controlled-ablation-20261209/`).
- Verified ViDoSeek inputs (mandatory SHA-256 check before use):
  - `raw_scores.parquet` (`EXPANSION-001`): `C:/Users/lanph/OneDrive/Desktop/Artificial_Intelligent_Project/.cache/m52-inputs/raw_scores.parquet`, SHA-256 `56d0c82efda9264c117611ddd7135fe2384b68a3ec60fbdfd80fb964c386622b` (backup: Modal Volume `qpaf-m28-score-cache`).
  - `resolved_pages.json` (M2.6 OCR): `C:/Users/lanph/OneDrive/Desktop/Artificial_Intelligent_Project/results/m2.6/RUN-QPAF-M2_6-FULL-OCR-001-20261019T135838Z-A01/output/resolved_pages.json`, SHA-256 `d3a6b633b70fcd0e63a0bf94122e876ed5e7677e000d7320f71243e3a0a3eb8c`.
  - M5.3 `QPAF-v1` checkpoint (seed `20260821`): SHA-256 `6a379d5eea7f2efe4be5fe0d93a64360a674c29ca5b1c53f1590c692cc760a66`.
  - `ec12` TEST-172 Qwen4B raw score cache (3,440 pairs): `C:/Users/lanph/.codex/worktrees/ec12/Artificial_Intelligent_Project/docs/reports/tasks/jev-khuong-full-evaluation-20261122/evidence/vidoseek-raw-scores/qwen-4b.json`.
- Pinned ViDoRe V3 English domains:
  - `vidore/vidore_v3_pharmaceuticals` @ `3abd4aa8a9445fb5538a78a19ba50bd57bd22b5c` (53 PDFs, 2,313 pages, 364 EN queries)
  - `vidore/vidore_v3_industrial` @ `e26c864724f5dd71a3d7d739272d95637764cee9` (28 PDFs, 5,244 pages, 283 EN queries)
  - `vidore/vidore_v3_hr` @ `0cdf0979f2c5a0fd3e335e6373b9da48a9fe3bc3` (16 PDFs, 1,110 pages, 318 EN queries)
- Pinned model revisions: `BAAI/bge-m3` @ `5617a9f61b028005a4858fdac845db406aefb181`; `vidore/colqwen2.5-v0.2` @ `dcbe8d9cede518bce830488364ba0e40c873645b`; `vidore/colqwen2.5-base` @ `92908120384b7a2110c5beda3ab29cbdb2c08e49`; `Qwen/Qwen3-Reranker-4B` @ `22e683669bc0f0bd69640a1354a6d0aebcfeede5` (bf16, `max_length=1024`, raw `logit("yes") - logit("no")`).
- Locked parameters: `top_k = 20`, `channel_depth = 200` (ViDoRe V3), tie-break by UTF-8 `page_id` ascending, transfer static anchor `[0.0, 0.1, 0.9]`, $\lambda_{\text{transfer}} = 0.8$, bootstrap `10,000` draws seed `20261209`, split seed `20261209`, gate seed `20260820`.
- Four explicit label trust zones (Spec §6.2): local `split_vidoseek.py` partitions legacy ViDoSeek qrels without scoring; `modal_train_gates.py` receives `qrels_train_clean.json`, `qrels_val_clean.json`, and M2.8 `qrels_development.json` ONLY (refuses any test IDs); `modal_vidore_stage1.py` & `modal_qwen_score.py` receive ZERO qrels; `ablation_engine.py open` reads sealed/external test qrels strictly once (create-once) after SHA-256 seal check.
- Two reproducibility tolerances (Spec §4.3): deterministic replay from saved predictions `<= 1e-12`; fresh bf16 GPU Qwen4B vs `ec12` cache reports `max_abs_diff`, `mean_abs_diff`, `spearman_r` (expected `>= 0.999`, `max_abs_diff <= 0.15`) plus rank/metric deltas separately.
- Single primary confirmatory test (Spec §5.2): Table A on $S = C_{\text{static}}$ on ViDoRe V3 pooled (965 EN queries, document-clustered CI95), $\Delta = (\text{static+Qwen4B} \mid S_{\text{static}}) - (\text{QPAF-SA+Qwen4B} \mid S_{\text{static}})$, non-inferiority requires BOTH `CI95_lower(ΔnDCG@10) > -0.005` AND `CI95_lower(ΔHit@1) > -1.0 pp`.
- Modal guardrails: `$env:PYTHONUTF8 = "1"`, `$env:PYTHONIOENCODING = "utf-8"`, JSON `bytes` return only, persist shards to Volume before return, durable `*.calls.json`, `retries=0`, `timeout=1800`, `max_containers=4`, hard budget ledger cap **`$5.00 USD`** at `$0.000206/L4-second`.

## Review Focus

1. **Wrong `raw_scores.parquet` or OCR snapshot silently loaded** (e.g. `data/raw_scores.parquet` SHA `106085da…` instead of M2.8 `EXPANSION-001` SHA `56d0c82e…`): `verify_sha256` must abort before splitting, training, or cache lookup. *(Pinned in Task 1.)*
2. **Cross-shortlist `+2` promotion leakage in Table A**: scoring `QPAF-SA` inside `S = top20(static)` must restrict ranking strictly to the 20 pages of `S` so `λ = 0` preserves stage-1 order *inside `S`* without promoting outside pages or mixing shortlist effects. *(Pinned in Task 2.)*
3. **Multi-PDF positive queries, zero-positive queries, or tampered seals in evaluation**: cluster bootstrap must group by connected components of `(query_id, doc_id)`, preserve zero-positive queries in the denominator, refuse 1-byte post-seal edits, and refuse overwriting an already-opened result file. *(Pinned in Task 3.)*
4. **Modal container path-depth import breakage, non-JSON return, or test-label leakage into trainer**: `modal.Image` setup must live under `if modal.is_local():`, every worker must import cleanly from an isolated `/root/` path, shard merge must reject duplicate/missing queries, and `modal_train_gates.py` must reject any qrels containing test query IDs. *(Pinned in Task 4.)*
5. **Silent budget overrun across Modal jobs**: `budget_guard.py` must persist metered L4 seconds/USD after each job and refuse launching any step whose metered + projected USD exceeds `$5.00`. *(Pinned in Task 4.)*

---

## File Structure Map

All code and evidence live under `TASK = docs/reports/tasks/qpaf-controlled-ablation-20261209`:

- Create: `$TASK/evidence/split_vidoseek.py` — M2.8/M2.6 SHA-256 verification + connected-component 65/15/20 document/family split + 3-way qrels separation.
- Create: `$TASK/evidence/ablation_math.py` — pure-NumPy normalization, UTF-8 top-k, union shortlist, cache key/hit/miss resolver, Table A/B `score_in_shortlist`, Table C `score_full_pool`, bf16 parity stats.
- Create: `$TASK/evidence/ablation_engine.py` — CLI (`lock-policy`, `build-pairs`, `seal`, `open`, `replay-historical`, `verify`) implementing metrics, connected-component document-clustered bootstrap, primary non-inferiority decision, and create-once sealing.
- Create: `$TASK/evidence/budget_guard.py` — `$5.00` hard cap ledger (`budget-ledger.json`) tracker and pre-launch guard.
- Create: `$TASK/evidence/modal_train_gates.py` — Modal CPU worker wrapping `src/qpaf/lab` & `src/qpaf/m24` (`train_clean`/`val_clean` + M2.8 970 dev parity; refuses test IDs).
- Create: `$TASK/evidence/modal_vidore_stage1.py` — label-free Modal L4 worker for 1-pass ViDoRe V3 corpus encoding + BM25/BGE-M3/ColQwen2.5 top-200 + stage-1 gate scores + deduplicated union pair export to Volume.
- Create: `$TASK/evidence/modal_qwen_score.py` — label-free sharded Modal L4 `Qwen3-Reranker-4B` worker with durable call journal and Volume shard persistence.
- Create: `$TASK/evidence/test_ablation.py` — complete TDD unittest suite for Tasks 1–4.
- Create (Tasks 5–7): `$TASK/README.md`, `$TASK/evidence/workflow.md`, `$TASK/evidence/frozen-policy.json`, `$TASK/evidence/budget-ledger.json`, sealed prediction/result/verification JSONs, and `$TASK/evidence/hashes.json`.

---

### Task 1: M2.8/M2.6 Input Verification & Clean Document-Disjoint ViDoSeek Split

**Files:**
- Create: `docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/split_vidoseek.py`
- Create: `docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/test_ablation.py`

**Interfaces:**
- Consumes: M2.8 bundle dir (`queries.json`, `qrels_development.json`, `qrels_test_sealed.json`, `splits/*.txt`), `vidoseek.json`, M2.8 `raw_scores.parquet` (SHA-256 `56d0c82e…`), M2.6 `resolved_pages.json` (SHA-256 `d3a6b633…`).
- Produces:
  - `verify_sha256(path: Path, expected: str) -> str` (raises `ValueError` on mismatch)
  - `build_clean_split(items: list[dict], qrels_all: dict[str, dict[str, int]], *, seed: int = 20261209, ratios: tuple[float, float, float] = (0.65, 0.15, 0.20)) -> dict` returning `{"splits": {"train_clean": [...], "val_clean": [...], "test_clean": [...]}, "doc_to_split": {...}, "component_count": int, "stats": {...}}`
  - `partition_qrels(qrels_all: dict[str, dict[str, int]], splits: dict[str, list[str]]) -> dict[str, dict[str, dict[str, int]]]`
  - CLI `python split_vidoseek.py --bundle <dir> --vidoseek-json <path> --raw-scores <path> --ocr <path> --out-cache <dir> --manifest-out <path>` writing separated `qrels_train_clean.json`, `qrels_val_clean.json`, `qrels_test_clean_sealed.json` to `--out-cache` and committed manifest JSON (with split IDs & SHA-256s, zero OCR/qrels content) to `--manifest-out`.

- [ ] **Step 1: Write failing tests in `test_ablation.py` for SHA-256 verification and clean split invariants**

Add `TestCleanSplit`:
- `test_verify_sha256_rejects_wrong_file`: passing a temp file whose hash differs from `56d0c82efda9264c117611ddd7135fe2384b68a3ec60fbdfd80fb964c386622b` raises `ValueError`.
- `test_clean_split_has_zero_doc_and_family_overlap`: synthetic 30-doc, 120-query fixture with multi-query families (`doc_0`, `doc_1`), cross-doc connected component via shared positive doc, and `(query_type, source_type)` strata → asserts `0` doc overlap, `0` family prefix overlap, `0` component overlap across `train_clean`/`val_clean`/`test_clean`, union equals all 120 queries, deterministic across two calls with `seed=20261209`, and `partition_qrels` produces 3 disjoint dicts summing to all 120 queries.
- `test_clean_split_on_real_vidoseek_inputs`: runs `build_clean_split` on real `vidoseek.json` + M2.8 bundle → asserts total `1142` queries, `0` overlapping PDFs, `0` overlapping `uid` families, `test_clean` has `50 <= docs <= 65` and `180 <= queries <= 270`, and verifies exact SHA-256 of `.cache/m52-inputs/raw_scores.parquet` (`56d0c82e…`) and `resolved_pages.json` (`d3a6b633…`).

- [ ] **Step 2: Run test to verify it fails (RED) and save log**

Run (from worktree root):
`python -m unittest docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/test_ablation.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'split_vidoseek'`). Save output to `evidence/t1-red.txt`.

- [ ] **Step 3: Implement `split_vidoseek.py`**

Implement `verify_sha256`, connected-component grouping over `(file_name stem, uid prefix before _idx, positive page doc_id, normalized query text)`, deterministic stratified assignment of components to `(0.65, 0.15, 0.20)` using `np.random.default_rng(seed)` sorted by component size descending to hit target PDF/query proportions across `(query_type, source_type)`, `partition_qrels`, and CLI enforcing the exact M2.8 (`56d0c82e…`) and M2.6 (`d3a6b633…`) SHA-256 pins.

- [ ] **Step 4: Run test to verify it passes (GREEN) and generate the clean split manifest**

Run: `python -m unittest docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/test_ablation.py -v`
Expected: PASS (3/3). Save log to `evidence/t1-green.txt`.
Run CLI to materialize `.cache/controlled-ablation-20261209/vidoseek_clean/` (outside git) and `evidence/vidoseek-clean-split-manifest.json` (committed).

- [ ] **Step 5: Commit**

```powershell
git -C .worktrees/qpaf-controlled-ablation-20261209 add docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/split_vidoseek.py docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/test_ablation.py docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/vidoseek-clean-split-manifest.json docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/t1-red.txt docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/t1-green.txt
git -C .worktrees/qpaf-controlled-ablation-20261209 commit -m "feat(ablation): add verified M2.8 input check and clean document-disjoint ViDoSeek split"
```

---

### Task 2: Shortlist Union, Cache Matching & Two Ranking Formulas (`ablation_math.py`)

**Files:**
- Create: `docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/ablation_math.py`
- Modify: `docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/test_ablation.py`

**Interfaces:**
- Consumes: nothing from earlier tasks.
- Produces:
  - `minmax(values: np.ndarray) -> np.ndarray` (constant column maps to `0.0`, float64)
  - `ordered_positions(page_ids: Sequence[str], scores: np.ndarray) -> np.ndarray` (score desc, UTF-8 `page_id` bytes asc)
  - `top_k_pages(page_ids: Sequence[str], scores: np.ndarray, k: int = 20) -> list[str]`
  - `union_shortlists(shortlists_by_arm: dict[str, list[str]]) -> list[str]` (deduplicated, sorted by UTF-8 bytes)
  - `shortlist_overlap_stats(s_a: Sequence[str], s_b: Sequence[str]) -> dict[str, float]` (`jaccard`, `shared_count`, `diff_count`)
  - `score_in_shortlist(shortlist_ids: Sequence[str], base_by_page: dict[str, float], rerank_by_page: dict[str, float] | None, lam: float) -> list[tuple[str, float]]` (Table A & B: ranks strictly the `len(shortlist_ids)` pages in `S`, using `(1-lam)*minmax(base_S) + lam*minmax(rerank_S)`; at `lam=0` `rerank_by_page` may be `None` and preserves exact stage-1 order inside `S`; raises `ValueError` on missing/non-finite scores)
  - `score_full_pool(page_ids: Sequence[str], base_scores: np.ndarray, rerank_by_page: dict[str, float] | None, lam: float, k: int = 20) -> np.ndarray` (Table C / F9: `2 + (1-lam)*minmax(base[top]) + lam*minmax(rerank[top])` inside own top-`k`, `base` outside top-`k`; `lam=0` reproduces full-pool order)
  - `cache_pair_key(model: str, revision: str, prompt_sha256: str, max_length: int, query_text: str, page_id: str, ocr_text: str) -> str`
  - `resolve_cache(union_pairs: list[tuple[str, str]], queries: dict[str, str], ocr: dict[str, str], cache_map: dict[str, float], meta: dict) -> tuple[dict[tuple[str, str], float], list[tuple[str, str]]]` (returns `(hits, missing_pairs)`)
  - `bf16_parity_report(ref_scores: Sequence[float], new_scores: Sequence[float]) -> dict[str, float]` (`count`, `max_abs_diff`, `mean_abs_diff`, `spearman_r`)

- [ ] **Step 1: Write failing tests in `test_ablation.py` (`TestAblationMath`)**

Add tests covering:
- `test_score_in_shortlist_never_promotes_outside_pages_and_preserves_order_at_lambda_zero`: 30-page pool where `QPAF` ranks page `p25` #1 globally, `S = top20(static)` excludes `p25`; `score_in_shortlist(S, qpaf_scores, qwen_scores, lam=0.0)` returns exactly the 20 pages of `S` in `QPAF`'s exact within-`S` order (`p25` absent!), and at `lam=1.0` `static` and `QPAF` return identical rankings matching pure Qwen inside `S`.
- `test_score_full_pool_matches_f9_formula_and_preserves_full_order_at_lambda_zero`: asserts top-20 scores lie in `[2.0, 3.0]`, tail retains `base_scores`, `lam=0.0` preserves exact full-pool ranking of `base_scores`, constant score vectors yield finite numbers (`0.0`, no `NaN`).
- `test_utf8_tie_breaking_and_union_dedup`: verifies exact UTF-8 byte order tie-breaking and deduplication of `union_shortlists`, plus raises `ValueError` on missing or `NaN`/`inf` rerank score.
- `test_cache_key_matching_and_bf16_parity`: verifies exact hit reuse, OCR change invalidates cache key (moves pair to `missing`), and `bf16_parity_report` computes exact `max_abs_diff`, `mean_abs_diff`, and `spearman_r`.

- [ ] **Step 2: Run test to verify it fails (RED)**

Run: `python -m unittest docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/test_ablation.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'ablation_math'`).

- [ ] **Step 3: Implement `ablation_math.py`**

Implement all functions above in pure NumPy + stdlib `hashlib`. Use `np.lexsort((utf8_keys, -scores))` for exact UTF-8 tie breaking matching `src/qpaf/lab/heldout.py`.

- [ ] **Step 4: Run test to verify it passes (GREEN)**

Run: `python -m unittest docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/test_ablation.py -v`
Expected: PASS (all Task 1 + Task 2 tests).

- [ ] **Step 5: Commit**

```powershell
git -C .worktrees/qpaf-controlled-ablation-20261209 add docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/ablation_math.py docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/test_ablation.py
git -C .worktrees/qpaf-controlled-ablation-20261209 commit -m "feat(ablation): add shortlist union, cache key resolver, and separated Table A/B vs F9 ranking math"
```

---

### Task 3: Sealed Evaluation Engine, Historical Replay Parity & Document-Clustered Bootstrap (`ablation_engine.py`)

**Files:**
- Create: `docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/ablation_engine.py`
- Modify: `docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/test_ablation.py`

**Interfaces:**
- Consumes: `ablation_math.py` (`top_k_pages`, `union_shortlists`, `shortlist_overlap_stats`, `score_in_shortlist`, `score_full_pool`, `resolve_cache`, `bf16_parity_report`).
- Produces:
  - `score_ranking(ranked_pages: Sequence[str], qrels_q: dict[str, int], *, graded: bool) -> dict[str, float]` returning `ndcg10`, `recall1`, `recall3`, `recall20`, `hit1`, `hit3`, `hit20`, `relevant_in_top20` (zero-positive queries kept in denominator as `0.0` with flag `has_positive=False`; ViDoRe V3 `graded=True` uses linear 1/2 gains and ideal DCG over all positive qrels, matching Dec 9 `benchmark.py`).
  - `connected_doc_clusters(query_ids: Sequence[str], qrels: dict[str, dict[str, int]], page_to_doc: dict[str, str], fallback_doc_by_query: dict[str, str] | None = None) -> dict[str, str]` (union-find over `(query_id, doc_id)` edges so multi-PDF queries collapse into one cluster).
  - `clustered_paired_bootstrap(a_by_q: dict[str, float], b_by_q: dict[str, float], cluster_of_q: dict[str, str], *, draws: int = 10_000, seed: int = 20261209) -> dict` returning `delta`, `ci95`, `wins`, `ties`, `losses`, `queries`, `clusters` for `a - b`.
  - `evaluate_primary_non_inferiority(ndcg_boot: dict, hit1_boot: dict, *, ndcg_tol: float = -0.005, hit1_tol: float = -0.01) -> dict` returning `{"passed": bool, "ndcg10_pass": bool, "hit1_pass": bool, "ndcg10_ci95_lower": float, "hit1_ci95_lower": float}`.
  - `select_symmetric_lambda(val_static_ndcg: dict[float, float], val_qpaf_ndcg: dict[float, float]) -> float` (tie -> smaller $\lambda$).
  - `build_ablation_predictions(dataset_pack: dict, gate_scores: dict[str, dict[str, dict[str, float]]], qwen_scores: dict[tuple[str, str], float], *, shared_lambda: float, extra_lambdas: Sequence[float] = ()) -> dict` (builds all Table A `S=static` & `S=qpaf_sa`, Table B pure-Qwen & fixed-static-prior, and Table C full-pool rankings deterministically).
  - `seal_predictions(predictions: dict, policy_path: Path, out_pred: Path, out_seal: Path) -> dict` (create-once `xb`/`x`, writes canonical JSON + SHA-256 seal).
  - `open_and_score(pred_path: Path, seal_path: Path, policy_path: Path, qrels: dict, page_to_doc: dict, out_result: Path, *, graded: bool) -> dict` (create-once; fails if `out_result` exists or SHA-256 differs by 1 byte).
  - CLI subcommands: `lock-policy`, `build-pairs`, `seal`, `open`, `replay-historical`.

- [ ] **Step 1: Write failing tests in `test_ablation.py` (`TestAblationEngine`)**

Add tests covering:
- `test_historical_vidoseek_test172_replay_matches_within_1e12`: replays committed `results/lab/vidoseek/heldout/test_predictions.csv.gz` + M2.8 `qrels_test_sealed.json` through `score_ranking` → asserts all 5 rows (`static`, `qarf`, `qpaf`, `f7_static_qwen4b`, `f9_qpaf_qwen4b`) match committed `heldout_result.json` on `ndcg10`, `recall1`, `recall3` with max diff `<= 1e-12`.
- `test_graded_ndcg_and_hit_match_vidore_formula`: synthetic multi-positive graded 1/2 query (`2` relevant pages grade 2 and grade 1, plus 1 zero-positive query kept in denominator) verifies exact linear-gain nDCG@10, Hit@1/@3/@20, Recall@1/@3/@20 (`<= 1e-12` against Dec 9 `benchmark.py` formula; and if `b8dd/.../live-predictions.json` is present on disk, verifies exact `<= 1e-12` metric parity on `live-results.json` arms).
- `test_connected_doc_clusters_and_cluster_bootstrap`: synthetic fixture where `q1` has positives in `docA` & `docB` and `q2` has positive in `docB` → asserts `q1` and `q2` receive the same cluster ID; verifies bootstrap resamples clusters (deterministic with `seed=20261209`, cluster count matches expected).
- `test_primary_non_inferiority_rule_checks_both_lower_bounds`: asserts `passed=True` only when BOTH `ndcg_ci_low > -0.005` AND `hit1_ci_low > -0.01`; fails if either bound crosses tolerance even when delta >= 0 or CI includes 0.
- `test_seal_and_open_reject_tamper_and_overwrite`: modifying 1 byte of sealed prediction or policy causes `open_and_score` to raise `ValueError`; calling `open_and_score` a second time on existing `out_result` raises `FileExistsError`.
- `test_matrix_isolation_shortlist_vs_prior`: synthetic 4-query fixture verifies Table A (`S=static`) isolates prior blending, Table B (`λ=1.0`) isolates shortlist recall/quality, and Table C matches natural pipeline.

- [ ] **Step 2: Run test to verify it fails (RED)**

Run: `python -m unittest docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/test_ablation.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'ablation_engine'`).

- [ ] **Step 3: Implement `ablation_engine.py`**

Implement all functions and CLI subcommands in pure Python/NumPy/Pandas/PyArrow. Verify symmetric $\lambda_{\text{transfer}}$ selection directly reproduces `0.8` from `results/lab/vidoseek/vidoseek-f7_qwen4b.json` & `vidoseek-f9_stack_qwen4b.json`.

- [ ] **Step 4: Run test to verify it passes (GREEN)**

Run: `python -m unittest docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/test_ablation.py -v`
Expected: PASS (all Tasks 1–3 tests including `<= 1e-12` replay of `heldout_result.json`).

- [ ] **Step 5: Commit**

```powershell
git -C .worktrees/qpaf-controlled-ablation-20261209 add docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/ablation_engine.py docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/test_ablation.py
git -C .worktrees/qpaf-controlled-ablation-20261209 commit -m "feat(ablation): add sealed evaluation engine, clustered bootstrap, and 1e-12 historical replay check"
```

---

### Task 4: Budget Guard & Label-Safe Modal Workers (`budget_guard.py`, `modal_train_gates.py`, `modal_vidore_stage1.py`, `modal_qwen_score.py`)

**Files:**
- Create: `docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/budget_guard.py`
- Create: `docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/modal_train_gates.py`
- Create: `docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/modal_vidore_stage1.py`
- Create: `docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/modal_qwen_score.py`
- Modify: `docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/test_ablation.py`

**Interfaces:**
- Consumes: `ablation_math.py`, `src/qpaf/lab/*`, `src/qpaf/m12/*`, `src/qpaf/m24/*`.
- Produces:
  - `budget_guard.py`:
    - `BudgetExceededError(RuntimeError)`
    - `check_can_spend(ledger_path: Path, projected_usd: float, *, cap_usd: float = 5.0) -> dict` (raises `BudgetExceededError` if `spent + projected_usd > cap_usd`)
    - `record_spend(ledger_path: Path, step_id: str, gpu_seconds: float, *, rate_usd_per_s: float = 0.000206, metadata: dict | None = None, cap_usd: float = 5.0) -> dict`
  - `modal_train_gates.py`:
    - `assert_no_test_label_leak(qrels_train: dict, qrels_val: dict, forbidden_test_ids: set[str]) -> None` (raises `ValueError` on any intersection)
    - Modal CPU function `train_and_score_gates(payload_bytes: bytes) -> bytes` returning UTF-8 JSON bytes containing fitted `static` anchor, `QPAF-SA` (`LabGate`) state dict + page scores, `QPAF-v1` (`FusionGate`) state dict + page scores (for `train_clean`/`val_clean`/`test_clean` AND verified 970-dev F9 + M5.3 seed `20260821` parity on `TEST-172` & M2.8 `val` 171).
  - `modal_vidore_stage1.py`:
    - `merge_stage1_check(manifest: dict, expected_pages: int, expected_queries: int) -> None`
    - Label-free Modal L4 functions `encode_visual_shard(domain: str, revision: str, shard_index: int, num_shards: int) -> bytes` (used with `num_shards=2` when `corpus_pages > 3000`, i.e., `industrial`, so each shard encodes ~2,622 pages in ~10 min, well under `timeout=1800`) and `run_domain_stage1(domain: str, revision: str, policy_bytes: bytes, query_rows: list[list[str]], *, visual_shards: int = 1) -> bytes` encoding BM25 + BGE-M3 + ColQwen2.5 once, saving `/jev/controlled-ablation-20261209/<domain>/stage1_cache.json.gz` (top-200 `raw_scores`, `doc_id`, `markdown`, stage-1 gate scores for `static`/`QPAF-SA`/`QPAF-v1`, deduplicated union pairs), returning lightweight JSON bytes summary + timings. Never fetches `qrels`.
  - `modal_qwen_score.py`:
    - `merge_qwen_shards(shards: list[dict], expected_pairs: list[list[str]]) -> dict` (rejects duplicate, missing, or non-finite scores)
    - Label-free Modal L4 function `score_qwen_shard(shard_id: int, run_tag: str, pairs_payload_bytes: bytes) -> bytes` scoring only missing `(query_id, page_id)` pairs with `Qwen3-Reranker-4B` (`22e68366`), persisting `/jev/controlled-ablation-20261209/<run_tag>/qwen-shard-<id>.json` before returning UTF-8 JSON bytes; local entrypoint uses durable `spawn` + `*.calls.json` + `budget_guard` check.

- [ ] **Step 1: Write failing tests in `test_ablation.py` (`TestWorkersAndBudget`)**

Add tests covering:
- `test_budget_guard_tracks_spend_and_blocks_overrun`: records `$2.10`, allows `$2.50`, raises `BudgetExceededError` on `$3.00` (exceeding `$5.00` cap).
- `test_trainer_rejects_test_query_ids_in_qrels`: `assert_no_test_label_leak` raises `ValueError` if even 1 `test_clean` query ID appears in `qrels_train` or `qrels_val`.
- `test_qwen_shard_merge_rejects_duplicates_missing_and_nonfinite`: verifies valid merge preserves exact pair order & sums `gpu_seconds`, while duplicate pair, missing pair, or `NaN` score raises `ValueError`.
- `test_modal_workers_import_cleanly_at_root_path_without_local_repo`: copies each of the 3 Modal worker files into a temporary isolated directory (simulating `/root/modal_worker.py` with `modal.is_local() == False`) and imports them via `importlib` with a lightweight stub `modal` module — verifies zero `IndexError`/`FileNotFoundError` at import time (exact Dec 9 container bug guard!).

- [ ] **Step 2: Run test to verify it fails (RED) and save log**

Run: `python -m unittest docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/test_ablation.py -v`
Expected: FAIL (`ModuleNotFoundError`). Save full red output to `evidence/t4-red.txt`.

- [ ] **Step 3: Implement `budget_guard.py`, `modal_train_gates.py`, `modal_vidore_stage1.py`, `modal_qwen_score.py`**

Implement all four files with `if modal.is_local():` image construction, `PYTHONUTF8`-safe ASCII/UTF-8 prints, explicit `timeout=1800`, `retries=0`, `max_containers=4`, JSON `bytes` return values only, and direct Volume persistence (`/jev/controlled-ablation-20261209/`). Copy exact BM25, BGE-M3, ColQwen2.5, and Qwen3-Reranker-4B prompt/logit code from Dec 9's verified `modal_worker.py`.

- [ ] **Step 4: Run complete local TDD test suite (GREEN) and save log**

Run: `python -m unittest docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/test_ablation.py -v`
Expected: PASS (100% of unit tests, 0 failures, 0 errors). Save output to `evidence/test-suite-green.txt`.

- [ ] **Step 5: Commit**

```powershell
git -C .worktrees/qpaf-controlled-ablation-20261209 add docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/budget_guard.py docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/modal_train_gates.py docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/modal_vidore_stage1.py docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/modal_qwen_score.py docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/test_ablation.py docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/t4-red.txt docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/test-suite-green.txt
git -C .worktrees/qpaf-controlled-ablation-20261209 commit -m "feat(ablation): add budget guard and label-safe Modal workers with full TDD suite"
```

---

### Task 5: Phase-A Execution — ViDoSeek (`TEST-172` Matched-$\lambda$ Diagnostic + `test_clean` In-Domain Ablation)

**Files:**
- Create: `docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/frozen-policy.json`
- Create: `docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/budget-ledger.json`
- Create: `docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/vidoseek-bf16-parity.json`
- Create: `docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/vidoseek-test172-results.json`
- Create: `docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/vidoseek-clean-predictions.seal.json`
- Create: `docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/vidoseek-clean-results.json`
- Create: Modal logs & call journals under `evidence/vidoseek-*.log`, `evidence/vidoseek-*.calls.json`

**Interfaces:**
- Consumes: Tasks 1–4 scripts + verified `.cache/m52-inputs/raw_scores.parquet` + M2.6 `resolved_pages.json` + `ec12` `qwen-4b.json`.
- Produces: frozen dev policy (`frozen-policy.json`, containing fitted clean & transfer gate weights, $\lambda_{\text{clean}}$, $\lambda_{\text{transfer}}=0.8$, router 25% thresholds), ViDoSeek `TEST-172` and `test_clean` Tables A/B/C JSON results, and metered `budget-ledger.json`.

- [ ] **Step 1: Train clean ViDoSeek gates and verify transfer gates on Modal CPU**

Run with `$env:PYTHONUTF8 = "1"; $env:PYTHONIOENCODING = "utf-8"`:
`.venv/Scripts/modal.exe run <task>/evidence/modal_train_gates.py --raw-scores <verified-m52-parquet> --bundle <m28-bundle> --clean-dir .cache/controlled-ablation-20261209/vidoseek_clean --m53-ckpt <m53-best.pt> --out .cache/controlled-ablation-20261209/vidoseek_gates.json`
Verify:
- `train_clean`/`val_clean` qrels contain 0 `test_clean` IDs (enforced by script).
- Transfer `QPAF-SA` (970 dev) reproduces `test_predictions.csv.gz` `qpaf` column to `<= 1e-12` (or exact float tolerance documented).
- Transfer `QPAF-v1` (M5.3 seed `20260821`) matches SHA-256 `6a379d5e…` and M2.8 `val` parity `<= 1e-12`.

- [ ] **Step 2: Build deduplicated ViDoSeek union pair list & reuse `ec12` cache**

Run `python <task>/evidence/ablation_engine.py build-pairs --dataset vidoseek ...` to:
- Load and verify `ec12/.../vidoseek-raw-scores/qwen-4b.json` (3,440 pairs).
- Identify missing union pairs across `val_clean`, `test_clean`, and `TEST-172`, plus select 20 deterministic overlap pairs from `ec12` for bf16 parity audit.
- Record hit/miss counts in `evidence/vidoseek-cache-manifest.json`.

- [ ] **Step 3: Score missing ViDoSeek union pairs + 20 bf16 parity pairs on Modal L4**

Check `budget_guard` (`projected <= $0.40`). Run sharded `modal_qwen_score.py` (`--run-tag vidoseek-union`, `max_containers=4`, `retries=0`), capture log (`evidence/vidoseek-qwen.log`), save call IDs (`evidence/vidoseek-qwen.calls.json`), update `evidence/budget-ledger.json`, and compute `evidence/vidoseek-bf16-parity.json` (verify `spearman_r >= 0.999`, `max_abs_diff <= 0.15`, record any rank flips transparently).

- [ ] **Step 4: Lock `frozen-policy.json`, seal `test_clean` & `TEST-172`, then open once**

Run:
1. `ablation_engine.py lock-policy` on `val_clean` + committed M2.8 OOF JSONs → writes `evidence/frozen-policy.json` (locks $\lambda_{\text{clean}}$, confirms $\lambda_{\text{transfer}}=0.8$, stores 25% gap thresholds & exact gate weights + input SHA-256s).
2. `ablation_engine.py seal` for `TEST-172` and `test_clean` → writes predictions + SHA-256 seals before touching `qrels_test_clean_sealed.json`.
3. `ablation_engine.py open` (create-once) for `TEST-172` (plus historical replay check `<= 1e-12` against `heldout_result.json` + sensitivity $\lambda=0.9$) and `test_clean` → writes `evidence/vidoseek-test172-results.json` and `evidence/vidoseek-clean-results.json`.

- [ ] **Step 5: Verify Phase-A gate and commit**

Check `budget-ledger.json` total spend (`< $1.00`), verify all SHA-256 seals & `<= 1e-12` historical replay, then commit Phase-A evidence (excluding raw OCR/parquet caches).

---

### Task 6: Phase-B Execution — 3 Untouched English ViDoRe V3 Domains (`pharmaceuticals`, `hr`, `industrial`)

**Files:**
- Create: `docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/vidore-queries-manifest.json`
- Create: `docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/vidore-stage1-summary.json`
- Create: `docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/vidore-predictions.seal.json`
- Create: `docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/vidore-results.json`
- Create: Modal logs & call journals under `evidence/vidore-*.log`, `evidence/vidore-*.calls.json`

**Interfaces:**
- Consumes: `evidence/frozen-policy.json` (transfer static `[0.0, 0.1, 0.9]`, `QPAF-SA` 970-dev weights, `QPAF-v1` M5.3 weights, $\lambda_{\text{transfer}} = 0.8$), `modal_vidore_stage1.py`, `modal_qwen_score.py`, `ablation_engine.py`, `budget_guard.py`.
- Produces: persistent 3-channel `raw_scores` + raw `Qwen4B` caches on Volume `/jev/controlled-ablation-20261209/<domain>/` (for Mục 3 & Mục 4 reuse), sealed predictions across all 965 EN queries, and `vidore-results.json` (per domain, pooled, macro, and the primary confirmatory non-inferiority verdict).

- [ ] **Step 1: Export pinned English query packs (strictly label-free)**

Fetch ONLY `queries/test-00000-of-00001.parquet` at the 3 pinned SHAs (`pharmaceuticals` 364 EN, `industrial` 283 EN, `hr` 318 EN = 965 total; ZERO `qrels` accessed). Verify English query counts and unique `query_id`s, save query packs to `.cache/controlled-ablation-20261209/vidore/` and SHA-256 manifest to `evidence/vidore-queries-manifest.json`.

- [ ] **Step 2: Run 1-pass Stage-1 retrieval + gate scoring per domain on Modal L4**

Check `budget_guard` before each domain. Run `modal_vidore_stage1.py` with `visual_shards=1` for `hr` (1,110p) and `pharmaceuticals` (2,313p), and `visual_shards=2` for `industrial` (5,244p, ~2,622p/shard). Verify each domain saves `stage1_cache.json.gz` to Volume `/jev/controlled-ablation-20261209/<domain>/`, check exact page counts (`1110`, `2313`, `5244`) & `doc_id` counts (`16`, `53`, `28`), log GPU-seconds to `evidence/budget-ledger.json`.

- [ ] **Step 3: Score deduplicated union top-20 pairs per domain with `Qwen3-Reranker-4B` on Modal L4**

Check `budget_guard` (total metered + projected strictly `< $5.00`). Run sharded `modal_qwen_score.py` per domain reading union pairs directly from Volume `/jev/controlled-ablation-20261209/<domain>/`, saving raw Qwen4B logits per shard to Volume + local cache + `*.calls.json` + logs, and updating `evidence/budget-ledger.json`.

- [ ] **Step 4: Seal all 3 domains + pooled predictions, then open ViDoRe V3 `qrels` once**

Run:
1. `ablation_engine.py seal` across `pharmaceuticals`, `industrial`, `hr` and `pooled` (965 EN queries) using locked $\lambda_{\text{transfer}} = 0.8$ (plus $\lambda=1.0$ pure Qwen for Table B) → writes sealed predictions + `evidence/vidore-predictions.seal.json` BEFORE any `qrels` download.
2. `ablation_engine.py open` (create-once): downloads `qrels/test-00000-of-00001.parquet` at the 3 exact pinned SHAs ONCE, validates all `corpus_id`s and grades `(1, 2)`, computes Tables A, B, C per domain, pooled (connected-component document-clustered 10,000-draw bootstrap across all PDFs), macro-domain average, and evaluates the single primary confirmatory non-inferiority rule (`CI95_lower(ΔnDCG@10) > -0.005` AND `CI95_lower(ΔHit@1) > -1.0 pp`) → writes `evidence/vidore-results.json`.

- [ ] **Step 5: Verify budget ledger & seals and commit**

Verify final metered spend `<= $5.00`, all 965 queries accounted for, zero non-finite metrics, and commit Phase-B evidence (keeping large raw markdown/parquet caches outside git).

---

### Task 7: Final Report, Independent Verification & Evidence Manifest

**Files:**
- Create: `docs/reports/tasks/qpaf-controlled-ablation-20261209/README.md`
- Create: `docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/verify_bundle.py`
- Create: `docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/verification.json`
- Create: `docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/workflow.md`
- Create: `docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/hashes.json`

**Interfaces:**
- Consumes: all Phase-A & Phase-B result JSONs, `frozen-policy.json`, `budget-ledger.json`, `vidoseek-bf16-parity.json`, seals.
- Produces: complete Vietnamese report `README.md`, independent recomputation & link/hash checker `verify_bundle.py`, `verification.json`, `workflow.md`, and `hashes.json`.

- [ ] **Step 1: Write `verify_bundle.py` and run independent verification**

Check independently: (i) all unit tests pass; (ii) every SHA-256 seal matches its sealed prediction & `frozen-policy.json`; (iii) `TEST-172` historical replay matches `heldout_result.json` within `<= 1e-12`; (iv) primary confirmatory verdict in `vidore-results.json` matches recomputed `CI95_lower` bounds against `-0.005` and `-1.0 pp`; (v) total metered GPU spend `<= $5.00`; (vi) no raw OCR or `qrels_test_clean_sealed.json` staged in git. Write `evidence/verification.json`.

- [ ] **Step 2: Write `README.md` and `evidence/workflow.md`**

In `README.md` (Vietnamese, matching repo task conventions):
- Lead directly with the **Primary Confirmatory Result** (Table A, $S = C_{\text{static}}$, ViDoRe V3 pooled 965 EN queries across 97 PDFs, $\Delta = \text{static+Qwen4B} - \text{QPAF-SA+Qwen4B}$ on nDCG@10 & Hit@1 with document-clustered CI95 and exact pass/fail verdict against `-0.005` / `-1.0 pp`).
- Present full Tables A, B, C for ViDoRe V3 (pooled, macro, `pharmaceuticals`, `industrial`, `hr`), ViDoSeek `test_clean` (in-domain leak-free re-split), and `TEST-172` (post-hoc diagnostic with F7/F9 historical replay & same-$\lambda$ rows).
- Include `QPAF-v1` secondary arm comparison, bf16 parity audit table, cache reuse summary (ready for Mục 3 & Mục 4), metered Modal L4 GPU-seconds/USD ledger, honest scope boundaries, and exact PowerShell reproduction commands.

- [ ] **Step 3: Generate `evidence/hashes.json` and run final verification**

Hash every tracked file in `docs/reports/tasks/qpaf-controlled-ablation-20261209/` (excluding `hashes.json` itself) into `evidence/hashes.json`. Re-run `python -m unittest ...` and `verify_bundle.py` and confirm clean `git status` (no untracked OCR/parquet files).

- [ ] **Step 4: Commit final bundle**

```powershell
git -C .worktrees/qpaf-controlled-ablation-20261209 add docs/reports/tasks/qpaf-controlled-ablation-20261209/
git -C .worktrees/qpaf-controlled-ablation-20261209 commit -m "docs(ablation): add controlled static vs QPAF + Qwen4B report, verification, and hashes"
```
