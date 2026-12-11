# Mục 5: Same-Protocol `HEAVEN` vs `F9` vs `static + Qwen4B` on `ViDoSeek TEST-172` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and execute a reproducible, same-protocol page-level comparison of `HEAVEN` (`3eea5ca6` exact), `F9` (`QPAF + Qwen4B`, `λ = 0.9`), and `static + Qwen4B` (`F7`, `λ = 0.8`) on all `172` queries and `5,385` pages of `ViDoSeek TEST-172` — each building candidates from the full corpus and measured online warm from raw query strings on `NVIDIA L4` within a hard `$3.50` USD escrow cap, plus common-`λ = 0.8` replays (without live latency) and unified `scripts/external_test172.py` scoring.

**Architecture:** Four cleanly separated layers inside `docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/`: (1) pure-Python shared logic (`heaven_common.py`) owning pilot selection, `5,385`-page round-trip mapping, `naive_concat` shim, exact single-query M2.8 expansion, canonical `3eea5ca6` full-corpus L2-normalized HEAVEN scoring, `AB/BA` `86/86` schedule, `$3.50` escrow ledger, and 10,000-draw document-clustered bootstrap; (2) local orchestration (`heaven_eval.py`) driving `prepare-policy`, `build-replays` (hashing all 4 untracked sidecars), `seal-all` (`scripts/external_test172.py seal`), and commit-gated `score-all` (`scripts/external_test172.py score` + supplementary `Recall@20`/candidate coverage + bootstrap); (3) two isolated Modal L4 workers (`modal_heaven_worker.py` on a clean `3eea5ca6` PyTorch `>= 2.5` image and `modal_f9_online_worker.py` on `m22-modal.lock`), both mounting existing read-only volumes (`qpaf-m26-full-ocr`, `qpaf-m28-score-cache`) and gated by a mandatory Pilot Check before full indexing; and (4) an 8-check independent verifier (`verify_bundle.py`) supporting fresh-clone recomputation.

**Tech Stack:** Local `python` (`anaconda3`: `numpy`, `pyarrow`, `unittest`), unmodified repo scripts (`scripts/external_test172.py`, `scripts/run_external_vidoseek.py`), Modal CLI via `.venv/Scripts/modal.exe` (`tlcn-group1`, volumes `qpaf-m26-full-ocr`, `qpaf-m28-score-cache`, `jev-khuong`, `L4` GPU @ `$0.000206`/s, `retries=0`), pinned `juyeonnn/HEAVEN` @ `3eea5ca61f492d3fa18594d455ee10024932f851`, and 7 exact 40-char HF model SHAs.

**Spec:** `docs/reports/tasks/heaven-vidoseek-test172-20261210/superpowers/spec.md`

---

## Global Constraints

- **Worktree & Branch Scope:** Work strictly in `.worktrees/heaven-vidoseek-test172-20261210` on branch `research/heaven-vidoseek-test172-20261210` (forked from `6465397`). All created/modified files live strictly under `docs/reports/tasks/heaven-vidoseek-test172-20261210/`. ZERO edits to `src/`, `scripts/`, `external-vidoseek-test172-20261202/`, Phase 1, Mục 3, Mục 4, or the cloned `juyeonnn/HEAVEN` checkout (`check_repo` must pass with 0 tracked diffs).
- **Local Non-Git Cache Root:** Store `cohort.json`, `heaven-queries.json`, recovered `raw_scores.parquet` (`56d0c82e...`), all `*-rankings.jsonl`, and all 4 untracked `*-sidecar.jsonl` files under `C:/Users/lanph/OneDrive/Desktop/Artificial_Intelligent_Project/.cache/heaven-vidoseek-test172-20261210/` (outside Git). Never commit `.parquet`, `qrels`, `.pt`, or raw `.jsonl` predictions/sidecars; use `git add -f` only for bounded Modal `.log` files.
- **Python Environment Split:** Run all offline scripts, `test_heaven_benchmark.py`, and `verify_bundle.py` with `python` (`anaconda3`). Keep `modal_heaven_worker.py` and `modal_f9_online_worker.py` top-level imports strictly stdlib + `modal` (heavy ML imports inside remote functions only), and invoke `.venv/Scripts/modal.exe` with `$env:PYTHONUTF8 = "1"; $env:PYTHONIOENCODING = "utf-8"`.
- **Canonical `HEAVEN` (`3eea5ca6`) Formula & HF Revision Pinning:** Preserve all three full-corpus (`5,385`-page) L2 normalizations (`F.normalize(..., p=2, dim=-1)`) of `score_stage1`, `score_key`, and `score_non_key` before `top-200` / `top-50` masking so `HEAVEN online` is mathematically equivalent to `scripts/run_external_vidoseek.py heaven` (`3eea5ca6`). Hydrate all 7 pinned 40-char HF SHAs (`8c3299a3...`, `3fde4464...`, `66285546...`, `dcbe8d9c...`, `92908120...`, `5617a9f6...`, `22e68366...`), verify `refs/main` points to each pinned 40-char SHA, symlink `/mnt/transformers-cache -> /jev/.huggingface/hub`, and enforce `HF_HUB_OFFLINE=1` during all online measurements (`PyTorch >= 2.5` + pre-baked NLTK data in the HEAVEN image).
- **Hard `$3.50` USD L4 Escrow Budget Cap:** `L4_RATE_USD_PER_S = 0.000206`, `OVERHEAD_BUFFER_SECONDS = 120`, `retries = 0`. Check `reconciled_usd + active_reserved_usd + batch_reserved_usd <= 3.50` BEFORE every Modal spawn; reconcile completed jobs to `max(container_wall_seconds, local_wall_seconds)` and timed-out/cancelled jobs to full `reserved_seconds = timeout_s + 120`. Forecast after Pilot Check MUST include `B1`, `B2`, `B3`, `B4`, `C1a` (`HEAVEN batch` parity), `C1b` (`HEAVEN online`), and `C2` (`F9 + static` online).
- **Timing, Sidecar, Scoring & Post-Hoc Invariants:**
  - `TEST-172` is explicitly labeled **post-hoc** everywhere.
  - Replay/batch JSONLs (`heaven-batch`, `f9-replay-lam08`, `static-qwen4b-replay-lam08`) MUST **omit** the `"latency_ms"` key (so `scripts/external_test172.py seal` emits `"timing": null`), and summary records set `"live_latency_ms": null`.
  - Live JSONLs (`heaven-online`, `f9-live`, `static-qwen4b-live`) include finite non-negative `"latency_ms"` on all 172 rows and pass `--timing-scope online_retrieval --device "NVIDIA L4" --gpu-seconds <sum(latency_ms)/1000.0> --usd-per-gpu-second 0.000206` to `external_test172.py seal`.
  - Report `AB/BA` `86/86` counterbalancing strictly for `F9 (live)` vs `static + Qwen4B (live)` inside the same L4 container, and explicitly label `F9`/`static` vs `HEAVEN (online)` as query-paired across two separate warm L4 container runs on the same GPU SKU.
  - Hash all 4 untracked sidecars into `evidence/pre-seal-parity.json` and commit all 6 `*.seal.json` + `pre-seal-parity.json` BEFORE opening `qrels_test_sealed.json` (`05eaaa81...`).

## Review Focus

1. **Full-corpus L2 normalization drift or zero-noun/zero-non-noun edge case in `HEAVEN` online vs `3eea5ca6` batch:** Omitting `F.normalize(..., dim=-1)` across all 5,385 pages before `top-200`/`top-50` masking alters both scores and rankings, and a query with zero `N*` noun tags (or zero non-noun tags) would crash or emit `NaN` in `F.normalize`. `score_heaven_3eea5ca6_single_query` must match batch `stage1.py` + `stage2.py` (`load_embedding` L2 normalization on all 3 score vectors) to `<= 1e-6` and cleanly return zero tensors for empty token sets. → Pinned by Task 1 tests.
2. **Untracked sidecar tampering or mismatch against sealed rankings, and JSONL `"latency_ms": null` crash in `external_test172.py`:** `external_test172.py seal` raises `ValueError` if `"latency_ms"` is present with value `None`, and `score-all` must refuse to run if any of the 6 seals is uncommitted or if any of the 4 untracked sidecars differs in SHA-256 or `top-20` `page_ids` from its sealed ranking file. → Pinned by Task 2 tests.
3. **`Assemble` `Case 1` (`naive_concat`) never exercised by page-count-selected pilot PDFs, or `batch_size=256` OOM during full `C1a` batch parity:** Page count `<= 3` does not guarantee `< 4` `DLA` `title` boxes, and `172 × 256` `einsum` pressure is not exercised by 10 pilot queries on 100 pilot pages. Pilot Check must log actual `Assemble` branches, force a 2-page `< 4`-title synthetic fixture if `naive_concat` is not hit naturally, and run a `172 × 256` batch scoring VRAM/speed probe before approving full indexing. → Pinned by Task 1 & Task 3 tests.
4. **M2.8 candidate tie-break divergence or `ColQwen2.5` `bf16` precision drift vs frozen `raw_scores.parquet`:** Any mismatch in `unicode_word_lowercase` BM25, RRF sum order (`bm25, dense, visual`), `page_id` asc tie-break, or `document_id` asc tie-break shifts the expanded `<= 600`-page pool; unit tests must prove bit-exact parity against `qpaf.m28.expansion.build_expanded_candidates`, and Pilot Check must gate `bm25 <= 1e-12`, `dense <= 1e-4`, `Jaccard >= 0.98`, `top-20 >= 0.95` (with locked `fp32` ColQwen fallback probe). → Pinned by Task 1 & Task 3 tests.
5. **Fresh-clone `verify_bundle.py --check-hashes` breakage when `.cache/`, `.venv/`, or `6465397` base commit context is absent:** `test_heaven_benchmark.py` must skip `.venv` modal checks cleanly on a fresh clone without `.venv`, and `verify_bundle.py --check-hashes` must recompute all 10,000-draw cluster bootstraps and check all 8 gates from committed `bootstrap_inputs` without touching `.cache/` or mutating `verification.json`. → Pinned by Task 3 & Task 8 tests.

---

## File Structure Map

| File (`docs/reports/tasks/heaven-vidoseek-test172-20261210/...`) | Responsibility | Created / Modified In |
| --- | --- | --- |
| `evidence/heaven_common.py` | Pure-Python core: 5-PDF pilot selector, `5,385`-page round-trip mapping check, `naive_concat` shim, single-query M2.8 expansion, canonical `3eea5ca6` full-corpus L2-normalized HEAVEN scoring, `AB/BA` `86/86` schedule, `$3.50` escrow ledger, `Recall@k`/coverage helper, 10k cluster bootstrap | Task 1 |
| `evidence/heaven_eval.py` | Local CLI (`prepare-policy`, `build-replays`, `seal-all`, `score-all`): `external_test172.py` orchestration, `F9` `<= 1e-12` parity check, `λ=0.8` replays (omitting `latency_ms`), 4-sidecar SHA-256 hashing & parity, commit-gated scoring + supplementary `Recall@20`/coverage + bootstrap | Task 2 |
| `evidence/modal_heaven_worker.py` | Modal L4 worker on dedicated `3eea5ca6` PyTorch `>= 2.5` image: `pilot_heaven` (incl. `Case 1` fixture + `batch_size=256` probe), 4-step persistent indexing (`B1`–`B4`), `C1a` (`run_external_vidoseek.py heaven` + `heaven-batch-sidecar.jsonl`), `C1b` (`HEAVEN online` 172q + `heaven-online-sidecar.jsonl`) | Task 3 |
| `evidence/modal_f9_online_worker.py` | Modal L4 worker on `m22-modal.lock` image mounting read-only `/m26` & `/m28`: `pilot_f9_online` (10q M2.8 parity + VRAM + `fp32` fallback), `C2` (`F9` `λ=0.9` & `static + Qwen4B` `λ=0.8` 172q `AB/BA 86/86` + full-pool sidecars) | Task 3 |
| `evidence/test_heaven_benchmark.py` | Full TDD unit-test suite (`TestHeavenCommon`, `TestHeavenEval`, `TestModalWorkers`, `TestVerifyBundleHelpers`) | Tasks 1, 2, 3, 8 |
| `evidence/benchmark-policy.json`, `evidence/pilot-report.json`, `evidence/budget-ledger.json`, `evidence/pilot-*.log` | Phase-A locked policy, mandatory Pilot Check receipt & full-run escrow forecast, initial reconciled ledger | Task 4 |
| `evidence/heaven-index-report.json`, `evidence/index-b*.log` | Phase-B 5,385-page `HEAVEN` indexing receipt (`B1`–`B4` timings, chunk counts, `naive_concat` invocations) & updated ledger | Task 5 |
| `evidence/heaven-online-timing.json`, `evidence/f9-static-online-timing.json`, `evidence/run-*.log` | Phase-C live warm/offline timing summaries, call journals, logs, and final reconciled `budget-ledger.json` (`<= $3.50`, `active_reserved_usd == 0.0`) | Task 6 |
| `evidence/pre-seal-parity.json`, `evidence/*-seal.json` (6 files), `evidence/*-score.json` (6 files), `evidence/test172-comparison-results.json` | 2-commit seal-before-score chain, 4-sidecar SHA-256 receipts, `external_test172.py score` receipts, supplementary coverage & 10k cluster bootstrap results | Task 7 |
| `README.md`, `evidence/workflow.md`, `evidence/verify_bundle.py`, `evidence/verification.json`, `evidence/hashes.json` | Defense-ready Vietnamese report, runbook, 8-check independent verifier, verification receipt, sorted SHA-256 manifest | Task 8 |

---

### Task 1: Pure-Python Core Math, M2.8 Parity, Canonical `3eea5ca6` Scoring, `AB/BA` Schedule, Escrow Ledger & Cluster Bootstrap (`heaven_common.py`)

**Files:**
- Create: `docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/heaven_common.py`
- Create: `docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/test_heaven_benchmark.py` (`TestHeavenCommon`)
- Artifacts: `evidence/t1-red.txt`, `evidence/t1-green.txt`

**Interfaces:**
- Consumes: `src/qpaf/m28/expansion.py` (in parity tests only), `scripts/external_test172.py` (`native_pages` in mapping test only).
- Produces (`heaven_common.py`):
  - Constants: `CAP_USD = 3.50`, `L4_RATE_USD_PER_S = 0.000206`, `OVERHEAD_BUFFER_SECONDS = 120`, `HEAVEN_COMMIT = "3eea5ca61f492d3fa18594d455ee10024932f851"`, `PINNED_HF_REVISIONS: dict[str, str]` (all 7 exact 40-char SHAs from `spec.md §2.3`), `FROZEN_INPUT_SHA256: dict[str, str]` (all 8 SHA-256s from `spec.md §2.1`), `ABBA_SEED = 20261210`, `BOOTSTRAP_SEED = 20261209`, `BOOTSTRAP_DRAWS = 10000`, `STATIC_ANCHOR = (0.0, 0.1, 0.9)`, `F9_LAMBDA = 0.9`, `STATIC_LAMBDA = 0.8`.
  - `select_pilot_documents(page_rows: Sequence[dict]) -> dict` (deterministic label-free selection from `page_hashes.csv` rows: 1 doc `<= 3` pages smallest `document_id`, 2 docs `4..20` pages, 1 doc `21..35` pages, 1 doc `36..60` pages; returns `{"document_ids": list[str], "page_counts": dict[str, int], "total_pages": int}`).
  - `verify_5385_page_mapping(page_rows: Sequence[dict], existing_image_page_ids: Sequence[str] | None = None) -> dict` (verifies exact `5,385` distinct `page_id`s, 1–1 mapping `page_id <-> {document_id}_{page_number}.png`, round-trip through `split_page_name(..., '_')` and `native_pages` with 0 errors and 0 collisions).
  - `install_naive_concat_shim(utils_module: Any) -> dict` (patches `utils_module.naive_concat` in memory without modifying files on disk, fixing upstream `page_imgs` `NameError` by delegating to the corrected `images` vertical/horizontal concat logic and incrementing a returned counter dict `{"invocations": 0, "written_paths": []}`).
  - `classify_assemble_branch(num_title_regions: int, page_len: int, *, region_min_threshold: int = 4, chunk_threshold: int = 20, min_concat_threshold: int = 3) -> str` (returns `"case1_naive_concat"`, `"case1_grid_concat"`, `"case2_single_vspage"`, or `"case3_chunked_vspage"`).
  - `expand_candidates_single_query(bm25_row: np.ndarray, dense_row: np.ndarray, visual_row: np.ndarray, page_ids: Sequence[str], documents: Sequence[str], *, top_k: int = 200, rrf_k: int = 60) -> dict` (exact single-query online equivalent of `qpaf.m28.expansion.build_expanded_candidates`: `top-200`/channel union `C0` + full-corpus RRF in order `bm25, dense, visual` with `page_id` asc tie-break → top-1 doc by `max_page_rrf` with `document_id` asc tie-break → add missing pages sorted `(-rrf, page_id)` up to `3 * top_k = 600` → final indices sorted `page_id` asc; returns `{"indices": list[int], "page_ids": list[str], "raw_matrix": np.ndarray, "selected_document_id": str, "base_count": int, "added_count": int}`).
  - `score_heaven_3eea5ca6_single_query(q_dse: np.ndarray, vs_page_emb: np.ndarray, page_emb: np.ndarray, page_to_chunk_indices: Sequence[Sequence[int]], q_key: np.ndarray, q_non_key: np.ndarray, image_emb: np.ndarray, page_ids: Sequence[str], *, alpha: float = 0.1, filter_ratio_stage1: float = 0.5, k: int = 200, filter_ratio_stage2: float = 0.25, beta: float = 0.3, top_k_out: int = 20) -> dict` (pure NumPy float64/float32 reference implementing exact `3eea5ca6` full-corpus L2 normalization `v / max(‖v‖₂, 1e-12)` on ALL THREE score vectors `score_stage1`, `score_key`, `score_non_key` before `top-200` and `top-50` masking, guarding empty `q_key`/`q_non_key` `(0, D)` arrays to zero scores; returns `{"top20_page_ids": list[str], "top20_scores": dict[str, float], "stage1_top200_page_ids": list[str], "stage2_top50_page_ids": list[str], "final_scores": np.ndarray}`).
  - `build_abba_schedule(n_queries: int, *, arms: tuple[str, str] = ("f9_live", "static_qwen4b_live"), seed: int = ABBA_SEED) -> list[list[str]]` and `verify_abba_balance(arm_orders: Sequence[Sequence[str]], *, arms: tuple[str, str] = ("f9_live", "static_qwen4b_live")) -> dict` (86 balanced 2-query blocks for 172 queries, verifying exact `86/86` first-position counts).
  - Escrow ledger API: `BudgetExceededError`, `load_or_init_ledger(path: Path, *, cap_usd: float = CAP_USD) -> dict`, `summarize_ledger(ledger: dict) -> dict`, `reserve_job(ledger_path: Path, *, job_id: str, phase: str, timeout_seconds: int, overhead_buffer_seconds: int = OVERHEAD_BUFFER_SECONDS, rate_usd_per_s: float = L4_RATE_USD_PER_S, notes: str = "") -> dict`, `reconcile_job(ledger_path: Path, *, job_id: str, status: str, container_wall_seconds: float | None = None, local_wall_seconds: float | None = None, error: str | None = None) -> dict` (`status` in `{"completed", "timeout_or_cancelled"}`; `timeout_or_cancelled` bills 100% of `reserved_seconds = timeout_seconds + overhead_buffer_seconds`), and `forecast_full_run_escrow(pilot_metrics: dict, *, ledger_reconciled_usd: float, cap_usd: float = CAP_USD, safety_multiplier: float = 1.6) -> dict` (computes forecasted wall-time, shard counts, `timeout_s >= 1.6×`, and worst-case escrow across ALL remaining jobs `B1`, `B2`, `B3`, `B4`, `C1a`, `C1b`, `C2`, setting `within_cap: bool` and `status: "READY" | "BLOCKED"`).
  - `build_connected_doc_clusters(query_ids: Sequence[str], qrels: dict[str, dict[str, float]], page_to_doc: dict[str, str]) -> list[list[str]]`, `cluster_bootstrap_ci(per_query_values: dict[str, float], clusters: Sequence[Sequence[str]], *, draws: int = BOOTSTRAP_DRAWS, seed: int = BOOTSTRAP_SEED) -> dict` (returns `mean`, `ci95_low`, `ci95_high`, `n_queries`, `n_clusters`, `draws`, `seed`), and `paired_cluster_bootstrap(values_a: dict[str, float], values_b: dict[str, float], clusters: Sequence[Sequence[str]], *, draws: int = BOOTSTRAP_DRAWS, seed: int = BOOTSTRAP_SEED) -> dict` (computes `A − B` mean, CI95, and win/tie/loss counts).

- [ ] **Step 1: Write failing `TestHeavenCommon` tests in `evidence/test_heaven_benchmark.py`**

```python
class TestHeavenCommon(unittest.TestCase):
    def test_select_pilot_documents_deterministic_and_page_mapping_roundtrip(self): ...
    def test_naive_concat_shim_fixes_nameerror_and_counts_invocations(self): ...
    def test_expand_candidates_single_query_matches_m28_expansion_bit_exact(self): ...
    def test_heaven_3eea5ca6_single_query_matches_batch_l2_norm_and_handles_empty_pos_splits(self): ...
    def test_abba_schedule_172_is_86_86_balanced_and_rejects_skew(self): ...
    def test_budget_ledger_escrow_cap_350_and_full_timeout_billing(self): ...
    def test_forecast_full_run_escrow_includes_c1a_batch_and_blocks_over_350(self): ...
    def test_cluster_bootstrap_deterministic_and_zero_variance_when_k_equals_1(self): ...
```

- [ ] **Step 2: Run RED test and capture `evidence/t1-red.txt`**

Run: `python -m unittest docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/test_heaven_benchmark.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'heaven_common'`.

- [ ] **Step 3: Implement `heaven_common.py`**

Keep top-level imports stdlib-only (lazy-import `numpy` inside numeric functions so Modal callers stay lightweight). Implement `score_heaven_3eea5ca6_single_query` mirroring `stage1.py:167-186` and `stage2.py:164,205,226,259-293` exactly (including `int(filter_ratio_stage1 * n_pages)` and `int(k * filter_ratio_stage2)`, deterministic tie-break `(-score, page_id)`, and L2 normalization along axis `-1` with `np.linalg.norm` guarded at `1e-12`). Implement `expand_candidates_single_query` matching `src/qpaf/m28/expansion.py:67-113` verbatim.

- [ ] **Step 4: Run GREEN tests, capture `evidence/t1-green.txt`, and verify zero warnings**

Run: `python -W error -m unittest docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/test_heaven_benchmark.py -v`
Expected: `Ran 8 tests ... OK`.

- [ ] **Step 5: Commit Task 1**

```powershell
git add docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/heaven_common.py docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/test_heaven_benchmark.py docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/t1-red.txt docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/t1-green.txt
git commit -m "feat(heaven): add pure-Python core for pilot, M2.8 expansion, 3eea5ca6 parity, AB/BA, escrow, and bootstrap"
```

---

### Task 2: Local Policy Preparation, Replay Builder, 4-Sidecar Parity/Hashing, `external_test172.py` Seal & Commit-Gated Scorer (`heaven_eval.py`)

**Files:**
- Create: `docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/heaven_eval.py`
- Modify: `docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/test_heaven_benchmark.py` (append `TestHeavenEval`)

**Interfaces:**
- Consumes: `heaven_common.*`, unmodified `scripts/external_test172.py` (invoked via subprocess for `prepare`, `export-upstream`, `seal`, `score`), `src/qpaf/lab/rerank.py` (`fuse_scores`), `src/qpaf/jev/evaluation.py` (`_metrics`), `src/qpaf/r7/sealed.py` (`open_sealed_qrels`), Phase-1 `frozen-policy.json` (`transfer.state_dicts.qpaf_sa`).
- Produces (`heaven_eval.py`):
  - `SYSTEM_SPECS: dict[str, dict]` covering all 6 sealed systems:
    - Live timed (`has_live_latency=True`): `"heaven-online"`, `"f9-live"`, `"static-qwen4b-live"`
    - Non-live (`has_live_latency=False`, JSONL omits `"latency_ms"`): `"heaven-batch"`, `"f9-replay-lam08"`, `"static-qwen4b-replay-lam08"`
  - `verify_f9_gate_parity(raw_scores_parquet: Path, test_predictions_gz: Path, frozen_policy_json: Path, test_ids: Sequence[str], *, tol: float = 1e-12) -> dict` (evaluates `transfer.state_dicts.qpaf_sa` on `raw_scores.parquet` and asserts `max_abs_diff <= tol` vs `qpaf` column of `test_predictions.csv.gz` across all `TEST-172` rows, zero `qrels` read).
  - `build_lam08_replay_rows(sidecar_rows: Sequence[dict], *, lam: float = 0.8) -> list[dict]` (recomputes `qpaf.lab.rerank.fuse_scores` from stored `stage1_top20_scores` and `qwen_top20_logits`, returns `[{"query_id": str, "page_ids": list[str]}]` strictly WITHOUT `"latency_ms"` key, plus per-query recomputed scores for parity check).
  - `verify_pre_seal_parity(*, rankings_paths: dict[str, Path], sidecar_paths: dict[str, Path], test_predictions_gz: Path, max_heaven_score_diff: float = 1e-4, max_heaven_top20_mismatches: int = 1, max_replay_score_diff: float = 1e-12) -> dict` (verifies: (1) all 4 untracked sidecars match their corresponding rankings `172/172` exact `top-20` `page_ids` and records each sidecar's SHA-256 + row count; (2) `heaven-online` vs `heaven-batch` `max_abs_top20_score_diff <= 1e-4` and `top-20` mismatches `<= 1/172` plus exact `top-1`/`top-3`/`top-10`/`top-20` agreement counts; (3) `static-qwen4b-replay-lam08` matches `static-qwen4b-live` `<= 1e-12` and `0` rank diffs; (4) `AB/BA` `86/86` balance from `f9-live-sidecar.jsonl` & `static-qwen4b-live-sidecar.jsonl`; (5) non-live JSONLs contain ZERO `"latency_ms"` keys; (6) diagnostic comparison of `f9-live` and `static-qwen4b-live` against historical `test_predictions.csv.gz`; sets `qrels_read: False`).
  - `seal_all_systems(cohort_path: Path, rankings_paths: dict[str, Path], seal_dir: Path, *, script_path: Path) -> dict[str, Path]` (invokes unmodified `scripts/external_test172.py seal` for all 6 systems, passing `--device "NVIDIA L4" --timing-scope online_retrieval --gpu-seconds <sum_ms/1000.0> --usd-per-gpu-second 0.000206` ONLY for the 3 live systems and NO timing flags for the 3 non-live systems).
  - `verify_committed_seals_and_sidecars(seal_paths: dict[str, Path], parity_path: Path, sidecar_paths: dict[str, Path], *, repo_root: Path, require_committed: bool = True) -> dict` (asserts `parity_path` and all 6 `seal_paths` match `git show HEAD:<rel_path>` byte-for-byte, `qrels_read is False`, `passed is True`, and all 4 sidecar SHA-256s on disk match `parity["sidecars_sha256"]` BEFORE opening `qrels_test_sealed.json`).
  - `compute_supplementary_coverage(rankings_by_system: dict[str, dict[str, list[str]]], sidecars_by_system: dict[str, dict[str, dict]], qrels: dict[str, dict[str, float]]) -> dict` (uses `qpaf.jev.evaluation._metrics` to compute `Recall@20` on all 6 sealed `top-20` rankings + candidate-pool recall for `HEAVEN` Stage-1 `top-200`, `HEAVEN` Stage-2 `top-50`, `M2.8` expanded pool from `candidate_pool_page_ids`, and `F9`/`static` Stage-1 `top-20` pre-Qwen).
  - `score_all_systems(...) -> dict` (runs `verify_committed_seals_and_sidecars` FIRST, invokes unmodified `scripts/external_test172.py score` for all 6 systems writing create-once `*-score.json`, checks `<= 1e-12` agreement, computes supplementary coverage, builds document clusters, runs 10,000-draw paired cluster bootstrap for quality & live latency contrasts annotating `AB/BA` within-container vs cross-container L4 scope, enforces `live_latency_ms = None` on all non-live rows, and writes self-contained `bootstrap_inputs` to `evidence/test172-comparison-results.json`).
  - `build_pilot_report(pilot_heaven_path: Path, pilot_f9_path: Path, ledger_path: Path, out_path: Path, *, cap_usd: float = 3.50, safety_multiplier: float = 1.6) -> dict` (merges both pilot receipts, calls `forecast_full_run_escrow`, validates all 4 pilot pass gates, and writes unified `evidence/pilot-report.json` with `qrels_read: False`).
  - CLI subcommands: `prepare-policy`, `build-pilot-report`, `build-replays`, `seal-all`, `score-all`.

- [ ] **Step 1: Write failing `TestHeavenEval` tests in `evidence/test_heaven_benchmark.py`**

```python
class TestHeavenEval(unittest.TestCase):
    def test_build_lam08_replay_omits_latency_key_and_matches_live_static_within_1e12(self): ...
    def test_pre_seal_parity_detects_heaven_score_drift_and_sidecar_ranking_mismatch(self): ...
    def test_seal_all_sets_timing_null_on_replays_and_consistent_usd_per_1000_on_live(self): ...
    def test_score_all_refuses_uncommitted_seal_or_tampered_sidecar_before_opening_qrels(self): ...
    def test_supplementary_coverage_computes_recall20_and_m28_pool_recall_from_sidecars(self): ...
```

- [ ] **Step 2: Run RED test**

Run: `python -m unittest docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/test_heaven_benchmark.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'heaven_eval'`.

- [ ] **Step 3: Implement `heaven_eval.py`**

Invoke `scripts/external_test172.py` with `sys.executable` (never editing it). Use `open(..., "x")` (create-once) for `test172-comparison-results.json` and `*-score.json`. Keep `qrels_test_sealed.json` completely untouched in `prepare-policy`, `build-replays`, and `seal-all`. Ensure `bootstrap_inputs` stores `clusters`, `per_query_metrics` (all 6 systems: `ndcg@10`, `recall@1`, `recall@3`, `recall@20`), and `per_query_live_ms` (ONLY the 3 live systems) so fresh-clone `verify_bundle.py` recomputes every CI without `.cache/`.

- [ ] **Step 4: Run GREEN tests with `-W error`**

Run: `python -W error -m unittest docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/test_heaven_benchmark.py -v`
Expected: `Ran 13 tests ... OK`.

- [ ] **Step 5: Commit Task 2**

```powershell
git add docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/heaven_eval.py docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/test_heaven_benchmark.py
git commit -m "feat(heaven): add policy prep, lam08 replays, 4-sidecar parity/sealing, and commit-gated scorer"
```

---

### Task 3: Modal L4 Workers for `HEAVEN` (`modal_heaven_worker.py`) & Online `F9`/`static` (`modal_f9_online_worker.py`)

**Files:**
- Create: `docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/modal_heaven_worker.py`
- Create: `docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/modal_f9_online_worker.py`
- Modify: `docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/test_heaven_benchmark.py` (append `TestModalWorkers`)
- Artifacts: `evidence/t3-red.txt`, `evidence/t3-green.txt`

**Interfaces:**
- Consumes: `heaven_common.*` (bundled via `.add_local_file`), Modal volumes `qpaf-m26-full-ocr` (read-only `/m26`), `qpaf-m28-score-cache` (read-only `/m28`), `jev-khuong` (`/jev`).
- Produces (`modal_heaven_worker.py`):
  - Dedicated Modal image: `debian_slim(python_version="3.11")` + `git`, `libgl1`, `libglib2.0-0` + `torch>=2.5` (CUDA 12.4 wheel), `transformers`, `colpali-engine`, `doclayout-yolo`, `qwen-vl-utils`, `nltk`, `opencv-python-headless`, `huggingface-hub`, `tqdm`, `numpy`, `pillow` + NLTK `averaged_perceptron_tagger_eng`, `maxent_ne_chunker_tab`, `words` baked into image + clean `git clone https://github.com/juyeonnn/HEAVEN /opt/HEAVEN && git -C /opt/HEAVEN checkout 3eea5ca61f492d3fa18594d455ee10024932f851` + unmodified `scripts/external_test172.py` & `scripts/run_external_vidoseek.py` copied to `/opt/qpaf/scripts/` + `src/qpaf` to `/opt/qpaf/src/qpaf`.
  - Pure-Python testable helpers: `verify_hf_refs_main_pinned(hub_dir: Path, pinned_revs: dict[str, str]) -> dict`, `plan_sharded_ranges(total: int, num_shards: int) -> list[tuple[int, int]]` (consumes `heaven_common.forecast_full_run_escrow` & escrow API).
  - Remote Modal L4 functions (`gpu="L4"`, `retries=0`, `max_containers=4`):
    - `pilot_heaven_remote(payload: dict) -> dict`: (a) verifies `5,385/5,385` PNGs on `/m26` and page mapping; (b) hydrates & verifies `refs/main` for the 4 HEAVEN HF models (`DocLayout-YOLO`, `dse-qwen2-2b-mrl-v1`, `Qwen2.5-VL-3B-Instruct`, `vidore/colqwen2.5-v0.2` + `colqwen2.5-base`) and enables `HF_HUB_OFFLINE=1`; (c) runs `DLA` → `Assemble` (with `install_naive_concat_shim`, logging actual branch per pilot doc and running an explicit 2-page `< 4` title fixture if `case1_naive_concat` is not naturally hit) → `DSE` → `ColQwen2.5` → `QueryPreprocessor` on the 5 pilot PDFs + 10 pilot queries in an isolated `/jev/external-heaven-test172-20261210/pilot/` subdir; (d) runs BOTH batch `3eea5ca6` (`HEAVEN` class) and online full-corpus L2-normalized `3eea5ca6` on the 10 pilot queries, returning exact score & rank parity; (e) runs a `batch_size = 256` scoring probe scaled to `172` queries × observed pilot max passage token length to directly measure peak L4 VRAM & throughput for `C1a`.
    - `index_b1_dla_remote`, `index_b2_assemble_vspage_remote`, `index_b3_dse_shard_remote`, `index_b3_dse_merge_remote`, `index_b4_colqwen_shard_remote`, `index_b4_colqwen_merge_remote`: durable 4-step index construction into `/jev/external-heaven-test172-20261210/benchmark/ViDoSeek/`, verifying `5,385/5,385` keys, `error_cnt == 0`, byte-exact `embeddings_mapping.json` between B3 and B4, `pad_sequence(..., padding_side='left')`, and L2 normalization.
    - `run_heaven_batch_c1a_remote`: invokes unmodified `scripts/run_external_vidoseek.py heaven` (`check_repo` enforced) to produce `heaven-batch-rankings.jsonl`, then in the same L4 container executes the task-local `HEAVEN` (`3eea5ca6`) batch capture wrapper to emit `heaven-batch-sidecar.jsonl` (`top20_scores`, `stage1_top200_page_ids`, `stage2_top50_page_ids`) and asserts exact `172/172` `top-20` `page_ids` identity with `heaven-batch-rankings.jsonl`.
    - `run_heaven_online_c1b_remote`: loads `DSEEncoder` (`bf16`), `ColQwen25Encoder` (`bf16`), `QueryPreprocessor` (`HF_HUB_OFFLINE=1`), and L2-normalized `float32` index tensors on GPU L4, runs `3` warmup queries, then times all `172` queries individually with `torch.cuda.synchronize()` + `perf_counter()` using canonical `3eea5ca6` full-corpus L2 normalization (`score_stage1`, `score_key`, `score_non_key`) and writes `heaven-online-rankings.jsonl` + `heaven-online-sidecar.jsonl` (including sub-stage timings).
  - Local entrypoints (`--mode pilot | index-b1 | index-b2 | index-b3 | index-b4 | run-c1a | run-c1b`) enforcing escrow `reserve_job` BEFORE `spawn` and `reconcile_job` in `try/finally` (billing 100% on timeout/exception).
- Produces (`modal_f9_online_worker.py`):
  - Modal image reusing `requirements/m22-modal.lock` (matching Mục 4 `modal_live_router.py`), mounting read-only `/m26`, `/m28`, and `/jev`.
  - Remote Modal L4 functions (`gpu="L4"`, `retries=0`):
    - `pilot_f9_online_remote(payload: dict) -> dict`: loads all `5,385` OCR texts + BM25 (`k1=1.5, b=0.75`), all `5,385` dense `BGE-M3` (`page_embeddings-*.npy`) and visual `ColQwen2.5` (`pages-*.pt`) shards from `/m28`, verifies `page_ids` order, runs the 10 pilot queries online from raw text (`ColQwen2.5` in `bf16` first), compares against `raw_scores.parquet` (`56d0c82e...`) reporting `bm25_max_abs_diff`, `dense_max_abs_diff`, `visual_max_abs_diff`, candidate-set `Jaccard`, `static`/`QPAF` `top-20` overlap, peak VRAM, and `ms/query`; automatically runs the pre-locked `fp32` `ColQwen2.5` + `bf16` `BGE-M3` fallback probe inside the same pilot ONLY if `Jaccard < 0.98` or `top-20 < 0.95`.
    - `run_f9_static_online_c2_remote(payload: dict) -> dict`: loads the locked precision configuration + `transfer.state_dicts.qpaf_sa` + `static=[0.0, 0.1, 0.9]` + `Qwen3-Reranker-4B` (`bf16`, prompt SHA `8011f489...`, `max_length=1024`, `batch_size=4`, `HF_HUB_OFFLINE=1`), runs `3` full warmup queries (both arms), then runs all `172` queries in the pre-generated `AB/BA 86/86` schedule with strictly independent per-arm timers (ZERO Stage-1 or candidate sharing between arms during timing), saving `f9-live-rankings.jsonl`, `static-qwen4b-live-rankings.jsonl`, and full untracked sidecars (`f9-live-sidecar.jsonl`, `static-qwen4b-live-sidecar.jsonl` containing full `candidate_pool_page_ids`, `stage1_top20_ids`, `stage1_top20_scores`, `qwen_top20_logits`, `final_top20_scores`, `arm_order`, and sub-stage timings).
  - Local entrypoints (`--mode pilot | run-c2`) enforcing escrow `reserve_job` / `reconcile_job` against the exact same `evidence/budget-ledger.json`.

- [ ] **Step 1: Write failing `TestModalWorkers` tests in `evidence/test_heaven_benchmark.py`**

```python
class TestModalWorkers(unittest.TestCase):
    def test_modal_workers_import_cleanly_under_venv_without_heavy_ml_toplevel(self): ...
    def test_verify_hf_refs_main_pinned_rejects_mismatched_sha(self): ...
    def test_batch_sidecar_validator_requires_exact_172_top20_match_with_batch_jsonl(self): ...
    def test_plan_sharded_ranges_covers_5385_contiguously_without_gaps(self): ...
    def test_worker_source_files_contain_no_qrels_paths_and_use_retries_zero(self): ...
```
*(In `test_modal_workers_import_cleanly_under_venv_without_heavy_ml_toplevel`, check `if not venv_python.is_file(): self.skipTest(...)` so fresh clones without gitignored `.venv` pass cleanly!)*

- [ ] **Step 2: Run RED test and capture `evidence/t3-red.txt`**

Run: `python -m unittest docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/test_heaven_benchmark.py -v`
Expected: FAIL on `TestModalWorkers` (`FileNotFoundError` / missing worker modules).

- [ ] **Step 3: Implement `modal_heaven_worker.py` and `modal_f9_online_worker.py`**

Keep top-level imports strictly stdlib + `modal`. Mirror Mục 4's `modal_live_router.py` atomic volume commit, `HF_HUB_OFFLINE=1` enforcement, and `budget-ledger.json` escrow pattern. In `modal_heaven_worker.py`, keep `/opt/HEAVEN` 100% read-only/clean (`check_repo` passes before `C1a`), and symlink `/mnt/transformers-cache -> /jev/.huggingface/hub` plus all three upstream benchmark paths (`/data/HEAVEN/benchmark`, `/mnt/HEAVEN/benchmark`, `/workspace/HEAVEN-main/benchmark`) to `/jev/external-heaven-test172-20261210/benchmark`.

- [ ] **Step 4: Run GREEN tests (`anaconda3` + `.venv` import check) and capture `evidence/t3-green.txt`**

Run: `python -W error -m unittest docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/test_heaven_benchmark.py -v`
Expected: `Ran 18 tests ... OK` (and `0` skipped in the local worktree with `.venv`).

- [ ] **Step 5: Commit Task 3 (Mandatory Review Gate #1 — Pre-Pilot)**

```powershell
git add docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/modal_heaven_worker.py docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/modal_f9_online_worker.py docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/test_heaven_benchmark.py docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/t3-red.txt docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/t3-green.txt
git commit -m "feat(heaven): add escrow-guarded Modal L4 workers for HEAVEN (3eea5ca6) and online F9/static"
```

---

### Task 4: Phase-A Local Preparation & Mandatory Pilot Check on `NVIDIA L4` (`<= $3.50` Escrow)

**Files:**
- Create: `docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/benchmark-policy.json`
- Create: `docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/pilot-report.json`
- Create: `docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/budget-ledger.json`
- Create: `docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/pilot-heaven.log`
- Create: `docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/pilot-f9.log`

**Interfaces:**
- Consumes: `heaven_eval.py prepare-policy`, `modal_heaven_worker.py --mode pilot`, `modal_f9_online_worker.py --mode pilot`, `qpaf-m28-score-cache` (for `raw_scores.parquet` recovery if missing locally).
- Produces: Locked `benchmark-policy.json` (`qrels_read: false`, `F9` parity `<= 1e-12`, 5 pilot PDFs + 10 pilot queries, `AB/BA` `86/86` schedule), `pilot-report.json` (all 4 pilot checks + locked shard counts & timeouts + full-run escrow forecast `<= $3.50` including `C1a`), and reconciled `budget-ledger.json`.

- [ ] **Step 1: Recover verified `raw_scores.parquet` (`56d0c82e...`) into `.cache/` if absent and run `heaven_eval.py prepare-policy`**

If `<cache_dir>/raw_scores.parquet` is absent, fetch from Modal Volume (or copy an existing local copy verified against SHA-256 `56d0c82efda9264c117611ddd7135fe2384b68a3ec60fbdfd80fb964c386622b`):
```powershell
$env:PYTHONUTF8 = "1"; $env:PYTHONIOENCODING = "utf-8"
.venv/Scripts/modal.exe volume get qpaf-m28-score-cache runs/RUN-QPAF-M2_8-EXPANSION-001-20261021T042029Z-A01/bundle/raw_scores.parquet "C:/Users/lanph/OneDrive/Desktop/Artificial_Intelligent_Project/.cache/heaven-vidoseek-test172-20261210/raw_scores.parquet"
python docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/heaven_eval.py prepare-policy --cache-dir "C:/Users/lanph/OneDrive/Desktop/Artificial_Intelligent_Project/.cache/heaven-vidoseek-test172-20261210" --out-policy docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/benchmark-policy.json
```
Expected: `raw_scores.parquet` SHA `56d0c82e...` and `cohort.json` SHA `96cb42e4...` verified, `F9` `LabGate` matches `test_predictions.csv.gz` `qpaf` column `<= 1e-12`, `qrels_read: false`.

- [ ] **Step 2: Run `modal_heaven_worker.py --mode pilot`, `modal_f9_online_worker.py --mode pilot`, and `heaven_eval.py build-pilot-report` on `NVIDIA L4` (`<= $3.50` escrow)**

Run both pilots via `.venv/Scripts/modal.exe run` writing raw receipts to `.cache/.../pilot-heaven.json` and `.cache/.../pilot-f9.json` (logging stdout/stderr to `evidence/pilot-heaven.log` and `evidence/pilot-f9.log`, reconciling `evidence/budget-ledger.json`), then run `heaven_eval.py build-pilot-report` to emit the single combined `evidence/pilot-report.json`.
Expected:
- `5,385/5,385` PNGs & round-trip page mapping `0` errors.
- All 5 pilot PDFs' actual `Assemble` branches logged AND `naive_concat` shim verified (either naturally or via the 2-page `< 4`-title fixture) with `0` `NameError`.
- Pilot `HEAVEN` online vs batch (`3eea5ca6`) `max_abs_top20_score_diff <= 1e-4` and `10/10` exact `top-20` match; `batch_size=256` × `172q` probe peak VRAM `< 20 GB`.
- Pilot `F9`/`static` `bm25 <= 1e-12`, `dense <= 1e-4`, `Jaccard >= 0.98`, `top-20 >= 0.95`, peak VRAM `< 21 GB` (locked precision recorded).
- `forecast_full_run_escrow` (covering `B1`, `B2`, `B3`, `B4`, `C1a`, `C1b`, `C2`) returns `within_cap: true` (`reconciled_usd + worst_case_escrow_remaining <= $3.50`). If `BLOCKED`, STOP and report to user.

- [ ] **Step 3: Commit Task 4 (Mandatory Review Gate #2 — Post-Pilot, Pre-Full-Index)**

```powershell
git add -f docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/pilot-heaven.log docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/pilot-f9.log
git add docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/benchmark-policy.json docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/pilot-report.json docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/budget-ledger.json
git commit -m "chore(heaven): record Phase-A policy, L4 pilot verification, and full-run escrow forecast"
```

---

### Task 5: Phase-B Full `HEAVEN` 5,385-Page Persistent Indexing on `NVIDIA L4` (Steps B1–B4)

**Files:**
- Create: `docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/heaven-index-report.json`
- Create: `docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/index-b1-dla.log`, `index-b2-assemble.log`, `index-b3-dse.log`, `index-b4-colqwen.log`
- Modify: `docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/budget-ledger.json`

**Interfaces:**
- Consumes: `pilot-report.json` (locked shard counts & `timeout_s >= 1.6×`), `modal_heaven_worker.py` (`--mode index-b1 | index-b2 | index-b3 | index-b4`).
- Produces: Persistent `HEAVEN` index on `/jev/external-heaven-test172-20261210/benchmark/ViDoSeek/` (`layout.json`, `vs-page/`, `layout_chunk_mapping_postprocessed.json`, `vs-page_embeddings_mapping.json`, `vs-page_embeddings_dse.pt`, `embeddings_mapping.json`, `embeddings_dse.pt`, `query_embeddings_dse.pt`, `embeddings_colqwen25.pt`, `input_ids_colqwen25.pt`, `query_embeddings_colqwen25.pt`, `query_input_ids_colqwen25.pt`), `evidence/heaven-index-report.json` (step timings, chunk stats, `naive_concat` count, `embeddings_mapping.json` SHA-256 parity between B3 & B4), and updated reconciled `budget-ledger.json`.

- [ ] **Step 1: Run B1 (`DLA` on 5,385 pages) and B2 (`Assemble` + `VS-Page DSE`) with step-by-step escrow reconciliation**

Expected: `layout.json` covers `5,385/5,385` pages (`error_cnt == 0`); `layout_chunk_mapping_postprocessed.json` covers `5,385/5,385` unique pages; `vs-page_embeddings_dse.pt` committed on `/jev`; `active_reserved_usd == 0.0`.

- [ ] **Step 2: Run B3 (`DSE` 5,385 pages + 172 queries) and B4 (`ColQwen2.5` 5,385 pages + 172 queries) using pilot-locked shards/timeouts**

Expected: Both B3 and B4 merge cleanly in exact `sorted(os.listdir(pages))` order, `embeddings_mapping.json` SHA-256 from B3 equals B4 byte-for-byte, `reconciled_usd + remaining_C_escrow <= $3.50`, `active_reserved_usd == 0.0`.

- [ ] **Step 3: Write `evidence/heaven-index-report.json` and commit Task 5**

```powershell
git add -f docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/index-b1-dla.log docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/index-b2-assemble.log docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/index-b3-dse.log docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/index-b4-colqwen.log
git add docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/heaven-index-report.json docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/budget-ledger.json
git commit -m "chore(heaven): build persistent 5,385-page HEAVEN index on L4 (steps B1-B4)"
```

---

### Task 6: Phase-C Live Online Benchmark & `3eea5ca6` Batch Parity on `NVIDIA L4` (Steps C1a, C1b, C2)

**Files:**
- Create: `docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/heaven-online-timing.json`
- Create: `docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/f9-static-online-timing.json`
- Create: `docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/run-c1a-heaven-batch.log`, `run-c1b-heaven-online.log`, `run-c2-f9-static-online.log`
- Modify: `docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/budget-ledger.json`
- Untracked `.cache/heaven-vidoseek-test172-20261210/`: `heaven-batch-rankings.jsonl`, `heaven-batch-sidecar.jsonl`, `heaven-online-rankings.jsonl`, `heaven-online-sidecar.jsonl`, `f9-live-rankings.jsonl`, `f9-live-sidecar.jsonl`, `static-qwen4b-live-rankings.jsonl`, `static-qwen4b-live-sidecar.jsonl`

**Interfaces:**
- Consumes: Persistent index from Task 5, `benchmark-policy.json`, `modal_heaven_worker.py --mode run-c1a | run-c1b`, `modal_f9_online_worker.py --mode run-c2`.
- Produces: All 4 untracked live/batch ranking JSONLs + all 4 untracked sidecars, committed warm/offline timing summaries (`qrels_read: false`), and final reconciled `budget-ledger.json` (`reconciled_usd <= $3.50`, `active_reserved_usd == 0.0`).

- [ ] **Step 1: Run `C1a` (`run_external_vidoseek.py heaven` + `heaven-batch-sidecar.jsonl`) and `C1b` (`HEAVEN online` 172q warm + `heaven-online-sidecar.jsonl`)**

Expected: `check_repo` passes cleanly on `/opt/HEAVEN`; `heaven-batch-rankings.jsonl` omits `"latency_ms"`; `heaven-online-rankings.jsonl` has finite `"latency_ms"` on all `172` queries; `heaven-online-sidecar.jsonl` records sub-stage timings (`dse_encode_ms`, `stage1_ms`, `colqwen_encode_pos_ms`, `stage2_key_ms`, `stage2_non_key_ms`, `combine_ms`) and `stage1_top200_page_ids` / `stage2_top50_page_ids`.

- [ ] **Step 2: Run `C2` (`F9` `λ=0.9` & `static + Qwen4B` `λ=0.8` 172q warm `AB/BA 86/86` in one L4 container)**

Expected: Exact `86/86` `AB/BA` ordering verified; both `f9-live-rankings.jsonl` and `static-qwen4b-live-rankings.jsonl` have finite `"latency_ms"` on all `172` queries; both sidecars store full `candidate_pool_page_ids` (`<= 600` pages), `stage1_top20_scores`, `qwen_top20_logits`, `final_top20_scores`, and sub-stage timings; `budget-ledger.json` reconciled with `active_reserved_usd == 0.0` and `reconciled_usd <= $3.50`.

- [ ] **Step 3: Commit Task 6 timing summaries, logs, and reconciled ledger**

```powershell
git add -f docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/run-c1a-heaven-batch.log docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/run-c1b-heaven-online.log docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/run-c2-f9-static-online.log
git add docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/heaven-online-timing.json docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/f9-static-online-timing.json docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/budget-ledger.json
git commit -m "chore(heaven): run L4 online benchmark and 3eea5ca6 batch parity on TEST-172 (C1a, C1b, C2)"
```

---

### Task 7: 2-Commit Pre-Seal Parity, `external_test172.py` Sealing, and Unified Page-Level Scoring

**Files:**
- Create (Commit 7A — `qrels_read: false`): `evidence/pre-seal-parity.json`, `evidence/heaven-online-seal.json`, `evidence/f9-live-seal.json`, `evidence/static-qwen4b-live-seal.json`, `evidence/heaven-batch-seal.json`, `evidence/f9-replay-lam08-seal.json`, `evidence/static-qwen4b-replay-lam08-seal.json`
- Create (Commit 7B — Score): `evidence/heaven-online-score.json`, `evidence/f9-live-score.json`, `evidence/static-qwen4b-live-score.json`, `evidence/heaven-batch-score.json`, `evidence/f9-replay-lam08-score.json`, `evidence/static-qwen4b-replay-lam08-score.json`, `evidence/test172-comparison-results.json`

**Interfaces:**
- Consumes: `heaven_eval.py build-replays`, `seal-all`, `score-all`; all 4 live/batch JSONLs & 4 sidecars in `.cache/heaven-vidoseek-test172-20261210/`; `results/m2.8/.../bundle/qrels_test_sealed.json` (`05eaaa81...`, touched ONLY in Step 3!).
- Produces: Committed `qrels_read: false` seal receipts + sidecar hashes (Commit 7A), followed by unified `external_test172.py score` results + supplementary `Recall@20`/coverage + 10k cluster bootstrap CIs + self-contained `bootstrap_inputs` (Commit 7B).

- [ ] **Step 1: Run `heaven_eval.py build-replays` and `heaven_eval.py seal-all` (`qrels_read: false`)**

Run:
```powershell
python docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/heaven_eval.py build-replays --cache-dir "C:/Users/lanph/OneDrive/Desktop/Artificial_Intelligent_Project/.cache/heaven-vidoseek-test172-20261210" --out-parity docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/pre-seal-parity.json
python docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/heaven_eval.py seal-all --cache-dir "C:/Users/lanph/OneDrive/Desktop/Artificial_Intelligent_Project/.cache/heaven-vidoseek-test172-20261210" --out-dir docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence
```
Expected: `HEAVEN online` vs `HEAVEN batch` `max_abs_top20_score_diff <= 1e-4` & `<= 1/172` rank diff; `static-qwen4b-replay-lam08` matches `static-qwen4b-live` `<= 1e-12` & `0` rank diffs; all 4 sidecar SHA-256s recorded & `172/172` aligned; `timing: null` on all 3 non-live seals; `qrels_read: false`.

- [ ] **Step 2: Commit 7A (Mandatory Review Gate #3 — Pre-Score after Commit of Seals)**

```powershell
git add docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/pre-seal-parity.json docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/*-seal.json
git commit -m "chore(heaven): commit pre-seal parity, sidecar hashes, and 6 external_test172 seals (qrels_read=false)"
```
*(Review Gate #3 verifies committed seals, sidecar hashes, parity thresholds, and zero `qrels` reads before Step 3 executes.)*

- [ ] **Step 3: Run `heaven_eval.py score-all` and Commit 7B**

Run:
```powershell
python docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/heaven_eval.py score-all --cache-dir "C:/Users/lanph/OneDrive/Desktop/Artificial_Intelligent_Project/.cache/heaven-vidoseek-test172-20261210" --evidence-dir docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence
```
Expected: Commit-check & sidecar-hash-check pass BEFORE `qrels_test_sealed.json` is opened; all 6 `*-score.json` receipts match `test172-comparison-results.json` to `<= 1e-12`; supplementary `Recall@20` & candidate-pool coverage populated; `10,000`-draw cluster bootstrap CIs computed; `live_latency_ms: null` on all 3 non-live rows.

```powershell
git add docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/*-score.json docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/test172-comparison-results.json
git commit -m "chore(heaven): score sealed TEST-172 rankings via external_test172 and compute 10k cluster bootstrap"
```

---

### Task 8: Defense-Ready Vietnamese Report (`README.md`), Runbook (`workflow.md`), 8-Check Independent Verifier (`verify_bundle.py`), `hashes.json` & Fresh-Clone Verification

**Files:**
- Create: `docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/verify_bundle.py`
- Create: `docs/reports/tasks/heaven-vidoseek-test172-20261210/README.md`
- Create: `docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/workflow.md`
- Create: `docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/verification.json`
- Create: `docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/hashes.json`
- Create: `docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/test-suite-green.txt`
- Modify: `docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/test_heaven_benchmark.py` (append `TestVerifyBundleHelpers`)

**Interfaces:**
- Consumes: All evidence JSONs from Tasks 4–7; `heaven_common.paired_cluster_bootstrap`; `scripts/external_test172.py` constants (`COHORT_SHA`, `QRELS_SHA`).
- Produces (`verify_bundle.py`):
  - CLI flags: `--check-hashes` (verifies `hashes.json` WITHOUT overwriting `verification.json`), `--require-local-cache` (additionally checks `.cache/` `.jsonl` & 4 sidecar SHA-256s), `--check-branch-base` (verifies `git diff --name-only 6465397..HEAD` stays strictly inside `docs/reports/tasks/heaven-vidoseek-test172-20261210/`), `--write-hashes` (writes sorted `hashes.json` + `verification.json`).
  - Independent 8 checks:
    1. Full unit-test suite (`test_heaven_benchmark.py` + `test_router.py` + `test_multiseed.py` + `test_ablation.py` + `tests/test_external*.py`) under `python -W error`.
    2. Seal chain integrity (`6` `*-seal.json` receipts + `sealed_at_utc` + `pre-seal-parity.json` + 4 sidecar SHA-256s, plus `--require-local-cache` disk check).
    3. Schema cleanliness, `0` `NaN`/`Inf`, exact 7 HF 40-char SHAs + `3eea5ca6`, `0` user-home paths (`C:/Users/...`) in committed files, explicit `post_hoc: true`.
    4. Exact metric & 10,000-draw cluster bootstrap recomputation (`<= 1e-12`) from self-contained `bootstrap_inputs`, `<= 1e-12` parity with all 6 `*-score.json`, and strict `live_latency_ms is None` / `timing is None` on all 3 non-live rows.
    5. Ledger audit (`budget-ledger.json`: `<= $3.50`, `active_reserved_usd == 0.0`, every job's `billed_usd` verified).
    6. Git hygiene (`0` `.parquet`/`qrels`/`*.pt` tracked, plus `--check-branch-base` on `6465397..HEAD`).
    7. Markdown link & `ROUND_HALF_UP` table consistency check in `README.md` and `evidence/workflow.md`.
    8. `hashes.json` sorted SHA-256 verification (non-clobbering under `--check-hashes`).

- [ ] **Step 1: Write failing `TestVerifyBundleHelpers` tests in `evidence/test_heaven_benchmark.py`**

```python
class TestVerifyBundleHelpers(unittest.TestCase):
    def test_verify_bundle_detects_non_null_replay_latency_and_round_half_up_drift(self): ...
    def test_verify_bundle_recomputes_bootstrap_from_self_contained_inputs_without_cache(self): ...
    def test_verify_bundle_check_hashes_does_not_mutate_verification_json(self): ...
```

- [ ] **Step 2: Run RED test, implement `verify_bundle.py`, and run GREEN tests (`-W error`)**

Run: `python -W error -m unittest docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/test_heaven_benchmark.py -v`
Expected: `Ran 21 tests ... OK`.

- [ ] **Step 3: Author Vietnamese `README.md` & `evidence/workflow.md`**

Ensure `README.md` explicitly states:
- `TEST-172` is **post-hoc**.
- Same-protocol L4 table (`HEAVEN online`, `F9 λ=0.9`, `static + Qwen4B λ=0.8`, plus replay rows clearly marked `"Không áp dụng (replay)"`) strictly separated from published paper reference table (`HEAVEN 75,04% / 91,33%`, `98,5%` FLOPs vs `ViMDoc` latency, `ViDoRAG`, `PREMIR`, `SCOUT`).
- Exact latency scope: `AB/BA 86/86` within the same L4 container applies to `F9` vs `static + Qwen4B`; comparisons with `HEAVEN (online)` are query-paired (`172` queries) across two separate warm L4 container runs on the same `NVIDIA L4` SKU.
- Three separated cost layers: total experiment L4 ledger cost (`<= $3,50`), one-time offline indexing (`HEAVEN` measured on L4 vs M2.6/M2.8 reference), and warm online cost per `1.000` queries.
- Honest quality-vs-latency trade-off conclusion grounded in paired `CI95` (zero `ROUND_HALF_UP` drift).

- [ ] **Step 4: Generate `verification.json` & `hashes.json`, run full 8/8 verification in worktree AND on a temporary clean `git clone`**

Run:
```powershell
python docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/verify_bundle.py --write-hashes --require-local-cache --check-branch-base
python docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/verify_bundle.py --check-hashes --require-local-cache --check-branch-base
```
Then commit Task 8, create a temporary `git clone` outside the repo, run `python .../verify_bundle.py --check-hashes` inside the fresh clone (confirming `8/8 PASS` with zero `.cache/` and zero `.venv/`), and remove the temporary clone.

```powershell
git add docs/reports/tasks/heaven-vidoseek-test172-20261210/README.md docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/workflow.md docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/verify_bundle.py docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/verification.json docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/hashes.json docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/test_heaven_benchmark.py docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/test-suite-green.txt
git commit -m "docs(heaven): add Mục 5 TEST-172 report, runbook, 8-check verifier, and hashes"
```

### Rà soát báo cáo trước khi push

- [x] Sửa cách diễn giải Recall@20, chênh lệch trước HEAVEN và replay cùng λ trong README. Sửa số lượng test trong chú thích lệnh của workflow.
- [x] Kiểm tra diff thuộc phạm vi hồ sơ. Cập nhật SHA-256 và chạy bộ kiểm chứng với `--check-hashes --require-local-cache --check-branch-base` trước khi commit. Sau khi push, đối chiếu SHA nhánh trên origin.
