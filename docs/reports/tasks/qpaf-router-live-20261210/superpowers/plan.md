# Mục 4: Router Verification & 8-Arm Live EN→FR Benchmark Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and execute a leak-free, reproducible verification of the `top1 − top2` margin router and live end-to-end cost/latency comparing `static [0.0, 0.1, 0.9]` vs `QPAF-SA` (`transfer`, `λ = 0.8`, `top_k = 20`) — first offline on Phase-1 caches (`$0` GPU), then live across 8 full-request arms on two untouched French-document / English-query (`EN→FR`) ViDoRe V3 domains (`physics`, `energy`) under a hard `$3.50` USD L4 escrow cap.

**Architecture:** Five strictly isolated label-trust zones mirroring Phase 1 and Mục 3: (1) local label-free allow-list & 3-layer overlap auditor (`audit_live_sets.py`), (2) local offline analyzer & policy locker (`router_math.py`, `router_engine.py`) reading only Phase-1 caches (`965` ViDoRe V3 dev + `ViDoSeek clean`) to lock `tau_tol` (primary) and `tau_25pct` (shift check), (3) Modal L4 live worker (`modal_live_router.py`) running all 8 arms per query from raw query strings in Williams `8×8` carryover-balanced order under shard-level budget escrow (`budget-ledger.json`), (4) pre-seal live-vs-replay consistency verifier & `qrels_read: false` seal commit before single one-time `qrels` open (`router_engine.py seal` → `open`), and (5) independent 8-check bundle verifier (`verify_bundle.py`) with 10,000-draw stratified cluster bootstrap recomputation and sorted `hashes.json`.

**Tech Stack:** Local `python` (`anaconda3`: `numpy`, `pandas`, `pyarrow`, `unittest`), Modal CLI via `.venv/Scripts/modal.exe` (`tlcn-group1`, volume `jev-khuong`, `requirements/m22-modal.lock`, `L4` GPU @ `$0.000206`/s), Hugging Face pinned Parquet revisions (`vidore/vidore_v3_physics` @ `a0de276f515acc044b72cae8de53a44bb5a8f1f5`, `vidore/vidore_v3_energy` @ `caec06d3c73434d635f710f93bcd898331c59f20`).

**Spec:** `docs/reports/tasks/qpaf-router-live-20261210/superpowers/spec.md`

---

## Global Constraints

- **Worktree & Branch Scope:** Work strictly in `.worktrees/qpaf-router-live-20261210` on branch `research/qpaf-router-live-20261210` (forked from `502df12`). All created/modified files live strictly inside `docs/reports/tasks/qpaf-router-live-20261210/`. ZERO edits to `src/`, `docs/reports/tasks/qpaf-controlled-ablation-20261209/`, or `docs/reports/tasks/qpaf-qarf-multiseed-20261209/`.
- **Local Non-Git Cache Root:** Store all large raw downloads, predictions, 100% Qwen logits, and post-seal `qrels` parquets strictly under `C:/Users/lanph/OneDrive/Desktop/Artificial_Intelligent_Project/.cache/qpaf-router-live-20261210/` (outside git). Never commit `.parquet`, raw logits/predictions, or `qrels` files; use `git add -f` only for bounded Modal `.log` files.
- **Python Environment Split:** Run all offline scripts, tests, and `verify_bundle.py` with `python` (`anaconda3`). Keep `modal_live_router.py` top-level imports strictly stdlib + `modal` (heavy ML/pyarrow imports inside remote functions only) and invoke `.venv/Scripts/modal.exe` with `$env:PYTHONUTF8 = "1"; $env:PYTHONIOENCODING = "utf-8"`.
- **Locked Models & Ranking Formula:** Reuse Phase-1 `frozen-policy.json` (SHA-256 `9114991a0a5a7ebd9e606cb8d57d339f3780b5c2d5eaac586e55209dc3c7c7a0`, `transfer` `static=[0.0, 0.1, 0.9]` and `qpaf_sa` `LabGate`), `BM25(k1=1.5, b=0.75)`, `BGE-M3` (`5617a9f6...`), `ColQwen2.5` (`dcbe8d9c...`/`92908120...`), `Qwen3-Reranker-4B` (`22e68366...`, `prompt_sha256 = 8011f489...`, `max_length=1024`, `batch_size=4`), `channel_depth=200`, `top_k=20`, `lambda=0.8`, `score_full_pool` (`2.0 + (1-λ)*minmax(base_top20) + λ*minmax(qwen_top20)`), deterministic tie-break `(-score, page_id.encode("utf-8"))`.
- **Forbidden Keys (Zero Tolerance Across All Committed JSONs & Worker Inputs):** `answer`, `raw_answers`, `gpt-4o-reasoning`, `summary`, `is-answerable`, `content_type`, `bounding_boxes`, `query_types`, `query_format`, `query_generator`, `query_generation_pipeline`, `source_type`, `query_type_for_generation`.
- **Escrow Hard GPU Budget Cap (`$3.50` USD):** `rate_usd_per_s = 0.000206`, `shard_timeout_seconds = 2400`, `overhead_buffer_seconds = 120`, `3` shards/domain (`6` shards total -> worst-case reservation `$3.11472 < $3.50000`). Reserve BEFORE `spawn`; reconcile completed shards to `max(container_wall_s, local_invocation_wall_s)` and timed-out/cancelled shards to full `timeout_s + overhead_buffer_s`. Separate total experiment GPU cost from warm per-arm `L4 USD / 1,000 queries`.
- **Statistical & Wording Invariants:** `10,000`-draw stratified document-clustered bootstrap (`seed=20261209`), tolerances `tol_ndcg10 = -0.005` & `tol_hit1 = -0.01`, term 100% Qwen strictly `"mốc tham chiếu Qwen 100%"` (never `"trần chất lượng"`), attach live latency ONLY to the 8 actually timed live arms, use `B_d = min(calls_static,d, calls_qpaf,d)` per domain before pooling for matched-budget & random replay, use `dev_rate_actual = k_25pct / 965` for `tau_25pct` shift, and enforce `$K_d = 1$` conditional-CI / non-degenerate-domain guard. All rounded report tables follow uniform `ROUND_HALF_UP` verified programmatically.

## Review Focus

1. **All-equal or heavily tied margins at the 25% quantile (`tau_25pct`) or non-monotonic quality curves (`tau_tol`):** If 40 queries share the exact same margin straddling `241/965`, `tau_25pct` must pick the nearest achievable finite threshold (breaking exact distance ties toward fewer Qwen calls) and report `dev_rate_actual` instead of assuming `25.00%`; if adding Qwen temporarily drops `Hit@1` before recovering at `100%`, `tau_tol` must still inspect all `m + 1` feasible thresholds and never emit `±inf` or `NaN`. → Pinned by Task 2 tests.
2. **Independent bf16 divergence between live router arms (`*_router_*`) and `100%` logit replay (`*_100`) on boundary queries:** Even inside the same L4 container, a query whose Stage-1 `gap` sits within `1e-6` of `tau` or whose two top-20 pages differ by 1 bf16 ULP could flip a routing or rank decision; `seal` must check every query BEFORE opening labels, hard-fail on pipeline-bug magnitudes (`max_abs_gap_diff > 1e-3` or `routing_mismatches/N > 0.01`), and flag `replay_exact_policy_match: false` while keeping live arms authoritative on small bf16 drift. → Pinned by Task 2 tests.
3. **Concurrent shard timeout or cancellation leaking unbilled GPU budget:** If shard 2 of `physics` hits the `2,400s` Modal timeout or fails mid-run, the ledger must keep its full reserved worst-case cost (`2,520s = $0.51912`) accounted for under `"timeout_or_cancelled"` so launching `energy` cannot silently breach `$3.50`. → Pinned by Task 3 tests.
4. **Carryover bias from cyclic arm rotation & incomplete shard merge:** Cyclic `i % 8` rotation leaves the same predecessor before every arm; Williams `8×8` schedule must balance both position and every ordered `(predecessor -> successor)` pair, persist `arm_order`/`predecessor_arm` per query, and reject duplicate/missing queries or cross-shard policy mismatches on merge. → Pinned by Task 2 & Task 3 tests.
5. **Single-cluster collapse ($K_{\text{physics}} = 1$ or $K_{\text{energy}} = 1$) & fresh-clone/post-merge verifier breakage:** Multi-doc French queries could connect an entire domain into `K = 1` (0 bootstrap variance); `evaluate_k1_guard` must downgrade cross-document verdicts unless the non-degenerate domain passes (or mark `DEGENERATE_CLUSTERS_NO_VARIANCE` if both collapse), and `verify_bundle.py --check-hashes` must pass without `.cache/`, without `502df12` branch-base flag, and without clobbering `verification.json`. → Pinned by Task 2 & Task 7 tests.

---

## File Structure Map

| File (`docs/reports/tasks/qpaf-router-live-20261210/...`) | Responsibility | Created / Modified In |
| --- | --- | --- |
| `evidence/audit_live_sets.py` | Label-free HF allow-list loader, 3-layer overlap audit (pairwise + all prior datasets), repo-relative `audit_scope`, manifest writer | Task 1 |
| `evidence/router_math.py` | Feasible finite thresholds (`tau_25pct`/`tau_tol`), help/harm, exact + MC random baseline, `AURC_vs_random`, LODO Ridge diagnostic, Williams `8×8` schedule, stratified cluster bootstrap, `K_d=1` guard, 2-tier + latency verdict matrix | Task 2 |
| `evidence/router_engine.py` | CLI subcommands `analyze-offline`, `lock-policy`, `seal` (pre-seal live-vs-replay parity + Williams check), `open` (allow-list qrels, create-once, live + per-domain matched replay) | Task 2 |
| `evidence/modal_live_router.py` | Budget escrow ledger (`reserve_batch` / `reconcile_shard` / `$3.50` cap) + Modal L4 8-arm full-request live worker (Williams `8×8`, `timeout=2400`, `retries=0`, logit capture post-timer) | Task 3 |
| `evidence/test_router.py` | Full TDD unit-test suite (`TestAuditLiveSets`, `TestRouterMathAndEngine`, `TestModalLiveWorkerAndEscrow`, `TestVerifyBundleHelpers`) | Tasks 1, 2, 3, 7 |
| `evidence/live-overlap-audit.json`, `evidence/live-queries-manifest.json`, `evidence/offline-router-analysis.json`, `evidence/frozen-policy.json` | Phase-A (`$0` GPU) label-free audit, offline Phase-1 analysis & locked policy receipts | Task 4 |
| `evidence/live-physics.calls.json`, `evidence/live-physics.log`, `evidence/live-physics-timing-summary.json`, `evidence/live-energy.calls.json`, `evidence/live-energy.log`, `evidence/live-energy-timing-summary.json`, `evidence/budget-ledger.json` | Phase-B (Modal L4 `<= $3.50`) live run journals, logs, per-domain warm/offline timing summaries & reconciled budget ledger | Task 5 |
| `evidence/live-predictions.seal.json`, `evidence/live-results.json` | Phase-C (`$0` GPU) strict 2-commit pre-open seal receipt (`qrels_read: false`) and single one-time confirmation open results | Task 6 |
| `README.md`, `evidence/workflow.md`, `evidence/verify_bundle.py`, `evidence/verification.json`, `evidence/hashes.json` | Defense-ready Vietnamese report, runbook, 8-check independent verifier (recomputing 10k bootstrap), verification receipt, sorted SHA-256 manifest | Task 7 |

---

### Task 1: Label-Free Allow-List & 3-Layer Overlap Auditor (`audit_live_sets.py`)

**Files:**
- Create: `docs/reports/tasks/qpaf-router-live-20261210/evidence/audit_live_sets.py`
- Create: `docs/reports/tasks/qpaf-router-live-20261210/evidence/test_router.py` (`TestAuditLiveSets`)
- Artifacts: `evidence/t1-red.txt`, `evidence/t1-green.txt`

**Interfaces:**
- Consumes: Prior reference files (read-only): `data/raw/vidoseek-e91a92b/vidoseek.json`, `results/m2.6/.../page_hashes.csv`, Phase-1 `.cache/controlled-ablation-20261209/vidore_run/<slug>/`, Mục 3 `docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/confirmation-queries-manifest.json` & `.cache/qpaf-qarf-multiseed-20261209/`, Live CS `vidore/vidore_v3_computer_science` @ `d5cc7588...`.
- Produces:
  - `LIVE_SPECS: dict[str, dict[str, str]]` (`physics` @ `a0de276f515acc044b72cae8de53a44bb5a8f1f5`, `energy` @ `caec06d3c73434d635f710f93bcd898331c59f20`)
  - `FORBIDDEN_FIELDS: frozenset[str]` (all 13 forbidden column/key names from Global Constraints)
  - `assert_label_free_hf_path(path_or_url: str) -> str`
  - `sanitize_query_rows(rows: Sequence[dict], *, slug: str) -> list[dict]` (returns `[{"query_id": str, "query": str, "language": str}]`, English-only filtered, strips all forbidden keys)
  - `run_overlap_audit(live_data: dict[str, dict], prior_refs: dict[str, dict], *, repo_root: Path | None = None) -> tuple[dict, dict]` returning `(audit_report, manifest)` where `audit_report["qrels_read"] is False`, `audit_scope.*.source` uses repo-relative POSIX paths (no `C:/Users/...`), pairwise collisions drop from BOTH domains, prior collisions drop from live only, and `manifest["subsets"][slug]` stores authoritative `doc_count`, `page_count`, `query_count`, `doc_language`, `queries`, `excluded_doc_ids`, `excluded_query_ids`, and **`allowed_page_ids_sha256`** (SHA-256 of canonical UTF-8 sorted JSON array of all kept `corpus_id`s after applying `excluded_doc_ids`).
  - CLI `python audit_live_sets.py --cache-dir <dir> --out-audit <path> --out-manifest <path>`

- [ ] **Step 1: Write failing `TestAuditLiveSets` tests in `evidence/test_router.py`**

```python
class TestAuditLiveSets(unittest.TestCase):
    def test_allow_list_strips_all_v3_answer_and_generation_fields(self): ...
    def test_hf_path_guard_rejects_qrels_urls_and_unlisted_subdirs(self): ...
    def test_prior_collision_excludes_from_live_only_and_pairwise_excludes_from_both(self): ...
    def test_audit_scope_uses_repo_relative_posix_paths_without_user_home(self): ...
    def test_namespaced_keys_and_jaccard_085_token_overlap_detection(self): ...
```

- [ ] **Step 2: Run RED test and capture `evidence/t1-red.txt`**

Run: `python -m unittest docs/reports/tasks/qpaf-router-live-20261210/evidence/test_router.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'audit_live_sets'`.

- [ ] **Step 3: Implement `audit_live_sets.py`**

Follow Mục 3's `audit_confirmation.py` architecture cleanly, tightened with: (i) full-URL validation against `ALLOWED_HF_SUBDIRS = ("corpus", "queries", "documents_metadata")`, (ii) repo-relative POSIX path normalization in `audit_scope`, (iii) inclusion of Mục 3's 4 confirmation subsets (`finance_en`, `biomedical`, `esg`, `economics`) as prior references alongside `ViDoSeek`, Phase-1 `ViDoRe V3`, and Live `CS`, and (iv) zero forbidden keys (`summary`, `answer`, etc.) in emitted JSON schemas (`overview`, `subset_counts`, `audit_scope`).

- [ ] **Step 4: Run GREEN tests, capture `evidence/t1-green.txt`, and verify zero warnings**

Run: `python -W error -m unittest docs/reports/tasks/qpaf-router-live-20261210/evidence/test_router.py -v`
Expected: `Ran 5 tests ... OK`.

- [ ] **Step 5: Commit Task 1**

```powershell
git add docs/reports/tasks/qpaf-router-live-20261210/evidence/audit_live_sets.py docs/reports/tasks/qpaf-router-live-20261210/evidence/test_router.py docs/reports/tasks/qpaf-router-live-20261210/evidence/t1-red.txt docs/reports/tasks/qpaf-router-live-20261210/evidence/t1-green.txt
git commit -m "feat(router): add label-free EN-FR allow-list sanitizer and 3-layer overlap auditor"
```

---

### Task 2: Router Math, Williams `8×8` Schedule, Stratified Bootstrap & Engine (`router_math.py`, `router_engine.py`)

**Files:**
- Create: `docs/reports/tasks/qpaf-router-live-20261210/evidence/router_math.py`
- Create: `docs/reports/tasks/qpaf-router-live-20261210/evidence/router_engine.py`
- Modify: `docs/reports/tasks/qpaf-router-live-20261210/evidence/test_router.py` (append `TestRouterMathAndEngine`)

**Interfaces:**
- Consumes: `audit_live_sets.FORBIDDEN_FIELDS`, `audit_live_sets.LIVE_SPECS`; Phase-1 `ablation_math.score_full_pool` & `frozen-policy.json` schema (`transfer.anchor`, `transfer.state_dicts.qpaf_sa`, `lambda_transfer=0.8`).
- Produces (`router_math.py`):
  - `ARMS: tuple[str, ...] = ("static_0", "qpaf_sa_0", "static_router_25pct", "qpaf_sa_router_25pct", "static_router_tol", "qpaf_sa_router_tol", "static_100", "qpaf_sa_100")`
  - `enumerate_feasible_thresholds(gaps: Sequence[float]) -> list[dict]` (`[{"tau": float, "routed_count": int, "routed_rate": float}]`, strictly finite `tau`, exact `m + 1` states under `gap < tau`)
  - `select_tau_25pct(gaps: Sequence[float], target_fraction: float = 0.25) -> dict` (minimizes `|k - floor(0.25 * N)|`, ties prefer smaller `k`, returns `tau`, `routed_count`, `dev_rate_actual`)
  - `select_tau_tol(gaps: Sequence[float], ndcg_before: Sequence[float], ndcg_after: Sequence[float], hit1_before: Sequence[float], hit1_after: Sequence[float], *, tol_ndcg10: float = -0.005, tol_hit1: float = -0.01) -> dict` (scans ALL `m + 1` feasible thresholds, returns smallest `k` satisfying BOTH tolerances vs `ref_100`, plus full feasible curve summary)
  - `compute_help_harm_summary(before: Sequence[float], after: Sequence[float], *, tol: float = 1e-12) -> dict`
  - `exact_random_expectation(mean_before: float, mean_after: float, budget: int, total: int) -> float`
  - `stratified_random_curve_by_domain(before_by_domain: dict[str, np.ndarray], after_by_domain: dict[str, np.ndarray], quotas_by_domain: dict[str, int], *, draws: int = 1000, seed: int = 20261209) -> dict`
  - `compute_aurc_vs_random(gaps: Sequence[float], qids: Sequence[str], before: Sequence[float], after: Sequence[float]) -> dict`
  - `fit_lodo_ridge_utility_diagnostic(domain_rows: dict[str, list[dict]], *, alphas: Sequence[float] = (0.1, 1.0, 10.0, 100.0)) -> dict`
  - `build_williams_8x8_schedule(n_queries: int, *, arms: Sequence[str] = ARMS, seed: int = 20261210) -> list[list[str]]` (exact 8×8 Williams Digram-Balanced Latin Square generated ONCE per domain in canonical manifest query order before sharding, with deterministic per-block row shuffle)
  - `verify_williams_balance(arm_orders: Sequence[Sequence[str]], *, arms: Sequence[str] = ARMS) -> dict` (validates every complete 8-query block in restored manifest order for exact position AND exact ordered-pair digram balance, and records any trailing partial block `N % 8` separately under `partial_tail_block`)
  - `build_connected_doc_clusters(qids: Sequence[str], qrels: dict[str, dict[str, float]], page_to_doc: dict[str, str]) -> list[list[str]]`
  - `stratified_cluster_bootstrap(values_by_domain: dict[str, dict[str, float]], clusters_by_domain: dict[str, list[list[str]]], *, draws: int = 10000, seed: int = 20261209) -> dict` (returns `pooled`, `macro2`, `per_domain`, `cluster_counts`, `single_cluster_domains`, `variance_contributions`)
  - `evaluate_router_verdicts(pooled_contrasts: dict, per_domain_contrasts: dict, cluster_counts: dict[str, int], *, tol_ndcg10: float = -0.005, tol_hit1: float = -0.01) -> dict` (returns exact `call_saving_verdict`, `live_latency_verdict`, `raw_latency_faster`, `k1_guard_triggered`, per-condition booleans for `SelfRetain(static)`, `SelfRetain(qpaf_sa)`, `DirectNI`, `CallsReduced`, `LatencyFaster`)
- Produces (`router_engine.py`):
  - `verify_pre_seal_live_vs_replay(live_payloads_by_domain: dict[str, dict], policy: dict, *, max_gap_diff_abort: float = 1e-3, max_routing_mismatch_rate_abort: float = 0.01) -> dict` (Check A `<= 1e-12` same-logit recomputation; Check B live vs replay `gap`, `routed`, ordered `top-20`; sets `replay_exact_policy_match`; raises on systematic bug)
  - `verify_committed_seal_before_qrels(seal_path: Path, *, repo_root: Path, policy_path: Path, manifest_path: Path, predictions_by_domain: dict[str, Path], out_path: Path, require_committed_seal: bool = True) -> dict` (verifies `seal_path` bytes equal `git show HEAD:<rel_seal_path>`, `qrels_read is False`, `williams_balance_verified is True`, `systematic_abort is False`, all 4 file SHA-256 digests match, and `out_path` does not exist — runs STRICTLY BEFORE any `qrels` download!)
  - `download_pinned_qrels(specs: dict[str, dict[str, str]], cache_dir: Path) -> dict[str, list[Path]]` (called ONLY inside `open` AFTER `verify_committed_seal_before_qrels` succeeds; supports injectable `qrels_downloader` for tests)
  - `parse_qrels_allow_list(parquet_paths: Sequence[Path]) -> tuple[dict[str, dict[str, float]], str]` (strictly `{query_id, corpus_id, score}` + canonical `qrels_sha256`)
  - `open_live_results(...)` emits a self-contained `"bootstrap_inputs"` block in `live-results.json` (normalized per-domain `clusters`, `per_query_live` 8-arm `ndcg10`/`hit1`/`hit3`/`routed`/`ms`, and `per_query_replay` matched-budget `ndcg10`/`hit1` without `ms`) sufficient for fresh-clone `verify_bundle.py --check-hashes` to recompute ALL 10,000-draw CIs with zero `.cache/` files on disk!
  - CLI subcommands: `analyze-offline`, `lock-policy`, `seal`, `open`.

- [ ] **Step 1: Write failing `TestRouterMathAndEngine` tests in `evidence/test_router.py`**

```python
class TestRouterMathAndEngine(unittest.TestCase):
    def test_feasible_thresholds_tie_break_fewer_calls_and_nonmonotonic_tau_tol(self): ...
    def test_help_harm_exact_random_expectation_mc_stratified_and_aurc(self): ...
    def test_williams_8x8_balances_full_blocks_and_tracks_partial_tail_in_manifest_order(self): ...
    def test_pre_seal_live_vs_replay_detects_bf16_drift_and_aborts_on_bug(self): ...
    def test_two_tier_verdict_matrix_separate_latency_and_k1_domain_guards(self): ...
    def test_per_domain_matched_quota_replay_omits_live_latency_and_uses_dev_rate_actual(self): ...
    def test_open_never_calls_downloader_if_seal_uncommitted_or_hash_mismatches(self): ...
    def test_open_fresh_clone_bootstrap_inputs_recompute_ci_without_cache_dir(self): ...
```

- [ ] **Step 2: Run RED test to verify failure**

Run: `python -m unittest docs/reports/tasks/qpaf-router-live-20261210/evidence/test_router.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'router_math'`).

- [ ] **Step 3: Implement `router_math.py` and `router_engine.py`**

Key precision points:
- `build_williams_8x8_schedule`: for $n = 8$, generate canonical Williams rows $r_i = [i, (i+1), (i-1), (i+2), (i-2), (i+3), (i-3), (i+4)] \pmod 8$ for $i = 0 \dots 7$ (verify algebraically and by test that every column has all 8 arms and every ordered adjacent pair `(a, b)` with $a \neq b$ occurs exactly once across the 8 rows!), then shuffle the 8 rows per block using `np.random.default_rng(seed)`.
- `select_tau_tol`: iterate all `m + 1` feasible states from `router_math.enumerate_feasible_thresholds` (including `k = 0` and `k = N`), never short-circuit on non-monotonic dips.
- `open_live_results`: strictly separate `live_arms` (carrying `mean_ms`, `p50_ms`, `p95_ms`, `gpu_s_per_1000q`, `l4_usd_per_1000q`, paired `delta_ms` CI95) from `replay_matched_budget`, `replay_budget_grid`, and `replay_vidoseek_transfer` (every replay record sets `"live_latency_ms": None, "latency_note": "replay_only_no_live_latency"`).
- `open_live_results`: also compute `live_vs_replay_metric_sensitivity` (`|ΔnDCG@10|`, `|ΔHit@1|`) whenever `replay_exact_policy_match is False`.

- [ ] **Step 4: Run GREEN tests under `-W error`**

Run: `python -W error -m unittest docs/reports/tasks/qpaf-router-live-20261210/evidence/test_router.py -v`
Expected: `Ran 13 tests ... OK` (5 Task 1 + 8 Task 2).

- [ ] **Step 5: Commit Task 2**

```powershell
git add docs/reports/tasks/qpaf-router-live-20261210/evidence/router_math.py docs/reports/tasks/qpaf-router-live-20261210/evidence/router_engine.py docs/reports/tasks/qpaf-router-live-20261210/evidence/test_router.py
git commit -m "feat(router): add feasible threshold math, Williams 8x8 schedule, pre-seal parity, and 2-tier verdict engine"
```

---

### Task 3: Escrow Budget Ledger & 8-Arm Live Modal L4 Worker (`modal_live_router.py`)

**Files:**
- Create: `docs/reports/tasks/qpaf-router-live-20261210/evidence/modal_live_router.py`
- Modify: `docs/reports/tasks/qpaf-router-live-20261210/evidence/test_router.py` (append `TestModalLiveWorkerAndEscrow`)
- Artifacts: `evidence/t3-red.txt`, `evidence/test-suite-green.txt`

**Interfaces:**
- Consumes: `frozen-policy.json` (`transfer` `static`/`qpaf_sa` state dicts, `tau_25pct`, `tau_tol`, `lambda=0.8`, `top_k=20`, `channel_depth=200`), `live-queries-manifest.json` (allow-listed EN queries only), `router_math.ARMS`, `router_math.build_williams_8x8_schedule`.
- Produces (`modal_live_router.py`):
  - `CAP_USD = 3.50`, `L4_RATE_USD_PER_S = 0.000206`, `SHARD_TIMEOUT_SECONDS = 2400`, `OVERHEAD_BUFFER_SECONDS = 120`
  - `reserve_shard_batch(ledger_path: Path, *, domain_slug: str, shard_ids: Sequence[int], timeout_s: int = 2400, overhead_s: int = 120, cap_usd: float = 3.50) -> list[str]` (atomic write of `"status": "reserved"` entries BEFORE spawning; raises `RuntimeError` if `reconciled_usd + active_reserved_usd + batch_reserved_usd > cap_usd`)
  - `reconcile_shard_entry(ledger_path: Path, reservation_id: str, *, status: str, app_id: str, function_call_id: str, container_wall_s: float | None, local_wall_s: float | None) -> dict` (`status="completed"` charges `max(container_wall_s, local_wall_s)`; `status="timeout_or_cancelled"` charges full `reserved_seconds = timeout_s + overhead_s`)
  - `merge_live_shards(shards: Sequence[dict], expected_qids: Sequence[str], *, expected_policy_sha256: str, expected_allowed_page_ids_sha256: str) -> dict` (restores canonical manifest query order `manifest_index = 0..N-1`, validates exact query coverage, zero duplicates, identical `dataset`/`revision`/`policy_sha256`/`allowed_page_ids_sha256`/`page_ids`, exact 8 arms per query, preserves per-shard `offline_seconds`, exact `arm_order`, and post-timer `100%` logits)
  - Remote Modal function `execute_live_shard(slug: str, dataset: str, revision: str, expected_pages: int, excluded_doc_ids: list[str], allowed_page_ids_sha256: str, policy_bytes: bytes, scheduled_queries: list[dict], shard_index: int, total_shards: int) -> bytes` (`gpu="L4", cpu=4, memory=16384, timeout=2400, retries=0`, `max_containers=3`, read-only volume `/jev`), where `scheduled_queries` carries pre-assigned `{"manifest_index": int, "query_id": str, "query": str, "arm_order": list[str]}` generated ONCE per domain in canonical manifest order before sharding!
  - Local entrypoint `modal run modal_live_router.py --slug <physics|energy> --policy <path> --manifest <path> --ledger <path> --out-cache <path> --calls-log <path> --summary-out <path> --shards 3`.

- [ ] **Step 1: Write failing `TestModalLiveWorkerAndEscrow` tests in `evidence/test_router.py`**

```python
class TestModalLiveWorkerAndEscrow(unittest.TestCase):
    def test_escrow_reserves_concurrent_shards_blocks_over_3p50_and_reconciles_timeout(self): ...
    def test_modal_live_worker_imports_cleanly_at_isolated_root_and_in_venv(self): ...
    def test_corpus_filter_enforces_excluded_doc_ids_and_allowed_page_ids_sha256(self): ...
    def test_shard_dispatch_preserves_domain_level_williams_order_on_merge(self): ...
    def test_worker_rejects_forbidden_query_fields_and_missing_qrels_read_false(self): ...
```

- [ ] **Step 2: Run RED test and capture `evidence/t3-red.txt`**

Run: `python -m unittest docs/reports/tasks/qpaf-router-live-20261210/evidence/test_router.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'modal_live_router'`).

- [ ] **Step 3: Implement `modal_live_router.py`**

Key invariants:
- Pure-stdlib + `modal` top-level imports ONLY (no `numpy`/`torch`/`pyarrow` or `router_math` imported at top level!). Wrap `modal.Image` construction in `if modal.is_local():` mounting `src/qpaf` to `/root/src/qpaf` and `router_math.py` to `/root/router_math.py`, and import `from router_math import ARMS, build_williams_8x8_schedule` inside `execute_live_shard`.
- Inside `execute_live_shard`: load corpus from pinned HF revision (strict allow-list `["corpus_id", "doc_id", "markdown", "image"]`), **filter out `doc_id in set(excluded_doc_ids)` BEFORE building any index**, sort pages by UTF-8 `corpus_id`, and assert BOTH `len(page_ids) == expected_pages` AND exact `sha256` match against `allowed_page_ids_sha256`! Build `BM25`, load `BGE-M3` (`5617a9f6`), `ColQwen2.5` (`dcbe8d9c`/`92908120`), `Qwen3-Reranker-4B` (`22e68366`), `LabGate` (`qpaf_sa`), encode page indexes, run warm-up (all recorded under `offline_seconds`).
- In `local_entrypoint`: generate the Williams `8×8` schedule ONCE for the full domain manifest in canonical query order (`build_williams_8x8_schedule_stdlib(len(queries), seed=20261210)` pure-stdlib helper inside `modal_live_router.py`, verified bit-identical to `router_math.build_williams_8x8_schedule` by unit test!), attach `manifest_index` and `arm_order` to each query BEFORE slicing `scheduled_queries[s::shards]` into shards! Inside `execute_live_shard`, iterate each query's exact pre-assigned `arm_order`, re-running the **entire online pipeline from raw query string** inside `torch.cuda.synchronize()` + `perf_counter()` for every single arm! Capture `stage1_top20_ids`, `stage1_top20_scores`, `qwen_top20_logits` ONLY on `static_100` and `qpaf_sa_100` strictly **after** `ms` is stopped! Return UTF-8 JSON `bytes` (`container_wall_seconds` measured from function entry to exit!).
- In `local_entrypoint`: call `reserve_shard_batch` BEFORE spawning ANY shard; write `calls.json` as each shard spawns; wrap `call.get(timeout=2700)` in `try/except` so ANY timeout/failure reconciles `"timeout_or_cancelled"` charging the full `2,520s` reservation!

- [ ] **Step 4: Run full GREEN test suite (`test_router.py` + `test_multiseed.py` + `test_ablation.py` + `test_external*.py`) + `.venv` Modal import check, capture `evidence/test-suite-green.txt`**

Run:
- `python -W error -m unittest docs/reports/tasks/qpaf-router-live-20261210/evidence/test_router.py -v`
- `python -m unittest docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/test_multiseed.py -v`
- `python -m unittest docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/test_ablation.py -v`
- `python -m unittest discover -s tests -p "test_external*.py" -v`
- `C:/Users/lanph/OneDrive/Desktop/Artificial_Intelligent_Project/.venv/Scripts/python.exe -c "import sys; sys.path.insert(0, 'docs/reports/tasks/qpaf-router-live-20261210/evidence'); import modal_live_router; print('MODAL_VENV_IMPORTS_OK')"`
Expected: `18 + 20 + 22 + 12 = 72/72` tests `OK` + `MODAL_VENV_IMPORTS_OK`.

- [ ] **Step 5: Commit Task 3**

```powershell
git add docs/reports/tasks/qpaf-router-live-20261210/evidence/modal_live_router.py docs/reports/tasks/qpaf-router-live-20261210/evidence/test_router.py docs/reports/tasks/qpaf-router-live-20261210/evidence/t3-red.txt docs/reports/tasks/qpaf-router-live-20261210/evidence/test-suite-green.txt
git commit -m "feat(router): add escrow budget guard and 8-arm Williams-balanced Modal L4 worker"
```

---

### Task 4: Phase-A Execution (`$0.00` GPU) — Live Dataset Overlap Audit, Offline Phase-1 Router Analysis & Frozen Policy Lock

**Files:**
- Create: `docs/reports/tasks/qpaf-router-live-20261210/evidence/live-overlap-audit.json`
- Create: `docs/reports/tasks/qpaf-router-live-20261210/evidence/live-queries-manifest.json`
- Create: `docs/reports/tasks/qpaf-router-live-20261210/evidence/offline-router-analysis.json`
- Create: `docs/reports/tasks/qpaf-router-live-20261210/evidence/frozen-policy.json`

- [ ] **Step 1: Run label-free overlap audit on `physics` and `energy` (`$0` GPU, `qrels_read = false`)**

Run: `python docs/reports/tasks/qpaf-router-live-20261210/evidence/audit_live_sets.py --cache-dir C:/Users/lanph/OneDrive/Desktop/Artificial_Intelligent_Project/.cache/qpaf-router-live-20261210/hf_audit --out-audit docs/reports/tasks/qpaf-router-live-20261210/evidence/live-overlap-audit.json --out-manifest docs/reports/tasks/qpaf-router-live-20261210/evidence/live-queries-manifest.json`
Verify: `qrels_read == false`, zero forbidden keys, repo-relative POSIX `audit_scope` paths, authoritative counts recorded (`physics`: 42 FR PDFs / 1,674p / 302 EN q; `energy`: 41 FR PDFs / 2,225p / 308 EN q unless collisions drop any).

- [ ] **Step 2: Run offline Phase-1 cache router analysis (`$0` GPU)**

Run: `python docs/reports/tasks/qpaf-router-live-20261210/evidence/router_engine.py analyze-offline --phase1-cache C:/Users/lanph/OneDrive/Desktop/Artificial_Intelligent_Project/.cache/controlled-ablation-20261209 --phase1-policy docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/frozen-policy.json --raw-scores C:/Users/lanph/OneDrive/Desktop/Artificial_Intelligent_Project/.cache/m52-inputs/raw_scores.parquet --queries-json C:/Users/lanph/OneDrive/Desktop/Artificial_Intelligent_Project/data/raw/vidoseek-e91a92b/vidoseek.json --out docs/reports/tasks/qpaf-router-live-20261210/evidence/offline-router-analysis.json`
Verify: complete Qwen help/harm counts, margin vs exact/MC random curves, `AURC_vs_random`, LODO Ridge utility diagnostic, and `ViDoSeek val_clean` 25% transfer diagnostic on `965` ViDoRe V3 queries; zero `NaN`/`Inf`, zero forbidden keys.

- [ ] **Step 3: Lock `evidence/frozen-policy.json` (`qrels_live_read = false`)**

Run: `python docs/reports/tasks/qpaf-router-live-20261210/evidence/router_engine.py lock-policy --offline-analysis docs/reports/tasks/qpaf-router-live-20261210/evidence/offline-router-analysis.json --phase1-policy docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/frozen-policy.json --audit docs/reports/tasks/qpaf-router-live-20261210/evidence/live-overlap-audit.json --manifest docs/reports/tasks/qpaf-router-live-20261210/evidence/live-queries-manifest.json --out docs/reports/tasks/qpaf-router-live-20261210/evidence/frozen-policy.json`
Verify: finite `tau_tol`, `tau_25pct` (with exact `dev_rate_actual` & `k/965`), `tau_val_clean_25pct`, `qrels_live_read == false`, exact SHA-256 inputs chain, zero `physics`/`energy` `qrels` on disk anywhere.

- [ ] **Step 4: Run `test_router.py` and commit Phase-A artifacts**

Run: `python -m unittest docs/reports/tasks/qpaf-router-live-20261210/evidence/test_router.py -v`
Commit ONLY the 4 JSON receipts (`chore(router): record Phase-A overlap audit, offline router analysis, and frozen policy`).

---

### Task 5: Phase-B Execution (Modal L4, Hard Cap `$3.50` USD) — Live 8-Arm Benchmark on `Physics` then `Energy`

**Files:**
- Create: `docs/reports/tasks/qpaf-router-live-20261210/evidence/budget-ledger.json`
- Create: `docs/reports/tasks/qpaf-router-live-20261210/evidence/live-physics.calls.json`, `evidence/live-physics.log` (`git add -f`), `evidence/live-physics-timing-summary.json`
- Create: `docs/reports/tasks/qpaf-router-live-20261210/evidence/live-energy.calls.json`, `evidence/live-energy.log` (`git add -f`), `evidence/live-energy-timing-summary.json`

- [ ] **Step 1: Run live 8-arm Modal L4 benchmark on `physics` (`3` shards, `timeout=2400`, `qrels_read=false`)**

Run (with `$env:PYTHONUTF8 = "1"; $env:PYTHONIOENCODING = "utf-8"`):
`modal run docs/reports/tasks/qpaf-router-live-20261210/evidence/modal_live_router.py --slug physics --policy docs/reports/tasks/qpaf-router-live-20261210/evidence/frozen-policy.json --manifest docs/reports/tasks/qpaf-router-live-20261210/evidence/live-queries-manifest.json --ledger docs/reports/tasks/qpaf-router-live-20261210/evidence/budget-ledger.json --out-cache C:/Users/lanph/OneDrive/Desktop/Artificial_Intelligent_Project/.cache/qpaf-router-live-20261210/live/physics_predictions.json --calls-log docs/reports/tasks/qpaf-router-live-20261210/evidence/live-physics.calls.json --summary-out docs/reports/tasks/qpaf-router-live-20261210/evidence/live-physics-timing-summary.json --shards 3` (tee output to `evidence/live-physics.log`).
Verify: `budget-ledger.json` reconciled all 3 `physics` shards cleanly, `reconciled_usd + 1.55736 <= 3.50`, exact `manifest["subsets"]["physics"]["query_count"] * 8` requests captured, exact `allowed_page_ids_sha256` matched, zero `qrels` downloaded.

- [ ] **Step 2: Run live 8-arm Modal L4 benchmark on `energy` (`3` shards, `timeout=2400`, `qrels_read=false`)**

Run the exact same command for `--slug energy`, writing `energy_predictions.json`, `live-energy.calls.json`, `live-energy.log`, and `evidence/live-energy-timing-summary.json`.
Verify: `budget-ledger.json` total reconciled `billed_usd <= 3.50`, `active_reserved_usd == 0.0`, exact `manifest["subsets"]["energy"]["query_count"] * 8` requests captured, exact `allowed_page_ids_sha256` matched, zero `qrels` on disk, zero `.parquet`/raw logits in git.

- [ ] **Step 3: Commit Phase-B live receipts & reconciled budget ledger**

Confirm `git status --short` shows ONLY the bounded receipts/logs/ledger (zero raw predictions or `qrels`), run `test_router.py`, and commit (`chore(router): record Phase-B 8-arm live L4 runs and reconciled budget ledger`).

---

### Task 6: Phase-C Execution (`$0.00` GPU) — Strict 2-Commit Pre-Seal Parity Gate & Single One-Time Confirmation Open

**Files:**
- Commit 1 (Task 6A, reviewed BEFORE any `qrels` download) Create: `docs/reports/tasks/qpaf-router-live-20261210/evidence/live-predictions.seal.json`
- Commit 2 (Task 6B, after Task 6A review passes) Create: `docs/reports/tasks/qpaf-router-live-20261210/evidence/live-results.json`

- [ ] **Step 1 (Task 6A): Run `router_engine.py seal` (includes mandatory Pre-Seal Live-vs-Replay Parity Check & domain-level Williams Balance Check) and COMMIT BEFORE ANY `qrels` DOWNLOAD**

Run: `python docs/reports/tasks/qpaf-router-live-20261210/evidence/router_engine.py seal --physics-predictions C:/Users/lanph/OneDrive/Desktop/Artificial_Intelligent_Project/.cache/qpaf-router-live-20261210/live/physics_predictions.json --energy-predictions C:/Users/lanph/OneDrive/Desktop/Artificial_Intelligent_Project/.cache/qpaf-router-live-20261210/live/energy_predictions.json --policy docs/reports/tasks/qpaf-router-live-20261210/evidence/frozen-policy.json --manifest docs/reports/tasks/qpaf-router-live-20261210/evidence/live-queries-manifest.json --out-seal docs/reports/tasks/qpaf-router-live-20261210/evidence/live-predictions.seal.json`
Verify: `qrels_read == false`, `same_logit_recompute_max_diff <= 1e-12`, `williams_balance_verified == true` (full 8-query blocks + recorded partial tail in restored manifest order), exact `routing_mismatches`, `top20_order_mismatches`, `replay_exact_policy_match`, and valid `predictions_sha256` per domain.
**COMMIT 1 NOW** (`chore(router): seal live predictions and pre-seal parity check before single qrels open`) — **MANDATORY INDEPENDENT REVIEW GATE BEFORE STEP 2 (`qrels` download)!**

- [ ] **Step 2 (Task 6B, strictly AFTER Task 6A review approval): Run create-once `router_engine.py open` (verifies committed seal bytes & all SHA-256 hashes BEFORE downloading pinned `qrels` once)**

Run: `python docs/reports/tasks/qpaf-router-live-20261210/evidence/router_engine.py open --physics-predictions C:/Users/lanph/OneDrive/Desktop/Artificial_Intelligent_Project/.cache/qpaf-router-live-20261210/live/physics_predictions.json --energy-predictions C:/Users/lanph/OneDrive/Desktop/Artificial_Intelligent_Project/.cache/qpaf-router-live-20261210/live/energy_predictions.json --seal docs/reports/tasks/qpaf-router-live-20261210/evidence/live-predictions.seal.json --policy docs/reports/tasks/qpaf-router-live-20261210/evidence/frozen-policy.json --manifest docs/reports/tasks/qpaf-router-live-20261210/evidence/live-queries-manifest.json --qrels-cache-dir C:/Users/lanph/OneDrive/Desktop/Artificial_Intelligent_Project/.cache/qpaf-router-live-20261210/live/_qrels_downloads --out docs/reports/tasks/qpaf-router-live-20261210/evidence/live-results.json`
*(Inside `open`, `verify_committed_seal_before_qrels` runs FIRST — confirming `live-predictions.seal.json` matches `git show HEAD:...` byte-for-byte and every input SHA-256 matches — and ONLY THEN downloads pinned `qrels/*.parquet` into `--qrels-cache-dir`!)*
Verify: `sealed_utc < opened_utc`, zero `NaN`/`Inf`, zero forbidden keys, actual $K_{\text{physics}}$, $K_{\text{energy}}$, self-contained `bootstrap_inputs` present for fresh-clone CI recomputation without `.cache/`, `queries_affected_by_doc_exclusion == 0`, `queries_without_positive`, exact two-tier `call_saving_verdict` & independent `live_latency_verdict`, per-domain matched-budget replay (`B_d = min(...)`) & random baseline (`live_latency_ms: None`), and `tau_25pct` shift vs `dev_rate_actual`.

- [ ] **Step 3 (Task 6B): Run `test_router.py` and commit `evidence/live-results.json` (Commit 2)**

Confirm clean tree with ONLY `evidence/live-results.json` staged (zero `qrels` or `.parquet` in worktree) and commit (`chore(router): record single one-time live EN-FR open results`).

---

### Task 7: Final Vietnamese Report, Runbook, 8-Check Independent Verifier & SHA-256 Manifest

**Files:**
- Create: `docs/reports/tasks/qpaf-router-live-20261210/README.md`
- Create: `docs/reports/tasks/qpaf-router-live-20261210/evidence/workflow.md`
- Create: `docs/reports/tasks/qpaf-router-live-20261210/evidence/verify_bundle.py`
- Modify: `docs/reports/tasks/qpaf-router-live-20261210/evidence/test_router.py` (append `TestVerifyBundleHelpers`)
- Create: `docs/reports/tasks/qpaf-router-live-20261210/evidence/verification.json`
- Create: `docs/reports/tasks/qpaf-router-live-20261210/evidence/hashes.json`

**Interfaces:**
- `verify_bundle.py` CLI: `--check-hashes`, `--require-local-cache` (default `False` for fresh-clone portability), `--check-branch-base` (default `False` for post-merge portability; checks `502df12..HEAD` when enabled), `--out <path>` (NEVER overwrites `verification.json` when `--check-hashes` runs without `--out`).
- **8 Independent Checks in `verify_bundle.py`:**
  1. `1_unit_tests`: runs `test_router.py` (`>= 21` tests), `test_multiseed.py` (`>= 20`), `test_ablation.py` (`>= 22`), `tests/test_external*.py` (`>= 12`) using anchored `(?m)^Ran\s+(\d+)\s+tests?\s+in\s+([0-9.]+)s` and `UNITTEST_OK_RE = re.compile(r"(?m)^OK(?:\s*\([^)]*\))?\s*$")`.
  2. `2_seals_and_opening`: verifies `frozen-policy.json` (`qrels_live_read is False`), `live-predictions.seal.json` (`qrels_read is False`, `sealed_utc < opened_utc`, pre-seal parity receipt, Williams balance receipt, SHA-256 chain with `live-results.json`), plus local `.cache` predictions SHA-256 if present (required under `--require-local-cache`).
  3. `3_audit_and_schema_hygiene`: recursive scan of all committed evidence JSONs for zero `FORBIDDEN_FIELDS`, zero `NaN`/`Inf`, exact 2 pinned HF SHAs, and repo-relative `audit_scope` paths (zero user home directory leaks).
  4. `4_results_and_verdict_recomputation`: works on a **fresh clone with ZERO `.cache/`** by reading ONLY `live-results.json["bootstrap_inputs"]` (normalized per-domain `clusters`, `per_query_live`, `per_query_replay`) to independently recompute `Live Pooled` & `Macro-2` means, `dev_rate_actual` shifts, per-domain matched quotas `B_d = min(...)`, exact random expectations, `10,000`-draw stratified cluster bootstrap `ci95` (`seed=20261209`, `max_bootstrap_ci_recompute_diff <= 1e-12`) via `router_math.stratified_cluster_bootstrap`, `K_d = 1` guards, 2-tier `call_saving_verdict`, independent `live_latency_verdict`, and confirms every replay row has `live_latency_ms is None`.
  5. `5_budget_ledger`: independently recomputes every shard reservation & reconciliation entry (`billed_usd <= 3.50`, `active_reserved_usd == 0.0`, zero un-reconciled shards) and confirms experiment cost is separated from per-arm warm `L4 USD / 1,000 queries`.
  6. `6_git_hygiene`: zero forbidden files (`.parquet`, `qrels*`, `*_predictions.json`, `*.pt`), zero edits outside task dir (`--check-branch-base` verifies `502df12..HEAD`), clean working tree.
  7. `7_markdown_links`: resolves all relative Markdown links and Modal app URLs (`live-*.calls.json`) in `README.md` and `evidence/workflow.md`, verifies zero hardcoded user home paths (`C:/Users/` or `C:\Users\`).
  8. `8_hashes_manifest` (`--check-hashes`): exact set equality with `git ls-files docs/reports/tasks/qpaf-router-live-20261210` minus `evidence/hashes.json`, byte-for-byte SHA-256 match, and confirms `verification.json` has `overall_passed is True`.

- [ ] **Step 1: Add failing `TestVerifyBundleHelpers` tests in `evidence/test_router.py` (RED)**

Test `UNITTEST_OK_RE` (`OK`, `OK (skipped=1)`, rejects `FAILED`), forbidden/finite/hardcoded-path scanners, and `--check-hashes` non-clobbering / fresh-clone cache portability.

- [ ] **Step 2: Implement `evidence/verify_bundle.py` and verify `TestVerifyBundleHelpers` passes (GREEN)**

Run: `python -m unittest docs/reports/tasks/qpaf-router-live-20261210/evidence/test_router.py -v`
Expected: `>= 21` tests `OK`.

- [ ] **Step 3: Write `README.md` & `evidence/workflow.md` with 100% programmatic `ROUND_HALF_UP` verification**

Ensure `README.md` covers:
- Tóm tắt điều hành (strict `EN→FR` cross-lingual + domain-shift framing, exact `tau_tol` 2-tier verdict + separate live latency verdict, `K_physics` / `K_energy` & `$K_d = 1$` caveat if triggered, `"mốc tham chiếu Qwen 100%"` terminology).
- Offline Phase-1 cache tables (`ViDoSeek val_clean`, `test_clean`, `ViDoRe V3` 965q): Qwen help/harm, margin vs exact/MC random + `AURC_vs_random`, LODO Ridge utility diagnostic, `ViDoSeek → ViDoRe` 25% transfer row, locked `tau_tol` & `tau_25pct` (with `dev_rate_actual`).
- **Tách rõ Hai kết quả live trên `Physics`, `Energy`, `Pooled`, `Macro-2`:**
  - *Kết quả 1 — Cùng số lượt gọi Qwen ($B_d = \min(\text{calls}_{\text{static}, d}, \text{calls}_{\text{qpaf}, d})$ trong từng miền $d$ rồi mới gộp):* `Hit@1`, `nDCG@10`, CI95 cụm `QPAF-SA − static`, đối chiếu chọn ngẫu nhiên cùng quota $B_d$, hàng replay chuyển ngưỡng `ViDoSeek` (tất cả ghi rõ `Độ trễ live: không áp dụng (replay)`).
  - *Kết quả 2 — Ngưỡng khóa live (`tau_tol` chính, `tau_25pct` đo dịch chuyển tỷ lệ gọi so với `dev_rate_actual`):* số lượt gọi thực tế, tỷ lệ gọi (`%`), độ trễ warm toàn yêu cầu (`mean`, `p50`, `p95` ms/câu, `GPU-giây/1.000 câu`, `L4 USD/1.000 câu`), `Δms` ghép cặp + CI95, kiểm tra 2 lớp (`SelfRetain`, `DirectNI`, `CallsReduced`, `LatencyFaster`), và tách biệt chi phí dựng chỉ mục `offline_seconds` cùng tổng chi phí GPU thí nghiệm (`budget-ledger.json` `<= $3,50`).
- Parameterized PowerShell reproduction snippet (`$repoRoot = (git rev-parse --show-toplevel).Trim()`, `$dataRoot = $repoRoot`, `$tmp = "$dataRoot/.cache/qpaf-router-live-20261210/repro-check"` — zero hardcoded user paths!) + defense/Word Section 6 wording notes.
- Programmatically verify ZERO `ROUND_HALF_UP` mismatches across every table cell and prose value against committed JSONs!

- [ ] **Step 4: Generate `evidence/verification.json` & sorted `evidence/hashes.json`, commit Task 7, and verify BOTH post-commit modes**

Run:
1. `python docs/reports/tasks/qpaf-router-live-20261210/evidence/verify_bundle.py --require-local-cache --check-branch-base --out docs/reports/tasks/qpaf-router-live-20261210/evidence/verification.json`
2. Generate sorted `evidence/hashes.json` covering all other tracked files under `docs/reports/tasks/qpaf-router-live-20261210/`.
3. Commit cleanly (`feat(router): add Vietnamese report, workflow runbook, 8-check verifier, and SHA-256 manifest`).
4. Run post-commit:
   - `python docs/reports/tasks/qpaf-router-live-20261210/evidence/verify_bundle.py --check-hashes`
   - `python docs/reports/tasks/qpaf-router-live-20261210/evidence/verify_bundle.py --check-hashes --require-local-cache --check-branch-base`
   - `git status --short --untracked-files=all`
Expected: exit `0`, `overall_passed: true` (`8/8` checks `true`) in BOTH modes, clean working tree.
