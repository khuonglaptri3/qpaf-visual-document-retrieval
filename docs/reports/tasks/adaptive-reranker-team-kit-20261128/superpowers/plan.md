# Adaptive reranker team kit Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Deliver runnable code on three new owner branches with interoperable artifacts and aggregation.
**Architecture:** Add qpaf.adaptive beside the frozen Jev/F9 modules; reuse safe JSON/pair/scorer utilities. Deterministic stdlib data/evaluation/router core and an optional real HF/Torch encoder training path. Shared code first, owner configs and new branches after verification.
**Tech Stack:** Python >=3.11, unittest, optional PyTorch/Transformers; existing CPU runtime for no-download tiny model integration.
**Spec:** [spec.md](spec.md).

## Global Constraints

- No paid GPU/cloud, no sealed project qrels, no real weights/corpus downloads for testing, no private data in commits.
- Preserve old branches and main working-tree files; new branches derive from shared toolkit commit 001175ac0023a0f71b81428c3af3e90f0b724466.
- Explicit train/development/calibration/test roles, doc/query-family separation, finite numbers and exact input hashes.
- Synthetic runs remain labeled; replay cost is not live latency. Direct-heavy baseline excludes unnecessary student/router work.
- Tests use real calculations and local tiny models; no success claim from scaffolding alone.
- Task bundle layout: README.md, evidence/, superpowers/{spec.md,plan.md}; evidence contains all logs/reviews.

## Review Focus

Missing or duplicate candidate scores; document leakage via training candidates; treating unknown as negative; stale router/checkpoint identity after student changes; incompatible result aggregation and hidden cascade costs. Each is covered in Tasks 1–4 tests.

### Task 1: Data contracts and training-group construction

**Files:** Create src/qpaf/adaptive/{__init__,contracts,data}.py and tests/test_adaptive_data.py.
**Interfaces:** Reuse qpaf.jev.contracts JSON/hash helpers. Expose validate_bundle(bundle)->dict, load_bundle(path)->dict, validate_action(cache,bundle,pairs_sha256)->dict, read_action(path,pairs_path)->dict; data.prepare(pairs_path,documents_path,groups_path,roles_path,out_dir)->dict; data.training_groups(bundle,qrels,teacher_cache,*,role='train',size=20,strategy='sibling',seed=42)->dict; data.demo_bundle()->tuple[bundle,qrels].

Bundle additions: doc_ids map page→document, query_groups map query→group, roles map query→role. qrels is mapping query→mapping label-unit→nonnegative grade. Action cache keeps old pairs_sha256/scores/manifest, adds schema_version=1, action S/T/I, cost_ms mapping every query→nonnegative finite milliseconds; manifest requires model_id, revision, synthetic bool, timing_kind measured|assumed; I additionally requires image provenance. Unknowns remain absent from qrels. Training group output has schema_version, dataset, synthetic, role, strategy, groups list; each {query_id,group,query,pages:[{page_id,doc_id,text,teacher_score,relevance:null|number}]}.

- [x] Write tests for missing doc IDs, group/doc overlap across roles, tampered pair hash, score/cost holes, NaN, positives reserved, unknown relevance null, deterministic sampling, size overflow and test-role training rejection.
- [x] Run `python -m unittest discover -s tests -p test_adaptive_data.py -v` with PYTHONPATH=src; Expected: RED because new module unavailable.
- [x] Implement validation, preparation, group sampling and synthetic fixture. Use test-only files for injected fake models; synthetic fixture may serve demo users.
- [x] Run same command; Expected: all PASS; run affected existing Jev contract tests. Commit task files and evidence only.

### Task 2: Real student training and action scoring

**Files:** Create src/qpaf/adaptive/{training,scoring}.py, tests/test_adaptive_training.py, tests/test_adaptive_scoring.py, requirements/adaptive-models.txt.
**Consumes:** Task1 bundle/action/group schemas.
**Produces:** training.train_encoder(groups_path,model_path,output_dir,*,revision=None,epochs=1,learning_rate=2e-5,temperature=1.0,pair_weight=0.0,seed=42,max_length=512,device='cpu',objective='kd')->dict. Complete save_pretrained checkpoint + tokenizer, training manifest with source hash/role/model identity. scoring.score_action(pairs_path,output_path,*,action,backend,model_path=None,revision=None,device='cpu',max_length=512)->dict and scoring.import_action(pairs_path,raw_path,output_path,*,scoring_spec_path,action,model_id,revision,timing_kind)->dict. Import raw format {pairs_sha256,scoring_spec_sha256,scores:[[query_id,page_id,score],...],cost_ms:{query_id:ms},images_sha256:{page_id:sha256} for I}; both producer digests are verified against frozen files; complete coverage, no silent fallback. BGE/Qwen adapter mapping must use official input/readout; local encoder checkpoint tested.

- [x] Write meaningful loss/mask/guard tests plus tiny local Bert sequence-classifier + tokenizer step/save/reload integration and action import coverage/provenance tests.
- [x] Run focused tests, capture RED. Expected: absent training/scoring behavior; no downloads.
- [x] Implement seeded actual Torch training KL, optional verified pair term, judged-only supervised objective; lazy imports. Reuse existing inference adapters where compatible, keep loaded model and scoring readout identity in manifest; no synthetic-as-real fallback.
- [x] Run focused tests with existing CPU runtime; Expected: real parameters change, finite losses, reload scores match tolerance, all guards pass. Commit task.

### Task 3: Evaluation, expected-gain router and aggregation

**Files:** Create src/qpaf/adaptive/{evaluation,routing}.py and tests/test_adaptive_evaluation.py, tests/test_adaptive_routing.py.
**Consumes:** Task1 bundle/actions. Root can refine exact signatures in brief; no incompatible format changes.
**Produces:** evaluation.evaluate_run(pairs_path,qrels_path,action_paths,output_dir,*,run_id,role='development',gain='linear',k=10,shared_ms=0.0,policy=None)->dict; evaluation.aggregate_reports(report_paths,output_dir,*,reference,bootstrap_samples=1000,seed=42)->dict. Reports carry query IDs/groups, per-query metrics/cost/actions, all pairing/protocol fingerprints and content hashes. routing.fit_router(pairs_path,qrels_path,action_paths,output_path,*,role='train',gain='linear',k=10,ridge=1.0,eta=0.0)->dict; routing.select_actions(bundle,actions,router)->dict query→S/T/I. Fit regularized mean gain using predecision query/retrieval/S/OCR features only; persist normalization, schema and stable action model identities, reject stale student/teacher or role misuse. No third-party numpy requirement for core if feasible; stable linear solve and finite checks.

- [x] Write hand-calculated metric tests including positives outside pool, mapped units, graded gains; reject mixed hashes/gains/roles/synthetic and duplicate run IDs; paired group-bootstrap reproducibility.
- [x] Write router tests with positive/negative action gains, expensive action penalties, shifted student identity, role rejection, missing action/cost, and whole-query action rankings.
- [x] Run RED then implement. Cost reports separate direct-T/I, cascade-always and policy S+selected action; explicit timing_kind. Do not fit/tune from final qrels.
- [x] Run all Task1–3 tests; Expected: PASS, correct costs and anti-leakage. Commit task.

### Task 4: CLI, owner workflows, runbook and delivery

**Files:** Create src/qpaf/adaptive/{cli,owners}.py, scripts/run_adaptive_{phat,thanh,khuong}.py, scripts/adaptive_study.py, configs/adaptive/{phat,thanh,khuong}.json, tests/test_adaptive_cli.py; task README/evidence plus three owner task bundles.
**Consumes:** Tasks1–3 public APIs.
**Produces:** Runnable CLI subcommands prepare, export-train, train, score, import-action, evaluate, fit-router, route/evaluate, aggregate, demo. Owner wrapper defaults to its clearly synthetic demo; accepts --help and config-driven role paths. Full demo creates train/development/calibration/test synthetic groups, binds action caches, fits router on train and evaluates development, writes aggregate.

- [x] Write CLI integration tests exercising actual subprocess demo→aggregate, bad artifact rejection and owner --help. Capture RED.
- [x] Implement CLI/configs and Vietnamese runbook with exact commands, branch ownership, JSON contracts, ordering, transfer, result bundle checksum, aggregation command and completion checklist. Document external official VLM import path and CPU-tested vs real experiment boundaries.
- [x] Run all adaptive tests and affected Jev tests, tiny encoder test, three owner demos and whole-repo baseline comparison. Capture complete failures/skips by name; fix introduced failures.
- [x] Independent task review, whole-branch review; fix consequential issues with RED/GREEN evidence.
- [x] Commit shared code/docs, create each owner branch with owner-specific README/spec/plan/evidence, verify clean export demos, publish only new branches and verify remote SHA. No force pushes or default-branch merges.
- [x] Final artifact/link/hash validation and local handoff index; preserve all pre-existing uncommitted work.

## Execution decisions

User's explicit implementation request preserves approval of the presented approach; do not repeat a generic choice/approval gate. Use SDD sequential implementers and scoped reviews under root control. Native managed worktree at a86d isolates changes. Root integrates documentation and publication; implementation tasks write only their files. The research's CRC guarantee is deliberately not fabricated: empirical harm/coverage are implemented; certification requires a later explicitly specified calibration study.
