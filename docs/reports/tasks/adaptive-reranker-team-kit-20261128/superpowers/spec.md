# Adaptive reranker team kit

Started 2026-11-28. User authorization: after receiving the research and proposed Phát/Thanh/Khương division, user explicitly said “Tạo đi” to creating code, three branches and result aggregation instructions. This authorizes implementation, isolated work, tests, commits and publishing new task branches for the team; it does not authorize paid GPU jobs or opening sealed project test labels. Preserve existing branches and dirty main checkout.

## Intent and approaches

Build the runnable implementation of the research already presented in `reranker-training-and-adaptive-reading-study-20261127`. Reuse frozen F9/Jev shared infrastructure at `001175ac0023a0f71b81428c3af3e90f0b724466`, rather than expand the older feature/lab-f3 checkout or overwrite the three Jev branches. User selected execution of the described training/routing/team-delivery approach. New module namespace `qpaf.adaptive`, generic scientific Python core, explicit optional Torch/Transformers model runtime. Original research remains linked from owner documents; no experimental gain is promised.

Three new branches, each containing the tested common code and an owner configuration/brief:
- `research/adaptive-phat-data`: Phát owns splits, candidates, teacher cache and data manifest.
- `research/adaptive-thanh-evaluation`: Thanh owns frozen baselines, metrics, comparisons and aggregation.
- `research/adaptive-khuong-training-routing`: Khương owns student KD and expected-gain routing.

## Product behavior

1. Accept the existing F9 pairs format (queries/pages string maps, ordered pairs, top_k, optional units/base_scores) plus explicit doc_ids per page, query_groups and roles per query. Roles are train, development, calibration, test. No label-derived metadata is passed to router features.
2. Validate duplicate/missing IDs, finite scores and costs, model provenance and exact candidate-pair SHA-256. Require doc and query-family separation across roles; do not silently split overlapping documents. Preserve multi-positive and unknown-vs-negative distinction. Preparation may take separate document/group/role JSON maps. No implicit loading of project qrels.
3. Build deterministic train-only groups: top, stratified and sibling sampling; positives reserved, judged-negative status distinct from unknown. Teacher cache remains soft evidence. Reject document-label training in the first version rather than pretending every page is relevant; evaluation supports explicit units.
4. Provide actual encoder student fine-tuning using HF AutoModelForSequenceClassification, listwise KL plus optional verified-pair loss, seeded training, full checkpoint/tokenizer save/reload. Optional gold-only objective uses only judged support. A tiny local encoder test proves gradients/update/reload without model download. BGE is primary; no claim of completed Qwen/VLM fine-tuning.
5. Score BGE and Qwen text through the existing tested adapters where compatible. Provide multimodal scoring integration or strict import of official VLM results with page coverage, checkpoint revision, image hashes and timing; imported I actions are fully usable by routing. Do not label synthetic lexical scores as real model results. Record per-query costs honestly, distinguishing measured vs assumed.
6. Train a regularized expected-gain linear router from full S/T/I action outcomes on train only; select cost coefficient on development externally, never tune on test. Core routing supports S/T and S/T/I, consumes only fixed observable feature allowlist, persists feature normalization, source identity and action fingerprints. Return complete selected action ranking per query. No arbitrary mixed raw scores across actions.
7. Independently evaluate page or mapped-document ranking, chosen linear/exponential gains, all qrel positives in IDCG/recall denominator including those outside candidate pool, query-level outcomes and document-group bootstrap. Aggregate compatible results only (dataset/pairs/qrels hash, metric/gain/unit/role/model student identity); reject mismatched pools, missing queries, mixed synthetic/real, duplicate run IDs. Produce JSON, CSV and Markdown including coverage, quality, positive harm, action frequency and cost.
8. Compare against direct-T/direct-I costs that bypass student/router, and cascade-always baselines separately. Router cost is S+router+selected additional action; shared retrieval costs are represented once for every policy. Missing measured latency must not become zero. Replay is labeled replay, not live end-to-end latency.
9. CLI exposes preparation, training-group export, student training, action scoring/import, evaluate, router fit/apply, aggregate and demo. Three owner wrappers load owner configs and have standalone `--help` and no-download demos. Runbook describes exact dependency order, input/output files, deliverable checks, result transfer and one aggregate command. No placeholders that masquerade as implemented operations.

## Bounds and acceptance

No cloud jobs or private dataset uploads. Public branches contain only code/config/docs/synthetic fixtures and verification evidence. Models are explicitly selected with pinned revision or local checkpoint; CPU tests do not prove real-data quality. CRC is research follow-up: provide empirical positive-harm statistics and clearly state no conformal certificate is implemented; no fake guarantee. Full image model inference can be supplied through a validated external official scorer import; document this boundary concretely.

Tests must cover semantic metrics, mismatch rejection, grouping leakage, train/test guard, positive inclusion and unknown masks, actual gradient/checkpoint reload, router action choice and dependency fingerprint, and full demo→aggregate. Use existing CPU runtime when possible, avoid modifying existing environments. Each owner branch must pass clean-export/checkout smoke before publication. Fresh task and whole-branch code review before handoff. All logs/raw results in evidence; task root exactly README.md/evidence/superpowers with spec.md/plan.md only in superpowers.

## Builder discretion

### Contract rulings from builder review, 2026-11-28

- Routing records measured router milliseconds per query in a route artifact. Evaluation accepts that artifact as policy, validates its pair/action/router fingerprints, and charges the recorded cost. Cost penalties at decision time use train-derived mean action costs persisted in the router, never future realized heavy-action latency.
- Bootstrap clusters are deterministic connected components within each role: queries are connected when they share a query-family or any candidate document. This conservative grouping uses candidate identities, not relevance labels; report the resulting cluster count and flag a one-cluster interval as uninformative.
- Route artifacts contain selected action and ordered page/score records for each query, joined from immutable action caches. Sort descending score then original candidate position for ties; evaluation verifies the join.
- Local model identity hashes weights, model configuration and tokenizer files by relative filename and content. Retraining at the same path invalidates old router identity. Image hash maps survive import into action manifest.
- Aggregation defaults to a routing comparison with a fixed student identity. Explicit comparison=training permits different student identities only for direct-S reports on the identical evaluation protocol and query pool, so baseline versus KD/gold/pair training ablations remain possible without mixing router effects.
- Imported external scores require a pinned checkpoint commit/content digest and scoring_spec_sha256 identifying the frozen prompt, rendering, preprocessing and readout settings. This input-independent digest is part of stable action identity; raw score bytes and per-page image hashes remain separate provenance.

Root may settle internal module layout, deterministic defaults, CLI spellings and review/test orchestration consistent with these contracts. Start with K20 research recipe but tests/demo may use smaller explicit K. Fixed dataset choices, new GPU expenditure, hyperparameter searches and final scientific protocol remain future execution by the team, not silently performed now.
