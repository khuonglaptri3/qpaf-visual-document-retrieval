# SDD ledger — plan: docs/reports/tasks/adaptive-reranker-team-kit-20261128/superpowers/plan.md

Canonical ledger retained in task evidence per owner instruction; skill scratch is only a generator staging area.

## Preflight
| Tasks | Interface / consistency | Finding and ruling |
|---|---|---|
| 1 | Validation/tests/sampling | Consistent; mapped-document training explicitly rejected. |
| 2 | Trainer/scorer/test | Consistent; local tiny model requires optional existing CPU runtime. |
| 3 | Evaluator/router/test | Add route timing and route ranking artifact per spec rulings. |
| 4 | CLI/docs/branches | Consistent; root handles publication after reviews. |
| 1→2 | Bundle/group/action schema | Full IDs and hashes mandatory; unknown null preserved. |
| 1→3 | Action costs and docs/groups | Connected candidate-document/query-family components define bootstrap. |
| 1→4 | Fixture/prepare/export | Fixture includes all four roles with disjoint docs. |
| 2→3 | Model provenance | Content fingerprint required for local checkpoints; image digests retained. |
| 2→4 | Train/score/import API | CLI uses actual functions; official external I import supported. |
| 3→4 | Reports/route/aggregate | Route artifact joins scores with original-order ties; explicit router_ms. |

Ruling: Use measured per-query router timing in route artifact and train-only mean action costs for cost-aware decisions — prevents future-cost leakage — replay cost remains only a replay estimate.
Ruling: Bootstrap connected components of shared candidate documents/query groups within role — conservative dependence control — one giant component may give uninformative intervals and must be labeled.
Ruling: Use content identity for local checkpoints and propagate image hashes — catches stale cache/model coupling — hashing adds local IO.

Builder review: kit_builder_check returned four actionable contract clarifications; incorporated in spec before implementation. No unresolved design blocker.
Baseline: 76 existing Jev tests passed, 2 skipped, 28.297s; baseline-jev.log.
Task 1: starting; BASE 001175ac0023a0f71b81428c3af3e90f0b724466.
Task 1: fix round 1/5 (implementation a7d9ff2 adds known-document-qrel rejection; review pending). Exact defect reproduced; focused RED and 20-test GREEN in task-1-report.md. No deferred minors.
Generated diff packages are retained locally in evidence but ignored by Git; commit ranges and review reports reproduce them and avoid recursively embedding review diffs into final review.

Task 1: fix round 1/5 (1 addressed, 0 open; commits 4df9b8e..a7d9ff2).
Task 1: complete (commits 952e49a..a7d9ff2, review clean).
Task 2: starting, BASE a7d9ff2658c7c0e71a3b158fc5fd545a9834b6b2; implementer adaptive_training, gpt-6.2-sol high. Existing focused Task1 tests20 and Jev contracts10 passed.

Ruling: Add explicit training comparison mode allowing distinct students only for direct-S reports, while default routing comparison retains fixed-student checks — otherwise the training proposal cannot compare base versus KD — cost if wrong is a stricter explicit mode the team may need to extend for future ablations. Recorded before Task3 implementation.
Task 2: implementation 67436dd, 33 focused offline tests passed (task-2-green.log), independent review adaptive_training_review pending. Stable scorer identity fields passed to next task: model_id,revision,synthetic,backend,readout,max_length,precision,prompt_sha256. Timing/raw/image map are input/run provenance, not stable model identity.
Continuation: user explicitly said Tiếp tục đi. Resumed same canonical ledger; Task1 remains complete, Task2 original implementer resumed rather than redispatched.

Task 2: review important external mutable scorer/config identity and adapter-backed full-checkpoint boundary; fix round1 started at67436dd. Minor test diagnostic capture noted. External scoring_spec_sha256 added to Task3/4 integration contracts.
Ruling: External imported scorer revision must be full checkpoint commit/content hash plus frozen scoring configuration digest — input hashes alone cannot detect cross-pool scorer drift — cost if wrong is one additional required metadata field/config file for each external scorer.

Task 2: fix round 1/5 (2 addressed, 0 open; commits67436dd..2565654).
Task 2: complete (commits a7d9ff2..2565654, review clean).
Task 3: starting BASE2565654; adaptive_routing, gpt-6.2-astra high, one sequential implementer. Task2 manifest identity refinement included verbatim in brief.

Task 3: implemented3fa4548; 53 adaptive tests pass, site-disabled evaluation7/routing5 pass. Self-review found/fixed held-out cross-bundle train identity leakage with RED/GREEN evidence. Independent task review adaptive_routing_review pending; no completion claim yet.

Task 3: fix round1 started3fa4548 for known document/page qrel mismatch and malformed/nonfinite aggregate report partial publication. Minor uncertainty presentation carried into same bounded fix; earlier raw model diagnostics retained. See task-3-review.md.

Legacy comparison: verify_legacy.py ran821 existing tests, errors49/skips7, exact same error ID set as baseline (zero new failures/errors),279.541s. JSON retains all error/skip names and reasons; command exit0 indicates baseline equality, not suite green. Newadaptive tests verified separately. No old source modified.

Task 3: fix round1/5 (2 Important and1 Minor addressed,0open; commits3fa4548..e6b37af).
Task 3: complete (commits2565654..e6b37af, review clean).
Task 4: starting BASEe6b37af, adaptive_cli, gpt-6.2-sol high. Root owns legacy comparison/publication/clean exports and final verification. No new source changes to old modules; no reason to repeat entire legacy suite for subsequent new CLI/docs only.

Task4 implementer hit service usage limit after staging completed code/docs and writing report. Observed logs:64 adaptive tests pass,31 affected Jev tests pass,3owner -S demos recorded; preliminary task layout/local-link validator89files/0errors. User explicitly requested continuation. Recovery implementer adaptive_cli_finish (gpt-6.1-sol high) assigned only final self-review/commit, preserving staged work and avoiding duplicated implementation; independent gate still pending.

Task4 recovery committed0b971bb, fresh8CLI pass. Independent gate functionally clean; fixround1 requires UTF16-BOM evidence transcode toUTF8 preserving content, metadata before/after hashes. Minor raw diagnostic noise retained and carried to final review. Current delivery validator90files/0errors with tracked links; root helper updates remain unstaged until final integration metadata commit.

Ruling: Preserve exact decoded historical console output when transcoding11 UTF16-BOM evidence files; scope -whitespace attributes to those exact receipts/logs following repository precedent — trimming would alter evidence — cost if wrong is disabling whitespace diagnostics for those historical captures only, never source/config/Markdown.

Task4: fixround1/5 (UTF8 requirement addressed,0Important open; commits0b971bb..652c74c). Reviewer independently verified all11 normalization hashes/content reconstruction.
Task4: complete for code/docs implementation gate (commits e6b37af..652c74c, review clean). Root finishing checklist remains OPEN: whole-branch review, final tests/portable hashes, owner branch receipts/clean exports/publication. Do not redispatch Task4 implementation after resumption; continue root finishing phase. Project task is not yet complete.

Whole-branch reviewc4f475b:4Important findings in final-review.md; one consolidated final fix wave starts atc4f475b. Fresh root64adaptive test run exit0 recorded final-checks.json/final-adaptive.log, but reproduced uncovered defects require new regressions and amended verification. No owner branches published yet. Accepted declined scope: no real-data/GPU/conformal claims; no repair to unchanged legacy dependency failures.

The pre-fix64-test capture has been archived as pre-final-fix-checks.json/pre-final-fix-adaptive.log before amended final verification. Those results apply toc4f475b, not the upcoming fixed code. Root has not overwritten historical test evidence.

Final fix wave b602254: all4Important fixed,68adaptive/zero skips,3owner -S demos + byte-identical I reimport. One scoped re-review approved all4; no residual Important/new breakage. Code review gates COMPLETE. Root finishing now active; DO NOT repeat implementation or review wave. Remaining: shared metadata/hash commit,3newowner refs,cleanexportsmoke,push+remoteSHA,final report/index/hash/preservation validation.

Finishing2026-11-29: shared checksum commit46f3ca1; created three owner branches with individual README/branch receipts. Clean export initially exposed an overstrict verification-helper assumption that eta0 must choose both S and I; valid all-I ranking is permitted, so helper now requires the image path and six policy reports. This is acceptance-helper correction b426850, no production change. Applied to owner branches before publication. Three clean exports then passed with site packages disabled;333 recorded hashes matched exact Git blobs. Atomic push of all3owner refs succeeded and remoteSHA was independently checked (publication.json).

Original checkout remainsHEAD1290111 with exactly its prior dirty status; old3Jev refs unchanged. No default merge, model/corpus download, real-data/GPU experiment or external team message. Source/config/script whitespace check passed; broad historical-capture diff still contains preserved CRLF/console whitespace outside source, intentionally disclosed rather than silently trimmed. Existing49legacy errors/7skips remain baseline limitations. All requested kit implementation, review and owner branch delivery work is complete; scientific runs remain the team's future work.
