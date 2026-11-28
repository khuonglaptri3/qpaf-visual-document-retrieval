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
