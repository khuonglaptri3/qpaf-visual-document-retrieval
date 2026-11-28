# Task 1 data contracts and training groups

Recorded 2026-11-28. The controller delegated Task 1 under the approved implementation scope. Implementation followed the [task brief](task-1-brief.md), [specification](../superpowers/spec.md), and [plan](../superpowers/plan.md).

## Changes

- `src/qpaf/adaptive/{__init__,contracts,data}.py` validates F9 identity and candidate order, checks family and document isolation across roles, writes `pairs.json` atomically, and checks exact pair-file hashes plus complete action costs, scores, and image digests.
- `tests/test_adaptive_data.py` exercises preparation, provenance guards, positive reservation, size limits, deterministic sampling, train-only selection, and synthetic fixture coverage.
- Groups reserve all in-pool judged positives, keep explicit zero grades, and represent unjudged pages as JSON null. Size caps above the pool retain the full pool. A cap smaller than the positive count raises an error.
- Top sampling uses descending teacher scores. Stratified sampling draws reproducibly from three teacher-rank bands. Sibling sampling budgets the remaining slots in the K20 recipe, with teacher-ranked same-document pages, other high-ranked pages, and stratified backfill. Exported rows retain original pair order.

## Workflow and verification

Read `superpowers/7.0.1/skills/using-superpowers/SKILL.md`. Applied `test-driven-development/SKILL.md` and its `writing-good-tests.md` reference from that package before implementation. Applied `verification-before-completion/SKILL.md` before handoff. Wrote and ran tests first, implemented the missing APIs, and reran the tests after removing the temporary import assertion used for RED.

The commands ran with `PYTHONPATH=src` and the installed `codex-jev-cpu-runtime-20261120` Python.

| Command | Observed result | Evidence |
| --- | --- | --- |
| `python -m unittest discover -s tests -p test_adaptive_data.py -v` before implementation | Exit 1, 19 expected assertion failures because the APIs were absent | [RED](task-1-red.txt) |
| `python -m unittest discover -s tests -p test_adaptive_data.py -v` after implementation | Exit 0, 19 passed | [GREEN](task-1-green.txt) |
| `python -m unittest discover -s tests -p test_jev_contracts.py -v` | Exit 0, 10 passed | [Jev contracts](task-1-jev-contracts.txt) |

SHA-256 uses LF-normalized evidence text. RED evidence omits the absolute checkout prefix and PowerShell's stderr wrapper lines.

| Evidence | SHA-256 |
| --- | --- |
| `task-1-red.txt` | `9cb0f232241b4397c96785647fbbf3214a23d1e38c97b33728796668345b70d3` |
| `task-1-green.txt` | `6b78467b247fcc927443e363b092c5cf1e07eab304dd701ae43b0e92e9fa6660` |
| `task-1-jev-contracts.txt` | `da44d2bd99185187fa8412562786d6deb2bf7c6bbf92e5aa9002df6fed9b8fc6` |

## Self-review and integration

Checked the data and action schemas against the brief. The full-suite baseline and branch verification are controller-owned. Verification here used synthetic data and the local CPU runtime. The in-memory group builder preserves source metadata. File-based export must verify exact pair and teacher bytes before constructing groups. The group builder can sample only scored candidates, so a positive outside the candidate pool remains outside the training artifact.

## Round 1 review fix

Verified the review finding against `4df9b8e`. Without explicit `units`, a judgment on the demo document `harbor-report` produced four null page grades. The page-grade parser now rejects known document IDs that have no matching page ID. The existing pool-positive regression continues to cover an off-pool page judgment.

Applied Superpowers 7.0.1 `receiving-code-review`, `systematic-debugging`, `test-driven-development`, and `verification-before-completion`. Ran both commands with `PYTHONPATH=src` in the same local CPU runtime.

| Command | Observed result | Evidence |
| --- | --- | --- |
| `python -m unittest discover -s tests -p test_adaptive_data.py -k test_document_label_without_units_is_rejected_in_training -v` | Exit 1, expected `ValueError` was absent | [RED](task-1-review-red.txt) |
| `python -m unittest discover -s tests -p test_adaptive_data.py -v` | Exit 0, 20 passed | [GREEN](task-1-review-green.txt) |

SHA-256 for the LF-normalized review logs follows.

- `task-1-review-red.txt` `f92b9e700701dd0f51e96c4f5ff872cf2fb921f87f96d9021b700f372bfd5d65`
- `task-1-review-green.txt` `4119b158abfaffb0cf8df7763b1edfc372edb4a9e7d1915319561c2d8ec2b4a3`
