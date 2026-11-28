# Task 1 independent review

Reviewer adaptive_data_review; commit 4df9b8e against 952e49a, generated diff task-1-review.diff.

Spec compliance: issues found. Quality: needs fixes. No critical/minor findings.

Important: data.py:105 rejects document-level labels only with a nonidentity units mapping. Focused read-only reproduction with demo qrels `{"q1":{"harbor-report":2}}` passed and produced four null relevance values. Reject known document IDs that are not page IDs while preserving genuine off-pool page judgments; regression required for omitted units.

Strengths: explicit group/document role isolation, complete finite score/cost coverage, byte-bound read_action, deterministic positive-reserving sampling and distinct zero/null.

Cross-task check: CLI export must validate and build from one consistent pair/teacher snapshot.

Root dispatched fix round 1 to original implementer; review remains open pending fix and scoped re-review.

Scoped re-review of 4df9b8e..a7d9ff2: ADDRESSED. data.py:121 identifies document-only IDs and data.py:39 rejects them; regression tests/test_adaptive_data.py:202 covers omitted units. Supplied evidence includes RED and 20 GREEN passes. No new breakage or out-of-scope observations. Final Task1 gate: spec compliant, quality approved. CLI snapshot check remains Task4 integration requirement.
