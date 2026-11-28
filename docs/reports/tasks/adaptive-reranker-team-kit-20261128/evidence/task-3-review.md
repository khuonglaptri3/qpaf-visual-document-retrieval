# Task 3 independent review

Reviewer adaptive_routing_review,2565654..3fa4548. Spec issues, quality needs fixes; no critical findings.

Important 1: evaluation.py:75/196 and routing.py:103 accept known document judgments in page mode. Focused ViMDoc reproduction with the correct page ranked first but missing unit map returned recall0. Require explicit unit mapping for known document judgments/datasets while preserving genuinely off-pool page judgments. Shared validation must cover evaluation and fit.

Important 2: evaluation.py:275/307 shallow report validation accepts nonfinite nDCG; CSV/Markdown were left on disk after JSON serialization rejected NaN. Validate required report/protocol/row fields and finite metrics/costs before any publication; prevalidate serialization.

Minor: CSV/Markdown omit cluster count and explicit one-cluster uninformative explanation, although JSON contains these. Raw test log retains earlier model progress/expected diagnostic.

Strengths: all-positive metric denominators, mapped-unit dedup before K, observable router features/train-mean costs, exact replay cache/ranking/tie verification, transitive family/document bootstrap groups, distinct direct/cascade costs.

Task4 CLI/full demo remains a cross-task check. Original implementer resumed for fix round1; reviewer reproduced only the two named defects and did not rerun the suite.

Scoped re-review3fa4548..e6b37af: both Important findings and one-cluster Minor ADDRESSED. Shared unit guard covers evaluation/fit and preserves unseen-page positives. Received report validation and JSON pre-serialization precede table writes. Regression tests cover malformed inputs leaving no outputs. Site-disabled15-test evidence reviewed. Spec PASS; quality APPROVED; no remaining findings.
