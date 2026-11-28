# Task 3 evaluation and expected-gain routing

The [task brief](task-3-brief.md), [specification](../superpowers/spec.md), and [plan](../superpowers/plan.md) define this implementation. The controller authorized the Task 3 APIs, their tests, and local verification starting from `2565654`. The controller owns CLI integration, full-repository baseline comparison, review, and publication.

The installed Superpowers 7.0.1 skills were read under `C:/Users/lanph/.codex/plugins/cache/openai-curated-remote/superpowers/7.0.1/skills/`. The startup check read `using-superpowers/SKILL.md`. Execution followed `test-driven-development/SKILL.md` and its `writing-good-tests.md` reference, `systematic-debugging/SKILL.md` for the separate-pool regression, and `verification-before-completion/SKILL.md` for final verification.

## Replay behavior

Evaluation reports per-query nDCG, recall, reciprocal rank, candidate recall, action, cost components, and timing provenance. Explicit empty judgments yield zero metrics. Missing judgments for an evaluated query raise an error. Document-unit rankings retain the highest-ranked page per unit before applying K. All relevant qrel units contribute to ideal ranking and recall.

The router fits standardized ridge regressions on train-query heavy-minus-student nDCG. Decision inputs comprise query length, candidate count, student score margin, retrieval-score availability and margin, top-choice disagreement, and two OCR length/availability features. Heavy-action utility charges the training mean latency times eta. The artifact stores train query, family and document identities so held-out data remains disjoint across separate pair files.

Route files embed the original fitted JSON text and bind the exact pair, model-cache and router bytes. Evaluation verifies the model decisions and full rankings against these snapshots. Router timing covers per-query feature computation and selection. All reported costs describe replay. Aggregation exposes raw quality, paired nDCG differences, empirical positive harm, student coverage, action frequency, mean cost, and model identities. Group bootstrap resamples connected components of candidate-document and family overlap. One-component evaluations have a null interval. The synthetic tests establish no population risk certificate or real-model performance result.

## Verification

The focused tests first failed with seven missing evaluation API errors and four missing routing API errors. [Captured RED replay](task-3-red.log) repeated these 11 failures against an isolated export of the baseline source using the original 11 test cases. The first focused GREEN run passed all 11. During self-review, a separate-pool fixture initially included extra image IDs. After aligning its image map to the candidate rows, the [isolation regression](task-3-isolation-red.log) showed the router accepted overlapping training identities. The final guard rejects those overlaps.

The [Task 1-3 suite log](task-3-green.log) records 53 passing tests in 18.074 seconds. The site-disabled focused runs passed 7 evaluation tests and 5 routing tests. Commands used the existing runtime with synthetic fixtures and offline model loading.

```powershell
$runtime = 'C:/Users/lanph/AppData/Local/codex-jev-cpu-runtime-20261120/Scripts/python.exe'
$env:PYTHONPATH = 'src'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
& $runtime -m unittest discover -s tests -p 'test_adaptive*.py' -v
& $runtime -S -m unittest discover -s tests -p 'test_adaptive_evaluation.py'
& $runtime -S -m unittest discover -s tests -p 'test_adaptive_routing.py'
```

## Independent review fixes

Superpowers 7.0.1 receiving-code-review, systematic-debugging, test-driven-development and verification-before-completion were applied to the [independent findings](task-3-review.md). The [review RED log](task-3-review-red.log) reproduces accepted document judgments in page mode and malformed report publication. The shared judgment validator now requires explicit units for ViMDoc and for known document-only judgments. An unseen page positive remains in the recall denominator. Received reports are validated for protocol, model and action metadata, query membership, metrics and replay costs before writing. Aggregate JSON is serialized ahead of table publication. The CSV and Markdown include the cluster count and the reason a single-cluster interval is uninformative.

From the worktree with the runtime defined above, `$env:PYTHONPATH='src;tests'` and `& $runtime -S -m unittest -v test_adaptive_evaluation test_adaptive_routing` produced [15 passing focused tests](task-3-review-green.log). Task 4 integration and the whole-repository comparison remain with the controller.
