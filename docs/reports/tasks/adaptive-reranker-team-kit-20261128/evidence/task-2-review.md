# Task 2 independent review

Reviewer adaptive_training_review; a7d9ff2..67436dd. Spec issues; quality needs fixes.

Important 1: scoring.py:199 accepts mutable external revisions and has no cross-pool scoring configuration identity. Require pinned checkpoint identifier and scoring_spec_sha256 covering prompt/render/preprocessing/readout; Task3 identity and Task4 documentation must consume it.

Important 2: scoring.py:80 and training.py:219 allow Transformers automatic PEFT adapter loading. Adapter-backed models can introduce an external base and save only adapter weights. Reject adapter-backed loads before training/scoring in this full-checkpoint workflow. Reviewer inspected pinned runtime source; real PEFT fine-tuning is not part of scope.

Strengths: real classifier/embedding updates and checkpoint reload checked against direct forward; unknown support participates in KD but not verified-pair/gold loss; importer restores pair order and checks complete coverage; Qwen prompt/readout test compares direct forward.

Minor: expected missing-weight warning plus PowerShell stderr transport wrappers in raw test log obscure unexpected diagnostics; optional capture improvement. No critical findings.

Fix round1 dispatched to original implementer, base67436dd. Cross-task external identity requirements were added to canonical spec and Task3/4 briefs before implementation there.

Scoped re-review 67436dd..2565654: both Important findings ADDRESSED. External revision/scoring digest enforced at importer and cache reader; local/remote/loaded adapter guards added. Offline41-test evidence covers guards plus real full Bert/Qwen paths. Spec PASS, quality APPROVED. Task3 scoring digest and Task4 example remain cross-task checks. Raw PowerShell transport diagnostics retained as evidence, not hidden.
