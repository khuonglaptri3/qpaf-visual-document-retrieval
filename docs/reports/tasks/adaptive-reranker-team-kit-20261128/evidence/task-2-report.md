# Task 2 — Encoder training and action scoring

Implementation scope and interfaces follow [Task 2 brief](task-2-brief.md) and the [approved spec](../superpowers/spec.md). The managed worktree started at `a7d9ff2`. Task 2 used Superpowers 7.0.1 test-driven-development, its writing-good-tests reference, systematic-debugging for the observed failures, and verification-before-completion. Independent review is managed by the controller after this implementation commit.

## Behavior

- `training.train_encoder` validates train-only group metadata before loading a model. It runs seeded AdamW Torch updates using temperature-scaled listwise KL, an optional verified positive-versus-explicit-zero pair term, or judged-only cross-entropy with normalized positive grades. Gold mode records skipped groups without a judged positive. It publishes a new Hugging Face checkpoint directory containing the full model, tokenizer, and `training_manifest.json`. The manifest binds the groups bytes, pair bytes, teacher action and manifest, optional teacher cache hash, initialization identity, final checkpoint digest, and training settings and losses.
- `scoring.score_action` supports `encoder`, `bge`, and `qwen` for S/T. It uses the existing Jev batched pair input and readout. The adaptive loader requires complete trained weights and local-only loading for local checkpoints. Remote loading requires a full pinned repository commit SHA. Qwen scores are yes-minus-no logits from the final prompt token. Encoder and BGE scores are raw single classifier logits. Each measured cost covers per-query tokenization, forward, and score transfer. Model setup and retrieval are outside that cost.
- Local scorer identity uses `model_id=local-checkpoint` and `revision=<file content digest>`. Relative filenames, config, tokenizer, and selected weights contribute to the digest. The training log manifest is excluded. The score manifest also carries backend, readout, token cap, precision, and the Qwen prompt digest.
- `scoring.import_action` aligns external rows to frozen pair order, validates complete finite scores and per-query costs, records external model and revision and imported raw bytes, and preserves the full candidate image digest map for I. Imported timing retains the supplied measured or assumed classification.
- Optional dependencies are in `requirements/adaptive-models.txt`. The imported modules and file validation paths can run without the model runtime.

## Verification

The pre-existing CPU runtime used Python 3.13, Torch 2.8.0+cpu, and Transformers 5.17.0. Commands ran in the worktree under PowerShell with `PYTHONPATH=src`, `HF_HUB_OFFLINE=1`, and `TRANSFORMERS_OFFLINE=1`. No project labels, model downloads, or cloud runs were used.

```powershell
$runtime = 'C:/Users/lanph/AppData/Local/codex-jev-cpu-runtime-20261120/Scripts/python.exe'
$env:PYTHONPATH = 'src'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
& $runtime -m unittest discover -s tests -p 'test_adaptive*.py' -v
```

- [Initial RED](task-2-red.log) recorded 20 Task 1 passes and two expected failures to import the pending modules.
- The first implementation run updated and reloaded the BERT model. The KL assertion exposed a fixture arithmetic typo. Independent calculation for the teacher distribution from `softmax([0,0,2])` against the uniform student gives a temperature-scaled loss of 1.732158427, which matched the implementation.
- [Incomplete checkpoint RED](task-2-incomplete-checkpoint-red.log) reproduced Transformers initializing a missing classifier parameter and proceeding to score. The adaptive loader now checks the load report and rejects the checkpoint before writing scores. The expected load warning remains visible in this regression test.
- [Final GREEN](task-2-green.log) recorded 33 passes in 19.040 seconds. The BERT test checked changed classifier and embedding tensors, finite loss, complete reload, scoring agreement with direct logits, and a changed tokenizer config invalidating the identity. A tiny Qwen3 causal model matched a direct forward using the full reranker prompt and yes-minus-no logit readout.

The model tests use generated tiny checkpoints and synthetic pairs. Full pretrained model performance, CUDA latency, and an external VLM run remain for the study team. Full repository baseline comparison is tracked by the controller.

## Review fixes

- External imports require a 40-hex Git commit or 64-hex checkpoint content digest and a 64-hex `scoring_spec_sha256` in the raw object. The scoring spec identifies the external prompt, renderer, preprocessing, and readout. The manifest preserves the normalized digest separately from `raw_sha256` and image digests. Cache readers enforce the same pins for external manifests.
- Transformers 5.17.0 AutoFactory and model loaders inspect PEFT metadata and can redirect to a separate base or return an adapter loading report. The shared loader now rejects local adapter metadata and Hub adapter metadata at the selected commit, pins internal adapter lookups, and rejects loaded adapter state before training or scoring. Remote metadata and the adapter-loaded flag were exercised with test doubles. Real tiny BERT and Qwen3 tests exercise the full checkpoint path offline.
- Receiving-code-review, systematic-debugging, test-driven-development, and verification-before-completion were applied in Superpowers 7.0.1. [Review RED](task-2-review-red.log) reproduced missing guards and output fields. The external-only regressions then passed together. The above offline discovery command produced [review GREEN](task-2-review-green.log) with 41 passes in 12.871 seconds, including Task 1 contract regressions and the model tests.
