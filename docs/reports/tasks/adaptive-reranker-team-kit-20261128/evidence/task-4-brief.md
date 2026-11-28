### Task 4: CLI, owner workflows, runbook and delivery

Controller delivery clarifications: implement code/config/tests and the common Vietnamese README; create all three owner handoff task bundles in this commit, each exactly README.md, evidence/, superpowers/{spec.md,plan.md}. Use task names adaptive-phat-handoff-20261128, adaptive-thanh-handoff-20261128, adaptive-khuong-handoff-20261128. Each links common spec/plan and has a concrete owner checklist, inputs/outputs and verification evidence of its demo. Root alone handles final whole-repository comparison, broad review, branch-specific active-owner config/branch receipt, clean-export smoke, hashes and publication. No other implementers concurrently.

External raw scores additionally require scoring_spec_sha256 (hash of frozen configuration file specifying prompt/render/preprocessing/readout), propagated by Task2 importer; external revision must be a pinned full checkpoint commit/content hash. Supply exact Get-FileHash command and retain that config file in handoff.

Demo must run with Python -S (site packages disabled), proving the data/evaluation/router path does not depend on the optional model runtime. Model training/inference commands may require optional runtime. Root clean-export smoke will run each owner wrapper under -S.

Owner configs must be used, not decorative: support wrapper --config PATH for demo protocol/output settings and validate required fields/unknown keys. Record consumed config plus role/k/gain/seed/ridge/eta in demo artifacts. Shared real commands can forward explicit CLI paths; README must say when config supplies demo defaults versus real command arguments. Default output uses a unique directory under task evidence/runs; explicit --out must be new. All text files UTF-8; prefer apply_patch for Vietnamese content to avoid PowerShell legacy encoding.

Use --comparison routing|training for aggregate per Task3. Export-train reads pair and teacher snapshots once, verifies exact hashes and uses these same decoded snapshots for training_groups, records exact teacher_cache_sha256. Train example matrix covers base vs gold vs KD vs KD+verified-pair, across top/stratified/sibling negatives; these are future runs, no invented results. Router feature input and actual selected page scores must pass through production APIs. Demo may create explicitly assumed synthetic caches; never claim demo trained a pretrained BGE/Qwen. README includes actual external I rows/cost_ms/images_sha256 format, model revision and rendering identity requirements. PowerShell is primary command syntax. Result handoff includes pairs/qrels/actions/route/report/config/checksums, excludes weights when unnecessary. Explain cherry-picking implementation commits and aggregating artifacts as distinct operations. Add common report link to docs/README.md only if not already present (root has added entry).

**Files:** Create src/qpaf/adaptive/{cli,owners}.py, scripts/run_adaptive_{phat,thanh,khuong}.py, scripts/adaptive_study.py, configs/adaptive/{phat,thanh,khuong}.json, tests/test_adaptive_cli.py; task README/evidence plus three owner task bundles.
**Consumes:** Tasks1–3 public APIs.
**Produces:** Runnable CLI subcommands prepare, export-train, train, score, import-action, evaluate, fit-router, route/evaluate, aggregate, demo. Owner wrapper defaults to its clearly synthetic demo; accepts --help and config-driven role paths. Full demo creates train/development/calibration/test synthetic groups, binds action caches, fits router on train and evaluates development, writes aggregate.

- [ ] Write CLI integration tests exercising actual subprocess demo→aggregate, bad artifact rejection and owner --help. Capture RED.
- [ ] Implement CLI/configs and Vietnamese runbook with exact commands, branch ownership, JSON contracts, ordering, transfer, result bundle checksum, aggregation command and completion checklist. Document external official VLM import path and CPU-tested vs real experiment boundaries.
- [ ] Run all adaptive tests and affected Jev tests, tiny encoder test, three owner demos and whole-repo baseline comparison. Capture complete failures/skips by name; fix introduced failures.
- [ ] Independent task review, whole-branch review; fix consequential issues with RED/GREEN evidence.
- [ ] Commit shared code/docs, create each owner branch with owner-specific README/spec/plan/evidence, verify clean export demos, publish only new branches and verify remote SHA. No force pushes or default-branch merges.
- [ ] Final artifact/link/hash validation and local handoff index; preserve all pre-existing uncommitted work.

## Execution decisions

User's explicit implementation request preserves approval of the presented approach; do not repeat a generic choice/approval gate. Use SDD sequential implementers and scoped reviews under root control. Native managed worktree at a86d isolates changes. Root integrates documentation and publication; implementation tasks write only their files. The research's CRC guarantee is deliberately not fabricated: empirical harm/coverage are implemented; certification requires a later explicitly specified calibration study.
