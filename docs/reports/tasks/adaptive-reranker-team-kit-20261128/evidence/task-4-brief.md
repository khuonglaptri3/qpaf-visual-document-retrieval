### Task 4: CLI, owner workflows, runbook and delivery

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
