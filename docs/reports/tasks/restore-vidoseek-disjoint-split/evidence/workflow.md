# Workflow evidence

Started 2026-12-26. The user asked to put the archived script on `main` and confirmed local delivery. Work started from `646982b` in the managed worktree for this task.

[Specification](../superpowers/spec.md) · [Implementation plan](../superpowers/plan.md)

Read and applied Superpowers 7.1.0 from `C:/Users/lanph/.codex/plugins/cache/openai-curated-remote/superpowers/7.1.0/skills/`. The workflow uses `using-superpowers`, `writing-plans`, `executing-plans`, `using-git-worktrees`, `test-driven-development` and `verification-before-completion`. The direct user request authorized the restoration and local integration. The task uses the repository's requested task bundle layout.

Pre-flight found no interfaces between separate tasks. The clean baseline ran 42 tests and reported a missing declared demo extra, `pypdfium2`, in `test_uploads_validation_and_limits`. The next baseline run uses the declared dependency installed in an isolated local directory.

The worktree and task helpers ran using Superpowers `subagent-driven-development/scripts/sdd-workspace` and `executing-plans/scripts/task-start`. The implementation plan and spec were in place before the regression test or script was written.

## Verification

- Baseline after loading the declared demo dependency `pypdfium2 5.16.0` in an ignored directory passed all 42 existing tests. The existing HTTP error test emitted a resource warning.
- The focused test failed as expected for the missing module. After restoration it passed, including transitive PDF, family, normalized-text and positive-judgment links, stable assignment, and judgment partitioning.
- `python experiments/split_vidoseek.py --help` returned exit 0. The full suite returned exit 0 with 43 tests.
- Archived and restored source match byte for byte. Git blob `a3258601be3809d40dfb2c4a1cdbfbb9c558a40c`. SHA-256 `f9f8bea5d6efb056646799f5d559c1158ecdecf9ca67874c5db7ced219ee7359`.
- The archived manifest records 743 train queries over 189 PDFs, 171 validation queries over 43 PDFs, and 228 test queries over 58 PDFs.
- The historical run was not executed because archived inputs are absent from the local checkout. Verification exercised the restored implementation with synthetic inputs.

## Review

The Superpowers `executing-plans/scripts/task-done` helper ran the 43-test suite with exit 0. The `subagent-driven-development/scripts/review-package` helper prepared the diff. An independent reviewer followed the Superpowers 7.1.0 `requesting-code-review/code-reviewer.md` template.

The reviewer found that the fixture passed even when either PDF linkage was removed. The fixture now gives one query a judgment on a separate PDF and gives the cross-document judgment target its own query. Removing each of the four linkages separately in memory now causes the regression test to fail. The unchanged script passes the strengthened test and the 43-test suite. The quickstart uses the repository's virtual-environment Python and the repository tree lists the restored script. The historical raw data was outside the available review inputs.

The task bundle layout and local links resolve. Scope is limited to the restored code, the defense README entry, the regression test and this task bundle.

## Local integration

Used Superpowers 7.1.0 `finishing-a-development-branch` with the user's selected local integration. Local `main` fast-forwarded to `8aae1dd`. The checked-out script's SHA-256 and tracked Git blob still match the archived source. The CLI help returned exit 0 and all 43 tests passed in the actual main checkout. The exact task bundle layout and local links also passed verification. The task stays local for the user's review before any push.
