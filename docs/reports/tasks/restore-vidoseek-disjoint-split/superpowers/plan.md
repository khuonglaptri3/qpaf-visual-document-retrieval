# Restore ViDoSeek Disjoint Split Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Make the ViDoSeek disjoint-split implementation openable from local `main`.

**Architecture:** Restore the archived standalone CLI into the existing experiments directory. Add a README entry that links to the two functions used to explain the split.

**Tech Stack:** Git, Python 3.11+, NumPy and unittest.

**Spec:** [spec.md](spec.md)

## Global Constraints

Restore the archived source bytes and preserve the existing CLI and data requirements. Integrate into local `main` as authorized by the user.

## Review Focus

A source PDF, a positive-judgment PDF, a query family or identical normalized query text can connect multiple queries. The regression test checks that the full chain stays together, linked documents stay together, every query is assigned once, each assignment retains its judgments and the same seed reproduces the split after reversing the examples.

### Task 1: Restore and verify the archived split generator

**Files:** `experiments/split_vidoseek.py`, `tests/test_split_vidoseek.py`, `README.md` and this task bundle.

**Interfaces:** Keep `build_clean_split(items, qrels_all, *, seed=20261209, ratios=(0.65, 0.15, 0.20))` and `partition_qrels(qrels_all, splits)` as archived.

- [x] Add `test_connected_queries_stay_together_and_keep_their_judgments` with a fixture that links three source PDFs through family/text/positive judgments and leaves independent PDFs for all three splits.
- [x] Run `python -m unittest tests.test_split_vidoseek -v`. Expect failure because the module is absent.
- [x] Restore the archival source and link it from the README's report-to-code table. Provide the command to see the CLI inputs.
- [x] Run the focused test and `python experiments/split_vidoseek.py --help`. Expect exit 0. Compare the staged script's Git blob to the archived blob.
- [x] Run `python -m unittest discover -s tests -v` with `src` and the project root on `PYTHONPATH` and the declared demo extras available. Expect zero failures. Record the outcomes and commit.

## Integration

- [x] Review the change against the spec and confirm all links and required files.
- [x] Fast-forward local `main` and rerun the full suite in the main checkout. Verify the script blob and worktree status there.
