# Restore the ViDoSeek disjoint split script

The user asked to put the archived split script on local `main` so it can be opened from the defense checkout. The user confirmed that this task is local.

Restore the [archived script](https://github.com/khuonglaptri3/qpaf-visual-document-retrieval/blob/fee4f235c248114e381c023cbaa487d784dd154d/docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/split_vidoseek.py) as `experiments/split_vidoseek.py` with identical source bytes. Link it from the README's Table 3.4 entry. The existing CLI and data requirements apply, including NumPy, the ViDoSeek examples, the M2.8 judgments and the expected historical input hashes.

Verify that the script opens via `--help`, that connected queries stay together, and that each query receives exactly one split with its judgments attached. Run the offline suite and fast-forward local `main` after review. The archived manifest records 743 train, 171 validation and 228 test queries, with 58 PDFs in test. A test of grouping on synthetic inputs and inspection of the historical manifest are distinct from rerunning the historical experiment.
