# Restore the ViDoSeek disjoint split script

The archived ViDoSeek split generator is available in [experiments/split_vidoseek.py](../../../../experiments/split_vidoseek.py). The repository README links to it from [the Table 3.4 entry](../../../../README.md#2-report-to-code-map-quick-defense-reference). The historical test split records 228 queries from 58 PDFs.

The CLI help and all 43 offline tests passed. The split test uses synthetic inputs to verify document and query grouping. The original experiment requires the historical input files.

[Specification](superpowers/spec.md) · [Implementation plan](superpowers/plan.md) · [Workflow evidence](evidence/workflow.md)
