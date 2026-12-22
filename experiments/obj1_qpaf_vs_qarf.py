"""Objective 1 — QPAF vs QARF on ViDoSeek (Report §4.2, Table 4.1).

Run offline:
    python experiments/obj1_qpaf_vs_qarf.py
"""
from __future__ import annotations

import json
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "obj1_qpaf_vs_qarf"


def _load(name: str) -> dict:
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))


def load_report_summary() -> dict:
    """Load verified Table 4.1 metrics and feature ablation results."""
    dev = _load("vidoseek_dev171_baselines.json")
    test = _load("vidoseek_test172_metrics.json")
    paired = _load("vidoseek_test172_paired.json")
    ablation = _load("vidoseek_feature_ablation.json")

    dev_by_method = {row["method"]: row for row in dev["deployable"]}
    test_dep = {row["method"]: row for row in test["deployable"]}
    qpaf_seeds = [row["ndcg_at_10"] for row in test["methods"] if row["method"].startswith("qpaf_")]
    qarf_seeds = [row["ndcg_at_10"] for row in test["methods"] if row["method"].startswith("qarf_")]

    qpaf_test_mean = sum(qpaf_seeds) / len(qpaf_seeds)
    qarf_test_mean = sum(qarf_seeds) / len(qarf_seeds)
    seed_deltas = [
        paired["contrasts"][f"qpaf_{s}-qarf_{s}"]["ndcg_at_10"]["mean_delta"]
        for s in ("20260820", "20260821", "20260822")
    ]

    return {
        "dev171": {
            "qpaf": dev["proposed_method"]["ndcg_at_10"],
            "qarf": dev_by_method["learned_qarf"]["ndcg_at_10"],
            "static": dev_by_method["train_fitted_static"]["ndcg_at_10"],
            "colqwen25": dev_by_method["colqwen25"]["ndcg_at_10"],
            "qpaf_recall1": dev["proposed_method"]["recall_at_1"],
            "qarf_recall1": dev_by_method["learned_qarf"]["recall_at_1"],
            "qpaf_minus_qarf": dev["paired_qpaf_vs_qarf"]["ndcg_at_10"]["mean_delta"],
            "qpaf_minus_qarf_ci95": dev["paired_qpaf_vs_qarf"]["ndcg_at_10"]["ci95"],
        },
        "test172": {
            "qpaf": qpaf_test_mean,
            "qarf": qarf_test_mean,
            "static": test_dep["train_fitted_static"]["ndcg_at_10"],
            "colqwen25": test_dep["colqwen25"]["ndcg_at_10"],
            "qpaf_minus_qarf": sum(seed_deltas) / len(seed_deltas),
            "qpaf_minus_static": qpaf_test_mean - test_dep["train_fitted_static"]["ndcg_at_10"],
        },
        "feature_ablation": ablation["ablation_comparisons"],
    }


def main() -> None:
    s = load_report_summary()
    print("# Objective 1 — Page-level nDCG@10 on ViDoSeek (Table 4.1)\n")
    print("| Method | Development (171 queries) | TEST-172 |")
    print("|---|---:|---:|")
    print(f"| Original QPAF | {s['dev171']['qpaf']:.4f} | {s['test172']['qpaf']:.4f} |")
    print(f"| Original QARF | {s['dev171']['qarf']:.4f} | {s['test172']['qarf']:.4f} |")
    print(f"| Trained static fusion | {s['dev171']['static']:.4f} | {s['test172']['static']:.4f} |")
    print(f"| ColQwen2.5 | {s['dev171']['colqwen25']:.4f} | {s['test172']['colqwen25']:.4f} |")
    print(f"\nTEST-172 paired QPAF - QARF (3-run mean): {s['test172']['qpaf_minus_qarf']:+.4f}")
    print(f"TEST-172 paired QPAF - Static:            {s['test172']['qpaf_minus_static']:+.4f}")


if __name__ == "__main__":
    main()
