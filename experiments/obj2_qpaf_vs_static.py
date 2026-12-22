"""Objective 2 — QPAF / QPAF-SA vs Static Fusion on ViDoRe 584 & ViMDoc (Report §4.3, Table 4.2).

Run offline:
    python experiments/obj2_qpaf_vs_static.py
"""
from __future__ import annotations

import json
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "obj2_qpaf_vs_static"


def _load(name: str) -> dict:
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))


def load_report_summary() -> dict:
    """Load verified Table 4.2 (584 ViDoRe queries) and §4.3.3 (ViMDoc 8,904 confirmation) results."""
    ms = _load("vidore584_multiseed_summary.json")
    vm = _load("vimdoc_confirmation_summary.json")

    def extract_track(track_key: str) -> dict:
        contrasts = ms["tracks"][track_key]["contrasts"]
        return {
            name: {
                "mean": contrasts[name]["ndcg10"]["pooled"]["mean"],
                "ci95": contrasts[name]["ndcg10"]["pooled"]["ci95"],
            }
            for name in ("qpaf_v1 - qarf_v1", "qpaf_sa - qarf_sa", "qpaf_sa - trained_static")
        }

    qpaf_sa_vm = vm["ndcg_at_10"]["methods"]["QPAF-SA-v2"]["mean_of_seeds"]
    qarf_sa_vm = vm["ndcg_at_10"]["methods"]["QARF-SA-v2"]["mean_of_seeds"]
    static_vm = vm["ndcg_at_10"]["baselines"]["train_fitted_static"]
    paired_static = vm["vs_co_strongest"]["train_fitted_static"]
    paired_qarf = vm["vs_qarf_sa"]

    return {
        "vidore584": {
            "queries": ms["total_locked_queries"],
            "separate_tuning": extract_track("tuned"),
            "shared_settings": extract_track("shared_recipe"),
        },
        "vimdoc_confirmation": {
            "queries": vm["confirmation_query_count"],
            "qpaf_sa": qpaf_sa_vm,
            "qarf_sa": qarf_sa_vm,
            "static": static_vm,
            "qpaf_sa_minus_static": paired_static["mean_delta"],
            "qpaf_sa_minus_static_ci95": paired_static["ci95"],
            "qpaf_sa_minus_qarf_sa": paired_qarf["mean_delta"],
            "qpaf_sa_minus_qarf_sa_ci95": paired_qarf["ci95"],
        },
    }


def main() -> None:
    s = load_report_summary()
    v = s["vidore584"]
    print("# Objective 2 — Mean nDCG@10 Differences on 584 ViDoRe Queries (Table 4.2)\n")
    print("| Contrast | Separate tuning (95% CI) | Shared settings (95% CI) |")
    print("|---|---:|---:|")
    labels = [
        ("qpaf_v1 - qarf_v1", "QPAF - QARF (pairwise)"),
        ("qpaf_sa - qarf_sa", "QPAF-SA - QARF-SA"),
        ("qpaf_sa - trained_static", "QPAF-SA - Static fusion"),
    ]
    for key, label in labels:
        t = v["separate_tuning"][key]
        sh = v["shared_settings"][key]
        print(
            f"| {label} | {t['mean']:+.4f} [{t['ci95'][0]:+.4f}, {t['ci95'][1]:+.4f}] "
            f"| {sh['mean']:+.4f} [{sh['ci95'][0]:+.4f}, {sh['ci95'][1]:+.4f}] |"
        )
    vm = s["vimdoc_confirmation"]
    print(f"\nViMDoc confirmation ({vm['queries']} queries):")
    print(
        f"  QPAF-SA={vm['qpaf_sa']:.6f}, Static={vm['static']:.6f}, QARF-SA={vm['qarf_sa']:.6f} "
        f"(QPAF-SA - Static = {vm['qpaf_sa_minus_static']:+.6f})"
    )


if __name__ == "__main__":
    main()
