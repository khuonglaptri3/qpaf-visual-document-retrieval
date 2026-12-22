"""Objective 3 — Shortlist Selection & OCR Reranking Ablation (Report §4.4, Tables 4.3–4.4).

Run offline:
    python experiments/obj3_rerank_ablation.py
"""
from __future__ import annotations

import json
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "obj3_rerank_ablation"


def _load(name: str) -> dict:
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))


def load_report_summary() -> dict:
    """Load verified Table 4.3 (ViDoRe V3 controlled ablation) and Table 4.4 (historical F7/F9)."""
    ab = _load("vidore_v3_controlled_ablation.json")
    vs_dev = _load("vidoseek_dev970_f7_f9.json")
    vs_test = _load("vidoseek_test172_heldout.json")
    vm_dev = _load("vimdoc_dev2000_f7_f9.json")
    vm_conf = _load("vimdoc_confirm8904_heldout.json")

    pooled = ab["pooled"]
    add_qwen = pooled["table_a"]["static"]["comparisons"]["static+qwen4b - static"]
    primary = ab["primary_confirmatory_test"]
    own_shortlist = pooled["table_c"]["comparisons"]["static+qwen4b - qpaf_sa+qwen4b"]

    return {
        "vidore_v3": {
            "queries": pooled["queries"],
            "clusters": pooled["clusters"],
            "shared_lambda": pooled["shared_lambda"],
            "shortlist_recall20_static": pooled["table_b"]["by_shortlist"]["static"]["fixed_static_prior"]["mean"]["recall20"],
            "shortlist_recall20_qpaf_sa": pooled["table_b"]["by_shortlist"]["qpaf_sa"]["fixed_static_prior"]["mean"]["recall20"],
            "add_qwen4b_ndcg10_delta": add_qwen["ndcg10"]["delta"],
            "add_qwen4b_ndcg10_ci95": add_qwen["ndcg10"]["ci95"],
            "add_qwen4b_hit1_delta": add_qwen["hit1"]["delta"],
            "add_qwen4b_hit1_ci95": add_qwen["hit1"]["ci95"],
            "replace_scores_ndcg10_delta": primary["ndcg10_comparison"]["delta"],
            "replace_scores_ndcg10_ci95": primary["ndcg10_comparison"]["ci95"],
            "replace_scores_hit1_delta": primary["hit1_comparison"]["delta"],
            "own_shortlist_static_minus_qpaf_ndcg10": own_shortlist["ndcg10"]["delta"],
            "own_shortlist_static_minus_qpaf_ci95": own_shortlist["ndcg10"]["ci95"],
        },
        "historical": {
            "vidoseek_dev970": {
                "static": vs_dev["f7"]["mean"]["static"],
                "static_qwen4b": vs_dev["f7"]["mean"]["f7_qwen4b"],
                "qpaf": vs_dev["f9"]["mean"]["baseline_qpaf"],
                "qpaf_qwen4b": vs_dev["f9"]["mean"]["f9_qpaf"],
            },
            "vidoseek_test172": {
                "static": vs_test["mean"]["static"]["ndcg10"],
                "static_qwen4b": vs_test["mean"]["f7_static_qwen4b"]["ndcg10"],
                "qpaf": vs_test["mean"]["qpaf"]["ndcg10"],
                "qpaf_qwen4b": vs_test["mean"]["f9_qpaf_qwen4b"]["ndcg10"],
            },
            "vimdoc_dev2000": {
                "static": vm_dev["f7"]["mean"]["static"],
                "static_qwen4b": vm_dev["f7"]["mean"]["f7_qwen4b"],
                "qpaf": vm_dev["f9"]["mean"]["baseline_qpaf"],
                "qpaf_qwen4b": vm_dev["f9"]["mean"]["f9_qpaf"],
            },
            "vimdoc_confirm8904": {
                "static": vm_conf["mean"]["static"]["ndcg10"],
                "static_qwen4b": vm_conf["mean"]["f7_static_qwen4b"]["ndcg10"],
                "qpaf": vm_conf["mean"]["qpaf"]["ndcg10"],
                "qpaf_qwen4b": vm_conf["mean"]["f9_qpaf_qwen4b"]["ndcg10"],
            },
        },
    }


def main() -> None:
    s = load_report_summary()
    t3 = s["vidore_v3"]
    print(f"# Objective 3 — ViDoRe V3 Controlled Ablation ({t3['queries']} queries, λ={t3['shared_lambda']}) (Table 4.3)\n")
    print(
        f"- Shortlist Recall@20: Static {t3['shortlist_recall20_static']*100:.2f}% -> "
        f"QPAF-SA {t3['shortlist_recall20_qpaf_sa']*100:.2f}%"
    )
    print(
        f"- Add Qwen4B after Static: nDCG@10 {t3['add_qwen4b_ndcg10_delta']:+.4f}, "
        f"Hit@1 {t3['add_qwen4b_hit1_delta']*100:+.2f} pp"
    )
    print(
        f"- Replace QPAF-SA scores with Static (same top-20): "
        f"nDCG@10 {t3['replace_scores_ndcg10_delta']:+.6f}, Hit@1 {t3['replace_scores_hit1_delta']*100:+.2f} pp"
    )
    print(
        f"- Own top-20 shortlist (Static - QPAF-SA): nDCG@10 {t3['own_shortlist_static_minus_qpaf_ndcg10']:+.6f}"
    )

    print("\n# Historical F7 / F9 nDCG@10 (Table 4.4)\n")
    print("| Evaluation set | Static | Static + Qwen4B | QPAF | QPAF + Qwen4B |")
    print("|---|---:|---:|---:|---:|")
    for label, key in [
        ("ViDoSeek dev (970)", "vidoseek_dev970"),
        ("ViDoSeek TEST-172", "vidoseek_test172"),
        ("ViMDoc dev (2,000)", "vimdoc_dev2000"),
        ("ViMDoc confirm (8,904)", "vimdoc_confirm8904"),
    ]:
        row = s["historical"][key]
        print(
            f"| {label} | {row['static']:.4f} | {row['static_qwen4b']:.4f} "
            f"| {row['qpaf']:.4f} | {row['qpaf_qwen4b']:.4f} |"
        )


if __name__ == "__main__":
    main()
