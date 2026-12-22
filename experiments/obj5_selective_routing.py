"""Objective 5 — Selective Routing to Qwen4B & Top-KD Distillation (Report §4.6, Table 4.6).

Run offline:
    python experiments/obj5_selective_routing.py
"""
from __future__ import annotations

import json
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "obj5_selective_routing"
OBJ4_DIR = Path(__file__).resolve().parents[1] / "results" / "obj4_rerank_cost"


def _load(directory: Path, name: str) -> dict:
    return json.loads((directory / name).read_text(encoding="utf-8"))


def load_report_summary() -> dict:
    """Load verified Table 4.6 (EN->FR live routing), TEST-172 cascade, and §4.6.3 Top-KD replay."""
    live = _load(RESULTS_DIR, "vidore_en_fr_live_summary.json")
    offline = _load(RESULTS_DIR, "vidore_offline_router.json")
    topkd = _load(RESULTS_DIR, "topkd_dev_diagnostics.json")
    l4_eval = _load(OBJ4_DIR, "vidoseek_test172_l4_eval.json")
    l4_time = _load(OBJ4_DIR, "vidoseek_test172_l4_timings.json")

    cal_arms = offline["vidore_v3_dev_calibration"]["arms"]
    live_arms = live["live_arms"]
    contrasts = live["live_contrasts_tau_tol"]

    base_by_id = {row["run_id"]: row for row in topkd["base_routing"]}
    topkd_by_id = {row["run_id"]: row for row in topkd["topkd_routing"]}

    return {
        "en_fr_live": {
            "queries": live["total_locked_queries"],
            "static": {
                "threshold": cal_arms["static"]["tau_tol"]["tau"],
                "calls": live_arms["static_router_tol"]["called_queries"],
                "call_rate": live_arms["static_router_tol"]["call_rate"],
                "delta_ndcg10": contrasts["static_tol_vs_static_100"]["ndcg10"]["mean"],
                "delta_ndcg10_ci95": contrasts["static_tol_vs_static_100"]["ndcg10"]["ci95"],
                "delta_hit1": contrasts["static_tol_vs_static_100"]["hit1"]["mean"],
                "mean_ms": live_arms["static_router_tol"]["mean_ms"],
            },
            "qpaf_sa": {
                "threshold": cal_arms["qpaf_sa"]["tau_tol"]["tau"],
                "calls": live_arms["qpaf_sa_router_tol"]["called_queries"],
                "call_rate": live_arms["qpaf_sa_router_tol"]["call_rate"],
                "delta_ndcg10": contrasts["qpaf_sa_tol_vs_qpaf_sa_100"]["ndcg10"]["mean"],
                "delta_ndcg10_ci95": contrasts["qpaf_sa_tol_vs_qpaf_sa_100"]["ndcg10"]["ci95"],
                "delta_hit1": contrasts["qpaf_sa_tol_vs_qpaf_sa_100"]["hit1"]["mean"],
                "mean_ms": live_arms["qpaf_sa_router_tol"]["mean_ms"],
            },
            "latency_diff_ms": contrasts["latency_ms_qpaf_sa_tol_minus_static_tol"]["mean"],
            "latency_diff_ci95": contrasts["latency_ms_qpaf_sa_tol_minus_static_tol"]["ci95"],
        },
        "test172_cascade": {
            "qwen_calls": l4_time["qwen_route_count"],
            "ndcg_at_10": l4_eval["reports"]["cascade"]["mean"]["ndcg@10"],
            "mean_ms": l4_time["timings"]["cascade_replay"]["mean_ms"],
        },
        "topkd_dev": {
            "base_direct_ndcg": float(base_by_id["direct-S"]["ndcg"]),
            "base_routed_eta0_ndcg": float(base_by_id["routed-eta-0"]["ndcg"]),
            "topkd_direct_ndcg": float(topkd_by_id["top-kd"]["ndcg"]),
            "topkd_routed_eta0_ndcg": float(topkd_by_id["routed-eta-0"]["ndcg"]),
        },
    }


def main() -> None:
    s = load_report_summary()
    st = s["en_fr_live"]["static"]
    qp = s["en_fr_live"]["qpaf_sa"]
    print("# Objective 5 — Live EN->FR Routing Relative to All-Query Qwen4B (Table 4.6)\n")
    print("| Measure | Static fusion | QPAF-SA |")
    print("|---|---:|---:|")
    print(f"| Fixed threshold | {st['threshold']:.6f} | {qp['threshold']:.6f} |")
    print(
        f"| Qwen4B calls | {st['calls']}/610 ({st['call_rate']*100:.2f}%) "
        f"| {qp['calls']}/610 ({qp['call_rate']*100:.2f}%) |"
    )
    print(f"| Change in nDCG@10 | {st['delta_ndcg10']:+.4f} | {qp['delta_ndcg10']:+.4f} |")
    print(f"| Change in Hit@1 (pp) | {st['delta_hit1']*100:+.2f} | {qp['delta_hit1']*100:+.2f} |")
    print(f"| Mean warm latency (ms) | {st['mean_ms']:.2f} | {qp['mean_ms']:.2f} |")


if __name__ == "__main__":
    main()
