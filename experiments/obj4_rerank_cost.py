"""Objective 4 — Reranker Quality, Warm L4 Latency & Cost on TEST-172 (Report §4.5, Table 4.5).

Run offline:
    python experiments/obj4_rerank_cost.py
"""
from __future__ import annotations

import json
from pathlib import Path

from qpaf.metrics import L4_USD_PER_SECOND, estimate_gpu_cost_per_1k

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "obj4_rerank_cost"


def _load(name: str) -> dict:
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))


def load_report_summary() -> dict:
    """Load verified Table 4.5 quality, warm L4 timing, and estimated GPU cost per 1,000 queries."""
    ev = _load("vidoseek_test172_l4_eval.json")
    tm = _load("vidoseek_test172_l4_timings.json")
    paired = _load("bge_qwen_paired_counts.json")

    timing_map = {
        "gate": None,
        "gate_bge": tm["timings"]["bge"],
        "gate_rsi": tm["timings"]["rsi-2b"],
        "gate_qwen": tm["timings"]["qwen-4b"],
    }

    rows = {}
    for arm, t_info in timing_map.items():
        mean_ms = 0.0 if t_info is None else float(t_info["mean_ms"])
        p95_ms = 0.0 if t_info is None else float(t_info["p95_ms"])
        rows[arm] = {
            "ndcg_at_10": float(ev["reports"][arm]["mean"]["ndcg@10"]),
            "mrr_at_10": float(ev["reports"][arm]["mean"]["mrr@10"]),
            "mean_ms": mean_ms,
            "p95_ms": p95_ms,
            "cost_usd_per_1k": estimate_gpu_cost_per_1k(mean_ms, rate_usd_per_s=L4_USD_PER_SECOND),
        }

    return {
        "queries": ev["queries"],
        "document_groups": ev["document_groups"],
        "l4_usd_per_s": L4_USD_PER_SECOND,
        "test172_l4": rows,
        "bge_qwen_paired": paired["counts"],
    }


def main() -> None:
    s = load_report_summary()
    print(f"# Objective 4 — Retrieval Quality & Warm L4 Reranking Cost on TEST-172 (Table 4.5)\n")
    print("| Configuration | nDCG@10 | Mean (ms) | p95 (ms) | Est. GPU Cost (USD / 1k q) |")
    print("|---|---:|---:|---:|---:|")
    for label, key in [
        ("QPAF gate only", "gate"),
        ("Gate + BGE", "gate_bge"),
        ("Gate + RSI-Jev 2B", "gate_rsi"),
        ("Gate + Qwen4B", "gate_qwen"),
    ]:
        r = s["test172_l4"][key]
        mean_str = "—" if key == "gate" else f"{r['mean_ms']:.0f}"
        p95_str = "—" if key == "gate" else f"{r['p95_ms']:.0f}"
        print(f"| {label} | {r['ndcg_at_10']:.4f} | {mean_str} | {p95_str} | {r['cost_usd_per_1k']:.3f} |")


if __name__ == "__main__":
    main()
