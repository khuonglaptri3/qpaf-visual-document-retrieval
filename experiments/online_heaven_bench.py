"""Online Benchmark — HEAVEN vs Static+Qwen4B vs QPAF+Qwen4B on TEST-172 (Report §4.7, Table 4.7).

Run offline:
    python experiments/online_heaven_bench.py
"""
from __future__ import annotations

import json
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results" / "online_heaven"


def load_report_summary() -> dict:
    """Load verified Table 4.7 protocol-matched online retrieval results on ViDoSeek TEST-172."""
    raw = json.loads((RESULTS_DIR / "test172_heaven_comparison.json").read_text(encoding="utf-8"))
    systems = raw["systems"]

    def pack(sys_key: str) -> dict:
        entry = systems[sys_key]
        m = entry["mean"]
        t = entry["live_latency_ms"]
        return {
            "ndcg_at_10": float(m["ndcg@10"]),
            "recall_at_1": float(m["recall@1"]),
            "recall_at_3": float(m["recall@3"]),
            "recall_at_20": float(m["recall@20"]),
            "mean_ms": float(t["mean_ms"]),
            "p50_ms": float(t["p50_ms"]),
            "p95_ms": float(t["p95_ms"]),
        }

    return {
        "queries": raw["query_count"],
        "pages": raw["page_count"],
        "clusters": raw["cluster_count"],
        "systems": {
            "heaven_online": pack("heaven-online"),
            "static_qwen4b": pack("static-qwen4b-live"),
            "qpaf_qwen4b": pack("f9-live"),
        },
        "quality_contrasts": raw["quality_contrasts"],
        "latency_contrasts": raw["latency_contrasts"],
    }


def main() -> None:
    s = load_report_summary()
    print(f"# Online Retrieval Benchmark on ViDoSeek TEST-172 ({s['pages']} pages, {s['queries']} queries) (Table 4.7)\n")
    print("| System | nDCG@10 | Recall@1 | Recall@3 | Recall@20 | Mean warm L4 (ms/query) |")
    print("|---|---:|---:|---:|---:|---:|")
    for label, key in [
        ("HEAVEN online", "heaven_online"),
        ("Static + Qwen4B (λ = 0.8)", "static_qwen4b"),
        ("QPAF + Qwen4B (λ = 0.9)", "qpaf_qwen4b"),
    ]:
        r = s["systems"][key]
        print(
            f"| {label} | {r['ndcg_at_10']:.4f} | {r['recall_at_1']*100:.2f}% "
            f"| {r['recall_at_3']*100:.2f}% | {r['recall_at_20']*100:.2f}% | {r['mean_ms']:.2f} |"
        )


if __name__ == "__main__":
    main()
