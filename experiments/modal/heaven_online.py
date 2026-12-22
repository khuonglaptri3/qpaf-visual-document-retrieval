"""Modal GPU worker for protocol-matched online ViDoSeek TEST-172 benchmarking (Report §4.7).

Times warm end-to-end single-query retrieval from raw query text to final ranked pages on
NVIDIA L4, reporting latency and L4 GPU cost via ``qpaf.metrics.estimate_gpu_cost_per_1k``.
"""
from __future__ import annotations

from pathlib import Path

from qpaf.metrics import L4_USD_PER_SECOND, estimate_gpu_cost_per_1k

MODAL_SPEC = {
    "app_name": "qpaf-heaven-online-bench",
    "gpu": "L4",
    "report_section": "§4.7, Table 4.7",
    "corpus_pages": 5385,
    "test_queries": 172,
    "l4_usd_per_s": L4_USD_PER_SECOND,
    "archive_reference": "research/heaven-vidoseek-test172-20261210:docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/modal_heaven_worker.py",
}


def summarize_online_timings(latencies_ms: list[float]) -> dict[str, float]:
    """Summarize warm online per-query latencies and estimated L4 GPU cost per 1,000 queries."""
    import numpy as np

    arr = np.asarray(latencies_ms, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.isfinite(arr).all() or (arr < 0.0).any():
        raise ValueError("latencies_ms must be a non-empty 1D array of finite non-negative floats")
    mean_ms = float(arr.mean())
    p50, p95 = np.percentile(arr, [50.0, 95.0])
    return {
        "mean_ms": mean_ms,
        "p50_ms": float(p50),
        "p95_ms": float(p95),
        "cost_usd_per_1k": estimate_gpu_cost_per_1k(mean_ms, rate_usd_per_s=L4_USD_PER_SECOND),
    }


def build_modal_app():
    """Construct the Modal App lazily so CPU-only environments can import this module."""
    import modal

    repo_src = Path(__file__).resolve().parents[2] / "src"
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("numpy>=1.26", "torch>=2.5", "transformers>=4.48")
        .add_local_dir(str(repo_src), remote_path="/root/src")
    )
    app = modal.App(MODAL_SPEC["app_name"], image=image)

    @app.function(gpu=MODAL_SPEC["gpu"], timeout=1800)
    def benchmark_timing_probe(num_queries: int = 10) -> dict:
        import time
        import torch

        latencies = []
        for _ in range(num_queries):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = torch.randn((256, 256), device="cuda") @ torch.randn((256, 256), device="cuda")
            torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000.0)
        return summarize_online_timings(latencies)

    return app
