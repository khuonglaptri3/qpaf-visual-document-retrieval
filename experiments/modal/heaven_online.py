"""Warm online retrieval timing and the original HEAVEN TEST-172 Modal entry point (Report §4.7)."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from qpaf.metrics import L4_USD_PER_SECOND, estimate_gpu_cost_per_1k, evaluate_rankings

ARCHIVE_COMMIT = "008e0ddd207df701c34b493156b2abb0d3ad46f4"
ARCHIVE_WORKER = Path(
    "docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/modal_heaven_worker.py"
)

MODAL_SPEC = {
    "app_name": "heaven-vidoseek-test172-heaven",
    "gpu": "L4",
    "report_section": "§4.7, Table 4.7",
    "corpus_pages": 5385,
    "test_queries": 172,
    "l4_usd_per_s": L4_USD_PER_SECOND,
    "archive_reference": f"{ARCHIVE_COMMIT}:{ARCHIVE_WORKER.as_posix()}",
}


def summarize_online_timings(latencies_ms: Sequence[float]) -> dict[str, float]:
    """Summarize warm per-query latency and estimated L4 GPU cost per 1,000 queries."""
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


def benchmark_online(
    queries: Mapping[str, str],
    qrels: Mapping[str, Mapping[str, float]],
    retrieve: Callable[[str], Iterable[str]],
    *,
    warmup: int = 3,
    synchronize: Callable[[], None] | None = None,
) -> dict:
    """Time a preloaded retriever from query text through ranked pages, then evaluate quality."""
    if not queries or queries.keys() != qrels.keys() or warmup < 0:
        raise ValueError("Nonempty aligned queries and qrels and a nonnegative warmup are required")

    for query in list(queries.values())[:warmup]:
        list(retrieve(query))

    rankings, latencies_ms = {}, {}
    for qid, query in queries.items():
        if synchronize is not None:
            synchronize()
        started = time.perf_counter()
        ranked_pages = list(retrieve(query))
        if synchronize is not None:
            synchronize()
        latencies_ms[qid] = (time.perf_counter() - started) * 1000.0
        if len(set(ranked_pages)) != len(ranked_pages):
            raise ValueError(f"Duplicate ranked pages for query {qid!r}")
        rankings[qid] = ranked_pages

    metrics, _ = evaluate_rankings(rankings, qrels, ks=(1, 3, 20))
    return {
        "rankings": rankings,
        "metrics": metrics,
        "latencies_ms": latencies_ms,
        "timings": summarize_online_timings(list(latencies_ms.values())),
    }


def build_modal_app():
    """Construct the Modal App lazily so CPU-only environments can import this module."""
    import modal

    repo = Path(__file__).resolve().parents[2]
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install("numpy>=1.26", "torch>=2.5", "transformers>=4.48")
        .env({"PYTHONPATH": "/root/src:/root"})
        .add_local_dir(str(repo / "src"), remote_path="/root/src")
        .add_local_dir(str(repo / "experiments"), remote_path="/root/experiments")
    )
    app = modal.App(MODAL_SPEC["app_name"], image=image)

    @app.function(gpu=MODAL_SPEC["gpu"], timeout=1800)
    def summarize_remote_timings(latencies_ms: list[float]) -> dict[str, float]:
        return summarize_online_timings(latencies_ms)

    return app


def main(argv: Sequence[str] | None = None) -> None:
    """Launch the pinned HEAVEN C1b worker with its prepared inputs and Modal index volumes."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--archive-root", type=Path, required=True,
                        help=f"Clean Git checkout of {ARCHIVE_COMMIT}")
    parser.add_argument("--cache-dir", type=Path, required=True,
                        help="Directory containing cohort.json and heaven-queries.json")
    parser.add_argument("--policy-path", type=Path, help="Defaults to the archived benchmark policy")
    parser.add_argument("--ledger-path", type=Path, required=True, help="Escrow ledger to update")
    parser.add_argument("--out-path", type=Path, required=True, help="Write the online timing summary here")
    args = parser.parse_args(argv)

    root = args.archive_root.resolve()
    head = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
    )
    if head.returncode or head.stdout.strip() != ARCHIVE_COMMIT:
        parser.error(f"--archive-root must be a Git checkout of {ARCHIVE_COMMIT}")

    worker = root / ARCHIVE_WORKER
    dirty = subprocess.check_output(
        ["git", "-C", str(root), "status", "--porcelain", "--", ARCHIVE_WORKER.parent.as_posix(), "src/qpaf"],
        text=True,
    )
    if dirty:
        parser.error("--archive-root contains uncommitted changes to the archived worker or src/qpaf")

    cache = args.cache_dir.resolve()
    policy = args.policy_path.resolve() if args.policy_path else worker.with_name("benchmark-policy.json")
    for path in (worker, policy, cache / "cohort.json", cache / "heaven-queries.json"):
        if not path.is_file():
            parser.error(f"Required file missing at {path}")

    subprocess.run(
        [sys.executable, "-m", "modal", "run", str(worker), "--mode", "run-c1b",
         "--policy-path", str(policy), "--ledger-path", str(args.ledger_path.resolve()),
         "--cache-dir", str(cache), "--out-path", str(args.out_path.resolve())],
        cwd=root, check=True,
    )


if __name__ == "__main__":
    main()
