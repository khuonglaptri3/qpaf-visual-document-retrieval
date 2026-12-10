"""Local orchestration for Mục 5: policy prep, pilot gate, λ=0.8 replays, 4-sidecar sealing, and commit-gated scoring."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.util
import json
import math
import numbers
import os
from pathlib import Path
import re
from statistics import mean, median, quantiles
import subprocess
import sys
from typing import Any, Sequence


def _find_repo_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if (candidate / "src" / "qpaf").is_dir() and (
            candidate / "scripts" / "external_test172.py"
        ).is_file():
            return candidate
    raise FileNotFoundError(f"Could not locate repo root from {start}")


EVIDENCE_DIR = Path(__file__).resolve().parent
REPO_ROOT = _find_repo_root(EVIDENCE_DIR)
for _path in (str(EVIDENCE_DIR), str(REPO_ROOT / "src")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import numpy as np  # noqa: E402
from qpaf.jev.evaluation import _metrics  # noqa: E402
from qpaf.r7.sealed import open_sealed_qrels  # noqa: E402

import heaven_common as hc  # noqa: E402


SYSTEM_SPECS: dict[str, dict[str, Any]] = {
    "heaven-online": {
        "method": "heaven-online",
        "ranking_scope": "full_corpus",
        "has_live_latency": True,
        "timing_scope": "online_retrieval",
        "timing_label": "online_retrieval",
        "rankings_filename": "heaven-online-rankings.jsonl",
        "seal_filename": "heaven-online-seal.json",
        "score_filename": "heaven-online-score.json",
        "sidecar_filename": "heaven-online-sidecar.jsonl",
        "source_sidecar_system": "heaven-online",
        "lam": None,
    },
    "f9-live": {
        "method": "f9-live",
        "ranking_scope": "full_corpus",
        "has_live_latency": True,
        "timing_scope": "online_retrieval",
        "timing_label": "online_retrieval",
        "rankings_filename": "f9-live-rankings.jsonl",
        "seal_filename": "f9-live-seal.json",
        "score_filename": "f9-live-score.json",
        "sidecar_filename": "f9-live-sidecar.jsonl",
        "source_sidecar_system": "f9-live",
        "lam": 0.9,
    },
    "static-qwen4b-live": {
        "method": "static-qwen4b-live",
        "ranking_scope": "full_corpus",
        "has_live_latency": True,
        "timing_scope": "online_retrieval",
        "timing_label": "online_retrieval",
        "rankings_filename": "static-qwen4b-live-rankings.jsonl",
        "seal_filename": "static-qwen4b-live-seal.json",
        "score_filename": "static-qwen4b-live-score.json",
        "sidecar_filename": "static-qwen4b-live-sidecar.jsonl",
        "source_sidecar_system": "static-qwen4b-live",
        "lam": 0.8,
    },
    "heaven-batch": {
        "method": "heaven-batch",
        "ranking_scope": "full_corpus",
        "has_live_latency": False,
        "timing_scope": None,
        "timing_label": "Không áp dụng (replay)",
        "rankings_filename": "heaven-batch-rankings.jsonl",
        "seal_filename": "heaven-batch-seal.json",
        "score_filename": "heaven-batch-score.json",
        "sidecar_filename": "heaven-batch-sidecar.jsonl",
        "source_sidecar_system": "heaven-batch",
        "lam": None,
    },
    "f9-replay-lam08": {
        "method": "f9-replay-lam08",
        "ranking_scope": "full_corpus",
        "has_live_latency": False,
        "timing_scope": None,
        "timing_label": "Không áp dụng (replay)",
        "rankings_filename": "f9-replay-lam08-rankings.jsonl",
        "seal_filename": "f9-replay-lam08-seal.json",
        "score_filename": "f9-replay-lam08-score.json",
        "sidecar_filename": None,
        "source_sidecar_system": "f9-live",
        "lam": 0.8,
    },
    "static-qwen4b-replay-lam08": {
        "method": "static-qwen4b-replay-lam08",
        "ranking_scope": "full_corpus",
        "has_live_latency": False,
        "timing_scope": None,
        "timing_label": "Không áp dụng (replay)",
        "rankings_filename": "static-qwen4b-replay-lam08-rankings.jsonl",
        "seal_filename": "static-qwen4b-replay-lam08-seal.json",
        "score_filename": "static-qwen4b-replay-lam08-score.json",
        "sidecar_filename": None,
        "source_sidecar_system": "static-qwen4b-live",
        "lam": 0.8,
    },
}

LIVE_SYSTEMS: tuple[str, ...] = ("heaven-online", "f9-live", "static-qwen4b-live")
NON_LIVE_SYSTEMS: tuple[str, ...] = (
    "heaven-batch",
    "f9-replay-lam08",
    "static-qwen4b-replay-lam08",
)
SIDECAR_SYSTEMS: tuple[str, ...] = (
    "heaven-batch",
    "heaven-online",
    "f9-live",
    "static-qwen4b-live",
)

QUALITY_CONTRAST_SPECS: tuple[tuple[str, str, str], ...] = (
    ("f9_live_minus_heaven_online", "f9-live", "heaven-online"),
    ("static_qwen4b_live_minus_heaven_online", "static-qwen4b-live", "heaven-online"),
    ("f9_live_minus_static_qwen4b_live", "f9-live", "static-qwen4b-live"),
    (
        "f9_replay_lam08_minus_static_qwen4b_replay_lam08",
        "f9-replay-lam08",
        "static-qwen4b-replay-lam08",
    ),
    ("heaven_online_minus_heaven_batch", "heaven-online", "heaven-batch"),
)

LATENCY_CONTRAST_SPECS: tuple[tuple[str, str, str, str], ...] = (
    (
        "f9_live_minus_static_qwen4b_live",
        "f9-live",
        "static-qwen4b-live",
        "within_container_abba_86_86",
    ),
    (
        "f9_live_minus_heaven_online",
        "f9-live",
        "heaven-online",
        "cross_container_query_paired_same_sku_l4",
    ),
    (
        "static_qwen4b_live_minus_heaven_online",
        "static-qwen4b-live",
        "heaven-online",
        "cross_container_query_paired_same_sku_l4",
    ),
)

CANDIDATE_POOL_SPECS: tuple[tuple[str, str, str], ...] = (
    ("heaven_online_stage1_top200", "heaven-online", "stage1_top200_page_ids"),
    ("heaven_online_stage2_top50", "heaven-online", "stage2_top50_page_ids"),
    ("heaven_batch_stage1_top200", "heaven-batch", "stage1_top200_page_ids"),
    ("heaven_batch_stage2_top50", "heaven-batch", "stage2_top50_page_ids"),
    ("f9_m28_pool", "f9-live", "candidate_pool_page_ids"),
    ("static_m28_pool", "static-qwen4b-live", "candidate_pool_page_ids"),
    ("f9_stage1_top20", "f9-live", "stage1_top20_ids"),
    ("static_stage1_top20", "static-qwen4b-live", "stage1_top20_ids"),
)

QUALITY_METRICS: tuple[str, ...] = ("ndcg@10", "recall@1", "recall@3", "recall@20")
PARITY_TOL: float = 1e-12


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    target = Path(path)
    if not target.is_file():
        raise ValueError(f"Missing required file for SHA-256 check: {target}")
    digest = hashlib.sha256()
    with target.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_sha256(path: Path, expected_sha: str, label: str) -> str:
    actual = _sha256_file(path)
    exp = expected_sha.strip().lower()
    if actual != exp:
        raise ValueError(f"SHA-256 mismatch for {label} ({path.name}): expected {exp}, got {actual}")
    return actual


def _write_json_new(path: Path, payload: Any) -> bytes:
    target = Path(path)
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = (
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")
    with target.open("xb") as handle:
        handle.write(raw)
    return raw


def _write_jsonl_lf(path: Path, rows: Sequence[dict[str, Any]]) -> bytes:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = "".join(
        json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows
    ).encode("utf-8")
    target.write_bytes(raw)
    return raw


def _load_jsonl(path: Path, label: str) -> list[dict[str, Any]]:
    target = Path(path)
    if not target.is_file():
        raise ValueError(f"Missing {label} JSONL file: {target}")
    lines = target.read_bytes().decode("utf-8-sig").splitlines()
    rows: list[dict[str, Any]] = []
    for idx, line in enumerate(lines):
        if not line.strip():
            continue
        item = json.loads(line)
        if not isinstance(item, dict):
            raise ValueError(f"{label} line {idx + 1} must be a JSON object")
        rows.append(item)
    return rows


def _require_finite_nonnegative(value: Any, name: str) -> float:
    if isinstance(value, bool) or type(value).__name__ == "bool_" or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return out


def _validate_unique_page_list(pages: Any, name: str) -> list[str]:
    if not isinstance(pages, list):
        raise ValueError(f"{name} must be a list of page_ids")
    cleaned = [hc._require_nonempty_str(p, f"{name}[{idx}]") for idx, p in enumerate(pages)]
    if len(set(cleaned)) != len(cleaned):
        raise ValueError(f"{name} contains duplicate page IDs")
    return cleaned


def _compute_live_timing_stats(latencies: Sequence[float]) -> dict[str, float]:
    """Compute mean/p50/p95 matching `scripts/external_test172.py:summarize_timing` verbatim."""
    vals = [float(v) for v in latencies]
    if len(vals) < 2:
        raise ValueError("Live latency summary requires at least 2 query measurements")
    return {
        "mean_ms": float(mean(vals)),
        "p50_ms": float(median(vals)),
        "p95_ms": float(quantiles(vals, n=100, method="inclusive")[94]),
    }


def _minmax_1d(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()
    low = arr.min(axis=0)
    high = arr.max(axis=0)
    span = high - low
    return (arr - low) / np.where(span > 0.0, span, 1.0)


def _fuse_scores_top20(
    stage1_scores: Sequence[float],
    qwen_logits: Sequence[float],
    lam: float,
) -> np.ndarray:
    """Recompute `qpaf.lab.rerank.fuse_scores` (exact float64 parity whether torch is present or absent)."""
    lam_f = hc._require_finite_real(lam, "lam", allow_negative=False)
    if lam_f > 1.0:
        raise ValueError(f"lam must lie in [0.0, 1.0], got {lam_f}")
    fused = np.asarray(stage1_scores, dtype=np.float64)
    qwen = np.asarray(qwen_logits, dtype=np.float64)
    if fused.ndim != 1 or qwen.shape != fused.shape or fused.size == 0:
        raise ValueError("stage1_scores and qwen_logits must be non-empty 1D arrays of equal length")
    if not np.isfinite(fused).all() or not np.isfinite(qwen).all():
        raise ValueError("stage1_scores and qwen_logits must be finite")

    k_eff = min(20, len(fused))
    if importlib.util.find_spec("torch") is not None:
        from qpaf.lab.rerank import fuse_scores

        rerank_map = {idx: float(qwen[idx]) for idx in range(len(qwen))}
        return np.asarray(fuse_scores(fused, rerank_map, lam_f, k=k_eff), dtype=np.float64)

    top = np.argsort(-fused, kind="stable")[:k_eff]
    mixed = (1.0 - lam_f) * _minmax_1d(fused[top]) + lam_f * _minmax_1d(qwen[top])
    out = fused.copy()
    out[top] = 2.0 + mixed
    return out


def _score_labgate(
    raw_scores: np.ndarray,
    query_text: str,
    page_ids: Sequence[str],
    state_dict: dict[str, Any],
    *,
    anchor: Sequence[float] | None = None,
    query_length_cap: int = 64,
) -> np.ndarray:
    """Evaluate baseline `LabGate` (`granularity='page'`, `hidden=0`, float64) matching torch to <= 1e-15."""
    raw = np.asarray(raw_scores, dtype=np.float64)
    n = len(page_ids)
    if raw.shape != (n, 3) or n == 0 or not np.isfinite(raw).all():
        raise ValueError(f"raw_scores must be finite [{n}, 3], got {raw.shape}")
    if len(set(page_ids)) != n:
        raise ValueError("page_ids must be unique within a query")

    if importlib.util.find_spec("torch") is not None:
        import torch
        from qpaf.lab.model import LabGate
        from qpaf.m12.features import build_features

        anc = anchor if anchor is not None else state_dict["anchor"]
        gate = LabGate(anc, "page", 13, hidden=0, epsilon=1e-6)
        gate.load_state_dict({k: torch.as_tensor(v, dtype=torch.float64) for k, v in state_dict.items()})
        gate.eval()
        batch = build_features(
            torch.as_tensor(raw[None], dtype=torch.float64),
            [str(query_text)],
            [list(page_ids)],
            query_length_cap=query_length_cap,
        )
        with torch.no_grad():
            scores, _ = gate(batch.values, batch.scores, batch.mask)
        return scores[0].numpy().astype(np.float64, copy=False)

    norm = _minmax_1d(raw)
    reciprocal = np.empty((n, 3), dtype=np.float64)
    for ch in range(3):
        order = sorted(range(n), key=lambda i: (-float(raw[i, ch]), str(page_ids[i])))
        for rank_idx, pos in enumerate(order, start=1):
            reciprocal[pos, ch] = 1.0 / float(rank_idx)

    gaps = np.zeros(3, dtype=np.float64)
    if n > 1:
        sorted_norm = np.sort(norm, axis=0)
        gaps = sorted_norm[-1] - sorted_norm[-2]
    gaps_mat = np.broadcast_to(gaps[None, :], (n, 3))

    disagreements = np.stack(
        (
            np.abs(norm[:, 0] - norm[:, 1]),
            np.abs(norm[:, 0] - norm[:, 2]),
            np.abs(norm[:, 1] - norm[:, 2]),
        ),
        axis=1,
    )
    q_len = min(len(re.findall(r"\w+", str(query_text))), query_length_cap) / float(query_length_cap)
    len_col = np.full((n, 1), q_len, dtype=np.float64)
    features = np.concatenate((norm, reciprocal, gaps_mat, disagreements, len_col), axis=1)

    log_anchor = np.asarray(state_dict["log_anchor"], dtype=np.float64)
    weight = np.asarray(state_dict["delta.weight"], dtype=np.float64)
    bias = np.asarray(state_dict["delta.bias"], dtype=np.float64)
    logits = log_anchor[None, :] + (features @ weight.T) + bias[None, :]
    logits_shift = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits_shift)
    weights = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    return (weights * norm).sum(axis=1)


def _load_queries_map(path: Path) -> dict[str, str]:
    payload = json.loads(Path(path).read_bytes().decode("utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("queries"), dict):
        return {str(k): str(v) for k, v in payload["queries"].items()}
    if isinstance(payload, dict):
        return {str(k): str(v) for k, v in payload.items()}
    raise ValueError(f"Unsupported queries JSON schema in {path}")


def _default_paths(repo_root: Path) -> dict[str, Path]:
    bundle = (
        repo_root
        / "results"
        / "m2.8"
        / "RUN-QPAF-M2_8-EXPANSION-001-20261021T042029Z-A01"
        / "bundle"
    )
    ocr_out = (
        repo_root
        / "results"
        / "m2.6"
        / "RUN-QPAF-M2_6-FULL-OCR-001-20261019T135838Z-A01"
        / "output"
    )
    return {
        "script": repo_root / "scripts" / "external_test172.py",
        "bundle": bundle,
        "queries": bundle / "queries.json",
        "test_ids": bundle / "splits" / "test_ids.txt",
        "qrels": bundle / "qrels_test_sealed.json",
        "page_manifest": ocr_out / "page_hashes.csv",
        "resolved_pages": ocr_out / "resolved_pages.json",
        "test_predictions_gz": repo_root / "results" / "lab" / "vidoseek" / "heldout" / "test_predictions.csv.gz",
        "frozen_policy": (
            repo_root
            / "docs"
            / "reports"
            / "tasks"
            / "qpaf-controlled-ablation-20261209"
            / "evidence"
            / "frozen-policy.json"
        ),
    }


def verify_f9_gate_parity(
    raw_scores_parquet: Path,
    test_predictions_gz: Path,
    frozen_policy_json: Path,
    test_ids: Sequence[str],
    *,
    tol: float = PARITY_TOL,
    queries_json: Path | None = None,
    queries_by_id: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Verify `transfer.state_dicts.qpaf_sa` (`LabGate`) matches `test_predictions.csv.gz` <= `tol` without qrels."""
    import pyarrow.parquet as pq

    tol_f = hc._require_finite_real(tol, "tol", allow_negative=False)
    qids = hc._validate_unique_ids(list(test_ids), "test_ids")
    qid_set = set(qids)

    policy = json.loads(Path(frozen_policy_json).read_bytes().decode("utf-8"))
    transfer = policy.get("transfer", {})
    anchor_list = transfer.get("anchor")
    state_dict = transfer.get("state_dicts", {}).get("qpaf_sa")
    if not isinstance(anchor_list, list) or len(anchor_list) != 3 or not isinstance(state_dict, dict):
        raise ValueError(f"Missing transfer.anchor or transfer.state_dicts.qpaf_sa in {frozen_policy_json}")
    anchor = np.asarray(anchor_list, dtype=np.float64)

    if queries_by_id is not None:
        q_texts = {str(k): str(v) for k, v in queries_by_id.items()}
    else:
        q_path = queries_json or _default_paths(REPO_ROOT)["queries"]
        q_texts = _load_queries_map(q_path)

    for qid in qids:
        if qid not in q_texts or not q_texts[qid].strip():
            raise ValueError(f"Missing query text for {qid!r}")

    table = pq.read_table(
        Path(raw_scores_parquet),
        columns=["query_id", "page_id", "bm25_score", "dense_score", "visual_score"],
        filters=[("query_id", "in", qids)],
    )
    by_q: dict[str, list[tuple[str, float, float, float]]] = {qid: [] for qid in qids}
    col_q = table.column("query_id").to_pylist()
    col_p = table.column("page_id").to_pylist()
    col_b = table.column("bm25_score").to_pylist()
    col_d = table.column("dense_score").to_pylist()
    col_v = table.column("visual_score").to_pylist()
    for qid, pid, b_s, d_s, v_s in zip(col_q, col_p, col_b, col_d, col_v, strict=True):
        if qid in by_q:
            by_q[qid].append((str(pid), float(b_s), float(d_s), float(v_s)))

    pred_qpaf: dict[str, dict[str, float]] = {}
    pred_static: dict[str, dict[str, float]] = {}
    expected_pairs = 0
    for qid in qids:
        rows_q = sorted(by_q[qid], key=lambda item: item[0].encode("utf-8"))
        if not rows_q:
            raise ValueError(f"raw_scores.parquet contains zero rows for test query {qid!r}")
        pids = [item[0] for item in rows_q]
        if len(set(pids)) != len(pids):
            raise ValueError(f"Duplicate page_id for query {qid!r} in raw_scores.parquet")
        raw_mat = np.asarray([[item[1], item[2], item[3]] for item in rows_q], dtype=np.float64)
        sa_scores = _score_labgate(raw_mat, q_texts[qid], pids, state_dict, anchor=anchor)
        st_scores = _minmax_1d(raw_mat) @ anchor
        pred_qpaf[qid] = dict(zip(pids, sa_scores.tolist(), strict=True))
        pred_static[qid] = dict(zip(pids, st_scores.tolist(), strict=True))
        expected_pairs += len(pids)

    max_qpaf_diff = 0.0
    max_static_diff = 0.0
    seen_pairs = 0
    seen_keys: set[tuple[str, str]] = set()
    with gzip.open(Path(test_predictions_gz), "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            qid = row["query_id"]
            if qid not in qid_set:
                continue
            pid = row["page_id"]
            if pid not in pred_qpaf[qid]:
                raise ValueError(f"test_predictions.csv.gz contains unknown ({qid!r}, {pid!r})")
            pair = (qid, pid)
            if pair in seen_keys:
                raise ValueError(f"Duplicate ({qid!r}, {pid!r}) in test_predictions.csv.gz")
            seen_keys.add(pair)
            ref_qpaf = hc._require_finite_real(float(row["qpaf"]), f"qpaf[{pair!r}]")
            ref_static = hc._require_finite_real(float(row["static"]), f"static[{pair!r}]")
            max_qpaf_diff = max(max_qpaf_diff, abs(pred_qpaf[qid][pid] - ref_qpaf))
            max_static_diff = max(max_static_diff, abs(pred_static[qid][pid] - ref_static))
            seen_pairs += 1

    if seen_pairs != expected_pairs:
        raise ValueError(
            f"test_predictions.csv.gz coverage mismatch: seen {seen_pairs} pairs != expected {expected_pairs}"
        )

    max_diff = max(max_qpaf_diff, max_static_diff)
    if max_diff > tol_f:
        raise ValueError(
            f"F9 gate parity failed: max_abs_diff={max_diff:.3e} > tol={tol_f:.3e} "
            f"(qpaf={max_qpaf_diff:.3e}, static={max_static_diff:.3e})"
        )

    return {
        "qrels_read": False,
        "passed": True,
        "checked_queries": len(qids),
        "checked_rows": seen_pairs,
        "tol": tol_f,
        "qpaf_max_abs_diff": float(max_qpaf_diff),
        "static_max_abs_diff": float(max_static_diff),
        "max_abs_diff": float(max_diff),
        "anchor": [float(x) for x in anchor.tolist()],
    }


def extract_pilot_raw_scores_reference(
    raw_scores_parquet: Path,
    pilot_qids: Sequence[str],
    out_json: Path,
    *,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Extract SHA-verified M2.8 raw_scores rows for `pilot_qids` into portable JSON without reading qrels."""
    import pyarrow.parquet as pq

    qids = hc._validate_unique_ids(list(pilot_qids), "pilot_qids")
    exp_sha = (
        hc.FROZEN_INPUT_SHA256["raw_scores.parquet"]
        if expected_sha256 is None
        else expected_sha256
    )
    actual_sha = _verify_sha256(Path(raw_scores_parquet), exp_sha, "raw_scores.parquet")

    table = pq.read_table(
        Path(raw_scores_parquet),
        columns=["query_id", "page_id", "bm25_score", "dense_score", "visual_score"],
        filters=[("query_id", "in", qids)],
    )
    by_q: dict[str, dict[str, tuple[float, float, float]]] = {qid: {} for qid in qids}
    for qid, pid, b_s, d_s, v_s in zip(
        table.column("query_id").to_pylist(),
        table.column("page_id").to_pylist(),
        table.column("bm25_score").to_pylist(),
        table.column("dense_score").to_pylist(),
        table.column("visual_score").to_pylist(),
        strict=True,
    ):
        qid_s = str(qid)
        if qid_s not in by_q:
            continue
        pid_s = hc._require_nonempty_str(pid, f"raw_scores[{qid_s}].page_id")
        if pid_s in by_q[qid_s]:
            raise ValueError(
                f"Duplicate page_id {pid_s!r} for pilot query {qid_s!r} in raw_scores.parquet"
            )
        by_q[qid_s][pid_s] = (
            hc._require_finite_real(b_s, f"raw_scores[{qid_s}][{pid_s}].bm25_score"),
            hc._require_finite_real(d_s, f"raw_scores[{qid_s}][{pid_s}].dense_score"),
            hc._require_finite_real(v_s, f"raw_scores[{qid_s}][{pid_s}].visual_score"),
        )

    rows_by_qid: dict[str, list[list[Any]]] = {}
    total_rows = 0
    for qid in qids:
        q_map = by_q[qid]
        if not q_map:
            raise ValueError(f"raw_scores.parquet contains zero rows for pilot query {qid!r}")
        rows_sorted = [
            [pid, *q_map[pid]]
            for pid in sorted(q_map, key=lambda item: item.encode("utf-8"))
        ]
        rows_by_qid[qid] = rows_sorted
        total_rows += len(rows_sorted)

    payload = {
        "schema_version": "1.0",
        "qrels_read": False,
        "raw_scores_sha256": actual_sha,
        "pilot_qids": qids,
        "row_count": total_rows,
        "rows_by_qid": rows_by_qid,
    }
    hc._atomic_write_json(Path(out_json), payload)
    return payload


def _run_external_cli(script_path: Path, args: Sequence[str], label: str) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, str(script_path), *args]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise ValueError(
            f"external_test172.py {label} failed (rc={proc.returncode}): "
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )
    return proc


def prepare_policy(
    *,
    repo_root: Path,
    cache_dir: Path,
    out_policy: Path,
    script_path: Path | None = None,
) -> dict[str, Any]:
    """Run label-free `external_test172.py` prep, verify pinned inputs & F9 parity, and write `benchmark-policy.json`."""
    defaults = _default_paths(Path(repo_root))
    ext_script = Path(script_path) if script_path is not None else defaults["script"]
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)

    _verify_sha256(defaults["queries"], hc.FROZEN_INPUT_SHA256["queries.json"], "queries.json")
    _verify_sha256(defaults["test_ids"], hc.FROZEN_INPUT_SHA256["test_ids.txt"], "test_ids.txt")
    _verify_sha256(defaults["page_manifest"], hc.FROZEN_INPUT_SHA256["page_hashes.csv"], "page_hashes.csv")
    _verify_sha256(defaults["resolved_pages"], hc.FROZEN_INPUT_SHA256["resolved_pages.json"], "resolved_pages.json")
    raw_parquet = cache_root / "raw_scores.parquet"
    _verify_sha256(raw_parquet, hc.FROZEN_INPUT_SHA256["raw_scores.parquet"], "raw_scores.parquet")
    _verify_sha256(
        defaults["test_predictions_gz"],
        hc.FROZEN_INPUT_SHA256["test_predictions.csv.gz"],
        "test_predictions.csv.gz",
    )

    cohort_path = cache_root / "cohort.json"
    if not cohort_path.exists():
        _run_external_cli(
            ext_script,
            [
                "prepare",
                "--bundle",
                str(defaults["bundle"]),
                "--page-manifest",
                str(defaults["page_manifest"]),
                "--out",
                str(cohort_path),
            ],
            "prepare",
        )
    cohort_sha = _verify_sha256(cohort_path, hc.FROZEN_INPUT_SHA256["cohort.json"], "cohort.json")

    heaven_queries_path = cache_root / "heaven-queries.json"
    if not heaven_queries_path.exists():
        _run_external_cli(
            ext_script,
            [
                "export-upstream",
                "--cohort",
                str(cohort_path),
                "--format",
                "heaven",
                "--out",
                str(heaven_queries_path),
            ],
            "export-upstream",
        )
    heaven_queries_sha = _sha256_file(heaven_queries_path)

    cohort = json.loads(cohort_path.read_bytes().decode("utf-8"))
    queries: dict[str, str] = cohort["queries"]
    pages: list[dict[str, Any]] = cohort["pages"]
    query_ids = list(queries.keys())

    exported = json.loads(heaven_queries_path.read_bytes().decode("utf-8"))
    if [row.get("id") for row in exported] != query_ids or any(row.get("doc_ids") != [] for row in exported):
        raise ValueError("heaven-queries.json does not match cohort.json query order or empty doc_ids")

    page_mapping = hc.verify_5385_page_mapping(pages)
    if not page_mapping["passed"]:
        raise ValueError(f"5,385-page mapping check failed: {page_mapping}")
    pilot_docs = hc.select_pilot_documents(pages)
    pilot_query_ids = query_ids[:10]
    pilot_queries = [{"query_id": qid, "query": queries[qid]} for qid in pilot_query_ids]

    abba_schedule = hc.build_abba_schedule(len(query_ids), seed=hc.ABBA_SEED)
    abba_balance = hc.verify_abba_balance(abba_schedule)
    if not abba_balance["balanced"]:
        raise ValueError(f"AB/BA schedule not balanced: {abba_balance}")

    f9_parity = verify_f9_gate_parity(
        raw_parquet,
        defaults["test_predictions_gz"],
        defaults["frozen_policy"],
        query_ids,
        tol=PARITY_TOL,
        queries_by_id=queries,
    )

    policy = {
        "schema_version": "1.0",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
        "qrels_read": False,
        "dataset": "vidoseek",
        "split": "TEST-172",
        "query_count": len(query_ids),
        "page_count": len(pages),
        "heaven_commit": hc.HEAVEN_COMMIT,
        "pinned_hf_revisions": dict(hc.PINNED_HF_REVISIONS),
        "qwen_prompt_sha256": hc.QWEN_PROMPT_SHA256,
        "qwen_max_length": 1024,
        "frozen_inputs_sha256": {
            "cohort.json": cohort_sha,
            "heaven-queries.json": heaven_queries_sha,
            "queries.json": hc.FROZEN_INPUT_SHA256["queries.json"],
            "test_ids.txt": hc.FROZEN_INPUT_SHA256["test_ids.txt"],
            "page_hashes.csv": hc.FROZEN_INPUT_SHA256["page_hashes.csv"],
            "resolved_pages.json": hc.FROZEN_INPUT_SHA256["resolved_pages.json"],
            "raw_scores.parquet": hc.FROZEN_INPUT_SHA256["raw_scores.parquet"],
            "test_predictions.csv.gz": hc.FROZEN_INPUT_SHA256["test_predictions.csv.gz"],
            "phase1_frozen_policy": _sha256_file(defaults["frozen_policy"]),
        },
        "page_mapping_check": page_mapping,
        "pilot": {
            "documents": pilot_docs,
            "query_ids": pilot_query_ids,
            "queries": pilot_queries,
        },
        "abba_seed": hc.ABBA_SEED,
        "abba_schedule": abba_schedule,
        "abba_balance": abba_balance,
        "f9_gate_parity": f9_parity,
        "static_anchor": list(hc.STATIC_ANCHOR),
        "f9_lambda": hc.F9_LAMBDA,
        "static_lambda": hc.STATIC_LAMBDA,
        "common_replay_lambda": 0.8,
        "bootstrap_seed": hc.BOOTSTRAP_SEED,
        "bootstrap_draws": hc.BOOTSTRAP_DRAWS,
        "cap_usd": hc.CAP_USD,
        "rate_usd_per_s": hc.L4_RATE_USD_PER_S,
        "overhead_buffer_seconds": hc.OVERHEAD_BUFFER_SECONDS,
        "systems": SYSTEM_SPECS,
    }
    hc._atomic_write_json(Path(out_policy), policy)
    return policy


def build_pilot_report(
    pilot_heaven_path: Path,
    pilot_f9_path: Path,
    ledger_path: Path,
    out_path: Path,
    *,
    cap_usd: float = hc.CAP_USD,
    safety_multiplier: float = 1.6,
) -> dict[str, Any]:
    """Validate all 4 mandatory L4 Pilot Check gates + full-run escrow forecast into `pilot-report.json`."""
    p_heaven = json.loads(Path(pilot_heaven_path).read_bytes().decode("utf-8"))
    p_f9 = json.loads(Path(pilot_f9_path).read_bytes().decode("utf-8"))
    if p_heaven.get("qrels_read") is True or p_f9.get("qrels_read") is True:
        raise ValueError("Pilot receipts must certify qrels_read == False")

    ledger_raw = json.loads(Path(ledger_path).read_bytes().decode("utf-8"))
    ledger = hc.summarize_ledger(ledger_raw)

    h_metrics_src = p_heaven.get("pilot_metrics", p_heaven)
    f9_metrics_src = p_f9.get("pilot_metrics", p_f9)
    pilot_metrics: dict[str, Any] = {}
    for key in (
        "dla_pages_per_s",
        "assemble_pages_per_s",
        "vspage_dse_pages_per_s",
        "vspage_chunk_ratio",
        "dse_pages_per_s",
        "colqwen_pages_per_s",
        "batch_c1a_seconds_est",
        "heaven_online_ms_per_query",
    ):
        pilot_metrics[key] = h_metrics_src[key]
    pilot_metrics["f9_static_both_arms_ms_per_query"] = f9_metrics_src["f9_static_both_arms_ms_per_query"]
    for opt_key in (
        "index_overhead_seconds",
        "online_load_seconds",
        "warm_cuda_load_seconds",
        "hf_nvme_staging_seconds",
    ):
        if opt_key in h_metrics_src:
            pilot_metrics[opt_key] = h_metrics_src[opt_key]
        elif opt_key in f9_metrics_src:
            pilot_metrics[opt_key] = f9_metrics_src[opt_key]
    heaven_online_load = h_metrics_src.get("online_load_seconds", p_heaven.get("online_load_seconds"))
    f9_online_load = f9_metrics_src.get("online_load_seconds", p_f9.get("online_load_seconds"))
    if heaven_online_load is not None:
        pilot_metrics["heaven_online_load_seconds"] = heaven_online_load
    if f9_online_load is not None:
        pilot_metrics["f9_online_load_seconds"] = f9_online_load

    # Gate 1: 5,385/5,385 page mapping.
    pm = p_heaven.get("page_mapping", {})
    gate1_ok = (
        pm.get("passed") is True
        and pm.get("page_count") == hc.PAGE_COUNT
        and pm.get("collisions") == 0
        and pm.get("roundtrip_errors") == 0
        and pm.get("missing_images") == 0
        and pm.get("extra_images") == 0
    )

    # Gate 2: HEAVEN pilot (naive_concat shim, online vs batch <= 1e-4, 10/10 top-20, VRAM < 20 GB).
    nc = p_heaven.get("naive_concat", {})
    nc_verified = nc.get("verified", p_heaven.get("naive_concat_verified"))
    nc_name_errors = nc.get("name_errors", p_heaven.get("naive_concat_name_errors"))
    nc_invocations = hc._require_non_bool_int(
        nc.get("invocations", p_heaven.get("naive_concat_invocations", 1)),
        "naive_concat.invocations",
        minimum=0,
    )
    ovb = p_heaven.get("online_vs_batch", p_heaven)
    h_diff = hc._require_finite_real(ovb.get("max_abs_top20_score_diff"), "max_abs_top20_score_diff", allow_negative=False)
    h_exact = hc._require_non_bool_int(ovb.get("top20_exact_matches"), "top20_exact_matches", minimum=0)
    h_qcount = hc._require_non_bool_int(ovb.get("query_count", 10), "query_count", minimum=1)
    probe_vram = hc._require_finite_real(
        p_heaven.get("batch_probe_172x256", {}).get("peak_vram_gb"),
        "batch_probe_172x256.peak_vram_gb",
        allow_negative=False,
    )
    h_vram = hc._require_finite_real(p_heaven.get("peak_vram_gb"), "heaven.peak_vram_gb", allow_negative=False)
    gate2_ok = (
        nc_verified is True
        and nc_name_errors == 0
        and int(nc_invocations) >= 1
        and h_diff <= 1e-4
        and h_exact == h_qcount
        and probe_vram < 20.0
        and h_vram < 20.0
    )

    # Gate 3: F9 / static online pilot (M2.8 candidate & top-20 parity, VRAM < 21 GB).
    bm25_diff = hc._require_finite_real(p_f9.get("bm25_max_abs_diff"), "bm25_max_abs_diff", allow_negative=False)
    dense_diff = hc._require_finite_real(p_f9.get("dense_max_abs_diff"), "dense_max_abs_diff", allow_negative=False)
    jacc_min = hc._require_finite_real(p_f9.get("candidate_jaccard_min"), "candidate_jaccard_min", allow_negative=False)
    st_ov = hc._require_finite_real(p_f9.get("static_top20_overlap_min"), "static_top20_overlap_min", allow_negative=False)
    qp_ov = hc._require_finite_real(p_f9.get("qpaf_top20_overlap_min"), "qpaf_top20_overlap_min", allow_negative=False)
    f9_vram = hc._require_finite_real(p_f9.get("peak_vram_gb"), "f9.peak_vram_gb", allow_negative=False)
    gate3_ok = (
        bm25_diff <= 1e-12
        and dense_diff <= 1e-4
        and jacc_min >= 0.98
        and st_ov >= 0.95
        and qp_ov >= 0.95
        and f9_vram < 21.0
    )

    # Gate 4: Escrow forecast across B1..B4, C1a, C1b, C2 within $3.50 cap.
    forecast = hc.forecast_full_run_escrow(
        pilot_metrics,
        ledger_reconciled_usd=ledger["worst_case_committed_usd"],
        cap_usd=cap_usd,
        safety_multiplier=safety_multiplier,
        heaven_online_load_seconds=heaven_online_load,
        f9_online_load_seconds=f9_online_load,
    )
    gate4_ok = bool(forecast["within_cap"])

    overall_passed = bool(gate1_ok and gate2_ok and gate3_ok and gate4_ok)
    report = {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
        "qrels_read": False,
        "overall_passed": overall_passed,
        "overall_status": "READY" if overall_passed else "BLOCKED",
        "gates": {
            "1_page_mapping": {"passed": gate1_ok, "details": pm},
            "2_heaven_pilot": {
                "passed": gate2_ok,
                "naive_concat_verified": nc_verified,
                "naive_concat_name_errors": nc_name_errors,
                "naive_concat_invocations": int(nc_invocations),
                "max_abs_top20_score_diff": h_diff,
                "top20_exact_matches": h_exact,
                "query_count": h_qcount,
                "batch_probe_peak_vram_gb": probe_vram,
                "peak_vram_gb": h_vram,
            },
            "3_f9_pilot": {
                "passed": gate3_ok,
                "bm25_max_abs_diff": bm25_diff,
                "dense_max_abs_diff": dense_diff,
                "candidate_jaccard_min": jacc_min,
                "static_top20_overlap_min": st_ov,
                "qpaf_top20_overlap_min": qp_ov,
                "peak_vram_gb": f9_vram,
                "locked_colqwen_precision": p_f9.get("locked_colqwen_precision", "bfloat16"),
            },
            "4_escrow_forecast": {
                "passed": gate4_ok,
                "within_cap": forecast["within_cap"],
                "projected_total_escrow_usd": forecast["projected_total_escrow_usd"],
                "cap_usd": forecast["cap_usd"],
            },
        },
        "pilot_metrics": pilot_metrics,
        "forecast": forecast,
        "ledger_summary": {
            "reconciled_usd": ledger["reconciled_usd"],
            "active_reserved_usd": ledger["active_reserved_usd"],
            "worst_case_committed_usd": ledger["worst_case_committed_usd"],
            "remaining_usd": ledger["remaining_usd"],
            "active_jobs": ledger["active_jobs"],
            "completed_jobs": ledger["completed_jobs"],
            "timeout_or_cancelled_jobs": ledger["timeout_or_cancelled_jobs"],
        },
        "receipts_sha256": {
            "pilot_heaven": _sha256_file(pilot_heaven_path),
            "pilot_f9": _sha256_file(pilot_f9_path),
            "budget_ledger": _sha256_file(ledger_path),
        },
    }
    hc._atomic_write_json(Path(out_path), report)
    return report


def _extract_aligned_top20_vector(
    ids: Sequence[str],
    raw_values: Any,
    label: str,
) -> list[float]:
    if isinstance(raw_values, dict):
        out: list[float] = []
        for pid in ids:
            if pid not in raw_values:
                raise ValueError(f"{label} missing score for page {pid!r}")
            out.append(hc._require_finite_real(raw_values[pid], f"{label}[{pid!r}]"))
        return out
    if isinstance(raw_values, list) and len(raw_values) == len(ids):
        return [
            hc._require_finite_real(val, f"{label}[{idx}]") for idx, val in enumerate(raw_values)
        ]
    raise ValueError(f"{label} must be a dict keyed by page_id or a list of length {len(ids)}")


def build_lam08_replay_rows(
    sidecar_rows: Sequence[dict[str, Any]],
    *,
    lam: float = 0.8,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, float]]]:
    """Recompute `fuse_scores` on stored top-20 scores/logits, emitting rows WITHOUT `"latency_ms"`."""
    lam_f = hc._require_finite_real(lam, "lam", allow_negative=False)
    if lam_f > 1.0:
        raise ValueError(f"lam must lie in [0.0, 1.0], got {lam_f}")

    jsonl_rows: list[dict[str, Any]] = []
    per_query_scores: dict[str, dict[str, float]] = {}
    seen_qids: set[str] = set()

    for idx, row in enumerate(sidecar_rows):
        if not isinstance(row, dict):
            raise ValueError(f"sidecar_rows[{idx}] must be a dict")
        qid = hc._require_nonempty_str(row.get("query_id"), f"sidecar_rows[{idx}].query_id")
        if qid in seen_qids:
            raise ValueError(f"Duplicate query_id in sidecar_rows: {qid!r}")
        seen_qids.add(qid)

        top_ids = _validate_unique_page_list(
            row.get("stage1_top20_ids"), f"sidecar_rows[{idx}].stage1_top20_ids"
        )
        if not top_ids or len(top_ids) > 20:
            raise ValueError(f"{qid}: stage1_top20_ids must have 1..20 entries, got {len(top_ids)}")

        s1_vec = _extract_aligned_top20_vector(
            top_ids, row.get("stage1_top20_scores"), f"{qid}.stage1_top20_scores"
        )
        qwen_vec = _extract_aligned_top20_vector(
            top_ids, row.get("qwen_top20_logits"), f"{qid}.qwen_top20_logits"
        )
        fused_scores = _fuse_scores_top20(s1_vec, qwen_vec, lam_f)
        score_map = {pid: float(fused_scores[i]) for i, pid in enumerate(top_ids)}
        ranked = sorted(top_ids, key=lambda pid: (-score_map[pid], pid.encode("utf-8")))

        jsonl_rows.append({"query_id": qid, "page_ids": ranked})
        per_query_scores[qid] = score_map

    return jsonl_rows, per_query_scores


def _extract_sidecar_top20(
    row: dict[str, Any],
    sys_name: str,
    qid: str,
) -> tuple[list[str], dict[str, float]]:
    score_key = "top20_scores" if sys_name in ("heaven-online", "heaven-batch") else "final_top20_scores"
    raw_scores = row.get(score_key)
    if not isinstance(raw_scores, dict) or not raw_scores:
        raise ValueError(f"{sys_name} sidecar query {qid!r} missing dict {score_key!r}")
    score_map = {
        hc._require_nonempty_str(pid, f"{sys_name}.{qid}.page_id"): hc._require_finite_real(
            val, f"{sys_name}.{qid}.{score_key}[{pid!r}]"
        )
        for pid, val in raw_scores.items()
    }
    derived_top20 = sorted(score_map, key=lambda pid: (-score_map[pid], pid.encode("utf-8")))
    if "top20_page_ids" in row:
        explicit = _validate_unique_page_list(
            row["top20_page_ids"], f"{sys_name}.{qid}.top20_page_ids"
        )
        if explicit != derived_top20:
            raise ValueError(
                f"{sys_name} sidecar query {qid!r}: top20_page_ids disagrees with {score_key}"
            )
    return derived_top20, score_map


def _validate_ranking_rows(
    rows: list[dict[str, Any]],
    sys_name: str,
    *,
    has_live_latency: bool,
    expected_query_count: int,
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    if len(rows) != expected_query_count:
        raise ValueError(
            f"{sys_name} ranking row count {len(rows)} != expected {expected_query_count}"
        )
    q_order: list[str] = []
    by_q: dict[str, dict[str, Any]] = {}
    for idx, row in enumerate(rows):
        qid = hc._require_nonempty_str(row.get("query_id"), f"{sys_name}[{idx}].query_id")
        if qid in by_q:
            raise ValueError(f"{sys_name}: duplicate query_id {qid!r}")
        pages = _validate_unique_page_list(row.get("page_ids"), f"{sys_name}[{idx}].page_ids")
        if has_live_latency:
            if "latency_ms" not in row:
                raise ValueError(f"{sys_name} query {qid!r} missing required live 'latency_ms'")
            _require_finite_nonnegative(row["latency_ms"], f"{sys_name}[{qid!r}].latency_ms")
        else:
            if "latency_ms" in row:
                raise ValueError(
                    f"Non-live system {sys_name} query {qid!r} must OMIT 'latency_ms' key completely"
                )
        q_order.append(qid)
        by_q[qid] = {"query_id": qid, "page_ids": pages, **(
            {"latency_ms": float(row["latency_ms"])} if has_live_latency else {}
        )}
    return q_order, by_q


def _historical_diagnostic_agreement(
    test_predictions_gz: Path,
    rankings_by_sys: dict[str, dict[str, dict[str, Any]]],
    query_ids: Sequence[str],
) -> dict[str, Any]:
    qid_set = set(query_ids)
    hist: dict[str, dict[str, list[tuple[float, str]]]] = {
        "f9-live": {qid: [] for qid in query_ids},
        "static-qwen4b-live": {qid: [] for qid in query_ids},
    }
    with gzip.open(Path(test_predictions_gz), "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            qid = row["query_id"]
            if qid not in qid_set:
                continue
            pid = row["page_id"]
            hist["f9-live"][qid].append((float(row["f9_qpaf_qwen4b"]), pid))
            hist["static-qwen4b-live"][qid].append((float(row["f7_static_qwen4b"]), pid))

    summary: dict[str, Any] = {}
    for sys_name, col_name in (
        ("f9-live", "f9_qpaf_qwen4b"),
        ("static-qwen4b-live", "f7_static_qwen4b"),
    ):
        top1_eq = 0
        top3_eq = 0
        top20_eq = 0
        covered = 0
        for qid in query_ids:
            pairs = hist[sys_name][qid]
            if not pairs:
                continue
            covered += 1
            hist_top20 = [
                pid for _, pid in sorted(pairs, key=lambda it: (-it[0], it[1].encode("utf-8")))[:20]
            ]
            live_top20 = rankings_by_sys[sys_name][qid]["page_ids"][:20]
            if live_top20[:1] == hist_top20[:1]:
                top1_eq += 1
            if live_top20[:3] == hist_top20[:3]:
                top3_eq += 1
            if live_top20[:20] == hist_top20[:20]:
                top20_eq += 1
        summary[sys_name] = {
            "historical_column": col_name,
            "queries_compared": covered,
            "top1_exact": top1_eq,
            "top3_exact": top3_eq,
            "top20_exact": top20_eq,
        }
    return summary


def verify_pre_seal_parity(
    *,
    rankings_paths: dict[str, Path],
    sidecar_paths: dict[str, Path],
    test_predictions_gz: Path | None = None,
    max_heaven_score_diff: float = 1e-4,
    max_heaven_top20_mismatches: int = 1,
    max_replay_score_diff: float = PARITY_TOL,
    expected_query_count: int = hc.QUERY_COUNT,
    strict: bool = True,
) -> dict[str, Any]:
    """Verify all 6 rankings + 4 sidecars alignment, SHA-256 hashes, HEAVEN parity, λ=0.8 replay parity, and AB/BA balance."""
    exp_q = hc._require_non_bool_int(expected_query_count, "expected_query_count", minimum=1)
    if set(rankings_paths.keys()) != set(SYSTEM_SPECS.keys()):
        raise ValueError(f"rankings_paths must cover exactly {sorted(SYSTEM_SPECS)}")
    if set(sidecar_paths.keys()) != set(SIDECAR_SYSTEMS):
        raise ValueError(f"sidecar_paths must cover exactly {sorted(SIDECAR_SYSTEMS)}")

    rankings_by_sys: dict[str, dict[str, dict[str, Any]]] = {}
    rankings_sha256: dict[str, dict[str, Any]] = {}
    ref_order: list[str] | None = None

    for sys_name, spec in SYSTEM_SPECS.items():
        r_path = Path(rankings_paths[sys_name])
        rows = _load_jsonl(r_path, f"rankings[{sys_name}]")
        q_order, by_q = _validate_ranking_rows(
            rows,
            sys_name,
            has_live_latency=bool(spec["has_live_latency"]),
            expected_query_count=exp_q,
        )
        if ref_order is None:
            ref_order = q_order
        elif set(q_order) != set(ref_order) or q_order != ref_order:
            raise ValueError(f"{sys_name} query_id list/order differs from {list(SYSTEM_SPECS)[0]}")
        rankings_by_sys[sys_name] = by_q
        rankings_sha256[sys_name] = {
            "filename": r_path.name,
            "sha256": _sha256_file(r_path),
            "size_bytes": r_path.stat().st_size,
            "row_count": len(rows),
        }

    assert ref_order is not None
    sidecar_raw_rows: dict[str, list[dict[str, Any]]] = {}
    sidecar_by_sys: dict[str, dict[str, dict[str, Any]]] = {}
    sidecar_scores: dict[str, dict[str, dict[str, float]]] = {}
    sidecars_sha256: dict[str, dict[str, Any]] = {}

    for sys_name in SIDECAR_SYSTEMS:
        s_path = Path(sidecar_paths[sys_name])
        s_rows = _load_jsonl(s_path, f"sidecar[{sys_name}]")
        if len(s_rows) != exp_q:
            raise ValueError(f"{sys_name} sidecar row count {len(s_rows)} != {exp_q}")
        s_order: list[str] = []
        s_map: dict[str, dict[str, Any]] = {}
        sc_scores: dict[str, dict[str, float]] = {}
        for idx, row in enumerate(s_rows):
            qid = hc._require_nonempty_str(row.get("query_id"), f"{sys_name}_sidecar[{idx}].query_id")
            if qid in s_map:
                raise ValueError(f"{sys_name} sidecar duplicate query_id {qid!r}")
            top20_sc, score_map = _extract_sidecar_top20(row, sys_name, qid)
            rank_pages = rankings_by_sys[sys_name][qid]["page_ids"]
            if top20_sc != rank_pages:
                raise ValueError(
                    f"Sidecar vs ranking top-20 mismatch for {sys_name} query {qid!r}"
                )
            s_order.append(qid)
            s_map[qid] = row
            sc_scores[qid] = score_map
        if s_order != ref_order:
            raise ValueError(f"{sys_name} sidecar query order differs from ranking JSONL")
        sidecar_raw_rows[sys_name] = s_rows
        sidecar_by_sys[sys_name] = s_map
        sidecar_scores[sys_name] = sc_scores
        sidecars_sha256[sys_name] = {
            "filename": s_path.name,
            "sha256": _sha256_file(s_path),
            "size_bytes": s_path.stat().st_size,
            "row_count": len(s_rows),
        }

    # HEAVEN online vs batch parity.
    max_h_diff = 0.0
    top1_ex = 0
    top3_ex = 0
    top10_ex = 0
    top20_ex = 0
    for qid in ref_order:
        on_ids = rankings_by_sys["heaven-online"][qid]["page_ids"]
        ba_ids = rankings_by_sys["heaven-batch"][qid]["page_ids"]
        if on_ids[:1] == ba_ids[:1]:
            top1_ex += 1
        if on_ids[:3] == ba_ids[:3]:
            top3_ex += 1
        if on_ids[:10] == ba_ids[:10]:
            top10_ex += 1
        if on_ids[:20] == ba_ids[:20]:
            top20_ex += 1
        on_sc = sidecar_scores["heaven-online"][qid]
        ba_sc = sidecar_scores["heaven-batch"][qid]
        for pid in set(on_sc) & set(ba_sc):
            max_h_diff = max(max_h_diff, abs(on_sc[pid] - ba_sc[pid]))

    top20_mismatches = exp_q - top20_ex
    heaven_passed = (
        max_h_diff <= max_heaven_score_diff and top20_mismatches <= max_heaven_top20_mismatches
    )

    # Static λ=0.8 replay vs static live (<= 1e-12 and 0 rank diffs) & F9 λ=0.8 replay consistency.
    st_exp_rows, st_exp_scores = build_lam08_replay_rows(sidecar_raw_rows["static-qwen4b-live"], lam=0.8)
    f9_exp_rows, _ = build_lam08_replay_rows(sidecar_raw_rows["f9-live"], lam=0.8)

    st_replay_rank_diffs = 0
    st_replay_max_diff = 0.0
    st_jsonl_exact = True
    f9_jsonl_exact = True
    for row_st, row_f9 in zip(st_exp_rows, f9_exp_rows, strict=True):
        qid = row_st["query_id"]
        if rankings_by_sys["static-qwen4b-replay-lam08"][qid]["page_ids"] != row_st["page_ids"]:
            st_jsonl_exact = False
        if rankings_by_sys["f9-replay-lam08"][qid]["page_ids"] != row_f9["page_ids"]:
            f9_jsonl_exact = False
        if row_st["page_ids"] != rankings_by_sys["static-qwen4b-live"][qid]["page_ids"]:
            st_replay_rank_diffs += 1
        live_sc = sidecar_scores["static-qwen4b-live"][qid]
        rep_sc = st_exp_scores[qid]
        if set(live_sc) != set(rep_sc):
            raise ValueError(f"static-qwen4b replay vs live top-20 key mismatch on {qid!r}")
        for pid in live_sc:
            st_replay_max_diff = max(st_replay_max_diff, abs(live_sc[pid] - rep_sc[pid]))

    static_replay_passed = (
        st_jsonl_exact
        and st_replay_rank_diffs == 0
        and st_replay_max_diff <= max_replay_score_diff
    )

    # AB/BA balance verification across both live arms.
    f9_orders = [sidecar_by_sys["f9-live"][qid].get("arm_order") for qid in ref_order]
    st_orders = [sidecar_by_sys["static-qwen4b-live"][qid].get("arm_order") for qid in ref_order]
    if f9_orders != st_orders:
        raise ValueError("AB/BA arm_order differs between f9-live and static-qwen4b-live sidecars")
    abba_balance = hc.verify_abba_balance(f9_orders)
    abba_passed = bool(abba_balance["balanced"])

    passed = bool(heaven_passed and static_replay_passed and f9_jsonl_exact and abba_passed)
    historical_diag = (
        _historical_diagnostic_agreement(test_predictions_gz, rankings_by_sys, ref_order)
        if test_predictions_gz is not None
        else None
    )

    result = {
        "schema_version": "1.0",
        "checked_utc": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
        "qrels_read": False,
        "expected_query_count": exp_q,
        "passed": passed,
        "rankings_sha256": rankings_sha256,
        "sidecars_sha256": sidecars_sha256,
        "sidecar_ranking_alignment": "100%",
        "non_live_latency_keys_omitted": True,
        "heaven_online_vs_batch": {
            "passed": heaven_passed,
            "max_abs_top20_score_diff": float(max_h_diff),
            "max_allowed_score_diff": float(max_heaven_score_diff),
            "top1_exact": top1_ex,
            "top3_exact": top3_ex,
            "top10_exact": top10_ex,
            "top20_exact": top20_ex,
            "top20_mismatches": top20_mismatches,
            "max_allowed_top20_mismatches": int(max_heaven_top20_mismatches),
        },
        "static_replay_lam08_vs_live": {
            "passed": static_replay_passed,
            "jsonl_matches_recomputed": st_jsonl_exact,
            "rank_diffs": st_replay_rank_diffs,
            "max_abs_score_diff": float(st_replay_max_diff),
            "max_allowed_score_diff": float(max_replay_score_diff),
        },
        "f9_replay_lam08_consistent": f9_jsonl_exact,
        "abba_balance": abba_balance,
        "historical_diagnostic": historical_diag,
    }
    if strict and not passed:
        raise ValueError(
            "Pre-seal parity gate failed: "
            f"heaven_passed={heaven_passed} (diff={max_h_diff:.3e}, mismatches={top20_mismatches}), "
            f"static_replay_passed={static_replay_passed} (diff={st_replay_max_diff:.3e}, rank_diffs={st_replay_rank_diffs}), "
            f"f9_replay={f9_jsonl_exact}, abba_passed={abba_passed}"
        )
    return result


def seal_all_systems(
    cohort_path: Path,
    rankings_paths: dict[str, Path],
    seal_dir: Path,
    *,
    script_path: Path,
    device: str = "NVIDIA L4",
    usd_per_gpu_second: float = hc.L4_RATE_USD_PER_S,
) -> dict[str, Path]:
    """Invoke unmodified `scripts/external_test172.py seal` for all 6 systems (`timing: null` on non-live)."""
    if set(rankings_paths.keys()) != set(SYSTEM_SPECS.keys()):
        raise ValueError(f"rankings_paths must cover exactly {sorted(SYSTEM_SPECS)}")
    rate = hc._require_finite_real(usd_per_gpu_second, "usd_per_gpu_second", allow_negative=False, allow_zero=False)
    seal_root = Path(seal_dir)
    seal_root.mkdir(parents=True, exist_ok=True)
    ext_script = Path(script_path)
    cohort = Path(cohort_path)

    seal_paths: dict[str, Path] = {}
    for sys_name, spec in SYSTEM_SPECS.items():
        r_path = Path(rankings_paths[sys_name])
        rows = _load_jsonl(r_path, f"rankings[{sys_name}]")
        seal_path = seal_root / spec["seal_filename"]
        args = [
            "seal",
            "--cohort",
            str(cohort),
            "--rankings",
            str(r_path),
            "--method",
            str(spec["method"]),
            "--ranking-scope",
            str(spec["ranking_scope"]),
            "--out",
            str(seal_path),
        ]
        if spec["has_live_latency"]:
            latencies: list[float] = []
            for idx, row in enumerate(rows):
                if "latency_ms" not in row:
                    raise ValueError(f"{sys_name}[{idx}] missing latency_ms")
                latencies.append(
                    _require_finite_nonnegative(row["latency_ms"], f"{sys_name}[{idx}].latency_ms")
                )
            gpu_seconds = sum(latencies) / 1000.0
            args.extend(
                [
                    "--device",
                    str(device),
                    "--timing-scope",
                    str(spec["timing_scope"]),
                    "--gpu-seconds",
                    repr(gpu_seconds),
                    "--usd-per-gpu-second",
                    repr(rate),
                ]
            )
        else:
            if any("latency_ms" in row for row in rows):
                raise ValueError(f"Non-live system {sys_name} rankings must omit 'latency_ms'")

        _run_external_cli(ext_script, args, f"seal:{sys_name}")
        receipt = json.loads(seal_path.read_bytes().decode("utf-8"))
        if spec["has_live_latency"]:
            timing = receipt.get("timing")
            if not isinstance(timing, dict):
                raise ValueError(f"Live seal {sys_name} missing timing dict")
            expected_usd = float(timing["mean_ms"]) * rate
            if abs(float(timing["estimated_gpu_usd_per_1000"]) - expected_usd) > PARITY_TOL:
                raise ValueError(
                    f"Live seal {sys_name} USD/1000 mismatch: "
                    f"{timing['estimated_gpu_usd_per_1000']} != {expected_usd}"
                )
        else:
            if receipt.get("timing") is not None:
                raise ValueError(f"Non-live seal {sys_name} must have timing=null, got {receipt.get('timing')!r}")
        seal_paths[sys_name] = seal_path

    return seal_paths


def verify_committed_seals_and_sidecars(
    seal_paths: dict[str, Path],
    parity_path: Path,
    sidecar_paths: dict[str, Path],
    *,
    repo_root: Path,
    require_committed: bool = True,
) -> dict[str, Any]:
    """Enforce committed parity + 6 seals (`git show HEAD:...`) and 4 sidecar SHA-256s BEFORE opening qrels."""
    if set(seal_paths.keys()) != set(SYSTEM_SPECS.keys()):
        raise ValueError(f"seal_paths must cover exactly {sorted(SYSTEM_SPECS)}")
    if set(sidecar_paths.keys()) != set(SIDECAR_SYSTEMS):
        raise ValueError(f"sidecar_paths must cover exactly {sorted(SIDECAR_SYSTEMS)}")

    p_path = Path(parity_path)
    if not p_path.is_file():
        raise ValueError(f"Missing pre-seal parity receipt: {p_path}")
    parity_bytes = p_path.read_bytes()
    parity = json.loads(parity_bytes.decode("utf-8"))
    if parity.get("qrels_read") is not False:
        raise ValueError("pre-seal-parity.json must certify qrels_read == False")
    if parity.get("passed") is not True:
        raise ValueError("pre-seal-parity.json must certify passed == True")

    expected_q_count = hc._require_non_bool_int(
        parity.get("expected_query_count"), "pre-seal-parity.expected_query_count", minimum=1
    )
    expected_ranking_shas = parity.get("rankings_sha256")
    if not isinstance(expected_ranking_shas, dict) or set(expected_ranking_shas.keys()) != set(SYSTEM_SPECS.keys()):
        raise ValueError("pre-seal-parity.json rankings_sha256 missing expected 6 systems")
    expected_sidecar_shas = parity.get("sidecars_sha256")
    if not isinstance(expected_sidecar_shas, dict) or set(expected_sidecar_shas.keys()) != set(SIDECAR_SYSTEMS):
        raise ValueError("pre-seal-parity.json sidecars_sha256 missing expected 4 sidecars")

    seals: dict[str, dict[str, Any]] = {}
    seal_bytes_by_sys: dict[str, bytes] = {}
    now_utc = datetime.now(timezone.utc)
    for sys_name, spec in SYSTEM_SPECS.items():
        s_path = Path(seal_paths[sys_name])
        if not s_path.is_file():
            raise ValueError(f"Missing seal file for {sys_name}: {s_path}")
        raw = s_path.read_bytes()
        seal_obj = json.loads(raw.decode("utf-8"))
        if seal_obj.get("method") != spec["method"]:
            raise ValueError(
                f"Seal {sys_name} method mismatch: {seal_obj.get('method')!r} != {spec['method']!r}"
            )
        if seal_obj.get("ranking_scope") != spec["ranking_scope"]:
            raise ValueError(
                f"Seal {sys_name} ranking_scope mismatch: "
                f"{seal_obj.get('ranking_scope')!r} != {spec['ranking_scope']!r}"
            )
        seal_q_count = seal_obj.get("query_count")
        if isinstance(seal_q_count, bool) or seal_q_count != expected_q_count:
            raise ValueError(
                f"Seal {sys_name} query_count mismatch: "
                f"{seal_q_count!r} != {expected_q_count!r}"
            )
        r_entry = expected_ranking_shas[sys_name]
        parity_r_raw = r_entry.get("sha256") if isinstance(r_entry, dict) else r_entry
        parity_r_sha = hc._require_nonempty_str(
            parity_r_raw, f"pre-seal-parity.rankings_sha256[{sys_name}]"
        ).lower()
        seal_r_sha = hc._require_nonempty_str(
            seal_obj.get("rankings_sha256"), f"seal[{sys_name}].rankings_sha256"
        ).lower()
        if seal_r_sha != parity_r_sha:
            raise ValueError(
                f"Transitive rankings_sha256 mismatch for {sys_name}: "
                f"seal={seal_r_sha!r} != parity={parity_r_sha!r}"
            )
        sealed_at_raw = seal_obj.get("sealed_at_utc")
        if not isinstance(sealed_at_raw, str) or not sealed_at_raw.strip():
            raise ValueError(f"Seal {sys_name} missing valid sealed_at_utc")
        sealed_dt = datetime.fromisoformat(sealed_at_raw)
        if sealed_dt.tzinfo is None or sealed_dt >= now_utc:
            raise ValueError(f"Seal {sys_name} has invalid sealed_at_utc: {sealed_at_raw!r}")
        if spec["has_live_latency"] and not isinstance(seal_obj.get("timing"), dict):
            raise ValueError(f"Live seal {sys_name} must contain timing dict")
        if not spec["has_live_latency"] and seal_obj.get("timing") is not None:
            raise ValueError(f"Non-live seal {sys_name} must have timing=null")
        seals[sys_name] = seal_obj
        seal_bytes_by_sys[sys_name] = raw

    if require_committed:
        resolved_root = Path(repo_root).resolve()
        files_to_check: list[tuple[Path, bytes, str]] = [
            (p_path, parity_bytes, "pre-seal-parity.json"),
            *[(Path(seal_paths[s]), seal_bytes_by_sys[s], SYSTEM_SPECS[s]["seal_filename"]) for s in SYSTEM_SPECS],
        ]
        for file_path, disk_bytes, label in files_to_check:
            try:
                rel_posix = file_path.resolve().relative_to(resolved_root).as_posix()
            except ValueError as exc:
                raise ValueError(f"{label} ({file_path}) is outside repo_root {resolved_root}") from exc
            proc = subprocess.run(
                ["git", "-C", str(resolved_root), "show", f"HEAD:{rel_posix}"],
                capture_output=True,
                check=False,
            )
            if proc.returncode != 0:
                raise ValueError(
                    f"{rel_posix} is not committed in git HEAD: "
                    f"{proc.stderr.decode('utf-8', errors='replace').strip()}"
                )
            if proc.stdout != disk_bytes:
                raise ValueError(f"{rel_posix} on disk differs from git HEAD:{rel_posix}")

    verified_sidecars: dict[str, str] = {}
    for sys_name in SIDECAR_SYSTEMS:
        sc_path = Path(sidecar_paths[sys_name])
        if not sc_path.is_file():
            raise ValueError(f"Missing sidecar file for {sys_name}: {sc_path}")
        entry = expected_sidecar_shas[sys_name]
        expected_sha = entry["sha256"] if isinstance(entry, dict) else str(entry)
        actual_sha = _sha256_file(sc_path)
        if actual_sha != str(expected_sha).lower():
            raise ValueError(
                f"Sidecar SHA-256 mismatch for {sys_name}: expected {expected_sha}, got {actual_sha}"
            )
        verified_sidecars[sys_name] = actual_sha

    return {
        "verified": True,
        "require_committed": require_committed,
        "parity": parity,
        "seals": seals,
        "sidecars_sha256": verified_sidecars,
    }


def compute_supplementary_coverage(
    rankings_by_system: dict[str, dict[str, list[str]]],
    sidecars_by_system: dict[str, dict[str, dict[str, Any]]],
    qrels: dict[str, dict[str, float]],
) -> dict[str, Any]:
    """Compute `Recall@20` on all 6 sealed rankings + candidate-pool recall for HEAVEN and M2.8 stages."""
    qids = list(qrels.keys())
    if not qids:
        raise ValueError("qrels must be non-empty")

    recall20_out: dict[str, dict[str, Any]] = {}
    for sys_name, by_q in rankings_by_system.items():
        if set(by_q.keys()) != set(qids):
            raise ValueError(f"rankings_by_system[{sys_name!r}] query keys mismatch qrels")
        pq_r20: dict[str, float] = {}
        for qid in qids:
            ranking = _validate_unique_page_list(by_q[qid], f"{sys_name}[{qid}].ranking")
            pq_r20[qid] = float(_metrics(ranking, qrels[qid], 20)["recall@20"])
        recall20_out[sys_name] = {
            "mean": float(sum(pq_r20.values()) / len(qids)),
            "per_query": pq_r20,
        }

    pools_out: dict[str, dict[str, Any]] = {}
    for pool_name, sc_sys, field_name in CANDIDATE_POOL_SPECS:
        sc_q_map = sidecars_by_system.get(sc_sys)
        if sc_q_map is None or set(sc_q_map.keys()) != set(qids):
            raise ValueError(f"sidecars_by_system[{sc_sys!r}] missing or query keys mismatch qrels")
        pq_rec: dict[str, float] = {}
        pq_sz: dict[str, int] = {}
        for qid in qids:
            pool = _validate_unique_page_list(
                sc_q_map[qid].get(field_name), f"{sc_sys}[{qid}].{field_name}"
            )
            pq_sz[qid] = len(pool)
            if not pool:
                pq_rec[qid] = 0.0
            else:
                k_pool = len(pool)
                pq_rec[qid] = float(_metrics(pool, qrels[qid], k_pool)[f"recall@{k_pool}"])
        sizes = list(pq_sz.values())
        pools_out[pool_name] = {
            "mean_recall": float(sum(pq_rec.values()) / len(qids)),
            "mean_pool_size": float(sum(sizes) / len(qids)),
            "min_pool_size": int(min(sizes)),
            "max_pool_size": int(max(sizes)),
            "per_query_recall": pq_rec,
            "per_query_size": pq_sz,
        }

    return {"recall@20": recall20_out, "candidate_pools": pools_out}


def _load_page_to_doc(page_manifest_path: Path, expected_sha: str) -> dict[str, str]:
    raw = Path(page_manifest_path).read_bytes()
    if _sha256_bytes(raw) != expected_sha.lower():
        raise ValueError(f"SHA-256 mismatch for page_hashes.csv: {page_manifest_path}")
    return {
        row["page_id"]: row["document_id"]
        for row in csv.DictReader(raw.decode("utf-8-sig").splitlines())
    }


def score_all_systems(
    *,
    repo_root: Path,
    cache_dir: Path,
    evidence_dir: Path,
    qrels_path: Path,
    page_manifest_path: Path,
    script_path: Path | None = None,
    require_committed: bool = True,
) -> dict[str, Any]:
    """Commit-gated scorer: verify seals & sidecars first, run `external_test172.py score`, compute coverage & 10k CIs."""
    ext_script = Path(script_path) if script_path is not None else _default_paths(Path(repo_root))["script"]
    cache_root = Path(cache_dir)
    ev_dir = Path(evidence_dir)

    cohort_path = cache_root / "cohort.json"
    parity_path = ev_dir / "pre-seal-parity.json"
    out_results_path = ev_dir / "test172-comparison-results.json"

    seal_paths = {s: ev_dir / spec["seal_filename"] for s, spec in SYSTEM_SPECS.items()}
    score_paths = {s: ev_dir / spec["score_filename"] for s, spec in SYSTEM_SPECS.items()}
    rankings_paths = {s: cache_root / spec["rankings_filename"] for s, spec in SYSTEM_SPECS.items()}
    sidecar_paths = {
        s: cache_root / spec["sidecar_filename"]
        for s, spec in SYSTEM_SPECS.items()
        if spec["sidecar_filename"] is not None
    }

    if out_results_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing comparison results: {out_results_path}")
    for s_path in score_paths.values():
        if s_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing score receipt: {s_path}")

    # STRICT TRUST GATE: verify committed seals + parity + 4 sidecars + rankings + live timing BEFORE scoring or opening qrels!
    verified = verify_committed_seals_and_sidecars(
        seal_paths,
        parity_path,
        sidecar_paths,
        repo_root=Path(repo_root),
        require_committed=require_committed,
    )
    cohort_sha = _verify_sha256(cohort_path, hc.FROZEN_INPUT_SHA256["cohort.json"], "cohort.json")
    cohort = json.loads(cohort_path.read_bytes().decode("utf-8"))
    query_ids = list(cohort["queries"].keys())

    rankings_by_system: dict[str, dict[str, list[str]]] = {}
    per_query_live_ms: dict[str, dict[str, float]] = {}
    prechecked_live_timing: dict[str, dict[str, Any]] = {}

    for sys_name, spec in SYSTEM_SPECS.items():
        r_path = rankings_paths[sys_name]
        r_sha = _sha256_file(r_path)
        seal_obj = verified["seals"][sys_name]
        seal_r_sha = seal_obj.get("rankings_sha256")
        if r_sha != seal_r_sha:
            raise ValueError(
                f"Rankings SHA-256 mismatch for {sys_name}: seal={seal_r_sha} != disk={r_sha}"
            )
        if seal_obj.get("cohort_sha256") != cohort_sha:
            raise ValueError(f"Seal cohort_sha256 mismatch for {sys_name}")
        if seal_obj.get("query_count") != len(query_ids):
            raise ValueError(
                f"Seal query_count mismatch for {sys_name}: {seal_obj.get('query_count')} != {len(query_ids)}"
            )

        rows = _load_jsonl(r_path, f"rankings[{sys_name}]")
        _, by_q = _validate_ranking_rows(
            rows,
            sys_name,
            has_live_latency=bool(spec["has_live_latency"]),
            expected_query_count=len(query_ids),
        )
        if set(by_q.keys()) != set(query_ids):
            raise ValueError(f"Rankings query IDs for {sys_name} do not match cohort.json")
        rankings_by_system[sys_name] = {qid: list(by_q[qid]["page_ids"]) for qid in query_ids}

        if spec["has_live_latency"]:
            live_ms_map = {qid: float(by_q[qid]["latency_ms"]) for qid in query_ids}
            per_query_live_ms[sys_name] = live_ms_map
            lat_list = [live_ms_map[qid] for qid in query_ids]
            stats = _compute_live_timing_stats(lat_list)
            seal_timing = seal_obj.get("timing")
            if not isinstance(seal_timing, dict):
                raise ValueError(f"Live seal {sys_name} missing timing dict")

            expected_gpu_seconds = sum(lat_list) / 1000.0
            seal_device = hc._require_nonempty_str(
                seal_timing.get("device"), f"{sys_name}.seal.timing.device"
            )
            seal_scope = hc._require_nonempty_str(
                seal_timing.get("scope"), f"{sys_name}.seal.timing.scope"
            )
            seal_mean_ms = _require_finite_nonnegative(
                seal_timing.get("mean_ms"), f"{sys_name}.seal.timing.mean_ms"
            )
            seal_p50_ms = _require_finite_nonnegative(
                seal_timing.get("p50_ms"), f"{sys_name}.seal.timing.p50_ms"
            )
            seal_p95_ms = _require_finite_nonnegative(
                seal_timing.get("p95_ms"), f"{sys_name}.seal.timing.p95_ms"
            )
            seal_gpu_seconds = _require_finite_nonnegative(
                seal_timing.get("gpu_seconds"), f"{sys_name}.seal.timing.gpu_seconds"
            )
            usd_rate = _require_finite_nonnegative(
                seal_timing.get("usd_per_gpu_second"), f"{sys_name}.seal.timing.usd_per_gpu_second"
            )
            seal_usd_1000 = _require_finite_nonnegative(
                seal_timing.get("estimated_gpu_usd_per_1000"),
                f"{sys_name}.seal.timing.estimated_gpu_usd_per_1000",
            )
            expected_usd_from_gpu = seal_gpu_seconds * usd_rate * 1000.0 / float(len(query_ids))
            expected_usd_from_mean = stats["mean_ms"] * usd_rate

            if (
                abs(stats["mean_ms"] - seal_mean_ms) > PARITY_TOL
                or abs(stats["p50_ms"] - seal_p50_ms) > PARITY_TOL
                or abs(stats["p95_ms"] - seal_p95_ms) > PARITY_TOL
                or abs(expected_gpu_seconds - seal_gpu_seconds) > PARITY_TOL
                or abs(expected_usd_from_gpu - seal_usd_1000) > PARITY_TOL
                or abs(expected_usd_from_mean - seal_usd_1000) > PARITY_TOL
            ):
                raise ValueError(f"Live seal timing parity mismatch for {sys_name}")

            prechecked_live_timing[sys_name] = {
                "device": seal_device,
                "scope": seal_scope,
                "mean_ms": stats["mean_ms"],
                "p50_ms": stats["p50_ms"],
                "p95_ms": stats["p95_ms"],
                "gpu_seconds": seal_gpu_seconds,
                "gpu_seconds_per_1000": stats["mean_ms"],
                "l4_usd_per_1000": float(stats["mean_ms"] * hc.L4_RATE_USD_PER_S),
                "estimated_gpu_usd_per_1000": seal_usd_1000,
            }
        else:
            if seal_obj.get("timing") is not None:
                raise ValueError(f"Non-live seal {sys_name} must have timing=null")

    # Run unmodified `scripts/external_test172.py score` for all 6 systems.
    score_receipts: dict[str, dict[str, Any]] = {}
    for sys_name in SYSTEM_SPECS:
        _run_external_cli(
            ext_script,
            [
                "score",
                "--cohort",
                str(cohort_path),
                "--rankings",
                str(rankings_paths[sys_name]),
                "--seal",
                str(seal_paths[sys_name]),
                "--qrels",
                str(qrels_path),
                "--out",
                str(score_paths[sys_name]),
            ],
            f"score:{sys_name}",
        )
        score_receipts[sys_name] = json.loads(score_paths[sys_name].read_bytes().decode("utf-8"))

    qrels_expected_sha = hc.FROZEN_INPUT_SHA256["qrels_test_sealed.json"]
    qrels = open_sealed_qrels(qrels_path, qrels_expected_sha, query_ids)
    page_to_doc = _load_page_to_doc(page_manifest_path, hc.FROZEN_INPUT_SHA256["page_hashes.csv"])

    sidecars_by_system: dict[str, dict[str, dict[str, Any]]] = {}
    for sys_name in SIDECAR_SYSTEMS:
        sc_rows = _load_jsonl(sidecar_paths[sys_name], f"sidecar[{sys_name}]")
        sidecars_by_system[sys_name] = {row["query_id"]: row for row in sc_rows}

    coverage = compute_supplementary_coverage(rankings_by_system, sidecars_by_system, qrels)

    # Build per-query unified metric dicts and check <= 1e-12 agreement with `*-score.json`.
    per_query_metrics: dict[str, dict[str, dict[str, float]]] = {}
    for sys_name in SYSTEM_SPECS:
        pq_sys: dict[str, dict[str, float]] = {}
        receipt = score_receipts[sys_name]
        if receipt.get("qrels_sha256") != qrels_expected_sha:
            raise ValueError(f"{sys_name}-score.json qrels_sha256 mismatch")
        for qid in query_ids:
            ranking = rankings_by_system[sys_name][qid]
            m1 = float(_metrics(ranking, qrels[qid], 1)["recall@1"])
            m3 = float(_metrics(ranking, qrels[qid], 3)["recall@3"])
            m10 = float(_metrics(ranking, qrels[qid], 10)["ndcg@10"])
            m20 = float(coverage["recall@20"][sys_name]["per_query"][qid])
            rec_q = receipt["per_query"][qid]
            for metric_name, computed_val in (("recall@1", m1), ("recall@3", m3), ("ndcg@10", m10)):
                if abs(computed_val - float(rec_q[metric_name])) > PARITY_TOL:
                    raise ValueError(
                        f"Score parity mismatch for {sys_name} {qid} {metric_name}: "
                        f"{computed_val} != {rec_q[metric_name]}"
                    )
            pq_sys[qid] = {
                "ndcg@10": m10,
                "recall@1": m1,
                "recall@3": m3,
                "recall@20": m20,
            }
        per_query_metrics[sys_name] = pq_sys

    clusters = hc.build_connected_doc_clusters(query_ids, qrels, page_to_doc)
    positive_docs = {
        page_to_doc[pid]
        for qid in query_ids
        for pid, rel in qrels[qid].items()
        if float(rel) > 0.0
    }

    systems_summary: dict[str, Any] = {}
    for sys_name, spec in SYSTEM_SPECS.items():
        pq = per_query_metrics[sys_name]
        metrics_block = {
            metric: hc.cluster_bootstrap_ci(
                {qid: pq[qid][metric] for qid in query_ids},
                clusters,
                draws=hc.BOOTSTRAP_DRAWS,
                seed=hc.BOOTSTRAP_SEED,
            )
            for metric in QUALITY_METRICS
        }
        receipt = score_receipts[sys_name]
        if receipt.get("timing") != verified["seals"][sys_name].get("timing"):
            raise ValueError(f"Score receipt timing differs from sealed timing for {sys_name}")
        if spec["has_live_latency"]:
            live_lat_block: dict[str, Any] | None = prechecked_live_timing[sys_name]
            timing_out: dict[str, Any] | None = dict(receipt["timing"])
        else:
            live_lat_block = None
            timing_out = None

        systems_summary[sys_name] = {
            "method": spec["method"],
            "ranking_scope": spec["ranking_scope"],
            "has_live_latency": bool(spec["has_live_latency"]),
            "timing_label": spec["timing_label"],
            "live_latency_ms": live_lat_block,
            "timing": timing_out,
            "mean": {m: float(metrics_block[m]["mean"]) for m in QUALITY_METRICS},
            "ci95": {m: metrics_block[m] for m in QUALITY_METRICS},
            "seal_rankings_sha256": verified["seals"][sys_name]["rankings_sha256"],
        }

    quality_contrasts: dict[str, Any] = {}
    for label, arm_a, arm_b in QUALITY_CONTRAST_SPECS:
        quality_contrasts[label] = {
            "arm_a": arm_a,
            "arm_b": arm_b,
            "metrics": {
                metric: hc.paired_cluster_bootstrap(
                    {qid: per_query_metrics[arm_a][qid][metric] for qid in query_ids},
                    {qid: per_query_metrics[arm_b][qid][metric] for qid in query_ids},
                    clusters,
                    draws=hc.BOOTSTRAP_DRAWS,
                    seed=hc.BOOTSTRAP_SEED,
                )
                for metric in QUALITY_METRICS
            },
        }

    latency_contrasts: dict[str, Any] = {}
    for label, arm_a, arm_b, scope_label in LATENCY_CONTRAST_SPECS:
        ms_a = per_query_live_ms[arm_a]
        ms_b = per_query_live_ms[arm_b]
        boot = hc.paired_cluster_bootstrap(
            ms_a,
            ms_b,
            clusters,
            draws=hc.BOOTSTRAP_DRAWS,
            seed=hc.BOOTSTRAP_SEED,
        )
        stats_a = _compute_live_timing_stats([ms_a[qid] for qid in query_ids])
        stats_b = _compute_live_timing_stats([ms_b[qid] for qid in query_ids])
        mean_a = stats_a["mean_ms"]
        mean_b = stats_b["mean_ms"]
        latency_contrasts[label] = {
            "arm_a": arm_a,
            "arm_b": arm_b,
            "comparison_scope": scope_label,
            "delta_ms": boot,
            "mean_ms_a": mean_a,
            "mean_ms_b": mean_b,
            "p50_ms_a": stats_a["p50_ms"],
            "p50_ms_b": stats_b["p50_ms"],
            "p95_ms_a": stats_a["p95_ms"],
            "p95_ms_b": stats_b["p95_ms"],
            "speed_ratio_a_over_b": float(mean_a / mean_b) if mean_b > 0.0 else None,
        }

    results_payload = {
        "schema_version": "1.0",
        "dataset": "vidoseek",
        "split": "TEST-172",
        "post_hoc": True,
        "opened_utc": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
        "query_count": len(query_ids),
        "page_count": len(page_to_doc),
        "positive_document_count": len(positive_docs),
        "cluster_count": len(clusters),
        "bootstrap_draws": hc.BOOTSTRAP_DRAWS,
        "bootstrap_seed": hc.BOOTSTRAP_SEED,
        "qrels_sha256": qrels_expected_sha,
        "cohort_sha256": cohort_sha,
        "page_manifest_sha256": hc.FROZEN_INPUT_SHA256["page_hashes.csv"],
        "parity_sha256": _sha256_file(parity_path),
        "seals_sha256": {s: _sha256_file(seal_paths[s]) for s in SYSTEM_SPECS},
        "scores_sha256": {s: _sha256_file(score_paths[s]) for s in SYSTEM_SPECS},
        "sidecars_sha256": verified["parity"]["sidecars_sha256"],
        "systems": systems_summary,
        "supplementary_coverage": coverage,
        "quality_contrasts": quality_contrasts,
        "latency_contrasts": latency_contrasts,
        "bootstrap_inputs": {
            "clusters": clusters,
            "per_query_metrics": per_query_metrics,
            "per_query_live_ms": per_query_live_ms,
        },
    }
    _write_json_new(out_results_path, results_payload)
    return results_payload


def _build_rankings_and_sidecar_maps(cache_dir: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    root = Path(cache_dir)
    rankings_paths = {s: root / spec["rankings_filename"] for s, spec in SYSTEM_SPECS.items()}
    sidecar_paths = {
        s: root / spec["sidecar_filename"]
        for s, spec in SYSTEM_SPECS.items()
        if spec["sidecar_filename"] is not None
    }
    return rankings_paths, sidecar_paths


def _cli_prepare_policy(args: argparse.Namespace) -> int:
    policy = prepare_policy(
        repo_root=args.repo_root,
        cache_dir=args.cache_dir,
        out_policy=args.out_policy,
        script_path=args.script_path,
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "qrels_read": policy["qrels_read"],
                "query_count": policy["query_count"],
                "f9_max_abs_diff": policy["f9_gate_parity"]["max_abs_diff"],
                "out_policy": str(args.out_policy),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _cli_extract_pilot_ref(args: argparse.Namespace) -> int:
    policy = json.loads(Path(args.policy).read_bytes().decode("utf-8"))
    if policy.get("qrels_read") is not False:
        raise ValueError("benchmark-policy.json must certify qrels_read == False")
    pilot_block = policy.get("pilot", {})
    raw_qids = pilot_block.get("query_ids")
    if not raw_qids:
        raw_qids = [str(q["query_id"]) for q in pilot_block.get("queries", [])]
    payload = extract_pilot_raw_scores_reference(args.raw_scores, raw_qids, args.out)
    print(
        json.dumps(
            {
                "status": "ok",
                "qrels_read": payload["qrels_read"],
                "raw_scores_sha256": payload["raw_scores_sha256"],
                "pilot_qids": len(payload["pilot_qids"]),
                "row_count": payload["row_count"],
                "out": str(args.out),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _cli_build_pilot_report(args: argparse.Namespace) -> int:
    report = build_pilot_report(
        args.pilot_heaven,
        args.pilot_f9,
        args.ledger,
        args.out,
        cap_usd=args.cap_usd,
        safety_multiplier=args.safety_multiplier,
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "qrels_read": report["qrels_read"],
                "overall_status": report["overall_status"],
                "projected_total_escrow_usd": report["forecast"]["projected_total_escrow_usd"],
                "out": str(args.out),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _cli_build_replays(args: argparse.Namespace) -> int:
    cache_root = Path(args.cache_dir)
    rankings_paths, sidecar_paths = _build_rankings_and_sidecar_maps(cache_root)
    for replay_sys in ("f9-replay-lam08", "static-qwen4b-replay-lam08"):
        src_sys = SYSTEM_SPECS[replay_sys]["source_sidecar_system"]
        src_rows = _load_jsonl(sidecar_paths[src_sys], f"sidecar[{src_sys}]")
        replay_rows, _ = build_lam08_replay_rows(src_rows, lam=args.lam)
        _write_jsonl_lf(rankings_paths[replay_sys], replay_rows)

    test_pred_gz = args.test_predictions_gz
    if test_pred_gz is None:
        candidate = _default_paths(args.repo_root)["test_predictions_gz"]
        test_pred_gz = candidate if candidate.is_file() else None

    parity = verify_pre_seal_parity(
        rankings_paths=rankings_paths,
        sidecar_paths=sidecar_paths,
        test_predictions_gz=test_pred_gz,
        strict=args.strict,
    )
    hc._atomic_write_json(args.out_parity, parity)
    print(
        json.dumps(
            {
                "status": "ok",
                "qrels_read": parity["qrels_read"],
                "passed": parity["passed"],
                "out_parity": str(args.out_parity),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _cli_seal_all(args: argparse.Namespace) -> int:
    cache_root = Path(args.cache_dir)
    rankings_paths, _ = _build_rankings_and_sidecar_maps(cache_root)
    ext_script = args.script_path or _default_paths(args.repo_root)["script"]
    seal_paths = seal_all_systems(
        cache_root / "cohort.json",
        rankings_paths,
        args.out_dir,
        script_path=ext_script,
        device=args.device,
        usd_per_gpu_second=args.usd_per_gpu_second,
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "seals": sorted(p.name for p in seal_paths.values()),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _cli_score_all(args: argparse.Namespace) -> int:
    defaults = _default_paths(args.repo_root)
    results = score_all_systems(
        repo_root=args.repo_root,
        cache_dir=args.cache_dir,
        evidence_dir=args.evidence_dir,
        qrels_path=args.qrels or defaults["qrels"],
        page_manifest_path=args.page_manifest or defaults["page_manifest"],
        script_path=args.script_path,
        require_committed=args.require_committed,
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "post_hoc": results["post_hoc"],
                "query_count": results["query_count"],
                "cluster_count": results["cluster_count"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Mục 5 local evaluator: policy prep, pilot report, replays, sealing, and commit-gated scoring."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare-policy", help="Run prepare/export-upstream, check F9 parity, write benchmark-policy.json.")
    p_prep.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    p_prep.add_argument("--cache-dir", type=Path, required=True)
    p_prep.add_argument("--out-policy", type=Path, required=True)
    p_prep.add_argument("--script-path", type=Path, default=None)
    p_prep.set_defaults(handler=_cli_prepare_policy)

    p_ref = sub.add_parser(
        "extract-pilot-ref",
        help="Extract SHA-verified 10-query M2.8 raw_scores reference JSON for pilot_f9.",
    )
    p_ref.add_argument("--policy", type=Path, required=True)
    p_ref.add_argument("--raw-scores", type=Path, required=True)
    p_ref.add_argument("--out", type=Path, required=True)
    p_ref.set_defaults(handler=_cli_extract_pilot_ref)

    p_pilot = sub.add_parser("build-pilot-report", help="Validate 4 pilot gates & escrow forecast into pilot-report.json.")
    p_pilot.add_argument("--pilot-heaven", type=Path, required=True)
    p_pilot.add_argument("--pilot-f9", type=Path, required=True)
    p_pilot.add_argument("--ledger", type=Path, required=True)
    p_pilot.add_argument("--out", type=Path, required=True)
    p_pilot.add_argument("--cap-usd", type=float, default=hc.CAP_USD)
    p_pilot.add_argument("--safety-multiplier", type=float, default=1.6)
    p_pilot.set_defaults(handler=_cli_build_pilot_report)

    p_rep = sub.add_parser("build-replays", help="Build λ=0.8 replay JSONLs, hash 4 sidecars, and write pre-seal-parity.json.")
    p_rep.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    p_rep.add_argument("--cache-dir", type=Path, required=True)
    p_rep.add_argument("--out-parity", type=Path, required=True)
    p_rep.add_argument("--lam", type=float, default=0.8)
    p_rep.add_argument("--test-predictions-gz", type=Path, default=None)
    p_rep.add_argument("--strict", action=argparse.BooleanOptionalAction, default=True)
    p_rep.set_defaults(handler=_cli_build_replays)

    p_seal = sub.add_parser("seal-all", help="Seal all 6 systems with unmodified scripts/external_test172.py seal.")
    p_seal.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    p_seal.add_argument("--cache-dir", type=Path, required=True)
    p_seal.add_argument("--out-dir", type=Path, required=True)
    p_seal.add_argument("--script-path", type=Path, default=None)
    p_seal.add_argument("--device", type=str, default="NVIDIA L4")
    p_seal.add_argument("--usd-per-gpu-second", type=float, default=hc.L4_RATE_USD_PER_S)
    p_seal.set_defaults(handler=_cli_seal_all)

    p_score = sub.add_parser("score-all", help="Verify committed seals & sidecars, score all 6 systems, compute 10k bootstrap.")
    p_score.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    p_score.add_argument("--cache-dir", type=Path, required=True)
    p_score.add_argument("--evidence-dir", type=Path, required=True)
    p_score.add_argument("--qrels", type=Path, default=None)
    p_score.add_argument("--page-manifest", type=Path, default=None)
    p_score.add_argument("--script-path", type=Path, default=None)
    p_score.add_argument("--require-committed", action=argparse.BooleanOptionalAction, default=True)
    p_score.set_defaults(handler=_cli_score_all)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
