"""Policy locking, SHA-256 sealing, create-once opening, and diagnostic evaluation engine."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import uuid
from datetime import datetime, timezone
from numbers import Real
from pathlib import Path
from typing import Any, Sequence

from audit_confirmation import CONFIRMATION_SPECS, FORBIDDEN_FIELDS
from multiseed_math import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    G3_MAGNITUDE_REF,
    METRIC_NAMES,
    MODEL_NAMES,
    PRIMARY_CONTRASTS,
    SEEDS,
    TIE_TOL,
    TRACK_NAMES,
    _ordered_subset_names,
    build_subset_clusters,
    classify_verdict,
    compute_multiseed_query_metrics,
    compute_wtl,
    evaluate_contrast_pass,
    stratified_cluster_bootstrap,
)

SCHEMA_VERSION = "1.0"
V2_SUBSET_SLUGS: frozenset[str] = frozenset(
    slug for slug, spec in CONFIRMATION_SPECS.items() if spec.get("version") == "v2"
)


def _sha256_bytes(data: bytes) -> str:
    """Return lowercase hexadecimal SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def _compute_sha256(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file on disk."""
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _assert_no_forbidden_keys(obj: Any, *, reject_qrels_key: bool = False) -> None:
    """Recursively reject forbidden schema keys (and optionally `qrels` keys) in any dict."""
    if isinstance(obj, dict):
        keys = set(obj.keys())
        forbidden = keys & FORBIDDEN_FIELDS
        if forbidden:
            raise ValueError(f"Payload contains forbidden fields: {sorted(forbidden)}")
        if reject_qrels_key:
            qrels_hits = {k for k in keys if str(k).lower() in {"qrels", "qrels_by_subset"}}
            if qrels_hits:
                raise ValueError(f"Refusing payload containing qrels keys: {sorted(qrels_hits)}")
        for value in obj.values():
            _assert_no_forbidden_keys(value, reject_qrels_key=reject_qrels_key)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_forbidden_keys(item, reject_qrels_key=reject_qrels_key)


def _canonical_json_bytes(
    payload: Any,
    *,
    sort_keys: bool = True,
    reject_qrels_key: bool = False,
) -> bytes:
    """Serialize payload as canonical UTF-8 JSON rejecting NaN/Inf and forbidden keys."""
    _assert_no_forbidden_keys(payload, reject_qrels_key=reject_qrels_key)
    return (
        json.dumps(
            payload,
            indent=2,
            sort_keys=sort_keys,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _write_json_new(
    path: Path,
    payload: Any,
    *,
    reject_qrels_key: bool = False,
) -> bytes:
    """Write canonical JSON create-once (`xb`); raises FileExistsError if destination exists."""
    target = Path(path)
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = _canonical_json_bytes(payload, sort_keys=True, reject_qrels_key=reject_qrels_key)
    with target.open("xb") as handle:
        handle.write(raw)
    return raw


def _write_json_atomic(
    path: Path,
    payload: Any,
    *,
    reject_qrels_key: bool = False,
) -> bytes:
    """Atomically write canonical UTF-8 JSON rejecting NaN/Inf and forbidden keys."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = _canonical_json_bytes(payload, sort_keys=True, reject_qrels_key=reject_qrels_key)
    tmp = target.with_name(f"{target.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, target)
    return raw


def _validate_finite_real(value: Any, name: str) -> float:
    """Validate that `value` is a finite real number (excluding bool)."""
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def parse_qrels_allow_list(
    rows: Sequence[dict[str, Any]],
    *,
    version: str,
) -> dict[str, dict[str, float]]:
    """Extract strictly `{query_id, corpus_id, score}` from V2/V3 qrels rows."""
    if version not in {"v2", "v3"}:
        raise ValueError(f"Unsupported qrels version: {version!r}")

    qrels: dict[str, dict[str, float]] = {}
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"qrels row {idx} must be a dict, got {type(row).__name__}")

        if version == "v2":
            raw_qid = row["query-id"] if "query-id" in row else row.get("query_id")
            raw_cid = row["corpus-id"] if "corpus-id" in row else row.get("corpus_id")
        else:
            raw_qid = row.get("query_id")
            raw_cid = row.get("corpus_id")

        qid = "" if raw_qid is None else str(raw_qid).strip()
        cid = "" if raw_cid is None else str(raw_cid).strip()
        if not qid:
            raise ValueError(f"qrels row {idx} missing or empty query_id")
        if not cid:
            raise ValueError(f"qrels row {idx} (query_id={qid!r}) missing or empty corpus_id")

        if "score" not in row:
            raise ValueError(f"qrels row {idx} ({qid!r}, {cid!r}) missing 'score'")
        score = _validate_finite_real(row["score"], f"qrels[{qid!r}][{cid!r}]")
        if score < 0.0:
            raise ValueError(f"Negative qrels score {score} for ({qid!r}, {cid!r})")

        q_map = qrels.setdefault(qid, {})
        if cid in q_map and not math.isclose(q_map[cid], score, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(
                f"Conflicting duplicate qrels score for ({qid!r}, {cid!r}): {q_map[cid]} vs {score}"
            )
        q_map[cid] = score
    return qrels


def _load_qrels_parquet_dir(qrels_dir: Path, *, version: str) -> dict[str, dict[str, float]]:
    """Read only allow-listed columns from HF qrels parquet shards and sanitize via allow-list."""
    import pyarrow.parquet as pq

    base = Path(qrels_dir)
    shards = sorted(base.glob("*.parquet"))
    if not shards and (base / "qrels").is_dir():
        shards = sorted((base / "qrels").glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No .parquet qrels shards found under {base}")

    rows: list[dict[str, Any]] = []
    candidate_cols = ("query_id", "query-id", "corpus_id", "corpus-id", "score")
    for shard in shards:
        pf = pq.ParquetFile(shard)
        schema_names = set(pf.schema_arrow.names)
        selected = [col for col in candidate_cols if col in schema_names]
        if "score" not in schema_names or len(selected) < 3:
            raise ValueError(
                f"Qrels parquet {shard} missing allow-listed columns; found {sorted(schema_names)}"
            )
        for batch in pf.iter_batches(batch_size=512, columns=selected):
            rows.extend(batch.to_pylist())
    return parse_qrels_allow_list(rows, version=version)


def _load_json_file(path: Path, label: str) -> Any:
    """Load UTF-8 JSON file, raising FileNotFoundError with context if absent."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Missing {label} file: {target}")
    return json.loads(target.read_bytes().decode("utf-8"))


def lock_policy(
    training_summary_path: Path,
    audit_path: Path,
    manifest_path: Path,
    stage1_summary_path: Path,
    out_path: Path,
) -> dict[str, Any]:
    """Lock trained static weights and Tuned/Shared-recipe policy before opening qrels."""
    train_summary = _load_json_file(training_summary_path, "training summary")
    audit = _load_json_file(audit_path, "overlap audit")
    manifest = _load_json_file(manifest_path, "locked manifest")
    stage1_summary = _load_json_file(stage1_summary_path, "stage1 summary")

    for name, payload in (
        ("training_summary", train_summary),
        ("audit", audit),
        ("manifest", manifest),
        ("stage1_summary", stage1_summary),
    ):
        _assert_no_forbidden_keys(payload, reject_qrels_key=True)
        if not isinstance(payload, dict):
            raise ValueError(f"{name} must be a JSON object")

    if audit.get("qrels_read") is not False:
        raise ValueError("audit payload must certify qrels_read == False")
    if manifest.get("qrels_read") is not False:
        raise ValueError("manifest payload must certify qrels_read == False")
    if train_summary.get("qrels_confirmation_read") is True:
        raise ValueError("training summary indicates confirmation qrels were read")
    if stage1_summary.get("qrels_read") is True:
        raise ValueError("stage1 summary indicates qrels were read")

    if "trained_static" not in train_summary:
        raise ValueError("training summary missing 'trained_static'")

    tracks_raw = train_summary.get("tracks")
    if tracks_raw is None:
        tracks_raw = {t: train_summary[t] for t in TRACK_NAMES if t in train_summary}
    if not isinstance(tracks_raw, dict) or not all(t in tracks_raw for t in TRACK_NAMES):
        raise ValueError(f"training summary must define tracks {TRACK_NAMES}")

    manifest_subsets = manifest.get("subsets")
    if not isinstance(manifest_subsets, dict) or not manifest_subsets:
        raise ValueError("manifest missing non-empty 'subsets'")

    subset_locked_counts: dict[str, int] = {}
    stage1_subsets = stage1_summary.get("subsets", {})
    for slug in _ordered_subset_names(list(manifest_subsets.keys())):
        s_info = manifest_subsets[slug]
        count = int(s_info["locked_query_count"])
        subset_locked_counts[slug] = count
        if slug in stage1_subsets and "query_count" in stage1_subsets[slug]:
            s1_count = int(stage1_subsets[slug]["query_count"])
            if s1_count != count:
                raise ValueError(
                    f"Query count mismatch for {slug!r}: manifest={count} != stage1={s1_count}"
                )

    policy: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
        "qrels_confirmation_read": False,
        "qrels_test_read": False,
        "seeds": [int(s) for s in SEEDS],
        "models": list(MODEL_NAMES),
        "tracks": list(TRACK_NAMES),
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "tie_tol": TIE_TOL,
        "g3_magnitude_ref": G3_MAGNITUDE_REF,
        "trained_static": train_summary["trained_static"],
        "locked_tracks": {t: tracks_raw[t] for t in TRACK_NAMES},
        "subset_locked_counts": subset_locked_counts,
        "total_locked_queries": int(sum(subset_locked_counts.values())),
        "inputs_sha256": {
            "training_summary": _compute_sha256(training_summary_path),
            "audit": _compute_sha256(audit_path),
            "manifest": _compute_sha256(manifest_path),
            "stage1_summary": _compute_sha256(stage1_summary_path),
        },
    }
    if "val_clean_grid" in train_summary:
        policy["val_clean_grid"] = train_summary["val_clean_grid"]
    if "runs" in train_summary:
        policy["training_runs"] = train_summary["runs"]

    _write_json_atomic(out_path, policy, reject_qrels_key=True)
    return policy


def _extract_tracks_payload(raw_predictions: Any) -> dict[str, Any]:
    """Normalize prediction payload into `{track: {slug: {model: {seed: {qid: {pid: score}}}}}}`."""
    if not isinstance(raw_predictions, dict):
        raise ValueError("Predictions payload must be a JSON object")
    _assert_no_forbidden_keys(raw_predictions, reject_qrels_key=True)
    if "tracks" in raw_predictions:
        tracks = raw_predictions["tracks"]
    else:
        tracks = {t: raw_predictions[t] for t in TRACK_NAMES if t in raw_predictions}
    if not isinstance(tracks, dict) or not all(t in tracks for t in TRACK_NAMES):
        raise ValueError(f"Predictions must contain both tracks {TRACK_NAMES}")
    return {t: tracks[t] for t in TRACK_NAMES}


def _validate_and_normalize_subset_preds(
    subset_preds: Any,
    expected_qids: Sequence[str],
    *,
    label: str,
) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    """Validate all 5 models, 3 seeds, exact query coverage, and finite page scores."""
    if not isinstance(subset_preds, dict):
        raise ValueError(f"{label} must be a dict")
    expected_qset = set(expected_qids)
    missing_models = [m for m in MODEL_NAMES if m not in subset_preds]
    if missing_models:
        raise ValueError(f"{label} missing models: {missing_models}")

    normalized: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for model in MODEL_NAMES:
        m_preds = subset_preds[model]
        if not isinstance(m_preds, dict):
            raise ValueError(f"{label}[{model!r}] must be a dict")
        normalized[model] = {}
        for seed in SEEDS:
            seed_str = str(seed)
            if seed_str in m_preds:
                s_map = m_preds[seed_str]
            elif seed in m_preds:
                s_map = m_preds[seed]
            elif model == "trained_static" and "static" in m_preds:
                s_map = m_preds["static"]
            else:
                raise ValueError(f"{label}[{model!r}] missing seed {seed_str!r}")
            if not isinstance(s_map, dict) or set(s_map.keys()) != expected_qset:
                raise ValueError(
                    f"{label}[{model!r}][{seed_str!r}] query IDs do not match expected set "
                    f"(expected {len(expected_qset)}, got {len(s_map) if isinstance(s_map, dict) else 'non-dict'})"
                )
            norm_q: dict[str, dict[str, float]] = {}
            for qid in expected_qids:
                p_scores = s_map[qid]
                if not isinstance(p_scores, dict) or not p_scores:
                    raise ValueError(
                        f"{label}[{model!r}][{seed_str!r}][{qid!r}] must map non-empty page scores"
                    )
                norm_q[qid] = {
                    str(pid): _validate_finite_real(
                        val, f"{label}[{model}][{seed_str}][{qid}][{pid}]"
                    )
                    for pid, val in p_scores.items()
                }
            normalized[model][seed_str] = norm_q
    return normalized


def seal_predictions(
    predictions_path: Path,
    policy_path: Path,
    manifest_path: Path,
    out_sealed_predictions: Path,
    out_seal: Path,
) -> dict[str, Any]:
    """Canonically serialize & SHA-256 seal confirmation predictions create-once before qrels."""
    pred_dest = Path(out_sealed_predictions)
    seal_dest = Path(out_seal)
    if pred_dest.exists():
        raise FileExistsError(f"Refusing to overwrite existing sealed predictions: {pred_dest}")
    if seal_dest.exists():
        raise FileExistsError(f"Refusing to overwrite existing seal receipt: {seal_dest}")

    raw_predictions = _load_json_file(predictions_path, "raw predictions")
    policy = _load_json_file(policy_path, "frozen policy")
    manifest = _load_json_file(manifest_path, "locked manifest")

    if policy.get("qrels_confirmation_read") is not False:
        raise ValueError("Policy must certify qrels_confirmation_read == False")
    if manifest.get("qrels_read") is not False:
        raise ValueError("Manifest must certify qrels_read == False")

    tracks_raw = _extract_tracks_payload(raw_predictions)
    manifest_subsets = manifest.get("subsets", {})
    subsets = _ordered_subset_names(list(manifest_subsets.keys()))
    if not subsets:
        raise ValueError("Manifest has no subsets")

    normalized_tracks: dict[str, dict[str, Any]] = {}
    subset_locked_counts: dict[str, int] = {}
    namespaced_qids: list[str] = []

    for slug in subsets:
        q_entries = manifest_subsets[slug]["queries"]
        expected_qids = [str(entry["query_id"]) for entry in q_entries]
        subset_locked_counts[slug] = len(expected_qids)
        if len(expected_qids) != int(manifest_subsets[slug]["locked_query_count"]):
            raise ValueError(f"Manifest locked_query_count mismatch for {slug!r}")
        for entry in q_entries:
            namespaced_qids.append(f"{slug}::{entry['query_id']}")

    if len(set(namespaced_qids)) != len(namespaced_qids):
        raise ValueError("Duplicate namespaced query IDs across confirmation manifest")

    for track in TRACK_NAMES:
        t_preds = tracks_raw[track]
        if not isinstance(t_preds, dict) or set(t_preds.keys()) != set(subsets):
            raise ValueError(
                f"Predictions track {track!r} subsets {sorted(t_preds.keys()) if isinstance(t_preds, dict) else None} "
                f"do not match manifest subsets {subsets}"
            )
        normalized_tracks[track] = {}
        for slug in subsets:
            expected_qids = [str(entry["query_id"]) for entry in manifest_subsets[slug]["queries"]]
            normalized_tracks[track][slug] = _validate_and_normalize_subset_preds(
                t_preds[slug], expected_qids, label=f"predictions[{track}][{slug}]"
            )

    sealed_payload = {
        "schema_version": SCHEMA_VERSION,
        "qrels_read": False,
        "sealed_tracks": list(TRACK_NAMES),
        "models": list(MODEL_NAMES),
        "seeds": [int(s) for s in SEEDS],
        "subset_locked_counts": subset_locked_counts,
        "namespaced_query_ids": namespaced_qids,
        "tracks": normalized_tracks,
    }
    pred_bytes = _write_json_new(pred_dest, sealed_payload, reject_qrels_key=True)

    v2_slugs = [
        slug
        for slug in subsets
        if manifest_subsets[slug].get("version") == "v2" or slug in V2_SUBSET_SLUGS
    ]
    seal = {
        "schema_version": SCHEMA_VERSION,
        "qrels_read": False,
        "predictions_file": pred_dest.name,
        "predictions_sha256": _sha256_bytes(pred_bytes),
        "predictions_size_bytes": len(pred_bytes),
        "policy_file": Path(policy_path).name,
        "policy_sha256": _compute_sha256(policy_path),
        "manifest_file": Path(manifest_path).name,
        "manifest_sha256": _compute_sha256(manifest_path),
        "subset_locked_counts": subset_locked_counts,
        "total_locked_queries": int(sum(subset_locked_counts.values())),
        "v2_locked_queries": int(sum(subset_locked_counts[s] for s in v2_slugs)),
        "tracks": list(TRACK_NAMES),
        "models": list(MODEL_NAMES),
        "seeds": [int(s) for s in SEEDS],
        "sealed_utc": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
    }
    _write_json_new(seal_dest, seal, reject_qrels_key=True)
    return seal


def _mean_metrics_over_qids(
    per_query_metrics: dict[str, dict[str, float]],
    qids: Sequence[str],
) -> dict[str, float]:
    """Compute unweighted arithmetic mean over `qids` for each standard metric."""
    n = float(len(qids))
    if n <= 0.0:
        raise ValueError("Cannot average metrics over an empty query list")
    return {
        metric: float(sum(per_query_metrics[qid][metric] for qid in qids) / n)
        for metric in METRIC_NAMES
    }


def _weighted_subset_means(
    means_by_subset: dict[str, dict[str, dict[str, float]]],
    weights: dict[str, float],
) -> dict[str, dict[str, float]]:
    """Combine per-subset `{model: {metric: mean}}` linearly using `weights`."""
    subsets = list(weights.keys())
    return {
        model: {
            metric: float(
                sum(weights[slug] * means_by_subset[slug][model][metric] for slug in subsets)
            )
            for metric in METRIC_NAMES
        }
        for model in MODEL_NAMES
    }


def _weighted_seed_means(
    per_seed_means_by_subset: dict[str, dict[str, dict[str, dict[str, float]]]],
    weights: dict[str, float],
) -> dict[str, dict[str, dict[str, float]]]:
    """Combine per-subset `{model: {seed_str: {metric: mean}}}` linearly using `weights`."""
    subsets = list(weights.keys())
    return {
        model: {
            str(seed): {
                metric: float(
                    sum(
                        weights[slug] * per_seed_means_by_subset[slug][model][str(seed)][metric]
                        for slug in subsets
                    )
                )
                for metric in METRIC_NAMES
            }
            for seed in SEEDS
        }
        for model in MODEL_NAMES
    }


def _bootstrap_and_wtl_contrast(
    left_by_sub: dict[str, dict[str, dict[str, float]]],
    right_by_sub: dict[str, dict[str, dict[str, float]]],
    metric: str,
    subsets: Sequence[str],
    qids_by_subset: dict[str, list[str]],
    clusters_by_subset: dict[str, list[list[str]]],
    locked_counts: dict[str, int],
    v2_list: Sequence[str],
    *,
    draws: int,
    seed: int,
) -> dict[str, Any]:
    """Compute stratified cluster bootstrap and W/T/L for one metric delta mapping."""
    deltas_by_sub: dict[str, dict[str, float]] = {}
    deltas_pooled_flat: dict[str, float] = {}
    pooled_qids_ns: list[str] = []
    wtl_by_subset: dict[str, dict[str, int]] = {}

    for slug in subsets:
        qids = qids_by_subset[slug]
        d_sub = {
            qid: left_by_sub[slug][qid][metric] - right_by_sub[slug][qid][metric]
            for qid in qids
        }
        deltas_by_sub[slug] = d_sub
        wtl_by_subset[slug] = compute_wtl(d_sub, qids, tie_tol=TIE_TOL)
        for qid in qids:
            ns_qid = f"{slug}::{qid}"
            deltas_pooled_flat[ns_qid] = d_sub[qid]
            pooled_qids_ns.append(ns_qid)

    boot_all = stratified_cluster_bootstrap(
        deltas_by_sub,
        clusters_by_subset,
        locked_counts,
        draws=draws,
        seed=seed,
    )
    wtl_pooled = compute_wtl(deltas_pooled_flat, pooled_qids_ns, tie_tol=TIE_TOL)

    v2_boot_pooled: dict[str, Any] | None = None
    wtl_v2: dict[str, int] | None = None
    if v2_list:
        boot_v2 = stratified_cluster_bootstrap(
            {s: deltas_by_sub[s] for s in v2_list},
            {s: clusters_by_subset[s] for s in v2_list},
            {s: locked_counts[s] for s in v2_list},
            draws=draws,
            seed=seed,
        )
        v2_boot_pooled = boot_v2["pooled"]
        v2_qids_ns = [f"{s}::{q}" for s in v2_list for q in qids_by_subset[s]]
        wtl_v2 = compute_wtl(deltas_pooled_flat, v2_qids_ns, tie_tol=TIE_TOL)

    return {
        "pooled": boot_all["pooled"],
        "macro_equal": boot_all["macro_equal"],
        "v3_only": boot_all["by_subset"].get("finance_en"),
        "v2_pooled": v2_boot_pooled,
        "by_subset": boot_all["by_subset"],
        "wtl_pooled": wtl_pooled,
        "wtl_v2_pooled": wtl_v2,
        "wtl_by_subset": wtl_by_subset,
        "single_cluster_subsets": boot_all["single_cluster_subsets"],
        "pooled_ci_conditional_on_single_finance_cluster": boot_all[
            "pooled_ci_conditional_on_single_finance_cluster"
        ],
    }


def _evaluate_multiseed_tracks(
    tracks_preds: dict[str, dict[str, Any]],
    qids_by_subset: dict[str, list[str]],
    qrels_by_subset: dict[str, dict[str, dict[str, float]]],
    page_to_doc_by_subset: dict[str, dict[str, str]],
    *,
    v2_slugs: Sequence[str],
    graded: bool,
    draws: int,
    seed: int,
    compute_verdict: bool = True,
) -> dict[str, Any]:
    """Evaluate 5-row multi-seed metrics, stratified bootstrap CIs, ensemble block, and verdicts."""
    subsets = _ordered_subset_names(list(qids_by_subset.keys()))
    if not subsets:
        raise ValueError("Cannot evaluate empty subset mapping")

    locked_counts = {slug: len(qids_by_subset[slug]) for slug in subsets}
    total_queries = int(sum(locked_counts.values()))
    pooled_weights = {slug: float(locked_counts[slug] / total_queries) for slug in subsets}
    macro_weights = {slug: float(1.0 / len(subsets)) for slug in subsets}

    v2_list = [slug for slug in subsets if slug in set(v2_slugs)]
    v2_total = sum(locked_counts[slug] for slug in v2_list)
    v2_weights = (
        {slug: float(locked_counts[slug] / v2_total) for slug in v2_list}
        if v2_total > 0
        else {}
    )

    clusters_info: dict[str, dict[str, Any]] = {}
    clusters_by_subset: dict[str, list[list[str]]] = {}
    for slug in subsets:
        c_info = build_subset_clusters(
            qids_by_subset[slug],
            qrels_by_subset[slug],
            page_to_doc_by_subset[slug],
        )
        clusters_info[slug] = c_info
        clusters_by_subset[slug] = c_info["clusters"]

    cluster_counts_by_subset = {slug: clusters_info[slug]["cluster_count"] for slug in subsets}
    finance_k = cluster_counts_by_subset.get("finance_en", 6)

    tracks_out: dict[str, Any] = {}
    ensemble_out: dict[str, Any] = {}
    verdict_inputs: dict[str, dict[str, Any]] = {}

    for track in TRACK_NAMES:
        t_preds = tracks_preds[track]
        per_subset_primary: dict[str, Any] = {}
        per_subset_ensemble: dict[str, Any] = {}
        seed_avg_means_by_sub: dict[str, dict[str, dict[str, float]]] = {}
        per_seed_means_by_sub: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
        ens_means_by_sub: dict[str, dict[str, dict[str, float]]] = {}
        seed_avg_pq_by_sub: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
        per_seed_pq_by_sub: dict[str, dict[str, dict[str, dict[str, dict[str, float]]]]] = {}

        for slug in subsets:
            qids = qids_by_subset[slug]
            norm_preds = _validate_and_normalize_subset_preds(
                t_preds[slug], qids, label=f"tracks[{track}][{slug}]"
            )
            m_res = compute_multiseed_query_metrics(
                norm_preds, qrels_by_subset[slug], qids, graded=graded
            )

            per_seed_pq_by_sub[slug] = m_res["per_seed"]
            seed_avg_pq_by_sub[slug] = m_res["seed_averaged_per_query"]

            per_seed_means_by_sub[slug] = {
                model: {
                    str(s): _mean_metrics_over_qids(m_res["per_seed"][model][str(s)], qids)
                    for s in SEEDS
                }
                for model in MODEL_NAMES
            }
            seed_avg_means_by_sub[slug] = {
                model: _mean_metrics_over_qids(m_res["seed_averaged_per_query"][model], qids)
                for model in MODEL_NAMES
            }
            ens_means_by_sub[slug] = {
                model: _mean_metrics_over_qids(m_res["ensemble_score_averaged"][model], qids)
                for model in MODEL_NAMES
            }

            per_subset_primary[slug] = {
                "locked_queries": int(len(qids)),
                "clusters": clusters_info[slug],
                "per_seed_means": per_seed_means_by_sub[slug],
                "seed_averaged_means": seed_avg_means_by_sub[slug],
                "seed_averaged_per_query": m_res["seed_averaged_per_query"],
                "per_seed_per_query": m_res["per_seed"],
            }
            per_subset_ensemble[slug] = {
                "locked_queries": int(len(qids)),
                "means": ens_means_by_sub[slug],
                "per_query": m_res["ensemble_score_averaged"],
            }

        pooled_seed_avg_means = _weighted_subset_means(seed_avg_means_by_sub, pooled_weights)
        macro_seed_avg_means = _weighted_subset_means(seed_avg_means_by_sub, macro_weights)
        pooled_per_seed_means = _weighted_seed_means(per_seed_means_by_sub, pooled_weights)
        v2_pooled_seed_avg_means = (
            _weighted_subset_means(seed_avg_means_by_sub, v2_weights) if v2_weights else None
        )
        v2_per_seed_means = (
            _weighted_seed_means(per_seed_means_by_sub, v2_weights) if v2_weights else None
        )

        ens_pooled_means = _weighted_subset_means(ens_means_by_sub, pooled_weights)
        ens_macro_means = _weighted_subset_means(ens_means_by_sub, macro_weights)
        ens_v2_means = _weighted_subset_means(ens_means_by_sub, v2_weights) if v2_weights else None

        contrasts_out: dict[str, Any] = {}
        ens_contrasts_out: dict[str, Any] = {}
        verdict_contrasts: dict[str, Any] = {}
        verdict_bonferroni: dict[str, Any] = {}

        for c_label, left_m, right_m in PRIMARY_CONTRASTS:
            c_metrics: dict[str, Any] = {}
            c_ens_metrics: dict[str, Any] = {}

            for metric in METRIC_NAMES:
                summary = _bootstrap_and_wtl_contrast(
                    {slug: seed_avg_pq_by_sub[slug][left_m] for slug in subsets},
                    {slug: seed_avg_pq_by_sub[slug][right_m] for slug in subsets},
                    metric,
                    subsets,
                    qids_by_subset,
                    clusters_by_subset,
                    locked_counts,
                    v2_list,
                    draws=draws,
                    seed=seed,
                )
                per_seed_detail: dict[str, Any] | None = None
                if metric == "ndcg10":
                    per_seed_detail = {}
                    for s_obj in SEEDS:
                        s_str = str(s_obj)
                        s_summary = _bootstrap_and_wtl_contrast(
                            {slug: per_seed_pq_by_sub[slug][left_m][s_str] for slug in subsets},
                            {slug: per_seed_pq_by_sub[slug][right_m][s_str] for slug in subsets},
                            metric,
                            subsets,
                            qids_by_subset,
                            clusters_by_subset,
                            locked_counts,
                            v2_list,
                            draws=draws,
                            seed=seed,
                        )
                        per_seed_detail[s_str] = {
                            "pooled": s_summary["pooled"],
                            "macro_equal": s_summary["macro_equal"],
                            "v2_pooled": s_summary["v2_pooled"],
                            "by_subset": s_summary["by_subset"],
                            "wtl_pooled": s_summary["wtl_pooled"],
                            "wtl_v2_pooled": s_summary["wtl_v2_pooled"],
                            "wtl_by_subset": s_summary["wtl_by_subset"],
                        }

                summary["per_seed"] = per_seed_detail
                c_metrics[metric] = summary

                c_ens_metrics[metric] = {
                    "pooled_delta": float(
                        ens_pooled_means[left_m][metric] - ens_pooled_means[right_m][metric]
                    ),
                    "macro_equal_delta": float(
                        ens_macro_means[left_m][metric] - ens_macro_means[right_m][metric]
                    ),
                    "v3_only_delta": (
                        float(
                            ens_means_by_sub["finance_en"][left_m][metric]
                            - ens_means_by_sub["finance_en"][right_m][metric]
                        )
                        if "finance_en" in ens_means_by_sub
                        else None
                    ),
                    "v2_pooled_delta": (
                        float(ens_v2_means[left_m][metric] - ens_v2_means[right_m][metric])
                        if ens_v2_means is not None
                        else None
                    ),
                    "by_subset_delta": {
                        slug: float(
                            ens_means_by_sub[slug][left_m][metric]
                            - ens_means_by_sub[slug][right_m][metric]
                        )
                        for slug in subsets
                    },
                }

            contrasts_out[c_label] = c_metrics
            ens_contrasts_out[c_label] = c_ens_metrics

            ndcg_block = c_metrics["ndcg10"]
            seed_delta_means_pooled = {
                str(s): float(
                    pooled_per_seed_means[left_m][str(s)]["ndcg10"]
                    - pooled_per_seed_means[right_m][str(s)]["ndcg10"]
                )
                for s in SEEDS
            }
            seed_delta_means_v2 = (
                {
                    str(s): float(
                        v2_per_seed_means[left_m][str(s)]["ndcg10"]
                        - v2_per_seed_means[right_m][str(s)]["ndcg10"]
                    )
                    for s in SEEDS
                }
                if v2_per_seed_means is not None
                else None
            )
            eff_finance_k = finance_k if ("finance_en" in subsets and v2_list) else max(2, finance_k)
            pass_ci95 = evaluate_contrast_pass(
                ndcg_block["pooled"],
                seed_delta_means_pooled,
                v2_pooled_summary=ndcg_block["v2_pooled"] if v2_list else None,
                v2_per_seed_means=seed_delta_means_v2 if v2_list else None,
                finance_k=eff_finance_k,
                ci_key="ci95",
            )
            verdict_contrasts[c_label] = pass_ci95
            if right_m == "trained_static":
                verdict_bonferroni[c_label] = evaluate_contrast_pass(
                    ndcg_block["pooled"],
                    seed_delta_means_pooled,
                    v2_pooled_summary=ndcg_block["v2_pooled"] if v2_list else None,
                    v2_per_seed_means=seed_delta_means_v2 if v2_list else None,
                    finance_k=eff_finance_k,
                    ci_key="ci975",
                )

        verdict_inputs[track] = {
            "contrasts": verdict_contrasts,
            "bonferroni_static": verdict_bonferroni,
        }
        tracks_out[track] = {
            "pooled_means": pooled_seed_avg_means,
            "pooled_per_seed_means": pooled_per_seed_means,
            "macro_equal_means": macro_seed_avg_means,
            "v3_only_means": seed_avg_means_by_sub.get("finance_en"),
            "v2_pooled_means": v2_pooled_seed_avg_means,
            "v2_pooled_per_seed_means": v2_per_seed_means,
            "per_subset": per_subset_primary,
            "contrasts": contrasts_out,
            "contrast_evaluations": verdict_contrasts,
            "bonferroni_static_evaluations": verdict_bonferroni,
        }
        ensemble_out[track] = {
            "note": "3-seed score-averaged ensemble (strictly separate from primary seed-averaged metrics)",
            "pooled_means": ens_pooled_means,
            "macro_equal_means": ens_macro_means,
            "v3_only_means": ens_means_by_sub.get("finance_en"),
            "v2_pooled_means": ens_v2_means,
            "per_subset": per_subset_ensemble,
            "contrasts": ens_contrasts_out,
        }

    verdict = classify_verdict(verdict_inputs) if compute_verdict else None
    return {
        "subsets": subsets,
        "locked_queries_by_subset": locked_counts,
        "total_locked_queries": total_queries,
        "cluster_counts_by_subset": cluster_counts_by_subset,
        "pooled_ci_conditional_on_single_finance_cluster": (
            cluster_counts_by_subset.get("finance_en") == 1
        ),
        "tracks": tracks_out,
        "ensemble_score_averaged": ensemble_out,
        "verdict": verdict,
    }


def open_confirmation(
    sealed_predictions_path: Path,
    seal_path: Path,
    policy_path: Path,
    manifest_path: Path,
    audit_path: Path,
    qrels_by_subset: dict[str, dict[str, dict[str, float]]],
    page_to_doc_by_subset: dict[str, dict[str, str]],
    out_path: Path,
    *,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Verify SHA-256 seal & UTC order, open confirmation qrels once, and write create-once JSON."""
    out_file = Path(out_path)
    if out_file.exists():
        raise FileExistsError(f"Refusing to overwrite existing confirmation results: {out_file}")

    seal = _load_json_file(seal_path, "seal")
    if not isinstance(seal, dict):
        raise ValueError("Seal payload must be a JSON object")
    if seal.get("qrels_read") is not False:
        raise ValueError("Seal indicates qrels were read before sealing")

    sealed_utc_raw = seal.get("sealed_utc")
    if not isinstance(sealed_utc_raw, str) or not sealed_utc_raw.strip():
        raise ValueError("Seal missing valid 'sealed_utc'")
    sealed_dt = datetime.fromisoformat(sealed_utc_raw)
    if sealed_dt.tzinfo is None:
        raise ValueError(f"sealed_utc must be timezone-aware UTC, got {sealed_utc_raw!r}")
    opened_dt = datetime.now(timezone.utc)
    if sealed_dt >= opened_dt:
        raise ValueError(
            f"Invalid seal timestamp order: sealed_utc ({sealed_utc_raw}) >= opened_utc ({opened_dt.isoformat()})"
        )

    pred_file = Path(sealed_predictions_path)
    if not pred_file.is_file():
        raise FileNotFoundError(f"Missing sealed predictions file: {pred_file}")
    pred_bytes = pred_file.read_bytes()
    pred_sha = _sha256_bytes(pred_bytes)
    if seal.get("predictions_sha256") != pred_sha:
        raise ValueError(
            f"Sealed predictions SHA-256 mismatch: seal={seal.get('predictions_sha256')} != actual={pred_sha}"
        )
    if seal.get("predictions_size_bytes") != len(pred_bytes):
        raise ValueError(
            f"Sealed predictions size mismatch: seal={seal.get('predictions_size_bytes')} != actual={len(pred_bytes)}"
        )

    policy_sha = _compute_sha256(policy_path)
    if seal.get("policy_sha256") != policy_sha:
        raise ValueError(
            f"Policy SHA-256 mismatch: seal={seal.get('policy_sha256')} != actual={policy_sha}"
        )
    if "manifest_sha256" in seal:
        manifest_sha = _compute_sha256(manifest_path)
        if seal["manifest_sha256"] != manifest_sha:
            raise ValueError(
                f"Manifest SHA-256 mismatch: seal={seal['manifest_sha256']} != actual={manifest_sha}"
            )

    policy = _load_json_file(policy_path, "frozen policy")
    manifest = _load_json_file(manifest_path, "locked manifest")
    audit = _load_json_file(audit_path, "overlap audit")
    if policy.get("qrels_confirmation_read") is not False:
        raise ValueError("Policy indicates confirmation qrels were already read")
    if manifest.get("qrels_read") is not False or audit.get("qrels_read") is not False:
        raise ValueError("Manifest or audit indicates qrels were read before opening")

    predictions_payload = json.loads(pred_bytes.decode("utf-8"))
    tracks_preds = _extract_tracks_payload(predictions_payload)

    manifest_subsets = manifest.get("subsets", {})
    subsets = _ordered_subset_names(list(manifest_subsets.keys()))
    if set(qrels_by_subset.keys()) != set(subsets):
        raise ValueError(
            f"qrels_by_subset keys {sorted(qrels_by_subset.keys())} != manifest subsets {subsets}"
        )
    if set(page_to_doc_by_subset.keys()) != set(subsets):
        raise ValueError(
            f"page_to_doc_by_subset keys {sorted(page_to_doc_by_subset.keys())} != manifest subsets {subsets}"
        )
    if seal.get("subset_locked_counts") != {
        s: int(manifest_subsets[s]["locked_query_count"]) for s in subsets
    }:
        raise ValueError("Seal subset_locked_counts disagrees with manifest")

    qids_by_subset: dict[str, list[str]] = {}
    affected_by_subset: dict[str, list[str]] = {}
    no_pos_by_subset: dict[str, list[str]] = {}
    unaffected_by_subset: dict[str, list[str]] = {}
    v2_slugs: list[str] = []

    for slug in subsets:
        s_manifest = manifest_subsets[slug]
        if s_manifest.get("version") == "v2" or slug in V2_SUBSET_SLUGS:
            v2_slugs.append(slug)
        locked_qids = [str(entry["query_id"]) for entry in s_manifest["queries"]]
        qids_by_subset[slug] = locked_qids

        ex_docs = set(audit.get("excluded_doc_ids", {}).get(slug, [])) | set(
            s_manifest.get("excluded_doc_ids", [])
        )
        ex_pages = set(audit.get("excluded_page_ids", {}).get(slug, [])) | set(
            s_manifest.get("excluded_page_ids", [])
        )
        p2d = page_to_doc_by_subset[slug]
        ex_pages |= {pid for pid, did in p2d.items() if did in ex_docs}

        qrels_sub = qrels_by_subset[slug]
        affected: list[str] = []
        no_pos: list[str] = []
        unaffected: list[str] = []

        for qid in locked_qids:
            q_qrels = qrels_sub.get(qid, {})
            positives = []
            for pid, raw_grade in q_qrels.items():
                grade = _validate_finite_real(raw_grade, f"qrels[{slug}][{qid}][{pid}]")
                if grade < 0.0:
                    raise ValueError(f"Negative qrels score {grade} in ({slug}, {qid}, {pid})")
                if grade > 0.0:
                    positives.append(pid)
            if not positives:
                no_pos.append(qid)
            elif any(pid in ex_pages for pid in positives):
                affected.append(qid)
            else:
                unaffected.append(qid)

        affected_by_subset[slug] = sorted(affected, key=lambda q: q.encode("utf-8"))
        no_pos_by_subset[slug] = sorted(no_pos, key=lambda q: q.encode("utf-8"))
        unaffected_by_subset[slug] = unaffected

    eval_res = _evaluate_multiseed_tracks(
        tracks_preds,
        qids_by_subset,
        qrels_by_subset,
        page_to_doc_by_subset,
        v2_slugs=v2_slugs,
        graded=True,
        draws=draws,
        seed=seed,
        compute_verdict=True,
    )

    any_exclusion_or_empty = any(affected_by_subset.values()) or any(no_pos_by_subset.values())
    sensitivity_block: dict[str, Any] | None = None
    if any_exclusion_or_empty:
        sens_subsets = [slug for slug in subsets if unaffected_by_subset[slug]]
        if sens_subsets:
            unaffected_sets = {slug: set(unaffected_by_subset[slug]) for slug in sens_subsets}
            sens_tracks = {
                track: {
                    slug: {
                        model: {
                            seed_key: {
                                qid: q_scores
                                for qid, q_scores in seed_map.items()
                                if qid in unaffected_sets[slug]
                            }
                            for seed_key, seed_map in model_map.items()
                        }
                        for model, model_map in tracks_preds[track][slug].items()
                    }
                    for slug in sens_subsets
                }
                for track in TRACK_NAMES
            }
            sens_eval = _evaluate_multiseed_tracks(
                sens_tracks,
                {slug: unaffected_by_subset[slug] for slug in sens_subsets},
                {slug: qrels_by_subset[slug] for slug in sens_subsets},
                {slug: page_to_doc_by_subset[slug] for slug in sens_subsets},
                v2_slugs=[slug for slug in sens_subsets if slug in set(v2_slugs)],
                graded=True,
                draws=draws,
                seed=seed,
                compute_verdict=True,
            )
            sensitivity_block = {
                "label": "answerable_unaffected_queries",
                "evaluated_query_ids_by_subset": {
                    slug: unaffected_by_subset[slug] for slug in subsets
                },
                "query_counts_by_subset": {
                    slug: len(unaffected_by_subset[slug]) for slug in subsets
                },
                "total_queries": int(sum(len(unaffected_by_subset[slug]) for slug in subsets)),
                "tracks": sens_eval["tracks"],
                "ensemble_score_averaged": sens_eval["ensemble_score_averaged"],
                "verdict": sens_eval["verdict"],
            }
        else:
            sensitivity_block = {
                "label": "answerable_unaffected_queries",
                "evaluated_query_ids_by_subset": {slug: [] for slug in subsets},
                "query_counts_by_subset": {slug: 0 for slug in subsets},
                "total_queries": 0,
                "tracks": {},
                "ensemble_score_averaged": {},
                "verdict": None,
            }

    qrels_canonical = _canonical_json_bytes(
        {
            slug: {qid: qrels_by_subset[slug].get(qid, {}) for qid in sorted(qids_by_subset[slug])}
            for slug in subsets
        },
        sort_keys=True,
    )
    opened_utc = opened_dt.isoformat(timespec="microseconds")

    result = {
        "schema_version": SCHEMA_VERSION,
        "dataset": "confirmation_4_subset_en",
        "graded": True,
        "bootstrap_draws": int(draws),
        "bootstrap_seed": int(seed),
        "seeds": [int(s) for s in SEEDS],
        "models": list(MODEL_NAMES),
        "subsets": eval_res["subsets"],
        "locked_queries_by_subset": eval_res["locked_queries_by_subset"],
        "total_locked_queries": eval_res["total_locked_queries"],
        "cluster_counts_by_subset": eval_res["cluster_counts_by_subset"],
        "finance_en_clusters": eval_res["cluster_counts_by_subset"].get("finance_en"),
        "pooled_ci_conditional_on_single_finance_cluster": eval_res[
            "pooled_ci_conditional_on_single_finance_cluster"
        ],
        "queries_affected_by_doc_exclusion": affected_by_subset,
        "queries_affected_by_doc_exclusion_count": int(
            sum(len(v) for v in affected_by_subset.values())
        ),
        "queries_without_positive": no_pos_by_subset,
        "queries_without_positive_count": int(sum(len(v) for v in no_pos_by_subset.values())),
        "answerable_unaffected_queries": sensitivity_block,
        "predictions_sha256": pred_sha,
        "policy_sha256": policy_sha,
        "qrels_sha256": _sha256_bytes(qrels_canonical),
        "seal": seal,
        "sealed_utc": sealed_utc_raw,
        "opened_utc": opened_utc,
        "tracks": eval_res["tracks"],
        "ensemble_score_averaged": eval_res["ensemble_score_averaged"],
        "verdict": eval_res["verdict"],
    }
    _write_json_new(out_file, result)
    return result


def evaluate_diagnostic(
    predictions_by_track: dict[str, Any],
    qrels_by_subset: dict[str, dict[str, dict[str, float]]],
    page_to_doc_by_subset: dict[str, dict[str, str]],
    *,
    graded: bool,
    dataset_name: str,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Evaluate 5-row multi-seed diagnostics (ViDoSeek test_clean or Phase-1 ViDoRe V3)."""
    if not str(dataset_name).strip():
        raise ValueError("dataset_name must be non-empty")
    tracks_preds = _extract_tracks_payload(predictions_by_track)
    subsets = _ordered_subset_names(list(qrels_by_subset.keys()))
    if set(page_to_doc_by_subset.keys()) != set(subsets):
        raise ValueError(
            f"page_to_doc_by_subset keys {sorted(page_to_doc_by_subset.keys())} != qrels subsets {subsets}"
        )

    qids_by_subset = {
        slug: sorted(qrels_by_subset[slug].keys(), key=lambda q: q.encode("utf-8"))
        for slug in subsets
    }
    eval_res = _evaluate_multiseed_tracks(
        tracks_preds,
        qids_by_subset,
        qrels_by_subset,
        page_to_doc_by_subset,
        v2_slugs=[],
        graded=graded,
        draws=draws,
        seed=seed,
        compute_verdict=True,
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "diagnostic_only": True,
        "dataset": str(dataset_name),
        "graded": bool(graded),
        "bootstrap_draws": int(draws),
        "bootstrap_seed": int(seed),
        "seeds": [int(s) for s in SEEDS],
        "models": list(MODEL_NAMES),
        "subsets": eval_res["subsets"],
        "locked_queries_by_subset": eval_res["locked_queries_by_subset"],
        "total_queries": eval_res["total_locked_queries"],
        "cluster_counts_by_subset": eval_res["cluster_counts_by_subset"],
        "tracks": eval_res["tracks"],
        "ensemble_score_averaged": eval_res["ensemble_score_averaged"],
        "verdict": eval_res["verdict"],
    }


def _load_page_to_doc_by_subset(
    subsets: Sequence[str],
    *,
    p2d_dir: Path | None,
    p2d_json: Path | None,
) -> dict[str, dict[str, str]]:
    """Load per-subset `{page_id: doc_id}` from directory layout or combined JSON."""
    if p2d_json is not None:
        raw = _load_json_file(p2d_json, "page_to_doc")
        if not isinstance(raw, dict):
            raise ValueError("page_to_doc JSON must be a dict")
        return {slug: {str(k): str(v) for k, v in raw[slug].items()} for slug in subsets}
    if p2d_dir is None:
        raise ValueError("Either --page-to-doc-dir or --page-to-doc-json is required")
    base = Path(p2d_dir)
    out: dict[str, dict[str, str]] = {}
    for slug in subsets:
        cand_a = base / slug / "page_to_doc.json"
        cand_b = base / f"{slug}.json"
        target = cand_a if cand_a.is_file() else cand_b
        raw = _load_json_file(target, f"page_to_doc[{slug}]")
        out[slug] = {str(k): str(v) for k, v in raw.items()}
    return out


def _cli_lock_policy(args: argparse.Namespace) -> int:
    policy = lock_policy(
        args.training_summary,
        args.audit,
        args.manifest,
        args.stage1_summary,
        args.out,
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "qrels_confirmation_read": policy["qrels_confirmation_read"],
                "total_locked_queries": policy["total_locked_queries"],
                "policy_sha256": _compute_sha256(args.out),
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
    return 0


def _cli_seal(args: argparse.Namespace) -> int:
    seal = seal_predictions(
        args.predictions,
        args.policy,
        args.manifest,
        args.out_pred,
        args.out_seal,
    )
    print(json.dumps(seal, indent=2, sort_keys=True, allow_nan=False))
    return 0


def _cli_open(args: argparse.Namespace) -> int:
    manifest = _load_json_file(args.manifest, "locked manifest")
    subsets = _ordered_subset_names(list(manifest["subsets"].keys()))

    if args.qrels_json is not None:
        raw_qrels = _load_json_file(args.qrels_json, "qrels json")
        qrels_by_subset = {
            slug: {
                str(qid): {str(pid): float(score) for pid, score in qmap.items()}
                for qid, qmap in raw_qrels[slug].items()
            }
            for slug in subsets
        }
    elif args.qrels_dir is not None:
        q_base = Path(args.qrels_dir)
        qrels_by_subset = {}
        for slug in subsets:
            version = str(
                manifest["subsets"][slug].get("version")
                or CONFIRMATION_SPECS[slug]["version"]
            )
            sub_dir = q_base / slug
            qrels_by_subset[slug] = _load_qrels_parquet_dir(sub_dir, version=version)
    else:
        raise ValueError("Either --qrels-dir or --qrels-json is required")

    page_to_doc_by_subset = _load_page_to_doc_by_subset(
        subsets, p2d_dir=args.page_to_doc_dir, p2d_json=args.page_to_doc_json
    )
    result = open_confirmation(
        args.sealed_predictions,
        args.seal,
        args.policy,
        args.manifest,
        args.audit,
        qrels_by_subset,
        page_to_doc_by_subset,
        args.out,
        draws=args.draws,
        seed=args.seed,
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "total_locked_queries": result["total_locked_queries"],
                "cluster_counts_by_subset": result["cluster_counts_by_subset"],
                "verdict": result["verdict"],
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
    return 0


def _cli_eval_diagnostic(args: argparse.Namespace) -> int:
    preds_raw = _load_json_file(args.predictions, "diagnostic predictions")
    qrels_raw = _load_json_file(args.qrels, "diagnostic qrels")
    p2d_raw = _load_json_file(args.page_to_doc, "diagnostic page_to_doc")

    tracks = _extract_tracks_payload(preds_raw)
    subset_keys = set(tracks[TRACK_NAMES[0]].keys())
    if set(qrels_raw.keys()) == subset_keys and set(p2d_raw.keys()) == subset_keys:
        qrels_by_subset = qrels_raw
        page_to_doc_by_subset = p2d_raw
    elif len(subset_keys) == 1:
        only_slug = next(iter(subset_keys))
        qrels_by_subset = {only_slug: qrels_raw}
        page_to_doc_by_subset = {only_slug: p2d_raw}
    else:
        raise ValueError(
            f"Cannot align diagnostic qrels/page_to_doc with prediction subsets {sorted(subset_keys)}"
        )

    result = evaluate_diagnostic(
        preds_raw,
        qrels_by_subset,
        page_to_doc_by_subset,
        graded=bool(args.graded),
        dataset_name=args.dataset_name,
        draws=args.draws,
        seed=args.seed,
    )
    _write_json_atomic(args.out, result)
    print(
        json.dumps(
            {
                "status": "ok",
                "dataset": result["dataset"],
                "total_queries": result["total_queries"],
                "cluster_counts_by_subset": result["cluster_counts_by_subset"],
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Multi-seed policy locker, SHA-256 sealer, create-once opener, and diagnostic evaluator."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_lock = sub.add_parser("lock-policy", help="Lock policy before reading confirmation qrels.")
    p_lock.add_argument("--training-summary", type=Path, required=True)
    p_lock.add_argument("--audit", type=Path, required=True)
    p_lock.add_argument("--manifest", type=Path, required=True)
    p_lock.add_argument("--stage1-summary", type=Path, required=True)
    p_lock.add_argument("--out", type=Path, required=True)
    p_lock.set_defaults(handler=_cli_lock_policy)

    p_seal = sub.add_parser("seal", help="SHA-256 seal predictions prior to qrels download.")
    p_seal.add_argument("--predictions", type=Path, required=True)
    p_seal.add_argument("--policy", type=Path, required=True)
    p_seal.add_argument("--manifest", type=Path, required=True)
    p_seal.add_argument("--out-pred", type=Path, required=True)
    p_seal.add_argument("--out-seal", type=Path, required=True)
    p_seal.set_defaults(handler=_cli_seal)

    p_open = sub.add_parser("open", help="Open confirmation qrels once and evaluate.")
    p_open.add_argument("--sealed-predictions", type=Path, required=True)
    p_open.add_argument("--seal", type=Path, required=True)
    p_open.add_argument("--policy", type=Path, required=True)
    p_open.add_argument("--manifest", type=Path, required=True)
    p_open.add_argument("--audit", type=Path, required=True)
    p_open.add_argument("--qrels-dir", type=Path, default=None)
    p_open.add_argument("--qrels-json", type=Path, default=None)
    p_open.add_argument("--page-to-doc-dir", type=Path, default=None)
    p_open.add_argument("--page-to-doc-json", type=Path, default=None)
    p_open.add_argument("--draws", type=int, default=BOOTSTRAP_DRAWS)
    p_open.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    p_open.add_argument("--out", type=Path, required=True)
    p_open.set_defaults(handler=_cli_open)

    p_diag = sub.add_parser("eval-diagnostic", help="Evaluate diagnostic split (test_clean or Phase-1 ViDoRe).")
    p_diag.add_argument("--dataset-name", type=str, required=True)
    p_diag.add_argument("--predictions", type=Path, required=True)
    p_diag.add_argument("--qrels", type=Path, required=True)
    p_diag.add_argument("--page-to-doc", type=Path, required=True)
    p_diag.add_argument("--graded", action=argparse.BooleanOptionalAction, default=False)
    p_diag.add_argument("--draws", type=int, default=BOOTSTRAP_DRAWS)
    p_diag.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    p_diag.add_argument("--out", type=Path, required=True)
    p_diag.set_defaults(handler=_cli_eval_diagnostic)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `lock-policy`, `seal`, `open`, and `eval-diagnostic`."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
