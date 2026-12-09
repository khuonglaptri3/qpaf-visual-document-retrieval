"""Modal CPU 5-row trainer (72 grid runs + trained static) and multi-dataset scorer (Qwen OFF)."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import tempfile
import time
import uuid
from numbers import Real
from pathlib import Path
from typing import Any, Iterable

import modal

VOLUME_NAME = "jev-khuong"
VOLUME_OUT_ROOT = "/jev/qpaf-qarf-multiseed-20261209"
PHASE1_VOLUME_ROOT = "/jev/controlled-ablation-20261209"
EXPECTED_RAW_SCORES_SHA256 = (
    "56d0c82efda9264c117611ddd7135fe2384b68a3ec60fbdfd80fb964c386622b"
)

SEEDS: tuple[int, ...] = (20260820, 20260821, 20260822)
TUNING_GRID: tuple[tuple[float, float], ...] = (
    (0.005, 0.0),
    (0.005, 1e-4),
    (0.01, 0.0),
    (0.01, 1e-4),
    (0.02, 0.0),
    (0.02, 1e-4),
)
CANONICAL_CONFIG: tuple[float, float] = (0.01, 0.0)
QUERY_LENGTH_CAP = 64

GATE_NAMES: tuple[str, ...] = ("qarf_v1", "qpaf_v1", "qarf_sa", "qpaf_sa")
MODEL_NAMES: tuple[str, ...] = ("trained_static", "qarf_v1", "qpaf_v1", "qarf_sa", "qpaf_sa")
TRACK_NAMES: tuple[str, ...] = ("tuned", "shared_recipe")
DEFAULT_PHASE1_SLUGS: tuple[str, ...] = ("hr", "pharmaceuticals", "industrial")
DEFAULT_CONFIRMATION_SLUGS: tuple[str, ...] = ("finance_en", "biomedical", "esg", "economics")
DIRECT_RETURN_LIMIT_BYTES = 20_000_000
DOWNLOAD_CHUNK_BYTES = 8_000_000

FORBIDDEN_FIELDS: frozenset[str] = frozenset(
    {
        "gpt-4o-reasoning",
        "raw_answers",
        "answer",
        "is-answerable",
        "summary",
        "content_type",
        "bounding_boxes",
        "query_types",
        "query_format",
        "query_generator",
    }
)


def _find_repo_root(start: Path) -> Path:
    """Locate repository root containing `requirements/m22-modal.lock` and `src/qpaf`."""
    for candidate in (start, *start.parents):
        if (candidate / "requirements" / "m22-modal.lock").is_file() and (
            candidate / "src" / "qpaf"
        ).is_dir():
            return candidate
    raise FileNotFoundError(f"Could not locate repo root from {start}")


HERE = Path(__file__).resolve().parent
if modal.is_local():
    _ROOT = _find_repo_root(HERE)
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install_from_requirements(str(_ROOT / "requirements" / "m22-modal.lock"))
        .pip_install("pyarrow==20.0.0", "pandas==2.2.3")
        .env(
            {
                "PYTHONPATH": "/root/src:/root",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
            }
        )
        .add_local_dir(
            str(_ROOT / "src" / "qpaf"),
            remote_path="/root/src/qpaf",
            ignore=["**/__pycache__", "**/*.pyc"],
        )
    )
else:
    image = modal.Image.debian_slim(python_version="3.11")

app = modal.App("qpaf-multiseed-train-eval-cpu-20261209")
weights = modal.Volume.from_name(VOLUME_NAME)


def _sha256_bytes(data: bytes) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def _verify_bytes_sha256(data: bytes, expected: str, label: str) -> str:
    """Verify SHA-256 digest of `data` matches `expected`, raising ValueError on mismatch."""
    actual = _sha256_bytes(data)
    if actual != expected.lower():
        raise ValueError(
            f"SHA-256 mismatch for {label}: expected {expected.lower()}, got {actual}"
        )
    return actual


def _assert_no_forbidden_keys(obj: Any, *, reject_qrels_key: bool = False) -> None:
    """Recursively reject forbidden schema keys (and optionally `qrels` keys) in any dict."""
    if isinstance(obj, dict):
        keys = set(obj.keys())
        overlap = keys & FORBIDDEN_FIELDS
        if overlap:
            raise ValueError(f"Payload contains forbidden fields: {sorted(overlap)}")
        if reject_qrels_key:
            qrels_hits = {k for k in keys if str(k).lower() in {"qrels", "qrels_by_subset"}}
            if qrels_hits:
                raise ValueError(f"Refusing payload containing qrels keys: {sorted(qrels_hits)}")
        for value in obj.values():
            _assert_no_forbidden_keys(value, reject_qrels_key=reject_qrels_key)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_forbidden_keys(item, reject_qrels_key=reject_qrels_key)


def _atomic_write_bytes(dest: Path, raw: bytes) -> None:
    """Atomically write bytes via sibling temp file and `os.replace`."""
    target = Path(dest)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, target)


def _write_json_atomic(path: Path, payload: Any, *, reject_qrels_key: bool = False) -> None:
    """Atomically write canonical UTF-8 JSON rejecting NaN/Inf and forbidden keys."""
    _assert_no_forbidden_keys(payload, reject_qrels_key=reject_qrels_key)
    raw = (
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    _atomic_write_bytes(path, raw)


def _validate_finite_real(value: Any, name: str) -> float:
    """Validate that `value` is a finite real number (excluding bool)."""
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def build_forbidden_id_set(
    *,
    test_clean_ids: Iterable[str] = (),
    phase1_query_ids: Iterable[str] = (),
    confirmation_query_ids: Iterable[str] = (),
) -> set[str]:
    """Assemble combined set of all test, diagnostic, and confirmation query IDs."""
    forbidden: set[str] = set()
    for source in (test_clean_ids, phase1_query_ids, confirmation_query_ids):
        for qid in source:
            clean = str(qid).strip()
            if clean:
                forbidden.add(clean)
    return forbidden


def assert_no_test_label_leak(
    qrels_train: dict[str, Any],
    qrels_val: dict[str, Any],
    forbidden_ids: set[str] | Iterable[str],
) -> None:
    """Refuse training if ANY test_clean, Phase-1 ViDoRe, or confirmation ID enters train/val qrels."""
    forbidden = {str(qid).strip() for qid in forbidden_ids if str(qid).strip()}
    train_overlap = sorted({str(qid).strip() for qid in qrels_train.keys()} & forbidden)
    if train_overlap:
        raise ValueError(
            f"Forbidden query ID(s) leaked into qrels_train: {train_overlap[:5]}"
        )
    val_overlap = sorted({str(qid).strip() for qid in qrels_val.keys()} & forbidden)
    if val_overlap:
        raise ValueError(
            f"Forbidden query ID(s) leaked into qrels_val: {val_overlap[:5]}"
        )


def _is_canonical_config(lr: float, wd: float) -> bool:
    """Return True if `(lr, wd)` matches canonical `(0.01, 0.0)` within float rounding."""
    return math.isclose(lr, CANONICAL_CONFIG[0], rel_tol=0.0, abs_tol=1e-12) and math.isclose(
        wd, CANONICAL_CONFIG[1], rel_tol=0.0, abs_tol=1e-12
    )


def select_best_grid_config(
    grid_val_scores: dict[tuple[float, float], dict[int, float]],
    *,
    tie_tol: float = 1e-12,
) -> tuple[float, float]:
    """Select config maximizing 3-seed mean `val_clean` nDCG@10 with deterministic tie-break."""
    if not isinstance(grid_val_scores, dict) or not grid_val_scores:
        raise ValueError("grid_val_scores must be a non-empty mapping")
    tol = _validate_finite_real(tie_tol, "tie_tol")
    if tol < 0.0:
        raise ValueError(f"tie_tol must be non-negative, got {tol}")

    means: dict[tuple[float, float], float] = {}
    for cfg, seed_map in grid_val_scores.items():
        if not isinstance(cfg, (tuple, list)) or len(cfg) != 2:
            raise ValueError(f"Grid key must be (lr, wd), got {cfg!r}")
        lr = _validate_finite_real(cfg[0], f"lr in {cfg!r}")
        wd = _validate_finite_real(cfg[1], f"wd in {cfg!r}")
        if not isinstance(seed_map, dict):
            raise ValueError(f"Seed score map for {cfg!r} must be a dict")
        norm_seeds = {int(k): _validate_finite_real(v, f"score[{cfg}][{k}]") for k, v in seed_map.items()}
        missing_seeds = [s for s in SEEDS if s not in norm_seeds]
        if missing_seeds:
            raise ValueError(f"Config {cfg!r} missing seeds {missing_seeds}")
        means[(lr, wd)] = float(sum(norm_seeds[s] for s in SEEDS) / len(SEEDS))

    best_mean = max(means.values())
    tied = [cfg for cfg, val in means.items() if (best_mean - val) <= tol]
    tied.sort(key=lambda cfg: (0 if _is_canonical_config(cfg[0], cfg[1]) else 1, cfg[0], cfg[1]))
    return tied[0]


def _config_key(lr: float, wd: float) -> tuple[float, float]:
    """Canonical float tuple key for `(lr, weight_decay)`."""
    return (float(lr), float(wd))


def build_training_grid_summary(
    *,
    trained_static: dict[str, Any],
    run_records: list[dict[str, Any]],
    raw_scores_sha256: str,
    qrels_train_sha256: str,
    qrels_val_sha256: str,
    splits_clean_sha256: str = "",
    cache_sha256s: dict[str, str] | None = None,
    torch_version: str = "",
    elapsed_seconds: float = 0.0,
) -> dict[str, Any]:
    """Assemble `training-grid-summary.json` matching `multiseed_engine.lock_policy`."""
    by_gate_cfg_seed: dict[str, dict[tuple[float, float], dict[int, dict[str, Any]]]] = {
        gate: {} for gate in GATE_NAMES
    }
    for row in run_records:
        gate = str(row["gate"])
        if gate not in by_gate_cfg_seed:
            raise ValueError(f"Unknown gate in run_records: {gate!r}")
        cfg = _config_key(row["lr"], row["weight_decay"])
        seed = int(row["seed"])
        by_gate_cfg_seed[gate].setdefault(cfg, {})[seed] = dict(row)

    val_clean_grid: dict[str, list[dict[str, Any]]] = {}
    tracks: dict[str, dict[str, Any]] = {"tuned": {}, "shared_recipe": {}}

    for gate in GATE_NAMES:
        cfg_scores_for_select: dict[tuple[float, float], dict[int, float]] = {}
        grid_entries: list[dict[str, Any]] = []
        for lr, wd in TUNING_GRID:
            cfg = _config_key(lr, wd)
            seed_rows = by_gate_cfg_seed[gate].get(cfg, {})
            if set(seed_rows.keys()) != set(SEEDS):
                raise ValueError(f"Gate {gate!r} config {cfg!r} missing seeds")
            cfg_scores_for_select[cfg] = {
                s: float(seed_rows[s]["val_clean_ndcg10"]) for s in SEEDS
            }
            mean_val = float(sum(cfg_scores_for_select[cfg][s] for s in SEEDS) / len(SEEDS))
            per_seed_info = {}
            for s in SEEDS:
                r = seed_rows[s]
                entry_s: dict[str, Any] = {
                    "val_clean_ndcg10": float(r["val_clean_ndcg10"]),
                    "state_dict_sha256": str(r["state_dict_sha256"]),
                }
                if "best_epoch" in r:
                    entry_s["best_epoch"] = int(r["best_epoch"])
                per_seed_info[str(s)] = entry_s
            grid_entries.append(
                {
                    "lr": float(lr),
                    "weight_decay": float(wd),
                    "mean_val_ndcg10": mean_val,
                    "per_seed": per_seed_info,
                }
            )
        val_clean_grid[gate] = grid_entries

        best_cfg = select_best_grid_config(cfg_scores_for_select)
        for track_name, chosen_cfg in (("tuned", best_cfg), ("shared_recipe", CANONICAL_CONFIG)):
            chosen_rows = by_gate_cfg_seed[gate][chosen_cfg]
            chosen_mean = float(
                sum(float(chosen_rows[s]["val_clean_ndcg10"]) for s in SEEDS) / len(SEEDS)
            )
            per_seed_track = {}
            for s in SEEDS:
                r = chosen_rows[s]
                item_s: dict[str, Any] = {
                    "val_clean_ndcg10": float(r["val_clean_ndcg10"]),
                    "state_dict_sha256": str(r["state_dict_sha256"]),
                }
                if "best_epoch" in r:
                    item_s["best_epoch"] = int(r["best_epoch"])
                per_seed_track[str(s)] = item_s
            tracks[track_name][gate] = {
                "lr": float(chosen_cfg[0]),
                "weight_decay": float(chosen_cfg[1]),
                "val_clean_mean_ndcg10": chosen_mean,
                "per_seed": per_seed_track,
            }

    sorted_runs = sorted(
        run_records,
        key=lambda r: (
            GATE_NAMES.index(str(r["gate"])),
            float(r["lr"]),
            float(r["weight_decay"]),
            int(r["seed"]),
        ),
    )
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "qrels_confirmation_read": False,
        "qrels_test_read": False,
        "seeds": [int(s) for s in SEEDS],
        "tuning_grid": [{"lr": float(lr), "weight_decay": float(wd)} for lr, wd in TUNING_GRID],
        "canonical_config": {
            "lr": float(CANONICAL_CONFIG[0]),
            "weight_decay": float(CANONICAL_CONFIG[1]),
        },
        "trained_static": trained_static,
        "tracks": tracks,
        "val_clean_grid": val_clean_grid,
        "runs": sorted_runs,
        "raw_scores_sha256": raw_scores_sha256,
        "qrels_train_sha256": qrels_train_sha256,
        "qrels_val_sha256": qrels_val_sha256,
        "splits_clean_sha256": splits_clean_sha256,
        "cache_sha256s": dict(cache_sha256s or {}),
        "torch": torch_version,
        "elapsed_seconds": float(elapsed_seconds),
    }
    _assert_no_forbidden_keys(payload, reject_qrels_key=True)
    return payload


def _parse_vidoseek_queries(raw_bytes: bytes) -> dict[str, str]:
    """Parse ViDoSeek queries from either `vidoseek.json` (`examples`) or `queries.json` map."""
    data = json.loads(raw_bytes.decode("utf-8"))
    if isinstance(data, dict) and isinstance(data.get("examples"), list):
        out: dict[str, str] = {}
        for ex in data["examples"]:
            if not isinstance(ex, dict):
                continue
            uid = str(ex.get("uid") or "").strip()
            qtext = str(ex.get("query") or "").strip()
            if uid and qtext:
                out[uid] = qtext
        if not out:
            raise ValueError("No valid examples parsed from vidoseek.json")
        return out
    if isinstance(data, dict) and data:
        return {str(k): str(v) for k, v in data.items()}
    raise ValueError("Unsupported ViDoSeek queries JSON format")


def _m24_config(seed: int, lr: float, weight_decay: float) -> dict[str, Any]:
    """Return exact M2.4/M5.3 linear FusionGate configuration for `(seed, lr, weight_decay)`."""
    return {
        "schema_version": 1,
        "experiment_id": "QPAF-M2_7-MTH-001",
        "data": {
            "schema": "qpaf_score_rows_v1",
            "max_candidates": 600,
            "positive_threshold": 1,
        },
        "features": {
            "schema": "qpaf13_v1",
            "query_length_cap": QUERY_LENGTH_CAP,
        },
        "gate": {
            "kind": "linear",
            "hidden_dim": 16,
            "temperature": 1.0,
        },
        "loss": {
            "name": "pairwise_logistic",
            "reduction": "query_mean",
        },
        "training": {
            "seed": int(seed),
            "epochs": 20,
            "batch_size": 16,
            "optimizer": "adam",
            "learning_rate": float(lr),
            "weight_decay": float(weight_decay),
            "max_grad_norm": 5.0,
        },
        "evaluation": {
            "selection_metric": "ndcg_at_10",
            "reload_tolerance": 1e-7,
        },
    }


def _records_to_lab_queries(records: list[Any], qrels: dict[str, dict[str, int]]) -> list[Any]:
    """Convert labeled M2.4 QueryRecords into UTF-8 sorted LabQuery instances."""
    from qpaf.lab.data import make_query, utf8_key

    queries = []
    for rec in records:
        pages = list(rec.page_ids)
        relevant = {page for page, rel in qrels[rec.query_id].items() if int(rel) >= 1}
        queries.append(
            make_query(
                rec.query_id,
                rec.text,
                pages,
                rec.raw_scores,
                {p: p for p in pages},
                relevant,
                rec.relevant_total,
            )
        )
    return sorted(queries, key=lambda q: utf8_key(q.query_id))


def _state_dict_to_json(model: Any) -> dict[str, Any]:
    """Serialize PyTorch model parameters and buffers as pure Python float lists."""
    return {k: v.detach().cpu().tolist() for k, v in model.state_dict().items()}


def _score_static_for_lab(lab_queries: list[Any], anchor: list[float]) -> dict[str, dict[str, float]]:
    """Score label-free LabQueries using the fitted static anchor."""
    import numpy as np
    from qpaf.lab.rerank import minmax

    anchor_arr = np.asarray(anchor, dtype=np.float64)
    out: dict[str, dict[str, float]] = {}
    for q in lab_queries:
        st_arr = minmax(q.raw) @ anchor_arr
        out[q.query_id] = {
            pid: float(val) for pid, val in zip(q.page_ids, st_arr.tolist(), strict=True)
        }
    return out


def _score_sa_for_lab(
    lab_queries: list[Any],
    sa_model: Any,
    mean: Any,
    std: Any,
    variant: Any,
) -> dict[str, dict[str, float]]:
    """Score label-free LabQueries with a trained LabGate (`qarf_sa` or `qpaf_sa`)."""
    from qpaf.lab.rerank_stack import page_scores
    from qpaf.lab.train import prepare

    out: dict[str, dict[str, float]] = {}
    for start in range(0, len(lab_queries), 500):
        block = lab_queries[start : start + 500]
        prepared = prepare(block, variant, QUERY_LENGTH_CAP)
        scores_list = page_scores(sa_model, prepared, mean, std)
        for q, arr in zip(block, scores_list, strict=True):
            out[q.query_id] = {
                pid: float(val) for pid, val in zip(q.page_ids, arr.tolist(), strict=True)
            }
    return out


def _score_m24_v1(model: Any, records: list[Any]) -> dict[str, dict[str, float]]:
    """Score M2.4 QueryRecords with a FusionGate model into `{qid: {pid: score}}`."""
    from qpaf.m24.evaluator import predict

    preds = predict(model, records, batch_size=16, query_length_cap=QUERY_LENGTH_CAP)
    return {
        row["query_id"]: {
            pid: float(val) for pid, val in zip(row["page_ids"], row["scores"], strict=True)
        }
        for row in preds
    }


def _resolve_stage1_cache_path(base_root: Path, slug: str, *, is_phase1: bool) -> Path:
    """Resolve `stage1_cache.json.gz` path for Phase-1 (`vidore_v3_<slug>`) or Mục 3 subsets."""
    candidates = (
        [base_root / f"vidore_v3_{slug}" / "stage1_cache.json.gz", base_root / slug / "stage1_cache.json.gz"]
        if is_phase1 and not slug.startswith("vidore_v3_")
        else [base_root / slug / "stage1_cache.json.gz"]
    )
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"Missing Stage-1 cache on Volume for {slug!r}; checked {candidates}")


def _load_stage1_inputs(
    cache_path: Path,
) -> tuple[dict[str, str], dict[str, str], list[Any], list[Any], str]:
    """Load label-free M2.4 QueryRecords and LabQueries from a gzipped Stage-1 cache."""
    from qpaf.lab.data import utf8_key
    from qpaf.lab.heldout import label_free_units_query
    from qpaf.m24.dataset import QueryRecord

    raw_bytes = cache_path.read_bytes()
    cache_sha = _sha256_bytes(raw_bytes)
    payload = json.loads(gzip.decompress(raw_bytes).decode("utf-8"))
    queries = {str(k): str(v) for k, v in payload["queries"].items()}
    page_to_doc = {str(k): str(v) for k, v in payload["page_to_doc"].items()}
    candidates = payload["candidates"]

    m24_records: list[Any] = []
    lab_queries: list[Any] = []
    for qid in sorted(queries.keys(), key=utf8_key):
        qtext = queries[qid]
        cand = candidates[qid]
        raw_pids = [str(p) for p in cand["page_ids"]]
        raw_scores = cand["raw_scores"]
        order = sorted(range(len(raw_pids)), key=lambda i: utf8_key(raw_pids[i]))
        ordered_pids = tuple(raw_pids[i] for i in order)
        ordered_scores = tuple(tuple(float(x) for x in raw_scores[i]) for i in order)
        m24_records.append(
            QueryRecord(
                qid,
                qtext,
                ordered_pids,
                ordered_scores,
                (0,) * len(ordered_pids),
                0,
            )
        )
        lab_queries.append(
            label_free_units_query(
                qid,
                qtext,
                list(ordered_pids),
                [list(r) for r in ordered_scores],
                {p: p for p in ordered_pids},
            )
        )
    return queries, page_to_doc, m24_records, lab_queries, cache_sha


def _score_subset_all_tracks(
    *,
    m24_records: list[Any],
    lab_queries: list[Any],
    anchor: list[float],
    mean: Any,
    std: Any,
    variant: Any,
    grid_summary: dict[str, Any],
    models_by_key: dict[tuple[str, float, float, int], Any],
) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    """Score one label-free dataset for BOTH tracks (`tuned`, `shared_recipe`) × 5 models × 3 seeds."""
    static_scores = _score_static_for_lab(lab_queries, anchor)
    scored_cache: dict[tuple[str, float, float, int], dict[str, dict[str, float]]] = {}

    def _get_scores(gate: str, lr: float, wd: float, seed: int) -> dict[str, dict[str, float]]:
        key = (gate, float(lr), float(wd), int(seed))
        if key not in scored_cache:
            model = models_by_key[key]
            if gate.endswith("_v1"):
                scored_cache[key] = _score_m24_v1(model, m24_records)
            else:
                scored_cache[key] = _score_sa_for_lab(lab_queries, model, mean, std, variant)
        return scored_cache[key]

    out: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for track in TRACK_NAMES:
        track_cfg = grid_summary["tracks"][track]
        track_preds: dict[str, dict[str, dict[str, float]]] = {
            "trained_static": {str(s): static_scores for s in SEEDS}
        }
        for gate in GATE_NAMES:
            lr = float(track_cfg[gate]["lr"])
            wd = float(track_cfg[gate]["weight_decay"])
            track_preds[gate] = {str(s): _get_scores(gate, lr, wd, s) for s in SEEDS}
        out[track] = track_preds
    return out


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    timeout=1800,
    retries=0,
    volumes={"/jev": weights},
)
def train_and_score_all(
    raw_scores_parquet_bytes: bytes,
    splits_clean_bytes: bytes,
    qrels_train_bytes: bytes,
    qrels_val_bytes: bytes,
    queries_json_bytes: bytes,
    phase1_slugs: list[str],
    confirmation_slugs: list[str],
    forbidden_ids: list[str],
) -> bytes:
    """Train trained_static + 72 grid gates on train_clean/val_clean; score diagnostic & confirmation."""
    import numpy as np
    import torch
    from qpaf.lab.data import utf8_key
    from qpaf.lab.heldout import label_free_query
    from qpaf.lab.model import unit_max, unit_ndcg
    from qpaf.lab.train import RECIPE, fit_anchor, gate_inputs, prepare, score_units, standardizer
    from qpaf.lab.train import train_model as train_sa_model
    from qpaf.lab.variants import load_variant
    from qpaf.m24.checkpoint import load_checkpoint
    from qpaf.m24.dataset import build_records, read_score_rows
    from qpaf.m24.trainer import build_model as build_m24_model
    from qpaf.m24.trainer import train as train_m24
    from qpaf.r7.sealed import label_free_records

    torch.set_num_threads(1)
    started = time.perf_counter()

    raw_sha = _verify_bytes_sha256(
        raw_scores_parquet_bytes, EXPECTED_RAW_SCORES_SHA256, "raw_scores.parquet"
    )
    qrels_train_sha = _sha256_bytes(qrels_train_bytes)
    qrels_val_sha = _sha256_bytes(qrels_val_bytes)
    splits_sha = _sha256_bytes(splits_clean_bytes)

    splits_clean = json.loads(splits_clean_bytes.decode("utf-8"))
    clean_split_lists = splits_clean["splits"]
    qrels_train_clean = json.loads(qrels_train_bytes.decode("utf-8"))
    qrels_val_clean = json.loads(qrels_val_bytes.decode("utf-8"))
    queries_text = _parse_vidoseek_queries(queries_json_bytes)

    weights.reload()
    phase1_data: dict[str, tuple[dict[str, str], dict[str, str], list[Any], list[Any], str]] = {}
    confirmation_data: dict[str, tuple[dict[str, str], dict[str, str], list[Any], list[Any], str]] = {}
    cache_sha256s: dict[str, str] = {}

    for slug in phase1_slugs:
        cpath = _resolve_stage1_cache_path(Path(PHASE1_VOLUME_ROOT), slug, is_phase1=True)
        loaded = _load_stage1_inputs(cpath)
        phase1_data[slug] = loaded
        cache_sha256s[f"phase1::{slug}"] = loaded[4]

    for slug in confirmation_slugs:
        cpath = _resolve_stage1_cache_path(Path(VOLUME_OUT_ROOT), slug, is_phase1=False)
        loaded = _load_stage1_inputs(cpath)
        confirmation_data[slug] = loaded
        cache_sha256s[f"confirmation::{slug}"] = loaded[4]

    all_forbidden = build_forbidden_id_set(
        test_clean_ids=clean_split_lists["test_clean"],
        phase1_query_ids=[q for d in phase1_data.values() for q in d[0].keys()],
        confirmation_query_ids=[q for d in confirmation_data.values() for q in d[0].keys()],
    ) | {str(qid).strip() for qid in forbidden_ids if str(qid).strip()}
    assert_no_test_label_leak(qrels_train_clean, qrels_val_clean, all_forbidden)

    with tempfile.TemporaryDirectory() as tmpdir:
        workdir = Path(tmpdir)
        raw_path = workdir / "raw_scores.parquet"
        raw_path.write_bytes(raw_scores_parquet_bytes)
        rows = read_score_rows(raw_path)

        clean_splits_map = {
            "train": list(clean_split_lists["train_clean"]),
            "validation": list(clean_split_lists["val_clean"]),
            "test": list(clean_split_lists["test_clean"]),
        }
        dev_m24 = build_records(
            rows,
            queries_text,
            {**qrels_train_clean, **qrels_val_clean},
            clean_splits_map,
            ("train", "validation"),
        )
        test_m24 = label_free_records(rows, queries_text, clean_splits_map)
        test_lab = sorted(
            [label_free_query(r) for r in test_m24],
            key=lambda q: utf8_key(q.query_id),
        )
        test_p2d = {
            str(row["page_id"]): (
                str(row["page_id"]).split("_page_", 1)[0]
                if "_page_" in str(row["page_id"])
                else str(row["page_id"]).rsplit("_", 1)[0]
            )
            for row in rows
            if row.get("page_id")
        }

        variant = load_variant("baseline")
        train_lab = _records_to_lab_queries(dev_m24["train"], qrels_train_clean)
        val_lab = _records_to_lab_queries(dev_m24["validation"], qrels_val_clean)

        train_prepared = prepare(train_lab, variant, QUERY_LENGTH_CAP)
        val_prepared = prepare(val_lab, variant, QUERY_LENGTH_CAP)

        # Row 1: trained_static (66-point simplex grid on train_clean).
        anchor = fit_anchor(train_prepared)
        anchor_arr = np.asarray(anchor, dtype=np.float64)
        static_train_ndcg10 = float(
            np.mean(
                [
                    unit_ndcg(
                        unit_max(item.norm @ anchor_arr, item.query.units, len(item.query.unit_ids)),
                        item.query.positive,
                        item.query.relevant_total,
                    )
                    for item in train_prepared
                ]
            )
        )
        mean, std = standardizer(train_prepared)
        train_inputs = gate_inputs(train_prepared, mean, std)
        val_inputs = gate_inputs(val_prepared, mean, std)

        run_records: list[dict[str, Any]] = []
        models_by_key: dict[tuple[str, float, float, int], Any] = {}
        state_dicts_by_key: dict[tuple[str, float, float, int], dict[str, Any]] = {}

        # Train 72 gate models (4 gates × 6 configs × 3 seeds) on train_clean.
        def _quiet(_msg: str) -> None:
            return None

        for lr, wd in TUNING_GRID:
            for seed in SEEDS:
                # 1. v1 pair (QARF-v1, QPAF-v1) via M2.4 trainer with independent val_clean best.pt.
                for gate, method in (("qarf_v1", "QARF"), ("qpaf_v1", "QPAF")):
                    t0 = time.perf_counter()
                    cfg = _m24_config(seed, lr, wd)
                    ckpt_dir = workdir / f"ckpt_{gate}_{lr}_{wd}_{seed}"
                    res = train_m24(
                        cfg,
                        method,
                        dev_m24["train"],
                        dev_m24["validation"],
                        ckpt_dir,
                        log=_quiet,
                    )
                    best_payload = load_checkpoint(ckpt_dir / "best.pt", config=cfg, method=method)
                    model = build_m24_model(cfg, method)
                    model.load_state_dict(best_payload["model_state"])
                    model.eval()

                    sd_json = _state_dict_to_json(model)
                    sd_sha = _sha256_bytes(
                        json.dumps(sd_json, sort_keys=True, allow_nan=False).encode("utf-8")
                    )
                    key = (gate, float(lr), float(wd), int(seed))
                    models_by_key[key] = model
                    state_dicts_by_key[key] = sd_json
                    run_records.append(
                        {
                            "gate": gate,
                            "formulation": "v1",
                            "granularity": "query" if gate == "qarf_v1" else "page",
                            "lr": float(lr),
                            "weight_decay": float(wd),
                            "seed": int(seed),
                            "best_epoch": int(res["best"]["epoch"]),
                            "val_clean_ndcg10": float(res["best"]["value"]),
                            "state_dict_sha256": sd_sha,
                            "elapsed_seconds": float(time.perf_counter() - t0),
                        }
                    )

                # 2. SA pair (QARF-SA, QPAF-SA) via LabGate cosine LR + epochs 20..40 averaging.
                sa_recipe = {
                    **RECIPE,
                    "learning_rate": float(lr),
                    "weight_decay": float(wd),
                }
                for gate, granularity in (("qarf_sa", "query"), ("qpaf_sa", "page")):
                    t0 = time.perf_counter()
                    sa_model = train_sa_model(
                        train_prepared,
                        train_inputs,
                        anchor,
                        granularity,
                        variant,
                        seed,
                        recipe=sa_recipe,
                        log=_quiet,
                    )
                    val_unit_scores = score_units(sa_model, val_prepared, val_inputs, variant)
                    val_ndcg = float(
                        np.mean(
                            [
                                unit_ndcg(s_arr, item.query.positive, item.query.relevant_total)
                                for item, s_arr in zip(val_prepared, val_unit_scores, strict=True)
                            ]
                        )
                    )
                    sd_json = _state_dict_to_json(sa_model)
                    sd_sha = _sha256_bytes(
                        json.dumps(sd_json, sort_keys=True, allow_nan=False).encode("utf-8")
                    )
                    key = (gate, float(lr), float(wd), int(seed))
                    models_by_key[key] = sa_model
                    state_dicts_by_key[key] = sd_json
                    run_records.append(
                        {
                            "gate": gate,
                            "formulation": "sa",
                            "granularity": granularity,
                            "lr": float(lr),
                            "weight_decay": float(wd),
                            "seed": int(seed),
                            "epochs": int(sa_recipe["epochs"]),
                            "average_from": int(sa_recipe["average_from"]),
                            "val_clean_ndcg10": val_ndcg,
                            "state_dict_sha256": sd_sha,
                            "elapsed_seconds": float(time.perf_counter() - t0),
                        }
                    )

                print(
                    f"Completed 4 gates for lr={lr}, wd={wd}, seed={seed} "
                    f"({len(run_records)}/72 runs, {time.perf_counter() - started:.1f}s)",
                    flush=True,
                )

    grid_summary = build_training_grid_summary(
        trained_static={
            "anchor": [float(x) for x in anchor],
            "train_ndcg10": static_train_ndcg10,
        },
        run_records=run_records,
        raw_scores_sha256=raw_sha,
        qrels_train_sha256=qrels_train_sha,
        qrels_val_sha256=qrels_val_sha,
        splits_clean_sha256=splits_sha,
        cache_sha256s=cache_sha256s,
        torch_version=str(torch.__version__),
        elapsed_seconds=float(time.perf_counter() - started),
    )

    locked_state_dicts: dict[str, dict[str, dict[str, dict[str, Any]]]] = {t: {} for t in TRACK_NAMES}
    for track in TRACK_NAMES:
        for gate in GATE_NAMES:
            lr = float(grid_summary["tracks"][track][gate]["lr"])
            wd = float(grid_summary["tracks"][track][gate]["weight_decay"])
            locked_state_dicts[track][gate] = {
                str(s): state_dicts_by_key[(gate, lr, wd, s)] for s in SEEDS
            }

    # Score diagnostic ViDoSeek test_clean, Phase-1 ViDoRe V3, and confirmation subsets.
    vs_scored = _score_subset_all_tracks(
        m24_records=test_m24,
        lab_queries=test_lab,
        anchor=anchor,
        mean=mean,
        std=std,
        variant=variant,
        grid_summary=grid_summary,
        models_by_key=models_by_key,
    )
    vidoseek_preds_by_track = {
        track: {"vidoseek_test_clean": vs_scored[track]} for track in TRACK_NAMES
    }

    phase1_preds_by_track: dict[str, dict[str, Any]] = {t: {} for t in TRACK_NAMES}
    phase1_p2d: dict[str, dict[str, str]] = {}
    for slug in phase1_slugs:
        _, p2d, m24_recs, lab_qs, _ = phase1_data[slug]
        sub_scored = _score_subset_all_tracks(
            m24_records=m24_recs,
            lab_queries=lab_qs,
            anchor=anchor,
            mean=mean,
            std=std,
            variant=variant,
            grid_summary=grid_summary,
            models_by_key=models_by_key,
        )
        phase1_p2d[slug] = p2d
        for track in TRACK_NAMES:
            phase1_preds_by_track[track][slug] = sub_scored[track]

    conf_preds_by_track: dict[str, dict[str, Any]] = {t: {} for t in TRACK_NAMES}
    conf_p2d: dict[str, dict[str, str]] = {}
    for slug in confirmation_slugs:
        _, p2d, m24_recs, lab_qs, _ = confirmation_data[slug]
        sub_scored = _score_subset_all_tracks(
            m24_records=m24_recs,
            lab_queries=lab_qs,
            anchor=anchor,
            mean=mean,
            std=std,
            variant=variant,
            grid_summary=grid_summary,
            models_by_key=models_by_key,
        )
        conf_p2d[slug] = p2d
        for track in TRACK_NAMES:
            conf_preds_by_track[track][slug] = sub_scored[track]

    grid_summary["elapsed_seconds"] = float(time.perf_counter() - started)
    bundle = {
        "schema_version": "1.0",
        "qrels_confirmation_read": False,
        "qrels_test_read": False,
        "grid_summary": grid_summary,
        "state_dicts": locked_state_dicts,
        "page_to_doc": {
            "vidoseek_test_clean": test_p2d,
            "phase1_vidore": phase1_p2d,
            "confirmation": conf_p2d,
        },
        "predictions": {
            "vidoseek_test_clean": vidoseek_preds_by_track,
            "phase1_vidore": phase1_preds_by_track,
            "confirmation": conf_preds_by_track,
        },
    }
    _assert_no_forbidden_keys(bundle, reject_qrels_key=True)
    bundle_gz = gzip.compress(
        json.dumps(bundle, ensure_ascii=False, allow_nan=False).encode("utf-8"),
        mtime=0,
    )
    bundle_path = Path(VOLUME_OUT_ROOT) / "train_eval_bundle.json.gz"
    _atomic_write_bytes(bundle_path, bundle_gz)
    weights.commit()

    if len(bundle_gz) <= DIRECT_RETURN_LIMIT_BYTES:
        return bundle_gz

    pointer = {
        "schema_version": "1.0",
        "bundle_on_volume": True,
        "volume_path": str(bundle_path),
        "size_bytes": len(bundle_gz),
        "sha256": _sha256_bytes(bundle_gz),
    }
    return gzip.compress(json.dumps(pointer).encode("utf-8"), mtime=0)


@app.function(
    image=image,
    cpu=2,
    memory=4096,
    timeout=1800,
    retries=0,
    volumes={"/jev": weights},
)
def fetch_bundle_chunk(offset: int, size: int) -> bytes:
    """Stream one compressed byte slice of `train_eval_bundle.json.gz` from Volume."""
    if offset < 0 or size < 1:
        raise ValueError(f"Invalid chunk slice offset={offset}, size={size}")
    weights.reload()
    bundle_path = Path(VOLUME_OUT_ROOT) / "train_eval_bundle.json.gz"
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Missing bundle on Volume: {bundle_path}")
    with bundle_path.open("rb") as handle:
        handle.seek(offset)
        return handle.read(size)


def _gather_local_phase1_qids(phase1_cache_dir: Path, slugs: list[str]) -> list[str]:
    """Collect known Phase-1 ViDoRe query IDs locally if cache files exist on disk."""
    qids: list[str] = []
    if not phase1_cache_dir.is_dir():
        return qids
    for slug in slugs:
        sdir = phase1_cache_dir / slug
        pack_path = sdir / "dataset_pack.json"
        if pack_path.is_file():
            pack = json.loads(pack_path.read_bytes().decode("utf-8"))
            qids.extend(str(q) for q in pack.get("query_ids", []))
            continue
        q_path = sdir / "queries.json"
        if q_path.is_file():
            q_data = json.loads(q_path.read_bytes().decode("utf-8"))
            raw_q = q_data.get("queries", []) if isinstance(q_data, dict) else q_data
            if isinstance(raw_q, list):
                for entry in raw_q:
                    if isinstance(entry, (list, tuple)) and entry:
                        qids.append(str(entry[0]))
                    elif isinstance(entry, dict) and "query_id" in entry:
                        qids.append(str(entry["query_id"]))
    return qids


@app.local_entrypoint()
def main(
    raw_scores: str,
    splits_clean: str,
    qrels_train: str,
    qrels_val: str,
    queries_json: str,
    manifest_json: str,
    out_grid_summary: str,
    out_cache_dir: str,
    calls_log: str = "",
    phase1_cache_dir: str = "",
    phase1_slugs: str = "hr,pharmaceuticals,industrial",
    confirmation_slugs: str = "finance_en,biomedical,esg,economics",
) -> None:
    """Verify SHA-256 & zero label leaks locally, run 72 CPU runs on Modal, split outputs."""
    raw_bytes = Path(raw_scores).read_bytes()
    _verify_bytes_sha256(raw_bytes, EXPECTED_RAW_SCORES_SHA256, raw_scores)

    splits_bytes = Path(splits_clean).read_bytes()
    qrels_train_bytes = Path(qrels_train).read_bytes()
    qrels_val_bytes = Path(qrels_val).read_bytes()
    queries_bytes = Path(queries_json).read_bytes()
    manifest_payload = json.loads(Path(manifest_json).read_bytes().decode("utf-8"))

    _assert_no_forbidden_keys(manifest_payload, reject_qrels_key=True)
    if manifest_payload.get("qrels_read") is not False:
        raise ValueError("Confirmation query manifest must certify qrels_read == False")

    splits_obj = json.loads(splits_bytes.decode("utf-8"))
    _assert_no_forbidden_keys(splits_obj, reject_qrels_key=True)
    qrels_train_obj = json.loads(qrels_train_bytes.decode("utf-8"))
    qrels_val_obj = json.loads(qrels_val_bytes.decode("utf-8"))

    p1_list = [s.strip() for s in phase1_slugs.split(",") if s.strip()]
    conf_list = [s.strip() for s in confirmation_slugs.split(",") if s.strip()]

    conf_qids = [
        str(entry["query_id"])
        for slug in conf_list
        for entry in manifest_payload.get("subsets", {}).get(slug, {}).get("queries", [])
    ]
    p1_qids = _gather_local_phase1_qids(Path(phase1_cache_dir), p1_list) if phase1_cache_dir else []
    forbidden_ids = build_forbidden_id_set(
        test_clean_ids=splits_obj["splits"]["test_clean"],
        phase1_query_ids=p1_qids,
        confirmation_query_ids=conf_qids,
    )
    assert_no_test_label_leak(qrels_train_obj, qrels_val_obj, forbidden_ids)

    out_summary_path = Path(out_grid_summary)
    calls_path = Path(calls_log) if calls_log else out_summary_path.with_suffix(".calls.json")
    calls_path.parent.mkdir(parents=True, exist_ok=True)

    call = train_and_score_all.spawn(
        raw_bytes,
        splits_bytes,
        qrels_train_bytes,
        qrels_val_bytes,
        queries_bytes,
        p1_list,
        conf_list,
        sorted(forbidden_ids),
    )
    with calls_path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "step": "train_and_score_all",
                    "app_id": getattr(app, "app_id", None),
                    "function_call_id": call.object_id,
                    "phase1_slugs": p1_list,
                    "confirmation_slugs": conf_list,
                }
            )
            + "\n"
        )
        handle.flush()

    raw_ret = call.get(timeout=1800)
    parsed_ret = json.loads(gzip.decompress(raw_ret).decode("utf-8"))
    if isinstance(parsed_ret, dict) and parsed_ret.get("bundle_on_volume"):
        total_size = int(parsed_ret["size_bytes"])
        expected_sha = str(parsed_ret["sha256"])
        chunks: list[bytes] = []
        for offset in range(0, total_size, DOWNLOAD_CHUNK_BYTES):
            chunk_call = fetch_bundle_chunk.spawn(offset, min(DOWNLOAD_CHUNK_BYTES, total_size - offset))
            chunks.append(chunk_call.get(timeout=1800))
        bundle_gz = b"".join(chunks)
        _verify_bytes_sha256(bundle_gz, expected_sha, "train_eval_bundle.json.gz")
        bundle = json.loads(gzip.decompress(bundle_gz).decode("utf-8"))
    else:
        bundle = parsed_ret

    _assert_no_forbidden_keys(bundle, reject_qrels_key=True)
    if bundle.get("qrels_confirmation_read") is not False or bundle.get("qrels_test_read") is not False:
        raise ValueError("Bundle must certify qrels_confirmation_read == False and qrels_test_read == False")

    grid_summary = bundle["grid_summary"]
    _write_json_atomic(out_summary_path, grid_summary, reject_qrels_key=True)

    cache_root = Path(out_cache_dir)
    diag_dir = cache_root / "diagnostic"
    conf_dir = cache_root / "confirmation"
    _write_json_atomic(
        diag_dir / "vidoseek_test_clean_predictions.json",
        {"tracks": bundle["predictions"]["vidoseek_test_clean"]},
        reject_qrels_key=True,
    )
    _write_json_atomic(
        diag_dir / "vidoseek_test_clean_page_to_doc.json",
        bundle["page_to_doc"]["vidoseek_test_clean"],
        reject_qrels_key=True,
    )
    _write_json_atomic(
        diag_dir / "phase1_vidore_predictions.json",
        {"tracks": bundle["predictions"]["phase1_vidore"]},
        reject_qrels_key=True,
    )
    _write_json_atomic(
        diag_dir / "phase1_vidore_page_to_doc.json",
        bundle["page_to_doc"]["phase1_vidore"],
        reject_qrels_key=True,
    )
    _write_json_atomic(
        conf_dir / "predictions_raw.json",
        {"tracks": bundle["predictions"]["confirmation"]},
        reject_qrels_key=True,
    )
    _write_json_atomic(
        conf_dir / "page_to_doc_by_subset.json",
        bundle["page_to_doc"]["confirmation"],
        reject_qrels_key=True,
    )
    for slug, p2d in bundle["page_to_doc"]["confirmation"].items():
        _write_json_atomic(conf_dir / slug / "page_to_doc.json", p2d, reject_qrels_key=True)

    print(
        json.dumps(
            {
                "status": "ok",
                "out_grid_summary": str(out_summary_path),
                "anchor": grid_summary["trained_static"]["anchor"],
                "tuned": {
                    g: {"lr": v["lr"], "weight_decay": v["weight_decay"], "val_mean": v["val_clean_mean_ndcg10"]}
                    for g, v in grid_summary["tracks"]["tuned"].items()
                },
                "shared_recipe": {
                    g: {"lr": v["lr"], "weight_decay": v["weight_decay"], "val_mean": v["val_clean_mean_ndcg10"]}
                    for g, v in grid_summary["tracks"]["shared_recipe"].items()
                },
            },
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
    )
