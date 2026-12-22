# Consolidated from origin/demo/pdf-evidence-bge:docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/modal_train_gates.py
"""Modal CPU worker for clean ViDoSeek gate training and M2.8 transfer parity verification."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import os
import tempfile
import uuid
import zipfile
from pathlib import Path
from typing import Any

import modal

EXPECTED_RAW_SCORES_SHA256 = (
    "56d0c82efda9264c117611ddd7135fe2384b68a3ec60fbdfd80fb964c386622b"
)
EXPECTED_M53_CKPT_SHA256 = (
    "6a379d5eea7f2efe4be5fe0d93a64360a674c29ca5b1c53f1590c692cc760a66"
)
EXPECTED_TRANSFER_ANCHOR = [0.0, 0.1, 0.9]
EXPECTED_M53_VAL_NDCG10 = 0.866252499336626
SEED = 20260820
M53_SEED = 20260821
QUERY_LENGTH_CAP = 64
PARITY_TOL = 1e-7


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

app = modal.App("qpaf-ablation-train-gates-20261209")


def _sha256_bytes(data: bytes) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def _verify_bytes_sha256(data: bytes, expected: str, label: str) -> str:
    """Verify byte payload SHA-256 matches `expected`, raising ValueError on mismatch."""
    actual = _sha256_bytes(data)
    if actual != expected.lower():
        raise ValueError(
            f"SHA-256 mismatch for {label}: expected {expected.lower()}, got {actual}"
        )
    return actual


def _m24_config(seed: int) -> dict[str, Any]:
    """Return exact M2.4/M5.3 linear FusionGate configuration for `seed`."""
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
            "learning_rate": 0.01,
            "weight_decay": 0.0,
            "max_grad_norm": 5.0,
        },
        "evaluation": {
            "selection_metric": "ndcg_at_10",
            "reload_tolerance": 1e-7,
        },
    }


def assert_no_test_label_leak(
    qrels_train: dict,
    qrels_val: dict,
    forbidden_test_ids: set[str],
) -> None:
    """Refuse training if ANY forbidden test query ID appears in train or val qrels."""
    forbidden = {str(qid) for qid in forbidden_test_ids}
    train_overlap = sorted({str(qid) for qid in qrels_train.keys()} & forbidden)
    if train_overlap:
        raise ValueError(
            f"Test query ID(s) leaked into qrels_train: {train_overlap[:5]}"
        )
    val_overlap = sorted({str(qid) for qid in qrels_val.keys()} & forbidden)
    if val_overlap:
        raise ValueError(
            f"Test query ID(s) leaked into qrels_val: {val_overlap[:5]}"
        )


def _records_to_lab_queries(records: list[Any], qrels: dict[str, dict[str, int]]) -> list[Any]:
    """Convert labeled M2.4 QueryRecords into sorted LabQuery instances."""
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


def _score_lab_static_and_sa(
    lab_queries: list[Any],
    anchor: list[float],
    sa_model: Any,
    mean: Any,
    std: Any,
    variant: Any,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    """Score label-free LabQueries with static anchor and trained LabGate (`qpaf_sa`)."""
    import numpy as np
    from qpaf.lab.rerank import minmax
    from qpaf.lab.rerank_stack import page_scores
    from qpaf.lab.train import prepare

    anchor_arr = np.asarray(anchor, dtype=np.float64)
    static_out: dict[str, dict[str, float]] = {}
    sa_out: dict[str, dict[str, float]] = {}

    for start in range(0, len(lab_queries), 500):
        block = lab_queries[start : start + 500]
        prepared = prepare(block, variant, QUERY_LENGTH_CAP)
        sa_scores_list = page_scores(sa_model, prepared, mean, std)
        for q, sa_arr in zip(block, sa_scores_list, strict=True):
            st_arr = minmax(q.raw) @ anchor_arr
            static_out[q.query_id] = {
                pid: float(val) for pid, val in zip(q.page_ids, st_arr.tolist(), strict=True)
            }
            sa_out[q.query_id] = {
                pid: float(val) for pid, val in zip(q.page_ids, sa_arr.tolist(), strict=True)
            }
    return static_out, sa_out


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


def _state_dict_to_json(model: Any) -> dict[str, Any]:
    """Serialize PyTorch model parameters and buffers as pure Python float lists."""
    return {k: v.detach().cpu().tolist() for k, v in model.state_dict().items()}


def _check_test172_parity(
    test_pred_gz_bytes: bytes,
    static_scores: dict[str, dict[str, float]],
    qpaf_sa_scores: dict[str, dict[str, float]],
) -> dict[str, Any]:
    """Verify transfer static and QPAF-SA page scores match committed `test_predictions.csv.gz`."""
    max_static_diff = 0.0
    max_qpaf_diff = 0.0
    checked_rows = 0

    text = gzip.decompress(test_pred_gz_bytes).decode("utf-8")
    for row in csv.DictReader(io.StringIO(text, newline="")):
        qid = row["query_id"]
        pid = row["page_id"]
        if qid not in static_scores or pid not in static_scores[qid]:
            raise ValueError(f"Parity check missing ({qid}, {pid}) in static_scores")
        if qid not in qpaf_sa_scores or pid not in qpaf_sa_scores[qid]:
            raise ValueError(f"Parity check missing ({qid}, {pid}) in qpaf_sa_scores")
        st_diff = abs(static_scores[qid][pid] - float(row["static"]))
        qp_diff = abs(qpaf_sa_scores[qid][pid] - float(row["qpaf"]))
        max_static_diff = max(max_static_diff, st_diff)
        max_qpaf_diff = max(max_qpaf_diff, qp_diff)
        checked_rows += 1

    if max_static_diff > PARITY_TOL or max_qpaf_diff > PARITY_TOL:
        raise ValueError(
            f"Transfer TEST-172 parity exceeded tolerance {PARITY_TOL}: "
            f"static={max_static_diff}, qpaf_sa={max_qpaf_diff}"
        )
    return {
        "checked_rows": checked_rows,
        "static_max_abs_diff": float(max_static_diff),
        "qpaf_sa_max_abs_diff": float(max_qpaf_diff),
        "tolerance": PARITY_TOL,
    }


@app.function(image=image, cpu=4, memory=8192, timeout=1800, retries=0)
def train_and_score_gates(payload_bytes: bytes) -> bytes:
    """Train clean & transfer gates via `src/qpaf/lab` & `src/qpaf/m24`; return JSON bytes."""
    import torch
    from qpaf.lab.data import utf8_key
    from qpaf.lab.heldout import label_free_query
    from qpaf.lab.rerank_stack import train_gates
    from qpaf.lab.train import RECIPE, prepare
    from qpaf.lab.variants import load_variant
    from qpaf.m24.checkpoint import load_checkpoint
    from qpaf.m24.dataset import build_records, read_score_rows
    from qpaf.m24.evaluator import evaluate, predict
    from qpaf.m24.trainer import build_model as build_m24_model
    from qpaf.m24.trainer import train as train_m24
    from qpaf.r7.sealed import label_free_records

    torch.set_num_threads(1)

    with tempfile.TemporaryDirectory() as tmpdir:
        workdir = Path(tmpdir)
        with zipfile.ZipFile(io.BytesIO(payload_bytes), "r") as zf:
            zf.extractall(workdir)

        raw_parquet_path = workdir / "raw_scores.parquet"
        m53_ckpt_path = workdir / "m53_best.pt"
        raw_sha = _verify_bytes_sha256(
            raw_parquet_path.read_bytes(), EXPECTED_RAW_SCORES_SHA256, "raw_scores.parquet"
        )
        m53_sha = _verify_bytes_sha256(
            m53_ckpt_path.read_bytes(), EXPECTED_M53_CKPT_SHA256, "m53_best.pt"
        )

        queries_text = json.loads((workdir / "queries.json").read_text(encoding="utf-8"))
        splits_clean = json.loads((workdir / "splits_clean.json").read_text(encoding="utf-8"))
        clean_split_lists = splits_clean["splits"]
        qrels_train_bytes = (workdir / "qrels_train_clean.json").read_bytes()
        qrels_val_bytes = (workdir / "qrels_val_clean.json").read_bytes()
        qrels_train_clean = json.loads(qrels_train_bytes.decode("utf-8"))
        qrels_val_clean = json.loads(qrels_val_bytes.decode("utf-8"))
        m28_splits = json.loads((workdir / "m28_splits.json").read_text(encoding="utf-8"))
        qrels_m28_dev = json.loads(
            (workdir / "m28_qrels_development.json").read_text(encoding="utf-8")
        )

        assert_no_test_label_leak(
            qrels_train_clean, qrels_val_clean, set(clean_split_lists["test_clean"])
        )
        assert_no_test_label_leak(qrels_m28_dev, {}, set(m28_splits["test"]))

        rows = read_score_rows(raw_parquet_path)
        variant = load_variant("baseline")

        # 1. Clean ViDoSeek split: fit on train_clean, select QPAF-v1 epoch on val_clean.
        clean_splits_map = {
            "train": list(clean_split_lists["train_clean"]),
            "validation": list(clean_split_lists["val_clean"]),
            "test": list(clean_split_lists["test_clean"]),
        }
        clean_m24_dev = build_records(
            rows,
            queries_text,
            {**qrels_train_clean, **qrels_val_clean},
            clean_splits_map,
            ("train", "validation"),
        )
        clean_test_m24 = label_free_records(rows, queries_text, clean_splits_map)

        clean_train_lab = _records_to_lab_queries(clean_m24_dev["train"], qrels_train_clean)
        clean_val_lab = sorted(
            [label_free_query(r) for r in clean_m24_dev["validation"]],
            key=lambda q: utf8_key(q.query_id),
        )
        clean_test_lab = sorted(
            [label_free_query(r) for r in clean_test_m24],
            key=lambda q: utf8_key(q.query_id),
        )

        clean_anchor, clean_mean, clean_std, clean_sa_models = train_gates(
            prepare(clean_train_lab, variant, QUERY_LENGTH_CAP),
            SEED,
            recipe=RECIPE,
        )
        clean_sa_model = clean_sa_models["qpaf"]
        clean_val_static, clean_val_sa = _score_lab_static_and_sa(
            clean_val_lab, clean_anchor, clean_sa_model, clean_mean, clean_std, variant
        )
        clean_test_static, clean_test_sa = _score_lab_static_and_sa(
            clean_test_lab, clean_anchor, clean_sa_model, clean_mean, clean_std, variant
        )

        clean_v1_cfg = _m24_config(SEED)
        clean_v1_dir = workdir / "clean_v1_ckpt"
        clean_v1_train = train_m24(
            clean_v1_cfg,
            "QPAF",
            clean_m24_dev["train"],
            clean_m24_dev["validation"],
            clean_v1_dir,
        )
        clean_v1_best = load_checkpoint(
            clean_v1_dir / "best.pt", config=clean_v1_cfg, method="QPAF"
        )
        clean_v1_model = build_m24_model(clean_v1_cfg, "QPAF")
        clean_v1_model.load_state_dict(clean_v1_best["model_state"])
        clean_v1_model.eval()
        clean_val_v1 = _score_m24_v1(clean_v1_model, clean_m24_dev["validation"])
        clean_test_v1 = _score_m24_v1(clean_v1_model, clean_test_m24)

        # 2. Transfer branch: fit QPAF-SA on all 970 M2.8 dev queries; load frozen M5.3 QPAF-v1.
        m28_m24_dev = build_records(
            rows, queries_text, qrels_m28_dev, m28_splits, ("train", "validation")
        )
        m28_dev_lab = sorted(
            [
                *_records_to_lab_queries(m28_m24_dev["train"], qrels_m28_dev),
                *_records_to_lab_queries(m28_m24_dev["validation"], qrels_m28_dev),
            ],
            key=lambda q: utf8_key(q.query_id),
        )
        m28_val_lab = sorted(
            [label_free_query(r) for r in m28_m24_dev["validation"]],
            key=lambda q: utf8_key(q.query_id),
        )
        m28_test_m24 = label_free_records(rows, queries_text, m28_splits)
        m28_test_lab = sorted(
            [label_free_query(r) for r in m28_test_m24],
            key=lambda q: utf8_key(q.query_id),
        )

        transfer_anchor, transfer_mean, transfer_std, transfer_sa_models = train_gates(
            prepare(m28_dev_lab, variant, QUERY_LENGTH_CAP),
            SEED,
            recipe=RECIPE,
        )
        if any(
            abs(float(a) - float(b)) > 1e-12
            for a, b in zip(transfer_anchor, EXPECTED_TRANSFER_ANCHOR, strict=True)
        ):
            raise ValueError(
                f"Unexpected transfer anchor {transfer_anchor} != {EXPECTED_TRANSFER_ANCHOR}"
            )
        transfer_sa_model = transfer_sa_models["qpaf"]
        transfer_val_static, transfer_val_sa = _score_lab_static_and_sa(
            m28_val_lab,
            transfer_anchor,
            transfer_sa_model,
            transfer_mean,
            transfer_std,
            variant,
        )
        transfer_test_static, transfer_test_sa = _score_lab_static_and_sa(
            m28_test_lab,
            transfer_anchor,
            transfer_sa_model,
            transfer_mean,
            transfer_std,
            variant,
        )

        m53_cfg = _m24_config(M53_SEED)
        m53_payload = load_checkpoint(
            m53_ckpt_path,
            config=m53_cfg,
            method="QPAF",
            expected_sha256=EXPECTED_M53_CKPT_SHA256,
        )
        transfer_v1_model = build_m24_model(m53_cfg, "QPAF")
        transfer_v1_model.load_state_dict(m53_payload["model_state"])
        transfer_v1_model.eval()
        m53_val_preds = predict(
            transfer_v1_model, m28_m24_dev["validation"], 16, QUERY_LENGTH_CAP
        )
        m53_val_agg, _ = evaluate(m53_val_preds, m28_m24_dev["validation"])
        if abs(float(m53_val_agg["ndcg_at_10"]) - EXPECTED_M53_VAL_NDCG10) > PARITY_TOL:
            raise ValueError(
                f"M5.3 validation nDCG@10 mismatch: {m53_val_agg['ndcg_at_10']} != {EXPECTED_M53_VAL_NDCG10}"
            )
        transfer_val_v1 = {
            row["query_id"]: {
                pid: float(val) for pid, val in zip(row["page_ids"], row["scores"], strict=True)
            }
            for row in m53_val_preds
        }
        transfer_test_v1 = _score_m24_v1(transfer_v1_model, m28_test_m24)

        parity: dict[str, Any] = {
            "transfer_anchor_exact": True,
            "m53_val_ndcg10": float(m53_val_agg["ndcg_at_10"]),
            "m53_val_ndcg10_abs_diff": float(
                abs(float(m53_val_agg["ndcg_at_10"]) - EXPECTED_M53_VAL_NDCG10)
            ),
            "m53_selected_epoch": int(m53_payload["epoch"]),
        }
        test_pred_path = workdir / "test_predictions.csv.gz"
        if test_pred_path.is_file():
            parity["test172"] = _check_test172_parity(
                test_pred_path.read_bytes(), transfer_test_static, transfer_test_sa
            )

        result = {
            "schema_version": "1.0",
            "seed": SEED,
            "raw_scores_sha256": raw_sha,
            "m53_ckpt_sha256": m53_sha,
            "qrels_test_read": False,
            "torch": str(torch.__version__),
            "clean": {
                "anchor": [float(x) for x in clean_anchor],
                "train_queries": len(clean_train_lab),
                "val_queries": len(clean_val_lab),
                "test_queries": len(clean_test_lab),
                "qrels_train_sha256": _sha256_bytes(qrels_train_bytes),
                "qrels_val_sha256": _sha256_bytes(qrels_val_bytes),
                "qpaf_v1_best": clean_v1_train["best"],
                "state_dicts": {
                    "qpaf_sa": _state_dict_to_json(clean_sa_model),
                    "qpaf_v1": _state_dict_to_json(clean_v1_model),
                },
                "val_page_scores": {
                    "static": clean_val_static,
                    "qpaf_sa": clean_val_sa,
                    "qpaf_v1": clean_val_v1,
                },
                "test_page_scores": {
                    "static": clean_test_static,
                    "qpaf_sa": clean_test_sa,
                    "qpaf_v1": clean_test_v1,
                },
            },
            "transfer": {
                "anchor": [float(x) for x in transfer_anchor],
                "dev_queries": len(m28_dev_lab),
                "val_queries": len(m28_val_lab),
                "test_queries": len(m28_test_lab),
                "m53_selected_epoch": int(m53_payload["epoch"]),
                "state_dicts": {
                    "qpaf_sa": _state_dict_to_json(transfer_sa_model),
                    "qpaf_v1": _state_dict_to_json(transfer_v1_model),
                },
                "val_page_scores": {
                    "static": transfer_val_static,
                    "qpaf_sa": transfer_val_sa,
                    "qpaf_v1": transfer_val_v1,
                },
                "test_page_scores": {
                    "static": transfer_test_static,
                    "qpaf_sa": transfer_test_sa,
                    "qpaf_v1": transfer_test_v1,
                },
            },
            "parity": parity,
        }
        return (
            json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
            + "\n"
        ).encode("utf-8")


@app.local_entrypoint()
def main(
    raw_scores: str,
    bundle: str,
    clean_dir: str,
    m53_ckpt: str,
    out: str,
    test_predictions_gz: str = "",
) -> None:
    """Verify inputs locally, enforce zero test-label leaks, and run CPU gate training on Modal."""
    raw_path = Path(raw_scores)
    bundle_dir = Path(bundle)
    clean_root = Path(clean_dir)
    ckpt_path = Path(m53_ckpt)
    out_path = Path(out)

    raw_bytes = raw_path.read_bytes()
    ckpt_bytes = ckpt_path.read_bytes()
    _verify_bytes_sha256(raw_bytes, EXPECTED_RAW_SCORES_SHA256, str(raw_path))
    _verify_bytes_sha256(ckpt_bytes, EXPECTED_M53_CKPT_SHA256, str(ckpt_path))

    splits_clean_bytes = (clean_root / "splits_clean.json").read_bytes()
    qrels_train_bytes = (clean_root / "qrels_train_clean.json").read_bytes()
    qrels_val_bytes = (clean_root / "qrels_val_clean.json").read_bytes()
    splits_clean = json.loads(splits_clean_bytes.decode("utf-8"))
    qrels_train_clean = json.loads(qrels_train_bytes.decode("utf-8"))
    qrels_val_clean = json.loads(qrels_val_bytes.decode("utf-8"))

    m28_splits = {
        role: (bundle_dir / "splits" / fname).read_text(encoding="utf-8").splitlines()
        for role, fname in (
            ("train", "train_ids.txt"),
            ("validation", "val_ids.txt"),
            ("test", "test_ids.txt"),
        )
    }
    m28_qrels_bytes = (bundle_dir / "qrels_development.json").read_bytes()
    m28_qrels_dev = json.loads(m28_qrels_bytes.decode("utf-8"))

    # Local label-leak refusal BEFORE packaging or invoking Modal.
    assert_no_test_label_leak(
        qrels_train_clean, qrels_val_clean, set(splits_clean["splits"]["test_clean"])
    )
    assert_no_test_label_leak(m28_qrels_dev, {}, set(m28_splits["test"]))

    pred_gz_path = Path(test_predictions_gz) if test_predictions_gz else None
    if pred_gz_path is None:
        try:
            candidate = (
                _find_repo_root(HERE)
                / "results"
                / "lab"
                / "vidoseek"
                / "heldout"
                / "test_predictions.csv.gz"
            )
            if candidate.is_file():
                pred_gz_path = candidate
        except FileNotFoundError:
            pred_gz_path = None

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("raw_scores.parquet", raw_bytes)
        zf.writestr("m53_best.pt", ckpt_bytes)
        zf.writestr("queries.json", (bundle_dir / "queries.json").read_bytes())
        zf.writestr("splits_clean.json", splits_clean_bytes)
        zf.writestr("qrels_train_clean.json", qrels_train_bytes)
        zf.writestr("qrels_val_clean.json", qrels_val_bytes)
        zf.writestr("m28_splits.json", json.dumps(m28_splits).encode("utf-8"))
        zf.writestr("m28_qrels_development.json", m28_qrels_bytes)
        if pred_gz_path is not None and pred_gz_path.is_file():
            zf.writestr("test_predictions.csv.gz", pred_gz_path.read_bytes())

    call = train_and_score_gates.spawn(buf.getvalue())
    calls_path = out_path.with_suffix(".calls.json")
    calls_path.parent.mkdir(parents=True, exist_ok=True)
    with calls_path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "step": "train_and_score_gates",
                    "app_id": getattr(app, "app_id", None),
                    "function_call_id": call.object_id,
                }
            )
            + "\n"
        )
        handle.flush()

    result_bytes = call.get(timeout=1800)
    parsed = json.loads(result_bytes.decode("utf-8"))
    if parsed.get("qrels_test_read") is not False:
        raise ValueError("Unexpected qrels_test_read flag in gate training result")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.name}.{uuid.uuid4().hex}.tmp")
    tmp_path.write_bytes(result_bytes)
    os.replace(tmp_path, out_path)
    print(
        json.dumps(
            {
                "status": "ok",
                "out": str(out_path),
                "clean_anchor": parsed["clean"]["anchor"],
                "transfer_anchor": parsed["transfer"]["anchor"],
                "parity": parsed["parity"],
            },
            indent=2,
        )
    )
