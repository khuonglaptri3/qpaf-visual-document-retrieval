# Consolidated from origin/demo/pdf-evidence-bge:docs/reports/tasks/qpaf-router-live-20261210/evidence/modal_live_router.py
"""Escrow-guarded 8-arm Williams-balanced Modal L4 live router worker."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import statistics
import sys
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from numbers import Real
from pathlib import Path
from typing import Any, Sequence

import modal

SCHEMA_VERSION: str = "1.0"
CAP_USD: float = 4.80
L4_RATE_USD_PER_S: float = 0.000206
SHARD_TIMEOUT_SECONDS: int = 3600
OVERHEAD_BUFFER_SECONDS: int = 120
DEFAULT_SHARDS: int = 3
DEFAULT_WILLIAMS_SEED: int = 20261210

VOLUME_NAME: str = "jev-khuong"
CACHE: str = "/jev/.huggingface/hub"

BGE: str = "BAAI/bge-m3"
BGE_REV: str = "5617a9f61b028005a4858fdac845db406aefb181"
VIS: str = "vidore/colqwen2.5-v0.2"
VIS_REV: str = "dcbe8d9cede518bce830488364ba0e40c873645b"
BASE: str = "vidore/colqwen2.5-base"
BASE_REV: str = "92908120384b7a2110c5beda3ab29cbdb2c08e49"
QWEN: str = "Qwen/Qwen3-Reranker-4B"
QWEN_REV: str = "22e683669bc0f0bd69640a1354a6d0aebcfeede5"
QWEN_MAX_LENGTH: int = 1024
QWEN_BATCH_SIZE: int = 4
QWEN_INSTRUCTION: str = "Given a question, retrieve the document page that contains the answer"
QWEN_SYSTEM_PROMPT: str = (
    '<|im_start|>system\nJudge whether the Document meets the requirements based on '
    'the Query and the Instruct provided. Note that the answer can only be "yes" or '
    '"no".<|im_end|>\n<|im_start|>user\n'
)
QWEN_SUFFIX: str = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
QWEN_PROMPT_TEMPLATE: str = (
    f"{QWEN_SYSTEM_PROMPT}<Instruct>: {QWEN_INSTRUCTION}\n"
    "<Query>: {query}\n<Document>: {document}"
    f"{QWEN_SUFFIX}"
)
PROMPT_SHA256: str = hashlib.sha256(QWEN_PROMPT_TEMPLATE.encode("utf-8")).hexdigest()

CHANNEL_DEPTH: int = 200
TOP_K: int = 20
LAMBDA_TRANSFER: float = 0.8
QUERY_LENGTH_CAP: int = 64

ALLOWED_QUERY_KEYS: frozenset[str] = frozenset({"query_id", "query", "language"})
ENGLISH_LANGUAGE_TAGS: frozenset[str] = frozenset({"english", "en"})
FORBIDDEN_FIELDS: frozenset[str] = frozenset(
    {
        "answer",
        "raw_answers",
        "gpt-4o-reasoning",
        "summary",
        "is-answerable",
        "content_type",
        "bounding_boxes",
        "query_types",
        "query_format",
        "query_generator",
        "query_generation_pipeline",
        "source_type",
        "query_type_for_generation",
    }
)
LOGIT_CAPTURE_ARMS: frozenset[str] = frozenset({"static_100", "qpaf_sa_100"})
VALID_LEDGER_STATUSES: frozenset[str] = frozenset({"reserved", "completed", "timeout_or_cancelled"})


class BudgetExceededError(RuntimeError):
    """Raised when worst-case escrow or actual GPU spend exceeds the hard USD cap."""


def _find_repo_root(start: Path) -> Path:
    """Locate repository root containing `requirements/m22-modal.lock` and `src/qpaf`."""
    for candidate in (start, *start.parents):
        if (candidate / "requirements" / "m22-modal.lock").is_file() and (
            candidate / "src" / "qpaf"
        ).is_dir():
            return candidate
    raise FileNotFoundError(f"Could not locate repo root from {start}")


HERE: Path = Path(__file__).resolve().parent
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
        .add_local_file(
            str(HERE / "router_math.py"),
            remote_path="/root/router_math.py",
        )
    )
else:
    image = modal.Image.debian_slim(python_version="3.11")

app = modal.App("qpaf-router-live-20261210")
weights = modal.Volume.from_name(VOLUME_NAME)


def _import_router_math() -> Any:
    """Lazily import `router_math` (pure-stdlib at top level) from local `HERE` or `/root`."""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import router_math

    return router_math


def _sha256_bytes(data: bytes) -> str:
    """Return lowercase hexadecimal SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def _validate_finite_real(
    value: Any,
    name: str,
    *,
    allow_negative: bool = True,
    allow_zero: bool = True,
) -> float:
    """Validate that `value` is a finite real scalar (excluding bool)."""
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if not allow_negative and out < 0.0:
        raise ValueError(f"{name} must be non-negative, got {out}")
    if not allow_zero and out == 0.0:
        raise ValueError(f"{name} must be non-zero, got {out}")
    return out


def _validate_non_bool_int(value: Any, name: str, *, minimum: int = 0) -> int:
    """Validate that `value` is a non-boolean integer >= `minimum`."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return int(value)


def _assert_no_forbidden_keys(obj: Any, *, reject_qrels_key: bool = True, prefix: str = "") -> None:
    """Recursively reject forbidden schema keys (and raw `qrels` keys) in any payload."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            key_str = str(key)
            loc = f"{prefix}.{key_str}" if prefix else key_str
            if key_str in FORBIDDEN_FIELDS:
                raise ValueError(f"Payload contains forbidden key at {loc!r}: {key_str!r}")
            if reject_qrels_key and key_str.lower() in {"qrels", "qrels_by_domain"}:
                raise ValueError(f"Refusing payload containing qrels key at {loc!r}: {key_str!r}")
            _assert_no_forbidden_keys(value, reject_qrels_key=reject_qrels_key, prefix=loc)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_no_forbidden_keys(
                item, reject_qrels_key=reject_qrels_key, prefix=f"{prefix}[{idx}]"
            )


def _atomic_write_bytes(dest: Path, raw: bytes) -> None:
    """Atomically write raw bytes via sibling temp file and `os.replace`."""
    target = Path(dest)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, target)


def _write_json_atomic(path: Path, payload: Any, *, reject_qrels_key: bool = True) -> bytes:
    """Atomically write canonical UTF-8 JSON rejecting NaN/Inf and forbidden keys."""
    _assert_no_forbidden_keys(payload, reject_qrels_key=reject_qrels_key)
    raw = (
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")
    _atomic_write_bytes(Path(path), raw)
    return raw


def compute_allowed_page_ids_sha256(page_ids: Sequence[str]) -> str:
    """Compute canonical SHA-256 of UTF-8 sorted unique corpus page IDs."""
    cleaned: set[str] = set()
    for pid in page_ids:
        text = "" if pid is None else str(pid).strip()
        if not text:
            raise ValueError("page_ids must not contain empty values")
        cleaned.add(text)
    sorted_ids = sorted(cleaned, key=lambda item: item.encode("utf-8"))
    payload = json.dumps(sorted_ids, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def filter_and_verify_corpus_pages(
    pages: Sequence[dict[str, Any]],
    *,
    excluded_doc_ids: Sequence[str],
    expected_pages: int,
    allowed_page_ids_sha256: str,
) -> list[dict[str, Any]]:
    """Filter corpus rows by `excluded_doc_ids` BEFORE indexing and verify count + SHA-256."""
    exp_pages = _validate_non_bool_int(expected_pages, "expected_pages", minimum=1)
    expected_sha = "" if allowed_page_ids_sha256 is None else str(allowed_page_ids_sha256).strip()
    if not expected_sha:
        raise ValueError("allowed_page_ids_sha256 must be non-empty")

    excluded_set = {str(d).strip() for d in excluded_doc_ids if str(d).strip()}
    seen_all_pids: set[str] = set()
    kept: list[dict[str, Any]] = []

    for idx, row in enumerate(pages):
        if not isinstance(row, dict):
            raise ValueError(f"Corpus row {idx} must be a dict, got {type(row).__name__}")
        _assert_no_forbidden_keys(row, reject_qrels_key=True, prefix=f"pages[{idx}]")

        raw_pid = row.get("corpus_id", row.get("corpus-id"))
        raw_did = row.get("doc_id", row.get("doc-id"))
        pid = "" if raw_pid is None else str(raw_pid).strip()
        did = "" if raw_did is None else str(raw_did).strip()
        if not pid or not did:
            raise ValueError(f"Corpus row {idx} missing non-empty corpus_id or doc_id")
        if pid in seen_all_pids:
            raise ValueError(f"Duplicate corpus_id in corpus rows: {pid!r}")
        seen_all_pids.add(pid)

        if did in excluded_set:
            continue

        normalized = {k: v for k, v in row.items() if k not in {"corpus-id", "doc-id"}}
        normalized["corpus_id"] = pid
        normalized["doc_id"] = did
        kept.append(normalized)

    if len(kept) != exp_pages:
        raise ValueError(
            f"Filtered corpus page count {len(kept)} != expected_pages {exp_pages}"
        )

    kept.sort(key=lambda item: item["corpus_id"].encode("utf-8"))
    actual_sha = compute_allowed_page_ids_sha256([item["corpus_id"] for item in kept])
    if actual_sha != expected_sha:
        raise ValueError(
            f"Filtered corpus allowed_page_ids_sha256 mismatch: "
            f"actual={actual_sha} != expected={expected_sha}"
        )
    return kept


def _summarize_escrow_ledger(
    entries: list[dict[str, Any]],
    *,
    cap_usd: float,
    rate_usd_per_s: float,
    default_timeout_s: int = SHARD_TIMEOUT_SECONDS,
    default_overhead_s: int = OVERHEAD_BUFFER_SECONDS,
) -> dict[str, Any]:
    """Recompute escrow totals strictly from ledger entries."""
    reconciled_gpu_s = 0.0
    reconciled_usd = 0.0
    active_reserved_s = 0.0
    active_reserved_usd = 0.0

    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"Ledger entry {idx} must be a dict")
        _assert_no_forbidden_keys(entry, reject_qrels_key=True, prefix=f"entries[{idx}]")
        status = entry.get("status")
        if status not in VALID_LEDGER_STATUSES:
            raise ValueError(f"Invalid status at entries[{idx}]: {status!r}")

        res_s = _validate_finite_real(
            entry.get("reserved_seconds"), f"entries[{idx}].reserved_seconds", allow_negative=False
        )
        res_u = _validate_finite_real(
            entry.get("reserved_usd"), f"entries[{idx}].reserved_usd", allow_negative=False
        )
        billed_s = _validate_finite_real(
            entry.get("billed_gpu_seconds"),
            f"entries[{idx}].billed_gpu_seconds",
            allow_negative=False,
        )
        billed_u = _validate_finite_real(
            entry.get("billed_usd"), f"entries[{idx}].billed_usd", allow_negative=False
        )

        if status == "reserved":
            active_reserved_s += res_s
            active_reserved_usd += res_u
        else:
            reconciled_gpu_s += billed_s
            reconciled_usd += billed_u

    worst_case_usd = reconciled_usd + active_reserved_usd
    return {
        "schema_version": SCHEMA_VERSION,
        "qrels_read": False,
        "cap_usd": float(cap_usd),
        "rate_usd_per_s": float(rate_usd_per_s),
        "default_timeout_seconds": int(default_timeout_s),
        "default_overhead_buffer_seconds": int(default_overhead_s),
        "reconciled_gpu_seconds": float(reconciled_gpu_s),
        "reconciled_usd": float(reconciled_usd),
        "billed_gpu_seconds": float(reconciled_gpu_s),
        "billed_usd": float(reconciled_usd),
        "active_reserved_seconds": float(active_reserved_s),
        "active_reserved_usd": float(active_reserved_usd),
        "worst_case_committed_usd": float(worst_case_usd),
        "remaining_usd": float(cap_usd - worst_case_usd),
        "entries": entries,
    }


def load_escrow_ledger(
    ledger_path: Path,
    *,
    cap_usd: float | None = None,
    rate_usd_per_s: float | None = None,
) -> dict[str, Any]:
    """Load and validate an escrow budget ledger or return an empty initialized ledger."""
    path = Path(ledger_path)
    if not path.exists():
        cap = _validate_finite_real(
            CAP_USD if cap_usd is None else cap_usd,
            "cap_usd",
            allow_negative=False,
            allow_zero=False,
        )
        rate = _validate_finite_real(
            L4_RATE_USD_PER_S if rate_usd_per_s is None else rate_usd_per_s,
            "rate_usd_per_s",
            allow_negative=False,
            allow_zero=False,
        )
        return _summarize_escrow_ledger([], cap_usd=cap, rate_usd_per_s=rate)

    data = json.loads(path.read_bytes().decode("utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        raise ValueError(f"Invalid escrow budget ledger schema in {path}")
    _assert_no_forbidden_keys(data, reject_qrels_key=True)
    cap = _validate_finite_real(
        data.get("cap_usd", CAP_USD) if cap_usd is None else cap_usd,
        "cap_usd",
        allow_negative=False,
        allow_zero=False,
    )
    rate = _validate_finite_real(
        data.get("rate_usd_per_s", L4_RATE_USD_PER_S) if rate_usd_per_s is None else rate_usd_per_s,
        "rate_usd_per_s",
        allow_negative=False,
        allow_zero=False,
    )
    return _summarize_escrow_ledger(
        list(data["entries"]),
        cap_usd=cap,
        rate_usd_per_s=rate,
    )


def reserve_shard_batch(
    ledger_path: Path,
    *,
    domain_slug: str,
    shard_ids: Sequence[int],
    timeout_s: int = SHARD_TIMEOUT_SECONDS,
    overhead_s: int = OVERHEAD_BUFFER_SECONDS,
    cap_usd: float = CAP_USD,
    rate_usd_per_s: float = L4_RATE_USD_PER_S,
) -> list[str]:
    """Atomically reserve worst-case L4 escrow for `shard_ids`; block if cap would exceed."""
    slug = "" if domain_slug is None else str(domain_slug).strip()
    if not slug:
        raise ValueError("domain_slug must be non-empty")
    shard_list = [_validate_non_bool_int(s, f"shard_ids[{i}]", minimum=0) for i, s in enumerate(shard_ids)]
    if not shard_list or len(set(shard_list)) != len(shard_list):
        raise ValueError(f"shard_ids must be non-empty unique integers >= 0, got {shard_ids!r}")

    t_s = _validate_non_bool_int(timeout_s, "timeout_s", minimum=1)
    o_s = _validate_non_bool_int(overhead_s, "overhead_s", minimum=0)
    cap = _validate_finite_real(cap_usd, "cap_usd", allow_negative=False, allow_zero=False)
    rate = _validate_finite_real(
        rate_usd_per_s, "rate_usd_per_s", allow_negative=False, allow_zero=False
    )

    ledger = load_escrow_ledger(Path(ledger_path), cap_usd=cap, rate_usd_per_s=rate)
    reserved_s_each = float(t_s + o_s)
    reserved_usd_each = float(reserved_s_each * rate)
    batch_reserved_usd = float(len(shard_list) * reserved_usd_each)
    projected_total = float(
        ledger["reconciled_usd"] + ledger["active_reserved_usd"] + batch_reserved_usd
    )
    if projected_total > cap:
        raise BudgetExceededError(
            f"Projected escrow spend ${projected_total:.5f} "
            f"(reconciled=${ledger['reconciled_usd']:.5f} + "
            f"active_reserved=${ledger['active_reserved_usd']:.5f} + "
            f"batch=${batch_reserved_usd:.5f}) exceeds cap ${cap:.2f}"
        )

    now_utc = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    new_entries: list[dict[str, Any]] = []
    reservation_ids: list[str] = []
    for shard_id in shard_list:
        res_id = f"{slug}:shard-{shard_id:02d}:{uuid.uuid4().hex[:10]}"
        reservation_ids.append(res_id)
        new_entries.append(
            {
                "reservation_id": res_id,
                "domain_slug": slug,
                "shard_index": int(shard_id),
                "status": "reserved",
                "timeout_seconds": int(t_s),
                "overhead_buffer_seconds": int(o_s),
                "reserved_seconds": reserved_s_each,
                "rate_usd_per_s": rate,
                "reserved_usd": reserved_usd_each,
                "container_wall_seconds": None,
                "local_wall_seconds": None,
                "billed_gpu_seconds": 0.0,
                "billed_usd": 0.0,
                "app_id": None,
                "function_call_id": None,
                "reserved_utc": now_utc,
                "reconciled_utc": None,
            }
        )

    updated = _summarize_escrow_ledger(
        [*ledger["entries"], *new_entries],
        cap_usd=cap,
        rate_usd_per_s=rate,
    )
    _write_json_atomic(Path(ledger_path), updated)
    return reservation_ids


def attach_shard_call_ids(
    ledger_path: Path,
    updates: dict[str, tuple[str | None, str | None]],
) -> dict[str, Any]:
    """Persist Modal `app_id` and `function_call_id` onto reserved escrow entries right after spawn."""
    ledger = load_escrow_ledger(Path(ledger_path))
    entries = [dict(item) for item in ledger["entries"]]
    by_id = {str(entry["reservation_id"]): entry for entry in entries}
    for res_id, (app_id, call_id) in updates.items():
        if res_id not in by_id:
            raise ValueError(f"Unknown reservation_id in attach_shard_call_ids: {res_id!r}")
        by_id[res_id]["app_id"] = app_id
        by_id[res_id]["function_call_id"] = call_id

    updated = _summarize_escrow_ledger(
        entries,
        cap_usd=ledger["cap_usd"],
        rate_usd_per_s=ledger["rate_usd_per_s"],
    )
    _write_json_atomic(Path(ledger_path), updated)
    return updated


def reconcile_shard_entry(
    ledger_path: Path,
    reservation_id: str,
    *,
    status: str,
    app_id: str | None,
    function_call_id: str | None,
    container_wall_s: float | None,
    local_wall_s: float | None,
) -> dict[str, Any]:
    """Reconcile a reserved shard entry to `completed` or `timeout_or_cancelled`."""
    if status not in {"completed", "timeout_or_cancelled"}:
        raise ValueError(
            f"reconcile status must be 'completed' or 'timeout_or_cancelled', got {status!r}"
        )
    if not isinstance(reservation_id, str) or not reservation_id.strip():
        raise ValueError(f"reservation_id must be non-empty, got {reservation_id!r}")

    ledger = load_escrow_ledger(Path(ledger_path))
    entries = [dict(item) for item in ledger["entries"]]
    target: dict[str, Any] | None = None
    for entry in entries:
        if entry.get("reservation_id") == reservation_id:
            target = entry
            break
    if target is None:
        raise ValueError(f"Unknown reservation_id: {reservation_id!r}")
    if target.get("status") != "reserved":
        raise ValueError(
            f"Reservation {reservation_id!r} already reconciled with status {target.get('status')!r}"
        )

    rate = _validate_finite_real(
        target.get("rate_usd_per_s"), "entry.rate_usd_per_s", allow_negative=False, allow_zero=False
    )
    reserved_s = _validate_finite_real(
        target.get("reserved_seconds"), "entry.reserved_seconds", allow_negative=False
    )

    c_wall = (
        None
        if container_wall_s is None
        else _validate_finite_real(container_wall_s, "container_wall_s", allow_negative=False)
    )
    l_wall = (
        None
        if local_wall_s is None
        else _validate_finite_real(local_wall_s, "local_wall_s", allow_negative=False)
    )

    if status == "completed":
        if c_wall is None or l_wall is None:
            raise ValueError(
                "Completed shard reconciliation requires finite container_wall_s and local_wall_s"
            )
        billed_gpu_s = float(max(c_wall, l_wall))
    else:
        billed_gpu_s = float(reserved_s)

    billed_usd = float(billed_gpu_s * rate)
    target["status"] = status
    target["app_id"] = app_id if app_id is not None else target.get("app_id")
    target["function_call_id"] = (
        function_call_id if function_call_id is not None else target.get("function_call_id")
    )
    target["container_wall_seconds"] = c_wall
    target["local_wall_seconds"] = l_wall
    target["billed_gpu_seconds"] = billed_gpu_s
    target["billed_usd"] = billed_usd
    target["reconciled_utc"] = datetime.now(timezone.utc).isoformat(timespec="microseconds")

    updated = _summarize_escrow_ledger(
        entries,
        cap_usd=ledger["cap_usd"],
        rate_usd_per_s=ledger["rate_usd_per_s"],
    )
    _write_json_atomic(Path(ledger_path), updated)

    if updated["billed_usd"] > updated["cap_usd"]:
        raise BudgetExceededError(
            f"Reconciled spend ${updated['billed_usd']:.5f} exceeded cap ${updated['cap_usd']:.2f}"
        )
    return updated


def _validate_allow_listed_queries(queries: Sequence[dict[str, Any]]) -> list[dict[str, str]]:
    """Validate strictly allow-listed English query rows preserving canonical manifest order."""
    if not isinstance(queries, Sequence) or isinstance(queries, (str, bytes)) or not queries:
        raise ValueError("queries must be a non-empty sequence of query dicts")

    cleaned: list[dict[str, str]] = []
    seen_qids: set[str] = set()
    for idx, row in enumerate(queries):
        if not isinstance(row, dict):
            raise ValueError(f"queries[{idx}] must be a dict, got {type(row).__name__}")
        _assert_no_forbidden_keys(row, reject_qrels_key=True, prefix=f"queries[{idx}]")
        extra = set(row.keys()) - ALLOWED_QUERY_KEYS
        if extra:
            raise ValueError(f"queries[{idx}] contains non-allow-listed keys: {sorted(extra)}")

        raw_qid = row.get("query_id")
        raw_query = row.get("query")
        if raw_qid is None or isinstance(raw_qid, bool):
            raise ValueError(f"queries[{idx}] missing valid query_id")
        if not isinstance(raw_query, str):
            raise ValueError(f"queries[{idx}] query must be a string")
        qid = str(raw_qid).strip()
        qtext = raw_query.strip()
        if not qid or not qtext:
            raise ValueError(f"queries[{idx}] has empty query_id or query text")
        if qid in seen_qids:
            raise ValueError(f"Duplicate query_id in manifest queries: {qid!r}")
        seen_qids.add(qid)

        entry: dict[str, str] = {"query_id": qid, "query": qtext}
        if "language" in row:
            lang = "" if row["language"] is None else str(row["language"]).strip().lower()
            if lang not in ENGLISH_LANGUAGE_TAGS:
                raise ValueError(
                    f"queries[{idx}] ({qid!r}) has non-English language {row['language']!r}"
                )
            entry["language"] = lang
        cleaned.append(entry)
    return cleaned


def validate_live_inputs(policy: dict[str, Any], manifest_subset: dict[str, Any]) -> None:
    """Validate frozen policy and manifest subset strictly enforce `qrels_live_read=False` & allow-list."""
    if not isinstance(policy, dict):
        raise ValueError(f"policy must be a dict, got {type(policy).__name__}")
    if not isinstance(manifest_subset, dict):
        raise ValueError(f"manifest_subset must be a dict, got {type(manifest_subset).__name__}")

    _assert_no_forbidden_keys(policy, reject_qrels_key=True, prefix="policy")
    _assert_no_forbidden_keys(manifest_subset, reject_qrels_key=True, prefix="manifest_subset")

    if policy.get("qrels_live_read") is not False:
        raise ValueError("Policy must certify qrels_live_read == False")
    if "qrels_read" in manifest_subset and manifest_subset.get("qrels_read") is not False:
        raise ValueError("manifest_subset must certify qrels_read == False when present")

    lam = _validate_finite_real(
        policy.get("lambda_transfer"), "policy.lambda_transfer", allow_negative=False
    )
    if lam > 1.0:
        raise ValueError(f"policy.lambda_transfer must lie in [0, 1], got {lam}")
    _validate_non_bool_int(policy.get("top_k"), "policy.top_k", minimum=1)
    _validate_non_bool_int(policy.get("channel_depth"), "policy.channel_depth", minimum=1)

    transfer = policy.get("transfer")
    if not isinstance(transfer, dict):
        raise ValueError("policy missing 'transfer' dict")
    anchor = transfer.get("anchor")
    if not isinstance(anchor, list) or len(anchor) != 3:
        raise ValueError("policy.transfer.anchor must be a 3-element list")
    for idx, val in enumerate(anchor):
        _validate_finite_real(val, f"policy.transfer.anchor[{idx}]", allow_negative=False)
    state_dicts = transfer.get("state_dicts")
    if not isinstance(state_dicts, dict):
        raise ValueError("policy.transfer missing 'state_dicts' dict")
    sa_sd = state_dicts.get("qpaf_sa")
    required_sa_keys = {"anchor", "log_anchor", "delta.weight", "delta.bias", "log_tau"}
    if not isinstance(sa_sd, dict) or not required_sa_keys <= set(sa_sd.keys()):
        raise ValueError(
            "policy.transfer.state_dicts.qpaf_sa must contain anchor, log_anchor, "
            "delta.weight, delta.bias, and log_tau"
        )

    for block_name in ("tau_tol", "tau_25pct"):
        block = policy.get(block_name)
        if not isinstance(block, dict):
            raise ValueError(f"policy missing {block_name!r}")
        for fam in ("static", "qpaf_sa"):
            fam_cfg = block.get(fam)
            if not isinstance(fam_cfg, dict):
                raise ValueError(f"policy[{block_name!r}] missing {fam!r}")
            _validate_finite_real(fam_cfg.get("tau"), f"policy[{block_name}][{fam}].tau")

    for req_key in ("dataset", "revision", "allowed_page_ids_sha256"):
        val = manifest_subset.get(req_key)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"manifest_subset missing non-empty string {req_key!r}")
    _validate_non_bool_int(manifest_subset.get("page_count"), "manifest_subset.page_count", minimum=1)
    expected_qc = _validate_non_bool_int(
        manifest_subset.get("query_count"), "manifest_subset.query_count", minimum=1
    )
    cleaned_q = _validate_allow_listed_queries(manifest_subset.get("queries", []))
    if len(cleaned_q) != expected_qc:
        raise ValueError(
            f"manifest_subset query count {len(cleaned_q)} != query_count {expected_qc}"
        )


def dispatch_domain_schedule(
    queries: Sequence[dict[str, Any]],
    *,
    shards: int = DEFAULT_SHARDS,
    seed: int = DEFAULT_WILLIAMS_SEED,
) -> list[list[dict[str, Any]]]:
    """Assign full-domain Williams `8x8` order ONCE in manifest order, then slice `[s::shards]`."""
    n_shards = _validate_non_bool_int(shards, "shards", minimum=1)
    seed_i = _validate_non_bool_int(seed, "seed", minimum=0)
    cleaned = _validate_allow_listed_queries(queries)

    router_math = _import_router_math()
    schedule = router_math.build_williams_8x8_schedule(
        len(cleaned), arms=router_math.ARMS, seed=seed_i
    )
    scheduled = [
        {
            "manifest_index": int(idx),
            "query_id": row["query_id"],
            "query": row["query"],
            "arm_order": list(schedule[idx]),
        }
        for idx, row in enumerate(cleaned)
    ]
    return [scheduled[s::n_shards] for s in range(n_shards)]


def _validate_merged_arm_record(
    qid: str,
    arm: str,
    arm_rec: Any,
    *,
    expected_pos: int,
    expected_pred: str | None,
    page_set: set[str],
) -> None:
    """Validate one merged arm record including strict bool `routed`, Williams metadata, and 100% logits."""
    if not isinstance(arm_rec, dict):
        raise ValueError(f"Arm {arm!r} for {qid!r} must be a dict")
    routed = arm_rec.get("routed")
    if not isinstance(routed, bool):
        raise ValueError(f"{qid}/{arm}.routed must be a strict bool, got {routed!r}")
    if arm in {"static_0", "qpaf_sa_0"} and routed is not False:
        raise ValueError(f"{qid}/{arm}.routed must be False")
    if arm in LOGIT_CAPTURE_ARMS and routed is not True:
        raise ValueError(f"{qid}/{arm}.routed must be True")
    _validate_finite_real(arm_rec.get("gap"), f"{qid}/{arm}.gap")
    _validate_finite_real(
        arm_rec.get("latency_ms"), f"{qid}/{arm}.latency_ms", allow_negative=False
    )

    pos_val = _validate_non_bool_int(
        arm_rec.get("position_in_query"), f"{qid}/{arm}.position_in_query", minimum=0
    )
    if pos_val != expected_pos:
        raise ValueError(f"{qid}/{arm}.position_in_query={pos_val} != {expected_pos}")
    if arm_rec.get("predecessor_arm") != expected_pred:
        raise ValueError(
            f"{qid}/{arm}.predecessor_arm={arm_rec.get('predecessor_arm')!r} != {expected_pred!r}"
        )

    ranked = arm_rec.get("ranked_top20")
    if not isinstance(ranked, list) or not ranked:
        raise ValueError(f"{qid}/{arm}.ranked_top20 must be a non-empty list")
    ranked_str = [str(p) for p in ranked]
    if len(set(ranked_str)) != len(ranked_str) or not set(ranked_str) <= page_set:
        raise ValueError(f"{qid}/{arm}.ranked_top20 contains duplicate or unknown pages")

    if arm in LOGIT_CAPTURE_ARMS:
        for req_k in ("stage1_top20_ids", "stage1_top20_scores", "qwen_top20_logits"):
            if req_k not in arm_rec or not isinstance(arm_rec[req_k], list):
                raise ValueError(f"{qid}/{arm} missing post-timer {req_k!r}")
        s1_ids = [str(p) for p in arm_rec["stage1_top20_ids"]]
        s1_scores = arm_rec["stage1_top20_scores"]
        qw_logits = arm_rec["qwen_top20_logits"]
        if (
            len(s1_ids) != len(ranked_str)
            or len(s1_scores) != len(s1_ids)
            or len(qw_logits) != len(s1_ids)
            or len(set(s1_ids)) != len(s1_ids)
            or not set(s1_ids) <= page_set
        ):
            raise ValueError(f"{qid}/{arm} invalid stage1/qwen top-20 capture arrays")
        for idx_k, (sc, lg) in enumerate(zip(s1_scores, qw_logits, strict=True)):
            _validate_finite_real(sc, f"{qid}/{arm}.stage1_top20_scores[{idx_k}]")
            _validate_finite_real(lg, f"{qid}/{arm}.qwen_top20_logits[{idx_k}]")
        if "final_top20_scores" in arm_rec and arm_rec["final_top20_scores"] is not None:
            f_sc = arm_rec["final_top20_scores"]
            if not isinstance(f_sc, list) or len(f_sc) != len(s1_ids):
                raise ValueError(f"{qid}/{arm}.final_top20_scores length mismatch")
            for idx_k, val in enumerate(f_sc):
                _validate_finite_real(val, f"{qid}/{arm}.final_top20_scores[{idx_k}]")
    else:
        forbidden_capture = {
            "stage1_top20_ids",
            "stage1_top20_scores",
            "qwen_top20_logits",
            "final_top20_scores",
        } & set(arm_rec.keys())
        if forbidden_capture:
            raise ValueError(
                f"{qid}/{arm} must not capture post-timer 100% arrays: {sorted(forbidden_capture)}"
            )


def merge_live_shards(
    shards: Sequence[dict[str, Any]],
    expected_qids: Sequence[str],
    *,
    expected_policy_sha256: str,
    expected_allowed_page_ids_sha256: str,
) -> dict[str, Any]:
    """Validate and merge shard outputs back into canonical `manifest_index` order `0..N-1`."""
    if not shards:
        raise ValueError("shards must not be empty")
    qids_expected = [str(q) for q in expected_qids]
    if not qids_expected or len(set(qids_expected)) != len(qids_expected):
        raise ValueError("expected_qids must be non-empty and unique")

    router_math = _import_router_math()
    expected_arms = tuple(router_math.ARMS)
    expected_arm_set = set(expected_arms)

    validated_shards: list[dict[str, Any]] = []
    for s_idx, shard in enumerate(shards):
        if not isinstance(shard, dict):
            raise ValueError(f"Shard {s_idx} must be a dict")
        _assert_no_forbidden_keys(shard, reject_qrels_key=True, prefix=f"shards[{s_idx}]")
        if shard.get("qrels_read") is not False:
            raise ValueError(f"Shard {s_idx} must certify qrels_read == False")
        validated_shards.append(shard)

    first = validated_shards[0]
    first_domain = first.get("domain", first.get("dataset"))
    if not isinstance(first_domain, str) or not first_domain.strip():
        raise ValueError("Shard 0 missing non-empty 'domain'")
    if first.get("policy_sha256") != expected_policy_sha256:
        raise ValueError(
            f"Policy SHA-256 mismatch: {first.get('policy_sha256')} != {expected_policy_sha256}"
        )
    if first.get("allowed_page_ids_sha256") != expected_allowed_page_ids_sha256:
        raise ValueError(
            "allowed_page_ids_sha256 mismatch: "
            f"{first.get('allowed_page_ids_sha256')} != {expected_allowed_page_ids_sha256}"
        )

    page_ids = [str(p) for p in first.get("page_ids", [])]
    if not page_ids or len(set(page_ids)) != len(page_ids):
        raise ValueError("Shard 0 missing unique non-empty page_ids")
    if compute_allowed_page_ids_sha256(page_ids) != expected_allowed_page_ids_sha256:
        raise ValueError("Shard 0 page_ids digest does not match expected_allowed_page_ids_sha256")
    page_set = set(page_ids)
    page_to_doc = first.get("page_to_doc")
    if not isinstance(page_to_doc, dict) or set(page_to_doc.keys()) != page_set:
        raise ValueError("Shard 0 page_to_doc keys must match page_ids exactly")

    common_checks = (
        ("slug", first.get("slug")),
        ("revision", first.get("revision")),
        ("policy_sha256", first.get("policy_sha256")),
        ("allowed_page_ids_sha256", first.get("allowed_page_ids_sha256")),
        ("page_count", first.get("page_count")),
        ("page_ids", first.get("page_ids")),
        ("page_to_doc", page_to_doc),
        ("gpu", first.get("gpu")),
        ("runtimes", first.get("runtimes")),
    )
    for s_idx, shard in enumerate(validated_shards[1:], start=1):
        s_domain = shard.get("domain", shard.get("dataset"))
        if s_domain != first_domain:
            raise ValueError(f"Shard {s_idx} domain {s_domain!r} != {first_domain!r}")
        for key, ref_val in common_checks:
            if shard.get(key) != ref_val:
                raise ValueError(f"Shard {s_idx} field {key!r} differs across shards")

    by_index: dict[int, dict[str, Any]] = {}
    seen_qids: set[str] = set()
    for s_idx, shard in enumerate(validated_shards):
        queries = shard.get("queries")
        if not isinstance(queries, list):
            raise ValueError(f"Shard {s_idx} missing 'queries' list")
        for q_pos, qrec in enumerate(queries):
            if not isinstance(qrec, dict):
                raise ValueError(f"Shard {s_idx} queries[{q_pos}] must be a dict")
            m_idx = _validate_non_bool_int(
                qrec.get("manifest_index"), f"shards[{s_idx}].queries[{q_pos}].manifest_index", minimum=0
            )
            if m_idx >= len(qids_expected):
                raise ValueError(f"manifest_index {m_idx} out of range 0..{len(qids_expected) - 1}")
            qid = str(qrec.get("query_id", ""))
            if qid != qids_expected[m_idx]:
                raise ValueError(
                    f"Query ID mismatch at manifest_index {m_idx}: {qid!r} != {qids_expected[m_idx]!r}"
                )
            if m_idx in by_index or qid in seen_qids:
                raise ValueError(f"Duplicate query across shards: index={m_idx}, qid={qid!r}")

            arm_order = qrec.get("arm_order")
            if (
                not isinstance(arm_order, list)
                or len(arm_order) != len(expected_arms)
                or set(arm_order) != expected_arm_set
            ):
                raise ValueError(f"Invalid arm_order for {qid!r}: {arm_order!r}")

            arms_map = qrec.get("arms")
            if not isinstance(arms_map, dict) or set(arms_map.keys()) != expected_arm_set:
                raise ValueError(f"Missing or unexpected arms for {qid!r}")

            expected_pos = {arm: pos for pos, arm in enumerate(arm_order)}
            expected_pred = {
                arm: (None if pos == 0 else arm_order[pos - 1]) for pos, arm in enumerate(arm_order)
            }

            for arm in expected_arms:
                _validate_merged_arm_record(
                    qid,
                    arm,
                    arms_map[arm],
                    expected_pos=expected_pos[arm],
                    expected_pred=expected_pred[arm],
                    page_set=page_set,
                )

            by_index[m_idx] = qrec
            seen_qids.add(qid)

    if len(by_index) != len(qids_expected):
        missing = [qids_expected[i] for i in range(len(qids_expected)) if i not in by_index]
        raise ValueError(f"Merged shards missing {len(missing)} queries, e.g. {missing[:3]}")

    merged_queries = [by_index[i] for i in range(len(qids_expected))]
    w_res = router_math.verify_williams_balance(
        [q["arm_order"] for q in merged_queries], arms=expected_arms
    )
    if not w_res["williams_balance_verified"]:
        raise ValueError(
            f"Domain-level Williams 8x8 balance failed on merge: {w_res['block_failures']}"
        )

    shards_ordered = sorted(
        validated_shards, key=lambda s: int(s.get("shard_index", 0))
    )
    offline_per_shard = [dict(s["offline_seconds"]) for s in shards_ordered]
    offline_keys = list(offline_per_shard[0].keys())
    for idx_s, off_d in enumerate(offline_per_shard):
        if list(off_d.keys()) != offline_keys:
            raise ValueError(f"Shard {idx_s} offline_seconds keys mismatch")
        for key, val in off_d.items():
            _validate_finite_real(val, f"offline_seconds[{idx_s}].{key}", allow_negative=False)
    offline_median = {
        key: float(statistics.median(float(row[key]) for row in offline_per_shard))
        for key in offline_keys
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "qrels_read": False,
        "slug": str(first.get("slug", "")),
        "domain": first_domain,
        "revision": str(first.get("revision", "")),
        "policy_sha256": expected_policy_sha256,
        "allowed_page_ids_sha256": expected_allowed_page_ids_sha256,
        "page_count": len(page_ids),
        "query_count": len(merged_queries),
        "page_ids": page_ids,
        "page_to_doc": page_to_doc,
        "gpu": first.get("gpu"),
        "runtimes": first.get("runtimes"),
        "offline_seconds": offline_median,
        "offline_seconds_per_shard": offline_per_shard,
        "queries": merged_queries,
    }


def _percentile_linear(sorted_vals: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile matching `numpy.percentile` in pure stdlib."""
    if not sorted_vals:
        raise ValueError("Cannot compute percentile of empty list")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))


def build_domain_timing_summary(
    merged: dict[str, Any],
    *,
    manifest_sha256: str,
    predictions_file: str,
    predictions_sha256: str,
    predictions_size_bytes: int,
    billed_gpu_seconds: float,
    billed_usd: float,
    shards: int,
    rate_usd_per_s: float = L4_RATE_USD_PER_S,
) -> dict[str, Any]:
    """Build committed label-free per-domain timing summary separating experiment vs warm cost."""
    router_math = _import_router_math()
    queries = merged["queries"]
    n_q = len(queries)
    w_res = router_math.verify_williams_balance(
        [q["arm_order"] for q in queries], arms=router_math.ARMS
    )

    warm_arms: dict[str, dict[str, Any]] = {}
    for arm in router_math.ARMS:
        ms_vals = sorted(float(q["arms"][arm]["latency_ms"]) for q in queries)
        routed_cnt = sum(1 for q in queries if q["arms"][arm]["routed"] is True)
        mean_ms = float(sum(ms_vals) / n_q)
        warm_arms[arm] = {
            "queries": int(n_q),
            "routed_count": int(routed_cnt),
            "call_rate": float(routed_cnt / n_q),
            "mean_ms": mean_ms,
            "p50_ms": _percentile_linear(ms_vals, 50.0),
            "p95_ms": _percentile_linear(ms_vals, 95.0),
            "gpu_s_per_1000q": mean_ms,
            "l4_usd_per_1000q": float(mean_ms * rate_usd_per_s),
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "qrels_read": False,
        "slug": merged["slug"],
        "domain": merged["domain"],
        "revision": merged["revision"],
        "policy_sha256": merged["policy_sha256"],
        "manifest_sha256": manifest_sha256,
        "allowed_page_ids_sha256": merged["allowed_page_ids_sha256"],
        "predictions_file": predictions_file,
        "predictions_sha256": predictions_sha256,
        "predictions_size_bytes": int(predictions_size_bytes),
        "page_count": int(merged["page_count"]),
        "query_count": int(n_q),
        "shards": int(shards),
        "gpu": merged["gpu"],
        "runtimes": merged["runtimes"],
        "williams_balance_verified": bool(w_res["williams_balance_verified"]),
        "offline_seconds": merged["offline_seconds"],
        "offline_seconds_per_shard": merged["offline_seconds_per_shard"],
        "experiment_gpu_cost": {
            "shards": int(shards),
            "rate_usd_per_s": float(rate_usd_per_s),
            "total_billed_gpu_seconds": float(billed_gpu_seconds),
            "total_billed_usd": float(billed_usd),
        },
        "warm_arm_timings": warm_arms,
    }


def _assert_label_free_corpus_subpath(rel_path: str) -> str:
    """Validate HF subpath is strictly inside `corpus/*.parquet` (never `qrels` or `docs`)."""
    clean = "" if rel_path is None else str(rel_path).strip().lstrip("/")
    lower = clean.lower()
    if not clean or "qrel" in lower or "\\" in clean or ".." in clean.split("/"):
        raise ValueError(f"Refusing label-bearing or unsafe HF path: {rel_path!r}")
    if any(seg.lower() == "docs" for seg in clean.split("/")):
        raise ValueError(f"Refusing docs subpath: {rel_path!r}")
    if not (lower.startswith("corpus/") and lower.endswith(".parquet")):
        raise ValueError(f"HF subpath outside corpus/*.parquet allow-list: {rel_path!r}")
    return clean


def _fetch_corpus_parquet_files(dataset: str, revision: str, target_dir: Path) -> list[Path]:
    """Fetch ALL `corpus/*.parquet` shards for `dataset@revision` (never `qrels`)."""
    import requests

    tree_url = f"https://huggingface.co/api/datasets/{dataset}/tree/{revision}/corpus"
    if "qrel" in tree_url.lower():
        raise ValueError(f"Refusing label-bearing URL: {tree_url}")
    resp = requests.get(tree_url, timeout=(20, 60))
    resp.raise_for_status()
    entries = resp.json()
    shard_paths = sorted(
        _assert_label_free_corpus_subpath(item["path"])
        for item in entries
        if isinstance(item, dict)
        and isinstance(item.get("path"), str)
        and item["path"].startswith("corpus/")
        and item["path"].endswith(".parquet")
    )
    if not shard_paths:
        raise ValueError(f"No corpus parquet shards found at {tree_url}")

    target_dir.mkdir(parents=True, exist_ok=True)
    local_files: list[Path] = []
    for rel_path in shard_paths:
        url = f"https://huggingface.co/datasets/{dataset}/resolve/{revision}/{rel_path}"
        if "qrel" in url.lower():
            raise ValueError(f"Refusing label-bearing URL: {url}")
        dest = target_dir / Path(rel_path).name
        tmp = dest.with_name(f"{dest.name}.{uuid.uuid4().hex}.tmp")
        with requests.get(url, timeout=(20, 120), stream=True) as stream:
            stream.raise_for_status()
            with tmp.open("wb") as handle:
                for chunk in stream.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        handle.write(chunk)
        os.replace(tmp, dest)
        local_files.append(dest)
    return local_files


def _read_corpus_metadata_rows(shard_paths: Sequence[Path]) -> list[dict[str, Any]]:
    """Read strictly `{corpus_id, doc_id, markdown}` from corpus parquets."""
    import pyarrow.parquet as pq

    rows: list[dict[str, Any]] = []
    for shard in shard_paths:
        pf = pq.ParquetFile(shard)
        schema_names = set(pf.schema_arrow.names)
        cid_col = "corpus_id" if "corpus_id" in schema_names else "corpus-id"
        did_col = "doc_id" if "doc_id" in schema_names else "doc-id"
        if cid_col not in schema_names or did_col not in schema_names or "markdown" not in schema_names:
            raise ValueError(
                f"Corpus parquet {shard.name} missing required columns; found {sorted(schema_names)}"
            )
        for batch in pf.iter_batches(batch_size=128, columns=[cid_col, did_col, "markdown"]):
            for row in batch.to_pylist():
                rows.append(
                    {
                        "corpus_id": row[cid_col],
                        "doc_id": row[did_col],
                        "markdown": "" if row["markdown"] is None else str(row["markdown"]),
                    }
                )
    return rows


def _load_colqwen_model() -> tuple[Any, Any]:
    """Load pinned ColQwen2.5 base + LoRA adapter and processor from Volume cache."""
    import torch
    from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor
    from huggingface_hub import snapshot_download
    from peft import PeftModel

    vis_dir = snapshot_download(VIS, revision=VIS_REV, cache_dir=CACHE, local_files_only=True)
    visual_processor = ColQwen2_5_Processor.from_pretrained(
        vis_dir, local_files_only=True, use_fast=False
    )
    visual_processor.query_prefix = "Query: "
    visual_processor.image_processor.max_pixels = 200704
    visual_processor.image_processor.size["longest_edge"] = 200704
    visual_processor.image_processor.min_pixels = 3136
    visual_processor.image_processor.size["shortest_edge"] = 3136

    base = ColQwen2_5.from_pretrained(
        BASE,
        revision=BASE_REV,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        cache_dir=CACHE,
        local_files_only=True,
        device_map={"": "cuda"},
    )
    visual = PeftModel.from_pretrained(
        base,
        VIS,
        revision=VIS_REV,
        cache_dir=CACHE,
        local_files_only=True,
        is_trainable=False,
    ).eval()
    return visual_processor, visual


def _encode_visual_subset(
    shard_paths: Sequence[Path],
    wanted_ids: set[str],
    visual_processor: Any,
    visual_model: Any,
    *,
    batch_size: int = 4,
) -> dict[str, Any]:
    """Stream parquet images strictly for `wanted_ids` and encode with ColQwen2.5 in bounded RAM."""
    import pyarrow.parquet as pq
    import torch
    from PIL import Image

    vectors_by_pid: dict[str, Any] = {}
    batch_pids: list[str] = []
    batch_imgs: list[Any] = []
    encoded = 0

    def _flush() -> None:
        nonlocal encoded
        if not batch_imgs:
            return
        tokens = visual_processor.process_images(batch_imgs).to("cuda")
        outputs = visual_model(**tokens)
        for pid, vec in zip(batch_pids, outputs, strict=True):
            vectors_by_pid[pid] = vec[vec.abs().sum(-1) > 0].cpu()
        encoded += len(batch_imgs)
        if encoded % 128 == 0 or encoded == len(wanted_ids):
            print(f"Visual encoded {encoded}/{len(wanted_ids)} pages", flush=True)
        for img in batch_imgs:
            img.close()
        batch_pids.clear()
        batch_imgs.clear()

    with torch.inference_mode():
        for shard in shard_paths:
            pf = pq.ParquetFile(shard)
            schema_names = set(pf.schema_arrow.names)
            cid_col = "corpus_id" if "corpus_id" in schema_names else "corpus-id"
            if cid_col not in schema_names or "image" not in schema_names:
                raise ValueError(
                    f"Shard {shard.name} missing visual columns; found {sorted(schema_names)}"
                )
            for batch in pf.iter_batches(batch_size=16, columns=[cid_col, "image"]):
                for row in batch.to_pylist():
                    raw_pid = row[cid_col]
                    if raw_pid is None:
                        continue
                    pid = str(raw_pid).strip()
                    if pid not in wanted_ids:
                        continue
                    raw_img = row["image"]
                    img_bytes = (
                        raw_img.get("bytes")
                        if isinstance(raw_img, dict)
                        else (bytes(raw_img) if raw_img is not None else b"")
                    )
                    if not img_bytes:
                        raise ValueError(f"Empty image bytes for corpus_id={pid!r}")
                    with Image.open(io.BytesIO(img_bytes)) as raw:
                        raw.thumbnail((1024, 1024))
                        rgb = raw.convert("RGB")
                    batch_pids.append(pid)
                    batch_imgs.append(rgb)
                    if len(batch_imgs) >= batch_size:
                        _flush()
        _flush()

    if set(vectors_by_pid.keys()) != wanted_ids:
        missing = sorted(wanted_ids - set(vectors_by_pid.keys()))
        raise ValueError(f"Missing visual vectors for {len(missing)} pages, e.g. {missing[:3]}")
    return vectors_by_pid


class BM25Index:
    """Exact repo BM25 scorer (`k1=1.5`, `b=0.75`, lowercase `\\w+` tokens)."""

    def __init__(self, texts: Sequence[str]) -> None:
        from collections import Counter, defaultdict
        import numpy as np

        counts = [Counter(re.findall(r"\w+", doc.lower())) for doc in texts]
        sizes = np.array([sum(doc.values()) for doc in counts], dtype=np.float64)
        self.size = len(sizes)
        self.weights: dict[str, tuple[Any, Any]] = {}
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for position, doc in enumerate(counts):
            for term, count in doc.items():
                postings[term].append((position, count))
        if self.size == 0 or sizes.mean() == 0:
            return
        normalizer = 1.5 * (0.25 + 0.75 * sizes / sizes.mean())
        for term, values in postings.items():
            idx, tf = np.asarray(values, dtype=np.float64).T
            idx_int = idx.astype(np.intp)
            idf = np.log1p((self.size - len(idx_int) + 0.5) / (len(idx_int) + 0.5))
            self.weights[term] = (idx_int, idf * tf * 2.5 / (tf + normalizer[idx_int]))

    def search(self, query: str) -> Any:
        """Compute BM25 scores across all indexed pages for `query`."""
        import numpy as np

        scores = np.zeros(self.size, dtype=np.float64)
        for term in re.findall(r"\w+", query.lower()):
            if term in self.weights:
                idx, values = self.weights[term]
                scores[idx] += values
        return scores


@app.function(
    image=image,
    gpu="L4",
    cpu=4,
    memory=16384,
    timeout=SHARD_TIMEOUT_SECONDS,
    retries=0,
    max_containers=3,
    volumes={"/jev": weights.with_mount_options(read_only=True)},
)
def execute_live_shard(
    slug: str,
    dataset: str,
    revision: str,
    expected_pages: int,
    excluded_doc_ids: list[str],
    allowed_page_ids_sha256: str,
    policy_bytes: bytes,
    scheduled_queries: list[dict[str, Any]],
    shard_index: int,
    total_shards: int,
) -> bytes:
    """Execute full 8-arm Williams-ordered warm pipeline on one L4 shard (`qrels_read=False`)."""
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from sentence_transformers import SentenceTransformer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from qpaf.lab.model import LabGate
    from qpaf.m12.features import build_features

    container_started = time.perf_counter()
    router_math = _import_router_math()

    if total_shards < 1 or not (0 <= shard_index < total_shards):
        raise ValueError(f"Invalid shard_index={shard_index} for total_shards={total_shards}")
    if not scheduled_queries:
        raise ValueError(f"Shard {shard_index} received zero scheduled_queries")

    policy = json.loads(policy_bytes.decode("utf-8"))
    _assert_no_forbidden_keys(policy, reject_qrels_key=True, prefix="policy")
    if policy.get("qrels_live_read") is not False:
        raise ValueError("Policy must certify qrels_live_read == False")
    policy_sha256 = _sha256_bytes(policy_bytes)

    cache_meta = policy.get("cache_meta", {})
    if cache_meta and cache_meta.get("prompt_sha256") != PROMPT_SHA256:
        raise ValueError(
            f"Prompt SHA-256 mismatch: worker={PROMPT_SHA256} != policy={cache_meta.get('prompt_sha256')}"
        )

    lam = float(policy.get("lambda_transfer", LAMBDA_TRANSFER))
    top_k = int(policy.get("top_k", TOP_K))
    channel_depth = int(policy.get("channel_depth", CHANNEL_DEPTH))
    tau_25_static = float(policy["tau_25pct"]["static"]["tau"])
    tau_25_qpaf = float(policy["tau_25pct"]["qpaf_sa"]["tau"])
    tau_tol_static = float(policy["tau_tol"]["static"]["tau"])
    tau_tol_qpaf = float(policy["tau_tol"]["qpaf_sa"]["tau"])

    expected_arm_set = set(router_math.ARMS)
    for idx_q, q_item in enumerate(scheduled_queries):
        _assert_no_forbidden_keys(q_item, reject_qrels_key=True, prefix=f"scheduled[{idx_q}]")
        arm_order = q_item.get("arm_order", [])
        if len(arm_order) != 8 or set(arm_order) != expected_arm_set:
            raise ValueError(f"Invalid arm_order at scheduled_queries[{idx_q}]: {arm_order!r}")

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    gpu_name = str(torch.cuda.get_device_name())
    runtimes = {"torch": str(torch.__version__), "cuda": str(torch.version.cuda)}

    def _elapsed(since: float) -> float:
        torch.cuda.synchronize()
        return time.perf_counter() - since

    offline: dict[str, float] = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        t0 = time.perf_counter()
        shard_paths = _fetch_corpus_parquet_files(dataset, revision, Path(tmpdir))
        raw_rows = _read_corpus_metadata_rows(shard_paths)
        kept_pages = filter_and_verify_corpus_pages(
            raw_rows,
            excluded_doc_ids=excluded_doc_ids,
            expected_pages=expected_pages,
            allowed_page_ids_sha256=allowed_page_ids_sha256,
        )
        page_ids = [row["corpus_id"] for row in kept_pages]
        page_to_doc = {row["corpus_id"]: row["doc_id"] for row in kept_pages}
        markdown = [str(row["markdown"]) for row in kept_pages]
        bm25 = BM25Index(markdown)
        offline["load_corpus_and_bm25"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        transfer = policy["transfer"]
        anchor_list = [float(x) for x in transfer["anchor"]]
        anchor_arr = np.asarray(anchor_list, dtype=np.float64)
        sa_state = transfer["state_dicts"]["qpaf_sa"]
        sa_gate = LabGate(
            anchor_list, "page", 13, hidden=0, calibrator=None, epsilon=1e-6
        ).eval()
        sa_gate.load_state_dict(
            {k: torch.tensor(v, dtype=torch.float64) for k, v in sa_state.items()}
        )

        dense = SentenceTransformer(
            BGE,
            revision=BGE_REV,
            device="cuda",
            cache_folder=CACHE,
            local_files_only=True,
            model_kwargs={"torch_dtype": torch.float16},
        )
        dense.max_seq_length = 8192
        visual_processor, visual = _load_colqwen_model()

        qwen_dir = snapshot_download(
            QWEN, revision=QWEN_REV, cache_dir=CACHE, local_files_only=True
        )
        tokenizer = AutoTokenizer.from_pretrained(qwen_dir, padding_side="left")
        qwen = AutoModelForCausalLM.from_pretrained(
            qwen_dir,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": "cuda"},
        ).eval()
        prefix = tokenizer.encode(QWEN_SYSTEM_PROMPT, add_special_tokens=False)
        suffix = tokenizer.encode(QWEN_SUFFIX, add_special_tokens=False)
        yes_id, no_id = (tokenizer.convert_tokens_to_ids(tok) for tok in ("yes", "no"))
        lm_weights = qwen.lm_head.weight[[yes_id, no_id]]
        max_body_tokens = QWEN_MAX_LENGTH - len(prefix) - len(suffix)
        offline["load_models"] = _elapsed(t0)

        def _qwen_logits(query_text: str, chosen_corpus_indices: Sequence[int]) -> list[float]:
            out: list[float] = []
            for start_i in range(0, len(chosen_corpus_indices), QWEN_BATCH_SIZE):
                batch_idx = chosen_corpus_indices[start_i : start_i + QWEN_BATCH_SIZE]
                prompts = [
                    f"<Instruct>: {QWEN_INSTRUCTION}\n"
                    f"<Query>: {query_text}\n"
                    f"<Document>: {markdown[j]}"
                    for j in batch_idx
                ]
                ids = tokenizer(
                    prompts,
                    truncation=True,
                    max_length=max_body_tokens,
                    add_special_tokens=False,
                )["input_ids"]
                features = tokenizer.pad(
                    {"input_ids": [prefix + seq + suffix for seq in ids]},
                    padding=True,
                    return_tensors="pt",
                ).to("cuda")
                hidden = qwen.model(**features, use_cache=False).last_hidden_state[:, -1, :]
                logits = torch.nn.functional.linear(hidden, lm_weights).float()
                out.extend((logits[:, 0] - logits[:, 1]).cpu().tolist())
            return [
                _validate_finite_real(val, f"qwen_logit[{k}]") for k, val in enumerate(out)
            ]

        t0 = time.perf_counter()
        with torch.inference_mode():
            dense_index = dense.encode(
                markdown,
                batch_size=4,
                normalize_embeddings=True,
                convert_to_tensor=True,
                show_progress_bar=False,
            )
            vectors_by_pid = _encode_visual_subset(
                shard_paths, set(page_ids), visual_processor, visual, batch_size=4
            )
            page_vectors = [vectors_by_pid[pid] for pid in page_ids]
            lengths = torch.tensor([len(v) for v in page_vectors], device="cuda")
            visual_index = torch.nn.utils.rnn.pad_sequence(
                page_vectors, batch_first=True
            ).to("cuda")
            valid_tokens = (
                torch.arange(visual_index.shape[1], device="cuda")[None, :] < lengths[:, None]
            )
            del vectors_by_pid, page_vectors
            offline["encode_page_index"] = _elapsed(t0)

            def _evaluate_arm_request(
                query_text: str,
                arm: str,
                position_in_query: int,
                predecessor_arm: str | None,
            ) -> dict[str, Any]:
                torch.cuda.synchronize()
                t_req = time.perf_counter()

                lexical = bm25.search(query_text).astype(np.float64)
                dense_vec = dense.encode(
                    [query_text],
                    normalize_embeddings=True,
                    convert_to_tensor=True,
                    show_progress_bar=False,
                )[0]
                dense_scores = (dense_index @ dense_vec).float().cpu().numpy().astype(np.float64)

                query_tokens = visual_processor.process_queries([query_text]).to("cuda")
                q_vis_vec = visual(**query_tokens)[0]
                vis_chunks = []
                for start_p in range(0, len(page_ids), 96):
                    frag = visual_index[start_p : start_p + 96]
                    sim = frag @ q_vis_vec.T
                    sim.masked_fill_(~valid_tokens[start_p : start_p + 96, :, None], -torch.inf)
                    vis_chunks.append(sim.amax(1).float().sum(1))
                visual_scores = torch.cat(vis_chunks).cpu().numpy().astype(np.float64)

                full_raw = np.stack((lexical, dense_scores, visual_scores), axis=1)
                if not np.isfinite(full_raw).all():
                    raise ValueError("Non-finite Stage-1 channel score encountered")

                top_indices: set[int] = set()
                for col in range(3):
                    order_c = router_math.ordered_positions(page_ids, full_raw[:, col])
                    top_indices.update(int(i) for i in order_c[:channel_depth])
                subset = sorted(top_indices)
                subset_ids = [page_ids[i] for i in subset]
                subset_raw = full_raw[subset]

                if arm.startswith("static"):
                    base_scores = router_math.minmax(subset_raw) @ anchor_arr
                elif arm.startswith("qpaf_sa"):
                    feat_batch = build_features(
                        torch.as_tensor(subset_raw[None], dtype=torch.float64),
                        [query_text],
                        [subset_ids],
                        query_length_cap=QUERY_LENGTH_CAP,
                    )
                    base_scores = (
                        sa_gate(feat_batch.values, feat_batch.scores, feat_batch.mask)[0][0]
                        .cpu()
                        .numpy()
                        .astype(np.float64)
                    )
                else:
                    raise ValueError(f"Unsupported arm name: {arm!r}")

                gap = router_math.compute_stage1_gap(subset_ids, base_scores)
                initial_order = router_math.ordered_positions(subset_ids, base_scores)
                own_top_idx = initial_order[:top_k]
                own_top_ids = [subset_ids[int(i)] for i in own_top_idx]

                if arm in {"static_0", "qpaf_sa_0"}:
                    routed = False
                elif arm in {"static_100", "qpaf_sa_100"}:
                    routed = True
                elif arm == "static_router_25pct":
                    routed = bool(gap < tau_25_static)
                elif arm == "qpaf_sa_router_25pct":
                    routed = bool(gap < tau_25_qpaf)
                elif arm == "static_router_tol":
                    routed = bool(gap < tau_tol_static)
                elif arm == "qpaf_sa_router_tol":
                    routed = bool(gap < tau_tol_qpaf)
                else:
                    raise ValueError(f"Unsupported arm routing rule: {arm!r}")

                qw_scores: list[float] | None = None
                final_top20_scores: list[float] | None = None
                if routed:
                    qw_scores = _qwen_logits(query_text, [subset[int(i)] for i in own_top_idx])
                    rerank_map = dict(zip(own_top_ids, qw_scores, strict=True))
                    final_scores = router_math.score_full_pool(
                        subset_ids, base_scores, rerank_map, lam=lam, k=top_k
                    )
                    final_order = router_math.ordered_positions(subset_ids, final_scores)[:top_k]
                    ranked_top20 = [subset_ids[int(i)] for i in final_order]
                    final_top20_scores = [float(final_scores[int(i)]) for i in final_order]
                else:
                    ranked_top20 = own_top_ids

                torch.cuda.synchronize()
                latency_ms = (time.perf_counter() - t_req) * 1000.0

                arm_rec: dict[str, Any] = {
                    "ranked_top20": ranked_top20,
                    "gap": float(gap),
                    "routed": bool(routed),
                    "latency_ms": float(latency_ms),
                    "position_in_query": int(position_in_query),
                    "predecessor_arm": predecessor_arm,
                    "rerank_pairs": len(ranked_top20) if routed else 0,
                }
                if arm in LOGIT_CAPTURE_ARMS:
                    assert qw_scores is not None and final_top20_scores is not None
                    arm_rec["stage1_top20_ids"] = list(own_top_ids)
                    arm_rec["stage1_top20_scores"] = [float(base_scores[int(i)]) for i in own_top_idx]
                    arm_rec["qwen_top20_logits"] = [float(v) for v in qw_scores]
                    arm_rec["final_top20_scores"] = final_top20_scores
                return arm_rec

            # Warmup pass (excluded from all timed query metrics).
            t_warm = time.perf_counter()
            warm_q = scheduled_queries[0]["query"]
            _qwen_logits(warm_q, list(range(min(top_k, len(page_ids)))))
            for arm in router_math.ARMS:
                _evaluate_arm_request(warm_q, arm, 0, None)
            offline["warmup"] = _elapsed(t_warm)

            query_records: list[dict[str, Any]] = []
            for q_idx, q_item in enumerate(scheduled_queries):
                if q_idx % 20 == 0:
                    print(
                        f"[{slug}] shard {shard_index}/{total_shards}: query {q_idx}/{len(scheduled_queries)}",
                        flush=True,
                    )
                arm_order = list(q_item["arm_order"])
                arms_out: dict[str, dict[str, Any]] = {}
                for pos, arm in enumerate(arm_order):
                    pred_arm = None if pos == 0 else arm_order[pos - 1]
                    arms_out[arm] = _evaluate_arm_request(
                        q_item["query"], arm, pos, pred_arm
                    )
                query_records.append(
                    {
                        "manifest_index": int(q_item["manifest_index"]),
                        "query_id": str(q_item["query_id"]),
                        "arm_order": arm_order,
                        "arms": arms_out,
                    }
                )

    container_wall_s = _elapsed(container_started)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "qrels_read": False,
        "slug": slug,
        "domain": dataset,
        "revision": revision,
        "policy_sha256": policy_sha256,
        "allowed_page_ids_sha256": allowed_page_ids_sha256,
        "page_count": len(page_ids),
        "query_count": len(query_records),
        "shard_index": int(shard_index),
        "total_shards": int(total_shards),
        "page_ids": page_ids,
        "page_to_doc": page_to_doc,
        "gpu": gpu_name,
        "runtimes": runtimes,
        "offline_seconds": offline,
        "container_wall_seconds": float(container_wall_s),
        "queries": query_records,
    }
    _assert_no_forbidden_keys(payload, reject_qrels_key=True)
    return json.dumps(payload, allow_nan=False, ensure_ascii=False).encode("utf-8")


def run_live_domain(
    *,
    slug: str,
    policy_path: Path,
    manifest_path: Path,
    ledger_path: Path,
    out_cache_path: Path,
    calls_log_path: Path,
    summary_out_path: Path,
    shards: int = DEFAULT_SHARDS,
    timeout_s: int = SHARD_TIMEOUT_SECONDS,
    overhead_s: int = OVERHEAD_BUFFER_SECONDS,
    cap_usd: float = CAP_USD,
) -> dict[str, Any]:
    """Reserve escrow, run 3 Williams-scheduled Modal L4 shards, reconcile, merge & summarize."""
    policy_path = Path(policy_path)
    manifest_path = Path(manifest_path)
    ledger_path = Path(ledger_path)
    out_cache_path = Path(out_cache_path)
    calls_log_path = Path(calls_log_path)
    summary_out_path = Path(summary_out_path)
    n_shards = _validate_non_bool_int(shards, "shards", minimum=1)
    policy_bytes = policy_path.read_bytes()
    policy = json.loads(policy_bytes.decode("utf-8"))
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))

    _assert_no_forbidden_keys(manifest, reject_qrels_key=True, prefix="manifest")
    if manifest.get("qrels_read") is not False:
        raise ValueError("Manifest must certify qrels_read == False")
    subsets = manifest.get("subsets")
    if not isinstance(subsets, dict):
        raise ValueError(f"Manifest {manifest_path} missing 'subsets' dict")
    manifest_sub = subsets.get(slug)
    if not isinstance(manifest_sub, dict):
        raise ValueError(f"Slug {slug!r} missing from manifest {manifest_path}")
    validate_live_inputs(policy, manifest_sub)

    policy_sha = _sha256_bytes(policy_bytes)
    manifest_sha = _sha256_bytes(manifest_bytes)
    williams_seed = int(policy.get("williams_seed", DEFAULT_WILLIAMS_SEED))

    scheduled_by_shard = dispatch_domain_schedule(
        manifest_sub["queries"], shards=n_shards, seed=williams_seed
    )
    active_shards = [(idx, s_queries) for idx, s_queries in enumerate(scheduled_by_shard) if s_queries]
    shard_ids = [idx for idx, _ in active_shards]

    reservation_ids = reserve_shard_batch(
        ledger_path,
        domain_slug=slug,
        shard_ids=shard_ids,
        timeout_s=timeout_s,
        overhead_s=overhead_s,
        cap_usd=cap_usd,
    )

    reconciled_ids: set[str] = set()
    calls: list[tuple[int, int, str, Any, float, str | None]] = []
    spawned_meta: dict[str, tuple[str | None, str | None, float]] = {}
    call_records: list[dict[str, Any]] = []
    shard_outputs: list[dict[str, Any]] = []
    errors: list[tuple[int, Exception]] = []
    app_id = getattr(app, "app_id", None)

    def _flush_calls_journal() -> None:
        _write_json_atomic(
            calls_log_path,
            {
                "schema_version": SCHEMA_VERSION,
                "qrels_read": False,
                "slug": slug,
                "domain": manifest_sub["dataset"],
                "revision": manifest_sub["revision"],
                "app_id": app_id,
                "shards": n_shards,
                "calls": call_records,
            },
        )

    dataset = str(manifest_sub["dataset"])
    revision = str(manifest_sub["revision"])
    expected_pages = int(manifest_sub["page_count"])
    excluded_doc_ids = [str(d) for d in manifest_sub.get("excluded_doc_ids", [])]
    allowed_sha = str(manifest_sub["allowed_page_ids_sha256"])

    try:
        spawn_attach: dict[str, tuple[str | None, str | None]] = {}
        for pos, ((s_idx, s_queries), res_id) in enumerate(
            zip(active_shards, reservation_ids, strict=True)
        ):
            spawn_t0 = time.perf_counter()
            call = execute_live_shard.spawn(
                slug,
                dataset,
                revision,
                expected_pages,
                excluded_doc_ids,
                allowed_sha,
                policy_bytes,
                s_queries,
                s_idx,
                n_shards,
            )
            fn_call_id = getattr(call, "object_id", None)
            spawned_meta[res_id] = (app_id, fn_call_id, spawn_t0)
            calls.append((pos, s_idx, res_id, call, spawn_t0, fn_call_id))
            spawn_attach[res_id] = (app_id, fn_call_id)
            call_records.append(
                {
                    "shard_index": int(s_idx),
                    "reservation_id": res_id,
                    "app_id": app_id,
                    "function_call_id": fn_call_id,
                    "query_count": len(s_queries),
                    "status": "spawned",
                }
            )
            _flush_calls_journal()
        attach_shard_call_ids(ledger_path, spawn_attach)

        get_timeout = int(timeout_s + overhead_s + 180)

        def _await_shard_call(
            call_obj: Any, spawn_ts: float
        ) -> tuple[bytes | None, float, Exception | None]:
            try:
                raw = call_obj.get(timeout=get_timeout)
                return raw, (time.perf_counter() - spawn_ts), None
            except Exception as exc:
                return None, (time.perf_counter() - spawn_ts), exc

        pool = ThreadPoolExecutor(max_workers=max(1, len(calls)))
        completed_wait = False
        try:
            future_to_meta = {
                pool.submit(_await_shard_call, call_obj, spawn_ts): (
                    pos,
                    s_idx,
                    res_id,
                    fn_call_id,
                )
                for pos, s_idx, res_id, call_obj, spawn_ts, fn_call_id in calls
            }
            for fut in as_completed(future_to_meta):
                pos, s_idx, res_id, fn_call_id = future_to_meta[fut]
                raw_bytes, local_wall_s, exc = fut.result()
                shard_dict: dict[str, Any] | None = None
                container_wall_s: float | None = None
                if exc is None:
                    try:
                        assert raw_bytes is not None
                        shard_dict = json.loads(raw_bytes.decode("utf-8"))
                        container_wall_s = float(shard_dict["container_wall_seconds"])
                    except Exception as parse_exc:
                        exc = parse_exc

                if exc is None:
                    assert raw_bytes is not None and shard_dict is not None and container_wall_s is not None
                    reconcile_shard_entry(
                        ledger_path,
                        res_id,
                        status="completed",
                        app_id=app_id,
                        function_call_id=fn_call_id,
                        container_wall_s=container_wall_s,
                        local_wall_s=local_wall_s,
                    )
                    reconciled_ids.add(res_id)
                    call_records[pos].update(
                        {
                            "status": "completed",
                            "container_wall_seconds": container_wall_s,
                            "local_wall_seconds": float(local_wall_s),
                        }
                    )
                    _flush_calls_journal()
                    shard_path = out_cache_path.with_name(
                        f"{out_cache_path.stem}.shard-{s_idx:02d}.json"
                    )
                    _atomic_write_bytes(shard_path, raw_bytes)
                    shard_outputs.append(shard_dict)
                else:
                    reconcile_shard_entry(
                        ledger_path,
                        res_id,
                        status="timeout_or_cancelled",
                        app_id=app_id,
                        function_call_id=fn_call_id,
                        container_wall_s=None,
                        local_wall_s=local_wall_s,
                    )
                    reconciled_ids.add(res_id)
                    call_records[pos].update(
                        {
                            "status": "timeout_or_cancelled",
                            "local_wall_seconds": float(local_wall_s),
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    _flush_calls_journal()
                    errors.append((s_idx, exc))
            completed_wait = True
        finally:
            pool.shutdown(wait=completed_wait, cancel_futures=not completed_wait)
    finally:
        pos_by_res_id = {rec["reservation_id"]: idx for idx, rec in enumerate(call_records)}
        any_fallback_reconciled = False
        for res_id in reservation_ids:
            if res_id not in reconciled_ids:
                s_app_id, s_call_id, s_spawn_t0 = spawned_meta.get(res_id, (app_id, None, None))
                elapsed_s = None if s_spawn_t0 is None else (time.perf_counter() - s_spawn_t0)
                reconcile_shard_entry(
                    ledger_path,
                    res_id,
                    status="timeout_or_cancelled",
                    app_id=s_app_id,
                    function_call_id=s_call_id,
                    container_wall_s=None,
                    local_wall_s=elapsed_s,
                )
                reconciled_ids.add(res_id)
                any_fallback_reconciled = True
                if res_id in pos_by_res_id:
                    call_records[pos_by_res_id[res_id]].update(
                        {
                            "status": "timeout_or_cancelled",
                            "local_wall_seconds": None if elapsed_s is None else float(elapsed_s),
                            "error": "InterruptedOrUnreconciled",
                        }
                    )
        if any_fallback_reconciled and call_records:
            _flush_calls_journal()

    if errors:
        detail = "; ".join(f"shard {idx}: {type(e).__name__}: {e}" for idx, e in errors)
        raise RuntimeError(f"Live execution failed for {slug!r} ({detail})")

    expected_qids = [str(q["query_id"]) for q in manifest_sub["queries"]]
    merged = merge_live_shards(
        shard_outputs,
        expected_qids,
        expected_policy_sha256=policy_sha,
        expected_allowed_page_ids_sha256=allowed_sha,
    )
    merged_bytes = _write_json_atomic(out_cache_path, merged, reject_qrels_key=True)
    merged_sha = _sha256_bytes(merged_bytes)

    final_ledger = load_escrow_ledger(ledger_path, cap_usd=cap_usd)
    res_set = set(reservation_ids)
    domain_entries = [e for e in final_ledger["entries"] if e["reservation_id"] in res_set]
    domain_gpu_s = sum(float(e["billed_gpu_seconds"]) for e in domain_entries)
    domain_usd = sum(float(e["billed_usd"]) for e in domain_entries)

    summary = build_domain_timing_summary(
        merged,
        manifest_sha256=manifest_sha,
        predictions_file=Path(out_cache_path).name,
        predictions_sha256=merged_sha,
        predictions_size_bytes=len(merged_bytes),
        billed_gpu_seconds=domain_gpu_s,
        billed_usd=domain_usd,
        shards=len(active_shards),
    )
    _write_json_atomic(summary_out_path, summary, reject_qrels_key=True)
    return summary


@app.local_entrypoint()
def main(
    slug: str,
    policy: str,
    manifest: str,
    ledger: str,
    out_cache: str,
    calls_log: str,
    summary_out: str,
    shards: int = DEFAULT_SHARDS,
) -> None:
    """Modal CLI entrypoint for bounded-escrow 8-arm live evaluation of one domain."""
    summary = run_live_domain(
        slug=slug,
        policy_path=Path(policy),
        manifest_path=Path(manifest),
        ledger_path=Path(ledger),
        out_cache_path=Path(out_cache),
        calls_log_path=Path(calls_log),
        summary_out_path=Path(summary_out),
        shards=shards,
    )
    print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False))
