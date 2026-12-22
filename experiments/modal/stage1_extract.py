# Consolidated from origin/demo/pdf-evidence-bge:docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/modal_stage1_extract.py
"""Label-free Modal L4 Stage-1 3-channel (BM25 + BGE-M3 + ColQwen2.5, Qwen OFF) extractor."""

from __future__ import annotations

import gc
import gzip
import hashlib
import io
import json
import math
import os
import re
import tempfile
import time
import uuid
from datetime import datetime, timezone
from numbers import Real
from pathlib import Path
from typing import Any

import modal

CACHE = "/jev/.huggingface/hub"
VOLUME_NAME = "jev-khuong"
VOLUME_OUT_ROOT = "/jev/qpaf-qarf-multiseed-20261209"
BGE, BGE_REV = "BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181"
VIS, VIS_REV = "vidore/colqwen2.5-v0.2", "dcbe8d9cede518bce830488364ba0e40c873645b"
BASE, BASE_REV = "vidore/colqwen2.5-base", "92908120384b7a2110c5beda3ab29cbdb2c08e49"

CHANNEL_DEPTH = 200
HARD_CAP_USD = 2.50
RATE_USD_PER_S = 0.000206

ALLOWED_QUERY_KEYS: frozenset[str] = frozenset(
    {"query_id", "query", "language", "namespaced_query_id"}
)
ENGLISH_LANGUAGE_TAGS: frozenset[str] = frozenset({"english", "en"})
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


class BudgetExceededError(RuntimeError):
    """Raised when cumulative or projected Modal L4 GPU spend exceeds the hard USD cap."""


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
        .env({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    )
else:
    image = modal.Image.debian_slim(python_version="3.11")

app = modal.App("qpaf-multiseed-stage1-20261209")
weights = modal.Volume.from_name(VOLUME_NAME)


def _sha256_bytes(data: bytes) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def _assert_no_forbidden_keys(obj: Any) -> None:
    """Recursively reject forbidden schema keys anywhere in a JSON structure."""
    if isinstance(obj, dict):
        overlap = set(obj.keys()) & FORBIDDEN_FIELDS
        if overlap:
            raise ValueError(f"Payload contains forbidden fields: {sorted(overlap)}")
        for value in obj.values():
            _assert_no_forbidden_keys(value)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_forbidden_keys(item)


def _validate_real(value: Any, name: str, *, allow_zero: bool = True) -> float:
    """Validate that `value` is a finite real number (excluding bool) within bounds."""
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if allow_zero:
        if out < 0.0:
            raise ValueError(f"{name} must be non-negative, got {out}")
    elif out <= 0.0:
        raise ValueError(f"{name} must be positive, got {out}")
    return out


def _atomic_write_bytes(dest: Path, raw: bytes) -> None:
    """Atomically write raw bytes via sibling temp file and `os.replace`."""
    target = Path(dest)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, target)


def _write_json_atomic(path: Path, payload: Any) -> None:
    """Atomically write canonical UTF-8 JSON rejecting NaN/Inf and forbidden keys."""
    _assert_no_forbidden_keys(payload)
    raw = (
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    _atomic_write_bytes(path, raw)


def validate_query_rows(query_rows: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Enforce strict allow-list on query dicts and return UTF-8 sorted `(qid, query)` pairs."""
    if not isinstance(query_rows, list) or not query_rows:
        raise ValueError("query_rows must be a non-empty list of query dicts")

    pairs: list[tuple[str, str]] = []
    seen_qids: set[str] = set()
    for idx, row in enumerate(query_rows):
        if not isinstance(row, dict):
            raise ValueError(f"query_rows[{idx}] must be a dict, got {type(row).__name__}")
        keys = set(row.keys())
        forbidden = keys & FORBIDDEN_FIELDS
        if forbidden:
            raise ValueError(f"query_rows[{idx}] contains forbidden keys: {sorted(forbidden)}")
        extra = keys - ALLOWED_QUERY_KEYS
        if extra:
            raise ValueError(f"query_rows[{idx}] contains disallowed keys: {sorted(extra)}")

        raw_qid = row.get("query_id")
        raw_query = row.get("query")
        if raw_qid is None or isinstance(raw_qid, bool):
            raise ValueError(f"query_rows[{idx}] missing valid 'query_id'")
        if not isinstance(raw_query, str):
            raise ValueError(f"query_rows[{idx}] 'query' must be a string")
        qid = str(raw_qid).strip()
        qtext = raw_query.strip()
        if not qid or not qtext:
            raise ValueError(f"query_rows[{idx}] has empty query_id or query text")

        if "namespaced_query_id" in row:
            ns_qid = row["namespaced_query_id"]
            if not isinstance(ns_qid, str) or not ns_qid.strip():
                raise ValueError(
                    f"query_rows[{idx}] ({qid!r}) has invalid 'namespaced_query_id'"
                )

        if "language" in row:
            lang = "" if row["language"] is None else str(row["language"]).strip().lower()
            if lang not in ENGLISH_LANGUAGE_TAGS:
                raise ValueError(
                    f"query_rows[{idx}] ({qid!r}) has non-English language {row['language']!r}"
                )

        if qid in seen_qids:
            raise ValueError(f"Duplicate query_id in query_rows: {qid!r}")
        seen_qids.add(qid)
        pairs.append((qid, qtext))

    pairs.sort(key=lambda item: item[0].encode("utf-8"))
    return pairs


def _load_budget_ledger(
    ledger_path: Path,
    *,
    cap_usd: float,
    rate_usd_per_s: float,
) -> dict[str, Any]:
    """Load and validate an existing budget ledger or return a fresh empty structure."""
    path = Path(ledger_path)
    if not path.exists():
        return {
            "schema_version": "1.0",
            "cap_usd": cap_usd,
            "rate_usd_per_s": rate_usd_per_s,
            "total_gpu_seconds": 0.0,
            "total_usd": 0.0,
            "remaining_usd": cap_usd,
            "entries": [],
        }

    data = json.loads(path.read_bytes().decode("utf-8"))
    _assert_no_forbidden_keys(data)
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        raise ValueError(f"Invalid budget ledger schema in {path}")

    entries = list(data["entries"])
    total_gpu_s = 0.0
    total_usd = 0.0
    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid ledger entry at index {idx}")
        total_gpu_s += _validate_real(entry.get("gpu_seconds"), f"entries[{idx}].gpu_seconds")
        total_usd += _validate_real(entry.get("cost_usd"), f"entries[{idx}].cost_usd")

    return {
        "schema_version": str(data.get("schema_version", "1.0")),
        "cap_usd": cap_usd,
        "rate_usd_per_s": rate_usd_per_s,
        "total_gpu_seconds": float(total_gpu_s),
        "total_usd": float(total_usd),
        "remaining_usd": float(cap_usd - total_usd),
        "entries": entries,
    }


def check_and_record_budget(
    ledger_path: Path,
    step_id: str,
    gpu_seconds: float,
    *,
    estimated_next_usd: float = 0.0,
    cap_usd: float = HARD_CAP_USD,
    rate_usd_per_s: float = RATE_USD_PER_S,
    metadata: dict[str, Any] | None = None,
    dry_check_only: bool = False,
    allow_record_overrun: bool = False,
) -> dict[str, Any]:
    """Enforce hard USD budget cap and atomically record L4 GPU spend in `ledger_path`."""
    if not isinstance(step_id, str) or not step_id.strip():
        raise ValueError(f"step_id must be a non-empty string, got {step_id!r}")
    gpu_s = _validate_real(gpu_seconds, "gpu_seconds")
    est_next = _validate_real(estimated_next_usd, "estimated_next_usd")
    cap = _validate_real(cap_usd, "cap_usd", allow_zero=False)
    rate = _validate_real(rate_usd_per_s, "rate_usd_per_s", allow_zero=False)
    if metadata is not None:
        if not isinstance(metadata, dict):
            raise ValueError("metadata must be a dict or None")
        _assert_no_forbidden_keys(metadata)

    ledger = _load_budget_ledger(ledger_path, cap_usd=cap, rate_usd_per_s=rate)
    step_cost = float(gpu_s * rate)
    projected_total = float(ledger["total_usd"] + step_cost + est_next)

    if projected_total > cap and not (allow_record_overrun and not dry_check_only):
        raise BudgetExceededError(
            f"Projected spend ${projected_total:.4f} (spent ${ledger['total_usd']:.4f} + "
            f"step ${step_cost:.4f} + est_next ${est_next:.4f}) exceeds cap ${cap:.2f}"
        )

    if dry_check_only:
        return {
            **ledger,
            "projected_usd": float(step_cost + est_next),
            "projected_total_usd": projected_total,
            "allowed": True,
        }

    entry = {
        "step_id": step_id.strip(),
        "gpu_seconds": gpu_s,
        "rate_usd_per_s": rate,
        "cost_usd": step_cost,
        "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metadata": dict(metadata) if metadata is not None else {},
    }
    entries = [*ledger["entries"], entry]
    new_gpu_s = float(ledger["total_gpu_seconds"] + gpu_s)
    new_usd = float(ledger["total_usd"] + step_cost)
    updated = {
        "schema_version": "1.0",
        "cap_usd": cap,
        "rate_usd_per_s": rate,
        "total_gpu_seconds": new_gpu_s,
        "total_usd": new_usd,
        "remaining_usd": float(cap - new_usd),
        "entries": entries,
    }
    _write_json_atomic(Path(ledger_path), updated)

    if new_usd > cap:
        raise BudgetExceededError(
            f"Recorded spend ${new_usd:.4f} exceeded hard cap ${cap:.2f} at step {step_id!r}"
        )
    return {
        **updated,
        "projected_total_usd": projected_total,
        "allowed": True,
    }


def _assert_label_free_corpus_path(rel_path: str) -> str:
    """Validate HF subpath stays strictly within `corpus/*.parquet` and never `qrels`."""
    clean = "" if rel_path is None else str(rel_path).strip().lstrip("/")
    lower = clean.lower()
    if not clean or "qrel" in lower or ".." in clean.split("/"):
        raise ValueError(f"Refusing label-bearing or unsafe HF path: {rel_path!r}")
    if not (lower.startswith("corpus/") and lower.endswith(".parquet")):
        raise ValueError(f"HF subpath outside corpus/*.parquet allow-list: {rel_path!r}")
    return clean


def _fetch_corpus_parquet_files(domain: str, revision: str, target_dir: Path) -> list[Path]:
    """Fetch ALL `corpus/*.parquet` shards dynamically from HF API (strictly never `qrels`)."""
    import requests

    tree_url = f"https://huggingface.co/api/datasets/{domain}/tree/{revision}/corpus"
    if "qrel" in tree_url.lower():
        raise ValueError(f"Refusing label-bearing URL: {tree_url}")
    resp = requests.get(tree_url, timeout=(20, 60))
    resp.raise_for_status()
    entries = resp.json()
    shard_paths = sorted(
        _assert_label_free_corpus_path(item["path"])
        for item in entries
        if isinstance(item, dict)
        and isinstance(item.get("path"), str)
        and item["path"].startswith("corpus/")
        and item["path"].endswith(".parquet")
    )
    if not shard_paths:
        raise ValueError(f"No corpus parquet shards found at {tree_url}")

    local_files: list[Path] = []
    for rel_path in shard_paths:
        url = f"https://huggingface.co/datasets/{domain}/resolve/{revision}/{rel_path}"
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


def _corpus_col_names(schema_names: set[str], *, need_markdown: bool) -> tuple[str, str, list[str]]:
    """Select strictly allow-listed V2/V3 corpus columns from a Parquet shard schema."""
    cid_col = "corpus_id" if "corpus_id" in schema_names else "corpus-id"
    did_col = "doc_id" if "doc_id" in schema_names else "doc-id"
    if cid_col not in schema_names or did_col not in schema_names:
        raise ValueError(
            f"Corpus parquet missing corpus_id/doc_id columns; found {sorted(schema_names)}"
        )
    cols = [cid_col, did_col]
    if need_markdown:
        if "markdown" not in schema_names:
            raise ValueError(f"V3 corpus parquet missing 'markdown'; found {sorted(schema_names)}")
        cols.append("markdown")
    return cid_col, did_col, cols


def _load_corpus_metadata(
    shard_paths: list[Path],
    *,
    need_markdown: bool,
    excluded_doc_ids: list[str],
) -> tuple[list[str], dict[str, str], list[str] | None]:
    """Read allow-listed corpus metadata, filter `excluded_doc_ids`, sort by UTF-8 `corpus_id`."""
    import pyarrow.parquet as pq

    excluded_set = {str(d).strip() for d in excluded_doc_ids if str(d).strip()}
    rows: list[tuple[str, str, str | None]] = []
    seen_all_pids: set[str] = set()

    for shard in shard_paths:
        pf = pq.ParquetFile(shard)
        cid_col, did_col, cols = _corpus_col_names(
            set(pf.schema_arrow.names), need_markdown=need_markdown
        )
        for batch in pf.iter_batches(batch_size=128, columns=cols):
            for row in batch.to_pylist():
                raw_pid = row[cid_col]
                raw_did = row[did_col]
                if raw_pid is None or raw_did is None:
                    raise ValueError(f"Null corpus_id or doc_id in {shard.name}")
                pid = str(raw_pid).strip()
                did = str(raw_did).strip()
                if not pid or not did:
                    raise ValueError(f"Empty corpus_id or doc_id in {shard.name}")
                if pid in seen_all_pids:
                    raise ValueError(f"Duplicate corpus_id {pid!r} in {shard.name}")
                seen_all_pids.add(pid)
                if did in excluded_set:
                    continue
                md = (row["markdown"] or "") if need_markdown else None
                rows.append((pid, did, md))

    if not rows:
        raise ValueError("Corpus has zero pages remaining after exclusions")
    rows.sort(key=lambda item: item[0].encode("utf-8"))
    page_ids = [item[0] for item in rows]
    page_to_doc = {item[0]: item[1] for item in rows}
    markdown = [str(item[2]) for item in rows] if need_markdown else None
    return page_ids, page_to_doc, markdown


class BM25Index:
    """Exact repo BM25 scorer (`k1=1.5`, `b=0.75`, lowercase `\\w+` tokens)."""

    def __init__(self, texts: list[str] | tuple[str, ...]) -> None:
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


def ordered_positions(page_ids: list[str], scores: Any) -> list[int]:
    """Return candidate indices sorted by score desc, breaking ties by UTF-8 `page_id` asc."""
    if len(scores) != len(page_ids):
        raise ValueError(f"scores length {len(scores)} != page_ids length {len(page_ids)}")
    vals = [float(v) for v in scores]
    if any(not math.isfinite(v) for v in vals):
        raise ValueError("Non-finite score encountered during shortlist ordering")
    return sorted(range(len(page_ids)), key=lambda i: (-vals[i], page_ids[i].encode("utf-8")))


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
    shard_paths: list[Path],
    wanted_ids: set[str],
    visual_processor: Any,
    visual_model: Any,
    *,
    batch_size: int = 4,
) -> dict[str, Any]:
    """Stream parquet images for `wanted_ids` and encode with ColQwen2.5 in bounded RAM."""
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
                        raise ValueError(f"Null corpus_id in {shard.name}")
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


@app.function(
    image=image,
    gpu="L4",
    cpu=4,
    memory=24576,
    timeout=1800,
    retries=0,
    max_containers=4,
    volumes={"/jev": weights},
)
def encode_visual_shard(
    slug: str,
    domain: str,
    revision: str,
    excluded_doc_ids: list[str],
    shard_index: int,
    num_shards: int,
) -> bytes:
    """Encode an interleaved visual page slice with ColQwen2.5 and commit shard to Volume."""
    import torch

    if num_shards < 1 or not (0 <= shard_index < num_shards):
        raise ValueError(f"Invalid shard_index={shard_index} for num_shards={num_shards}")

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    started = time.perf_counter()

    with tempfile.TemporaryDirectory() as tmpdir:
        shard_paths = _fetch_corpus_parquet_files(domain, revision, Path(tmpdir))
        page_ids, _, _ = _load_corpus_metadata(
            shard_paths, need_markdown=False, excluded_doc_ids=excluded_doc_ids
        )
        shard_page_ids = page_ids[shard_index::num_shards]

        visual_processor, visual = _load_colqwen_model()
        vectors_by_pid = _encode_visual_subset(
            shard_paths, set(shard_page_ids), visual_processor, visual, batch_size=4
        )
        torch.cuda.synchronize()
        gpu_seconds = time.perf_counter() - started
        gpu_name = str(torch.cuda.get_device_name())

    out_path = Path(VOLUME_OUT_ROOT) / slug / f"visual-shard-{shard_index:02d}.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_pt = out_path.with_name(f"{out_path.name}.{uuid.uuid4().hex}.tmp")
    torch.save(
        {
            "slug": slug,
            "domain": domain,
            "revision": revision,
            "shard_index": int(shard_index),
            "num_shards": int(num_shards),
            "page_ids": shard_page_ids,
            "vectors": [vectors_by_pid[pid] for pid in shard_page_ids],
        },
        tmp_pt,
    )
    os.replace(tmp_pt, out_path)
    weights.commit()

    payload = {
        "schema_version": "1.0",
        "qrels_read": False,
        "slug": slug,
        "domain": domain,
        "revision": revision,
        "shard_index": int(shard_index),
        "num_shards": int(num_shards),
        "encoded_pages": len(shard_page_ids),
        "total_pages": len(page_ids),
        "shard_path": str(out_path),
        "gpu_seconds": float(gpu_seconds),
        "gpu": gpu_name,
        "torch": str(torch.__version__),
    }
    return json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")


@app.function(
    image=image,
    gpu="L4",
    cpu=4,
    memory=24576,
    timeout=1800,
    retries=0,
    max_containers=4,
    volumes={"/jev": weights},
)
def extract_stage1_subset(
    slug: str,
    domain: str,
    revision: str,
    version: str,
    query_rows: list[dict[str, str]],
    excluded_doc_ids: list[str],
    visual_shards: int = 1,
) -> bytes:
    """Extract label-free 3-channel top-200 union Stage-1 cache (Qwen OFF) and commit to Volume."""
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    if version not in {"v2", "v3"}:
        raise ValueError(f"Unsupported corpus version: {version!r}")
    if visual_shards < 1:
        raise ValueError(f"visual_shards must be >= 1, got {visual_shards}")
    if not str(slug).strip():
        raise ValueError("slug must be non-empty")

    q_pairs = validate_query_rows(query_rows)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    gpu_name = str(torch.cuda.get_device_name())
    timings: dict[str, float] = {}
    gpu_started = time.perf_counter()

    vol_dir = Path(VOLUME_OUT_ROOT) / slug
    with tempfile.TemporaryDirectory() as tmpdir:
        t0 = time.perf_counter()
        shard_paths = _fetch_corpus_parquet_files(domain, revision, Path(tmpdir))
        page_ids, page_to_doc, markdown_texts = _load_corpus_metadata(
            shard_paths, need_markdown=(version == "v3"), excluded_doc_ids=excluded_doc_ids
        )

        if version == "v3":
            assert markdown_texts is not None
            texts = markdown_texts
        else:
            weights.reload()
            ocr_path = vol_dir / "ocr_texts.json.gz"
            if not ocr_path.is_file():
                raise FileNotFoundError(f"Missing V2 OCR cache on Volume: {ocr_path}")
            ocr_payload = json.loads(gzip.decompress(ocr_path.read_bytes()).decode("utf-8"))
            ocr_texts = ocr_payload.get("texts")
            if not isinstance(ocr_texts, dict) or set(ocr_texts.keys()) != set(page_ids):
                got_cnt = len(ocr_texts) if isinstance(ocr_texts, dict) else None
                raise ValueError(
                    f"V2 OCR page_ids mismatch for {slug!r}: ocr={got_cnt} vs corpus={len(page_ids)}"
                )
            if "page_to_doc" in ocr_payload and ocr_payload["page_to_doc"] != page_to_doc:
                raise ValueError(f"V2 OCR page_to_doc mismatch for {slug!r}")
            texts = [str(ocr_texts[pid] or "") for pid in page_ids]

        bm25 = BM25Index(texts)
        timings["fetch_and_bm25"] = time.perf_counter() - t0

        with torch.inference_mode():
            # Dense BGE-M3 channel.
            t_dense = time.perf_counter()
            dense = SentenceTransformer(
                BGE,
                revision=BGE_REV,
                device="cuda",
                cache_folder=CACHE,
                local_files_only=True,
                model_kwargs={"torch_dtype": torch.float16},
            )
            dense.max_seq_length = 8192
            dense_index = dense.encode(
                texts,
                batch_size=4,
                normalize_embeddings=True,
                convert_to_tensor=True,
                show_progress_bar=False,
            )
            dense_scores_by_q: list[np.ndarray] = []
            for _, qtext in q_pairs:
                qvec = dense.encode(
                    [qtext],
                    normalize_embeddings=True,
                    convert_to_tensor=True,
                    show_progress_bar=False,
                )[0]
                dense_scores_by_q.append((dense_index @ qvec).float().cpu().numpy().astype(np.float64))
            torch.cuda.synchronize()
            timings["dense_channel"] = time.perf_counter() - t_dense
            del dense, dense_index
            gc.collect()
            torch.cuda.empty_cache()

            # Visual ColQwen2.5 channel.
            t_vis = time.perf_counter()
            visual_processor, visual = _load_colqwen_model()
            if visual_shards == 1:
                vectors_by_pid = _encode_visual_subset(
                    shard_paths, set(page_ids), visual_processor, visual, batch_size=4
                )
            else:
                weights.reload()
                vectors_by_pid = {}
                for idx in range(visual_shards):
                    shard_file = vol_dir / f"visual-shard-{idx:02d}.pt"
                    if not shard_file.is_file():
                        raise FileNotFoundError(f"Missing visual shard on Volume: {shard_file}")
                    payload = torch.load(shard_file, map_location="cpu", weights_only=True)
                    if (payload["domain"], payload["revision"], int(payload["num_shards"])) != (
                        domain,
                        revision,
                        visual_shards,
                    ):
                        raise ValueError(f"Mismatched metadata in {shard_file}")
                    for pid, vec in zip(payload["page_ids"], payload["vectors"], strict=True):
                        if pid in vectors_by_pid:
                            raise ValueError(f"Duplicate page_id {pid!r} across visual shards")
                        vectors_by_pid[pid] = vec
                if set(vectors_by_pid.keys()) != set(page_ids):
                    raise ValueError(
                        f"Visual shards cover {len(vectors_by_pid)} pages != corpus {len(page_ids)}"
                    )

            page_vectors = [vectors_by_pid[pid] for pid in page_ids]
            lengths = torch.tensor([len(v) for v in page_vectors], device="cuda")
            visual_index = torch.nn.utils.rnn.pad_sequence(page_vectors, batch_first=True).to("cuda")
            valid_tokens = torch.arange(visual_index.shape[1], device="cuda")[None, :] < lengths[:, None]

            visual_scores_by_q: list[np.ndarray] = []
            for q_idx, (_, qtext) in enumerate(q_pairs):
                if q_idx % 50 == 0:
                    print(f"[{slug}] Visual query scoring {q_idx}/{len(q_pairs)}", flush=True)
                q_tokens = visual_processor.process_queries([qtext]).to("cuda")
                vec = visual(**q_tokens)[0]
                chunks = []
                for start in range(0, len(page_ids), 96):
                    frag = visual_index[start : start + 96]
                    sim = frag @ vec.T
                    sim.masked_fill_(~valid_tokens[start : start + 96, :, None], -torch.inf)
                    chunks.append(sim.amax(1).float().sum(1))
                visual_scores_by_q.append(torch.cat(chunks).cpu().numpy().astype(np.float64))

            torch.cuda.synchronize()
            timings["visual_channel"] = time.perf_counter() - t_vis
            del visual, visual_index, valid_tokens, page_vectors, vectors_by_pid
            gc.collect()
            torch.cuda.empty_cache()

        # Top-200 union per channel sorted deterministically by UTF-8 page_id asc.
        t_union = time.perf_counter()
        candidates_cache: dict[str, dict[str, Any]] = {}
        for q_idx, (qid, qtext) in enumerate(q_pairs):
            lexical = bm25.search(qtext).astype(np.float64)
            dense_s = dense_scores_by_q[q_idx]
            visual_s = visual_scores_by_q[q_idx]
            full_raw = np.stack((lexical, dense_s, visual_s), axis=1)
            if not np.isfinite(full_raw).all():
                raise ValueError(f"Non-finite channel score for query {qid!r}")

            top_indices: set[int] = set()
            for col in range(3):
                order = ordered_positions(page_ids, full_raw[:, col])
                top_indices.update(order[:CHANNEL_DEPTH])
            subset = sorted(top_indices)
            subset_ids = [page_ids[i] for i in subset]
            subset_raw = full_raw[subset]
            candidates_cache[qid] = {
                "page_ids": subset_ids,
                "raw_scores": subset_raw.tolist(),
            }
        timings["stage1_union"] = time.perf_counter() - t_union

    torch.cuda.synchronize()
    gpu_seconds = time.perf_counter() - gpu_started

    excluded_clean = sorted({str(d).strip() for d in excluded_doc_ids if str(d).strip()})
    stage1_cache_path = vol_dir / "stage1_cache.json.gz"
    stage1_cache_payload = {
        "schema_version": "1.0",
        "slug": slug,
        "dataset": domain,
        "revision": revision,
        "version": version,
        "channel_depth": CHANNEL_DEPTH,
        "page_count": len(page_ids),
        "doc_count": len(set(page_to_doc.values())),
        "query_count": len(q_pairs),
        "page_to_doc": page_to_doc,
        "queries": dict(q_pairs),
        "candidates": candidates_cache,
        "excluded_doc_ids": excluded_clean,
    }
    cache_gz_bytes = gzip.compress(
        json.dumps(stage1_cache_payload, ensure_ascii=False, allow_nan=False).encode("utf-8"),
        mtime=0,
    )
    stage1_sha256 = _sha256_bytes(cache_gz_bytes)
    _atomic_write_bytes(stage1_cache_path, cache_gz_bytes)
    weights.commit()

    manifest = {
        "slug": slug,
        "domain": domain,
        "revision": revision,
        "version": version,
        "page_count": len(page_ids),
        "doc_count": len(set(page_to_doc.values())),
        "query_count": len(q_pairs),
        "channel_depth": CHANNEL_DEPTH,
        "visual_shards": int(visual_shards),
        "stage1_cache_path": str(stage1_cache_path),
        "stage1_sha256": stage1_sha256,
        "gpu_seconds": float(gpu_seconds),
        "gpu": gpu_name,
        "torch": str(torch.__version__),
        "timings_seconds": timings,
    }
    result = {
        "schema_version": "1.0",
        "qrels_read": False,
        "manifest": manifest,
        "page_to_doc": page_to_doc,
        "excluded_doc_ids": excluded_clean,
        "gpu_seconds": float(gpu_seconds),
    }
    _assert_no_forbidden_keys(result)
    return json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8")


@app.local_entrypoint()
def main(
    slug: str,
    manifest_json: str,
    out_summary: str,
    out_p2d: str,
    ledger: str,
    audit_json: str = "",
    calls_log: str = "",
    visual_shards: int = 1,
    projected_usd: float = 0.45,
    domain: str = "",
    revision: str = "",
    version: str = "",
) -> None:
    """Enforce $2.50 budget cap, spawn label-free L4 Stage-1, persist p2d/ledger/overview."""
    if visual_shards < 1:
        raise ValueError(f"visual_shards must be >= 1, got {visual_shards}")
    if not str(slug).strip():
        raise ValueError("slug must be non-empty")

    manifest_payload = json.loads(Path(manifest_json).read_bytes().decode("utf-8"))
    _assert_no_forbidden_keys(manifest_payload)
    if manifest_payload.get("qrels_read") is not False:
        raise ValueError("Locked query manifest must certify qrels_read == False")
    sub = manifest_payload.get("subsets", {}).get(slug)
    if not isinstance(sub, dict):
        raise ValueError(f"Slug {slug!r} missing from manifest {manifest_json}")

    domain = domain or str(sub["repo_id"])
    revision = revision or str(sub["revision"])
    version = version or str(sub["version"])
    excluded_doc_ids = [str(d) for d in sub.get("excluded_doc_ids", [])]
    expected_pages = int(sub["locked_page_count"])
    expected_queries = int(sub["locked_query_count"])
    query_rows = list(sub["queries"])

    if audit_json:
        audit_payload = json.loads(Path(audit_json).read_bytes().decode("utf-8"))
        _assert_no_forbidden_keys(audit_payload)
        if audit_payload.get("qrels_read") is not False:
            raise ValueError("Overlap audit JSON must certify qrels_read == False")
        audit_ex = [str(d) for d in audit_payload.get("excluded_doc_ids", {}).get(slug, [])]
        if set(audit_ex) != set(excluded_doc_ids):
            raise ValueError(f"excluded_doc_ids mismatch between audit and manifest for {slug!r}")

    validate_query_rows(query_rows)

    ledger_path = Path(ledger)
    check_and_record_budget(
        ledger_path,
        step_id=f"preflight:stage1:{slug}",
        gpu_seconds=0.0,
        estimated_next_usd=projected_usd,
        dry_check_only=True,
    )

    out_summary_path = Path(out_summary)
    calls_path = Path(calls_log) if calls_log else out_summary_path.with_suffix(".calls.json")
    calls_path.parent.mkdir(parents=True, exist_ok=True)

    visual_summaries: list[dict[str, Any]] = []
    total_gpu_seconds = 0.0
    result: dict[str, Any] | None = None

    try:
        with calls_path.open("a", encoding="utf-8") as journal:
            if visual_shards > 1:
                vis_calls = []
                for idx in range(visual_shards):
                    call = encode_visual_shard.spawn(
                        slug, domain, revision, excluded_doc_ids, idx, visual_shards
                    )
                    vis_calls.append(call)
                    journal.write(
                        json.dumps(
                            {
                                "step": "encode_visual_shard",
                                "slug": slug,
                                "domain": domain,
                                "shard_index": idx,
                                "num_shards": visual_shards,
                                "app_id": getattr(app, "app_id", None),
                                "function_call_id": call.object_id,
                            }
                        )
                        + "\n"
                    )
                    journal.flush()
                for call in vis_calls:
                    shard_info = json.loads(call.get(timeout=1800).decode("utf-8"))
                    visual_summaries.append(shard_info)
                    total_gpu_seconds += float(shard_info["gpu_seconds"])

            s1_call = extract_stage1_subset.spawn(
                slug, domain, revision, version, query_rows, excluded_doc_ids, visual_shards
            )
            journal.write(
                json.dumps(
                    {
                        "step": "extract_stage1_subset",
                        "slug": slug,
                        "domain": domain,
                        "version": version,
                        "visual_shards": visual_shards,
                        "app_id": getattr(app, "app_id", None),
                        "function_call_id": s1_call.object_id,
                    }
                )
                + "\n"
            )
            journal.flush()

        result = json.loads(s1_call.get(timeout=1800).decode("utf-8"))
        total_gpu_seconds += float(result["gpu_seconds"])
    finally:
        if total_gpu_seconds > 0.0:
            check_and_record_budget(
                ledger_path,
                step_id=f"stage1:{slug}",
                gpu_seconds=total_gpu_seconds,
                metadata={
                    "slug": slug,
                    "domain": domain,
                    "revision": revision,
                    "version": version,
                    "visual_shards": visual_shards,
                    "app_id": getattr(app, "app_id", None),
                },
                allow_record_overrun=True,
            )

    assert result is not None
    _assert_no_forbidden_keys(result)
    if result.get("qrels_read") is not False:
        raise ValueError("Stage-1 result must certify qrels_read == False")
    manifest = result["manifest"]
    if int(manifest["page_count"]) != expected_pages:
        raise ValueError(
            f"Stage-1 page_count {manifest['page_count']} != locked_page_count {expected_pages}"
        )
    if int(manifest["query_count"]) != expected_queries:
        raise ValueError(
            f"Stage-1 query_count {manifest['query_count']} != locked_query_count {expected_queries}"
        )
    if len(result["page_to_doc"]) != expected_pages:
        raise ValueError(
            f"Stage-1 page_to_doc length {len(result['page_to_doc'])} != expected {expected_pages}"
        )

    _write_json_atomic(Path(out_p2d), result["page_to_doc"])
    overview_out = {
        "schema_version": "1.0",
        "qrels_read": False,
        "manifest": manifest,
        "visual_shards": visual_summaries,
        "excluded_doc_ids": result["excluded_doc_ids"],
        "total_gpu_seconds": float(total_gpu_seconds),
        "estimated_cost_usd": float(total_gpu_seconds * RATE_USD_PER_S),
    }
    _write_json_atomic(out_summary_path, overview_out)
    print(json.dumps(overview_out, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False))
