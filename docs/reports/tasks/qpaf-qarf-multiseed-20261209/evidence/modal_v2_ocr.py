"""Label-free Modal CPU Tesseract 5.3.0 M2.3 OCR worker for ViDoRe V2 English subsets."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import subprocess
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import modal

VOLUME_NAME = "jev-khuong"
VOLUME_OUT_ROOT = "/jev/qpaf-qarf-multiseed-20261209"
OCR_LANGUAGE = "eng"
OCR_OEM = 3
OCR_PSM = 3
OCR_TIMEOUT_SECONDS = 15

V2_SPECS: dict[str, dict[str, str]] = {
    "biomedical": {
        "repo_id": "vidore/biomedical_lectures_eng_v2",
        "revision": "e82eb2f3e9f701688e6f3ba41fffad68c5b3b5fa",
    },
    "esg": {
        "repo_id": "vidore/esg_reports_eng_v2",
        "revision": "9c88db1f8b7b5e7a629ed3cbaf1056ee170db9bb",
    },
    "economics": {
        "repo_id": "vidore/economics_reports_eng_v2",
        "revision": "d4fba7cf3d620c42810d961435afcfaaa0678e8d",
    },
}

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

if modal.is_local():
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("tesseract-ocr", "tesseract-ocr-eng")
        .pip_install("pillow==11.1.0", "pyarrow==20.0.0", "huggingface_hub==0.33.4")
        .env(
            {
                "OMP_THREAD_LIMIT": "1",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
            }
        )
    )
else:
    image = modal.Image.debian_slim(python_version="3.11")

app = modal.App("qpaf-multiseed-v2-ocr-20261209")
weights = modal.Volume.from_name(VOLUME_NAME)


def _sha256_bytes(data: bytes) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def _assert_no_forbidden_keys(obj: Any) -> None:
    """Recursively reject forbidden schema keys anywhere in a JSON payload."""
    if isinstance(obj, dict):
        overlap = set(obj.keys()) & FORBIDDEN_FIELDS
        if overlap:
            raise ValueError(f"Payload contains forbidden fields: {sorted(overlap)}")
        for value in obj.values():
            _assert_no_forbidden_keys(value)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_forbidden_keys(item)


def _atomic_write_bytes(dest: Path, raw: bytes) -> None:
    """Write bytes atomically using a sibling temporary file and `os.replace`."""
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


def normalize_ocr_result(
    text: str | None,
    *,
    timed_out: bool = False,
    error: str | None = None,
) -> dict[str, Any]:
    """Normalize a single page's Tesseract outcome while always preserving visual pages."""
    if timed_out:
        return {
            "text": "",
            "status": "OCR_TIMEOUT",
            "preserve_page": True,
            "error": error,
        }
    if error:
        return {
            "text": "",
            "status": "OCR_ERROR",
            "preserve_page": True,
            "error": str(error),
        }
    clean = "" if text is None else str(text).strip()
    if not clean:
        return {
            "text": "",
            "status": "NO_TEXT_DETECTED",
            "preserve_page": True,
            "error": None,
        }
    return {
        "text": clean,
        "status": "OK",
        "preserve_page": True,
        "error": None,
    }


def _assert_label_free_corpus_path(rel_path: str) -> str:
    """Verify an HF dataset subpath stays strictly inside `corpus/*.parquet` (never `qrels`)."""
    clean = "" if rel_path is None else str(rel_path).strip().lstrip("/")
    lower = clean.lower()
    if not clean or "qrel" in lower or ".." in clean.split("/"):
        raise ValueError(f"Refusing label-bearing or unsafe HF path: {rel_path!r}")
    if not (lower.startswith("corpus/") and lower.endswith(".parquet")):
        raise ValueError(f"HF subpath outside corpus/*.parquet allow-list: {rel_path!r}")
    return clean


def _fetch_corpus_parquet_files(domain: str, revision: str, target_dir: Path) -> list[Path]:
    """Download ONLY `corpus/*.parquet` shards from HF API (strictly never `qrels`)."""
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
            raise ValueError(f"Refusing label-bearing resolve URL: {url}")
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


def _run_single_tesseract(
    img_path: Path,
    *,
    timeout_seconds: int = OCR_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Run pinned M2.3 Tesseract (`eng`, `oem=3`, `psm=3`, `OMP_THREAD_LIMIT=1`) on one page."""
    cmd = [
        "tesseract",
        str(img_path),
        "stdout",
        "-l",
        OCR_LANGUAGE,
        "--oem",
        str(OCR_OEM),
        "--psm",
        str(OCR_PSM),
    ]
    env = {**os.environ, "OMP_THREAD_LIMIT": "1", "OMP_NUM_THREADS": "1"}
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
            env=env,
        )
        if proc.returncode != 0:
            err_msg = (proc.stderr or "").strip() or f"tesseract exit {proc.returncode}"
            return normalize_ocr_result("", timed_out=False, error=err_msg)
        return normalize_ocr_result(proc.stdout, timed_out=False, error=None)
    except subprocess.TimeoutExpired:
        return normalize_ocr_result(
            "",
            timed_out=True,
            error=f"Tesseract timeout after {timeout_seconds}s",
        )
    except Exception as exc:
        return normalize_ocr_result("", timed_out=False, error=f"{type(exc).__name__}: {exc}")
    finally:
        try:
            img_path.unlink(missing_ok=True)
        except OSError:
            pass


def assemble_ocr_payload(
    *,
    slug: str,
    domain: str,
    revision: str,
    excluded_doc_ids: list[str],
    page_records: list[dict[str, Any]],
    raw_page_count: int,
    excluded_page_count: int,
    tesseract_version: str,
    elapsed_seconds: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build Volume `ocr_texts.json.gz` payload and compact text-free overview dict."""
    if not str(slug).strip():
        raise ValueError("slug must be non-empty")

    sorted_records = sorted(
        page_records,
        key=lambda rec: str(rec["corpus_id"]).encode("utf-8"),
    )
    page_ids: list[str] = []
    page_to_doc: dict[str, str] = {}
    texts: dict[str, str] = {}
    statuses: dict[str, str] = {}
    errors: dict[str, str] = {}
    status_counts: dict[str, int] = {
        "OK": 0,
        "NO_TEXT_DETECTED": 0,
        "OCR_TIMEOUT": 0,
        "OCR_ERROR": 0,
    }
    seen_pids: set[str] = set()

    for rec in sorted_records:
        pid = str(rec["corpus_id"]).strip()
        did = str(rec["doc_id"]).strip()
        if not pid or not did:
            raise ValueError(f"Empty corpus_id or doc_id in OCR record: {rec!r}")
        if pid in seen_pids:
            raise ValueError(f"Duplicate corpus_id in OCR records: {pid!r}")
        seen_pids.add(pid)

        res = rec["result"]
        if res.get("preserve_page") is not True:
            raise ValueError(f"OCR record for {pid!r} failed preserve_page invariant")
        status = str(res["status"])
        status_counts[status] = status_counts.get(status, 0) + 1
        page_ids.append(pid)
        page_to_doc[pid] = did
        texts[pid] = str(res["text"])
        statuses[pid] = status
        if res.get("error"):
            errors[pid] = str(res["error"])

    canonical_texts_bytes = json.dumps(
        texts, sort_keys=True, ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    texts_sha256 = _sha256_bytes(canonical_texts_bytes)
    out_path = str(Path(VOLUME_OUT_ROOT) / slug / "ocr_texts.json.gz")

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "qrels_read": False,
        "slug": slug,
        "domain": domain,
        "revision": revision,
        "excluded_doc_ids": sorted({str(d).strip() for d in excluded_doc_ids if str(d).strip()}),
        "ocr_policy": {
            "language": OCR_LANGUAGE,
            "oem": OCR_OEM,
            "psm": OCR_PSM,
            "omp_thread_limit": 1,
            "timeout_seconds": OCR_TIMEOUT_SECONDS,
            "preprocessing": "none",
        },
        "tesseract_version": str(tesseract_version).strip(),
        "page_count": len(page_ids),
        "doc_count": len(set(page_to_doc.values())),
        "raw_page_count": int(raw_page_count),
        "excluded_page_count": int(excluded_page_count),
        "preserved_pages": len(page_ids),
        "status_counts": status_counts,
        "texts_sha256": texts_sha256,
        "page_ids": page_ids,
        "page_to_doc": page_to_doc,
        "texts": texts,
        "statuses": statuses,
        "errors": errors,
        "elapsed_seconds": float(elapsed_seconds),
    }
    overview: dict[str, Any] = {
        "schema_version": "1.0",
        "qrels_read": False,
        "slug": slug,
        "domain": domain,
        "revision": revision,
        "excluded_doc_ids": payload["excluded_doc_ids"],
        "raw_page_count": int(raw_page_count),
        "excluded_page_count": int(excluded_page_count),
        "page_count": len(page_ids),
        "doc_count": len(set(page_to_doc.values())),
        "preserved_pages": len(page_ids),
        "status_counts": status_counts,
        "tesseract_version": payload["tesseract_version"],
        "texts_sha256": texts_sha256,
        "ocr_texts_path": out_path,
        "elapsed_seconds": float(elapsed_seconds),
    }
    _assert_no_forbidden_keys(payload)
    _assert_no_forbidden_keys(overview)
    return payload, overview


@app.function(
    image=image,
    cpu=8,
    memory=8192,
    timeout=1800,
    retries=0,
    volumes={"/jev": weights},
)
def ocr_v2_subset(
    slug: str,
    domain: str,
    revision: str,
    excluded_doc_ids: list[str],
    workers: int = 8,
) -> bytes:
    """Run Tesseract 5.3.0 M2.3 OCR on non-excluded ViDoRe V2 corpus images on Modal CPU."""
    import pyarrow.parquet as pq
    from PIL import Image

    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")

    tesseract_raw = subprocess.check_output(
        ["tesseract", "--version"], text=True, stderr=subprocess.STDOUT
    ).strip()
    tesseract_version = tesseract_raw.splitlines()[0] if tesseract_raw else "unknown"
    excluded_set = {str(d).strip() for d in excluded_doc_ids if str(d).strip()}

    started = time.perf_counter()
    raw_page_count = 0
    excluded_page_count = 0
    jobs: list[tuple[str, str, Path]] = []
    seen_pids: set[str] = set()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        shard_paths = _fetch_corpus_parquet_files(domain, revision, tmp_path)
        img_dir = tmp_path / "pages"
        img_dir.mkdir(parents=True, exist_ok=True)

        img_idx = 0
        for shard in shard_paths:
            pf = pq.ParquetFile(shard)
            schema_names = set(pf.schema_arrow.names)
            cid_col = "corpus-id" if "corpus-id" in schema_names else "corpus_id"
            did_col = "doc-id" if "doc-id" in schema_names else "doc_id"
            if cid_col not in schema_names or did_col not in schema_names or "image" not in schema_names:
                raise ValueError(
                    f"Corpus shard {shard.name} missing required V2 columns; found {sorted(schema_names)}"
                )
            selected_cols = [cid_col, did_col, "image"]
            for batch in pf.iter_batches(batch_size=32, columns=selected_cols):
                for row in batch.to_pylist():
                    raw_page_count += 1
                    raw_pid = row[cid_col]
                    raw_did = row[did_col]
                    if raw_pid is None or raw_did is None:
                        raise ValueError(f"Null corpus_id or doc_id in {shard.name}")
                    pid = str(raw_pid).strip()
                    did = str(raw_did).strip()
                    if not pid or not did:
                        raise ValueError(f"Empty corpus_id or doc_id in {shard.name}")
                    if pid in seen_pids:
                        raise ValueError(f"Duplicate corpus_id {pid!r} in {shard.name}")
                    seen_pids.add(pid)
                    if did in excluded_set:
                        excluded_page_count += 1
                        continue

                    raw_img = row["image"]
                    img_bytes = (
                        raw_img.get("bytes")
                        if isinstance(raw_img, dict)
                        else (bytes(raw_img) if raw_img is not None else b"")
                    )
                    if not img_bytes:
                        raise ValueError(f"Empty image bytes for corpus_id={pid!r}")
                    out_png = img_dir / f"{img_idx:06d}.png"
                    img_idx += 1
                    with Image.open(io.BytesIO(img_bytes)) as img:
                        img.convert("RGB").save(out_png, format="PNG")
                    jobs.append((pid, did, out_png))

        page_records: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=int(workers)) as pool:
            future_map = {
                pool.submit(_run_single_tesseract, img_path): (pid, did)
                for pid, did, img_path in jobs
            }
            for done_count, future in enumerate(as_completed(future_map), start=1):
                pid, did = future_map[future]
                res = future.result()
                page_records.append({"corpus_id": pid, "doc_id": did, "result": res})
                if done_count % 200 == 0 or done_count == len(jobs):
                    print(
                        f"[{slug}] OCR {done_count}/{len(jobs)} pages ({time.perf_counter() - started:.1f}s)",
                        flush=True,
                    )

    elapsed = time.perf_counter() - started
    payload, overview = assemble_ocr_payload(
        slug=slug,
        domain=domain,
        revision=revision,
        excluded_doc_ids=excluded_doc_ids,
        page_records=page_records,
        raw_page_count=raw_page_count,
        excluded_page_count=excluded_page_count,
        tesseract_version=tesseract_version,
        elapsed_seconds=elapsed,
    )
    gz_bytes = gzip.compress(
        json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8"),
        mtime=0,
    )
    ocr_sha256 = _sha256_bytes(gz_bytes)
    overview["ocr_sha256"] = ocr_sha256

    dest_path = Path(VOLUME_OUT_ROOT) / slug / "ocr_texts.json.gz"
    _atomic_write_bytes(dest_path, gz_bytes)
    weights.commit()

    return json.dumps(overview, sort_keys=True, ensure_ascii=False, allow_nan=False).encode(
        "utf-8"
    )


@app.local_entrypoint()
def main(
    slug: str,
    domain: str = "",
    revision: str = "",
    audit_json: str = "",
    out_summary: str = "",
    calls_log: str = "",
    workers: int = 8,
) -> None:
    """Spawn label-free Modal CPU OCR for one ViDoRe V2 subset and persist compact overview JSON."""
    if not str(slug).strip():
        raise ValueError("slug must be non-empty")

    excluded_doc_ids: list[str] = []
    if audit_json:
        audit_payload = json.loads(Path(audit_json).read_bytes().decode("utf-8"))
        _assert_no_forbidden_keys(audit_payload)
        if audit_payload.get("qrels_read") is not False:
            raise ValueError("Audit JSON must certify qrels_read == False")
        excluded_doc_ids = [
            str(d) for d in audit_payload.get("excluded_doc_ids", {}).get(slug, [])
        ]
        spec_info = audit_payload.get("confirmation_specs", {}).get(slug, {})
        if not domain and spec_info.get("repo_id"):
            domain = str(spec_info["repo_id"])
        if not revision and spec_info.get("revision"):
            revision = str(spec_info["revision"])

    if (not domain or not revision) and slug in V2_SPECS:
        domain = domain or V2_SPECS[slug]["repo_id"]
        revision = revision or V2_SPECS[slug]["revision"]
    if not domain or not revision:
        raise ValueError(f"domain and revision are required for slug={slug!r}")

    out_path = Path(out_summary) if out_summary else Path(f"{slug}-ocr-overview.json")
    calls_path = Path(calls_log) if calls_log else out_path.with_suffix(".calls.json")
    calls_path.parent.mkdir(parents=True, exist_ok=True)

    call = ocr_v2_subset.spawn(slug, domain, revision, excluded_doc_ids, workers)
    with calls_path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "step": "ocr_v2_subset",
                    "slug": slug,
                    "domain": domain,
                    "revision": revision,
                    "app_id": getattr(app, "app_id", None),
                    "function_call_id": call.object_id,
                }
            )
            + "\n"
        )
        handle.flush()

    raw_bytes = call.get(timeout=1800)
    overview = json.loads(raw_bytes.decode("utf-8"))
    _assert_no_forbidden_keys(overview)
    if overview.get("qrels_read") is not False:
        raise ValueError("OCR output must certify qrels_read == False")
    if "texts" in overview:
        raise ValueError("OCR overview must not return raw OCR texts locally")

    _write_json_atomic(out_path, overview)
    print(json.dumps(overview, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False))
