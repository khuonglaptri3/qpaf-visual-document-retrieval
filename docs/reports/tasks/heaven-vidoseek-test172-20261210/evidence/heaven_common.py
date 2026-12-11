"""Pure-Python core math, M2.8 parity, 3eea5ca6 scoring, AB/BA, escrow, and bootstrap."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
import numbers
import os
from pathlib import Path
import random
import re
import shutil
import time
from typing import Any, Callable, Sequence
import uuid


INITIAL_CAP_USD: float = 3.50
CAP_USD: float = 8.00
L4_RATE_USD_PER_S: float = 0.000206
OVERHEAD_BUFFER_SECONDS: int = 120
HEAVEN_COMMIT: str = "3eea5ca61f492d3fa18594d455ee10024932f851"

PINNED_HF_REVISIONS: dict[str, str] = {
    "juliozhao/DocLayout-YOLO-DocStructBench": "8c3299a30b8ff29a1503c4431b035b93220f7b11",
    "MrLight/dse-qwen2-2b-mrl-v1": "3fde4464ea72da2a863ed8fa51f0f1b8045f0426",
    "Qwen/Qwen2.5-VL-3B-Instruct": "66285546d2b821cf421d4f5eb2576359d3770cd3",
    "vidore/colqwen2.5-v0.2": "dcbe8d9cede518bce830488364ba0e40c873645b",
    "vidore/colqwen2.5-base": "92908120384b7a2110c5beda3ab29cbdb2c08e49",
    "BAAI/bge-m3": "5617a9f61b028005a4858fdac845db406aefb181",
    "Qwen/Qwen3-Reranker-4B": "22e683669bc0f0bd69640a1354a6d0aebcfeede5",
}

QWEN_PROMPT_SHA256: str = "8011f489671bc8d9b2f41df788c3f1635754dddcc6a7fc31a26168406fb5c70c"

FROZEN_INPUT_SHA256: dict[str, str] = {
    "cohort.json": "96cb42e46d2d2309d4dd35dfcf5288b286921424e3dba20a90e3df311f3d6698",
    "queries.json": "e7994373c9fd5157cde0fb0c5a1440c37c275b85fa19b2b0b566f61d584c4ab4",
    "test_ids.txt": "d34210f901759a4f174da0c6c2e9b810616dcb33a71a0bd128a25d5d8d12e6f6",
    "page_hashes.csv": "f09d8d5509b44291df6a4c3e7ff41a7e64241eeafff04ae514d96d867ab94d67",
    "resolved_pages.json": "d3a6b633b70fcd0e63a0bf94122e876ed5e7677e000d7320f71243e3a0a3eb8c",
    "raw_scores.parquet": "56d0c82efda9264c117611ddd7135fe2384b68a3ec60fbdfd80fb964c386622b",
    "qrels_test_sealed.json": "05eaaa810e47d35d4eb06b3d36a05f03b002ec9d3c5ee6bce5fc27d2e336d154",
    "test_predictions.csv.gz": "3678f4a20bf4c495c27f3de6c7835a22bfaf435423bb5df20aa61361093bca50",
}

ABBA_SEED: int = 20261210
BOOTSTRAP_SEED: int = 20261209
BOOTSTRAP_DRAWS: int = 10000
STATIC_ANCHOR: tuple[float, float, float] = (0.0, 0.1, 0.9)
F9_LAMBDA: float = 0.9
STATIC_LAMBDA: float = 0.8
QUERY_COUNT: int = 172
PAGE_COUNT: int = 5385

_M28_CHANNELS: tuple[str, ...] = ("bm25", "dense", "visual")
_VALID_LEDGER_STATUSES: frozenset[str] = frozenset({"reserved", "completed", "timeout_or_cancelled"})
_RECONCILE_STATUSES: frozenset[str] = frozenset({"completed", "timeout_or_cancelled"})
_PILOT_BUCKETS: tuple[tuple[str, int, int, int], ...] = (
    ("4_9", 4, 9, 1),
    ("10_20", 10, 20, 2),
    ("21_23", 21, 23, 1),
    ("24_25", 24, 25, 1),
)
_PILOT_METRIC_REQUIRED_KEYS: tuple[str, ...] = (
    "dla_pages_per_s",
    "assemble_pages_per_s",
    "vspage_dse_pages_per_s",
    "vspage_chunk_ratio",
    "dse_pages_per_s",
    "colqwen_pages_per_s",
    "batch_c1a_seconds_est",
    "heaven_online_ms_per_query",
    "f9_static_both_arms_ms_per_query",
)
_SHARD_TIMEOUT_TARGET_S: int = 1800
_MIN_JOB_TIMEOUT_S: int = 300
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")


class BudgetExceededError(RuntimeError):
    """Raised when an escrow reservation or reconciled spend exceeds the USD cap."""


def _require_nonempty_str(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a non-empty string, got {type(value).__name__}")
    stripped = value.strip()
    if not stripped or value != stripped or any(ch in value for ch in "\r\n\t"):
        raise ValueError(f"{name} must be a non-empty unpadded single-line string, got {value!r}")
    return value


def _require_non_bool_int(value: Any, name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or type(value).__name__ == "bool_" or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    out = int(value)
    if minimum is not None and out < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {out}")
    return out


def _require_finite_real(
    value: Any,
    name: str,
    *,
    allow_negative: bool = True,
    allow_zero: bool = True,
) -> float:
    if isinstance(value, bool) or type(value).__name__ == "bool_" or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if not allow_negative and out < 0.0:
        raise ValueError(f"{name} must be >= 0, got {out}")
    if not allow_zero and out == 0.0:
        raise ValueError(f"{name} must be non-zero, got {out}")
    return out


def _validate_unique_ids(values: Sequence[str], name: str) -> list[str]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or not values:
        raise ValueError(f"{name} must be a non-empty sequence of strings")
    cleaned = [_require_nonempty_str(item, f"{name}[{idx}]") for idx, item in enumerate(values)]
    if len(set(cleaned)) != len(cleaned):
        raise ValueError(f"{name} must not contain duplicates")
    return cleaned


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink()


def _atomic_write_json(path: Path, payload: Any) -> None:
    raw = (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode(
        "utf-8"
    )
    _atomic_write_bytes(path, raw)


def _require_hex40(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a 40-char hex SHA, got {value!r}")
    norm = value.strip().lower()
    if not _HEX40_RE.fullmatch(norm):
        raise ValueError(f"{label} must be a 40-char lowercase hex SHA, got {value!r}")
    return norm


def verify_hf_refs_main_pinned(hub_dir: Path, pinned_revs: dict[str, str]) -> dict[str, Any]:
    """Verify every repo in `pinned_revs` has `refs/main` and `snapshots/<rev>` matching exact SHA."""
    if not isinstance(pinned_revs, dict) or not pinned_revs:
        raise ValueError("pinned_revs must be a non-empty mapping of repo_id -> 40-char SHA")

    hub_root = Path(hub_dir)
    if not hub_root.is_dir():
        raise ValueError(f"HF hub cache directory does not exist: {hub_root}")

    verified_repos: dict[str, dict[str, str]] = {}
    for repo_id, raw_rev in pinned_revs.items():
        repo_str = _require_nonempty_str(repo_id, "repo_id")
        if "/" not in repo_str:
            raise ValueError(f"Invalid HF repo_id {repo_str!r}")
        expected_rev = _require_hex40(raw_rev, f"pinned_revs[{repo_str!r}]")

        repo_dir = hub_root / f"models--{repo_str.replace('/', '--')}"
        ref_main = repo_dir / "refs" / "main"
        snap_dir = repo_dir / "snapshots" / expected_rev
        if not ref_main.is_file():
            raise ValueError(f"Missing HF refs/main for {repo_str}: {ref_main}")
        actual_rev = ref_main.read_text(encoding="utf-8").strip().lower()
        if actual_rev != expected_rev:
            raise ValueError(
                f"HF refs/main mismatch for {repo_str}: expected {expected_rev}, got {actual_rev!r}"
            )
        if not snap_dir.is_dir() or not any(snap_dir.iterdir()):
            raise ValueError(f"Missing or empty HF snapshot directory for {repo_str}: {snap_dir}")
        verified_repos[repo_str] = {
            "revision": expected_rev,
            "snapshot_dir": str(snap_dir),
            "refs_main": str(ref_main),
        }

    return {
        "verified": True,
        "hub_dir": str(hub_root),
        "repos": verified_repos,
    }


def _copy_file_dereferenced(task: tuple[Path, Path, int]) -> int:
    real_src, dst_file, expected_size = task
    if dst_file.is_symlink() or dst_file.exists():
        dst_file.unlink()
    tmp = dst_file.with_name(f".{dst_file.name}.{uuid.uuid4().hex}.tmp")
    try:
        shutil.copy2(real_src, tmp, follow_symlinks=True)
        os.replace(tmp, dst_file)
    finally:
        if tmp.exists():
            tmp.unlink()
    return expected_size


def stage_hf_repos_to_local_nvme(
    src_hub_dir: Path,
    dst_hub_dir: Path,
    pinned_revs: dict[str, str],
    *,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Copy pinned HF snapshots from FUSE to local NVMe, dereferencing symlinks and pinning `refs/main`."""
    t0 = time.perf_counter()
    workers = _require_non_bool_int(max_workers, "max_workers", minimum=1)
    if not isinstance(pinned_revs, dict) or not pinned_revs:
        raise ValueError("pinned_revs must be a non-empty mapping of repo_id -> 40-char SHA")

    src_hub = Path(src_hub_dir)
    dst_hub = Path(dst_hub_dir)
    if not src_hub.is_dir():
        raise FileNotFoundError(f"Source HF hub cache directory does not exist: {src_hub}")
    dst_hub.mkdir(parents=True, exist_ok=True)

    copy_tasks: list[tuple[Path, Path, int]] = []
    for repo_id, raw_rev in pinned_revs.items():
        repo_str = _require_nonempty_str(repo_id, "repo_id")
        if "/" not in repo_str:
            raise ValueError(f"Invalid HF repo_id {repo_str!r}")
        expected_rev = _require_hex40(raw_rev, f"pinned_revs[{repo_str!r}]")

        repo_dir_name = f"models--{repo_str.replace('/', '--')}"
        src_snap = src_hub / repo_dir_name / "snapshots" / expected_rev
        if not src_snap.is_dir():
            raise FileNotFoundError(f"Missing source HF snapshot for {repo_str}: {src_snap}")

        dst_repo = dst_hub / repo_dir_name
        dst_snap = dst_repo / "snapshots" / expected_rev
        dst_snap.mkdir(parents=True, exist_ok=True)

        repo_has_files = False
        for root_str, _, filenames in os.walk(src_snap, followlinks=True):
            root_path = Path(root_str)
            for fname in filenames:
                repo_has_files = True
                src_file = root_path / fname
                real_src = Path(os.path.realpath(src_file))
                if not real_src.is_file():
                    raise FileNotFoundError(
                        f"Broken HF snapshot entry for {repo_str}: {src_file} -> {real_src}"
                    )
                rel = src_file.relative_to(src_snap)
                dst_file = dst_snap / rel
                src_size = real_src.stat().st_size
                if not dst_file.is_symlink() and dst_file.is_file() and dst_file.stat().st_size == src_size:
                    continue
                copy_tasks.append((real_src, dst_file, src_size))

        if not repo_has_files:
            raise ValueError(f"Missing or empty HF snapshot directory for {repo_str}: {src_snap}")

        # Write exact 40-char rev with NO trailing newline (huggingface_hub does not strip refs/main).
        _atomic_write_bytes(dst_repo / "refs" / "main", expected_rev.encode("utf-8"))

    for _, dst_file, _ in copy_tasks:
        dst_file.parent.mkdir(parents=True, exist_ok=True)

    bytes_copied = 0
    if copy_tasks:
        with ThreadPoolExecutor(max_workers=min(workers, len(copy_tasks))) as pool:
            futures = [pool.submit(_copy_file_dereferenced, task) for task in copy_tasks]
            for fut in futures:
                bytes_copied += fut.result()

    verify_hf_refs_main_pinned(dst_hub, pinned_revs)
    return {
        "staged_repos": len(pinned_revs),
        "files_copied": len(copy_tasks),
        "bytes_copied": bytes_copied,
        "elapsed_seconds": float(time.perf_counter() - t0),
    }


def _l2_normalize_last_axis(arr: Any, eps: float = 1e-12) -> Any:
    import numpy as np

    data = np.asarray(arr, dtype=np.float64)
    if data.size == 0:
        return data
    norms = np.maximum(np.linalg.norm(data, axis=-1, keepdims=True), eps)
    return data / norms


def _heaven_clean_name(fname: str) -> str:
    return fname.replace(".png", "").replace(".jpg", "").replace(".jpeg", "")


def _heaven_split_page_name(page_name: str, split_key: str = "_") -> tuple[str, int]:
    cleaned = _heaven_clean_name(page_name)
    if split_key not in cleaned:
        raise ValueError(f"Missing split_key {split_key!r} in {page_name!r}")
    parts = cleaned.split(split_key)
    return split_key.join(parts[:-1]), int(parts[-1])


def select_pilot_documents(page_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Deterministically select 5 label-free pilot documents across 4 page-count buckets."""
    if not page_rows:
        raise ValueError("page_rows must be non-empty")

    seen_pages: set[str] = set()
    seen_doc_pages: set[tuple[str, int]] = set()
    doc_counts: dict[str, int] = {}

    for idx, row in enumerate(page_rows):
        if not isinstance(row, dict):
            raise ValueError(f"page_rows[{idx}] must be a dict")
        page_id = _require_nonempty_str(row.get("page_id"), f"page_rows[{idx}].page_id")
        doc_id = _require_nonempty_str(row.get("document_id"), f"page_rows[{idx}].document_id")
        raw_page_num = row.get("page_number")
        page_num = _require_non_bool_int(
            int(raw_page_num) if isinstance(raw_page_num, str) and raw_page_num.isdigit() else raw_page_num,
            f"page_rows[{idx}].page_number",
            minimum=1,
        )
        if page_id in seen_pages:
            raise ValueError(f"Duplicate page_id in page_rows: {page_id!r}")
        if (doc_id, page_num) in seen_doc_pages:
            raise ValueError(f"Duplicate (document_id, page_number): {(doc_id, page_num)!r}")
        seen_pages.add(page_id)
        seen_doc_pages.add((doc_id, page_num))
        doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1

    sorted_docs = sorted(doc_counts)
    buckets: dict[str, list[str]] = {}
    selected: list[str] = []
    for bucket_name, lo, hi, needed in _PILOT_BUCKETS:
        eligible = [d for d in sorted_docs if lo <= doc_counts[d] <= hi]
        if len(eligible) < needed:
            raise ValueError(
                f"Pilot bucket {bucket_name} ({lo}..{hi} pages) needs {needed} doc(s), found {len(eligible)}"
            )
        chosen = eligible[:needed]
        buckets[bucket_name] = chosen
        selected.extend(chosen)

    page_counts = {doc_id: doc_counts[doc_id] for doc_id in selected}
    return {
        "document_ids": selected,
        "page_counts": page_counts,
        "total_pages": sum(page_counts.values()),
        "buckets": buckets,
    }


def verify_5385_page_mapping(
    page_rows: Sequence[dict[str, Any]],
    existing_image_page_ids: Sequence[str] | None = None,
    *,
    expected_count: int = PAGE_COUNT,
) -> dict[str, Any]:
    """Verify 1-1 page_id <-> {document_id}_{page_number}.png round-trip and disk image set."""
    exp_count = _require_non_bool_int(expected_count, "expected_count", minimum=1)
    seen_page_ids: set[str] = set()
    native_to_page: dict[str, str] = {}
    docs: set[str] = set()
    collisions = 0
    roundtrip_errors = 0

    for idx, row in enumerate(page_rows):
        if not isinstance(row, dict):
            raise ValueError(f"page_rows[{idx}] must be a dict")
        page_id = _require_nonempty_str(row.get("page_id"), f"page_rows[{idx}].page_id")
        doc_id = _require_nonempty_str(row.get("document_id"), f"page_rows[{idx}].document_id")
        raw_page_num = row.get("page_number")
        page_num = _require_non_bool_int(
            int(raw_page_num) if isinstance(raw_page_num, str) and raw_page_num.isdigit() else raw_page_num,
            f"page_rows[{idx}].page_number",
            minimum=1,
        )
        docs.add(doc_id)

        if page_id in seen_page_ids:
            collisions += 1
        seen_page_ids.add(page_id)

        stem = f"{doc_id}_{page_num}"
        fname = f"{stem}.png"
        for native_key in (stem, fname):
            prev = native_to_page.get(native_key)
            if prev is not None and prev != page_id:
                collisions += 1
            else:
                native_to_page[native_key] = page_id

        try:
            cleaned = _heaven_clean_name(fname)
            parsed_doc, parsed_num = _heaven_split_page_name(fname, "_")
            if (
                cleaned != stem
                or parsed_doc != doc_id
                or parsed_num != page_num
                or native_to_page.get(fname) != page_id
                or native_to_page.get(stem) != page_id
            ):
                roundtrip_errors += 1
        except (ValueError, TypeError):
            roundtrip_errors += 1

    missing_images = 0
    extra_images = 0
    if existing_image_page_ids is not None:
        existing_list = [
            _require_nonempty_str(pid, f"existing_image_page_ids[{idx}]")
            for idx, pid in enumerate(existing_image_page_ids)
        ]
        existing_set = set(existing_list)
        if len(existing_set) != len(existing_list):
            collisions += len(existing_list) - len(existing_set)
        missing_images = len(seen_page_ids - existing_set)
        extra_images = len(existing_set - seen_page_ids)

    page_count = len(seen_page_ids)
    passed = (
        page_count == exp_count
        and len(page_rows) == exp_count
        and collisions == 0
        and roundtrip_errors == 0
        and missing_images == 0
        and extra_images == 0
    )
    return {
        "page_count": page_count,
        "document_count": len(docs),
        "collisions": collisions,
        "roundtrip_errors": roundtrip_errors,
        "missing_images": missing_images,
        "extra_images": extra_images,
        "passed": passed,
    }


def classify_assemble_branch(
    num_title_regions: int,
    page_len: int,
    *,
    region_min_threshold: int = 4,
    chunk_threshold: int = 20,
    min_concat_threshold: int = 3,
) -> str:
    """Classify which upstream HEAVEN Assemble branch a document follows."""
    regions = _require_non_bool_int(num_title_regions, "num_title_regions", minimum=0)
    pages = _require_non_bool_int(page_len, "page_len", minimum=0)
    reg_min = _require_non_bool_int(region_min_threshold, "region_min_threshold", minimum=0)
    chunk_thr = _require_non_bool_int(chunk_threshold, "chunk_threshold", minimum=0)
    min_concat = _require_non_bool_int(min_concat_threshold, "min_concat_threshold", minimum=0)

    if regions < reg_min:
        return "case1_naive_concat" if pages <= min_concat else "case1_grid_concat"
    if pages <= chunk_thr:
        return "case2_single_vspage"
    return "case3_chunked_vspage"


def install_naive_concat_shim(
    utils_module: Any,
    *,
    assemble_module: Any = None,
    writer: Callable[[str, Any], Any] | None = None,
) -> dict[str, Any]:
    """Patch upstream indexing/vs-page/utils.py:96 NameError (`page_imgs`) in memory only."""
    tracker: dict[str, Any] = {"invocations": 0, "written_paths": []}

    def _shimmed_naive_concat(images: Sequence[Any], output_path: str) -> Any:
        import numpy as np

        if not images:
            raise ValueError("naive_concat requires at least one image")
        cv2_mod = getattr(utils_module, "cv2", None)
        if cv2_mod is None:
            import cv2 as cv2_mod  # type: ignore[no-redef]

        widths = [int(img.shape[1]) for img in images]
        heights = [int(img.shape[0]) for img in images]
        if sum(widths) > sum(heights):
            min_width = min(widths)
            resized = [
                cv2_mod.resize(img, (min_width, max(1, int(img.shape[0] * min_width / img.shape[1]))))
                for img in images
            ]
            concatenated = np.vstack(resized)
        else:
            min_height = min(heights)
            resized = [
                cv2_mod.resize(img, (max(1, int(img.shape[1] * min_height / img.shape[0])), min_height))
                for img in images
            ]
            concatenated = np.hstack(resized)

        out_str = str(output_path)
        if writer is not None:
            writer(out_str, concatenated)
        else:
            cv2_mod.imwrite(out_str, concatenated)
        tracker["invocations"] += 1
        tracker["written_paths"].append(out_str)
        return concatenated

    utils_module.naive_concat = _shimmed_naive_concat
    if assemble_module is not None:
        assemble_module.naive_concat = _shimmed_naive_concat
    return tracker


def expand_candidates_single_query(
    bm25_row: Any,
    dense_row: Any,
    visual_row: Any,
    page_ids: Sequence[str],
    documents: Sequence[str],
    *,
    top_k: int = 200,
    rrf_k: int = 60,
) -> dict[str, Any]:
    """Exact single-query equivalent of qpaf.m28.expansion.build_expanded_candidates."""
    import numpy as np

    pids = _validate_unique_ids(page_ids, "page_ids")
    if not isinstance(documents, Sequence) or isinstance(documents, (str, bytes)) or len(documents) != len(pids):
        raise ValueError("documents must align 1-1 with page_ids")
    docs = [_require_nonempty_str(doc, f"documents[{idx}]") for idx, doc in enumerate(documents)]
    k_val = _require_non_bool_int(top_k, "top_k", minimum=1)
    rrf_k_val = _require_non_bool_int(rrf_k, "rrf_k", minimum=1)

    n_pages = len(pids)
    raw_rows = {"bm25": bm25_row, "dense": dense_row, "visual": visual_row}
    arrays: dict[str, np.ndarray] = {}
    for channel in _M28_CHANNELS:
        vec = np.ascontiguousarray(raw_rows[channel], dtype=np.float64)
        if vec.shape != (n_pages,) or not np.isfinite(vec).all():
            raise ValueError(f"{channel}_row must be a finite 1D array of length {n_pages}")
        arrays[channel] = vec

    page_names = np.asarray(pids)
    depth = min(k_val, n_pages)
    cap = len(_M28_CHANNELS) * depth

    c0: set[int] = set()
    rrf = np.zeros(n_pages, dtype=np.float64)
    rank_grid = np.arange(1, n_pages + 1, dtype=np.int64)
    for channel in _M28_CHANNELS:
        order = np.lexsort((page_names, -arrays[channel]))
        c0.update(int(idx) for idx in order[:depth])
        ranks = np.empty(n_pages, dtype=np.int64)
        ranks[order] = rank_grid
        rrf = rrf + 1.0 / (rrf_k_val + ranks)

    doc_names = sorted(set(docs))
    doc_codes = np.searchsorted(np.asarray(doc_names), np.asarray(docs))
    best_doc_rrf = np.full(len(doc_names), -np.inf, dtype=np.float64)
    np.maximum.at(best_doc_rrf, doc_codes, rrf)
    selected_code = int(np.flatnonzero(best_doc_rrf == best_doc_rrf.max())[0])
    selected_doc = doc_names[selected_code]

    members = np.flatnonzero(doc_codes == selected_code)
    missing = sorted(
        (int(i) for i in members if int(i) not in c0),
        key=lambda i: (-rrf[i], pids[i]),
    )
    added = missing[: max(cap - len(c0), 0)]
    indices = sorted(c0 | set(added), key=pids.__getitem__)
    raw_matrix = np.column_stack([arrays[channel][indices] for channel in _M28_CHANNELS])
    return {
        "indices": indices,
        "page_ids": [pids[i] for i in indices],
        "raw_matrix": raw_matrix,
        "selected_document_id": selected_doc,
        "selected_document_rrf": float(rrf[members].max()),
        "base_count": len(c0),
        "added_count": len(added),
        "final_count": len(indices),
    }


def _validate_heaven_corpus(
    vs_page_emb: Any,
    page_emb: Any,
    page_to_chunk_indices: Sequence[Sequence[int]],
    image_emb: Any,
    page_ids: Sequence[str],
) -> tuple[list[str], Any, Any, Any, list[list[int]]]:
    import numpy as np

    pids = _validate_unique_ids(page_ids, "page_ids")
    n_pages = len(pids)
    vs_arr = _l2_normalize_last_axis(np.asarray(vs_page_emb, dtype=np.float64))
    pg_arr = _l2_normalize_last_axis(np.asarray(page_emb, dtype=np.float64))
    im_arr = _l2_normalize_last_axis(np.asarray(image_emb, dtype=np.float64))
    if vs_arr.ndim != 2 or pg_arr.ndim != 2 or im_arr.ndim != 3:
        raise ValueError("Invalid embedding dimensionality for HEAVEN scoring")
    if pg_arr.shape[0] != n_pages or im_arr.shape[0] != n_pages or vs_arr.shape[1] != pg_arr.shape[1]:
        raise ValueError("HEAVEN page embeddings and page_ids count mismatch")
    if len(page_to_chunk_indices) != n_pages:
        raise ValueError("page_to_chunk_indices length must match page_ids")

    n_chunks = vs_arr.shape[0]
    cleaned_chunks: list[list[int]] = []
    for i, chunk_list in enumerate(page_to_chunk_indices):
        if not chunk_list:
            raise ValueError(f"page_to_chunk_indices[{i}] must be non-empty")
        parsed = [_require_non_bool_int(c, f"page_to_chunk_indices[{i}][{j}]", minimum=0) for j, c in enumerate(chunk_list)]
        if any(c >= n_chunks for c in parsed):
            raise ValueError(f"Chunk index out of bounds [0, {n_chunks}) at page {i}")
        cleaned_chunks.append(parsed)

    for name, arr in (("vs_page_emb", vs_arr), ("page_emb", pg_arr), ("image_emb", im_arr)):
        if not np.isfinite(arr).all():
            raise ValueError(f"{name} contains non-finite values")
    return pids, vs_arr, pg_arr, im_arr, cleaned_chunks


def _maxsim_single_query(q_tokens: Any, image_emb: Any, n_pages: int) -> Any:
    import numpy as np

    if q_tokens.shape[0] == 0:
        return np.zeros(n_pages, dtype=np.float64)
    scores = np.empty(n_pages, dtype=np.float64)
    qt = q_tokens.T
    for start in range(0, n_pages, 512):
        end = min(start + 512, n_pages)
        sim = image_emb[start:end] @ qt
        scores[start:end] = sim.max(axis=1).sum(axis=1)
    return scores


def _format_heaven_query_result(
    final_scores: Any,
    stage1_top_idx: Any,
    stage2_top_idx: Any,
    pids: list[str],
    page_names: Any,
    top_k_out: int,
) -> dict[str, Any]:
    import numpy as np

    limit = min(top_k_out, len(pids))
    final_order = np.lexsort((page_names, -final_scores))[:limit]
    top20_page_ids = [pids[int(i)] for i in final_order]
    return {
        "top20_page_ids": top20_page_ids,
        "top20_scores": {pids[int(i)]: float(final_scores[int(i)]) for i in final_order},
        "stage1_top200_page_ids": [pids[int(i)] for i in stage1_top_idx],
        "stage2_top50_page_ids": [pids[int(i)] for i in stage2_top_idx],
        "final_scores": final_scores,
    }


def score_heaven_3eea5ca6_single_query(
    q_dse: Any,
    vs_page_emb: Any,
    page_emb: Any,
    page_to_chunk_indices: Sequence[Sequence[int]],
    q_key: Any,
    q_non_key: Any,
    image_emb: Any,
    page_ids: Sequence[str],
    *,
    alpha: float = 0.1,
    filter_ratio_stage1: float = 0.5,
    k: int = 200,
    filter_ratio_stage2: float = 0.25,
    beta: float = 0.3,
    top_k_out: int = 20,
) -> dict[str, Any]:
    """Canonical HEAVEN @ 3eea5ca6 single-query reference preserving all 3 full-corpus L2 norms."""
    import numpy as np

    pids, vs_arr, pg_arr, im_arr, chunks = _validate_heaven_corpus(
        vs_page_emb, page_emb, page_to_chunk_indices, image_emb, page_ids
    )
    alpha_f = _require_finite_real(alpha, "alpha", allow_negative=False)
    fr1 = _require_finite_real(filter_ratio_stage1, "filter_ratio_stage1", allow_negative=False)
    k_val = _require_non_bool_int(k, "k", minimum=1)
    fr2 = _require_finite_real(filter_ratio_stage2, "filter_ratio_stage2", allow_negative=False)
    beta_f = _require_finite_real(beta, "beta", allow_negative=False)
    k_out = _require_non_bool_int(top_k_out, "top_k_out", minimum=1)

    qd = np.asarray(q_dse, dtype=np.float64)
    if qd.ndim == 2 and qd.shape[0] == 1:
        qd = qd[0]
    if qd.shape != (pg_arr.shape[1],) or not np.isfinite(qd).all():
        raise ValueError(f"q_dse must have shape ({pg_arr.shape[1]},) and finite entries")
    qd = _l2_normalize_last_axis(qd)

    d_col = im_arr.shape[2]
    qk = np.asarray(q_key, dtype=np.float64)
    qnk = np.asarray(q_non_key, dtype=np.float64)
    if qk.ndim != 2 or qk.shape[1] != d_col or not np.isfinite(qk).all():
        raise ValueError(f"q_key must have shape (T_key, {d_col}) and finite entries")
    if qnk.ndim != 2 or qnk.shape[1] != d_col or not np.isfinite(qnk).all():
        raise ValueError(f"q_non_key must have shape (T_non_key, {d_col}) and finite entries")
    qk = _l2_normalize_last_axis(qk)
    qnk = _l2_normalize_last_axis(qnk)

    n_pages = len(pids)
    page_names = np.asarray(pids)

    # Stage 1: VS-page max pooling -> top filter_ratio_stage1 mask -> alpha blend -> full-corpus L2 norm.
    vs_scores = vs_arr @ qd
    page_vs = np.array([vs_scores[idx].max() for idx in chunks], dtype=np.float64)
    page_scores = pg_arr @ qd
    if fr1 != 1.0:
        topk_s1 = min(int(fr1 * n_pages), n_pages)
        if topk_s1 > 0:
            keep_s1 = np.lexsort((page_names, -page_vs))[:topk_s1]
            mask_s1 = np.zeros(n_pages, dtype=np.float64)
            mask_s1[keep_s1] = 1.0
            filtered_page_scores = page_scores * mask_s1
        else:
            filtered_page_scores = np.zeros(n_pages, dtype=np.float64)
    else:
        filtered_page_scores = page_scores

    score_stage1_raw = alpha_f * page_vs + (1.0 - alpha_f) * filtered_page_scores
    score_stage1_norm = _l2_normalize_last_axis(score_stage1_raw)

    # Stage 2 Step 1: full-corpus L2 norm on key MaxSim BEFORE top-k masking.
    k_eff = min(k_val, n_pages)
    stage1_top_idx = np.lexsort((page_names, -score_stage1_norm))[:k_eff]
    key_mask = np.zeros(n_pages, dtype=bool)
    key_mask[stage1_top_idx] = True

    score_key_full = _maxsim_single_query(qk, im_arr, n_pages)
    score_key_norm = _l2_normalize_last_axis(score_key_full)
    score_key_masked = np.where(key_mask, score_key_norm, 0.0)

    # Stage 2 Step 2: refine inside key_mask -> full-corpus L2 norm on non-key MaxSim BEFORE masking.
    k_refine = min(int(k_val * fr2), k_eff)
    if k_refine > 0:
        key_indices = np.flatnonzero(key_mask)
        sub_order = np.lexsort((page_names[key_indices], -score_key_masked[key_indices]))[:k_refine]
        stage2_top_idx = key_indices[sub_order]
    else:
        stage2_top_idx = np.empty(0, dtype=np.int64)
    non_key_mask = np.zeros(n_pages, dtype=bool)
    non_key_mask[stage2_top_idx] = True

    score_non_key_full = _maxsim_single_query(qnk, im_arr, n_pages)
    score_non_key_norm = _l2_normalize_last_axis(score_non_key_full)
    score_non_key_masked = np.where(non_key_mask, score_non_key_norm, 0.0)

    final_scores = beta_f * score_stage1_norm + (1.0 - beta_f) * (score_key_masked + score_non_key_masked)
    return _format_heaven_query_result(final_scores, stage1_top_idx, stage2_top_idx, pids, page_names, k_out)


def _pad_token_arrays(token_arrays: Sequence[Any], embed_dim: int) -> Any:
    import numpy as np

    coerced: list[Any] = []
    for idx, arr in enumerate(token_arrays):
        try:
            t_arr = np.asarray(arr, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Token array [{idx}] must have shape (T, {embed_dim}) and finite entries"
            ) from exc
        if t_arr.ndim != 2 or t_arr.shape[1] != embed_dim or not np.isfinite(t_arr).all():
            raise ValueError(f"Token array [{idx}] must have shape (T, {embed_dim}) and finite entries")
        coerced.append(t_arr)

    n_queries = len(coerced)
    max_len = max((t_arr.shape[0] for t_arr in coerced), default=0)
    padded = np.zeros((n_queries, max_len, embed_dim), dtype=np.float64)
    for idx, t_arr in enumerate(coerced):
        if t_arr.shape[0] > 0:
            padded[idx, : t_arr.shape[0]] = _l2_normalize_last_axis(t_arr)
    return padded


def _maxsim_batch(padded_qs: Any, image_emb: Any) -> Any:
    import numpy as np

    n_queries = padded_qs.shape[0]
    n_pages = image_emb.shape[0]
    if padded_qs.shape[1] == 0:
        return np.zeros((n_queries, n_pages), dtype=np.float64)
    out = np.empty((n_queries, n_pages), dtype=np.float64)
    for q_start in range(0, n_queries, 64):
        q_end = min(q_start + 64, n_queries)
        q_blk = padded_qs[q_start:q_end]
        for p_start in range(0, n_pages, 256):
            p_end = min(p_start + 256, n_pages)
            p_blk = image_emb[p_start:p_end]
            sim = np.einsum("bnd,csd->bcns", q_blk, p_blk)
            out[q_start:q_end, p_start:p_end] = sim.max(axis=3).sum(axis=2)
    return out


def score_heaven_3eea5ca6_batch(
    q_dse_batch: Any,
    vs_page_emb: Any,
    page_emb: Any,
    page_to_chunk_indices: Sequence[Sequence[int]],
    q_key_list: Sequence[Any],
    q_non_key_list: Sequence[Any],
    image_emb: Any,
    page_ids: Sequence[str],
    *,
    alpha: float = 0.1,
    filter_ratio_stage1: float = 0.5,
    k: int = 200,
    filter_ratio_stage2: float = 0.25,
    beta: float = 0.3,
    top_k_out: int = 20,
) -> dict[str, Any]:
    """Multi-query vectorized HEAVEN @ 3eea5ca6 matching stage1.py + stage2.py reload path."""
    import numpy as np

    pids, vs_arr, pg_arr, im_arr, chunks = _validate_heaven_corpus(
        vs_page_emb, page_emb, page_to_chunk_indices, image_emb, page_ids
    )
    alpha_f = _require_finite_real(alpha, "alpha", allow_negative=False)
    fr1 = _require_finite_real(filter_ratio_stage1, "filter_ratio_stage1", allow_negative=False)
    k_val = _require_non_bool_int(k, "k", minimum=1)
    fr2 = _require_finite_real(filter_ratio_stage2, "filter_ratio_stage2", allow_negative=False)
    beta_f = _require_finite_real(beta, "beta", allow_negative=False)
    k_out = _require_non_bool_int(top_k_out, "top_k_out", minimum=1)

    qd_batch = np.asarray(q_dse_batch, dtype=np.float64)
    if qd_batch.ndim != 2 or qd_batch.shape[1] != pg_arr.shape[1] or not np.isfinite(qd_batch).all():
        raise ValueError(f"q_dse_batch must have shape (Q, {pg_arr.shape[1]}) and finite entries")
    n_queries = qd_batch.shape[0]
    if len(q_key_list) != n_queries or len(q_non_key_list) != n_queries:
        raise ValueError("q_key_list and q_non_key_list must match q_dse_batch query count")

    qd_batch = _l2_normalize_last_axis(qd_batch)
    d_col = im_arr.shape[2]
    padded_key = _pad_token_arrays(q_key_list, d_col)
    padded_non_key = _pad_token_arrays(q_non_key_list, d_col)

    n_pages = len(pids)
    page_names = np.asarray(pids)

    vs_scores = qd_batch @ vs_arr.T
    page_vs = np.stack([vs_scores[:, idx].max(axis=1) for idx in chunks], axis=1)
    page_scores = qd_batch @ pg_arr.T
    if fr1 != 1.0:
        topk_s1 = min(int(fr1 * n_pages), n_pages)
        mask_s1 = np.zeros((n_queries, n_pages), dtype=np.float64)
        if topk_s1 > 0:
            for qi in range(n_queries):
                keep = np.lexsort((page_names, -page_vs[qi]))[:topk_s1]
                mask_s1[qi, keep] = 1.0
        filtered_page_scores = page_scores * mask_s1
    else:
        filtered_page_scores = page_scores

    score_stage1_raw = alpha_f * page_vs + (1.0 - alpha_f) * filtered_page_scores
    score_stage1_norm = _l2_normalize_last_axis(score_stage1_raw)

    score_key_norm = _l2_normalize_last_axis(_maxsim_batch(padded_key, im_arr))
    score_non_key_norm = _l2_normalize_last_axis(_maxsim_batch(padded_non_key, im_arr))

    k_eff = min(k_val, n_pages)
    k_refine = min(int(k_val * fr2), k_eff)
    key_masks = np.zeros((n_queries, n_pages), dtype=bool)
    non_key_masks = np.zeros((n_queries, n_pages), dtype=bool)
    stage1_top_all: list[Any] = []
    stage2_top_all: list[Any] = []

    for qi in range(n_queries):
        s1_top = np.lexsort((page_names, -score_stage1_norm[qi]))[:k_eff]
        key_masks[qi, s1_top] = True
        stage1_top_all.append(s1_top)
        if k_refine > 0:
            sub_order = np.lexsort((page_names[s1_top], -score_key_norm[qi, s1_top]))[:k_refine]
            s2_top = s1_top[sub_order]
            non_key_masks[qi, s2_top] = True
        else:
            s2_top = np.empty(0, dtype=np.int64)
        stage2_top_all.append(s2_top)

    score_key_masked = np.where(key_masks, score_key_norm, 0.0)
    score_non_key_masked = np.where(non_key_masks, score_non_key_norm, 0.0)
    final_scores = beta_f * score_stage1_norm + (1.0 - beta_f) * (score_key_masked + score_non_key_masked)

    results = [
        _format_heaven_query_result(
            final_scores[qi], stage1_top_all[qi], stage2_top_all[qi], pids, page_names, k_out
        )
        for qi in range(n_queries)
    ]
    return {"final_scores": final_scores, "results": results}


def build_abba_schedule(
    n_queries: int,
    *,
    arms: tuple[str, str] = ("f9_live", "static_qwen4b_live"),
    seed: int = ABBA_SEED,
) -> list[list[str]]:
    """Build deterministic randomized 2-query AB/BA counterbalanced schedule."""
    total = _require_non_bool_int(n_queries, "n_queries", minimum=0)
    seed_val = _require_non_bool_int(seed, "seed", minimum=0)
    if len(arms) != 2 or arms[0] == arms[1]:
        raise ValueError(f"arms must be 2 distinct arm names, got {arms!r}")
    arm_a = _require_nonempty_str(arms[0], "arms[0]")
    arm_b = _require_nonempty_str(arms[1], "arms[1]")

    rng = random.Random(seed_val)
    schedule: list[list[str]] = []
    for _ in range(total // 2):
        if rng.random() < 0.5:
            schedule.append([arm_a, arm_b])
            schedule.append([arm_b, arm_a])
        else:
            schedule.append([arm_b, arm_a])
            schedule.append([arm_a, arm_b])
    if total % 2 == 1:
        schedule.append([arm_a, arm_b] if rng.random() < 0.5 else [arm_b, arm_a])
    return schedule


def verify_abba_balance(
    arm_orders: Sequence[Sequence[str]],
    *,
    arms: tuple[str, str] = ("f9_live", "static_qwen4b_live"),
) -> dict[str, Any]:
    """Validate row permutations and 2-query block AB/BA balance."""
    if len(arms) != 2 or arms[0] == arms[1]:
        raise ValueError(f"arms must be 2 distinct arm names, got {arms!r}")
    arm_a = _require_nonempty_str(arms[0], "arms[0]")
    arm_b = _require_nonempty_str(arms[1], "arms[1]")
    expected_set = {arm_a, arm_b}

    counts = {arm_a: 0, arm_b: 0}
    rows: list[list[str]] = []
    for idx, row in enumerate(arm_orders):
        if isinstance(row, (str, bytes)) or len(row) != 2 or set(row) != expected_set:
            raise ValueError(f"arm_orders[{idx}] must be a permutation of {arms!r}, got {row!r}")
        first = str(row[0])
        counts[first] += 1
        rows.append([first, str(row[1])])

    total = len(rows)
    complete_blocks = total // 2
    partial_tail = total % 2
    blocks_balanced = all(rows[2 * i][0] != rows[2 * i + 1][0] for i in range(complete_blocks))
    balanced = (
        total > 0
        and partial_tail == 0
        and counts[arm_a] == counts[arm_b]
        and blocks_balanced
    )
    return {
        "total_queries": total,
        "first_position_counts": counts,
        "balanced": balanced,
        "complete_blocks": complete_blocks,
        "partial_tail_count": partial_tail,
    }


def summarize_ledger(ledger: dict[str, Any]) -> dict[str, Any]:
    """Recompute all escrow ledger totals and status counts strictly from entries."""
    if not isinstance(ledger, dict) or not isinstance(ledger.get("entries"), list):
        raise ValueError("ledger must be a dict containing an 'entries' list")

    cap = _require_finite_real(
        ledger.get("cap_usd", CAP_USD), "cap_usd", allow_negative=False, allow_zero=False
    )
    rate = _require_finite_real(
        ledger.get("rate_usd_per_s", L4_RATE_USD_PER_S),
        "rate_usd_per_s",
        allow_negative=False,
        allow_zero=False,
    )

    reconciled_gpu_s = 0.0
    reconciled_usd = 0.0
    active_reserved_s = 0.0
    active_reserved_usd = 0.0
    completed_jobs = 0
    timeout_or_cancelled_jobs = 0
    active_jobs = 0
    entries: list[dict[str, Any]] = []

    for idx, raw_entry in enumerate(ledger["entries"]):
        if not isinstance(raw_entry, dict):
            raise ValueError(f"entries[{idx}] must be a dict")
        entry = dict(raw_entry)
        status = entry.get("status")
        if status not in _VALID_LEDGER_STATUSES:
            raise ValueError(f"entries[{idx}].status invalid: {status!r}")

        res_s = _require_finite_real(entry.get("reserved_seconds"), f"entries[{idx}].reserved_seconds", allow_negative=False)
        res_u = _require_finite_real(entry.get("reserved_usd"), f"entries[{idx}].reserved_usd", allow_negative=False)
        billed_s = _require_finite_real(
            entry.get("billed_gpu_seconds"), f"entries[{idx}].billed_gpu_seconds", allow_negative=False
        )
        billed_u = _require_finite_real(entry.get("billed_usd"), f"entries[{idx}].billed_usd", allow_negative=False)

        if status == "reserved":
            active_jobs += 1
            active_reserved_s += res_s
            active_reserved_usd += res_u
        else:
            if status == "completed":
                completed_jobs += 1
            else:
                timeout_or_cancelled_jobs += 1
            reconciled_gpu_s += billed_s
            reconciled_usd += billed_u
        entries.append(entry)

    worst_case_committed = reconciled_usd + active_reserved_usd
    summary: dict[str, Any] = {
        "schema_version": "1.0",
        "qrels_read": False,
        "cap_usd": cap,
        "rate_usd_per_s": rate,
        "default_overhead_buffer_seconds": OVERHEAD_BUFFER_SECONDS,
        "reconciled_gpu_seconds": reconciled_gpu_s,
        "reconciled_usd": reconciled_usd,
        "active_reserved_seconds": active_reserved_s,
        "active_reserved_usd": active_reserved_usd,
        "worst_case_committed_usd": worst_case_committed,
        "remaining_usd": cap - worst_case_committed,
        "completed_jobs": completed_jobs,
        "timeout_or_cancelled_jobs": timeout_or_cancelled_jobs,
        "active_jobs": active_jobs,
        "entries": entries,
    }
    if ledger.get("initial_cap_usd") is not None:
        summary["initial_cap_usd"] = _require_finite_real(
            ledger["initial_cap_usd"], "initial_cap_usd", allow_negative=False, allow_zero=False
        )
    if ledger.get("cap_adjustment_note") is not None:
        summary["cap_adjustment_note"] = _require_nonempty_str(
            ledger["cap_adjustment_note"], "cap_adjustment_note"
        )
    return summary


def _summarize_with_preserved_metadata(
    current: dict[str, Any], entries: list[dict[str, Any]]
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "cap_usd": current["cap_usd"],
        "rate_usd_per_s": current["rate_usd_per_s"],
        "entries": entries,
    }
    for opt_key in ("initial_cap_usd", "cap_adjustment_note"):
        if current.get(opt_key) is not None:
            payload[opt_key] = current[opt_key]
    return summarize_ledger(payload)


def update_ledger_cap(path: Path, *, new_cap_usd: float, note: str) -> dict[str, Any]:
    """Adjust persisted ledger `cap_usd`, preserving all `entries` verbatim and recording audit metadata."""
    new_cap = _require_finite_real(new_cap_usd, "new_cap_usd", allow_negative=False, allow_zero=False)
    adj_note = _require_nonempty_str(note, "note")
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Escrow ledger does not exist: {target}")

    raw = json.loads(target.read_bytes().decode("utf-8"))
    current = summarize_ledger(raw)
    if new_cap < current["worst_case_committed_usd"]:
        raise BudgetExceededError(
            f"New cap ${new_cap:.2f} is below worst-case committed spend "
            f"${current['worst_case_committed_usd']:.5f}"
        )
    initial_cap = current.get("initial_cap_usd", current["cap_usd"])
    updated = summarize_ledger(
        {
            "cap_usd": new_cap,
            "rate_usd_per_s": current["rate_usd_per_s"],
            "initial_cap_usd": initial_cap,
            "cap_adjustment_note": adj_note,
            "entries": raw["entries"],
        }
    )
    _atomic_write_json(target, updated)
    return updated


def _read_ledger_dict(path: Path, *, cap_usd: float = CAP_USD) -> dict[str, Any]:
    target = Path(path)
    if target.exists():
        data = json.loads(target.read_bytes().decode("utf-8"))
        return summarize_ledger(data)
    cap = _require_finite_real(cap_usd, "cap_usd", allow_negative=False, allow_zero=False)
    return summarize_ledger({"cap_usd": cap, "rate_usd_per_s": L4_RATE_USD_PER_S, "entries": []})


def load_or_init_ledger(path: Path, *, cap_usd: float = CAP_USD) -> dict[str, Any]:
    """Load an existing escrow ledger or initialize and persist a clean one at `path`."""
    target = Path(path)
    if target.exists():
        return _read_ledger_dict(target, cap_usd=cap_usd)
    summary = _read_ledger_dict(target, cap_usd=cap_usd)
    _atomic_write_json(target, summary)
    return summary


def reserve_job(
    ledger_path: Path,
    *,
    job_id: str,
    phase: str,
    timeout_seconds: int,
    overhead_buffer_seconds: int = OVERHEAD_BUFFER_SECONDS,
    rate_usd_per_s: float = L4_RATE_USD_PER_S,
    notes: str = "",
) -> dict[str, Any]:
    """Reserve worst-case escrow for a GPU job atomically, raising BudgetExceededError if over cap."""
    jid = _require_nonempty_str(job_id, "job_id")
    ph = _require_nonempty_str(phase, "phase")
    t_s = _require_non_bool_int(timeout_seconds, "timeout_seconds", minimum=1)
    o_s = _require_non_bool_int(overhead_buffer_seconds, "overhead_buffer_seconds", minimum=0)
    rate = _require_finite_real(rate_usd_per_s, "rate_usd_per_s", allow_negative=False, allow_zero=False)

    target = Path(ledger_path)
    current = _read_ledger_dict(target)
    if any(entry.get("job_id") == jid for entry in current["entries"]):
        raise ValueError(f"Duplicate job_id in escrow ledger: {jid!r}")

    reserved_s = float(t_s + o_s)
    job_reserved_usd = reserved_s * rate
    projected = current["reconciled_usd"] + current["active_reserved_usd"] + job_reserved_usd
    if projected > current["cap_usd"]:
        raise BudgetExceededError(
            f"Projected escrow ${projected:.5f} exceeds cap ${current['cap_usd']:.2f} "
            f"(reconciled=${current['reconciled_usd']:.5f}, "
            f"active_reserved=${current['active_reserved_usd']:.5f}, job=${job_reserved_usd:.5f})"
        )

    new_entry = {
        "job_id": jid,
        "phase": ph,
        "status": "reserved",
        "timeout_seconds": t_s,
        "overhead_buffer_seconds": o_s,
        "reserved_seconds": reserved_s,
        "rate_usd_per_s": rate,
        "reserved_usd": job_reserved_usd,
        "container_wall_seconds": None,
        "local_wall_seconds": None,
        "billed_gpu_seconds": 0.0,
        "billed_usd": 0.0,
        "error": None,
        "notes": str(notes),
        "reserved_utc": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
        "reconciled_utc": None,
    }
    updated = _summarize_with_preserved_metadata(current, [*current["entries"], new_entry])
    _atomic_write_json(target, updated)
    return updated


def reconcile_job(
    ledger_path: Path,
    *,
    job_id: str,
    status: str,
    container_wall_seconds: float | None = None,
    local_wall_seconds: float | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    """Reconcile a reserved job to `completed` or `timeout_or_cancelled`."""
    jid = _require_nonempty_str(job_id, "job_id")
    if status not in _RECONCILE_STATUSES:
        raise ValueError(f"status must be one of {sorted(_RECONCILE_STATUSES)}, got {status!r}")

    target = Path(ledger_path)
    if not target.exists():
        raise FileNotFoundError(f"Escrow ledger does not exist: {target}")
    current = _read_ledger_dict(target)

    entries = [dict(item) for item in current["entries"]]
    matched: dict[str, Any] | None = None
    for entry in entries:
        if entry.get("job_id") == jid:
            matched = entry
            break
    if matched is None:
        raise ValueError(f"Unknown job_id in escrow ledger: {jid!r}")
    if matched.get("status") != "reserved":
        raise ValueError(f"Job {jid!r} is already reconciled with status {matched.get('status')!r}")

    c_wall = (
        None
        if container_wall_seconds is None
        else _require_finite_real(container_wall_seconds, "container_wall_seconds", allow_negative=False)
    )
    l_wall = (
        None
        if local_wall_seconds is None
        else _require_finite_real(local_wall_seconds, "local_wall_seconds", allow_negative=False)
    )
    rate = _require_finite_real(matched.get("rate_usd_per_s"), "entry.rate_usd_per_s", allow_negative=False, allow_zero=False)
    reserved_s = _require_finite_real(matched.get("reserved_seconds"), "entry.reserved_seconds", allow_negative=False)

    if status == "completed":
        billed_s = float(max(0.0 if c_wall is None else c_wall, 0.0 if l_wall is None else l_wall))
    else:
        billed_s = reserved_s
    billed_u = billed_s * rate

    matched["status"] = status
    matched["container_wall_seconds"] = c_wall
    matched["local_wall_seconds"] = l_wall
    matched["billed_gpu_seconds"] = billed_s
    matched["billed_usd"] = billed_u
    matched["error"] = error
    matched["reconciled_utc"] = datetime.now(timezone.utc).isoformat(timespec="microseconds")

    updated = _summarize_with_preserved_metadata(current, entries)
    _atomic_write_json(target, updated)
    if updated["reconciled_usd"] > updated["cap_usd"]:
        raise BudgetExceededError(
            f"Reconciled spend ${updated['reconciled_usd']:.5f} exceeded cap ${updated['cap_usd']:.2f}"
        )
    return updated


def _plan_shard_count(
    total_encode_s: float,
    overhead_s: float,
    safety_multiplier: float,
    *,
    max_shards: int = 3,
) -> int:
    limit = _require_non_bool_int(max_shards, "max_shards", minimum=1)
    for n_shards in range(1, limit + 1):
        timeout_s = max(_MIN_JOB_TIMEOUT_S, math.ceil(safety_multiplier * (overhead_s + total_encode_s / n_shards)))
        if timeout_s <= _SHARD_TIMEOUT_TARGET_S:
            return n_shards
    return limit


def forecast_full_run_escrow(
    pilot_metrics: dict[str, Any],
    *,
    ledger_reconciled_usd: float,
    cap_usd: float = CAP_USD,
    safety_multiplier: float = 1.6,
    overhead_buffer_seconds: int = OVERHEAD_BUFFER_SECONDS,
    rate_usd_per_s: float = L4_RATE_USD_PER_S,
    heaven_online_load_seconds: float | None = None,
    f9_online_load_seconds: float | None = None,
) -> dict[str, Any]:
    """Forecast wall-times, shards, timeouts, and worst-case escrow for B1..B4, C1a, C1b, C2."""
    if not isinstance(pilot_metrics, dict):
        raise ValueError("pilot_metrics must be a dict")
    metrics = {
        key: _require_finite_real(pilot_metrics.get(key), f"pilot_metrics[{key!r}]", allow_negative=False, allow_zero=False)
        for key in _PILOT_METRIC_REQUIRED_KEYS
    }
    index_overhead = _require_finite_real(
        pilot_metrics.get("index_overhead_seconds", 120.0),
        "pilot_metrics['index_overhead_seconds']",
        allow_negative=False,
    )
    default_online_load = _require_finite_real(
        pilot_metrics.get("online_load_seconds", 180.0),
        "pilot_metrics['online_load_seconds']",
        allow_negative=False,
    )
    heaven_online_load = _require_finite_real(
        heaven_online_load_seconds
        if heaven_online_load_seconds is not None
        else pilot_metrics.get("heaven_online_load_seconds", default_online_load),
        "heaven_online_load_seconds",
        allow_negative=False,
    )
    f9_online_load = _require_finite_real(
        f9_online_load_seconds
        if f9_online_load_seconds is not None
        else pilot_metrics.get("f9_online_load_seconds", default_online_load),
        "f9_online_load_seconds",
        allow_negative=False,
    )
    reconciled = _require_finite_real(ledger_reconciled_usd, "ledger_reconciled_usd", allow_negative=False)
    cap = _require_finite_real(cap_usd, "cap_usd", allow_negative=False, allow_zero=False)
    mult = _require_finite_real(safety_multiplier, "safety_multiplier", allow_negative=False, allow_zero=False)
    if mult < 1.0:
        raise ValueError(f"safety_multiplier must be >= 1.0, got {mult}")
    buf_s = _require_non_bool_int(overhead_buffer_seconds, "overhead_buffer_seconds", minimum=0)
    rate = _require_finite_real(rate_usd_per_s, "rate_usd_per_s", allow_negative=False, allow_zero=False)

    jobs: list[dict[str, Any]] = []

    def _add_job(job_id: str, group: str, est_s: float) -> None:
        timeout_s = max(_MIN_JOB_TIMEOUT_S, math.ceil(mult * est_s))
        reserved_s = timeout_s + buf_s
        jobs.append(
            {
                "job_id": job_id,
                "group": group,
                "est_seconds": float(est_s),
                "timeout_seconds": int(timeout_s),
                "reserved_seconds": int(reserved_s),
                "estimated_usd": float(est_s * rate),
                "worst_case_escrow_usd": float(reserved_s * rate),
            }
        )

    b1_total = PAGE_COUNT / metrics["dla_pages_per_s"]
    b1_shards = _plan_shard_count(b1_total, index_overhead, mult, max_shards=4)
    if b1_shards == 1:
        _add_job("b1-dla", "B1", index_overhead + b1_total)
    else:
        for shard_idx in range(b1_shards):
            _add_job(f"b1-dla-shard-{shard_idx}", "B1", index_overhead + b1_total / b1_shards)
        _add_job("b1-dla-merge", "B1", index_overhead)
    _add_job(
        "b2-assemble-vspage",
        "B2",
        index_overhead + PAGE_COUNT / metrics["assemble_pages_per_s"] + PAGE_COUNT / metrics["vspage_dse_pages_per_s"],
    )

    b3_total = PAGE_COUNT / metrics["dse_pages_per_s"]
    b3_shards = _plan_shard_count(b3_total, index_overhead, mult, max_shards=8)
    for shard_idx in range(b3_shards):
        _add_job(f"b3-dse-shard-{shard_idx}", "B3", index_overhead + b3_total / b3_shards)
    _add_job("b3-dse-merge", "B3", index_overhead)

    b4_total = PAGE_COUNT / metrics["colqwen_pages_per_s"]
    b4_shards = _plan_shard_count(b4_total, index_overhead, mult, max_shards=6)
    for shard_idx in range(b4_shards):
        _add_job(f"b4-colqwen-shard-{shard_idx}", "B4", index_overhead + b4_total / b4_shards)
    _add_job("b4-colqwen-merge", "B4", index_overhead)

    _add_job("c1a-heaven-batch", "C1a", heaven_online_load + metrics["batch_c1a_seconds_est"])
    _add_job("c1b-heaven-online", "C1b", heaven_online_load + (QUERY_COUNT * metrics["heaven_online_ms_per_query"]) / 1000.0)
    _add_job("c2-f9-static-online", "C2", f9_online_load + (QUERY_COUNT * metrics["f9_static_both_arms_ms_per_query"]) / 1000.0)

    groups: dict[str, dict[str, Any]] = {}
    for group_name in ("B1", "B2", "B3", "B4", "C1a", "C1b", "C2"):
        group_jobs = [job for job in jobs if job["group"] == group_name]
        groups[group_name] = {
            "job_count": len(group_jobs),
            "est_seconds": sum(job["est_seconds"] for job in group_jobs),
            "timeout_seconds": sum(job["timeout_seconds"] for job in group_jobs),
            "estimated_usd": sum(job["estimated_usd"] for job in group_jobs),
            "worst_case_escrow_usd": sum(job["worst_case_escrow_usd"] for job in group_jobs),
        }

    est_rem_usd = sum(job["estimated_usd"] for job in jobs)
    worst_rem_usd = sum(job["worst_case_escrow_usd"] for job in jobs)
    projected_total = reconciled + worst_rem_usd
    within_cap = projected_total <= cap
    return {
        "status": "READY" if within_cap else "BLOCKED",
        "within_cap": within_cap,
        "cap_usd": cap,
        "ledger_reconciled_usd": reconciled,
        "safety_multiplier": mult,
        "overhead_buffer_seconds": buf_s,
        "rate_usd_per_s": rate,
        "estimated_vspage_chunks": int(math.ceil(PAGE_COUNT * metrics["vspage_chunk_ratio"])),
        "heaven_online_load_seconds": heaven_online_load,
        "f9_online_load_seconds": f9_online_load,
        "shards": {"B1": b1_shards, "B3": b3_shards, "B4": b4_shards},
        "groups": groups,
        "jobs": jobs,
        "estimated_remaining_usd": est_rem_usd,
        "worst_case_escrow_remaining_usd": worst_rem_usd,
        "projected_total_escrow_usd": projected_total,
        "remaining_after_escrow_usd": cap - projected_total,
    }


class _UnionFind:
    def __init__(self) -> None:
        self._parent: dict[tuple[str, str], tuple[str, str]] = {}

    def find(self, item: tuple[str, str]) -> tuple[str, str]:
        parent = self._parent.setdefault(item, item)
        if parent != item:
            parent = self.find(parent)
            self._parent[item] = parent
        return parent

    def union(self, a: tuple[str, str], b: tuple[str, str]) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra != rb:
            if ra < rb:
                self._parent[rb] = ra
            else:
                self._parent[ra] = rb


def build_connected_doc_clusters(
    query_ids: Sequence[str],
    qrels: dict[str, dict[str, float]],
    page_to_doc: dict[str, str],
) -> list[list[str]]:
    """Build bipartite connected components on (query_id, positive_document_id) for rel > 0."""
    if isinstance(query_ids, (str, bytes)):
        raise ValueError("query_ids must be a sequence of query IDs")
    qids = [_require_nonempty_str(q, f"query_ids[{idx}]") for idx, q in enumerate(query_ids)]
    if len(set(qids)) != len(qids):
        raise ValueError("query_ids must not contain duplicates")
    if not qids:
        return []

    uf = _UnionFind()
    no_pos_qids: set[str] = set()
    for qid in sorted(qids):
        judgments = qrels.get(qid, {})
        if not isinstance(judgments, dict):
            raise ValueError(f"qrels[{qid!r}] must be a dict")
        positives = [
            pid
            for pid, rel in sorted(judgments.items())
            if _require_finite_real(rel, f"qrels[{qid!r}][{pid!r}]", allow_negative=False) > 0.0
        ]
        if not positives:
            no_pos_qids.add(qid)
            continue
        q_node = ("q", qid)
        for pid in positives:
            if pid not in page_to_doc:
                raise ValueError(f"Missing page_to_doc mapping for positive page {pid!r} of query {qid!r}")
            doc_id = _require_nonempty_str(page_to_doc[pid], f"page_to_doc[{pid!r}]")
            uf.union(q_node, ("doc", doc_id))

    grouped: dict[str, list[str]] = {}
    for qid in qids:
        if qid in no_pos_qids:
            key = f"__no_pos__::{qid}"
        else:
            root = uf.find(("q", qid))
            key = f"{root[0]}::{root[1]}"
        grouped.setdefault(key, []).append(qid)

    clusters = [sorted(members) for members in grouped.values()]
    clusters.sort(key=lambda members: (members[0], len(members)))
    return clusters


def cluster_bootstrap_ci(
    per_query_values: dict[str, float],
    clusters: Sequence[Sequence[str]],
    *,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Compute query-weighted document-clustered bootstrap 95% percentile confidence interval."""
    import numpy as np

    if not isinstance(per_query_values, dict) or not per_query_values:
        raise ValueError("per_query_values must be a non-empty dict")
    if isinstance(clusters, (str, bytes)) or not clusters:
        raise ValueError("clusters must be a non-empty sequence of query clusters")
    n_draws = _require_non_bool_int(draws, "draws", minimum=1)
    seed_val = _require_non_bool_int(seed, "seed", minimum=0)

    c_sums_list: list[float] = []
    c_sizes_list: list[float] = []
    seen_qids: list[str] = []
    for c_idx, cluster in enumerate(clusters):
        if isinstance(cluster, (str, bytes)) or not cluster:
            raise ValueError(f"clusters[{c_idx}] must be a non-empty sequence")
        c_sum = 0.0
        for qid in cluster:
            q_str = _require_nonempty_str(qid, f"clusters[{c_idx}] item")
            if q_str not in per_query_values:
                raise ValueError(f"Missing query {q_str!r} in per_query_values")
            c_sum += _require_finite_real(per_query_values[q_str], f"per_query_values[{q_str!r}]")
            seen_qids.append(q_str)
        c_sums_list.append(c_sum)
        c_sizes_list.append(float(len(cluster)))

    if len(set(seen_qids)) != len(seen_qids) or set(seen_qids) != set(per_query_values.keys()):
        raise ValueError("clusters must exactly partition per_query_values keys")

    n_queries = len(seen_qids)
    n_clusters = len(clusters)
    c_sums = np.asarray(c_sums_list, dtype=np.float64)
    c_sizes = np.asarray(c_sizes_list, dtype=np.float64)
    obs_mean = float(c_sums.sum() / c_sizes.sum())

    if n_clusters == 1:
        return {
            "mean": obs_mean,
            "ci95_low": obs_mean,
            "ci95_high": obs_mean,
            "n_queries": n_queries,
            "n_clusters": n_clusters,
            "draws": n_draws,
            "seed": seed_val,
        }

    rng = np.random.default_rng(seed_val)
    boot_means = np.empty(n_draws, dtype=np.float64)
    chunk = max(1, min(n_draws, 10_000_000 // n_clusters))
    pos = 0
    while pos < n_draws:
        cur = min(chunk, n_draws - pos)
        idx_mat = rng.integers(0, n_clusters, size=(cur, n_clusters))
        boot_means[pos : pos + cur] = c_sums[idx_mat].sum(axis=1) / c_sizes[idx_mat].sum(axis=1)
        pos += cur

    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mean": obs_mean,
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "n_queries": n_queries,
        "n_clusters": n_clusters,
        "draws": n_draws,
        "seed": seed_val,
    }


def paired_cluster_bootstrap(
    values_a: dict[str, float],
    values_b: dict[str, float],
    clusters: Sequence[Sequence[str]],
    *,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    tie_tol: float = 1e-12,
) -> dict[str, Any]:
    """Compute paired (A - B) document-clustered bootstrap CI95 plus win/tie/loss counts."""
    if not isinstance(values_a, dict) or not isinstance(values_b, dict) or set(values_a) != set(values_b):
        raise ValueError("values_a and values_b must be dicts with identical query keys")
    tol = _require_finite_real(tie_tol, "tie_tol", allow_negative=False)

    diffs: dict[str, float] = {}
    wins_a = 0
    ties = 0
    losses_a = 0
    sum_a = 0.0
    sum_b = 0.0
    for qid in sorted(values_a):
        va = _require_finite_real(values_a[qid], f"values_a[{qid!r}]")
        vb = _require_finite_real(values_b[qid], f"values_b[{qid!r}]")
        diff = va - vb
        diffs[qid] = diff
        sum_a += va
        sum_b += vb
        if diff > tol:
            wins_a += 1
        elif diff < -tol:
            losses_a += 1
        else:
            ties += 1

    ci = cluster_bootstrap_ci(diffs, clusters, draws=draws, seed=seed)
    n_q = len(diffs)
    return {
        **ci,
        "mean_a": sum_a / n_q,
        "mean_b": sum_b / n_q,
        "wins_a": wins_a,
        "ties": ties,
        "losses_a": losses_a,
    }
