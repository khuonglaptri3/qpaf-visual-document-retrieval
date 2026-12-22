# Consolidated from origin/research/heaven-vidoseek-test172-20261210:docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/modal_heaven_worker.py
"""Escrow-guarded Modal L4 worker for canonical HEAVEN @ 3eea5ca6 (pilot, B1..B4, C1a, C1b)."""

from __future__ import annotations

import argparse
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
import gc
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
from typing import Any, Iterator, Sequence
import uuid

_HERE: Path = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import modal  # noqa: E402

import heaven_common as hc  # noqa: E402
from heaven_common import stage_hf_repos_to_local_nvme, verify_hf_refs_main_pinned  # noqa: E402


SCHEMA_VERSION: str = "1.0"
M26_VOLUME_NAME: str = "qpaf-m26-full-ocr"
JEV_VOLUME_NAME: str = "jev-khuong"
M26_OCR_OUTPUT_DIR: str = "/m26/runs/RUN-QPAF-M2_6-FULL-OCR-001-20261019T135838Z-A01/output"
JEV_BENCHMARK_BASE: str = "/jev/external-heaven-test172-20261210"
JEV_HF_HOME: str = "/jev/.huggingface"
JEV_HF_HUB: str = "/jev/.huggingface/hub"
LOCAL_HF_HOME: str = "/tmp/hf_home"
LOCAL_HF_HUB: str = "/tmp/hf_home/hub"
LOCAL_HEAVEN_RUNTIME_ROOT: str = "/tmp/heaven_runtime"
DEFAULT_DATASET_DIR: str = "ViDoSeek"
DEFAULT_MERGE_TIMEOUT_S: int = 420

HEAVEN_HF_REPOS: tuple[str, ...] = (
    "juliozhao/DocLayout-YOLO-DocStructBench",
    "MrLight/dse-qwen2-2b-mrl-v1",
    "Qwen/Qwen2.5-VL-3B-Instruct",
    "vidore/colqwen2.5-v0.2",
    "vidore/colqwen2.5-base",
)
DLA_HF_REPOS: tuple[str, ...] = ("juliozhao/DocLayout-YOLO-DocStructBench",)
DSE_HF_REPOS: tuple[str, ...] = ("MrLight/dse-qwen2-2b-mrl-v1",)
COLQWEN_SHARD_HF_REPOS: tuple[str, ...] = ("vidore/colqwen2.5-v0.2", "vidore/colqwen2.5-base")
COLQWEN_MERGE_HF_REPOS: tuple[str, ...] = (
    "vidore/colqwen2.5-v0.2",
    "vidore/colqwen2.5-base",
    "Qwen/Qwen2.5-VL-3B-Instruct",
)
C1A_HF_REPOS: tuple[str, ...] = ("Qwen/Qwen2.5-VL-3B-Instruct",)
DLA_MODEL_FILENAME: str = "doclayout_yolo_docstructbench_imgsz1024.pt"

_HEAVEN_LINK_PARENTS: tuple[str, ...] = (
    "/data/HEAVEN",
    "/mnt/HEAVEN",
    "/workspace/HEAVEN-main",
)
_DEFAULT_JEV_HF_HUB: str = JEV_HF_HUB
_DEFAULT_LOCAL_HF_HUB: str = LOCAL_HF_HUB


def _find_repo_root(start: Path) -> Path:
    """Locate repository root containing `src/qpaf` and `scripts/external_test172.py`."""
    for candidate in (start, *start.parents):
        if (candidate / "src" / "qpaf").is_dir() and (
            candidate / "scripts" / "external_test172.py"
        ).is_file():
            return candidate
    raise FileNotFoundError(f"Could not locate repo root from {start}")


def plan_sharded_ranges(total: int, num_shards: int) -> list[tuple[int, int]]:
    """Return contiguous non-overlapping `[start, stop)` slices covering `0..total`."""
    total_i = hc._require_non_bool_int(total, "total", minimum=1)
    shards_i = hc._require_non_bool_int(num_shards, "num_shards", minimum=1)
    if shards_i > total_i:
        raise ValueError(f"num_shards ({shards_i}) cannot exceed total ({total_i})")

    base, rem = divmod(total_i, shards_i)
    ranges: list[tuple[int, int]] = []
    pos = 0
    for idx in range(shards_i):
        size = base + (1 if idx < rem else 0)
        ranges.append((pos, pos + size))
        pos += size
    return ranges


def validate_batch_sidecar_against_rankings(
    batch_ranking_rows: Sequence[dict[str, Any]],
    batch_sidecar_rows: Sequence[dict[str, Any]],
    *,
    expected_query_count: int = hc.QUERY_COUNT,
) -> dict[str, Any]:
    """Verify non-live `heaven-batch` rankings and task-local capture sidecar agree 100%."""
    exp_q = hc._require_non_bool_int(expected_query_count, "expected_query_count", minimum=1)
    if len(batch_ranking_rows) != exp_q:
        raise ValueError(
            f"batch_ranking_rows count {len(batch_ranking_rows)} != expected {exp_q}"
        )
    if len(batch_sidecar_rows) != exp_q:
        raise ValueError(
            f"batch_sidecar_rows count {len(batch_sidecar_rows)} != expected {exp_q}"
        )

    seen_qids: set[str] = set()
    exact_matches = 0
    for idx, (r_row, s_row) in enumerate(zip(batch_ranking_rows, batch_sidecar_rows, strict=True)):
        if not isinstance(r_row, dict) or not isinstance(s_row, dict):
            raise ValueError(f"Row {idx} in batch ranking/sidecar must be a dict")
        if "latency_ms" in r_row:
            raise ValueError(f"Non-live heaven-batch row {idx} must omit 'latency_ms'")

        qid_r = hc._require_nonempty_str(r_row.get("query_id"), f"ranking[{idx}].query_id")
        qid_s = hc._require_nonempty_str(s_row.get("query_id"), f"sidecar[{idx}].query_id")
        if qid_r != qid_s:
            raise ValueError(f"Query order mismatch at index {idx}: {qid_r!r} != {qid_s!r}")
        if qid_r in seen_qids:
            raise ValueError(f"Duplicate query_id {qid_r!r} in batch output")
        seen_qids.add(qid_r)

        page_ids = r_row.get("page_ids")
        if not isinstance(page_ids, list) or not page_ids:
            raise ValueError(f"ranking[{qid_r}] page_ids must be a non-empty list")
        if len(set(page_ids)) != len(page_ids):
            raise ValueError(f"ranking[{qid_r}] contains duplicate page_ids")

        raw_scores = s_row.get("top20_scores")
        if not isinstance(raw_scores, dict) or not raw_scores:
            raise ValueError(f"sidecar[{qid_r}] missing non-empty top20_scores dict")
        score_map = {
            hc._require_nonempty_str(pid, f"sidecar[{qid_r}].pid"): hc._require_finite_real(
                val, f"sidecar[{qid_r}].top20_scores[{pid!r}]"
            )
            for pid, val in raw_scores.items()
        }
        derived_top20 = sorted(score_map, key=lambda pid: (-score_map[pid], pid.encode("utf-8")))
        if list(page_ids) != derived_top20:
            raise ValueError(
                f"Batch sidecar vs ranking top-20 mismatch on {qid_r!r}: "
                f"ranking[:3]={page_ids[:3]} != sidecar[:3]={derived_top20[:3]}"
            )

        for pool_key in ("stage1_top200_page_ids", "stage2_top50_page_ids"):
            pool = s_row.get(pool_key)
            if not isinstance(pool, list) or not pool or len(set(pool)) != len(pool):
                raise ValueError(f"sidecar[{qid_r}] missing valid {pool_key!r}")

        exact_matches += 1

    return {
        "verified": True,
        "query_count": exp_q,
        "exact_top20_matches": exact_matches,
    }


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


def _atomic_write_text(path: Path, text: str) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"))


def _build_heaven_image() -> modal.Image:
    if not modal.is_local():
        return modal.Image.debian_slim(python_version="3.11")

    root = _find_repo_root(_HERE)
    return (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("git", "libgl1", "libglib2.0-0")
        .pip_install(
            "torch==2.7.1",
            "torchvision==0.22.1",
            "transformers==4.56.2",
            "colpali-engine==0.3.13",
            "doclayout-yolo==0.0.4",
            "qwen-vl-utils==0.0.11",
            "nltk==3.9.1",
            "huggingface-hub==0.34.4",
            "tqdm==4.67.1",
            "numpy==2.2.6",
            "pillow==11.3.0",
            "accelerate==1.8.1",
            "peft==0.16.0",
            "safetensors>=0.4.3",
        )
        .run_commands(
            "pip uninstall -y opencv-python || true",
            "pip install --no-cache-dir --force-reinstall --no-deps opencv-python-headless==4.11.0.86",
            (
                'python -c "import nltk; '
                "[nltk.download(p, quiet=True) for p in ('averaged_perceptron_tagger_eng', "
                "'maxent_ne_chunker_tab', 'words')]\""
            ),
            (
                "git clone https://github.com/juyeonnn/HEAVEN /opt/HEAVEN && "
                f"git -C /opt/HEAVEN checkout {hc.HEAVEN_COMMIT}"
            ),
        )
        .env(
            {
                "PYTHONPATH": "/opt/qpaf/src:/root",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "HF_HUB_DISABLE_TELEMETRY": "1",
                "HF_HOME": LOCAL_HF_HOME,
                "HF_HUB_CACHE": LOCAL_HF_HUB,
                "TRANSFORMERS_CACHE": "/mnt/transformers-cache",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
            }
        )
        .add_local_file(str(_HERE / "heaven_common.py"), remote_path="/root/heaven_common.py")
        .add_local_file(
            str(root / "scripts" / "external_test172.py"),
            remote_path="/opt/qpaf/scripts/external_test172.py",
        )
        .add_local_file(
            str(root / "scripts" / "run_external_vidoseek.py"),
            remote_path="/opt/qpaf/scripts/run_external_vidoseek.py",
        )
        .add_local_dir(
            str(root / "src" / "qpaf"),
            remote_path="/opt/qpaf/src/qpaf",
            ignore=["**/__pycache__", "**/*.pyc"],
        )
    )


app = modal.App("heaven-vidoseek-test172-heaven")
heaven_image = _build_heaven_image()
m26_volume = modal.Volume.from_name(M26_VOLUME_NAME)
jev_volume = modal.Volume.from_name(JEV_VOLUME_NAME, create_if_missing=True)

_HEAVEN_VOLUMES = {
    "/m26": m26_volume.with_mount_options(read_only=True),
    "/jev": jev_volume,
}


# ---------------------------------------------------------------------------
# Container-side helpers (heavy ML imports remain strictly inside functions)
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_local_hf_paths() -> tuple[Path, Path]:
    if JEV_HF_HUB != _DEFAULT_JEV_HF_HUB and LOCAL_HF_HUB == _DEFAULT_LOCAL_HF_HUB:
        local_home = Path(JEV_HF_HOME) / "local_nvme"
        return local_home, local_home / "hub"
    return Path(LOCAL_HF_HOME), Path(LOCAL_HF_HUB)


def _configure_hf_env(
    *,
    offline: bool,
    hf_home: str | Path | None = None,
    hf_hub_cache: str | Path | None = None,
) -> None:
    default_home, default_hub = _resolve_local_hf_paths()
    os.environ["HF_HOME"] = str(hf_home if hf_home is not None else default_home)
    os.environ["HF_HUB_CACHE"] = str(hf_hub_cache if hf_hub_cache is not None else default_hub)
    os.environ["TRANSFORMERS_CACHE"] = "/mnt/transformers-cache"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    else:
        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)


def _ensure_transformers_cache_symlink(target_hub: str | Path | None = None) -> None:
    hub_str = str(target_hub if target_hub is not None else _resolve_local_hf_paths()[1])
    Path(hub_str).mkdir(parents=True, exist_ok=True)
    mnt_cache = Path("/mnt/transformers-cache")
    mnt_cache.parent.mkdir(parents=True, exist_ok=True)
    if mnt_cache.is_symlink():
        if os.readlink(mnt_cache) == hub_str:
            return
        mnt_cache.unlink()
    elif mnt_cache.exists():
        shutil.rmtree(mnt_cache)
    os.symlink(hub_str, mnt_cache)


def _hydrate_and_pin_hf_repos(
    *,
    hydrate: bool,
    repos: Sequence[str] = HEAVEN_HF_REPOS,
) -> dict[str, Any]:
    """Hydrate requested repos on /jev (when `hydrate=True`), stage to local NVMe, and lock offline."""
    pinned = {repo: hc.PINNED_HF_REVISIONS[repo] for repo in repos}
    src_hub = Path(JEV_HF_HUB)
    local_home, dst_hub = _resolve_local_hf_paths()

    if hydrate:
        # Lock parent env offline BEFORE any child/ML imports; download strictly in child subprocess
        # because huggingface_hub binds HF_HUB_OFFLINE as an import-time constant.
        child_env = os.environ.copy()
        child_env["HF_HOME"] = JEV_HF_HOME
        child_env["HF_HUB_CACHE"] = JEV_HF_HUB
        child_env["TRANSFORMERS_CACHE"] = "/mnt/transformers-cache"
        child_env["HF_HUB_OFFLINE"] = "0"
        child_env["TRANSFORMERS_OFFLINE"] = "0"
        child_env["HF_HUB_DISABLE_TELEMETRY"] = "1"
        child_script = (
            "import json, os, sys, uuid\n"
            "from pathlib import Path\n"
            "from huggingface_hub import snapshot_download\n"
            "hub_dir = Path(sys.argv[1])\n"
            "pinned = json.loads(sys.argv[2])\n"
            "for repo_id, rev in pinned.items():\n"
            "    snap = Path(snapshot_download(repo_id=repo_id, revision=rev, cache_dir=str(hub_dir), local_files_only=False))\n"
            "    if not snap.is_dir():\n"
            "        raise RuntimeError(f'Snapshot missing for {repo_id}: {snap}')\n"
            "    refs_main = hub_dir / f\"models--{repo_id.replace('/', '--')}\" / 'refs' / 'main'\n"
            "    refs_main.parent.mkdir(parents=True, exist_ok=True)\n"
            "    tmp = refs_main.with_name(f'{refs_main.name}.{uuid.uuid4().hex}.tmp')\n"
            "    tmp.write_bytes(rev.encode('utf-8'))\n"
            "    os.replace(tmp, refs_main)\n"
        )
        subprocess.run(
            [sys.executable, "-c", child_script, str(src_hub), json.dumps(pinned)],
            env=child_env,
            check=True,
        )

    stage_stats = stage_hf_repos_to_local_nvme(src_hub, dst_hub, pinned)
    _ensure_transformers_cache_symlink()
    _configure_hf_env(offline=True, hf_home=local_home, hf_hub_cache=dst_hub)
    verified = verify_hf_refs_main_pinned(dst_hub, pinned)
    verified["nvme_staging"] = stage_stats
    return verified


def restore_colqwen25_query_prefix(encoder_or_processor: Any, prefix: str = "Query: ") -> str:
    """Restore `"Query: "` prefix in memory on `ColQwen2_5_Processor` for `colpali-engine==0.3.13` parity."""
    if not isinstance(prefix, str) or not prefix:
        raise ValueError(f"prefix must be a non-empty string, got {prefix!r}")
    proc = getattr(encoder_or_processor, "processor", None)
    target = proc if proc is not None else encoder_or_processor
    if target is None or not hasattr(target, "query_prefix"):
        raise RuntimeError(
            f"Object {type(encoder_or_processor).__name__} does not expose a processor with 'query_prefix'"
        )
    try:
        setattr(target, "query_prefix", prefix)
    except (AttributeError, TypeError) as exc:
        raise RuntimeError(f"Failed to set query_prefix on {type(target).__name__}: {exc}") from exc
    actual = getattr(target, "query_prefix", None)
    if actual != prefix:
        raise RuntimeError(f"query_prefix verification failed: expected {prefix!r}, got {actual!r}")
    return str(actual)


def classify_assemble_document_branches(
    doc_pages_map: dict[str, Sequence[str]],
    layout_data: dict[str, dict[str, Any]],
) -> dict[str, int]:
    """Count Assemble branch routes using Assemble's actual target class `cls == 0` (`'title'`)."""
    assemble_branches: dict[str, int] = {
        "case1_naive_concat": 0,
        "case1_grid_concat": 0,
        "case2_single_vspage": 0,
        "case3_chunked_vspage": 0,
    }
    for pfiles in doc_pages_map.values():
        title_cnt = sum(
            1
            for pf in pfiles
            for box in layout_data[hc._heaven_clean_name(pf)].get("bbox", [])
            if int(box["cls"]) == 0
        )
        branch = hc.classify_assemble_branch(title_cnt, len(pfiles))
        assemble_branches[branch] = assemble_branches.get(branch, 0) + 1
    return assemble_branches


@contextmanager
def _allow_legacy_torch_load() -> Iterator[None]:
    """Temporarily allow PyTorch 2.6+ `torch.load` for trusted YOLOv10 checkpoints."""
    import torch

    orig_load = torch.load

    def _patched_load(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("weights_only", False)
        return orig_load(*args, **kwargs)

    torch.load = _patched_load
    try:
        yield
    finally:
        torch.load = orig_load


@contextmanager
def _prefer_mmap_torch_load() -> Iterator[None]:
    """Temporarily set `mmap=True` on `torch.load` path calls during DSE model loading."""
    import torch

    orig_load = torch.load

    def _patched_load(*args: Any, **kwargs: Any) -> Any:
        target = args[0] if args else kwargs.get("f")
        if isinstance(target, (str, os.PathLike)) and (
            kwargs.get("mmap") is None or kwargs.get("mmap") is False
        ):
            kwargs["mmap"] = True
        return orig_load(*args, **kwargs)

    torch.load = _patched_load
    try:
        yield
    finally:
        torch.load = orig_load


def _import_heaven_modules(subdir: str, module_names: Sequence[str]) -> tuple[Any, ...]:
    """Import upstream HEAVEN modules from `/opt/HEAVEN/<subdir>` cleanly without `utils` collisions."""
    target_dir = f"/opt/HEAVEN/{subdir}"
    encode_dir = "/opt/HEAVEN/indexing/encode"
    for candidate in ("/opt/HEAVEN/indexing/vs-page", encode_dir, "/opt/HEAVEN/retrieval/heaven"):
        while candidate in sys.path:
            sys.path.remove(candidate)
    sys.modules.pop("utils", None)
    sys.modules.pop("encoder", None)
    sys.path.insert(0, encode_dir)
    sys.path.insert(0, target_dir)
    importlib.invalidate_caches()
    return tuple(importlib.import_module(name) for name in module_names)


def _link_benchmark_roots(benchmark_root: Path) -> None:
    """Symlink `/data/HEAVEN/benchmark`, `/mnt/HEAVEN/benchmark`, `/workspace/HEAVEN-main/benchmark`."""
    target = str(benchmark_root)
    benchmark_root.mkdir(parents=True, exist_ok=True)
    for parent_str in _HEAVEN_LINK_PARENTS:
        link_path = Path(parent_str) / "benchmark"
        link_path.parent.mkdir(parents=True, exist_ok=True)
        if link_path.is_symlink():
            if os.readlink(link_path) == target:
                continue
            link_path.unlink()
        elif link_path.exists():
            shutil.rmtree(link_path)
        os.symlink(target, link_path)


def _verify_repo_clean() -> str:
    rev = subprocess.check_output(
        ["git", "-C", "/opt/HEAVEN", "rev-parse", "HEAD"], text=True
    ).strip()
    diff = subprocess.check_output(
        ["git", "-C", "/opt/HEAVEN", "diff", "HEAD", "--name-only"], text=True
    ).strip()
    if rev != hc.HEAVEN_COMMIT or diff:
        raise RuntimeError(f"Dirty or unpinned /opt/HEAVEN checkout: rev={rev!r}, diff={diff!r}")
    return rev


def _m26_existing_page_ids() -> list[str]:
    pages_dir = Path(M26_OCR_OUTPUT_DIR) / "pages"
    if not pages_dir.is_dir():
        raise FileNotFoundError(f"Missing M2.6 pages dir: {pages_dir}")
    out: list[str] = []
    for entry in os.scandir(pages_dir):
        if entry.is_dir() and (Path(entry.path) / "image.png").is_file():
            out.append(entry.name)
    return sorted(out)


def _prune_dir_entries(directory: Path, keep_names: set[str]) -> None:
    for entry in list(directory.iterdir()):
        if entry.name in keep_names:
            continue
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry)
        else:
            entry.unlink()


def stage_pages_to_local_nvme(
    page_rows: Sequence[dict[str, Any]],
    dst_pages_dir: Path,
    *,
    src_ocr_dir: str | Path = M26_OCR_OUTPUT_DIR,
    max_workers: int = 16,
) -> dict[str, Any]:
    """Copy selected page PNGs in parallel from `/m26` FUSE into container-local NVMe."""
    t0 = time.perf_counter()
    workers = hc._require_non_bool_int(max_workers, "max_workers", minimum=1)
    if not page_rows:
        raise ValueError("page_rows must be non-empty")

    dst_dir = Path(dst_pages_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    src_root = Path(src_ocr_dir)

    expected: list[tuple[str, Path, Path]] = []
    for row in page_rows:
        pid = str(row["page_id"])
        fname = f"{row['document_id']}_{row['page_number']}.png"
        src = src_root / "pages" / pid / "image.png"
        expected.append((fname, src, dst_dir / fname))

    _prune_dir_entries(dst_dir, {fname for fname, _, _ in expected})

    copy_tasks: list[tuple[Path, Path, int]] = []
    for _, src, dst in expected:
        if not src.is_file():
            raise FileNotFoundError(f"Missing source page image: {src}")
        src_size = src.stat().st_size
        if not dst.is_symlink() and dst.is_file() and dst.stat().st_size == src_size:
            continue
        copy_tasks.append((src, dst, src_size))

    bytes_copied = 0
    if copy_tasks:
        with ThreadPoolExecutor(max_workers=min(workers, len(copy_tasks))) as pool:
            futures = [pool.submit(hc._copy_file_dereferenced, task) for task in copy_tasks]
            for fut in futures:
                bytes_copied += fut.result()

    return {
        "total_pages": len(expected),
        "files_copied": len(copy_tasks),
        "bytes_copied": bytes_copied,
        "elapsed_seconds": float(time.perf_counter() - t0),
    }


def _build_runtime_pages_shadow(
    durable_dataset_dir: Path,
    page_rows: Sequence[dict[str, Any]],
    *,
    runtime_name: str,
    copy_pages: bool = True,
    link_durable_items: bool = True,
    skip_link_names: Sequence[str] = (),
) -> Path:
    """Materialize container-local `/tmp/heaven_runtime/benchmark/ViDoSeek` (NVMe PNGs + `/jev` links)."""
    _ = runtime_name
    runtime_bench = Path(LOCAL_HEAVEN_RUNTIME_ROOT) / "benchmark"
    runtime_ds = runtime_bench / durable_dataset_dir.name
    runtime_pages = runtime_ds / "pages"
    runtime_pages.mkdir(parents=True, exist_ok=True)

    # Clear stale non-`pages` artifacts from any prior warm container invocation.
    _prune_dir_entries(runtime_ds, {"pages"})

    if copy_pages:
        stage_pages_to_local_nvme(page_rows, runtime_pages, max_workers=16)
    else:
        expected_links = [
            (
                f"{row['document_id']}_{row['page_number']}.png",
                f"{M26_OCR_OUTPUT_DIR}/pages/{row['page_id']}/image.png",
            )
            for row in page_rows
        ]
        _prune_dir_entries(runtime_pages, {fname for fname, _ in expected_links})
        for fname, src in expected_links:
            dst = runtime_pages / fname
            if dst.is_symlink():
                if os.readlink(dst) != src:
                    dst.unlink()
                    os.symlink(src, dst)
            elif dst.exists():
                dst.unlink()
                os.symlink(src, dst)
            else:
                os.symlink(src, dst)

    skip_set = {"pages", *skip_link_names}
    if link_durable_items and durable_dataset_dir.is_dir():
        for item in durable_dataset_dir.iterdir():
            if item.name in skip_set:
                continue
            os.symlink(item, runtime_ds / item.name)

    _link_benchmark_roots(runtime_bench)
    return runtime_ds


def _sync_runtime_outputs_to_durable(runtime_ds: Path, durable_ds: Path) -> None:
    """Persist any newly created runtime files back onto `/jev` when local shadow dir was used."""
    if runtime_ds.resolve() == durable_ds.resolve():
        return
    for item in runtime_ds.iterdir():
        if item.name == "pages":
            continue
        dst = durable_ds / item.name
        if item.is_symlink():
            continue
        if item.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(item, dst)
        else:
            shutil.copy2(item, dst)


def _write_heaven_queries_json(dataset_dir: Path, query_rows: Sequence[dict[str, str]]) -> None:
    payload = [
        {"id": str(row["id"]), "query": str(row["query"]), "doc_ids": []}
        for row in query_rows
    ]
    _atomic_write_text(
        dataset_dir / "test.json",
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
    )


def _verify_benchmark_page_files(dataset_dir: Path, expected_count: int) -> list[str]:
    pages_dir = dataset_dir / "pages"
    files = sorted(
        f for f in os.listdir(pages_dir) if f.endswith((".png", ".jpg", ".jpeg")) and not f.startswith((".", "__"))
    )
    if len(files) != expected_count:
        raise RuntimeError(f"Expected {expected_count} files in {pages_dir}, found {len(files)}")
    return files


def _shard_meta_path(shard_path: Path) -> Path:
    return shard_path.with_suffix(".meta.json")


def _load_verified_shard_resume_meta(
    shard_path: Path,
    *,
    shard_index: int,
    num_shards: int,
    start: int,
    stop: int,
    expected_files: Sequence[str],
) -> dict[str, Any] | None:
    """Return verified shard metadata receipt when artifact + metadata already exist on `/jev`."""
    meta_path = _shard_meta_path(shard_path)
    if not shard_path.is_file() or not meta_path.is_file():
        return None
    try:
        size_bytes = shard_path.stat().st_size
        if size_bytes <= 0:
            return None
        meta = json.loads(meta_path.read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(meta, dict):
        return None
    if (
        meta.get("shard_index") != shard_index
        or meta.get("num_shards") != num_shards
        or meta.get("start") != start
        or meta.get("stop") != stop
        or meta.get("page_count") != (stop - start)
    ):
        return None
    if "filenames" in meta and list(meta["filenames"]) != list(expected_files):
        return None
    expected_size = meta.get("shard_size_bytes")
    if expected_size is not None and expected_size != size_bytes:
        return None
    return meta


def _write_shard_meta_receipt(
    shard_path: Path,
    *,
    stage: str,
    shard_index: int,
    num_shards: int,
    start: int,
    stop: int,
    filenames: Sequence[str],
    extra: dict[str, Any] | None = None,
) -> Path:
    """Persist lightweight JSON metadata receipt beside a completed shard artifact."""
    meta_path = _shard_meta_path(shard_path)
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "qrels_read": False,
        "stage": stage,
        "shard_index": shard_index,
        "num_shards": num_shards,
        "start": start,
        "stop": stop,
        "page_count": len(filenames),
        "filenames": list(filenames),
        "shard_path": str(shard_path),
        "shard_size_bytes": shard_path.stat().st_size,
    }
    if extra:
        payload.update(extra)
    _atomic_write_text(meta_path, json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False))
    return meta_path


def _slice_sorted_cohort_pages(
    cohort_pages: Sequence[dict[str, Any]],
    start: int,
    stop: int,
) -> list[dict[str, Any]]:
    """Sort 5,385 cohort pages by canonical `{document_id}_{page_number}.png` and return `[start:stop]`."""
    sorted_pages = sorted(
        cohort_pages, key=lambda r: f"{r['document_id']}_{r['page_number']}.png"
    )
    if len(sorted_pages) != hc.PAGE_COUNT:
        raise RuntimeError(f"Expected {hc.PAGE_COUNT} cohort pages, got {len(sorted_pages)}")
    if start < 0 or start >= stop or stop > hc.PAGE_COUNT:
        raise ValueError(f"Invalid shard range [{start}, {stop}) for {hc.PAGE_COUNT} pages")
    return sorted_pages[start:stop]


def merge_b1_dla_shard_layouts(
    shard_dicts: Sequence[dict[str, Any]],
    expected_page_stems: Sequence[str],
) -> dict[str, Any]:
    """Merge ordered B1 DLA shard layouts and reject range, duplicate, missing, or empty entries."""
    if not shard_dicts:
        raise ValueError("shard_dicts must be non-empty")
    exp_stems = [hc._require_nonempty_str(hc._heaven_clean_name(str(s)), "expected_page_stem") for s in expected_page_stems]
    if not exp_stems or len(set(exp_stems)) != len(exp_stems):
        raise ValueError("expected_page_stems must be non-empty and unique")

    expected_ranges = plan_sharded_ranges(len(exp_stems), len(shard_dicts))
    merged_layout: dict[str, Any] = {}
    for shard_idx, (obj, (exp_start, exp_stop)) in enumerate(
        zip(shard_dicts, expected_ranges, strict=True)
    ):
        if not isinstance(obj, dict):
            raise RuntimeError(f"B1 DLA shard {shard_idx} must be a dict")
        if ("start" in obj or "stop" in obj) and (
            obj.get("start") != exp_start or obj.get("stop") != exp_stop
        ):
            raise RuntimeError(
                f"B1 DLA shard {shard_idx} range mismatch: {obj.get('start')}..{obj.get('stop')} != {exp_start}..{exp_stop}"
            )
        expected_slice = exp_stems[exp_start:exp_stop]
        if "filenames" in obj:
            shard_stems = [hc._heaven_clean_name(str(f)) for f in list(obj.get("filenames", []))]
            if shard_stems != expected_slice:
                raise RuntimeError(f"B1 DLA shard {shard_idx} filenames mismatch")

        shard_layout = obj.get("layout", {})
        if not isinstance(shard_layout, dict):
            raise RuntimeError(f"B1 DLA shard {shard_idx} layout must be a dict")
        for raw_key, val in shard_layout.items():
            clean_key = hc._heaven_clean_name(str(raw_key))
            if clean_key in merged_layout:
                raise RuntimeError(f"Duplicate layout key across B1 DLA shards: {clean_key!r}")
            if not val:
                raise RuntimeError(
                    f"Empty layout entry in B1 DLA shard {shard_idx} for {clean_key!r}"
                )

        if set(shard_layout.keys()) != set(expected_slice):
            missing = sorted(set(expected_slice) - set(shard_layout.keys()))
            extra = sorted(set(shard_layout.keys()) - set(expected_slice))
            raise RuntimeError(
                f"B1 DLA shard {shard_idx} layout mismatch (missing={missing[:3]}, extra={extra[:3]})"
            )
        for stem in expected_slice:
            merged_layout[stem] = shard_layout[stem]

    if len(merged_layout) != len(exp_stems):
        raise RuntimeError(f"Merged B1 DLA layout keys {len(merged_layout)} != {len(exp_stems)}")
    return merged_layout


def compute_pilot_cold_load_metrics(
    *,
    probe_elapsed: float,
    warm_cuda_load_seconds: float,
    hf_nvme_staging_seconds: float,
) -> dict[str, float]:
    """Combine warm CUDA load with cold NVMe HF staging time for symmetric C1a/C1b forecasts."""
    warm_s = float(warm_cuda_load_seconds)
    stage_s = float(hf_nvme_staging_seconds)
    cold_load_s = float(warm_s + stage_s)
    return {
        "warm_cuda_load_seconds": warm_s,
        "hf_nvme_staging_seconds": stage_s,
        "online_load_seconds": cold_load_s,
        "batch_c1a_seconds_est": float(2.0 * float(probe_elapsed) + cold_load_s),
    }


def _verify_colqwen_query_prefix_tokens(preprocessor: Any, q_ids_path: Path, context: str) -> list[str]:
    """Load `query_input_ids_colqwen25.pt` and assert token 0 starts with `'query'`."""
    import torch

    q_ids = torch.load(q_ids_path, map_location="cpu", weights_only=False)
    q0_ids = q_ids[0].squeeze(0).tolist()
    _, cleaned = preprocessor.clean_tokens(preprocessor.decode_query(q0_ids))
    if not cleaned or not str(cleaned[0]).lower().startswith("query"):
        raise RuntimeError(
            f"ColQwen2.5 query_prefix missing on first query in {context}: {cleaned[:5]!r}"
        )
    return [str(tok) for tok in cleaned[:5]]


def _decode_query_pos_indices(preprocessor: Any, q_input_ids_row: Any) -> tuple[list[int], list[int]]:
    _, _ = preprocessor, q_input_ids_row
    retrieval_utils = importlib.import_module("utils")
    ids_1d = q_input_ids_row.squeeze(0).tolist()
    decoded = preprocessor.decode_query(ids_1d)
    mask, cleaned = preprocessor.clean_tokens(decoded)
    pos_tags = preprocessor.get_pos_tags(cleaned, mask)
    key_indices, non_key_indices = retrieval_utils.split_query(pos_tags)
    return list(key_indices), list(non_key_indices)


def _run_heaven_online_eval(
    *,
    dataset_dir: Path,
    query_rows: Sequence[dict[str, str]],
    page_aliases: dict[str, str],
    k_stage1: int,
    warmup_queries: int,
    alpha: float = 0.1,
    filter_ratio_stage1: float = 0.5,
    filter_ratio_stage2: float = 0.25,
    beta: float = 0.3,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Run canonical 3eea5ca6 online HEAVEN query-by-query on L4 GPU from raw text."""
    import torch
    import torch.nn.functional as F

    _configure_hf_env(offline=True)
    _ensure_transformers_cache_symlink()

    t_load0 = time.perf_counter()
    mapping = json.loads((dataset_dir / "embeddings_mapping.json").read_bytes().decode("utf-8"))
    rev_map = {idx: name for name, idx in mapping.items()}
    if len(rev_map) != len(mapping) or set(rev_map) != set(range(len(mapping))):
        raise RuntimeError("Invalid embeddings_mapping.json indices")
    columns = [page_aliases[rev_map[i]] for i in range(len(rev_map))]
    n_pages = len(columns)

    chunk_map_emb = json.loads(
        (dataset_dir / "vs-page_embeddings_mapping.json").read_bytes().decode("utf-8")
    )
    chunk2page = json.loads(
        (dataset_dir / "layout_chunk_mapping_postprocessed.json").read_bytes().decode("utf-8")
    )
    page2chunks_raw: dict[str, list[int]] = {}
    for cname, pnames in chunk2page.items():
        cidx = int(chunk_map_emb[cname])
        for pname in pnames:
            page2chunks_raw.setdefault(pname, []).append(cidx)

    # Prebuild padded tensor of vs-page chunk indices per page for fast GPU max-pooling.
    per_page_chunks = [sorted(set(page2chunks_raw[rev_map[i]])) for i in range(n_pages)]
    if any(not c for c in per_page_chunks):
        raise RuntimeError("Found page with zero vs-page chunks")
    max_chunks = max(len(c) for c in per_page_chunks)
    chunk_idx_pad = torch.zeros((n_pages, max_chunks), dtype=torch.long, device="cuda")
    chunk_valid = torch.zeros((n_pages, max_chunks), dtype=torch.bool, device="cuda")
    for p_i, clist in enumerate(per_page_chunks):
        chunk_idx_pad[p_i, : len(clist)] = torch.tensor(clist, dtype=torch.long, device="cuda")
        chunk_valid[p_i, : len(clist)] = True
    single_chunk_mode = max_chunks == 1
    single_chunk_vec = chunk_idx_pad[:, 0] if single_chunk_mode else None

    vs_page_emb = F.normalize(
        torch.load(dataset_dir / "vs-page_embeddings_dse.pt", map_location="cuda", weights_only=False).float(),
        dim=-1,
    )
    page_emb = F.normalize(
        torch.load(dataset_dir / "embeddings_dse.pt", map_location="cuda", weights_only=False).float(),
        dim=-1,
    )
    image_emb = F.normalize(
        torch.load(dataset_dir / "embeddings_colqwen25.pt", map_location="cuda", weights_only=False).float(),
        dim=-1,
    )

    dse_mod, col_mod = _import_heaven_modules("indexing/encode", ("dse_encoder", "colqwen25_encoder"))
    prep_mod, ret_utils_mod = _import_heaven_modules("retrieval/heaven", ("preprocess", "utils"))
    _ = ret_utils_mod

    with _prefer_mmap_torch_load():
        dse_enc = dse_mod.DSEEncoder(device="0")
    col_enc = col_mod.ColQwen25Encoder(device="0")
    restore_colqwen25_query_prefix(col_enc)
    preprocessor = prep_mod.QueryPreprocessor(model="colqwen25")

    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - t_load0

    topk_s1_filter = min(int(filter_ratio_stage1 * n_pages), n_pages)
    k_eff = min(int(k_stage1), n_pages)
    k_refine = min(int(int(k_stage1) * filter_ratio_stage2), k_eff)

    def _score_subset_full_norm(q_col: Any, token_indices: Sequence[int]) -> Any:
        if not token_indices:
            return torch.zeros((1, n_pages), dtype=torch.float32, device="cuda")
        q_sub = q_col[:, token_indices, :]
        chunks = [
            torch.einsum("bnd,csd->bcns", q_sub, image_emb[j : j + batch_size])
            .max(dim=3)[0]
            .sum(dim=2)
            for j in range(0, n_pages, batch_size)
        ]
        return F.normalize(torch.cat(chunks, dim=1), dim=-1)

    def _run_one(query_text: str) -> dict[str, Any]:
        torch.cuda.synchronize()
        t_start = time.perf_counter()

        with torch.inference_mode():
            t0 = time.perf_counter()
            q_dse_raw, _ = dse_enc._process_single_query(query_text)
            q_dse = F.normalize(F.normalize(q_dse_raw, p=2, dim=-1).float(), dim=-1).to("cuda")
            torch.cuda.synchronize()
            dse_encode_ms = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            vs_scores = (q_dse @ vs_page_emb.T).squeeze(0)
            if single_chunk_mode:
                assert single_chunk_vec is not None
                page_vs = vs_scores[single_chunk_vec]
            else:
                gathered = vs_scores[chunk_idx_pad].masked_fill(~chunk_valid, -torch.inf)
                page_vs = gathered.max(dim=1).values
            page_scores = (q_dse @ page_emb.T).squeeze(0)
            if filter_ratio_stage1 != 1.0 and topk_s1_filter > 0:
                _, keep_s1 = torch.topk(page_vs, k=topk_s1_filter, dim=0)
                mask_s1 = torch.zeros(n_pages, dtype=torch.float32, device="cuda")
                mask_s1[keep_s1] = 1.0
                filtered_page_scores = page_scores * mask_s1
            else:
                filtered_page_scores = page_scores
            stage1_raw = (alpha * page_vs + (1.0 - alpha) * filtered_page_scores).unsqueeze(0)
            score_stage1_norm = F.normalize(stage1_raw, dim=-1)
            torch.cuda.synchronize()
            stage1_ms = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            q_col_raw, q_input_ids = col_enc._process_single_query(query_text)
            q_col = F.normalize(F.normalize(q_col_raw, p=2, dim=-1).float(), dim=-1).to("cuda")
            key_idx, non_key_idx = _decode_query_pos_indices(preprocessor, q_input_ids)
            torch.cuda.synchronize()
            colqwen_encode_pos_ms = (time.perf_counter() - t0) * 1000.0

            _, topk_l1_idx = score_stage1_norm.topk(k=k_eff, dim=1)
            key_mask = torch.zeros_like(score_stage1_norm, dtype=torch.bool)
            key_mask.scatter_(1, topk_l1_idx, True)

            t0 = time.perf_counter()
            score_key_norm = _score_subset_full_norm(q_col, key_idx)
            score_key_masked = score_key_norm * key_mask.float()
            torch.cuda.synchronize()
            stage2_key_ms = (time.perf_counter() - t0) * 1000.0

            masked_key = torch.where(key_mask, score_key_masked, torch.tensor(-float("inf"), device="cuda"))
            _, topk_l2_idx = masked_key.topk(k=k_refine, dim=1)
            non_key_mask = torch.zeros_like(score_key_masked, dtype=torch.bool)
            non_key_mask.scatter_(1, topk_l2_idx, True)

            t0 = time.perf_counter()
            score_non_key_norm = _score_subset_full_norm(q_col, non_key_idx)
            score_non_key_masked = score_non_key_norm * non_key_mask.float()
            torch.cuda.synchronize()
            stage2_non_key_ms = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            final_scores = (
                beta * score_stage1_norm + (1.0 - beta) * (score_key_masked + score_non_key_masked)
            ).squeeze(0)
            s_list = final_scores.detach().cpu().tolist()
            order = sorted(range(n_pages), key=lambda idx: (-s_list[idx], columns[idx].encode("utf-8")))[:20]
            top20_ids = [columns[i] for i in order]
            top20_scores = {columns[i]: float(s_list[i]) for i in order}

            s1_l = score_stage1_norm.squeeze(0).detach().cpu().tolist()
            s1_order = sorted(topk_l1_idx[0].tolist(), key=lambda idx: (-s1_l[idx], columns[idx].encode("utf-8")))
            s2_k_l = score_key_masked.squeeze(0).detach().cpu().tolist()
            s2_order = sorted(topk_l2_idx[0].tolist(), key=lambda idx: (-s2_k_l[idx], columns[idx].encode("utf-8")))
            torch.cuda.synchronize()
            combine_ms = (time.perf_counter() - t0) * 1000.0

        torch.cuda.synchronize()
        total_ms = (time.perf_counter() - t_start) * 1000.0
        return {
            "top20_ids": top20_ids,
            "top20_scores": top20_scores,
            "stage1_top200_page_ids": [columns[i] for i in s1_order],
            "stage2_top50_page_ids": [columns[i] for i in s2_order],
            "latency_ms": float(total_ms),
            "substage_ms": {
                "dse_encode_ms": float(dse_encode_ms),
                "stage1_ms": float(stage1_ms),
                "colqwen_encode_pos_ms": float(colqwen_encode_pos_ms),
                "stage2_key_ms": float(stage2_key_ms),
                "stage2_non_key_ms": float(stage2_non_key_ms),
                "combine_ms": float(combine_ms),
            },
        }

    t_warm0 = time.perf_counter()
    for w_i in range(warmup_queries):
        _run_one(str(query_rows[w_i % len(query_rows)]["query"]))
    torch.cuda.synchronize()
    warmup_seconds = time.perf_counter() - t_warm0

    results: list[dict[str, Any]] = []
    for q_row in query_rows:
        res = _run_one(str(q_row["query"]))
        res["query_id"] = str(q_row["id"])
        results.append(res)

    dse_enc.cleanup()
    col_enc.cleanup()
    del vs_page_emb, page_emb, image_emb, dse_enc, col_enc, preprocessor
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "load_seconds": float(load_seconds),
        "warmup_seconds": float(warmup_seconds),
        "results": results,
    }


def _run_heaven_batch_arrays(
    *,
    dataset_name: str,
    dataset_dir: Path,
    page_aliases: dict[str, str],
    k_stage1: int,
    alpha: float = 0.1,
    filter_ratio_stage1: float = 0.5,
    filter_ratio_stage2: float = 0.25,
    beta: float = 0.3,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Run canonical 3eea5ca6 batch Stage1+Stage2 capture returning top-20 scores and candidate pools."""
    import torch

    _configure_hf_env(offline=True)
    _ensure_transformers_cache_symlink()

    mapping = json.loads((dataset_dir / "embeddings_mapping.json").read_bytes().decode("utf-8"))
    rev_map = {idx: name for name, idx in mapping.items()}
    columns = [page_aliases[rev_map[i]] for i in range(len(rev_map))]

    (_import_heaven_modules("retrieval/heaven", ("heaven", "stage2")))
    from heaven import HEAVEN  # noqa: E402
    import stage2 as native_stage2  # noqa: E402

    native_stage2.args = SimpleNamespace(model="colqwen25")

    orig_cwd = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="heaven-batch-cap-") as tmp:
        try:
            os.chdir(tmp)
            runner = HEAVEN(
                folder=dataset_name,
                stage1_model="dse",
                stage2_model="colqwen25",
                device="0",
                alpha=alpha,
                filter_ratio_stage1=filter_ratio_stage1,
                k=int(k_stage1),
                filter_ratio_stage2=filter_ratio_stage2,
                beta=beta,
                batch_size=batch_size,
            )
            s1 = runner.stage1
            first, second = s1.compute_scores()
            first_stage, _ = s1.filter_and_combine(first, second)
            cache_key = f"_rf{s1.reduction_factor}_alpha{s1.alpha}_filter{s1.filter_ratio}"
            Path("score_cache").mkdir(exist_ok=True)
            torch.save(first_stage.cpu(), Path("score_cache") / f"stage1_{dataset_name}_dse{cache_key}.pt")
            runner.stage2.stage1_key = cache_key
            runner.stage2._load_or_compute_scores()

            s1_mat = runner.stage2.score_stage1.detach().cpu()
            _, l1_idx = s1_mat.topk(k=min(int(k_stage1), s1_mat.shape[1]), dim=1)
            k_mask = torch.zeros_like(s1_mat, dtype=torch.bool)
            k_mask.scatter_(1, l1_idx, True)
            s_key_masked = runner.stage2.score_key.detach().cpu() * k_mask.float()
            k_ref = min(int(int(k_stage1) * filter_ratio_stage2), s1_mat.shape[1])
            _, l2_idx = torch.where(k_mask, s_key_masked, torch.tensor(-float("inf"))).topk(k=k_ref, dim=1)

            final_scores = runner.stage2.filter_and_combine().detach().cpu().tolist()
            qids = [str(row["id"]) for row in runner.stage2.data]
            s1_rows = s1_mat.tolist()
            s2_rows = s_key_masked.tolist()
            l1_rows = l1_idx.tolist()
            l2_rows = l2_idx.tolist()
        finally:
            os.chdir(orig_cwd)

    del runner
    gc.collect()
    torch.cuda.empty_cache()

    out_rows: list[dict[str, Any]] = []
    for qi, qid in enumerate(qids):
        fvec = final_scores[qi]
        order = sorted(range(len(columns)), key=lambda idx: (-fvec[idx], columns[idx].encode("utf-8")))[:20]
        s1_vec = s1_rows[qi]
        s1_sorted = sorted(l1_rows[qi], key=lambda idx: (-s1_vec[idx], columns[idx].encode("utf-8")))
        s2_vec = s2_rows[qi]
        s2_sorted = sorted(l2_rows[qi], key=lambda idx: (-s2_vec[idx], columns[idx].encode("utf-8")))
        out_rows.append(
            {
                "query_id": qid,
                "top20_ids": [columns[i] for i in order],
                "top20_scores": {columns[i]: float(fvec[i]) for i in order},
                "stage1_top200_page_ids": [columns[i] for i in s1_sorted],
                "stage2_top50_page_ids": [columns[i] for i in s2_sorted],
            }
        )
    return {"rows": out_rows}


# ---------------------------------------------------------------------------
# Modal L4 Remote Functions (every @app.function sets gpu="L4" & retries=0)
# ---------------------------------------------------------------------------


@app.function(
    image=heaven_image,
    gpu="L4",
    cpu=4,
    memory=32768,
    timeout=1800,
    retries=0,
    max_containers=1,
    volumes=_HEAVEN_VOLUMES,
)
def pilot_heaven_remote(payload: dict[str, Any]) -> dict[str, Any]:
    """Run Gate 1 & Gate 2 HEAVEN pilot on 5 docs (85 pages), 10q parity, naive_concat fixture, and 172x256 probe."""
    import cv2
    import numpy as np
    import torch

    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    jev_volume.reload()

    rev = _verify_repo_clean()
    cohort_pages: list[dict[str, Any]] = list(payload["pages"])
    pilot_doc_ids = set(payload["pilot_document_ids"])
    pilot_queries: list[dict[str, str]] = [
        {"id": str(q["query_id"]), "query": str(q["query"])} for q in payload["pilot_queries"]
    ]
    pilot_pages = [row for row in cohort_pages if row["document_id"] in pilot_doc_ids]

    # Gate 1: Verify 5,385/5,385 PNGs on /m26 and round-trip filename mapping.
    existing_pids = _m26_existing_page_ids()
    page_mapping = hc.verify_5385_page_mapping(cohort_pages, existing_pids)
    if not page_mapping["passed"]:
        raise RuntimeError(f"5,385-page mapping check failed: {page_mapping}")

    # Hydrate and pin the 5 HEAVEN HF repos on /jev, stage to local NVMe, then enforce offline mode.
    t_prep0 = time.perf_counter()
    hf_refs_verified = _hydrate_and_pin_hf_repos(hydrate=True, repos=HEAVEN_HF_REPOS)

    pilot_bench = Path(JEV_BENCHMARK_BASE) / "pilot" / "benchmark"
    pilot_ds_durable = pilot_bench / DEFAULT_DATASET_DIR
    shutil.rmtree(pilot_ds_durable, ignore_errors=True)
    pilot_ds_durable.mkdir(parents=True, exist_ok=True)
    _write_heaven_queries_json(pilot_ds_durable, pilot_queries)
    runtime_ds = _build_runtime_pages_shadow(
        pilot_ds_durable, pilot_pages, runtime_name="pilot", copy_pages=True
    )
    _verify_benchmark_page_files(runtime_ds, len(pilot_pages))
    pilot_aliases: dict[str, str] = {}
    for r in pilot_pages:
        stem = f"{r['document_id']}_{r['page_number']}"
        pilot_aliases[stem] = str(r["page_id"])
        pilot_aliases[f"{stem}.png"] = str(r["page_id"])
    prep_overhead_s = time.perf_counter() - t_prep0

    # Step 1: DLA on 85 pilot pages.
    (dla_mod,) = _import_heaven_modules("indexing/vs-page", ("DLA",))
    t0 = time.perf_counter()
    with _allow_legacy_torch_load():
        dla = dla_mod.DLA(device="0")
    layout_data = dla.process_dataset(dataset=DEFAULT_DATASET_DIR)
    torch.cuda.synchronize()
    dla_elapsed = max(time.perf_counter() - t0, 1e-6)
    if len(layout_data) != len(pilot_pages):
        raise RuntimeError(f"Pilot DLA layout keys {len(layout_data)} != {len(pilot_pages)}")
    del dla
    gc.collect()
    torch.cuda.empty_cache()

    # Step 2: Assemble with naive_concat shim + classify branches + 2-page naive_concat fixture.
    (vs_utils_mod, assemble_mod) = _import_heaven_modules("indexing/vs-page", ("utils", "assemble"))
    tracker = hc.install_naive_concat_shim(vs_utils_mod, assemble_module=assemble_mod)

    t0 = time.perf_counter()
    assembler = assemble_mod.Assemble(dataset=DEFAULT_DATASET_DIR, layout_fname="layout")
    chunk_raw = assembler.process(reduction_factor=15, chunk_threshold=20)
    chunk_post = assembler.postprocess(reduction_factor=15)
    assemble_elapsed = max(time.perf_counter() - t0, 1e-6)

    assemble_branches = classify_assemble_document_branches(assembler.document_dict, layout_data)

    # Explicit 2-page <4-title fixture exercising Assemble -> concat_pages -> shimmed naive_concat.
    # Assemble.CLASS_NAMES maps class 0 -> 'title' and sets target_classes = [0].
    fixture_name = "ViDoSeekNaiveFixture"
    fixture_ds = runtime_ds.parent / fixture_name
    shutil.rmtree(fixture_ds, ignore_errors=True)
    (fixture_ds / "pages").mkdir(parents=True, exist_ok=True)
    pilot_files = _verify_benchmark_page_files(runtime_ds, len(pilot_pages))
    fixture_pages = ["fixture_doc_1.png", "fixture_doc_2.png"]
    for idx_f, dst_f in enumerate(fixture_pages):
        shutil.copy2(runtime_ds / "pages" / pilot_files[idx_f], fixture_ds / "pages" / dst_f)
    fixture_layout = {
        "fixture_doc_1": {"orig_shape": [100, 100], "bbox": [{"cls": 0, "conf": 0.9, "xyxyn": [0.1, 0.1, 0.9, 0.2]}]},
        "fixture_doc_2": {"orig_shape": [100, 100], "bbox": [{"cls": 0, "conf": 0.9, "xyxyn": [0.1, 0.1, 0.9, 0.2]}]},
    }
    _atomic_write_text(fixture_ds / "layout.json", json.dumps(fixture_layout))
    inv_before = int(tracker["invocations"])
    fixture_asm = assemble_mod.Assemble(dataset=fixture_name, layout_fname="layout")
    fixture_chunks = fixture_asm.process(reduction_factor=15, chunk_threshold=20)
    fixture_post = fixture_asm.postprocess(reduction_factor=15)
    inv_delta = int(tracker["invocations"]) - inv_before
    if inv_delta < 1 or not tracker["written_paths"]:
        raise RuntimeError(f"naive_concat fixture did not invoke shimmed naive_concat: {tracker}")
    fixture_out_img = Path(tracker["written_paths"][-1])
    loaded_concat = cv2.imread(str(fixture_out_img)) if fixture_out_img.is_file() else None
    if loaded_concat is None or loaded_concat.size == 0 or loaded_concat.ndim != 3:
        raise RuntimeError(f"Invalid naive_concat output PNG at {fixture_out_img}")
    naive_concat_fixture = {
        "verified": True,
        "invocations": int(inv_delta),
        "title_regions": 2,
        "fixture_pages": len(fixture_pages),
        "chunks": len(fixture_chunks),
        "postprocessed_pages": sum(len(v) for v in fixture_post.values()),
        "output_shape": list(loaded_concat.shape),
    }
    shutil.rmtree(fixture_ds, ignore_errors=True)
    if len({p for plist in chunk_post.values() for p in plist}) != len(pilot_pages):
        raise RuntimeError("Pilot Assemble.postprocess did not cover all 85 pages")

    # Step 3: DSE encoding (vs-page, pages, queries) on GPU.
    (dse_mod, col_mod) = _import_heaven_modules("indexing/encode", ("dse_encoder", "colqwen25_encoder"))
    with _prefer_mmap_torch_load():
        dse_enc = dse_mod.DSEEncoder(device="0")
    t0 = time.perf_counter()
    vs_emb = dse_enc.process_vs_page(encoder_type="dse", dataset=DEFAULT_DATASET_DIR)
    torch.cuda.synchronize()
    vspage_dse_elapsed = max(time.perf_counter() - t0, 1e-6)

    t0 = time.perf_counter()
    dse_enc.process_dataset(encoder_type="dse", dataset=DEFAULT_DATASET_DIR)
    torch.cuda.synchronize()
    dse_elapsed = max(time.perf_counter() - t0, 1e-6)

    dse_enc.process_queries(encoder_type="dse", dataset=DEFAULT_DATASET_DIR)
    torch.cuda.synchronize()
    dse_enc.cleanup()
    del dse_enc
    gc.collect()
    torch.cuda.empty_cache()

    # Step 4: ColQwen2.5 encoding (pages, queries) on GPU + QueryPreprocessor.
    col_enc = col_mod.ColQwen25Encoder(device="0")
    colqwen25_query_prefix = restore_colqwen25_query_prefix(col_enc)
    t0 = time.perf_counter()
    col_page_emb, _ = col_enc.process_dataset(encoder_type="colqwen25", dataset=DEFAULT_DATASET_DIR)
    torch.cuda.synchronize()
    colqwen_elapsed = max(time.perf_counter() - t0, 1e-6)
    pilot_max_page_tokens = int(col_page_emb.shape[1])

    col_enc.process_queries(encoder_type="colqwen25", dataset=DEFAULT_DATASET_DIR)
    torch.cuda.synchronize()
    col_enc.cleanup()
    del col_enc, col_page_emb
    gc.collect()
    torch.cuda.empty_cache()

    (prep_mod,) = _import_heaven_modules("retrieval/heaven", ("preprocess",))
    preprocessor = prep_mod.QueryPreprocessor(model="colqwen25")
    tokenized_rows = preprocessor.preprocess_dataset(DEFAULT_DATASET_DIR)
    sample_cleaned_tokens = _verify_colqwen_query_prefix_tokens(
        preprocessor, runtime_ds / "query_input_ids_colqwen25.pt", "pilot"
    )
    del preprocessor

    # Step 5: 10-query Batch vs Online HEAVEN parity on 85 pilot pages.
    batch_res = _run_heaven_batch_arrays(
        dataset_name=DEFAULT_DATASET_DIR,
        dataset_dir=runtime_ds,
        page_aliases=pilot_aliases,
        k_stage1=len(pilot_pages),
        batch_size=256,
    )
    online_res = _run_heaven_online_eval(
        dataset_dir=runtime_ds,
        query_rows=pilot_queries,
        page_aliases=pilot_aliases,
        k_stage1=len(pilot_pages),
        warmup_queries=2,
        batch_size=256,
    )

    max_abs_diff = 0.0
    exact_matches = 0
    per_query_parity: list[dict[str, Any]] = []
    for b_row, o_row in zip(batch_res["rows"], online_res["results"], strict=True):
        if b_row["query_id"] != o_row["query_id"]:
            raise RuntimeError("Pilot query order mismatch between batch and online")
        b_ids = b_row["top20_ids"]
        o_ids = o_row["top20_ids"]
        if b_ids == o_ids:
            exact_matches += 1
        shared = set(b_row["top20_scores"]) & set(o_row["top20_scores"])
        q_diff = max(
            (abs(b_row["top20_scores"][pid] - o_row["top20_scores"][pid]) for pid in shared),
            default=0.0,
        )
        max_abs_diff = max(max_abs_diff, q_diff)
        per_query_parity.append(
            {"query_id": b_row["query_id"], "top20_exact": b_ids == o_ids, "max_abs_diff": float(q_diff)}
        )

    # Step 6: Batch Stage-2 172x256 multi-vector VRAM & throughput probe across 5,385 tiled pages.
    img_emb_pilot = torch.load(runtime_ds / "embeddings_colqwen25.pt", map_location="cpu", weights_only=False).float()
    q_emb_pilot = torch.load(runtime_ds / "query_embeddings_colqwen25.pt", map_location="cpu", weights_only=False).float()
    (_, ret_utils) = _import_heaven_modules("retrieval/heaven", ("preprocess", "utils"))
    key_lens = [max(1, len(ret_utils.split_query(item["query_pos_colqwen25"])[0])) for item in tokenized_rows]
    non_key_lens = [max(1, len(ret_utils.split_query(item["query_pos_colqwen25"])[1])) for item in tokenized_rows]
    max_k_tok = max(key_lens)
    max_nk_tok = max(non_key_lens)

    n_full_q = hc.QUERY_COUNT
    n_full_p = hc.PAGE_COUNT
    repeats_p = (n_full_p + img_emb_pilot.shape[0] - 1) // img_emb_pilot.shape[0]
    repeats_q = (n_full_q + q_emb_pilot.shape[0] - 1) // q_emb_pilot.shape[0]
    torch.cuda.empty_cache()
    gc.collect()
    pre_probe_peak = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()

    probe_ps = img_emb_pilot.repeat((repeats_p, 1, 1))[:n_full_p].to("cuda")
    probe_qk = q_emb_pilot[:, :max_k_tok, :].repeat((repeats_q, 1, 1))[:n_full_q].to("cuda")
    probe_qnk = q_emb_pilot[:, :max_nk_tok, :].repeat((repeats_q, 1, 1))[:n_full_q].to("cuda")
    torch.cuda.synchronize()
    t_probe0 = time.perf_counter()
    with torch.inference_mode():
        _ = ret_utils.score_multi_vector(probe_qk, probe_ps, device="cuda", batch_size=256)
        _ = ret_utils.score_multi_vector(probe_qnk, probe_ps, device="cuda", batch_size=256)
    torch.cuda.synchronize()
    probe_elapsed = max(time.perf_counter() - t_probe0, 1e-6)
    probe_peak_bytes = torch.cuda.max_memory_allocated()
    probe_peak_vram_gb = probe_peak_bytes / (1024**3)
    peak_vram_gb = max(pre_probe_peak, probe_peak_bytes) / (1024**3)
    del probe_ps, probe_qk, probe_qnk, img_emb_pilot, q_emb_pilot
    gc.collect()
    torch.cuda.empty_cache()

    _sync_runtime_outputs_to_durable(runtime_ds, pilot_ds_durable)
    jev_volume.commit()

    n_p = float(len(pilot_pages))
    online_latencies = [float(r["latency_ms"]) for r in online_res["results"]]
    online_mean_ms = sum(online_latencies) / len(online_latencies)
    n_vs = int(vs_emb.shape[0])
    # C1a executes unmodified `run_external_vidoseek.py heaven` + task-local sidecar capture sequentially.
    cold_load = compute_pilot_cold_load_metrics(
        probe_elapsed=probe_elapsed,
        warm_cuda_load_seconds=float(online_res["load_seconds"]),
        hf_nvme_staging_seconds=float(hf_refs_verified["nvme_staging"]["elapsed_seconds"]),
    )
    batch_c1a_seconds_est = cold_load["batch_c1a_seconds_est"]
    pilot_metrics = {
        "dla_pages_per_s": float(n_p / dla_elapsed),
        "assemble_pages_per_s": float(n_p / assemble_elapsed),
        "vspage_dse_pages_per_s": float(n_p / vspage_dse_elapsed),
        "vspage_chunk_ratio": float(n_vs / n_p),
        "dse_pages_per_s": float(n_p / dse_elapsed),
        "colqwen_pages_per_s": float(n_p / colqwen_elapsed),
        "batch_c1a_seconds_est": batch_c1a_seconds_est,
        "heaven_online_ms_per_query": float(online_mean_ms),
        "index_overhead_seconds": float(max(prep_overhead_s, 120.0)),
        "online_load_seconds": cold_load["online_load_seconds"],
        "warm_cuda_load_seconds": cold_load["warm_cuda_load_seconds"],
        "hf_nvme_staging_seconds": cold_load["hf_nvme_staging_seconds"],
    }

    container_wall = time.perf_counter() - started
    return {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
        "qrels_read": False,
        "heaven_commit": rev,
        "gpu": str(torch.cuda.get_device_name(0)),
        "runtimes": {"torch": str(torch.__version__), "cuda": str(torch.version.cuda)},
        "pilot_pages_count": len(pilot_pages),
        "pilot_doc_count": len(pilot_doc_ids),
        "pilot_max_page_tokens": pilot_max_page_tokens,
        "colqwen25_query_prefix": colqwen25_query_prefix,
        "sample_cleaned_query_tokens": [str(tok) for tok in sample_cleaned_tokens[:5]],
        "page_mapping": page_mapping,
        "hf_refs_verified": hf_refs_verified,
        "assemble_branches": assemble_branches,
        "naive_concat": {
            "verified": True,
            "name_errors": 0,
            "invocations": int(tracker["invocations"]),
            "written_count": len(tracker["written_paths"]),
        },
        "naive_concat_fixture": naive_concat_fixture,
        "online_vs_batch": {
            "max_abs_top20_score_diff": float(max_abs_diff),
            "top20_exact_matches": int(exact_matches),
            "query_count": len(pilot_queries),
        },
        "pilot_10q_parity": {
            "max_abs_top20_score_diff": float(max_abs_diff),
            "top20_exact_matches": int(exact_matches),
            "query_count": len(pilot_queries),
            "per_query": per_query_parity,
        },
        "batch_probe_172x256": {
            "query_count": n_full_q,
            "page_count": n_full_p,
            "batch_size": 256,
            "max_page_tokens": pilot_max_page_tokens,
            "max_key_tokens": max_k_tok,
            "max_non_key_tokens": max_nk_tok,
            "peak_vram_gb": float(probe_peak_vram_gb),
            "elapsed_seconds": float(probe_elapsed),
            "pages_per_s": float(n_full_p / probe_elapsed),
            "batch_c1a_seconds_est": batch_c1a_seconds_est,
        },
        "throughput": pilot_metrics,
        "pilot_metrics": pilot_metrics,
        "online_load_seconds": cold_load["online_load_seconds"],
        "warm_cuda_load_seconds": cold_load["warm_cuda_load_seconds"],
        "hf_nvme_staging_seconds": cold_load["hf_nvme_staging_seconds"],
        "online_ms_per_query": float(online_mean_ms),
        "peak_vram_gb": float(peak_vram_gb),
        "container_wall_seconds": float(container_wall),
    }


@app.function(
    image=heaven_image,
    gpu="L4",
    cpu=4,
    memory=32768,
    timeout=2400,
    retries=0,
    max_containers=1,
    volumes=_HEAVEN_VOLUMES,
)
def index_b1_dla_remote(payload: dict[str, Any]) -> dict[str, Any]:
    """B1: Materialize 5,385 page symlinks + label-free test.json on /jev and run DLA."""
    import torch

    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    jev_volume.reload()
    _verify_repo_clean()

    cohort_pages: list[dict[str, Any]] = list(payload["pages"])
    heaven_queries: list[dict[str, str]] = [
        {"id": str(q["id"]), "query": str(q["query"])} for q in payload["heaven_queries"]
    ]
    existing_pids = _m26_existing_page_ids()
    page_mapping = hc.verify_5385_page_mapping(cohort_pages, existing_pids)
    if not page_mapping["passed"]:
        raise RuntimeError(f"5,385-page mapping check failed: {page_mapping}")

    hf_refs = _hydrate_and_pin_hf_repos(hydrate=True, repos=DLA_HF_REPOS)

    bench_root = Path(JEV_BENCHMARK_BASE) / "benchmark"
    ds_durable = bench_root / DEFAULT_DATASET_DIR
    ds_durable.mkdir(parents=True, exist_ok=True)
    _write_heaven_queries_json(ds_durable, heaven_queries)
    runtime_ds = _build_runtime_pages_shadow(
        ds_durable,
        cohort_pages,
        runtime_name="b1_full",
        copy_pages=True,
        skip_link_names=("layout.json",),
    )
    files = _verify_benchmark_page_files(runtime_ds, hc.PAGE_COUNT)

    (dla_mod, vs_utils_mod) = _import_heaven_modules("indexing/vs-page", ("DLA", "utils"))
    t0 = time.perf_counter()
    with _allow_legacy_torch_load():
        dla = dla_mod.DLA(device="0")
    layout_data = dla.process_dataset(dataset=DEFAULT_DATASET_DIR)
    torch.cuda.synchronize()
    dla_elapsed = time.perf_counter() - t0
    del dla
    gc.collect()
    torch.cuda.empty_cache()

    expected_keys = {vs_utils_mod.clean_name(f) for f in files}
    if set(layout_data.keys()) != expected_keys:
        raise RuntimeError(
            f"DLA layout keys mismatch: {len(layout_data)} != {len(expected_keys)}"
        )
    empty_keys = [k for k, v in layout_data.items() if not v]
    if empty_keys:
        raise RuntimeError(f"DLA error_cnt={len(empty_keys)} (e.g. {empty_keys[:3]})")

    _sync_runtime_outputs_to_durable(runtime_ds, ds_durable)
    jev_volume.commit()

    return {
        "schema_version": SCHEMA_VERSION,
        "qrels_read": False,
        "stage": "B1_DLA",
        "page_count": len(files),
        "layout_keys": len(layout_data),
        "error_cnt": len(empty_keys),
        "layout_sha256": _sha256_file(ds_durable / "layout.json"),
        "hf_refs_verified": bool(hf_refs["verified"]),
        "dla_seconds": float(dla_elapsed),
        "dla_pages_per_s": float(len(files) / max(dla_elapsed, 1e-6)),
        "peak_vram_gb": float(torch.cuda.max_memory_allocated() / (1024**3)),
        "container_wall_seconds": float(time.perf_counter() - started),
    }


@app.function(
    image=heaven_image,
    gpu="L4",
    cpu=4,
    memory=32768,
    timeout=2400,
    retries=0,
    max_containers=4,
    volumes=_HEAVEN_VOLUMES,
)
def index_b1_dla_shard_remote(payload: dict[str, Any]) -> dict[str, Any]:
    """B1 Shard: Stage `[start, stop)` PNGs to container-local NVMe, run DLA, save shard JSON to `/jev`."""
    started = time.perf_counter()
    jev_volume.reload()
    _verify_repo_clean()

    cohort_pages: list[dict[str, Any]] = list(payload["pages"])
    shard_index = hc._require_non_bool_int(payload["shard_index"], "shard_index", minimum=0)
    num_shards = hc._require_non_bool_int(payload["num_shards"], "num_shards", minimum=1)
    start = hc._require_non_bool_int(payload["start"], "start", minimum=0)
    stop = hc._require_non_bool_int(payload["stop"], "stop", minimum=1)
    shard_pages = _slice_sorted_cohort_pages(cohort_pages, start, stop)
    expected_files = [f"{r['document_id']}_{r['page_number']}.png" for r in shard_pages]

    shard_dir = Path(JEV_BENCHMARK_BASE) / "shards" / "b1_dla"
    shard_path = shard_dir / f"shard_{shard_index:02d}.json"
    resume_meta = _load_verified_shard_resume_meta(
        shard_path,
        shard_index=shard_index,
        num_shards=num_shards,
        start=start,
        stop=stop,
        expected_files=expected_files,
    )
    if resume_meta is not None:
        return {
            "schema_version": SCHEMA_VERSION,
            "qrels_read": False,
            "stage": "B1_DLA_SHARD",
            "shard_index": shard_index,
            "num_shards": num_shards,
            "start": start,
            "stop": stop,
            "page_count": len(expected_files),
            "layout_keys": int(resume_meta.get("layout_keys", len(expected_files))),
            "error_cnt": 0,
            "shard_path": str(shard_path),
            "hf_refs_verified": True,
            "dla_seconds": 0.0,
            "dla_pages_per_s": 0.0,
            "peak_vram_gb": 0.0,
            "resumed_from_volume": True,
            "container_wall_seconds": float(time.perf_counter() - started),
        }

    import torch

    torch.cuda.reset_peak_memory_stats()
    hf_refs = _hydrate_and_pin_hf_repos(hydrate=False, repos=DLA_HF_REPOS)

    ds_durable = Path(JEV_BENCHMARK_BASE) / "benchmark" / DEFAULT_DATASET_DIR
    runtime_ds = _build_runtime_pages_shadow(
        ds_durable,
        shard_pages,
        runtime_name=f"b1_s{shard_index}",
        copy_pages=True,
        link_durable_items=False,
    )
    files = _verify_benchmark_page_files(runtime_ds, stop - start)

    (dla_mod, vs_utils_mod) = _import_heaven_modules("indexing/vs-page", ("DLA", "utils"))
    t0 = time.perf_counter()
    with _allow_legacy_torch_load():
        dla = dla_mod.DLA(device="0")
    layout_data = dla.process_dataset(dataset=DEFAULT_DATASET_DIR)
    torch.cuda.synchronize()
    dla_elapsed = time.perf_counter() - t0
    del dla
    gc.collect()
    torch.cuda.empty_cache()

    expected_keys = {vs_utils_mod.clean_name(f) for f in files}
    if len(layout_data) != (stop - start) or set(layout_data.keys()) != expected_keys:
        raise RuntimeError(
            f"B1 DLA shard {shard_index} keys mismatch: {len(layout_data)} != {stop - start}"
        )
    empty_keys = [k for k, v in layout_data.items() if not v]
    if empty_keys:
        raise RuntimeError(f"B1 DLA shard {shard_index} error_cnt={len(empty_keys)} (e.g. {empty_keys[:3]})")

    shard_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(
        shard_path,
        json.dumps(
            {
                "shard_index": shard_index,
                "num_shards": num_shards,
                "start": start,
                "stop": stop,
                "filenames": files,
                "layout": layout_data,
            },
            ensure_ascii=False,
        ),
    )
    _write_shard_meta_receipt(
        shard_path,
        stage="B1_DLA_SHARD",
        shard_index=shard_index,
        num_shards=num_shards,
        start=start,
        stop=stop,
        filenames=files,
        extra={"layout_keys": len(layout_data)},
    )
    jev_volume.commit()

    return {
        "schema_version": SCHEMA_VERSION,
        "qrels_read": False,
        "stage": "B1_DLA_SHARD",
        "shard_index": shard_index,
        "num_shards": num_shards,
        "start": start,
        "stop": stop,
        "page_count": len(files),
        "layout_keys": len(layout_data),
        "error_cnt": 0,
        "shard_path": str(shard_path),
        "hf_refs_verified": bool(hf_refs["verified"]),
        "dla_seconds": float(dla_elapsed),
        "dla_pages_per_s": float(len(files) / max(dla_elapsed, 1e-6)),
        "peak_vram_gb": float(torch.cuda.max_memory_allocated() / (1024**3)),
        "resumed_from_volume": False,
        "container_wall_seconds": float(time.perf_counter() - started),
    }


@app.function(
    image=heaven_image,
    gpu="L4",
    cpu=4,
    memory=32768,
    timeout=1200,
    retries=0,
    max_containers=1,
    volumes=_HEAVEN_VOLUMES,
)
def index_b1_dla_merge_remote(payload: dict[str, Any]) -> dict[str, Any]:
    """B1 Merge: Merge `b1_dla` shards in sorted order, verify 5,385 keys & 0 errors, write `layout.json`."""
    started = time.perf_counter()
    jev_volume.reload()
    _verify_repo_clean()
    _configure_hf_env(offline=True)

    cohort_pages: list[dict[str, Any]] = list(payload["pages"])
    heaven_queries: list[dict[str, str]] = [
        {"id": str(q["id"]), "query": str(q["query"])} for q in payload["heaven_queries"]
    ]
    num_shards = hc._require_non_bool_int(payload["num_shards"], "num_shards", minimum=1)

    existing_pids = _m26_existing_page_ids()
    page_mapping = hc.verify_5385_page_mapping(cohort_pages, existing_pids)
    if not page_mapping["passed"]:
        raise RuntimeError(f"5,385-page mapping check failed: {page_mapping}")

    expected_files = sorted(f"{row['document_id']}_{row['page_number']}.png" for row in cohort_pages)
    if len(expected_files) != hc.PAGE_COUNT:
        raise RuntimeError(f"Expected {hc.PAGE_COUNT} files, got {len(expected_files)}")

    shard_dir = Path(JEV_BENCHMARK_BASE) / "shards" / "b1_dla"
    shard_dicts: list[dict[str, Any]] = []
    for shard_idx in range(num_shards):
        shard_path = shard_dir / f"shard_{shard_idx:02d}.json"
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing B1 DLA shard: {shard_path}")
        shard_dicts.append(json.loads(shard_path.read_bytes().decode("utf-8")))
    expected_stems = [hc._heaven_clean_name(f) for f in expected_files]
    merged_layout = merge_b1_dla_shard_layouts(shard_dicts, expected_stems)

    ds_durable = Path(JEV_BENCHMARK_BASE) / "benchmark" / DEFAULT_DATASET_DIR
    ds_durable.mkdir(parents=True, exist_ok=True)
    _write_heaven_queries_json(ds_durable, heaven_queries)
    layout_path = ds_durable / "layout.json"
    _atomic_write_text(layout_path, json.dumps(merged_layout, ensure_ascii=False))
    jev_volume.commit()

    return {
        "schema_version": SCHEMA_VERSION,
        "qrels_read": False,
        "stage": "B1_DLA_MERGE",
        "num_shards": num_shards,
        "page_count": len(expected_files),
        "layout_keys": len(merged_layout),
        "error_cnt": 0,
        "layout_sha256": _sha256_file(layout_path),
        "container_wall_seconds": float(time.perf_counter() - started),
    }


@app.function(
    image=heaven_image,
    gpu="L4",
    cpu=4,
    memory=32768,
    timeout=2400,
    retries=0,
    max_containers=1,
    volumes=_HEAVEN_VOLUMES,
)
def index_b2_assemble_vspage_remote(payload: dict[str, Any]) -> dict[str, Any]:
    """B2: Run Assemble (with naive_concat shim) + DSEEncoder.process_vs_page on 5,385 pages."""
    import torch

    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    jev_volume.reload()
    _verify_repo_clean()
    _hydrate_and_pin_hf_repos(hydrate=False, repos=DSE_HF_REPOS)

    cohort_pages: list[dict[str, Any]] = list(payload["pages"])
    ds_durable = Path(JEV_BENCHMARK_BASE) / "benchmark" / DEFAULT_DATASET_DIR
    runtime_ds = _build_runtime_pages_shadow(
        ds_durable,
        cohort_pages,
        runtime_name="b2_full",
        copy_pages=True,
        skip_link_names=(
            "vs-page",
            "layout_chunk_mapping.json",
            "layout_chunk_mapping_postprocessed.json",
            "vs-page_embeddings_dse.pt",
            "vs-page_embeddings_mapping.json",
        ),
    )
    _verify_benchmark_page_files(runtime_ds, hc.PAGE_COUNT)

    (vs_utils_mod, assemble_mod) = _import_heaven_modules("indexing/vs-page", ("utils", "assemble"))
    tracker = hc.install_naive_concat_shim(vs_utils_mod, assemble_module=assemble_mod)

    t0 = time.perf_counter()
    assembler = assemble_mod.Assemble(dataset=DEFAULT_DATASET_DIR, layout_fname="layout")
    chunk_map = assembler.process(reduction_factor=15, chunk_threshold=20)
    post_map = assembler.postprocess(reduction_factor=15)
    assemble_elapsed = time.perf_counter() - t0

    covered_pages = {p for plist in post_map.values() for p in plist}
    if len(covered_pages) != hc.PAGE_COUNT:
        raise RuntimeError(
            f"Assemble.postprocess covered {len(covered_pages)} unique pages != {hc.PAGE_COUNT}"
        )

    (dse_mod,) = _import_heaven_modules("indexing/encode", ("dse_encoder",))
    with _prefer_mmap_torch_load():
        dse_enc = dse_mod.DSEEncoder(device="0")
    t0 = time.perf_counter()
    vs_emb = dse_enc.process_vs_page(encoder_type="dse", dataset=DEFAULT_DATASET_DIR)
    torch.cuda.synchronize()
    vspage_dse_elapsed = time.perf_counter() - t0
    dse_enc.cleanup()
    del dse_enc
    gc.collect()
    torch.cuda.empty_cache()

    if not torch.isfinite(vs_emb).all():
        raise RuntimeError("Non-finite entries in vs-page_embeddings_dse.pt")

    _sync_runtime_outputs_to_durable(runtime_ds, ds_durable)
    jev_volume.commit()

    return {
        "schema_version": SCHEMA_VERSION,
        "qrels_read": False,
        "stage": "B2_ASSEMBLE_VSPAGE",
        "chunk_count": len(chunk_map),
        "covered_unique_pages": len(covered_pages),
        "vs_page_embeddings_shape": list(vs_emb.shape),
        "naive_concat_invocations": int(tracker["invocations"]),
        "assemble_seconds": float(assemble_elapsed),
        "vspage_dse_seconds": float(vspage_dse_elapsed),
        "peak_vram_gb": float(torch.cuda.max_memory_allocated() / (1024**3)),
        "container_wall_seconds": float(time.perf_counter() - started),
    }


@app.function(
    image=heaven_image,
    gpu="L4",
    cpu=4,
    memory=32768,
    timeout=2400,
    retries=0,
    max_containers=4,
    volumes=_HEAVEN_VOLUMES,
)
def index_b3_dse_shard_remote(payload: dict[str, Any]) -> dict[str, Any]:
    """B3 Shard: Encode DSE single-vector embeddings for page range `[start, stop)`."""
    started = time.perf_counter()
    jev_volume.reload()
    _verify_repo_clean()

    cohort_pages: list[dict[str, Any]] = list(payload["pages"])
    shard_index = hc._require_non_bool_int(payload["shard_index"], "shard_index", minimum=0)
    num_shards = hc._require_non_bool_int(payload["num_shards"], "num_shards", minimum=1)
    start = hc._require_non_bool_int(payload["start"], "start", minimum=0)
    stop = hc._require_non_bool_int(payload["stop"], "stop", minimum=1)
    shard_pages = _slice_sorted_cohort_pages(cohort_pages, start, stop)
    expected_files = [f"{r['document_id']}_{r['page_number']}.png" for r in shard_pages]

    ds_durable = Path(JEV_BENCHMARK_BASE) / "benchmark" / DEFAULT_DATASET_DIR
    shard_dir = ds_durable / "shards_dse"
    shard_path = shard_dir / f"shard_{shard_index:02d}_of_{num_shards:02d}.pt"
    resume_meta = _load_verified_shard_resume_meta(
        shard_path,
        shard_index=shard_index,
        num_shards=num_shards,
        start=start,
        stop=stop,
        expected_files=expected_files,
    )
    if resume_meta is not None:
        return {
            "schema_version": SCHEMA_VERSION,
            "qrels_read": False,
            "stage": "B3_DSE_SHARD",
            "shard_index": shard_index,
            "num_shards": num_shards,
            "start": start,
            "stop": stop,
            "encoded_pages": len(expected_files),
            "page_count": len(expected_files),
            "shape": list(resume_meta.get("shape", [len(expected_files), 1536])),
            "encode_seconds": 0.0,
            "peak_vram_gb": 0.0,
            "resumed_from_volume": True,
            "container_wall_seconds": float(time.perf_counter() - started),
        }

    import torch

    torch.cuda.reset_peak_memory_stats()
    _hydrate_and_pin_hf_repos(hydrate=False, repos=DSE_HF_REPOS)

    runtime_ds = _build_runtime_pages_shadow(
        ds_durable,
        shard_pages,
        runtime_name=f"b3_s{shard_index}",
        copy_pages=True,
        link_durable_items=False,
    )
    shard_files = _verify_benchmark_page_files(runtime_ds, stop - start)

    (dse_mod,) = _import_heaven_modules("indexing/encode", ("dse_encoder",))
    with _prefer_mmap_torch_load():
        dse_enc = dse_mod.DSEEncoder(device="0")
    embs: list[torch.Tensor] = []
    t0 = time.perf_counter()
    for fname in shard_files:
        emb, _ = dse_enc._process_single_item(str(runtime_ds / "pages" / fname))
        embs.append((emb.squeeze(0) if emb.dim() > 1 else emb).cpu())
    torch.cuda.synchronize()
    encode_elapsed = time.perf_counter() - t0
    dse_enc.cleanup()
    del dse_enc
    gc.collect()
    torch.cuda.empty_cache()

    stacked = torch.stack(embs)
    if not torch.isfinite(stacked).all():
        raise RuntimeError(f"Non-finite DSE embeddings in shard {shard_index}")

    shard_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = shard_path.with_name(f"{shard_path.name}.{uuid.uuid4().hex}.tmp")
    torch.save(
        {
            "shard_index": shard_index,
            "num_shards": num_shards,
            "start": start,
            "stop": stop,
            "filenames": shard_files,
            "embeddings": stacked,
        },
        tmp_path,
    )
    os.replace(tmp_path, shard_path)
    _write_shard_meta_receipt(
        shard_path,
        stage="B3_DSE_SHARD",
        shard_index=shard_index,
        num_shards=num_shards,
        start=start,
        stop=stop,
        filenames=shard_files,
        extra={"shape": list(stacked.shape)},
    )
    jev_volume.commit()

    return {
        "schema_version": SCHEMA_VERSION,
        "qrels_read": False,
        "stage": "B3_DSE_SHARD",
        "shard_index": shard_index,
        "num_shards": num_shards,
        "start": start,
        "stop": stop,
        "encoded_pages": len(shard_files),
        "page_count": len(shard_files),
        "shape": list(stacked.shape),
        "encode_seconds": float(encode_elapsed),
        "peak_vram_gb": float(torch.cuda.max_memory_allocated() / (1024**3)),
        "resumed_from_volume": False,
        "container_wall_seconds": float(time.perf_counter() - started),
    }


@app.function(
    image=heaven_image,
    gpu="L4",
    cpu=4,
    memory=32768,
    timeout=1200,
    retries=0,
    max_containers=1,
    volumes=_HEAVEN_VOLUMES,
)
def index_b3_dse_merge_remote(payload: dict[str, Any]) -> dict[str, Any]:
    """B3 Merge: Merge DSE page shards in exact sorted order, write mapping & query DSE embeddings."""
    import torch
    import torch.nn.functional as F

    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    jev_volume.reload()
    _verify_repo_clean()
    _hydrate_and_pin_hf_repos(hydrate=False, repos=DSE_HF_REPOS)

    cohort_pages: list[dict[str, Any]] = list(payload["pages"])
    num_shards = hc._require_non_bool_int(payload["num_shards"], "num_shards", minimum=1)
    expected_ranges = plan_sharded_ranges(hc.PAGE_COUNT, num_shards)

    ds_durable = Path(JEV_BENCHMARK_BASE) / "benchmark" / DEFAULT_DATASET_DIR
    runtime_ds = _build_runtime_pages_shadow(
        ds_durable, cohort_pages, runtime_name="b3_merge", copy_pages=False
    )
    files = _verify_benchmark_page_files(runtime_ds, hc.PAGE_COUNT)

    shard_dir = ds_durable / "shards_dse"
    merged_chunks: list[torch.Tensor] = []
    seen_files: list[str] = []
    for shard_idx, (exp_start, exp_stop) in enumerate(expected_ranges):
        shard_path = shard_dir / f"shard_{shard_idx:02d}_of_{num_shards:02d}.pt"
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing DSE shard {shard_path}")
        obj = torch.load(shard_path, map_location="cpu", weights_only=False)
        if obj["start"] != exp_start or obj["stop"] != exp_stop:
            raise RuntimeError(f"DSE shard {shard_idx} range mismatch: {obj['start']}..{obj['stop']}")
        if list(obj["filenames"]) != files[exp_start:exp_stop]:
            raise RuntimeError(f"DSE shard {shard_idx} filenames mismatch")
        merged_chunks.append(obj["embeddings"])
        seen_files.extend(obj["filenames"])

    if seen_files != files:
        raise RuntimeError("Merged DSE filenames do not match sorted pages 0..5384")

    full_emb = F.normalize(torch.cat(merged_chunks, dim=0), p=2, dim=-1)
    if full_emb.shape[0] != hc.PAGE_COUNT or not torch.isfinite(full_emb).all():
        raise RuntimeError(f"Invalid merged DSE embeddings shape={list(full_emb.shape)}")

    (dse_mod,) = _import_heaven_modules("indexing/encode", ("dse_encoder",))
    with _prefer_mmap_torch_load():
        dse_enc = dse_mod.DSEEncoder(device="0")
    mapping_dict = dse_enc.create_mapping(files)
    mapping_json = json.dumps(mapping_dict)
    _atomic_write_text(ds_durable / "embeddings_mapping.json", mapping_json)
    torch.save(full_emb, ds_durable / "embeddings_dse.pt")
    dse_enc.process_queries(encoder_type="dse", dataset=DEFAULT_DATASET_DIR)
    torch.cuda.synchronize()
    dse_enc.cleanup()
    del dse_enc
    gc.collect()
    torch.cuda.empty_cache()

    _sync_runtime_outputs_to_durable(runtime_ds, ds_durable)
    mapping_sha = _sha256_file(ds_durable / "embeddings_mapping.json")
    q_dse = torch.load(ds_durable / "query_embeddings_dse.pt", map_location="cpu", weights_only=False)
    if q_dse.shape[0] != hc.QUERY_COUNT:
        raise RuntimeError(f"query_embeddings_dse.pt count {q_dse.shape[0]} != {hc.QUERY_COUNT}")

    jev_volume.commit()
    return {
        "schema_version": SCHEMA_VERSION,
        "qrels_read": False,
        "stage": "B3_DSE_MERGE",
        "page_embeddings_shape": list(full_emb.shape),
        "query_embeddings_shape": list(q_dse.shape),
        "embeddings_mapping_sha256": mapping_sha,
        "peak_vram_gb": float(torch.cuda.max_memory_allocated() / (1024**3)),
        "container_wall_seconds": float(time.perf_counter() - started),
    }


@app.function(
    image=heaven_image,
    gpu="L4",
    cpu=4,
    memory=32768,
    timeout=2400,
    retries=0,
    max_containers=4,
    volumes=_HEAVEN_VOLUMES,
)
def index_b4_colqwen_shard_remote(payload: dict[str, Any]) -> dict[str, Any]:
    """B4 Shard: Encode ColQwen2.5 multi-vector page embeddings & input_ids for `[start, stop)`."""
    started = time.perf_counter()
    jev_volume.reload()
    _verify_repo_clean()

    cohort_pages: list[dict[str, Any]] = list(payload["pages"])
    shard_index = hc._require_non_bool_int(payload["shard_index"], "shard_index", minimum=0)
    num_shards = hc._require_non_bool_int(payload["num_shards"], "num_shards", minimum=1)
    start = hc._require_non_bool_int(payload["start"], "start", minimum=0)
    stop = hc._require_non_bool_int(payload["stop"], "stop", minimum=1)
    shard_pages = _slice_sorted_cohort_pages(cohort_pages, start, stop)
    expected_files = [f"{r['document_id']}_{r['page_number']}.png" for r in shard_pages]

    ds_durable = Path(JEV_BENCHMARK_BASE) / "benchmark" / DEFAULT_DATASET_DIR
    shard_dir = ds_durable / "shards_colqwen25"
    shard_path = shard_dir / f"shard_{shard_index:02d}_of_{num_shards:02d}.pt"
    resume_meta = _load_verified_shard_resume_meta(
        shard_path,
        shard_index=shard_index,
        num_shards=num_shards,
        start=start,
        stop=stop,
        expected_files=expected_files,
    )
    if resume_meta is not None:
        return {
            "schema_version": SCHEMA_VERSION,
            "qrels_read": False,
            "stage": "B4_COLQWEN_SHARD",
            "shard_index": shard_index,
            "num_shards": num_shards,
            "start": start,
            "stop": stop,
            "encoded_pages": len(expected_files),
            "page_count": len(expected_files),
            "max_tokens": int(resume_meta.get("max_tokens", 0)),
            "encode_seconds": 0.0,
            "peak_vram_gb": 0.0,
            "resumed_from_volume": True,
            "container_wall_seconds": float(time.perf_counter() - started),
        }

    import torch

    torch.cuda.reset_peak_memory_stats()
    _hydrate_and_pin_hf_repos(hydrate=False, repos=COLQWEN_SHARD_HF_REPOS)

    runtime_ds = _build_runtime_pages_shadow(
        ds_durable,
        shard_pages,
        runtime_name=f"b4_s{shard_index}",
        copy_pages=True,
        link_durable_items=False,
    )
    shard_files = _verify_benchmark_page_files(runtime_ds, stop - start)

    (col_mod,) = _import_heaven_modules("indexing/encode", ("colqwen25_encoder",))
    col_enc = col_mod.ColQwen25Encoder(device="0")
    restore_colqwen25_query_prefix(col_enc)
    embs_list: list[torch.Tensor] = []
    ids_list: list[torch.Tensor] = []
    t0 = time.perf_counter()
    for fname in shard_files:
        emb, input_id = col_enc._process_single_item(str(runtime_ds / "pages" / fname))
        e_cpu = (emb.squeeze(0) if emb.dim() > 1 else emb).cpu()
        i_cpu = (input_id.squeeze(0) if input_id.dim() > 1 else input_id).cpu()
        if not torch.isfinite(e_cpu).all():
            raise RuntimeError(f"Non-finite ColQwen2.5 embedding on {fname}")
        embs_list.append(e_cpu)
        ids_list.append(i_cpu)
        torch.cuda.empty_cache()
    torch.cuda.synchronize()
    encode_elapsed = time.perf_counter() - t0
    col_enc.cleanup()
    del col_enc
    gc.collect()
    torch.cuda.empty_cache()

    max_tokens = max(int(e.shape[0]) for e in embs_list)
    shard_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = shard_path.with_name(f"{shard_path.name}.{uuid.uuid4().hex}.tmp")
    torch.save(
        {
            "shard_index": shard_index,
            "num_shards": num_shards,
            "start": start,
            "stop": stop,
            "filenames": shard_files,
            "embeddings_list": embs_list,
            "input_ids_list": ids_list,
        },
        tmp_path,
    )
    os.replace(tmp_path, shard_path)
    _write_shard_meta_receipt(
        shard_path,
        stage="B4_COLQWEN_SHARD",
        shard_index=shard_index,
        num_shards=num_shards,
        start=start,
        stop=stop,
        filenames=shard_files,
        extra={"max_tokens": max_tokens},
    )
    jev_volume.commit()

    return {
        "schema_version": SCHEMA_VERSION,
        "qrels_read": False,
        "stage": "B4_COLQWEN_SHARD",
        "shard_index": shard_index,
        "num_shards": num_shards,
        "start": start,
        "stop": stop,
        "encoded_pages": len(shard_files),
        "page_count": len(shard_files),
        "max_tokens": max_tokens,
        "encode_seconds": float(encode_elapsed),
        "peak_vram_gb": float(torch.cuda.max_memory_allocated() / (1024**3)),
        "resumed_from_volume": False,
        "container_wall_seconds": float(time.perf_counter() - started),
    }


@app.function(
    image=heaven_image,
    gpu="L4",
    cpu=4,
    memory=32768,
    timeout=1800,
    retries=0,
    max_containers=1,
    volumes=_HEAVEN_VOLUMES,
)
def index_b4_colqwen_merge_remote(payload: dict[str, Any]) -> dict[str, Any]:
    """B4 Merge: Left-pad and normalize 5,385 ColQwen2.5 tensors, encode queries, run QueryPreprocessor."""
    import torch
    import torch.nn.functional as F
    from torch.nn.utils.rnn import pad_sequence

    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    jev_volume.reload()
    _verify_repo_clean()
    _hydrate_and_pin_hf_repos(hydrate=False, repos=COLQWEN_MERGE_HF_REPOS)

    cohort_pages: list[dict[str, Any]] = list(payload["pages"])
    num_shards = hc._require_non_bool_int(payload["num_shards"], "num_shards", minimum=1)
    expected_ranges = plan_sharded_ranges(hc.PAGE_COUNT, num_shards)

    ds_durable = Path(JEV_BENCHMARK_BASE) / "benchmark" / DEFAULT_DATASET_DIR
    mapping_path = ds_durable / "embeddings_mapping.json"
    if not mapping_path.is_file():
        raise FileNotFoundError(f"B3 embeddings_mapping.json missing: {mapping_path}")
    b3_mapping_bytes = mapping_path.read_bytes()
    b3_mapping_sha = hashlib.sha256(b3_mapping_bytes).hexdigest()

    runtime_ds = _build_runtime_pages_shadow(
        ds_durable, cohort_pages, runtime_name="b4_merge", copy_pages=False
    )
    files = _verify_benchmark_page_files(runtime_ds, hc.PAGE_COUNT)

    shard_dir = ds_durable / "shards_colqwen25"
    all_embs: list[torch.Tensor] = []
    all_ids: list[torch.Tensor] = []
    seen_files: list[str] = []
    for shard_idx, (exp_start, exp_stop) in enumerate(expected_ranges):
        shard_path = shard_dir / f"shard_{shard_idx:02d}_of_{num_shards:02d}.pt"
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing ColQwen2.5 shard {shard_path}")
        obj = torch.load(shard_path, map_location="cpu", weights_only=False)
        if obj["start"] != exp_start or obj["stop"] != exp_stop:
            raise RuntimeError(f"ColQwen2.5 shard {shard_idx} range mismatch")
        if list(obj["filenames"]) != files[exp_start:exp_stop]:
            raise RuntimeError(f"ColQwen2.5 shard {shard_idx} filenames mismatch")
        all_embs.extend(obj["embeddings_list"])
        all_ids.extend(obj["input_ids_list"])
        seen_files.extend(obj["filenames"])
        del obj
        gc.collect()

    if seen_files != files or len(all_embs) != hc.PAGE_COUNT or len(all_ids) != hc.PAGE_COUNT:
        raise RuntimeError("Merged ColQwen2.5 shards do not cover 5,385 pages in exact order")

    (col_mod,) = _import_heaven_modules("indexing/encode", ("colqwen25_encoder",))
    col_enc = col_mod.ColQwen25Encoder(device="0")
    colqwen25_query_prefix = restore_colqwen25_query_prefix(col_enc)

    expected_mapping = col_enc.create_mapping(files)
    if json.loads(b3_mapping_bytes.decode("utf-8")) != expected_mapping:
        raise RuntimeError("B4 embeddings_mapping.json deviates from B3 mapping")

    padded_emb = pad_sequence(all_embs, batch_first=True, padding_side="left", padding_value=0)
    del all_embs
    gc.collect()
    # Normalize in row chunks to stay well under 32 GiB CPU RAM ceiling.
    for row_start in range(0, padded_emb.shape[0], 512):
        row_end = min(row_start + 512, padded_emb.shape[0])
        padded_emb[row_start:row_end] = F.normalize(padded_emb[row_start:row_end], p=2, dim=-1)
    if not torch.isfinite(padded_emb).all():
        raise RuntimeError("Non-finite entries after ColQwen2.5 left-pad normalization")

    padded_ids = pad_sequence(all_ids, batch_first=True, padding_side="left", padding_value=-1)
    del all_ids
    gc.collect()

    torch.save(padded_emb, ds_durable / "embeddings_colqwen25.pt")
    emb_shape = list(padded_emb.shape)
    del padded_emb
    gc.collect()
    torch.save(padded_ids, ds_durable / "input_ids_colqwen25.pt")
    ids_shape = list(padded_ids.shape)
    del padded_ids
    gc.collect()

    col_enc.process_queries(encoder_type="colqwen25", dataset=DEFAULT_DATASET_DIR)
    torch.cuda.synchronize()
    col_enc.cleanup()
    del col_enc
    gc.collect()
    torch.cuda.empty_cache()

    # Re-write exact B3 mapping bytes if encode helpers ran on runtime_ds, and run QueryPreprocessor.
    _sync_runtime_outputs_to_durable(runtime_ds, ds_durable)
    if hashlib.sha256(mapping_path.read_bytes()).hexdigest() != b3_mapping_sha:
        raise RuntimeError("embeddings_mapping.json SHA-256 drifted between B3 and B4")

    (prep_mod,) = _import_heaven_modules("retrieval/heaven", ("preprocess",))
    preprocessor = prep_mod.QueryPreprocessor(model="colqwen25")
    tokenized = preprocessor.preprocess_dataset(DEFAULT_DATASET_DIR)
    if len(tokenized) != hc.QUERY_COUNT or "query_pos_colqwen25" not in tokenized[0]:
        raise RuntimeError("QueryPreprocessor failed to generate query_pos_colqwen25 for 172 queries")

    _sync_runtime_outputs_to_durable(runtime_ds, ds_durable)
    q_emb = torch.load(ds_durable / "query_embeddings_colqwen25.pt", map_location="cpu", weights_only=False)
    q_ids = torch.load(ds_durable / "query_input_ids_colqwen25.pt", map_location="cpu", weights_only=False)
    if q_emb.shape[0] != hc.QUERY_COUNT or q_ids.shape[0] != hc.QUERY_COUNT:
        raise RuntimeError("ColQwen2.5 query tensor count != 172")
    sample_cleaned_tokens = _verify_colqwen_query_prefix_tokens(
        preprocessor, ds_durable / "query_input_ids_colqwen25.pt", "B4 merge"
    )
    del preprocessor

    jev_volume.commit()
    return {
        "schema_version": SCHEMA_VERSION,
        "qrels_read": False,
        "stage": "B4_COLQWEN_MERGE",
        "colqwen25_query_prefix": colqwen25_query_prefix,
        "sample_cleaned_query_tokens": [str(tok) for tok in sample_cleaned_tokens[:5]],
        "page_embeddings_shape": emb_shape,
        "page_input_ids_shape": ids_shape,
        "query_embeddings_shape": list(q_emb.shape),
        "query_input_ids_shape": list(q_ids.shape),
        "embeddings_mapping_sha256": b3_mapping_sha,
        "tokenized_query_count": len(tokenized),
        "peak_vram_gb": float(torch.cuda.max_memory_allocated() / (1024**3)),
        "container_wall_seconds": float(time.perf_counter() - started),
    }


@app.function(
    image=heaven_image,
    gpu="L4",
    cpu=4,
    memory=32768,
    timeout=1800,
    retries=0,
    max_containers=1,
    volumes=_HEAVEN_VOLUMES,
)
def run_heaven_batch_c1a_remote(payload: dict[str, Any]) -> dict[str, Any]:
    """C1a: Run unmodified `run_external_vidoseek.py heaven` + capture validated batch sidecar."""
    import torch

    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    jev_volume.reload()
    rev = _verify_repo_clean()
    _hydrate_and_pin_hf_repos(hydrate=False, repos=C1A_HF_REPOS)

    cohort_bytes = str(payload["cohort_json_text"]).encode("utf-8")
    cohort_pages: list[dict[str, Any]] = list(payload["pages"])
    ds_durable = Path(JEV_BENCHMARK_BASE) / "benchmark" / DEFAULT_DATASET_DIR
    runtime_ds = _build_runtime_pages_shadow(
        ds_durable, cohort_pages, runtime_name="c1a_batch", copy_pages=False
    )

    with tempfile.TemporaryDirectory(prefix="c1a-cohort-") as tmp:
        tmp_dir = Path(tmp)
        cohort_path = tmp_dir / "cohort.json"
        cohort_path.write_bytes(cohort_bytes)
        out_rankings = tmp_dir / "heaven-batch-rankings.jsonl"

        t_cli0 = time.perf_counter()
        proc = subprocess.run(
            [
                sys.executable,
                "/opt/qpaf/scripts/run_external_vidoseek.py",
                "heaven",
                "--repo",
                "/opt/HEAVEN",
                "--cohort",
                str(cohort_path),
                "--out",
                str(out_rankings),
                "--dataset-dir",
                DEFAULT_DATASET_DIR,
                "--device",
                "0",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        cli_seconds = time.perf_counter() - t_cli0
        if proc.returncode != 0:
            raise RuntimeError(
                f"run_external_vidoseek.py heaven failed (rc={proc.returncode}): "
                f"{proc.stderr.strip() or proc.stdout.strip()}"
            )
        rankings_text = out_rankings.read_text(encoding="utf-8")

    batch_ranking_rows = [json.loads(line) for line in rankings_text.splitlines() if line.strip()]
    aliases = {
        f"{row['document_id']}_{row['page_number']}{suf}": str(row["page_id"])
        for row in cohort_pages
        for suf in ("", ".png", ".jpg", ".jpeg")
    }
    _import_heaven_modules("retrieval/heaven", ("heaven", "stage2"))
    t_cap0 = time.perf_counter()
    capture = _run_heaven_batch_arrays(
        dataset_name=DEFAULT_DATASET_DIR,
        dataset_dir=runtime_ds,
        page_aliases=aliases,
        k_stage1=200,
        batch_size=256,
    )
    capture_seconds = time.perf_counter() - t_cap0

    sidecar_rows = [
        {
            "query_id": row["query_id"],
            "top20_scores": row["top20_scores"],
            "stage1_top200_page_ids": row["stage1_top200_page_ids"],
            "stage2_top50_page_ids": row["stage2_top50_page_ids"],
        }
        for row in capture["rows"]
    ]
    parity = validate_batch_sidecar_against_rankings(
        batch_ranking_rows, sidecar_rows, expected_query_count=hc.QUERY_COUNT
    )
    sidecar_text = "".join(
        json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in sidecar_rows
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "qrels_read": False,
        "stage": "C1a_HEAVEN_BATCH",
        "heaven_commit": rev,
        "gpu": str(torch.cuda.get_device_name(0)),
        "runtimes": {"torch": str(torch.__version__), "cuda": str(torch.version.cuda)},
        "rankings_jsonl": rankings_text,
        "sidecar_jsonl": sidecar_text,
        "parity": parity,
        "cli_seconds": float(cli_seconds),
        "capture_seconds": float(capture_seconds),
        "peak_vram_gb": float(torch.cuda.max_memory_allocated() / (1024**3)),
        "container_wall_seconds": float(time.perf_counter() - started),
    }


@app.function(
    image=heaven_image,
    gpu="L4",
    cpu=4,
    memory=32768,
    timeout=1800,
    retries=0,
    max_containers=1,
    volumes=_HEAVEN_VOLUMES,
)
def run_heaven_online_c1b_remote(payload: dict[str, Any]) -> dict[str, Any]:
    """C1b: Time 172 TEST-172 queries individually online on L4 GPU from raw text (warmup=3)."""
    import torch

    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    jev_volume.reload()
    rev = _verify_repo_clean()
    _hydrate_and_pin_hf_repos(hydrate=False, repos=HEAVEN_HF_REPOS)

    cohort_pages: list[dict[str, Any]] = list(payload["pages"])
    query_rows: list[dict[str, str]] = [
        {"id": str(q["id"]), "query": str(q["query"])} for q in payload["queries"]
    ]
    if len(query_rows) != hc.QUERY_COUNT:
        raise ValueError(f"Expected {hc.QUERY_COUNT} queries, got {len(query_rows)}")

    ds_durable = Path(JEV_BENCHMARK_BASE) / "benchmark" / DEFAULT_DATASET_DIR
    runtime_ds = _build_runtime_pages_shadow(
        ds_durable, cohort_pages, runtime_name="c1b_online", copy_pages=False
    )
    aliases = {
        f"{row['document_id']}_{row['page_number']}{suf}": str(row["page_id"])
        for row in cohort_pages
        for suf in ("", ".png", ".jpg", ".jpeg")
    }

    online = _run_heaven_online_eval(
        dataset_dir=runtime_ds,
        query_rows=query_rows,
        page_aliases=aliases,
        k_stage1=200,
        warmup_queries=3,
        batch_size=256,
    )

    ranking_rows: list[dict[str, Any]] = []
    sidecar_rows: list[dict[str, Any]] = []
    for res in online["results"]:
        ranking_rows.append(
            {
                "query_id": res["query_id"],
                "page_ids": res["top20_ids"],
                "latency_ms": float(res["latency_ms"]),
            }
        )
        sidecar_rows.append(
            {
                "query_id": res["query_id"],
                "top20_scores": res["top20_scores"],
                "stage1_top200_page_ids": res["stage1_top200_page_ids"],
                "stage2_top50_page_ids": res["stage2_top50_page_ids"],
                **res["substage_ms"],
            }
        )

    rankings_text = "".join(
        json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in ranking_rows
    )
    sidecar_text = "".join(
        json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in sidecar_rows
    )
    latencies = [row["latency_ms"] for row in ranking_rows]
    return {
        "schema_version": SCHEMA_VERSION,
        "qrels_read": False,
        "stage": "C1b_HEAVEN_ONLINE",
        "heaven_commit": rev,
        "gpu": str(torch.cuda.get_device_name(0)),
        "runtimes": {"torch": str(torch.__version__), "cuda": str(torch.version.cuda)},
        "query_count": len(ranking_rows),
        "rankings_jsonl": rankings_text,
        "sidecar_jsonl": sidecar_text,
        "load_seconds": float(online["load_seconds"]),
        "warmup_seconds": float(online["warmup_seconds"]),
        "mean_ms": float(sum(latencies) / len(latencies)),
        "peak_vram_gb": float(torch.cuda.max_memory_allocated() / (1024**3)),
        "container_wall_seconds": float(time.perf_counter() - started),
    }


# ---------------------------------------------------------------------------
# Local Escrow-Guarded Orchestration & CLI Entrypoint
# ---------------------------------------------------------------------------


_IN_MODAL_ENTRYPOINT: bool = False
_LEDGER_LOCK: threading.Lock = threading.Lock()


def _is_app_running(app_obj: Any) -> bool:
    """Return True when `app_obj` (stub or `synchronicity` Modal wrapper) is already running."""
    if _IN_MODAL_ENTRYPOINT or getattr(app_obj, "_running_app", None) is not None:
        return True
    try:
        attrs = vars(app_obj)
    except TypeError:
        return False
    return any(
        k.startswith("_sync_original") and getattr(v, "_running_app", None) is not None
        for k, v in attrs.items()
    )


def _run_guarded_modal_call(
    *,
    ledger_path: Path,
    job_id: str,
    phase: str,
    timeout_s: int,
    notes: str,
    remote_fn: Any,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Reserve worst-case USD escrow before invoking Modal and always reconcile in `finally`."""
    with _LEDGER_LOCK:
        hc.load_or_init_ledger(ledger_path)
        hc.reserve_job(
            ledger_path,
            job_id=job_id,
            phase=phase,
            timeout_seconds=timeout_s,
            notes=notes,
        )
    local_started = time.perf_counter()
    container_wall_s: float | None = None
    reconciled = False
    try:
        already_running = _is_app_running(app)
        output_ctx = nullcontext() if already_running else modal.enable_output()
        app_ctx = nullcontext() if already_running else app.run()
        with output_ctx, app_ctx:
            result = remote_fn.with_options(timeout=timeout_s).remote(payload)
        local_wall_s = time.perf_counter() - local_started
        container_wall_s = float(result.get("container_wall_seconds", local_wall_s))
        try:
            with _LEDGER_LOCK:
                hc.reconcile_job(
                    ledger_path,
                    job_id=job_id,
                    status="completed",
                    container_wall_seconds=container_wall_s,
                    local_wall_seconds=local_wall_s,
                )
        finally:
            reconciled = True
        return result
    except BaseException as exc:
        if not reconciled:
            with _LEDGER_LOCK:
                hc.reconcile_job(
                    ledger_path,
                    job_id=job_id,
                    status="timeout_or_cancelled",
                    container_wall_seconds=container_wall_s,
                    local_wall_seconds=time.perf_counter() - local_started,
                    error=f"{type(exc).__name__}: {exc}",
                )
        raise


def _resolve_merge_timeout_s(timeout_s: int, merge_timeout_s: int | None) -> int:
    if merge_timeout_s is not None:
        return hc._require_non_bool_int(merge_timeout_s, "merge_timeout_s", minimum=1)
    t_s = hc._require_non_bool_int(timeout_s, "timeout_s", minimum=1)
    return min(t_s, DEFAULT_MERGE_TIMEOUT_S)


def _run_sharded_index_stage(
    *,
    ledger_path: Path,
    out_file: Path,
    pages: list[dict[str, Any]],
    num_shards: int,
    timeout_s: int,
    merge_timeout_s: int | None,
    run_suffix: str,
    phase: str,
    job_prefix: str,
    label: str,
    shard_remote_fn: Any,
    merge_remote_fn: Any,
    merge_notes: str,
    merge_extra_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run index shards in waves of `max_workers=4`, then merge only if all shards succeed."""
    shards_i = hc._require_non_bool_int(num_shards, "num_shards", minimum=1)
    ranges = plan_sharded_ranges(hc.PAGE_COUNT, shards_i)
    effective_merge_timeout = _resolve_merge_timeout_s(timeout_s, merge_timeout_s)

    abort_event = threading.Event()

    def _run_one_shard(idx: int, start: int, stop: int) -> dict[str, Any]:
        if abort_event.is_set():
            raise CancelledError()
        try:
            return _run_guarded_modal_call(
                ledger_path=ledger_path,
                job_id=f"{job_prefix}-shard-{idx}-{run_suffix}",
                phase=phase,
                timeout_s=timeout_s,
                notes=f"{label} shard {idx}/{shards_i} [{start}:{stop})",
                remote_fn=shard_remote_fn,
                payload={
                    "pages": pages,
                    "shard_index": idx,
                    "num_shards": shards_i,
                    "start": start,
                    "stop": stop,
                },
            )
        except BaseException:
            abort_event.set()
            raise

    already_running = _is_app_running(app)
    output_ctx = nullcontext() if already_running else modal.enable_output()
    app_ctx = nullcontext() if already_running else app.run()
    with output_ctx, app_ctx:
        ordered_results: list[dict[str, Any] | None] = [None] * len(ranges)
        first_exc: BaseException | None = None
        with ThreadPoolExecutor(max_workers=min(4, len(ranges))) as pool:
            future_to_idx = {
                pool.submit(_run_one_shard, idx, s, e): idx
                for idx, (s, e) in enumerate(ranges)
            }
            for fut in as_completed(future_to_idx):
                idx = future_to_idx[fut]
                try:
                    ordered_results[idx] = fut.result()
                except BaseException as exc:
                    abort_event.set()
                    if first_exc is None and not isinstance(exc, CancelledError):
                        first_exc = exc
                    for pending in future_to_idx:
                        pending.cancel()
        if first_exc is not None:
            raise first_exc
        if abort_event.is_set():
            raise CancelledError("Sharded stage aborted")

        shard_results = [res for res in ordered_results if res is not None]
        merge_payload: dict[str, Any] = {"pages": pages, "num_shards": shards_i}
        if merge_extra_payload:
            merge_payload.update(merge_extra_payload)
        merge_res = _run_guarded_modal_call(
            ledger_path=ledger_path,
            job_id=f"{job_prefix}-merge-{run_suffix}",
            phase=phase,
            timeout_s=effective_merge_timeout,
            notes=merge_notes,
            remote_fn=merge_remote_fn,
            payload=merge_payload,
        )

    combined = {"qrels_read": False, "shards": shard_results, "merge": merge_res}
    hc._atomic_write_json(out_file, combined)
    return combined


def _load_cohort_and_queries(cache_dir: Path) -> tuple[bytes, dict[str, Any], list[dict[str, str]]]:
    cohort_path = Path(cache_dir) / "cohort.json"
    hq_path = Path(cache_dir) / "heaven-queries.json"
    cohort_bytes = cohort_path.read_bytes()
    if hashlib.sha256(cohort_bytes).hexdigest() != hc.FROZEN_INPUT_SHA256["cohort.json"]:
        raise ValueError(f"cohort.json SHA-256 mismatch at {cohort_path}")
    cohort = json.loads(cohort_bytes.decode("utf-8"))
    hq_rows = json.loads(hq_path.read_bytes().decode("utf-8"))
    if [r["id"] for r in hq_rows] != list(cohort["queries"].keys()) or any(r["doc_ids"] for r in hq_rows):
        raise ValueError("heaven-queries.json does not match cohort.json query order or empty doc_ids")
    return cohort_bytes, cohort, [{"id": r["id"], "query": r["query"]} for r in hq_rows]


def run_heaven_mode(
    *,
    mode: str,
    policy_path: Path,
    ledger_path: Path,
    cache_dir: Path,
    out_path: Path,
    num_shards: int = 2,
    timeout_s: int = 1800,
    merge_timeout_s: int | None = None,
) -> dict[str, Any]:
    """Execute one local->Modal HEAVEN stage with escrow enforcement and durable outputs."""
    policy = json.loads(Path(policy_path).read_bytes().decode("utf-8"))
    if policy.get("qrels_read") is not False:
        raise ValueError("Policy must certify qrels_read == False")
    cohort_bytes, cohort, hq_rows = _load_cohort_and_queries(cache_dir)
    pages = list(cohort["pages"])
    run_suffix = uuid.uuid4().hex[:8]
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)

    if mode == "pilot":
        res = _run_guarded_modal_call(
            ledger_path=ledger_path,
            job_id=f"pilot-heaven-{run_suffix}",
            phase="pilot",
            timeout_s=timeout_s,
            notes="Gate 1 & Gate 2 HEAVEN pilot",
            remote_fn=pilot_heaven_remote,
            payload={
                "pages": pages,
                "pilot_document_ids": list(policy["pilot"]["documents"]["document_ids"]),
                "pilot_queries": list(policy["pilot"]["queries"]),
            },
        )
        hc._atomic_write_json(out_file, res)
        return res

    if mode == "index-b1":
        shards_i = hc._require_non_bool_int(num_shards, "num_shards", minimum=1)
        if shards_i == 1:
            res = _run_guarded_modal_call(
                ledger_path=ledger_path,
                job_id=f"b1-dla-{run_suffix}",
                phase="B1",
                timeout_s=timeout_s,
                notes="Full-corpus DLA on 5,385 pages",
                remote_fn=index_b1_dla_remote,
                payload={"pages": pages, "heaven_queries": hq_rows},
            )
            hc._atomic_write_json(out_file, res)
            return res

        return _run_sharded_index_stage(
            ledger_path=ledger_path,
            out_file=out_file,
            pages=pages,
            num_shards=shards_i,
            timeout_s=timeout_s,
            merge_timeout_s=merge_timeout_s,
            run_suffix=run_suffix,
            phase="B1",
            job_prefix="b1-dla",
            label="DLA",
            shard_remote_fn=index_b1_dla_shard_remote,
            merge_remote_fn=index_b1_dla_merge_remote,
            merge_notes="DLA merge -> layout.json + test.json",
            merge_extra_payload={"heaven_queries": hq_rows},
        )

    if mode == "index-b2":
        res = _run_guarded_modal_call(
            ledger_path=ledger_path,
            job_id=f"b2-assemble-vspage-{run_suffix}",
            phase="B2",
            timeout_s=timeout_s,
            notes="Full-corpus Assemble + vs-page DSE encoding",
            remote_fn=index_b2_assemble_vspage_remote,
            payload={"pages": pages},
        )
        hc._atomic_write_json(out_file, res)
        return res

    if mode == "index-b3":
        return _run_sharded_index_stage(
            ledger_path=ledger_path,
            out_file=out_file,
            pages=pages,
            num_shards=num_shards,
            timeout_s=timeout_s,
            merge_timeout_s=merge_timeout_s,
            run_suffix=run_suffix,
            phase="B3",
            job_prefix="b3-dse",
            label="DSE",
            shard_remote_fn=index_b3_dse_shard_remote,
            merge_remote_fn=index_b3_dse_merge_remote,
            merge_notes="DSE merge + query_embeddings_dse",
        )

    if mode == "index-b4":
        return _run_sharded_index_stage(
            ledger_path=ledger_path,
            out_file=out_file,
            pages=pages,
            num_shards=num_shards,
            timeout_s=timeout_s,
            merge_timeout_s=merge_timeout_s,
            run_suffix=run_suffix,
            phase="B4",
            job_prefix="b4-colqwen",
            label="ColQwen2.5",
            shard_remote_fn=index_b4_colqwen_shard_remote,
            merge_remote_fn=index_b4_colqwen_merge_remote,
            merge_notes="ColQwen2.5 merge + query_embeddings + QueryPreprocessor",
        )

    if mode == "run-c1a":
        res = _run_guarded_modal_call(
            ledger_path=ledger_path,
            job_id=f"c1a-heaven-batch-{run_suffix}",
            phase="C1a",
            timeout_s=timeout_s,
            notes="HEAVEN batch reference via run_external_vidoseek.py + batch sidecar",
            remote_fn=run_heaven_batch_c1a_remote,
            payload={"cohort_json_text": cohort_bytes.decode("utf-8"), "pages": pages},
        )
        _atomic_write_text(cache_root / "heaven-batch-rankings.jsonl", res["rankings_jsonl"])
        _atomic_write_text(cache_root / "heaven-batch-sidecar.jsonl", res["sidecar_jsonl"])
        summary = {k: v for k, v in res.items() if k not in ("rankings_jsonl", "sidecar_jsonl")}
        hc._atomic_write_json(out_file, summary)
        return summary

    if mode == "run-c1b":
        res = _run_guarded_modal_call(
            ledger_path=ledger_path,
            job_id=f"c1b-heaven-online-{run_suffix}",
            phase="C1b",
            timeout_s=timeout_s,
            notes="HEAVEN online L4 per-query timing (172 queries, warmup=3)",
            remote_fn=run_heaven_online_c1b_remote,
            payload={"pages": pages, "queries": hq_rows},
        )
        _atomic_write_text(cache_root / "heaven-online-rankings.jsonl", res["rankings_jsonl"])
        _atomic_write_text(cache_root / "heaven-online-sidecar.jsonl", res["sidecar_jsonl"])
        summary = {k: v for k, v in res.items() if k not in ("rankings_jsonl", "sidecar_jsonl")}
        hc._atomic_write_json(out_file, summary)
        return summary

    raise ValueError(f"Unsupported mode {mode!r}")


@app.local_entrypoint()
def main(
    mode: str,
    policy_path: str,
    ledger_path: str,
    cache_dir: str,
    out_path: str,
    num_shards: int = 2,
    timeout_s: int = 1800,
    merge_timeout_s: int = 0,
) -> None:
    """Modal CLI entrypoint for HEAVEN pilot, B1..B4 indexing, C1a batch, and C1b online."""
    global _IN_MODAL_ENTRYPOINT
    prev_entry = _IN_MODAL_ENTRYPOINT
    _IN_MODAL_ENTRYPOINT = True
    try:
        summary = run_heaven_mode(
            mode=mode,
            policy_path=Path(policy_path),
            ledger_path=Path(ledger_path),
            cache_dir=Path(cache_dir),
            out_path=Path(out_path),
            num_shards=num_shards,
            timeout_s=timeout_s,
            merge_timeout_s=merge_timeout_s if merge_timeout_s > 0 else None,
        )
    finally:
        _IN_MODAL_ENTRYPOINT = prev_entry
    print(
        json.dumps(
            {
                "status": "ok",
                "mode": mode,
                "qrels_read": summary.get("qrels_read", False),
                "out_path": out_path,
            },
            indent=2,
            sort_keys=True,
        )
    )
