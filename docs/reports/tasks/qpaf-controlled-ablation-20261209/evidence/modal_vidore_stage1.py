"""Label-free Modal L4 Stage-1 retrieval and gate scoring worker for ViDoRe V3 domains."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import os
import re
import sys
import tempfile
import time
import uuid
from numbers import Real
from pathlib import Path
from typing import Any

import modal

CACHE = "/jev/.huggingface/hub"
VOLUME_NAME = "jev-khuong"
VOLUME_OUT_ROOT = "/jev/controlled-ablation-20261209"
BGE, BGE_REV = "BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181"
VIS, VIS_REV = "vidore/colqwen2.5-v0.2", "dcbe8d9cede518bce830488364ba0e40c873645b"
BASE, BASE_REV = "vidore/colqwen2.5-base", "92908120384b7a2110c5beda3ab29cbdb2c08e49"
QWEN, QWEN_REV = "Qwen/Qwen3-Reranker-4B", "22e683669bc0f0bd69640a1354a6d0aebcfeede5"
QWEN_MAX_LENGTH = 1024
QWEN_PROMPT_TEMPLATE = (
    '<|im_start|>system\nJudge whether the Document meets the requirements based on '
    'the Query and the Instruct provided. Note that the answer can only be "yes" or '
    '"no".<|im_end|>\n<|im_start|>user\n'
    "<Instruct>: Given a question, retrieve the document page that contains the answer\n"
    "<Query>: {query}\n<Document>: {document}"
    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
)
QWEN_PROMPT_SHA256 = hashlib.sha256(QWEN_PROMPT_TEMPLATE.encode("utf-8")).hexdigest()
CHANNEL_DEPTH = 200
TOP_K = 20
QUERY_LENGTH_CAP = 64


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
        .add_local_file(
            str(HERE / "ablation_math.py"),
            remote_path="/root/ablation_math.py",
        )
    )
else:
    image = modal.Image.debian_slim(python_version="3.11")

app = modal.App("qpaf-ablation-vidore-stage1-20261209")
weights = modal.Volume.from_name(VOLUME_NAME)


def domain_slug(domain: str) -> str:
    """Convert Hugging Face dataset ID into a safe single directory name."""
    slug = domain.strip().rstrip("/").split("/")[-1]
    if not slug or ".." in slug:
        raise ValueError(f"Invalid domain identifier: {domain!r}")
    return slug


def merge_stage1_check(
    manifest: dict[str, Any],
    expected_pages: int,
    expected_queries: int,
) -> None:
    """Validate Stage-1 manifest counts and finite GPU timing before downstream sealing."""
    if not isinstance(manifest, dict):
        raise ValueError(f"Stage-1 manifest must be a dict, got {type(manifest).__name__}")
    if isinstance(expected_pages, bool) or expected_pages < 1:
        raise ValueError(f"expected_pages must be a positive integer, got {expected_pages!r}")
    if isinstance(expected_queries, bool) or expected_queries < 1:
        raise ValueError(f"expected_queries must be a positive integer, got {expected_queries!r}")

    page_count = manifest.get("page_count")
    query_count = manifest.get("query_count")
    if isinstance(page_count, bool) or page_count != expected_pages:
        raise ValueError(f"Stage-1 page_count {page_count!r} != expected {expected_pages}")
    if isinstance(query_count, bool) or query_count != expected_queries:
        raise ValueError(f"Stage-1 query_count {query_count!r} != expected {expected_queries}")

    if "query_ids" in manifest:
        qids = manifest["query_ids"]
        if len(qids) != expected_queries or len(set(qids)) != expected_queries:
            raise ValueError("Stage-1 manifest query_ids has missing or duplicate IDs")
    if "page_to_doc" in manifest and len(manifest["page_to_doc"]) != expected_pages:
        raise ValueError("Stage-1 manifest page_to_doc length does not match expected_pages")
    if "gpu_seconds" in manifest:
        gpu_s = manifest["gpu_seconds"]
        if (
            not isinstance(gpu_s, Real)
            or isinstance(gpu_s, bool)
            or not math.isfinite(float(gpu_s))
            or float(gpu_s) < 0.0
        ):
            raise ValueError(f"Invalid Stage-1 gpu_seconds: {gpu_s!r}")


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


def _fetch_corpus_parquet_files(domain: str, revision: str, target_dir: Path) -> list[Path]:
    """Fetch ALL corpus parquet shards dynamically from HF API (strictly never `qrels`)."""
    import requests

    tree_url = f"https://huggingface.co/api/datasets/{domain}/tree/{revision}/corpus"
    resp = requests.get(tree_url, timeout=(20, 60))
    resp.raise_for_status()
    entries = resp.json()
    shard_paths = sorted(
        item["path"]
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
        if "qrel" in rel_path.lower():
            raise ValueError(f"Refusing to fetch label-bearing path: {rel_path}")
        url = f"https://huggingface.co/datasets/{domain}/resolve/{revision}/{rel_path}"
        dest = target_dir / Path(rel_path).name
        with requests.get(url, timeout=(20, 120), stream=True) as stream:
            stream.raise_for_status()
            with dest.open("wb") as handle:
                for chunk in stream.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        handle.write(chunk)
        local_files.append(dest)
    return local_files


def _load_corpus_metadata(
    shard_paths: list[Path],
) -> tuple[list[str], dict[str, str], list[str]]:
    """Read `corpus_id`, `doc_id`, and `markdown` sorted by UTF-8 `corpus_id` ascending."""
    import pyarrow.parquet as pq

    rows: list[tuple[str, str, str]] = []
    for shard in shard_paths:
        pf = pq.ParquetFile(shard)
        for batch in pf.iter_batches(batch_size=128, columns=["corpus_id", "doc_id", "markdown"]):
            for row in batch.to_pylist():
                pid = str(row["corpus_id"])
                doc_id = str(row["doc_id"])
                if not pid.strip() or not doc_id.strip():
                    raise ValueError(f"Empty corpus_id or doc_id in {shard.name}")
                rows.append((pid, doc_id, row["markdown"] or ""))

    rows.sort(key=lambda item: item[0].encode("utf-8"))
    page_ids = [item[0] for item in rows]
    if not page_ids or len(set(page_ids)) != len(page_ids):
        raise ValueError("Corpus has empty or duplicate corpus_id values")
    page_to_doc = {item[0]: item[1] for item in rows}
    markdown = [item[2] for item in rows]
    return page_ids, page_to_doc, markdown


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
            for batch in pf.iter_batches(batch_size=16, columns=["corpus_id", "image"]):
                for row in batch.to_pylist():
                    pid = str(row["corpus_id"])
                    if pid not in wanted_ids:
                        continue
                    with Image.open(io.BytesIO(row["image"]["bytes"])) as raw:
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


def _load_transfer_gates(policy: dict[str, Any]) -> tuple[Any, Any, Any]:
    """Instantiate transfer static anchor, QPAF-SA (`LabGate`), and QPAF-v1 (`FusionGate`)."""
    import numpy as np
    import torch
    from qpaf.lab.model import LabGate
    from qpaf.m12.model import FusionGate

    transfer = policy["transfer"]
    anchor_list = [float(x) for x in transfer["anchor"]]
    anchor_arr = np.asarray(anchor_list, dtype=np.float64)

    sa_state = transfer["state_dicts"]["qpaf_sa"]
    sa_gate = LabGate(anchor_list, "page", 13, hidden=0, calibrator=None, epsilon=1e-6).eval()
    sa_gate.load_state_dict(
        {k: torch.tensor(v, dtype=torch.float64) for k, v in sa_state.items()}
    )

    v1_state = transfer["state_dicts"]["qpaf_v1"]
    v1_gate = FusionGate(granularity="page", kind="linear", hidden_dim=16, temperature=1.0).double().eval()
    v1_gate.load_state_dict(
        {k: torch.tensor(v, dtype=torch.float64) for k, v in v1_state.items()}
    )
    return anchor_arr, sa_gate, v1_gate


def _atomic_volume_write_bytes(dest: Path, raw: bytes) -> None:
    """Write bytes atomically on the mounted Modal Volume."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f"{dest.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, dest)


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
    domain: str,
    revision: str,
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
        page_ids, _, _ = _load_corpus_metadata(shard_paths)
        shard_page_ids = page_ids[shard_index::num_shards]

        visual_processor, visual = _load_colqwen_model()
        vectors_by_pid = _encode_visual_subset(
            shard_paths, set(shard_page_ids), visual_processor, visual, batch_size=4
        )
        torch.cuda.synchronize()
        gpu_seconds = time.perf_counter() - started
        gpu_name = str(torch.cuda.get_device_name())

    slug = domain_slug(domain)
    out_path = Path(VOLUME_OUT_ROOT) / slug / f"visual-shard-{shard_index:02d}.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_pt = out_path.with_name(f"{out_path.name}.{uuid.uuid4().hex}.tmp")
    torch.save(
        {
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

    summary = {
        "schema_version": "1.0",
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
    return json.dumps(summary, sort_keys=True, allow_nan=False).encode("utf-8")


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
def run_domain_stage1(
    domain: str,
    revision: str,
    policy_bytes: bytes,
    query_rows: list[list[str]],
    visual_shards: int = 1,
) -> bytes:
    """Run label-free 3-channel Stage-1 retrieval + transfer gates; persist cache to Volume."""
    import gc
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    from ablation_math import minmax, ordered_positions, top_k_pages, union_shortlists
    from qpaf.m12.features import build_features

    if visual_shards < 1:
        raise ValueError(f"visual_shards must be >= 1, got {visual_shards}")
    if not query_rows:
        raise ValueError("query_rows must be non-empty")

    q_pairs = [(str(row[0]), str(row[1])) for row in query_rows]
    qids = [q for q, _ in q_pairs]
    if len(set(qids)) != len(qids) or any(not q.strip() or not txt.strip() for q, txt in q_pairs):
        raise ValueError("query_rows must have unique non-empty IDs and non-empty query strings")

    policy = json.loads(policy_bytes.decode("utf-8"))
    anchor_arr, sa_gate, v1_gate = _load_transfer_gates(policy)

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    gpu_name = str(torch.cuda.get_device_name())
    timings: dict[str, float] = {}
    gpu_started = time.perf_counter()

    with tempfile.TemporaryDirectory() as tmpdir:
        t0 = time.perf_counter()
        shard_paths = _fetch_corpus_parquet_files(domain, revision, Path(tmpdir))
        page_ids, page_to_doc, markdown = _load_corpus_metadata(shard_paths)
        bm25 = BM25Index(markdown)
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
                markdown,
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
            slug = domain_slug(domain)
            vol_dir = Path(VOLUME_OUT_ROOT) / slug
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
                    print(f"Visual query scoring {q_idx}/{len(q_pairs)}", flush=True)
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

            # Stage-1 top-200 union + gate evaluation.
            t_gate = time.perf_counter()
            gate_scores: dict[str, dict[str, dict[str, float]]] = {
                "static": {},
                "qpaf_sa": {},
                "qpaf_v1": {},
            }
            candidates_cache: dict[str, dict[str, Any]] = {}
            page_ids_by_query: dict[str, list[str]] = {}
            union_pair_set: set[tuple[str, str]] = set()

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
                    top_indices.update(int(i) for i in order[:CHANNEL_DEPTH])
                subset = sorted(top_indices)
                subset_ids = [page_ids[i] for i in subset]
                subset_raw = full_raw[subset]

                static_arr = minmax(subset_raw) @ anchor_arr
                feat_batch = build_features(
                    torch.as_tensor(subset_raw[None], dtype=torch.float64),
                    [qtext],
                    [subset_ids],
                    query_length_cap=QUERY_LENGTH_CAP,
                )
                sa_arr = (
                    sa_gate(feat_batch.values, feat_batch.scores, feat_batch.mask)[0][0]
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )
                v1_arr = v1_gate(feat_batch).scores[0].cpu().numpy().astype(np.float64)

                arm_arrays = {
                    "static": static_arr,
                    "qpaf_sa": sa_arr,
                    "qpaf_v1": v1_arr,
                }
                shortlists_q: dict[str, list[str]] = {}
                for arm, arr in arm_arrays.items():
                    gate_scores[arm][qid] = {
                        pid: float(val) for pid, val in zip(subset_ids, arr.tolist(), strict=True)
                    }
                    shortlists_q[arm] = top_k_pages(subset_ids, arr, k=TOP_K)

                for pid in union_shortlists(shortlists_q):
                    union_pair_set.add((qid, pid))

                page_ids_by_query[qid] = subset_ids
                candidates_cache[qid] = {
                    "page_ids": subset_ids,
                    "raw_scores": subset_raw.tolist(),
                }

            timings["stage1_gates"] = time.perf_counter() - t_gate

    torch.cuda.synchronize()
    gpu_seconds = time.perf_counter() - gpu_started

    union_pairs = sorted(union_pair_set, key=lambda p: (p[0].encode("utf-8"), p[1].encode("utf-8")))
    markdown_by_pid = dict(zip(page_ids, markdown, strict=True))
    union_page_ids = sorted({pid for _, pid in union_pairs}, key=lambda p: p.encode("utf-8"))

    stage1_cache_path = vol_dir / "stage1_cache.json.gz"
    union_pairs_path = vol_dir / "union_pairs.json.gz"

    stage1_cache_payload = {
        "schema_version": "1.0",
        "dataset": domain,
        "revision": revision,
        "channel_depth": CHANNEL_DEPTH,
        "top_k": TOP_K,
        "page_count": len(page_ids),
        "doc_count": len(set(page_to_doc.values())),
        "query_count": len(q_pairs),
        "page_to_doc": page_to_doc,
        "markdown": markdown_by_pid,
        "queries": dict(q_pairs),
        "candidates": candidates_cache,
        "gate_scores": gate_scores,
        "union_pairs": [[q, p] for q, p in union_pairs],
    }
    union_pairs_payload = {
        "schema_version": "1.0",
        "dataset": domain,
        "revision": revision,
        "meta": {
            "model": QWEN,
            "revision": QWEN_REV,
            "prompt_sha256": QWEN_PROMPT_SHA256,
            "max_length": QWEN_MAX_LENGTH,
        },
        "queries": dict(q_pairs),
        "pages": {pid: markdown_by_pid[pid] for pid in union_page_ids},
        "pairs": [[q, p] for q, p in union_pairs],
    }

    _atomic_volume_write_bytes(
        stage1_cache_path,
        gzip.compress(json.dumps(stage1_cache_payload, allow_nan=False).encode("utf-8")),
    )
    _atomic_volume_write_bytes(
        union_pairs_path,
        gzip.compress(json.dumps(union_pairs_payload, allow_nan=False).encode("utf-8")),
    )
    weights.commit()

    manifest = {
        "domain": domain,
        "revision": revision,
        "domain_slug": slug,
        "page_count": len(page_ids),
        "doc_count": len(set(page_to_doc.values())),
        "query_count": len(q_pairs),
        "union_pair_count": len(union_pairs),
        "visual_shards": int(visual_shards),
        "channel_depth": CHANNEL_DEPTH,
        "top_k": TOP_K,
        "stage1_cache_path": str(stage1_cache_path),
        "union_pairs_path": str(union_pairs_path),
        "gpu_seconds": float(gpu_seconds),
        "gpu": gpu_name,
        "torch": str(torch.__version__),
        "timings_seconds": timings,
    }
    result = {
        "schema_version": "1.0",
        "manifest": manifest,
        "dataset_pack": {
            "dataset": domain,
            "revision": revision,
            "top_k": TOP_K,
            "query_ids": qids,
            "page_ids_by_query": page_ids_by_query,
        },
        "gate_scores": gate_scores,
        "page_to_doc": page_to_doc,
        "union_pairs": [[q, p] for q, p in union_pairs],
        "gpu_seconds": float(gpu_seconds),
    }
    return json.dumps(result, allow_nan=False).encode("utf-8")


def _write_json_atomic(path: Path, payload: Any) -> None:
    """Atomically write UTF-8 JSON locally."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{uuid.uuid4().hex}.tmp")
    raw = (
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    tmp.write_bytes(raw)
    os.replace(tmp, target)


def _normalize_query_rows(raw_queries: Any) -> list[list[str]]:
    """Normalize query_pack['queries'] (dict, list of pairs, or list of dicts) into sorted [qid, text]."""
    if isinstance(raw_queries, dict):
        rows = [[str(q), str(t)] for q, t in raw_queries.items()]
    elif isinstance(raw_queries, list):
        rows = []
        for entry in raw_queries:
            if isinstance(entry, dict):
                qid = entry.get("query_id", entry.get("uid"))
                qtext = entry.get("query", entry.get("text"))
                if qid is None or qtext is None:
                    raise ValueError(f"Query dict missing query_id/query keys: {entry!r}")
                rows.append([str(qid), str(qtext)])
            elif isinstance(entry, (list, tuple)) and len(entry) == 2:
                rows.append([str(entry[0]), str(entry[1])])
            else:
                raise ValueError(f"Unsupported query entry format: {entry!r}")
    else:
        raise ValueError(f"Unsupported queries container type: {type(raw_queries).__name__}")
    rows.sort(key=lambda item: item[0].encode("utf-8"))
    qids = [r[0] for r in rows]
    if not rows or len(set(qids)) != len(qids) or any(not q.strip() or not t.strip() for q, t in rows):
        raise ValueError("Queries must be non-empty with unique non-empty IDs and query strings")
    return rows


@app.local_entrypoint()
def main(
    domain: str,
    revision: str,
    policy: str,
    query_pack: str,
    out_summary: str,
    out_cache_dir: str,
    ledger: str,
    visual_shards: int = 1,
    projected_usd: float = 0.45,
) -> None:
    """Check budget, run label-free ViDoRe Stage-1 on L4, save local artifacts, record spend."""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    from budget_guard import L4_USD_PER_SECOND, check_can_spend, record_spend

    if visual_shards < 1:
        raise ValueError(f"visual_shards must be >= 1, got {visual_shards}")

    ledger_path = Path(ledger)
    check_can_spend(ledger_path, projected_usd)

    policy_bytes = Path(policy).read_bytes()
    pack_data = json.loads(Path(query_pack).read_bytes().decode("utf-8"))
    if "dataset" in pack_data and pack_data["dataset"] != domain:
        raise ValueError(f"Query pack dataset {pack_data['dataset']!r} != {domain!r}")
    if "revision" in pack_data and pack_data["revision"] != revision:
        raise ValueError(f"Query pack revision {pack_data['revision']!r} != {revision!r}")

    query_rows = _normalize_query_rows(pack_data["queries"])

    out_summary_path = Path(out_summary)
    out_cache = Path(out_cache_dir)
    calls_path = out_summary_path.with_suffix(".calls.json")
    calls_path.parent.mkdir(parents=True, exist_ok=True)

    visual_summaries: list[dict[str, Any]] = []
    total_gpu_seconds = 0.0

    with calls_path.open("a", encoding="utf-8") as journal:
        if visual_shards > 1:
            vis_calls = []
            for idx in range(visual_shards):
                call = encode_visual_shard.spawn(domain, revision, idx, visual_shards)
                vis_calls.append(call)
                journal.write(
                    json.dumps(
                        {
                            "step": "encode_visual_shard",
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
                shard_summary = json.loads(call.get(timeout=1800).decode("utf-8"))
                visual_summaries.append(shard_summary)
                total_gpu_seconds += float(shard_summary["gpu_seconds"])

        stage1_call = run_domain_stage1.spawn(
            domain, revision, policy_bytes, query_rows, visual_shards
        )
        journal.write(
            json.dumps(
                {
                    "step": "run_domain_stage1",
                    "domain": domain,
                    "visual_shards": visual_shards,
                    "app_id": getattr(app, "app_id", None),
                    "function_call_id": stage1_call.object_id,
                }
            )
            + "\n"
        )
        journal.flush()

    result = json.loads(stage1_call.get(timeout=1800).decode("utf-8"))
    manifest = result["manifest"]
    merge_stage1_check(
        {**manifest, "query_ids": result["dataset_pack"]["query_ids"], "page_to_doc": result["page_to_doc"]},
        expected_pages=int(manifest["page_count"]),
        expected_queries=len(query_rows),
    )
    total_gpu_seconds += float(result["gpu_seconds"])

    out_cache.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(out_cache / "dataset_pack.json", result["dataset_pack"])
    _write_json_atomic(out_cache / "gate_scores.json", result["gate_scores"])
    _write_json_atomic(out_cache / "page_to_doc.json", result["page_to_doc"])
    _write_json_atomic(
        out_cache / "union_pairs.json",
        {
            "dataset": domain,
            "revision": revision,
            "pairs": result["union_pairs"],
            "volume_pairs_path": manifest["union_pairs_path"],
        },
    )

    summary_out = {
        "schema_version": "1.0",
        "manifest": manifest,
        "visual_shards": visual_summaries,
        "total_gpu_seconds": float(total_gpu_seconds),
        "estimated_cost_usd": float(total_gpu_seconds * L4_USD_PER_SECOND),
        "qrels_read": False,
    }
    _write_json_atomic(out_summary_path, summary_out)

    record_spend(
        ledger_path,
        step_id=f"vidore-stage1:{domain_slug(domain)}",
        gpu_seconds=total_gpu_seconds,
        metadata={
            "domain": domain,
            "revision": revision,
            "visual_shards": visual_shards,
            "page_count": manifest["page_count"],
            "query_count": manifest["query_count"],
            "union_pair_count": manifest["union_pair_count"],
            "app_id": getattr(app, "app_id", None),
        },
    )
    print(json.dumps(summary_out, indent=2, sort_keys=True))
