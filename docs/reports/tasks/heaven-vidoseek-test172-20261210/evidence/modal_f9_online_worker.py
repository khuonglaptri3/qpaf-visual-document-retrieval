"""Escrow-guarded Modal L4 worker for live online F9 (QPAF-SA) & static-qwen4b (pilot + C2)."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Sequence
import uuid

_HERE: Path = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import modal  # noqa: E402

import heaven_common as hc  # noqa: E402


SCHEMA_VERSION: str = "1.0"
M26_VOLUME_NAME: str = "qpaf-m26-full-ocr"
M28_VOLUME_NAME: str = "qpaf-m28-score-cache"
JEV_VOLUME_NAME: str = "jev-khuong"

M26_OCR_OUTPUT_DIR: str = "/m26/runs/RUN-QPAF-M2_6-FULL-OCR-001-20261019T135838Z-A01/output"
M28_CACHE_DIR: str = "/m28/runs/RUN-QPAF-M2_8-CACHE-001-20261020T144311Z-A01"
JEV_HF_HOME: str = "/jev/.huggingface"
JEV_HF_HUB: str = "/jev/.huggingface/hub"

BGE_MODEL_ID: str = "BAAI/bge-m3"
COL_BASE_ID: str = "vidore/colqwen2.5-base"
COL_ADAPTER_ID: str = "vidore/colqwen2.5-v0.2"
QWEN_MODEL_ID: str = "Qwen/Qwen3-Reranker-4B"

BGE_REV: str = hc.PINNED_HF_REVISIONS[BGE_MODEL_ID]
COL_BASE_REV: str = hc.PINNED_HF_REVISIONS[COL_BASE_ID]
COL_ADAPTER_REV: str = hc.PINNED_HF_REVISIONS[COL_ADAPTER_ID]
QWEN_REV: str = hc.PINNED_HF_REVISIONS[QWEN_MODEL_ID]

BM25_K1: float = 1.5
BM25_B: float = 0.75
DENSE_SHARD_SIZE: int = 128
VISUAL_SHARD_SIZE: int = 64
TOP_K: int = 20
CHANNEL_DEPTH: int = 200
RRF_K: int = 60
QUERY_LENGTH_CAP: int = 64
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

PRECISION_MODES: tuple[str, ...] = ("colqwen_bf16_bge_fp32", "colqwen_fp32_bge_bf16")
DEFAULT_PRECISION_MODE: str = "colqwen_bf16_bge_fp32"


def _find_repo_root(start: Path) -> Path:
    """Locate repository root containing `requirements/m22-modal.lock` and `src/qpaf`."""
    for candidate in (start, *start.parents):
        if (candidate / "requirements" / "m22-modal.lock").is_file() and (
            candidate / "src" / "qpaf"
        ).is_dir():
            return candidate
    raise FileNotFoundError(f"Could not locate repo root from {start}")


def _build_f9_image() -> modal.Image:
    if not modal.is_local():
        return modal.Image.debian_slim(python_version="3.11")

    root = _find_repo_root(_HERE)
    return (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install_from_requirements(str(root / "requirements" / "m22-modal.lock"))
        .pip_install("pyarrow==20.0.0", "pandas==2.2.3")
        .env(
            {
                "PYTHONPATH": "/root/src:/root",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "HF_HUB_DISABLE_TELEMETRY": "1",
                "HF_HOME": JEV_HF_HOME,
                "HF_HUB_CACHE": JEV_HF_HUB,
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
            }
        )
        .add_local_dir(
            str(root / "src" / "qpaf"),
            remote_path="/root/src/qpaf",
            ignore=["**/__pycache__", "**/*.pyc"],
        )
        .add_local_file(
            str(_HERE / "heaven_common.py"),
            remote_path="/root/heaven_common.py",
        )
    )


app = modal.App("heaven-vidoseek-test172-f9-online")
f9_image = _build_f9_image()
m26_volume = modal.Volume.from_name(M26_VOLUME_NAME)
m28_volume = modal.Volume.from_name(M28_VOLUME_NAME)
jev_volume = modal.Volume.from_name(JEV_VOLUME_NAME)

_F9_READONLY_VOLUMES = {
    "/m26": m26_volume.with_mount_options(read_only=True),
    "/m28": m28_volume.with_mount_options(read_only=True),
    "/jev": jev_volume.with_mount_options(read_only=True),
}


def _atomic_write_text(path: Path, text: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_bytes(text.encode("utf-8"))
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_pilot_reference_scores(
    ref_payload: Any,
    pilot_qids: Sequence[str],
    *,
    valid_page_ids: set[str] | None = None,
) -> dict[str, dict[str, tuple[float, float, float]]]:
    """Validate and unpack SHA-verified 10-query M2.8 pilot reference JSON using pure stdlib."""
    if not isinstance(ref_payload, dict):
        raise ValueError("pilot_reference_scores must be a JSON object")
    if ref_payload.get("qrels_read") is True:
        raise ValueError("pilot_reference_scores must certify qrels_read == False")
    expected_sha = hc.FROZEN_INPUT_SHA256["raw_scores.parquet"]
    actual_sha = ref_payload.get("raw_scores_sha256")
    if not isinstance(actual_sha, str) or actual_sha.strip().lower() != expected_sha:
        raise ValueError(
            f"pilot_reference_scores raw_scores_sha256 mismatch: expected {expected_sha}, got {actual_sha!r}"
        )

    expected_qids = [hc._require_nonempty_str(q, f"pilot_qids[{idx}]") for idx, q in enumerate(pilot_qids)]
    payload_qids = ref_payload.get("pilot_qids")
    if not isinstance(payload_qids, list) or [str(q) for q in payload_qids] != expected_qids:
        raise ValueError("pilot_reference_scores pilot_qids does not match expected pilot queries")

    rows_by_qid = ref_payload.get("rows_by_qid")
    if not isinstance(rows_by_qid, dict) or set(rows_by_qid.keys()) != set(expected_qids):
        raise ValueError("pilot_reference_scores rows_by_qid keys do not match expected pilot queries")

    ref_by_q: dict[str, dict[str, tuple[float, float, float]]] = {}
    for qid in expected_qids:
        raw_rows = rows_by_qid[qid]
        if not isinstance(raw_rows, list) or not raw_rows:
            raise ValueError(f"pilot_reference_scores missing rows for query {qid!r}")
        q_map: dict[str, tuple[float, float, float]] = {}
        for idx, row in enumerate(raw_rows):
            if not isinstance(row, (list, tuple)) or len(row) != 4:
                raise ValueError(
                    f"pilot_reference_scores[{qid}][{idx}] must be [page_id, bm25, dense, visual]"
                )
            pid = hc._require_nonempty_str(row[0], f"pilot_reference_scores[{qid}][{idx}][0]")
            if valid_page_ids is not None and pid not in valid_page_ids:
                raise ValueError(f"pilot_reference_scores[{qid}] references unknown page_id {pid!r}")
            if pid in q_map:
                raise ValueError(f"pilot_reference_scores[{qid}] contains duplicate page_id {pid!r}")
            q_map[pid] = (
                hc._require_finite_real(row[1], f"pilot_reference_scores[{qid}][{idx}][1]"),
                hc._require_finite_real(row[2], f"pilot_reference_scores[{qid}][{idx}][2]"),
                hc._require_finite_real(row[3], f"pilot_reference_scores[{qid}][{idx}][3]"),
            )
        ref_by_q[qid] = q_map
    return ref_by_q


# ---------------------------------------------------------------------------
# Container-side BM25, M2.8 index loading, and online F9/static inference
# ---------------------------------------------------------------------------


class _BM25Index:
    """Exact repo BM25 scorer (`k1=1.5`, `b=0.75`, lowercase `\\w+` tokens)."""

    def __init__(self, texts: Sequence[str], *, k1: float = BM25_K1, b: float = BM25_B) -> None:
        from collections import Counter, defaultdict
        import numpy as np

        counts = [Counter(re.findall(r"\w+", str(doc).lower())) for doc in texts]
        sizes = np.array([sum(doc.values()) for doc in counts], dtype=np.float64)
        self.size = len(sizes)
        self.weights: dict[str, tuple[Any, Any]] = {}
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for pos, doc in enumerate(counts):
            for term, count in doc.items():
                postings[term].append((pos, count))
        if self.size == 0 or sizes.mean() == 0:
            return
        mean_len = float(sizes.mean())
        normalizer = k1 * (1.0 - b + b * sizes / mean_len)
        for term, values in postings.items():
            idx, tf = np.asarray(values, dtype=np.float64).T
            idx_int = idx.astype(np.intp)
            idf = np.log1p((self.size - len(idx_int) + 0.5) / (len(idx_int) + 0.5))
            self.weights[term] = (idx_int, idf * tf * (k1 + 1.0) / (tf + normalizer[idx_int]))

    def search(self, query: str) -> Any:
        import numpy as np

        scores = np.zeros(self.size, dtype=np.float64)
        for term in re.findall(r"\w+", str(query).lower()):
            if term in self.weights:
                idx, vals = self.weights[term]
                scores[idx] += vals
        return scores


def _enforce_hf_offline_env() -> None:
    os.environ["HF_HOME"] = JEV_HF_HOME
    os.environ["HF_HUB_CACHE"] = JEV_HF_HUB
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"


def _load_m26_and_m28_cpu_artifacts(expected_page_ids: Sequence[str]) -> dict[str, Any]:
    """Load verified M2.6 OCR texts (5,385 sorted page_ids) and M2.8 dense/visual CPU artifacts."""
    import numpy as np
    import torch
    from qpaf.m28.expansion import document_ids

    resolved_path = Path(M26_OCR_OUTPUT_DIR) / "resolved_pages.json"
    if _sha256_file(resolved_path) != hc.FROZEN_INPUT_SHA256["resolved_pages.json"]:
        raise RuntimeError(f"resolved_pages.json SHA-256 mismatch at {resolved_path}")
    raw_pages = json.loads(resolved_path.read_bytes().decode("utf-8"))
    pages = sorted(raw_pages, key=lambda r: str(r["page_id"]))
    page_ids = [str(r["page_id"]) for r in pages]
    if len(page_ids) != hc.PAGE_COUNT or page_ids != sorted(expected_page_ids):
        raise RuntimeError(f"M2.6 resolved_pages order/count mismatch ({len(page_ids)})")

    documents = document_ids(page_ids)
    texts = [str(r["text"]) for r in pages]
    bm25 = _BM25Index(texts)

    dense_chunks: list[Any] = []
    for start in range(0, len(page_ids), DENSE_SHARD_SIZE):
        npy_path = Path(M28_CACHE_DIR) / "dense" / f"page_embeddings-{start:08d}.npy"
        if not npy_path.is_file():
            raise FileNotFoundError(f"Missing M2.8 dense shard: {npy_path}")
        arr = np.load(npy_path, allow_pickle=False)
        dense_chunks.append(arr)
    dense_mat = np.concatenate(dense_chunks, axis=0)
    if dense_mat.shape != (hc.PAGE_COUNT, 1024) or not np.isfinite(dense_mat).all():
        raise RuntimeError(f"Invalid M2.8 dense page_embeddings shape={dense_mat.shape}")

    visual_vectors: list[Any] = []
    for start in range(0, len(page_ids), VISUAL_SHARD_SIZE):
        pt_path = Path(M28_CACHE_DIR) / "visual" / "embeddings" / f"pages-{start:08d}.pt"
        if not pt_path.is_file():
            raise FileNotFoundError(f"Missing M2.8 visual shard: {pt_path}")
        shard_vecs = torch.load(pt_path, map_location="cpu", weights_only=True)
        for vec in shard_vecs:
            if vec.ndim != 2 or not torch.isfinite(vec).all():
                raise RuntimeError(f"Invalid visual embedding tensor in {pt_path}")
            # Strip explicit left/right zero-padding vectors so masked MaxSim matches unpadded reference.
            visual_vectors.append(vec[vec.abs().sum(-1) > 0].contiguous())
    if len(visual_vectors) != hc.PAGE_COUNT:
        raise RuntimeError(f"M2.8 visual vectors count {len(visual_vectors)} != {hc.PAGE_COUNT}")

    return {
        "page_ids": page_ids,
        "page_id_to_idx": {pid: i for i, pid in enumerate(page_ids)},
        "documents": documents,
        "texts": texts,
        "bm25": bm25,
        "dense_cpu": dense_mat,
        "visual_cpu": visual_vectors,
    }


def _mount_cuda_indices(cpu_data: dict[str, Any], *, visual_dtype: Any) -> tuple[Any, Any, Any]:
    import torch

    dense_gpu = torch.from_numpy(cpu_data["dense_cpu"]).to(device="cuda", dtype=torch.float32)
    vis_list = cpu_data["visual_cpu"]
    lengths = torch.tensor([len(v) for v in vis_list], device="cuda")
    visual_gpu = torch.nn.utils.rnn.pad_sequence(vis_list, batch_first=True).to(
        device="cuda", dtype=visual_dtype
    )
    valid_tokens = torch.arange(visual_gpu.shape[1], device="cuda")[None, :] < lengths[:, None]
    return dense_gpu, visual_gpu, valid_tokens


def _load_models_and_gate(
    *,
    precision_mode: str,
    static_anchor: Sequence[float],
    sa_state_dict: dict[str, Any],
) -> dict[str, Any]:
    """Load BGE-M3, ColQwen2.5, Qwen3-Reranker-4B, and LabGate cleanly offline on CUDA."""
    # Enforce HF offline environment variables BEFORE importing any HuggingFace libraries,
    # because huggingface_hub.constants.HF_HUB_OFFLINE binds at import time.
    _enforce_hf_offline_env()

    import numpy as np
    import torch
    from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from sentence_transformers import SentenceTransformer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from qpaf.lab.model import LabGate

    if precision_mode not in PRECISION_MODES:
        raise ValueError(f"Unsupported precision_mode {precision_mode!r}")

    if precision_mode == "colqwen_bf16_bge_fp32":
        col_dtype, bge_dtype = torch.bfloat16, torch.float32
    else:
        col_dtype, bge_dtype = torch.float32, torch.bfloat16

    if PROMPT_SHA256 != hc.QWEN_PROMPT_SHA256:
        raise RuntimeError(f"Prompt SHA mismatch: {PROMPT_SHA256} != {hc.QWEN_PROMPT_SHA256}")

    bge_dir = snapshot_download(BGE_MODEL_ID, revision=BGE_REV, cache_dir=JEV_HF_HUB, local_files_only=True)
    dense_model = SentenceTransformer(
        bge_dir,
        device="cuda",
        local_files_only=True,
        trust_remote_code=False,
        model_kwargs={"torch_dtype": bge_dtype},
    )
    dense_model.max_seq_length = 8192
    dense_model.eval()
    dense_model.requires_grad_(False)

    col_base_dir = snapshot_download(
        COL_BASE_ID, revision=COL_BASE_REV, cache_dir=JEV_HF_HUB, local_files_only=True
    )
    col_adapter_dir = snapshot_download(
        COL_ADAPTER_ID, revision=COL_ADAPTER_REV, cache_dir=JEV_HF_HUB, local_files_only=True
    )
    visual_processor = ColQwen2_5_Processor.from_pretrained(
        col_adapter_dir, local_files_only=True, use_fast=False
    )
    visual_processor.query_prefix = "Query: "
    visual_processor.image_processor.max_pixels = 200704
    visual_processor.image_processor.min_pixels = 3136
    visual_processor.image_processor.size.update(longest_edge=200704, shortest_edge=3136)

    col_base = ColQwen2_5.from_pretrained(
        col_base_dir,
        torch_dtype=col_dtype,
        attn_implementation="sdpa",
        local_files_only=True,
        device_map={"": "cuda"},
    )
    visual_model = PeftModel.from_pretrained(
        col_base, col_adapter_dir, local_files_only=True, is_trainable=False
    ).eval()
    visual_model.requires_grad_(False)

    qwen_dir = snapshot_download(
        QWEN_MODEL_ID, revision=QWEN_REV, cache_dir=JEV_HF_HUB, local_files_only=True
    )
    qwen_tokenizer = AutoTokenizer.from_pretrained(
        qwen_dir, padding_side="left", local_files_only=True
    )
    qwen_model = AutoModelForCausalLM.from_pretrained(
        qwen_dir,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
        device_map={"": "cuda"},
    ).eval()
    prefix_ids = qwen_tokenizer.encode(QWEN_SYSTEM_PROMPT, add_special_tokens=False)
    suffix_ids = qwen_tokenizer.encode(QWEN_SUFFIX, add_special_tokens=False)
    yes_id, no_id = (qwen_tokenizer.convert_tokens_to_ids(t) for t in ("yes", "no"))
    lm_weights = qwen_model.lm_head.weight[[yes_id, no_id]].detach()
    max_body_tokens = QWEN_MAX_LENGTH - len(prefix_ids) - len(suffix_ids)

    sa_gate = LabGate(
        [float(x) for x in static_anchor], "page", 13, hidden=0, calibrator=None, epsilon=1e-6
    ).eval()
    sa_gate.load_state_dict({k: torch.tensor(v, dtype=torch.float64) for k, v in sa_state_dict.items()})

    return {
        "col_dtype": col_dtype,
        "bge_dtype": bge_dtype,
        "dense_model": dense_model,
        "visual_processor": visual_processor,
        "visual_model": visual_model,
        "qwen_tokenizer": qwen_tokenizer,
        "qwen_model": qwen_model,
        "prefix_ids": prefix_ids,
        "suffix_ids": suffix_ids,
        "lm_weights": lm_weights,
        "max_body_tokens": max_body_tokens,
        "sa_gate": sa_gate,
        "static_anchor_arr": np.asarray([float(x) for x in static_anchor], dtype=np.float64),
    }


def _score_channels_single_query(
    query_text: str,
    *,
    bm25: _BM25Index,
    dense_model: Any,
    dense_gpu: Any,
    visual_processor: Any,
    visual_model: Any,
    visual_gpu: Any,
    valid_tokens: Any,
    n_pages: int,
) -> tuple[Any, Any, Any]:
    import numpy as np
    import torch

    with torch.inference_mode():
        lexical = bm25.search(query_text).astype(np.float64)
        q_dense = dense_model.encode(
            [query_text],
            normalize_embeddings=True,
            convert_to_tensor=True,
            show_progress_bar=False,
        )[0].float()
        dense_scores = (dense_gpu @ q_dense).cpu().numpy().astype(np.float64)

        q_inputs = visual_processor.process_queries([query_text]).to("cuda")
        q_vis = visual_model(**q_inputs)[0].to(visual_gpu.dtype)
        vis_chunks = []
        for start_p in range(0, n_pages, 128):
            frag = visual_gpu[start_p : start_p + 128]
            sim = frag @ q_vis.T
            sim.masked_fill_(~valid_tokens[start_p : start_p + 128, :, None], -torch.inf)
            vis_chunks.append(sim.amax(1).float().sum(1))
        visual_scores = torch.cat(vis_chunks).cpu().numpy().astype(np.float64)

    return lexical, dense_scores, visual_scores


def _score_qwen_top20(
    query_text: str,
    candidate_corpus_indices: Sequence[int],
    texts: Sequence[str],
    models: dict[str, Any],
) -> list[float]:
    import math
    import torch

    tok = models["qwen_tokenizer"]
    qwen = models["qwen_model"]
    prefix_ids = models["prefix_ids"]
    suffix_ids = models["suffix_ids"]
    lm_weights = models["lm_weights"]
    max_body = models["max_body_tokens"]

    logits_out: list[float] = []
    with torch.inference_mode():
        for start in range(0, len(candidate_corpus_indices), QWEN_BATCH_SIZE):
            batch_idx = candidate_corpus_indices[start : start + QWEN_BATCH_SIZE]
            prompts = [
                f"<Instruct>: {QWEN_INSTRUCTION}\n<Query>: {query_text}\n<Document>: {texts[idx]}"
                for idx in batch_idx
            ]
            enc = tok(
                prompts,
                truncation=True,
                max_length=max_body,
                add_special_tokens=False,
            )["input_ids"]
            features = tok.pad(
                {"input_ids": [prefix_ids + seq + suffix_ids for seq in enc]},
                padding=True,
                return_tensors="pt",
            ).to("cuda")
            hidden = qwen.model(**features, use_cache=False).last_hidden_state[:, -1, :]
            yn = torch.nn.functional.linear(hidden, lm_weights).float()
            for val in (yn[:, 0] - yn[:, 1]).cpu().tolist():
                fval = float(val)
                if not math.isfinite(fval):
                    raise RuntimeError(f"Non-finite Qwen3 logit: {fval!r}")
                logits_out.append(fval)
    return logits_out


def _rerank_and_select_top20(
    *,
    query_text: str,
    base_scores: Any,
    cand_pids: Sequence[str],
    cand_corpus_idx: Sequence[int],
    lam: float,
    texts: Sequence[str],
    models: dict[str, Any],
) -> dict[str, Any]:
    """Select Stage-1 top-20, rerank with Qwen3-4B, fuse scores, and break ties deterministically."""
    import numpy as np

    from qpaf.lab.rerank import fuse_scores

    k_eff = min(TOP_K, len(cand_pids))
    stage1_top_pos = sorted(
        range(len(cand_pids)),
        key=lambda i: (-float(base_scores[i]), cand_pids[i].encode("utf-8")),
    )[:k_eff]
    stage1_top20_ids = [cand_pids[i] for i in stage1_top_pos]
    stage1_top20_scores = [float(base_scores[i]) for i in stage1_top_pos]
    stage1_top_corpus_idx = [cand_corpus_idx[i] for i in stage1_top_pos]

    qwen_logits = _score_qwen_top20(query_text, stage1_top_corpus_idx, texts, models)
    rerank_map = dict(zip(stage1_top_pos, qwen_logits, strict=True))
    fused_scores = np.asarray(fuse_scores(base_scores, rerank_map, lam, k=k_eff), dtype=np.float64)
    final_pos = sorted(
        range(len(cand_pids)),
        key=lambda i: (-float(fused_scores[i]), cand_pids[i].encode("utf-8")),
    )[:k_eff]
    return {
        "ranked_top20": [cand_pids[i] for i in final_pos],
        "final_top20_scores": {cand_pids[i]: float(fused_scores[i]) for i in final_pos},
        "stage1_top20_ids": stage1_top20_ids,
        "stage1_top20_scores": stage1_top20_scores,
        "qwen_top20_logits": qwen_logits,
    }


def _run_independent_arm_query(
    *,
    query_text: str,
    arm: str,
    lam: float,
    cpu_data: dict[str, Any],
    dense_gpu: Any,
    visual_gpu: Any,
    valid_tokens: Any,
    models: dict[str, Any],
) -> dict[str, Any]:
    """Run one complete arm (`f9_live` or `static_qwen4b_live`) from raw text to top-20 cleanly."""
    import numpy as np
    import torch

    from qpaf.lab.rerank import minmax
    from qpaf.m12.features import build_features

    page_ids = cpu_data["page_ids"]
    documents = cpu_data["documents"]
    texts = cpu_data["texts"]
    n_pages = len(page_ids)

    torch.cuda.synchronize()
    t_total0 = time.perf_counter()

    t0 = time.perf_counter()
    lexical, dense_s, visual_s = _score_channels_single_query(
        query_text,
        bm25=cpu_data["bm25"],
        dense_model=models["dense_model"],
        dense_gpu=dense_gpu,
        visual_processor=models["visual_processor"],
        visual_model=models["visual_model"],
        visual_gpu=visual_gpu,
        valid_tokens=valid_tokens,
        n_pages=n_pages,
    )
    torch.cuda.synchronize()
    stage1_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    expanded = hc.expand_candidates_single_query(
        lexical, dense_s, visual_s, page_ids, documents, top_k=CHANNEL_DEPTH, rrf_k=RRF_K
    )
    cand_corpus_idx = expanded["indices"]
    cand_pids = expanded["page_ids"]
    raw_mat = expanded["raw_matrix"]
    expansion_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    if arm == "f9_live":
        feat_batch = build_features(
            torch.as_tensor(raw_mat[None], dtype=torch.float64),
            [query_text],
            [cand_pids],
            query_length_cap=QUERY_LENGTH_CAP,
        )
        with torch.no_grad():
            base_scores = (
                models["sa_gate"](feat_batch.values, feat_batch.scores, feat_batch.mask)[0][0]
                .cpu()
                .numpy()
                .astype(np.float64)
            )
    elif arm == "static_qwen4b_live":
        base_scores = np.asarray(minmax(raw_mat), dtype=np.float64) @ models["static_anchor_arr"]
    else:
        raise ValueError(f"Unsupported arm: {arm!r}")
    gate_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    reranked = _rerank_and_select_top20(
        query_text=query_text,
        base_scores=base_scores,
        cand_pids=cand_pids,
        cand_corpus_idx=cand_corpus_idx,
        lam=lam,
        texts=texts,
        models=models,
    )
    torch.cuda.synchronize()
    qwen_ms = (time.perf_counter() - t0) * 1000.0

    torch.cuda.synchronize()
    total_ms = (time.perf_counter() - t_total0) * 1000.0

    cand_sha = hashlib.sha256(
        json.dumps(cand_pids, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()

    return {
        "ranked_top20": reranked["ranked_top20"],
        "latency_ms": float(total_ms),
        "raw_channels": (lexical, dense_s, visual_s),
        "sidecar": {
            "candidate_pool_page_ids": cand_pids,
            "candidate_count": len(cand_pids),
            "candidate_ids_sha256": cand_sha,
            "stage1_top20_ids": reranked["stage1_top20_ids"],
            "stage1_top20_scores": reranked["stage1_top20_scores"],
            "qwen_top20_logits": reranked["qwen_top20_logits"],
            "final_top20_scores": reranked["final_top20_scores"],
            "stage1_ms": float(stage1_ms),
            "expansion_ms": float(expansion_ms),
            "gate_ms": float(gate_ms),
            "qwen_ms": float(qwen_ms),
        },
    }


# ---------------------------------------------------------------------------
# Modal L4 Remote Functions (every @app.function sets gpu="L4" & retries=0)
# ---------------------------------------------------------------------------


@app.function(
    image=f9_image,
    gpu="L4",
    cpu=4,
    memory=32768,
    timeout=1800,
    retries=0,
    max_containers=1,
    volumes=_F9_READONLY_VOLUMES,
)
def pilot_f9_online_remote(payload: dict[str, Any]) -> dict[str, Any]:
    """Gate 3: Run 10-query online F9 + static pilot vs local M2.8 reference JSON with automatic precision probe."""
    import numpy as np
    import torch

    from qpaf.lab.rerank import minmax
    from qpaf.m12.features import build_features

    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    expected_page_ids = list(payload["expected_page_ids"])
    pilot_queries: list[dict[str, str]] = [
        {"query_id": str(q["query_id"]), "query": str(q["query"])} for q in payload["pilot_queries"]
    ]
    static_anchor = list(payload["static_anchor"])
    sa_state = dict(payload["sa_state_dict"])
    f9_lam = float(payload["f9_lambda"])
    static_lam = float(payload["static_lambda"])
    pilot_qids = [q["query_id"] for q in pilot_queries]

    ref_by_q = _parse_pilot_reference_scores(
        payload.get("pilot_reference_scores"),
        pilot_qids,
        valid_page_ids=set(expected_page_ids),
    )

    t_cpu0 = time.perf_counter()
    cpu_data = _load_m26_and_m28_cpu_artifacts(expected_page_ids)
    cpu_load_seconds = time.perf_counter() - t_cpu0
    pid_to_idx = cpu_data["page_id_to_idx"]

    def _run_mode(precision_mode: str) -> dict[str, Any]:
        torch.cuda.empty_cache()
        gc.collect()
        torch.cuda.reset_peak_memory_stats()

        vis_dtype = torch.bfloat16 if precision_mode == "colqwen_bf16_bge_fp32" else torch.float32
        t_load0 = time.perf_counter()
        dense_gpu, visual_gpu, valid_tokens = _mount_cuda_indices(cpu_data, visual_dtype=vis_dtype)
        models = _load_models_and_gate(
            precision_mode=precision_mode, static_anchor=static_anchor, sa_state_dict=sa_state
        )
        torch.cuda.synchronize()
        load_seconds = cpu_load_seconds + (time.perf_counter() - t_load0)

        # Warmup 2 pilot queries (excluded from timing).
        for w_q in pilot_queries[:2]:
            _run_independent_arm_query(
                query_text=w_q["query"],
                arm="f9_live",
                lam=f9_lam,
                cpu_data=cpu_data,
                dense_gpu=dense_gpu,
                visual_gpu=visual_gpu,
                valid_tokens=valid_tokens,
                models=models,
            )
            _run_independent_arm_query(
                query_text=w_q["query"],
                arm="static_qwen4b_live",
                lam=static_lam,
                cpu_data=cpu_data,
                dense_gpu=dense_gpu,
                visual_gpu=visual_gpu,
                valid_tokens=valid_tokens,
                models=models,
            )

        bm25_max_diff = 0.0
        dense_max_diff = 0.0
        visual_max_diff = 0.0
        jacc_min = 1.0
        st_ov_min = 1.0
        qp_ov_min = 1.0
        f9_latencies: list[float] = []
        st_latencies: list[float] = []
        per_query: list[dict[str, Any]] = []

        for q_row in pilot_queries:
            qid = q_row["query_id"]
            qtext = q_row["query"]

            res_f9 = _run_independent_arm_query(
                query_text=qtext,
                arm="f9_live",
                lam=f9_lam,
                cpu_data=cpu_data,
                dense_gpu=dense_gpu,
                visual_gpu=visual_gpu,
                valid_tokens=valid_tokens,
                models=models,
            )
            res_st = _run_independent_arm_query(
                query_text=qtext,
                arm="static_qwen4b_live",
                lam=static_lam,
                cpu_data=cpu_data,
                dense_gpu=dense_gpu,
                visual_gpu=visual_gpu,
                valid_tokens=valid_tokens,
                models=models,
            )
            f9_latencies.append(res_f9["latency_ms"])
            st_latencies.append(res_st["latency_ms"])

            lex, den, vis = res_f9["raw_channels"]
            ref_map = ref_by_q[qid]
            ref_pids = sorted(ref_map, key=lambda p: p.encode("utf-8"))
            for rpid in ref_pids:
                pidx = pid_to_idx[rpid]
                rb, rd, rv = ref_map[rpid]
                bm25_max_diff = max(bm25_max_diff, abs(float(lex[pidx]) - rb))
                dense_max_diff = max(dense_max_diff, abs(float(den[pidx]) - rd))
                visual_max_diff = max(visual_max_diff, abs(float(vis[pidx]) - rv))

            live_pool = set(res_f9["sidecar"]["candidate_pool_page_ids"])
            ref_pool = set(ref_pids)
            jacc = len(live_pool & ref_pool) / float(len(live_pool | ref_pool))
            jacc_min = min(jacc_min, jacc)

            # Compare end-to-end top-20 for static (lam=0.8) and f9 (lam=0.9) against M2.8 raw_scores.
            ref_raw_mat = np.asarray([ref_map[p] for p in ref_pids], dtype=np.float64)
            ref_corpus_idx = [pid_to_idx[p] for p in ref_pids]
            k_ref = min(TOP_K, len(ref_pids))

            ref_st_base = np.asarray(minmax(ref_raw_mat), dtype=np.float64) @ models["static_anchor_arr"]
            ref_st_top20 = set(
                _rerank_and_select_top20(
                    query_text=qtext,
                    base_scores=ref_st_base,
                    cand_pids=ref_pids,
                    cand_corpus_idx=ref_corpus_idx,
                    lam=static_lam,
                    texts=cpu_data["texts"],
                    models=models,
                )["ranked_top20"]
            )

            feat_ref = build_features(
                torch.as_tensor(ref_raw_mat[None], dtype=torch.float64),
                [qtext],
                [ref_pids],
                query_length_cap=QUERY_LENGTH_CAP,
            )
            with torch.no_grad():
                ref_f9_base = (
                    models["sa_gate"](feat_ref.values, feat_ref.scores, feat_ref.mask)[0][0]
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )
            ref_f9_top20 = set(
                _rerank_and_select_top20(
                    query_text=qtext,
                    base_scores=ref_f9_base,
                    cand_pids=ref_pids,
                    cand_corpus_idx=ref_corpus_idx,
                    lam=f9_lam,
                    texts=cpu_data["texts"],
                    models=models,
                )["ranked_top20"]
            )

            st_ov = len(set(res_st["ranked_top20"]) & ref_st_top20) / float(k_ref)
            qp_ov = len(set(res_f9["ranked_top20"]) & ref_f9_top20) / float(k_ref)
            st_ov_min = min(st_ov_min, st_ov)
            qp_ov_min = min(qp_ov_min, qp_ov)
            per_query.append(
                {
                    "query_id": qid,
                    "candidate_jaccard": float(jacc),
                    "static_top20_overlap": float(st_ov),
                    "qpaf_top20_overlap": float(qp_ov),
                    "f9_ms": float(res_f9["latency_ms"]),
                    "static_ms": float(res_st["latency_ms"]),
                }
            )

        peak_vram = torch.cuda.max_memory_allocated() / (1024**3)
        del dense_gpu, visual_gpu, valid_tokens, models
        gc.collect()
        torch.cuda.empty_cache()

        f9_mean_ms = sum(f9_latencies) / len(f9_latencies)
        st_mean_ms = sum(st_latencies) / len(st_latencies)
        both_ms = f9_mean_ms + st_mean_ms
        passed = (
            bm25_max_diff <= 1e-12
            and dense_max_diff <= 1e-4
            and jacc_min >= 0.98
            and st_ov_min >= 0.95
            and qp_ov_min >= 0.95
            and peak_vram < 21.0
        )
        return {
            "precision_mode": precision_mode,
            "locked_colqwen_precision": "bfloat16" if precision_mode == "colqwen_bf16_bge_fp32" else "float32",
            "passed": bool(passed),
            "bm25_max_abs_diff": float(bm25_max_diff),
            "dense_max_abs_diff": float(dense_max_diff),
            "visual_max_abs_diff": float(visual_max_diff),
            "candidate_jaccard_min": float(jacc_min),
            "static_top20_overlap_min": float(st_ov_min),
            "qpaf_top20_overlap_min": float(qp_ov_min),
            "peak_vram_gb": float(peak_vram),
            "online_load_seconds": float(load_seconds),
            "f9_ms_per_query": float(f9_mean_ms),
            "static_ms_per_query": float(st_mean_ms),
            "online_both_arms_ms_per_query": float(both_ms),
            "per_query": per_query,
        }

    primary = _run_mode("colqwen_bf16_bge_fp32")
    selected = primary
    fallback: dict[str, Any] | None = None
    needs_fallback = (
        primary["candidate_jaccard_min"] < 0.98
        or primary["static_top20_overlap_min"] < 0.95
        or primary["qpaf_top20_overlap_min"] < 0.95
    )
    if needs_fallback:
        fallback = _run_mode("colqwen_fp32_bge_bf16")
        if fallback["passed"] or not primary["passed"]:
            selected = fallback

    return {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
        "qrels_read": False,
        "gpu": str(torch.cuda.get_device_name(0)),
        "runtimes": {"torch": str(torch.__version__), "cuda": str(torch.version.cuda)},
        "precision_locked": selected["precision_mode"],
        "locked_colqwen_precision": selected["locked_colqwen_precision"],
        "fallback_probed": fallback is not None,
        "primary_probe": primary,
        "fallback_probe": fallback,
        "bm25_max_abs_diff": selected["bm25_max_abs_diff"],
        "dense_max_abs_diff": selected["dense_max_abs_diff"],
        "visual_max_abs_diff": selected["visual_max_abs_diff"],
        "candidate_jaccard_min": selected["candidate_jaccard_min"],
        "static_top20_overlap_min": selected["static_top20_overlap_min"],
        "qpaf_top20_overlap_min": selected["qpaf_top20_overlap_min"],
        "peak_vram_gb": selected["peak_vram_gb"],
        "online_load_seconds": selected["online_load_seconds"],
        "f9_ms_per_query": selected["f9_ms_per_query"],
        "static_ms_per_query": selected["static_ms_per_query"],
        "online_both_arms_ms_per_query": selected["online_both_arms_ms_per_query"],
        "pilot_metrics": {
            "f9_static_both_arms_ms_per_query": selected["online_both_arms_ms_per_query"],
            "online_load_seconds": selected["online_load_seconds"],
        },
        "pilot_reference_source": "local_json_payload",
        "pilot_reference_row_count": sum(len(v) for v in ref_by_q.values()),
        "container_wall_seconds": float(time.perf_counter() - started),
    }


@app.function(
    image=f9_image,
    gpu="L4",
    cpu=4,
    memory=32768,
    timeout=2400,
    retries=0,
    max_containers=1,
    volumes=_F9_READONLY_VOLUMES,
)
def run_f9_static_online_c2_remote(payload: dict[str, Any]) -> dict[str, Any]:
    """C2: Single-container L4 AB/BA (86/86) live run of `f9_live` & `static_qwen4b_live` (warmup=3)."""
    import torch

    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    precision_mode = str(payload.get("precision_mode", DEFAULT_PRECISION_MODE))
    if precision_mode not in PRECISION_MODES:
        raise ValueError(f"Unsupported precision_mode {precision_mode!r}")

    expected_page_ids = list(payload["expected_page_ids"])
    queries: list[dict[str, str]] = [
        {"query_id": str(q["query_id"]), "query": str(q["query"])} for q in payload["queries"]
    ]
    abba_schedule: list[list[str]] = [list(pair) for pair in payload["abba_schedule"]]
    if len(queries) != hc.QUERY_COUNT or len(abba_schedule) != hc.QUERY_COUNT:
        raise ValueError("C2 requires exactly 172 queries and 172 AB/BA schedule entries")
    balance = hc.verify_abba_balance(abba_schedule)
    if not balance["balanced"]:
        raise ValueError(f"Unbalanced AB/BA schedule passed to C2: {balance}")

    static_anchor = list(payload["static_anchor"])
    sa_state = dict(payload["sa_state_dict"])
    f9_lam = float(payload["f9_lambda"])
    static_lam = float(payload["static_lambda"])

    t_off0 = time.perf_counter()
    t_cpu0 = time.perf_counter()
    cpu_data = _load_m26_and_m28_cpu_artifacts(expected_page_ids)
    cpu_load_seconds = time.perf_counter() - t_cpu0
    vis_dtype = torch.bfloat16 if precision_mode == "colqwen_bf16_bge_fp32" else torch.float32
    dense_gpu, visual_gpu, valid_tokens = _mount_cuda_indices(cpu_data, visual_dtype=vis_dtype)
    models = _load_models_and_gate(
        precision_mode=precision_mode, static_anchor=static_anchor, sa_state_dict=sa_state
    )
    torch.cuda.synchronize()
    offline_load_seconds = time.perf_counter() - t_off0

    # 3 full warmup queries across both independent arms (excluded from output & timing).
    t_warm0 = time.perf_counter()
    for q_row in queries[:3]:
        for arm_name, lam_val in (("f9_live", f9_lam), ("static_qwen4b_live", static_lam)):
            _run_independent_arm_query(
                query_text=q_row["query"],
                arm=arm_name,
                lam=lam_val,
                cpu_data=cpu_data,
                dense_gpu=dense_gpu,
                visual_gpu=visual_gpu,
                valid_tokens=valid_tokens,
                models=models,
            )
    torch.cuda.synchronize()
    warmup_seconds = time.perf_counter() - t_warm0

    f9_rank_rows: list[dict[str, Any]] = []
    f9_side_rows: list[dict[str, Any]] = []
    st_rank_rows: list[dict[str, Any]] = []
    st_side_rows: list[dict[str, Any]] = []

    lam_by_arm = {"f9_live": f9_lam, "static_qwen4b_live": static_lam}
    for q_row, arm_order in zip(queries, abba_schedule, strict=True):
        qid = q_row["query_id"]
        qtext = q_row["query"]
        per_arm: dict[str, dict[str, Any]] = {}
        for arm_name in arm_order:
            per_arm[arm_name] = _run_independent_arm_query(
                query_text=qtext,
                arm=arm_name,
                lam=lam_by_arm[arm_name],
                cpu_data=cpu_data,
                dense_gpu=dense_gpu,
                visual_gpu=visual_gpu,
                valid_tokens=valid_tokens,
                models=models,
            )

        res_f9 = per_arm["f9_live"]
        f9_rank_rows.append(
            {"query_id": qid, "page_ids": res_f9["ranked_top20"], "latency_ms": res_f9["latency_ms"]}
        )
        f9_side_rows.append({"query_id": qid, **res_f9["sidecar"], "arm_order": arm_order})

        res_st = per_arm["static_qwen4b_live"]
        st_rank_rows.append(
            {"query_id": qid, "page_ids": res_st["ranked_top20"], "latency_ms": res_st["latency_ms"]}
        )
        st_side_rows.append({"query_id": qid, **res_st["sidecar"], "arm_order": arm_order})

    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
    del dense_gpu, visual_gpu, valid_tokens, models
    gc.collect()
    torch.cuda.empty_cache()

    def _to_jsonl(rows: Sequence[dict[str, Any]]) -> str:
        return "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows)

    f9_lats = [row["latency_ms"] for row in f9_rank_rows]
    st_lats = [row["latency_ms"] for row in st_rank_rows]
    return {
        "schema_version": SCHEMA_VERSION,
        "qrels_read": False,
        "stage": "C2_F9_STATIC_ONLINE",
        "gpu": str(torch.cuda.get_device_name(0)),
        "runtimes": {"torch": str(torch.__version__), "cuda": str(torch.version.cuda)},
        "precision_locked": precision_mode,
        "query_count": len(queries),
        "abba_balance": balance,
        "offline_load_seconds": float(offline_load_seconds),
        "warmup_seconds": float(warmup_seconds),
        "peak_vram_gb": float(peak_vram_gb),
        "f9_mean_ms": float(sum(f9_lats) / len(f9_lats)),
        "static_mean_ms": float(sum(st_lats) / len(st_lats)),
        "f9_live_rankings_jsonl": _to_jsonl(f9_rank_rows),
        "f9_live_sidecar_jsonl": _to_jsonl(f9_side_rows),
        "static_qwen4b_live_rankings_jsonl": _to_jsonl(st_rank_rows),
        "static_qwen4b_live_sidecar_jsonl": _to_jsonl(st_side_rows),
        "container_wall_seconds": float(time.perf_counter() - started),
    }


# ---------------------------------------------------------------------------
# Local Escrow-Guarded Orchestration & CLI Entrypoint
# ---------------------------------------------------------------------------


_IN_MODAL_ENTRYPOINT: bool = False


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
            hc.reconcile_job(
                ledger_path,
                job_id=job_id,
                status="timeout_or_cancelled",
                container_wall_seconds=container_wall_s,
                local_wall_seconds=time.perf_counter() - local_started,
                error=f"{type(exc).__name__}: {exc}",
            )
        raise


def _default_frozen_policy_path() -> Path:
    root = _find_repo_root(_HERE)
    return (
        root
        / "docs"
        / "reports"
        / "tasks"
        / "qpaf-controlled-ablation-20261209"
        / "evidence"
        / "frozen-policy.json"
    )


def run_f9_mode(
    *,
    mode: str,
    policy_path: Path,
    ledger_path: Path,
    cache_dir: Path,
    out_path: Path,
    pilot_report_path: Path | None = None,
    frozen_policy_path: Path | None = None,
    pilot_ref_path: Path | None = None,
    timeout_s: int = 1800,
) -> dict[str, Any]:
    """Execute one local->Modal F9/static stage (`pilot` or `run-c2`) under escrow."""
    policy = json.loads(Path(policy_path).read_bytes().decode("utf-8"))
    if policy.get("qrels_read") is not False:
        raise ValueError("benchmark-policy.json must certify qrels_read == False")

    cohort_path = Path(cache_dir) / "cohort.json"
    cohort_bytes = cohort_path.read_bytes()
    if hashlib.sha256(cohort_bytes).hexdigest() != hc.FROZEN_INPUT_SHA256["cohort.json"]:
        raise ValueError(f"cohort.json SHA-256 mismatch at {cohort_path}")
    cohort = json.loads(cohort_bytes.decode("utf-8"))
    expected_page_ids = sorted(str(row["page_id"]) for row in cohort["pages"])
    query_rows = [{"query_id": qid, "query": text} for qid, text in cohort["queries"].items()]

    fpol_path = frozen_policy_path if frozen_policy_path is not None else _default_frozen_policy_path()
    fpol = json.loads(Path(fpol_path).read_bytes().decode("utf-8"))
    sa_state_dict = fpol["transfer"]["state_dicts"]["qpaf_sa"]

    run_suffix = uuid.uuid4().hex[:8]
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)

    if mode == "pilot":
        ref_path = pilot_ref_path if pilot_ref_path is not None else cache_root / "pilot-f9-ref10.json"
        if not ref_path.is_file():
            raise FileNotFoundError(
                f"Missing local 10-query M2.8 pilot reference JSON at {ref_path}; "
                "run `heaven_eval.py extract-pilot-ref` first."
            )
        pilot_ref = json.loads(ref_path.read_bytes().decode("utf-8"))
        pilot_queries = list(policy["pilot"]["queries"])
        pilot_qids = [str(q["query_id"]) for q in pilot_queries]
        _parse_pilot_reference_scores(
            pilot_ref,
            pilot_qids,
            valid_page_ids=set(expected_page_ids),
        )
        res = _run_guarded_modal_call(
            ledger_path=ledger_path,
            job_id=f"pilot-f9-{run_suffix}",
            phase="pilot",
            timeout_s=timeout_s,
            notes="Gate 3 online F9 + static pilot vs raw_scores.parquet",
            remote_fn=pilot_f9_online_remote,
            payload={
                "expected_page_ids": expected_page_ids,
                "pilot_queries": pilot_queries,
                "pilot_reference_scores": pilot_ref,
                "static_anchor": list(policy["static_anchor"]),
                "f9_lambda": float(policy["f9_lambda"]),
                "static_lambda": float(policy["static_lambda"]),
                "sa_state_dict": sa_state_dict,
            },
        )
        hc._atomic_write_json(out_file, res)
        return res

    if mode == "run-c2":
        if pilot_report_path is None:
            raise ValueError("run-c2 requires --pilot-report-path to read locked precision")
        pilot_report = json.loads(Path(pilot_report_path).read_bytes().decode("utf-8"))
        if pilot_report.get("overall_status") != "READY" or pilot_report.get("overall_passed") is not True:
            raise ValueError(
                f"Refusing C2 run because pilot-report.json is not READY: {pilot_report.get('overall_status')!r}"
            )
        locked_col_prec = pilot_report.get("gates", {}).get("3_f9_pilot", {}).get(
            "locked_colqwen_precision", "bfloat16"
        )
        precision_mode = (
            "colqwen_fp32_bge_bf16" if locked_col_prec == "float32" else "colqwen_bf16_bge_fp32"
        )

        res = _run_guarded_modal_call(
            ledger_path=ledger_path,
            job_id=f"c2-f9-static-{run_suffix}",
            phase="C2",
            timeout_s=timeout_s,
            notes=f"C2 live AB/BA 86/86 F9 vs static ({precision_mode})",
            remote_fn=run_f9_static_online_c2_remote,
            payload={
                "precision_mode": precision_mode,
                "expected_page_ids": expected_page_ids,
                "queries": query_rows,
                "abba_schedule": list(policy["abba_schedule"]),
                "static_anchor": list(policy["static_anchor"]),
                "f9_lambda": float(policy["f9_lambda"]),
                "static_lambda": float(policy["static_lambda"]),
                "sa_state_dict": sa_state_dict,
            },
        )
        _atomic_write_text(cache_root / "f9-live-rankings.jsonl", res["f9_live_rankings_jsonl"])
        _atomic_write_text(cache_root / "f9-live-sidecar.jsonl", res["f9_live_sidecar_jsonl"])
        _atomic_write_text(
            cache_root / "static-qwen4b-live-rankings.jsonl",
            res["static_qwen4b_live_rankings_jsonl"],
        )
        _atomic_write_text(
            cache_root / "static-qwen4b-live-sidecar.jsonl",
            res["static_qwen4b_live_sidecar_jsonl"],
        )
        summary = {
            k: v
            for k, v in res.items()
            if not k.endswith("_jsonl")
        }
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
    pilot_report_path: str = "",
    frozen_policy_path: str = "",
    pilot_ref_path: str = "",
    timeout_s: int = 1800,
) -> None:
    """Modal CLI entrypoint for F9/static online pilot and C2 AB/BA experiment."""
    global _IN_MODAL_ENTRYPOINT
    prev_entry = _IN_MODAL_ENTRYPOINT
    _IN_MODAL_ENTRYPOINT = True
    try:
        summary = run_f9_mode(
            mode=mode,
            policy_path=Path(policy_path),
            ledger_path=Path(ledger_path),
            cache_dir=Path(cache_dir),
            out_path=Path(out_path),
            pilot_report_path=Path(pilot_report_path) if pilot_report_path else None,
            frozen_policy_path=Path(frozen_policy_path) if frozen_policy_path else None,
            pilot_ref_path=Path(pilot_ref_path) if pilot_ref_path else None,
            timeout_s=timeout_s,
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
