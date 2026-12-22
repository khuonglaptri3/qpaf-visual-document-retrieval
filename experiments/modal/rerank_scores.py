# Consolidated from origin/demo/pdf-evidence-bge:docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/modal_qwen_score.py
"""Label-free sharded Modal L4 Qwen3-Reranker-4B worker with durable Volume persistence."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import sys
import time
import uuid
from numbers import Real
from pathlib import Path
from typing import Any

import modal

QWEN, QWEN_REV = "Qwen/Qwen3-Reranker-4B", "22e683669bc0f0bd69640a1354a6d0aebcfeede5"
CACHE = "/jev/.huggingface/hub"
VOLUME_NAME = "jev-khuong"
VOLUME_OUT_ROOT = "/jev/controlled-ablation-20261209"
MAX_LENGTH = 1024
BATCH_SIZE = 4

QWEN_INSTRUCTION = "Given a question, retrieve the document page that contains the answer"
QWEN_SYSTEM_PROMPT = (
    '<|im_start|>system\nJudge whether the Document meets the requirements based on '
    'the Query and the Instruct provided. Note that the answer can only be "yes" or '
    '"no".<|im_end|>\n<|im_start|>user\n'
)
QWEN_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
QWEN_PROMPT_TEMPLATE = (
    f"{QWEN_SYSTEM_PROMPT}<Instruct>: {QWEN_INSTRUCTION}\n"
    "<Query>: {query}\n<Document>: {document}"
    f"{QWEN_SUFFIX}"
)
PROMPT_SHA256 = hashlib.sha256(QWEN_PROMPT_TEMPLATE.encode("utf-8")).hexdigest()


def _find_repo_root(start: Path) -> Path:
    """Locate repository root containing `requirements/m22-modal.lock`."""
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
        .env(
            {
                "PYTHONPATH": "/root",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
            }
        )
        .add_local_file(
            str(HERE / "ablation_math.py"),
            remote_path="/root/ablation_math.py",
        )
    )
else:
    image = modal.Image.debian_slim(python_version="3.11")

app = modal.App("qpaf-ablation-qwen-score-20261209")
weights = modal.Volume.from_name(VOLUME_NAME)


def _validate_finite_score(value: Any, label: str) -> float:
    """Validate that a score is a finite real number (excluding bool)."""
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(f"{label} must be a real number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return out


def merge_qwen_shards(
    shards: list[dict[str, Any]],
    expected_pairs: list[list[str]],
) -> dict[str, Any]:
    """Merge Qwen shard outputs validating exact coverage, uniqueness, and finiteness."""
    expected_list = [(str(pair[0]), str(pair[1])) for pair in expected_pairs]
    expected_set = set(expected_list)
    if len(expected_set) != len(expected_list):
        raise ValueError("expected_pairs must not contain duplicate (query_id, page_id) pairs")

    if not expected_list and not shards:
        return {
            "schema_version": "1.0",
            "model": QWEN,
            "revision": QWEN_REV,
            "prompt_sha256": PROMPT_SHA256,
            "max_length": MAX_LENGTH,
            "pairs": [],
            "scores": [],
            "cache_map": {},
            "gpu_seconds": 0.0,
            "shard_count": 0,
            "gpus": [],
        }

    score_by_pair: dict[tuple[str, str], float] = {}
    cache_by_key: dict[str, float] = {}
    total_gpu_seconds = 0.0
    gpus: set[str] = set()
    ref_meta: dict[str, Any] = {}

    for shard_idx, shard in enumerate(shards):
        if not isinstance(shard, dict):
            raise ValueError(f"Shard {shard_idx} must be a dict")
        pairs = shard.get("pairs")
        scores = shard.get("scores")
        if not isinstance(pairs, list) or not isinstance(scores, list) or len(pairs) != len(scores):
            raise ValueError(f"Shard {shard_idx} has missing or mismatched pairs/scores")

        gpu_s = _validate_finite_score(shard.get("gpu_seconds"), f"shard[{shard_idx}].gpu_seconds")
        if gpu_s < 0.0:
            raise ValueError(f"Shard {shard_idx} has negative gpu_seconds: {gpu_s}")
        total_gpu_seconds += gpu_s

        if "gpu" in shard and shard["gpu"]:
            gpus.add(str(shard["gpu"]))

        for key in ("model", "revision", "prompt_sha256", "max_length"):
            if key in shard:
                if key in ref_meta and ref_meta[key] != shard[key]:
                    raise ValueError(
                        f"Shard {shard_idx} {key}={shard[key]!r} != {ref_meta[key]!r}"
                    )
                ref_meta[key] = shard[key]

        cache_keys = shard.get("cache_keys")
        has_cache_keys = isinstance(cache_keys, list) and len(cache_keys) == len(pairs)

        for row_idx, (raw_pair, raw_score) in enumerate(zip(pairs, scores, strict=True)):
            if not isinstance(raw_pair, (list, tuple)) or len(raw_pair) != 2:
                raise ValueError(f"Invalid pair format at shard {shard_idx} row {row_idx}")
            pair = (str(raw_pair[0]), str(raw_pair[1]))
            if pair not in expected_set:
                raise ValueError(f"Unexpected pair in shard {shard_idx}: {pair!r}")
            if pair in score_by_pair:
                raise ValueError(f"Duplicate pair in shards: {pair!r}")
            score_val = _validate_finite_score(
                raw_score, f"shard[{shard_idx}].scores[{row_idx}]"
            )
            score_by_pair[pair] = score_val
            if has_cache_keys:
                ck = str(cache_keys[row_idx])
                if ck in cache_by_key and not math.isclose(
                    cache_by_key[ck], score_val, rel_tol=0.0, abs_tol=1e-12
                ):
                    raise ValueError(f"Conflicting duplicate cache key {ck}")
                cache_by_key[ck] = score_val

    missing = [pair for pair in expected_list if pair not in score_by_pair]
    if missing:
        raise ValueError(
            f"Missing {len(missing)} expected pairs across shards, e.g. {missing[:3]}"
        )

    return {
        "schema_version": "1.0",
        "model": ref_meta.get("model", QWEN),
        "revision": ref_meta.get("revision", QWEN_REV),
        "prompt_sha256": ref_meta.get("prompt_sha256", PROMPT_SHA256),
        "max_length": int(ref_meta.get("max_length", MAX_LENGTH)),
        "pairs": [[q, p] for q, p in expected_list],
        "scores": [score_by_pair[pair] for pair in expected_list],
        "cache_map": cache_by_key,
        "gpu_seconds": float(total_gpu_seconds),
        "shard_count": len(shards),
        "gpus": sorted(gpus),
    }


def _safe_run_tag(run_tag: str) -> str:
    """Validate `run_tag` as a safe single-level path component."""
    cleaned = run_tag.strip()
    if not cleaned or "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        raise ValueError(f"Invalid run_tag: {run_tag!r}")
    return cleaned


def _atomic_write_bytes(path: Path, raw: bytes) -> None:
    """Atomically write bytes via a same-directory temporary file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, target)


@app.function(
    image=image,
    gpu="L4",
    cpu=4,
    memory=16384,
    timeout=1800,
    retries=0,
    max_containers=4,
    volumes={"/jev": weights},
)
def score_qwen_shard(
    shard_id: int,
    run_tag: str,
    pairs_payload_bytes: bytes,
    volume_pairs_path: str = "",
) -> bytes:
    """Score assigned `(qid, pid)` pairs with Qwen3-Reranker-4B and persist shard to Volume."""
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ablation_math import cache_pair_key

    tag = _safe_run_tag(run_tag)
    payload = json.loads(pairs_payload_bytes.decode("utf-8"))
    raw_pairs = payload.get("pairs", [])
    queries: dict[str, str] = {str(k): str(v) for k, v in payload.get("queries", {}).items()}
    pages: dict[str, str] = {str(k): str(v) for k, v in payload.get("pages", {}).items()}

    if volume_pairs_path:
        weights.reload()
        vol_file = Path(volume_pairs_path)
        if not vol_file.is_file():
            raise FileNotFoundError(f"Volume pairs file not found: {vol_file}")
        raw_vol = vol_file.read_bytes()
        if vol_file.suffix == ".gz":
            raw_vol = gzip.decompress(raw_vol)
        vol_data = json.loads(raw_vol.decode("utf-8"))
        if not queries:
            queries = {str(k): str(v) for k, v in vol_data["queries"].items()}
        if not pages:
            pages = {str(k): str(v) for k, v in vol_data["pages"].items()}
        if "pairs" not in payload:
            raw_pairs = vol_data["pairs"]

    shard_pairs = [(str(p[0]), str(p[1])) for p in raw_pairs]
    for qid, pid in shard_pairs:
        if qid not in queries:
            raise ValueError(f"Missing query text for query_id {qid!r}")
        if pid not in pages:
            raise ValueError(f"Missing page OCR/markdown text for page_id {pid!r}")

    shard_out_path = Path(VOLUME_OUT_ROOT) / tag / f"qwen-shard-{int(shard_id):02d}.json"
    if not shard_pairs:
        empty_result = {
            "schema_version": "1.0",
            "shard_id": int(shard_id),
            "run_tag": tag,
            "model": QWEN,
            "revision": QWEN_REV,
            "prompt_sha256": PROMPT_SHA256,
            "max_length": MAX_LENGTH,
            "pairs": [],
            "scores": [],
            "cache_keys": [],
            "gpu_seconds": 0.0,
            "gpu": str(torch.cuda.get_device_name()) if torch.cuda.is_available() else "cpu",
            "torch": str(torch.__version__),
        }
        raw_out = json.dumps(empty_result, allow_nan=False).encode("utf-8")
        _atomic_write_bytes(shard_out_path, raw_out)
        weights.commit()
        return raw_out

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    started = time.perf_counter()

    qwen_dir = snapshot_download(QWEN, revision=QWEN_REV, cache_dir=CACHE, local_files_only=True)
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
    max_body_tokens = MAX_LENGTH - len(prefix) - len(suffix)

    # Sort by document length to minimize padding overhead, then restore exact input order.
    order = sorted(range(len(shard_pairs)), key=lambda idx: (len(pages[shard_pairs[idx][1]]), idx))
    scores_out = [0.0] * len(shard_pairs)

    with torch.inference_mode():
        for start in range(0, len(order), BATCH_SIZE):
            if start % 128 == 0:
                print(f"Shard {shard_id}: scoring {start}/{len(order)} pairs", flush=True)
            chosen = order[start : start + BATCH_SIZE]
            prompts = [
                f"<Instruct>: {QWEN_INSTRUCTION}\n"
                f"<Query>: {queries[shard_pairs[idx][0]]}\n"
                f"<Document>: {pages[shard_pairs[idx][1]]}"
                for idx in chosen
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
            batch_vals = (logits[:, 0] - logits[:, 1]).cpu().tolist()
            for idx, val in zip(chosen, batch_vals, strict=True):
                scores_out[idx] = _validate_finite_score(val, f"qwen_score[{idx}]")

    torch.cuda.synchronize()
    gpu_seconds = time.perf_counter() - started
    cache_keys = [
        cache_pair_key(
            QWEN,
            QWEN_REV,
            PROMPT_SHA256,
            MAX_LENGTH,
            queries[qid],
            pid,
            pages[pid],
        )
        for qid, pid in shard_pairs
    ]

    result = {
        "schema_version": "1.0",
        "shard_id": int(shard_id),
        "run_tag": tag,
        "model": QWEN,
        "revision": QWEN_REV,
        "prompt_sha256": PROMPT_SHA256,
        "max_length": MAX_LENGTH,
        "pairs": [[q, p] for q, p in shard_pairs],
        "scores": scores_out,
        "cache_keys": cache_keys,
        "gpu_seconds": float(gpu_seconds),
        "gpu": str(torch.cuda.get_device_name()),
        "torch": str(torch.__version__),
    }
    raw_out = json.dumps(result, allow_nan=False).encode("utf-8")
    _atomic_write_bytes(shard_out_path, raw_out)
    weights.commit()
    return raw_out


def _write_json_atomic(path: Path, payload: Any) -> None:
    """Atomically write canonical UTF-8 JSON locally."""
    raw = (
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    _atomic_write_bytes(Path(path), raw)


@app.local_entrypoint()
def main(
    run_tag: str,
    pairs_file: str,
    out: str,
    ledger: str,
    num_shards: int = 4,
    projected_usd: float = 0.50,
    volume_pairs_path: str = "",
) -> None:
    """Check budget, spawn sharded Qwen3-Reranker-4B L4 jobs, merge shards, record spend."""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    from budget_guard import L4_USD_PER_SECOND, check_can_spend, record_spend

    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")

    tag = _safe_run_tag(run_tag)
    ledger_path = Path(ledger)
    check_can_spend(ledger_path, projected_usd)

    pairs_data = json.loads(Path(pairs_file).read_bytes().decode("utf-8"))
    expected_pairs = [[str(p[0]), str(p[1])] for p in pairs_data["pairs"]]
    queries_local = pairs_data.get("queries", {})
    pages_local = pairs_data.get("pages", {})
    vol_path = volume_pairs_path or str(pairs_data.get("volume_pairs_path", ""))

    out_path = Path(out)
    if not expected_pairs:
        merged = merge_qwen_shards([], [])
        _write_json_atomic(out_path, merged)
        record_spend(
            ledger_path,
            step_id=f"qwen-score:{tag}",
            gpu_seconds=0.0,
            metadata={"run_tag": tag, "pair_count": 0, "num_shards": 0},
        )
        print(json.dumps({"status": "ok", "run_tag": tag, "pairs": 0, "gpu_seconds": 0.0}))
        return

    if not vol_path and (not queries_local or not pages_local):
        raise ValueError("Either local queries/pages or volume_pairs_path must be provided")

    calls_path = out_path.with_suffix(".calls.json")
    calls_path.parent.mkdir(parents=True, exist_ok=True)
    active_calls: list[tuple[int, Any]] = []

    with calls_path.open("a", encoding="utf-8") as journal:
        for shard_id in range(num_shards):
            shard_pairs = expected_pairs[shard_id::num_shards]
            if not shard_pairs:
                continue
            if vol_path:
                shard_payload = {"pairs": shard_pairs}
            else:
                shard_qids = sorted({q for q, _ in shard_pairs})
                shard_pids = sorted({p for _, p in shard_pairs})
                shard_payload = {
                    "queries": {q: queries_local[q] for q in shard_qids},
                    "pages": {p: pages_local[p] for p in shard_pids},
                    "pairs": shard_pairs,
                }
            payload_bytes = json.dumps(shard_payload, allow_nan=False).encode("utf-8")
            call = score_qwen_shard.spawn(shard_id, tag, payload_bytes, vol_path)
            active_calls.append((shard_id, call))
            journal.write(
                json.dumps(
                    {
                        "shard_id": shard_id,
                        "run_tag": tag,
                        "pair_count": len(shard_pairs),
                        "app_id": getattr(app, "app_id", None),
                        "function_call_id": call.object_id,
                    }
                )
                + "\n"
            )
            journal.flush()

    shards: list[dict[str, Any]] = []
    for shard_id, call in active_calls:
        shard_bytes = call.get(timeout=1800)
        shard_obj = json.loads(shard_bytes.decode("utf-8"))
        shards.append(shard_obj)

    merged = merge_qwen_shards(shards, expected_pairs)
    _write_json_atomic(out_path, merged)
    if merged.get("cache_map"):
        _write_json_atomic(out_path.with_suffix(".cache.json"), merged["cache_map"])

    record_spend(
        ledger_path,
        step_id=f"qwen-score:{tag}",
        gpu_seconds=merged["gpu_seconds"],
        metadata={
            "run_tag": tag,
            "pair_count": len(expected_pairs),
            "num_shards": len(shards),
            "estimated_cost_usd": float(merged["gpu_seconds"] * L4_USD_PER_SECOND),
            "app_id": getattr(app, "app_id", None),
        },
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "run_tag": tag,
                "pairs": len(expected_pairs),
                "shards": len(shards),
                "gpu_seconds": merged["gpu_seconds"],
                "estimated_cost_usd": float(merged["gpu_seconds"] * L4_USD_PER_SECOND),
            },
            indent=2,
            sort_keys=True,
        )
    )
