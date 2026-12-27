"""Stage-2 top-20 OCR reranking, +2 score interpolation, Max-Pool, and Top-KD (§3.5, §3.7.3)."""
from __future__ import annotations

import hashlib
import math
from typing import Mapping, Sequence

import numpy as np

from .features import minmax_normalize
from .metrics import query_metrics

TOP_K: int = 20
LAMBDAS: tuple[float, ...] = tuple(i / 10.0 for i in range(11))

QWEN_INSTRUCTION = "Given a question, retrieve the document page that contains the answer"
QWEN_PREFIX = (
    '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the '
    'Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
)
QWEN_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

# Table 3.3: Reranker architectures, scoring rules, and roles
RERANKER_SPECS: dict[str, dict[str, str]] = {
    "bge-reranker-v2-m3": {"model_id": "BAAI/bge-reranker-v2-m3", "architecture": "XLM-R cross-encoder", "scoring_rule": "Raw classification logit", "role": "Fast multilingual baseline"},
    "qwen3-reranker-0.6b": {"model_id": "Qwen/Qwen3-Reranker-0.6B", "architecture": "Causal decoder (0.6B)", "scoring_rule": "yes_logit - no_logit", "role": "Smaller Qwen3 size comparison"},
    "qwen3-reranker-4b": {"model_id": "Qwen/Qwen3-Reranker-4B", "revision": "22e683669bc0f0bd69640a1354a6d0aebcfeede5", "architecture": "Causal decoder (4B)", "scoring_rule": "yes_logit - no_logit", "role": "Quality reference & routing branch"},
    "kev-0.8b": {"model_id": "jaredpalmer/kev-0.8b", "architecture": "Qwen3.5 + LoRA + pointer head", "scoring_rule": "P(relevant option)", "role": "Decision-oriented screening"},
    "nano-jev": {"model_id": "sdmlai/nano-jev", "architecture": "MiniLM (~33.4M)", "scoring_rule": "P(direct) + 0.5 * P(partial)", "role": "Lightweight checkpoint screening"},
    "rsi-jev-2b": {"model_id": "shgao/rsi-jev-v3.0-qwen3.5-2b", "architecture": "Qwen3.5-2B + option head", "scoring_rule": "Two-way softmax P(relevant)", "role": "Mid-sized ranking checkpoint"},
    "kalm-reranker-nano": {"model_id": "KaLM-Embedding/KaLM-Reranker-V1-Nano-R2", "architecture": "Encoder-decoder w/ cache", "scoring_rule": "Decoder relevance score", "role": "Document-cache screening"},
    "kalm-reranker-small": {"model_id": "KaLM-Embedding/KaLM-Reranker-V1-Small", "architecture": "Encoder-decoder w/ cache", "scoring_rule": "Decoder relevance score", "role": "Document-cache screening"},
}


def select_top_k(page_ids: Sequence[str], scores: Sequence[float], k: int = TOP_K) -> list[int]:
    """Select top-``k`` page indices ordered by descending score, tie-breaking by ``page_id`` (§3.5.1)."""
    arr = np.asarray(scores, dtype=np.float64)
    if isinstance(k, bool) or not isinstance(k, int) or k < 0 or arr.ndim != 1 or len(page_ids) != len(arr) or not np.isfinite(arr).all():
        raise ValueError("Valid non-negative k and finite aligned scores/page_ids are required")
    return sorted(range(len(page_ids)), key=lambda i: (-float(arr[i]), page_ids[i]))[:k]


def interpolate_scores(
    first_scores: Sequence[float],
    page_ids: Sequence[str],
    rerank_by_index: Mapping[int, float],
    lam: float,
    k: int = TOP_K,
) -> np.ndarray:
    """Compute ``S_final = 2 + (1-λ)·minmax(S_g) + λ·minmax(R)`` on top-``k`` (§3.5.2, Fig. 3.7)."""
    if not math.isfinite(lam) or not (0.0 <= lam <= 1.0):
        raise ValueError(f"lam must lie in [0, 1], got {lam!r}")
    first = np.asarray(first_scores, dtype=np.float64)
    top = select_top_k(page_ids, first, k=k)
    if first.size and ((first < -1e-12).any() or (first > 1.0 + 1e-12).any()):
        raise ValueError("first_scores must lie in [0, 1]")
    out = first.copy()
    if not top:
        return out

    rerank_vals = np.array([float(rerank_by_index[idx]) for idx in top], dtype=np.float64)
    if not np.isfinite(rerank_vals).all():
        raise ValueError("Non-finite reranker score")
    out[top] = 2.0 + (1.0 - lam) * minmax_normalize(first[top]) + lam * minmax_normalize(rerank_vals)
    return out


def _lambda_table(queries, first_scores, rerank_tables, lambdas, k):
    if not queries or len(queries) != len(first_scores) or len(queries) != len(rerank_tables):
        raise ValueError("queries, first_scores, and rerank_tables must be non-empty and aligned")
    if len(lambdas) == 0:
        raise ValueError("Provide at least one lambda to fit")
    scores = np.zeros((len(queries), len(lambdas)), dtype=np.float64)
    for row, (query, first, table) in enumerate(zip(queries, first_scores, rerank_tables)):
        relevant_total = int(query["relevant_total"])
        for col, lam in enumerate(lambdas):
            final = interpolate_scores(first, query["page_ids"], table, lam=float(lam), k=k)
            if relevant_total > 0:
                top = select_top_k(query["page_ids"], final, k=10)
                ranked_labels = [query["labels"][i] for i in top]
                scores[row, col] = query_metrics(ranked_labels, min(10, relevant_total), graded=True)["ndcg_at_10"]
    return scores


def _best_lambda_column(scores, lambdas):
    totals = scores.sum(axis=0)
    return max(range(len(lambdas)), key=lambda i: (totals[i], -lambdas[i]))


def fit_lambda(
    queries: Sequence[Mapping],
    first_scores: Sequence[Sequence[float]],
    rerank_tables: Sequence[Mapping[int, float]],
    lambdas: Sequence[float] = LAMBDAS,
    k: int = TOP_K,
) -> float:
    """Pick the constant lambda maximizing pooled nDCG@10, with smaller lambda winning ties."""
    scores = _lambda_table(queries, first_scores, rerank_tables, lambdas, k)
    return float(lambdas[_best_lambda_column(scores, lambdas)])


def fit_lambda_oof(
    queries: Sequence[Mapping],
    first_scores: Sequence[Sequence[float]],
    rerank_tables: Sequence[Mapping[int, float]],
    lambdas: Sequence[float] = LAMBDAS,
    k: int = TOP_K,
) -> dict:
    """Select lambda on the other four development folds and score each held-out fold.

    Each row has a unique query_id and its out-of-fold first-stage and reranker scores.
    Fold IDs and per-query nDCG@10 are returned in the same order as the input.
    """
    scores = _lambda_table(queries, first_scores, rerank_tables, lambdas, k)
    ids = [query["query_id"] for query in queries]
    if any(not isinstance(qid, str) or not qid for qid in ids) or len(set(ids)) != len(ids):
        raise ValueError("OOF calibration requires unique, non-empty query IDs")
    folds = np.array([int(hashlib.sha256(qid.encode("utf-8")).hexdigest(), 16) % 5 for qid in ids])
    if len(set(folds)) < 2:
        raise ValueError("OOF calibration needs queries in at least two folds")
    order = np.argsort(ids)
    fitted, selected = np.empty(len(queries)), []
    for fold in range(5):
        held_out = folds == fold
        train = order[~held_out[order]]
        best = _best_lambda_column(scores[train], lambdas)
        selected.append(float(lambdas[best]))
        fitted[held_out] = scores[held_out, best]
    return {
        "fold": folds.tolist(),
        "fold_lambda": selected,
        "per_query_ndcg_at_10": fitted.tolist(),
        "ndcg_at_10": float(fitted[order].mean()),
    }


def document_of(page_id: str) -> str:
    """Extract parent document ID by dropping the final ``_<page>`` suffix (§3.5.3)."""
    head, sep, tail = page_id.rpartition("_") if isinstance(page_id, str) else ("", "", "")
    if not (sep and head and tail):
        raise ValueError(f"page_id has no document prefix/page suffix: {page_id!r}")
    return head


def aggregate_document_scores(page_ids: Sequence[str], page_scores: Sequence[float]) -> tuple[list[str], np.ndarray]:
    """ViMDoc Max-Pool: ``S_doc(q, d) = max_{p in C(q, d)} S_final(q, p)`` (§3.5.3)."""
    scores = np.asarray(page_scores, dtype=np.float64)
    if scores.ndim != 1 or len(page_ids) != len(scores):
        raise ValueError("page_ids and page_scores must be aligned 1D sequences")
    best: dict[str, float] = {}
    for pid, val in zip(page_ids, scores):
        doc_id, score = document_of(pid), float(val)
        if doc_id not in best or score > best[doc_id]:
            best[doc_id] = score
    docs = sorted(best)
    return docs, np.array([best[d] for d in docs], dtype=np.float64)


def top_kd_loss(student_logits: Sequence[float], teacher_scores: Sequence[float], temperature: float = 1.0) -> float:
    """Top-KD distillation loss ``T_d^2 · KL(P_T || P_S)`` over a shortlist (§3.7.3)."""
    s, t = np.asarray(student_logits, dtype=np.float64), np.asarray(teacher_scores, dtype=np.float64)
    if not math.isfinite(temperature) or temperature <= 0 or s.ndim != 1 or t.shape != s.shape or s.size == 0 or not (np.isfinite(s).all() and np.isfinite(t).all()):
        raise ValueError("Valid positive temperature and finite aligned 1D arrays are required")
    s_sc, t_sc = (s - s.max()) / temperature, (t - t.max()) / temperature
    log_ps = s_sc - float(np.log(np.sum(np.exp(s_sc))))
    log_pt = t_sc - float(np.log(np.sum(np.exp(t_sc))))
    return max(0.0, float(np.sum(np.exp(log_pt) * (log_pt - log_ps)))) * (temperature ** 2)


def format_qwen_prompt(query: str, page_text: str, instruction: str = QWEN_INSTRUCTION) -> str:
    return f"{QWEN_PREFIX}<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {page_text}{QWEN_SUFFIX}"


def encode_qwen_pair_ids(tokenizer, query: str, page_text: str, max_length: int = 2048, *, instruction: str = QWEN_INSTRUCTION) -> list[int]:
    """Encode Qwen3-Reranker prompt truncating only the body so ``QWEN_SUFFIX`` stays intact."""
    prefix_ids = tokenizer.encode(QWEN_PREFIX, add_special_tokens=False)
    suffix_ids = tokenizer.encode(QWEN_SUFFIX, add_special_tokens=False)
    budget = max_length - len(prefix_ids) - len(suffix_ids)
    if budget < 1:
        raise ValueError(f"max_length={max_length} is too small for Qwen prefix+suffix")
    body = f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {page_text}"
    return list(prefix_ids) + list(tokenizer.encode(body, add_special_tokens=False)[:budget]) + list(suffix_ids)


def score_pairs_bge(pairs: Sequence[tuple[str, str]], model_id: str = "BAAI/bge-reranker-v2-m3", *, batch_size: int = 16, max_length: int = 512, device: str = "cuda") -> list[float]:
    """Score ``(query, OCR text)`` pairs with BGE cross-encoder raw logits (Table 3.3)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id).to(device).eval()
    scores: list[float] = []
    with torch.inference_mode():
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i : i + batch_size]
            enc = tok([q for q, _ in batch], [d for _, d in batch], padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
            logits = model(**enc).logits.squeeze(-1).float().cpu().tolist()
            scores.extend(logits if isinstance(logits, list) else [float(logits)])
    return scores


def score_pairs_qwen(pairs: Sequence[tuple[str, str]], model_id: str = "Qwen/Qwen3-Reranker-4B", *, revision: str | None = None, batch_size: int = 4, max_length: int = 2048, device: str = "cuda") -> list[float]:
    """Score ``(query, OCR text)`` pairs with Qwen3-Reranker ``yes_logit - no_logit`` (Table 3.3)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kw = {"revision": revision} if revision is not None else {}
    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left", **kw)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, **kw).to(device).eval()
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    yes_id, no_id = tok.convert_tokens_to_ids("yes"), tok.convert_tokens_to_ids("no")
    scores: list[float] = []
    with torch.inference_mode():
        for i in range(0, len(pairs), batch_size):
            batch_ids = [encode_qwen_pair_ids(tok, q, d, max_length=max_length) for q, d in pairs[i : i + batch_size]]
            width = max(len(ids) for ids in batch_ids)
            input_ids = torch.full((len(batch_ids), width), pad_id, dtype=torch.long, device=device)
            attn = torch.zeros((len(batch_ids), width), dtype=torch.long, device=device)
            for r, ids in enumerate(batch_ids):
                input_ids[r, width - len(ids) :] = torch.tensor(ids, dtype=torch.long, device=device)
                attn[r, width - len(ids) :] = 1
            nxt = model(input_ids=input_ids, attention_mask=attn).logits[:, -1, :]
            scores.extend((nxt[:, yes_id] - nxt[:, no_id]).float().cpu().tolist())
    return scores
