"""OCR-based reranking, top-20 score interpolation, document pooling, and Top-KD.

Report mapping:
- §3.5.1 (Table 3.3): Reranker model registry and scoring rules (`RERANKER_SPECS`,
  `format_qwen_prompt`, `score_pairs_bge`, `score_pairs_qwen`).
- §3.5.2 (Figure 3.7): Top-20 selection (`select_top_k`), min-max score interpolation
  ``2 + (1 - λ)·minmax(S_g) + λ·minmax(R)`` (`interpolate_scores`), and λ calibration (`fit_lambda`).
- §3.5.3: ViMDoc document max-pooling (`document_of`, `aggregate_document_scores`).
- §3.7.3 (Figure 3.9): Top-KD distillation loss ``T_d^2 · KL(P_T || P_S)`` (`top_kd_loss`).
"""
from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np

from .features import minmax_normalize

TOP_K: int = 20
LAMBDAS: tuple[float, ...] = tuple(i / 10.0 for i in range(11))

QWEN_INSTRUCTION = "Given a question, retrieve the document page that contains the answer"
QWEN_PREFIX = (
    '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the '
    'Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
)
QWEN_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

RERANKER_SPECS: dict[str, dict[str, str]] = {
    "bge-reranker-v2-m3": {
        "model_id": "BAAI/bge-reranker-v2-m3",
        "architecture": "XLM-R cross-encoder",
        "scoring_rule": "Raw classification logit for (query, OCR text)",
        "role": "Multilingual lower-cost baseline",
    },
    "qwen3-reranker-0.6b": {
        "model_id": "Qwen/Qwen3-Reranker-0.6B",
        "architecture": "Causal decoder (0.6B)",
        "scoring_rule": "yes_logit - no_logit at answer token",
        "role": "Smaller Qwen3 size comparison",
    },
    "qwen3-reranker-4b": {
        "model_id": "Qwen/Qwen3-Reranker-4B",
        "revision": "22e683669bc0f0bd69640a1354a6d0aebcfeede5",
        "architecture": "Causal decoder (4B)",
        "scoring_rule": "yes_logit - no_logit at answer token",
        "role": "Quality reference and expensive routing branch",
    },
    "kev-0.8b": {
        "model_id": "jaredpalmer/kev-0.8b",
        "architecture": "Qwen3.5 backbone + LoRA + evidence pointer head",
        "scoring_rule": "Probability assigned to the relevant option",
        "role": "Decision-oriented evidence checkpoint screening",
    },
    "nano-jev": {
        "model_id": "sdmlai/nano-jev",
        "architecture": "MiniLM cross-encoder (~33.4M params)",
        "scoring_rule": "P(direct) + 0.5 * P(partial)",
        "role": "Lightweight checkpoint screening",
    },
    "rsi-jev-2b": {
        "model_id": "shgao/rsi-jev-v3.0-qwen3.5-2b",
        "architecture": "Qwen3.5-2B + option-scoring head",
        "scoring_rule": "Two-way softmax probability of the relevant option",
        "role": "Mid-sized ranking-specialized checkpoint",
    },
    "kalm-reranker-nano": {
        "model_id": "KaLM-Embedding/KaLM-Reranker-V1-Nano-R2",
        "architecture": "Encoder-decoder with document cache",
        "scoring_rule": "Decoder relevance score over cached page representation",
        "role": "Precomputed document cache screening",
    },
    "kalm-reranker-small": {
        "model_id": "KaLM-Embedding/KaLM-Reranker-V1-Small",
        "architecture": "Encoder-decoder with document cache",
        "scoring_rule": "Decoder relevance score over cached page representation",
        "role": "Precomputed document cache screening",
    },
}


def select_top_k(page_ids: Sequence[str], scores: Sequence[float], k: int = TOP_K) -> list[int]:
    """Return indices of the top-``k`` pages ordered by descending score, tie-breaking by ``page_id`` (§3.5.1)."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ValueError("k must be a non-negative integer")
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 1 or len(page_ids) != len(arr):
        raise ValueError("scores must be 1D and aligned with page_ids")
    if not np.isfinite(arr).all():
        raise ValueError("scores must be finite")
    order = sorted(range(len(page_ids)), key=lambda i: (-float(arr[i]), page_ids[i]))
    return order[:k]


def interpolate_scores(
    first_scores: Sequence[float],
    page_ids: Sequence[str],
    rerank_by_index: Mapping[int, float],
    lam: float,
    k: int = TOP_K,
) -> np.ndarray:
    """Compute final page scores ``2 + (1 - λ)·minmax(S_g) + λ·minmax(R)`` on top-``k`` (§3.5.2).

    Pages outside ``A_k(q)`` keep their first-stage score ``S_g`` in ``[0, 1]`` while
    shortlisted pages sit strictly above them in ``[2, 3]``. Raises ``KeyError`` if any
    shortlisted page index is missing from ``rerank_by_index``.
    """
    if not math.isfinite(lam) or not (0.0 <= lam <= 1.0):
        raise ValueError(f"lam must lie in [0, 1], got {lam!r}")
    first = np.asarray(first_scores, dtype=np.float64)
    top = select_top_k(page_ids, first, k=k)
    if first.size > 0 and ((first < -1e-12).any() or (first > 1.0 + 1e-12).any()):
        raise ValueError("first_scores must lie in [0, 1] so shortlisted scores in [2, 3] remain strictly above")
    out = first.copy()
    if not top:
        return out

    rerank_vals = []
    for idx in top:
        if idx not in rerank_by_index:
            raise KeyError(f"Missing reranker score for shortlisted page index {idx} ({page_ids[idx]})")
        val = float(rerank_by_index[idx])
        if not math.isfinite(val):
            raise ValueError(f"Non-finite reranker score for page {page_ids[idx]}")
        rerank_vals.append(val)

    norm_first = minmax_normalize(first[top])
    norm_rerank = minmax_normalize(np.asarray(rerank_vals, dtype=np.float64))
    out[top] = 2.0 + (1.0 - lam) * norm_first + lam * norm_rerank
    return out


def _ndcg_at_10(page_ids: Sequence[str], scores: np.ndarray, labels: Sequence[int], relevant_total: int) -> float:
    order = select_top_k(page_ids, scores, k=10)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(10, relevant_total)))
    if ideal == 0.0:
        return 0.0
    dcg = sum(float(labels[idx]) / math.log2(rank_i + 2) for rank_i, idx in enumerate(order))
    return dcg / ideal


def fit_lambda(
    queries: Sequence[Mapping],
    first_scores: Sequence[Sequence[float]],
    rerank_tables: Sequence[Mapping[int, float]],
    lambdas: Sequence[float] = LAMBDAS,
    k: int = TOP_K,
) -> float:
    """Select the constant interpolation weight ``λ`` maximizing pooled nDCG@10 (§3.5.2).

    Ties favor the smaller coefficient ``λ``.
    """
    if not queries or len(queries) != len(first_scores) or len(queries) != len(rerank_tables):
        raise ValueError("queries, first_scores, and rerank_tables must be non-empty and aligned")
    totals = np.zeros(len(lambdas), dtype=np.float64)
    for q, first, table in zip(queries, first_scores, rerank_tables):
        for li, lam in enumerate(lambdas):
            final = interpolate_scores(first, q["page_ids"], table, lam=float(lam), k=k)
            totals[li] += _ndcg_at_10(q["page_ids"], final, q["labels"], int(q["relevant_total"]))
    best_idx = max(range(len(lambdas)), key=lambda i: (float(totals[i]), -i))
    return float(lambdas[best_idx])


def document_of(page_id: str) -> str:
    """Extract parent document ID by dropping the final underscore page suffix (§3.5.3)."""
    if not isinstance(page_id, str):
        raise ValueError("page_id must be a string")
    head, sep, tail = page_id.rpartition("_")
    if not sep or not head or not tail:
        raise ValueError(f"page_id has no document prefix/page suffix: {page_id!r}")
    return head


def aggregate_document_scores(
    page_ids: Sequence[str],
    page_scores: Sequence[float],
) -> tuple[list[str], np.ndarray]:
    """Aggregate page scores to documents via max-pooling ``S_doc(q, d) = max S_final`` (§3.5.3).

    Returns ``(document_ids_sorted, doc_scores)``.
    """
    scores = np.asarray(page_scores, dtype=np.float64)
    if scores.ndim != 1 or len(page_ids) != len(scores):
        raise ValueError("page_ids and page_scores must be aligned 1D sequences")
    best: dict[str, float] = {}
    for pid, val in zip(page_ids, scores):
        doc_id = document_of(pid)
        score = float(val)
        if doc_id not in best or score > best[doc_id]:
            best[doc_id] = score
    docs = sorted(best)
    return docs, np.array([best[d] for d in docs], dtype=np.float64)


def top_kd_loss(
    student_logits: Sequence[float],
    teacher_scores: Sequence[float],
    temperature: float = 1.0,
) -> float:
    """Compute Top-KD distillation loss ``L_KD = T_d^2 · KL(P_T || P_S)`` over a shortlist (§3.7.3)."""
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("temperature must be finite and positive")
    s = np.asarray(student_logits, dtype=np.float64)
    t = np.asarray(teacher_scores, dtype=np.float64)
    if s.ndim != 1 or t.shape != s.shape or s.size == 0:
        raise ValueError("student_logits and teacher_scores must be aligned non-empty 1D arrays")
    if not (np.isfinite(s).all() and np.isfinite(t).all()):
        raise ValueError("student_logits and teacher_scores must be finite")
    s_scaled = (s - s.max()) / temperature
    t_scaled = (t - t.max()) / temperature
    log_ps = s_scaled - float(np.log(np.sum(np.exp(s_scaled))))
    log_pt = t_scaled - float(np.log(np.sum(np.exp(t_scaled))))
    pt = np.exp(log_pt)
    kl = float(np.sum(pt * (log_pt - log_ps)))
    return max(0.0, kl) * (temperature ** 2)


def format_qwen_prompt(query: str, page_text: str, instruction: str = QWEN_INSTRUCTION) -> str:
    """Format a query-page pair into the Qwen3-Reranker chat prompt (Table 3.3)."""
    return f"{QWEN_PREFIX}<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {page_text}{QWEN_SUFFIX}"


def encode_qwen_pair_ids(
    tokenizer,
    query: str,
    page_text: str,
    max_length: int = 2048,
    *,
    instruction: str = QWEN_INSTRUCTION,
) -> list[int]:
    """Encode a Qwen3-Reranker prompt truncating only the body so QWEN_SUFFIX is preserved."""
    prefix_ids = tokenizer.encode(QWEN_PREFIX, add_special_tokens=False)
    suffix_ids = tokenizer.encode(QWEN_SUFFIX, add_special_tokens=False)
    body_budget = max_length - len(prefix_ids) - len(suffix_ids)
    if body_budget < 1:
        raise ValueError(f"max_length={max_length} is too small for Qwen prompt prefix+suffix")
    body = f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {page_text}"
    body_ids = tokenizer.encode(body, add_special_tokens=False)[:body_budget]
    return list(prefix_ids) + list(body_ids) + list(suffix_ids)


def score_pairs_bge(
    pairs: Sequence[tuple[str, str]],
    model_id: str = "BAAI/bge-reranker-v2-m3",
    *,
    batch_size: int = 16,
    max_length: int = 512,
    device: str = "cuda",
) -> list[float]:
    """Score ``(query, OCR text)`` pairs with BGE cross-encoder raw logits (Table 3.3)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id).to(device).eval()
    scores: list[float] = []
    with torch.inference_mode():
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start : start + batch_size]
            enc = tokenizer(
                [q for q, _ in batch],
                [d for _, d in batch],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            logits = model(**enc).logits.squeeze(-1).float().cpu().tolist()
            scores.extend(logits if isinstance(logits, list) else [float(logits)])
    return scores


def score_pairs_qwen(
    pairs: Sequence[tuple[str, str]],
    model_id: str = "Qwen/Qwen3-Reranker-4B",
    *,
    revision: str | None = None,
    batch_size: int = 4,
    max_length: int = 2048,
    device: str = "cuda",
) -> list[float]:
    """Score ``(query, OCR text)`` pairs with Qwen3-Reranker ``yes_logit - no_logit`` (Table 3.3)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kwargs = {"revision": revision} if revision is not None else {}
    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left", **kwargs)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, **kwargs).to(device).eval()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    yes_id = tokenizer.convert_tokens_to_ids("yes")
    no_id = tokenizer.convert_tokens_to_ids("no")
    scores: list[float] = []
    with torch.inference_mode():
        for start in range(0, len(pairs), batch_size):
            batch_ids = [
                encode_qwen_pair_ids(tokenizer, q, d, max_length=max_length)
                for q, d in pairs[start : start + batch_size]
            ]
            width = max(len(ids) for ids in batch_ids)
            input_ids = torch.full((len(batch_ids), width), pad_id, dtype=torch.long, device=device)
            attention_mask = torch.zeros((len(batch_ids), width), dtype=torch.long, device=device)
            for row_i, ids in enumerate(batch_ids):
                input_ids[row_i, width - len(ids) :] = torch.tensor(ids, dtype=torch.long, device=device)
                attention_mask[row_i, width - len(ids) :] = 1
            next_logits = model(input_ids=input_ids, attention_mask=attention_mask).logits[:, -1, :]
            diff = (next_logits[:, yes_id] - next_logits[:, no_id]).float().cpu().tolist()
            scores.extend(diff)
    return scores
