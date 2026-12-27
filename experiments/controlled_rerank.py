"""Rebuild the controlled reranking arms in Table 4.3 from cached scores."""

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from qpaf.metrics import evaluate_rankings
from qpaf.rerank import interpolate_scores, select_top_k


def compare_shortlists(
    page_ids: Sequence[str],
    static_scores: Sequence[float],
    qpaf_scores: Sequence[float],
    qwen_scores: Mapping[str, float],
    *,
    lam: float = 0.8,
    k: int = 20,
) -> dict[str, list[str]]:
    """Vary the shortlist and the first-stage prior independently."""
    static_top = select_top_k(page_ids, static_scores, k=k)
    qpaf_top = select_top_k(page_ids, qpaf_scores, k=k)

    def rerank(shortlist: list[int], prior: Sequence[float]) -> list[str]:
        pages = [page_ids[i] for i in shortlist]
        first = [prior[i] for i in shortlist]
        qwen = {i: qwen_scores[page] for i, page in enumerate(pages)}
        final = interpolate_scores(first, pages, qwen, lam=lam, k=len(pages))
        return [pages[i] for i in select_top_k(pages, final, k=len(pages))]

    return {
        "static": [page_ids[i] for i in static_top],
        "qpaf_shortlist": [page_ids[i] for i in qpaf_top],
        "static_qwen_on_static_top_k": rerank(static_top, static_scores),
        "qpaf_qwen_on_static_top_k": rerank(static_top, qpaf_scores),
        "static_qwen_on_qpaf_top_k": rerank(qpaf_top, static_scores),
        "qpaf_qwen_on_qpaf_top_k": rerank(qpaf_top, qpaf_scores),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache_json", type=Path, help="JSON keyed by query ID, with page_ids, static_scores, qpaf_scores, qwen_scores and qrels")
    parser.add_argument("--lambda", type=float, default=0.8, dest="lam")
    args = parser.parse_args()
    cache = json.loads(args.cache_json.read_text(encoding="utf-8"))
    arms = {}
    for query_id, row in cache.items():
        ranks = compare_shortlists(
            row["page_ids"], row["static_scores"], row["qpaf_scores"],
            row["qwen_scores"], lam=args.lam,
        )
        for arm, pages in ranks.items():
            arms.setdefault(arm, {})[query_id] = pages
    qrels = {query_id: row["qrels"] for query_id, row in cache.items()}
    metrics = {arm: evaluate_rankings(ranks, qrels, ks=(1, 3, 10, 20))[0]
               for arm, ranks in arms.items()}
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
