"""Allow-list schema sanitizer and label-free pre-Stage-1 overlap auditor."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import uuid
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Sequence

SCHEMA_VERSION = "1.0"

CONFIRMATION_SPECS: dict[str, dict[str, str]] = {
    "finance_en": {
        "repo_id": "vidore/vidore_v3_finance_en",
        "revision": "7f432c176d82e27546501ad8064a713ac3071809",
        "version": "v3",
        "text_source": "markdown",
    },
    "biomedical": {
        "repo_id": "vidore/biomedical_lectures_eng_v2",
        "revision": "e82eb2f3e9f701688e6f3ba41fffad68c5b3b5fa",
        "version": "v2",
        "text_source": "tesseract_m23",
    },
    "esg": {
        "repo_id": "vidore/esg_reports_eng_v2",
        "revision": "9c88db1f8b7b5e7a629ed3cbaf1056ee170db9bb",
        "version": "v2",
        "text_source": "tesseract_m23",
    },
    "economics": {
        "repo_id": "vidore/economics_reports_eng_v2",
        "revision": "d4fba7cf3d620c42810d961435afcfaaa0678e8d",
        "version": "v2",
        "text_source": "tesseract_m23",
    },
}

LIVE_CS_SPEC: dict[str, str] = {
    "repo_id": "vidore/vidore_v3_computer_science",
    "revision": "d5cc75883d92e294f0c0fc2662551c9708a06ebc",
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

ALLOWED_QUERY_FIELDS: frozenset[str] = frozenset({"query_id", "query", "language"})
ALLOWED_CORPUS_FIELDS: frozenset[str] = frozenset({"corpus_id", "doc_id", "image_sha256"})
ALLOWED_HF_SUBDIRS: frozenset[str] = frozenset({"queries", "corpus", "documents_metadata"})
ENGLISH_LANGUAGE_TAGS: frozenset[str] = frozenset({"english", "en"})
PRIOR_CANONICAL_ORDER: tuple[str, ...] = ("vidoseek", "phase1_vidore", "live_cs", "vimdoc")


def namespace_id(slug: str, item_id: str) -> str:
    """Prefix a native subset identifier with `<slug>::` to prevent cross-subset collisions."""
    return f"{slug}::{item_id}"


def normalize_doc_stem(value: str) -> str:
    """Normalize a document ID or filename into a lowercase separator-agnostic stem."""
    raw = "" if value is None else str(value)
    leaf = raw.strip().replace("\\", "/").rsplit("/", 1)[-1]
    if not leaf:
        return ""
    stem = re.sub(r"\.(?:pdf|png|jpe?g|tiff?|webp)$", "", leaf, flags=re.IGNORECASE)
    normalized = re.sub(r"[\W_]+", "_", stem.lower()).strip("_")
    return normalized if normalized else stem.lower()


def normalize_query_text(text: str) -> str:
    """Normalize query text per spec §2.5.1 for exact and token-Jaccard matching."""
    raw = "" if text is None else str(text)
    return re.sub(r"\W+", " ", raw.lower()).strip()


def token_jaccard(a: str, b: str) -> float:
    """Compute Jaccard similarity over unique normalized query tokens."""
    tokens_a = set(normalize_query_text(a).split())
    tokens_b = set(normalize_query_text(b).split())
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


def _queries_collide(
    q_a: str,
    q_b: str,
    *,
    jaccard_threshold: float,
    min_jaccard_tokens: int,
) -> tuple[bool, str, float]:
    """Return `(collided, reason, jaccard)` for two query strings."""
    norm_a = normalize_query_text(q_a)
    norm_b = normalize_query_text(q_b)
    if not norm_a or not norm_b:
        return False, "", 0.0
    if norm_a == norm_b:
        return True, "exact_normalized_query", 1.0
    tokens_a = set(norm_a.split())
    tokens_b = set(norm_b.split())
    jaccard = len(tokens_a & tokens_b) / len(tokens_a | tokens_b)
    if (
        len(tokens_a) >= min_jaccard_tokens
        and len(tokens_b) >= min_jaccard_tokens
        and jaccard >= jaccard_threshold
    ):
        return True, "token_jaccard", float(jaccard)
    return False, "", float(jaccard)


def assert_label_free_hf_path(path_or_url: str) -> str:
    """Validate that an HF dataset subpath or URL is strictly label-free (never `qrels` or `docs`)."""
    text = "" if path_or_url is None else str(path_or_url).strip()
    if not text:
        raise ValueError("Hugging Face path or URL must be non-empty")
    lower = text.lower()
    if "qrel" in lower:
        raise ValueError(f"Refusing label-bearing Hugging Face path/URL: {path_or_url!r}")
    if ".." in text.split("/"):
        raise ValueError(f"Refusing path traversal in Hugging Face path/URL: {path_or_url!r}")
    if not (lower.startswith("http://") or lower.startswith("https://")):
        top = lower.split("/", 1)[0]
        if top not in ALLOWED_HF_SUBDIRS:
            raise ValueError(
                f"Hugging Face subpath {path_or_url!r} outside allow-list {sorted(ALLOWED_HF_SUBDIRS)}"
            )
    else:
        if "/docs/" in lower or lower.endswith("/docs"):
            raise ValueError(f"Refusing V2 docs summary URL: {path_or_url!r}")
    return text


def build_hf_tree_url(repo_id: str, revision: str, subdir: str) -> str:
    """Construct a label-free Hugging Face tree API URL for an allow-listed subdirectory."""
    clean_subdir = assert_label_free_hf_path(subdir).strip("/")
    if clean_subdir not in ALLOWED_HF_SUBDIRS:
        raise ValueError(f"Unsupported HF tree subdir {subdir!r}")
    url = f"https://huggingface.co/api/datasets/{repo_id}/tree/{revision}/{clean_subdir}"
    return assert_label_free_hf_path(url)


def build_hf_resolve_url(repo_id: str, revision: str, rel_path: str) -> str:
    """Construct a label-free Hugging Face file resolve URL for an allow-listed parquet file."""
    clean_rel = assert_label_free_hf_path(rel_path).lstrip("/")
    if not clean_rel.lower().endswith(".parquet"):
        raise ValueError(f"Expected .parquet file path, got {rel_path!r}")
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/{revision}/{clean_rel}"
    return assert_label_free_hf_path(url)


def sanitize_query_rows(
    rows: Sequence[dict[str, Any]],
    *,
    version: str,
) -> list[dict[str, str]]:
    """Keep strictly `{query_id, query, language}` for English queries; strip all forbidden fields."""
    if version not in {"v2", "v3"}:
        raise ValueError(f"Unsupported dataset version: {version!r}")

    cleaned: list[dict[str, str]] = []
    seen_qids: set[str] = set()
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"Query row {idx} must be a dict, got {type(row).__name__}")

        if version == "v2":
            raw_qid = row["query-id"] if "query-id" in row else row.get("query_id")
        else:
            raw_qid = row.get("query_id")
        qid = "" if raw_qid is None else str(raw_qid).strip()
        if not qid:
            raise ValueError(f"Query row {idx} has missing or empty query_id")

        raw_query = row.get("query")
        qtext = "" if raw_query is None else str(raw_query).strip()
        if not qtext:
            raise ValueError(f"Query {qid!r} has missing or empty query text")

        if "language" in row:
            raw_lang = row["language"]
            if raw_lang is None:
                continue
            lang = str(raw_lang).strip().lower()
            if lang not in ENGLISH_LANGUAGE_TAGS:
                continue
        else:
            lang = "english"

        if qid in seen_qids:
            raise ValueError(f"Duplicate query_id after language filtering: {qid!r}")
        seen_qids.add(qid)
        cleaned.append({"query_id": qid, "query": qtext, "language": lang})
    return cleaned


def _extract_image_sha256(row: dict[str, Any], corpus_id: str) -> str:
    """Compute SHA-256 of raw image bytes or validate precomputed `image_sha256`."""
    raw_img = row.get("image")
    if raw_img is not None:
        if isinstance(raw_img, dict):
            raw_bytes = raw_img.get("bytes")
        elif isinstance(raw_img, (bytes, bytearray, memoryview)):
            raw_bytes = bytes(raw_img)
        else:
            raise ValueError(
                f"Corpus row {corpus_id!r} has unsupported image type {type(raw_img).__name__}"
            )
        if not isinstance(raw_bytes, (bytes, bytearray, memoryview)) or len(raw_bytes) == 0:
            raise ValueError(f"Corpus row {corpus_id!r} has missing or empty image bytes")
        return hashlib.sha256(bytes(raw_bytes)).hexdigest()

    if "image_sha256" in row and row["image_sha256"] is not None:
        digest = str(row["image_sha256"]).strip().lower()
        if not digest:
            raise ValueError(f"Corpus row {corpus_id!r} has empty image_sha256")
        return digest

    raise ValueError(f"Corpus row {corpus_id!r} missing 'image' bytes and 'image_sha256'")


def sanitize_corpus_rows(
    rows: Sequence[dict[str, Any]],
    *,
    version: str,
) -> list[dict[str, Any]]:
    """Keep strictly `{corpus_id, doc_id, image_sha256}` without raw bytes or forbidden fields."""
    if version not in {"v2", "v3"}:
        raise ValueError(f"Unsupported dataset version: {version!r}")

    cleaned: list[dict[str, Any]] = []
    seen_cids: set[str] = set()
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"Corpus row {idx} must be a dict, got {type(row).__name__}")

        if version == "v2":
            raw_cid = row["corpus-id"] if "corpus-id" in row else row.get("corpus_id")
            raw_did = row["doc-id"] if "doc-id" in row else row.get("doc_id")
        else:
            raw_cid = row.get("corpus_id")
            raw_did = row.get("doc_id")

        cid = "" if raw_cid is None else str(raw_cid).strip()
        if not cid:
            raise ValueError(f"Corpus row {idx} has missing or empty corpus_id")
        if cid in seen_cids:
            raise ValueError(f"Duplicate corpus_id: {cid!r}")
        seen_cids.add(cid)

        did = "" if raw_did is None else str(raw_did).strip()
        if not did:
            raise ValueError(f"Corpus row {cid!r} has missing or empty doc_id")

        image_sha256 = _extract_image_sha256(row, cid)
        cleaned.append({"corpus_id": cid, "doc_id": did, "image_sha256": image_sha256})
    return cleaned


def _validate_sanitized_inputs(
    confirmation_corpora: dict[str, list[dict[str, Any]]],
    confirmation_queries: dict[str, list[dict[str, str]]],
) -> list[str]:
    """Validate slug alignment and strict allow-list hygiene before auditing."""
    if not confirmation_corpora or set(confirmation_corpora.keys()) != set(confirmation_queries.keys()):
        raise ValueError(
            "confirmation_corpora and confirmation_queries must share the same non-empty subset keys"
        )

    ordered_slugs = [s for s in CONFIRMATION_SPECS if s in confirmation_corpora]
    ordered_slugs.extend(sorted(set(confirmation_corpora) - set(ordered_slugs)))

    for slug in ordered_slugs:
        seen_cids: set[str] = set()
        for row in confirmation_corpora[slug]:
            keys = set(row.keys())
            forbidden = keys & FORBIDDEN_FIELDS
            if forbidden:
                raise ValueError(f"Forbidden fields in {slug} corpus row: {sorted(forbidden)}")
            extra = keys - ALLOWED_CORPUS_FIELDS
            if extra:
                raise ValueError(f"Disallowed fields in {slug} corpus row: {sorted(extra)}")
            cid = str(row.get("corpus_id", "")).strip()
            did = str(row.get("doc_id", "")).strip()
            if not cid or not did:
                raise ValueError(f"Empty corpus_id or doc_id in {slug} corpus")
            if cid in seen_cids:
                raise ValueError(f"Duplicate corpus_id {cid!r} in {slug}")
            seen_cids.add(cid)

        seen_qids: set[str] = set()
        for row in confirmation_queries[slug]:
            keys = set(row.keys())
            forbidden = keys & FORBIDDEN_FIELDS
            if forbidden:
                raise ValueError(f"Forbidden fields in {slug} query row: {sorted(forbidden)}")
            extra = keys - ALLOWED_QUERY_FIELDS
            if extra:
                raise ValueError(f"Disallowed fields in {slug} query row: {sorted(extra)}")
            qid = str(row.get("query_id", "")).strip()
            qtext = str(row.get("query", "")).strip()
            if not qid or not qtext:
                raise ValueError(f"Empty query_id or query in {slug} queries")
            if qid in seen_qids:
                raise ValueError(f"Duplicate query_id {qid!r} in {slug}")
            seen_qids.add(qid)

    return ordered_slugs


def _extract_prior_query_texts(raw_queries: Any) -> list[str]:
    """Extract raw query text strings from a list, dict, or query-dict sequence."""
    if raw_queries is None:
        return []
    if isinstance(raw_queries, dict):
        items: Iterable[Any] = raw_queries.values()
    else:
        items = raw_queries

    texts: list[str] = []
    for entry in items:
        if isinstance(entry, str):
            text = entry.strip()
        elif isinstance(entry, dict):
            text = str(entry.get("query", entry.get("text", "")) or "").strip()
        elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
            text = str(entry[1] or "").strip()
        else:
            text = ""
        if text:
            texts.append(text)
    return texts


def _prepare_prior_index(
    prior_name: str,
    ref: dict[str, Any] | None,
    *,
    min_jaccard_tokens: int,
) -> dict[str, Any]:
    """Normalize a single prior dataset reference into collision-lookup structures."""
    if not ref:
        return {
            "available": False,
            "doc_stems": {},
            "image_shas": set(),
            "norm_queries": {},
            "jaccard_queries": [],
            "scope": {
                "available": False,
                "doc_ids_checked": 0,
                "queries_checked": 0,
                "image_sha256_checked": False,
                "image_sha256_count": 0,
                "source": "not_provided",
            },
        }

    doc_ids = [str(d).strip() for d in ref.get("doc_ids", []) if str(d).strip()]
    query_texts = _extract_prior_query_texts(ref.get("queries", []))
    raw_shas = ref.get(
        "image_sha256s",
        ref.get("image_sha256", ref.get("image_hashes", [])),
    )
    image_shas = {str(h).strip().lower() for h in (raw_shas or []) if str(h).strip()}

    has_content = bool(doc_ids or query_texts or image_shas)
    available = bool(ref["available"]) if "available" in ref else has_content
    if not available:
        return {
            "available": False,
            "doc_stems": {},
            "image_shas": set(),
            "norm_queries": {},
            "jaccard_queries": [],
            "scope": {
                "available": False,
                "doc_ids_checked": 0,
                "queries_checked": 0,
                "image_sha256_checked": False,
                "image_sha256_count": 0,
                "source": ref.get("source", f"{prior_name}:unavailable"),
            },
        }

    doc_stems: dict[str, str] = {}
    for did in doc_ids:
        stem = normalize_doc_stem(did)
        if stem and stem not in doc_stems:
            doc_stems[stem] = did

    norm_queries: dict[str, str] = {}
    jaccard_queries: list[tuple[str, set[str]]] = []
    for qtext in query_texts:
        norm_q = normalize_query_text(qtext)
        if not norm_q:
            continue
        if norm_q not in norm_queries:
            norm_queries[norm_q] = qtext
        tokens = set(norm_q.split())
        if len(tokens) >= min_jaccard_tokens:
            jaccard_queries.append((qtext, tokens))

    image_sha256_checked = (
        bool(ref["image_sha256_checked"])
        if "image_sha256_checked" in ref
        else bool(image_shas)
    )
    return {
        "available": True,
        "doc_stems": doc_stems,
        "image_shas": image_shas,
        "norm_queries": norm_queries,
        "jaccard_queries": jaccard_queries,
        "scope": {
            "available": True,
            "doc_ids_checked": len(doc_stems),
            "queries_checked": len(query_texts),
            "image_sha256_checked": image_sha256_checked,
            "image_sha256_count": len(image_shas),
            "source": ref.get("source", prior_name),
        },
    }


def _check_prior_collisions(
    slug: str,
    corpus_rows: list[dict[str, Any]],
    query_rows: list[dict[str, str]],
    prior_name: str,
    prior_idx: dict[str, Any],
    *,
    jaccard_threshold: float,
    min_jaccard_tokens: int,
    excluded_docs: set[str],
    excluded_queries: set[str],
    collisions_out: list[dict[str, Any]],
) -> None:
    """Detect collisions between one confirmation subset and one prior reference."""
    if not prior_idx["available"]:
        return

    prior_stems: dict[str, str] = prior_idx["doc_stems"]
    prior_shas: set[str] = prior_idx["image_shas"]
    prior_norm_q: dict[str, str] = prior_idx["norm_queries"]
    prior_jac_q: list[tuple[str, set[str]]] = prior_idx["jaccard_queries"]

    seen_doc_collisions: set[str] = set()
    for row in corpus_rows:
        did = str(row["doc_id"])
        cid = str(row["corpus_id"])
        stem = normalize_doc_stem(did)
        if stem and stem in prior_stems and did not in seen_doc_collisions:
            seen_doc_collisions.add(did)
            excluded_docs.add(did)
            collisions_out.append(
                {
                    "prior_dataset": prior_name,
                    "confirmation_slug": slug,
                    "collision_type": "doc_id_stem",
                    "confirmation_doc_id": did,
                    "normalized_stem": stem,
                    "prior_match": prior_stems[stem],
                    "action": "excluded_from_confirmation_only",
                }
            )
        img_sha = str(row.get("image_sha256") or "").strip().lower()
        if img_sha and img_sha in prior_shas:
            excluded_docs.add(did)
            collisions_out.append(
                {
                    "prior_dataset": prior_name,
                    "confirmation_slug": slug,
                    "collision_type": "image_sha256",
                    "confirmation_corpus_id": cid,
                    "confirmation_doc_id": did,
                    "image_sha256": img_sha,
                    "action": "excluded_from_confirmation_only",
                }
            )

    for qrow in query_rows:
        qid = qrow["query_id"]
        qtext = qrow["query"]
        norm_q = normalize_query_text(qtext)
        if not norm_q:
            continue
        if norm_q in prior_norm_q:
            excluded_queries.add(qid)
            collisions_out.append(
                {
                    "prior_dataset": prior_name,
                    "confirmation_slug": slug,
                    "collision_type": "exact_normalized_query",
                    "confirmation_query_id": qid,
                    "prior_match": prior_norm_q[norm_q],
                    "jaccard": 1.0,
                    "action": "excluded_from_confirmation_only",
                }
            )
            continue

        q_tokens = set(norm_q.split())
        if len(q_tokens) < min_jaccard_tokens:
            continue
        best_jac = 0.0
        best_prior_q = ""
        for pq_text, pq_tokens in prior_jac_q:
            jac = len(q_tokens & pq_tokens) / len(q_tokens | pq_tokens)
            if jac >= jaccard_threshold and jac > best_jac:
                best_jac = jac
                best_prior_q = pq_text
        if best_prior_q:
            excluded_queries.add(qid)
            collisions_out.append(
                {
                    "prior_dataset": prior_name,
                    "confirmation_slug": slug,
                    "collision_type": "token_jaccard",
                    "confirmation_query_id": qid,
                    "prior_match": best_prior_q,
                    "jaccard": float(best_jac),
                    "action": "excluded_from_confirmation_only",
                }
            )


def run_overlap_audit(
    confirmation_corpora: dict[str, list[dict[str, Any]]],
    confirmation_queries: dict[str, list[dict[str, str]]],
    prior_references: dict[str, dict[str, Any]],
    *,
    jaccard_threshold: float = 0.85,
    min_jaccard_tokens: int = 4,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Audit label-free confirmation datasets against prior references and each other."""
    if not (0.0 < jaccard_threshold <= 1.0):
        raise ValueError(f"jaccard_threshold must be in (0, 1], got {jaccard_threshold}")
    if min_jaccard_tokens < 1:
        raise ValueError(f"min_jaccard_tokens must be >= 1, got {min_jaccard_tokens}")

    slugs = _validate_sanitized_inputs(confirmation_corpora, confirmation_queries)

    prior_names = list(PRIOR_CANONICAL_ORDER)
    prior_names.extend(sorted(set(prior_references.keys()) - set(prior_names)))
    prior_indices = {
        name: _prepare_prior_index(
            name,
            prior_references.get(name),
            min_jaccard_tokens=min_jaccard_tokens,
        )
        for name in prior_names
    }

    excluded_docs_by_slug: dict[str, set[str]] = {s: set() for s in slugs}
    excluded_queries_by_slug: dict[str, set[str]] = {s: set() for s in slugs}
    prior_collisions: list[dict[str, Any]] = []

    for slug in slugs:
        for prior_name in prior_names:
            _check_prior_collisions(
                slug,
                confirmation_corpora[slug],
                confirmation_queries[slug],
                prior_name,
                prior_indices[prior_name],
                jaccard_threshold=jaccard_threshold,
                min_jaccard_tokens=min_jaccard_tokens,
                excluded_docs=excluded_docs_by_slug[slug],
                excluded_queries=excluded_queries_by_slug[slug],
                collisions_out=prior_collisions,
            )

    doc_stems_by_slug: dict[str, dict[str, set[str]]] = {}
    pages_by_sha_by_slug: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for slug in slugs:
        stem_map: dict[str, set[str]] = {}
        sha_map: dict[str, list[dict[str, Any]]] = {}
        for row in confirmation_corpora[slug]:
            did = str(row["doc_id"])
            stem = normalize_doc_stem(did)
            if stem:
                stem_map.setdefault(stem, set()).add(did)
            img_sha = str(row.get("image_sha256") or "").strip().lower()
            if img_sha:
                sha_map.setdefault(img_sha, []).append(row)
        doc_stems_by_slug[slug] = stem_map
        pages_by_sha_by_slug[slug] = sha_map

    pairwise_collisions: list[dict[str, Any]] = []
    for slug_a, slug_b in combinations(slugs, 2):
        for stem in sorted(set(doc_stems_by_slug[slug_a]) & set(doc_stems_by_slug[slug_b])):
            docs_a = sorted(doc_stems_by_slug[slug_a][stem])
            docs_b = sorted(doc_stems_by_slug[slug_b][stem])
            excluded_docs_by_slug[slug_a].update(docs_a)
            excluded_docs_by_slug[slug_b].update(docs_b)
            pairwise_collisions.append(
                {
                    "slug_a": slug_a,
                    "slug_b": slug_b,
                    "collision_type": "doc_id_stem",
                    "normalized_stem": stem,
                    "a_doc_ids": docs_a,
                    "b_doc_ids": docs_b,
                    "action": "excluded_from_both_confirmation_subsets",
                }
            )

        for img_sha in sorted(set(pages_by_sha_by_slug[slug_a]) & set(pages_by_sha_by_slug[slug_b])):
            rows_a = pages_by_sha_by_slug[slug_a][img_sha]
            rows_b = pages_by_sha_by_slug[slug_b][img_sha]
            docs_a = sorted({str(r["doc_id"]) for r in rows_a})
            docs_b = sorted({str(r["doc_id"]) for r in rows_b})
            excluded_docs_by_slug[slug_a].update(docs_a)
            excluded_docs_by_slug[slug_b].update(docs_b)
            pairwise_collisions.append(
                {
                    "slug_a": slug_a,
                    "slug_b": slug_b,
                    "collision_type": "image_sha256",
                    "image_sha256": img_sha,
                    "a_corpus_ids": sorted(str(r["corpus_id"]) for r in rows_a),
                    "b_corpus_ids": sorted(str(r["corpus_id"]) for r in rows_b),
                    "a_doc_ids": docs_a,
                    "b_doc_ids": docs_b,
                    "action": "excluded_from_both_confirmation_subsets",
                }
            )

        for qa in confirmation_queries[slug_a]:
            for qb in confirmation_queries[slug_b]:
                collided, reason, jac = _queries_collide(
                    qa["query"],
                    qb["query"],
                    jaccard_threshold=jaccard_threshold,
                    min_jaccard_tokens=min_jaccard_tokens,
                )
                if collided:
                    excluded_queries_by_slug[slug_a].add(qa["query_id"])
                    excluded_queries_by_slug[slug_b].add(qb["query_id"])
                    pairwise_collisions.append(
                        {
                            "slug_a": slug_a,
                            "slug_b": slug_b,
                            "collision_type": reason,
                            "a_query_id": qa["query_id"],
                            "b_query_id": qb["query_id"],
                            "jaccard": float(jac),
                            "action": "excluded_from_both_confirmation_subsets",
                        }
                    )

    excluded_doc_ids: dict[str, list[str]] = {}
    excluded_page_ids: dict[str, list[str]] = {}
    excluded_query_ids: dict[str, list[str]] = {}
    per_subset_summary: dict[str, dict[str, int]] = {}
    manifest_subsets: dict[str, dict[str, Any]] = {}
    total_locked_queries = 0

    for slug in slugs:
        ex_docs = excluded_docs_by_slug[slug]
        ex_queries = excluded_queries_by_slug[slug]
        ex_pages = sorted(
            str(row["corpus_id"])
            for row in confirmation_corpora[slug]
            if str(row["doc_id"]) in ex_docs
        )
        excluded_doc_ids[slug] = sorted(ex_docs)
        excluded_page_ids[slug] = ex_pages
        excluded_query_ids[slug] = sorted(ex_queries)

        raw_docs = {str(row["doc_id"]) for row in confirmation_corpora[slug]}
        raw_doc_count = len(raw_docs)
        locked_doc_count = len(raw_docs - ex_docs)
        raw_page_count = len(confirmation_corpora[slug])
        locked_page_count = raw_page_count - len(ex_pages)

        kept_queries = sorted(
            (q for q in confirmation_queries[slug] if q["query_id"] not in ex_queries),
            key=lambda q: q["query_id"].encode("utf-8"),
        )
        raw_query_count = len(confirmation_queries[slug])
        locked_query_count = len(kept_queries)
        total_locked_queries += locked_query_count

        per_subset_summary[slug] = {
            "raw_doc_count": raw_doc_count,
            "excluded_doc_count": len(excluded_doc_ids[slug]),
            "locked_doc_count": locked_doc_count,
            "raw_page_count": raw_page_count,
            "excluded_page_count": len(ex_pages),
            "locked_page_count": locked_page_count,
            "raw_query_count": raw_query_count,
            "excluded_query_count": len(excluded_query_ids[slug]),
            "locked_query_count": locked_query_count,
        }

        spec = CONFIRMATION_SPECS.get(
            slug,
            {"repo_id": slug, "revision": "", "version": "", "text_source": ""},
        )
        manifest_subsets[slug] = {
            "repo_id": spec["repo_id"],
            "revision": spec["revision"],
            "version": spec["version"],
            "text_source": spec["text_source"],
            "raw_query_count": raw_query_count,
            "locked_query_count": locked_query_count,
            "raw_doc_count": raw_doc_count,
            "locked_doc_count": locked_doc_count,
            "raw_page_count": raw_page_count,
            "locked_page_count": locked_page_count,
            "excluded_doc_ids": excluded_doc_ids[slug],
            "excluded_page_ids": ex_pages,
            "excluded_query_ids": excluded_query_ids[slug],
            "queries": [
                {
                    "query_id": q["query_id"],
                    "namespaced_query_id": namespace_id(slug, q["query_id"]),
                    "query": q["query"],
                    "language": q.get("language", "english"),
                }
                for q in kept_queries
            ],
        }

    overlap_audit_payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "qrels_read": False,
        "jaccard_threshold": float(jaccard_threshold),
        "min_jaccard_tokens": int(min_jaccard_tokens),
        "audit_scope": {name: prior_indices[name]["scope"] for name in prior_names},
        "confirmation_specs": {
            slug: dict(
                CONFIRMATION_SPECS.get(
                    slug,
                    {"repo_id": slug, "revision": "", "version": "", "text_source": ""},
                )
            )
            for slug in slugs
        },
        "prior_collisions": prior_collisions,
        "pairwise_confirmation_collisions": pairwise_collisions,
        "excluded_doc_ids": excluded_doc_ids,
        "excluded_page_ids": excluded_page_ids,
        "excluded_query_ids": excluded_query_ids,
        "summary_counts": {
            "prior_collision_count": len(prior_collisions),
            "pairwise_collision_count": len(pairwise_collisions),
            "total_excluded_docs": sum(len(v) for v in excluded_doc_ids.values()),
            "total_excluded_pages": sum(len(v) for v in excluded_page_ids.values()),
            "total_excluded_queries": sum(len(v) for v in excluded_query_ids.values()),
            "per_subset": per_subset_summary,
        },
    }

    locked_queries_manifest_payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "qrels_read": False,
        "subsets": manifest_subsets,
        "total_locked_queries": total_locked_queries,
    }
    return overlap_audit_payload, locked_queries_manifest_payload


def _find_repo_root(start: Path) -> Path:
    """Locate the current worktree/checkout root containing `docs/reports/tasks/qpaf-qarf-multiseed-20261209`."""
    for candidate in (start, *start.parents):
        if (candidate / "docs" / "reports" / "tasks" / "qpaf-qarf-multiseed-20261209").is_dir():
            return candidate
    return start.parent


def _find_data_root(repo_root: Path) -> Path:
    """Locate root containing `data/raw/vidoseek-e91a92b/vidoseek.json` (main checkout for worktrees)."""
    for candidate in (repo_root, *repo_root.parents):
        if (candidate / "data" / "raw" / "vidoseek-e91a92b" / "vidoseek.json").is_file():
            return candidate
    return repo_root


def _fetch_hf_parquet_subdir(
    repo_id: str,
    revision: str,
    subdir: str,
    target_dir: Path,
) -> list[Path]:
    """Download parquet shards from an allow-listed HF subdir (never `qrels` or `docs`)."""
    import requests

    tree_url = build_hf_tree_url(repo_id, revision, subdir)
    resp = requests.get(tree_url, timeout=(20, 60))
    resp.raise_for_status()
    entries = resp.json()
    shard_paths = sorted(
        item["path"]
        for item in entries
        if isinstance(item, dict)
        and isinstance(item.get("path"), str)
        and item["path"].startswith(f"{subdir}/")
        and item["path"].endswith(".parquet")
    )
    if not shard_paths:
        raise ValueError(f"No parquet shards found under {tree_url}")

    target_dir.mkdir(parents=True, exist_ok=True)
    local_files: list[Path] = []
    for rel_path in shard_paths:
        url = build_hf_resolve_url(repo_id, revision, rel_path)
        dest = target_dir / Path(rel_path).name
        if not dest.is_file() or dest.stat().st_size == 0:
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


def _read_parquet_allow_listed_rows(
    shard_paths: Sequence[Path],
    candidate_columns: Sequence[str],
    *,
    batch_size: int = 128,
) -> list[dict[str, Any]]:
    """Stream only allow-listed columns present in each parquet shard."""
    import pyarrow.parquet as pq

    rows: list[dict[str, Any]] = []
    for shard in shard_paths:
        pf = pq.ParquetFile(shard)
        schema_names = set(pf.schema_arrow.names)
        selected = [col for col in candidate_columns if col in schema_names]
        if not selected:
            raise ValueError(
                f"Parquet {shard} lacks any expected columns from {list(candidate_columns)}; "
                f"found {sorted(schema_names)}"
            )
        for batch in pf.iter_batches(batch_size=batch_size, columns=selected):
            rows.extend(batch.to_pylist())
    return rows


def fetch_confirmation_subset_from_hf(
    slug: str,
    spec: dict[str, str],
    download_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Download and allow-list-sanitize corpus & queries for one confirmation subset."""
    repo_id = spec["repo_id"]
    revision = spec["revision"]
    version = spec["version"]
    subset_root = download_dir / slug / revision

    query_shards = _fetch_hf_parquet_subdir(repo_id, revision, "queries", subset_root / "queries")
    raw_queries = _read_parquet_allow_listed_rows(
        query_shards,
        ("query_id", "query-id", "query", "language"),
        batch_size=512,
    )
    clean_queries = sanitize_query_rows(raw_queries, version=version)

    corpus_shards = _fetch_hf_parquet_subdir(repo_id, revision, "corpus", subset_root / "corpus")
    clean_corpus: list[dict[str, Any]] = []
    import pyarrow.parquet as pq

    for shard in corpus_shards:
        pf = pq.ParquetFile(shard)
        schema_names = set(pf.schema_arrow.names)
        selected = [
            col
            for col in ("corpus_id", "corpus-id", "doc_id", "doc-id", "image")
            if col in schema_names
        ]
        if not selected:
            raise ValueError(f"Corpus parquet {shard} lacks expected allow-list columns")
        for batch in pf.iter_batches(batch_size=64, columns=selected):
            clean_corpus.extend(sanitize_corpus_rows(batch.to_pylist(), version=version))

    return clean_corpus, clean_queries


def _load_vidoseek_prior(data_root: Path, repo_root: Path) -> dict[str, Any]:
    """Load ViDoSeek doc IDs, queries, and M2.6 image SHA-256 hashes."""
    doc_ids: set[str] = set()
    queries: list[str] = []
    image_shas: set[str] = set()
    sources: list[str] = []

    vidoseek_json = data_root / "data" / "raw" / "vidoseek-e91a92b" / "vidoseek.json"
    if vidoseek_json.is_file():
        payload = json.loads(vidoseek_json.read_text(encoding="utf-8"))
        for ex in payload.get("examples", []):
            if not isinstance(ex, dict):
                continue
            q = str(ex.get("query") or "").strip()
            if q:
                queries.append(q)
            fname = str((ex.get("meta_info") or {}).get("file_name") or "").strip()
            if fname:
                doc_ids.add(fname)
        sources.append(str(vidoseek_json))

    split_manifest = (
        repo_root
        / "docs"
        / "reports"
        / "tasks"
        / "qpaf-controlled-ablation-20261209"
        / "evidence"
        / "vidoseek-clean-split-manifest.json"
    )
    if not split_manifest.is_file():
        split_manifest = (
            data_root
            / "docs"
            / "reports"
            / "tasks"
            / "qpaf-controlled-ablation-20261209"
            / "evidence"
            / "vidoseek-clean-split-manifest.json"
        )
    if split_manifest.is_file():
        manifest = json.loads(split_manifest.read_text(encoding="utf-8"))
        doc_ids.update(str(v).strip() for v in manifest.get("doc_of_query", {}).values() if str(v).strip())
        sources.append(str(split_manifest))

    page_hashes_csv = (
        data_root
        / "results"
        / "m2.6"
        / "RUN-QPAF-M2_6-FULL-OCR-001-20261019T135838Z-A01"
        / "output"
        / "page_hashes.csv"
    )
    if page_hashes_csv.is_file():
        with page_hashes_csv.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                did = str(row.get("document_id") or "").strip()
                if did:
                    doc_ids.add(did)
                img_sha = str(row.get("image_sha256") or "").strip().lower()
                if img_sha:
                    image_shas.add(img_sha)
        sources.append(str(page_hashes_csv))

    return {
        "available": bool(sources),
        "doc_ids": sorted(doc_ids),
        "queries": queries,
        "image_sha256s": sorted(image_shas),
        "image_sha256_checked": bool(image_shas),
        "source": sources if sources else "missing",
    }


def _load_phase1_vidore_prior(prior_cache_root: Path, repo_root: Path) -> dict[str, Any]:
    """Load Phase-1 ViDoRe V3 (`hr`, `pharmaceuticals`, `industrial`) docs & queries."""
    doc_ids: set[str] = set()
    queries: list[str] = []
    sources: list[str] = []

    vidore_run_dir = prior_cache_root / "vidore_run"
    for slug in ("hr", "pharmaceuticals", "industrial"):
        slug_dir = vidore_run_dir / slug
        p2d_path = slug_dir / "page_to_doc.json"
        if p2d_path.is_file():
            p2d = json.loads(p2d_path.read_text(encoding="utf-8"))
            if isinstance(p2d, dict):
                doc_ids.update(str(v).strip() for v in p2d.values() if str(v).strip())
                sources.append(str(p2d_path))

        loaded_slug_queries = False
        q_path = slug_dir / "queries.json"
        if q_path.is_file():
            q_payload = json.loads(q_path.read_text(encoding="utf-8"))
            raw_q = q_payload.get("queries") if isinstance(q_payload, dict) else q_payload
            extracted = _extract_prior_query_texts(raw_q)
            if extracted:
                queries.extend(extracted)
                loaded_slug_queries = True
                sources.append(str(q_path))

        pack_path = slug_dir / "dataset_pack.json"
        if not loaded_slug_queries and pack_path.is_file():
            pack = json.loads(pack_path.read_text(encoding="utf-8"))
            extracted = _extract_prior_query_texts(pack.get("queries"))
            if extracted:
                queries.extend(extracted)
                sources.append(str(pack_path))

    if not doc_ids and not queries:
        manifest_fallback = (
            repo_root
            / "docs"
            / "reports"
            / "tasks"
            / "qpaf-controlled-ablation-20261209"
            / "evidence"
            / "vidore-queries-manifest.json"
        )
        return {
            "available": False,
            "doc_ids": [],
            "queries": [],
            "image_sha256s": [],
            "image_sha256_checked": False,
            "source": (
                f"cache_missing (metadata fallback only: {manifest_fallback})"
                if manifest_fallback.is_file()
                else "cache_missing"
            ),
        }

    return {
        "available": True,
        "doc_ids": sorted(doc_ids),
        "queries": queries,
        "image_sha256s": [],
        "image_sha256_checked": False,
        "source": sources,
    }


def _load_live_cs_prior(
    download_dir: Path,
    *,
    include_live_cs: bool,
    live_cs_queries_json: Path | None,
) -> dict[str, Any]:
    """Load Live ViDoRe V3 `computer_science` doc IDs and English queries."""
    if live_cs_queries_json is not None:
        payload = json.loads(live_cs_queries_json.read_text(encoding="utf-8"))
        doc_ids: set[str] = set()
        if isinstance(payload, dict):
            doc_ids.update(str(d).strip() for d in payload.get("doc_ids", []) if str(d).strip())
            if isinstance(payload.get("page_to_doc"), dict):
                doc_ids.update(
                    str(v).strip() for v in payload["page_to_doc"].values() if str(v).strip()
                )
            queries = _extract_prior_query_texts(payload.get("queries", []))
        else:
            queries = _extract_prior_query_texts(payload)
        return {
            "available": bool(doc_ids or queries),
            "doc_ids": sorted(doc_ids),
            "queries": queries,
            "image_sha256s": [],
            "image_sha256_checked": False,
            "source": str(live_cs_queries_json),
        }

    if not include_live_cs:
        return {
            "available": False,
            "doc_ids": [],
            "queries": [],
            "image_sha256s": [],
            "image_sha256_checked": False,
            "source": "disabled_by_flag",
        }

    repo_id = LIVE_CS_SPEC["repo_id"]
    revision = LIVE_CS_SPEC["revision"]
    cs_root = download_dir / "live_cs" / revision

    doc_shards = _fetch_hf_parquet_subdir(
        repo_id, revision, "documents_metadata", cs_root / "documents_metadata"
    )
    doc_rows = _read_parquet_allow_listed_rows(
        doc_shards,
        ("doc_id", "doc-id", "document_id", "filename", "file_name"),
        batch_size=256,
    )
    doc_ids = {
        str(
            row.get("doc_id")
            or row.get("doc-id")
            or row.get("document_id")
            or row.get("filename")
            or row.get("file_name")
            or ""
        ).strip()
        for row in doc_rows
    }
    doc_ids.discard("")

    query_shards = _fetch_hf_parquet_subdir(repo_id, revision, "queries", cs_root / "queries")
    raw_queries = _read_parquet_allow_listed_rows(
        query_shards,
        ("query_id", "query-id", "query", "language"),
        batch_size=512,
    )
    clean_queries = sanitize_query_rows(raw_queries, version="v3")
    return {
        "available": True,
        "doc_ids": sorted(doc_ids),
        "queries": [q["query"] for q in clean_queries],
        "image_sha256s": [],
        "image_sha256_checked": False,
        "source": f"{repo_id}@{revision} (documents_metadata + queries)",
    }


def _load_vimdoc_prior(repo_root: Path, data_root: Path) -> dict[str, Any]:
    """Check committed ViMDoc manifest paths for any doc_id/query listing."""
    candidate_dirs = [
        repo_root / "evidence" / "revisions" / "a005-s1-001",
        data_root / "evidence" / "revisions" / "a005-s1-001",
    ]
    for base_dir in candidate_dirs:
        for fname in ("doc_manifest.json", "doc_ids.json", "docs.json"):
            candidate = base_dir / fname
            if candidate.is_file():
                payload = json.loads(candidate.read_text(encoding="utf-8"))
                doc_ids = payload.get("doc_ids", payload if isinstance(payload, list) else [])
                queries = _extract_prior_query_texts(
                    payload.get("queries", []) if isinstance(payload, dict) else []
                )
                if doc_ids or queries:
                    return {
                        "available": True,
                        "doc_ids": [str(d).strip() for d in doc_ids if str(d).strip()],
                        "queries": queries,
                        "image_sha256s": [],
                        "image_sha256_checked": False,
                        "source": str(candidate),
                    }
    return {
        "available": False,
        "doc_ids": [],
        "queries": [],
        "image_sha256s": [],
        "image_sha256_checked": False,
        "source": "evidence/revisions/a005-s1-001/ (no doc_id manifest committed)",
    }


def load_prior_references(
    *,
    data_root: Path,
    prior_cache_root: Path,
    repo_root: Path,
    download_dir: Path,
    include_live_cs: bool = True,
    live_cs_queries_json: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Load all available prior dataset metadata for label-free overlap auditing."""
    return {
        "vidoseek": _load_vidoseek_prior(data_root, repo_root),
        "phase1_vidore": _load_phase1_vidore_prior(prior_cache_root, repo_root),
        "live_cs": _load_live_cs_prior(
            download_dir,
            include_live_cs=include_live_cs,
            live_cs_queries_json=live_cs_queries_json,
        ),
        "vimdoc": _load_vimdoc_prior(repo_root, data_root),
    }


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write canonical UTF-8 JSON rejecting NaN/Inf."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{uuid.uuid4().hex}.tmp")
    raw = (
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    tmp.write_bytes(raw)
    os.replace(tmp, target)


def _build_arg_parser(repo_root: Path, data_root: Path) -> argparse.ArgumentParser:
    task_evidence = repo_root / "docs" / "reports" / "tasks" / "qpaf-qarf-multiseed-20261209" / "evidence"
    parser = argparse.ArgumentParser(
        description="Label-free allow-list schema sanitizer and pre-Stage-1 overlap auditor."
    )
    parser.add_argument("--data-root", type=Path, default=data_root)
    parser.add_argument(
        "--prior-cache-root",
        type=Path,
        default=data_root / ".cache" / "controlled-ablation-20261209",
    )
    parser.add_argument(
        "--download-dir",
        type=Path,
        default=data_root / ".cache" / "qpaf-qarf-multiseed-20261209" / "hf_audit",
    )
    parser.add_argument(
        "--out-audit",
        type=Path,
        default=task_evidence / "confirmation-overlap-audit.json",
    )
    parser.add_argument(
        "--out-manifest",
        type=Path,
        default=task_evidence / "confirmation-queries-manifest.json",
    )
    parser.add_argument(
        "--include-live-cs",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--live-cs-queries-json", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint: download allow-listed parquets, run overlap audit, and lock manifest."""
    repo_root = _find_repo_root(Path(__file__).resolve())
    data_root = _find_data_root(repo_root)
    args = _build_arg_parser(repo_root, data_root).parse_args(argv)

    confirmation_corpora: dict[str, list[dict[str, Any]]] = {}
    confirmation_queries: dict[str, list[dict[str, str]]] = {}
    for slug, spec in CONFIRMATION_SPECS.items():
        corpus_rows, query_rows = fetch_confirmation_subset_from_hf(
            slug,
            spec,
            args.download_dir,
        )
        confirmation_corpora[slug] = corpus_rows
        confirmation_queries[slug] = query_rows

    prior_refs = load_prior_references(
        data_root=args.data_root,
        prior_cache_root=args.prior_cache_root,
        repo_root=repo_root,
        download_dir=args.download_dir,
        include_live_cs=args.include_live_cs,
        live_cs_queries_json=args.live_cs_queries_json,
    )

    audit_payload, manifest_payload = run_overlap_audit(
        confirmation_corpora,
        confirmation_queries,
        prior_refs,
    )
    _write_json_atomic(args.out_audit, audit_payload)
    _write_json_atomic(args.out_manifest, manifest_payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
