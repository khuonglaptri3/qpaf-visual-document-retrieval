"""Label-free allow-list schema sanitizer and 3-layer overlap auditor for live EN->FR sets."""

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
from urllib.parse import unquote, urlsplit

SCHEMA_VERSION = "1.0"

LIVE_SPECS: dict[str, dict[str, str]] = {
    "physics": {
        "dataset": "vidore/vidore_v3_physics",
        "revision": "a0de276f515acc044b72cae8de53a44bb5a8f1f5",
        "doc_language": "french",
        "doc_type": "slides",
        "text_source": "markdown",
        "version": "v3",
    },
    "energy": {
        "dataset": "vidore/vidore_v3_energy",
        "revision": "caec06d3c73434d635f710f93bcd898331c59f20",
        "doc_language": "french",
        "doc_type": "report",
        "text_source": "markdown",
        "version": "v3",
    },
}

LIVE_CS_SPEC: dict[str, str] = {
    "dataset": "vidore/vidore_v3_computer_science",
    "revision": "d5cc75883d92e294f0c0fc2662551c9708a06ebc",
}

MUC3_CONFIRMATION_SPECS: dict[str, dict[str, str]] = {
    "finance_en": {
        "dataset": "vidore/vidore_v3_finance_en",
        "revision": "7f432c176d82e27546501ad8064a713ac3071809",
    },
    "biomedical": {
        "dataset": "vidore/biomedical_lectures_eng_v2",
        "revision": "e82eb2f3e9f701688e6f3ba41fffad68c5b3b5fa",
    },
    "esg": {
        "dataset": "vidore/esg_reports_eng_v2",
        "revision": "9c88db1f8b7b5e7a629ed3cbaf1056ee170db9bb",
    },
    "economics": {
        "dataset": "vidore/economics_reports_eng_v2",
        "revision": "d4fba7cf3d620c42810d961435afcfaaa0678e8d",
    },
}

FORBIDDEN_FIELDS: frozenset[str] = frozenset(
    {
        "answer",
        "raw_answers",
        "gpt-4o-reasoning",
        "summary",
        "is-answerable",
        "content_type",
        "bounding_boxes",
        "query_types",
        "query_format",
        "query_generator",
        "query_generation_pipeline",
        "source_type",
        "query_type_for_generation",
    }
)

ALLOWED_HF_SUBDIRS: tuple[str, ...] = ("corpus", "queries", "documents_metadata")
ALLOWED_QUERY_FIELDS: frozenset[str] = frozenset({"query_id", "query", "language"})
ALLOWED_CORPUS_FIELDS: frozenset[str] = frozenset({"corpus_id", "doc_id", "image_sha256"})
ENGLISH_LANGUAGE_TAGS: frozenset[str] = frozenset({"english", "en"})
PRIOR_CANONICAL_ORDER: tuple[str, ...] = (
    "vidoseek",
    "phase1_vidore",
    "live_cs",
    "muc3_confirmation",
)

_USER_HOME_PREFIX_RE = re.compile(
    r"^(?:[A-Za-z]:/Users/[^/]+|/Users/[^/]+|/home/[^/]+)/",
    re.IGNORECASE,
)
_USER_HOME_ANY_RE = re.compile(
    r"(?:[A-Za-z]:[/\\]Users[/\\]|/Users/|/home/)",
    re.IGNORECASE,
)
_REPO_ANCHOR_RE = re.compile(
    r"/(docs|data|results|\.cache)/",
    re.IGNORECASE,
)


def namespace_id(slug: str, item_id: str) -> str:
    """Prefix a native subset identifier with `<slug>::` to keep pooled keys disjoint."""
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
    """Normalize query text into lowercase alphanumeric tokens separated by single spaces."""
    raw = "" if text is None else str(text)
    return re.sub(r"\W+", " ", raw.lower()).strip()


def token_jaccard(a: str, b: str) -> float:
    """Compute Jaccard similarity over unique normalized query tokens."""
    tokens_a = set(normalize_query_text(a).split())
    tokens_b = set(normalize_query_text(b).split())
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


def compute_allowed_page_ids_sha256(page_ids: Sequence[str]) -> str:
    """Compute canonical SHA-256 of UTF-8 sorted unique corpus page IDs."""
    cleaned: set[str] = set()
    for pid in page_ids:
        text = "" if pid is None else str(pid).strip()
        if not text:
            raise ValueError("page_ids must not contain empty values")
        cleaned.add(text)
    sorted_ids = sorted(cleaned, key=lambda item: item.encode("utf-8"))
    payload = json.dumps(sorted_ids, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _assert_no_forbidden_keys(obj: Any, *, prefix: str = "") -> None:
    """Recursively fail if any dict in `obj` contains a key in `FORBIDDEN_FIELDS`."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            key_str = str(key)
            loc = f"{prefix}.{key_str}" if prefix else key_str
            if key_str in FORBIDDEN_FIELDS:
                raise ValueError(f"Payload contains forbidden key at {loc!r}: {key_str!r}")
            _assert_no_forbidden_keys(value, prefix=loc)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_no_forbidden_keys(item, prefix=f"{prefix}[{idx}]")


def _extract_hf_url_subdir(url_text: str) -> str:
    """Extract and return the target dataset subdir from a Hugging Face dataset URL."""
    parsed = urlsplit(url_text)
    if parsed.scheme.lower() != "https" or parsed.netloc.lower() != "huggingface.co":
        raise ValueError(f"Only https://huggingface.co/... URLs are permitted, got {url_text!r}")

    decoded_path = unquote(parsed.path).replace("\\", "/")
    lower_decoded = decoded_path.lower()
    if "qrel" in lower_decoded:
        raise ValueError(f"Refusing label-bearing Hugging Face URL: {url_text!r}")
    segments = [seg for seg in decoded_path.split("/") if seg != ""]
    if any(seg == ".." or seg.lower() == "docs" for seg in segments):
        raise ValueError(f"Refusing disallowed path segment in URL: {url_text!r}")

    if len(segments) >= 6 and segments[0] == "api" and segments[1] == "datasets":
        try:
            action_idx = segments.index("tree", 3)
        except ValueError as exc:
            raise ValueError(f"Unsupported HF API dataset URL shape: {url_text!r}") from exc
        if action_idx not in (3, 4) or action_idx + 2 >= len(segments):
            raise ValueError(f"HF API URL missing allow-listed subdir: {url_text!r}")
        return segments[action_idx + 2].lower()

    if len(segments) >= 5 and segments[0] == "datasets":
        action_idx = -1
        for candidate_action in ("resolve", "tree"):
            if candidate_action in segments[2:5]:
                action_idx = segments.index(candidate_action, 2)
                break
        if action_idx not in (2, 3) or action_idx + 2 >= len(segments):
            raise ValueError(f"HF dataset URL missing allow-listed subdir: {url_text!r}")
        return segments[action_idx + 2].lower()

    raise ValueError(f"Unrecognized Hugging Face dataset URL format: {url_text!r}")


def assert_label_free_hf_path(path_or_url: str) -> str:
    """Validate an HF subpath or URL strictly against `ALLOWED_HF_SUBDIRS` without `qrels`/`docs`."""
    text = "" if path_or_url is None else str(path_or_url).strip()
    if not text:
        raise ValueError("Hugging Face path or URL must be non-empty")

    decoded = unquote(text)
    lower = text.lower()
    lower_decoded = decoded.lower()
    if "qrel" in lower or "qrel" in lower_decoded:
        raise ValueError(f"Refusing label-bearing Hugging Face path/URL: {path_or_url!r}")
    if "\\" in text or "\\" in decoded:
        raise ValueError(f"Refusing backslash in Hugging Face path/URL: {path_or_url!r}")
    if ".." in text.split("/") or ".." in decoded.split("/"):
        raise ValueError(f"Refusing path traversal in Hugging Face path/URL: {path_or_url!r}")

    if "://" in text or lower.startswith(("http:", "https:")):
        subdir = _extract_hf_url_subdir(text)
        if subdir not in ALLOWED_HF_SUBDIRS:
            raise ValueError(
                f"Hugging Face URL subdir {subdir!r} outside allow-list {ALLOWED_HF_SUBDIRS}"
            )
        return text

    if text.startswith("/") or ":" in text:
        raise ValueError(f"Expected relative HF subpath, got {path_or_url!r}")
    segments = [seg for seg in decoded.split("/") if seg]
    if not segments:
        raise ValueError("Hugging Face subpath must be non-empty")
    if any(seg.lower() == "docs" for seg in segments):
        raise ValueError(f"Refusing docs summary subpath: {path_or_url!r}")
    top = segments[0].lower()
    if top not in ALLOWED_HF_SUBDIRS:
        raise ValueError(
            f"Hugging Face subpath {path_or_url!r} outside allow-list {ALLOWED_HF_SUBDIRS}"
        )
    return text


def build_hf_tree_url(repo_id: str, revision: str, subdir: str) -> str:
    """Construct a label-free Hugging Face tree API URL for an allow-listed subdirectory."""
    clean_subdir = assert_label_free_hf_path(subdir).strip("/")
    if clean_subdir.lower() not in ALLOWED_HF_SUBDIRS:
        raise ValueError(f"Unsupported HF tree subdir {subdir!r}")
    url = f"https://huggingface.co/api/datasets/{repo_id}/tree/{revision}/{clean_subdir}"
    return assert_label_free_hf_path(url)


def build_hf_resolve_url(repo_id: str, revision: str, rel_path: str) -> str:
    """Construct a label-free Hugging Face resolve URL for an allow-listed parquet file."""
    clean_rel = assert_label_free_hf_path(rel_path).lstrip("/")
    if not clean_rel.lower().endswith(".parquet"):
        raise ValueError(f"Expected .parquet file path, got {rel_path!r}")
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/{revision}/{clean_rel}"
    return assert_label_free_hf_path(url)


def sanitize_query_rows(
    rows: Sequence[dict[str, Any]],
    *,
    slug: str = "",
) -> list[dict[str, str]]:
    """Keep strictly `{query_id, query, language}` for English queries, sorted by UTF-8 `query_id`."""
    prefix = f"[{slug}] " if slug else ""
    cleaned: list[dict[str, str]] = []
    seen_qids: set[str] = set()
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"{prefix}Query row {idx} must be a dict, got {type(row).__name__}")

        raw_lang = row.get("language")
        if raw_lang is None:
            continue
        lang = str(raw_lang).strip().lower()
        if lang not in ENGLISH_LANGUAGE_TAGS:
            continue

        raw_qid = row.get("query_id")
        qid = "" if raw_qid is None else str(raw_qid).strip()
        if not qid:
            raise ValueError(f"{prefix}Query row {idx} has missing or empty query_id")

        raw_query = row.get("query")
        qtext = "" if raw_query is None else str(raw_query).strip()
        if not qtext:
            raise ValueError(f"{prefix}Query {qid!r} has missing or empty query text")

        if qid in seen_qids:
            raise ValueError(f"{prefix}Duplicate English query_id: {qid!r}")
        seen_qids.add(qid)
        cleaned.append({"query_id": qid, "query": qtext, "language": lang})

    cleaned.sort(key=lambda item: item["query_id"].encode("utf-8"))
    return cleaned


def _extract_image_sha256(row: dict[str, Any], corpus_id: str, *, slug: str = "") -> str:
    """Compute SHA-256 of raw image bytes or validate precomputed `image_sha256`."""
    prefix = f"[{slug}] " if slug else ""
    raw_img = row.get("image")
    if raw_img is not None:
        if isinstance(raw_img, dict):
            raw_bytes = raw_img.get("bytes")
        elif isinstance(raw_img, (bytes, bytearray, memoryview)):
            raw_bytes = bytes(raw_img)
        else:
            raise ValueError(
                f"{prefix}Corpus row {corpus_id!r} has unsupported image type {type(raw_img).__name__}"
            )
        if not isinstance(raw_bytes, (bytes, bytearray, memoryview)) or len(raw_bytes) == 0:
            raise ValueError(f"{prefix}Corpus row {corpus_id!r} has missing or empty image bytes")
        return hashlib.sha256(bytes(raw_bytes)).hexdigest()

    if "image_sha256" in row and row["image_sha256"] is not None:
        digest = str(row["image_sha256"]).strip().lower()
        if not digest:
            raise ValueError(f"{prefix}Corpus row {corpus_id!r} has empty image_sha256")
        return digest

    raise ValueError(f"{prefix}Corpus row {corpus_id!r} missing 'image' bytes and 'image_sha256'")


def sanitize_corpus_rows(
    rows: Sequence[dict[str, Any]],
    *,
    slug: str = "",
) -> list[dict[str, str]]:
    """Keep strictly `{corpus_id, doc_id, image_sha256}` without raw bytes, markdown, or labels."""
    prefix = f"[{slug}] " if slug else ""
    cleaned: list[dict[str, str]] = []
    seen_cids: set[str] = set()
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"{prefix}Corpus row {idx} must be a dict, got {type(row).__name__}")

        raw_cid = row.get("corpus_id")
        cid = "" if raw_cid is None else str(raw_cid).strip()
        if not cid:
            raise ValueError(f"{prefix}Corpus row {idx} has missing or empty corpus_id")
        if cid in seen_cids:
            raise ValueError(f"{prefix}Duplicate corpus_id: {cid!r}")
        seen_cids.add(cid)

        raw_did = row.get("doc_id")
        did = "" if raw_did is None else str(raw_did).strip()
        if not did:
            raise ValueError(f"{prefix}Corpus row {cid!r} has missing or empty doc_id")

        image_sha256 = _extract_image_sha256(row, cid, slug=slug)
        cleaned.append({"corpus_id": cid, "doc_id": did, "image_sha256": image_sha256})
    return cleaned


def _find_repo_root(start: Path) -> Path:
    """Locate the current worktree or checkout root containing the live-router task folder."""
    for candidate in (start, *start.parents):
        if (candidate / "docs" / "reports" / "tasks" / "qpaf-router-live-20261210").is_dir():
            return candidate
    return start.parent


def _find_data_root(repo_root: Path) -> Path:
    """Locate data root (`repo_root`, or main checkout when `repo_root` is a git worktree)."""
    vidoseek_rel = Path("data") / "raw" / "vidoseek-e91a92b" / "vidoseek.json"
    if (repo_root / vidoseek_rel).is_file():
        return repo_root
    if (repo_root / ".git").is_file():
        for candidate in repo_root.parents:
            if (candidate / vidoseek_rel).is_file():
                return candidate
    return repo_root


def _relative_posix_if_within(path: Path, base: Path | None) -> str | None:
    """Return POSIX relative path if `path` lies within `base`, checking lexical and resolved forms."""
    if base is None:
        return None
    posix_path = str(path).replace("\\", "/").rstrip("/")
    posix_base = str(base).replace("\\", "/").rstrip("/")
    prefix = f"{posix_base}/"
    if posix_path.lower().startswith(prefix.lower()):
        return posix_path[len(prefix) :]
    if posix_path.lower() == posix_base.lower():
        return "."
    try:
        rel = path.resolve().relative_to(base.resolve())
        return rel.as_posix()
    except (OSError, ValueError):
        return None


def _normalize_source_string(
    raw: str,
    *,
    repo_root: Path | None,
    data_root: Path | None,
    cache_root: Path | None,
) -> str:
    """Normalize a single source descriptor or filesystem path to repo/cache-relative POSIX."""
    text = raw.strip()
    if not text:
        return text

    posix = text.replace("\\", "/")
    looks_like_path = (
        bool(re.match(r"^[A-Za-z]:/", posix))
        or posix.startswith("/")
        or "\\" in text
        or bool(_USER_HOME_ANY_RE.search(text))
    )
    if not looks_like_path:
        return posix

    cand = Path(text)
    rel_repo = _relative_posix_if_within(cand, repo_root)
    if rel_repo is not None:
        return rel_repo

    if cache_root is not None:
        rel_cache = _relative_posix_if_within(cand, cache_root)
        if rel_cache is not None:
            return ".cache" if rel_cache == "." else f".cache/{rel_cache}"

    rel_data = _relative_posix_if_within(cand, data_root)
    if rel_data is not None:
        return rel_data

    if "/.cache/" in posix:
        return ".cache/" + posix.split("/.cache/", 1)[1]

    anchor_match = _REPO_ANCHOR_RE.search(posix)
    if anchor_match and _USER_HOME_ANY_RE.search(posix):
        return posix[anchor_match.start() + 1 :]

    stripped = _USER_HOME_PREFIX_RE.sub("", posix)
    return stripped


def _normalize_source_value(
    source: Any,
    *,
    repo_root: Path | None,
    data_root: Path | None = None,
    cache_root: Path | None = None,
) -> Any:
    """Recursively normalize `audit_scope.*.source` into repo/cache-relative POSIX strings."""
    if isinstance(source, Path):
        return _normalize_source_string(
            str(source),
            repo_root=repo_root,
            data_root=data_root,
            cache_root=cache_root,
        )
    if isinstance(source, str):
        return _normalize_source_string(
            source,
            repo_root=repo_root,
            data_root=data_root,
            cache_root=cache_root,
        )
    if isinstance(source, (list, tuple)):
        return [
            _normalize_source_value(
                item,
                repo_root=repo_root,
                data_root=data_root,
                cache_root=cache_root,
            )
            for item in source
        ]
    return source


def _queries_collide(
    q_a: str,
    q_b: str,
    *,
    jaccard_threshold: float,
    min_jaccard_tokens: int,
) -> tuple[bool, str, float]:
    """Return `(collided, reason, jaccard)` under normalized exact and token-Jaccard rules."""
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


def _extract_prior_query_texts(raw_queries: Any) -> list[str]:
    """Extract query strings from a list, dict, or query-dict sequence."""
    if raw_queries is None:
        return []
    items: Iterable[Any] = raw_queries.values() if isinstance(raw_queries, dict) else raw_queries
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
    repo_root: Path | None,
    data_root: Path | None,
    cache_root: Path | None,
) -> dict[str, Any]:
    """Normalize a prior reference into 3-layer collision-lookup structures."""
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
    raw_shas = ref.get("image_sha256s", ref.get("image_sha256", ref.get("image_hashes", [])))
    image_shas = {str(h).strip().lower() for h in (raw_shas or []) if str(h).strip()}

    has_content = bool(doc_ids or query_texts or image_shas)
    available = bool(ref["available"]) if "available" in ref else has_content
    norm_source = _normalize_source_value(
        ref.get("source", f"{prior_name}:unavailable" if not available else prior_name),
        repo_root=repo_root,
        data_root=data_root,
        cache_root=cache_root,
    )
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
                "source": norm_source,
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
            "source": norm_source,
        },
    }


def _check_prior_collisions(
    slug: str,
    corpus_rows: list[dict[str, str]],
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
    """Detect 3-layer collisions between one live subset and one prior reference."""
    if not prior_idx["available"]:
        return

    prior_stems: dict[str, str] = prior_idx["doc_stems"]
    prior_shas: set[str] = prior_idx["image_shas"]
    prior_norm_q: dict[str, str] = prior_idx["norm_queries"]
    prior_jac_q: list[tuple[str, set[str]]] = prior_idx["jaccard_queries"]

    seen_doc_collisions: set[str] = set()
    for row in corpus_rows:
        did = row["doc_id"]
        cid = row["corpus_id"]
        stem = normalize_doc_stem(did)
        if stem and stem in prior_stems and did not in seen_doc_collisions:
            seen_doc_collisions.add(did)
            excluded_docs.add(did)
            collisions_out.append(
                {
                    "prior_dataset": prior_name,
                    "live_slug": slug,
                    "collision_type": "doc_id_stem",
                    "live_doc_id": did,
                    "normalized_stem": stem,
                    "prior_match": prior_stems[stem],
                    "action": "excluded_from_live_only",
                }
            )
        img_sha = row["image_sha256"]
        if img_sha and img_sha in prior_shas:
            excluded_docs.add(did)
            collisions_out.append(
                {
                    "prior_dataset": prior_name,
                    "live_slug": slug,
                    "collision_type": "image_sha256",
                    "live_corpus_id": cid,
                    "live_doc_id": did,
                    "image_sha256": img_sha,
                    "action": "excluded_from_live_only",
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
                    "live_slug": slug,
                    "collision_type": "exact_normalized_query",
                    "live_query_id": qid,
                    "prior_match": prior_norm_q[norm_q],
                    "jaccard": 1.0,
                    "action": "excluded_from_live_only",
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
                    "live_slug": slug,
                    "collision_type": "token_jaccard",
                    "live_query_id": qid,
                    "prior_match": best_prior_q,
                    "jaccard": float(best_jac),
                    "action": "excluded_from_live_only",
                }
            )


def _prepare_live_inputs(
    live_data: dict[str, dict[str, Any]],
) -> tuple[list[str], dict[str, list[dict[str, str]]], dict[str, list[dict[str, str]]]]:
    """Validate and sanitize `live_data` into canonical corpus and English query lists."""
    if not isinstance(live_data, dict) or not live_data:
        raise ValueError("live_data must be a non-empty dict keyed by subset slug")

    slugs = [s for s in LIVE_SPECS if s in live_data]
    slugs.extend(sorted(set(live_data.keys()) - set(slugs)))

    sanitized_corpora: dict[str, list[dict[str, str]]] = {}
    sanitized_queries: dict[str, list[dict[str, str]]] = {}
    for slug in slugs:
        entry = live_data[slug]
        if not isinstance(entry, dict) or "corpus" not in entry or "queries" not in entry:
            raise ValueError(f"live_data[{slug!r}] must be a dict with 'corpus' and 'queries'")
        _assert_no_forbidden_keys(entry["corpus"], prefix=f"live_data[{slug}].corpus")
        _assert_no_forbidden_keys(entry["queries"], prefix=f"live_data[{slug}].queries")
        sanitized_corpora[slug] = sanitize_corpus_rows(entry["corpus"], slug=slug)
        sanitized_queries[slug] = sanitize_query_rows(entry["queries"], slug=slug)
    return slugs, sanitized_corpora, sanitized_queries


def run_overlap_audit(
    live_data: dict[str, dict[str, Any]],
    prior_refs: dict[str, dict[str, Any]],
    *,
    repo_root: Path | None = None,
    cache_root: Path | None = None,
    jaccard_threshold: float = 0.85,
    min_jaccard_tokens: int = 4,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Audit label-free live datasets against prior references and each other."""
    if not (0.0 < jaccard_threshold <= 1.0):
        raise ValueError(f"jaccard_threshold must be in (0, 1], got {jaccard_threshold}")
    if min_jaccard_tokens < 1:
        raise ValueError(f"min_jaccard_tokens must be >= 1, got {min_jaccard_tokens}")

    resolved_repo_root = repo_root if repo_root is not None else _find_repo_root(Path(__file__).resolve())
    resolved_data_root = _find_data_root(resolved_repo_root)
    slugs, live_corpora, live_queries = _prepare_live_inputs(live_data)

    prior_names = [name for name in PRIOR_CANONICAL_ORDER if name in prior_refs]
    if not prior_names:
        prior_names = list(PRIOR_CANONICAL_ORDER)
    prior_names.extend(sorted(set(prior_refs.keys()) - set(prior_names)))

    prior_indices = {
        name: _prepare_prior_index(
            name,
            prior_refs.get(name),
            min_jaccard_tokens=min_jaccard_tokens,
            repo_root=resolved_repo_root,
            data_root=resolved_data_root,
            cache_root=cache_root,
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
                live_corpora[slug],
                live_queries[slug],
                prior_name,
                prior_indices[prior_name],
                jaccard_threshold=jaccard_threshold,
                min_jaccard_tokens=min_jaccard_tokens,
                excluded_docs=excluded_docs_by_slug[slug],
                excluded_queries=excluded_queries_by_slug[slug],
                collisions_out=prior_collisions,
            )

    doc_stems_by_slug: dict[str, dict[str, set[str]]] = {}
    pages_by_sha_by_slug: dict[str, dict[str, list[dict[str, str]]]] = {}
    for slug in slugs:
        stem_map: dict[str, set[str]] = {}
        sha_map: dict[str, list[dict[str, str]]] = {}
        for row in live_corpora[slug]:
            did = row["doc_id"]
            stem = normalize_doc_stem(did)
            if stem:
                stem_map.setdefault(stem, set()).add(did)
            img_sha = row["image_sha256"]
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
                    "action": "excluded_from_both_live_subsets",
                }
            )

        for img_sha in sorted(set(pages_by_sha_by_slug[slug_a]) & set(pages_by_sha_by_slug[slug_b])):
            rows_a = pages_by_sha_by_slug[slug_a][img_sha]
            rows_b = pages_by_sha_by_slug[slug_b][img_sha]
            docs_a = sorted({r["doc_id"] for r in rows_a})
            docs_b = sorted({r["doc_id"] for r in rows_b})
            excluded_docs_by_slug[slug_a].update(docs_a)
            excluded_docs_by_slug[slug_b].update(docs_b)
            pairwise_collisions.append(
                {
                    "slug_a": slug_a,
                    "slug_b": slug_b,
                    "collision_type": "image_sha256",
                    "image_sha256": img_sha,
                    "a_corpus_ids": sorted(r["corpus_id"] for r in rows_a),
                    "b_corpus_ids": sorted(r["corpus_id"] for r in rows_b),
                    "a_doc_ids": docs_a,
                    "b_doc_ids": docs_b,
                    "action": "excluded_from_both_live_subsets",
                }
            )

        for qa in live_queries[slug_a]:
            for qb in live_queries[slug_b]:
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
                            "action": "excluded_from_both_live_subsets",
                        }
                    )

    excluded_doc_ids: dict[str, list[str]] = {}
    excluded_page_ids: dict[str, list[str]] = {}
    excluded_query_ids: dict[str, list[str]] = {}
    subset_counts: dict[str, dict[str, int]] = {}
    manifest_subsets: dict[str, dict[str, Any]] = {}
    live_specs_out: dict[str, dict[str, str]] = {}
    total_queries = 0

    for slug in slugs:
        ex_docs = excluded_docs_by_slug[slug]
        ex_queries = excluded_queries_by_slug[slug]
        ex_pages = sorted(
            row["corpus_id"] for row in live_corpora[slug] if row["doc_id"] in ex_docs
        )
        kept_pages = [
            row["corpus_id"] for row in live_corpora[slug] if row["doc_id"] not in ex_docs
        ]
        allowed_page_ids_sha256 = compute_allowed_page_ids_sha256(kept_pages)

        excluded_doc_ids[slug] = sorted(ex_docs)
        excluded_page_ids[slug] = ex_pages
        excluded_query_ids[slug] = sorted(ex_queries)

        raw_docs = {row["doc_id"] for row in live_corpora[slug]}
        raw_doc_count = len(raw_docs)
        doc_count = len(raw_docs - ex_docs)
        raw_page_count = len(live_corpora[slug])
        page_count = len(kept_pages)

        kept_queries = sorted(
            (q for q in live_queries[slug] if q["query_id"] not in ex_queries),
            key=lambda q: q["query_id"].encode("utf-8"),
        )
        raw_query_count = len(live_queries[slug])
        query_count = len(kept_queries)
        total_queries += query_count

        subset_counts[slug] = {
            "raw_doc_count": raw_doc_count,
            "excluded_doc_count": len(excluded_doc_ids[slug]),
            "doc_count": doc_count,
            "raw_page_count": raw_page_count,
            "excluded_page_count": len(ex_pages),
            "page_count": page_count,
            "raw_query_count": raw_query_count,
            "excluded_query_count": len(excluded_query_ids[slug]),
            "query_count": query_count,
        }

        default_spec = {
            "dataset": slug,
            "revision": "",
            "doc_language": str(live_data[slug].get("doc_language", "")),
            "doc_type": str(live_data[slug].get("doc_type", "")),
            "text_source": str(live_data[slug].get("text_source", "markdown")),
            "version": str(live_data[slug].get("version", "v3")),
        }
        spec = dict(LIVE_SPECS.get(slug, default_spec))
        live_specs_out[slug] = spec

        manifest_subsets[slug] = {
            "dataset": spec["dataset"],
            "revision": spec["revision"],
            "doc_language": spec["doc_language"],
            "doc_type": spec["doc_type"],
            "text_source": spec["text_source"],
            "version": spec["version"],
            "raw_doc_count": raw_doc_count,
            "doc_count": doc_count,
            "raw_page_count": raw_page_count,
            "page_count": page_count,
            "raw_query_count": raw_query_count,
            "query_count": query_count,
            "excluded_doc_ids": excluded_doc_ids[slug],
            "excluded_page_ids": ex_pages,
            "excluded_query_ids": excluded_query_ids[slug],
            "allowed_page_ids_sha256": allowed_page_ids_sha256,
            "queries": [
                {
                    "query_id": q["query_id"],
                    "query": q["query"],
                    "language": q["language"],
                }
                for q in kept_queries
            ],
        }

    audit_report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "qrels_read": False,
        "jaccard_threshold": float(jaccard_threshold),
        "min_jaccard_tokens": int(min_jaccard_tokens),
        "audit_scope": {name: prior_indices[name]["scope"] for name in prior_names},
        "live_specs": live_specs_out,
        "prior_collisions": prior_collisions,
        "pairwise_collisions": pairwise_collisions,
        "excluded_doc_ids": excluded_doc_ids,
        "excluded_page_ids": excluded_page_ids,
        "excluded_query_ids": excluded_query_ids,
        "subset_counts": subset_counts,
        "overview": {
            "prior_collision_count": len(prior_collisions),
            "pairwise_collision_count": len(pairwise_collisions),
            "total_excluded_docs": sum(len(v) for v in excluded_doc_ids.values()),
            "total_excluded_pages": sum(len(v) for v in excluded_page_ids.values()),
            "total_excluded_queries": sum(len(v) for v in excluded_query_ids.values()),
            "subset_counts": subset_counts,
        },
    }

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "qrels_read": False,
        "subsets": manifest_subsets,
        "total_queries": total_queries,
    }

    _assert_no_forbidden_keys(audit_report, prefix="audit_report")
    _assert_no_forbidden_keys(manifest, prefix="manifest")
    return audit_report, manifest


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
    """Stream strictly allow-listed columns present in each parquet shard."""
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


def fetch_live_subset_from_hf(
    slug: str,
    spec: dict[str, str],
    cache_dir: Path,
) -> dict[str, Any]:
    """Download and allow-list-sanitize `queries`, `corpus`, and `documents_metadata` for one live subset."""
    dataset = spec["dataset"]
    revision = spec["revision"]
    subset_root = cache_dir / slug / revision

    meta_shards = _fetch_hf_parquet_subdir(
        dataset, revision, "documents_metadata", subset_root / "documents_metadata"
    )
    meta_rows = _read_parquet_allow_listed_rows(
        meta_shards,
        ("doc_id", "doc_language", "doc_type"),
        batch_size=256,
    )
    observed_langs = {
        str(row.get("doc_language") or "").strip().lower()
        for row in meta_rows
        if str(row.get("doc_language") or "").strip()
    }
    expected_doc_lang = spec.get("doc_language", "").strip().lower()
    if expected_doc_lang and observed_langs and observed_langs != {expected_doc_lang}:
        raise ValueError(
            f"[{slug}] Expected doc_language={expected_doc_lang!r} in documents_metadata, "
            f"observed {sorted(observed_langs)}"
        )

    query_shards = _fetch_hf_parquet_subdir(dataset, revision, "queries", subset_root / "queries")
    raw_queries = _read_parquet_allow_listed_rows(
        query_shards,
        ("query_id", "query", "language"),
        batch_size=512,
    )
    clean_queries = sanitize_query_rows(raw_queries, slug=slug)

    corpus_shards = _fetch_hf_parquet_subdir(dataset, revision, "corpus", subset_root / "corpus")
    clean_corpus: list[dict[str, str]] = []
    import pyarrow.parquet as pq

    for shard in corpus_shards:
        pf = pq.ParquetFile(shard)
        schema_names = set(pf.schema_arrow.names)
        selected = [col for col in ("corpus_id", "doc_id", "image") if col in schema_names]
        if set(selected) != {"corpus_id", "doc_id", "image"}:
            raise ValueError(
                f"[{slug}] Corpus parquet {shard} missing required allow-list columns; "
                f"found {sorted(schema_names)}"
            )
        for batch in pf.iter_batches(batch_size=64, columns=selected):
            clean_corpus.extend(sanitize_corpus_rows(batch.to_pylist(), slug=slug))

    return {
        "corpus": clean_corpus,
        "queries": clean_queries,
        "doc_language": spec["doc_language"],
        "doc_type": spec["doc_type"],
        "text_source": spec.get("text_source", "markdown"),
        "version": spec.get("version", "v3"),
    }


def _load_vidoseek_prior(
    repo_root: Path,
    data_root: Path,
    cache_root: Path,
) -> dict[str, Any]:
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

    split_rel = (
        Path("docs")
        / "reports"
        / "tasks"
        / "qpaf-controlled-ablation-20261209"
        / "evidence"
        / "vidoseek-clean-split-manifest.json"
    )
    split_manifest = repo_root / split_rel if (repo_root / split_rel).is_file() else data_root / split_rel
    if split_manifest.is_file():
        manifest = json.loads(split_manifest.read_text(encoding="utf-8"))
        doc_ids.update(str(v).strip() for v in manifest.get("doc_of_query", {}).values() if str(v).strip())
        sources.append(str(split_manifest))

    hashes_rel = (
        Path("results")
        / "m2.6"
        / "RUN-QPAF-M2_6-FULL-OCR-001-20261019T135838Z-A01"
        / "output"
        / "page_hashes.csv"
    )
    page_hashes_csv = repo_root / hashes_rel if (repo_root / hashes_rel).is_file() else data_root / hashes_rel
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

    norm_sources = _normalize_source_value(
        sources if sources else "missing",
        repo_root=repo_root,
        data_root=data_root,
        cache_root=cache_root,
    )
    return {
        "available": bool(sources),
        "doc_ids": sorted(doc_ids),
        "queries": queries,
        "image_sha256s": sorted(image_shas),
        "image_sha256_checked": bool(image_shas),
        "source": norm_sources,
    }


def _load_phase1_vidore_prior(
    repo_root: Path,
    data_root: Path,
    cache_root: Path,
) -> dict[str, Any]:
    """Load Phase-1 ViDoRe V3 (`hr`, `pharmaceuticals`, `industrial`) docs & queries."""
    doc_ids: set[str] = set()
    queries: list[str] = []
    sources: list[str] = []

    vidore_run_dir = cache_root / "controlled-ablation-20261209" / "vidore_run"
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
        return {
            "available": False,
            "doc_ids": [],
            "queries": [],
            "image_sha256s": [],
            "image_sha256_checked": False,
            "source": "cache_missing",
        }

    return {
        "available": True,
        "doc_ids": sorted(doc_ids),
        "queries": queries,
        "image_sha256s": [],
        "image_sha256_checked": False,
        "source": _normalize_source_value(
            sources,
            repo_root=repo_root,
            data_root=data_root,
            cache_root=cache_root,
        ),
    }


def _load_live_cs_prior(
    repo_root: Path,
    data_root: Path,
    cache_root: Path,
    *,
    include_hf_fallback: bool = True,
    download_dir: Path | None = None,
) -> dict[str, Any]:
    """Load Live ViDoRe V3 `computer_science` from Mục 3 cache or HF allow-list."""
    dataset = LIVE_CS_SPEC["dataset"]
    revision = LIVE_CS_SPEC["revision"]
    cached_cs_root = (
        cache_root / "qpaf-qarf-multiseed-20261209" / "hf_audit" / "live_cs" / revision
    )
    fallback_cs_root = (download_dir / "live_cs" / revision) if download_dir else (
        cache_root / "qpaf-router-live-20261210" / "hf_audit" / "live_cs" / revision
    )

    has_cached_cs = (
        any((cached_cs_root / "documents_metadata").glob("*.parquet"))
        and any((cached_cs_root / "queries").glob("*.parquet"))
    )
    cs_root = cached_cs_root if has_cached_cs else fallback_cs_root
    doc_shards = sorted((cs_root / "documents_metadata").glob("*.parquet"))
    query_shards = sorted((cs_root / "queries").glob("*.parquet"))

    if (not doc_shards or not query_shards) and include_hf_fallback:
        doc_shards = _fetch_hf_parquet_subdir(
            dataset, revision, "documents_metadata", cs_root / "documents_metadata"
        )
        query_shards = _fetch_hf_parquet_subdir(
            dataset, revision, "queries", cs_root / "queries"
        )

    if not doc_shards and not query_shards:
        return {
            "available": False,
            "doc_ids": [],
            "queries": [],
            "image_sha256s": [],
            "image_sha256_checked": False,
            "source": "cache_missing",
        }

    doc_ids: set[str] = set()
    sources: list[str] = []
    if doc_shards:
        doc_rows = _read_parquet_allow_listed_rows(
            doc_shards,
            ("doc_id", "doc-id", "document_id", "file_name", "filename"),
            batch_size=256,
        )
        doc_ids.update(
            str(
                row.get("doc_id")
                or row.get("doc-id")
                or row.get("document_id")
                or row.get("file_name")
                or row.get("filename")
                or ""
            ).strip()
            for row in doc_rows
        )
        doc_ids.discard("")
        sources.extend(str(p) for p in doc_shards)

    queries: list[str] = []
    if query_shards:
        raw_queries = _read_parquet_allow_listed_rows(
            query_shards,
            ("query_id", "query", "language"),
            batch_size=512,
        )
        clean_queries = sanitize_query_rows(raw_queries, slug="live_cs")
        queries = [q["query"] for q in clean_queries]
        sources.extend(str(p) for p in query_shards)

    return {
        "available": bool(doc_ids or queries),
        "doc_ids": sorted(doc_ids),
        "queries": queries,
        "image_sha256s": [],
        "image_sha256_checked": False,
        "source": _normalize_source_value(
            sources,
            repo_root=repo_root,
            data_root=data_root,
            cache_root=cache_root,
        ),
    }


def _stream_image_shas_from_corpus_parquets(
    shard_paths: Sequence[Path],
    *,
    collect_doc_ids: bool = False,
) -> tuple[set[str], set[str]]:
    """Stream `image` bytes in small batches to compute SHA-256 hashes without buffering images."""
    import pyarrow.parquet as pq

    image_shas: set[str] = set()
    doc_ids: set[str] = set()
    for shard in shard_paths:
        pf = pq.ParquetFile(shard)
        schema_names = set(pf.schema_arrow.names)
        cols = ["image"] if "image" in schema_names else []
        if collect_doc_ids:
            for cand in ("doc_id", "doc-id"):
                if cand in schema_names:
                    cols.append(cand)
        if not cols:
            continue
        for batch in pf.iter_batches(batch_size=32, columns=cols):
            for row in batch.to_pylist():
                raw_img = row.get("image")
                raw_bytes = raw_img.get("bytes") if isinstance(raw_img, dict) else raw_img
                if isinstance(raw_bytes, (bytes, bytearray, memoryview)) and len(raw_bytes) > 0:
                    image_shas.add(hashlib.sha256(bytes(raw_bytes)).hexdigest())
                if collect_doc_ids:
                    did = str(row.get("doc_id") or row.get("doc-id") or "").strip()
                    if did:
                        doc_ids.add(did)
    return image_shas, doc_ids


def _load_muc3_confirmation_prior(
    repo_root: Path,
    data_root: Path,
    cache_root: Path,
) -> dict[str, Any]:
    """Load Mục 3 Confirmation 4 sets (`finance_en`, `biomedical`, `esg`, `economics`)."""
    doc_ids: set[str] = set()
    queries: list[str] = []
    image_shas: set[str] = set()
    sources: list[str] = []

    manifest_rel = (
        Path("docs")
        / "reports"
        / "tasks"
        / "qpaf-qarf-multiseed-20261209"
        / "evidence"
        / "confirmation-queries-manifest.json"
    )
    manifest_path = (
        repo_root / manifest_rel
        if (repo_root / manifest_rel).is_file()
        else data_root / manifest_rel
    )
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for slug in MUC3_CONFIRMATION_SPECS:
            sub = (manifest.get("subsets") or {}).get(slug) or {}
            queries.extend(_extract_prior_query_texts(sub.get("queries", [])))
        sources.append(str(manifest_path))

    conf_cache = cache_root / "qpaf-qarf-multiseed-20261209" / "confirmation"
    hf_cache = cache_root / "qpaf-qarf-multiseed-20261209" / "hf_audit"
    for slug, spec in MUC3_CONFIRMATION_SPECS.items():
        p2d_path = conf_cache / slug / "page_to_doc.json"
        has_p2d = p2d_path.is_file()
        if has_p2d:
            p2d = json.loads(p2d_path.read_text(encoding="utf-8"))
            if isinstance(p2d, dict):
                doc_ids.update(str(v).strip() for v in p2d.values() if str(v).strip())
            sources.append(str(p2d_path))

        corpus_dir = hf_cache / slug / spec["revision"] / "corpus"
        corpus_shards = sorted(corpus_dir.glob("*.parquet")) if corpus_dir.is_dir() else []
        if corpus_shards:
            shas, shard_docs = _stream_image_shas_from_corpus_parquets(
                corpus_shards,
                collect_doc_ids=not has_p2d,
            )
            image_shas.update(shas)
            doc_ids.update(shard_docs)
            sources.extend(str(p) for p in corpus_shards)

    if not doc_ids and not queries and not image_shas:
        return {
            "available": False,
            "doc_ids": [],
            "queries": [],
            "image_sha256s": [],
            "image_sha256_checked": False,
            "source": "cache_missing",
        }

    return {
        "available": True,
        "doc_ids": sorted(doc_ids),
        "queries": queries,
        "image_sha256s": sorted(image_shas),
        "image_sha256_checked": bool(image_shas),
        "source": _normalize_source_value(
            sources,
            repo_root=repo_root,
            data_root=data_root,
            cache_root=cache_root,
        ),
    }


def load_prior_references(
    repo_root: Path,
    cache_root: Path,
    *,
    data_root: Path | None = None,
    include_live_cs_hf_fallback: bool = True,
    live_cs_download_dir: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Load ViDoSeek, Phase-1 ViDoRe V3, Live CS, and Mục 3 Confirmation prior sets."""
    resolved_repo_root = Path(repo_root)
    resolved_cache_root = Path(cache_root)
    resolved_data_root = (
        Path(data_root) if data_root is not None else _find_data_root(resolved_repo_root)
    )
    return {
        "vidoseek": _load_vidoseek_prior(resolved_repo_root, resolved_data_root, resolved_cache_root),
        "phase1_vidore": _load_phase1_vidore_prior(
            resolved_repo_root, resolved_data_root, resolved_cache_root
        ),
        "live_cs": _load_live_cs_prior(
            resolved_repo_root,
            resolved_data_root,
            resolved_cache_root,
            include_hf_fallback=include_live_cs_hf_fallback,
            download_dir=live_cs_download_dir,
        ),
        "muc3_confirmation": _load_muc3_confirmation_prior(
            resolved_repo_root, resolved_data_root, resolved_cache_root
        ),
    }


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write canonical UTF-8 JSON rejecting NaN/Inf and forbidden keys."""
    _assert_no_forbidden_keys(payload)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{uuid.uuid4().hex}.tmp")
    raw = (
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    tmp.write_bytes(raw)
    os.replace(tmp, target)


def _infer_prior_cache_root(data_root: Path, cache_dir: Path) -> Path:
    """Locate the shared `.cache` root from `data_root` or `--cache-dir`."""
    default_cache = data_root / ".cache"
    if default_cache.is_dir():
        return default_cache
    for cand in (cache_dir, *cache_dir.parents):
        if cand.name == ".cache":
            return cand
    return cache_dir.parent.parent if cache_dir.parent.parent != cache_dir else cache_dir.parent


def _build_arg_parser(repo_root: Path, data_root: Path) -> argparse.ArgumentParser:
    task_evidence = repo_root / "docs" / "reports" / "tasks" / "qpaf-router-live-20261210" / "evidence"
    parser = argparse.ArgumentParser(
        description="Label-free EN-FR allow-list sanitizer and 3-layer overlap auditor."
    )
    parser.add_argument("--repo-root", type=Path, default=repo_root)
    parser.add_argument("--data-root", type=Path, default=data_root)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=data_root / ".cache" / "qpaf-router-live-20261210" / "hf_audit",
    )
    parser.add_argument("--prior-cache-root", type=Path, default=None)
    parser.add_argument(
        "--out-audit",
        type=Path,
        default=task_evidence / "live-overlap-audit.json",
    )
    parser.add_argument(
        "--out-manifest",
        type=Path,
        default=task_evidence / "live-queries-manifest.json",
    )
    parser.add_argument(
        "--include-live-cs-hf-fallback",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint: fetch allow-listed parquets, run 3-layer overlap audit, and lock manifest."""
    default_repo_root = _find_repo_root(Path(__file__).resolve())
    default_data_root = _find_data_root(default_repo_root)
    args = _build_arg_parser(default_repo_root, default_data_root).parse_args(argv)

    repo_root = Path(args.repo_root)
    data_root = Path(args.data_root)
    prior_cache_root = (
        Path(args.prior_cache_root)
        if args.prior_cache_root is not None
        else _infer_prior_cache_root(data_root, Path(args.cache_dir))
    )

    live_data: dict[str, dict[str, Any]] = {}
    for slug, spec in LIVE_SPECS.items():
        live_data[slug] = fetch_live_subset_from_hf(slug, spec, Path(args.cache_dir))

    prior_refs = load_prior_references(
        repo_root,
        prior_cache_root,
        data_root=data_root,
        include_live_cs_hf_fallback=args.include_live_cs_hf_fallback,
        live_cs_download_dir=Path(args.cache_dir),
    )

    audit_report, manifest = run_overlap_audit(
        live_data,
        prior_refs,
        repo_root=repo_root,
        cache_root=prior_cache_root,
    )
    _write_json_atomic(args.out_audit, audit_report)
    _write_json_atomic(args.out_manifest, manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
