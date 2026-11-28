"""Prepare adaptive candidate pools and build reproducible training groups."""

from collections import defaultdict
from itertools import zip_longest
from pathlib import Path
from random import Random

from qpaf.jev.contracts import load_pairs, number, positive_int, read_json, text_id, write_json

from .contracts import validate_action, validate_bundle


STRATEGIES = ("top", "stratified", "sibling")


def prepare(pairs_path, documents_path, groups_path, roles_path, out_dir):
    """Join explicit role and identity maps and write the validated bundle to pairs.json."""
    output = Path(out_dir) / "pairs.json"
    sources = (pairs_path, documents_path, groups_path, roles_path)
    if output.resolve() in {Path(path).resolve() for path in sources}:
        raise ValueError("prepared pair output must differ from its inputs")
    bundle = load_pairs(pairs_path)
    for name, path in zip(("doc_ids", "query_groups", "roles"), sources[1:]):
        bundle[name] = read_json(path)
    validate_bundle(bundle)
    write_json(output, bundle)
    return bundle


def _query_grades(qrels, query_id, document_only_ids):
    labels = qrels.get(query_id, {})
    if not isinstance(labels, dict):
        raise ValueError(f"qrels[{query_id!r}]: expected a mapping from page IDs to relevance grades")
    grades = {}
    for page_id, grade in labels.items():
        if not text_id(page_id):
            raise ValueError(f"qrels[{query_id!r}]: expected nonempty page IDs")
        field = f"qrels[{query_id!r}][{page_id!r}].relevance"
        if page_id in document_only_ids:
            raise ValueError(f"{field}: expected page relevance, found a document ID")
        grades[page_id] = number(grade, field)
        if grades[page_id] < 0:
            raise ValueError(f"{field}: expected a nonnegative grade")
    return grades


def _stratified(ranked, count, rng):
    """Draw round-robin from shuffled high, middle, and low teacher-score bands."""
    if count == 0:
        return []
    bands = []
    band_count = min(len(ranked), 3)
    start = 0
    for index in range(1, band_count + 1):
        end = (len(ranked) * index + band_count - 1) // band_count
        band = ranked[start:end]
        rng.shuffle(band)
        bands.append(band)
        start = end
    return [page for row in zip_longest(*bands) for page in row if page is not None][:count]


def _sample(rows, docs, grades, size, strategy, rng, query_id):
    positives = {page for page, _ in rows if grades.get(page, 0) > 0}
    if len(positives) > size:
        raise ValueError(f"query {query_id!r} has {len(positives)} candidate positives for group size {size}")
    if len(rows) <= size:
        return {page for page, _ in rows}

    ranked = [page for page, _ in sorted(rows, key=lambda row: -row[1]) if page not in positives]
    slots = size - len(positives)
    if strategy == "top":
        return positives.union(ranked[:slots])
    if strategy == "stratified":
        return positives.union(_stratified(ranked, slots, rng))

    positive_docs = {docs[page] for page in positives}
    siblings = [page for page in ranked if docs[page] in positive_docs]
    others = [page for page in ranked if docs[page] not in positive_docs]
    # Scale the K20 recipe of 10 hard siblings, 5 other hard pages, and 4 stratified pages.
    selected = siblings[: (slots * 10 + 18) // 19]
    other_slots = min(slots - len(selected), (slots * 5 + 18) // 19)
    selected.extend(others[:other_slots])
    reserved = set(selected)
    remainder = [page for page in ranked if page not in reserved]
    selected.extend(_stratified(remainder, slots - len(selected), rng))
    return positives.union(selected)


def training_groups(bundle, qrels, teacher_cache, *, role="train", size=20, strategy="sibling", seed=42):
    """Draw page-level groups from train candidates with confirmed positives reserved.

    File-based callers must use read_action first to verify original pair bytes.
    This in-memory API checks the teacher schema and preserves its source metadata.
    """
    if role != "train":
        raise ValueError("training groups require role='train'")
    positive_int(size, "size")
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy: expected one of {STRATEGIES}")
    if type(seed) is not int:
        raise ValueError("seed: expected an integer")
    digest = teacher_cache.get("pairs_sha256") if isinstance(teacher_cache, dict) else None
    validate_action(teacher_cache, bundle, digest)
    if teacher_cache["action"] not in ("T", "I"):
        raise ValueError("training groups require a T or I teacher cache")
    if any(page != unit for page, unit in bundle.get("units", {}).items()):
        raise ValueError("training groups require page relevance labels")
    if not isinstance(qrels, dict):
        raise ValueError("qrels: expected a mapping from queries to relevance grades")

    rows = defaultdict(list)
    for (query_id, page_id), score in zip(bundle["pairs"], teacher_cache["scores"]):
        if bundle["roles"][query_id] == "train":
            rows[query_id].append((page_id, float(score)))
    if not rows:
        raise ValueError("bundle has no train queries")

    groups = []
    docs = bundle["doc_ids"]
    document_only_ids = set(docs.values()) - bundle["pages"].keys()
    for query_id, candidates in rows.items():
        grades = _query_grades(qrels, query_id, document_only_ids)
        selected = _sample(candidates, docs, grades, size, strategy, Random(f"{seed}:{query_id}"), query_id)
        groups.append({
            "query_id": query_id,
            "group": bundle["query_groups"][query_id],
            "query": bundle["queries"][query_id],
            "pages": [
                {
                    "page_id": page,
                    "doc_id": docs[page],
                    "text": bundle["pages"][page],
                    "teacher_score": score,
                    "relevance": grades.get(page),
                }
                for page, score in candidates
                if page in selected
            ],
        })
    return {
        "schema_version": 1,
        "dataset": bundle["dataset"],
        "synthetic": bundle.get("synthetic", False),
        "role": role,
        "strategy": strategy,
        "pairs_sha256": digest,
        "teacher_action": teacher_cache["action"],
        "teacher_manifest": teacher_cache["manifest"].copy(),
        "groups": groups,
    }


def demo_bundle():
    """Return synthetic candidate pairs and page judgments across all four roles."""
    bundle = {
        "dataset": "adaptive-synthetic-demo",
        "synthetic": True,
        "top_k": 4,
        "queries": {},
        "pages": {},
        "pairs": [],
        "base_scores": [],
        "doc_ids": {},
        "query_groups": {},
        "roles": {},
    }
    qrels = {}
    topics = (
        ("train", "harbor", "cargo was 24 tonnes in 2024"),
        ("train", "orchard", "apple harvest was 18 tonnes in 2024"),
        ("development", "ferry", "capacity was 136 passengers in 2024"),
        ("development", "library", "annual loans were 5200 in 2024"),
        ("calibration", "stadium", "attendance reached 8120 in 2024"),
        ("test", "museum", "annual visitors reached 9100 in 2024"),
    )
    for index, (role, topic, record) in enumerate(topics, start=1):
        query_id = f"q{index}"
        bundle["queries"][query_id] = f"What was the {topic} figure for 2024?"
        bundle["query_groups"][query_id] = f"{topic}-figures"
        bundle["roles"][query_id] = role
        positive, negative = f"p{index}-answer", f"p{index}-prior"
        texts = {
            negative: f"The {topic} figure reported in 2023 was preliminary.",
            f"p{index}-overview": f"Overview of the {topic} annual report.",
            positive: f"The {topic} report confirms the {record}.",
            f"p{index}-other": "Regional summary of building maintenance.",
        }
        prior_scores = [0.8, 0.6, 0.5, 0.2] if index % 2 else [0.5, 0.6, 0.8, 0.2]
        for position, (page, text) in enumerate(texts.items()):
            bundle["pages"][page] = text
            bundle["doc_ids"][page] = f"{topic}-summary" if position == 3 else f"{topic}-report"
            bundle["pairs"].append([query_id, page])
            bundle["base_scores"].append(prior_scores[position])
        qrels[query_id] = {positive: 2, negative: 0}
    return bundle, qrels
