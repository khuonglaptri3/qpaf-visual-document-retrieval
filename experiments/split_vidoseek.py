"""M2.8/M2.6 input SHA-256 guard and clean document/family-disjoint ViDoSeek split."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np

EXPECTED_RAW_SCORES_SHA256 = (
    "56d0c82efda9264c117611ddd7135fe2384b68a3ec60fbdfd80fb964c386622b"
)
EXPECTED_OCR_SHA256 = (
    "d3a6b633b70fcd0e63a0bf94122e876ed5e7677e000d7320f71243e3a0a3eb8c"
)
SPLIT_NAMES = ("train_clean", "val_clean", "test_clean")


def compute_sha256(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise ValueError(f"Missing required file for SHA-256 verification: {file_path}")
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(path: Path, expected: str) -> str:
    """Verify file SHA-256 matches `expected`, raising ValueError on missing/mismatch."""
    actual = compute_sha256(path)
    expected_norm = expected.strip().lower()
    if actual != expected_norm:
        raise ValueError(
            f"SHA-256 mismatch for {path}: expected {expected_norm}, got {actual}"
        )
    return actual


def _uid_family(uid: str) -> str:
    """Extract query family prefix before trailing `_idx`."""
    return uid.rsplit("_", 1)[0] if "_" in uid else uid


def _doc_stem_from_page_id(page_id: str) -> str:
    """Extract document stem from a page identifier such as `<doc>_page_0005`."""
    if "_page_" in page_id:
        return page_id.split("_page_", 1)[0]
    if "_" in page_id:
        return page_id.rsplit("_", 1)[0]
    return page_id


def _norm_query(query_text: str) -> str:
    """Normalize query text for duplicate-question component merging."""
    return query_text.strip().lower()


class _UnionFind:
    """Deterministic disjoint-set structure over hashable keys."""

    def __init__(self) -> None:
        self._parent: dict[tuple[str, str], tuple[str, str]] = {}

    def find(self, item: tuple[str, str]) -> tuple[str, str]:
        if item not in self._parent:
            self._parent[item] = item
            return item
        root = item
        while self._parent[root] != root:
            root = self._parent[root]
        cur = item
        while cur != root:
            nxt = self._parent[cur]
            self._parent[cur] = root
            cur = nxt
        return root

    def union(self, a: tuple[str, str], b: tuple[str, str]) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if ra < rb:
            self._parent[rb] = ra
        else:
            self._parent[ra] = rb


def _assert_split_invariants(
    items: list[dict],
    qrels_all: dict[str, dict[str, int]],
    splits: dict[str, list[str]],
    doc_of_query: dict[str, str],
    component_of_query: dict[str, str],
) -> None:
    """Verify strict disjointness and completeness across splits."""
    expected_uids = {it["uid"] for it in items}
    split_sets = {name: set(splits[name]) for name in SPLIT_NAMES}
    total_assigned = sum(len(s) for s in split_sets.values())
    if total_assigned != len(expected_uids):
        raise AssertionError(
            f"Split query count {total_assigned} != expected {len(expected_uids)}"
        )
    if set().union(*split_sets.values()) != expected_uids:
        raise AssertionError("Union of split queries does not match input queries")

    norm_q_by_uid = {it["uid"]: _norm_query(it["query"]) for it in items}
    pos_docs_by_uid = {
        uid: {
            _doc_stem_from_page_id(pid)
            for pid, rel in qrels_all[uid].items()
            if int(rel) > 0
        }
        for uid in expected_uids
    }

    for i, left in enumerate(SPLIT_NAMES):
        for right in SPLIT_NAMES[i + 1 :]:
            if split_sets[left] & split_sets[right]:
                raise AssertionError(f"Query overlap between {left} and {right}")

            left_docs = {doc_of_query[q] for q in split_sets[left]} | {
                d for q in split_sets[left] for d in pos_docs_by_uid[q]
            }
            right_docs = {doc_of_query[q] for q in split_sets[right]} | {
                d for q in split_sets[right] for d in pos_docs_by_uid[q]
            }
            if left_docs & right_docs:
                raise AssertionError(f"Document overlap between {left} and {right}")

            left_fams = {_uid_family(q) for q in split_sets[left]}
            right_fams = {_uid_family(q) for q in split_sets[right]}
            if left_fams & right_fams:
                raise AssertionError(f"Family overlap between {left} and {right}")

            left_nq = {norm_q_by_uid[q] for q in split_sets[left]}
            right_nq = {norm_q_by_uid[q] for q in split_sets[right]}
            if left_nq & right_nq:
                raise AssertionError(f"Normalized query overlap between {left} and {right}")

            left_comp = {component_of_query[q] for q in split_sets[left]}
            right_comp = {component_of_query[q] for q in split_sets[right]}
            if left_comp & right_comp:
                raise AssertionError(f"Component overlap between {left} and {right}")


def build_clean_split(
    items: list[dict],
    qrels_all: dict[str, dict[str, int]],
    *,
    seed: int = 20261209,
    ratios: tuple[float, float, float] = (0.65, 0.15, 0.20),
) -> dict:
    """Build a deterministic, stratified 3-way document/family-disjoint split."""
    if len(ratios) != 3 or any(r <= 0 for r in ratios) or abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"ratios must be 3 positive floats summing to 1.0, got {ratios}")
    if not items:
        raise ValueError("items must be non-empty")

    item_uids = [it["uid"] for it in items]
    if len(set(item_uids)) != len(item_uids):
        raise ValueError("Duplicate uid entries in items")
    if set(item_uids) != set(qrels_all.keys()):
        raise ValueError(
            "Mismatch between item uids and qrels_all keys: "
            f"items={len(item_uids)}, qrels={len(qrels_all)}"
        )

    uf = _UnionFind()
    doc_of_query: dict[str, str] = {}
    stratum_of_query: dict[str, str] = {}
    all_docs: set[str] = set()
    total_strata: Counter[str] = Counter()

    for it in sorted(items, key=lambda x: x["uid"]):
        uid = it["uid"]
        meta = it.get("meta_info", {})
        file_name = meta.get("file_name")
        if not file_name:
            raise ValueError(f"Missing meta_info.file_name for uid={uid}")
        doc_id = Path(file_name).stem
        doc_of_query[uid] = doc_id
        all_docs.add(doc_id)

        qtype = str(meta.get("query_type", "unknown"))
        stype = str(meta.get("source_type", "unknown"))
        stratum = f"{qtype}|{stype}"
        stratum_of_query[uid] = stratum
        total_strata[stratum] += 1

        q_node = ("q", uid)
        uf.union(q_node, ("doc", doc_id))
        uf.union(q_node, ("fam", _uid_family(uid)))
        uf.union(q_node, ("nq", _norm_query(it["query"])))

        for page_id, rel in qrels_all[uid].items():
            if int(rel) > 0:
                pdoc = _doc_stem_from_page_id(page_id)
                all_docs.add(pdoc)
                uf.union(q_node, ("doc", pdoc))

    comp_queries: dict[tuple[str, str], list[str]] = defaultdict(list)
    comp_docs: dict[tuple[str, str], set[str]] = defaultdict(set)
    for uid in sorted(item_uids):
        root = uf.find(("q", uid))
        comp_queries[root].append(uid)
        comp_docs[root].add(doc_of_query[uid])
        for page_id, rel in qrels_all[uid].items():
            if int(rel) > 0:
                comp_docs[root].add(_doc_stem_from_page_id(page_id))

    comp_keys = sorted(comp_queries.keys())
    rng = np.random.default_rng(seed)
    tie_breakers = rng.random(len(comp_keys))
    ordered_comps = sorted(
        zip(comp_keys, tie_breakers),
        key=lambda pair: (-len(comp_queries[pair[0]]), -len(comp_docs[pair[0]]), pair[1]),
    )

    total_queries = len(items)
    total_docs = len(all_docs)
    ratio_by_split = dict(zip(SPLIT_NAMES, ratios))
    target_q = {s: ratio_by_split[s] * total_queries for s in SPLIT_NAMES}
    target_d = {s: ratio_by_split[s] * total_docs for s in SPLIT_NAMES}
    target_st = {
        s: {k: ratio_by_split[s] * cnt for k, cnt in total_strata.items()}
        for s in SPLIT_NAMES
    }

    split_q_count = {s: 0 for s in SPLIT_NAMES}
    split_d_count = {s: 0 for s in SPLIT_NAMES}
    split_st_count: dict[str, Counter[str]] = {s: Counter() for s in SPLIT_NAMES}
    splits: dict[str, list[str]] = {s: [] for s in SPLIT_NAMES}
    doc_to_split: dict[str, str] = {}
    component_of_query: dict[str, str] = {}

    for comp_key, _ in ordered_comps:
        qids = comp_queries[comp_key]
        docs = comp_docs[comp_key]
        c_q = len(qids)
        c_d = len(docs)
        c_st = Counter(stratum_of_query[q] for q in qids)

        best_split = SPLIT_NAMES[0]
        best_cost = float("inf")
        for s in SPLIT_NAMES:
            cost = (
                ((split_q_count[s] + c_q - target_q[s]) ** 2 - (split_q_count[s] - target_q[s]) ** 2)
                / max(1.0, target_q[s])
            )
            cost += (
                ((split_d_count[s] + c_d - target_d[s]) ** 2 - (split_d_count[s] - target_d[s]) ** 2)
                / max(1.0, target_d[s])
            )
            for st_key, st_add in c_st.items():
                cur = split_st_count[s][st_key]
                tgt = target_st[s][st_key]
                cost += ((cur + st_add - tgt) ** 2 - (cur - tgt) ** 2) / max(1.0, tgt)
            if cost < best_cost:
                best_cost = cost
                best_split = s

        splits[best_split].extend(qids)
        split_q_count[best_split] += c_q
        split_d_count[best_split] += c_d
        split_st_count[best_split].update(c_st)
        comp_id = f"{comp_key[0]}:{comp_key[1]}"
        for q in qids:
            component_of_query[q] = comp_id
        for d in docs:
            doc_to_split[d] = best_split

    for s in SPLIT_NAMES:
        splits[s].sort()

    _assert_split_invariants(items, qrels_all, splits, doc_of_query, component_of_query)

    stats_splits = {}
    for s in SPLIT_NAMES:
        q_cnt = len(splits[s])
        d_cnt = split_d_count[s]
        stats_splits[s] = {
            "queries": q_cnt,
            "docs": d_cnt,
            "query_ratio": round(q_cnt / total_queries, 6),
            "doc_ratio": round(d_cnt / total_docs, 6),
            "strata": dict(sorted(split_st_count[s].items())),
        }

    return {
        "splits": splits,
        "doc_to_split": dict(sorted(doc_to_split.items())),
        "doc_of_query": dict(sorted(doc_of_query.items())),
        "component_count": len(comp_keys),
        "stats": {
            "total_queries": total_queries,
            "total_docs": total_docs,
            "component_count": len(comp_keys),
            "seed": seed,
            "ratios": list(ratios),
            "splits": stats_splits,
        },
    }


def partition_qrels(
    qrels_all: dict[str, dict[str, int]],
    splits: dict[str, list[str]],
) -> dict[str, dict[str, dict[str, int]]]:
    """Partition `qrels_all` into three disjoint dictionaries matching `splits`."""
    if set(SPLIT_NAMES) != set(splits.keys()):
        raise ValueError(f"Expected splits keys {SPLIT_NAMES}, got {tuple(splits.keys())}")

    seen: set[str] = set()
    partitioned: dict[str, dict[str, dict[str, int]]] = {}
    for name in SPLIT_NAMES:
        qids = splits[name]
        qset = set(qids)
        if len(qset) != len(qids):
            raise ValueError(f"Duplicate query IDs inside split {name}")
        if seen & qset:
            raise ValueError(f"Overlapping query IDs across splits involving {name}")
        seen |= qset
        missing = qset - set(qrels_all.keys())
        if missing:
            raise ValueError(f"Split {name} references unknown qrels IDs: {sorted(missing)[:5]}")
        partitioned[name] = {qid: qrels_all[qid] for qid in qids}

    if seen != set(qrels_all.keys()):
        unassigned = set(qrels_all.keys()) - seen
        raise ValueError(f"Unassigned qrels IDs remain: {sorted(unassigned)[:5]}")
    return partitioned


def _write_json(path: Path, payload: dict) -> str:
    """Write canonical UTF-8 JSON and return its SHA-256 digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return compute_sha256(path)


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify M2.8/M2.6 inputs and generate clean document-disjoint ViDoSeek split."
    )
    parser.add_argument("--bundle", type=Path, required=True, help="M2.8 bundle directory.")
    parser.add_argument("--vidoseek-json", type=Path, required=True, help="Path to vidoseek.json.")
    parser.add_argument("--raw-scores", type=Path, required=True, help="Path to M2.8 raw_scores.parquet.")
    parser.add_argument("--ocr", type=Path, required=True, help="Path to M2.6 resolved_pages.json.")
    parser.add_argument(
        "--out-cache",
        type=Path,
        required=True,
        help="External cache directory for splits_clean.json and separated qrels JSONs.",
    )
    parser.add_argument(
        "--manifest-out",
        type=Path,
        required=True,
        help="Committed manifest JSON path (zero OCR text and zero qrels content).",
    )
    parser.add_argument("--seed", type=int, default=20261209, help="Split RNG seed.")
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)

    raw_scores_sha = verify_sha256(args.raw_scores, EXPECTED_RAW_SCORES_SHA256)
    ocr_sha = verify_sha256(args.ocr, EXPECTED_OCR_SHA256)

    q_dev_path = args.bundle / "qrels_development.json"
    q_test_path = args.bundle / "qrels_test_sealed.json"
    q_dev_sha = compute_sha256(q_dev_path)
    q_test_sha = compute_sha256(q_test_path)
    vidoseek_sha = compute_sha256(args.vidoseek_json)

    vidoseek_data = json.loads(args.vidoseek_json.read_text(encoding="utf-8"))
    items = vidoseek_data["examples"]
    q_dev = json.loads(q_dev_path.read_text(encoding="utf-8"))
    q_test = json.loads(q_test_path.read_text(encoding="utf-8"))
    if set(q_dev.keys()) & set(q_test.keys()):
        raise ValueError("M2.8 development and test_sealed qrels overlap")
    qrels_all = {**q_dev, **q_test}

    split_result = build_clean_split(items, qrels_all, seed=args.seed)
    partitioned = partition_qrels(qrels_all, split_result["splits"])

    splits_cache_sha = _write_json(args.out_cache / "splits_clean.json", split_result)
    qrels_train_sha = _write_json(
        args.out_cache / "qrels_train_clean.json", partitioned["train_clean"]
    )
    qrels_val_sha = _write_json(
        args.out_cache / "qrels_val_clean.json", partitioned["val_clean"]
    )
    qrels_test_sha = _write_json(
        args.out_cache / "qrels_test_clean_sealed.json", partitioned["test_clean"]
    )

    manifest = {
        "schema_version": "1.0",
        "seed": args.seed,
        "inputs": {
            "raw_scores_parquet": {
                "filename": args.raw_scores.name,
                "sha256": raw_scores_sha,
            },
            "ocr_resolved_pages": {
                "filename": args.ocr.name,
                "sha256": ocr_sha,
            },
            "vidoseek_json": {
                "filename": args.vidoseek_json.name,
                "sha256": vidoseek_sha,
            },
            "m28_qrels_development": {
                "filename": q_dev_path.name,
                "sha256": q_dev_sha,
            },
            "m28_qrels_test_sealed": {
                "filename": q_test_path.name,
                "sha256": q_test_sha,
            },
        },
        "output_cache_sha256": {
            "splits_clean.json": splits_cache_sha,
            "qrels_train_clean.json": qrels_train_sha,
            "qrels_val_clean.json": qrels_val_sha,
            "qrels_test_clean_sealed.json": qrels_test_sha,
        },
        "splits": split_result["splits"],
        "doc_to_split": split_result["doc_to_split"],
        "doc_of_query": split_result["doc_of_query"],
        "component_count": split_result["component_count"],
        "stats": split_result["stats"],
    }
    _write_json(args.manifest_out, manifest)
    print(
        json.dumps(
            {
                "status": "ok",
                "total_queries": split_result["stats"]["total_queries"],
                "total_docs": split_result["stats"]["total_docs"],
                "component_count": split_result["component_count"],
                "splits": {
                    k: {
                        "queries": v["queries"],
                        "docs": v["docs"],
                    }
                    for k, v in split_result["stats"]["splits"].items()
                },
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
