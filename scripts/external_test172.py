"""Export, seal, and score external ViDoSeek rankings on the frozen F9 cohort."""

import argparse
import ast
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median, quantiles
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qpaf.jev.evaluation import _metrics  # noqa: E402
from qpaf.r7.sealed import SealedError, open_sealed_qrels  # noqa: E402


COHORT_SHA = "96cb42e46d2d2309d4dd35dfcf5288b286921424e3dba20a90e3df311f3d6698"
QUERY_COUNT = 172
PAGE_COUNT = 5385
QUERY_SHA = "e7994373c9fd5157cde0fb0c5a1440c37c275b85fa19b2b0b566f61d584c4ab4"
SPLIT_SHA = "d34210f901759a4f174da0c6c2e9b810616dcb33a71a0bd128a25d5d8d12e6f6"
PAGE_MANIFEST_SHA = "f09d8d5509b44291df6a4c3e7ff41a7e64241eeafff04ae514d96d867ab94d67"
QRELS_SHA = "05eaaa810e47d35d4eb06b3d36a05f03b002ec9d3c5ee6bce5fc27d2e336d154"
F9_COLUMNS = ("static", "qarf", "qpaf", "f7_static_qwen4b", "f9_qpaf_qwen4b")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def hashed_bytes(path, expected):
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError(f"{path.name}: SHA-256 differs")
    return data


def json_text(value):
    return json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def create_file(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as file:
        file.write(contents)


def read_cohort(path):
    data = hashed_bytes(path, COHORT_SHA)
    cohort = json.loads(data)
    queries = cohort["queries"]
    pages = {row["page_id"]: row for row in cohort["pages"]}
    if len(queries) != QUERY_COUNT or len(cohort["pages"]) != PAGE_COUNT or len(pages) != PAGE_COUNT:
        raise ValueError("cohort must contain 172 queries and 5,385 distinct pages")
    return digest(data), queries, pages


def prepare(args):
    queries_file = args.bundle / "queries.json"
    split_file = args.bundle / "splits" / "test_ids.txt"
    texts = json.loads(hashed_bytes(queries_file, QUERY_SHA))
    ids = hashed_bytes(split_file, SPLIT_SHA).decode("utf-8").splitlines()
    queries = {qid: texts[qid] for qid in ids}
    page_data = hashed_bytes(args.page_manifest, PAGE_MANIFEST_SHA)
    pages = [
        {"page_id": row["page_id"], "document_id": row["document_id"], "page_number": int(row["page_number"])}
        for row in csv.DictReader(page_data.decode("utf-8-sig").splitlines())
    ]
    if len(queries) != QUERY_COUNT or len(pages) != PAGE_COUNT or len({row["page_id"] for row in pages}) != PAGE_COUNT:
        raise ValueError("input must contain 172 distinct test queries and 5,385 distinct corpus pages")
    manifest = {
        "dataset": "vidoseek",
        "split": "TEST-172",
        "label_unit": "page",
        "inputs_sha256": {
            "queries": QUERY_SHA,
            "test_ids": SPLIT_SHA,
            "page_manifest": PAGE_MANIFEST_SHA,
        },
        "queries": queries,
        "pages": pages,
    }
    create_file(args.out, json_text(manifest))


def export_upstream(args):
    _, queries, _ = read_cohort(args.cohort)
    if args.format == "heaven":
        data = [{"id": qid, "query": text, "doc_ids": []} for qid, text in queries.items()]
    else:
        data = {"examples": [
            {
                "uid": qid,
                "query": text,
                "reference_answer": "",
                "meta_info": {"file_name": "", "reference_page": [], "source_type": "", "query_type": ""},
            }
            for qid, text in queries.items()
        ]}
    create_file(args.out, json_text(data))


def validate_rankings(rows, query_ids, page_ids):
    rankings = {}
    for row in rows:
        qid, pages = row["query_id"], row["page_ids"]
        if qid not in query_ids or qid in rankings:
            raise ValueError(f"unknown or duplicate query ID: {qid!r}")
        if not isinstance(pages, list) or any(not isinstance(page, str) or page not in page_ids for page in pages):
            raise ValueError(f"{qid}: ranking contains an unknown or invalid page ID")
        if len(pages) != len(set(pages)):
            raise ValueError(f"{qid}: duplicate page in ranking")
        rankings[qid] = row
    if rankings.keys() != query_ids:
        raise ValueError(f"ranking coverage differs, missing {len(query_ids - rankings.keys())} test queries")
    return rankings


def jsonl_rows(data):
    return [json.loads(line) for line in data.decode("utf-8-sig").splitlines() if line.strip()]


def premir_rows(path, queries):
    ids_by_text = {}
    for qid, question in queries.items():
        ids_by_text.setdefault(question, []).append(qid)
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            matches = ids_by_text.get(row["question"], [])
            if not matches:
                continue
            if len(matches) != 1:
                raise ValueError("PREMIR query text is ambiguous, export JSONL with query IDs")
            yield {"query_id": matches[0], "page_ids": ast.literal_eval(row["qclustered_sources"])}


def vidorag_rows(path, queries):
    for row in json.loads(path.read_bytes()):
        qid = row["uid"]
        if qid in queries and row.get("query") != queries[qid]:
            raise ValueError(f"{qid}: ViDoRAG query differs from the frozen query")
        pages = []
        for source in row["recall_result"]["source_nodes"]:
            node = source["node"]
            metadata = node.get("metadata", {})
            pages.append(node.get("image_path") or metadata.get("filename") or metadata["file_name"])
        result = {"query_id": qid, "page_ids": pages}
        if "latency_ms" in row:
            result["latency_ms"] = row["latency_ms"]
        yield result


def native_pages(pages):
    # Both upstream PDF renderers use a one-based page number in the filename.
    return {
        f'{page["document_id"]}_{page["page_number"]}{suffix}': page_id
        for page_id, page in pages.items()
        for suffix in ("", ".jpg", ".jpeg", ".png", ".txt")
    }


def normalize(args):
    _, queries, pages = read_cohort(args.cohort)
    page_map = json.loads(args.page_map.read_bytes()) if args.page_map else {}
    aliases = {}
    if args.format == "premir-csv":
        rows = premir_rows(args.input, queries)
        aliases = native_pages(pages)
    elif args.format == "vidorag-json":
        rows = vidorag_rows(args.input, queries)
        aliases = native_pages(pages)
    else:
        rows = jsonl_rows(args.input.read_bytes())
    normalized = []
    for row in rows:
        if not isinstance(row["page_ids"], list) or any(not isinstance(page, str) for page in row["page_ids"]):
            raise ValueError("native ranking must supply a list of page IDs")
        normal = dict(row)
        normal["page_ids"] = [
            page_map.get(page, aliases.get(page.replace("\\", "/").rsplit("/", 1)[-1], page))
            for page in normal["page_ids"]
        ]
        normalized.append(normal)
    by_query = validate_rankings(normalized, queries.keys(), pages)
    write_rankings(args.out, (by_query[qid] for qid in queries))


def write_rankings(path, rows):
    data = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows)
    create_file(path, data)


def replay_f9(args):
    _, queries, pages = read_cohort(args.cohort)
    archive_seal = json.loads(args.archive_seal.read_bytes())
    data = hashed_bytes(args.archive, archive_seal["sha256"])
    scores = {qid: {} for qid in queries}
    records = gzip.decompress(data).decode("utf-8").splitlines()
    for row in csv.DictReader(records):
        qid, page = row["query_id"], row["page_id"]
        score = float(row[args.column])
        if qid not in scores or page not in pages or page in scores[qid] or not math.isfinite(score):
            raise ValueError("archive contains an invalid, duplicate or unknown score")
        scores[qid][page] = score
    if any(not values for values in scores.values()):
        raise ValueError("archive does not cover all test queries")
    rows = (
        {"query_id": qid, "page_ids": sorted(values, key=lambda page: (-values[page], page))}
        for qid, values in scores.items()
    )
    write_rankings(args.out, rows)


def nonnegative(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError("latency, GPU seconds and pricing must be finite non-negative numbers")
    return value


def summarize_timing(args, rankings):
    latencies = [nonnegative(row["latency_ms"]) for row in rankings.values() if "latency_ms" in row]
    if not latencies and args.gpu_seconds is None:
        if args.usd_per_gpu_second is not None:
            raise ValueError("GPU unit pricing requires measured GPU seconds")
        return None
    if not args.device or not args.timing_scope:
        raise ValueError("measurements require --device and --timing-scope")
    if latencies and len(latencies) != QUERY_COUNT:
        raise ValueError("latency measurement must cover all 172 queries")
    timing = {"device": args.device, "scope": args.timing_scope}
    if latencies:
        timing.update(
            mean_ms=mean(latencies), p50_ms=median(latencies),
            p95_ms=quantiles(latencies, n=100, method="inclusive")[94],
        )
    if args.gpu_seconds is not None:
        timing["gpu_seconds"] = nonnegative(args.gpu_seconds)
    if args.usd_per_gpu_second is not None:
        if args.gpu_seconds is None:
            raise ValueError("GPU unit pricing requires measured GPU seconds")
        timing["usd_per_gpu_second"] = nonnegative(args.usd_per_gpu_second)
        timing["estimated_gpu_usd_per_1000"] = args.gpu_seconds * args.usd_per_gpu_second * 1000 / QUERY_COUNT
    return timing


def seal(args):
    cohort_hash, queries, pages = read_cohort(args.cohort)
    data = args.rankings.read_bytes()
    rankings = validate_rankings(jsonl_rows(data), queries.keys(), pages)
    receipt = {
        "method": args.method,
        "ranking_scope": args.ranking_scope,
        "cohort_sha256": cohort_hash,
        "rankings_sha256": digest(data),
        "query_count": QUERY_COUNT,
        "timing": summarize_timing(args, rankings),
        "sealed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    create_file(args.out, json_text(receipt))


def score(args):
    receipt = json.loads(args.seal.read_bytes())
    cohort_hash, queries, pages = read_cohort(args.cohort)
    data = args.rankings.read_bytes()
    if cohort_hash != receipt["cohort_sha256"] or digest(data) != receipt["rankings_sha256"]:
        raise ValueError("cohort or rankings have changed after sealing")
    rankings = validate_rankings(jsonl_rows(data), queries.keys(), pages)
    qrels = open_sealed_qrels(args.qrels, QRELS_SHA, list(queries))
    per_query = {}
    for qid, row in rankings.items():
        ranking = row["page_ids"]
        per_query[qid] = {
            metric: _metrics(ranking, qrels[qid], k)[metric]
            for k, metric in ((1, "recall@1"), (3, "recall@3"), (10, "ndcg@10"))
        }
    result = dict(receipt)
    result.update(
        qrels_sha256=QRELS_SHA,
        mean={metric: mean(row[metric] for row in per_query.values()) for metric in next(iter(per_query.values()))},
        per_query=per_query,
    )
    if args.out:
        create_file(args.out, json_text(result))
    else:
        print(json_text(result), end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("prepare", help="Export the pinned test queries and corpus page IDs without labels")
    command.add_argument("--bundle", required=True, type=Path)
    command.add_argument("--page-manifest", required=True, type=Path)
    command.add_argument("--out", required=True, type=Path)
    command.set_defaults(handler=prepare)

    command = commands.add_parser("export-upstream", help="Write label-free native query JSON")
    command.add_argument("--cohort", required=True, type=Path)
    command.add_argument("--format", required=True, choices=("heaven", "premir", "vidorag"))
    command.add_argument("--out", required=True, type=Path)
    command.set_defaults(handler=export_upstream)

    command = commands.add_parser("normalize", help="Normalize native ranking output without using test labels")
    command.add_argument("--cohort", required=True, type=Path)
    command.add_argument("--input", required=True, type=Path)
    command.add_argument("--format", choices=("jsonl", "premir-csv", "vidorag-json"), default="jsonl")
    command.add_argument("--page-map", type=Path)
    command.add_argument("--out", required=True, type=Path)
    command.set_defaults(handler=normalize)

    command = commands.add_parser("replay-f9", help="Convert previously sealed F9 scores into ranked page IDs")
    command.add_argument("--cohort", required=True, type=Path)
    command.add_argument("--archive", required=True, type=Path)
    command.add_argument("--archive-seal", required=True, type=Path)
    command.add_argument("--column", choices=F9_COLUMNS, default="f9_qpaf_qwen4b")
    command.add_argument("--out", required=True, type=Path)
    command.set_defaults(handler=replay_f9)

    command = commands.add_parser("seal", help="Validate and hash cohort and predictions before scoring")
    command.add_argument("--cohort", required=True, type=Path)
    command.add_argument("--rankings", required=True, type=Path)
    command.add_argument("--method", required=True)
    command.add_argument("--ranking-scope", required=True, choices=("full_corpus", "provided_candidate_pool"))
    command.add_argument("--device")
    command.add_argument("--timing-scope", choices=("online_retrieval", "rerank", "replay"))
    command.add_argument("--gpu-seconds", type=float)
    command.add_argument("--usd-per-gpu-second", type=float)
    command.add_argument("--out", required=True, type=Path)
    command.set_defaults(handler=seal)

    command = commands.add_parser("score", help="Compute Recall@1, Recall@3 and nDCG@10 from sealed predictions")
    command.add_argument("--cohort", required=True, type=Path)
    command.add_argument("--rankings", required=True, type=Path)
    command.add_argument("--seal", required=True, type=Path)
    command.add_argument("--qrels", required=True, type=Path)
    command.add_argument("--out", type=Path)
    command.set_defaults(handler=score)

    args = parser.parse_args()
    try:
        args.handler(args)
    except (OSError, ValueError, KeyError, TypeError, SyntaxError, SealedError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
