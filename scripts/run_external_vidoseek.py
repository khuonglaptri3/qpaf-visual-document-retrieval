"""Capture rankings from the pinned HEAVEN and ViDoRAG retrieval code."""

import argparse
import concurrent.futures
import csv
import json
import math
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

from external_test172 import create_file, json_text, native_pages, read_cohort, write_rankings


REVISIONS = {
    "heaven": "3eea5ca61f492d3fa18594d455ee10024932f851",
    "vidorag": "2c1ec39c5e3a04daa01f91545feaaa79512134bf",
    "premir": "6df9841dfdd2f3d87474948911126adbf8e2b298",
}


def page_columns(mapping, aliases):
    indices = list(mapping.values())
    if any(type(index) is not int for index in indices) or set(indices) != set(range(len(mapping))):
        raise ValueError("HEAVEN embedding map does not cover contiguous score columns")
    columns = [None] * len(mapping)
    for name, index in mapping.items():
        filename = name.replace("\\", "/").rsplit("/", 1)[-1]
        columns[index] = aliases.get(name) or aliases.get(filename) or aliases.get(Path(filename).stem)
    if None in columns or len(set(columns)) != len(columns):
        raise ValueError("HEAVEN page mapping has unknown or duplicate pages")
    return columns


def ranking(pages, scores, limit):
    values = dict(zip(pages, scores, strict=True))
    if any(not math.isfinite(value) for value in values.values()):
        raise ValueError("HEAVEN returned a non-finite page score")
    return sorted(values, key=lambda name: (-values[name], name))[:limit]


def vidorag_results(engine, queries):
    for qid, text in queries.items():
        start = perf_counter()
        result = engine.search(text)
        yield {
            "uid": qid, "query": text, "recall_result": result,
            "latency_ms": (perf_counter() - start) * 1000,
        }


def check_repo(repo, method):
    command = ["git", "-C", str(repo)]
    revision = subprocess.check_output([*command, "rev-parse", "HEAD"], text=True).strip()
    tracked = set(subprocess.check_output([*command, "diff", "HEAD", "--name-only"], text=True).splitlines())
    allowed = {"data/vidoseek/test_vidoseek.json"} if method == "premir" else set()
    if revision != REVISIONS[method] or tracked - allowed:
        raise ValueError(f"use the clean pinned {method} checkout at {REVISIONS[method]}")


def initialize_heaven(factory, native_stage2, dataset_dir, device):
    # The author's module sets this CLI variable only when invoked as __main__.
    native_stage2.args = SimpleNamespace(model="colqwen25")
    return factory(folder=dataset_dir, stage1_model="dse", stage2_model="colqwen25", device=device)


def check_heaven_query_order(rows, queries):
    if [(row["id"], row["query"]) for row in rows] != list(queries.items()) or any(row["doc_ids"] for row in rows):
        raise ValueError("HEAVEN query content and order must match the label-free TEST-172 export")


def run_heaven(args, queries, pages):
    sys.path.insert(0, str(args.repo / "retrieval" / "heaven"))
    from heaven import HEAVEN
    from preprocess import QueryPreprocessor
    import stage2
    import torch

    # The pinned upstream checkout reads its benchmark and embeddings from this path.
    benchmark = Path("/data/HEAVEN/benchmark") / args.dataset_dir
    raw_queries = json.loads((benchmark / "test.json").read_bytes())
    check_heaven_query_order(raw_queries, queries)
    mapping = json.loads((benchmark / "embeddings_mapping.json").read_bytes())
    aliases = native_pages(pages)
    aliases.update({page: page for page in pages})
    columns = page_columns(mapping, aliases)
    if set(columns) != set(pages):
        raise ValueError("HEAVEN index does not cover all 5,385 pinned pages")
    if not (benchmark / "test_tokenized.json").is_file():
        preprocessor = QueryPreprocessor(model="colqwen25")
        preprocessor.preprocess_dataset(args.dataset_dir)
    tokens = json.loads((benchmark / "test_tokenized.json").read_bytes())
    check_heaven_query_order(tokens, queries)
    if "query_pos_colqwen25" not in tokens[0]:
        QueryPreprocessor(model="colqwen25").add_pos_tags(args.dataset_dir)

    # Keep per-run score caches isolated. The native CLI aggregates by document
    # after this point, so export page scores before that aggregation.
    original = Path.cwd()
    with TemporaryDirectory(prefix="heaven-test172-") as path:
        try:
            os.chdir(path)
            runner = initialize_heaven(HEAVEN, stage2, args.dataset_dir, args.device)
            stage1 = runner.stage1
            first, second = stage1.compute_scores()
            first_stage, _ = stage1.filter_and_combine(first, second)
            cache_key = f"_rf{stage1.reduction_factor}_alpha{stage1.alpha}_filter{stage1.filter_ratio}"
            cache_dir = Path("score_cache")
            cache_dir.mkdir(exist_ok=True)
            torch.save(first_stage.cpu(), cache_dir / f"stage1_{args.dataset_dir}_dse{cache_key}.pt")
            runner.stage2.stage1_key = cache_key
            runner.stage2._load_or_compute_scores()
            scores = runner.stage2.filter_and_combine().detach().cpu().tolist()
            qids = [row["id"] for row in runner.stage2.data]
        finally:
            os.chdir(original)
    rows = (
        {"query_id": qid, "page_ids": ranking(columns, vector, 20)}
        for qid, vector in zip(qids, scores, strict=True)
    )
    write_rankings(args.out, rows)


def check_vidorag_pages(dataset, pages):
    for page in pages:
        stem = f'{page["document_id"]}_{page["page_number"]}'
        files = (
            dataset / "img" / f"{stem}.jpg",
            dataset / "colqwen_ingestion" / f"{stem}.node",
            dataset / "nv_ingestion" / f"{stem}.node",
            dataset / "bge_ingestion" / f"{stem}.node",
        )
        for path in files:
            if not path.is_file():
                raise ValueError(f"ViDoRAG corpus index is missing {path}")


def run_vidorag(args, queries, pages):
    original = Path.cwd()
    sys.path.insert(0, str(args.repo))
    try:
        os.chdir(args.repo)
        from search_engine import HybridSearchEngine

        dataset = Path("data") / args.dataset_dir
        examples = json.loads((dataset / "rag_dataset.json").read_bytes())["examples"]
        if (
            {row["uid"]: row["query"] for row in examples} != queries
            or any(row["reference_answer"] or row["meta_info"]["reference_page"] for row in examples)
        ):
            raise ValueError("ViDoRAG rag_dataset.json must be the exported label-free TEST-172 file")
        check_vidorag_pages(dataset, pages.values())
        engine = HybridSearchEngine(args.dataset_dir, embed_model_name_text="nvidia/NV-Embed-v2", gmm=True)
        engine.search(next(iter(queries.values())))
        results = list(vidorag_results(engine, queries))
    finally:
        os.chdir(original)
    create_file(args.out, json_text(results))


def premir_submission_order(futures):
    # Native qcluster.py assigns its results by list position after collecting.
    # Keep that position equal to the original row, independent of API completion order.
    return iter(futures)


def check_premir_csv(path, queries):
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    if any(row["answer"].strip() or row["source_title"].strip() not in ("", "[]") for row in rows):
        raise ValueError("PREMIR retrieval CSV contains answers or sources")
    if sorted(row["question"] for row in rows) != sorted(queries.values()):
        raise ValueError("PREMIR retrieval CSV must cover exactly the frozen question texts")


def run_premir(args, queries):
    if args.input is None:
        raise ValueError("PREMIR requires --input with retrieval.py's CSV")
    native = args.repo / "data" / "vidoseek" / "test_vidoseek.json"
    examples = json.loads(native.read_bytes())["examples"]
    if (
        {row["uid"]: row["query"] for row in examples} != queries
        or any(row["reference_answer"] or row["meta_info"]["reference_page"] for row in examples)
    ):
        raise ValueError("PREMIR must use the exported label-free TEST-172 query file")
    check_premir_csv(args.input, queries)
    source = args.repo / "src"
    sys.path.insert(0, str(source))
    script = source / "qcluster.py"
    original = Path.cwd()
    with TemporaryDirectory(prefix="premir-test172-") as path:
        incoming = Path(path) / "retrieval.csv"
        shutil.copyfile(args.input, incoming)
        cli = [str(script), "--file_path", str(incoming), "--dataset", "vidoseek", "--top_k", "170",
               "--qclusterer", "gpt-4o"]
        try:
            os.chdir(source)
            with patch.object(sys, "argv", cli), patch.object(concurrent.futures, "as_completed", premir_submission_order):
                runpy.run_path(str(script), run_name="__main__")
        finally:
            os.chdir(original)
        create_file(args.out, (incoming.parent / "retrieval_qcluster.csv").read_text(encoding="utf-8-sig"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=tuple(REVISIONS))
    parser.add_argument("--repo", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--cohort", required=True, type=Path)
    parser.add_argument("--out", required=True, type=lambda path: Path(path).resolve())
    parser.add_argument("--dataset-dir", default="ViDoSeek")
    parser.add_argument("--input", type=lambda path: Path(path).resolve(), help="Native PREMIR retrieval CSV")
    parser.add_argument("--device", default="0", help="CUDA device index for HEAVEN")
    args = parser.parse_args()
    try:
        if args.out.exists():
            raise FileExistsError(args.out)
        check_repo(args.repo, args.method)
        _, queries, pages = read_cohort(args.cohort)
        if args.method == "heaven":
            run_heaven(args, queries, pages)
        elif args.method == "vidorag":
            run_vidorag(args, queries, pages)
        else:
            run_premir(args, queries)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
