"""Project the sealed L4 scores onto the page identifiers used by the PDF demo."""

import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory


SAMPLE = "00f9525a2659bdcd3f43e08ef8403a11284d1879_2"
METHODS = {"gate": "gate", "bge": "gate_bge", "qwen": "gate_qwen"}
SHA256 = {
    "cohort.json": "96cb42e46d2d2309d4dd35dfcf5288b286921424e3dba20a90e3df311f3d6698",
    "sealed-vidoseek-predictions.json": "a309b85d164553afdd2ce8305118ecf232d88c4a0c8926d0eab538775efc220a",
    "vidoseek-evaluation.json": "44ef55b3046b898afdc8afea0bbfea0ad8a7accb968c635076c0d90ca9a04a2c",
    "vidoseek-timings.json": "c7ab712269d95f2ee9d898e9dc7e3de4abf4a7bc513f7d7c221eac3bfa3d058f",
}


def checked_json(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256[path.name]:
        raise ValueError(f"Unexpected SHA-256 for {path.name}")
    return json.loads(raw)


def project(source, cohort_path):
    cohort = checked_json(cohort_path)
    sealed = checked_json(source / "sealed-vidoseek-predictions.json")
    evaluation = checked_json(source / "vidoseek-evaluation.json")
    timings = checked_json(source / "vidoseek-timings.json")["timings"]

    spec = importlib.util.spec_from_file_location("l4_prepare", source / "prepare.py")
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    with TemporaryDirectory() as folder:
        bundle, receipt, _ = original.prepare_vidoseek(Path(folder) / "vidoseek-test.json")
    if (receipt["pairs_sha256"] != sealed["pairs_sha256"]
            or bundle["queries"] != cohort["queries"] or sealed["qrels_read"] is not False
            or evaluation["predictions_sha256"] != SHA256["sealed-vidoseek-predictions.json"]):
        raise ValueError("The reconstructed pair pack, score seal and PDF cohort must match")

    pairs = defaultdict(list)
    pdf_pages = {page["page_id"] for page in cohort["pages"]}
    for i, (qid, page_id) in enumerate(bundle["pairs"]):
        pairs[qid].append((page_id, i))
    if (len(pairs) != 172 or set(pairs) != set(cohort["queries"])
            or any(len({page for page, _ in entries}) != 20 for entries in pairs.values())
            or not bundle["pages"].keys() <= pdf_pages):
        raise ValueError("Expected the same 172 top-20 query packs and known PDF pages")

    rows = {}
    gate_scores = sealed["scores"]["gate"]
    bge_scores = sealed["scores"]["gate_bge"]
    for query_id, candidates in pairs.items():
        gate = [page for page, _ in sorted(candidates, key=lambda item: (-gate_scores[item[1]], item[0]))]
        bge = [page for page, _ in sorted(candidates, key=lambda item: (-bge_scores[item[1]], item[0]))]
        rows[query_id] = {"gate": gate[:3], "bge": bge[:3], "before_rank": gate.index(bge[0]) + 1}

    sample = rows[SAMPLE]
    reports = evaluation["reports"]
    if (sample["before_rank"] != 3 or not sample["bge"][0].endswith("_page_0007")
            or reports["gate_bge"]["per_query"][SAMPLE]["mrr@10"] != 1
            or reports["gate"]["per_query"][SAMPLE]["mrr@10"] != 1 / 3):
        raise ValueError("The example must move the first relevant page from rank 3 to rank 1")

    metrics = {}
    for arm, report in METHODS.items():
        result = reports[report]
        reciprocal_ranks = [row["mrr@10"] for row in result["per_query"].values()]
        timing = timings.get({"bge": "bge", "qwen": "qwen-4b"}.get(arm))
        metrics[arm] = {"ndcg": result["mean"]["ndcg@10"],
                        "recall1": sum(value == 1 for value in reciprocal_ranks) / len(rows),
                        "recall3": sum(value >= 1 / 3 for value in reciprocal_ranks) / len(rows),
                        "rerank_ms": timing["mean_ms"] if timing else None}
    return {"sample": SAMPLE, "metrics": metrics,
            "source": {"pairs_sha256": sealed["pairs_sha256"], "inputs_sha256": SHA256},
            "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    options = parser.parse_args()
    bundle = project(options.source, options.cohort)
    output = Path(__file__).with_name("bge-replay.json")
    contents = json.dumps(bundle, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    output.write_text(contents, encoding="utf-8", newline="\n")
    print(f"{len(bundle['rows'])} queries, SHA-256 {hashlib.sha256(output.read_bytes()).hexdigest()}")
