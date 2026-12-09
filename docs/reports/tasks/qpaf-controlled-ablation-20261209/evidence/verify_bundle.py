"""Independent end-to-end verification suite for controlled ablation evidence."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

RATE_USD_PER_S = 0.000206
HARD_CAP_USD = 5.0
PRIMARY_NDCG_TOL = -0.005
PRIMARY_HIT1_TOL = -0.01
PARITY_TOL = 1e-12
FLOAT_TOL = 1e-12

TASK_REL = "docs/reports/tasks/qpaf-controlled-ablation-20261209"
BRANCH_BASE_REF = "e0fd7d1"
UNITTEST_OK_RE = re.compile(r"(?m)^OK(?:\s*\([^)]*\))?\s*$")

EXPECTED_SEAL_SPECS = (
    (
        "vidoseek-test172",
        "vidoseek-test172-predictions.seal.json",
        ("file", "vidoseek-test172-results.json"),
        ".cache/controlled-ablation-20261209/vidoseek_run/vidoseek-test172-predictions.json",
    ),
    (
        "vidoseek-clean",
        "vidoseek-clean-predictions.seal.json",
        ("file", "vidoseek-clean-results.json"),
        ".cache/controlled-ablation-20261209/vidoseek_run/vidoseek-clean-predictions.json",
    ),
    (
        "vidore-hr",
        "vidore-hr-predictions.seal.json",
        ("vidore_domain", "hr"),
        ".cache/controlled-ablation-20261209/vidore_run/hr/predictions.json",
    ),
    (
        "vidore-pharmaceuticals",
        "vidore-pharmaceuticals-predictions.seal.json",
        ("vidore_domain", "pharmaceuticals"),
        ".cache/controlled-ablation-20261209/vidore_run/pharmaceuticals/predictions.json",
    ),
    (
        "vidore-industrial",
        "vidore-industrial-predictions.seal.json",
        ("vidore_domain", "industrial"),
        ".cache/controlled-ablation-20261209/vidore_run/industrial/predictions.json",
    ),
    (
        "vidore-pooled",
        "vidore-pooled-predictions.seal.json",
        ("vidore_pooled", None),
        ".cache/controlled-ablation-20261209/vidore_run/pooled/predictions.json",
    ),
)

JSON_FILES_TO_CHECK_FINITE = (
    "budget-ledger.json",
    "frozen-policy.json",
    "vidoseek-clean-split-manifest.json",
    "vidoseek-gates-summary.json",
    "vidoseek-cache-manifest.json",
    "vidoseek-bf16-parity.json",
    "vidoseek-bf16-parity-postopen.json",
    "vidoseek-historical-replay.json",
    "vidoseek-test172-predictions.seal.json",
    "vidoseek-test172-results.json",
    "vidoseek-clean-predictions.seal.json",
    "vidoseek-clean-results.json",
    "vidore-queries-manifest.json",
    "vidore-stage1-summary.json",
    "vidore-hr-predictions.seal.json",
    "vidore-pharmaceuticals-predictions.seal.json",
    "vidore-industrial-predictions.seal.json",
    "vidore-pooled-predictions.seal.json",
    "vidore-predictions.seal.json",
    "vidore-results.json",
)

EXPECTED_VIDORE_DOMAINS = {
    "hr": {"queries": 318, "docs": 14, "pages": 1110, "clusters": 6},
    "pharmaceuticals": {"queries": 364, "docs": 52, "pages": 2313, "clusters": 23},
    "industrial": {"queries": 283, "docs": 27, "pages": 5244, "clusters": 7},
}

FORBIDDEN_PATH_PATTERNS = (
    re.compile(r"\.parquet$", re.IGNORECASE),
    re.compile(r"resolved_pages\.json$", re.IGNORECASE),
    re.compile(r"qrels_.*clean.*\.json$", re.IGNORECASE),
    re.compile(r"(?:^|/)(?:raw_ocr|raw_markdown).*", re.IGNORECASE),
    re.compile(r"\.(?:pt|pth|ckpt|safetensors)$", re.IGNORECASE),
)

HISTORICAL_ARMS = (
    "static",
    "qarf",
    "qpaf",
    "f7_static_qwen4b",
    "f9_qpaf_qwen4b",
)


def sha256_file(path: Path) -> str:
    """Return hex SHA-256 digest of `path`."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_worktree_root(start: Path) -> Path:
    """Locate the worktree root containing `TASK_REL/superpowers/spec.md`."""
    for base in (start, *start.parents):
        if (base / TASK_REL / "superpowers" / "spec.md").is_file():
            return base
    raise FileNotFoundError(f"Could not locate worktree root containing {TASK_REL}/superpowers/spec.md")


def find_ancestor_path(start: Path, relative_path: str) -> Path | None:
    """Locate `relative_path` under `start` or any ancestor directory."""
    for base in (start, *start.parents):
        candidate = base / relative_path
        if candidate.exists():
            return candidate
    return None


def _run_cmd(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def _assert_all_finite(obj: Any, prefix: str = "") -> list[str]:
    """Return list of paths containing non-finite floats (`NaN` or `Inf`)."""
    bad: list[str] = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(f"{prefix}={obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            sub = f"{prefix}.{k}" if prefix else str(k)
            bad.extend(_assert_all_finite(v, sub))
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            bad.extend(_assert_all_finite(v, f"{prefix}[{idx}]"))
    return bad


def check_unit_tests(worktree_root: Path) -> dict[str, Any]:
    """Check 1: independently run ablation and baseline external unittest suites."""
    suites = (
        ("ablation", [sys.executable, "-m", "unittest", f"{TASK_REL}/evidence/test_ablation.py", "-v"], 22),
        (
            "baseline_external",
            [
                sys.executable,
                "-m",
                "unittest",
                "tests/test_external_test172.py",
                "tests/test_external_upstream_export.py",
                "-v",
            ],
            12,
        ),
    )
    results: dict[str, Any] = {}
    all_ok = True
    for name, cmd, min_expected in suites:
        proc = _run_cmd(cmd, cwd=worktree_root)
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        match = re.search(r"Ran\s+(\d+)\s+tests?\s+in\s+([0-9.]+)s", combined)
        ran_count = int(match.group(1)) if match else 0
        ok_status = (
            proc.returncode == 0
            and ran_count >= min_expected
            and UNITTEST_OK_RE.search(combined) is not None
        )
        if not ok_status:
            all_ok = False
        results[name] = {
            "passed": ok_status,
            "returncode": proc.returncode,
            "ran_tests": ran_count,
            "min_expected": min_expected,
            "duration_seconds": float(match.group(2)) if match else None,
        }
    return {"passed": all_ok, "suites": results}


def check_seals_and_opening(
    worktree_root: Path,
    ev_dir: Path,
    *,
    require_local_cache: bool = False,
) -> dict[str, Any]:
    """Check 2: verify every seal's qrels_read=False, policy/prediction hashes, and UTC order."""
    policy_path = ev_dir / "frozen-policy.json"
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    policy_sha = sha256_file(policy_path)
    vidore_results = json.loads((ev_dir / "vidore-results.json").read_text(encoding="utf-8"))

    details: dict[str, Any] = {}
    all_ok = policy.get("qrels_test_read") is False

    for label, seal_file, res_spec, cache_rel in EXPECTED_SEAL_SPECS:
        seal_path = ev_dir / seal_file
        seal = json.loads(seal_path.read_text(encoding="utf-8"))
        kind, key = res_spec
        if kind == "file":
            res_obj = json.loads((ev_dir / str(key)).read_text(encoding="utf-8"))
        elif kind == "vidore_domain":
            res_obj = vidore_results["domains"][str(key)]
        else:
            res_obj = vidore_results["pooled"]

        sealed_dt = datetime.fromisoformat(seal["sealed_utc"])
        opened_dt = datetime.fromisoformat(res_obj["opened_utc"])
        cache_path = find_ancestor_path(worktree_root, cache_rel)
        cache_exists = cache_path is not None and cache_path.is_file()
        cache_sha = sha256_file(cache_path) if cache_exists else None
        cache_size = cache_path.stat().st_size if cache_exists else None
        if cache_exists:
            cache_checked = True
            cache_sha_matches: bool | None = cache_sha == seal.get("predictions_sha256")
            cache_size_matches: bool | None = cache_size == seal.get("predictions_size_bytes")
            cache_ok = bool(cache_sha_matches and cache_size_matches)
        else:
            cache_checked = False
            cache_sha_matches = None
            cache_size_matches = None
            cache_ok = not require_local_cache

        ok = (
            seal.get("qrels_read") is False
            and seal.get("policy_sha256") == policy_sha
            and res_obj.get("policy_sha256") == policy_sha
            and res_obj.get("predictions_sha256") == seal.get("predictions_sha256")
            and res_obj.get("seal") == seal
            and sealed_dt < opened_dt
            and cache_ok
        )
        if not ok:
            all_ok = False
        details[label] = {
            "passed": ok,
            "qrels_read": seal.get("qrels_read"),
            "policy_sha256_matches": seal.get("policy_sha256") == policy_sha,
            "result_seal_exact_match": res_obj.get("seal") == seal,
            "sealed_utc": seal.get("sealed_utc"),
            "opened_utc": res_obj.get("opened_utc"),
            "sealed_before_opened": sealed_dt < opened_dt,
            "cache_file_found": cache_exists,
            "cache_checked": cache_checked,
            "cache_sha256_matches": cache_sha_matches,
            "cache_size_matches": cache_size_matches,
            "query_count": seal.get("query_count"),
        }

    agg_seal = json.loads((ev_dir / "vidore-predictions.seal.json").read_text(encoding="utf-8"))
    agg_ok = (
        agg_seal.get("qrels_read") is False
        and agg_seal.get("policy_sha256") == policy_sha
        and agg_seal.get("seals", {}).get("hr") == json.loads((ev_dir / "vidore-hr-predictions.seal.json").read_text(encoding="utf-8"))
        and agg_seal.get("seals", {}).get("pharmaceuticals") == json.loads((ev_dir / "vidore-pharmaceuticals-predictions.seal.json").read_text(encoding="utf-8"))
        and agg_seal.get("seals", {}).get("industrial") == json.loads((ev_dir / "vidore-industrial-predictions.seal.json").read_text(encoding="utf-8"))
        and agg_seal.get("seals", {}).get("pooled") == json.loads((ev_dir / "vidore-pooled-predictions.seal.json").read_text(encoding="utf-8"))
    )
    if not agg_ok:
        all_ok = False
    return {
        "passed": all_ok,
        "require_local_cache": require_local_cache,
        "policy_sha256": policy_sha,
        "policy_qrels_test_read": policy.get("qrels_test_read"),
        "aggregate_vidore_seal_ok": agg_ok,
        "seals": details,
    }


def _independent_binary_metrics(ranked_pages: list[str], positive_pages: set[str]) -> dict[str, float]:
    """Compute binary nDCG@10 and Recall@1/3/20 directly from ranked page IDs."""
    num_pos = len(positive_pages)
    if num_pos == 0:
        return {"ndcg10": 0.0, "recall1": 0.0, "recall3": 0.0, "recall20": 0.0}
    dcg = 0.0
    for idx, pid in enumerate(ranked_pages[:10]):
        if pid in positive_pages:
            dcg += 1.0 / math.log2(idx + 2)
    idcg = sum(1.0 / math.log2(idx + 2) for idx in range(min(num_pos, 10)))
    ndcg10 = dcg / idcg if idcg > 0.0 else 0.0
    return {
        "ndcg10": ndcg10,
        "recall1": len(set(ranked_pages[:1]) & positive_pages) / num_pos,
        "recall3": len(set(ranked_pages[:3]) & positive_pages) / num_pos,
        "recall20": len(set(ranked_pages[:20]) & positive_pages) / num_pos,
    }


def check_historical_replay(worktree_root: Path, ev_dir: Path) -> dict[str, Any]:
    """Check 3: independently replay TEST-172 CSV predictions and verify <= 1e-12 vs heldout_result.json."""
    pred_gz = find_ancestor_path(worktree_root, "results/lab/vidoseek/heldout/test_predictions.csv.gz")
    heldout_path = find_ancestor_path(worktree_root, "results/lab/vidoseek/heldout/heldout_result.json")
    qrels_path = find_ancestor_path(
        worktree_root,
        "results/m2.8/RUN-QPAF-M2_8-EXPANSION-001-20261021T042029Z-A01/bundle/qrels_test_sealed.json",
    )
    replay_evidence = json.loads((ev_dir / "vidoseek-historical-replay.json").read_text(encoding="utf-8"))
    if pred_gz is None or heldout_path is None or qrels_path is None:
        return {"passed": False, "error": "Missing historical replay input file"}

    heldout = json.loads(heldout_path.read_text(encoding="utf-8"))
    qrels_raw = json.loads(qrels_path.read_text(encoding="utf-8"))
    qrels_pos = {qid: {pid for pid, grade in pages.items() if int(grade) > 0} for qid, pages in qrels_raw.items()}

    grouped: dict[str, dict[str, list[tuple[float, str]]]] = {
        row_name: defaultdict(list) for row_name in HISTORICAL_ARMS
    }
    with gzip.open(pred_gz, mode="rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            qid = row["query_id"]
            pid = row["page_id"]
            for arm_name in HISTORICAL_ARMS:
                grouped[arm_name][qid].append((float(row[arm_name]), pid))

    qids = sorted(heldout["per_query"]["f9_qpaf_qwen4b"].keys())
    max_diff_vs_heldout = 0.0
    max_diff_vs_evidence = abs(float(replay_evidence["parity_max_abs_diff"]))
    row_diffs: dict[str, dict[str, float]] = {}

    for arm_name in HISTORICAL_ARMS:
        sums = {"ndcg10": 0.0, "recall1": 0.0, "recall3": 0.0}
        for qid in qids:
            # Stable rank descending by score, tie-break by page_id UTF-8 bytes ascending.
            ordered = sorted(grouped[arm_name][qid], key=lambda item: (-item[0], item[1].encode("utf-8")))
            ranked_pages = [pid for _, pid in ordered]
            metrics = _independent_binary_metrics(ranked_pages, qrels_pos.get(qid, set()))
            for metric in ("ndcg10", "recall1", "recall3"):
                sums[metric] += metrics[metric]
                d_h = abs(metrics[metric] - heldout["per_query"][arm_name][qid][metric])
                d_e = abs(metrics[metric] - replay_evidence["per_query"][arm_name][qid][metric])
                max_diff_vs_heldout = max(max_diff_vs_heldout, d_h)
                max_diff_vs_evidence = max(max_diff_vs_evidence, d_e)
        row_diffs[arm_name] = {}
        for metric in ("ndcg10", "recall1", "recall3"):
            mean_val = sums[metric] / len(qids)
            d_mean_h = abs(mean_val - heldout["mean"][arm_name][metric])
            d_mean_e = abs(mean_val - replay_evidence["mean"][arm_name][metric])
            max_diff_vs_heldout = max(max_diff_vs_heldout, d_mean_h)
            max_diff_vs_evidence = max(max_diff_vs_evidence, d_mean_e)
            row_diffs[arm_name][metric] = d_mean_h

    passed = (
        len(qids) == 172
        and float(replay_evidence["parity_max_abs_diff"]) <= PARITY_TOL
        and max_diff_vs_heldout <= PARITY_TOL
        and max_diff_vs_evidence <= PARITY_TOL
    )
    return {
        "passed": passed,
        "queries": len(qids),
        "evidence_parity_max_abs_diff": replay_evidence["parity_max_abs_diff"],
        "independent_max_abs_diff_vs_heldout": max_diff_vs_heldout,
        "independent_max_abs_diff_vs_evidence": max_diff_vs_evidence,
        "mean_diffs_vs_heldout": row_diffs,
    }


def _recompute_non_inferiority(comp_block: dict[str, Any], top1_metric: str) -> dict[str, Any]:
    ndcg_low = float(comp_block["ndcg10"]["ci95"][0])
    top1_low = float(comp_block[top1_metric]["ci95"][0])
    ndcg_pass = ndcg_low > PRIMARY_NDCG_TOL
    hit1_pass = top1_low > PRIMARY_HIT1_TOL
    return {
        "ndcg10_ci95_lower": ndcg_low,
        "hit1_ci95_lower": top1_low,
        "ndcg10_pass": ndcg_pass,
        "hit1_pass": hit1_pass,
        "passed": ndcg_pass and hit1_pass,
        "ndcg_tol": PRIMARY_NDCG_TOL,
        "hit1_tol": PRIMARY_HIT1_TOL,
    }


def _check_macro_recomputation(vidore: dict[str, Any]) -> tuple[bool, float]:
    domains = vidore["domains"]
    macro = vidore["macro_domain"]
    max_diff = 0.0

    for src, src_block in macro["table_a"].items():
        for arm, arm_metrics in src_block["mean"].items():
            for metric, stored_val in arm_metrics.items():
                expected = sum(domains[d]["table_a"][src]["mean"][arm][metric] for d in EXPECTED_VIDORE_DOMAINS) / 3.0
                max_diff = max(max_diff, abs(stored_val - expected))

    for src, src_block in macro["table_b"]["by_shortlist"].items():
        for subkey, sub_obj in src_block.items():
            for metric, stored_val in sub_obj["mean"].items():
                expected = sum(
                    domains[d]["table_b"]["by_shortlist"][src][subkey]["mean"][metric]
                    for d in EXPECTED_VIDORE_DOMAINS
                ) / 3.0
                max_diff = max(max_diff, abs(stored_val - expected))

    for arm, arm_metrics in macro["table_c"]["mean"].items():
        for metric, stored_val in arm_metrics.items():
            expected = sum(domains[d]["table_c"]["mean"][arm][metric] for d in EXPECTED_VIDORE_DOMAINS) / 3.0
            max_diff = max(max_diff, abs(stored_val - expected))

    return max_diff <= FLOAT_TOL, max_diff


def check_results_and_invariants(ev_dir: Path) -> dict[str, Any]:
    """Check 4: finite check, NI verdict recomputation, macro check, and dataset counts."""
    nonfinite: dict[str, list[str]] = {}
    for fname in JSON_FILES_TO_CHECK_FINITE:
        data = json.loads((ev_dir / fname).read_text(encoding="utf-8"))
        bad = _assert_all_finite(data, fname)
        if bad:
            nonfinite[fname] = bad

    vidore = json.loads((ev_dir / "vidore-results.json").read_text(encoding="utf-8"))
    stage1 = json.loads((ev_dir / "vidore-stage1-summary.json").read_text(encoding="utf-8"))
    q_manifest = json.loads((ev_dir / "vidore-queries-manifest.json").read_text(encoding="utf-8"))
    clean_res = json.loads((ev_dir / "vidoseek-clean-results.json").read_text(encoding="utf-8"))
    t172_res = json.loads((ev_dir / "vidoseek-test172-results.json").read_text(encoding="utf-8"))
    split_man = json.loads((ev_dir / "vidoseek-clean-split-manifest.json").read_text(encoding="utf-8"))

    # Recompute primary confirmatory verdict directly from pooled Table A S=static comparison.
    pooled_comp = vidore["pooled"]["table_a"]["static"]["comparisons"]["static+qwen4b - qpaf_sa+qwen4b"]
    recomputed_primary = _recompute_non_inferiority(pooled_comp, "hit1")
    stored_primary = vidore["primary_confirmatory_test"]["verdict"]
    stored_pooled_ni = vidore["pooled"]["primary_non_inferiority"]
    primary_matches = (
        recomputed_primary["passed"] == stored_primary["passed"]
        and recomputed_primary["ndcg10_pass"] == stored_primary["ndcg10_pass"]
        and recomputed_primary["hit1_pass"] == stored_primary["hit1_pass"]
        and abs(recomputed_primary["ndcg10_ci95_lower"] - stored_primary["ndcg10_ci95_lower"]) <= FLOAT_TOL
        and abs(recomputed_primary["hit1_ci95_lower"] - stored_primary["hit1_ci95_lower"]) <= FLOAT_TOL
        and stored_primary == stored_pooled_ni
    )

    recomputed_clean_ni = _recompute_non_inferiority(
        clean_res["table_a"]["static"]["comparisons"]["static+qwen4b - qpaf_sa+qwen4b"], "recall1"
    )
    clean_ni_matches = recomputed_clean_ni["passed"] == clean_res["primary_non_inferiority"]["passed"]
    recomputed_t172_ni = _recompute_non_inferiority(
        t172_res["table_a"]["static"]["comparisons"]["static+qwen4b - qpaf_sa+qwen4b"], "recall1"
    )
    t172_ni_matches = recomputed_t172_ni["passed"] == t172_res["primary_non_inferiority"]["passed"]

    macro_ok, macro_max_diff = _check_macro_recomputation(vidore)

    # Check ViDoRe domain and pooled counts (queries, PDFs, pages, clusters, zero-pos).
    vidore_counts_ok = True
    for dom, exp in EXPECTED_VIDORE_DOMAINS.items():
        dv = vidore["domains"][dom]
        sm = stage1["domains"][dom]["manifest"]
        qm = q_manifest["domains"][dom]
        qv = vidore["qrels_validation"][dom]
        dom_ok = (
            dv["queries"] == exp["queries"]
            and dv["clusters"] == exp["clusters"]
            and dv["queries_without_positive"] == 0
            and sm["query_count"] == exp["queries"]
            and sm["doc_count"] == exp["docs"]
            and sm["page_count"] == exp["pages"]
            and qm["english_query_count"] == exp["queries"]
            and qm["unique_english_query_ids"] == exp["queries"]
            and qv["queries_without_positive"] == 0
        )
        if not dom_ok:
            vidore_counts_ok = False

    pooled_counts_ok = (
        vidore["pooled"]["queries"] == 965
        and vidore["pooled"]["clusters"] == 36
        and vidore["pooled"]["queries_without_positive"] == 0
        and stage1["totals"]["docs"] == 93
        and stage1["totals"]["pages"] == 8667
        and stage1["totals"]["queries"] == 965
        and q_manifest["total_english_queries"] == 965
    )

    # Check ViDoSeek clean split disjointness & exact counts + TEST-172 counts.
    splits = split_man["splits"]
    doc_of_q = split_man["doc_of_query"]
    q_train, q_val, q_test = set(splits["train_clean"]), set(splits["val_clean"]), set(splits["test_clean"])
    d_train = {doc_of_q[q] for q in q_train}
    d_val = {doc_of_q[q] for q in q_val}
    d_test = {doc_of_q[q] for q in q_test}
    f_train = {q.rsplit("_", 1)[0] for q in q_train}
    f_val = {q.rsplit("_", 1)[0] for q in q_val}
    f_test = {q.rsplit("_", 1)[0] for q in q_test}
    vidoseek_ok = (
        len(q_train) == 743
        and len(q_val) == 171
        and len(q_test) == 228
        and len(q_train | q_val | q_test) == 1142
        and not (q_train & q_val)
        and not (q_train & q_test)
        and not (q_val & q_test)
        and not (d_train & d_val)
        and not (d_train & d_test)
        and not (d_val & d_test)
        and len(d_train) == 189
        and len(d_val) == 43
        and len(d_test) == 58
        and not (f_train & f_val)
        and not (f_train & f_test)
        and not (f_val & f_test)
        and clean_res["queries"] == 228
        and clean_res["clusters"] == 58
        and clean_res["queries_without_positive"] == 0
        and t172_res["queries"] == 172
        and t172_res["clusters"] == 131
        and t172_res["queries_without_positive"] == 0
    )

    passed = (
        not nonfinite
        and primary_matches
        and recomputed_primary["passed"] is True
        and clean_ni_matches
        and t172_ni_matches
        and macro_ok
        and vidore_counts_ok
        and pooled_counts_ok
        and vidoseek_ok
    )
    return {
        "passed": passed,
        "nonfinite_values": nonfinite,
        "primary_confirmatory_recomputed": recomputed_primary,
        "primary_verdict_matches": primary_matches,
        "clean_ni_matches": clean_ni_matches,
        "test172_ni_matches": t172_ni_matches,
        "macro_domain_ok": macro_ok,
        "macro_domain_max_abs_diff": macro_max_diff,
        "vidore_counts_ok": vidore_counts_ok,
        "pooled_counts_ok": pooled_counts_ok,
        "vidoseek_counts_and_disjointness_ok": vidoseek_ok,
        "corpus_note": "93 unique corpus PDFs (14 hr + 52 pharmaceuticals + 27 industrial) = 97 HF pdfs/ entries minus 4 non-PDF metadata files",
    }


def check_budget_ledger(ev_dir: Path) -> dict[str, Any]:
    """Check 5: recompute GPU-seconds and USD spend directly from budget-ledger entries."""
    ledger = json.loads((ev_dir / "budget-ledger.json").read_text(encoding="utf-8"))
    stage1 = json.loads((ev_dir / "vidore-stage1-summary.json").read_text(encoding="utf-8"))
    entries = ledger["entries"]

    entry_diff_max = 0.0
    rate_ok = True
    gpu_sum = 0.0
    usd_sum = 0.0
    by_step: dict[str, dict[str, Any]] = {}
    for item in entries:
        rate = float(item["rate_usd_per_s"])
        gpu_s = float(item["gpu_seconds"])
        cost = float(item["cost_usd"])
        if abs(rate - RATE_USD_PER_S) > FLOAT_TOL:
            rate_ok = False
        recomputed = gpu_s * rate
        entry_diff_max = max(entry_diff_max, abs(cost - recomputed))
        gpu_sum += gpu_s
        usd_sum += recomputed
        by_step[item["step_id"]] = {"gpu_seconds": gpu_s, "cost_usd": recomputed, "app_id": item["metadata"]["app_id"]}

    cap = float(ledger["cap_usd"])
    total_gpu_diff = abs(gpu_sum - float(ledger["total_gpu_seconds"]))
    total_usd_diff = abs(usd_sum - float(ledger["total_usd"]))
    rem_diff = abs((cap - usd_sum) - float(ledger["remaining_usd"]))

    s1_gpu = sum(by_step[f"vidore-stage1:vidore_v3_{d}"]["gpu_seconds"] for d in EXPECTED_VIDORE_DOMAINS)
    s1_usd = sum(by_step[f"vidore-stage1:vidore_v3_{d}"]["cost_usd"] for d in EXPECTED_VIDORE_DOMAINS)
    s1_ok = (
        abs(s1_gpu - float(stage1["totals"]["gpu_seconds"])) <= 1e-9
        and abs(s1_usd - float(stage1["totals"]["estimated_cost_usd"])) <= 1e-9
    )

    passed = (
        rate_ok
        and entry_diff_max <= 1e-12
        and total_gpu_diff <= 1e-9
        and total_usd_diff <= 1e-9
        and rem_diff <= 1e-9
        and abs(cap - HARD_CAP_USD) <= 1e-12
        and usd_sum <= HARD_CAP_USD
        and s1_ok
    )
    return {
        "passed": passed,
        "entry_count": len(entries),
        "recomputed_gpu_seconds": gpu_sum,
        "recomputed_total_usd": usd_sum,
        "cap_usd": cap,
        "remaining_usd": cap - usd_sum,
        "within_cap": usd_sum <= HARD_CAP_USD,
        "stage1_summary_matches_ledger": s1_ok,
        "max_recompute_diff": max(entry_diff_max, total_gpu_diff, total_usd_diff, rem_diff),
    }


def _matches_forbidden(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/")
    return any(pattern.search(norm) for pattern in FORBIDDEN_PATH_PATTERNS)


def _list_task_files_git(worktree_root: Path) -> set[str]:
    """Return tracked and non-ignored untracked relative POSIX paths under TASK_REL."""
    tracked = _run_cmd(["git", "ls-files", TASK_REL], cwd=worktree_root)
    untracked = _run_cmd(["git", "ls-files", "--others", "--exclude-standard", TASK_REL], cwd=worktree_root)
    if tracked.returncode != 0 or untracked.returncode != 0:
        raise RuntimeError(f"git ls-files failed: {tracked.stderr} {untracked.stderr}")
    paths = set()
    for out in (tracked.stdout, untracked.stdout):
        for line in out.splitlines():
            item = line.strip().replace("\\", "/")
            if item and not item.endswith(".pyc") and "/__pycache__/" not in item:
                paths.add(item)
    return paths


def check_git_hygiene(
    worktree_root: Path,
    *,
    check_branch_base: bool = False,
) -> dict[str, Any]:
    """Check 6: confirm zero forbidden OCR/parquet/sealed-qrels files in task or status (and branch diff when enabled)."""
    task_files = _list_task_files_git(worktree_root)
    forbidden_in_task = sorted(p for p in task_files if _matches_forbidden(p))

    status_proc = _run_cmd(["git", "status", "--porcelain"], cwd=worktree_root)
    if status_proc.returncode != 0:
        return {
            "passed": False,
            "error": f"git status failed: {status_proc.stderr}",
        }

    status_paths: list[str] = []
    outside_task_status: list[str] = []
    for line in status_proc.stdout.splitlines():
        if not line.strip():
            continue
        path_part = line[3:].strip().split(" -> ")[-1].strip().strip('"').replace("\\", "/")
        status_paths.append(path_part)
        if not path_part.startswith(f"{TASK_REL}/"):
            outside_task_status.append(path_part)

    branch_paths: list[str] = []
    outside_task_branch: list[str] = []
    if check_branch_base:
        diff_proc = _run_cmd(["git", "diff", "--name-only", f"{BRANCH_BASE_REF}..HEAD"], cwd=worktree_root)
        if diff_proc.returncode != 0:
            return {
                "passed": False,
                "error": f"git diff failed: {diff_proc.stderr}",
            }
        branch_paths = [
            line.strip().replace("\\", "/")
            for line in diff_proc.stdout.splitlines()
            if line.strip()
        ]
        outside_task_branch = [p for p in branch_paths if not p.startswith(f"{TASK_REL}/")]

    forbidden_in_branch_or_status = sorted(
        {p for p in (*status_paths, *branch_paths) if _matches_forbidden(p)}
    )

    passed = (
        not forbidden_in_task
        and not forbidden_in_branch_or_status
        and not outside_task_branch
        and not outside_task_status
    )
    return {
        "passed": passed,
        "check_branch_base_enabled": check_branch_base,
        "task_file_count": len(task_files),
        "forbidden_in_task": forbidden_in_task,
        "forbidden_in_branch_or_status": forbidden_in_branch_or_status,
        "outside_task_branch_changes": outside_task_branch,
        "outside_task_working_tree": outside_task_status,
    }


def _collect_known_modal_app_ids(ev_dir: Path) -> set[str]:
    app_ids: set[str] = set()
    for call_file in sorted(ev_dir.glob("*.calls.json")):
        for line in call_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if "app_id" in obj:
                app_ids.add(str(obj["app_id"]))
    return app_ids


def check_markdown_links(worktree_root: Path, task_dir: Path, ev_dir: Path) -> dict[str, Any]:
    """Check 7: resolve all relative markdown links and validate Modal app URLs in docs."""
    targets = (task_dir / "README.md", ev_dir / "workflow.md")
    known_apps = _collect_known_modal_app_ids(ev_dir)
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    modal_app_re = re.compile(r"https://modal\.com/apps/[^/\s]+/[^/\s]+/(ap-[A-Za-z0-9]+)")

    report: dict[str, Any] = {}
    all_ok = True
    worktree_resolved = worktree_root.resolve()

    for md_path in targets:
        if not md_path.is_file():
            all_ok = False
            report[md_path.name] = {"passed": False, "missing_file": True}
            continue
        text = md_path.read_text(encoding="utf-8")
        # Strip fenced code blocks before scanning markdown links.
        text_no_code = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
        links = link_re.findall(text_no_code)
        broken_rel: list[str] = []
        rel_count = 0
        unknown_modal: list[str] = []
        modal_count = 0

        for raw_target in links:
            target = raw_target.strip()
            if target.startswith(("http://", "https://")):
                m = modal_app_re.match(target)
                if m:
                    modal_count += 1
                    if m.group(1) not in known_apps:
                        unknown_modal.append(target)
                continue
            if target.startswith(("mailto:", "#")):
                continue
            rel_count += 1
            path_only = target.split("#", 1)[0]
            resolved = (md_path.parent / path_only).resolve()
            try:
                resolved.relative_to(worktree_resolved)
                in_worktree = True
            except ValueError:
                in_worktree = False
            if not in_worktree or not resolved.exists():
                broken_rel.append(target)

        ok = rel_count > 0 and not broken_rel and not unknown_modal
        if not ok:
            all_ok = False
        report[md_path.name] = {
            "passed": ok,
            "relative_links_checked": rel_count,
            "broken_relative_links": broken_rel,
            "modal_app_links_checked": modal_count,
            "unknown_modal_app_links": unknown_modal,
        }
    return {"passed": all_ok, "files": report}


def check_hashes_manifest(worktree_root: Path, ev_dir: Path) -> dict[str, Any]:
    """Check 8: verify `evidence/hashes.json` matches every tracked task file byte-for-byte."""
    hashes_path = ev_dir / "hashes.json"
    verif_path = ev_dir / "verification.json"
    if not hashes_path.is_file():
        return {"passed": False, "error": "Missing evidence/hashes.json"}

    hashes = json.loads(hashes_path.read_text(encoding="utf-8"))
    if not isinstance(hashes, dict):
        return {"passed": False, "error": "hashes.json must be a JSON object"}

    keys = list(hashes.keys())
    sorted_ok = keys == sorted(keys)
    hashes_rel = f"{TASK_REL}/evidence/hashes.json"
    expected_files = _list_task_files_git(worktree_root) - {hashes_rel}
    missing_from_manifest = sorted(expected_files - set(keys))
    extra_in_manifest = sorted(set(keys) - expected_files)

    mismatched_hashes: list[dict[str, str]] = []
    for rel_path in sorted(set(keys) & expected_files):
        actual = sha256_file(worktree_root / rel_path)
        if actual != hashes[rel_path]:
            mismatched_hashes.append(
                {"path": rel_path, "expected": str(hashes[rel_path]), "actual": actual}
            )

    verif_disk_ok = False
    if verif_path.is_file():
        verif_disk = json.loads(verif_path.read_text(encoding="utf-8"))
        verif_disk_ok = verif_disk.get("overall_passed") is True

    passed = (
        sorted_ok
        and not missing_from_manifest
        and not extra_in_manifest
        and not mismatched_hashes
        and verif_disk_ok
        and len(keys) > 0
    )
    return {
        "passed": passed,
        "hashed_file_count": len(keys),
        "keys_sorted": sorted_ok,
        "missing_from_manifest": missing_from_manifest,
        "extra_in_manifest": extra_in_manifest,
        "mismatched_hashes": mismatched_hashes,
        "verification_json_on_disk_passed": verif_disk_ok,
    }


def run_verification(
    *,
    check_hashes: bool = False,
    require_local_cache: bool = False,
    check_branch_base: bool = False,
    out_path: Path | None = None,
) -> tuple[dict[str, Any], int]:
    """Execute all independent verification checks and optionally write `verification.json`."""
    ev_dir = Path(__file__).resolve().parent
    task_dir = ev_dir.parent
    worktree_root = find_worktree_root(ev_dir)

    checks: dict[str, Any] = {
        "1_unit_tests": check_unit_tests(worktree_root),
        "2_seals_and_opening": check_seals_and_opening(
            worktree_root,
            ev_dir,
            require_local_cache=require_local_cache,
        ),
        "3_historical_replay": check_historical_replay(worktree_root, ev_dir),
        "4_results_and_invariants": check_results_and_invariants(ev_dir),
        "5_budget_ledger": check_budget_ledger(ev_dir),
        "6_git_hygiene": check_git_hygiene(
            worktree_root,
            check_branch_base=check_branch_base,
        ),
        "7_markdown_links": check_markdown_links(worktree_root, task_dir, ev_dir),
    }
    if check_hashes:
        checks["8_hashes_manifest"] = check_hashes_manifest(worktree_root, ev_dir)

    overall_passed = all(bool(item["passed"]) for item in checks.values())
    payload = {
        "schema_version": "1.0",
        "verified_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "task_dir": TASK_REL,
        "check_hashes_enabled": check_hashes,
        "require_local_cache_enabled": require_local_cache,
        "check_branch_base_enabled": check_branch_base,
        "overall_passed": overall_passed,
        "checks": checks,
    }

    target_out = out_path if out_path is not None else (None if check_hashes else ev_dir / "verification.json")
    if target_out is not None:
        target_out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return payload, (0 if overall_passed else 1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Independently verify all controlled ablation evidence, seals, math, git hygiene, links, and hashes."
    )
    parser.add_argument(
        "--check-hashes",
        action="store_true",
        help="Verify evidence/hashes.json against all tracked task files (does not overwrite verification.json unless --out is set).",
    )
    parser.add_argument(
        "--require-local-cache",
        action="store_true",
        help="Fail Check 2 if gitignored .cache/controlled-ablation-20261209 prediction files are absent on disk.",
    )
    parser.add_argument(
        "--check-branch-base",
        action="store_true",
        help=f"Verify git diff {BRANCH_BASE_REF}..HEAD only modifies files inside {TASK_REL}/.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional explicit path to write verification JSON.",
    )
    args = parser.parse_args(argv)
    payload, exit_code = run_verification(
        check_hashes=bool(args.check_hashes),
        require_local_cache=bool(args.require_local_cache),
        check_branch_base=bool(args.check_branch_base),
        out_path=args.out,
    )
    print(json.dumps({"overall_passed": payload["overall_passed"], "checks": {k: v["passed"] for k, v in payload["checks"].items()}}, indent=2, sort_keys=True))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
