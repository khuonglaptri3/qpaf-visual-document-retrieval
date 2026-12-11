"""Independent 8-check verification suite for Mục 5 HEAVEN vs F9 vs static+Qwen4B on TEST-172."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import mean, median, quantiles
import subprocess
import sys
from typing import Any


EVIDENCE_DIR = Path(__file__).resolve().parent
if str(EVIDENCE_DIR) not in sys.path:
    sys.path.insert(0, str(EVIDENCE_DIR))

import heaven_common as hc  # noqa: E402


TASK_REL = "docs/reports/tasks/heaven-vidoseek-test172-20261210"
ROUTER_TASK_REL = "docs/reports/tasks/qpaf-router-live-20261210"
MULTISEED_TASK_REL = "docs/reports/tasks/qpaf-qarf-multiseed-20261209"
PHASE1_TASK_REL = "docs/reports/tasks/qpaf-controlled-ablation-20261209"
CACHE_REL = ".cache/heaven-vidoseek-test172-20261210"
BRANCH_BASE_REF = "6465397"

INITIAL_CAP_USD = 3.50
HARD_CAP_USD = 8.00
RATE_USD_PER_S = 0.000206
FLOAT_TOL = 1e-12

EXPECTED_HEAVEN_COMMIT = "3eea5ca61f492d3fa18594d455ee10024932f851"
EXPECTED_COHORT_SHA = "96cb42e46d2d2309d4dd35dfcf5288b286921424e3dba20a90e3df311f3d6698"
EXPECTED_QRELS_SHA = "05eaaa810e47d35d4eb06b3d36a05f03b002ec9d3c5ee6bce5fc27d2e336d154"
EXPECTED_EMBEDDINGS_MAPPING_SHA = "02f8b61f6c44a956cfa1b22fbf79880b19cbed9864a6c96bb69c8b3c563b05c8"

EXPECTED_HF_REVISIONS: dict[str, str] = {
    "juliozhao/DocLayout-YOLO-DocStructBench": "8c3299a30b8ff29a1503c4431b035b93220f7b11",
    "MrLight/dse-qwen2-2b-mrl-v1": "3fde4464ea72da2a863ed8fa51f0f1b8045f0426",
    "Qwen/Qwen2.5-VL-3B-Instruct": "66285546d2b821cf421d4f5eb2576359d3770cd3",
    "vidore/colqwen2.5-v0.2": "dcbe8d9cede518bce830488364ba0e40c873645b",
    "vidore/colqwen2.5-base": "92908120384b7a2110c5beda3ab29cbdb2c08e49",
    "BAAI/bge-m3": "5617a9f61b028005a4858fdac845db406aefb181",
    "Qwen/Qwen3-Reranker-4B": "22e683669bc0f0bd69640a1354a6d0aebcfeede5",
}

ALL_SYSTEMS: tuple[str, ...] = (
    "heaven-online",
    "f9-live",
    "static-qwen4b-live",
    "heaven-batch",
    "f9-replay-lam08",
    "static-qwen4b-replay-lam08",
)
LIVE_SYSTEMS: tuple[str, ...] = ("heaven-online", "f9-live", "static-qwen4b-live")
NON_LIVE_SYSTEMS: tuple[str, ...] = (
    "heaven-batch",
    "f9-replay-lam08",
    "static-qwen4b-replay-lam08",
)
SIDECAR_SYSTEMS: tuple[str, ...] = (
    "heaven-batch",
    "heaven-online",
    "f9-live",
    "static-qwen4b-live",
)
QUALITY_METRICS: tuple[str, ...] = ("ndcg@10", "recall@1", "recall@3", "recall@20")

QUALITY_CONTRAST_SPECS: tuple[tuple[str, str, str], ...] = (
    ("f9_live_minus_heaven_online", "f9-live", "heaven-online"),
    ("static_qwen4b_live_minus_heaven_online", "static-qwen4b-live", "heaven-online"),
    ("f9_live_minus_static_qwen4b_live", "f9-live", "static-qwen4b-live"),
    (
        "f9_replay_lam08_minus_static_qwen4b_replay_lam08",
        "f9-replay-lam08",
        "static-qwen4b-replay-lam08",
    ),
    ("heaven_online_minus_heaven_batch", "heaven-online", "heaven-batch"),
)
LATENCY_CONTRAST_SPECS: tuple[tuple[str, str, str, str], ...] = (
    (
        "f9_live_minus_static_qwen4b_live",
        "f9-live",
        "static-qwen4b-live",
        "within_container_abba_86_86",
    ),
    (
        "f9_live_minus_heaven_online",
        "f9-live",
        "heaven-online",
        "cross_container_query_paired_same_sku_l4",
    ),
    (
        "static_qwen4b_live_minus_heaven_online",
        "static-qwen4b-live",
        "heaven-online",
        "cross_container_query_paired_same_sku_l4",
    ),
)

PRE_OPEN_JSON_FILES: tuple[str, ...] = (
    "benchmark-policy.json",
    "pilot-report.json",
    "heaven-index-report.json",
    "heaven-online-timing.json",
    "f9-static-online-timing.json",
    "budget-ledger.json",
    "pre-seal-parity.json",
)
EVIDENCE_JSON_FILES: tuple[str, ...] = (
    *PRE_OPEN_JSON_FILES,
    *(f"{s}-seal.json" for s in ALL_SYSTEMS),
    *(f"{s}-score.json" for s in ALL_SYSTEMS),
    "test172-comparison-results.json",
)

RAW_QRELS_KEYS: frozenset[str] = frozenset({"qrels", "qrels_by_domain", "qrels_by_subset"})
UNITTEST_OK_RE = re.compile(r"(?m)^OK(?:\s*\(([^)]*)\))?\s*$")
HARDCODED_USER_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[/\\]Users[/\\]|[/]Users[/]|[/]home[/])[^\s`'\"<>)]+",
    re.IGNORECASE,
)
USER_TOKEN_RE = re.compile("lan" + "ph", re.IGNORECASE)
FORBIDDEN_PATH_PATTERNS = (
    re.compile(r"\.parquet$", re.IGNORECASE),
    re.compile(r"(?:^|/)qrels[^/]*", re.IGNORECASE),
    re.compile(r"\.(?:pt|pth|ckpt|safetensors)$", re.IGNORECASE),
    re.compile(r"-rankings\.jsonl$", re.IGNORECASE),
    re.compile(r"-sidecar\.jsonl$", re.IGNORECASE),
    re.compile(r"_predictions\.json$", re.IGNORECASE),
)


def sha256_file(path: Path) -> str:
    """Return lowercase hexadecimal SHA-256 digest of `path`."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reject_nonfinite_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {token!r}")


def _load_json_strict(path: Path) -> Any:
    """Parse JSON rejecting NaN/Infinity constants and checking recursive finiteness."""
    data = json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=_reject_nonfinite_constant,
    )
    bad = _assert_all_finite(data, path.name)
    if bad:
        raise ValueError(f"Non-finite float values in {path.name}: {bad}")
    return data


def _assert_all_finite(obj: Any, prefix: str = "") -> list[str]:
    """Return list of field paths containing non-finite floats (`NaN` or `Inf`)."""
    bad: list[str] = []
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(f"{prefix}={obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            sub = f"{prefix}.{k}" if prefix else str(k)
            bad.extend(_assert_all_finite(v, sub))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            bad.extend(_assert_all_finite(item, f"{prefix}[{idx}]"))
    return bad


def _find_keys(obj: Any, *, keys: frozenset[str], prefix: str = "") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            k_str = str(k)
            sub = f"{prefix}.{k_str}" if prefix else k_str
            if k_str in keys:
                hits.append(sub)
            hits.extend(_find_keys(v, keys=keys, prefix=sub))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            hits.extend(_find_keys(item, keys=keys, prefix=f"{prefix}[{idx}]"))
    return hits


def scan_user_path_leaks(text: str) -> list[str]:
    """Detect machine-specific user-home paths or personal username tokens in text."""
    hits = HARDCODED_USER_PATH_RE.findall(text)
    for match in USER_TOKEN_RE.findall(text):
        hits.append(f"token:{match}")
    return hits


def find_worktree_root(start: Path) -> Path:
    """Locate the worktree root containing `TASK_REL/superpowers/spec.md`."""
    for base in (start, *start.parents):
        if (base / TASK_REL / "superpowers" / "spec.md").is_file():
            return base
    raise FileNotFoundError(
        f"Could not locate worktree root containing {TASK_REL}/superpowers/spec.md"
    )


def find_ancestor_path(start: Path, relative_path: str) -> Path | None:
    """Locate `relative_path` under `start` or any ancestor directory."""
    for base in (start, *start.parents):
        candidate = base / relative_path
        if candidate.exists():
            return candidate
    return None


def _run_cmd(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(
        args,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def resolve_verification_out_path(
    ev_dir: Path,
    *,
    check_hashes: bool,
    out_path: Path | None,
) -> Path | None:
    """Resolve verification JSON destination without clobbering `verification.json` on `--check-hashes`."""
    if out_path is not None:
        return out_path
    if check_hashes:
        return None
    return ev_dir / "verification.json"


def fmt_round_half_up(
    value: float | int | Decimal,
    decimals: int,
    *,
    comma: bool = True,
    signed: bool = False,
    thousands: bool = True,
) -> str:
    """Format numeric value deterministically using `Decimal.quantize(..., ROUND_HALF_UP)`."""
    if decimals < 0:
        raise ValueError(f"decimals must be >= 0, got {decimals}")
    quantum = Decimal("1" if decimals == 0 else "0." + "0" * decimals)
    quantized = Decimal(str(value)).quantize(quantum, rounding=ROUND_HALF_UP)
    if quantized == 0:
        quantized = Decimal("0").quantize(quantum)
    rendered = f"{quantized:.{decimals}f}"
    if signed and quantized > 0:
        rendered = "+" + rendered

    sign = ""
    if rendered[0] in ("+", "-"):
        sign, body = rendered[0], rendered[1:]
    else:
        body = rendered

    int_part, *frac_parts = body.split(".")
    if thousands and len(int_part) > 3:
        sep = "." if comma else ","
        groups: list[str] = []
        while len(int_part) > 3:
            groups.append(int_part[-3:])
            int_part = int_part[:-3]
        groups.append(int_part)
        int_part = sep.join(reversed(groups))

    dec_sep = "," if comma else "."
    if frac_parts:
        return f"{sign}{int_part}{dec_sep}{frac_parts[0]}"
    return f"{sign}{int_part}"


def check_non_live_latency_isolation(
    results_obj: dict[str, Any],
    seals_by_sys: dict[str, dict[str, Any]],
    scores_by_sys: dict[str, dict[str, Any]],
) -> list[str]:
    """Ensure batch/replay arms carry null live latency & timing across all artifacts."""
    errors: list[str] = []
    systems = results_obj.get("systems", {})
    per_q_live = results_obj.get("bootstrap_inputs", {}).get("per_query_live_ms", {})

    for sys_name in NON_LIVE_SYSTEMS:
        sys_entry = systems.get(sys_name)
        if not isinstance(sys_entry, dict):
            errors.append(f"Missing non-live system {sys_name} in results.systems")
            continue
        if sys_entry.get("has_live_latency") is not False:
            errors.append(f"{sys_name}.has_live_latency must be False")
        if sys_entry.get("live_latency_ms") is not None:
            errors.append(f"{sys_name}.live_latency_ms must be None")
        if sys_entry.get("timing") is not None:
            errors.append(f"{sys_name}.timing must be None")
        if sys_name in per_q_live:
            errors.append(f"{sys_name} must NOT appear in bootstrap_inputs.per_query_live_ms")

        seal = seals_by_sys.get(sys_name, {})
        if seal.get("timing") is not None:
            errors.append(f"{sys_name}-seal.json timing must be None")
        score = scores_by_sys.get(sys_name, {})
        if score.get("timing") is not None:
            errors.append(f"{sys_name}-score.json timing must be None")

    return errors


def check_unit_tests(worktree_root: Path) -> dict[str, Any]:
    """Check 1: run all 5 unit-test suites under `python -W error`."""
    suites = (
        ("heaven", [sys.executable, "-W", "error", "-m", "unittest", f"{TASK_REL}/evidence/test_heaven_benchmark.py", "-v"], 41),
        ("router", [sys.executable, "-W", "error", "-m", "unittest", f"{ROUTER_TASK_REL}/evidence/test_router.py", "-v"], 21),
        ("multiseed", [sys.executable, "-W", "error", "-m", "unittest", f"{MULTISEED_TASK_REL}/evidence/test_multiseed.py", "-v"], 20),
        ("phase1_ablation", [sys.executable, "-W", "error", "-m", "unittest", f"{PHASE1_TASK_REL}/evidence/test_ablation.py", "-v"], 22),
        (
            "baseline_external",
            [
                sys.executable,
                "-W",
                "error",
                "-m",
                "unittest",
                "tests/test_external_test172.py",
                "tests/test_external_upstream_export.py",
                "-v",
            ],
            12,
        ),
    )
    venv_present = (
        find_ancestor_path(EVIDENCE_DIR, ".venv/Scripts/python.exe")
        or find_ancestor_path(EVIDENCE_DIR, ".venv/bin/python")
    ) is not None
    phase1_raw_inputs = (
        ".cache/m52-inputs/raw_scores.parquet",
        "results/m2.6/RUN-QPAF-M2_6-FULL-OCR-001-20261019T135838Z-A01/output/resolved_pages.json",
        "data/raw/vidoseek-e91a92b/vidoseek.json",
        "results/m2.8/RUN-QPAF-M2_8-EXPANSION-001-20261021T042029Z-A01/bundle",
    )
    phase1_raw_inputs_present = all(
        find_ancestor_path(worktree_root, rel) is not None for rel in phase1_raw_inputs
    )
    results: dict[str, Any] = {}
    all_ok = True
    for name, cmd, min_expected in suites:
        proc = _run_cmd(cmd, cwd=worktree_root)
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        match = re.search(r"(?m)^Ran\s+(\d+)\s+tests?\s+in\s+([0-9.]+)s", combined)
        ran_count = int(match.group(1)) if match else 0
        ok_match = UNITTEST_OK_RE.search(combined)
        skipped_count = 0
        extra_ok_flags_bad = False
        if ok_match and ok_match.group(1):
            for part in ok_match.group(1).split(","):
                token = part.strip()
                m_skip = re.fullmatch(r"skipped\s*=\s*(\d+)", token)
                if m_skip:
                    skipped_count = int(m_skip.group(1))
                elif token:
                    extra_ok_flags_bad = True
        if name in ("heaven", "router"):
            max_skipped = 0 if venv_present else 1
        elif name == "phase1_ablation":
            max_skipped = 0 if phase1_raw_inputs_present else 1
        else:
            max_skipped = 0
        ok_status = (
            proc.returncode == 0
            and ran_count >= min_expected
            and ok_match is not None
            and not extra_ok_flags_bad
            and skipped_count <= max_skipped
        )
        if not ok_status:
            all_ok = False
        results[name] = {
            "passed": ok_status,
            "returncode": proc.returncode,
            "ran_tests": ran_count,
            "min_expected": min_expected,
            "skipped_tests": skipped_count,
            "max_allowed_skipped": max_skipped,
            "duration_seconds": float(match.group(2)) if match else None,
        }
    return {
        "passed": all_ok,
        "venv_present": venv_present,
        "phase1_raw_inputs_present": phase1_raw_inputs_present,
        "suites": results,
    }


def check_seals_and_parity(
    worktree_root: Path,
    ev_dir: Path,
    *,
    require_local_cache: bool = False,
) -> dict[str, Any]:
    """Check 2: verify pre-seal parity, 6 seal receipts, UTC ordering, SHA-256 chain, and local cache."""
    parity_path = ev_dir / "pre-seal-parity.json"
    results_path = ev_dir / "test172-comparison-results.json"
    parity = _load_json_strict(parity_path)
    results = _load_json_strict(results_path)

    seals: dict[str, dict[str, Any]] = {}
    seal_shas: dict[str, str] = {}
    score_shas: dict[str, str] = {}
    for sys_name in ALL_SYSTEMS:
        seal_p = ev_dir / f"{sys_name}-seal.json"
        score_p = ev_dir / f"{sys_name}-score.json"
        seals[sys_name] = _load_json_strict(seal_p)
        _load_json_strict(score_p)
        seal_shas[sys_name] = sha256_file(seal_p)
        score_shas[sys_name] = sha256_file(score_p)

    opened_dt = datetime.fromisoformat(results["opened_utc"])
    seals_ok = True
    seal_times_ok = True
    for sys_name, seal_obj in seals.items():
        p_rank_sha = parity.get("rankings_sha256", {}).get(sys_name, {}).get("sha256")
        if (
            seal_obj.get("method") != sys_name
            or seal_obj.get("cohort_sha256") != EXPECTED_COHORT_SHA
            or seal_obj.get("query_count") != 172
            or seal_obj.get("ranking_scope") != "full_corpus"
            or seal_obj.get("rankings_sha256") != p_rank_sha
        ):
            seals_ok = False
        if sys_name in LIVE_SYSTEMS:
            t_obj = seal_obj.get("timing")
            if (
                not isinstance(t_obj, dict)
                or t_obj.get("device") != "NVIDIA L4"
                or t_obj.get("scope") != "online_retrieval"
            ):
                seals_ok = False
        else:
            if seal_obj.get("timing") is not None:
                seals_ok = False
        sealed_dt = datetime.fromisoformat(seal_obj["sealed_at_utc"])
        if sealed_dt.tzinfo is None or opened_dt.tzinfo is None or not (sealed_dt < opened_dt):
            seal_times_ok = False

    h_ovb = parity.get("heaven_online_vs_batch", {})
    st_rep = parity.get("static_replay_lam08_vs_live", {})
    abba = parity.get("abba_balance", {})
    sidecars_meta = parity.get("sidecars_sha256", {})
    sidecars_ok = set(sidecars_meta.keys()) == set(SIDECAR_SYSTEMS) and all(
        bool(re.fullmatch(r"[0-9a-f]{64}", str(sidecars_meta[s].get("sha256", ""))))
        and sidecars_meta[s].get("row_count") == 172
        for s in SIDECAR_SYSTEMS
    )

    cache_dir = find_ancestor_path(worktree_root, CACHE_REL)
    cache_details: dict[str, Any] = {}
    cache_ok = True
    if cache_dir is not None and cache_dir.is_dir():
        expected_cache_files: list[tuple[str, str]] = [
            ("cohort.json", EXPECTED_COHORT_SHA),
            *((f"{s}-rankings.jsonl", str(parity["rankings_sha256"][s]["sha256"])) for s in ALL_SYSTEMS),
            *((f"{s}-sidecar.jsonl", str(sidecars_meta[s]["sha256"])) for s in SIDECAR_SYSTEMS),
        ]
        for fname, exp_sha in expected_cache_files:
            fpath = cache_dir / fname
            if fpath.is_file():
                actual_sha = sha256_file(fpath)
                match = actual_sha == exp_sha
                cache_details[fname] = {"found": True, "sha256_matches": match}
                if not match:
                    cache_ok = False
            else:
                cache_details[fname] = {"found": False, "sha256_matches": None}
                if require_local_cache:
                    cache_ok = False
    else:
        cache_ok = not require_local_cache
        cache_details = {"cache_dir_found": False}

    invariants = {
        "parity_qrels_read_false": parity.get("qrels_read") is False,
        "parity_passed": parity.get("passed") is True,
        "parity_sidecar_alignment_100pct": parity.get("sidecar_ranking_alignment") == "100%",
        "parity_non_live_latency_keys_omitted": parity.get("non_live_latency_keys_omitted") is True,
        "parity_f9_replay_lam08_consistent": parity.get("f9_replay_lam08_consistent") is True,
        "heaven_online_vs_batch_passed": (
            h_ovb.get("passed") is True
            and float(h_ovb.get("max_abs_top20_score_diff", 1.0)) <= 1e-4
            and int(h_ovb.get("top20_mismatches", 99)) <= 1
        ),
        "static_replay_vs_live_passed": (
            st_rep.get("passed") is True
            and float(st_rep.get("max_abs_score_diff", 1.0)) <= FLOAT_TOL
            and st_rep.get("rank_diffs") == 0
        ),
        "abba_86_86_balanced": (
            abba.get("balanced") is True
            and abba.get("first_position_counts") == {"f9_live": 86, "static_qwen4b_live": 86}
            and abba.get("complete_blocks") == 86
            and abba.get("partial_tail_count") == 0
        ),
        "all_6_seals_valid": seals_ok,
        "all_seals_strictly_before_opened": seal_times_ok,
        "results_parity_sha256_matches": results.get("parity_sha256") == sha256_file(parity_path),
        "results_seals_sha256_matches": results.get("seals_sha256") == seal_shas,
        "results_scores_sha256_matches": results.get("scores_sha256") == score_shas,
        "results_sidecars_sha256_matches": results.get("sidecars_sha256") == sidecars_meta,
        "sidecars_sha256_valid_172": sidecars_ok,
        "local_cache_ok": cache_ok,
    }
    return {
        "passed": all(invariants.values()),
        "require_local_cache": require_local_cache,
        "invariants": invariants,
        "local_cache_details": cache_details,
    }


def check_schema_pins_and_hygiene(task_dir: Path, ev_dir: Path) -> dict[str, Any]:
    """Check 3: strict JSON finiteness across all 20 JSONs, HF/commit pins, qrels_read=false, zero path leaks."""
    nonfinite_hits: dict[str, list[str]] = {}
    raw_qrels_hits: dict[str, list[str]] = {}
    parsed: dict[str, Any] = {}

    for fname in EVIDENCE_JSON_FILES:
        fpath = ev_dir / fname
        if not fpath.is_file():
            nonfinite_hits[fname] = [f"Missing file {fname}"]
            continue
        try:
            data = _load_json_strict(fpath)
        except ValueError as exc:
            nonfinite_hits[fname] = [str(exc)]
            continue
        parsed[fname] = data
        if fname in PRE_OPEN_JSON_FILES:
            q_hits = _find_keys(data, keys=RAW_QRELS_KEYS)
            if q_hits:
                raw_qrels_hits[fname] = q_hits

    policy = parsed.get("benchmark-policy.json", {})
    idx_rep = parsed.get("heaven-index-report.json", {})
    h_timing = parsed.get("heaven-online-timing.json", {})
    results = parsed.get("test172-comparison-results.json", {})

    hf_pins_ok = (
        policy.get("pinned_hf_revisions") == EXPECTED_HF_REVISIONS
        and EXPECTED_HF_REVISIONS == hc.PINNED_HF_REVISIONS
    )
    heaven_commit_ok = (
        policy.get("heaven_commit") == EXPECTED_HEAVEN_COMMIT
        and idx_rep.get("heaven_commit") == EXPECTED_HEAVEN_COMMIT
        and h_timing.get("heaven_commit") == EXPECTED_HEAVEN_COMMIT
    )
    emb_mapping_ok = (
        idx_rep.get("embeddings_mapping_match") is True
        and idx_rep.get("embeddings_mapping_sha256_b3") == EXPECTED_EMBEDDINGS_MAPPING_SHA
        and idx_rep.get("embeddings_mapping_sha256_b4") == EXPECTED_EMBEDDINGS_MAPPING_SHA
    )
    post_hoc_ok = (
        results.get("post_hoc") is True
        and results.get("qrels_sha256") == EXPECTED_QRELS_SHA
    )
    pre_open_qrels_false = all(
        parsed.get(fname, {}).get("qrels_read") is False for fname in PRE_OPEN_JSON_FILES
    )

    # Scan ALL files under README.md and evidence/ (excluding __pycache__ / .pyc) for user-path/token leaks.
    path_leaks: dict[str, list[str]] = {}
    files_to_scan: list[Path] = []
    readme_p = task_dir / "README.md"
    if readme_p.is_file():
        files_to_scan.append(readme_p)
    for fpath in sorted(ev_dir.rglob("*")):
        if not fpath.is_file():
            continue
        if "__pycache__" in fpath.parts or fpath.suffix == ".pyc":
            continue
        files_to_scan.append(fpath)

    for fpath in files_to_scan:
        text = fpath.read_text(encoding="utf-8", errors="replace")
        hits = scan_user_path_leaks(text)
        if hits:
            rel = str(fpath.relative_to(task_dir)).replace("\\", "/")
            path_leaks[rel] = hits[:10]

    passed = (
        not nonfinite_hits
        and not raw_qrels_hits
        and not path_leaks
        and hf_pins_ok
        and heaven_commit_ok
        and emb_mapping_ok
        and post_hoc_ok
        and pre_open_qrels_false
    )
    return {
        "passed": passed,
        "json_files_checked": len(EVIDENCE_JSON_FILES),
        "scanned_files_for_leaks": len(files_to_scan),
        "nonfinite_or_missing_json": nonfinite_hits,
        "raw_qrels_hits_in_pre_open": raw_qrels_hits,
        "user_path_leaks": path_leaks,
        "hf_pins_exact_7_ok": hf_pins_ok,
        "heaven_commit_pinned_ok": heaven_commit_ok,
        "embeddings_mapping_match_ok": emb_mapping_ok,
        "post_hoc_and_qrels_sha_ok": post_hoc_ok,
        "pre_open_7_json_qrels_read_false": pre_open_qrels_false,
    }


def _compare_ci_block(exp: dict[str, Any], stored: dict[str, Any], *, is_paired: bool = False) -> tuple[float, bool]:
    diff = max(
        abs(float(exp["mean"]) - float(stored["mean"])),
        abs(float(exp["ci95_low"]) - float(stored["ci95_low"])),
        abs(float(exp["ci95_high"]) - float(stored["ci95_high"])),
    )
    int_ok = (
        exp.get("n_queries") == stored.get("n_queries")
        and exp.get("n_clusters") == stored.get("n_clusters")
        and exp.get("draws") == stored.get("draws")
        and exp.get("seed") == stored.get("seed")
    )
    if is_paired:
        diff = max(
            diff,
            abs(float(exp["mean_a"]) - float(stored["mean_a"])),
            abs(float(exp["mean_b"]) - float(stored["mean_b"])),
        )
        int_ok = int_ok and (
            exp.get("wins_a") == stored.get("wins_a")
            and exp.get("ties") == stored.get("ties")
            and exp.get("losses_a") == stored.get("losses_a")
        )
    return diff, int_ok


def check_metrics_and_bootstrap_recomputation(ev_dir: Path) -> dict[str, Any]:
    """Check 4: fresh-clone recomputation of all metrics, 10k cluster CIs, timings, and score receipts."""
    results = _load_json_strict(ev_dir / "test172-comparison-results.json")
    seals = {s: _load_json_strict(ev_dir / f"{s}-seal.json") for s in ALL_SYSTEMS}
    scores = {s: _load_json_strict(ev_dir / f"{s}-score.json") for s in ALL_SYSTEMS}

    bi = results["bootstrap_inputs"]
    clusters = bi["clusters"]
    pq_metrics = bi["per_query_metrics"]
    pq_live_ms = bi["per_query_live_ms"]

    draws = int(results["bootstrap_draws"])
    seed = int(results["bootstrap_seed"])
    flat_qids = [qid for cl in clusters for qid in cl]

    counts_ok = (
        results.get("query_count") == 172
        and results.get("cluster_count") == 131
        and results.get("positive_document_count") == 131
        and draws == 10_000
        and seed == 20261209
        and results.get("cohort_sha256") == EXPECTED_COHORT_SHA
        and results.get("qrels_sha256") == EXPECTED_QRELS_SHA
        and len(clusters) == 131
        and len(flat_qids) == 172
        and len(set(flat_qids)) == 172
        and set(pq_live_ms.keys()) == set(LIVE_SYSTEMS)
    )

    max_diff = 0.0
    int_parity_ok = True
    score_receipts_ok = True

    # 1. Recompute single-system means, 10k cluster CIs, supplementary coverage, and score-receipt parity.
    for sys_name in ALL_SYSTEMS:
        sys_sum = results["systems"][sys_name]
        pq = pq_metrics[sys_name]
        if set(pq.keys()) != set(flat_qids):
            int_parity_ok = False
            continue
        for metric in QUALITY_METRICS:
            vals = {qid: float(pq[qid][metric]) for qid in flat_qids}
            recomp = hc.cluster_bootstrap_ci(vals, clusters, draws=draws, seed=seed)
            max_diff = max(max_diff, abs(recomp["mean"] - float(sys_sum["mean"][metric])))
            c_diff, c_ok = _compare_ci_block(recomp, sys_sum["ci95"][metric], is_paired=False)
            max_diff = max(max_diff, c_diff)
            if not c_ok:
                int_parity_ok = False

        max_diff = max(
            max_diff,
            abs(
                float(sys_sum["mean"]["recall@20"])
                - float(results["supplementary_coverage"]["recall@20"][sys_name]["mean"])
            ),
        )

        sc = scores[sys_name]
        sl = seals[sys_name]
        if (
            sys_sum.get("seal_rankings_sha256") != sl.get("rankings_sha256")
            or sc.get("method") != sys_name
            or sc.get("cohort_sha256") != EXPECTED_COHORT_SHA
            or sc.get("ranking_scope") != "full_corpus"
            or sc.get("qrels_sha256") != EXPECTED_QRELS_SHA
            or sc.get("rankings_sha256") != sl.get("rankings_sha256")
            or sc.get("timing") != sl.get("timing")
        ):
            score_receipts_ok = False
        for metric in ("ndcg@10", "recall@1", "recall@3"):
            max_diff = max(max_diff, abs(float(sc["mean"][metric]) - float(sys_sum["mean"][metric])))
            for qid in flat_qids:
                max_diff = max(
                    max_diff,
                    abs(float(sc["per_query"][qid][metric]) - float(pq[qid][metric])),
                )

    # 2. Recompute all 5 quality contrasts (10k paired cluster bootstrap).
    for cname, arm_a, arm_b in QUALITY_CONTRAST_SPECS:
        stored_c = results["quality_contrasts"][cname]
        if stored_c.get("arm_a") != arm_a or stored_c.get("arm_b") != arm_b:
            int_parity_ok = False
        for metric in QUALITY_METRICS:
            va = {qid: float(pq_metrics[arm_a][qid][metric]) for qid in flat_qids}
            vb = {qid: float(pq_metrics[arm_b][qid][metric]) for qid in flat_qids}
            recomp = hc.paired_cluster_bootstrap(va, vb, clusters, draws=draws, seed=seed)
            c_diff, c_ok = _compare_ci_block(
                recomp, stored_c["metrics"][metric], is_paired=True
            )
            max_diff = max(max_diff, c_diff)
            if not c_ok:
                int_parity_ok = False

    # 3. Recompute live timing summaries & parity against results, seals, and scores.
    live_stats_by_sys: dict[str, dict[str, float]] = {}
    for sys_name in LIVE_SYSTEMS:
        ms_map = pq_live_ms[sys_name]
        if set(ms_map.keys()) != set(flat_qids):
            int_parity_ok = False
            continue
        vals = [float(ms_map[qid]) for qid in flat_qids]
        mean_ms = float(mean(vals))
        p50_ms = float(median(vals))
        p95_ms = float(quantiles(vals, n=100, method="inclusive")[94])
        gpu_s = float(sum(vals) / 1000.0)
        usd_1000 = float(mean_ms * RATE_USD_PER_S)
        live_stats_by_sys[sys_name] = {"mean_ms": mean_ms, "p50_ms": p50_ms, "p95_ms": p95_ms}

        sys_entry = results["systems"][sys_name]
        lat_block = sys_entry["live_latency_ms"]
        timing_block = sys_entry["timing"]
        seal_t = seals[sys_name]["timing"]
        score_t = scores[sys_name]["timing"]
        for blk in (lat_block, timing_block, seal_t, score_t):
            max_diff = max(
                max_diff,
                abs(mean_ms - float(blk["mean_ms"])),
                abs(p50_ms - float(blk["p50_ms"])),
                abs(p95_ms - float(blk["p95_ms"])),
                abs(gpu_s - float(blk["gpu_seconds"])),
                abs(usd_1000 - float(blk["estimated_gpu_usd_per_1000"])),
            )
        max_diff = max(
            max_diff,
            abs(mean_ms - float(lat_block["gpu_seconds_per_1000"])),
            abs(usd_1000 - float(lat_block["l4_usd_per_1000"])),
        )

    # 4. Recompute all 3 live latency contrasts & verify explicit comparison_scope.
    scope_ok = True
    for cname, arm_a, arm_b, exp_scope in LATENCY_CONTRAST_SPECS:
        stored_l = results["latency_contrasts"][cname]
        if (
            stored_l.get("arm_a") != arm_a
            or stored_l.get("arm_b") != arm_b
            or stored_l.get("comparison_scope") != exp_scope
        ):
            scope_ok = False
        va = {qid: float(pq_live_ms[arm_a][qid]) for qid in flat_qids}
        vb = {qid: float(pq_live_ms[arm_b][qid]) for qid in flat_qids}
        recomp = hc.paired_cluster_bootstrap(va, vb, clusters, draws=draws, seed=seed)
        c_diff, c_ok = _compare_ci_block(recomp, stored_l["delta_ms"], is_paired=True)
        max_diff = max(max_diff, c_diff)
        if not c_ok:
            int_parity_ok = False
        st_a = live_stats_by_sys[arm_a]
        st_b = live_stats_by_sys[arm_b]
        max_diff = max(
            max_diff,
            abs(st_a["mean_ms"] - float(stored_l["mean_ms_a"])),
            abs(st_b["mean_ms"] - float(stored_l["mean_ms_b"])),
            abs(st_a["p50_ms"] - float(stored_l["p50_ms_a"])),
            abs(st_b["p50_ms"] - float(stored_l["p50_ms_b"])),
            abs(st_a["p95_ms"] - float(stored_l["p95_ms_a"])),
            abs(st_b["p95_ms"] - float(stored_l["p95_ms_b"])),
            abs((st_a["mean_ms"] / st_b["mean_ms"]) - float(stored_l["speed_ratio_a_over_b"])),
        )

    non_live_errors = check_non_live_latency_isolation(results, seals, scores)
    passed = (
        counts_ok
        and int_parity_ok
        and score_receipts_ok
        and scope_ok
        and not non_live_errors
        and max_diff <= FLOAT_TOL
    )
    return {
        "passed": passed,
        "counts_and_clusters_ok": counts_ok,
        "integer_and_key_parity_ok": int_parity_ok,
        "score_receipts_ok": score_receipts_ok,
        "latency_scopes_explicit_ok": scope_ok,
        "non_live_isolation_errors": non_live_errors,
        "max_recompute_diff": max_diff,
    }


def check_budget_ledger(ev_dir: Path) -> dict[str, Any]:
    """Check 5: audit every ledger entry, cap=$8.00 (raised from $3.50), active=0, and B1-B4 sum."""
    ledger = _load_json_strict(ev_dir / "budget-ledger.json")
    idx_rep = _load_json_strict(ev_dir / "heaven-index-report.json")

    cap = float(ledger["cap_usd"])
    init_cap = float(ledger["initial_cap_usd"])
    rate = float(ledger["rate_usd_per_s"])
    note = str(ledger.get("cap_adjustment_note", "")).strip()
    entries = ledger.get("entries", [])

    max_diff = 0.0
    status_ok = isinstance(entries, list) and len(entries) == 29
    completed_cnt = 0
    timeout_cnt = 0
    total_gpu_s = 0.0
    total_usd = 0.0
    offline_gpu_s = 0.0
    offline_usd = 0.0
    phase_usd: dict[str, float] = {}

    for item in entries:
        status = item.get("status")
        e_rate = float(item["rate_usd_per_s"])
        max_diff = max(max_diff, abs(e_rate - RATE_USD_PER_S))
        if status == "completed":
            completed_cnt += 1
            exp_gpu_s = max(
                float(item["container_wall_seconds"]),
                float(item["local_wall_seconds"]),
            )
        elif status == "timeout_or_cancelled":
            timeout_cnt += 1
            exp_gpu_s = float(item["reserved_seconds"])
        else:
            status_ok = False
            continue

        t_s = float(item["timeout_seconds"])
        o_s = float(item["overhead_buffer_seconds"])
        res_s = float(item["reserved_seconds"])
        res_u = float(item["reserved_usd"])
        billed_s = float(item["billed_gpu_seconds"])
        billed_u = float(item["billed_usd"])
        max_diff = max(
            max_diff,
            abs((t_s + o_s) - res_s),
            abs((res_s * e_rate) - res_u),
            abs(billed_s - exp_gpu_s),
            abs(billed_u - (billed_s * e_rate)),
        )
        total_gpu_s += billed_s
        total_usd += billed_u
        ph = str(item.get("phase", ""))
        phase_usd[ph] = phase_usd.get(ph, 0.0) + billed_u
        if ph in ("B1", "B2", "B3", "B4"):
            offline_gpu_s += billed_s
            offline_usd += billed_u

    max_diff = max(
        max_diff,
        abs(total_gpu_s - float(ledger["reconciled_gpu_seconds"])),
        abs(total_usd - float(ledger["reconciled_usd"])),
        abs(total_usd - float(ledger["worst_case_committed_usd"])),
        abs((cap - total_usd) - float(ledger["remaining_usd"])),
        abs(offline_gpu_s - float(idx_rep["total_offline_index_gpu_seconds"])),
        abs(offline_usd - float(idx_rep["total_offline_index_usd"])),
    )

    invariants_ok = (
        status_ok
        and completed_cnt == 23
        and timeout_cnt == 6
        and ledger.get("completed_jobs") == 23
        and ledger.get("timeout_or_cancelled_jobs") == 6
        and ledger.get("active_jobs") == 0
        and float(ledger["active_reserved_seconds"]) == 0.0
        and float(ledger["active_reserved_usd"]) == 0.0
        and ledger.get("qrels_read") is False
        and abs(init_cap - INITIAL_CAP_USD) <= FLOAT_TOL
        and abs(cap - HARD_CAP_USD) <= FLOAT_TOL
        and abs(rate - RATE_USD_PER_S) <= FLOAT_TOL
        and bool(note)
        and total_usd <= HARD_CAP_USD
        and max_diff <= FLOAT_TOL
    )
    return {
        "passed": invariants_ok,
        "entry_count": len(entries),
        "completed_jobs": completed_cnt,
        "timeout_or_cancelled_jobs": timeout_cnt,
        "initial_cap_usd": init_cap,
        "cap_usd": cap,
        "recomputed_total_gpu_seconds": total_gpu_s,
        "recomputed_total_usd": total_usd,
        "remaining_usd": cap - total_usd,
        "offline_b1_b4_gpu_seconds": offline_gpu_s,
        "offline_b1_b4_usd": offline_usd,
        "phase_usd": phase_usd,
        "max_recompute_diff": max_diff,
    }


def _matches_forbidden_path(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/")
    return any(pattern.search(norm) for pattern in FORBIDDEN_PATH_PATTERNS)


def _list_task_files_git(worktree_root: Path) -> set[str]:
    """Return tracked and non-ignored untracked relative POSIX paths under `TASK_REL`."""
    tracked = _run_cmd(["git", "ls-files", TASK_REL], cwd=worktree_root)
    untracked = _run_cmd(
        ["git", "ls-files", "--others", "--exclude-standard", TASK_REL],
        cwd=worktree_root,
    )
    if tracked.returncode != 0 or untracked.returncode != 0:
        raise RuntimeError(f"git ls-files failed: {tracked.stderr} {untracked.stderr}")
    paths: set[str] = set()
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
    """Check 6: forbid data/weight artifacts and verify zero edits outside `TASK_REL/`."""
    task_files = _list_task_files_git(worktree_root)
    forbidden_in_task = sorted(p for p in task_files if _matches_forbidden_path(p))

    status_proc = _run_cmd(["git", "status", "--porcelain"], cwd=worktree_root)
    if status_proc.returncode != 0:
        return {"passed": False, "error": f"git status failed: {status_proc.stderr}"}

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
        diff_proc = _run_cmd(
            ["git", "diff", "--name-only", f"{BRANCH_BASE_REF}..HEAD"],
            cwd=worktree_root,
        )
        if diff_proc.returncode != 0:
            return {"passed": False, "error": f"git diff failed: {diff_proc.stderr}"}
        branch_paths = [
            line.strip().replace("\\", "/")
            for line in diff_proc.stdout.splitlines()
            if line.strip()
        ]
        outside_task_branch = [p for p in branch_paths if not p.startswith(f"{TASK_REL}/")]

    forbidden_in_branch_or_status = sorted(
        {p for p in (*status_paths, *branch_paths) if _matches_forbidden_path(p)}
    )
    passed = (
        not forbidden_in_task
        and not forbidden_in_branch_or_status
        and not outside_task_status
        and not outside_task_branch
    )
    return {
        "passed": passed,
        "check_branch_base_enabled": check_branch_base,
        "task_file_count": len(task_files),
        "forbidden_in_task": forbidden_in_task,
        "forbidden_in_branch_or_status": forbidden_in_branch_or_status,
        "outside_task_working_tree": outside_task_status,
        "outside_task_branch_changes": outside_task_branch,
    }


def _collect_known_modal_app_ids_from_logs(ev_dir: Path) -> set[str]:
    """Extract all real `ap-[A-Za-z0-9]+` Modal App IDs from committed `*.log` files."""
    app_ids: set[str] = set()
    app_re = re.compile(r"ap-[A-Za-z0-9]+")
    for log_file in sorted(ev_dir.glob("*.log")):
        text = log_file.read_text(encoding="utf-8", errors="replace")
        app_ids.update(app_re.findall(text))
    return app_ids


def _strip_cell_md(cell: str) -> str:
    """Strip Markdown bold/italic/backtick markers from a table cell and normalize spacing."""
    cleaned = re.sub(r"\*{1,2}", "", cell).replace("`", "")
    return " ".join(cleaned.split())


def _split_md_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [_strip_cell_md(part) for part in stripped.split("|")]


def _parse_markdown_tables(text: str) -> list[dict[str, Any]]:
    """Extract GFM pipe tables outside fenced code blocks as normalized header/row lists."""
    text_no_code = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    lines = text_no_code.splitlines()
    sep_re = re.compile(r"\|(?:\s*:?-{3,}:?\s*\|)+\s*")
    tables: list[dict[str, Any]] = []
    idx = 0
    while idx + 1 < len(lines):
        hdr_line = lines[idx].strip()
        sep_line = lines[idx + 1].strip()
        if hdr_line.startswith("|") and sep_re.fullmatch(sep_line):
            headers = _split_md_table_row(hdr_line)
            sep_cols = _split_md_table_row(sep_line)
            if len(headers) >= 2 and len(sep_cols) == len(headers):
                rows: list[list[str]] = []
                row_idx = idx + 2
                while row_idx < len(lines):
                    row_line = lines[row_idx].strip()
                    if not row_line.startswith("|") or "|" not in row_line[1:]:
                        break
                    cells = _split_md_table_row(row_line)
                    if len(cells) != len(headers):
                        break
                    rows.append(cells)
                    row_idx += 1
                tables.append({"headers": headers, "rows": rows})
                idx = row_idx
                continue
        idx += 1
    return tables


def _find_single_table(
    tables: list[dict[str, Any]],
    predicate: Any,
    label: str,
    errors: list[str],
) -> dict[str, Any] | None:
    matches = [tbl for tbl in tables if predicate(tbl["headers"])]
    if len(matches) != 1:
        errors.append(f"{label}: expected 1 table, found {len(matches)}")
        return None
    return matches[0]


def _find_single_row(
    rows: list[list[str]],
    predicate: Any,
    label: str,
    errors: list[str],
) -> list[str] | None:
    matches = [row for row in rows if predicate(row)]
    if len(matches) != 1:
        errors.append(f"{label}: expected 1 row, found {len(matches)}")
        return None
    return matches[0]


def _check_cell_eq(actual: str, expected: str, label: str, errors: list[str]) -> int:
    if actual != expected:
        errors.append(f"{label}: expected {expected!r}, got {actual!r}")
    return 1


def check_readme_round_half_up_consistency(
    readme_text: str,
    results_obj: dict[str, Any],
    ledger_obj: dict[str, Any],
    index_report_obj: dict[str, Any],
) -> dict[str, Any]:
    """Audit `README.md` tables cell-by-cell with `ROUND_HALF_UP` metrics, CIs, W/T/L, pools, and costs."""
    tables = _parse_markdown_tables(readme_text)
    errors: list[str] = []
    checked_cells = 0

    # Table 1: 6 systems (quality metrics, CIs, live latency/GPU-s/USD or strict replay label).
    tbl1 = _find_single_table(
        tables,
        lambda h: len(h) == 9
        and "nDCG@10" in h[2]
        and "Recall@1" in h[3]
        and "Recall@3" in h[4]
        and "Recall@20" in h[5]
        and "Mean / p50 / p95" in h[6]
        and "GPU-s" in h[7]
        and "USD / 1.000" in h[8],
        "table1",
        errors,
    )
    if tbl1 is not None:
        for sys_name in ALL_SYSTEMS:
            pat = re.compile(rf"(?<![A-Za-z0-9_-]){re.escape(sys_name)}(?![A-Za-z0-9_-])")
            row = _find_single_row(tbl1["rows"], lambda r, p=pat: bool(p.search(r[0])), f"table1.{sys_name}", errors)
            if row is None:
                continue
            sys_d = results_obj["systems"][sys_name]
            ci = sys_d["ci95"]
            checked_cells += _check_cell_eq(
                row[2],
                f"{fmt_round_half_up(sys_d['mean']['ndcg@10'], 4)} "
                f"[{fmt_round_half_up(ci['ndcg@10']['ci95_low'], 4)}; "
                f"{fmt_round_half_up(ci['ndcg@10']['ci95_high'], 4)}]",
                f"table1.{sys_name}.ndcg@10",
                errors,
            )
            for col_idx, metric in ((3, "recall@1"), (4, "recall@3"), (5, "recall@20")):
                checked_cells += _check_cell_eq(
                    row[col_idx],
                    f"{fmt_round_half_up(sys_d['mean'][metric] * 100.0, 2)}% "
                    f"[{fmt_round_half_up(ci[metric]['ci95_low'] * 100.0, 2)}; "
                    f"{fmt_round_half_up(ci[metric]['ci95_high'] * 100.0, 2)}]",
                    f"table1.{sys_name}.{metric}",
                    errors,
                )
            if sys_name in LIVE_SYSTEMS:
                lat = sys_d["live_latency_ms"]
                checked_cells += _check_cell_eq(
                    row[6],
                    f"{fmt_round_half_up(lat['mean_ms'], 2)} / "
                    f"{fmt_round_half_up(lat['p50_ms'], 2)} / "
                    f"{fmt_round_half_up(lat['p95_ms'], 2)}",
                    f"table1.{sys_name}.latency_ms",
                    errors,
                )
                checked_cells += _check_cell_eq(
                    row[7],
                    fmt_round_half_up(lat["gpu_seconds"], 2),
                    f"table1.{sys_name}.gpu_seconds",
                    errors,
                )
                checked_cells += _check_cell_eq(
                    row[8],
                    f"${fmt_round_half_up(lat['l4_usd_per_1000'], 4)}",
                    f"table1.{sys_name}.l4_usd_per_1000",
                    errors,
                )
            else:
                for col_idx, col_lbl in ((6, "latency_ms"), (7, "gpu_seconds"), (8, "l4_usd_per_1000")):
                    checked_cells += _check_cell_eq(
                        row[col_idx],
                        "Không áp dụng (replay)",
                        f"table1.{sys_name}.{col_lbl}",
                        errors,
                    )

    # Table 2A: 5 quality contrasts (delta, CI95, W/T/L inside every row/metric cell).
    tbl2a = _find_single_table(
        tables,
        lambda h: len(h) == 5
        and "Phép đối chứng" in h[0]
        and "ΔnDCG@10" in h[1]
        and "ΔRecall@1" in h[2]
        and "ΔRecall@3" in h[3]
        and "ΔRecall@20" in h[4],
        "table2a",
        errors,
    )
    if tbl2a is not None:
        for cname, arm_a, arm_b in QUALITY_CONTRAST_SPECS:
            label = f"{arm_a} − {arm_b}"
            row = _find_single_row(tbl2a["rows"], lambda r, lbl=label: r[0] == lbl, f"table2a.{cname}", errors)
            if row is None:
                continue
            metrics = results_obj["quality_contrasts"][cname]["metrics"]
            for col_idx, metric in ((1, "ndcg@10"), (2, "recall@1"), (3, "recall@3"), (4, "recall@20")):
                scale = 100.0 if metric != "ndcg@10" else 1.0
                dp = 2 if metric != "ndcg@10" else 4
                md = metrics[metric]
                wtl = f"({int(md['wins_a'])}/{int(md['ties'])}/{int(md['losses_a'])})"
                exp_cell = (
                    f"{fmt_round_half_up(md['mean'] * scale, dp, signed=True)} "
                    f"[{fmt_round_half_up(md['ci95_low'] * scale, dp, signed=True)}; "
                    f"{fmt_round_half_up(md['ci95_high'] * scale, dp, signed=True)}] "
                    f"{wtl}"
                )
                checked_cells += _check_cell_eq(row[col_idx], exp_cell, f"table2a.{cname}.{metric}", errors)

    # Table 2B: 3 live latency contrasts (scope, delta_ms, speed ratio, W/T/L per row).
    tbl2b = _find_single_table(
        tables,
        lambda h: len(h) == 5
        and "độ trễ" in h[0]
        and "comparison_scope" in h[1]
        and "ΔMean" in h[2]
        and "Tỷ số tốc độ" in h[3]
        and "W/T/L" in h[4],
        "table2b",
        errors,
    )
    if tbl2b is not None:
        for cname, arm_a, arm_b, exp_scope in LATENCY_CONTRAST_SPECS:
            label = f"{arm_a} − {arm_b}"
            row = _find_single_row(tbl2b["rows"], lambda r, lbl=label: r[0] == lbl, f"table2b.{cname}", errors)
            if row is None:
                continue
            lc = results_obj["latency_contrasts"][cname]
            dm = lc["delta_ms"]
            checked_cells += 1
            if exp_scope not in row[1] or lc["comparison_scope"] not in row[1]:
                errors.append(f"table2b.{cname}.scope: expected {exp_scope!r} in {row[1]!r}")
            elif exp_scope == "within_container_abba_86_86" and "AB/BA" not in row[1]:
                errors.append(f"table2b.{cname}.scope: expected AB/BA mention in {row[1]!r}")
            checked_cells += _check_cell_eq(
                row[2],
                f"{fmt_round_half_up(dm['mean'], 2, signed=True)} "
                f"[{fmt_round_half_up(dm['ci95_low'], 2, signed=True)}; "
                f"{fmt_round_half_up(dm['ci95_high'], 2, signed=True)}]",
                f"table2b.{cname}.delta_ms",
                errors,
            )
            checked_cells += _check_cell_eq(
                row[3],
                f"{fmt_round_half_up(lc['speed_ratio_a_over_b'], 2)}×",
                f"table2b.{cname}.speed_ratio",
                errors,
            )
            checked_cells += _check_cell_eq(
                row[4],
                f"{int(dm['wins_a'])}/{int(dm['ties'])}/{int(dm['losses_a'])}",
                f"table2b.{cname}.wtl",
                errors,
            )

    # Table 3: 8 candidate pools (mean pool size [min; max] and recall % per row).
    tbl3 = _find_single_table(
        tables,
        lambda h: len(h) == 4
        and "candidate_pools" in h[0]
        and "Kích thước trung bình" in h[2]
        and "Recall" in h[3],
        "table3",
        errors,
    )
    pools = results_obj.get("supplementary_coverage", {}).get("candidate_pools", {})
    if len(pools) != 8:
        errors.append(f"table3: expected 8 pools in results JSON, got {len(pools)}")
    elif tbl3 is not None:
        for pool_name, pool_d in sorted(pools.items()):
            row = _find_single_row(tbl3["rows"], lambda r, pn=pool_name: r[0] == pn, f"table3.{pool_name}", errors)
            if row is None:
                continue
            checked_cells += _check_cell_eq(
                row[2],
                f"{fmt_round_half_up(pool_d['mean_pool_size'], 2)} "
                f"[{int(pool_d['min_pool_size'])}; {int(pool_d['max_pool_size'])}]",
                f"table3.{pool_name}.pool_size",
                errors,
            )
            checked_cells += _check_cell_eq(
                row[3],
                f"{fmt_round_half_up(float(pool_d['mean_recall']) * 100.0, 2)}%",
                f"table3.{pool_name}.mean_recall",
                errors,
            )

    # Section 6 Layer 1 table (filtering strictly on status in {"completed", "timeout_or_cancelled"}).
    valid_statuses = {"completed", "timeout_or_cancelled"}
    valid_entries = [e for e in ledger_obj["entries"] if e.get("status") in valid_statuses]
    recomp_total_gpu_s = sum(float(e["billed_gpu_seconds"]) for e in valid_entries)
    recomp_total_usd = sum(float(e["billed_usd"]) for e in valid_entries)
    if abs(recomp_total_usd - float(ledger_obj["reconciled_usd"])) > FLOAT_TOL:
        errors.append(
            f"layer1.reconciled_usd mismatch: {recomp_total_usd!r} vs {ledger_obj['reconciled_usd']!r}"
        )
    if abs(recomp_total_gpu_s - float(ledger_obj["reconciled_gpu_seconds"])) > FLOAT_TOL:
        errors.append(
            f"layer1.reconciled_gpu_seconds mismatch: {recomp_total_gpu_s!r} vs {ledger_obj['reconciled_gpu_seconds']!r}"
        )

    tbl_l1 = _find_single_table(
        tables,
        lambda h: len(h) == 6
        and "Giai đoạn" in h[0]
        and "Số job" in h[1]
        and "L4-giây" in h[2]
        and "5 chữ số" in h[3]
        and "4 chữ số" in h[4],
        "layer1_cost_table",
        errors,
    )
    if tbl_l1 is not None:
        l1_specs = (
            ("pilot", lambda r: "pilot" in r[0], lambda e: e.get("phase") == "pilot"),
            ("b1_b4", lambda r: "B1–B4" in r[0], lambda e: e.get("phase") in {"B1", "B2", "B3", "B4"}),
            (
                "phase_c",
                lambda r: "C1a" in r[0] and "C1b" in r[0] and "C2" in r[0],
                lambda e: e.get("phase") in {"C1a", "C1b", "C2"},
            ),
            ("total", lambda r: "Tổng sổ cái" in r[0], lambda e: True),
        )
        for grp_name, row_pred, ent_pred in l1_specs:
            row = _find_single_row(tbl_l1["rows"], row_pred, f"layer1.{grp_name}", errors)
            if row is None:
                continue
            grp_entries = [e for e in valid_entries if ent_pred(e)]
            grp_gpu_s = sum(float(e["billed_gpu_seconds"]) for e in grp_entries)
            grp_usd = sum(float(e["billed_usd"]) for e in grp_entries)
            checked_cells += 1
            if f"{len(grp_entries)} job" not in row[1]:
                errors.append(f"layer1.{grp_name}.jobs: expected '{len(grp_entries)} job' in {row[1]!r}")
            checked_cells += _check_cell_eq(
                row[2], fmt_round_half_up(grp_gpu_s, 2), f"layer1.{grp_name}.gpu_seconds", errors
            )
            checked_cells += _check_cell_eq(
                row[3], f"${fmt_round_half_up(grp_usd, 5)}", f"layer1.{grp_name}.usd_5dp", errors
            )
            checked_cells += _check_cell_eq(
                row[4], f"${fmt_round_half_up(grp_usd, 4)}", f"layer1.{grp_name}.usd_4dp", errors
            )

    # Section 6 Layer 2 table (offline B1-B4 from heaven-index-report.json).
    tbl_l2 = _find_single_table(
        tables,
        lambda h: len(h) == 6
        and "Bước dựng chỉ mục" in h[0]
        and "Số job" in h[2]
        and "L4-giây" in h[3]
        and "Chi phí" in h[4],
        "layer2_cost_table",
        errors,
    )
    if tbl_l2 is not None:
        steps_obj = index_report_obj.get("steps", {})
        for phase in ("B1", "B2", "B3", "B4"):
            row = _find_single_row(
                tbl_l2["rows"],
                lambda r, ph=phase: r[0].startswith(f"{ph}:"),
                f"layer2.{phase}",
                errors,
            )
            if row is None:
                continue
            step = steps_obj[phase]
            checked_cells += _check_cell_eq(
                row[3], fmt_round_half_up(step["gpu_seconds"], 2), f"layer2.{phase}.gpu_seconds", errors
            )
            checked_cells += _check_cell_eq(
                row[4],
                f"${fmt_round_half_up(step['usd'], 5)} (${fmt_round_half_up(step['usd'], 4)})",
                f"layer2.{phase}.usd",
                errors,
            )
        tot_row = _find_single_row(
            tbl_l2["rows"],
            lambda r: "Tổng dựng chỉ mục" in r[0],
            "layer2.total",
            errors,
        )
        if tot_row is not None:
            tot_gpu_s = float(index_report_obj["total_offline_index_gpu_seconds"])
            tot_usd = float(index_report_obj["total_offline_index_usd"])
            checked_cells += _check_cell_eq(
                tot_row[3], fmt_round_half_up(tot_gpu_s, 2), "layer2.total.gpu_seconds", errors
            )
            checked_cells += _check_cell_eq(
                tot_row[4],
                f"${fmt_round_half_up(tot_usd, 5)} (${fmt_round_half_up(tot_usd, 4)})",
                "layer2.total.usd",
                errors,
            )

    disclosures = {
        "post_hoc_disclosed": "post-hoc" in readme_text.lower(),
        "abba_disclosed": "AB/BA" in readme_text,
        "replay_label_disclosed": "Không áp dụng (replay)" in readme_text,
        "heaven_commit_disclosed": "3eea5ca6" in readme_text,
        "within_container_scope_disclosed": "within_container_abba_86_86" in readme_text,
        "cross_container_scope_disclosed": "cross_container_query_paired_same_sku_l4" in readme_text,
        "paper_table_separated": bool(
            re.search(r"TÁCH BIỆT|tham chiếu số liệu đã công bố", readme_text, re.IGNORECASE)
        ),
    }
    passed = not errors and all(disclosures.values())
    return {
        "passed": passed,
        "checked_cell_count": checked_cells,
        "table_errors": errors,
        "disclosures": disclosures,
    }


def check_markdown_links_and_tables(
    worktree_root: Path,
    task_dir: Path,
    ev_dir: Path,
    *,
    allow_pending_outputs: bool = False,
) -> dict[str, Any]:
    """Check 7: validate links, Modal App IDs from logs, zero user paths, and ROUND_HALF_UP tables."""
    targets = (task_dir / "README.md", ev_dir / "workflow.md")
    known_apps = _collect_known_modal_app_ids_from_logs(ev_dir)
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    app_id_re = re.compile(r"ap-[A-Za-z0-9]+")
    worktree_resolved = worktree_root.resolve()
    pending_allowed = (
        {
            (ev_dir / "verification.json").resolve(),
            (ev_dir / "hashes.json").resolve(),
        }
        if allow_pending_outputs
        else set()
    )

    report: dict[str, Any] = {}
    all_ok = True

    for md_path in targets:
        if not md_path.is_file():
            all_ok = False
            report[md_path.name] = {"passed": False, "missing_file": True}
            continue
        text = md_path.read_text(encoding="utf-8")
        leaks = scan_user_path_leaks(text)

        text_no_code = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
        links = link_re.findall(text_no_code)
        broken_rel: list[str] = []
        rel_count = 0

        for raw_target in links:
            target = raw_target.strip()
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            rel_count += 1
            path_only = target.split("#", 1)[0]
            resolved = (md_path.parent / path_only).resolve()
            try:
                resolved.relative_to(worktree_resolved)
                in_worktree = True
            except ValueError:
                in_worktree = False
            if not in_worktree or (not resolved.exists() and resolved not in pending_allowed):
                broken_rel.append(target)

        mentioned_apps = sorted(set(app_id_re.findall(text)))
        unknown_apps = [app_id for app_id in mentioned_apps if app_id not in known_apps]
        ok = rel_count > 0 and len(mentioned_apps) > 0 and not broken_rel and not unknown_apps and not leaks
        if not ok:
            all_ok = False
        report[md_path.name] = {
            "passed": ok,
            "relative_links_checked": rel_count,
            "broken_relative_links": broken_rel,
            "modal_app_ids_checked": len(mentioned_apps),
            "unknown_modal_app_ids": unknown_apps,
            "user_path_leaks": leaks,
        }

    readme_p = task_dir / "README.md"
    if readme_p.is_file():
        results_obj = _load_json_strict(ev_dir / "test172-comparison-results.json")
        ledger_obj = _load_json_strict(ev_dir / "budget-ledger.json")
        index_obj = _load_json_strict(ev_dir / "heaven-index-report.json")
        table_audit = check_readme_round_half_up_consistency(
            readme_p.read_text(encoding="utf-8"),
            results_obj,
            ledger_obj,
            index_obj,
        )
    else:
        table_audit = {"passed": False, "missing_readme": True}

    if not table_audit.get("passed"):
        all_ok = False

    return {
        "passed": all_ok,
        "known_modal_app_count": len(known_apps),
        "files": report,
        "readme_round_half_up_audit": table_audit,
    }


def check_hashes_manifest(worktree_root: Path, ev_dir: Path) -> dict[str, Any]:
    """Check 8: verify `evidence/hashes.json` is sorted and matches every other task file byte-for-byte."""
    hashes_path = ev_dir / "hashes.json"
    verif_path = ev_dir / "verification.json"
    if not hashes_path.is_file():
        return {"passed": False, "error": "Missing evidence/hashes.json"}

    hashes = _load_json_strict(hashes_path)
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
        verif_disk = _load_json_strict(verif_path)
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


def _write_json_lf(path: Path, obj: Any) -> None:
    """Serialize JSON deterministically with LF line endings and strict finite check."""
    path.write_bytes(
        (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode(
            "utf-8"
        )
    )


def _write_hashes_manifest(worktree_root: Path, ev_dir: Path) -> Path:
    hashes_rel = f"{TASK_REL}/evidence/hashes.json"
    files = sorted(_list_task_files_git(worktree_root) - {hashes_rel})
    manifest = {rel: sha256_file(worktree_root / rel) for rel in files}
    hashes_path = ev_dir / "hashes.json"
    _write_json_lf(hashes_path, manifest)
    return hashes_path


def run_verification(
    *,
    write_hashes: bool = False,
    check_hashes: bool = False,
    require_local_cache: bool = False,
    check_branch_base: bool = False,
    out_path: Path | None = None,
) -> tuple[dict[str, Any], int]:
    """Execute independent verification checks and manage `verification.json` / `hashes.json`."""
    if write_hashes and check_hashes:
        raise ValueError("--write-hashes and --check-hashes are mutually exclusive")

    ev_dir = EVIDENCE_DIR
    task_dir = ev_dir.parent
    worktree_root = find_worktree_root(ev_dir)

    checks: dict[str, Any] = {
        "1_unit_tests": check_unit_tests(worktree_root),
        "2_seals_and_parity": check_seals_and_parity(
            worktree_root,
            ev_dir,
            require_local_cache=require_local_cache,
        ),
        "3_schema_pins_and_hygiene": check_schema_pins_and_hygiene(task_dir, ev_dir),
        "4_metrics_and_bootstrap_recomputation": check_metrics_and_bootstrap_recomputation(ev_dir),
        "5_budget_ledger": check_budget_ledger(ev_dir),
        "6_git_hygiene": check_git_hygiene(
            worktree_root,
            check_branch_base=check_branch_base,
        ),
        "7_markdown_links_and_tables": check_markdown_links_and_tables(
            worktree_root,
            task_dir,
            ev_dir,
            allow_pending_outputs=write_hashes,
        ),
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

    target_out = resolve_verification_out_path(
        ev_dir,
        check_hashes=check_hashes,
        out_path=out_path,
    )
    hashes_path = ev_dir / "hashes.json"
    verif_default = ev_dir / "verification.json"

    if write_hashes:
        if not overall_passed:
            hashes_path.unlink(missing_ok=True)
            if out_path is None:
                verif_default.unlink(missing_ok=True)
            elif target_out is not None:
                _write_json_lf(target_out, payload)
            return payload, 1

        if target_out is not None:
            _write_json_lf(target_out, payload)
        _write_hashes_manifest(worktree_root, ev_dir)
        strict_links = check_markdown_links_and_tables(
            worktree_root,
            task_dir,
            ev_dir,
            allow_pending_outputs=False,
        )
        if not strict_links["passed"]:
            checks["7_markdown_links_and_tables"] = strict_links
            payload["overall_passed"] = False
            hashes_path.unlink(missing_ok=True)
            if out_path is None:
                verif_default.unlink(missing_ok=True)
            elif target_out is not None:
                _write_json_lf(target_out, payload)
            return payload, 1
        return payload, 0

    if target_out is not None:
        _write_json_lf(target_out, payload)

    return payload, (0 if overall_passed else 1)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for independent Mục 5 bundle verification."""
    parser = argparse.ArgumentParser(
        description="Independently verify Mục 5 HEAVEN vs F9 vs static+Qwen4B evidence, math, ledger, links, and hashes."
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--write-hashes",
        action="store_true",
        help="Run Checks 1-7; if all pass, write verification.json and sorted evidence/hashes.json.",
    )
    mode_group.add_argument(
        "--check-hashes",
        action="store_true",
        help="Run all 8 checks (incl. hashes.json) without overwriting verification.json unless --out is set.",
    )
    parser.add_argument(
        "--require-local-cache",
        action="store_true",
        help="Require untracked .cache/heaven-vidoseek-test172-20261210/ JSONLs & cohort.json in Check 2.",
    )
    parser.add_argument(
        "--check-branch-base",
        action="store_true",
        help=f"Verify git diff --name-only {BRANCH_BASE_REF}..HEAD only modifies files inside {TASK_REL}/.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional explicit output path for verification JSON.",
    )
    args = parser.parse_args(argv)
    payload, exit_code = run_verification(
        write_hashes=bool(args.write_hashes),
        check_hashes=bool(args.check_hashes),
        require_local_cache=bool(args.require_local_cache),
        check_branch_base=bool(args.check_branch_base),
        out_path=args.out,
    )
    print(
        json.dumps(
            {
                "overall_passed": payload["overall_passed"],
                "checks": {k: v["passed"] for k, v in payload["checks"].items()},
            },
            indent=2,
            sort_keys=True,
        )
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
