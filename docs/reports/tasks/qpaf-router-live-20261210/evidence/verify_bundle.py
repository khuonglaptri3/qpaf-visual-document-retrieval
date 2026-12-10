"""Independent 8-check verification suite for Mục 4 Qwen router & live EN->FR benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

RATE_USD_PER_S = 0.000206
INITIAL_CAP_USD = 3.50
HARD_CAP_USD = 4.80
FLOAT_TOL = 1e-12

EVIDENCE_DIR = Path(__file__).resolve().parent
TASK_REL = "docs/reports/tasks/qpaf-router-live-20261210"
MULTISEED_TASK_REL = "docs/reports/tasks/qpaf-qarf-multiseed-20261209"
PHASE1_TASK_REL = "docs/reports/tasks/qpaf-controlled-ablation-20261209"
BRANCH_BASE_REF = "502df12"

LOCAL_LIVE_PREDS_REL: dict[str, str] = {
    "physics": ".cache/qpaf-router-live-20261210/live/physics_predictions.json",
    "energy": ".cache/qpaf-router-live-20261210/live/energy_predictions.json",
}

UNITTEST_OK_RE = re.compile(r"(?m)^OK(?:\s*\([^)]*\))?\s*$")
HARDCODED_USER_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[/\\]Users[/\\]|/Users/|/home/)[^\s`'\"<>)]+",
    re.IGNORECASE,
)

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
RAW_QRELS_KEYS: frozenset[str] = frozenset({"qrels", "qrels_by_domain", "qrels_by_subset"})

FORBIDDEN_PATH_PATTERNS = (
    re.compile(r"\.parquet$", re.IGNORECASE),
    re.compile(r"resolved_pages\.json$", re.IGNORECASE),
    re.compile(r"_predictions\.json$", re.IGNORECASE),
    re.compile(r"(?:^|/)ocr_texts[^/]*", re.IGNORECASE),
    re.compile(r"(?:^|/)(?:raw_ocr|raw_markdown)[^/]*", re.IGNORECASE),
    re.compile(r"(?:^|/)qrels[^/]*", re.IGNORECASE),
    re.compile(r"\.(?:pt|pth|ckpt|safetensors)$", re.IGNORECASE),
)

JSON_FILES_TO_CHECK: tuple[str, ...] = (
    "budget-ledger.json",
    "frozen-policy.json",
    "live-energy-attempt1-timeout.calls.json",
    "live-energy-timing-summary.json",
    "live-energy.calls.json",
    "live-overlap-audit.json",
    "live-physics-timing-summary.json",
    "live-physics.calls.json",
    "live-predictions.seal.json",
    "live-queries-manifest.json",
    "live-results.json",
    "offline-router-analysis.json",
)
NON_RESULT_JSON_FILES: tuple[str, ...] = tuple(
    name for name in JSON_FILES_TO_CHECK if name != "live-results.json"
)

DOMAINS: tuple[str, str] = ("physics", "energy")
FAMILIES: tuple[str, str] = ("static", "qpaf_sa")

EXPECTED_LIVE_DOMAINS: dict[str, dict[str, Any]] = {
    "physics": {
        "dataset": "vidore/vidore_v3_physics",
        "revision": "a0de276f515acc044b72cae8de53a44bb5a8f1f5",
        "doc_language": "french",
        "doc_type": "slides",
        "text_source": "markdown",
        "version": "v3",
        "queries": 302,
        "docs": 42,
        "pages": 1674,
        "clusters": 19,
        "full_blocks": 37,
        "tail_size": 6,
    },
    "energy": {
        "dataset": "vidore/vidore_v3_energy",
        "revision": "caec06d3c73434d635f710f93bcd898331c59f20",
        "doc_language": "french",
        "doc_type": "report",
        "text_source": "markdown",
        "version": "v3",
        "queries": 308,
        "docs": 41,
        "pages": 2225,
        "clusters": 26,
        "full_blocks": 38,
        "tail_size": 4,
    },
}


def sha256_file(path: Path) -> str:
    """Return lowercase hexadecimal SHA-256 digest of `path`."""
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


def _find_forbidden_keys(
    obj: Any,
    *,
    forbidden: frozenset[str] = FORBIDDEN_FIELDS,
    prefix: str = "",
) -> list[str]:
    """Recursively scan nested JSON structures for any forbidden schema field key."""
    hits: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            key_str = str(k)
            sub = f"{prefix}.{key_str}" if prefix else key_str
            if key_str in forbidden:
                hits.append(sub)
            hits.extend(_find_forbidden_keys(v, forbidden=forbidden, prefix=sub))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            hits.extend(_find_forbidden_keys(item, forbidden=forbidden, prefix=f"{prefix}[{idx}]"))
    return hits


def _find_hardcoded_user_paths(text: str) -> list[str]:
    """Detect machine-specific `C:/Users/...`, `C:\\Users\\...`, `/Users/...`, `/home/...` leaks."""
    return HARDCODED_USER_PATH_RE.findall(text)


def _find_hardcoded_user_paths_in_json(obj: Any, prefix: str = "") -> list[str]:
    """Recursively scan all string keys/values in parsed JSON for user-home path leaks."""
    hits: list[str] = []
    if isinstance(obj, str):
        for match in _find_hardcoded_user_paths(obj):
            hits.append(f"{prefix}: {match}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            key_str = str(k)
            sub = f"{prefix}.{key_str}" if prefix else key_str
            for match in _find_hardcoded_user_paths(key_str):
                hits.append(f"{sub} (key): {match}")
            hits.extend(_find_hardcoded_user_paths_in_json(v, sub))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            hits.extend(_find_hardcoded_user_paths_in_json(item, f"{prefix}[{idx}]"))
    return hits


def resolve_verification_out_path(
    ev_dir: Path,
    *,
    check_hashes: bool,
    out_path: Path | None,
) -> Path | None:
    """Resolve destination path for verification JSON without clobbering on `--check-hashes`."""
    if out_path is not None:
        return out_path
    if check_hashes:
        return None
    return ev_dir / "verification.json"


def check_unit_tests(worktree_root: Path) -> dict[str, Any]:
    """Check 1: independently run router, multiseed, Phase-1 ablation, and baseline unittests."""
    suites = (
        ("router", [sys.executable, "-m", "unittest", f"{TASK_REL}/evidence/test_router.py", "-v"], 21),
        ("multiseed", [sys.executable, "-m", "unittest", f"{MULTISEED_TASK_REL}/evidence/test_multiseed.py", "-v"], 20),
        ("phase1_ablation", [sys.executable, "-m", "unittest", f"{PHASE1_TASK_REL}/evidence/test_ablation.py", "-v"], 22),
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
        match = re.search(r"(?m)^Ran\s+(\d+)\s+tests?\s+in\s+([0-9.]+)s", combined)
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
    """Check 2: verify frozen policy, seal receipt, UTC order, SHA-256 chain, and local cache."""
    policy_path = ev_dir / "frozen-policy.json"
    audit_path = ev_dir / "live-overlap-audit.json"
    manifest_path = ev_dir / "live-queries-manifest.json"
    offline_path = ev_dir / "offline-router-analysis.json"
    phase1_policy_path = worktree_root / PHASE1_TASK_REL / "evidence" / "frozen-policy.json"
    seal_path = ev_dir / "live-predictions.seal.json"
    results_path = ev_dir / "live-results.json"

    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    offline = json.loads(offline_path.read_text(encoding="utf-8"))
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    results = json.loads(results_path.read_text(encoding="utf-8"))

    policy_sha = sha256_file(policy_path)
    manifest_sha = sha256_file(manifest_path)

    expected_inputs_sha = {
        "audit": sha256_file(audit_path),
        "manifest": manifest_sha,
        "offline_analysis": sha256_file(offline_path),
        "phase1_policy": sha256_file(phase1_policy_path),
    }

    sealed_dt = datetime.fromisoformat(seal["sealed_utc"])
    opened_dt = datetime.fromisoformat(results["opened_utc"])
    tz_aware = sealed_dt.tzinfo is not None and opened_dt.tzinfo is not None
    sealed_before_opened = tz_aware and (sealed_dt < opened_dt)

    qrels_sha = str(results.get("qrels_sha256", ""))
    qrels_sha_by_domain = results.get("qrels_sha256_by_domain", {})
    qrels_sha_valid = bool(re.fullmatch(r"[0-9a-f]{64}", qrels_sha)) and all(
        bool(re.fullmatch(r"[0-9a-f]{64}", str(qrels_sha_by_domain.get(slug, ""))))
        for slug in DOMAINS
    )

    parity = seal.get("pre_seal_parity", {})
    williams_dom = seal.get("williams_by_domain", {})
    williams_ok = seal.get("williams_balance_verified") is True and all(
        williams_dom.get(slug, {}).get("williams_balance_verified") is True
        and isinstance(williams_dom.get(slug, {}).get("full_blocks_count"), int)
        and isinstance(williams_dom.get(slug, {}).get("partial_tail_size"), int)
        for slug in DOMAINS
    )

    timing_summaries_ok = True
    for slug in DOMAINS:
        ts = json.loads((ev_dir / f"live-{slug}-timing-summary.json").read_text(encoding="utf-8"))
        man_allowed = manifest.get("subsets", {}).get(slug, {}).get("allowed_page_ids_sha256")
        ok_slug = (
            ts.get("slug") == slug
            and ts.get("qrels_read") is False
            and ts.get("williams_balance_verified") is True
            and ts.get("policy_sha256") == policy_sha
            and ts.get("manifest_sha256") == manifest_sha
            and ts.get("predictions_sha256") == seal.get("predictions_sha256", {}).get(slug)
            and ts.get("predictions_size_bytes") == seal.get("predictions_size_bytes", {}).get(slug)
            and ts.get("allowed_page_ids_sha256") == man_allowed
        )
        if not ok_slug:
            timing_summaries_ok = False

    cache_details: dict[str, Any] = {}
    cache_ok = True
    for slug, rel_path in LOCAL_LIVE_PREDS_REL.items():
        cache_path = find_ancestor_path(worktree_root, rel_path)
        exists = cache_path is not None and cache_path.is_file()
        if exists:
            assert cache_path is not None
            sha_val = sha256_file(cache_path)
            size_val = cache_path.stat().st_size
            sha_ok = sha_val == seal.get("predictions_sha256", {}).get(slug)
            size_ok = size_val == seal.get("predictions_size_bytes", {}).get(slug)
            dom_ok = bool(sha_ok and size_ok)
            cache_details[slug] = {
                "found": True,
                "checked": True,
                "sha256_matches": sha_ok,
                "size_matches": size_ok,
            }
        else:
            dom_ok = not require_local_cache
            cache_details[slug] = {
                "found": False,
                "checked": False,
                "sha256_matches": None,
                "size_matches": None,
            }
        if not dom_ok:
            cache_ok = False

    checks = {
        "policy_qrels_live_read_false": policy.get("qrels_live_read") is False,
        "offline_qrels_live_read_false": offline.get("qrels_live_read") is False,
        "audit_qrels_read_false": audit.get("qrels_read") is False,
        "manifest_qrels_read_false": manifest.get("qrels_read") is False,
        "policy_inputs_sha256_matches": policy.get("inputs_sha256") == expected_inputs_sha,
        "seal_qrels_read_false": seal.get("qrels_read") is False,
        "seal_williams_balance_verified": williams_ok,
        "seal_pre_seal_parity_no_abort": parity.get("systematic_abort") is False,
        "seal_same_logit_diff_le_1e12": (
            float(parity.get("same_logit_recompute_max_diff", 1.0)) <= FLOAT_TOL
            and parity.get("same_logit_rank_mismatches") == 0
        ),
        "seal_policy_sha256_matches": seal.get("policy_sha256") == policy_sha,
        "seal_manifest_sha256_matches": seal.get("manifest_sha256") == manifest_sha,
        "results_policy_sha256_matches": results.get("policy_sha256") == policy_sha,
        "results_manifest_sha256_matches": results.get("manifest_sha256") == manifest_sha,
        "results_predictions_sha256_matches": results.get("predictions_sha256") == seal.get("predictions_sha256"),
        "results_seal_exact_match": results.get("seal") == seal,
        "results_sealed_utc_matches": results.get("sealed_utc") == seal.get("sealed_utc"),
        "sealed_before_opened": sealed_before_opened,
        "qrels_sha256_valid_hex64": qrels_sha_valid,
        "timing_summaries_sha_chain_ok": timing_summaries_ok,
        "local_cache_ok": cache_ok,
    }
    return {
        "passed": all(checks.values()),
        "require_local_cache": require_local_cache,
        "policy_sha256": policy_sha,
        "manifest_sha256": manifest_sha,
        "predictions_sha256": seal.get("predictions_sha256"),
        "qrels_sha256": qrels_sha,
        "qrels_sha256_by_domain": qrels_sha_by_domain,
        "sealed_utc": seal.get("sealed_utc"),
        "opened_utc": results.get("opened_utc"),
        "replay_exact_policy_match": seal.get("replay_exact_policy_match"),
        "local_cache_details": cache_details,
        "invariants": checks,
    }


def check_audit_and_schema_hygiene(ev_dir: Path) -> dict[str, Any]:
    """Check 3: scan all 12 JSONs for forbidden keys, NaN/Inf, user-path leaks, and HF pins."""
    forbidden_hits: dict[str, list[str]] = {}
    nonfinite_hits: dict[str, list[str]] = {}
    user_path_hits: dict[str, list[str]] = {}
    raw_qrels_hits: dict[str, list[str]] = {}

    for fname in JSON_FILES_TO_CHECK:
        fpath = ev_dir / fname
        if not fpath.is_file():
            forbidden_hits[fname] = [f"Missing file {fname}"]
            continue
        data = json.loads(fpath.read_text(encoding="utf-8"))
        f_hits = _find_forbidden_keys(data, forbidden=FORBIDDEN_FIELDS)
        if f_hits:
            forbidden_hits[fname] = f_hits
        n_hits = _assert_all_finite(data, fname)
        if n_hits:
            nonfinite_hits[fname] = n_hits
        u_hits = _find_hardcoded_user_paths_in_json(data, fname)
        if u_hits:
            user_path_hits[fname] = u_hits
        if fname in NON_RESULT_JSON_FILES:
            q_hits = _find_forbidden_keys(data, forbidden=RAW_QRELS_KEYS)
            if q_hits:
                raw_qrels_hits[fname] = q_hits

    audit = json.loads((ev_dir / "live-overlap-audit.json").read_text(encoding="utf-8"))
    manifest = json.loads((ev_dir / "live-queries-manifest.json").read_text(encoding="utf-8"))
    policy = json.loads((ev_dir / "frozen-policy.json").read_text(encoding="utf-8"))
    seal = json.loads((ev_dir / "live-predictions.seal.json").read_text(encoding="utf-8"))
    results = json.loads((ev_dir / "live-results.json").read_text(encoding="utf-8"))

    calls_by_slug = {
        "physics": json.loads((ev_dir / "live-physics.calls.json").read_text(encoding="utf-8")),
        "energy": json.loads((ev_dir / "live-energy.calls.json").read_text(encoding="utf-8")),
        "energy_attempt1": json.loads(
            (ev_dir / "live-energy-attempt1-timeout.calls.json").read_text(encoding="utf-8")
        ),
    }

    pinned_ok = True
    manifest_schema_ok = True
    namespaced_ids: list[str] = []
    allowed_manifest_q_keys = {"query_id", "query", "language"}

    for slug, exp in EXPECTED_LIVE_DOMAINS.items():
        a_spec = audit.get("live_specs", {}).get(slug, {})
        p_spec = policy.get("live_specs", {}).get(slug, {})
        a_counts = audit.get("subset_counts", {}).get(slug, {})
        m_sub = manifest.get("subsets", {}).get(slug, {})
        ts = json.loads((ev_dir / f"live-{slug}-timing-summary.json").read_text(encoding="utf-8"))
        c_sub = calls_by_slug[slug]
        w_dom = seal.get("williams_by_domain", {}).get(slug, {})

        spec_ok = (
            a_spec.get("dataset") == exp["dataset"]
            and a_spec.get("revision") == exp["revision"]
            and a_spec.get("doc_language") == exp["doc_language"]
            and a_spec.get("doc_type") == exp["doc_type"]
            and a_spec.get("text_source") == exp["text_source"]
            and a_spec.get("version") == exp["version"]
            and p_spec == a_spec
            and m_sub.get("dataset") == exp["dataset"]
            and ts.get("domain") == exp["dataset"]
            and ts.get("revision") == exp["revision"]
            and c_sub.get("domain") == exp["dataset"]
            and c_sub.get("revision") == exp["revision"]
        )
        counts_ok = (
            a_counts.get("query_count") == exp["queries"]
            and a_counts.get("doc_count") == exp["docs"]
            and a_counts.get("page_count") == exp["pages"]
            and len(m_sub.get("queries", [])) == exp["queries"]
            and m_sub.get("doc_count") == exp["docs"]
            and m_sub.get("page_count") == exp["pages"]
            and bool(re.fullmatch(r"[0-9a-f]{64}", str(m_sub.get("allowed_page_ids_sha256", ""))))
            and policy.get("locked_query_counts", {}).get(slug) == exp["queries"]
            and seal.get("domain_query_counts", {}).get(slug) == exp["queries"]
            and ts.get("query_count") == exp["queries"]
            and ts.get("page_count") == exp["pages"]
            and results.get("locked_queries_by_domain", {}).get(slug) == exp["queries"]
            and results.get("doc_counts_by_domain", {}).get(slug) == exp["docs"]
            and results.get("cluster_counts_by_domain", {}).get(slug) == exp["clusters"]
            and w_dom.get("full_blocks_count") == exp["full_blocks"]
            and w_dom.get("partial_tail_size") == exp["tail_size"]
        )
        if not (spec_ok and counts_ok):
            pinned_ok = False

        for q_row in m_sub.get("queries", []):
            if (
                not isinstance(q_row, dict)
                or not set(q_row.keys()).issubset(allowed_manifest_q_keys)
                or str(q_row.get("language", "")).lower() not in {"english", "en"}
                or not str(q_row.get("query_id", ""))
                or not str(q_row.get("query", "")).strip()
            ):
                manifest_schema_ok = False
            namespaced_ids.append(f"{slug}::{q_row.get('query_id')}")

    if (
        calls_by_slug["energy_attempt1"].get("domain") != EXPECTED_LIVE_DOMAINS["energy"]["dataset"]
        or calls_by_slug["energy_attempt1"].get("revision") != EXPECTED_LIVE_DOMAINS["energy"]["revision"]
    ):
        pinned_ok = False

    unique_namespaced_ok = len(namespaced_ids) == 610 and len(set(namespaced_ids)) == 610

    audit_scope = audit.get("audit_scope", {})
    scope_paths_ok = True
    for prior_name in ("vidoseek", "phase1_vidore", "live_cs", "muc3_confirmation"):
        entry = audit_scope.get(prior_name, {})
        if entry.get("available") is not True:
            scope_paths_ok = False
        for src in entry.get("source", []):
            if (
                not isinstance(src, str)
                or "\\" in src
                or src.startswith("/")
                or bool(_find_hardcoded_user_paths(src))
                or not src.startswith(("data/", "docs/", "results/", ".cache/"))
            ):
                scope_paths_ok = False

    overview = audit.get("overview", {})
    zero_collisions_ok = (
        overview.get("prior_collision_count") == 0
        and overview.get("pairwise_collision_count") == 0
        and overview.get("total_excluded_docs") == 0
        and overview.get("total_excluded_pages") == 0
        and overview.get("total_excluded_queries") == 0
    )

    passed = (
        not forbidden_hits
        and not nonfinite_hits
        and not user_path_hits
        and not raw_qrels_hits
        and pinned_ok
        and manifest_schema_ok
        and unique_namespaced_ok
        and scope_paths_ok
        and zero_collisions_ok
    )
    return {
        "passed": passed,
        "forbidden_field_hits": forbidden_hits,
        "nonfinite_values": nonfinite_hits,
        "user_path_leaks_in_json": user_path_hits,
        "raw_qrels_key_hits": raw_qrels_hits,
        "pinned_revs_and_counts_ok": pinned_ok,
        "manifest_allow_list_schema_ok": manifest_schema_ok,
        "unique_namespaced_query_count": len(set(namespaced_ids)),
        "audit_scope_repo_relative_posix_ok": scope_paths_ok,
        "zero_collisions_and_exclusions_ok": zero_collisions_ok,
    }


def _recompute_live_arms_and_diff(
    per_query_live: dict[str, dict[str, dict[str, dict[str, Any]]]],
    stored_arms: dict[str, Any],
    *,
    domains: list[str],
    arms: tuple[str, ...],
    metric_names: tuple[str, ...],
    l4_rate: float,
    timing_summaries: dict[str, dict[str, Any]],
) -> tuple[float, float, float, bool]:
    """Independently recompute `live_arms` (`per_domain`, `pooled`, `macro2`) and check timings."""
    import numpy as np

    max_diff = 0.0
    max_ms_abs_diff = 0.0
    max_ms_rel_diff = 0.0
    timing_match = True
    ms_scale_keys = {"mean_ms", "p50_ms", "p95_ms", "gpu_s_per_1000q"}

    def _record(key: str, exp_v: float, got_v: float) -> None:
        nonlocal max_diff, max_ms_abs_diff, max_ms_rel_diff
        abs_d = abs(exp_v - got_v)
        if key in ms_scale_keys:
            max_ms_abs_diff = max(max_ms_abs_diff, abs_d)
            max_ms_rel_diff = max(max_ms_rel_diff, abs_d / max(1.0, abs(got_v)))
        else:
            max_diff = max(max_diff, abs_d)

    counts = {dom: len(per_query_live[dom][arms[0]]) for dom in domains}
    total_n = sum(counts.values())
    weights = {dom: float(counts[dom] / total_n) for dom in domains}
    macro_w = 1.0 / float(len(domains))

    for arm in arms:
        per_dom_exp: dict[str, dict[str, Any]] = {}
        for dom in domains:
            q_map = per_query_live[dom][arm]
            n_d = counts[dom]
            ms_arr = np.asarray([float(v["ms"]) for v in q_map.values()], dtype=np.float64)
            mean_ms = float(ms_arr.mean())
            p50_ms, p95_ms = np.percentile(ms_arr, [50.0, 95.0])
            called = sum(1 for v in q_map.values() if float(v["routed"]) > 0.5)
            exp = {
                **{
                    m: float(sum(float(v[m]) for v in q_map.values()) / n_d)
                    for m in metric_names
                },
                "queries": n_d,
                "called_queries": called,
                "call_rate": float(called / n_d),
                "mean_ms": mean_ms,
                "p50_ms": float(p50_ms),
                "p95_ms": float(p95_ms),
                "gpu_s_per_1000q": mean_ms,
                "l4_usd_per_1000q": float(mean_ms * l4_rate),
            }
            per_dom_exp[dom] = exp
            st = stored_arms["per_domain"][dom][arm]
            if exp["queries"] != st["queries"] or exp["called_queries"] != st["called_queries"]:
                timing_match = False
            for key in (*metric_names, "call_rate", "mean_ms", "p50_ms", "p95_ms", "gpu_s_per_1000q", "l4_usd_per_1000q"):
                _record(key, exp[key], float(st[key]))

            ts_arm = timing_summaries[dom]["warm_arm_timings"][arm]
            if int(ts_arm["routed_count"]) != called:
                timing_match = False
            for t_key in ("call_rate", "mean_ms", "p50_ms", "p95_ms", "gpu_s_per_1000q", "l4_usd_per_1000q"):
                _record(t_key, exp[t_key], float(ts_arm[t_key]))

        pooled_ms = np.concatenate(
            [np.asarray([float(v["ms"]) for v in per_query_live[dom][arm].values()], dtype=np.float64) for dom in domains]
        )
        p_mean_ms = float(pooled_ms.mean())
        p50_p, p95_p = np.percentile(pooled_ms, [50.0, 95.0])
        p_called = sum(per_dom_exp[dom]["called_queries"] for dom in domains)
        p_exp = {
            **{m: sum(weights[dom] * per_dom_exp[dom][m] for dom in domains) for m in metric_names},
            "call_rate": float(p_called / total_n),
            "mean_ms": p_mean_ms,
            "p50_ms": float(p50_p),
            "p95_ms": float(p95_p),
            "gpu_s_per_1000q": p_mean_ms,
            "l4_usd_per_1000q": float(p_mean_ms * l4_rate),
        }
        st_p = stored_arms["pooled"][arm]
        if int(st_p["queries"]) != total_n or int(st_p["called_queries"]) != p_called:
            timing_match = False
        for key in p_exp:
            _record(key, p_exp[key], float(st_p[key]))

        m_mean_ms = sum(per_dom_exp[dom]["mean_ms"] for dom in domains) * macro_w
        m_exp = {
            **{m: sum(per_dom_exp[dom][m] for dom in domains) * macro_w for m in metric_names},
            "call_rate": sum(per_dom_exp[dom]["call_rate"] for dom in domains) * macro_w,
            "mean_ms": m_mean_ms,
            "p50_ms": sum(per_dom_exp[dom]["p50_ms"] for dom in domains) * macro_w,
            "p95_ms": sum(per_dom_exp[dom]["p95_ms"] for dom in domains) * macro_w,
            "gpu_s_per_1000q": m_mean_ms,
            "l4_usd_per_1000q": float(m_mean_ms * l4_rate),
        }
        st_m = stored_arms["macro2"][arm]
        if int(st_m["domain_count"]) != len(domains) or int(st_m["queries"]) != total_n:
            timing_match = False
        for key in m_exp:
            _record(key, m_exp[key], float(st_m[key]))

    return max_diff, max_ms_abs_diff, max_ms_rel_diff, timing_match


def _compare_bootstrap_summary(exp: dict[str, Any], stored: dict[str, Any]) -> float:
    """Return max absolute diff across scalar bootstrap summary fields and CI95 bounds."""
    diff = max(
        abs(float(exp["mean"]) - float(stored["mean"])),
        abs(float(exp["bootstrap_std"]) - float(stored["bootstrap_std"])),
        abs(float(exp["bootstrap_var"]) - float(stored["bootstrap_var"])),
        abs(float(exp["ci95"][0]) - float(stored["ci95"][0])),
        abs(float(exp["ci95"][1]) - float(stored["ci95"][1])),
    )
    return diff


def check_results_and_verdict_recomputation(
    ev_dir: Path,
    *,
    expected_counts: dict[str, int] | None = None,
    expected_draws: int = 10_000,
) -> dict[str, Any]:
    """Check 4: fresh-clone recomputation of all live/replay means, 10k bootstrap CIs, and verdicts."""
    if str(EVIDENCE_DIR) not in sys.path:
        sys.path.insert(0, str(EVIDENCE_DIR))
    from router_math import (
        ARMS,
        METRIC_NAMES,
        evaluate_router_verdicts,
        exact_random_expectation,
        paired_router_vs_random_bootstrap,
        stratified_cluster_bootstrap,
    )

    exp_counts = expected_counts if expected_counts is not None else {
        d: int(EXPECTED_LIVE_DOMAINS[d]["queries"]) for d in DOMAINS
    }

    nonfinite: dict[str, list[str]] = {}
    for fname in JSON_FILES_TO_CHECK:
        fpath = ev_dir / fname
        if fpath.is_file():
            data = json.loads(fpath.read_text(encoding="utf-8"))
            bad = _assert_all_finite(data, fname)
            if bad:
                nonfinite[fname] = bad

    results = json.loads((ev_dir / "live-results.json").read_text(encoding="utf-8"))
    policy = json.loads((ev_dir / "frozen-policy.json").read_text(encoding="utf-8"))
    timing_summaries = {
        dom: json.loads((ev_dir / f"live-{dom}-timing-summary.json").read_text(encoding="utf-8"))
        for dom in DOMAINS
    }

    bi = results["bootstrap_inputs"]
    domains = list(bi["domains"])
    clusters_by_dom = bi["clusters"]
    pq_live = bi["per_query_live"]
    pq_replay = bi["per_query_replay"]
    draws = int(results["bootstrap_draws"])
    seed = int(results["bootstrap_seed"])

    counts_ok = (
        results.get("graded") is True
        and domains == list(DOMAINS)
        and bi.get("locked_query_counts") == exp_counts
        and results.get("locked_queries_by_domain") == exp_counts
        and results.get("total_locked_queries") == sum(exp_counts.values())
        and draws == expected_draws
        and seed == 20261209
        and results.get("queries_affected_by_doc_exclusion_count") == 0
        and results.get("queries_without_positive_count") == 0
        and all(len(clusters_by_dom[d]) >= 2 for d in domains)
        and results.get("single_cluster_domains") == []
        and results.get("pooled_ci_conditional_on_single_cluster_domains") is False
    )

    l4_rate = float(policy.get("l4_rate_usd_per_s", RATE_USD_PER_S))
    max_arms_diff, max_timing_ms_abs_diff, max_timing_ms_rel_diff, timings_exact_ok = _recompute_live_arms_and_diff(
        pq_live,
        results["live_arms"],
        domains=domains,
        arms=ARMS,
        metric_names=METRIC_NAMES,
        l4_rate=l4_rate,
        timing_summaries=timing_summaries,
    )

    # Verify tau_25pct call-rate shift against exact `dev_rate_actual = k_25pct / total_dev`.
    max_shift_diff = 0.0
    shift_data = results["tau_25pct_call_rate_shift"]
    for fam in FAMILIES:
        cfg25 = policy["tau_25pct"][fam]
        exp_dev_rate = float(cfg25["routed_count"] / cfg25["total_queries"])
        sh_fam = shift_data[fam]
        max_shift_diff = max(max_shift_diff, abs(exp_dev_rate - float(sh_fam["dev_rate_actual"])))
        arm25 = f"{fam}_router_25pct"
        for scope_val, arm_rate in (
            *((sh_fam["per_domain"][d], results["live_arms"]["per_domain"][d][arm25]["call_rate"]) for d in domains),
            (sh_fam["pooled"], results["live_arms"]["pooled"][arm25]["call_rate"]),
            (sh_fam["macro2"], results["live_arms"]["macro2"][arm25]["call_rate"]),
        ):
            max_shift_diff = max(
                max_shift_diff,
                abs(float(arm_rate) - float(scope_val["live_rate"])),
                abs(100.0 * (float(arm_rate) - exp_dev_rate) - float(scope_val["shift_pp"])),
            )

    # Recompute ALL 10k-draw stratified cluster bootstrap contrasts for live tau_tol & tau_25pct.
    max_boot_diff = 0.0
    k1_guard_ok = True
    for p_name, tag in (("tau_tol", "tol"), ("tau_25pct", "25pct")):
        stored_c = results["live_contrasts"][p_name]
        arm_st = f"static_router_{tag}"
        arm_sa = f"qpaf_sa_router_{tag}"
        specs = (
            (f"static_{tag}_vs_static_100", arm_st, "static_100", ("ndcg10", "hit1")),
            (f"qpaf_sa_{tag}_vs_qpaf_sa_100", arm_sa, "qpaf_sa_100", ("ndcg10", "hit1")),
            (f"qpaf_sa_{tag}_vs_static_{tag}", arm_sa, arm_st, ("ndcg10", "hit1")),
            (f"calls_qpaf_sa_{tag}_minus_static_{tag}", arm_sa, arm_st, ("routed",)),
            (f"latency_ms_qpaf_sa_{tag}_minus_static_{tag}", arm_sa, arm_st, ("ms",)),
        )
        for c_key, left_arm, right_arm, fields in specs:
            for fld in fields:
                vals = {
                    dom: {
                        qid: float(pq_live[dom][left_arm][qid][fld])
                        - float(pq_live[dom][right_arm][qid][fld])
                        for qid in pq_live[dom][left_arm]
                    }
                    for dom in domains
                }
                recomp = stratified_cluster_bootstrap(vals, clusters_by_dom, draws=draws, seed=seed)
                for scope in ("pooled", "macro2"):
                    s_block = stored_c[scope][c_key][fld] if len(fields) == 2 else stored_c[scope][c_key]
                    max_boot_diff = max(max_boot_diff, _compare_bootstrap_summary(recomp[scope], s_block))
                for dom in domains:
                    d_block = (
                        stored_c["per_domain"][dom][c_key][fld]
                        if len(fields) == 2
                        else stored_c["per_domain"][dom][c_key]
                    )
                    max_boot_diff = max(
                        max_boot_diff, _compare_bootstrap_summary(recomp["per_domain"][dom], d_block)
                    )

    # Recompute exact verdicts via `router_math.evaluate_router_verdicts`.
    tol_stored = results["live_contrasts"]["tau_tol"]
    recomp_verdict = evaluate_router_verdicts(
        tol_stored["pooled"],
        tol_stored["per_domain"],
        {d: len(clusters_by_dom[d]) for d in domains},
        tol_ndcg10=float(policy.get("tol_ndcg10", -0.005)),
        tol_hit1=float(policy.get("tol_hit1", -0.01)),
    )
    verdict_ok = recomp_verdict == results.get("verdicts")

    # Recompute ALL matched-budget and budget-grid replay blocks & enforce zero live latency.
    replay_no_latency_ok = True
    replay_quotas_ok = True
    weights = {d: float(exp_counts[d] / sum(exp_counts.values())) for d in domains}

    replay_blocks: list[tuple[str, dict[str, Any], dict[str, Any], dict[str, int]]] = []
    for p_name, tag in (("tau_tol", "tol"), ("tau_25pct", "25pct")):
        expected_q = {
            d: min(
                int(results["live_arms"]["per_domain"][d][f"static_router_{tag}"]["called_queries"]),
                int(results["live_arms"]["per_domain"][d][f"qpaf_sa_router_{tag}"]["called_queries"]),
            )
            for d in domains
        }
        replay_blocks.append(
            (
                f"matched_budget.{p_name}",
                results["replay_matched_budget"][p_name],
                pq_replay["matched_budget"][p_name],
                expected_q,
            )
        )
    for frac_label, frac in (("0pct", 0.0), ("25pct", 0.25), ("50pct", 0.50), ("75pct", 0.75), ("100pct", 1.0)):
        expected_q = {
            d: (exp_counts[d] if frac == 1.0 else math.floor(frac * exp_counts[d]))
            for d in domains
        }
        replay_blocks.append(
            (
                f"budget_grid.{frac_label}",
                results["replay_budget_grid"][frac_label],
                pq_replay["budget_grid"][frac_label],
                expected_q,
            )
        )

    for _lbl, r_sum, r_pq, exp_q in replay_blocks:
        if r_sum.get("live_latency_ms") is not None or r_sum.get("latency_note") != "replay_only_no_live_latency":
            replay_no_latency_ok = False
        if r_sum.get("quotas_by_domain") != exp_q or r_pq.get("quotas_by_domain") != exp_q:
            replay_quotas_ok = False

        pq_dom = r_pq["per_domain"]
        for dom in domains:
            for fam in FAMILIES:
                q_map = pq_dom[dom][fam]
                routed_cnt = sum(1 for row in q_map.values() if float(row["routed"]) > 0.5)
                if routed_cnt != exp_q[dom]:
                    replay_quotas_ok = False
                for row in q_map.values():
                    if "ms" in row or "live_latency_ms" in row:
                        replay_no_latency_ok = False
                n_mean = sum(float(row["ndcg10"]) for row in q_map.values()) / exp_counts[dom]
                h_mean = sum(float(row["hit1"]) for row in q_map.values()) / exp_counts[dom]
                st_d = r_sum["per_domain"][dom][fam]
                max_arms_diff = max(
                    max_arms_diff,
                    abs(n_mean - float(st_d["ndcg10"])),
                    abs(h_mean - float(st_d["hit1"])),
                    abs((exp_q[dom] / exp_counts[dom]) - float(st_d["routed_rate"])),
                )
        for fam in FAMILIES:
            exp_pn = sum(weights[d] * r_sum["per_domain"][d][fam]["ndcg10"] for d in domains)
            exp_ph = sum(weights[d] * r_sum["per_domain"][d][fam]["hit1"] for d in domains)
            exp_mn = sum(r_sum["per_domain"][d][fam]["ndcg10"] for d in domains) / len(domains)
            exp_mh = sum(r_sum["per_domain"][d][fam]["hit1"] for d in domains) / len(domains)
            max_arms_diff = max(
                max_arms_diff,
                abs(exp_pn - float(r_sum["pooled"][fam]["ndcg10"])),
                abs(exp_ph - float(r_sum["pooled"][fam]["hit1"])),
                abs(exp_mn - float(r_sum["macro2"][fam]["ndcg10"])),
                abs(exp_mh - float(r_sum["macro2"][fam]["hit1"])),
            )

        # Recompute replay `QPAF-SA - static` 10k-draw cluster CIs & random baseline CIs.
        for metric in ("ndcg10", "hit1"):
            diff_dom = {
                dom: {
                    qid: float(pq_dom[dom]["qpaf_sa"][qid][metric])
                    - float(pq_dom[dom]["static"][qid][metric])
                    for qid in pq_dom[dom]["qpaf_sa"]
                }
                for dom in domains
            }
            recomp_c = stratified_cluster_bootstrap(diff_dom, clusters_by_dom, draws=draws, seed=seed)
            st_c = r_sum["contrast_qpaf_sa_minus_static"][metric]
            for scope in ("pooled", "macro2"):
                max_boot_diff = max(max_boot_diff, _compare_bootstrap_summary(recomp_c[scope], st_c[scope]))
            for dom in domains:
                max_boot_diff = max(
                    max_boot_diff, _compare_bootstrap_summary(recomp_c["per_domain"][dom], st_c["per_domain"][dom])
                )

            for fam in FAMILIES:
                chosen_d = {d: {q: float(pq_dom[d][fam][q][metric]) for q in pq_dom[d][fam]} for d in domains}
                before_d = {d: {q: float(pq_live[d][f"{fam}_0"][q][metric]) for q in pq_dom[d][fam]} for d in domains}
                after_d = {d: {q: float(pq_live[d][f"{fam}_100"][q][metric]) for q in pq_dom[d][fam]} for d in domains}
                exact_by_dom: dict[str, float] = {}
                for dom in domains:
                    mean_b = sum(before_d[dom].values()) / exp_counts[dom]
                    mean_a = sum(after_d[dom].values()) / exp_counts[dom]
                    exact_exp = exact_random_expectation(
                        mean_b, mean_a, exp_q[dom], exp_counts[dom]
                    )
                    exact_by_dom[dom] = exact_exp
                    stored_rand_d = r_sum["random_baseline"]["by_family"][fam][metric]["per_domain"][dom]["exact_expectation"]
                    max_arms_diff = max(max_arms_diff, abs(exact_exp - float(stored_rand_d)))
                rb_fm = r_sum["random_baseline"]["by_family"][fam][metric]
                max_arms_diff = max(
                    max_arms_diff,
                    abs(sum(weights[d] * exact_by_dom[d] for d in domains) - float(rb_fm["pooled"]["exact_expectation"])),
                    abs((sum(exact_by_dom[d] for d in domains) / len(domains)) - float(rb_fm["macro2"]["exact_expectation"])),
                )

                recomp_vr = paired_router_vs_random_bootstrap(
                    chosen_d, before_d, after_d, exp_q, clusters_by_dom, draws=draws, seed=seed
                )
                st_vr = r_sum["contrast_vs_random"][fam][metric]
                for scope in ("pooled", "macro2"):
                    max_boot_diff = max(max_boot_diff, _compare_bootstrap_summary(recomp_vr[scope], st_vr[scope]))
                for dom in domains:
                    max_boot_diff = max(
                        max_boot_diff,
                        _compare_bootstrap_summary(recomp_vr["per_domain"][dom], st_vr["per_domain"][dom]),
                    )

    # Verify ViDoSeek transfer replay carries `live_latency_ms is None` and exact `shift_pp`.
    vs_tr = results["replay_vidoseek_transfer"]
    for fam in FAMILIES:
        entry = vs_tr[fam]
        if entry.get("live_latency_ms") is not None or entry.get("latency_note") != "replay_only_no_live_latency":
            replay_no_latency_ok = False
        cfg_vs = policy["tau_val_clean_25pct"][fam]
        exp_vs_dev = float(cfg_vs["routed_count"] / cfg_vs["total_queries"])
        max_shift_diff = max(max_shift_diff, abs(exp_vs_dev - float(entry["dev_rate_actual"])))

    max_diff_all = max(max_arms_diff, max_shift_diff, max_boot_diff)
    passed = (
        not nonfinite
        and counts_ok
        and timings_exact_ok
        and k1_guard_ok
        and verdict_ok
        and replay_no_latency_ok
        and replay_quotas_ok
        and max_diff_all <= FLOAT_TOL
        and max_timing_ms_rel_diff <= FLOAT_TOL
    )
    return {
        "passed": passed,
        "nonfinite_values": nonfinite,
        "counts_and_clusters_ok": counts_ok,
        "timing_summaries_match_live_arms": timings_exact_ok,
        "max_arms_and_random_exact_diff": max_arms_diff,
        "max_timing_ms_abs_diff": max_timing_ms_abs_diff,
        "max_timing_ms_rel_diff": max_timing_ms_rel_diff,
        "max_dev_rate_shift_diff": max_shift_diff,
        "max_bootstrap_ci_recompute_diff": max_boot_diff,
        "verdict_recomputation_ok": verdict_ok,
        "replay_no_live_latency_ok": replay_no_latency_ok,
        "replay_per_domain_quotas_ok": replay_quotas_ok,
        "verdicts_summary": {
            "call_saving_verdict": recomp_verdict["call_saving_verdict"],
            "live_latency_verdict": recomp_verdict["live_latency_verdict"],
            "raw_latency_faster": recomp_verdict["raw_latency_faster"],
            "k1_guard_triggered": recomp_verdict["k1_guard_triggered"],
        },
    }


def check_budget_ledger(ev_dir: Path) -> dict[str, Any]:
    """Check 5: recompute all 9 escrow shard entries <= $4.80 and confirm cost separation."""
    ledger = json.loads((ev_dir / "budget-ledger.json").read_text(encoding="utf-8"))
    ts_phys = json.loads((ev_dir / "live-physics-timing-summary.json").read_text(encoding="utf-8"))
    ts_ener = json.loads((ev_dir / "live-energy-timing-summary.json").read_text(encoding="utf-8"))

    cap = float(ledger["cap_usd"])
    rate = float(ledger["rate_usd_per_s"])
    entries = ledger.get("entries", [])

    max_diff = 0.0
    status_valid_ok = len(entries) == 9
    completed_gpu_by_dom: dict[str, float] = {"physics": 0.0, "energy": 0.0}
    completed_usd_by_dom: dict[str, float] = {"physics": 0.0, "energy": 0.0}
    timeout_gpu_s = 0.0
    timeout_usd = 0.0
    gpu_total = 0.0
    usd_total = 0.0

    for item in entries:
        status = item.get("status")
        e_rate = float(item["rate_usd_per_s"])
        max_diff = max(max_diff, abs(e_rate - RATE_USD_PER_S))
        if status == "reserved" or status not in {"completed", "timeout_or_cancelled"}:
            status_valid_ok = False
            continue
        t_s = float(item["timeout_seconds"])
        o_s = float(item["overhead_buffer_seconds"])
        res_s = float(item["reserved_seconds"])
        res_usd = float(item["reserved_usd"])
        max_diff = max(max_diff, abs((t_s + o_s) - res_s), abs(res_s * e_rate - res_usd))

        if status == "completed":
            exp_gpu_s = max(float(item["container_wall_seconds"]), float(item["local_wall_seconds"]))
            dom = str(item["domain_slug"])
            completed_gpu_by_dom[dom] += exp_gpu_s
            completed_usd_by_dom[dom] += exp_gpu_s * e_rate
        else:
            exp_gpu_s = res_s
            timeout_gpu_s += exp_gpu_s
            timeout_usd += exp_gpu_s * e_rate

        billed_s = float(item["billed_gpu_seconds"])
        billed_u = float(item["billed_usd"])
        max_diff = max(
            max_diff,
            abs(billed_s - exp_gpu_s),
            abs(billed_u - (exp_gpu_s * e_rate)),
        )
        gpu_total += exp_gpu_s
        usd_total += exp_gpu_s * e_rate

    max_diff = max(
        max_diff,
        abs(gpu_total - float(ledger["reconciled_gpu_seconds"])),
        abs(usd_total - float(ledger["reconciled_usd"])),
        abs(gpu_total - float(ledger["billed_gpu_seconds"])),
        abs(usd_total - float(ledger["billed_usd"])),
        abs((cap - usd_total) - float(ledger["remaining_usd"])),
    )

    timing_cost_ok = True
    for dom, ts in (("physics", ts_phys), ("energy", ts_ener)):
        exp_cost = ts.get("experiment_gpu_cost", {})
        max_diff = max(
            max_diff,
            abs(completed_gpu_by_dom[dom] - float(exp_cost.get("total_billed_gpu_seconds", -1.0))),
            abs(completed_usd_by_dom[dom] - float(exp_cost.get("total_billed_usd", -1.0))),
        )
        off_s = ts.get("offline_seconds", {})
        if not all(float(off_s.get(k, 0.0)) > 0.0 for k in ("load_corpus_and_bm25", "load_models", "encode_page_index", "warmup")):
            timing_cost_ok = False
        warm_costs = [float(v["l4_usd_per_1000q"]) for v in ts.get("warm_arm_timings", {}).values()]
        if not warm_costs or any(abs(w - usd_total) <= 0.5 for w in warm_costs):
            timing_cost_ok = False

    escrow_clean_ok = (
        abs(cap - HARD_CAP_USD) <= FLOAT_TOL
        and abs(rate - RATE_USD_PER_S) <= FLOAT_TOL
        and float(ledger["active_reserved_seconds"]) == 0.0
        and float(ledger["active_reserved_usd"]) == 0.0
        and usd_total <= HARD_CAP_USD
    )

    passed = (
        status_valid_ok
        and escrow_clean_ok
        and timing_cost_ok
        and max_diff <= FLOAT_TOL
    )
    return {
        "passed": passed,
        "entry_count": len(entries),
        "cap_usd": cap,
        "initial_cap_usd_before_addendum": INITIAL_CAP_USD,
        "active_reserved_usd": float(ledger["active_reserved_usd"]),
        "recomputed_total_gpu_seconds": gpu_total,
        "recomputed_total_usd": usd_total,
        "remaining_usd": cap - usd_total,
        "within_cap": usd_total <= HARD_CAP_USD,
        "completed_physics_usd": completed_usd_by_dom["physics"],
        "completed_energy_usd": completed_usd_by_dom["energy"],
        "energy_attempt1_timeout_usd": timeout_usd,
        "offline_and_warm_cost_separated_ok": timing_cost_ok,
        "max_recompute_diff": max_diff,
    }


def _matches_forbidden_path(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/")
    return any(pattern.search(norm) for pattern in FORBIDDEN_PATH_PATTERNS)


def _list_task_files_git(worktree_root: Path) -> set[str]:
    """Return tracked and non-ignored untracked relative POSIX paths under `TASK_REL`."""
    tracked = _run_cmd(["git", "ls-files", TASK_REL], cwd=worktree_root)
    untracked = _run_cmd(["git", "ls-files", "--others", "--exclude-standard", TASK_REL], cwd=worktree_root)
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
    """Check 6: confirm zero forbidden files, zero edits outside task dir (incl. Phase-1, Mục 3 & src)."""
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
        diff_proc = _run_cmd(["git", "diff", "--name-only", f"{BRANCH_BASE_REF}..HEAD"], cwd=worktree_root)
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
    prior_or_src_touched = sorted(
        p
        for p in (*outside_task_status, *outside_task_branch)
        if (
            p.startswith(f"{PHASE1_TASK_REL}/")
            or p.startswith(f"{MULTISEED_TASK_REL}/")
            or p.startswith("src/")
        )
    )

    passed = (
        not forbidden_in_task
        and not forbidden_in_branch_or_status
        and not outside_task_branch
        and not outside_task_status
        and not prior_or_src_touched
    )
    return {
        "passed": passed,
        "check_branch_base_enabled": check_branch_base,
        "task_file_count": len(task_files),
        "forbidden_in_task": forbidden_in_task,
        "forbidden_in_branch_or_status": forbidden_in_branch_or_status,
        "outside_task_branch_changes": outside_task_branch,
        "outside_task_working_tree": outside_task_status,
        "prior_or_src_touched": prior_or_src_touched,
    }


def _collect_known_modal_app_ids(ev_dir: Path) -> set[str]:
    """Collect Modal `app_id` values from both single-JSON and JSONL `*.calls.json` files."""
    app_ids: set[str] = set()
    for call_file in sorted(ev_dir.glob("*.calls.json")):
        raw = call_file.read_text(encoding="utf-8").strip()
        if not raw:
            continue
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and "app_id" in obj:
                app_ids.add(str(obj["app_id"]))
            continue
        except json.JSONDecodeError:
            pass
        for line in raw.splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if isinstance(obj, dict) and "app_id" in obj:
                app_ids.add(str(obj["app_id"]))
    return app_ids


def check_markdown_links(worktree_root: Path, task_dir: Path, ev_dir: Path) -> dict[str, Any]:
    """Check 7: resolve relative links, validate Modal app URLs, and reject hardcoded user paths."""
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
        hardcoded_hits = _find_hardcoded_user_paths(text)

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

        ok = (
            rel_count > 0
            and modal_count > 0
            and not broken_rel
            and not unknown_modal
            and not hardcoded_hits
        )
        if not ok:
            all_ok = False
        report[md_path.name] = {
            "passed": ok,
            "relative_links_checked": rel_count,
            "broken_relative_links": broken_rel,
            "modal_app_links_checked": modal_count,
            "unknown_modal_app_links": unknown_modal,
            "hardcoded_user_path_leaks": hardcoded_hits,
        }
    return {"passed": all_ok, "known_modal_app_count": len(known_apps), "files": report}


def check_hashes_manifest(worktree_root: Path, ev_dir: Path) -> dict[str, Any]:
    """Check 8: verify `evidence/hashes.json` matches every other tracked task file byte-for-byte."""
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
    """Execute all 8 independent verification checks and optionally write `verification.json`."""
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
        "3_audit_and_schema_hygiene": check_audit_and_schema_hygiene(ev_dir),
        "4_results_and_verdict_recomputation": check_results_and_verdict_recomputation(ev_dir),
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

    target_out = resolve_verification_out_path(ev_dir, check_hashes=check_hashes, out_path=out_path)
    if target_out is not None:
        target_out.write_text(
            json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    return payload, (0 if overall_passed else 1)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for independent bundle verification."""
    parser = argparse.ArgumentParser(
        description="Independently verify all Mục 4 router evidence, seals, math, ledger, git hygiene, links, and hashes."
    )
    parser.add_argument(
        "--check-hashes",
        action="store_true",
        help="Verify evidence/hashes.json against all tracked task files (never overwrites verification.json unless --out is set).",
    )
    parser.add_argument(
        "--require-local-cache",
        action="store_true",
        help="Fail Check 2 if gitignored .cache/qpaf-router-live-20261210/live/{physics,energy}_predictions.json are absent.",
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
