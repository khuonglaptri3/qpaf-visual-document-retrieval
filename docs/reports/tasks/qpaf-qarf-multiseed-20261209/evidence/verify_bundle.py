"""Independent end-to-end verification suite for Mục 3 multi-seed ablation evidence."""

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
HARD_CAP_USD = 2.50
FLOAT_TOL = 1e-12
TIE_TOL = 1e-12
G3_MAGNITUDE_REF = 0.01

EVIDENCE_DIR = Path(__file__).resolve().parent
TASK_REL = "docs/reports/tasks/qpaf-qarf-multiseed-20261209"
PHASE1_TASK_REL = "docs/reports/tasks/qpaf-controlled-ablation-20261209"
BRANCH_BASE_REF = "2295b34"
LOCAL_SEALED_PREDS_REL = ".cache/qpaf-qarf-multiseed-20261209/confirmation/predictions_sealed.json"

UNITTEST_OK_RE = re.compile(r"(?m)^OK(?:\s*\([^)]*\))?\s*$")
HARDCODED_USER_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[/\\]Users[/\\]|/Users/)[^\s`'\"<>)]+",
    re.IGNORECASE,
)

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
RAW_QRELS_KEYS: frozenset[str] = frozenset({"qrels", "qrels_by_subset"})

FORBIDDEN_PATH_PATTERNS = (
    re.compile(r"\.parquet$", re.IGNORECASE),
    re.compile(r"resolved_pages\.json$", re.IGNORECASE),
    re.compile(r"(?:^|/)ocr_texts[^/]*", re.IGNORECASE),
    re.compile(r"(?:^|/)(?:raw_ocr|raw_markdown)[^/]*", re.IGNORECASE),
    re.compile(r"(?:^|/)qrels[^/]*", re.IGNORECASE),
    re.compile(r"\.(?:pt|pth|ckpt|safetensors)$", re.IGNORECASE),
)

JSON_FILES_TO_CHECK_FINITE: tuple[str, ...] = (
    "budget-ledger.json",
    "confirmation-overlap-audit.json",
    "confirmation-predictions.seal.json",
    "confirmation-queries-manifest.json",
    "confirmation-results.json",
    "diagnostic-vidore-p1-results.json",
    "diagnostic-vidoseek-clean-results.json",
    "frozen-policy.json",
    "stage1-summary.json",
    "training-grid-summary.json",
    "v2-ocr-summary.json",
)

EXPECTED_CONFIRMATION_SUBSETS: dict[str, dict[str, Any]] = {
    "finance_en": {
        "repo_id": "vidore/vidore_v3_finance_en",
        "revision": "7f432c176d82e27546501ad8064a713ac3071809",
        "version": "v3",
        "text_source": "markdown",
        "queries": 309,
        "docs": 6,
        "pages": 2942,
        "clusters": 1,
    },
    "biomedical": {
        "repo_id": "vidore/biomedical_lectures_eng_v2",
        "revision": "e82eb2f3e9f701688e6f3ba41fffad68c5b3b5fa",
        "version": "v2",
        "text_source": "tesseract_m23",
        "queries": 160,
        "docs": 27,
        "pages": 1016,
        "clusters": 27,
    },
    "esg": {
        "repo_id": "vidore/esg_reports_eng_v2",
        "revision": "9c88db1f8b7b5e7a629ed3cbaf1056ee170db9bb",
        "version": "v2",
        "text_source": "tesseract_m23",
        "queries": 57,
        "docs": 30,
        "pages": 1538,
        "clusters": 30,
    },
    "economics": {
        "repo_id": "vidore/economics_reports_eng_v2",
        "revision": "d4fba7cf3d620c42810d961435afcfaaa0678e8d",
        "version": "v2",
        "text_source": "tesseract_m23",
        "queries": 58,
        "docs": 5,
        "pages": 452,
        "clusters": 1,
    },
}
V2_SLUGS: tuple[str, ...] = ("biomedical", "esg", "economics")
SEEDS: tuple[str, ...] = ("20260820", "20260821", "20260822")
MODEL_NAMES: tuple[str, ...] = ("trained_static", "qarf_v1", "qpaf_v1", "qarf_sa", "qpaf_sa")
METRIC_NAMES: tuple[str, ...] = ("ndcg10", "hit1", "hit3", "recall1", "recall20")
CONTRAST_SPECS: tuple[tuple[str, str, str], ...] = (
    ("qpaf_v1 - qarf_v1", "qpaf_v1", "qarf_v1"),
    ("qpaf_sa - qarf_sa", "qpaf_sa", "qarf_sa"),
    ("qpaf_sa - trained_static", "qpaf_sa", "trained_static"),
    ("qpaf_v1 - trained_static", "qpaf_v1", "trained_static"),
)
TRACK_NAMES: tuple[str, ...] = ("tuned", "shared_recipe")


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
    """Detect machine-specific `C:/Users/...`, `C:\\Users\\...`, or `/Users/...` leaks in docs."""
    return HARDCODED_USER_PATH_RE.findall(text)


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
    """Check 1: independently run multiseed, Phase-1 ablation, and baseline external unittests."""
    suites = (
        ("multiseed", [sys.executable, "-m", "unittest", f"{TASK_REL}/evidence/test_multiseed.py", "-v"], 18),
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
    manifest_path = ev_dir / "confirmation-queries-manifest.json"
    audit_path = ev_dir / "confirmation-overlap-audit.json"
    stage1_path = ev_dir / "stage1-summary.json"
    train_grid_path = ev_dir / "training-grid-summary.json"
    seal_path = ev_dir / "confirmation-predictions.seal.json"
    results_path = ev_dir / "confirmation-results.json"

    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    train_grid = json.loads(train_grid_path.read_text(encoding="utf-8"))
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    results = json.loads(results_path.read_text(encoding="utf-8"))

    policy_sha = sha256_file(policy_path)
    manifest_sha = sha256_file(manifest_path)

    expected_inputs_sha = {
        "audit": sha256_file(audit_path),
        "manifest": manifest_sha,
        "stage1_summary": sha256_file(stage1_path),
        "training_summary": sha256_file(train_grid_path),
    }
    inputs_sha_matches = policy.get("inputs_sha256") == expected_inputs_sha

    sealed_dt = datetime.fromisoformat(seal["sealed_utc"])
    opened_dt = datetime.fromisoformat(results["opened_utc"])
    tz_aware = sealed_dt.tzinfo is not None and opened_dt.tzinfo is not None
    sealed_before_opened = tz_aware and (sealed_dt < opened_dt)

    qrels_sha = str(results.get("qrels_sha256", ""))
    qrels_sha_valid = bool(re.fullmatch(r"[0-9a-f]{64}", qrels_sha))

    cache_path = find_ancestor_path(worktree_root, LOCAL_SEALED_PREDS_REL)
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

    checks = {
        "policy_qrels_confirmation_read_false": policy.get("qrels_confirmation_read") is False,
        "policy_qrels_test_read_false": policy.get("qrels_test_read") is False,
        "training_grid_qrels_confirmation_read_false": train_grid.get("qrels_confirmation_read") is False,
        "training_grid_qrels_test_read_false": train_grid.get("qrels_test_read") is False,
        "policy_inputs_sha256_matches": inputs_sha_matches,
        "seal_qrels_read_false": seal.get("qrels_read") is False,
        "seal_policy_sha256_matches": seal.get("policy_sha256") == policy_sha,
        "seal_manifest_sha256_matches": seal.get("manifest_sha256") == manifest_sha,
        "results_policy_sha256_matches": results.get("policy_sha256") == policy_sha,
        "results_predictions_sha256_matches": results.get("predictions_sha256") == seal.get("predictions_sha256"),
        "results_seal_exact_match": results.get("seal") == seal,
        "results_sealed_utc_matches": results.get("sealed_utc") == seal.get("sealed_utc"),
        "sealed_before_opened": sealed_before_opened,
        "qrels_sha256_valid_hex64": qrels_sha_valid,
        "local_cache_ok": cache_ok,
    }
    passed = all(checks.values())
    return {
        "passed": passed,
        "require_local_cache": require_local_cache,
        "policy_sha256": policy_sha,
        "manifest_sha256": manifest_sha,
        "predictions_sha256": seal.get("predictions_sha256"),
        "qrels_sha256": qrels_sha,
        "sealed_utc": seal.get("sealed_utc"),
        "opened_utc": results.get("opened_utc"),
        "cache_file_found": cache_exists,
        "cache_checked": cache_checked,
        "cache_sha256_matches": cache_sha_matches,
        "cache_size_matches": cache_size_matches,
        "invariants": checks,
    }


def check_audit_and_schema_hygiene(ev_dir: Path) -> dict[str, Any]:
    """Check 3: scan all JSONs for forbidden schema fields, verify HF pins, exclusions, and N_d."""
    forbidden_hits: dict[str, list[str]] = {}
    for fname in JSON_FILES_TO_CHECK_FINITE:
        data = json.loads((ev_dir / fname).read_text(encoding="utf-8"))
        hits = _find_forbidden_keys(data, forbidden=FORBIDDEN_FIELDS)
        if hits:
            forbidden_hits[fname] = hits

    policy = json.loads((ev_dir / "frozen-policy.json").read_text(encoding="utf-8"))
    seal = json.loads((ev_dir / "confirmation-predictions.seal.json").read_text(encoding="utf-8"))
    raw_qrels_hits: dict[str, list[str]] = {}
    for fname, obj in (("frozen-policy.json", policy), ("confirmation-predictions.seal.json", seal)):
        hits = _find_forbidden_keys(obj, forbidden=RAW_QRELS_KEYS)
        if hits:
            raw_qrels_hits[fname] = hits

    audit = json.loads((ev_dir / "confirmation-overlap-audit.json").read_text(encoding="utf-8"))
    manifest = json.loads((ev_dir / "confirmation-queries-manifest.json").read_text(encoding="utf-8"))
    v2_ocr = json.loads((ev_dir / "v2-ocr-summary.json").read_text(encoding="utf-8"))
    stage1 = json.loads((ev_dir / "stage1-summary.json").read_text(encoding="utf-8"))
    results = json.loads((ev_dir / "confirmation-results.json").read_text(encoding="utf-8"))

    flags_ok = (
        audit.get("qrels_read") is False
        and manifest.get("qrels_read") is False
        and v2_ocr.get("qrels_read") is False
        and v2_ocr.get("preserve_all_visual_pages") is True
        and stage1.get("qrels_read") is False
        and stage1.get("qwen_enabled") is False
        and stage1.get("router_enabled") is False
    )

    pinned_ok = True
    manifest_schema_ok = True
    namespaced_ids: list[str] = []
    allowed_manifest_q_keys = {"query_id", "query", "language", "namespaced_query_id"}

    for slug, exp in EXPECTED_CONFIRMATION_SUBSETS.items():
        a_spec = audit.get("confirmation_specs", {}).get(slug, {})
        m_sub = manifest.get("subsets", {}).get(slug, {})
        s1_sub = stage1.get("subsets", {}).get(slug, {})
        s1_man = s1_sub.get("manifest", {})
        a_counts = audit.get("summary_counts", {}).get("per_subset", {}).get(slug, {})

        sub_pin_ok = (
            a_spec.get("repo_id") == exp["repo_id"]
            and a_spec.get("revision") == exp["revision"]
            and a_spec.get("version") == exp["version"]
            and a_spec.get("text_source") == exp["text_source"]
            and m_sub.get("repo_id") == exp["repo_id"]
            and m_sub.get("revision") == exp["revision"]
            and m_sub.get("version") == exp["version"]
            and m_sub.get("text_source") == exp["text_source"]
            and s1_man.get("domain") == exp["repo_id"]
            and s1_man.get("revision") == exp["revision"]
            and s1_man.get("version") == exp["version"]
        )
        counts_ok = (
            a_counts.get("locked_query_count") == exp["queries"]
            and a_counts.get("locked_doc_count") == exp["docs"]
            and a_counts.get("locked_page_count") == exp["pages"]
            and m_sub.get("locked_query_count") == exp["queries"]
            and m_sub.get("locked_doc_count") == exp["docs"]
            and m_sub.get("locked_page_count") == exp["pages"]
            and len(m_sub.get("queries", [])) == exp["queries"]
            and s1_sub.get("query_count") == exp["queries"]
            and s1_sub.get("doc_count") == exp["docs"]
            and s1_sub.get("page_count") == exp["pages"]
            and policy.get("subset_locked_counts", {}).get(slug) == exp["queries"]
            and seal.get("subset_locked_counts", {}).get(slug) == exp["queries"]
            and results.get("locked_queries_by_subset", {}).get(slug) == exp["queries"]
        )
        if not (sub_pin_ok and counts_ok):
            pinned_ok = False

        if slug in V2_SLUGS:
            ocr_sub = v2_ocr.get("subsets", {}).get(slug, {})
            ocr_ok = (
                ocr_sub.get("domain") == exp["repo_id"]
                and ocr_sub.get("revision") == exp["revision"]
                and ocr_sub.get("doc_count") == exp["docs"]
                and ocr_sub.get("page_count") == exp["pages"]
                and ocr_sub.get("preserved_pages") == exp["pages"]
                and ocr_sub.get("qrels_read") is False
            )
            if not ocr_ok:
                pinned_ok = False

        for q_row in m_sub.get("queries", []):
            if (
                not isinstance(q_row, dict)
                or not set(q_row.keys()).issubset(allowed_manifest_q_keys)
                or q_row.get("language") != "english"
                or q_row.get("namespaced_query_id") != f"{slug}::{q_row.get('query_id')}"
            ):
                manifest_schema_ok = False
            namespaced_ids.append(str(q_row.get("namespaced_query_id")))

    unique_namespaced_ok = len(namespaced_ids) == 584 and len(set(namespaced_ids)) == 584
    audit_scope = audit.get("audit_scope", {})
    audit_scope_ok = (
        audit_scope.get("vidoseek", {}).get("available") is True
        and audit_scope.get("vidoseek", {}).get("image_sha256_checked") is True
        and audit_scope.get("phase1_vidore", {}).get("available") is True
        and audit_scope.get("live_cs", {}).get("available") is True
        and audit.get("summary_counts", {}).get("prior_collision_count") == 0
        and audit.get("summary_counts", {}).get("pairwise_collision_count") == 0
        and audit.get("summary_counts", {}).get("total_excluded_docs") == 0
        and audit.get("summary_counts", {}).get("total_excluded_queries") == 0
    )

    passed = (
        not forbidden_hits
        and not raw_qrels_hits
        and flags_ok
        and pinned_ok
        and manifest_schema_ok
        and unique_namespaced_ok
        and audit_scope_ok
    )
    return {
        "passed": passed,
        "forbidden_field_hits": forbidden_hits,
        "raw_qrels_key_hits": raw_qrels_hits,
        "label_free_flags_ok": flags_ok,
        "pinned_revs_and_counts_ok": pinned_ok,
        "manifest_allow_list_schema_ok": manifest_schema_ok,
        "unique_namespaced_query_count": len(set(namespaced_ids)),
        "audit_scope_and_zero_collisions_ok": audit_scope_ok,
    }


def _recompute_contrast_pass_local(
    pooled_summary: dict[str, Any],
    per_seed_means_pooled: dict[str, float],
    *,
    v2_pooled_summary: dict[str, Any] | None,
    v2_per_seed_means: dict[str, float] | None,
    finance_k: int,
    ci_key: str,
) -> dict[str, Any]:
    """Independently recompute §5.2.3 & §5.3.1 PASS decision from CI and per-seed means."""
    pooled_mean = float(pooled_summary["mean"])
    ci_low = float(pooled_summary[ci_key][0])
    all_seeds_pos = all(float(per_seed_means_pooled[s]) > 0.0 for s in SEEDS)
    pass_base_pooled = (ci_low > 0.0) and all_seeds_pos
    meets_g3 = pooled_mean >= G3_MAGNITUDE_REF

    pass_base_v2: bool | None = None
    if v2_pooled_summary is not None and v2_per_seed_means is not None:
        v2_low = float(v2_pooled_summary[ci_key][0])
        v2_all_pos = all(float(v2_per_seed_means[s]) > 0.0 for s in SEEDS)
        pass_base_v2 = (v2_low > 0.0) and v2_all_pos

    if finance_k == 1:
        assert pass_base_v2 is not None
        if pass_base_pooled and pass_base_v2:
            passed, status = True, "PASS"
        elif pass_base_pooled and not pass_base_v2:
            passed, status = False, "CONDITIONAL_ON_SINGLE_FINANCE_CLUSTER"
        else:
            passed, status = False, "NOT_CONFIRMED"
    else:
        passed = pass_base_pooled
        status = "PASS" if passed else "NOT_CONFIRMED"

    return {
        "passed": passed,
        "status": status,
        "pass_base_pooled": pass_base_pooled,
        "pass_base_v2": pass_base_v2,
        "meets_g3_0p01_ref": meets_g3,
    }


def _select_best_grid_config_local(
    grid_rows: list[dict[str, Any]],
    *,
    tie_tol: float = TIE_TOL,
) -> tuple[float, float]:
    """Independently apply §4.2 deterministic tie-break rule on `val_clean_grid`."""
    best_score = max(float(r["mean_val_ndcg10"]) for r in grid_rows)
    tied = [
        (float(r["lr"]), float(r["weight_decay"]))
        for r in grid_rows
        if abs(best_score - float(r["mean_val_ndcg10"])) <= tie_tol
    ]
    tied.sort(key=lambda cfg: (0 if cfg == (0.01, 0.0) else 1, cfg[0], cfg[1]))
    return tied[0]


def _recompute_ndcg10_bootstrap_ci_diff(
    per_sub: dict[str, Any],
    nd_contrast: dict[str, Any],
    left_m: str,
    right_m: str,
    subsets_order: tuple[str, ...],
    locked_n: dict[str, int],
    clusters_by_subset: dict[str, list[list[str]]],
    bootstrap_fn: Any,
) -> float:
    """Recompute ndcg10 ci95/ci975 via stratified cluster bootstrap and return max abs diff."""
    deltas_by_sub = {
        s: {
            qid: float(per_sub[s]["seed_averaged_per_query"][left_m][qid]["ndcg10"])
            - float(per_sub[s]["seed_averaged_per_query"][right_m][qid]["ndcg10"])
            for qid in per_sub[s]["seed_averaged_per_query"][left_m]
        }
        for s in subsets_order
    }
    boot_all = bootstrap_fn(
        deltas_by_sub,
        clusters_by_subset,
        locked_n,
        draws=10_000,
        seed=20261209,
    )
    boot_v2 = bootstrap_fn(
        {s: deltas_by_sub[s] for s in V2_SLUGS},
        {s: clusters_by_subset[s] for s in V2_SLUGS},
        {s: locked_n[s] for s in V2_SLUGS},
        draws=10_000,
        seed=20261209,
    )
    max_diff = 0.0
    for scope_key, recomp_summary in (
        ("pooled", boot_all["pooled"]),
        ("macro_equal", boot_all["macro_equal"]),
        ("v2_pooled", boot_v2["pooled"]),
    ):
        stored_summary = nd_contrast[scope_key]
        ci_keys = (
            ("ci95", "ci975")
            if ("ci975" in stored_summary or scope_key in ("pooled", "v2_pooled"))
            else ("ci95",)
        )
        for ci_key in ci_keys:
            recomp_ci = recomp_summary[ci_key]
            stored_ci = stored_summary[ci_key]
            if len(recomp_ci) != 2 or len(stored_ci) != 2:
                raise ValueError(f"Expected 2-bound interval for {scope_key}.{ci_key}")
            max_diff = max(
                max_diff,
                abs(float(recomp_ci[0]) - float(stored_ci[0])),
                abs(float(recomp_ci[1]) - float(stored_ci[1])),
            )
    return max_diff


def check_results_and_verdict_recomputation(ev_dir: Path) -> dict[str, Any]:
    """Check 4: finite check, independent weights/deltas/CI/WTL/verdict recomputation, ensemble & diagnostics."""
    if str(EVIDENCE_DIR) not in sys.path:
        sys.path.insert(0, str(EVIDENCE_DIR))
    from multiseed_math import stratified_cluster_bootstrap

    nonfinite: dict[str, list[str]] = {}
    for fname in JSON_FILES_TO_CHECK_FINITE:
        data = json.loads((ev_dir / fname).read_text(encoding="utf-8"))
        bad = _assert_all_finite(data, fname)
        if bad:
            nonfinite[fname] = bad

    cr = json.loads((ev_dir / "confirmation-results.json").read_text(encoding="utf-8"))
    d_vs = json.loads((ev_dir / "diagnostic-vidoseek-clean-results.json").read_text(encoding="utf-8"))
    d_p1 = json.loads((ev_dir / "diagnostic-vidore-p1-results.json").read_text(encoding="utf-8"))
    tg = json.loads((ev_dir / "training-grid-summary.json").read_text(encoding="utf-8"))
    policy = json.loads((ev_dir / "frozen-policy.json").read_text(encoding="utf-8"))

    subsets_order = ("finance_en", "biomedical", "esg", "economics")
    locked_n = {s: EXPECTED_CONFIRMATION_SUBSETS[s]["queries"] for s in subsets_order}
    total_n = sum(locked_n.values())
    v2_n = sum(locked_n[s] for s in V2_SLUGS)
    w_pooled = {s: locked_n[s] / total_n for s in subsets_order}
    w_v2 = {s: locked_n[s] / v2_n for s in V2_SLUGS}
    w_macro = {s: 0.25 for s in subsets_order}

    max_means_diff = 0.0
    max_contrast_diff = 0.0
    max_bootstrap_ci_diff = 0.0
    max_ens_diff = 0.0
    wtl_exact_ok = True
    k1_guard_ok = True
    verdict_match_ok = True
    ensemble_isolated_ok = True

    cluster_counts = cr.get("cluster_counts_by_subset", {})
    clusters_ok = (
        cr.get("total_locked_queries") == 584
        and cr.get("bootstrap_draws") == 10_000
        and cr.get("bootstrap_seed") == 20261209
        and cluster_counts == {s: EXPECTED_CONFIRMATION_SUBSETS[s]["clusters"] for s in subsets_order}
        and cr.get("finance_en_clusters") == 1
        and cr.get("pooled_ci_conditional_on_single_finance_cluster") is True
        and cr.get("queries_affected_by_doc_exclusion_count") == 0
        and cr.get("queries_without_positive_count") == 0
    )

    recomputed_verdict_tracks: dict[str, dict[str, Any]] = {}
    for track in TRACK_NAMES:
        t_data = cr["tracks"][track]
        per_sub = t_data["per_subset"]
        clusters_by_subset = {s: per_sub[s]["clusters"]["clusters"] for s in subsets_order}

        # 1. Verify per-subset seed averages from per-query & per-seed, then pooled/macro4/v2 means.
        for s in subsets_order:
            sub = per_sub[s]
            qids = list(sub["seed_averaged_per_query"][MODEL_NAMES[0]].keys())
            if len(qids) != locked_n[s]:
                clusters_ok = False
            for m in MODEL_NAMES:
                for metric in METRIC_NAMES:
                    for sd in SEEDS:
                        from_sd_pq = sum(
                            sub["per_seed_per_query"][m][sd][q][metric] for q in qids
                        ) / len(qids)
                        stored_sd = sub["per_seed_means"][m][sd][metric]
                        max_means_diff = max(max_means_diff, abs(from_sd_pq - stored_sd))
                    from_pq = sum(sub["seed_averaged_per_query"][m][q][metric] for q in qids) / len(qids)
                    from_3s = sum(sub["per_seed_means"][m][sd][metric] for sd in SEEDS) / 3.0
                    stored = sub["seed_averaged_means"][m][metric]
                    max_means_diff = max(max_means_diff, abs(from_pq - stored), abs(from_3s - stored))

        for m in MODEL_NAMES:
            for metric in METRIC_NAMES:
                exp_pooled = sum(w_pooled[s] * per_sub[s]["seed_averaged_means"][m][metric] for s in subsets_order)
                exp_macro = sum(w_macro[s] * per_sub[s]["seed_averaged_means"][m][metric] for s in subsets_order)
                exp_v2 = sum(w_v2[s] * per_sub[s]["seed_averaged_means"][m][metric] for s in V2_SLUGS)
                exp_v3 = per_sub["finance_en"]["seed_averaged_means"][m][metric]
                max_means_diff = max(
                    max_means_diff,
                    abs(exp_pooled - t_data["pooled_means"][m][metric]),
                    abs(exp_macro - t_data["macro_equal_means"][m][metric]),
                    abs(exp_v2 - t_data["v2_pooled_means"][m][metric]),
                    abs(exp_v3 - t_data["v3_only_means"][m][metric]),
                )

        # 2. Verify contrasts, W/T/L, finance_en/economics variance=0, and PASS decisions.
        track_eval_recomp: dict[str, Any] = {}
        track_bonf_recomp: dict[str, Any] = {}
        for c_label, left_m, right_m in CONTRAST_SPECS:
            c_obj = t_data["contrasts"][c_label]
            for metric in METRIC_NAMES:
                m_obj = c_obj[metric]
                for s in subsets_order:
                    exp_sub_delta = (
                        per_sub[s]["seed_averaged_means"][left_m][metric]
                        - per_sub[s]["seed_averaged_means"][right_m][metric]
                    )
                    max_contrast_diff = max(
                        max_contrast_diff, abs(exp_sub_delta - m_obj["by_subset"][s]["mean"])
                    )
                exp_p_delta = sum(w_pooled[s] * m_obj["by_subset"][s]["mean"] for s in subsets_order)
                exp_m_delta = sum(w_macro[s] * m_obj["by_subset"][s]["mean"] for s in subsets_order)
                exp_v2_delta = sum(w_v2[s] * m_obj["by_subset"][s]["mean"] for s in V2_SLUGS)
                max_contrast_diff = max(
                    max_contrast_diff,
                    abs(exp_p_delta - m_obj["pooled"]["mean"]),
                    abs(exp_m_delta - m_obj["macro_equal"]["mean"]),
                    abs(exp_v2_delta - m_obj["v2_pooled"]["mean"]),
                )

                if m_obj["pooled"].get("finance_en_variance_contribution") != 0.0:
                    k1_guard_ok = False
                if m_obj["pooled"].get("variance_contributions", {}).get("economics") != 0.0:
                    k1_guard_ok = False
                if m_obj.get("pooled_ci_conditional_on_single_finance_cluster") is not True:
                    k1_guard_ok = False

                # Independent W/T/L recomputation from per-query seed-averaged scores.
                win_all = tie_all = loss_all = 0
                win_v2 = tie_v2 = loss_v2 = 0
                for s in subsets_order:
                    pq_l = per_sub[s]["seed_averaged_per_query"][left_m]
                    pq_r = per_sub[s]["seed_averaged_per_query"][right_m]
                    w_s = t_s = l_s = 0
                    for qid in pq_l:
                        d = pq_l[qid][metric] - pq_r[qid][metric]
                        if d > TIE_TOL:
                            w_s += 1
                        elif d < -TIE_TOL:
                            l_s += 1
                        else:
                            t_s += 1
                    if m_obj["wtl_by_subset"][s] != {"win": w_s, "tie": t_s, "loss": l_s}:
                        wtl_exact_ok = False
                    win_all += w_s
                    tie_all += t_s
                    loss_all += l_s
                    if s in V2_SLUGS:
                        win_v2 += w_s
                        tie_v2 += t_s
                        loss_v2 += l_s
                if m_obj["wtl_pooled"] != {"win": win_all, "tie": tie_all, "loss": loss_all}:
                    wtl_exact_ok = False
                if m_obj["wtl_v2_pooled"] != {"win": win_v2, "tie": tie_v2, "loss": loss_v2}:
                    wtl_exact_ok = False

            nd = c_obj["ndcg10"]
            max_bootstrap_ci_diff = max(
                max_bootstrap_ci_diff,
                _recompute_ndcg10_bootstrap_ci_diff(
                    per_sub,
                    nd,
                    left_m,
                    right_m,
                    subsets_order,
                    locked_n,
                    clusters_by_subset,
                    stratified_cluster_bootstrap,
                ),
            )
            seed_pooled = {
                sd: (
                    t_data["pooled_per_seed_means"][left_m][sd]["ndcg10"]
                    - t_data["pooled_per_seed_means"][right_m][sd]["ndcg10"]
                )
                for sd in SEEDS
            }
            seed_v2 = {
                sd: (
                    t_data["v2_pooled_per_seed_means"][left_m][sd]["ndcg10"]
                    - t_data["v2_pooled_per_seed_means"][right_m][sd]["ndcg10"]
                )
                for sd in SEEDS
            }
            recomp95 = _recompute_contrast_pass_local(
                nd["pooled"],
                seed_pooled,
                v2_pooled_summary=nd["v2_pooled"],
                v2_per_seed_means=seed_v2,
                finance_k=1,
                ci_key="ci95",
            )
            stored95 = t_data["contrast_evaluations"][c_label]
            if (
                recomp95["passed"] != stored95["passed"]
                or recomp95["status"] != stored95["status"]
                or recomp95["pass_base_pooled"] != stored95["pass_base_pooled"]
                or recomp95["pass_base_v2"] != stored95["v2_replication"]["pass_base_v2_pooled"]
                or recomp95["meets_g3_0p01_ref"] != stored95["meets_g3_0p01_ref"]
            ):
                verdict_match_ok = False
            track_eval_recomp[c_label] = recomp95

            if right_m == "trained_static":
                recomp975 = _recompute_contrast_pass_local(
                    nd["pooled"],
                    seed_pooled,
                    v2_pooled_summary=nd["v2_pooled"],
                    v2_per_seed_means=seed_v2,
                    finance_k=1,
                    ci_key="ci975",
                )
                stored975 = t_data["bonferroni_static_evaluations"][c_label]
                if (
                    recomp975["passed"] != stored975["passed"]
                    or recomp975["status"] != stored975["status"]
                ):
                    verdict_match_ok = False
                track_bonf_recomp[c_label] = recomp975

        recomputed_verdict_tracks[track] = {
            "contrasts": track_eval_recomp,
            "bonferroni": track_bonf_recomp,
        }

        # 3. Verify ensemble_score_averaged is separated and distinct from primary seed_averaged.
        ens_t = cr["ensemble_score_averaged"][track]
        for m in MODEL_NAMES:
            for metric in METRIC_NAMES:
                exp_e_p = sum(w_pooled[s] * ens_t["per_subset"][s]["means"][m][metric] for s in subsets_order)
                exp_e_m = sum(w_macro[s] * ens_t["per_subset"][s]["means"][m][metric] for s in subsets_order)
                exp_e_v2 = sum(w_v2[s] * ens_t["per_subset"][s]["means"][m][metric] for s in V2_SLUGS)
                max_ens_diff = max(
                    max_ens_diff,
                    abs(exp_e_p - ens_t["pooled_means"][m][metric]),
                    abs(exp_e_m - ens_t["macro_equal_means"][m][metric]),
                    abs(exp_e_v2 - ens_t["v2_pooled_means"][m][metric]),
                )
        if abs(ens_t["pooled_means"]["qarf_v1"]["ndcg10"] - t_data["pooled_means"]["qarf_v1"]["ndcg10"]) <= 1e-6:
            ensemble_isolated_ok = False

    # 4. Recompute top-level Axis 1, Axis 2, Bonferroni, and Reconciliation.
    v_stored = cr["verdict"]
    for track in TRACK_NAMES:
        c_t = recomputed_verdict_tracks[track]["contrasts"]
        b_t = recomputed_verdict_tracks[track]["bonferroni"]
        a1 = v_stored["axis1"][track]
        a2 = v_stored["axis2"][track]
        bonf = v_stored["bonferroni_static_secondary"][track]

        v1_p, sa_p = c_t["qpaf_v1 - qarf_v1"]["passed"], c_t["qpaf_sa - qarf_sa"]["passed"]
        exp_a1 = (
            "BOTH_V1_AND_SA" if (v1_p and sa_p)
            else ("V1_ONLY" if v1_p else ("SA_ONLY" if sa_p else "NEITHER"))
        )
        exp_a2 = (
            "DEPLOYABLE_SA_STAGE1_CONFIRMED"
            if c_t["qpaf_sa - trained_static"]["passed"]
            else "DEPLOYABLE_STAGE1_OPEN"
        )
        exp_bonf_dual = (
            "BOTH_V1_AND_SA"
            if (b_t["qpaf_v1 - trained_static"]["passed"] and b_t["qpaf_sa - trained_static"]["passed"])
            else ("V1_ONLY" if b_t["qpaf_v1 - trained_static"]["passed"]
                  else ("SA_ONLY" if b_t["qpaf_sa - trained_static"]["passed"] else "NEITHER"))
        )
        if (
            a1["classification"] != exp_a1
            or a2["classification"] != exp_a2
            or bonf["dual_classification"] != exp_bonf_dual
        ):
            verdict_match_ok = False

    if (
        v_stored["axis1"]["reconciliation"]["token"] != "CONCORDANT"
        or v_stored["axis1"]["reconciliation"]["tuned_classification"] != "NEITHER"
        or v_stored["axis1"]["reconciliation"]["shared_recipe_classification"] != "NEITHER"
        or v_stored["axis2"]["reconciliation"]["token"] != "CONCORDANT"
        or v_stored["axis2"]["reconciliation"]["tuned_classification"] != "DEPLOYABLE_STAGE1_OPEN"
        or v_stored["axis2"]["reconciliation"]["shared_recipe_classification"] != "DEPLOYABLE_STAGE1_OPEN"
        or v_stored["axis2"]["scope"] != "stage1_ndcg10_qwen_off"
    ):
        verdict_match_ok = False

    # 5. Verify diagnostic JSON counts/verdicts and training grid selection.
    diagnostics_ok = (
        d_vs.get("diagnostic_only") is True
        and d_vs.get("graded") is False
        and d_vs.get("total_queries") == 228
        and d_vs.get("cluster_counts_by_subset") == {"vidoseek_test_clean": 58}
        and d_vs["verdict"]["axis1"]["reconciliation"]["token"] == "CONCORDANT"
        and d_vs["verdict"]["axis1"]["tuned"]["classification"] == "V1_ONLY"
        and d_vs["verdict"]["axis2"]["tuned"]["classification"] == "DEPLOYABLE_STAGE1_OPEN"
        and d_p1.get("diagnostic_only") is True
        and d_p1.get("graded") is True
        and d_p1.get("total_queries") == 965
        and d_p1.get("cluster_counts_by_subset") == {"hr": 6, "industrial": 7, "pharmaceuticals": 23}
        and d_p1["verdict"]["axis1"]["reconciliation"]["token"] == "CONCORDANT"
        and d_p1["verdict"]["axis1"]["tuned"]["classification"] == "NEITHER"
        and d_p1["verdict"]["axis2"]["tuned"]["classification"] == "DEPLOYABLE_STAGE1_OPEN"
    )

    grid_ok = (
        len(tg.get("runs", [])) == 72
        and tg.get("trained_static", {}).get("anchor") == [0.0, 0.1, 0.9]
        and policy.get("trained_static", {}).get("anchor") == [0.0, 0.1, 0.9]
    )
    for gate in ("qarf_v1", "qpaf_v1", "qarf_sa", "qpaf_sa"):
        exp_cfg = _select_best_grid_config_local(tg["val_clean_grid"][gate])
        pol_tuned = policy["locked_tracks"]["tuned"][gate]
        pol_shared = policy["locked_tracks"]["shared_recipe"][gate]
        if (float(pol_tuned["lr"]), float(pol_tuned["weight_decay"])) != exp_cfg:
            grid_ok = False
        if (float(pol_shared["lr"]), float(pol_shared["weight_decay"])) != (0.01, 0.0):
            grid_ok = False

    passed = (
        not nonfinite
        and clusters_ok
        and max_means_diff <= FLOAT_TOL
        and max_contrast_diff <= FLOAT_TOL
        and max_bootstrap_ci_diff <= FLOAT_TOL
        and max_ens_diff <= FLOAT_TOL
        and wtl_exact_ok
        and k1_guard_ok
        and verdict_match_ok
        and ensemble_isolated_ok
        and diagnostics_ok
        and grid_ok
    )
    return {
        "passed": passed,
        "nonfinite_values": nonfinite,
        "clusters_and_counts_ok": clusters_ok,
        "max_means_recompute_diff": max_means_diff,
        "max_contrast_recompute_diff": max_contrast_diff,
        "max_bootstrap_ci_recompute_diff": max_bootstrap_ci_diff,
        "max_ensemble_recompute_diff": max_ens_diff,
        "wtl_exact_ok": wtl_exact_ok,
        "k_finance_1_guard_ok": k1_guard_ok,
        "verdict_recomputation_ok": verdict_match_ok,
        "ensemble_isolated_from_primary_ok": ensemble_isolated_ok,
        "diagnostics_ok": diagnostics_ok,
        "training_grid_and_tiebreak_ok": grid_ok,
        "confirmed_verdict_summary": {
            "axis1": v_stored["axis1"]["reconciliation"]["standard_statement_vi"],
            "axis2": v_stored["axis2"]["reconciliation"]["standard_statement_vi"],
            "bonferroni_tuned": v_stored["bonferroni_static_secondary"]["tuned"]["dual_classification"],
            "bonferroni_shared_recipe": v_stored["bonferroni_static_secondary"]["shared_recipe"]["dual_classification"],
        },
    }


def check_budget_ledger(ev_dir: Path) -> dict[str, Any]:
    """Check 5: recompute GPU-seconds * $0.000206 <= $2.50 and verify OCR=0 GPU + Stage-1 match."""
    ledger = json.loads((ev_dir / "budget-ledger.json").read_text(encoding="utf-8"))
    stage1 = json.loads((ev_dir / "stage1-summary.json").read_text(encoding="utf-8"))
    v2_ocr = json.loads((ev_dir / "v2-ocr-summary.json").read_text(encoding="utf-8"))

    entry_diff_max = 0.0
    rate_ok = True
    gpu_sum = 0.0
    usd_sum = 0.0
    by_step: dict[str, dict[str, Any]] = {}

    for item in ledger["entries"]:
        rate = float(item["rate_usd_per_s"])
        gpu_s = float(item["gpu_seconds"])
        cost = float(item["cost_usd"])
        if abs(rate - RATE_USD_PER_S) > FLOAT_TOL:
            rate_ok = False
        recomputed = gpu_s * rate
        entry_diff_max = max(entry_diff_max, abs(cost - recomputed))
        gpu_sum += gpu_s
        usd_sum += recomputed
        by_step[item["step_id"]] = {
            "gpu_seconds": gpu_s,
            "cost_usd": recomputed,
            "app_id": item["metadata"]["app_id"],
        }

    cap = float(ledger["cap_usd"])
    total_gpu_diff = abs(gpu_sum - float(ledger["total_gpu_seconds"]))
    total_usd_diff = abs(usd_sum - float(ledger["total_usd"]))
    rem_diff = abs((cap - usd_sum) - float(ledger["remaining_usd"]))

    s1_gpu = sum(by_step[f"stage1:{slug}"]["gpu_seconds"] for slug in EXPECTED_CONFIRMATION_SUBSETS)
    s1_usd = sum(by_step[f"stage1:{slug}"]["cost_usd"] for slug in EXPECTED_CONFIRMATION_SUBSETS)
    s1_per_sub_ok = all(
        abs(by_step[f"stage1:{slug}"]["gpu_seconds"] - float(stage1["subsets"][slug]["total_gpu_seconds"])) <= 1e-9
        and abs(by_step[f"stage1:{slug}"]["cost_usd"] - float(stage1["subsets"][slug]["estimated_cost_usd"])) <= 1e-12
        for slug in EXPECTED_CONFIRMATION_SUBSETS
    )
    s1_ok = (
        s1_per_sub_ok
        and abs(s1_gpu - float(stage1["totals"]["gpu_seconds"])) <= 1e-9
        and abs(s1_usd - float(stage1["totals"]["estimated_cost_usd"])) <= 1e-12
    )
    ocr_zero_gpu_ok = (
        float(v2_ocr.get("gpu_seconds", -1.0)) == 0.0
        and float(v2_ocr.get("estimated_cost_usd", -1.0)) == 0.0
    )

    passed = (
        rate_ok
        and entry_diff_max <= 1e-12
        and total_gpu_diff <= 1e-9
        and total_usd_diff <= 1e-12
        and rem_diff <= 1e-12
        and abs(cap - HARD_CAP_USD) <= 1e-12
        and usd_sum <= HARD_CAP_USD
        and s1_ok
        and ocr_zero_gpu_ok
    )
    return {
        "passed": passed,
        "entry_count": len(ledger["entries"]),
        "recomputed_gpu_seconds": gpu_sum,
        "recomputed_total_usd": usd_sum,
        "cap_usd": cap,
        "remaining_usd": cap - usd_sum,
        "within_cap": usd_sum <= HARD_CAP_USD,
        "stage1_summary_matches_ledger": s1_ok,
        "v2_ocr_zero_gpu": ocr_zero_gpu_ok,
        "max_recompute_diff": max(entry_diff_max, total_gpu_diff, total_usd_diff, rem_diff),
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
    """Check 6: confirm zero forbidden files, zero edits outside task dir (incl. Phase-1 & src)."""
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
    phase1_or_src_touched = sorted(
        p
        for p in (*outside_task_status, *outside_task_branch)
        if p.startswith(f"{PHASE1_TASK_REL}/") or p.startswith("src/")
    )

    passed = (
        not forbidden_in_task
        and not forbidden_in_branch_or_status
        and not outside_task_branch
        and not outside_task_status
        and not phase1_or_src_touched
    )
    return {
        "passed": passed,
        "check_branch_base_enabled": check_branch_base,
        "task_file_count": len(task_files),
        "forbidden_in_task": forbidden_in_task,
        "forbidden_in_branch_or_status": forbidden_in_branch_or_status,
        "outside_task_branch_changes": outside_task_branch,
        "outside_task_working_tree": outside_task_status,
        "phase1_or_src_touched": phase1_or_src_touched,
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
        description="Independently verify all Mục 3 multi-seed evidence, seals, math, git hygiene, links, and hashes."
    )
    parser.add_argument(
        "--check-hashes",
        action="store_true",
        help="Verify evidence/hashes.json against all tracked task files (never overwrites verification.json unless --out is set).",
    )
    parser.add_argument(
        "--require-local-cache",
        action="store_true",
        help="Fail Check 2 if gitignored .cache/qpaf-qarf-multiseed-20261209/confirmation/predictions_sealed.json is absent.",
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
