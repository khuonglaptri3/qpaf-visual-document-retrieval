"""TDD test suite for Mục 4 Qwen router verification and 8-arm live EN->FR benchmark."""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

EVIDENCE_DIR = Path(__file__).resolve().parent
if str(EVIDENCE_DIR) not in sys.path:
    sys.path.insert(0, str(EVIDENCE_DIR))

from audit_live_sets import (  # noqa: E402
    ALLOWED_HF_SUBDIRS,
    FORBIDDEN_FIELDS,
    LIVE_SPECS,
    assert_label_free_hf_path,
    build_hf_resolve_url,
    build_hf_tree_url,
    compute_allowed_page_ids_sha256,
    load_prior_references,
    namespace_id,
    normalize_doc_stem,
    normalize_query_text,
    run_overlap_audit,
    sanitize_corpus_rows,
    sanitize_query_rows,
    token_jaccard,
)
from router_math import (  # noqa: E402
    ARMS,
    build_connected_doc_clusters,
    build_williams_8x8_schedule,
    compute_aurc_vs_random,
    compute_help_harm_summary,
    compute_stage1_gap,
    enumerate_feasible_thresholds,
    evaluate_router_verdicts,
    exact_random_expectation,
    fit_lodo_ridge_utility_diagnostic,
    ordered_positions,
    paired_router_vs_random_bootstrap,
    score_full_pool,
    select_tau_25pct,
    select_tau_tol,
    stratified_cluster_bootstrap,
    stratified_random_curve_by_domain,
    top_k_pages,
    verify_williams_balance,
)
from router_engine import (  # noqa: E402
    _evaluate_offline_split,
    open_live_results,
    parse_qrels_allow_list,
    seal_live_predictions,
    verify_committed_seal_before_qrels,
    verify_pre_seal_live_vs_replay,
)

USER_HOME_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[/\\]Users[/\\]|/Users/|/home/)",
    re.IGNORECASE,
)


def _assert_no_forbidden_keys(obj: Any) -> None:
    """Recursively fail if any dict inside `obj` contains a key from `FORBIDDEN_FIELDS`."""
    if isinstance(obj, dict):
        overlap = set(obj.keys()) & FORBIDDEN_FIELDS
        if overlap:
            raise AssertionError(f"Found forbidden keys in payload: {sorted(overlap)}")
        for value in obj.values():
            _assert_no_forbidden_keys(value)
    elif isinstance(obj, list):
        for item in obj:
            _assert_no_forbidden_keys(item)


def _collect_strings(obj: Any) -> list[str]:
    """Recursively collect all string values from nested dicts/lists."""
    out: list[str] = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for value in obj.values():
            out.extend(_collect_strings(value))
    elif isinstance(obj, list):
        for item in obj:
            out.extend(_collect_strings(item))
    return out


class TestAuditLiveSets(unittest.TestCase):
    """Task 1: Label-free EN-FR allow-list sanitization and 3-layer overlap auditing."""

    def test_allow_list_strips_all_v3_answer_and_generation_fields(self) -> None:
        self.assertEqual(set(LIVE_SPECS.keys()), {"physics", "energy"})
        self.assertEqual(LIVE_SPECS["physics"]["dataset"], "vidore/vidore_v3_physics")
        self.assertEqual(
            LIVE_SPECS["physics"]["revision"],
            "a0de276f515acc044b72cae8de53a44bb5a8f1f5",
        )
        self.assertEqual(LIVE_SPECS["physics"]["doc_language"], "french")
        self.assertEqual(LIVE_SPECS["physics"]["doc_type"], "slides")
        self.assertEqual(LIVE_SPECS["energy"]["dataset"], "vidore/vidore_v3_energy")
        self.assertEqual(
            LIVE_SPECS["energy"]["revision"],
            "caec06d3c73434d635f710f93bcd898331c59f20",
        )
        self.assertEqual(LIVE_SPECS["energy"]["doc_language"], "french")
        self.assertEqual(LIVE_SPECS["energy"]["doc_type"], "report")

        expected_forbidden = frozenset(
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
        self.assertEqual(FORBIDDEN_FIELDS, expected_forbidden)

        raw_queries = [
            {
                "query_id": "q10",
                "query": "What is the photon energy threshold?",
                "language": "English",
                "answer": "2.4 eV",
                "raw_answers": ["2.4 eV"],
                "gpt-4o-reasoning": "Leak reasoning",
                "summary": "Leak summary",
                "is-answerable": True,
                "content_type": "text",
                "bounding_boxes": [[1, 2, 3, 4]],
                "query_types": ["open"],
                "query_format": "short",
                "query_generator": "gpt-4o",
                "query_generation_pipeline": "v3_pipe",
                "source_type": "slide",
                "query_type_for_generation": "extractive",
            },
            {
                "query_id": "q10",
                "query": "Quel est le seuil d'energie des photons ?",
                "language": "french",
                "answer": "2,4 eV",
            },
            {
                "query_id": "q2",
                "query": "How does magnetic flux vary across the coil?",
                "language": "EN",
                "answer": "Linearly",
                "query_generation_pipeline": "v3_pipe",
            },
            {
                "query_id": "q3_de",
                "query": "Wie hoch ist die Spannung?",
                "language": "german",
                "answer": "12 V",
            },
            {
                "query_id": "q4_missing_lang",
                "query": "Should be excluded without English tag",
            },
        ]
        cleaned_queries = sanitize_query_rows(raw_queries, slug="physics")
        self.assertEqual(
            cleaned_queries,
            [
                {
                    "query_id": "q10",
                    "query": "What is the photon energy threshold?",
                    "language": "english",
                },
                {
                    "query_id": "q2",
                    "query": "How does magnetic flux vary across the coil?",
                    "language": "en",
                },
            ],
        )
        for row in cleaned_queries:
            self.assertEqual(set(row.keys()), {"query_id", "query", "language"})
        _assert_no_forbidden_keys(cleaned_queries)

        for bad_row in (
            [{"query_id": "  ", "query": "Valid question?", "language": "english"}],
            [{"query_id": "q1", "query": "   ", "language": "english"}],
            [{"query_id": "q1", "language": "english"}],
            [
                {"query_id": "q1", "query": "First?", "language": "english"},
                {"query_id": "q1", "query": "Second?", "language": "en"},
            ],
        ):
            with self.assertRaises(ValueError):
                sanitize_query_rows(bad_row, slug="physics")

        img_bytes = b"\x89PNG-synthetic-french-slide-bytes"
        cleaned_corpus = sanitize_corpus_rows(
            [
                {
                    "corpus_id": "phys_p1",
                    "doc_id": "Optique_Cours_01.pdf",
                    "image": {"bytes": img_bytes, "path": "p1.png"},
                    "markdown": "# Optique chapitre 1",
                    "page_number_in_doc": 1,
                    "summary": "Must be stripped",
                    "bounding_boxes": [[0, 0, 5, 5]],
                    "answer": "Must be stripped",
                }
            ],
            slug="physics",
        )
        self.assertEqual(
            cleaned_corpus,
            [
                {
                    "corpus_id": "phys_p1",
                    "doc_id": "Optique_Cours_01.pdf",
                    "image_sha256": hashlib.sha256(img_bytes).hexdigest(),
                }
            ],
        )
        self.assertEqual(set(cleaned_corpus[0].keys()), {"corpus_id", "doc_id", "image_sha256"})
        _assert_no_forbidden_keys(cleaned_corpus)

        with self.assertRaises(ValueError):
            sanitize_corpus_rows(
                [{"corpus_id": "p1", "doc_id": "d1", "image": {"bytes": b""}}],
                slug="physics",
            )
        with self.assertRaises(ValueError):
            sanitize_corpus_rows(
                [
                    {"corpus_id": "p1", "doc_id": "d1", "image_sha256": "abc"},
                    {"corpus_id": "p1", "doc_id": "d2", "image_sha256": "def"},
                ],
                slug="physics",
            )
        with self.assertRaises(ValueError):
            run_overlap_audit(
                {
                    "physics": {
                        "corpus": [{"corpus_id": "p1", "doc_id": "d1", "image_sha256": "abc"}],
                        "queries": [
                            {
                                "query_id": "q1",
                                "query": "Valid question?",
                                "language": "english",
                                "answer": "Must be rejected if unsanitized",
                            }
                        ],
                    }
                },
                {},
            )

    def test_hf_path_guard_rejects_qrels_urls_and_unlisted_subdirs(self) -> None:
        self.assertEqual(ALLOWED_HF_SUBDIRS, ("corpus", "queries", "documents_metadata"))

        for allowed_rel in (
            "corpus",
            "corpus/test-00000-of-00002.parquet",
            "queries/test-00000-of-00001.parquet",
            "documents_metadata/test-00000-of-00001.parquet",
        ):
            self.assertEqual(assert_label_free_hf_path(allowed_rel), allowed_rel)

        tree_url = build_hf_tree_url(
            "vidore/vidore_v3_physics",
            "a0de276f515acc044b72cae8de53a44bb5a8f1f5",
            "corpus",
        )
        resolve_url = build_hf_resolve_url(
            "vidore/vidore_v3_energy",
            "caec06d3c73434d635f710f93bcd898331c59f20",
            "queries/test-00000-of-00001.parquet",
        )
        meta_url = build_hf_resolve_url(
            "vidore/vidore_v3_physics",
            "a0de276f515acc044b72cae8de53a44bb5a8f1f5",
            "documents_metadata/test-00000-of-00001.parquet",
        )
        self.assertEqual(assert_label_free_hf_path(tree_url), tree_url)
        self.assertEqual(assert_label_free_hf_path(resolve_url), resolve_url)
        self.assertEqual(assert_label_free_hf_path(meta_url), meta_url)

        forbidden_inputs = (
            "",
            "   ",
            "qrels/test-00000-of-00001.parquet",
            "QRELS/train.parquet",
            "corpus/qrels_leak.parquet",
            "docs/test-00000-of-00001.parquet",
            "answers/test-00000-of-00001.parquet",
            "unlisted_subdir/test.parquet",
            "corpus/../qrels/test.parquet",
            "https://huggingface.co/datasets/vidore/vidore_v3_physics/resolve/a0de276f515acc044b72cae8de53a44bb5a8f1f5/qrels/test-00000-of-00001.parquet",
            "https://huggingface.co/api/datasets/vidore/vidore_v3_physics/tree/a0de276f515acc044b72cae8de53a44bb5a8f1f5/qrels",
            "https://huggingface.co/datasets/vidore/vidore_v3_physics/resolve/a0de276f515acc044b72cae8de53a44bb5a8f1f5/docs/test-00000-of-00001.parquet",
            "https://huggingface.co/datasets/vidore/vidore_v3_physics/resolve/a0de276f515acc044b72cae8de53a44bb5a8f1f5/answers/test-00000-of-00001.parquet",
            "https://huggingface.co/api/datasets/vidore/vidore_v3_physics/tree/a0de276f515acc044b72cae8de53a44bb5a8f1f5/unlisted",
            "https://huggingface.co/api/datasets/vidore/vidore_v3_physics/tree/a0de276f515acc044b72cae8de53a44bb5a8f1f5",
            "https://huggingface.co/datasets/vidore/vidore_v3_physics/resolve/main/%71rels/test.parquet",
            "https://evil.example.com/datasets/vidore/vidore_v3_physics/resolve/main/queries/test.parquet",
            "http://huggingface.co/datasets/vidore/vidore_v3_physics/resolve/main/queries/test.parquet",
        )
        for bad in forbidden_inputs:
            with self.assertRaises(ValueError, msg=f"Expected rejection for {bad!r}"):
                assert_label_free_hf_path(bad)

        with self.assertRaises(ValueError):
            build_hf_tree_url("vidore/vidore_v3_physics", "main", "qrels")
        with self.assertRaises(ValueError):
            build_hf_resolve_url("vidore/vidore_v3_physics", "main", "other/test.parquet")

    def test_prior_collision_excludes_from_live_only_and_pairwise_excludes_from_both(self) -> None:
        prior_img_bytes = b"prior-vidoseek-shared-image"
        prior_img_sha = hashlib.sha256(prior_img_bytes).hexdigest()
        pair_img_bytes = b"pairwise-shared-physics-energy-image"
        pair_img_sha = hashlib.sha256(pair_img_bytes).hexdigest()

        live_data = {
            "physics": {
                "corpus": [
                    {
                        "corpus_id": "phys_p_prior_1",
                        "doc_id": "Prior_Muc3_Shared.pdf",
                        "image": {"bytes": b"phys-prior-1"},
                    },
                    {
                        "corpus_id": "phys_p_prior_2",
                        "doc_id": "Prior_Muc3_Shared.pdf",
                        "image": {"bytes": b"phys-prior-2"},
                    },
                    {
                        "corpus_id": "phys_p_pair_doc",
                        "doc_id": "Pairwise_Report_01.pdf",
                        "image": {"bytes": b"phys-pair-doc"},
                    },
                    {
                        "corpus_id": "phys_p_pair_img",
                        "doc_id": "Phys_Img_Clone_Doc",
                        "image": {"bytes": pair_img_bytes},
                    },
                    {
                        "corpus_id": "phys_p_keep_1",
                        "doc_id": "Phys_Clean_Doc_A",
                        "image": {"bytes": b"phys-clean-a"},
                    },
                    {
                        "corpus_id": "phys_p_keep_2",
                        "doc_id": "Phys_Clean_Doc_B",
                        "image": {"bytes": b"phys-clean-b"},
                    },
                ],
                "queries": [
                    {
                        "query_id": "pq_prior_exact",
                        "query": "  How does   laser cooling trap atoms?! ",
                        "language": "english",
                    },
                    {
                        "query_id": "pq_pair_shared",
                        "query": "What is the measured thermal efficiency of the turbine system?",
                        "language": "english",
                    },
                    {
                        "query_id": "pq_keep",
                        "query": "What wavelength triggers photoemission in cesium cathodes?",
                        "language": "english",
                    },
                ],
            },
            "energy": {
                "corpus": [
                    {
                        "corpus_id": "en_p_prior_img",
                        "doc_id": "Energy_Prior_Img_Doc",
                        "image_sha256": prior_img_sha,
                    },
                    {
                        "corpus_id": "en_p_pair_doc",
                        "doc_id": "pairwise-report-01",
                        "image_sha256": "sha_en_pair_doc",
                    },
                    {
                        "corpus_id": "en_p_pair_img",
                        "doc_id": "Energy_Img_Clone_Doc",
                        "image_sha256": pair_img_sha,
                    },
                    {
                        "corpus_id": "en_p_keep_1",
                        "doc_id": "Energy_Clean_Doc_X",
                        "image_sha256": "sha_en_clean_x",
                    },
                ],
                "queries": [
                    {
                        "query_id": "eq_prior_jaccard",
                        "query": "What are the main grid balancing challenges in offshore wind today?",
                        "language": "english",
                    },
                    {
                        "query_id": "eq_pair_shared",
                        "query": "What is the measured thermal efficiency of the turbine system",
                        "language": "english",
                    },
                    {
                        "query_id": "eq_keep",
                        "query": "How much nuclear capacity was commissioned in 2024?",
                        "language": "english",
                    },
                ],
            },
        }
        prior_refs = {
            "vidoseek": {
                "available": True,
                "doc_ids": ["vidoseek_only_doc"],
                "queries": ["What is the revenue breakdown in Q4?"],
                "image_sha256s": [prior_img_sha],
                "image_sha256_checked": True,
                "source": "data/raw/vidoseek-e91a92b/vidoseek.json",
            },
            "phase1_vidore": {
                "available": True,
                "doc_ids": ["hr_only_doc"],
                "queries": ["How does laser cooling trap atoms"],
                "image_sha256s": [],
                "image_sha256_checked": False,
                "source": ".cache/controlled-ablation-20261209/vidore_run/hr/queries.json",
            },
            "live_cs": {
                "available": True,
                "doc_ids": ["Introduction_to_Computer_Science"],
                "queries": ["What are the main grid balancing challenges in offshore wind"],
                "image_sha256s": [],
                "image_sha256_checked": False,
                "source": ".cache/qpaf-qarf-multiseed-20261209/hf_audit/live_cs/queries.parquet",
            },
            "muc3_confirmation": {
                "available": True,
                "doc_ids": ["prior-muc3-shared", "esg_only_doc"],
                "queries": ["What target year is set for net zero emissions?"],
                "image_sha256s": [],
                "image_sha256_checked": False,
                "source": "docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/confirmation-queries-manifest.json",
            },
        }

        audit, manifest = run_overlap_audit(live_data, prior_refs)

        self.assertIs(audit["qrels_read"], False)
        self.assertIs(manifest["qrels_read"], False)
        self.assertEqual(manifest["schema_version"], "1.0")
        self.assertIn("overview", audit)
        self.assertIn("subset_counts", audit)
        self.assertIn("audit_scope", audit)
        _assert_no_forbidden_keys(audit)
        _assert_no_forbidden_keys(manifest)

        # Prior + pairwise doc/page exclusions.
        self.assertEqual(
            audit["excluded_doc_ids"]["physics"],
            ["Pairwise_Report_01.pdf", "Phys_Img_Clone_Doc", "Prior_Muc3_Shared.pdf"],
        )
        self.assertEqual(
            audit["excluded_page_ids"]["physics"],
            ["phys_p_pair_doc", "phys_p_pair_img", "phys_p_prior_1", "phys_p_prior_2"],
        )
        self.assertEqual(
            audit["excluded_doc_ids"]["energy"],
            ["Energy_Img_Clone_Doc", "Energy_Prior_Img_Doc", "pairwise-report-01"],
        )
        self.assertEqual(
            audit["excluded_page_ids"]["energy"],
            ["en_p_pair_doc", "en_p_pair_img", "en_p_prior_img"],
        )

        # Prior + pairwise query exclusions.
        self.assertEqual(
            audit["excluded_query_ids"]["physics"],
            ["pq_pair_shared", "pq_prior_exact"],
        )
        self.assertEqual(
            audit["excluded_query_ids"]["energy"],
            ["eq_pair_shared", "eq_prior_jaccard"],
        )

        # Verify authoritative manifest fields and allowed_page_ids_sha256 reflect exclusions.
        phys_m = manifest["subsets"]["physics"]
        self.assertEqual(phys_m["dataset"], "vidore/vidore_v3_physics")
        self.assertEqual(phys_m["revision"], "a0de276f515acc044b72cae8de53a44bb5a8f1f5")
        self.assertEqual(phys_m["doc_language"], "french")
        self.assertEqual(phys_m["doc_type"], "slides")
        self.assertEqual(phys_m["doc_count"], 2)
        self.assertEqual(phys_m["page_count"], 2)
        self.assertEqual(phys_m["query_count"], 1)
        self.assertEqual(
            phys_m["allowed_page_ids_sha256"],
            compute_allowed_page_ids_sha256(["phys_p_keep_1", "phys_p_keep_2"]),
        )
        self.assertNotEqual(
            phys_m["allowed_page_ids_sha256"],
            compute_allowed_page_ids_sha256(
                [row["corpus_id"] for row in live_data["physics"]["corpus"]]
            ),
        )
        self.assertEqual(
            phys_m["queries"],
            [
                {
                    "query_id": "pq_keep",
                    "query": "What wavelength triggers photoemission in cesium cathodes?",
                    "language": "english",
                }
            ],
        )

        ener_m = manifest["subsets"]["energy"]
        self.assertEqual(ener_m["dataset"], "vidore/vidore_v3_energy")
        self.assertEqual(ener_m["revision"], "caec06d3c73434d635f710f93bcd898331c59f20")
        self.assertEqual(ener_m["doc_language"], "french")
        self.assertEqual(ener_m["doc_type"], "report")
        self.assertEqual(ener_m["doc_count"], 1)
        self.assertEqual(ener_m["page_count"], 1)
        self.assertEqual(ener_m["query_count"], 1)
        self.assertEqual(
            ener_m["allowed_page_ids_sha256"],
            compute_allowed_page_ids_sha256(["en_p_keep_1"]),
        )

        # Prior inputs must never be mutated.
        self.assertEqual(prior_refs["vidoseek"]["doc_ids"], ["vidoseek_only_doc"])
        self.assertEqual(len(audit["pairwise_collisions"]), 3)
        self.assertEqual(len(audit["prior_collisions"]), 4)

    def test_audit_scope_uses_repo_relative_posix_paths_without_user_home(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            repo_root = tmp / "repo"
            cache_root = tmp / ".cache"

            # 1. ViDoSeek files inside repo_root
            vidoseek_json = repo_root / "data" / "raw" / "vidoseek-e91a92b" / "vidoseek.json"
            vidoseek_json.parent.mkdir(parents=True, exist_ok=True)
            vidoseek_json.write_text(
                json.dumps(
                    {
                        "examples": [
                            {
                                "uid": "vs_0",
                                "query": "What is the annual revenue in 2022?",
                                "meta_info": {"file_name": "vs_doc_1.pdf"},
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            split_manifest = (
                repo_root
                / "docs"
                / "reports"
                / "tasks"
                / "qpaf-controlled-ablation-20261209"
                / "evidence"
                / "vidoseek-clean-split-manifest.json"
            )
            split_manifest.parent.mkdir(parents=True, exist_ok=True)
            split_manifest.write_text(
                json.dumps({"doc_of_query": {"vs_0": "vs_doc_1"}}),
                encoding="utf-8",
            )
            page_hashes_csv = (
                repo_root
                / "results"
                / "m2.6"
                / "RUN-QPAF-M2_6-FULL-OCR-001-20261019T135838Z-A01"
                / "output"
                / "page_hashes.csv"
            )
            page_hashes_csv.parent.mkdir(parents=True, exist_ok=True)
            page_hashes_csv.write_text(
                "page_id,document_id,image_sha256\nvs_p1,vs_doc_1,deadbeef01\n",
                encoding="utf-8",
            )

            # 2. Phase-1 ViDoRe V3 cache
            for slug in ("hr", "pharmaceuticals", "industrial"):
                sdir = cache_root / "controlled-ablation-20261209" / "vidore_run" / slug
                sdir.mkdir(parents=True, exist_ok=True)
                (sdir / "page_to_doc.json").write_text(
                    json.dumps({f"{slug}_p0": f"{slug}_doc_0"}), encoding="utf-8"
                )
                (sdir / "queries.json").write_text(
                    json.dumps({"queries": [[f"{slug}_q0", f"Question in {slug} domain?"]]}),
                    encoding="utf-8",
                )

            # 3. Live CS cached allow-listed parquets
            cs_rev = "d5cc75883d92e294f0c0fc2662551c9708a06ebc"
            cs_root = cache_root / "qpaf-qarf-multiseed-20261209" / "hf_audit" / "live_cs" / cs_rev
            (cs_root / "documents_metadata").mkdir(parents=True, exist_ok=True)
            (cs_root / "queries").mkdir(parents=True, exist_ok=True)
            pq.write_table(
                pa.table({"doc_id": ["Intro_CS_Book"], "doc_language": ["english"]}),
                cs_root / "documents_metadata" / "test-00000-of-00001.parquet",
            )
            pq.write_table(
                pa.table(
                    {
                        "query_id": ["cs_0", "cs_0_fr"],
                        "query": ["What is merge sort complexity?", "Quelle est la complexite ?"],
                        "language": ["english", "french"],
                        "answer": ["O(n log n)", "O(n log n)"],
                    }
                ),
                cs_root / "queries" / "test-00000-of-00001.parquet",
            )

            # 4. Mục 3 Confirmation 4 sets
            muc3_manifest = (
                repo_root
                / "docs"
                / "reports"
                / "tasks"
                / "qpaf-qarf-multiseed-20261209"
                / "evidence"
                / "confirmation-queries-manifest.json"
            )
            muc3_manifest.parent.mkdir(parents=True, exist_ok=True)
            muc3_manifest.write_text(
                json.dumps(
                    {
                        "qrels_read": False,
                        "schema_version": "1.0",
                        "subsets": {
                            s: {
                                "queries": [
                                    {
                                        "query_id": f"{s}_0",
                                        "query": f"Confirmation question for {s} subset?",
                                        "language": "english",
                                    }
                                ]
                            }
                            for s in ("finance_en", "biomedical", "esg", "economics")
                        },
                    }
                ),
                encoding="utf-8",
            )
            for s in ("finance_en", "biomedical", "esg", "economics"):
                p2d = cache_root / "qpaf-qarf-multiseed-20261209" / "confirmation" / s / "page_to_doc.json"
                p2d.parent.mkdir(parents=True, exist_ok=True)
                p2d.write_text(json.dumps({f"{s}_p0": f"{s}_doc_0"}), encoding="utf-8")

            fin_hf_corpus = (
                cache_root
                / "qpaf-qarf-multiseed-20261209"
                / "hf_audit"
                / "finance_en"
                / "7f432c176d82e27546501ad8064a713ac3071809"
                / "corpus"
            )
            fin_hf_corpus.mkdir(parents=True, exist_ok=True)
            fin_img = b"synthetic-muc3-finance-img"
            pq.write_table(
                pa.table(
                    {
                        "corpus_id": ["fin_p0"],
                        "doc_id": ["finance_en_doc_0"],
                        "image": [{"bytes": fin_img, "path": "fin_p0.png"}],
                    }
                ),
                fin_hf_corpus / "test-00000-of-00001.parquet",
            )

            prior_refs = load_prior_references(repo_root, cache_root)
            self.assertEqual(
                set(prior_refs.keys()),
                {"vidoseek", "phase1_vidore", "live_cs", "muc3_confirmation"},
            )
            for key in prior_refs:
                self.assertTrue(prior_refs[key]["available"], msg=f"{key} should be available")
            self.assertEqual(prior_refs["phase1_vidore"]["doc_ids"], ["hr_doc_0", "industrial_doc_0", "pharmaceuticals_doc_0"])
            self.assertEqual(prior_refs["live_cs"]["doc_ids"], ["Intro_CS_Book"])
            self.assertEqual(prior_refs["live_cs"]["queries"], ["What is merge sort complexity?"])
            self.assertEqual(len(prior_refs["muc3_confirmation"]["doc_ids"]), 4)
            self.assertEqual(len(prior_refs["muc3_confirmation"]["queries"]), 4)
            self.assertIn(
                hashlib.sha256(fin_img).hexdigest(),
                prior_refs["muc3_confirmation"]["image_sha256s"],
            )

            live_data = {
                "physics": {
                    "corpus": [{"corpus_id": "p0", "doc_id": "phys_doc", "image_sha256": "s0"}],
                    "queries": [{"query_id": "q0", "query": "Physics unique question here?", "language": "english"}],
                },
                "energy": {
                    "corpus": [{"corpus_id": "e0", "doc_id": "ener_doc", "image_sha256": "s1"}],
                    "queries": [{"query_id": "q0", "query": "Energy unique question here?", "language": "english"}],
                },
            }
            audit, _ = run_overlap_audit(live_data, prior_refs, repo_root=repo_root)
            _assert_no_forbidden_keys(audit)

            for name, scope_entry in audit["audit_scope"].items():
                strings = _collect_strings(scope_entry["source"])
                self.assertTrue(strings, msg=f"{name} should record source paths")
                for src in strings:
                    self.assertNotIn("\\", src, msg=f"Backslash in {name}.source: {src}")
                    self.assertIsNone(
                        USER_HOME_PATH_RE.search(src),
                        msg=f"User home path leaked in {name}.source: {src}",
                    )
                    self.assertTrue(
                        src.startswith(("data/", "docs/", "results/", ".cache/")),
                        msg=f"Expected repo/cache relative POSIX path for {name}: {src}",
                    )

        # Also check explicit synthetic raw Windows user path normalization via repo_root.
        synthetic_repo = Path("C:/Users/alice/projects/qpaf_repo")
        audit_syn, _ = run_overlap_audit(
            {
                "physics": {
                    "corpus": [{"corpus_id": "p0", "doc_id": "d0", "image_sha256": "h0"}],
                    "queries": [{"query_id": "q0", "query": "What is quantum tunneling?", "language": "english"}],
                }
            },
            {
                "vidoseek": {
                    "available": True,
                    "doc_ids": ["other"],
                    "queries": ["Other question"],
                    "image_sha256s": [],
                    "source": [
                        r"C:\Users\alice\projects\qpaf_repo\data\raw\vidoseek-e91a92b\vidoseek.json",
                        "C:/Users/alice/projects/qpaf_repo/.cache/controlled-ablation-20261209/x.json",
                    ],
                }
            },
            repo_root=synthetic_repo,
        )
        self.assertEqual(
            audit_syn["audit_scope"]["vidoseek"]["source"],
            [
                "data/raw/vidoseek-e91a92b/vidoseek.json",
                ".cache/controlled-ablation-20261209/x.json",
            ],
        )

    def test_namespaced_keys_and_jaccard_085_token_overlap_detection(self) -> None:
        self.assertEqual(namespace_id("physics", "0"), "physics::0")
        self.assertEqual(namespace_id("energy", "0"), "energy::0")
        self.assertNotEqual(namespace_id("physics", "0"), namespace_id("energy", "0"))
        self.assertEqual(normalize_doc_stem("French_Slides_01.PDF"), "french_slides_01")
        self.assertEqual(
            normalize_query_text("  What's the   kinetic-energy (MeV)?! "),
            "what s the kinetic energy mev",
        )

        # Exact 17/20 = 0.85 boundary vs 16/20 = 0.80 below threshold.
        base_17 = [f"tok{i}" for i in range(17)]
        q_prior_exact_085 = " ".join(base_17)
        q_live_exact_085 = " ".join([*base_17, "extra1", "extra2", "extra3"])
        self.assertAlmostEqual(token_jaccard(q_live_exact_085, q_prior_exact_085), 17.0 / 20.0)

        q_live_below_085 = " ".join([*base_17[:16], "extra1", "extra2", "extra3", "extra4"])
        self.assertAlmostEqual(token_jaccard(q_live_below_085, q_prior_exact_085), 16.0 / 21.0)

        live_data = {
            "physics": {
                "corpus": [
                    {"corpus_id": "10", "doc_id": "phys_doc", "image_sha256": "s10"},
                    {"corpus_id": "2", "doc_id": "phys_doc", "image_sha256": "s2"},
                ],
                "queries": [
                    {"query_id": "2", "query": "photon spin parity", "language": "english"},
                    {"query_id": "10", "query": q_live_exact_085, "language": "english"},
                    {"query_id": "0", "query": q_live_below_085, "language": "english"},
                    {"query_id": "3", "query": "Photon   spin?!", "language": "english"},
                ],
            },
            "energy": {
                "corpus": [
                    {"corpus_id": "10", "doc_id": "ener_doc", "image_sha256": "e10"},
                ],
                "queries": [
                    {"query_id": "0", "query": "How much solar power was installed in France?", "language": "english"},
                ],
            },
        }
        prior_refs = {
            "live_cs": {
                "available": True,
                "doc_ids": ["cs_book"],
                "queries": [
                    q_prior_exact_085,
                    "parity spin photon",  # <4 tokens, different word order -> must NOT collide
                    "photon spin",  # <4 tokens, exact normalized match -> MUST collide
                ],
                "image_sha256s": [],
                "source": ".cache/live_cs.parquet",
            }
        }
        audit, manifest = run_overlap_audit(live_data, prior_refs)

        self.assertEqual(audit["excluded_query_ids"]["physics"], ["10", "3"])
        self.assertEqual(audit["excluded_query_ids"]["energy"], [])

        # Canonical UTF-8 sorted queries per subset: "0" then "2".
        self.assertEqual(
            [q["query_id"] for q in manifest["subsets"]["physics"]["queries"]],
            ["0", "2"],
        )
        self.assertEqual(
            [q["query_id"] for q in manifest["subsets"]["energy"]["queries"]],
            ["0"],
        )
        all_namespaced = [
            namespace_id(slug, q["query_id"])
            for slug in ("physics", "energy")
            for q in manifest["subsets"][slug]["queries"]
        ]
        self.assertEqual(all_namespaced, ["physics::0", "physics::2", "energy::0"])
        self.assertEqual(len(set(all_namespaced)), 3)

        # Canonical SHA-256 deduplicates and sorts by UTF-8 bytes.
        expected_sha = hashlib.sha256(b'["10","2"]').hexdigest()
        self.assertEqual(compute_allowed_page_ids_sha256(["2", "10", "2"]), expected_sha)
        self.assertEqual(manifest["subsets"]["physics"]["allowed_page_ids_sha256"], expected_sha)


def _make_synthetic_live_fixture(
    tmp: Path,
    *,
    physics_q_count: int = 10,
    energy_q_count: int = 12,
    drift_boundary_query: bool = False,
    tau_25_static: float = 0.25,
    tau_25_qpaf: float = 0.25,
    tau_tol_static: float = 0.50,
    tau_tol_qpaf: float = 0.35,
    dev_rate_25_static: float = 0.21,
    dev_rate_25_qpaf: float = 0.24,
) -> dict[str, Any]:
    """Build deterministic synthetic manifest, frozen policy, 8-arm live payloads, and qrels."""
    tmp.mkdir(parents=True, exist_ok=True)
    manifest_subsets: dict[str, Any] = {}
    page_to_doc_by_domain: dict[str, dict[str, str]] = {}
    qrels_by_domain: dict[str, dict[str, dict[str, float]]] = {}
    payloads_by_domain: dict[str, dict[str, Any]] = {}

    domain_configs = [
        ("physics", physics_q_count, 3),
        ("energy", energy_q_count, 4),
    ]

    policy: dict[str, Any] = {
        "schema_version": "1.0",
        "qrels_live_read": False,
        "lambda_transfer": 0.8,
        "top_k": 20,
        "channel_depth": 200,
        "tol_ndcg10": -0.005,
        "tol_hit1": -0.01,
        "bootstrap_draws": 10_000,
        "bootstrap_seed": 20261209,
        "mc_random_draws": 1_000,
        "williams_seed": 20261210,
        "tau_25pct": {
            "static": {
                "tau": tau_25_static,
                "routed_count": int(round(dev_rate_25_static * 965)),
                "total_queries": 965,
                "target_count": 241,
                "dev_rate_actual": dev_rate_25_static,
            },
            "qpaf_sa": {
                "tau": tau_25_qpaf,
                "routed_count": int(round(dev_rate_25_qpaf * 965)),
                "total_queries": 965,
                "target_count": 241,
                "dev_rate_actual": dev_rate_25_qpaf,
            },
        },
        "tau_tol": {
            "static": {
                "tau": tau_tol_static,
                "routed_count": 400,
                "total_queries": 965,
                "routed_rate": 400 / 965,
            },
            "qpaf_sa": {
                "tau": tau_tol_qpaf,
                "routed_count": 300,
                "total_queries": 965,
                "routed_rate": 300 / 965,
            },
        },
        "tau_val_clean_25pct": {
            "static": {
                "tau": tau_25_static,
                "routed_count": 42,
                "total_queries": 171,
                "target_count": 42,
                "dev_rate_actual": 42 / 171,
            },
            "qpaf_sa": {
                "tau": tau_25_qpaf,
                "routed_count": 41,
                "total_queries": 171,
                "target_count": 42,
                "dev_rate_actual": 41 / 171,
            },
        },
    }
    policy_path = tmp / "frozen-policy.json"
    policy_bytes = (json.dumps(policy, indent=2, sort_keys=True) + "\n").encode("utf-8")
    policy_path.write_bytes(policy_bytes)
    policy_sha = hashlib.sha256(policy_bytes).hexdigest()

    for slug, n_q, n_docs in domain_configs:
        pages_per_doc = 7
        all_pages: list[str] = []
        p2d: dict[str, str] = {}
        for d_idx in range(n_docs):
            doc_id = f"{slug}_doc_{d_idx:02d}"
            for p_idx in range(pages_per_doc):
                pid = f"{slug}_p_{d_idx:02d}_{p_idx:02d}"
                all_pages.append(pid)
                p2d[pid] = doc_id
        all_pages.sort(key=lambda p: p.encode("utf-8"))
        page_to_doc_by_domain[slug] = p2d
        allowed_sha = compute_allowed_page_ids_sha256(all_pages)

        q_entries = [
            {
                "query_id": f"{slug}_q_{i:03d}",
                "query": f"Synthetic {slug} query number {i}?",
                "language": "english",
            }
            for i in range(n_q)
        ]
        q_entries.sort(key=lambda r: r["query_id"].encode("utf-8"))
        manifest_subsets[slug] = {
            "dataset": LIVE_SPECS[slug]["dataset"],
            "revision": LIVE_SPECS[slug]["revision"],
            "doc_language": LIVE_SPECS[slug]["doc_language"],
            "doc_type": LIVE_SPECS[slug]["doc_type"],
            "text_source": "markdown",
            "version": "v3",
            "doc_count": n_docs,
            "page_count": len(all_pages),
            "query_count": n_q,
            "excluded_doc_ids": [],
            "excluded_page_ids": [],
            "excluded_query_ids": [],
            "allowed_page_ids_sha256": allowed_sha,
            "queries": q_entries,
        }

        schedule = build_williams_8x8_schedule(n_q, arms=ARMS, seed=20261210)
        qrels_d: dict[str, dict[str, float]] = {}
        query_records: list[dict[str, Any]] = []

        for q_idx, q_entry in enumerate(q_entries):
            qid = q_entry["query_id"]
            doc_idx = q_idx % n_docs
            pos_pid = f"{slug}_p_{doc_idx:02d}_00"
            alt_pid = f"{slug}_p_{doc_idx:02d}_01"
            qrels_d[qid] = {pos_pid: 2.0, alt_pid: 1.0}

            # Deterministic synthetic gaps so static vs qpaf_sa call counts differ by domain.
            # On physics: static calls more on tol; on energy: qpaf_sa calls more on tol.
            if slug == "physics":
                gap_st = (tau_tol_static - 4e-6) if (drift_boundary_query and q_idx == 0) else (0.10 + 0.06 * q_idx)
                gap_sa = 0.20 + 0.06 * q_idx
            else:
                gap_st = 0.40 + 0.06 * q_idx
                gap_sa = 0.15 + 0.06 * q_idx

            # Build top-20 page pools for static and qpaf_sa.
            other_pages = [p for p in all_pages if p not in (pos_pid, alt_pid)][:18]
            s1_ids_st = [alt_pid, pos_pid, *other_pages]
            s1_scores_st = [0.95, 0.95 - gap_st] + [0.80 - 0.02 * i for i in range(18)]
            qwen_logits_st = [-2.0, 2.5] + [-5.0 - 0.1 * i for i in range(18)]

            s1_ids_sa = [alt_pid, pos_pid, *other_pages]
            s1_scores_sa = [0.96, 0.96 - gap_sa] + [0.80 - 0.02 * i for i in range(18)]
            qwen_logits_sa = [-1.5, 2.8] + [-5.0 - 0.1 * i for i in range(18)]

            # Compute exact Stage-1 top-20 and Qwen-reranked top-20 via score_full_pool(lam=0.8).
            arr_st = np.asarray(s1_scores_st, dtype=np.float64)
            rerank_st = dict(zip(s1_ids_st, qwen_logits_st))
            full_st = score_full_pool(s1_ids_st, arr_st, rerank_st, lam=0.8, k=20)
            ranked_st_0 = top_k_pages(s1_ids_st, arr_st, k=20)
            order_st_100 = ordered_positions(s1_ids_st, full_st)[:20]
            ranked_st_100 = [s1_ids_st[int(i)] for i in order_st_100]
            final_scores_st_100 = [float(full_st[int(i)]) for i in order_st_100]

            arr_sa = np.asarray(s1_scores_sa, dtype=np.float64)
            rerank_sa = dict(zip(s1_ids_sa, qwen_logits_sa))
            full_sa = score_full_pool(s1_ids_sa, arr_sa, rerank_sa, lam=0.8, k=20)
            ranked_sa_0 = top_k_pages(s1_ids_sa, arr_sa, k=20)
            order_sa_100 = ordered_positions(s1_ids_sa, full_sa)[:20]
            ranked_sa_100 = [s1_ids_sa[int(i)] for i in order_sa_100]
            final_scores_sa_100 = [float(full_sa[int(i)]) for i in order_sa_100]

            arm_order = schedule[q_idx]
            pos_map = {arm: idx for idx, arm in enumerate(arm_order)}
            pred_map = {arm: (None if idx == 0 else arm_order[idx - 1]) for idx, arm in enumerate(arm_order)}

            def _arm_entry(
                arm_name: str,
                *,
                gap_val: float,
                routed_val: bool,
                ranked_val: list[str],
                ms_val: float,
                s1_ids: list[str] | None = None,
                s1_scores: list[float] | None = None,
                qw_logits: list[float] | None = None,
                final_scores: list[float] | None = None,
            ) -> dict[str, Any]:
                entry: dict[str, Any] = {
                    "ranked_top20": list(ranked_val),
                    "gap": float(gap_val),
                    "routed": bool(routed_val),
                    "latency_ms": float(ms_val),
                    "position_in_query": int(pos_map[arm_name]),
                    "predecessor_arm": pred_map[arm_name],
                }
                if s1_ids is not None:
                    entry["stage1_top20_ids"] = list(s1_ids)
                    entry["stage1_top20_scores"] = [float(x) for x in s1_scores]
                    entry["qwen_top20_logits"] = [float(x) for x in qw_logits]
                if final_scores is not None:
                    entry["final_top20_scores"] = [float(x) for x in final_scores]
                return entry

            r_st_25 = gap_st < tau_25_static
            r_sa_25 = gap_sa < tau_25_qpaf
            r_st_tol = gap_st < tau_tol_static
            r_sa_tol = gap_sa < tau_tol_qpaf

            gap_st_tol_live = gap_st
            r_st_tol_live = r_st_tol
            ranked_st_tol_live = ranked_st_100 if r_st_tol else ranked_st_0
            if drift_boundary_query and slug == "physics" and q_idx == 0:
                gap_st_tol_live = tau_tol_static + 4e-6
                r_st_tol_live = False
                ranked_st_tol_live = ranked_st_0

            arms_dict = {
                "static_0": _arm_entry(
                    "static_0",
                    gap_val=gap_st,
                    routed_val=False,
                    ranked_val=ranked_st_0,
                    ms_val=25.0 + q_idx,
                ),
                "qpaf_sa_0": _arm_entry(
                    "qpaf_sa_0",
                    gap_val=gap_sa,
                    routed_val=False,
                    ranked_val=ranked_sa_0,
                    ms_val=28.0 + q_idx,
                ),
                "static_router_25pct": _arm_entry(
                    "static_router_25pct",
                    gap_val=gap_st,
                    routed_val=r_st_25,
                    ranked_val=ranked_st_100 if r_st_25 else ranked_st_0,
                    ms_val=120.0 if r_st_25 else 26.0,
                ),
                "qpaf_sa_router_25pct": _arm_entry(
                    "qpaf_sa_router_25pct",
                    gap_val=gap_sa,
                    routed_val=r_sa_25,
                    ranked_val=ranked_sa_100 if r_sa_25 else ranked_sa_0,
                    ms_val=110.0 if r_sa_25 else 29.0,
                ),
                "static_router_tol": _arm_entry(
                    "static_router_tol",
                    gap_val=gap_st_tol_live,
                    routed_val=r_st_tol_live,
                    ranked_val=ranked_st_tol_live,
                    ms_val=130.0 if r_st_tol_live else 27.0,
                ),
                "qpaf_sa_router_tol": _arm_entry(
                    "qpaf_sa_router_tol",
                    gap_val=gap_sa,
                    routed_val=r_sa_tol,
                    ranked_val=ranked_sa_100 if r_sa_tol else ranked_sa_0,
                    ms_val=105.0 if r_sa_tol else 30.0,
                ),
                "static_100": _arm_entry(
                    "static_100",
                    gap_val=gap_st,
                    routed_val=True,
                    ranked_val=ranked_st_100,
                    ms_val=210.0,
                    s1_ids=s1_ids_st,
                    s1_scores=s1_scores_st,
                    qw_logits=qwen_logits_st,
                    final_scores=final_scores_st_100,
                ),
                "qpaf_sa_100": _arm_entry(
                    "qpaf_sa_100",
                    gap_val=gap_sa,
                    routed_val=True,
                    ranked_val=ranked_sa_100,
                    ms_val=205.0,
                    s1_ids=s1_ids_sa,
                    s1_scores=s1_scores_sa,
                    qw_logits=qwen_logits_sa,
                    final_scores=final_scores_sa_100,
                ),
            }
            query_records.append(
                {
                    "manifest_index": q_idx,
                    "query_id": qid,
                    "arm_order": arm_order,
                    "arms": arms_dict,
                }
            )

        qrels_by_domain[slug] = qrels_d
        payloads_by_domain[slug] = {
            "schema_version": "1.0",
            "qrels_read": False,
            "slug": slug,
            "domain": LIVE_SPECS[slug]["dataset"],
            "revision": LIVE_SPECS[slug]["revision"],
            "policy_sha256": policy_sha,
            "allowed_page_ids_sha256": allowed_sha,
            "page_count": len(all_pages),
            "query_count": n_q,
            "page_to_doc": p2d,
            "queries": query_records,
        }

    manifest = {
        "schema_version": "1.0",
        "qrels_read": False,
        "subsets": manifest_subsets,
        "total_queries": physics_q_count + energy_q_count,
    }
    manifest_path = tmp / "live-queries-manifest.json"
    manifest_path.write_bytes((json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8"))

    pred_paths: dict[str, Path] = {}
    qrels_parquet_dir = tmp / "_qrels_src"
    qrels_parquet_paths: dict[str, list[Path]] = {}
    for slug in ("physics", "energy"):
        p_path = tmp / f"{slug}_predictions.json"
        p_path.write_bytes((json.dumps(payloads_by_domain[slug], indent=2, sort_keys=True) + "\n").encode("utf-8"))
        pred_paths[slug] = p_path

        q_dir = qrels_parquet_dir / slug
        q_dir.mkdir(parents=True, exist_ok=True)
        pq_path = q_dir / "test-00000-of-00001.parquet"
        q_rows_qid: list[str] = []
        q_rows_cid: list[str] = []
        q_rows_score: list[float] = []
        q_rows_ct: list[str] = []
        q_rows_bb: list[str] = []
        for qid, cmap in sorted(qrels_by_domain[slug].items()):
            for cid, sc in sorted(cmap.items()):
                q_rows_qid.append(qid)
                q_rows_cid.append(cid)
                q_rows_score.append(float(sc))
                q_rows_ct.append("text")
                q_rows_bb.append("[[0,0,1,1]]")
        pq.write_table(
            pa.table(
                {
                    "query_id": q_rows_qid,
                    "corpus_id": q_rows_cid,
                    "score": q_rows_score,
                    "content_type": q_rows_ct,
                    "bounding_boxes": q_rows_bb,
                }
            ),
            pq_path,
        )
        qrels_parquet_paths[slug] = [pq_path]

    return {
        "policy": policy,
        "policy_path": policy_path,
        "manifest": manifest,
        "manifest_path": manifest_path,
        "payloads_by_domain": payloads_by_domain,
        "pred_paths": pred_paths,
        "page_to_doc_by_domain": page_to_doc_by_domain,
        "qrels_by_domain": qrels_by_domain,
        "qrels_parquet_paths": qrels_parquet_paths,
    }


class TestRouterMathAndEngine(unittest.TestCase):
    """Task 2: Feasible thresholds, random/AURC baselines, Williams 8x8, pre-seal parity & 2-tier verdicts."""

    def test_feasible_thresholds_tie_break_fewer_calls_and_nonmonotonic_tau_tol(self) -> None:
        # Tied margins straddling 25% of N=8 (target k* = floor(0.25 * 8) = 2):
        # Gaps have 1 query at 0.1, 2 queries tied at 0.2 -> feasible k in {0, 1, 3, ...}.
        # Distances from k*=2: |1 - 2| = 1 vs |3 - 2| = 1 -> tie MUST pick k=1 (fewer Qwen calls)!
        gaps_tied = [0.1, 0.2, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8]
        feasible = enumerate_feasible_thresholds(gaps_tied)
        self.assertEqual(len(feasible), len(set(gaps_tied)) + 1)
        for item in feasible:
            self.assertTrue(math.isfinite(item["tau"]))
            self.assertEqual(
                item["routed_count"],
                sum(1 for g in gaps_tied if g < item["tau"]),
            )
        self.assertEqual([item["routed_count"] for item in feasible], [0, 1, 3, 4, 5, 6, 7, 8])

        tau25 = select_tau_25pct(gaps_tied, target_fraction=0.25)
        self.assertTrue(math.isfinite(tau25["tau"]))
        self.assertEqual(tau25["target_count"], 2)
        self.assertEqual(tau25["routed_count"], 1)
        self.assertAlmostEqual(tau25["dev_rate_actual"], 1.0 / 8.0)

        # Nextafter fallback when midpoint rounds to lower endpoint in IEEE-754 float64.
        v_lo = 1.0
        v_hi = math.nextafter(v_lo, math.inf)
        close_feasible = enumerate_feasible_thresholds([v_lo, v_hi])
        self.assertEqual(len(close_feasible), 3)
        self.assertEqual([x["routed_count"] for x in close_feasible], [0, 1, 2])
        self.assertTrue(all(math.isfinite(x["tau"]) for x in close_feasible))

        # Non-monotonic tau_tol curve:
        # N=6, ref_100 has ndcg=0.80, hit1=0.80.
        # k=0: ndcg=0.60, hit1=0.50 (fail)
        # k=1: ndcg=0.795 (>= 0.795), hit1=0.6667 (fail hit1 >= 0.79)
        # k=2: ndcg=0.81, hit1=0.8333 (PASSES BOTH!)
        # k=3: dip! Qwen hurts hit1=0.6667 (fail) before recovering at k=4..6.
        # Also test that if a curve dips at k=1 (fail) and recovers at k=3 (pass), k=3 is found.
        gaps_nm = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50]
        ndcg_before = [0.60, 0.60, 0.60, 0.60, 0.60, 0.60]
        ndcg_after = [0.60, 0.90, 0.85, 0.70, 0.85, 0.90]  # mean = 0.80
        hit1_before = [0.0, 1.0, 1.0, 1.0, 0.0, 0.0]       # mean = 0.50
        hit1_after = [1.0, 1.0, 0.0, 1.0, 1.0, 1.0]        # mean = 5/6 = 0.833333
        # At k=0: ndcg=0.60, hit1=0.50 (fail)
        # At k=1 (0.05): ndcg=0.60 (fail), hit1=4/6=0.667 (fail)
        # At k=2 (0.10): ndcg=0.65 (fail), hit1=4/6
        # At k=3 (0.20): ndcg=0.6917 (fail)
        # Wait: construct exact values where k=2 dips in Hit@1 and k=4 passes, plus k=2 passes with later dip at k=3.
        ndcg_b1 = [0.78, 0.78, 0.78, 0.80, 0.80, 0.86]     # mean = 0.80
        ndcg_a1 = [0.80, 0.84, 0.74, 0.80, 0.80, 0.82]     # mean = 0.80
        hit1_b1 = [0.0, 0.0, 1.0, 1.0, 1.0, 1.0]           # mean = 4/6 = 0.6667
        hit1_a1 = [1.0, 1.0, 0.0, 1.0, 1.0, 1.0]           # mean = 5/6 = 0.8333
        # k=0: ndcg=0.80 (ok), hit1=4/6 (fail)
        # k=1: ndcg=0.8033 (ok), hit1=5/6 (PASSES -> smallest k=1)
        # k=2: ndcg=0.8133 (ok), hit1=6/6 (ok)
        # k=3: dip! ndcg=0.8067, hit1=5/6
        res_tol1 = select_tau_tol(gaps_nm, ndcg_b1, ndcg_a1, hit1_b1, hit1_a1)
        self.assertEqual(res_tol1["routed_count"], 1)

        # Now make k=0 fail ndcg, k=1 fail hit1, k=2 pass both, k=4 dip below tolerance, k=5 recover:
        ndcg_b2 = [0.80, 0.75, 0.80, 0.82, 0.72, 0.85]     # sum=4.74 -> mean=0.790
        ndcg_a2 = [0.80, 0.81, 0.80, 0.74, 0.81, 0.84]     # sum=4.80 -> mean=0.800 (floor=0.795)
        hit1_b2 = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0]           # 4/6
        hit1_a2 = [0.0, 1.0, 1.0, 0.0, 1.0, 1.0]           # 4/6 (floor=4/6 - 0.01)
        res_tol2 = select_tau_tol(gaps_nm, ndcg_b2, ndcg_a2, hit1_b2, hit1_a2)
        self.assertEqual(len(res_tol2["feasible_curve"]), 7)
        self.assertEqual(res_tol2["routed_count"], 2)
        self.assertFalse(res_tol2["feasible_curve"][4]["meets_both"])  # non-monotonic dip observed!

        # And if k=1..3 fail due to early hurt before recovering at k=4 (strictly < N=6), full scan picks k=4:
        ndcg_b3 = [0.75, 0.75, 0.80, 0.80, 0.75, 0.85]     # sum=4.70 -> 0.7833
        ndcg_a3 = [0.75, 0.75, 0.80, 0.86, 0.84, 0.80]     # sum=4.80 -> 0.8000 (floor=0.795)
        hit1_b3 = [1.0, 1.0, 0.0, 0.0, 1.0, 1.0]           # 4/6
        hit1_a3 = [0.0, 0.0, 1.0, 1.0, 1.0, 1.0]           # 4/6 -> k=1:3/6, k=2:2/6, k=3:3/6, k=4:4/6 & ndcg=4.76/6=0.7933(fail), k=5:4/6 & ndcg=4.85/6=0.8083(PASS)
        res_tol3 = select_tau_tol(gaps_nm, ndcg_b3, ndcg_a3, hit1_b3, hit1_a3)
        self.assertEqual(res_tol3["routed_count"], 5)

    def test_help_harm_exact_random_expectation_mc_stratified_and_aurc(self) -> None:
        before = [0.5, 0.8, 0.6, 0.4]
        after = [0.9, 0.8, 0.3, 0.4 + 5e-13]  # helped=1 (+0.4), unchanged=2, hurt=1 (-0.3)
        hh = compute_help_harm_summary(before, after, tol=1e-12)
        self.assertEqual(hh["total_queries"], 4)
        self.assertEqual(hh["helped_count"], 1)
        self.assertEqual(hh["unchanged_count"], 2)
        self.assertEqual(hh["hurt_count"], 1)
        self.assertAlmostEqual(hh["conditional_mean_gain_helped"], 0.4)
        self.assertAlmostEqual(hh["conditional_mean_loss_hurt"], -0.3)
        self.assertAlmostEqual(hh["net_mean_delta"], (0.4 - 0.3) / 4.0)

        # Exact linear random expectation vs stratified Monte Carlo across two domains.
        rng = np.random.default_rng(123)
        b_d1 = rng.uniform(0.2, 0.7, size=40)
        a_d1 = b_d1 + rng.normal(0.08, 0.1, size=40)
        b_d2 = rng.uniform(0.3, 0.8, size=60)
        a_d2 = b_d2 + rng.normal(0.04, 0.1, size=60)
        quotas = {"d1": 10, "d2": 15}
        exp_d1 = exact_random_expectation(float(b_d1.mean()), float(a_d1.mean()), 10, 40)
        self.assertAlmostEqual(
            exp_d1,
            float(b_d1.mean()) + 0.25 * (float(a_d1.mean()) - float(b_d1.mean())),
            places=12,
        )
        mc = stratified_random_curve_by_domain(
            {"d1": b_d1, "d2": b_d2},
            {"d1": a_d1, "d2": a_d2},
            quotas,
            draws=4000,
            seed=20261209,
        )
        self.assertAlmostEqual(mc["per_domain"]["d1"]["exact_expectation"], exp_d1, places=12)
        self.assertLess(abs(mc["pooled"]["mc_mean"] - mc["pooled"]["exact_expectation"]), 0.005)
        self.assertLessEqual(mc["pooled"]["mc_p5"], mc["pooled"]["mc_mean"])
        self.assertLessEqual(mc["pooled"]["mc_mean"], mc["pooled"]["mc_p95"])

        # AURC_vs_random: smaller gaps have largest positive delta -> AURC_vs_random > 0.
        qids = ["q0", "q1", "q2", "q3", "q4", "q5"]
        gaps = [0.01, 0.02, 0.05, 0.20, 0.40, 0.80]
        b_aurc = [0.4, 0.4, 0.5, 0.6, 0.7, 0.8]
        a_aurc = [0.9, 0.8, 0.7, 0.6, 0.6, 0.6]  # deltas: +0.5, +0.4, +0.2, 0.0, -0.1, -0.2
        aurc = compute_aurc_vs_random(gaps, qids, b_aurc, a_aurc)
        self.assertGreater(aurc["aurc_vs_random"], 0.0)
        self.assertEqual([g["pct"] for g in aurc["sampled_grid"]], [0, 10, 25, 50, 75, 90, 100])

        # Reverse order -> AURC_vs_random < 0.
        aurc_rev = compute_aurc_vs_random(list(reversed(gaps)), qids, b_aurc, a_aurc)
        self.assertLess(aurc_rev["aurc_vs_random"], 0.0)

        # LODO standardized Ridge diagnostic across 3 synthetic domains.
        domain_rows: dict[str, list[dict[str, Any]]] = {}
        for dom_idx, dom in enumerate(("hr", "pharmaceuticals", "industrial")):
            rows_d = []
            for j in range(15):
                gf = 0.02 * (j + 1)
                ndcg_b = 0.50
                # True utility strongly follows 3 channel features rather than fused gap alone.
                sig = 0.30 if j % 2 == 0 else -0.05
                rows_d.append(
                    {
                        "qid": f"{dom}_{j}",
                        "gap_fused": gf,
                        "gap_bm25": 0.1 if j % 2 == 0 else 0.9,
                        "gap_dense": 0.1 + 0.01 * dom_idx,
                        "gap_visual": 0.2 if j % 2 == 0 else 0.8,
                        "max_bm25": 12.0 if j % 2 == 0 else 3.0,
                        "max_dense": 0.85,
                        "max_visual": 25.0,
                        "mean_disagreement_bm25_dense_top20": 0.4 if j % 2 == 0 else 0.1,
                        "mean_disagreement_bm25_visual_top20": 0.3,
                        "mean_disagreement_dense_visual_top20": 0.2,
                        "norm_query_length": 0.25,
                        "ndcg_before": ndcg_b,
                        "ndcg_after": ndcg_b + sig,
                    }
                )
            domain_rows[dom] = rows_d
        lodo = fit_lodo_ridge_utility_diagnostic(domain_rows)
        self.assertIn("pooled_oof", lodo)
        self.assertIn("per_domain", lodo)
        self.assertGreater(lodo["pooled_oof"]["ridge_aurc_vs_random"], lodo["pooled_oof"]["margin_aurc_vs_random"])

        # Zero baseline-variance leakage check: when before_q == after_q across heterogeneous queries
        # and clusters (0.0 vs 1.0), paired query-level `margin_q - E[rand_q]` yields CI95 == [0.0, 0.0]!
        het_clusters = {
            "d1": [["q0", "q1"], ["q2", "q3"], ["q4", "q5"], ["q6", "q7"]],
            "d2": [["r0", "r1"], ["r2", "r3"], ["r4", "r5"]],
        }
        het_before = {
            "d1": {"q0": 0.0, "q1": 0.0, "q2": 1.0, "q3": 1.0, "q4": 0.0, "q5": 1.0, "q6": 1.0, "q7": 0.0},
            "d2": {"r0": 1.0, "r1": 1.0, "r2": 0.0, "r3": 0.0, "r4": 0.25, "r5": 0.75},
        }
        paired_zero = paired_router_vs_random_bootstrap(
            het_before,
            het_before,
            het_before,
            {"d1": 3, "d2": 2},
            het_clusters,
            draws=1000,
            seed=20261209,
        )
        self.assertEqual(paired_zero["pooled"]["mean"], 0.0)
        self.assertEqual(paired_zero["pooled"]["ci95"], [0.0, 0.0])
        self.assertEqual(paired_zero["macro2"]["ci95"], [0.0, 0.0])
        for dom_key in ("d1", "d2"):
            self.assertEqual(paired_zero["per_domain"][dom_key]["ci95"], [0.0, 0.0])

        # Same invariant end-to-end inside `_evaluate_offline_split`'s `budget_grid_vs_random`!
        het_domain_payloads: dict[str, dict[str, Any]] = {}
        for dom_key, n_dom in (("d1", 8), ("d2", 6)):
            qids_d = [f"{dom_key}_q{i}" for i in range(n_dom)]
            p2d_d: dict[str, str] = {}
            qrels_d: dict[str, dict[str, float]] = {}
            gate_d: dict[str, dict[str, float]] = {}
            qw_d: dict[tuple[str, str], float] = {}
            for i, qid in enumerate(qids_d):
                doc_id = f"{dom_key}_doc_{i // 2}"
                pids_q = [f"{qid}_p{j}" for j in range(20)]
                for pid in pids_q:
                    p2d_d[pid] = doc_id
                # Half queries have hit@1 / nDCG=1.0, half have negative at rank0 and positive at rank19.
                is_easy = (i % 4) < 2
                qrels_d[qid] = {pids_q[0 if is_easy else 19]: 1.0}
                gap_q = 0.05 * (i + 1) + (0.01 if dom_key == "d2" else 0.0)
                base_scores = [0.95, 0.95 - gap_q] + [0.80 - 0.03 * j for j in range(18)]
                gate_d[qid] = dict(zip(pids_q, base_scores))
                for j, pid in enumerate(pids_q):
                    qw_d[(qid, pid)] = 5.0 - 0.5 * j  # strictly rank-preserving -> before_q == after_q!
            het_domain_payloads[dom_key] = {
                "qids": qids_d,
                "gate_scores": {"static": gate_d},
                "qwen_scores": qw_d,
                "qrels": qrels_d,
                "page_to_doc": p2d_d,
            }
        het_eval = _evaluate_offline_split(
            split_name="het_zero_effect",
            domain_payloads=het_domain_payloads,
            lam=0.8,
            top_k=20,
            graded=True,
            mc_draws=200,
            draws=400,
            seed=20261209,
            arms=("static",),
        )
        for grid_pt in het_eval["arms"]["static"]["budget_grid_vs_random"]:
            for m_key in ("ndcg10", "hit1"):
                self.assertEqual(grid_pt[m_key]["diff_margin_minus_random"], 0.0)
                self.assertEqual(grid_pt[m_key]["diff_ci95"], [0.0, 0.0])

    def test_williams_8x8_balances_full_blocks_and_tracks_partial_tail_in_manifest_order(self) -> None:
        schedule = build_williams_8x8_schedule(19, arms=ARMS, seed=20261210)
        self.assertEqual(len(schedule), 19)
        self.assertEqual(schedule, build_williams_8x8_schedule(19, arms=ARMS, seed=20261210))

        ver = verify_williams_balance(schedule, arms=ARMS)
        self.assertTrue(ver["williams_balance_verified"])
        self.assertEqual(ver["full_blocks_count"], 2)
        self.assertEqual(ver["partial_tail_size"], 3)
        self.assertEqual(ver["partial_tail_block"]["query_count"], 3)
        self.assertTrue(ver["partial_tail_block"]["valid_permutations"])

        for arm in ARMS:
            self.assertEqual(ver["position_counts"][arm], [2] * 8)
            for nxt in ARMS:
                if nxt != arm:
                    self.assertEqual(ver["predecessor_pair_counts"][arm][nxt], 2)

        # Cyclic rotation balances positions, NOT ordered predecessor pairs -> MUST fail!
        cyclic = [list(ARMS[i % 8 :] + ARMS[: i % 8]) for i in range(16)]
        cyclic_ver = verify_williams_balance(cyclic, arms=ARMS)
        self.assertFalse(cyclic_ver["williams_balance_verified"])
        self.assertTrue(cyclic_ver["block_failures"])

    def test_pre_seal_live_vs_replay_detects_bf16_drift_and_aborts_on_bug(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            fx_exact = _make_synthetic_live_fixture(
                tmp / "exact", physics_q_count=100, energy_q_count=100, drift_boundary_query=False
            )
            self.assertIn(
                "final_top20_scores",
                fx_exact["payloads_by_domain"]["physics"]["queries"][0]["arms"]["static_100"],
            )
            self.assertIn(
                "final_top20_scores",
                fx_exact["payloads_by_domain"]["physics"]["queries"][0]["arms"]["qpaf_sa_100"],
            )
            rep_exact = verify_pre_seal_live_vs_replay(fx_exact["payloads_by_domain"], fx_exact["policy"])
            self.assertLessEqual(rep_exact["same_logit_recompute_max_diff"], 1e-12)
            self.assertFalse(rep_exact["systematic_abort"])
            self.assertTrue(rep_exact["replay_exact_policy_match"])
            self.assertEqual(rep_exact["total_routing_mismatches"], 0)
            self.assertEqual(rep_exact["total_top20_order_mismatches"], 0)

            # Small bf16 drift: 1/100 physics query flips at boundary (1% <= 1% abort threshold)
            # and gap diff = 1e-5 <= 1e-3 -> allowed, sets replay_exact_policy_match=False!
            fx_drift = _make_synthetic_live_fixture(
                tmp / "drift", physics_q_count=100, energy_q_count=100, drift_boundary_query=True
            )
            rep_drift = verify_pre_seal_live_vs_replay(fx_drift["payloads_by_domain"], fx_drift["policy"])
            self.assertFalse(rep_drift["systematic_abort"])
            self.assertFalse(rep_drift["replay_exact_policy_match"])
            self.assertEqual(rep_drift["total_routing_mismatches"], 1)
            self.assertEqual(rep_drift["total_top20_order_mismatches"], 1)
            self.assertEqual(
                rep_drift["by_domain_arm_policy"]["physics"]["static_router_tol"]["routing_mismatch_qids"],
                ["physics_q_000"],
            )

            # Check A hard abort: corrupt top-20 order of static_100 while logits stay unchanged.
            bad_check_a = json.loads(json.dumps(fx_exact["payloads_by_domain"]))
            r0 = bad_check_a["physics"]["queries"][0]["arms"]["static_100"]["ranked_top20"]
            r0[0], r0[1] = r0[1], r0[0]
            with self.assertRaises(ValueError):
                verify_pre_seal_live_vs_replay(bad_check_a, fx_exact["policy"])

            # Check A hard abort: perturb final_top20_scores by +1e-9 without altering ranked_top20 order.
            bad_score_diff = json.loads(json.dumps(fx_exact["payloads_by_domain"]))
            bad_score_diff["physics"]["queries"][0]["arms"]["static_100"]["final_top20_scores"][0] += 1e-9
            with self.assertRaisesRegex(ValueError, "Check A score recomputation diff"):
                verify_pre_seal_live_vs_replay(bad_score_diff, fx_exact["policy"])

            # Strict bool validation on `routed`: int `1` must raise ValueError rather than coercing via bool(1).
            bad_bool_live = json.loads(json.dumps(fx_exact["payloads_by_domain"]))
            bad_bool_live["physics"]["queries"][0]["arms"]["static_router_tol"]["routed"] = 1
            with self.assertRaisesRegex(ValueError, "must be a bool"):
                verify_pre_seal_live_vs_replay(bad_bool_live, fx_exact["policy"])

            bad_bool_path = tmp / "bad_bool_physics.json"
            bad_bool_path.write_bytes(json.dumps(bad_bool_live["physics"], sort_keys=True).encode("utf-8"))
            with self.assertRaisesRegex(ValueError, "must be a bool"):
                seal_live_predictions(
                    policy_path=fx_exact["policy_path"],
                    manifest_path=fx_exact["manifest_path"],
                    out_seal_path=tmp / "bad_bool.seal.json",
                    predictions_by_domain={
                        "physics": bad_bool_path,
                        "energy": fx_exact["pred_paths"]["energy"],
                    },
                )

            # Check B hard abort: gap bug (> 1e-3).
            bad_gap = json.loads(json.dumps(fx_exact["payloads_by_domain"]))
            bad_gap["physics"]["queries"][0]["arms"]["static_router_tol"]["gap"] += 5e-3
            with self.assertRaises(ValueError):
                verify_pre_seal_live_vs_replay(bad_gap, fx_exact["policy"])

            # Check B hard abort: > 1% routing mismatches (2/100 = 2%).
            bad_rate = json.loads(json.dumps(fx_drift["payloads_by_domain"]))
            tau_st_tol = fx_drift["policy"]["tau_tol"]["static"]["tau"]
            bad_rate["physics"]["queries"][1]["arms"]["static_0"]["gap"] = tau_st_tol - 4e-6
            bad_rate["physics"]["queries"][1]["arms"]["static_100"]["gap"] = tau_st_tol - 4e-6
            q1 = bad_rate["physics"]["queries"][1]["arms"]["static_router_tol"]
            q1["gap"] = tau_st_tol + 4e-6
            q1["routed"] = False
            with self.assertRaises(ValueError):
                verify_pre_seal_live_vs_replay(bad_rate, fx_drift["policy"])

    def test_two_tier_verdict_matrix_separate_latency_and_k1_domain_guards(self) -> None:
        def _c(
            *,
            self_st=(0.0, [-0.002, 0.002], 0.0, [-0.004, 0.004]),
            self_sa=(0.0, [-0.002, 0.002], 0.0, [-0.004, 0.004]),
            direct=(0.003, [0.001, 0.005], 0.005, [0.001, 0.009]),
            calls=(-0.10, [-0.15, -0.05]),
            lat=(-12.0, [-20.0, -4.0]),
        ) -> dict[str, Any]:
            return {
                "static_tol_vs_static_100": {
                    "ndcg10": {"mean": self_st[0], "ci95": list(self_st[1])},
                    "hit1": {"mean": self_st[2], "ci95": list(self_st[3])},
                },
                "qpaf_sa_tol_vs_qpaf_sa_100": {
                    "ndcg10": {"mean": self_sa[0], "ci95": list(self_sa[1])},
                    "hit1": {"mean": self_sa[2], "ci95": list(self_sa[3])},
                },
                "qpaf_sa_tol_vs_static_tol": {
                    "ndcg10": {"mean": direct[0], "ci95": list(direct[1])},
                    "hit1": {"mean": direct[2], "ci95": list(direct[3])},
                },
                "calls_qpaf_sa_tol_minus_static_tol": {"mean": calls[0], "ci95": list(calls[1])},
                "latency_ms_qpaf_sa_tol_minus_static_tol": {"mean": lat[0], "ci95": list(lat[1])},
            }

        ks_ok = {"physics": 6, "energy": 8}
        dom_ok = {"physics": _c(), "energy": _c()}

        # (i) All 4 + latency pass -> BOTH CONFIRMED.
        v_all = evaluate_router_verdicts(_c(), dom_ok, ks_ok)
        self.assertEqual(v_all["call_saving_verdict"], "CALL_SAVING_CONFIRMED")
        self.assertEqual(v_all["live_latency_verdict"], "LIVE_LATENCY_FASTER_CONFIRMED")
        self.assertTrue(v_all["raw_latency_faster"])
        self.assertFalse(v_all["k1_guard_triggered"])

        # (ii) CallsReduced passes, SelfRetain(qpaf_sa) fails -> CALL_SAVING_NOT_CONFIRMED.
        v_fail_self = evaluate_router_verdicts(
            _c(self_sa=(-0.004, [-0.007, -0.001], 0.0, [-0.004, 0.004])),
            dom_ok,
            ks_ok,
        )
        self.assertEqual(v_fail_self["call_saving_verdict"], "CALL_SAVING_NOT_CONFIRMED")
        self.assertFalse(v_fail_self["pooled_conditions"]["SelfRetain(qpaf_sa)"])

        # (iii) Fewer calls confirmed, BUT slower live latency -> CALL_SAVING_CONFIRMED & LIVE_LATENCY_FASTER_NOT_CONFIRMED.
        v_slow = evaluate_router_verdicts(
            _c(lat=(15.0, [5.0, 25.0])),
            dom_ok,
            ks_ok,
        )
        self.assertEqual(v_slow["call_saving_verdict"], "CALL_SAVING_CONFIRMED")
        self.assertEqual(v_slow["live_latency_verdict"], "LIVE_LATENCY_FASTER_NOT_CONFIRMED")
        self.assertFalse(v_slow["raw_latency_faster"])

        # (iv) Raw latency is faster, DirectNI fails -> LIVE_LATENCY_FASTER_NOT_CONFIRMED with raw_latency_faster=True.
        v_raw_fast = evaluate_router_verdicts(
            _c(direct=(-0.004, [-0.008, 0.0], 0.0, [-0.004, 0.004]), lat=(-8.0, [-14.0, -2.0])),
            dom_ok,
            ks_ok,
        )
        self.assertTrue(v_raw_fast["raw_latency_faster"])
        self.assertEqual(v_raw_fast["live_latency_verdict"], "LIVE_LATENCY_FASTER_NOT_CONFIRMED")

        # (v) Single-cluster domain K_physics = 1:
        # Check stratified_cluster_bootstrap sets physics variance contribution to exact 0.0.
        qrels_k1 = {f"pq{i}": {"p0": 1.0} for i in range(4)}
        p2d_k1 = {"p0": "single_shared_doc"}
        clusters_k1 = build_connected_doc_clusters(["pq0", "pq1", "pq2", "pq3"], qrels_k1, p2d_k1)
        self.assertEqual(len(clusters_k1), 1)
        boot_k1 = stratified_cluster_bootstrap(
            {"physics": {f"pq{i}": 0.1 * i for i in range(4)}, "energy": {"eq0": 0.1, "eq1": 0.3, "eq2": 0.2}},
            {"physics": clusters_k1, "energy": [["eq0"], ["eq1"], ["eq2"]]},
            draws=500,
            seed=20261209,
        )
        self.assertEqual(boot_k1["single_cluster_domains"], ["physics"])
        self.assertEqual(boot_k1["variance_contributions"]["physics"], 0.0)
        self.assertEqual(boot_k1["per_domain"]["physics"]["bootstrap_var"], 0.0)

        # K_physics = 1 and K_energy = 8: pooled passes conditionally, but energy (K > 1) fails CallsReduced -> CONDITIONAL!
        v_cond = evaluate_router_verdicts(
            _c(),
            {
                "physics": _c(),
                "energy": _c(calls=(0.02, [-0.02, 0.06])),
            },
            {"physics": 1, "energy": 8},
        )
        self.assertTrue(v_cond["k1_guard_triggered"])
        self.assertEqual(v_cond["call_saving_verdict"], "CONDITIONAL_ON_SINGLE_CLUSTER_DOMAIN")
        self.assertEqual(v_cond["live_latency_verdict"], "LIVE_LATENCY_FASTER_CONFIRMED")

        # (vi) Both domains collapse (K=1, K=1) -> DEGENERATE_CLUSTERS_NO_VARIANCE.
        v_deg = evaluate_router_verdicts(_c(), dom_ok, {"physics": 1, "energy": 1})
        self.assertEqual(v_deg["call_saving_verdict"], "DEGENERATE_CLUSTERS_NO_VARIANCE")
        self.assertEqual(v_deg["live_latency_verdict"], "DEGENERATE_CLUSTERS_NO_VARIANCE")

    def test_per_domain_matched_quota_replay_omits_live_latency_and_uses_dev_rate_actual(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            fx = _make_synthetic_live_fixture(
                tmp,
                physics_q_count=10,
                energy_q_count=12,
                tau_25_static=0.25,
                tau_25_qpaf=0.25,
                tau_tol_static=0.50,
                tau_tol_qpaf=0.35,
                dev_rate_25_static=0.21,
                dev_rate_25_qpaf=0.24,
            )
            seal_path = tmp / "live-predictions.seal.json"
            seal = seal_live_predictions(
                policy_path=fx["policy_path"],
                manifest_path=fx["manifest_path"],
                out_seal_path=seal_path,
                predictions_by_domain=fx["pred_paths"],
            )
            self.assertIs(seal["qrels_read"], False)
            self.assertTrue(seal["williams_balance_verified"])

            out_path = tmp / "live-results.json"
            res = open_live_results(
                seal_path=seal_path,
                policy_path=fx["policy_path"],
                manifest_path=fx["manifest_path"],
                predictions_by_domain=fx["pred_paths"],
                qrels_cache_dir=tmp / "_qrels_dl",
                out_path=out_path,
                page_to_doc_by_domain=fx["page_to_doc_by_domain"],
                require_committed_seal=False,
                qrels_downloader=lambda specs, cache_dir: fx["qrels_parquet_paths"],
                draws=400,
                mc_draws=200,
                seed=20261209,
            )
            _assert_no_forbidden_keys(res)

            # Check per-domain matched budget B_d = min(calls_static,d, calls_qpaf,d).
            # In physics: gap_st = 0.10 + 0.06*i < 0.50 -> 7 calls; gap_sa = 0.20 + 0.06*i < 0.35 -> 3 calls -> B_phys = 3.
            # In energy: gap_st = 0.40 + 0.06*i < 0.50 -> 2 calls; gap_sa = 0.15 + 0.06*i < 0.35 -> 4 calls -> B_ener = 2.
            tol_replay = res["replay_matched_budget"]["tau_tol"]
            self.assertEqual(tol_replay["quotas_by_domain"], {"physics": 3, "energy": 2})
            self.assertEqual(tol_replay["per_domain"]["physics"]["static"]["routed_count"], 3)
            self.assertEqual(tol_replay["per_domain"]["physics"]["qpaf_sa"]["routed_count"], 3)
            self.assertEqual(tol_replay["per_domain"]["energy"]["static"]["routed_count"], 2)
            self.assertEqual(tol_replay["per_domain"]["energy"]["qpaf_sa"]["routed_count"], 2)
            self.assertEqual(tol_replay["random_baseline"]["quotas_by_domain"], {"physics": 3, "energy": 2})

            # Every replay section MUST omit live latency and explicitly mark replay_only_no_live_latency.
            forbidden_latency_keys = {"mean_ms", "p50_ms", "p95_ms", "gpu_s_per_1000q", "l4_usd_per_1000q"}
            for section_name in ("replay_matched_budget", "replay_budget_grid", "replay_vidoseek_transfer"):
                section = res[section_name]
                for entry in section.values():
                    self.assertIsNone(entry["live_latency_ms"])
                    self.assertEqual(entry["latency_note"], "replay_only_no_live_latency")
                    self.assertFalse(forbidden_latency_keys & set(entry.keys()))

            # Check tau_25pct shift uses dev_rate_actual (0.21 / 0.24), NOT nominal 0.25!
            shift_st = res["tau_25pct_call_rate_shift"]["static"]
            self.assertAlmostEqual(shift_st["dev_rate_actual"], 0.21)
            pooled_rate_st = res["live_arms"]["pooled"]["static_router_25pct"]["call_rate"]
            self.assertAlmostEqual(shift_st["pooled"]["shift_pp"], 100.0 * (pooled_rate_st - 0.21))

    def test_open_never_calls_downloader_if_seal_uncommitted_or_hash_mismatches(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_root = Path(tmpdir)
            subprocess.run(["git", "init"], cwd=repo_root, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo_root, check=True, capture_output=True)
            subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo_root, check=True, capture_output=True)

            fx = _make_synthetic_live_fixture(repo_root, physics_q_count=8, energy_q_count=8)
            seal_path = repo_root / "live-predictions.seal.json"
            seal_live_predictions(
                policy_path=fx["policy_path"],
                manifest_path=fx["manifest_path"],
                out_seal_path=seal_path,
                predictions_by_domain=fx["pred_paths"],
            )

            # Commit policy & manifest so only seal is uncommitted.
            subprocess.run(
                ["git", "add", fx["policy_path"].name, fx["manifest_path"].name],
                cwd=repo_root,
                check=True,
                capture_output=True,
            )
            subprocess.run(["git", "commit", "-m", "base"], cwd=repo_root, check=True, capture_output=True)

            class _SpyDownloader:
                def __init__(self) -> None:
                    self.call_count = 0

                def __call__(self, specs: dict[str, Any], cache_dir: Path) -> dict[str, list[Path]]:
                    self.call_count += 1
                    return fx["qrels_parquet_paths"]

            spy = _SpyDownloader()
            out_path = repo_root / "live-results.json"

            # (A) Seal uncommitted -> MUST fail BEFORE calling downloader!
            with self.assertRaises(ValueError):
                open_live_results(
                    seal_path=seal_path,
                    policy_path=fx["policy_path"],
                    manifest_path=fx["manifest_path"],
                    predictions_by_domain=fx["pred_paths"],
                    qrels_cache_dir=repo_root / "_qrels_dl",
                    out_path=out_path,
                    repo_root=repo_root,
                    page_to_doc_by_domain=fx["page_to_doc_by_domain"],
                    require_committed_seal=True,
                    qrels_downloader=spy,
                    draws=200,
                    mc_draws=100,
                )
            self.assertEqual(spy.call_count, 0)

            # Commit seal to HEAD.
            subprocess.run(["git", "add", seal_path.name], cwd=repo_root, check=True, capture_output=True)
            subprocess.run(["git", "commit", "-m", "seal"], cwd=repo_root, check=True, capture_output=True)

            # (B) Tamper 1 byte of physics predictions -> hash mismatch -> spy.call_count stays 0!
            orig_bytes = fx["pred_paths"]["physics"].read_bytes()
            fx["pred_paths"]["physics"].write_bytes(orig_bytes[:-1] + b" ")
            with self.assertRaises(ValueError):
                open_live_results(
                    seal_path=seal_path,
                    policy_path=fx["policy_path"],
                    manifest_path=fx["manifest_path"],
                    predictions_by_domain=fx["pred_paths"],
                    qrels_cache_dir=repo_root / "_qrels_dl",
                    out_path=out_path,
                    repo_root=repo_root,
                    page_to_doc_by_domain=fx["page_to_doc_by_domain"],
                    require_committed_seal=True,
                    qrels_downloader=spy,
                    draws=200,
                    mc_draws=100,
                )
            self.assertEqual(spy.call_count, 0)
            fx["pred_paths"]["physics"].write_bytes(orig_bytes)

            # (C) Valid committed seal + exact hashes -> downloads ONCE and writes create-once!
            res = open_live_results(
                seal_path=seal_path,
                policy_path=fx["policy_path"],
                manifest_path=fx["manifest_path"],
                predictions_by_domain=fx["pred_paths"],
                qrels_cache_dir=repo_root / "_qrels_dl",
                out_path=out_path,
                repo_root=repo_root,
                page_to_doc_by_domain=fx["page_to_doc_by_domain"],
                require_committed_seal=True,
                qrels_downloader=spy,
                draws=200,
                mc_draws=100,
            )
            self.assertEqual(spy.call_count, 1)
            self.assertLess(res["sealed_utc"], res["opened_utc"])

            # (D) Re-opening existing out_path fails create-once WITHOUT calling downloader!
            with self.assertRaises(FileExistsError):
                open_live_results(
                    seal_path=seal_path,
                    policy_path=fx["policy_path"],
                    manifest_path=fx["manifest_path"],
                    predictions_by_domain=fx["pred_paths"],
                    qrels_cache_dir=repo_root / "_qrels_dl",
                    out_path=out_path,
                    repo_root=repo_root,
                    page_to_doc_by_domain=fx["page_to_doc_by_domain"],
                    require_committed_seal=True,
                    qrels_downloader=spy,
                    draws=200,
                    mc_draws=100,
                )
            self.assertEqual(spy.call_count, 1)

    def test_open_fresh_clone_bootstrap_inputs_recompute_ci_without_cache_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            cache_dir = root / "temp_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            out_dir = root / "committed_evidence"
            out_dir.mkdir(parents=True, exist_ok=True)

            fx = _make_synthetic_live_fixture(cache_dir, physics_q_count=10, energy_q_count=12)
            seal_path = out_dir / "live-predictions.seal.json"
            seal_live_predictions(
                policy_path=fx["policy_path"],
                manifest_path=fx["manifest_path"],
                out_seal_path=seal_path,
                predictions_by_domain=fx["pred_paths"],
            )
            out_path = out_dir / "live-results.json"
            open_live_results(
                seal_path=seal_path,
                policy_path=fx["policy_path"],
                manifest_path=fx["manifest_path"],
                predictions_by_domain=fx["pred_paths"],
                qrels_cache_dir=cache_dir / "_qrels_dl",
                out_path=out_path,
                page_to_doc_by_domain=fx["page_to_doc_by_domain"],
                require_committed_seal=False,
                qrels_downloader=lambda specs, dl_dir: fx["qrels_parquet_paths"],
                draws=10_000,
                mc_draws=500,
                seed=20261209,
            )

            # Delete ALL raw predictions, logits, and qrels parquets (simulate fresh clone with ZERO .cache/).
            shutil.rmtree(cache_dir)
            self.assertFalse(cache_dir.exists())

            loaded = json.loads(out_path.read_bytes().decode("utf-8"))
            bi = loaded["bootstrap_inputs"]
            clusters = bi["clusters"]
            pq_live = bi["per_query_live"]

            # Recompute all 5 primary tau_tol contrasts solely from bootstrap_inputs.
            recomputed_contrasts: dict[str, Any] = {}
            recomputed_per_domain: dict[str, dict[str, Any]] = {"physics": {}, "energy": {}}

            def _boot_diff(left_arm: str, right_arm: str, field: str) -> dict[str, Any]:
                vals = {
                    d: {
                        qid: float(pq_live[d][left_arm][qid][field]) - float(pq_live[d][right_arm][qid][field])
                        for qid in pq_live[d][left_arm]
                    }
                    for d in ("physics", "energy")
                }
                return stratified_cluster_bootstrap(vals, clusters, draws=10_000, seed=20261209)

            b_self_st_n = _boot_diff("static_router_tol", "static_100", "ndcg10")
            b_self_st_h = _boot_diff("static_router_tol", "static_100", "hit1")
            b_self_sa_n = _boot_diff("qpaf_sa_router_tol", "qpaf_sa_100", "ndcg10")
            b_self_sa_h = _boot_diff("qpaf_sa_router_tol", "qpaf_sa_100", "hit1")
            b_dir_n = _boot_diff("qpaf_sa_router_tol", "static_router_tol", "ndcg10")
            b_dir_h = _boot_diff("qpaf_sa_router_tol", "static_router_tol", "hit1")
            b_calls = _boot_diff("qpaf_sa_router_tol", "static_router_tol", "routed")
            b_ms = _boot_diff("qpaf_sa_router_tol", "static_router_tol", "ms")

            stored_c = loaded["live_contrasts"]["tau_tol"]
            for key, boot_obj in (
                ("calls_qpaf_sa_tol_minus_static_tol", b_calls),
                ("latency_ms_qpaf_sa_tol_minus_static_tol", b_ms),
            ):
                for scope in ("pooled", "macro2"):
                    self.assertAlmostEqual(boot_obj[scope]["mean"], stored_c[scope][key]["mean"], places=12)
                    self.assertAlmostEqual(boot_obj[scope]["ci95"][0], stored_c[scope][key]["ci95"][0], places=12)
                    self.assertAlmostEqual(boot_obj[scope]["ci95"][1], stored_c[scope][key]["ci95"][1], places=12)

            for scope in ("pooled", "macro2"):
                recomputed_contrasts[scope] = {
                    "static_tol_vs_static_100": {"ndcg10": b_self_st_n[scope], "hit1": b_self_st_h[scope]},
                    "qpaf_sa_tol_vs_qpaf_sa_100": {"ndcg10": b_self_sa_n[scope], "hit1": b_self_sa_h[scope]},
                    "qpaf_sa_tol_vs_static_tol": {"ndcg10": b_dir_n[scope], "hit1": b_dir_h[scope]},
                    "calls_qpaf_sa_tol_minus_static_tol": b_calls[scope],
                    "latency_ms_qpaf_sa_tol_minus_static_tol": b_ms[scope],
                }
            for d in ("physics", "energy"):
                recomputed_per_domain[d] = {
                    "static_tol_vs_static_100": {"ndcg10": b_self_st_n["per_domain"][d], "hit1": b_self_st_h["per_domain"][d]},
                    "qpaf_sa_tol_vs_qpaf_sa_100": {"ndcg10": b_self_sa_n["per_domain"][d], "hit1": b_self_sa_h["per_domain"][d]},
                    "qpaf_sa_tol_vs_static_tol": {"ndcg10": b_dir_n["per_domain"][d], "hit1": b_dir_h["per_domain"][d]},
                    "calls_qpaf_sa_tol_minus_static_tol": b_calls["per_domain"][d],
                    "latency_ms_qpaf_sa_tol_minus_static_tol": b_ms["per_domain"][d],
                }

            verdicts = evaluate_router_verdicts(
                recomputed_contrasts["pooled"],
                recomputed_per_domain,
                {d: len(clusters[d]) for d in ("physics", "energy")},
            )
            self.assertEqual(verdicts["call_saving_verdict"], loaded["verdicts"]["call_saving_verdict"])
            self.assertEqual(verdicts["live_latency_verdict"], loaded["verdicts"]["live_latency_verdict"])

            # Verify matched-budget replay CI recomputation from bootstrap_inputs matches <= 1e-12 and omits ms!
            mb_tol = bi["per_query_replay"]["matched_budget"]["tau_tol"]["per_domain"]
            for d in ("physics", "energy"):
                for fam in ("static", "qpaf_sa"):
                    for qrec in mb_tol[d][fam].values():
                        self.assertNotIn("ms", qrec)
                        self.assertNotIn("live_latency_ms", qrec)
            mb_boot_n = stratified_cluster_bootstrap(
                {
                    d: {
                        q: float(mb_tol[d]["qpaf_sa"][q]["ndcg10"]) - float(mb_tol[d]["static"][q]["ndcg10"])
                        for q in mb_tol[d]["static"]
                    }
                    for d in ("physics", "energy")
                },
                clusters,
                draws=10_000,
                seed=20261209,
            )
            stored_mb = loaded["replay_matched_budget"]["tau_tol"]["contrast_qpaf_sa_minus_static"]["ndcg10"]
            self.assertAlmostEqual(mb_boot_n["pooled"]["ci95"][0], stored_mb["pooled"]["ci95"][0], places=12)
            self.assertAlmostEqual(mb_boot_n["pooled"]["ci95"][1], stored_mb["pooled"]["ci95"][1], places=12)

            # Also verify paired `contrast_vs_random` CI95 recomputes solely from bootstrap_inputs <= 1e-12.
            mb_quotas = bi["per_query_replay"]["matched_budget"]["tau_tol"]["quotas_by_domain"]
            recomp_vs_rand = paired_router_vs_random_bootstrap(
                {d: {q: float(mb_tol[d]["qpaf_sa"][q]["ndcg10"]) for q in mb_tol[d]["qpaf_sa"]} for d in ("physics", "energy")},
                {d: {q: float(pq_live[d]["qpaf_sa_0"][q]["ndcg10"]) for q in mb_tol[d]["qpaf_sa"]} for d in ("physics", "energy")},
                {d: {q: float(pq_live[d]["qpaf_sa_100"][q]["ndcg10"]) for q in mb_tol[d]["qpaf_sa"]} for d in ("physics", "energy")},
                mb_quotas,
                clusters,
                draws=10_000,
                seed=20261209,
            )
            stored_vs_rand = loaded["replay_matched_budget"]["tau_tol"]["contrast_vs_random"]["qpaf_sa"]["ndcg10"]
            self.assertAlmostEqual(recomp_vs_rand["pooled"]["mean"], stored_vs_rand["pooled"]["mean"], places=12)
            self.assertAlmostEqual(recomp_vs_rand["pooled"]["ci95"][0], stored_vs_rand["pooled"]["ci95"][0], places=12)
            self.assertAlmostEqual(recomp_vs_rand["pooled"]["ci95"][1], stored_vs_rand["pooled"]["ci95"][1], places=12)
            for edge_pct in ("0pct", "100pct"):
                edge_rand = loaded["replay_budget_grid"][edge_pct]["contrast_vs_random"]["qpaf_sa"]["ndcg10"]
                self.assertEqual(edge_rand["pooled"]["mean"], 0.0)
                self.assertEqual(edge_rand["pooled"]["ci95"], [0.0, 0.0])


def _make_modal_stub(*, is_local: bool = False):
    """Build a minimal `modal` module stub matching Modal 1.5.5 decorator & Volume APIs."""
    import types

    stub = types.ModuleType("modal")
    stub.is_local = lambda: is_local

    class _StubImage:
        @classmethod
        def debian_slim(cls, python_version: str = "3.11"):
            return cls()

        def pip_install_from_requirements(self, path: str):
            return self

        def pip_install(self, *packages: str):
            return self

        def env(self, mapping: dict[str, str]):
            return self

        def add_local_dir(self, local_path: str, remote_path: str, ignore: list[str] | None = None):
            return self

        def add_local_file(self, local_path: str, remote_path: str):
            return self

    class _StubVolume:
        @classmethod
        def from_name(cls, name: str):
            inst = cls()
            inst.name = name
            inst.read_only = False
            return inst

        def with_mount_options(self, *, read_only: bool = False):
            clone = _StubVolume()
            clone.name = self.name
            clone.read_only = read_only
            return clone

    class _StubApp:
        def __init__(self, name: str):
            self.name = name
            self.app_id = f"ap-stub-{name}"
            self.functions: dict[str, dict[str, Any]] = {}

        def function(self, **kwargs: Any):
            def _decorator(fn):
                self.functions[fn.__name__] = kwargs
                return fn

            return _decorator

        def local_entrypoint(self):
            def _decorator(fn):
                return fn

            return _decorator

    stub.Image = _StubImage
    stub.Volume = _StubVolume
    stub.App = _StubApp
    return stub


def _import_modal_live_router(*, is_local: bool = False):
    """Import `modal_live_router` using a stubbed `modal` module."""
    import importlib
    from unittest.mock import patch

    sys.modules.pop("modal_live_router", None)
    with patch.dict(sys.modules, {"modal": _make_modal_stub(is_local=is_local)}):
        return importlib.import_module("modal_live_router")


def _find_venv_python(start: Path) -> Path | None:
    """Locate `.venv` Python interpreter across the worktree or parent checkout."""
    for base in (start, *start.parents):
        for rel in (Path(".venv/Scripts/python.exe"), Path(".venv/bin/python")):
            cand = base / rel
            if cand.is_file():
                return cand
    return None


class TestModalLiveWorkerAndEscrow(unittest.TestCase):
    """Task 3: Escrow budget ledger, pure-stdlib Modal import isolation, corpus filter & shard merge."""

    def test_escrow_reserves_concurrent_shards_blocks_over_4p80_and_reconciles_timeout(self) -> None:
        mod = _import_modal_live_router(is_local=False)

        self.assertAlmostEqual(mod.CAP_USD, 4.80, places=12)
        self.assertAlmostEqual(mod.L4_RATE_USD_PER_S, 0.000206, places=12)
        self.assertEqual(mod.SHARD_TIMEOUT_SECONDS, 3600)
        self.assertEqual(mod.OVERHEAD_BUFFER_SECONDS, 120)

        with tempfile.TemporaryDirectory() as tmpdir:
            ledger_path = Path(tmpdir) / "budget-ledger.json"

            # Reserve 3 physics shards: 3 * (3600 + 120) * 0.000206 = $2.29896 <= $4.80.
            phys_res = mod.reserve_shard_batch(
                ledger_path,
                domain_slug="physics",
                shard_ids=[0, 1, 2],
            )
            self.assertEqual(len(phys_res), 3)
            ledger_1 = json.loads(ledger_path.read_text(encoding="utf-8"))
            _assert_no_forbidden_keys(ledger_1)
            self.assertIs(ledger_1["qrels_read"], False)
            self.assertAlmostEqual(ledger_1["entries"][0]["reserved_seconds"], 3720.0, places=12)
            self.assertAlmostEqual(ledger_1["entries"][0]["reserved_usd"], 0.76632, places=12)
            self.assertAlmostEqual(ledger_1["active_reserved_usd"], 2.29896, places=12)
            self.assertAlmostEqual(ledger_1["reconciled_usd"], 0.0, places=12)
            self.assertAlmostEqual(ledger_1["billed_usd"], 0.0, places=12)
            self.assertEqual([e["status"] for e in ledger_1["entries"]], ["reserved"] * 3)

            # Attempting 4 more concurrent shards pushes worst-case to 7 * $0.76632 = $5.36424 > $4.80 -> BLOCK!
            with self.assertRaises(RuntimeError):
                mod.reserve_shard_batch(
                    ledger_path,
                    domain_slug="energy",
                    shard_ids=[0, 1, 2, 3],
                )
            ledger_after_block = json.loads(ledger_path.read_text(encoding="utf-8"))
            self.assertEqual(len(ledger_after_block["entries"]), 3)
            self.assertAlmostEqual(ledger_after_block["active_reserved_usd"], 2.29896, places=12)

            # Reserving 3 energy shards concurrently is allowed: 6 * $0.76632 = $4.59792 <= $4.80.
            ener_res = mod.reserve_shard_batch(
                ledger_path,
                domain_slug="energy",
                shard_ids=[0, 1, 2],
            )
            self.assertEqual(len(ener_res), 3)
            ledger_2 = json.loads(ledger_path.read_text(encoding="utf-8"))
            self.assertAlmostEqual(ledger_2["active_reserved_usd"], 4.59792, places=12)

            # Reconcile completed physics shard 0: bills max(container_wall_s, local_wall_s) = 525.0s.
            mod.reconcile_shard_entry(
                ledger_path,
                phys_res[0],
                status="completed",
                app_id="ap-phys",
                function_call_id="fc-p0",
                container_wall_s=500.0,
                local_wall_s=525.0,
            )
            # Reconcile completed physics shard 1: bills max(540.0, 510.0) = 540.0s.
            mod.reconcile_shard_entry(
                ledger_path,
                phys_res[1],
                status="completed",
                app_id="ap-phys",
                function_call_id="fc-p1",
                container_wall_s=540.0,
                local_wall_s=510.0,
            )
            # Reconcile timeout/cancelled physics shard 2: MUST bill FULL reserved 3720.0s ($0.76632)!
            mod.reconcile_shard_entry(
                ledger_path,
                phys_res[2],
                status="timeout_or_cancelled",
                app_id="ap-phys",
                function_call_id="fc-p2",
                container_wall_s=None,
                local_wall_s=2410.0,
            )
            # Reconcile all 3 energy shards as completed.
            for idx, rid in enumerate(ener_res):
                mod.reconcile_shard_entry(
                    ledger_path,
                    rid,
                    status="completed",
                    app_id="ap-ener",
                    function_call_id=f"fc-e{idx}",
                    container_wall_s=510.0 + idx,
                    local_wall_s=530.0 + idx,
                )

            final_ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
            expected_gpu_s = 525.0 + 540.0 + 3720.0 + 530.0 + 531.0 + 532.0
            expected_usd = expected_gpu_s * 0.000206
            self.assertAlmostEqual(final_ledger["active_reserved_usd"], 0.0, places=12)
            self.assertAlmostEqual(final_ledger["reconciled_gpu_seconds"], expected_gpu_s, places=12)
            self.assertAlmostEqual(final_ledger["reconciled_usd"], expected_usd, places=12)
            self.assertAlmostEqual(final_ledger["billed_usd"], expected_usd, places=12)
            self.assertLessEqual(final_ledger["billed_usd"], 4.80)

            p2_entry = final_ledger["entries"][2]
            self.assertEqual(p2_entry["status"], "timeout_or_cancelled")
            self.assertAlmostEqual(p2_entry["billed_gpu_seconds"], 3720.0, places=12)
            self.assertAlmostEqual(p2_entry["billed_usd"], 0.76632, places=12)

            # Invalid status, missing ID, double reconciliation, or missing wall_s on completed must fail.
            with self.assertRaises(ValueError):
                mod.reconcile_shard_entry(
                    ledger_path,
                    phys_res[0],
                    status="completed",
                    app_id="ap-phys",
                    function_call_id="fc-p0",
                    container_wall_s=10.0,
                    local_wall_s=10.0,
                )
            with self.assertRaises(ValueError):
                mod.reconcile_shard_entry(
                    ledger_path,
                    "missing-res-id",
                    status="completed",
                    app_id="a",
                    function_call_id="f",
                    container_wall_s=1.0,
                    local_wall_s=1.0,
                )
            extra_res = mod.reserve_shard_batch(
                ledger_path, domain_slug="extra", shard_ids=[0], timeout_s=100, overhead_s=10
            )
            with self.assertRaises(ValueError):
                mod.reconcile_shard_entry(
                    ledger_path,
                    extra_res[0],
                    status="completed",
                    app_id="a",
                    function_call_id="f",
                    container_wall_s=None,
                    local_wall_s=5.0,
                )
            with self.assertRaises(ValueError):
                mod.reconcile_shard_entry(
                    ledger_path,
                    extra_res[0],
                    status="bogus_status",
                    app_id="a",
                    function_call_id="f",
                    container_wall_s=5.0,
                    local_wall_s=5.0,
                )

    def test_modal_live_worker_imports_cleanly_at_isolated_root_and_in_venv(self) -> None:
        from unittest.mock import patch
        import ast
        import importlib.util

        worker_src = EVIDENCE_DIR / "modal_live_router.py"
        self.assertTrue(worker_src.is_file(), f"Missing worker file: {worker_src}")

        # 1. Verify top-level imports are strictly pure stdlib + `modal` ONLY (Pre-Flight Ruling).
        tree = ast.parse(worker_src.read_text(encoding="utf-8"), filename=str(worker_src))
        allowed_top = sys.stdlib_module_names | {"modal"}
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    self.assertIn(root_mod, allowed_top, f"Disallowed top-level import: {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.module is not None:
                    root_mod = node.module.split(".")[0]
                    self.assertIn(root_mod, allowed_top, f"Disallowed top-level import from: {node.module}")

        # 2. Isolated /root/ import without local repo or sibling modules (`modal.is_local() == False`).
        with tempfile.TemporaryDirectory() as tmpdir:
            isolated_dir = Path(tmpdir)
            isolated_worker = isolated_dir / "modal_live_router.py"
            shutil.copy2(worker_src, isolated_worker)

            stub = _make_modal_stub(is_local=False)
            cleaned_path = [
                p for p in sys.path if Path(p or ".").resolve() != EVIDENCE_DIR.resolve()
            ]
            spec = importlib.util.spec_from_file_location("_isolated_modal_live_router", isolated_worker)
            self.assertIsNotNone(spec)
            module = importlib.util.module_from_spec(spec)
            with (
                patch.dict(sys.modules, {"modal": stub}),
                patch.object(sys, "path", [str(isolated_dir), *cleaned_path]),
            ):
                spec.loader.exec_module(module)

            self.assertTrue(hasattr(module, "app"))
            self.assertIn("execute_live_shard", module.app.functions)
            fn_cfg = module.app.functions["execute_live_shard"]
            self.assertEqual(fn_cfg.get("gpu"), "L4")
            self.assertEqual(fn_cfg.get("cpu"), 4)
            self.assertEqual(fn_cfg.get("memory"), 16384)
            self.assertEqual(fn_cfg.get("timeout"), 3600)
            self.assertEqual(fn_cfg.get("retries"), 0)
            self.assertEqual(fn_cfg.get("max_containers"), 3)
            self.assertIn("/jev", fn_cfg.get("volumes", {}))
            self.assertTrue(getattr(fn_cfg["volumes"]["/jev"], "read_only", False))

        # 3. Real `.venv` import check (real `modal`, zero numpy/torch installed).
        venv_python = _find_venv_python(EVIDENCE_DIR)
        if venv_python is None:
            self.skipTest("Gitignored .venv Python interpreter not present in fresh clone")
        proc = subprocess.run(
            [
                str(venv_python),
                "-c",
                (
                    "import sys; "
                    f"sys.path.insert(0, {str(EVIDENCE_DIR)!r}); "
                    "import modal_live_router as m; "
                    "from router_math import ARMS, build_williams_8x8_schedule; "
                    "sched = m.dispatch_domain_schedule("
                    "[{'query_id': f'q{i}', 'query': f'Question {i}?', 'language': 'english'} for i in range(8)], "
                    "shards=3, seed=20261210); "
                    "assert len(sched) == 3 and sum(len(s) for s in sched) == 8; "
                    "assert m.CAP_USD == 4.80; "
                    "print('MODAL_VENV_IMPORTS_OK')"
                ),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f".venv import failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertIn("MODAL_VENV_IMPORTS_OK", proc.stdout)

    def test_corpus_filter_enforces_excluded_doc_ids_and_allowed_page_ids_sha256(self) -> None:
        mod = _import_modal_live_router(is_local=False)

        raw_pages = [
            {"corpus_id": "p_excl_1", "doc_id": "Excl_Doc.pdf", "markdown": "excluded 1"},
            {"corpus_id": "p_\u00e9", "doc_id": "Doc_B.pdf", "markdown": "kept accent"},
            {"corpus_id": "p_10", "doc_id": "Doc_A.pdf", "markdown": "kept 10"},
            {"corpus_id": "p_excl_2", "doc_id": "Excl_Doc.pdf", "markdown": "excluded 2"},
            {"corpus_id": "p_2", "doc_id": "Doc_A.pdf", "markdown": "kept 2"},
        ]
        kept_ids = ["p_10", "p_2", "p_\u00e9"]  # UTF-8 ascending order
        expected_sha = compute_allowed_page_ids_sha256(kept_ids)

        kept = mod.filter_and_verify_corpus_pages(
            raw_pages,
            excluded_doc_ids=["Excl_Doc.pdf"],
            expected_pages=3,
            allowed_page_ids_sha256=expected_sha,
        )
        self.assertEqual([r["corpus_id"] for r in kept], kept_ids)

        # Wrong expected_pages count -> ValueError.
        with self.assertRaises(ValueError):
            mod.filter_and_verify_corpus_pages(
                raw_pages,
                excluded_doc_ids=["Excl_Doc.pdf"],
                expected_pages=5,
                allowed_page_ids_sha256=expected_sha,
            )

        # Unfiltered SHA-256 or mismatched SHA-256 -> ValueError.
        unfiltered_sha = compute_allowed_page_ids_sha256([r["corpus_id"] for r in raw_pages])
        with self.assertRaises(ValueError):
            mod.filter_and_verify_corpus_pages(
                raw_pages,
                excluded_doc_ids=["Excl_Doc.pdf"],
                expected_pages=3,
                allowed_page_ids_sha256=unfiltered_sha,
            )

        # Duplicate corpus_id -> ValueError.
        with self.assertRaises(ValueError):
            mod.filter_and_verify_corpus_pages(
                [*raw_pages, {"corpus_id": "p_2", "doc_id": "Doc_C.pdf", "markdown": "dup"}],
                excluded_doc_ids=["Excl_Doc.pdf"],
                expected_pages=3,
                allowed_page_ids_sha256=expected_sha,
            )

        # Forbidden key inside corpus row -> ValueError.
        with self.assertRaises(ValueError):
            mod.filter_and_verify_corpus_pages(
                [{**raw_pages[1], "summary": "leak"}],
                excluded_doc_ids=[],
                expected_pages=1,
                allowed_page_ids_sha256=compute_allowed_page_ids_sha256(["p_\u00e9"]),
            )

    def test_shard_dispatch_preserves_domain_level_williams_order_on_merge(self) -> None:
        mod = _import_modal_live_router(is_local=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            fx = _make_synthetic_live_fixture(Path(tmpdir), physics_q_count=19, energy_q_count=8)
            manifest_sub = fx["manifest"]["subsets"]["physics"]
            policy_bytes = fx["policy_path"].read_bytes()
            policy_sha = hashlib.sha256(policy_bytes).hexdigest()
            expected_qids = [q["query_id"] for q in manifest_sub["queries"]]

            # Dispatch 19 queries across 3 shards in canonical manifest order.
            sharded = mod.dispatch_domain_schedule(manifest_sub["queries"], shards=3, seed=20261210)
            self.assertEqual(len(sharded), 3)
            self.assertEqual([len(s) for s in sharded], [7, 6, 6])

            # Reconstruct full-domain schedule and confirm bit-for-bit match with router_math.
            by_idx = {item["manifest_index"]: item for shard in sharded for item in shard}
            self.assertEqual(sorted(by_idx.keys()), list(range(19)))
            full_orders = [by_idx[i]["arm_order"] for i in range(19)]
            self.assertEqual(full_orders, build_williams_8x8_schedule(19, arms=ARMS, seed=20261210))

            # Build 3 synthetic shard results matching fixture query payloads & scrambled completion order.
            base_payload = fx["payloads_by_domain"]["physics"]
            page_ids = sorted(base_payload["page_to_doc"].keys(), key=lambda p: p.encode("utf-8"))
            qrec_by_qid = {q["query_id"]: q for q in base_payload["queries"]}

            shard_dicts: list[dict[str, Any]] = []
            for s_idx, shard_sched in enumerate(sharded):
                shard_queries = []
                for item in shard_sched:
                    qrec = json.loads(json.dumps(qrec_by_qid[item["query_id"]]))
                    self.assertEqual(qrec["arm_order"], item["arm_order"])
                    shard_queries.append(qrec)
                shard_dicts.append(
                    {
                        "schema_version": "1.0",
                        "qrels_read": False,
                        "slug": "physics",
                        "domain": manifest_sub["dataset"],
                        "revision": manifest_sub["revision"],
                        "policy_sha256": policy_sha,
                        "allowed_page_ids_sha256": manifest_sub["allowed_page_ids_sha256"],
                        "page_count": len(page_ids),
                        "query_count": len(shard_queries),
                        "shard_index": s_idx,
                        "total_shards": 3,
                        "page_ids": page_ids,
                        "page_to_doc": base_payload["page_to_doc"],
                        "gpu": "NVIDIA L4",
                        "runtimes": {"torch": "2.7.1", "cuda": "12.6"},
                        "offline_seconds": {
                            "load_corpus_and_bm25": 4.0 + s_idx,
                            "load_models": 12.0 + s_idx,
                            "encode_page_index": 30.0 + s_idx,
                            "warmup": 2.0 + s_idx,
                        },
                        "container_wall_seconds": 120.0 + s_idx,
                        "queries": shard_queries,
                    }
                )

            # Merge in scrambled shard completion order [2, 0, 1].
            merged = mod.merge_live_shards(
                [shard_dicts[2], shard_dicts[0], shard_dicts[1]],
                expected_qids,
                expected_policy_sha256=policy_sha,
                expected_allowed_page_ids_sha256=manifest_sub["allowed_page_ids_sha256"],
            )
            self.assertEqual([q["manifest_index"] for q in merged["queries"]], list(range(19)))
            self.assertEqual([q["query_id"] for q in merged["queries"]], expected_qids)
            self.assertAlmostEqual(merged["offline_seconds"]["load_models"], 13.0, places=12)
            self.assertEqual(len(merged["offline_seconds_per_shard"]), 3)
            self.assertTrue(
                verify_williams_balance([q["arm_order"] for q in merged["queries"]], arms=ARMS)[
                    "williams_balance_verified"
                ]
            )

            # Merged payload must pass router_engine's pre-seal parity check (Check A <= 1e-12 & Check B).
            parity = verify_pre_seal_live_vs_replay(
                {"physics": merged, "energy": fx["payloads_by_domain"]["energy"]},
                fx["policy"],
            )
            self.assertLessEqual(parity["same_logit_recompute_max_diff"], 1e-12)
            self.assertTrue(parity["replay_exact_policy_match"])

            # Cross-shard mismatch, missing query, broken Williams order, or leaked logits on static_0 -> ValueError.
            bad_rev = json.loads(json.dumps(shard_dicts))
            bad_rev[1]["revision"] = "0" * 40
            with self.assertRaises(ValueError):
                mod.merge_live_shards(
                    bad_rev,
                    expected_qids,
                    expected_policy_sha256=policy_sha,
                    expected_allowed_page_ids_sha256=manifest_sub["allowed_page_ids_sha256"],
                )

            bad_missing = json.loads(json.dumps(shard_dicts))
            bad_missing[2]["queries"].pop()
            with self.assertRaises(ValueError):
                mod.merge_live_shards(
                    bad_missing,
                    expected_qids,
                    expected_policy_sha256=policy_sha,
                    expected_allowed_page_ids_sha256=manifest_sub["allowed_page_ids_sha256"],
                )

            bad_logit_leak = json.loads(json.dumps(shard_dicts))
            bad_logit_leak[0]["queries"][0]["arms"]["static_0"]["qwen_top20_logits"] = [0.1] * 20
            with self.assertRaises(ValueError):
                mod.merge_live_shards(
                    bad_logit_leak,
                    expected_qids,
                    expected_policy_sha256=policy_sha,
                    expected_allowed_page_ids_sha256=manifest_sub["allowed_page_ids_sha256"],
                )

            bad_missing_100 = json.loads(json.dumps(shard_dicts))
            del bad_missing_100[0]["queries"][0]["arms"]["qpaf_sa_100"]["qwen_top20_logits"]
            with self.assertRaises(ValueError):
                mod.merge_live_shards(
                    bad_missing_100,
                    expected_qids,
                    expected_policy_sha256=policy_sha,
                    expected_allowed_page_ids_sha256=manifest_sub["allowed_page_ids_sha256"],
                )

    def test_worker_rejects_forbidden_query_fields_and_missing_qrels_read_false(self) -> None:
        import contextlib
        import io
        from unittest.mock import patch

        mod = _import_modal_live_router(is_local=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fx = _make_synthetic_live_fixture(root / "fx", physics_q_count=8, energy_q_count=8)
            valid_policy = json.loads(json.dumps(fx["policy"]))
            valid_policy["transfer"] = {
                "anchor": [0.0, 0.1, 0.9],
                "state_dicts": {
                    "qpaf_sa": {
                        "anchor": [0.0, 0.1, 0.9],
                        "log_anchor": [-13.8, -2.3, -0.1],
                        "delta.weight": [[0.0] * 13 for _ in range(3)],
                        "delta.bias": [0.0, 0.0, 0.0],
                        "log_tau": -2.7,
                    }
                },
            }
            valid_sub = json.loads(json.dumps(fx["manifest"]["subsets"]["physics"]))

            # Clean inputs pass.
            mod.validate_live_inputs(valid_policy, valid_sub)

            # Missing or non-False qrels_live_read -> ValueError.
            bad_pol = json.loads(json.dumps(valid_policy))
            bad_pol["qrels_live_read"] = True
            with self.assertRaises(ValueError):
                mod.validate_live_inputs(bad_pol, valid_sub)
            del bad_pol["qrels_live_read"]
            with self.assertRaises(ValueError):
                mod.validate_live_inputs(bad_pol, valid_sub)

            # Forbidden fields or non-English queries in manifest_subset -> ValueError.
            for key in ("answer", "raw_answers", "summary", "query_format", "query_generator"):
                bad_sub = json.loads(json.dumps(valid_sub))
                bad_sub["queries"][0][key] = "leaked"
                with self.assertRaises(ValueError):
                    mod.validate_live_inputs(valid_policy, bad_sub)

            bad_lang = json.loads(json.dumps(valid_sub))
            bad_lang["queries"][0]["language"] = "french"
            with self.assertRaises(ValueError):
                mod.validate_live_inputs(valid_policy, bad_lang)

            # Mocked local_entrypoint / run_live_domain: timeout reconciles full reservation!
            pol_path = root / "policy.json"
            pol_path.write_text(json.dumps(valid_policy), encoding="utf-8")
            man_path = root / "manifest.json"
            man_path.write_text(json.dumps(fx["manifest"]), encoding="utf-8")
            ledger_path = root / "budget-ledger.json"
            out_cache = root / "cache" / "physics_predictions.json"
            calls_log = root / "live-physics.calls.json"
            summary_out = root / "live-physics-timing-summary.json"

            class _DummyCall:
                def __init__(self, obj_id: str, payload: bytes | None = None, err: Exception | None = None):
                    self.object_id = obj_id
                    self._payload = payload
                    self._err = err

                def get(self, timeout: int = 3900) -> bytes:
                    if self._err is not None:
                        raise self._err
                    assert self._payload is not None
                    return self._payload

            pol_sha = hashlib.sha256(pol_path.read_bytes()).hexdigest()
            base_payload = fx["payloads_by_domain"]["physics"]
            page_ids = sorted(base_payload["page_to_doc"].keys(), key=lambda p: p.encode("utf-8"))
            qrec_by_qid = {q["query_id"]: q for q in base_payload["queries"]}

            def _spawn_with_timeout(
                slug, dataset, revision, expected_pages, excluded_doc_ids,
                allowed_page_ids_sha256, policy_bytes, scheduled_queries, shard_index, total_shards
            ):
                if shard_index == 1:
                    return _DummyCall(f"fc-timeout-{shard_index}", err=TimeoutError("Shard 1 timed out"))
                shard_payload = {
                    "schema_version": "1.0",
                    "qrels_read": False,
                    "slug": slug,
                    "domain": dataset,
                    "revision": revision,
                    "policy_sha256": hashlib.sha256(policy_bytes).hexdigest(),
                    "allowed_page_ids_sha256": allowed_page_ids_sha256,
                    "page_count": len(page_ids),
                    "query_count": len(scheduled_queries),
                    "shard_index": shard_index,
                    "total_shards": total_shards,
                    "page_ids": page_ids,
                    "page_to_doc": base_payload["page_to_doc"],
                    "gpu": "NVIDIA L4",
                    "runtimes": {"torch": "2.7.1", "cuda": "12.6"},
                    "offline_seconds": {
                        "load_corpus_and_bm25": 2.0,
                        "load_models": 5.0,
                        "encode_page_index": 10.0,
                        "warmup": 1.0,
                    },
                    "container_wall_seconds": 60.0 + shard_index,
                    "queries": [qrec_by_qid[q["query_id"]] for q in scheduled_queries],
                }
                return _DummyCall(
                    f"fc-ok-{shard_index}", payload=json.dumps(shard_payload).encode("utf-8")
                )

            with (
                patch.object(mod.execute_live_shard, "spawn", side_effect=_spawn_with_timeout, create=True),
                self.assertRaises(RuntimeError),
            ):
                mod.main(
                    slug="physics",
                    policy=str(pol_path),
                    manifest=str(man_path),
                    ledger=str(ledger_path),
                    out_cache=str(out_cache),
                    calls_log=str(calls_log),
                    summary_out=str(summary_out),
                    shards=3,
                )

            self.assertFalse(out_cache.exists())
            timeout_ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
            self.assertAlmostEqual(timeout_ledger["active_reserved_usd"], 0.0, places=12)
            self.assertEqual(timeout_ledger["entries"][1]["status"], "timeout_or_cancelled")
            self.assertAlmostEqual(timeout_ledger["entries"][1]["billed_gpu_seconds"], 3720.0, places=12)

            # Happy path on fresh ledger: writes predictions, calls.json, summary-out, and reconciled ledger.
            ledger_ok_path = root / "budget-ok.json"

            def _spawn_ok(
                slug, dataset, revision, expected_pages, excluded_doc_ids,
                allowed_page_ids_sha256, policy_bytes, scheduled_queries, shard_index, total_shards
            ):
                shard_payload = {
                    "schema_version": "1.0",
                    "qrels_read": False,
                    "slug": slug,
                    "domain": dataset,
                    "revision": revision,
                    "policy_sha256": hashlib.sha256(policy_bytes).hexdigest(),
                    "allowed_page_ids_sha256": allowed_page_ids_sha256,
                    "page_count": len(page_ids),
                    "query_count": len(scheduled_queries),
                    "shard_index": shard_index,
                    "total_shards": total_shards,
                    "page_ids": page_ids,
                    "page_to_doc": base_payload["page_to_doc"],
                    "gpu": "NVIDIA L4",
                    "runtimes": {"torch": "2.7.1", "cuda": "12.6"},
                    "offline_seconds": {
                        "load_corpus_and_bm25": 2.0,
                        "load_models": 5.0,
                        "encode_page_index": 10.0,
                        "warmup": 1.0,
                    },
                    "container_wall_seconds": 60.0 + shard_index,
                    "queries": [qrec_by_qid[q["query_id"]] for q in scheduled_queries],
                }
                return _DummyCall(
                    f"fc-ok-{shard_index}", payload=json.dumps(shard_payload).encode("utf-8")
                )

            with (
                patch.object(mod.execute_live_shard, "spawn", side_effect=_spawn_ok, create=True),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                mod.main(
                    slug="physics",
                    policy=str(pol_path),
                    manifest=str(man_path),
                    ledger=str(ledger_ok_path),
                    out_cache=str(out_cache),
                    calls_log=str(calls_log),
                    summary_out=str(summary_out),
                    shards=3,
                )

            self.assertTrue(out_cache.is_file())
            self.assertTrue(calls_log.is_file())
            self.assertTrue(summary_out.is_file())
            merged_disk = json.loads(out_cache.read_text(encoding="utf-8"))
            self.assertEqual(merged_disk["policy_sha256"], pol_sha)
            self.assertIs(merged_disk["qrels_read"], False)
            summary_disk = json.loads(summary_out.read_text(encoding="utf-8"))
            _assert_no_forbidden_keys(summary_disk)
            self.assertIsNone(USER_HOME_PATH_RE.search(summary_out.read_text(encoding="utf-8")))
            self.assertIn("experiment_gpu_cost", summary_disk)
            self.assertIn("warm_arm_timings", summary_disk)
            ok_ledger = json.loads(ledger_ok_path.read_text(encoding="utf-8"))
            self.assertAlmostEqual(ok_ledger["active_reserved_usd"], 0.0, places=12)
            self.assertLessEqual(ok_ledger["billed_usd"], 4.80)

    def test_concurrent_shard_wall_times_and_keyboard_interrupt_reconcile(self) -> None:
        import contextlib
        import io
        import time
        from unittest.mock import patch

        mod = _import_modal_live_router(is_local=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fx = _make_synthetic_live_fixture(root / "fx", physics_q_count=8, energy_q_count=8)
            valid_policy = json.loads(json.dumps(fx["policy"]))
            valid_policy["transfer"] = {
                "anchor": [0.0, 0.1, 0.9],
                "state_dicts": {
                    "qpaf_sa": {
                        "anchor": [0.0, 0.1, 0.9],
                        "log_anchor": [-13.8, -2.3, -0.1],
                        "delta.weight": [[0.0] * 13 for _ in range(3)],
                        "delta.bias": [0.0, 0.0, 0.0],
                        "log_tau": -2.7,
                    }
                },
            }
            valid_sub = json.loads(json.dumps(fx["manifest"]["subsets"]["physics"]))

            # Quick minors: non-dict state_dicts / missing LabGate key must raise ValueError cleanly.
            bad_sd_pol = json.loads(json.dumps(valid_policy))
            bad_sd_pol["transfer"]["state_dicts"] = []
            with self.assertRaises(ValueError):
                mod.validate_live_inputs(bad_sd_pol, valid_sub)
            bad_key_pol = json.loads(json.dumps(valid_policy))
            del bad_key_pol["transfer"]["state_dicts"]["qpaf_sa"]["log_tau"]
            with self.assertRaises(ValueError):
                mod.validate_live_inputs(bad_key_pol, valid_sub)

            pol_path = root / "policy.json"
            pol_path.write_text(json.dumps(valid_policy), encoding="utf-8")
            man_path = root / "manifest.json"
            man_path.write_text(json.dumps(fx["manifest"]), encoding="utf-8")

            base_payload = fx["payloads_by_domain"]["physics"]
            page_ids = sorted(base_payload["page_to_doc"].keys(), key=lambda p: p.encode("utf-8"))
            qrec_by_qid = {q["query_id"]: q for q in base_payload["queries"]}

            class _DelayedDummyCall:
                def __init__(
                    self,
                    obj_id: str,
                    *,
                    delay_s: float,
                    payload: bytes | None = None,
                    base_err: BaseException | None = None,
                ) -> None:
                    self.object_id = obj_id
                    self._delay_s = delay_s
                    self._payload = payload
                    self._base_err = base_err

                def get(self, timeout: int = 3900) -> bytes:
                    time.sleep(self._delay_s)
                    if self._base_err is not None:
                        raise self._base_err
                    assert self._payload is not None
                    return self._payload

            def _make_payload(
                slug, dataset, revision, allowed_sha, policy_bytes, scheduled_queries, shard_idx, total_shards, c_wall_s
            ) -> bytes:
                return json.dumps(
                    {
                        "schema_version": "1.0",
                        "qrels_read": False,
                        "slug": slug,
                        "domain": dataset,
                        "revision": revision,
                        "policy_sha256": hashlib.sha256(policy_bytes).hexdigest(),
                        "allowed_page_ids_sha256": allowed_sha,
                        "page_count": len(page_ids),
                        "query_count": len(scheduled_queries),
                        "shard_index": shard_idx,
                        "total_shards": total_shards,
                        "page_ids": page_ids,
                        "page_to_doc": base_payload["page_to_doc"],
                        "gpu": "NVIDIA L4",
                        "runtimes": {"torch": "2.7.1", "cuda": "12.6"},
                        "offline_seconds": {
                            "load_corpus_and_bm25": 1.0,
                            "load_models": 2.0,
                            "encode_page_index": 3.0,
                            "warmup": 0.5,
                        },
                        "container_wall_seconds": c_wall_s,
                        "queries": [qrec_by_qid[q["query_id"]] for q in scheduled_queries],
                    }
                ).encode("utf-8")

            # 1. Shard 0 sleeps 0.25s while Shard 1 finishes in 0.01s -> Shard 1 MUST bill its own short local_wall_s!
            def _spawn_skewed(
                slug, dataset, revision, expected_pages, excluded_doc_ids,
                allowed_sha, policy_bytes, scheduled_queries, shard_index, total_shards
            ):
                delay = 0.25 if shard_index == 0 else 0.01
                c_wall = 0.05 if shard_index == 0 else 0.002
                return _DelayedDummyCall(
                    f"fc-skew-{shard_index}",
                    delay_s=delay,
                    payload=_make_payload(
                        slug, dataset, revision, allowed_sha, policy_bytes, scheduled_queries, shard_index, total_shards, c_wall
                    ),
                )

            ledger_skew = root / "ledger-skew.json"
            out_skew = root / "skew_predictions.json"
            calls_skew = root / "skew.calls.json"
            sum_skew = root / "skew-summary.json"
            with (
                patch.object(mod.execute_live_shard, "spawn", side_effect=_spawn_skewed, create=True),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                mod.main(
                    slug="physics",
                    policy=str(pol_path),
                    manifest=str(man_path),
                    ledger=str(ledger_skew),
                    out_cache=str(out_skew),
                    calls_log=str(calls_skew),
                    summary_out=str(sum_skew),
                    shards=2,
                )

            skew_entries = {e["shard_index"]: e for e in json.loads(ledger_skew.read_text(encoding="utf-8"))["entries"]}
            self.assertGreaterEqual(skew_entries[0]["local_wall_seconds"], 0.20)
            self.assertLess(skew_entries[1]["local_wall_seconds"], 0.15)
            self.assertLess(skew_entries[1]["billed_gpu_seconds"], 0.15)
            self.assertEqual(skew_entries[1]["function_call_id"], "fc-skew-1")

            # 2. KeyboardInterrupt propagates AND reconciles remaining shards preserving function_call_id.
            def _spawn_interrupt(
                slug, dataset, revision, expected_pages, excluded_doc_ids,
                allowed_sha, policy_bytes, scheduled_queries, shard_index, total_shards
            ):
                if shard_index == 0:
                    return _DelayedDummyCall(
                        "fc-kb-0",
                        delay_s=0.005,
                        payload=_make_payload(
                            slug, dataset, revision, allowed_sha, policy_bytes, scheduled_queries, shard_index, total_shards, 0.005
                        ),
                    )
                if shard_index == 1:
                    return _DelayedDummyCall(
                        "fc-kb-1",
                        delay_s=0.04,
                        base_err=KeyboardInterrupt("Simulated Ctrl-C"),
                    )
                return _DelayedDummyCall(
                    "fc-kb-2",
                    delay_s=0.20,
                    payload=_make_payload(
                        slug, dataset, revision, allowed_sha, policy_bytes, scheduled_queries, shard_index, total_shards, 0.20
                    ),
                )

            ledger_kb = root / "ledger-kb.json"
            out_kb = root / "kb_predictions.json"
            calls_kb = root / "kb.calls.json"
            sum_kb = root / "kb-summary.json"
            with (
                patch.object(mod.execute_live_shard, "spawn", side_effect=_spawn_interrupt, create=True),
                self.assertRaises(KeyboardInterrupt),
            ):
                mod.main(
                    slug="physics",
                    policy=str(pol_path),
                    manifest=str(man_path),
                    ledger=str(ledger_kb),
                    out_cache=str(out_kb),
                    calls_log=str(calls_kb),
                    summary_out=str(sum_kb),
                    shards=3,
                )

            self.assertFalse(out_kb.exists())
            kb_data = json.loads(ledger_kb.read_text(encoding="utf-8"))
            self.assertAlmostEqual(kb_data["active_reserved_usd"], 0.0, places=12)
            kb_entries = {e["shard_index"]: e for e in kb_data["entries"]}
            self.assertEqual(kb_entries[0]["status"], "completed")
            self.assertEqual(kb_entries[0]["function_call_id"], "fc-kb-0")
            self.assertEqual(kb_entries[1]["status"], "timeout_or_cancelled")
            self.assertEqual(kb_entries[1]["function_call_id"], "fc-kb-1")
            self.assertAlmostEqual(kb_entries[1]["billed_gpu_seconds"], 3720.0, places=12)
            self.assertEqual(kb_entries[2]["status"], "timeout_or_cancelled")
            self.assertEqual(kb_entries[2]["function_call_id"], "fc-kb-2")
            self.assertAlmostEqual(kb_entries[2]["billed_gpu_seconds"], 3720.0, places=12)


class TestVerifyBundleHelpers(unittest.TestCase):
    """Task 7: Fresh-clone bootstrap recompute, hygiene scanners, ledger, links, and hashes."""

    def test_unittest_ok_regex_accepts_skipped_and_rejects_failed(self) -> None:
        from verify_bundle import UNITTEST_OK_RE

        self.assertIsNotNone(UNITTEST_OK_RE.search("Ran 23 tests in 1.23s\n\nOK\n"))
        self.assertIsNotNone(UNITTEST_OK_RE.search("Ran 23 tests in 1.23s\n\nOK (skipped=1)\n"))
        self.assertIsNone(UNITTEST_OK_RE.search("Ran 23 tests in 1.23s\n\nFAILED (failures=1)\n"))
        self.assertIsNone(UNITTEST_OK_RE.search("Ran 23 tests in 1.23s\n\nFAILED (errors=1)\n"))

    def test_forbidden_fields_finite_and_hardcoded_user_path_scanners(self) -> None:
        from verify_bundle import (
            _assert_all_finite,
            _find_forbidden_keys,
            _find_hardcoded_user_paths,
        )

        self.assertEqual(_find_forbidden_keys({"a": [{"b": 1}]}), [])
        hits = _find_forbidden_keys(
            {"nested": [{"gpt-4o-reasoning": "leak"}, {"bounding_boxes": []}, {"query_generator": "llm"}]}
        )
        self.assertEqual(len(hits), 3)

        self.assertEqual(_assert_all_finite({"ok": [1.0, -2.5]}), [])
        self.assertEqual(len(_assert_all_finite({"bad": float("nan")})), 1)
        self.assertEqual(len(_assert_all_finite({"bad": float("inf")})), 1)

        self.assertEqual(
            _find_hardcoded_user_paths(
                '$repoRoot = (git rev-parse --show-toplevel).Trim()\n'
                '$dataRoot = $repoRoot\n'
                '$tmp = "$dataRoot/.cache/qpaf-router-live-20261210/repro-check"\n'
            ),
            [],
        )
        self.assertEqual(
            len(
                _find_hardcoded_user_paths(
                    r"bad C:/Users/alice/repo C:\Users\alice\x /Users/alice/y /home/alice/z"
                )
            ),
            4,
        )

    def test_resolve_out_path_calls_parser_and_local_cache_portability(self) -> None:
        from unittest.mock import patch
        from verify_bundle import (
            _collect_known_modal_app_ids,
            check_seals_and_opening,
            resolve_verification_out_path,
        )

        ev_dir = Path("/tmp/fake_ev")
        self.assertEqual(
            resolve_verification_out_path(ev_dir, check_hashes=False, out_path=None),
            ev_dir / "verification.json",
        )
        self.assertIsNone(
            resolve_verification_out_path(ev_dir, check_hashes=True, out_path=None)
        )
        custom_out = Path("/tmp/custom.json")
        self.assertEqual(
            resolve_verification_out_path(ev_dir, check_hashes=True, out_path=custom_out),
            custom_out,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            wk = tmp / "repo"
            ev = wk / "ev"
            p1_ev = wk / "docs" / "reports" / "tasks" / "qpaf-controlled-ablation-20261209" / "evidence"
            ev.mkdir(parents=True)
            p1_ev.mkdir(parents=True)

            # Both single-JSON and JSONL .calls.json must yield app IDs.
            (ev / "live-physics.calls.json").write_text(
                json.dumps({"app_id": "ap-PhysSingle123", "calls": []}),
                encoding="utf-8",
            )
            (ev / "live-energy.calls.json").write_text(
                json.dumps({"app_id": "ap-EnerLine1"}) + "\n" + json.dumps({"app_id": "ap-EnerLine2"}) + "\n",
                encoding="utf-8",
            )
            self.assertEqual(
                _collect_known_modal_app_ids(ev),
                {"ap-PhysSingle123", "ap-EnerLine1", "ap-EnerLine2"},
            )

            audit_p = ev / "live-overlap-audit.json"
            man_p = ev / "live-queries-manifest.json"
            off_p = ev / "offline-router-analysis.json"
            p1_pol_p = p1_ev / "frozen-policy.json"
            audit_p.write_text(json.dumps({"qrels_read": False}), encoding="utf-8")
            man_p.write_text(
                json.dumps(
                    {
                        "qrels_read": False,
                        "subsets": {
                            "physics": {"allowed_page_ids_sha256": "1" * 64},
                            "energy": {"allowed_page_ids_sha256": "2" * 64},
                        },
                    }
                ),
                encoding="utf-8",
            )
            off_p.write_text(json.dumps({"qrels_live_read": False}), encoding="utf-8")
            p1_pol_p.write_text(json.dumps({"schema_version": "1.0"}), encoding="utf-8")

            policy_p = ev / "frozen-policy.json"
            policy_p.write_text(
                json.dumps(
                    {
                        "qrels_live_read": False,
                        "inputs_sha256": {
                            "audit": hashlib.sha256(audit_p.read_bytes()).hexdigest(),
                            "manifest": hashlib.sha256(man_p.read_bytes()).hexdigest(),
                            "offline_analysis": hashlib.sha256(off_p.read_bytes()).hexdigest(),
                            "phase1_policy": hashlib.sha256(p1_pol_p.read_bytes()).hexdigest(),
                        },
                    }
                ),
                encoding="utf-8",
            )
            policy_sha = hashlib.sha256(policy_p.read_bytes()).hexdigest()
            manifest_sha = hashlib.sha256(man_p.read_bytes()).hexdigest()

            phys_bytes = b'{"queries": []}\n'
            ener_bytes = b'{"queries": []}\n\n'
            phys_sha = hashlib.sha256(phys_bytes).hexdigest()
            ener_sha = hashlib.sha256(ener_bytes).hexdigest()

            for slug, p_sha, p_bytes, allowed_sha in (
                ("physics", phys_sha, phys_bytes, "1" * 64),
                ("energy", ener_sha, ener_bytes, "2" * 64),
            ):
                (ev / f"live-{slug}-timing-summary.json").write_text(
                    json.dumps(
                        {
                            "slug": slug,
                            "qrels_read": False,
                            "williams_balance_verified": True,
                            "policy_sha256": policy_sha,
                            "manifest_sha256": manifest_sha,
                            "predictions_sha256": p_sha,
                            "predictions_size_bytes": len(p_bytes),
                            "allowed_page_ids_sha256": allowed_sha,
                        }
                    ),
                    encoding="utf-8",
                )

            seal = {
                "qrels_read": False,
                "williams_balance_verified": True,
                "policy_sha256": policy_sha,
                "manifest_sha256": manifest_sha,
                "predictions_sha256": {"physics": phys_sha, "energy": ener_sha},
                "predictions_size_bytes": {"physics": len(phys_bytes), "energy": len(ener_bytes)},
                "pre_seal_parity": {
                    "systematic_abort": False,
                    "same_logit_recompute_max_diff": 0.0,
                    "same_logit_rank_mismatches": 0,
                },
                "williams_by_domain": {
                    "physics": {"williams_balance_verified": True, "full_blocks_count": 37, "partial_tail_size": 6},
                    "energy": {"williams_balance_verified": True, "full_blocks_count": 38, "partial_tail_size": 4},
                },
                "sealed_utc": "2026-12-10T11:17:45.896543+00:00",
                "total_locked_queries": 610,
            }
            (ev / "live-predictions.seal.json").write_text(json.dumps(seal), encoding="utf-8")
            (ev / "live-results.json").write_text(
                json.dumps(
                    {
                        "policy_sha256": policy_sha,
                        "manifest_sha256": manifest_sha,
                        "predictions_sha256": {"physics": phys_sha, "energy": ener_sha},
                        "qrels_sha256": "a" * 64,
                        "qrels_sha256_by_domain": {"physics": "b" * 64, "energy": "c" * 64},
                        "seal": seal,
                        "sealed_utc": seal["sealed_utc"],
                        "opened_utc": "2026-12-10T11:25:29.116864+00:00",
                    }
                ),
                encoding="utf-8",
            )

            # Without local cache: passes when require_local_cache=False, fails when True.
            with patch("verify_bundle.find_ancestor_path", return_value=None):
                res_no_cache = check_seals_and_opening(wk, ev, require_local_cache=False)
                self.assertTrue(res_no_cache["passed"], msg=res_no_cache)
                res_req_cache = check_seals_and_opening(wk, ev, require_local_cache=True)
                self.assertFalse(res_req_cache["passed"])

            # With tampered local cache: fails even when require_local_cache=False.
            c_phys = tmp / "physics_predictions.json"
            c_ener = tmp / "energy_predictions.json"
            c_phys.write_bytes(b"tampered!")
            c_ener.write_bytes(ener_bytes)
            with patch(
                "verify_bundle.find_ancestor_path",
                side_effect=lambda _root, rel: c_phys if "physics" in rel else c_ener,
            ):
                res_tampered = check_seals_and_opening(wk, ev, require_local_cache=False)
                self.assertFalse(res_tampered["passed"])

            # With valid local cache: passes under require_local_cache=True.
            c_phys.write_bytes(phys_bytes)
            with patch(
                "verify_bundle.find_ancestor_path",
                side_effect=lambda _root, rel: c_phys if "physics" in rel else c_ener,
            ):
                res_ok = check_seals_and_opening(wk, ev, require_local_cache=True)
                self.assertTrue(res_ok["passed"], msg=res_ok)

    def test_fresh_clone_bootstrap_recompute_budget_and_hashes_tamper_detection(self) -> None:
        from verify_bundle import (
            check_budget_ledger,
            check_hashes_manifest,
            check_results_and_verdict_recomputation,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            fx_dir = tmp / "build_fx"
            ev = tmp / "ev"
            ev.mkdir(parents=True)

            fx = _make_synthetic_live_fixture(
                fx_dir,
                physics_q_count=10,
                energy_q_count=12,
                tau_25_static=0.25,
                tau_25_qpaf=0.25,
                tau_tol_static=0.50,
                tau_tol_qpaf=0.35,
                dev_rate_25_static=241 / 965,
                dev_rate_25_qpaf=241 / 965,
            )
            seal_path = ev / "live-predictions.seal.json"
            seal_live_predictions(
                policy_path=fx["policy_path"],
                manifest_path=fx["manifest_path"],
                out_seal_path=seal_path,
                predictions_by_domain=fx["pred_paths"],
            )
            results_path = ev / "live-results.json"
            res = open_live_results(
                seal_path=seal_path,
                policy_path=fx["policy_path"],
                manifest_path=fx["manifest_path"],
                predictions_by_domain=fx["pred_paths"],
                qrels_cache_dir=fx_dir / "_qrels_dl",
                out_path=results_path,
                page_to_doc_by_domain=fx["page_to_doc_by_domain"],
                require_committed_seal=False,
                qrels_downloader=lambda specs, cache_dir: fx["qrels_parquet_paths"],
                draws=120,
                mc_draws=50,
                seed=20261209,
            )
            # Delete source predictions & raw qrels cache completely to prove fresh-clone independence!
            shutil.rmtree(fx_dir / "_qrels_dl", ignore_errors=True)
            for p in fx["pred_paths"].values():
                p.unlink()

            (ev / "frozen-policy.json").write_text(fx["policy_path"].read_text(encoding="utf-8"), encoding="utf-8")

            # Write matching timing summaries and a 9-entry ledger honoring $4.80 cap & separated costs.
            phys_completed_s = [1584.8216395000018, 1374.3575777000005, 1361.9778853999996]
            ener_completed_s = [2874.8673239000054, 2804.3745406000016, 2768.5904152999938]
            timeout_s = 2520.0
            rate = 0.000206

            entries: list[dict[str, Any]] = []
            for idx, l_s in enumerate(phys_completed_s):
                entries.append(
                    {
                        "app_id": "ap-PhysApp",
                        "domain_slug": "physics",
                        "shard_index": idx,
                        "status": "completed",
                        "timeout_seconds": 2400,
                        "overhead_buffer_seconds": 120,
                        "reserved_seconds": 2520.0,
                        "reserved_usd": 2520.0 * rate,
                        "container_wall_seconds": l_s - 15.0,
                        "local_wall_seconds": l_s,
                        "billed_gpu_seconds": l_s,
                        "rate_usd_per_s": rate,
                        "billed_usd": l_s * rate,
                    }
                )
            for idx in range(3):
                entries.append(
                    {
                        "app_id": "ap-EnerTimeoutApp",
                        "domain_slug": "energy",
                        "shard_index": idx,
                        "status": "timeout_or_cancelled",
                        "timeout_seconds": 2400,
                        "overhead_buffer_seconds": 120,
                        "reserved_seconds": timeout_s,
                        "reserved_usd": timeout_s * rate,
                        "container_wall_seconds": None,
                        "local_wall_seconds": 2410.0 + idx,
                        "billed_gpu_seconds": timeout_s,
                        "rate_usd_per_s": rate,
                        "billed_usd": timeout_s * rate,
                    }
                )
            for idx, l_s in enumerate(ener_completed_s):
                entries.append(
                    {
                        "app_id": "ap-EnerApp",
                        "domain_slug": "energy",
                        "shard_index": idx,
                        "status": "completed",
                        "timeout_seconds": 3600,
                        "overhead_buffer_seconds": 120,
                        "reserved_seconds": 3720.0,
                        "reserved_usd": 3720.0 * rate,
                        "container_wall_seconds": l_s - 20.0,
                        "local_wall_seconds": l_s,
                        "billed_gpu_seconds": l_s,
                        "rate_usd_per_s": rate,
                        "billed_usd": l_s * rate,
                    }
                )

            total_gpu_s = sum(e["billed_gpu_seconds"] for e in entries)
            total_usd = sum(e["billed_usd"] for e in entries)
            ledger_payload = {
                "schema_version": "1.0",
                "cap_usd": 4.80,
                "rate_usd_per_s": rate,
                "active_reserved_seconds": 0.0,
                "active_reserved_usd": 0.0,
                "reconciled_gpu_seconds": total_gpu_s,
                "reconciled_usd": total_usd,
                "billed_gpu_seconds": total_gpu_s,
                "billed_usd": total_usd,
                "remaining_usd": 4.80 - total_usd,
                "entries": entries,
            }
            (ev / "budget-ledger.json").write_text(json.dumps(ledger_payload), encoding="utf-8")

            for slug, vals_s in (("physics", phys_completed_s), ("energy", ener_completed_s)):
                sum_s = sum(vals_s)
                (ev / f"live-{slug}-timing-summary.json").write_text(
                    json.dumps(
                        {
                            "slug": slug,
                            "experiment_gpu_cost": {
                                "rate_usd_per_s": rate,
                                "shards": 3,
                                "total_billed_gpu_seconds": sum_s,
                                "total_billed_usd": sum_s * rate,
                            },
                            "offline_seconds": {
                                "encode_page_index": 100.0,
                                "load_corpus_and_bm25": 5.0,
                                "load_models": 10.0,
                                "warmup": 4.0,
                            },
                            "warm_arm_timings": {
                                arm_k: {
                                    "call_rate": arm_v["call_rate"],
                                    "gpu_s_per_1000q": arm_v["gpu_s_per_1000q"],
                                    "l4_usd_per_1000q": arm_v["l4_usd_per_1000q"],
                                    "mean_ms": arm_v["mean_ms"],
                                    "p50_ms": arm_v["p50_ms"],
                                    "p95_ms": arm_v["p95_ms"],
                                    "queries": arm_v["queries"],
                                    "routed_count": arm_v["called_queries"],
                                }
                                for arm_k, arm_v in res["live_arms"]["per_domain"][slug].items()
                            },
                        }
                    ),
                    encoding="utf-8",
                )

            c4_ok = check_results_and_verdict_recomputation(
                ev, expected_counts={"physics": 10, "energy": 12}, expected_draws=120
            )
            self.assertTrue(c4_ok["passed"], msg=c4_ok)
            self.assertLessEqual(c4_ok["max_bootstrap_ci_recompute_diff"], 1e-12)

            c5_ok = check_budget_ledger(ev)
            self.assertTrue(c5_ok["passed"], msg=c5_ok)

            # Tamper Check 4a: perturb a replay contrast ci95 bound by 1e-5 -> MUST fail!
            bad_ci = json.loads(json.dumps(res))
            bad_ci["replay_matched_budget"]["tau_tol"]["contrast_qpaf_sa_minus_static"]["ndcg10"]["pooled"]["ci95"][0] += 1e-5
            results_path.write_text(json.dumps(bad_ci), encoding="utf-8")
            self.assertFalse(
                check_results_and_verdict_recomputation(
                    ev, expected_counts={"physics": 10, "energy": 12}, expected_draws=120
                )["passed"]
            )

            # Tamper Check 4b: inject non-None live latency into a replay section -> MUST fail!
            bad_lat = json.loads(json.dumps(res))
            bad_lat["replay_matched_budget"]["tau_tol"]["live_latency_ms"] = 123.4
            results_path.write_text(json.dumps(bad_lat), encoding="utf-8")
            self.assertFalse(
                check_results_and_verdict_recomputation(
                    ev, expected_counts={"physics": 10, "energy": 12}, expected_draws=120
                )["passed"]
            )

            # Tamper Check 5: leaving an active reserved shard or exceeding $4.80 -> MUST fail!
            bad_ledger = json.loads(json.dumps(ledger_payload))
            bad_ledger["entries"][0]["status"] = "reserved"
            (ev / "budget-ledger.json").write_text(json.dumps(bad_ledger), encoding="utf-8")
            self.assertFalse(check_budget_ledger(ev)["passed"])

            # Check 8 hashes manifest tamper detection.
            from unittest.mock import patch

            dummy_repo = tmp / "git_wk"
            dummy_ev = dummy_repo / "docs" / "reports" / "tasks" / "qpaf-router-live-20261210" / "evidence"
            dummy_ev.mkdir(parents=True)
            f_a = dummy_ev / "a.txt"
            f_b = dummy_ev / "b.txt"
            f_v = dummy_ev / "verification.json"
            f_h = dummy_ev / "hashes.json"
            f_a.write_text("alpha", encoding="utf-8")
            f_b.write_text("beta", encoding="utf-8")
            f_v.write_text(json.dumps({"overall_passed": True}), encoding="utf-8")
            tracked = {
                "docs/reports/tasks/qpaf-router-live-20261210/evidence/a.txt",
                "docs/reports/tasks/qpaf-router-live-20261210/evidence/b.txt",
                "docs/reports/tasks/qpaf-router-live-20261210/evidence/verification.json",
                "docs/reports/tasks/qpaf-router-live-20261210/evidence/hashes.json",
            }
            valid_manifest = {
                p: hashlib.sha256((dummy_repo / p).read_bytes()).hexdigest()
                for p in sorted(tracked)
                if not p.endswith("/hashes.json")
            }
            f_h.write_text(json.dumps(valid_manifest, indent=2), encoding="utf-8")
            with patch("verify_bundle._list_task_files_git", return_value=tracked):
                self.assertTrue(check_hashes_manifest(dummy_repo, dummy_ev)["passed"])
                f_b.write_text("tampered!", encoding="utf-8")
                self.assertFalse(check_hashes_manifest(dummy_repo, dummy_ev)["passed"])


if __name__ == "__main__":
    unittest.main()
