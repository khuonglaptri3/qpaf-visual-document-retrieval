"""TDD test suite for Mục 4 Qwen router verification and 8-arm live EN->FR benchmark."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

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


if __name__ == "__main__":
    unittest.main()
