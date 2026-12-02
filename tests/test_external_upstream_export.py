import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_external_vidoseek.py"


class UpstreamExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("run_external_vidoseek", SCRIPT)
        cls.runner = importlib.util.module_from_spec(spec)
        with patch.object(sys, 'path', [str(SCRIPT.parent), *sys.path]):
            spec.loader.exec_module(cls.runner)

    def test_heaven_mapping_uses_score_column_indices(self):
        names = {"doc_b_1.jpg": 1, "doc_a_1.jpg": 0, "doc_c_1.jpg": 2}
        ids = {"doc_a_1": "doc_a_page_0001", "doc_b_1": "doc_b_page_0001", "doc_c_1": "doc_c_page_0001"}
        pages = self.runner.page_columns(names, ids)
        self.assertEqual(pages, ["doc_a_page_0001", "doc_b_page_0001", "doc_c_page_0001"])
        self.assertEqual(self.runner.ranking(["z", "a", "b"], [0.2, 0.2, 0.1], 2), ["a", "z"])
        with self.assertRaisesRegex(ValueError, "columns"):
            self.runner.page_columns({"doc_b_1.jpg": 1}, ids)

    def test_vidorag_exports_ordered_context_and_times_queries(self):
        class Engine:
            def search(self, text):
                return {"source_nodes": [{"node": {"image_path": f"{text}.jpg"}}]}

        row, = self.runner.vidorag_results(Engine(), {"q": "page"})
        self.assertEqual(row["uid"], "q")
        self.assertEqual(row["recall_result"]["source_nodes"][0]["node"]["image_path"], "page.jpg")
        self.assertGreaterEqual(row["latency_ms"], 0)

    def test_heaven_import_supplies_stage2_cli_model_default(self):
        from types import SimpleNamespace

        native_stage2 = SimpleNamespace()

        def factory(**kwargs):
            self.assertEqual(native_stage2.args.model, kwargs["stage2_model"])
            return kwargs["folder"]

        self.assertEqual(self.runner.initialize_heaven(factory, native_stage2, "ViDoSeek", "0"), "ViDoSeek")

    def test_premir_handles_futures_in_submission_order(self):
        from concurrent.futures import Future

        futures = [Future(), Future()]
        futures[1].set_result("second")
        futures[0].set_result("first")
        self.assertEqual(
            [future.result() for future in self.runner.premir_submission_order(dict.fromkeys(futures))],
            ["first", "second"],
        )

    def test_heaven_rejects_reordered_labels_or_duplicate_query_ids(self):
        queries = {"a": "alpha", "b": "beta"}
        rows = [{"id": q, "query": text, "doc_ids": []} for q, text in queries.items()]
        self.runner.check_heaven_query_order(rows, queries)
        with self.assertRaisesRegex(ValueError, "order"):
            self.runner.check_heaven_query_order(rows[::-1], queries)
        with self.assertRaisesRegex(ValueError, "order"):
            self.runner.check_heaven_query_order([rows[0], *rows], queries)

    def test_vidorag_preflight_requires_bge_context_nodes_with_nv_index(self):
        from tempfile import TemporaryDirectory

        page = {"document_id": "doc", "page_number": 1}
        with TemporaryDirectory() as temp:
            dataset = Path(temp)
            for directory, filename in (
                ("img", "doc_1.jpg"), ("nv_ingestion", "doc_1.node"), ("colqwen_ingestion", "doc_1.node"),
            ):
                (dataset / directory).mkdir()
                (dataset / directory / filename).touch()
            with self.assertRaisesRegex(ValueError, "bge_ingestion"):
                self.runner.check_vidorag_pages(dataset, [page])
            (dataset / "bge_ingestion").mkdir()
            (dataset / "bge_ingestion" / "doc_1.node").touch()
            self.runner.check_vidorag_pages(dataset, [page])

    def test_premir_retrieval_csv_rejects_answers_and_sources(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as temp:
            path = Path(temp) / "native.csv"
            path.write_text("question,answer,source_title\nquery,,[]\n", encoding="utf-8")
            self.runner.check_premir_csv(path, {"a": "query"})
            path.write_text("question,answer,source_title\nquery,answer,[gold]\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "answers or sources"):
                self.runner.check_premir_csv(path, {"a": "query"})
