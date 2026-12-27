"""Unit tests for qpaf.demo_app and demo archives (Report §4.9)."""
from http.server import HTTPServer
import importlib.util
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import urlopen

from qpaf.demo_app import (
    BGE_REPLAY,
    BGE_REPLAY_SHA,
    HISTORICAL_PREDICTIONS,
    HISTORICAL_PREDICTIONS_SHA,
    Uploads,
    bm25_hits,
    checked_bytes,
    make_handler,
    query_terms,
)


class _MockLibrary:
    def __init__(self, tmp_dir: Path):
        self.uploads = Uploads(tmp_dir)
        self.pages = {"doc1_1": {"page_id": "doc1_1", "document_id": "doc1", "page_number": 1}}
        self.queries = {"q_sample": "Healthfirst annual revenue"}
        self.documents = {}

    def configuration(self):
        return {
            "sample_query": "Healthfirst annual revenue",
            "bge_sample": "q_sample",
            "mode": "historical",
            "files": self.uploads.summary(),
        }

    def search(self, query, use_uploads=False, rerank=False):
        return {"query": query, "scope": "uploads" if use_uploads else "sample", "hits": []}

    def replay(self, qid, comparison):
        return {"query_id": qid, "query": self.queries[qid], "comparison": comparison, "arms": {}}

    def preview(self, page_id):
        return b"\xff\xd8\xff\xd9"


class TestDemoApp(unittest.TestCase):
    def test_demo_archive_sha256_integrity(self):
        self.assertTrue(BGE_REPLAY.is_file())
        self.assertTrue(HISTORICAL_PREDICTIONS.is_file())
        bge_data = checked_bytes(BGE_REPLAY, BGE_REPLAY_SHA)
        self.assertIn("rows", json.loads(bge_data.decode("utf-8")))
        hist_data = checked_bytes(HISTORICAL_PREDICTIONS, HISTORICAL_PREDICTIONS_SHA)
        self.assertGreater(len(hist_data), 1000)

    def test_bm25_free_search_and_stopwords(self):
        terms = query_terms("What is the Healthfirst annual revenue?")
        self.assertEqual(terms, ["healthfirst", "annual", "revenue"])
        hits = bm25_hits(
            "annual revenue",
            ["unrelated chart", "Healthfirst annual revenue $14 billion", "annual report"],
            limit=2,
        )
        self.assertEqual(hits[0][0], 1)
        self.assertEqual(len(hits), 2)

    @unittest.skipUnless(importlib.util.find_spec("pypdfium2"), "optional demo extra (pypdfium2) not installed")
    def test_uploads_validation_and_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            uploads = Uploads(Path(tmp))
            with self.assertRaises(ValueError):
                uploads.add("notes.txt", b"plain text")
            with self.assertRaises(ValueError):
                uploads.add("fake.png", b"NOT_A_PNG_HEADER")
            with self.assertRaises(ValueError):
                uploads.add("empty.pdf", b"")

    def test_demo_http_endpoints_on_mock_library(self):
        with tempfile.TemporaryDirectory() as tmp:
            web_root = Path(tmp)
            (web_root / "index.html").write_text("<html><body>demo</body></html>", encoding="utf-8")
            lib = _MockLibrary(web_root)
            server = HTTPServer(("127.0.0.1", 0), make_handler(lib, {}, web_root))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"
            try:
                with urlopen(f"{base}/api/config") as resp:
                    cfg = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(cfg["bge_sample"], "q_sample")
                with urlopen(f"{base}/api/search?q=annual+revenue") as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(res["query"], "annual revenue")
                with urlopen(f"{base}/api/replay?id=q_sample&comparison=bge") as resp:
                    rep = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(rep["comparison"], "bge")
                    self.assertEqual(rep["terms"], ["healthfirst", "annual", "revenue"])
                with self.assertRaises(HTTPError) as ctx:
                    urlopen(f"{base}/api/search?q=%20%20%20")
                self.assertEqual(ctx.exception.code, 400)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
