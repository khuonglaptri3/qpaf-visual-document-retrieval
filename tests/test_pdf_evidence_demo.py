import hashlib
from http.server import HTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import urlopen


class PdfEvidenceDemoTest(unittest.TestCase):
    def test_bge_archive_validates_cohort_and_rank_movement(self):
        from qpaf.pdf_evidence_demo import load_bge_replay

        archive = {"sample": "q", "rows": {"q": {
            "gate": ["p1", "p2", "p3"],
            "bge": ["p3", "p2", "p1"],
            "before_rank": 3,
        }}}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bge.json"
            payload = json.dumps(archive).encode()
            path.write_bytes(payload)
            digest = hashlib.sha256(payload).hexdigest()
            pages = {"p1", "p2", "p3"}
            self.assertEqual(load_bge_replay(path, digest, {"q"}, pages), archive)
            with self.assertRaisesRegex(ValueError, "query IDs"):
                load_bge_replay(path, digest, {"other"}, pages)
            with self.assertRaisesRegex(ValueError, "BGE ranking"):
                load_bge_replay(path, digest, {"q"}, {"p1", "p2"})
            archive["rows"]["q"]["before_rank"] = 1
            payload = json.dumps(archive).encode()
            path.write_bytes(payload)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_bge_replay(path, digest, {"q"}, pages)
            with self.assertRaisesRegex(ValueError, "BGE rank movement"):
                load_bge_replay(path, hashlib.sha256(payload).hexdigest(), {"q"}, pages)

    def test_bm25_prefers_original_page_and_returns_empty_for_no_match(self):
        from qpaf.pdf_evidence_demo import search_pages

        pages = ["Annual operating costs", "The filters need periodic replacement.",
                 "Filter replacement interval: 400 hours. Check the filter after each shift."]
        self.assertEqual(search_pages("filter replacement interval", pages)[0], 2)
        self.assertEqual(search_pages("xyzzyfoobar", pages), [])
        self.assertEqual(search_pages("  ", pages), [])

    def test_archive_preserves_top_three_and_checks_original_bytes(self):
        from qpaf.pdf_evidence_demo import load_rankings

        payload = b'{"query_id":"query1","page_ids":["p3","p1","p2","p4"],"latency_ms":1000}\n'
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rankings.jsonl"
            path.write_bytes(payload)
            digest = hashlib.sha256(payload).hexdigest()
            archive = load_rankings(path, digest, {"p1", "p2", "p3", "p4"})
            self.assertEqual(archive["query1"]["page_ids"], ["p3", "p1", "p2"])
            self.assertEqual(archive["query1"]["latency_ms"], 1000)
            path.write_bytes(payload.replace(b'"p3"', b'"p4"'))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_rankings(path, digest, {"p1", "p2", "p3", "p4"})

    def test_cohort_accepts_the_archived_query_id_to_string_format(self):
        from qpaf.pdf_evidence_demo import load_cohort

        content = b'{"queries":{"test-1":"Which filter is replaced?"},"pages":[]}'
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cohort.json"
            path.write_bytes(content)
            queries, pages = load_cohort(path, hashlib.sha256(content).hexdigest())
        self.assertEqual(queries, {"test-1": "Which filter is replaced?"})
        self.assertEqual(pages, {})

    def test_pdf_endpoint_only_serves_documents_in_its_catalogue(self):
        from qpaf.pdf_evidence_demo import make_handler

        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            pdf = directory / "catalogued.pdf"
            pdf.write_bytes(b"%PDF-1.5\n")
            documents = {"sample": pdf}
            server = HTTPServer(("127.0.0.1", 0), make_handler(None, documents, directory))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{server.server_port}"
                with urlopen(f"{base}/pdf/sample", timeout=5) as response:
                    self.assertEqual(response.headers.get_content_type(), "application/pdf")
                    self.assertEqual(response.read(), b"%PDF-1.5\n")
                with self.assertRaises(HTTPError) as caught:
                    urlopen(f"{base}/pdf/unknown", timeout=5)
                self.assertEqual(caught.exception.code, 404)
                with self.assertRaises(HTTPError) as caught:
                    urlopen(f"{base}/pdf/../catalogued.pdf", timeout=5)
                self.assertEqual(caught.exception.code, 404)
            finally:
                server.shutdown()
                thread.join(5)
                server.server_close()
