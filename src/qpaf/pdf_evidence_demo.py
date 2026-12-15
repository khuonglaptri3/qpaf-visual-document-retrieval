"""Local PDF retrieval with archived TEST-172 fusion and reranking comparisons."""

import argparse
from collections import defaultdict
from contextlib import closing
from functools import lru_cache
import gzip
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
import math
from pathlib import Path
import re
import shutil
from tempfile import NamedTemporaryFile
from time import perf_counter
from urllib.parse import parse_qs, quote, urlsplit

from .m11.retrieval import bm25_scores


APP_DIR = Path(__file__).resolve().parents[2] / "demo" / "pdf-evidence-search"
BGE_REPLAY = APP_DIR.parents[1] / "docs/reports/tasks/pdf-evidence-bge-demo-20261211/evidence/bge-replay.json"
BGE_REPLAY_SHA = "969704562fff4284aaca58842175049dadbefa6cd16105b397b1acbb4a69979a"
COHORT_SHA = "96cb42e46d2d2309d4dd35dfcf5288b286921424e3dba20a90e3df311f3d6698"
RANKINGS = {
    "f9": ("f9-live-rankings.jsonl", "e286ba36f142350bae45652914f76d833060071f68e11c3db8261613b0e7a5b1"),
    "f7": ("static-qwen4b-live-rankings.jsonl", "754d1e42a9bc443edbceaa10cc750869188839f81293baea9169a7ae68502b6d"),
}
STOPWORDS = set("a an the and of for to in is are does what which how when where who by on at nào là có trong của cho bao nhiêu như thế".split())


def query_terms(query):
    return [word for word in re.findall(r"\w+", query.lower()) if word not in STOPWORDS]


def search_pages(query, texts, limit=3):
    """Index positions ordered by the repository's BM25 score."""
    terms = query_terms(query)
    if not terms or not texts:
        return []
    scores = bm25_scores([" ".join(terms)], texts, k1=1.2, b=0.75)[0]
    hits = [i for i, score in enumerate(scores) if score > 0]
    return sorted(hits, key=lambda i: (-scores[i], i))[:limit]


def checked_bytes(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}. Use the verified TEST-172 data.")
    return data


def load_cohort(path, expected):
    cohort = json.loads(checked_bytes(path, expected))
    queries = cohort["queries"]
    if any(not isinstance(query, str) or not query.strip() for query in queries.values()):
        raise ValueError("The cohort must map query IDs to non-empty question strings")
    pages = {page["page_id"]: page for page in cohort["pages"]}
    return queries, pages


def load_rankings(path, expected, page_ids):
    result = {}
    for line in checked_bytes(path, expected).splitlines():
        row = json.loads(line)
        query_id, order = row["query_id"], row["page_ids"]
        latency = row["latency_ms"]
        if (query_id in result or len(order) < 3 or len(set(order)) != len(order)
                or any(page_id not in page_ids for page_id in order)
                or not math.isfinite(latency) or latency < 0):
            raise ValueError(f"Invalid archived ranking in {path.name}")
        result[query_id] = {"page_ids": order[:3], "latency_ms": latency}
    return result


def load_bge_replay(path, expected, query_ids, page_ids):
    archive = json.loads(checked_bytes(path, expected))
    rows = archive["rows"]
    if rows.keys() != query_ids or archive["sample"] not in rows:
        raise ValueError("The BGE archive and TEST-172 query IDs differ")
    for row in rows.values():
        for arm in ("gate", "bge"):
            top = row[arm]
            if len(top) != 3 or len(set(top)) != 3 or not set(top) <= page_ids:
                raise ValueError("Invalid BGE ranking in the archive")
        before = row["before_rank"]
        best = row["bge"][0]
        if best in row["gate"]:
            valid = before == row["gate"].index(best) + 1
        else:
            valid = isinstance(before, int) and 4 <= before <= 20
        if not valid:
            raise ValueError("Invalid BGE rank movement in the archive")
    return archive


def pdf_index(pages, documents, cache_path):
    import pypdfium2 as pdfium

    stats = [(doc_id, path.stat().st_size, path.stat().st_mtime_ns)
             for doc_id, path in sorted(documents.items())]
    identity = hashlib.sha256(json.dumps([COHORT_SHA, stats]).encode()).hexdigest()
    try:
        with gzip.open(cache_path, "rt", encoding="utf-8") as stream:
            cached = json.load(stream)
        if cached.get("identity") == identity and set(cached.get("texts", {})) == set(pages):
            return cached["texts"], cached["titles"]
    except (OSError, ValueError, EOFError):
        pass

    by_document = defaultdict(list)
    for page_id, page in pages.items():
        by_document[page["document_id"]].append((page_id, page["page_number"]))
    print(f"Indexing native text from {len(documents)} PDFs…", flush=True)
    texts, titles = {}, {}
    for doc_id, path in documents.items():
        with closing(pdfium.PdfDocument(path)) as pdf:
            title = pdf.get_metadata_dict().get("Title", "")
            titles[doc_id] = " ".join(title.split()) or f"Tài liệu {doc_id[:8]}"
            for page_id, number in by_document[doc_id]:
                if not 1 <= number <= len(pdf):
                    raise ValueError(f"Missing page {number} of {path.name}")
                with closing(pdf[number - 1]) as page, closing(page.get_textpage()) as text:
                    texts[page_id] = " ".join(text.get_text_bounded().split())

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=cache_path.parent, delete=False) as temporary:
        pending = Path(temporary.name)
    try:
        with gzip.open(pending, "wt", encoding="utf-8") as stream:
            json.dump({"identity": identity, "texts": texts, "titles": titles},
                      stream, ensure_ascii=False)
        pending.replace(cache_path)
    finally:
        pending.unlink(missing_ok=True)
    return texts, titles


def snippet(text, query):
    if not text:
        return "Trang không có văn bản trích xuất. Mở PDF để xem nội dung."
    terms = sorted(set(query_terms(query)), key=len, reverse=True)
    match = re.search(r"\b(?:" + "|".join(map(re.escape, terms)) + r")\b", text, re.I) if terms else None
    start = max(0, match.start() - 56) if match else 0
    end = min(len(text), start + 166)
    return ("…" if start else "") + text[start:end].strip() + ("…" if end < len(text) else "")


class DemoLibrary:
    def __init__(self, data_root):
        cache = data_root / ".cache" / "heaven-vidoseek-test172-20261210"
        corpus = data_root / "data/raw/vidoseek-e91a92b/pdfs"
        self.queries, self.pages = load_cohort(cache / "cohort.json", COHORT_SHA)
        doc_ids = {p["document_id"] for p in self.pages.values()}
        self.documents = {}
        for path in corpus.rglob("*.pdf"):
            if path.stem in doc_ids:
                if path.stem in self.documents:
                    raise ValueError(f"More than one PDF for {path.stem}")
                self.documents[path.stem] = path
        missing = doc_ids - self.documents.keys()
        if missing:
            raise ValueError(f"Missing {len(missing)} original ViDoSeek PDFs under {corpus}")
        self.rankings = {
            method: load_rankings(cache / filename, digest, self.pages.keys())
            for method, (filename, digest) in RANKINGS.items()
        }
        if any(self.queries.keys() != archive.keys() for archive in self.rankings.values()):
            raise ValueError("The archived rankings and TEST-172 query IDs differ")
        self.bge_replay = load_bge_replay(
            BGE_REPLAY, BGE_REPLAY_SHA, self.queries.keys(), self.pages.keys()
        )
        index_path = data_root / ".cache/pdf-evidence-demo/native-text-v1.json.gz"
        self.texts, self.titles = pdf_index(self.pages, self.documents, index_path)
        self.page_ids = tuple(self.pages)
        self.text_list = [self.texts[page_id] for page_id in self.page_ids]

    def configuration(self):
        different = []
        similar = []
        for qid, query in self.queries.items():
            f9, f7 = (self.rankings[method][qid]["page_ids"] for method in ("f9", "f7"))
            sample = {"id": qid, "query": query}
            (different if f9[0] != f7[0] else similar).append(sample)
        return {"documents": len(self.documents), "pages": len(self.pages),
                "archive_queries": len(self.queries), "top1_differences": len(different),
                "bge_sample": self.bge_replay["sample"], "bge_metrics": self.bge_replay["metrics"],
                "archive": different + similar, "samples": different[:4] + similar[:2]}

    def result(self, page_id, query, rank):
        page = self.pages[page_id]
        doc_id, number = page["document_id"], page["page_number"]
        return {"rank": rank, "page_id": page_id, "title": self.titles[doc_id],
                "document": doc_id[:8], "page": number,
                "snippet": snippet(self.texts[page_id], query),
                "pdf_url": f"/pdf/{quote(doc_id)}#page={number}",
                "preview_url": f"/page/{quote(page_id)}"}

    def search(self, query):
        started = perf_counter()
        ranked = search_pages(query, self.text_list)
        hits = [self.result(self.page_ids[pos], query, rank)
                for rank, pos in enumerate(ranked, 1)]
        return {"query": query, "hits": hits, "elapsed_ms": (perf_counter() - started) * 1000}

    def replay(self, qid, comparison="fusion"):
        query = self.queries[qid]
        if comparison == "bge":
            row = self.bge_replay["rows"][qid]
            return {
                "query": query,
                "arms": {arm: {"hits": [
                    self.result(page_id, query, rank)
                    for rank, page_id in enumerate(row[arm], 1)
                ]} for arm in ("gate", "bge")},
                "movement": {"page": self.pages[row["bge"][0]]["page_number"],
                             "before_rank": row["before_rank"],
                             "relevant": qid == self.bge_replay["sample"]},
            }
        return {"query": query, "arms": {
            method: {"latency_ms": archive[qid]["latency_ms"], "hits": [
                self.result(page_id, query, rank)
                for rank, page_id in enumerate(archive[qid]["page_ids"], 1)
            ]}
            for method, archive in self.rankings.items()
        }}

    @lru_cache(maxsize=24)
    def preview(self, page_id):
        import pypdfium2 as pdfium

        item = self.pages[page_id]
        path = self.documents[item["document_id"]]
        with closing(pdfium.PdfDocument(path)) as pdf, closing(pdf[item["page_number"] - 1]) as page:
            scale = 1400 / max(page.get_size())
            with closing(page.render(scale=scale)) as bitmap:
                image = bitmap.to_pil().convert("RGB")
                output = BytesIO()
                image.save(output, "JPEG", quality=88)
        return output.getvalue()


def make_handler(library, documents, web_root):
    assets = {"/": ("index.html", "text/html; charset=utf-8"),
              "/style.css": ("style.css", "text/css; charset=utf-8"),
              "/app.js": ("app.js", "text/javascript; charset=utf-8")}

    class DemoHandler(BaseHTTPRequestHandler):
        def respond(self, body, content_type, *, cache="no-store"):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def json_result(self, value):
            self.respond(json.dumps(value, ensure_ascii=False).encode("utf-8"),
                         "application/json; charset=utf-8")

        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            route = urlsplit(self.path)
            path = route.path
            if path in assets:
                filename, mime = assets[path]
                file = web_root / filename
                if file.is_file():
                    self.respond(file.read_bytes(), mime)
                else:
                    self.send_error(404)
                return
            if path.startswith("/pdf/"):
                pdf = documents.get(path.removeprefix("/pdf/"))
                if pdf is None:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/pdf")
                self.send_header("Content-Length", str(pdf.stat().st_size))
                self.send_header("Content-Disposition", "inline")
                self.end_headers()
                if self.command != "HEAD":
                    with pdf.open("rb") as stream:
                        shutil.copyfileobj(stream, self.wfile)
                return
            if path.startswith("/page/"):
                page_id = path.removeprefix("/page/")
                if page_id in library.pages:
                    self.respond(library.preview(page_id), "image/jpeg", cache="private, max-age=3600")
                else:
                    self.send_error(404)
                return
            params = parse_qs(route.query)
            if path == "/api/config":
                self.json_result(library.configuration())
            elif path == "/api/search":
                query = params.get("q", [""])[0].strip()
                if not query or len(query) > 500:
                    self.send_error(400, "Enter a query of 1 to 500 characters")
                else:
                    self.json_result(library.search(query))
            elif path == "/api/replay":
                qid = params.get("id", [""])[0]
                comparison = params.get("comparison", ["fusion"])[0]
                if qid in library.queries and comparison in {"fusion", "bge"}:
                    self.json_result(library.replay(qid, comparison))
                else:
                    self.send_error(404)
            else:
                self.send_error(404)

    return DemoHandler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True,
                        help="Original project checkout with the local PDFs and TEST-172 cache")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    try:
        library = DemoLibrary(args.data_root.resolve())
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Cannot load demo data: {exc}\n")
    with HTTPServer(("127.0.0.1", args.port), make_handler(library, library.documents, APP_DIR)) as server:
        print(f"PDF Evidence Search: http://127.0.0.1:{server.server_port}/ "
              f"({len(library.pages)} pages, {len(library.queries)} archived queries).", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
