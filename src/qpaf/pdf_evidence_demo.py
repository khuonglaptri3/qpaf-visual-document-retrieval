"""Local PDF retrieval with archived TEST-172 fusion and reranking comparisons."""

import argparse
from collections import defaultdict
from contextlib import closing
import csv
from functools import lru_cache
import gzip
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import math
from pathlib import Path
import re
import shutil
from tempfile import NamedTemporaryFile
from threading import Lock
from time import perf_counter
from urllib.parse import parse_qs, quote, unquote, urlsplit

from .m11.retrieval import bm25_scores
from .m13.vidoseek import parse_vidoseek_annotations
from .demo_uploads import MAX_BYTES, Uploads, bge_scores


APP_DIR = Path(__file__).resolve().parents[2] / "demo" / "pdf-evidence-search"
BGE_REPLAY = APP_DIR.parents[1] / "docs/reports/tasks/pdf-evidence-bge-demo-20261211/evidence/bge-replay.json"
BGE_REPLAY_SHA = "969704562fff4284aaca58842175049dadbefa6cd16105b397b1acbb4a69979a"
COHORT_SHA = "96cb42e46d2d2309d4dd35dfcf5288b286921424e3dba20a90e3df311f3d6698"
ANNOTATIONS_SHA = "ca4949bfc16231d129cd7565f20e07683854ab5aa8d05f05a86a12a9b71a7fab"
RANKINGS = {
    "f9": ("f9-live-rankings.jsonl", "e286ba36f142350bae45652914f76d833060071f68e11c3db8261613b0e7a5b1"),
    "f7": ("static-qwen4b-live-rankings.jsonl", "754d1e42a9bc443edbceaa10cc750869188839f81293baea9169a7ae68502b6d"),
}
STOPWORDS = set("a an the and of for to in is are does what which how when where who by on at nào là có trong của cho bao nhiêu như thế".split())
# PDFium must never be called concurrently, even for different documents.
PDF_LOCK = Lock()
BGE_LOCK = Lock()


def query_terms(query):
    return [word for word in re.findall(r"\w+", query.lower()) if word not in STOPWORDS]


def bm25_hits(query, texts, limit):
    terms = query_terms(query)
    if not terms or not texts:
        return []
    scores = bm25_scores([" ".join(terms)], texts, k1=1.2, b=0.75)[0]
    hits = [i for i, score in enumerate(scores) if score > 0]
    return [(i, float(scores[i])) for i in sorted(hits, key=lambda i: (-scores[i], i))[:limit]]


def search_pages(query, texts, limit=3):
    return [i for i, _ in bm25_hits(query, texts, limit)]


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


def load_references(path, queries, pages):
    """Each original TEST-172 question has one unique text and one reference page."""
    if not path.is_file():
        return {}
    annotations = parse_vidoseek_annotations(json.loads(checked_bytes(path, ANNOTATIONS_SHA)))
    originals = {row["query_id"]: row["text"] for row in annotations.queries}
    references = {}
    for qid, query in queries.items():
        labels = annotations.qrels.get(qid, {})
        if (originals.get(qid) != query or query in references or len(labels) != 1
                or not labels.keys() <= pages.keys()):
            raise ValueError(f"Invalid ViDoSeek reference for {qid}")
        page_id = next(iter(labels))
        page = pages[page_id]
        references[query] = {
            "page_id": page_id, "page": page["page_number"],
            "pdf_url": f"/pdf/{quote(page['document_id'])}#page={page['page_number']}",
        }
    return references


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


def historical_rankings(pages):
    """Archived candidate pool from Nov 2. It contains no measured latency."""
    path = APP_DIR.parents[1] / "results/lab/vidoseek/heldout/test_predictions.csv.gz"
    data = checked_bytes(path, "3678f4a20bf4c495c27f3de6c7835a22bfaf435423bb5df20aa61361093bca50")
    groups = defaultdict(list)
    for row in csv.DictReader(gzip.decompress(data).decode("utf-8").splitlines()):
        if row["page_id"] not in pages:
            raise ValueError("Unknown historical page")
        groups[row["query_id"]].append(row)
    result = {}
    for method, field in (("f7", "f7_static_qwen4b"), ("f9", "f9_qpaf_qwen4b")):
        result[method] = {}
        for qid, rows in groups.items():
            top = sorted(rows, key=lambda row: (-float(row[field]), row["page_id"]))[:3]
            result[method][qid] = {"page_ids": [r["page_id"] for r in top], "latency_ms": None}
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


def snippet(text, query, length=190):
    if not text:
        return "Trang không có văn bản trích xuất. Mở PDF để xem nội dung."
    terms = sorted(set(query_terms(query)), key=len, reverse=True)
    # Prefer a passage containing several distinct query terms.
    matches = re.finditer(r"\b(?:" + "|".join(map(re.escape, terms)) + r")\b", text, re.I) if terms else ()
    start, best = 0, 0
    for i, match in enumerate(matches):
        if i >= 250:
            break
        offset = max(0, match.start() - 45)
        words = set(re.findall(r"\w+", text[offset:offset + length].lower()))
        count = len(words.intersection(terms))
        if count > best:
            start, best = offset, count
            if count == len(terms):
                break
    end = min(len(text), start + length)
    return ("…" if start else "") + text[start:end].strip() + ("…" if end < len(text) else "")


class DemoLibrary:
    def __init__(self, data_root):
        self.assets = data_root / ".cache/pdf-evidence-demo"
        self.uploads = Uploads(self.assets)
        cache = data_root / ".cache" / "heaven-vidoseek-test172-20261210"
        corpus = data_root / "data/raw/vidoseek-e91a92b/pdfs"
        self.queries, self.pages = load_cohort(cache / "cohort.json", COHORT_SHA)
        self.references = load_references(corpus.parent / "vidoseek.json", self.queries, self.pages)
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
        self.historical = not any((cache / filename).exists() for filename, _ in RANKINGS.values())
        self.rankings = historical_rankings(self.pages) if self.historical else {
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

    def upload_summary(self):
        with PDF_LOCK:
            return self.uploads.summary()

    def configuration(self):
        different = []
        similar = []
        for qid, query in self.queries.items():
            f9, f7 = (self.rankings[method][qid]["page_ids"] for method in ("f9", "f7"))
            sample = {"id": qid, "query": query}
            (different if f9[0] != f7[0] else similar).append(sample)
        different.sort(key=lambda item: "Ahlstrom" not in item["query"])
        return {"documents": len(self.documents), "pages": len(self.pages),
                "historical": self.historical, "uploads": self.upload_summary(),
                "reranker": all((self.assets / "bge" / f).is_file() for f in ("tokenizer.json", "model_int8.onnx")),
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

    @lru_cache(maxsize=32)
    def sample_candidates(self, query):
        return bm25_hits(query, self.text_list, 8)

    @lru_cache(maxsize=32)
    def sample_scores(self, query, passages):
        return bge_scores(self.assets / "bge", query, passages)

    def search(self, query, uploaded=False, rerank=False):
        started = perf_counter()
        if uploaded:
            # Snapshot text and metadata only. Do not hold the PDF lock during scoring.
            with PDF_LOCK:
                pages = self.uploads.pages.copy()
                docs = {k: (f["name"], f["mime"]) for k, f in self.uploads.files.items()}
            ids = list(pages)
            texts = [pages[k]["text"] for k in ids]
            ranked = bm25_hits(query, texts, 8 if rerank else 3)
        else:
            ids, texts = self.page_ids, self.text_list
            ranked = self.sample_candidates(query)[:8 if rerank else 3]
        order = list(range(len(ranked)))
        cached = False
        if rerank and ranked:
            passages = tuple(snippet(texts[i], query, 800) for i, _ in ranked)
            with BGE_LOCK:
                if uploaded:
                    scores = bge_scores(self.assets / "bge", query, passages)
                else:
                    hits_before = self.sample_scores.cache_info().hits
                    scores = self.sample_scores(query, passages)
                    cached = self.sample_scores.cache_info().hits > hits_before
            order.sort(key=lambda j: -scores[j])
        hits = []
        for rank, j in enumerate(order[:3], 1):
            pos, score = ranked[j]
            key = ids[pos]
            if uploaded:
                page = pages[key]
                title, mime = docs[page["doc"]]
                pdf = mime == "application/pdf"
                number = page["number"]
                hit = {"rank": rank, "page_id": key, "title": title, "page": number,
                       "snippet": snippet(texts[pos], query), "ocr": page["ocr"], "image": not pdf,
                       "pdf_url": "/file/" + page["doc"] + (f"#page={number}" if pdf else ""),
                       "preview_url": "/preview/" + key}
            else:
                hit = self.result(key, query, rank)
            hit.update(bm25=round(score, 3), before=j + 1)
            hits.append(hit)
        return {"query": query, "terms": query_terms(query), "hits": hits, "candidates": len(ranked),
                "reference": None if uploaded else self.references.get(query),
                "cached": cached, "elapsed_ms": (perf_counter() - started) * 1000}

    def replay(self, qid, comparison="fusion"):
        query = self.queries[qid]
        reference = self.references.get(query)
        if comparison == "bge":
            row = self.bge_replay["rows"][qid]
            return {
                "query": query, "reference": reference,
                "arms": {arm: {"hits": [
                    self.result(page_id, query, rank)
                    for rank, page_id in enumerate(row[arm], 1)
                ]} for arm in ("gate", "bge")},
                "movement": {"page": self.pages[row["bge"][0]]["page_number"],
                             "before_rank": row["before_rank"],
                             "relevant": reference is not None and row["bge"][0] == reference["page_id"]},
            }
        return {"query": query, "reference": reference, "arms": {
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
        def handle(self):
            try:
                super().handle()
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                # Switching results cancels an in-flight preview in the browser.
                return

        def log_request(self, *args):
            # Queries and file identifiers should not be persisted in server logs.
            pass

        def local_request(self):
            port = self.server.server_port
            host = self.headers.get("Host", "")
            return (host in {f"127.0.0.1:{port}", f"localhost:{port}"}
                    and self.headers.get("Sec-Fetch-Site") not in {"cross-site", "same-site"}
                    and self.headers.get("Origin", "http://" + host) == "http://" + host)

        def respond(self, body, content_type, *, cache="no-store"):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def json_result(self, value):
            self.respond(json.dumps(value, ensure_ascii=False).encode("utf-8"),
                         "application/json; charset=utf-8")

        def do_HEAD(self):
            self.do_GET()

        def do_POST(self):
            if not self.local_request() or self.headers.get("X-Demo") != "local":
                self.send_error(403)
                return
            try:
                if self.path == "/api/upload":
                    length = int(self.headers.get("Content-Length", 0))
                    if not 0 < length <= MAX_BYTES:
                        raise ValueError("Tệp trống hoặc lớn hơn 64 MB.")
                    name = unquote(self.headers.get("X-Filename", ""))[:255]
                    data = self.rfile.read(length)
                    with PDF_LOCK:
                        library.uploads.add(name, data)
                elif self.path.startswith("/api/remove/"):
                    key = self.path.removeprefix("/api/remove/")
                    with PDF_LOCK:
                        if key in library.uploads.files:
                            library.uploads.remove(key)
                else:
                    self.send_error(404)
                    return
                self.json_result({"files": library.upload_summary()})
            except ValueError as exc:
                self.json_result({"error": str(exc)})

        def do_GET(self):
            if not self.local_request():
                self.send_error(403)
                return
            route = urlsplit(self.path)
            path = route.path
            if path.startswith("/file/") or path.startswith("/preview/"):
                key = path.split("/", 2)[2]
                with PDF_LOCK:
                    if path.startswith("/file/"):
                        item = library.uploads.files.get(key)
                        result = (item["data"], item["mime"]) if item else None
                    else:
                        result = (library.uploads.preview(key), "image/jpeg") if key in library.uploads.pages else None
                if result:
                    self.respond(*result)
                else:
                    self.send_error(404)
                return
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
                    with PDF_LOCK:
                        image = library.preview(page_id)
                    self.respond(image, "image/jpeg", cache="private, max-age=3600")
                else:
                    self.send_error(404)
                return
            params = parse_qs(route.query)
            if path == "/api/config":
                self.json_result(library.configuration())
            elif path == "/api/uploads":
                self.json_result({"files": library.upload_summary()})
            elif path == "/api/search":
                query = params.get("q", [""])[0].strip()
                if not query or len(query) > 500:
                    self.send_error(400, "Enter a query of 1 to 500 characters")
                else:
                    try:
                        self.json_result(library.search(query, params.get("scope") == ["uploads"],
                                                       params.get("rerank") == ["1"]))
                    except (ImportError, OSError, RuntimeError):
                        self.json_result({"error": "Không chạy được BGE. Hãy tắt BGE và thử lại."})
            elif path == "/api/replay":
                qid = params.get("id", [""])[0]
                comparison = params.get("comparison", ["fusion"])[0]
                if qid in library.queries and comparison in {"fusion", "bge"}:
                    record = library.replay(qid, comparison)
                    record["terms"] = query_terms(record["query"])
                    self.json_result(record)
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
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()
    try:
        library = DemoLibrary(args.data_root.resolve())
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Cannot load demo data: {exc}\n")
    with ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(library, library.documents, APP_DIR)) as server:
        print(f"PDF Evidence Search: http://127.0.0.1:{server.server_port}/ "
              f"({len(library.pages)} pages, {len(library.queries)} archived queries).", flush=True)
        if args.open_browser:
            import webbrowser
            webbrowser.open(f"http://127.0.0.1:{server.server_port}/")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
