"""Local PDF evidence search & TEST-172 replay demo server (Report §4.9).

Consolidates the web demo backend, in-memory PDF/image upload with Tesseract OCR,
and optional CPU ONNX BGE reranking into a single self-contained module.

Run:
    python -m qpaf.demo_app --data-root <path-with-local-pdfs-and-cache> --port 8766
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import closing
import csv
from functools import lru_cache
import gzip
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
import math
from pathlib import Path
import re
import secrets
import shutil
from tempfile import NamedTemporaryFile
from time import perf_counter
from urllib.parse import parse_qs, quote, unquote, urlsplit

from .features import bm25_scores

APP_DIR = Path(__file__).resolve().parents[2] / "demo" / "pdf-evidence-search"
RESULTS_DEMO_DIR = APP_DIR.parents[1] / "results" / "demo"
BGE_REPLAY = RESULTS_DEMO_DIR / "bge_replay.json"
BGE_REPLAY_SHA = "969704562fff4284aaca58842175049dadbefa6cd16105b397b1acbb4a69979a"
HISTORICAL_PREDICTIONS = RESULTS_DEMO_DIR / "test_predictions.csv.gz"
HISTORICAL_PREDICTIONS_SHA = "3678f4a20bf4c495c27f3de6c7835a22bfaf435423bb5df20aa61361093bca50"
COHORT_SHA = "96cb42e46d2d2309d4dd35dfcf5288b286921424e3dba20a90e3df311f3d6698"
RANKINGS = {
    "f9": ("f9-live-rankings.jsonl", "e286ba36f142350bae45652914f76d833060071f68e11c3db8261613b0e7a5b1"),
    "f7": ("static-qwen4b-live-rankings.jsonl", "754d1e42a9bc443edbceaa10cc750869188839f81293baea9169a7ae68502b6d"),
}
STOPWORDS = set(
    "a an the and of for to in is are does what which how when where who by on at "
    "nào là có trong của cho bao nhiêu như thế".split()
)
MAX_BYTES = 64 * 1024 * 1024
MAX_PAGES = 200


# ---------------------------------------------------------------------------
# Upload & optional CPU BGE ONNX reranker helpers (§4.9.1, §4.9.4)
# ---------------------------------------------------------------------------

def image_from_bytes(data: bytes):
    from PIL import Image, ImageOps

    with Image.open(BytesIO(data), formats=("PNG", "JPEG")) as image:
        if image.width * image.height > 25_000_000:
            raise ValueError("Ảnh quá lớn. Hãy chọn ảnh dưới 25 megapixel.")
        return ImageOps.exif_transpose(image).convert("RGB")


def render_pdf_page(page, size: int):
    with closing(page.render(scale=size / max(page.get_size()))) as bitmap:
        return bitmap.to_pil().convert("RGB")


class Uploads:
    """In-memory PDF/image collection with optional Vietnamese + English OCR."""

    def __init__(self, assets: Path):
        self.assets = assets
        self.files: dict[str, dict] = {}
        self.pages: dict[str, dict] = {}

    def summary(self) -> list[dict]:
        return [
            {"id": key, "name": f["name"], "pages": f["pages"], "ocr": f["ocr"]}
            for key, f in self.files.items()
        ]

    def remove(self, key: str) -> None:
        self.files.pop(key)
        self.pages = {k: v for k, v in self.pages.items() if v["doc"] != key}

    def add(self, name: str, data: bytes) -> None:
        if sum(len(f["data"]) for f in self.files.values()) + len(data) > MAX_BYTES:
            raise ValueError("Bộ tài liệu vượt 64 MB. Hãy bỏ bớt tệp.")
        if any(f["data"] == data for f in self.files.values()):
            raise ValueError("Tệp này đã có trong bộ tài liệu.")
        ext = Path(name).suffix.lower()
        mime = {
            ".pdf": "application/pdf",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
        }.get(ext)
        if not mime or not data:
            raise ValueError("Chọn tệp PDF, JPG hoặc PNG có nội dung.")
        if len(self.pages) >= MAX_PAGES:
            raise ValueError("Tối đa 200 trang cho mỗi bộ tài liệu.")

        from PIL import Image
        import pypdfium2 as pdfium

        rows: list[tuple[str, bool]] = []
        engine = None

        def recognize(image) -> str:
            nonlocal engine
            if engine is None:
                try:
                    from tesserocr import PyTessBaseAPI

                    engine = PyTessBaseAPI(path=str(self.assets / "tessdata"), lang="vie+eng")
                except (ImportError, RuntimeError) as exc:
                    raise ValueError("Thiếu OCR tiếng Việt và tiếng Anh trên máy.") from exc
            image.thumbnail((2400, 2400))
            engine.SetImage(image)
            return engine.GetUTF8Text()

        try:
            if ext == ".pdf":
                with closing(pdfium.PdfDocument(data)) as pdf:
                    if len(pdf) + len(self.pages) > MAX_PAGES:
                        raise ValueError("Tối đa 200 trang cho mỗi bộ tài liệu.")
                    for i in range(len(pdf)):
                        with closing(pdf[i]) as page, closing(page.get_textpage()) as text:
                            native = text.get_text_bounded().strip()
                            rows.append((native or recognize(render_pdf_page(page, 2000)), not native))
            else:
                if not data.startswith(b"\x89PNG" if ext == ".png" else b"\xff\xd8"):
                    raise ValueError("Định dạng ảnh không khớp tên tệp.")
                rows.append((recognize(image_from_bytes(data)), True))
        except (pdfium.PdfiumError, OSError, Image.DecompressionBombError, RuntimeError) as exc:
            raise ValueError("Không đọc được tệp. Kiểm tra định dạng hoặc mật khẩu PDF.") from exc
        finally:
            if engine is not None:
                engine.End()

        if not any(text.strip() for text, _ in rows):
            raise ValueError("Không nhận diện được chữ. Hãy thử bản rõ hơn.")
        key = secrets.token_hex(16)
        self.files[key] = {
            "name": name,
            "data": data,
            "mime": mime,
            "pages": len(rows),
            "ocr": sum(ocr for _, ocr in rows),
        }
        for number, (text, ocr) in enumerate(rows, 1):
            self.pages[f"{key}-{number}"] = {
                "doc": key,
                "number": number,
                "ocr": ocr,
                "text": " ".join(text.split()),
            }

    def preview(self, key: str) -> bytes:
        import pypdfium2 as pdfium

        item = self.pages[key]
        f = self.files[item["doc"]]
        if f["mime"] == "application/pdf":
            with closing(pdfium.PdfDocument(f["data"])) as pdf, closing(pdf[item["number"] - 1]) as page:
                image = render_pdf_page(page, 1800)
        else:
            image = image_from_bytes(f["data"])
            image.thumbnail((1800, 1800))
        output = BytesIO()
        image.save(output, format="JPEG", quality=90)
        return output.getvalue()


@lru_cache(maxsize=1)
def _bge_onnx_model(folder: Path):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=256)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(
        str(folder / "model_int8.onnx"),
        options,
        providers=["CPUExecutionProvider"],
    )
    return tokenizer, session


def bge_scores(folder: Path, query: str, passages: list[str]) -> list[float]:
    """Score query-passage pairs with CPU INT8 ONNX bge-reranker-v2-m3."""
    import numpy as np

    tokenizer, session = _bge_onnx_model(folder)
    scores = []
    for passage in passages:
        pair = tokenizer.encode(query, passage)
        fields = {
            "input_ids": pair.ids,
            "attention_mask": pair.attention_mask,
            "token_type_ids": pair.type_ids,
        }
        inputs = {v.name: np.array([fields[v.name]], dtype=np.int64) for v in session.get_inputs()}
        scores.append(float(session.run(None, inputs)[0].flat[0]))
    return scores


# ---------------------------------------------------------------------------
# Search, SHA-256 verified archive loaders, and HTTP server (§4.9)
# ---------------------------------------------------------------------------

def query_terms(query: str) -> list[str]:
    return [word for word in re.findall(r"\w+", query.lower()) if word not in STOPWORDS]


def bm25_hits(query: str, texts: list[str], limit: int) -> list[tuple[int, float]]:
    terms = query_terms(query)
    if not terms or not texts:
        return []
    scores = bm25_scores([" ".join(terms)], texts, k1=1.2, b=0.75)[0]
    hits = [i for i, score in enumerate(scores) if score > 0]
    return [(i, float(scores[i])) for i in sorted(hits, key=lambda i: (-scores[i], i))[:limit]]


def search_pages(query: str, texts: list[str], limit: int = 3) -> list[int]:
    return [i for i, _ in bm25_hits(query, texts, limit)]


def checked_bytes(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}. Use the verified TEST-172 data.")
    return data


def load_cohort(path: Path, expected: str):
    cohort = json.loads(checked_bytes(path, expected))
    queries = cohort["queries"]
    if any(not isinstance(query, str) or not query.strip() for query in queries.values()):
        raise ValueError("The cohort must map query IDs to non-empty question strings")
    pages = {page["page_id"]: page for page in cohort["pages"]}
    return queries, pages


def load_rankings(path: Path, expected: str, page_ids):
    result = {}
    for line in checked_bytes(path, expected).splitlines():
        row = json.loads(line)
        query_id, order = row["query_id"], row["page_ids"]
        latency = row["latency_ms"]
        if (
            query_id in result
            or len(order) < 3
            or len(set(order)) != len(order)
            or any(page_id not in page_ids for page_id in order)
            or not math.isfinite(latency)
            or latency < 0
        ):
            raise ValueError(f"Invalid archived ranking in {path.name}")
        result[query_id] = {"page_ids": order[:3], "latency_ms": latency}
    return result


def historical_rankings(pages):
    """Archived F7/F9 candidate pool from results/demo/test_predictions.csv.gz."""
    data = checked_bytes(HISTORICAL_PREDICTIONS, HISTORICAL_PREDICTIONS_SHA)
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


def load_bge_replay(path: Path, expected: str, query_ids, page_ids):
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


def pdf_index(pages, documents, cache_path: Path):
    import pypdfium2 as pdfium

    stats = [(doc_id, path.stat().st_size, path.stat().st_mtime_ns) for doc_id, path in sorted(documents.items())]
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
    print(f"Indexing native text from {len(documents)} PDFs...", flush=True)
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
            json.dump({"identity": identity, "texts": texts, "titles": titles}, stream, ensure_ascii=False)
        pending.replace(cache_path)
    finally:
        pending.unlink(missing_ok=True)
    return texts, titles


def snippet(text: str, query: str, length: int = 190) -> str:
    if not text:
        return "Trang không có văn bản trích xuất. Mở PDF để xem nội dung."
    terms = sorted(set(query_terms(query)), key=len, reverse=True)
    matches = re.finditer(r"\b(?:" + "|".join(map(re.escape, terms)) + r")\b", text, re.I) if terms else ()
    start, best = 0, 0
    for i, match in enumerate(matches):
        if i >= 250:
            break
        offset = max(0, match.start() - 45)
        words = set(re.findall(r"\w+", text[offset : offset + length].lower()))
        count = len(words.intersection(terms))
        if count > best:
            start, best = offset, count
            if count == len(terms):
                break
    end = min(len(text), start + length)
    return ("..." if start else "") + text[start:end].strip() + ("..." if end < len(text) else "")


class DemoLibrary:
    def __init__(self, data_root: Path):
        self.assets = data_root / ".cache" / "pdf-evidence-demo"
        self.uploads = Uploads(self.assets)
        cache = data_root / ".cache" / "heaven-vidoseek-test172-20261210"
        corpus = data_root / "data" / "raw" / "vidoseek-e91a92b" / "pdfs"
        self.queries, self.pages = load_cohort(cache / "cohort.json", COHORT_SHA)
        doc_ids = {p["document_id"] for p in self.pages.values()}
        self.documents: dict[str, Path] = {}
        for path in corpus.rglob("*.pdf"):
            if path.stem in doc_ids:
                if path.stem in self.documents:
                    raise ValueError(f"More than one PDF for {path.stem}")
                self.documents[path.stem] = path
        missing = doc_ids - self.documents.keys()
        if missing:
            raise ValueError(f"Missing {len(missing)} original ViDoSeek PDFs under {corpus}")
        self.historical = not any((cache / filename).exists() for filename, _ in RANKINGS.values())
        self.rankings = (
            historical_rankings(self.pages)
            if self.historical
            else {
                method: load_rankings(cache / filename, digest, self.pages.keys())
                for method, (filename, digest) in RANKINGS.items()
            }
        )
        if any(self.queries.keys() != archive.keys() for archive in self.rankings.values()):
            raise ValueError("The archived rankings and TEST-172 query IDs differ")
        self.bge_replay = load_bge_replay(BGE_REPLAY, BGE_REPLAY_SHA, self.queries.keys(), self.pages.keys())
        index_path = self.assets / "native-text-v1.json.gz"
        self.texts, self.titles = pdf_index(self.pages, self.documents, index_path)
        self.page_ids = tuple(self.pages)
        self.text_list = [self.texts[page_id] for page_id in self.page_ids]

    def configuration(self) -> dict:
        different, similar = [], []
        for qid, query in self.queries.items():
            f9, f7 = (self.rankings[method][qid]["page_ids"] for method in ("f9", "f7"))
            sample = {"id": qid, "query": query}
            (different if f9[0] != f7[0] else similar).append(sample)
        different.sort(key=lambda item: "Ahlstrom" not in item["query"])
        return {
            "documents": len(self.documents),
            "pages": len(self.pages),
            "historical": self.historical,
            "uploads": self.uploads.summary(),
            "reranker": all((self.assets / "bge" / f).is_file() for f in ("tokenizer.json", "model_int8.onnx")),
            "archive_queries": len(self.queries),
            "top1_differences": len(different),
            "bge_sample": self.bge_replay["sample"],
            "bge_metrics": self.bge_replay["metrics"],
            "archive": different + similar,
            "samples": different[:4] + similar[:2],
        }

    def result(self, page_id: str, query: str, rank: int) -> dict:
        page = self.pages[page_id]
        doc_id, number = page["document_id"], page["page_number"]
        return {
            "rank": rank,
            "page_id": page_id,
            "title": self.titles[doc_id],
            "document": doc_id[:8],
            "page": number,
            "snippet": snippet(self.texts[page_id], query),
            "pdf_url": f"/pdf/{quote(doc_id)}#page={number}",
            "preview_url": f"/page/{quote(page_id)}",
        }

    def search(self, query: str, uploaded: bool = False, rerank: bool = False) -> dict:
        started = perf_counter()
        ids = list(self.uploads.pages) if uploaded else self.page_ids
        texts = [self.uploads.pages[k]["text"] for k in ids] if uploaded else self.text_list
        ranked = bm25_hits(query, texts, 8 if rerank else 3)
        order = list(range(len(ranked)))
        if rerank and ranked:
            scores = bge_scores(self.assets / "bge", query, [snippet(texts[i], query, 800) for i, _ in ranked])
            order.sort(key=lambda j: -scores[j])
        hits = []
        for rank, j in enumerate(order[:3], 1):
            pos, score = ranked[j]
            key = ids[pos]
            if uploaded:
                page = self.uploads.pages[key]
                doc = self.uploads.files[page["doc"]]
                pdf = doc["mime"] == "application/pdf"
                number = page["number"]
                hit = {
                    "rank": rank,
                    "page_id": key,
                    "title": doc["name"],
                    "page": number,
                    "snippet": snippet(texts[pos], query),
                    "ocr": page["ocr"],
                    "image": not pdf,
                    "pdf_url": "/file/" + page["doc"] + (f"#page={number}" if pdf else ""),
                    "preview_url": "/preview/" + key,
                }
            else:
                hit = self.result(key, query, rank)
            hit.update(bm25=round(score, 3), before=j + 1)
            hits.append(hit)
        return {
            "query": query,
            "terms": query_terms(query),
            "hits": hits,
            "candidates": len(ranked),
            "elapsed_ms": (perf_counter() - started) * 1000.0,
        }

    def replay(self, qid: str, comparison: str = "fusion") -> dict:
        query = self.queries[qid]
        if comparison == "bge":
            row = self.bge_replay["rows"][qid]
            return {
                "query": query,
                "arms": {
                    arm: {"hits": [self.result(page_id, query, rank) for rank, page_id in enumerate(row[arm], 1)]}
                    for arm in ("gate", "bge")
                },
                "movement": {
                    "page": self.pages[row["bge"][0]]["page_number"],
                    "before_rank": row["before_rank"],
                    "relevant": qid == self.bge_replay["sample"],
                },
            }
        return {
            "query": query,
            "arms": {
                method: {
                    "latency_ms": archive[qid]["latency_ms"],
                    "hits": [self.result(page_id, query, rank) for rank, page_id in enumerate(archive[qid]["page_ids"], 1)],
                }
                for method, archive in self.rankings.items()
            },
        }

    @lru_cache(maxsize=24)
    def preview(self, page_id: str) -> bytes:
        import pypdfium2 as pdfium

        item = self.pages[page_id]
        path = self.documents[item["document_id"]]
        with closing(pdfium.PdfDocument(path)) as pdf, closing(pdf[item["page_number"] - 1]) as page:
            image = render_pdf_page(page, 1400)
            output = BytesIO()
            image.save(output, "JPEG", quality=88)
        return output.getvalue()


def make_handler(library, documents, web_root: Path):
    assets = {
        "/": ("index.html", "text/html; charset=utf-8"),
        "/style.css": ("style.css", "text/css; charset=utf-8"),
        "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    }

    class DemoHandler(BaseHTTPRequestHandler):
        def handle(self):
            try:
                super().handle()
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                return

        def log_request(self, *args):
            pass

        def local_request(self) -> bool:
            port = self.server.server_port
            host = self.headers.get("Host", "")
            return (
                host in {f"127.0.0.1:{port}", f"localhost:{port}"}
                and self.headers.get("Sec-Fetch-Site") not in {"cross-site", "same-site"}
                and self.headers.get("Origin", "http://" + host) == "http://" + host
            )

        def respond(self, body: bytes, content_type: str, *, cache: str = "no-store") -> None:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def json_result(self, value) -> None:
            self.respond(json.dumps(value, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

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
                    library.uploads.add(name, self.rfile.read(length))
                elif (
                    self.path.startswith("/api/remove/")
                    and self.path.removeprefix("/api/remove/") in library.uploads.files
                ):
                    library.uploads.remove(self.path.removeprefix("/api/remove/"))
                else:
                    self.send_error(404)
                    return
                self.json_result({"files": library.uploads.summary()})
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
                if path.startswith("/file/") and key in library.uploads.files:
                    item = library.uploads.files[key]
                    self.respond(item["data"], item["mime"])
                elif path.startswith("/preview/") and key in library.uploads.pages:
                    self.respond(library.uploads.preview(key), "image/jpeg")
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
                    try:
                        self.json_result(
                            library.search(
                                query,
                                params.get("scope") == ["uploads"],
                                params.get("rerank") == ["1"],
                            )
                        )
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Checkout directory containing local PDFs (data/) and TEST-172 cache (.cache/)",
    )
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()
    try:
        library = DemoLibrary(args.data_root.resolve())
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Cannot load demo data: {exc}\n")
    with HTTPServer(("127.0.0.1", args.port), make_handler(library, library.documents, APP_DIR)) as server:
        print(
            f"PDF Evidence Search: http://127.0.0.1:{server.server_port}/ "
            f"({len(library.pages)} pages, {len(library.queries)} archived queries).",
            flush=True,
        )
        if args.open_browser:
            import webbrowser

            webbrowser.open(f"http://127.0.0.1:{server.server_port}/")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
