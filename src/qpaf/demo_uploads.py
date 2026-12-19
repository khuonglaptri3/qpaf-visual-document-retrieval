"""In-memory PDF/image collection and optional CPU reranking for the local demo."""
from contextlib import closing
from functools import lru_cache
from io import BytesIO
from pathlib import Path
import secrets

from PIL import Image, ImageOps
import pypdfium2 as pdfium


MAX_BYTES = 64 * 1024 * 1024
MAX_PAGES = 200


def image_from_bytes(data):
    with Image.open(BytesIO(data), formats=("PNG", "JPEG")) as image:
        if image.width * image.height > 25_000_000:
            raise ValueError("Ảnh quá lớn. Hãy chọn ảnh dưới 25 megapixel.")
        return ImageOps.exif_transpose(image).convert("RGB")


def render(page, size):
    with closing(page.render(scale=size / max(page.get_size()))) as bitmap:
        return bitmap.to_pil().convert("RGB")


class Uploads:
    def __init__(self, assets):
        self.assets = assets
        self.files = {}
        self.pages = {}

    def summary(self):
        return [{"id": key, "name": f["name"], "pages": f["pages"], "ocr": f["ocr"]}
                for key, f in self.files.items()]

    def remove(self, key):
        self.files.pop(key)
        self.pages = {k: v for k, v in self.pages.items() if v["doc"] != key}

    def add(self, name, data):
        if sum(len(f["data"]) for f in self.files.values()) + len(data) > MAX_BYTES:
            raise ValueError("Bộ tài liệu vượt 64 MB. Hãy bỏ bớt tệp.")
        if any(f["data"] == data for f in self.files.values()):
            raise ValueError("Tệp này đã có trong bộ tài liệu.")
        ext = Path(name).suffix.lower()
        mime = {".pdf": "application/pdf", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                ".png": "image/png"}.get(ext)
        if not mime or not data:
            raise ValueError("Chọn tệp PDF, JPG hoặc PNG có nội dung.")
        if len(self.pages) >= MAX_PAGES:
            raise ValueError("Tối đa 200 trang cho mỗi bộ tài liệu.")
        rows = []
        engine = None

        def recognize(image):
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
                            rows.append((native or recognize(render(page, 2000)), not native))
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
        self.files[key] = {"name": name, "data": data, "mime": mime, "pages": len(rows),
                           "ocr": sum(ocr for _, ocr in rows)}
        for number, (text, ocr) in enumerate(rows, 1):
            self.pages[f"{key}-{number}"] = {"doc": key, "number": number, "ocr": ocr,
                                              "text": " ".join(text.split())}

    def preview(self, key):
        item = self.pages[key]
        f = self.files[item["doc"]]
        if f["mime"] == "application/pdf":
            with closing(pdfium.PdfDocument(f["data"])) as pdf, closing(pdf[item["number"] - 1]) as page:
                image = render(page, 1800)
        else:
            image = image_from_bytes(f["data"])
            image.thumbnail((1800, 1800))
        output = BytesIO()
        image.save(output, format="JPEG", quality=90)
        return output.getvalue()


@lru_cache(maxsize=1)
def bge_model(folder):
    from tokenizers import Tokenizer
    import onnxruntime as ort

    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=128)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(str(folder / "model_int8.onnx"), options,
                                   providers=["CPUExecutionProvider"])
    return tokenizer, session


def bge_scores(folder, query, passages):
    import numpy as np

    tokenizer, session = bge_model(folder)
    scores = []
    for passage in passages:
        pair = tokenizer.encode(query, passage)
        fields = {"input_ids": pair.ids, "attention_mask": pair.attention_mask,
                  "token_type_ids": pair.type_ids}
        inputs = {v.name: np.array([fields[v.name]], dtype=np.int64) for v in session.get_inputs()}
        scores.append(float(session.run(None, inputs)[0].flat[0]))
    return scores
