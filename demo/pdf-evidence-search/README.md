# Demo tìm trang bằng chứng (Report §4.9)

Chạy từ gốc repo bằng PowerShell:

```powershell
.\demo\pdf-evidence-search\run.ps1 -Port 8766
```

Sau đó mở `http://127.0.0.1:8766/` (hoặc nhấp đúp `Mo-demo.cmd` nếu `data/` và `.cache/` ở cùng thư mục gốc). Dừng máy chủ bằng `Ctrl+C`.

## 4 kịch bản minh họa (§4.9)

1. **Tìm tự do (§4.9.1):** Tìm `"Healthfirst annual revenue"` — BM25 đưa trang 16 lên hạng 1; phóng to để xác minh `$14 billion` và `1.8 million members`. Bật tùy chọn **Xếp lại bằng BGE** để chạy `bge-reranker-v2-m3` INT8 ONNX cục bộ trên CPU.
2. **Đối chứng F9 / F7 (§4.9.2):** Replay kết quả ViDoSeek TEST-172 (`results/demo/test_predictions.csv.gz` hoặc file online ranking trong `.cache/`). Với câu hỏi Ahlstrom, F9 đưa trang 4 lên đầu còn F7 xếp trang 16 trước.
3. **Trước và sau BGE (§4.9.3):** Replay 20 ứng viên TEST-172 từ `results/demo/bge_replay.json`. Với câu hỏi chi phí hydro 2016, QPAF xếp trang bìa hạng 1 và bảng chi phí hạng 3; BGE đưa trang 7 lên hạng 1.
4. **Tải PDF / ảnh cá nhân (§4.9.4):** Kéo thả PDF hoặc ảnh PNG/JPG (tối đa 200 trang, 64 MB). Trang ảnh hoặc PDF scan tự động chạy OCR tiếng Việt + tiếng Anh qua Tesseract (`vie+eng`).

## Cài đặt phụ thuộc cục bộ

```powershell
pip install -e ".[demo]"       # Tối thiểu: numpy, Pillow, pypdfium2
pip install -e ".[demo-full]"  # Đầy đủ: thêm tesserocr (OCR) và onnxruntime/tokenizers (CPU BGE)
```

Dữ liệu cục bộ nằm ngoài Git dưới `--data-root`:
- `data/raw/vidoseek-e91a92b/pdfs/`: 292 tệp PDF ViDoSeek gốc.
- `.cache/heaven-vidoseek-test172-20261210/cohort.json`: cohort TEST-172 (kiểm SHA-256).
- `.cache/pdf-evidence-demo/tessdata/` (`vie.traineddata`, `eng.traineddata`) và `.cache/pdf-evidence-demo/bge/` (`tokenizer.json`, `model_int8.onnx`) nếu bật OCR & BGE cục bộ.
