# Demo tìm trang bằng chứng

Trên máy đã chuẩn bị dữ liệu, nhấp đúp **Mo-demo.cmd**. Trình duyệt mở ở http://127.0.0.1:8766/. Nếu chạy bằng PowerShell, dùng `.\demo\pdf-evidence-search\run.ps1 -Port 8766` từ thư mục gốc. Dừng máy chủ đang chạy trong cửa sổ lệnh bằng Ctrl+C.

## Kịch bản trình bày trong một phút

1. Trong **Tìm tự do**, chọn **Doanh thu Healthfirst**. Kết quả đầu là trang 16. Chọn **Phóng to** để đọc số liệu, rồi nhấn Esc. Bật **Xếp lại bằng BGE** để xem thứ hạng BM25 và BGE trên cùng thẻ.
2. Chọn **Thêm PDF / ảnh** hoặc kéo nhiều tệp vào khung tìm kiếm. Gõ từ khóa có trong tài liệu, bấm **Tìm trang**, chọn kết quả và mở trang gốc. Để quay lại dữ liệu mẫu, chọn **Kho mẫu ViDoSeek**.
3. Chọn **Trước và sau BGE**, bấm **Về câu mẫu** rồi **QPAF + BGE**. Với câu hỏi về hydro, trang 7 từ hạng 3 lên hạng 1. Mở bảng bên dưới để xem số liệu của cả 172 câu.
4. Trong **Đối chứng F9 / F7**, câu Ahlstrom cho thấy F9 chọn trang 4 và F7 chọn trang 16. Câu mẫu minh họa sự khác biệt giữa hai cấu hình.

## Cách đọc kết quả

- **Tìm tự do** chạy BM25 trực tiếp trên văn bản. BGE tùy chọn dùng bge-reranker-v2-m3 INT8 trên CPU, chấm tối đa 8 trang có từ khóa khớp. Mỗi trang dùng đoạn văn gần từ khóa, tối đa 800 ký tự, giới hạn cặp đầu vào 256 token. Điểm BM25 dùng để so các trang trong cùng truy vấn. Chế độ này không chạy cổng QPAF và không sinh câu trả lời.
- **Trước và sau BGE** phát lại thứ hạng QPAF và QPAF + BGE trên 20 ứng viên đã lưu. **Đối chứng F9 / F7** ưu tiên hai tệp xếp hạng gốc có độ trễ. Khi cả hai cùng vắng mặt, ứng dụng dùng bảng điểm đã niêm phong ngày 02/11/2026 trong `results/lab/vidoseek/heldout/`, có nhãn riêng và không hiển thị độ trễ L4. Dữ liệu sai SHA-256 sẽ báo lỗi.
- **Tài liệu của tôi** dùng chung giữa các tab của máy chủ cục bộ này. Tối đa 200 trang và 64 MB tổng cộng. Ảnh PNG/JPG và trang PDF không có lớp chữ được đọc bằng OCR tiếng Việt và tiếng Anh. Kết quả phụ thuộc chất lượng bản quét. Gỡ tệp bằng dấu × hoặc dừng máy chủ để bỏ bộ tài liệu trong bộ nhớ. Bản gốc trên máy vẫn nguyên vẹn.

## Dữ liệu cục bộ

Xem [hướng dẫn chuẩn bị kho ViDoSeek](../../docs/reports/tasks/pdf-evidence-demo-20261211/README.md) và [lệnh tạo cohort](../../docs/reports/tasks/external-vidoseek-test172-20261202/README.md). Đặt `cohort.json` trong `.cache/heaven-vidoseek-test172-20261210/`.

Ngoài NumPy, Pillow và pypdfium2, máy demo dùng tesserocr 2.13.0, onnxruntime 1.32.0 và tokenizers 0.22.2. Các tài nguyên bổ sung nằm dưới `.cache/pdf-evidence-demo/` và không được đưa lên Git.

- `tessdata/` chứa `vie.traineddata` và `eng.traineddata` từ [tessdata_fast 4.1.0](https://github.com/tesseract-ocr/tessdata_fast/tree/4.1.0).
- `bge/` chứa `tokenizer.json` và `model_int8.onnx` từ [bản ONNX đã dùng](https://huggingface.co/onnx-community/bge-reranker-v2-m3-ONNX/tree/6f5ff65298512715a1e669753bc754d2bc8f367b). Tệp mô hình nằm trong thư mục onnx của nguồn.
