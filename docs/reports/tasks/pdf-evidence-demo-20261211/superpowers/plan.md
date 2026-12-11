# Kế hoạch triển khai demo tìm trang PDF

**Mục tiêu** Một web demo offline dùng được khi bảo vệ, với tìm PDF tự do, mở trang nguồn và trình diễn đóng góp của QPAF.

**Kiến trúc** Máy chủ Python chỉ phục vụ ở localhost. Tìm tự do dùng BM25 hiện có. Replay đọc thứ hạng niêm phong F9/F7 và ánh xạ PDF theo page ID. HTML, CSS, JavaScript đọc qua API cùng origin.

**Đặc tả** [spec.md](spec.md)

## Task 1 — Kho PDF và API
- [x] Trong `tests/test_pdf_evidence_demo.py`, viết kiểm tra BM25 xếp trang hợp lệ, thứ tự replay cố định và yêu cầu tài liệu ngoài danh sách trả 404. Chạy RED trước.
- [x] Viết `src/qpaf/pdf_evidence_demo.py` và `demo/pdf-evidence-search/run.ps1` để đọc dữ liệu cục bộ, kiểm hash thứ hạng, dùng BM25 repo, mở ảnh/PDF đúng trang và phục vụ các API. Chạy lại cùng bộ test.

## Task 2 — Luồng trình diễn và đối chứng
- [x] Viết bài kiểm tra trình duyệt đi qua cả hai chế độ, kiểm trang nguồn và phần bằng chứng. Chạy RED.
- [x] Viết giao diện tìm kiếm, danh sách top-3, bộ xem trang và phần đóng góp có nguồn. Chạy lại kiểm tra với dữ liệu thật trên máy tính và mobile.

## Task 3 — Bàn giao
- [x] Kiểm thử bộ repo và lỗi đầu vào. Ghi lệnh mở demo, ảnh chạy thử, nguồn, phạm vi và kiểm chứng vào hồ sơ. Để máy chủ chạy cho người dùng mở.
