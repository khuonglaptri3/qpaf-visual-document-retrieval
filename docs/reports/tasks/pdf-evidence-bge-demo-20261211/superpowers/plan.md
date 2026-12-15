# Kế hoạch bổ sung trình diễn BGE

**Đặc tả** [spec.md](spec.md)

**Kiến trúc** Dùng server Python, API replay, HTML/CSS/JS và kho PDF của demo gốc. Projection trong evidence chứa top-3 QPAF, top-3 QPAF+BGE, vị trí trước của trang BGE xếp đầu và các chỉ số đã khóa. API `/api/replay?id=...&comparison=bge` dùng cùng hợp đồng top-3 và bổ sung thông tin dịch chuyển. Mặc định không có tham số comparison vẫn trả F9/F7.

- [x] Chạy kiểm tra nền. Viết bài kiểm tra nguồn projection và chế độ BGE trên Edge. Quan sát RED khi API chưa có BGE.
- [x] Dựng projection từ seal L4 và gói cặp tái lập cùng SHA-256. Giữ 172 câu và trích riêng nhãn trang bằng chứng mẫu từ MRR=1. Lưu lệnh tạo và SHA-256 vào hồ sơ. Tích hợp loader kiểm hash, so khớp ID/trang và phục vụ kết quả BGE.
- [x] Sửa `index.html`, `app.js`, `style.css` để đổi giữa Tìm tự do, Trước và sau BGE, F9/F7. Giữ hành vi lỗi xóa kết quả cũ và link nguồn. Hiện chỉ số Bảng 4.13 với nhãn rerank L4.
- [x] Chạy unit và browser test trên dữ liệu thật. Kiểm đường dẫn trang 7, hai thứ hạng, replay F9/F7, tìm tự do và layout 390 px. Ghi báo cáo, kiểm cây task và băm tệp. Để phiên demo chạy và gửi link.
