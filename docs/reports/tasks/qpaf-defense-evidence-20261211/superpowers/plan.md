# Kế hoạch công bố bằng chứng phản biện QPAF

**Mục tiêu** Đưa các kết quả đã có lên GitHub với một trang tra cứu cho bốn nhóm câu hỏi.

**Thiết kế** Dùng nhánh nghiên cứu tích lũy từ Mục 4. Giữ các báo cáo thực nghiệm ở vị trí gốc và đặt bản tổng hợp cùng chứng từ bổ sung trong thư mục nhiệm vụ này.

**Công cụ** Git, Python stdlib và SHA-256.

**Đặc tả** [spec.md](spec.md)

- [x] Kiểm kê các commit thực nghiệm đã hoàn tất, chạy bộ kiểm chứng và push các nhánh tương ứng.
- [x] Lấy chứng từ replay, benchmark Computer Science và đánh giá L4 BGE/Qwen từ nguồn đã lưu. Kiểm hash, tính lại bảng ghép cặp ở top-1 và top-3, ghi nguồn và quyết định chuẩn hóa đường dẫn.
- [x] Viết báo cáo theo bốn câu hỏi, dẫn link tới kết quả gốc và ghi giới hạn của từng phép đo.
- [x] Kiểm layout, link, số liệu, hash và phạm vi Git diff, trước khi commit nhánh tổng hợp. Sau push, đối chiếu SHA trên remote với commit cục bộ bằng git ls-remote.

## Bổ sung đối chứng HEAVEN đã hoàn tất

- [x] Xác minh Mục 5 đã được công bố trên nhánh nghiên cứu và đọc số liệu theo cùng giao thức từ JSON bằng chứng.
- [x] Thay trạng thái pilot trong README và workflow bằng kết quả so sánh, giới hạn và liên kết theo SHA.
- [x] Kiểm tra số liệu đối chiếu, các liên kết, bố cục và SHA-256 trước khi commit và cập nhật nhánh tổng hợp trên origin.
