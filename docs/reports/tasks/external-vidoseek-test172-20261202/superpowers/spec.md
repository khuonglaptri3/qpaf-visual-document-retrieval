# Đối chứng ngoài trên ViDoSeek TEST-172

Ngày 02/12/2026. Yêu cầu trực tiếp là chuẩn bị lượt chạy HEAVEN, ViDoRAG và PREMIR trên cùng TEST-172 và chạy SCOUT ngay nếu có thể dùng bản chạy và GPU thích hợp.

- Dùng đúng 172 ID, văn bản truy vấn và qrels trang đã đóng băng của F9. Chốt thứ tự trang trước khi đọc nhãn. So sánh với F9 trên cùng cohort và ghi rõ phạm vi candidate.
- Giữ mã suy luận của tác giả tại commit đã xác minh. Bộ đối chứng dùng Python stdlib và bộ đo của repo. Phải xuất ranking trang từ từng engine, bảo toàn thứ tự, ánh xạ ID trang chính xác và từ chối query hoặc trang lặp. Query có ranking rỗng được chấm 0.
- Ghi Recall@1, Recall@3, nDCG@10, số query, SHA-256, phạm vi đo, p50/p95, GPU-giây và chi phí nếu có dữ liệu đo. Chỉ so trực tiếp độ trễ khi phần cứng và phạm vi đo trùng.
- Hai đường triển khai đã xem xét là sửa trực tiếp từng repo upstream và dùng đầu ra ranking trung lập từ repo upstream đã pin. Chọn đầu ra trung lập để giữ hành vi của mã tác giả và dùng chung evaluator. Kết quả paper hiện có giữ vai trò tham chiếu.
- SCOUT nguyên bản cần mã triển khai và snapshot/cấu hình tóm tắt của tác giả. GPU khác có thể tạo số đo mới về sau với tên thiết bị thực tế. Điều kiện về SCOUT đã được kiểm tra trước khi cấp máy.
- Bàn giao script xuất query, chuyển ranking native với page map khi cần, niêm phong, chấm điểm và hướng dẫn chạy từng phương pháp. Kiểm tra bằng prediction lịch sử F9, không sử dụng số mô phỏng làm kết quả của paper.
