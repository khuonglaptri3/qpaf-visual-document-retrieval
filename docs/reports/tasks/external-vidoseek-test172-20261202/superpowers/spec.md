# Đối chứng ngoài trên ViDoSeek TEST-172

## Phạm vi hiện hành

Theo yêu cầu cập nhật ngày 02/12/2026, hai đối chứng cần chạy lại là **HEAVEN** và **ViDoRAG**. **PREMIR** và **SCOUT** chỉ xuất hiện dưới dạng kết quả tham khảo từ bài báo. Bản tổng hợp dùng bộ báo cáo TEST-172 đã kiểm chứng để ghi rõ số của nhóm, số công bố, và các lượt inference còn chờ.

- Dùng đúng 172 ID, văn bản truy vấn và qrels trang đã đóng băng của F9. Chốt thứ tự trang trước khi đọc nhãn. Ghi đầy đủ phạm vi ứng viên khi đối chiếu.
- Xuất ranking mức trang từ mã tác giả đã pin. Với ViDoRAG, ghi rõ đầu ra là thứ tự context của hybrid retrieval.
- Ghi Recall@1, Recall@3 và nDCG@10. Tách thời gian reranking, thời gian truy xuất online và chi phí GPU. Chỉ so trực tiếp tốc độ khi phần cứng và phạm vi đo trùng.
- Báo cáo lượt chạy mới là post-hoc vì TEST-172 đã được nhóm đánh giá trước. Các số công bố PREMIR và SCOUT giữ nguyên giao thức của tác giả.
- Yêu cầu ban đầu bao gồm chuẩn bị PREMIR và kiểm tra khả năng chạy SCOUT. Các artifact chuẩn bị đã có là bằng chứng lịch sử của commit `c97cba9`.
