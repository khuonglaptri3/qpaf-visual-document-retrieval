# Bổ sung trình diễn BGE cho demo tra cứu PDF

Người dùng yêu cầu làm demo sau khi chốt cách minh họa một câu hỏi trước và sau rerank, rồi mở trang bằng chứng. Mở rộng demo [tra cứu trang bằng chứng](../../pdf-evidence-demo-20261211/README.md) tại nhánh `demo/pdf-evidence-search`. Dùng chế độ replay như F9/F7 vì đã tìm lại điểm của BGE trên đúng tập ứng viên TEST-172. Đối chiếu với phương án chạy BGE trực tiếp, replay giữ đúng thứ hạng đã đo và dùng được khi bảo vệ bằng máy hiện tại.

- Thêm chế độ **Trước và sau BGE**. Chọn câu TEST-172, chuyển giữa **Trước rerank** và **QPAF + BGE**, xem ba trang và mở đúng trang PDF. Câu Hydrogen mặc định có trang bằng chứng số 7 tăng từ hạng 3 lên hạng 1, theo MRR lưu của thí nghiệm.
- Chiếu top-3 và hạng trước của trang BGE xếp đầu từ điểm gốc cùng top-20, theo đúng cách phá hòa trong evaluator. Đối chiếu SHA-256 gói cặp với prediction seal và khớp toàn bộ 172 ID và trang nguồn với cohort. Lưu projection có nguồn trong `evidence/`; kèm kết quả tổng hợp nDCG@10, Recall@1/@3 và thời gian rerank ấm L4 trong Bảng 4.13.
- Ghi rõ BM25 chạy trực tiếp cho câu tự do, BGE dùng kết quả đã lưu. Ghi riêng QPAF chọn ứng viên và BGE xếp lại 20 trang. Dùng bộ xem trang và CSS gốc; ưu tiên nút chuyển dễ bấm và chữ rõ trên màn hình chiếu.
- Kiểm thử đầy đủ ba chế độ trên Edge, đường dẫn PDF, lỗi dữ liệu và bố cục di động. Mở phục vụ cục bộ trên loopback.
