# Đặc tả demo tìm trang bằng chứng PDF

Demo chạy trên máy bảo vệ và nhận câu hỏi tiếng Việt hoặc tiếng Anh theo ngôn ngữ của văn bản trong kho. Chế độ tìm tự do chạy BM25 trên văn bản PDF. Chế độ đối chứng hiển thị top-3 F9 (QPAF + Qwen4B) và F7 (static + Qwen4B) đã lưu khi đo cùng 172 câu. Mỗi kết quả có nhận dạng tài liệu, số trang, ảnh xem trước và liên kết mở đúng trang PDF gốc.

## Hướng triển khai

Người dùng đồng ý tiến hành miễn nêu rõ đóng góp đồ án. Chọn hai chế độ đã đề xuất vì có thể trình diễn câu hỏi tự do và kết quả thí nghiệm thật ngay trên máy. Chế độ replay đơn thuần giới hạn câu hỏi ở tập có sẵn. Chạy lại F9 trực tiếp cần thiết lập mô hình và GPU riêng.

Dùng lại BM25 của repo, PDF ViDoSeek và ánh xạ trang TEST-172. Mỗi chế độ có nhãn nguồn riêng. Ở đối chứng F9/F7, hiển thị phạm vi hậu nghiệm và các hệ số trộn của lượt đo. Phần đóng góp dẫn tới phép thử giữ chung shortlist, phép đổi shortlist và so sánh với HEAVEN. Độ trễ replay nếu hiển thị lấy từ phép đo warm L4 gốc.

## Tiêu chí hoàn tất

- Chạy trên 127.0.0.1 bằng Python và thư viện đã dùng trong repo. Dữ liệu và kết quả chạy trước dùng từ cache cục bộ.
- Chạy một câu mới bằng BM25. Xem và mở PDF đúng trang. Xử lý câu rỗng, không có từ khớp và trường hợp chưa có cache.
- Chọn một câu TEST-172 và đối chiếu đúng thứ tự F9/F7. Hiển thị riêng kết quả rerank, độ phủ và chi phí để giới hạn kết luận cho đúng giao thức.
- Kiểm tra trình duyệt máy tính và di động. Nộp hướng dẫn chạy lại và bằng chứng kiểm tra.
