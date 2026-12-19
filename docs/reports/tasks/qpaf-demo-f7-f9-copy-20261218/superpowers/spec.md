# Giải thích F9 và F7 ngay trên demo

Ngày 18/12/2026. Người dùng yêu cầu đưa phần giải thích vừa trao đổi vào **Đối chứng F9 / F7** để người xem hiểu khi thuyết trình.

Giữ nguyên tab, bố cục, thao tác và cách xếp hạng. Dùng ngay nhãn và phần giới thiệu hiện có để phân biệt QPAF với trọng số theo từng cặp câu hỏi và trang, Static với trọng số cố định. Cả hai kết hợp BM25, Dense, Visual và dùng Qwen3-Reranker-4B cho 20 trang đầu mỗi cấu hình. Hệ số trộn điểm trong lần đối chứng này là 0,9 cho F9 và 0,8 cho F7. Tránh suy diễn về đóng góp riêng của QPAF hoặc đưa trọng số ví dụ vào làm số liệu thật.

Bản bàn giao cục bộ phải đọc được trên máy tính và điện thoại, giữ thứ hạng Ahlstrom và không đưa lời giải thích vào tab BGE hoặc Tìm tự do.

## Bổ sung ngày 19/12/2026

Người dùng yêu cầu tiếp tục và push lên GitHub để người khác kéo nhánh về phát triển. Phạm vi bàn giao gồm lời giải thích ở tab F9 / F7, hướng dẫn thiết lập, cách tái hiện, các chỉ số đã hiển thị và đối chiếu với kết quả trong báo cáo trên ViDoSeek TEST-172. Phân biệt kết quả online, đánh giá riêng bộ chấm lại và kết quả lịch sử. Giữ nguyên dữ liệu gốc, loại dữ liệu cá nhân, cache, mô hình và các nhiệm vụ khác khỏi lần đẩy.


Dùng tên tập ViDoSeek TEST-172 thay cho số bảng cũ ở tiêu đề kết quả, vì số thứ tự khác nhau giữa các phiên bản của báo cáo. Mô tả lộ trình bổ sung chỉ số trong README của demo.
