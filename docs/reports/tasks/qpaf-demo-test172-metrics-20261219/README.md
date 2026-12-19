# Chỉ số ViDoSeek TEST-172 trong demo

Mở [demo cục bộ](http://127.0.0.1:8766/) rồi chọn một trong hai tab và mở mục **Kết quả** bên dưới câu hỏi.

- **Trước và sau BGE** trình bày chất lượng và chi phí chấm lại riêng. BGE và Qwen4B cùng đạt Recall@3 là 92,44%. Lượt chấm lại 20 trang trên L4 mất trung bình 154 ms với BGE và 2.135 ms với Qwen4B. [Máy tính](evidence/bge-1366.png) · [Điện thoại](evidence/bge-320.png)
- **Đối chứng F9 / F7** trình bày độ trễ trung bình cho toàn bộ bước truy xuất online, cùng nDCG@10 và Recall@1/3/20. Khi phát lại dữ liệu lịch sử, một bảng riêng ghi ba chỉ số có trong lượt cũ. [Máy tính](evidence/fusion-1366.png) · [Điện thoại](evidence/fusion-320.png)

Đây là số liệu tổng hợp đã công bố trong báo cáo của nhóm. Các tài liệu tải lên không dùng các số liệu này để chấm điểm. [Cách chạy, bảng số liệu và hướng dẫn phát triển](../../../../demo/pdf-evidence-search/README.md#chi-so).

[Đặc tả](superpowers/spec.md) · [Kế hoạch](superpowers/plan.md) · [Quy trình và kiểm chứng](evidence/workflow.md) · [Đối chiếu nguồn](evidence/metric-checks.json) · [Kiểm tra demo](evidence/demo-tests.txt) · [SHA-256](evidence/hashes.json)

Các phép thử demo đạt trên cả hai nguồn xếp hạng. [Bộ kiểm thử toàn dự án](evidence/project-tests.txt) còn 3 thất bại và 114 lỗi môi trường đã gặp ở lần kiểm tra trước.
