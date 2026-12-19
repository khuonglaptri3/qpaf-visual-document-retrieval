# Giải thích F9 và F7 trong demo

Trong [demo cục bộ](http://127.0.0.1:8766/), chọn **Đối chứng F9 / F7**. Hai nút ghi **F9 · QPAF (thích ứng)** và **F7 · Static (cố định)**. Phần giới thiệu nêu phương pháp của nhóm, cấu hình đối chứng, ba kênh truy xuất và bước Qwen3-Reranker-4B xếp hạng lại 20 trang của từng cấu hình.

Dòng kết quả ghi trọng số Qwen λ = 0,9 của F9 và λ = 0,8 của F7. Câu Ahlstrom vẫn trả trang 4 và trang 16 tương ứng. Mỗi cấu hình có danh sách ứng viên và hệ số trộn riêng, nên ví dụ minh họa khác biệt của hai hệ thống.

Đã kiểm tra giao diện trên Edge ở độ rộng 320, 390, 768 và 1.366 px. Kiểm tra các chế độ và 5 kiểm thử Python cho demo đều đạt. Ngày 19/12, bổ sung [hướng dẫn chạy và phát triển các chỉ số](../../../../demo/pdf-evidence-search/README.md#chi-so), kiểm tra lại [hai bộ thử trình duyệt và 5 phép thử Python](evidence/release-checks.txt). Bảng BGE dùng tên tập để tránh nhầm số bảng giữa các phiên bản.

[Ảnh máy tính](evidence/replay-1366.png) · [Ảnh điện thoại](evidence/replay-390.png) · [Đặc tả](superpowers/spec.md) · [Kế hoạch](superpowers/plan.md) · [Quy trình và kiểm chứng](evidence/workflow.md) · [SHA-256](evidence/hashes.json)
