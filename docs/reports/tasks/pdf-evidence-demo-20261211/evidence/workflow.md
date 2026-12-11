# Quy trình và bằng chứng

Người dùng chấp thuận làm demo và giao quyền chọn cách làm sao để nêu rõ đóng góp. Chọn bản hai chế độ đã đề xuất. Nhánh cục bộ `demo/pdf-evidence-search` trong worktree do Codex quản lý, tách từ `8cefb4730cbbdd87b1e59a505d515c159b45cfd4`.

- Đọc Superpowers 7.0.1 `using-superpowers`, `brainstorming` và `using-git-worktrees` khi xác định luồng và tách worktree. Dùng `writing-plans`, `executing-plans` và `test-driven-development` để viết [đặc tả](../superpowers/spec.md), [kế hoạch](../superpowers/plan.md) và kiểm thử trước mã. Dùng `systematic-debugging` với lỗi dạng dữ liệu cohort. Dùng UI/UX Pro Max để rà bố cục công cụ đọc tài liệu và `verification-before-completion` để kiểm bộ giao nhận.
- Kiểm nền `test_external*.py` đạt 12/12. Kiểm thử mới RED khi thiếu mô-đun, khi trang chủ chưa được phục vụ, khi dropdown chỉ có 6 câu và khi replay lỗi vẫn để trang cũ. Các bước GREEN nằm trong [biên nhận kiểm tra](verification.json).
- Rà soát độc lập phát hiện cần cho chọn đủ 172 câu, ghi ViDoRe V3 ngay cạnh mức tăng Recall@20 và xóa trang cũ khi replay lỗi. Trình duyệt kiểm cả ba sau sửa.
- PDF và thứ hạng lấy từ checkout dữ liệu. Ảnh kiểm thử `search.png` và `comparison.png` được giữ trong `.cache/pdf-evidence-demo/` cục bộ cùng nhật ký máy chủ. Giao diện dùng dữ liệu TEST-172 cho replay và dẫn nguồn riêng cho các phép đo ViDoRe V3, HEAVEN.

Nguồn kết quả gồm [ablation ViDoRe V3](../../qpaf-controlled-ablation-20261209/README.md), [hồ sơ Word](../../qpaf-word-handoff-20261211/README.md) và [niêm phong và đối chứng HEAVEN](https://github.com/khuonglaptri3/qpaf-visual-document-retrieval/blob/008e0ddd207df701c34b493156b2abb0d3ad46f4/docs/reports/tasks/heaven-vidoseek-test172-20261210/README.md). Tái hiện lỗi DLL PyTorch bằng `import torch` tại worktree nền trước khi báo kết quả bộ kiểm thử toàn repo.
