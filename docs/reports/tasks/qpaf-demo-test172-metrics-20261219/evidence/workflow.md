# Nhật ký ngày 19/12/2026

Người dùng chọn thêm chỉ số vào cả demo và README, yêu cầu tiếp tục làm và push lên `demo/pdf-evidence-bge`. [Đặc tả](../superpowers/spec.md) và [kế hoạch](../superpowers/plan.md) được ghi trước khi sửa mã cho bảng chỉ số. Mốc đầu `22b320d42de7c6374266f86266f66a480858765e` trên worktree có sẵn. Mã bảng chỉ số ở `0b7d241bf4e0375e78b0b3195bf17fd3ccc5ccd7`.

## Quy trình

Đường dẫn các kỹ năng đã đọc trong phiên ở `$CODEX_HOME/plugins/cache/openai-curated-remote/superpowers/7.1.0/skills/`. Mỗi thư mục dưới đây dùng tệp `SKILL.md`.

- Áp dụng `using-superpowers`, `brainstorming` cho bước xác định phạm vi. Lựa chọn của người dùng đã nêu cụ thể từng chỉ số và cả hai nơi hiển thị. Tiếp tục thực hiện trực tiếp theo phương thức đã chọn. Áp dụng `writing-plans` với đường dẫn theo AGENTS.md.
- Áp dụng `using-git-worktrees` để kiểm tra lại nhánh và `executing-plans` cho nhiệm vụ duy nhất. Các bước sdd-workspace, task-start, task-done và review-package dùng Git Bash trên Windows. `test-driven-development` cùng tài liệu `writing-good-tests.md` hướng dẫn kiểm tra đầu ra. Trước khi triển khai, phép thử Edge dừng tại điều kiện “F9 / F7 report is available in the comparison tab” vì bảng chưa có.
- Áp dụng `verification-before-completion` và `requesting-code-review` với mẫu `code-reviewer.md`. Bộ kiểm tra toàn kho theo bước đầu của `finishing-a-development-branch` được ghi riêng bên dưới. Không gộp nhánh hoặc xóa worktree. Phạm vi bàn giao theo yêu cầu là push nhánh demo.

## Số liệu và cách kiểm tra

1. Đọc [điểm chấm lại](../../qpaf-defense-evidence-20261211/evidence/vidoseek-l4-evaluation.json) và [thời gian trên L4](../../qpaf-defense-evidence-20261211/evidence/vidoseek-l4-timings.json). Đối chiếu nDCG@10, MRR@10, R@10, p50, p95 và trung bình. Với ViDoSeek này, kiểm tra số câu có trang đúng ở top 1 và top 3 bằng thứ hạng trang đúng đầu tiên. Đối chiếu thêm với số liệu của [bản phát lại](../../pdf-evidence-bge-demo-20261211/evidence/bge-replay.json). Tính chi phí từ trung bình chưa làm tròn.
2. Đối chiếu ba bảng README với [kết quả online](https://github.com/khuonglaptri3/qpaf-visual-document-retrieval/blob/008e0ddd207df701c34b493156b2abb0d3ad46f4/docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/test172-comparison-results.json), [kết quả lịch sử](../../../../../results/lab/vidoseek/heldout/heldout_result.json) và các nguồn ở bước 1. [Bảy dòng đối chiếu](metric-checks.json). Tính lại độ trễ trung bình từ hai tệp xếp hạng gốc, kiểm tra đúng cả hai SHA-256 và xác nhận có 4 câu khác hạng đầu. [Kết quả và mã băm](online-checks.json).
3. [Kịch bản kiểm tra](check_demo.py) dùng `PYTHONPATH=src`, `QPAF_DATA` trỏ đến thư mục có dữ liệu gốc và `PLAYWRIGHT_MODULE` trỏ đến playwright-core. Máy chủ thử sử dụng cổng tạm, nạp cặp tệp online trước, sau đó dùng chính bộ đọc historical_rankings của ứng dụng với cờ historical. Các kiểm tra không sửa dữ liệu ngoài phiên thử. [Kết quả thử](demo-tests.txt) gồm 5 kiểm thử Python, so sánh từng ô trong Edge, chuyển chế độ, nguồn PDF, kiểm tra màn hình nhỏ, upload, OCR và BGE.
4. Đã xem ảnh chụp các bảng tại 320 và 1.366 px. Kiểm tra bản đang phục vụ ở cổng 8766 khớp HTML, CSS và JavaScript đã commit. Tệp số liệu bổ sung là bản tổng hợp cố định, cần cập nhật khi đổi lượt đánh giá như ghi trong [README](../../../../../demo/pdf-evidence-search/README.md#phat-trien).

## Kết quả rà soát

Đã chạy `task-done` trên tệp kiểm thử trước khi commit mã. Sau khi commit, `review-package` tạo bản so sánh 22b320d..0b7d241. Lượt rà soát độc lập trên năm tệp mã, kiểm thử và hướng dẫn không phát hiện vấn đề cần sửa hoặc hoãn. Đã xem lại cấu trúc hồ sơ, tệp nguồn, các liên kết và SHA-256 của phạm vi bàn giao. [Danh sách mã băm](hashes.json) không bao gồm chính nó.

Chạy `python -B -X utf8 -m unittest discover -s tests -v` trên toàn kho. Trong 779 phép thử có 3 thất bại, 114 lỗi và 18 bỏ qua. [Danh sách tên và nguyên nhân](project-tests.txt) gồm 40 trường hợp DLL PyTorch, 35 thiếu pandas, 27 thiếu pyarrow và 15 thiếu pytest. Danh sách trùng với lần chạy ngày 18/12 sau khi bỏ khoảng trắng do xuống dòng. Dừng quy trình gộp nhánh ở bước kiểm thử toàn dự án. Phạm vi được yêu cầu là công bố nhánh demo riêng và hướng dẫn để nhóm tiếp tục phát triển.
