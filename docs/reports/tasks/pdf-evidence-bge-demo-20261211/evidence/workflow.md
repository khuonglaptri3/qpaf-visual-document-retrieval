# Nguồn và quy trình

Người dùng yêu cầu **làm demo** sau khi xác định cách bảo vệ đóng góp của BGE. Dùng lại worktree `demo/pdf-evidence-search` tại `04f8982`. Quyết định dùng kết quả replay cho BGE và chuyển phiên mới sang cổng 8766 để người dùng mở cùng lúc với phiên demo đã có ở 8765.

Đã đọc Superpowers 7.0.1 tại `C:/Users/lanph/.codex/plugins/cache/openai-curated-remote/superpowers/7.0.1/skills/`. Áp dụng `using-superpowers` và `brainstorming` để xác định yêu cầu và kiểm giải pháp có sẵn; `using-git-worktrees` để kiểm worktree đã tách nhánh; `writing-plans` để lưu [đặc tả](../superpowers/spec.md) và [kế hoạch](../superpowers/plan.md) trước khi sửa mã. Đã tham chiếu quy trình chạy tuần tự của `executing-plans`. Dùng `test-driven-development` cho kiểm tra dữ liệu và trình duyệt, `verification-before-completion` cho lượt chạy cuối. Đã đọc và tra hướng dẫn nút chuyển chế độ, kích thước chạm và bố cục di động từ UI/UX Pro Max tại `C:/Users/lanph/.codex/skills/ui-ux-pro-max/`. Đã giữ kiểu giao diện của demo gốc.

## Tái tạo dữ liệu trình diễn

Trình tạo gọi lại `prepare_vidoseek` gốc từ worktree ec12 để dựng 3.440 cặp. SHA-256 của gói cặp khớp seal `4bdaf2de17bcc38b06e0f17ddcf4c8b3b3a94c68e09a60c8f307e00a1afe1f6c`. Xếp điểm giảm dần và phá hòa theo page ID như evaluator gốc. Đối chiếu ID và nguyên văn câu hỏi giữa hai cohort. Đọc MRR đã công bố để xác nhận ví dụ Hydrogen. Trình tạo đọc các điểm và metric đã có, giữ ở bản giao top-3 và vị trí cũ của trang BGE xếp đầu.

```powershell
python -B docs/reports/tasks/pdf-evidence-bge-demo-20261211/evidence/build-bge-replay.py --source "<worktree ec12>/docs/reports/tasks/jev-khuong-full-evaluation-20261122/evidence" --cohort "<checkout dữ liệu>/.cache/heaven-vidoseek-test172-20261210/cohort.json"
```

Các SHA-256 nguồn nằm trong [projection](bge-replay.json). Kết quả tổng hợp dùng [metric TEST-172](../../qpaf-defense-evidence-20261211/evidence/vidoseek-l4-evaluation.json) và [timing L4](../../qpaf-defense-evidence-20261211/evidence/vidoseek-l4-timings.json). Dữ liệu gốc sealed-vidoseek-predictions tại ec12 là hiện vật cục bộ có cùng SHA với trường `predictions_sha256` của metric đã công bố.

## Kiểm chứng

- Unit nền 4/4. Thử mới RED do thiếu bộ nạp archive BGE. Sau triển khai, unit 5/5 và kiểm thử external 12/12.
- Playwright trên Edge RED ở nút BGE trước thay đổi, rồi GREEN trên cổng 8766 với tìm BM25, sai đầu vào, F9/F7, BGE trên trang 7, PDF nguồn, bảng chỉ số mở trên viewport 390 px và không phát sinh yêu cầu asset mạng. Kiểm bằng ảnh chụp màn hình trang 7. Phiên cũ ở 8765 vẫn chạy BM25 và F9/F7.
- Tạo lại projection lần thứ hai, giữ nguyên SHA-256. Kiểm JSON, xem diff và kiểm cây hồ sơ. Lượt này chạy bộ test liên quan đến demo và cohort.

[Kiểm chứng dạng máy đọc](verification.json) · [SHA-256](hashes.json)

## Bàn giao lên GitHub ngày 2026-12-15

Theo yêu cầu người dùng, chuẩn bị đưa bản demo lên nhánh riêng `demo/pdf-evidence-bge` từ `04f8982`. Phạm vi commit gồm mã, kiểm thử và hồ sơ BGE. Dùng `using-superpowers`, phần xuất bản của `finishing-a-development-branch` và `verification-before-completion` từ Superpowers 7.1.0 tại `C:/Users/lanph/.codex/plugins/cache/openai-curated-remote/superpowers/7.1.0/skills/`.

Đã chạy lại 5 unit test demo, 12 unit test external và kiểm thử Edge ở cổng 8766 trước khi bàn giao. Cả ba lượt đạt. Đã kiểm lại băm của projection và các tệp nguồn.
