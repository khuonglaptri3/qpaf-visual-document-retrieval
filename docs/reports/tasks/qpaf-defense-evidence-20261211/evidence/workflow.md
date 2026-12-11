# Quy trình và nguồn bằng chứng

## Phạm vi thực hiện ngày 2026-12-11

Người dùng yêu cầu push các kết quả đã làm lên GitHub và cung cấp đủ bằng chứng cho bốn nhóm câu hỏi bổ sung. Dùng `6465397` làm nền cho nhánh tổng hợp. Các nhánh đối chứng giữ commit gốc. Thư mục này bổ sung trang tra cứu và chứng từ lịch sử còn ở máy làm việc.

## Quy trình Superpowers

- Superpowers 7.0.1, `skills/using-superpowers/SKILL.md` được đọc ở đầu lượt và dùng để chọn quy trình.
- `skills/finishing-a-development-branch/SKILL.md` và `skills/verification-before-completion/SKILL.md` được đọc và áp dụng để kiểm baseline trước push, giữ worktree và xác minh đầu ra. Người dùng đã chọn push GitHub trong yêu cầu. Các nhánh được push với ref cụ thể.
- `skills/using-git-worktrees/SKILL.md` được đọc và áp dụng khi tạo worktree quản lý riêng từ `6465397`, rồi tạo nhánh tổng hợp.
- `skills/writing-plans/SKILL.md` được đọc để lập checklist theo phạm vi công bố. [Đặc tả](../superpowers/spec.md) và [kế hoạch](../superpowers/plan.md) được tạo trước khi sao chép chứng từ và viết trang tổng hợp.

## Nguồn và kiểm chứng

- Bộ xác minh Mục 4 chạy ở `6465397` với `--check-hashes --require-local-cache --check-branch-base` và trả về 8/8. Các báo cáo Giai đoạn 1, Mục 3 và Mục 4 cùng có trong nhánh nền.
- [Nguồn và hash](sources.json) ghi đường dẫn repo của từng chứng từ đọc từ worktree lịch sử. Năm tệp giữ nguyên bytes. Biên nhận replay thay đường dẫn tuyệt đối bằng tên tệp, giữ nguyên hash đầu vào và các trường kết quả. SHA-256 của dự đoán Computer Science khớp biên nhận chấm.
- Bảng ghép cặp BGE/Qwen được tính lại từ `per_query` theo cùng ID câu. Một câu có trang đúng trong top-`k` khi `mrr@10 >= (1/k) - 1e-12`. Tổng hit riêng từng hệ thống khớp [biên nhận L4](../../external-vidoseek-test172-20261202/evidence/summary-verification.json).
- [Kiểm tra trang tổng hợp](verification.json) ghi đối chiếu các nguồn, chỉ số và liên kết. [SHA-256](hashes.json) bao phủ toàn bộ bundle ngoài chính tệp hash.

HEAVEN đang ở trạng thái pilot trong nhánh riêng. Các kết quả được công bố ở đây trả lời bốn nhóm câu hỏi trong phạm vi truy xuất đã đo.

Superpowers 7.0.1 skills/systematic-debugging/SKILL.md được đọc khi git diff --check báo CR cuối dòng trong CSV lưu trữ. Kiểm tra lại xác nhận 174 dòng CRLF và hash gốc khớp. Chạy lại phép kiểm diff với cr-at-eol chỉ cho lệnh này, đồng thời đối chiếu hash bytes trên Git index.
