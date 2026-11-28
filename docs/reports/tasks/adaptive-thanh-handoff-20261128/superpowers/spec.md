# Đặc tả bàn giao · Thanh · Baseline và tổng hợp

Bắt đầu ngày 28/11/2026 theo yêu cầu tạo bộ công cụ dùng chung và ba nhánh. Phạm vi chủ nhánh `research/adaptive-thanh-evaluation`. Chốt protocol, tạo baseline và gộp so sánh training, routing.

**Đầu vào.** Pair/qrel cùng phiên bản từ Phát, cache S/T/I, route của Khương cùng hash, tham số k/gain/role và cấu hình timing.

**Đầu ra.** `report.json` theo run, `aggregate.json`, `aggregate.csv`, `aggregate.md` cho so sánh training và routing, quyết định chọn student/eta trên development và bảng checksum.

Nghiệm thu bằng demo Python `-S` chạy với config riêng. Kết quả ghi provenance synthetic và dùng pipeline của CLI chung. Thí nghiệm với mô hình, dữ liệu và nhãn thật thực hiện sau khi nhóm chốt giao thức.

- [Đặc tả chung](../../adaptive-reranker-team-kit-20261128/superpowers/spec.md).
- [Kế hoạch chung](../../adaptive-reranker-team-kit-20261128/superpowers/plan.md).
