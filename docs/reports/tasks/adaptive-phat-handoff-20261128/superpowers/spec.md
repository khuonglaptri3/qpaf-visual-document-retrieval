# Đặc tả bàn giao · Phát · Dữ liệu và teacher cache

Bắt đầu ngày 28/11/2026 theo yêu cầu tạo bộ công cụ dùng chung và ba nhánh. Phạm vi chủ nhánh `research/adaptive-phat-data`. Chốt candidate pool, định danh tài liệu, chia role và teacher cache.

**Đầu vào.** Pair F9, OCR, document ID, query-family ID, quy tắc chia role, qrels được phép dùng và checkpoint teacher T đã pin.

**Đầu ra.** `pairs.json`, `qrels.json`, `T.json`, cấu hình scorer, file groups cho `top`, `stratified`, `sibling` và checksum. Khương nhận nhóm train. Thanh nhận đúng pair/qrel và cache đã đóng băng.

Nghiệm thu bằng demo Python `-S` chạy với config riêng. Kết quả ghi provenance synthetic và dùng pipeline của CLI chung. Thí nghiệm với mô hình, dữ liệu và nhãn thật thực hiện sau khi nhóm chốt giao thức.

- [Đặc tả chung](../../adaptive-reranker-team-kit-20261128/superpowers/spec.md).
- [Kế hoạch chung](../../adaptive-reranker-team-kit-20261128/superpowers/plan.md).
