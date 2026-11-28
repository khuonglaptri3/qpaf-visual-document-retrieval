# Đặc tả bàn giao · Khương · Huấn luyện student và router

Bắt đầu ngày 28/11/2026 theo yêu cầu tạo bộ công cụ dùng chung và ba nhánh. Phạm vi chủ nhánh `research/adaptive-khuong-training-routing`. Chuẩn bị student BGE, router gain kỳ vọng và ranking theo action để Thanh đánh giá.

**Đầu vào.** `pairs.json`, qrels train/development, cache T/I, các nhóm train đã hash từ Phát, BGE và cấu hình tokenizer/scorer đã pin.

**Đầu ra.** Cache S từng phương án, `training_manifest.json`, `router.json`, `route.json`, cấu hình thử nghiệm và checksum. Chuyển weights khi bên nhận cần inference hoặc huấn luyện lại.

Nghiệm thu bằng demo Python `-S` chạy với config riêng. Kết quả ghi provenance synthetic và dùng pipeline của CLI chung. Thí nghiệm với mô hình, dữ liệu và nhãn thật thực hiện sau khi nhóm chốt giao thức.

- [Đặc tả chung](../../adaptive-reranker-team-kit-20261128/superpowers/spec.md).
- [Kế hoạch chung](../../adaptive-reranker-team-kit-20261128/superpowers/plan.md).
