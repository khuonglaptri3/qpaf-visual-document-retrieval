# Khương · Huấn luyện student và router

Nhánh `research/adaptive-khuong-training-routing`. Chuẩn bị student BGE, router gain kỳ vọng và ranking theo action để Thanh đánh giá.

- [Hướng dẫn chạy chung](../adaptive-reranker-team-kit-20261128/README.md) và [config demo](../../../../configs/adaptive/khuong.json).
- [Đặc tả bàn giao](superpowers/spec.md), [kế hoạch](superpowers/plan.md), [evidence](evidence/workflow.md).
- [Đặc tả chung](../adaptive-reranker-team-kit-20261128/superpowers/spec.md) và [kế hoạch chung](../adaptive-reranker-team-kit-20261128/superpowers/plan.md).

## Đầu vào và đầu ra

**Đầu vào.** `pairs.json`, qrels train/development, cache T/I, các nhóm train đã hash từ Phát, BGE và cấu hình tokenizer/scorer đã pin.

**Đầu ra.** Cache S từng phương án, `training_manifest.json`, `router.json`, `route.json`, cấu hình thử nghiệm và checksum. Chuyển weights khi bên nhận cần inference hoặc huấn luyện lại.

## Kiểm tra bằng demo CPU

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python -S scripts/run_adaptive_khuong.py --help
python -S scripts/run_adaptive_khuong.py --config configs/adaptive/khuong.json
```

Kiểm `router.json` có `train_query_ids` và hai model gain T/I. `route.json` có đầy đủ trang/score của action đã chọn và report routed chỉ dùng development mặc định. Demo dùng điểm và cost S/T/I giả định. [Kết quả kiểm tra](evidence/demo.json)

## Checklist chuyển giao

- [ ] Chạy ma trận base/gold/KD/KD-pair qua các sampler top/stratified/sibling. Giữ seed, cap và checkpoint khởi tạo cho phép so sánh.
- [ ] Gửi report `direct-S` để Thanh chọn student trên development. Khóa danh tính S/T/I và cache trước khi fit router.
- [ ] Fit gain từ train và chạy route trên candidate pool đã khóa. Giữ nguyên ranking và điểm của action đã chọn, kiểm route liên kết hash cache và router.
- [ ] Phối hợp Thanh chọn eta trên development, ghi lựa chọn trước bước calibration hoặc test theo giao thức. Gửi router, route, config và checksum.

## Branch receipt

Active branch: `research/adaptive-khuong-training-routing`. Shared verified kit: `46f3ca1e641b49f263ee0b11345a146b83aed1c9`.

[Branch provenance](evidence/branch.json). Scientific experiments remain pending.
