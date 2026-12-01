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

## Kết quả bàn giao ViDoSeek ngày 30/11/2026

Khương đã chạy training và routing S/T trên `vidoseek-disjoint-v1`. Thanh đã chạy lại sáu báo cáo đánh giá và đối chiếu ba bảng tổng hợp với gói bàn giao. [Biên nhận replay của Thanh](https://github.com/khuonglaptri3/qpaf-visual-document-retrieval/blob/342076a04a82cc29aa1e6af6c7796f714f31bea1/docs/reports/tasks/adaptive-thanh-handoff-20261128/evidence/vidoseek-development-routing-v1/replay-receipt.json)

- [x] So sánh hai student phân biệt được trên dữ liệu hiện có. Ba sampler cho cùng các nhóm train theo cùng thứ tự. Gold có 0 nhóm đủ điều kiện. KD-pair thiếu cặp dương–âm, nên chỉ cần chạy top-KD để so với BGE gốc. [Giao thức](evidence/vidoseek-development-v1/protocol.json)
- [x] Bàn giao direct-S. Trên 20 query development, BGE gốc đạt nDCG@10 bằng **0,9215**, top-KD đạt **0,8931**. Thanh chọn BGE gốc cho lần đánh giá routing này. [Kết quả student](evidence/vidoseek-development-v1/training.csv)
- [x] Fit router trên train và bàn giao cache S/T, router, route và checksum. Trên development, eta bằng 0 chọn T cho 15/20 query và đạt **0,8643**. Eta bằng 0,002 hoặc 0,01 đều chọn S cho 20/20 query và đạt **0,9215**, bằng direct-S. [Kết quả routing](evidence/vidoseek-development-v1/routing.csv)
- [ ] Khương và Thanh chốt một giá trị eta trước khi dùng calibration hoặc test. Kết quả hiện tại chỉ bao phủ development.

## Branch receipt

Active branch: `research/adaptive-khuong-training-routing`. Shared verified kit: `46f3ca1e641b49f263ee0b11345a146b83aed1c9`.

[Branch provenance](evidence/branch.json).
