# Phát · Dữ liệu và teacher cache

Nhánh `research/adaptive-phat-data`. Chốt candidate pool, định danh tài liệu, chia role và teacher cache.

- [Hướng dẫn chạy chung](../adaptive-reranker-team-kit-20261128/README.md) và [config demo](../../../../configs/adaptive/phat.json).
- [Đặc tả bàn giao](superpowers/spec.md), [kế hoạch](superpowers/plan.md), [evidence](evidence/workflow.md).
- [Đặc tả chung](../adaptive-reranker-team-kit-20261128/superpowers/spec.md) và [kế hoạch chung](../adaptive-reranker-team-kit-20261128/superpowers/plan.md).

## Đầu vào và đầu ra

**Đầu vào.** Pair F9, OCR, document ID, query-family ID, quy tắc chia role, qrels được phép dùng và checkpoint teacher T đã pin.

**Đầu ra.** `pairs.json`, `qrels.json`, `T.json`, cấu hình scorer, file groups cho `top`, `stratified`, `sibling` và checksum. Khương nhận nhóm train. Thanh nhận đúng pair/qrel và cache đã đóng băng.

## Kiểm tra bằng demo CPU

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python -S scripts/run_adaptive_phat.py --help
python -S scripts/run_adaptive_phat.py --config configs/adaptive/phat.json
```

Kiểm `pairs.json`, `T.json`, `training-groups.json`. Cache T phải khớp hash pair và file groups phải khớp hash cache T. Demo dùng điểm và cost S/T/I giả định. [Kết quả kiểm tra](evidence/demo.json)

## Checklist chuyển giao

- [x] Đóng băng pool ViDoSeek và OCR theo thứ tự F9, tối đa 20 trang. Đã kiểm document và query family tách biệt giữa bốn role.
- [x] Giữ nhãn page train/development, gồm bốn positive ngoài pool. Các trang thiếu nhãn vẫn là chưa xét.
- [x] Chấm Qwen3-Reranker-4B trên 15.175 cặp, có thời gian cho cả 759 query.
- [x] Xuất ba sampler K20 cho 693 query train, đóng gói riêng cho Khương và Thanh, kiểm checksum.
- [ ] Xác nhận người nhận đã nhận gói qua kênh nội bộ.

## Branch receipt

Active branch: `research/adaptive-phat-data`. Shared verified kit: `46f3ca1e641b49f263ee0b11345a146b83aed1c9`.

[Branch provenance](evidence/branch.json). [Biên bản chạy ViDoSeek](evidence/vidoseek-disjoint-v1.json) ghi SHA-256 để đối chiếu hai gói nội bộ. Ba sampler trả cùng 20 trang cho từng query train. Qrels chỉ có positive và trang chưa xét.
