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

- [ ] Khóa F9/OCR và top-k. Tách document và query family theo role trước khi dựng pool. Chạy `prepare` với ba map ID đầy đủ.
- [ ] Kiểm nhãn page, giữ nhiều positive và cả positive ngoài pool. Dùng grade 0 cho negative đã xét, giữ trang chưa xét ở trạng thái chưa xét.
- [ ] Chạy `score` hoặc `import-action` cho T. Kiểm revision, coverage, `pairs_sha256`, thời gian từng query và hash cache.
- [ ] Chạy `export-train` cho ba sampler K20, kiểm nhóm chỉ có query train. Gửi đúng byte file cùng file cấu hình và SHA-256.

## Branch receipt

Active branch: `research/adaptive-phat-data`. Shared verified kit: `46f3ca1e641b49f263ee0b11345a146b83aed1c9`.

[Branch provenance](evidence/branch.json). Scientific experiments remain pending.
