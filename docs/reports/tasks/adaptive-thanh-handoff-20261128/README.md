# Thanh · Baseline và tổng hợp

Nhánh `research/adaptive-thanh-evaluation`. Chốt protocol, tạo baseline và gộp so sánh training, routing.

- [Hướng dẫn chạy chung](../adaptive-reranker-team-kit-20261128/README.md) và [config demo](../../../../configs/adaptive/thanh.json).
- [Đặc tả bàn giao](superpowers/spec.md), [kế hoạch](superpowers/plan.md), [evidence](evidence/workflow.md).
- [Đặc tả chung](../adaptive-reranker-team-kit-20261128/superpowers/spec.md) và [kế hoạch chung](../adaptive-reranker-team-kit-20261128/superpowers/plan.md).

## Đầu vào và đầu ra

**Đầu vào.** Pair/qrel cùng phiên bản từ Phát, cache S/T/I, route của Khương cùng hash, tham số k/gain/role và cấu hình timing.

**Đầu ra.** `report.json` theo run, `aggregate.json`, `aggregate.csv`, `aggregate.md` cho so sánh training và routing, quyết định chọn student/eta trên development và bảng checksum.

## Kiểm tra bằng demo CPU

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python -S scripts/run_adaptive_thanh.py --help
python -S scripts/run_adaptive_thanh.py --config configs/adaptive/thanh.json
```

Kiểm `reports/*/report.json` cùng protocol development và `aggregate/aggregate.json` có các policy direct, cascade và routed. Demo dùng điểm và cost S/T/I giả định. [Kết quả kiểm tra](evidence/demo.json)

## Checklist chuyển giao

- [ ] Kiểm checksum, dataset, pool, qrel, role, gain, k và đánh giá page/document. Chọn nhãn development theo giao thức.
- [ ] Tạo `direct-S`, `direct-T`, `cascade-T` cùng `direct-I`, `cascade-I` khi có I. Kiểm direct T/I chỉ tính action đích và cascade tính cả S.
- [ ] Đánh giá các route đã khóa, kiểm mỗi query có một action và chi phí S, router, action bổ sung được tính một lần.
- [ ] Gộp training với `--comparison training` và routing với `--comparison routing`. Báo cáo bootstrap theo cụm, độ phủ S, positive harm và chi phí replay.

## Branch receipt

Active branch: `research/adaptive-thanh-evaluation`. Shared verified kit: `46f3ca1e641b49f263ee0b11345a146b83aed1c9`.

[Branch provenance](evidence/branch.json). Scientific experiments remain pending.
