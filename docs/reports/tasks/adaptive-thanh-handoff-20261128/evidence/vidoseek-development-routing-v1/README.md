# ViDoSeek development · So sánh student và routing S/T

Ngày 30/11/2026, chạy lại ba baseline và ba cấu hình routing trên branch Thanh. Bản replay dùng ViDoSeek disjoint v1, 20 query development, nhãn cấp page, nDCG@10 với gain tuyến tính và shared cost bằng 0. Student dùng cho replay là BGE gốc, teacher là Qwen3-Reranker-4B.

- [Bảng routing](aggregate.md) và [CSV routing](aggregate.csv).
- [Bảng so sánh student](training/aggregate.md) và [CSV training](training/aggregate.csv).
- [Kết quả JSON](aggregate.json) và [biên nhận replay](replay-receipt.json).

## Chọn student

Hai báo cáo direct-S khớp candidate pool, qrels và 20 query development. BGE gốc đạt nDCG@10 **0,9215**, còn top-kd đạt **0,8931**, thấp hơn **0,0285**. Giữ BGE gốc cho lần đánh giá routing này vì có điểm development cao hơn.

## Kết quả routing

| Policy | nDCG@10 | Tỷ lệ chọn T |
| --- | ---: | ---: |
| direct-S | 0,9215 | 0% |
| direct-T | 0,8709 | 100% |
| cascade-T | 0,8709 | 100% |
| routed, eta = 0 | 0,8643 | 75% |
| routed, eta = 0,002 | 0,9215 | 0% |
| routed, eta = 0,01 | 0,9215 | 0% |

Hai cấu hình eta dương chọn S cho cả 20 query và cho cùng điểm với direct-S. Chi phí trong bảng là chi phí replay. CLI đánh dấu chi phí của ba cấu hình routed là không so sánh được với direct-S do thiếu ngữ cảnh đo router. Tập development có một cụm nên chênh lệch nDCG không có khoảng tin cậy bootstrap hữu ích.

## Tái lập

Dùng ZIP routing nhận qua kênh nội bộ và đối chiếu SHA-256 với biên nhận. Giải nén vào một thư mục mới. Từ thư mục gốc repository, chạy các lệnh PowerShell dưới đây. Sáu báo cáo và ba bảng tổng hợp của lần chạy đã được đối chiếu byte với ZIP.

```powershell
$bundle = (Resolve-Path (Read-Host 'Thu muc chua pairs.json sau khi giai nen')).Path
$run = Join-Path ([System.IO.Path]::GetTempPath()) ('vidoseek-routing-' + [guid]::NewGuid())
$env:PYTHONPATH = (Resolve-Path src).Path

function Invoke-Adaptive {
    python -S scripts/adaptive_study.py @args
    if ($LASTEXITCODE -ne 0) { throw "Adaptive CLI failed ($LASTEXITCODE)" }
}

$inputs = @(
    '--pairs', "$bundle/pairs.json", '--qrels', "$bundle/qrels.json",
    '--student', "$bundle/actions/S.json", '--teacher', "$bundle/actions/T.json",
    '--role', 'development', '--k', '10', '--gain', 'linear', '--shared-ms', '0'
)

$reports = foreach ($policy in @('direct-S', 'direct-T', 'cascade-T')) {
    $dir = "$run/reports/$policy"
    Invoke-Adaptive evaluate @inputs --policy $policy --run-id $policy --out $dir
}
$reports += foreach ($trial in @('eta-0', 'eta-0.002', 'eta-0.01')) {
    $runId = "routed-$trial"
    $dir = "$run/reports/$runId"
    Invoke-Adaptive evaluate @inputs --route "$bundle/$trial/route.json" --run-id $runId --out $dir
}
Invoke-Adaptive aggregate --comparison routing --reference direct-S --seed 42 --reports @reports --out "$run/aggregate"
```

Để tái lập bảng so sánh student, dùng thêm báo cáo theo query của top-kd. Biến `$bundle` và hàm `Invoke-Adaptive` dùng từ đoạn lệnh trên.

```powershell
$topKd = (Resolve-Path (Read-Host 'Duong dan report.json cua top-kd')).Path
Invoke-Adaptive aggregate --comparison training --reference direct-S --seed 42 `
    --reports "$bundle/reports/direct-S/report.json" $topKd --out "$run/training"
```
