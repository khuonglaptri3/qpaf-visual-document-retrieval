# Adaptive reranker và quyết định đọc sâu, đọc ảnh

Bộ công cụ dùng chung cho Phát, Thanh và Khương. Dùng student BGE cho action S, teacher văn bản cho T và điểm từ scorer ảnh chính thức cho I. Router học gain kỳ vọng từ train, rồi chọn một action cho toàn bộ ranking của từng query. Nghiên cứu gốc nằm ở `docs/reports/tasks/reranker-training-and-adaptive-reading-study-20261127/` trong workspace nghiên cứu.

Code đã qua rà soát độc lập toàn nhánh và bản sửa cuối tại `b602254`: **68 test adaptive pass, không skip**, cùng ba demo offline và đối chiếu cache ảnh qua CLI. Xem [kiểm chứng cuối](evidence/final-checks.json), [bản sửa và test hồi quy](evidence/final-fix-report.md), [kết luận rà soát](evidence/final-review.md). Đây là kết quả kiểm chứng bộ công cụ; hiệu quả trên dữ liệu thật vẫn cần thí nghiệm của nhóm.

[Checksum bàn giao](evidence/sha256.json) được kiểm tra bằng `python -S docs/reports/tasks/adaptive-reranker-team-kit-20261128/evidence/verify_delivery.py --tracked-links`.

**Bàn giao hoàn tất ngày 29/11/2026:** ba nhánh đã lên remote và được đối chiếu SHA; ba bản export sạch chạy demo không dùng site-packages, 333 hash file được kiểm tra trực tiếp với Git. Xem [biên nhận xuất bản và bảo toàn workspace](evidence/publication.json), [kiểm thử export sạch](evidence/clean-exports.json), [quyết định kỹ thuật và giới hạn](evidence/progress.md). Các nhánh dùng chung code đã duyệt, có README và biên nhận riêng theo thành viên.

| Nhánh | Người phụ trách | Bàn giao |
| --- | --- | --- |
| `research/adaptive-phat-data` | Phát | Pair pool, chia vai trò, teacher cache và nhóm train. [Hướng dẫn Phát](../adaptive-phat-handoff-20261128/README.md) |
| `research/adaptive-thanh-evaluation` | Thanh | Baseline cố định, báo cáo từng query và bảng so sánh. [Hướng dẫn Thanh](../adaptive-thanh-handoff-20261128/README.md) |
| `research/adaptive-khuong-training-routing` | Khương | Student, router và route artifact. [Hướng dẫn Khương](../adaptive-khuong-handoff-20261128/README.md) |

- [Đặc tả chung](superpowers/spec.md) và [kế hoạch](superpowers/plan.md).
- [Phạm vi ủy quyền và quy trình](evidence/workflow.md), [dữ liệu](evidence/task-1-report.md), [model](evidence/task-2-report.md), [router và đánh giá](evidence/task-3-report.md), [CLI và demo](evidence/task-4-report.md).
- Repository nền có 821 test, 49 lỗi và 7 skip trong runtime CPU sẵn có. Đối chiếu tên từng lỗi và skip được lưu trong evidence. [So sánh nền](evidence/legacy-comparison.json)

## Chạy thử CPU

Từ thư mục gốc repository với Python 3.11 trở lên, dùng PowerShell. Bỏ qua site packages bằng `-S` để chạy cả pipeline demo mà không cần Torch, Transformers hay mạng.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python -S scripts/adaptive_study.py --help
python -S scripts/run_adaptive_phat.py --help
python -S scripts/run_adaptive_phat.py --config configs/adaptive/phat.json
python -S scripts/run_adaptive_thanh.py --config configs/adaptive/thanh.json
python -S scripts/run_adaptive_khuong.py --config configs/adaptive/khuong.json
```

Mỗi wrapper in thư mục kết quả mới dưới `evidence/runs` của chủ nhánh. `--out PATH` dùng thư mục mới do bạn chỉ định. Các khóa bắt buộc của config là `owner`, `output_root`, `role`, `k`, `gain`, `seed`, `ridge`, `eta`, `include_image`. Đường dẫn `output_root` tương đối tính từ repo. Wrapper ghi cấu hình đã dùng vào `config.json`. Các lệnh thí nghiệm dùng CLI chung và nhận tham số tường minh.

Kiểm tra `pairs.json` có bốn role, `training-groups.json` và `router.json` dùng train, `reports/routed/report.json` đo trên development mặc định và `aggregate/aggregate.md` có đủ sáu policy. Demo dùng điểm S/T/I giả lập và chi phí giả định. I đi qua importer với ảnh PPM tổng hợp một pixel và điểm nhập tay. Chọn `"include_image": false` trong config của owner hoặc `python -S scripts/adaptive_study.py demo --text-only` để chạy bản S/T. Bài test model dùng encoder BERT nhỏ khởi tạo tại chỗ để kiểm tra gradient, lưu, nạp và điểm số. Kết quả pretrained trên dữ liệu thật, CUDA latency, VLM và hiệu quả KD/router cần đo trong thí nghiệm riêng.

## 1. Đóng băng dữ liệu

Phát chuẩn bị file UTF-8 trong thư mục cục bộ `data/processed/adaptive-input`. Dùng candidate F9 đã chốt về retrieval, OCR, thứ tự và top-k. [Định dạng F9 và bộ Jev](../jev-runnable-team-kit-20261120/README.md)

| File | Nội dung |
| --- | --- |
| `f9-pairs.json` | `dataset`, `top_k`, `queries` và `pages` gồm tên dataset, giới hạn ứng viên và hai map ID sang text. `pairs` là danh sách có thứ tự `[query_id,page_id]`. Có thể thêm `base_scores` theo thứ tự pair và `units` map page sang đơn vị đánh giá. |
| `doc-ids.json` | Mọi page ID ánh xạ sang document ID gốc. |
| `query-groups.json` | Mọi query ID ánh xạ sang nhóm query cùng nguồn hoặc cùng biến thể. |
| `roles.json` | Mọi query ID có đúng một role `train`, `development`, `calibration`, `test`. |
| `qrels.json` | Map `{query_id:{label_unit_id:grade}}` với grade hữu hạn, không âm. Với train, ID nhãn là page. Grade 0 là đã xét và không liên quan. ID vắng mặt là chưa xét. Giữ cả positive ngoài candidate pool. |

Chốt group và document trước khi lập candidate pool theo role. Validator từ chối document hoặc query family xuất hiện xuyên role. Với bundle nhiều role, dùng pool tổng hợp đã được kiểm soát nguồn trước khi prepare. Nếu file nguồn khai báo `partition`, role phải phù hợp với nguồn `train`, `validation` hoặc `test`. Qrels train và development dùng cho quy trình dưới đây. Nhãn test niêm phong do người giữ nhãn quản lý đến khi giao thức được chốt. Đánh giá nhãn cấp document cần `units` tường minh, gồm cả ViMDoc. Export train dùng nhãn cấp page.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$private = (Resolve-Path 'data/processed/adaptive-input').Path
$run = Join-Path $private ('adaptive-' + [guid]::NewGuid().ToString('N'))
$pairs = "$run/prepared/pairs.json"
$qrels = "$private/qrels.json"
$teacher = "$run/actions/T.json"

function Invoke-Adaptive {
    & python scripts/adaptive_study.py @args
    if ($LASTEXITCODE -ne 0) { throw "adaptive_study.py failed ($LASTEXITCODE)" }
}

Invoke-Adaptive prepare --pairs "$private/f9-pairs.json" --documents "$private/doc-ids.json" --groups "$private/query-groups.json" --roles "$private/roles.json" --out "$run/prepared"
Get-FileHash -Algorithm SHA256 -LiteralPath $pairs,$qrels
```

Giữ nguyên byte của pair pool và qrels. Cache action ghi `pairs_sha256`, vector `scores` đúng thứ tự pair, `cost_ms` đủ query, manifest danh tính model, revision, nguồn và loại thời gian.

## 2. Tạo T và chạy ma trận student

Các lệnh tiếp theo dùng biến ở phần 1. Cài runtime tùy chọn vào môi trường model của bạn. Ví dụ dùng BGE và Qwen với revision đã pin trong cấu hình Jev. Chọn `cuda` khi máy có Torch/CUDA phù hợp, hoặc sửa `$device` thành `cpu`. Có thể dùng đường dẫn checkpoint đầy đủ cục bộ rồi để loader tính digest từ nội dung, hoặc truyền digest qua `--revision` để kiểm tra.

```powershell
python -m pip install -r requirements/adaptive-models.txt
$models = Get-Content -Raw -Encoding UTF8 configs/jev/models.json | ConvertFrom-Json
$device = 'cuda'

Invoke-Adaptive score --pairs $pairs --action T --backend qwen --model $models.qwen.model --revision $models.qwen.revision --device $device --max-length 1024 --out $teacher
Invoke-Adaptive score --pairs $pairs --action S --backend bge --model $models.bge.model --revision $models.bge.revision --device $device --max-length 512 --out "$run/actions/base.json"

$trainingRuns = @('base')
foreach ($strategy in @('top', 'stratified', 'sibling')) {
    $groups = "$run/groups/$strategy.json"
    Invoke-Adaptive export-train --pairs $pairs --qrels $qrels --teacher $teacher --size 20 --strategy $strategy --seed 42 --out $groups

    foreach ($variant in @('gold', 'kd', 'kd-pair')) {
        $name = "$strategy-$variant"
        $objective = if ($variant -eq 'gold') { 'gold' } else { 'kd' }
        $pairWeight = if ($variant -eq 'kd-pair') { 0.1 } else { 0.0 }
        $checkpoint = "$run/checkpoints/$name"
        Invoke-Adaptive train --groups $groups --model $models.bge.model --revision $models.bge.revision --objective $objective --epochs 1 --learning-rate 0.00002 --temperature 1.0 --pair-weight $pairWeight --seed 42 --device $device --max-length 512 --out $checkpoint
        Invoke-Adaptive score --pairs $pairs --action S --backend bge --model $checkpoint --device $device --max-length 512 --out "$run/actions/$name.json"
        $trainingRuns += $name
    }
}
```

Score ghi thời gian per query từ tokenization qua forward đến chuyển điểm về máy chủ. Chi phí này bỏ qua thời gian nạp model và retrieval. Giữ base chung cho cả ba sampler. `gold` cần ít nhất hai trang đã xét và một positive mỗi nhóm; `kd` cần ít nhất hai candidate. Manifest ghi `groups_skipped_by_reason` và `steps` thực tế. Nếu mọi nhóm đều bị bỏ, lệnh báo lỗi trước khi nạp model. `gold` dùng nhãn đã xét, `kd` khớp phân bố teacher, `kd-pair` thêm loss so sánh positive với negative được xác minh bằng nhãn 0. Trang chưa xét không trở thành negative trong pair loss. Các sampler giữ mọi candidate positive, sau đó lấy theo điểm cao, tầng điểm hoặc cùng document. Ma trận là lệnh cho thí nghiệm tương lai. File groups ghi hash byte gốc của pair và teacher cache. Checkpoint có `training_manifest.json` ghi nguồn dữ liệu, model khởi tạo, digest và tham số.

Thanh so sánh student trên development trước khi chọn một checkpoint cho router. Dùng cùng k, gain và pool cho cả hai loại so sánh.

```powershell
$protocolArgs = @('--role', 'development', '--k', '10', '--gain', 'linear', '--shared-ms', '0')
$trainingReports = @()
foreach ($name in $trainingRuns) {
    $dir = "$run/reports/training/$name"
    Invoke-Adaptive evaluate --pairs $pairs --qrels $qrels --student "$run/actions/$name.json" --policy direct-S --run-id $name --out $dir @protocolArgs
    $trainingReports += "$dir/report.json"
}
Invoke-Adaptive aggregate --comparison training --reference base --reports @trainingReports --out "$run/aggregate-training" --seed 42
```

`--shared-ms 0` để báo cáo riêng cost các action và router. Nếu đưa retrieval vào mô phỏng bằng một hằng số per query, ghi rõ nguồn và dùng cùng `--shared-ms` cho mọi policy. Report sẽ đánh dấu cost có thành phần giả định.

## 3. Thêm I từ scorer ảnh chính thức

Chạy scorer chính thức của checkpoint VLM đã chọn trên đúng file ảnh ứng với từng page ID, cùng query và thứ tự candidate. Khóa full commit 40 hex hoặc content digest SHA-256 64 hex cho checkpoint. Tạo `vlm-scoring-spec.json` trước khi chạy, ghi `model_id`, `revision`, phiên bản scorer và processor, prompt nguyên văn, thiết lập render (DPI, crop và màu), resize/token cap, dtype và cách đọc score. Lưu SHA-256 của byte từng ảnh thực sự đã đưa vào model, sau render. Tính thời gian theo query cùng phạm vi xử lý với policy đem so sánh và ghi phạm vi này trong config.

Dữ liệu scorer xuất ra `I-scorer-results.json` có đúng một hàng `[query_id,page_id,score]` cho mỗi pair, `cost_ms` có mọi query và `images_sha256` có mọi candidate page. Scorer phải tính SHA-256 trên snapshot byte của pairs và scoring spec trước khi chấm, dùng đúng các snapshot đó để chạy và ghi cả hai digest gốc vào kết quả. Ví dụ cho pool một pair dùng các chuỗi hex minh họa.

```json
{
  "scores": [["q1", "p1", 0.81]],
  "cost_ms": {"q1": 52.4},
  "device": "cuda:0",
  "hardware": "NVIDIA A100-SXM4-80GB",
  "timing_scope": "per_query_render_tokenize_forward_transfer",
  "images_sha256": {"p1": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
  "pairs_sha256": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
  "scoring_spec_sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
}
```

```powershell
$specPath = "$private/vlm-scoring-spec.json"
$vlm = Get-Content -Raw -Encoding UTF8 -LiteralPath $specPath | ConvertFrom-Json
$specDigest = (Get-FileHash -Algorithm SHA256 -LiteralPath $specPath).Hash.ToLowerInvariant()
$pairsDigest = (Get-FileHash -Algorithm SHA256 -LiteralPath $pairs).Hash.ToLowerInvariant()
Copy-Item -LiteralPath "$private/I-scorer-results.json" -Destination "$run/I-raw.json"
$raw = Get-Content -Raw -Encoding UTF8 -LiteralPath "$run/I-raw.json" | ConvertFrom-Json
if ($raw.pairs_sha256 -ne $pairsDigest -or $raw.scoring_spec_sha256 -ne $specDigest) { throw 'Producer digest mismatch' }
Invoke-Adaptive import-action --pairs $pairs --scoring-spec $specPath --raw "$run/I-raw.json" --action I --model-id $vlm.model_id --revision $vlm.revision --timing-kind measured --out "$run/actions/I.json"
```

Chỉ dùng `measured` khi scorer thực sự đo thời gian, đồng bộ thiết bị nếu cần. Nếu timing là giả định, dùng `--timing-kind assumed`. Import đối chiếu hai digest gốc, kiểm coverage và lưu digest raw, ảnh cùng thông tin `device`, `hardware`, `timing_scope` mà scorer xuất. Giữ file scoring spec chính xác đã hash trong gói chuyển giao, cùng raw nếu người nhận cần import lại.

## 4. Fit router, route và so sánh

Chọn một student từ report development. Ví dụ dưới đây lấy tên run do nhóm chọn, kiểm tra cache tồn tại, rồi khóa S/T, thêm I nếu đã import. Khương fit trên train. Thanh so sánh `eta` trên development với các policy cố định. Điều chỉnh `eta` theo budget của nghiên cứu và ghi lại lựa chọn trước khi đánh giá calibration hoặc test theo giao thức đã chốt.

```powershell
$selectedStudent = Read-Host 'Training run_id selected on development'
if ($selectedStudent -notin $trainingRuns) { throw 'Unknown student run_id' }
$student = "$run/actions/$selectedStudent.json"
$actionArgs = @('--student', $student, '--teacher', $teacher)
$policies = @('direct-S', 'direct-T', 'cascade-T')
if (Test-Path -LiteralPath "$run/actions/I.json") {
    $actionArgs += @('--image', "$run/actions/I.json")
    $policies += @('direct-I', 'cascade-I')
}

$routingReports = @()
foreach ($policy in $policies) {
    $dir = "$run/reports/routing/$policy"
    Invoke-Adaptive evaluate --pairs $pairs --qrels $qrels @actionArgs @protocolArgs --policy $policy --run-id $policy --out $dir
    $routingReports += "$dir/report.json"
}

$etaGrid = @(0.0, 0.002, 0.01)
$ridge = 1.0
foreach ($trial in 0..($etaGrid.Count - 1)) {
    $name = "routed-$trial"
    $eta = $etaGrid[$trial].ToString([Globalization.CultureInfo]::InvariantCulture)
    $router = "$run/routers/$name.json"
    $route = "$run/routes/$name.json"
    $dir = "$run/reports/routing/$name"
    Invoke-Adaptive fit-router --pairs $pairs --qrels $qrels @actionArgs --gain linear --k 10 --ridge $ridge --eta $eta --out $router
    Invoke-Adaptive route --pairs $pairs @actionArgs --router $router --out $route
    Invoke-Adaptive evaluate --pairs $pairs --qrels $qrels @actionArgs @protocolArgs --route $route --run-id $name --out $dir
    $routingReports += "$dir/report.json"
}

Invoke-Adaptive aggregate --comparison routing --reference direct-S --reports @routingReports --out "$run/aggregate-routing" --seed 42
```

Router dự đoán nDCG gain so với S từ đặc trưng query, candidate, OCR và đầu ra S. Phạt theo trung bình cost của action trên train. File route ghép action đã chọn với ranking nguyên vẹn của cache đó, giữ score theo page và thời gian quyết định per query. Với replay, `direct-T` và `direct-I` chỉ trả chi phí action đích, `cascade-T` và `cascade-I` trả S cộng action đích. Router trả S cộng router overhead, cộng action bổ sung nếu chọn T/I. Chi phí offline replay không phản ánh latency end-to-end thực đo của hệ thống online.

Bảng CSV, JSON và Markdown chứa nDCG, MRR, Recall, độ phủ S, tần suất action, cost, chênh lệch nDCG có bootstrap theo cụm document/query family và positive harm trung bình. Cột `timing_context` giữ `device`, `hardware` và `timing_scope` cho từng thành phần tính phí. Đọc `cost_comparison_to_reference` trước khi diễn giải `mean_cost_ms`. Chỉ `comparable replay` cho phép so chi phí replay với baseline. `incomparable` ghi rõ chi phí giả định, thiếu ngữ cảnh hoặc khác thiết bị/phần cứng/phạm vi đo; các chỉ số chất lượng vẫn ghép cặp được. Một cụm duy nhất không đủ ước lượng khoảng tin cậy. Positive harm là số liệu thực nghiệm, chưa có chứng nhận conformal risk control.

## 5. Chuyển giao và gộp

**Chuyển code.** Nếu có bản sửa dùng chung mới, dùng SHA commit đã thống nhất và cherry-pick vào nhánh của mình. Giữ cấu hình/tài liệu riêng của chủ nhánh. Ví dụ cherry-pick từ nhánh Khương sang nhánh Thanh sau khi người phụ trách cung cấp SHA sửa code.

```powershell
git fetch origin research/adaptive-khuong-training-routing
git switch research/adaptive-thanh-evaluation
$codeCommit = Read-Host 'Reviewed shared code commit SHA'
git show --stat $codeCommit
git cherry-pick $codeCommit
```

**Chuyển kết quả.** Dùng kênh nội bộ được phép vì pair chứa OCR, qrels chứa nhãn và group train chứa text. Ví dụ gói replay của một trial routing đã chọn và toàn bộ baseline cùng protocol. Thanh có thể lấy các `report.json` đã xác minh để gộp. Model weights chỉ cần nếu bên nhận sẽ chạy lại inference/training. Gói dưới đây giữ config chạy, training manifest nếu có, cache và route đầy đủ để replay.

```powershell
$selectedTrial = Read-Host 'Selected routed run_id'
if ($selectedTrial -notin ('routed-0','routed-1','routed-2')) { throw 'Unknown routing trial' }
$handoff = "$run/handoff-$selectedTrial"
if (Test-Path -LiteralPath $handoff) { throw 'Choose a fresh handoff directory' }
New-Item -ItemType Directory -Path "$handoff/actions","$handoff/reports" | Out-Null
Copy-Item -LiteralPath $pairs,$qrels -Destination $handoff
Copy-Item -LiteralPath $student -Destination "$handoff/actions/S.json"
Copy-Item -LiteralPath $teacher -Destination "$handoff/actions/T.json"
if (Test-Path -LiteralPath "$run/actions/I.json") {
    Copy-Item -LiteralPath "$run/actions/I.json" -Destination "$handoff/actions/I.json"
    Copy-Item -LiteralPath "$run/I-raw.json",$specPath -Destination $handoff
}
Copy-Item -LiteralPath "$run/routers/$selectedTrial.json" -Destination "$handoff/router.json"
Copy-Item -LiteralPath "$run/routes/$selectedTrial.json" -Destination "$handoff/route.json"
foreach ($id in ($policies + $selectedTrial)) {
    New-Item -ItemType Directory -Path "$handoff/reports/$id" | Out-Null
    Copy-Item -LiteralPath "$run/reports/routing/$id/report.json" -Destination "$handoff/reports/$id"
}
$trainingManifest = "$run/checkpoints/$selectedStudent/training_manifest.json"
if (Test-Path -LiteralPath $trainingManifest) {
    Copy-Item -LiteralPath $trainingManifest -Destination $handoff
}
$config = [ordered]@{
    git_commit = (git rev-parse HEAD)
    student_run_id = $selectedStudent
    route_run_id = $selectedTrial
    role = 'development'
    gain = 'linear'
    k = 10
    group_size = 20
    seed = 42
    ridge = $ridge
    eta_grid = $etaGrid
    shared_ms = 0
    device = $device
    model_pins = $models
}
[IO.File]::WriteAllText("$handoff/config.json", ($config | ConvertTo-Json -Depth 20), [Text.UTF8Encoding]::new($false))

$bundleRoot = (Resolve-Path -LiteralPath $handoff).Path
$entries = @(Get-ChildItem -LiteralPath $bundleRoot -File -Recurse |
    Sort-Object FullName |
    ForEach-Object {
        [pscustomobject]@{
            path = $_.FullName.Substring($bundleRoot.Length + 1)
            sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $_.FullName).Hash
        }
    })
$entries | Export-Csv -LiteralPath "$bundleRoot/checksums.csv" -NoTypeInformation -Encoding UTF8
```

Bên nhận trỏ `$received` vào thư mục đã nhận, kiểm file theo manifest rồi chạy gộp. Dùng run ID duy nhất trong một phép so sánh. Các report phải khớp dataset, hash pair/qrels, role, k, gain, đơn vị, shared cost, synthetic flag và query set. Routing yêu cầu cùng student. Training dùng `--comparison training` và các report `direct-S`.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$received = (Resolve-Path (Read-Host 'Received bundle directory')).Path
foreach ($entry in (Import-Csv -LiteralPath "$received/checksums.csv")) {
    $path = Join-Path $received $entry.path
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $path -ErrorAction Stop).Hash -ne $entry.sha256) {
        throw "Checksum mismatch for $($entry.path)"
    }
}
if (Test-Path -LiteralPath "$received/actions/I.json") {
    $imageAction = Get-Content -Raw -Encoding UTF8 -LiteralPath "$received/actions/I.json" | ConvertFrom-Json
    $specDigest = (Get-FileHash -Algorithm SHA256 -LiteralPath "$received/vlm-scoring-spec.json").Hash
    if ($specDigest -ne $imageAction.manifest.scoring_spec_sha256) { throw 'VLM scoring spec mismatch' }
}
$reports = @(Get-ChildItem -LiteralPath "$received/reports" -Filter report.json -File -Recurse |
    Sort-Object FullName | ForEach-Object FullName)
python -S scripts/adaptive_study.py aggregate --comparison routing --reference direct-S --reports @reports --out "$received/aggregate" --seed 42
if ($LASTEXITCODE -ne 0) { throw "Aggregation failed ($LASTEXITCODE)" }
```

### Kiểm tra trước khi bàn giao

- [ ] Phát chốt pair/qrel version, role và group, kiểm document leakage và hash cache.
- [ ] Khương lưu provenance checkpoint, router, route và cách chọn student, eta.
- [ ] Thanh kiểm policy cost, thống nhất protocol, đối chiếu hash, gộp các báo cáo cùng loại.
- [ ] Các chủ nhánh chạy demo `-S` và lưu kết quả xác minh trong evidence của mình.
- [ ] Gửi gói nội bộ kèm checksum và SHA code dùng để sinh kết quả. Reviewer xác nhận hash trước khi tổng hợp.
