# Demo tìm trang bằng chứng

Trên máy đã chuẩn bị dữ liệu, chạy `.\demo\pdf-evidence-search\run.ps1 -Port 8766` từ gốc repo rồi mở [demo cục bộ](http://127.0.0.1:8766/). Nếu kho dữ liệu ở ngay thư mục gốc của bản sao này, cũng có thể nhấp đúp **Mo-demo.cmd**. Dừng máy chủ bằng Ctrl+C.

[Cài đặt sau khi pull](#cai-dat) · [Chỉ số và nguồn](#chi-so) · [Phát triển và kiểm thử](#phat-trien)

## Kịch bản trình bày trong một phút

1. Trong **Tìm tự do**, chọn **Doanh thu Healthfirst**. Kết quả đầu là trang 16. Chọn **Phóng to** để đọc số liệu, rồi nhấn Esc. Bật **Xếp lại bằng BGE** để xem thứ hạng BM25 và BGE trên cùng thẻ.
2. Chọn **Thêm PDF / ảnh** hoặc kéo nhiều tệp vào khung tìm kiếm. Gõ từ khóa có trong tài liệu, bấm **Tìm trang**, chọn kết quả và mở trang gốc. Để quay lại dữ liệu mẫu, chọn **Kho mẫu ViDoSeek**.
3. Chọn **Trước và sau BGE**, bấm **Về câu mẫu** rồi **QPAF + BGE**. Với câu hỏi về hydro, trang 7 từ hạng 3 lên hạng 1. Mở **Kết quả trên 172 câu** để so sánh chất lượng, thời gian và chi phí.
4. Trong **Đối chứng F9 / F7**, chọn **Về câu mẫu**. Với câu Ahlstrom, F9 đưa trang 4 lên đầu, F7 chọn trang 16. Mở trang 4 để xem các lĩnh vực tăng trưởng ở mục *Grow current businesses*. Mở **Kết quả F9 và F7 trên 172 câu** để so sánh hai cấu hình trên toàn tập.

### F9 và F7 khác nhau ở đâu?

Hai cấu hình đều kết hợp điểm từ khóa (BM25), ngữ nghĩa (Dense) và hình ảnh (Visual). Mỗi cấu hình tự chọn 20 trang để Qwen3-Reranker-4B chấm lại.

| Nút trong demo | Cách kết hợp ba kênh | Trọng số của điểm Qwen sau chuẩn hóa |
|---|---|---:|
| F9 · QPAF (thích ứng) | Phương pháp nhóm đề xuất, điều chỉnh trọng số theo từng cặp câu hỏi và trang | λ = 0,9 |
| F7 · Static (cố định) | Cấu hình đối chứng, giữ nguyên bộ trọng số cho mọi cặp | λ = 0,8 |

Hệ số λ dùng ở bước trộn điểm cuối. Vì hai cấu hình có thể chọn danh sách ứng viên khác nhau và dùng λ khác nhau, chênh lệch phản ánh cả hệ thống. Xem [đối chứng giữ cùng danh sách ứng viên](../../docs/reports/tasks/qpaf-controlled-ablation-20261209/README.md) nếu cần phân tích riêng đóng góp của QPAF.

## Cách đọc kết quả

Demo mở ở **Đối chứng F9 / F7** với câu hỏi về Ahlstrom. F9 xếp trang 4 ở hạng 1, F7 xếp trang 4 ở hạng 2. Trong **Tìm tự do**, chọn **Chi phí hydro** để tìm theo chữ trong bảng (`H2 cost SoA2016`). BM25 xếp trang 7 ở hạng 2.

Trong cả ba tab, dấu **✓ Trang đúng** cho biết kết quả khớp cả tài liệu và số trang theo nhãn gốc ViDoSeek. Dòng dưới **Kết quả** cho biết thứ hạng của trang đúng trong cấu hình đang xem. Nếu trang đó nằm ngoài Top 3, bấm liên kết để mở đúng trang trong PDF gốc. Việc đối chiếu diễn ra sau khi xếp hạng.

Trong **Tìm tự do**, chọn **Ngẫu nhiên** hoặc dùng nguyên văn câu hỏi tiếng Anh trong nhóm **ViDoSeek · TEST-172** để xem nhãn. Năm gợi ý, các từ khóa thử nhanh, câu hỏi khác và tài liệu cá nhân hiển thị **Chưa có nhãn đối chiếu**.

Trong **Tìm tự do → Kho mẫu ViDoSeek**, chọn **Chọn câu hỏi mẫu** để lọc bằng tiếng Anh hoặc tiếng Việt có dấu hay không dấu. Có 5 gợi ý để bắt đầu và 172 câu hỏi gốc. **Ngẫu nhiên** chọn một câu trong TEST-172 khác câu hiện tại. Mỗi lần chọn, ứng dụng dùng câu tiếng Anh để tìm trên toàn kho bằng BM25 và BGE nếu bật. Bản dịch chỉ hỗ trợ đọc hiểu. Thứ hạng có thể khác hai tab phát lại.

**Xem kho tài liệu** cho phép lọc 292 PDF theo tên ngắn, mã hoặc nội dung câu hỏi liên quan, lật trang và mở PDF đúng trang đang xem. Với tài liệu có câu hỏi mẫu, chọn câu bên dưới ảnh để tìm trên toàn kho. Tên ngắn và bản dịch trong `index.html` gắn với mã tài liệu và mã câu hỏi của bộ dữ liệu cố định.

Khi bật BGE, bạn có thể đọc kết quả BM25 ngay trong lúc đợi CPU chấm điểm. Khi chấm xong, các thẻ hiển thị cả hai thứ hạng. Nếu BGE gặp lỗi, giao diện giữ kết quả BM25 và báo lỗi. Máy chủ lưu tạm điểm BGE của tối đa 32 truy vấn kho mẫu trong bộ nhớ. Khi có nhãn **Đã dùng lại điểm BGE**, thời gian hiển thị là thời gian trả kết quả đã lưu. Tài liệu tải lên được chấm lại mỗi lần tìm.

Các tab mở cùng địa chỉ demo cập nhật danh sách khi thêm hoặc gỡ tệp. Nếu bộ tài liệu thay đổi ở tab khác, hãy bấm **Tìm trang** để chạy lại câu hỏi trên bộ mới.

- **Tìm tự do** chạy BM25 trực tiếp trên văn bản. BGE tùy chọn dùng bge-reranker-v2-m3 INT8 trên CPU, chấm tối đa 8 trang có từ khóa khớp. Mỗi trang dùng đoạn văn gần từ khóa, tối đa 800 ký tự. Để giảm thời gian chấm trên CPU, mỗi cặp câu hỏi và đoạn văn được giới hạn ở 128 token. Nội dung vượt giới hạn có thể bị cắt. Điểm BM25 dùng để so các trang trong cùng truy vấn. Chế độ này không chạy cổng QPAF và không sinh câu trả lời.
- **Đối chứng F9 / F7** phát lại kết quả F9 và F7, ưu tiên hai tệp xếp hạng gốc có độ trễ. Khi cả hai cùng vắng mặt, ứng dụng dùng bảng điểm đã niêm phong ngày 02/11/2026 trong `results/lab/vidoseek/heldout/`, có nhãn riêng. Độ trễ L4 trong bảng online khi đó chỉ dùng để tham khảo. Dữ liệu sai SHA-256 sẽ báo lỗi.
- **Trước và sau BGE** phát lại thứ hạng QPAF và QPAF + BGE trên 20 ứng viên đã lưu.
- **Tài liệu của tôi** dùng chung giữa các tab của máy chủ cục bộ này. Tối đa 200 trang và 64 MB tổng cộng. Ảnh PNG/JPG và trang PDF không có lớp chữ được đọc bằng OCR tiếng Việt và tiếng Anh. Kết quả phụ thuộc chất lượng bản quét. Gỡ tệp bằng dấu × hoặc dừng máy chủ để bỏ bộ tài liệu trong bộ nhớ. Bản gốc trên máy vẫn nguyên vẹn.

<a id="cai-dat"></a>

## Cài đặt sau khi pull

Để hiển thị nhãn, đặt tệp gốc `vidoseek.json` ở `data/raw/vidoseek-e91a92b/` cạnh thư mục `pdfs`. Máy chủ kiểm tra SHA-256 và đối chiếu mã câu hỏi, nội dung câu hỏi và mã trang với TEST-172 khi khởi động. Nếu thiếu tệp, demo vẫn chạy và báo chưa có nhãn.

Xem [hướng dẫn chuẩn bị kho ViDoSeek](../../docs/reports/tasks/pdf-evidence-demo-20261211/README.md) và [lệnh tạo cohort](../../docs/reports/tasks/external-vidoseek-test172-20261202/README.md). Đặt `cohort.json` trong `.cache/heaven-vidoseek-test172-20261210/`.

Chạy bằng PowerShell từ thư mục dự án. Nếu đang phát triển ở nhánh khác, lưu các thay đổi của bạn trước khi chuyển nhánh. Với bản clone mới, dùng Python 3.11 và tạo môi trường một lần.

```powershell
git fetch origin demo/pdf-evidence-bge
git switch demo/pdf-evidence-bge
git pull --ff-only origin demo/pdf-evidence-bge
py -3.11 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install numpy Pillow pypdfium2
```

1. Đặt 292 PDF ViDoSeek gốc dưới `data/raw/vidoseek-e91a92b/pdfs/`, giữ nguyên tên theo mã tài liệu. Kho PDF nằm ngoài Git. Máy chủ kiểm tra kho này khi khởi động, kể cả khi chỉ dùng phần upload.
2. Tạo tệp cho 172 câu hỏi và 5.385 trang từ hai nguồn đã có trong repo. Lệnh sau giữ nguyên tệp đã có.

```powershell
$cache = '.cache/heaven-vidoseek-test172-20261210'
New-Item -ItemType Directory -Force -Path $cache | Out-Null
if (-not (Test-Path "$cache/cohort.json")) {
    & $py scripts/external_test172.py prepare `
        --bundle results/m2.8/RUN-QPAF-M2_8-EXPANSION-001-20261021T042029Z-A01/bundle `
        --page-manifest results/m2.6/RUN-QPAF-M2_6-FULL-OCR-001-20261019T135838Z-A01/output/page_hashes.csv `
        --out "$cache/cohort.json"
}
Get-FileHash "$cache/cohort.json" -Algorithm SHA256
```

3. Đối chiếu SHA-256 với `COHORT_SHA` trong [máy chủ](../../src/qpaf/pdf_evidence_demo.py). Để phát lại lượt online, đặt cả `f9-live-rankings.jsonl` và `static-qwen4b-live-rankings.jsonl` trong cùng thư mục với `cohort.json`. Nếu thiếu đúng một tệp hoặc sai mã băm, kiểm tra lại nguồn. Khi thiếu cả hai tệp, máy chủ dùng dữ liệu lịch sử trong Git.
4. Chạy `.\demo\pdf-evidence-search\run.ps1 -Port 8766`. Nếu dùng worktree, script tự tìm kho dữ liệu của checkout chính. Có thể truyền `-DataRoot 'D:\QPAF'` để chọn thư mục khác có `.venv`, `.cache` và `data`.

### Bật OCR và BGE cục bộ

```powershell
& $py -m pip install tesserocr==2.13.0 onnxruntime==1.32.0 tokenizers==0.22.2
```

Các tài nguyên bổ sung nằm dưới `.cache/pdf-evidence-demo/` trong kho dữ liệu và không đi kèm Git.

- `tessdata/` chứa `vie.traineddata` và `eng.traineddata` từ [tessdata_fast 4.1.0](https://github.com/tesseract-ocr/tessdata_fast/tree/4.1.0).
- `bge/` chứa `tokenizer.json` và `model_int8.onnx` từ [bản ONNX đã dùng](https://huggingface.co/onnx-community/bge-reranker-v2-m3-ONNX/tree/6f5ff65298512715a1e669753bc754d2bc8f367b). Tệp mô hình nằm trong thư mục onnx của nguồn.

<a id="chi-so"></a>

## Chỉ số trong demo và báo cáo

Các bảng dưới dùng **ViDoSeek TEST-172**, đánh giá hậu nghiệm trên 172 câu hỏi. Bản tiếng Anh của nhóm đánh số hai bảng là 4.5 và 4.7. Bản tiếng Việt sắp xếp Chương 4 theo mục tiêu dùng số 4.12 và 4.21. Khi đối chiếu phiên bản khác, hãy dùng tên tập, cấu hình và phạm vi đo.

| Vị trí | Chỉ số hiển thị | Phạm vi đo |
|---|---|---|
| Tìm tự do và tài liệu tải lên | Điểm BM25 hoặc thứ hạng trước/sau BGE, số trang và thời gian xử lý | Với câu hỏi gốc TEST-172 trên kho mẫu có nhãn, demo hiển thị thêm thứ hạng trang đúng |
| Trước và sau BGE | nDCG@10, MRR@10, Recall@1/3/10, trung bình, p50, p95 và chi phí L4 ước tính trên 1.000 câu | Chấm lại 20 ứng viên, ba cột tương ứng QPAF, QPAF + BGE và QPAF + Qwen4B |
| Đối chứng F9 / F7 | nDCG@10, Recall@1/3/20, độ trễ trung bình L4, λ và số câu khác trang đầu | Truy xuất online toàn kho. Nếu máy phát lại dữ liệu lịch sử, bảng lịch sử xuất hiện riêng cạnh bảng online tham khảo |

### Chấm lại 20 trang do QPAF chọn

| Cấu hình | nDCG@10 | MRR@10 | R@1 | R@3 | R@10 | Trung bình (ms) | p50 / p95 (ms) | USD / 1.000 câu |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| QPAF trước chấm lại | 0,8255 | 0,7776 | 66,28% | 89,53% | 97,09% | — | — | 0 |
| QPAF + BGE | 0,8634 | 0,8254 | 72,09% | 92,44% | 97,67% | 154 | 146 / 274 | 0,032 |
| QPAF + Qwen4B | 0,8966 | 0,8723 | 81,40% | 92,44% | 97,09% | 2.135 | 2.032 / 3.464 | 0,440 |

Thời gian chỉ tính chấm lại văn bản OCR khi mô hình đã nạp trên NVIDIA L4. Chi phí chỉ tính bước này, ước tính theo đơn giá của báo cáo 0,000206 USD/giây. Nguồn gồm [điểm đánh giá](../../docs/reports/tasks/qpaf-defense-evidence-20261211/evidence/vidoseek-l4-evaluation.json), [thời gian](../../docs/reports/tasks/qpaf-defense-evidence-20261211/evidence/vidoseek-l4-timings.json), [bảng quy đổi](../../docs/reports/tasks/external-vidoseek-test172-20261202/README.md) và [dữ liệu phát lại của demo](../../docs/reports/tasks/pdf-evidence-bge-demo-20261211/evidence/bge-replay.json).

### Truy xuất online trên toàn kho

| Cấu hình | nDCG@10 | R@1 | R@3 | R@20 | Độ trễ trung bình trên L4 (ms/câu) |
|---|---:|---:|---:|---:|---:|
| F9 · QPAF + Qwen4B | 0,8928 | 80,81% | 92,44% | 97,67% | 2.319,86 |
| F7 · Static + Qwen4B | 0,8926 | 79,65% | 93,60% | 97,67% | 2.205,02 |

Dùng [kết quả online tại commit 008e0dd](https://github.com/khuonglaptri3/qpaf-visual-document-retrieval/blob/008e0ddd207df701c34b493156b2abb0d3ad46f4/docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/test172-comparison-results.json), trường `systems` của `f9-live` và `static-qwen4b-live`. Thời gian bao gồm cả truy xuất và chấm lại. Trong lượt này, F9 và F7 khác trang đầu ở 4/172 câu. Con số đó đếm bất đồng giữa hai hệ thống, chưa cho biết bên nào đúng.

Khi `historical=true`, các thẻ trang và bảng **Phát lại lịch sử** thuộc [lượt ngày 02/11/2026](../../results/lab/vidoseek/heldout/heldout_result.json), trường `mean.f9_qpaf_qwen4b` và `mean.f7_static_qwen4b`. Lượt này chỉ có nDCG@10, Recall@1 và Recall@3. Bảng online vẫn hiển thị riêng để đối chiếu.

| Lượt lịch sử | nDCG@10 | R@1 | R@3 |
|---|---:|---:|---:|
| F9 | 0,8980 | 81,98% | 92,44% |
| F7 | 0,8951 | 80,23% | 93,02% |

### Cách đọc nhanh

- **nDCG@10** đánh giá thứ tự 10 trang đầu, ưu tiên trang liên quan ở gần đầu danh sách.
- **MRR@10** lấy trung bình nghịch đảo thứ hạng của trang đúng đầu tiên. Không có trang đúng trong 10 hạng đầu thì câu đó được 0.
- **Recall@k (R@k)** đo tỷ lệ trang liên quan tìm được trong k hạng đầu, lấy trung bình trên các câu hỏi.
- **p50 và p95** là các mốc thời gian mà lần lượt 50% và 95% lượt xử lý hoàn tất trong khoảng đó hoặc nhanh hơn.

<a id="phat-trien"></a>

## Phát triển và kiểm thử

1. Đọc [máy chủ Python](../../src/qpaf/pdf_evidence_demo.py) ở `DemoLibrary.configuration()` và `replay()`. Các đường dẫn `/api/config`, `/api/replay` và `/api/search` lần lượt cung cấp cấu hình, thứ hạng lưu sẵn và kết quả tìm trực tiếp. [demo_uploads.py](../../src/qpaf/demo_uploads.py) xử lý tệp, OCR và BGE trên CPU.
2. Khi thêm chỉ số, lấy giá trị tổng hợp từ cùng lượt đo với thứ hạng đang phát lại. Giữ giá trị dạng số và chỉ định dạng khi hiển thị. Ba trang trả về cho từng câu không đủ để tính lại chỉ số ở hạng 10 hoặc 20. Dùng `null` và dấu “—” khi chưa đo.
3. [app.js](app.js) dùng `renderBgeMetrics` để ghép `config.bge_metrics` với MRR@10, R@10, p50 và p95 đã làm tròn từ báo cáo. Chi phí trên 1.000 câu bằng số mili giây trung bình mỗi câu nhân đơn giá GPU theo giây. `renderFusionMetrics` giữ riêng các số đã công bố cho lượt online và lịch sử. Đây là số liệu tổng hợp đã lưu, không tính lại khi đổi câu hỏi.
4. Khi thay lượt đo, cập nhật các giá trị trong hai hàm trên cùng với README và [kiểm thử trình duyệt](../../tests/browser/pdf_evidence_demo.cjs). Hàm `metricTable` định dạng các ô, còn `switchMode` điều khiển hiển thị. Kiểm tra tiêu đề, đơn vị và độ rộng bảng trong [index.html](index.html) và [style.css](style.css). Nếu đổi bộ dữ liệu phát lại, xem [mã tạo bản lưu](../../docs/reports/tasks/pdf-evidence-bge-demo-20261211/evidence/build-bge-replay.py) và kiểm tra nguồn trước khi cập nhật SHA-256.

Từ thư mục gốc, dùng một máy chủ thử riêng ở cổng 8879. Bộ thử giao diện cần tệp nhãn gốc `vidoseek.json`. Bộ thử upload cần OCR, BGE và một bộ tài liệu trống. Các lệnh dưới giả định có Edge trên Windows và Node.js. Chạy máy chủ ở cửa sổ PowerShell thứ nhất.

```powershell
.\demo\pdf-evidence-search\run.ps1 -Port 8879
```

Ở cửa sổ thứ hai, thay đường dẫn Python nếu dùng môi trường của checkout chính.

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
& .\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -p test_pdf_evidence_demo.py -v
npm install --prefix .cache/pdf-evidence-demo/browser-tests playwright-core
$env:PLAYWRIGHT_MODULE = (Resolve-Path .cache/pdf-evidence-demo/browser-tests/node_modules/playwright-core).Path
$env:DEMO_URL = 'http://127.0.0.1:8879/'
node tests/browser/pdf_evidence_demo.cjs
node tests/browser/pdf_evidence_uploads.cjs
```
