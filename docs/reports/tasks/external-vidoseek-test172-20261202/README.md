# Đối chứng ngoài trên ViDoSeek TEST-172

**02/12/2026.** Đã chuẩn bị cohort 172 query, danh mục 5.385 trang, đầu ra native không nhãn và bộ chấm chung. Replay lịch sử F9 khớp **81,98% Recall@1**, **92,44% Recall@3** và **0,897996 nDCG@10**. PREMIR có đủ **172/172 ID và văn bản câu hỏi trùng TEST-172** trong dữ liệu tác giả. [Kết quả replay](evidence/f9-replay.json) · [Kiểm chứng và hash](evidence/replay-verification.json)

| Phương pháp | Bước đã làm | Điều kiện của lượt chạy model |
|---|---|---|
| HEAVEN | Xuất `test.json` không nhãn và chuẩn bị launcher gọi hai tầng chính thức rồi xuất điểm mức trang | Dựng index ViDoSeek và VS-pages của HEAVEN, chạy preprocessing và inference trên máy Linux có GPU |
| ViDoRAG | Xuất `rag_dataset.json` không nhãn và chuẩn bị launcher hybrid retrieval giữ đúng thứ tự context từ mã tác giả | Dựng ảnh và hai index text/visual trên toàn bộ corpus |
| PREMIR | Khóa cohort trùng dữ liệu công khai, xuất query-only và hỗ trợ CSV Q-cluster gốc | Nạp PreQ embedding/index do tác giả cung cấp. Bản closed-source cần API token cho query embedding và GPT-4o clustering. Token OpenAI hiện chưa có trong môi trường |
| SCOUT | Kiểm tra preprint, nguồn phát hành và GPU của Modal | Chưa tìm thấy mã chạy, snapshot bản tóm tắt hoặc index của tác giả. Preprint ghi RTX 6000 mà chưa nêu biến thể. Modal liệt kê RTX PRO 6000. Chưa mở job GPU |

Số đo của F9 đang là replay trên candidate pool, do đó khi chạy hệ thống ngoài từ toàn kho, ghi `full_corpus` cho lượt ngoài và giữ `provided_candidate_pool` cho F9 lịch sử. Dùng cùng bộ metrics và ghi rõ phạm vi khi đọc bảng. Để so thời gian, đo F9 và phương pháp ngoài trên cùng GPU và cùng đường thực thi phục vụ truy xuất. Kết quả của lượt mới vẫn là post-hoc vì TEST-172 đã được nhóm đánh giá trước.

## Chuẩn bị Python và cohort

Bộ xuất và bộ chấm chạy bằng Python stdlib cùng mã repo. Model runner dùng môi trường Python riêng của từng upstream. Chạy từ root QPAF. Tạo thư mục đầu ra mới cho mỗi lượt.

```powershell
$bundle = 'results/m2.8/RUN-QPAF-M2_8-EXPANSION-001-20261021T042029Z-A01/bundle'
$pages = 'results/m2.6/RUN-QPAF-M2_6-FULL-OCR-001-20261019T135838Z-A01/output/page_hashes.csv'
$run = Join-Path ([IO.Path]::GetTempPath()) ('external-test172-' + [guid]::NewGuid())
$cohort = Join-Path $run 'cohort.json'
python scripts/external_test172.py prepare --bundle $bundle --page-manifest $pages --out $cohort
foreach ($method in @('heaven', 'vidorag', 'premir')) {
    python scripts/external_test172.py export-upstream --cohort $cohort --format $method --out "$run/$method-queries.json"
}
```

Các file native giữ trường cần cho parser, với câu trả lời và nhãn trống. Qrels gốc chỉ dùng ở lệnh `score`. Kho PDF cũ có đủ 292 file tại `data/raw/vidoseek-e91a92b/pdfs/pdf` trong checkout gốc. Manifest trang dùng số trang từ 1.

## HEAVEN

Clone [HEAVEN](https://github.com/juyeonnn/HEAVEN/tree/3eea5ca61f492d3fa18594d455ee10024932f851), checkout commit trong link. Trên Linux, mã tác giả dùng gốc `/data/HEAVEN`. Dựng ảnh trang, embedding DSE và ColQwen2.5 rồi dựng VS-pages bằng `indexing/encode/encoder.py`, `indexing/vs-page/DLA.py` và `indexing/vs-page/assemble.py` với folder `ViDoSeek`. Dùng `heaven-queries.json` làm `/data/HEAVEN/benchmark/ViDoSeek/test.json` ngay từ bước encode để cache query có đúng thứ tự. Dùng file `embeddings_mapping.json` của index cùng nguồn để ánh xạ từng cột thành một trang.

```bash
python /path/to/qpaf/scripts/run_external_vidoseek.py heaven \
  --repo /data/HEAVEN --cohort /path/to/run/cohort.json \
  --out /path/to/run/heaven-rankings.jsonl
```

Launcher giữ mức trang bằng cách xuất ma trận điểm sau hai tầng upstream và trước bước gộp document trong CLI gốc. Nó kiểm đúng commit, đủ 5.385 trang, quy ước thứ tự cột và test query không nhãn. Dùng tham số mặc định của API chính thức và ghi cấu hình trong log của lượt chạy. Launcher chạy theo lô, nên cần đo riêng nếu muốn công bố p50/p95 online.

## ViDoRAG

Clone [ViDoRAG](https://github.com/Alibaba-NLP/ViDoRAG/tree/2c1ec39c5e3a04daa01f91545feaaa79512134bf), checkout commit trong link. Đặt `vidorag-queries.json` vào `data/ViDoSeek/rag_dataset.json`. Theo tài liệu tác giả, dựng ảnh và các node index từ toàn bộ PDF bằng `scripts/pdf2images.py`, OCR và `ingestion.py`. Launcher dùng `HybridSearchEngine` với ColQwen2 và NV-Embed-v2, có thêm một query warm-up trước khi đo.

```bash
python /path/to/qpaf/scripts/run_external_vidoseek.py vidorag \
  --repo /path/to/ViDoRAG --cohort /path/to/run/cohort.json \
  --out /path/to/run/vidorag-native.json
python /path/to/qpaf/scripts/external_test172.py normalize \
  --format vidorag-json --cohort /path/to/run/cohort.json \
  --input /path/to/run/vidorag-native.json --out /path/to/run/vidorag-rankings.jsonl
```

ViDoRAG sắp trang theo PDF khi chuẩn bị context cho generator. Khi chấm output này, ghi **thứ tự context của ViDoRAG** và giữ nguyên thứ tự. Nếu cần tái lập hàng ColQwen2 trong Bảng 3 của bài, chạy retriever ColQwen2 riêng và xuất thứ tự relevance theo từng query.

## PREMIR

Clone [PREMIR](https://github.com/yejinc00/PREMIR/tree/6df9841dfdd2f3d87474948911126adbf8e2b298), checkout commit trong link. Dùng `premir-queries.json` thay file `data/vidoseek/test_vidoseek.json` trong bản chạy riêng. CSV Q-cluster tham chiếu query theo văn bản, 172 câu này đều có văn bản duy nhất. Tải PreQ và index từ link chính thức trong README upstream. Chạy từ `src` bằng môi trường và token của nhóm.

```bash
mkdir -p ../result/vidoseek
python retrieval.py --dataset_type vidoseek --preq_type VQTQMQ_50
python /path/to/qpaf/scripts/run_external_vidoseek.py premir \
  --repo /path/to/PREMIR --cohort /path/to/run/cohort.json \
  --input ../result/vidoseek/vidoseek_VQTQMQ_50_False_None_retrieval_result.csv \
  --out /path/to/run/premir-native.csv
python /path/to/qpaf/scripts/external_test172.py normalize \
  --format premir-csv --cohort /path/to/run/cohort.json \
  --input /path/to/run/premir-native.csv \
  --out /path/to/run/premir-rankings.jsonl
```

Bộ chuyển đổi hiểu tên trang upstream `document_id_pageNumber.txt` với số trang từ 1. Dùng `--page-map` trỏ tới JSON ánh xạ **tên native → ID chuẩn** nếu bản xuất dùng quy ước tên khác. Bộ chấm giữ thứ tự ranking và phát hiện query, trang thiếu ánh xạ hoặc trùng.

## Niêm phong và chấm

```powershell
$method = 'heaven'
$ranking = "$run/$method-rankings.jsonl"
python scripts/external_test172.py seal --cohort $cohort --rankings $ranking --method $method `
    --ranking-scope full_corpus --out "$run/$method-seal.json"
python scripts/external_test172.py score --cohort $cohort --rankings $ranking `
    --seal "$run/$method-seal.json" --qrels "$bundle/qrels_test_sealed.json" --out "$run/$method-result.json"
```

Đầu vào chung là một dòng JSON cho mỗi query, ví dụ `{"query_id":"...","page_ids":["..."],"latency_ms":120.5}`. Với timing từng câu, dùng `--device` và `--timing-scope online_retrieval` hoặc `rerank`; bắt buộc timing đủ cả 172 câu. Với GPU-giây đo được, thêm `--gpu-seconds` và `--usd-per-gpu-second` để quy đổi chi phí. Đối chiếu hóa đơn riêng khi có lượt máy thật. SCOUT cũng có thể dùng định dạng này nếu có prediction hoặc mã tác giả. [Preprint SCOUT](https://arxiv.org/abs/2610.20367) · [GPU Modal](https://modal.com/docs/guide/gpu)

?? ch?y 12 ki?m th? m?i v? 21 ki?m th? li?n quan, v?i 1 skip c?a R7 do thi?u payload M4.2. L??t to?n b? test d?ng ? timeout 100 gi?y. Launcher upstream ?? qua ki?m th? CPU v? ??c m? ngu?n pin. Ch?a c? smoke inference v?i index th?t.

[Spec](superpowers/spec.md) · [Plan](superpowers/plan.md) · [Quy trình và xác minh](evidence/workflow.md) · [SHA-256](evidence/hashes.json)
