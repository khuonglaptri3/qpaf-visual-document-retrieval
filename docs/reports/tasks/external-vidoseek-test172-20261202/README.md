# Tổng hợp đối chứng ngoài trên ViDoSeek TEST-172

**Phạm vi ngày 02/12/2026.** HEAVEN và ViDoRAG là hai đối chứng cần chạy lại trên TEST-172. PREMIR và SCOUT dùng số liệu công bố để tham khảo. Đã chuẩn bị bộ chạy và bộ chấm chung cho 172 câu, 5.385 trang. Lượt cập nhật này đối chiếu artifact đã có. HEAVEN và ViDoRAG chưa có kết quả inference mới.

## Kết quả của nhóm trên TEST-172

| Cấu hình | Recall@1 | Recall@3 | nDCG@10 | Rerank trung bình | Rerank p50 / p95 | GPU L4 / 1.000 câu, ước tính |
|---|---:|---:|---:|---:|---:|---:|
| QPAF không rerank | 66,28% | 89,53% | 0,8255 | — | — | 0 USD ở tầng rerank |
| QPAF + BGE | 72,09% | 92,44% | 0,8634 | 154 ms | 146 / 274 ms | 0,032 USD |
| QPAF + Qwen4B, lượt L4 | 81,40% | 92,44% | 0,8966 | 2.135 ms | 2.032 / 3.464 ms | 0,440 USD |
| BGE → Qwen có chọn lọc, replay | 75,00% | 92,44% | 0,8715 | 646 ms | 172 / 3.156 ms | 0,133 USD |
| F9 lịch sử, replay | 81,98% | 92,44% | 0,8980 | — | — | — |

Trên cùng L4 và cùng top-20, BGE và Qwen đều tìm được trang đúng trong top-3 ở 159/172 câu. Qwen đưa trang đúng lên hạng 1 thêm 16 câu, dùng 13,9 lần thời gian chấm trung bình. Chi phí L4 được quy đổi theo mức 0,000206 USD/giây đã dùng trong bản tổng hợp. Các số L4 chỉ đo tầng reranking khi model đã nạp. [Số liệu và hash nguồn](evidence/summary-verification.json) · [Replay F9](evidence/f9-replay.json)

Đối chứng ColQwen2.5 mà nhóm đã chạy trên TEST-172 đạt **66,28% Recall@1**, **89,53% Recall@3**, **0,8250 nDCG@10**. So với hàng này, F9 tăng Recall@1 **15,70 điểm phần trăm**. F7 trong lượt lịch sử tăng Recall@1 từ **65,12%** của fusion tĩnh lên **80,23%** khi thêm Qwen. [Kết quả ColQwen2.5 R7](https://github.com/khuonglaptri3/qpaf-visual-document-retrieval/blob/develop/results/r7/RUN-QPAF-R7-TEST-001-20261028T034438Z-A01/metrics_table.json) · [Kết quả F7 và F9](https://github.com/khuonglaptri3/qpaf-visual-document-retrieval/blob/842176c/docs/feature_lab/F9_heldout_vidoseek.md)

## Kết quả công bố và trạng thái đối chứng

| Bài báo hoặc cấu hình | Recall@1 | Recall@3 | nDCG@10 | Thời gian hoặc tính toán công bố | Vai trò |
|---|---:|---:|---:|---|---|
| HEAVEN | 75,04% | 91,33% | — | 0,623 tỷ FLOPs/câu | Đối chứng cần chạy lại TEST-172. [Bảng kết quả](https://arxiv.org/html/2510.22215v2#S6) |
| ViDoRAG, baseline ColQwen2 | 75,40% | 89,70% | — | — | Mốc của bài gốc. Lượt chạy lại dự kiến lấy đầu ra hybrid của ViDoRAG. [Bảng 3](https://aclanthology.org/2025.emnlp-main.464.pdf#page=7) |
| PREMIR closed-source | 79,70% | 91,80% | — | — | Chỉ tham khảo. [Bảng 1](https://aclanthology.org/2025.emnlp-main.1324.pdf#page=4) |
| SCOUT | — | — | 0,8829 | 453 ms/câu, truy xuất online trên RTX 6000 | Chỉ tham khảo. [Bảng 15](https://arxiv.org/html/2610.20367v1) |

Trên cùng danh sách 1.142 câu, F9 báo **83,27% Recall@1 và 94,57% Recall@3**, cao hơn số công bố của HEAVEN. Hàng F9 gộp 970 dự đoán dev ngoài fold và 172 test, rồi xếp hạng trên hợp ứng viên. HEAVEN truy xuất toàn kho. Cần kết quả cùng giao thức trước khi kết luận F9 vượt HEAVEN. Tương tự, thời gian SCOUT gồm truy xuất online, còn số L4 của nhóm chỉ tính reranking. [Phạm vi so sánh F9](https://github.com/khuonglaptri3/qpaf-visual-document-retrieval/blob/842176c/docs/feature_lab/KET_LUAN.md#5-so-sánh-với-bài-báo-heaven)

## Chuẩn bị hai đối chứng trên TEST-172

Bộ xuất và bộ chấm chạy bằng Python stdlib cùng mã repo. Mỗi upstream dùng môi trường Python riêng. Chạy từ root QPAF và tạo thư mục đầu ra riêng cho từng lượt.

```powershell
$bundle = 'results/m2.8/RUN-QPAF-M2_8-EXPANSION-001-20261021T042029Z-A01/bundle'
$pages = 'results/m2.6/RUN-QPAF-M2_6-FULL-OCR-001-20261019T135838Z-A01/output/page_hashes.csv'
$run = Join-Path ([IO.Path]::GetTempPath()) ('external-test172-' + [guid]::NewGuid())
$cohort = Join-Path $run 'cohort.json'
python scripts/external_test172.py prepare --bundle $bundle --page-manifest $pages --out $cohort
foreach ($method in @('heaven', 'vidorag')) {
    python scripts/external_test172.py export-upstream --cohort $cohort --format $method --out "$run/$method-queries.json"
}
```

Qrels gốc chỉ dùng ở lệnh `score`. Kho PDF có 292 file tại `data/raw/vidoseek-e91a92b/pdfs/pdf` trong checkout gốc. Số trang trong manifest bắt đầu từ 1.

### HEAVEN

Dùng commit `3eea5ca61f492d3fa18594d455ee10024932f851`. Trên Linux, gắn cùng thư mục benchmark vào `/data/HEAVEN/benchmark`, `/mnt/HEAVEN/benchmark` và `/workspace/HEAVEN-main/benchmark`. Mã upstream dùng ba đường dẫn này ở các bước khác nhau. Đặt ảnh trang trong `benchmark/ViDoSeek/pages` và dùng `heaven-queries.json` làm `benchmark/ViDoSeek/test.json` từ lúc encode để cache query có đúng thứ tự. Dùng file `embeddings_mapping.json` do cùng index sinh ra. [Mã HEAVEN đã pin](https://github.com/juyeonnn/HEAVEN/tree/3eea5ca61f492d3fa18594d455ee10024932f851)

```bash
python indexing/encode/encoder.py --dataset ViDoSeek --encoder_type dse
python indexing/encode/encoder.py --dataset ViDoSeek --encoder_type colqwen25
python indexing/vs-page/DLA.py --dataset ViDoSeek --device 0
python indexing/vs-page/assemble.py --dataset ViDoSeek --encoder_type dse --reduction_factor 15
python /path/to/qpaf/scripts/run_external_vidoseek.py heaven \
  --repo /data/HEAVEN --cohort /path/to/run/cohort.json \
  --out /path/to/run/heaven-rankings.jsonl
```

Launcher xuất điểm mức trang ngay trước bước gộp document của CLI tác giả. Nó kiểm đúng commit, đủ 5.385 trang và thứ tự của 172 câu trong dữ liệu đã tokenize. Launcher chấm theo lô. Cần phép đo online riêng để báo p50/p95.

### ViDoRAG

Dùng commit `2c1ec39c5e3a04daa01f91545feaaa79512134bf`. Đặt `vidorag-queries.json` vào `data/ViDoSeek/rag_dataset.json`. Dùng `scripts/pdf2images.py`, OCR và `ingestion.py` của tác giả để dựng đủ `img/`, `colqwen_ingestion/`, `nv_ingestion/` và `bge_ingestion/`. HybridSearchEngine truy xuất bằng ColQwen2 và NV-Embed-v2, rồi đọc `bge_ingestion/` để dựng context OCR. [Mã ViDoRAG đã pin](https://github.com/Alibaba-NLP/ViDoRAG/tree/2c1ec39c5e3a04daa01f91545feaaa79512134bf)

```bash
python /path/to/qpaf/scripts/run_external_vidoseek.py vidorag \
  --repo /path/to/ViDoRAG --cohort /path/to/run/cohort.json \
  --out /path/to/run/vidorag-native.json
python /path/to/qpaf/scripts/external_test172.py normalize \
  --format vidorag-json --cohort /path/to/run/cohort.json \
  --input /path/to/run/vidorag-native.json --out /path/to/run/vidorag-rankings.jsonl
```

Khi chấm, ghi **thứ tự context của hybrid ViDoRAG** vì tác giả sắp lại trang theo PDF trước khi chuyển cho generator. Tái lập hàng ColQwen2 trong Bảng 3 của bài cần một lượt retriever ColQwen2 riêng với thứ tự relevance.

### Niêm phong và chấm

```powershell
$method = 'heaven'
$ranking = "$run/$method-rankings.jsonl"
python scripts/external_test172.py seal --cohort $cohort --rankings $ranking --method $method `
    --ranking-scope full_corpus --out "$run/$method-seal.json"
python scripts/external_test172.py score --cohort $cohort --rankings $ranking `
    --seal "$run/$method-seal.json" --qrels "$bundle/qrels_test_sealed.json" --out "$run/$method-result.json"
```

Dùng `vidorag` cho lượt hybrid ViDoRAG. Với timing từng câu, thêm `--device` và `--timing-scope online_retrieval` hoặc `rerank` ở bước niêm phong. Với số GPU-giây đo được, thêm `--gpu-seconds` và `--usd-per-gpu-second`. Ghi kết quả mới là post-hoc vì TEST-172 đã được nhóm đánh giá trước.

[Spec](superpowers/spec.md) · [Plan](superpowers/plan.md) · [Quy trình và xác minh](evidence/workflow.md) · [SHA-256](evidence/hashes.json)
