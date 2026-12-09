# Đặc tả thực nghiệm: Đối chứng đa seed và đa công thức giữa QPAF, QARF và trained static (tắt Qwen)

**Ngày lập:** 2026-12-09  
**Nhánh làm việc:** `research/qpaf-qarf-multiseed-20261209` (tách từ `research/qpaf-controlled-ablation-20261209` @ `2295b34`)  
**Thư mục nhiệm vụ:** `docs/reports/tasks/qpaf-qarf-multiseed-20261209/`  
**Phạm vi:** Mục 3 trong checklist bảo vệ — kiểm tra lợi thế điều kiện theo trang của `QPAF` trước `QARF` và giá trị thực dụng trước `trained static` qua **3 seed (`20260820`, `20260821`, `20260822`)** và **2 công thức huấn luyện (`v1` và `SA`)**, tắt hoàn toàn `Qwen3-Reranker-4B`. Không chỉnh sửa bất kỳ tệp nào trong thư mục Giai đoạn 1 (`docs/reports/tasks/qpaf-controlled-ablation-20261209/`).

---

## 1. Câu hỏi nghiên cứu và bảng đối chứng 5 hàng

Giai đoạn 1 đã định lượng phần đóng góp của QPAF khi giữ nguyên `Qwen3-Reranker-4B`. Mục 3 trả lời câu hỏi nền tảng còn lại khi **tắt hoàn toàn Qwen** (chỉ xét tầng 1 hợp ba kênh `BM25`, `BGE-M3`, `ColQwen2.5`):

1. **Lợi ích điều kiện theo từng trang (`QPAF − QARF`):** Lợi thế của trọng số theo từng trang (`QPAF`, granularity=`page`) so với trọng số chỉ phụ thuộc câu hỏi (`QARF`, granularity=`query`) có lặp lại ổn định qua cả **3 seed** và cả **hai công thức huấn luyện** (`v1` không anchor vs `SA` score-aligned có static anchor) trên dữ liệu tiếng Anh độc lập chưa từng dùng để chọn cấu hình hay không?
2. **Giá trị thực dụng của gate (`QPAF − static`):** Sau khi tinh chỉnh công bằng trên tập huấn luyện sạch tách theo tài liệu, gate QPAF có vượt qua mốc thực dụng `trained static` (lưới simplex 66 điểm) trên tập xác nhận ngoài miền hay không?

**Bảng 5 hàng cố định (tắt Qwen trên toàn bộ 5 hàng):**
1. `trained static` — trọng số tĩnh fit lưới 66 điểm trên `train_clean` (đồng thời là anchor cho cặp `SA`).
2. `QARF-v1` — `FusionGate(granularity="query", kind="linear")`, công thức M2.4/M5.3/M5.4.
3. `QPAF-v1` — `FusionGate(granularity="page", kind="linear")`, công thức M2.4/M5.3/M5.4.
4. `QARF-SA` — `LabGate(granularity="query", linear)` có static anchor, công thức A005-R1/F9.
5. `QPAF-SA` — `LabGate(granularity="page", linear)` có static anchor, công thức A005-R1/F9.

---

## 2. Dữ liệu, ranh giới 4 corpus, lọc trường hợp lệ và quy tắc rà trùng

### 2.1. Tập huấn luyện và chọn cấu hình sạch (ViDoSeek `clean`)

Tái sử dụng đúng split tách sạch theo tài liệu và họ câu hỏi của Giai đoạn 1 (`vidoseek-clean-split-manifest.json`, seed `20261209`, 0 giao `doc_id`, 0 giao tiền tố `uid`) trên tệp `raw_scores.parquet` của M2.8 `EXPANSION-001` đã xác minh SHA-256 (`56d0c82efda9264c117611ddd7135fe2384b68a3ec60fbdfd80fb964c386622b`):
- **`train_clean` (`743` câu, `189` PDF):** tập huấn luyện duy nhất cho cả 5 hàng (`trained static`, `QARF-v1`, `QPAF-v1`, `QARF-SA`, `QPAF-SA`).
- **`val_clean` (`171` câu, `43` PDF):** tập xác thực duy nhất dùng để (i) chọn `best.pt` theo epoch cho cặp `v1` và (ii) chọn cấu hình tốt nhất trong lưới 6 cấu hình cho từng gate (`v1` và `SA`).

### 2.2. Tập chẩn đoán (tận dụng 100% cache tầng 1 Giai đoạn 1 trên CPU — `$0` GPU)

Hai bộ dữ liệu đã mở nhãn ở Giai đoạn 1 được dùng **chỉ để chẩn đoán** (tuyệt đối không dùng làm bằng chứng xác nhận độc lập và không dùng để chọn siêu tham số):
- **Trong miền tách sạch:** `ViDoSeek test_clean` (`228` câu, `58` PDF, `58` cụm tài liệu).
- **Ngoài miền Giai đoạn 1:** 3 miền ViDoRe V3 (`hr`: `318` câu / `14` PDF / `6` cụm; `pharmaceuticals`: `364` câu / `52` PDF / `23` cụm; `industrial`: `283` câu / `27` PDF / `7` cụm; tổng `965` câu / `93` PDF / `36` cụm), đọc trực tiếp `candidates` (`page_ids`, `raw_scores`, `queries`, `page_to_doc`) từ `/jev/controlled-ablation-20261209/<slug>/stage1_cache.json.gz` trên Modal Volume `jev-khuong`.

### 2.3. Tập xác nhận ngoài miền hoàn toàn chưa chạm (4 tập tiếng Anh pin SHA-1)

Để giữ ngôn ngữ nhất quán với Giai đoạn 1 (bảo vệ tính diễn giải của kênh BM25 chung) đồng thời vượt qua giới hạn `6` PDF của riêng `Finance EN`, tập xác nhận gồm **1 tập ViDoRe V3 tiếng Anh + 3 tập ViDoRe V2 tiếng Anh** chưa từng chạm nhãn trong dự án (không ghép thêm `esg_reports_human_labeled_v2` vì trùng corpus `1.538` trang với `esg_reports_eng_v2`):

| Nhóm | Định danh Hugging Face | Revision SHA-1 pin (40 ký tự) | Tài liệu dự kiến | Trang corpus | Câu dự kiến | Nguồn văn bản tầng 1 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| V3 EN | `vidore/vidore_v3_finance_en` | `7f432c176d82e27546501ad8064a713ac3071809` | 6 PDF | 2.942 | ~309 EN *(lọc `language`)* | Cột `markdown` gốc của V3 |
| V2 EN | `vidore/biomedical_lectures_eng_v2` | `e82eb2f3e9f701688e6f3ba41fffad68c5b3b5fa` | 27 | 1.016 | 160 | OCR Tesseract 5.3.0 M2.3 (CPU) |
| V2 EN | `vidore/esg_reports_eng_v2` | `9c88db1f8b7b5e7a629ed3cbaf1056ee170db9bb` | 30 | 1.538 | 57 *(kiểm lọc EN)* | OCR Tesseract 5.3.0 M2.3 (CPU) |
| V2 EN | `vidore/economics_reports_eng_v2` | `d4fba7cf3d620c42810d961435afcfaaa0678e8d` | 5 | 452 | 58 | OCR Tesseract 5.3.0 M2.3 (CPU) |
| **Tổng** | **4 tập tiếng Anh xác nhận** | — | **68** | **5.948** | **~584** | **V3 markdown + V2 Tesseract** |

### 2.4. Ranh giới giữa 4 corpus và danh sách trường cho phép (Allow-List chống rò rỉ)

1. **Cách ly tuyệt đối 4 corpus khi truy xuất:** Mỗi câu hỏi thuộc tập $d \in \{\text{finance\_en}, \text{biomedical}, \text{esg}, \text{economics}\}$ **chỉ truy xuất duy nhất trong kho trang của tập $d$ gốc**. Tuyệt đối không trộn 4 kho thành một chỉ mục chung.
2. **Gộp `Confirmation Pooled` sau khi chấm với tiền tố dataset:** `Confirmation Pooled` chỉ gộp bảng kết quả từng câu **sau khi** mỗi tập đã được truy xuất, xếp hạng và chấm riêng; mọi khóa định danh khi gộp đều gắn tiền tố tập `<slug>::<query_id>`, `<slug>::<corpus_id>`, `<slug>::<doc_id>` để bảo đảm không bao giờ đụng khóa giữa các tập.
3. **Danh sách trường được phép đọc (Strict Schema Allow-List — kiểm chứng bằng unit test và kiểm soát runtime):**
   - **Manifest câu hỏi (`confirmation-queries-manifest.json`):** chỉ cho phép đúng 3 trường `query_id` (ánh xạ từ `query_id` ở V3 hoặc `query-id` ở V2), `query` (chuỗi câu hỏi thô) và `language` (khi tồn tại trong schema, chỉ dùng để lọc câu tiếng Anh `language.lower() in {"english", "en"}`).
   - **Các trường bắt buộc loại bỏ trước khi đi vào bất kỳ worker nào:**
     - ViDoRe V2 `queries`: loại hoàn toàn `gpt-4o-reasoning` và mọi trường ngoài `{query-id, query, language}`.
     - ViDoRe V2 `docs`: **không tải và không truyền** vào worker OCR hoặc Stage-1 (loại hoàn toàn `summary`).
     - ViDoRe V3 `queries`: loại hoàn toàn `raw_answers`, `answer`, `query_types`, `query_format`, `content_type`, `query_generator` và mọi trường ngoài `{query_id, query, language}`.
     - Corpus truyền vào worker: chỉ giữ `{corpus_id, image, doc_id, markdown}` (V3) hoặc `{corpus-id, image, doc-id}` (V2).
     - `qrels` của cả 4 tập: **tuyệt đối không đọc trước bước `open` sau niêm phong**. Khi `open` đọc đúng một lần, chỉ trích xuất đúng bộ ba `{query_id, corpus_id, score}` (loại hoàn toàn `is-answerable`, `answer` ở V2 và `content_type`, `bounding_boxes` ở V3).

### 2.5. Rà trùng trước Stage-1, phạm vi đối chiếu và quy tắc loại trùng / xử lý `qrels`

Trước khi chạy bất kỳ job OCR/Stage-1 nào, script tiền kiểm không nhãn `audit_confirmation.py` đọc **đúng các cột thuộc danh sách allow-list không nhãn** của 4 tập xác nhận (`queries`: `{query_id/query-id, query, language}`; `corpus`: `{corpus_id/corpus-id, doc_id/doc-id, image}` — **tuyệt đối không đọc `qrels`, `gpt-4o-reasoning`, `raw_answers`, `answer`, `summary`**) và đối chiếu theo phạm vi tường minh sau:

1. **Nguồn dữ liệu cũ và phạm vi từng lớp kiểm tra (ghi đầy đủ vào `evidence/confirmation-overlap-audit.json`):**
   - *So khớp giữa 4 tập xác nhận với nhau (`finance_en`, `biomedical`, `esg`, `economics`):* kiểm đầy đủ cả 3 lớp: (i) `doc_id` / tên tệp / thân PDF chuẩn hóa; (ii) **SHA-256 byte ảnh trang gốc** (`image.bytes`, tính trực tiếp qua cột `image` thuộc allow-list của 4 corpus); (iii) câu hỏi chuẩn hóa (`re.sub(r"\W+", " ", q.lower()).strip()`) và token Jaccard `>= 0,85` (câu `>= 4` token).
   - *Đối chiếu với `ViDoSeek` (290 PDF / 1.142 câu):* kiểm `doc_id` và toàn bộ 1.142 câu từ `data/raw/vidoseek-e91a92b/vidoseek.json` + `vidoseek-clean-split-manifest.json`; đối chiếu `image_sha256` với manifest ảnh có sẵn `results/m2.6/RUN-QPAF-M2_6-FULL-OCR-001-20261019T135838Z-A01/output/page_hashes.csv` (5.385 trang; ghi rõ đây là so khớp byte ảnh trực tiếp còn khác biệt định dạng render giữa PDFium 300 DPI và HF PNG được kiểm phủ bởi lớp `doc_id`/tên tệp).
   - *Đối chiếu với Phase-1 `ViDoRe V3` (`hr`, `pharmaceuticals`, `industrial`: 93 PDF / 965 câu EN):* kiểm `doc_id` và 965 câu từ cache Giai đoạn 1 cục bộ (`.cache/controlled-ablation-20261209/vidore_run/<slug>/page_to_doc.json` và `dataset_pack.json`, kèm `vidore-stage1-summary.json`); ghi rõ `image_sha256_checked: false` nếu chưa có manifest hash ảnh V3 Giai đoạn 1 cục bộ (hoặc `true` nếu bổ sung manifest hash ảnh V3).
   - *Đối chiếu với Live `ViDoRe V3 computer_science` (2 sách / 215 câu EN):* kiểm `doc_id` và 215 câu EN từ HF `vidore/vidore_v3_computer_science` (pin revision `d5cc75883d92e294f0c0fc2662551c9708a06ebc`, chỉ đọc `documents_metadata` + `queries` allow-list) hoặc tệp cục bộ `external-queries.json` nếu có; ghi rõ phạm vi đã kiểm trong `audit_scope`.
   - *Đối chiếu với `ViMDoc` (nếu có manifest `doc_id` cục bộ trong repo):* kiểm `doc_id` và ghi rõ trạng thái `available: true/false` trong `audit_scope`.
2. **Quy tắc loại trùng tất định trước khi khóa manifest (khi phát hiện va chạm):**
   - *Va chạm giữa 1 tập xác nhận và bất kỳ tập đã dùng trước đó:* **loại tài liệu/trang (hoặc câu hỏi) đó khỏi tập xác nhận** (không bao giờ sửa tập lịch sử).
   - *Va chạm giữa 2 tập xác nhận với nhau (ví dụ `finance_en` và `economics` cùng chứa 1 báo cáo, hoặc 2 tập V2 trùng ảnh trang/câu hỏi):* **loại tài liệu/trang (hoặc câu hỏi) đó khỏi CẢ HAI tập xác nhận** để bảo toàn tuyệt đối ranh giới độc lập giữa V3 và V2 cũng như giữa các tập con V2 (không phải chọn giữ bản nào một cách tùy ý và không tạo liên thông cụm xuyên tập).
   - Ghi toàn bộ kết quả phát hiện, `audit_scope` thực tế, danh sách `excluded_doc_ids` và danh sách `excluded_query_ids` vào `evidence/confirmation-overlap-audit.json`, sau đó khóa vĩnh viễn danh sách câu hợp lệ (`evidence/confirmation-queries-manifest.json`, quy mô cố định $N_d$ cho từng tập) **trước khi chạy Stage-1**.
3. **Quy tắc xử lý `qrels` trỏ tới trang đã loại vì trùng (khóa trước để không đổi mẫu hoặc âm thầm thu nhỏ mẫu số sau mở nhãn):**
   - **Không bao giờ tự động xóa câu hỏi khỏi mẫu số $N_d$ đã niêm phong và không bao giờ cắt trang dương đã bị loại khỏi `IDCG` của câu hỏi đó.**
   - Cụ thể tại bước `open`:
     - Mọi câu $q$ trong danh sách đã khóa ($N_d$) đều được chấm bằng toàn bộ các bản ghi dương (`score > 0`) nguyên gốc trong `qrels` của tập $d$ để tính `IDCG` (nếu một trang dương nằm trong `excluded_doc_ids`, trang đó không xuất hiện trong kết quả truy xuất nên đóng góp `0` DCG trong khi vẫn nằm trong `IDCG` — tuyệt đối bảo thủ, không bao giờ thổi phồng nDCG).
     - Ghi tường minh vào `evidence/confirmation-results.json`: (i) tổng số câu đã khóa $N_d$, (ii) số lượng và danh sách ID câu bị ảnh hưởng bởi việc loại trang trùng (`queries_affected_by_doc_exclusion`), và (iii) số lượng và danh sách ID câu không có trang dương `score > 0` trong `qrels` gốc (`queries_without_positive`, phòng trường hợp V2 có câu unanswerable).
     - Nếu `queries_without_positive > 0` hoặc `queries_affected_by_doc_exclusion > 0`, **mẫu số chính vẫn giữ nguyên 100% tập $N_d$ đã niêm phong** (câu không có trang dương nhận `0,0` ở cả 5 mô hình nên chênh lệch ghép cặp bằng `0,0`, không làm biến mất câu âm thầm), đồng thời bổ sung một bảng độ nhạy được gắn nhãn rõ ràng chỉ tính trên tập con `answerable_unaffected_queries` (`relevant_total > 0` và không chạm trang bị loại) kèm số lượng chính xác.

---

## 3. Tầng OCR (V2), trích xuất Stage-1 (L4) và cấu hình 3 kênh

### 3.1. OCR đóng băng M2.3 cho 3 tập ViDoRe V2 (Modal CPU — `$0` GPU)

- Dùng đúng động cơ OCR đã đóng băng tại `configs/m2.3/ocr_policy_frozen.toml`: **Tesseract 5.3.0** (`language="eng"`, `oem=3`, `psm=3`, `omp_threads=1`, `page_ocr_timeout_seconds=15`, không tiền xử lý biến dạng ảnh).
- Thực thi song song trên **Modal CPU** (`modal_v2_ocr.py`, `$0,00` GPU) cho toàn bộ `3.006` ảnh trang V2; trang không nhận diện được chữ (`NO_TEXT_DETECTED`) lưu chuỗi rỗng `""` và **vẫn giữ nguyên trang ảnh trong corpus** để kênh hình ảnh `ColQwen2.5` hoạt động bình thường.
- Văn bản OCR lưu bền vững trên Modal Volume `jev-khuong` tại `/jev/qpaf-qarf-multiseed-20261209/<slug>/ocr_texts.json.gz` (tuyệt đối không commit văn bản OCR vào git; chỉ commit `evidence/v2-ocr-summary.json` chứa số trang, tỷ lệ trang có chữ, số lỗi/timeout và SHA-256).

### 3.2. Trích xuất Stage-1 không nhãn (Modal L4 — không Qwen)

Dùng đúng 3 kênh truy xuất đã pin từ Giai đoạn 1 (`modal_stage1_extract.py`, hoàn toàn không nhãn, `timeout=1800`, `retries=0`):
- **Lexical (`BM25`):** `k1=1,5`, `b=0,75`, tách token `\w+` lowercase trên `markdown` gốc (V3 `finance_en`) hoặc văn bản Tesseract M2.3 (V2 EN).
- **Dense (`BGE-M3`):** `BAAI/bge-m3` @ `5617a9f61b028005a4858fdac845db406aefb181`, fp16, `max_seq_length=8192`, chuẩn hóa L2.
- **Visual (`ColQwen2.5`):** `vidore/colqwen2.5-v0.2` @ `dcbe8d9cede518bce830488364ba0e40c873645b` trên `vidore/colqwen2.5-base` @ `92908120384b7a2110c5beda3ab29cbdb2c08e49`, bf16, `max_pixels=200704`, `min_pixels=3136`, `query_prefix="Query: "`, thumbnail `(1024, 1024)` (hỗ trợ `visual_shards=2` nếu cần cho `finance_en` 2.942 trang).
- **Tập ứng viên chung cho cả 5 hàng:** hợp `top-200` của từng kênh (tối đa `600` trang/câu, sắp thứ tự tăng dần chuỗi UTF-8 `corpus_id`), chuẩn hóa min-max theo từng câu và từng kênh về `[0, 1]` (kênh hằng số ánh xạ về `0,0`). Lưu bền vững `/jev/qpaf-qarf-multiseed-20261209/<slug>/stage1_cache.json.gz` (gồm `page_to_doc`, `queries`, `candidates` `{page_ids, raw_scores}`).
- **Tắt hoàn toàn Qwen3-Reranker-4B và tắt router.**

---

## 4. Giao thức huấn luyện và tinh chỉnh 5 hàng × 3 seed trên CPU

Toàn bộ bước huấn luyện, chọn cấu hình và chấm điểm 5 hàng trên cả tập chẩn đoán lẫn tập xác nhận chạy hoàn toàn trên **Modal CPU (`$0,00` GPU)** thông qua `modal_train_eval_cpu.py`:

### 4.1. Cố định 3 seed và kiến trúc từng cặp

- **Ba seed đăng ký trước (giống G3/M5.9 và A005-R1):** `SEEDS = (20260820, 20260821, 20260822)`.
- **Đầu vào đặc trưng chung:** đúng 13 đặc trưng `qpaf13_v1` (`src/qpaf/m12/features.py`, `query_length_cap=64`) trên đúng cùng tập ứng viên và cùng `train_clean` (`743` câu) / `val_clean` (`171` câu).
- **Hàng 1 — `trained static`:** `fit_anchor` trên lưới simplex `66` điểm bước `0,1` tối đa hóa `nDCG@10` trên `train_clean` (hòa lấy điểm lưới trước). Trọng số fit được khóa làm anchor cố định cho cả `QARF-SA` và `QPAF-SA`.
- **Cặp `v1` (`QARF-v1` vs `QPAF-v1`):** `FusionGate(granularity="query"|"page", kind="linear", temperature=1,0)` (`src/qpaf/m12/model.py`), `pairwise_logistic_loss` (`query_mean`), Adam, `batch_size=16`, `epochs=20`, `max_grad_norm=5,0`. Với mỗi lượt chạy `(gate, lr, wd, seed)`, chọn checkpoint `best.pt` đạt `nDCG@10` cao nhất trên `val_clean` (hòa giữ epoch sớm hơn).
- **Cặp `SA` (`QARF-SA` vs `QPAF-SA`):** `LabGate(anchor=trained_static, granularity="query"|"page", hidden=0, epsilon=1e-6)` (`src/qpaf/lab/model.py`), `listwise_loss` với `log_tau` học được (kẹp `LOG_TAU_BOUNDS`), Adam với lịch cosine LR từ `lr`, `batch_size=16`, `epochs=40`, trung bình đều trọng số của 21 epoch cuối (`20..40`, không chọn epoch).

### 4.2. Lưới tinh chỉnh 6 cấu hình khớp cặp và hai nhánh đối chứng song song

Trong **mỗi cặp (`v1` và `SA`)**, cả `QARF` và `QPAF` được quét đúng **cùng lưới 6 cấu hình × 3 seed = 18 lượt train mỗi gate (tổng 72 lượt train CPU)**:
$$\text{lr} \in \{0{,}005;\; 0{,}01;\; 0{,}02\} \;\times\; \text{weight\_decay} \in \{0{,}0;\; 10^{-4}\}$$

Hai nhánh đối chứng được khóa vào `evidence/frozen-policy.json` **trước khi mở nhãn tập xác nhận**:
1. **Nhánh `Tuned` (chính — so sánh sau tinh chỉnh công bằng):** Mỗi gate trong 4 gate (`QARF-v1`, `QPAF-v1`, `QARF-SA`, `QPAF-SA`) tự chọn đúng 1 cấu hình `(lr, wd)` đạt **trung bình `nDCG@10` trên `val_clean` qua 3 seed** cao nhất. Quy tắc phá hòa tất định: nếu hai cấu hình lệch nhau `<= 1e-12`, ưu tiên recipe gốc `(0,01; 0,0)` trước, tiếp đến `lr` nhỏ hơn, sau đó `weight_decay` nhỏ hơn. Trả lời: *QPAF còn hơn QARF khi cả hai được tối ưu với cùng ngân sách hay không?*
2. **Nhánh `Shared-recipe` (đối chứng cơ chế — cùng recipe gốc):** Cố định `(lr=0,01; weight_decay=0,0)` (vốn nằm sẵn trong lưới 6 điểm, đúng recipe chuẩn M5.3 cho `v1` và A005-R1 cho `SA`) cho cả `QARF` và `QPAF` trong mỗi cặp. Trả lời: *tác động thuần của việc đổi cấp điều kiện khi mọi siêu tham số huấn luyện giống hệt nhau.*
   - **Ghi rõ quy tắc chọn checkpoint ở nhánh `Shared-recipe v1`:** cả `QARF-v1` và `QPAF-v1` áp dụng đúng cùng quy tắc chọn `best.pt` trên `val_clean` theo `nDCG@10` (hòa giữ epoch sớm hơn), nên **epoch được chọn $e^*$ có thể khác nhau giữa `QARF-v1` và `QPAF-v1` trên cùng một seed** (khớp nguyên bản giao thức M2.4/M5.3/M5.4). Toàn bộ bảng epoch được chọn từng seed được ghi lại trong `evidence/training-grid-summary.json`.

---

## 5. Cách tính qua 3 seed, Bootstrap theo cụm, Độ nhạy Macro-4 và Quy tắc kết luận

### 5.1. Khóa cách tính kết quả qua 3 seed (phân tách rõ metric-averaged vs score-averaged ensemble)

- **Chỉ số chính:** **`nDCG@10`** (gain tuyến tính theo `score` nguyên dương của ViDoRe V2/V3 với ideal DCG tính trên toàn bộ `qrels` dương gốc, `graded=True`; nhị phân `0/1` trên `ViDoSeek test_clean`), xếp hạng giảm dần theo điểm dự đoán và phá hòa tất định tăng dần theo chuỗi UTF-8 `page_id` (`corpus_id`). Báo kèm chỉ số phụ `Hit@1`, `Hit@3`, `Recall@1`, `Recall@20`.
- **Phương pháp tổng hợp chính qua 3 seed (per-seed metric averaging — khớp G3/M5.7/M5.9):**
  1. Với mỗi câu $q$, mỗi mô hình $m$ và từng seed $s \in \{20260820, 20260821, 20260822\}$, tính riêng điểm xếp hạng và `nDCG@10` $\text{ndcg}(q, m, s)$ (riêng `trained static` bất biến theo seed: $\text{ndcg}(q, \text{static}, s) \equiv \text{ndcg}(q, \text{static})$).
  2. Với mỗi phép so ghép cặp $A - B$, tính **chênh lệch từng seed** $\Delta_{A-B,s}(q) = \text{ndcg}(q, A, s) - \text{ndcg}(q, B, s)$ và **chênh lệch trung bình qua 3 seed của từng câu**:
     $$\bar{\Delta}_{A-B}(q) = \frac{1}{3}\sum_{s \in \{20260820, 20260821, 20260822\}} \Delta_{A-B,s}(q)$$
  3. **Bootstrap CI95 chính** chạy trên chuỗi chênh lệch trung bình theo từng câu $\bar{\Delta}_{A-B}(q)$ (đồng thời chạy riêng bootstrap CI95 cho từng seed $\Delta_{A-B,s}(q)$ để báo cáo đầy đủ cả 3 seed ở lượt xác nhận).
  4. **Thắng / Hòa / Thua (`W/T/L`):** tính trực tiếp trên chênh lệch trung bình $\bar{\Delta}_{A-B}(q)$ với ngưỡng hòa `|\bar{\Delta}_{A-B}(q)| <= 1e-12` (và báo kèm `W/T/L` từng seed riêng lẻ trên $\Delta_{A-B,s}(q)$).
- **Kết quả Ensemble (tách riêng, không trộn với bảng chính):** Nếu tính thêm thứ hạng từ **trung bình điểm dự đoán 3 seed** $\bar{f}_m(q, p) = \frac{1}{3}\sum_s f_{m,s}(q, p)$, kết quả đó **bắt buộc đặt ở bảng phụ tách biệt và gắn nhãn tường minh là `3-seed score-averaged ensemble`**, tuyệt đối không thay thế cho bảng trung bình chỉ số qua 3 seed ở trên.

### 5.2. Báo cáo Pooled (chính), trung bình đều 4 tập (độ nhạy) và Bootstrap cụm phân tầng theo tập

Do `Finance EN` có khoảng `309` câu trên chỉ `6` PDF (có thể chiếm hơn `50%` trọng số theo câu của tập gộp dù số cụm tài liệu rất nhỏ), giao thức khóa chặt đồng thời **hai góc nhìn và một cơ chế bootstrap không làm méo trọng số**:

1. **Xây dựng cụm tài liệu trong từng tập:** Trong mỗi tập $d \in \{1..4\}$, dựng thành phần liên thông trên đồ thị hai phía `(query_id, doc_id dương)` dựa theo ánh xạ `page_to_doc` gốc của tập $d$ (câu không có nhãn dương, nếu tồn tại, gắn vào cụm dự phòng riêng theo `query_id` để bảo toàn 100% tập khóa $N_d$). **Báo cáo rõ số cụm liên thông thực tế $K_d$ của từng tập**, đặc biệt nhấn mạnh $K_{\text{finance\_en}}$ (tối đa `6` cụm).
2. **Bootstrap cụm phân tầng theo tập (`10.000` lần, `seed = 20261209`):**
   - Trong mỗi lần lấy mẫu lại $b = 1 \dots 10{,}000$, lấy mẫu có hoàn lại đúng $K_d$ cụm tài liệu $\mathcal{C}_d^{(b)}$ **độc lập bên trong từng tập $d$**, rồi tính trung bình chuẩn hóa theo kích thước cụm cho từng tập $d$:
     $$\hat{\mu}_d^{(b)} = \frac{\sum_{c \in \mathcal{C}_d^{(b)}} \sum_{q \in c} x(q)}{\sum_{c \in \mathcal{C}_d^{(b)}} |c|}$$
   - **`Confirmation Pooled` (kết quả chính):** giữ nguyên **trọng số theo quy mô câu đã khóa** $w_d = N_d / \sum_{j=1}^{4} N_j$ trong mọi lượt bootstrap:
     $$\hat{\mu}_{\text{pooled}}^{(b)} = \sum_{d=1}^{4} w_d \, \hat{\mu}_d^{(b)}$$
     Cách phân tầng này ngăn hiện tượng một lượt bootstrap ngẫu nhiên bốc `0` hoặc `12` PDF của `Finance EN` làm méo tỷ trọng giữa V3 và V2, đồng thời giữ đúng biến thiên theo cụm tài liệu trong từng tập.
   - **`Equal-weight 4-subset Macro` (kiểm độ nhạy bắt buộc):** tính trung bình đều 4 tập trên đúng cùng `10.000` lượt bootstrap phân tầng:
     $$\hat{\mu}_{\text{macro4}}^{(b)} = \frac{1}{4} \sum_{d=1}^{4} \hat{\mu}_d^{(b)}$$
   - **Tách riêng V3 vs V2 và từng tập con:** báo cáo đầy đủ **(a) `Confirmation Pooled`**, **(b) `Equal-weight 4-subset Macro`**, **(c) `V3-only` (`finance_en`)**, **(d) `V2-pooled` (3 tập V2 EN, trọng số khóa theo $N_d$ của V2)**, và **(e) từng tập con riêng lẻ** (mỗi tập kèm $N_d$, số PDF thực tế, số cụm $K_d$, nguồn OCR/markdown).
3. **Quy tắc bảo vệ khi `Finance EN` suy biến còn đúng 1 cụm liên thông ($K_{\text{finance\_en}} = 1$):**
   - Nếu các câu hỏi đa tài liệu nối cả 6 PDF của `Finance EN` thành đúng **1 thành phần liên thông duy nhất ($K_{\text{finance\_en}} = 1$)**, mọi lượt bootstrap phân tầng đều lấy lại đúng cùng 1 cụm đó nên `Finance EN` có thể chiếm hơn nửa trọng số `Confirmation Pooled` nhưng **đóng góp bằng `0` vào phương sai bootstrap** (`finance_en_variance_contribution = 0,0`).
   - Khi $K_{\text{finance\_en}} = 1$:
     - Vẫn giữ `Confirmation Pooled` làm bảng báo cáo chính, nhưng **bắt buộc ghi rõ CI95 pooled có điều kiện trên cụm `Finance EN` duy nhất đã quan sát** (`pooled_ci_conditional_on_single_finance_cluster: true`).
     - Để **kết luận một lợi thế lặp lại qua tài liệu mới** (trạng thái `PASS` ở bất kỳ phép so nào trong §5.3), **yêu cầu đồng thời `V2-pooled` (3 tập ViDoRe V2 tiếng Anh độc lập, dự kiến nhiều cụm tài liệu trên 62 tài liệu) cũng đạt đúng tiêu chí `PASS` đã khóa** (`CI95_lower > 0` và `3/3` seed `> 0` trên `V2-pooled`). Nếu `Confirmation Pooled` chỉ đạt khi có điều kiện trên cụm `Finance EN` đơn lẻ còn `V2-pooled` không đạt, gắn nhãn trạng thái `CONDITIONAL_ON_SINGLE_FINANCE_CLUSTER` và **không** kết luận lợi thế lặp lại qua tài liệu mới.

### 5.3. Quy tắc kết luận khóa trước khi các phép so cho kết quả khác nhau

Hai phép so khóa trước trên mỗi công thức là **`QPAF − QARF`** và **`QPAF − static`**. Tất cả điều kiện quyết định dưới đây áp dụng trên **`Confirmation Pooled` `nDCG@10` trung bình 3 seed** (kèm điều kiện đồng thời trên `V2-pooled` nếu $K_{\text{finance\_en}} = 1$ như khóa ở §5.2.3):

1. **Tiêu chí đạt (`PASS`) cho từng phép so riêng lẻ:**
   $$\text{PASS}_{\text{base}}(\Delta) \iff \Bigl(\text{CI95}_{\text{lower}}(\bar{\Delta}) > 0\Bigr) \;\land\; \Bigl(\forall s \in \{20260820, 20260821, 20260822\},\; \overline{\Delta_s} > 0\Bigr)$$
   - Khi $K_{\text{finance\_en}} > 1$: $\text{PASS}(\Delta) \equiv \text{PASS}_{\text{base}}(\Delta_{\text{pooled}})$.
   - Khi $K_{\text{finance\_en}} = 1$: $\text{PASS}(\Delta) \equiv \text{PASS}_{\text{base}}(\Delta_{\text{pooled}}) \land \text{PASS}_{\text{base}}(\Delta_{\text{V2-pooled}})$ (nếu chỉ $\text{PASS}_{\text{base}}(\Delta_{\text{pooled}})$ đạt mà $\text{PASS}_{\text{base}}(\Delta_{\text{V2-pooled}})$ không đạt, ghi nhận riêng `CONDITIONAL_ON_SINGLE_FINANCE_CLUSTER`, không tính là `PASS` lặp lại qua tài liệu mới).
   - Mốc độ lớn **`+0,01` nDCG@10** của G3 (`m5.9`) được báo song song cho mọi phép so `QPAF − QARF` như **tham chiếu độ lớn hiệu ứng** (`meets_g3_0p01_ref`), không thay thế điều kiện thống kê `PASS`.
2. **Khóa công thức chính cho tuyên bố thực dụng (`QPAF − static`):**
   - Để tránh lạm phát đa kiểm định khi phát biểu *"thắng `trained static` ở ít nhất một công thức"*, khóa trước **`QPAF-SA − static`** là **phép so xác nhận chính duy nhất cho giá trị thực dụng** (vì `SA` là công thức gắn trực tiếp với hệ thống F9).
   - `QPAF-v1 − static` được báo là **phép so mô tả phụ**; nếu cần kiểm định đồng thời cả hai công thức (`v1` và `SA`) trước `static`, áp dụng hiệu chỉnh bội Bonferroni (`CI97,5%`, $\alpha/2 = 0,025$, tức `CI97.5_lower > 0` và `3/3` seed `> 0`, kèm kiểm `V2-pooled` khi $K_{\text{finance\_en}} = 1$) và ghi nhận rõ đó là nhánh kiểm bội phụ.
3. **Phân loại kết luận theo Trục 1 — Cấp điều kiện (`QPAF − QARF`, đánh giá riêng trên cả `Tuned` và `Shared-recipe`):**
   - **`BOTH_V1_AND_SA`:** cả `QPAF-v1 − QARF-v1` và `QPAF-SA − QARF-SA` đều `PASS` → xác lập bằng chứng lợi ích điều kiện theo trang lặp lại qua cả hai công thức.
   - **`V1_ONLY`:** `QPAF-v1 − QARF-v1` đạt tiêu chí xác nhận, `QPAF-SA − QARF-SA` chưa xác nhận → **giới hạn kết luận lợi thế QPAF trước QARF ở công thức `v1`** (không khẳng định hai công thức khác nhau có ý nghĩa thống kê nếu chưa có CI trực tiếp cho chênh lệch giữa hai hiệu ứng).
   - **`SA_ONLY`:** `QPAF-SA − QARF-SA` đạt tiêu chí xác nhận, `QPAF-v1 − QARF-v1` chưa xác nhận → **giới hạn kết luận lợi thế QPAF trước QARF ở công thức `SA`** (không khẳng định hai công thức khác nhau có ý nghĩa thống kê nếu chưa có CI trực tiếp cho chênh lệch giữa hai hiệu ứng).
   - **`NEITHER`:** cả `v1` lẫn `SA` đều chưa đạt tiêu chí xác nhận → chưa xác lập lợi thế tổng quát của điều kiện theo trang trên tập xác nhận tiếng Anh mới.
4. **Phân loại kết luận theo Trục 2 — Giá trị thực dụng (`QPAF-SA − static` chính):**
   - **`DEPLOYABLE_SA_STAGE1_CONFIRMED`:** `QPAF-SA − static` `PASS` → chốt chính xác là **lợi thế `nDCG@10` ở tầng 1 khi tắt Qwen** của `QPAF-SA` trước `trained static` trên tập xác nhận (đối chiếu thêm hướng và CI trên `Equal-weight 4-subset Macro`, `V2-pooled` và `V3-only`; không suy rộng thành lợi thế toàn đường ống có Qwen vốn đã đo ở Giai đoạn 1).
   - **`DEPLOYABLE_STAGE1_OPEN`:** `QPAF-SA − static` chưa đạt → ngay cả khi Trục 1 đạt `BOTH_V1_AND_SA` (hoặc `V1_ONLY`/`SA_ONLY`), **lợi thế tầng 1 khi tắt Qwen so với `trained static` vẫn bỏ ngỏ** và phải phát biểu tường minh điều này.
5. **Cách diễn giải khóa trước khi nhánh `Tuned` và nhánh `Shared-recipe` lệch kết quả (báo tách riêng cho Trục 1 và Trục 2):**
   - Nguyên tắc thống kê bắt buộc: việc một nhánh đạt `PASS` và nhánh kia không đạt **chưa chứng minh** lợi thế phụ thuộc tinh chỉnh, biến mất khi tinh chỉnh, hay khác nhau có ý nghĩa giữa hai nhánh (muốn phát biểu chênh lệch giữa hai hiệu ứng phải có CI trực tiếp cho $\Delta_{\text{Tuned}} - \Delta_{\text{Shared}}$). Do đó chỉ sử dụng đúng diễn giải chuẩn sau:
   - **`CONCORDANT`:** hai nhánh cho cùng lớp kết luận trên trục đang xét → phát biểu trực tiếp theo lớp chung đó.
   - **`PASS_IN_TUNED_UNCONFIRMED_IN_SHARED`:** ghi đúng **"đạt tiêu chí xác nhận ở nhánh `Tuned`, chưa xác nhận ở nhánh `Shared-recipe`"**.
   - **`PASS_IN_SHARED_UNCONFIRMED_IN_TUNED`:** ghi đúng **"đạt tiêu chí xác nhận ở nhánh `Shared-recipe`, chưa xác nhận ở nhánh `Tuned`"**.
   - **`SPLIT_FORMULATION` (trên Trục 1, ví dụ `Tuned` là `SA_ONLY` còn `Shared-recipe` là `V1_ONLY`):** báo đầy đủ trạng thái đạt/chưa xác nhận của từng công thức trong từng nhánh, không khẳng định sự khác biệt giữa các công thức hay giữa hai nhánh, và giới hạn phát biểu chung vào phần giao đã được xác nhận ở cả hai nhánh.

---

## 6. Kiến trúc thực thi, ranh giới nhãn, ngân sách và kiểm thử TDD

### 6.1. Thành phần mã nguồn (đặt trong `docs/reports/tasks/qpaf-qarf-multiseed-20261209/evidence/`)

| Module | Môi trường | Trách nhiệm |
| --- | --- | --- |
| `audit_confirmation.py` | Python cục bộ (`anaconda3`) | Kiểm tra schema allow-list, rà trùng tài liệu/trang/họ câu hỏi với mọi tập đã dùng (100% không nhãn), xuất `confirmation-overlap-audit.json` và khóa `confirmation-queries-manifest.json` |
| `modal_v2_ocr.py` | Modal CPU (`tlcn-group1`, `$0` GPU) | Chạy Tesseract 5.3.0 M2.3 (`eng`, `oem=3`, `psm=3`) song song cho `3.006` trang V2 EN, lưu `ocr_texts.json.gz` lên Volume `/jev/qpaf-qarf-multiseed-20261209/<slug>/` |
| `modal_stage1_extract.py` | Modal L4 (`timeout=1800`, `retries=0`, volume `jev-khuong`) | Chạy Stage-1 3 kênh (BM25 + BGE-M3 + ColQwen2.5, **tắt Qwen**, **không đọc `qrels`**) cho từng tập trong 4 tập xác nhận, lưu `stage1_cache.json.gz` trên Volume + ghi sổ cái ngân sách |
| `modal_train_eval_cpu.py` | Modal CPU (`$0` GPU) | Train `trained static` + lưới 6 cấu hình × 3 seed × 4 gate (`72` lượt train) trên `train_clean`/`val_clean` (`assert_no_test_label_leak`), khóa nhánh `Tuned` & `Shared-recipe`, chấm toàn bộ tập chẩn đoán (cache Giai đoạn 1) và tập xác nhận (cache mới) trên CPU |
| `multiseed_engine.py` | Python cục bộ (`anaconda3`) | `lock-policy`, `seal` (niêm phong toàn bộ dự đoán 3 seed + ensemble của tập xác nhận trước khi tải `qrels`, `qrels_read: false`), `open` (tải `qrels` một lần, create-once, lọc allow-list, chấm `nDCG@10` từng seed + trung bình 3 seed + W/T/L + bootstrap cụm phân tầng + Macro-4 + ma trận kết luận) |
| `test_multiseed.py` | `python -m unittest` cục bộ | Bộ test TDD đỏ → xanh kiểm chứng toàn bộ bất biến trước khi chạy Modal GPU |
| `verify_bundle.py` | Python cục bộ (`anaconda3`) | Kiểm chứng độc lập toàn bộ test, niêm phong (`--require-local-cache`), không rò rỉ trường cấm, tái tính bootstrap/verdict/ngân sách, vệ sinh git (`--check-branch-base`), liên kết Markdown và `hashes.json` |

### 6.2. Ranh giới 5 vùng tin cậy và trần ngân sách

- **5 vùng nhãn nghiêm ngặt:**
  1. `audit_confirmation.py`: chỉ đọc các cột thuộc allow-list không nhãn của 4 tập xác nhận (`queries`: `{query_id/query-id, query, language}`; `corpus`: `{corpus_id/corpus-id, doc_id/doc-id, image}` để băm SHA-256 byte ảnh nội bộ và đối chiếu với manifest hash ảnh cũ `page_hashes.csv` cùng metadata `doc_id`/câu hỏi cũ như §2.5); tuyệt đối không tải `qrels`, `gpt-4o-reasoning`, `raw_answers`, `answer`, `summary`.
  2. `modal_v2_ocr.py`: chỉ đọc ảnh trang corpus; không nhãn.
  3. `modal_stage1_extract.py`: chỉ đọc corpus (`image`, `doc_id`, `markdown`/OCR) và danh sách câu đã lọc allow-list; tuyệt đối không nhận `qrels`, `gpt-4o-reasoning`, `raw_answers`, `answer`, `summary`.
  4. `modal_train_eval_cpu.py`: chỉ nhận `qrels_train_clean.json` và `qrels_val_clean.json` (từ chối ngay bằng `assert_no_test_label_leak` nếu phát hiện bất kỳ ID nào thuộc `test_clean`, tập chẩn đoán ViDoRe hoặc tập xác nhận); chỉ chấm dự đoán không nhãn trên các tập chẩn đoán/xác nhận.
  5. `multiseed_engine.py seal` → `open`: `seal` ghi và băm SHA-256 dự đoán xác nhận trước (`qrels_read: false`); chỉ sau đó `open` mới được tải `qrels` xác nhận đúng một lần (create-once, kiểm tra `sealed_utc < opened_utc`).
- **Trần ngân sách cứng Modal L4 cho Mục 3:** **`$2,50 USD`** (đơn giá `$0,000206`/L4-giây; ước tính thực tế `~$0,55–$0,75 USD` cho Stage-1 của `5.948` trang không Qwen; toàn bộ OCR V2 và `72` lượt train + chấm gate chạy CPU `$0,00` GPU). Dừng ngay nếu sổ cái `evidence/budget-ledger.json` chạm hoặc ước tính vượt `$2,50 USD`.
- **Vận hành Modal an toàn:** luôn đặt `PYTHONUTF8=1`, `PYTHONIOENCODING=utf-8`, trả về `bytes` JSON, dùng `if modal.is_local():`, kiểm thử import mô phỏng `/root/` cho mọi worker trước khi chạy cloud.

### 6.3. Kế hoạch kiểm thử TDD bắt buộc (trước khi gọi Modal)

1. **Allow-list & rà trùng (`audit_confirmation.py`):** từ chối/loại sạch `gpt-4o-reasoning`, `raw_answers`, `answer`, `summary`; phát hiện chính xác trùng `doc_id`, trùng hash ảnh, trùng câu chuẩn hóa & Jaccard `>= 0,85`; kiểm chứng tiền tố `<slug>::` không trùng khóa khi gộp 4 tập.
2. **Bảo toàn mẫu số khi mở nhãn (`multiseed_engine.py`):** khi một trang dương nằm trong `excluded_doc_ids`, `IDCG` vẫn giữ nguyên toàn bộ `qrels` dương gốc, không tự xóa câu và ghi đúng `queries_affected_by_doc_exclusion`; khi có câu `queries_without_positive`, mẫu số chính vẫn giữ nguyên $N_d$ và bảng phụ `answerable_unaffected_queries` khớp chính xác.
3. **Tính toán qua 3 seed & tách Ensemble:** kiểm chứng $\bar{\Delta}(q) = \frac{1}{3}\sum_s \Delta_s(q)$, W/T/L tính trên $\bar{\Delta}(q)$ (không dùng thứ hạng ensemble) và kiểm chứng bằng fixture tổng hợp trường hợp metric-averaged khác score-averaged ensemble để chắc chắn hai bảng luôn tách biệt.
4. **Bootstrap cụm phân tầng & Macro-4:** kiểm chứng lấy mẫu cụm độc lập trong từng tập bảo toàn chính xác trọng số $w_d = N_d / \sum N_j$ ở `Confirmation Pooled` và trung bình đều $\frac{1}{4}$ ở `Macro-4`, đếm đúng số cụm liên thông $K_d$.
5. **Lưới 6 cấu hình × 3 seed & phá hòa + kiểm tra rò rỉ nhãn:** kiểm chứng quy tắc phá hòa ưu tiên `(0,01; 0,0)` → `lr` nhỏ hơn → `wd` nhỏ hơn; kiểm chứng nhánh `Shared-recipe v1` ghi nhận riêng `best_epoch` của `QARF-v1` và `QPAF-v1`; kiểm chứng `assert_no_test_label_leak` chặn mọi ID ngoài `train_clean`/`val_clean`.
6. **Ma trận kết luận đầy đủ và quy tắc $K_{\text{finance\_en}} = 1$ (§5.2–5.3):** kiểm chứng toàn bộ tổ hợp `BOTH_V1_AND_SA`, `V1_ONLY`, `SA_ONLY`, `NEITHER` × `DEPLOYABLE_SA_STAGE1_CONFIRMED` / `DEPLOYABLE_STAGE1_OPEN` × `CONCORDANT` / `PASS_IN_TUNED_UNCONFIRMED_IN_SHARED` / `PASS_IN_SHARED_UNCONFIRMED_IN_TUNED` / `SPLIT_FORMULATION`, trường hợp $K_{\text{finance\_en}} = 1$ (bắt buộc `V2-pooled` cùng đạt hoặc hạ xuống `CONDITIONAL_ON_SINGLE_FINANCE_CLUSTER`), cộng kiểm chứng Bonferroni `97,5%` CI phụ và mốc độ lớn `+0,01` G3.
7. **Niêm phong, ngân sách `$2,50` và import worker `/root/`:** kiểm chứng từ chối sửa 1 byte dự đoán/policy, từ chối ghi đè file kết quả đã mở, chặn vượt trần `$2,50`, và kiểm chứng import cô lập cho cả 3 worker Modal (`modal_v2_ocr.py`, `modal_stage1_extract.py`, `modal_train_eval_cpu.py`).

---

## 7. Hồ sơ đầu ra theo quy ước repo

Mọi sản phẩm của Mục 3 được lưu trong `docs/reports/tasks/qpaf-qarf-multiseed-20261209/`:
- `README.md`: báo cáo tiếng Việt đầy đủ (bảng 5 hàng cho cả `Tuned` và `Shared-recipe`, nDCG@10 từng seed `20260820/21/22` + trung bình 3 seed + CI95 cụm phân tầng + W/T/L, bảng phụ `3-seed score-averaged ensemble`, phân rã `Confirmation Pooled` / `Macro-4` / `V3-only` / `V2-pooled` / từng tập con kèm $K_d$, bảng chẩn đoán `test_clean` và Phase-1 ViDoRe V3, kết luận theo ma trận khóa trước và lệnh tái lập).
- `superpowers/spec.md`: bản đặc tả đã chốt này.
- `superpowers/plan.md`: kế hoạch triển khai TDD chi tiết (lập sau khi bạn duyệt `spec.md`).
- `evidence/`: toàn bộ mã nguồn, log TDD đỏ/xanh, `confirmation-overlap-audit.json`, `confirmation-queries-manifest.json`, `v2-ocr-summary.json`, `stage1-summary.json`, `training-grid-summary.json`, `frozen-policy.json`, `budget-ledger.json`, biên nhận niêm phong `*.seal.json`, kết quả chẩn đoán (`diagnostic-vidoseek-clean-results.json`, `diagnostic-vidore-p1-results.json`), kết quả xác nhận (`confirmation-results.json`), `verification.json`, `workflow.md` và `hashes.json`.
