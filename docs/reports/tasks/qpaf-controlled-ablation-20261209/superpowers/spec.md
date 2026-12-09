# Đặc tả thực nghiệm: Đối chứng có kiểm soát static fusion và QPAF với Qwen3-Reranker-4B trên tài liệu mới

**Ngày lập:** 2026-12-09  
**Nhánh làm việc:** `research/qpaf-controlled-ablation-20261209` (tách từ `research/external-vidoseek-test172-20261202` @ `e0fd7d1`)  
**Thư mục nhiệm vụ:** `docs/reports/tasks/qpaf-controlled-ablation-20261209/`  
**Phạm vi:** Giai đoạn 1 (Mục 1 & Mục 2 trong checklist ưu tiên) — tách đóng góp của gate QPAF, reranker Qwen3-Reranker-4B và nguồn chọn top-20 trên dữ liệu tách sạch theo tài liệu.

---

## 1. Câu hỏi nghiên cứu và mục tiêu

Trả lời trực tiếp câu hỏi bảo vệ cốt lõi: **khi giữ nguyên cùng ba kênh truy xuất (`BM25`, `BGE-M3`, `ColQwen2.5`), cùng tập ứng viên top-20, cùng OCR, cùng chuẩn hóa, cùng `Qwen3-Reranker-4B`, cùng hệ số trộn $\lambda$ và chấm 100% câu hỏi (không dùng router), việc thay gate QPAF bằng trọng số cố định (`static`) làm mất hoặc tăng bao nhiêu chất lượng xếp hạng trên tài liệu mới độc lập?**

Biến thể gate chính là **F9 Lab Gate (`QPAF-SA`)** — gate tuyến tính theo trang có static anchor (score-aligned, `src/qpaf/lab/model.py`), đúng cấu hình F9 trong báo cáo. Biến thể phụ đối chiếu là **QPAF-v1 (`FusionGate`)** — gate tuyến tính theo trang không anchor (M5.3/G3 và lượt live ViDoRe CS ngày 09/12, `src/qpaf/m12/model.py`), dùng chung một cache điểm Qwen4B gốc trên hợp shortlist.

---

## 2. Dữ liệu và quy tắc tách sạch theo tài liệu / họ câu hỏi (Mục 1.1)

### 2.1. Tập xác nhận ngoài miền hoàn toàn chưa chạm (ViDoRe V3 — bằng chứng tổng quát hóa chính)

Qua kiểm tra schema corpus (không mở `qrels`), `vidore_v3_energy` và `vidore_v3_physics` chứa văn bản corpus tiếng Pháp nên bị loại khỏi đối chứng đơn ngữ tiếng Anh để không làm sai lệch kênh từ vựng BM25. Ba miền ViDoRe V3 **chưa chạm, nhiều tài liệu nhất và đồng ngôn ngữ Anh** được pin theo commit SHA-1 cố định:

| Miền (Hugging Face) | Revision SHA-1 pin | Số PDF (`doc_id`) | Số trang corpus | Số câu tiếng Anh | Vai trò |
| --- | --- | ---: | ---: | ---: | --- |
| `vidore/vidore_v3_pharmaceuticals` | `3abd4aa8a9445fb5538a78a19ba50bd57bd22b5c` | 53 | 2.313 | 364 | Xác nhận ngoài miền chưa chạm |
| `vidore/vidore_v3_industrial` | `e26c864724f5dd71a3d7d739272d95637764cee9` | 28 | 5.244 | 283 | Xác nhận ngoài miền chưa chạm |
| `vidore/vidore_v3_hr` | `0cdf0979f2c5a0fd3e335e6373b9da48a9fe3bc3` | 16 | 1.110 | 318 | Xác nhận ngoài miền chưa chạm |
| **Tổng ngoài miền** | — | **97** | **8.667** | **965** | **Xác nhận zero-shot đa miền** |

Trước khi chạy GPU, kiểm tra tập câu hỏi lọc theo `language == "english"` (không trùng `query_id`, không mở `qrels`) và lưu danh sách câu + ánh xạ `corpus_id -> doc_id` kèm SHA-256.

### 2.2. Tập trong miền tách sạch theo tài liệu và họ câu hỏi (ViDoSeek `clean`)

- **Nguồn:** bundle M2.8 (`1.142` câu, `290` PDF trong đó `205/290` PDF bị chồng lấn giữa các split cũ), metadata `data/raw/vidoseek-e91a92b/vidoseek.json` và OCR chuẩn M2.6 (`resolved_pages.json`, `page_hashes.csv`).
- **Quy tắc gom cụm bắt buộc (0 rò rỉ):** gom mọi câu hỏi thành thành phần liên thông theo `doc_id` (`meta_info.file_name`), tiền tố họ câu hỏi (`uid` trước `_idx`), `doc_id` của trang đích trong `meta_info` và văn bản câu hỏi chuẩn hóa (đã xác minh 0 câu trùng văn bản trên 1.142 câu). Mọi câu trong cùng thành phần phải nằm trong đúng một split.
- **Chia split tất định (seed `20261209`):** phân tầng theo phân bố `(query_type, source_type)` ở cấp tài liệu thành **65% `train_clean` (~188 PDF) / 15% `val_clean` (~44 PDF) / 20% `test_clean` (~58 PDF, ~220–240 câu)**. Kiểm tra bất biến bắt buộc: giao `doc_id` giữa mọi cặp split bằng rỗng, giao họ câu hỏi bằng rỗng, tổng câu hỏi bằng đúng 1.142.
- **Tách nhãn nghiêm ngặt trên split sạch:** `split_vidoseek.py` tách toàn bộ nhãn trang ViDoSeek (hợp `qrels_development.json` và `qrels_test_sealed.json`, vốn đã mở hai lần ở R7 và F9) thành `qrels_train_clean.json`, `qrels_val_clean.json` và `qrels_test_clean_sealed.json` (kèm SHA-256). Tuyệt đối không đưa `qrels_test_clean_sealed.json` vào bước train gate, khóa $\lambda$ hay bất kỳ worker Modal nào; file này chỉ được đọc một lần duy nhất ở bước `open` sau khi niêm phong dự đoán `test_clean`.
- **Ranh giới diễn giải trung thực:** ViDoSeek `test_clean` loại hoàn toàn lỗi rò rỉ 205 tài liệu của split M2.8 khi huấn luyện lại tầng 1 từ đầu trên tài liệu tách biệt, nhưng vì toàn bộ corpus ViDoSeek từng được nhóm khảo sát trước đó, `test_clean` được gắn nhãn **tái chia sạch trong miền**, còn **3 miền ViDoRe V3 (97 PDF)** là tập **xác nhận hoàn toàn chưa chạm**.

### 2.3. Tập chẩn đoán đối chứng lịch sử (ViDoSeek `TEST-172`)

Giữ nguyên 172 câu trong `splits/test_ids.txt` (131 PDF) của M2.8 để: (i) tái lập khớp `<= 1e-12` hai mốc lịch sử F7 (`65,12% → 80,23%` R@1, `0,8951` nDCG@10, $\lambda=0,8$) và F9 (`81,98%` R@1, `0,8980` nDCG@10, $\lambda=0,9$); (ii) chạy lại bảng 4 cấu hình + đổi shortlist ở cùng một $\lambda$ khóa để chẩn đoán phần chênh thực của gate so với phần chênh do $\lambda$ và shortlist. Gắn nhãn rõ là **chẩn đoán hậu nghiệm (post-hoc)**.

---

## 3. Khóa cấu hình trên development (Mục 1.2)

Mọi cấu hình, checkpoint, siêu tham số và hệ số trộn được khóa vào `evidence/frozen-policy.json` (kèm SHA-256 đầu vào) **trước khi đọc nhãn bất kỳ tập test mới nào**.

### 3.1. Mô hình truy xuất và reranker đã pin

| Thành phần | Định danh & revision pin | Thiết lập khóa |
| --- | --- | --- |
| Lexical | BM25 chuẩn repo (`k1=1,5`, `b=0,75`, regex `\w+` lowercase) | Trên markdown/OCR từng trang |
| Dense | `BAAI/bge-m3` @ `5617a9f61b028005a4858fdac845db406aefb181` | fp16, `max_seq_length=8192`, chuẩn hóa L2 |
| Visual | `vidore/colqwen2.5-v0.2` @ `dcbe8d9cede518bce830488364ba0e40c873645b` trên `vidore/colqwen2.5-base` @ `92908120384b7a2110c5beda3ab29cbdb2c08e49` | bf16, `max_pixels=200704`, `min_pixels=3136`, `query_prefix="Query: "`, thumbnail `(1024, 1024)` |
| Reranker | `Qwen/Qwen3-Reranker-4B` @ `22e683669bc0f0bd69640a1354a6d0aebcfeede5` | bf16, `max_length=1024`, prompt chuẩn F9, điểm gốc `logit("yes") - logit("no")` |

### 3.2. Tập ứng viên, chuẩn hóa và top-K

- **ViDoSeek:** giữ nguyên pool ứng viên của M2.8 (`raw_scores.parquet`, 3 kênh).
- **ViDoRe V3:** lấy top-200 từ mỗi kênh (`BM25`, `BGE-M3`, `ColQwen2.5`), hợp ứng viên không trùng lặp, sắp thứ tự cố định theo UTF-8 `corpus_id`.
- **Chuẩn hóa tầng 1:** min-max theo từng câu và từng kênh về `[0, 1]` (cột hằng số ánh xạ về `0,0`), trùng khớp `src/qpaf/m12/features.py` và `src/qpaf/lab/rerank.py`.
- **Shortlist:** `top_k = 20`, phá hòa tất định theo thứ tự tăng dần chuỗi UTF-8 của `page_id` (`corpus_id`).

### 3.3. Huấn luyện gate và khóa $\lambda$ chung

1. **Cho nhánh ViDoSeek `test_clean` (fit sạch trên `train_clean` / `val_clean`):**
   - `static`: lưới 66 điểm simplex fit trên `train_clean` (`qpaf.lab.train.fit_anchor`, hòa giữ điểm lưới sớm hơn).
   - `QPAF-SA` (chính): `LabGate(granularity="page", linear)`, neo tại `static`, 13 feature M1.2, A005 listwise loss, `RECIPE` chuẩn (`epochs=40`, `average_from=20`, cosine `lr=0,01`, `batch_size=16`, `max_grad_norm=5,0`, `seed=20260820`), train trên `train_clean`.
   - `QPAF-v1` (phụ): `FusionGate(granularity="page", kind="linear", temperature=1,0)`, 13 feature M1.2, pairwise logistic loss, công thức M5.3 (`epochs=20`, Adam `lr=0,01`, `batch_size=16`, `max_grad_norm=5,0`, `seed=20260820`), train trên `train_clean`, chọn epoch tốt nhất bằng nDCG@10 trên `val_clean`.
   - **Khóa một hệ số trộn $\lambda_{\text{clean}}$ chung** trên `val_clean`: quét lưới $\{0,0; 0,1; \dots; 1,0\}$ chọn giá trị tối đa hóa trung bình đối xứng $\frac{1}{2}\big[\text{nDCG@10}(\text{static+Qwen4B}) + \text{nDCG@10}(\text{QPAF-SA+Qwen4B})\big]$ (mỗi nhánh dùng top-20 riêng trên `val_clean`, hòa chọn $\lambda$ nhỏ hơn). Quy tắc đối xứng này tránh thiên vị riêng một nhánh.
2. **Cho nhánh chuyển miền ViDoRe V3 (3 miền) và chẩn đoán TEST-172:**
   - `static` & `QPAF-SA`: fit đúng quy trình `scripts/lab_heldout.py` trên toàn bộ 970 câu dev M2.8 (`seed=20260820`, anchor tĩnh đã xác minh `[0,0; 0,1; 0,9]` — trùng khớp hoàn toàn anchor M2.8 train).
   - `QPAF-v1`: dùng đúng checkpoint M5.3 `seed=20260821` đã niêm phong (`SHA-256: 6a379d5eea7f2efe4be5fe0d93a64360a674c29ca5b1c53f1590c692cc760a66`).
   - **Khóa hệ số trộn chung $\lambda_{\text{transfer}} = 0,8$** từ bảng OOF 970 câu dev M2.8 đã commit (`results/lab/vidoseek/vidoseek-f7_qwen4b.json` và `vidoseek-f9_stack_qwen4b.json`) theo quy tắc đối xứng $\arg\max_{\lambda \in \{0,0;\dots;1,0\}} \frac{1}{2}\big[\text{nDCG@10}_{\text{OOF}}(\text{F7}, \lambda) + \text{nDCG@10}_{\text{OOF}}(\text{F9}, \lambda)\big]$: tại $\lambda=0,8$ đạt trung bình `0,92172` (F7 `0,92204`, F9 `0,92140`), cao hơn $\lambda=0,9$ đạt `0,92106` (F7 `0,92064`, F9 `0,92147`). Riêng trên TEST-172 chẩn đoán, bổ sung thêm hàng kiểm độ nhạy ở cùng $\lambda=0,9$ (mốc lịch sử F9) cạnh hàng chính $\lambda=0,8$.
3. **Ngưỡng router lưu dự phòng cho Mục 4:** tính sẵn ngưỡng khoảng cách điểm `top1 - top2` tại phân vị 25% trên `val_clean` (cho ViDoSeek sạch) và trên 171 câu `val` M2.8 (cho chuyển miền), ghi vào `frozen-policy.json` nhưng **không kích hoạt router trong Giai đoạn 1**.

---

## 4. Ma trận đối chứng 4 cấu hình, đổi nguồn shortlist và cache (Mục 2)

### 4.1. Hợp shortlist và công thức trộn đồng nhất

Với mỗi câu $q$, gọi $C_{\text{static}}(q)$, $C_{\text{QPAF-SA}}(q)$, $C_{\text{QPAF-v1}}(q)$ là ba tập top-20 trang. Chỉ chấm Qwen3-Reranker-4B một lần duy nhất cho mọi cặp trong hợp khử trùng lặp:
$$U(q) = C_{\text{static}}(q) \cup C_{\text{QPAF-SA}}(q) \cup C_{\text{QPAF-v1}}(q)$$
Với tập shortlist $S(q)$ cỡ 20, điểm tầng 1 $s_{\text{base}}(q, \cdot)$ và điểm Qwen gốc $r(q, \cdot)$, điểm trộn cuối dùng nguyên công thức F9 (`src/qpaf/lab/rerank.py`):
$$\text{score}(q, p \mid S, s_{\text{base}}, \lambda) = \begin{cases} 2 + (1-\lambda)\,\text{minmax}_{S}(s_{\text{base}}(q, p)) + \lambda\,\text{minmax}_{S}(r(q, p)) & p \in S(q) \\ s_{\text{base}}(q, p) & p \notin S(q) \end{cases}$$

### 4.2. Ba bảng báo cáo bắt buộc trên từng bộ dữ liệu

Mọi bảng đều chấm Qwen4B cho **100% câu hỏi** ở các nhánh có Qwen:

1. **Bảng A — Bốn cấu hình trên cùng một top-20 (cô lập tác động trộn điểm của gate):**
   - Cố định $S = C_{\text{static}}$ và lặp lại với cố định $S = C_{\text{QPAF-SA}}$:
     - `static`, `QPAF-SA` (kèm `QPAF-v1`)
     - `static + Qwen4B`, `QPAF-SA + Qwen4B` (kèm `QPAF-v1 + Qwen4B`), dùng chung $\lambda$ đã khóa.
   - **So sánh chính Bảng A:** `(QPAF-SA + Qwen4B) − (static + Qwen4B)` trên cùng $S$ và cùng $\lambda$.
2. **Bảng B — Đổi riêng nguồn shortlist (cô lập chất lượng chọn top-20):**
   - So sánh $C_{\text{static}}$, $C_{\text{QPAF-SA}}$ và $C_{\text{QPAF-v1}}$ theo:
     - Tỷ lệ câu có trang đúng trong top-20 (`Recall@20` và `Hit@20`), số trang đúng trung bình trong top-20, độ chồng lấn giữa hai shortlist (`Jaccard`, số trang khác nhau trung bình / 20).
     - Chất lượng sau rerank khi giữ **cố định bộ chấm cuối**: (i) **thuần Qwen4B ($\lambda = 1,0$)**; và (ii) **prior `static` cố định + Qwen4B ($\lambda$ khóa)**.
3. **Bảng C — Toàn pipeline tự nhiên (mỗi gate dùng shortlist top-20 của chính nó + cùng $\lambda$ khóa):**
   - `static(own) + Qwen4B`, `QPAF-SA(own) + Qwen4B`, `QPAF-v1(own) + Qwen4B`.
   - **So sánh chính toàn pipeline:** `QPAF-SA(own) + Qwen4B − static(own) + Qwen4B` (và nhánh phụ `QPAF-v1(own) + Qwen4B − static(own) + Qwen4B`).
   - Riêng trên **TEST-172**, bổ sung hàng tái lập lịch sử F7 ($\lambda=0,8$) và F9 ($\lambda=0,9$) đối khớp từng chữ số với `heldout_result.json`.

### 4.3. Chiến lược tận dụng và lưu cache Qwen4B gốc

- **Khóa cache chuẩn hóa:** `(model_id, revision, prompt_sha256, max_length, query_sha256, page_id, ocr_sha256)`.
- **Tái sử dụng trên ViDoSeek:** nạp trước 3.440 điểm Qwen4B gốc tại `C:/Users/lanph/.codex/worktrees/ec12/Artificial_Intelligent_Project/docs/reports/tasks/jev-khuong-full-evaluation-20261122/evidence/vidoseek-raw-scores/qwen-4b.json` sau khi đối chiếu `pairs_sha256` và `ocr_sha256`. Chỉ gửi lên Modal L4 các cặp trong $U(q)$ còn thiếu (của `TEST-172`, `val_clean`, `test_clean`), đồng thời chấm kiểm chứng 20 cặp trùng với cache cũ để ghi nhận sai số bf16 (`max_abs_diff`, `spearman_r`).
- **Lưu bền cho Mục 3 & Mục 4:** toàn bộ `raw_scores` 3 kênh (top-200) và bảng điểm Qwen4B gốc của ViDoSeek cùng 3 miền ViDoRe V3 được lưu lâu dài tại Modal Volume `jev-khuong` dưới `/jev/controlled-ablation-20261209/` và lưu bản sao điểm (không chứa văn bản OCR gốc trong git) trong cache cục bộ để Mục 3 & Mục 4 tái sử dụng với chi phí GPU bằng 0.

---

## 5. Chỉ số đánh giá, bất định và tiêu chí kết luận (Mục 1.3)

- **Chỉ số chính:** **nDCG@10** (nhãn nhị phân 0/1 trên ViDoSeek; gain tuyến tính 1/2 với ideal DCG tính từ toàn bộ qrels dương của câu trên ViDoRe V3, khớp `qpaf-live-external-benchmark-20261209/evidence/benchmark.py`).
- **Chỉ số phụ:** **Recall@1, Recall@3, Recall@20** trên mọi tập; bổ sung **Hit@1, Hit@3, Hit@20** (có ít nhất một trang đúng) cho ViDoRe V3 vì nhiều câu có nhiều trang bằng chứng.
- **Khoảng tin cậy ghép cặp:** bootstrap 10.000 lần (seed `20261209`) **lấy mẫu lại theo cụm tài liệu (`doc_id`)** — nếu một câu ViDoRe V3 có qrels dương trải trên nhiều `doc_id`, gom thành phần liên thông `(query_id, doc_id)` làm đơn vị cụm và ghi rõ số cụm thực tế. Với 3 miền ViDoRe V3, báo cáo đầy đủ: từng miền riêng, gộp pooled (965 câu, lấy mẫu lại trên toàn bộ cụm tài liệu của cả 3 miền) và trung bình macro theo 3 miền.
- **Dung sai kết luận chốt trước (dùng để diễn giải giữ chất lượng khi bỏ QPAF):** ngưỡng bảo toàn thực dụng là chênh lệch `static + Qwen4B − QPAF-SA + Qwen4B` không giảm quá **$-0,005$ nDCG@10** và không giảm quá **$-1,0$ điểm phần trăm Top-1** (Recall@1 trên ViDoSeek, Hit@1 & Recall@1 trên ViDoRe V3). Mọi tuyên bố đều phải nêu rõ cả ước lượng điểm lẫn CI95 theo cụm tài liệu; không kết luận "tương đương" chỉ vì CI chứa 0 nếu cận dưới vượt quá dung sai.

---

## 6. Kiến trúc thực thi, kỷ luật nhãn, an toàn ngân sách và kiểm thử

### 6.1. Thành phần mã nguồn (đặt trong `evidence/`)

| Module | Môi trường chạy | Trách nhiệm |
| --- | --- | --- |
| `split_vidoseek.py` | Python cục bộ (`anaconda3`, thuần NumPy/Pandas/PyArrow) | Tạo split sạch 65/15/20 theo cụm tài liệu/họ câu hỏi, kiểm tra 0 rò rỉ, xuất manifest + SHA-256 |
| `modal_train_gates.py` | Modal CPU (`tlcn-group1`) | Chạy nguyên `src/qpaf/lab` và `src/qpaf/m24` để train `QPAF-SA`, `QPAF-v1` trên `train_clean` (và xác minh tái tạo F9 970 dev + M5.3 checkpoint), xuất JSON weights + page scores + parity check |
| `modal_vidore_stage1.py` | Modal L4 (`timeout=1800`, `retries=0`, volume `jev-khuong`) | Tải corpus 1 miền ViDoRe V3, mã hóa BM25 + BGE-M3 + ColQwen2.5 đúng 1 lần, lưu `raw_scores` top-200 + `doc_id` + markdown lên `/jev/controlled-ablation-20261209/<domain>/`, xuất hợp cặp top-20 (tuyệt đối không đọc `qrels`) |
| `modal_qwen_score.py` | Modal L4 sharded (`max_containers=4`, `timeout=1800`, `retries=0`) | Chấm `Qwen3-Reranker-4B` chỉ cho các cặp chưa có trong cache, trả JSON bytes + lưu từng shard lên Volume kèm `*.calls.json` |
| `ablation_engine.py` | Python cục bộ (thuần NumPy/Pandas/PyArrow) | Khóa $\lambda$ trên dev (`lock-policy`), hợp cache + dựng ma trận Bảng A/B/C và niêm phong SHA-256 (`seal`), mở `qrels` đúng một lần (`open`, create-once) tính mọi chỉ số + bootstrap cụm tài liệu |
| `test_ablation.py` | `python -m unittest` cục bộ | Bộ test TDD đầy đủ chạy đỏ → xanh trước khi gọi bất kỳ job GPU nào |

### 6.2. Kỷ luật nhãn, vận hành Modal và ngân sách

- **Không rò rỉ nhãn:** Không worker Modal nào từng nhận hoặc tải `qrels`. Bước `seal` ghi toàn bộ dự đoán của Bảng A/B/C cùng `prediction-seal.json` (SHA-256) trước khi bước `open` đọc `qrels` đúng một lần (từ chối ghi đè file kết quả đã tồn tại).
- **Vận hành Modal an toàn:** luôn đặt `PYTHONUTF8=1`, `PYTHONIOENCODING=utf-8`; mọi hàm Modal trả `bytes` JSON (không trả tensor/`TorchVersion`); lưu kết quả từng shard trực tiếp lên Volume trước khi trả client; dùng `if modal.is_local():` khi định nghĩa image.
- **Trần ngân sách cứng:** **$5,00 USD** cho toàn Giai đoạn 1 (ước tính thực tế ~$1,5–$2,2 USD trên L4 ở đơn giá $0,000206/GPU-giây). Cập nhật `evidence/budget-ledger.json` sau từng job GPU và dừng ngay nếu tổng chi phí thực tế hoặc ước tính bước kế tiếp vượt $5,00 USD.
- **Nhịp kiểm soát hai bước:** hoàn tất toàn bộ ViDoSeek (`TEST-172` + `test_clean`, gồm `seal`, `open` và kiểm khớp lịch sử F7/F9) trước khi khởi chạy 3 miền ViDoRe V3.

### 6.3. Kế hoạch kiểm thử TDD bắt buộc (trước GPU)

1. Bất biến split sạch ViDoSeek: 0 trùng `doc_id`, 0 trùng họ `uid`, tổng đúng 1.142 câu, phân tầng hợp lệ.
2. Cache & union dedup: tái dùng đúng cặp khớp hash, phát hiện đúng cặp thiếu, phá hòa top-20 theo UTF-8, báo lỗi nếu điểm non-finite hoặc thiếu cặp.
3. Công thức trộn F9: $\lambda=0$ giữ nguyên thứ tự tầng 1; $\lambda=1$ xếp top-20 hoàn toàn theo Qwen4B và luôn giữ top-20 phía trên phần còn lại; cột hằng số không gây `NaN`.
4. Tách biệt ma trận Bảng A/B/C: fixture tổng hợp kiểm chứng đổi shortlist chỉ đổi tập ứng viên, đổi base chỉ đổi prior trộn điểm.
5. Bộ chấm & bootstrap cụm: tái tính khớp `<= 1e-12` toàn bộ 5 hàng `heldout_result.json` (ViDoSeek TEST-172) và bộ chấm graded nDCG/Hit của `live-results.json` (ViDoRe V3); kiểm chứng bootstrap lấy mẫu lại theo cụm `doc_id` (không phải theo từng câu).
6. Kiểm chứng niêm phong (từ chối khi file dự đoán hoặc policy bị sửa 1 byte) và kiểm thử import worker dưới đường dẫn mô phỏng `/root/modal_worker.py`.

---

## 7. Hồ sơ đầu ra theo quy ước repo

Mọi đầu ra của Giai đoạn 1 được lưu tại `docs/reports/tasks/qpaf-controlled-ablation-20261209/`:
- `README.md`: báo cáo tiếng Việt đầy đủ Bảng A, B, C cho ViDoSeek `test_clean`, `TEST-172` và 3 miền ViDoRe V3 (từng miền, pooled, macro), diễn giải theo ranh giới bằng chứng và lệnh tái lập.
- `superpowers/spec.md`: bản đặc tả đã chốt này.
- `superpowers/plan.md`: kế hoạch triển khai chi tiết từng bước (lập sau khi duyệt spec).
- `evidence/`: toàn bộ mã nguồn, log TDD đỏ/xanh, `frozen-policy.json`, split manifests, cache manifests, Modal call journals & logs, `budget-ledger.json`, dự đoán đã niêm phong + SHA-256 receipts, kết quả chấm `results.json`, xác minh độc lập `verification.json`, `workflow.md` và `hashes.json`. Văn bản OCR/markdown gốc giữ ngoài git (trên Modal Volume và `.cache/` cục bộ); chỉ commit manifest và mã băm SHA-256.
