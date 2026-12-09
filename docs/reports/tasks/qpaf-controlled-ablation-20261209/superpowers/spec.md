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

### 3.2. Nguồn khôi phục dữ liệu M2.8, tập ứng viên, chuẩn hóa và top-K

- **Khôi phục và xác minh đầu vào M2.8/M2.6 (bắt buộc kiểm SHA-256 trước khi train/eval):**
  - File `raw_scores.parquet` của `RUN-QPAF-M2_8-EXPANSION-001-20261021T042029Z-A01` không được commit trong thư mục `results/m2.8/.../bundle/` của worktree (còn file `data/raw_scores.parquet` có SHA-256 `106085da…` thuộc bản khác, tuyệt đối không dùng).
  - Bản chính xác đã kiểm chứng tồn tại cục bộ tại `C:/Users/lanph/OneDrive/Desktop/Artificial_Intelligent_Project/.cache/m52-inputs/raw_scores.parquet` (9.423.854 byte, SHA-256 `56d0c82efda9264c117611ddd7135fe2384b68a3ec60fbdfd80fb964c386622b`, khớp tuyệt đối `handover.json:19`), với bản sao dự phòng trên Modal Volume `qpaf-m28-score-cache`.
  - File OCR `resolved_pages.json` của M2.6 tồn tại cục bộ tại `C:/Users/lanph/OneDrive/Desktop/Artificial_Intelligent_Project/results/m2.6/RUN-QPAF-M2_6-FULL-OCR-001-20261019T135838Z-A01/output/resolved_pages.json` (33.277.733 byte, SHA-256 `d3a6b633b70fcd0e63a0bf94122e876ed5e7677e000d7320f71243e3a0a3eb8c`).
  - Mọi script đọc hai file này qua tham số đường dẫn tường minh (hoặc copy vào cache ngoài git của run) và bắt buộc fail ngay nếu SHA-256 lệch 1 byte.
- **Tập ứng viên:**
  - *ViDoSeek:* giữ nguyên pool ứng viên của M2.8 `EXPANSION-001` (`raw_scores.parquet`, 551.764 dòng, 3 kênh).
  - *ViDoRe V3:* lấy top-200 từ mỗi kênh (`BM25`, `BGE-M3`, `ColQwen2.5`), hợp ứng viên không trùng lặp, sắp thứ tự cố định theo UTF-8 `corpus_id`.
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

### 4.1. Hợp shortlist và hai công thức xếp hạng tách biệt (trong $S$ vs toàn pool F9)

Với mỗi câu $q$, gọi $C_{\text{static}}(q)$, $C_{\text{QPAF-SA}}(q)$, $C_{\text{QPAF-v1}}(q)$ là ba tập top-20 trang. Chỉ chấm Qwen3-Reranker-4B một lần duy nhất cho mọi cặp trong hợp khử trùng lặp:
$$U(q) = C_{\text{static}}(q) \cup C_{\text{QPAF-SA}}(q) \cup C_{\text{QPAF-v1}}(q)$$

Tách rõ hai công thức xếp hạng để tránh hiện tượng phép cộng `+2` kéo trang ngoài top-20 của một gate lên trên khi dùng shortlist do gate khác chọn:

1. **Công thức giới hạn trong cùng shortlist $S(q)$ (dùng cho Bảng A và Bảng B):** mọi hàng chỉ xếp hạng đúng 20 trang $p \in S(q)$ (các trang ngoài $S(q)$ không nằm trong danh sách trả về):
   $$\text{score}_{\text{in-}S}(q, p \mid S, s_{\text{base}}, \lambda) = (1-\lambda)\,\text{minmax}_{S}(s_{\text{base}}(q, p)) + \lambda\,\text{minmax}_{S}(r(q, p)), \quad p \in S(q)$$
   Khi $\lambda = 0$ (các hàng không Qwen trên $S$), công thức giữ nguyên tuyệt đối thứ tự tầng 1 **bên trong $S(q)$**. Khi $\lambda = 1$ (thuần Qwen trên $S$), mọi nhánh cho cùng thứ tự theo $r(q, p)$ bên trong $S(q)$.
2. **Công thức toàn pool chuẩn F9 (dùng cho Bảng C và replay lịch sử TEST-172, khớp `src/qpaf/lab/rerank.py`):** mỗi gate $m$ dùng shortlist của chính nó $C_m(q)$:
   $$\text{score}_{\text{full}}(q, p \mid C_m, s_m, \lambda) = \begin{cases} 2 + (1-\lambda)\,\text{minmax}_{C_m}(s_m(q, p)) + \lambda\,\text{minmax}_{C_m}(r(q, p)) & p \in C_m(q) \\ s_m(q, p) & p \notin C_m(q) \end{cases}$$
   Với shortlist của chính gate $m$, $\lambda = 0$ giữ nguyên tuyệt đối thứ tự toàn pool của tầng 1.

### 4.2. Ba bảng báo cáo bắt buộc trên từng bộ dữ liệu

Mọi bảng đều chấm Qwen4B cho **100% câu hỏi** ở các nhánh có Qwen:

1. **Bảng A — Bốn cấu hình giới hạn trong đúng cùng shortlist $S$ (cô lập tác động trộn điểm của gate):**
   - Dùng công thức $\text{score}_{\text{in-}S}$ trên **đúng 20 trang của $S$** cho cả các hàng không Qwen ($\lambda = 0$) lẫn các hàng có Qwen ($\lambda$ khóa):
     - `static|S`, `QPAF-SA|S` (kèm `QPAF-v1|S`) — không Qwen ($\lambda = 0$), xếp hạng trong $S$.
     - `static+Qwen4B|S`, `QPAF-SA+Qwen4B|S` (kèm `QPAF-v1+Qwen4B|S`) — dùng cùng $\lambda$ đã khóa, xếp hạng trong $S$.
   - Báo cáo hai bản: chính với **$S = C_{\text{static}}$** và độ nhạy với **$S = C_{\text{QPAF-SA}}$**.
2. **Bảng B — Đổi riêng nguồn shortlist (cô lập chất lượng chọn top-20):**
   - So sánh $C_{\text{static}}$, $C_{\text{QPAF-SA}}$ và $C_{\text{QPAF-v1}}$ theo:
     - Tỷ lệ câu có trang đúng trong top-20 (`Recall@20` và `Hit@20`), số trang đúng trung bình trong top-20, độ chồng lấn giữa hai shortlist (`Jaccard`, số trang khác nhau trung bình / 20).
     - Chất lượng sau rerank bên trong $S$ ($\text{score}_{\text{in-}S}$) khi giữ **cố định bộ chấm cuối**: (i) **thuần Qwen4B ($\lambda = 1,0$)**; và (ii) **prior `static` cố định + Qwen4B ($\lambda$ khóa)**.
3. **Bảng C — Toàn pipeline tự nhiên (mỗi gate dùng shortlist top-20 của chính nó, công thức toàn pool F9 + cùng $\lambda$ khóa):**
   - `static` (toàn pool), `QPAF-SA` (toàn pool), `QPAF-v1` (toàn pool), `static(own) + Qwen4B`, `QPAF-SA(own) + Qwen4B`, `QPAF-v1(own) + Qwen4B`.
   - Riêng trên **TEST-172**, bổ sung hàng tái lập lịch sử F7 ($\lambda=0,8$) và F9 ($\lambda=0,9$) từ file dự đoán đã lưu `test_predictions.csv.gz` (tiêu chí khớp số học `<= 1e-12` với `heldout_result.json`), đồng thời báo riêng lượt tái tính từ điểm Qwen4B gốc (`ec12` + bổ sung L4 bf16) với bảng đối chiếu độ lệch bf16.

### 4.3. Chiến lược tận dụng cache và hai tiêu chí tái lập tách biệt

- **Khóa cache chuẩn hóa:** `(model_id, revision, prompt_sha256, max_length, query_sha256, page_id, ocr_sha256)`.
- **Tái sử dụng trên ViDoSeek:** nạp trước 3.440 điểm Qwen4B gốc tại `C:/Users/lanph/.codex/worktrees/ec12/Artificial_Intelligent_Project/docs/reports/tasks/jev-khuong-full-evaluation-20261122/evidence/vidoseek-raw-scores/qwen-4b.json` sau khi đối chiếu `pairs_sha256` và `ocr_sha256`. Chỉ gửi lên Modal L4 các cặp trong $U(q)$ còn thiếu (của `TEST-172`, `val_clean`, `test_clean`).
- **Tách biệt hai tiêu chí tái lập:**
  1. *Replay tất định từ dự đoán/điểm đã lưu* (tính lại TEST-172 F7/F9 từ `test_predictions.csv.gz` và tính lại ViDoRe CS từ `live-predictions.json`): yêu cầu khớp số học **`<= 1e-12`**.
  2. *Điểm Qwen3-Reranker-4B chấm mới ở bf16 so với cache `ec12` lịch sử:* chấm kiểm chứng 20 cặp trùng trên Modal L4 và báo cáo riêng độ lệch điểm (`max_abs_diff`, `mean_abs_diff`, `spearman_r`, kỳ vọng `spearman_r >= 0,999`, `max_abs_diff <= 0,15` logit) cùng độ lệch chỉ số/thứ hạng (`|ΔnDCG@10|`, `|ΔRecall@1|`, số câu đổi hạng top-1/top-3), không áp tiêu chí `<= 1e-12` cho phép chạy bf16 mới trên GPU.
- **Lưu bền cho Mục 3 & Mục 4:** toàn bộ `raw_scores` 3 kênh (top-200) và bảng điểm Qwen4B gốc của ViDoSeek cùng 3 miền ViDoRe V3 được lưu lâu dài tại Modal Volume `jev-khuong` dưới `/jev/controlled-ablation-20261209/` và lưu bản sao điểm (không chứa văn bản OCR gốc trong git) trong cache cục bộ để Mục 3 & Mục 4 tái sử dụng với chi phí GPU bằng 0.

---

## 5. Chỉ số đánh giá, phép so sánh chính duy nhất và tiêu chí kết luận (Mục 1.3)

### 5.1. Chỉ số và bootstrap theo cụm tài liệu

- **Chỉ số chính:** **nDCG@10** (nhãn nhị phân 0/1 trên ViDoSeek; gain tuyến tính 1/2 với ideal DCG tính từ toàn bộ qrels dương của câu trên ViDoRe V3, khớp `qpaf-live-external-benchmark-20261209/evidence/benchmark.py`).
- **Chỉ số phụ:** **Recall@1, Recall@3, Recall@20** trên mọi tập; bổ sung **Hit@1, Hit@3, Hit@20** (tỷ lệ câu có ít nhất một trang đúng trong top-k) cho ViDoRe V3.
- **Khoảng tin cậy ghép cặp:** bootstrap 10.000 lần (seed `20261209`) **lấy mẫu lại theo cụm tài liệu (`doc_id`)** — nếu một câu ViDoRe V3 có qrels dương trải trên nhiều `doc_id`, gom thành phần liên thông `(query_id, doc_id)` làm đơn vị cụm và ghi rõ số cụm thực tế.

### 5.2. Phép so sánh xác nhận chính duy nhất (Primary Confirmatory Comparison)

Để tránh đa kiểm định khi ra kết luận, chốt trước **đúng một phép so sánh chính** cho kết luận *"giữ nguyên Qwen4B, bỏ QPAF thay bằng trọng số cố định có giữ được chất lượng hay không"*:

- **Phạm vi và cấu hình:** **Bảng A với $S = C_{\text{static}}$** (cả hai nhánh xếp hạng trên đúng cùng 20 trang top-20 của `static`, dùng cùng $\lambda_{\text{transfer}} = 0,8$), trên **ViDoRe V3 pooled** (965 câu tiếng Anh gộp 3 miền chưa chạm, bootstrap 10.000 lần theo cụm tài liệu trên toàn bộ 97 PDF / thành phần liên thông).
- **Chiều hiệu số:**
  $$\Delta = (\text{static} + \text{Qwen4B} \mid S_{\text{static}}) - (\text{QPAF-SA} + \text{Qwen4B} \mid S_{\text{static}})$$
  *(Báo đồng thời chiều đối dấu $\text{QPAF-SA} + \text{Qwen4B} - \text{static} + \text{Qwen4B}$ trong bảng mô tả để tiện đối chiếu mốc F9 − F7, nhưng quy tắc quyết định dùng đúng chiều $\Delta$ trên.)*
- **Tiêu chí kết luận giữ được chất lượng (non-inferiority):** chỉ kết luận bỏ QPAF vẫn giữ chất lượng nếu **cả hai cận dưới CI95** đồng thời thỏa:
  1. $\text{CI95}_{\text{lower}}(\Delta\text{nDCG@10}) > -0,005$ *(chỉ số chính)*, **và**
  2. $\text{CI95}_{\text{lower}}(\Delta\text{Hit@1}) > -1,0\text{ điểm phần trăm}$ *(chỉ số top-1 chính trên ViDoRe V3 — chọn `Hit@1` thay vì `Recall@1` làm điều kiện top-1 trên ViDoRe vì khớp giao thức ViDoRe ngày 09/12 và giữ thang 0–100% không bị nén theo $1/m$ khi câu có $m > 1$ trang đúng, nên chặt hơn về biên độ 1 điểm %; `Recall@1` vẫn báo song song như chỉ số mô tả phụ)*.
- **Phân loại các phép so còn lại (bổ trợ / chẩn đoán, không thay thế phép so chính):**
  - Bảng A với $S = C_{\text{QPAF-SA}}$ trên ViDoRe V3 pooled (kiểm độ nhạy theo nguồn shortlist).
  - Bảng B (đổi riêng shortlist) và Bảng C (toàn pipeline tự nhiên, mỗi gate dùng shortlist riêng) trên ViDoRe V3 pooled.
  - Phân rã từng miền (`pharmaceuticals`, `industrial`, `hr`) và trung bình macro theo 3 miền.
  - Nhánh phụ `QPAF-v1`.
  - Tập trong miền ViDoSeek `test_clean` (top-1 dùng `Recall@1`, trùng `Hit@1` vì mỗi câu có 1 trang đúng) và chẩn đoán hậu nghiệm `TEST-172`.
- Nếu cận dưới CI95 cắt dưới dung sai (kể cả khi CI chứa 0), **không kết luận tương đương** mà báo cáo rõ kết quả là chưa đủ bằng chứng giữ chất lượng hoặc QPAF có lợi thế trong phạm vi đo.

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

### 6.2. Ranh giới nhãn theo từng vùng tin cậy, vận hành Modal và ngân sách

- **Ranh giới nhãn tường minh (4 vùng tách biệt, không mâu thuẫn):**
  1. *Bộ chia split cục bộ (`split_vidoseek.py`):* được phép đọc nguồn lịch sử M2.8 (`qrels_development.json` và `qrels_test_sealed.json`) **chỉ để tách** thành ba file độc lập `qrels_train_clean.json`, `qrels_val_clean.json` và `qrels_test_clean_sealed.json` kèm SHA-256; không tính bất kỳ chỉ số xếp hạng nào.
  2. *Worker huấn luyện có giám sát trên Modal CPU (`modal_train_gates.py`):* chỉ được phép nhận **duy nhất `qrels_train_clean.json` và `qrels_val_clean.json`** (để train `QPAF-SA`, train `QPAF-v1` và chọn epoch trên `val_clean`) cùng `qrels_development.json` của M2.8 (để tái tạo/kiểm khớp F9 trên 970 câu dev). **Tuyệt đối không** truyền `qrels_test_clean_sealed.json`, `qrels_test_sealed.json` hay bất kỳ `qrels` nào của 3 miền ViDoRe V3 vào worker này.
  3. *Các worker suy luận GPU (`modal_vidore_stage1.py`, `modal_qwen_score.py`):* hoàn toàn **không nhãn** (không nhận và không tải bất kỳ file `qrels` nào — kể cả train/val/test).
  4. *Bước niêm phong và mở nhãn cục bộ (`ablation_engine.py seal` → `open`):* `seal` ghi toàn bộ dự đoán của Bảng A/B/C cùng `prediction-seal.json` (SHA-256) hoàn toàn không đọc nhãn test; sau đó `open` mới là bước duy nhất được đọc `qrels_test_clean_sealed.json` hoặc tải `qrels` của 3 miền ViDoRe V3 đúng một lần (create-once, từ chối ghi đè nếu file kết quả đã tồn tại).
- **Vận hành Modal an toàn:** luôn đặt `PYTHONUTF8=1`, `PYTHONIOENCODING=utf-8`; mọi hàm Modal trả `bytes` JSON (không trả tensor/`TorchVersion`); lưu kết quả từng shard trực tiếp lên Volume trước khi trả client; dùng `if modal.is_local():` khi định nghĩa image.
- **Trần ngân sách cứng:** **$5,00 USD** cho toàn Giai đoạn 1 (ước tính thực tế ~$1,5–$2,2 USD trên L4 ở đơn giá $0,000206/GPU-giây). Cập nhật `evidence/budget-ledger.json` sau từng job GPU và dừng ngay nếu tổng chi phí thực tế hoặc ước tính bước kế tiếp vượt $5,00 USD.
- **Nhịp kiểm soát hai bước:** hoàn tất toàn bộ ViDoSeek (`TEST-172` + `test_clean`, gồm `seal`, `open` và kiểm khớp lịch sử F7/F9) trước khi khởi chạy 3 miền ViDoRe V3.

### 6.3. Kế hoạch kiểm thử TDD bắt buộc (trước GPU)

1. Bất biến split sạch ViDoSeek: 0 trùng `doc_id`, 0 trùng họ `uid`, tổng đúng 1.142 câu, phân tầng hợp lệ, tách đúng 3 file qrels độc lập không giao nhau; từ chối nếu SHA-256 của `raw_scores.parquet` khác `56d0c82e…`.
2. Cache & union dedup: tái dùng đúng cặp khớp hash, phát hiện đúng cặp thiếu, phá hòa top-20 theo UTF-8, báo lỗi nếu điểm non-finite hoặc thiếu cặp.
3. Hai công thức xếp hạng: (a) với $\text{score}_{\text{in-}S}$ (Bảng A/B), $\lambda=0$ giữ nguyên tuyệt đối thứ tự tầng 1 **bên trong $S$** (không kéo trang ngoài $S$ vào) và $\lambda=1$ xếp hoàn toàn theo Qwen4B bên trong $S$; (b) với $\text{score}_{\text{full}}$ (Bảng C), khi $S = C_m$ của chính gate $m$, $\lambda=0$ giữ nguyên thứ tự toàn pool và top-20 luôn nằm trên phần còn lại; cột hằng số không gây `NaN`.
4. Tách biệt ma trận Bảng A/B/C: fixture tổng hợp kiểm chứng đổi shortlist chỉ đổi tập ứng viên trong $S$, đổi base chỉ đổi prior trộn điểm trong $S$.
5. Bộ chấm & bootstrap cụm: (a) replay từ dự đoán đã lưu tái tính khớp `<= 1e-12` toàn bộ 5 hàng `heldout_result.json` (ViDoSeek TEST-172) và bộ chấm graded nDCG/Hit của `live-results.json` (ViDoRe V3); (b) kiểm chứng hàm kiểm tra độ lệch bf16 riêng cho Qwen chấm mới; (c) kiểm chứng bootstrap lấy mẫu lại theo cụm `doc_id` / thành phần liên thông (không phải theo từng câu) và kiểm chứng quy tắc non-inferiority hai điều kiện (`CI95_lower > -0,005` nDCG@10 và `> -1,0` pp Hit@1).
6. Kiểm chứng niêm phong (từ chối khi file dự đoán hoặc policy bị sửa 1 byte, từ chối ghi đè file kết quả đã mở) và kiểm thử import worker dưới đường dẫn mô phỏng `/root/modal_worker.py`.

---

## 7. Hồ sơ đầu ra theo quy ước repo

Mọi đầu ra của Giai đoạn 1 được lưu tại `docs/reports/tasks/qpaf-controlled-ablation-20261209/`:
- `README.md`: báo cáo tiếng Việt đầy đủ Bảng A, B, C cho ViDoSeek `test_clean`, `TEST-172` và 3 miền ViDoRe V3 (từng miền, pooled, macro), diễn giải theo ranh giới bằng chứng và lệnh tái lập.
- `superpowers/spec.md`: bản đặc tả đã chốt này.
- `superpowers/plan.md`: kế hoạch triển khai chi tiết từng bước (lập sau khi duyệt spec).
- `evidence/`: toàn bộ mã nguồn, log TDD đỏ/xanh, `frozen-policy.json`, split manifests, cache manifests, Modal call journals & logs, `budget-ledger.json`, dự đoán đã niêm phong + SHA-256 receipts, kết quả chấm `results.json`, xác minh độc lập `verification.json`, `workflow.md` và `hashes.json`. Văn bản OCR/markdown gốc giữ ngoài git (trên Modal Volume và `.cache/` cục bộ); chỉ commit manifest và mã băm SHA-256.
