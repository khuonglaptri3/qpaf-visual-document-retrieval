# Đặc tả thực nghiệm: Kiểm chứng router định tuyến Qwen và đo chi phí–độ trễ live toàn yêu cầu

**Ngày lập:** 2026-12-10  
**Nhánh làm việc:** `research/qpaf-router-live-20261210` (tách từ `research/qpaf-qarf-multiseed-20261209` @ `502df12`)  
**Thư mục nhiệm vụ:** `docs/reports/tasks/qpaf-router-live-20261210/`  
**Phạm vi:** Mục 4 trong checklist bảo vệ — (1) đo Qwen giúp hay hại từng câu và đối chiếu router theo khoảng cách điểm `top1 − top2` với chọn ngẫu nhiên cùng ngân sách trên cache Giai đoạn 1 (`$0` GPU), (2) khóa cùng quy trình chọn ngưỡng trên `965` câu `ViDoRe V3` Giai đoạn 1 cho `static` và `QPAF-SA`, và (3) đo live đầu–cuối `8` nhánh thực tế trên GPU L4 qua hai miền độc lập `vidore_v3_physics` và `vidore_v3_energy` (xuyên ngôn ngữ `EN→FR` và đổi miền, trần ngân sách cứng **`$3,50` USD**). Tuyệt đối không chỉnh sửa bất kỳ tệp nào trong `src/`, `docs/reports/tasks/qpaf-controlled-ablation-20261209/` hoặc `docs/reports/tasks/qpaf-qarf-multiseed-20261209/`.

---

## 1. Câu hỏi nghiên cứu và hai đầu ra tách biệt bắt buộc

Các kết quả lịch sử (`TEST-172` replay hậu nghiệm giảm `17,6%` lượt gọi khi chỉ giữ `Recall@1` nhưng còn `4,4%` khi thêm dung sai `nDCG@10` và `0%` khi yêu cầu đạt `nDCG@10` của static; live `Computer Science` trên 2 sách ghi nhận QPAF gọi `102` vs `98` và chậm hơn trung bình `101 ms/câu`) cho thấy chưa thể tuyên bố QPAF tiết kiệm chi phí nếu không kiểm chứng có kiểm soát trên dữ liệu độc lập nhiều tài liệu. Mục 4 trả lời ba câu hỏi sau:

1. **Hiệu quả thực của `Qwen3-Reranker-4B` và router margin (`$0` GPU trên cache Giai đoạn 1):** `Qwen3-Reranker-4B` cải thiện hay làm hại bao nhiêu câu ở từng bộ dữ liệu (`ViDoSeek val_clean`, `ViDoSeek test_clean`, `ViDoRe V3` 965 câu)? Router theo khoảng cách điểm `top1 − top2` có thực sự tốt hơn chọn ngẫu nhiên ở cùng ngân sách gọi Qwen hay không? Mức thay đổi tỷ lệ gọi khi chuyển ngưỡng `25%` từ `ViDoSeek val_clean` sang `ViDoRe V3` lớn đến đâu?
2. **Phép đo 1 — Chất lượng ở cùng số lượt gọi Qwen (tách riêng):** Trên hai tập live độc lập (`Physics`, `Energy` và gộp `Pooled`), khi ép `static` và `QPAF-SA` dùng **đúng cùng số lượt gọi Qwen cân bằng trong từng miền $d$ rồi mới gộp** ($B_d = \min(\text{calls}_{\text{static}, d}, \text{calls}_{\text{QPAF}, d})$ cho từng chính sách ngưỡng và lưới $B_d(f) = \lfloor f \cdot N_d \rfloor$ ở `25% / 50% / 75% / 100%`), chênh lệch ghép cặp `QPAF-SA − static` về `Hit@1` và `nDCG@10` (+ CI95 theo cụm tài liệu) là bao nhiêu, và cả hai đứng ở đâu so với chọn ngẫu nhiên dùng đúng cùng quota theo miền $B_d$? *(Phép đo này là replay từ logit của hai nhánh Qwen 100% đã lưu, đã đối chiếu khớp live trước bước niêm phong, tuyệt đối không gắn số đo độ trễ live.)*
3. **Phép đo 2 — Tỷ lệ gọi thực tế và độ trễ toàn yêu cầu dưới ngưỡng đã khóa (tách riêng):** Khi khóa ngưỡng trước trên `965` câu `ViDoRe V3` Giai đoạn 1 theo hai chính sách (`tau_tol` là **phép kiểm chính cho tuyên bố tiết kiệm**; `tau_25pct` để **đo độ dịch chuyển tỷ lệ gọi từ `EN→EN` sang `EN→FR`**), hai nhánh thực sự gọi bao nhiêu lượt Qwen, có giữ được dung sai **`−0,005 nDCG@10`** và **`−1,0 điểm % Hit@1`** so với mốc tham chiếu Qwen 100% hay không, và **độ trễ toàn yêu cầu live** (`mean`, `p50`, `p95` ms/câu, `GPU-giây / 1.000 câu`) của `QPAF-SA + router` có thực sự nhỏ hơn `static + router` theo bằng chứng ghép cặp hay không?

---

## 2. Dữ liệu, phạm vi xuyên ngôn ngữ `EN→FR`, allow-list và rà trùng

### 2.1. Tập phân tích offline & tập hiệu chỉnh ngưỡng (`$0` GPU — cache Giai đoạn 1)

Tái sử dụng 100% dữ liệu Stage-1 và logit `Qwen3-Reranker-4B` đã tính trong `.cache/controlled-ablation-20261209/` (`$0,00` GPU):
- **Tập development khóa ngưỡng live (`ViDoRe V3` Giai đoạn 1, `EN→EN`):** `hr` (`318` câu / `14` PDF / `6` cụm), `pharmaceuticals` (`364` câu / `52` PDF / `23` cụm), `industrial` (`283` câu / `27` PDF / `7` cụm) — tổng **`965` câu tiếng Anh / `93` PDF / `36` cụm tài liệu**, chấm `graded=True`. Toàn bộ `965` câu đã có đầy đủ điểm tầng 1 (`static`, `QPAF-SA`, `QPAF-v1`) và logit gốc `Qwen3-Reranker-4B` cho union top-20.
- **Tập replay & chẩn đoán trong miền (`ViDoSeek clean`):** `val_clean` (`171` câu / `43` PDF) và `test_clean` (`228` câu / `58` PDF / `58` cụm), dùng để đo phân bố Qwen giúp/hại, đối chứng ngẫu nhiên cùng ngân sách và tạo **hàng chẩn đoán chuyển ngưỡng `25%` từ `ViDoSeek val_clean` sang `ViDoRe V3`** (trên `965` câu Giai đoạn 1 và replay hậu mở trên `Physics`/`Energy`).

### 2.2. Hai tập live độc lập (`EN→FR` xuyên ngôn ngữ + đổi miền, pin SHA-1)

Hai miền `ViDoRe V3` hoàn toàn chưa từng mở nhãn hoặc dùng ở bất kỳ giai đoạn nào trước đó:

| Slug | Định danh Hugging Face | Revision SHA-1 pin (40 ký tự) | Ngôn ngữ tài liệu / câu hỏi | Nguồn văn bản tầng 1 | Tài liệu & trang trên manifest pin *(dự kiến kiểm toán)* | Câu EN dự kiến |
| --- | --- | --- | --- | --- | --- | ---: |
| `physics` | `vidore/vidore_v3_physics` | `a0de276f515acc044b72cae8de53a44bb5a8f1f5` | Tài liệu **tiếng Pháp** (`slides`) ← câu **tiếng Anh** (`EN→FR`) | Cột `markdown` gốc V3 | `42` PDF / `1.674` trang | `302` |
| `energy` | `vidore/vidore_v3_energy` | `caec06d3c73434d635f710f93bcd898331c59f20` | Tài liệu **tiếng Pháp** (`report`) ← câu **tiếng Anh** (`EN→FR`) | Cột `markdown` gốc V3 | `41` PDF / `2.225` trang *(dataset card ghi 42 tài liệu / 2.229 trang; lấy số chính thức từ manifest của revision pin)* | `308` |
| **Tổng (`Live Pooled`)** | **2 miền `ViDoRe V3` mới** | — | **`EN→FR` xuyên ngôn ngữ + đổi miền** | **Markdown gốc V3** | **`83` PDF / `3.899` trang** | **`610`** |

**Quy định phạm vi ngôn ngữ và trình bày bắt buộc:**
1. Cả `Physics` và `Energy` đều có **100% tài liệu gốc tiếng Pháp** (`doc_language = "french"`). Việc lọc câu hỏi tiếng Anh (`language.lower() in {"english", "en"}`) tạo nên một phép thử **truy xuất xuyên ngôn ngữ `EN→FR` đồng thời đổi miền** so với tập hiệu chỉnh `EN→EN` (`hr`, `pharmaceuticals`, `industrial`).
2. Giữ nguyên cột `markdown` gốc tiếng Pháp của V3 (không dịch máy, không OCR lại) để bảo toàn pipeline thống nhất với Giai đoạn 1 và Mục 3.
3. Mọi báo cáo kết quả bắt buộc trình bày **riêng từng miền (`physics` và `energy`)**, **gộp `Live Pooled`** và **trung bình đều `Macro-2`**, nêu tường minh **tỷ lệ gọi Qwen thực tế** và **số cụm tài liệu liên thông thực tế ($K_{\text{physics}}$, $K_{\text{energy}}$)** của từng miền, không gộp lẫn để che lấp khác biệt miền hoặc tính chất xuyên ngôn ngữ `EN→FR`.
4. Số tài liệu, số trang corpus và số câu hỏi chính thức trong toàn bộ bảng biểu lấy trực tiếp từ `evidence/live-queries-manifest.json` và `evidence/live-overlap-audit.json` trích xuất từ hai revision pin ở trên.

### 2.3. Cách ly 2 corpus, Allow-List chống rò rỉ và rà trùng trước khi chạy GPU

1. **Cách ly corpus tuyệt đối:** Câu hỏi của `physics` chỉ truy xuất kho trang `physics`; câu hỏi của `energy` chỉ truy xuất kho trang `energy`. Khi tổng hợp `Live Pooled`, gắn tiền tố `<slug>::<query_id>`, `<slug>::<corpus_id>`, `<slug>::<doc_id>` sau khi chạy và chấm riêng từng miền.
2. **Strict Schema Allow-List (`qrels_read = false` trước bước `open`):**
   - `queries` (khi lập manifest): chỉ đọc đúng 3 cột `{query_id, query, language}`. Loại bỏ hoàn toàn `answer`, `raw_answers`, `query_format`, `query_types`, `query_generator`, `query_generation_pipeline`, `source_type`, `query_type_for_generation` và mọi trường ngoài allow-list.
   - `corpus` (khi rà trùng và khi chạy worker live): chỉ đọc `{corpus_id, doc_id, markdown, image}`.
   - `documents_metadata` (chỉ đọc metadata ngôn ngữ/loại tài liệu nếu cần kiểm chứng manifest): không truyền vào worker live.
   - `qrels`: **tuyệt đối không tải hay đọc trước khi commit biên nhận niêm phong `live-predictions.seal.json`**. Khi `open` đọc đúng một lần, chỉ giữ đúng bộ ba `{query_id, corpus_id, score}` (loại hoàn toàn `content_type`, `bounding_boxes`).
3. **Kiểm toán chống trùng lặp trước khi chạy GPU (`audit_live_sets.py`):**
   - Đối chiếu `physics` và `energy` với nhau trên 3 lớp (`doc_id` chuẩn hóa, SHA-256 byte ảnh `image.bytes`, câu hỏi chuẩn hóa & token Jaccard `>= 0,85` cho câu `>= 4` token) và đối chiếu với mọi tập đã dùng trước đó (`ViDoSeek` 292 doc / `page_hashes.csv` 5.380 ảnh / 1.142 câu; Phase-1 `ViDoRe V3` 93 doc / 965 câu; Live `Computer Science` 2 doc / 215 câu; Mục 3 Confirmation 68 doc / 584 câu).
   - Quy tắc loại trùng tất định: va chạm với tập cũ → loại khỏi tập live mới; va chạm giữa `physics` và `energy` → loại khỏi **cả hai** tập live mới. Khóa danh sách câu $N_{\text{physics}}$, $N_{\text{energy}}$ vào `evidence/live-queries-manifest.json` trước khi gọi Modal GPU.
   - Quy tắc bảo toàn mẫu số khi mở `qrels`: giữ nguyên 100% mẫu số $N_d$ đã niêm phong và giữ nguyên toàn bộ `qrels` dương gốc khi tính `IDCG` (không tự xóa câu hay thu nhỏ mẫu số nếu có trang bị loại hoặc câu không có nhãn dương; ghi tường minh `queries_affected_by_doc_exclusion` và `queries_without_positive`, kèm bảng độ nhạy `answerable_unaffected_queries` nếu các bộ đếm này `> 0`).

---

## 3. Mô hình đóng băng, công thức xếp hạng và quy trình khóa ngưỡng margin

### 3.1. Mô hình, kênh truy xuất và công thức trộn điểm thống nhất với Giai đoạn 1

Khóa cố định toàn bộ trọng số mô hình và siêu tham số từ `docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/frozen-policy.json` (SHA-256 `9114991a0a5a7ebd9e606cb8d57d339f3780b5c2d5eaac586e55209dc3c7c7a0`, nhánh `transfer` đã dùng trên 965 câu `ViDoRe V3` Giai đoạn 1):
- **Ba kênh truy xuất tầng 1:**
  - `BM25` (`k1=1,5`, `b=0,75`, tách token `\w+` lowercase trên cột `markdown` gốc).
  - `BGE-M3` (`BAAI/bge-m3` @ `5617a9f61b028005a4858fdac845db406aefb181`, `fp16`, `max_seq_length=8192`, chuẩn hóa L2).
  - `ColQwen2.5` (`vidore/colqwen2.5-v0.2` @ `dcbe8d9cede518bce830488364ba0e40c873645b` trên `vidore/colqwen2.5-base` @ `92908120384b7a2110c5beda3ab29cbdb2c08e49`, `bf16`, `max_pixels=200704`, `min_pixels=3136`, `query_prefix="Query: "`, thumbnail `(1024, 1024)`).
- **Hợp ứng viên & chuẩn hóa:** lấy `top-200` mỗi kênh (tối đa `600` trang/câu, sắp theo UTF-8 `corpus_id` tăng dần), chuẩn hóa min-max theo từng câu và từng kênh về `[0, 1]` (kênh hằng số ánh xạ về `0,0`).
- **Hai bộ gộp điểm so sánh chính (live & offline):**
  - `static`: trọng số cố định `[0,0; 0,1; 0,9]` (`BM25=0,0`, `BGE-M3=0,1`, `ColQwen2.5=0,9`).
  - `qpaf_sa`: `LabGate(anchor=[0,0; 0,1; 0,9], granularity="page", hidden=0, epsilon=1e-6)` với `state_dict` `transfer.state_dicts.qpaf_sa` (13 đặc trưng `qpaf13_v1`, `query_length_cap=64`, tính `float64`).
  - *(Nhánh phụ chỉ chạy offline `$0` GPU trên cache Giai đoạn 1: `qpaf_v1` `transfer.state_dicts.qpaf_v1`.)*
- **Reranker tầng 2 & công thức trộn F9/Giai đoạn 1:**
  - `Qwen/Qwen3-Reranker-4B` @ `22e683669bc0f0bd69640a1354a6d0aebcfeede5`, `bf16`, `max_length=1024`, `batch_size=4`, đúng mẫu prompt Giai đoạn 1 (`prompt_sha256 = 8011f489671bc8d9b2f41df788c3f1635754dddcc6a7fc31a26168406fb5c70c`), chấm `top_k = 20` trang đứng đầu của chính nhánh đang chạy (`own top-20`).
  - Công thức trộn toàn pool (`score_full_pool`, giống hệt Giai đoạn 1 để khớp `<= 1e-12` giữa tập dev 965 câu và worker live): với hệ số trộn khóa **`λ = 0,8`**:
    $$\text{score}_{\text{top20}} = 2{,}0 + (1 - 0{,}8)\,\operatorname{minmax}(s_{\text{base}}[\text{top20}]) + 0{,}8\,\operatorname{minmax}(s_{\text{qwen}}[\text{top20}])$$
    các trang ngoài `top-20` giữ nguyên điểm $s_{\text{base}} \in [0, 1]$, phá hòa tất định theo điểm giảm dần rồi UTF-8 `corpus_id` tăng dần.

### 3.2. Định nghĩa margin và quy tắc tìm ngưỡng khi hòa trên `965` câu `ViDoRe V3` dev

Với mỗi nhánh $a \in \{\text{static}, \text{qpaf\_sa}\}$ và từng câu hỏi $q$:
- Sắp thứ tự tầng 1 $p_{(1)}, p_{(2)}, \dots$ theo điểm $s_{\text{base}, a}(q, p)$ giảm dần (phá hòa UTF-8 `corpus_id` tăng dần).
- Khoảng cách điểm dẫn đầu (margin):
  $$g_a(q) = \begin{cases} s_{\text{base}, a}(q, p_{(1)}) - s_{\text{base}, a}(q, p_{(2)}) & \text{nếu có } \ge 2 \text{ ứng viên} \\ 0{,}0 & \text{ngược lại} \end{cases}$$
- **Quy tắc định tuyến:** gọi `Qwen3-Reranker-4B` khi và chỉ khi **`g_a(q) < tau`** (bất đẳng thức nghiêm ngặt).

**Liệt kê toàn bộ ngưỡng khả thi hữu hạn (tránh `NaN`/`Inf` và xử lý chính xác trường hợp margin hòa):**
Gọi $v_1 < v_2 < \dots < v_m$ là các giá trị margin **phân biệt** sắp tăng dần của nhánh $a$ trên `965` câu `ViDoRe V3` dev. Tập toàn bộ `m + 1` ngưỡng hữu hạn tạo ra mọi tập con câu được định tuyến khả thi dưới quy tắc `g_a(q) < tau` là:
- $\tau_0 = v_1 - 1{,}0$ → định tuyến $k_0 = 0$ câu (`0,00%`).
- Với $j = 1, \dots, m - 1$: đặt $\tau_j = \frac{1}{2}(v_j + v_{j+1})$; nếu do làm tròn IEEE-754 mà $\tau_j \le v_j$ thì đặt $\tau_j = \operatorname{nextafter}(v_j, +\infty)$ (bảo đảm $v_j < \tau_j \le v_{j+1}$, nên `g_a(q) < tau_j` chọn đúng tập $\{q : g_a(q) \le v_j\}$ với số câu $k_j$).
- $\tau_m = v_m + 1{,}0$ → định tuyến $k_m = 965$ câu (`100,00%` — **mốc tham chiếu Qwen 100%**).

Áp dụng **cùng một quy trình đối xứng** cho cả `static` và `qpaf_sa` để khóa hai chính sách vào `evidence/frozen-policy.json`:

1. **`tau_25pct` (mốc hiệu chỉnh `25%` — đo dịch chuyển tỷ lệ gọi từ `EN→EN` sang `EN→FR`):**
   - Mục tiêu danh định: $k^* = \lfloor 0{,}25 \times 965 \rfloor = 241$ câu (`24,97%`).
   - Duyệt toàn bộ `m + 1` ngưỡng khả thi $\tau_j$: chọn $\tau_j$ làm cực tiểu $|k_j - 241|$; nếu tồn tại hai mức khả thi hòa nhau cùng khoảng cách $|k_j - 241|$, **ưu tiên mức ít lượt gọi hơn (chọn $k_j$ nhỏ hơn)**.
2. **`tau_tol` (phép kiểm chính cho tuyên bố tiết kiệm dưới dung sai chất lượng):**
   - Gọi $\text{nDCG}_{100}(a)$ và $\text{Hit1}_{100}(a)$ là `nDCG@10` (`graded=True`) và `Hit@1` của chính nhánh $a$ khi gọi `Qwen3-Reranker-4B` trên 100% `965` câu dev (**mốc tham chiếu Qwen 100%**, không gọi là “trần chất lượng” vì gọi thêm Qwen có thể làm giảm chất lượng ở một số câu hoặc một số điểm ngân sách).
   - Duyệt **toàn bộ** `m + 1` ngưỡng khả thi $\tau_0, \dots, \tau_m$ trên `965` câu dev (không dừng sớm vì đường cong chất lượng theo số lượt gọi có thể không đơn điệu), lọc tất cả $\tau_j$ thỏa mãn đồng thời hai dung sai:
     $$\text{nDCG@10}(\tau_j) \ge \text{nDCG}_{100}(a) - 0{,}005 \quad\land\quad \text{Hit@1}(\tau_j) \ge \text{Hit1}_{100}(a) - 0{,}01$$
   - Trong tập thỏa mãn (luôn khác rỗng vì ít nhất $\tau_m$ thỏa mãn với $k_m = 965$), chọn ngưỡng khả thi có **số lượt gọi $k_j$ nhỏ nhất**.
3. **`tau_val_clean_25pct` (hàng chẩn đoán chuyển ngưỡng `ViDoSeek → ViDoRe`, chỉ dùng cho replay `$0` GPU):**
   - Áp dụng đúng quy tắc phá hòa của `tau_25pct` trên `171` câu `ViDoSeek val_clean` ($k^* = \lfloor 0{,}25 \times 171 \rfloor = 42$) cho `static` và `qpaf_sa`: (i) dùng bộ `clean` Giai đoạn 1 cho phân tích nội miền trên `val_clean`/`test_clean`, và (ii) dùng đúng bộ `transfer` (cùng checkpoint với nhánh live) chấm trên `171` câu `val_clean` từ `raw_scores.parquet` (đối chiếu thêm ngưỡng `transfer.router_thresholds_25pct` đã lưu trong `frozen-policy.json` Giai đoạn 1) để replay chuyển ngưỡng sang `ViDoRe V3` 965 câu và `Physics`/`Energy` một cách đồng nhất mô hình.

---

## 4. Phân tích offline trên cache Giai đoạn 1 (`$0` GPU)

Chạy bằng `router_engine.py analyze-offline` (hoàn toàn cục bộ, `$0,00` GPU) trên cả ba tập cache Giai đoạn 1 (`ViDoSeek val_clean` 171q, `ViDoSeek test_clean` 228q, `ViDoRe V3` Giai đoạn 1 965q; báo cả `static`, `QPAF-SA` và nhánh phụ `QPAF-v1`):

1. **Phân bố Qwen giúp hay hại từng câu:** Với từng câu $q$ và từng nhánh $a$, tính $\Delta_{\text{qwen}}(q) = m(a{+}\text{Qwen}_{100}, q) - m(a_0, q)$ cho `nDCG@10` và `Hit@1`; báo số lượng và tỷ lệ câu **tăng (`helped`: $\Delta > 10^{-12}$)**, **không đổi (`unchanged`: $|\Delta| \le 10^{-12}$)**, **giảm (`hurt`: $\Delta < -10^{-12}$)**, mức tăng/giảm trung bình có điều kiện và mức tăng ròng.
2. **Đối chứng margin router vs chọn ngẫu nhiên cùng ngân sách:**
   - Với mọi mốc ngân sách $B \in \{0, \dots, N\}$ (và các điểm đại diện `0%, 10%, 25%, 50%, 75%, 90%, 100%` cộng điểm $k_{\text{tol}}$), tính đồng thời:
     - Chất lượng thực tế của margin router (`gap < tau` hoặc xếp hạng theo `(gap, query_id)` khi chốt đúng $B$ câu — báo rõ cả đường cong khả thi lẫn đường cong ghép đúng ngân sách $B$).
     - **Kỳ vọng giải tích chính xác của chọn ngẫu nhiên đều $B/N$ câu:** $\mathbb{E}[m_{\text{rand}}(B)] = \bar{m}_0 + \frac{B}{N}(\bar{m}_{100} - \bar{m}_0)$.
     - **Phân bố Monte Carlo `1.000` lượt chọn ngẫu nhiên (`seed = 20261209`)** (p5 / trung bình / p95) và **CI95 bootstrap theo cụm tài liệu** của hiệu số `margin(B) − E[random(B)]`.
     - Diện tích vượt ngẫu nhiên chuẩn hóa (**`AURC_vs_random`**): $\frac{1}{N+1}\sum_{B=0}^{N} \bigl(m_{\text{margin}}(B) - \mathbb{E}[m_{\text{rand}}(B)]\bigr)$ để định lượng gọn khả năng xếp hạng ưu tiên câu hỏi của tín hiệu margin.
3. **Chẩn đoán chuyển ngưỡng `ViDoSeek → ViDoRe`:** Đo tỷ lệ gọi thực tế và chất lượng khi áp dụng `tau_val_clean_25pct` sang `965` câu `ViDoRe V3` Giai đoạn 1 (và sau đó replay trên `Physics`/`Energy` từ logit 100% đã lưu).
4. **Chẩn đoán offline router hiệu chỉnh theo lợi ích quan sát $\Delta_{\text{qwen}}(q)$ (`$0` GPU):** Dùng đánh giá chéo theo miền (**leave-one-domain-out** trên 3 miền `hr`, `pharmaceuticals`, `industrial` của `ViDoRe V3` Giai đoạn 1): huấn luyện bộ hồi quy Ridge chuẩn hóa (không chạm nhãn miền giữ lại) dự đoán lợi ích quan sát $\Delta_{\text{qwen}}^{\text{nDCG@10}}(q)$ từ các đặc trưng tầng 1 không nhãn (`gap_fused`, 3 channel gaps, 3 max channel scores, trung bình 3 disagreement trên top-20, độ dài câu hỏi chuẩn hóa) để kiểm tra chẩn đoán xem có tín hiệu dự báo lợi ích Qwen mạnh hơn `gap` đơn thuần hay không. Nhánh chẩn đoán này **chỉ chạy offline `$0` GPU**, không đưa thêm nhánh vào lượt live L4.

---

## 5. Giao thức đo live toàn yêu cầu trên Modal GPU L4 (8 nhánh, trần `$3,50` USD)

### 5.1. Đúng 8 nhánh live được bấm giờ trọn đường xử lý

Trên mỗi tập live (`physics` và `energy`), worker L4 `modal_live_router.py` chạy đúng **8 nhánh live**:

| # | Tên nhánh (`arm`) | Gate tầng 1 | Quy tắc gọi `Qwen3-Reranker-4B` | Vai trò khoa học |
| --- | --- | --- | --- | --- |
| 1 | `static_0` | `static` `[0,0; 0,1; 0,9]` | Không gọi (`0%`) | Mốc gốc không Qwen (static) |
| 2 | `qpaf_sa_0` | `QPAF-SA` (`transfer`) | Không gọi (`0%`) | Mốc gốc không Qwen (QPAF-SA) |
| 3 | `static_router_25pct` | `static` | `gap < tau_25pct["static"]` | Đo dịch chuyển tỷ lệ gọi `EN→EN` → `EN→FR` |
| 4 | `qpaf_sa_router_25pct` | `QPAF-SA` | `gap < tau_25pct["qpaf_sa"]` | Đo dịch chuyển tỷ lệ gọi `EN→EN` → `EN→FR` |
| 5 | `static_router_tol` | `static` | `gap < tau_tol["static"]` | **Nhánh chính kiểm chứng tiết kiệm & độ trễ** |
| 6 | `qpaf_sa_router_tol` | `QPAF-SA` | `gap < tau_tol["qpaf_sa"]` | **Nhánh chính kiểm chứng tiết kiệm & độ trễ** |
| 7 | `static_100` | `static` | Luôn gọi (`100%`) | Mốc tham chiếu Qwen 100% + lưu logit cho replay |
| 8 | `qpaf_sa_100` | `QPAF-SA` | Luôn gọi (`100%`) | Mốc tham chiếu Qwen 100% + lưu logit cho replay |

### 5.2. Kỷ luật đo độ trễ sạch, tách biệt hoàn toàn live vs replay

1. **Dùng chung phần nạp/chỉ mục offline, đo lại trọn đường online cho từng nhánh:**
   - Trong mỗi container L4 đã nạp sẵn mô hình (`BGE-M3`, `ColQwen2.5`, `Qwen3-Reranker-4B`, `QPAF-SA`) và lập sẵn chỉ mục trang (`BM25`, `dense_index`, `visual_index`), ghi nhận và báo cáo tách riêng `offline_seconds`: `load_corpus_and_bm25`, `load_models`, `encode_page_index`, `warmup`.
   - Trong vòng đo **warm**, với mỗi yêu cầu `(query_id, arm)` thuộc **8 nhánh live**, nhánh đó **phải tự chạy lại trọn đường xử lý từ chuỗi câu hỏi thô đến thứ hạng top-20 cuối cùng**: `BM25.search(query)` → mã hóa câu hỏi `BGE-M3` + nhân ma trận `dense_index` → mã hóa câu hỏi `ColQwen2.5` + `MaxSim` trên `visual_index` → `candidate_union(depth=200)` → chuẩn hóa min-max + tính điểm `static` hoặc `qpaf13_v1` + `LabGate` → tính `gap` và kiểm tra ngưỡng → gọi `Qwen3-Reranker-4B` trên `top-20` (nếu định tuyến) → trộn `score_full_pool(λ=0,8)` và xuất danh sách `top-20`. Tuyệt đối **không chia sẻ hay tái sử dụng điểm Stage-1 giữa các nhánh** bên trong lượt bấm giờ!
   - Trước khi bắt đầu và ngay khi kết thúc mỗi yêu cầu, gọi `torch.cuda.synchronize()` rồi ghi `ms = (perf_counter() - t0) * 1000`.
   - **Cân bằng thứ tự cả vị trí lẫn nhánh đứng liền trước (Williams Digram-Balanced Latin Square `8×8`, không dùng xoay vòng đơn giản):** Do xoay vòng `ARMS[i % 8:] + ARMS[:i % 8]` cân bằng vị trí nhưng gần như luôn giữ cố định cặp nhánh liền nhau (khiến một nhánh liên tục chạy ngay sau nhánh gọi Qwen 100%), worker sử dụng **lịch đối trọng Williams `8×8`** (mỗi khối 8 câu bảo đảm mọi nhánh đứng ở mọi vị trí `0..7` đúng 1 lần **và** mọi cặp thứ tự `(nhánh đứng trước → nhánh kế tiếp)` xuất hiện đúng 1 lần), kết hợp hoán vị thứ tự các hàng trong từng khối bằng seed cố định `20261210`. **Lưu lại danh sách thứ tự thực tế `arm_order` theo từng câu (cùng `position_in_query` và `predecessor_arm`)** vào tệp đầu ra live để kiểm chứng cân bằng trước khi mở nhãn.
2. **Lưu logit từ hai nhánh Qwen 100% và kiểm tra replay khớp live TRƯỚC khi niêm phong (`qrels_read = false`):**
   - Chỉ sau khi đã dừng đồng hồ `ms` cho yêu cầu `static_100` và `qpaf_sa_100`, lưu kèm danh sách `stage1_top20_ids`, `stage1_top20_scores`, `qwen_top20_logits` (tối đa 20 số thực hữu hạn đã có sẵn trong RAM) vào payload cục bộ (`.cache/qpaf-router-live-20261210/live/`, được băm SHA-256 niêm phong trước mở nhãn, không commit vào git).
   - **Kiểm tra đối chiếu replay–live bắt buộc NGAY TRƯỚC bước `seal` (hoàn toàn không đọc `qrels`):** từ đầu ra đã lưu của 8 nhánh, `router_engine.py seal` thực hiện hai lớp kiểm chứng riêng cho từng câu và từng ngưỡng (`tau_25pct`, `tau_tol`, cả `static` lẫn `qpaf_sa`):
     - *Lớp 1 — Tái tính từ cùng bộ logit (`<= 1e-12`):* tính lại `score_full_pool(λ=0,8)` từ `stage1_top20_scores` và `qwen_top20_logits` của chính nhánh `static_100` / `qpaf_sa_100` phải khớp điểm cuối và thứ tự trang với sai số `<= 1e-12` (lệch vượt `1e-12` là lỗi cứng, dừng niêm phong).
     - *Lớp 2 — Đối chiếu giữa các lượt suy luận `bf16` độc lập (`*_router_*` live vs replay từ `*_0` + `*_100`):* đối chiếu trực tiếp (i) độ lệch `gap` (`max_abs_gap_diff`), (ii) **quyết định gọi Qwen từng câu** (`routed_live == routed_replay`), và (iii) **danh sách trang top-20 theo đúng thứ tự** (`ranked_live == ranked_replay`).
     - *Quy tắc xử lý khóa trước khi xảy ra lệch ở các lượt `bf16` độc lập:*
       - Nếu phát hiện sai lệch lỗi hệ thống (`max_abs_gap_diff > 1e-3` hoặc tỷ lệ lệch quyết định gọi Qwen `> 1%` số câu), `seal` **từ chối niêm phong** để điều tra nguyên nhân trước khi mở nhãn.
       - Nếu có lệch nhỏ trong ngưỡng `bf16` (`routing_mismatches > 0` hoặc `top20_order_mismatches > 0`), ghi rõ toàn bộ số lượng, tỷ lệ và danh sách `query_id` lệch vào `live-predictions.seal.json` và gắn cờ **`replay_exact_policy_match: false`** (khi đó không coi replay là tái hiện tuyệt đối chính sách live). **Các nhánh đo live thực tế luôn là nguồn duy nhất có hiệu lực cho mọi kết luận về ngưỡng khóa (`tau_tol`, `tau_25pct`)**, đồng thời khi mở nhãn phải báo thêm chênh lệch độ nhạy `|ΔnDCG@10|` và `|ΔHit@1|` giữa bản live và bản replay tại đúng ngưỡng khóa.
   - Các logit đã lưu dùng riêng cho phần **replay offline** trên `Physics` & `Energy`: (i) chất lượng ở cùng số lượt gọi Qwen cân bằng theo miền, (ii) đối chứng chọn ngẫu nhiên cùng ngân sách theo miền, và (iii) hàng chẩn đoán chuyển ngưỡng `tau_val_clean_25pct` từ `ViDoSeek`.
   - **Quy tắc nhãn độ trễ bất di bất dịch:** Chỉ gắn số đo độ trễ live (`mean`, `p50`, `p95`, `GPU-giây / 1.000 câu`) cho **đúng 8 nhánh thực sự được bấm giờ** ở §5.1. Mọi bảng replay cùng ngân sách, chọn ngẫu nhiên hoặc chuyển ngưỡng `ViDoSeek` phải ghi rõ `Độ trễ live: không áp dụng (replay)`.
3. **Cơ chế giữ chỗ ngân sách (escrow) cho cả shard đang chạy, đối soát timeout/hủy và tách hai loại chi phí GPU (trần cứng `$3,50` USD):**
   - Chạy tuần tự từng miền (`physics` trước, đối soát hoàn toàn sổ cái `budget-ledger.json`, sau đó mới giữ chỗ và chạy `energy`), mỗi miền chia **`3` shard câu hỏi xen kẽ** (`queries[s::3]`, `retries=0`, tổng `6` container L4). Toàn bộ 8 nhánh của một câu hỏi luôn chạy trong **cùng một container L4**, bảo đảm hiệu độ trễ ghép cặp $\Delta t(q)$ loại trừ sai khác giữa các container/GPU.
   - **Đặt hạn mức thời gian mỗi shard & giữ chỗ trước khi `spawn`:** Đặt `shard_timeout_seconds = 2400` (`40` phút) và đệm chi phí ngoài cửa sổ thực thi `overhead_buffer_seconds = 120` mỗi shard (bao gồm khởi tạo/dọn container Modal và thời gian GPU ngoài hàm chính). Mức giữ chỗ tối đa mỗi shard là `(2400 + 120) × $0,000206 = $0,51912` (`$1,55736` cho `3` shard/miền; tổng giữ chỗ xấu nhất cho cả `6` shard = **`$3,11472 < $3,50000`**, giữ biên an toàn **`$0,38528`**).
   - **Quy trình ghi sổ cái giữ chỗ & đối soát (`evidence/budget-ledger.json`):**
     1. *Trước khi gửi bất kỳ job nào trong miền:* tính `projected_total = actual_reconciled_usd + active_reserved_usd + new_batch_reservation_usd`; từ chối `spawn` nếu `projected_total > $3,50`. Ghi ngay bản ghi `status = "reserved"` (kèm `reserved_seconds = timeout_s + overhead_buffer_s`, `reserved_usd`, `app_id`, `function_call_id`) cho từng shard trước/ngay khi khởi chạy.
     2. *Khi shard hoàn tất bình thường:* đối soát về `status = "completed"` với `billed_gpu_seconds = max(container_wall_seconds, local_invocation_wall_seconds)` (tính trọn từ lúc khởi tạo đến lúc thoát container để không đếm thiếu phần ngoài cửa sổ warm) và giải phóng phần giữ chỗ dư.
     3. *Khi shard timeout, lỗi hoặc bị hủy:* đối soát về `status = "timeout_or_cancelled"` và **tính đủ 100% mức giữ chỗ xấu nhất `reserved_seconds = timeout_s + overhead_buffer_s`** (không bao giờ xóa trắng chi phí của shard lỗi/timeout).
   - **Tách báo cáo hai loại chi phí GPU độc lập:**
     - *(a) Tổng chi phí GPU của cả thí nghiệm:* tổng `billed_gpu_seconds` và `billed_usd` của toàn bộ `6` container (bao gồm tải/lập chỉ mục, warm-up, khởi tạo/dọn container và mọi shard timeout/hủy nếu có) đối chiếu trực tiếp với trần cứng **`$3,50` USD** trong `evidence/budget-ledger.json`.
     - *(b) Chi phí vận hành L4 ước tính trên `1.000` câu theo từng nhánh (`L4 USD / 1.000 câu` & `GPU-giây / 1.000 câu`):* tính riêng từ độ trễ warm trung bình đo được của từng nhánh trong 8 nhánh live (`mean_ms × $0,000206`), trình bày tách biệt hoàn toàn với chi phí dựng chỉ mục offline (`offline_seconds`) và tổng chi phí chạy thí nghiệm.
   - **Bản bổ sung vận hành (2026-12-10, được người dùng phê duyệt):**
     - Với trần ban đầu `$3,50` USD và `shard_timeout_seconds = 2400`, miền `physics` (`3` shard) hoàn tất hợp lệ với chi phí `$0,8902` (`$0,890158`), trong khi lượt thử `energy` #1 (`ap-GReYxTakBUylrisxw9qTeo`, văn bản báo cáo tiếng Pháp dài gấp ~`4,7×`) đã chạy tới `query 80/103` trước khi chạm ngưỡng `2400s` (đối soát đầy đủ `$1,5574` [`$1,55736`] escrow cho `3` shard timeout; tổng tích lũy `$2,4475 / $3,50`).
     - Người dùng đã phê duyệt nâng trần cứng lên **`CAP_USD = 4,80` USD** và **`SHARD_TIMEOUT_SECONDS = 3600` giây** (`reserved = 3720s = $0,76632`/shard, `3` shard = `$2,29896` escrow; tổng dự phóng xấu nhất `$2,4475 + $2,2990 = $4,7465 <= $4,80`) để chạy lại duy nhất miền `energy` (`--shards 3`) theo đúng giao thức `8` nhánh Williams `8×8`, giữ nguyên 100% `frozen-policy.json`, `live-queries-manifest.json` và `physics_predictions.json`.
     - Toàn bộ biên nhận timeout của lượt thử #1 được bảo lưu nguyên vẹn tại `evidence/live-energy-attempt1-timeout.{calls.json,log}`, và toàn bộ `9` bản ghi container (`3` `physics` + `3` `energy` lượt #1 + `3` `energy` lượt #2) được giữ đầy đủ trong `evidence/budget-ledger.json` để kiểm toán xuyên suốt (nâng tổng số container trong phần (a) từ `6` lên `9` so với trần mới `$4,80` USD).

---

## 6. Thống kê cụm tài liệu, cảnh báo $K_d = 1$ và ma trận kết luận khóa trước

### 6.1. Dựng cụm liên thông và quy tắc cảnh báo $K_d = 1$

- Trong từng miền $d \in \{\text{physics}, \text{energy}\}$, dựng đồ thị hai phía `(query_id, positive_doc_id)` từ `qrels` (`score > 0`) và `page_to_doc` để tìm số thành phần liên thông thực tế **$K_{\text{physics}}$** và **$K_{\text{energy}}$** (câu không có nhãn dương, nếu có, tạo cụm dự phòng riêng theo `query_id` để giữ nguyên mẫu số $N_d$).
- **Báo cáo tường minh song song số PDF và số cụm liên thông:** luôn in cạnh nhau `(số PDF manifest, số cụm liên thông K_d)` vì câu hỏi đa tài liệu có thể nối nhiều PDF thành rất ít cụm (số PDF và số cụm bootstrap có thể chênh lệch lớn).
- **Bootstrap phân tầng theo cụm (`10.000` lượt, `seed = 20261209`):** trong mỗi lượt lấy mẫu lại, rút có hoàn lại $K_{\text{physics}}$ cụm trong `physics` và $K_{\text{energy}}$ cụm trong `energy` độc lập, tính trung bình theo kích thước cụm từng miền $\hat{\mu}_d^{(b)}$, rồi tổng hợp:
  - **`Live Pooled` (chính):** giữ cố định trọng số quy mô khóa $w_d = N_d / (N_{\text{physics}} + N_{\text{energy}})$, $\hat{\mu}_{\text{pooled}}^{(b)} = w_{\text{physics}}\hat{\mu}_{\text{physics}}^{(b)} + w_{\text{energy}}\hat{\mu}_{\text{energy}}^{(b)}$.
  - **`Macro-2` (độ nhạy bắt buộc):** $\hat{\mu}_{\text{macro2}}^{(b)} = \frac{1}{2}(\hat{\mu}_{\text{physics}}^{(b)} + \hat{\mu}_{\text{energy}}^{(b)})$.
  - **Tách riêng từng miền:** báo cáo đầy đủ `physics` và `energy` độc lập.
- **Quy tắc diễn giải bắt buộc khi một miền chỉ có đúng 1 cụm ($K_d = 1$):**
  1. Nếu một miền $d$ có $K_d = 1$, miền đó có đóng góp phương sai bootstrap bằng `0,0` (`<d>_variance_contribution = 0.0`) và cờ `pooled_ci_conditional_on_single_cluster_domains` ghi rõ tên miền $d$. Mọi bảng `Live Pooled` phải ghi rõ **CI95 pooled có điều kiện trên cụm duy nhất đã quan sát ở miền $d$**.
  2. Để xác nhận kết luận lặp lại qua tài liệu mới (`CALL_SAVING_CONFIRMED` hoặc `LIVE_LATENCY_FASTER_CONFIRMED`), yêu cầu **miền còn lại ($K_{\text{other}} > 1$) cũng đồng thời đạt đúng tiêu chí đã khóa**; nếu chỉ `Live Pooled` đạt có điều kiện còn miền $K_{\text{other}} > 1$ không đạt, hạ trạng thái xuống **`CONDITIONAL_ON_SINGLE_CLUSTER_DOMAIN`** và không khẳng định tổng quát hóa xuyên tài liệu.
  3. Nếu **cả hai miền** đều có $K_{\text{physics}} = K_{\text{energy}} = 1$, gắn trạng thái **`DEGENERATE_CLUSTERS_NO_VARIANCE`** (phương sai cụm bằng `0,0`, không ra kết luận xác nhận theo cụm; chỉ báo ước lượng điểm kèm độ nhạy bootstrap theo câu được gắn nhãn rõ *unclustered sensitivity only*).

### 6.2. Ma trận kết luận hai lớp cho tuyên bố tiết kiệm và độ trễ (phép kiểm chính: `tau_tol`)

Dung sai chất lượng đã khóa trước trên cả hai chỉ số: **`tol_ndcg10 = −0,005`** và **`tol_hit1 = −0,01` (`−1,0 điểm %`)**. Toàn bộ CI95 dưới đây là CI95 bootstrap cụm phân tầng (`10.000` lượt, `seed = 20261209`):

1. **Lớp 1 — Kiểm tra tự giữ chất lượng so với mốc Qwen 100% của chính từng nhánh:**
   - Với từng nhánh $a \in \{\text{static}, \text{qpaf\_sa}\}$:
     $$\text{SelfRetain}(a) \iff \text{CI95}_{\text{lower}}\bigl(\text{nDCG@10}(a_{\text{tol}}) - \text{nDCG@10}(a_{100})\bigr) > -0{,}005 \;\land\; \text{CI95}_{\text{lower}}\bigl(\text{Hit@1}(a_{\text{tol}}) - \text{Hit@1}(a_{100})\bigr) > -0{,}01$$
   - *(Báo kèm trạng thái đạt dung sai theo ước lượng điểm để minh bạch nếu khoảng tin cậy rộng nhưng điểm ước lượng đạt.)*
2. **Lớp 2 — Kiểm tra chênh lệch chất lượng trực tiếp giữa hai router (`QPAF-SA − static`):**
   $$\text{DirectNI} \iff \text{CI95}_{\text{lower}}\bigl(\text{nDCG@10}(\text{qpaf\_sa}_{\text{tol}}) - \text{nDCG@10}(\text{static}_{\text{tol}})\bigr) > -0{,}005 \;\land\; \text{CI95}_{\text{lower}}\bigl(\text{Hit@1}(\text{qpaf\_sa}_{\text{tol}}) - \text{Hit@1}(\text{static}_{\text{tol}})\bigr) > -0{,}01$$
3. **Lớp 3 — Kiểm tra giảm tỷ lệ gọi Qwen thực tế:**
   - Với biến chỉ báo nhị phân $r_a(q) \in \{0, 1\}$ (nhánh $a$ có gọi Qwen ở câu $q$ hay không), định nghĩa $\Delta r(q) = r_{\text{qpaf\_sa}_{\text{tol}}}(q) - r_{\text{static}_{\text{tol}}}(q)$:
     $$\text{CallsReduced} \iff \text{CI95}_{\text{upper}}\bigl(\overline{\Delta r}\bigr) < 0{,}0$$
4. **Phán quyết tuyên bố tiết kiệm lượt gọi Qwen (`call_saving_verdict` trên `tau_tol`):**
   - **`CALL_SAVING_CONFIRMED`:** khi và chỉ khi $\text{SelfRetain}(\text{static}) \land \text{SelfRetain}(\text{qpaf\_sa}) \land \text{DirectNI} \land \text{CallsReduced}$ đều `True` trên `Live Pooled` (và trên miền $K > 1$ nếu miền kia có $K = 1$; nếu chỉ `Live Pooled` đạt có điều kiện thì hạ xuống **`CONDITIONAL_ON_SINGLE_CLUSTER_DOMAIN`**).
   - **`CALL_SAVING_NOT_CONFIRMED`:** khi bất kỳ điều kiện nào trong 4 điều kiện trên không đạt (ghi rõ boolean chi tiết từng điều kiện trong `live-results.json`).
5. **Phán quyết tách biệt cho độ trễ toàn yêu cầu live (`live_latency_verdict` trên `tau_tol`):**
   - Với thời gian warm ghép cặp của từng câu $\Delta t(q) = t(\text{qpaf\_sa}_{\text{tol}}, q) - t(\text{static}_{\text{tol}}, q)$ (đơn vị `ms`, chạy trên cùng container L4), tính bootstrap cụm phân tầng `10.000` lượt:
     $$\text{LatencyFaster} \iff \text{CI95}_{\text{upper}}\bigl(\overline{\Delta t}\bigr) < 0{,}0$$
   - **`LIVE_LATENCY_FASTER_CONFIRMED`:** khi và chỉ khi $\text{SelfRetain}(\text{static}) \land \text{SelfRetain}(\text{qpaf\_sa}) \land \text{DirectNI} \land \text{LatencyFaster}$ đều `True` (cùng quy tắc bảo vệ $K_d = 1$ như trên).
   - **`LIVE_LATENCY_FASTER_NOT_CONFIRMED`:** khi điều kiện trên không đạt (báo riêng cờ mô tả `raw_latency_faster` cho riêng điều kiện $\text{LatencyFaster}$ để tách bạch tốc độ thuần khỏi điều kiện chất lượng).
   - **Không bao giờ suy diễn “nhanh hơn” chỉ từ việc gọi ít lượt Qwen hơn:** chỉ kết luận nhanh hơn khi có bằng chứng trực tiếp từ chênh lệch độ trễ live ghép cặp $\Delta t(q)$.
6. **Báo cáo tách biệt cho `tau_25pct` (so với tỷ lệ thực đạt trên dev) và phép đo cùng số lượt gọi Qwen cân bằng trong từng miền trước khi gộp:**
   - **Độ dịch chuyển tỷ lệ gọi ở `tau_25pct`:** Vì margin hòa trên tập dev có thể khiến tỷ lệ gọi thực đạt trên `965` câu dev khác `25,00%`, mốc tính độ dịch chuyển `EN→EN` → `EN→FR` bắt buộc lấy **tỷ lệ thực đạt trên dev** $\text{dev\_rate\_actual}(a) = k_{\text{25pct}}(a) / 965$ cho từng nhánh $a \in \{\text{static}, \text{qpaf\_sa}\}$:
     $$\text{call\_rate\_shift\_pp}(a, d) = 100 \times \bigl(\text{live\_rate}(a, d) - \text{dev\_rate\_actual}(a)\bigr)$$
     Báo đầy đủ `dev_rate_actual` (`k/965`), `live_rate` trên `Physics`, `Energy`, `Pooled`, `call_rate_shift_pp`, độ trễ live (`mean`, `p50`, `p95`, `GPU-giây/1.000 câu`), chất lượng live và trạng thái kiểm tra `SelfRetain` / `DirectNI` / `CallsReduced` / `LatencyFaster`.
   - **Cân bằng số lượt gọi Qwen trong từng miền rồi mới gộp (replay từ logit 100%, không gắn độ trễ live):**
     - Với mỗi chính sách $p \in \{\text{tau\_tol}, \text{tau\_25pct}\}$ và **trong từng miền $d \in \{\text{physics}, \text{energy}\}$**, đặt ngân sách chung theo miền:
       $$B_{d, p} = \min\bigl(\text{calls}_{\text{static}, d, p},\; \text{calls}_{\text{qpaf\_sa}, d, p}\bigr)$$
     - Trong miền $d$, chọn đúng $B_{d, p}$ câu có `(gap, query_id)` nhỏ nhất cho `static` và $B_{d, p}$ câu có `(gap, query_id)` nhỏ nhất cho `qpaf_sa`.
     - **Đối chứng chọn ngẫu nhiên cùng quota theo miền:** dùng **đúng cùng quota $B_{d, p}$ trong từng miền $d$** cho cả kỳ vọng giải tích $\mathbb{E}[m_{\text{rand}, d}(B_{d, p})] = \bar{m}_{0, d} + \frac{B_{d, p}}{N_d}(\bar{m}_{100, d} - \bar{m}_{0, d})$ lẫn `1.000` lượt Monte Carlo phân tầng (rút đều đúng $B_{d, p}$ câu trong miền $d$ độc lập cho `physics` và `energy`).
     - Sau khi tính xong trong từng miền $d$, mới gộp `Live Pooled` theo trọng số khóa $w_d = N_d / (N_{\text{physics}} + N_{\text{energy}})$ (và `Macro-2` theo `0,5 / 0,5`). Tương tự, trên lưới ngân sách chuẩn `0% / 25% / 50% / 75% / 100%`, áp dụng quota theo miền $B_d(f) = \lfloor f \cdot N_d \rfloor$ trong từng miền trước khi gộp.

---

## 7. Kiến trúc thực thi, ranh giới 5 vùng nhãn, kiểm thử TDD và hồ sơ đầu ra

### 7.1. Các module trong `docs/reports/tasks/qpaf-router-live-20261210/evidence/`

| Module | Môi trường | Trách nhiệm |
| --- | --- | --- |
| `audit_live_sets.py` | Python cục bộ (`anaconda3`) | Kiểm allow-list không nhãn, rà trùng 3 lớp với mọi tập cũ và giữa `physics` vs `energy`, xuất `live-overlap-audit.json` và khóa `live-queries-manifest.json` |
| `router_math.py` | Python cục bộ (`anaconda3`) | Liệt kê ngưỡng khả thi hữu hạn (phá hòa `tau_25pct`, quét toàn bộ cho `tau_tol`), giúp/hại từng câu, kỳ vọng giải tích + Monte Carlo chọn ngẫu nhiên, `AURC_vs_random`, bootstrap cụm phân tầng, quy tắc $K_d = 1$ và ma trận kết luận 2 lớp + độ trễ tách biệt |
| `router_engine.py` | Python cục bộ (`anaconda3`) | `analyze-offline` (cache Giai đoạn 1 `$0` GPU + OOF utility diagnostic), `lock-policy` (`frozen-policy.json`), `seal` (niêm phong dự đoán & timing live trước mở nhãn, `qrels_read: false`), `open` (tải `qrels` một lần, create-once, `sealed_utc < opened_utc`, chấm live + replay cùng ngân sách/ngẫu nhiên/chuyển ngưỡng) |
| `modal_live_router.py` | Modal L4 (`tlcn-group1`, `timeout=2400`, `retries=0`, volume `jev-khuong`) | Chạy live `8` nhánh theo lịch đối trọng Williams `8×8` trọn đường xử lý trên `physics` (`3` shard) và `energy` (`3` shard), `qrels_read = false`, giữ chỗ ngân sách trước khi `spawn` (`reserved = timeout + 120s`) và đối soát cả shard timeout/hủy dưới trần cứng `$3,50` USD trong `budget-ledger.json`, xuất dự đoán + thứ tự chạy thực tế + timing + logit 100% vào `.cache/` |
| `test_router.py` | `python -m unittest` cục bộ | Bộ test TDD đỏ → xanh kiểm chứng mọi bất biến toán học, allow-list, phá hòa ngưỡng, 2 lớp kết luận, $K_d = 1$, niêm phong, ngân sách `$3,50` và cô lập import `/root/` trước khi gọi Modal GPU |
| `verify_bundle.py` | Python cục bộ (`anaconda3`) | Kiểm chứng độc lập 8 hạng mục: toàn bộ unit test, niêm phong & `sealed_utc < opened_utc` (`--require-local-cache`), không trường cấm / không `NaN`/`Inf`, tái tính trực tiếp `10.000` lượt bootstrap & toàn bộ phán quyết, đối chiếu ngân sách `<= $3,50`, vệ sinh git (`--check-branch-base`), liên kết Markdown & không rò rỉ đường dẫn người dùng, và kiểm toàn bộ `hashes.json` (`--check-hashes`) |

### 7.2. Ranh giới 5 vùng tin cậy nhãn

1. `audit_live_sets.py`: chỉ đọc cột allow-list không nhãn (`queries`, `corpus`, `documents_metadata`); tuyệt đối không chạm `qrels`, `answer` hay các cột sinh câu hỏi.
2. `router_engine.py analyze-offline` & `lock-policy`: chỉ đọc cache Giai đoạn 1 (`ViDoSeek val_clean/test_clean`, `ViDoRe V3` 965 câu); tuyệt đối không chạm `physics`/`energy` `qrels`; ghi `qrels_live_read: false` vào `evidence/frozen-policy.json`.
3. `modal_live_router.py`: chỉ nhận `frozen-policy.json` và danh sách câu đã lọc allow-list từ `live-queries-manifest.json`; hoàn toàn không nhãn (`qrels_read: false`); kiểm tra trần `$3,50` trước mỗi miền.
4. `router_engine.py seal`: niêm phong toàn bộ dự đoán, timing 8 nhánh và logit 100% của cả `physics` và `energy` thành `evidence/live-predictions.seal.json` (`qrels_read: false`) và **commit lên git trước khi tải bất kỳ tệp `qrels` nào của `Physics` hoặc `Energy`**.
5. `router_engine.py open`: tải `qrels` của hai revision pin một lần duy nhất vào `.cache/qpaf-router-live-20261210/live/_qrels_downloads/<slug>/` (ngoài git), đọc qua allow-list `{query_id, corpus_id, score}`, kiểm `sealed_utc < opened_utc` và ghi create-once `evidence/live-results.json`.

### 7.3. Kế hoạch kiểm thử TDD bắt buộc (trước khi chạy Modal GPU)

1. **Allow-list & rà trùng (`audit_live_sets.py`):** loại sạch `answer`, `query_format`, `query_generator`, `source_type`; chặn mọi URL/đường dẫn `qrels`; kiểm tra loại trùng với tập cũ (loại khỏi tập live) và giữa `physics` vs `energy` (loại khỏi cả hai).
2. **Tìm ngưỡng khả thi khi hòa & tính không đơn điệu (`router_math.py`):**
   - Kiểm chứng với mảng margin có nhiều giá trị hòa rằng `tau_25pct` chọn mức khả thi gần nhất và **ưu tiên ít lượt gọi hơn khi hòa**, và mọi ngưỡng trả về đều hữu hạn (`math.isfinite`).
   - Kiểm chứng với đường cong chất lượng không đơn điệu (gọi thêm Qwen làm giảm chất lượng) rằng `tau_tol` quét **toàn bộ** `m + 1` ngưỡng khả thi để tìm $k$ nhỏ nhất thỏa đồng thời hai dung sai so với mốc `100% Qwen` của chính nhánh đó.
3. **Giúp/hại, kỳ vọng giải tích chọn ngẫu nhiên & `AURC_vs_random`:** kiểm chứng $\mathbb{E}[m_{\text{rand}}(B)]$ khớp công thức tuyến tính và khớp trung bình Monte Carlo trong biên chuẩn xác; kiểm chứng khi margin hoàn hảo (sắp giảm dần theo $\Delta_{\text{qwen}}$) thì `AURC_vs_random > 0`.
4. **Ma trận kết luận 2 lớp + độ trễ tách biệt + quy tắc $K_d = 1$:** kiểm chứng đầy đủ các tổ hợp: (i) `CALL_SAVING_CONFIRMED` chỉ khi đạt đủ cả 4 điều kiện (`SelfRetain(static)`, `SelfRetain(qpaf_sa)`, `DirectNI`, `CallsReduced`), (ii) `CALL_SAVING_NOT_CONFIRMED` nếu chỉ 1 điều kiện trượt (ví dụ giảm lượt gọi nhưng `SelfRetain` trượt), (iii) `LIVE_LATENCY_FASTER_CONFIRMED` độc lập với `CallsReduced` (ví dụ ít lượt gọi hơn nhưng chậm hơn vẫn ra `LIVE_LATENCY_FASTER_NOT_CONFIRMED`), (iv) `CONDITIONAL_ON_SINGLE_CLUSTER_DOMAIN` khi 1 miền có $K_d = 1$ và miền kia không đạt, và `DEGENERATE_CLUSTERS_NO_VARIANCE` khi cả 2 miền có $K = 1$.
5. **Niêm phong, kiểm tra khớp live–replay trước `seal`, lịch Williams `8×8`, giữ chỗ ngân sách `$3,50` và import `/root/`:** từ chối sửa 1 byte dự đoán/policy hoặc ghi đè file `open`; kiểm chứng bước `seal` chạy đối chiếu `<= 1e-12` (cùng logit) và đối chiếu quyết định gọi Qwen + thứ tự top-20 live vs replay **trước khi mở nhãn** (gắn `replay_exact_policy_match: false` khi có lệch nhỏ `bf16`, từ chối niêm phong nếu lệch hệ thống `> 1%` hoặc `gap > 1e-3`) và không gắn trường độ trễ live vào bản ghi replay; kiểm chứng lịch đối trọng Williams `8×8` cân bằng chính xác cả vị trí lẫn cặp nhánh liền nhau và lưu `arm_order`; kiểm chứng cân bằng quota $B_d = \min(\text{calls}_{\text{static}, d}, \text{calls}_{\text{qpaf}, d})$ trong từng miền trước khi gộp và mốc dịch chuyển `dev_rate_actual`; kiểm chứng sổ cái giữ chỗ ngân sách (`reserved` → `completed` / `timeout_or_cancelled`) chặn vượt `$3,50` và `modal_live_router.py` import sạch ở `/root/` và trong `.venv`.

### 7.4. Hồ sơ đầu ra theo quy ước repo

Mọi sản phẩm lưu trong `docs/reports/tasks/qpaf-router-live-20261210/`:
- `README.md`: báo cáo tiếng Việt đầy đủ gồm Tóm tắt điều hành, kết quả offline trên cache Giai đoạn 1 (giúp/hại Qwen, margin vs ngẫu nhiên, OOF utility diagnostic, hàng chuyển ngưỡng `ViDoSeek`), khóa ngưỡng `tau_tol` & `tau_25pct`, **tách rõ Hai kết quả live** (1: cùng số lượt gọi Qwen & chọn ngẫu nhiên — không gắn độ trễ live; 2: ngưỡng khóa live — số lượt gọi, tỷ lệ gọi `EN→EN`→`EN→FR`, độ trễ warm toàn yêu cầu `mean/p50/p95`, `GPU-giây/1.000 câu`, chi phí offline lập chỉ mục riêng, phân rã `Physics` / `Energy` / `Pooled` / `Macro-2` kèm $K_{\text{physics}}$, $K_{\text{energy}}$), phán quyết khóa trước, hướng dẫn tái lập tham số hóa `$repoRoot`/`$dataRoot` và cập nhật luận điểm bảo vệ cho Mục 6.
- `superpowers/spec.md`: bản đặc tả này.
- `superpowers/plan.md`: kế hoạch triển khai TDD chi tiết (lập sau khi bạn duyệt `spec.md`).
- `evidence/`: toàn bộ mã nguồn, log TDD đỏ/xanh, `live-overlap-audit.json`, `live-queries-manifest.json`, `offline-router-analysis.json`, `frozen-policy.json`, `budget-ledger.json`, `live-*.calls.json` & `.log`, `live-predictions.seal.json`, `live-results.json`, `workflow.md`, `verify_bundle.py`, `verification.json` và `hashes.json`.
