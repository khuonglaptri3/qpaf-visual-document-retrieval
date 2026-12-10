# Kiểm chứng Bộ định tuyến Qwen (QPAF Router) và Benchmark Live 8 Nhánh `EN→FR` trên NVIDIA L4

Báo cáo Mục 4 hoàn tất toàn bộ câu chuyện thực nghiệm của hệ thống QPAF bằng phép kiểm chứng trực tiếp bộ định tuyến chọn lọc truy vấn cần gọi `Qwen3-Reranker-4B` dựa trên độ chênh điểm tầng 1 (`gap = s_(1) - s_(2)`). Nghiên cứu trả lời đồng thời ba câu hỏi tiền đăng ký dưới **chuyển dịch ngôn ngữ chéo & phân bố tài liệu (`EN→FR`: câu hỏi tiếng Anh trên văn bản Markdown tiếng Pháp của `Physics` slides và `Energy` reports)** so với ngưỡng khóa từ tập hiệu chuẩn đơn ngữ **`EN→EN` (`965` câu `ViDoRe V3`)**: (1) ở **cùng số lượt gọi Qwen** cân bằng theo từng miền, `QPAF-SA` có xếp hạng câu cần rerank tốt hơn `static` và chọn ngẫu nhiên không; (2) ở **ngưỡng khóa live** (`tau_tol` chính, `tau_25pct` phụ), bộ định tuyến có đồng thời giữ chất lượng so với **mốc tham chiếu Qwen 100%** của chính từng nhánh, giảm số lượt gọi thực tế, và **rút ngắn độ trễ warm toàn yêu cầu** đo ghép cặp trên cùng container L4 hay không; và (3) ngưỡng khóa trên `EN→EN` dịch chuyển tỷ lệ gọi bao nhiêu khi đi qua `EN→FR`. Toàn bộ ranh giới 5 vùng nhãn, ma trận phán quyết và giao thức niêm phong trước mở nhãn được khóa trong [đặc tả](superpowers/spec.md), [kế hoạch](superpowers/plan.md) và [chính sách niêm phong](evidence/frozen-policy.json) (`qrels_live_read = false`).

---

## Tóm tắt điều hành (Executive Summary)

Trên **hai tập `EN→FR` hoàn toàn mới chưa từng chạm nhãn** ([`vidore/vidore_v3_physics`](https://huggingface.co/datasets/vidore/vidore_v3_physics/tree/a0de276f515acc044b72cae8de53a44bb5a8f1f5) và [`vidore/vidore_v3_energy`](https://huggingface.co/datasets/vidore/vidore_v3_energy/tree/caec06d3c73434d635f710f93bcd898331c59f20); tổng **`610` câu hỏi tiếng Anh, `83` PDF tiếng Pháp (`3.899` trang), `45` cụm tài liệu liên thông** gồm `K_physics = 19` và `K_energy = 26`, chấm `graded=True`, $\lambda_{\text{transfer}} = 0,8$, `10.000` lượt bootstrap phân tầng theo cụm `seed = 20261209`, chi tiết tại [live-results.json](evidence/live-results.json)):

- **Phán quyết tiền đăng ký trên ngưỡng `tau_tol` (`Live Pooled`, dung sai `tol_ndcg10 = -0,005`, `tol_hit1 = -0,01`):**
  - **Tuyên bố tiết kiệm lượt gọi Qwen (`call_saving_verdict`): `CALL_SAVING_NOT_CONFIRMED`.** Dù `QPAF-SA` gọi Qwen ít hơn `static` có ý nghĩa thống kê (`CallsReduced = True`: `531/610 = 87,05%` vs `541/610 = 88,69%`, $\Delta = -1,64\text{ điểm \%}$ `CI95 [-2,96; -0,72]`) và vượt trực tiếp `static` trên cùng `tau_tol` (`DirectNI = True`: `+0,0143` nDCG@10 `[+0,0073; +0,0222]`, `+2,13 điểm %` Hit@1 `[+0,68; +3,23]`), **cả hai nhánh đều không đạt ngưỡng tự giữ chất lượng trước mốc tham chiếu Qwen 100% (`SelfRetain(static) = False`, `SelfRetain(qpaf_sa) = False`)**: `static` giảm `-0,0087` nDCG@10 (`CI95 [-0,0186; -0,0034]`) và `-0,82 điểm %` Hit@1 (`[-1,61; -0,24]`); `QPAF-SA` giảm `-0,0073` nDCG@10 (`CI95 [-0,0143; -0,0032]`) và `-0,49 điểm %` Hit@1 (`[-1,43; +0,22]`). Theo kiểm tra bảo vệ hai lớp, không một router nào đạt quyền tuyên bố tiết kiệm an toàn so với mốc tham chiếu Qwen 100%.
  - **Tuyên bố độ trễ live tách biệt (`live_latency_verdict`): `LIVE_LATENCY_FASTER_NOT_CONFIRMED` (`raw_latency_faster = False`).** Ngay cả khi tách riêng điều kiện tốc độ thuần $\text{LatencyFaster}$ trên `Live Pooled`, độ trễ warm toàn yêu cầu của `QPAF-SA` (`2.866,93 ms/câu`) so với `static` (`2.886,74 ms/câu`) cho chênh lệch ghép cặp $\Delta = -19,82\text{ ms}$ với **`CI95 = [-61,82; +18,82] ms` chứa `0`** (trên `Physics` còn hơi dương `+8,52 ms`, trên `Energy` `-47,60 ms` nhưng `CI95` chứa `0`).
- **Tính độc lập của cụm tài liệu (`k1_guard_triggered = false`):** Khác với `finance_en` ở Mục 3 (`K = 1`), đồ thị hai phía `(query_id, positive_doc_id)` trên hai tập live tạo **`K_physics = 19` cụm (`42` PDF)** và **`K_energy = 26` cụm (`41` PDF)** — cả hai đều lớn hơn `1` (`single_cluster_domains = []`, `pooled_ci_conditional_on_single_cluster_domains = false`). Nếu một miền có `K_d = 1`, giao thức khóa trước sẽ hạ phán quyết xuống `CONDITIONAL_ON_SINGLE_CLUSTER_DOMAIN` hoặc `DEGENERATE_CLUSTERS_NO_VARIANCE`.
- **Đối chiếu Kết quả 1 (cùng số lượt gọi Qwen — replay, không gắn độ trễ live) vs Kết quả 2 (ngưỡng khóa live `tau_25pct` & `EN→FR` shift):**
  - Ở **cùng số lượt gọi Qwen** (cân bằng theo miền $B_d = \min(\text{calls}_{\text{static}, d}, \text{calls}_{\text{qpaf}, d})$ trước khi gộp): tại quota `tau_tol` (`B_physics = 269`, `B_energy = 262`, tổng `531/610 = 87,05%`), `QPAF-SA` đạt `0,5572` nDCG@10 / `54,26%` Hit@1 so với `static` `0,5422` / `52,30%` ($\Delta = +0,0150$ `[+0,0081; +0,0232]` nDCG@10; `+1,97 điểm %` `[+0,66; +3,03]` Hit@1), đồng thời vượt chọn ngẫu nhiên cùng quota (`+0,0070 [+0,0009; +0,0113]` nDCG@10; `+1,39 điểm % [+0,54; +2,04]` Hit@1). Tuy nhiên ở ngân sách chặt `tau_25pct` (`B_physics = 105`, `B_energy = 76`, `29,67%`), chênh lệch nDCG@10 `QPAF-SA − static` về gần `0` (`+0,0008 [-0,0093; +0,0087]`), Hit@1 âm (`-1,48 điểm % [-2,91; -0,31]`), và cả hai chưa vượt có nghĩa chọn ngẫu nhiên về nDCG@10 (`QPAF-SA`: `+0,0023 [-0,0079; +0,0118]`; `static`: `+0,0071 [-0,0014; +0,0145]`).
  - Ở **độ dịch chuyển tỷ lệ gọi `tau_25pct` (`EN→EN` `dev_rate_actual = 241/965 = 24,97%` → `EN→FR` live):** `QPAF-SA` dịch chuyển lên **`29,67%` (`+4,70 điểm %` pooled: `+9,79 điểm %` ở `Physics`, `-0,30 điểm %` ở `Energy`)**, ổn định hơn `static` (`33,44%`, `+8,47 điểm %` pooled: `+15,75 điểm %` ở `Physics`, `+1,32 điểm %` ở `Energy`), nhưng cả hai đều tụt sâu chất lượng so với mốc tham chiếu Qwen 100% (`-0,0724` và `-0,0575` nDCG@10). Còn ngưỡng chuyển thẳng từ `ViDoSeek val_clean` (`24,56%`) bùng lên `53,99%` (`+29,43 điểm %`) ngay trên `EN→EN` `ViDoRe V3` và lên tới **`65,57%` (`+41,01 điểm %`) / `70,66%` (`+46,09 điểm %`)** khi replay trên live `EN→FR`.
- **Chi phí GPU & tính minh bạch thực thi (`$4,1878 / $4,8000` USD):** Sau khi `Physics` hoàn tất với `$0,8902` (`4.321,16 s`), lượt thử `Energy` #1 ở `timeout = 2.400 s` đạt tới `query 80/103` ở shard `0–1` và `query 80/102` ở shard `2` trước khi chạm ngưỡng thời gian (`$1,5574` cho `3` shard timeout). Sau khi người dùng phê duyệt nâng trần lên **`CAP_USD = 4,80` USD** và **`SHARD_TIMEOUT_SECONDS = 3.600` giây**, lượt thử `Energy` #2 hoàn tất trọn vẹn với `$1,7403`, đưa tổng 9 bản ghi container trong [budget-ledger.json](evidence/budget-ledger.json) lên `20.328,99` L4-giây = **`$4,1878 / $4,8000` USD** (`active_reserved_usd = $0,0000`).

---

## 1. Hồ sơ hai tập live `EN→FR`, kiểm toán chống trùng lặp 3 lớp và cấu trúc cụm $K_d$

Trước khi chạy GPU, [audit_live_sets.py](evidence/audit_live_sets.py) chỉ đọc cột thuộc allow-list không nhãn (`qrels_read = false`) để đối chiếu `doc_id` chuẩn hóa gốc, `image_sha256` và văn bản câu hỏi chuẩn hóa + Jaccard `>= 0,85` ([live-overlap-audit.json](evidence/live-overlap-audit.json), [live-queries-manifest.json](evidence/live-queries-manifest.json)).

| Miền live (`slug`) | Nguồn Hugging Face & Revision SHA-1 pin | Ngôn ngữ & loại tài liệu | Văn bản tầng 1 | Tài liệu (PDF) | Trang corpus | Câu khóa ($N_d$) | Trọng số Pooled ($w_d$) | Số cụm liên thông ($K_d$) | `allowed_page_ids_sha256` (rút gọn) |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| `physics` | [`vidore/vidore_v3_physics`](https://huggingface.co/datasets/vidore/vidore_v3_physics/tree/a0de276f515acc044b72cae8de53a44bb5a8f1f5) (`a0de276f...`) | `EN→FR` (`slides` tiếng Pháp, câu EN) | `markdown` gốc V3 | `42` | `1.674` | `302` | `49,51%` (`302/610`) | **`19`** | `1e867ee9...` |
| `energy` | [`vidore/vidore_v3_energy`](https://huggingface.co/datasets/vidore/vidore_v3_energy/tree/caec06d3c73434d635f710f93bcd898331c59f20) (`caec06d3...`) | `EN→FR` (`report` tiếng Pháp dài, câu EN) | `markdown` gốc V3 | `41` | `2.225` | `308` | `50,49%` (`308/610`) | **`26`** | `e006708a...` |
| **Tổng (`Live Pooled`)** | **2 tập `EN→FR` pin SHA-1** | **Chuyển dịch ngôn ngữ + thể loại tài liệu** | **`markdown` gốc V3** | **`83`** | **`3.899`** | **`610`** | **`100,00%`** | **`45`** | Khóa trước mở nhãn (`0` va chạm) |

**Kiểm toán chống trùng lặp & toàn vẹn mẫu số:**
- **Phạm vi đối chiếu 3 lớp (`audit_scope`, đều `available = true`, đường dẫn tương đối sạch `data/`/`docs/`/`results/`/`.cache/`):** `ViDoSeek` (`292` `doc_id`, `5.380` `image_sha256`, `1.142` câu), Phase-1 `ViDoRe V3` (`93` `doc_id`, `965` câu), Live `ViDoRe V3 computer_science` (`2` `doc_id`, `215` câu), `Mục 3 Confirmation` (`68` `doc_id`, `5.887` `image_sha256`, `584` câu) và kiểm chéo `physics` vs `energy`.
- **Kết quả kiểm toán:** `prior_collision_count = 0`, `pairwise_collision_count = 0`, `total_excluded_docs = 0`, `total_excluded_pages = 0`, `total_excluded_queries = 0`.
- **Sau mở `qrels` một lần (`live-results.json`):** `queries_affected_by_doc_exclusion_count = 0`, `queries_without_positive_count = 0` — tất cả `610/610` câu hỏi giữ nguyên mẫu số ban đầu và đều có tối thiểu một trang đúng. Cả `K_physics = 19` và `K_energy = 26` đều lớn hơn `1` (`k1_guard_triggered = false`).

---

## 2. Phân tích Router Offline trên Cache Giai đoạn 1 (`$0,00` GPU) & Khóa ngưỡng tiền đăng ký

Toàn bộ phân tích dưới đây chạy cục bộ bằng [router_engine.py](evidence/router_engine.py) (`analyze-offline` & `lock-policy`, `$0,00` GPU) trên dữ liệu đã mở ở Giai đoạn 1 trước khi động tới bất kỳ tệp `qrels` nào của `Physics`/`Energy` ([offline-router-analysis.json](evidence/offline-router-analysis.json), [frozen-policy.json](evidence/frozen-policy.json)).

### 2.1. Giúp/hại từng câu của Qwen và chẩn đoán `AURC_vs_random` (cùng khóa ngưỡng `tau_tol`, `tau_25pct`)

| Tập dữ liệu (`N`, $\lambda$, `graded`) | Nhánh (gate tầng 1 + Qwen4B) | `nDCG@10` trước → sau ($\Delta$ net) | Giúp / Không đổi / Hại (`nDCG@10`) | Tăng TB khi giúp / Mất TB khi hại | `Hit@1` trước → sau ($\Delta$ net) | `AURC_vs_random` (`nDCG@10` / `Hit@1`) | Ngưỡng khóa `tau_25pct` (`k/N` thực đạt) | Ngưỡng `tau_tol` (`k/N`, `nDCG@10` vs mốc tham chiếu Qwen 100%) |
|---|---|---|---|---|---|---:|---|---|
| `ViDoRe V3` (`965`q, $\lambda=0,8$, `True`) | **`static`** | `0,5267` → `0,6081` (`+0,0815`) | `473 / 315 / 177` (`49,02%/32,64%/18,34%`) | `+0,2098` / `-0,1165` | `51,92%` → `62,59%` (`+10,67 đpt`) | `+0,0066` / `+2,05 đpt` | **`0,018972`** (`241/965 = 24,97%`) | **`0,139371`** (`801/965 = 83,01%`, `0,6032` vs `0,6081`) |
| `ViDoRe V3` (`965`q, $\lambda=0,8$, `True`) | **`qpaf_sa`** | `0,5294` → `0,6123` (`+0,0829`) | `488 / 296 / 181` (`50,57%/30,67%/18,76%`) | `+0,2085` / `-0,1202` | `50,67%` → `62,59%` (`+11,92 đpt`) | **`+0,0076`** / **`+2,11 đpt`** | **`0,024830`** (`241/965 = 24,97%`) | **`0,138786`** (`801/965 = 83,01%`, `0,6073` vs `0,6123`) |
| `ViDoRe V3` (`965`q, $\lambda=0,8$, `True`) | `qpaf_v1` *(chẩn đoán)* | `0,5324` → `0,6178` (`+0,0854`) | `483 / 307 / 175` (`50,05%/31,81%/18,13%`) | `+0,2113` / `-0,1126` | `50,67%` → `63,11%` (`+12,44 đpt`) | `+0,0074` / `+1,94 đpt` | `0,022872` (`241/965 = 24,97%`) | `0,159234` (`809/965 = 83,83%`, `0,6128` vs `0,6178`) |
| `ViDoSeek val_clean` (`171`q, $\lambda=0,9$) | `static` / `qpaf_sa` / `qpaf_v1` | `+0,0655` / `+0,0631` / `+0,0660` (tới `0,9268/0,9265/0,9263`) | `39/122/10` / `39/120/12` / `39/120/12` | — | `+15,20` đpt (cả 3) | `+0,0099` / `+0,0104` / `+0,0109` (`nDCG`) | `0,062628` (`qpaf_sa`), `0,062970` (`static`) *(clean)* | `113` / `100` / `99` trên `171` (`66,08%` / `58,48%` / `57,89%`) |
| `ViDoSeek test_clean` (`228`q, $\lambda=0,9$) | `static` / `qpaf_sa` / `qpaf_v1` | `+0,0617` / `+0,0703` / `+0,0690` (tới `0,9446/0,9462/0,9441`) | `40/175/13` / `43/173/12` / `43/173/12` | — | `+13,60` / `+14,47` / `+14,47 đpt` | `+0,0137` / `+0,0150` / `+0,0156` (`nDCG`) | `0,045853` / `0,048009` / `0,048646` (`25,00%`) | `150` / `141` / `141` trên `228` (`65,79%` / `61,84%` / `61,84%`) |

*(Lưu ý đối chiếu `tau_val_clean_25pct`: theo [spec.md](superpowers/spec.md) §3.2 #3, ngưỡng lưu trong [frozen-policy.json](evidence/frozen-policy.json) (`static = 0,062970`, `qpaf_sa = 0,062589`) được tính trên `171` câu của `ViDoSeek val_clean` bằng checkpoint Phase-1 **`transfer`** (đúng bản trọng số triển khai trên `ViDoRe V3` và live `EN→FR`), trong khi Bảng 2.1 (`vidoseek_val_clean`) đánh giá checkpoint nội miền **`clean`** (`qpaf_sa = 0,062628`). Cả hai đều route **cùng số lượng `42/171` (`24,56%`) câu** (khác nhau `1` cặp câu đổi chỗ — `41` câu trùng nhau — do khác trọng số giữa bản `clean` và `transfer`).)*

### 2.2. Đường cong `gap` vs chọn ngẫu nhiên phân tầng trên `ViDoRe V3` (`965` câu `EN→EN`)

Bảng đối chiếu lưới ngân sách (kỳ vọng giải tích $\mathbb{E}[\text{rand}]$ khớp trung bình `1.000` lượt Monte Carlo phân tầng theo 3 miền `hr`, `industrial`, `pharmaceuticals`, kèm khoảng `[p5; p95]` MC và `CI95` bootstrap cụm phân tầng cho `margin − random`):

| Nhánh (`965`q `EN→EN`) | Điểm lưới (`B`, tỷ lệ) | Quota 3 miền (`hr`/`ind`/`pha`) | Margin `nDCG@10` | Ngẫu nhiên giải tích (`MC [p5; p95]`) | $\Delta$ `nDCG@10` vs Ngẫu nhiên (`CI95` cụm) | Margin `Hit@1` vs Ngẫu nhiên ($\Delta$ `CI95` cụm) |
|---|---|---|---|---:|---|---|
| `QPAF-SA` | `10pct` (`96`, `9,95%`) | `29` / `20` / `47` | `0,5397` | `0,5373` (`[0,5344; 0,5403]`) | `+0,0024` `[-0,0008; +0,0083]` | `52,85%` vs `51,82%` (`+1,03` `[-0,03; +2,67] đpt`) |
| `QPAF-SA` | `25pct` (`241`, `24,97%`) | `82` / `52` / `107` | `0,5565` | `0,5495` (`[0,5450; 0,5542]`) | **`+0,0070`** `[+0,0004; +0,0118]` | `56,17%` vs `53,56%` (**`+2,60`** `[+0,95; +4,54] đpt`) |
| `QPAF-SA` | `50pct` (`482`, `49,95%`) | `164` / `127` / `191` | `0,5848` | `0,5705` (`[0,5652; 0,5757]`) | **`+0,0144`** `[+0,0055; +0,0193]` | `60,21%` vs `56,56%` (**`+3,64`** `[+2,18; +4,69] đpt`) |
| `QPAF-SA` | `75pct` (`723`, `74,92%`) | `255` / `209` / `259` | `0,6019` | `0,5919` (`[0,5875; 0,5964]`) | **`+0,0100`** `[+0,0028; +0,0165]` | `61,97%` vs `59,61%` (**`+2,36`** `[+1,38; +3,27] đpt`) |
| `QPAF-SA` | `k_tol` (`801`, `83,01%`) | `279` / `234` / `288` | `0,6073` | `0,5986` (`[0,5949; 0,6024]`) | **`+0,0087`** `[+0,0047; +0,0123]` | `62,59%` vs `60,58%` (**`+2,01`** `[+1,42; +2,75] đpt`) |
| `QPAF-SA` | `90pct` (`868`, `89,95%`) | `296` / `260` / `312` | `0,6095` | `0,6045` (`[0,6013; 0,6075]`) | **`+0,0051`** `[+0,0017; +0,0067]` | `62,59%` vs `61,43%` (**`+1,16`** `[+0,67; +1,46] đpt`) |
| `static` | `25pct` (`241`, `24,97%`) | `80` / `63` / `98` | `0,5520` | `0,5468` (`[0,5421; 0,5514]`) | `+0,0052` `[-0,0024; +0,0110]` | `56,68%` vs `54,57%` (**`+2,12`** `[+0,70; +3,69] đpt`) |
| `static` | `50pct` (`482`, `49,95%`) | `164` / `131` / `187` | `0,5757` | `0,5672` (`[0,5618; 0,5727]`) | `+0,0085` `[-0,0003; +0,0140]` | `60,00%` vs `57,23%` (**`+2,77`** `[+0,83; +4,06] đpt`) |
| `static` | `75pct` (`723`, `74,92%`) | `254` / `205` / `264` | `0,5975` | `0,5880` (`[0,5836; 0,5924]`) | **`+0,0094`** `[+0,0026; +0,0155]` | `62,07%` vs `59,91%` (**`+2,17`** `[+1,18; +3,12] đpt`) |
| `static` | `k_tol` (`801`, `83,01%`) | `279` / `235` / `287` | `0,6032` | `0,5948` (`[0,5909; 0,5986]`) | **`+0,0084`** `[+0,0035; +0,0127]` | `62,59%` vs `60,78%` (**`+1,81`** `[+1,23; +2,48] đpt`) |

### 2.3. Chẩn đoán tiện ích đa đặc trưng `LODO Ridge` (`11` đặc trưng) & chuyển ngưỡng `ViDoSeek → ViDoRe`

- **LODO Ridge trên 3 miền `ViDoRe V3` (`gap_fused`, 3 gap/3 max kênh, 3 độ bất đồng top-20 giữa `BM25`/`BGE-M3`/`ColQwen2.5`, độ dài câu hỏi chuẩn hóa):**
  - Với **`QPAF-SA`**: hệ số tương quan ngoài mẫu OOF `r = 0,1768` (`RMSE = 0,1946`), `AURC_vs_random` tăng từ `+0,0076` (chỉ dùng `gap`) lên **`+0,0105`** (chênh **`+0,0029`**), dương đồng đều ở cả 3 miền giữ lại (`hr`: từ `+0,0100` lên `+0,0145`, chênh `+0,0045`, `alpha = 100,0`; `industrial`: từ `+0,0095` lên `+0,0105`, chênh `+0,0010`, `alpha = 100,0`; `pharmaceuticals`: từ `+0,0047` lên `+0,0096`, chênh `+0,0049`, `alpha = 10,0`).
  - Với **`static`**: tương quan OOF thấp hơn (`r = 0,1058`, `RMSE = 0,1992`), `AURC_vs_random` đạt `+0,0061` so với `+0,0066` của `gap` đơn biến (chênh `-0,0004`; theo từng miền: `hr` từ `+0,0114` thành `+0,0112` [chênh `-0,0002`, `alpha = 100,0`], `industrial` từ `+0,0048` lên `+0,0054` [chênh `+0,0007`, `alpha = 100,0`], `pharmaceuticals` từ `+0,0041` lên `+0,0072` [chênh `+0,0031`, `alpha = 100,0`]).
- **Chẩn đoán chuyển ngưỡng `ViDoSeek val_clean` (`24,56%`) sang `ViDoRe V3` (`965`q):** dù vẫn cùng ngôn ngữ `EN→EN`, khi áp `tau_val_clean_25pct` từ tập sạch `ViDoSeek` (`0,062589` cho `QPAF-SA`, `0,062970` cho `static`) sang `ViDoRe V3`, tỷ lệ gọi Qwen nhảy vọt lên **`53,99%` (`521/965`, `+29,43 điểm %`)** ở `QPAF-SA` (`nDCG@10 = 0,5871`, `Hit@1 = 60,31%`) và **`59,59%` (`575/965`, `+35,02 điểm %`)** ở `static` (`0,5851`, `61,14%`), cảnh báo trước rằng ngưỡng margin khóa cố định không ổn định dưới dịch chuyển phân bố.

---

## 3. Xác thực thực thi Live (`Williams 8×8` & Đối chiếu Live–Replay Trước Niêm Phong)

Mỗi miền chạy `8` nhánh cho từng câu hỏi bên trong **cùng một container L4** theo lịch đối trọng `Williams 8×8` (`williams_seed = 20261210`) trên thứ tự câu manifest ban đầu sau khi hợp `3` shard xen kẽ (`queries[s::3]`). Toàn bộ kiểm tra dưới đây được ghi vào [live-predictions.seal.json](evidence/live-predictions.seal.json) (`qrels_read = false`) và commit (`a0dd4cb`) lúc `2026-12-10T11:17:45.896543+00:00`, **trước `qrels` open (`2026-12-10T11:25:29.116864+00:00`)**:

- **Cân bằng `Williams 8×8` (`williams_balance_verified = true`):**
  - `Physics` (`302` câu): **`37` khối đầy đủ × `8` (`296` câu) + `6` câu đuôi** — mọi nhánh xuất hiện đúng `37` lần ở mỗi vị trí `0..7` và mỗi cặp nhánh đứng liền kề nhau đúng `37` lần.
  - `Energy` (`308` câu): **`38` khối đầy đủ × `8` (`304` câu) + `4` câu đuôi** — mọi nhánh xuất hiện đúng `38` lần ở mỗi vị trí `0..7` và mỗi cặp liền kề đúng `38` lần.
- **Cổng kiểm chứng Pre-Seal Live–Replay (`systematic_abort = false`):**
  - *Lớp 1 (tái tính từ cùng bộ logit `100%`):* `same_logit_recompute_max_diff = 0,0 <= 1e-12`, `same_logit_rank_mismatches = 0`.
  - *Lớp 2 (đối chiếu giữa chạy live `bf16` và replay từ `*_0` + `*_100` trên cả 2 chính sách × 2 nhánh × 2 miền):* **`max_abs_gap_diff = 0,0`**, **`total_routing_mismatches = 0`**, **`total_top10_order_mismatches = 0`**, **`total_top20_order_mismatches = 0`**, **`replay_exact_policy_match = true`**. Sau khi mở `qrels`, bảng độ nhạy `live_vs_replay_metric_sensitivity` cũng ghi nhận `|ΔnDCG@10| = 0,0` và `|ΔHit@1| = 0,0` tuyệt đối.

---

## 4. KẾT QUẢ 1 — Đánh giá ở Cùng Số Lượt Gọi Qwen (Replay Từ Logit 100%, Cân Bằng Theo Miền Trước Khi Gộp)

> **Quy tắc nhãn độ trễ bắt buộc:** Mục 4 trình bày thuần túy kết quả **replay từ logit 100% đã niêm phong** — **tuyệt đối không gắn số đo độ trễ live** (`Độ trễ live: không áp dụng (replay)`). Với mỗi mức chính sách, đặt hạn mức trong **từng miền $d$** theo $B_{d, p} = \min(\text{calls}_{\text{static}, d, p}, \text{calls}_{\text{qpaf\_sa}, d, p})$ (hoặc $\lfloor f \cdot N_d \rfloor$ trên lưới ngân sách) và rút đúng $B_{d, p}$ câu cho đối chứng ngẫu nhiên trong từng miền trước khi gộp `Live Pooled` và `Macro-2`.

### 4.1. So sánh ở cùng số lượt gọi Qwen cân bằng theo miền tại hai mốc quota `tau_tol` và `tau_25pct`

| Chính sách quota (`B_physics`, `B_energy`) | Phạm vi | Độ trễ live | `static` (`nDCG@10` / `Hit@1`) | `QPAF-SA` (`nDCG@10` / `Hit@1`) | `QPAF-SA − static` `nDCG@10` (`CI95` cụm) | `QPAF-SA − static` `Hit@1` (`CI95` cụm) | Ngẫu nhiên `QPAF-SA` (`nDCG@10` / `Hit@1`, `Δ CI95`) | Ngẫu nhiên `static` (`nDCG@10` / `Hit@1`, `Δ CI95`) |
|---|---|---|---|---|---|---|---|---|
| `tau_tol` matched (`269`, `262`, `87,05%`) | `Physics` (`K=19`) | Không áp dụng (replay) | `0,4955` / `46,36%` | `0,5024` / `48,01%` | `+0,0069` `[+0,0015; +0,0152]` | `+1,66 đpt` `[0,00; +2,51]` | `0,4989` / `47,25%` (`+0,0035 [-0,0003; +0,0078]` / `+0,77 đpt [-0,19; +1,19]`) | `0,4943` / `45,74%` (`+0,0012 [-0,0070; +0,0046]` / `+0,62 đpt [-0,13; +0,91]`) |
| `tau_tol` matched (`269`, `262`, `87,05%`) | `Energy` (`K=26`) | Không áp dụng (replay) | `0,5880` / `58,12%` | `0,6111` / `60,39%` | **`+0,0230`** `[+0,0100; +0,0373]` | **`+2,27 đpt`** `[+0,43; +4,18]` | `0,6007` / `58,39%` (`+0,0104 [-0,0011; +0,0178]` / **`+2,00 đpt [+0,54; +3,22]`**) | `0,5824` / `56,98%` (`+0,0057 [-0,0107; +0,0151]` / `+1,14 đpt [-0,31; +2,28]`) |
| `tau_tol` matched (`531/610`, `87,05%`) | **`Live Pooled` (`K=45`)** | Không áp dụng (replay) | **`0,5422` / `52,30%`** | **`0,5572` / `54,26%`** | **`+0,0150`** **`[+0,0081; +0,0232]`** | **`+1,97 đpt`** **`[+0,66; +3,03]`** | `0,5503` / `52,87%` (**`+0,0070 [+0,0009; +0,0113]`** / **`+1,39 đpt [+0,54; +2,04]`**) | `0,5387` / `51,41%` (`+0,0035 [-0,0057; +0,0086]` / **`+0,88 đpt [+0,06; +1,47]`**) |
| `tau_tol` matched (`531/610`, `87,07%` macro) | `Macro-2` (`K=45`) | Không áp dụng (replay) | `0,5417` / `52,24%` | `0,5567` / `54,20%` | **`+0,0150`** `[+0,0080; +0,0231]` | **`+1,96 đpt`** `[+0,65; +3,02]` | `0,5498` / `52,82%` (`+0,0069 [+0,0009; +0,0112]` / `+1,38 đpt [+0,54; +2,03]`) | `0,5383` / `51,36%` (`+0,0034 [-0,0056; +0,0086]` / `+0,88 đpt [+0,07; +1,46]`) |
| `tau_25pct` matched (`105`, `76`, `29,67%`) | `Physics` (`K=19`) | Không áp dụng (replay) | `0,4688` / `45,70%` | `0,4659` / `45,03%` | `-0,0030` `[-0,0126; +0,0066]` | `-0,66 đpt` `[-2,07; +1,06]` | `0,4709` / `45,09%` (`-0,0050 [-0,0147; +0,0069]` / `-0,06 đpt [-1,76; +2,28]`) | `0,4688` / `44,30%` (`0,0000 [-0,0121; +0,0073]` / `+1,40 đpt [-1,23; +2,86]`) |
| `tau_25pct` matched (`105`, `76`, `29,67%`) | `Energy` (`K=26`) | Không áp dụng (replay) | `0,5135` / `49,03%` | `0,5179` / `46,75%` | `+0,0044` `[-0,0136; +0,0175]` | `-2,27 đpt` `[-4,84; -0,55]` | `0,5084` / `45,06%` (`+0,0095 [-0,0091; +0,0250]` / `+1,70 đpt [-1,69; +4,07]`) | `0,4994` / `45,80%` (**`+0,0141 [+0,0013; +0,0267]`** / **`+3,23 đpt [+0,70; +5,84]`**) |
| `tau_25pct` matched (`181/610`, `29,67%`) | **`Live Pooled` (`K=45`)** | Không áp dụng (replay) | **`0,4914` / `47,38%`** | **`0,4921` / `45,90%`** | **`+0,0008`** `[-0,0093; +0,0087]` | **`-1,48 đpt`** `[-2,91; -0,31]` | `0,4898` / `45,07%` (`+0,0023 [-0,0079; +0,0118]` / `+0,83 đpt [-1,03; +2,42]`) | `0,4843` / `45,06%` (`+0,0071 [-0,0014; +0,0145]` / **`+2,32 đpt [+0,56; +3,75]`**) |
| `tau_25pct` matched (`181/610`, `29,72%` macro) | `Macro-2` (`K=45`) | Không áp dụng (replay) | `0,4912` / `47,36%` | `0,4919` / `45,89%` | `+0,0007` `[-0,0093; +0,0086]` | `-1,47 đpt` `[-2,89; -0,30]` | `0,4896` / `45,07%` (`+0,0023 [-0,0079; +0,0117]` / `+0,82 đpt [-1,02; +2,42]`) | `0,4841` / `45,05%` (`+0,0070 [-0,0015; +0,0144]` / `+2,31 đpt [+0,55; +3,73]`) |

### 4.2. Đường cong lưới ngân sách chuẩn (`0% / 25% / 50% / 75% / 100%`, `Live Pooled`, replay)

| Điểm lưới ($B_{\text{physics}}$, $B_{\text{energy}}$, tổng `610`) | Độ trễ live | `static` (`nDCG@10` / `Hit@1`) | `QPAF-SA` (`nDCG@10` / `Hit@1`) | `QPAF-SA − static` `nDCG@10` (`CI95`) | `QPAF-SA − static` `Hit@1` (`CI95`) | `QPAF-SA` vs Ngẫu nhiên (`nDCG@10` / `Hit@1` `CI95`) | `static` vs Ngẫu nhiên (`nDCG@10` / `Hit@1` `CI95`) |
|---|---|---|---|---|---|---|---|
| `0%` (`0`, `0`, `0,00%`) | Không áp dụng (replay) | `0,4591` / `42,30%` | `0,4619` / `41,64%` | `+0,0028` `[-0,0052; +0,0075]` | `-0,66 đpt` `[-2,21; +0,52]` | `0,0000` (`[0,0000; 0,0000]`) | `0,0000` (`[0,0000; 0,0000]`) |
| `25%` (`75`, `77`, `24,92%`) | Không áp dụng (replay) | `0,4851` / `45,74%` | `0,4894` / `45,90%` | `+0,0043` `[-0,0074; +0,0113]` | `+0,16 đpt` `[-1,66; +1,21]` | `+0,0019 [-0,0085; +0,0114]` / `+0,99 [-1,09; +2,79]` | `+0,0029 [-0,0047; +0,0118]` / `+0,78 [-0,92; +2,58]` |
| `50%` (`151`, `154`, `50,00%`) | Không áp dụng (replay) | `0,5161` / `50,00%` | `0,5205` / `49,67%` | `+0,0044` `[-0,0067; +0,0134]` | `-0,33 đpt` `[-1,87; +0,79]` | `+0,0072 [-0,0046; +0,0158]` / `+1,48 [-0,52; +3,11]` | **`+0,0107 [+0,0015; +0,0179]`** / **`+2,38 [+0,72; +3,76]`** |
| `75%` (`226`, `231`, `74,92%`) | Không áp dụng (replay) | `0,5367` / `51,97%` | `0,5455` / `52,79%` | `+0,0087` `[-0,0023; +0,0159]` | `+0,82 đpt` `[-1,15; +1,92]` | `+0,0066 [-0,0045; +0,0129]` / `+1,31 [-0,47; +2,40]` | `+0,0083 [-0,0012; +0,0143]` / **`+1,68 [+0,48; +2,57]`** |
| `100%` (`302`, `308`, `100,00%`) — mốc tham chiếu Qwen 100% | Không áp dụng (replay) | `0,5516` / `52,95%` | `0,5646` / `54,75%` | **`+0,0130`** `[+0,0042; +0,0215]` | **`+1,80 đpt`** `[+0,49; +2,86]` | `0,0000` (`[0,0000; 0,0000]`) | `0,0000` (`[0,0000; 0,0000]`) |

*(Trên từng miền ở `100%`: `QPAF-SA − static` đạt `+0,0051 [-0,0046; +0,0130]` ở `Physics` và **`+0,0207 [+0,0059; +0,0362]`** ở `Energy`; ở `Macro-2` là `+0,0129 [+0,0042; +0,0214]`.)*

### 4.3. Hàng chẩn đoán replay chuyển ngưỡng `ViDoSeek val_clean` (`24,56%`) sang `EN→FR` live

| Nhánh (`tau_val_clean_25pct`, `dev = 42/171 = 24,56%`) | Độ trễ live | `Physics` (`k/302`, tỷ lệ, dịch chuyển, `nDCG` / `Hit@1`) | `Energy` (`k/308`, tỷ lệ, dịch chuyển, `nDCG` / `Hit@1`) | `Live Pooled` (`k/610`, tỷ lệ, dịch chuyển, `nDCG` / `Hit@1`) | `Macro-2` (tỷ lệ, dịch chuyển, `nDCG` / `Hit@1`) |
|---|---|---|---|---|---|
| `static` (`tau = 0,062970`) | Không áp dụng (replay) | `230/302 = 76,16%` (`+51,60 đpt`), `0,4878` / `45,36%` | `201/308 = 65,26%` (`+40,70 đpt`), `0,5693` / `55,52%` | **`431/610 = 70,66%` (`+46,09 đpt`)**, `0,5290` / `50,49%` | `70,71%` (`+46,15 đpt`), `0,5286` / `50,44%` |
| `qpaf_sa` (`tau = 0,062589`) | Không áp dụng (replay) | `217/302 = 71,85%` (`+47,29 đpt`), `0,4896` / `46,69%` | `183/308 = 59,42%` (`+34,85 đpt`), `0,5831` / `56,17%` | **`400/610 = 65,57%` (`+41,01 đpt`)**, `0,5368` / `51,48%` | `65,63%` (`+41,07 đpt`), `0,5364` / `51,43%` |

---

## 5. KẾT QUẢ 2 — Phép Đo Live 8 Nhánh Với Ngưỡng Khóa (Số Lượt Gọi, Độ Trễ Warm & Phán Quyết 2 Lớp)

Mục 5 báo cáo **duy nhất 8 nhánh live thực sự được bấm giờ trên `NVIDIA L4`**. Chi phí vận hành `L4 USD / 1.000 câu` dưới đây tính thuần từ độ trễ warm suy luận từng câu (`mean_ms × $0,000206`), **tách biệt hoàn toàn** khỏi thời gian dựng chỉ mục/nạp mô hình offline (`offline_seconds`) và tổng chi phí GPU cả thí nghiệm ở Mục 6.

### 5.1. Chất lượng, tỷ lệ gọi Qwen và độ trễ warm toàn yêu cầu của đúng 8 nhánh live

| Phạm vi | Nhánh live được bấm giờ | Lượt gọi Qwen (`%`) | `nDCG@10` | `Hit@1` | `Hit@3` | `R@1` | `R@20` | `mean` ms/câu | `p50` ms | `p95` ms | `GPU-s / 1.000 câu` | `L4 USD / 1.000 câu` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Live Pooled` (`610`q, `K=45`)** | `static_0` (chỉ tầng 1) | `0` (`0,00%`) | `0,4591` | `42,30%` | `66,39%` | `18,60%` | `65,26%` | `121,89` | `131,22` | `141,44` | `121,89` | `$0,0251` |
| `Live Pooled` (`610`q, `K=45`) | `qpaf_sa_0` (chỉ tầng 1) | `0` (`0,00%`) | `0,4619` | `41,64%` | `65,90%` | `18,16%` | `66,53%` | `123,33` | `132,67` | `143,94` | `123,33` | `$0,0254` |
| `Live Pooled` (`610`q, `K=45`) | `static_router_25pct` | `204` (`33,44%`) | `0,4941` | `47,70%` | `70,82%` | `21,24%` | `65,26%` | `1.085,64` | `134,95` | `4.798,81` | `1.085,64` | `$0,2236` |
| `Live Pooled` (`610`q, `K=45`) | `qpaf_sa_router_25pct` | `181` (`29,67%`) | `0,4921` | `45,90%` | `69,67%` | `20,45%` | `66,53%` | `1.000,51` | `136,35` | `4.771,60` | `1.000,51` | `$0,2061` |
| `Live Pooled` (`610`q, `K=45`) | **`static_router_tol`** *(chính)* | `541` (`88,69%`) | `0,5430` | `52,13%` | `76,89%` | `24,60%` | `65,26%` | `2.886,74` | `2.359,44` | `4.845,18` | `2.886,74` | `$0,5947` |
| `Live Pooled` (`610`q, `K=45`) | **`qpaf_sa_router_tol`** *(chính)* | `531` (`87,05%`) | **`0,5572`** | **`54,26%`** | **`78,69%`** | `25,32%` | `66,53%` | **`2.866,93`** | `2.378,64` | `4.852,08` | `2.866,93` | `$0,5906` |
| `Live Pooled` (`610`q, `K=45`) | `static_100` *(mốc tham chiếu Qwen 100%)* | `610` (`100,00%`) | `0,5516` | `52,95%` | `77,54%` | `25,15%` | `65,26%` | `3.277,00` | `3.305,29` | `4.849,09` | `3.277,00` | `$0,6751` |
| `Live Pooled` (`610`q, `K=45`) | `qpaf_sa_100` *(mốc tham chiếu Qwen 100%)* | `610` (`100,00%`) | `0,5646` | `54,75%` | `79,34%` | `25,84%` | `66,53%` | `3.312,50` | `3.445,26` | `4.858,67` | `3.312,50` | `$0,6824` |
| **`Macro-2` (`K=45`)** | `static_0` / `qpaf_sa_0` | `0,00%` / `0,00%` | `0,4590` / `0,4618` | `42,31%` / `41,66%` | `66,43%` / `65,94%` | `18,56%` / `18,13%` | `65,23%` / `66,50%` | `121,75` / `123,18` | `116,63` / `117,96` | `140,86` / `143,09` | `121,75` / `123,18` | `$0,0251` / `$0,0254` |
| `Macro-2` (`K=45`) | `static_router_25pct` / `qpaf_sa_router_25pct` | `33,51%` / `29,72%` | `0,4939` / `0,4919` | `47,69%` / `45,89%` | `70,84%` / `69,68%` | `21,17%` / `20,40%` | `65,23%` / `66,50%` | `1.083,32` / `998,08` | `132,75` / `133,77` | `3.627,72` / `3.625,98` | `1.083,32` / `998,08` | `$0,2232` / `$0,2056` |
| `Macro-2` (`K=45`) | `static_router_tol` / `qpaf_sa_router_tol` | `88,71%` / `87,07%` | `0,5425` / `0,5567` | `52,07%` / `54,20%` | `76,89%` / `78,68%` | `24,51%` / `25,23%` | `65,23%` / `66,50%` | `2.875,85` / `2.856,31` | `3.248,90` / `3.262,33` | `3.720,53` / `3.732,17` | `2.875,85` / `2.856,31` | `$0,5924` / `$0,5884` |
| `Macro-2` (`K=45`) | `static_100` / `qpaf_sa_100` | `100,00%` / `100,00%` | `0,5511` / `0,5640` | `52,88%` / `54,69%` | `77,54%` / `79,33%` | `25,06%` / `25,74%` | `65,23%` / `66,50%` | `3.264,01` / `3.299,73` | `3.296,19` / `3.318,29` | `3.725,26` / `3.761,95` | `3.264,01` / `3.299,73` | `$0,6724` / `$0,6797` |
| **`Physics` (`302`q, `K=19`)** | `static_0` / `qpaf_sa_0` | `0` (`0,00%`) / `0` (`0,00%`) | `0,4526` / `0,4530` | `43,38%` / `43,71%` | `70,53%` / `69,87%` | `14,39%` / `14,48%` | `62,93%` / `62,53%` | `107,84` / `108,79` | `98,66` / `99,80` | `135,61` / `137,47` | `107,84` / `108,79` | `$0,0222` / `$0,0224` |
| `Physics` (`302`q, `K=19`) | `static_router_25pct` / `qpaf_sa_router_25pct` | `123` (`40,73%`) / `105` (`34,77%`) | `0,4730` / `0,4659` | `46,03%` / `45,03%` | `73,18%` / `70,86%` | `14,79%` / `14,62%` | `62,93%` / `62,53%` | `846,59` / `751,97` | `129,45` / `129,71` | `2.420,75` / `2.417,45` | `846,59` / `751,97` | `$0,1744` / `$0,1549` |
| `Physics` (`302`q, `K=19`) | `static_router_tol` / `qpaf_sa_router_tol` | `275` (`91,06%`) / `269` (`89,07%`) | `0,4958` / `0,5024` | `46,03%` / `48,01%` | `77,15%` / `77,81%` | `15,42%` / `15,75%` | `62,93%` / `62,53%` | `1.768,59` / `1.777,12` | `1.833,57` / `1.874,33` | `2.572,00` / `2.595,82` | `1.768,59` / `1.777,12` | `$0,3643` / `$0,3661` |
| `Physics` (`302`q, `K=19`) | `static_100` / `qpaf_sa_100` | `302` (`100,00%`) / `302` (`100,00%`) | `0,4994` / `0,5045` | `46,03%` / `47,68%` | `77,15%` / `77,81%` | `15,42%` / `15,71%` | `62,93%` / `62,53%` | `1.943,58` / `2.001,16` | `1.880,58` / `1.921,84` | `2.582,75` / `2.652,13` | `1.943,58` / `2.001,16` | `$0,4004` / `$0,4122` |
| **`Energy` (`308`q, `K=26`)** | `static_0` / `qpaf_sa_0` | `0` (`0,00%`) / `0` (`0,00%`) | `0,4655` / `0,4707` | `41,23%` / `39,61%` | `62,34%` / `62,01%` | `22,73%` / `21,78%` | `67,54%` / `70,46%` | `135,66` / `137,58` | `134,59` / `136,12` | `146,11` / `148,72` | `135,66` / `137,58` | `$0,0279` / `$0,0283` |
| `Energy` (`308`q, `K=26`) | `static_router_25pct` / `qpaf_sa_router_25pct` | `81` (`26,30%`) / `76` (`24,68%`) | `0,5148` / `0,5179` | `49,35%` / `46,75%` | `68,51%` / `68,51%` | `27,56%` / `26,18%` | `67,54%` / `70,46%` | `1.320,04` / `1.244,20` | `136,06` / `137,82` | `4.834,69` / `4.834,51` | `1.320,04` / `1.244,20` | `$0,2719` / `$0,2563` |
| `Energy` (`308`q, `K=26`) | `static_router_tol` / `qpaf_sa_router_tol` | `266` (`86,36%`) / `262` (`85,06%`) | `0,5892` / `0,6111` | `58,12%` / `60,39%` | `76,62%` / `79,55%` | `33,60%` / `34,71%` | `67,54%` / `70,46%` | `3.983,11` / `3.935,51` | `4.664,24` / `4.650,34` | `4.869,05` / `4.868,53` | `3.983,11` / `3.935,51` | `$0,8205` / `$0,8107` |
| `Energy` (`308`q, `K=26`) | `static_100` / `qpaf_sa_100` | `308` (`100,00%`) / `308` (`100,00%`) | `0,6029` / `0,6235` | `59,74%` / `61,69%` | `77,92%` / `80,84%` | `34,70%` / `35,78%` | `67,54%` / `70,46%` | `4.584,43` / `4.598,29` | `4.711,80` / `4.714,74` | `4.867,77` / `4.871,77` | `4.584,43` / `4.598,29` | `$0,9444` / `$0,9472` |

### 5.2. Hiệu số ghép cặp & Bootstrap cụm phân tầng (`10.000` lượt, `seed = 20261209`)

| Ngưỡng | Phạm vi | `SelfRetain(static)` (`vs static_100`: `ΔnDCG` / `ΔHit@1`) | `SelfRetain(qpaf_sa)` (`vs qpaf_sa_100`: `ΔnDCG` / `ΔHit@1`) | `DirectNI` (`qpaf_sa − static`: `ΔnDCG` / `ΔHit@1`) | `CallsReduced` (`Δ` tỷ lệ gọi `qpaf_sa − static`) | `LatencyFaster` (`Δms` ghép cặp `qpaf_sa − static`) |
|---|---|---|---|---|---:|---:|
| **`tau_tol`** *(chính)* | **`Live Pooled`** | **`-0,0087`** `[-0,0186; -0,0034]` / **`-0,82 đpt`** `[-1,61; -0,24]` | **`-0,0073`** `[-0,0143; -0,0032]` / `-0,49 đpt` `[-1,43; +0,22]` | **`+0,0143`** `[+0,0073; +0,0222]` / **`+2,13 đpt`** `[+0,68; +3,23]` | **`-1,64 đpt`** `[-2,96; -0,72]` | **`-19,82 ms`** `[-61,82; +18,82]` |
| `tau_tol` | `Macro-2` | `-0,0086` `[-0,0185; -0,0034]` / `-0,81 đpt` `[-1,60; -0,24]` | `-0,0073` `[-0,0142; -0,0032]` / `-0,48 đpt` `[-1,41; +0,22]` | `+0,0142` `[+0,0073; +0,0221]` / `+2,13 đpt` `[+0,68; +3,23]` | `-1,64 đpt` `[-2,97; -0,73]` | `-19,54 ms` `[-61,28; +18,90]` |
| `tau_tol` | `Physics` | `-0,0036` `[-0,0127; -0,0005]` / `0,00 đpt` `[0,00; 0,00]` | `-0,0021` `[-0,0067; +0,0009]` / `+0,33 đpt` `[0,00; +0,54]` | `+0,0065` `[+0,0009; +0,0147]` / `+1,99 đpt` `[0,00; +2,99]` | `-1,99 đpt` `[-4,35; -0,92]` | `+8,52 ms` `[-38,18; +34,65]` |
| `tau_tol` | `Energy` | `-0,0137` `[-0,0312; -0,0041]` / `-1,62 đpt` `[-3,20; -0,48]` | `-0,0125` `[-0,0255; -0,0048]` / `-1,30 đpt` `[-3,02; 0,00]` | `+0,0219` `[+0,0090; +0,0358]` / `+2,27 đpt` `[+0,43; +4,18]` | `-1,30 đpt` `[-2,76; 0,00]` | `-47,60 ms` `[-121,07; +24,22]` |
| **`tau_25pct`** | **`Live Pooled`** | `-0,0575` `[-0,0764; -0,0423]` / `-5,25 đpt` `[-8,22; -2,47]` | `-0,0724` `[-0,0964; -0,0553]` / `-8,85 đpt` `[-12,54; -5,63]` | `-0,0019` `[-0,0129; +0,0062]` / `-1,80 đpt` `[-3,47; -0,63]` | `-3,77 đpt` `[-6,22; -0,38]` | `-85,14 ms` `[-182,36; +2,59]` |
| `tau_25pct` | `Macro-2` | `-0,0572` `[-0,0760; -0,0421]` / `-5,19 đpt` `[-8,14; -2,44]` | `-0,0721` `[-0,0959; -0,0550]` / `-8,79 đpt` `[-12,46; -5,58]` | `-0,0020` `[-0,0129; +0,0062]` / `-1,80 đpt` `[-3,46; -0,62]` | `-3,79 đpt` `[-6,24; -0,40]` | `-85,23 ms` `[-181,71; +2,50]` |
| `tau_25pct` | `Physics` | `-0,0264` `[-0,0435; -0,0177]` / `0,00 đpt` `[-1,96; +2,05]` | `-0,0386` `[-0,0647; -0,0239]` / `-2,65 đpt` `[-5,88; +1,30]` | `-0,0071` `[-0,0209; +0,0023]` / `-0,99 đpt` `[-3,23; +0,66]` | `-5,96 đpt` `[-8,71; +0,65]` | `-94,62 ms` `[-150,93; +28,47]` |
| `tau_25pct` | `Energy` | `-0,0881` `[-0,1220; -0,0592]` / `-10,39 đpt` `[-15,94; -5,12]` | `-0,1056` `[-0,1486; -0,0748]` / `-14,94 đpt` `[-21,83; -9,68]` | `+0,0031` `[-0,0154; +0,0167]` / `-2,60 đpt` `[-5,21; -0,82]` | `-1,62 đpt` `[-5,76; +1,53]` | `-75,84 ms` `[-262,47; +60,55]` |

### 5.3. Ma trận phán quyết tiền đăng ký trên `tau_tol` và độ dịch chuyển tỷ lệ gọi ở `tau_25pct`

| Tiêu chí phán quyết trên `tau_tol` | `Live Pooled` (CI95 / Điểm) | `Physics` (`K=19`) | `Energy` (`K=26`) | Kết luận tổng thể (`live-results.json["verdicts"]`) |
|---|---|---|---|---|
| `SelfRetain(static)` (`CI_low > -0,005` & `-1,0 đpt`) | `False` (`Point: False`) | `False` (`Point: True`) | `False` (`Point: False`) | Trượt cả CI lẫn điểm trên `Pooled` (`-0,0087 < -0,005`) |
| `SelfRetain(qpaf_sa)` (`CI_low > -0,005` & `-1,0 đpt`) | `False` (`Point: False`) | `False` (`Point: True`) | `False` (`Point: False`) | Trượt cả CI lẫn điểm trên `Pooled` (`-0,0073 < -0,005`) |
| `DirectNI` (`CI_low > -0,005` & `-1,0 đpt`) | **`True`** (`Point: True`) | **`True`** (`Point: True`) | **`True`** (`Point: True`) | `QPAF-SA` thắng trực tiếp `static` trên cùng `tau_tol` |
| `CallsReduced` (`CI_high < 0,0`) | **`True`** (`Point: True`) | **`True`** (`Point: True`) | `False` (`Point: True`) | Giảm trên `Pooled` (`87,05%` vs `88,69%`), nhưng không đủ khi `SelfRetain` trượt |
| `LatencyFaster` (`CI_high < 0,0`) | **`False`** (`Point: True`) | **`False`** (`Point: False`) | **`False`** (`Point: True`) | **`raw_latency_faster = False`** (`CI95` cắt `0` ở cả `Pooled` & 2 miền) |
| **Phán quyết chính** | **`CALL_SAVING_NOT_CONFIRMED`** · **`LIVE_LATENCY_FASTER_NOT_CONFIRMED`** | — | — | `k1_guard_triggered = false` (`K=19, 26`) |

**Đo độ dịch chuyển tỷ lệ gọi `tau_25pct` (`EN→EN` `dev_rate_actual = 241/965 = 24,97%` → `EN→FR` live):**
- **`static` (`tau = 0,018972`, `dev_rate_actual = 24,97%`):** `Physics = 40,73%` (`+15,75 điểm %`), `Energy = 26,30%` (`+1,32 điểm %`), `Live Pooled = 33,44%` (**`+8,47 điểm %`**), `Macro-2 = 33,51%` (`+8,54 điểm %`).
- **`qpaf_sa` (`tau = 0,024830`, `dev_rate_actual = 24,97%`):** `Physics = 34,77%` (`+9,79 điểm %`), `Energy = 24,68%` (`-0,30 điểm %`), `Live Pooled = 29,67%` (**`+4,70 điểm %`**), `Macro-2 = 29,72%` (`+4,75 điểm %`).

---

## 6. Kiểm toán Ngân sách GPU Modal L4 (`budget-ledger.json`), Bản Bổ Sung Phê Duyệt & Tách Rời Ba Lớp Chi Phí

### 6.1. Sổ cái escrow đầy đủ 9 container L4 (`$4,1878 / $4,8000` USD)

- **Bản bổ sung vận hành được người dùng phê duyệt (2026-12-10):** Với cấu hình khóa ban đầu (`CAP_USD = 3,50` USD, `SHARD_TIMEOUT_SECONDS = 2.400 s`), miền `Physics` (`3` shard) hoàn tất ở `$0,8902`, còn lượt thử `Energy` #1 ([`ap-GReYxTakBUylrisxw9qTeo`](https://modal.com/apps/tlcn-group1/main/ap-GReYxTakBUylrisxw9qTeo)) chạm giới hạn `2.400 s` ở `query 80/103` (shard `0–1`) và `query 80/102` (shard `2`) do tập `report` tiếng Pháp `2.225` trang cho độ trễ warm ở Qwen `100%` tới `4.598,29 ms/câu` (gấp `2,30×` so với `2.001,16 ms/câu` trên `slides` `1.674` trang của `Physics`), được đối soát 100% escrow (`3 × 2.520 s = $1,5574`). Sau khi người dùng phê duyệt nâng trần lên **`CAP_USD = 4,80` USD** và **`SHARD_TIMEOUT_SECONDS = 3.600` giây** (commit `cf65f62`, giữ nguyên 100% policy, manifest và `physics_predictions.json`), lượt thử `Energy` #2 ([`ap-667kL9AWWmHMUjbx0CpL5l`](https://modal.com/apps/tlcn-group1/main/ap-667kL9AWWmHMUjbx0CpL5l)) hoàn tất toàn bộ 3 shard.

| Đợt & Shard | Trạng thái (`budget-ledger.json`) | Modal App / Nhật ký | Container / Local wall (`s`) | `billed_gpu_seconds` | Chi phí (`$0,000206/s`) |
|---|---|---|---:|---:|---:|
| `physics` · `shard-00` (`101`q) | `completed` | [`ap-Xsg6YtbAJo5fELhKg05wbJ`](https://modal.com/apps/tlcn-group1/main/ap-Xsg6YtbAJo5fELhKg05wbJ) · [calls](evidence/live-physics.calls.json) · [log](evidence/live-physics.log) | `1.562,88` / `1.584,82` | `1.584,82` | `$0,3265` |
| `physics` · `shard-01` (`101`q) | `completed` | như trên | `1.358,00` / `1.374,36` | `1.374,36` | `$0,2831` |
| `physics` · `shard-02` (`100`q) | `completed` | như trên | `1.346,85` / `1.361,98` | `1.361,98` | `$0,2806` |
| `energy` lượt #1 · `shard-00..02` (`3` shard) | `timeout_or_cancelled` (`2.400 s`) | [`ap-GReYxTakBUylrisxw9qTeo`](https://modal.com/apps/tlcn-group1/main/ap-GReYxTakBUylrisxw9qTeo) · [calls](evidence/live-energy-attempt1-timeout.calls.json) · [log](evidence/live-energy-attempt1-timeout.log) | `null` / `2.408,88`–`2.491,73` | `3 × 2.520,00 = 7.560,00` | `$1,5574` (`3 × $0,5191`) |
| `energy` lượt #2 · `shard-00` (`103`q) | `completed` (`3.600 s`) | [`ap-667kL9AWWmHMUjbx0CpL5l`](https://modal.com/apps/tlcn-group1/main/ap-667kL9AWWmHMUjbx0CpL5l) · [calls](evidence/live-energy.calls.json) · [log](evidence/live-energy.log) | `2.848,90` / `2.874,87` | `2.874,87` | `$0,5922` |
| `energy` lượt #2 · `shard-01` (`103`q) | `completed` (`3.600 s`) | như trên | `2.778,44` / `2.804,37` | `2.804,37` | `$0,5777` |
| `energy` lượt #2 · `shard-02` (`102`q) | `completed` (`3.600 s`) | như trên | `2.741,63` / `2.768,59` | `2.768,59` | `$0,5703` |
| **Tổng thực đo 9 container (toàn thí nghiệm)** | **6 `completed` + 3 `timeout_or_cancelled`** | `active_reserved_usd = $0,0000` | Hoàn tất: `12.768,99 s` (`$2,6304`) | **`20.328,99`** | **`$4,1878 / $4,8000`** *(còn `$0,6122`)* |

### 6.2. Tách rời ba lớp chi phí & thời gian dựng chỉ mục `offline_seconds`

1. **Tổng chi phí GPU toàn thí nghiệm:** **`$4,1878` USD** (`20.328,99` L4-giây gồm cả `3` container timeout ở lượt #1, riêng `6` container hoàn tất của `Physics` + `Energy` = `12.768,99 s` = `$2,6304` USD: `Physics` `$0,8902` + `Energy` `$1,7403`).
2. **Chi phí dựng chỉ mục & khởi tạo ngoài cửa sổ warm (`offline_seconds`, trung vị thành phần qua 3 shard, nằm ngoài độ trễ per-query ở Mục 5.1):**
   - `Physics` (`1.674` trang): `load_corpus_and_bm25 = 9,30 s`, `load_models = 20,58 s`, `encode_page_index = 411,46 s`, `warmup = 11,96 s`.
   - `Energy` (`2.225` trang): `load_corpus_and_bm25 = 13,91 s`, `load_models = 20,82 s`, `encode_page_index = 681,11 s`, `warmup = 24,00 s`.
3. **Chi phí vận hành suy luận warm trên `1.000` câu (`L4 USD / 1.000 câu` ở Mục 5.1):** dao động từ `$0,0251` (`static_0`) đến `$0,6824` (`qpaf_sa_100`) trên `Live Pooled` (`$0,5906` cho `qpaf_sa_router_tol` và `$0,5947` cho `static_router_tol`).

---

## 7. Hướng dẫn tái lập tham số hóa & Kiểm chứng độc lập 8 hạng mục

Toàn bộ kết quả trên git có thể được kiểm chứng độc lập trên **fresh clone không cần `.cache/`** bằng [verify_bundle.py](evidence/verify_bundle.py) qua 8 hạng mục: (1) chạy lại toàn bộ 77 unit test (`23` router + `20` multiseed + `22` ablation + `12` external), (2) chuỗi policy–niêm phong–`sealed_utc < opened_utc`, (3) quét đệ quy 0 trường cấm / 0 `NaN`/`Inf` / 0 đường dẫn người dùng / kiểm pin 2 tập HF, (4) tái tính độc lập `100%` điểm nhánh, `10.000`-draw bootstrap CI (`<= 1e-12`), phán quyết 2 lớp + độ trễ, replay cùng quota & xác nhận replay không mang độ trễ live **chỉ từ `bootstrap_inputs`**, (5) đối soát sổ cái 9 container `<= $4,80` & tách rời chi phí, (6) vệ sinh git, (7) kiểm tra mọi liên kết Markdown & URL Modal, và (8) khớp SHA-256 [hashes.json](evidence/hashes.json) dưới `--check-hashes`.

```powershell
$repoRoot = (git rev-parse --show-toplevel).Trim()
# Nếu chạy trong git worktree và .cache/ nằm tại main checkout khác, trỏ $dataRoot tới thư mục chứa .cache/
$dataRoot = $repoRoot
$task = "$repoRoot/docs/reports/tasks/qpaf-router-live-20261210"
$tmp = "$dataRoot/.cache/qpaf-router-live-20261210/repro-check"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

# 1. Xác minh toàn bộ unit test + kiểm chứng độc lập 8 hạng mục & SHA-256 manifest
python -W error -m unittest "$task/evidence/test_router.py" -v
python "$task/evidence/verify_bundle.py" --check-hashes
python "$task/evidence/verify_bundle.py" --check-hashes --require-local-cache --check-branch-base

# 2. Tái chạy offline ($0 GPU) và mở lại live sealed predictions vào đường dẫn tạm $tmp (không ghi đè bản gốc)
python "$task/evidence/router_engine.py" analyze-offline `
  --phase1-cache "$dataRoot/.cache/controlled-ablation-20261209" `
  --phase1-policy "$repoRoot/docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/frozen-policy.json" `
  --raw-scores "$dataRoot/.cache/m52-inputs/raw_scores.parquet" `
  --queries-json "$dataRoot/data/raw/vidoseek-e91a92b/vidoseek.json" `
  --ocr "$dataRoot/results/m2.6/RUN-QPAF-M2_6-FULL-OCR-001-20261019T135838Z-A01/output/resolved_pages.json" `
  --out "$tmp/offline-router-analysis-repro.json"

python "$task/evidence/router_engine.py" open `
  --physics-predictions "$dataRoot/.cache/qpaf-router-live-20261210/live/physics_predictions.json" `
  --energy-predictions "$dataRoot/.cache/qpaf-router-live-20261210/live/energy_predictions.json" `
  --seal "$task/evidence/live-predictions.seal.json" `
  --policy "$task/evidence/frozen-policy.json" `
  --manifest "$task/evidence/live-queries-manifest.json" `
  --qrels-cache-dir "$dataRoot/.cache/qpaf-router-live-20261210/live/_qrels_downloads" `
  --repo-root "$repoRoot" `
  --out "$tmp/live-results-repro.json"
```

---

## 8. Gợi ý luận điểm bảo vệ & cập nhật bản Word Mục 6

1. **Tổng hợp công bằng cho toàn luận văn (Giai đoạn 1 + Mục 3 + Mục 4):**
   - Trong [Giai đoạn 1](../qpaf-controlled-ablation-20261209/README.md) (có `Qwen3-Reranker-4B` trên `965` câu `ViDoRe V3`), hiệu năng tăng chủ lực đến từ `Qwen3-Reranker-4B` (`+0,0815` nDCG@10), trong khi ở [Mục 3](../qpaf-qarf-multiseed-20261209/README.md) (tắt Qwen trên `584` câu xác nhận) gate học không vượt `trained static` ở top-1 tầng 1 mà chỉ nhỉnh mô tả ở `Recall@20`.
   - Trong **Mục 4** (kiểm chứng trực tiếp bộ định tuyến chọn lọc Qwen trên `610` câu `EN→FR` mới với `83` PDF / `45` cụm):
     - *Mặt tích cực có kiểm soát:* Phân tích offline trên `965` câu `EN→EN` cho thấy `gap` chọn câu cần Qwen vượt chọn ngẫu nhiên có ý nghĩa ở nửa giữa đường cong (`AURC_vs_random = +0,0076` nDCG@10 / `+2,11 đpt` Hit@1 cho `QPAF-SA`), và `LODO Ridge` đa kênh nâng tiếp lên `+0,0105`. Trên live `EN→FR` ở cùng quota `87,05%` (`tau_tol` matched), `QPAF-SA` vẫn vượt ngẫu nhiên cùng quota (`+0,0070 [+0,0009; +0,0113]` nDCG@10; `+1,39 đpt [+0,54; +2,04]` Hit@1) và vượt `static` (`+0,0150` nDCG@10, phản ánh phần lớn lợi thế `QPAF-SA` trên `Energy`).
     - *Giới hạn thực nghiệm trung thực khi ra live:* Khi khóa trước ngưỡng đơn biến từ `EN→EN` sang `EN→FR`: (i) ngay cả ngưỡng bảo toàn `tau_tol` (`~87%–89%` lượt gọi) vẫn làm rớt chất lượng trước mốc tham chiếu Qwen 100% quá biên dung sai (`SelfRetain = False` → **`CALL_SAVING_NOT_CONFIRMED`**), (ii) thời gian thực tế toàn yêu cầu trên `L4` không giảm có nghĩa (`-19,82 ms`, CI95 `[-61,82; +18,82]`, **`LIVE_LATENCY_FASTER_NOT_CONFIRMED`**), và (iii) ngưỡng chặt `25%` vừa dịch chuyển tỷ lệ gọi lên `29,67%–33,44%` (`EN→EN` → `EN→FR`) — thậm chí tới `65,57%–70,66%` nếu lấy từ `ViDoSeek` — vừa đánh rơi tới `-0,0724` nDCG@10.
2. **Cách trả lời hội đồng gọn gàng khi cập nhật Mục 6:**
   - Khẳng định đúng phạm vi: tín hiệu `gap` từ tầng 1 **có mang thông tin xếp hạng lợi ích reranker**, nhưng **một ngưỡng tĩnh đơn biến khóa trên một phân bố/ngôn ngữ (`EN→EN`) không tự tổng quát an toàn sang `EN→FR` khác thể loại văn bản (`slides`/`report`)**. Do đó, Mục 4 cung cấp bằng chứng định lượng rõ ràng để giữ phán quyết chặt chẽ (`NOT_CONFIRMED`), đồng thời mở ra hướng tiếp theo hợp lý: **bộ định tuyến đa đặc trưng (`LODO Ridge` hoặc học độ bất đồng giữa kênh) kèm hiệu chuẩn ngưỡng thích ứng miền**, thay vì giả định một ngưỡng tĩnh đơn biến là đủ.

---

## 9. Hồ sơ bằng chứng

- **Đặc tả, kế hoạch & quy trình:** [Đặc tả](superpowers/spec.md) · [Kế hoạch](superpowers/plan.md) · [Quy trình & biên nhận thực thi](evidence/workflow.md) · [Báo cáo Giai đoạn 1](../qpaf-controlled-ablation-20261209/README.md) · [Báo cáo Mục 3](../qpaf-qarf-multiseed-20261209/README.md)
- **Mã nguồn thực thi & kiểm thử:** [audit_live_sets.py](evidence/audit_live_sets.py) · [router_math.py](evidence/router_math.py) · [router_engine.py](evidence/router_engine.py) · [modal_live_router.py](evidence/modal_live_router.py) · [test_router.py](evidence/test_router.py) · [verify_bundle.py](evidence/verify_bundle.py)
- **Kiểm toán, chính sách, niêm phong & kết quả:** [live-overlap-audit.json](evidence/live-overlap-audit.json) · [live-queries-manifest.json](evidence/live-queries-manifest.json) · [offline-router-analysis.json](evidence/offline-router-analysis.json) · [frozen-policy.json](evidence/frozen-policy.json) · [live-predictions.seal.json](evidence/live-predictions.seal.json) · [live-results.json](evidence/live-results.json) · [budget-ledger.json](evidence/budget-ledger.json) · [live-physics-timing-summary.json](evidence/live-physics-timing-summary.json) · [live-energy-timing-summary.json](evidence/live-energy-timing-summary.json) · [verification.json](evidence/verification.json) · [hashes.json](evidence/hashes.json)
