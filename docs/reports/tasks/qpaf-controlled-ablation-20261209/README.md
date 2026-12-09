# Đối chứng có kiểm soát static fusion và QPAF với Qwen3-Reranker-4B

Phép đối chứng Giai đoạn 1 trả lời trực tiếp câu hỏi: **khi giữ nguyên ba kênh truy xuất (`BM25`, `BGE-M3`, `ColQwen2.5`), cùng tập ứng viên top-20, cùng `Qwen3-Reranker-4B`, cùng hệ số trộn $\lambda$ đã khóa và chấm 100% câu hỏi không router, việc thay gate QPAF bằng trọng số cố định (`static` `[0,0; 0,1; 0,9]`) làm thay đổi chất lượng xếp hạng bao nhiêu?** Toàn bộ giao thức, ranh giới 4 vùng nhãn và quy tắc kiểm định được khóa trước khi mở nhãn trong [đặc tả](superpowers/spec.md), [kế hoạch](superpowers/plan.md) và [cấu hình niêm phong](evidence/frozen-policy.json).

**Kết luận xác nhận chính (ViDoRe V3 pooled, Bảng A trên cùng shortlist $S = C_{\text{static}}$, 965 câu tiếng Anh / 93 PDF / 36 cụm tài liệu, $\lambda = 0,8$):** thay `QPAF-SA` bằng `static` **ĐẠT tiêu chí giữ được chất lượng (non-inferiority)** trên cả hai ngưỡng tiền đăng ký: $\Delta\text{nDCG@10} = \mathbf{-0,001470}$ (CI95 cụm $\mathbf{[-0,003536,\; -0,000091]}$, cận dưới $> -0,005$) và $\Delta\text{Hit@1} = \mathbf{-0,31\text{ điểm \%}}$ (CI95 cụm $\mathbf{[-0,84,\; +0,24]\text{ điểm \%}}$, cận dưới $> -1,0\text{ điểm \%}$) — tức hiệu số nDCG@10 **khác 0 có ý nghĩa thống kê** (CI95 loại trừ `0` ở $\alpha = 0,05$, nghiêng nhẹ về `QPAF-SA+Qwen4B`) nhưng **rất nhỏ về độ lớn thực hành** (nằm hoàn toàn trên biên `-0,005` và `Hit@1` CI95 $> -1,0\text{ điểm \%}$). Trong cùng tập top-20 đó, phần tăng áp đảo đến từ bản thân `Qwen3-Reranker-4B` (`static+Qwen4B − static` đạt **`+0,0815` nDCG@10** và **`+10,67 điểm %` Hit@1**). Ở chiều chọn shortlist (Bảng B/C), `QPAF-SA` và `QPAF-v1` cải thiện nhẹ độ phủ ứng viên top-20 (`Recall@20` tăng từ `68,11%` lên `69,37%` và `69,55%`), giúp đường ống tự nhiên đạt `+0,0042` (`QPAF-SA+Qwen4B`) và `+0,0096` (`QPAF-v1+Qwen4B`) nDCG@10 dù `Hit@1` gần như không đổi (`+0,00` đến `+0,52 điểm %`); lưu ý ở Bảng C (`static+Qwen4B − QPAF-SA+Qwen4B = -0,004163`, CI95 `[-0,006899, +0,000714]`), cận dưới vượt `-0,005` riêng do độ phủ `Recall@20` cao hơn của `QPAF-SA` (`69,37%` vs `68,11%`), tách biệt rõ tác động chọn shortlist khỏi phần trộn điểm trong $S$.

---

## 1. Kết quả xác nhận chính (Primary Confirmatory Test — ViDoRe V3 Pooled)

Phép kiểm xác nhận duy nhất theo [Đặc tả §5.2](superpowers/spec.md) đo trên **ViDoRe V3 pooled** (gộp 3 miền tiếng Anh chưa từng chạm nhãn: `hr`, `pharmaceuticals`, `industrial`, tổng **965 câu tiếng Anh**, **8.667 trang** từ **93 PDF corpus duy nhất** tạo thành **36 cụm tài liệu liên thông**). Chỉ số nDCG@10 dùng thang điểm thực tế `score ∈ {1, 2}` với ideal DCG trên toàn bộ `qrels` dương (`graded=True`), chia đều cùng một hệ số trộn $\lambda_{\text{transfer}} = 0,8$ khóa từ OOF 970 câu dev M2.8, bootstrap ghép cặp `10.000` lần theo cụm tài liệu (`seed = 20261209`).

| Phép kiểm & chiều so sánh | Giá trị điểm | CI95 cụm tài liệu (10.000 draws) | Thắng / Hòa / Thua | Ngưỡng kết luận | Trạng thái |
|---|---:|:---:|---:|---:|:---:|
| **Chiều quyết định:** `Δ = (static+Qwen4B\|S_static) − (QPAF-SA+Qwen4B\|S_static)` — **nDCG@10** | **`-0,001470`** | **`[-0,003536, -0,000091]`** | `104 / 738 / 123` | Cận dưới `> -0,005` | **ĐẠT** |
| **Chiều quyết định:** `Δ = (static+Qwen4B\|S_static) − (QPAF-SA+Qwen4B\|S_static)` — **Hit@1** | **`-0,31 điểm %`** | **`[-0,84 điểm %, +0,24 điểm %]`** | `4 / 954 / 7` | Cận dưới `> -1,0 điểm %` | **ĐẠT** |
| *Chiều đối dấu (bảo vệ F9−F7):* `(QPAF-SA+Qwen4B\|S_static) − (static+Qwen4B\|S_static)` — nDCG@10 | `+0,001470` | `[+0,000091, +0,003536]` | `123 / 738 / 104` | Mô tả đối chiếu | — |
| *Chiều đối dấu (bảo vệ F9−F7):* `(QPAF-SA+Qwen4B\|S_static) − (static+Qwen4B\|S_static)` — Hit@1 | `+0,31 điểm %` | `[-0,24 điểm %, +0,84 điểm %]` | `7 / 954 / 4` | Mô tả đối chiếu | — |
| **Đóng góp của riêng Qwen4B trong $S_{\text{static}}$:** `(static+Qwen4B − static)` — nDCG@10 / Hit@1 | **`+0,081483`** / **`+10,67 pp`** | `[+0,064481, +0,094571]` / `[+8,73, +12,35] pp` | `473/315/177` (nDCG) | Tham chiếu quy mô | — |
| **Kết luận chung phép kiểm xác nhận chính (`PRIMARY_CONFIRMATORY_TEST`)** | — | 965 câu, 36 cụm, $\lambda = 0,8$ | — | Cả 2 cận dưới đạt | **`PASSED`** |

- **Diễn giải thống kê vs thực hành:** Trong phép kiểm xác nhận chính ($\Delta\text{nDCG@10} = -0,001470$, CI95 $[-0,003536, -0,000091]$), hiệu số **khác 0 có ý nghĩa thống kê** ở $\alpha = 0,05$ (CI95 loại trừ `0`, cho thấy lợi thế rất nhỏ nghiêng về `QPAF-SA+Qwen4B`), nhưng **nhỏ về độ lớn thực hành** (cận dưới `-0,003536` vẫn cao hơn rõ rệt so với biên giữ chất lượng tiền đăng ký `-0,005`, đồng thời `Hit@1` CI95 `[-0,84, +0,24] điểm %` $> -1,0\text{ điểm \%}$).

> **Giải thích chênh lệch đếm PDF 93 vs 97:** Các tài liệu lập kế hoạch ban đầu ghi `97` (`16 + 53 + 28`) dựa theo số mục trả về của thư mục `pdfs/` trên Hugging Face. Khi kiểm tra trực tiếp toàn bộ cây tệp ở 3 revision đã pin, 4 mục không phải PDF là tệp metadata (`pdfs/metadata.csv` ở cả 3 miền và `pdfs/metadata_european-reports.json` ở `hr`), nên số PDF thực tế xuất hiện trong các shard corpus parquet là đúng **`93` (`14 hr + 52 pharmaceuticals + 27 industrial`)**, tương ứng `36` thành phần liên thông `(query_id, doc_id)`. Toàn bộ `965` câu tiếng Anh đều có tối thiểu 1 trang đúng (`0` câu zero-positive). [Số liệu ViDoRe](evidence/vidore-results.json) · [Tóm tắt Stage-1](evidence/vidore-stage1-summary.json) · [Xác minh độc lập](evidence/verification.json)

---

## 2. Kết quả đầy đủ ViDoRe V3 (Pooled & Trung bình Macro 3 miền)

### 2.1. Bảng A — Cô lập tác động trộn điểm của gate trên cùng shortlist $S$ ($\lambda = 0,8$)

Mọi cấu hình đều chỉ xếp hạng đúng 20 trang nằm trong shortlist cố định $S$ theo công thức $\text{score}_{\text{in-}S}$. Bản chính dùng $S = C_{\text{static}}$; bản độ nhạy dùng $S = C_{\text{QPAF-SA}}$.

| Bảng A | Cấu hình | Pooled nDCG@10 | Pooled Hit@1 | Pooled Hit@3 | Pooled R@1 | Pooled R@3 | Macro nDCG@10 | Macro Hit@1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| $S = C_{\text{static}}$ (chính) | `static\|S` ($\lambda=0$) | `0,5267` | `51,92%` | `71,50%` | `23,82%` | `38,40%` | `0,5196` | `51,42%` |
| $S = C_{\text{static}}$ (chính) | `QPAF-SA\|S` ($\lambda=0$) | `0,5291` | `50,67%` | `71,30%` | `23,02%` | `38,21%` | `0,5221` | `50,07%` |
| $S = C_{\text{static}}$ (chính) | `QPAF-v1\|S` ($\lambda=0$) | `0,5326` | `50,67%` | `71,92%` | `23,02%` | `38,64%` | `0,5261` | `50,11%` |
| $S = C_{\text{static}}$ (chính) | **`static+Qwen4B\|S`** | **`0,6081`** | **`62,59%`** | **`82,07%`** | `29,78%` | `46,48%` | `0,6024` | `62,18%` |
| $S = C_{\text{static}}$ (chính) | **`QPAF-SA+Qwen4B\|S`** | **`0,6096`** | **`62,90%`** | **`82,28%`** | `29,93%` | `46,72%` | `0,6037` | `62,48%` |
| $S = C_{\text{static}}$ (chính) | `QPAF-v1+Qwen4B\|S` | `0,6094` | `62,80%` | `82,18%` | `29,82%` | `46,67%` | `0,6036` | `62,43%` |
| $S = C_{\text{QPAF-SA}}$ (độ nhạy) | `static+Qwen4B\|S` | `0,6124` | `62,80%` | `81,97%` | `30,06%` | `46,78%` | `0,6069` | `62,39%` |
| $S = C_{\text{QPAF-SA}}$ (độ nhạy) | `QPAF-SA+Qwen4B\|S` | `0,6123` | `62,59%` | `82,07%` | `29,95%` | `47,17%` | `0,6068` | `62,18%` |
| $S = C_{\text{QPAF-SA}}$ (độ nhạy) | `QPAF-v1+Qwen4B\|S` | `0,6131` | `63,11%` | `81,87%` | `30,05%` | `47,06%` | `0,6078` | `62,74%` |

- Trên bản độ nhạy $S = C_{\text{QPAF-SA}}$ (pooled), `static+Qwen4B − QPAF-SA+Qwen4B` thậm chí hơi dương (`+0,000099` nDCG@10 `[-0,001530, +0,002122]`; `+0,21 điểm %` Hit@1 `[-0,53, +1,05]`), xác nhận việc dùng trọng số prior `static` khi trộn với điểm Qwen4B không làm mất chất lượng bên trong tập 20 trang.
- So với nhánh phụ `QPAF-v1` (pooled $S_{\text{static}}$): `static+Qwen4B − QPAF-v1+Qwen4B = -0,001254` nDCG@10 `[-0,004346, +0,002082]` và `-0,21 điểm %` Hit@1 `[-0,83, +0,76]`.

### 2.2. Bảng B — Cô lập chất lượng chọn top-20 shortlist (cố định bộ chấm cuối)

| Nguồn shortlist | R@20 | Hit@20 | Trang đúng TB / 20 | Jaccard vs `static` | Trang chung / khác | Thuần Qwen ($\lambda=1,0$) nDCG@10 / Hit@1 | Prior `static` ($\lambda=0,8$) nDCG@10 / Hit@1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `static` | `68,11%` | `91,50%` | `2,6912` | `1,0000` | `20,00 / 0,00` | `0,6057` / `62,07%` | `0,6081` / `62,59%` |
| **`QPAF-SA`** | **`69,37%`** | **`92,12%`** | **`2,7461`** | `0,7506` | `17,01 / 2,99` | `0,6095` / `61,66%` | **`0,6124`** / `62,80%` |
| `QPAF-v1` | `69,55%` | `92,33%` | `2,7306` | `0,5494` | `13,76 / 6,24` | `0,6129` / `62,49%` | `0,6162` / `63,21%` |

- `QPAF-SA` lọc shortlist đạt `Recall@20` cao hơn `static` **`+1,26 điểm %`** (`CI95 [+0,28, +1,83]` điểm %) và thêm trung bình `+0,0549` trang đúng mỗi câu. Chỉ riêng việc thay shortlist `static` → `QPAF-SA` trong khi **giữ nguyên prior `static` và cùng `Qwen4B` ($\lambda=0,8$)** đã tăng nDCG@10 thêm **`+0,004262`** (`0,608141 → 0,612403`, CI95 `[-0,000280, +0,006943]`).

### 2.3. Bảng C — Toàn đường ống tự nhiên (công thức toàn pool F9, $\lambda = 0,8$)

| Cấu hình | Pooled nDCG@10 | Pooled Hit@1 | Pooled Hit@3 | Pooled R@1 | Pooled R@3 | Pooled R@20 / Hit@20 | Macro nDCG@10 / Hit@1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `static` (chỉ tầng 1) | `0,5267` | `51,92%` | `71,50%` | `23,82%` | `38,40%` | `68,11%` / `91,50%` | `0,5196` / `51,42%` |
| `QPAF-SA` (chỉ tầng 1) | `0,5294` | `50,67%` | `71,30%` | `23,02%` | `38,21%` | `69,37%` / `92,12%` | `0,5225` / `50,07%` |
| `QPAF-v1` (chỉ tầng 1) | `0,5324` | `50,67%` | `71,92%` | `23,02%` | `38,52%` | `69,55%` / `92,33%` | `0,5261` / `50,11%` |
| **`static + Qwen4B`** | **`0,6081`** | **`62,59%`** | **`82,07%`** | `29,78%` | `46,48%` | `68,11%` / `91,50%` | `0,6024` / `62,18%` |
| **`QPAF-SA + Qwen4B`** | **`0,6123`** | **`62,59%`** | **`82,07%`** | `29,95%` | `47,17%` | `69,37%` / `92,12%` | `0,6068` / `62,18%` |
| `QPAF-v1 + Qwen4B` | `0,6178` | `63,11%` | `82,49%` | `30,27%` | `47,21%` | `69,55%` / `92,33%` | `0,6129` / `62,77%` |

- **Đối chiếu 2 chiều ở Bảng C (pooled):** `static+Qwen4B − QPAF-SA+Qwen4B` là **`-0,004163` nDCG@10** `[-0,006899, +0,000714]` và **`0,00 điểm %` Hit@1** `[-0,45, +0,66]`; theo chiều ngược `QPAF-SA+Qwen4B − static+Qwen4B` là **`+0,004163` nDCG@10** và `0,00 điểm %` Hit@1. Với `QPAF-v1+Qwen4B − static+Qwen4B`, hiệu số là **`+0,009643` nDCG@10** `[-0,000423, +0,015860]` và `+0,52 điểm %` Hit@1 `[-0,50, +1,10]`.
- **Lưu ý tách biệt Bảng A vs Bảng C (caveat đường ống toàn phần):** Trong khi **Bảng A** (trộn điểm trong cùng shortlist cố định) **đạt non-inferiority**, hiệu số đường ống toàn phần tự nhiên ở **Bảng C** `static+Qwen4B − QPAF-SA+Qwen4B` (`-0,004163`, CI95 `[-0,006899, +0,000714]`) có **cận dưới vượt quá biên `-0,005`**. Như đối chiếu với Bảng B chứng minh, phần chênh này phát sinh trực tiếp từ việc shortlist top-20 của `QPAF-SA` đạt `Recall@20` cao hơn nhẹ (**`69,37%` so với `68,11%`** của `static`), qua đó tách bạch rõ tác động của độ phủ shortlist khỏi phần trộn điểm gate bên trong shortlist.

---

## 3. Phân rã từng miền ViDoRe V3 (`hr`, `pharmaceuticals`, `industrial`)

Do số cụm tài liệu trên từng miền đơn khá nhỏ (`6`, `23`, `7` cụm), khoảng tin cậy theo miền đơn rộng hơn pooled (`36` cụm) và chỉ mang tính phân tích mô tả bổ trợ.

| Miền (HF revision pin) | Quy mô (câu / PDF / trang / cụm) | Bảng A ($S_{\text{static}}$): `static+Q4B` vs `SA+Q4B` | $\Delta$ Bảng A (`static+Q4B − SA+Q4B`) | Bảng B: R@20 (`static` / `SA` / `v1`) | Bảng C: `static+Q4B` / `SA+Q4B` / `v1+Q4B` (nDCG@10 \| Hit@1) |
|---|---|---|---:|---:|---|
| [`hr`](https://huggingface.co/datasets/vidore/vidore_v3_hr/tree/0cdf0979f2c5a0fd3e335e6373b9da48a9fe3bc3) | `318` / `14` / `1.110` / `6` | `0,6029` \| `62,26%` vs `0,6029` \| `62,26%` | `-0,000077` `[-0,0008, +0,0030]` / `0,00 pp` | `68,31%` / `70,27%` / `70,90%` | `0,6029\|62,26%` / `0,6082\|62,26%` / `0,6199\|63,52%` |
| [`pharmaceuticals`](https://huggingface.co/datasets/vidore/vidore_v3_pharmaceuticals/tree/3abd4aa8a9445fb5538a78a19ba50bd57bd22b5c) | `364` / `52` / `2.313` / `23` | `0,6706` \| `67,03%` vs `0,6740` \| `67,58%` | `-0,003335` `[-0,0068, +0,0000]` / `-0,55 pp` | `76,55%` / `76,74%` / `74,97%` | `0,6706\|67,03%` / `0,6713\|67,03%` / `0,6678\|66,48%` |
| [`industrial`](https://huggingface.co/datasets/vidore/vidore_v3_industrial/tree/e26c864724f5dd71a3d7d739272d95637764cee9) | `283` / `27` / `5.244` / `7` | `0,5337` \| `57,24%` vs `0,5343` \| `57,60%` | `-0,000637` `[-0,0029, +0,0005]` / `-0,35 pp` | `57,04%` / `58,87%` / `61,06%` | `0,5337\|57,24%` / `0,5410\|57,24%` / `0,5511\|58,30%` |

---

## 4. Tập trong miền tách sạch theo tài liệu — ViDoSeek `test_clean`

Từ `1.142` câu trên `290` PDF của M2.8 `EXPANSION-001` (`raw_scores.parquet` kiểm đúng SHA-256 `56d0c82e...`, OCR `resolved_pages.json` SHA-256 `d3a6b633...`), bộ tách [split_vidoseek.py](evidence/split_vidoseek.py) gom toàn bộ thành `290` thành phần liên thông rồi phân tầng thành `train_clean` (`743` câu, `189` PDF), `val_clean` (`171` câu, `43` PDF) và `test_clean` (**`228` câu, `58` PDF, `58` cụm**, `0` giao `doc_id` và `0` giao tiền tố `uid`). Hai gate được train lại từ đầu chỉ trên `train_clean`/`val_clean` (`QPAF-v1` chọn epoch 19 với `0,8603` nDCG@10 trên `val_clean`); quy tắc trung bình đối xứng trên `val_clean` khóa $\lambda_{\text{clean}} = 0,9$ (`0,926624`: static `0,926765`, QPAF-SA `0,926482`). Vì toàn bộ corpus ViDoSeek từng được nhóm khảo sát ở M2.8, tập này đóng vai trò **tái chia sạch trong miền**, không thay thế xác nhận ngoài miền ViDoRe V3. [Manifest tách sạch](evidence/vidoseek-clean-split-manifest.json) · [Kết quả `test_clean`](evidence/vidoseek-clean-results.json)

| Bảng | Cấu hình / Chỉ số ($\lambda_{\text{clean}} = 0,9$) | nDCG@10 | Hit@1 = R@1 | Hit@3 = R@3 | R@20 / Hit@20 | Ghi chú |
|---|---|---:|---:|---:|---:|---|
| Bảng A ($S_{\text{static}}$) & Bảng C | `static` / `QPAF-SA` (không Qwen) | `0,8828` / `0,8759` | `75,00%` / `74,56%` | `94,30%` / `92,54%` | `100,00%` / `100,00%` | `QPAF-SA` & `static` R@20 = 100% |
| Bảng A ($S_{\text{static}}$) & Bảng C | **`static + Qwen4B`** | **`0,9446`** | **`88,60%`** | **`96,49%`** | `100,00%` | $S_{\text{static}}$ trùng Bảng C |
| Bảng A ($S_{\text{static}}$) & Bảng C | **`QPAF-SA + Qwen4B`** | **`0,9462`** | **`89,04%`** | **`96,49%`** | `100,00%` | Thắng `static+Qwen4B` đúng **1/228 câu** (`w/t/l = 1/227/0`) |
| Bảng A ($S_{\text{static}}$) | `QPAF-v1\|S` / `QPAF-v1+Qwen4B\|S` | `0,8751` / `0,9411` | `74,56%` / `87,72%` | `92,54%` / `96,49%` | `100,00%` | Trên shortlist `static` |
| Bảng C (own top-20) | `QPAF-v1` / `QPAF-v1+Qwen4B` | `0,8751` / `0,9441` | `74,56%` / `89,04%` | `92,54%` / `96,05%` | `99,12%` | Bảng B: `QPAF-v1` Jaccard vs static `0,4975`; `SA` `0,8108` |
| Bảng B (thuần Qwen $\lambda=1,0$) | shortlist `static` / `QPAF-SA` / `QPAF-v1` | `0,9331` / `0,9332` / `0,9308` | `85,96%` / `85,96%` / `85,96%` | `96,05%` / `96,05%` / `95,61%` | — | Prior `static` $\lambda=0,9$: `0,9446` / `0,9446` / `0,9423` |

- Hiệu số `Δ = (static+Qwen4B|S_static) − (QPAF-SA+Qwen4B|S_static)` trên `test_clean`: **`-0,001619` nDCG@10** `[-0,005056, 0,0]` (`-0,44 điểm %` R@1 `[-1,37, 0,0]`; chiều ngược `+0,001619` / `+0,44 điểm %`). Mặc dù chỉ khác duy nhất 1/228 câu (`w/t/l = 0/227/1`), cận dưới bootstrap 58 cụm (`-0,005056` và `-1,37 điểm %`) chạm/vượt ngưỡng phụ `-0,005` / `-1,0 điểm %` (trạng thái phụ `passed=false`).

---

## 5. Chẩn đoán hậu nghiệm — ViDoSeek `TEST-172`

Tập `TEST-172` (`172` câu, `131` PDF, đã mở nhãn ở F9 lịch sử) được giữ làm **chẩn đoán hậu nghiệm** để kiểm chứng tái lập tất định và tách biệt hiệu ứng giữa $\lambda$ với cấu trúc gate.

1. **Khớp tất định lịch sử `<= 1e-12` ([vidoseek-historical-replay.json](evidence/vidoseek-historical-replay.json)):** Chấm lại trực tiếp tệp dự đoán đã lưu [test_predictions.csv.gz](../../../../results/lab/vidoseek/heldout/test_predictions.csv.gz) khớp [heldout_result.json](../../../../results/lab/vidoseek/heldout/heldout_result.json) với sai số tuyệt đối tối đa **`0,0`**: `static` `0,8255 / 65,12%`, `qarf` `0,8218 / 63,95%`, `qpaf` `0,8255 / 66,28%`, `f7_static_qwen4b` ($\lambda=0,8$) `0,8951 / 80,23%`, `f9_qpaf_qwen4b` ($\lambda=0,9$) `0,8980 / 81,98%`.
2. **Độ khớp điểm gate (83.119 dòng):** Tái tính `static` đạt max abs diff `0,0`, `QPAF-SA` đạt `1,17e-15`; M5.3 `QPAF-v1` epoch 9 trên 171 câu `val` đạt `0,866252` (`abs_diff = 4,44e-16`). [Tóm tắt gate](evidence/vidoseek-gates-summary.json)
3. **So sánh cùng $\lambda$ khóa ($\lambda = 0,8$) vs độ nhạy ($\lambda = 0,9$)** ([vidoseek-test172-results.json](evidence/vidoseek-test172-results.json)):
   - Ở **$\lambda = 0,8$** (Bảng A $S_{\text{static}}$): `static+Qwen4B` **`0,8926 / 79,65%`** vs `QPAF-SA+Qwen4B` **`0,8948 / 80,23%`** ($\Delta = -0,002249$ `[-0,007601, +0,001132]`, `-0,58 điểm %` `[-1,83, 0,0]`). Ở Bảng C ($\lambda = 0,8$): `static+Qwen4B = 0,8926 / 79,65%`, `QPAF-SA+Qwen4B = 0,8925 / 79,65%`, `QPAF-v1+Qwen4B = 0,8945 / 80,23%`.
   - Ở độ nhạy **$\lambda = 0,9$** (Bảng C): `QPAF-SA+Qwen4B@0.9` đạt **`0,8966 / 81,40%`**, **khớp chính xác con số L4 `ec12`** đã công bố tại [báo cáo TEST-172 ngày 02/12](../external-vidoseek-test172-20261202/README.md) (trong khi F9 lịch sử `0,8980 / 81,98%` được chấm bằng môi trường A10G `torch 2.11.0+cu130`), so với `static+Qwen4B@0.9 = 0,8937 / 80,81%`. Trong Bảng B, cả `static` và `QPAF-SA` đều đạt `R@20 = 97,67%` (Jaccard `0,7328`; thuần Qwen trên cả hai shortlist cho `0,8887 / 80,23%`).

---

## 6. Kiểm định sai số bf16, Cache cho Mục 3 & Mục 4 và Ngân sách Modal L4

### 6.1. Kiểm định sai số bf16 trên 20 cặp trùng cache `ec12`

| Hạng mục kiểm định | Giá trị đo | Ghi chú kỹ thuật & tác động sau mở nhãn |
|---|---|---|
| Tập mẫu đối chiếu `20` cặp trùng `ec12` ([bf16-parity](evidence/vidoseek-bf16-parity.json)) | `6/20` cặp lệch `0,0`; `mean_abs_diff = 0,0613`; `max_abs_diff = 0,15625` (`5` ULP bf16); `spearman_r = 0,9985` | Khác biệt `torch 2.7.1+cu126` & length-sorted batching trong `m22-modal.lock` so với `ec12` chấm từng cặp trên `torch 2.8.0`. Đổi 1 cặp ở mức `-8,1875` vs `-8,21875` (`1` ULP) |
| Tác động đo được trên `TEST-172` ([post-open](evidence/vidoseek-bf16-parity-postopen.json)) | **`\|ΔnDCG@10\| = 0,0`**, **`\|ΔRecall@1\| = 0,0`** tại cả $\lambda=0,8$ và $\lambda=0,9$ (`0` câu đổi điểm số) | Không ảnh hưởng kết luận trên ViDoSeek; toàn bộ **3 miền ViDoRe V3 chạy 100% đồng nhất trên cùng worker `modal_qwen_score.py` L4 (`torch 2.7.1+cu126`)** |

### 6.2. Tài nguyên Cache lưu bền vững cho Mục 3 & Mục 4 (chi phí GPU = 0)

Toàn bộ `raw_scores` top-200 của 3 kênh, điểm gate tầng 1 và điểm logit `Qwen3-Reranker-4B` hợp shortlist đã lưu bền vững trên Modal Volume `jev-khuong` (và phản chiếu phần điểm cục bộ ngoài git dưới `.cache/controlled-ablation-20261209/`), cùng **ngưỡng gap 25%** đã khóa sẵn trong [frozen-policy.json](evidence/frozen-policy.json) (`clean`: static `0,065104`, QPAF-SA `0,063022`, QPAF-v1 `0,063518`; `transfer`: static `0,046305`, QPAF-SA `0,050202`, QPAF-v1 `0,050878`) phục vụ trực tiếp Mục 3 (đo độ trễ) và Mục 4 (router):

- ViDoSeek union (4 shard Qwen, 11.700 cặp): `/jev/controlled-ablation-20261209/vidoseek-union/qwen-shard-00..03.json` ([manifest](evidence/vidoseek-cache-manifest.json))
- `vidore_v3_hr`: `/jev/controlled-ablation-20261209/vidore_v3_hr/stage1_cache.json.gz`, `union_pairs.json.gz`, `qwen-shard-00..03.json` (`8.659` cặp)
- `vidore_v3_pharmaceuticals`: `/jev/controlled-ablation-20261209/vidore_v3_pharmaceuticals/stage1_cache.json.gz`, `union_pairs.json.gz`, `qwen-shard-00..03.json` (`10.128` cặp)
- `vidore_v3_industrial`: `/jev/controlled-ablation-20261209/vidore_v3_industrial/stage1_cache.json.gz`, `union_pairs.json.gz`, `visual-shard-00..01.pt`, `qwen-shard-00..03.json` (`8.231` cặp)

### 6.3. Sổ cái chi phí Modal L4 thực đo (`budget-ledger.json`)

| Bước GPU (`step_id`) | Quy mô | L4 GPU-giây | Chi phí USD (`$0,000206/s`) | Modal App / Log |
|---|---|---:|---:|---|
| `vidoseek-train-gates` (CPU) | Fit sạch + parity 83.119 dòng | `0,00` (CPU) | `$0,0000` | [`ap-6MZwGqAW...`](https://modal.com/apps/tlcn-group1/main/ap-6MZwGqAWQk0LmmQLwXAv9m) · [log](evidence/vidoseek-train-gates.log) |
| `qwen-score:vidoseek-union` | `11.700` cặp (4 shard L4) | `1.027,85` | `$0,2117` | [`ap-GybtoaZY...`](https://modal.com/apps/tlcn-group1/main/ap-GybtoaZYRViZzL1ogPa1jP) · [log](evidence/vidoseek-qwen.log) |
| `vidore-stage1:vidore_v3_hr` | `1.110` trang / `318` câu (`1` shard) | `411,80` | `$0,0848` | [`ap-WZAWRkPr...`](https://modal.com/apps/tlcn-group1/main/ap-WZAWRkPrECRvUd7sRHRYBz) · [log](evidence/vidore-hr-stage1.log) |
| `qwen-score:vidore_v3_hr` | `8.659` cặp (4 shard L4) | `1.727,85` | `$0,3559` | [`ap-hOVBENPD...`](https://modal.com/apps/tlcn-group1/main/ap-hOVBENPDAx4PWrLbLabyJ4) · [log](evidence/vidore-hr-qwen.log) |
| `vidore-stage1:vidore_v3_pharmaceuticals` | `2.313` trang / `364` câu (`1` shard) | `697,08` | `$0,1436` | [`ap-sBsEs4d3...`](https://modal.com/apps/tlcn-group1/main/ap-sBsEs4d3aGmRJzXfyuGmoA) · [log](evidence/vidore-pharmaceuticals-stage1.log) |
| `qwen-score:vidore_v3_pharmaceuticals` | `10.128` cặp (4 shard L4) | `897,44` | `$0,1849` | [`ap-G2Tcnm7j...`](https://modal.com/apps/tlcn-group1/main/ap-G2Tcnm7jru9BQAlAR06sVp) · [log](evidence/vidore-pharmaceuticals-qwen.log) |
| `vidore-stage1:vidore_v3_industrial` | `5.244` trang / `283` câu (`2` visual shard) | `2.005,07` | `$0,4130` | [`ap-E2FEvdOV...`](https://modal.com/apps/tlcn-group1/main/ap-E2FEvdOVg7gcBlUv9OQwGU) · [log](evidence/vidore-industrial-stage1.log) |
| `qwen-score:vidore_v3_industrial` | `8.231` cặp (4 shard L4) | `1.409,97` | `$0,2905` | [`ap-6ZzSUqun...`](https://modal.com/apps/tlcn-group1/main/ap-6ZzSUqunQys5ZJ7ABXIy3i) · [log](evidence/vidore-industrial-qwen.log) |
| **Tổng thực đo toàn Giai đoạn 1** | **7 job GPU L4 (+1 job CPU)** | **`8.177,05`** | **`$1,6845 / $5,0000`** | Còn lại `$3,3155` · [Ledger](evidence/budget-ledger.json) |

---

## 7. Phạm vi, Hạn chế Trung thực và Lệnh Tái lập

- **Phạm vi ngôn ngữ & miền:** Xác nhận chính bao phủ toàn bộ 965 câu tiếng Anh trên 3 miền ViDoRe V3 (`hr`, `pharmaceuticals`, `industrial`). `energy` và `physics` có corpus tiếng Pháp nên chưa kiểm trong phép đo đơn ngữ Anh này.
- **Số cụm tài liệu theo từng miền đơn:** `hr` chỉ có `6` cụm và `industrial` chỉ có `7` cụm, nên kết luận tin cậy nhất nằm ở kết quả gộp `pooled` (`36` cụm, `93` PDF).
- **Khác biệt phần cứng lịch sử F9:** `heldout_result.json` (A10G `torch 2.11.0+cu130`) và L4 bf16 (`torch 2.7.1+cu126`) chênh `0,58 điểm %` R@1 (`81,98%` vs `81,40%` ở $\lambda=0,9$), hoàn toàn tách biệt khỏi phép so sánh đối chứng trong cùng worker đồng nhất trên ViDoRe V3.
- **Giai đoạn 1 không bật router:** Chấm `Qwen3-Reranker-4B` cho 100% câu trong shortlist 20 trang để cô lập trần chất lượng. Phân tích độ trễ end-to-end (Mục 3) và router giữ ngân sách (Mục 4) dùng tiếp cache sẵn có.
- **Tái chia `test_clean` là trong miền:** Dù đã khử sạch 100% rò rỉ 205 tài liệu M2.8, corpus ViDoSeek vẫn thuộc tập đã biết trước, nên mọi khẳng định tổng quát hóa được neo vào **ViDoRe V3 pooled**.

### Lệnh tái lập và xác minh từ gốc worktree (PowerShell)

```powershell
$repoRoot = (git rev-parse --show-toplevel).Trim()
# Nếu chạy trong git worktree và dữ liệu ngoài git (.cache/, data/raw/) đặt tại main checkout, thay $dataRoot = "<main-checkout-root>"
$dataRoot = $repoRoot
$task = "docs/reports/tasks/qpaf-controlled-ablation-20261209"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

# 1. Xác minh toàn bộ bộ test TDD (22 + 12 = 34 tests) và kiểm chứng độc lập + SHA-256 manifest
#    (Mặc định an toàn cho fresh clone & nhánh đã merge; thêm `--require-local-cache --check-branch-base` trên worktree gốc có cache cục bộ)
python -m unittest "$task/evidence/test_ablation.py" -v
python -m unittest tests/test_external_test172.py tests/test_external_upstream_export.py -v
python "$task/evidence/verify_bundle.py" --check-hashes

# 2. Chạy lại tách sạch ViDoSeek, lock-policy, replay lịch sử hoặc tái chấm vào đường dẫn mới (không ghi đè bản gốc)
$tmp = "scratch/repro-ablation"
python "$task/evidence/split_vidoseek.py" `
  --bundle "$repoRoot/results/m2.8/RUN-QPAF-M2_8-EXPANSION-001-20261021T042029Z-A01/bundle" `
  --vidoseek-json "$dataRoot/data/raw/vidoseek-e91a92b/vidoseek.json" `
  --raw-scores "$dataRoot/.cache/m52-inputs/raw_scores.parquet" `
  --ocr "$repoRoot/results/m2.6/RUN-QPAF-M2_6-FULL-OCR-001-20261019T135838Z-A01/output/resolved_pages.json" `
  --out-cache "$tmp/vidoseek_clean" `
  --manifest-out "$tmp/clean-split-manifest.json"

python "$task/evidence/ablation_engine.py" replay-historical `
  --predictions "$repoRoot/results/lab/vidoseek/heldout/test_predictions.csv.gz" `
  --qrels "$repoRoot/results/m2.8/RUN-QPAF-M2_8-EXPANSION-001-20261021T042029Z-A01/bundle/qrels_test_sealed.json" `
  --expected-result "$repoRoot/results/lab/vidoseek/heldout/heldout_result.json" `
  --out "$tmp/historical-replay.json"

# 3. Niêm phong & mở lại vào đường dẫn mới trên cache có sẵn (Modal worker yêu cầu volume jev-khuong & .venv/Scripts/modal.exe)
python "$task/evidence/ablation_engine.py" open `
  --predictions "$dataRoot/.cache/controlled-ablation-20261209/vidore_run/pooled/predictions.json" `
  --seal "$task/evidence/vidore-pooled-predictions.seal.json" `
  --policy "$task/evidence/frozen-policy.json" `
  --qrels "$dataRoot/.cache/controlled-ablation-20261209/vidore_run/pooled/qrels.json" `
  --page-to-doc "$dataRoot/.cache/controlled-ablation-20261209/vidore_run/pooled/page_to_doc.json" `
  --graded --out "$tmp/vidore-pooled-repro.json"
```

---

## 8. Hồ sơ bằng chứng

- **Báo cáo & đặc tả:** [Đặc tả](superpowers/spec.md) · [Kế hoạch](superpowers/plan.md) · [Quy trình & biên nhận](evidence/workflow.md) · [Báo cáo TEST-172 02/12](../external-vidoseek-test172-20261202/README.md)
- **Mã nguồn thực thi & kiểm chứng:** [split_vidoseek.py](evidence/split_vidoseek.py) · [ablation_math.py](evidence/ablation_math.py) · [ablation_engine.py](evidence/ablation_engine.py) · [budget_guard.py](evidence/budget_guard.py) · [modal_train_gates.py](evidence/modal_train_gates.py) · [modal_vidore_stage1.py](evidence/modal_vidore_stage1.py) · [modal_qwen_score.py](evidence/modal_qwen_score.py) · [test_ablation.py](evidence/test_ablation.py) · [verify_bundle.py](evidence/verify_bundle.py)
- **Dữ liệu kết quả & niêm phong:** [frozen-policy.json](evidence/frozen-policy.json) · [vidore-results.json](evidence/vidore-results.json) · [vidoseek-clean-results.json](evidence/vidoseek-clean-results.json) · [vidoseek-test172-results.json](evidence/vidoseek-test172-results.json) · [vidoseek-historical-replay.json](evidence/vidoseek-historical-replay.json) · [vidore-predictions.seal.json](evidence/vidore-predictions.seal.json) · [vidoseek-clean-predictions.seal.json](evidence/vidoseek-clean-predictions.seal.json) · [vidoseek-test172-predictions.seal.json](evidence/vidoseek-test172-predictions.seal.json) · [verification.json](evidence/verification.json) · [SHA-256 bằng chứng](evidence/hashes.json)
