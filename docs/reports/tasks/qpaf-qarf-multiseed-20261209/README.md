# Đối chứng đa seed và đa công thức giữa QPAF, QARF và trained static (tắt Qwen)

Báo cáo Mục 3 kiểm tra hai câu hỏi nền tảng khi **tắt hoàn toàn `Qwen3-Reranker-4B` và tắt router** (chỉ xét tầng 1 hợp ba kênh `BM25`, `BGE-M3`, `ColQwen2.5`) qua **3 seed (`20260820`, `20260821`, `20260822`)**, **2 công thức huấn luyện (`v1` không neo vs `SA` có static anchor)** và **2 nhánh đối chứng song song (`Tuned` tinh chỉnh công bằng vs `Shared-recipe` dùng chung recipe chuẩn `(lr=0,01; wd=0,0)`)**. Toàn bộ giao thức, ranh giới 5 vùng nhãn, lưới tinh chỉnh và ma trận kết luận được khóa trước trong [đặc tả](superpowers/spec.md), [kế hoạch](superpowers/plan.md) và [cấu hình niêm phong](evidence/frozen-policy.json) (`qrels_confirmation_read = false`).

## Tóm tắt điều hành (Executive Summary)

Trên **4 tập tiếng Anh xác nhận hoàn toàn chưa chạm nhãn** (`vidore_v3_finance_en`, `biomedical_lectures_eng_v2`, `esg_reports_eng_v2`, `economics_reports_eng_v2`; tổng **`584` câu, `68` PDF, `5.948` trang**, chấm `graded=True`, chi tiết tại [confirmation-results.json](evidence/confirmation-results.json)), hai nhánh `Tuned` và `Shared-recipe` **đồng thuận (`CONCORDANT`)** trên cả hai trục kết luận tiền đăng ký:

- **Trục 1 (`QPAF − QARF`, giá trị điều kiện theo từng trang):** **Hai nhánh `Tuned` và `Shared-recipe` đồng thuận: `NEITHER`.** Chưa xác lập được lợi thế tổng quát của điều kiện theo trang (`QPAF`) trước điều kiện theo câu hỏi (`QARF`) ở tầng 1 khi tắt Qwen qua cả công thức `v1` lẫn `SA`.
- **Trục 2 (`QPAF-SA − trained_static`, giá trị thực dụng ở tầng 1 khi tắt Qwen):** **Hai nhánh `Tuned` và `Shared-recipe` đồng thuận: `DEPLOYABLE_STAGE1_OPEN`.** Kiểm tra phụ hiệu chỉnh bội Bonferroni `97,5%` ($\alpha/2 = 0,025$) so với `trained static` cũng cho **`NEITHER`** ở cả hai nhánh. Phạm vi kết luận Trục 2 giới hạn nghiêm ngặt vào **lợi thế `nDCG@10` ở tầng 1 khi tắt Qwen** (không suy rộng ra đường ống đầy đủ có `Qwen3-Reranker-4B` đã đo ở [Giai đoạn 1](../qpaf-controlled-ablation-20261209/README.md)).
- **Cảnh báo cấu trúc cụm & quy tắc bảo vệ $K_{\text{finance\_en}} = 1$ (§5.2.3):** Đồ thị hai phía `(query_id, positive_doc_id)` nối toàn bộ `6` PDF của `finance_en` thành đúng **`1` thành phần liên thông** ($K_{\text{finance\_en}} = 1$, trọng số pooled `52,91%`) và `5` PDF của `economics` thành đúng **`1` thành phần liên thông** ($K_{\text{economics}} = 1$, trọng số pooled `9,93%`). Do đó `finance_en_variance_contribution = 0,0` (và đóng góp phương sai bootstrap của `economics` cũng bằng `0,0`); khoảng tin cậy `Confirmation Pooled` mang tính **có điều kiện trên cụm Finance (và cụm Economics) duy nhất đã quan sát** (`pooled_ci_conditional_on_single_finance_cluster = true`), toàn bộ phương sai bootstrap đến từ `biomedical` ($K=27$) và `esg` ($K=30$). Theo quy tắc khóa trước, mọi kết luận lặp lại qua tài liệu mới bắt buộc đồng thời `V2-pooled` đạt `PASS`.
- **Phân kỳ V2 (OCR Tesseract) vs V3 (markdown gốc) ở `v1` và mẫu hình nhất quán của `SA` qua cả 3 bộ đánh giá (`test_clean`, Phase-1 `ViDoRe V3`, Confirmation):**
  - Dưới công thức **`v1`** (không neo): `QARF-v1` sụp tối ưu hóa trên tập sạch (`best_epoch = 1` ở toàn bộ `18/18` lượt lưới trên `val_clean`), giúp `QPAF-v1` vượt trội `QARF-v1` trên các miền dùng OCR trong và ngoài miền: `ViDoSeek test_clean` (`+0,0750` `CI95 [+0,0410; +0,1094]` `Tuned`; `+0,1015` `[+0,0652; +0,1391]` `Shared-recipe`), `V2-pooled` (`+0,0926` `[+0,0566; +0,1283]` `Tuned`, `pass_base_v2_pooled = True`; `+0,1325` `[+0,0945; +0,1709]` `Shared-recipe`, `pass_base_v2_pooled = True`), và `Macro-4` nhánh `Shared-recipe` (`+0,0578` `[+0,0281; +0,0861]`). Trái lại, trên các miền **V3 markdown gốc** (`Phase-1 ViDoRe V3` và `finance_en`), `QARF-v1` vượt `QPAF-v1` (`-0,1155` `Tuned` / `-0,0883` `Shared-recipe` trên `finance_en`), kéo `Confirmation Pooled` về `-0,0175` `[-0,0345; -0,0007]` ở `Tuned` và `+0,0157` với `CI95` cắt `0` `[-0,0022; +0,0338]` ở `Shared-recipe` (dù đạt `3/3` seed `> 0` và vượt mốc tham chiếu độ lớn `+0,01` của G3, nhưng không đạt `CI95_lower > 0`).
  - Dưới công thức **`SA`** (neo `trained static = [0,0; 0,1; 0,9]`): `QPAF-SA` **không** vượt `QARF-SA` trên bất kỳ tập gộp nào trong cả 3 bộ đánh giá (`test_clean`, Phase-1 `ViDoRe V3`, `V2-pooled`, `Macro-4`, `Confirmation Pooled`: `-0,0245` `[-0,0295; -0,0192]` ở `Tuned` và `-0,0181` `[-0,0233; -0,0127]` ở `Shared-recipe`). Mang tính mô tả (không nằm trong phép so khóa trước để kết luận chính), `QARF-SA` đạt `nDCG@10` cao nhất trong 5 mô hình trên `Confirmation Pooled`, `Macro-4` và `V2-pooled`, đồng thời cao hơn `QPAF-SA` trên `V3-only` (trên `V3-only`, `QARF-v1` đạt giá trị mô tả cao nhất).
  - So với **`trained static`** ở tầng 1 khi tắt Qwen: cả `QPAF-SA` và `QPAF-v1` đều kém `trained static` về `nDCG@10` và `Hit@1` trên `Confirmation Pooled` (`QPAF-SA − trained_static = -0,0120` `[-0,0156; -0,0087]` ở `Tuned`; `-0,0076` `[-0,0110; -0,0045]` ở `Shared-recipe`), `Macro-4` và `V2-pooled`, nhưng có dấu hiệu tăng mô tả ở `Recall@20` (`+1,45 điểm %` ở `Shared-recipe QPAF-SA`, `+1,74` đến `+2,09 điểm %` ở `QPAF-v1`) — nhất quán với phát hiện ở Giai đoạn 1 rằng lợi thế của `QPAF` nghiêng về chọn shortlist top-20 hơn là thứ hạng top-1/`nDCG@10` ở tầng 1.
- **Nguyên tắc diễn giải thống kê bắt buộc (§5.3.5):** Không tính CI trực tiếp cho hiệu của hai hiệu ứng ($\Delta_{\text{Tuned}} - \Delta_{\text{Shared}}$ hay $\Delta_{v1} - \Delta_{SA}$), nên tuyệt đối **không** khẳng định *"phụ thuộc tinh chỉnh"*, *"biến mất khi tinh chỉnh"*, hay khác biệt có ý nghĩa thống kê giữa hai công thức hoặc hai nhánh.

---

## 1. Bảng 1 — Tóm tắt phán quyết tiền đăng ký & hai trục kết luận

Tất cả phán quyết sử dụng `Confirmation Pooled nDCG@10` trung bình 3 seed kết hợp quy tắc kiểm `V2-pooled` khi $K_{\text{finance\_en}} = 1$ (§5.2.3 & §5.3).

| Trục / Phép kiểm | Nhánh `Tuned` | Nhánh `Shared-recipe` | Đối chiếu hai nhánh | Tham chiếu độ lớn G3 (`+0,01`) & ghi chú |
|---|---|---|---|---|
| **Trục 1:** `QPAF − QARF` (Cấp điều kiện theo trang) | **`NEITHER`** (`v1`: `NOT_CONFIRMED`, `SA`: `NOT_CONFIRMED`) | **`NEITHER`** (`v1`: `NOT_CONFIRMED`, `SA`: `NOT_CONFIRMED`) | **`CONCORDANT`** (*Hai nhánh Tuned và Shared-recipe đồng thuận: NEITHER.*) | `Shared v1` đạt `mean = +0,0157 >= +0,01` và `3/3` seed `> 0`, nhưng `CI95 = [-0,0022; +0,0338]` cắt `0` nên `NOT_CONFIRMED`. |
| **Trục 2:** `QPAF-SA − trained_static` *(Phạm vi: `nDCG@10` tầng 1 khi tắt Qwen)* | **`DEPLOYABLE_STAGE1_OPEN`** (`NOT_CONFIRMED`) | **`DEPLOYABLE_STAGE1_OPEN`** (`NOT_CONFIRMED`) | **`CONCORDANT`** (*Hai nhánh Tuned và Shared-recipe đồng thuận: DEPLOYABLE_STAGE1_OPEN.*) | Cả hai nhánh đều âm có nghĩa ở tầng 1 (`-0,0120` và `-0,0076` `nDCG@10`; `Hit@1` giảm `-3,94` và `-3,60` điểm %). |
| **Kiểm bội phụ Bonferroni `97,5%` vs `trained static`** ($\alpha/2 = 0,025$) | **`NEITHER`** (`SA`: `[-0,0161; -0,0083]`; `v1`: `[-0,0167; -0,0061]`) | **`NEITHER`** (`SA`: `[-0,0115; -0,0040]`; `v1`: `[-0,0153; -0,0015]`) | Đồng thuận `NEITHER` | Đánh giá đồng thời cả `QPAF-SA` và `QPAF-v1` trước `trained static`; cận trên `CI97,5` đều `< 0`. |

---

## 2. Bảng 2 — Hồ sơ 4 tập xác nhận, kiểm toán chống trùng lặp và cấu trúc cụm $K_d$

Trước khi chạy OCR hay trích xuất Stage-1, script [audit_confirmation.py](evidence/audit_confirmation.py) chỉ đọc các cột thuộc allow-list không nhãn (`qrels_read = false`) để đối chiếu `doc_id`, `image_sha256` và câu hỏi chuẩn hóa / Jaccard `>= 0,85` ([confirmation-overlap-audit.json](evidence/confirmation-overlap-audit.json), [confirmation-queries-manifest.json](evidence/confirmation-queries-manifest.json)).

| Tập xác nhận (`slug`) | Nguồn Hugging Face & Revision SHA-1 pin | Văn bản tầng 1 | Tài liệu (PDF) | Trang corpus | Câu khóa ($N_d$) | Trọng số Pooled ($w_d$) | Số cụm liên thông ($K_d$) | Đóng góp phương sai bootstrap / cảnh báo |
|---|---|---|---:|---:|---:|---:|---:|---|
| `finance_en` (V3 EN) | [`vidore/vidore_v3_finance_en`](https://huggingface.co/datasets/vidore/vidore_v3_finance_en/tree/7f432c176d82e27546501ad8064a713ac3071809) (`7f432c17...`) | `markdown` gốc V3 | `6` | `2.942` | `309` | `52,91%` (`309/584`) | **`1`** (`[309]`) | **`0,0`** — mọi lượt bootstrap lấy lại đúng 1 cụm; CI Pooled **có điều kiện trên cụm Finance duy nhất** |
| `biomedical` (V2 EN) | [`vidore/biomedical_lectures_eng_v2`](https://huggingface.co/datasets/vidore/biomedical_lectures_eng_v2/tree/e82eb2f3e9f701688e6f3ba41fffad68c5b3b5fa) (`e82eb2f3...`) | Tesseract 5.3.0 (`997` OK, `19` trống) | `27` | `1.016` | `160` | `27,40%` (`160/584`) | `27` | `V2-pooled` weight `58,18%` (`160/275`), đóng góp phương sai chính |
| `esg` (V2 EN) | [`vidore/esg_reports_eng_v2`](https://huggingface.co/datasets/vidore/esg_reports_eng_v2/tree/9c88db1f8b7b5e7a629ed3cbaf1056ee170db9bb) (`9c88db1f...`) | Tesseract 5.3.0 (`1.498` OK, `38` trống, `2` timeout) | `30` | `1.538` | `57` | `9,76%` (`57/584`) | `30` | `V2-pooled` weight `20,73%` (`57/275`), đóng góp phương sai chính |
| `economics` (V2 EN) | [`vidore/economics_reports_eng_v2`](https://huggingface.co/datasets/vidore/economics_reports_eng_v2/tree/d4fba7cf3d620c42810d961435afcfaaa0678e8d) (`d4fba7cf...`) | Tesseract 5.3.0 (`420` OK, `32` trống) | `5` | `452` | `58` | `9,93%` (`58/584`) | **`1`** (`[58]`) | **`0,0`** — `5` PDF nối thành 1 cụm; `V2-pooled` weight `21,09%` (`58/275`) |
| **Tổng (`Confirmation Pooled`)** | **4 tập tiếng Anh pin SHA-1** | **V3 markdown + V2 Tesseract** | **`68`** | **`5.948`** | **`584`** | **`100,00%`** | **`59`** | Bảo toàn `100%` trang ảnh V2 (`3.006/3.006` trang) kể cả `89` trang không chữ & `2` trang timeout |

**Kiểm toán chống trùng lặp & rò rỉ trước khi mở nhãn:**
- **Va chạm giữa 4 tập xác nhận và với dữ liệu cũ:** **`0` va chạm** (`prior_collision_count = 0`, `pairwise_collision_count = 0`, `total_excluded_docs = 0`, `total_excluded_queries = 0`).
  - Đối chiếu `ViDoSeek`: `292` `doc_id`, `5.380` SHA-256 ảnh trang gốc (`page_hashes.csv`, `image_sha256_checked = true`), `1.142` câu hỏi.
  - Đối chiếu Phase-1 `ViDoRe V3` (`hr`, `pharmaceuticals`, `industrial`): `93` `doc_id`, `965` câu hỏi (`image_sha256_checked = false` do cache Giai đoạn 1 chỉ lưu đặc trưng/điểm và `page_to_doc`).
  - Đối chiếu Live `ViDoRe V3 computer_science`: `2` `doc_id`, `215` câu hỏi (`d5cc75883d92e294f0c0fc2662551c9708a06ebc`).
  - `ViMDoc`: `available = false` (chưa có manifest `doc_id` cục bộ trong repo).
- **Toàn vẹn mẫu số sau mở `qrels`:** `queries_affected_by_doc_exclusion_count = 0`, `queries_without_positive_count = 0` — tất cả `584/584` câu xác nhận đều có tối thiểu một trang đúng trong `qrels`.

---

## 3. Bảng 3 — Lưới huấn luyện 72 lượt trên `val_clean` và cấu hình khóa (`Tuned` vs `Shared-recipe`)

Cả 5 hàng được huấn luyện trên đúng một tập `train_clean` (`743` câu, `189` PDF) và chọn cấu hình trên `val_clean` (`171` câu, `43` PDF) từ `raw_scores.parquet` (SHA-256 `56d0c82e...`) thông qua [modal_train_eval_cpu.py](evidence/modal_train_eval_cpu.py) ([training-grid-summary.json](evidence/training-grid-summary.json), chạy CPU `$0,00` GPU).
- **`trained static`:** `fit_anchor` trên lưới simplex 66 điểm bước `0,1` chọn trọng số **`[0,0; 0,1; 0,9]`** (`BM25 = 0,0`, `BGE-M3 = 0,1`, `ColQwen2.5 = 0,9`; `train_clean nDCG@10 = 0,8519`), bất biến theo seed và đồng thời là anchor cố định cho cặp `SA`.
- **Quy tắc phá hòa `Tuned` (§4.2):** trong sai số `<= 1e-12`, ưu tiên `(0,01; 0,0)` trước, tiếp đến `lr` nhỏ hơn, rồi `weight_decay` nhỏ hơn.

| Gate | `(lr, wd)` | `20260820` `val_clean` (epoch) | `20260821` `val_clean` (epoch) | `20260822` `val_clean` (epoch) | Trung bình 3 seed `val_clean` | Vai trò khóa trong `frozen-policy.json` |
|---|---|---:|---:|---:|---:|---|
| `QARF-v1` | `(0,005; 0,0)` | `0,7787` (`ep1`) | `0,7675` (`ep1`) | `0,7799` (`ep1`) | `0,7754` | — |
| `QARF-v1` | **`(0,005; 1e-4)`** | `0,7787` (`ep1`) | `0,7689` (`ep1`) | `0,7799` (`ep1`) | **`0,7758`** | **Khóa `Tuned` (`QARF-v1`)** |
| `QARF-v1` | **`(0,01; 0,0)`** | `0,7523` (`ep1`) | `0,7432` (`ep1`) | `0,7524` (`ep1`) | `0,7493` | **Khóa `Shared-recipe` (`QARF-v1`)** |
| `QARF-v1` | `(0,01; 1e-4)` | `0,7523` (`ep1`) | `0,7432` (`ep1`) | `0,7524` (`ep1`) | `0,7493` | — |
| `QARF-v1` | `(0,02; 0,0)` | `0,7366` (`ep1`) | `0,7347` (`ep1`) | `0,7362` (`ep1`) | `0,7359` | — |
| `QARF-v1` | `(0,02; 1e-4)` | `0,7366` (`ep1`) | `0,7349` (`ep1`) | `0,7366` (`ep1`) | `0,7360` | — |
| `QPAF-v1` | `(0,005; 0,0)` | `0,8555` (`ep19`) | `0,8559` (`ep18`) | `0,8555` (`ep20`) | `0,8556` | — |
| `QPAF-v1` | `(0,005; 1e-4)` | `0,8562` (`ep19`) | `0,8559` (`ep18`) | `0,8556` (`ep20`) | `0,8559` | — |
| `QPAF-v1` | **`(0,01; 0,0)`** | `0,8603` (`ep19`) | `0,8602` (`ep20`) | `0,8600` (`ep20`) | `0,8602` | **Khóa `Shared-recipe` (`QPAF-v1`)** |
| `QPAF-v1` | `(0,01; 1e-4)` | `0,8575` (`ep19`) | `0,8575` (`ep19`) | `0,8578` (`ep18`) | `0,8576` | — |
| `QPAF-v1` | **`(0,02; 0,0)`** | `0,8622` (`ep16`) | `0,8622` (`ep15`) | `0,8622` (`ep18`) | **`0,8622`** | **Khóa `Tuned` (`QPAF-v1`)** |
| `QPAF-v1` | `(0,02; 1e-4)` | `0,8617` (`ep16`) | `0,8611` (`ep19`) | `0,8610` (`ep18`) | `0,8613` | — |
| `QARF-SA` | **`(0,005; 0,0)`** | `0,8579` (`avg20..40`) | `0,8579` (`avg20..40`) | `0,8579` (`avg20..40`) | **`0,8579`** | **Khóa `Tuned` (`QARF-SA`, phá hòa `wd=0,0`)** |
| `QARF-SA` | `(0,005; 1e-4)` | `0,8579` (`avg20..40`) | `0,8579` (`avg20..40`) | `0,8579` (`avg20..40`) | `0,8579` | — |
| `QARF-SA` | **`(0,01; 0,0)`** | `0,8554` (`avg20..40`) | `0,8558` (`avg20..40`) | `0,8554` (`avg20..40`) | `0,8555` | **Khóa `Shared-recipe` (`QARF-SA`)** |
| `QARF-SA` | `(0,01; 1e-4)` | `0,8558` (`avg20..40`) | `0,8558` (`avg20..40`) | `0,8558` (`avg20..40`) | `0,8558` | — |
| `QARF-SA` | `(0,02; 0,0)` | `0,8549` (`avg20..40`) | `0,8549` (`avg20..40`) | `0,8549` (`avg20..40`) | `0,8549` | — |
| `QARF-SA` | `(0,02; 1e-4)` | `0,8553` (`avg20..40`) | `0,8553` (`avg20..40`) | `0,8553` (`avg20..40`) | `0,8553` | — |
| `QPAF-SA` | **`(0,005; 0,0)`** | `0,8634` (`avg20..40`) | `0,8636` (`avg20..40`) | `0,8634` (`avg20..40`) | **`0,8635`** | **Khóa `Tuned` (`QPAF-SA`)** |
| `QPAF-SA` | `(0,005; 1e-4)` | `0,8622` (`avg20..40`) | `0,8622` (`avg20..40`) | `0,8622` (`avg20..40`) | `0,8622` | — |
| `QPAF-SA` | **`(0,01; 0,0)`** | `0,8634` (`avg20..40`) | `0,8634` (`avg20..40`) | `0,8634` (`avg20..40`) | `0,8634` | **Khóa `Shared-recipe` (`QPAF-SA`)** |
| `QPAF-SA` | `(0,01; 1e-4)` | `0,8564` (`avg20..40`) | `0,8564` (`avg20..40`) | `0,8564` (`avg20..40`) | `0,8564` | — |
| `QPAF-SA` | `(0,02; 0,0)` | `0,8586` (`avg20..40`) | `0,8579` (`avg20..40`) | `0,8583` (`avg20..40`) | `0,8582` | — |
| `QPAF-SA` | `(0,02; 1e-4)` | `0,8589` (`avg20..40`) | `0,8592` (`avg20..40`) | `0,8614` (`avg20..40`) | `0,8598` | — |

---

## 4. Bảng 4 — Bảng đối chứng 5 hàng trên Tập Xác nhận (trung bình chỉ số 3 seed, tắt Qwen)

### 4.1. `Confirmation Pooled` (`584` câu) và `Equal-weight 4-subset Macro` (`Macro-4`)

| Nhánh | Mô hình (tắt Qwen) | Pooled `nDCG@10` (3-seed) | `20260820` / `20260821` / `20260822` | Pooled `Hit@1` | Pooled `Hit@3` | Pooled `R@1` | Pooled `R@20` | `Macro-4` `nDCG@10` | `Macro-4` `Hit@1` / `R@20` |
|---|---|---:|---|---:|---:|---:|---:|---:|---|
| `Tuned` | `trained static` (`[0,0; 0,1; 0,9]`) | `0,5231` | `0,5231` / `0,5231` / `0,5231` | `49,14%` | `71,92%` | `23,06%` | `68,13%` | `0,5409` | `51,05%` / `68,99%` |
| `Tuned` | `QARF-v1` | `0,5294` | `0,5340` / `0,5187` / `0,5355` | `50,06%` | `72,77%` | `23,06%` | `69,99%` | `0,5068` | `48,13%` / `68,69%` |
| `Tuned` | `QPAF-v1` | `0,5119` | `0,5120` / `0,5130` / `0,5108` | `45,32%` | `69,81%` | `21,67%` | `69,87%` | `0,5270` | `46,82%` / `70,44%` |
| `Tuned` | `QARF-SA` | `0,5356` | `0,5354` / `0,5353` / `0,5360` | `50,80%` | `73,63%` | `23,42%` | `69,98%` | `0,5526` | `52,74%` / `71,43%` |
| `Tuned` | `QPAF-SA` | `0,5110` | `0,5110` / `0,5108` / `0,5113` | `45,21%` | `70,49%` | `21,62%` | `68,31%` | `0,5272` | `46,72%` / `69,35%` |
| `Shared-recipe` | `trained static` (`[0,0; 0,1; 0,9]`) | `0,5231` | `0,5231` / `0,5231` / `0,5231` | `49,14%` | `71,92%` | `23,06%` | `68,13%` | `0,5409` | `51,05%` / `68,99%` |
| `Shared-recipe` | `QARF-v1` | `0,4992` | `0,5015` / `0,4940` / `0,5021` | `47,83%` | `69,52%` | `22,07%` | `66,36%` | `0,4712` | `45,22%` / `64,73%` |
| `Shared-recipe` | `QPAF-v1` | `0,5149` | `0,5144` / `0,5156` / `0,5147` | `45,38%` | `70,55%` | `21,65%` | `70,22%` | `0,5290` | `46,88%` / `70,80%` |
| `Shared-recipe` | `QARF-SA` | `0,5335` | `0,5336` / `0,5332` / `0,5338` | `50,63%` | `73,06%` | `23,40%` | `69,57%` | `0,5511` | `52,66%` / `71,08%` |
| `Shared-recipe` | `QPAF-SA` | `0,5154` | `0,5151` / `0,5157` / `0,5154` | `45,55%` | `71,18%` | `21,69%` | `69,58%` | `0,5300` | `47,03%` / `70,48%` |

### 4.2. Tách riêng `V3-only` (`finance_en`, $K=1$) và `V2-pooled` (`275` câu, $K=58$)

| Nhánh | Mô hình (tắt Qwen) | `V3-only` `nDCG@10` (`20/21/22`) | `V3-only` `Hit@1` / `Hit@3` / `R@1` / `R@20` | `V2-pooled` `nDCG@10` (3-seed) | `V2-pooled` `20260820` / `20260821` / `20260822` | `V2-pooled` `Hit@1` | `V2-pooled` `Hit@3` | `V2-pooled` `R@1` | `V2-pooled` `R@20` |
|---|---|---|---:|---:|---|---:|---:|---:|---:|
| `Tuned` | `trained static` | `0,4568` (`0,4568/0,4568/0,4568`) | `44,98%` / `66,34%` / `20,63%` / `61,81%` | `0,5976` | `0,5976` / `0,5976` / `0,5976` | `53,82%` | `78,18%` | `25,79%` | `75,22%` |
| `Tuned` | `QARF-v1` | `0,5683` (`0,5715/0,5615/0,5718`) | `55,88%` / `78,43%` / `26,08%` / `72,68%` | `0,4858` | `0,4919` / `0,4707` / `0,4947` | `43,52%` | `66,42%` | `19,67%` | `66,96%` |
| `Tuned` | `QPAF-v1` | `0,4528` (`0,4527/0,4547/0,4510`) | `39,81%` / `63,32%` / `18,65%` / `65,74%` | `0,5783` | `0,5786` / `0,5785` / `0,5779` | `51,52%` | `77,09%` | `25,06%` | `74,50%` |
| `Tuned` | `QARF-SA` | `0,4770` (`0,4769/0,4768/0,4774`) | `47,79%` / `68,93%` / `21,24%` / `63,56%` | `0,6013` | `0,6011` / `0,6011` / `0,6018` | `54,18%` | `78,91%` | `25,86%` | `77,19%` |
| `Tuned` | `QPAF-SA` | `0,4451` (`0,4450/0,4449/0,4454`) | `39,81%` / `63,97%` / `18,65%` / `62,10%` | `0,5852` | `0,5852` / `0,5849` / `0,5854` | `51,27%` | `77,82%` | `24,94%` | `75,28%` |
| `Shared-recipe` | `trained static` | `0,4568` (`0,4568/0,4568/0,4568`) | `44,98%` / `66,34%` / `20,63%` / `61,81%` | `0,5976` | `0,5976` / `0,5976` / `0,5976` | `53,82%` | `78,18%` | `25,79%` | `75,22%` |
| `Shared-recipe` | `QARF-v1` | `0,5488` (`0,5498/0,5463/0,5502`) | `54,48%` / `75,73%` / `25,83%` / `70,01%` | `0,4436` | `0,4473` / `0,4353` / `0,4481` | `40,36%` | `62,55%` | `17,84%` | `62,26%` |
| `Shared-recipe` | `QPAF-v1` | `0,4605` (`0,4594/0,4616/0,4604`) | `39,81%` / `64,62%` / `18,65%` / `66,58%` | `0,5761` | `0,5762` / `0,5763` / `0,5756` | `51,64%` | `77,21%` | `25,02%` | `74,31%` |
| `Shared-recipe` | `QARF-SA` | `0,4756` (`0,4757/0,4749/0,4761`) | `47,46%` / `67,85%` / `21,20%` / `63,33%` | `0,5987` | `0,5987` / `0,5987` / `0,5987` | `54,18%` | `78,91%` | `25,86%` | `76,59%` |
| `Shared-recipe` | `QPAF-SA` | `0,4516` (`0,4511/0,4520/0,4518`) | `39,81%` / `65,26%` / `18,65%` / `63,75%` | `0,5871` | `0,5870` / `0,5873` / `0,5869` | `52,00%` | `77,82%` | `25,11%` | `76,13%` |

### 4.3. Phân rã chi tiết theo từng tập con (`biomedical`, `esg`, `economics`, bên cạnh `finance_en` ở mục 4.2)

| Tập con (`N`, `K`) | Nhánh | Mô hình | `nDCG@10` (3-seed) | `20260820` / `20260821` / `20260822` | `Hit@1` | `Hit@3` | `R@1` | `R@20` |
|---|---|---|---:|---|---:|---:|---:|---:|
| `biomedical` (`160`, `K=27`) | `Tuned` | `trained static` | `0,6456` | `0,6456` / `0,6456` / `0,6456` | `55,00%` | `78,13%` | `34,19%` | `81,75%` |
| `biomedical` (`160`, `K=27`) | `Tuned` | `QARF-v1` / `QPAF-v1` | `0,4846` / `0,6230` | `0,4901/0,4677/0,4959` vs `0,6234/0,6233/0,6223` | `40,00%` / `55,42%` | `61,88%` / `78,13%` | `25,09%` / `34,12%` | `66,39%` / `78,79%` |
| `biomedical` (`160`, `K=27`) | `Tuned` | `QARF-SA` / `QPAF-SA` | `0,6409` / `0,6365` | `0,6405/0,6405/0,6416` vs `0,6366/0,6361/0,6369` | `53,75%` / `55,00%` | `79,38%` / `78,75%` | `33,28%` / `33,92%` | `82,56%` / `81,27%` |
| `biomedical` (`160`, `K=27`) | `Shared` | `QARF-v1` / `QPAF-v1` | `0,4402` / `0,6166` | `0,4448/0,4292/0,4464` vs `0,6172/0,6163/0,6164` | `37,29%` / `55,63%` | `56,25%` / `78,33%` | `22,42%` / `34,04%` | `61,17%` / `77,95%` |
| `biomedical` (`160`, `K=27`) | `Shared` | `QARF-SA` / `QPAF-SA` | `0,6364` / `0,6392` | `0,6364/0,6364/0,6364` vs `0,6393/0,6391/0,6390` | `53,75%` / `56,25%` | `79,38%` / `78,75%` | `33,28%` / `34,20%` | `81,63%` / `81,94%` |
| `esg` (`57`, `K=30`) | `Tuned` | `trained static` | `0,5150` | `0,5150` / `0,5150` / `0,5150` | `43,86%` | `70,18%` | `20,28%` | `73,87%` |
| `esg` (`57`, `K=30`) | `Tuned` | `QARF-v1` / `QPAF-v1` | `0,4577` / `0,5004` | `0,4654/0,4454/0,4623` vs `0,5001/0,5008/0,5002` | `38,60%` / `40,35%` | `66,08%` / `68,42%` | `13,16%` / `18,35%` | `78,16%` / `79,01%` |
| `esg` (`57`, `K=30`) | `Tuned` | `QARF-SA` / `QPAF-SA` | `0,5384` / `0,5005` | `0,5384/0,5384/0,5384` vs `0,5004/0,5004/0,5006` | `45,61%` / `40,35%` | `70,18%` / `70,18%` | `22,91%` / `18,35%` | `80,46%` / `75,25%` |
| `esg` (`57`, `K=30`) | `Shared` | `QARF-v1` / `QPAF-v1` | `0,4135` / `0,5017` | `0,4162/0,4082/0,4161` vs `0,5010/0,5028/0,5012` | `35,09%` / `40,35%` | `63,16%` / `68,42%` | `11,93%` / `18,35%` | `72,52%` / `79,91%` |
| `esg` (`57`, `K=30`) | `Shared` | `QARF-SA` / `QPAF-SA` | `0,5373` / `0,5035` | `0,5373/0,5373/0,5373` vs `0,5025/0,5042/0,5039` | `45,61%` / `40,35%` | `70,18%` / `68,42%` | `22,91%` / `18,35%` | `80,46%` / `77,59%` |
| `economics` (`58`, `K=1`) | `Tuned` | `trained static` | `0,5461` | `0,5461` / `0,5461` / `0,5461` | `60,34%` | `86,21%` | `8,02%` | `58,54%` |
| `economics` (`58`, `K=1`) | `Tuned` | `QARF-v1` / `QPAF-v1` | `0,5167` / `0,5318` | `0,5229/0,5037/0,5234` vs `0,5321/0,5313/0,5321` | `58,05%` / `51,72%` | `79,31%` / `82,76%` | `11,13%` / `6,67%` | `57,53%` / `58,24%` |
| `economics` (`58`, `K=1`) | `Tuned` | `QARF-SA` / `QPAF-SA` | `0,5542` / `0,5266` | `0,5542/0,5542/0,5542` vs `0,5266/0,5266/0,5266` | `63,79%` / `51,72%` | `86,21%` / `82,76%` | `8,31%` / `6,67%` | `59,16%` / `58,77%` |
| `economics` (`58`, `K=1`) | `Shared` | `QARF-v1` / `QPAF-v1` | `0,4825` / `0,5373` | `0,4845/0,4787/0,4843` vs `0,5373/0,5383/0,5362` | `54,02%` / `51,72%` | `79,31%` / `82,76%` | `11,02%` / `6,67%` | `55,21%` / `58,78%` |
| `economics` (`58`, `K=1`) | `Shared` | `QARF-SA` / `QPAF-SA` | `0,5551` / `0,5256` | `0,5551/0,5551/0,5551` vs `0,5260/0,5259/0,5248` | `63,79%` / `51,72%` | `86,21%` / `84,48%` | `8,31%` / `6,67%` | `58,92%` / `58,65%` |

---

## 5. Bảng 5 — Chênh lệch ghép cặp & Bootstrap cụm phân tầng (`10.000` lượt, `seed = 20261209`)

### 5.1. Phép so trên `Confirmation Pooled` (kèm `CI97,5%` Bonferroni & các chỉ số phụ)

| Nhánh | Phép so (`A − B`) | Pooled `ΔnDCG@10` | `20260820` / `20260821` / `20260822` | `CI95` cụm phân tầng | `CI97,5` (Bonferroni) | `W / T / L` | Pooled `Hit@1` / `Hit@3` / `R@1` / `R@20` | G3 `+0,01` | Trạng thái |
|---|---|---:|---|---|---|---:|---|:---:|---|
| `Tuned` | `QPAF-v1 − QARF-v1` | `-0,0175` | `-0,0221` / `-0,0057` / `-0,0248` | `[-0,0345; -0,0007]` | — | `222 / 109 / 253` | `-4,74` / `-2,97` / `-1,39` / `-0,12` đpt | `False` | `NOT_CONFIRMED` |
| `Tuned` | `QPAF-SA − QARF-SA` | `-0,0245` | `-0,0244` / `-0,0245` / `-0,0247` | `[-0,0295; -0,0192]` | — | `104 / 265 / 215` | `-5,59` / `-3,14` / `-1,80` / `-1,67` đpt | `False` | `NOT_CONFIRMED` |
| `Tuned` | **`QPAF-SA − trained_static`** | `-0,0120` | `-0,0120` / `-0,0123` / `-0,0118` | `[-0,0156; -0,0087]` | `[-0,0161; -0,0083]` | `86 / 348 / 150` | `-3,94` / `-1,43` / `-1,45` / `+0,18` đpt | — | `NOT_CONFIRMED` |
| `Tuned` | `QPAF-v1 − trained_static` *(phụ)* | `-0,0112` | `-0,0111` / `-0,0100` / `-0,0123` | `[-0,0160; -0,0067]` | `[-0,0167; -0,0061]` | `113 / 297 / 174` | `-3,82` / `-2,11` / `-1,39` / **`+1,74` đpt** | — | `NOT_CONFIRMED` |
| `Shared` | `QPAF-v1 − QARF-v1` | `+0,0157` | `+0,0129` / `+0,0216` / `+0,0125` | `[-0,0022; +0,0338]` | — | `258 / 103 / 223` | `-2,45` / `+1,03` / `-0,42` / **`+3,86` đpt** | **`True`** | `NOT_CONFIRMED` |
| `Shared` | `QPAF-SA − QARF-SA` | `-0,0181` | `-0,0185` / `-0,0175` / `-0,0184` | `[-0,0233; -0,0127]` | — | `107 / 276 / 201` | `-5,08` / `-1,88` / `-1,70` / `+0,01` đpt | `False` | `NOT_CONFIRMED` |
| `Shared` | **`QPAF-SA − trained_static`** | `-0,0076` | `-0,0079` / `-0,0073` / `-0,0077` | `[-0,0110; -0,0045]` | `[-0,0115; -0,0040]` | `102 / 357 / 125` | `-3,60` / `-0,74` / `-1,37` / **`+1,45` đpt** | — | `NOT_CONFIRMED` |
| `Shared` | `QPAF-v1 − trained_static` *(phụ)* | `-0,0081` | `-0,0086` / `-0,0074` / `-0,0084` | `[-0,0143; -0,0022]` | `[-0,0153; -0,0015]` | `130 / 297 / 157` | `-3,77` / `-1,37` / `-1,41` / **`+2,09` đpt** | — | `NOT_CONFIRMED` |

### 5.2. Phân rã hiệu số `nDCG@10` trên `Macro-4`, `V3-only`, `V2-pooled` và từng tập con

| Nhánh | Phép so (`A − B`) | `Macro-4` (`CI95`) | `V3-only` (`finance_en`, $K=1$) | `V2-pooled` (`275`q, `CI95`, `W/T/L`, `pass_base_v2`) | `biomedical` ($K=27$) | `esg` ($K=30$) | `economics` ($K=1$) |
|---|---|---:|---:|---|---:|---:|---:|
| `Tuned` | `QPAF-v1 − QARF-v1` | `+0,0202` `[-0,0068; +0,0466]` | `-0,1155` | **`+0,0926`** `[+0,0566; +0,1283]` (`145/58/72`, `True`) | `+0,1384` `[+0,0873; +0,1904]` | `+0,0426` `[-0,0501; +0,1351]` | `+0,0151` |
| `Tuned` | `QPAF-SA − QARF-SA` | `-0,0254` `[-0,0359; -0,0142]` | `-0,0319` | `-0,0162` `[-0,0267; -0,0049]` (`50/136/89`, `False`) | `-0,0043` `[-0,0154; +0,0073]` | `-0,0379` `[-0,0789; +0,0056]` | `-0,0276` |
| `Tuned` | `QPAF-SA − trained_static` | `-0,0137` `[-0,0201; -0,0074]` | `-0,0117` | `-0,0124` `[-0,0200; -0,0055]` (`40/164/71`, `False`) | `-0,0091` `[-0,0187; -0,0010]` | `-0,0146` `[-0,0385; +0,0088]` | `-0,0195` |
| `Tuned` | `QPAF-v1 − trained_static` | `-0,0139` `[-0,0212; -0,0066]` | `-0,0040` | `-0,0192` `[-0,0295; -0,0098]` (`50/144/81`, `False`) | `-0,0226` `[-0,0373; -0,0093]` | `-0,0147` `[-0,0397; +0,0117]` | `-0,0143` |
| `Shared` | `QPAF-v1 − QARF-v1` | **`+0,0578`** `[+0,0281; +0,0861]` | `-0,0883` | **`+0,1325`** `[+0,0945; +0,1709]` (`160/55/60`, `True`) | `+0,1765` `[+0,1235; +0,2318]` | `+0,0882` `[-0,0165; +0,1892]` | `+0,0548` |
| `Shared` | `QPAF-SA − QARF-SA` | `-0,0211` `[-0,0316; -0,0100]` | `-0,0239` | `-0,0116` `[-0,0225; -0,0002]` (`48/147/80`, `False`) | `+0,0028` `[-0,0090; +0,0157]` | `-0,0338` `[-0,0739; +0,0093]` | `-0,0295` |
| `Shared` | `QPAF-SA − trained_static` | `-0,0109` `[-0,0167; -0,0051]` | `-0,0051` | `-0,0105` `[-0,0175; -0,0038]` (`43/168/64`, `False`) | `-0,0065` `[-0,0159; +0,0023]` | `-0,0115` `[-0,0328; +0,0094]` | `-0,0206` |
| `Shared` | `QPAF-v1 − trained_static` | `-0,0119` `[-0,0209; -0,0029]` | `+0,0037` | `-0,0215` `[-0,0346; -0,0089]` (`56/143/76`, `False`) | `-0,0290` `[-0,0492; -0,0105]` | `-0,0134` `[-0,0439; +0,0176]` | `-0,0088` |

---

## 6. Bảng 6 (Bảng phụ tách riêng) — `3-Seed Score-Averaged Ensemble`

Theo [Đặc tả §5.1](superpowers/spec.md), bảng này tính thứ hạng từ **trung bình điểm dự đoán 3 seed** $\bar{f}_m(q, p) = \frac{1}{3}\sum_s f_{m,s}(q, p)$ và được **tách biệt hoàn toàn khỏi bảng trung bình chỉ số qua 3 seed**, không dùng cho kiểm định chính hay đếm `W/T/L`. Kết quả `ensemble` giữ đúng toàn bộ hướng của bảng chính.

| Nhánh | Mô hình / Phép so (`3-seed score-averaged ensemble`) | Pooled `nDCG@10` | Pooled `Hit@1` / `R@20` | `Macro-4` `nDCG@10` | `V3-only` `nDCG@10` | `V2-pooled` `nDCG@10` |
|---|---|---:|---|---:|---:|---:|
| `Tuned` | `trained static` / `QARF-v1` / `QPAF-v1` | `0,5231` / `0,5316` / `0,5120` | `49,14%` / `50,34%` / `45,38%` (`R@20`: `68,13%` / `70,15%` / `70,02%`) | `0,5409` / `0,5102` / `0,5270` | `0,4568` / `0,5696` / `0,4529` | `0,5976` / `0,4888` / `0,5783` |
| `Tuned` | `QARF-SA` / `QPAF-SA` | `0,5355` / `0,5110` | `50,86%` / `45,21%` (`R@20`: `70,01%` / `68,33%`) | `0,5526` / `0,5272` | `0,4772` / `0,4451` | `0,6011` / `0,5852` |
| `Tuned` | `Δ`: `QPAF-v1 − QARF-v1` / `QPAF-SA − QARF-SA` | `-0,0196` / `-0,0245` | `Hit@1`: `-4,97` / `-5,65` đpt · `R@20`: `-0,13` / `-1,67` đpt | `+0,0168` / `-0,0254` | `-0,1167` / `-0,0321` | `+0,0895` / `-0,0159` |
| `Tuned` | `Δ`: `QPAF-SA − static` / `QPAF-v1 − static` | `-0,0120` / `-0,0111` | `Hit@1`: `-3,94` / `-3,77` đpt · `R@20`: `+0,21` / `+1,89` đpt | `-0,0137` / `-0,0139` | `-0,0117` / `-0,0039` | `-0,0124` / `-0,0192` |
| `Shared` | `QARF-v1` / `QPAF-v1` / `QARF-SA` / `QPAF-SA` | `0,4992` / `0,5151` / `0,5336` / `0,5154` | `Hit@1`: `47,43%` / `45,38%` / `50,68%` / `45,55%` (`R@20`: `66,25%` / `70,35%` / `69,58%` / `69,58%`) | `0,4711` / `0,5291` / `0,5511` / `0,5295` | `0,5481` / `0,4609` / `0,4756` / `0,4519` | `0,4443` / `0,5761` / `0,5987` / `0,5867` |
| `Shared` | `Δ`: `QPAF-v1 − QARF-v1` / `QPAF-SA − QARF-SA` | `+0,0159` / `-0,0182` | `Hit@1`: `-2,05` / `-5,14` đpt · `R@20`: `+4,10` / `-0,00` đpt | `+0,0581` / `-0,0216` | `-0,0872` / `-0,0237` | `+0,1318` / `-0,0120` |
| `Shared` | `Δ`: `QPAF-SA − static` / `QPAF-v1 − static` | `-0,0077` / `-0,0079` | `Hit@1`: `-3,60` / `-3,77` đpt · `R@20`: `+1,45` / `+2,22` đpt | `-0,0113` / `-0,0118` | `-0,0049` / `+0,0041` | `-0,0109` / `-0,0215` |

---

## 7. Bảng 7 — Kết quả chẩn đoán (`ViDoSeek test_clean` và Phase-1 `ViDoRe V3`)

Hai tập đã mở nhãn ở Giai đoạn 1 chỉ dùng để **chẩn đoán đối chiếu xu hướng nội miền vs ngoại miền** trên CPU (`$0,00` GPU; [diagnostic-vidoseek-clean-results.json](evidence/diagnostic-vidoseek-clean-results.json), [diagnostic-vidore-p1-results.json](evidence/diagnostic-vidore-p1-results.json)).

| Bộ chẩn đoán | Nhánh | `static` / `QARF-v1` / `QPAF-v1` / `QARF-SA` / `QPAF-SA` (`nDCG@10` 3-seed) | `QPAF-v1 − QARF-v1` (`CI95`, `W/T/L`) | `QPAF-SA − QARF-SA` (`CI95`, `W/T/L`) | `QPAF-SA − static` (`CI95`) | `QPAF-v1 − static` (`CI95`) | Kết luận (Trục 1 / Trục 2) |
|---|---|---|---:|---:|---:|---:|---|
| `ViDoSeek test_clean` (`228`q, `58` cụm, `graded=False`) | `Tuned` | `0,8828` / `0,8000` / `0,8750` / `0,8847` / `0,8758` | **`+0,0750`** `[+0,0410; +0,1094]` (`62/148/18`) | `-0,0089` `[-0,0194; +0,0001]` (`10/199/19`) | `-0,0070` `[-0,0152; +0,0002]` | `-0,0078` `[-0,0163; -0,0003]` | `V1_ONLY` / `DEPLOYABLE_STAGE1_OPEN` |
| `ViDoSeek test_clean` (`228`q, `58` cụm, `graded=False`) | `Shared` | `0,8828` / `0,7736` / `0,8751` / `0,8860` / `0,8759` | **`+0,1015`** `[+0,0652; +0,1391]` (`69/145/14`) | `-0,0102` `[-0,0218; -0,0005]` (`8/201/19`) | `-0,0070` `[-0,0147; +0,0001]` | `-0,0077` `[-0,0161; -0,0005]` | `V1_ONLY` / `DEPLOYABLE_STAGE1_OPEN` |
| Phase-1 `ViDoRe V3` (`965`q, `36` cụm, `graded=True`, Pooled) | `Tuned` | `0,5267` / `0,5503` / `0,5225` / `0,5366` / `0,5206` | `-0,0278` `[-0,0449; -0,0111]` (`316/247/402`) | `-0,0160` `[-0,0225; -0,0107]` (`164/494/307`) | `-0,0061` `[-0,0092; -0,0031]` | `-0,0042` `[-0,0080; -0,0014]` | `NEITHER` / `DEPLOYABLE_STAGE1_OPEN` |
| Phase-1 `ViDoRe V3` (`965`q, `36` cụm, `graded=True`, Pooled) | `Shared` | `0,5267` / `0,5267` / `0,5270` / `0,5358` / `0,5248` | `+0,0003` `[-0,0190; +0,0205]` (`374/244/347`) | `-0,0110` `[-0,0157; -0,0054]` (`183/505/277`) | `-0,0019` `[-0,0055; +0,0007]` | `+0,0004` `[-0,0042; +0,0036]` | `NEITHER` / `DEPLOYABLE_STAGE1_OPEN` |

**Đối chiếu cấu trúc nhất quán:**
- Trên **Phase-1 `ViDoRe V3`** (`Macro-3`): `QPAF-v1 − QARF-v1` là `-0,0309` (`[-0,0483; -0,0136]`) ở `Tuned` và `-0,0029` (`[-0,0225; +0,0180]`) ở `Shared-recipe`; phân rã từng miền ở `Tuned` cho thấy `QARF-v1` dẫn trên `hr` (`0,5460` vs `0,5062`) và `industrial` (`0,4977` vs `0,4356`), trong khi `QPAF-v1` nhỉnh hơn trên `pharmaceuticals` (`0,6042` vs `0,5949`). Ở cặp `SA`, `QARF-SA` đều cao hơn `QPAF-SA` ở cả 3 miền (`hr` `0,5208` vs `0,5014`, `pharmaceuticals` `0,6152` vs `0,6054`, `industrial` `0,4533` vs `0,4332`).
- Trên **`ViDoSeek test_clean`**: `QPAF-SA` và `QARF-SA` đều đạt `100,00%` `Recall@20`, nhưng `QARF-SA` (`0,8847` `Tuned` / `0,8860` `Shared`) nhỉnh nhẹ trên `static` (`0,8828`) và `QPAF-SA` (`0,8758` / `0,8759`), còn `QARF-v1` (`0,8000` / `0,7736`) sụp điểm mạnh giống hệt trên `V2-pooled`.

---

## 8. Bảng 8 — Sổ cái chi phí GPU Modal, tài nguyên lưu trữ & Hướng dẫn tái lập

### 8.1. Sổ cái chi phí Modal (`budget-ledger.json`, trần cứng `$2,50 USD`)

| Giai đoạn & bước (`step_id`) | Tài nguyên & quy mô | GPU-giây L4 | Chi phí USD (`$0,000206/s`) | Modal App / Nhật ký |
|---|---|---:|---:|---|
| Phase A · `ocr_v2_subset` (`economics`) | Modal CPU (`452` trang, `5` PDF) | `0,00` (CPU) | `$0,0000` | [`ap-VEvTse5mfivgO26Fe1kXCc`](https://modal.com/apps/tlcn-group1/main/ap-VEvTse5mfivgO26Fe1kXCc) · [calls](evidence/v2-ocr-economics.calls.json) · [log](evidence/v2-ocr-economics.log) |
| Phase A · `ocr_v2_subset` (`biomedical`) | Modal CPU (`1.016` trang, `27` PDF) | `0,00` (CPU) | `$0,0000` | [`ap-cCwy9Rsb8yy28S7FWCW12i`](https://modal.com/apps/tlcn-group1/main/ap-cCwy9Rsb8yy28S7FWCW12i) · [calls](evidence/v2-ocr-biomedical.calls.json) · [log](evidence/v2-ocr-biomedical.log) |
| Phase A · `ocr_v2_subset` (`esg`) | Modal CPU (`1.538` trang, `30` PDF) | `0,00` (CPU) | `$0,0000` | [`ap-7oRSIfYR2lkJWWa9vqvzqP`](https://modal.com/apps/tlcn-group1/main/ap-7oRSIfYR2lkJWWa9vqvzqP) · [calls](evidence/v2-ocr-esg.calls.json) · [log](evidence/v2-ocr-esg.log) |
| Phase A · `stage1:economics` | L4 (`452` trang / `58` câu, `1` shard) | `125,68` | `$0,0259` | [`ap-5Ilz68syKbDaOhnuikOLRy`](https://modal.com/apps/tlcn-group1/main/ap-5Ilz68syKbDaOhnuikOLRy) · [calls](evidence/stage1-economics.calls.json) · [log](evidence/stage1-economics.log) |
| Phase A · `stage1:biomedical` | L4 (`1.016` trang / `160` câu, `1` shard) | `280,68` | `$0,0578` | [`ap-HTuatzbxfn0QZCwB0gWBW5`](https://modal.com/apps/tlcn-group1/main/ap-HTuatzbxfn0QZCwB0gWBW5) · [calls](evidence/stage1-biomedical.calls.json) · [log](evidence/stage1-biomedical.log) |
| Phase A · `stage1:finance_en` | L4 (`2.942` trang / `309` câu, `2` visual shard) | `1.164,76` | `$0,2399` | [`ap-TeZmEGrDHYXaQWiELMNW59`](https://modal.com/apps/tlcn-group1/main/ap-TeZmEGrDHYXaQWiELMNW59) · [calls](evidence/stage1-finance_en.calls.json) · [log](evidence/stage1-finance_en.log) |
| Phase A · `stage1:esg` | L4 (`1.538` trang / `57` câu, `1` shard) | `671,88` | `$0,1384` | [`ap-uDhqjaN5IdNzp532io6k9t`](https://modal.com/apps/tlcn-group1/main/ap-uDhqjaN5IdNzp532io6k9t) · [calls](evidence/stage1-esg.calls.json) · [log](evidence/stage1-esg.log) |
| Phase B · `train_and_score_all` | Modal CPU (`72` lượt train + chấm `3` bộ, `1.580,7s`) | `0,00` (CPU) | `$0,0000` | [`ap-d51M8pgNaTkIwo5osOMdIw`](https://modal.com/apps/tlcn-group1/main/ap-d51M8pgNaTkIwo5osOMdIw) · [calls](evidence/train-eval-cpu.calls.json) · [log](evidence/train-eval-cpu.log) |
| **Tổng thực đo toàn Mục 3** | **4 job L4 + 4 job CPU (Phase C `$0,00` GPU)** | **`2.243,00`** | **`$0,4621 / $2,5000`** | Còn lại **`$2,0379`** · [Ledger](evidence/budget-ledger.json) · [Stage-1](evidence/stage1-summary.json) |

### 8.2. Lệnh tái lập và xác minh từ gốc repo (PowerShell)

```powershell
$repoRoot = (git rev-parse --show-toplevel).Trim()
# Nếu chạy trong git worktree và dữ liệu ngoài git (.cache/, data/raw/) đặt tại main checkout, gán $dataRoot = "<main-checkout-root>"
$dataRoot = $repoRoot
$task = "$repoRoot/docs/reports/tasks/qpaf-qarf-multiseed-20261209"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

# 1. Xác minh toàn bộ bộ test TDD (20 + 22 + 12 = 54 tests) và kiểm chứng độc lập 8 hạng mục + SHA-256 manifest
#    (Mặc định an toàn cho fresh clone & sau merge; thêm `--require-local-cache --check-branch-base` trên worktree gốc có cache cục bộ)
python -m unittest "$task/evidence/test_multiseed.py" -v
python -m unittest "$repoRoot/docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/test_ablation.py" -v
python -m unittest "$repoRoot/tests/test_external_test172.py" "$repoRoot/tests/test_external_upstream_export.py" -v
python "$task/evidence/verify_bundle.py" --check-hashes

# 2. Tái chấm bộ chẩn đoán và mở lại tệp xác nhận niêm phong vào đường dẫn tạm mới (không ghi đè bản gốc)
$tmp = "$dataRoot/.cache/qpaf-qarf-multiseed-20261209/repro-check"
python "$task/evidence/multiseed_engine.py" eval-diagnostic `
  --dataset-name vidoseek_test_clean `
  --predictions "$dataRoot/.cache/qpaf-qarf-multiseed-20261209/diagnostic/vidoseek_test_clean_predictions.json" `
  --qrels "$dataRoot/.cache/controlled-ablation-20261209/vidoseek_clean/qrels_test_clean_sealed.json" `
  --page-to-doc "$dataRoot/.cache/qpaf-qarf-multiseed-20261209/diagnostic/vidoseek_test_clean_page_to_doc.json" `
  --no-graded --out "$tmp/diagnostic-vidoseek-clean-repro.json"

python "$task/evidence/multiseed_engine.py" eval-diagnostic `
  --dataset-name vidore_phase1_diagnostic `
  --predictions "$dataRoot/.cache/qpaf-qarf-multiseed-20261209/diagnostic/phase1_vidore_predictions.json" `
  --qrels "$dataRoot/.cache/qpaf-qarf-multiseed-20261209/diagnostic/phase1_vidore_qrels.json" `
  --page-to-doc "$dataRoot/.cache/qpaf-qarf-multiseed-20261209/diagnostic/phase1_vidore_page_to_doc.json" `
  --graded --out "$tmp/diagnostic-vidore-p1-repro.json"

python "$task/evidence/multiseed_engine.py" open `
  --sealed-predictions "$dataRoot/.cache/qpaf-qarf-multiseed-20261209/confirmation/predictions_sealed.json" `
  --seal "$task/evidence/confirmation-predictions.seal.json" `
  --policy "$task/evidence/frozen-policy.json" `
  --manifest "$task/evidence/confirmation-queries-manifest.json" `
  --audit "$task/evidence/confirmation-overlap-audit.json" `
  --qrels-dir "$dataRoot/.cache/qpaf-qarf-multiseed-20261209/confirmation/_qrels_downloads" `
  --page-to-doc-json "$dataRoot/.cache/qpaf-qarf-multiseed-20261209/confirmation/page_to_doc_by_subset.json" `
  --out "$tmp/confirmation-results-repro.json"
```

---

## 9. Gợi ý luận điểm bảo vệ & cập nhật bản Word Mục 6

1. **Tổng hợp công bằng hai mảnh ghép (Giai đoạn 1 có Qwen + Mục 3 tắt Qwen):**
   - Trong [Giai đoạn 1](../qpaf-controlled-ablation-20261209/README.md) (giữ nguyên `Qwen3-Reranker-4B` trên `ViDoRe V3 pooled`, `965` câu / `93` PDF / `36` cụm): trên cùng shortlist cố định $S_{\text{static}}$ (**Bảng A**), thay `QPAF-SA` bằng `static` đạt non-inferiority (`ΔnDCG@10 = -0,001470`, `CI95 [-0,003536; -0,000091]`; `Hit@1 = -0,31 điểm %`). Ở đường ống tự nhiên **Bảng C** (`static+Qwen4B − QPAF-SA+Qwen4B = -0,004163`, `CI95 [-0,006899; +0,000714]`), cận dưới vượt biên `-0,005`; tuy không quy toàn bộ chênh lệch Bảng C cho `Recall@20`, cách diễn đạt sát số liệu là **ước lượng điểm nghiêng về lợi ích từ khâu chọn shortlist** (`Recall@20` `69,37%` vs `68,11%`; đổi shortlist trong Bảng B tăng điểm ước lượng `+0,004262`, `CI95 [-0,000280; +0,006943]`), **trong khi `CI95` của mức tăng `nDCG@10` vẫn chứa `0`** (và `Hit@1` giữ nguyên `62,59%`), còn phần tăng chất lượng chủ lực (`+0,0815` `nDCG@10`) đến từ bản thân `Qwen3-Reranker-4B`.
   - Trong **Mục 3** (tắt Qwen, đo thuần tầng 1 trên `584` câu / `68` PDF xác nhận độc lập qua `3` seed và `2` công thức): cả nhánh `Tuned` lẫn `Shared-recipe` đồng thuận **`NEITHER`** ở `QPAF − QARF` và **`DEPLOYABLE_STAGE1_OPEN`** ở `QPAF-SA − trained_static` (đồng thuận `NEITHER` dưới Bonferroni `97,5%`). Như vậy, **khi tắt reranker**, gate học theo từng trang (`QPAF-SA` hay `QPAF-v1`) không cải thiện được `nDCG@10` hay `Hit@1` tầng 1 so với trọng số tĩnh `trained static` (thậm chí giảm nhẹ `-0,0076` đến `-0,0120` `nDCG@10`), mà chỉ cho thấy tăng mô tả ở `Recall@20` (`+1,45` đến `+2,09 điểm %` ở `Shared-recipe QPAF-SA` và `QPAF-v1`).
2. **Định vị đúng cơ chế đóng góp khi cập nhật Mục 6 bản Word:**
   - **Không** diễn giải `QPAF` như một bộ xếp hạng top-1 thay thế được reranker hay vượt `static` ở tầng 1 khi tắt Qwen; nhấn mạnh đúng ranh giới thực nghiệm: công thức `v1` chỉ thắng `QARF-v1` trên các miền OCR (`test_clean` và `V2-pooled`) nơi `QARF-v1` sụp tối ưu hóa (`best_epoch = 1`), còn khi đổi sang miền markdown gốc `V3` hoặc khi dùng công thức ổn định `SA` có static anchor, ưu thế theo trang của `QPAF` trước `QARF` không lặp lại.
   - Kết nối trực tiếp sang **Mục 4 (Router giữ ngân sách)**: chính vì trọng số tĩnh `static` kết hợp `Qwen3-Reranker-4B` đã giữ chất lượng sát với `QPAF+Qwen4B` trên Bảng A trong khi `QPAF-SA` chỉ cải thiện nhẹ độ phủ shortlist top-20 (nhất quán qua cả Bảng B Giai đoạn 1 lẫn `Recall@20` Mục 3), hướng đi thực tiễn tiếp theo là tối ưu hóa **bộ định tuyến chọn lọc truy vấn cần chạy `Qwen3-Reranker-4B`** trên cache Stage-1 và ngưỡng gap 25% đã khóa, đồng thời mở rộng thêm tài liệu đa cụm độc lập cho miền tài chính (`finance_en`, hiện mới nối thành $K=1$ cụm liên thông).

---

## 10. Hồ sơ bằng chứng

- **Đặc tả, kế hoạch & quy trình:** [Đặc tả](superpowers/spec.md) · [Kế hoạch](superpowers/plan.md) · [Quy trình & biên nhận thực thi](evidence/workflow.md) · [Báo cáo Giai đoạn 1](../qpaf-controlled-ablation-20261209/README.md)
- **Mã nguồn thực thi & kiểm thử:** [audit_confirmation.py](evidence/audit_confirmation.py) · [multiseed_math.py](evidence/multiseed_math.py) · [multiseed_engine.py](evidence/multiseed_engine.py) · [modal_v2_ocr.py](evidence/modal_v2_ocr.py) · [modal_stage1_extract.py](evidence/modal_stage1_extract.py) · [modal_train_eval_cpu.py](evidence/modal_train_eval_cpu.py) · [test_multiseed.py](evidence/test_multiseed.py) · [verify_bundle.py](evidence/verify_bundle.py)
- **Kiểm toán, chính sách, niêm phong & kết quả:** [confirmation-overlap-audit.json](evidence/confirmation-overlap-audit.json) · [confirmation-queries-manifest.json](evidence/confirmation-queries-manifest.json) · [v2-ocr-summary.json](evidence/v2-ocr-summary.json) · [stage1-summary.json](evidence/stage1-summary.json) · [training-grid-summary.json](evidence/training-grid-summary.json) · [frozen-policy.json](evidence/frozen-policy.json) · [confirmation-predictions.seal.json](evidence/confirmation-predictions.seal.json) · [confirmation-results.json](evidence/confirmation-results.json) · [diagnostic-vidoseek-clean-results.json](evidence/diagnostic-vidoseek-clean-results.json) · [diagnostic-vidore-p1-results.json](evidence/diagnostic-vidore-p1-results.json) · [budget-ledger.json](evidence/budget-ledger.json) · [verification.json](evidence/verification.json) · [hashes.json](evidence/hashes.json)
