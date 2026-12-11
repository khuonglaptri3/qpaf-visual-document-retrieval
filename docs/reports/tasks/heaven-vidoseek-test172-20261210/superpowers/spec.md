# Đặc tả Mục 5 — Đối chứng cùng giao thức `HEAVEN` vs `F9` vs `static + Qwen4B` trên `ViDoSeek TEST-172` (5.385 trang, đo online từ câu hỏi thô trên `NVIDIA L4`)

**Ngày lập:** 2026-12-10  
**Nhánh làm việc:** `research/heaven-vidoseek-test172-20261210` (tách từ `research/qpaf-router-live-20261210` @ `6465397`)  
**Thư mục nhiệm vụ:** `docs/reports/tasks/heaven-vidoseek-test172-20261210/` (không chỉnh sửa `src/`, `scripts/`, `docs/reports/tasks/external-vidoseek-test172-20261202/`, Giai đoạn 1, Mục 3 hay Mục 4)  
**Trần ngân sách GPU L4 cứng:** **`$3,50` USD** (escrow bắt buộc tính đủ mọi job gồm pilot, dựng index, đo online và bất kỳ shard timeout/hủy nào, `$0,000206`/L4-giây, `retries=0`)  
**Tình trạng dữ liệu đánh giá:** **Post-hoc** (`ViDoSeek TEST-172` đã từng được mở nhãn trước đây ở R7, F9 và Giai đoạn 1; mọi mô hình, siêu tham số, gate và quy tắc ứng viên đều khóa từ dữ liệu `dev` 970 câu / mã tác giả đã pin, không tinh chỉnh theo nhãn `TEST-172`, vẫn giữ kỷ luật niêm phong dự đoán trước khi chạy bộ chấm).

---

## 1. Mục tiêu khoa học & phạm vi đối chứng

Nhiệm vụ trả lời trực tiếp câu hỏi đối chứng với phương pháp đã công bố ở Mục 5 (ưu tiên **`HEAVEN`** trước; `ViDoRAG` tách sang nhiệm vụ riêng nếu còn ngân sách):

> Trên đúng **172 câu hỏi** và toàn kho **5.385 trang** của `ViDoSeek TEST-172`, khi mỗi pipeline **tự tạo ứng viên từ toàn kho** và được đo **online warm từ chuỗi câu hỏi thô đến thứ hạng cuối** trên **cùng phần cứng `NVIDIA L4` (24 GB)**, đồng thời chấm bằng **cùng một bộ chấm mức trang** ([`scripts/external_test172.py`](../../../../scripts/external_test172.py)), chất lượng (`nDCG@10`, `Recall@1`, `Recall@3`) và độ trễ/chi phí vận hành của **`HEAVEN`**, **`F9` (`QPAF + Qwen4B`, $\lambda = 0,9$)** và **`static + Qwen4B` (`F7`, $\lambda = 0,8$)** chênh lệch nhau bao nhiêu?

### Các nguyên tắc phạm vi bất biến
1. **Ba hệ thống chính đo live online từ câu hỏi thô trên `NVIDIA L4`:**
   - **`HEAVEN` (live online):** mã tác giả pin tại commit `3eea5ca61f492d3fa18594d455ee10024932f851`, tự dựng chỉ mục riêng từ 5.385 ảnh trang M2.6 (`DLA` + `VS-Page reduction_factor=15` + `DSE` + `ColQwen2.5`) và tự sinh ứng viên toàn kho.
   - **`F9` (`QPAF + Qwen4B`, $\lambda = 0,9$, live online):** tự truy xuất 3 kênh (`BM25 + BGE-M3 + ColQwen2.5`) trên toàn kho 5.385 trang, áp dụng đúng quy tắc mở rộng ứng viên không nhãn M2.8 (`qpaf_m28_top_document_expansion_v1`), chấm bằng gate `QPAF` (`baseline`, seed `20260820`, fit trên 970 câu dev) chọn `top-20`, gọi `Qwen3-Reranker-4B` trên OCR M2.6 và trộn $\lambda = 0,9$.
   - **`static + Qwen4B` (`F7`, $\lambda = 0,8$, live online):** giống hệt quy trình toàn kho M2.8 ở trên, thay gate bằng trọng số cố định `static = [0,0; 0,1; 0,9]` chọn `top-20` của chính mình, gọi `Qwen3-Reranker-4B` và trộn $\lambda = 0,8$.
2. **Hàng chẩn đoán cùng $\lambda = 0,8$ (replay từ logit Qwen lưu hậu đồng hồ):**
   - Tái tính `F9 (replay, λ=0,8)` và `static + Qwen4B (replay, λ=0,8)` từ logit Qwen đã lưu sau khi dừng đồng hồ của hai nhánh live.
   - Hàng này loại khác biệt do hệ số trộn $\lambda$, **nhưng mỗi bên vẫn giữ `top-20` do chính gate của mình chọn**, nên chênh lệch vẫn bao gồm tác động chọn tập ứng viên (ghi rõ điều này ngay trong bảng và diễn giải).
   - **Bất biến độ trễ:** Chỉ báo độ trễ live (`mean`, `p50`, `p95`, `GPU-giây/1.000 câu`, `L4 USD/1.000 câu`) cho **đúng 3 cấu hình thực sự được bấm giờ online** (`HEAVEN`, `F9 λ=0,9`, `static + Qwen4B λ=0,8`). Mọi hàng replay (`λ=0,8`, `HEAVEN batch`, `F9 lịch sử`) bắt buộc gắn `live_latency_ms = null` và nhãn `"Không áp dụng (replay)"`.
3. **Phân tách rõ số đo mới cùng giao thức vs số công bố trong bài báo:**
   - Mức giảm `98,5%` trong bài báo HEAVEN ([arXiv:2510.22215](https://arxiv.org/html/2510.22215v2#S6)) là mức giảm FLOPs chấm điểm trên `ViDoSeek` (1.142 câu) so với `ColQwen2.5`, còn bảng latency của bài báo đo trên `ViMDoc`. Mọi so sánh trực tiếp trong báo cáo chỉ lấy từ lượt chạy cùng phần cứng L4 và cùng phạm vi đo `TEST-172` này; các con số bài báo (`HEAVEN 75,04% / 91,33%`, `ViDoRAG`, `PREMIR`, `SCOUT`) tách riêng làm cột tham chiếu lịch sử.

---

## 2. Dữ liệu đóng băng, nguồn ảnh/chỉ mục và khóa phiên bản (100% SHA-256 / 40-char Git SHA)

### 2.1. Tập đánh giá `ViDoSeek TEST-172` (5.385 trang, 292 PDF)
Sinh bằng lệnh nguyên bản `scripts/external_test172.py prepare` từ bundle M2.8 và bảng băm trang M2.6, không đọc nhãn `qrels` trước bước `score`:

| Thành phần | Đường dẫn nguồn | SHA-256 khóa | Quy mô |
| --- | --- | --- | --- |
| `cohort.json` (sinh bởi `prepare`) | `.cache/heaven-vidoseek-test172-20261210/cohort.json` | `96cb42e46d2d2309d4dd35dfcf5288b286921424e3dba20a90e3df311f3d6698` | `172` câu, `5.385` trang |
| `queries.json` (M2.8) | `results/m2.8/RUN-QPAF-M2_8-EXPANSION-001-20261021T042029Z-A01/bundle/queries.json` | `e7994373c9fd5157cde0fb0c5a1440c37c275b85fa19b2b0b566f61d584c4ab4` | `1.142` câu nguồn |
| `splits/test_ids.txt` (M2.8) | `results/m2.8/RUN-QPAF-M2_8-EXPANSION-001-20261021T042029Z-A01/bundle/splits/test_ids.txt` | `d34210f901759a4f174da0c6c2e9b810616dcb33a71a0bd128a25d5d8d12e6f6` | `172` ID test |
| `page_hashes.csv` (M2.6) | `results/m2.6/RUN-QPAF-M2_6-FULL-OCR-001-20261019T135838Z-A01/output/page_hashes.csv` | `f09d8d5509b44291df6a4c3e7ff41a7e64241eeafff04ae514d96d867ab94d67` | `5.385` trang / `292` PDF |
| `resolved_pages.json` (M2.6 OCR) | `results/m2.6/RUN-QPAF-M2_6-FULL-OCR-001-20261019T135838Z-A01/output/resolved_pages.json` | `d3a6b633b70fcd0e63a0bf94122e876ed5e7677e000d7320f71243e3a0a3eb8c` | `5.385` bản ghi OCR |
| `raw_scores.parquet` (M2.8, bảng cặp ứng viên & điểm 3 kênh; chỉ dùng kiểm parity pilot & F9 dev — không track git, khôi phục từ Modal Volume `qpaf-m28-score-cache` tại `/m28/runs/RUN-QPAF-M2_8-EXPANSION-001-20261021T042029Z-A01/bundle/raw_scores.parquet` vào `.cache/heaven-vidoseek-test172-20261210/raw_scores.parquet` và kiểm đúng SHA-256) | `qpaf-m28-score-cache:/m28/runs/RUN-QPAF-M2_8-EXPANSION-001-20261021T042029Z-A01/bundle/raw_scores.parquet` | `56d0c82efda9264c117611ddd7135fe2384b68a3ec60fbdfd80fb964c386622b` | `551.764` dòng ứng viên |
| `qrels_test_sealed.json` (chỉ đọc tại bước `score`) | `results/m2.8/RUN-QPAF-M2_8-EXPANSION-001-20261021T042029Z-A01/bundle/qrels_test_sealed.json` | `05eaaa810e47d35d4eb06b3d36a05f03b002ec9d3c5ee6bce5fc27d2e336d154` | `172` câu test |
| `test_predictions.csv.gz` (F9/F7 lịch sử để kiểm parity) | `results/lab/vidoseek/heldout/test_predictions.csv.gz` | `3678f4a20bf4c495c27f3de6c7835a22bfaf435423bb5df20aa61361093bca50` | `5` hàng lịch sử |

### 2.2. Nguồn Modal Volumes đã xác minh sẵn có (tối ưu chi phí & bảo toàn ảnh bit-exact)
1. **`qpaf-m26-full-ocr` (mount read-only tại `/m26`):** chứa sẵn đủ `5.385` ảnh trang PNG đã render (`pypdfium2 4.30.0 @ 300 DPI`) tại `/m26/runs/RUN-QPAF-M2_6-FULL-OCR-001-20261019T135838Z-A01/output/pages/<page_id>/image.png` cùng `resolved_pages.json` và `page_hashes.csv`. Cả `HEAVEN` lẫn `F9`/`static` đọc đúng cùng `5.385` ảnh PNG này (không cần tải lên `814,6 MB` PDF hay render lại).
2. **`qpaf-m28-score-cache` (mount read-only tại `/m28`):** chứa sẵn chỉ mục trang M2.8 đã xác minh trên `5.385` trang: `dense/page_embeddings-*.npy` (`BGE-M3`, `128` trang/shard) và `visual/embeddings/pages-*.pt` (`ColQwen2.5`, `max_pixels=200704`, `64` trang/shard, `733 MB`). Dùng read-only cho `F9` và `static + Qwen4B` online; **tuyệt đối không** dùng thay cho chỉ mục `ColQwen2.5` mặc định của `HEAVEN`.
3. **`jev-khuong` (mount `/jev`):** đọc cache trọng số Hugging Face sẵn có (`/jev/.huggingface/hub`), và ghi bền vững chỉ mục `HEAVEN` mới dựng vào riêng thư mục con `/jev/external-heaven-test172-20261210/` (tách biệt theo giai đoạn để có thể tiếp tục/tái dùng mà không bao giờ tính tiền lập chỉ mục hai lần).

### 2.3. Khóa 100% mã nguồn upstream & checkpoint Hugging Face (40 ký tự SHA)
- **Mã nguồn HEAVEN:** `https://github.com/juyeonnn/HEAVEN` @ **`3eea5ca61f492d3fa18594d455ee10024932f851`** (clone sạch trong Modal image, xác minh bằng `check_repo`, **0 byte thay đổi**).
- **Trọng số mô hình đã pin:**
  - `juliozhao/DocLayout-YOLO-DocStructBench` @ `8c3299a30b8ff29a1503c4431b035b93220f7b11` (`doclayout_yolo_docstructbench_imgsz1024.pt`)
  - `MrLight/dse-qwen2-2b-mrl-v1` @ `3fde4464ea72da2a863ed8fa51f0f1b8045f0426`
  - `Qwen/Qwen2.5-VL-3B-Instruct` (tokenizer của `preprocess.py`) @ `66285546d2b821cf421d4f5eb2576359d3770cd3`
  - `vidore/colqwen2.5-v0.2` @ `dcbe8d9cede518bce830488364ba0e40c873645b`
  - `vidore/colqwen2.5-base` @ `92908120384b7a2110c5beda3ab29cbdb2c08e49`
  - `BAAI/bge-m3` @ `5617a9f61b028005a4858fdac845db406aefb181`
  - `Qwen/Qwen3-Reranker-4B` @ `22e683669bc0f0bd69640a1354a6d0aebcfeede5` (prompt SHA-256 `8011f489671bc8d9b2f41df788c3f1635754dddcc6a7fc31a26168406fb5c70c`, `max_length=1024`)
- **Khóa revision khi gọi upstream không nhận tham số `revision=`:** Trước khi chạy các mô hình upstream (`DSEEncoder`, `ColQwen25Encoder`, `QueryPreprocessor`), hydrate snapshot từ đúng 40-char SHA ở trên vào `/jev/.huggingface/hub`, xác minh `refs/main` của từng kho trỏ đúng 40-char SHA đã khóa, gắn symlink `/mnt/transformers-cache -> /jev/.huggingface/hub`, và bật `HF_HUB_OFFLINE=1` trong toàn bộ lượt đo online (0 truy cập mạng).
- **Môi trường image Modal cho `HEAVEN`:** dùng `PyTorch >= 2.5` (vì `encoder.py:130` dùng `pad_sequence(..., padding_side='left')`), gói sẵn dữ liệu NLTK (`averaged_perceptron_tagger_eng`, `maxent_ne_chunker_tab`, `words`), và giữ nguyên checkout `juyeonnn/HEAVEN` @ `3eea5ca6` sạch 100%.
- **Gate `F9` (`QPAF` `baseline`):** Khóa từ `docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/frozen-policy.json` (`transfer.state_dicts.qpaf_sa`, `anchor=[0.0, 0.1, 0.9]`, `seed=20260820`, `dev_queries=970`, kiểm khớp `<= 1e-12` với cột `qpaf` của `results/lab/vidoseek/heldout/test_predictions.csv.gz` trong bước chuẩn bị cục bộ).

---

## 3. Cổng kiểm lô nhỏ bắt buộc (Pilot Check — trong trần `$3,50`, trước khi chạy đủ)

Rút kinh nghiệm từ sự cố timeout ở `Energy` (Mục 4), **bắt buộc** chạy và ghi biên nhận `evidence/pilot-report.json` (`qrels_read = false`) trước khi gửi bất kỳ job lập chỉ mục hoặc benchmark đầy đủ nào.

### 3.1. Tập con pilot không nhãn (tất định 100%, không đọc `qrels`)
- **Tập trang pilot cho `HEAVEN` (`5` tài liệu, ~`80–120` trang):** chọn tất định chỉ từ bảng đếm số trang trong `page_hashes.csv` (không đụng `qrels`) gồm `1` tài liệu ngắn `<= 3` trang (nhỏ nhất theo thứ tự `document_id` tăng dần), `2` tài liệu trung bình `4..20` trang, và `2` tài liệu dài `> 20` trang (`1` tài liệu `21..35` trang và `1` tài liệu `36..60` trang). Vì `Case 1` (`len(title_regions) < 4`) phụ thuộc số vùng tiêu đề mà `DLA` thực sự phát hiện chứ không chỉ số trang, §3.2 quy định kiểm tra nhánh thực tế sau `DLA` và chạy fixture buộc kích hoạt `naive_concat` nếu 5 tài liệu pilot không rơi tự nhiên vào nhánh này.
- **Tập câu hỏi pilot (`10` câu):** đúng `10` câu đầu tiên theo thứ tự chính tắc trong `cohort.json`.

### 3.2. Bốn kiểm tra bắt buộc của Pilot Check & điều kiện mở khóa lượt chạy đầy đủ
1. **Kiểm ánh xạ trang toàn kho (`5.385/5.385`):** xác minh trên volume `/m26` đủ `5.385` tệp `image.png`, mọi `page_id` đều ánh xạ 1–1 sang `{document_id}_{page_number}.png` và vòng khứ hồi qua `split_page_name(..., split_key='_')` và `external_test172.native_pages` đạt **0 lỗi, 0 trùng lặp**.
2. **Kiểm pipeline `HEAVEN` (`3eea5ca6` chuẩn), nhánh `Assemble` & probe chấm batch trên `NVIDIA L4`:**
   - Chạy đủ `DLA` → `assemble` (với shim bộ nhớ cho lỗi `NameError: page_imgs` tại `indexing/vs-page/utils.py:96`) trên 5 PDF pilot; **ghi log nhánh `Assemble` thực tế cho từng tài liệu** (`Case 1 / naive_concat`, `Case 1 / grid_concat`, `Case 2`, `Case 3`). Nếu không có tài liệu nào trong 5 PDF pilot tự rơi vào `Case 1` với `<= 3` trang (`naive_concat`), chạy thêm một **fixture 2 trang với `< 4` vùng `title`** trong cùng lượt pilot để buộc kích hoạt và xác minh shim `naive_concat` (0 `NameError`, xuất PNG hợp lệ).
   - Chạy `DSE` → `ColQwen2.5` → `QueryPreprocessor` trên tập pilot, rồi chạy **cả lượt batch `3eea5ca6` lẫn lượt online chuẩn hóa L2 toàn kho (`§4.3`)** trên `10` câu pilot: xác minh **cả điểm lẫn thứ hạng khớp** (`max_abs_top20_score_diff <= 1e-4`, `10/10` câu khớp `top-20`, 0 crash, đỉnh VRAM `< 20 GB`).
   - **Probe chấm batch kích thước block thực (`batch_size = 256`):** đo một lượt `score_multi_vector` với kích thước block dự kiến của `run_external_vidoseek.py` (`172` câu × `batch_size = 256` trang tại độ dài token trang cực đại đo được trên pilot, nhân bản tensor pilot nếu cần) để đo trực tiếp đỉnh VRAM L4 và tốc độ (`pages/s`) cho lượt đối chiếu batch `172` câu × `5.385` trang.
   - Ghi tốc độ thực đo (`pages/s` cho `DLA`, `DSE`, `ColQwen2.5`, batch Stage-2; `ms/câu` cho `HEAVEN` online).
3. **Kiểm tập ứng viên M2.8, độ chính xác `bf16` vs `fp32` & đỉnh VRAM trên `F9` / `static` (`10` câu pilot trên đủ `5.385` trang M2.8, `NVIDIA L4`):**
   - Nạp chỉ mục `5.385` trang từ `qpaf-m28-score-cache`, chạy trọn đường online từ câu hỏi thô trên `10` câu pilot với `ColQwen2.5` query encoder ở `bfloat16` (ưu tiên để giữ đỉnh VRAM ~`17,5 GB / 24 GB`, tránh nguy cơ OOM của `fp32` ~`23 GB`).
   - So khớp trực tiếp với tập cặp ứng viên và điểm 3 kênh trong `M2.8 raw_scores.parquet` (`56d0c82e...`) cho `10` câu pilot: báo cáo `bm25_max_abs_diff` (yêu cầu `<= 1e-12`), `dense_max_abs_diff` (yêu cầu `<= 1e-4`), `visual_max_abs_diff`, **tỷ lệ trùng tập ứng viên Jaccard** (yêu cầu `>= 0,98`), **tỷ lệ trùng `top-20` của `static` và `QPAF`** (yêu cầu `>= 0,95`), đỉnh VRAM L4 (`< 21 GB`), và `ms/câu` trung bình.
   - *(Quy tắc dự phòng khóa trước: nếu `ColQwen2.5` `bfloat16` làm Jaccard tập ứng viên `< 0,98` hoặc `top-20` overlap `< 0,95`, kiểm tra nguyên nhân và đo thử `float32` cho riêng `ColQwen2.5` với `BGE-M3` `bf16` trong cùng pilot trước khi khóa cấu hình cho 172 câu!)*
4. **Dự toán thời gian & chốt `shards` / `timeout` trước khi gửi job đầy đủ (tính đủ cả lượt batch `HEAVEN`):**
   - Từ tốc độ thực đo ở pilot, tính ngoại suy thời gian cho **toàn bộ các bước GPU còn lại**: dựng index `5.385` trang (`B1: DLA`, `B2: assemble + vs-page DSE`, `B3: DSE`, `B4: ColQwen2.5`), **lượt đối chiếu batch `HEAVEN` (`C1a`: `run_external_vidoseek.py heaven` + sidecar điểm batch)**, lượt đo online `HEAVEN` (`C1b`: `172` câu), và lượt đo online `F9 + static` (`C2`: `172` câu `AB/BA`).
   - Chốt số shard và `timeout_s` sao cho `timeout_s >= 1,6 × thời gian ngoại suy` mỗi shard, đồng thời tổng `reconciled_usd + worst_case_escrow_remaining <= $3,50` USD trong `evidence/budget-ledger.json` (đã bao gồm escrow cho `C1a`). Nếu dự toán vượt `$3,50`, dừng sạch ở trạng thái `BLOCKED` để xin quyết định người dùng.

---

## 4. Kiến trúc thực thi cho lượt chạy đầy đủ (5.385 trang, 172 câu trên `NVIDIA L4`)

### 4.1. Giai đoạn A — Chuẩn bị cục bộ & khóa chính sách (`$0,00` GPU)
- Sinh `cohort.json` (`96cb42e4...`) và `heaven-queries.json` bằng `scripts/external_test172.py prepare` & `export-upstream`.
- Xác minh `F9` `LabGate` (`frozen-policy.json` Giai đoạn 1) khớp `<= 1e-12` với cột `qpaf` của `test_predictions.csv.gz` trên `172` câu `TEST-172` (từ `raw_scores.parquet`, hoàn toàn không đọc `qrels`).
- Ghi `evidence/benchmark-policy.json` (`qrels_read = false`) khóa toàn bộ SHA mô hình, commit `3eea5ca6`, danh sách 5 PDF pilot & 10 câu pilot, công thức `F9` ($\lambda = 0,9$), `static + Qwen4B` ($\lambda = 0,8$), quy tắc M2.8, lịch đối trọng `AB/BA` (`seed = 20261210`), và thông số bootstrap cụm (`10.000` lượt, `seed = 20261209`).

### 4.2. Giai đoạn B — Dựng chỉ mục 5.385 trang cho `HEAVEN` (1 lần, bền vững trên `/jev/external-heaven-test172-20261210/`)
Tách thành các bước nhỏ, có kiểm điểm từng bước và đối soát sổ cái escrow sau mỗi bước:
1. **Bước B1 — Materialize symlinks + `DLA` (`DocLayout-YOLO`) trên `5.385` trang:** ghi `layout.json` (kiểm đủ `5.385` khóa trang, `error_cnt == 0`) và ghi nhận `offline_dla_seconds`.
2. **Bước B2 — `Assemble` (`reduction_factor=15`, `chunk_threshold=20`) + `DSE` mã hóa `vs-page`:** sinh toàn bộ ảnh `vs-page/`, `layout_chunk_mapping_postprocessed.json` (kiểm đủ `5.385` trang duy nhất phủ bởi các chunk), `vs-page_embeddings_mapping.json` và `vs-page_embeddings_dse.pt`; ghi nhận `offline_assemble_seconds` và `offline_vs_page_encode_seconds` cùng bộ đếm số tài liệu dùng `naive_concat`.
3. **Bước B3 — `DSE` mã hóa `5.385` trang (+ `172` câu cho kiểm parity batch):** có thể chia shard song song (chốt số shard theo pilot, tối đa `2`–`3` shard, gộp theo đúng thứ tự `sorted(os.listdir(pages))` khớp `embeddings_mapping.json`, chuẩn hóa L2 hệt `encoder.py:257`) → ghi `embeddings_dse.pt`, `query_embeddings_dse.pt`, `embeddings_mapping.json` và `offline_dse_encode_seconds`.
4. **Bước B4 — `ColQwen2.5` (mặc định HEAVEN) mã hóa `5.385` trang (+ `172` câu & `input_ids` cho kiểm parity batch):** chia shard song song theo kết quả pilot, gộp đúng thứ tự `embeddings_mapping.json` (xác minh khớp byte-exact với bảng ánh xạ của B3), `pad_sequence(..., padding_side='left', padding_value=0)` và `F.normalize(..., p=2, dim=-1)` khớp nguyên bản `encoder.py:130,257` → ghi `embeddings_colqwen25.pt`, `input_ids_colqwen25.pt`, `query_embeddings_colqwen25.pt`, `query_input_ids_colqwen25.pt` và `offline_colqwen25_encode_seconds`.

### 4.3. Giai đoạn C — Chạy inference & đo online warm trên `NVIDIA L4` (`qrels_read = false`)

#### Nhánh 1: `HEAVEN` (chuẩn công thức `3eea5ca6`, container L4 riêng với image upstream `3eea5ca6`)
1. **Lượt đối chiếu batch nguyên bản (`C1a`: `heaven-batch-rankings.jsonl` + sidecar điểm `heaven-batch-sidecar.jsonl`):**
   - Chạy thẳng `scripts/run_external_vidoseek.py heaven --repo /opt/HEAVEN --cohort ... --out ...` trên checkout sạch `3eea5ca6` (`check_repo` bắt buộc pass, không sửa `scripts/`), tạo `heaven-batch-rankings.jsonl` (bỏ trường `latency_ms`, gắn `live_latency_ms = null`).
   - Dùng wrapper riêng trong thư mục task (`modal_heaven_worker.py`) chạy cùng đường gọi `HEAVEN` @ `3eea5ca6` (hoặc chặn bắt tensor trả về của `runner.stage2.filter_and_combine()` trong cùng container mà không chỉnh sửa repo) để lưu sidecar ngoài Git `.cache/heaven-vidoseek-test172-20261210/heaven-batch-sidecar.jsonl` gồm `top20_scores` (theo `page_id`), `stage1_top200_page_ids` và `stage2_top50_page_ids`; xác minh `top-20` `page_ids` từ wrapper khớp tuyệt đối `172/172` với `heaven-batch-rankings.jsonl`.
2. **Lượt đo online warm từ câu hỏi thô (`C1b`: `heaven-online-rankings.jsonl` + `heaven-online-sidecar.jsonl`, lấy công thức batch `3eea5ca6` làm chuẩn):**
   - **Quy tắc chuẩn hóa bắt buộc để tương đương toán học với `3eea5ca6`:** Trong mã nguồn `HEAVEN` @ `3eea5ca6` (`scripts/run_external_vidoseek.py:110-120`, `stage2.py:163-293`, `utils.py:105-125`), lần nạp lại `score_cache` gọi `load_embedding()` chuẩn hóa L2 theo chiều trang (`F.normalize(..., p=2, dim=-1)`) trên **toàn bộ `5.385` trang** cho **cả 3 vector điểm** (`score_stage1`, `score_key`, `score_non_key`) **trước** khi áp mask `top-200` và `top-50`. Để bảo toàn tuyệt đối thứ hạng và điểm của mã `3eea5ca6` đã pin (không tạo biến thể khác công thức), nhánh `HEAVEN` online giữ nguyên cả 3 phép chuẩn hóa L2 toàn kho này.
   - Nạp sẵn offline (`offline_seconds` tách riêng): `DSEEncoder` (`bfloat16`), `ColQwen25Encoder` (`bfloat16`), `QueryPreprocessor` (`Qwen2.5-VL-3B-Instruct` tokenizer + NLTK tagger đóng gói sẵn trong image, **0 lượt tải mạng**), cùng các tensor chỉ mục đã chuẩn hóa L2 về `float32` hệt `load_embedding()` (`vs_page_embeddings_dse`, `page_embeddings_dse`, `page2chunkidx_mapping`, và `image_embeddings_colqwen25` ~`2,1–2,7 GB` ở `float32`) trên GPU L4.
   - Chạy `3` lượt warm-up (loại khỏi mọi thống kê).
   - Với từng câu trong `172` câu theo đúng thứ tự `cohort.json`, đo trọn một khung `torch.cuda.synchronize()` + `perf_counter()` từ chuỗi câu hỏi thô `query` đến danh sách `top-20` `page_id`:
     - Mã hóa câu hỏi `DSE` (`_process_single_query` + `F.normalize(..., p=2, dim=-1).float()`).
     - Stage-1 (tương đương `stage1.py:169-186` + `stage2.py:164`): `vs_page_scores = q_dse @ vs_page_embeddings_dse.T` → ánh xạ sang `5.385` trang bằng `max` trên các chunk của trang → chọn `top 50%` (`2.692` trang) → tính `q_dse @ page_embeddings_dse[kept].T` rồi rải vào vector `5.385` khởi tạo bằng `0` → `score_stage1_raw = 0.1 * page_vs + 0.9 * filtered_page_scores` → **`score_stage1_norm = F.normalize(score_stage1_raw, p=2, dim=-1)`** → chọn `top-200` (`k=200`).
     - Mã hóa câu hỏi `ColQwen2.5` (`_process_single_query` + `F.normalize(..., p=2, dim=-1).float()`) → `decode_query` + `clean_tokens` + `get_pos_tags` + `split_query` tách `query_key` (danh từ `N*`) và `query_non_key` (các token còn lại).
     - Stage-2 chuẩn `3eea5ca6` (bảo vệ trường hợp `len(key_indices) == 0` hoặc `len(non_key_indices) == 0` trả về `0`):
       - Tính `score_key_full` trên toàn kho `5.385` trang theo block `batch_size = 256` (hệt `score_multi_vector`) → **`score_key_norm = F.normalize(score_key_full, p=2, dim=-1)`** → áp mask `top-200` → chọn `k_refine = 50` (`int(200 * 0.25)`).
       - Tính `score_non_key_full` trên toàn kho `5.385` trang theo block `batch_size = 256` → **`score_non_key_norm = F.normalize(score_non_key_full, p=2, dim=-1)`** → áp mask `top-50`.
       - `final_score = 0.3 * score_stage1_norm + 0.7 * (score_key_masked + score_non_key_masked)` → sắp giảm dần theo `(-score, page_id)` lấy `top-20`.
     - **Lưu hậu đồng hồ vào `heaven-online-sidecar.jsonl` (ngoài vùng bấm giờ):** `top20_scores` (theo `page_id`), `stage1_top200_page_ids`, `stage2_top50_page_ids`, và sub-stage timings (`dse_encode_ms`, `stage1_ms`, `colqwen_encode_pos_ms`, `stage2_key_ms`, `stage2_non_key_ms`, `combine_ms`) để công khai minh bạch chi phí tính chuẩn hóa L2 toàn kho của `3eea5ca6`.
   - **Kiểm tra parity bắt buộc TRƯỚC khi niêm phong (`HEAVEN online` vs `HEAVEN batch`):** đối chiếu trực tiếp `heaven-online-rankings.jsonl` + `heaven-online-sidecar.jsonl` với `heaven-batch-rankings.jsonl` + `heaven-batch-sidecar.jsonl` trên đủ `172` câu (`max_abs_top20_score_diff`, số câu khớp tuyệt đối `top-1`, `top-3`, `top-10`, `top-20`). Yêu cầu `max_abs_top20_score_diff <= 1e-4` và lệch `top-20` `<= 1/172` câu (chỉ dung sai số học `bf16`/tie-break); nếu vượt ngưỡng, dừng trước bước niêm phong để điều tra nguyên nhân!

#### Nhánh 2 & 3: `F9` ($\lambda = 0,9$) và `static + Qwen4B` ($\lambda = 0,8$) (cùng container L4, image `m22-modal.lock`)
- Nạp sẵn offline (`offline_seconds` tách riêng): `5.385` bản ghi OCR M2.6 + chỉ mục `BM25` (`k1=1,5; b=0,75`), `5.385` vector `BGE-M3` và `ColQwen2.5` (`max_pixels=200704`) từ `qpaf-m28-score-cache`, 3 mô hình `BAAI/bge-m3`, `ColQwen2.5-v0.2` (cấu hình precision đã khóa sau Pilot Check), `Qwen3-Reranker-4B` (`bf16`), và gate `F9` (`QPAF` `LabGate`) + `static` `[0,0; 0,1; 0,9]`.
- Chạy `3` lượt warm-up đầy đủ (cả 2 nhánh, loại khỏi mọi thống kê).
- **Lịch đối trọng `AB/BA` (`86/86`, seed `20261210`) và phạm vi so sánh độ trễ:** chia `172` câu thành `86` khối `2` câu; mỗi khối hoán vị ngẫu nhiên `[("f9_live", "static_qwen4b_live"), ("static_qwen4b_live", "f9_live")]`, bảo đảm đúng `86` lượt chạy trước và `86` lượt chạy sau cho mỗi nhánh; lưu `arm_order` từng câu. **Ghi rõ phạm vi khi báo độ trễ:** thiết kế đối trọng `AB/BA` `86/86` áp dụng riêng cho cặp `F9 (live)` vs `static + Qwen4B (live)` chạy xen kẽ trong **cùng một container L4**; còn phép so độ trễ giữa `F9`/`static` với `HEAVEN (online)` là phép **ghép cặp theo từng câu hỏi (172 câu giống hệt nhau) qua hai lượt chạy container ấm riêng biệt trên cùng chủng loại phần cứng `NVIDIA L4`** (do `HEAVEN` dùng image upstream `3eea5ca6` tách biệt với `m22-modal.lock`).
- **Đường online bấm giờ độc lập cho từng nhánh (tuyệt đối không chia sẻ điểm Stage-1 hay ứng viên giữa 2 nhánh trong vòng đo):**
  1. `torch.cuda.synchronize(); t0 = perf_counter()`
  2. Truy xuất toàn kho `5.385` trang từ câu hỏi thô: `BM25.search(q)` + `BGE-M3` encode & matmul + `ColQwen2.5` encode & MaxSim.
  3. Sinh tập ứng viên đúng luật khóa M2.8 (`qpaf_m28_top_document_expansion_v1`): hợp `top-200` mỗi kênh `C0` + RRF toàn kho (`k=60`, thứ tự cộng `bm25, dense, visual`, phá hòa `page_id` tăng dần) → chọn `1` tài liệu có `max_page_rrf` lớn nhất (phá hòa `document_id` tăng dần) → bổ sung các trang còn thiếu của tài liệu đó theo `(-rrf, page_id)` tới trần `600` trang → sắp tập ứng viên theo `page_id` tăng dần.
  4. Tính điểm tầng 1 bằng `QPAF` (`build_features` + `LabGate`, `f9_live`) hoặc `static` (`minmax(raw) @ [0.0, 0.1, 0.9]`, `static_qwen4b_live`) → chọn `top-20` riêng (`argsort(-score, kind='stable')[:20]`).
  5. Chấm `Qwen3-Reranker-4B` trên đúng `20` cặp `(q, OCR M2.6)` (`batch_size=4`, `max_length=1024`).
  6. Trộn điểm bằng đúng hàm F9 nguyên bản `qpaf.lab.rerank.fuse_scores(stage1, qwen_logits, lam, k=20)` (`minmax` của `stage1[top20]` và `minmax` của `qwen_logits[top20]` trên riêng `top-20`, cột hằng ánh xạ về `0,0`, `final[top20] = 2,0 + (1 - λ) * minmax(stage1[top20]) + λ * minmax(qwen_logits[top20])`, với `λ = 0,9` cho `f9_live` và `λ = 0,8` cho `static_qwen4b_live`) → sắp giảm dần theo `(-score, page_id)` trích `top-20` `page_id`.
  7. `torch.cuda.synchronize(); latency_ms = (perf_counter() - t0) * 1000.0`
  8. **Lưu hậu đồng hồ vào sidecar ngoài Git (`f9-live-sidecar.jsonl`, `static-qwen4b-live-sidecar.jsonl`, ngoài vùng bấm giờ):** danh sách đầy đủ `candidate_pool_page_ids` (đúng tập M2.8 đã mở rộng tối đa `600` trang để chấm trực tiếp độ phủ pool), `candidate_count`, `candidate_ids_sha256`, `stage1_top20_ids`, `stage1_top20_scores`, `qwen_top20_logits`, `final_top20_scores`, `arm_order`, và sub-stage timings (`stage1_ms`, `expansion_ms`, `gate_ms`, `qwen_ms`).
- **Tái tính hàng replay cùng $\lambda = 0,8$ & kiểm parity trước niêm phong:**
  - Từ `stage1_top20_scores` và `qwen_top20_logits` đã lưu của `f9_live` và `static_qwen4b_live`, tạo `f9-replay-lam08-rankings.jsonl` và `static-qwen4b-replay-lam08-rankings.jsonl` (`live_latency_ms = null`).
  - Kiểm `static-qwen4b-replay-lam08` khớp `static-qwen4b-live` với sai số `<= 1e-12` và `0` lệch thứ hạng.
  - Đối chiếu `f9-live` và `static-qwen4b-live` với file lịch sử `results/lab/vidoseek/heldout/test_predictions.csv.gz` (ghi rõ số câu khớp `top-1`/`top-3`/`top-20` và nguyên nhân nếu có sai khác nhỏ do `bf16` L4 `torch 2.7.1` so với A10G `torch 2.11.0`; **đầu ra live mới trên L4 là nguồn chính thức cho bảng đối chứng cùng giao thức**).

---

## 5. Kỷ luật ngân sách escrow (`<= $3,50` USD), niêm phong, chấm chung & thống kê

### 5.1. Cơ chế giữ chỗ ngân sách (`evidence/budget-ledger.json`)
- Kế thừa nguyên vẹn thiết kế escrow đã kiểm chứng ở Mục 4:
  - Đơn giá `$0,000206`/L4-giây, `overhead_buffer_seconds = 120`, `retries = 0`, trần cứng **`$3,50` USD**.
  - Trước mọi lệnh `spawn`, kiểm `reconciled_usd + active_reserved_usd + batch_reserved_usd <= 3.50` và ghi trạng thái `"reserved"`.
  - Khi hoàn tất: đối soát `"completed"` với `billed_gpu_seconds = max(container_wall_seconds, local_wall_seconds)`.
  - Khi timeout/lỗi/hủy: đối soát `"timeout_or_cancelled"` và **tính đủ 100% `reserved_seconds = timeout_s + 120`**.
- **Tách riêng 3 lớp chi phí/thời gian trong báo cáo:**
  1. *Tổng chi phí GPU cả thí nghiệm:* tổng tất cả bản ghi trong `budget-ledger.json` (gồm pilot, lập chỉ mục HEAVEN, batch parity, đo online 3 hệ thống và mọi job lỗi nếu có) đối chiếu trần `$3,50`.
  2. *Chi phí & thời gian dựng chỉ mục offline (1 lần cho kho 5.385 trang):* báo riêng `HEAVEN` (đo thực tế trên L4: `DLA + assemble + DSE + ColQwen2.5`) và `M2.6 / M2.8` (trích hồ sơ khóa để đối chiếu phạm vi).
  3. *Chi phí & độ trễ vận hành online warm trên `1.000` câu:* tính riêng từ `mean_ms` thực đo của **đúng 3 cấu hình bấm giờ online** (`GPU-s/1.000 câu = mean_ms`, `L4 USD/1.000 câu = mean_ms × $0,000206`).

### 5.2. Niêm phong & chấm chung bằng `scripts/external_test172.py`
1. Chạy `scripts/external_test172.py seal` tạo 6 biên nhận niêm phong độc lập (`qrels_read = false`) và `evidence/pre-seal-parity.json`:
   - `heaven-online` (`ranking_scope=full_corpus`, `timing_scope=online_retrieval`, `device="NVIDIA L4"`, kèm `latency_ms` trên đủ `172` dòng JSONL, `--gpu-seconds = sum(latency_ms) / 1000.0`, và `--usd-per-gpu-second 0.000206` để `estimated_gpu_usd_per_1000 == mean_ms * 0.000206` khớp `<= 1e-12` với §5.1)
   - `f9-live` (`ranking_scope=full_corpus`, `timing_scope=online_retrieval`, `device="NVIDIA L4"`, cùng quy tắc `latency_ms` & `--gpu-seconds` ở trên)
   - `static-qwen4b-live` (`ranking_scope=full_corpus`, `timing_scope=online_retrieval`, `device="NVIDIA L4"`, cùng quy tắc `latency_ms` & `--gpu-seconds` ở trên)
   - `heaven-batch` (`ranking_scope=full_corpus`, **bỏ hẳn trường `latency_ms`** trong các dòng JSONL để `external_test172.py seal` ghi `timing = null`; ghi `live_latency_ms = null` trong bảng tổng hợp)
   - `f9-replay-lam08` (`ranking_scope=full_corpus`, **bỏ hẳn trường `latency_ms`** trong JSONL → `timing = null`; `live_latency_ms = null`)
   - `static-qwen4b-replay-lam08` (`ranking_scope=full_corpus`, **bỏ hẳn trường `latency_ms`** trong JSONL → `timing = null`; `live_latency_ms = null`)
2. **Băm sidecar kèm niêm phong & cổng rà soát bắt buộc trước khi chấm nhãn:** trước khi mở nhãn, ghi SHA-256 của cả 4 tệp sidecar ngoài Git (`heaven-batch-sidecar.jsonl`, `heaven-online-sidecar.jsonl`, `f9-live-sidecar.jsonl`, `static-qwen4b-live-sidecar.jsonl`) và xác nhận `top-20` `page_ids` trong mỗi sidecar khớp tuyệt đối `172/172` với tệp `*.rankings.jsonl` tương ứng vào `evidence/pre-seal-parity.json`. Commit toàn bộ biên nhận `*.seal.json` và `pre-seal-parity.json` lên git, xác minh parity `HEAVEN online vs batch` (cả điểm lẫn thứ hạng), `static replay <= 1e-12`, `AB/BA` cân bằng `86/86`, và `0` đọc `qrels`.
3. **Chấm chính bằng `scripts/external_test172.py score` + bước bổ sung cho `Recall@20` và độ phủ ứng viên:**
   - Chạy `scripts/external_test172.py score` đối với từng tệp niêm phong trên `qrels_test_sealed.json` (`05eaaa81...`) để lấy 3 chỉ số chính **`nDCG@10`**, **`Recall@1`**, **`Recall@3`** (tái kiểm khớp `<= 1e-12` giữa đầu ra `external_test172.py score` và bảng tổng hợp!).
   - Vì `scripts/external_test172.py score` chỉ xuất 3 chỉ số trên, bước bổ sung tách biệt trong `heaven_eval.py score-all` (chỉ chạy sau khi xác minh commit seal và đối chiếu đúng SHA-256 các tệp sidecar trong `pre-seal-parity.json`) dùng cùng công thức `qpaf.jev.evaluation._metrics` để tính **`Recall@20`** trên danh sách `top-20` đã niêm phong và **độ phủ tầng ứng viên** (`HEAVEN` Stage-1 `top-200`, `HEAVEN` Stage-2 `top-50`, `M2.8` pool tối đa `600` trang từ `candidate_pool_page_ids`, và `top-20` đầu vào Qwen của `F9` / `static`), rồi gộp tách bạch vào `evidence/test172-comparison-results.json`.

### 5.3. Chỉ số, bootstrap cụm tài liệu & quy tắc diễn giải
- **Chỉ số mức trang (đúng công thức `qpaf.jev.evaluation._metrics` trong `external_test172.py`):**
  - Chính: **`nDCG@10`**, **`Recall@1`**, **`Recall@3`**.
  - Chẩn đoán độ phủ ứng viên: **`Recall@20`** (trên top-20 cuối của 3 hệ thống), cùng độ phủ tầng ứng viên (`HEAVEN` Stage-1 `top-200` / Stage-2 `top-50` vs `M2.8` pool tối đa `600` trang và `top-20` đầu vào Qwen của `F9` / `static`).
- **Ước lượng bất định ghép cặp theo cụm tài liệu:**
  - Dựng thành phần liên thông hai phía `(query_id, positive_document_id)` từ `qrels_test_sealed.json` + `page_hashes.csv`; báo cáo rõ số tài liệu dương và số cụm liên thông thực tế $K_{\text{test172}}$.
  - Chạy **`10.000` lượt bootstrap cụm** (`seed = 20261209`) cho tất cả hiệu ghép cặp:
    - Chất lượng (`nDCG@10`, `Recall@1`, `Recall@3`): `F9 (live) − HEAVEN (online)`, `static + Qwen4B (live) − HEAVEN (online)`, `F9 (live) − static + Qwen4B (live)`, và hàng chẩn đoán cùng $\lambda = 0,8$: `F9 (replay, λ=0,8) − static + Qwen4B (replay, λ=0,8)`.
    - Độ trễ live warm (`Δms` ghép cặp trên cùng 172 câu): `F9 (live) − static + Qwen4B (live)` (**đối trọng `AB/BA` `86/86` trong cùng container L4**), và `F9 (live) − HEAVEN (online)`, `static + Qwen4B (live) − HEAVEN (online)` (**ghép theo 172 câu hỏi qua hai lượt chạy container ấm riêng trên cùng loại `NVIDIA L4`**), kèm tỉ số tốc độ `mean_ms_A / mean_ms_B` và `p50`/`p95`.
  - Lưu `bootstrap_inputs` tự đủ (`clusters`, `per_query_metrics`, `per_query_live_ms`) vào `evidence/test172-comparison-results.json` để `verify_bundle.py --check-hashes` tái tính toàn bộ `10.000` lượt bootstrap với sai số `<= 1e-12` trên bản `git clone` sạch không cần `.cache/`.
- **Khung diễn giải trung thực (gắn bảo vệ luận văn):**
  - Ghi rõ mọi kết quả `TEST-172` là **post-hoc**.
  - Khẳng định lợi thế chất lượng trước `HEAVEN` chỉ khi cận dưới `CI95` cụm của hiệu ghép cặp `> 0` (báo tách biệt từng chỉ số `nDCG@10`, `Recall@1`, `Recall@3`).
  - Báo song song đánh đổi tốc độ/chi phí: nếu `F9` / `static + Qwen4B` đạt chất lượng cao hơn `HEAVEN` nhưng chậm hơn rõ rệt do bước `Qwen3-Reranker-4B` trên 20 trang, nêu tường minh cả mức tăng chất lượng lẫn hệ số chậm hơn (ms/câu và L4 USD/1.000 câu) thay vì chỉ nhấn một vế.

---

## 6. Kiến trúc mã nguồn, kiểm thử TDD và bộ xác minh 8 hạng mục

Toàn bộ mã mới đặt gọn trong `docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/`:

| Module | Môi trường | Trách nhiệm |
| --- | --- | --- |
| `heaven_common.py` | Python thuần (stdlib + `numpy` lazy) | Chọn tập 5 PDF pilot tất định không nhãn, kiểm ánh xạ `5.385` trang (`{doc}_{page}.png` ↔ `page_id`), tính đúng luật mở rộng ứng viên M2.8 (`top-200` + RRF `k=60` top-1 doc), kiểm lịch đối trọng `AB/BA`, kiểm parity live–batch/replay, quản lý sổ cái escrow (`<= $3,50`), và bootstrap cụm `10.000` lượt |
| `modal_heaven_worker.py` | Modal L4 (image riêng cho `HEAVEN` `3eea5ca6`) | Pilot 5 PDF + fixture `Case 1 / naive_concat` + 10 câu (cả batch vs online `3eea5ca6` và probe chấm batch `batch_size=256`); dựng index 5.385 trang bền vững theo 4 bước (`DLA`, `assemble+VS-page`, `DSE`, `ColQwen2.5`); chạy `run_external_vidoseek.py heaven` + wrapper lưu `heaven-batch-sidecar.jsonl` và vòng đo online warm `172` câu chuẩn hóa L2 toàn kho `3eea5ca6` + `heaven-online-sidecar.jsonl`; đối soát `budget-ledger.json` |
| `modal_f9_online_worker.py` | Modal L4 (image `m22-modal.lock`) | Pilot 10 câu đối chiếu tập ứng viên M2.8 & đỉnh VRAM; chạy đo online warm `172` câu xen kẽ `AB/BA` (`86/86`) cho `F9` ($\lambda = 0,9$) và `static + Qwen4B` ($\lambda = 0,8$) từ câu hỏi thô trên chỉ mục `5.385` trang M2.8; lưu đầy đủ `candidate_pool_page_ids` + logit Qwen vào sidecar hậu đồng hồ; đối soát `budget-ledger.json` |
| `heaven_eval.py` | Python cục bộ (`anaconda3`) | `prepare-policy` (kiểm khớp F9 `<= 1e-12` + xuất `benchmark-policy.json`), `build-replays` (tạo hàng replay `λ=0,8`, băm 4 tệp sidecar & kiểm `pre-seal-parity.json`), `seal-all` (gọi `scripts/external_test172.py seal`), `score-all` (xác minh seal đã commit + SHA-256 sidecar trước khi gọi `scripts/external_test172.py score`, chạy bước bổ sung tính `Recall@20` & độ phủ tầng ứng viên, dựng cụm tài liệu, tính `10.000` lượt bootstrap và xuất `test172-comparison-results.json`) |
| `test_heaven_benchmark.py` | `python -W error -m unittest` | Bộ test TDD đỏ → xanh kiểm chứng: ánh xạ `5.385` trang & shim `naive_concat`, khớp bit-exact hàm mở rộng M2.8 online với `qpaf.m28.expansion`, cân bằng `AB/BA`, parity `HEAVEN` online vs batch chuẩn hóa L2 toàn kho `3eea5ca6` trên tensor giả lập (cả điểm lẫn thứ hạng), đối chiếu sidecar + `Recall@20` & độ phủ pool, tách bạch `live_latency_ms = null` cho replay, escrow `<= $3,50`, cô lập import `/root/` & `.venv` (hỗ trợ `skipTest` trên fresh clone), và helper kiểm chứng |
| `verify_bundle.py` | Python cục bộ (`anaconda3`) | Kiểm chứng độc lập 8 hạng mục: (1) toàn bộ unit test (`test_heaven_benchmark.py` + `test_router.py` + `test_multiseed.py` + `test_ablation.py` + `tests/test_external*.py`), (2) chuỗi niêm phong `external_test172.py` + `sealed_at_utc` + `pre-seal-parity.json` + SHA-256 4 sidecar (`--require-local-cache` kiểm file `.jsonl` cục bộ), (3) sạch schema / 0 `NaN`/`Inf` / đúng 7 SHA HF + commit `3eea5ca6` / 0 đường dẫn người dùng, (4) tái tính toàn bộ chỉ số & `10.000` lượt bootstrap cụm từ `bootstrap_inputs` (`<= 1e-12`) + khớp `external_test172.py score` + 0 độ trễ live trên hàng replay, (5) đối soát từng bản ghi `budget-ledger.json` (`<= $3,50`, `active_reserved_usd == 0`), (6) vệ sinh git (`--check-branch-base` trên `6465397..HEAD`, 0 `.parquet`/`qrels`/`*.pt`), (7) kiểm liên kết Markdown & URL Modal trong `README.md` + `evidence/workflow.md`, (8) kiểm toàn bộ `hashes.json` (`--check-hashes` không ghi đè `verification.json`) |

### Tiêu chí hoàn tất (Definition of Done)
- Cả 3 hệ thống (`HEAVEN`, `F9 λ=0,9`, `static + Qwen4B λ=0,8`) có đủ dự đoán niêm phong, điểm chấm thống nhất từ `scripts/external_test172.py`, độ trễ warm online thực đo trên `NVIDIA L4`, và 2 hàng replay cùng `λ=0,8` (không gắn độ trễ live).
- Pilot check hoàn tất trước lượt chạy đầy đủ; tổng chi phí đối soát trong `evidence/budget-ledger.json` `<= $3,50` USD với `active_reserved_usd == 0,0`.
- Báo cáo tiếng Việt `README.md` và `evidence/workflow.md` đạt 0 sai lệch `ROUND_HALF_UP`, phân tách rõ số đo cùng giao thức vs số bài báo và ghi nhận rõ tính chất post-hoc.
- `verify_bundle.py --check-hashes` đạt `8/8` cả trên worktree lẫn trên một bản `git clone` sạch.

### Rà soát trước công bố GitHub

Theo yêu cầu công bố các kết quả đã hoàn tất, chuẩn hóa kết luận về Qwen theo phạm vi đối chứng toàn hệ thống trên TEST-172 và đồng bộ số lượng 118 test trong hướng dẫn. Lưu số đo, niêm phong và biên nhận thí nghiệm gốc. Xác minh lại bộ bằng chứng rồi công bố nhánh nghiên cứu riêng.
