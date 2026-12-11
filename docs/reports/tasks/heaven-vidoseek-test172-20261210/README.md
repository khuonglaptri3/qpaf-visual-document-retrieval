# Đối chứng cùng giao thức `HEAVEN` vs `F9` vs `static + Qwen4B` trên `ViDoSeek TEST-172` (NVIDIA L4)

Báo cáo Mục 5 hoàn tất phép đối chứng cùng giao thức trên toàn bộ **`172` câu hỏi và `5.385` trang (`292` PDF)** của `ViDoSeek TEST-172` giữa phương pháp truy xuất đa phương thức đã công bố **`HEAVEN`** ([`juyeonnn/HEAVEN`](https://github.com/juyeonnn/HEAVEN/tree/3eea5ca61f492d3fa18594d455ee10024932f851) tại commit khóa `3eea5ca61f492d3fa18594d455ee10024932f851`, tự dựng chỉ mục riêng từ `5.385` ảnh trang và tự truy xuất toàn kho) với **`F9` (`QPAF + Qwen4B`, $\lambda = 0,9$)** và **`static + Qwen4B` (`F7`, $\lambda = 0,8$)** (cùng tự truy xuất 3 kênh `BM25 + BGE-M3 + ColQwen2.5` trên toàn kho `5.385` trang, mở rộng ứng viên đúng quy tắc M2.8, rồi gọi `Qwen/Qwen3-Reranker-4B` trên `top-20`). Cả ba hệ thống được đo **online warm từ chuỗi câu hỏi thô đến thứ hạng cuối trên cùng chủng loại GPU `NVIDIA L4` (`24 GB`)** và chấm bằng **cùng một bộ chấm mức trang** ([`scripts/external_test172.py`](../../../../scripts/external_test172.py)), kèm 3 cấu hình đối chiếu không gắn độ trễ live (`heaven-batch`, `f9-replay-lam08`, `static-qwen4b-replay-lam08`). Toàn bộ giao thức, ngưỡng pin, danh sách pilot và quy tắc niêm phong trước chấm điểm được khóa trước trong [đặc tả](superpowers/spec.md), [kế hoạch](superpowers/plan.md) và [chính sách benchmark](evidence/benchmark-policy.json) (`qrels_read = false`).

---

## Tóm tắt điều hành (Executive Summary)

> **Lưu ý tình trạng tập đánh giá (`post-hoc`):** `ViDoSeek TEST-172` (`172` câu, `5.385` trang) là benchmark **post-hoc** dùng để kiểm chứng khả năng tái lập và đối chứng trực tiếp cùng giao thức với phương pháp đã công bố (`HEAVEN`), **KHÔNG phải tập chia tổng quát hóa chưa từng chạm nhãn** — năng lực tổng quát hóa ngoài phân bố đã được kiểm chứng tách biệt trong [Giai đoạn 1](../qpaf-controlled-ablation-20261209/README.md), [Mục 3](../qpaf-qarf-multiseed-20261209/README.md) và [Mục 4](../qpaf-router-live-20261210/README.md). Toàn bộ trọng số gate (`seed = 20260820`), tham số trộn ($\lambda = 0,9$ / $0,8$), quy tắc M2.8 và mã `HEAVEN @ 3eea5ca6` đều khóa trước và không hề tinh chỉnh theo nhãn `TEST-172`; mọi dự đoán và sidecar được băm niêm phong và commit trước khi mở `qrels_test_sealed.json` (`05eaaa81...`).

Trên đúng **`172` câu hỏi, `5.385` trang (`292` PDF) và `K = 131` cụm tài liệu liên thông** (`10.000` lượt bootstrap phân tầng theo cụm `seed = 20261209`, chi tiết tại [test172-comparison-results.json](evidence/test172-comparison-results.json)):

- **Chất lượng mức trang (`nDCG@10`, `Recall@1`, `Recall@3`, `Recall@20`):**
  - **`F9` (`QPAF + Qwen4B`, $\lambda = 0,9$, live):** đạt **`0,8928` nDCG@10** (`CI95 [0,8491; 0,9314]`), **`80,81%` Recall@1** (`[74,16; 87,01]`), **`92,44%` Recall@3** (`[87,57; 96,53]`), **`97,67%` Recall@20** (`[95,24; 99,44]`). So ghép cặp với `HEAVEN (online)` (`0,8223` nDCG@10, `66,86%` Recall@1, `87,21%` Recall@3, `97,09%` Recall@20), `F9` vượt có ý nghĩa thống kê **`+0,0705` nDCG@10** (`[+0,0289; +0,1140]`), **`+13,95 điểm %` Recall@1** (`[+6,41; +21,74]`) và **`+5,23 điểm %` Recall@3** (`[+0,56; +10,29]`).
  - **`static + Qwen4B` (`F7`, $\lambda = 0,8$, live):** đạt **`0,8926` nDCG@10** (`[0,8495; 0,9305]`), **`79,65%` Recall@1** (`[72,96; 85,98]`), **`93,60%` Recall@3** (`[89,02; 97,56]`), **`97,67%` Recall@20** (`[95,24; 99,44]`). So với `HEAVEN (online)`, `static + Qwen4B` cũng vượt **`+0,0703` nDCG@10** (`[+0,0315; +0,1109]`), **`+12,79 điểm %` Recall@1** (`[+5,59; +20,35]`) và **`+6,40 điểm %` Recall@3** (`[+1,79; +11,18]`).
  - **`F9` vs `static + Qwen4B`:** không có khác biệt có ý nghĩa thống kê — `f9-live − static-qwen4b-live` đạt `+0,0002` nDCG@10 (`CI95 [-0,0091; +0,0101]`), `+1,16 đpt` Recall@1 (`[-1,12; +3,61]`); ở cùng hệ số trộn $\lambda = 0,8$ (`replay`), hiệu còn nhỏ hơn (`-0,0001` nDCG@10 `[-0,0017; +0,0019]`, **`0,00 đpt` Recall@1** `[0,00; 0,00]`).
  - **Cơ chế khác biệt:** Độ phủ tầng `top-20` của `HEAVEN` (`97,09%` `Recall@20`) gần như ngang bằng `F9` / `static` (`97,67%`, $\Delta = +0,58\text{ đpt}$, `CI95 [-1,78; +3,13]`), nên toàn bộ lợi thế chất lượng của `F9` / `static + Qwen4B` phát sinh **bên trong top-20** nhờ bước đọc sâu văn bản OCR bởi `Qwen/Qwen3-Reranker-4B`, chứ không phải do gate `QPAF` vượt trội `static`.
- **Đánh đổi độ trễ & chi phí vận hành trên `NVIDIA L4` (trung thực hai vế):**
  - **`HEAVEN (online)`** chỉ mất trung bình **`185,79 ms/câu`** (`p50 = 183,60 ms`, `p95 = 200,30 ms`; **`$0,0383 / 1.000` câu** trên L4).
  - **`static + Qwen4B (live)`** mất **`2.205,02 ms/câu`** (`11,87×` chậm hơn `HEAVEN`, `+2.019,23 ms`, `$0,4542 / 1.000` câu), và **`F9 (live)`** mất **`2.319,86 ms/câu`** (`12,49×` chậm hơn `HEAVEN`, `+2.134,07 ms`, `$0,4779 / 1.000` câu; và chậm hơn `static-qwen4b-live` `+114,84 ms` `[+56,92; +174,80]` trong đối trọng `AB/BA 86/86`). Gần **`94%`** độ trễ online của `F9` (`2.175,49 ms`, `93,78%`) và `static + Qwen4B` (`2.062,75 ms`, `93,55%`) nằm ở `Qwen/Qwen3-Reranker-4B` chạy trên `20` trang ứng viên.
- **Chi phí GPU toàn thí nghiệm (`budget-ledger.json`):** Tổng sổ cái đối soát 29 job (`23` hoàn tất + `6` timeout/lỗi debug ở vòng pilot) là **`21.469,19` L4-giây = `$4,42265` (`$4,4227`) / `$8,00` USD** (trần ban đầu `$3,50` được người dùng phê duyệt nâng lên `$8,00` sau khi pilot vượt Gate 1–3, ghi nhận tại commit `a775bbf`; `active_reserved_usd = $0,0000`).

---

## 1. Kết quả cùng giao thức trên `NVIDIA L4` (`TEST-172`: `172` câu, `5.385` trang, `K = 131` cụm)

### Bảng 1 — Kết quả toàn bộ 6 cấu hình đã niêm phong & chấm bằng `scripts/external_test172.py`

Mọi số liệu dưới đây dùng chung bộ chấm mức trang `scripts/external_test172.py` + `compute_supplementary_coverage` (`Recall@20`) trên đúng `172` câu `TEST-172` (`qrels_test_sealed.json` SHA-256 `05eaaa81...`, `K = 131` cụm tài liệu liên thông, `10.000` lượt bootstrap cụm `seed = 20261209`, làm tròn theo `ROUND_HALF_UP`). Ba cấu hình không bấm giờ online (`heaven-batch`, `f9-replay-lam08`, `static-qwen4b-replay-lam08`) được gắn nhãn bắt buộc **`Không áp dụng (replay)`** ở toàn bộ cột độ trễ và chi phí vận hành.

| Hệ thống (`method`) | Trạng thái đo & phạm vi | `nDCG@10` `[CI95]` | `Recall@1` `[CI95]` | `Recall@3` `[CI95]` | `Recall@20` `[CI95]` | `Mean / p50 / p95 (ms)` | `GPU-s (172q)` | `USD / 1.000 câu (L4)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`heaven-online`** (`3eea5ca6`) | Live online (`full_corpus`) | `0,8223` `[0,7771; 0,8652]` | `66,86%` `[59,30; 74,19]` | `87,21%` `[81,87; 92,00]` | `97,09%` `[94,29; 99,42]` | **`185,79 / 183,60 / 200,30`** | **`31,96`** | **`$0,0383`** |
| **`f9-live`** (`QPAF+Qwen4B`, $\lambda=0,9$) | Live online (`full_corpus`, `AB/BA`) | **`0,8928`** `[0,8491; 0,9314]` | **`80,81%`** `[74,16; 87,01]` | `92,44%` `[87,57; 96,53]` | **`97,67%`** `[95,24; 99,44]` | `2.319,86 / 2.183,07 / 3.720,95` | `399,02` | `$0,4779` |
| **`static-qwen4b-live`** (`F7`, $\lambda=0,8$) | Live online (`full_corpus`, `AB/BA`) | `0,8926` `[0,8495; 0,9305]` | `79,65%` `[72,96; 85,98]` | **`93,60%`** `[89,02; 97,56]` | **`97,67%`** `[95,24; 99,44]` | `2.205,02 / 1.975,57 / 3.741,56` | `379,26` | `$0,4542` |
| `heaven-batch` (`run_external_vidoseek.py`) | Batch chuẩn `3eea5ca6` | `0,8223` `[0,7771; 0,8652]` | `66,86%` `[59,30; 74,19]` | `87,21%` `[81,87; 92,00]` | `97,09%` `[94,29; 99,42]` | Không áp dụng (replay) | Không áp dụng (replay) | Không áp dụng (replay) |
| `f9-replay-lam08` ($\lambda=0,8$) | Replay cùng `top-20` của `f9-live` | `0,8925` `[0,8492; 0,9305]` | `79,65%` `[72,96; 85,98]` | `93,02%` `[88,30; 97,06]` | `97,67%` `[95,24; 99,44]` | Không áp dụng (replay) | Không áp dụng (replay) | Không áp dụng (replay) |
| `static-qwen4b-replay-lam08` ($\lambda=0,8$) | Replay khớp `static-qwen4b-live` | `0,8926` `[0,8495; 0,9305]` | `79,65%` `[72,96; 85,98]` | `93,60%` `[89,02; 97,56]` | `97,67%` `[95,24; 99,44]` | Không áp dụng (replay) | Không áp dụng (replay) | Không áp dụng (replay) |

*(Ghi chú hàng replay $\lambda=0,8$: hàng `f9-replay-lam08` loại khác biệt do hệ số trộn $\lambda$, nhưng **vẫn chấm trên chính tập `top-20` do gate `QPAF` của `f9-live` chọn**, còn `static-qwen4b-replay-lam08` chấm trên tập `top-20` của `static`; chênh lệch `f9-replay-lam08 − static-qwen4b-replay-lam08` do đó phản ánh thuần túy khác biệt lựa chọn `top-20` giữa hai gate.)*

### Bảng 1b — Phân rã độ trễ từng chặng warm trên `NVIDIA L4` (trích từ 3 sidecar live, `172` câu)

Độ trễ toàn yêu cầu (`mean_ms`) được đo bằng một khung `torch.cuda.synchronize()` + `perf_counter()` bao trọn từ chuỗi câu hỏi thô đến `top-20` `page_id` sau `3` lượt warm-up. Bảng dưới đây trích trung bình (`mean`) và trung vị (`p50`) từng chặng lưu hậu đồng hồ trong các file sidecar (`f9-live-sidecar.jsonl`, `static-qwen4b-live-sidecar.jsonl`, `heaven-online-sidecar.jsonl`):

| Hệ thống live | Chặng con đo trong vòng warm | `Mean (ms)` | `p50 (ms)` | Tỷ trọng trên tổng `mean_ms` |
|---|---|---:|---:|---:|
| **`heaven-online`** (`185,79 ms`) | `dse_encode_ms` (mã hóa câu hỏi DSE) | `72,24` | `71,26` | `38,88%` |
| `heaven-online` | `stage1_ms` (VS-page + DSE toàn kho `5.385` trang + L2 norm) | `0,73` | `0,72` | `0,39%` |
| `heaven-online` | `colqwen_encode_pos_ms` (ColQwen2.5 + tách POS key/non-key) | `85,34` | `84,21` | `45,93%` |
| `heaven-online` | `stage2_key_ms` (MaxSim toàn kho `5.385` + L2 norm + lọc `top-50`) | `10,60` | `10,52` | `5,71%` |
| `heaven-online` | `stage2_non_key_ms` (MaxSim toàn kho `5.385` + L2 norm + mask `50`) | `11,56` | `11,57` | `6,22%` |
| `heaven-online` | `combine_ms` (trộn `0,3` Stage-1 + `0,7` Stage-2 & xếp hạng) | `4,87` | `4,83` | `2,62%` |
| **`f9-live`** (`2.319,86 ms`) | `stage1_ms` (BM25 + BGE-M3 + ColQwen2.5 `bf16` toàn kho `5.385`) | `126,59` | `125,66` | `5,46%` |
| `f9-live` | `expansion_ms` (hợp `top-200` + RRF + mở rộng M2.8 tối đa `600`) | `15,32` | `15,25` | `0,66%` |
| `f9-live` | `gate_ms` (`build_features` + `LabGate` chọn `top-20`) | `2,45` | `2,21` | `0,11%` |
| `f9-live` | **`qwen_ms`** (`Qwen/Qwen3-Reranker-4B` `bf16` trên `20` trang OCR) | **`2.175,49`** | **`2.037,21`** | **`93,78%`** |
| **`static-qwen4b-live`** (`2.205,02 ms`) | `stage1_ms` (BM25 + BGE-M3 + ColQwen2.5 `bf16` toàn kho `5.385`) | `126,77` | `125,77` | `5,75%` |
| `static-qwen4b-live` | `expansion_ms` (hợp `top-200` + RRF + mở rộng M2.8 tối đa `600`) | `15,36` | `15,29` | `0,70%` |
| `static-qwen4b-live` | `gate_ms` (`minmax @ [0,0; 0,1; 0,9]` chọn `top-20`) | `0,12` | `0,11` | `0,01%` |
| `static-qwen4b-live` | **`qwen_ms`** (`Qwen/Qwen3-Reranker-4B` `bf16` trên `20` trang OCR) | **`2.062,75`** | **`1.834,79`** | **`93,55%`** |

*(Khác biệt ~`0,45 ms` ở `heaven-online` và ~`0,02–0,04 ms` ở `f9-live`/`static-qwen4b-live` giữa tổng các chặng con và `mean_ms` tổng là chi phí điều phối Python ngoài timer con bên trong cùng khung đo đồng hồ chính.)*

---

## 2. Đối chứng ghép cặp chất lượng và độ trễ (`10.000` lượt bootstrap cụm `K = 131`, `seed = 20261209`)

### Bảng 2A — Hiệu số ghép cặp chất lượng (`5` phép so sánh × `4` chỉ số, `W/T/L` theo từng câu)

| Phép đối chứng ghép cặp (`A − B`) | `ΔnDCG@10` `[CI95]` (`W/T/L`) | `ΔRecall@1` (đpt) `[CI95]` (`W/T/L`) | `ΔRecall@3` (đpt) `[CI95]` (`W/T/L`) | `ΔRecall@20` (đpt) `[CI95]` (`W/T/L`) |
|---|---|---|---|---|
| **`f9-live − heaven-online`** | **`+0,0705`** `[+0,0289; +0,1140]` (`41/114/17`) | **`+13,95`** `[+6,41; +21,74]` (`33/130/9`) | **`+5,23`** `[+0,56; +10,29]` (`14/153/5`) | `+0,58` `[-1,78; +3,13]` (`3/167/2`) |
| **`static-qwen4b-live − heaven-online`** | **`+0,0703`** `[+0,0315; +0,1109]` (`40/117/15`) | **`+12,79`** `[+5,59; +20,35]` (`30/134/8`) | **`+6,40`** `[+1,79; +11,18]` (`14/155/3`) | `+0,58` `[-1,78; +3,13]` (`3/167/2`) |
| `f9-live − static-qwen4b-live` | `+0,0002` `[-0,0091; +0,0101]` (`3/163/6`) | `+1,16` `[-1,12; +3,61]` (`3/168/1`) | `-1,16` `[-3,01; 0,00]` (`0/170/2`) | `0,00` `[0,00; 0,00]` (`0/172/0`) |
| `f9-replay-lam08 − static-qwen4b-replay-lam08` | `-0,0001` `[-0,0017; +0,0019]` (`1/168/3`) | `0,00` `[0,00; 0,00]` (`0/172/0`) | `-0,58` `[-1,84; 0,00]` (`0/171/1`) | `0,00` `[0,00; 0,00]` (`0/172/0`) |
| `heaven-online − heaven-batch` | `0,0000` `[0,0000; 0,0000]` (`0/172/0`) | `0,00` `[0,00; 0,00]` (`0/172/0`) | `0,00` `[0,00; 0,00]` (`0/172/0`) | `0,00` `[0,00; 0,00]` (`0/172/0`) |

### Bảng 2B — Hiệu số ghép cặp độ trễ warm online trên `NVIDIA L4` (tách rõ phạm vi thực nghiệm)

> **Quy tắc phạm vi đo độ trễ bắt buộc:** Thiết kế đối trọng **`AB/BA 86/86`** (`seed = 20261210`) áp dụng **riêng cho cặp `f9-live` vs `static-qwen4b-live`** chạy xen kẽ trong **cùng một container L4** (`within_container_abba_86_86`). Do `HEAVEN` yêu cầu image upstream `3eea5ca6` tách biệt (`PyTorch >= 2.5` + NLTK) so với image `m22-modal.lock` của `F9`/`static`, các phép so độ trễ với `heaven-online` là phép **ghép cặp theo từng câu hỏi (đúng `172` câu giống hệt nhau) qua hai lượt chạy container ấm riêng biệt trên cùng chủng loại phần cứng `NVIDIA L4`** (`cross_container_query_paired_same_sku_l4`).

| Phép so sánh độ trễ (`A − B`) | Phạm vi thực nghiệm (`comparison_scope`) | `ΔMean (ms)` `[CI95]` | Tỷ số tốc độ (`Mean_A / Mean_B`) | `W/T/L` (`ms_A > ms_B`) |
|---|---|---:|---:|---:|
| **`f9-live − static-qwen4b-live`** | `AB/BA 86/86` trong cùng container L4 (`within_container_abba_86_86`) | **`+114,84`** `[+56,92; +174,80]` | **`1,05×`** | `110/0/62` |
| **`f9-live − heaven-online`** | Ghép cặp `172` câu qua 2 container ấm riêng trên cùng `NVIDIA L4` (`cross_container_query_paired_same_sku_l4`) | **`+2.134,07`** `[+1.996,16; +2.274,29]` | **`12,49×`** | `172/0/0` |
| **`static-qwen4b-live − heaven-online`** | Ghép cặp `172` câu qua 2 container ấm riêng trên cùng `NVIDIA L4` (`cross_container_query_paired_same_sku_l4`) | **`+2.019,23`** `[+1.873,98; +2.170,06]` | **`11,87×`** | `172/0/0` |

---

## 3. Phân rã độ phủ tầng ứng viên (`8` pools) & Cơ chế tạo khác biệt

### Bảng 3 — Độ phủ trang đúng theo từng tầng ứng viên trên `172` câu `TEST-172`

| Tầng ứng viên (`candidate_pools`) | Hệ thống & nguồn sidecar | Kích thước trung bình `[min; max]` | `Recall` của tập ứng viên |
|---|---|---:|---:|
| `heaven_online_stage1_top200` | `heaven-online` (`Stage-1` sau VS-Page + DSE) | `200,00` `[200; 200]` | **`98,84%`** |
| `heaven_online_stage2_top50` | `heaven-online` (`Stage-2` key refinement) | `50,00` `[50; 50]` | **`97,67%`** |
| `heaven_batch_stage1_top200` | `heaven-batch` (`Stage-1` chuẩn `3eea5ca6`) | `200,00` `[200; 200]` | `98,84%` |
| `heaven_batch_stage2_top50` | `heaven-batch` (`Stage-2` chuẩn `3eea5ca6`) | `50,00` `[50; 50]` | `97,67%` |
| `f9_m28_pool` | `f9-live` (hợp `top-200`/kênh + mở rộng tài liệu M2.8) | `483,09` `[391; 576]` | **`100,00%`** |
| `static_m28_pool` | `static-qwen4b-live` (cùng tập ứng viên mở rộng M2.8) | `483,09` `[391; 576]` | **`100,00%`** |
| `f9_stage1_top20` | `f9-live` (`top-20` đầu vào `Qwen/Qwen3-Reranker-4B`) | `20,00` `[20; 20]` | **`97,67%`** |
| `static_stage1_top20` | `static-qwen4b-live` (`top-20` đầu vào `Qwen/Qwen3-Reranker-4B`) | `20,00` `[20; 20]` | **`97,67%`** |

**Chẩn đoán cơ chế tạo khác biệt:**
1. **`HEAVEN` không hề thiếu độ phủ ở tầng ứng viên:** Ngay tại `top-20` cuối cùng, `HEAVEN` đạt **`97,09%` `Recall@20`**, chỉ kém `F9` / `static` (`97,67%`) đúng **`0,58 điểm %`** (`CI95 [-1,78; +3,13] đpt`, `3` thắng / `167` hòa / `2` thua — hoàn toàn không có ý nghĩa thống kê). Trước đó, `Stage-1 top-200` của `HEAVEN` phủ tới `98,84%` và `Stage-2 top-50` phủ `97,67%` ngang với `top-20` đầu vào của `F9`/`static`.
2. **Toàn bộ bước nhảy chất lượng đến từ `Qwen/Qwen3-Reranker-4B` bên trong `top-20`:** Khi đã có cùng mức độ phủ trang đúng trong `top-20` (~`97%`–`98%`), `HEAVEN` chỉ dựa vào tương đồng embedding thị giác–văn bản (`DSE` + `ColQwen2.5` tách danh từ), đạt `66,86%` Recall@1 (`0,8223` nDCG@10). Ngược lại, `F9` và `static + Qwen4B` đưa `20` trang đó qua `Qwen/Qwen3-Reranker-4B` (cross-encoder `4B` đọc trực tiếp văn bản OCR M2.6), đẩy Recall@1 vọt thêm **`+13,95` / `+12,79 điểm %`** lên `80,81%` / `79,65%` và `nDCG@10` thêm **`+0,0705` / `+0,0703`**.
3. **Vai trò thực sự của gate `QPAF` vs `static`:** Ở cùng $\lambda = 0,8$ (`f9-replay-lam08 − static-qwen4b-replay-lam08`), hai gate chọn ra tập `top-20` có cùng `97,67%` `Recall@20` và sau `Qwen4B` cho hiệu **`-0,0001` nDCG@10** (`[-0,0017; +0,0019]`) và **`0,00 đpt` Recall@1** (`[0,00; 0,00]`). Khác biệt `+1,16 đpt` Recall@1 giữa `f9-live` (`80,81%`) và `static-qwen4b-live` (`79,65%`) chủ yếu đến từ khác biệt hệ số trộn ($\lambda = 0,9$ vs $0,8$) và vẫn nằm gọn trong `CI95 [-1,12; +3,61]`.

---

## 4. Bảng tham chiếu số liệu đã công bố trong bài báo (TÁCH BIỆT TUYỆT ĐỐI khỏi Bảng 1 cùng giao thức)

> **CẢNH BÁO PHƯƠNG PHÁP LUẬN — TÁCH BIỆT TUYỆT ĐỐI KHỎI BẢNG 1:** Các số liệu dưới đây được trích nguyên trạng từ các bài báo gốc để **tham chiếu thư mục** (khác tập chia câu hỏi `1.142` vs `172` câu, khác bộ chỉ số/độ đo, khác phần cứng `RTX 6000` / GPU bài báo vs `NVIDIA L4`, hoặc dùng API thương mại đóng). **Tuyệt đối không lấy hiệu số trực tiếp giữa Bảng 4 và Bảng 1 cùng giao thức ở trên.** Nguồn đối chiếu lưu tại [báo cáo đối chứng ngày 02/12/2026](../external-vidoseek-test172-20261202/README.md).

### Bảng 4 — Số liệu công bố trong bài báo gốc (chỉ để tham chiếu ngữ cảnh)

| Phương pháp / Bài báo | Tập & phạm vi đánh giá gốc | `Recall@1` công bố | `Recall@3` công bố | `nDCG@10` công bố | Độ trễ / chi phí tính toán công bố | Lưu ý tách biệt phương pháp |
|---|---|---:|---:|---:|---|---|
| **`HEAVEN`** ([arXiv:2510.22215v2](https://arxiv.org/html/2510.22215v2#S6), commit `3eea5ca6`) | `ViDoSeek` toàn tập (`1.142` câu, bộ đánh giá bài báo) | `75,04%` | `91,33%` | — | `0,623 tỷ FLOPs/câu` (`-98,5%` FLOPs chấm điểm vs `ColQwen2.5`) | `98,5%` là mức giảm **FLOPs chấm điểm** trên `ViDoSeek` so với `ColQwen2.5`; còn bảng **độ trễ** trong bài báo đo trên **`ViMDoc`** (khác tập dữ liệu và phần cứng). Để đối chứng công bằng trên `TEST-172` & `NVIDIA L4`, dùng hàng `heaven-online` / `heaven-batch` ở Bảng 1. |
| **`ViDoRAG`** ([EMNLP 2025 Bảng 3](https://aclanthology.org/2025.emnlp-main.464.pdf#page=7)) | Baseline **`ColQwen2`** trong Bảng 3 bài báo gốc | `75,40%` | `89,70%` | — | — | Hàng `75,4%` / `89,7%` là baseline **`ColQwen2`**, **không phải** pipeline hybrid GMM đầy đủ của `ViDoRAG`. Việc chạy lại đầy đủ hybrid GMM `ViDoRAG` trên `TEST-172` là bước kế tiếp tách riêng khi còn ngân sách. |
| **`PREMIR`** ([EMNLP 2025 Bảng 1](https://aclanthology.org/2025.emnlp-main.1324.pdf#page=4)) | Phiên bản **closed-source** (embedding OpenAI + clustering GPT-4o) | `79,70%` | `91,80%` | — | Cần API ngoài (OpenAI) | Bản **closed-source** và bản **open-source** cho kết quả khác nhau; không có mã/token chạy lại đồng phần cứng, giữ làm tham chiếu thư mục. |
| **`SCOUT`** ([arXiv:2610.20367v1](https://arxiv.org/html/2610.20367v1) Bảng 15) | Truy xuất online trên phần cứng của bài báo (`RTX 6000`) | — | — | `0,8829` | `452,64 ms/câu` (`453 ms/câu` làm tròn) | `452,64 ms/câu` là truy xuất online trên phần cứng bài báo (**tách riêng** chi phí sinh câu hỏi/tóm tắt offline); chưa phát hành mã/index tái lập nên giữ làm tham chiếu. |

---

## 5. Xác thực kỹ thuật, niêm phong & đối chứng parity (`qrels_read = false` trước commit `7e59d32`)

Toàn bộ dây chuyền kỹ thuật từ chuẩn bị dữ liệu đến chấm nhãn được kiểm soát chặt chẽ qua các cổng kiểm chứng ghi nhận trong [benchmark-policy.json](evidence/benchmark-policy.json), [pilot-report.json](evidence/pilot-report.json), [heaven-index-report.json](evidence/heaven-index-report.json) và [pre-seal-parity.json](evidence/pre-seal-parity.json):

1. **Khóa 100% mã nguồn & 7 checkpoint Hugging Face (40 ký tự SHA-1, `HF_HUB_OFFLINE=1`):**
   - Upstream `HEAVEN`: `https://github.com/juyeonnn/HEAVEN` tại commit **`3eea5ca61f492d3fa18594d455ee10024932f851`** (`0` byte chỉnh sửa; `check_repo` pass ở `C1a`).
   - 7 repo HF khóa `refs/main` chính xác từng ký tự: `juliozhao/DocLayout-YOLO-DocStructBench` (`8c3299a30b8ff29a1503c4431b035b93220f7b11`), `MrLight/dse-qwen2-2b-mrl-v1` (`3fde4464ea72da2a863ed8fa51f0f1b8045f0426`), `Qwen/Qwen2.5-VL-3B-Instruct` (`66285546d2b821cf421d4f5eb2576359d3770cd3`), `vidore/colqwen2.5-v0.2` (`dcbe8d9cede518bce830488364ba0e40c873645b`), `vidore/colqwen2.5-base` (`92908120384b7a2110c5beda3ab29cbdb2c08e49`), `BAAI/bge-m3` (`5617a9f61b028005a4858fdac845db406aefb181`), `Qwen/Qwen3-Reranker-4B` (`22e683669bc0f0bd69640a1354a6d0aebcfeede5`, prompt SHA-256 `8011f489...`, `max_length=1024`).
   - Khắc phục triệt để hai lỗi tương thích hạ tầng trong wrapper worker không sửa repo: (i) dùng `colpali-engine==0.3.13` và khôi phục tiền tố `"Query: "` trên `ColQwen2.5` processor (`sample_cleaned_query_tokens = ["Query", ":", "What", "type", "of"]`), và (ii) `_prefer_mmap_torch_load` ánh xạ `mmap=True` khi nạp tệp `4,42 GB` nguyên khối `pytorch_model.bin` của `DSEEncoder` giúp tải nhanh trong giới hạn thời gian container.
2. **Cổng Pilot Check bắt buộc (`4/4` cổng ĐẠT trước khi chạy toàn kho):**
   - *Gate 1 (ánh xạ 5.385 trang):* `5.385/5.385` PNG khớp 1–1 `{document_id}_{page_number}.png`, `0` va chạm, `0` lỗi khứ hồi.
   - *Gate 2 (HEAVEN pilot `5` PDF / `85` trang + `10` câu):* shim `naive_concat` vượt qua fixture 2 trang `< 4` tiêu đề (`Case 1 / naive_concat`, `0` `NameError`), `HEAVEN online vs batch` đạt `max_abs_top20_score_diff = 5,96e-8 <= 1e-4` và `10/10` khớp `top-20`, probe `batch_size = 256` × `172` câu đạt đỉnh VRAM **`5,52 GB`** (pilot đỉnh `11,55 GB < 20 GB`).
   - *Gate 3 (`F9`/`static` pilot `10` câu trên `5.385` trang M2.8, `colqwen_bf16_bge_fp32`):* `bm25_max_abs_diff = 7,11e-15 <= 1e-12`, `dense_max_abs_diff = 2,98e-7 <= 1e-4`, `candidate_jaccard_min = 0,9819 >= 0,98`, `static_top20_overlap = 0,95`, `qpaf_top20_overlap = 1,00`, đỉnh VRAM `17,66 GB < 21 GB`.
   - *Gate 4 (dự toán ngân sách):* Sau khi Gate 1–3 đạt, tổng dự toán escrow `B1–B4 + C1a + C1b + C2` là `$7,59995`, vượt trần `$3,50` ban đầu nên dừng sạch xin phê duyệt; sau khi người dùng phê duyệt nâng trần lên `$8,00` (`a775bbf`), trạng thái chuyển `READY` (`$7,59995 <= $8,00`).
3. **Xác thực dựng chỉ mục & parity trước niêm phong (`qrels_read = false`):**
   - `B3` (`DSE`) và `B4` (`ColQwen2.5`) xuất bảng ánh xạ `embeddings_mapping.json` có **SHA-256 trùng khớp từng byte**: `02f8b61f6c44a956cfa1b22fbf79880b19cbed9864a6c96bb69c8b3c563b05c8` (`embeddings_mapping_match = true`).
   - `HEAVEN online vs batch`: khớp tuyệt đối **`172/172` câu ở `top-1`, `top-3`, `top-10` và `top-20`** (`top20_mismatches = 0`), sai số điểm tối đa chỉ **`9,69e-8`** (`<= 1e-4`), cho chất lượng sau mở nhãn trùng nhau tới `0,0000` (`0/172/0`).
   - `static replay λ=0,8 vs static live`: **`0,0` sai lệch điểm** (`<= 1e-12`) và **`0` sai lệch thứ hạng** (`172/172`).
   - Cân bằng `AB/BA`: đúng **`86/86`** ở cả `86` khối 2 câu (`partial_tail_count = 0`).
   - Đối chiếu chẩn đoán với lịch sử (`test_predictions.csv.gz` trên A10G `torch 2.11.0`): khớp **`170/172`** top-1 ở cả `f9-live` và `static-qwen4b-live` (chỉ lệch nhỏ do phần cứng/precision `bf16` L4 `torch 2.7.1`, dùng bản đo mới trên L4 làm nguồn chính thức).
   - Chuỗi niêm phong `external_test172.py seal` (commit `7e59d32`, toàn bộ `sealed_at_utc` tại `2026-12-11T03:08:36–37Z`) hoàn tất trước thời điểm mở nhãn `qrels` một lần duy nhất (`opened_utc = 2026-12-11T03:15:24Z`, commit `de7e229`).

---

## 6. Hồ sơ chi phí 3 lớp tách biệt trên `NVIDIA L4` (`$0,000206/giây`)

Tuân thủ nguyên tắc minh bạch tài chính, chi phí GPU trong [budget-ledger.json](evidence/budget-ledger.json) và [heaven-index-report.json](evidence/heaven-index-report.json) được tách bạch làm 3 lớp không trộn lẫn:

### Lớp 1 — Tổng sổ cái thí nghiệm thực chi trên `NVIDIA L4`: **`$4,42265` (`$4,4227`) / `$8,00` USD**

*(Tổng `29` job: `23` job `completed` + `6` job `timeout_or_cancelled` ở vòng debug pilot; trần ban đầu `$3,50`, được người dùng phê duyệt nâng lên `$8,00` tại `a775bbf`; `active_reserved_usd = $0,0000`, dư `$3,57735`.)*

| Giai đoạn (`phase`) | Số job & trạng thái | L4-giây đối soát | Chi phí (`5` chữ số thập phân) | Chi phí (`4` chữ số thập phân) | Ghi chú xác minh |
|---|---|---:|---:|---:|---|
| **Pilot (`pilot`)** | `8` job (`6` lỗi/timeout + `2` đạt) | `6.739,95` | **`$1,38843`** | **`$1,3884`** | Gồm 5 lỗi debug HEAVEN (`InvalidError`, `LocalEntryNotFoundError`, `1200s`/`600s` timeout trước NVMe/mmap, `q_col`), 1 lỗi thiếu `raw_scores.parquet` trên `/m28`, và 2 pilot đạt (`ap-SGtylqDSd1ldVzvnjgLRXo`, `ap-5oyqcJRkUi0rhMdMOVuisH`) |
| **Dựng chỉ mục offline `HEAVEN` (`B1–B4`)** | `18` job (`18` đạt, `0` lỗi) | `13.662,69` | **`$2,81451`** | **`$2,8145`** | Khớp `total_offline_index_usd` trong `heaven-index-report.json` (`<= 1e-12`) |
| **Đo benchmark Phase-C (`C1a`, `C1b`, `C2`)** | `3` job (`3` đạt, `0` lỗi) | `1.066,56` | **`$0,21971`** | **`$0,2197`** | `C1a`: `84,12 s` (`$0,01733`); `C1b`: `92,54 s` (`$0,01906`); `C2`: `889,90 s` (`$0,18332`) |
| **Tổng sổ cái toàn thí nghiệm** | **`29` job (`23` đạt + `6` timeout/lỗi)** | **`21.469,19`** | **`$4,42265`** | **`$4,4227`** | Còn lại `$3,57735` dưới trần `$8,00` |

### Lớp 2 — Chi phí dựng chỉ mục 1 lần offline trên kho `5.385` trang (`HEAVEN` đo trên L4 vs `M2.6/M2.8` dựng sẵn)

| Bước dựng chỉ mục `HEAVEN` (`5.385` trang) | Modal App / nhật ký | Số job | `L4-giây` | Chi phí (`$0,000206/s`) | Ghi chú kỹ thuật |
|---|---|---:|---:|---:|---|
| `B1`: `DocLayout-YOLO` (`DLA`) | [`ap-hlLxGcfs1NhN0ELGfdRMdS`](https://modal.com/apps/tlcn-group1/main/ap-hlLxGcfs1NhN0ELGfdRMdS) · [log](evidence/index-b1-dla.log) | `2` shard + `1` merge | `1.097,19` | `$0,22602` (`$0,2260`) | `5.385/5.385` trang, `error_cnt = 0` |
| `B2`: `Assemble` (`rf=15`) + `VS-Page DSE` | [`ap-fnwf01XmORDgFG3RXp39bd`](https://modal.com/apps/tlcn-group1/main/ap-fnwf01XmORDgFG3RXp39bd) · [log](evidence/index-b2-assemble.log) | `1` job | `1.386,43` | `$0,28560` (`$0,2856`) | `410` chunk `vs-page`, `5.385/5.385` trang phủ |
| `B3`: `DSE` (`dse-qwen2-2b-mrl-v1`) | [`ap-lU35A9EIwWNLqkzAMjo3wW`](https://modal.com/apps/tlcn-group1/main/ap-lU35A9EIwWNLqkzAMjo3wW) · [log](evidence/index-b3-dse.log) | `8` shard + `1` merge | `8.201,54` | `$1,68952` (`$1,6895`) | `[5385, 1536]`, mapping SHA `02f8b61f...` |
| `B4`: `ColQwen2.5` (`colqwen2.5-v0.2`) | [`ap-3duJkzdml0hBoLDSIV48r9`](https://modal.com/apps/tlcn-group1/main/ap-3duJkzdml0hBoLDSIV48r9) · [log](evidence/index-b4-colqwen.log) | `4` shard + `1` merge | `2.977,53` | `$0,61337` (`$0,6134`) | `[5385, 779, 128]`, mapping SHA khớp B3 |
| **Tổng dựng chỉ mục 1 lần `HEAVEN`** | — | **`18` job** | **`13.662,69`** | **`$2,81451`** (`$2,8145`) | Lưu bền vững trên `/jev/external-heaven-test172-20261210/` |
| *Tham khảo `M2.6/M2.8` (`F9`/`static`)* | Volume `qpaf-m26-full-ocr` + `qpaf-m28-score-cache` | Dựng sẵn trước đây | Không tính lại | — | Gồm `5.385` OCR (`resolved_pages.json`), `BGE-M3` `.npy` và `ColQwen2.5` `.pt` dùng ở chế độ chỉ đọc |

### Lớp 3 — Chi phí suy luận online ấm quy đổi trên `1.000` câu (`NVIDIA L4`, tách khỏi thời gian nạp/dựng index)

- **`HEAVEN (online)`:** `185,79` GPU-giây / `1.000` câu = **`$0,0383` USD / `1.000` câu** (thời gian nạp index & model offline tách riêng: `23,96 s`, warmup `3,58 s` trong [heaven-online-timing.json](evidence/heaven-online-timing.json)).
- **`static + Qwen4B (live)`:** `2.205,02` GPU-giây / `1.000` câu = **`$0,4542` USD / `1.000` câu** (gấp `11,87×` `HEAVEN`).
- **`F9 (live)`:** `2.319,86` GPU-giây / `1.000` câu = **`$0,4779` USD / `1.000` câu** (gấp `12,49×` `HEAVEN`; nạp index & model offline chung container C2: `75,33 s`, warmup `19,03 s` trong [f9-static-online-timing.json](evidence/f9-static-online-timing.json)).

---

## 7. Kết luận bảo vệ luận văn (trung thực hai vế chất lượng – độ trễ)

1. **Vế chất lượng:** Khi đặt cùng vạch xuất phát trên toàn kho `5.385` trang của `ViDoSeek TEST-172` (post-hoc) và chấm chung bằng `scripts/external_test172.py`, hệ thống **`F9` (`QPAF + Qwen4B`, `0,8928` nDCG@10, `80,81%` Recall@1)** và **`static + Qwen4B` (`0,8926` nDCG@10, `79,65%` Recall@1)** vượt **`HEAVEN` (`0,8223` nDCG@10, `66,86%` Recall@1)** một cách rõ rệt và có ý nghĩa thống kê (`+0,0705` / `+0,0703` nDCG@10; `+13,95` / `+12,79 đpt` Recall@1). Phân rã 8 tầng ứng viên chứng minh `HEAVEN` không hề thiếu độ phủ ở `top-20` (`97,09%` vs `97,67%` `Recall@20`), nên lợi thế đến trực tiếp từ sức mạnh cross-encoding của **`Qwen/Qwen3-Reranker-4B` trên 20 văn bản OCR**, chứ không đến từ việc gate `QPAF` thắng `static` (ở cùng $\lambda = 0,8$, hai nhánh cho `ΔnDCG@10 = -0,0001` và `ΔR@1 = 0,00 đpt`).
2. **Vế độ trễ & chi phí:** Bước `Qwen3-Reranker-4B` chiếm ~`94%` thời gian online và khiến `F9` / `static + Qwen4B` **chậm hơn `12,49×` / `11,87×`** so với `HEAVEN` (`2.319,86 ms` / `2.205,02 ms` vs `185,79 ms/câu`, tương ứng `$0,4779` / `$0,4542` vs `$0,0383` mỗi `1.000` câu trên `NVIDIA L4`).
3. **Thông điệp tổng hợp cho toàn luận văn:** Kết hợp kết quả từ [Giai đoạn 1](../qpaf-controlled-ablation-20261209/README.md), [Mục 3](../qpaf-qarf-multiseed-20261209/README.md), [Mục 4](../qpaf-router-live-20261210/README.md) và Mục 5, hệ thống `QPAF + Qwen4B` đạt đỉnh chất lượng nhờ phối hợp đa kênh + reranker `4B` trên độ phủ `100%` tập ứng viên M2.8, nhưng đánh đổi trực tiếp bằng độ trễ ~`2,2–2,3 giây/câu` — qua đó xác định rõ bài toán trọng tâm cho hướng phát triển tiếp theo: **chưng cất/tối ưu bộ định tuyến đa đặc trưng thích ứng miền để chỉ gọi `Qwen4B` ở những truy vấn thực sự cần, giữ độ trễ tiệm cận nhánh embedding thuần như `HEAVEN` mà không đánh mất lợi thế top-1**.

---

## 8. Kiểm chứng độc lập 8 hạng mục & Hướng dẫn tái lập

Toàn bộ kết quả trên git có thể được kiểm chứng độc lập trên **fresh clone không cần `.cache/` hay `.venv/`** bằng [verify_bundle.py](evidence/verify_bundle.py) với 8 hạng mục:
1. Chạy lại toàn bộ **`117` unit test** qua 5 suite (`40` `heaven` + `23` `router` + `20` `multiseed` + `22` `phase1_ablation` + `12` `baseline_external`) với cờ **`-W error`**.
2. Kiểm tra chuỗi niêm phong (`pre-seal-parity.json`, 6 `*-seal.json`, `sealed_at_utc < opened_utc`, cân bằng `AB/BA 86/86`, `HEAVEN online vs batch <= 1e-4`, `static replay <= 1e-12`, 4 sidecar SHA-256; tùy chọn `--require-local-cache` kiểm đĩa `.cache/`).
3. Kiểm tra 20 tệp JSON không chứa `NaN`/`Inf`, đúng 7 SHA HF + commit `3eea5ca6`, `embeddings_mapping_match = true`, `post_hoc = true`, `qrels_read = false` ở toàn bộ 7 tệp tiền mở nhãn, và `0` rò rỉ đường dẫn người dùng.
4. Tái tính độc lập `100%` điểm 6 hệ thống, `10.000`-draw bootstrap `CI95` chất lượng & độ trễ (`<= 1e-12`), độ trễ `mean`/`p50`/`p95`/`USD/1000q`, khớp `*-score.json` (`<= 1e-12`), và cưỡng chế `live_latency_ms = null` / `timing = null` trên cả 3 hàng không live **chỉ từ `bootstrap_inputs`**.
5. Đối soát toàn bộ `29` bản ghi trong [budget-ledger.json](evidence/budget-ledger.json) (`<= $8,00`, `active_reserved_usd = 0,0`, tổng B1–B4 khớp `heaven-index-report.json`).
6. Kiểm tra vệ sinh git (không track `.parquet`, `qrels`, `*.pt`, `*-rankings.jsonl`, `*-sidecar.jsonl`; với `--check-branch-base` kiểm `6465397..HEAD` chỉ chạm `docs/reports/tasks/heaven-vidoseek-test172-20261210/`).
7. Kiểm tra mọi liên kết tương đối, Modal App ID thực tế từ `.log`, và **độ khớp `ROUND_HALF_UP`** của toàn bộ bảng số liệu trong `README.md`.
8. Xác minh [hashes.json](evidence/hashes.json) (`--check-hashes` không ghi đè [verification.json](evidence/verification.json)).

```powershell
$repoRoot = (git rev-parse --show-toplevel).Trim()
$task = "$repoRoot/docs/reports/tasks/heaven-vidoseek-test172-20261210"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

# Chạy trên fresh clone sạch (không cần .cache/ hay .venv/):
python -W error -m unittest "$task/evidence/test_heaven_benchmark.py" -v
python "$task/evidence/verify_bundle.py" --check-hashes

# Hoặc chạy đầy đủ tại worktree có sẵn .cache/ và lịch sử nhánh 6465397..HEAD:
python "$task/evidence/verify_bundle.py" --check-hashes --require-local-cache --check-branch-base
```

Chi tiết lệnh tái lập từng bước tham số hóa bằng `<CACHE_DIR>` được ghi đầy đủ trong [quy trình thực thi](evidence/workflow.md).

---

## 9. Hồ sơ bằng chứng

- **Đặc tả, kế hoạch & quy trình:** [Đặc tả](superpowers/spec.md) · [Kế hoạch](superpowers/plan.md) · [Quy trình thực thi](evidence/workflow.md) · [Báo cáo Giai đoạn 1](../qpaf-controlled-ablation-20261209/README.md) · [Báo cáo Mục 3](../qpaf-qarf-multiseed-20261209/README.md) · [Báo cáo Mục 4](../qpaf-router-live-20261210/README.md) · [Đối chứng 02/12](../external-vidoseek-test172-20261202/README.md)
- **Mã nguồn thực thi & kiểm thử:** [heaven_common.py](evidence/heaven_common.py) · [heaven_eval.py](evidence/heaven_eval.py) · [modal_heaven_worker.py](evidence/modal_heaven_worker.py) · [modal_f9_online_worker.py](evidence/modal_f9_online_worker.py) · [test_heaven_benchmark.py](evidence/test_heaven_benchmark.py) · [verify_bundle.py](evidence/verify_bundle.py) · [scripts/external_test172.py](../../../../scripts/external_test172.py) · [scripts/run_external_vidoseek.py](../../../../scripts/run_external_vidoseek.py)
- **Kiểm toán, chính sách, niêm phong & kết quả:** [benchmark-policy.json](evidence/benchmark-policy.json) · [pilot-report.json](evidence/pilot-report.json) · [heaven-index-report.json](evidence/heaven-index-report.json) · [heaven-online-timing.json](evidence/heaven-online-timing.json) · [f9-static-online-timing.json](evidence/f9-static-online-timing.json) · [budget-ledger.json](evidence/budget-ledger.json) · [pre-seal-parity.json](evidence/pre-seal-parity.json) · [test172-comparison-results.json](evidence/test172-comparison-results.json) · [verification.json](evidence/verification.json) · [hashes.json](evidence/hashes.json)
- **Biên nhận seal/score & nhật ký TDD/GPU:** [heaven-online-seal.json](evidence/heaven-online-seal.json) · [heaven-online-score.json](evidence/heaven-online-score.json) · [f9-live-seal.json](evidence/f9-live-seal.json) · [f9-live-score.json](evidence/f9-live-score.json) · [static-qwen4b-live-seal.json](evidence/static-qwen4b-live-seal.json) · [static-qwen4b-live-score.json](evidence/static-qwen4b-live-score.json) · [heaven-batch-seal.json](evidence/heaven-batch-seal.json) · [heaven-batch-score.json](evidence/heaven-batch-score.json) · [f9-replay-lam08-seal.json](evidence/f9-replay-lam08-seal.json) · [f9-replay-lam08-score.json](evidence/f9-replay-lam08-score.json) · [static-qwen4b-replay-lam08-seal.json](evidence/static-qwen4b-replay-lam08-seal.json) · [static-qwen4b-replay-lam08-score.json](evidence/static-qwen4b-replay-lam08-score.json) · [t1-red.txt](evidence/t1-red.txt) · [t1-green.txt](evidence/t1-green.txt) · [t3-red.txt](evidence/t3-red.txt) · [t3-green.txt](evidence/t3-green.txt) · [test-suite-green.txt](evidence/test-suite-green.txt) · [pilot-heaven.log](evidence/pilot-heaven.log) · [pilot-f9.log](evidence/pilot-f9.log) · [index-b1-dla.log](evidence/index-b1-dla.log) · [index-b2-assemble.log](evidence/index-b2-assemble.log) · [index-b3-dse.log](evidence/index-b3-dse.log) · [index-b4-colqwen.log](evidence/index-b4-colqwen.log) · [run-c1a-heaven-batch.log](evidence/run-c1a-heaven-batch.log) · [run-c1b-heaven-online.log](evidence/run-c1b-heaven-online.log) · [run-c2-f9-static-online.log](evidence/run-c2-f9-static-online.log)
