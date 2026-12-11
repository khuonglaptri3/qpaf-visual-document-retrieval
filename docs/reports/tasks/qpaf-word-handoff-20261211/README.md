# Bàn giao kết quả phản biện QPAF để cập nhật báo cáo Word

**Tài liệu đích** `Group01_QPAF_Report_POAI.docx` · **Nhánh bàn giao** `research/qpaf-defense-evidence-20261211`

Kết quả mạnh nhất của đồ án là bước rerank nâng chất lượng thứ hạng. Khi giữ cùng danh sách ứng viên và cùng Qwen4B, static đáp ứng dung sai chất lượng so với QPAF-SA. QPAF-SA tăng Recall@20 trong phép thử ViDoRe V3, còn lợi thế trước static ở tầng 1 và khả năng tiết kiệm trong dung sai sau khi đổi miền vẫn chưa được xác nhận. Đối chứng mới với HEAVEN cho phép nêu cụ thể mức tăng chất lượng và mức tăng độ trễ trên cùng TEST-172. [Hồ sơ tổng hợp và dữ liệu nguồn](../qpaf-defense-evidence-20261211/README.md)

## 1. Thắng QARF v1 chứng minh được bao nhiêu?

Trong phép thử G3, QPAF v1 đạt **0,8188 nDCG@10**, so với **0,7426** của QARF v1 và **0,8255** của trained static. Hiệu QPAF v1 − static là **−0,0067**, CI95 **[−0,0190, +0,0053]**. Phép thử hỗ trợ lợi thế trước QARF v1 trong công thức gốc. [Quyết định G3](../../../../evidence/revisions/m5.9-001/README.md)

Mục 3 so sánh hai công thức trên cùng dữ liệu và ứng viên, dùng chung lưới và ngân sách tinh chỉnh trong từng cặp QARF/QPAF. Trained static được fit trên cùng dữ liệu train. Tập xác nhận gồm **584 câu tiếng Anh, 68 PDF**. Reranker được tắt, các kết quả dưới đây là hiệu nDCG@10 trung bình qua ba seed, với CI95 ghép cặp theo cụm tài liệu. [Đối chứng đa seed](../qpaf-qarf-multiseed-20261209/README.md)

| Phép so trên tập xác nhận gộp | Tuned | Shared-recipe |
| --- | ---: | ---: |
| QPAF v1 − QARF v1 | −0,0175 [−0,0345, −0,0007] | +0,0157 [−0,0022, +0,0338] |
| QPAF-SA − QARF-SA | −0,0245 [−0,0295, −0,0192] | −0,0181 [−0,0233, −0,0127] |
| QPAF-SA − trained static | −0,0120 [−0,0156, −0,0087] | −0,0076 [−0,0110, −0,0045] |

QPAF v1 có lợi thế trên V2-pooled và hiệu số đảo chiều trên Finance EN. Đây là **khác biệt theo tập**. Finance chiếm 52,91% số câu gộp và chỉ có một cụm liên thông. Economics cũng có một cụm. CI gộp có điều kiện trên hai cụm đã quan sát đó. QARF v1 chọn epoch 1 trong **18/18 lượt lưới** trên `val_clean`. Các kết quả này giới hạn kết luận về điều kiện theo từng trang ở phạm vi mỗi công thức và tập đánh giá. [Kết quả từng tập, chẩn đoán chọn epoch và quy tắc bootstrap](../qpaf-qarf-multiseed-20261209/README.md)

## 2. Nếu giữ Qwen và thay QPAF bằng static, mất bao nhiêu?

Trên TEST-172 lịch sử, Recall@1 là **65,12%** với static, **80,23%** với F7 và **81,98%** với F9. Hiệu F9 − F7 là **+1,74 điểm phần trăm**, CI95 **[−1,16, +4,65]**. F7 và F9 dùng shortlist và hệ số trộn riêng trong lượt này. [Kết quả F7/F9 lịch sử](../../../feature_lab/F9_heldout_vidoseek.md) · [Bản tổng hợp](../qpaf-defense-evidence-20261211/README.md)

Giai đoạn 1 dùng **965 câu ViDoRe V3**, giữ chung top-20 do static chọn, cùng Qwen4B và cùng λ = 0,8. Riêng việc thêm Qwen4B vào static tăng **0,0815 nDCG@10** và **10,67 điểm phần trăm Hit@1**. Khi giữ Qwen4B và thay QPAF-SA bằng static, hiệu **static − QPAF-SA** là **−0,001470 nDCG@10** (CI95 **[−0,003536, −0,000091]**) và **−0,31 điểm phần trăm Hit@1** (CI95 **[−0,84, +0,24]**). Cả hai cận dưới vượt biên chấp nhận lần lượt là **−0,005** và **−1,0 điểm phần trăm**. Mức chênh nhỏ về thực hành vẫn có CI nDCG@10 nằm hoàn toàn dưới 0 theo chiều hiệu đã nêu. [Bảng A](../qpaf-controlled-ablation-20261209/README.md)

Khi chỉ đổi nguồn shortlist sang QPAF-SA và giữ cách chấm cuối, **Recall@20 tăng từ 68,11% lên 69,37%**, tức **+1,26 điểm phần trăm** (CI95 **[+0,28, +1,83]**). Hiệu nDCG@10 theo chiều QPAF-SA − static tăng **+0,004262** theo ước lượng điểm, CI95 **[−0,000280, +0,006943]**. Khi hai pipeline tự chọn shortlist, hiệu static − QPAF-SA là **−0,004163 nDCG@10** (CI95 **[−0,006899, +0,000714]**). Cận dưới qua biên −0,005 nên kết luận giữ chất lượng ở cùng shortlist chưa mở rộng được sang cấu hình tự chọn shortlist. [Bảng B và C](../qpaf-controlled-ablation-20261209/README.md)

## 3. Có giữ được mức tiết kiệm 17,6% khi đổi tiêu chí hoặc miền?

**17,6% là kết quả replay hậu nghiệm.** Sau khi rà 173 ngân sách trên TEST-172, QPAF cần 112 lượt so với 136 của static để đạt cùng 80,23% Recall@1, với nDCG@10 giảm 0,0042. Khi áp thêm dung sai nDCG@10, chênh lệch còn 6 lượt. Khi yêu cầu đạt mức nDCG@10 của static tại 136 lượt, chênh lệch còn 0. Lượt Computer Science độc lập ghi nhận QPAF v1 gọi **102 so với 98** lượt và chậm hơn trung bình khoảng **101 ms/câu**. [Replay và lượt đo Computer Science](../qpaf-defense-evidence-20261211/README.md#3-router-có-tiết-kiệm-lượt-gọi-trong-dung-sai-chất-lượng-khi-đổi-miền)

**Margin là khoảng cách điểm giữa hạng 1 và hạng 2.** Đây là tín hiệu xếp thứ tự ưu tiên gọi Qwen. Trên 965 câu development ViDoRe V3, Qwen tăng, giữ nguyên và giảm nDCG@10 lần lượt trên **473/315/177** câu với static và **488/296/181** câu với QPAF-SA. Vì có những câu giảm, đánh giá router cần đối chiếu với chọn ngẫu nhiên ở cùng ngân sách. [Phân tích offline](../qpaf-router-live-20261210/README.md)

**Xác nhận với ngưỡng khóa trước.** Ngưỡng được chọn trên ViDoRe V3 EN→EN rồi đo trên **610 câu tiếng Anh truy xuất tài liệu tiếng Pháp**, gồm Physics và Energy, tổng cộng **45 cụm**. Dung sai được khóa ở **0,005 nDCG@10** và **1,0 điểm phần trăm Hit@1**. [Kết quả kiểm chứng live](../qpaf-router-live-20261210/README.md)

| Điều kiện | Kết quả trên Physics và Energy |
| --- | --- |
| Cùng ngân sách 531 lượt Qwen, replay cân bằng từng miền | QPAF-SA − static là **+0,0150 nDCG@10** [+0,0081, +0,0232] và **+1,97 điểm phần trăm Hit@1** [+0,66, +3,03]. QPAF-SA cũng hơn chọn ngẫu nhiên cùng quota **+0,0070 nDCG@10** [+0,0009, +0,0113]. |
| Cùng ngân sách thấp 181 lượt, replay | QPAF-SA − static là **+0,0008 nDCG@10** [−0,0093, +0,0087] và **−1,48 điểm phần trăm Hit@1** [−2,91, −0,31]. |
| Hai ngưỡng live đã khóa theo dung sai | QPAF-SA gọi **531/610**, static gọi **541/610**, hiệu **−1,64 điểm phần trăm** [−2,96, −0,72]. So với Qwen 100% của chính mình, nDCG@10 giảm **−0,0073** với QPAF-SA [−0,0143, −0,0032] và **−0,0087** với static [−0,0186, −0,0034]. Cả hai trượt tiêu chí giữ chất lượng. |
| Độ trễ warm toàn yêu cầu, QPAF-SA − static | **−19,82 ms/câu** [−61,82, +18,82]. Kết quả chưa xác nhận giảm độ trễ. |

## 4. Phạm vi kết luận và so sánh với phương pháp đã công bố

**BGE và Qwen trên TEST-172.** Cả hai đưa trang đúng vào top-3 trên **159/172** câu. Trong đó **155** câu cả hai làm đúng, **4** câu chỉ BGE làm đúng, **4** câu chỉ Qwen làm đúng. Qwen thêm ròng **16** câu đúng ở hạng 1. Thời gian warm trung bình khoảng **154 ms/câu** với BGE và **2.135 ms/câu** với Qwen, đo riêng bước rerank. Lợi ích về thời gian người dùng tìm được bằng chứng cần một phép đo riêng. [Bảng ghép cặp và biên nhận độ trễ](../qpaf-defense-evidence-20261211/README.md#4-phạm-vi-kết-luận-đến-đâu)

**Dữ liệu độc lập.** Split ViDoSeek ban đầu có **205 tài liệu** xuất hiện ở nhiều split. Các kết quả TEST-172 được báo cáo theo cohort hậu nghiệm này. Bằng chứng về tài liệu chưa thấy đến từ các phép thử riêng, gồm ViDoSeek `test_clean` **228 câu, 58 PDF**, tách theo tài liệu và họ câu hỏi, cùng các tập ViDoRe xác nhận cho Giai đoạn 1, Mục 3 và Mục 4. Kết luận của từng phép đo gắn với cấu hình, miền và tập đánh giá tương ứng. [Thiết kế split sạch](../qpaf-controlled-ablation-20261209/README.md) · [Xác nhận ViDoRe đa seed](../qpaf-qarf-multiseed-20261209/README.md)

**Đối chứng HEAVEN cùng giao thức.** Ba hệ thống bắt đầu từ cùng **5.385 trang** và được chấm trên cùng **172 câu** (131 cụm) của TEST-172. Mỗi hệ thống tự truy xuất ứng viên. Thời gian dưới đây là truy xuất online warm từ câu hỏi thô đến thứ hạng trên NVIDIA L4. [Báo cáo Mục 5](https://github.com/khuonglaptri3/qpaf-visual-document-retrieval/blob/008e0ddd207df701c34b493156b2abb0d3ad46f4/docs/reports/tasks/heaven-vidoseek-test172-20261210/README.md)

| System | nDCG@10 | Recall@1 | Recall@3 | Recall@20 | Mean warm latency (ms/query) |
| --- | ---: | ---: | ---: | ---: | ---: |
| HEAVEN online | 0.8223 | 66.86% | 87.21% | 97.09% | 185.79 |
| Static + Qwen4B (F7, λ = 0.8) | 0.8926 | 79.65% | 93.60% | 97.67% | 2,205.02 |
| QPAF + Qwen4B (F9, λ = 0.9) | 0.8928 | 80.81% | 92.44% | 97.67% | 2,319.86 |

F9 − HEAVEN là **+0,0705 nDCG@10** (CI95 **[+0,0289, +0,1140]**) và **+13,95 điểm phần trăm Recall@1** (CI95 **[+6,41, +21,74]**), với độ trễ gấp **12,49×**. F7 − HEAVEN là **+0,0703 nDCG@10** và **+12,79 điểm phần trăm Recall@1**, với độ trễ gấp **11,87×**. Đối chứng trực tiếp live F9 − F7 là **+0,0002 nDCG@10** (CI95 **[−0,0091, +0,0101]**), trong khi F9 chậm hơn **114,84 ms** (CI95 **[+56,92, +174,80]**). Khi dùng cùng λ = 0,8 trong replay, F9 − F7 là **−0,0001 nDCG@10** và **0,00 điểm phần trăm Recall@1**. Kết quả so với HEAVEN đo toàn hệ thống. Mỗi hệ thống tự chọn ứng viên nên độ phủ top-20 gần nhau vẫn để ngỏ phần đóng góp riêng của Qwen trong chênh lệch này. [Chênh lệch ghép cặp và phạm vi đo](https://github.com/khuonglaptri3/qpaf-visual-document-retrieval/blob/008e0ddd207df701c34b493156b2abb0d3ad46f4/docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/test172-comparison-results.json)

## 5. Vị trí sửa trong Word

| Vị trí trong Word | Nội dung đưa vào |
| --- | --- |
| §4.1 và §4.10 | Phân biệt split ban đầu, TEST-172 hậu nghiệm, `test_clean` và ba lượt ViDoRe. Ghi cách tách tài liệu và họ câu hỏi trong `test_clean`. |
| §4.3–4.4 và §5.1, RQ1–RQ2 | Giữ số G3. Thêm bảng đa seed ở Mục 1, chiều của hiệu và giới hạn CI gộp. Viết “selected epoch 1 in all 18 grid runs” nếu đề cập chẩn đoán tối ưu của QARF v1. |
| §4.5 và §5.1, RQ3 | Thêm hai phép đo cùng shortlist và đổi shortlist ở Mục 2. Gắn nhãn rõ `81.98%` là F9 lịch sử. |
| §4.7, §4.8 và §5.1–5.2, RQ4–RQ5 | Thêm số ghép cặp BGE/Qwen. Đặt replay 17,6%, replay cùng quota và đo live ngưỡng khóa trong các câu riêng. Ghi đơn vị và phạm vi tính giờ mỗi phép. |
| §4.12, Bảng 4.17 và đoạn cuối §5.1 | Giữ Bảng 4.17 làm bảng tham chiếu khác giao thức. Cập nhật ô trạng thái HEAVEN và thêm bảng đối chứng live riêng ngay sau Bảng 4.17. |
| §5.3, đoạn mở đầu bằng “The first priority…” | Chuyển HEAVEN sang phần đã hoàn tất trên TEST-172. Giữ đánh giá cùng giao thức với **ViDoRAG hybrid** và benchmark độc lập cho so sánh với phương pháp công bố trong hướng tiếp theo. |

Trong Bảng 4.17, hàng **ColQwen2 in ViDoRAG** vẫn là mô hình truy xuất nền của bài. Hàng **PREMIR** là bản closed. **HEAVEN FLOPs** và **SCOUT RTX 6000 latency** giữ nguyên phạm vi công bố của từng bài. Điểm **81.98%** ở hàng F9 lịch sử và **80.81%** ở bảng live thuộc hai cấu hình đo khác nhau. Dùng tên bảng và tham chiếu chéo trong Word để người đọc tra được giao thức tương ứng.

## 6. Đoạn tiếng Anh đề xuất để chèn

### §4.12 — sau Bảng 4.17, thay đoạn mô tả HEAVEN còn chờ rerun

> We evaluated HEAVEN, static fusion with Qwen4B, and F9 on the same 172 ViDoSeek TEST-172 queries and 5,385-page corpus. The three systems retrieved their own candidates and were scored with the same page-level evaluator. Relative to HEAVEN, F9 gained 0.0705 nDCG@10 (paired 95% CI [0.0289, 0.1140]) and 13.95 percentage points in Recall@1, with 12.49 times the mean warm retrieval latency on NVIDIA L4. Static fusion with Qwen4B gained 0.0703 nDCG@10 at 11.87 times the mean warm latency. At the common mixing coefficient of 0.8, the replay difference between F9 and static fusion with Qwen4B was −0.0001 nDCG@10 and 0.00 percentage points in Recall@1. These are whole-system comparisons on a post-hoc cohort. The published ViDoRAG ColQwen2, PREMIR, and SCOUT rows remain reference values under their original protocols.

### §5.1 — bổ sung RQ1–RQ3

> In the original matched ViDoSeek recipe, QPAF v1 improved mean nDCG@10 from 0.7426 to 0.8188 relative to QARF v1, while trained static fusion reached 0.8255. The follow-up evaluation used a matched tuning budget, three seeds, and 584 confirmation queries from 68 previously unseen PDFs. Pooled results failed to confirm a page-conditioning advantage under either recipe. With reranking disabled, tuned QPAF-SA scored 0.0120 nDCG@10 below trained static fusion (paired 95% CI [−0.0156, −0.0087]).
>
> On 965 ViDoRe V3 queries, adding Qwen4B to static fusion increased nDCG@10 by 0.0815 and Hit@1 by 10.67 percentage points. With the same shortlist, reranker, and mixing coefficient, replacing QPAF-SA with static fusion changed nDCG@10 by −0.001470 (paired 95% CI [−0.003536, −0.000091]) and Hit@1 by −0.31 percentage points. Both lower confidence bounds were within the prespecified tolerances. QPAF-SA improved Recall@20 when used to select the shortlist. When each pipeline selected its own shortlist, the confidence bound for nDCG@10 crossed the quality margin.

### §5.1 — sau đoạn “The matched-routing follow-up to RQ5…”

> The 17.6% reduction in Qwen calls was observed in a post-hoc replay at matched Recall@1. For a prospective transfer test, we froze the margin thresholds on ViDoRe V3 development data and evaluated them on 610 English queries over French documents. QPAF-SA used 531 Qwen calls and static fusion used 541. Both routers failed to meet the prespecified quality tolerances against their respective all-query Qwen references. The paired difference in warm end-to-end latency was −19.82 ms per query (95% CI [−61.82, 18.82]). In a separate replay with the same 531 calls, QPAF-SA gained 0.0150 nDCG@10 and 1.97 percentage points in Hit@1 over static fusion. At a lower quota of 181 calls, its Hit@1 was 1.48 percentage points lower.

### §5.2 — cập nhật đoạn “In a document search interface…”

> On TEST-172, BGE and Qwen4B each retrieved a relevant page within the top three for 159 of 172 queries, with 155 successes shared. Qwen4B yielded 16 additional first-place hits and took about 2,135 ms per query to rerank, compared with about 154 ms for BGE. These measurements describe retrieval quality and reranking time on this cohort. User time to locate evidence requires separate evaluation.

### §5.3 — cập nhật việc đã hoàn tất và việc còn lại

> The HEAVEN comparison is complete on the shared post-hoc TEST-172 cohort. An independent, protocol-matched external comparison and a matched run of the ViDoRAG hybrid retriever remain open. Future work can recalibrate the router on target-domain development data, freeze the thresholds before evaluation, and measure both quality and whole-request latency on documents held out from selection.

## Kiểm tra trước khi gửi lại Word

- [ ] Bảng 4.17, bảng live mới và phần kết luận dùng đúng số của từng giao thức. Tất cả chỗ ghi HEAVEN “pending” đã được cập nhật và ViDoRAG hybrid vẫn ở trạng thái tương ứng.
- [ ] Mỗi hiệu số ghi rõ chiều so sánh. Recall@1 và Hit@1 lấy đúng tên theo phép đo. Các chênh lệch tỷ lệ ghi bằng `percentage points`.
- [ ] `17.6%` gắn với replay hậu nghiệm. Các đoạn về tốc độ ghi rõ rerank hay toàn yêu cầu, warm hay replay, và phần cứng nếu có.
- [ ] Cập nhật mục lục, danh mục bảng và tham chiếu chéo sau khi chèn bảng mới.

[Đặc tả](superpowers/spec.md) · [Kế hoạch](superpowers/plan.md) · [Quy trình và nguồn](evidence/workflow.md) · [Biên nhận kiểm tra](evidence/verification.json) · [SHA-256](evidence/hashes.json)
