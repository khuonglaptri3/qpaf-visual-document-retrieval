# Bằng chứng bổ sung để bảo vệ QPAF

Hồ sơ này trả lời bốn nhóm câu hỏi phản biện bằng các kết quả đã chạy. Các báo cáo gốc giữ đầy đủ cấu hình, chênh lệch ghép cặp và biên nhận kiểm chứng. Các lượt ViDoSeek TEST-172 đã dùng lại nhãn được ghi là hậu nghiệm.

## 1. Thắng QARF v1 nói được gì về trọng số theo từng trang?

Ở phép thử gốc, nDCG@10 tăng từ **0,7426 (QARF v1)** lên **0,8188 (QPAF v1)** qua ba seed. Trained static đạt **0,8255**. Chênh lệch QPAF v1 trừ static là **−0,0067**, CI95 **[−0,0190; +0,0053]**. Kết quả G3 hỗ trợ lợi thế trước QARF v1 trong công thức gốc. [Quyết định G3](../../../../evidence/revisions/m5.9-001/README.md)

**Đối chứng bổ sung** dùng chung đầu vào và ngân sách tinh chỉnh, chạy hai công thức v1 và SA với ba seed, tắt Qwen. Trên tập xác nhận tiếng Anh gồm **584 câu, 68 PDF**, cả nhánh tinh chỉnh và nhánh recipe chung đều chưa xác nhận lợi thế pooled của QPAF trước QARF. QPAF v1 thắng trên V2-pooled nhưng hiệu số đảo chiều trên Finance EN. Ở nhánh Tuned, QPAF-SA thấp hơn trained static **0,0120 nDCG@10**, CI95 **[−0,0156; −0,0087]**. CI pooled có điều kiện trên các cụm Finance và Economics đã quan sát. [Đối chứng đa seed và phân rã từng tập](../qpaf-qarf-multiseed-20261209/README.md)

## 2. Mức tăng từ 65% lên 82% đến từ đâu?

Trên TEST-172, static đạt **65,12% Recall@1**, static + Qwen (F7) đạt **80,23%**, và QPAF + Qwen (F9) đạt **81,98%**. Chênh lệch F9 − F7 là **+1,74 điểm phần trăm**, CI95 **[−1,16; +4,65]**. Hai cấu hình lịch sử dùng top-20 riêng và hệ số trộn khác nhau. [F7/F9 lịch sử](../../../feature_lab/F9_heldout_vidoseek.md)

**Đối chứng bổ sung** giữ cùng top-20 do static chọn, cùng Qwen4B và cùng λ = 0,8 trên **965 câu ViDoRe V3**. Thêm Qwen vào static tăng **0,0815 nDCG@10** và **10,67 điểm phần trăm Hit@1**. Khi giữ Qwen và thay riêng QPAF-SA bằng static, hiệu số static − QPAF-SA là **−0,001470 nDCG@10** và **−0,31 điểm phần trăm Hit@1**. Cả hai cận dưới CI95 đều vượt dung sai đã khóa. [Bảng A](../qpaf-controlled-ablation-20261209/README.md)

Khi giữ cách chấm cuối và đổi shortlist từ static sang QPAF-SA, Recall@20 tăng từ **68,11% lên 69,37%**. nDCG@10 tăng theo ước lượng điểm **0,004262**, CI95 **[−0,000280; +0,006943]**. Với pipeline tự chọn shortlist, cận dưới CI95 của static − QPAF-SA xuống **−0,006899 nDCG@10**, thấp hơn dung sai **−0,005**. Phần lớn chênh lệch theo điểm ước lượng đến từ khâu chọn shortlist. Mức tăng điểm cuối do đổi shortlist vẫn còn bất định. [Bảng A, B và C đầy đủ](../qpaf-controlled-ablation-20261209/README.md)

## 3. Router có tiết kiệm lượt gọi trong dung sai chất lượng khi đổi miền?

Replay hậu nghiệm TEST-172 rà **173 ngân sách**. Ở cùng **80,23% Recall@1**, QPAF giảm từ **136 xuống 112 lượt Qwen (17,6%)**, với nDCG@10 thấp hơn **0,0042**. Thêm dung sai nDCG@10 còn **6 lượt (4,4%)**. Khi yêu cầu đạt nDCG@10 của static tại 136 lượt, hai bên cùng cần **136 lượt**. Trên Computer Science, QPAF v1 gọi **102 so với 98** lượt, chậm hơn trung bình khoảng **101 ms/câu**, và có Hit@1 thấp hơn. [Replay 173 ngân sách](evidence/test172-routing-budget-curve.csv) · [Biên nhận replay](evidence/test172-routing-replay.json) · [Kết quả live Computer Science](evidence/vidore-cs-live-results.json)

**Phép đo xác nhận Mục 4** khóa ngưỡng trên ViDoRe V3 development và đánh giá **610 câu EN→FR, 45 cụm tài liệu**. Ở cùng **531 lượt gọi**, QPAF-SA hơn static **+0,0150 nDCG@10** và **+1,97 điểm phần trăm Hit@1** theo replay. Ở cùng **181 lượt**, hiệu số nDCG@10 gần 0 và Hit@1 thấp hơn **1,48 điểm phần trăm**. [Chất lượng ở cùng ngân sách](../qpaf-router-live-20261210/README.md)

Với ngưỡng live đã khóa, QPAF-SA gọi **531 so với 541** lượt, hiệu số tỷ lệ gọi **−1,64 điểm phần trăm**, CI95 **[−2,96; −0,72]**. Cả hai router đều trượt tiêu chí giữ chất lượng so với Qwen 100% của chính mình. Chênh lệch độ trễ warm toàn yêu cầu là **−19,82 ms**, CI95 **[−61,82; +18,82] ms**. Kết quả xác nhận giảm lượt gọi ở cấu hình đo, còn tiết kiệm trong dung sai chất lượng và nhanh hơn đều chưa được xác nhận. [Độ trễ, dung sai và phán quyết](../qpaf-router-live-20261210/README.md)

## 4. Phạm vi kết luận đến đâu?

Trên cùng 172 câu và cùng cache ứng viên trong lượt L4, BGE và Qwen đều đạt **159/172** ở top-3. Bảng ghép cặp cho thấy hai bên thành công trên các câu khác nhau.

| Kết quả | Cả hai đúng | Chỉ BGE đúng | Chỉ Qwen đúng | Cả hai trượt |
| --- | ---: | ---: | ---: | ---: |
| Top-1 | 115 | 9 | 25 | 23 |
| Top-3 | 155 | 4 | 4 | 9 |

Qwen thêm ròng **16 câu đúng ở hạng 1**. Thời gian rerank warm trung bình là khoảng **2.135 ms/câu** với Qwen và **154 ms/câu** với BGE. Phạm vi ở đây là bước rerank. Kết luận về thời gian người dùng tìm được trang bằng chứng cần phép đo riêng. [Bảng ghép cặp tính lại](evidence/bge-qwen-paired.json) · [Kết quả từng câu](evidence/vidoseek-l4-evaluation.json) · [Timing L4](evidence/vidoseek-l4-timings.json)

Split ViDoSeek gốc có **205 tài liệu xuất hiện ở nhiều split**. Các lượt TEST-172 hỗ trợ kết luận trên cohort này. Báo cáo bổ sung có **ViDoSeek test_clean (228 câu, 58 PDF)** tách theo tài liệu và họ câu hỏi, cùng các tập xác nhận ViDoRe riêng cho đối chứng cùng shortlist, đa seed và router. Kết quả dùng cùng shortlist, chạy toàn pipeline, và đổi miền có phạm vi khác nhau. [Tách dữ liệu sạch](../qpaf-controlled-ablation-20261209/README.md) · [Đối chứng đa seed](../qpaf-qarf-multiseed-20261209/README.md) · [Đo router EN→FR](../qpaf-router-live-20261210/README.md) · [Giao thức đối chứng HEAVEN](../external-vidoseek-test172-20261202/README.md)

**Đối chứng với phương pháp đã công bố.** Trên cùng 172 câu TEST-172 và kho 5.385 trang, F9 và static + Qwen4B lần lượt hơn HEAVEN **+0,0705** và **+0,0703 nDCG@10**, cùng **+13,95** và **+12,79 điểm phần trăm Recall@1**. Độ trễ warm trung bình trên L4 cao gấp **12,49×** và **11,87×**. Ở replay cùng λ = 0,8, F9 − static + Qwen4B là **−0,0001 nDCG@10** và **0,00 điểm phần trăm Recall@1**. Đây là so sánh toàn hệ thống trên TEST-172 hậu nghiệm. Mỗi hệ thống tự tạo danh sách ứng viên, nên mức tăng trước HEAVEN chưa xác định được đóng góp riêng của Qwen hoặc QPAF. [Báo cáo Mục 5](https://github.com/khuonglaptri3/qpaf-visual-document-retrieval/blob/008e0ddd207df701c34b493156b2abb0d3ad46f4/docs/reports/tasks/heaven-vidoseek-test172-20261210/README.md) · [Kết quả và CI95](https://github.com/khuonglaptri3/qpaf-visual-document-retrieval/blob/008e0ddd207df701c34b493156b2abb0d3ad46f4/docs/reports/tasks/heaven-vidoseek-test172-20261210/evidence/test172-comparison-results.json)

**Câu chốt để bảo vệ** Khi giữ cùng 20 trang và Qwen, static giữ chất lượng trong dung sai đã định trên phép thử ViDoRe. Một số cấu hình QPAF cải thiện độ phủ top-20. Lợi thế ổn định trước static ở tầng 1, và tiết kiệm trong dung sai khi đổi miền, đều chưa được xác nhận.

[Đặc tả](superpowers/spec.md) · [Kế hoạch](superpowers/plan.md) · [Nguồn và quy trình](evidence/workflow.md) · [SHA-256](evidence/hashes.json)
