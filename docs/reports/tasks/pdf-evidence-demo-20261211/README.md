# Demo tra cứu trang bằng chứng và trình bày đóng góp QPAF

Mở **http://127.0.0.1:8765/** trên máy chạy demo. Giao diện dùng 292 PDF ViDoSeek, 5.385 trang và kết quả F9/F7 đã lưu của 172 câu TEST-172. Chọn một kết quả để xem ảnh trang. Nút **Mở PDF gốc** đưa đến đúng số trang trong tài liệu.

## Kịch bản bảo vệ khoảng một phút

1. Ở **Tìm tự do**, nhập từ khóa trong tài liệu hoặc chọn một câu mẫu. BM25 dùng lớp văn bản của PDF để xếp hạng ngay trên máy. Bấm trang thứ hai rồi mở PDF gốc để minh họa cách truy nguồn.
2. Chuyển sang **Đối chứng F9 / F7**. Giữ câu mẫu Ahlstrom đầu tiên. Trên đúng câu đó, F9 đặt trang 4 lên đầu rồi trang 16, còn F7 xếp trang 16 trước trang 4. Cả hai thứ hạng đến từ lượt đo warm L4 đã lưu. Toàn bộ 172 câu đều chọn được và giao diện ghi số câu khác trang hạng 1 trong cả tập.
3. Mở **Đóng góp của nhóm**. Giải thích rằng nhóm đề xuất trọng số theo từng cặp câu hỏi–trang và thiết kế phép đối chứng để đo đóng góp riêng. Trên ViDoRe V3, QPAF-SA chọn được shortlist có Recall@20 cao hơn **1,26 điểm phần trăm**. Trong phép đo giữ chung shortlist, thêm Qwen4B vào static tăng **0,0815 nDCG@10**. Khi thay riêng QPAF-SA bằng static và giữ Qwen, mức giảm **0,001470 nDCG@10** vẫn trong dung sai đã định.
4. Nếu được hỏi về bài báo, F9 tăng **0,0705 nDCG@10** so với HEAVEN trên TEST-172 hậu nghiệm, với độ trễ warm gấp **12,49 lần**. Phép chạy đó so sánh toàn hệ thống.

## Chạy lại trên Windows

Từ gốc worktree chạy:

```powershell
.\demo\pdf-evidence-search\run.ps1
```

Launcher tìm checkout chứa `.git` chung và dùng Python của `.venv` tại checkout đó. Có thể truyền `-DataRoot <đường dẫn>` và `-Port 8765`. Môi trường cần Python 3.11 trở lên, NumPy, pypdfium2 và Pillow. Dữ liệu cần các PDF đã giải nén trong `data/raw/vidoseek-e91a92b/pdfs/` và ba tệp `cohort.json`, `f9-live-rankings.jsonl`, `static-qwen4b-live-rankings.jsonl` trong `.cache/heaven-vidoseek-test172-20261210/` của checkout dữ liệu. Ba tệp cache được đối chiếu với SHA-256 gốc khi khởi động. Lần đầu demo trích xuất văn bản PDF và lưu chỉ mục cục bộ để lần mở sau nhanh hơn.

**Tìm tự do** sử dụng văn bản có sẵn trong PDF. **Đối chứng** đọc thứ hạng có sẵn cho câu TEST-172. Số ms của chế độ đối chứng lấy từ lần đo warm L4, còn số ms ở chế độ tìm tự do là thời gian tìm trên máy hiện tại.

## Kiểm chứng

Kiểm thử Edge xác nhận tìm bằng câu mới, xử lý câu không khớp, mở đúng URL trang PDF, đủ 172 câu replay, xếp đúng thứ tự F9/F7, xóa kết quả cũ khi replay lỗi và bố cục 390 px. Bốn kiểm thử mới và 12 kiểm thử `test_external*.py` đạt. Lượt chạy toàn repo ghi nhận lỗi môi trường của bộ test cũ, gồm thiếu pandas, pyarrow, pytest và DLL PyTorch trên Windows. [Biên nhận](evidence/verification.json)

[Launcher](../../../../demo/pdf-evidence-search/run.ps1) · [Đặc tả](superpowers/spec.md) · [Kế hoạch](superpowers/plan.md) · [Quy trình và nguồn](evidence/workflow.md) · [SHA-256](evidence/hashes.json)
