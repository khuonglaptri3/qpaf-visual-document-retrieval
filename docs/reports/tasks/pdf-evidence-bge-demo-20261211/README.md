# Demo BGE tìm trang bằng chứng PDF

Mở [demo trên máy này](http://127.0.0.1:8766/). Chọn **Trước và sau BGE**. Câu mẫu hỏi chi phí hydro năm 2016 theo NOVEL và MEGASTACK. Bấm **Trước rerank**, rồi **QPAF + BGE** để xem trang bằng chứng số 7 chuyển từ hạng 3 lên hạng 1. Bấm **Mở PDF gốc** để kiểm tra bảng chi phí trên trang.

Mục **Kết quả trên 172 câu** trình bày số trong Bảng 4.13. BGE nâng nDCG@10 từ 0,8255 lên 0,8634. BGE và Qwen4B có Recall@3 quan sát cùng 92,44%. Thời gian rerank warm L4 lần lượt 154 và 2.135 ms/câu. QPAF chọn 20 ứng viên, BGE sắp xếp lại các trang đó. Câu Hydrogen được chọn để minh họa một trường hợp cải thiện; bảng dùng toàn bộ 172 câu.

Chế độ **Tìm tự do** chạy BM25 trên kho 292 PDF. Hai chế độ đối chứng phát lại thứ hạng đã lưu, ghi rõ tên phép đo trong mỗi kết quả. Riêng **Đối chứng F9 / F7** dùng thứ hạng của lượt online so sánh hai hệ thống.

## Chạy lại

Từ checkout nhánh `demo/pdf-evidence-bge` trên Windows, dùng launcher với kho PDF và cohort từ lần chạy gốc.

```powershell
.\demo\pdf-evidence-search\run.ps1 -Port 8766
```

[Thiết lập dữ liệu demo gốc](../pdf-evidence-demo-20261211/README.md) · [Đặc tả](superpowers/spec.md) · [Kế hoạch](superpowers/plan.md) · [Quy trình và nguồn](evidence/workflow.md) · [Kiểm chứng](evidence/verification.json) · [SHA-256](evidence/hashes.json)
