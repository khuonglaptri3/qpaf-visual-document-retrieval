# External ViDoSeek TEST-172 Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans for future implementation on these two baselines.

**Goal:** Tổng hợp bằng chứng hiện có và giữ đường chạy HEAVEN, ViDoRAG trên TEST-172.

**Architecture:** Dùng cohort không nhãn, ranking native được niêm phong và bộ chấm xanh đã bàn giao ở `c97cba9`.

**Tech Stack:** Python stdlib và `qpaf.jev.evaluation`.

**Spec:** [Đặc tả hiện hành](spec.md).

## Cập nhật theo yêu cầu ngày 02/12/2026

- [x] Đối chiếu kết quả replay F9, bảng R7 và artifact **L4 TEST-172** cho nDCG, Recall và timing.
- [x] Cập nhật README và mục lục thành hai đối chứng HEAVEN, ViDoRAG. Đưa PREMIR và SCOUT vào bảng kết quả công bố, bỏ chúng khỏi ví dụ lệnh chạy.
- [x] Xác minh các nguồn, số liệu, trạng thái từng lượt, link nội bộ, cấu trúc và SHA-256 của bộ báo cáo.

## Lượt đánh giá còn chờ sau bản tổng hợp

- [ ] Tạo index ViDoSeek và VS-pages, chạy HEAVEN với bản xuất 172 query không nhãn.
- [ ] Tạo ảnh trang và index ViDoRAG, chạy hybrid retrieval với cùng cohort.
- [ ] Niêm phong và chấm hai lượt, ghi kèm phạm vi, cấu hình và giới hạn so với F9 lịch sử.

Kế hoạch triển khai đã hoàn thành ở bước chuẩn bị ban đầu được lưu trong lịch sử Git tại `c97cba9`. Phạm vi hiện hành của PREMIR và SCOUT là tham khảo.
