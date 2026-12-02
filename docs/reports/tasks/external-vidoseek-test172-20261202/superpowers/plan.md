# External ViDoSeek TEST-172 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Chuẩn bị lượt đối chứng có thể chạy và tái lập trên TEST-172.
**Architecture:** Xuất cohort không nhãn, chuẩn hóa ranking native, niêm phong bằng SHA-256 rồi chấm trong tiến trình riêng. Dùng score cache lịch sử để chứng minh evaluator đã khớp F9.
**Tech Stack:** Python 3 stdlib và evaluator `qpaf.jev.evaluation`.
**Spec:** [Đặc tả](spec.md).

## Ràng buộc

172 query, nhãn trang F9, mã upstream được pin. Dùng artifact đo thực cho latency, giá và GPU-giây. Lượt GPU SCOUT là có điều kiện.

## Các bước

- [x] Ghi test CLI trong `tests/test_external_test172.py` cho xuất query chỉ đúng cohort, niêm phong trước chấm, từ chối ranking sửa sau seal và ranking trùng, giữ query rỗng và báo timing thiếu thay vì điền 0.
- [x] Chạy test và xác nhận RED do thiếu CLI.
- [x] Tạo `scripts/external_test172.py` với `prepare`, `normalize`, `replay-f9`, `seal`, `score`. Dùng JSONL trung lập `query_id`, `page_ids` và timing tùy chọn. Ghi rõ `full_corpus` hoặc `provided_candidate_pool` và timing scope.
- [x] Chạy test GREEN và suite liên quan; chạy lại F9 từ artifact chính thức. Kiểm tra đúng 172 query, Recall@1 141/172, Recall@3 159/172 và nDCG@10 0,8979961978347776.
- [x] Chốt runbook HEAVEN, ViDoRAG và PREMIR theo nguồn pin. Xác minh điều kiện SCOUT. Lưu kết quả, log và hash trong evidence, cập nhật index và README.
- [x] Add a thin native runner for HEAVEN page scores and ViDoRAG context ranks. Test ordered score columns, timed query output, one-based IDs. PREMIR uses its native two-step CLI and the common adapter.
