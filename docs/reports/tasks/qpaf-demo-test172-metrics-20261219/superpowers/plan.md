# Chỉ số ViDoSeek TEST-172 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Hiển thị đủ các chỉ số được chọn trên hai tab và trong README.

**Architecture:** Tái sử dụng dữ liệu BGE của máy chủ và các kết quả tổng hợp TEST-172 ngoại tuyến. Mỗi phép đo có nhãn riêng. Không sửa máy chủ hay thuật toán.

**Tech Stack:** JavaScript, HTML, CSS, Edge, Playwright, Python.

**Spec:** [spec.md](spec.md)

## Global Constraints

Chỉ số toàn tập phải tách khỏi từng câu và thời gian cục bộ. Giữ nguyên luồng tìm kiếm, upload và replay.

## Review Focus

- Không hiển thị thời gian chấm lại cho cổng chưa chấm.
- Phân biệt dữ liệu lịch sử khi thiếu cặp tệp xếp hạng.
- Đối chiếu các số thập phân và tỷ lệ phần trăm với nguồn.
- Hai bảng không xuất hiện nhầm chế độ.
- Nội dung không tràn màn hình điện thoại.

### Task 1 — Hai bảng và hướng dẫn phát triển

**Files:** `demo/pdf-evidence-search/{app.js,index.html,style.css,README.md}`, `tests/browser/pdf_evidence_demo.cjs` và hồ sơ này.

**Interfaces:** Đọc `/api/config`, cờ `historical` và `bge_metrics`. Không thay đổi phản hồi API.

- [x] Bổ sung phép thử kiểm tra số liệu cho hai chế độ và nguồn lịch sử. Chạy trước khi sửa để thấy lỗi thiếu bảng hoặc chỉ số.
- [x] Hiển thị số liệu đã kiểm chứng theo đặc tả và cập nhật README.
- [x] Chạy kiểm thử trên máy chủ tạm, thử dữ liệu online và lịch sử, đo tràn ngang trên màn hình nhỏ. Chạy lại kiểm thử upload và Python.
- [x] Ghi nguồn, kiểm tra bố cục, liên kết, băm, diff. Commit theo phạm vi, rà soát độc lập, push nhánh demo và đối chiếu GitHub.
