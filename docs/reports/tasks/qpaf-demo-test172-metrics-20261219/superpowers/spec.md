# Chỉ số TEST-172 trên giao diện và trong README

Ngày 19/12/2026. Người dùng chọn bổ sung ngay trên hai tab và README, tiếp tục làm và đẩy lên nhánh demo. Mốc ban đầu `22b320d`. Kế thừa [đối chiếu số liệu](../../qpaf-demo-f7-f9-copy-20261218/evidence/metric-checks.json).

- **Trước và sau BGE** giữ nDCG@10, R@1, R@3 và thời gian trung bình, thêm MRR@10, R@10, p50, p95 và chi phí GPU L4 ước tính theo USD/1.000 câu cho đúng ba cấu hình. Dấu gạch biểu thị thời gian không áp dụng.
- **Đối chứng F9 / F7** trình bày bảng online với nDCG@10, R@1/3/20 và độ trễ trung bình toàn yêu cầu trên L4. Nếu đang phát lại dữ liệu lịch sử, ghi rõ nguồn, trình bày các số đo lịch sử riêng và không gán độ trễ online cho lượt cũ.
- Dùng các bảng mở rộng ngay trong hai tab, không thay thứ hạng hoặc yêu cầu mạng. README ghi nguồn và hướng phát triển. Giữ chính xác số liệu, đơn vị và khả năng xem trên màn hình nhỏ.
