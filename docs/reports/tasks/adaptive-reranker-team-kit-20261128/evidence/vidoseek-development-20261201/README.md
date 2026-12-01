# Kết quả thực nghiệm ViDoSeek development ngày 01/12/2026

BGE gốc chạy trực tiếp đạt nDCG@10 bằng **0,9215**. Khi dùng BGE gốc, router đạt cùng điểm ở hai mức eta dương vì cả 20 query đều dùng student. Ở eta bằng 0, router gọi Qwen cho 15 query và điểm giảm xuống 0,8643.

## Dữ liệu và cách chạy

Dùng CLI của nhánh `implementation/adaptive-team-kit-20261128` tại `b5b9790`, pair pool ViDoSeek disjoint v1 và điểm model do Phát và Khương bàn giao. Đã kiểm SHA-256 của pair pool, qrels, các nhóm và cache điểm. Ba bộ nhóm train xuất lại từ CLI khớp nội dung với bản bàn giao. Qrels chỉ chứa 693 query train và 20 query development.

Đã fit sáu router từ đầu trên CPU, mỗi router dùng đúng 693 query train. Phép so sánh chính dùng BGE gốc. Phép so sánh bổ sung thay student bằng BGE top-KD và fit lại router trên cùng dữ liệu. Với từng student, giữ nguyên teacher Qwen3-Reranker-4B, ridge bằng 1 và lưới eta. Cả hai dùng cùng 395 cặp query–page trên development, gain tuyến tính và nDCG@10. Sáu policy của BGE gốc và direct-S của top-KD tái lập action và các chỉ số chất lượng của lần bàn giao trước trên từng query. [Giao thức](protocol.json)

| Policy | BGE gốc, nDCG@10 | Số query gọi T | BGE top-KD, nDCG@10 | Số query gọi T |
| --- | ---: | ---: | ---: | ---: |
| direct-S | 0,9215 | 0 | 0,8931 | 0 |
| direct-T | 0,8709 | 20 | 0,8709 | 20 |
| cascade-T | 0,8709 | 20 | 0,8709 | 20 |
| Router eta = 0 | 0,8643 | 15 | 0,8896 | 10 |
| Router eta = 0,002 | 0,9215 | 0 | 0,8931 | 0 |
| Router eta = 0,01 | 0,9215 | 0 | 0,8931 | 0 |

Với eta bằng 0, thay student và fit lại router làm đổi action trên 9/20 query. Với BGE gốc, teacher xếp hạng tốt hơn student trên 2 query, kém hơn trên 4 và bằng trên 14. Router chọn teacher cho 1 trong 2 query có lợi và cho cả 4 query bị giảm điểm. Nếu dùng nhãn development để luôn chọn action có điểm cao hơn, mức tăng tối đa so với BGE gốc là 0,0315. Đây là cận trên tính sau đánh giá. [Bảng BGE gốc](base-routing.csv) · [Bảng top-KD](top-kd-routing.csv) · [Đối chiếu theo query](diagnostics.json)

Lần chạy dùng lại điểm inference và checkpoint đã được đánh giá qua cache. Các số liệu chi phí trong CSV thuộc replay, thiếu thông tin phần cứng của router để so sánh latency. Tập development chỉ có một cụm bootstrap và đã được dùng trong lần chọn student trước. Phạm vi kết quả là S/T trên development. Hai mức eta dương đồng hạng, lựa chọn eta cho bước tiếp theo còn mở.
