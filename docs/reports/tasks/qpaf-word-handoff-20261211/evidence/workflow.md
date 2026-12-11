# Nguồn và quy trình bàn giao

Người dùng yêu cầu một báo cáo trong repo để tự push và để đồng đội pull về chỉnh Word. Dùng nhánh tổng hợp `research/qpaf-defense-evidence-20261211` tại commit nền `4105c3d9b665380954ecfdc3bdfb093dc7a977ea`. Word gốc được đọc từ OOXML để xác nhận tiêu đề §4.12, Bảng 4.17, §5.1–5.3 và các đoạn ghi HEAVEN còn chờ chạy. SHA-256 của Word tham chiếu được lưu trong biên nhận để nhận diện phiên bản khi bàn giao.

Superpowers 7.0.1. Đọc `skills/using-superpowers/SKILL.md` trước khi kiểm tra. Áp dụng `skills/writing-plans/SKILL.md` để ghi [đặc tả](../superpowers/spec.md) và [kế hoạch](../superpowers/plan.md) trước khi viết báo cáo. Áp dụng `skills/verification-before-completion/SKILL.md` để chạy kiểm tra số liệu, liên kết và SHA-256 trước commit. Dùng worktree đã có của nhánh tổng hợp. Đọc `skills/systematic-debugging/SKILL.md` sau khi lượt kiểm liên kết đầu tiên gặp manifest chưa được tạo. Kiểm tra lại liên kết sau khi ghi manifest.

- [Hồ sơ tổng hợp](../../qpaf-defense-evidence-20261211/README.md) và [Giai đoạn 1](../../qpaf-controlled-ablation-20261209/README.md) ghi số liệu lịch sử, phân rã shortlist và phép giữ chất lượng.
- [Mục 3](../../qpaf-qarf-multiseed-20261209/README.md) và [Mục 4](../../qpaf-router-live-20261210/README.md) ghi kết quả xác nhận đa seed và ngưỡng router đã khóa.
- [Mục 5](https://github.com/khuonglaptri3/qpaf-visual-document-retrieval/blob/008e0ddd207df701c34b493156b2abb0d3ad46f4/docs/reports/tasks/heaven-vidoseek-test172-20261210/README.md) và JSON tại cùng commit là nguồn của bảng HEAVEN/F7/F9. Các khoảng tin cậy trong báo cáo bàn giao lấy từ kết quả gốc và giữ chiều hiệu tương ứng.
- [Biên nhận](verification.json) và [manifest SHA-256](hashes.json) ghi kết quả kiểm tra report, liên kết và bố cục đã bàn giao.

Bước còn lại là push nhánh bàn giao, rồi áp dụng đoạn chèn và bảng số liệu vào Word. Đo trực tiếp hiệu quả tìm bằng chứng của người dùng và đối chứng ViDoRAG hybrid vẫn là câu hỏi mở.
