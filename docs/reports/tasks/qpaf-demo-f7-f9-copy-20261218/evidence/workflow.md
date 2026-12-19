# Nhật ký ngày 18/12/2026

Người dùng yêu cầu “Ghi luôn trong demo đi” ngay sau lời giải thích F7 và F9. Phạm vi là chèn lời giải thích đã trình bày vào các nhãn và đoạn văn có sẵn trong tab đối chứng. Dùng worktree `demo/pdf-evidence-bge`, mốc `427ae5b3801720db2678dd4b7856bfe7235733c0`, giữ nguyên tài liệu và máy chủ đang dùng. [Đặc tả](../superpowers/spec.md) và [kế hoạch](../superpowers/plan.md) được tạo trước khi sửa giao diện.

Superpowers 7.1.0 tại `$CODEX_HOME/plugins/cache/openai-curated-remote/superpowers/7.1.0/skills/`. Đọc và áp dụng `using-superpowers/SKILL.md` cùng `brainstorming/SKILL.md` theo trường hợp chỉnh sửa nhỏ đã trình bày đầy đủ. Nội dung và yêu cầu chèn trực tiếp đã có trong hội thoại. Không thêm tính năng, giao diện mới hay quy trình tương tác. Hai tệp lập kế hoạch ngắn theo quy ước AGENTS.md. Không mở thêm quy trình lập kế hoạch triển khai phần mềm cho việc biên tập văn bản này. Áp dụng `verification-before-completion/SKILL.md` đã đọc trong cùng phiên.

Đã kiểm tra [cấu hình theo tập dữ liệu](../../../../../src/qpaf/lab/heldout.py), [cách tính điểm](../../../../../src/qpaf/f9/method.py), [phạm vi so sánh](../../qpaf-defense-evidence-20261211/README.md) và [mã hiển thị](../../../../../demo/pdf-evidence-search/app.js).

## Kiểm chứng

- [Kịch bản kiểm tra](verify.cjs) trên Edge, cổng 8766, phát hiện [phần mô tả cũ thiếu BM25](copy-checks.txt). [Lần chạy sau](copy-checks.txt) xác nhận tên, ba kênh, trọng số, trang PDF mẫu, việc chuyển chế độ và chiều rộng ở 320, 390, 768 và 1.366 px. Đã xem ảnh chụp ở 390 và 1.366 px.
- `node tests/browser/pdf_evidence_demo.cjs` với DEMO_URL trỏ đến cổng 8766 [đạt](release-checks.txt). `python -B -X utf8 -m unittest discover -s tests -p test_pdf_evidence_demo.py -v` [đạt 5/5](release-checks.txt), gồm cả kiểm tra từ chối đường dẫn PDF sai. Kiểm tra cú pháp JavaScript và git diff --check đạt.
- Chỉ sửa chữ trong hai tệp app.js và index.html. Không sửa backend, thứ hạng, cấu trúc hay CSS. Không chạy lại toàn bộ kiểm thử kho mã cho lần đổi chữ này. Ngày 18/12 mới kiểm tra tại máy.
- Đối chiếu liên kết nội bộ, hai tệp kế hoạch, cấu trúc báo cáo, tên tệp và SHA-256 cho các tệp đã thay đổi. Không có chỉ mục tác vụ riêng phải cập nhật.

## Bàn giao ngày 19/12/2026

Người dùng yêu cầu push nhánh và hướng dẫn người tiếp nhận phát triển các chỉ số. Đọc lại `using-superpowers/SKILL.md`, giữ phạm vi biên tập hiện có và áp dụng `verification-before-completion/SKILL.md`. Bổ sung mô tả lên README gốc và [hướng dẫn người phát triển](../../../../../demo/pdf-evidence-search/README.md). Thay nhãn Bảng 4.13 bằng tên tập ViDoSeek TEST-172 sau khi đối chiếu số bảng giữa bản tiếng Anh và tiếng Việt. Kiểm thử mong đợi nhãn mới thất bại với nhãn cũ và đạt sau khi sửa.

- Đối chiếu bảng 4.5 và 4.7 của báo cáo tiếng Anh với bảng 4.12 và 4.21 của bản tiếng Việt. Đọc kết quả gốc L4 và online để xác minh từng ô số trong 5 dòng của README. [Kết quả so khớp](metric-checks.json). Không đưa tệp Word hoặc dữ liệu ngoài Git vào nhánh.
- Lệnh tạo cohort trong hướng dẫn tạo đúng SHA-256 `96cb42e46d2d2309d4dd35dfcf5288b286921424e3dba20a90e3df311f3d6698`. Thử trên máy chủ riêng, không tác động đến bộ tệp người dùng ở cổng 8766. [Kết quả](release-checks.txt) gồm kiểm tra cú pháp, 5 phép thử Python, hai bộ thử trình duyệt trên Edge. Không chạy lại toàn bộ repo cho lần cập nhật hướng dẫn và nhãn này.
- Phạm vi đẩy gồm hai README, nhãn HTML và JS, phép thử trình duyệt cùng hồ sơ nhiệm vụ này. Các tệp log thô ở máy được giữ riêng. [Bảng băm](hashes.json) ghi các tệp bàn giao ngoại trừ chính nó.
