# Task 4 · CLI, demo và bàn giao

Thực hiện theo [Task 4 brief](task-4-brief.md), [đặc tả](../superpowers/spec.md) và [kế hoạch](../superpowers/plan.md). Phạm vi gồm CLI chung, ba config và wrapper, hướng dẫn PowerShell và gói bàn giao từng chủ nhánh. Phạm vi ủy quyền và quy trình cấp dự án nằm trong [workflow](workflow.md).

## Thực hiện

- CLI gọi trực tiếp validator, trainer, scorer, router và evaluator. Export train xác minh SHA-256 từ byte pair đã đọc, chuyển cùng snapshot pair/cache đã giải mã vào sampler, rồi ghi đúng hash byte của teacher cache.
- Wrapper xác thực toàn bộ khóa config và ghi lại config đã dùng. Demo mặc định tạo cache S/T giả lập và nhập điểm I giả lập qua importer, ghi scoring spec và hash ảnh pixel sinh tại chỗ. Router fit trên train, chấm development mặc định và xuất sáu policy. Demo S/T có thể chọn qua `--text-only` hoặc `include_image: false`.
- Kết quả thử nghiệm dùng cache giả định. Synthetic fixtures, tiny model CPU, replay và quy trình chấm VLM thật được phân biệt trong [runbook](../README.md).

## Quy trình và xác minh

Đã đọc Superpowers 7.0.1 tại `skills/using-superpowers/SKILL.md` cho scope subagent, áp dụng `skills/test-driven-development/SKILL.md` cùng `skills/test-driven-development/writing-good-tests.md`, và áp dụng `skills/verification-before-completion/SKILL.md` trước commit. Các file này thuộc `plugins/cache/openai-curated-remote/superpowers/7.0.1/` dưới Codex home.

- [RED ban đầu](task-4-red.log) ghi tám thất bại vì chưa có entry point. [GREEN ban đầu](task-4-green.log) chạy lại cùng nhóm bằng pytest có sẵn, tám pass.
- Chuyển test sang unittest để cùng lệnh discovery của bộ adaptive. [RED I](task-4-demo-image-red.log) ghi cache I vắng mặt trước khi mở rộng demo. Test text-only tái hiện lỗi chưa nhận tham số trước khi thêm `--text-only`.
- [Suite adaptive](task-4-adaptive-suite.log) ghi 64 pass, gồm tám test CLI, tiny Qwen prompt/readout và tiny BERT update, reload và kiểm checkpoint thiếu trọng số. Cảnh báo Transformers về classifier bị thiếu xuất hiện trong bài test chủ động tạo checkpoint hỏng và xác nhận loader từ chối.
- [Hồi quy Jev](task-4-jev-regression.log) ghi 31 pass trong contracts, CLI và evaluation.
- [RED PowerShell](task-4-runbook-red.log) tái hiện Export-Csv tạo checksum manifest trước khi pipeline đọc xong danh sách file. Dùng Superpowers 7.0.1 systematic-debugging để kiểm nguyên nhân và tách bước tính hash khỏi bước ghi. [GREEN PowerShell](task-4-runbook-green.log) xác minh 16 hash và scoring spec, rồi gộp lại sáu policy nhận được.
- Python `-S` chạy `--help` và demo của ba owner ở offline mode. Mỗi lần chạy xác minh config, role, hash pair/teacher, decision I và sáu policy. [Phát](../../adaptive-phat-handoff-20261128/evidence/demo.json), [Thanh](../../adaptive-thanh-handoff-20261128/evidence/demo.json), [Khương](../../adaptive-khuong-handoff-20261128/evidence/demo.json).

Lệnh chạy trong managed worktree dùng Python CPU sẵn có, với `PYTHONPATH=src`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`.

```powershell
& $runtime -m unittest discover -s tests -p 'test_adaptive*.py' -v
& $runtime -m unittest tests.test_jev_contracts tests.test_jev_cli tests.test_jev_evaluation -v
```

Đối chiếu toàn repository thuộc evidence cấp dự án. Rà soát độc lập, kiểm clean export và xuất bản các nhánh do controller thực hiện. [So sánh nền](legacy-comparison.json)

## Tiếp nhận hoàn tất · 28/11/2026

Rà soát diff đã stage theo brief, kiểm log gốc 64 adaptive/31 Jev test và evidence demo của ba owner. Chỉ bỏ dòng trống cuối file để đạt `git diff --cached --check`; không đổi hành vi. Đã đọc và áp dụng lại Superpowers 7.0.1 `verification-before-completion` tại đường dẫn plugin nêu trên. Chạy mới `& $runtime -m unittest discover -s tests -p 'test_adaptive_cli.py' -v` với runtime CPU, `PYTHONPATH=src` và hai cờ offline: 8/8 pass, exit 0; các subprocess dùng `-S`. [Log tiếp nhận](task-4-recovery-cli.log). Controller tiếp tục review độc lập, kiểm export, hash và xuất bản; file verifier đang sửa ngoài scope được giữ nguyên.

Vòng sửa định dạng sau review: dùng `& $runtime -S -` để quét toàn bộ 67 file đã track trong bốn bundle và chuyển 11 capture từ UTF-16 BOM sang UTF-8 bằng `original.decode('utf-16').encode('utf-8')`. Đối chiếu lại byte gốc từ commit `0b971bb`, SHA-256 cũ/mới và nội dung giải mã: 11/11 bằng nhau; 67/67 file đọc được bằng UTF-8, không còn BOM UTF-16. [Biên bản encoding và hash](encoding-normalization.json). Giữ nguyên CR/LF, cảnh báo và PowerShell wrapper; theo quy ước repository, `.gitattributes` chỉ thêm `-whitespace` cho đúng 11 capture lịch sử này để `git diff --check` và `git diff --cached --check` đạt mà không sửa nội dung bằng chứng. Đã đọc lại Superpowers 7.0.1 `receiving-code-review`, `systematic-debugging` và `verification-before-completion`; không đổi code, không chạy lại suite.
