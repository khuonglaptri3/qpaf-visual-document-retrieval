# Quy trình thực thi, ranh giới không nhãn và biên nhận kiểm chứng (Mục 5 `HEAVEN` vs `F9` vs `static + Qwen4B` trên `TEST-172`)

- **Bối cảnh & nhánh cô lập:** Nhiệm vụ Mục 5 (`research/heaven-vidoseek-test172-20261210`, tách từ nhánh Mục 4 tại commit `6465397`) khóa đầy đủ [đặc tả](../superpowers/spec.md) (`5eb5178`, đồng bộ công thức chuẩn hóa L2 toàn kho `3eea5ca6`, băm 4 sidecar và scope độ trễ tại `5ddf58b`) cùng [kế hoạch 8 task TDD](../superpowers/plan.md) (`bd62397`) trước khi chạy bất kỳ job GPU nào. Toàn bộ tệp theo dõi git nằm cô lập trong `docs/reports/tasks/heaven-vidoseek-test172-20261210/`, **không chỉnh sửa** `src/`, `scripts/`, [đối chứng 02/12](../../external-vidoseek-test172-20261202/README.md), [Giai đoạn 1](../../qpaf-controlled-ablation-20261209/README.md), [Mục 3](../../qpaf-qarf-multiseed-20261209/README.md) hay [Mục 4](../../qpaf-router-live-20261210/README.md). Toàn bộ `.parquet`, `qrels`, `*.pt`, `*-rankings.jsonl` và `*-sidecar.jsonl` nằm ngoài git trong `<CACHE_DIR>`.
- **Kỷ luật tách nhãn (`qrels_read = false` trước commit `7e59d32`):**
  1. **Giai đoạn A — Chuẩn bị & khóa chính sách (`$0,00` GPU):** [heaven_eval.py](heaven_eval.py) (`prepare-policy`) gọi [scripts/external_test172.py](../../../../../scripts/external_test172.py) `prepare`/`export-upstream` tạo `cohort.json` (`96cb42e4...`) và `heaven-queries.json`, xác minh ánh xạ `5.385/5.385` trang, chọn tất định `5` PDF pilot (`85` trang) và `10` câu đầu không đọc `qrels`, kiểm lịch `AB/BA 86/86` (`seed = 20261210`), đối chiếu cổng `F9` `LabGate` khớp `<= 1e-12` (`1,17e-15`) với `test_predictions.csv.gz` trên `83.119` dòng ứng viên từ `raw_scores.parquet` (`56d0c82e...`), ghi [benchmark-policy.json](benchmark-policy.json) (`qrels_read = false`, 7 SHA HF + `HEAVEN @ 3eea5ca61f492d3fa18594d455ee10024932f851`).
  2. **Pilot Check bắt buộc (`Gate 1–4`) & bản bổ sung nâng trần `$8,00`:**
     - Vòng debug `HEAVEN` pilot trên `NVIDIA L4` tiêu tốn `5` lần thử dừng sạch (`ap-Y4IwzzT00bRl9hCZk8tDQC`, `ap-9162K9YxvWrwCKX7UMebOE`, `ap-CzCC3okcJW3IvQmJZLujsw` cùng 2 lượt timeout/lỗi sửa bug `refs/main` newline, NVMe staging, `_prefer_mmap_torch_load` cho `4,42 GB` `pytorch_model.bin`, và `q_col`), rồi hoàn tất đạt Gate 1–2 tại [`ap-SGtylqDSd1ldVzvnjgLRXo`](https://modal.com/apps/tlcn-group1/main/ap-SGtylqDSd1ldVzvnjgLRXo) ([pilot-heaven.log](pilot-heaven.log), `372,40 s` = `$0,07671`).
     - Vòng `F9` pilot xử lý thiếu `raw_scores.parquet` trên `/m28` ([`ap-ybBW7o397N6fsUhpwxALIA`](https://modal.com/apps/tlcn-group1/main/ap-ybBW7o397N6fsUhpwxALIA), [pilot-f9-attempt1-missing-parquet.log](pilot-f9-attempt1-missing-parquet.log)) bằng truyền payload 10 câu xác minh SHA từ cục bộ, rồi hoàn tất Gate 3 (`colqwen_bf16_bge_fp32`, `Jaccard = 0,9819`, `static/qpaf top-20 = 0,95/1,00`, đỉnh VRAM `17,66 GB`) tại [`ap-5oyqcJRkUi0rhMdMOVuisH`](https://modal.com/apps/tlcn-group1/main/ap-5oyqcJRkUi0rhMdMOVuisH) ([pilot-f9.log](pilot-f9.log), `247,55 s` = `$0,05100`).
     - Sau Gate 1–3, tổng dự toán `B1–B4 + C1a–C2` là `$7,59995 > $3,50`, nên người dùng phê duyệt nâng trần cứng lên **`$8,00` USD** (commit `a775bbf`, ghi vào [pilot-report.json](pilot-report.json) và [budget-ledger.json](budget-ledger.json)).
  3. **Giai đoạn B — Dựng chỉ mục `5.385` trang bền vững cho `HEAVEN` (`18` job, `$2,81451`):**
     - `B1` (`DLA`, `2` shard + `1` merge): [`ap-hlLxGcfs1NhN0ELGfdRMdS`](https://modal.com/apps/tlcn-group1/main/ap-hlLxGcfs1NhN0ELGfdRMdS) ([index-b1-dla.log](index-b1-dla.log), `1.097,19 s` = `$0,22602`).
     - `B2` (`Assemble` + `VS-Page DSE`, `410` chunk): [`ap-fnwf01XmORDgFG3RXp39bd`](https://modal.com/apps/tlcn-group1/main/ap-fnwf01XmORDgFG3RXp39bd) ([index-b2-assemble.log](index-b2-assemble.log), `1.386,43 s` = `$0,28560`).
     - `B3` (`DSE`, `8` shard + `1` merge): [`ap-lU35A9EIwWNLqkzAMjo3wW`](https://modal.com/apps/tlcn-group1/main/ap-lU35A9EIwWNLqkzAMjo3wW) ([index-b3-dse.log](index-b3-dse.log), `8.201,54 s` = `$1,68952`).
     - `B4` (`ColQwen2.5`, `4` shard + `1` merge): [`ap-3duJkzdml0hBoLDSIV48r9`](https://modal.com/apps/tlcn-group1/main/ap-3duJkzdml0hBoLDSIV48r9) ([index-b4-colqwen.log](index-b4-colqwen.log), `2.977,53 s` = `$0,61337`), khớp SHA `embeddings_mapping.json` từng byte với `B3` (`02f8b61f...`, [heaven-index-report.json](heaven-index-report.json), commit `4c61059`).
  4. **Giai đoạn C — Đo benchmark `C1a`, `C1b`, `C2` (`3` job, `$0,21971`, `qrels_read = false`):**
     - `C1a` (`run_external_vidoseek.py heaven` chuẩn `3eea5ca6` + sidecar batch): [`ap-HBLtntVaKWyV5ypGQMpEb7`](https://modal.com/apps/tlcn-group1/main/ap-HBLtntVaKWyV5ypGQMpEb7) ([run-c1a-heaven-batch.log](run-c1a-heaven-batch.log), `84,12 s` = `$0,01733`).
     - `C1b` (`HEAVEN online` `172` câu warm + `3` warmup): [`ap-RAtWdyt5DjByXSfKiUz0Hf`](https://modal.com/apps/tlcn-group1/main/ap-RAtWdyt5DjByXSfKiUz0Hf) ([run-c1b-heaven-online.log](run-c1b-heaven-online.log), [heaven-online-timing.json](heaven-online-timing.json), `92,54 s` = `$0,01906`, `mean_ms = 185,79 ms`).
     - `C2` (`F9` $\lambda=0,9$ + `static + Qwen4B` $\lambda=0,8$ `AB/BA 86/86` trên cùng L4): [`ap-L2rxsrmZKgXnnhNbLr2NW5`](https://modal.com/apps/tlcn-group1/main/ap-L2rxsrmZKgXnnhNbLr2NW5) ([run-c2-f9-static-online.log](run-c2-f9-static-online.log), [f9-static-online-timing.json](f9-static-online-timing.json), `889,90 s` = `$0,18332`; commit `5702021`).
  5. **Niêm phong trước mở nhãn (`7e59d32`) → Chấm một lần (`de7e229`):**
     - `heaven_eval.py build-replays` + `seal-all` tạo `f9-replay-lam08`, `static-qwen4b-replay-lam08`, đối soát 4 sidecar + parity (`9,69e-8` HEAVEN online vs batch, `0,0` static replay), ghi [pre-seal-parity.json](pre-seal-parity.json) và 6 biên nhận `*-seal.json` (`sealed_at_utc` `2026-12-11T03:08:36–37Z`, `timing = null` cho 3 hệ thống không live) và **commit lên git (`7e59d32`)**.
     - `heaven_eval.py score-all` kiểm commit seal + SHA-256 4 sidecar trước khi mở `qrels_test_sealed.json` (`05eaaa81...`), gọi [scripts/external_test172.py](../../../../../scripts/external_test172.py) `score` cho 6 `*-score.json`, tính `Recall@20` & độ phủ 8 tầng ứng viên, chạy `10.000` lượt bootstrap cụm (`K = 131`, `seed = 20261209`), và xuất [test172-comparison-results.json](test172-comparison-results.json) (`opened_utc = 2026-12-11T03:15:24Z`, commit `de7e229`).
- **Kỷ luật TDD Red → Green (Tasks 1–3 & Task 8):**
  - Task 1 ([heaven_common.py](heaven_common.py)): chạy đỏ [t1-red.txt](t1-red.txt) (`ModuleNotFoundError: No module named 'heaven_common'`), chạy xanh `8/8` [t1-green.txt](t1-green.txt) (commit `1a65113`).
  - Task 2 ([heaven_eval.py](heaven_eval.py)): bổ sung `5` test `TestHeavenEval` (`13/13` xanh, commit `a0488a7`).
  - Task 3 ([modal_heaven_worker.py](modal_heaven_worker.py), [modal_f9_online_worker.py](modal_f9_online_worker.py)): chạy đỏ [t3-red.txt](t3-red.txt) (`1` fail, `4` error), chạy xanh `20/20` [t3-green.txt](t3-green.txt) (commit `0f77eea`).
  - Task 8 ([verify_bundle.py](verify_bundle.py)): bổ sung `5` test `TestVerifyBundleHelpers` vào [test_heaven_benchmark.py](test_heaven_benchmark.py), xác nhận đỏ `4` lỗi `ModuleNotFoundError: No module named 'verify_bundle'` trước khi cài đặt `verify_bundle.py`, kiểm định bản vá Check 7 theo từng ô bảng Markdown, rồi chạy xanh `41/41` (`test_heaven_benchmark.py`) và tổng **`118` unit test (`41 + 23 + 20 + 22 + 12`) dưới `-W error`** trong [test-suite-green.txt](test-suite-green.txt).
- **Lệnh kiểm chứng độc lập & tái lập tham số hóa (PowerShell):**

```powershell
$repoRoot = (git rev-parse --show-toplevel).Trim()
# Nếu chạy từ git worktree và .cache/ đặt tại checkout gốc, trỏ $dataRoot tới thư mục chứa .cache/
$dataRoot = $repoRoot
$cacheDir = "$dataRoot/.cache/heaven-vidoseek-test172-20261210"
$task = "$repoRoot/docs/reports/tasks/heaven-vidoseek-test172-20261210"
$tmp = "$cacheDir/repro-check"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

# 1. Xác minh toàn bộ 118 unit test (-W error) & 8 hạng mục kiểm chứng + SHA-256 manifest
#    (Chạy mặc định an toàn trên fresh clone không có .cache/; thêm `--require-local-cache --check-branch-base` tại worktree)
python -W error -m unittest "$task/evidence/test_heaven_benchmark.py" -v
python "$task/evidence/verify_bundle.py" --check-hashes
python "$task/evidence/verify_bundle.py" --check-hashes --require-local-cache --check-branch-base

# 2. Tái lập bước chuẩn bị chính sách ($0 GPU) và đối chiếu replay + parity sang thư mục tạm $tmp
python "$task/evidence/heaven_eval.py" prepare-policy `
  --repo-root "$repoRoot" `
  --cache-dir "$cacheDir" `
  --out-policy "$tmp/benchmark-policy-repro.json"

python "$task/evidence/heaven_eval.py" build-replays `
  --repo-root "$repoRoot" `
  --cache-dir "$cacheDir" `
  --out-parity "$tmp/pre-seal-parity-repro.json"
```

- **Tài liệu liên quan:** [Báo cáo đầy đủ](../README.md) · [Biên nhận kiểm chứng](verification.json) · [Danh mục SHA-256](hashes.json) · [Sổ cái ngân sách](budget-ledger.json)

## Rà soát trước công bố GitHub

Superpowers 7.0.1 được đọc theo phạm vi công bố gồm using-superpowers, writing-plans, finishing-a-development-branch và verification-before-completion. [Đặc tả](../superpowers/spec.md) và [kế hoạch](../superpowers/plan.md) ghi phạm vi trước lúc sửa báo cáo. Các lượt đo và dữ liệu chấm lấy từ nhánh Mục 5 tại `6c4820c`. Đối chiếu theo [biên nhận kiểm chứng](verification.json) và [manifest SHA-256](hashes.json).
