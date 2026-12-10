# Quy trình thực thi, ranh giới 5 vùng nhãn và biên nhận kiểm chứng (Mục 4 Router Live EN→FR)

- **Bối cảnh & nhánh làm việc:** Nhiệm vụ Mục 4 (`research/qpaf-router-live-20261210`, tách từ nhánh Mục 3 tại commit `502df12`) thiết lập đầy đủ [đặc tả](../superpowers/spec.md) (`51ed23c`, siết pre-seal parity, escrow ngân sách, matched-budget theo miền và lịch Williams tại `1f259d8`) cùng [kế hoạch 7 task TDD](../superpowers/plan.md) (`c2fccf9`, siết chi tiết seam tại `43d45a9`) trước khi tải dữ liệu mới hay chạy GPU. Toàn bộ tệp theo dõi git nằm cô lập trong `docs/reports/tasks/qpaf-router-live-20261210/`, **không chỉnh sửa** `src/`, [Giai đoạn 1](../../qpaf-controlled-ablation-20261209/README.md) hay [Mục 3](../../qpaf-qarf-multiseed-20261209/README.md). Toàn bộ dự đoán `.cache/`, `qrels` tải về và `.parquet` nằm ngoài git.
- **Năm vùng tin cậy nhãn nghiêm ngặt (`Spec §7.2`):**
  1. [audit_live_sets.py](audit_live_sets.py): chỉ tải các cột thuộc allow-list không nhãn (`corpus`: `{corpus_id, doc_id, image_sha256}`; `queries`: `{query_id, query, language}`), từ chối 13 trường cấm (`FORBIDDEN_FIELDS`, gồm `answer`, `query_generator`, `bounding_boxes`, v.v.) và chặn mọi đường dẫn `qrels/`. Đối chiếu 3 lớp (`doc_id` chuẩn hóa gốc, `image_sha256`, chuẩn hóa câu hỏi + Jaccard `>= 0,85`) qua `ViDoSeek` (`292` `doc_id`, `5.380` ảnh SHA-256, `1.142` câu), Phase-1 `ViDoRe V3` (`93` `doc_id`, `965` câu), Live `ViDoRe V3 computer_science` (`2` `doc_id`, `215` câu), `Mục 3 Confirmation` (`68` `doc_id`, `5.887` ảnh SHA-256, `584` câu) và giữa `physics` vs `energy`, ghi `0` va chạm / `0` loại trừ vào [live-overlap-audit.json](live-overlap-audit.json) và khóa `610` câu EN (`302` `physics` + `308` `energy`, `qrels_read = false`) vào [live-queries-manifest.json](live-queries-manifest.json).
  2. [router_engine.py](router_engine.py) (`analyze-offline` & `lock-policy`) + [router_math.py](router_math.py): chạy phân tích offline `$0,00` GPU hoàn toàn trên cache Giai đoạn 1 (`ViDoSeek val_clean` `171` câu, `test_clean` `228` câu, Phase-1 `ViDoRe V3` `965` câu với `lambda_transfer = 0,8`, chẩn đoán LODO Ridge và replay chuyển ngưỡng `ViDoSeek → ViDoRe`), xuất [offline-router-analysis.json](offline-router-analysis.json) và khóa [frozen-policy.json](frozen-policy.json) (`qrels_live_read = false`, SHA-256 chuỗi 4 đầu vào, `tau_tol`, `tau_25pct`, `tau_val_clean_25pct`).
  3. [modal_live_router.py](modal_live_router.py): chạy đồng thời `8` nhánh trên `NVIDIA L4` (`tlcn-group1`, `retries = 0`, Volume `jev-khuong`) theo lịch đối trọng Williams `8×8` (`williams_seed = 20261210`) trên từng câu hỏi trong `3` shard xen kẽ (`queries[s::3]`), giữ chỗ escrow `reserved = timeout_s + 120 s` trước mỗi lần `spawn`, kiểm khớp `allowed_page_ids_sha256`, hoàn toàn không đọc `qrels` (`qrels_read = false`), lưu dự đoán, thời gian warm `ms`, `arm_order` và logit `100%` vào `.cache/qpaf-router-live-20261210/live/` (ngoài git).
  4. `router_engine.py seal`: kiểm tra cân bằng Williams `8×8` theo miền (`physics`: `37` khối đầy đủ + `6` câu đuôi; `energy`: `38` khối + `4` câu đuôi) và thực hiện cổng kiểm chứng 2 lớp trước mở nhãn (`same_logit_recompute_max_diff = 0,0 <= 1e-12`, `0` sai lệch quyết định / top-20 giữa live và replay, `replay_exact_policy_match = true`), ghi [live-predictions.seal.json](live-predictions.seal.json) (`qrels_read = false`) tại **`2026-12-10T11:17:45.896543+00:00`** và **commit lên git (`a0dd4cb`) trước khi tải bất kỳ tệp `qrels` nào**.
  5. `router_engine.py open`: bước `verify_committed_seal_before_qrels` xác minh [live-predictions.seal.json](live-predictions.seal.json) khớp byte-theo-byte `git show HEAD:...` cùng toàn bộ chuỗi SHA-256 trước khi tải `qrels/*.parquet` pin một lần duy nhất qua allow-list `{query_id, corpus_id, score}`, kiểm `sealed_utc < opened_utc`, ghi create-once [live-results.json](live-results.json) tại **`2026-12-10T11:25:29.116864+00:00`** (`qrels_sha256 = 314213b6b8fd478af48a8d26c26954adaaaa7b3412e6fb09d6507ef1335d15a0`, commit `0a29e73`), kèm `bootstrap_inputs` đầy đủ để fresh clone tự tái tính mà không cần `.cache/`.
- **Kỷ luật TDD Red → Green (Tasks 1–3 & Task 7):**
  - Task 1 ([audit_live_sets.py](audit_live_sets.py)): chạy đỏ [t1-red.txt](t1-red.txt) (`1` lỗi `ModuleNotFoundError`), chạy xanh `5/5` [t1-green.txt](t1-green.txt) (commit `9f002f3`).
  - Task 2 ([router_math.py](router_math.py), [router_engine.py](router_engine.py)): bổ sung `8` kiểm thử `TestRouterMathAndEngine` bao phủ phá hòa ngưỡng, quét toàn bộ ngưỡng không đơn điệu, kỳ vọng chọn ngẫu nhiên, ma trận 2 lớp + độ trễ tách biệt, `$K_d = 1$`, parity trước niêm phong và replay cùng quota (commits `fcb51ff`, `12cd8b0`).
  - Task 3 ([modal_live_router.py](modal_live_router.py)): chạy đỏ [t3-red.txt](t3-red.txt) (`1` fail, `4` error), sau đó chạy xanh trọn bộ `19 + 20 + 22 + 12 = 73` unit test tại [test-suite-green.txt](test-suite-green.txt) trước khi gọi Modal L4 (commits `45cc087`, `593314d`).
  - Task 7 ([verify_bundle.py](verify_bundle.py)): thêm `TestVerifyBundleHelpers` (`4` test) vào [test_router.py](test_router.py), xác nhận đỏ `4` lỗi `ModuleNotFoundError` trước khi cài đặt `verify_bundle.py`, rồi chạy xanh `23/23` (`test_router.py`) và tổng cộng `23 + 20 + 22 + 12 = 77` test trên toàn suite.
- **Nhật ký thực thi Phase A, Phase B (kèm bản bổ sung được phê duyệt) & Phase C:**
  - Phase A (`d4e12d2`): tạo [live-overlap-audit.json](live-overlap-audit.json), [live-queries-manifest.json](live-queries-manifest.json), [offline-router-analysis.json](offline-router-analysis.json) và [frozen-policy.json](frozen-policy.json) (SHA-256 `2aee01f743923ce61c95e363038a32be6e665dc90ff4237361135ab5b0a9b2db`).
  - Phase B `physics` (`b836726`): [`ap-Xsg6YtbAJo5fELhKg05wbJ`](https://modal.com/apps/tlcn-group1/main/ap-Xsg6YtbAJo5fELhKg05wbJ) ([calls](live-physics.calls.json), [log](live-physics.log), [timing](live-physics-timing-summary.json)); `3` shard hoàn tất (`101 + 101 + 100 = 302` câu, `1.674` trang, `2.416` yêu cầu), tiêu tốn `4.321,16` L4-giây = `$0,8902` (`predictions_sha256` `f6e8036e28675d2f70d595861037d8784b6bb1e6679c68e11625887c732c61be`).
  - Phase B `energy` lượt thử #1 chạm timeout (`b836726`): [`ap-GReYxTakBUylrisxw9qTeo`](https://modal.com/apps/tlcn-group1/main/ap-GReYxTakBUylrisxw9qTeo) ([calls](live-energy-attempt1-timeout.calls.json), [log](live-energy-attempt1-timeout.log)) với `timeout = 2.400 s` đạt tới `query 80/103` ở shard `0–1` và `query 80/102` ở shard `2` trước khi chạm giới hạn thời gian; đối soát đủ `100%` mức giữ chỗ `3 × 2.520 s = 7.560,00` L4-giây = `$1,5574` (`status = "timeout_or_cancelled"`, nâng tổng tích lũy lên `$2,4475 / $3,50`).
  - Bản bổ sung phê duyệt (`cf65f62`): giữ nguyên toàn bộ `frozen-policy.json`, `live-queries-manifest.json` và `physics_predictions.json`, nâng trần ngân sách lên **`CAP_USD = 4,80` USD** và **`SHARD_TIMEOUT_SECONDS = 3.600` giây** (`reserved = 3.720 s` = `$0,76632`/shard) để chạy lại riêng miền `energy`.
  - Phase B `energy` lượt thử #2 hoàn tất (`a822f19`): [`ap-667kL9AWWmHMUjbx0CpL5l`](https://modal.com/apps/tlcn-group1/main/ap-667kL9AWWmHMUjbx0CpL5l) ([calls](live-energy.calls.json), [log](live-energy.log), [timing](live-energy-timing-summary.json)); `3` shard hoàn tất (`103 + 103 + 102 = 308` câu, `2.225` trang, `2.464` yêu cầu), tiêu tốn `8.447,83` L4-giây = `$1,7403` (`predictions_sha256` `72cfc497fa91585cd7433b1bdaeefdeace04256dc5e65091da0dabf8de800b38`).
  - Tổng hợp 9 bản ghi container trong [budget-ledger.json](budget-ledger.json): **`20.328,99` L4-giây = `$4,1878 / $4,8000` USD** (còn lại `$0,6122` USD, `active_reserved_usd = $0,0000` USD; tổng riêng 6 shard hoàn tất = `12.768,99` L4-giây = `$2,6304` USD).
  - Phase C (`a0dd4cb` → `0a29e73`): niêm phong trước mở nhãn rồi mở nhãn đúng một lần, tạo [verification.json](verification.json) và [hashes.json](hashes.json).
- **Lệnh kiểm chứng độc lập & tái lập tham số hóa (PowerShell):**

```powershell
$repoRoot = (git rev-parse --show-toplevel).Trim()
# Nếu đang đứng ở git worktree và .cache/ đặt ở main checkout khác, trỏ $dataRoot tới thư mục chứa .cache/
$dataRoot = $repoRoot
$task = "$repoRoot/docs/reports/tasks/qpaf-router-live-20261210"
$tmp = "$dataRoot/.cache/qpaf-router-live-20261210/repro-check"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

# 1. Xác minh toàn bộ 77 unit test (23 + 20 + 22 + 12) & 8 hạng mục kiểm chứng + SHA-256 manifest
#    (Mặc định chạy an toàn trên fresh clone; thêm `--require-local-cache --check-branch-base` khi có cache cục bộ)
python -W error -m unittest "$task/evidence/test_router.py" -v
python "$task/evidence/verify_bundle.py" --check-hashes
python "$task/evidence/verify_bundle.py" --check-hashes --require-local-cache --check-branch-base

# 2. Tái lập phân tích offline ($0 GPU) và đối chiếu mở lại live sealed predictions vào thư mục tạm $tmp
python "$task/evidence/router_engine.py" analyze-offline `
  --phase1-cache "$dataRoot/.cache/controlled-ablation-20261209" `
  --phase1-policy "$repoRoot/docs/reports/tasks/qpaf-controlled-ablation-20261209/evidence/frozen-policy.json" `
  --raw-scores "$dataRoot/.cache/m52-inputs/raw_scores.parquet" `
  --queries-json "$dataRoot/data/raw/vidoseek-e91a92b/vidoseek.json" `
  --ocr "$dataRoot/results/m2.6/RUN-QPAF-M2_6-FULL-OCR-001-20261019T135838Z-A01/output/resolved_pages.json" `
  --out "$tmp/offline-router-analysis-repro.json"

python "$task/evidence/router_engine.py" open `
  --physics-predictions "$dataRoot/.cache/qpaf-router-live-20261210/live/physics_predictions.json" `
  --energy-predictions "$dataRoot/.cache/qpaf-router-live-20261210/live/energy_predictions.json" `
  --seal "$task/evidence/live-predictions.seal.json" `
  --policy "$task/evidence/frozen-policy.json" `
  --manifest "$task/evidence/live-queries-manifest.json" `
  --qrels-cache-dir "$dataRoot/.cache/qpaf-router-live-20261210/live/_qrels_downloads" `
  --repo-root "$repoRoot" `
  --out "$tmp/live-results-repro.json"
```

- **Tài liệu liên quan:** [Báo cáo đầy đủ](../README.md) · [Biên nhận kiểm chứng](verification.json) · [Danh mục SHA-256](hashes.json)
