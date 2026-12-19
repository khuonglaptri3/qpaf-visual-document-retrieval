"use strict";

const byId = id => document.getElementById(id);
const number = new Intl.NumberFormat("vi-VN", { maximumFractionDigits: 0 });
const scoreFormat = new Intl.NumberFormat("vi-VN", { minimumFractionDigits: 4, maximumFractionDigits: 4 });
const msFormat = new Intl.NumberFormat("vi-VN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const costFormat = new Intl.NumberFormat("vi-VN", { minimumFractionDigits: 3, maximumFractionDigits: 3 });
const recallFormat = new Intl.NumberFormat("vi-VN", { style: "percent", minimumFractionDigits: 2, maximumFractionDigits: 2 });
const modes = ["search", "bge", "replay"];
const methods = { replay: ["f9", "f7"], bge: ["gate", "bge"] };
const selectedMethod = { replay: "f9", bge: "gate" };
const selectedQuery = {};
const searchForm = byId("search-form");
const queryInput = byId("search-query");
const archiveQuestion = byId("archive-question");
const resultList = byId("results");
const status = byId("result-status");
const message = byId("result-message");
const preview = byId("page-preview");
const previewMessage = byId("preview-message");
const caption = byId("preview-caption");
const sourceLink = byId("source-link");
let mode = "search";
let serial = 0;
let replayRecord;
let archiveSummary = "";
let config, personal = false, uploading = false;
let files = [];
const queries = ["", ""];
const rerank = byId("rerank");

function counts() {
  const mine = mode === "search" && personal;
  byId("page-count").textContent = number.format(mine ? files.reduce((n, f) => n + f.pages, 0) : config.pages);
  byId("document-count").textContent = number.format(mine ? files.length : config.documents);
}

function clearResults(text) {
  serial++;
  resultList.replaceChildren();
  showPreview(null);
  status.textContent = "";
  showMessage(text);
  byId("search-submit").disabled = uploading || (personal && !files.length);
}

function renderFiles() {
  const list = byId("file-list");
  list.replaceChildren();
  for (const f of files) {
    const row = label("span", "file", f.name + " · " + f.pages + " trang" + (f.ocr ? " · OCR " + f.ocr : ""));
    const remove = label("button", "", "×");
    remove.type = "button";
    remove.disabled = uploading;
    remove.setAttribute("aria-label", "Gỡ " + f.name);
    remove.onclick = () => changeFiles([f], true);
    row.append(remove);
    list.append(row);
  }
  counts();
}

function selectScope(mine) {
  if (!config || uploading) return;
  queries[Number(personal)] = queryInput.value;
  personal = mine;
  queryInput.value = queries[Number(mine)];
  byId("sample-scope").setAttribute("aria-pressed", String(!mine));
  byId("upload-scope").setAttribute("aria-pressed", String(mine));
  byId("upload-box").hidden = !mine;
  byId("search-examples").hidden = mine;
  counts();
  clearResults(mine && !files.length ? "Thêm PDF hoặc ảnh để bắt đầu." : "Nhập câu hỏi để tìm trang.");
  if (queryInput.value && (!mine || files.length)) search();
}

async function changeFiles(items, remove = false) {
  if (uploading || !items.length || mode !== "search" || !config) return;
  if (!personal) selectScope(true);
  uploading = true;
  clearResults("Đang cập nhật tài liệu…");
  const notice = byId("upload-status");
  const errors = [];
  const controls = document.querySelectorAll(".tools button, .mode-button, #search-query, #rerank");
  controls.forEach(el => el.disabled = true);
  renderFiles();
  for (const [i, file] of items.entries()) {
    notice.textContent = (remove ? "Đang gỡ " : "Đang đọc " + (i + 1) + "/" + items.length + " · ") + file.name + "…";
    try {
      if (!remove && (!file.size || file.size > 64 * 1024 * 1024)) throw new Error("Tệp trống hoặc vượt 64 MB.");
      const response = await fetch(remove ? "/api/remove/" + file.id : "/api/upload", {
        method: "POST", body: remove ? null : file,
        headers: {"X-Demo": "local", "X-Filename": encodeURIComponent(file.name)}});
      if (!response.ok) throw new Error("Không cập nhật được tệp.");
      const data = await response.json();
      if (data.error) throw new Error(data.error);
      files = data.files;
      renderFiles();
    } catch (err) { errors.push(file.name + " · " + err.message); }
  }
  uploading = false;
  renderFiles();
  controls.forEach(el => el.disabled = false);
  notice.textContent = errors.join(" / ");
  clearResults(files.length ? "Đã sẵn sàng. Nhập câu hỏi để tìm trang." : "Thêm tệp để bắt đầu.");
  queryInput.focus();
}

byId("sample-scope").onclick = () => selectScope(false);
byId("upload-scope").onclick = () => selectScope(true);
byId("add-files").onclick = () => byId("files").click();
byId("files").onchange = event => {
  changeFiles(Array.from(event.target.files));
  event.target.value = "";
};
searchForm.ondragover = event => { event.preventDefault(); searchForm.classList.add("drag"); };
searchForm.ondragleave = () => searchForm.classList.remove("drag");
searchForm.ondrop = event => {
  event.preventDefault();
  searchForm.classList.remove("drag");
  changeFiles(Array.from(event.dataTransfer.files));
};
rerank.onchange = () => { if (queryInput.value) search(); };
byId("reset-example").onclick = () => {
  archiveQuestion.value = mode === "bge" ? config.bge_sample : config.samples[0].id;
  byId(mode === "bge" ? "method-gate" : "method-f9").click();
  replay();
};

async function jsonFrom(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error("Không đọc được kết quả.");
  return response.json();
}

function showMessage(text) {
  message.textContent = text;
  message.hidden = !text;
}

function showPreview(hit) {
  preview.hidden = true;
  byId("viewer-title").textContent = hit ? "Hạng " + hit.rank + "  ·  Trang " + hit.page : "Trang nguồn";
  byId("zoom").hidden = true;
  if (!hit) {
    preview.removeAttribute("src");
    caption.textContent = "Chọn một kết quả để xem.";
    previewMessage.textContent = "Ảnh trang sẽ hiển thị ở đây.";
    previewMessage.hidden = false;
    sourceLink.hidden = true;
    return;
  }
  caption.textContent = hit.title;
  sourceLink.textContent = hit.image ? "Mở ảnh gốc ↗" : "Mở PDF gốc ↗";
  caption.title = caption.textContent;
  sourceLink.href = hit.pdf_url;
  sourceLink.hidden = false;
  previewMessage.textContent = "Đang mở ảnh trang…";
  previewMessage.hidden = false;
  preview.alt = "Trang " + hit.page + " của " + hit.title;
  if (preview.getAttribute("src") === hit.preview_url && preview.complete && preview.naturalWidth) {
    preview.hidden = false;
    byId("zoom").hidden = false;
    previewMessage.hidden = true;
  } else {
    preview.src = hit.preview_url;
  }
}

preview.addEventListener("load", () => {
  preview.hidden = false;
  byId("zoom").hidden = false;
  previewMessage.hidden = true;
});
preview.addEventListener("error", () => {
  preview.hidden = true;
  previewMessage.hidden = false;
  previewMessage.textContent = "Ảnh trang không tải được. Bạn có thể mở PDF gốc.";
});

function label(tag, className, text) {
  const element = document.createElement(tag);
  element.className = className;
  element.textContent = text;
  return element;
}

byId("zoom").onclick = preview.onclick = () => {
  byId("large-preview").src = preview.src;
  byId("large-preview").alt = preview.alt;
  byId("zoom-title").textContent = preview.alt;
  byId("zoom-dialog").showModal();
  byId("zoom-dialog").scrollTop = 0;
};

function renderResults(hits, terms = []) {
  resultList.replaceChildren();
  if (!hits.length) {
    showMessage("Không tìm thấy trang phù hợp");
    showPreview(null);
    return;
  }
  showMessage("");
  for (const hit of hits) {
    const row = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.className = "result-button";
    button.dataset.pageResult = hit.page_id;
    button.setAttribute("aria-pressed", String(hit.rank === 1));
    const details = document.createElement("span");
    const meta = ["Trang " + hit.page];
    if (hit.ocr) meta.push("OCR");
    if (hit.bm25 !== undefined) {
      if (rerank.checked) meta.push("BM25 #" + hit.before + " → BGE #" + hit.rank);
      else meta.push("Điểm BM25 " + hit.bm25.toLocaleString("vi-VN", {maximumFractionDigits: 2}));
    } else if (mode === "bge" && hit.page_id === replayRecord.arms.bge.hits[0].page_id) {
      const before = replayRecord.movement.before_rank;
      if (before !== 1) {
        meta.push("Hạng " + before + " → 1");
        button.classList.add("moved");
      }
    }
    if (hit.document && !hit.title.includes(hit.document)) meta.push("Mã " + hit.document);
    const excerpt = label("span", "result-snippet", "");
    for (const part of hit.snippet.split(/([\p{L}\p{M}\p{N}_]+)/gu)) {
      excerpt.append(terms.includes(part.toLowerCase()) ? label("mark", "", part) : part);
    }
    details.append(label("span", "result-meta", meta.join("  ·  ")),
      label("span", "result-title", hit.title), excerpt);
    button.append(label("span", "rank", String(hit.rank)), details);
    button.addEventListener("click", () => {
      for (const item of resultList.querySelectorAll("button")) {
        item.setAttribute("aria-pressed", String(item === button));
      }
      showPreview(hit);
      if (window.matchMedia("(max-width:780px)").matches) byId("viewer-title").scrollIntoView({block:"start"});
    });
    row.appendChild(button);
    resultList.appendChild(row);
  }
  showPreview(hits[0]);
}

async function search() {
  if (mode !== "search" || uploading || (personal && !files.length)) return;
  const query = queryInput.value.trim();
  if (!query) {
    serial++;
    byId("search-submit").disabled = false;
    resultList.replaceChildren();
    showPreview(null);
    status.textContent = "";
    showMessage("Nhập câu hỏi hoặc từ khóa để tìm trang.");
    return;
  }
  clearResults("Đang tìm trang phù hợp…");
  const request = ++serial;
  byId("search-submit").disabled = true;
  status.textContent = rerank.checked ? "BM25 → BGE · Đang xếp hạng trên CPU…" : "Đang tìm bằng BM25…";
  try {
    const data = await jsonFrom("/api/search?q=" + encodeURIComponent(query)
      + (personal ? "&scope=uploads" : "") + (rerank.checked ? "&rerank=1" : ""));
    if (request !== serial) return;
    if (data.error) throw new Error(data.error);
    status.textContent = data.hits.length + " trang · BM25" + (rerank.checked ? " → BGE (" + data.candidates + " trang)" : "")
      + " · " + number.format(data.elapsed_ms) + " ms";
    renderResults(data.hits, data.terms);
  } catch (error) {
    if (request !== serial) return;
    resultList.replaceChildren();
    showPreview(null);
    status.textContent = "";
    showMessage(error.message);
  } finally {
    if (request === serial) byId("search-submit").disabled = false;
  }
}

function renderReplay() {
  if (mode === "search" || !replayRecord) return;
  const method = selectedMethod[mode];
  const data = replayRecord.arms[method];
  const prefix = "Kết quả đã lưu · TEST-172 hậu nghiệm · ";
  const comparison = byId("replay-compare");
  if (mode === "bge") {
    status.textContent = prefix + (method === "gate" ? "QPAF trước rerank" : "QPAF + BGE (λ = 0,5)");
    const { page, before_rank: before, relevant } = replayRecord.movement;
    const subject = relevant ? "Trang bằng chứng " + page : "Trang " + page + " được BGE xếp đầu";
    comparison.textContent = before === 1
      ? "Cả hai cấu hình xếp cùng trang ở hạng 1."
      : subject + " · từ hạng " + before + " lên hạng 1.";
  } else {
    const name = method === "f9" ? "F9 · Trọng số Qwen λ = 0,9" : "F7 · Trọng số Qwen λ = 0,8";
    status.textContent = prefix + name + (data.latency_ms == null ? " · Tập ứng viên 02/11/2026" : " · " + number.format(data.latency_ms) + " ms trên L4");
    const sharedFirst = replayRecord.arms.f9.hits[0].page_id === replayRecord.arms.f7.hits[0].page_id;
    comparison.textContent = (sharedFirst ? "Hai cấu hình cùng trang hạng 1."
      : "Hạng 1 · F9 chọn trang " + replayRecord.arms.f9.hits[0].page
        + " / F7 chọn trang " + replayRecord.arms.f7.hits[0].page + ".") + archiveSummary;
  }
  renderResults(data.hits, replayRecord.terms);
}

async function replay() {
  if (mode === "search" || !archiveQuestion.value) return;
  const request = ++serial;
  status.textContent = "Đang đọc kết quả đã lưu…";
  byId("replay-compare").textContent = "";
  replayRecord = undefined;
  resultList.replaceChildren();
  showPreview(null);
  showMessage("");
  try {
    const path = "/api/replay?id=" + encodeURIComponent(archiveQuestion.value)
      + (mode === "bge" ? "&comparison=bge" : "");
    const data = await jsonFrom(path);
    if (request !== serial) return;
    replayRecord = data;
    renderReplay();
  } catch (error) {
    if (request !== serial) return;
    status.textContent = "";
    showMessage(error.message);
  }
}

function switchMode(next) {
  if (mode === next || !config || uploading) return;
  if (mode !== "search" && archiveQuestion.value) selectedQuery[mode] = archiveQuestion.value;
  mode = next;
  counts();
  byId("title").textContent = {search: "Tìm trang bằng chứng", bge: "BGE thay đổi thứ hạng ra sao?", replay: "So sánh F9 và F7"}[mode];
  byId("intro-copy").textContent = {
    search: "Tìm trực tiếp bằng BM25. Chọn một kết quả để xem trang gốc.",
    bge: "QPAF chọn 20 trang. BGE xếp lại 20 trang đó. Chọn hai nút bên dưới để so sánh.",
    replay: "F9 dùng QPAF, phương pháp nhóm đề xuất để điều chỉnh trọng số theo từng cặp câu hỏi và trang. "
      + "F7 là cấu hình đối chứng dùng trọng số cố định. "
      + "Cả hai kết hợp điểm từ khóa (BM25), ngữ nghĩa (Dense) và hình ảnh (Visual). "
      + "Mỗi cấu hình tự chọn 20 trang để Qwen3-Reranker-4B xếp hạng lại."
  }[mode];
  serial++;
  byId("search-submit").disabled = false;
  for (const item of modes) {
    byId(item + "-mode").setAttribute("aria-pressed", String(mode === item));
  }
  searchForm.hidden = mode !== "search";
  byId("replay-form").hidden = mode === "search";
  byId("bge-arms").hidden = mode !== "bge";
  byId("fusion-arms").hidden = mode !== "replay";
  byId("bge-metrics").hidden = mode !== "bge";
  byId("fusion-metrics").hidden = mode !== "replay";
  status.textContent = "";
  resultList.replaceChildren();
  showPreview(null);
  showMessage("");
  if (mode !== "search") {
    if (selectedQuery[mode]) archiveQuestion.value = selectedQuery[mode];
    replay();
  } else if (queryInput.value.trim() && (!personal || files.length)) {
    search();
  } else {
    clearResults(personal && !files.length ? "Thêm tệp để bắt đầu." : "Nhập câu hỏi để tìm trang.");
  }
}

searchForm.addEventListener("submit", event => { event.preventDefault(); search(); });
archiveQuestion.addEventListener("change", replay);
for (const item of modes) {
  byId(item + "-mode").addEventListener("click", () => switchMode(item));
}
for (const [comparison, arms] of Object.entries(methods)) {
  for (const name of arms) {
    byId("method-" + name).addEventListener("click", () => {
      selectedMethod[comparison] = name;
      for (const arm of arms) {
        byId("method-" + arm).setAttribute("aria-pressed", String(arm === name));
      }
      renderReplay();
    });
  }
}

function metricTable(id, columns, rows) {
  const table = byId(id);
  const head = table.createTHead().insertRow();
  for (const title of ["Chỉ số", ...columns.map(column => column.name)]) {
    const cell = label("th", "", title);
    cell.scope = "col";
    head.append(cell);
  }
  const body = table.createTBody();
  for (const [title, key, formatter] of rows) {
    const row = body.insertRow();
    const cell = label("th", "", title);
    cell.scope = "row";
    row.append(cell);
    for (const column of columns) {
      const value = column[key];
      row.insertCell().textContent = value == null ? "—" : formatter(value);
    }
  }
}

// TEST-172 aggregates from the report sources in README.md. The three preview
// pages alone cannot reproduce metrics at ranks 10 and 20.
const ndcgRow = ["nDCG@10", "ndcg", scoreFormat.format];
const recallRows = [
  ["Recall@1", "recall1", recallFormat.format],
  ["Recall@3", "recall3", recallFormat.format]
];

function renderBgeMetrics(metrics) {
  const columns = [
    {name: "QPAF", ...metrics.gate, mrr: 0.7776, recall10: 0.9709, p50: null, p95: null},
    {name: "+ BGE", ...metrics.bge, mrr: 0.8254, recall10: 0.9767, p50: 146, p95: 274},
    {name: "+ Qwen4B", ...metrics.qwen, mrr: 0.8723, recall10: 0.9709, p50: 2032, p95: 3464}
  ];
  // Mean ms per query equals GPU seconds per 1,000 queries for this sequential run.
  for (const item of columns) item.cost = item.rerank_ms === null ? 0 : item.rerank_ms * 0.000206;
  metricTable("bge-quality", columns, [
    ndcgRow, ["MRR@10", "mrr", scoreFormat.format],
    ...recallRows, ["Recall@10", "recall10", recallFormat.format]
  ]);
  metricTable("bge-cost", columns, [
    ["Trung bình (ms)", "rerank_ms", number.format],
    ["p50 (ms)", "p50", number.format],
    ["p95 (ms)", "p95", number.format],
    ["USD / 1.000 câu", "cost", value => value === 0 ? "0" : costFormat.format(value)]
  ]);
}

function renderFusionMetrics(historical) {
  // The online run is a reference when the local replay uses the Nov 2 archive.
  metricTable("online-scores", [
    {name: "F9 · QPAF", ndcg: 0.8928, recall1: 0.8081, recall3: 0.9244, recall20: 0.9767, mean: 2319.86},
    {name: "F7 · Static", ndcg: 0.8926, recall1: 0.7965, recall3: 0.9360, recall20: 0.9767, mean: 2205.02}
  ], [ndcgRow, ...recallRows, ["Recall@20", "recall20", recallFormat.format], ["Trung bình (ms/câu)", "mean", msFormat.format]]);
  if (historical) {
    byId("historical-note").hidden = false;
    byId("historical-scores").hidden = false;
    metricTable("historical-scores", [
      {name: "F9 · QPAF", ndcg: 0.8980, recall1: 0.8198, recall3: 0.9244},
      {name: "F7 · Static", ndcg: 0.8951, recall1: 0.8023, recall3: 0.9302}
    ], [ndcgRow, ...recallRows]);
  }
}

async function initialize() {
  try {
    config = await jsonFrom("/api/config");
    files = config.uploads || [];
    byId("rerank-label").hidden = !config.reranker;
    renderFiles();
    selectedQuery.replay = config.samples[0].id;
    renderFusionMetrics(config.historical);
    if (config.bge_metrics) {
      selectedQuery.bge = config.bge_sample;
      renderBgeMetrics(config.bge_metrics);
    } else {
      byId("bge-mode").hidden = true;
      if (mode === "bge") switchMode("search");
    }
    byId("page-count").textContent = number.format(config.pages);
    byId("document-count").textContent = number.format(config.documents);
    archiveSummary = " " + config.top1_differences + "/"
      + config.archive_queries + " câu TEST-172 khác trang đầu.";
    const examples = document.createElement("optgroup");
    examples.label = "Câu mẫu";
    const others = document.createElement("optgroup");
    others.label = "Các câu TEST-172 khác";
    const exampleIds = new Set(config.samples.map(sample => sample.id));
    for (const item of config.archive) {
      const option = document.createElement("option");
      option.value = item.id;
      option.textContent = item.query;
      (exampleIds.has(item.id) ? examples : others).appendChild(option);
    }
    archiveQuestion.append(examples, others);
    byId("search-examples").append(label("span", "quiet", "Thử nhanh"));
    for (const sample of [{name:"Kế hoạch Ahlstrom", query:"Ahlstrom growth"},
      {name:"Chi phí hydro", query:"hydrogen cost 2016 NOVEL MEGASTACK"},
      {name:"Doanh thu Healthfirst", query:"Healthfirst annual revenue"}]) {
      const button = label("button", "", sample.name);
      button.type = "button";
      button.title = sample.query;
      button.addEventListener("click", () => { queryInput.value = sample.query; search(); });
      byId("search-examples").appendChild(button);
    }
    if (mode !== "search") {
      archiveQuestion.value = selectedQuery[mode];
      await replay();
    } else {
      if (!queryInput.value) queryInput.value = "Healthfirst annual revenue";
      if (!serial) await search();
    }
  } catch (error) {
    showMessage(error.message);
  }
}

initialize();
