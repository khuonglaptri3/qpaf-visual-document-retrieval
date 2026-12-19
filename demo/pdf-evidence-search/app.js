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
const proposalTitle = byId("title").textContent;
const queryInput = byId("search-query");
const archiveQuestion = byId("archive-question");
const resultList = byId("results");
const status = byId("result-status");
const referenceStatus = byId("reference-status");
const message = byId("result-message");
const preview = byId("page-preview");
const previewMessage = byId("preview-message");
const caption = byId("preview-caption");
const sourceLink = byId("source-link");
const thumbnails = byId("thumbnails");
let mode;
let serial = 0;
let replayRecord;
let archiveSummary = "";
let config, personal = false, uploading = false;
let files = [];
const fileChanges = new BroadcastChannel("qpaf-uploads");
let fileRequest = 0;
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
  referenceStatus.replaceChildren();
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

async function refreshFiles() {
  if (!config || uploading) return;
  const request = ++fileRequest;
  try {
    const data = await jsonFrom("/api/uploads");
    if (request !== fileRequest || uploading) return;
    if (files.map(f => f.id).join() === data.files.map(f => f.id).join()) return;
    files = data.files;
    renderFiles();
    byId("upload-status").textContent = "";
    if (personal && mode === "search") {
      clearResults(files.length ? "Bộ tài liệu đã thay đổi. Bấm Tìm trang để cập nhật." : "Thêm PDF hoặc ảnh để bắt đầu.");
    }
  } catch {
    if (request === fileRequest && personal) byId("upload-status").textContent = "Không đồng bộ được tài liệu. Hãy kiểm tra máy chủ.";
  }
}

fileChanges.onmessage = refreshFiles;
window.addEventListener("focus", refreshFiles);

function selectScope(mine, runSearch = true) {
  if (!config || uploading) return;
  queries[Number(personal)] = queryInput.value;
  personal = mine;
  queryInput.value = queries[Number(mine)];
  byId("sample-scope").setAttribute("aria-pressed", String(!mine));
  byId("upload-scope").setAttribute("aria-pressed", String(mine));
  byId("upload-box").hidden = !mine;
  byId("search-examples").hidden = mine;
  updateTranslation();
  counts();
  clearResults(mine && !files.length ? "Thêm PDF hoặc ảnh để bắt đầu." : "Nhập câu hỏi để tìm trang.");
  if (runSearch && queryInput.value && (!mine || files.length)) search();
}

async function changeFiles(items, remove = false) {
  if (uploading || !items.length || mode !== "search" || !config) return;
  if (!personal) selectScope(true, false);
  fileRequest++;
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
      fileChanges.postMessage("changed");
    } catch (err) { errors.push(file.name + " · " + err.message); }
  }
  uploading = false;
  renderFiles();
  controls.forEach(el => el.disabled = false);
  notice.textContent = errors.join(" / ");
  clearResults(files.length ? "Đã sẵn sàng. Nhập câu hỏi để tìm trang." : "Thêm tệp để bắt đầu.");
  queryInput.focus();
  refreshFiles();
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
  selectedQuery[mode] = mode === "bge" ? config.bge_sample : config.samples[0].id;
  replay();
  byId(mode === "bge" ? "method-gate" : "method-f9").click();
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
  byId("viewer-title").textContent = hit ? "Trang " + hit.page : "Trang nguồn";
  if (hit?.correct) byId("viewer-title").append(correctBadge());
  byId("filmstrip").hidden = !hit;
  byId("zoom").hidden = true;
  if (!hit) {
    thumbnails.replaceChildren();
    preview.removeAttribute("src");
    caption.textContent = "Chọn một kết quả để xem.";
    previewMessage.textContent = "Ảnh trang sẽ hiển thị ở đây.";
    previewMessage.hidden = false;
    sourceLink.hidden = true;
    return;
  }
  for (const group of [resultList, thumbnails]) {
    group.querySelectorAll("button").forEach((item, index) => {
      item.setAttribute("aria-pressed", String(index === hit.rank - 1));
    });
  }
  byId("previous-hit").disabled = hit.rank === 1;
  byId("next-hit").disabled = hit.rank === thumbnails.children.length;
  caption.textContent = hit.title + (hit.document ? " · " + hit.document : "");
  sourceLink.querySelector("span").textContent = hit.image ? "Mở ảnh gốc" : "Mở PDF gốc";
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

byId("previous-hit").onclick = () => thumbnails.querySelector('[aria-pressed="true"]').previousElementSibling?.click();
byId("next-hit").onclick = () => thumbnails.querySelector('[aria-pressed="true"]').nextElementSibling?.click();
thumbnails.addEventListener("keydown", event => {
  if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
  event.preventDefault();
  const current = event.target.closest("button");
  const next = event.key === "ArrowLeft" ? current.previousElementSibling : current.nextElementSibling;
  next?.focus();
  next?.click();
});

preview.addEventListener("load", () => {
  preview.hidden = false;
  byId("zoom").hidden = false;
  previewMessage.hidden = true;
});
preview.addEventListener("error", () => {
  preview.hidden = true;
  previewMessage.hidden = false;
  previewMessage.textContent = "Ảnh trang không tải được. Bạn có thể mở tệp gốc.";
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

function correctBadge() {
  const badge = label("span", "correct-badge", "✓ Trang đúng");
  badge.title = "Trang được ViDoSeek gắn nhãn cho câu hỏi này (Ground Truth)";
  return badge;
}

function showReference(reference, hits) {
  referenceStatus.className = "run-status";
  if (reference === undefined && (mode !== "search" ||
      (!personal && questions.some(q => q.query === queryInput.value.trim())))) {
    referenceStatus.textContent = "Hãy khởi động lại máy chủ demo để nạp nhãn đối chiếu.";
    return;
  }
  if (!reference) {
    referenceStatus.textContent = "Chưa có nhãn đối chiếu";
    return;
  }
  const match = hits.find(hit => hit.correct);
  if (match) {
    referenceStatus.classList.add("matched");
    referenceStatus.textContent = "Trang đúng ở hạng " + match.rank + "/" + hits.length;
  } else {
    referenceStatus.classList.add("missed");
    const link = label("a", "", "Mở trang " + reference.page + " trong PDF gốc");
    link.href = reference.pdf_url;
    link.target = "_blank";
    link.rel = "noopener";
    referenceStatus.replaceChildren("Trang đúng không nằm trong Top 3 · ", link);
  }
}

function renderResults(hits, terms, reference, reranked = false) {
  if (mode !== "search" || !personal) {
    hits = hits.map(hit => ({...hit, title:catalogTitles.get(hit.document) || hit.title,
      correct:hit.page_id === reference?.page_id}));
  }
  showReference(reference, hits);
  resultList.replaceChildren();
  thumbnails.replaceChildren();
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
    const details = document.createElement("span");
    const meta = [];
    if (hit.ocr) meta.push("OCR");
    if (hit.bm25 !== undefined) {
      if (reranked) meta.push("BM25 #" + hit.before + " → BGE #" + hit.rank);
      else meta.push("Điểm BM25 " + hit.bm25.toLocaleString("vi-VN", {maximumFractionDigits: 2}));
    } else if (mode === "bge" && hit.page_id === replayRecord.arms.bge.hits[0].page_id) {
      const before = replayRecord.movement.before_rank;
      if (before !== 1) {
        meta.push("Hạng " + before + " → 1");
        button.classList.add("moved");
      }
    }
    const excerpt = label("span", "result-snippet", "");
    for (const part of hit.snippet.split(/([\p{L}\p{M}\p{N}_]+)/gu)) {
      excerpt.append(terms.includes(part.toLowerCase()) ? label("mark", "", part) : part);
    }
    const heading = label("span", "result-heading", "Trang " + hit.page);
    if (hit.correct) heading.append(correctBadge());
    if (meta.length) heading.append(label("span", "result-meta", meta.join("  ·  ")));
    details.append(heading,
      label("span", "result-title", hit.title), excerpt);
    button.append(label("span", "rank", String(hit.rank)), details);
    button.addEventListener("click", () => {
      showPreview(hit);
      if (window.matchMedia("(max-width:900px)").matches) byId("viewer-title").scrollIntoView({block:"start"});
    });
    row.appendChild(button);
    resultList.appendChild(row);
    const thumb = document.createElement("button");
    thumb.type = "button";
    thumb.setAttribute("aria-label", "Hạng " + hit.rank + ", trang " + hit.page + (hit.correct ? ", trang đúng" : ""));
    const image = new Image();
    image.alt = "";
    image.src = hit.preview_url;
    image.onerror = () => { image.hidden = true; };
    thumb.append(image, label("span", "", "Trang " + hit.page));
    thumb.onclick = () => showPreview(hit);
    thumbnails.append(thumb);
  }
  showPreview(hits[0]);
}

async function search() {
  if (mode !== "search" || uploading || (personal && !files.length)) return;
  const query = queryInput.value.trim();
  if (!query) return clearResults("Nhập câu hỏi hoặc từ khóa để tìm trang.");
  clearResults("Đang tìm trang phù hợp…");
  const request = ++serial;
  byId("search-submit").disabled = true;
  status.textContent = "Đang tìm bằng BM25…";
  const path = "/api/search?q=" + encodeURIComponent(query) + (personal ? "&scope=uploads" : "");
  const useBge = rerank.checked;
  try {
    let data = await jsonFrom(path);
    if (request !== serial) return;
    if (data.error) throw new Error(data.error);
    if (useBge && data.hits.length) {
      renderResults(data.hits, data.terms, data.reference);
      status.textContent = "Đang hiện BM25 · BGE đang xếp lại trên CPU…";
      try {
        data = await jsonFrom(path + "&rerank=1");
        if (request !== serial) return;
        if (data.error) throw new Error(data.error);
      } catch (error) {
        if (request === serial) status.textContent = "Đang hiện BM25 · " + error.message;
        return;
      }
    }
    status.textContent = data.hits.length + " trang · BM25" + (useBge && data.hits.length ? " → BGE (" + data.candidates + " trang)" : "")
      + (data.cached ? " · Đã dùng lại điểm BGE" : "") + " · " + number.format(data.elapsed_ms) + " ms";
    renderResults(data.hits, data.terms, data.reference, useBge);
  } catch (error) {
    if (request !== serial) return;
    clearResults(error.message);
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
  renderResults(data.hits, replayRecord.terms, replayRecord.reference);
}

async function replay() {
  if (mode === "search") return;
  const question = questions.find(item => item.id === selectedQuery[mode]);
  byId("current-question").textContent = question.query;
  clearResults("");
  const request = serial;
  for (const arm of methods.replay) byId("rank-" + arm).textContent = "";
  status.textContent = "Đang đọc kết quả đã lưu…";
  byId("replay-compare").textContent = "";
  replayRecord = undefined;
  try {
    const path = "/api/replay?id=" + encodeURIComponent(question.id)
      + (mode === "bge" ? "&comparison=bge" : "");
    const data = await jsonFrom(path);
    if (request !== serial) return;
    replayRecord = data;
    if (mode === "replay" && data.reference) {
      for (const arm of methods.replay) {
        const match = data.arms[arm].hits.find(hit => hit.page_id === data.reference.page_id);
        byId("rank-" + arm).textContent = match ? "Trang đúng ở hạng " + match.rank : "Trang đúng ngoài Top 3";
      }
    }
    renderReplay();
  } catch (error) {
    if (request !== serial) return;
    status.textContent = "";
    showMessage(error.message);
  }
}

function switchMode(next) {
  if (mode === next || !config || uploading) return;
  mode = next;
  counts();
  byId("proposal-label").hidden = mode !== "replay";
  byId("title").textContent = {search: "Tìm trang bằng chứng", bge: "BGE thay đổi thứ hạng ra sao?", replay: proposalTitle}[mode];
  byId("intro-copy").textContent = {
    search: "Chỉ dùng 1 kênh truy xuất là BM25. Khi bật BGE, hệ thống xếp lại tối đa 8 trang đầu (top-k = 8). Chọn 1 trong 3 kết quả tốt nhất để xem trang gốc.",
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
  byId("rerank-label").hidden = mode !== "search" || !config.reranker;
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
    replay();
  } else if (queryInput.value.trim() && (!personal || files.length)) {
    search();
  } else {
    clearResults(personal && !files.length ? "Thêm tệp để bắt đầu." : "Nhập câu hỏi để tìm trang.");
  }
}

searchForm.addEventListener("submit", event => { event.preventDefault(); search(); });
queryInput.addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    searchForm.requestSubmit();
  }
});
queryInput.addEventListener("input", () => {
  updateTranslation();
  clearResults(queryInput.value.trim() ? "Bấm Tìm trang để xem kết quả." : "Nhập câu hỏi hoặc từ khóa để tìm trang.");
});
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

const questionPicker = byId("question-picker");
const documentPicker = byId("document-picker");
const questionFilter = byId("question-filter");
const documentFilter = byId("document-filter");
const documents = JSON.parse(byId("vidoseek-documents").textContent)
  .sort((a, b) => a.title.localeCompare(b.title, "en"));
const catalogTitles = new Map(documents.map(doc => [doc.id.slice(0, 8), doc.title]));
const translations = JSON.parse(byId("question-translations").textContent);
const suggestions = [
  {query:"What is the annual revenue of Healthfirst?", vi:"Doanh thu hằng năm của Healthfirst là bao nhiêu?"},
  {query:"How many members does Healthfirst have?", vi:"Healthfirst có bao nhiêu thành viên?"},
  {query:"What is Ahlstrom's annual net sales growth target?", vi:"Mục tiêu tăng trưởng doanh thu thuần hằng năm của Ahlstrom là bao nhiêu?"},
  {query:"What is the target ROCE for Ahlstrom?", vi:"Mục tiêu tỷ suất sinh lời trên vốn sử dụng (ROCE) của Ahlstrom là bao nhiêu?"},
  {query:"What was the H2 cost in SoA2016?", vi:"Theo cột SoA2016, chi phí hydro là bao nhiêu?"}
];
const shortcuts = [
  {name:"Kế hoạch Ahlstrom", query:"Ahlstrom growth", vi:"Tăng trưởng của Ahlstrom"},
  {name:"Chi phí hydro", query:"H2 cost SoA2016", vi:"Chi phí hydro trong cột SoA2016"},
  {name:"Doanh thu Healthfirst", query:"Healthfirst annual revenue", vi:"Doanh thu hằng năm của Healthfirst"}
];
let questions = [];
let currentDocument, currentPage;

function updateTranslation() {
  const sample = [...shortcuts, ...suggestions, ...questions].find(q => q.query === queryInput.value.trim());
  const note = byId("question-vi");
  note.hidden = personal || !sample;
  note.textContent = sample && !personal ? "Tiếng Việt · " + sample.vi : "";
}

function useQuestion(sample) {
  if (questionPicker.open) questionPicker.close();
  if (documentPicker.open) documentPicker.close();
  if (mode !== "search") {
    selectedQuery[mode] = sample.id;
    return replay();
  }
  queryInput.value = sample.query;
  updateTranslation();
  search();
}

function normalized(value) {
  return value.toLowerCase().normalize("NFD").replace(/\p{M}/gu, "").replaceAll("đ", "d").trim();
}

function questionButton(sample) {
  const button = label("button", "picker-item", "");
  button.type = "button";
  if (mode !== "search" && sample.id === selectedQuery[mode]) button.setAttribute("aria-current", "true");
  const english = label("span", "", sample.query);
  english.lang = "en";
  button.append(english, label("span", "quiet", sample.vi));
  button.onclick = () => useQuestion(sample);
  return button;
}

function showQuestions() {
  const list = byId("question-list");
  const term = normalized(questionFilter.value);
  list.replaceChildren();
  let count = 0;
  const groups = mode === "search"
    ? [["Gợi ý để bắt đầu · Chưa có nhãn", suggestions], ["ViDoSeek · TEST-172", questions]]
    : [
        ["Đang chọn", questions.filter(q => q.id === selectedQuery[mode])],
        ["Câu mẫu", questions.filter(q => q.example && q.id !== selectedQuery[mode])],
        ["Các câu TEST-172 khác", questions.filter(q => !q.example && q.id !== selectedQuery[mode])]
      ];
  for (const [title, items] of groups) {
    const matches = items.filter(q => normalized(q.query + " " + q.vi).includes(term));
    if (!matches.length) continue;
    count += matches.length;
    list.append(label("h3", "", title), ...matches.map(questionButton));
  }
  list.scrollTop = 0;
  byId("question-count").textContent = count ? count + " câu hỏi" : "Không có câu phù hợp. Hãy thử từ khóa khác.";
}

byId("choose-question").onclick = archiveQuestion.onclick = () => {
  byId("question-heading").textContent = mode === "search" ? "Câu hỏi mẫu ViDoSeek" : "Chọn câu hỏi trong TEST-172";
  byId("question-help").hidden = mode !== "search";
  questionFilter.value = "";
  showQuestions();
  questionPicker.showModal();
};
questionFilter.oninput = showQuestions;
byId("random-question").onclick = () => {
  const pool = questions.filter(q => q.query !== queryInput.value.trim());
  useQuestion(pool[Math.floor(Math.random() * pool.length)]);
};

function showDocumentPage(page) {
  currentPage = page;
  const {id, pages, title} = currentDocument;
  byId("catalog-page").textContent = "Trang " + page + " / " + pages;
  byId("prev-page").disabled = page === 1;
  byId("next-page").disabled = page === pages;
  byId("catalog-pdf").href = "/pdf/" + id + "#page=" + page;
  const image = byId("catalog-preview");
  image.alt = title + " · Trang " + page;
  byId("catalog-error").hidden = true;
  image.hidden = false;
  image.src = "/page/" + id + "_page_" + String(page).padStart(4, "0");
}

byId("catalog-preview").onerror = () => {
  byId("catalog-preview").hidden = true;
  byId("catalog-error").hidden = false;
};
byId("prev-page").onclick = () => showDocumentPage(currentPage - 1);
byId("next-page").onclick = () => showDocumentPage(currentPage + 1);

function selectDocument(doc, button) {
  byId("document-list").querySelector('[aria-pressed="true"]')?.setAttribute("aria-pressed", "false");
  button.setAttribute("aria-pressed", "true");
  currentDocument = doc;
  byId("catalog-title").textContent = doc.title;
  showDocumentPage(1);
  const related = byId("catalog-questions");
  related.replaceChildren();
  const matches = doc.questions;
  if (matches.length) {
    related.append(label("h3", "", "Thử câu hỏi này trên toàn kho"), ...matches.map(questionButton));
  }
}

function showDocuments() {
  const term = normalized(documentFilter.value);
  const list = byId("document-list");
  list.replaceChildren();
  const matches = documents.filter(doc => doc.filterText.includes(term));
  for (const doc of matches) {
    const button = label("button", "picker-item", doc.title);
    button.type = "button";
    button.setAttribute("aria-pressed", "false");
    button.append(label("span", "quiet", doc.pages + " trang · " + doc.id.slice(0, 8)));
    button.onclick = () => selectDocument(doc, button);
    list.append(button);
  }
  list.scrollTop = 0;
  byId("catalog-count").textContent = matches.length
    ? matches.length + " / " + documents.length + " tài liệu" : "Không có tài liệu phù hợp.";
  byId("catalog-reader").hidden = !matches.length;
  if (matches.length) selectDocument(matches[0], list.firstElementChild);
}

byId("browse-documents").onclick = () => {
  documentFilter.value = "";
  showDocuments();
  documentPicker.showModal();
};
documentFilter.oninput = showDocuments;

async function initialize() {
  try {
    config = await jsonFrom("/api/config");
    files = config.uploads || [];
    renderFiles();
    selectedQuery.replay = config.samples[0].id;
    renderFusionMetrics(config.historical);
    if (config.bge_metrics) {
      selectedQuery.bge = config.bge_sample;
      renderBgeMetrics(config.bge_metrics);
    } else {
      byId("bge-mode").hidden = true;
    }
    byId("page-count").textContent = number.format(config.pages);
    byId("document-count").textContent = number.format(config.documents);
    archiveSummary = " Hai cấu hình chọn trang đầu khác nhau ở " + config.top1_differences + "/"
      + config.archive_queries + " câu.";
    const exampleIds = new Set(config.samples.map(sample => sample.id));
    exampleIds.add(config.bge_sample);
    questions = config.archive.map(item => ({...item, vi:translations[item.id], example:exampleIds.has(item.id)}));
    for (const doc of documents) {
      doc.questions = questions.filter(q => q.id.startsWith(doc.id + "_"));
      doc.filterText = normalized([doc.title, doc.id, ...doc.questions.map(q => q.query + " " + q.vi)].join(" "));
    }
    byId("search-examples").hidden = false;
    byId("quick-search").append(label("span", "quiet", "Thử nhanh"));
    for (const sample of shortcuts) {
      const button = label("button", "", sample.name);
      button.type = "button";
      button.title = sample.query;
      button.addEventListener("click", () => useQuestion(sample));
      byId("quick-search").appendChild(button);
    }
    if (!queryInput.value) queryInput.value = "Healthfirst annual revenue";
    updateTranslation();
    archiveQuestion.disabled = false;
    byId("reset-example").disabled = false;
    switchMode("replay");
  } catch (error) {
    showMessage(error.message);
  }
}

initialize();
