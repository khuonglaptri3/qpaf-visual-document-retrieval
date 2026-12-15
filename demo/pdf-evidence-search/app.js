"use strict";

const byId = id => document.getElementById(id);
const number = new Intl.NumberFormat("vi-VN", { maximumFractionDigits: 0 });
const ndcgFormat = new Intl.NumberFormat("vi-VN", { minimumFractionDigits: 4, maximumFractionDigits: 4 });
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
  if (!hit) {
    preview.removeAttribute("src");
    caption.textContent = "Chọn một kết quả để xem.";
    previewMessage.textContent = "Ảnh trang sẽ hiển thị ở đây.";
    previewMessage.hidden = false;
    sourceLink.hidden = true;
    return;
  }
  caption.textContent = hit.title + " · Trang " + hit.page;
  caption.title = caption.textContent;
  sourceLink.href = hit.pdf_url;
  sourceLink.hidden = false;
  previewMessage.textContent = "Đang mở ảnh trang…";
  previewMessage.hidden = false;
  preview.alt = "Trang " + hit.page + " của " + hit.title;
  if (preview.getAttribute("src") === hit.preview_url && preview.complete && preview.naturalWidth) {
    preview.hidden = false;
    previewMessage.hidden = true;
  } else {
    preview.src = hit.preview_url;
  }
}

preview.addEventListener("load", () => {
  preview.hidden = false;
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

function renderResults(hits) {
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
    details.append(label("span", "result-title", hit.title),
      label("span", "result-meta", "Trang " + hit.page + " · " + hit.document),
      label("span", "result-snippet", hit.snippet));
    button.append(label("span", "rank", String(hit.rank)), details);
    button.addEventListener("click", () => {
      for (const item of resultList.querySelectorAll("button")) {
        item.setAttribute("aria-pressed", String(item === button));
      }
      showPreview(hit);
    });
    row.appendChild(button);
    resultList.appendChild(row);
  }
  showPreview(hits[0]);
}

async function search() {
  if (mode !== "search") return;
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
  const request = ++serial;
  byId("search-submit").disabled = true;
  status.textContent = "Đang tìm bằng BM25…";
  showMessage("");
  try {
    const data = await jsonFrom("/api/search?q=" + encodeURIComponent(query));
    if (request !== serial) return;
    status.textContent = data.hits.length + " trang · BM25 · " + number.format(data.elapsed_ms) + " ms";
    renderResults(data.hits);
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
    const name = method === "f9" ? "F9 (λ = 0,9)" : "F7 (λ = 0,8)";
    status.textContent = prefix + name + " · " + number.format(data.latency_ms) + " ms trên L4";
    const sharedFirst = replayRecord.arms.f9.hits[0].page_id === replayRecord.arms.f7.hits[0].page_id;
    comparison.textContent = (sharedFirst ? "Hai cấu hình cùng trang hạng 1."
      : "Hai cấu hình chọn trang hạng 1 khác nhau.") + archiveSummary;
  }
  renderResults(data.hits);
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
  if (mode === next) return;
  if (mode !== "search" && archiveQuestion.value) selectedQuery[mode] = archiveQuestion.value;
  mode = next;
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
  status.textContent = "";
  resultList.replaceChildren();
  showPreview(null);
  showMessage("");
  if (mode !== "search") {
    if (selectedQuery[mode]) archiveQuestion.value = selectedQuery[mode];
    replay();
  } else if (queryInput.value.trim()) {
    search();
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

function renderBgeMetrics(metrics) {
  for (const [arm, title] of [["gate", "Trước rerank"], ["bge", "QPAF + BGE"], ["qwen", "QPAF + Qwen4B"]]) {
    const data = metrics[arm];
    const row = document.createElement("tr");
    const heading = label("th", "", title);
    heading.scope = "row";
    row.append(heading, label("td", "", ndcgFormat.format(data.ndcg)),
      label("td", "", recallFormat.format(data.recall1)),
      label("td", "", recallFormat.format(data.recall3)),
      label("td", "", data.rerank_ms === null ? "—" : number.format(data.rerank_ms) + " ms"));
    byId("bge-metric-rows").appendChild(row);
  }
}

async function initialize() {
  try {
    const config = await jsonFrom("/api/config");
    selectedQuery.replay = config.samples[0].id;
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
    for (const sample of config.samples.slice(0, 3)) {
      const button = label("button", "", sample.query);
      button.type = "button";
      button.title = sample.query;
      button.addEventListener("click", () => { queryInput.value = sample.query; search(); });
      byId("search-examples").appendChild(button);
    }
    if (mode !== "search") {
      archiveQuestion.value = selectedQuery[mode];
      await replay();
    } else {
      if (!queryInput.value) queryInput.value = config.samples[0].query;
      if (!serial) await search();
    }
  } catch (error) {
    showMessage(error.message);
  }
}

initialize();
