"use strict";

const assert = require("node:assert/strict");
const path = require("node:path");
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || "playwright");

async function main() {
  const url = process.env.DEMO_URL || "http://127.0.0.1:8765/";
  const browser = await chromium.launch({
    executablePath: process.env.BROWSER_PATH || (process.platform === "win32"
      ? "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe" : undefined),
    headless: true
  });
  const page = await browser.newPage({ baseURL: url, viewport: { width: 1440, height: 1050 } });
  const pageErrors = [];
  const rows = selector => page.locator(selector + " tr").evaluateAll(items =>
    items.map(row => Array.from(row.cells, cell => cell.textContent)));
  const remoteRequests = [];
  page.on("pageerror", err => pageErrors.push(err.message));
  page.on("request", req => { if (!req.url().startsWith(url)) remoteRequests.push(req.url()); });
  try {
    const root = await page.goto(url);
    assert.equal(root.status(), 200, "Demo home is served");
    await page.getByRole("heading", { name: "Tìm trang bằng chứng" }).waitFor();
    const config = await (await page.request.get("/api/config")).json();
    assert.equal(config.pages, 5385);
    assert.equal(config.documents, 292);
    const question = config.samples[0];
    assert.equal(config.archive_queries, 172);
    const query = page.getByRole("searchbox", { name: "Câu hỏi" });
    await query.fill("annual revenue financial performance");
    await page.waitForFunction(() => !document.querySelector("#search-submit").disabled);
    await Promise.all([
      page.waitForResponse(response => new URL(response.url()).searchParams.get("q") === "annual revenue financial performance"),
      query.press("Enter")
    ]);
    await page.waitForFunction(() => document.querySelectorAll("[data-page-result]").length === 3
      && document.querySelector("#result-status").textContent.includes("BM25"));
    await page.waitForFunction(() => document.querySelector("#page-preview").naturalWidth > 0);
    const resultLinks = page.locator("[data-page-result]");
    await resultLinks.nth(1).click();
    const rankedSearch = await (await page.request.get("/api/search?q=annual%20revenue%20financial%20performance")).json();
    const source = page.getByRole("link", { name: "Mở PDF gốc" });
    const href = await source.getAttribute("href");
    assert.equal(href, rankedSearch.hits[1].pdf_url, "Selected result opens the archived PDF at its exact source page");
    assert.match(href, /\/pdf\/[a-f0-9]+#page=\d+$/);
    const sourceResponse = await page.request.get(href);
    assert.equal(sourceResponse.status(), 200);
    assert.match(sourceResponse.headers()["content-type"], /^application\/pdf/);
    if (process.env.DEMO_SCREENSHOTS) {
      await page.screenshot({ path: path.join(process.env.DEMO_SCREENSHOTS, "search.png") });
    }

    await query.fill("xylophonezzyxnosuchword");
    await query.press("Enter");
    await page.getByText("Không tìm thấy trang phù hợp", { exact: true }).waitFor();
    assert.equal(await resultLinks.count(), 0);

    // Whitespace-only submission after valid results must also clear stale results, preview, and PDF link.
    await query.fill("annual revenue financial performance");
    await query.press("Enter");
    await page.waitForFunction(() => document.querySelectorAll("[data-page-result]").length === 3);
    await query.fill("   ");
    await query.press("Enter");
    await page.getByText("Nhập câu hỏi hoặc từ khóa để tìm trang.", { exact: true }).waitFor();
    assert.equal(await resultLinks.count(), 0, "A whitespace query clears previous PDF cards");
    assert.equal(await source.isVisible(), false, "A whitespace query hides the previous PDF source link");
    assert.equal(await page.locator("#page-preview").isVisible(), false, "A whitespace query clears the previous preview");

    await page.getByRole("button", { name: "Đối chứng F9 / F7" }).click();
    assert.match(await page.locator("#intro-copy").innerText(), /BM25.+Dense.+Visual.+20 trang.+Qwen3-Reranker-4B/);
    assert.match(await page.locator("#method-f9").innerText(), /QPAF.+thích ứng/);
    assert.match(await page.locator("#method-f7").innerText(), /Static.+cố định/);
    const fusion = page.locator("#fusion-metrics");
    assert.ok(await fusion.isVisible(), "F9 / F7 report is available in the comparison tab");
    await fusion.locator("summary").click();
    assert.deepEqual(await rows("#online-scores"), [
      ["Chỉ số", "F9 · QPAF", "F7 · Static"],
      ["nDCG@10", "0,8928", "0,8926"],
      ["Recall@1", "80,81%", "79,65%"],
      ["Recall@3", "92,44%", "93,60%"],
      ["Recall@20", "97,67%", "97,67%"],
      ["Trung bình (ms/câu)", "2.319,86", "2.205,02"]
    ]);
    assert.equal(await page.locator("#historical-scores").isVisible(), config.historical);
    if (config.historical) {
      assert.match(await fusion.innerText(), /02\/11\/2026/);
      assert.deepEqual(await rows("#historical-scores"), [
        ["Chỉ số", "F9 · QPAF", "F7 · Static"],
        ["nDCG@10", "0,8980", "0,8951"],
        ["Recall@1", "81,98%", "80,23%"],
        ["Recall@3", "92,44%", "93,02%"]
      ]);
    }
    await page.setViewportSize({width: 320, height: 800});
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await page.setViewportSize({width: 1440, height: 1050});
    const alternate = config.samples[1];
    await page.waitForFunction(() => document.querySelectorAll("[data-page-result]").length === 3);
    const replayFailure = "**/api/replay?id=" + encodeURIComponent(alternate.id);
    await page.route(replayFailure, route => route.fulfill({ status: 503 }));
    await page.locator("#archive-question").selectOption(alternate.id);
    await page.getByText("Không đọc được kết quả.", { exact: true }).waitFor();
    assert.equal(await resultLinks.count(), 0, "A failed replay leaves no stale PDF cards");
    assert.equal(await source.isVisible(), false, "A failed replay clears the source link");
    await page.unroute(replayFailure);
    assert.equal(await page.locator("#archive-question option").count(), 172, "All TEST-172 queries are selectable");
    await page.locator("#archive-question").selectOption(question.id);
    const record = await (await page.request.get("/api/replay?id=" + encodeURIComponent(question.id))).json();
    assert.equal(record.arms.f9.hits[0].page, 4, "Ahlstrom sample ranks page 4 first under F9");
    assert.equal(record.arms.f7.hits[0].page, 16, "Ahlstrom sample ranks page 16 first under F7");
    for (const [method, heading, expectedPage] of [["f9", "F9 · QPAF", 4], ["f7", "F7 · Static", 16]]) {
      await page.getByRole("button", { name: heading }).click();
      await page.waitForFunction((ids) => [...document.querySelectorAll("[data-page-result]")]
        .map(item => item.dataset.pageResult).join(",") === ids.join(","),
      record.arms[method].hits.map(hit => hit.page_id));
      const statusText = await page.locator("#result-status").textContent();
      assert.match(statusText, /Kết quả đã lưu · TEST-172 hậu nghiệm/);
      assert.match(await source.getAttribute("href"), new RegExp(`#page=${expectedPage}$`));
    }
    assert.equal(await page.locator('#contributions, a[href="#contributions"]').count(), 0);
    assert.equal(await page.getByText("Hồ sơ bảo vệ").count(), 0);
    const h1Font = await page.evaluate(() => getComputedStyle(document.querySelector("h1")).fontFamily);
    assert.equal(/^"?Georgia/i.test(h1Font.trim()), false, "Heading font avoids Georgia which breaks Vietnamese ằ on Windows");
    if (process.env.DEMO_SCREENSHOTS) {
      await page.screenshot({ path: path.join(process.env.DEMO_SCREENSHOTS, "comparison.png"), fullPage: true });
    }

    const bgeTab = page.getByRole("button", { name: "Trước và sau BGE" });
    await bgeTab.click({ timeout: 3000 });
    assert.ok(await fusion.isHidden());
    const bgeId = "00f9525a2659bdcd3f43e08ef8403a11284d1879_2";
    const bgeRecord = await (await page.request.get("/api/replay?comparison=bge&id=" + bgeId)).json();
    assert.equal(config.bge_sample, bgeId);
    assert.equal(await page.locator("#archive-question").inputValue(), bgeId);
    assert.deepEqual(bgeRecord.movement, { page: 7, before_rank: 3, relevant: true });
    assert.equal(bgeRecord.arms.gate.hits[2].page, 7);
    assert.equal(bgeRecord.arms.bge.hits[0].page, 7);
    for (const [arm, labelText] of [["gate", "Trước rerank"], ["bge", "QPAF + BGE"]]) {
      await page.getByRole("button", { name: labelText, exact: true }).click();
      await page.waitForFunction(ids => [...document.querySelectorAll("[data-page-result]")]
        .map(item => item.dataset.pageResult).join(",") === ids.join(","),
      bgeRecord.arms[arm].hits.map(hit => hit.page_id));
    }
    assert.match(await page.locator("#replay-compare").textContent(), /Trang bằng chứng 7.+hạng 3.+hạng 1/);
    assert.match(await source.getAttribute("href"), /#page=7$/);
    assert.equal((await page.request.get(await source.getAttribute("href"))).status(), 200);
    assert.match(await page.locator("#result-status").textContent(), /Kết quả đã lưu/);
    assert.match(await page.locator("#bge-metrics").textContent(), /92,44%/);
    await page.waitForFunction(() => document.querySelector("#page-preview").naturalWidth > 0);
    if (process.env.DEMO_SCREENSHOTS) {
      await page.screenshot({ path: path.join(process.env.DEMO_SCREENSHOTS, "bge-comparison.png") });
    }

    await page.setViewportSize({ width: 390, height: 844 });
    const metricsSummary = page.locator("#bge-metrics summary");
    assert.equal(await metricsSummary.innerText(), "Kết quả trên 172 câu · ViDoSeek TEST-172");
    await metricsSummary.click();
    assert.deepEqual(await rows("#bge-quality"), [
      ["Chỉ số", "QPAF", "+ BGE", "+ Qwen4B"],
      ["nDCG@10", "0,8255", "0,8634", "0,8966"],
      ["MRR@10", "0,7776", "0,8254", "0,8723"],
      ["Recall@1", "66,28%", "72,09%", "81,40%"],
      ["Recall@3", "89,53%", "92,44%", "92,44%"],
      ["Recall@10", "97,09%", "97,67%", "97,09%"]
    ]);
    assert.deepEqual(await rows("#bge-cost"), [
      ["Chỉ số", "QPAF", "+ BGE", "+ Qwen4B"],
      ["Trung bình (ms)", "—", "154", "2.135"],
      ["p50 (ms)", "—", "146", "2.032"],
      ["p95 (ms)", "—", "274", "3.464"],
      ["USD / 1.000 câu", "0", "0,032", "0,440"]
    ]);
    await page.setViewportSize({width: 320, height: 800});
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await page.setViewportSize({width: 390, height: 844});
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true,
      "The mobile layout has no horizontal scroll with the BGE metrics expanded");
    if (process.env.DEMO_SCREENSHOTS) {
      await page.screenshot({ path: path.join(process.env.DEMO_SCREENSHOTS, "mobile-390.png") });
    }
    assert.deepEqual(remoteRequests, [], "The demo works without fetching external assets");
    await page.locator("#search-mode").click();
    assert.ok(await fusion.isHidden() && await page.locator("#bge-metrics").isHidden());
    assert.deepEqual(pageErrors, []);
    console.log("Browser checks passed: free query, F9/F7, BGE hydrogen page 7 rank 3 to 1, exact PDF, expanded mobile metrics, offline.");
  } finally {
    await browser.close();
  }
}

main().catch(err => {
  console.error(err);
  process.exitCode = 1;
});
