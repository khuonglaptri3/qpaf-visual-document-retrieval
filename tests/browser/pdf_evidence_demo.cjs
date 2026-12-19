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
  const context = await browser.newContext({ baseURL: url, viewport: { width: 1440, height: 1050 } });
  const page = await context.newPage();
  const pageErrors = [];
  const rows = selector => page.locator(selector + " tr").evaluateAll(items =>
    items.map(row => Array.from(row.cells, cell => cell.textContent)));
  const remoteRequests = [];
  page.on("pageerror", err => pageErrors.push(err.message));
  page.on("request", req => { if (!req.url().startsWith(url)) remoteRequests.push(req.url()); });
  try {
    const root = await page.goto(url);
    assert.equal(root.status(), 200, "Demo home is served");
    await page.locator("#results button").first().waitFor();
    assert.deepEqual(await page.locator(".mode-button").evaluateAll(buttons => buttons.map(b => b.id)),
      ["search-mode", "bge-mode", "replay-mode"]);
    assert.equal(await page.getAttribute("#replay-mode", "aria-pressed"), "true");
    assert.equal(await page.getAttribute("#method-f9", "aria-pressed"), "true");
    const resetExample = page.getByRole("button", { name: "Về câu mẫu" });
    assert.ok(await resetExample.isEnabled());
    assert.ok(await page.isVisible("#fusion-metrics"));
    assert.equal(await page.innerText("#title"), "QPAF + Qwen3-Reranker-4B");
    assert.equal(await page.innerText("#rank-f9"), "Trang đúng ở hạng 1");
    assert.equal(await page.innerText("#rank-f7"), "Trang đúng ở hạng 2");
    assert.match(await page.getAttribute("#source-link", "href"), /#page=4$/);
    assert.equal(await page.isVisible("#rerank-label"), false);
    for (const width of [320, 390, 901, 1366]) {
      await page.setViewportSize({ width, height: 768 });
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
      if (process.env.DEMO_SCREENSHOTS) {
        await page.screenshot({path: path.join(process.env.DEMO_SCREENSHOTS, "f9-" + width + ".png")});
      }
    }
    await page.setViewportSize({ width: 1440, height: 1050 });
    await page.locator("#search-mode").click();
    assert.equal(await page.getAttribute("#replay-mode", "aria-pressed"), "false");
    assert.ok(await page.isVisible("#replay-mode .f9-mark"));
    assert.equal(await page.innerText("#replay-mode .f9-mark"), "Đối chứng F9 / F7");
    assert.equal(await page.isVisible("#proposal-label"), false);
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
    const referenceStatus = page.locator("#reference-status");
    const correctCards = resultLinks.filter({ has: page.locator(".correct-badge") });
    async function checkReference(rank, pageId) {
      assert.equal(await referenceStatus.innerText(), "Trang đúng ở hạng " + rank + "/3");
      assert.equal(await correctCards.count(), 1);
      assert.equal(await correctCards.getAttribute("data-page-result"), pageId);
      assert.equal(await resultLinks.nth(rank - 1).getAttribute("data-page-result"), pageId);
    }
    assert.equal(await referenceStatus.innerText(), "Chưa có nhãn đối chiếu");
    const thumbnails = page.locator("#thumbnails button");
    assert.equal(await thumbnails.count(), 3);
    assert.ok(await page.locator("#previous-hit").isDisabled());
    await page.locator("#next-hit").click();
    assert.equal(await resultLinks.nth(1).getAttribute("aria-pressed"), "true");
    await thumbnails.last().click();
    assert.ok(await page.locator("#next-hit").isDisabled());
    assert.equal(await page.getAttribute("#page-preview", "src"), await thumbnails.last().locator("img").getAttribute("src"));
    await thumbnails.last().press("ArrowLeft");
    assert.equal(await thumbnails.nth(1).getAttribute("aria-pressed"), "true");
    await page.locator("#previous-hit").click();
    assert.equal(await resultLinks.first().getAttribute("aria-pressed"), "true");
    await resultLinks.nth(1).click();
    assert.equal(await thumbnails.nth(1).getAttribute("aria-pressed"), "true");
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
    assert.equal(await thumbnails.count(), 0);
    assert.equal(await page.isVisible("#filmstrip"), false);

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

    await page.locator("#choose-question").click();
    const choices = page.locator("#question-list button");
    assert.equal(await choices.count(), 5 + config.archive_queries);
    const originals = await choices.evaluateAll(items => items.slice(5).map(item => [
      item.firstElementChild.textContent, item.lastElementChild.textContent
    ]));
    assert.deepEqual(originals.map(([q]) => q), config.archive.map(item => item.query));
    assert.ok(originals.every(([, vi]) => vi.trim() && vi !== "undefined"));
    await page.locator("#question-filter").fill("doanh thu hang nam");
    await choices.first().click();
    assert.equal(await query.inputValue(), "What is the annual revenue of Healthfirst?");
    assert.match(await page.innerText("#question-vi"), /Doanh thu hằng năm/);
    await resultLinks.first().waitFor();
    assert.match(await source.getAttribute("href"), /#page=16$/);
    assert.equal(await referenceStatus.innerText(), "Chưa có nhãn đối chiếu");
    const hydro = config.archive.find(item => item.id === config.bge_sample);
    await page.locator("#choose-question").click();
    await choices.filter({ hasText: hydro.query }).click();
    await referenceStatus.locator("a").waitFor();
    assert.match(await referenceStatus.innerText(), /Trang đúng không nằm trong Top 3/);
    assert.equal(await referenceStatus.locator("a").getAttribute("href"),
      "/pdf/00f9525a2659bdcd3f43e08ef8403a11284d1879#page=7");
    assert.equal(await correctCards.count(), 0);
    await page.locator("#choose-question").click();
    await choices.filter({ hasText: question.query }).click();
    await resultLinks.first().waitFor();
    await checkReference(2, "014e06ff15aa70dca51689af416805faa0a4584a_page_0004");
    await correctCards.click();
    assert.equal(await page.locator("#viewer-title .correct-badge").count(), 1);
    await resultLinks.first().click();
    assert.equal(await page.locator("#viewer-title .correct-badge").count(), 0);
    for (let i = 0; i < 2; i++) {
      const previous = await query.inputValue();
      const [response] = await Promise.all([
        page.waitForResponse(r => r.url().includes("/api/search?")),
        page.locator("#random-question").click()
      ]);
      const selected = await query.inputValue();
      assert.notEqual(selected, previous);
      assert.ok(config.archive.some(item => item.query === selected));
      assert.equal(new URL(response.url()).searchParams.get("q"), selected);
      assert.equal(await page.isVisible("#question-vi"), true);
    }
    await query.fill("custom query");
    assert.equal(await referenceStatus.textContent(), "");
    assert.equal(await page.isVisible("#question-vi"), false);
    await page.locator("#browse-documents").click();
    assert.equal(await page.locator("#document-list button").count(), config.documents);
    await page.locator("#document-filter").fill("notfoundxyzz");
    assert.equal(await page.isVisible("#catalog-reader"), false);
    await page.locator("#document-filter").fill("00836327");
    assert.equal(await page.locator("#document-list button").count(), 1);
    assert.match(await page.innerText("#catalog-title"), /Healthfirst/);
    assert.equal(await page.isDisabled("#prev-page"), true);
    await page.locator("#next-page").click();
    await page.waitForFunction(() => document.querySelector("#catalog-preview").naturalWidth > 0);
    assert.match(await page.getAttribute("#catalog-preview", "src"), /_page_0002$/);
    assert.match(await page.getAttribute("#catalog-pdf", "href"), /\/pdf\/00836327[a-f0-9]+#page=2$/);
    await page.locator("#prev-page").click();
    assert.equal(await page.isDisabled("#prev-page"), true);
    await page.locator("#catalog-questions button").first().click();
    assert.match(await query.inputValue(), /How many members/);
    await resultLinks.first().waitFor();
    await page.locator("#upload-scope").click();
    assert.equal(await page.isVisible("#search-examples"), false);
    await page.locator("#sample-scope").click();
    assert.equal(await page.isVisible("#question-vi"), true);
    await resultLinks.first().waitFor();
    for (const width of [320, 568, 901, 1024, 1366]) {
      await page.setViewportSize({ width, height: 768 });
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),
        "The document viewer fits at " + width + "px");
    }
    await page.setViewportSize({ width: 390, height: 844 });
    for (const id of ["choose-question", "browse-documents"]) {
      await page.locator("#" + id).click();
      assert.ok(await page.locator("dialog[open]").evaluate(d => d.scrollWidth <= d.clientWidth && d.offsetWidth <= innerWidth));
      await page.keyboard.press("Escape");
      await page.locator("dialog[open]").waitFor({ state: "hidden" });
    }
    await page.setViewportSize({ width: 1440, height: 1050 });
    await page.getByRole("button", { name: "Chi phí hydro" }).click();
    await page.waitForFunction(() => document.querySelectorAll("[data-page-result]").length === 3);
    assert.equal(await query.inputValue(), "H2 cost SoA2016");
    assert.ok((await resultLinks.evaluateAll(items => items.map(el => el.dataset.pageResult)))
      .includes("00f9525a2659bdcd3f43e08ef8403a11284d1879_page_0007"));
    if (config.reranker) {
      const route = "**/api/search?*rerank=1";
      await page.route(route, request => request.fulfill({ status: 503 }));
      await page.locator("#rerank").check();
      await page.waitForFunction(() => document.querySelector("#result-status").textContent.includes("Không đọc được"));
      assert.equal(await resultLinks.count(), 3, "A BGE error preserves the BM25 results");
      assert.match(await resultLinks.first().innerText(), /Điểm BM25/);
      await page.unroute(route);
      await page.locator("#rerank").uncheck();
      await page.waitForFunction(() => !document.querySelector("#search-submit").disabled);
    }
    await query.fill("");
    assert.equal(await resultLinks.count(), 0);
    await page.locator("#search-submit").click();
    assert.equal(await source.isVisible(), false);
    assert.equal(await page.locator("#page-preview").isVisible(), false);

    if (!config.uploads.length) {
      const other = await context.newPage();
      await other.goto(url);
      await other.locator("#archive-question:enabled").waitFor();
      await other.locator("#search-mode").click();
      await other.waitForSelector("#search-examples button");
      await other.locator("#upload-scope").click();
      const name = "test-sync.pdf";
      const remove = page.getByRole("button", { name: "Gỡ " + name, exact: true });
      try {
        const fixture = await context.newPage();
        await fixture.setContent("<p>Healthfirst annual revenue</p>");
        const buffer = await fixture.pdf();
        await fixture.close();
        await page.locator("#files").setInputFiles({ name, mimeType: "application/pdf", buffer });
        await remove.waitFor();
        await other.getByRole("button", { name: "Gỡ " + name, exact: true }).waitFor();
        await other.locator("#search-query").fill("Healthfirst annual revenue");
        await other.locator("#search-submit").click();
        await other.waitForSelector("[data-page-result]");
        assert.equal(await other.innerText("#reference-status"), "Chưa có nhãn đối chiếu");
        assert.match(await other.locator("#source-link").getAttribute("href"), /#page=1$/);
      } finally {
        if (await remove.count()) await remove.click();
      }
      await other.waitForFunction(() => document.querySelector("#search-submit").disabled
        && document.querySelector("#document-count").textContent === "0");
      assert.equal(await other.locator("[data-page-result]").count(), 0);
      assert.equal(await other.locator("#source-link").isVisible(), false);
      await other.close();
      await page.waitForFunction(() => !document.querySelector("#add-files").disabled);
    }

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
    assert.equal(await page.isVisible("#rerank-label"), false);
    const alternate = config.samples[1];
    await page.waitForFunction(() => document.querySelectorAll("[data-page-result]").length === 3);
    const replayFailure = "**/api/replay?id=" + encodeURIComponent(alternate.id);
    await page.route(replayFailure, route => route.fulfill({ status: 503 }));
    const archiveButton = page.locator("#archive-question");
    await archiveButton.click();
    assert.equal(await choices.count(), 172, "Only TEST-172 queries are selectable in replay");
    await choices.filter({ hasText: alternate.query }).click();
    await page.getByText("Không đọc được kết quả.", { exact: true }).waitFor();
    assert.equal(await resultLinks.count(), 0, "A failed replay leaves no stale PDF cards");
    assert.equal(await page.innerText("#rank-f9"), "");
    assert.equal(await page.innerText("#rank-f7"), "");
    assert.equal(await referenceStatus.textContent(), "");
    assert.equal(await source.isVisible(), false, "A failed replay clears the source link");
    await page.unroute(replayFailure);
    await resetExample.click();
    assert.equal(await page.innerText("#current-question"), question.query);
    const record = await (await page.request.get("/api/replay?id=" + encodeURIComponent(question.id))).json();
    assert.equal(record.arms.f9.hits[0].page, 4, "Ahlstrom sample ranks page 4 first under F9");
    assert.equal(record.arms.f7.hits[0].page, 16, "Ahlstrom sample ranks page 16 first under F7");
    for (const [method, heading, expectedPage] of [["f9", "F9 · QPAF", 4], ["f7", "F7 · Static", 16]]) {
      const arm = page.locator("#method-" + method);
      assert.ok((await arm.innerText()).includes(heading));
      await arm.click();
      await page.waitForFunction((ids) => [...document.querySelectorAll("[data-page-result]")]
        .map(item => item.dataset.pageResult).join(",") === ids.join(","),
      record.arms[method].hits.map(hit => hit.page_id));
      await checkReference(method === "f9" ? 1 : 2, record.reference.page_id);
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

    await resetExample.click();
    assert.equal(await page.getAttribute("#method-f9", "aria-pressed"), "true");
    await page.waitForSelector("#rank-f9:not(:empty)");
    const bgeTab = page.getByRole("button", { name: "Trước và sau BGE" });
    await bgeTab.click({ timeout: 3000 });
    assert.ok(await fusion.isHidden());
    const bgeId = "00f9525a2659bdcd3f43e08ef8403a11284d1879_2";
    const bgeRecord = await (await page.request.get("/api/replay?comparison=bge&id=" + bgeId)).json();
    assert.equal(config.bge_sample, bgeId);
    assert.equal(await page.innerText("#current-question"), bgeRecord.query);
    const longest = config.archive.reduce((a, b) => a.query.length > b.query.length ? a : b);
    for (const [width, height] of [[1366, 768], [320, 568], [844, 390]]) {
      await page.setViewportSize({ width, height });
      await archiveButton.click();
      assert.equal(await choices.count(), config.archive_queries);
      assert.equal(await choices.first().getAttribute("aria-current"), "true");
      assert.ok(await page.locator("#question-picker").evaluate(dialog => {
        const rect = dialog.getBoundingClientRect();
        const list = dialog.querySelector("#question-list");
        return rect.left >= 0 && rect.right <= innerWidth && rect.top >= 0 && rect.bottom <= innerHeight
          && dialog.scrollWidth <= dialog.clientWidth && list.scrollWidth <= list.clientWidth
          && list.scrollHeight > list.clientHeight && list.clientHeight > 0;
      }), "Question picker fits the viewport and scrolls vertically at " + width + "px");
      await page.locator("#question-filter").fill(longest.query);
      assert.equal(await choices.count(), 1);
      await choices.first().click();
      assert.equal(await page.innerText("#current-question"), longest.query);
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
      await archiveButton.click();
      await page.locator("#question-filter").fill("NOVEL and MEGASTACK");
      await choices.filter({ hasText: bgeRecord.query }).click();
      assert.equal(await page.innerText("#current-question"), bgeRecord.query);
    }
    await page.setViewportSize({ width: 1440, height: 1050 });
    await resultLinks.first().waitFor();
    assert.deepEqual(bgeRecord.movement, { page: 7, before_rank: 3, relevant: true });
    assert.equal(bgeRecord.arms.gate.hits[2].page, 7);
    assert.equal(bgeRecord.arms.bge.hits[0].page, 7);
    for (const [arm, labelText] of [["gate", "Trước rerank"], ["bge", "QPAF + BGE"]]) {
      await page.getByRole("button", { name: labelText, exact: true }).click();
      await page.waitForFunction(ids => [...document.querySelectorAll("[data-page-result]")]
        .map(item => item.dataset.pageResult).join(",") === ids.join(","),
      bgeRecord.arms[arm].hits.map(hit => hit.page_id));
      await checkReference(arm === "gate" ? 3 : 1, bgeRecord.reference.page_id);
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

    await resetExample.click();
    assert.equal(await page.getAttribute("#method-gate", "aria-pressed"), "true");
    await resultLinks.first().waitFor();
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
    console.log("Browser checks passed: free search, empty query, hydrogen, F9/F7, BGE replay, exact PDF, mobile metrics, offline.");
  } finally {
    await browser.close();
  }
}

main().catch(err => {
  console.error(err);
  process.exitCode = 1;
});
