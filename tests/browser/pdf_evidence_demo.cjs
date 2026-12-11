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
    await page.getByRole("button", { name: "Đối chứng F9 / F7" }).click();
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
    for (const [method, heading] of [["f9", "F9 · QPAF"], ["f7", "F7 · Static"]]) {
      await page.getByRole("button", { name: heading }).click();
      await page.waitForFunction((ids) => [...document.querySelectorAll("[data-page-result]")]
        .map(item => item.dataset.pageResult).join(",") === ids.join(","),
      record.arms[method].hits.map(hit => hit.page_id));
      assert.match(await page.locator("#result-status").textContent(), /đã lưu/i);
    }
    await page.getByRole("link", { name: "Đóng góp của nhóm" }).click();
    await page.getByText("+0,0815", { exact: true }).waitFor();
    await page.getByText("+1,26", { exact: true }).waitFor();
    assert.match(await page.locator(".accent-card").textContent(), /ViDoRe V3/);
    if (process.env.DEMO_SCREENSHOTS) {
      await page.screenshot({ path: path.join(process.env.DEMO_SCREENSHOTS, "comparison.png"), fullPage: true });
    }

    await page.setViewportSize({ width: 390, height: 844 });
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true,
      "The mobile layout has no horizontal scroll");
    assert.deepEqual(remoteRequests, [], "The demo works without fetching external assets");
    assert.deepEqual(pageErrors, []);
    console.log("Browser checks passed: free query, no results, original PDF, both sealed rankings, evidence, mobile, offline.");
  } finally {
    await browser.close();
  }
}

main().catch(err => {
  console.error(err);
  process.exitCode = 1;
});
