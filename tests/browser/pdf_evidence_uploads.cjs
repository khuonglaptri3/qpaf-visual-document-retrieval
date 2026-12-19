"use strict";

const assert = require("node:assert/strict");
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || "playwright");

async function main() {
  const browser = await chromium.launch({executablePath: process.env.BROWSER_PATH ||
    (process.platform === "win32" ? "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe" : undefined)});
  const page = await browser.newPage({viewport: {width: 1366, height: 880}});
  const errors = [];
  page.on("pageerror", err => errors.push(err.message));
  try {
    const css = "<style>body{font:30px Arial;padding:42px}h1{color:#07585d;font-size:42px}article{break-before:page}</style>";
    await page.setContent(css + "<h1>Báo cáo kinh doanh</h1><p>Chi phí vận hành giảm trong năm 2025.</p>" +
      "<article><h1>Kết quả kinh doanh năm 2025</h1><p>Doanh thu năm 2025 đạt 850 tỷ đồng.</p></article>");
    const pdf = await page.pdf({format:"A4", printBackground:true});
    await page.setContent(css + "<h1>Vận chuyển hàng hóa</h1><p>Chi phí logistics năm 2025 là 25 tỷ đồng.</p>");
    const png = await page.screenshot({clip:{x:0,y:0,width:980,height:330}});
    await page.setContent('<img width="700" src="data:image/png;base64,' + png.toString("base64") + '">');
    const scan = await page.pdf({format:"A4"});
    await page.goto(process.env.DEMO_URL || "http://127.0.0.1:8879/");
    await page.locator("#archive-question:enabled").waitFor();
    await page.locator("#search-mode").click();
    await page.waitForSelector("#results button");
    await page.locator("#files").setInputFiles([
      {name:"Kinh doanh 2025.pdf",mimeType:"application/pdf",buffer:pdf},
      {name:"Vận chuyển.png",mimeType:"image/png",buffer:png},
      {name:"Bản quét.pdf",mimeType:"application/pdf",buffer:scan}
    ]);
    await page.waitForFunction(() => document.querySelector("#file-list").children.length === 3 &&
      !document.querySelector("#search-query").disabled);
    assert.equal(await page.locator("#page-count").innerText(), "4");
    assert.equal(await page.locator("#file-list .file").filter({hasText:"OCR"}).count(),2);
    const input = page.locator("#search-query");
    await input.fill("Doanh thu năm 2025 là bao nhiêu?");
    await page.locator("#rerank").check();
    await page.waitForFunction(() => document.querySelector("#result-status").textContent.includes("BGE ("));
    assert.match(await page.locator("#viewer-title").innerText(),/Trang 2/);
    assert.match(await page.locator("#source-link").getAttribute("href"),/#page=2$/);
    assert.ok(await page.locator("#results mark").count());
    await page.locator("#zoom").click();
    await page.waitForFunction(() => document.querySelector("#large-preview").naturalWidth > 0);
    await page.keyboard.press("Escape");
    if (process.env.DEMO_SCREENSHOTS) await page.screenshot({path:process.env.DEMO_SCREENSHOTS+"/upload.png"});
    await input.fill("logistics");
    await input.press("Enter");
    await page.waitForFunction(() => document.querySelectorAll("#results button").length === 2);
    await page.locator("#results button").filter({hasText:"Vận chuyển.png"}).click();
    const source = await page.locator("#source-link").getAttribute("href");
    assert.equal((await page.request.get(new URL(source, page.url()).href)).headers()["content-type"],"image/png");
    await page.setViewportSize({width:390,height:844});
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    for (let i=2;i>=0;i--) {
      await page.locator("#file-list button").first().click();
      await page.waitForFunction(count => document.querySelectorAll("#file-list button").length === count, i);
    }
    assert.equal((await page.request.get(new URL(source, page.url()).href)).status(),404);
    assert.equal(await page.locator("#results button").count(),0);
    assert.deepEqual(errors,[]);
    console.log("Upload checks passed: Vietnamese PDF, PNG, scanned PDF, OCR, BGE, zoom, mobile, removal.");
  } finally { await browser.close(); }
}
main().catch(e => {console.error(e);process.exitCode=1;});
