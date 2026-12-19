const {chromium}=require(process.env.PLAYWRIGHT_MODULE);
const assert=require('node:assert/strict');
const path=require('node:path');
(async()=>{
 const browser=await chromium.launch({executablePath:'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe'});
 try {
  const p=await browser.newPage({viewport:{width:1366,height:850}});
  const errors=[]; p.on('pageerror',e=>errors.push(e.message));
  await p.goto(process.env.DEMO_URL);
  await p.waitForSelector('#results button');
  await p.locator('#replay-mode').click();
  await p.waitForFunction(()=>document.querySelector('#replay-compare').textContent.includes('F9'));
  const copy=await p.innerText('#intro-copy');
  const controls=await p.innerText('#fusion-arms');
  console.log(copy,controls);
  for (const s of ['BM25','Dense','Visual','Qwen3-Reranker-4B','20 trang','từng cặp','cố định'])assert.ok(copy.includes(s),'Missing explanation: '+s);
  assert.match(controls,/F9.*thích ứng/i); assert.match(controls,/F7.*cố định/i);
  for(const [id,n,lambda] of [['f9',4,'0,9'],['f7',16,'0,8']]){
   await p.locator('#method-'+id).click();
   await p.waitForFunction(num=>document.querySelector('#source-link').href.endsWith('#page='+num),n);
   assert.ok((await p.innerText('#result-status')).includes(lambda));
   await p.waitForFunction(()=>document.querySelector('#page-preview').naturalWidth>0);
   console.log(id,await p.innerText('#result-status'),await p.innerText('#viewer-title'));
   for(const w of [1366,768,390,320]){
    await p.setViewportSize({width:w,height:850});
    assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth), 'overflow at '+w);
    if(id==='f9'&&[1366,390].includes(w))await p.screenshot({path:path.join(__dirname,'replay-'+w+'.png')});
   }
  }
  await p.setViewportSize({width:1366,height:850});
  for(const m of ['bge','search']){
   await p.locator('#'+m+'-mode').click();
   assert.ok(await p.locator('#fusion-arms').isHidden());
   assert.ok(!(await p.innerText('#intro-copy')).includes('F7'));
  }
  assert.deepEqual(errors,[]);
  console.log('PASS. F9/F7 copy, both original pages, lambdas, 4 widths, switching modes.');
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
