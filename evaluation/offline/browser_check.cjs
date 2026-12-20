// Synthetic packet only. No browser networking or hardware acceleration.
const { chromium } = require(process.env.PLAYWRIGHT_CORE || 'playwright-core');
const { pathToFileURL } = require('node:url');
const fs = require('node:fs');
const assert = require('node:assert/strict');
(async function () {
 const dir=process.argv[2];
 const browser=await chromium.launch({executablePath:process.env.CHROMIUM || '/usr/bin/chromium',
   headless:true,args:['--disable-gpu','--disable-background-networking','--disable-software-rasterizer','--disable-dev-shm-usage']});
 try {
 const ctx=await browser.newContext({offline:true,acceptDownloads:true});
 const page=await ctx.newPage(),errors=[];
 page.on('pageerror',e=>errors.push(e.message));
 page.on('dialog',d=>d.accept());
 page.on('request',r=>{if(!r.url().startsWith('file:'))errors.push(r.url())});
 const open=label=>page.goto(pathToFileURL(dir+'/'+label+'/review.html').href);
 page.setDefaultTimeout(5000);
 const download=async(button,file)=>{
   const promise=page.waitForEvent('download');
   await page.click('#'+button);await (await promise).saveAs(dir+'/'+file);
 };
 await open('part');
 await page.click('#json');assert.match(await page.innerText('#notice'),/required/);
 await page.fill('#facts','Synthetic scene');await page.click('#reveal');
 assert.equal(await page.locator('img').count(),0);
 assert.match(await page.innerText('#source'),/<img/);
 for(const field of await page.locator('select').all()){
    const id=await field.getAttribute('id');
    await field.selectOption(id==='rate-critical'?'no':id==='rate-certainty'?'high':'2')
 }
 await page.fill('#missing','none');await page.fill('#unsupported','none');
 await page.fill('#notes','test, "quoted"\ntext');await page.reload();
 assert.equal(await page.inputValue('#notes'),'test, "quoted"\ntext');
 await page.selectOption('#rate-critical','yes');await page.click('#json');
 assert.match(await page.innerText('#notice'),/critical error/);
 await page.selectOption('#rate-critical','no');
 await download('backup','partial.json');await download('csv','done.csv');
 await open('all');await page.setInputFiles('#load',dir+'/partial.json');
 await page.waitForFunction(()=>document.querySelector('#notice').textContent==='Imported.');
 assert.match(await page.innerText('#progress'),/^1 \/ 2/);
 await page.click('#next');await page.click('#prev');
 await page.fill('#facts','Conflict');await page.setInputFiles('#load',dir+'/partial.json');
 await page.waitForFunction(()=>document.querySelector('#notice').textContent.includes('refused'));
 assert.equal(await page.inputValue('#facts'),'Conflict');
 await page.click('#first');assert.equal(await page.inputValue('#facts'),'');
 await page.fill('#facts','second');await page.click('#reveal');
 for(const field of await page.locator('select').all())await field.selectOption({index:1});
 await page.selectOption('#rate-critical','no');
 await page.fill('#missing','none');await page.fill('#unsupported','none');
 await download('json','done.json');
 assert.equal(JSON.parse(fs.readFileSync(dir+'/done.json')).length,2);
 assert.deepEqual(errors,[]);
 } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
