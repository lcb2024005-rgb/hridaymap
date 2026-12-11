// Run with Node, Playwright and Chrome. No server, network or patient data needed.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

async function exercise(browser, webgl) {
  const page = await browser.newPage({ viewport: { width: 1320, height: 860 } });
  page.setDefaultTimeout(5000);
  const requests = [], errors = [];
  page.on("pageerror", error => errors.push(error.message));
  const root = path.join(__dirname, "..");
  const fixture = path.join(root, "results/demo_oracle");
  const data = JSON.parse(fs.readFileSync(path.join(fixture, "results.json")));
  const viewer = JSON.parse(fs.readFileSync(path.join(fixture, "stage6/viewer.json")));
  const id1 = "a".repeat(32), id2 = "b".repeat(32);
  let next = id2;
  await page.addInitScript(webgl => {
    window.WebSocket = class { constructor() { setTimeout(() => this.onclose?.(), 10); } close() {} };
    if (!webgl) HTMLCanvasElement.prototype.getContext = () => null;
  }, webgl);
  await page.route("**/*", route => {
    const u = new URL(route.request().url());
    if (u.host !== "localhost") { requests.push(u.host); return route.abort(); }
    const p = u.pathname;
    if (p === "/" || p.startsWith("/static/"))
      return route.fulfill({ path: path.join(root, "hridaymap/web/static", p === "/" ? "index.html" : path.basename(p)) });
    if (p === "/api/info") return route.fulfill({ json: { stages: ["One"], totalsegmentator: webgl } });
    if (p === "/api/demo") return next ? route.fulfill({ json: { id: next } }) : route.abort();
    const id = p.split("/")[3];
    if (p === "/api/jobs/" + id) return route.fulfill({ json: { id, status: "done", events: [],
      results: id === id1 ? data : { ...data, arteries: [], lesions: [], segments: [],
        reliability: { verdict:"unreliable", reasons:["Empty segmentation"] },
        risk: { ...data.risk, reportable:false, cadrads:"Not reportable", markers:[] } } } });
    if (p.endsWith("/viewer.json")) return route.fulfill({ json: id === id1 ? viewer :
      { ...viewer, arteries: [], meshes: { arteries:null, arteries_risk:null } } });
    if (p.includes("/file/")) return route.fulfill({ path: path.join(fixture, p.split("/file/")[1]) });
    if (p.includes("/xsec/")) return route.fulfill({ path: path.join(fixture, "stage4/cpr_LAD.png") });
    return route.fulfill({ status:404 });
  });
  try {
    await page.goto("http://localhost/#job=" + id1);
    assert.deepEqual(requests, [], "Viewer must work without loading external scripts");
    await page.waitForSelector("#summary:visible");
    await page.waitForSelector("#cpr-marker:visible");
    if (webgl) {
      await page.waitForFunction(() => !!window.hridaymap.arteryMesh);
      await page.click('[data-mode="risk"]');
      assert.equal(await page.evaluate(() => window.hridaymap.mode), "risk");
    }
    const sel = await page.evaluate(() => window.hridaymap.sel);
    await page.keyboard.press("ArrowDown");
    assert.equal(await page.evaluate(() => window.hridaymap.sel.index), sel.index + 1);
    await page.click("#demo-btn");
    await page.waitForSelector("#reliability.unreliable:visible");
    assert.equal(await page.locator("#artery-rows tr").count(), 0);
    assert.equal(await page.locator("#cpr").getAttribute("src"), null);
    assert.equal(await page.locator("#xsec").getAttribute("src"), null);
    assert.match(await page.locator("#report-link").getAttribute("href"), new RegExp(id2));
    assert.equal(await page.evaluate(() => window.hridaymap.sel), null);
    assert.equal(await page.locator('[data-mode="risk"]').isDisabled(), true);
    next = null;
    await page.click("#demo-btn");
    await page.waitForSelector("#job-error:visible");
    assert.equal(await page.locator("#demo-btn").isEnabled(), true);
    assert.equal(await page.locator("#upload-btn").isEnabled(), webgl);
    assert.deepEqual(errors, []);
  } finally { await page.close(); }
}

(async () => {
  const browser = await chromium.launch({channel:"chrome", headless:true, args:["--enable-unsafe-swiftshader"]});
  try {
    for (const webgl of [true, false]) await exercise(browser, webgl);
    console.log("Workstation passed with and without WebGL.");
  } finally { await browser.close(); }
})().catch(e => { console.error(e); process.exitCode = 1; });
