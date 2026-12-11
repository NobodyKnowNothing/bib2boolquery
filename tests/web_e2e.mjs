// End-to-end test of the static website in headless Chromium (Playwright).
//
//   node tests/web_e2e.mjs [--with-models] [--models-dir DIR] [--screenshot out.png]
//
// Serves the repository root on a local port, loads an example seed set,
// builds the query and checks that the downloaded report, augmented BibTeX and
// Zotero script are byte-identical to tests/expected/<example>.* (produced by
// the CLIs).  With --with-models the website's default models are used (a
// model shipped in the repository, such as scholar, is served by the local
// server); --models-dir (a directory laid out as <repo>/<revision>/<file>,
// e.g. the Python CLI's cache) also answers model downloads from
// huggingface.co from local files and implies --with-models.  Without either,
// the test runs without models.
import { createRequire } from "node:module";
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

// CommonJS require honours NODE_PATH (e.g. a globally installed playwright)
const { chromium } = createRequire(import.meta.url)("playwright");

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const args = process.argv.slice(2);
const opt = (name) => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : null;
};
const modelsDir = opt("--models-dir");
const withModels = Boolean(modelsDir) || args.includes("--with-models");
const shot = opt("--screenshot");
const example = opt("--example") || "llm_screening";

const TYPES = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css",
  ".wasm": "application/wasm", ".json": "application/json", ".bib": "text/plain", ".md": "text/plain" };
let siteModelRequests = 0;
const server = http.createServer((req, res) => {
  const u = decodeURIComponent(new URL(req.url, "http://x").pathname);
  if (u.startsWith("/models/")) siteModelRequests++;
  let p = path.join(ROOT, u);
  if (!p.startsWith(ROOT)) return res.writeHead(403).end();
  if (fs.existsSync(p) && fs.statSync(p).isDirectory()) p = path.join(p, "index.html");
  if (!fs.existsSync(p)) return res.writeHead(404).end();
  res.writeHead(200, { "content-type": TYPES[path.extname(p)] || "application/octet-stream" });
  fs.createReadStream(p).pipe(res);
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const base = `http://127.0.0.1:${server.address().port}/`;

let failures = 0;
const check = (ok, msg) => {
  console.log(`${ok ? "ok  " : "FAIL"} ${msg}`);
  if (!ok) failures++;
};

const browser = await chromium.launch();
const ctx = await browser.newContext({ acceptDownloads: true, viewport: { width: 1280, height: 900 }, deviceScaleFactor: shot ? 2 : 1 });
let hfRequests = 0;
await ctx.route("https://huggingface.co/**", async (route) => {
  hfRequests++;
  const m = new URL(route.request().url()).pathname.match(/^\/(.+)\/resolve\/([0-9a-f]{40})\/(.+)$/);
  // <repo>/<revision>/<file>, or the Python CLI's cache layout <owner>__<name>/<revision>/<file>
  const f = m && modelsDir ? [m[1], m[1].replace("/", "__")].map((r) => path.join(modelsDir, r, m[2], m[3]))
    .find((p) => fs.existsSync(p)) : null;
  if (!f) return route.fulfill({ status: 404, body: "not found" });
  const body = fs.readFileSync(f);
  await route.fulfill({ status: 200, body, headers: { "content-length": String(body.length), "access-control-allow-origin": "*" } });
});
const page = await ctx.newPage();
const errors = [];
page.on("pageerror", (e) => errors.push(String(e)));
page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
await page.goto(base);
await page.waitForSelector("#boot", { state: "hidden", timeout: 30000 });
check(true, "WebAssembly engine started");

if (!withModels) {
  for (const cb of await page.$$("#models input[type=checkbox]")) await cb.uncheck();
}
await page.click(`[data-example=${example}]`);
await page.waitForSelector("#files li");
await page.click("#run");
await page.waitForSelector("#results:not([hidden])", { timeout: 180000 });
const status = await page.textContent("#status");
check(/seeds matched/.test(status), `pipeline finished: ${status.trim()}`);

async function grab(sel) {
  const [dl] = await Promise.all([page.waitForEvent("download"), page.click(sel)]);
  return fs.readFileSync(await dl.path(), "utf8");
}
const suffix = withModels ? "models" : "nomodels";
const expDir = path.join(ROOT, "tests", "expected");
const want = (ext) => fs.readFileSync(path.join(expDir, `${example}.${suffix}.${ext}`), "utf8");
check((await grab("#dl-report")) === want("json"), "report identical to the CLI");
check((await grab("#dl-bib")) === want("bib"), "augmented BibTeX identical to the CLI");
check((await grab("#dl-zotero")) === want("js"), "Zotero script identical to the CLI");
const report = JSON.parse(want("json"));
check((await page.textContent("#query")) === report.query.generic, "displayed query equals the report query");

// edit: remove the first term of block 1, the query must be re-verified
const before = await page.textContent("#query");
const firstRemove = await page.$("#blocks .block .chips .chip button");
if (firstRemove) {
  await firstRemove.click();
  await page.waitForSelector("#edited:not([hidden])");
  const after = await page.textContent("#query");
  check(after !== before, "removing a term changes and re-verifies the query");
  await page.click("#reset-edits");
  await page.waitForSelector("#edited", { state: "hidden" });
  check((await page.textContent("#query")) === before, "undo restores the generated query");
}
if (withModels) {
  check(hfRequests + siteModelRequests > 0,
    `models fetched (${hfRequests} requests to huggingface.co, ${siteModelRequests} to this site)`);
}
if (shot) {
  await page.screenshot({ path: shot, fullPage: true });
  console.log("screenshot:", shot);
}
check(errors.length === 0, `no console errors${errors.length ? ": " + errors.join(" | ") : ""}`);
await browser.close();
server.close();
process.exit(failures ? 1 : 0);
