/* Run a page in a real browser, drive it, measure it, photograph it.
 *
 *     echo '<job json>' | node verify.js
 *
 * The job is one JSON object on stdin:
 *   { html, width?, height?, settle_ms?,
 *     tests?: [{ name, js }],        // function body given (doc, win); return
 *                                    // null/"" when right, a string when wrong
 *     shots?: [{ name, selector? }] }
 *
 * and the answer is one JSON object on stdout:
 *   { errors: [...], measure: {...}, tests: [{name, ok, detail}], shots: [{name, png_base64}] }
 *
 * This exists because the thing being built is CODE. Narration is correct once
 * it is placed; a widget can throw, draw nothing, have a dead button or put its
 * labels on top of each other, and none of that is visible in the patch. The
 * old design left it to the model to remember to check. Here the harness always
 * checks, and the result — including the picture — goes back as the next
 * prompt when something is wrong.
 */
const fs = require("fs"), os = require("os"), path = require("path");
const { spawn, execFileSync } = require("child_process");

// Parsed, never run: one function, and nothing after it but a semicolon.
function isFunctionExpression(src) {
  const one = src.replace(/;\s*$/, "");
  try { new Function("return typeof (" + one + "\n);"); } catch (e) { return false; }
  // `(a, b)` parses too; it must BE a function, which its first tokens now say.
  return /^(async\s+)?function\b/.test(one) || /^(async\s*)?(\([^()]*(\([^()]*\)[^()]*)*\)|[A-Za-z_$][\w$]*)\s*=>/.test(one);
}

const HERE = __dirname;
// `tests/browser` is where the browser suites keep their node_modules; it was
// `tests/workbench` until that folder was renamed, and the rename broke this
// silently — the throw below is the only thing that says so, and it only fires
// when the visuals stage tries to open a browser. Both names are accepted so a
// checkout that has not been renamed still works.
const WS_DIRS = [path.join(HERE, "node_modules"),
                 path.join(HERE, "..", "..", "..", "..", "tests", "browser", "node_modules"),
                 path.join(HERE, "..", "..", "..", "..", "tests", "workbench", "node_modules")];
const WebSocket = (() => {
  for (const d of WS_DIRS) { try { return require(path.join(d, "ws")); } catch (e) {} }
  throw new Error("the `ws` package is not installed anywhere this script can see");
})();

const CHROME = ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                "/usr/bin/google-chrome", "/usr/bin/chromium",
                "/usr/bin/chromium-browser", process.env.CHROME_PATH]
  .filter(Boolean)
  .find(p => { try { fs.accessSync(p); return true; } catch (e) { return false; } });

const sleep = ms => new Promise(r => setTimeout(r, ms));
const readStdin = () => new Promise(res => {
  let b = ""; process.stdin.setEncoding("utf8");
  process.stdin.on("data", d => (b += d)); process.stdin.on("end", () => res(b));
});

/* Write the whole answer, THEN leave.
 *
 * `process.exit()` right after a write does not wait for it: on a pipe the
 * write is asynchronous, so a reply carrying a screenshot — tens of kilobytes
 * of base64 — arrives at the caller cut off mid-string. It parses as broken
 * JSON, the caller reports "the browser could not run the page", and the run
 * blames the widget for a plumbing bug. Set the exit code and let node leave
 * when stdout has drained; the browser is already killed by this point, so
 * there is nothing holding the loop open. */
const done = (obj, code) => {
  process.exitCode = code || 0;
  process.stdout.write(JSON.stringify(obj), () => process.exit(code || 0));
};

(async () => {
  const job = JSON.parse((await readStdin()) || "{}");
  if (!CHROME) {
    // Named plainly rather than reported as a failed widget: no browser is an
    // environment problem, and blaming the page for it sends the whole repair
    // loop after a defect that is not there.
    // `done` exits from inside the write callback, which is asynchronous, so
    // without this the script runs straight on into spawn(undefined) and the
    // real diagnosis is overwritten by a TypeError about the spawn.
    done({ fatal: "no chrome or chromium on this machine; set CHROME_PATH" }, 2);
    return;
  }
  const W = job.width || 1100, H = job.height || 900;
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "pagelab-"));
  const page = path.join(dir, "page.html");
  fs.writeFileSync(page, job.html || "<html><body></body></html>", "utf8");

  // Ask the OS for a free port rather than deriving one from the pid: two
  // verifies running at once (two sessions building visuals, or a session and
  // a test) whose pids agree mod 150 both tried to open the same debug port,
  // and the loser reported "chrome started but never opened a debug port" —
  // an environment collision dressed up as a broken page.
  const PORT = await new Promise((res, rej) => {
    const srv = require("net").createServer();
    srv.on("error", rej);
    srv.listen(0, "127.0.0.1", () => {
      const p = srv.address().port;
      srv.close(() => res(p));
    });
  });
  // Chrome's own sandbox stays on: the page is a widget a model wrote, and
  // headless Chrome starts with it on this Mac.
  const chrome = spawn(CHROME, ["--headless=new", "--disable-gpu",
    "--hide-scrollbars", "--window-size=" + W + "," + H,
    "--remote-debugging-port=" + PORT, "--user-data-dir=" + path.join(dir, "prof"),
    "--no-first-run", "about:blank"],
    // Its own process group, so the caller can kill the pair with one signal.
    // Without this, a verify that is killed on a timeout leaves Chrome running:
    // node dies, its cleanup never runs, and the browser is reparented to init.
    // Measured — two Chrome processes surviving every killed run, forever.
    { stdio: ["ignore", "ignore", "pipe"], detached: true });
  chrome.stderr.on("data", () => {});
  // And if this process is asked to stop, take the browser with it.
  const reap = () => { try { process.kill(-chrome.pid, "SIGKILL"); } catch (e) {} };
  process.on("SIGTERM", () => { reap(); process.exit(143); });
  process.on("SIGINT", () => { reap(); process.exit(130); });
  process.on("exit", reap);

  let wsUrl;
  for (let i = 0; i < 60 && !wsUrl; i++) {
    try {
      const raw = execFileSync("curl", ["-s", `http://127.0.0.1:${PORT}/json/list`], { encoding: "utf8" });
      const p = JSON.parse(raw).find(t => t.type === "page" && t.webSocketDebuggerUrl);
      if (p) wsUrl = p.webSocketDebuggerUrl;
    } catch (e) {}
    if (!wsUrl) await sleep(300);
  }
  // Same again: without the return this falls through to `new WebSocket(undefined)`,
  // the catch at the bottom calls done() a SECOND time, and stdout carries two
  // JSON objects back to back — which parses as nothing at all.
  if (!wsUrl) { reap(); done({ fatal: "chrome started but never opened a debug port" }, 2); return; }

  const ws = new WebSocket(wsUrl, { maxPayload: 96 * 1024 * 1024 });
  await new Promise(r => ws.on("open", r));

  let id = 1;
  const pending = new Map();
  const errors = [];
  ws.on("message", b => {
    const m = JSON.parse(b);
    if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); }
    if (m.method === "Runtime.exceptionThrown") {
      const d = m.params.exceptionDetails;
      errors.push(((d.exception && (d.exception.description || d.exception.value)) || d.text || "")
                  .split("\n").slice(0, 3).join(" "));
    }
    if (m.method === "Runtime.consoleAPICalled" && m.params.type === "error")
      errors.push("console: " + (m.params.args || []).map(a => a.value || a.description || "").join(" "));
  });
  const call = (method, params) => new Promise(res => {
    const i = id++;
    pending.set(i, res);
    ws.send(JSON.stringify({ id: i, method, params: params || {} }));
    setTimeout(() => { if (pending.has(i)) { pending.delete(i); res({ timeout: true }); } }, 20000);
  });
  const evaluate = async (expression) => {
    const r = await call("Runtime.evaluate",
      { expression, returnByValue: true, awaitPromise: true });
    if (r.timeout) return { error: "the expression never returned" };
    const ex = r.result && r.result.exceptionDetails;
    if (ex) return { error: (ex.exception && (ex.exception.description || ex.exception.value)) || ex.text };
    return { value: r.result && r.result.result && r.result.result.value };
  };

  await call("Runtime.enable"); await call("Page.enable"); await call("Log.enable");
  await call("Page.navigate", { url: "file://" + page });
  await sleep(job.settle_ms || 2200);

  // The page's own scripts have run by now, so measurement sees what a reader
  // would see rather than what the markup promises.
  const MEASURE = fs.readFileSync(path.join(HERE, "measure.js"), "utf8")
    .replace(/if \(typeof module[\s\S]*$/, "");
  // measureRendered keys every per-block rule off `data-wb`, and the marking
  // stage strips that attribute on purpose — it is scaffolding, and leaving it
  // in a shipped chapter invites something downstream to address blocks by a
  // number that no longer means anything. So nothing stamps it here, and
  // without this the block rules (no height, content wider than its box, two
  // blocks overlapping) silently measured nothing at all and every page came
  // back with a clean bill. Number them the way parseDoc does, in the page,
  // just before measuring.
  const NUMBER = "(function(){var hints=['main','article','.content','.container'," +
    "'.chapter-body','.markdown-body','#content'],c=null;" +
    "for(var i=0;i<hints.length;i++){var n=document.querySelector(hints[i]);" +
    "if(n&&n.children.length>2){c=n;break;}}" +
    "if(!c){var k=[].filter.call(document.body.children,function(x){" +
    "return x.tagName!=='SCRIPT'&&x.tagName!=='STYLE';});" +
    "c=(k.length===1&&k[0].children.length>2)?k[0]:document.body;}" +
    "var i2=0;[].forEach.call(c.children,function(n){" +
    "if(n.tagName==='SCRIPT'||n.tagName==='STYLE')return;" +
    "n.setAttribute('data-wb',String(i2++));});return i2;})();";
  const measured = await evaluate(
    "(function(){" + NUMBER + MEASURE + "\ntry { return JSON.stringify(measureRendered(window)); }" +
    " catch (e) { return JSON.stringify({ problems: [{ what: 'the measurement itself threw', detail: String(e) }] }); }})()"
  );
  let measure = {};
  try { measure = JSON.parse(measured.value || "{}"); } catch (e) { measure = { parse_error: measured }; }

  // Is the author's text still on the page AFTER every script has run?
  //
  // The old audit compared the built markup against the source, which cannot
  // see this: a widget's script runs in the READER'S browser, and one line of
  // `querySelector(...).remove()` or an innerHTML assignment deletes a
  // paragraph at reading time while the saved HTML stays perfect. A static
  // audit passes it, a screenshot of the widget does not show it, and the
  // mentor reviewing the draft never opens the page long enough to notice.
  //
  // `expect` is a list of {section, text}. Checked here, in the live document,
  // seconds after the page's own code has had its turn.
  const kept = [];
  if ((job.expect || []).length) {
    const r = await evaluate(
      "(function(){ var want = " + JSON.stringify(job.expect) + ", out = [];" +
      "want.forEach(function(w){ var e = document.querySelector('[data-section=\"' + w.section + '\"]');" +
      "  if (!e) { out.push({ section: w.section, gone: true }); return; }" +
      "  var now = (e.textContent || '').replace(/\\s+/g, ' ').trim();" +
      "  if (now !== w.text) out.push({ section: w.section, was: w.text.slice(0,60), now: now.slice(0,60) });" +
      "}); return JSON.stringify(out); })()");
    try { (JSON.parse(r.value || "[]") || []).forEach(x => kept.push(x)); } catch (e) {}
  }

  // Drive it. Each test is a function body given (doc, win); anything truthy it
  // returns is the reason it failed. A test that throws failed too — that is
  // usually the widget, not the test, and the message says which.
  const tests = [];
  for (const t of (job.tests || [])) {
    // The model is asked for a function BODY and often sends a function
    // EXPRESSION instead — `function(doc, win) { … }`. Injected as a statement
    // that is a SyntaxError ("Function statements require a function name"),
    // and the run charges it to the widget: a perfectly good test, a wasted
    // browser launch and a wasted model call. Measured at a third of all
    // attempts on the first real run. Take either shape.
    const body = String(t.js || "").trim();
    // A body may also open with a helper of its own (`function read(){…} …`).
    // Only something that parses WHOLE as one function is an expression; the
    // opening words alone cannot tell the two apart.
    const isExpr = /^(async\b|function\b|\(|[A-Za-z_$][\w$]*\s*=>)/.test(body) && isFunctionExpression(body);
    const invoke = isExpr ? "await (" + body.replace(/;\s*$/, "") + "\n)(doc, win)"
                          : "await (async function(){\n" + body + "\n})()";
    const r = await evaluate(
      "(async function(){ var doc = document, win = window;\n" +
      "try { var out = " + invoke + ";\n" +
      "  return JSON.stringify({ detail: (out === null || out === undefined || out === '') ? null : String(out) });\n" +
      "} catch (e) { return JSON.stringify({ threw: String(e && e.stack || e).split('\\n').slice(0,3).join(' ') }); } })()"
    );
    let parsed = {};
    try { parsed = JSON.parse(r.value || "{}"); } catch (e) { parsed = { threw: r.error || "the test returned nothing parseable" }; }
    if (r.error) parsed = { threw: r.error };
    tests.push({ name: t.name || "test",
                 ok: !parsed.threw && !parsed.detail,
                 detail: parsed.threw ? ("it threw: " + parsed.threw) : (parsed.detail || null) });
  }

  // Does it ever STOP?
  //
  // An animation is meant to show a change arriving. One that never arrives is
  // a widget that keeps moving under the reader for as long as the page is
  // open — distracting, and on a lesson page it reads as "still loading". It
  // is invisible to every other check here: the markup is right, the test
  // passes because something certainly changed, the screenshot is one frame of
  // a legitimate-looking picture, and the geometry is fine.
  //
  // Found on the first real course: a particle simulation whose animate()
  // called requestAnimationFrame unconditionally on its first line, with no
  // exit anywhere. Measured still moving at eighteen seconds.
  //
  // Sampled on the widget itself, not the page, so one runaway does not
  // condemn its neighbours.
  // What is wrong with the widgets, measured rather than looked at.
  const AUDIT = fs.readFileSync(path.join(HERE, "audit.js"), "utf8")
    .replace(/if \(typeof module[\s\S]*$/, "");
  const audited = await evaluate(
    "(function(){" + AUDIT + "\ntry { return JSON.stringify(auditWidgets(window)); }" +
    " catch (e) { return JSON.stringify([{ what: 'the widget audit threw', detail: String(e) }]); }})()");
  let widgets = [];
  try { widgets = JSON.parse(audited.value || "[]"); } catch (e) { widgets = []; }

  // Only ask this of something that actually animates. The check costs seven
  // seconds of wall clock, and spending it on a static SVG — most widgets —
  // is seven seconds per verify, per attempt, per widget, for an answer that
  // was never in doubt.
  var animates = false;
  if (job.settles) {
    const probe = await evaluate(
      "(function(){var s='';[].forEach.call(document.querySelectorAll('script'),function(x){s+=x.textContent;});" +
      "return /requestAnimationFrame|setInterval|transition|@keyframes|animate\\(/.test(s) ||" +
      " !!document.querySelector('[style*=\"animation\"],[style*=\"transition\"]');})()");
    animates = !!probe.value;
  }
  var settling = null;
  if (job.settles && animates) {
    const snap = "(function(){var e=document.querySelector(" + JSON.stringify(job.settles) +
      "); if(!e) return 'gone';" +
      "var s = (e.textContent||'').replace(/\\s+/g,' ');" +
      "[].forEach.call(e.querySelectorAll('canvas'), function(c){" +
      "  try { s += '|' + c.toDataURL().slice(-96); } catch (x) { s += '|?'; } });" +
      "[].forEach.call(e.querySelectorAll('[style]'), function(n){ s += '|' + n.getAttribute('style'); });" +
      "return s;})()";
    // Both samples are taken AFTER a grace period. Sampling immediately after
    // the test and again later cannot tell "still finishing" from "never
    // finishes": a widget that runs five frames and stops has genuinely
    // changed between those two samples, and gets condemned for landing
    // properly. Give it time to arrive first, then ask whether it is still
    // moving. Caught by a test, not by a run — the fix for the runaway would
    // otherwise have rejected every animation that worked.
    //
    // Sampled three times, not twice. Two instants a fixed gap apart cannot see
    // a loop whose period divides that gap: a widget cycling every 50 frames,
    // sampled 5000ms apart at 60fps, is 300 frames on and looks identical both
    // times. Found by writing exactly that animation as a test and watching it
    // pass. The third sample sits at an offset that shares no factor with the
    // first, so a periodic runaway has to match on both to escape.
    const window_ms = job.settle_window_ms || 5000;
    await sleep(job.settle_grace_ms || 2500);
    const first = await evaluate(snap);
    await sleep(window_ms);
    const second = await evaluate(snap);
    await sleep(Math.round(window_ms * 0.34) + 130);
    const third = await evaluate(snap);
    settling = { still_moving: first.value !== second.value
                            || second.value !== third.value,
                 after_ms: window_ms };
  }

  const strip = [];

  // Walk the whole page and photograph it, screen by screen.
  //
  // For the planner, which has to decide what a chapter needs before anything
  // is built. It used to be handed a text outline — the first 220 characters
  // of each block — and asked to plan from that. A picture of the rendered
  // page carries what the outline cannot: how long the chapter actually is,
  // where the maths sits, what the tables look like, which stretches are a
  // wall of prose, and what is already illustrated.
  //
  // Capped, because the point is context and not a flipbook: a handful of
  // screens is a chapter at a glance, twenty is a bill.
  if (job.filmstrip) {
    const want = Math.max(1, Math.min(8, job.filmstrip.frames || 5));
    const dims = await evaluate(
      "JSON.stringify({h: Math.max(document.documentElement.scrollHeight, document.body.scrollHeight)," +
      " v: window.innerHeight})");
    let page = { h: H, v: H };
    try { page = JSON.parse(dims.value || "{}"); } catch (e) {}
    const screens = Math.max(1, Math.ceil(page.h / page.v));
    const step = screens <= want ? 1 : screens / want;
    for (let i = 0; i < Math.min(screens, want); i++) {
      const y = Math.round(i * step * page.v);
      await evaluate("window.scrollTo(0, " + y + "); 1");
      await sleep(320);
      const f = await call("Page.captureScreenshot", { format: "png" });
      if (f && f.result && f.result.data)
        strip.push({ at: y, of: page.h, png_base64: f.result.data });
    }
    await evaluate("window.scrollTo(0, 0); 1");
  }

  // Photograph it. A selector scrolls to that element first, because a widget
  // 3000px down the page is not in the default frame and a picture of the top
  // of the chapter answers no question anyone asked.
  const shots = [], framing = {};
  for (const s of (job.shots || [])) {
    if (s.selector) {
      await evaluate("(function(){var e=document.querySelector(" + JSON.stringify(s.selector) +
                     "); if(e) e.scrollIntoView({block:'center'}); return !!e;})()");
      await sleep(350);
    }
    // Where the thing being photographed actually sits in the frame. A picture
    // is not evidence unless you can tell it was pointed at the right thing —
    // a shot of the top of the chapter looks fine and shows nothing. Recorded
    // as viewport-relative numbers so a reviewer can see it was in shot, and
    // how much of it.
    if (s.selector) {
      const where = await evaluate("(function(){var e=document.querySelector(" +
        JSON.stringify(s.selector) + "); if(!e) return JSON.stringify({missing:true});" +
        "var r=e.getBoundingClientRect();" +
        "var vis=Math.max(0,Math.min(r.bottom,innerHeight)-Math.max(r.top,0));" +
        "return JSON.stringify({top:Math.round(r.top),height:Math.round(r.height)," +
        "in_frame_px:Math.round(vis)," +
        "in_frame_pct: r.height ? Math.round(100*vis/r.height) : 0});})()");
      try { framing[s.name || "shot"] = JSON.parse(where.value || "{}"); } catch (e) {}
    }
    const shot = await call("Page.captureScreenshot", { format: "png" });
    if (shot && shot.result && shot.result.data)
      shots.push({ name: s.name || "shot", png_base64: shot.result.data });
  }

  ws.close(); reap();
  try { fs.rmSync(dir, { recursive: true, force: true }); } catch (e) {}
  done({ errors: errors.slice(0, 8), measure, widgets, tests, shots, strip, framing, settling, altered: kept });
})().catch(e => done({ fatal: String(e && e.stack || e) }, 2));
