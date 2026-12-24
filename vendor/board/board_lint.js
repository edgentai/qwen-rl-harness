/* The whiteboard's own layout and checks, without a browser.
 *
 *     echo '{"script": {...}}' | node vendor/board/board_lint.js
 *     node vendor/board/board_lint.js --serve      one script per line in, one report per line out
 */
const fs = require("fs"), path = require("path"), vm = require("vm");
const HERE = __dirname;
global.window = global;
vm.runInThisContext(fs.readFileSync(path.join(HERE, "rough.js"), "utf8") + "\nglobal.rough = rough;", { filename: "rough.js" });
vm.runInThisContext(fs.readFileSync(path.join(HERE, "board-engine.js"), "utf8"), { filename: "board-engine.js" });
const fonts = JSON.parse(fs.readFileSync(path.join(HERE, "board-fonts.json"), "utf8"));
function report(text) {
  try {
    return window.FlowBoard.lint(JSON.parse(text || "{}").script || {}, fonts);
  } catch (e) {
    return { problems: ["the board could not be laid out: " + (e && e.message)], warnings: [], elements: [] };
  }
}
if (process.argv.includes("--serve")) {
  const lines = require("readline").createInterface({ input: process.stdin, terminal: false });
  lines.on("line", (l) => { const r = report(l); process.stdout.write(JSON.stringify({ problems: r.problems, warnings: r.warnings }) + "\n"); });
} else {
  let input = "";
  process.stdin.on("data", d => { input += d; });
  process.stdin.on("end", () => process.stdout.write(JSON.stringify(report(input))));
}
