/* Standalone whiteboard linter (vendored from ai-tutor-v2).
 *
 *     echo '{"script": {...}}' | node vendor/board/board_lint.js
 */
const fs = require("fs"), path = require("path"), vm = require("vm");
const HERE = __dirname;
global.window = global;
vm.runInThisContext(
  fs.readFileSync(path.join(HERE, "rough.js"), "utf8") + "\nglobal.rough = rough;",
  { filename: "rough.js" }
);
vm.runInThisContext(
  fs.readFileSync(path.join(HERE, "board-engine.js"), "utf8"),
  { filename: "board-engine.js" }
);
const fonts = JSON.parse(fs.readFileSync(path.join(HERE, "board-fonts.json"), "utf8"));
let input = "";
process.stdin.on("data", d => { input += d; });
process.stdin.on("end", () => {
  let out;
  try {
    const job = JSON.parse(input || "{}");
    out = window.FlowBoard.lint(job.script || {}, fonts);
  } catch (e) {
    out = { problems: ["the board could not be laid out: " + (e && e.message)], warnings: [], elements: [] };
  }
  process.stdout.write(JSON.stringify(out));
});
