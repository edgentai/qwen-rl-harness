/* What a rendered page is doing wrong, measured rather than guessed.
 *
 * Every rule in here was added after a real defect shipped — labels landing on
 * each other, an SVG drawing outside its viewBox, a canvas that never drew, two
 * graphs overlapping, a page that scrolls sideways on a phone. Rewriting it from
 * scratch would quietly drop the ones nobody remembers the reason for, so it is
 * only ever added to.
 *
 * This is the only copy. It used to be duplicated in the browser agent that has
 * since been deleted; `tests/pagelab/test_theme_and_measure_match.py` checks the
 * rules are all still declared.
 *
 * Injected into the page and called as measureRendered(window).
 */
var WB = "data-wb";

function measureRendered(win) {
  var doc = win.document;
  var vw = win.innerWidth || 0, vh = win.innerHeight || 0;
  var out = { viewport: { width: vw, height: vh }, problems: [], text_sizes: {} };

  var de = doc.documentElement, body = doc.body;
  out.page_height = Math.max(de.scrollHeight || 0, body ? body.scrollHeight : 0);
  var pageWide = Math.max(de.scrollWidth || 0, body ? body.scrollWidth : 0);
  if (pageWide > vw + 1) {
    out.problems.push({ what: "the page scrolls sideways",
      detail: pageWide + "px of content in a " + vw + "px viewport",
      why: "something inside is wider than the screen — usually a table, a pre, or a fixed width" });
  }

  var els = doc.querySelectorAll("[" + WB + "]");
  out.blocks = els.length;
  [].forEach.call(els, function (el) {
    var style;
    try { style = win.getComputedStyle(el); } catch (e) { return; }
    if (!style || style.display === "none" || style.visibility === "hidden") return;

    var r = el.getBoundingClientRect();
    var id = { block: parseInt(el.getAttribute(WB), 10), tag: el.tagName.toLowerCase() };

    /* A block with words in it that occupies no space is the blank frame. */
    var hasContent = (el.textContent || "").trim().length > 0 || el.querySelector("img,canvas,svg,video");
    if (hasContent && r.height < 1) {
      out.problems.push({ what: "renders with no height", block: id.block, tag: id.tag,
        detail: "it has content but occupies 0px" });
    }
    /* Content wider than its own box is the clipped table. */
    if (el.scrollWidth > el.clientWidth + 1 && style.overflowX !== "auto" && style.overflowX !== "scroll") {
      out.problems.push({ what: "its content is wider than it is", block: id.block, tag: id.tag,
        detail: el.scrollWidth + "px of content in a " + el.clientWidth + "px box",
        why: "it will be visually cut off; a scroll container or a narrower layout fixes it" });
    }
    if (r.width > 0 && r.right > vw + 1) {
      out.problems.push({ what: "extends past the right edge", block: id.block, tag: id.tag,
        detail: "ends at " + Math.round(r.right) + "px in a " + vw + "px viewport" });
    }

    var size = style.fontSize;
    if (size && (el.textContent || "").trim()) out.text_sizes[size] = (out.text_sizes[size] || 0) + 1;
  });

  /* Labels that landed on top of each other, inside anything this run built.
     The one visual defect class the other rules cannot see: the container has
     height, nothing is clipped, the canvas drew — and two axis labels sit on
     the same pixels. Text-bearing leaves only, and only a real overlap (>35%
     of the smaller box): a label over a shaded REGION is design, a label over
     a label is a defect. */
  /* Whole blocks sitting on top of each other. In-flow siblings can never
     intersect, so any real intersection means absolute positioning, a negative
     margin, or drawn content escaping its box — the "graphs overlapping" class
     a reader sees instantly and a text-label check never will. */
  var flow = [];
  [].forEach.call(doc.querySelectorAll("[" + WB + "]"), function (el) {
    var st2; try { st2 = win.getComputedStyle(el); } catch (e) { return; }
    if (!st2 || st2.display === "none" || st2.visibility === "hidden") return;
    if (el.parentElement && el.parentElement.closest && el.parentElement.closest("[" + WB + "]")) return;
    var rr = el.getBoundingClientRect();
    if (rr.width < 4 || rr.height < 4) return;
    flow.push({ el: el, r: rr, i: el.getAttribute(WB) });
  });
  for (var fi = 0; fi < flow.length; fi++) {
    var B1 = flow[fi], B2 = flow[fi + 1];
    if (!B2) break;
    var oy2 = Math.min(B1.r.bottom, B2.r.bottom) - Math.max(B1.r.top, B2.r.top);
    var ox2 = Math.min(B1.r.right, B2.r.right) - Math.max(B1.r.left, B2.r.left);
    if (oy2 > 14 && ox2 > 40) {
      out.problems.push({ what: "two blocks overlap each other",
        blocks: [B1.i, B2.i],
        detail: Math.round(oy2) + "px of vertical overlap between block " + B1.i +
                " and block " + B2.i,
        why: "an absolutely-positioned piece, a negative margin, or drawn content taller than its box" });
      if (out.problems.length > 30) break;
    }
  }

  /* SVG whose drawing escapes the element's own layout box: the layout is
     honest, the picture is not, and it lands on whatever comes next. */
  [].forEach.call(doc.querySelectorAll("svg"), function (sv) {
    var rr2 = sv.getBoundingClientRect();
    var bb = null;
    try { bb = sv.getBBox ? sv.getBBox() : null; } catch (e) { bb = null; }
    if (!bb || !rr2.width || !sv.viewBox || !sv.viewBox.baseVal || !sv.viewBox.baseVal.width) return;
    var vb = sv.viewBox.baseVal;
    var overW = (bb.x + bb.width) - (vb.x + vb.width);
    var overH = (bb.y + bb.height) - (vb.y + vb.height);
    if (overW > vb.width * 0.06 || overH > vb.height * 0.06) {
      out.problems.push({ what: "an svg draws outside its viewBox",
        where: (sv.closest("[data-section]") && sv.closest("[data-section]").getAttribute("data-section")) || "svg",
        detail: "content extends " + Math.round(Math.max(overW, 0)) + "x" +
                Math.round(Math.max(overH, 0)) + " units past the declared viewBox",
        why: "whatever is drawn out there is clipped or lands on the neighbouring block" });
    }
  });

  var GEO_BOXES = "[data-wb-added], .visualization-container, .vis-workspace";
  doc.querySelectorAll(GEO_BOXES)
    .forEach(function (box) {
      /* A vis-workspace inside a visualization-container matches too; scanning
         both scans every leaf twice and reports every collision twice. The
         outermost matching box owns the scan. */
      if (box.parentElement && box.parentElement.closest &&
          box.parentElement.closest(GEO_BOXES)) return;
      var leaves = [];
      box.querySelectorAll("text, tspan, span, p, h3, h4, h5, label, button, td, th, li")
        .forEach(function (el) {
          if (leaves.length >= 40) return;
          if (el.children.length > 2) return;                    /* not a leaf */
          var t = (el.textContent || "").replace(/\s+/g, " ").trim();
          if (t.length < 2) return;
          var r2 = el.getBoundingClientRect();
          if (r2.width < 2 || r2.height < 2) return;
          leaves.push({ el: el, r: r2, t: t.slice(0, 30) });
        });
      var reported = 0;
      for (var i2 = 0; i2 < leaves.length && reported < 3; i2++) {
        for (var j2 = i2 + 1; j2 < leaves.length && reported < 3; j2++) {
          var A = leaves[i2], B = leaves[j2];
          if (A.el.contains(B.el) || B.el.contains(A.el)) continue;
          var ox = Math.min(A.r.right, B.r.right) - Math.max(A.r.left, B.r.left);
          var oy = Math.min(A.r.bottom, B.r.bottom) - Math.max(A.r.top, B.r.top);
          if (ox <= 0 || oy <= 0) continue;
          var inter = ox * oy;
          var small = Math.min(A.r.width * A.r.height, B.r.width * B.r.height);
          if (small <= 0 || inter / small < 0.35) continue;
          out.problems.push({ what: "two labels overlap",
            where: box.getAttribute("data-section") || box.getAttribute(WB) || box.tagName.toLowerCase(),
            detail: "\u201c" + A.t + "\u201d and \u201c" + B.t + "\u201d share " +
                    Math.round(100 * inter / small) + "% of the smaller one\u2019s box" });
          reported++;
        }
      }
    });

  /* Did the drawn things draw? This is the squished-canvas class, and no amount
     of markup reading reaches it. */
  var canvases = doc.querySelectorAll("canvas");
  [].forEach.call(canvases, function (cv) {
    var r = cv.getBoundingClientRect();
    var blank = null;
    try {
      var ctx = cv.getContext("2d");
      var px = ctx.getImageData(0, 0, Math.max(1, cv.width), Math.max(1, cv.height)).data;
      blank = true;
      for (var i = 3; i < px.length; i += 4) { if (px[i] !== 0) { blank = false; break; } }
    } catch (e) { blank = null; }        /* tainted or 3d — cannot say, so do not */
    if (blank === true) {
      out.problems.push({ what: "a canvas never drew anything", id: cv.id || undefined,
        detail: "it is " + cv.width + "x" + cv.height + " and every pixel is transparent" });
    } else if (r.height < 1) {
      out.problems.push({ what: "a canvas has no height on the page", id: cv.id || undefined });
    }
  });

  var imgs = doc.querySelectorAll("img");
  [].forEach.call(imgs, function (im) {
    if (im.complete && !im.naturalWidth) {
      out.problems.push({ what: "an image did not load", src: String(im.getAttribute("src") || "").slice(0, 120) });
    }
  });

  /* Anything the page's own scripts threw. A widget that fails on line one
     looks exactly like a widget that was never written. */
  if (win.__wbErrors && win.__wbErrors.length) {
    /* Cross-origin script failures are the SANDBOX, not the page. A CDN blocked
       here reports the opaque "Script error. @ :0" — no file, no line, nothing
       to fix — and it is indistinguishable from a real bug unless it is named.
       Two runs in a row spent their budget on it: one deleted the maths loader
       to silence it and shipped raw LaTeX; the next burned thirteen turns
       inspecting every script tag on the page. Separate them here, once, where
       the measurement is taken. */
    var sandbox = [], real = [];
    win.__wbErrors.forEach(function (e) {
      var msg = String(e);
      if (/^Script error\.?\s*(@\s*:0)?$/i.test(msg.trim()) ||
          /cross-?origin|blocked by CORS|ERR_BLOCKED|Failed to load resource/i.test(msg))
        sandbox.push(msg);
      else real.push(msg);
    });
    if (sandbox.length) {
      out.sandbox_notices = sandbox.slice(0, 4);
      out.sandbox_note = sandbox.length + " opaque cross-origin error(s) — this frame blocks " +
        "third-party scripts, so a CDN you load reports exactly this and nothing more. It is " +
        "the sandbox, not your page. Do NOT remove the script, add crossorigin, or investigate " +
        "further: the reader's browser loads it normally. Ignore these.";
    }
    if (real.length) {
      out.script_errors = real.slice(0, 10);
      out.problems.push({ what: "the page's own javascript threw",
        detail: real.length + " error(s)", why: "see script_errors" });
    }
  }

  out.counts = { canvases: canvases.length, images: imgs.length,
                 problems: out.problems.length };
  return out;
}

if (typeof module !== "undefined") module.exports = { measureRendered: measureRendered, SOURCE: measureRendered.toString() };
