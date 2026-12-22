/* What is wrong with a widget that you can only learn by rendering it.
 *
 * Injected into the page and called as auditWidgets(window). Returns one row
 * per problem, each naming the widget's data-section so it can be handed back
 * to whoever built it.
 *
 * These are the checks a screenshot is supposed to catch and does not, because
 * nobody looks at a screenshot with a colour-picker. The first real course
 * shipped three widgets with near-black text on the house's dark panel — the
 * numbers were on screen, correctly computed, and invisible.
 */
function auditWidgets(win) {
  var doc = win.document, out = [];
  var add = function (sec, what, detail, extra) {
    out.push(Object.assign({ section: sec, what: what, detail: detail }, extra || {}));
  };
  var rgb = function (s) {
    var m = String(s).match(/-?[\d.]+/g) || [0, 0, 0];
    return [+m[0], +m[1], +m[2], m[3] === undefined ? 1 : +m[3]];
  };
  var lum = function (c) {
    var a = c.slice(0, 3).map(function (v) {
      v /= 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
    });
    return 0.2126 * a[0] + 0.7152 * a[1] + 0.0722 * a[2];
  };
  /* The background a reader actually sees behind this text. Walks up until it
     finds an opaque colour OR a gradient — the house's dark panels are
     gradients, and a check that only reads backgroundColor walks straight past
     them and reports white. */
  var bgOf = function (el) {
    var n = el;
    while (n && n.nodeType === 1) {
      var st = win.getComputedStyle(n);
      var b = rgb(st.backgroundColor);
      if (b[3] > 0.1) return b;
      var bi = st.backgroundImage;
      if (bi && bi !== "none") {
        var m = bi.match(/rgba?\([^)]+\)/);
        if (m) return rgb(m[0]);
      }
      n = n.parentElement;
    }
    return [255, 255, 255, 1];
  };
  var ratio = function (fg, bg) {
    var a = lum(fg), b = lum(bg);
    return (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
  };
  var ownText = function (el) {
    var s = "";
    for (var i = 0; i < el.childNodes.length; i++)
      if (el.childNodes[i].nodeType === 3) s += el.childNodes[i].nodeValue;
    return s.replace(/\s+/g, " ").trim();
  };

  var boxes = doc.querySelectorAll("[data-wb-added].visualization-container, [data-section][data-narrate='visual']");
  [].forEach.call(boxes, function (box) {
    var sec = box.getAttribute("data-section") || "?";
    var seen = {};

    [].forEach.call(box.querySelectorAll("*"), function (el) {
      var t = ownText(el);
      if (!t) return;
      var st;
      try { st = win.getComputedStyle(el); } catch (e) { return; }
      if (st.display === "none" || st.visibility === "hidden") return;
      var r = el.getBoundingClientRect();
      if (r.width < 2 || r.height < 2) return;

      /* Invisible because it is nearly the colour of what is behind it. 4.5 is
         the readable floor for body text, 3 for large; anything under 3 is not
         a judgement call. */
      var cr = ratio(rgb(st.color), bgOf(el));
      if (cr < 3) {
        var key = "contrast:" + st.color;
        if (!seen[key]) {
          seen[key] = 1;
          add(sec, "text nobody can read",
              "contrast " + cr.toFixed(1) + ":1 — " + st.color + " on " +
              "rgb(" + bgOf(el).slice(0, 3).map(Math.round).join(",") + "). " +
              "“" + t.slice(0, 40) + "”. 4.5:1 is the floor.",
              { fix: "do not pick a colour — put this in `.vis-surface-dark`, " +
                     "`.vis-surface-light` or `.vis-surface-card` and let it inherit. " +
                     "Inside one, use `.vis-muted` for secondary text, `.vis-value` " +
                     "for a number and `.vis-chip-good/-warn/-bad` for status. On a " +
                     "canvas, use #f1f5fb or #c3cbe4 on dark and #16202e or #475569 " +
                     "on light." });
        }
      }
      /* Faded to the point of absence by opacity rather than colour. */
      if (+st.opacity > 0 && +st.opacity < 0.35 && !seen["op"]) {
        seen["op"] = 1;
        add(sec, "text faded almost to nothing",
            "opacity " + st.opacity + " on “" + t.slice(0, 30) + "”");
      }
    });

    /* Drawn but never sized: the blank frame. */
    [].forEach.call(box.querySelectorAll("canvas"), function (c) {
      if (c.getBoundingClientRect().height < 4)
        add(sec, "a canvas with no height", "id=" + (c.id || "(none)"));
    });

    /* A `cursor: default` button was checked here and the check is deliberately
       gone. It is a matter of taste, not a defect — the button works, and a
       browser's default cursor over a real <button> misleads nobody. Every
       widget without the house button class tripped it, and a gate that fires
       on a judgement call sends work back for ever without improving anything.
       Taste belongs to the reviewer, which reads the code and can weigh it.
       What stays here is only what is not arguable: text nobody can read, a
       canvas with no height, content off its own edges. */

    /* Off its own edges. */
    if (box.scrollWidth > box.clientWidth + 2) {
      var st2 = win.getComputedStyle(box);
      if (st2.overflowX !== "auto" && st2.overflowX !== "scroll")
        add(sec, "the widget is wider than its box",
            box.scrollWidth + "px of content in " + box.clientWidth + "px, no scroll");
    }
  });
  return out;
}
if (typeof module !== "undefined") module.exports = { auditWidgets: auditWidgets };
