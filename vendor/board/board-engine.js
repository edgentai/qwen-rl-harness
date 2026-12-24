/* The board: a tutor that writes while it talks.
 *
 *     <script src="/vendor/rough/rough.js"></script>
 *     <script src="/board/board-engine.js"></script>
 *     const fonts = await FlowBoard.loadFonts('/board/board-fonts.json');
 *     const board = FlowBoard.create(el, { fonts, getAudio: text => Promise<url|null>, onSelect, onState });
 *     board.load(script); board.play();
 *
 *     FlowBoard.lint(script, fonts)  → { problems, warnings, elements }   (no DOM needed)
 *
 * A script is a list of beats. Each beat is a sentence to SAY and a few things
 * to DRAW while it is said:
 *
 *   { "title": "…", "beats": [
 *       { "say": "…", "board": "new"?, "draw": [
 *           { "write": "short words", "id"?, "at"?, "size"?: "s|m|l", "color"? },
 *           { "formula": "TeX", "id"?, "at"?, "size"?, "color"? },
 *           { "flow": "graph LR; a[x] --> b[y]", "id"?, "at"? },
 *           { "plot": { "x": {label, min, max}, "y": {…}, "points"?, "lines"?, "regions"?, "curves"? }, "id"?, "at"?, "size"? },
 *           { "plot_add": "<id>", "points"?, "lines"?, "regions"?, "curves"?, "bars"? },
 *           { "blocks": { "row" | "col": [ … ], "links": [ [from, to, label?] ] }, "id"?, "at"?, "first"?: [parts] },
 *           { "grid": { "rows": [[…]], "row_names"?, "col_names"?, "title"? }, "id"?, "at"?, "first"? },
 *           { "graph": { "layers": [[…]] | "nodes": [{id, x, y}], "edges"? }, "id"?, "at"?, "first"? },
 *           { "timeline": { "lanes": [ {name, bars: [{from, to, label}]} ], "breaks"?, "unit"? }, "id"?, "at"?, "first"? },
 *           { "more": "<id>", "parts"?: […] }, { "fill": "<id>", "cells": [[row, col, text]] },
 *           { "shade" | "trace": "<id>", "part" | "parts" },
 *           { "box" | "circle" | "underline": "<id>", "part"?: "TeX inside it", "color"? },
 *           { "arrow": { "from": "<id>", "to": "<id>" }, "label"?: "…", "color"? },
 *           { "point": "<id>", "part"? },
 *           { "erase": "<id>" | "all" } ] } ] }
 *
 * The model never gives a coordinate. `at` names a place — top, middle, bottom,
 * left, right, top-right, bottom-left … — or a neighbour: below:<id>,
 * right-of:<id>, left-of:<id>, above:<id>. With no `at`, writing continues below
 * the last thing written, as a person writes down a board.
 *
 * Everything is drawn as pen strokes: words in a single-stroke print hand
 * (EMS Tech), formulas laid out here and written in the same hand (Greek and
 * symbols from the Hershey fonts), boxes, circles and arrows by rough.js. The pen
 * traces each stroke at a speed fitted to the length of the beat's audio, so the
 * hand and the voice finish together.
 */
(function () {
  'use strict';

  var W = 1600, H = 900, MARGIN = 50, HEADER = 78;
  var COLORS = { blue: '#1d4ed8', black: '#1f2937', red: '#dc2626', green: '#15803d',
                 orange: '#c2410c', purple: '#7e22ce' };
  var SIZES = { s: 30, m: 40, l: 54 };
  var FORMULA_SIZES = { s: 36, m: 46, l: 60 };
  var GAP = 34;
  var REGIONS = {
    top:            [MARGIN, HEADER, W - MARGIN, 330],
    middle:         [MARGIN, 330, W - MARGIN, 600],
    centre:         [MARGIN, 330, W - MARGIN, 600],
    center:         [MARGIN, 330, W - MARGIN, 600],
    bottom:         [MARGIN, 600, W - MARGIN, H - MARGIN],
    left:           [MARGIN, HEADER, 770, H - MARGIN],
    right:          [830, HEADER, W - MARGIN, H - MARGIN],
    'top-left':     [MARGIN, HEADER, 770, 450],
    'top-right':    [830, HEADER, W - MARGIN, 450],
    'bottom-left':  [MARGIN, 470, 770, H - MARGIN],
    'bottom-right': [830, 470, W - MARGIN, H - MARGIN]
  };
  var FLOW_LABEL_W = 220;      // an edge's label wraps at this width
  var MIN_FLOW_SCALE = 0.6;    // a diagram shrunk further than this cannot be read: it takes a clean board instead
  var MAX_WRITE = 70;          // characters in one `write`; the voice says the long part
  var INK_SPEED = [0.45, 2.6]; // board units per ms: slowest and fastest the pen will write
  var TRAVEL_SPEED = 4.0;      // pen lifted, moving to the next stroke

  // ── small things ──────────────────────────────────────────────────────────
  function rng(seed) {   // mulberry32: the same script always looks the same
    var a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      var t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function hash(s) {
    var h = 2166136261;
    for (var i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); }
    return h >>> 0;
  }
  function bbox() { return [Infinity, Infinity, -Infinity, -Infinity]; }
  function grow(b, x, y) { if (x < b[0]) b[0] = x; if (y < b[1]) b[1] = y; if (x > b[2]) b[2] = x; if (y > b[3]) b[3] = y; }
  function union(a, b) { return [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.max(a[2], b[2]), Math.max(a[3], b[3])]; }
  function pad(b, p) { return [b[0] - p, b[1] - p, b[2] + p, b[3] + p]; }
  function bw(b) { return b[2] - b[0]; }
  function bh(b) { return b[3] - b[1]; }
  function overlapArea(a, b) {
    var w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]), h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
    return (w > 0 && h > 0) ? w * h : 0;
  }
  function polyLen(p) {
    var L = 0;
    for (var i = 2; i < p.length; i += 2) L += Math.hypot(p[i] - p[i - 2], p[i + 1] - p[i - 1]);
    return L;
  }
  function color(c) { return COLORS[c] || (typeof c === 'string' && /^#[0-9a-f]{3,8}$/i.test(c) ? c : COLORS.blue); }

  // ── glyphs ────────────────────────────────────────────────────────────────
  // Every glyph: polylines in units of cap height, baseline 0, y down; `w` its
  // advance. Greek and symbols come from Hershey fonts drawn a little larger
  // than the hand, so they are scaled to sit with it.
  var FONT_SCALE = { hand: 1, greek: 0.86, math: 0.72 };
  // Two glyphs the hand font gets wrong for a board. Its full stop is a speck
  // (0.5 read as 05, C4.5 as C45): here it is a dot a pen would make. Its
  // capital I stands outside its own width, on top of the next letter.
  var DOT = { w: 0.27, s: [[0.11, -0.075, 0.155, -0.095, 0.185, -0.05, 0.145, -0.012, 0.105, -0.04, 0.125, -0.085]] };
  var fixedI = null, EXTRA = null;
  // Signs the fonts have no stroke for, or only a speck (a multiplication dot that cannot be seen turns 1·3 into 13).
  function extraGlyphs(fonts) {
    var dot = function (x, y) { return DOT.s[0].map(function (v, i) { return i % 2 ? v + 0.052 + y : v - 0.145 + x; }); };
    var ring = function (x, y, r, turns) { var o = []; for (var k = 0, n = 14 * (turns || 1); k <= n; k++) { var q = r * (turns ? k / n : 1), a = k / 14 * 2 * Math.PI; o.push(x + q * Math.cos(a), y + q * Math.sin(a)); } return o; };
    var wave = function (y) { return [0.06, y + 0.04, 0.17, y - 0.05, 0.3, y - 0.01, 0.43, y + 0.04, 0.55, y - 0.05]; };
    var e = { '·': { w: 0.32, s: [dot(0.16, -0.4)] }, ':': { w: 0.3, s: [dot(0.15, -0.52), dot(0.15, -0.06)] },
      ';': { w: 0.3, s: [dot(0.16, -0.52), [0.17, -0.08, 0.15, 0.06, 0.08, 0.17]] }, '≈': { w: 0.66, s: [wave(-0.5), wave(-0.27)] },
      '•': { w: 0.42, s: [ring(0.21, -0.38, 0.1, 3)] }, '●': { w: 0.66, s: [ring(0.33, -0.4, 0.24, 5)] }, '○': { w: 0.66, s: [ring(0.33, -0.4, 0.24)] },
      '■': { w: 0.66, s: [[0.09, -0.64, 0.57, -0.64, 0.57, -0.16, 0.09, -0.16, 0.09, -0.64], [0.09, -0.52, 0.57, -0.52, 0.57, -0.4, 0.09, -0.4, 0.09, -0.28, 0.57, -0.28]] },
      '□': { w: 0.66, s: [[0.09, -0.64, 0.57, -0.64, 0.57, -0.16, 0.09, -0.16, 0.09, -0.64]] },
      '✓': { w: 0.8, s: [[0.06, -0.34, 0.26, -0.04, 0.72, -0.86]] }, '✗': { w: 0.7, s: [[0.08, -0.74, 0.6, -0.06], [0.6, -0.76, 0.08, -0.04]] },
      '⇒': { w: 1, s: [[0.06, -0.47, 0.78, -0.47], [0.06, -0.27, 0.78, -0.27], [0.64, -0.62, 0.92, -0.37, 0.64, -0.12]] },
      '↔': { w: 1, s: [[0.06, -0.37, 0.94, -0.37], [0.24, -0.53, 0.06, -0.37, 0.24, -0.21], [0.76, -0.53, 0.94, -0.37, 0.76, -0.21]] },
      '⊕': { w: 0.76, s: [ring(0.38, -0.4, 0.3), [0.08, -0.4, 0.68, -0.4], [0.38, -0.7, 0.38, -0.1]] },
      '⊗': { w: 0.76, s: [ring(0.38, -0.4, 0.3), [0.17, -0.61, 0.59, -0.19], [0.59, -0.61, 0.17, -0.19]] } };
    e['✔'] = e['✓']; e['✘'] = e['✗'];
    e['⇔'] = { w: 1.1, s: [[0.2, -0.47, 0.9, -0.47], [0.2, -0.27, 0.9, -0.27], [0.3, -0.62, 0.04, -0.37, 0.3, -0.12], [0.8, -0.62, 1.06, -0.37, 0.8, -0.12]] };
    e['⟂'] = e['⊥'] = { w: 0.7, s: [[0.35, -0.74, 0.35, -0.02], [0.06, -0.02, 0.64, -0.02]] };
    e['₹'] = { w: 0.68, s: [[0.08, -0.78, 0.6, -0.78], [0.08, -0.58, 0.6, -0.58], [0.1, -0.78, 0.3, -0.77, 0.42, -0.66, 0.41, -0.5, 0.28, -0.4, 0.1, -0.39, 0.46, 0]] };
    e['␣'] = { w: 0.6, s: [[0.06, -0.14, 0.06, 0.04, 0.54, 0.04, 0.54, -0.14]] };
    e['\u0302'] = { w: 0, s: [[-0.42, -0.8, -0.27, -0.96, -0.12, -0.8]] }; e['\u0304'] = { w: 0, s: [[-0.44, -0.84, -0.1, -0.85]] };
    // The micro sign is typed as a letter of its own (µ, not the Greek μ): written as the Greek one, or “27 µs” reads “27 s”.
    if (fonts.greek['μ']) e['\u00b5'] = { w: fonts.greek['μ'].w * FONT_SCALE.greek, s: fonts.greek['μ'].s.map(function (q) { return q.map(function (v) { return v * FONT_SCALE.greek; }); }) };
    // Signs of the hand font drawn outside their own width, so on top of the next letter (±2 read as a crossed-out 2): moved into it.
    '±°²³¹{¢ºª¼½¾'.split('').forEach(function (ch) {
      var g = fonts.hand[ch], lo = Infinity, hi = -Infinity; if (!g || e[ch]) return;
      g.s.forEach(function (q) { q.forEach(function (v, i) { if (i % 2 === 0) { lo = Math.min(lo, v); hi = Math.max(hi, v); } }); });
      e[ch] = { w: hi - lo + 0.18, s: g.s.map(function (q) { return q.map(function (v, i) { return i % 2 ? v : v - lo + 0.09; }); }) };
    });
    var small = function (from, ch, dy) {
      var g = fonts.hand[from]; if (g && !e[ch]) e[ch] = { w: g.w * 0.6, s: g.s.map(function (q) { return q.map(function (v, i) { return i % 2 ? v * 0.58 + dy : v * 0.58; }); }) };
    };
    '0123456789+-nijktT'.split('').forEach(function (c, i) { var lo = '₀₁₂₃₄₅₆₇₈₉₊₋ₙᵢⱼₖₜ'[i], hi = '⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ⁿⁱʲᵏᵗᵀ'[i]; if (lo) small(c, lo, 0.2); if (!fonts.hand[hi]) small(c, hi, -0.5); });
    return e;
  }
  function glyph(fonts, ch) {
    if (!EXTRA || EXTRA.of !== fonts) { EXTRA = extraGlyphs(fonts); EXTRA.of = fonts; }
    if (EXTRA[ch]) return { g: EXTRA[ch], s: FONT_SCALE.hand };
    if (ch === '.' && fonts.hand['.']) return { g: DOT, s: FONT_SCALE.hand };
    if (ch === 'I' && fonts.hand.I) {
      if (!fixedI) fixedI = { w: 0.4, s: fonts.hand.I.s };
      return { g: fixedI, s: FONT_SCALE.hand };
    }
    if (fonts.hand[ch]) return { g: fonts.hand[ch], s: FONT_SCALE.hand };
    if (fonts.greek[ch]) return { g: fonts.greek[ch], s: FONT_SCALE.greek };
    if (fonts.math[ch]) return { g: fonts.math[ch], s: FONT_SCALE.math };
    return null;
  }

  // Handwriting: upright print, as a tutor prints on a whiteboard — each glyph
  // with its own small tilt, size and baseline wobble and every point nudged,
  // so no two letters are identical, as with a person. No italic slant.
  function handGlyph(fonts, ch, x, y, size, rand, upright) {
    var gl = glyph(fonts, ch);
    if (!gl) return null;
    var s = size * gl.s * (1 + (rand() - 0.5) * 0.06);
    var rot = (rand() - 0.5) * 0.045, slant = upright ? 0.0 : 0.015;
    var dy = (rand() - 0.5) * 0.05 * size, cr = Math.cos(rot), sr = Math.sin(rot);
    var jit = 0.012 * size, strokes = [];
    gl.g.s.forEach(function (p) {
      var q = [];
      for (var i = 0; i < p.length; i += 2) {
        var gx = p[i] * s, gy = p[i + 1] * s;
        gx -= gy * slant;
        var rx = gx * cr - gy * sr, ry = gx * sr + gy * cr;
        q.push(x + rx + (rand() - 0.5) * jit, y + dy + ry + (rand() - 0.5) * jit);
      }
      if (q.length === 2) q.push(q[0] + 0.6, q[1] + 0.6);   // a dot is a very short stroke
      strokes.push(q);
    });
    return { strokes: strokes, adv: gl.g.w * s };
  }

  // ── words ─────────────────────────────────────────────────────────────────
  // Characters a model types that the hand has no stroke for, as the hand writes them.
  var PLAIN = { '−': '-', '–': '-', '—': '-', '‒': '-', '‘': "'", '’': "'", '“': '"', '”': '"', '…': '...', '\u00a0': ' ' };
  function plain(text) {
    return String(text).replace(/[−–—‒‘’“”…\u00a0]/g, function (c) { return PLAIN[c]; });
  }
  function measureWord(fonts, word, size) {
    var w = 0;
    for (var i = 0; i < word.length; i++) {
      var gl = glyph(fonts, word[i]);
      w += gl ? gl.g.w * size * gl.s : size * 0.5;
    }
    return w;
  }
  // `align` (0 left, 0.5 centre, 1 right): lines of about one length, set to that side. Without it: as a person writes on, left.
  function layoutText(fonts, text, size, maxW, seed, align) {
    var rand = rng(seed), words = plain(text).split(/\s+/).filter(Boolean);
    // on a figure, "w = 1.01" stays on one line where it can
    if (align !== undefined) for (var q0 = 1; q0 + 1 < words.length; q0++) if (/^(=|≈|→|<|>|≤|≥|\+|×)$/.test(words[q0])) {
      var one = words[q0 - 1] + ' ' + words[q0] + ' ' + words[q0 + 1];
      if (measureWord(fonts, one, size) <= maxW) { words.splice(q0 - 1, 3, one); q0--; }
    }
    var space = size * 0.42, lineH = size * 1.55, wide = words.map(function (wd) { return measureWord(fonts, wd, size); });
    var wrap = function (most) {
      var out = [[]], lw = 0;
      words.forEach(function (wd, i) {
        if (out[out.length - 1].length && lw + space + wide[i] > most) { out.push([]); lw = 0; }
        lw += (out[out.length - 1].length ? space : 0) + wide[i];
        out[out.length - 1].push(wd);
      });
      return out;
    };
    var lines = wrap(maxW), widths = [];
    if (align !== undefined && lines.length > 1) {
      for (var lo = Math.max.apply(null, wide), hi = maxW, k0 = 0; k0 < 9 && hi > lo; k0++) { var md = (lo + hi) / 2; if (wrap(md).length <= lines.length) hi = md; else lo = md; }
      lines = wrap(hi);
    }
    var strokes = [], b = bbox(), y = size;           // baseline of the first line
    lines.forEach(function (ln, li) {
      var x = 0, from = strokes.length;
      ln.forEach(function (wd, wi) {
        if (wi) x += space * (0.9 + rand() * 0.2);
        for (var i = 0; i < wd.length; i++) {
          var g = handGlyph(fonts, wd[i], x, y, size, rand);
          if (!g) { x += size * 0.5; continue; }
          g.strokes.forEach(function (p) { strokes.push(p); });
          x += g.adv * (0.97 + rand() * 0.06);
        }
      });
      widths[li] = [from, strokes.length, x];
      y += lineH;
    });
    if (align && lines.length > 1) {
      var full = Math.max.apply(null, widths.map(function (q) { return q[2]; }));
      widths.forEach(function (q) { for (var i = q[0]; i < q[1]; i++) strokes[i] = strokes[i].map(function (v, k) { return k % 2 ? v : v + (full - q[2]) * align; }); });
    }
    strokes.forEach(function (p) { for (var k = 0; k < p.length; k += 2) grow(b, p[k], p[k + 1]); });
    if (!isFinite(b[0])) b = [0, 0, 1, size];
    b[1] = Math.min(b[1], 0); b[3] = Math.max(b[3], y - lineH + size * 0.3);
    return { strokes: strokes, bbox: b };
  }

  // ── formulas ──────────────────────────────────────────────────────────────
  // A small TeX: enough for the formulas a tutor writes on a board. A box is
  // { w, a, d, items: [{ p: polyline, src: [i0, i1] }] } in units of the
  // formula's size, baseline 0; `src` is the TeX the ink came from, so `part`
  // can find "\sigma'(z_3)" inside a formula and circle exactly that.
  var GREEK = { alpha: 'α', beta: 'β', gamma: 'γ', delta: 'δ', epsilon: 'ε', varepsilon: 'ε', zeta: 'ζ',
    eta: 'η', theta: 'θ', vartheta: 'θ', iota: 'ι', kappa: 'κ', lambda: 'λ', mu: 'μ', nu: 'ν', xi: 'ξ',
    pi: 'π', rho: 'ρ', sigma: 'σ', tau: 'τ', upsilon: 'υ', phi: 'φ', varphi: 'φ', chi: 'χ', psi: 'ψ',
    omega: 'ω', Gamma: 'Γ', Delta: 'Δ', Theta: 'Θ', Lambda: 'Λ', Xi: 'Ξ', Pi: 'Π', Sigma: 'Σ',
    Phi: 'Φ', Psi: 'Ψ', Omega: 'Ω' };
  var SYMBOL = { partial: '∂', nabla: '∇', infty: '∞', pm: '±', mp: '∓', times: '×', cdot: '·',
    div: '÷', leq: '≤', le: '≤', geq: '≥', ge: '≥', neq: '≠', ne: '≠', equiv: '≡', propto: '∝',
    to: '→', rightarrow: '→', leftarrow: '←', gets: '←', in: '∈',
    Rightarrow: '→', implies: '→', Longrightarrow: '→', longrightarrow: '→', mapsto: '→',
    Leftarrow: '←', Longleftarrow: '←', longleftarrow: '←', iff: '↔', Leftrightarrow: '↔', leftrightarrow: '↔',
    Longleftrightarrow: '↔', sim: '~', simeq: '≈', cong: '≈', forall: '∀', neg: '¬', lnot: '¬', circ: '∘',
    bullet: '•', ell: 'l', Vert: '‖', '|': '‖', lfloor: '⌊', rfloor: '⌋', lceil: '⌈', rceil: '⌉', colon: ':',
    cdotp: '·', land: '∧', wedge: '∧', lor: '∨', vee: '∨', ll: '≪', gg: '≫', cap: '∩', cup: '∪', subset: '⊂',
    supset: '⊃', perp: '⊥', exists: '∃', angle: '∠', approx: '≈', odot: '⊙', ast: '*', star: '*',
    prime: "'", lvert: '|', rvert: '|', mid: '|', vert: '|', top: 'T', intercal: 'T', ldots: '…',
    cdots: '…', dots: '…', langle: '⟨', rangle: '⟩', lbrace: '{', rbrace: '}', '{': '{', '}': '}',
    '%': '%', '$': '$', '#': '#', '&': '&', '_': '_' };
  var BIGOP = { sum: '∑', prod: '∏', int: '∫' };
  var NAMED = { log: 1, ln: 1, exp: 1, sin: 1, cos: 1, tan: 1, max: 1, min: 1, arg: 1, lim: 1, softmax: 1,
    det: 1, sign: 1, tanh: 1, sgn: 1 };
  var SPACING = { ',': 0.17, ':': 0.22, ';': 0.28, ' ': 0.28, quad: 1, qquad: 2, '!': -0.1 };
  var TEXTCMD = { text: 1, textrm: 1, mathrm: 1, textbf: 1, mathbf: 1, mathit: 1, textit: 1, operatorname: 1,
    mathsf: 1, boldsymbol: 1, bm: 1, mathcal: 1, mathbb: 1 };
  var ACCENT = { hat: 1, bar: 1, vec: 1, tilde: 1, dot: 1, overline: 1, widehat: 1 };
  var REL = '=≈≤≥≠≡∝→←∈⊂⊃<>';
  var MATH_OP = { '×': 1, '·': 1, '±': 1, '∓': 1, '÷': 1 };
  // A symbol from the Hershey maths font, centred on the maths axis.
  function mathGlyph(fonts, ch, rand) {
    var only = { hand: {}, greek: {}, math: {} };
    only.math[ch] = fonts.math[ch];
    var g = handGlyph(only, ch, 0, 0, 1, rand, true);
    if (!g) return null;
    var b = bbox();
    g.strokes.forEach(function (p) { for (var i = 0; i < p.length; i += 2) grow(b, p[i], p[i + 1]); });
    var dy = -0.36 - (b[1] + b[3]) / 2;
    g.strokes = g.strokes.map(function (p) { var q = p.slice(); for (var i = 1; i < q.length; i += 2) q[i] += dy; return q; });
    return g;
  }
  var BIN = '+−×·±∓÷⊙*';

  function tokenize(src) {
    var out = [], i = 0;
    while (i < src.length) {
      var c = src[i];
      if (c === '\\') {
        var m = /^\\([A-Za-z]+)/.exec(src.slice(i));
        if (m) { out.push({ t: 'cmd', v: m[1], i0: i, i1: i + m[0].length }); i += m[0].length; continue; }
        out.push({ t: 'cmd', v: src[i + 1] || '', i0: i, i1: i + 2 }); i += 2; continue;
      }
      if (/\s/.test(c)) { i++; continue; }
      out.push({ t: c === '{' || c === '}' || c === '^' || c === '_' || c === "'" || c === '[' || c === ']' ? c : 'ch',
                 v: c, i0: i, i1: i + 1 });
      i++;
    }
    return out;
  }

  function Formula(fonts, src, seed) {
    this.fonts = fonts; this.src = src; this.toks = tokenize(src); this.k = 0;
    this.rand = rng(seed); this.unsupported = [];
  }
  Formula.prototype.peek = function () { return this.toks[this.k]; };
  Formula.prototype.next = function () { return this.toks[this.k++]; };

  // boxes
  function hbox(boxes) {
    var w = 0, a = 0, d = 0, items = [];
    boxes.forEach(function (b) {
      b.items.forEach(function (it) {
        var p = it.p.slice();
        for (var i = 0; i < p.length; i += 2) p[i] += w;
        items.push({ p: p, src: it.src });
      });
      w += b.w; a = Math.max(a, b.a); d = Math.max(d, b.d);
    });
    return { w: w, a: a, d: d, items: items, cls: boxes.length === 1 ? boxes[0].cls : 'ord' };
  }
  function shift(b, dx, dy, s) {
    s = s || 1;
    return { w: b.w * s, a: b.a * s - dy, d: b.d * s + dy, cls: b.cls,
             items: b.items.map(function (it) {
               var p = [];
               for (var i = 0; i < it.p.length; i += 2) p.push(it.p[i] * s + dx, it.p[i + 1] * s + dy);
               return { p: p, src: it.src };
             }) };
  }
  function space(w) { return { w: w, a: 0, d: 0, items: [], cls: 'space' }; }
  function lineBox(p, src, w, a, d) { return { w: w, a: a, d: d, items: [{ p: p, src: src }], cls: 'ord' }; }

  Formula.prototype.charBox = function (ch, src, cls, upright) {
    var g = MATH_OP[ch] && this.fonts.math[ch] ? mathGlyph(this.fonts, ch, this.rand)
          : handGlyph(this.fonts, ch, 0, 0, 1, this.rand, upright !== false && !/[A-Za-z]/.test(ch));
    if (ch === '−' || ch === '-') {           // a real minus: a stroke on the maths axis
      var y = -0.36 + (this.rand() - 0.5) * 0.02;
      return { w: 0.62, a: 0.4, d: 0, cls: cls || 'bin', items: [{ p: [0.06, y, 0.56, y + (this.rand() - 0.5) * 0.02], src: src }] };
    }
    if (ch === '≈') {                          // two tildes, stacked
      var t1 = this.charBox('~', src), t2 = this.charBox('~', src);
      var top = shift(t1, 0, -0.14), bot = shift(t2, 0, 0.1);
      return { w: Math.max(top.w, bot.w), a: 0.6, d: 0, cls: 'rel', items: top.items.concat(bot.items) };
    }
    if (ch === '⊙') {
      var c = [], r = 0.26, cx = 0.34, cy = -0.36;
      for (var k = 0; k <= 24; k++) { var t = k / 24 * Math.PI * 2; c.push(cx + r * Math.cos(t), cy + r * Math.sin(t)); }
      return { w: 0.68, a: 0.62, d: 0, cls: 'bin', items: [{ p: c, src: src }, { p: [cx, cy, cx + 0.02, cy + 0.02], src: src }] };
    }
    if (ch === '↔') {                          // an arrow with a head at each end
      var y0 = -0.36;
      return { w: 1.0, a: 0.55, d: 0, cls: 'rel', items: [{ p: [0.06, y0, 0.94, y0], src: src },
        { p: [0.22, y0 - 0.14, 0.06, y0, 0.22, y0 + 0.14], src: src }, { p: [0.78, y0 - 0.14, 0.94, y0, 0.78, y0 + 0.14], src: src }] };
    }
    if (ch === '∘' || ch === '•') {
      var cc = [], rr = ch === '∘' ? 0.12 : 0.07;
      for (var q2 = 0; q2 <= 16; q2++) { var a2 = q2 / 16 * Math.PI * 2; cc.push(0.2 + rr * Math.cos(a2), -0.36 + rr * Math.sin(a2)); }
      return { w: 0.4, a: 0.5, d: 0, cls: 'bin', items: [{ p: cc, src: src }] };
    }
    if (ch === '∀') return { w: 0.66, a: 0.9, d: 0, cls: 'ord',
      items: [{ p: [0.04, -0.9, 0.32, 0.0, 0.6, -0.9], src: src }, { p: [0.15, -0.5, 0.49, -0.5], src: src }] };
    if (ch === '¬') return { w: 0.62, a: 0.5, d: 0, cls: 'ord', items: [{ p: [0.06, -0.45, 0.54, -0.45, 0.54, -0.25], src: src }] };
    if (ch === '∧' || ch === '∨') {
      var up = ch === '∧';
      return { w: 0.62, a: 0.62, d: 0, cls: 'bin', items: [{ p: up ? [0.06, -0.06, 0.31, -0.66, 0.56, -0.06] : [0.06, -0.66, 0.31, -0.06, 0.56, -0.66], src: src }] };
    }
    if (ch === '≪' || ch === '≫') {
      var l = ch === '≪', it = [];
      [0, 0.22].forEach(function (o) { it.push({ p: l ? [0.36 + o, -0.62, 0.06 + o, -0.36, 0.36 + o, -0.1] : [0.06 + o, -0.62, 0.36 + o, -0.36, 0.06 + o, -0.1], src: src }); });
      return { w: 0.72, a: 0.62, d: 0, cls: 'rel', items: it };
    }
    if ('⌊⌋⌈⌉'.indexOf(ch) >= 0) {
      var left = ch === '⌊' || ch === '⌈', floor = ch === '⌊' || ch === '⌋';
      var pp = left ? (floor ? [0.12, -0.9, 0.12, 0.12, 0.3, 0.12] : [0.3, -0.9, 0.12, -0.9, 0.12, 0.12])
                    : (floor ? [0.18, -0.9, 0.18, 0.12, 0.0, 0.12] : [0.0, -0.9, 0.18, -0.9, 0.18, 0.12]);
      return { w: 0.38, a: 0.9, d: 0.12, cls: left ? 'open' : 'close', items: [{ p: pp, src: src }] };
    }
    if (ch === '…') {
      var dots = [];
      for (var j = 0; j < 3; j++) dots.push({ p: [0.12 + j * 0.24, -0.05, 0.14 + j * 0.24, -0.03], src: src });
      return { w: 0.8, a: 0.1, d: 0, cls: 'ord', items: dots };
    }
    if (ch === '⟨' || ch === '⟩') {
      var l = ch === '⟨';
      return lineBox(l ? [0.3, -0.85, 0.08, -0.35, 0.3, 0.15] : [0.08, -0.85, 0.3, -0.35, 0.08, 0.15], src, 0.4, 0.85, 0.15);
    }
    if (!g) { this.unsupported.push(ch); return space(0.5); }
    var b = bbox();
    g.strokes.forEach(function (p) { for (var i = 0; i < p.length; i += 2) grow(b, p[i], p[i + 1]); });
    // A text font spaces digits and brackets for prose, which leaves `0 . 5`
    // and `( z )` on a board. In a formula a glyph takes its ink and a little air.
    var adv = g.adv, strokes = g.strokes;
    if (isFinite(b[0]) && /[0-9.,()\[\]|'×·±÷=+<>]/.test(ch)) {
      var side = /[.,']/.test(ch) ? 0.05 : /[()\[\]|]/.test(ch) ? 0.06 : 0.07, dx = side - b[0];
      strokes = strokes.map(function (p) { var q = p.slice(); for (var i = 0; i < q.length; i += 2) q[i] += dx; return q; });
      adv = (b[2] - b[0]) + 2 * side;
    }
    return { w: adv, a: Math.max(0.05, -b[1]), d: Math.max(0, b[3]), cls: cls || (REL.indexOf(ch) >= 0 ? 'rel' : BIN.indexOf(ch) >= 0 ? 'bin' : 'ord'),
             items: strokes.map(function (p) { return { p: p, src: src }; }) };
  };

  Formula.prototype.textBox = function (str, src) {
    var self = this, boxes = [];
    for (var i = 0; i < str.length; i++) {
      if (str[i] === ' ') { boxes.push(space(0.32)); continue; }
      boxes.push(self.charBox(str[i], src, 'ord', true));
    }
    var out = hbox(boxes); out.word = str.trim().length > 1;
    return out;
  };

  Formula.prototype.group = function () {          // after '{': until the matching '}'
    var list = this.list('}');
    if (this.peek() && this.peek().t === '}') this.next();
    return list;
  };
  Formula.prototype.rawGroup = function () {       // the literal text of a {…}
    var t = this.peek();
    if (!t || t.t !== '{') { var one = this.next(); return { s: one ? one.v : '', i0: one ? one.i0 : 0, i1: one ? one.i1 : 0 }; }
    var depth = 0, i0 = t.i0, i1 = t.i1;
    do {
      t = this.next();
      if (!t) break;
      if (t.t === '{') depth++;
      if (t.t === '}') depth--;
      i1 = t.i1;
    } while (depth > 0);
    return { s: this.src.slice(i0 + 1, i1 - 1), i0: i0, i1: i1 };
  };
  Formula.prototype.arg = function () {
    var t = this.peek();
    if (!t) return space(0);
    if (t.t === '{') { this.next(); return this.group(); }
    return this.atomBase();
  };

  Formula.prototype.atomBase = function () {
    var t = this.next(), src = [t.i0, t.i1], self = this;
    if (t.t === '{') return this.group();
    if (t.t === 'ch' || t.t === '[' || t.t === ']') {
      var ch = t.v === '-' ? '−' : t.v;
      return this.charBox(ch, src);
    }
    if (t.t === "'") return this.charBox("'", src);
    if (t.t !== 'cmd') return space(0);
    var v = t.v;
    if (v === 'frac' || v === 'dfrac' || v === 'tfrac' || v === 'cfrac') {
      var num = this.arg(), den = this.arg(), s = 0.82;
      var w = Math.max(num.w, den.w) * s + 0.24, axis = -0.36, gap = 0.16;
      var n = shift(num, (w - num.w * s) / 2, axis - gap - num.d * s, s);
      var dn = shift(den, (w - den.w * s) / 2, axis + gap + den.a * s, s);
      var wob = (this.rand() - 0.5) * 0.03;
      var bar = { w: w, a: 0, d: 0, items: [{ p: [0.04, axis + wob, w - 0.04, axis - wob], src: [t.i0, Math.max(den.i1 || t.i1, t.i1)] }] };
      var fr = { w: w + 0.12, a: Math.max(n.a, -axis), d: Math.max(dn.d, axis), items: n.items.concat(dn.items, bar.items), cls: 'ord' };
      fr.items.forEach(function (it) { for (var i = 0; i < it.p.length; i += 2) it.p[i] += 0.06; });
      return fr;
    }
    if (v === 'sqrt') {
      if (this.peek() && this.peek().t === '[') { while (this.peek() && this.peek().t !== ']') this.next(); this.next(); }
      var body = this.arg(), top = -(body.a + 0.14), bot = body.d + 0.06;
      var rad = [0, -0.32, 0.1, -0.38, 0.28, bot, 0.5, top, 0.62 + body.w + 0.06, top];
      var inner = shift(body, 0.6, 0);
      return { w: body.w + 0.8, a: -top + 0.04, d: bot, items: [{ p: rad, src: src }].concat(inner.items), cls: 'ord' };
    }
    if (TEXTCMD[v]) {
      var raw = this.rawGroup();
      if (v === 'text' || v === 'textrm' || v === 'textit' || v === 'operatorname') return this.textBox(raw.s, [raw.i0, raw.i1]);
      var sub = new Formula(this.fonts, raw.s, hash(raw.s));
      var inside = sub.list(null);
      inside.items.forEach(function (it) { it.src = [raw.i0, raw.i1]; });
      this.unsupported = this.unsupported.concat(sub.unsupported);
      return inside;
    }
    if (ACCENT[v]) {
      var base = this.arg(), y = -(base.a + 0.12), x0 = base.w * 0.15, x1 = base.w * 0.85;
      var mark = v === 'hat' || v === 'widehat' ? [x0, y + 0.08, (x0 + x1) / 2, y - 0.06, x1, y + 0.08]
               : v === 'dot' ? [(x0 + x1) / 2, y, (x0 + x1) / 2 + 0.02, y + 0.01]
               : v === 'vec' ? [x0, y, x1, y, x1 - 0.1, y - 0.07, x1, y, x1 - 0.1, y + 0.07]
               : v === 'tilde' ? [x0, y + 0.03, x0 + (x1 - x0) * 0.33, y - 0.05, x0 + (x1 - x0) * 0.66, y + 0.05, x1, y - 0.03]
               : [x0, y, x1, y];
      return { w: base.w, a: base.a + 0.2, d: base.d, items: base.items.concat([{ p: mark, src: src }]), cls: base.cls };
    }
    if (v === 'left' || v === 'right') {
      var dl = this.next();
      var dch = dl ? (dl.t === 'cmd' ? (SYMBOL[dl.v] || (dl.v === '{' ? '{' : dl.v === '}' ? '}' : dl.v === '|' ? '‖' : '')) : dl.v) : '';
      if (v === 'right') return { w: 0, a: 0, d: 0, items: [], cls: 'close', close: dch, src: src };
      var content = this.list('\\right'), closer = this.next();
      var cch = '';
      if (closer && closer.t === 'cmd' && closer.v === 'right') {
        var cd = this.next();
        cch = cd ? (cd.t === 'cmd' ? (SYMBOL[cd.v] || '') : cd.v) : '';
      }
      return this.fence(dch, content, cch, src);
    }
    if (BIGOP[v]) {
      var op = shift(this.charBox(BIGOP[v], src, 'op'), 0, 0.12, 1.45);
      var lo = null, hi = null;
      for (var q = 0; q < 2; q++) {
        var pk = this.peek();
        if (pk && pk.t === '_') { this.next(); lo = this.arg(); }
        else if (pk && pk.t === '^') { this.next(); hi = this.arg(); }
      }
      var parts = [op], width = op.w;
      if (lo) width = Math.max(width, lo.w * 0.65);
      if (hi) width = Math.max(width, hi.w * 0.65);
      var res = { w: width + 0.15, a: op.a, d: op.d, items: [], cls: 'op' };
      res.items = res.items.concat(shift(op, (width - op.w) / 2, 0).items);
      if (lo) { var L = shift(lo, (width - lo.w * 0.65) / 2, op.d + 0.1 + lo.a * 0.65, 0.65); res.items = res.items.concat(L.items); res.d = op.d + 0.15 + (lo.a + lo.d) * 0.65; }
      if (hi) { var Hh = shift(hi, (width - hi.w * 0.65) / 2, -op.a - 0.1 - hi.d * 0.65, 0.65); res.items = res.items.concat(Hh.items); res.a = op.a + 0.15 + (hi.a + hi.d) * 0.65; }
      return res;
    }
    if (NAMED[v]) return hbox([this.textBox(v, src), space(0.1)]);
    if (GREEK[v]) return this.charBox(GREEK[v], src, 'ord');
    if (SYMBOL[v] !== undefined) return this.charBox(SYMBOL[v], src);
    if (SPACING[v] !== undefined) return space(SPACING[v]);
    if (v === 'displaystyle' || v === 'limits' || v === 'nolimits' || v === 'big' || v === 'Big' ||
        v === 'bigg' || v === 'Bigg' || v === 'bigl' || v === 'bigr' || v === 'Bigl' || v === 'Bigr') return space(0);
    this.unsupported.push('\\' + v);
    return space(0.3);
  };

  Formula.prototype.fence = function (open, content, close, src) {
    var h = content.a + content.d + 0.2, top = -content.a - 0.1, bot = content.d + 0.1, self = this;
    function delim(ch, left) {
      if (!ch || ch === '.') return space(0.08);
      var x0 = left ? 0.3 : 0.05, x1 = left ? 0.08 : 0.27, p = [];
      if (ch === '(' || ch === ')') {
        for (var k = 0; k <= 16; k++) {
          var t = k / 16, y = top + t * (bot - top), bend = Math.sin(t * Math.PI);
          p.push((left ? x0 - (x0 - x1) * bend : x0 + (x1 - x0) * bend) + (self.rand() - 0.5) * 0.01, y);
        }
      } else if (ch === '[' || ch === ']') {
        p = left ? [0.28, top, 0.1, top, 0.1, bot, 0.28, bot] : [0.05, top, 0.23, top, 0.23, bot, 0.05, bot];
      } else if (ch === '|' || ch === '‖') {
        p = [0.15, top, 0.15, bot];
      } else {
        var cb = self.charBox(ch, src);
        return shift(cb, 0, 0, Math.max(1, h / 1.2));
      }
      return { w: 0.36, a: -top, d: bot, items: [{ p: p, src: src }], cls: left ? 'open' : 'close' };
    }
    return hbox([delim(open, true), content, delim(close, false)]);
  };

  Formula.prototype.atom = function () {
    var base = this.atomBase(), sup = null, sub = null, primes = 0;
    for (;;) {
      var t = this.peek();
      if (!t) break;
      if (t.t === "'") { this.next(); primes++; continue; }
      if (t.t === '^' && !sup) { this.next(); sup = this.arg(); continue; }
      if (t.t === '_' && !sub) { this.next(); sub = this.arg(); continue; }
      break;
    }
    if (base.cls === 'op' || (base.word && !primes && !sup && !sub)) return base;
    var boxes = [base];
    if (primes) {
      var pr = [];
      for (var i = 0; i < primes; i++) pr.push({ p: [0.22 + i * 0.14, -1.06, 0.15 + i * 0.14, -0.7], src: [0, 0] });       // clear of a wide letter: W' read as W
      boxes.push({ w: 0.18 + primes * 0.14, a: 1.06, d: 0, items: pr, cls: 'ord' });
    }
    if (sup || sub) {
      // clear of the ink before it: a letter's tail reaches past its width (z), a j's hook stands left of its own (z_j read as z)
      var ends = function (b, side) { return b.items.reduce(function (m, it) { for (var k = 0; k < it.p.length; k += 2) m = side * Math.max(side * m, side * it.p[k]); return m; }, side > 0 ? b.w : 0); };
      var s = 0.68, w = 0, items = [], a = base.a, d = base.d, off = function (b) { return Math.max(0, ends(base, 1) - base.w) + Math.max(0, -ends(b, -1) * s); };
      if (sup) { var S = shift(sup, 0.04 + off(sup), -Math.max(0.55, base.a - 0.35) - sup.d * s, s); items = items.concat(S.items); w = Math.max(w, S.w + off(sup)); a = Math.max(a, S.a); }
      if (sub) { var B = shift(sub, 0.06 + off(sub), Math.max(0.22, base.d + 0.05) + (sub.a * s) * 0.45, s); items = items.concat(B.items); w = Math.max(w, B.w + off(sub) + 0.04); d = Math.max(d, B.d); }
      boxes.push({ w: w + 0.06, a: a, d: d, items: items, cls: 'ord' });
    }
    var res = hbox(boxes);
    res.cls = base.cls;
    return res;
  };

  Formula.prototype.list = function (until) {
    var boxes = [];
    for (;;) {
      var t = this.peek();
      if (!t) break;
      if (until === '}' && t.t === '}') break;
      if (until === '\\right' && t.t === 'cmd' && t.v === 'right') break;
      if (t.t === '}') { this.next(); continue; }
      if (t.t === '^' || t.t === '_') { this.next(); this.arg(); continue; }  // a script with no base
      var colon = t.t === 'ch' && t.v === ':', atom = this.atom();
      if (colon) atom.colon = true;
      boxes.push(atom);
    }
    // the space a person leaves around = and + is part of the handwriting
    var spaced = [];
    boxes.forEach(function (b, i) {
      var gap = b.cls === 'rel' ? 0.3 : b.cls === 'bin' && i > 0 ? 0.2 : 0;
      if (gap && i > 0) {          // from where the ink before it ends: the tail of a hand-written word reaches past its own width
        var tail = boxes[i - 1].items.reduce(function (m, it) { for (var k = 0; k < it.p.length; k += 2) m = Math.max(m, it.p[k]); return m; }, 0);
        spaced.push(space(gap + (boxes[i - 1].word ? 0.14 : 0) + Math.max(0, tail - boxes[i - 1].w)));      // a word wants more air than a letter
      }
      spaced.push(b);
      if (gap && i < boxes.length - 1) spaced.push(space(gap));
      if (b.cls === 'ord' && i < boxes.length - 1 && boxes[i + 1].cls === 'ord') spaced.push(space(b.colon ? 0.26 : 0.04));
    });
    return hbox(spaced);
  };

  function layoutFormula(fonts, tex, size, seed) {
    var f = new Formula(fonts, tex, seed), box = f.list(null), strokes = [], spans = [], b = bbox();
    box.items.forEach(function (it) {
      var p = [];
      for (var i = 0; i < it.p.length; i += 2) {
        var x = it.p[i] * size, y = (it.p[i + 1] + box.a) * size;
        p.push(x, y); grow(b, x, y);
      }
      strokes.push(p); spans.push(it.src);
    });
    if (!isFinite(b[0])) b = [0, 0, size, size];
    return { strokes: strokes, spans: spans, bbox: [Math.min(0, b[0]), Math.min(0, b[1]), Math.max(box.w * size, b[2]), Math.max((box.a + box.d) * size, b[3])],
             unsupported: f.unsupported };
  }

  // `part` → the ink that came from that TeX: an exact match first, then one
  // that ignores spaces. In a flow, `part` is a node, and its box is the node's.
  function partBox(el, part) {
    if (el && el.kind === 'flow' && part) { var node = flowNode(el, part); return node ? flowNodeBox(el, node) : null; }
    if (el && el.kind === 'plot' && part) return plotPart(el, part);
    if (el && el.fig && part) { var fb = el.fig.box(part); return fb ? [fb[0] + el.x, fb[1] + el.y, fb[2] + el.x, fb[3] + el.y] : null; }
    if (!el || !el.spans || !part) return null;
    var src = el.tex, i = src.indexOf(part), j;
    if (i >= 0) j = i + part.length;
    else {
      var map = [], squeezed = '';
      for (var k = 0; k < src.length; k++) if (!/\s/.test(src[k])) { map.push(k); squeezed += src[k]; }
      var q = part.replace(/\s+/g, ''), at = squeezed.indexOf(q);
      if (at < 0) return null;
      i = map[at]; j = map[at + q.length - 1] + 1;
    }
    var b = bbox(), hit = false;
    el.strokes.forEach(function (p, n) {
      var s = el.spans[n];
      if (s && s[0] >= i && s[1] <= j && s[1] > s[0]) {
        hit = true;
        for (var m = 0; m < p.length; m += 2) grow(b, p[m] + el.x, p[m + 1] + el.y);
      }
    });
    return hit ? b : null;
  }
  // Why a `part` was not found, said so the fix call can act on it.
  function partMissing(el, part, id) {
    if (el.kind === 'flow') {
      var g = el.flow.graph;
      return '“' + part + '” is not a node of the flow ' + id + ' — name one of its nodes by its label: ' +
             g.order.map(function (n) { return '“' + g.nodes[n].label + '”'; }).join(', ');
    }
    if (el.kind === 'plot') return '“' + part + '” is not on the graph ' + id + ' — name one of its labels: ' + (el.plot.names.map(function (n) { return '“' + n + '”'; }).join(', ') || '(it has none)');
    if (el.fig) return '“' + part + '” is not a part of the ' + el.kind + ' ' + id + ' — its parts: ' + el.fig.names.slice(0, 24).map(function (n) { return '“' + n + '”'; }).join(', ') + (el.kind === 'grid' ? '' : ', and an arrow is “a -> b”');
    if (el.kind !== 'formula') return '“' + part + '”: only a formula or a diagram has parts — mark ' + id + ' whole, without "part"';
    return '“' + part + '” is not in ' + id + ' (“' + el.tex.slice(0, 50) + '”)';
  }

  // ── flow diagrams ─────────────────────────────────────────────────────────
  // A little of mermaid's flowchart syntax: `graph LR` / `graph TD`, nodes
  // a[box] a((circle)) a(rounded) a{diamond}, edges --> --- -.-> ==> with
  // -->|label|, -- label --> and -.label.->.
  function parseFlow(src) {
    var dir = 'LR', nodes = {}, order = [], edges = [];
    var parts = String(src).split(/;|\n/).map(function (s) { return s.trim(); }).filter(Boolean);
    function node(tok) {
      var m = /^([A-Za-z0-9_]+)\s*(\(\((.*)\)\)|\[(.*)\]|\((.*)\)|\{(.*)\})?$/.exec(tok.trim());
      if (!m) return null;
      var id = m[1];
      if (!nodes[id]) { nodes[id] = { id: id, label: id, shape: 'box' }; order.push(id); }
      if (m[2]) {
        nodes[id].label = (m[3] || m[4] || m[5] || m[6] || id).replace(/^"|"$/g, '');
        nodes[id].shape = m[3] !== undefined ? 'circle' : m[6] !== undefined ? 'diamond' : m[5] !== undefined ? 'round' : 'box';
      }
      return id;
    }
    parts.forEach(function (st) {
      var hd = /^(graph|flowchart)\s+(LR|RL|TD|TB|BT)\s*$/i.exec(st);
      if (hd) { dir = hd[2].toUpperCase() === 'TB' ? 'TD' : hd[2].toUpperCase(); return; }
      st = st.replace(/^(graph|flowchart)\s+(LR|RL|TD|TB|BT)\s+/i, function (_m, _g, d) { dir = d.toUpperCase() === 'TB' ? 'TD' : d.toUpperCase(); return ''; });
      var re = /\s*((?:-\.->|==>|-->|---)\s*\|([^|]*)\||-\.->|-\.(.*?)\.->|==>|--\s+([^-]+?)\s+-->|-->|---)\s*/g;
      var pieces = [], last = 0, m;
      while ((m = re.exec(st))) {
        pieces.push(st.slice(last, m.index));
        var kind = m[1].indexOf('.') >= 0 ? 'dashed' : m[1].indexOf('==') >= 0 ? 'thick' : m[1].indexOf('---') === 0 ? 'line' : 'arrow';
        pieces.push({ kind: kind, label: (m[2] || m[3] || m[4] || '').trim() });
        last = re.lastIndex;
      }
      pieces.push(st.slice(last));
      var prev = null;
      for (var i = 0; i < pieces.length; i++) {
        if (typeof pieces[i] === 'string') {
          var id = node(pieces[i]);
          if (id && prev && prev.edge) edges.push({ from: prev.id, to: id, kind: prev.edge.kind, label: prev.edge.label });
          prev = { id: id };
        } else if (prev) prev.edge = pieces[i];
      }
    });
    return { dir: dir, nodes: nodes, order: order, edges: edges };
  }

  function layoutFlow(fonts, src, maxW, maxH, seed) {
    var g = parseFlow(src), size = 30, padX = 20, padY = 14;
    var layer = {};
    g.order.forEach(function (id) { layer[id] = 0; });
    for (var it = 0; it < g.order.length; it++) {        // longest path, back edges ignored
      g.edges.forEach(function (e) {
        if (g.order.indexOf(e.to) > g.order.indexOf(e.from) && layer[e.to] < layer[e.from] + 1) layer[e.to] = layer[e.from] + 1;
      });
    }
    var layers = [];
    g.order.forEach(function (id) { (layers[layer[id]] = layers[layer[id]] || []).push(id); });
    var boxes = {};
    g.order.forEach(function (id, n) {
      var t = layoutText(fonts, g.nodes[id].label, size, 260, seed + n * 7);
      var w = bw(t.bbox) + padX * 2, h = bh(t.bbox) + padY * 2;
      if (g.nodes[id].shape === 'circle') { w = h = Math.max(w, h) + 10; }
      if (g.nodes[id].shape === 'diamond') { w *= 1.4; h *= 1.5; }
      boxes[id] = { text: t, w: w, h: h };
    });
    var lr = g.dir === 'LR' || g.dir === 'RL', gapCross = 36, pos = {}, main = 0, cross = 0, longest = 0;
    g.edges.forEach(function (e) { if (e.label) longest = Math.max(longest, Math.min(FLOW_LABEL_W, measureWord(fonts, e.label, 24) + 24)); });
    var gapMain = lr ? Math.max(90, longest + 56) : (longest ? 120 : 90);
    layers.forEach(function (ids) {
      var thick = 0, len = 0;
      ids.forEach(function (id) { thick = Math.max(thick, lr ? boxes[id].w : boxes[id].h); len += (lr ? boxes[id].h : boxes[id].w) + gapCross; });
      cross = Math.max(cross, len - gapCross);
      ids._thick = thick; ids._len = len - gapCross;
    });
    layers.forEach(function (ids) {
      var c = (cross - ids._len) / 2;
      ids.forEach(function (id) {
        var b = boxes[id];
        if (lr) pos[id] = [main + (ids._thick - b.w) / 2, c];
        else pos[id] = [c, main + (ids._thick - b.h) / 2];
        c += (lr ? b.h : b.w) + gapCross;
      });
      main += ids._thick + gapMain;
    });
    var W0 = lr ? main - gapMain : cross, H0 = lr ? cross : main - gapMain;
    if (g.dir === 'RL' || g.dir === 'BT') g.order.forEach(function (id) {
      if (g.dir === 'RL') pos[id][0] = W0 - pos[id][0] - boxes[id].w; else pos[id][1] = H0 - pos[id][1] - boxes[id].h;
    });
    // The edges and their labels are part of the diagram: laid out here, in the
    // diagram's own units, so they are inside its box, shrink with it, and the
    // lint sees them. An edge bends away only when it runs back against the
    // layers (by layer, not by the order the nodes were named in).
    var nb = function (id) { return [pos[id][0], pos[id][1], pos[id][0] + boxes[id].w, pos[id][1] + boxes[id].h]; };
    var geo = [], taken = g.order.map(nb), lo = [0, 0], hi = [W0, H0];
    var reach = function (x, y) { lo[0] = Math.min(lo[0], x); lo[1] = Math.min(lo[1], y); hi[0] = Math.max(hi[0], x); hi[1] = Math.max(hi[1], y); };
    g.edges.forEach(function (e, n) {
      if (!pos[e.from] || !pos[e.to] || e.from === e.to) { geo.push(null); return; }
      var A = nb(e.from), B = nb(e.to);
      var bc = [(B[0] + B[2]) / 2, (B[1] + B[3]) / 2], ac = [(A[0] + A[2]) / 2, (A[1] + A[3]) / 2];
      var st = edgePoint(A, bc, 4), en = edgePoint(B, ac, 6);
      var mid = [(st[0] + en[0]) / 2, (st[1] + en[1]) / 2], L = Math.hypot(en[0] - st[0], en[1] - st[1]) || 1;
      var d = layer[e.to] - layer[e.from];
      if (d < 0) {        // back to an earlier step: out of the side it bends to, over the ones between, not through them
        var sd = lr ? (B[0] < A[0] ? 1 : 3) : (B[1] < A[1] ? 2 : 0);
        st = lr ? [ac[0], A[sd] + (sd === 1 ? -5 : 5)] : [A[sd] + (sd === 2 ? 5 : -5), ac[1]];
        en = lr ? [bc[0], B[sd] + (sd === 1 ? -7 : 7)] : [B[sd] + (sd === 2 ? 7 : -7), bc[1]];
        mid = [(st[0] + en[0]) / 2, (st[1] + en[1]) / 2]; L = Math.hypot(en[0] - st[0], en[1] - st[1]) || 1;
      }
      var off = d < 0 ? 0.22 * L : d === 0 ? 0.15 * L : 0.04 * L;
      var c = [mid[0] - (en[1] - st[1]) / L * off, mid[1] + (en[0] - st[0]) / L * off], lab = null;
      reach(c[0], c[1]);
      if (e.label) {
        var lt = layoutText(fonts, e.label, 24, FLOW_LABEL_W, seed + n), w = bw(lt.bbox), h = bh(lt.bbox), spot = null;
        // Beside the edge where it runs down the board (on the side it leans
        // to), above or below it where it runs across — at its middle, else
        // nearer one end: the first place that is on no node and no other label.
        var leans = en[0] < st[0] ? -1 : 1;
        [c, [(st[0] + c[0]) / 2, (st[1] + c[1]) / 2], [(en[0] + c[0]) / 2, (en[1] + c[1]) / 2]].some(function (m) {
          var side = [[m[0] + 14, m[1] - h / 2], [m[0] - w - 14, m[1] - h / 2]], along = [[m[0] - w / 2, m[1] - h - 8], [m[0] - w / 2, m[1] + 10]];
          if (leans < 0) side.reverse();
          return (lr ? along.concat(side) : side.concat(along)).some(function (xy) {
            var box = [xy[0], xy[1], xy[0] + w, xy[1] + h];
            if (taken.some(function (t) { return overlapArea(pad(box, 4), t) > 0; })) return false;
            spot = box; return true;
          });
        });
        if (!spot) spot = [c[0] - w / 2, c[1] - h - 8, c[0] + w / 2, c[1] - 8];
        taken.push(spot); reach(spot[0], spot[1]); reach(spot[2], spot[3]);
        lab = { text: lt, box: spot };
      }
      geo.push({ st: st, c: c, en: en, label: lab });
    });
    // whatever reached past the nodes moves the whole diagram, so its box starts at 0, 0
    var dx = -lo[0], dy = -lo[1];
    if (dx || dy) {
      g.order.forEach(function (id) { pos[id][0] += dx; pos[id][1] += dy; });
      geo.forEach(function (q) {
        if (!q) return;
        [q.st, q.c, q.en].forEach(function (pt) { pt[0] += dx; pt[1] += dy; });
        if (q.label) { q.label.box = [q.label.box[0] + dx, q.label.box[1] + dy, q.label.box[2] + dx, q.label.box[3] + dy]; }
      });
    }
    W0 = hi[0] - lo[0]; H0 = hi[1] - lo[1];
    var fit = Math.min(1, maxW / Math.max(W0, 1), maxH / Math.max(H0, 1)), scale = Math.max(MIN_FLOW_SCALE, fit);
    return { graph: g, boxes: boxes, pos: pos, geo: geo, scale: scale, w: W0 * scale, h: H0 * scale };
  }

  // The node a `part` names in a flow: its label (case and spaces aside), its
  // id, or else the one node whose label holds it.
  function flowNode(el, part) {
    var g = el.flow.graph, norm = function (s) { return String(s).toLowerCase().replace(/\s+/g, ' ').trim(); }, q = norm(part);
    if (!q) return null;
    var same = g.order.filter(function (id) { return norm(g.nodes[id].label) === q; });
    if (same.length) return same[0];
    if (g.nodes[part]) return part;
    var holds = g.order.filter(function (id) { return norm(g.nodes[id].label).indexOf(q) >= 0; });
    return holds.length === 1 ? holds[0] : null;
  }
  // Where a flow's node is on the board.
  function flowNodeBox(el, id) {
    var fl = el.flow, p = fl.pos[id], b = fl.boxes[id], s = fl.scale;
    return [el.x + p[0] * s, el.y + p[1] * s, el.x + (p[0] + b.w) * s, el.y + (p[1] + b.h) * s];
  }

  // ── graphs ────────────────────────────────────────────────────────────────
  // A 2D graph: two axes with ticks and names, and on them points, lines,
  // shaded regions and curves, each given in the graph's own numbers — the
  // engine chooses the size and maps the numbers to the board. A graph is laid
  // out once; `plot_add` draws more on it later, inside the same box, so a
  // picture can be built a beat at a time ("here are the trees… now the first
  // cut… now the second"). A point's, line's, region's or curve's label is its
  // `part`: {"circle": "g", "part": "Oak"}.
  var PLOT_SIZES = { s: [420, 320], m: [580, 420], l: [800, 560] };
  function num(v, d) { v = typeof v === 'number' ? v : parseFloat(v); return isFinite(v) ? v : d; }
  function niceStep(span, n) {
    var raw = span / n, p = Math.pow(10, Math.floor(Math.log(raw) / Math.LN10)), f = raw / p;
    return (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * p;
  }
  function numText(v) {            // as a person writes a tick: 20k, 1.5M
    var m = Math.abs(v), k = m >= 1e9 ? [1e9, 'B'] : m >= 1e6 ? [1e6, 'M'] : m >= 1e4 ? [1e3, 'k'] : [1, ''];
    return String(Math.round(v / k[0] * 10000) / 10000) + k[1];
  }
  function norm(sx) { return String(sx).toLowerCase().replace(/\s+/g, ' ').trim(); }
  // y = f(x), from a line of ordinary maths: + - * / ^, brackets, x, numbers,
  // pi, e, and sin cos tan exp log ln log2 sqrt abs. Nothing else is run.
  function compileFn(src) {
    var t = String(src).replace(/\*\*/g, '^').replace(/\s+/g, ''), i = 0;
    var FN = { sin: Math.sin, cos: Math.cos, tan: Math.tan, exp: Math.exp, log: Math.log, ln: Math.log, sqrt: Math.sqrt, abs: Math.abs,
               log2: function (v) { return Math.log(v) / Math.LN2; }, log10: function (v) { return Math.log(v) / Math.LN10; },
               tanh: function (v) { var a = Math.exp(v), b = Math.exp(-v); return (a - b) / (a + b); },
               sigmoid: function (v) { return 1 / (1 + Math.exp(-v)); } };
    function fail() { throw new Error('cannot read “' + src + '”'); }
    function expr() { var a = term(); for (;;) { if (t[i] === '+') { i++; a = (function (l, r) { return function (x) { return l(x) + r(x); }; })(a, term()); } else if (t[i] === '-') { i++; a = (function (l, r) { return function (x) { return l(x) - r(x); }; })(a, term()); } else return a; } }
    function term() { var a = unary(); for (;;) { if (t[i] === '*') { i++; a = (function (l, r) { return function (x) { return l(x) * r(x); }; })(a, unary()); } else if (t[i] === '/') { i++; a = (function (l, r) { return function (x) { return l(x) / r(x); }; })(a, unary()); } else if (i < t.length && /[a-z0-9(.]/i.test(t[i])) { a = (function (l, r) { return function (x) { return l(x) * r(x); }; })(a, unary()); } else return a; } }
    function unary() { if (t[i] === '-') { i++; var u = unary(); return function (x) { return -u(x); }; } if (t[i] === '+') { i++; return unary(); } return power(); }
    function power() { var b = atom(); if (t[i] === '^') { i++; var e = unary(); return function (x) { return Math.pow(b(x), e(x)); }; } return b; }
    function atom() {
      if (t[i] === '(') { i++; var a = expr(); if (t[i] !== ')') fail(); i++; return a; }
      var m = /^(\d+\.?\d*|\.\d+)/.exec(t.slice(i));
      if (m) { i += m[0].length; var v = parseFloat(m[0]); return function () { return v; }; }
      m = /^[a-z][a-z0-9]*/i.exec(t.slice(i));
      if (!m) fail();
      var w = m[0].toLowerCase(); i += m[0].length;
      if (FN[w] && t[i] === '(') { i++; var arg = expr(); if (t[i] !== ')') fail(); i++; var f = FN[w]; return function (x) { return f(arg(x)); }; }
      if (w === 'x') return function (x) { return x; };
      if (w === 'pi') return function () { return Math.PI; };
      if (w === 'e') return function () { return Math.E; };
      fail();
    }
    var out = expr();
    if (i < t.length) fail();
    return out;
  }
  function plotData(spec, axis) {            // every number the graph is asked to show on one axis
    var vals = [], k = axis === 'x' ? 0 : 1, push = function (v) { v = num(v, NaN); if (isFinite(v)) vals.push(v); };
    (spec.points || []).forEach(function (q) { if (q) push(q[axis]); });
    (spec.lines || []).forEach(function (q) {
      if (!q) return;
      if (q[axis] !== undefined) push(q[axis]);
      if (Array.isArray(q.from)) push(q.from[k]);
      if (Array.isArray(q.to)) push(q.to[k]);
    });
    (spec.regions || []).forEach(function (q) { if (q && Array.isArray(q[axis])) { push(q[axis][0]); push(q[axis][1]); } });
    (spec.bars || []).forEach(function (q, i) { if (!q) return; if (axis === 'x') { var v = num(q.x, i + 1); push(v - 0.5); push(v + 0.5); } else { push(q.y); push(0); } });
    (spec.curves || []).forEach(function (q) { if (q && Array.isArray(q.points)) q.points.forEach(function (pt) { if (pt) push(pt[k]); }); });
    return vals;
  }
  // Bars with names, standing at 1, 2, 3…: the numbers under them only count them, and say nothing.
  function namedBars(spec) {
    var b = spec.bars || [];
    return b.length > 0 && b.every(function (q, i) { return q && q.label && num(q.x, i + 1) === i + 1; }) &&
      !(spec.points || []).length && !(spec.curves || []).length && !(spec.regions || []).length &&
      (spec.lines || []).every(function (l) { return l && l.x === undefined && !Array.isArray(l.from); });
  }
  function plotRange(spec, axis) {
    var a = spec[axis] || {}, lo = num(a.min, NaN), hi = num(a.max, NaN);
    if (isFinite(lo) && isFinite(hi) && hi > lo) return [lo, hi];
    var vals = plotData(spec, axis);
    if (!vals.length) return [isFinite(lo) ? lo : 0, isFinite(lo) ? lo + 1 : 1];
    var mn = Math.min.apply(null, vals), mx = Math.max.apply(null, vals), padv = (mx - mn) * 0.12 || Math.abs(mx) * 0.2 || 1;
    return [isFinite(lo) ? lo : (mn >= 0 && mn - padv < 0 ? 0 : mn - padv), isFinite(hi) ? hi : mx + padv];
  }
  function layoutPlot(fonts, spec, sizeKey, seed) {
    var sz = PLOT_SIZES[sizeKey] || PLOT_SIZES.m, w = sz[0], h = sz[1], L = 66, R = 30, T = 50, B = 72;
    var flat = spec.y === false, xr = plotRange(spec, 'x'), yr = flat ? [0, 1] : plotRange(spec, 'y');      // y: false is a number line
    if (flat) { h = Math.round(h * 0.5); T = 24; }
    var xl = nameOf(spec.x), yl = nameOf(spec.y), xsz = 22, xlines = 1;
    if (xl) {            // smaller to stay on one line; too long even so, it takes a second one and the graph above gives it the room
      var xw = bw(layoutText(fonts, xl, 22, 4000, 1).bbox); xsz = Math.min(22, Math.max(17, 22 * (w - 8) / xw));
      if (xw * xsz / 22 > w - 8) { xlines = 2; B += 26; if (flat) h += 26; }
    }
    // The height's name stands over the graph; a bar as high as the graph has its own name there, so that one goes under it.
    if (yl && !flat && (spec.bars || []).some(function (q) { return q && q.label && num(q.y, 0) > yr[0] + 0.8 * (yr[1] - yr[0]); })) T = 94;
    if (spec.equal) {            // one unit is as long up as along: a circle is round, a right angle is right
      var ux = (w - L - R) / (xr[1] - xr[0]), uy = (h - T - B) / (yr[1] - yr[0]), un = Math.min(ux, uy);
      if (ux > un) w = Math.max(320, L + R + un * (xr[1] - xr[0])); else h = Math.max(260, T + B + un * (yr[1] - yr[0]));
    }
    var st = { fonts: fonts, w: w, h: h, x0: L, y0: h - B, x1: w - R, y1: T, xr: xr, yr: yr, strokes: [], parts: {}, names: [], taken: [], ink: [], flat: flat, tops: {},
               warnings: [], rand: rng(seed) };
    st.X = function (v) { v = Math.min(xr[1], Math.max(xr[0], v)); return st.x0 + (v - xr[0]) / (xr[1] - xr[0]) * (st.x1 - st.x0); };
    st.Y = function (v) { v = Math.min(yr[1], Math.max(yr[0], v)); return st.y0 - (v - yr[0]) / (yr[1] - yr[0]) * (st.y0 - st.y1); };
    var ink = COLORS.black;
    plotLine(st, [st.x0, st.y0, st.x1 + 16, st.y0], ink);
    st.strokes.push({ pts: [st.x1 + 6, st.y0 - 7, st.x1 + 16, st.y0, st.x1 + 6, st.y0 + 7], color: ink });
    var bare = flat || spec.y && spec.y.label === '' && (spec.regions || []).length > 0;       // strips one above the other: height means nothing, so no scale
    if (!bare) plotLine(st, [st.x0, st.y0, st.x0, st.y1 - 16], ink);
    if (!bare) st.strokes.push({ pts: [st.x0 - 7, st.y1 - 6, st.x0, st.y1 - 16, st.x0 + 7, st.y1 - 6], color: ink });
    (bare ? [['x', xr]] : [['x', xr], ['y', yr]]).forEach(function (ax) {
      if (ax[0] === 'x' && namedBars(spec)) return;
      var r = ax[1], step = niceStep(r[1] - r[0], sizeKey === 's' ? 3 : 4), v = Math.ceil(r[0] / step - 1e-9) * step;
      for (var n = 0; v <= r[1] + step * 1e-6 && n < 12; v += step, n++) {
        if (ax[0] === 'x') {
          var px = st.X(v), corner = !bare && r[0] < 0 && px - st.x0 < 12;      // "-0.5" of both axes would meet in the corner
          st.strokes.push({ pts: [px, st.y0 - 5, px, st.y0 + 5], color: ink, thin: 0.7 });
          plotText(st, numText(v), 18, corner ? px - 4 : px, st.y0 + 9, ink, corner ? 'tl' : 'tc');
        } else {
          var py = st.Y(v);
          st.strokes.push({ pts: [st.x0 - 5, py, st.x0 + 5, py], color: ink, thin: 0.7 });
          plotText(st, numText(v), 18, st.x0 - 9, py, ink, 'mr');
        }
      }
    });
    if (xl) plotText(st, xl, xsz, (st.x0 + st.x1) / 2, st.y0 + 40, ink, 'tc', xlines === 1 ? st.w - 4 : 0, st.w - 8);
    if (yl) st.taken.push(plotText(st, yl, 22, st.x0 + 16, 0, ink, 'tl', st.w - st.x0 - 20));
    st.axes = (xl || 'x') + ' against ' + (yl || 'y');
    plotItems(st, spec);
    return st;
  }
  function nameOf(ax) {                           // an axis's name, cut between words if it is a whole sentence
    var t = String(ax && ax.label || '').trim();
    return t.length <= 60 ? t : t.slice(0, 61).replace(/\s+\S*$/, '');
  }
  function plotLine(st, q, col, opts) {           // a ruled line by hand: straight, not perfect
    var r = st.rand, mx = (q[0] + q[2]) / 2 + (r() - 0.5) * 2.4, my = (q[1] + q[3]) / 2 + (r() - 0.5) * 2.4;
    var o = { pts: [q[0], q[1], mx, my, q[2], q[3]], color: col };
    if (opts) for (var k in opts) o[k] = opts[k];
    st.strokes.push(o);
  }
  // Words on a graph, by where they are anchored: tl top-left, tc top-centre, mr middle-right, c centre.
  function plotText(st, text, size, x, y, col, anchor, oneLine, wide) {
    var seed = hash(String(text)) + size, t = layoutText(st.fonts, String(text), size, oneLine ? 4000 : wide || 240, seed, wide ? 0.5 : undefined);
    if (oneLine && bw(t.bbox) > oneLine) t = layoutText(st.fonts, String(text), Math.max(15, size * oneLine / bw(t.bbox)), oneLine, seed);
    var w = bw(t.bbox), h = bh(t.bbox);
    var left = anchor === 'tc' || anchor === 'c' ? x - w / 2 : anchor === 'mr' ? x - w : x;
    var top = anchor === 'mr' || anchor === 'c' ? y - h / 2 : y;
    left = Math.max(0, Math.min(st.w - w, left)); top = Math.max(0, Math.min(st.h - h, top));
    t.strokes.forEach(function (p) {
      var q = [];
      for (var i = 0; i < p.length; i += 2) q.push(left + p[i] - t.bbox[0], top + p[i + 1] - t.bbox[1]);
      st.strokes.push({ pts: q, color: col, thin: size < 26 ? 0.72 : 1 });
    });
    return [left, top, left + w, top + h];
  }
  // A label near a place on the graph: close by first, then further out, all
  // round — the first spot inside the graph that is on no other label, no
  // point, and no line or curve (st.ink: small boxes along each of them).
  // `at`: the places along the thing where its name could stand, best first.
  function plotLabel(st, text, at, col) {
    var spot = null, best = Infinity, used = 22;
    // how much of what is already there a label at b would be written over (0: nothing)
    var cost = function (b) {
      if (b[0] < st.x0 + 3 || b[2] > st.w || b[1] < 0 || b[3] > st.y0 - 3) return Infinity;
      var c = 0;
      st.taken.forEach(function (o) { c += 4 * overlapArea(pad(b, 3), o); });
      st.ink.forEach(function (o) { c += overlapArea(b, o); });
      return c;
    };
    [22, 18].some(function (size) {              // smaller only when nowhere is free
      var t = layoutText(st.fonts, String(text), size, 240, hash(String(text)) + size), w = bw(t.bbox), h = bh(t.bbox);
      return at.some(function (p) {
        return [18, 36, 60, 88, 122].slice(0, at.length > 1 ? 3 : 5).some(function (d) {
          return [[1, 0], [0, -1], [-1, 0], [0, 1], [1, -1], [1, 1], [-1, -1], [-1, 1]].some(function (dir) {
            var cx = p[0] + dir[0] * (d + w / 2), cy = p[1] + dir[1] * (d + h / 2), c = cost([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]);
            if (c < best) { best = c; spot = [cx - w / 2, cy - h / 2]; used = size; }
            return c === 0;
          });
        });
      });
    });
    if (!spot) { var t0 = layoutText(st.fonts, String(text), 22, 240, hash(String(text)) + 22); spot = [Math.max(st.x0 + 3, Math.min(st.w - bw(t0.bbox), at[0][0] + 12)), Math.max(0, Math.min(st.y0 - bh(t0.bbox) - 3, at[0][1] - bh(t0.bbox) / 2))]; }
    var box = plotText(st, text, used, spot[0], spot[1], col, 'tl');
    st.taken.push(box);
    return box;
  }
  // A bar's name over it (or under one that hangs down): no wider than the bar's own share of the graph, or it is
  // written into the next one's. Smaller first, then on two lines.
  function barName(st, text, cx, y, up, room, col) {
    var seed = hash(text) + 21, size = [21, 18, 16].filter(function (s) { return bw(layoutText(st.fonts, text, s, 4000, seed).bbox) <= room; })[0];
    var t = layoutText(st.fonts, text, size || 17, size ? 4000 : room, seed), w = bw(t.bbox), h = bh(t.bbox);
    var left = Math.max(0, Math.min(st.w - w, cx - w / 2)), top = Math.max(0, Math.min(st.h - h, up ? y - h : y));
    t.strokes.forEach(function (p) { st.strokes.push({ pts: p.map(function (v, i) { return i % 2 ? top + v - t.bbox[1] : left + v - t.bbox[0]; }), color: col, thin: 0.72 }); });
    return [left, top, left + w, top + h];
  }
  function plotTrace(st, pts) {                   // where a line or curve runs, for labels to keep off
    for (var i = 0; i + 3 < pts.length; i += 2) {
      var n = Math.max(1, Math.ceil(Math.hypot(pts[i + 2] - pts[i], pts[i + 3] - pts[i + 1]) / 14));
      for (var k = 0; k <= n; k++) {
        var px = pts[i] + (pts[i + 2] - pts[i]) * k / n, py = pts[i + 1] + (pts[i + 3] - pts[i + 1]) * k / n;
        st.ink.push([px - 5, py - 5, px + 5, py + 5]);
      }
    }
  }
  function plotName(st, label, box) {
    if (!label) return;
    var k = norm(label);
    st.parts[k] = st.parts[k] ? union(st.parts[k], box) : box;
    if (st.names.indexOf(String(label)) < 0) st.names.push(String(label));
  }
  // Points, lines, regions and curves, drawn on a graph already laid out.
  function plotItems(st, spec) {
    var xr = st.xr, yr = st.yr, bad = function (what) { st.warnings.push('the graph could not draw ' + what); };
    var under = [];      // areas under a curve wait for the curve
    var later = [];      // labels wait until every line and curve of this op is known, so none is written across one
    (Array.isArray(spec.regions) ? spec.regions : []).slice(0, 8).forEach(function (q) {
      if (!q || typeof q !== 'object') return bad('a region');
      if (q.under !== undefined) return under.push(q);
      var xs = Array.isArray(q.x) ? q.x : xr, ys = Array.isArray(q.y) ? q.y : yr, col = color(q.color || 'green');
      var a = st.X(num(xs[0], xr[0])), b = st.X(num(xs[1], xr[1])), c = st.Y(num(ys[1], yr[1])), d = st.Y(num(ys[0], yr[0]));
      var x0 = Math.min(a, b), x1 = Math.max(a, b), y0 = Math.min(c, d), y1 = Math.max(c, d);
      if (x1 - x0 < 4 || y1 - y0 < 4) return bad('a region with no area');
      for (var k = x0 + y0 + 30; k < x1 + y1; k += 30) {       // shaded by hand: slanted strokes
        var sx = Math.max(x0, k - y1), ex = Math.min(x1, k - y0);
        if (ex - sx > 3) st.strokes.push({ pts: [sx, k - sx, ex, k - ex], color: col, thin: 0.62, faint: true });
      }
      var box = [x0, y0, x1, y1];
      if (q.label) {
        var name = String(q.label).slice(0, 24), fits = function (size) {
          var t = layoutText(st.fonts, name, size, 240, hash(name) + size);
          return bw(t.bbox) <= x1 - x0 - 10 && bh(t.bbox) <= y1 - y0 - 6;
        };
        var size = fits(22) ? 22 : fits(17) ? 17 : 0;
        // too narrow to hold its name: the name goes beside it, where there is room
        if (size) st.taken.push(plotText(st, name, size, (x0 + x1) / 2, (y0 + y1) / 2, col, 'c'));
        else later.push({ label: name, at: [(x0 + x1) / 2, (y0 + y1) / 2], col: col, box: box, named: true });
      }
      if (!q.label || size) plotName(st, q.label, box);
    });
    var bars = (Array.isArray(spec.bars) ? spec.bars : []).slice(0, 16);
    if (bars.length) {
      var bx = bars.map(function (q, i) { return num(q && q.x, i + 1); }), gapB = Infinity;
      bx.forEach(function (v, i) { bx.forEach(function (u, j) { if (i < j && v !== u) gapB = Math.min(gapB, Math.abs(st.X(v) - st.X(u))); }); });
      var half = Math.max(7, Math.min(38, (isFinite(gapB) ? gapB : 90) * 0.36)), zero = st.Y(Math.max(yr[0], Math.min(yr[1], 0)));
      bars.forEach(function (q, i) {
        if (!q || typeof q !== 'object' || !isFinite(num(q.y, NaN))) return bad('a bar without y');
        var col = color(q.color), cx = st.X(bx[i]), ty = st.Y(num(q.y, 0)), b = [cx - half, Math.min(ty, zero), cx + half, Math.max(ty, zero)];
        plotLine(st, [b[0], zero, b[0], ty], col); plotLine(st, [b[0], ty, b[2], ty], col); plotLine(st, [b[2], ty, b[2], zero], col);
        for (var k = b[0] + b[1] + 16; k < b[2] + b[3]; k += 16) { var s0 = Math.max(b[0], k - b[3]), s1 = Math.min(b[2], k - b[1]); if (s1 - s0 > 3) st.strokes.push({ pts: [s0, k - s0, s1, k - s1], color: col, thin: 0.62, faint: true }); }
        st.taken.push(b);
        if (q.label) { var tb = barName(st, String(q.label).slice(0, 24), cx, ty <= zero ? ty - 6 : ty + 8, ty <= zero, isFinite(gapB) ? gapB - 8 : 240, col); st.taken.push(tb); plotName(st, q.label, union(b, tb)); }
      });
    }
    (Array.isArray(spec.lines) ? spec.lines : []).slice(0, 12).forEach(function (q) {
      if (!q || typeof q !== 'object') return bad('a line');
      var col = color(q.color || 'red'), seg, at;
      if (q.x !== undefined && isFinite(num(q.x, NaN))) {
        seg = [st.X(num(q.x, 0)), st.Y(num(q.from, yr[0])), st.X(num(q.x, 0)), st.Y(num(q.to, yr[1]))]; at = [seg[2], seg[3] + 14];
      } else if (q.y !== undefined && isFinite(num(q.y, NaN))) {
        seg = [st.X(num(q.from, xr[0])), st.Y(num(q.y, 0)), st.X(num(q.to, xr[1])), st.Y(num(q.y, 0))]; at = [seg[2] - 60, seg[3] - 16];
      } else if (Array.isArray(q.from) && Array.isArray(q.to)) {
        seg = [st.X(num(q.from[0], xr[0])), st.Y(num(q.from[1], yr[0])), st.X(num(q.to[0], xr[1])), st.Y(num(q.to[1], yr[1]))];
        at = [(seg[0] + seg[2]) / 2, (seg[1] + seg[3]) / 2 - 14];
      } else return bad('a line with no x, y, or from and to');
      plotLine(st, seg, col, q.dashed ? { dash: true } : null);
      if (q.arrow) { var an = Math.atan2(seg[3] - seg[1], seg[2] - seg[0]); st.strokes.push({ pts: [seg[2] - 14 * Math.cos(an - 0.42), seg[3] - 14 * Math.sin(an - 0.42), seg[2], seg[3], seg[2] - 14 * Math.cos(an + 0.42), seg[3] - 14 * Math.sin(an + 0.42)], color: col }); }
      plotTrace(st, seg);
      var box = pad([Math.min(seg[0], seg[2]), Math.min(seg[1], seg[3]), Math.max(seg[0], seg[2]), Math.max(seg[1], seg[3])], 6);
      later.push({ label: q.label, at: at, col: col, box: box, also: [0.5, 0.25, 0.75, 0.1, 0.9].map(function (t) { return [seg[0] + (seg[2] - seg[0]) * t, seg[1] + (seg[3] - seg[1]) * t]; }) });
    });
    (Array.isArray(spec.curves) ? spec.curves : []).slice(0, 6).forEach(function (q) {
      if (!q || typeof q !== 'object') return bad('a curve');
      var col = color(q.color), pts = [], span = yr[1] - yr[0];
      if (q.x_fn !== undefined && q.y_fn !== undefined) {       // a path: both as formulas of t
        var fx, fy, t0 = num(q.from, 0), t1 = num(q.to, 2 * Math.PI), tx = function (u) { return String(u).replace(/\bt\b/g, 'x'); };
        try { fx = compileFn(tx(q.x_fn)); fy = compileFn(tx(q.y_fn)); } catch (e) { return bad('the path “' + String(q.x_fn).slice(0, 30) + '”'); }
        for (var m = 0; m <= 72; m++) { var tt = t0 + (t1 - t0) * m / 72; pts.push([fx(tt), fy(tt)]); }
      } else if (q.fn !== undefined) {
        var f;
        try { f = compileFn(q.fn); } catch (e) { return bad('the curve “' + String(q.fn).slice(0, 30) + '” (use + - * / ^ and sin cos exp log sqrt abs of x)'); }
        var a = Math.max(xr[0], num(q.from, xr[0])), b = Math.min(xr[1], num(q.to, xr[1]));
        for (var n = 0; n <= 60; n++) {
          var x = a + (b - a) * n / 60, y = f(x);
          // 0·log 0 and the like: the value just inside, so the curve reaches its end
          if (!isFinite(y)) y = f(x + (b - a) * (n === 0 ? 1e-9 : -1e-9));
          pts.push([x, y]);
        }
      } else if (Array.isArray(q.points)) {
        q.points.slice(0, 80).forEach(function (pt) { if (Array.isArray(pt)) pts.push([num(pt[0], NaN), num(pt[1], NaN)]); });
      } else return bad('a curve with no fn and no points');
      var run = [], all = [], box = null, flush = function () { if (run.length >= 4) { st.strokes.push({ pts: run, color: col }); plotTrace(st, run); } run = []; };
      pts.forEach(function (pt) {
        if (!isFinite(pt[0]) || !isFinite(pt[1]) || pt[1] > yr[1] + span * 0.02 || pt[1] < yr[0] - span * 0.02) return flush();
        var px = st.X(pt[0]), py = st.Y(pt[1]);
        run.push(px, py); all.push([px, py]);
        box = box ? union(box, [px, py, px, py]) : [px, py, px, py];
      });
      flush();
      if (!box) return bad('a curve that lies outside the graph');
      st.tops[norm(q.label || '')] = st.tops[''] = all;
      later.push({ label: q.label, at: all[Math.floor(all.length * 0.72)], col: col, box: pad(box, 6), also: [0.5, 0.88, 0.3, 0.12].map(function (t) { return all[Math.floor(all.length * t)]; }) });
    });
    under.forEach(function (q) {
      var top = st.tops[norm(q.under === true ? '' : q.under)] || st.tops[''], xs = Array.isArray(q.x) ? q.x : xr, col = color(q.color || 'green'), y1 = st.Y(Math.max(yr[0], Math.min(yr[1], 0)));
      if (!top) return bad('an area under “' + String(q.under).slice(0, 24) + '”: there is no such curve');
      var x0 = st.X(Math.min(num(xs[0], xr[0]), num(xs[1], xr[1]))), x1 = st.X(Math.max(num(xs[0], xr[0]), num(xs[1], xr[1]))), high = Infinity;
      var at = function (px) { for (var i = 1; i < top.length; i++) { var a = top[i - 1], b = top[i]; if ((a[0] <= px && px <= b[0]) || (b[0] <= px && px <= a[0])) return a[1] + (b[1] - a[1]) * (px - a[0]) / ((b[0] - a[0]) || 1); } return y1; };
      if (x1 - x0 < 4) return bad('an area with no width');
      top.forEach(function (p) { if (p[0] >= x0 && p[0] <= x1) high = Math.min(high, p[1]); }); high = Math.min(high, at(x0), at(x1));
      [x0, x1].forEach(function (x) { if (Math.abs(at(x) - y1) > 6) plotLine(st, [x, y1, x, at(x)], col, { thin: 0.75 }); });
      for (var k = x0 + Math.min(high, y1); k < x1 + Math.max(high, y1); k += 22) {       // slanted strokes, only where they are between the curve and the axis
        var run = null;
        for (var px = x0; px <= x1 + 1; px += 3) {
          var py = k - px, t = at(px), inside = py <= Math.max(t, y1) && py >= Math.min(t, y1);
          if (inside) run = run ? [run[0], run[1], px, py] : [px, py, px, py];
          if ((!inside || px + 3 > x1 + 1) && run) { if (run[2] - run[0] > 5) st.strokes.push({ pts: run, color: col, thin: 0.62, faint: true }); run = null; }
        }
      }
      var box = [x0, Math.min(high, y1), x1, Math.max(high, y1)];
      if (!q.label) return;
      var nm = String(q.label).slice(0, 24), nt = layoutText(st.fonts, nm, 22, 240, hash(nm) + 22), nw = bw(nt.bbox) / 2 + 8, nh = bh(nt.bbox), mx = (x0 + x1) / 2, my = y1 - nh / 2 - 12;
      if (y1 > at(mx) && mx - nw > x0 && mx + nw < x1 && Math.max(at(mx - nw), at(mx + nw)) < my - nh / 2 - 6) { st.taken.push(plotText(st, nm, 22, mx, my, col, 'c')); plotName(st, nm, box); }
      else later.push({ label: nm, at: [mx, (box[1] + box[3]) / 2], col: col, box: box, named: true });
    });
    (Array.isArray(spec.points) ? spec.points : []).slice(0, 30).forEach(function (q) {
      if (!q || typeof q !== 'object' || !isFinite(num(q.x, NaN)) || !isFinite(num(q.y, st.flat ? 0 : NaN))) return bad('a point without x and y');
      var col = color(q.color), px = st.X(num(q.x, 0)), py = st.Y(num(q.y, 0)), r = 7, ring = [];
      if (q.marker === 'x') {
        st.strokes.push({ pts: [px - r, py - r, px + r, py + r], color: col }); st.strokes.push({ pts: [px + r, py - r, px - r, py + r], color: col });
      } else {
        for (var k = 0; k <= 12; k++) ring.push(px + r * Math.cos(k / 12 * 2 * Math.PI), py + r * Math.sin(k / 12 * 2 * Math.PI));
        st.strokes.push({ pts: ring, color: col });
      }
      var box = [px - r - 3, py - r - 3, px + r + 3, py + r + 3];
      st.taken.push(box);
      later.push({ label: q.label, at: [px, py], col: col, box: box, near: true });
    });
    later.forEach(function (q) {
      if (!q.label) return;
      var lb = plotLabel(st, String(q.label).slice(0, 24), [q.at].concat(q.also || []), q.col);
      // a region's name written outside it: a short line from the name to the region says whose it is
      if (q.named) st.strokes.push({ pts: [Math.max(lb[0], Math.min(lb[2], q.at[0])), Math.max(lb[1], Math.min(lb[3], q.at[1])), q.at[0], q.at[1]],
                                     color: q.col, thin: 0.62 });
      if (q.near) {       // a point's name that had to go further away: a short line says whose it is
        var nx = Math.max(lb[0], Math.min(lb[2], q.at[0])), ny = Math.max(lb[1], Math.min(lb[3], q.at[1])), far = Math.hypot(nx - q.at[0], ny - q.at[1]);
        if (far > 40) st.strokes.push({ pts: [nx + (q.at[0] - nx) * 5 / far, ny + (q.at[1] - ny) * 5 / far, q.at[0] + (nx - q.at[0]) * 11 / far, q.at[1] + (ny - q.at[1]) * 11 / far], color: q.col, thin: 0.62 });
      }
      plotName(st, q.label, q.named ? q.box : union(q.box, lb));
    });
  }
  function plotSummary(st) { return 'graph of ' + st.axes + (st.names.length ? ', showing: ' + st.names.join(', ') : ''); }
  function plotPart(el, part) {
    var st = el.plot, k = norm(part), b = st.parts[k];
    if (!b) { var has = Object.keys(st.parts).filter(function (n) { return n.indexOf(k) >= 0; }); if (has.length === 1) b = st.parts[has[0]]; }
    return b ? [b[0] + el.x, b[1] + el.y, b[2] + el.x, b[3] + el.y] : null;
  }

  // ── figures: block diagrams, grids and graphs of nodes ────────────────────
  // Three drawings with one shape inside: a list of GROUPS (a block, an arrow,
  // a cell…), each the pen strokes of one piece and the pieces it needs first.
  // A figure is laid out whole, once, and can be drawn a few pieces at a time
  // (`first`, then `more`), so nothing moves while it grows. Its pieces are its
  // `part`s, as in a flow: circle, box, point, shade, trace, or an arrow's end.
  var MIN_FIG_SCALE = 0.6, FIG_INK = COLORS.black;

  function words(v) { return v === undefined || v === null ? '' : typeof v === 'object' ? String(v.label === undefined ? '' : v.label) : String(v); }
  // Plain words, or a little TeX between dollar signs.
  function figText(fonts, text, size, maxW, seed, align) {
    text = String(text).trim();
    var m = /^\$([^$]+)\$$/.exec(text);
    if (m) { var f = layoutFormula(fonts, m[1], size * 1.08, seed); return { strokes: f.strokes, bbox: f.bbox, unsupported: f.unsupported }; }
    // words with TeX among them, between dollars or bare: one line, laid out as a formula
    // to_text(raw), max_turns: a name in code, not a letter with a subscript
    var code = !/[\\$^{]/.test(text) && /(^|[^A-Za-z0-9])[A-Za-z]{2,}[A-Za-z0-9]*_[A-Za-z]{2,}/.test(text);
    if (!code && /\\[a-zA-Z]|\$[^$]+\$|[A-Za-z0-9)][_^][{A-Za-z0-9]/.test(text)) {
      var bits = /\$/.test(text) ? text.split('$') : null, tex = bits ? bits.map(function (b, i) { return i % 2 ? b : b ? '\\text{' + b + '}' : ''; }).join('')
        : /^[^\\]*$/.test(text) && / /.test(text) ? text.replace(/([^\s]*[_^][^\s]*)|([^_^\s]+(?:\s+[^_^\s]+)*\s*)/g, function (_m, f, w) { return f || '\\text{' + w + '}'; }) : text.replace(/([A-Za-z]{2,}(?:\s+[A-Za-z]{2,})*)(?![^{]*\})/g, function (w, _g, at, all) { return all[at - 1] === '\\' ? w : '\\text{' + w + '}'; });
      var q = layoutFormula(fonts, tex, size, seed);
      if (!q.unsupported.length) return { strokes: q.strokes, bbox: q.bbox, unsupported: [] };
    }
    return layoutText(fonts, text.replace(/\$/g, '').replace(/\\times/g, '×').replace(/\\cdot/g, '·').replace(/\\([a-z]+)/g, '$1'), size, maxW, seed, align === undefined ? 0.5 : align);
  }
  function Fig(fonts, seed) {
    this.fonts = fonts; this.seed = seed; this.rand = rng(seed); this.groups = []; this.byKey = {}; this.parts = {}; this.names = []; this.taken = []; this.warnings = []; this.unsupported = [];
  }
  Fig.prototype.group = function (key, needs) {
    var k = norm(key), g = { key: k, needs: (needs || []).map(norm), strokes: [], drawn: false };
    this.groups.push(g); (this.byKey[k] = this.byKey[k] || []).push(g);
    return g;
  };
  Fig.prototype.name = function (key, box, quiet) { var k = norm(key); if (!k) return; if (!this.parts[k]) this.parts[k] = box; if (!quiet && this.names.indexOf(String(key)) < 0) this.names.push(String(key)); };
  Fig.prototype.wob = function (n) { return (this.rand() - 0.5) * (n || 2.2); };
  Fig.prototype.line = function (g, pts, col, opt) {      // a ruled line by hand: each stretch bends a hair
    var out = [pts[0], pts[1]];
    for (var i = 2; i < pts.length; i += 2) {
      var L = Math.hypot(pts[i] - pts[i - 2], pts[i + 1] - pts[i - 1]);
      if (L > 40) out.push((pts[i] + pts[i - 2]) / 2 + this.wob(), (pts[i + 1] + pts[i - 1]) / 2 + this.wob());
      out.push(pts[i], pts[i + 1]);
    }
    var s = { pts: out, color: col || FIG_INK };
    for (var k in opt || {}) s[k] = opt[k];
    g.strokes.push(s);
    return s;
  };
  Fig.prototype.head = function (g, from, to, col, size) {
    var a = Math.atan2(to[1] - from[1], to[0] - from[0]), h = size || 13;
    g.strokes.push({ pts: [to[0] - h * Math.cos(a - 0.45), to[1] - h * Math.sin(a - 0.45), to[0], to[1], to[0] - h * Math.cos(a + 0.45), to[1] - h * Math.sin(a + 0.45)], color: col || FIG_INK });
  };
  Fig.prototype.shape = function (g, b, shape, col, opt) {
    var x0 = b[0], y0 = b[1], x1 = b[2], y1 = b[3], cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, p = [], n, r;
    if (shape === 'circle' || shape === 'plus') {
      for (n = 0; n <= 28; n++) p.push(cx + (x1 - x0) / 2 * Math.cos(n / 28 * 2 * Math.PI - 1.4), cy + (y1 - y0) / 2 * Math.sin(n / 28 * 2 * Math.PI - 1.4));
      var s = { pts: p, color: col }; for (var k in opt || {}) s[k] = opt[k]; g.strokes.push(s); return;
    }
    if (shape === 'triangle') return this.line(g, [cx, y0, x1, y1, x0, y1, cx, y0], col, opt);
    if (shape === 'diamond') return this.line(g, [cx, y0, x1, cy, cx, y1, x0, cy, cx, y0], col, opt);
    if (shape === 'db') {
      r = Math.min(12, (y1 - y0) / 5);
      for (n = 0; n <= 20; n++) p.push(cx + (x1 - x0) / 2 * Math.cos(n / 20 * 2 * Math.PI), y0 + r + r * Math.sin(n / 20 * 2 * Math.PI));
      g.strokes.push({ pts: p, color: col }); p = [x0, y0 + r, x0, y1 - r];
      for (n = 0; n <= 10; n++) p.push(cx - (x1 - x0) / 2 * Math.cos(n / 10 * Math.PI), y1 - r + r * Math.sin(n / 10 * Math.PI));
      p.push(x1, y0 + r); g.strokes.push({ pts: p, color: col }); return;
    }
    if (shape === 'round') {
      r = Math.min(16, (y1 - y0) / 2, (x1 - x0) / 2);
      [[x1 - r, y0 + r, -90], [x1 - r, y1 - r, 0], [x0 + r, y1 - r, 90], [x0 + r, y0 + r, 180]].forEach(function (c) { for (n = 0; n <= 4; n++) { var a = (c[2] + n * 22.5) * Math.PI / 180; p.push(c[0] + r * Math.cos(a), c[1] + r * Math.sin(a)); } });
      p.push(p[0], p[1]); this.line(g, p, col, opt); return;
    }
    this.line(g, [x0, y0, x1, y0, x1, y1, x0, y1, x0, y0], col, opt);
  };
  // Words centred at a point (or from a corner: 'l' starts at x), → their box.
  Fig.prototype.text = function (g, t, cx, cy, col, from, thin) {
    var w = bw(t.bbox), h = bh(t.bbox), x = from === 'l' ? cx : from === 'r' ? cx - w : cx - w / 2, y = cy - h / 2;
    (t.unsupported || []).forEach(function (u) { if (this.unsupported.indexOf(u) < 0) this.unsupported.push(u); }, this);
    t.strokes.forEach(function (p) { var q = []; for (var i = 0; i < p.length; i += 2) q.push(x + p[i] - t.bbox[0], y + p[i + 1] - t.bbox[1]); g.strokes.push({ pts: q, color: col || FIG_INK, thin: thin }); });
    return [x, y, x + w, y + h];
  };
  // Everything to its place: from the drawing's own units to a box starting at 0, 0.
  Fig.prototype.settle = function (maxW, maxH, most) {
    var b = bbox(), self = this;
    this.groups.forEach(function (g) { g.strokes.forEach(function (s) { for (var i = 0; i < s.pts.length; i += 2) grow(b, s.pts[i], s.pts[i + 1]); }); });
    if (!isFinite(b[0])) b = [0, 0, 1, 1];
    var fit = Math.min(most || 1.5, maxW / Math.max(1, bw(b)), maxH / Math.max(1, bh(b))), s = this.scale = Math.max(MIN_FIG_SCALE, fit);
    this.groups.forEach(function (g) { g.strokes.forEach(function (q) { q.pts = q.pts.map(function (v, i) { return (v - b[i % 2]) * s; }); if (s < 1) q.thin = Math.max(0.62, (q.thin || 1) * s); }); });
    Object.keys(this.parts).forEach(function (k) { self.parts[k] = self.parts[k].map(function (v, i) { return (v - b[i % 2]) * s; }); });
    this.w = bw(b) * s; this.h = bh(b) * s; this.origin = b;
    return this;
  };
  // The pieces a list of names stands for, in drawing order. A block brings what is inside it and the frame it stands in;
  // an arrow comes when both of its ends are there.
  Fig.prototype.take = function (list) {
    var self = this, want = {}, out = [];
    if (!list) this.groups.forEach(function (g) { want[g.key] = 1; });
    else list.forEach(function (p) {
      var k = self.find(p); if (k === null) { self.missing = self.missing || String(p); return; }
      (self.inside && self.inside[k] || [k]).forEach(function (q) { want[q] = 1; });
      (self.around && self.around[k] || []).forEach(function (q) { want[q] = 1; });
    });
    this.groups.forEach(function (g) { if (!g.drawn && want[g.key]) { g.drawn = true; out.push(g); } });
    this.groups.forEach(function (g) {
      if (!g.drawn && g.needs.length && g.needs.every(function (k) { return self.byKey[k] && self.byKey[k].every(function (q) { return q.drawn; }); })) { g.drawn = true; out.push(g); }
    });
    return out;
  };
  Fig.prototype.left = function () { return this.groups.filter(function (g) { return !g.drawn && g.strokes.length; }); };
  Fig.prototype.find = function (part) {
    var k = norm(part).replace(/\s*(->|→|to)\s*(?=\S+$)/, function (m, a) { return a === 'to' ? m : ' -> '; }), self = this;
    if (this.alias && this.alias[k] !== undefined) return this.alias[k];
    if (this.parts[k]) return k;
    var has = Object.keys(this.parts).filter(function (n) { return n.indexOf(k) >= 0 && (n.indexOf('->') >= 0) === (k.indexOf('->') >= 0); });
    if (has.length === 1) return has[0];
    return self.spot && self.spot(k) ? k : null;
  };
  Fig.prototype.box = function (part) { var k = this.find(part); return k === null ? null : this.parts[k] || this.spot(k); };
  Fig.prototype.freeSpot = function (cands, w, h) {        // the first of these middles where words of this size are on nothing; else the least bad
    var best = null, bc = Infinity, taken = this.taken;
    cands.some(function (c) {
      var b = [c[0] - w / 2, c[1] - h / 2, c[0] + w / 2, c[1] + h / 2], cost = 0;
      taken.forEach(function (t) { cost += overlapArea(pad(b, 3), t); });
      if (cost < bc) { bc = cost; best = b; }
      return cost === 0;
    });
    this.taken.push(best);
    return best;
  };

  // ── block diagrams ────────────────────────────────────────────────────────
  // Rows and columns of blocks, inside one another as deep as the thing is:
  // { col: [ "tokens", { label: "decoder block", times: "×32", col: [ … ] }, "softmax" ], links: [ ["a", "b", "label"], … ] }
  function layoutBlocks(fonts, spec, maxW, maxH, seed) {
    var f = new Fig(fonts, seed), all = [], links = [], self = this, count = 0;
    f.inside = {}; f.around = {}; f.alias = {};
    (Array.isArray(spec.links) ? spec.links : []).slice(0, 40).forEach(function (l) {
      var o = Array.isArray(l) ? { from: l[0], to: l[1], label: l[2] } : l;
      if (o && o.from !== undefined && o.to !== undefined) links.push({ from: norm(o.from), to: norm(o.to), label: o.label ? String(o.label).slice(0, 30) : '', dashed: !!o.dashed, both: !!o.both, color: o.color });
    });
    function read(v, up) {
      var o = v && typeof v === 'object' && !Array.isArray(v) ? v : { label: words(v) }, kids = Array.isArray(o.row) ? o.row : Array.isArray(o.col) ? o.col : null;
      var n = { label: words(o).slice(0, 60), note: o.note ? String(o.note).slice(0, 60) : '', times: o.times ? String(o.times).slice(0, 12) : '', shape: o.shape, color: o.color, dashed: !!o.dashed, up: up, row: Array.isArray(o.row) };
      n.key = norm(o.id || n.label || ('#' + count)); count++;
      while (all.some(function (m) { return m.key === n.key; })) n.key += "'";
      all.push(n);
      if (kids) n.kids = kids.slice(0, 16).map(function (k) { return read(k, n); });
      n.frame = !!(kids && (n.label || n.times || o.frame));
      return n;
    }
    var root = read(Array.isArray(spec.row) || Array.isArray(spec.col) ? { row: spec.row, col: spec.row ? undefined : spec.col, label: spec.label, times: spec.times, frame: spec.frame, id: spec.name } : { col: [spec] }, null);
    all.forEach(function (n) { var l = norm(n.label); if (l && l !== n.key) f.alias[l] = f.alias[l] === undefined && !all.some(function (m) { return m.key === l; }) ? n.key : f.alias[l] === undefined ? undefined : null; });
    Object.keys(f.alias).forEach(function (k) { if (f.alias[k] === null || f.alias[k] === undefined) delete f.alias[k]; });
    var get = function (k) { k = f.alias[k] !== undefined ? f.alias[k] : k; for (var i = 0; i < all.length; i++) if (all[i].key === k) return all[i]; return null; };
    links = links.filter(function (l) { l.a = get(l.from); l.b = get(l.to); if (!l.a || !l.b || l.a === l.b) { f.badLink = f.badLink || (!l.a ? l.from : l.to); return false; } return true; });
    var tsize = function (t) { return [bw(t.bbox), bh(t.bbox)]; };
    function linkText(l) { return l.text || (l.text = figText(fonts, l.label, 22, 200, seed + 5)); }
    function measure(n) {
      if (!n.kids) {
        n.t = n.label && n.shape !== 'plus' ? figText(fonts, n.label, 28, 290, seed + n.key.length * 7) : n.shape === 'plus' ? figText(fonts, n.label || '+', 28, 80, seed) : null;
        n.nt = n.note ? figText(fonts, n.note, 21, 250, seed + 3) : null;
        var a = n.t ? tsize(n.t) : [0, 0], b = n.nt ? tsize(n.nt) : [0, 0];
        n.w = Math.max(a[0], b[0]) + 40; n.h = a[1] + (n.nt ? b[1] + 6 : 0) + 28;
        if (n.shape === 'circle' || n.shape === 'plus') n.w = n.h = Math.max(n.w - (n.shape === 'plus' ? 16 : 6), n.h - 4);
        else if (n.shape === 'diamond') { n.w *= 1.4; n.h *= 1.45; } else if (n.shape === 'triangle') { n.w *= 1.5; n.h *= 1.9; } else if (n.shape === 'db') n.h += 16;
        else if (n.shape === 'none') { n.w -= 24; n.h -= 14; } else n.w = Math.max(n.w, 74);
        return;
      }
      n.kids.forEach(measure);
      n.gaps = n.kids.slice(1).map(function (k, i) {
        var before = n.kids[i], g = n.row ? 48 : 40;
        links.forEach(function (l) {
          var x = l.a, y = l.b, in1 = function (p, c) { while (p) { if (p === c) return true; p = p.up; } return false; };
          if ((in1(x, before) && in1(y, k)) || (in1(x, k) && in1(y, before))) { g = Math.max(g, n.row ? 60 : 46); if (l.label) g = Math.max(g, n.row ? bw(linkText(l).bbox) + 44 : bh(linkText(l).bbox) + 34); }
        });
        return g;
      });
      // boxes of one stack are one width, boxes of one row one height: that is how a person lines them up
      var plainKids = n.kids.filter(function (k) { return !k.kids && (!k.shape || k.shape === 'box' || k.shape === 'round'); });
      var most = Math.max.apply(null, plainKids.map(function (k) { return n.row ? k.h : k.w; }).concat(0));
      plainKids.forEach(function (k) { if (n.row) k.h = most; else k.w = most; });
      var along = n.gaps.reduce(function (a, b) { return a + b; }, 0) + n.kids.reduce(function (a, k) { return a + (n.row ? k.w : k.h); }, 0);
      var across = Math.max.apply(null, n.kids.map(function (k) { return n.row ? k.h : k.w; }).concat(10));
      n.iw = n.row ? along : across; n.ih = n.row ? across : along; n.w = n.iw; n.h = n.ih; n.top = 0; n.side = 0;
      if (n.frame) {
        n.t = n.label ? figText(fonts, n.label, 26, 420, seed + 11, 0) : null; n.tt = n.times ? figText(fonts, n.times, 30, 160, seed + 13) : null;
        // skip arrows run beside the stack, inside the frame: room for them
        var skip = 0; links.forEach(function (l) { if (l.a.up === n && l.b.up === n && Math.abs(n.kids.indexOf(l.a) - n.kids.indexOf(l.b)) > 1) skip = 36; });
        n.side = 24 + (n.row ? 0 : skip); n.top = (n.t || n.tt ? Math.max(n.t ? bh(n.t.bbox) : 0, n.tt ? bh(n.tt.bbox) : 0) + 22 : 24); n.low = 24 + (n.row ? skip : 0);
        n.w = Math.max(n.iw + 2 * n.side, (n.t ? bw(n.t.bbox) : 0) + (n.tt ? bw(n.tt.bbox) + 30 : 0) + 34);
        // an arrow comes into a stack from above, at its middle: its name stays left of there, its count right
        if (!n.row) n.w = Math.max(n.w, 2 * (n.t ? bw(n.t.bbox) : 0) + 56, 2 * (n.tt ? bw(n.tt.bbox) : 0) + 50); n.h = n.ih + n.top + n.low;
      }
    }
    function put(n, x, y) {
      n.b = [x, y, x + n.w, y + n.h];
      if (!n.kids) return;
      var px = x + (n.w - n.iw) / 2, py = y + (n.top || 0);
      n.kids.forEach(function (k, i) {
        if (n.row) { put(k, px, py + (n.ih - k.h) / 2); px += k.w + (n.gaps[i] || 0); } else { put(k, px + (n.iw - k.w) / 2, py); py += k.h + (n.gaps[i] || 0); }
      });
    }
    measure(root); put(root, 0, 0);
    var framesOf = function (n) { var out = []; for (var p = n.up; p; p = p.up) if (p.frame) out.push(p.key); return out; };
    var under = function (n) { return [n.key].concat.apply([n.key], (n.kids || []).map(under)); };
    all.forEach(function (n) {
      f.inside[n.key] = under(n); f.around[n.key] = framesOf(n);
      f.name(n.key, n.b, n.key.charAt(0) === '#');
      var g = f.group(n.key), col = n.color ? color(n.color) : null;
      if (n.kids) {
        if (!n.frame) return;
        f.shape(g, n.b, 'round', col || COLORS.purple, { dash: n.dashed });
        [[0, 1, 2, 1], [0, 3, 2, 3], [0, 1, 0, 3], [2, 1, 2, 3]].forEach(function (e) { f.taken.push(pad([n.b[e[0]], n.b[e[1]], n.b[e[2]], n.b[e[3]]], 3)); });   // no words across the frame's own line
        if (n.t) f.taken.push(f.text(g, n.t, n.b[0] + 16, n.b[1] + 10 + bh(n.t.bbox) / 2, col || COLORS.purple, 'l'));
        if (n.tt) f.taken.push(f.text(g, n.tt, n.b[2] - 14, n.b[1] + 10 + bh(n.tt.bbox) / 2, COLORS.red, 'r'));
        return;
      }
      if (n.shape !== 'none') f.shape(g, n.b, n.shape, col || COLORS.blue, { dash: n.dashed });
      var cx = (n.b[0] + n.b[2]) / 2, cy = (n.b[1] + n.b[3]) / 2 + (n.shape === 'db' ? 8 : 0), th = n.t ? bh(n.t.bbox) : 0, nh = n.nt ? bh(n.nt.bbox) + 6 : 0;
      if (n.t) f.text(g, n.t, cx, cy - nh / 2, n.shape === 'none' && col ? col : FIG_INK);
      if (n.nt) f.text(g, n.nt, cx, cy + (th + 6) / 2, COLORS.green, null, 0.75);
      f.taken.push(n.b);
    });
    routeLinks(f, all, links, root.b);
    return f.settle(maxW, maxH, 1.35);
  }

  // Arrows between blocks find their own way: along a grid of small cells, round every block, with as few turns as they can,
  // keeping off each other. The first and last stretch leave and meet a block squarely, at the middle of a side.
  function routeLinks(f, all, links, whole) {
    var C = 12, PADC = 6, x0 = whole[0] - C * PADC, y0 = whole[1] - C * PADC, nx = Math.ceil((whole[2] - whole[0]) / C) + 2 * PADC, ny = Math.ceil((whole[3] - whole[1]) / C) + 2 * PADC;
    if (nx * ny > 60000) return;
    var used = {}, ports = {}, D = [[1, 0], [0, 1], [-1, 0], [0, -1]];
    var isUp = function (n, p) { for (; n; n = n.up) if (n === p) return true; return false; };
    // the short ones first: they have only one way to go
    links.slice().sort(function (p, q) { return dist(p) - dist(q); }).forEach(function (l) {
      var A = l.a.b, B = l.b.b, cost = new Float32Array(nx * ny);
      all.forEach(function (n) {
        var leaf = !n.kids, own = n === l.a || n === l.b;
        if (!leaf && !n.frame) return;
        if (!leaf && (isUp(l.a, n) || isUp(l.b, n)) && !own) return;
        var m = own ? 2 : 6, i0 = Math.max(0, Math.ceil((n.b[0] - m - x0) / C)), i1 = Math.min(nx - 1, Math.floor((n.b[2] + m - x0) / C)), j0 = Math.max(0, Math.ceil((n.b[1] - m - y0) / C)), j1 = Math.min(ny - 1, Math.floor((n.b[3] + m - y0) / C));
        for (var j = j0; j <= j1; j++) for (var i = i0; i <= i1; i++) cost[j * nx + i] += leaf || own ? 1e4 : 9;
      });
      f.taken.forEach(function (t) { for (var j = Math.max(0, Math.ceil((t[1] - y0) / C)); j <= Math.min(ny - 1, Math.floor((t[3] - y0) / C)); j++) for (var i = Math.max(0, Math.ceil((t[0] - x0) / C)); i <= Math.min(nx - 1, Math.floor((t[2] - x0) / C)); i++) cost[j * nx + i] += 6; });
      var sides = function (n) {
        var b = n.b, cx = (b[0] + b[2]) / 2, cy = (b[1] + b[3]) / 2;
        return [[b[2], cy, 0], [cx, b[3], 1], [b[0], cy, 2], [cx, b[1], 3]].map(function (p) {
          return { p: p, d: p[2], i: Math.max(0, Math.min(nx - 1, p[2] === 0 ? Math.floor((p[0] + 3 - x0) / C) + 1 : p[2] === 2 ? Math.ceil((p[0] - 3 - x0) / C) - 1 : Math.round((p[0] - x0) / C))),
                   j: Math.max(0, Math.min(ny - 1, p[2] === 1 ? Math.floor((p[1] + 3 - y0) / C) + 1 : p[2] === 3 ? Math.ceil((p[1] - 3 - y0) / C) - 1 : Math.round((p[1] - y0) / C))), busy: ports[n.key + p[2]] || 0 };
        });
      };
      var S = sides(l.a), T = sides(l.b), best = new Float64Array(nx * ny * 4).fill(Infinity), from = new Int32Array(nx * ny * 4).fill(-1), start = {}, goal = {}, open = [];
      T.forEach(function (t) { var s = (t.j * nx + t.i) * 4 + (t.d + 2) % 4; goal[s] = t; });
      var push = function (c, s) { open.push([c, s]); var i = open.length - 1; while (i) { var p = (i - 1) >> 1; if (open[p][0] <= open[i][0]) break; var q = open[p]; open[p] = open[i]; open[i] = q; i = p; } };
      var pop = function () { var r = open[0], z = open.pop(); if (open.length) { open[0] = z; var i = 0; for (;;) { var a = 2 * i + 1, m = i; if (a < open.length && open[a][0] < open[m][0]) m = a; if (a + 1 < open.length && open[a + 1][0] < open[m][0]) m = a + 1; if (m === i) break; var q = open[m]; open[m] = open[i]; open[i] = q; i = m; } } return r; };
      S.forEach(function (s) { var k = (s.j * nx + s.i) * 4 + s.d, c = s.busy * 5 + cost[s.j * nx + s.i]; if (c < best[k]) { best[k] = c; start[k] = s; push(c, k); } });
      var end = -1, endCost = Infinity;
      while (open.length) {
        var top = pop(), c = top[0], k = top[1];
        if (c > best[k]) continue;
        if (c >= endCost) break;
        if (goal[k]) { var tc = c + goal[k].busy * 5; if (tc < endCost) { endCost = tc; end = k; } }
        var d = k & 3, cell = k >> 2, ci = cell % nx, cj = (cell - ci) / nx;
        for (var nd = 0; nd < 4; nd++) {
          if (nd === (d + 2) % 4) continue;
          var ii = ci + D[nd][0], jj = cj + D[nd][1];
          if (ii < 0 || jj < 0 || ii >= nx || jj >= ny) continue;
          var nc = jj * nx + ii, u = used[nc] || 0, step = 1 + cost[nc] + (nd !== d ? 7 : 0) + (u & (nd % 2 ? 2 : 1) ? 8 : u ? 2 : 0), nk = nc * 4 + nd;
          if (c + step < best[nk]) { best[nk] = c + step; from[nk] = k; push(c + step, nk); }
        }
      }
      if (end < 0) return;
      var cells = []; for (var q = end; q >= 0; q = from[q]) { cells.unshift(q); if (start[q] && from[q] < 0) break; }
      var s0 = start[cells[0]], t0 = goal[end];
      ports[l.a.key + s0.d] = (ports[l.a.key + s0.d] || 0) + 1; ports[l.b.key + t0.d] = (ports[l.b.key + t0.d] || 0) + 1;
      var P = cells.map(function (v) { var ce = v >> 2, i = ce % nx; used[ce] = (used[ce] || 0) | (v & 1 ? 2 : 1); return [x0 + i * C, y0 + (ce - i) / nx * C, v & 3]; });
      // straight runs, each moved to the line of the block's side it leaves or meets
      var runs = []; P.forEach(function (p) { var r = runs[runs.length - 1]; if (r && r.d === p[2]) r.pts.push(p); else runs.push({ d: p[2], pts: [r ? r.pts[r.pts.length - 1] : p, p] }); });
      runs.forEach(function (r) { r.v = r.d % 2 ? r.pts[1][0] : r.pts[1][1]; });
      runs[0].v = s0.d % 2 ? s0.p[0] : s0.p[1]; var last = runs[runs.length - 1], endv = t0.d % 2 ? t0.p[0] : t0.p[1], pts = [s0.p[0], s0.p[1]];
      if (runs.length > 1) {
        last.v = endv;
        for (var r = 1; r < runs.length; r++) { var a1 = runs[r - 1], b1 = runs[r]; pts.push(a1.d % 2 ? a1.v : b1.v, a1.d % 2 ? b1.v : a1.v); }
      }
      pts.push(t0.p[0], t0.p[1]);
      // a small step in the middle of a straight way is a person's slightly slanted line
      if (runs.length === 3 && s0.d === (t0.d + 2) % 4 && Math.abs(s0.d % 2 ? s0.p[0] - t0.p[0] : s0.p[1] - t0.p[1]) < 20) pts = [s0.p[0], s0.p[1], t0.p[0], t0.p[1]];
      var name = l.a.key + ' -> ' + l.b.key, g = f.group(name, [l.a.key, l.b.key]), col = l.color ? color(l.color) : FIG_INK, n = pts.length, bb = bbox();
      f.line(g, pts, col, l.dashed ? { dash: true } : null);
      f.head(g, [pts[n - 4], pts[n - 3]], [pts[n - 2], pts[n - 1]], col); if (l.both) f.head(g, [pts[2], pts[3]], [pts[0], pts[1]], col);
      for (var i = 0; i < n; i += 2) grow(bb, pts[i], pts[i + 1]);
      f.name(name, pad(bb, 6), true);
      if (l.label) {
        var t = l.text || figText(f.fonts, l.label, 22, 200, f.seed + 5), w = bw(t.bbox), h = bh(t.bbox), cands = [], segs = [];
        for (i = 0; i + 3 < n; i += 2) segs.push([Math.hypot(pts[i + 2] - pts[i], pts[i + 3] - pts[i + 1]), i]);
        segs.sort(function (a, b) { return b[0] - a[0]; }).forEach(function (sg) {
          [0.5, 0.3, 0.7].forEach(function (u) { var i = sg[1], mx = pts[i] + (pts[i + 2] - pts[i]) * u, my = pts[i + 1] + (pts[i + 3] - pts[i + 1]) * u, flat = Math.abs(pts[i + 3] - pts[i + 1]) < Math.abs(pts[i + 2] - pts[i]);
            if (flat) cands.push([mx, my - h / 2 - 8], [mx, my + h / 2 + 8]); else cands.push([mx + w / 2 + 10, my], [mx - w / 2 - 10, my]); });
        });
        var sp = f.freeSpot(cands, w, h);
        f.text(g, t, (sp[0] + sp[2]) / 2, (sp[1] + sp[3]) / 2, col, null, 0.8);
      }
      l.pts = pts;
      for (i = 0; i + 3 < n; i += 2) f.taken.push(pad([Math.min(pts[i], pts[i + 2]), Math.min(pts[i + 1], pts[i + 3]), Math.max(pts[i], pts[i + 2]), Math.max(pts[i + 1], pts[i + 3])], 3));
    });
    function dist(l) { return Math.abs(l.a.b[0] + l.a.b[2] - l.b.b[0] - l.b.b[2]) + Math.abs(l.a.b[1] + l.a.b[3] - l.b.b[1] - l.b.b[3]); }
  }

  // ── grids ─────────────────────────────────────────────────────────────────
  // Cells with something in them: a matrix, an array, a table filled in step by step, memory, a page of pixels.
  function layoutGrid(fonts, spec, maxW, maxH, seed) {
    var f = new Fig(fonts, seed), rows = (Array.isArray(spec.rows) ? spec.rows : []).slice(0, 16).map(function (r) { return (Array.isArray(r) ? r : [r]).slice(0, 20); });
    if (!rows.length) { var sz = Array.isArray(spec.size) ? spec.size : [1, 1]; for (var a = 0; a < Math.min(16, num(sz[0], 1)); a++) { rows.push([]); for (var b = 0; b < Math.min(20, num(sz[1], 1)); b++) rows[a].push(''); } }
    var R = rows.length, N = Math.max.apply(null, rows.map(function (r) { return r.length; }).concat(1)), list = function (v) { return Array.isArray(v) ? v : []; }, many = N > 10 || R > 9, size = many ? 23 : 28;
    var T = rows.map(function (r, i) { return r.map(function (v, j) { var s = words(v); return s === '' ? null : figText(fonts, s.slice(0, 40), size, 230, seed + i * 31 + j); }); });
    var cw = [], ch = [], rn = list(spec.row_names).slice(0, R).map(function (v, i) { return figText(fonts, String(v), 24, 240, seed + i, 1); }), cn = list(spec.col_names).slice(0, N).map(function (v, i) { return figText(fonts, String(v), 24, 150, seed + 50 + i); });
    var i, j, numeric = rows.every(function (r) { return r.every(function (v) { return words(v).length < 7; }); });
    // what is written into the cells later needs its room now ("widest": the longest of it, a column at a time)
    var due = list(spec.widest).slice(0, N).map(function (v, i) { var s = words(v); return s === '' ? null : figText(fonts, s.slice(0, 40), size, 260, seed + 90 + i); });
    for (j = 0; j < N; j++) { cw[j] = many ? 44 : 58; for (i = 0; i < R; i++) if (T[i][j]) cw[j] = Math.max(cw[j], bw(T[i][j].bbox) + 34); if (due[j]) cw[j] = Math.max(cw[j], bw(due[j].bbox) + 34); if (cn[j]) cw[j] = Math.max(cw[j], bw(cn[j].bbox) + 30); }
    if (numeric) { var mx = Math.max.apply(null, cw); if (mx < 130) cw = cw.map(function () { return mx; }); }
    for (i = 0; i < R; i++) { ch[i] = many ? 40 : 52; for (j = 0; j < N; j++) if (T[i][j]) ch[i] = Math.max(ch[i], bh(T[i][j].bbox) + 18); }
    if (due.length) { var dh = Math.max.apply(null, due.map(function (t) { return t ? bh(t.bbox) + 18 : 0; })); if (dh > 60) ch = ch.map(function (h) { return Math.max(h, dh); }); }
    var X = [0], Y = [0]; cw.forEach(function (w) { X.push(X[X.length - 1] + w); }); ch.forEach(function (h) { Y.push(Y[Y.length - 1] + h); });
    var base = f.group('grid'), col = color(spec.color || 'blue'), W0 = X[N], H0 = Y[R], up = 0, lw = 0, sheets = Math.max(1, Math.min(8, Math.round(num(spec.sheets, 1))));
    for (i = sheets - 1; i > 0; i--) { var dp = 15 * i; f.line(base, [dp, 15 - dp, dp, -dp, W0 + dp, -dp, W0 + dp, H0 - dp, W0 + dp - 15, H0 - dp], col, { thin: 0.75 }); }
    f.line(base, [0, 0, W0, 0, W0, H0, 0, H0, 0, 0], col);
    if (spec.lines !== false) { for (j = 1; j < N; j++) f.line(base, [X[j], 0, X[j], H0], col, { thin: 0.66 }); for (i = 1; i < R; i++) f.line(base, [0, Y[i], W0, Y[i]], col, { thin: 0.66 }); }
    cn.forEach(function (t, k) { up = Math.max(up, bh(t.bbox)); });
    cn.forEach(function (t, k) { f.text(base, t, (X[k] + X[k + 1]) / 2 + (sheets - 1) * 15, -10 - (sheets - 1) * 15 - bh(t.bbox) / 2, COLORS.purple, null, 0.85); });
    rn.forEach(function (t, k) { lw = Math.max(lw, bw(t.bbox)); f.text(base, t, -14, (Y[k] + Y[k + 1]) / 2, COLORS.purple, 'r', 0.85); });
    if (spec.title) { var tt = figText(fonts, String(spec.title).slice(0, 60), 28, Math.max(W0, 560), seed + 9, 0); f.text(base, tt, rn.length ? -lw - 14 : 0, -(up ? up + 18 : 8) - (sheets - 1) * 15 - bh(tt.bbox) / 2 - 4, FIG_INK, 'l'); }
    f.R = R; f.N = N; f.X = X; f.Y = Y; f.size = size; f.cellInk = {};
    var cell = function (r, c) { return [X[c - 1], Y[r - 1], X[c], Y[r]]; };
    for (i = 0; i < R; i++) for (j = 0; j < N; j++) {
      var g = f.group('r' + (i + 1) + 'c' + (j + 1)), v = rows[i][j]; g.cell = (i + 1) + ',' + (j + 1);
      if (T[i] && T[i][j]) { f.text(g, T[i][j], (X[j] + X[j + 1]) / 2, (Y[i] + Y[i + 1]) / 2, v && v.color ? color(v.color) : FIG_INK); f.cellInk[g.cell] = 1; }
      f.parts['r' + (i + 1) + 'c' + (j + 1)] = cell(i + 1, j + 1);
    }
    for (i = 1; i <= R; i++) f.parts['row ' + i] = [0, Y[i - 1], W0, Y[i]];
    for (j = 1; j <= N; j++) f.parts['col ' + j] = [X[j - 1], 0, X[j], H0];
    f.alias = {}; f.inside = {}; f.around = {};
    var cellsOf = function (r0, c0, r1, c1) { var o = []; for (var p = r0; p <= r1; p++) for (var q = c0; q <= c1; q++) o.push('r' + p + 'c' + q); return o; };
    for (i = 1; i <= R; i++) f.inside['row ' + i] = cellsOf(i, 1, i, N); for (j = 1; j <= N; j++) f.inside['col ' + j] = cellsOf(1, j, R, j);
    list(spec.row_names).slice(0, R).forEach(function (v, k) { f.alias[norm(v)] = 'row ' + (k + 1); }); list(spec.col_names).slice(0, N).forEach(function (v, k) { if (f.alias[norm(v)] === undefined) f.alias[norm(v)] = 'col ' + (k + 1); });
    Object.keys(f.inside).forEach(function (k) { f.around[k] = ['grid']; }); for (var key in f.byKey) if (key !== 'grid') f.around[key] = ['grid'];
    f.names = ['r1c1 … r' + R + 'c' + N, 'row 1 … row ' + R, 'col 1 … col ' + N, 'r1c1:r2c2 (a block of cells)'];
    f.settle(maxW, maxH);
    // a stretch of cells, or a cell by the only value it holds
    f.spot = function (k) {
      var m = /^r(\d+)c(\d+)\s*:\s*r(\d+)c(\d+)$/.exec(k), p = m && f.parts['r' + m[1] + 'c' + m[2]], q = m && f.parts['r' + m[3] + 'c' + m[4]];
      if (p && q) { f.inside[k] = cellsOf(Math.min(+m[1], +m[3]), Math.min(+m[2], +m[4]), Math.max(+m[1], +m[3]), Math.max(+m[2], +m[4])); f.around[k] = ['grid']; return union(p, q); }
      var hit = []; rows.forEach(function (r, a) { r.forEach(function (v, b) { if (norm(words(v)) === k) hit.push('r' + (a + 1) + 'c' + (b + 1)); }); });
      return hit.length === 1 ? f.parts[hit[0]] : null;
    };
    return f;
  }
  // Something written in a cell of a grid that is on the board; what was in the cell goes first.
  function fillCell(f, r, c, text, col, seed) {
    var b = f.parts['r' + r + 'c' + c]; if (!b) return null;
    var g = { strokes: [], cell: r + ',' + c }, t = figText(f.fonts, String(text).slice(0, 40), f.size * f.scale, 260, seed), k = Math.min(1, (bw(b) - 8) / Math.max(1, bw(t.bbox)), (bh(b) - 6) / Math.max(1, bh(t.bbox)));
    var x = (b[0] + b[2]) / 2 - bw(t.bbox) * k / 2, y = (b[1] + b[3]) / 2 - bh(t.bbox) * k / 2;
    t.strokes.forEach(function (p) { g.strokes.push({ pts: p.map(function (v, i) { return i % 2 ? y + (v - t.bbox[1]) * k : x + (v - t.bbox[0]) * k; }), color: col, thin: Math.max(0.62, Math.min(1, k * f.scale)) }); });
    g.over = !!f.cellInk[g.cell]; f.cellInk[g.cell] = 1; g.bad = t.unsupported || [];
    return g;
  }

  // ── graphs of nodes ───────────────────────────────────────────────────────
  // A network in layers, a tree, a state machine, a road map: nodes where they are put, straight edges between them.
  function layoutGraph(fonts, spec, maxW, maxH, seed) {
    var f = new Fig(fonts, seed), nodes = [], by = {}, i, edges = [], layers = Array.isArray(spec.layers) ? spec.layers.slice(0, 8) : null, across = spec.dir !== 'TD';
    f.alias = {}; f.inside = {}; f.around = {};
    var node = function (o, x, y, lay) {
      if (nodes.length >= 40) return null;
      var v = o && typeof o === 'object' ? o : { label: words(o) }, n = { label: v.label === undefined ? String(v.id === undefined ? '' : v.id) : String(v.label), x: x, y: y, color: v.color, note: v.note, shape: v.shape, lay: lay };
      n.key = norm(v.id === undefined ? n.label : v.id); while (by[n.key]) n.key += "'"; by[n.key] = n; nodes.push(n);
      if (norm(n.label) !== n.key && !by[norm(n.label)] && f.alias[norm(n.label)] === undefined) f.alias[norm(n.label)] = n.key;
      return n;
    };
    if (layers) {
      var most = Math.max.apply(null, layers.map(function (l) { return (Array.isArray(l) ? l : [l]).length; }));
      layers.forEach(function (l, a) { l = (Array.isArray(l) ? l : [l]).slice(0, 9); l.forEach(function (o, b) { var p = (most - l.length) / 2 + b; node(o, across ? a * 1.9 : p, across ? p : a * 1.5, a); }); });
    } else (Array.isArray(spec.nodes) ? spec.nodes : []).slice(0, 40).forEach(function (o) { if (o) node(o, num(o.x, 0), num(o.y, 0)); });
    if (!nodes.length) return f.settle(maxW, maxH);
    var r = 30; nodes.forEach(function (n) { n.t = figText(fonts, n.label, 27, 118, seed + n.key.length * 5); n.nt = n.note !== undefined && n.note !== '' ? figText(fonts, String(n.note).slice(0, 40), 21, 170, seed + 2) : null; if (!n.shape && Math.hypot(bw(n.t.bbox), bh(n.t.bbox)) / 2 > 58) n.shape = 'box'; if (n.shape !== 'box') r = Math.max(r, Math.hypot(bw(n.t.bbox), bh(n.t.bbox)) / 2 + 5); });
    r = Math.min(r, 92);
    var near = Infinity; nodes.forEach(function (n, a) { nodes.slice(a + 1).forEach(function (m) { var d = Math.hypot(n.x - m.x, n.y - m.y); if (d > 0.01) near = Math.min(near, d); }); });
    if (!isFinite(near)) near = 1;
    var hasLab = (Array.isArray(spec.edges) ? spec.edges : []).some(function (e) { return e && (Array.isArray(e) ? e[2] !== undefined && e[2] !== '' : e.label); }), U = (r * (hasLab ? 4.1 : 3.1)) / near, noted = nodes.some(function (n) { return n.nt; });
    nodes.forEach(function (n) { n.hw = n.shape === 'box' ? bw(n.t.bbox) / 2 + 16 : r; n.hh = n.shape === 'box' ? bh(n.t.bbox) / 2 + 12 : r;
      if (n.shape === 'triangle') { var th = bh(n.t.bbox) + 16; n.hh = Math.max(r, th * 0.9); n.hw = Math.max(r, (bw(n.t.bbox) + 14) * n.hh / (2 * n.hh - th)); } });
    // no two of them closer than an arrow (and its words) needs, along or down, whichever is easier
    nodes.forEach(function (n, a) { nodes.slice(a + 1).forEach(function (m) {
      var dx = Math.abs(n.x - m.x), dy = Math.abs(n.y - m.y); if (dx + dy < 0.01 || (n.shape !== 'box' && m.shape !== 'box')) return;
      U = Math.max(U, Math.min(dx > 0.01 ? (n.hw + m.hw + (hasLab ? 110 : 56)) / dx : Infinity, dy > 0.01 ? (n.hh + m.hh + (hasLab ? 64 : 50)) / dy : Infinity));
    }); });
    // side by side: room between two circles for the words on their arrow, and under them for both their notes
    var U0 = U, wantU = U;
    nodes.forEach(function (n, a) { nodes.slice(a + 1).forEach(function (m) {
      var dx = Math.abs(n.x - m.x), dy = Math.abs(n.y - m.y); if (dx < 0.01 || dy > dx * 0.35) return;
      var lab = 0; (Array.isArray(spec.edges) ? spec.edges : []).forEach(function (e) { var o = Array.isArray(e) ? [e[0], e[1], e[2]] : e ? [e.from, e.to, e.label] : [], k0 = norm(o[0]), k1 = norm(o[1]); if (o[2] !== undefined && o[2] !== null && ((k0 === n.key && k1 === m.key) || (k0 === m.key && k1 === n.key))) lab = Math.max(lab, bw(figText(fonts, String(o[2]).slice(0, 24), 23, 170, seed + 8).bbox)); });
      if (lab) wantU = Math.max(wantU, (n.hw + m.hw + lab + 16) / dx);
      if (n.nt && m.nt && dy * U < 40 && !nodes.some(function (q) { return q !== n && q !== m && Math.abs(q.y - n.y) < 0.01 && (q.x - n.x) * (q.x - m.x) < 0; })) wantU = Math.max(wantU, ((bw(n.nt.bbox) + bw(m.nt.bbox)) / 2 + 22) / dx);
    }); });
    U = Math.min(wantU, U0 * 1.7);
    nodes.forEach(function (n) { n.cx = n.x * U; n.cy = n.y * U * (noted && !hasLab ? 1.15 : 1); });
    var full = layers && (spec.edges === undefined || spec.edges === 'all');
    if (full) for (i = 0; i + 1 < layers.length; i++) nodes.forEach(function (a) { if (a.lay === i) nodes.forEach(function (b) { if (b.lay === i + 1) edges.push({ a: a, b: b, quiet: true }); }); });
    (Array.isArray(spec.edges) ? spec.edges : []).slice(0, 70).forEach(function (e) {
      var o = Array.isArray(e) ? { from: e[0], to: e[1], label: e[2] } : e || {}, get = function (k) { k = norm(k); return by[k] || by[f.alias[k]]; }, a = get(o.from), b = get(o.to);
      if (!a || !b) { f.badLink = f.badLink || String(!a ? o.from : o.to); return; }
      edges.push({ a: a, b: b, label: o.label === undefined || o.label === null ? '' : String(o.label).slice(0, 24), color: o.color, dashed: o.dashed });
    });
    nodes.forEach(function (n) {
      var b = [n.cx - n.hw, n.cy - n.hh, n.cx + n.hw, n.cy + n.hh], g = f.group(n.key);
      f.shape(g, b, n.shape === 'box' ? 'round' : n.shape === 'triangle' ? 'triangle' : 'circle', n.color ? color(n.color) : COLORS.blue); f.text(g, n.t, n.cx, n.shape === 'triangle' ? n.cy + n.hh - 8 - bh(n.t.bbox) / 2 : n.cy); f.name(n.key, b); f.taken.push(b);
      if (n.lay !== undefined) { var k = 'layer ' + (n.lay + 1); (f.inside[k] = f.inside[k] || []).push(n.key); f.parts[k] = f.parts[k] ? union(f.parts[k], b) : b; }
    });
    if (layers) (Array.isArray(spec.names) ? spec.names : []).slice(0, layers.length).forEach(function (nm, a) {
      if (!nm) return; var b = f.parts['layer ' + (a + 1)], t = figText(fonts, String(nm), 25, 190, seed + a), all = bbox(); nodes.forEach(function (n) { all = union(all, f.parts[n.key]); });
      var g = f.group('layer ' + (a + 1)), bx = across ? f.text(g, t, (b[0] + b[2]) / 2, all[3] + 14 + bh(t.bbox) / 2, COLORS.purple) : f.text(g, t, all[0] - 24, (b[1] + b[3]) / 2, COLORS.purple, 'r');
      f.inside['layer ' + (a + 1)].push(norm('layer ' + (a + 1))); f.alias[norm(nm)] = 'layer ' + (a + 1); f.taken.push(bx);
    });
    var directed = spec.directed !== undefined ? !!spec.directed : !full;
    edges.forEach(function (e) {
      var a = e.a, b = e.b, name = a.key + ' -> ' + b.key, g = f.group(name, [a.key, b.key]), col = e.color ? color(e.color) : e.quiet ? '#64748b' : FIG_INK, pts = [], k, mid, nrm;
      if (a === b) {                                         // back to itself: a loop over the top
        var R = r * 0.62, sx = 0, sy = 0, away = [0, -1], bestA = -2;
        // on the side where its arrows to others are not
        [[0, -1], [0, 1], [-1, 0], [1, 0]].forEach(function (v) {
          var worst = 1; edges.forEach(function (q) { var o = q.a === a ? q.b : q.b === a ? q.a : a; if (o === a) return; sx = o.cx - a.cx; sy = o.cy - a.cy; worst = Math.min(worst, 1 - (sx * v[0] + sy * v[1]) / (Math.hypot(sx, sy) || 1)); });
          if (worst > bestA + 0.01) { bestA = worst; away = v; }
        });
        var ox = a.cx + away[0] * (a.hw + R * 0.72), oy = a.cy + away[1] * (a.hh + R * 0.72), turn = Math.atan2(away[1], away[0]);
        for (k = 0; k <= 18; k++) { var an = turn + (-135 + 270 * k / 18) * Math.PI / 180; pts.push(ox + R * Math.cos(an), oy + R * Math.sin(an)); }
        mid = [ox + away[0] * R, oy + away[1] * R]; nrm = away;
      } else {
        var dx = b.cx - a.cx, dy = b.cy - a.cy, L = Math.hypot(dx, dy) || 1, ux = dx / L, uy = dy / L, bend = 0;
        if (edges.some(function (q) { return q.a === b && q.b === a; })) bend = 0.16 * L;
        else nodes.some(function (n) { if (n === a || n === b) return false; var t = (n.cx - a.cx) * ux + (n.cy - a.cy) * uy, off = Math.abs((n.cx - a.cx) * -uy + (n.cy - a.cy) * ux); if (t > 0 && t < L && off < r + 6) { bend = Math.max(r * 1.7, 0.2 * L); return true; } return false; });
        var ctl = [(a.cx + b.cx) / 2 + uy * bend * 2, (a.cy + b.cy) / 2 - ux * bend * 2], edge = function (n, to) {
          var ex = to[0] - n.cx, ey = to[1] - n.cy, q = Math.hypot(ex, ey) || 1; ex /= q; ey /= q;
          if (n.shape === 'triangle' && ey < -0.3) return [n.cx, n.cy - n.hh - 2];
          var d = n.shape === 'box' ? Math.min(Math.abs(ex) > 1e-6 ? n.hw / Math.abs(ex) : 1e9, Math.abs(ey) > 1e-6 ? n.hh / Math.abs(ey) : 1e9) : r; return [n.cx + ex * (d + 3), n.cy + ey * (d + 3)]; };
        var p = edge(a, ctl), q = edge(b, ctl); 
        if (bend) for (k = 0; k <= 14; k++) { var t = k / 14, s = 1 - t; pts.push(s * s * p[0] + 2 * s * t * ctl[0] + t * t * q[0], s * s * p[1] + 2 * s * t * ctl[1] + t * t * q[1]); } else pts = [p[0], p[1], q[0], q[1]];
        nrm = [uy, -ux]; mid = null;
      }
      var n = pts.length, bb = bbox(); for (k = 0; k < n; k += 2) grow(bb, pts[k], pts[k + 1]);
      if (n === 4) f.line(g, pts, col, { thin: e.quiet ? 0.62 : 1, dash: !!e.dashed }); else g.strokes.push({ pts: pts, color: col, dash: !!e.dashed });
      if (directed) f.head(g, [pts[n - 4], pts[n - 3]], [pts[n - 2], pts[n - 1]], col);
      e.pts = pts; e.g = g; e.mid = mid; e.nrm = nrm; f.name(name, pad(bb, 6), true); if (!directed) f.alias[norm(b.key + ' -> ' + a.key)] = norm(name);
    });
    // every edge is known: now the numbers on them, and the notes, where there is room
    var ink = []; edges.forEach(function (e) { for (var k = 0; k + 3 < e.pts.length; k += 2) { var m = Math.max(1, Math.ceil(Math.hypot(e.pts[k + 2] - e.pts[k], e.pts[k + 3] - e.pts[k + 1]) / 12)); for (var z = 0; z <= m; z++) { var px = e.pts[k] + (e.pts[k + 2] - e.pts[k]) * z / m, py = e.pts[k + 1] + (e.pts[k + 3] - e.pts[k + 1]) * z / m; ink.push([px - 3, py - 3, px + 3, py + 3]); } } });
    if (ink.length < 3000) f.taken = f.taken.concat(ink);
    edges.forEach(function (e) {
      if (!e.label) return; var t = figText(fonts, e.label, 23, 170, seed + 8), w = bw(t.bbox), h = bh(t.bbox), c = [], m = e.pts.length / 2 - 1;
      if (e.mid) c.push([e.mid[0] + e.nrm[0] * (w / 2 + 8), e.mid[1] + e.nrm[1] * (h / 2 + 8)], [e.mid[0] + r + w / 2, e.mid[1] + 6]);
      else [0.5, 0.38, 0.62, 0.26, 0.74].forEach(function (u) { var z = Math.min(m - 1, Math.floor(u * m)), v = u * m - z, px = e.pts[2 * z] + (e.pts[2 * z + 2] - e.pts[2 * z]) * v, py = e.pts[2 * z + 1] + (e.pts[2 * z + 3] - e.pts[2 * z + 1]) * v, o = Math.abs(e.nrm[0]) * w / 2 + Math.abs(e.nrm[1]) * h / 2 + 8;
        c.push([px + e.nrm[0] * o, py + e.nrm[1] * o], [px - e.nrm[0] * o, py - e.nrm[1] * o]); });
      var sp = f.freeSpot(c, w, h); f.text(e.g, t, (sp[0] + sp[2]) / 2, (sp[1] + sp[3]) / 2, e.color ? color(e.color) : COLORS.red, null, 0.85);
    });
    nodes.forEach(function (n) {
      if (!n.nt) return; var w = bw(n.nt.bbox), h = bh(n.nt.bbox), sp = f.freeSpot([[n.cx, n.cy + n.hh + h / 2 + 7], [n.cx, n.cy - n.hh - h / 2 - 7], [n.cx + n.hw + w / 2 + 9, n.cy], [n.cx - n.hw - w / 2 - 9, n.cy]], w, h);
      f.text(f.byKey[n.key][0], n.nt, (sp[0] + sp[2]) / 2, (sp[1] + sp[3]) / 2, COLORS.green, null, 0.75);
    });
    return f.settle(maxW, maxH);
  }
  // ── time, in lanes ────────────────────────────────────────────────────────
  // Who does what when: bars to scale along one line of time, a lane for each. A long wait can be cut out ("breaks").
  function layoutTimeline(fonts, spec, maxW, maxH, seed) {
    var f = new Fig(fonts, seed), lanes = (Array.isArray(spec.lanes) ? spec.lanes : []).slice(0, 10), all = [], cuts = (Array.isArray(spec.breaks) ? spec.breaks : []).filter(function (c) { return Array.isArray(c) && num(c[1], 0) > num(c[0], 0); }).map(function (c) { return [num(c[0], 0), num(c[1], 0)]; }).sort(function (a, b) { return a[0] - b[0]; }).slice(0, 4);
    f.alias = {}; f.inside = {}; f.around = {};
    lanes.forEach(function (l) { (l && Array.isArray(l.bars) ? l.bars : []).slice(0, 24).forEach(function (b) { if (b) all.push(num(b.from, 0), num(b.to, num(b.from, 0) + 1)); }); });
    if (!all.length) return f.settle(maxW, maxH);
    var lo = Math.min.apply(null, all), hi = Math.max.apply(null, all), CUT = 46;
    var kept = function (v) { var gone = 0; cuts.forEach(function (c) { gone += Math.max(0, Math.min(v, c[1]) - Math.max(lo, c[0])); }); return v - lo - gone; }, passed = function (v) { return cuts.filter(function (c) { return v >= c[1]; }).length + cuts.reduce(function (n, c) { return n + (v > c[0] && v < c[1] ? (v - c[0]) / (c[1] - c[0]) : 0); }, 0); };
    var names = lanes.map(function (l, i) { return l && l.name ? figText(fonts, l.name, 26, 230, seed + i) : null; }), left = Math.max.apply(null, names.map(function (t) { return t ? bw(t.bbox) + 20 : 0; })), room = Math.max(420, Math.min(maxW - left, 1300) - cuts.length * CUT), k = room / (kept(hi) || 1),
        LH = Math.max(62, Math.max.apply(null, names.map(function (t) { return t ? bh(t.bbox) + 16 : 0; })));      // a name on two lines needs a taller lane, or it runs into the next name
    var X = function (v) { return left + kept(v) * k + passed(v) * CUT; }, base = f.group('time'), end = X(hi), bottom = lanes.length * LH + 6, unitY = bottom + 58;
    names.forEach(function (t, i) { if (t) f.text(base, t, left - 16, i * LH + LH / 2, COLORS.purple, 'r'); f.line(base, [left, (i + 1) * LH, end, (i + 1) * LH], '#94a3b8', { thin: 0.62 }); });
    f.line(base, [left, bottom, end + 26, bottom]); f.head(base, [end, bottom], [end + 26, bottom]);
    cuts.forEach(function (c) { var x = X(c[0]) + CUT / 2; [-5, 5].forEach(function (d) { f.line(base, [x + d - 5, bottom + 10, x + d + 5, bottom - 10]); }); var t = figText(fonts, String(c[1] - c[0]) + ' more', 19, 220, seed); f.text(base, t, x, bottom + 26, COLORS.red); if (spec.unit) unitY = bottom + 60; f.taken.push([x - bw(t.bbox) / 2, bottom + 12, x + bw(t.bbox) / 2, bottom + 40]); });
    var step = niceStep((kept(hi) || 1), 8), ticks = {}, tick = function (v) { if (ticks[v] || cuts.some(function (c) { return v > c[0] && v < c[1]; })) return; var t = figText(fonts, numText(v), 20, 90, seed), w = bw(t.bbox), b = [X(v) - w / 2 - 5, bottom + 12, X(v) + w / 2 + 5, bottom + 40]; if (f.taken.some(function (o) { return overlapArea(b, o) > 0; })) return; ticks[v] = 1; f.taken.push(b); f.line(base, [X(v), bottom - 5, X(v), bottom + 5]); f.text(base, t, X(v), bottom + 26); };
    if (cuts.length) all.forEach(tick); else for (var v = Math.ceil(lo / step - 1e-9) * step, n = 0; v <= hi + step * 1e-6 && n < 24; v += step, n++) tick(Number(v.toFixed(6)));
    if (spec.unit) { var ut = figText(fonts, String(spec.unit).slice(0, 24), 22, 200, seed); f.text(base, ut, (left + end) / 2, unitY); }
    lanes.forEach(function (l, i) {
      var ln = norm(l && l.name || 'lane ' + (i + 1)), key = 'lane ' + (i + 1); f.parts[key] = [left, i * LH + 4, end, (i + 1) * LH]; f.alias[ln] = key; f.inside[key] = []; f.around[key] = ['time']; if (l && l.name) f.names.push(String(l.name));
      (l && Array.isArray(l.bars) ? l.bars : []).slice(0, 24).forEach(function (b, j) {
        if (!b) return; var x0 = X(num(b.from, 0)), x1 = Math.max(x0 + 7, X(num(b.to, num(b.from, 0) + 1))), box = [x0, i * LH + 11, x1, (i + 1) * LH - 5], id = norm(b.id || b.label || ln + ' ' + (j + 1)), col = color(b.color || ['blue', 'green', 'orange', 'purple'][i % 4]);
        while (f.parts[id]) id = id + "'";
        var g = f.group(id); f.shape(g, box, 'box', col); f.name(id, box); f.inside[key].push(id); f.around[id] = ['time'];
        if (b.wait) shadeStrokes(box, col).forEach(function (s) { g.strokes.push(s); });
        if (b.label) {
          var t = figText(fonts, b.label, 23, 400, seed + j), sc = Math.min(1, (x1 - x0 - 8) / bw(t.bbox));
          if (sc >= 0.68) f.text(g, sc < 1 ? figText(fonts, b.label, 23 * sc, 400, seed + j) : t, (x0 + x1) / 2, (box[1] + box[3]) / 2);
          else { var next = Math.min.apply(null, l.bars.map(function (o) { return o && num(o.from, 0) >= num(b.to, 0) && o !== b ? X(num(o.from, 0)) : Infinity; })), w = bw(t.bbox); if (x1 + 6 + w < next) f.text(g, t, x1 + 6, (box[1] + box[3]) / 2, col, 'l'); }
        }
      });
    });
    return f.settle(maxW, maxH, 1.2);
  }
  var FIGURES = { timeline: layoutTimeline, blocks: layoutBlocks, grid: layoutGrid, graph: layoutGraph };
  function figSummary(kind, f, spec) {
    var t = spec.title || spec.label || '';
    return kind === 'grid' ? 'grid ' + f.R + ' by ' + f.N + (t ? ', ' + t : '') : (kind === 'blocks' ? 'block diagram' : kind === 'timeline' ? 'timeline' : 'graph') + ' of: ' + f.names.slice(0, 14).join(', ');
  }
  function shadeStrokes(b, col) {
    var out = [], x0 = b[0] + 3, y0 = b[1] + 3, x1 = b[2] - 3, y1 = b[3] - 3, step = Math.max(14, Math.min(26, (bw(b) + bh(b)) / 14));
    for (var k = x0 + y0 + step; k < x1 + y1; k += step) { var sx = Math.max(x0, k - y1), ex = Math.min(x1, k - y0); if (ex - sx > 3) out.push({ pts: [sx, k - sx, ex, k - ex], color: col, thin: 0.62, faint: true }); }
    return out;
  }

  // ── compiling a script: where everything goes, and in what order ──────────
  // No DOM here, so lint() can run it anywhere. Shapes are described, not
  // drawn: rough.js turns them into strokes at play time.
  function compile(script, fonts) {
    // Seeded by the board, not by the whole script: a follow-up appended to it
    // must lay out what is already drawn exactly as it was drawn.
    var problems = [], warnings = [], els = {}, placed = [], beats = [], cursor = null, auto = 0;
    var regionFill = {}, regionLast = {}, arrowLabels = [], everything = [], issues = [], seq = 0, curBi = 0, curOi = -1;
    // A problem, as a sentence for a person (or the model) and as a record a
    // program can act on: which beat and op it is about, and what kind it is.
    function issue(kind, msg, bi, oi, id) {
      problems.push(msg);
      issues.push({ kind: kind, beat: bi === undefined ? curBi : bi, op: oi === undefined ? curOi : oi, id: id || null, msg: msg });
    }
    // Everything on the board is wiped: what was there stops being there now.
    function finished(e) {        // a figure leaves the board, or the script ends, with pieces never drawn
      if (e.fig && e.fig.left().length) issue('undrawn', 'the ' + e.kind + ' “' + e.id + '” was never finished: “' + e.fig.left()[0].key + '” was not drawn', e.last, -1, e.id);
    }
    function wipe() {
      placed.forEach(finished);
      placed.forEach(function (e) { e.erased = true; e.died = seq; });
      arrowLabels.forEach(function (l) { if (l.died === Infinity) l.died = seq; });
      placed = []; cursor = null; regionFill = {}; regionLast = {};
    }
    function region(name) { return REGIONS[name] || null; }
    function place(w, h, at, id) {
      var x, y;
      var m = /^(below|above|right-of|left-of):(.+)$/.exec(at || '');
      if (m) {
        var t = els[m[2].trim()];
        if (!t || t.erased) { issue('place', '“' + id + '” is placed ' + m[1] + ' “' + m[2] + '”, which is not on the board', curBi, curOi, id); }
        else {
          if (m[1] === 'below') { x = t.box[0]; y = t.box[3] + GAP; }
          if (m[1] === 'above') { x = t.box[0]; y = t.box[1] - GAP - h; }
          // Beside something tall, notes start at its top and go down: a column in the order it is said.
          // From its middle, the later ones would run out of board and be written above the earlier.
          var th = t.box[3] - t.box[1], yb = th > 3 * h && th > 240 ? t.box[1] + 10 : (t.box[1] + t.box[3]) / 2 - h / 2;
          if (m[1] === 'right-of') { x = t.box[2] + GAP * 1.4; y = yb; }
          if (m[1] === 'left-of') { x = t.box[0] - GAP * 1.4 - w; y = yb; }
          // No room beside it: a person writes it underneath instead.
          if ((m[1] === 'right-of' && x + w > W - 20) || (m[1] === 'left-of' && x < 20)) { x = t.box[0]; y = t.box[3] + GAP; }
          if (m[1] === 'above' && y < HEADER) { x = t.box[0]; y = t.box[3] + GAP; }
          // Something tall beside something short at the top would rise into
          // the strip that holds the question.
          if (y < HEADER) y = HEADER;
        }
      } else if (at && region(at)) {
        var r = region(at), fill = regionFill[at] || r[1];
        x = r[0]; y = fill;
        // Something lower down does not use up the place: if there is room above it, below what was put here before, it goes there.
        for (var ry = regionLast[at] || r[1]; ry < fill && ry + h <= Math.min(r[3] + h / 2, H - MARGIN); ry += 12) {
          var rb = [x - 14, ry - 10, x + w + 14, ry + h + 14];
          if (x + w <= W - 12 && !placed.some(function (e) { return !e.erased && overlapArea(rb, e.box) > 0; })) { y = ry; break; }
        }
        regionFill[at] = Math.max(fill, y + h + GAP); regionLast[at] = y + h + GAP;
      } else if (at) {
        warnings.push('“' + at + '” is not a place on the board; written below the last thing instead');
      }
      if (x === undefined) {
        if (cursor) { x = cursor[0]; y = cursor[1] + GAP; }
        else { x = MARGIN; y = HEADER; }
      }
      // A person never writes over what is already on the board: anything in
      // the way, and the writing goes below it. Out of room at the bottom on
      // the left, it carries on at the top of the right half.
      var xy = clearOf(x, y, w, h);
      if (xy[1] + h > H - MARGIN && x < W / 2 && w < W / 2 - MARGIN) {
        var right = clearOf(W / 2 + 30, HEADER, w, h);
        if (right[1] + h <= H - MARGIN) xy = right;
      }
      // Still off the board: a person looks for a gap. The free place nearest
      // to where it was meant to go, on a grid, in a fixed order — the same
      // answer in Node and in every browser. None: the lint says so.
      if (xy[0] < MARGIN - 30 || xy[1] + h > H - 12 || xy[0] + w > W - 12) {
        var best = null, bd = Infinity;
        for (var gy = HEADER; gy + h <= H - MARGIN + 20; gy += 24) for (var gx = MARGIN; gx + w <= W - MARGIN + 20; gx += 30) {
          var cand = [gx - 14, gy - 14, gx + w + 14, gy + h + 14], clash = false;
          for (var n = 0; n < placed.length && !clash; n++) clash = overlapArea(cand, placed[n].box) > 0;
          if (clash) continue;
          var dd = (gx - x) * (gx - x) + (gy - y) * (gy - y) * (gy < y ? 6 : 2.5);      // further down the board reads worse than further along
          if (dd < bd) { bd = dd; best = [gx, gy]; }
        }
        if (best) xy = best;
      }
      return xy;
    }
    function clearOf(x, y, w, h) {
      for (var tries = 0; tries < 16; tries++) {
        var b = [x, y, x + w, y + h], hit = null;
        placed.forEach(function (e) {
          if (!e.erased && overlapArea(b, [e.box[0] - 16, e.box[1] - 6, e.box[2] + 16, e.box[3] + 6]) > 0 && (!hit || e.box[3] > hit.box[3])) hit = e;
        });
        if (!hit) break;
        // It only pokes in from the left (a wide graph): write just right of it, level with where this was going,
        // not under the whole of it, where the notes would lose their order.
        var beside = hit.box[2] + GAP;
        if (hit.box[0] < x && beside - x < 330 && beside + w <= W - 20 && hit.box[3] - y > 120) { x = beside; continue; }
        y = hit.box[3] + GAP;
      }
      return [x, y];
    }
    function add(el) {
      el.born = seq; el.died = Infinity; el.bi = curBi; el.oi = curOi;
      els[el.id] = el; placed.push(el); everything.push(el);
      cursor = [el.box[0], el.box[3]];
      Object.keys(REGIONS).forEach(function (k) {     // a region below the cursor starts below it
        var r = REGIONS[k];
        if (el.box[0] < r[2] && el.box[2] > r[0] && el.box[3] + GAP > (regionFill[k] || r[1]) && el.box[1] < r[3])
          regionFill[k] = Math.max(regionFill[k] || r[1], el.box[3] + GAP);
      });
    }
    function nextId(kind) { auto++; return '_' + kind + auto; }

    (script && script.beats || []).forEach(function (beat, bi) {
      var ink = [];
      var say = String(beat.say || '').trim();
      curBi = bi; curOi = -1; seq++;
      if (!say) issue('say-empty', 'beat ' + (bi + 1) + ' has nothing to say');
      if (/[\\$^_{}]/.test(say)) issue('say-markup', 'beat ' + (bi + 1) + ' says markup — “say” is spoken: plain words, no TeX');
      if (beat.board === 'new' && bi > 0) {
        ink.push({ type: 'clear' });
        wipe();
      }
      (beat.draw || []).forEach(function (op, oi) {
        // How a thing is written depends on what it is, never on where in the
        // script it comes: the same words are the same strokes whatever was
        // said before them, so a board checked on its own, or with an opening
        // line put before it, is the board that is drawn.
        var seed = hash([op.write, op.formula, op.flow, op.box, op.circle, op.underline, op.point, op.part, op.size,
                         op.label, op.arrow && op.arrow.from, op.arrow && op.arrow.to,
                         op.plot !== undefined || op.plot_add !== undefined || op.blocks || op.grid || op.graph || op.timeline || op.fill || op.shade || op.trace || op.more ? JSON.stringify(op) : ''].join('|'));
        var id = op.id ? String(op.id) : null, col = color(op.color), inkFrom = ink.length;
        curOi = oi; seq++;
        if (op.write !== undefined) {
          var text = String(op.write), size = SIZES[op.size] || SIZES.m;
          if (text.length > MAX_WRITE) issue('write-long', '“' + text.slice(0, 40) + '…” is too long to write (' + text.length + ' characters, at most ' + MAX_WRITE + ') — write the key words, say the rest');
          id = id || nextId('write');
          var r0 = op.at && REGIONS[op.at];
          var maxW = r0 ? r0[2] - r0[0] : W - 2 * MARGIN;
          var t = layoutText(fonts, text, size, maxW, seed);
          var mem = [Object.assign({}, regionFill), Object.assign({}, regionLast), issues.length, problems.length, warnings.length];
          var again = function (q) { regionFill = Object.assign({}, mem[0]); regionLast = Object.assign({}, mem[1]); issues.length = mem[2]; problems.length = mem[3]; warnings.length = mem[4]; return place(bw(q.bbox), bh(q.bbox), op.at, id); };
          var room = function (at, q) { var b = [at[0], at[1], at[0] + bw(q.bbox), at[1] + bh(q.bbox)]; return b[2] <= W - 20 && b[3] <= H - 14 && !placed.some(function (e) { return overlapArea(b, e.box) > 0; }); };
          var xy = again(t);
          // Too long for the room there is: a person goes on on the next line, before writing past the edge or wiping the board.
          if (!room(xy, t)) {
            var found = [W - MARGIN - xy[0], 640, 480, 360].some(function (mw) {
              if (mw < 240 || mw >= bw(t.bbox)) return false;
              var t2 = layoutText(fonts, text, size, mw, seed, 0), at2 = again(t2);
              if (!room(at2, t2)) return false;
              t = t2; xy = at2; return true;
            });
            if (!found) xy = again(t);
          }
          var el = { id: id, kind: 'write', text: text, x: xy[0] - t.bbox[0], y: xy[1] - t.bbox[1], strokes: t.strokes, color: col };
          el.box = [xy[0], xy[1], xy[0] + bw(t.bbox), xy[1] + bh(t.bbox)];
          add(el); ink.push({ type: 'el', el: el });
        } else if (op.formula !== undefined) {
          var tex = String(op.formula), fsz = FORMULA_SIZES[op.size] || FORMULA_SIZES.m;
          id = id || nextId('formula');
          var f = layoutFormula(fonts, tex, fsz, seed);
          if (f.unsupported.length) issue('tex', 'in the formula “' + tex.slice(0, 50) + '”, the board cannot write ' +
                                                   f.unsupported.slice(0, 4).join(' ') + ' — use another way to write it');
          var fmem = [Object.assign({}, regionFill), Object.assign({}, regionLast), issues.length, problems.length, warnings.length];
          var ftry = function (q) { regionFill = Object.assign({}, fmem[0]); regionLast = Object.assign({}, fmem[1]); issues.length = fmem[2]; problems.length = fmem[3]; warnings.length = fmem[4]; return place(bw(q.bbox), bh(q.bbox), op.at, id); };
          var froom = function (at, q) { var b = [at[0], at[1], at[0] + bw(q.bbox), at[1] + bh(q.bbox)]; return at[0] >= 10 && b[2] <= W - 12 && b[3] <= H - 12 && !placed.some(function (e) { return !e.erased && overlapArea(b, e.box) > 0; }); };
          var fxy = ftry(f);
          // No room at this size: a person writes it a little smaller, before wiping the board for it. Never too small to read.
          if (!froom(fxy, f)) {
            var ffound = [0.9, 0.8].some(function (k) {
              var z = fsz * k;
              var f2 = layoutFormula(fonts, tex, z, seed), at2 = ftry(f2);
              if (!froom(at2, f2)) return false;
              f = f2; fxy = at2; return true;
            });
            if (!ffound) fxy = ftry(f);
          }
          var fel = { id: id, kind: 'formula', tex: tex, x: fxy[0] - f.bbox[0], y: fxy[1] - f.bbox[1], strokes: f.strokes, spans: f.spans, color: col };
          fel.box = [fxy[0], fxy[1], fxy[0] + bw(f.bbox), fxy[1] + bh(f.bbox)];
          add(fel); ink.push({ type: 'el', el: fel });
        } else if (op.flow !== undefined) {
          id = id || nextId('flow');
          var rr = op.at && REGIONS[op.at];
          // As tall as the room below where it starts — the whole board when it is clean.
          var top = rr ? (regionFill[op.at] || rr[1]) : (/^(below|above|right-of|left-of):/.test(op.at || '') ? null : (cursor ? cursor[1] + GAP : HEADER));
          var fl = layoutFlow(fonts, String(op.flow), rr ? rr[2] - rr[0] : W - 2 * MARGIN,
                              top === null ? 400 : Math.max(250, H - MARGIN - top), seed);
          if (!fl.graph.order.length) issue('flow-empty', 'the flow “' + String(op.flow).slice(0, 40) + '” has no nodes');
          var gxy = place(fl.w, fl.h, op.at, id);
          var gel = { id: id, kind: 'flow', text: String(op.flow), flow: fl, x: gxy[0], y: gxy[1], color: col, strokes: [] };
          gel.box = [gxy[0], gxy[1], gxy[0] + fl.w, gxy[1] + fl.h];
          add(gel); ink.push({ type: 'el', el: gel });
        } else if (op.blocks !== undefined || op.grid !== undefined || op.graph !== undefined || op.timeline !== undefined) {
          var fk = op.timeline !== undefined ? 'timeline' : op.blocks !== undefined ? 'blocks' : op.grid !== undefined ? 'grid' : 'graph', fs = op[fk] && typeof op[fk] === 'object' ? (Array.isArray(op[fk]) ? (fk === 'grid' ? { rows: op[fk] } : { row: op[fk] }) : op[fk]) : {};
          id = id || nextId(fk);
          var fr = op.at && REGIONS[op.at], beside = /^(right-of|left-of):(.+)$/.exec(op.at || ''), bt = beside && els[beside[2].trim()], share = op.size === 's' ? 0.5 : op.size === 'm' ? 0.75 : 1;
          // Underneath something: as wide as the board is from there, and as tall as what is left below it.
          var under = /^below:(.+)$/.exec(op.at || ''), ut = under && els[under[1].trim()], wide = ut && !ut.erased ? W - MARGIN - ut.box[0] : 0;
          var ftop = fr ? Math.max(fr[1], regionFill[op.at] || 0) : beside ? null : wide ? ut.box[3] + GAP : (cursor ? cursor[1] + GAP : HEADER);
          var roomW = fr ? fr[2] - fr[0] : bt ? Math.max(300, beside[1] === 'right-of' ? W - MARGIN - bt.box[2] - GAP * 1.4 : bt.box[0] - GAP * 1.4 - MARGIN) : wide > 360 ? wide : W - 2 * MARGIN;
          var fig = FIGURES[fk](fonts, fs, roomW * share, ftop === null ? H - MARGIN - HEADER : Math.max(220, H - MARGIN - ftop), seed);
          // “m” and “s” are for a figure that would otherwise be large. One that has to be shrunk to fit its share takes more of the room.
          // Only where the larger one has a place: that is tried, and undone.
          if (fig.scale < 0.9 && share < 1) {
            var larger = FIGURES[fk](fonts, fs, roomW * Math.min(1, share * 0.9 / fig.scale), ftop === null ? H - MARGIN - HEADER : Math.max(220, H - MARGIN - ftop), seed);
            var kept = [Object.assign({}, regionFill), Object.assign({}, regionLast), issues.length, problems.length, warnings.length], at0 = place(larger.w, larger.h, op.at, id);
            regionFill = kept[0]; regionLast = kept[1]; issues.length = kept[2]; problems.length = kept[3]; warnings.length = kept[4];
            var lb = [at0[0], at0[1], at0[0] + larger.w, at0[1] + larger.h];
            if (lb[0] >= 10 && lb[2] <= W - 12 && lb[3] <= H - 12 && !placed.some(function (e) { return overlapArea(pad(lb, -4), pad(e.box, -4)) > 0; })) fig = larger;
          }
          if (!fig.groups.some(function (g) { return g.strokes.length; })) { issue('flow-empty', 'the ' + fk + ' “' + id + '” has nothing in it'); return; }
          if (fig.badLink) issue('link', 'the ' + fk + ' “' + id + '” has an arrow to or from “' + fig.badLink + '”, which is not one of its parts: ' + fig.names.slice(0, 24).join(', '));
          if (fig.unsupported.length) issue('tex', 'in the ' + fk + ' “' + id + '”, the board cannot write ' + fig.unsupported.slice(0, 4).join(' '));
          var figxy = place(fig.w, fig.h, op.at, id), figEl = { id: id, kind: fk, fig: fig, x: figxy[0], y: figxy[1], color: col, strokes: [], text: figSummary(fk, fig, fs) };
          figEl.box = [figxy[0], figxy[1], figxy[0] + fig.w, figxy[1] + fig.h];
          var firsts = Array.isArray(op.first) ? op.first : Array.isArray(fs.first) ? fs.first : null, now = fig.take(firsts);
          if (fig.missing) { issue('first', partMissing(figEl, fig.missing, id)); fig.missing = null; }
          add(figEl); ink.push({ type: 'el', el: figEl, groups: now }); figEl.last = bi;
        } else if (op.more !== undefined || op.fill !== undefined || op.shade !== undefined || op.trace !== undefined) {
          var act = op.more !== undefined ? 'more' : op.fill !== undefined ? 'fill' : op.shade !== undefined ? 'shade' : 'trace', ft = els[String(op[act])];
          if (!ft || ft.erased) { issue('ref', act + ' “' + op[act] + '”: no such thing on the board'); return; }
          if (!ft.fig && act !== 'shade') { issue('ref', act + ' “' + op[act] + '”: only blocks, a grid or a graph can be drawn on like that'); return; }
          var plist = Array.isArray(op.parts) ? op.parts.map(String) : op.part !== undefined ? [String(op.part)] : null, made = [];
          if (act === 'more') { made = ft.fig.take(plist); if (ft.fig.missing) { issue('part', partMissing(ft, ft.fig.missing, ft.id)); ft.fig.missing = null; } }
          else if (act === 'fill') {
            (Array.isArray(op.cells) ? op.cells : []).slice(0, 60).forEach(function (q) {
              var o = Array.isArray(q) ? { r: q[0], c: q[1], text: q[2], color: q[3] } : q || {}, g = ft.kind === 'grid' && fillCell(ft.fig, num(o.r, 0), num(o.c, 0), words(o.text === undefined ? '' : o.text), color(o.color || op.color || 'blue'), seed + made.length);
              if (!g) issue('part', 'fill “' + ft.id + '”: there is no cell ' + o.r + ', ' + o.c + (ft.kind === 'grid' ? ' (it has ' + ft.fig.R + ' rows and ' + ft.fig.N + ' columns, counted from 1)' : '')); else made.push(g);
            });
          } else (plist || [null]).forEach(function (p) {
            var pb = p === null ? ft.box : partBox(ft, p);
            if (!pb) { issue('part', partMissing(ft, p, ft.id)); return; }
            var c = color(op.color || (act === 'shade' ? 'green' : 'red'));
            if (act === 'shade') { made.push({ strokes: shadeStrokes([pb[0] - ft.x, pb[1] - ft.y, pb[2] - ft.x, pb[3] - ft.y], c) }); return; }
            var pk = ft.fig.find(p); (ft.fig.byKey[pk] || []).forEach(function (g) { if (g.drawn) made.push({ strokes: g.strokes.map(function (s) { return { pts: s.pts, color: c, bold: !s.thin, thin: s.thin }; }) }); });
          });
          ft.last = bi;
          if (made.length) ink.push({ type: 'figadd', target: ft.id, groups: made, x: ft.x, y: ft.y });
        } else if (op.plot !== undefined) {
          id = id || nextId('plot');
          var pl = layoutPlot(fonts, (op.plot && typeof op.plot === 'object') ? op.plot : {}, op.size, seed);
          pl.warnings.splice(0).forEach(function (wn) { warnings.push(wn); });
          var pxy = place(pl.w, pl.h, op.at, id);
          var pel = { id: id, kind: 'plot', text: plotSummary(pl), plot: pl, x: pxy[0], y: pxy[1], color: col, strokes: [], pstrokes: pl.strokes.splice(0) };
          pel.box = [pxy[0], pxy[1], pxy[0] + pl.w, pxy[1] + pl.h];
          add(pel); ink.push({ type: 'el', el: pel });
        } else if (op.plot_add !== undefined) {
          var pt = els[String(op.plot_add)];
          if (!pt || pt.erased || pt.kind !== 'plot') { issue('ref', 'plot_add “' + op.plot_add + '”: no such graph on the board'); return; }
          plotItems(pt.plot, op);
          pt.plot.warnings.splice(0).forEach(function (wn) { warnings.push(wn); });
          pt.text = plotSummary(pt.plot);
          ink.push({ type: 'plotadd', target: pt.id, pstrokes: pt.plot.strokes.splice(0), x: pt.x, y: pt.y });
        } else if (op.box !== undefined || op.circle !== undefined || op.underline !== undefined || op.point !== undefined) {
          var kind = op.box !== undefined ? 'box' : op.circle !== undefined ? 'circle' : op.underline !== undefined ? 'underline' : 'point';
          var target = els[String(op[kind])];
          if (!target || target.erased) { issue('ref', kind + ' “' + op[kind] + '”: no such thing on the board'); return; }
          // several parts: a mark round each, never one round everything between them
          (Array.isArray(op.parts) && op.parts.length ? op.parts.slice(0, 12) : [op.part]).forEach(function (part, k) {
            var b = part ? partBox(target, String(part)) : target.box;
            if (part && !b) { issue('part', partMissing(target, String(part), String(op[kind]))); return; }
            ink.push({ type: kind, box: b, color: color(op.color || 'red'), seed: seed + k, target: target.id, tight: !!(part && target.kind === 'grid') });
          });
        } else if (op.arrow !== undefined) {
          var a = op.arrow || {}, from = els[String(a.from)], to = els[String(a.to)];
          if (from && to && !from.erased && !to.erased) {
            var ends = [[from, a.from_part], [to, a.to_part]].map(function (q) { if (!q[1]) return q[0]; var pb = partBox(q[0], String(q[1])); if (!pb) { issue('part', partMissing(q[0], String(q[1]), q[0].id)); return q[0]; } return { box: pb, id: q[0].id, whole: q[0] }; });
            from = ends[0]; to = ends[1];
          }
          if (!from || !to || from.erased || to.erased) { issue('ref', 'arrow from “' + a.from + '” to “' + a.to + '”: ' + (!from || from.erased ? a.from : a.to) + ' is not on the board'); return; }
          var inside = from.whole && from.whole === to.whole;
          var lbl = op.label && !(inside && from.whole.kind === 'grid') ? layoutText(fonts, String(op.label), SIZES.s, 400, seed) : null;
          // over the top unless something is already there; then underneath
          var geom = inside ? (from.whole.kind === 'grid' && alongRow(from, to, placed)) || partArrow(from.box, to.box, lbl) : arrowGeom(from.box, to.box, lbl, false);
          var crowded = function (gm) {
            var zone = gm.label ? union(gm.label, [Math.min(gm.s[0], gm.e[0]), Math.min(gm.c[1], gm.s[1]), Math.max(gm.s[0], gm.e[0]), Math.max(gm.c[1], gm.s[1])])
                                : [Math.min(gm.s[0], gm.e[0]), Math.min(gm.c[1], gm.s[1]), Math.max(gm.s[0], gm.e[0]), Math.max(gm.c[1], gm.s[1])];
            return placed.some(function (e) { return e !== from && e !== to && e !== from.whole && e !== to.whole && overlapArea(pad(zone, -4), e.box) > 0; }) || zone[1] < HEADER;
          };
          if (!inside) {               // of the ways a hand might draw it, the one that crosses least of what is written
            var cuts = function (gm) {
              var n = 0; placed.forEach(function (e) {
                if (e === from || e === to || e === from.whole || e === to.whole) return; var z = pad(e.box, 2), hit = 0;
                for (var t = 0.04; t < 1; t += 0.04) { var q = onArrow(gm, t); if (q[0] > z[0] && q[0] < z[2] && q[1] > z[1] && q[1] < z[3]) hit++; } n += hit; });
              // an arrow over the top of a table's own names or neighbours crosses them too
              [from, to].forEach(function (o) { if (!o.whole) return; var z = o.whole.box, own = o.box; for (var t = 0.04; t < 1; t += 0.04) { var q = onArrow(gm, t); if (q[0] > z[0] && q[0] < z[2] && q[1] > z[1] && q[1] < z[3] && !(q[0] > own[0] && q[0] < own[2] && q[1] > own[1] && q[1] < own[3])) n++; } });
              if (gm.length < (from.whole && to.whole ? 14 : 50)) n += 100;
              if (gm.label && placed.some(function (e) { return overlapArea(pad(gm.label, -3), e.box) > 0; })) n += 4;
              return n + (crowded(gm) ? 0.5 : 0);
            };
            var ways = [geom, arrowGeom(from.box, to.box, lbl, true), nearArrow(from.box, to.box, lbl)], best = Infinity;
            if (from.whole || to.whole) ways.unshift(ways.pop());
            ways.forEach(function (gm) { if (!gm || gm.s[1] < HEADER || gm.c[1] < HEADER - 8) return; var c = cuts(gm); if (c < best) { best = c; geom = gm; } });
          }
          // The label still on ink: try it further along the arrow, either side,
          // as a person writes a label wherever the board has a gap.
          if (!inside && geom.label && placed.some(function (e) { return overlapArea(pad(geom.label, -3), e.box) > 0; })) {
            var lw = bw(geom.label), lh = bh(geom.label), found = null;
            [0.5, 0.3, 0.7, 0.15, 0.85].some(function (t) {
              var q = t < 0.5 ? [geom.s[0] + (geom.c[0] - geom.s[0]) * t * 2, geom.s[1] + (geom.c[1] - geom.s[1]) * t * 2]
                              : [geom.c[0] + (geom.e[0] - geom.c[0]) * (t - 0.5) * 2, geom.c[1] + (geom.e[1] - geom.c[1]) * (t - 0.5) * 2];
              var dx = geom.e[0] - geom.s[0], dy = geom.e[1] - geom.s[1], L = Math.hypot(dx, dy) || 1;
              return [1, -1].some(function (sd) {
                var off = Math.abs(dy / L) * lw / 2 + Math.abs(dx / L) * lh / 2 + 12, cx = q[0] - sd * dy / L * off, cy = q[1] + sd * dx / L * off;
                var cand = [cx - lw / 2, cy - lh / 2, cx + lw / 2, cy + lh / 2];
                var free = cand[0] > 10 && cand[2] < W - 10 && cand[1] > HEADER && cand[3] < H - 10 &&
                           !placed.some(function (e) { return overlapArea(pad(cand, -3), e.box) > 0; });
                if (free) found = cand;
                return free;
              });
            });
            // Still nothing: slide it along its row, clear of the writing, to the nearest gap.
            if (!found) {
              var row = geom.label;
              [1, -1].some(function (dir) {
                var x0 = row[0];
                for (var step = 0; step < 40 && !found; step++) {
                  var cand = [x0, row[1], x0 + lw, row[3]];
                  if (cand[0] < 10 || cand[2] > W - 10) break;
                  var hit = placed.filter(function (e) { return overlapArea(pad(cand, -3), e.box) > 0; });
                  if (!hit.length) { found = cand; break; }
                  x0 = dir > 0 ? Math.max.apply(null, hit.map(function (e) { return e.box[2]; })) + 14
                               : Math.min.apply(null, hit.map(function (e) { return e.box[0]; })) - 14 - lw;
                }
                return !!found;
              });
            }
            if (found) geom.label = found;
          }
          if (geom.length < (inside || (from.whole && to.whole) ? 14 : 50)) issue('arrow-short', 'the arrow from “' + a.from + '” to “' + a.to + '” is too short to see — put them further apart');
          ink.push({ type: 'arrow', from: from.box, to: to.box, label: lbl, geom: geom, color: color(op.color || 'black'), seed: seed, ends: [from.id, to.id] });
          if (geom.label) arrowLabels.push({ own: inside ? from.id : null, box: geom.label, text: String(op.label), bi: bi, oi: oi, born: seq, died: Infinity });
        } else if (op.erase !== undefined) {
          var what = String(op.erase);
          if (what === 'all') { ink.push({ type: 'clear' }); wipe(); }
          else if (!els[what] || els[what].erased) issue('ref', 'erase “' + what + '”: no such thing on the board');
          else { els[what].erased = true; els[what].died = seq; placed = placed.filter(function (e) { return e.id !== what; }); ink.push({ type: 'erase', id: what }); }
        } else {
          warnings.push('beat ' + (bi + 1) + ': “' + Object.keys(op).join(', ') + '” is not something the board can draw');
        }
        for (var k = inkFrom; k < ink.length; k++) ink[k].oi = oi;
      });
      beats.push({ say: say, ink: ink });
    });
    if (!script.open) placed.forEach(finished);         // `open`: a script still being written, a beat at a time
    // What the board looked like at every moment: off the edge, on top of each
    // other. Two things are compared only if they were on the board together —
    // a page that was wiped is not under the page written after it.
    var name = function (e) { return (e.text || e.tex || e.id).slice(0, 30); };
    everything.forEach(function (e) {
      var b = e.box;
      if (b[0] < 10 || b[1] < HEADER - 1 || b[2] > W - 10 || b[3] > H - 10)
        issue('off', '“' + (e.text || e.tex || e.id).slice(0, 40) + '” runs off the board — put it somewhere with room, or start a new board', e.bi, e.oi, e.id);
    });
    for (var i = 0; i < everything.length; i++) for (var j = i + 1; j < everything.length; j++) {
      var A = everything[i], B = everything[j];           // A was written first
      if (A.died <= B.born) continue;
      var ov = overlapArea(pad(A.box, -4), pad(B.box, -4));
      if (ov > 0.12 * Math.min(bw(A.box) * bh(A.box), bw(B.box) * bh(B.box)))
        issue('overlap', '“' + name(A) + '” and “' + name(B) + '” are written on top of each other', B.bi, B.oi, B.id);
    }
    arrowLabels.forEach(function (lab) {
      var b = lab.box;
      if (b[0] < 10 || b[1] < HEADER - 1 || b[2] > W - 10 || b[3] > H - 10)
        issue('label', 'the arrow label “' + lab.text + '” runs off the board', lab.bi, lab.oi);
      everything.forEach(function (e) {
        if (e.id !== lab.own && e.born < lab.died && e.died > lab.born && overlapArea(pad(b, -3), pad(e.box, -3)) > 0.15 * bw(b) * bh(b))
          issue('label', 'the arrow label “' + lab.text + '” is written over “' + name(e) + '”', lab.bi, lab.oi);
      });
    });
    if ((script && script.beats || []).length > 14) warnings.push('a long board (' + script.beats.length + ' beats) — a tutor would stop sooner');
    return { beats: beats, elements: els, problems: problems, warnings: warnings, issues: issues };
  }

  // ── turning described ink into strokes (rough.js) ─────────────────────────
  function roughPaths(gen, drawable) {
    return gen.toPaths(drawable).map(function (p) { return p.d; });
  }
  function shapeStrokes(item, gen) {
    var o = { roughness: 0.9, bowing: 0.9, strokeWidth: 3, seed: (item.seed % 2147483647) + 1, disableMultiStroke: true };
    var b = item.box || [0, 0, 0, 0], cx = (b[0] + b[2]) / 2, cy = (b[1] + b[3]) / 2;
    // A mark is drawn round its thing with some air — but never past the edge
    // of the board or up into the header: there it is drawn tighter.
    var keep = function (r) { return [Math.max(r[0], 8), Math.max(r[1], HEADER - 6), Math.min(r[2], W - 8), Math.min(r[3], H - 8)]; };
    if (item.type === 'box') { var p = keep(pad(b, item.tight ? 1 : 12)); return roughPaths(gen, gen.rectangle(p[0], p[1], bw(p), bh(p), o)); }
    if (item.type === 'circle') {
      var ax = item.tight ? 3 : 17, ay = item.tight ? 2 : 13, c = keep([cx - bw(b) / 2 - ax, cy - bh(b) / 2 - ay, cx + bw(b) / 2 + ax, cy + bh(b) / 2 + ay]);
      return roughPaths(gen, gen.ellipse((c[0] + c[2]) / 2, (c[1] + c[3]) / 2, bw(c), bh(c), o));
    }
    if (item.type === 'underline') {
      var y = b[3] + 8;
      return roughPaths(gen, gen.curve([[b[0] - 6, y + 2], [cx, y + 5], [b[2] + 6, y]], o));
    }
    if (item.type === 'arrow') {
      var G = item.geom, s = G.s, e = G.e, c = G.c;
      var shaft = roughPaths(gen, gen.curve([s, c, e], o));
      var ang = Math.atan2(e[1] - c[1], e[0] - c[0]), hl = G.small ? 13 : 22;
      var head = roughPaths(gen, gen.linearPath([[e[0] - hl * Math.cos(ang - 0.45), e[1] - hl * Math.sin(ang - 0.45)], e,
                                                 [e[0] - hl * Math.cos(ang + 0.45), e[1] - hl * Math.sin(ang + 0.45)]], o));
      return shaft.concat(head);
    }
    return [];
  }
  // Side by side, an arrow arcs over the top, as a hand would draw it; otherwise
  // it leaves one thing toward the other with a slight bend. The label sits off
  // the curve's middle, on the outside of the bend.
  function arrowGeom(A, B, label, under) {
    var gapX = Math.max(B[0] - A[2], A[0] - B[2]), vo = Math.min(A[3], B[3]) - Math.max(A[1], B[1]), s, e, c;
    if (gapX < 160 && vo > 0 && !under) {
      s = [(A[0] + A[2]) / 2, A[1] - 10]; e = [(B[0] + B[2]) / 2, B[1] - 12];
      c = [(s[0] + e[0]) / 2, Math.min(s[1], e[1]) - 56];
    } else if (gapX < 160 && vo > 0) {
      s = [(A[0] + A[2]) / 2, A[3] + 10]; e = [(B[0] + B[2]) / 2, B[3] + 12];
      c = [(s[0] + e[0]) / 2, Math.max(s[1], e[1]) + 56];
    } else {
      var ac = [(A[0] + A[2]) / 2, (A[1] + A[3]) / 2], bc = [(B[0] + B[2]) / 2, (B[1] + B[3]) / 2];
      s = edgePoint(A, bc, 12); e = edgePoint(B, ac, 14);
      var mx = (s[0] + e[0]) / 2, my = (s[1] + e[1]) / 2, dx = e[0] - s[0], dy = e[1] - s[1], L = Math.hypot(dx, dy) || 1;
      var side = under ? -1 : 1;
      c = [mx - side * dy / L * 0.12 * L, my + side * dx / L * 0.12 * L];
    }
    var apex = c, lb = null;      // rough.js draws a curve THROUGH its middle point
    if (label) {
      var w = bw(label.bbox), h = bh(label.bbox), mid = [(s[0] + e[0]) / 2, (s[1] + e[1]) / 2];
      var ox = apex[0] - mid[0], oy = apex[1] - mid[1], ol = Math.hypot(ox, oy) || 1;
      var out = Math.abs(ox / ol) * w / 2 + Math.abs(oy / ol) * h / 2 + 12, cx = apex[0] + ox / ol * out, cy = apex[1] + oy / ol * out;
      if (ol < 2) cy = apex[1] - h / 2 - 10;
      lb = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2];
    }
    return { s: s, c: c, e: e, label: lb, length: Math.hypot(e[0] - s[0], e[1] - s[1]) };
  }
  function onArrow(g, t) {       // the curve goes through its middle point
    var k = [2 * g.c[0] - (g.s[0] + g.e[0]) / 2, 2 * g.c[1] - (g.s[1] + g.e[1]) / 2], u = 1 - t;
    return [u * u * g.s[0] + 2 * u * t * k[0] + t * t * g.e[0], u * u * g.s[1] + 2 * u * t * k[1] + t * t * g.e[1]];
  }
  // The short way: from the side of one that faces the other, straight across the gap. Null when they stand too close for it.
  function nearArrow(A, B, label) {
    var face = function (a0, a1, b0, b1) { var lo = Math.max(a0, b0), hi = Math.min(a1, b1); return lo <= hi ? [(lo + hi) / 2, (lo + hi) / 2] : a1 < b0 ? [a1, b0] : [a0, b1]; };
    var x = face(A[0], A[2], B[0], B[2]), y = face(A[1], A[3], B[1], B[3]), dx = x[1] - x[0], dy = y[1] - y[0], L = Math.hypot(dx, dy);
    if (L < 26) return null;
    var m = Math.min(12, (L - 14) / 2), s = [x[0] + dx / L * m, y[0] + dy / L * m], e = [x[1] - dx / L * m, y[1] - dy / L * m], c = [(s[0] + e[0]) / 2, (s[1] + e[1]) / 2], lb = null;
    if (label) { var w = bw(label.bbox), h = bh(label.bbox), o = Math.abs(dy / L) * w / 2 + Math.abs(dx / L) * h / 2 + 10, X = c[0] + (dy > 0 ? 1 : -1) * dy / L * o, Y = c[1] - Math.abs(dx / L) * o; lb = [X - w / 2, Y - h / 2, X + w / 2, Y + h / 2]; }
    return { s: s, c: c, e: e, label: lb, length: L - 2 * m, small: L < 90 };
  }
  // From one cell (or node) of a figure to another: from near the middle of one to near the middle of the other, clear of what
  // is written there, so a walk through a table can be drawn on the table.
  function partArrow(A, B, label) {
    var a = [(A[0] + A[2]) / 2, (A[1] + A[3]) / 2], b = [(B[0] + B[2]) / 2, (B[1] + B[3]) / 2], s = edgePoint(A, b, -Math.min(bw(A), bh(A)) * 0.2), e = edgePoint(B, a, -Math.min(bw(B), bh(B)) * 0.2);
    var dx = e[0] - s[0], dy = e[1] - s[1], L = Math.hypot(dx, dy) || 1, off = L > 160 ? 0.14 * L : 0, c = [(s[0] + e[0]) / 2 + dy / L * off, (s[1] + e[1]) / 2 - dx / L * off], lb = null;
    if (label) { var w = bw(label.bbox), h = bh(label.bbox), o = Math.abs(dy / L) * w / 2 + Math.abs(dx / L) * h / 2 + 8, x = c[0] + dy / L * o, y = c[1] - dx / L * o; lb = [x - w / 2, y - h / 2, x + w / 2, y + h / 2]; }
    return { s: s, c: c, e: e, label: lb, length: L, small: L < 120 };
  }
  // From a cell to one further along the same row, past the cells between: straight, it would strike them out. On the last row
  // it goes round underneath the table, on the first over it. Null: they are neighbours, or the row is inside the table.
  function alongRow(from, to, placed) {
    var A = from.box, B = to.box, T = from.whole.box;
    if (Math.abs(A[1] - B[1]) > 2 || Math.max(A[0], B[0]) - Math.min(A[2], B[2]) < 8) return null;
    var ax = (A[0] + A[2]) / 2, bx = (B[0] + B[2]) / 2, way = function (y, d) {
      var dip = Math.min(44, 18 + Math.abs(bx - ax) * 0.08);
      return { s: [ax, y + 4 * d], e: [bx, y + 6 * d], c: [(ax + bx) / 2, y + d * dip], label: null, length: Math.abs(bx - ax), small: true };
    };
    var clear = function (g) {
      var z = [Math.min(ax, bx), Math.min(g.s[1], g.c[1]), Math.max(ax, bx), Math.max(g.s[1], g.c[1])];
      return z[1] > HEADER && z[3] < H - 10 && !placed.some(function (e) { return e !== from.whole && overlapArea(pad(z, -3), e.box) > 0; });
    };
    var out = [];
    if (T[3] - A[3] < 6) out.push(way(A[3], 1));
    if (A[1] - T[1] < 6) out.push(way(A[1], -1));
    return out.filter(clear)[0] || (Math.abs(bx - ax) > 0 ? way(A[3] - 0.24 * bh(A), 0.35) : null);
  }
  function edgePoint(b, toward, margin) {        // where the line from b's centre toward a point leaves b
    var cx = (b[0] + b[2]) / 2, cy = (b[1] + b[3]) / 2, dx = toward[0] - cx, dy = toward[1] - cy;
    var hw = bw(b) / 2 + margin, hh = bh(b) / 2 + margin;
    var t = Math.min(Math.abs(dx) > 1e-6 ? hw / Math.abs(dx) : Infinity, Math.abs(dy) > 1e-6 ? hh / Math.abs(dy) : Infinity, 1);
    return [cx + dx * t, cy + dy * t];
  }
  function flowStrokes(el, gen, fonts) {
    var fl = el.flow, out = [], s = fl.scale, seed = hash(el.id);
    var o = { roughness: 0.9, bowing: 0.8, strokeWidth: 3, seed: (seed % 2147483647) + 1, disableMultiStroke: true };
    var abs = {};
    fl.graph.order.forEach(function (id) { abs[id] = flowNodeBox(el, id); });
    fl.graph.order.forEach(function (id, n) {                 // each node: its outline, then its words
      var b = abs[id], shape = fl.graph.nodes[id].shape, d;
      o.seed = ((seed + n * 31) % 2147483647) + 1;
      if (shape === 'circle') d = roughPaths(gen, gen.ellipse((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, bw(b), bh(b), o));
      else if (shape === 'diamond') { var cx = (b[0] + b[2]) / 2, cy = (b[1] + b[3]) / 2; d = roughPaths(gen, gen.polygon([[cx, b[1]], [b[2], cy], [cx, b[3]], [b[0], cy]], o)); }
      else d = roughPaths(gen, gen.rectangle(b[0], b[1], bw(b), bh(b), o));
      d.forEach(function (dd) { out.push({ d: dd, color: el.color }); });
      var t = fl.boxes[id].text, tx = (b[0] + b[2]) / 2 - bw(t.bbox) * s / 2 - t.bbox[0] * s, ty = (b[1] + b[3]) / 2 - bh(t.bbox) * s / 2 - t.bbox[1] * s;
      t.strokes.forEach(function (p) {
        var q = [];
        for (var i = 0; i < p.length; i += 2) q.push(tx + p[i] * s, ty + p[i + 1] * s);
        out.push({ pts: q, color: COLORS.black, thin: s });
      });
    });
    var at = function (pt) { return [el.x + pt[0] * s, el.y + pt[1] * s]; };
    fl.graph.edges.forEach(function (e, n) {                  // then the edges, in the order written
      var q = fl.geo[n];
      if (!q) return;
      var oo = { roughness: 0.8, bowing: 0.6, strokeWidth: e.kind === 'thick' ? 4.5 : 3, seed: ((seed + 977 + n * 17) % 2147483647) + 1,
                 disableMultiStroke: true, strokeLineDash: e.kind === 'dashed' ? [10, 9] : undefined };
      var st = at(q.st), c = at(q.c), en = at(q.en), dash = e.kind === 'dashed';
      roughPaths(gen, gen.curve([st, c, en], oo)).forEach(function (dd) { out.push({ d: dd, color: el.color, dash: dash }); });
      if (e.kind !== 'line') {
        var ang = Math.atan2(en[1] - c[1], en[0] - c[0]), hl = 16;
        roughPaths(gen, gen.linearPath([[en[0] - hl * Math.cos(ang - 0.45), en[1] - hl * Math.sin(ang - 0.45)], en,
                                        [en[0] - hl * Math.cos(ang + 0.45), en[1] - hl * Math.sin(ang + 0.45)]], oo))
          .forEach(function (dd) { out.push({ d: dd, color: el.color }); });
      }
      if (q.label) {
        var lt = q.label.text, o = at([q.label.box[0], q.label.box[1]]);
        lt.strokes.forEach(function (p) {
          var r = [];
          for (var i = 0; i < p.length; i += 2) r.push(o[0] + (p[i] - lt.bbox[0]) * s, o[1] + (p[i + 1] - lt.bbox[1]) * s);
          out.push({ pts: r, color: el.color, thin: s });
        });
      }
    });
    return out;
  }

  function figInk(groups, x, y) {
    var out = [];
    groups.forEach(function (g) { plotInk(g.strokes, x, y).forEach(function (s, i) { s.cell = g.cell; s.bold = g.strokes[i].bold; out.push(s); }); });
    return out;
  }
  function plotInk(pstrokes, x, y) {             // a graph's strokes, where the graph is on the board
    return pstrokes.map(function (q) {
      var r = [];
      for (var i = 0; i < q.pts.length; i += 2) r.push(q.pts[i] + x, q.pts[i + 1] + y);
      return { pts: r, color: q.color, thin: q.thin, dash: q.dash, faint: q.faint };
    });
  }

  // ── the player ────────────────────────────────────────────────────────────
  var SVGNS = 'http://www.w3.org/2000/svg';
  function mk(tag, attrs, parent) {
    var e = document.createElementNS(SVGNS, tag);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function ptsToD(p) {
    var d = 'M' + p[0].toFixed(1) + ' ' + p[1].toFixed(1);
    for (var i = 2; i < p.length; i += 2) d += 'L' + p[i].toFixed(1) + ' ' + p[i + 1].toFixed(1);
    return d;
  }

  function Board(container, opts) {
    this.opts = opts || {};
    this.fonts = this.opts.fonts;
    this.container = container;
    this.svg = mk('svg', { viewBox: '0 0 ' + W + ' ' + H, 'class': 'flowboard', preserveAspectRatio: 'xMidYMid meet',
                           style: 'width:100%;height:100%;display:block;touch-action:manipulation' });
    var defs = mk('defs', {}, this.svg);
    var gr = mk('linearGradient', { id: 'fb-surface', x1: '0', y1: '0', x2: '1', y2: '1' }, defs);
    mk('stop', { offset: '0', 'stop-color': '#fdfdfb' }, gr); mk('stop', { offset: '1', 'stop-color': '#f3f4f1' }, gr);
    mk('rect', { x: 0, y: 0, width: W, height: H, rx: 18, fill: 'url(#fb-surface)', stroke: '#d6d8d2', 'stroke-width': 4 }, this.svg);
    this.header = mk('g', { 'class': 'fb-header' }, this.svg);
    this.ink = mk('g', { 'class': 'fb-ink', fill: 'none', 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }, this.svg);
    this.fx = mk('g', { 'class': 'fb-fx' }, this.svg);
    this.pen = this._pen();
    container.appendChild(this.svg);
    this.gen = window.rough ? window.rough.generator() : null;
    this.state = 'idle'; this.queue = []; this.beatIdx = 0; this.groups = {};
    this._raf = null; this._audio = null; this._listen = this._onClick.bind(this);
    this.svg.addEventListener('click', this._listen);
  }

  Board.prototype._pen = function () {
    var g = mk('g', { 'class': 'fb-pen', style: 'pointer-events:none;transition:opacity .25s', opacity: 0 }, this.svg);
    var body = mk('g', { transform: 'rotate(-38)' }, g);
    mk('path', { d: 'M0 0 L7 -14 L7 -22 L-7 -22 L-7 -14 Z', fill: '#334155' }, body);
    mk('rect', { x: -9, y: -118, width: 18, height: 98, rx: 5, fill: '#1e40af' }, body);
    mk('rect', { x: -9, y: -128, width: 18, height: 16, rx: 4, fill: '#0f172a' }, body);
    mk('rect', { x: -3, y: -104, width: 6, height: 60, rx: 3, fill: '#ffffff', opacity: 0.35 }, body);
    g._at = [W - 120, H - 80];
    g.setAttribute('transform', 'translate(' + g._at[0] + ',' + g._at[1] + ')');
    return g;
  };
  Board.prototype._penTo = function (x, y, down) {
    this.pen._at = [x, y];
    this.pen.setAttribute('transform', 'translate(' + x.toFixed(1) + ',' + y.toFixed(1) + ')' + (down ? '' : ' translate(3,-6)'));
    this.pen.setAttribute('opacity', 1);
  };

  Board.prototype.setHeader = function (text) {      // the question, small, across the top while the board is written
    while (this.header.firstChild) this.header.removeChild(this.header.firstChild);
    if (!text) return;
    // One line: a long question ends in three dots, it does not run on to a
    // second line across the rule and into the board.
    var fonts = this.fonts, room = W - 2 * MARGIN - 20, words = plain(String(text)).split(/\s+/).filter(Boolean), line = '';
    var wide = function (str) { return str.split(' ').reduce(function (w, wd) { return w + measureWord(fonts, wd, 22) * 1.04 + 22 * 0.47; }, 0); };
    for (var n = 0; n < words.length; n++) {
      var more = line ? line + ' ' + words[n] : words[n];
      if (wide(more + (n < words.length - 1 ? ' ...' : '')) > room) { line = (line || words[n].slice(0, 60)) + ' ...'; break; }
      line = more;
    }
    var t = layoutText(this.fonts, line, 22, Infinity, hash(String(text)));
    var x = MARGIN - t.bbox[0], y = 24 - t.bbox[1];
    t.strokes.forEach(function (p) {
      var q = [];
      for (var i = 0; i < p.length; i += 2) q.push(p[i] + x, p[i + 1] + y);
      mk('path', { d: ptsToD(q), stroke: '#64748b', 'stroke-width': 2, fill: 'none', 'stroke-linecap': 'round' }, this.header);
    }, this);
    mk('line', { x1: MARGIN, y1: HEADER - 16, x2: W - MARGIN, y2: HEADER - 16, stroke: '#e2e4de', 'stroke-width': 2 }, this.header);
  };

  // Everything a beat draws, as DOM paths not yet revealed, in drawing order.
  Board.prototype._prepare = function (beat) {
    var self = this, segs = [];
    beat.ink.forEach(function (item) { try { self._prepareItem(item, segs); } catch (e) { if (window.console) console.error('[board] could not draw', item.type, e); } });
    return segs;
  };
  Board.prototype._prepareItem = function (item, segs) {
    var self = this;
    {
      // A wipe takes what is on the board when it is reached — the earlier
      // pages and whatever this beat wrote before it — and nothing this beat
      // writes after it: those are prepared after this line, so are not yet here.
      if (item.type === 'clear') { segs.push({ kind: 'clear', targets: Array.prototype.slice.call(self.ink.childNodes) }); return; }
      if (item.type === 'erase') { segs.push({ kind: item.type, id: item.id }); return; }
      if (item.type === 'point') { segs.push({ kind: 'point', box: item.box, target: item.target }); return; }
      var g, strokes = [];
      if (item.type === 'el') {
        var el = item.el;
        g = mk('g', { 'data-id': el.id, 'class': 'fb-el', style: 'cursor:pointer' }, self.ink);
        // Pen strokes are a few units wide: a tap between them would miss. The
        // whole box answers a tap.
        var hb = pad(el.box, 8);
        mk('rect', { x: hb[0], y: hb[1], width: bw(hb), height: bh(hb), fill: 'transparent', 'pointer-events': 'all', 'class': 'fb-hit' }, g);
        self.groups[el.id] = { g: g, el: el };
        if (el.kind === 'flow') {
          flowStrokes(el, self.gen, self.fonts).forEach(function (s) { strokes.push(s); });
        } else if (el.fig) {
          figInk(item.groups, el.x, el.y).forEach(function (s) { strokes.push(s); });
        } else if (el.kind === 'plot') {
          plotInk(el.pstrokes, el.x, el.y).forEach(function (s) { strokes.push(s); });
        } else {
          el.strokes.forEach(function (p) {
            var q = [];
            for (var i = 0; i < p.length; i += 2) q.push(p[i] + el.x, p[i + 1] + el.y);
            strokes.push({ pts: q, color: el.color });
          });
        }
      } else {
        if (item.type === 'figadd') item.groups.forEach(function (q) {      // what a cell held before goes as the new value is written
          if (!q.over) return;
          var old = [].slice.call(self.ink.querySelectorAll('[data-cell="' + item.target + '|' + q.cell + '"]'));
          if (old.length) segs.push({ kind: 'erase', nodes: old });
        });
        g = mk('g', { 'class': 'fb-mark', 'data-for': item.target || '' }, self.ink);
        if (item.type === 'figadd') figInk(item.groups, item.x, item.y).forEach(function (s) { strokes.push(s); });
        shapeStrokes(item, self.gen).forEach(function (d) { strokes.push({ d: d, color: item.color }); });
        if (item.type === 'plotadd') plotInk(item.pstrokes, item.x, item.y).forEach(function (s) { strokes.push(s); });
        if (item.type === 'arrow' && item.label && item.geom.label) {
          var lb = item.label, lx = item.geom.label[0] - lb.bbox[0], ly = item.geom.label[1] - lb.bbox[1];
          lb.strokes.forEach(function (p) {
            var q = [];
            for (var i = 0; i < p.length; i += 2) q.push(p[i] + lx, p[i + 1] + ly);
            strokes.push({ pts: q, color: item.color });
          });
        }
      }
      strokes.forEach(function (s) {
        var width = s.pts ? 4.2 * (s.bold ? 1.35 : s.thin ? Math.max(0.62, s.thin) : 1) : 3.4;
        var path = mk('path', { d: s.d || ptsToD(s.pts), stroke: s.color, 'stroke-width': width, fill: 'none' }, g);
        var len = Math.max(1, path.getTotalLength());
        path.style.strokeDasharray = len + ' ' + (len + 2);
        path.style.strokeDashoffset = len;
        if (s.dash) path._dash = '10 9';
        if (s.faint) path.setAttribute('stroke-opacity', 0.45);
        if (s.cell) path.setAttribute('data-cell', (item.target || item.el.id) + '|' + s.cell);
        var start = path.getPointAtLength(0), end = path.getPointAtLength(len);
        segs.push({ kind: 'stroke', path: path, len: len, a: [start.x, start.y], b: [end.x, end.y] });
      });
    }
  };

  // Times for every segment of a beat, given how long its voice is.
  Board.prototype._schedule = function (segs, voiceMs) {
    var ink = 0, pos = this.pen._at.slice();
    segs.forEach(function (s) { if (s.kind === 'stroke') ink += s.len; });
    var speed = voiceMs > 0 ? Math.min(INK_SPEED[1], Math.max(INK_SPEED[0], ink / (voiceMs * 0.82))) : 1.1;
    var t = 120;
    segs.forEach(function (s) {
      if (s.kind === 'stroke') {
        var travel = Math.hypot(s.a[0] - pos[0], s.a[1] - pos[1]);
        s.t0 = t + Math.max(25, travel / TRAVEL_SPEED); s.from = pos;
        s.t1 = s.t0 + s.len / speed;
        t = s.t1; pos = s.b;
      } else if (s.kind === 'point') {
        var c = [(s.box[0] + s.box[2]) / 2, (s.box[1] + s.box[3]) / 2];
        s.from = pos; s.t0 = t + Math.max(80, Math.hypot(c[0] - pos[0], c[1] - pos[1]) / TRAVEL_SPEED); s.t1 = s.t0 + 900; s.at = c;
        t = s.t1; pos = c;
      } else {
        s.t0 = t; s.t1 = t + 380; t = s.t1;
      }
    });
    return t;
  };

  Board.prototype.load = function (script, opts) {
    var c = compile(script, this.fonts);
    this.compiled = c;
    this.queue = c.beats; this.beatIdx = 0; this.script = script;
    while (this.ink.firstChild) this.ink.removeChild(this.ink.firstChild);
    this.groups = {};
    if (opts && opts.header !== undefined) this.setHeader(opts.header);
    else if (script && script.title) this.setHeader(script.title);
    this._prefetch(0);
    return { problems: c.problems, warnings: c.warnings };
  };

  // More beats on the same board — the opening line while the real script is
  // still being written, then the script itself.
  Board.prototype.append = function (script) {
    var merged = { title: (this.script && this.script.title) || script.title,
                   beats: ((this.script && this.script.beats) || []).concat(script.beats || []) };
    var done = this.beatIdx, c = compile(merged, this.fonts);
    this.script = merged; this.compiled = c;
    this.queue = c.beats;
    this._prefetch(done);
    if (this.state === 'done' || this.state === 'idle' || this.state === 'interrupted' || this.state === 'stopped') {
      this.beatIdx = done; this._playBeat();
    }
    return { problems: c.problems, warnings: c.warnings };
  };

  // Every beat's voice, asked for in order and two at a time. All at once, a
  // board of eight beats is eight simultaneous TTS calls — the burst that runs
  // a rate-limited provider out — and the first beat waits behind the rest.
  Board.prototype._prefetch = function (from) {
    var get = this.opts.getAudio, self = this;
    if (!get) return;
    var todo = [];
    this.queue.forEach(function (b, i) {
      if (i < from || b._audio) return;
      b._audio = new Promise(function (resolve) { b._resolve = resolve; });
      todo.push(b);
    });
    var k = 0, live = 0;
    (function next() {
      while (live < 2 && k < todo.length) {
        var b = todo[k++];
        live++;
        Promise.resolve(get(b.say)).catch(function () { return null; }).then(function (b) {
          return function (got) { live--; b._resolve(got); next(); };
        }(b));
      }
    })();
  };

  Board.prototype.play = function () {
    if (this.state === 'playing') return;
    if (this.state === 'paused') return this.resume();
    this._playBeat();
  };

  Board.prototype._state = function (s, extra) {
    this.state = s;
    if (this.opts.onState) this.opts.onState(Object.assign({ state: s, beat: this.beatIdx, beats: this.queue.length }, extra || {}));
  };

  Board.prototype._playBeat = function () {
    var self = this;
    if (this.beatIdx >= this.queue.length) { this.pen.setAttribute('opacity', 0); this._state('done'); return; }
    var beat = this.queue[this.beatIdx], token = {};
    this._token = token;
    this._state('playing', { say: beat.say });
    var segs = this._prepare(beat);
    this._segs = segs;
    (beat._audio || Promise.resolve(null)).then(function (url) {
      if (self._token !== token) return;
      return self._voice(url, beat.say).then(function (voice) {
        if (self._token !== token) return;
        var total = self._schedule(segs, voice.ms);
        self._run(segs, total, voice, token);
      });
    });
  };

  // The beat's voice: its audio file if there is one, else the browser's own
  // speech, else silence timed to the words.
  Board.prototype._voice = function (got, say) {
    // The page's own speaker, if it brought one: { ms, start(done), pause(), resume(), stop() }.
    if (this.opts.speak) return Promise.resolve(this.opts.speak(say)).then(function (sp) { return { speaker: sp, ms: sp.ms }; });
    var self = this, url = got && typeof got === 'object' ? got.url : got;
    return new Promise(function (resolve) {
      if (url) {
        var a = new Audio(url);
        var done = false;
        var go = function () { if (done) return; done = true; resolve({ audio: a, ms: (isFinite(a.duration) ? a.duration : 0) * 1000 }); };
        a.addEventListener('loadedmetadata', go);
        a.addEventListener('error', function () { if (!done) { done = true; resolve(self._speech(say)); } });
        setTimeout(go, 2500);
        a.load();
      } else resolve(self._speech(say));
    });
  };
  // The browser's voices come a moment after the page first asks for them —
  // Chrome's first getVoices() is empty, and the list arrives with
  // 'voiceschanged' — so a beat waits for them, briefly, before deciding the
  // browser has none.
  var voicesReady = null;
  function browserVoices() {
    if (!window.speechSynthesis) return Promise.resolve([]);
    if (!voicesReady) {
      voicesReady = new Promise(function (resolve) {
        var now = window.speechSynthesis.getVoices();
        if (now.length) return resolve(now);
        var settle = function () {
          var got = window.speechSynthesis.getVoices();
          if (!got.length) voicesReady = null;      // ask again on the next beat
          resolve(got);
        };
        window.speechSynthesis.addEventListener('voiceschanged', settle, { once: true });
        setTimeout(settle, 2000);
      });
    }
    return voicesReady;
  }
  // The browser's own default voice, so long as it speaks English; else an
  // English voice in the reader's own variety, else any English one.
  function englishVoice(voices) {
    var d = voices.filter(function (v) { return v['default']; })[0];
    if (d && /^en\b/i.test(d.lang)) return null;    // the default: leave it to the browser
    var mine = (navigator.language || 'en-US').toLowerCase();
    return voices.filter(function (v) { return v.lang.toLowerCase() === mine; })[0] ||
           voices.filter(function (v) { return /^en\b/i.test(v.lang); })[0] || null;
  }
  Board.prototype._speech = function (say) {
    var words = String(say || '').split(/\s+/).length, ms = words / 2.6 * 1000;
    if (this.opts.speech === false || !window.speechSynthesis || !window.SpeechSynthesisUtterance) {
      return Promise.resolve({ ms: ms, missing: true });
    }
    // Only a browser that has a voice: with none, "speaking" is a queue that
    // never starts — silence that looks like sound.
    return browserVoices().then(function (voices) {
      if (!voices.length) return { ms: ms, missing: true };
      var u = new SpeechSynthesisUtterance(say), v = englishVoice(voices);
      if (v) { u.voice = v; u.lang = v.lang; }
      u.rate = 1.0;
      return { utter: u, ms: ms };
    });
  };

  Board.prototype._run = function (segs, total, voice, token) {
    var self = this, clock = 0, last = performance.now(), voiceDone = !voice.audio && !voice.utter && !voice.speaker, idx = 0, restUntil = -1;
    this._clock = function () { return clock; };
    this._voiceNow = voice;
    var tell = function (v) { if (self.opts.onVoice) self.opts.onVoice(v); };
    if (voice.speaker) voice.speaker.start(function () { voiceDone = true; });
    else if (voice.audio) {
      voice.audio.onended = function () { voiceDone = true; };
      voice.audio.play().then(function () { tell('ok'); }, function (err) {
        // Most often the browser's autoplay rule: no sound until the page is
        // tapped. The pen goes on; the screen offers to turn the sound on.
        if (window.console) console.warn('[board] the voice could not play:', err && err.name, err && err.message);
        self._blocked = voice.audio;
        tell(err && err.name === 'NotAllowedError' ? 'blocked' : 'failed');
        setTimeout(function () { voiceDone = true; }, voice.ms || 2000);
      });
    } else if (voice.utter) {
      voice.utter.onend = function () { voiceDone = true; };
      voice.utter.onerror = function (e) {
        voiceDone = true;
        var why = e && e.error;
        if (why === 'interrupted' || why === 'canceled') return;     // the board stopped it
        if (window.console) console.warn('[board] the browser voice could not speak:', why);
        tell(why === 'not-allowed' ? 'blocked' : 'failed');
      };
      window.speechSynthesis.cancel();
      setTimeout(function () { window.speechSynthesis.speak(voice.utter); }, 60);   // speak() straight after cancel() is dropped by Chrome
      setTimeout(function () { voiceDone = true; }, voice.ms + 4000);
      tell('browser');
    } else {
      if (window.console) console.warn('[board] no voice for this beat — writing it in silence');
      tell('missing');
      setTimeout(function () { voiceDone = true; }, voice.ms);
    }
    function frame(now) {
      if (self._token !== token) return;
      if (self.state === 'paused') { last = now; self._raf = requestAnimationFrame(frame); return; }
      clock += now - last; last = now;
      while (idx < segs.length && segs[idx].t1 <= clock) { self._finish(segs[idx]); idx++; }
      var s = segs[idx];
      if (s && clock >= s.t0) {
        var f = (clock - s.t0) / Math.max(1, s.t1 - s.t0);
        if (s.kind === 'stroke') {
          s.path.style.strokeDashoffset = s.len * (1 - f);
          var p = s.path.getPointAtLength(s.len * f);
          self._penTo(p.x, p.y, true);
        } else if (s.kind === 'point') {
          self._penTo(s.at[0], s.at[1], true);
          if (!s.ring) s.ring = mk('circle', { cx: s.at[0], cy: s.at[1], r: 10, fill: 'none', stroke: '#dc2626', 'stroke-width': 3, opacity: 0.8 }, self.fx);
          s.ring.setAttribute('r', 10 + 30 * f); s.ring.setAttribute('opacity', 0.8 * (1 - f));
        } else { self._page(s); self._fade(s, f); }
      } else if (s && s.from) {                            // pen lifted, on its way
        var k = Math.min(1, Math.max(0, (clock - (s.t0 - Math.max(25, Math.hypot((s.a || s.at)[0] - s.from[0], (s.a || s.at)[1] - s.from[1]) / TRAVEL_SPEED))) /
                                     Math.max(1, Math.hypot((s.a || s.at)[0] - s.from[0], (s.a || s.at)[1] - s.from[1]) / TRAVEL_SPEED)));
        var tgt = s.a || s.at;
        self._penTo(s.from[0] + (tgt[0] - s.from[0]) * k, s.from[1] + (tgt[1] - s.from[1]) * k, false);
      }
      if (idx >= segs.length && voiceDone && clock >= total) {
        // The breath after a beat. It runs on the board's own clock, so a pause holds it too.
        if (restUntil < 0) {
          self._penTo(self.pen._at[0], self.pen._at[1], false);
          var said = self.queue[self.beatIdx];
          self._segs = null;
          self.beatIdx++;
          restUntil = clock + (self.opts.gap ? self.opts.gap(said, self.beatIdx - 1) : 420);
        }
        if (clock >= restUntil) { self._playBeat(); return; }
      }
      self._raf = requestAnimationFrame(frame);
    }
    this._raf = requestAnimationFrame(frame);
  };

  // The board as it was, handed out just before a wipe — so the pages of a
  // conversation at the board all reach the chat, not only the last one.
  Board.prototype._page = function (s) {
    if (s.kind !== 'clear' || s.paged) return;
    s.paged = true;
    if (this.opts.onPage && s.targets && s.targets.length) this.opts.onPage(this.snapshot(s.targets));
  };
  Board.prototype._finish = function (s) {
    if (s.kind === 'stroke') { s.path.style.strokeDashoffset = 0; if (s.path._dash) { s.path.style.strokeDasharray = s.path._dash; } }
    else if (s.kind === 'point') { if (s.ring) s.ring.remove(); }
    else { this._page(s); this._fade(s, 1); }
  };
  Board.prototype._fade = function (s, f) {
    var self = this, targets = [];
    if (s.kind === 'clear') targets = s.targets || [];
    else if (s.nodes) targets = s.nodes;                    // one cell's old value, not a whole thing
    else if (this.groups[s.id]) {
      targets = [this.groups[s.id].g];
      Array.prototype.forEach.call(this.ink.querySelectorAll('[data-for="' + s.id + '"]'), function (m) { targets.push(m); });
    }
    targets.forEach(function (t) { t.setAttribute('opacity', Math.max(0, 1 - f)); if (f >= 1) { t.remove(); } });
    if (f >= 1 && s.kind === 'erase' && !s.nodes) delete self.groups[s.id];
  };

  Board.prototype.pause = function () {
    if (this.state !== 'playing') return;
    this._state('paused');
    var v = this._voiceNow;
    if (v && v.speaker) v.speaker.pause();
    if (v && v.audio) v.audio.pause();
    if (v && v.utter && window.speechSynthesis) window.speechSynthesis.pause();
  };
  Board.prototype.resume = function () {
    if (this.state !== 'paused') return;
    this._state('playing');
    var v = this._voiceNow;
    if (v && v.speaker) v.speaker.resume();
    if (v && v.audio) v.audio.play().catch(function () {});
    if (v && v.utter && window.speechSynthesis) window.speechSynthesis.resume();
  };
  // The student asked something mid-board: the line being written is finished
  // at once (the board must match the script it is part of), the voice stops,
  // and nothing more plays until the answer is appended.
  Board.prototype.interrupt = function () {
    if (this.state !== 'playing' && this.state !== 'paused') return this.beatIdx;
    var self = this, segs = this._segs;
    this._token = null;
    if (this._raf) cancelAnimationFrame(this._raf);
    var v = this._voiceNow;
    if (v && v.speaker) v.speaker.stop();
    if (v && v.audio) v.audio.pause();
    if (window.speechSynthesis) window.speechSynthesis.cancel();
    if (segs) { segs.forEach(function (s) { self._finish(s); }); this._segs = null; this.beatIdx++; }
    this.pen.setAttribute('opacity', 0);
    this._state('interrupted');
    return this.beatIdx;
  };
  // Drop what has not been played; returns what was going to be said.
  Board.prototype.truncate = function () {
    var n = this.beatIdx, unsaid = this.queue.slice(n).map(function (b) { return b.say; }).filter(Boolean);
    if (this.script) this.script = { title: this.script.title, beats: (this.script.beats || []).slice(0, n) };
    this.queue = this.queue.slice(0, n);
    return unsaid;
  };
  // What is on the board, as the script that put it there.
  Board.prototype.played = function () {
    return { title: (this.script && this.script.title) || '', beats: ((this.script && this.script.beats) || []).slice(0, this.beatIdx) };
  };

  // Called from a tap: the browser lets sound start from inside one.
  Board.prototype.unlock = function () {
    var a = this._blocked;
    this._blocked = null;
    if (a) a.play().catch(function () {});
    if (this.opts.onVoice) this.opts.onVoice('ok');
  };
  Board.prototype.stop = function () {
    this._token = null;
    if (this._raf) cancelAnimationFrame(this._raf);
    var v = this._voiceNow;
    if (v && v.speaker) v.speaker.stop();
    if (v && v.audio) v.audio.pause();
    if (window.speechSynthesis) window.speechSynthesis.cancel();
    this.pen.setAttribute('opacity', 0);
    this._state('stopped');
  };
  Board.prototype.replay = function () {
    this.stop();
    var s = this.script;
    this.load(s);
    this.play();
  };
  Board.prototype.destroy = function () {
    this.stop();
    this.svg.removeEventListener('click', this._listen);
    this.svg.remove();
  };

  // "This one": tapping ink tells the reader what it was, as a highlight does.
  Board.prototype._onClick = function (ev) {
    var g = ev.target && ev.target.closest ? ev.target.closest('.fb-el') : null;
    if (!g || !this.opts.onSelect) return;
    var rec = this.groups[g.getAttribute('data-id')];
    if (!rec) return;
    var el = rec.el, b = el.box;
    var ring = mk('rect', { x: b[0] - 8, y: b[1] - 8, width: bw(b) + 16, height: bh(b) + 16, rx: 10, fill: '#fde68a', opacity: 0.35 }, this.fx);
    setTimeout(function () { ring.remove(); }, 900);
    this.opts.onSelect({ id: el.id, kind: el.kind, text: el.text || '', tex: el.tex || '' });
  };

  // The finished board, as one SVG — for the chat transcript.
  Board.prototype.snapshot = function (only) {      // `only`: the ink of one page, when the next is already prepared
    var skip = [];
    if (only) Array.prototype.forEach.call(this.ink.childNodes, function (n) {
      if (only.indexOf(n) < 0) { n.setAttribute('data-skip', '1'); skip.push(n); }
    });
    var clone = this.svg.cloneNode(true);
    skip.forEach(function (n) { n.removeAttribute('data-skip'); });
    Array.prototype.forEach.call(clone.querySelectorAll('[data-skip]'), function (n) { n.remove(); });
    Array.prototype.forEach.call(clone.querySelectorAll('path'), function (p) { p.style.strokeDashoffset = 0; });
    var pen = clone.querySelector('.fb-pen'); if (pen) pen.remove();
    Array.prototype.forEach.call(clone.querySelectorAll('.fb-hit'), function (r) { r.remove(); });
    var fx = clone.querySelector('.fb-fx'); if (fx) fx.remove();
    clone.setAttribute('xmlns', SVGNS);
    return new XMLSerializer().serializeToString(clone);
  };

  window.FlowBoard = {
    W: W, H: H, REGIONS: Object.keys(REGIONS), COLORS: Object.keys(COLORS), MAX_WRITE: MAX_WRITE,
    _compile: compile,
    loadFonts: function (url) { return fetch(url).then(function (r) { return r.json(); }); },
    create: function (container, opts) { return new Board(container, opts); },
    lint: function (script, fonts) {
      var c = compile(script, fonts), els = [];
      // Draw every shape once, off screen, as the player will: a script that
      // would throw half-way through a beat is caught here, not in front of a student.
      if (window.rough) {
        var gen = window.rough.generator();
        c.beats.forEach(function (beat, bi) {
          beat.ink.forEach(function (item) {
            try {
              if (item.type === 'el' && item.el.kind === 'flow') flowStrokes(item.el, gen, fonts);
              else if (item.type !== 'el' && item.type !== 'clear' && item.type !== 'erase' && item.type !== 'point') shapeStrokes(item, gen);
            } catch (e) {
              var msg = 'beat ' + (bi + 1) + ': the ' + item.type + ' could not be drawn (' + (e && e.message) + ')';
              c.problems.push(msg); c.issues.push({ kind: 'draw', beat: bi, op: item.oi === undefined ? -1 : item.oi, id: null, msg: msg });
            }
          });
        });
      }
      Object.keys(c.elements).forEach(function (k) {
        var e = c.elements[k];
        els.push({ id: e.id, kind: e.kind, box: e.box.map(Math.round), erased: !!e.erased, text: e.text || e.tex || '', beat: e.bi });
      });
      return { problems: c.problems, warnings: c.warnings, issues: c.issues, beats: c.beats.length, elements: els };
    },
    _layoutFormula: layoutFormula, _layoutGraph: layoutGraph, _parseFlow: parseFlow
  };
})();
