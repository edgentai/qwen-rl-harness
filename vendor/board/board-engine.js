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
 *           { "plot_add": "<id>", "points"?, "lines"?, "regions"?, "curves"? },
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
  var fixedI = null;
  function glyph(fonts, ch) {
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
  function layoutText(fonts, text, size, maxW, seed) {
    var rand = rng(seed), words = plain(text).split(/\s+/).filter(Boolean);
    var space = size * 0.42, lineH = size * 1.55, lines = [[]], lw = 0;
    words.forEach(function (wd) {
      var w = measureWord(fonts, wd, size);
      if (lines[lines.length - 1].length && lw + space + w > maxW) { lines.push([]); lw = 0; }
      lw += (lines[lines.length - 1].length ? space : 0) + w;
      lines[lines.length - 1].push(wd);
    });
    var strokes = [], b = bbox(), y = size;           // baseline of the first line
    lines.forEach(function (ln) {
      var x = 0;
      ln.forEach(function (wd, wi) {
        if (wi) x += space * (0.9 + rand() * 0.2);
        for (var i = 0; i < wd.length; i++) {
          var g = handGlyph(fonts, wd[i], x, y, size, rand);
          if (!g) { x += size * 0.5; continue; }
          g.strokes.forEach(function (p) { strokes.push(p); for (var k = 0; k < p.length; k += 2) grow(b, p[k], p[k + 1]); });
          x += g.adv * (0.97 + rand() * 0.06);
        }
      });
      y += lineH;
    });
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
    return hbox(boxes);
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
    if (base.cls === 'op') return base;
    var boxes = [base];
    if (primes) {
      var pr = [];
      for (var i = 0; i < primes; i++) pr.push({ p: [0.12 + i * 0.13, -0.98, 0.06 + i * 0.13, -0.68], src: [0, 0] });
      boxes.push({ w: 0.12 + primes * 0.13, a: 1, d: 0, items: pr, cls: 'ord' });
    }
    if (sup || sub) {
      var s = 0.68, w = 0, items = [], a = base.a, d = base.d;
      if (sup) { var S = shift(sup, 0.04, -Math.max(0.55, base.a - 0.35) - sup.d * s, s); items = items.concat(S.items); w = Math.max(w, S.w); a = Math.max(a, S.a); }
      if (sub) { var B = shift(sub, 0.02, Math.max(0.22, base.d + 0.05) + (sub.a * s) * 0.45, s); items = items.concat(B.items); w = Math.max(w, B.w); d = Math.max(d, B.d); }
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
      boxes.push(this.atom());
    }
    // the space a person leaves around = and + is part of the handwriting
    var spaced = [];
    boxes.forEach(function (b, i) {
      var gap = b.cls === 'rel' ? 0.3 : b.cls === 'bin' && i > 0 ? 0.2 : 0;
      if (gap && i > 0) spaced.push(space(gap));
      spaced.push(b);
      if (gap && i < boxes.length - 1) spaced.push(space(gap));
      if (b.cls === 'ord' && i < boxes.length - 1 && boxes[i + 1].cls === 'ord') spaced.push(space(0.04));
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
    if (el.kind !== 'formula') return '“' + part + '”: only a formula, a flow or a graph has parts — mark ' + id + ' whole, without "part"';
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
      var re = /\s*(-\.->|-\.(.*?)\.->|==>|-->\|([^|]*)\||--\s+([^-]+?)\s+-->|-->|---)\s*/g;
      var pieces = [], last = 0, m;
      while ((m = re.exec(st))) {
        pieces.push(st.slice(last, m.index));
        var kind = m[1].indexOf('.') >= 0 ? 'dashed' : m[1].indexOf('==') >= 0 ? 'thick' : m[1] === '---' ? 'line' : 'arrow';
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
      var d = layer[e.to] - layer[e.from], off = d < 0 ? 0.22 * L : d === 0 ? 0.15 * L : 0.04 * L;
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
  function numText(v) { return String(Math.round(v * 10000) / 10000); }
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
    (spec.curves || []).forEach(function (q) { if (q && Array.isArray(q.points)) q.points.forEach(function (pt) { if (pt) push(pt[k]); }); });
    return vals;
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
    var sz = PLOT_SIZES[sizeKey] || PLOT_SIZES.m, w = sz[0], h = sz[1], L = 66, R = 30, T = 44, B = 62;
    var xr = plotRange(spec, 'x'), yr = plotRange(spec, 'y');
    var st = { fonts: fonts, w: w, h: h, x0: L, y0: h - B, x1: w - R, y1: T, xr: xr, yr: yr, strokes: [], parts: {}, names: [], taken: [], ink: [],
               warnings: [], rand: rng(seed) };
    st.X = function (v) { v = Math.min(xr[1], Math.max(xr[0], v)); return st.x0 + (v - xr[0]) / (xr[1] - xr[0]) * (st.x1 - st.x0); };
    st.Y = function (v) { v = Math.min(yr[1], Math.max(yr[0], v)); return st.y0 - (v - yr[0]) / (yr[1] - yr[0]) * (st.y0 - st.y1); };
    var ink = COLORS.black;
    plotLine(st, [st.x0, st.y0, st.x1 + 16, st.y0], ink);
    st.strokes.push({ pts: [st.x1 + 6, st.y0 - 7, st.x1 + 16, st.y0, st.x1 + 6, st.y0 + 7], color: ink });
    plotLine(st, [st.x0, st.y0, st.x0, st.y1 - 16], ink);
    st.strokes.push({ pts: [st.x0 - 7, st.y1 - 6, st.x0, st.y1 - 16, st.x0 + 7, st.y1 - 6], color: ink });
    [['x', xr], ['y', yr]].forEach(function (ax) {
      var r = ax[1], step = niceStep(r[1] - r[0], sizeKey === 's' ? 3 : 4), v = Math.ceil(r[0] / step - 1e-9) * step;
      for (var n = 0; v <= r[1] + step * 1e-6 && n < 12; v += step, n++) {
        if (ax[0] === 'x') {
          var px = st.X(v);
          st.strokes.push({ pts: [px, st.y0 - 5, px, st.y0 + 5], color: ink, thin: 0.7 });
          plotText(st, numText(v), 18, px, st.y0 + 9, ink, 'tc');
        } else {
          var py = st.Y(v);
          st.strokes.push({ pts: [st.x0 - 5, py, st.x0 + 5, py], color: ink, thin: 0.7 });
          plotText(st, numText(v), 18, st.x0 - 9, py, ink, 'mr');
        }
      }
    });
    var xl = (spec.x && spec.x.label) || '', yl = (spec.y && spec.y.label) || '';
    if (xl) plotText(st, String(xl).slice(0, 30), 22, (st.x0 + st.x1) / 2, st.y0 + 32, ink, 'tc');
    if (yl) plotText(st, String(yl).slice(0, 30), 22, st.x0 + 16, 0, ink, 'tl');
    st.axes = (xl || 'x') + ' against ' + (yl || 'y');
    plotItems(st, spec);
    return st;
  }
  function plotLine(st, q, col, opts) {           // a ruled line by hand: straight, not perfect
    var r = st.rand, mx = (q[0] + q[2]) / 2 + (r() - 0.5) * 2.4, my = (q[1] + q[3]) / 2 + (r() - 0.5) * 2.4;
    var o = { pts: [q[0], q[1], mx, my, q[2], q[3]], color: col };
    if (opts) for (var k in opts) o[k] = opts[k];
    st.strokes.push(o);
  }
  // Words on a graph, by where they are anchored: tl top-left, tc top-centre, mr middle-right, c centre.
  function plotText(st, text, size, x, y, col, anchor) {
    var t = layoutText(st.fonts, String(text), size, 240, hash(String(text)) + size), w = bw(t.bbox), h = bh(t.bbox);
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
  function plotLabel(st, text, x, y, col) {
    var t = layoutText(st.fonts, String(text), 22, 240, hash(String(text)) + 22), w = bw(t.bbox), h = bh(t.bbox), spot = null;
    // how much of what is already there a label at b would be written over (0: nothing)
    var cost = function (b) {
      if (b[0] < st.x0 + 3 || b[2] > st.w || b[1] < 0 || b[3] > st.y0 - 3) return Infinity;
      var c = 0;
      st.taken.forEach(function (o) { c += 4 * overlapArea(pad(b, 3), o); });
      st.ink.forEach(function (o) { c += overlapArea(b, o); });
      return c;
    };
    var best = Infinity;
    [18, 36, 60, 88, 122].some(function (d) {
      return [[1, 0], [0, -1], [-1, 0], [0, 1], [1, -1], [1, 1], [-1, -1], [-1, 1]].some(function (dir) {
        var cx = x + dir[0] * (d + w / 2), cy = y + dir[1] * (d + h / 2), c = cost([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]);
        if (c < best) { best = c; spot = [cx - w / 2, cy - h / 2]; }
        return c === 0;
      });
    });
    if (!spot) spot = [Math.max(st.x0 + 3, Math.min(st.w - w, x + 12)), Math.max(0, Math.min(st.y0 - h - 3, y - h / 2))];
    var box = plotText(st, text, 22, spot[0], spot[1], col, 'tl');
    st.taken.push(box);
    return box;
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
    var later = [];      // labels wait until every line and curve of this op is known, so none is written across one
    (Array.isArray(spec.regions) ? spec.regions : []).slice(0, 8).forEach(function (q) {
      if (!q || typeof q !== 'object') return bad('a region');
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
      plotTrace(st, seg);
      var box = pad([Math.min(seg[0], seg[2]), Math.min(seg[1], seg[3]), Math.max(seg[0], seg[2]), Math.max(seg[1], seg[3])], 6);
      later.push({ label: q.label, at: at, col: col, box: box });
    });
    (Array.isArray(spec.curves) ? spec.curves : []).slice(0, 6).forEach(function (q) {
      if (!q || typeof q !== 'object') return bad('a curve');
      var col = color(q.color), pts = [], span = yr[1] - yr[0];
      if (q.fn !== undefined) {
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
      later.push({ label: q.label, at: all[Math.floor(all.length * 0.72)], col: col, box: pad(box, 6) });
    });
    (Array.isArray(spec.points) ? spec.points : []).slice(0, 30).forEach(function (q) {
      if (!q || typeof q !== 'object' || !isFinite(num(q.x, NaN)) || !isFinite(num(q.y, NaN))) return bad('a point without x and y');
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
      var lb = plotLabel(st, String(q.label).slice(0, 24), q.at[0], q.at[1], q.col);
      // a region's name written outside it: a short line from the name to the region says whose it is
      if (q.named) st.strokes.push({ pts: [Math.max(lb[0], Math.min(lb[2], q.at[0])), Math.max(lb[1], Math.min(lb[3], q.at[1])), q.at[0], q.at[1]],
                                     color: q.col, thin: 0.62 });
      plotName(st, q.label, q.named ? q.box : union(q.box, lb));
    });
  }
  function plotSummary(st) { return 'graph of ' + st.axes + (st.names.length ? ', showing: ' + st.names.join(', ') : ''); }
  function plotPart(el, part) {
    var st = el.plot, k = norm(part), b = st.parts[k];
    if (!b) { var has = Object.keys(st.parts).filter(function (n) { return n.indexOf(k) >= 0; }); if (has.length === 1) b = st.parts[has[0]]; }
    return b ? [b[0] + el.x, b[1] + el.y, b[2] + el.x, b[3] + el.y] : null;
  }

  // ── compiling a script: where everything goes, and in what order ──────────
  // No DOM here, so lint() can run it anywhere. Shapes are described, not
  // drawn: rough.js turns them into strokes at play time.
  function compile(script, fonts) {
    // Seeded by the board, not by the whole script: a follow-up appended to it
    // must lay out what is already drawn exactly as it was drawn.
    var problems = [], warnings = [], els = {}, placed = [], beats = [], cursor = null, auto = 0;
    var regionFill = {}, arrowLabels = [], everything = [], issues = [], seq = 0, curBi = 0, curOi = -1;
    // A problem, as a sentence for a person (or the model) and as a record a
    // program can act on: which beat and op it is about, and what kind it is.
    function issue(kind, msg, bi, oi, id) {
      problems.push(msg);
      issues.push({ kind: kind, beat: bi === undefined ? curBi : bi, op: oi === undefined ? curOi : oi, id: id || null, msg: msg });
    }
    // Everything on the board is wiped: what was there stops being there now.
    function wipe() {
      placed.forEach(function (e) { e.erased = true; e.died = seq; });
      arrowLabels.forEach(function (l) { if (l.died === Infinity) l.died = seq; });
      placed = []; cursor = null; regionFill = {};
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
          if (m[1] === 'right-of') { x = t.box[2] + GAP * 1.4; y = (t.box[1] + t.box[3]) / 2 - h / 2; }
          if (m[1] === 'left-of') { x = t.box[0] - GAP * 1.4 - w; y = (t.box[1] + t.box[3]) / 2 - h / 2; }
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
        regionFill[at] = y + h + GAP;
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
          var dd = (gx - x) * (gx - x) + (gy - y) * (gy - y) * 2.5;      // further down the board reads worse than further along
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
          if (!e.erased && overlapArea(b, pad(e.box, 6)) > 0 && (!hit || e.box[3] > hit.box[3])) hit = e;
        });
        if (!hit) break;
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
                         op.plot !== undefined || op.plot_add !== undefined ? JSON.stringify(op) : ''].join('|'));
        var id = op.id ? String(op.id) : null, col = color(op.color), inkFrom = ink.length;
        curOi = oi; seq++;
        if (op.write !== undefined) {
          var text = String(op.write), size = SIZES[op.size] || SIZES.m;
          if (text.length > MAX_WRITE) issue('write-long', '“' + text.slice(0, 40) + '…” is too long to write (' + text.length + ' characters, at most ' + MAX_WRITE + ') — write the key words, say the rest');
          id = id || nextId('write');
          var r0 = op.at && REGIONS[op.at];
          var maxW = r0 ? r0[2] - r0[0] : W - 2 * MARGIN;
          var t = layoutText(fonts, text, size, maxW, seed);
          var xy = place(bw(t.bbox), bh(t.bbox), op.at, id);
          var el = { id: id, kind: 'write', text: text, x: xy[0] - t.bbox[0], y: xy[1] - t.bbox[1], strokes: t.strokes, color: col };
          el.box = [xy[0], xy[1], xy[0] + bw(t.bbox), xy[1] + bh(t.bbox)];
          add(el); ink.push({ type: 'el', el: el });
        } else if (op.formula !== undefined) {
          var tex = String(op.formula), fsz = FORMULA_SIZES[op.size] || FORMULA_SIZES.m;
          id = id || nextId('formula');
          var f = layoutFormula(fonts, tex, fsz, seed);
          if (f.unsupported.length) issue('tex', 'in the formula “' + tex.slice(0, 50) + '”, the board cannot write ' +
                                                   f.unsupported.slice(0, 4).join(' ') + ' — use another way to write it');
          var fxy = place(bw(f.bbox), bh(f.bbox), op.at, id);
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
          var b = op.part ? partBox(target, String(op.part)) : target.box;
          if (op.part && !b) { issue('part', partMissing(target, String(op.part), String(op[kind]))); return; }
          ink.push({ type: kind, box: b, color: color(op.color || (kind === 'point' ? 'red' : 'red')), seed: seed, target: target.id });
        } else if (op.arrow !== undefined) {
          var a = op.arrow || {}, from = els[String(a.from)], to = els[String(a.to)];
          if (!from || !to || from.erased || to.erased) { issue('ref', 'arrow from “' + a.from + '” to “' + a.to + '”: ' + (!from || from.erased ? a.from : a.to) + ' is not on the board'); return; }
          var lbl = op.label ? layoutText(fonts, String(op.label), SIZES.s, 400, seed) : null;
          // over the top unless something is already there; then underneath
          var geom = arrowGeom(from.box, to.box, lbl, false);
          var crowded = function (gm) {
            var zone = gm.label ? union(gm.label, [Math.min(gm.s[0], gm.e[0]), Math.min(gm.c[1], gm.s[1]), Math.max(gm.s[0], gm.e[0]), Math.max(gm.c[1], gm.s[1])])
                                : [Math.min(gm.s[0], gm.e[0]), Math.min(gm.c[1], gm.s[1]), Math.max(gm.s[0], gm.e[0]), Math.max(gm.c[1], gm.s[1])];
            return placed.some(function (e) { return e !== from && e !== to && overlapArea(pad(zone, -4), e.box) > 0; }) || zone[1] < HEADER;
          };
          if (crowded(geom)) { var g2 = arrowGeom(from.box, to.box, lbl, true); if (!crowded(g2)) geom = g2; }
          // The label still on ink: try it further along the arrow, either side,
          // as a person writes a label wherever the board has a gap.
          if (geom.label && placed.some(function (e) { return overlapArea(pad(geom.label, -3), e.box) > 0; })) {
            var lw = bw(geom.label), lh = bh(geom.label), found = null;
            [0.5, 0.3, 0.7, 0.15, 0.85].some(function (t) {
              var q = t < 0.5 ? [geom.s[0] + (geom.c[0] - geom.s[0]) * t * 2, geom.s[1] + (geom.c[1] - geom.s[1]) * t * 2]
                              : [geom.c[0] + (geom.e[0] - geom.c[0]) * (t - 0.5) * 2, geom.c[1] + (geom.e[1] - geom.c[1]) * (t - 0.5) * 2];
              var dx = geom.e[0] - geom.s[0], dy = geom.e[1] - geom.s[1], L = Math.hypot(dx, dy) || 1;
              return [1, -1].some(function (sd) {
                var off = lh * 0.7 + 14, cx = q[0] - sd * dy / L * off, cy = q[1] + sd * dx / L * off;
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
          if (geom.length < 50) issue('arrow-short', 'the arrow from “' + a.from + '” to “' + a.to + '” is too short to see — put them further apart');
          ink.push({ type: 'arrow', from: from.box, to: to.box, label: lbl, geom: geom, color: color(op.color || 'black'), seed: seed, ends: [from.id, to.id] });
          if (geom.label) arrowLabels.push({ box: geom.label, text: String(op.label), bi: bi, oi: oi, born: seq, died: Infinity });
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
        if (e.born < lab.died && e.died > lab.born && overlapArea(pad(b, -3), pad(e.box, -3)) > 0.15 * bw(b) * bh(b))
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
    if (item.type === 'box') { var p = keep(pad(b, 12)); return roughPaths(gen, gen.rectangle(p[0], p[1], bw(p), bh(p), o)); }
    if (item.type === 'circle') {
      var c = keep([cx - bw(b) / 2 - 17, cy - bh(b) / 2 - 13, cx + bw(b) / 2 + 17, cy + bh(b) / 2 + 13]);
      return roughPaths(gen, gen.ellipse((c[0] + c[2]) / 2, (c[1] + c[3]) / 2, bw(c), bh(c), o));
    }
    if (item.type === 'underline') {
      var y = b[3] + 8;
      return roughPaths(gen, gen.curve([[b[0] - 6, y + 2], [cx, y + 5], [b[2] + 6, y]], o));
    }
    if (item.type === 'arrow') {
      var G = item.geom, s = G.s, e = G.e, c = G.c;
      var shaft = roughPaths(gen, gen.curve([s, c, e], o));
      var ang = Math.atan2(e[1] - c[1], e[0] - c[0]), hl = 22;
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
      var cx = apex[0] + ox / ol * (h * 0.6 + 10), cy = apex[1] + oy / ol * (h * 0.6 + 10);
      if (ol < 2) cy = apex[1] - h / 2 - 10;
      lb = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2];
    }
    return { s: s, c: c, e: e, label: lb, length: Math.hypot(e[0] - s[0], e[1] - s[1]) };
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
        g = mk('g', { 'class': 'fb-mark', 'data-for': item.target || '' }, self.ink);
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
        var width = s.pts ? 4.2 * (s.thin ? Math.max(0.62, s.thin) : 1) : 3.4;
        var path = mk('path', { d: s.d || ptsToD(s.pts), stroke: s.color, 'stroke-width': width, fill: 'none' }, g);
        var len = Math.max(1, path.getTotalLength());
        path.style.strokeDasharray = len + ' ' + (len + 2);
        path.style.strokeDashoffset = len;
        if (s.dash) path._dash = '10 9';
        if (s.faint) path.setAttribute('stroke-opacity', 0.45);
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
    var self = this, clock = 0, last = performance.now(), voiceDone = !voice.audio && !voice.utter, idx = 0;
    this._clock = function () { return clock; };
    this._voiceNow = voice;
    var tell = function (v) { if (self.opts.onVoice) self.opts.onVoice(v); };
    if (voice.audio) {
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
        self._penTo(self.pen._at[0], self.pen._at[1], false);
        self._segs = null;
        self.beatIdx++;
        setTimeout(function () { if (self._token === token) self._playBeat(); }, 420);
        return;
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
    else if (this.groups[s.id]) {
      targets = [this.groups[s.id].g];
      Array.prototype.forEach.call(this.ink.querySelectorAll('[data-for="' + s.id + '"]'), function (m) { targets.push(m); });
    }
    targets.forEach(function (t) { t.setAttribute('opacity', Math.max(0, 1 - f)); if (f >= 1) { t.remove(); } });
    if (f >= 1 && s.kind === 'erase') delete self.groups[s.id];
  };

  Board.prototype.pause = function () {
    if (this.state !== 'playing') return;
    this._state('paused');
    var v = this._voiceNow;
    if (v && v.audio) v.audio.pause();
    if (v && v.utter && window.speechSynthesis) window.speechSynthesis.pause();
  };
  Board.prototype.resume = function () {
    if (this.state !== 'paused') return;
    this._state('playing');
    var v = this._voiceNow;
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
    _layoutFormula: layoutFormula, _parseFlow: parseFlow
  };
})();
