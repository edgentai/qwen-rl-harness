"""Turn the formats of the wide catalogue into Markdown: reStructuredText, article XML, textbook pages,
Factbook JSON, MedlinePlus XML, Gutenberg TeX and tutorial scripts."""

from __future__ import annotations

import html
import json
import re
import textwrap
import xml.etree.ElementTree as ET

_RST_UNDER = re.compile(r"^([=\-~^\"'#*+`:.])\1{2,}\s*$")
_RST_INLINE = [
    (re.compile(r":(?:math):`([^`]+)`"), r"$\1$"),
    (re.compile(r":[\w:+-]+:`~?([^`<]+?)\s*(?:<[^`>]*>)?`"), r"\1"),
    (re.compile(r"`([^`<]+?)\s*<[^`>]+>`__?"), r"\1"),
    (re.compile(r"(?<!`)``([^`]+)``(?!`)"), r"`\1`"),
    (re.compile(r"\|([\w .-]+)\|_?"), r"\1"),
    (re.compile(r"\[(?:#\w*|\d+|[A-Z]\w+)\]_"), ""),
    (re.compile(r"(?<!`)`([^`\n$]+)`_{1,2}"), r"\1"),
]
_KEEP_BODY = {"note", "warning", "tip", "important", "hint", "admonition", "topic", "seealso", "danger", "attention", "versionadded", "versionchanged", "container", "tab-item", "dropdown"}
_CODE_DIRECTIVES = {"code-block", "code", "sourcecode", "highlight", "parsed-literal", "testcode", "ipython", "literalinclude", "prompt", "console"}


def _inline(line: str) -> str:
    for pat, sub in _RST_INLINE:
        line = pat.sub(sub, line)
    return line


def clean_rst(raw: str) -> str:
    lines = (raw or "").expandtabs(4).splitlines()
    out: list[str] = []
    levels: dict[str, int] = {}
    i = 0

    def indent_of(s: str) -> int:
        return len(s) - len(s.lstrip())

    def block(start: int, base: int) -> tuple[list[str], int]:
        """The lines indented more than `base` from `start` on."""
        j, body = start, []
        while j < len(lines) and (not lines[j].strip() or indent_of(lines[j]) > base):
            body.append(lines[j])
            j += 1
        while body and not body[-1].strip():
            body.pop()
        return textwrap.dedent("\n".join(body)).strip("\n").splitlines(), j

    def fence(lang: str, body: list[str]) -> None:
        body = [b for b in body]
        while body and re.match(r"^:[\w-]+:", body[0]):
            body.pop(0)
        if "\n".join(body).strip():
            out.extend(["", f"```{lang}", *"\n".join(body).strip("\n").splitlines(), "```", ""])

    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if _RST_UNDER.match(line) and nxt.strip() and i + 2 < len(lines) and _RST_UNDER.match(lines[i + 2]):
            i += 1  # a title with a line above and below it
            continue
        if line.strip() and not line.startswith(" ") and _RST_UNDER.match(nxt) and len(nxt.strip()) >= min(len(line.strip()), 4) - 1 and not _RST_UNDER.match(line):
            lvl = levels.setdefault(nxt.strip()[0], len(levels) + 1)
            out.extend(["", "#" * min(lvl, 4) + " " + _inline(line.strip()), ""])
            i += 2
            continue
        m = re.match(r"^(\s*)\.\.\s+(?:([\w:+-]+)::\s*(.*))?", line)
        if m and (m.group(2) or line.strip().startswith("..")):
            body, j = block(i + 1, len(m.group(1)))
            name, arg = (m.group(2) or "").split(":")[-1], (m.group(3) or "").strip()
            if name == "math":
                body = [b for b in body if not re.match(r"^:[\w-]+:", b)]
                formula = "\n".join(([arg] if arg else []) + body).strip()
                if formula:
                    out.extend(["", "$$", *[f for f in formula.splitlines() if f.strip()], "$$", ""])
            elif name in _CODE_DIRECTIVES and name != "literalinclude":
                fence(arg if re.fullmatch(r"[\w+-]*", arg) else "", body)
            elif name in _KEEP_BODY:
                body = [b for b in body if not re.match(r"^:[\w-]+:", b)]
                inner = clean_rst("\n".join(([arg] if arg else []) + body))
                out.extend(["", inner, ""])
            i = j
            continue
        if line.rstrip().endswith("::") and line.strip() != "::":
            out.append(_inline(line.rstrip()[:-1]))
            body, i = block(i + 1, indent_of(line))
            fence("", body)
            continue
        if line.strip() == "::":
            body, i = block(i + 1, indent_of(line))
            fence("", body)
            continue
        if line.lstrip().startswith(">>> "):
            j = i
            while j < len(lines) and lines[j].strip():
                j += 1
            fence("python", textwrap.dedent("\n".join(lines[i:j])).splitlines())
            i = j
            continue
        if not (_RST_UNDER.match(line) or re.match(r"^\s*:[\w -]+:(\s|$)", line)):
            out.append(_inline(line))
        i += 1
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def looks_like_rst(raw: str) -> bool:
    return bool(re.search(r"(?m)^\S.*\n(=|-){4,}\s*$", raw[:4000]) and re.search(r"(?m)^\.\. |::\s*$|:\w+:`", raw))


def clean_gallery_script(raw: str) -> str:
    """A tutorial written as a Python script with reStructuredText in its comments."""
    out: list[str] = []
    m = re.match(r'(?s)\s*(?:#[^\n]*\n)*\s*r?"""(.*?)"""', raw)
    if not m:
        return f"```python\n{raw.strip()}\n```"
    out.append(clean_rst(m.group(1)))
    code: list[str] = []
    text: list[str] = []

    def end_code() -> None:
        if "\n".join(code).strip():
            out.append("```python\n" + "\n".join(code).strip("\n") + "\n```")
        code.clear()

    def end_text() -> None:
        if "\n".join(text).strip():
            out.append(clean_rst("\n".join(text)))
        text.clear()

    in_text = False
    for line in raw[m.end():].splitlines():
        if re.match(r"^#{20,}\s*$", line) or line.startswith("# %%"):
            end_code()
            in_text = True
        elif in_text and line.startswith("#"):
            text.append(re.sub(r"^# ?", "", line))
        else:
            if in_text:
                end_text()
                in_text = False
            code.append(line)
    end_text()
    end_code()
    return "\n\n".join(out)


def _around(inner: str, mark: str) -> str:
    """Put the marks inside the spaces, so that words do not run together."""
    core = inner.strip()
    return inner[: len(inner) - len(inner.lstrip())] + mark + core + mark + inner[len(inner.rstrip()):]


def _flat(el: ET.Element) -> str:
    """The text of one paragraph; reference marks become nothing, bold and italics stay."""
    parts = [el.text or ""]
    for c in el:
        tag = c.tag.split("}")[-1]
        inner = _flat(c)
        if tag == "xref" and c.get("ref-type") in ("bibr", "fn", "table-fn", "aff"):
            inner = ""
        elif tag in ("italic", "i", "em") and inner.strip():
            inner = _around(inner, "*")
        elif tag in ("bold", "b", "strong") and inner.strip():
            inner = _around(inner, "**")
        elif tag == "sup" and inner.strip():
            inner = "" if re.fullmatch(r"[\d,;–\-\s\[\]]+", inner) and not (parts[-1][-1:].isdigit()) else f"^{inner}"
        elif tag == "tex-math":
            m = re.search(r"\\begin\{document\}(.*?)\\end\{document\}", inner, re.S)
            inner = (m.group(1) if m else inner).strip()
        elif tag == "alternatives":
            tex = [x for x in c.iter() if x.tag.split("}")[-1] == "tex-math"]
            if tex:
                m = re.search(r"\\begin\{document\}(.*?)\\end\{document\}", tex[0].text or "", re.S)
                inner = (m.group(1) if m else tex[0].text or "").strip()
        elif tag in ("graphic", "inline-graphic", "media"):
            inner = ""
        parts += [inner, c.tail or ""]
    return "".join(parts)


def _tidy(s: str) -> str:
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\(\s*(?:see|e\.g\.,?|i\.e\.,?|reviewed in|and|cf\.|[;,&–\-]|\s)*\)|\[\s*(?:[;,–\-]|\s)*\]", "", s)  # what is left when the references are gone
    s = re.sub(r"\s*[;,]\s*(?=\))", "", s)
    return re.sub(r"\s+([.,;:)])", r"\1", s).strip()


def clean_article_xml(raw: str) -> str:
    """The body of an open-access article: headings, paragraphs, lists and tables. No figures, no references."""
    m = re.search(r"<body\b.*?</body>", raw, re.S)
    if not m:
        return ""
    body = re.sub(r"&(?!#|amp;|lt;|gt;|quot;|apos;)(\w+);", lambda e: html.unescape(e.group(0)), m.group(0))
    body = re.sub(r"\b(xlink|mml|ali|xml):([\w-]+)=", r"\1_\2=", body)
    body = re.sub(r"<(/?)(?:mml|ali|xlink):", r"<\1", body)
    root = ET.fromstring(body)
    out: list[str] = []

    def walk(el: ET.Element, depth: int) -> None:
        for c in el:
            t = c.tag
            if t == "sec":
                title = _tidy(_flat(c.find("title"))) if c.find("title") is not None else ""
                if re.search(r"(?i)^(author|conflict|competing|funding|acknowledg|data availability|supplement|ethic\w* (approval|statement)|abbreviations|references|disclosure)", title):
                    continue
                if title:
                    out.append("#" * min(depth + 1, 4) + " " + title)
                walk(c, depth + 1)
            elif t == "p":
                txt = _tidy(_flat(c))
                if txt:
                    out.append(txt)
            elif t == "list":
                items = [_tidy(" ".join(_flat(p) for p in li.iter("p"))) for li in c.findall("list-item")]
                out.append("\n".join(f"- {x}" for x in items if x))
            elif t in ("disp-formula", "disp-formula-group"):
                txt = _flat(c).strip().strip("$")
                if "\\" in txt:
                    out.append("$$\n" + txt.strip() + "\n$$")
            elif t == "table-wrap":
                rows = [[_tidy(_flat(x)).replace("|", "/") for x in tr if x.tag in ("td", "th")] for tr in c.iter("tr")]
                rows = [r for r in rows if r]
                if 2 <= len(rows) <= 25 and len({len(r) for r in rows}) == 1:
                    head = ["| " + " | ".join(rows[0]) + " |", "|" + " --- |" * len(rows[0])]
                    out.append("\n".join(head + ["| " + " | ".join(r) + " |" for r in rows[1:]]))
            elif t in ("boxed-text", "disp-quote"):
                walk(c, depth)

    walk(root, 1)
    return "\n\n".join(x for x in out if x)


def clean_medlineplus(raw: str) -> str:
    out = []
    for m in re.finditer(r"<health-condition-summary\b.*?</health-condition-summary>", raw, re.S):
        s = m.group(0)
        name = html.unescape(re.search(r"<name>(.*?)</name>", s, re.S).group(1))
        body = " ".join(re.findall(r"<text-role>description</text-role>\s*<html>(.*?)</html>", s, re.S))
        paras = [" ".join(html.unescape(re.sub(r"<[^>]+>", "", p)).split()) for p in re.split(r"</html:p>|</p>", body)]
        out.append(f"## {name}\n\n" + "\n\n".join(p for p in paras if p))
    return "\n\n".join(out)


def clean_factbook(raw: str) -> str:
    """One country: a heading per section, a line per fact."""
    data = json.loads(raw)
    name = ""
    try:
        name = data["Government"]["Country name"]["conventional short form"]["text"]
    except (KeyError, TypeError):
        pass
    if not name or name.lower() == "none":
        name = "this place"
    plain = lambda s: " ".join(html.unescape(re.sub(r"<[^>]+>", " ", str(s))).split())
    out = []
    for section, fields in data.items():
        if not isinstance(fields, dict):
            continue
        rows = []
        for field, v in fields.items():
            if isinstance(v, dict) and "text" in v:
                rows.append(plain(v["text"]) if field == "Background" else f"- **{field}**: {plain(v['text'])}")
            elif isinstance(v, dict):
                sub = [f"{k}: {plain(x['text'])}" for k, x in v.items() if isinstance(x, dict) and x.get("text")]
                if sub:
                    rows.append(f"- **{field}**: " + "; ".join(sub))
        if rows:
            out.append(f"## {name}: {section}\n\n" + "\n".join(rows))
    return "\n\n".join(out)


def tidy_gutenberg_tex(raw: str) -> str:
    """Macros of the volunteers who typeset old books, which say nothing to a reader."""
    s = re.sub(r"\\DPPageSep\{[^{}]*\}\{[^{}]*\}|\\(?:Pagelabel|PageSep|PG|BookMark|FlushRunningHeads|DPtypo\{[^{}]*\})\{?[^{}\n]*\}?", "", raw)
    s = re.sub(r"\\(?:Chapter|ChapterStar|Chap)\*?(?:\[[^\]]*\])?\{", r"\\chapter{", s)
    s = re.sub(r"\\(?:Section|Sect|Subsection|Paragraph)\*?(?:\[[^\]]*\])?\{", r"\\section{", s)
    s = re.sub(r"\\Item\{([^{}]*)\}", r"\n- \1 ", s)
    s = re.sub(r"\\begin\{(?:Problems|SubProbs|enumerate|itemize|center|quote)\}(?:\[[^\]]*\])?|\\end\{(?:Problems|SubProbs|enumerate|itemize|center|quote)\}", "", s)
    s = re.sub(r"\\item(?:\[([^\]]*)\])?", lambda m: f"\n- {m.group(1) or ''} ", s)
    s = re.sub(r"\\(?:Figure|ResetCols|hfil|hfill|newpage|clearpage|smallskip|medskip|bigskip|qquad|indent)\b(?:\[[^\]]*\])?(?:\{[^{}]*\})*", " ", s)
    return s.replace("×", r"\times ").replace("~", " ")


# ── after the format is read: the marks that are left, and passages not worth teaching ──────

_FENCE = re.compile(r"((?m:^[ \t>]*(?:```|~~~)).*?(?:(?m:^[ \t>]*(?:```|~~~)[ \t]*$)|\Z))", re.S)
_MATH = re.compile(r"\$\$.*?\$\$|\$[^$\n]+\$|\\\(.*?\\\)|\\begin\{(align|equation|gather|eqnarray|aligned|split|cases|array|[bpv]?matrix)\*?\}.*?\\end\{\1\*?\}", re.S)
_DROP_DIRECTIVE = re.compile(r"^[ \t]*(?:```|~~~)(?:figure|image|toctree|bibliography|contents|tableofcontents|grid|button|youtube|mermaid|iframe|glue|tags)\b")
_OPEN_DIRECTIVE = re.compile(r"^[ \t]*(?:```|~~~)(?:note|warning|tip|important|hint|admonition|seealso|dropdown|topic|caution|attention|margin|sidebar)\b[^\n]*\n(?::[\w-]+:[^\n]*\n|---\n.*?---\n)*(.*?)(?:```|~~~)[ \t]*\Z", re.S)
_VIDEO_CODE = re.compile(r"\bIFrame\b|YouTubeVideo|BiliVideo|player\.bilibili|display\(HTML\(|# ?@title (?:Video|Submit|Install)|add_event\(|feedback_prefix")
_NO_LESSON = re.compile(r"(?i)^(?:\d+[.)]?\s*)?(references?|bibliography|acknowledge?ments?|conflicts? of interest|competing interests|funding|original source( article)?|citation|further reading|external links|contents|table of contents|list of (?:figures|tables)|index|about (?:this|the) (?:repo\w*|authors?)|contribut\w+( guidelines)?|licen[sc]e|changelog|see also|useful links|resources|books|author contributions|data availability.*|supplementary.*|glossary|transcriber.*)\W*$")


def _tidy_words(s: str) -> str:
    s = re.sub(r"!!(\^?)(a?)\{([^{}]*)\}", r"\3", s)                         # Open Logic's word tokens: !!{formula}s
    s = re.sub(r"\\(?:olfileid|olpath|oliflabeldef|ollabel|tagtrue|tagfalse|OLEndChapterHook)(?:\{[^{}]*\})*", "", s)
    s = re.sub(r"\\(?:olchapter|olsection|olsubsection)(?:\{\w+\}\{\w+\})?\{([^{}]*)\}", r"\n## \1\n", s)
    s = re.sub(r"\\pounds\s*", "£", s)
    s = re.sub(r"\\(?:lintertext|intertext|rlap|text|mbox)\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"^\[[^\]\n]+\]:\s*\S+.*$", "", s, flags=re.M)               # [name]: url
    s = re.sub(r"\[([^\[\]\n]*)\]\((?:[^()\s]|\([^()\s]*\))+(?:\s+\"[^\"\n]*\")?\)", r"\1", s)
    s = re.sub(r"\[([^\[\]\n]+)\]\[[^\[\]\n]*\]", r"\1", s)
    s = re.sub(r"</?(?:a|div|span|br|center|font|img|p|details|summary|section|figure|figcaption|i|b|em|strong|u|small|kbd|picture|source|table|thead|tbody|tr|td|th|ul|ol|li|h\d|hr|iframe|video|button)\b[^<>\n]*>", "", s, flags=re.I)
    s = re.sub(r":(?:class|meth|func|attr|mod|ref|doc|term|exc|obj|data|py:\w+):`~?([^`<]+?)\s*(?:<[^`>]*>)?`", r"`\1`", s)
    s = re.sub(r"\{(?:class|func|meth|attr|mod|obj|exc|data|py:\w+)\}`~?\.?([^`<]+?)\s*(?:<[^`>]*>)?`", r"`\1`", s)
    s = re.sub(r"(?im)^[ \t]*click here for text recap of (?:the )?video[ \t.]*$", "", s)
    s = re.sub(r"\{(?:ref|doc|numref|term|cite\w*|eq|abbr|download)\}`([^`<]+?)\s*(?:<[^`>]*>)?`", r"\1", s)
    s = s.replace("\\@", "").replace("↑ ", "").replace("\u00a0", " ")
    return html.unescape(s) if re.search(r"&(?:nbsp|amp|lt|gt|quot|mdash|ndash|rsquo|ldquo|rdquo|#\d+);", s) else s


def tidy_text(text: str) -> str:
    """Links become their words, page marks go, code and formulas stay as they are."""
    text = re.sub(r"\\(begin|end)\{DP(\w+\*?)\}", r"\\\1{\2}", text)
    text = re.sub(r"(?s)\\begin\{(align|gather|equation|eqnarray|multline)(\*?)\}(.*?)\\end\{\1\2\}", lambda m: m.group(0) if "$$" in m.group(0) else "\n$$\n\\begin{aligned}" + re.sub(r"\\(?:lintertext|intertext)\{((?:[^{}]|\{[^{}]*\})*)\}", r"\\text{\1}", m.group(3)).strip() + "\\end{aligned}\n$$\n", text) if not re.search(r"\$\$\s*\\begin", text) else text
    out = []
    for i, part in enumerate(_FENCE.split(text)):
        if i % 2:
            if _DROP_DIRECTIVE.match(part) or _VIDEO_CODE.search(part):
                continue
            m = _OPEN_DIRECTIVE.match(part)
            out.append("\n" + _tidy_words(m.group(1)) + "\n" if m else part)
        else:
            at = 0
            for m in _MATH.finditer(part):  # `a<b` in a formula is not a tag
                out += [_tidy_words(part[at : m.start()]), m.group(0).replace("\\@", "")]
                at = m.end()
            out.append(_tidy_words(part[at:]))
    return re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+\n", "\n", "".join(out))).strip()


def worth_teaching(heading: str, text: str) -> bool:
    """False for lists of references, broken markup and tables drawn with spaces."""
    if _NO_LESSON.match(heading.strip()):
        return False
    prose = _FENCE.sub(" ", text)
    fenced = len(text.split()) - len(prose.split())
    prose = _MATH.sub("", prose)
    words = prose.split()
    if len(words) < 25 or fenced > 12 * len(words):
        return False
    if len(re.findall(r"\\[A-Za-z]{2,}|\\begin|!!\{", prose)) > 1:  # markup that a reader cannot make sense of
        return False
    if len(re.findall(r"https?://", prose)) * 12 > len(words):
        return False
    letters = sum(c.isalpha() for c in prose) / max(1, sum(not c.isspace() for c in prose))
    lines = [x for x in prose.splitlines() if x.strip()]
    drawn = sum(bool(re.search(r"\S {3,}\S.* {3,}\S", x)) for x in lines) / max(1, len(lines))
    return letters > 0.66 and drawn < 0.2
