"""Clean open-source textbooks (LaTeX, Markdown, MDX, Jupyter, HTML, plain text),
split them into coherent passages without breaking code/proofs/formulas, and tag
what each passage contains (Section 11.1 of RL_FINETUNING_GUIDE.md).
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Iterable

try:
    from bs4 import BeautifulSoup
except ImportError:  # pragma: no cover - fallback when optional bs4 is absent
    BeautifulSoup = None  # type: ignore[assignment]

from qwen_rl.generator.fetch import strip_gutenberg
from qwen_rl.generator.formats import (
    clean_article_xml,
    clean_factbook,
    clean_gallery_script,
    clean_medlineplus,
    clean_rst,
    looks_like_rst,
    tidy_gutenberg_tex,
    tidy_text,
    worth_teaching,
)
from qwen_rl.provenance import SourceProvenance, is_allowed_source_path, is_green_licence

_TEX_COMMENT = re.compile(r"(?<!\\)%.*$", re.M)
_TEX_BEGIN_DOC = re.compile(r"\\begin\{document\}", re.S)
_TEX_END_DOC = re.compile(r"\\end\{document\}.*", re.S)
_TEX_BIB = re.compile(r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}", re.S)
_TEX_SECTION = re.compile(r"\\(chapter|section|subsection|subsubsection)\*?\{([^{}]+)\}")
_TEX_ENV_PROOF = re.compile(r"\\begin\{(proof|theorem|lemma|proposition|corollary|definition|example)\}", re.I)
_MDX_FRONTMATTER = re.compile(r"\A---\s*\n.*?\n---\s*\n", re.S)
_MDX_IMPORT = re.compile(r"^(?:import|export)\s+.*$", re.M)
_HTML_NAV_TAGS = ("nav", "header", "footer", "script", "style", "aside", "noscript")

_HAS_DISPLAY_MATH = re.compile(r"\$\$.+?\$\$|\\begin\{(?:align|equation|gather|multline)\*?\}", re.S)
_HAS_INLINE_MATH = re.compile(r"(?<!\$)\$(?!\$)[^$\n]{3,}\$(?!\$)")
_HAS_DERIVATION = re.compile(
    r"(?:=|\\approx|\\le|\\ge|\\implies|\\Rightarrow).{0,120}\n.{0,40}(?:=|\\approx|\\le|\\ge|\\implies|\\Rightarrow)"
    r"|\\begin\{align\*?\}|Therefore,|Hence,|Substituting|Differentiating",
    re.S | re.I,
)
_HAS_PROOF = re.compile(r"\b(theorem|lemma|proposition|corollary|proof\.|q\.e\.d\.|inductive step|base case)\b", re.I)
_HAS_DEFINITION = re.compile(r"\b(definition\s*\d*|is defined as|we define|denotes the)\b", re.I)
_HAS_TABLE = re.compile(r"(?m)^\|.+\|\s*\n\|[-: |]+\|")
_HAS_NUMBER_EQ = re.compile(r"\d[\d,]*(?:\.\d+)?\s*(?:\*|×|\\times|\\cdot|\+|/|-)\s*\d[\d,]*(?:\.\d+)?\s*=\s*\d")
_HAS_CODE = re.compile(r"(?m)^[ \t]*(?:```|~~~)\w*")
_HAS_PYTHON = re.compile(r"(?m)^[ \t]*(?:```|~~~)(?:python|py|python3)\b", re.I)
_HAS_FIGURE_REF = re.compile(r"\b(?:figure|fig\.|diagram|plot|graph|chart)\s*\d*", re.I)

# The 20 subjects of RL_TASK_CATALOGUE.md Section 2.1, and six more so that no large field of knowledge is missing
CANONICAL_SUBJECTS: tuple[str, ...] = (
    "arithmetic_school_maths",
    "calculus_analysis",
    "linear_algebra",
    "probability_statistics",
    "proof_discrete_maths",
    "physics",
    "chemistry",
    "biology",
    "medicine_health",
    "earth_environment",
    "programming_algorithms",
    "systems_engineering",
    "machine_learning_ai",
    "economics_finance",
    "history_politics",
    "law_ethics",
    "language_literature_writing",
    "psychology_social_science",
    "art_music_design",
    "practical_skills",
    "astronomy_space",
    "engineering_physical",
    "business_accounting",
    "philosophy_reasoning",
    "geography_places",
    "agriculture_food",
)

# 14 canonical content kinds from RL_TASK_CATALOGUE.md Section 2.3
CONTENT_KINDS: tuple[str, ...] = (
    "definition",
    "theorem_or_law",
    "derivation",
    "formula",
    "algorithm",
    "mechanism_or_process",
    "code",
    "experiment_or_study",
    "data_table_or_chart",
    "comparison",
    "argument_or_interpretation",
    "historical_event",
    "procedure",
    "misconception",
)

_SUBJECT_ALIASES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"astronom|cosmolog|space science|planet", re.I), "astronomy_space"),
    (re.compile(r"mechanical eng|civil eng|electrical eng|physical eng|materials science", re.I), "engineering_physical"),
    (re.compile(r"accounting|bookkeep|business|management|marketing", re.I), "business_accounting"),
    (re.compile(r"philosoph|critical thinking|reasoning skills", re.I), "philosophy_reasoning"),
    (re.compile(r"geograph|\bplaces\b", re.I), "geography_places"),
    (re.compile(r"agricultur|farming|food science|nutrition", re.I), "agriculture_food"),
    (re.compile(r"school math|arithmetic|algebra\b(?!.*linear)", re.I), "arithmetic_school_maths"),
    (re.compile(r"calc|analysis|differential|integral", re.I), "calculus_analysis"),
    (re.compile(r"linear algebra|matrix|matrices|vector space", re.I), "linear_algebra"),
    (re.compile(r"probab|statist|martingale|bayes|stochastic", re.I), "probability_statistics"),
    (re.compile(r"proof|lean|discrete|topology|category theory|logic|combinator", re.I), "proof_discrete_maths"),
    (re.compile(r"physic|quantum|relativity|mechanics|optics|thermo", re.I), "physics"),
    (re.compile(r"chem|candle|molecul|reaction|acid", re.I), "chemistry"),
    (re.compile(r"bio|genetic|cell|enzyme|evolution|ecology", re.I), "biology"),
    (re.compile(r"medicin|health|clinic|patient|drug|pharma|epidemiol", re.I), "medicine_health"),
    (re.compile(r"earth|climate|geolog|environment|atmos|ocean", re.I), "earth_environment"),
    (re.compile(r"python|rust|program|algorithm|data structure|computer science|\bcs\b", re.I), "programming_algorithms"),
    (re.compile(r"system|distribut|raft|network|compiler|hardware|engineer|operating", re.I), "systems_engineering"),
    (re.compile(r"machine learning|\bml\b|\bai\b|llm|transformer|reinforcement|diffusion|speech|audio|neural", re.I), "machine_learning_ai"),
    (re.compile(r"econ|financ|market|supply|demand|tax|price|macro|micro", re.I), "economics_finance"),
    (re.compile(r"histor|politic|war|empire|government|treaty", re.I), "history_politics"),
    (re.compile(r"\blaw\b|legal|ethic|contract|jurisdiction|constitution", re.I), "law_ethics"),
    (re.compile(r"writ|literat|language|grammar|style|poem|poetry|rhetoric", re.I), "language_literature_writing"),
    (re.compile(r"psycholog|social|sociolog|cognit|behaviour|behavior|survey", re.I), "psychology_social_science"),
    (re.compile(r"\bart\b|music|design|harmony|rhythm|color|colour|typography", re.I), "art_music_design"),
    (re.compile(r"practical|cook|trade|sport|study skill|safety|workshop", re.I), "practical_skills"),
]


def normalize_subject(raw_subject: str) -> str:
    """Map free-form subject strings onto the 26 canonical Catalogue §2.1 subjects."""
    s = (raw_subject or "").strip()
    if s in CANONICAL_SUBJECTS:
        return s
    for pat, canon in _SUBJECT_ALIASES:
        if pat.search(s):
            return canon
    return s.lower().replace(" ", "_") or "general"


def classify_content_kind(text: str, tags: list[str] | None = None) -> str:
    """Classify a passage into one of the 14 canonical content kinds (Catalogue §2.3)."""
    t = text or ""
    low = t.lower()
    tg = set(tags or tag_passage(t))
    if "derivation" in tg:
        return "derivation"
    if "proof" in tg:
        return "theorem_or_law"
    if "table" in tg:
        return "data_table_or_chart"
    if "python" in tg or "code" in tg:
        return "algorithm" if re.search(r"\b(algorithm|o\(|complexity|loop|recursion|search|sort)\b", low) else "code"
    if "formula" in tg:
        return "formula"
    if "definition" in tg:
        return "definition"
    if re.search(r"\b(misconception|common mistake|people often think|wrongly assume)\b", low):
        return "misconception"
    if re.search(r"\b(experiment|trial|control group|participants|sample size|p-value|study)\b", low):
        return "experiment_or_study"
    if re.search(r"\b(compare|comparison|versus|\bvs\.?\b|unlike|whereas|trade-?off)\b", low):
        return "comparison"
    if re.search(r"\b(step 1|checkpoint|safety|caution|warning|procedure|first,.*then)\b", low):
        return "procedure"
    if re.search(r"\b(century|treaty|war|empire|revolution|in 1[789]\d\d|in 20[012]\d)\b", low):
        return "historical_event"
    if re.search(r"\b(argue|argument|objection|interpretation|claim|evidence)\b", low):
        return "argument_or_interpretation"
    return "mechanism_or_process"


@dataclass
class Passage:
    passage_id: str
    heading: str
    text: str
    words: int
    tags: list[str]
    source: SourceProvenance
    section_index: int = 0
    content_kind: str = "mechanism_or_process"
    canonical_subject: str = "general"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passage_id": self.passage_id,
            "heading": self.heading,
            "text": self.text,
            "words": self.words,
            "tags": self.tags,
            "content_kind": self.content_kind,
            "canonical_subject": self.canonical_subject,
            "source": self.source.to_dict(),
            "section_index": self.section_index,
            "metadata": self.metadata,
        }


def clean_latex(raw: str) -> str:
    """Convert LaTeX source into clean Markdown-like text preserving formulas and structure."""
    text = raw or ""
    m = _TEX_BEGIN_DOC.search(text)
    if m:
        text = text[m.end():]
    text = _TEX_END_DOC.sub("", text)
    text = _TEX_BIB.sub("", text)
    text = _TEX_COMMENT.sub("", text)
    # Remove non-content commands
    text = re.sub(r"\\(?:label|index|pageref|vspace|hspace|noindent|centering|maketitle|tableofcontents)\*?(?:\[[^\]]*\])?(?:\{[^{}]*\})?", "", text)
    text = re.sub(r"\\(?:cite|citep|citet|ref|eqref)\{([^{}]+)\}", r"[\1]", text)
    text = re.sub(r"\\footnote\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}", "", text)
    # Map section headings to Markdown headings
    level_map = {"chapter": "#", "section": "##", "subsection": "###", "subsubsection": "####"}
    text = _TEX_SECTION.sub(lambda m: f"\n\n{level_map[m.group(1)]} {m.group(2).strip()}\n\n", text)
    # Convert display math environments to $$ ... $$
    for env in ("equation", "equation*", "align", "align*", "gather", "gather*"):
        esc = re.escape(env)
        text = re.sub(
            rf"\\begin\{{{esc}\}}(.*?)\\end\{{{esc}\}}",
            lambda m: "\n$$\n" + m.group(1).strip() + "\n$$\n",
            text,
            flags=re.S,
        )
    text = re.sub(r"\\\[(.*?)\\\]", lambda m: "\n$$\n" + m.group(1).strip() + "\n$$\n", text, flags=re.S)
    text = re.sub(r"\\\((.*?)\\\)", lambda m: "$" + m.group(1).strip() + "$", text, flags=re.S)
    # Convert verbatim/lstlisting to fenced code
    text = re.sub(
        r"\\begin\{(?:verbatim|lstlisting)\}(?:\[[^\]]*\])?(.*?)\\end\{(?:verbatim|lstlisting)\}",
        lambda m: "\n```\n" + m.group(1).strip("\n") + "\n```\n",
        text,
        flags=re.S,
    )
    # Unwrap simple formatting commands
    for cmd, wrap in (("textbf", "**"), ("emph", "*"), ("textit", "*"), ("texttt", "`")):
        text = re.sub(rf"\\{cmd}\{{([^{{}}]*)\}}", rf"{wrap}\1{wrap}", text)
    # Strip figures/images (Rule 8: text, formulas, code only)
    text = re.sub(r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}", "", text, flags=re.S)
    text = re.sub(r"\\includegraphics(?:\[[^\]]*\])?\{[^{}]*\}", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_notebook(raw: str) -> str:
    """Extract markdown and code cells from a Jupyter notebook, dropping large output blobs/images."""
    nb = json.loads(raw)
    lang = (nb.get("metadata", {}).get("kernelspec", {}).get("language") or "python").lower()
    parts: list[str] = []
    for cell in nb.get("cells") or []:
        ctype = cell.get("cell_type")
        src = "".join(cell.get("source") or []).strip()
        if not src:
            continue
        if ctype == "markdown":
            # Strip embedded images / data URIs
            src = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", src)
            parts.append(src)
        elif ctype == "code":
            # Drop shell/magic noise lines
            code_lines = [l for l in src.splitlines() if not l.lstrip().startswith(("!", "%"))]
            code = "\n".join(code_lines).strip()
            if code:
                parts.append(f"```{lang}\n{code}\n```")
    return "\n\n".join(parts).strip()


def clean_markdown(raw: str) -> str:
    """Clean Markdown / MDX: drop frontmatter, JS imports, images, and HTML nav cruft."""
    front = _MDX_FRONTMATTER.match(raw or "")
    title = re.search(r"(?m)^title:\s*[\"']?(.+?)[\"']?\s*$", front.group(0)) if front else None
    text = _MDX_FRONTMATTER.sub("", raw or "")
    if title and not re.match(r"\s*#\s", text):
        text = f"# {title.group(1)}\n\n{text}"
    # import and export lines are JavaScript only outside code
    text = "".join(part if i % 2 else _MDX_IMPORT.sub("", part) for i, part in enumerate(re.split(r"((?m:^[ \t]*(?:```|~~~)).*?(?m:^[ \t]*(?:```|~~~)[ \t]*$))", text, flags=re.S)))
    text = re.sub(r"(?m)^\s*:{3,}.*$|^\s*\{:[^}]*\}\s*$|^\(\w[\w-]*\)=\s*$|^>\s*\{:[^}]*\}\s*$", "", text)  # marks of the site builders
    text = re.sub(r"\{\{[<%].*?[%>]\}\}|\{%.*?%\}|<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"(?m)^([ \t]*(?:```|~~~))\s*\{(\w[\w-]*)[^}\n]*\}.*$", r"\1\2", text)  # ```{r, echo=FALSE}
    text = re.sub(r"(?m)^(#{1,6} .*?)\s*\{#?[^}\n]*\}\s*$", r"\1", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", text)
    text = re.sub(r"<img\b[^>]*>", "", text, flags=re.I)
    text = re.sub(r"<(?:Youtube|Tip|FrameworkSwitchCourse|CourseFloatingBanner)[^>]*/?>", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _clean_html_stdlib(raw: str) -> str:
    """Minimal stdlib HTML fallback used only if BeautifulSoup4 is not installed."""
    class _Extractor(HTMLParser):
        def __init__(self):
            super().__init__()
            self.skip_depth = 0
            self.tag_stack: list[str] = []
            self.blocks: list[str] = []
            self.buf: list[str] = []

        def handle_starttag(self, tag: str, attrs):
            t = tag.lower()
            if t in _HTML_NAV_TAGS:
                self.skip_depth += 1
                return
            if self.skip_depth:
                return
            if t in ("h1", "h2", "h3", "h4", "p", "pre", "li"):
                self._flush()
                self.tag_stack.append(t)

        def handle_endtag(self, tag: str):
            t = tag.lower()
            if t in _HTML_NAV_TAGS and self.skip_depth:
                self.skip_depth -= 1
                return
            if self.skip_depth:
                return
            if self.tag_stack and self.tag_stack[-1] == t:
                self._flush()
                self.tag_stack.pop()

        def handle_data(self, data: str):
            if not self.skip_depth and self.tag_stack:
                self.buf.append(data)

        def _flush(self):
            if not self.tag_stack or not self.buf:
                self.buf = []
                return
            t = self.tag_stack[-1]
            txt = "".join(self.buf)
            self.buf = []
            if t == "pre":
                if txt.strip():
                    self.blocks.append(f"```\n{txt.strip(chr(10))}\n```")
            else:
                norm = " ".join(txt.split())
                if not norm:
                    return
                if t in ("h1", "h2", "h3", "h4"):
                    self.blocks.append(f"{'#' * int(t[1])} {norm}")
                elif t == "li":
                    self.blocks.append(f"- {norm}")
                else:
                    self.blocks.append(norm)

    p = _Extractor()
    p.feed(raw or "")
    p._flush()
    return "\n\n".join(p.blocks).strip()


def clean_html(raw: str) -> str:
    """Extract readable headings, paragraphs, code blocks, and math from web textbook HTML."""
    if BeautifulSoup is None:
        return _clean_html_stdlib(raw)
    soup = BeautifulSoup(raw or "", "html.parser")
    for tag in soup.select(",".join(_HTML_NAV_TAGS)):
        tag.decompose()
    for tag in soup.select("img, section.exercises, .practice, .reference-list, .references"):
        tag.decompose()
    for node in soup.find_all(string=re.compile(r"^\s*\\\[.*\\\]\s*$", re.S)):  # a formula that stands alone, outside any paragraph
        if not node.find_parent(["p", "li", "td", "th", "pre", "h1", "h2", "h3", "h4"]):
            node.wrap(soup.new_tag("p"))
    root = soup.find("main") or soup.find("article") or soup.body or soup
    out: list[str] = []
    for el in root.find_all(["h1", "h2", "h3", "h4", "p", "pre", "ul", "ol", "table", "blockquote"]):
        if el.find_parent(["pre", "table"]):
            continue
        name = el.name
        if name in ("h1", "h2", "h3", "h4"):
            lvl = "#" * int(name[1])
            out.append(f"{lvl} {' '.join(el.get_text(' ', strip=True).split())}")
        elif name == "pre":
            code = el.get_text("\n", strip=False).strip("\n")
            if code.strip():
                out.append(f"```\n{code}\n```")
        elif name in ("ul", "ol"):
            items = [f"- {' '.join(li.get_text(' ', strip=True).split())}" for li in el.find_all("li", recursive=False)]
            if items:
                out.append("\n".join(items))
        elif name == "table":
            rows = []
            for tr in el.find_all("tr"):
                cells = [" ".join(c.get_text(" ", strip=True).split()) for c in tr.find_all(["th", "td"])]
                if cells:
                    rows.append("| " + " | ".join(cells) + " |")
            if len(rows) >= 2:
                cols = rows[0].count("|") - 1
                rows.insert(1, "| " + " | ".join(["---"] * max(cols, 1)) + " |")
                out.append("\n".join(rows))
        else:
            txt = " ".join(el.get_text(" ", strip=True).split())
            if txt:
                out.append(txt)
    text = "\n\n".join(out)
    text = re.sub(r"(?m)^(?:- )?Download PDF\s*$", "", text)
    text = re.sub(r"\n\n(?:\[?1\]?[.\s]*↑|References\n|#+ References).*\Z", "", text, flags=re.S)
    text = re.sub(r"\\\[(.*?)\\\]", lambda m: "\n$$\n" + m.group(1).strip() + "\n$$\n", text, flags=re.S)
    text = re.sub(r"\\\((.*?)\\\)", lambda m: "$" + m.group(1).strip() + "$", text, flags=re.S)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def clean_plain_text(raw: str) -> str:
    text = strip_gutenberg(raw or "")
    # Turn ALL-CAPS chapter headers into Markdown headings
    text = re.sub(r"(?m)^(CHAPTER\s+[IVXLCDM\d]+[.:—\- ]*.*)$", r"## \1", text)
    text = re.sub(r"(?m)^(LECTURE\s+[IVXLCDM\d]+[.:—\- ]*.*)$", r"## \1", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_file(path: Path) -> str:
    return tidy_text(_read_format(path))


def _read_format(path: Path) -> str:
    ext = path.suffix.lower()
    raw = path.read_text(encoding="utf-8", errors="ignore")
    if ext == ".tex":
        return clean_latex(tidy_gutenberg_tex(raw) if "gutenberg" in path.parts else raw)
    if ext == ".xml":
        return clean_medlineplus(raw) if "<health-condition-summary" in raw else clean_article_xml(raw)
    if ext == ".json":
        return clean_factbook(raw)
    if ext == ".rst" or (ext == ".txt" and looks_like_rst(raw)):
        return clean_rst(raw)
    if ext == ".py" and re.search(r"(?m)^(#{20,}|# %%)", raw):
        return clean_gallery_script(raw)
    if ext == ".ipynb":
        return clean_notebook(raw)
    if ext in (".md", ".mdx", ".rmd", ".qmd"):
        return clean_markdown(raw)
    if ext in (".html", ".htm"):
        return clean_html(raw)
    if ext == ".lean":
        return f"```lean\n{raw.strip()}\n```"
    if ext == ".py":
        return f"```python\n{raw.strip()}\n```"
    return clean_plain_text(raw)


def cut_passages(text: str, *, min_words: int = 80, max_words: int = 1800) -> list[tuple[str, str]]:
    """Split cleaned text at Markdown headings without ever breaking inside a code
    fence, a display-math $$ block, or a LaTeX proof environment."""
    sections: list[tuple[str, list[str]]] = []
    cur_heading = "Introduction"
    cur_lines: list[str] = []
    in_fence = False
    fence_char = ""
    in_math = False
    proof_depth = 0

    for line in (text or "").splitlines():
        stripped = line.strip()
        if not in_math and re.match(r"^(`{3,}|~{3,})", stripped):
            ch = stripped[0]
            if not in_fence:
                in_fence, fence_char = True, ch
            elif ch == fence_char and stripped == ch * len(stripped):
                in_fence, fence_char = False, ""
        elif not in_fence and stripped == "$$":
            in_math = not in_math
        elif not in_fence and not in_math:
            if _TEX_ENV_PROOF.search(stripped):
                proof_depth += 1
            if re.search(r"\\end\{(?:proof|theorem|lemma|proposition|corollary|definition|example)\}", stripped, re.I):
                proof_depth = max(0, proof_depth - 1)

        is_heading = (not in_fence and not in_math and proof_depth == 0
                      and bool(re.match(r"^#{1,4}\s+\S", line)))
        if is_heading:
            if cur_lines:
                sections.append((cur_heading, cur_lines))
            cur_heading = re.sub(r"^#{1,4}\s+", "", line).strip()
            cur_lines = [line]
        else:
            cur_lines.append(line)
    if cur_lines:
        sections.append((cur_heading, cur_lines))

    # Merge tiny headings or split over-long sections on safe paragraph breaks
    out: list[tuple[str, str]] = []
    for heading, lines in sections:
        body = "\n".join(lines).strip()
        words = len(body.split())
        if words < min_words:
            continue
        if words <= max_words:
            out.append((heading, body))
            continue
        # Safe paragraph split (never inside fence or $$)
        chunk: list[str] = []
        chunk_w = 0
        f_on, m_on = False, False
        part_idx = 1
        for line in lines:
            st = line.strip()
            if not m_on and re.match(r"^(`{3,}|~{3,})", st):
                f_on = not f_on
            elif not f_on and st == "$$":
                m_on = not m_on
            chunk.append(line)
            chunk_w += len(line.split())
            if not f_on and not m_on and st == "" and chunk_w >= int(max_words * 0.75):
                text_piece = "\n".join(chunk).strip()
                if len(text_piece.split()) >= min_words:
                    out.append((f"{heading} (part {part_idx})", text_piece))
                    part_idx += 1
                chunk, chunk_w = [], 0
        if chunk:
            text_piece = "\n".join(chunk).strip()
            if len(text_piece.split()) >= min_words:
                lbl = f"{heading} (part {part_idx})" if part_idx > 1 else heading
                out.append((lbl, text_piece))
    return out


def tag_passage(text: str) -> list[str]:
    """Tag what a passage holds so jobs only match passages that suit them."""
    tags: list[str] = []
    if _HAS_DISPLAY_MATH.search(text) or len(_HAS_INLINE_MATH.findall(text)) >= 3:
        tags.append("formula")
    if _HAS_DERIVATION.search(text) and ("formula" in tags or "$" in text):
        tags.append("derivation")
    if _HAS_NUMBER_EQ.search(text) or len(re.findall(r"\b\d+(?:\.\d+)?\b", text)) >= 8:
        tags.append("numbers")
    if _HAS_CODE.search(text):
        tags.append("code")
    if _HAS_PYTHON.search(text):
        tags.append("python")
    if _HAS_PROOF.search(text):
        tags.append("proof")
    if _HAS_DEFINITION.search(text):
        tags.append("definition")
    if _HAS_TABLE.search(text):
        tags.append("table")
    if _HAS_FIGURE_REF.search(text):
        tags.append("visual_opportunity")
    if not tags:
        tags.append("prose")
    return tags


def load_passages_from_sources(
    sources_dir: str | Path,
    *,
    min_words: int = 80,
    max_words: int = 1800,
    max_passages_per_book: int = 300,
) -> list[Passage]:
    """Walk GREEN source folders, enforce licence & path blocks, and yield clean tagged Passages."""
    root = Path(sources_dir)
    passages: list[Passage] = []
    if not root.exists():
        return passages

    prov_files = sorted(root.rglob("_provenance.json"))
    for pf in prov_files:
        book_dir = pf.parent
        ok_path, _ = is_allowed_source_path(book_dir)
        if not ok_path:
            continue
        meta = json.loads(pf.read_text(encoding="utf-8"))
        ok_lic, _ = is_green_licence(meta.get("licence", ""))
        if not ok_lic:
            continue
        globs = meta.get("include_globs") or ["**/*.md", "**/*.tex", "**/*.ipynb", "**/*.txt"]
        files: list[Path] = []
        seen_f: set[Path] = set()
        for pat in globs:
            for f in sorted(book_dir.glob(pat)):
                if f.is_file() and f not in seen_f and not f.name.startswith("_"):
                    seen_f.add(f)
                    files.append(f)

        book_count = 0
        # Chapters of one book may sit in several folders, so the folder is part of the passage's name.
        name = meta["book_id"] if book_dir.name == meta["book_id"] or book_dir.parent == root else f"{meta['book_id']}/{book_dir.name}"
        for f in files:
            if book_count >= max_passages_per_book:
                break
            try:
                cleaned = clean_file(f)
            except (ValueError, KeyError, ET.ParseError):  # one broken file must not stop the build
                continue
            if not cleaned:
                continue
            rel = str(f.relative_to(book_dir))
            for idx, (heading, body) in enumerate(cut_passages(cleaned, min_words=min_words, max_words=max_words)):
                if book_count >= max_passages_per_book:
                    break
                if not worth_teaching(heading, body):
                    continue
                prov = SourceProvenance(
                    book_id=meta["book_id"],
                    title=meta["title"],
                    author=meta["author"],
                    url=meta["url"],
                    licence=meta["licence"],
                    version=str(meta.get("version") or "unknown"),
                    subject=meta.get("subject", "general"),
                    level=meta.get("level", "undergraduate"),
                    passage_ref=f"{rel} :: {heading}",
                    changed=True,
                    year=str(meta.get("year") or ""),
                )
                pid = f"{name}::{book_count:04d}"
                ptags = tag_passage(body)
                passages.append(Passage(
                    passage_id=pid,
                    heading=heading,
                    text=body,
                    words=len(body.split()),
                    tags=ptags,
                    source=prov,
                    section_index=idx,
                    content_kind=classify_content_kind(body, ptags),
                    canonical_subject=normalize_subject(prov.subject),
                ))
                book_count += 1
    return passages


def passages_from_documents(docs: Iterable[dict[str, Any]]) -> list[Passage]:
    """Build Passages directly from in-memory dicts (used for tests and synthetic smoke fixtures)."""
    out: list[Passage] = []
    for d in docs:
        ok_lic, why = is_green_licence(d.get("licence", ""))
        if not ok_lic:
            raise ValueError(f"Refusing non-GREEN document {d.get('book_id')}: {why}")
        text = d["text"]
        for idx, (heading, body) in enumerate(cut_passages(text, min_words=30, max_words=1800)):
            prov = SourceProvenance(
                book_id=d["book_id"],
                title=d["title"],
                author=d["author"],
                url=d["url"],
                licence=d["licence"],
                version=d.get("version", "1.0"),
                subject=d.get("subject", "general"),
                level=d.get("level", "undergraduate"),
                passage_ref=heading,
                changed=True,
            )
            ptags = tag_passage(body)
            out.append(Passage(
                passage_id=f"{d['book_id']}::{idx:04d}",
                heading=heading,
                text=body,
                words=len(body.split()),
                tags=ptags,
                source=prov,
                section_index=idx,
                content_kind=classify_content_kind(body, ptags),
                canonical_subject=normalize_subject(prov.subject),
            ))
    return out
