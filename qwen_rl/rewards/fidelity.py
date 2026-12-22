"""Fidelity, prose counting, and book-preservation checks (vendored from ai-tutor-v2 + score.py fixes)."""

from __future__ import annotations

import re

from qwen_rl.rewards import md_fences

NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])(-?\d[\d,]*(?:\.\d+)?(?:e[+-]?\d+)?)(?![A-Za-z0-9_])", re.I)
LABEL_BEFORE_RE = re.compile(r"(?i)(?:chapter|section|sec\.?|part|step|fig\.?|figure|table|eq\.?|line|p)\s*[-#:]?\s*$")

# Fixed from score.py (Section 13.5): "looks like a" is ordinary prose, not an analogy.
ANALOGY_RE = re.compile(r"(?i)\b(imagine|picture this|think of (?:it|this|an?) .{0,40}?\bas\b|analogy|metaphor)\b")
FIGURE_RE = re.compile(r"(?i)\b(imagine|think of|like an?|as if|picture this|analogy|metaphor)\b")


def flat(text: str) -> str:
    return " ".join((text or "").split())


def tight(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


def plain_for_fidelity(s: str) -> str:
    """Ignore prose words inside \\text{...} and blockquote '>' prefixes (fixes 11/24 false failures)."""
    return re.sub(r"\\text\{[^{}]*\}", r"\\text{}", re.sub(r"(?m)^\s*>\s?", "", s or ""))


def owed_without_analogies(source: str) -> str:
    """What a no-analogy rewrite must keep: the source minus analogy-only prose sentences."""
    keep, fence = [], False
    for line in (source or "").splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            fence = not fence
        if fence or "$$" in line or not FIGURE_RE.search(line):
            keep.append(line)
        else:
            kept_sents = [x for x in re.split(r"(?<=[.!?])\s+", line) if not FIGURE_RE.search(x) or "$" in x or "`" in x]
            keep.append(" ".join(kept_sents))
    return "\n".join(keep)


def prose_word_count(text: str) -> int:
    """Count prose words excluding code fences and inline/display math."""
    no_code = md_fences.strip(text or "", repl=" ")
    no_disp = re.sub(r"\$\$.+?\$\$", " ", no_code, flags=re.S)
    no_math = re.sub(r"\$[^$\n]+?\$", " ", no_disp)
    return len(no_math.split())


def extract_numbers(text: str) -> set[str]:
    out: set[str] = set()
    for m in NUMBER_RE.finditer(text or ""):
        n = m.group(1).replace(",", "")
        out.add(n)
        try:
            out.add(repr(float(n)))
        except ValueError:
            pass
    return out


def lost_from_book(source_body: str, candidate: str) -> list[str]:
    """Return code blocks, formulas, and significant numbers present in source_body but missing in candidate."""
    whole, whole_tight = flat(candidate), tight(candidate)
    out: list[str] = []
    for block in md_fences.code_blocks(source_body, md_fences.CODE_LANGS):
        if block.strip() and flat(block) not in whole:
            first = block.strip().splitlines()[0][:60]
            out.append(f"code block `{first}`")
    prose = md_fences.strip(source_body)
    display = re.findall(r"\$\$(.+?)\$\$", prose, re.S)
    rest = re.sub(r"\$\$.+?\$\$", " ", prose, flags=re.S)
    inline = [f for f in re.findall(r"\$([^$\n]+?)\$", rest) if len(f.strip()) >= 6]
    formulas = list({tight(f): f for f in display + inline if tight(f) and tight(f) not in whole_tight}.values())
    out += [f"formula ${' '.join(f.split())[:80]}$" for f in formulas[:6]]
    have = extract_numbers(candidate)
    plain = re.sub(r"\$[^$\n]+?\$", " ", rest)
    missing: list[str] = []
    for m in NUMBER_RE.finditer(plain):
        raw = m.group(1).rstrip(",")
        n = raw.replace(",", "")
        if len(n.lstrip("-")) < 2 and "." not in n:
            continue
        if LABEL_BEFORE_RE.search(plain[max(0, m.start() - 12):m.start()]):
            continue
        try:
            found = n in have or repr(float(n)) in have
        except ValueError:
            found = n in have
        if not found and raw not in missing:
            missing.append(raw)
    if missing:
        out.append("numbers " + ", ".join(missing[:15]) + (" …" if len(missing) > 15 else ""))
    return out
