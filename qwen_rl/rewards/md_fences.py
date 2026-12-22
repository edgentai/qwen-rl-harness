"""Fenced code block parser (vendored from ai-tutor-v2 backend/app/utils/md_fences.py)."""

from __future__ import annotations

import re
from dataclasses import dataclass

PYTHON = frozenset({"python", "py", "python3"})
CODE_LANGS = frozenset({
    "python", "py", "python3", "javascript", "js", "ts", "typescript",
    "rust", "go", "c", "cpp", "c++", "java", "sql", "bash", "sh", "shell", "lean", "r",
})

_OPEN = re.compile(r"(?P<indent>[ \t]*)(?P<fence>`{3,}|~{3,})(?P<info>[^\n]*)")


@dataclass(frozen=True)
class Block:
    start: int
    end: int
    info: str
    code: str
    closed: bool

    @property
    def lang(self) -> str:
        return (self.info.split() or [""])[0].lower()


def blocks(text: str) -> list[Block]:
    text = text or ""
    found, pos, cur = [], 0, None
    for line in text.splitlines(keepends=True):
        bare = line.rstrip("\r\n")
        if cur is None:
            m = _OPEN.fullmatch(bare)
            if m and not (m["fence"][0] == "`" and "`" in m["info"]):
                cur = (pos, m["indent"], m["fence"], m["info"].strip(), [])
        else:
            start, indent, fence, info, body = cur
            mark = bare.strip()
            if len(mark) >= len(fence) and mark == fence[0] * len(mark):
                found.append(Block(start, pos + len(bare), info, _dedent(body, len(indent)), True))
                cur = None
            else:
                body.append(line)
        pos += len(line)
    if cur is not None:
        start, indent, fence, info, body = cur
        found.append(Block(start, len(text), info, _dedent(body, len(indent)), False))
    return found


def _dedent(lines: list[str], width: int) -> str:
    if not width:
        return "".join(lines)
    out = []
    for line in lines:
        lead = len(line) - len(line.lstrip(" \t"))
        out.append(line[min(lead, width):])
    return "".join(out)


def code_blocks(text: str, langs=None) -> list[str]:
    return [b.code for b in blocks(text) if langs is None or b.lang in langs]


def python_blocks(text: str) -> list[str]:
    out = []
    for block in code_blocks(text, PYTHON):
        lines = [l for l in block.split("\n") if not l.lstrip().startswith(("!", "%"))]
        code = "\n".join(lines).strip()
        if code:
            out.append(code)
    return out


def strip(text: str, repl: str = " ", langs=None) -> str:
    text = text or ""
    out, last = [], 0
    for b in blocks(text):
        if langs is not None and b.lang not in langs:
            continue
        out += [text[last:b.start], repl]
        last = b.end
    return "".join(out) + text[last:]


def unclosed(text: str) -> bool:
    return any(not b.closed for b in blocks(text))
