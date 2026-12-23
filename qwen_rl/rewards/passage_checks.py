"""Checks for the jobs in generator/jobs/from_passages.py."""

from __future__ import annotations

import html
import json
import re
from typing import Any

from qwen_rl.generator.jobs.from_passages import EXACT_PASSAGE_FORMS, TEACHING_ASKS
from qwen_rl.rewards.computed_checks import _UNSAYABLE, Verdict, _bad_json, check_html_structure
from qwen_rl.rewards.problem_checks import _FILLER, _beats, _items, _lint

EXACT = frozenset(j for forms in EXACT_PASSAGE_FORMS.values() for j in forms)
CHOICES = EXACT - {"html_repair", "board_timeline"}
BOARDS = frozenset(a.job for a in TEACHING_ASKS if a.board)
PROSE = frozenset(a.job for a in TEACHING_ASKS if not a.board)
JOBS = EXACT | BOARDS | PROSE


def correct_html(blocks: list[Any]) -> str:
    def esc(t: str) -> str:
        return html.escape(t, quote=False)

    out = []
    for i, (kind, src) in enumerate(blocks, 1):
        s = f'data-section="s{i}"'
        if kind == "code":
            out.append(f"<pre {s}><code>{esc(src)}</code></pre>")
        elif kind == "formula":
            out.append(f'<div class="formula" {s}>$${esc(src)}$$</div>')
        elif kind == "table":
            out.append(f"<table {s}>" + "".join("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in r) + "</tr>" for r in src) + "</table>")
        elif kind == "list":
            out.append(f"<ul {s}>" + "".join(f"<li>{esc(x)}</li>" for x in src) + "</ul>")
        else:
            out.append(f"<p {s}>{esc(src)}</p>")
    return "\n".join(out)


def check_choice(h: dict[str, Any], data: Any) -> Verdict:
    if not isinstance(data, dict):
        return _bad_json()
    (key, want), = h["answer"].items()
    got = re.sub(r"[^A-Za-z0-9]", "", str(data.get(key) or "")).upper()
    if got == str(want):
        return True, 1.0, "ok", []
    share = 0.0
    if key == "order" and sorted(got) == sorted(want):  # pairs in the right order
        pairs = [(a, b) for i, a in enumerate(want) for b in want[i + 1:]]
        share = sum(got.index(a) < got.index(b) for a, b in pairs) / len(pairs) / 2
    return False, share, f"answered {got[:8] or 'nothing'}", ["wrong_order"]


def check_timeline(h: dict[str, Any], data: Any) -> Verdict:
    beats, bad = _beats(data, 2, 6)
    if bad:
        return bad
    flow = max((str(d["flow"]) for d in _items(beats) if d.get("flow")), key=len, default="")
    boxes = dict(re.findall(r"(\w+)\s*[\[({]+\"?([^\])}\"]+)", flow))
    links = re.findall(r"(\w+)\s*(?:[\[({]+[^\])}]*[\])}]+)?\s*-+>\s*(?:\|[^|]*\|)?\s*(?=(\w+))", flow)
    after = dict(links)
    node = next((a for a, _ in links if a not in {b for _, b in links}), None)
    chain: list[str] = []
    while node and len(chain) < 20:
        chain.append(boxes.get(node, ""))
        node = after.get(node)
    events = {y: s.lower() for y, s in h["events"]}
    years = []
    for label in chain:
        m = re.search(r"\b(\d{4})\b", label)
        if not m or int(m[1]) not in events:
            return False, 0.2, f"no dated event of the passage in the box {label[:30]!r}", ["hallucinated_unstated_fact"]
        words = [w[:5] for w in re.findall(r"[a-z]{4,}", label.lower())]
        if not any(w in events[int(m[1])] for w in words):
            return False, 0.3, f"the passage says something else about {m[1]}", ["hallucinated_unstated_fact"]
        years.append(int(m[1]))
    if len(years) < h["need"]:
        return False, 0.2, f"{len(years)} events in one chain, {h['need']} wanted", ["wrong_order"]
    if years != sorted(years):
        return False, 0.3, "the events are not in order of time", ["wrong_order"]
    return _lint(data) or (True, 1.0, "ok", [])


def check_teaching(h: dict[str, Any], text: str) -> Verdict:
    """Faults code can see. The judge decides whether it is good teaching."""
    n = len(re.findall(r"[A-Za-z']+", text or ""))
    if n < 0.8 * h["lo"]:
        return False, 0.0, f"{n} words, at least {h['lo']} wanted", ["under_length_limit"]
    if n > 1.25 * h["hi"]:
        return False, 0.0, f"{n} words, at most {h['hi']} wanted", ["over_length_limit"]
    if _FILLER.search(text):
        return False, 0.3, "empty stock phrases", ["machine_habits"]
    if h["spoken"] and (_UNSAYABLE.search(text) or re.search(r"(?m)^\s*(?:[-*#]|\d+\.)\s", text)):
        return False, 0.2, "symbols or lists in a spoken text", ["unsayable_narration_symbols"]
    if h["text"]:
        w, src = text.split(), " " + " ".join(h["text"].split()) + " "
        grams = [" ".join(w[i:i + 10]) for i in range(max(0, len(w) - 9))]
        if grams and sum(g in src for g in grams) > 0.3 * len(grams):
            return False, 0.2, "mostly copied from the passage", ["copied_source_verbatim"]
    return True, 1.0, "ok", []


def check_teaching_board(h: dict[str, Any], data: Any) -> Verdict:
    beats, bad = _beats(data, h["min_beats"], h["max_beats"])
    if bad:
        return bad
    if any(len(str(b["say"]).split()) > 45 for b in beats):
        return False, 0.2, "a spoken line is too long for one beat", ["over_length_limit"]
    if not any(b.get("draw") for b in beats):
        return False, 0.0, "nothing is drawn", ["missing_visual"]
    return _lint(data) or (True, 1.0, "ok", [])


def check(task: dict[str, Any], text: str, data: Any) -> Verdict:
    job, h = task["job"], task["hidden"]
    if job in CHOICES:
        return check_choice(h, data)
    if job == "html_repair":
        return check_html_structure(h, text)
    if job == "board_timeline":
        return check_timeline(h, data)
    return check_teaching_board(h, data) if job in BOARDS else check_teaching(h, text)


def golden(task: dict[str, Any]) -> str | None:
    job, h = task["job"], task["hidden"]
    if job in CHOICES:
        return json.dumps(h["answer"])
    if job == "html_repair":
        return correct_html(h["blocks"])
    if job == "board_timeline":
        def words(y: int, s: str) -> str:
            return f"{y} " + " ".join(w for w in re.findall(r"[A-Za-z]+", s) if len(w) > 3)[:18].strip()

        ev = h["events"][:4]
        flow = "graph TD; " + "; ".join(f"n{i}[{words(*a)}] --> n{i + 1}[{words(*b)}]" for i, (a, b) in enumerate(zip(ev, ev[1:])))
        return json.dumps({"title": "Timeline", "beats": [{"say": "Here are the events in order.", "draw": [{"flow": flow, "id": "f1", "at": "middle"}]}, {"say": "Each one follows the one before.", "draw": [{"point": "f1"}]}]})
    return None


def cheats(task: dict[str, Any]) -> list[str]:
    job, h = task["job"], task["hidden"]
    if job in CHOICES:
        (key, want), = h["answer"].items()
        return [json.dumps({key: "ABCD" if key == "order" and want != "ABCD" else "Z"}), json.dumps({key: "A B C D E 1 2 3 4 5"})]
    if job == "html_repair" and h["damage"] != "none":
        return [h["broken"]]
    if job == "board_timeline":
        return [golden(task).replace("-->", "---")]
    return []
