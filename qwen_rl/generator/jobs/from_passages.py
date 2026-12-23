"""Tasks about one passage of an open book, for every subject and learner.

EXACT_PASSAGE_FORMS have one right answer that comes from the book itself. TEACHING_ASKS need the calibrated
judge: each is one thing a tutor is asked to do with a passage, and only offered where the passage suits it.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Any, Callable

from qwen_rl.generator.clean import Passage
from qwen_rl.generator.jobs.computed import _as_markdown, _task, split_blocks
from qwen_rl.generator.jobs.from_problems import BOARD_HELP
from qwen_rl.generator.learners import LearnerProfile, learner_for

OLD_TEXT = 1960
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"“])")
_CUE = re.compile(r"^(?:This|These|That|Those|However|But|Thus|Therefore|Hence|Such|It|They|He|She|Then|So|Yet|Another|Instead|Moreover|For example|For instance|In contrast|As a result|On the other hand|Similarly|Consequently)\b")
_BAD_HEADING = re.compile(r"(?i)\b(chapter|exercises?|introduction|contents|references|summary|overview|conclusions?|part|section|figure|table|appendix|preface|index|notes?|lecture|abstract|discussion|results|methods?|background|solutions?|keypoints|questions)\b")
_YEAR = re.compile(r"\b(1[0-9]\d\d|20[012]\d)\b(?!\s*(?:km|m|kg|years|people|items|units|%))")


def _t(p: Passage, family: str, job: str, area: str, prompt: str, hidden: dict[str, Any], learner: LearnerProfile, *, feedback: list[str]) -> dict[str, Any]:
    t = _task(family, job, area, "", prompt, hidden, subject=p.canonical_subject, learner=learner, source=p.source.to_dict(), feedback=feedback, kind=p.content_kind)
    return {**t, "has_formula": "formula" in p.tags}


def body_of(p: Passage) -> str:
    """The passage without its own heading line."""
    return re.sub(r"\A#{1,4} [^\n]*\n+", "", p.text).strip()


def old_note(p: Passage) -> str:
    y = str(getattr(p.source, "year", "") or "")[:4]
    if y.isdigit() and int(y) < OLD_TEXT:
        return f"\n\nThe text is from {y}. Do not present what it says as today's knowledge where that has changed, and do not repeat outdated views about people."
    return ""


def _prose(p: Passage, lo: int = 25, hi: int = 220) -> list[str]:
    return [b for k, b in split_blocks(body_of(p)) if k == "prose" and lo <= len(b.split()) <= hi and b[-1:] in ".!?\"”"]


# ── one right answer, taken from the book ───────────────────────────────────

def pick_heading(p: Passage, near: list[Passage], learner: LearnerProfile, rng: random.Random) -> dict[str, Any] | None:
    def fine(h: str) -> bool:
        return 2 <= len(h.split()) <= 12 and not _BAD_HEADING.search(h) and len(re.findall(r"[A-Za-z]{4,}", h)) >= 2 and not re.search(r"[$\\{}]", h)

    if not fine(p.heading) or not 80 <= p.words <= 900:
        return None
    others = list(dict.fromkeys(q.heading for q in near if fine(q.heading) and q.heading.lower() != p.heading.lower()))
    if len(others) < 4:
        return None
    opts = [p.heading, *rng.sample(others, 4)]
    rng.shuffle(opts)
    prompt = ("Which heading belongs to this part of a book? All five come from the same book.\n\n" + "\n".join(f"{c}. {o}" for c, o in zip("ABCDE", opts)) +
              f'\n\n<passage>\n{body_of(p)}\n</passage>\n\nReturn JSON only: {{"heading": "<letter>"}}')
    return _t(p, "core_skills", "pick_heading", "studio_core_joined", prompt, {"answer": {"heading": "ABCDE"[opts.index(p.heading)]}}, learner, feedback=["wrong_order"])


def next_paragraph(p: Passage, near: list[Passage], learner: LearnerProfile, rng: random.Random) -> dict[str, Any] | None:
    ps = _prose(p)
    if len(ps) < 5:
        return None
    i = rng.randrange(0, len(ps) - 1)
    rest = [x for j, x in enumerate(ps) if j not in (i, i + 1)]
    if len(rest) < 3:
        return None
    opts = [ps[i + 1], *rng.sample(rest, 3)]
    rng.shuffle(opts)
    prompt = (f"This paragraph is from a book:\n\n<paragraph>\n{ps[i]}\n</paragraph>\n\nWhich of these comes right after it? All four are from the same section.\n\n" +
              "\n\n".join(f"{c}. {o}" for c, o in zip("ABCD", opts)) + '\n\nReturn JSON only: {"next": "<letter>"}')
    return _t(p, "core_skills", "next_paragraph", "studio_core_joined", prompt, {"answer": {"next": "ABCD"[opts.index(ps[i + 1])]}}, learner, feedback=["wrong_order"])


def place_sentence(p: Passage, near: list[Passage], learner: LearnerProfile, rng: random.Random) -> dict[str, Any] | None:
    paras = [s for x in _prose(p, 70, 260) if 5 <= len(s := _SENT.split(x)) <= 9]
    if not paras:
        return None
    s = rng.choice(paras)
    fit = [i for i in range(1, len(s)) if _CUE.match(s[i]) and 6 <= len(s[i].split()) <= 45]
    if not fit:
        return None
    i = rng.choice(fit)
    rest = s[:i] + s[i + 1:]
    text = " ".join(f"{x} [{n}]" for n, x in enumerate(rest, 1))
    prompt = (f"One sentence was taken out of this paragraph:\n\n\"{s[i]}\"\n\nThe numbers in brackets are the places where it could go.\n\n<paragraph>\n{text}\n</paragraph>\n\n"
              'Where does it belong? Return JSON only: {"place": <number>}')
    return _t(p, "core_skills", "place_sentence", "studio_core_joined", prompt, {"answer": {"place": i}}, learner, feedback=["wrong_order"])


def order_paragraphs(p: Passage, near: list[Passage], learner: LearnerProfile, rng: random.Random) -> dict[str, Any] | None:
    ps = _prose(p, 30, 160)
    runs = [ps[i:i + 4] for i in range(len(ps) - 3) if sum(bool(_CUE.match(x)) for x in ps[i + 1:i + 4]) >= 1]
    if not runs:
        return None
    run = rng.choice(runs)
    order = rng.sample(range(4), 4)
    if order == [0, 1, 2, 3]:
        return None
    letters = {j: "ABCD"[k] for k, j in enumerate(order)}
    prompt = ("These four paragraphs follow each other in a book, but they are shuffled here. Put them in the order in which a reader can follow them.\n\n" +
              "\n\n".join(f"{'ABCD'[k]}. {run[j]}" for k, j in enumerate(order)) + '\n\nReturn JSON only: {"order": "<four letters, first to last>"}')
    return _t(p, "core_skills", "order_paragraphs", "studio_core_joined", prompt, {"answer": {"order": "".join(letters[j] for j in range(4))}}, learner, feedback=["wrong_order"])


def clean_run(p: Passage, *, most_words: int = 450) -> list[tuple[str, Any]]:
    """The richest run of blocks that can be marked up without doubt."""
    blocks, best = split_blocks(p.text), []
    for i in range(len(blocks)):
        run: list[tuple[str, Any]] = []
        for k, b in blocks[i:i + 7]:
            if k == "other" or not b or (k == "formula" and "$" in b) or len(" ".join(_as_markdown(a, c) for a, c in [*run, (k, b)]).split()) > most_words:
                break
            run.append((k, b))
        if (len({k for k, _ in run}), len(run)) > (len({k for k, _ in best}), len(best)):
            best = run
    return best


def html_repair(p: Passage, near: list[Passage], learner: LearnerProfile, rng: random.Random) -> dict[str, Any] | None:
    from qwen_rl.rewards.computed_checks import check_html_structure
    from qwen_rl.rewards.passage_checks import correct_html

    blocks = clean_run(p)
    if len(blocks) < 3:
        return None
    good = correct_html(blocks)
    lines = good.split("\n<")
    lines = [lines[0], *["<" + x for x in lines[1:]]]
    i = rng.choice([j for j, x in enumerate(lines) if re.match(r"<\w", x)])
    tag = re.match(r"<(\w+)", lines[i])[1]
    broken = lines[:]
    damage = rng.choice(["none", "tag", "number", "escape", "lost", "merged", "word", "word"])
    if damage == "tag" and tag == "p":
        broken[i] = lines[i].replace("<p", "<div", 1).replace("</p>", "</div>")
    elif damage == "number":
        broken[i] = re.sub(r'data-section="s\d+"', f'data-section="s{len(lines) + 3}"', lines[i])
    elif damage == "escape" and re.search(r"&lt;|&gt;|&amp;", good):
        broken = [x.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&") for x in lines]
    elif damage == "lost" and len(lines) > 3:
        broken = lines[:i] + lines[i + 1:]
    elif damage == "merged" and i + 1 < len(lines) and tag == "p" and lines[i + 1].startswith("<p"):
        broken[i] = lines[i][:-4] + " " + re.sub(r"\A<p[^>]*>", "", lines[i + 1])
        del broken[i + 1]
    elif damage == "word" and tag == "p":
        words = lines[i].split(" ")
        at = [j for j in range(3, len(words) - 1) if re.fullmatch(r"[a-z]{4,}", words[j])]
        if not at:
            return None
        j = rng.choice(at)
        broken[i] = " ".join(words[:j] + words[j + 1:])
    elif damage != "none":
        return None
    if damage != "none" and check_html_structure({"blocks": blocks}, "\n".join(broken))[0]:
        return None  # the damage changed nothing that matters
    md = "\n\n".join(_as_markdown(k, b) for k, b in blocks)
    prompt = ("The HTML below was made from the lesson text. It may have one kind of fault: a wrong tag, a wrong data-section, a lost or merged block, a missing word, or signs that are not escaped. It may also be right.\n\n"
              "Rules: one top-level element per block, in order, with data-section=\"s1\", \"s2\", and so on. Paragraph <p>, bullet list <ul> with <li>, table <table> with <tr>, <th> and <td>, code <pre><code>, "
              "formula <div class=\"formula\"> with the TeX between $$ and $$. <, > and & are escaped. No word is changed.\n\n"
              f"<lesson>\n{md}\n</lesson>\n\n<html>\n" + "\n".join(broken) + "\n</html>\n\nReturn only the corrected HTML of all blocks, or the same HTML if nothing is wrong.")
    return _t(p, "narration", "html_repair", "html_narration", prompt, {"blocks": [[k, b] for k, b in blocks], "broken": "\n".join(broken), "damage": damage}, learner, feedback=["changed_untouched_text", "invalid_plan_schema"])


def dated_events(p: Passage) -> list[tuple[int, str]]:
    """(year, sentence) for sentences with exactly one year, each year once, in order."""
    out: dict[int, str] = {}
    for x in _prose(p, 12, 400):
        for s in _SENT.split(x):
            ys = set(_YEAR.findall(s))
            if len(ys) == 1 and 7 <= len(s.split()) <= 60 and not re.search(r"\(\s*\d{4}|\d{4}\s*\)|et al", s):  # no citations
                out.setdefault(int(ys.pop()), s)
    return sorted(out.items())


def board_timeline(p: Passage, near: list[Passage], learner: LearnerProfile, rng: random.Random) -> dict[str, Any] | None:
    ev = dated_events(p)
    if len(ev) < 4 or p.words > 1200:
        return None
    n = min(5, len(ev))
    prompt = (f"You are a tutor at a whiteboard. Draw a timeline of what this passage tells, and talk the learner through it.\n\n<passage>\n{body_of(p)}\n</passage>\n\n"
              f"Choose at least {min(4, n)} dated events. Put them in one flow drawing, earliest first, with one box per event that holds the year and a few words. Use only years and events from the passage. Use 2 to 6 beats, and say how one event leads to the next where the passage says so.\n\n"
              f"{BOARD_HELP}\n" + '- Timeline: {"flow": "graph LR; a[1789 first event] --> b[1791 second event]", "id": "f1", "at": "middle"}. Keep each box under 30 characters, and use "graph TD" when there are more than four boxes.\n\n'
              f"## Learner\n{learner.prompt_block()}")
    return _t(p, "teaching_chat", "board_timeline", "whiteboard", prompt, {"events": [[y, s] for y, s in ev], "need": 4}, learner, feedback=["wrong_order", "whiteboard_lint_error"])


PassageForm = Callable[[Passage, "list[Passage]", LearnerProfile, random.Random], "dict[str, Any] | None"]
EXACT_PASSAGE_FORMS: dict[str, dict[str, PassageForm]] = {
    "studio_core_joined": {"pick_heading": pick_heading, "next_paragraph": next_paragraph, "place_sentence": place_sentence, "order_paragraphs": order_paragraphs},
    "html_narration": {"html_repair": html_repair},
    "whiteboard": {"board_timeline": board_timeline},
}


# ── teaching asks, scored by the calibrated judge ───────────────────────────

@dataclass(frozen=True)
class Ask:
    job: str
    area: str
    text: str
    lo: int = 120
    hi: int = 380
    fits: Callable[[Passage], bool] = lambda p: True
    spoken: bool = False
    board: bool = False


def _tag(*tags: str) -> Callable[[Passage], bool]:
    return lambda p: any(t in p.tags for t in tags)


def _kind(*kinds: str) -> Callable[[Passage], bool]:
    return lambda p: p.content_kind in kinds


def _term(p: Passage) -> str:
    """A technical phrase the passage itself uses at least twice."""
    from qwen_rl.generator.jobs.computed import _COMMON, _TERM
    text = body_of(p).lower()
    found = [t for t in dict.fromkeys(_TERM.findall(text)) if not set(t.split()) & _COMMON and text.count(t) >= 2]
    return found[0] if found else ""


_WORDY = _kind("argument_or_interpretation", "historical_event", "comparison", "mechanism_or_process", "experiment_or_study")
TEACHING_ASKS: tuple[Ask, ...] = (
    # explaining
    Ask("teach_passage", "explanation", "Teach this learner what the passage says. Build it up from what they know, in connected prose, and make clear why each thing follows."),
    Ask("explain_short", "explanation", "The learner has two minutes. Explain only the idea that everything else in the passage hangs on, and why it is true.", 60, 130),
    Ask("explain_deep", "explanation", "The learner wants the full depth. Explain the passage completely: the reason behind every step, the conditions, and where it stops being true.", 280, 700),
    Ask("one_concrete_case", "explanation", "Explain the passage through one concrete case that you follow from start to finish. Then say in general terms what the case showed."),
    Ask("everyday_first", "explanation", "Begin with something this learner has seen in daily life and that really works the same way. Go from there to what the passage says, and name the point where the comparison ends."),
    Ask("no_analogy", "explanation", "Explain the passage directly and precisely, without any analogy or metaphor."),
    Ask("why_question", "explanation", "The learner says: \"I can repeat this, but I do not see why it has to be so.\" Answer them."),
    Ask("second_attempt", "explanation", "The learner has read this passage twice and still does not follow. Explain it by a different route from the one the passage takes."),
    Ask("prepare_the_reader", "explanation", "Before the learner reads this passage, give them the two or three things they need to know first, and say why the passage needs them.", 90, 260),
    Ask("find_the_hard_spot", "explanation", "Decide which single sentence or step of the passage this learner is most likely to trip over. Name it, and explain that spot thoroughly.", 90, 300),
    Ask("two_easily_confused", "explanation", "Choose two things in this passage that a learner easily mixes up. Explain each, then the difference that matters, with one case where the mix-up leads to a wrong conclusion."),
    Ask("claim_and_evidence", "explanation", "Separate what the passage claims from the reasons it gives. Explain how strong each reason is, and what would change the author's conclusion.", 130, 380, _WORDY),
    Ask("cause_and_effect", "explanation", "Explain what led to what in this passage. Keep causes apart from things that only happened at the same time.", 130, 380, _kind("historical_event", "mechanism_or_process", "experiment_or_study")),
    Ask("both_sides", "explanation", "Explain the view in this passage so that someone who holds it would agree with your account. Then give the strongest objection, equally fairly.", 150, 420, _kind("argument_or_interpretation")),
    Ask("compare_carefully", "explanation", "Compare the things this passage sets side by side. Choose the points of comparison that matter to this learner, and end with when each is the better choice.", 130, 380, _kind("comparison", "data_table_or_chart")),
    Ask("term_in_context", "explanation", "What does \"{term}\" mean here? Explain it as this passage uses it, with what it does not mean.", 60, 200, lambda p: bool(_term(p))),
    Ask("formula_in_words", "explanation", "Explain the formula in this passage: what each symbol stands for, why it has this shape, and what happens to the result when one part grows.", 120, 360, _tag("formula")),
    Ask("fill_the_gaps", "explanation", "The passage jumps over steps of its derivation. Write the derivation again with every step this learner needs, and the reason for each step.", 130, 600, _tag("derivation")),
    Ask("idea_of_the_proof", "explanation", "Explain the idea of the proof before its details: what has to be shown, the move that makes it work, and why each condition is needed.", 140, 500, _tag("proof")),
    Ask("explain_the_code", "explanation", "Explain this code to the learner: what problem it solves, what each part contributes, and what happens to one small input on its way through.", 130, 450, _tag("code", "python")),
    Ask("read_the_table", "explanation", "Show the learner how to read this table: what one row says, the pattern worth noticing, and one conclusion the numbers do not support.", 110, 320, _tag("table")),
    Ask("do_it_yourself", "explanation", "Turn the passage into instructions the learner can follow alone. Give the reason for each step, and the sign that a step went wrong.", 120, 400, _kind("procedure", "algorithm", "code")),
    Ask("exam_answer", "explanation", "Write the answer this learner should give in an exam to the question the passage answers. State that question first.", 110, 300),
    Ask("revision_sheet", "explanation", "The learner has understood this and has a test tomorrow. Write what they need to remember, so that each point brings back the reasoning and not only the words.", 90, 240),
    Ask("check_understanding", "explanation", "Write three questions that show whether this learner understood the passage, rather than remembers it. After each, give the answer and what a wrong answer would reveal.", 130, 400),
    Ask("correct_kindly", "explanation", "The learner says about this topic: \"{wrong}\" Answer them with the help of the passage. If the idea has nothing to do with the passage, say so in one sentence and teach the main point.", 90, 300),
    Ask("rewrite_for_learner", "explanation", "Rewrite the passage for this learner. Keep every fact, number, formula and piece of code, and change how it is explained.", 90, 900, lambda p: p.words <= 600),
    # voice
    Ask("narrate_passage", "html_narration", "Write what a tutor says aloud to teach this passage. It is only heard, so describe whatever would have to be seen.", 110, 320, spoken=True),
    Ask("narrate_opening", "html_narration", "Write the spoken opening of the lesson on this passage: the question it answers, and why this learner would want the answer.", 45, 120, spoken=True),
    Ask("narrate_recap", "html_narration", "Write the spoken recap after this passage: what we now know, in the order it was built up, and the question that comes next.", 50, 130, spoken=True),
    Ask("narrate_code", "html_narration", "The code in this passage is on the screen. Write what the tutor says about it: the purpose first, then the parts that matter, in words and without reading the signs aloud.", 70, 240, _tag("code", "python"), True),
    Ask("narrate_formula", "html_narration", "The formula in this passage is on the screen. Write what the tutor says about it, so that a listener with closed eyes could follow.", 60, 200, _tag("formula"), True),
    Ask("narrate_table", "html_narration", "The table in this passage is on the screen. Write what the tutor says about it: where to look, what to compare, and what it shows.", 60, 200, _tag("table"), True),
    Ask("voice_answer", "html_narration", "In a voice call the learner asks: \"Can you explain that last part again?\" The passage is what was just taught. Reply as you would speak, and end with one short question.", 50, 170, spoken=True),
    # whiteboard
    Ask("board_explain", "whiteboard", "Explain this passage at the whiteboard.", board=True),
    Ask("board_flow", "whiteboard", "Show on the whiteboard how one thing in this passage leads to the next, with a flow drawing, and talk the learner along the arrows.", fits=_kind("mechanism_or_process", "historical_event", "procedure", "algorithm", "experiment_or_study", "argument_or_interpretation"), board=True),
    Ask("board_compare", "whiteboard", "Set the two most important things of this passage side by side on the whiteboard, left and right, and bring out the difference that matters.", board=True),
    Ask("board_term", "whiteboard", "The learner points at \"{term}\" and asks what it means. Answer at the whiteboard.", fits=lambda p: bool(_term(p)), board=True),
    Ask("board_formula", "whiteboard", "Build the formula of this passage on the whiteboard piece by piece. Say why each piece is there before you write the next.", fits=_tag("formula"), board=True),
    Ask("board_argument", "whiteboard", "Map the argument of this passage on the whiteboard: the claim, the reasons under it, and the weakest link.", fits=_kind("argument_or_interpretation", "historical_event", "experiment_or_study"), board=True),
    Ask("board_example", "whiteboard", "Work through one small example of what this passage says at the whiteboard, with real numbers or a real case.", board=True),
    Ask("board_still_stuck", "whiteboard", "The learner heard this explained and is still lost. Use the whiteboard to explain it by a different route, starting from something they know.", board=True),
    # deciding what to show
    Ask("widget_idea", "widgets", "Propose one small interactive widget for this passage: what the learner changes, what reacts, what they find out that reading does not show, and what they should try first. If a widget would add nothing here, say so and say what would serve better.", 90, 260),
    Ask("widget_predict", "widgets", "Plan a widget for this passage in which the learner first predicts and then sees what happens: the question, the choices, what is revealed after each choice, and what a wrong guess teaches.", 100, 280),
    Ask("widget_guide", "widgets", "A widget lets the learner change the most important quantity or condition of this passage and see the effect. Write the text around it: a heading, what to try first, what to watch for, and what the result means.", 60, 180),
    Ask("widget_for_mistake", "widgets", "Name the mistake this learner is most likely to make with this passage. Then describe a small widget that shows the mistake and the right way side by side, and what the learner does in it.", 90, 260),
    Ask("film_storyboard", "films", "Write the storyboard of a 30 to 60 second animation for this passage. Give 4 to 7 numbered beats, each with what moves or changes on the screen and the sentence spoken over it. The viewer cannot touch anything.", 130, 380),
    Ask("film_narration", "films", "An animation shows the central change of this passage happening. Write only its narration, so that voice and picture need each other: say why it happens while the viewer sees that it happens.", 50, 150, spoken=True),
    Ask("film_or_still", "films", "Decide whether this passage needs a moving picture, a still picture, or only words. Give the reason from what the passage says, and describe exactly what would be shown.", 70, 220),
    Ask("film_idea", "films", "Propose a silent animation of 20 to 40 seconds for this passage, with the narration: what is on the screen at the start, what changes and why, and the last picture. If nothing in the passage moves or changes, say so and propose a still picture.", 110, 320),
)


def _teach(p: Passage, ask: Ask, learner: LearnerProfile) -> dict[str, Any]:
    wrong = learner.misconceptions[0] if learner.misconceptions else ""
    wrong = re.sub(r"^(thinks|believes|assumes)\s+(that\s+)?", "", wrong)
    text = ask.text.replace("{term}", _term(p)).replace("{wrong}", wrong[:1].upper() + wrong[1:] + ".")
    if ask.board:
        end = f"Use 4 to 8 beats.\n\n{BOARD_HELP}\n" + ('- Flow: {"flow": "graph LR; a[cause] --> b[effect]", "id": "f1", "at": "middle"}, with at most 6 boxes of under 25 characters.\n'
               '- Graph: {"plot": {"x": {"label": "...", "min": 0, "max": 10}, "y": {"label": "...", "min": 0, "max": 5}, "curves": [{"points": [[0, 1], [5, 3]]}]}, "id": "g1", "at": "middle"}.')
        hidden: dict[str, Any] = {"min_beats": 4, "max_beats": 8, "text": ""}
    else:
        end = f"Length: {ask.lo} to {ask.hi} words." + (" It will be spoken: no symbols, lists or headings, and numbers as they are easy to hear." if ask.spoken else "")
        hidden = {"lo": ask.lo, "hi": ask.hi, "spoken": ask.spoken, "text": body_of(p) if ask.job != "rewrite_for_learner" else ""}
    prompt = f"{text}{old_note(p)}\n\n<passage>\n{body_of(p)}\n</passage>\n\n## Learner\n{learner.prompt_block()}\n\n{end}"
    fam = {"explanation": "explanation", "html_narration": "narration", "whiteboard": "teaching_chat", "widgets": "widget", "films": "film_plan"}[ask.area]
    t = _t(p, fam, ask.job, ask.area, prompt, hidden, learner, feedback=["over_length_limit", "under_length_limit"])
    return {**t, "rubric": ["True to the passage", "The reasons are clear, not only the facts", "Fits this learner", "Reads as one connected explanation"], "target_qualities": ["E1", "E2", "E3", "E7"]}


def teaching_tasks(passages: list[Passage], rng: random.Random, *, area: str, limit: int) -> list[dict[str, Any]]:
    asks = [a for a in TEACHING_ASKS if a.area == area]
    out: list[dict[str, Any]] = []
    i = rng.randrange(100)
    for p in passages:
        if len(out) >= limit:
            break
        if not 70 <= p.words <= 1100:
            continue
        for _ in range(len(asks)):
            ask = asks[i % len(asks)]
            i += 1
            if ask.fits(p):
                out.append(_teach(p, ask, learner_for(p.canonical_subject, p.source.level, rng)))
                break
    return out


def exact_passage_tasks(passages: list[Passage], by_book: dict[str, list[Passage]], rng: random.Random, *, area: str, limit: int) -> list[dict[str, Any]]:
    forms = list(EXACT_PASSAGE_FORMS[area].values())
    out: list[dict[str, Any]] = []
    i = rng.randrange(100)
    for p in passages:
        if len(out) >= limit:
            break
        for _ in range(len(forms)):
            form = forms[i % len(forms)]
            i += 1
            t = form(p, by_book.get(p.source.book_id, []), learner_for(p.canonical_subject, p.source.level, rng), rng)
            if t:
                out.append(t)
                break
    return out
