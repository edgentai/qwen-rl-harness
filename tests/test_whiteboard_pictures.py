"""Whiteboard tasks whose picture is known to code: the board reader, the checks, the builder."""

from __future__ import annotations

import collections
import json
import random
import shutil

import pytest

from qwen_rl.generator.jobs.from_pictures import build_picture_file, picture_tasks
from qwen_rl.generator.jobs.from_depth import GENERAL, depth_tasks
from qwen_rl.generator.pictures import PICTURES, scene_from
from qwen_rl.generator.pictures.depth import DEEP, deep_case
from qwen_rl.rewards.board_check import lint_board_script
from qwen_rl.rewards.board_read import false_equation, read_board, worked_out
from qwen_rl.rewards.picture_checks import apply_edits, right_board
from qwen_rl.rewards.scorer import audit_tasks_scorers, compose_reward
from qwen_rl.rewards.trust import needs_judge

needs_node = pytest.mark.skipif(not shutil.which("node"), reason="the board's layout check needs Node")


def one(job: str, rule: str) -> dict:
    return next(t for t in picture_tasks(scale=0.02, rules=[rule]) if t["job"] == job)


def test_a_false_equation_is_seen_and_a_rounded_one_is_not():
    assert false_equation([r"60 - 10 \times 2 = 54"])
    assert false_equation([r"\frac{12}{4} = 4"])
    assert false_equation([r"744.8 \div 1884.8 = 0.495"])
    assert false_equation([r"4 \times 2 = 9 \text{ examples}"])
    assert false_equation([r"3 \times 9\text{ ms} = 28\text{ ms}"])
    assert not false_equation([r"2 \times 3 \text{ m} = 600 \text{ cm}"])
    assert not false_equation([r"\frac{2}{3} \approx 0.667", r"3 \times 4 + 5 = 17", "V = I R", r"1{,}000 \text{ kg} = 5"])


def test_the_work_must_show_its_numbers_but_may_take_two_lines():
    assert worked_out([r"3 \times 250 + 126 = 876"], 876, [3, 250, 126])
    assert worked_out([r"3 \times 250 = 750", "750 + 126 = 876"], 876, [3, 250, 126])
    assert worked_out([r"300 \times 0.1 = 30"], 30, [300, 10])
    assert worked_out([r"0.95 \times 51 + 0.05 \times 101 = 53.5"], 53.5, [1, 50, 0.05])  # another right way
    assert worked_out([r"183081 - 22 \times 8192 = 2857"], 183081, [22, 8192, 2857])
    assert worked_out([r"5952 \div 32 = 186 \text{ steps}"], 186, [5952, 32])
    assert worked_out([r"27\text{ ms} + 18\text{ ms} = 45\text{ ms}", r"3 \times 9 = 27"], 45, [3, 3, 9])
    assert not worked_out(["876"], 876, [3, 250, 126])
    assert not worked_out([r"3 \times 292 = 876"], 876, [3, 250, 126])


def test_the_board_is_read_as_it_stands_at_the_end():
    beats = [
        {"say": "a", "draw": [{"blocks": {"row": ["in", {"label": "box", "col": [{"label": "one", "id": "p", "note": "8 GB"}, "two"]}], "links": [["in", "p"], ["p", "two"]]}, "id": "f"}]},
        {"say": "b", "draw": [{"grid": {"size": [2, 2]}, "id": "g"}, {"fill": "g", "cells": [[2, 1, "5"]]}]},
        {"say": "c", "draw": [{"flow": "graph LR; a[start] --> b((end)); b -.back.-> a", "id": "w"}, {"trace": "f", "part": "p -> two"}]},
    ]
    f, g, w = read_board(beats).figures
    assert f.links == [("in", "one", ""), ("one", "two", "")] and f.inside["one"] == {"box"} and f.notes["one"] == "8 GB"
    assert g.cells == [["", ""], ["5", ""]]
    assert w.links == [("start", "end", ""), ("end", "start", "back")]
    assert f.marks == [("trace", ("one -> two",), 2)]


@needs_node
def test_every_rule_gives_boards_that_pass_and_calculations_that_are_true():
    for name, r in PICTURES.items():
        scenes = [s for i in range(12) if (s := r.make(random.Random(f"{name}:{i}")))]
        assert scenes, name
        for s in scenes[:3]:
            assert not false_equation(s.lines), name
            assert right_board(s), name


@needs_node
def test_right_answers_pass_and_cheats_fail_in_every_job():
    tasks = [t for rule in ("lora_layer", "edit_distance", "taking_turns", "shortest_way", "training_memory", "bicycle_factory", "wide_search") for t in picture_tasks(scale=0.03, rules=[rule])]
    assert {t["job"] for t in tasks} == {"board_system", "board_table", "board_schedule", "board_network", "board_amounts", "board_fix_fact", "board_fix_layout", "board_ask_part"}
    rep = audit_tasks_scorers(tasks)
    assert rep["passed"], rep
    assert rep["golden_checked"] == len(tasks) and rep["tasks_needing_a_judge"] == 0


@needs_node
def test_one_wrong_arrow_cell_or_bar_is_enough_to_fail():
    for job, rule, old, new, tag in (("board_system", "lora_layer", '["x", "A"]', '["A", "x"]', "wrong_system_drawing"), ("board_schedule", "relay_race", '"from": 0', '"from": 7', "wrong_schedule")):
        t = one(job, rule)
        good = json.dumps(right_board(scene_from(t["hidden"]["scene"])))
        assert compose_reward(t, good).total == 1
        assert old in good
        bad = compose_reward(t, good.replace(old, new, 1))
        assert bad.total == 0 and bad.failure_tags == [tag] and bad.guidance_note


def test_an_edit_is_made_at_one_place_only():
    board = {"beats": [{"say": "a", "draw": [{"formula": r"3 \times 4 = 13", "id": "n1"}, {"write": "12", "id": "n2"}]}]}
    assert apply_edits(board, [{"old": r"3 \times 4 = 13", "new": r"3 \times 4 = 12"}])["beats"][0]["draw"][0]["formula"] == r"3 \times 4 = 12"
    assert "2 times" in apply_edits(board, [{"old": '"id"', "new": '"x"'}])
    assert "valid JSON" in apply_edits(board, [{"old": '"n2"', "new": '"n2'}])


@needs_node
def test_a_hanging_or_broken_script_does_not_stop_the_layout_check():
    assert not lint_board_script({"beats": [{"say": "a", "draw": [{"circle": "nothing"}]}]})["ok"]
    assert lint_board_script({"beats": [{"say": "a", "draw": [{"write": "fine", "id": "a"}]}]})["ok"]
    lint_board_script({"beats": "no"})
    assert lint_board_script({"beats": [{"say": "a", "draw": [{"write": "still fine", "id": "a"}]}]})["ok"]


@needs_node
def test_the_file_keeps_rules_apart_and_repeats_nothing(tmp_path):
    out = tmp_path / "wb.jsonl"
    rep = build_picture_file(out, scale=0.02)
    tasks = [json.loads(x) for x in out.read_text().splitlines()]
    assert rep["total_tasks"] == len(tasks) > 500 and rep["rules"] == len(PICTURES) + sum(d.make is not None for d in DEEP.values())
    where = collections.defaultdict(set)
    for t in tasks:
        where[t["group"]].add("train" if t["split"] == "train" else "unseen")
        assert t["subject"] != "biology" or t["split"] in ("heldout_subject", "heldout_learner")
    assert all(len(v) == 1 for v in where.values())
    assert len({t["prompt"] for t in tasks}) == len(tasks)


@needs_node
def test_a_column_without_a_name_is_not_an_unfinished_part():
    fig = {"blocks": {"row": ["a", {"col": ["b", "c"]}], "links": [["a", "b"]]}, "id": "f", "first": ["a"]}
    assert lint_board_script({"beats": [{"say": "x", "draw": [fig]}, {"say": "y", "draw": [{"more": "f", "parts": ["b", "c"]}]}]})["ok"]
    assert not lint_board_script({"beats": [{"say": "x", "draw": [fig]}, {"say": "y", "draw": [{"more": "f", "parts": ["b"]}]}]})["ok"]


# ── depth ───────────────────────────────────────────────────────────────────

def test_the_arithmetic_of_every_topic_is_right_and_shown():
    for name in DEEP:
        good = 0
        for seed in range(1, 80):
            try:
                c, _ = deep_case({"rule": name, "seed": seed})
            except ValueError:
                continue
            good += 1
            assert not false_equation(c.lines), (name, seed)
            assert all(worked_out(c.lines, v, terms) for v, terms in c.works), (name, seed, c.lines)
        assert good >= 8, name


@needs_node
def test_depth_goes_to_the_judge_and_a_plain_calculation_does_not():
    tasks = [t for rule in ("fading_gradient", "bucket_of_tokens", "agent_loop", "wide_search") for t in depth_tasks(scale=0.05, rules=[rule])]
    assert {t["job"] for t in tasks} == {"board_deep", "board_why", "board_breaks", "board_myth", "board_deepen", "board_derive"}
    rep = audit_tasks_scorers(tasks)
    assert rep["passed"], rep
    for t in tasks:
        assert needs_judge(t) == (t["job"] != "board_derive")
        if needs_judge(t):  # the judge has the topic's points, and the model does not see them
            assert all(any(p in r for r in t["rubric"]) and p not in t["prompt"] for p in DEEP[t["hidden"]["topic"]["rule"]].points)
            assert set(GENERAL) <= set(t["rubric"])


@needs_node
def test_a_lesson_can_be_scored_by_a_simulated_student_with_other_numbers():
    t = next(t for t in depth_tasks(scale=0.02, rules=["bucket_of_tokens"]) if t["job"] == "board_deep")
    quiz = t["hidden"]["pre_quiz"] + t["hidden"]["post_quiz"]
    assert len(quiz) == 5 and len({q["expected_answer"] for q in quiz}) == 5
    assert all(q["question"].split(" Answer with")[0] not in t["prompt"] for q in quiz)


def test_a_false_line_stops_a_deep_board_before_the_judge():
    t = next(t for t in depth_tasks(scale=0.02, rules=["bucket_of_tokens"]) if t["job"] == "board_why")
    beats = [{"say": "Look.", "draw": [{"formula": r"4 \times 5 = 25", "id": "a", "at": "top-left"}]}, {"say": "So.", "draw": []}, {"say": "Good.", "draw": []}]
    r = compose_reward(t, json.dumps({"beats": beats}))
    assert r.gate == 0 and r.failure_tags == ["wrong_calculation"]
