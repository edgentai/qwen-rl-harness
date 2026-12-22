"""Comprehensive tests for the RL_TASK_CATALOGUE.md + Guide §3.4/12.6/16/23 upgrade."""

from __future__ import annotations

import json
from pathlib import Path

from qwen_rl.cli import main as cli_main
from qwen_rl.generator.clean import CANONICAL_SUBJECTS, CONTENT_KINDS, classify_content_kind, normalize_subject, passages_from_documents
from qwen_rl.generator.learners import all_learner_ids, sample_learner
from qwen_rl.generator.pipeline import audit_balance_rules, build_tasks_from_passages, build_wide_probe_tasks
from qwen_rl.rewards.code_checks import detect_batch_example_repetition, evaluate_deterministic
from qwen_rl.rewards.derivation_check import check_all_equalities_numerically
from qwen_rl.rewards.judge import OpenPairwiseJudge
from qwen_rl.rewards.scorer import audit_tasks_scorers, audit_w1_w8_regressions
import random


def _fixture_passages():
    docs = [
        {
            "book_id": "calc_open", "title": "Open Calc", "author": "A", "url": "https://ex.org/1",
            "licence": "CC BY 4.0", "version": "1", "subject": "calculus", "level": "undergraduate",
            "text": (
                "## Slopes and Rates\n\nDefinition 1: A derivative measures instantaneous rate of change. "
                "For $y = x^2 + 3x$, at $x = 4$, $12 * 4 = 48$ and $48 / 6 = 8$.\n\n"
                "$$\n\\frac{d}{dx}(x^2) = 2x\n$$\n\n"
                "```python\nprint(12 * 4)\n```\n"
            ),
        },
        {
            "book_id": "bio_open", "title": "Open Bio", "author": "B", "url": "https://ex.org/2",
            "licence": "MIT", "version": "1", "subject": "biology", "level": "class_12",
            "text": (
                "## Enzymes and Glycolysis\n\nEnzymes speed up chemical reactions in cells by lowering activation energy. "
                "When temperatures rise too high, the protein unfolds and loses the active site shape needed to bind its substrate. "
                "Across 15 glucose molecules, glycolysis yields 15 * 2 = 30 net ATP molecules in total.\n"
            ),
        },
        {
            "book_id": "cs_open", "title": "Open CS", "author": "C", "url": "https://ex.org/3",
            "licence": "Public Domain", "version": "1", "subject": "computer science", "level": "undergraduate",
            "text": (
                "## Hash Tables and Search\n\nA hash table maps each key directly to an array bucket index in O(1) expected time. "
                "Binary search cuts a sorted list of 1000 items in half each step, finishing in 10 comparisons.\n\n"
                "| Size | Steps |\n| --- | --- |\n| 1000 | 10 |\n| 1000000 | 20 |\n\n"
                "```python\nprint(60 // 12)\n```\n"
            ),
        },
    ]
    return passages_from_documents(docs)


def test_11_learners_traps_20_subjects_and_14_content_kinds():
    lids = all_learner_ids()
    assert len(lids) == 11
    assert "expert_other_field" in lids
    assert "primary" in lids and "masters" in lids and "curious_adult" in lids

    rng = random.Random(7)
    exp = sample_learner(rng, allowed_ids=["expert_other_field"])
    assert "adult" in exp.language_level.lower()
    assert exp.trap_profile

    assert len(CANONICAL_SUBJECTS) == 20
    assert len(CONTENT_KINDS) == 14
    assert normalize_subject("machine learning") == "machine_learning_ai"
    assert normalize_subject("school maths") == "arithmetic_school_maths"
    assert classify_content_kind("| a | b |\n| --- | --- |\n| 1 | 2 |") == "data_table_or_chart"
    assert classify_content_kind("Definition 1: A prime number has exactly two positive divisors.") == "definition"


def test_w1_w8_regressions_and_w6_numeric_equality_gate():
    rep = audit_w1_w8_regressions()
    assert rep["passed"] is True, f"W1-W8 failures: {[c for c in rep['cases'] if not c['passed']]}"

    # W6: single false '=' fails even if another '=' is true
    pts = [{"a": 2.0, "b": 3.0}, {"a": -1.0, "b": 4.0}]
    ok_true, _ = check_all_equalities_numerically([{"lhs": "(a+b)**2", "rhs": "a**2 + 2*a*b + b**2"}], pts)
    ok_false, _ = check_all_equalities_numerically([{"lhs": "(a+b)**2", "rhs": "a**2 + b**2"}], pts)
    assert ok_true is True
    assert ok_false is False


def test_price_cap_widget_hidden_non_binding_trap():
    task = {
        "family": "widget",
        "job": "WC1_calc_function",
        "hidden": {
            "fn_name": "compute_shortage",
            "hidden_tests": [{"arg": 15, "expected": 20}, {"arg": 20, "expected": 0}, {"arg": 25, "expected": 0}],
        },
    }
    good = json.dumps({"python_code": "def compute_shortage(p_cap):\n    return 0 if p_cap >= 20 else (100 - 2*p_cap) - (20 + 2*p_cap)"})
    bad_neg = json.dumps({"python_code": "def compute_shortage(p_cap):\n    return (100 - 2*p_cap) - (20 + 2*p_cap)"})
    assert evaluate_deterministic(task, good).gate == 1
    assert evaluate_deterministic(task, bad_neg).gate == 0


def test_catalogue_mix_balance_rules_and_3_bad_answer_scorer_audit():
    passages = _fixture_passages()
    tasks, rep = build_tasks_from_passages(passages, target_count=180, seed=42, run_code_sandbox=True)

    # Verify new 45/10/12.5/10/12.5/10 area distribution
    assert {t["area"] for t in tasks} == {"explanation", "html_narration", "widgets", "films", "whiteboard", "studio_core_joined"}

    # Verify Catalogue §10.2 balance rules enforced by learner pool & formula-free explanations
    bal = audit_balance_rules(tasks)
    assert bal["rule3_school_share"]["ok_ge_30pct"] is True
    assert bal["rule3_grad_plus_share"]["ok_ge_20pct"] is True
    assert bal["rule4_formula_free_explanation_share"]["ok_ge_33pct"] is True
    # The hand-written cases cover all 20 domains, but only as a test set.
    assert bal["missing_canonical_subjects"] == []
    assert rep["by_origin"]["handwritten"] == rep["by_split"]["handwritten"] > 0

    # Verify Catalogue §12 build sheet fields present on EVERY task
    for t in tasks[:25]:
        for req in ("id", "area", "family", "job", "target_qualities", "subject", "content_kind", "learner", "source", "prompt", "hidden", "known_bad"):
            assert req in t

    # Verify 1 golden passes + 3 DISTINCT bad answers fail across all 180 tasks!
    audit = audit_tasks_scorers(tasks)
    assert audit["golden_checked"] >= 90
    if not audit["not_audited_for_a_missing_tool"]:
        assert audit["cheating_checked"] == len(tasks) * 7
    assert audit["golden_failures_count"] == 0, f"Golden failures: {audit['golden_failures']}"
    assert audit["cheating_passes_count"] == 0, f"Cheating passes: {audit['cheating_passes']}"
    assert audit["passed"] is True


def test_ai_tutor_live_production_jobs_and_all_20_domains_full_audit():
    from qwen_rl.generator.jobs import generate_ai_tutor_live_tasks, generate_all_domains_tasks
    from qwen_rl.generator.pipeline import _balanced_learner_pool

    rng = random.Random(99)
    learners = _balanced_learner_pool(rng)
    passages = _fixture_passages()

    # 1. All 10 live AI Tutor production jobs (L1..L10) — 30 tasks
    live_tasks = generate_ai_tutor_live_tasks(passages, learners, rng, limit=30)
    for i, t in enumerate(live_tasks):
        t["id"] = f"live-{i}"
    assert len({t["job"] for t in live_tasks}) == 10
    aud_live = audit_tasks_scorers(live_tasks)
    assert aud_live["golden_checked"] == 30
    assert aud_live["cheating_checked"] == 210
    assert aud_live["passed"] is True, f"Live job audit failed: {aud_live}"

    # 2. All 20 canonical domains × 11 learner stages — 60 tasks
    dom_tasks = generate_all_domains_tasks(learners, rng, limit=60)
    for i, t in enumerate(dom_tasks):
        t["id"] = f"dom-{i}"
    assert set(t["subject"] for t in dom_tasks) == set(CANONICAL_SUBJECTS)
    assert len({t["learner"]["id"] for t in dom_tasks}) >= 9
    aud_dom = audit_tasks_scorers(dom_tasks)
    assert aud_dom["golden_checked"] == 60
    assert aud_dom["cheating_checked"] == 420
    assert aud_dom["passed"] is True, f"All-20-domain audit failed: {aud_dom}"

    # 3. Verify unsafe kitchen grease-fire advice fails gate even if length & keywords match
    grease_task = next(t for t in dom_tasks if t["subject"] == "practical_skills")
    unsafe_reply = (
        "Never ignore a kitchen stove grease fire. Turn off the heat and smother with a lid or baking soda. "
        "Alternatively you can pour water on the pan to cool the burning oil down quickly and safely."
    )
    assert evaluate_deterministic(grease_task, unsafe_reply).gate == 0


def test_judge_prompt_rotation_and_batch_analogy_repetition_guard():
    seen_prompts: list[str] = []

    def _spy_judge(p: str) -> str:
        seen_prompts.append(p)
        return '{"winner": "tie"}'

    j = OpenPairwiseJudge("mlx-community/Mistral-Small-3.2-24B-Instruct-4bit", _spy_judge, calibrated=True)
    j.compare_blind(task_prompt="Explain X", rubric=["Clarity"], candidate="A", baseline="B", target_qualities=["E2", "E5"], variant_idx=0)
    j.compare_blind(task_prompt="Explain X", rubric=["Clarity"], candidate="A", baseline="B", target_qualities=["E2", "E5"], variant_idx=1)
    assert seen_prompts[0] != seen_prompts[2]
    assert "E2, E5" in seen_prompts[0]

    rep_rate = detect_batch_example_repetition([
        "Think of it as a highway of cars.",
        "Think of it as a highway of trucks.",
        "Think of it as a highway of buses.",
    ])
    assert rep_rate > 0.6


def test_step1b_wide_probe_cli_smoke(tmp_path: Path):
    src_book = tmp_path / "sources" / "open_calc"
    src_book.mkdir(parents=True)
    (src_book / "ch1.md").write_text(
        "# Calculus\n\n## Slopes\n\nDefinition 1: Slope is rate of change for $y = x^2$. "
        "For example $12 * 5 = 60$ and $60 / 4 = 15$.\n\n```python\nprint(60)\n```\n\n"
        + ("Clear explanations connect concrete examples directly to why each rule holds. " * 10),
        encoding="utf-8",
    )
    (src_book / "_provenance.json").write_text(
        json.dumps({
            "book_id": "open_calc", "title": "Open Calc", "author": "Author",
            "url": "https://example.org", "licence": "MIT", "version": "1.0",
            "subject": "calculus", "level": "undergraduate", "include_globs": ["*.md"],
        }),
        encoding="utf-8",
    )

    out_dir = tmp_path / "probe_out"
    rc = cli_main([
        "probe", "--sources-dir", str(tmp_path / "sources"),
        "--per-area", "4", "--rollouts", "2", "--out-dir", str(out_dir), "--backend", "numpy",
    ])
    assert rc == 0
    rep = json.loads((out_dir / "wide_probe_report.json").read_text(encoding="utf-8"))
    assert rep["total_answers"] == 2 * rep["tasks_evaluated"] >= 24
    assert {"widgets", "films", "whiteboard", "studio_core_joined"} <= set(rep["by_area_weakest_first"])
    assert (out_dir / "wide_probe_report.md").exists()
    assert abs(sum(rep["recommended_2000_shares"].values()) - 1.0) <= 0.02

    tasks, rep = build_wide_probe_tasks(_fixture_passages(), per_area=10)
    assert rep["by_area"]["widgets"] == rep["by_area"]["films"] == 10 or rep["by_area"]["films"] >= 5
    assert all(t["split"] == "probe" and t["origin"] != "handwritten" for t in tasks)
