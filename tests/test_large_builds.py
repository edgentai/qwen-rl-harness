"""Wide sources, problem rules, the streaming builder and the task pool."""

import collections
import json
import random
from pathlib import Path

import pytest

from qwen_rl.generator import formats
from qwen_rl.generator.clean import CANONICAL_SUBJECTS, passages_from_documents
from qwen_rl.generator.jobs.from_problems import EXACT_FORMS, GATED_FORMS, problem_tasks
from qwen_rl.generator.learners import learner_for
from qwen_rl.generator.open_sources import KINDS, read_rows, sources_markdown
from qwen_rl.generator.pipeline import build_tasks_from_passages, find_leaks
from qwen_rl.generator.problems import RULES, draw
from qwen_rl.rewards.scorer import audit_tasks_scorers
from qwen_rl.train.pool import TaskPool, teaching_value, update_pass_rates


def _docs(books: int) -> list[dict]:
    subjects = ["physics", "economics", "history", "computer science", "medicine", "literature", "law", "statistics"]
    docs = []
    for i in range(books):
        rng = random.Random(i)
        words = [f"w{rng.randrange(400)}" for _ in range(1500)]
        parts = [f"## Idea {i}-{k}\n\nThe idea number {k} of book {i} says that " + " ".join(words[k * 100 : k * 100 + 100]) + ". Therefore it matters in practice." for k in range(15)]
        docs.append({"book_id": f"b{i}", "title": f"Book {i}", "author": "A", "url": f"https://ex.org/{i}", "licence": "CC BY 4.0", "version": "1",
                     "subject": subjects[i % len(subjects)], "level": ["class_9", "undergraduate", "graduate"][i % 3], "text": "\n\n".join(parts)})
    return docs


# ── sources ──────────────────────────────────────────────────────────────

def test_every_source_row_is_complete_open_and_from_before_language_models():
    for kind in KINDS:
        rows = read_rows(kind)
        if kind != "medlineplus":
            assert len(rows) > 50, kind
        keys = [tuple(r.values())[0] + r.get("commit", "") for r in rows]
        assert len(set(keys)) == len(keys), f"{kind}: a source is listed twice"
        for r in rows:
            assert r.get("subject", "medicine_health") in CANONICAL_SUBJECTS, r
            if r.get("year"):
                assert int(r["year"]) <= 2022, r
    for r in read_rows("github"):
        assert len(r["commit"]) == 40 and r["licence"] and not any(x in r["licence"].upper() for x in ("SA", "NC", "ND", "GPL")), r
    text = sources_markdown()
    assert text.count("https://") > 1000
    for s in CANONICAL_SUBJECTS:
        assert s in text or s.replace("_", " ") in text.lower(), s


# ── formats ──────────────────────────────────────────────────────────────

def test_formats_become_plain_markdown():
    rst = formats.clean_rst("Heaps\n=====\n\nSee :func:`heapq.heappush` for more.\n\n.. code-block:: python\n\n   print(1)\n\n.. image:: x.png\n\nEnd.\n")
    assert "Heaps" in rst and "```python\nprint(1)" in rst and "image::" not in rst
    xml = "<article><front><article-meta><title-group><article-title>Sleep</article-title></title-group></article-meta></front><body><sec><title>Why</title><p>Cells <italic>in vivo </italic>rest.</p></sec></body></article>"
    out = formats.clean_article_xml(xml)
    assert "Why" in out and "*in vivo* rest" in out


def test_tidy_text_keeps_code_and_formulas():
    src = ('See [the docs](https://x.org/a_(b)) and <a id="t"></a>**this**.\n\n[ref]: https://n.org\n\n```python\nx = "[a](b)"  # <br>\n```\n\n$a<b>c$\n\n'
           "```{figure} a.png\ncap\n```\n\n```note\nMind the gap.\n```\n")
    out = formats.tidy_text(src.replace("```{figure}", "```figure"))
    assert "See the docs and **this**" in out and 'x = "[a](b)"  # <br>' in out and "$a<b>c$" in out
    assert "a.png" not in out and "Mind the gap." in out and "n.org" not in out


def test_roles_become_code():
    assert formats.tidy_text("Use {class}`~.Expr` and {ref}`the guide <g>`.") == "Use `Expr` and the guide."


def test_passages_that_teach_nothing_are_left_out():
    prose = "A heap keeps the smallest item on top, so taking it is quick. " * 6
    assert formats.worth_teaching("Heaps", prose)
    assert not formats.worth_teaching("References", prose)
    assert not formats.worth_teaching("Heaps", r"\foo{a} \bar{b} \baz{c} " + prose)
    assert not formats.worth_teaching("Heaps", "https://a.org x https://b.org y " * 20)


# ── problems and people ──────────────────────────────────────────────────

def test_rules_cover_every_subject_and_draw_new_numbers():
    assert {r.subject for r in RULES.values()} == set(CANONICAL_SUBJECTS)
    rng = random.Random(4)
    for rule in RULES.values():
        seen = {json.dumps(draw(rule, rng).values, sort_keys=True, default=str) for _ in range(12)}
        assert len(seen) >= 3, f"{rule.name} hardly varies"


@pytest.mark.parametrize("area", sorted(EXACT_FORMS))
def test_right_answers_pass_and_cheats_fail(area):
    rng = random.Random(11)
    tasks = problem_tasks(EXACT_FORMS[area], rng, limit=4 * len(EXACT_FORMS[area]))
    for i, t in enumerate(tasks):
        t["id"] = f"{area}-{i}"
    assert {t["job"] for t in tasks} >= set(EXACT_FORMS[area])
    rep = audit_tasks_scorers(tasks)
    if rep["not_audited_for_a_missing_tool"]:
        pytest.skip("a tool is missing here")
    assert rep["passed"], (rep["golden_failures"], rep["cheating_passes"])


def test_judged_forms_say_so():
    from qwen_rl.rewards.trust import EXACT_JOBS
    for forms in GATED_FORMS.values():
        assert not set(forms) & set(EXACT_JOBS)


def test_learners_are_many_and_fit_the_subject():
    rng = random.Random(1)
    blocks = {learner_for(rng.choice(CANONICAL_SUBJECTS), "undergraduate", rng).prompt_block() for _ in range(600)}
    assert len(blocks) > 450


# ── builder ──────────────────────────────────────────────────────────────

def test_builder_does_not_repeat_or_leak():
    tasks, rep = build_tasks_from_passages(passages_from_documents(_docs(48)), target_count=2500, seed=3, run_code_sandbox=False)
    assert len({t["id"] for t in tasks}) == len({t["prompt"] for t in tasks}) == len(tasks) > 1200
    assert find_leaks(tasks) == [] and not rep.get("leaks")
    by_book = collections.defaultdict(set)
    for t in tasks:
        if t["origin"] == "book":
            by_book[t["source"]["book_id"]].add(t["split"] if t["split"] not in ("heldout_learner", "heldout_subject") else "held out")
    assert all(len(s - {"held out"}) <= 1 for s in by_book.values())
    train = [t for t in tasks if t["split"] == "train"]
    assert not any(t["subject"] == "biology" or t["learner"]["id"] == "class_8" for t in train)
    assert max(collections.Counter(t["subject"] for t in train).values()) <= 0.12 * len(train)
    bal = rep["balance_audit_train"]
    assert bal["rule3_school_share"]["ok_ge_30pct"] and bal["rule3_grad_plus_share"]["ok_ge_20pct"] and bal["rule4_formula_free_explanation_share"]["ok_ge_33pct"], bal
    assert bal["missing_canonical_subjects"] == []


# ── pool ─────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def task_file(tmp_path_factory) -> Path:
    tasks, _ = build_tasks_from_passages(passages_from_documents(_docs(24)), target_count=900, seed=5, run_code_sandbox=False)
    path = tmp_path_factory.mktemp("pool") / "tasks.jsonl"
    path.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in tasks), encoding="utf-8")
    return path


def test_pool_reads_the_right_tasks_and_refuses_blocked_ones(task_file, tmp_path):
    everything = {t["id"]: t for t in map(json.loads, task_file.read_text(encoding="utf-8").splitlines())}
    pool = TaskPool.open(task_file)
    assert len(pool) == sum(t["split"] == "train" for t in everything.values())
    got = pool.sample(40, random.Random(0), {})
    assert len({t["id"] for t in got}) == 40 and all(everything[t["id"]] == t for t in got)
    spread = pool.spread(60)
    assert spread == pool.spread(60) and len({t["job"] for t in spread}) == min(60, len(pool.cells()))
    t = next(iter(everything.values()))
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({**t, "source": {**t["source"], "licence": "CC BY-NC 4.0"}}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Blocked"):
        TaskPool.open(bad, split=None)


def test_pool_practises_what_is_neither_easy_nor_hopeless(task_file):
    pool = TaskPool.open(task_file)
    area = {j: next(iter(s.values()))[0]["area"] for j, s in pool.cells().items()}
    a, b = [j for j in sorted(area) if area[j] == "whiteboard"][:2]
    rates = {a: 1.0, b: 0.5}
    two = pool.only([r for r in pool.rows if r["job"] in (a, b)])
    seen = collections.Counter(t["job"] for i in range(600) for t in two.sample(1, random.Random(i), rates))
    assert 0 < seen[a] < seen[b] / 5
    assert teaching_value(None) == teaching_value(0.5) == 1 and teaching_value(0) == teaching_value(1) > 0
    update_pass_rates(rates, [(a, 0)] * 4 + [("new", 1)])
    assert rates[a] == pytest.approx(0.8) and rates["new"] == pytest.approx(0.6) and rates[b] == 0.5


def test_loop_trains_from_a_pool_and_remembers_pass_rates(task_file, tmp_path):
    from qwen_rl.config import DataConfig, LoRAConfig, OpsConfig, RLConfig, TrainConfig
    from qwen_rl.train.loop import RLTrainingLoop
    from tests.test_loop_e2e import TinyNumPyLoRABackend
    cfg = TrainConfig(name="pool", variant="A", seed=1, lora=LoRAConfig(rank=4, alpha=8.0),
                      rl=RLConfig(rollouts_per_task=2, tasks_per_round=3, guidance_lambda=0.0, piece_size=16, max_rounds=2, learning_rate=1e-3, warmup_rounds=1),
                      data=DataConfig(tasks_path="unused", pass_rate_band=None),
                      ops=OpsConfig(checkpoint_dir=str(tmp_path / "c"), results_dir=str(tmp_path / "r"), eval_every_rounds=0, sample_inspect_count=1, tts_health_url=None))
    pool = TaskPool.open(task_file)
    loop = RLTrainingLoop(cfg, TinyNumPyLoRABackend(cfg, vocab_size=64, hidden_dim=12, rank=4, rollout_text_fn=lambda task, k: (f'{{"note": "try {k}"}}', [{}])), pool, [])
    out = loop.run()
    assert out["status"] == "completed" and 0 < len(out["state"]["pass_rates"]) <= 6
    assert not any(r["job"] in {j for f in GATED_FORMS.values() for j in f} for r in loop.train_tasks.rows), "judged tasks need a judge"


def test_wide_config_trains_on_the_whole_file():
    from qwen_rl.config import load_train_config
    cfg = load_train_config(Path(__file__).parent.parent / "configs" / "wide_a.yaml")
    assert cfg.data.pass_rate_band is None and cfg.rl.max_rounds >= 1000

