"""Tests for corpus cleaning, passage cutting, splits, task generation, and scorer self-audit."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from qwen_rl.generator.clean import (
    clean_html,
    clean_latex,
    clean_markdown,
    clean_notebook,
    cut_passages,
    load_passages_from_sources,
    passages_from_documents,
    tag_passage,
)
from qwen_rl.generator.fetch import strip_gutenberg
from qwen_rl.generator.learners import all_learner_ids
from qwen_rl.generator.pipeline import build_tasks_file, build_tasks_from_passages, find_leaks
from qwen_rl.train.loop import load_tasks_jsonl
from qwen_rl.generator.splits import assign_split
from qwen_rl.rewards.scorer import audit_tasks_scorers


def _sample_green_docs() -> list[dict]:
    """Rich multi-subject GREEN synthetic open-textbook fixtures covering formulas, Python code,
    arithmetic tables, proofs, definitions, and biology (held-out subject)."""
    math_text = """# Linear Transformations and Derivatives

## Section 1: Slope and Rates of Change

Definition 1: The derivative of a function measures its instantaneous rate of change at a point.
For a smooth curve $y = x^2 + 3x + 2$, we compute the slope step by step using concrete numbers.
For example, $12 * 4 = 48$ total samples split across $6$ batches gives $48 / 6 = 8$ items per batch.
Consider a figure showing how the secant line tilts toward the tangent line as $h$ shrinks toward zero.

$$
\\frac{d}{dx}(x^2 + 3x) = 2x + 3
$$

Therefore, at $x = 5$, the slope is $2 * 5 + 3 = 13$. Hence, doubling the step changes the linear approximation proportionally.

| Parameter | Value | Units |
| --- | --- | --- |
| Learning rate | 0.01 | step |
| Batch size | 32 | samples |

```python
xs = [1, 2, 3, 4]
sq = [x * x + 3 * x for x in xs]
print(sum(sq))
```

## Section 2: Proof of Linearity of Expectation

Theorem 2: For any two random variables $X$ and $Y$ with finite expectations, $E[X + Y] = E[X] + E[Y]$.
Proof. Let us expand the sum over all elementary outcomes in the sample space. Notice that $24 + 18 = 42$ and $42 / 3 = 14$ confirms the sample average on a finite table.
Because finite sums can be reordered freely, the expectation of a sum splits cleanly into the sum of expectations without needing independence. Q.E.D.

```python
vals = [10, 20, 30, 40]
mean_val = sum(vals) / len(vals)
print(round(mean_val, 2))
```
"""
    cs_text = """# Data Structures and Scaling Calculations

## Section 1: Memory Bandwidth and Arithmetic Intensity

Definition 1: Arithmetic intensity is defined as the ratio of floating-point operations to bytes moved from memory.
When an accelerator transfers $256$ bytes to execute $512$ operations, the ratio is $512 / 256 = 2$ flops per byte.
Suppose a matrix multiply handles $16 * 8 = 128$ elements per tile across $4$ tiles, giving $128 * 4 = 512$ elements total.
Look at Figure 1 to compare compute-bound and memory-bound regimes across batch sizes.

```python
flops = 512
bytes_moved = 256
intensity = flops // bytes_moved
print(intensity)
```

## Section 2: Hash Tables and Load Factor

A hash table stores keys in buckets indexed by a hash function. When $60$ keys sit inside $12$ buckets, the average load factor is $60 / 12 = 5$ keys per bucket.
Resizing doubles the bucket array so lookups stay $O(1)$ on average.

```python
keys = 60
buckets = 12
print(keys // buckets)
```
"""
    bio_text = """# Cell Metabolism and Energy Budgets

## Section 1: ATP Yield in Glycolysis

Definition 1: Glycolysis converts one six-carbon glucose molecule into two three-carbon pyruvate molecules.
In the investment phase the cell spends $2$ ATP, and in the payoff phase it produces $4$ ATP, leaving a net yield of $4 - 2 = 2$ ATP per glucose.
Across $15$ glucose molecules, the pathway yields $15 * 2 = 30$ net ATP molecules and $15 * 2 = 30$ NADH molecules.
See Diagram 2 for how enzymes regulate flux at phosphofructokinase.

```python
glucose = 15
net_atp = glucose * 2
print(net_atp)
```
"""
    return [
        {
            "book_id": "open_calc_01",
            "title": "Open Calculus Notes",
            "author": "Test Author A",
            "url": "https://example.org/calc",
            "licence": "CC BY 4.0",
            "version": "1.0",
            "subject": "calculus",
            "level": "undergraduate",
            "text": math_text,
        },
        {
            "book_id": "open_cs_01",
            "title": "Open Systems Notes",
            "author": "Test Author B",
            "url": "https://example.org/cs",
            "licence": "MIT",
            "version": "1.0",
            "subject": "computer_science",
            "level": "undergraduate",
            "text": cs_text,
        },
        {
            "book_id": "open_bio_01",
            "title": "Open Cell Biology",
            "author": "Test Author C",
            "url": "https://example.org/bio",
            "licence": "Public Domain",
            "version": "1.0",
            "subject": "biology",
            "level": "class_12",
            "text": bio_text,
        },
    ]


def test_cleaners_strip_cruft_and_preserve_content():
    tex = r"""
    \documentclass{book}
    \begin{document}
    \section{Vectors}
    % secret comment
    A vector has length $\sqrt{x^2+y^2}$.
    \begin{equation}
    a + b = c
    \end{equation}
    \begin{figure}\includegraphics{fig1.png}\end{figure}
    \end{document}
    """
    cleaned_tex = clean_latex(tex)
    assert "## Vectors" in cleaned_tex
    assert "a + b = c" in cleaned_tex
    assert "secret comment" not in cleaned_tex
    assert "includegraphics" not in cleaned_tex

    nb_raw = json.dumps({
        "metadata": {"kernelspec": {"language": "python"}},
        "cells": [
            {"cell_type": "markdown", "source": ["# Heading\n", "![img](x.png)\n", "Real prose."]},
            {"cell_type": "code", "source": ["%matplotlib inline\n", "x = 2 + 2\n", "print(x)\n"]},
        ],
    })
    cleaned_nb = clean_notebook(nb_raw)
    assert "# Heading" in cleaned_nb
    assert "![img]" not in cleaned_nb
    assert "%matplotlib" not in cleaned_nb
    assert "```python\nx = 2 + 2\nprint(x)\n```" in cleaned_nb

    mdx = "---\ntitle: Hi\n---\nimport X from 'y';\n\n## Intro\n![pic](a.png)\nBody text."
    cleaned_md = clean_markdown(mdx)
    assert "import X" not in cleaned_md
    assert "![pic]" not in cleaned_md
    assert "## Intro" in cleaned_md

    html = "<html><body><nav>Menu</nav><main><h1>Title</h1><p>Hello world.</p><pre>x = 1</pre></main></body></html>"
    cleaned_h = clean_html(html)
    assert "Menu" not in cleaned_h
    assert "# Title" in cleaned_h
    assert "Hello world." in cleaned_h
    assert "x = 1" in cleaned_h

    pg = "Header\n*** START OF THE PROJECT GUTENBERG EBOOK DEMO ***\nChapter 1 text.\n*** END OF THE PROJECT GUTENBERG EBOOK DEMO ***\nFooter"
    assert strip_gutenberg(pg) == "Chapter 1 text."


def test_cut_passages_never_splits_inside_code_or_math():
    text = (
        "## Big Section\n\n"
        + ("Word " * 70) + "\n\n"
        "```python\n"
        "# Heading-like comment inside code\n"
        "x = 1\n\n"
        "y = 2\n"
        "```\n\n"
        "$$\n"
        "# Not a heading\n"
        "a + b = c\n"
        "$$\n\n"
        + ("More words " * 40)
    )
    pieces = cut_passages(text, min_words=20, max_words=100)
    assert pieces
    for _, body in pieces:
        # Every code fence and $$ block inside any piece must be balanced
        assert body.count("```") % 2 == 0
        assert body.count("$$") % 2 == 0


def test_tag_passage_detects_all_content_types():
    sample = (
        "Definition 1: Proof. Theorem 1.\n"
        "$$\na = b + c\n$$\nTherefore, $12 * 3 = 36$. See Figure 1.\n"
        "| a | b |\n| --- | --- |\n| 1 | 2 |\n"
        "```python\nprint(36)\n```"
    )
    tags = tag_passage(sample)
    for expected in ("formula", "derivation", "numbers", "code", "python", "proof", "definition", "table", "visual_opportunity"):
        assert expected in tags


def test_assign_split_isolates_whole_books_and_a_subject():
    assert assign_split(book_id="b1", subject="biology") == "heldout_subject"
    # Same book always maps to same split across all passages
    s1 = assign_split(book_id="consistent_book", subject="calculus")
    s2 = assign_split(book_id="consistent_book", subject="calculus")
    assert s1 == s2
    assert s1 in ("train", "val", "test")


def test_full_pipeline_and_scorer_self_audit(tmp_path: Path):
    # Write fixture sources including ONE blocked folder (`mentor/`) and ONE blocked licence (CC BY-SA)
    # to confirm load_passages_from_sources silently skips them!
    docs = _sample_green_docs()
    for d in docs:
        bdir = tmp_path / "books" / d["book_id"]
        bdir.mkdir(parents=True)
        (bdir / "chapter.md").write_text(d["text"], encoding="utf-8")
        (bdir / "_provenance.json").write_text(
            json.dumps({
                "book_id": d["book_id"], "title": d["title"], "author": d["author"],
                "url": d["url"], "licence": d["licence"], "version": d["version"],
                "subject": d["subject"], "level": d["level"], "include_globs": ["*.md"],
            }),
            encoding="utf-8",
        )

    # Disallowed 1: mentor/
    mentor_dir = tmp_path / "mentor" / "secret_notes"
    mentor_dir.mkdir(parents=True)
    (mentor_dir / "n.md").write_text("# Mentor\n" + "secret " * 120, encoding="utf-8")
    (mentor_dir / "_provenance.json").write_text(
        json.dumps({"book_id": "mentor_notes", "title": "M", "author": "M", "url": "https://x", "licence": "MIT", "version": "1"}),
        encoding="utf-8",
    )

    # Disallowed 2: CC BY-SA
    sa_dir = tmp_path / "books" / "wiki_sa"
    sa_dir.mkdir(parents=True)
    (sa_dir / "w.md").write_text("# Wiki\n" + "share alike " * 120, encoding="utf-8")
    (sa_dir / "_provenance.json").write_text(
        json.dumps({"book_id": "wiki_sa", "title": "W", "author": "W", "url": "https://x", "licence": "CC BY-SA 4.0", "version": "1"}),
        encoding="utf-8",
    )

    passages = load_passages_from_sources(tmp_path, min_words=30)
    book_ids = {p.source.book_id for p in passages}
    assert "mentor_notes" not in book_ids
    assert "wiki_sa" not in book_ids
    assert {"open_calc_01", "open_cs_01", "open_bio_01"} <= book_ids

    out_jsonl = tmp_path / "tasks.jsonl"
    report_json = tmp_path / "report.json"
    rep = build_tasks_file(
        sources_dir=tmp_path,
        out_path=out_jsonl,
        target_count=120,
        seed=42,
        heldout_subject="biology",
        heldout_learner="class_8",
        report_path=report_json,
        run_code_sandbox=True,
    )
    assert rep["total_tasks"] >= 60
    assert {"train", "val", "test", "heldout_subject", "handwritten"} <= set(rep["by_split"])
    assert len(all_learner_ids()) == 11

    tasks = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert find_leaks(tasks) == []
    assert len({t["id"] for t in tasks}) == len({t["prompt"] for t in tasks}) == len(tasks)
    fixed = [t for t in tasks if t["origin"] == "handwritten"]
    assert fixed and all(t["split"] == "handwritten" and t["source"]["book_id"] == "handwritten" for t in fixed)
    # A hand-written case that someone moves into training is refused on load.
    out_bad = tmp_path / "bad.jsonl"
    out_bad.write_text(json.dumps({**fixed[0], "split": "train"}), encoding="utf-8")
    with pytest.raises(ValueError, match="evaluation"):
        load_tasks_jsonl(out_bad)
    # Training on tasks nobody measured is refused too.
    with pytest.raises(ValueError, match="baseline"):
        load_tasks_jsonl(out_jsonl, pass_rate_band=(0.2, 0.8))
    # Audit EVERY generated task's scorer: 0 golden failures and 0 cheating passes!
    audit = audit_tasks_scorers(tasks)
    assert audit["golden_checked"] >= 20
    assert audit["golden_failures_count"] == 0, f"Golden failures: {audit['golden_failures']}"
    assert audit["cheating_passes_count"] == 0, f"Cheating passes: {audit['cheating_passes']}"
    assert audit["passed"] is True

    # Reject non-GREEN documents in passages_from_documents
    with pytest.raises(ValueError):
        passages_from_documents([{**docs[0], "licence": "CC BY-NC 4.0"}])
