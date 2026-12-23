"""The wide catalogue of open texts: every link is a line in configs/sources/*.tsv.

github.tsv       teaching repositories, each pinned to a commit from before 30 November 2022
gutenberg.tsv    public-domain books (authors who died in 1965 or earlier, works long out of copyright)
articles.tsv     open-access review articles, CC BY
young_minds.tsv  science articles written for children, CC BY
siyavula.tsv     school textbook pages, CC BY

The date limit keeps out text written by today's chat models. The licence is read again from the
download itself and a source that no longer carries it is refused. Each web host is asked politely:
one request at a time with a pause. Everything can be stopped and started again.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from qwen_rl.generator.fetch import _http_get, strip_gutenberg
from qwen_rl.provenance import is_green_licence

CATALOGUE = Path(__file__).resolve().parents[2] / "configs" / "sources"
KINDS = ("github", "gutenberg", "articles", "young_minds", "siyavula", "medlineplus")
MEDLINEPLUS_URL = "https://medlineplus.gov/download/ghr-summaries.xml"

# What the licence file of a repository must say, and what it must not say.
_LICENCE_MARKS = {
    "CC BY": r"creative\s+commons\s+attribution|attribution\s+[34]\.0|creativecommons\.org/licenses/by/|\bCC[- ]BY\b",
    "CC0": r"\bCC0\b|public\s+domain",
    "MIT": r"permission\s+is\s+hereby\s+granted|\bMIT\s+licen[sc]e",
    "BSD": r"redistributions?\s+(?:and\s+use|of\s+source)|\bBSD\b",
    "Apache": r"apache\s+licen[sc]e",
}
_BLOCKED_MARKS = re.compile(r"share-?alike|non-?commercial|no-?deriv", re.I)


def read_rows(kind: str, folder: Path | None = None) -> list[dict[str, str]]:
    path = (folder or CATALOGUE) / f"{kind}.tsv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _save(folder: Path, **meta: Any) -> None:
    ok, why = is_green_licence(meta["licence"])
    if not ok:
        raise ValueError(why)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "_provenance.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def licence_found(folder: Path, licence: str, repo: str = "") -> bool:
    """Does the repository itself carry the licence we recorded for it?

    Some projects rewrote their history, and an old commit then has no licence file. For those the
    licence the project states today, on its main branch, is read.
    """
    files = [p for p in sorted(folder.iterdir()) if p.is_file() and re.match(r"(?i)(un)?licen[sc]e|copying|readme|terms", p.name)]
    mark = next(v for k, v in _LICENCE_MARKS.items() if licence.startswith(k))
    for p in files:
        text = p.read_text(encoding="utf-8", errors="ignore")
        if not p.name.lower().startswith("readme") and _BLOCKED_MARKS.search(text[:400]):
            return False
        if re.search(mark, text, re.I):
            return True
    for name in ("LICENSE.md", "LICENSE") if repo else ():
        try:
            text = _http_get(f"https://raw.githubusercontent.com/{repo}/HEAD/{name}").decode("utf-8", errors="ignore")
        except OSError:
            continue
        return bool(re.search(mark, text, re.I)) and not _BLOCKED_MARKS.search(text[:400])
    return False


def fetch_repo(row: dict[str, str], out: Path) -> str:
    """Only the text files we need, at exactly the pinned commit: no history, no pictures."""
    dest = out / "github" / slug(row["repo"])
    if (dest / ".done").exists():
        return "cached"
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)

    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(dest), *args], check=True, capture_output=True, timeout=900)

    git("init", "--quiet")
    git("remote", "add", "origin", f"https://github.com/{row['repo']}.git")
    git("config", "core.sparseCheckout", "true")
    wanted = [*row["files"].split(), "/LICEN*", "/licen*", "/COPYING*", "/README*", "/TERMS*"]
    (dest / ".git" / "info").mkdir(exist_ok=True)
    (dest / ".git" / "info" / "sparse-checkout").write_text("\n".join(wanted) + "\n")
    git("fetch", "--quiet", "--depth", "1", "--filter=blob:none", "origin", row["commit"])
    git("checkout", "--quiet", "FETCH_HEAD")
    if not licence_found(dest, row["licence"], row["repo"]):
        shutil.rmtree(dest)
        return f"refused: {row['licence']} not found in the repository"
    shutil.rmtree(dest / ".git")
    globs = [g.lstrip("/") for g in row["files"].split() if not g.startswith("!")]
    meta = dict(title=row["title"], author=row["author"], url=f"https://github.com/{row['repo']}/tree/{row['commit']}", licence=row["licence"],
                version=row["commit"], subject=row["subject"], level=row["level"], year=row.get("year", ""))
    if row["repo"] == "factbook/factbook.json":  # one book per region of the world
        for region in sorted(p for p in dest.iterdir() if p.is_dir() and any(p.glob("*.json"))):
            _save(region, **{**meta, "book_id": f"factbook-{region.name}", "title": f"The World Factbook, {region.name.replace('-', ' ')}"}, include_globs=["*.json"])
    else:
        _save(dest, book_id=slug(row["repo"]), include_globs=globs, **meta)
    (dest / ".done").touch()
    return "ok"


def fetch_gutenberg(row: dict[str, str], out: Path) -> str:
    i, dest = row["id"], out / "gutenberg" / row["id"]
    if (dest / "_provenance.json").exists():
        return "cached"
    tries = [(f"https://gutenberg.pglaf.org/cache/epub/{i}/pg{i}.txt", "source.txt"), (f"https://www.gutenberg.org/files/{i}/{i}-t/{i}-t.tex", "source.tex"),
             (f"https://www.gutenberg.org/cache/epub/{i}/pg{i}-images.html", "source.html")]
    for url, name in tries:
        try:
            raw = _http_get(url, delay_s=2.0).decode("utf-8", errors="ignore")
        except OSError:
            time.sleep(2.0)
            continue
        if re.search(r"this is a copyrighted project gutenberg", raw[:4000], re.I):
            return "refused: this edition is under copyright"
        dest.mkdir(parents=True, exist_ok=True)
        (dest / name).write_text(strip_gutenberg(raw), encoding="utf-8")
        _save(dest, book_id=f"gutenberg-{i}", title=row["title"], author=row["author"], url=f"https://www.gutenberg.org/ebooks/{i}", licence="Public Domain",
              version=f"ebook {i}", subject=row["subject"], level=row["level"], year=row["year"], include_globs=[name])
        return "ok"
    return "error: no text, TeX or HTML edition answered"


_CC_BY_URL = re.compile(r"creativecommons\.org/licenses/by/\d", re.I)


def _cc_by(text: str) -> bool:
    return bool(_CC_BY_URL.search(text) or re.search(r"creative\s+commons\s+attribution\s+(?:4\.0\s+(?:international\s+)?|international\s+)?licen[sc]e\s*\(?(?:CC[- ]BY)?", text, re.I)) and not _BLOCKED_MARKS.search(text)


def fetch_article(row: dict[str, str], out: Path) -> str:
    dest = out / "articles" / row["pmcid"]
    if (dest / "_provenance.json").exists():
        return "cached"
    raw = _http_get(f"https://www.ebi.ac.uk/europepmc/webservices/rest/{row['pmcid']}/fullTextXML", delay_s=10.0).decode("utf-8", errors="ignore")
    permissions = " ".join(re.findall(r"<license\b.*?</license>", raw, re.S))
    if not _cc_by(permissions):
        return "refused: CC BY not found in the article"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "article.xml").write_text(raw, encoding="utf-8")
    _save(dest, book_id=f"article-{row['pmcid'].lower()}", title=row["title"], author=row["author"], url=f"https://europepmc.org/article/PMC/{row['pmcid']}", licence="CC BY 4.0",
          version=row["pmcid"], subject=row["subject"], level=row["level"], year=row["year"], include_globs=["article.xml"])
    return "ok"


def fetch_young_minds(row: dict[str, str], out: Path) -> str:
    dest = out / "young_minds" / slug(row["doi"].split("/")[-1])
    if (dest / "_provenance.json").exists():
        return "cached"
    page = dest / "article.html"
    url = f"https://kids.frontiersin.org/articles/{row['doi']}"
    raw = page.read_text(encoding="utf-8", errors="ignore") if page.exists() else _http_get(url, delay_s=2.0).decode("utf-8", errors="ignore")
    if not re.search(r"creative commons attribution|creativecommons\.org/licenses/by/", raw, re.I):
        return "refused: CC BY not found on the page"
    dest.mkdir(parents=True, exist_ok=True)
    page.write_text(raw, encoding="utf-8")
    _save(dest, book_id=slug("young-minds-" + row["doi"].split("/")[-1]), title=row["title"], author=row["author"], url=url, licence="CC BY 4.0", version=row["doi"],
          subject=row["subject"], level="school", year=row["year"], include_globs=["article.html"])
    return "ok"


def fetch_siyavula(row: dict[str, str], out: Path) -> str:
    subject_name, grade, chapter, page = row["page"].split("/")
    dest = out / "siyavula" / slug(f"{subject_name}-{grade}-{chapter}")
    target = dest / f"{slug(page)}.html"
    if target.exists():
        return "cached"
    raw = _http_get(f"https://www.siyavula.com/read/za/{row['page']}", delay_s=3.0).decode("utf-8", errors="ignore")
    if not _CC_BY_URL.search(raw):
        return "refused: CC BY not found on the page"
    dest.mkdir(parents=True, exist_ok=True)
    target.write_text(raw, encoding="utf-8")
    # A whole grade of a school subject is one book, so its chapters never sit on both sides of a split.
    _save(dest, book_id=slug(f"siyavula-{subject_name}-{grade}-{row['subject']}"), title=f"Siyavula: {row['title']}", author="Siyavula and volunteers",
          url=f"https://www.siyavula.com/read/za/{subject_name}/{grade}/{chapter}", licence="CC BY 3.0", version="read online", subject=row["subject"], level="school " + grade,
          include_globs=["*.html"])
    return "ok"


def fetch_medlineplus(row: dict[str, str], out: Path) -> str:
    dest = out / "medlineplus"
    if (dest / "_provenance.json").exists():
        return "cached"
    raw = _http_get(MEDLINEPLUS_URL)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "summaries.xml").write_bytes(raw)
    _save(dest, book_id="medlineplus-genetics", title="MedlinePlus Genetics: health conditions", author="US National Library of Medicine", url=MEDLINEPLUS_URL, licence="Public Domain",
          version="summaries", subject="medicine_health", level="undergraduate", include_globs=["summaries.xml"])
    return "ok"


_FETCH: dict[str, tuple[Callable[[dict[str, str], Path], str], int]] = {
    "github": (fetch_repo, 3), "gutenberg": (fetch_gutenberg, 1), "articles": (fetch_article, 1),
    "young_minds": (fetch_young_minds, 1), "siyavula": (fetch_siyavula, 1), "medlineplus": (fetch_medlineplus, 1),
}


def fetch_open_sources(out_root: str | Path, *, only: list[str] | None = None, say: Callable[[str], None] = print) -> dict[str, Any]:
    """Download the whole catalogue. Different hosts run side by side, one host never gets more than its share."""
    out = Path(out_root)
    out.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, str]] = {}

    def one(kind: str, row: dict[str, str]) -> tuple[str, str]:
        name = next(iter(row.values()))
        for wait in (0, 5, 30):
            time.sleep(wait)
            try:
                return name, _FETCH[kind][0](row, out)
            except Exception as e:  # a single dead link must not stop the rest
                detail = getattr(e, "stderr", b"") or b""
                error = f"error: {str(e)[:120]} {detail.decode(errors='ignore')[-160:]}".strip()
        return name, error

    def host(kind: str) -> None:
        rows = [{"name": "medlineplus"}] if kind == "medlineplus" else read_rows(kind)
        done: dict[str, str] = {}
        with ThreadPoolExecutor(_FETCH[kind][1]) as pool:
            for n, (name, status) in enumerate(pool.map(lambda r: one(kind, r), rows), 1):
                done[name] = status
                if status not in ("ok", "cached"):
                    say(f"{kind} {name}: {status}")
                if n % 50 == 0 or n == len(rows):
                    say(f"{kind}: {n} of {len(rows)}")
        results[kind] = done

    kinds = [k for k in KINDS if not only or k in only]
    with ThreadPoolExecutor(len(kinds)) as pool:
        list(pool.map(host, kinds))
    report = {k: {"counts": dict(Counter(v.split(":")[0] for v in d.values())), "problems": {n: s for n, s in d.items() if s not in ("ok", "cached")}} for k, d in results.items()}
    (out / "open_sources_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def sources_markdown() -> str:
    """SOURCES.md: every link, by subject."""
    lines: dict[str, list[str]] = {}

    def add(subject: str, title: str, url: str, author: str, licence: str, extra: str = "") -> None:
        title = title.replace("[", "(").replace("]", ")").replace("|", "/")
        lines.setdefault(subject, []).append(f"- [{title}]({url}), {author}. {licence}{', ' + extra if extra else ''}")

    for r in read_rows("github"):
        add(r["subject"], r["title"], f"https://github.com/{r['repo']}/tree/{r['commit']}", r["author"], r["licence"])
    for r in read_rows("gutenberg"):
        year = int(r["year"])
        add(r["subject"], r["title"], f"https://www.gutenberg.org/ebooks/{r['id']}", r["author"], "Public domain", f"{-year} BCE" if year < 0 else str(year))
    seen = set()
    for r in read_rows("siyavula"):
        chapter = "/".join(r["page"].split("/")[:3])
        if chapter not in seen:
            seen.add(chapter)
            add(r["subject"], "Siyavula: " + r["title"], f"https://www.siyavula.com/read/za/{chapter}", "Siyavula and volunteers", "CC BY 3.0")
    for r in read_rows("articles"):
        add(r["subject"], r["title"], f"https://europepmc.org/article/PMC/{r['pmcid']}", r["author"], "CC BY", r["year"])
    for r in read_rows("young_minds"):
        add(r["subject"], r["title"], f"https://kids.frontiersin.org/articles/{r['doi']}", r["author"], "CC BY 4.0", f"{r['year']}, for children")
    add("medicine_health", "MedlinePlus Genetics: health conditions", MEDLINEPLUS_URL, "US National Library of Medicine", "Public domain")
    total = sum(map(len, lines.values()))
    head = [f"# Open sources: {total} links in {len(lines)} subjects", "",
            "Made from `configs/sources/*.tsv` by `python -m qwen_rl.cli list-sources`. Download all of them with `fetch-sources`.",
            "The older pinned books and arXiv papers are in `configs/sources_manifest.yaml`.", "",
            "Only public domain, CC0, CC BY, MIT, BSD and Apache texts are used. Repositories are pinned to a commit from before",
            "30 November 2022 and articles were published before the end of 2022, so none of it was written by a chat model.", ""]
    head += [f"- [{s.replace('_', ' ')}](#{s.replace('_', '-')}): {len(v)}" for s, v in sorted(lines.items())]
    body = [x for s, v in sorted(lines.items()) for x in ["", f"## {s.replace('_', ' ')}", "", *v]]
    return "\n".join(head + body) + "\n"
