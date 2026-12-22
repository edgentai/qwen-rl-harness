"""Fetch pinned GREEN open sources (GitHub repos, CC BY arXiv texts, school/public-domain books).

Rules enforced:
- arXiv requests wait 15 seconds between calls and verify CC BY / CC0 on the /abs/ page first.
- GitHub repos are cloned and checked out at exact pinned commit SHAs from configs/sources_manifest.yaml.
- Project Gutenberg files strip the Gutenberg header/footer trademark text.
- Never downloads or touches mentor files, scaling-book, OpenStax, CK-12, or NCERT.
"""

from __future__ import annotations

import gzip
import io
import json
import re
import subprocess
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import yaml

from qwen_rl.provenance import is_green_licence

_GUTENBERG_START = re.compile(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I | re.S)
_GUTENBERG_END = re.compile(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*", re.I | re.S)


def strip_gutenberg(text: str) -> str:
    """Remove Project Gutenberg header/footer and trademark wording."""
    m = _GUTENBERG_START.search(text)
    if m:
        text = text[m.end():]
    m2 = _GUTENBERG_END.search(text)
    if m2:
        text = text[:m2.start()]
    return text.strip()


def _http_get(url: str, delay_s: float = 0.0, max_bytes: int = 60_000_000) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (qwen-rl open educational text collector)"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read(max_bytes + 1)
    if delay_s > 0:
        time.sleep(delay_s)
    if len(data) > max_bytes:
        raise ValueError(f"response exceeded {max_bytes} bytes: {url}")
    return data


def fetch_git_repo(entry: dict[str, Any], out_root: Path) -> dict[str, Any]:
    ok, why = is_green_licence(entry.get("licence", ""))
    if not ok:
        return {"id": entry["id"], "status": f"blocked: {why}"}
    dest = out_root / entry["id"]
    if not dest.exists():
        subprocess.run(["git", "clone", "--quiet", entry["url"], str(dest)], check=True)
    if entry.get("commit"):
        subprocess.run(["git", "-C", str(dest), "checkout", "--quiet", entry["commit"]], check=True)
    rev = subprocess.check_output(["git", "-C", str(dest), "rev-parse", "--short", "HEAD"], text=True).strip()
    meta = {
        "book_id": entry["id"],
        "title": entry["title"],
        "author": entry["author"],
        "url": entry["url"],
        "licence": entry["licence"],
        "version": rev,
        "subject": entry["subject"],
        "level": entry["level"],
        "include_globs": entry.get("include_globs", ["**/*.md", "**/*.tex", "**/*.ipynb"]),
    }
    (dest / "_provenance.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"id": entry["id"], "status": "ok", "version": rev}


def fetch_arxiv_item(entry: dict[str, Any], out_root: Path, delay_s: float = 15.0) -> dict[str, Any]:
    aid = str(entry["id"])
    dest = out_root / "arxiv" / aid
    if (dest / "_provenance.json").exists():
        return {"id": aid, "status": "cached"}
    html = _http_get(f"https://arxiv.org/abs/{aid}", delay_s=delay_s).decode("utf-8", errors="ignore")
    lic_match = re.search(r"creativecommons\.org/(licenses/by/\d(?:\.\d)?|publicdomain/zero)[^\"]*", html)
    if not lic_match or not is_green_licence(lic_match.group(0))[0]:
        return {"id": aid, "status": "skipped: licence not CC BY or CC0 on arXiv abs page"}
    licence = "CC0" if "publicdomain/zero" in lic_match.group(0) else "CC BY 4.0"
    title_m = re.search(r'citation_title"\s+content="([^"]+)"', html)
    author_ms = re.findall(r'citation_author"\s+content="([^"]+)"', html)
    ver_m = re.search(r"\[v(\d+)\]", html)
    title = re.sub(r"\s+", " ", title_m.group(1)) if title_m else entry.get("title", aid)
    author = ", ".join(author_ms[:4]) + (" et al." if len(author_ms) > 4 else "") if author_ms else "arXiv authors"
    version = f"{aid}v{ver_m.group(1)}" if ver_m else aid

    raw = _http_get(f"https://arxiv.org/e-print/{aid}", delay_s=delay_s)
    if raw[:4] == b"%PDF":
        return {"id": aid, "status": "skipped: PDF only, no LaTeX source"}
    dest.mkdir(parents=True, exist_ok=True)
    extracted = 0
    try:
        with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
            for member in tf.getmembers():
                if member.isfile() and member.name.lower().endswith((".tex", ".py", ".txt", ".md")):
                    tf.extract(member, dest, filter="data")
                    extracted += 1
    except tarfile.ReadError:
        (dest / "main.tex").write_bytes(gzip.decompress(raw))
        extracted = 1
    meta = {
        "book_id": f"arxiv-{aid}",
        "title": title,
        "author": author,
        "url": f"https://arxiv.org/abs/{aid}",
        "licence": licence,
        "version": version,
        "subject": entry.get("subject", "general"),
        "level": entry.get("level", "graduate"),
        "include_globs": ["**/*.tex", "**/*.md", "**/*.py"],
    }
    (dest / "_provenance.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"id": aid, "status": "ok", "files": extracted, "version": version}


def fetch_text_or_web_item(entry: dict[str, Any], out_root: Path, delay_s: float = 2.0) -> dict[str, Any]:
    ok, why = is_green_licence(entry.get("licence", ""))
    if not ok:
        return {"id": entry["id"], "status": f"blocked: {why}"}
    dest = out_root / entry["id"]
    if (dest / "_provenance.json").exists():
        return {"id": entry["id"], "status": "cached"}
    raw = _http_get(entry["url"], delay_s=delay_s).decode("utf-8", errors="ignore")
    dest.mkdir(parents=True, exist_ok=True)
    is_html = "<html" in raw[:1000].lower() or "<!doctype html" in raw[:1000].lower()
    if entry.get("strip_gutenberg_trademark"):
        raw = strip_gutenberg(raw)
    fname = "source.html" if is_html else "source.txt"
    (dest / fname).write_text(raw, encoding="utf-8")
    meta = {
        "book_id": entry["id"],
        "title": entry["title"],
        "author": entry["author"],
        "url": entry["url"],
        "licence": entry["licence"],
        "version": time.strftime("%Y-%m-%d"),
        "subject": entry["subject"],
        "level": entry["level"],
        "include_globs": [fname],
    }
    (dest / "_provenance.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"id": entry["id"], "status": "ok", "file": fname, "chars": len(raw)}


def fetch_all(manifest_path: str | Path, out_root: str | Path, *, skip_arxiv: bool = False) -> dict[str, Any]:
    manifest = yaml.safe_load(Path(manifest_path).read_text(encoding="utf-8"))
    out = Path(out_root)
    out.mkdir(parents=True, exist_ok=True)
    delay = float(manifest.get("arxiv_delay_seconds", 15))
    report: dict[str, list[dict[str, Any]]] = {"git_repos": [], "arxiv_cc_by": [], "school_and_public_domain": []}
    for entry in manifest.get("git_repos", []):
        try:
            report["git_repos"].append(fetch_git_repo(entry, out))
        except Exception as e:
            report["git_repos"].append({"id": entry["id"], "status": f"error: {str(e)[:160]}"})
    if not skip_arxiv:
        for entry in manifest.get("arxiv_cc_by", []):
            try:
                report["arxiv_cc_by"].append(fetch_arxiv_item(entry, out, delay_s=delay))
            except Exception as e:
                report["arxiv_cc_by"].append({"id": entry["id"], "status": f"error: {str(e)[:160]}"})
    for entry in manifest.get("school_and_public_domain", []):
        try:
            report["school_and_public_domain"].append(fetch_text_or_web_item(entry, out))
        except Exception as e:
            report["school_and_public_domain"].append({"id": entry["id"], "status": f"error: {str(e)[:160]}"})
    (out / "fetch_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
