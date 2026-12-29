"""Text the app shows from the repository's own documents, so the app and the docs never differ."""

from __future__ import annotations

import posixpath
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def section(markdown: str, heading: str) -> str:
    """The body under ``heading`` (e.g. "## Results") up to the next heading of the same or a
    higher level; "" when the heading is missing."""
    level = len(heading) - len(heading.lstrip("#"))
    lines = markdown.splitlines()
    try:
        start = next(i for i, ln in enumerate(lines) if ln.strip() == heading.strip())
    except StopIteration:
        return ""
    out = []
    for ln in lines[start + 1 :]:
        m = re.match(r"^(#+)\s", ln)
        if m and len(m.group(1)) <= level:
            break
        out.append(ln)
    return "\n".join(out).strip()


def without_section(markdown: str, heading: str) -> str:
    """``markdown`` minus one subsection (heading and body), e.g. the reproduce commands."""
    body = section(markdown, heading)
    if not body:
        return markdown
    return markdown.replace(heading + "\n\n" + body, "").strip()


REPO = "https://github.com/DishaSingghh/reefwatch"


def doc_links_to_github(markdown: str, base: str = "") -> str:
    """Relative links such as (docs/TEST_PLAN.md) made absolute, as the app has no repository.
    ``base``: the folder of the document the links are relative to ("" = repository root)."""

    def absolute(m: re.Match) -> str:
        path = posixpath.normpath(posixpath.join(base, m.group(1)))
        return f"]({REPO}/blob/main/{path})"

    return re.sub(r"\]\((?!https?://|#)([^)]+)\)", absolute, markdown)


def results_markdown(readme: Path | None = None) -> str:
    """The README's Results section, without the reproduce commands, for the Evidence page."""
    text = (readme or ROOT / "README.md").read_text(encoding="utf-8")
    body = without_section(section(text, "## Results"), "### Reproduce")
    return doc_links_to_github(body)


def doc_markdown(name: str) -> str:
    return doc_links_to_github((ROOT / "docs" / name).read_text(encoding="utf-8"), base="docs")
