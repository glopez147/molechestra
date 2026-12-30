"""F890: the section numbers of PROJECT.md are an interface.

The master document was translated to English and the Spanish text was frozen as
``PROJECT_ES.md``. The code, the tests and the other documents cite it by section
number (``PROJECT.md §5.18``, ``§12.15 bis``, ``§13.1``), so the numbering is not
free to move: a renumbering breaks references that nothing else checks.

The Spanish documents are not in the public repository (F880), so the comparison
skips itself when ``PROJECT_ES.md`` is not in the checkout, and the checks that
only need ``PROJECT.md`` still run.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

#: '## 12. ...', '### 12.15 bis ...', '#### 5.18 ...'
RE_SECTION = re.compile(r"^#{2,6}\s+(\d+(?:\.\d+)*)\s*(bis|ter|quater)?\b", re.M)


def _sections(name: str) -> list[str] | None:
    path = ROOT / name
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    return [m.group(1) + (f" {m.group(2)}" if m.group(2) else "")
            for m in RE_SECTION.finditer(text)]


def test_f890_project_md_numbers_every_section_once():
    """A number used twice makes `PROJECT.md §x.y` ambiguous."""
    sections = _sections("PROJECT.md")
    assert sections, "PROJECT.md has no numbered sections"
    repeated = [s for s, n in Counter(sections).items() if n > 1]
    assert repeated == [], repeated


def test_f890_the_english_and_the_frozen_spanish_have_the_same_sections():
    """The translation did not renumber anything.

    Both versions are the same document in two languages: same sections, same
    numbers, same order. Every reference elsewhere resolves in either one.
    """
    english = _sections("PROJECT.md")
    spanish = _sections("PROJECT_ES.md")
    if spanish is None:
        pytest.skip("PROJECT_ES.md is not in this checkout (public repository)")
    assert english == spanish


def test_f890_the_english_project_says_where_the_spanish_one_is():
    """The pair has to be discoverable from the document that is published."""
    text = (ROOT / "PROJECT.md").read_text(encoding="utf-8")
    head = text.split("\n## ", 1)[0]
    assert "PROJECT_ES.md" in head, "the header does not name the frozen Spanish version"
