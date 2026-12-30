"""F856: the CI workflow was in Spanish and pinned a test count.

`.github/workflows/tests.yml` is one of the most public files there is: the
job names show on every commit of the GitHub page, next to the green tick.
They were in Spanish (`unitarios`, `aceptacion`, `instalar dependencias de
test`), and a comment stated "verificado 09-10-2026: 1027 passed, 6 skipped",
which was already false (the suite is several times that) and which
`CLAUDE.md` forbids in so many words: counts are not written into files, they
are obtained with `pytest --collect-only -q`.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

WORKFLOW = Path(".github/workflows/tests.yml")

#: words that would only appear if the file went back to Spanish. Chosen so
#: that no English word contains them (`job` has none, `name` has none).
SPANISH = ("unitarios", "aceptaci", "instalar", "dependencias", "arranca",
           "verificado", "necesitan", "saltea", "esperado", "corria",
           "Antes corria", " el ", " la ", " los ", " las ", " sin ",
           " con ", " que ", " una ")


@pytest.fixture
def text():
    if not WORKFLOW.exists():
        pytest.skip("not run from the repository root")
    return WORKFLOW.read_text(encoding="utf-8")


def test_f856_the_workflow_pins_no_test_count(text):
    """A number in a file goes stale the day after it is written, and nobody
    notices because nothing checks it."""
    bad = re.findall(r"\d+\s+(?:passed|skipped|failed)", text)
    assert not bad, f"a test count is written into the workflow: {bad}"


def test_f856_the_workflow_is_in_english(text):
    low = text.lower()
    found = sorted({w.strip() for w in SPANISH if w in low})
    assert not found, f"Spanish in the public workflow: {found}"


def test_f856_the_jobs_still_do_what_they_did(text):
    """The rename must not change what runs: the unit job skips the
    acceptance suite, and acceptance stays manual-only."""
    assert "pytest tests/ -q --ignore=tests/test_acceptance.py" in text
    assert "pytest -s tests/test_acceptance.py" in text
    assert "github.event_name == 'workflow_dispatch'" in text
    assert "python -m molechestra doctor" in text
