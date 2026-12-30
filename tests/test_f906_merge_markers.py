"""F906: no tracked file may carry an unresolved merge conflict.

`ANALISIS.md` was merged on 2026-12-23 with its three conflict markers still
in it, and the merge commit went to `main`: 720 lines of the logbook -every
entry from F890 to F900- sat inside `<<<<<<< HEAD` / `=======` /
`>>>>>>> <branch>`. The two sides were disjoint (one carried F894, F895, F890,
F882, F896, F897, F898, F899 and the other F893, F891, F892, F900), so the
resolution was to keep both and drop the markers, but nothing in the suite
said the markers were there: the tests that read `ANALISIS.md` look for
headings and finding codes, which both halves still had.

A marker is not a judgement call, which is why this is a test and not a review
item: three byte sequences at the start of a line, in a file git tracks.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

import publication_policy

ROOT = Path(__file__).resolve().parents[1]

#: the three markers `git merge` writes, anchored at the start of a line.
#: Seven characters and then a space or the end of the line, so that a ruler
#: made of `=` or a diff quoted in a document does not match.
RE_MARKER = re.compile(r"(?m)^(?:<{7}|={7}|>{7})(?:[ \t].*)?$")

#: this file, which spells the markers out as data
NOT_SCANNED = frozenset({"tests/test_f906_merge_markers.py"})


def test_f906_no_tracked_file_carries_a_merge_marker():
    files = publication_policy.tracked_files(ROOT)
    if files is None:
        pytest.skip("not a git checkout: no tracked-file list to scan")
    offenders = {}
    for rel in files:
        if rel in NOT_SCANNED:
            continue
        text = publication_policy.read_text(rel, ROOT)
        if text is None:
            continue
        hits = [m.group(0)[:20] for m in RE_MARKER.finditer(text)]
        if hits:
            offenders[rel] = hits[:3]
    assert not offenders, (
        "tracked files carry unresolved merge conflict markers: "
        f"{offenders}. Resolve the conflict and commit the result; a merge "
        "that leaves them behind silently doubles or hides whole sections.")


@pytest.mark.parametrize("text, expected", [
    ("<" * 7 + " HEAD", True),
    ("=" * 7, True),
    (">" * 7 + " wt/branch", True),
    ("prose\n" + "<" * 7 + " HEAD\nmore", True),
    ("=" * 40, False),                     # a ruler in a document
    ("a = " + "=" * 7 + " b", False),      # not at the start of a line
    ("<" * 6, False),
    ("the operator >>> in a shell", False),
])
def test_f906_the_marker_pattern_is_exact(text, expected):
    assert bool(RE_MARKER.search(text)) is expected
