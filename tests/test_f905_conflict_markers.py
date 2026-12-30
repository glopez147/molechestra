"""F905: a merge left its conflict markers inside `ANALISIS.md`, and the merge
was committed.

`495691f` ("Merge wt/f891pkges") resolved every file but one. `ANALISIS.md`
went to `main` carrying `<<<<<<< HEAD` at line 20088, `=======` at 20607 and
`>>>>>>> wt/f891pkges` at the end of the file, with the eight entries of one
side and the four of the other sitting unmerged between them. Nothing read the
document, so nothing complained: the manuals have tests, the logbook had none.

It matters beyond the mess: `ANALISIS.md` is the English logbook that goes to
the public repository, and the three marker lines are the signature a reader
recognises as "this repository ships a botched merge". The resolution was the
obvious one — both sides were new entries appended at the tail, so both stay.

The sweep over every tracked text file is the guard that was missing, and it
lives in `test_f906_merge_markers.py`: F905 and F906 found this same defect
from two directions on the same day and each wrote its own sweep. One sweep is
enough. What stays here is the half that sweep cannot check: that the
resolution kept BOTH sides.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent

#: the three line openings git writes. `=======` is anchored to the whole line
#: because a row of `=` is also how a Markdown H1 is underlined and how more
#: than one document of this repository draws a rule.
STARTS = ("<<<<<<< ", ">>>>>>> ")
ALONE = "======="

#: what is not text, so a byte sequence inside it means nothing
BINARY = {".docx", ".pdf", ".png", ".jpg", ".jpeg", ".gif", ".zip", ".gz",
          ".nc", ".prmtop", ".rst7", ".mol2", ".dcd", ".xlsx", ".ico"}


def _tracked() -> list[Path]:
    try:
        out = subprocess.run(["git", "ls-files", "-z"], cwd=REPO,
                             capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):      # pragma: no cover
        pytest.skip("git is not available")
    if out.returncode != 0:                            # pragma: no cover
        pytest.skip("not a git checkout")
    return [REPO / n for n in out.stdout.split("\0") if n]


def test_f905_the_two_sides_of_the_merge_both_survived():
    """The resolution is not "pick one": every entry that either branch wrote
    has to be in the document. If a later merge drops one of them this fails,
    which is the failure mode the markers were hiding."""
    text = (REPO / "ANALISIS.md").read_text(encoding="utf-8")
    head_side = ("F894", "F895", "F890", "F882", "F896", "F897", "F898", "F899")
    other_side = ("F893", "F891", "F892", "F900")
    missing = [f for f in head_side + other_side
               if f"### {f} (" not in text]
    assert not missing, f"entries lost in the resolution: {missing}"
