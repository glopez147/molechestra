"""F454: a parameter by WEAK analogy passed without a word on the ligand path.

`parmchk2` marks two different things:

  * `ATTN, need revision` when it found NO analogue at all, and
  * `penalty score=N` when it did find one, with N saying how far-fetched it is.

`s06_param._warn_missing_params` only looked at the first. The modified-residue
path has looked at both since F125 (`modres_param.HIGH_PENALTY`), so the same
frcmod got a warning or not depending on which door it came through.

It showed up in the real multi-ligand run of 2026-11-28 (7B7G, PROJECT §12.25):
the guanidinium torsions of the B11 ligand came out by analogy with
`penalty score=462.5` -4.6x the project's threshold, the highest in the file-
and nobody said anything, because that ligand came from SMILES.
"""
from __future__ import annotations

import logging

from molechestra import defaults, s06_param

#: a frcmod the way parmchk2 writes it: the DIHE lines carry a high penalty and
#: NO 'ATTN', which is exactly the combination that used to go through silently
FRCMOD_WEAK_ANALOGY = """remark goes here
MASS

BOND
c3-ss  166.00   1.810       same as c3-ss

ANGLE
c3-c3-ss   62.600     108.600   same as c3-c3-ss

DIHE
h1-c3-ce-c    1    0.000       180.000          -2.000      same as X -c3-ce-X , penalty score=462.5
h1-c3-ce-c2   1    0.000       180.000          -2.000      same as X -c3-ce-X , penalty score=324.0
c3-c3-ce-c2   1    0.000       180.000          -2.000      same as X -c3-ce-X , penalty score=  3.0

IMPROPER

NONBON
"""

FRCMOD_CLEAN = """remark goes here
MASS

BOND
c3-ss  166.00   1.810       same as c3-ss

DIHE
c3-c3-ce-c2   1    0.000       180.000          -2.000      same as X -c3-ce-X , penalty score=  3.0

NONBON
"""


def _warnings(caplog, text, tmp_path, name="LIG.frcmod"):
    f = tmp_path / name
    f.write_text(text, encoding="utf-8")
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        s06_param._warn_missing_params(f, "LIG")
    return [r.getMessage() for r in caplog.records]


def test_a_high_penalty_on_the_ligand_path_is_said_out_loud(caplog, tmp_path):
    said = "\n".join(_warnings(caplog, FRCMOD_WEAK_ANALOGY, tmp_path))
    assert "penalty" in said.lower(), said
    assert "462" in said, said                  # the number, not just a verdict
    assert "h1-c3-ce-c" in said, said           # WHICH parameter


def test_a_penalty_below_the_threshold_is_not_noise(caplog, tmp_path):
    """3.0 is an ordinary analogy: warning about it would train the user to
    ignore the warning that matters."""
    said = "\n".join(_warnings(caplog, FRCMOD_CLEAN, tmp_path))
    assert "penalty" not in said.lower(), said


def test_the_threshold_is_the_SAME_on_both_paths():
    """The whole point of F454: one number, one source. If the two paths can
    drift apart, the bug comes back."""
    from molechestra import modres_param
    assert modres_param.HIGH_PENALTY == defaults.value("parmchk2_penalty")
    assert s06_param._high_penalty() == defaults.value("parmchk2_penalty")


def test_the_threshold_is_registered_with_its_source():
    """No numeric value without a source (CLAUDE.md)."""
    d = defaults.DEFAULTS["parmchk2_penalty"]
    assert d.source.strip(), "the threshold has no declared source"
    assert d.flag is False, "there is no CLI flag for this one"


def test_the_two_kinds_of_estimate_are_reported_separately(caplog, tmp_path):
    """ATTN (no analogue at all) and a high penalty (a far-fetched analogue)
    are different problems and must not be collapsed into one message."""
    text = (FRCMOD_WEAK_ANALOGY
            + "\nDIHE\nX -c3-c3-X  9  1.400  0.000  3.000  ATTN, need revision\n")
    said = _warnings(caplog, text, tmp_path)
    assert said, "nothing was said at all"
    assert any("attn" in m.lower() for m in said), said
    assert any("penalty" in m.lower() for m in said), said
