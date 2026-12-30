"""Tests for configurable protonation and salt (s02_protonate / s09_tleap).

What is protected:
  * that the DEFAULT does not change (pH 7.4 + PROPKA, 150 mM NaCl salt): it is
    what was used for 5G6R and 3ZDN;
  * that everything can be changed, and that manual overrides beat PROPKA;
  * that an override that is NOT applied warns instead of being silently
    ignored;
  * that changing the salt carries over to the restraint mask and the
    'validate' count (otherwise the new ions would be frozen and miscounted).
"""

from __future__ import annotations

import argparse
import logging

import pytest

from molechestra.errors import StageError
from molechestra.s02_protonate import (
    VALID_STATES,
    SS_CUTOFF,
    _amber_name,
    _check_overrides,
    _parse_res_state,
)


# --------------------------------------------------------------------------- #
# Defaults                                                                     #
# --------------------------------------------------------------------------- #
def test_protonation_default_unchanged():
    from molechestra.cli import build_parser
    a = build_parser().parse_args(["protonate", "-o", "w"])
    # all None -> the stage applies pH 7.4, PROPKA, HIE, 2.5 A
    assert (a.ph, a.titration, a.res_state, a.his_default, a.ss_cutoff) == \
           (None, None, None, None, None)
    assert SS_CUTOFF == 2.5


def test_salt_default_unchanged():
    from molechestra.s09_tleap import DEFAULT_ANION, DEFAULT_CATION, DEFAULT_SALT_MM
    assert DEFAULT_SALT_MM == 150.0
    assert (DEFAULT_CATION, DEFAULT_ANION) == ("Na+", "Cl-")


def test_pair_rule_at_150_mM_is_waters_over_370():
    """N = salt_mM * waters / 55500 must give waters/370 at 150 mM (spec §5.9)."""
    from molechestra.s09_tleap import WATERS_PER_MOLAR
    for nwat in (17869, 25000, 40000):
        assert round(150.0 * nwat / WATERS_PER_MOLAR) == round(nwat / 370.0)


# --------------------------------------------------------------------------- #
# --res-state                                                                  #
# --------------------------------------------------------------------------- #
def test_res_state_parses_all_titratables():
    d = _parse_res_state("A:45=HIP,A:200=ASH,B:12=LYN,A:88=CYM,C:9=GLH")
    assert d == {("A", 45): "HIP", ("A", 200): "ASH", ("B", 12): "LYN",
                 ("A", 88): "CYM", ("C", 9): "GLH"}


def test_res_state_covers_the_states_amber_has():
    for std, states in VALID_STATES.items():
        for e in states:
            assert _parse_res_state(f"A:1={e}") == {("A", 1): e}, (std, e)


def test_res_state_rejects_a_state_tleap_does_not_know():
    """Better to stop here than 7 stages later in tleap."""
    with pytest.raises(StageError, match="is not a valid state"):
        _parse_res_state("A:45=HISH")


def test_res_state_rejects_a_bad_format():
    with pytest.raises(StageError, match="invalid format"):
        _parse_res_state("A45=HIP")


def test_legacy_his_override_still_works():
    assert _parse_res_state("A:45=HIP", his_only=True) == {("A", 45): "HIP"}


def test_legacy_his_override_only_accepts_his_states():
    with pytest.raises(StageError):
        _parse_res_state("A:200=ASH", his_only=True)


# --------------------------------------------------------------------------- #
# Applying the rules                                                           #
# --------------------------------------------------------------------------- #
def test_user_override_beats_propka():
    # pdb2pqr left HD1 -> the rule would give HID; the user asks for HIP
    assert _amber_name("HIS", {"HD1"}, ("A", 45), set(),
                       {("A", 45): "HIP"}) == "HIP"


def test_without_override_the_spec_rule_applies():
    assert _amber_name("HIS", {"HD1"}, ("A", 45), set(), {}) == "HID"
    assert _amber_name("HIS", {"HE2"}, ("A", 45), set(), {}) == "HIE"
    assert _amber_name("HIS", {"HD1", "HE2"}, ("A", 45), set(), {}) == "HIP"
    assert _amber_name("ASP", {"HD2"}, ("A", 7), set(), {}) == "ASH"
    assert _amber_name("ASP", set(), ("A", 7), set(), {}) == "ASP"
    assert _amber_name("GLU", {"HE2"}, ("A", 7), set(), {}) == "GLH"
    assert _amber_name("LYS", {"HZ1", "HZ2"}, ("A", 7), set(), {}) == "LYN"
    assert _amber_name("LYS", {"HZ1", "HZ2", "HZ3"}, ("A", 7), set(),
                       {}) == "LYS"


def test_disulfide_still_takes_precedence_over_cys():
    assert _amber_name("CYS", {"SG"}, ("A", 9), {("A", 9)}, {}) == "CYX"


def test_neutral_carboxyl_can_be_forced_without_the_H():
    assert _amber_name("ASP", set(), ("A", 7), set(),
                       {("A", 7): "ASH"}) == "ASH"


def test_override_not_matching_the_residue_does_not_break_the_system():
    """Asking for ASH on a His cannot produce a resname tleap does not know."""
    assert _amber_name("HIS", {"HE2"}, ("A", 45), set(),
                       {("A", 45): "ASH"}) == "HIE"


def test_his_default_is_configurable():
    # no clear ring H
    assert _amber_name("HIS", set(), ("A", 1), set(), {}) == "HIE"
    assert _amber_name("HIS", set(), ("A", 1), set(), {},
                       his_default="HID") == "HID"
    assert _amber_name("HIS", set(), ("A", 1), set(), {},
                       his_default="HIP") == "HIP"


# --------------------------------------------------------------------------- #
# Warnings for overrides that were not applied                                 #
# --------------------------------------------------------------------------- #
class _Atom:
    def __init__(self, resname):
        self.resname = resname


def test_warns_if_override_residue_does_not_exist(caplog):
    """Typical typo: wrong numbering or chain. It used to be ignored without a
    word and the user believed they had forced the active site."""
    residues = {("A", 45): [_Atom("HIS")]}
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        _check_overrides({("A", 999): "HIP"}, residues)
    msgs = " ".join(r.getMessage() for r in caplog.records)
    assert "WAS NOT APPLIED" in msgs and "999" in msgs


def test_warns_if_override_chain_does_not_exist(caplog):
    residues = {("A", 45): [_Atom("HIS")]}
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        _check_overrides({("Z", 45): "HIP"}, residues)
    assert any("WAS NOT APPLIED" in r.getMessage() for r in caplog.records)


def test_warns_if_state_does_not_match_residue(caplog):
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        _check_overrides({("A", 45): "ASH"}, {("A", 45): [_Atom("HIS")]})
    msgs = " ".join(r.getMessage() for r in caplog.records)
    assert "WAS NOT APPLIED" in msgs and "HID/HIE/HIP" in msgs


def test_warns_if_residue_is_not_titratable(caplog):
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        _check_overrides({("A", 45): "HIP"}, {("A", 45): [_Atom("ALA")]})
    assert any("not titratable" in r.getMessage() for r in caplog.records)


def test_does_not_warn_when_override_is_applied(caplog):
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        _check_overrides({("A", 45): "HIP"}, {("A", 45): [_Atom("HIS")]})
    assert not caplog.records


# --------------------------------------------------------------------------- #
# CLI                                                                          #
# --------------------------------------------------------------------------- #
def test_cli_exposes_full_protonation_options():
    from molechestra.cli import build_parser
    a = build_parser().parse_args([
        "protonate", "-o", "w", "--ph", "6.5", "--titration", "none",
        "--res-state", "A:45=HIP", "--his-default", "HID",
        "--ss-cutoff", "2.8", "--pdb2pqr-extra=--nodebump"])
    assert (a.ph, a.titration, a.res_state, a.his_default, a.ss_cutoff,
            a.pdb2pqr_extra) == (6.5, "none", "A:45=HIP", "HID", 2.8,
                                 "--nodebump")


def test_cli_exposes_salt_ions():
    from molechestra.cli import build_parser
    a = build_parser().parse_args(["tleap", "-o", "w", "--salt-mM", "75",
                                   "--salt-cation", "K+", "--salt-anion",
                                   "Cl-"])
    assert (a.salt_mM, a.salt_cation, a.salt_anion) == (75.0, "K+", "Cl-")


def test_changing_protonation_or_salt_invalidates_the_stage():
    """F7: with --skip-existing, changing this must re-run the stage."""
    from molechestra.state import STAGE_ARGS
    for f in ("ph", "res_state", "titration", "his_default", "ss_cutoff"):
        assert f in STAGE_ARGS["protonate"], f
    for f in ("salt_mM", "salt_cation", "salt_anion"):
        assert f in STAGE_ARGS["tleap"], f


# --------------------------------------------------------------------------- #
# The salt must carry over to everything that mentions it                      #
# --------------------------------------------------------------------------- #
def test_restraint_mask_follows_the_chosen_ions(tmp_path):
    """If the salt is changed and the mask does not follow it, the new ions end
    up FROZEN in mini/heat/eq (restraintmask='!:WAT,Na+,Cl-' would include them)."""
    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.s11_mdinputs import md_inputs
    from molechestra.state import State

    args = argparse.Namespace(
        output=str(tmp_path), prod_ns=1, replicas=2, ntpr=None, ntwr=None,
        ntwx=None, ntwe=None, engine="sander", seeds=None, no_clean=False,
        salt_cation="K+", salt_anion="Br-", system_name="T", resname="LIG")
    ctx = Ctx(args=args, paths=Paths(tmp_path), state=State(tmp_path),
              work=tmp_path)
    md_inputs(ctx)
    restrained = ["mini1.in", "mini2.in", "mini3.in", "heat.in"] + [
        f.name for f in sorted(tmp_path.glob("eq*.in"))
        if "ntr=1" in f.read_text()]
    assert len(restrained) >= 5, restrained
    for name in restrained:
        txt = (tmp_path / name).read_text()
        assert "K+,Br-" in txt, name
        assert "Na+" not in txt, name


def test_with_default_salt_the_mask_is_the_historical_one(tmp_path):
    """What has already run cannot change."""
    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.s11_mdinputs import md_inputs
    from molechestra.state import State

    args = argparse.Namespace(
        output=str(tmp_path), prod_ns=1, replicas=1, ntpr=None, ntwr=None,
        ntwx=None, ntwe=None, engine="sander", seeds=None, no_clean=False,
        system_name="T", resname="LIG")
    ctx = Ctx(args=args, paths=Paths(tmp_path), state=State(tmp_path),
              work=tmp_path)
    md_inputs(ctx)
    for name in ("mini1.in", "heat.in", "eq1.in"):
        assert "restraintmask='!:WAT,Na+,Cl-'" in (tmp_path / name).read_text()


# --------------------------------------------------------------------------- #
# F57: insertion codes (52, 52A) in protonate                                  #
# --------------------------------------------------------------------------- #
def _at57(name, resname, chain, resseq, icode="", x=0.0):
    from molechestra import pdbio
    return pdbio.Atom("ATOM", 0, name, resname, chain, resseq, x, 0.0, 0.0,
                      name[:1], icode=icode)


def test_resid_key_separates_52_from_52A():
    from molechestra.s02_protonate import _resid_key
    assert _resid_key(_at57("CA", "PRO", "H", 52)) == ("H", 52)
    assert _resid_key(_at57("CA", "ASP", "H", 52, "A")) == ("H", 52, "A")


def test_res_state_accepts_insertion_code():
    d = _parse_res_state("H:52A=ASH,H:52=HIP")
    assert d == {("H", 52, "A"): "ASH", ("H", 52): "HIP"}


def test_format_atom_writes_the_insertion_code(tmp_path):
    """F57: without column 27, 52 and 52A came out of 'separate' with the same
    number and pdb2pqr merged them (measured with 12E8). Round trip."""
    from molechestra import pdbio
    f = tmp_path / "x.pdb"
    pdbio.write_pdb(f, [_at57("CA", "ASP", "H", 52),
                        _at57("CA", "PRO", "H", 52, "A"),
                        _at57("CA", "GLU", "H", 1234, "B")])
    lines = [l for l in f.read_text().splitlines() if l.startswith("ATOM")]
    assert [l[26] for l in lines] == [" ", "A", "B"]
    assert [l[22:26] for l in lines] == ["  52", "  52", "1234"]
    back = [(x.resseq, x.icode) for x in pdbio.iter_atoms(f)]
    assert back == [(52, ""), (52, "A"), (1234, "B")]
    assert len({pdbio.residue_key(x) for x in pdbio.iter_atoms(f)}) == 3


def test_override_with_nonexistent_icode_warns(caplog):
    import logging
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        _check_overrides({("H", 52, "A"): "ASH"},
                         {("H", 52): [_Atom("PRO")]})
    assert "52A" in caplog.text and "WAS NOT APPLIED" in caplog.text


def test_salt_counts_pairs_not_counterions():
    """F85: 5CPA (protein +4) had Na+ 30 and Cl- 34 in 10996 waters: 30 pairs =
    151 mM, but validate counted the 34 Cl- (171.6 mM) and warned that the salt
    drifted from the requested value. Counterions neutralise, they are not
    background salt."""
    from molechestra.s10_validate import salt_concentration
    assert round(salt_concentration(30, 34, 10996), 1) == 151.4
    assert round(salt_concentration(34, 30, 10996), 1) == 151.4   # protein -4
    assert salt_concentration(0, 4, 0) == 0.0
