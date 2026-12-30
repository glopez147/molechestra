"""F397: the lipids of the packmol-memgen extension (PI/PIP/PIP2/PIP3,
lyso-phospholipids) were unusable from molechestra, although AmberTools 26 ships
them.

Two holes, both measured on the GPU station (RTX 5080, 2026-11-25):

1. `available_charges()` asked for `--available_lipids`, which HIDES the
   experimental entries (`main.py:375`: `if not self.available_lipids_all and
   self.parameters[key]["ext"]: continue`), so `validate()` rejected SAPI45A
   as an unknown lipid even though the installation has it.
2. The tleap header only sourced `leaprc.lipid21`. The units of the inositol
   head (P2E, P2F, H2C...) live in `lipid_ext.lib` and need
   `source leaprc.lipid_ext`; packmol-memgen itself only loads it in its own
   `--parametrize` path, which molechestra does not use (it builds the topology
   with its own tleap, with the ligand and cofactor parameters).

And they are BETA: the header of `frcmod.lipid_ext` says so literally
("AMBER Lipid Force Field Extension BETA / Inclusion of PI and LysoPL
S. Schott-Verdugo, H. Gohlke") and the catalogue labels every entry
"***Parameters from PACKMOL-Memgen Lipid_ext". Using them has to be declared.
"""
from __future__ import annotations

import pytest

from molechestra import membrane

#: two real lines of `--available_lipids_all` (the GPU station, 2026-11-25)
EXT_LINES = """
POPC          0                      1-palmitoyl-2-oleoyl-sn-glycero-3-phosphocholine
SAPI45A      -4    1-stearoyl-2-arachidonoyl-sn-glycero-3-phospho-(1'-myo-inositol-4',5'-bisphosphate) ***Parameters from PACKMOL-Memgen Lipid_ext
SAPI45H      -3    1-stearoyl-2-arachidonoyl-sn-glycero-3-phospho-(1'-myo-inositol-4',5'-bisphosphate) ***Parameters from PACKMOL-Memgen Lipid_ext
"""


def test_f397_the_catalogue_marks_which_lipids_are_from_the_extension():
    charges, extension = membrane.parse_charges(EXT_LINES, with_extension=True)
    assert charges["POPC"] == 0
    assert charges["SAPI45A"] == -4 and charges["SAPI45H"] == -3
    assert extension == {"SAPI45A", "SAPI45H"}
    assert "POPC" not in extension


def test_f397_parse_charges_keeps_its_old_signature():
    """Guard: everything else calls it with one argument."""
    charges = membrane.parse_charges(EXT_LINES)
    assert isinstance(charges, dict) and charges["SAPI45A"] == -4


def test_f397_a_composition_with_the_extension_is_detected():
    c = membrane.parse_composition("POPC:SAPI45A", "95:5")
    assert membrane.needs_extension(c, {"SAPI45A", "SAPI45H"}) == ["SAPI45A"]
    assert membrane.needs_extension(c, set()) == []


def test_f397_the_tleap_header_sources_leaprc_lipid_ext(tmp_path,
                                                        monkeypatch):
    """Without it tleap does not know the units of the inositol head."""
    from types import SimpleNamespace

    from molechestra import s09_tleap
    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.state import State

    work = tmp_path / "w"
    work.mkdir()
    args = SimpleNamespace(membrane="POPC:SAPI45A", membrane_ratio="95:5",
                           membrane_count=None, no_ligand=True)
    ctx = Ctx(args=args, paths=Paths(work), state=State(work), work=work)
    ctx.state.set_meta(lipid_extension=["SAPI45A"])

    header = s09_tleap._build_header(ctx, "ff14SB", "tip3p", "gaff2", [])
    assert "source leaprc.lipid21" in header
    assert "source leaprc.lipid_ext" in header
    # the extension goes AFTER the base force field: it adds types, it does
    # not replace them
    assert header.index("leaprc.lipid21") < header.index("leaprc.lipid_ext")


def test_f397_without_extension_lipids_the_header_does_not_change(tmp_path):
    from types import SimpleNamespace

    from molechestra import s09_tleap
    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.state import State

    work = tmp_path / "w"
    work.mkdir()
    args = SimpleNamespace(membrane="POPC", membrane_ratio=None,
                           membrane_count=None, no_ligand=True)
    ctx = Ctx(args=args, paths=Paths(work), state=State(work), work=work)
    header = s09_tleap._build_header(ctx, "ff14SB", "tip3p", "gaff2", [])
    assert "source leaprc.lipid21" in header
    assert "lipid_ext" not in header


def test_f397_using_the_extension_warns_that_it_is_beta():
    warning = membrane.extension_warning(["SAPI45A"])
    assert warning is not None
    low = warning.lower()
    assert "beta" in low
    assert "not" in low and ("published" in low or "validated" in low)
    assert membrane.extension_warning([]) is None


@pytest.mark.parametrize("lang", ["es", "en"])
def test_f397_methods_declares_the_beta_parameters(tmp_path, lang):
    """It goes into a paper: it cannot be hidden."""
    from molechestra.methods import Data, _text

    state = {"version": 1, "stages": {"tleap": {"status": "done", "args": {},
             "extra": {"membrane": True, "lipids": "POPC:SAPI45A",
                       "lipid_ratio": "95:5", "lipid_ff": "lipid21",
                       "lipid_extension": ["SAPI45A"],
                       "water": "tip3p", "protein_ff": "ff14SB",
                       "preoriented": False}}}}
    text = " ".join(_text(Data(tmp_path, state, lang), lang)[0])
    assert "SAPI45A" in text
    assert "BETA" in text or "beta" in text
    if lang == "es":
        assert "publicados ni validados" in text.lower()
    else:
        assert "not published" in text.lower() or \
               "unpublished" in text.lower()
