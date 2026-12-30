"""F394: asymmetric bilayers (a different composition per leaflet) and lipid
counts given as absolute numbers.

packmol-memgen takes both (`--lipids A:B//C:D`, `--ratio R1:R2//R3` and
`--lipnum N1:N2//N3`, verified with `--help` of 2026.3.25 on the GPU station) and
molechestra cut the string on ':' only: passing '//' built an invalid lipid name
('PSM//CHL1') and the run died with packmol's error instead of ours.

The real case that motivated it (a plasma-membrane model):
  outer 42 CHL1 + 63 POPC + 35 PSM        = 140
  inner 42 CHL1 + 35 POPC + 35 POPE + 21 POPS (+ PIP2, which Lipid21 does not
                                               have: F395)
"""
from __future__ import annotations

import pytest

from molechestra import membrane
from molechestra.errors import PreflightError

OUTER = "CHL1:POPC:PSM"
INNER = "CHL1:POPC:POPE:POPS"


def test_f394_two_leaflets_are_parsed():
    c = membrane.parse_composition(f"{OUTER}//{INNER}", "42:63:35//42:35:35:21")
    assert len(c.leaflets) == 2
    assert c.leaflets[0].lipids == ("CHL1", "POPC", "PSM")
    assert c.leaflets[1].lipids == ("CHL1", "POPC", "POPE", "POPS")
    # the union, in order and without repeats: what validate/the warnings use
    assert c.lipids == ("CHL1", "POPC", "PSM", "POPE", "POPS")


def test_f394_a_symmetric_bilayer_still_has_one_leaflet():
    """Guard: the usual path must not change."""
    c = membrane.parse_composition("POPC:CHL1", "9:1")
    assert len(c.leaflets) == 1
    assert c.lipids == ("POPC", "CHL1")
    assert c.as_flags() == ("POPC:CHL1", "9:1")
    assert c.amount_flag() == "--ratio"


def test_f394_absolute_counts_use_lipnum():
    c = membrane.parse_composition(f"{OUTER}//{INNER}",
                                   "42:63:35//42:35:35:21", absolute=True)
    lipids, amounts = c.as_flags()
    assert lipids == f"{OUTER}//{INNER}"
    assert amounts == "42:63:35//42:35:35:21"
    assert c.amount_flag() == "--lipnum"      # not --ratio
    assert c.per_leaflet() == (140, 133)


def test_f394_the_command_passes_lipnum_and_the_two_leaflets(tmp_path):
    c = membrane.parse_composition(f"{OUTER}//{INNER}",
                                   "42:63:35//42:35:35:21", absolute=True)
    cmd = membrane.command(c, pdb=tmp_path / "in.pdb",
                           output_pdb=tmp_path / "out.pdb")
    assert "--lipnum" in cmd and "--ratio" not in cmd
    assert cmd[cmd.index("--lipids") + 1] == f"{OUTER}//{INNER}"
    assert cmd[cmd.index("--lipnum") + 1] == "42:63:35//42:35:35:21"


def test_f394_each_leaflet_needs_as_many_terms_as_lipids():
    with pytest.raises(PreflightError, match="leaflet"):
        membrane.parse_composition(f"{OUTER}//{INNER}", "42:63:35//42:35")


def test_f394_the_number_of_leaflets_has_to_match():
    with pytest.raises(PreflightError, match="leaflet"):
        membrane.parse_composition(f"{OUTER}//{INNER}", "42:63:35")
    with pytest.raises(PreflightError, match="leaflet"):
        membrane.parse_composition(OUTER, "42:63:35//42:35:35:21")


def test_f394_more_than_two_leaflets_aborts():
    """molechestra builds ONE bilayer: packmol-memgen stacks several, and that is
    not supported here (it would change the box, the restraints and the
    analysis)."""
    with pytest.raises(PreflightError, match="two"):
        membrane.parse_composition("POPC//POPE//POPS", "1//1//1")


def test_f394_absolute_counts_need_the_amounts():
    with pytest.raises(PreflightError, match="--membrane-count"):
        membrane.parse_composition(f"{OUTER}//{INNER}", None, absolute=True)


def test_f394_an_unknown_lipid_is_named_with_its_leaflet():
    """What used to happen in silence: 'PSM//CHL1' went as a lipid name."""
    c = membrane.parse_composition(f"{OUTER}//{INNER}",
                                   "42:63:35//42:35:35:21")
    charges = {lp: 0 for lp in c.lipids}
    del charges["PSM"]
    with pytest.raises(PreflightError, match="PSM"):
        membrane.validate(c, charges)


def test_f394_the_anionic_check_looks_at_the_whole_bilayer():
    """POPS is only in the inner leaflet: the bilayer is NOT fully anionic,
    and the counterion warning has to name POPS anyway."""
    c = membrane.parse_composition(f"{OUTER}//{INNER}",
                                   "42:63:35//42:35:35:21", absolute=True)
    charges = {"CHL1": 0, "POPC": 0, "PSM": 0, "POPE": 0, "POPS": -1}
    assert not membrane.fully_anionic(c, charges)
    warning = membrane.counterion_warning(c, charges)
    assert warning is None or "POPS" in warning


def test_f394_fraction_is_over_the_whole_bilayer():
    c = membrane.parse_composition(f"{OUTER}//{INNER}",
                                   "42:63:35//42:35:35:21", absolute=True)
    # 21 POPS out of 273 lipids in the two leaflets
    assert c.fraction("POPS") == pytest.approx(21 / 273)
    assert c.fraction("POPC") == pytest.approx((63 + 35) / 273)


def test_f394_the_parser_and_the_gui_know_the_flag():
    from molechestra import gui
    from molechestra.cli import build_parser

    a = build_parser().parse_args(
        ["all", "--membrane", f"{OUTER}//{INNER}",
         "--membrane-count", "42:63:35//42:35:35:21"])
    assert a.membrane_count == "42:63:35//42:35:35:21"
    # in the window it is only enabled with --membrane
    cs = gui.fields(build_parser(), "all")
    v = {c.dest: c.initial for c in cs}
    assert not gui.active(cs, dict(v, membrane=None))["membrane_count"]
    assert gui.active(cs, dict(v, membrane="POPC//POPE"))["membrane_count"]


def test_f394_count_and_ratio_together_abort():
    from molechestra.cli import build_parser
    args = build_parser().parse_args(
        ["all", "--membrane", "POPC//POPE", "--membrane-ratio", "1//1",
         "--membrane-count", "70//70"])
    with pytest.raises(PreflightError, match="--membrane-count"):
        membrane.composition_from_args(args)


def test_f394_methods_describes_each_leaflet(tmp_path):
    """An asymmetric bilayer has to be declared as such in the paper: which
    lipids went in each leaflet and how many."""
    from molechestra.methods import Data, _text

    state = {"version": 1, "stages": {"tleap": {"status": "done", "args": {},
             "extra": {
                 "membrane": True, "asymmetric": True,
                 "lipids": f"{OUTER}//{INNER}",
                 "lipid_ratio": "42:63:35//42:35:35:21",
                 "lipid_amount_flag": "--lipnum",
                 "lipid_ff": "lipid21", "water": "tip3p",
                 "protein_ff": "ff14SB", "preoriented": False,
                 "lipid_residues": {"CHL": 84, "PC": 98, "SPM": 35,
                                        "PE": 35, "PS": 21, "OL": 98,
                                        "PA": 98},
                 "phosphorus_per_leaflet": [98, 91],
                 "leaflet_separation": 39.1,
                 "prmtop_box": [80.1, 80.1, 95.4]}}}}
    # F526: lower/upper as packmol-memgen packs them, not outer/inner
    for lang, marks in (("en", ("asymmetric", "lower", "upper")),
                        ("es", ("asimetrica", "inferior", "superior"))):
        text = " ".join(_text(Data(tmp_path, state, lang), lang)[0]).lower()
        for m in marks:
            assert m in text, f"{lang}: '{m}' is missing"
        # the composition of each leaflet, with its numbers
        assert "psm" in text and "pops" in text
        assert "63" in text and "21" in text


def test_f394_the_balance_check_does_not_abort_on_an_asymmetric_bilayer(
        tmp_path, caplog):
    """check_bilayer aborts if one leaflet has fewer than half the phosphorus
    of the other, which catches bad packing. In an ASYMMETRIC bilayer that
    difference can be by design (cholesterol has no phosphorus, and each
    leaflet has its own lipids): it must not abort, but it must say the
    numbers."""
    import logging

    import test_membrane as tm

    # 12 P above, 4 below: 4 < 0.5 * 12, which aborts in a symmetric one
    lines = ([tm._atom("PC", i, name="P31", elem="P", z=20.0, serial=i)
              for i in range(1, 13)]
             + [tm._atom("PS", i, name="P31", elem="P", z=-20.0, serial=100 + i)
                for i in range(1, 5)])
    pdb = tm._bilayer(tmp_path, lines)

    sym = membrane.parse_composition("POPC:POPS", "1:1")
    with pytest.raises(PreflightError, match="uneven"):
        membrane.check_bilayer(pdb, sym)

    asym = membrane.parse_composition("POPC//POPS", "12//4", absolute=True)
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        qc = membrane.check_bilayer(pdb, asym)
    assert (qc.above, qc.below) in ((12, 4), (4, 12))
    assert any("asymmetric" in r.message.lower() for r in caplog.records), \
        caplog.text


# --------------------------------------------------------------------------- #
# F396: --lipnum is broken in packmol-memgen 2026.3.25 (AmberTools 26)          #
# --------------------------------------------------------------------------- #
def test_f396_it_detects_that_lipnum_is_broken(tmp_path, monkeypatch):
    """main.py of packmol_memgen uses `np.` 7 times and never imports numpy,
    so --lipnum dies with `NameError: name 'np' is not defined` (measured on
    the GPU station, 2026-11-25). molechestra has to say that BEFORE packing, not after."""
    broken = tmp_path / "main.py"
    broken.write_text("import math\n\ndef f():\n    return np.sqrt(2)\n",
                      encoding="utf-8")
    ok, why = membrane.lipnum_supported(module_file=broken)
    assert not ok and "numpy" in why.lower()

    fixed = tmp_path / "main_ok.py"
    fixed.write_text("import math\nimport numpy as np\n\ndef f():\n"
                     "    return np.sqrt(2)\n", encoding="utf-8")
    assert membrane.lipnum_supported(module_file=fixed)[0]

    # a module that never uses np is not broken either
    plain = tmp_path / "main_plain.py"
    plain.write_text("import math\n\ndef f():\n    return math.sqrt(2)\n",
                     encoding="utf-8")
    assert membrane.lipnum_supported(module_file=plain)[0]


def test_f396_membrane_count_aborts_with_the_workaround(tmp_path, monkeypatch):
    broken = tmp_path / "main.py"
    broken.write_text("def f():\n    return np.sqrt(2)\n", encoding="utf-8")
    monkeypatch.setattr(membrane, "_memgen_main_file", lambda: broken)
    from types import SimpleNamespace
    args = SimpleNamespace(membrane="POPC//POPE", membrane_ratio=None,
                           membrane_count="70//70")
    with pytest.raises(PreflightError) as e:
        membrane.composition_from_args(args)
    msg = str(e.value)
    assert "--membrane-ratio" in msg and "numpy" in msg.lower()

    # with --membrane-ratio it does not even look at it
    args.membrane_count, args.membrane_ratio = None, "1//1"
    assert membrane.composition_from_args(args).asymmetric
