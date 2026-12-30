"""tools/validation/metal_first_shell.py: the sibling O of the carboxylate.

A carboxylate that rotates and coordinates the metal with the other O is not a
loss of the ligand (1CLL site 4, PROJECT §12.16): the script also measures the
sibling O. Only the pure function is tested; gemmi/parmed/cpptraj are imported
inside main().
"""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _module():
    path = ROOT / "tools" / "validation" / "metal_first_shell.py"
    spec = importlib.util.spec_from_file_location("metal_primera_esfera", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ASP = ["N", "H", "CA", "HA", "CB", "HB2", "HB3", "CG", "OD1", "OD2", "C", "O"]
GLU = ["N", "CA", "CB", "CG", "CD", "OE1", "OE2", "C", "O"]


def test_carboxylate_sibling_asp_glu_and_protonated_forms():
    h = _module().carboxylate_sibling
    assert h("ASP", "OD1", ASP) == "OD2"
    assert h("ASP", "OD2", ASP) == "OD1"
    assert h("ASH", "OD1", ASP) == "OD2"
    assert h("GLU", "OE2", GLU) == "OE1"
    assert h("GLH", "OE1", GLU) == "OE2"


def test_carboxylate_sibling_does_not_invent_pairs():
    h = _module().carboxylate_sibling
    assert h("HIE", "NE2", ["NE2", "ND1"]) is None   # not a carboxylate
    assert h("ASP", "O", ASP) is None                 # carbonyl, not C-terminal
    assert h("SER", "OG", ["OG", "O"]) is None
    assert h("ASN", "OD1", ["OD1", "ND2"]) is None    # amide, not carboxylate


def test_carboxylate_sibling_c_terminal():
    h = _module().carboxylate_sibling
    assert h("LYS", "O", ["N", "CA", "C", "O", "OXT"]) == "OXT"
    assert h("LYS", "OXT", ["N", "CA", "C", "O", "OXT"]) == "O"


def test_gla_sibling_and_protonated_marker():
    m = _module()
    cgu = ["CD1", "OE11", "OE12", "CD2", "OE21", "OE22"]
    assert m.carboxylate_sibling("CGU", "OE21", cgu) == "OE22"
    assert m.PROTONATED == {"ASH", "GLH"}


def test_a_metalc_water_is_measured_if_it_entered_the_system_f155():
    """F155: the Zn-HOH pair of the `metalc` (1CA2: ZN 262 - HOH 263) was always
    skipped, even when the water was in the topology (--keep-waters site or the
    ZAFF WT1). Now `match_atom` decides (if the water did not get in, it is not
    measured)."""
    par = _module().metalc_pair
    assert par(("ZN", 1), ("HOH", 1)) == (0, 1)      # 1CA2 metalc4
    assert par(("HOH", 1), ("ZN", 1)) == (1, 0)
    assert par(("HIS", 10), ("ZN", 1)) == (1, 0)     # His-Zn
    assert par(("ZN", 1), ("CYS", 6)) == (0, 1)


def test_the_crystal_water_is_located_among_the_prmtop_waters_f155():
    """F155: tleap puts the addions ions BETWEEN the solute and the crystal
    waters (1CA2 with --keep-waters site: ZN at residue 258, 48 Na+/Cl-, and
    the Zn water only at 307, 2.087 A from the Zn in SYS.inpcrd as in the
    crystal). The complex.pdb ordinal does not work for the water: it is the
    k-th one."""
    f = _module().prmtop_residue
    cplx = ["ALA", "LIG", "ZN", "WAT", "WAT"]
    prm = ["ALA", "LIG", "ZN", "Na+", "Cl-", "WAT", "WAT", "WAT"]
    assert f(2, cplx, prm) == 2          # whatever is not water: same ordinal
    assert f(3, cplx, prm) == 5          # 1st crystal water = 1st WAT
    assert f(4, cplx, prm) == 6
    assert f(3, cplx, ["ALA", "LIG", "ZN"]) is None   # the water did not get in


def test_the_metalc_water_only_matches_a_water_f155():
    """Review of F155: if assemble removed the water (F58) and a ligand O fell in
    its place, Zn-O(ligand) must not be measured labelled as the water."""
    ok = _module().compatible_residue
    assert ok("HOH", "WAT") and ok("HOH", "WT1")
    assert not ok("HOH", "LIG")
    assert ok("HIS", "HD4")            # whatever is not water is not restricted


def test_metal_without_element_column_is_matched_by_name_f185():
    """F185: the CU of the MCPB site (4AZU, unit CU1) reaches complex.pdb without
    the element column; the fallback took the FIRST letter of the name ("C")
    and the Cu was never matched: 0 pairs measured with rc = 0."""
    ok = _module().element_matches
    assert ok("", "CU", "CU")                 # no column: by name
    assert ok("", "ZN", "Zn")
    assert ok("CU", "CU", "CU")
    assert not ok("C", "CU", "CU")            # with a column the column wins
    assert ok("N", "ND1", "N") and not ok("N", "ND1", "C")
    assert not ok("", "ND1", "CU")


def test_no_measured_pairs_is_an_error_f185():
    """F185: "no metal-ligand pairs" came out with rc = 0 and the queue took it
    as good. Now it aborts with rc != 0."""
    import pytest
    with pytest.raises(SystemExit) as e:
        _module().require_pairs([], ["# X: no esta en la topologia"])
    assert e.value.code not in (0, None)
