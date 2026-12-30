"""F78: BIcovalent cofactors (FAD 8alpha-His + 6-S-Cys, the 3D2H case).

Previously, `--covalent-link` modelled only one of the two bonds and the other
was left at covalent distance WITHOUT a bond (Cys166@SG at 1.76 A from FAD@C6,
with the thiol H at 0.63 A). Now both are modelled, with no hand-written
parameters:

  * the cofactor is fused with the FIRST residue into one unit (FBC), as in
    the monocovalent case;
  * the SECOND residue is another chain unit (CYF) bonded to the first one
    with `bond` (the same route as disulfides, bonds.json);
  * the crossing parameters come from ONE parameterisation molecule that
    contains both pieces, capped and bonded: antechamber/RESP and parmchk2
    see the S-C6 bond. Charges are fitted with the backbone of both residues
    fixed to ff14SB and a group that forces the second residue to its integer
    charge, so the molecule can be split into two units.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from molechestra import covalent, pdbio
from molechestra.errors import StageError


# --------------------------------------------------------------------------- #
# Name of the second unit                                                      #
# --------------------------------------------------------------------------- #
FF14SB = {"ALA", "ARG", "ASH", "ASN", "ASP", "CYM", "CYS", "CYX", "GLH", "GLN",
          "GLU", "GLY", "HID", "HIE", "HIP", "HIS", "ILE", "LEU", "LYN", "LYS",
          "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL", "ACE", "NME"}


@pytest.mark.parametrize("res,expected", [("CYS", "CYF"), ("CYM", "CYF"),
                                          ("HIS", "HIF"), ("HIE", "HIF"),
                                          ("TYR", "TYF")])
def test_second_unit_name(res, expected):
    u = covalent.second_unit(res)
    assert u == expected
    assert u not in FF14SB and u != covalent.BICOVALENT_RESNAME


# --------------------------------------------------------------------------- #
# Merging the two pieces into the parameterisation molecule                   #
# --------------------------------------------------------------------------- #
def _p(name, el, cap=False):
    return {"name": name, "element": el, "x": 0.0, "y": 0.0, "z": 0.0,
            "tapa": cap}


def _h(name, parent, cap=False):
    return {"name": name, "element": "H", "x": 0.0, "y": 0.0, "z": 0.0,
            "padre": parent, "tapa": cap}


def _piece_a():
    """Trimmed His+FAD adduct: what matters is C6 with its H."""
    from molechestra.modres_param import Built
    heavy = [_p("N", "N"), _p("CA", "C"), _p("C", "C"), _p("O", "O"),
           _p("C6", "C"), _p("C7", "C"), _p("CAY", "C", True),
           _p("CY", "C", True), _p("OY", "O", True), _p("NT", "N", True),
           _p("CAT", "C", True)]
    bonds = [{"a1": "N", "a2": "CA", "order": 1}, {"a1": "C6", "a2": "C7",
                                                 "order": 2}]
    hs = [_h("H", "N"), _h("HA", "CA"), _h("H01", "C6"),
          _h("HY1", "CAY", True), _h("HNT", "NT", True)]
    return Built(heavy, bonds, hs, -2)


def _piece_b():
    """Capped Cys as build() leaves it: with HG on SG."""
    from molechestra.modres_param import Built
    heavy = [_p("N", "N"), _p("CA", "C"), _p("CB", "C"), _p("SG", "S"),
           _p("C", "C"), _p("O", "O"), _p("CAY", "C", True),
           _p("CY", "C", True), _p("OY", "O", True), _p("NT", "N", True),
           _p("CAT", "C", True)]
    bonds = [{"a1": "N", "a2": "CA", "order": 1}, {"a1": "CA", "a2": "CB",
                                                 "order": 1},
           {"a1": "CB", "a2": "SG", "order": 1}, {"a1": "CY", "a2": "N",
                                                  "order": 1}]
    hs = [_h("H", "N"), _h("HA", "CA"), _h("H01", "CB"), _h("H02", "CB"),
          _h("H03", "SG"), _h("HY1", "CAY", True), _h("HT1", "CAT", True)]
    return Built(heavy, bonds, hs, 0)


def test_merge_removes_the_bond_h_and_joins_the_pieces():
    from molechestra.modres_param import merge
    c = merge(_piece_a(), _piece_b(), "C6", "SG", unit_b="CYF")
    names = [x["name"] for x in c.heavy + c.hydrogens]
    assert len(names) == len(set(names))            # no name clashes
    assert all(len(n) <= 4 for n in names)            # AMBER PDB/mol2
    seg = c.second
    back = seg["nombres"]
    sg = next(k for k, v in back.items() if v == "SG")
    assert {"a1": "C6", "a2": sg, "order": 1} in c.bonds
    assert not [h for h in c.hydrogens if h["padre"] in ("C6", sg)]
    assert c.charge == -2 and seg["carga"] == 0 and seg["unidad"] == "CYF"
    # piece B names go back to their own, and start with their element
    assert sorted(back.values()) == sorted(
        x["name"] for x in _piece_b().heavy + _piece_b().hydrogens
        if x["name"] != "H03")
    for new, old in back.items():
        assert new[0] == old[0]
    # B caps are still caps
    caps_b = {k for k, v in back.items() if v in ("CAY", "CY", "OY", "NT",
                                                    "CAT", "HY1", "HT1")}
    assert caps_b and all(x["tapa"] for x in c.heavy + c.hydrogens
                          if x["name"] in caps_b)


@pytest.mark.parametrize("drop", [["H01"], []])
def test_merge_requires_exactly_one_h_at_each_end(drop):
    """If C6 has no H (or has two), the chemistry is not the expected one:
    it aborts instead of inventing a bond."""
    from molechestra.modres_param import merge
    a = _piece_a()
    if drop:
        a.hydrogens = [h for h in a.hydrogens if h["name"] not in drop]
    else:
        a.hydrogens.append(_h("H02", "C6"))
    with pytest.raises(StageError, match="C6"):
        merge(a, _piece_b(), "C6", "SG", unit_b="CYF")


# --------------------------------------------------------------------------- #
# RESP constraints                                                             #
# --------------------------------------------------------------------------- #
def test_constraints_with_the_second_residue():
    """Backbone of BOTH residues fixed, the four caps at zero and the second
    residue at its integer charge. NO group is added for the first one: the
    total charge fixes it, and a redundant constraint makes the resp system
    singular."""
    from molechestra import resp
    names = ["N", "H", "C", "O", "C6", "CAY", "HY1", "CY", "OY", "NT", "HNT",
               "CAT", "HT1", "NQ", "HQ", "CQ", "OQ", "CBQ", "SGQ", "CAYQ",
               "CYQ", "OYQ", "NTQ", "CATQ"]
    atoms = [{"name": n} for n in names]
    caps = {"CAY", "HY1", "CY", "OY", "NT", "HNT", "CAT", "HT1", "CAYQ", "CYQ",
             "OYQ", "NTQ", "CATQ"}
    fixed = {"N": -0.4157, "H": 0.2719, "C": 0.5973, "O": -0.5679,
             "NQ": -0.4157, "HQ": 0.2719, "CQ": 0.5973, "OQ": -0.5679}
    text, info = resp.constraints_file(
        atoms, caps, fixed,
        backbone={"NQ", "HQ", "CQ", "OQ"},
        extra_groups=[(["CAYQ", "CYQ", "OYQ"], 0.0), (["NTQ", "CATQ"], 0.0),
                      (["NQ", "HQ", "CQ", "OQ", "CBQ", "SGQ"], 0.0)])
    assert len(info["fijas"]) == 8
    assert info["grupos"] == [4, 4, 3, 2, 6]
    assert text.count("GROUP") == 5 and text.count("CHARGE") == 8


def test_extra_group_with_a_missing_atom_aborts():
    from molechestra import resp
    with pytest.raises(StageError, match="XQ"):
        resp.constraints_file([{"name": "N"}], set(), {},
                                   extra_groups=[(["XQ"], 0.0)])


# --------------------------------------------------------------------------- #
# Per-residue charges when there is no RESP (ABCG2 fallback)                  #
# --------------------------------------------------------------------------- #
def test_charges_per_segment_leave_each_residue_integer():
    from molechestra.modres_param import charges_per_segment
    atoms = [{"name": "N", "charge": -0.30}, {"name": "C6", "charge": -1.55},
              {"name": "C7", "charge": -0.20},
              {"name": "NQ", "charge": -0.30}, {"name": "SGQ", "charge": 0.07},
              {"name": "CBQ", "charge": 0.02}]
    segs = [{"nombres": {"N", "C6", "C7"}, "esq": {"N": -0.4157}, "carga": -2},
            {"nombres": {"NQ", "SGQ", "CBQ"}, "esq": {"NQ": -0.4157},
             "carga": 0}]
    corr = charges_per_segment(atoms, segs)
    q = {a["name"]: a["charge"] for a in atoms}
    assert q["N"] == -0.4157 and q["NQ"] == -0.4157
    assert round(q["N"] + q["C6"] + q["C7"], 6) == -2
    assert round(q["NQ"] + q["SGQ"] + q["CBQ"], 6) == 0
    assert len(corr) == 2


# --------------------------------------------------------------------------- #
# The 'separate' plan                                                          #
# --------------------------------------------------------------------------- #
def _a(name, resname, resseq, record="ATOM", el=None, chain="A", x=0.0):
    return pdbio.Atom(record, 0, name, resname, chain, resseq, x, 0.0, 0.0,
                      el or name[:1])


def _all_atoms():
    his = [_a(n, "HIS", 104) for n in ("N", "CA", "C", "O", "CB", "CG", "ND1",
                                       "CD2", "CE1", "NE2")]
    cys = [_a(n, "CYS", 166) for n in ("N", "CA", "C", "O", "CB", "SG")] + \
        [_a("HG", "CYS", 166, el="H")]
    fad = [_a(n, "FAD", 600, record="HETATM") for n in ("C6", "C7", "C8M",
                                                        "N5", "C4X")]
    return his + cys + fad


def _ad():
    return covalent.Adduct("FAD", "A", 600, [
        {"chain": "A", "resseq": 104, "resname": "HIS", "atom_res": "ND1",
         "atom_cof": "C8M", "union": "8alfa-histidil-flavina"},
        {"chain": "A", "resseq": 166, "resname": "CYS", "atom_res": "SG",
         "atom_cof": "C6", "union": "6-S-cisteinil-flavina"}],
        covalent.BICOVALENT_RESNAME)


def test_bicovalent_plan_builds_two_units_and_the_bond():
    from molechestra.s01_separate import _plan_adduct
    ctx = SimpleNamespace(args=SimpleNamespace())
    plans, atoms, bonds = _plan_adduct(ctx, _ad(), _all_atoms())
    assert [p["unit"] for p in plans] == ["FBC", "CYF"]
    p1, p2 = plans
    # the adduct is fused ONLY with the first residue
    assert p1["covalente"]["enlaces"] == [{"atom_res": "ND1",
                                           "atom_cof": "C8M"}]
    assert p1["covalente"]["segundo"]["unidad"] == "CYF"
    assert p1["covalente"]["segundo"]["atom_cof"] == "C6"
    assert p2["pareja"] == {"unidad": "FBC", "chain": "A", "resseq": 104,
                            "atom": "C6"}
    assert p2["quitar_h"] == ["SG"] and p2["parent"] == "CYS"
    cys = atoms[("A", 166, "")]
    assert {a.resname for a in cys} == {"CYF"}
    assert "HG" not in {a.name for a in cys}
    fbc = atoms[("A", 104, "")]
    assert {a.resname for a in fbc} == {"FBC"} and "C6" in {a.name for a in fbc}
    assert bonds == [{"a": {"chain": "A", "resseq": 104, "icode": "",
                              "resname": "FBC", "atom": "C6"},
                        "b": {"chain": "A", "resseq": 166, "icode": "",
                              "resname": "CYF", "atom": "SG"}}]


# --------------------------------------------------------------------------- #
# Docking receptor H                                                           #
# --------------------------------------------------------------------------- #
CIF_CYS = """data_X
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
CYS N   CA  SING N
CYS CA  C   SING N
CYS C   O   DOUB N
CYS CA  CB  SING N
CYS CB  SG  SING N
CYS C   OXT SING N
"""


def test_docking_without_the_h_replaced_by_the_bond(tmp_path):
    """The HG of the Cys bonded to C6 does not exist: it cannot appear in the
    docking receptor (it would overlap C6)."""
    pytest.importorskip("rdkit")
    from molechestra.modres_param import docking_hydrogens
    cif = tmp_path / "x.cif"
    cif.write_text(CIF_CYS)
    xyz = {"N": (0.0, 1.4, 0.0), "CA": (0.0, 0.0, 0.0), "C": (1.5, 0.0, 0.0),
           "O": (2.1, 1.0, 0.0), "CB": (-0.8, -0.8, 1.0),
           "SG": (-0.6, -2.6, 1.0)}
    prev = [pdbio.Atom("ATOM", 0, n, "ALA", "A", 165, x, y, z, n[:1])
            for n, (x, y, z) in (("CA", (-1.0, 3.6, 0.0)), ("C", (-0.6, 2.2, 0.0)),
                                 ("O", (-1.4, 1.3, 0.0)))]
    cys = [pdbio.Atom("ATOM", 0, n, "CYF", "A", 166, *v, n[:1])
           for n, v in xyz.items()]
    nxt = [pdbio.Atom("ATOM", 0, n, "ALA", "A", 167, x, y, z, n[:1])
           for n, (x, y, z) in (("N", (2.2, -1.1, 0.0)), ("CA", (3.6, -1.1, 0.0)))]
    plan = {"chain": "A", "resseq": 166, "icode": "", "codigo": "CYS",
            "cabeza": "N", "cola": "C", "quitar_h": ["SG"]}
    ctx = SimpleNamespace(args=SimpleNamespace(structure=str(cif)))
    hs = docking_hydrogens(ctx, prev + cys + nxt, [plan])[("A", 166, "")]
    assert len(hs) == 4                      # H, HA and the two on CB; no HG
    plan["quitar_h"] = []
    hs = docking_hydrogens(ctx, prev + cys + nxt, [plan])[("A", 166, "")]
    assert len(hs) == 5


def test_cif_order_does_not_decide_which_residue_is_fused():
    """F78 review: if the mmCIF listed the Cys first, the Cys was fused and the
    His was left as the second residue (unsupported). The Cys ALWAYS goes
    second, whatever the _struct_conn order."""
    ad = _ad()
    ad.residues.reverse()
    assert ad.residues[0]["resname"] == "CYS"
    ordered = covalent.order_bicovalent(ad)
    assert [r["resname"] for r in ordered.residues] == ["HIS", "CYS"]


# --------------------------------------------------------------------------- #
# The improper of the aromatic C substituted by S (project decision)           #
# --------------------------------------------------------------------------- #
DAT = """IMPROPER
X -X -ca-ha         1.1          180.          2.           bsd.on C6H6 nmodes
X -X -cc-X          10.5         180.          2.           Junmei, 2025
ca-ca-ca-c2         1.1          180.          2.
ca-ca-ca-c3         1.1          180.          2.
ca-ca-ca-f          1.1          180.          2.           Junmei et al.1999
"""

FRCMOD = """DIHE
ca-ca-ca-ss   4   14.500       180.000           2.000

IMPROPER
ca-ca-ca-nd        10.5          180.0         2.0          Same as X -X -cc-X , penalty score= 41.9 (use general term))
ca-ca-ca-ss        10.5          180.0         2.0          Same as X -X -cc-X , penalty score= 41.9 (use general term))
c3-ca-ca-ca         1.1          180.0         2.0

NONBON
"""


def test_s_substituent_improper_comes_from_gaff2_dat():
    """parmchk2 has no ca-ca-ca-ss and falls back to the generic X-X-cc-X (10.5):
    the S ended up 10 times stiffer out of plane than any other ring
    substituent. The one for explicit aromatic substituents in gaff2.dat
    (ca-ca-ca-c3) is used, READ from the file."""
    from molechestra.modres_param import aromatic_substituent_improper
    new, note = aromatic_substituent_improper(FRCMOD, "ss", DAT,
                                                  "gaff2.dat")
    impropers = new.split("IMPROPER", 1)[1]
    line = next(x for x in impropers.splitlines() if x.startswith("ca-ca-ca-ss"))
    assert line.split()[1:4] == ["1.1", "180.0", "2.0"]
    assert "gaff2.dat" in line and "ca-ca-ca-c3" in line
    # nothing else is touched: neither the other impropers nor the PROPER
    # DIHEDRAL ca-ca-ca-ss in the DIHE section, which has the same name (the
    # first version overwrote it: measured in the 3D2H FBC.frcmod)
    assert "ca-ca-ca-nd        10.5" in new and "c3-ca-ca-ca         1.1" in new
    assert "ca-ca-ca-ss   4   14.500       180.000           2.000" in new
    assert sum(x.startswith("ca-ca-ca-ss") for x in new.splitlines()) == 2
    assert "10.5" in note and "1.1" in note


def test_improper_without_the_reference_entry_aborts():
    from molechestra.modres_param import aromatic_substituent_improper
    with pytest.raises(StageError, match="ca-ca-ca-c3"):
        aromatic_substituent_improper(FRCMOD, "ss", "IMPROPER\n", "gaff2.dat")


def test_improper_not_in_the_frcmod_does_nothing():
    from molechestra.modres_param import aromatic_substituent_improper
    new, note = aromatic_substituent_improper("IMPROPER\n\nNONBON\n", "ss",
                                                  DAT, "gaff2.dat")
    assert new == "IMPROPER\n\nNONBON\n" and note is None
